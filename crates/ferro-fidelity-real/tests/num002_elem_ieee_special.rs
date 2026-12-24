// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-002 / NUM-003, issue #85 (ADR-0002, amendment 2026-12-23): the elementary functions of
//! both backends give the IEEE 754 §9.2 / ISO C Annex F (F.10) special values. Each test counts
//! the cases of its pre-registered row (`tests/vectors/elementary-functions.toml`) that fail and
//! checks the count against the row:
//! - REAL-F64-ELEM-SPECIAL-MISMATCHES: the f64 backend against the Annex F table written out
//!   below (signed zeros, infinities, NaN and the domain edges);
//! - REAL-DD-ELEM-SPECIAL-MISMATCHES: the double-double backend's class and sign against the
//!   f64 backend's on single-word operands;
//! - REAL-DD-ELEM-TINY-EXACT-MISMATCHES: odd functions return a single-word `x` with
//!   `0 < |x| < 2^-900` exactly;
//! - REAL-DD-ELEM-GUARD-MISMATCHES: the behaviour outside the stated domains (trigonometric
//!   functions of huge arguments, `atan2` of extreme arguments, `rem_euclid` with an overflowing
//!   quotient on double-word operands).

#![allow(
    clippy::float_cmp,
    clippy::unwrap_used,
    clippy::too_many_lines,
    reason = "test file: exact special-value comparisons, as the rows state them"
)]

mod common;

use astro_float::{BigFloat, Consts, RoundingMode};
use common::Bound;
use ferro_fidelity_real::{DoubleDouble, Real};
use std::fmt::Write as _;

/// The single-word operands `S` of REAL-DD-ELEM-SPECIAL-MISMATCHES.
fn specials() -> Vec<f64> {
    let tiny = f64::from_bits(1); // 2^-1074, the smallest subnormal
    vec![
        0.0,
        -0.0,
        0.25,
        -0.25,
        0.5,
        -0.5,
        1.0,
        -1.0,
        2.0,
        -2.0,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        tiny,
        -tiny,
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ]
}

/// The exponents of `powi` in REAL-DD-ELEM-SPECIAL-MISMATCHES.
const POWI_EXPONENTS: [i32; 9] = [0, 1, -1, 2, -2, 3, -3, i32::MAX, i32::MIN];

/// The exponents `e` of the tiny arguments `±2^e` of REAL-DD-ELEM-TINY-EXACT-MISMATCHES.
const TINY_EXPONENTS: [i32; 8] = [-1074, -1073, -1050, -1023, -1022, -1000, -950, -901]; // lint: allow-literal(the row's exponents of 2, all below its 2^-900)

/// `2^e` exactly, for `-1074 <= e <= 1023`, built from its bits.
fn pow2(e: i32) -> f64 {
    let smallest_normal_exponent = -1022; // lint: allow-literal(the smallest normal exponent of binary64)
    if e >= smallest_normal_exponent {
        f64::from_bits(u64::try_from(e + 1023).unwrap() << 52) // lint: allow-literal(binary64 exponent bias and mantissa width)
    } else {
        f64::from_bits(1_u64 << u32::try_from(e + 1074).unwrap()) // lint: allow-literal(binary64 subnormal offset)
    }
}

/// The IEEE 754 class and sign of `x`.
fn class(x: f64) -> &'static str {
    if x.is_nan() {
        "NaN"
    } else if x == f64::INFINITY {
        "+inf"
    } else if x == f64::NEG_INFINITY {
        "-inf"
    } else if x == 0.0 {
        if x.is_sign_negative() { "-0" } else { "+0" }
    } else if x > 0.0 {
        "+finite"
    } else {
        "-finite"
    }
}

/// A unary operation of both backends.
type Unary = (
    &'static str,
    fn(f64) -> f64,
    fn(DoubleDouble) -> DoubleDouble,
);
/// A binary operation of both backends.
type Binary = (
    &'static str,
    fn(f64, f64) -> f64,
    fn(DoubleDouble, DoubleDouble) -> DoubleDouble,
);

macro_rules! unary {
    ($($n:ident),*) => {
        vec![$((
            stringify!($n),
            (|x: f64| Real::$n(x)) as fn(f64) -> f64,
            (|x: DoubleDouble| Real::$n(x)) as fn(DoubleDouble) -> DoubleDouble,
        )),*]
    };
}
macro_rules! binary {
    ($($n:ident),*) => {
        vec![$((
            stringify!($n),
            (|x: f64, y: f64| Real::$n(x, y)) as fn(f64, f64) -> f64,
            (|x: DoubleDouble, y: DoubleDouble| Real::$n(x, y))
                as fn(DoubleDouble, DoubleDouble) -> DoubleDouble,
        )),*]
    };
}

/// The unary elementary functions of the rows, in this order.
fn unaries() -> Vec<Unary> {
    unary!(
        sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh, exp, exp_m1, exp2,
        ln, ln_1p, log2, log10, cbrt, floor, round
    )
}

/// The binary functions of the rows, in this order.
fn binaries() -> Vec<Binary> {
    binary!(atan2, hypot, rem_euclid)
}

/// Counted failures with a log of the first few.
struct Tally {
    failures: usize,
    log: String,
}

impl Tally {
    const fn new() -> Self {
        Self {
            failures: 0,
            log: String::new(),
        }
    }
    fn fail(&mut self, msg: &str) {
        self.failures += 1;
        if self.failures <= 40 {
            // lint: allow-literal(log length)
            let _ = writeln!(self.log, "{msg}");
        }
    }
    fn check(&self, id: &str) {
        let row = Bound::load(id);
        println!("{id}: {} cases fail\n{}", self.failures, self.log);
        row.check(f64::from(u32::try_from(self.failures).unwrap()));
    }
}

// ---------------------------------------------------------------------------------------------
// The Annex F table (REAL-F64-ELEM-SPECIAL-MISMATCHES).

const POS: &str = "+finite";
const NEG: &str = "-finite";

/// The class and sign that IEEE 754 §9.2 and ISO C Annex F give for `op(x)`, or `None` when the
/// table does not fix it (a generic finite argument).
fn annex_f_unary(op: &str, x: f64) -> Option<&'static str> {
    if x.is_nan() {
        return Some("NaN");
    }
    let zero = x == 0.0;
    let inf = x.is_infinite();
    let neg = x.is_sign_negative();
    let signed_zero = if neg { "-0" } else { "+0" };
    let signed_inf = if neg { "-inf" } else { "+inf" };
    let signed_one = if neg { NEG } else { POS };
    match op {
        // Odd functions with f(±0) = ±0.
        "sin" | "tan" => {
            if zero {
                Some(signed_zero)
            } else if inf {
                Some("NaN")
            } else {
                None
            }
        }
        "cos" => {
            if zero {
                Some(POS)
            } else if inf {
                Some("NaN")
            } else {
                None
            }
        }
        "asin" => {
            if zero {
                Some(signed_zero)
            } else if x.abs() > 1.0 {
                Some("NaN")
            } else if x.abs() == 1.0 {
                Some(signed_one)
            } else {
                None
            }
        }
        "acos" => {
            if x == 1.0 {
                Some("+0")
            } else if x.abs() > 1.0 {
                Some("NaN")
            } else if zero || x == -1.0 {
                Some(POS)
            } else {
                None
            }
        }
        "atan" | "tanh" => {
            if zero {
                Some(signed_zero)
            } else if inf {
                Some(signed_one) // ±π/2, ±1
            } else {
                None
            }
        }
        "sinh" | "asinh" | "cbrt" | "floor" | "round" => {
            if zero {
                Some(signed_zero)
            } else if inf {
                Some(signed_inf)
            } else {
                None
            }
        }
        "cosh" => {
            if zero {
                Some(POS)
            } else if inf {
                Some("+inf")
            } else {
                None
            }
        }
        "acosh" => {
            if x == 1.0 {
                Some("+0")
            } else if x < 1.0 {
                Some("NaN")
            } else if inf {
                Some("+inf")
            } else {
                None
            }
        }
        "atanh" => {
            if zero {
                Some(signed_zero)
            } else if x.abs() == 1.0 {
                Some(signed_inf)
            } else if x.abs() > 1.0 {
                Some("NaN")
            } else {
                None
            }
        }
        "exp" | "exp2" => {
            if zero {
                Some(POS)
            } else if x == f64::INFINITY {
                Some("+inf")
            } else if x == f64::NEG_INFINITY {
                Some("+0")
            } else {
                None
            }
        }
        "exp_m1" => {
            if zero {
                Some(signed_zero)
            } else if x == f64::INFINITY {
                Some("+inf")
            } else if x == f64::NEG_INFINITY {
                Some(NEG) // −1
            } else {
                None
            }
        }
        "ln" | "log2" | "log10" => {
            if zero {
                Some("-inf")
            } else if x == 1.0 {
                Some("+0")
            } else if neg {
                Some("NaN")
            } else if inf {
                Some("+inf")
            } else {
                None
            }
        }
        "ln_1p" => {
            if zero {
                Some(signed_zero)
            } else if x == -1.0 {
                Some("-inf")
            } else if x < -1.0 {
                Some("NaN")
            } else if x == f64::INFINITY {
                Some("+inf")
            } else {
                None
            }
        }
        _ => None,
    }
}

/// The Annex F class of `op(y, x)` for the binary functions, or `None`.
fn annex_f_binary(op: &str, y: f64, x: f64) -> Option<&'static str> {
    match op {
        // F.10.1.4.
        "atan2" => {
            if y.is_nan() || x.is_nan() {
                return Some("NaN");
            }
            let yneg = y.is_sign_negative();
            let sz = if yneg { "-0" } else { "+0" };
            let sf = if yneg { NEG } else { POS };
            if y == 0.0 {
                // ±0 with x = −0 or x < 0: ±π; with x = +0 or x > 0: ±0.
                if x.is_sign_negative() {
                    Some(sf)
                } else {
                    Some(sz)
                }
            } else if x == 0.0 || y.is_infinite() || x == f64::NEG_INFINITY {
                Some(sf) // ±π/2, ±π/4, ±3π/4, ±π
            } else if x == f64::INFINITY {
                Some(sz)
            } else {
                None
            }
        }
        // F.10.4.3: hypot(±∞, y) = +∞ even for a NaN y; hypot(x, ±0) = |x|.
        "hypot" => {
            if y.is_infinite() || x.is_infinite() {
                Some("+inf")
            } else if y.is_nan() || x.is_nan() {
                Some("NaN")
            } else if x == 0.0 && y == 0.0 {
                Some("+0")
            } else {
                None
            }
        }
        // The repository's definition: r = fmod(x, y) (F.10.7.1), plus |y| when r < 0.
        "rem_euclid" => {
            let (x, y) = (y, x); // (self, rhs)
            if x.is_nan() || y.is_nan() || x.is_infinite() || y == 0.0 {
                Some("NaN")
            } else if x == 0.0 {
                Some(if x.is_sign_negative() { "-0" } else { "+0" })
            } else if y.is_infinite() {
                Some(if x > 0.0 { POS } else { "+inf" })
            } else {
                None
            }
        }
        _ => None,
    }
}

/// REAL-F64-ELEM-SPECIAL-MISMATCHES.
///
/// Verifies: NUM-002, NUM-003
#[test]
fn f64_elementary_functions_follow_annex_f() {
    let s = specials();
    let mut t = Tally::new();
    for (name, f, _) in unaries() {
        for &x in &s {
            if let Some(want) = annex_f_unary(name, x) {
                let got = class(f(x));
                if got != want {
                    t.fail(&format!("{name}({x:e}) = {got}, Annex F {want}"));
                }
            }
        }
    }
    for &x in &s {
        let (sn, cs) = Real::sin_cos(x);
        for (part, got, op) in [("sin", sn, "sin"), ("cos", cs, "cos")] {
            if let Some(want) = annex_f_unary(op, x) {
                if class(got) != want {
                    t.fail(&format!(
                        "sin_cos({x:e}).{part} = {}, Annex F {want}",
                        class(got)
                    ));
                }
            }
        }
    }
    for (name, f, _) in binaries() {
        for &y in &s {
            for &x in &s {
                if let Some(want) = annex_f_binary(name, y, x) {
                    let got = class(f(y, x));
                    if got != want {
                        t.fail(&format!("{name}({y:e}, {x:e}) = {got}, Annex F {want}"));
                    }
                }
            }
        }
    }
    t.check("REAL-F64-ELEM-SPECIAL-MISMATCHES");
}

/// REAL-DD-ELEM-SPECIAL-MISMATCHES.
///
/// Verifies: NUM-002, NUM-003
#[test]
fn double_double_elementary_functions_match_binary64_classes() {
    let s = specials();
    let w = DoubleDouble::from_f64;
    let mut t = Tally::new();
    let mut cases = 0_usize;
    let mut cmp = |t: &mut Tally, what: String, want: f64, got: DoubleDouble| {
        cases += 1;
        let (hi, lo) = got.to_parts();
        if class(hi) != class(want) {
            t.fail(&format!(
                "{what}: double-double {}, binary64 {}",
                class(hi),
                class(want)
            ));
        } else if !hi.is_finite() && lo != 0.0 {
            t.fail(&format!(
                "{what}: non-finite result with trailing word {lo:e}"
            ));
        }
    };
    for (name, f, g) in unaries() {
        for &x in &s {
            cmp(&mut t, format!("{name}({x:e})"), f(x), g(w(x)));
        }
    }
    for &x in &s {
        let (a, b) = Real::sin_cos(x);
        let (c, d) = Real::sin_cos(w(x));
        cmp(&mut t, format!("sin_cos({x:e}).sin"), a, c);
        cmp(&mut t, format!("sin_cos({x:e}).cos"), b, d);
    }
    for (name, f, g) in binaries() {
        for &y in &s {
            for &x in &s {
                cmp(
                    &mut t,
                    format!("{name}({y:e}, {x:e})"),
                    f(y, x),
                    g(w(y), w(x)),
                );
            }
        }
    }
    for &x in &s {
        for n in POWI_EXPONENTS {
            cmp(
                &mut t,
                format!("powi({x:e}, {n})"),
                Real::powi(x, n),
                Real::powi(w(x), n),
            );
        }
    }
    let expected = unaries().len() * s.len()
        + 2 * s.len()
        + binaries().len() * s.len() * s.len()
        + POWI_EXPONENTS.len() * s.len();
    assert_eq!(cases, expected, "case count");
    t.check("REAL-DD-ELEM-SPECIAL-MISMATCHES");
}

/// REAL-DD-ELEM-TINY-EXACT-MISMATCHES.
///
/// Verifies: NUM-002, NUM-003
#[test]
fn odd_functions_of_tiny_arguments_return_the_argument() {
    let tiny: Vec<f64> = TINY_EXPONENTS
        .iter()
        .flat_map(|&e| {
            let v = pow2(e);
            [v, -v]
        })
        .collect();
    let ops = unary!(
        sin, tan, asin, atan, sinh, tanh, asinh, atanh, exp_m1, ln_1p
    );
    let mut t = Tally::new();
    for (name, _, g) in ops {
        for &x in &tiny {
            let got = g(DoubleDouble::from_f64(x)).to_parts();
            if got.0.to_bits() != x.to_bits() || got.1 != 0.0 {
                t.fail(&format!(
                    "{name}({x:e}) = ({:e}, {:e}), want ({x:e}, 0)",
                    got.0, got.1
                ));
            }
        }
    }
    t.check("REAL-DD-ELEM-TINY-EXACT-MISMATCHES");
}

/// Pins the tiny-argument threshold of REAL-DD-ELEM-TINY-EXACT-MISMATCHES (`2^-900`) from
/// above. At `x = ±2^e` with `e` in {-530, -500, -340, -300} for `exp_m1`, `ln_1p`, and `e` in
/// {-340, -300} for `sin`, `tan`, `atan`, `atanh`, the exact value is `x + t` up to a term below
/// `2^-50 |t|`, with `t` = `x²/2`, `−x²/2`, `−x³/6`, `x³/3`, `−x³/3`, `x³/3` respectively
/// (the next Taylor term). The test asks for the leading word `x` exactly and a trailing word
/// within `max(2^-50 |t|, 2^-1072)` of `t`, so it is non-zero with the sign of `t`. A threshold
/// raised to or above one of these arguments returns `(x, 0)` there and fails. Between `2^-1068`
/// and `2^-537` a moved threshold changes no value, only the sign of a zero trailing word (see
/// `TINY` in `dd_math.rs`): `2^-1022` is killed by the reproducibility digests, `2^-901`
/// survives. `asin`, `sinh`, `tanh` and `asinh` are not listed: at these arguments their
/// trailing words are not near `t` (the difference is far inside their stated bounds).
///
/// Verifies: NUM-002, NUM-003
#[test]
fn tiny_threshold_pinned_from_above() {
    /// (name, function, the trailing word `t` of `x`, the exponents `e`).
    type Case = (&'static str, Unary, fn(f64) -> f64, &'static [i32]);
    type Unary = fn(DoubleDouble) -> DoubleDouble;
    const SQUARE: &[i32] = &[-530, -500, -340, -300]; // lint: allow-literal(exponents above the threshold with x^2/2 normal)
    const CUBE: &[i32] = &[-340, -300]; // lint: allow-literal(exponents above the threshold with x^3/6 non-zero)
    let cases: [Case; 6] = [
        ("exp_m1", Real::exp_m1, |x| x * x / 2.0, SQUARE),
        ("ln_1p", Real::ln_1p, |x| -(x * x / 2.0), SQUARE),
        ("sin", Real::sin, |x| -(x * x * x / 6.0), CUBE), // lint: allow-literal(Taylor coefficient 1/6)
        ("tan", Real::tan, |x| x * x * x / 3.0, CUBE), // lint: allow-literal(Taylor coefficient 1/3)
        ("atan", Real::atan, |x| -(x * x * x / 3.0), CUBE), // lint: allow-literal(Taylor coefficient 1/3)
        ("atanh", Real::atanh, |x| x * x * x / 3.0, CUBE), // lint: allow-literal(Taylor coefficient 1/3)
    ];
    let mut cases_run = 0;
    for (name, f, trailing, exponents) in cases {
        for &e in exponents {
            let v = pow2(e);
            for x in [v, -v] {
                let want = (x, trailing(x));
                assert_ne!(
                    want.1, 0.0,
                    "{name}({x:e}): the trailing word must be non-zero"
                );
                let got = f(DoubleDouble::from_f64(x)).to_parts();
                let tol = (want.1.abs() * pow2(-50)).max(pow2(-1072)); // lint: allow-literal(a few ulps of t, at least 4 subnormal ulps)
                assert!(
                    got.0.to_bits() == want.0.to_bits() && (got.1 - want.1).abs() <= tol,
                    "{name}({x:e}) = ({:e}, {:e}), want ({:e}, {:e})",
                    got.0,
                    got.1,
                    want.0,
                    want.1
                );
                cases_run += 1;
            }
        }
    }
    assert_eq!(cases_run, 32, "case count"); // lint: allow-literal(2 x (4 + 4 + 2 + 2 + 2 + 2) cases)
}

/// Oracle precision (bits) and rounding, as in `num002_dd_ieee_special.rs`.
const P: usize = 384;
const RM: RoundingMode = RoundingMode::ToEven;
/// Exponent lift of a subnormal into the normal range (exact).
const SUBNORMAL_LIFT: i32 = 54; // lint: allow-literal(2^54 lifts every subnormal, as in dep012_ulp_bounds.rs)

/// The exact value of a binary64 (subnormals lifted exactly).
fn big(x: f64) -> BigFloat {
    if x != 0.0 && x.abs() < f64::MIN_POSITIVE {
        let mut b = BigFloat::from_f64(x * pow2(SUBNORMAL_LIFT), P);
        let e = b.exponent().unwrap();
        b.set_exponent(e - SUBNORMAL_LIFT);
        b
    } else {
        BigFloat::from_f64(x, P)
    }
}

/// `atan2(y, x)` exactly (to 384 bits) for `x != 0`: `atan(y/x)`, plus `±π` for `x < 0`.
fn exact_atan2(y: f64, x: f64, cc: &mut Consts) -> BigFloat {
    let q = big(y).div(&big(x), P, RM);
    let a = q.atan(P, RM, cc);
    if x < 0.0 {
        let pi = cc.pi(P, RM);
        if y >= 0.0 {
            a.add(&pi, P, RM)
        } else {
            a.sub(&pi, P, RM)
        }
    } else {
        a
    }
}

/// Absolute error of `got` against `exact` in units of `u² = 2^-106`; infinite if not finite.
fn abs_u2(got: DoubleDouble, exact: &BigFloat) -> f64 {
    if !got.is_finite() {
        return f64::INFINITY;
    }
    let (hi, lo) = got.to_parts();
    let d = big(hi).add(&big(lo), P, RM).sub(exact, P, RM).abs();
    if d.is_zero() {
        return 0.0;
    }
    let mut scaled = d;
    let e = scaled.exponent().unwrap() + 106; // lint: allow-literal(u^2 = 2^-106)
    scaled.set_exponent(0);
    let Some((words, _, _, _, _)) = scaled.as_raw_parts() else {
        return f64::INFINITY;
    };
    let top = *words.last().unwrap();
    #[allow(
        clippy::cast_precision_loss,
        reason = "the top 53 bits of the mantissa"
    )]
    let frac = (top >> 11) as f64 * f64::EPSILON / 2.0;
    frac * pow2(e.clamp(-1074, 1023)) // lint: allow-literal(the binary64 exponent range)
}

/// REAL-DD-ELEM-GUARD-MISMATCHES.
///
/// Verifies: NUM-002, NUM-003
#[test]
fn behaviour_outside_the_stated_domains() {
    let mut t = Tally::new();
    let w = DoubleDouble::from_f64;
    // (1) Trigonometric functions of finite arguments beyond the stated domain: finite,
    // |sin|, |cos| <= 1, tan finite; sin_cos equal to (sin, cos).
    let huge = [1.0e5, 1.0e20, 1.0e100, 1.0e300, pow2(1000), f64::MAX]; // lint: allow-literal(arguments beyond the stated |x| <= 1e4, as the row lists them)
    for &m in &huge {
        for x in [m, -m] {
            let (s, c) = Real::sin_cos(w(x));
            let (s1, c1, tn) = (Real::sin(w(x)), Real::cos(w(x)), Real::tan(w(x)));
            let ok = s.is_finite()
                && c.is_finite()
                && tn.is_finite()
                && s.abs() <= DoubleDouble::ONE
                && c.abs() <= DoubleDouble::ONE
                && s.to_parts() == s1.to_parts()
                && c.to_parts() == c1.to_parts();
            if !ok {
                t.fail(&format!(
                    "trig({x:e}): sin {:?} cos {:?} tan {:?}",
                    s.to_parts(),
                    c.to_parts(),
                    tn.to_parts()
                ));
            }
        }
    }
    // (2) atan2 of extreme arguments, scaled (|y|, |x| outside [2^-500, 2^500]): within
    // REAL-DD-ATAN2-ABS-ERR of the exact value.
    let bound = Bound::load("REAL-DD-ATAN2-ABS-ERR").allowed();
    let tiny = f64::from_bits(1);
    let big_arg = pow2(600); // lint: allow-literal(2^600, outside [2^-500, 2^500] as the row lists)
    let small = pow2(-600); // lint: allow-literal(2^-600, as the row lists)
    let pairs = [
        (f64::MAX, f64::MAX),
        (-f64::MAX, f64::MAX),
        (f64::MAX, -f64::MAX),
        (-f64::MAX, -f64::MAX),
        (f64::MIN_POSITIVE, f64::MIN_POSITIVE),
        (tiny, tiny),
        (-tiny, -tiny),
        (tiny, -tiny),
        (big_arg, small),
        (-big_arg, small),
        (small, -big_arg),
        (f64::MAX, tiny),
        (3.0 * small, 2.0 * small),
        (2.0 * big_arg, -3.0 * big_arg),
    ];
    let mut cc = Consts::new().unwrap();
    for (y, x) in pairs {
        let got = Real::atan2(w(y), w(x));
        let err = abs_u2(got, &exact_atan2(y, x, &mut cc));
        if !got.is_finite() || err > bound {
            t.fail(&format!(
                "atan2({y:e}, {x:e}) = {:?}, error {err:e} u2 > {bound}",
                got.to_parts()
            ));
        }
    }
    // (3) rem_euclid with a quotient beyond the binary64 range on double-word operands: NaN.
    let dw = |hi: f64, lo: f64| DoubleDouble::from_parts(hi, lo);
    let quads = [
        (dw(pow2(1000), pow2(940)), dw(pow2(-60), pow2(-120))), // lint: allow-literal(a double-word quotient beyond the binary64 range, as the row lists)
        (dw(-pow2(1000), pow2(940)), dw(pow2(-60), -pow2(-120))), // lint: allow-literal(the same with signs, as the row lists)
        (dw(f64::MAX, pow2(970)), dw(0.5, pow2(-60))), // lint: allow-literal(MAX with a trailing word over 1/2 + 2^-60, as the row lists)
    ];
    for (x, y) in quads {
        let r = Real::rem_euclid(x, y);
        if !r.is_nan() {
            t.fail(&format!(
                "rem_euclid({:?}, {:?}) = {:?}, want NaN",
                x.to_parts(),
                y.to_parts(),
                r.to_parts()
            ));
        }
    }
    t.check("REAL-DD-ELEM-GUARD-MISMATCHES");
}

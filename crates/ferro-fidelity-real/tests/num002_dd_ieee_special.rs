// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-002 / NUM-003, issue #26 (ADR-0002, amendment 2026-12-20): the double-double backend gives
//! IEEE 754 results at zero divisors, infinities, NaN, signed zeros and overflow, has no spurious
//! intermediate overflow near the ends of the binary64 range, and its `powf` follows the special
//! cases of `pow`. Each test counts the cases of its pre-registered row that fail and checks the
//! count against the row (rows REAL-DD-ARITH-SPECIAL-MISMATCHES, REAL-DD-RANGE-MISMATCHES and
//! REAL-DD-POWF-SPECIAL-MISMATCHES of `tests/vectors/real-backends.toml`). The sweeps are pinned
//! by REAL-DD-RANGE-SWEEP-PIN and REAL-DD-POWF-SWEEP-PIN (their case counts), and every
//! non-finite result is checked for a zero trailing word (REAL-DD-NONFINITE-TRAILING-MISMATCHES).

#![allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::suboptimal_flops,
    reason = "test file: exact special-value comparisons; counts are small integers; the test \
              inputs are built with plain arithmetic, as the rows state them"
)]

mod common;

use astro_float::{BigFloat, Consts, RoundingMode, Sign};
use common::Bound;
use ferro_fidelity_real::{DoubleDouble, Real};
use std::fmt::Write as _;

/// Oracle working precision (bits), as in `dep012_ulp_bounds.rs`.
const P: usize = 384;
const RM: RoundingMode = RoundingMode::ToEven;
/// `u² = 2^-106`.
const U2: f64 = f64::EPSILON * f64::EPSILON / 4.0;
/// Cases per family of the seeded sweeps.
const SWEEP: usize = 512; // lint: allow-literal(sweep size, not a physical value)
/// Exponent lift of a subnormal into the normal range (exact).
const SUBNORMAL_LIFT: i32 = 54; // lint: allow-literal(2^54 lifts every subnormal, as in dep012_ulp_bounds.rs)

/// The special single-word values `S` of REAL-DD-ARITH-SPECIAL-MISMATCHES.
fn specials() -> Vec<f64> {
    vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ]
}

/// The IEEE 754 class and sign of `x`: NaN, +∞, −∞, +0, −0, positive finite, negative finite.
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

/// Counts and records the cases whose double-double class differs from the binary64 one.
struct Tally {
    failures: usize,
    /// Non-finite results with a non-zero trailing word (REAL-DD-NONFINITE-TRAILING-MISMATCHES).
    trailing: usize,
    log: String,
}

impl Tally {
    const fn new() -> Self {
        Self {
            failures: 0,
            trailing: 0,
            log: String::new(),
        }
    }
    fn class(&mut self, what: &str, expected: f64, got: DoubleDouble) {
        if !got.hi().is_finite() && got.lo() != 0.0 {
            self.trailing += 1;
        }
        let (e, g) = (class(expected), class(got.hi()));
        if e != g {
            self.fail(&format!("{what}: expected {e}, got {g}"));
        } else if !got.hi().is_finite() && got.lo() != 0.0 {
            self.fail(&format!(
                "{what}: non-finite with trailing word {}",
                got.lo()
            ));
        }
    }
    fn fail(&mut self, msg: &str) {
        self.failures += 1;
        if self.failures <= 40 {
            writeln!(self.log, "  {msg}").unwrap();
        }
    }
    fn check(&self, id: &str) {
        check_count(id, self.failures, &self.log);
    }
}

/// Checks a count of cases against the row `id` (unit "cases"), failing closed.
fn check_count(id: &str, count: usize, log: &str) {
    let row = Bound::load(id);
    assert_eq!(row.unit, "cases", "{id}: unit");
    println!("{id}: {count} cases");
    assert!(
        (count as f64 - row.value).abs() <= row.allowed(),
        "{id}: {count} cases, registered {}:\n{log}",
        row.value
    );
}

/// +, −, ×, ÷ on every ordered pair and recip, sqrt, neg, abs on every element of `S` give the
/// IEEE 754 class and sign of the binary64 operation.
///
/// Verifies: NUM-002, NUM-003
#[test]
fn special_operands_give_ieee_classes() {
    arith_cases().check("REAL-DD-ARITH-SPECIAL-MISMATCHES");
}

/// The cases of REAL-DD-ARITH-SPECIAL-MISMATCHES.
fn arith_cases() -> Tally {
    let s = specials();
    let dd = DoubleDouble::from_f64;
    let mut t = Tally::new();
    for &x in &s {
        for &y in &s {
            t.class(&format!("{x:e} + {y:e}"), x + y, dd(x) + dd(y));
            t.class(&format!("{x:e} - {y:e}"), x - y, dd(x) - dd(y));
            t.class(&format!("{x:e} * {y:e}"), x * y, dd(x) * dd(y));
            t.class(&format!("{x:e} / {y:e}"), x / y, dd(x) / dd(y));
        }
        t.class(&format!("recip({x:e})"), 1.0 / x, dd(x).recip());
        t.class(&format!("sqrt({x:e})"), x.sqrt(), dd(x).sqrt());
        t.class(&format!("-({x:e})"), -x, -dd(x));
        t.class(&format!("abs({x:e})"), x.abs(), dd(x).abs());
    }
    t
}

/// `SplitMix64` (Steele, Lea & Flood 2014), the generator of the digest tests.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in `[0, 1)` with 53 random bits.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * f64::EPSILON / 2.0
    }
    /// An integer in `[lo, hi]`.
    fn int(&mut self, lo: i32, hi: i32) -> i32 {
        let span = u64::from((hi - lo).unsigned_abs()) + 1;
        lo + i32::try_from(self.next() % span).unwrap()
    }
    fn sign(&mut self) -> f64 {
        if self.next() & 1 == 1 { -1.0 } else { 1.0 }
    }
    /// A normalised double-word with leading word `±m·2^e`, `e` uniform in `[e_lo, e_hi]`, `m`
    /// in `[1, 2)`, and a random trailing word below half an ulp of it.
    fn dd(&mut self, e_lo: i32, e_hi: i32) -> DoubleDouble {
        let e = self.int(e_lo, e_hi);
        let hi = self.sign() * (1.0 + self.unit()) * pow2(e);
        let lo = hi * f64::EPSILON * 0.5 * (2.0 * self.unit() - 1.0);
        DoubleDouble::from_parts(hi, lo)
    }
}

/// `2^e` for any exponent of the binary64 range, subnormals included.
fn pow2(e: i32) -> f64 {
    if e < f64::MIN_EXP - 1 {
        2.0_f64.powi(e + SUBNORMAL_LIFT) * 2.0_f64.powi(-SUBNORMAL_LIFT)
    } else {
        2.0_f64.powi(e)
    }
}

/// The exact value of a binary64 (subnormals lifted exactly, as in `dep012_ulp_bounds.rs`).
fn big(x: f64) -> BigFloat {
    if x != 0.0 && x.abs() < f64::MIN_POSITIVE {
        let mut b = BigFloat::from_f64(x * 2.0_f64.powi(SUBNORMAL_LIFT), P);
        let e = b.exponent().unwrap();
        b.set_exponent(e - SUBNORMAL_LIFT);
        b
    } else {
        BigFloat::from_f64(x, P)
    }
}

fn big_dd(x: DoubleDouble) -> BigFloat {
    big(x.hi()).add(&big(x.lo()), P, RM)
}

/// The binary exponent `e` of a non-zero `BigFloat`, `2^(e-1) <= |b| < 2^e`.
fn exponent(b: &BigFloat) -> i32 {
    b.exponent().unwrap()
}

/// Relative error of `got` against `exact` in units of `u²`; infinite for a non-finite `got`.
fn rel_u2(got: DoubleDouble, exact: &BigFloat) -> f64 {
    if !got.is_finite() {
        return f64::INFINITY;
    }
    let d = big_dd(got).sub(exact, P, RM).abs();
    if d.is_zero() {
        return 0.0;
    }
    let r = d.div(&exact.abs(), P, RM);
    let e = exponent(&r);
    let mut m = r.clone();
    m.set_exponent(0);
    let Some((words, _, _, _, _)) = m.as_raw_parts() else {
        return f64::INFINITY;
    };
    let top = *words.last().unwrap();
    let frac = (top >> 11) as f64 * f64::EPSILON / 2.0;
    frac * 2.0_f64.powi(e) / U2
}

/// An exact result inside `[2^-960, (1 − 2^-50)·MAX]` in magnitude, away from both range ends.
fn in_range(exact: &BigFloat) -> bool {
    let top = big(f64::MAX * (1.0 - f64::EPSILON * 0.25)); // lint: allow-literal((1 - 2^-50) MAX, the row's upper end)
    !exact.is_zero() && exponent(exact) >= -959 && exact.abs().cmp(&top) != Some(1) // lint: allow-literal(2^-960, the row's lower end)
}

/// One operation of the range sweep: its bound row and its exact result.
struct RangeOp {
    row: &'static str,
    bound: f64,
    exact: fn(&BigFloat, &BigFloat) -> BigFloat,
    dd: fn(DoubleDouble, DoubleDouble) -> DoubleDouble,
}

/// Records a sweep case: a non-finite result or an error above the operation's bound fails.
fn range_case(t: &mut Tally, kept: &mut usize, op: &RangeOp, x: DoubleDouble, y: DoubleDouble) {
    let exact = (op.exact)(&big_dd(x), &big_dd(y));
    if !in_range(&exact) {
        return;
    }
    *kept += 1;
    let got = (op.dd)(x, y);
    let err = rel_u2(got, &exact);
    if err.is_nan() || err > op.bound {
        t.fail(&format!(
            "{}: ({:?}) op ({:?}) = {:?}, error {err} u^2",
            op.row,
            x.to_parts(),
            y.to_parts(),
            got.to_parts()
        ));
    }
}

/// Near the ends of the binary64 range, a finite exact result gives a finite result within the
/// operation's bound in either operand order (no intermediate overflow).
///
/// Verifies: NUM-002, NUM-003
#[test]
fn no_spurious_overflow_near_the_range_ends() {
    let (t, kept) = range_cases();
    check_count("REAL-DD-RANGE-SWEEP-PIN", kept, "the pinned sweep changed");
    t.check("REAL-DD-RANGE-MISMATCHES");
}

/// The cases of REAL-DD-RANGE-MISMATCHES, and the number of sweep cases in range.
fn range_cases() -> (Tally, usize) {
    let add = RangeOp {
        row: "REAL-DD-ADD-REL-ERR",
        bound: Bound::load("REAL-DD-ADD-REL-ERR").allowed(),
        exact: |a, b| a.add(b, P, RM),
        dd: |a, b| a + b,
    };
    let sub = RangeOp {
        row: "REAL-DD-SUB-REL-ERR",
        bound: Bound::load("REAL-DD-SUB-REL-ERR").allowed(),
        exact: |a, b| a.sub(b, P, RM),
        dd: |a, b| a - b,
    };
    let mul = RangeOp {
        row: "REAL-DD-MUL-REL-ERR",
        bound: Bound::load("REAL-DD-MUL-REL-ERR").allowed(),
        exact: |a, b| a.mul(b, P, RM),
        dd: |a, b| a * b,
    };
    let div = RangeOp {
        row: "REAL-DD-DIV-REL-ERR",
        bound: Bound::load("REAL-DD-DIV-REL-ERR").allowed(),
        exact: |a, b| a.div(b, P, RM),
        dd: |a, b| a / b,
    };
    let mut rng = SplitMix64(0x2600_0026); // lint: allow-literal(fixed seed of the sweep)
    let mut t = Tally::new();
    let mut kept = 0;
    // Issue #26: (−MAX) + 5.7995e306 in both orders.
    let (m, v) = (
        DoubleDouble::from_f64(-f64::MAX),
        DoubleDouble::from_f64(5.7995e306), // lint: allow-literal(the operand of issue #26)
    );
    range_case(&mut t, &mut kept, &add, m, v);
    range_case(&mut t, &mut kept, &add, v, m);
    // (−MAX) + 2^1018·(1 + 2^-47 + 2^-48): the sum is a rounding tie that rounds toward −MAX,
    // so 2Sum's intermediate s − b is −MAX − 2^970, which rounds to −2^1024.
    let tie = DoubleDouble::from_f64(pow2(1018) * (1.0 + pow2(-47) + pow2(-48))); // lint: allow-literal(the tie operand of the row)
    range_case(&mut t, &mut kept, &add, m, tie);
    range_case(&mut t, &mut kept, &add, tie, m);
    for _ in 0..SWEEP {
        // Sums and differences with leading words in [2^1020, MAX].
        let (a, b) = (rng.dd(1020, 1023), rng.dd(1020, 1023)); // lint: allow-literal(exponent range of the row)
        for op in [&add, &sub] {
            range_case(&mut t, &mut kept, op, a, b);
            range_case(&mut t, &mut kept, op, b, a);
        }
        // Products with leading words in [2^500, 2^523].
        let (a, b) = (rng.dd(500, 510), rng.dd(500, 510)); // lint: allow-literal(exponent range of the row, [2^500, 2^512))
        range_case(&mut t, &mut kept, &mul, a, b);
        range_case(&mut t, &mut kept, &mul, b, a);
        // Quotients by a subnormal divisor below 2^-1024, whose reciprocal overflows.
        let tiny = rng.sign() * f64::from_bits(1 + (rng.next() >> 14)); // lint: allow-literal(subnormal bit patterns up to 2^50 ulps, below 2^-1024)
        let x = rng.dd(-1000, -100); // lint: allow-literal(exponent range of the row)
        range_case(&mut t, &mut kept, &div, x, DoubleDouble::from_f64(tiny));
        // Quotients by a divisor above 2^1000.
        let (x, y) = (rng.dd(64, 1023), rng.dd(1001, 1023)); // lint: allow-literal(exponent range of the row)
        range_case(&mut t, &mut kept, &div, x, y);
    }
    // Overflow through the trailing words: (MAX, 2^969) + (0.75·2^970, 0) has leading words
    // adding to MAX but an exact sum above MAX + half an ulp, so it gives ±∞ with a zero trailing
    // word, in both orders and both signs.
    let half_ulp = f64::MAX - f64::MAX * (1.0 - f64::EPSILON * 0.5); // lint: allow-literal(one ulp of MAX, 2^971)
    let a = DoubleDouble::from_parts(f64::MAX, half_ulp * 0.25); // lint: allow-literal(2^969, a trailing word below half an ulp)
    let b = DoubleDouble::from_f64(half_ulp * 0.375); // lint: allow-literal(0.75·2^970)
    for (x, y, inf) in [(a, b, f64::INFINITY), (-a, -b, f64::NEG_INFINITY)] {
        assert_eq!(x.hi() + y.hi(), inf.signum() * f64::MAX, "construction");
        t.class("overflow through the trailing words", inf, x + y);
        t.class("overflow through the trailing words", inf, y + x);
    }
    // (MAX, 2^969) × (1, 2^-54): the leading words multiply to MAX, the exact product exceeds
    // MAX + half an ulp through the trailing words.
    let one_plus = DoubleDouble::from_parts(1.0, pow2(-54)); // lint: allow-literal(a trailing word below half an ulp of 1)
    for (x, y) in [(a, one_plus), (one_plus, a)] {
        assert_eq!(x.hi() * y.hi(), f64::MAX, "construction");
        t.class(
            "product overflowing through the trailing words",
            f64::INFINITY,
            x * y,
        );
    }
    // The reciprocal of the smallest subnormal exceeds MAX.
    let tiny = f64::from_bits(1);
    for (x, inf) in [(tiny, f64::INFINITY), (-tiny, f64::NEG_INFINITY)] {
        t.class(
            "reciprocal of the smallest subnormal",
            inf,
            DoubleDouble::from_f64(x).recip(),
        );
    }
    (t, kept)
}

/// `powf` follows the special cases of IEEE 754 `pow` (ISO C F.10.4.4) on every pair of `S'`,
/// and a negative base with an integral exponent is `(−1)^y |x|^y` within the powf bound.
///
/// Verifies: NUM-002, NUM-003
#[test]
fn powf_follows_the_pow_special_cases() {
    let (t, n) = powf_cases();
    println!(
        "negative-base sweep: {} cases, {} odd exponents, {} bases below 1",
        n.cases, n.odd, n.small
    );
    check_count(
        "REAL-DD-POWF-SWEEP-PIN",
        n.cases,
        "the pinned sweep changed",
    );
    check_count(
        "REAL-DD-POWF-SWEEP-ODD-EXPONENTS",
        n.odd,
        "the pinned sweep changed",
    );
    check_count(
        "REAL-DD-POWF-SWEEP-SMALL-BASES",
        n.small,
        "the pinned sweep changed",
    );
    t.check("REAL-DD-POWF-SPECIAL-MISMATCHES");
}

/// What the negative-base sweep drew: its cases, those with an odd exponent and those with
/// `|x| < 1` (REAL-DD-POWF-SWEEP-PIN, -ODD-EXPONENTS, -SMALL-BASES).
struct SweepContent {
    cases: usize,
    odd: usize,
    small: usize,
}

/// The cases of REAL-DD-POWF-SPECIAL-MISMATCHES, and what its negative-base sweep drew.
fn powf_cases() -> (Tally, SweepContent) {
    let mut s = specials();
    s.extend([0.5, -0.5, 3.0, -3.0]); // lint: allow-literal(the extra values of S')
    let dd = DoubleDouble::from_f64;
    let mut t = Tally::new();
    for &x in &s {
        for &y in &s {
            t.class(
                &format!("powf({x:e}, {y:e})"),
                Real::powf(x, y),
                dd(x).powf(dd(y)),
            );
        }
    }
    let bound = Bound::load("REAL-DD-POWF-REL-ERR").allowed();
    let mut cc = Consts::new().unwrap();
    let mut rng = SplitMix64(0x2600_0F0F); // lint: allow-literal(fixed seed of the sweep)
    let (lo, hi) = (-3.0_f64, 3.0_f64); // lint: allow-literal(log10 of the base range [1e-3, 1e3])
    let mut n_drawn = SweepContent {
        cases: 0,
        odd: 0,
        small: 0,
    };
    for _ in 0..SWEEP {
        n_drawn.cases += 1;
        let mag = 10.0_f64.powf(lo + (hi - lo) * rng.unit()); // lint: allow-literal(decimal base of the log-uniform draw)
        let x = -DoubleDouble::from_parts(mag, mag * f64::EPSILON * 0.5 * (2.0 * rng.unit() - 1.0));
        let n = rng.int(-20, 20); // lint: allow-literal(the exponent range of REAL-DD-POWF-REL-ERR)
        n_drawn.odd += usize::from(n % 2 != 0);
        n_drawn.small += usize::from(mag < 1.0);
        let got = x.powf(DoubleDouble::from_i32(n));
        let mut exact = big_dd(-x).pow(&big(f64::from(n)), P, RM, &mut cc);
        if n % 2 != 0 {
            exact = exact.neg();
        }
        let what = format!("powf({:?}, {n})", x.to_parts());
        let expected_sign = if exact.sign() == Some(Sign::Neg) {
            -1.0
        } else {
            1.0
        };
        t.class(&what, expected_sign, got);
        let err = rel_u2(got, &exact);
        if err.is_nan() || err > bound {
            t.fail(&format!("{what}: error {err} u^2"));
        }
    }
    (t, n_drawn)
}

/// Every non-finite result over the cases of the three rows has a zero trailing word.
///
/// Verifies: NUM-002, NUM-003
#[test]
fn non_finite_results_have_zero_trailing_words() {
    let trailing = arith_cases().trailing + range_cases().0.trailing + powf_cases().0.trailing;
    check_count("REAL-DD-NONFINITE-TRAILING-MISMATCHES", trailing, "");
}

/// Quotients by divisors outside `[2^-900, 2^900]`, which are scaled with the dividend, stay
/// finite and within the division bound, also near `MAX` (row REAL-DD-DIV-SCALED-RANGE-MISMATCHES).
///
/// Verifies: NUM-002, NUM-003
#[test]
fn quotients_by_extreme_divisors_stay_finite() {
    let bound = Bound::load("REAL-DD-DIV-REL-ERR").allowed();
    let min = f64::MIN_POSITIVE;
    let pairs = [
        (4.0, 1.9 * min),                    // lint: allow-literal(the operands of the row)
        (-4.0, 1.9 * min),                   // lint: allow-literal(the operands of the row)
        (1.0, 1.2 * pow2(-1024)),            // lint: allow-literal(the operands of the row)
        (1.75, min),                         // lint: allow-literal(the operands of the row)
        (0.75 * f64::MAX, 1.9 * pow2(1000)), // lint: allow-literal(the operands of the row)
        (1.5 * pow2(100), 1.9 * pow2(1000)), // lint: allow-literal(the operands of the row)
    ];
    let mut t = Tally::new();
    for (x, y) in pairs {
        let got = DoubleDouble::from_f64(x) / DoubleDouble::from_f64(y);
        let exact = big(x).div(&big(y), P, RM);
        let err = rel_u2(got, &exact);
        if err.is_nan() || err > bound {
            t.fail(&format!(
                "{x:e} / {y:e} = {:?}: error {err} u^2",
                got.to_parts()
            ));
        }
    }
    t.check("REAL-DD-DIV-SCALED-RANGE-MISMATCHES");
}

/// The integrality and parity of a double-double exponent use its trailing word (row
/// REAL-DD-POWF-WIDE-EXPONENT-MISMATCHES): `y = (2^53, 1)` is odd, `(2^53, 2)` even and
/// `(2^53, 0.5)` not an integer.
///
/// Verifies: NUM-002, NUM-003
#[test]
fn powf_exponent_parity_uses_the_trailing_word() {
    let two53 = pow2(53);
    let y = |lo: f64| DoubleDouble::from_parts(two53, lo);
    let dd = DoubleDouble::from_f64;
    let base = -(1.0 + f64::EPSILON); // lint: allow-literal(-(1 + 2^-52), the base of the row)
    // The expected class and sign (a stand-in of that class where the value is finite).
    let cases = [
        ("(-1)^(2^53+1)", dd(-1.0).powf(y(1.0)), -1.0),
        ("(-1)^(2^53+2)", dd(-1.0).powf(y(2.0)), 1.0),
        ("(-1)^(2^53+1/2)", dd(-1.0).powf(y(0.5)), f64::NAN), // lint: allow-literal(a non-integral trailing word)
        ("(-(1+2^-52))^(2^53+1)", dd(base).powf(y(1.0)), -1.0),
        ("(-(1+2^-52))^(2^53+2)", dd(base).powf(y(2.0)), 1.0),
        ("(-0)^(2^53+1)", dd(-0.0).powf(y(1.0)), -0.0),
        (
            "(-inf)^(2^53+1)",
            dd(f64::NEG_INFINITY).powf(y(1.0)),
            f64::NEG_INFINITY,
        ),
    ];
    let mut t = Tally::new();
    for (what, got, expected) in cases {
        t.class(what, expected, got);
    }
    t.check("REAL-DD-POWF-WIDE-EXPONENT-MISMATCHES");
}

/// The 46 base operations that ADR-0013's D1 conventions rely on give the IEEE 754 class and
/// sign of the binary64 result of the same expression (row REAL-DD-DUAL-BASE-OPS-MISMATCHES).
///
/// Verifies: NUM-002, NUM-003
#[test]
fn dual_convention_base_operations_match_binary64() {
    let d = DoubleDouble::from_f64;
    let (one, two) = (d(1.0), d(2.0));
    let mut ops: Vec<(String, DoubleDouble, f64)> = vec![
        ("sqrt(+0)".into(), d(0.0).sqrt(), 0.0_f64.sqrt()),
        (
            "1/(2 sqrt(+0))".into(),
            one / (two * d(0.0).sqrt()),
            1.0 / (2.0 * 0.0_f64.sqrt()),
        ),
        ("sqrt(-0)".into(), d(-0.0).sqrt(), (-0.0_f64).sqrt()),
        (
            "1/(2 sqrt(-0))".into(),
            one / (two * d(-0.0).sqrt()),
            1.0 / (2.0 * (-0.0_f64).sqrt()),
        ),
    ];
    for x in [1.0, -1.0] {
        let q = (one - d(x) * d(x)).sqrt();
        let qf = (1.0 - x * x).sqrt();
        ops.push((format!("1/sqrt(1-x^2) at {x}"), one / q, 1.0 / qf));
        ops.push((format!("-1/sqrt(1-x^2) at {x}"), -(one / q), -(1.0 / qf)));
        ops.push((format!("asin({x})"), d(x).asin(), x.asin()));
        ops.push((format!("acos({x})"), d(x).acos(), x.acos()));
        ops.push((
            format!("1/(1-x^2) at {x}"),
            one / (one - d(x) * d(x)),
            1.0 / (1.0 - x * x),
        ));
        ops.push((format!("atanh({x})"), d(x).atanh(), x.atanh()));
    }
    ops.push((
        "1/sqrt(x^2-1) at 1".into(),
        one / (one * one - one).sqrt(),
        1.0 / (1.0_f64 * 1.0 - 1.0).sqrt(),
    ));
    ops.push(("acosh(1)".into(), one.acosh(), 1.0_f64.acosh()));
    ops.push(("ln(0)".into(), d(0.0).ln(), 0.0_f64.ln()));
    ops.push(("log2(0)".into(), d(0.0).log2(), 0.0_f64.log2()));
    ops.push(("log10(0)".into(), d(0.0).log10(), 0.0_f64.log10()));
    ops.push(("1/0".into(), one / d(0.0), 1.0 / 0.0));
    ops.push(("ln_1p(-1)".into(), d(-1.0).ln_1p(), (-1.0_f64).ln_1p()));
    ops.push((
        "1/(1+x) at -1".into(),
        one / (one + d(-1.0)),
        1.0 / (1.0 + -1.0),
    ));
    for y in [0.0, 1.0, 2.0, 0.5, -1.0] {
        let (p, pf) = (d(0.0).powf(d(y)), 0.0_f64.powf(y));
        ops.push((format!("powf(0, {y})"), p, pf));
        ops.push((
            format!("powf(0, {y}) ln 0"),
            p * d(0.0).ln(),
            pf * 0.0_f64.ln(),
        ));
        ops.push((
            format!("{y} powf(0, {y}) / 0"),
            d(y) * p / d(0.0),
            y * pf / 0.0,
        ));
    }
    let (m2, three) = (d(-2.0), d(3.0)); // lint: allow-literal(the powf(-2, 3) convention of ADR-0013)
    ops.push(("powf(-2, 3)".into(), m2.powf(three), (-2.0_f64).powf(3.0)));
    ops.push((
        "3 powf(-2, 3) / (-2)".into(),
        three * m2.powf(three) / m2,
        3.0 * (-2.0_f64).powf(3.0) / -2.0,
    ));
    ops.push(("ln(-2)".into(), m2.ln(), (-2.0_f64).ln()));
    ops.push((
        "inf x 2".into(),
        d(f64::INFINITY) * two,
        f64::INFINITY * 2.0,
    ));
    ops.push((
        "inf + 1".into(),
        d(f64::INFINITY) + one,
        f64::INFINITY + 1.0,
    ));
    ops.push((
        "0 x inf".into(),
        d(0.0) * d(f64::INFINITY),
        0.0 * f64::INFINITY,
    ));
    ops.push(("exp(1000)".into(), d(1000.0).exp(), 1000.0_f64.exp())); // lint: allow-literal(an overflowing exponent of ADR-0013's conventions)
    assert_eq!(ops.len(), 46, "the row lists 46 operations"); // lint: allow-literal(the operation count stated in the row)
    let mut t = Tally::new();
    for (what, got, expected) in &ops {
        t.class(what, *expected, *got);
    }
    t.check("REAL-DD-DUAL-BASE-OPS-MISMATCHES");
}

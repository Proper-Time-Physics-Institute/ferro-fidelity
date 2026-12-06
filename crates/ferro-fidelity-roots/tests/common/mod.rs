// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Test helpers of ferro-fidelity-roots: a minimal reader of the vector files
//! `tests/vectors/*.toml` (ADR-0003; the schema itself is validated by `tools/trace.py --check`),
//! a reader of the golden table `tests/vectors/golden/aps_roots.csv` (format
//! `ferro-fidelity-golden-csv/1`, tools/vectors_gen/README.md), the test problems of
//! Alefeld, Potra & Shi 1995 (APS 1995), Table I, and the stress cases of
//! `tests/vectors/root-finding.toml`, written generically over `Real`, and the exact measures
//! (astro-float) of root errors and of the halving count N of ADR-0009.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::panic,
    unreachable_pub,
    dead_code,
    reason = "test helper: a missing or malformed vector or table is a test failure; each test \
              binary uses a subset of the helpers"
)]

use astro_float::{BigFloat, Consts, Radix, RoundingMode, Sign};
use ferro_fidelity_roots::{Real, RootResult, Termination, Tolerance};
use std::path::PathBuf;

/// Oracle working precision (bits) of the error measures: far beyond the 106 of a double-double.
pub const P: usize = 384;
/// Precision (bits) of the exact computation of N: wide enough that `abs + rel·|x|` and the
/// bracket width are exact for every binary64 or double-word input (exponent span below 2200).
pub const P_EXACT: usize = 4096; // lint: allow-literal(working precision in bits, not physical)
pub const RM: RoundingMode = RoundingMode::ToEven;

/// The workspace root.
pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The table of vector `id`, from whichever file of `tests/vectors/` has it.
pub fn vector(id: &str) -> toml::Table {
    let dir = root().join("tests/vectors");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "toml"))
        .collect();
    files.sort();
    for path in files {
        let doc: toml::Table = toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let found = doc["vector"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["id"].as_str() == Some(id))
            .and_then(toml::Value::as_table);
        if let Some(v) = found {
            return v.clone();
        }
    }
    panic!("no vector {id} in {}", dir.display());
}

/// A numeric TOML value, or a decimal string that is a binary64 number exactly (checked by the
/// round trip of the printed shortest representation).
fn number(x: &toml::Value) -> Option<f64> {
    x.as_float()
        .or_else(|| {
            x.as_integer()
                .and_then(|i| i32::try_from(i).ok())
                .map(f64::from)
        })
        .or_else(|| {
            let s = x.as_str()?;
            let v: f64 = s.parse().ok()?;
            (format!("{v}") == s).then_some(v)
        })
}

/// One vector's value, tolerance and unit (numeric values only).
pub struct Bound {
    pub id: String,
    pub value: f64,
    pub abs: f64,
    pub rel: f64,
    pub unit: String,
}

impl Bound {
    /// Look up `id` in `tests/vectors/*.toml`.
    pub fn load(id: &str) -> Self {
        let v = vector(id);
        let tol = v["tolerance"].as_table().unwrap();
        Self {
            id: id.to_owned(),
            value: number(&v["value"]).unwrap(),
            abs: tol.get("abs").and_then(number).unwrap_or(0.0),
            rel: tol.get("rel").and_then(number).unwrap_or(0.0),
            unit: v["unit"].as_str().unwrap().to_owned(),
        }
    }

    /// The allowed absolute deviation, `max(abs, rel·|value|)`.
    pub fn allowed(&self) -> f64 {
        self.abs.max(self.rel * self.value.abs())
    }

    /// Assert that `measured` is within the tolerance.
    pub fn check(&self, measured: f64) {
        let ok = (measured - self.value).abs() <= self.allowed();
        assert!(
            ok,
            "{}: measured {measured} {}, expected {} within {}",
            self.id,
            self.unit,
            self.value,
            self.allowed()
        );
    }

    /// The value as an exact count (specification rows).
    pub fn count(&self) -> u32 {
        assert!(self.abs == 0.0 && self.rel == 0.0, "{}: not exact", self.id);
        let n = self.value;
        assert!(n >= 0.0 && n.fract() == 0.0, "{}: not a count", self.id);
        format!("{n}").parse().unwrap()
    }
}

/// The exact root of a `ROOTS-APS-*-ROOT` row (a decimal string or a binary64 number).
pub fn closed_form_root(id: &str, cc: &mut Consts) -> BigFloat {
    let v = vector(id);
    match &v["value"] {
        toml::Value::String(s) => parse_dec(s, cc),
        other => BigFloat::from_f64(number(other).unwrap(), P),
    }
}

/// The root of case `case` (for example `P02N2`) of the golden table `aps_roots`.
pub fn golden_root(case: &str, cc: &mut Consts) -> BigFloat {
    let path = root().join("tests/vectors/golden/aps_roots.csv");
    let text = std::fs::read_to_string(&path).unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let header = lines.next().unwrap();
    assert_eq!(header, "case,problem,bracket_lo,bracket_hi,root");
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        assert_eq!(f.len(), 5, "aps_roots: row {line}");
        if f[0] == case {
            return parse_dec(f[4], cc);
        }
    }
    panic!("no case {case} in {}", path.display());
}

// --- oracle ----------------------------------------------------------------------------------

pub fn consts() -> Consts {
    Consts::new().unwrap()
}

/// A decimal string at precision `P`.
pub fn parse_dec(s: &str, cc: &mut Consts) -> BigFloat {
    let b = BigFloat::parse(s, Radix::Dec, P, RM, cc);
    assert!(!b.is_nan(), "unparsable reference {s}");
    b
}

/// Scale of the exact lift of a subnormal binary64 into the normal range (`x·2^54` is normal and
/// exact for every subnormal `x`).
const SUBNORMAL_LIFT: i32 = 54;

/// The exact value of a finite binary64 at precision `p`. `BigFloat::from_f64` does not convert
/// subnormals exactly, so a subnormal is lifted by `2^54` (exact), converted, and scaled back by an
/// exponent shift (exact), as in ferro-fidelity-real's oracle (`tests/dep012_ulp_bounds.rs`).
/// Self-checked in `oracle_converts_subnormals_exactly`.
pub fn big_f64(x: f64, p: usize) -> BigFloat {
    if x != 0.0 && x.abs() < f64::MIN_POSITIVE {
        let mut b = BigFloat::from_f64(x * 2.0_f64.powi(SUBNORMAL_LIFT), p);
        let e = b.exponent().unwrap();
        b.set_exponent(e - SUBNORMAL_LIFT);
        b
    } else {
        BigFloat::from_f64(x, p)
    }
}

/// The exact value of `hi + lo` of a finite backend value, at precision `p`.
pub fn big_p<R: Real>(x: R, p: usize) -> BigFloat {
    let (h, l) = x.to_parts();
    assert!(h.is_finite() && l.is_finite(), "non-finite {x:?}");
    big_f64(h, p).add(&big_f64(l, p), p, RM)
}

pub fn big<R: Real>(x: R) -> BigFloat {
    big_p(x, P)
}

/// Nearest-ish `f64` of a `BigFloat` (for error reports and comparisons with bounds).
pub fn to_f64(b: &BigFloat) -> f64 {
    if b.is_zero() {
        return 0.0;
    }
    if b.is_inf() {
        return if b.is_negative() {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let Some((m, _, s, e, _)) = b.as_raw_parts() else {
        return f64::NAN;
    };
    let top = *m.last().unwrap();
    let hi32 = f64::from(u32::try_from(top >> 32).unwrap());
    let lo32 = f64::from(u32::try_from(top & 0xffff_ffff).unwrap());
    let frac = hi32.mul_add(2.0_f64.powi(32), lo32) * 2.0_f64.powi(-64); // lint: allow-literal(2^32 and 2^64, word-size constants)
    let v = frac * 2.0_f64.powi(e);
    if s == Sign::Neg { -v } else { v }
}

/// `δ(x) = abs + rel·|x|` of the vector rows (the requested tolerance, as given), exactly enough.
pub fn delta_big(abs: &BigFloat, rel: &BigFloat, x: &BigFloat) -> BigFloat {
    abs.add(&rel.mul(&x.abs(), P, RM), P, RM)
}

/// `|x̂ − x*| / δ(x*)`, the error unit of the `-ERR` rows in units of δ.
pub fn err_in_delta<R: Real>(x_hat: R, exact: &BigFloat, tol: &Tolerance<R>) -> f64 {
    let d = delta_big(&big(tol.abs), &big(tol.rel), exact);
    let e = big(x_hat).sub(exact, P, RM).abs();
    to_f64(&e.div(&d, P, RM))
}

/// `|x̂ − x*|`, absolute.
pub fn err_abs<R: Real>(x_hat: R, exact: &BigFloat) -> f64 {
    to_f64(&big(x_hat).sub(exact, P, RM).abs())
}

/// `x · 2ⁿ` exactly.
fn times_pow2(x: &BigFloat, n: i32) -> BigFloat {
    let mut y = x.clone();
    if !y.is_zero() {
        y.set_exponent(y.exponent().unwrap() + n);
    }
    y
}

/// The exact `N = ⌈log₂((b − a)/(2δ_min))⌉` of ADR-0009 (at least 0), with
/// `δ_min = max(abs, 2⁻¹⁰²²) + max(rel, EPSILON)·min over [a, b] of |x|`.
pub fn exact_n<R: Real>(a: R, b: R, tol: &Tolerance<R>) -> u32 {
    let (lo, hi) = if b < a { (b, a) } else { (a, b) };
    let nearest = if lo <= R::ZERO && hi >= R::ZERO {
        R::ZERO
    } else {
        Real::min(Real::abs(lo), Real::abs(hi))
    };
    let p = P_EXACT;
    let delta = big_p(tol.abs_in_force(), p).add(
        &big_p(tol.rel_in_force(), p).mul(&big_p(nearest, p), p, RM),
        p,
        RM,
    );
    let width = big_p(hi, p).sub(&big_p(lo, p), p, RM);
    let two_delta = times_pow2(&delta, 1);
    let fits = |n: i32| width.cmp(&times_pow2(&two_delta, n)).unwrap() <= 0;
    let mut n = 0_i32;
    while !fits(n) {
        n += 1;
    }
    n.unsigned_abs()
}

// --- problems ---------------------------------------------------------------------------------

/// The reference root of a problem.
#[derive(Clone, Copy)]
pub enum RootRef {
    /// A `ROOTS-APS-*-ROOT` row.
    ClosedForm(&'static str),
    /// A case of the golden table `aps_roots`.
    Golden(&'static str),
    /// An exact binary64 value stated in the stress row's quantity.
    Exact(f64),
    /// `1/3` (ROOTS-*-TINY-SCALE-ERR).
    Third,
    /// `1 + 2⁻⁸⁰`, exact in double-double (ROOTS-DD-RESOLUTION-ERR).
    OnePlus2Pow80,
}

impl RootRef {
    pub fn exact(self, cc: &mut Consts) -> BigFloat {
        match self {
            Self::ClosedForm(id) => closed_form_root(id, cc),
            Self::Golden(case) => golden_root(case, cc),
            Self::Exact(x) => big_f64(x, P),
            Self::Third => BigFloat::from_f64(1.0, P).div(&BigFloat::from_f64(3.0, P), P, RM),
            Self::OnePlus2Pow80 => big(resolution_root::<ferro_fidelity_roots::DoubleDouble>()),
        }
    }
}

/// `n` as a backend value.
fn int<R: Real>(n: i32) -> R {
    R::from_i32(n)
}

/// APS 1995 Table I problem 1, `sin x − x/2`, on `[π/2, π]`.
pub fn p01<R: Real>(x: R) -> R {
    Real::sin(x) - Real::scale(x, 0.5)
}

/// Problem 2 with n = 2, `−2 Σ_{i=1}^{20} (2i − 5)²/(x − i²)³`, on `[4 + 1e-9, 9 − 1e-9]`.
pub fn p02n2<R: Real>(x: R) -> R {
    let mut s = R::ZERO;
    for i in 1..=20 {
        let c = int::<R>(2 * i - 5);
        let d = x - int::<R>(i * i);
        s += c * c / (d * d * d);
    }
    -R::TWO * s
}

/// Problem 3 with a = −100, b = −2, `a x e^(b x)`, on `[−9, 31]`.
pub fn p03<R: Real>(x: R) -> R {
    int::<R>(-100) * x * Real::exp(int::<R>(-2) * x)
}

/// Problem 4 with n = 4, a = 1, `x^n − a` as `(x²)² − 1`, on `[0, 5]`.
pub fn p04n4<R: Real>(x: R) -> R {
    let x2 = x * x;
    x2 * x2 - R::ONE
}

/// Problem 5, `sin x − 0.5`, on `[0, 1.5]`.
pub fn p05<R: Real>(x: R) -> R {
    Real::sin(x) - R::HALF
}

/// Problem 6 with n = 20, `2x e^(−n) − 2e^(−nx) + 1`, on `[0, 1]`.
pub fn p06n20<R: Real>(x: R) -> R {
    let n = int::<R>(20);
    R::TWO * x * Real::exp(-n) - R::TWO * Real::exp(-n * x) + R::ONE
}

/// Problem 7 with n = 10, `[1 + (1 − n)²] x − (1 − nx)²`, on `[0, 1]`.
pub fn p07n10<R: Real>(x: R) -> R {
    let n = int::<R>(10);
    let c = R::ONE - n;
    let t = R::ONE - n * x;
    (R::ONE + c * c) * x - t * t
}

/// Problem 8 with n = 10, `x² − (1 − x)^n`, on `[0, 1]`.
pub fn p08n10<R: Real>(x: R) -> R {
    x * x - Real::powi(R::ONE - x, 10)
}

/// Problem 9 with n = 1, `[1 + (1 − n)⁴] x − (1 − nx)⁴`, on `[0, 1]`.
pub fn p09n1<R: Real>(x: R) -> R {
    let n = R::ONE;
    (R::ONE + Real::powi(R::ONE - n, 4)) * x - Real::powi(R::ONE - n * x, 4)
}

/// Problem 10 with n = 5, `e^(−nx)(x − 1) + x^n`, on `[0, 1]`.
pub fn p10n5<R: Real>(x: R) -> R {
    let n = int::<R>(5);
    Real::exp(-n * x) * (x - R::ONE) + Real::powi(x, 5)
}

/// Problem 11 with n = 20, `(nx − 1)/((n − 1)x)`, on `[0.01, 1]`.
pub fn p11n20<R: Real>(x: R) -> R {
    let n = int::<R>(20);
    (n * x - R::ONE) / ((n - R::ONE) * x)
}

/// Problem 12 with n = 3, `x^(1/n) − n^(1/n)`, both roots by `cbrt`, on `[1, 100]`.
pub fn p12n3<R: Real>(x: R) -> R {
    Real::cbrt(x) - Real::cbrt(int::<R>(3))
}

/// Problem 13, `x e^(−1/x²)` (0 at x = 0), on `[−1, 4]`.
pub fn p13<R: Real>(x: R) -> R {
    if x == R::ZERO {
        R::ZERO
    } else {
        x * Real::exp(-(R::ONE / (x * x)))
    }
}

/// Problem 14, `(n/20)(x/1.5 + sin x − 1)` for x ≥ 0 and `−n/20` for x < 0, on `[−1e4, π/2]`.
pub fn p14<R: Real>(n: i32, x: R) -> R {
    let scale = int::<R>(n) / int::<R>(20);
    if x < R::ZERO {
        -scale
    } else {
        let one_half_3 = int::<R>(3) / R::TWO;
        scale * (x / one_half_3 + Real::sin(x) - R::ONE)
    }
}

/// Problem 15, `e^(((n + 1)x/2)·10³) − 1.859` on `[0, 2e-3/(1 + n)]`, `e − 1.859` above it and
/// `−0.859` for x < 0, on `[−1e4, 1e-4]`; the constant 1.859 formed as 1859/1000 (exact in f64
/// rounding; ROOTS-DD-APS-P15N30-ERR budget).
pub fn p15<R: Real>(n: i32, x: R) -> R {
    let c = int::<R>(1859) / int::<R>(1000); // lint: allow-literal(the constant 1.859 of APS 1995 Table I problem 15)
    let branch = R::from_f64(2e-3) / int::<R>(n + 1); // lint: allow-literal(the branch point 2e-3/(1 + n) of APS 1995 Table I problem 15)
    if x < R::ZERO {
        R::ONE - c
    } else if x <= branch {
        Real::exp(int::<R>(n + 1) * x * R::HALF * int::<R>(1000)) - c
    } else {
        Real::exp(R::ONE) - c
    }
}

/// `((x − 3)x + 3)x − 1`, the Horner form of `(x − 1)³` (ROOTS-*-CUBIC-EXPANDED-ERR).
pub fn cubic_expanded<R: Real>(x: R) -> R {
    let three = int::<R>(3);
    ((x - three) * x + three) * x - R::ONE
}

/// `t³` with `t = x − 1` (ROOTS-*-CUBIC-FACTORED-ERR).
pub fn cubic_factored<R: Real>(x: R) -> R {
    let t = x - R::ONE;
    t * t * t
}

/// `1/(x − 1)`, a sign change at a pole (ROOTS-*-POLE-ERR).
pub fn pole<R: Real>(x: R) -> R {
    R::ONE / (x - R::ONE)
}

/// `2⁻⁷⁰⁰(3x − 1)` (ROOTS-*-TINY-SCALE-ERR).
pub fn tiny_scale<R: Real>(x: R) -> R {
    R::from_f64(2.0_f64.powi(-700)) * (int::<R>(3) * x - R::ONE)
}

/// `1 + 2⁻⁸⁰` (ROOTS-DD-RESOLUTION-ERR).
pub fn resolution_root<R: Real>() -> R {
    R::from_parts(1.0, 2.0_f64.powi(-80))
}

/// `x − (1 + 2⁻⁸⁰)` (ROOTS-DD-RESOLUTION-ERR).
pub fn resolution<R: Real>(x: R) -> R {
    x - resolution_root::<R>()
}

// --- tolerances of the vector rows ------------------------------------------------------------

/// The f64 tolerance of the APS rows: abs_tol = 1e-15, rel_tol = 2 × 1.9073486328e-16 (APS 1995
/// criterion (25), the paper's machine epsilon as printed in the rows).
pub fn aps_tol_f64() -> Tolerance<f64> {
    let macheps_1995 = 1.907_348_632_8e-16; // lint: allow-literal(rel_tol of the ROOTS-F64-APS-*-ERR rows, 2 x 1.9073486328e-16)
    Tolerance::new(1e-15, 2.0 * macheps_1995) // lint: allow-literal(abs_tol = 1e-15 of the ROOTS-F64-APS-*-ERR rows)
}

/// The double-double tolerance of the APS and stress rows: abs_tol = 2⁻¹⁰⁰, rel_tol = 2⁻¹⁰⁴.
pub fn dd_tol<R: Real>() -> Tolerance<R> {
    Tolerance::new(
        R::from_f64(2.0_f64.powi(-100)),
        R::from_f64(2.0_f64.powi(-104)),
    )
}

/// The f64 tolerance of the stress rows: abs_tol = 2⁻⁵⁰, rel_tol = 2⁻⁵².
pub fn stress_tol_f64() -> Tolerance<f64> {
    Tolerance::new(2.0_f64.powi(-50), 2.0_f64.powi(-52))
}

// --- run records ------------------------------------------------------------------------------

/// Termination reasons accepted for a run (ROOTS-TERMINATION-MISMATCHES).
pub const WIDTH_OR_ZERO: &[Termination] = &[Termination::BracketWidth, Termination::ExactZero];
pub const ZERO_ONLY: &[Termination] = &[Termination::ExactZero];
pub const WIDTH_ONLY: &[Termination] = &[Termination::BracketWidth];

/// Largest error seen, with the case that produced it.
#[derive(Default)]
pub struct Worst {
    pub max: f64,
    pub case: String,
    pub count: usize,
}

impl Worst {
    pub fn see(&mut self, err: f64, case: impl FnOnce() -> String) {
        self.count += 1;
        if err.is_nan() || err > self.max {
            self.max = err;
            self.case = case();
        }
    }

    /// Print the maximum and assert it against vector `id` (the row's tolerance).
    pub fn assert_within(&self, id: &str) {
        let b = Bound::load(id);
        println!(
            "{id}: max {} {} over {} runs (bound {}), at {}",
            self.max,
            b.unit,
            self.count,
            b.allowed(),
            self.case
        );
        assert!(self.count > 0, "{id}: no run");
        assert!(
            !self.max.is_nan() && self.max <= b.allowed(),
            "{id}: max {} > bound {} at {}",
            self.max,
            b.allowed(),
            self.case
        );
    }
}

/// A one-line summary of a result for messages.
pub fn summary<R: Real>(r: &RootResult<R>) -> String {
    format!(
        "{:?} after {} of {} evaluations, x_hat {:?}, f {:?}, bracket [{:?}, {:?}]",
        r.termination,
        r.evaluations,
        r.cap,
        r.root.to_parts(),
        r.f_root.to_parts(),
        r.bracket.lo.to_parts(),
        r.bracket.hi.to_parts()
    )
}

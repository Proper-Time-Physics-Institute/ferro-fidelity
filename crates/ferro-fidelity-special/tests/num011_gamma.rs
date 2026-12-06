// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-011, API-002: ln |Γ| and Γ in double-double and f64 against the mpmath golden tables, at
//! the bounds pre-registered in `tests/vectors/special-functions.toml`, over each vector's domain
//! and in the quantity each vector names.
//!
//! Oracles (ADR-0008 option D1): astro-float has no gamma function, so the reference values are
//! the golden tables `tests/vectors/golden/{lngamma,gamma}.csv` (TST-006): every row in
//! double-double, the rows with zero trailing words in f64. astro-float (384 bits) only evaluates
//! the normalisations (ln of a reference value; for Γ at x < 0, ln |Γ(1 − x)| from the reference
//! by the reflection formula DLMF 5.5.3).
//!
//! Quantities:
//! * `SPECIAL-DD-LNGAMMA-ERR` (x > 0), `SPECIAL-DD-LNGAMMA-NEG-ERR` (x < 0): absolute error of
//!   ln |Γ| divided by max(1, |ln |Γ||), in u²; this is absolute near the zeros of ln Γ at 1 and 2;
//! * `SPECIAL-F64-LNGAMMA-ULP`: error in ulps of max(1, |ln |Γ||) (one ulp of 1, 2⁻⁵², where
//!   |ln |Γ|| < 1);
//! * `SPECIAL-DD-GAMMA-NORM-ERR` (x > 0): relative error of Γ divided by 1 + |ln Γ(x)|;
//!   `SPECIAL-DD-GAMMA-NEG-NORM-ERR` (x < 0): divided by 1 + |ln |Γ(1 − x)||, in u²;
//! * `SPECIAL-F64-GAMMA-ULP`: ulps of the exact result, results in the normal range.
//!
//! The largest error of each algorithmic region is printed as well (for the record in NUM-011's
//! notes); the assertions are per vector, over the vector's whole domain.
//!
//! Consistency checks that need no oracle (ADR-0008, NUM-011): Γ(n) = (n − 1)! exactly for small
//! n, Γ(½)² = π and the recurrence DLMF 5.5.1 within allowances derived from the registered
//! bounds alone, the special values, and the f64 rounding rule.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    reason = "test file: a failed unwrap is a test failure"
)]

mod common;

use astro_float::BigFloat;
use common::{
    Bound, P, RM, U2, Worst, big, big_dd, consts, golden, parse_dec, rel_u2, to_f64, ulp_err,
};
use ferro_fidelity_special::{DoubleDouble, Real, Special, gamma, ln_gamma, ln_gamma_signed};
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

type Dd = DoubleDouble;

/// Cases per property test.
const CASES: u32 = 512; // lint: allow-literal(proptest case count, not physical)
/// Exponent of the lower end of the positive domains, x ≥ 2⁻¹⁰⁰⁰.
const MIN_EXP: i32 = -1000;
/// Exponent of the upper end of the ln Γ domain, x ≤ 2¹⁰⁰⁰.
const LNGAMMA_MAX_EXP: i32 = 1000;
/// Lower end of the negative ln Γ domain (SPECIAL-DD-LNGAMMA-NEG-ERR).
const LNGAMMA_NEG_MIN: f64 = -1000.0; // lint: allow-literal(domain endpoint stated in the quantity of SPECIAL-DD-LNGAMMA-NEG-ERR)
/// Upper end of the positive Γ domain (SPECIAL-DD-GAMMA-NORM-ERR).
const GAMMA_MAX: f64 = 169.0; // lint: allow-literal(domain endpoint stated in the quantity of SPECIAL-DD-GAMMA-NORM-ERR)
/// Lower end of the negative Γ domain (SPECIAL-DD-GAMMA-NEG-NORM-ERR).
const GAMMA_NEG_MIN: f64 = -150.0; // lint: allow-literal(domain endpoint stated in the quantity of SPECIAL-DD-GAMMA-NEG-NORM-ERR)
/// Exponent of the smallest distance from a negative integer, 2⁻³⁰.
const POLE_EXP: i32 = -30;
/// Switch points of the algorithm (ADR-0008), for the per-region record only.
const STIRLING_FROM: f64 = 20.0; // lint: allow-literal(ADR-0008 switch point x = 20)
const REFLECT_BELOW: f64 = -20.0; // lint: allow-literal(ADR-0008 switch point x = -20)
/// Γ(n) = (n − 1)! is checked exactly up to here (every factorial up to 22! is a binary64 number).
const EXACT_FACTORIAL_MAX: u32 = 23;
/// Binary64 significand width (an ulp of 1 is 2^(1 − 53)).
const SIGNIFICAND_BITS: i32 = 53;

/// `2ⁿ` exactly.
fn pow2(n: i32) -> f64 {
    2.0_f64.powi(n)
}

/// Run `cases` deterministic cases of `strategy`.
fn run<S: Strategy>(cases: u32, strategy: S, mut f: impl FnMut(S::Value))
where
    S::Value: std::fmt::Debug + Clone,
{
    let cfg = Config {
        cases,
        failure_persistence: None,
        ..Config::default()
    };
    let mut runner =
        TestRunner::new_with_rng(cfg, TestRng::deterministic_rng(RngAlgorithm::ChaCha));
    for _ in 0..cases {
        f(strategy.new_tree(&mut runner).unwrap().current());
    }
}

/// True when the exact value is in the binary64 normal range (where the f64 Γ vector applies).
fn normal_range(exact: &BigFloat) -> bool {
    !exact.is_zero() && exact.abs().cmp(&big(f64::MIN_POSITIVE)).unwrap() >= 0
}

/// max(1, |v|) of a reference value, as a `BigFloat`.
fn max_one(v: &BigFloat) -> BigFloat {
    let a = v.abs();
    if a.cmp(&big(1.0)).unwrap() >= 0 {
        a
    } else {
        big(1.0)
    }
}

/// Absolute error of `computed` divided by max(1, |exact|), in u².
fn abs_norm_u2(computed: &BigFloat, exact: &BigFloat) -> f64 {
    let d = computed.sub(exact, P, RM).abs();
    to_f64(&d.div(&max_one(exact), P, RM)) / U2
}

/// Error of an f64 result in ulps of max(1, |exact|).
fn ulp_max_one(computed: f64, exact: &BigFloat) -> f64 {
    if exact.abs().cmp(&big(1.0)).unwrap() >= 0 {
        return ulp_err(computed, exact);
    }
    if !computed.is_finite() {
        return f64::INFINITY;
    }
    let d = big(computed).sub(exact, P, RM).abs();
    to_f64(&d) / pow2(1 - SIGNIFICAND_BITS)
}

/// The algorithmic region of x (ADR-0008), for the per-region record.
fn region(x: Dd) -> &'static str {
    if x > Dd::ZERO {
        if x <= Dd::HALF {
            "(0, 1/2]"
        } else if x < Dd::ONE {
            "(1/2, 1)"
        } else if x <= Dd::TWO {
            "[1, 2] (series around 1 and 2)"
        } else if x < Dd::from_f64(STIRLING_FROM) {
            "(2, 20) (downward recurrence)"
        } else {
            "[20, inf) (Stirling)"
        }
    } else if x >= Dd::from_f64(REFLECT_BELOW) {
        "[-20, 0) (upward recurrence)"
    } else {
        "(-inf, -20) (reflection)"
    }
}

/// Worst errors per region, printed in a fixed order.
#[derive(Default)]
struct Regions(Vec<(&'static str, Worst)>);

impl Regions {
    fn see(&mut self, name: &'static str, err: f64, case: impl FnOnce() -> String) {
        if let Some((_, w)) = self.0.iter_mut().find(|(n, _)| *n == name) {
            w.see(err, case);
        } else {
            let mut w = Worst::default();
            w.see(err, case);
            self.0.push((name, w));
        }
    }

    fn print(&self, what: &str) {
        for (name, w) in &self.0 {
            println!(
                "{what} {name}: max {} over {} cases, at {}",
                w.max, w.count, w.case
            );
        }
    }
}

/// Distance of x from the nearest integer is at least 2⁻³⁰ (negative domains).
fn far_from_integer(x: Dd) -> bool {
    (x - Real::round(x)).abs() >= Dd::from_f64(pow2(POLE_EXP))
}

// --- golden tables ----------------------------------------------------------------------------

/// The worst errors over golden table `lngamma`: (double-double x > 0, double-double x < 0, f64).
fn lngamma_golden() -> (Worst, Worst, Worst) {
    let mut cc = consts();
    let (mut wp, mut wn, mut w64) = (Worst::default(), Worst::default(), Worst::default());
    let mut regions = Regions::default();
    for row in golden("lngamma", 1) {
        let exact = parse_dec(&row.reference, &mut cc);
        let x = row.dd()[0];
        let err = abs_norm_u2(&big_dd(ln_gamma(x)), &exact);
        let case = || format!("{:?}", row.args);
        if x > Dd::ZERO {
            assert!(x >= Dd::from_f64(pow2(MIN_EXP)) && x <= Dd::from_f64(pow2(LNGAMMA_MAX_EXP)));
            wp.see(err, case);
        } else {
            assert!(x >= Dd::from_f64(LNGAMMA_NEG_MIN) && far_from_integer(x));
            wn.see(err, case);
        }
        regions.see(region(x), err, || format!("{:?}", row.args));
        if let Some(a) = row.f64s() {
            w64.see(ulp_max_one(ln_gamma(a[0]), &exact), || format!("{a:?}"));
        }
    }
    regions.print("ln Gamma (u^2, absolute / max(1, |ln Gamma|))");
    (wp, wn, w64)
}

/// ln |Γ(1 − x)| for x < 0 from the reference Γ(x), by DLMF 5.5.3:
/// |Γ(1 − x)| = π/(|sin πx| |Γ(x)|) (384 bits; only the normalisation of the Γ vector).
fn ln_abs_gamma_one_minus(x: Dd, gx: &BigFloat, cc: &mut astro_float::Consts) -> BigFloat {
    let pi = cc.pi(P, RM);
    let s = pi.mul(&big_dd(x), P, RM).sin(P, RM, cc).abs();
    pi.div(&s.mul(&gx.abs(), P, RM), P, RM).ln(P, RM, cc)
}

/// The worst errors over golden table `gamma`: (double-double x > 0, double-double x < 0, f64).
fn gamma_golden() -> (Worst, Worst, Worst) {
    let mut cc = consts();
    let (mut wp, mut wn, mut w64) = (Worst::default(), Worst::default(), Worst::default());
    let mut regions = Regions::default();
    for row in golden("gamma", 1) {
        let exact = parse_dec(&row.reference, &mut cc);
        let x = row.dd()[0];
        let rel = rel_u2(&big_dd(gamma(x)), &exact);
        let case = || format!("{:?}", row.args);
        let err = if x > Dd::ZERO {
            assert!(x >= Dd::from_f64(pow2(MIN_EXP)) && x <= Dd::from_f64(GAMMA_MAX));
            let l = to_f64(&exact.abs().ln(P, RM, &mut cc)).abs();
            let e = rel / (1.0 + l);
            wp.see(e, case);
            e
        } else {
            assert!(x >= Dd::from_f64(GAMMA_NEG_MIN) && far_from_integer(x));
            let l = to_f64(&ln_abs_gamma_one_minus(x, &exact, &mut cc)).abs();
            let e = rel / (1.0 + l);
            wn.see(e, case);
            e
        };
        regions.see(region(x), err, || format!("{:?}", row.args));
        if let Some(a) = row.f64s().filter(|_| normal_range(&exact)) {
            w64.see(ulp_err(gamma(a[0]), &exact), || format!("{a:?}"));
        }
    }
    regions.print("Gamma (u^2, relative / normalisation)");
    (wp, wn, w64)
}

/// Double-double ln Γ over the golden table, x > 0 (2⁻¹⁰⁰⁰ ≤ x ≤ 2¹⁰⁰⁰), absolute error divided
/// by max(1, |ln Γ|).
///
/// Verifies: NUM-011
#[test]
fn lngamma_dd_against_golden_table() {
    lngamma_golden().0.assert_within("SPECIAL-DD-LNGAMMA-ERR");
}

/// Double-double ln |Γ| over the golden table, −1000 ≤ x < 0 at distance ≥ 2⁻³⁰ from an integer.
///
/// Verifies: NUM-011
#[test]
fn lngamma_neg_dd_against_golden_table() {
    lngamma_golden()
        .1
        .assert_within("SPECIAL-DD-LNGAMMA-NEG-ERR");
}

/// f64 ln |Γ| over the golden table's binary64 rows, in ulps of max(1, |ln |Γ||).
///
/// Verifies: NUM-011, API-002
#[test]
fn lngamma_f64_against_golden_table() {
    lngamma_golden().2.assert_within("SPECIAL-F64-LNGAMMA-ULP");
}

/// Double-double Γ over the golden table, x > 0 (2⁻¹⁰⁰⁰ ≤ x ≤ 169).
///
/// Verifies: NUM-011
#[test]
fn gamma_dd_against_golden_table() {
    gamma_golden().0.assert_within("SPECIAL-DD-GAMMA-NORM-ERR");
}

/// Double-double Γ over the golden table, −150 ≤ x < 0 at distance ≥ 2⁻³⁰ from an integer.
///
/// Verifies: NUM-011
#[test]
fn gamma_neg_dd_against_golden_table() {
    gamma_golden()
        .1
        .assert_within("SPECIAL-DD-GAMMA-NEG-NORM-ERR");
}

/// f64 Γ over the golden table's binary64 rows, results in the normal range.
///
/// Verifies: NUM-011, API-002
#[test]
fn gamma_f64_against_golden_table() {
    gamma_golden().2.assert_within("SPECIAL-F64-GAMMA-ULP");
}

// --- consistency checks -----------------------------------------------------------------------

/// Γ(n) = (n − 1)! exactly for 1 ≤ n ≤ 23 in both precisions, the factorial formed here by exact
/// binary64 products (NUM-011 acceptance; DLMF 5.4.1).
///
/// Verifies: NUM-011
#[test]
fn gamma_of_small_integers_is_the_exact_factorial() {
    let mut fact = 1.0_f64;
    for n in 1..=EXACT_FACTORIAL_MAX {
        let x = f64::from(n);
        assert_eq!(gamma(x), fact, "Gamma({n})");
        assert_eq!(gamma(Dd::from_f64(x)), Dd::from_f64(fact), "Gamma({n})");
        fact *= x;
    }
}

/// Γ(½)² = π within the registered bound (NUM-011 acceptance; DLMF 5.4.6): the relative error of
/// the square is at most twice that of Γ(½), `2 B (1 + |ln Γ(½)|)`, plus the product (5 u²).
///
/// Verifies: NUM-011
#[test]
fn gamma_of_one_half_squared_is_pi() {
    let b = Bound::load("SPECIAL-DD-GAMMA-NORM-ERR").allowed();
    let g = gamma(Dd::HALF);
    let norm = 1.0 + ln_gamma(Dd::HALF).abs().to_f64();
    let product = 5.0;
    let err = rel_u2(&big_dd(g * g), &big_dd(Dd::PI));
    let allowed = 2.0_f64.mul_add(b * norm, product);
    println!("Gamma(1/2)^2 - pi: {err} u^2 relative (allowed {allowed})");
    assert!(err <= allowed);
    let gf: f64 = gamma(0.5);
    assert_eq!(gf, g.to_f64());
}

/// A double-double with leading word `hi` and a random trailing word, `|lo| < ulp(hi)/4`.
fn with_lo(hi: f64, t: f64) -> Dd {
    Dd::from_parts(hi, hi * t * f64::EPSILON / 8.0)
}

/// The recurrence ln |Γ(x + 1)| = ln |Γ(x)| + ln |x| (DLMF 5.5.1) within the registered bounds:
/// the deviation is at most `B₊ max(1, |ln Γ(x + 1)|) + B max(1, |ln |Γ(x)||)` (B = the bound of
/// the sign of x) plus the logarithm (128 u² |ln |x||, REAL-DD-LN-REL-ERR) and the rounding of the
/// sums (8 u² of the largest term). x + 1 is exact for the inputs drawn (binary64 x in [−20, 40]).
///
/// Verifies: NUM-011
#[test]
fn ln_gamma_satisfies_the_recurrence() {
    let b_pos = Bound::load("SPECIAL-DD-LNGAMMA-ERR").allowed();
    let b_neg = Bound::load("SPECIAL-DD-LNGAMMA-NEG-ERR").allowed();
    let b_ln = Bound::load("REAL-DD-LN-REL-ERR").allowed();
    let sums = 8.0;
    let mut w = Worst::default();
    let xs = (REFLECT_BELOW..2.0 * STIRLING_FROM, -1.0_f64..1.0);
    run(CASES, xs, |(h, t)| {
        let x = if h > 0.0 {
            with_lo(h, t)
        } else {
            Dd::from_f64(h)
        };
        if !far_from_integer(x) && x < Dd::ZERO {
            return;
        }
        let (l0, l1, lx) = (ln_gamma(x), ln_gamma(x + Dd::ONE), x.abs().ln());
        let m = |v: Dd| v.abs().to_f64().max(1.0);
        let b0 = if x > Dd::ZERO { b_pos } else { b_neg };
        let b1 = if x + Dd::ONE > Dd::ZERO { b_pos } else { b_neg };
        let largest = m(l0).max(m(l1)).max(m(lx));
        let allowed = b1.mul_add(
            m(l1),
            b0.mul_add(m(l0), b_ln.mul_add(lx.abs().to_f64(), sums * largest)),
        );
        let dev = (l1 - l0 - lx).abs().to_f64() / U2;
        w.see(dev / allowed, || format!("{x:?}"));
    });
    println!(
        "recurrence: largest deviation {} of the allowance over {} cases, at {}",
        w.max, w.count, w.case
    );
    assert!(w.max <= 1.0, "recurrence too far at {}", w.case);
}

// --- special values and the f64 rounding rule (API-002) ---------------------------------------

fn special_values<T: Special>() {
    let (z, one, two) = (T::ZERO, T::ONE, T::TWO);
    let (inf, nan) = (T::from_f64(f64::INFINITY), T::from_f64(f64::NAN));
    let neg_zero = T::from_f64(-0.0);
    // ln Γ(1) = ln Γ(2) = 0; Γ(1) = Γ(2) = 1.
    assert!(ln_gamma(one) == z && ln_gamma(two) == z);
    assert!(gamma(one) == one && gamma(two) == one);
    // Γ(±0) = ±∞, ln |Γ(±0)| = +∞ with the sign of Γ.
    assert!(gamma(z) == inf && gamma(neg_zero) == -inf);
    assert_eq!(ln_gamma_signed(z), (inf, one));
    assert_eq!(ln_gamma_signed(neg_zero), (inf, -one));
    // Negative integers: Γ is NaN, ln |Γ| is +∞, the sign NaN.
    for n in [-one, -two, T::from_f64(LNGAMMA_NEG_MIN)] {
        assert!(gamma(n).is_nan());
        let (v, s) = ln_gamma_signed(n);
        assert!(v == inf && s.is_nan());
    }
    // ±∞ and NaN.
    assert!(gamma(inf) == inf && ln_gamma_signed(inf) == (inf, one));
    assert!(gamma(-inf).is_nan() && ln_gamma(-inf).is_nan());
    assert!(gamma(nan).is_nan() && ln_gamma(nan).is_nan() && ln_gamma_signed(nan).1.is_nan());
    // Signs of Γ on (−1, 0), (−2, −1), (−3, −2).
    let half = T::HALF;
    assert!(gamma(-half) < z && ln_gamma_signed(-half).1 == -one);
    assert!(gamma(-one - half) > z && ln_gamma_signed(-one - half).1 == one);
    assert!(gamma(-two - half) < z && ln_gamma_signed(-two - half).1 == -one);
}

/// The special values of ADR-0008 and NUM-011 and the documented domain errors, in both
/// precisions.
///
/// Verifies: API-002, NUM-011
#[test]
fn special_values_in_both_precisions() {
    special_values::<f64>();
    special_values::<DoubleDouble>();
}

/// Beyond the domains: Γ overflows to +∞ and underflows to ±0 without NaN, ln Γ stays finite up
/// to its overflow, and nothing panics on extreme binary64 inputs.
///
/// Verifies: API-002, NUM-011
#[test]
fn outside_the_domains_results_are_finite_or_documented() {
    let tiny = f64::from_bits(1);
    assert_eq!(gamma(GAMMA_MAX * 2.0), f64::INFINITY);
    assert_eq!(gamma(tiny), f64::INFINITY);
    assert_eq!(gamma(-tiny), f64::NEG_INFINITY);
    assert_eq!(gamma(Dd::from_f64(-tiny)).to_f64(), f64::NEG_INFINITY);
    assert_eq!(ln_gamma(f64::MAX), f64::INFINITY);
    let big_x = pow2(LNGAMMA_MAX_EXP + 1);
    assert!(ln_gamma(big_x).is_finite() && ln_gamma(big_x) > big_x);
    assert!(ln_gamma(tiny).is_finite() && ln_gamma(-tiny).is_finite());
    // Below −150: ±exp(ln |Γ|), underflowing to ±0 with the sign of Γ.
    let far = LNGAMMA_NEG_MIN + 0.5;
    let g = gamma(far);
    assert!(g == 0.0 && g.is_sign_positive() == (ln_gamma_signed(far).1 > 0.0));
    let near = 2.0_f64.mul_add(GAMMA_NEG_MIN, 0.5);
    assert!(gamma(near) == 0.0 && ln_gamma(near).is_finite());
    for x in [f64::MAX, -f64::MAX, f64::MIN_POSITIVE, -f64::MIN_POSITIVE] {
        let _ = (
            gamma(x),
            ln_gamma(x),
            gamma(Dd::from_f64(x)),
            ln_gamma(Dd::from_f64(x)),
        );
    }
}

/// For random binary64 inputs in each stated domain, the f64 result is the double-double result
/// rounded once to nearest, bit for bit.
///
/// Verifies: API-002
#[test]
fn f64_is_the_double_double_result_rounded_once() {
    let d = Dd::from_f64;
    let same = |a: f64, b: Dd| a.to_bits() == b.to_f64().to_bits() || (a.is_nan() && b.is_nan());
    let mut checked = 0;
    let xs = prop_oneof![
        (MIN_EXP..LNGAMMA_MAX_EXP, 0.0_f64..1.0).prop_map(|(e, f)| pow2(e) * (1.0 + f)),
        LNGAMMA_NEG_MIN..GAMMA_MAX,
    ];
    run(CASES, xs, |x| {
        assert!(same(ln_gamma(x), ln_gamma(d(x))), "ln Gamma {x}");
        let (v, s) = ln_gamma_signed(x);
        let (vd, sd) = ln_gamma_signed(d(x));
        assert!(same(v, vd) && same(s, sd), "ln Gamma signed {x}");
        assert!(same(gamma(x), gamma(d(x))), "Gamma {x}");
        checked += 1;
    });
    assert_eq!(checked, CASES);
}

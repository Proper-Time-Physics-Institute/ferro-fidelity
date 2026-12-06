// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-009, NUM-010, API-002: erf, erfc, Φ and Φ⁻¹ in double-double and f64 against the mpmath
//! golden tables, at the bounds pre-registered in `tests/vectors/special-functions.toml`, over each
//! vector's domain and sub-domain.
//!
//! Oracles (ADR-0008 option D1): astro-float has none of these functions, so the reference values
//! are the golden tables `tests/vectors/golden/{erf,erfc,ncdf,ncdf_inv}.csv` (TST-006): every row
//! in double-double, the rows with zero trailing words in f64. The erfc table covers both
//! sub-domains (x ≤ 6 and 6 < x ≤ 25), the Φ table both sub-domains (x ≥ −8 and −35 ≤ x < −8),
//! and the Φ⁻¹ table both tails down to min(p, 1 − p) = 2⁻⁸⁹⁰ (the upper tail as the double words
//! (1, −q)).
//!
//! Consistency checks that need no oracle (ADR-0008): erf(−x) = −erf(x) exactly,
//! erf + erfc = 1 and Φ(Φ⁻¹(p)) = p within tolerances derived from the registered bounds alone
//! (each test states the derivation), the special values, and the f64 rounding rule.
//!
//! Error units: `u² = 2⁻¹⁰⁶` relative for double-double (Φ⁻¹: relative in x); ulp of the exact
//! result for f64, rows whose exact result is in the binary64 normal range.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    reason = "test file: a failed unwrap is a test failure; erf, erfc are mathematical names"
)]

mod common;

use astro_float::BigFloat;
use common::{Bound, U2, Worst, big, big_dd, consts, golden, parse_dec, rel_u2, ulp_err};
use ferro_fidelity_special::{DoubleDouble, Real, Special, erf, erfc, norm_cdf, norm_inv};
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

/// Cases per property test (identities only, no oracle).
const CASES: u32 = 1024; // lint: allow-literal(proptest case count, not physical)
/// Cases of the Φ(Φ⁻¹(p)) round trip (one inverse each).
const CASES_ROUND_TRIP: u32 = 256; // lint: allow-literal(proptest case count, not physical)
/// Upper end of the first erfc sub-domain (SPECIAL-DD-ERFC-REL-ERR).
const ERFC_CORE_MAX: f64 = 6.0;
/// Upper end of the erfc domain (SPECIAL-DD-ERFC-TAIL-REL-ERR).
const ERFC_TAIL_MAX: f64 = 25.0; // lint: allow-literal(domain endpoint stated in the quantity of SPECIAL-DD-ERFC-TAIL-REL-ERR)
/// Lower end of the first Φ sub-domain (SPECIAL-DD-NCDF-REL-ERR).
const NCDF_CORE_MIN: f64 = -8.0;
/// Lower end of the Φ domain (SPECIAL-DD-NCDF-TAIL-REL-ERR).
const NCDF_TAIL_MIN: f64 = -35.0; // lint: allow-literal(domain endpoint stated in the quantity of SPECIAL-DD-NCDF-TAIL-REL-ERR)
/// Exponent of the lower end of the erf domain, |x| ≥ 2⁻⁹⁰⁰.
const ERF_MIN_EXP: i32 = -900;
/// Exponent of the lower end of the Φ⁻¹ domain, min(p, 1 − p) ≥ 2⁻⁸⁹⁰.
const NCDFINV_MIN_EXP: i32 = -890;

type Dd = DoubleDouble;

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

/// True when the exact value is in the binary64 normal range (where the f64 vectors apply).
fn normal_range(exact: &BigFloat) -> bool {
    !exact.is_zero() && exact.abs().cmp(&big(f64::MIN_POSITIVE)).unwrap() >= 0
}

/// `2ⁿ` exactly.
fn pow2(n: i32) -> f64 {
    2.0_f64.powi(n)
}

// --- golden tables ----------------------------------------------------------------------------

/// The worst errors over golden table `erf`: (double-double, f64).
fn erf_golden() -> (Worst, Worst) {
    let mut cc = consts();
    let (mut wd, mut w64) = (Worst::default(), Worst::default());
    for row in golden("erf", 1) {
        let exact = parse_dec(&row.reference, &mut cc);
        let x = row.dd()[0];
        assert!(x == Dd::ZERO || x.abs() >= Dd::from_f64(pow2(ERF_MIN_EXP)));
        wd.see(rel_u2(&big_dd(erf(x)), &exact), || {
            format!("{:?}", row.args)
        });
        if let Some(a) = row.f64s().filter(|_| normal_range(&exact)) {
            w64.see(ulp_err(erf(a[0]), &exact), || format!("{a:?}"));
        }
    }
    (wd, w64)
}

/// The worst errors over golden table `erfc`: (double-double x ≤ 6, double-double 6 < x ≤ 25,
/// f64).
fn erfc_golden() -> (Worst, Worst, Worst) {
    let mut cc = consts();
    let (mut wc, mut wt, mut w64) = (Worst::default(), Worst::default(), Worst::default());
    for row in golden("erfc", 1) {
        let exact = parse_dec(&row.reference, &mut cc);
        let x = row.dd()[0];
        assert!(x <= Dd::from_f64(ERFC_TAIL_MAX));
        let w = if x <= Dd::from_f64(ERFC_CORE_MAX) {
            &mut wc
        } else {
            &mut wt
        };
        w.see(rel_u2(&big_dd(erfc(x)), &exact), || {
            format!("{:?}", row.args)
        });
        if let Some(a) = row.f64s().filter(|_| normal_range(&exact)) {
            w64.see(ulp_err(erfc(a[0]), &exact), || format!("{a:?}"));
        }
    }
    (wc, wt, w64)
}

/// The worst errors over golden table `ncdf`: (double-double x ≥ −8, double-double
/// −35 ≤ x < −8, f64).
fn ncdf_golden() -> (Worst, Worst, Worst) {
    let mut cc = consts();
    let (mut wc, mut wt, mut w64) = (Worst::default(), Worst::default(), Worst::default());
    for row in golden("ncdf", 1) {
        let exact = parse_dec(&row.reference, &mut cc);
        let x = row.dd()[0];
        assert!(x >= Dd::from_f64(NCDF_TAIL_MIN));
        let w = if x >= Dd::from_f64(NCDF_CORE_MIN) {
            &mut wc
        } else {
            &mut wt
        };
        w.see(rel_u2(&big_dd(norm_cdf(x)), &exact), || {
            format!("{:?}", row.args)
        });
        if let Some(a) = row.f64s().filter(|_| normal_range(&exact)) {
            w64.see(ulp_err(norm_cdf(a[0]), &exact), || format!("{a:?}"));
        }
    }
    (wc, wt, w64)
}

/// The worst errors over golden table `ncdf_inv`: (double-double, relative in x; f64), and the
/// smallest min(p, 1 − p) of each tail seen (lower, upper), to show the depth reached.
fn ncdf_inv_golden() -> (Worst, Worst, f64, f64) {
    let mut cc = consts();
    let (mut wd, mut w64) = (Worst::default(), Worst::default());
    let (mut low, mut high) = (Dd::HALF, Dd::HALF);
    for row in golden("ncdf_inv", 1) {
        let exact = parse_dec(&row.reference, &mut cc);
        let p = row.dd()[0];
        let q = if p < Dd::HALF { p } else { Dd::ONE - p };
        assert!(q >= Dd::from_f64(pow2(NCDFINV_MIN_EXP)));
        if p < Dd::HALF {
            low = low.min(q);
        } else {
            high = high.min(q);
        }
        wd.see(rel_u2(&big_dd(norm_inv(p)), &exact), || {
            format!("{:?}", row.args)
        });
        if let Some(a) = row.f64s().filter(|_| normal_range(&exact)) {
            w64.see(ulp_err(norm_inv(a[0]), &exact), || format!("{a:?}"));
        }
    }
    (wd, w64, low.to_f64(), high.to_f64())
}

/// Double-double erf over the golden table (domain x = 0 or |x| ≥ 2⁻⁹⁰⁰).
///
/// Verifies: NUM-009
#[test]
fn erf_dd_against_golden_table() {
    erf_golden().0.assert_within("SPECIAL-DD-ERF-REL-ERR");
}

/// f64 erf over the golden table's binary64 rows.
///
/// Verifies: NUM-009, API-002
#[test]
fn erf_f64_against_golden_table() {
    erf_golden().1.assert_within("SPECIAL-F64-ERF-ULP");
}

/// Double-double erfc over the golden table, per sub-domain (x ≤ 6; 6 < x ≤ 25).
///
/// Verifies: NUM-009
#[test]
fn erfc_dd_against_golden_table() {
    let (wc, wt, _) = erfc_golden();
    wc.assert_within("SPECIAL-DD-ERFC-REL-ERR");
    wt.assert_within("SPECIAL-DD-ERFC-TAIL-REL-ERR");
}

/// f64 erfc over the golden table's binary64 rows (x ≤ 25).
///
/// Verifies: NUM-009, API-002
#[test]
fn erfc_f64_against_golden_table() {
    erfc_golden().2.assert_within("SPECIAL-F64-ERFC-ULP");
}

/// Double-double Φ over the golden table, per sub-domain (x ≥ −8; −35 ≤ x < −8).
///
/// Verifies: NUM-010
#[test]
fn ncdf_dd_against_golden_table() {
    let (wc, wt, _) = ncdf_golden();
    wc.assert_within("SPECIAL-DD-NCDF-REL-ERR");
    wt.assert_within("SPECIAL-DD-NCDF-TAIL-REL-ERR");
}

/// f64 Φ over the golden table's binary64 rows (x ≥ −35).
///
/// Verifies: NUM-010, API-002
#[test]
fn ncdf_f64_against_golden_table() {
    ncdf_golden().2.assert_within("SPECIAL-F64-NCDF-ULP");
}

/// Double-double Φ⁻¹ over the golden table, relative in x, in both tails down to
/// min(p, 1 − p) = 2⁻⁸⁹⁰.
///
/// Verifies: NUM-010
#[test]
fn ncdf_inv_dd_against_golden_table() {
    let (wd, _, low, high) = ncdf_inv_golden();
    println!("deepest tails reached: p = {low:e}, 1 - p = {high:e}");
    assert_eq!(
        low.to_bits(),
        pow2(NCDFINV_MIN_EXP).to_bits(),
        "lower tail not reached"
    );
    assert!(
        high < pow2(NCDFINV_MIN_EXP / 2),
        "upper tail not reached deeply"
    );
    wd.assert_within("SPECIAL-DD-NCDFINV-REL-ERR");
}

/// f64 Φ⁻¹ over the golden table's binary64 rows.
///
/// Verifies: NUM-010, API-002
#[test]
fn ncdf_inv_f64_against_golden_table() {
    ncdf_inv_golden().1.assert_within("SPECIAL-F64-NCDFINV-ULP");
}

// --- consistency checks -----------------------------------------------------------------------

/// A double-word with leading word `hi` and a random trailing word, `|lo| < ulp(hi)/4`.
fn with_lo(hi: f64, t: f64) -> Dd {
    Dd::from_parts(hi, hi * t * f64::EPSILON / 8.0)
}

/// Double-double arguments over the erfc domain, both signs, with trailing words.
fn x_dd() -> BoxedStrategy<Dd> {
    prop_oneof![
        3 => (-ERFC_CORE_MAX..ERFC_CORE_MAX, -1.0_f64..1.0).prop_map(|(h, t)| with_lo(h, t)),
        1 => (ERFC_CORE_MAX..ERFC_TAIL_MAX, -1.0_f64..1.0).prop_map(|(h, t)| with_lo(h, t)),
    ]
    .boxed()
}

/// erf is odd bit for bit, and erf + erfc = 1 within the registered bounds: in double-double the
/// computed sum differs from 1 by at most `B_erf·erf + B_erfc·erfc` (u², each value's relative
/// bound times its magnitude) plus the rounding of the sum and of the difference, bounded by
/// another `B_erf + B_erfc` u² here, since `erf + erfc = 1`.
///
/// Verifies: NUM-009
#[test]
fn erf_is_odd_and_erf_plus_erfc_is_one() {
    let b_erf = Bound::load("SPECIAL-DD-ERF-REL-ERR").allowed();
    let b_erfc = Bound::load("SPECIAL-DD-ERFC-TAIL-REL-ERR").allowed();
    let mut w = Worst::default();
    run(CASES, x_dd(), |x| {
        assert_eq!(erf(-x), -erf(x), "{x:?}");
        let (e, c) = (erf(x), erfc(x));
        let allowed = b_erf.mul_add(e.abs().to_f64(), b_erfc.mul_add(c.to_f64(), b_erf + b_erfc));
        let dev = ((e + c - Dd::ONE).abs().to_f64() / U2) / allowed;
        w.see(dev, || format!("{x:?}"));
    });
    println!(
        "erf + erfc - 1: largest deviation {} of the allowance over {} cases, at {}",
        w.max, w.count, w.case
    );
    assert!(w.max <= 1.0, "erf + erfc - 1 too large at {}", w.case);
}

/// Probabilities over the Φ⁻¹ domain: log-uniform in both tails to 2⁻⁸⁹⁰ (the upper one as the
/// double words (1, −q)), uniform in (0, 1).
fn p_dd() -> BoxedStrategy<Dd> {
    let tail = (NCDFINV_MIN_EXP..-1, 0.0_f64..1.0).prop_map(|(e, f)| pow2(e) * (1.0 + f));
    prop_oneof![
        2 => tail.clone().prop_map(Dd::from_f64),
        2 => tail.prop_map(|q| Dd::ONE - Dd::from_f64(q)),
        1 => (0.0_f64..1.0, -1.0_f64..1.0)
            .prop_filter("p > 0", |(p, _)| *p > 0.0)
            .prop_map(|(p, t)| with_lo(p, t)),
    ]
    .boxed()
}

/// Φ(Φ⁻¹(p)) = p within the registered bounds (ADR-0008 consistency check). With x = Φ⁻¹(p) and
/// q = min(p, 1 − p), the computed Φ(x̂) (Φ(x̂) for p < ½; 1 − Φ(x̂) = Φ(−x̂) for p > ½) differs
/// from q relatively by at most `B_Φ + κ·B_inv`, where `B_inv` is the relative bound of Φ⁻¹ in
/// x, `κ = |x| φ(x)/Φ(−|x|)` the relative condition number of Φ at −|x| (evaluated from the
/// computed values), and `B_Φ` the Φ bound of the sub-domain of −|x|.
///
/// Verifies: NUM-010
#[test]
fn ncdf_of_ncdf_inv_round_trips() {
    let b_inv = Bound::load("SPECIAL-DD-NCDFINV-REL-ERR").allowed();
    let b_core = Bound::load("SPECIAL-DD-NCDF-REL-ERR").allowed();
    let b_tail = Bound::load("SPECIAL-DD-NCDF-TAIL-REL-ERR").allowed();
    let sqrt_2pi = (Dd::PI.scale(2.0)).sqrt();
    let mut w = Worst::default();
    run(CASES_ROUND_TRIP, p_dd(), |p| {
        let q = if p < Dd::HALF { p } else { Dd::ONE - p };
        let x = norm_inv(p);
        let neg = -x.abs();
        let phi_q = norm_cdf(neg);
        let pdf = (-(neg * neg).scale(0.5)).exp() / sqrt_2pi;
        let kappa = (neg.abs() * pdf / phi_q).to_f64();
        let b_phi = if neg >= Dd::from_f64(NCDF_CORE_MIN) {
            b_core
        } else {
            b_tail
        };
        let err = rel_u2(&big_dd(phi_q), &big_dd(q));
        w.see(err / kappa.mul_add(b_inv, b_phi), || format!("{p:?}"));
    });
    println!(
        "Phi(Phi^-1(p)): largest error {} of the allowance over {} cases, at {}",
        w.max, w.count, w.case
    );
    assert!(w.max <= 1.0, "round trip too far at {}", w.case);
}

/// Symmetry of Φ⁻¹ on binary64 probabilities: Φ⁻¹(1 − p) = −Φ⁻¹(p) bit for bit when p and 1 − p
/// are both binary64 (here p in [½, 1), where 1 − p is exact by Sterbenz's lemma): the tail form
/// uses only 1 − p and q = 1 − (1 − p) = p, the central one p − ½ = −((1 − p) − ½), both exact.
///
/// Verifies: NUM-010
#[test]
fn ncdf_inv_is_antisymmetric() {
    run(CASES_ROUND_TRIP, 0.5_f64..1.0, |p| {
        let q = 1.0 - p;
        assert_eq!(norm_inv(q), -norm_inv(p), "{p}");
        let (dp, dq) = (Dd::from_f64(p), Dd::from_f64(q));
        assert_eq!(norm_inv(dq), -norm_inv(dp), "{p}");
    });
}

// --- special values and the f64 rounding rule (API-002) ---------------------------------------

fn special_values<T: Special>() {
    let (z, one, half, two) = (T::ZERO, T::ONE, T::HALF, T::TWO);
    let (inf, nan) = (T::from_f64(f64::INFINITY), T::from_f64(f64::NAN));
    let neg_zero = T::from_f64(-0.0);
    let is_zero_with_sign = |v: T, neg: bool| v == z && v.to_f64().is_sign_negative() == neg;
    // erf(±0) = ±0, erf(±∞) = ±1.
    assert!(is_zero_with_sign(erf(z), false) && is_zero_with_sign(erf(neg_zero), true));
    assert!(erf(inf) == one && erf(-inf) == -one);
    // erfc(−∞) = 2, erfc(+∞) = +0, erfc(±0) = 1.
    assert!(erfc(-inf) == two && is_zero_with_sign(erfc(inf), false));
    assert!(erfc(z) == one && erfc(neg_zero) == one);
    // Φ(±∞), Φ(0) = ½; Φ⁻¹(0) = −∞, Φ⁻¹(½) = 0, Φ⁻¹(1) = +∞.
    assert!(norm_cdf(-inf) == z && norm_cdf(inf) == one && norm_cdf(z) == half);
    assert!(norm_inv(z) == -inf && norm_inv(one) == inf);
    assert!(is_zero_with_sign(norm_inv(half), false));
    // NaN in, NaN out; Φ⁻¹ outside [0, 1] is NaN.
    assert!(erf(nan).is_nan() && erfc(nan).is_nan() && norm_cdf(nan).is_nan());
    for p in [nan, -half, two, inf, -inf, neg_zero - T::EPSILON] {
        assert!(norm_inv(p).is_nan());
    }
    // −0 is a probability of zero.
    assert_eq!(norm_inv(neg_zero), -inf);
}

/// The special values of ADR-0008, NUM-009 and NUM-010 and the documented domain errors, in both
/// precisions.
///
/// Verifies: API-002, NUM-009, NUM-010
#[test]
fn special_values_in_both_precisions() {
    special_values::<f64>();
    special_values::<DoubleDouble>();
}

/// Beyond the domains: erfc underflows to +0 and erf saturates at ±1 without NaN; Φ⁻¹ of the
/// smallest probabilities is finite and negative; nothing panics on any binary64 input.
///
/// Verifies: API-002, NUM-009, NUM-010
#[test]
fn outside_the_domains_results_are_finite_or_documented() {
    let tiny = f64::from_bits(1);
    for x in [ERFC_TAIL_MAX * 2.0, f64::MAX] {
        assert_eq!(erfc(x), 0.0);
        assert_eq!(erf(x), 1.0);
        assert_eq!(erf(-x), -1.0);
        assert_eq!(erfc(-x), 2.0);
        assert_eq!(norm_cdf(x), 1.0);
        assert_eq!(norm_cdf(-x), 0.0);
    }
    for p in [tiny, f64::MIN_POSITIVE, pow2(NCDFINV_MIN_EXP - 1)] {
        let x = norm_inv(p);
        assert!(x.is_finite() && x < NCDF_TAIL_MIN, "{p:e}: {x}");
        let xd = norm_inv(Dd::from_f64(p));
        assert!(
            xd.is_finite() && xd.to_f64() < NCDF_TAIL_MIN,
            "{p:e}: {xd:?}"
        );
    }
    assert!(erf(tiny) > 0.0 && erf(-tiny) < 0.0);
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
    let xs = (NCDF_TAIL_MIN..ERFC_TAIL_MAX, 0.0_f64..1.0);
    run(CASES_ROUND_TRIP, xs, |(x, p)| {
        assert!(same(erf(x), erf(d(x))), "erf {x}");
        assert!(same(erfc(x), erfc(d(x))), "erfc {x}");
        assert!(same(norm_cdf(x), norm_cdf(d(x))), "Phi {x}");
        assert!(same(norm_inv(p), norm_inv(d(p))), "Phi^-1 {p}");
        checked += 1;
    });
    assert_eq!(checked, CASES_ROUND_TRIP);
}

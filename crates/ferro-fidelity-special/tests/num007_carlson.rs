// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-007, API-002: Carlson's R_F, R_C, R_D and R_J in double-double and f64 against independent
//! oracles, at the bounds pre-registered in `tests/vectors/special-functions.toml`.
//!
//! Oracles (ADR-0008 option D1):
//! * the mpmath golden tables `tests/vectors/golden/carlson_{rf,rd,rj}.csv` (TST-006) for R_F,
//!   R_D and R_J on general arguments: every row in double-double, the rows with zero trailing
//!   words in f64;
//! * astro-float (384 bits and more) at test time for R_C, through DLMF 19.2.18 (x < y), 19.2.19
//!   (x > y) and R_C(x, x) = x^(−1/2) from the definition 19.2.17, and for R_F(0, y, 1) and
//!   R_D(0, y, 1) through the arithmetic-geometric mean, DLMF 19.8.5–19.8.6 (K(k) = R_F(0, k′², 1),
//!   K − E = (k²/3) R_D(0, k′², 1), Carlson 1995 (55), (57));
//! * consistency checks without an oracle: Carlson 1995's real check values (Section 3, vectors
//!   `SPECIAL-CHECK-*`) and its addition theorems (49)–(51), (53) and the sum (54).
//!
//! Error units: `u² = 2⁻¹⁰⁶` relative for double-double; ulp of the exact result for f64.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    reason = "test file: a failed unwrap is a test failure; R_F etc. are mathematical names"
)]

mod common;

use astro_float::{BigFloat, Consts};
use common::{Bound, P, RM, Worst, big_dd, big_dd_p, consts, golden, parse_dec, rel_u2, ulp_err};
use ferro_fidelity_special::{DoubleDouble, Real, Special, rc, rd, rf, rj};
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

/// Cases per property test.
const CASES: u32 = 2048; // lint: allow-literal(proptest case count, not physical)
/// Oracle precision of the closed forms and the AGM: twice `P`, so that the cancellation in
/// `1 − y/x` (up to 200 bits for arguments 2²⁰⁰ apart) and in `atanh` near 1 leaves more than `P`
/// correct bits.
const P2: usize = 2 * P;
/// Exponent range of the stated domains, `[2⁻¹⁰⁰, 2¹⁰⁰]`.
const E_MIN: i32 = -100;
const E_MAX: i32 = 100;

// --- strategies -------------------------------------------------------------------------------

fn normal(e: i32, frac: u64) -> f64 {
    let biased = u64::try_from(e + f64::MAX_EXP - 1).unwrap();
    f64::from_bits((biased << 52) | (frac >> 12)) // lint: allow-literal(binary64 fraction width)
}

/// Positive double-words with leading word log-uniform in `[2^e_lo, 2^e_hi)` and a random
/// trailing word (`|lo| < ulp(hi)/2`).
fn pos_dd(e_lo: i32, e_hi: i32) -> impl Strategy<Value = DoubleDouble> + Clone {
    (e_lo..e_hi, any::<u64>(), -1.0_f64..1.0).prop_map(|(e, frac, t)| {
        let hi = normal(e, frac);
        DoubleDouble::from_parts(hi, hi * t * f64::EPSILON / 2.0)
    })
}

/// Positive binary64 log-uniform in `[2^e_lo, 2^e_hi)`.
fn pos_f64(e_lo: i32, e_hi: i32) -> impl Strategy<Value = f64> + Clone {
    (e_lo..e_hi, any::<u64>()).prop_map(|(e, frac)| normal(e, frac))
}

/// Arguments of R_C over its stated domain, for double-double (`dd`) or binary64 inputs: general
/// pairs, `x = 0`, near-equal pairs `y = x(1 + d)` with `|d| ≤ 2⁻¹⁰`, and `x = y`.
fn rc_args(dd: bool) -> BoxedStrategy<(DoubleDouble, DoubleDouble)> {
    let one = move |lo: i32, hi: i32| -> BoxedStrategy<DoubleDouble> {
        if dd {
            pos_dd(lo, hi).boxed()
        } else {
            pos_f64(lo, hi).prop_map(DoubleDouble::from_f64).boxed()
        }
    };
    let near = (one(E_MIN + 1, E_MAX - 1), -1.0_f64..1.0).prop_map(move |(x, t)| {
        let d = t * 2.0_f64.powi(-10); // lint: allow-literal(relative spread 2^-10 of the near-equal stratum)
        let y = if dd {
            x * DoubleDouble::from_f64(1.0 + d)
        } else {
            DoubleDouble::from_f64(x.hi() * (1.0 + d))
        };
        (x, y)
    });
    prop_oneof![
        3 => (one(E_MIN, E_MAX), one(E_MIN, E_MAX)),
        1 => one(E_MIN, E_MAX).prop_map(|y| (DoubleDouble::ZERO, y)),
        2 => near,
        1 => one(E_MIN, E_MAX).prop_map(|x| (x, x)),
    ]
    .boxed()
}

/// Run `cases` deterministic cases of `strategy`, feeding each error to a [`Worst`].
fn run<S: Strategy>(cases: u32, strategy: S, mut err: impl FnMut(S::Value) -> f64) -> Worst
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
    let mut worst = Worst::default();
    for _ in 0..cases {
        let v = strategy.new_tree(&mut runner).unwrap().current();
        let e = err(v.clone());
        worst.see(e, || format!("{v:?}"));
    }
    worst
}

// --- oracles ----------------------------------------------------------------------------------

/// R_C(x, y) for `x ≥ 0`, `y > 0` at precision `P2`: DLMF 19.2.18 for `x < y`, 19.2.19 for
/// `x > y`, `x^(−1/2)` for `x = y` (definition 19.2.17).
fn rc_exact(x: &BigFloat, y: &BigFloat, cc: &mut Consts) -> BigFloat {
    let one = BigFloat::from_i32(1, P2);
    match x.cmp(y).unwrap() {
        0 => one.div(&x.sqrt(P2, RM), P2, RM),
        c if c < 0 => {
            let d = y.sub(x, P2, RM);
            if x.is_zero() {
                cc.pi(P2, RM)
                    .div(&y.sqrt(P2, RM), P2, RM)
                    .div(&BigFloat::from_i32(2, P2), P2, RM)
            } else {
                d.div(x, P2, RM)
                    .sqrt(P2, RM)
                    .atan(P2, RM, cc)
                    .div(&d.sqrt(P2, RM), P2, RM)
            }
        }
        _ => {
            let d = x.sub(y, P2, RM);
            d.div(x, P2, RM)
                .sqrt(P2, RM)
                .atanh(P2, RM, cc)
                .div(&d.sqrt(P2, RM), P2, RM)
        }
    }
}

/// `(R_F(0, y, 1), R_D(0, y, 1))` for `y > 0`, `y ≠ 1`, at precision `P2`, by the AGM: with
/// `a₀ = 1`, `g₀ = √y`, `c₀² = 1 − y`, `c_{n+1} = (aₙ − gₙ)/2`, K = π/(2 AGM) (DLMF 19.8.5) and
/// K − E = K Σₙ 2ⁿ⁻¹ cₙ² (DLMF 19.8.6), so R_F(0, y, 1) = K and R_D(0, y, 1) = 3(K − E)/(1 − y)
/// (Carlson 1995 (55), (57) with k² = 1 − y).
fn agm_rf_rd(y: &BigFloat, cc: &mut Consts) -> (BigFloat, BigFloat) {
    let two = BigFloat::from_i32(2, P2);
    let one = BigFloat::from_i32(1, P2);
    let c0sq = one.sub(y, P2, RM);
    let (mut a, mut g) = (one, y.sqrt(P2, RM));
    let mut sum = c0sq.div(&two, P2, RM);
    let mut weight = BigFloat::from_i32(1, P2); // 2^(n−1) for n = 1
    let tiny_exp = -i32::try_from(P2).unwrap();
    for _ in 0..P2 {
        let c = a.sub(&g, P2, RM).div(&two, P2, RM);
        sum = sum.add(&weight.mul(&c.mul(&c, P2, RM), P2, RM), P2, RM);
        if c.is_zero() || c.exponent().unwrap() - a.exponent().unwrap() < tiny_exp {
            break;
        }
        let a_next = a.add(&g, P2, RM).div(&two, P2, RM);
        g = a.mul(&g, P2, RM).sqrt(P2, RM);
        a = a_next;
        weight = weight.mul(&two, P2, RM);
    }
    let k = cc.pi(P2, RM).div(&a.mul(&two, P2, RM), P2, RM);
    let rd = k
        .mul(&sum, P2, RM)
        .mul(&BigFloat::from_i32(3, P2), P2, RM)
        .div(&c0sq, P2, RM);
    (k, rd)
}

// --- golden tables (R_F, R_D, R_J) -----------------------------------------------------------

/// Largest errors of a Carlson function over golden table `name`: (double-double over every
/// row, f64 over the rows with zero trailing words).
fn golden_errors(
    name: &str,
    arity: usize,
    f_dd: fn(&[DoubleDouble]) -> DoubleDouble,
    f_64: fn(&[f64]) -> f64,
) -> (Worst, Worst) {
    let mut cc = consts();
    let (mut w_dd, mut w_64) = (Worst::default(), Worst::default());
    for row in golden(name, arity) {
        let exact = parse_dec(&row.reference, &mut cc);
        let args = row.dd();
        w_dd.see(rel_u2(&big_dd(f_dd(&args)), &exact), || {
            format!("{name} {:?}", row.args)
        });
        if let Some(xs) = row.f64s() {
            w_64.see(ulp_err(f_64(&xs), &exact), || format!("{name} {xs:?}"));
        }
    }
    (w_dd, w_64)
}

fn rf_dd(a: &[DoubleDouble]) -> DoubleDouble {
    rf(a[0], a[1], a[2])
}
fn rf_64(a: &[f64]) -> f64 {
    rf(a[0], a[1], a[2])
}
fn rd_dd(a: &[DoubleDouble]) -> DoubleDouble {
    rd(a[0], a[1], a[2])
}
fn rd_64(a: &[f64]) -> f64 {
    rd(a[0], a[1], a[2])
}
fn rj_dd(a: &[DoubleDouble]) -> DoubleDouble {
    rj(a[0], a[1], a[2], a[3])
}
fn rj_64(a: &[f64]) -> f64 {
    rj(a[0], a[1], a[2], a[3])
}

/// Double-double R_F over the golden table, at the pre-registered bound.
///
/// Verifies: NUM-007
#[test]
fn rf_dd_against_golden_table() {
    golden_errors("carlson_rf", 3, rf_dd, rf_64)
        .0
        .assert_within("SPECIAL-DD-RF-REL-ERR");
}

/// f64 R_F over the golden table's binary64 rows, at the pre-registered bound.
///
/// Verifies: NUM-007, API-002
#[test]
fn rf_f64_against_golden_table() {
    golden_errors("carlson_rf", 3, rf_dd, rf_64)
        .1
        .assert_within("SPECIAL-F64-RF-ULP");
}

/// Double-double R_D over the golden table, at the pre-registered bound.
///
/// Verifies: NUM-007
#[test]
fn rd_dd_against_golden_table() {
    golden_errors("carlson_rd", 3, rd_dd, rd_64)
        .0
        .assert_within("SPECIAL-DD-RD-REL-ERR");
}

/// f64 R_D over the golden table's binary64 rows, at the pre-registered bound.
///
/// Verifies: NUM-007, API-002
#[test]
fn rd_f64_against_golden_table() {
    golden_errors("carlson_rd", 3, rd_dd, rd_64)
        .1
        .assert_within("SPECIAL-F64-RD-ULP");
}

/// Double-double R_J over the golden table, at the pre-registered bound.
///
/// Verifies: NUM-007
#[test]
fn rj_dd_against_golden_table() {
    golden_errors("carlson_rj", 4, rj_dd, rj_64)
        .0
        .assert_within("SPECIAL-DD-RJ-REL-ERR");
}

/// f64 R_J over the golden table's binary64 rows, at the pre-registered bound.
///
/// Verifies: NUM-007, API-002
#[test]
fn rj_f64_against_golden_table() {
    golden_errors("carlson_rj", 4, rj_dd, rj_64)
        .1
        .assert_within("SPECIAL-F64-RJ-ULP");
}

// --- astro-float at test time (R_C; R_F and R_D on the slice (0, y, 1)) ----------------------

/// Double-double R_C against DLMF 19.2.18–19.2.19 over its stated domain.
///
/// Verifies: NUM-007
#[test]
fn rc_dd_against_closed_forms() {
    let mut cc = consts();
    run(CASES, rc_args(true), |(x, y)| {
        let exact = rc_exact(&big_dd_p(x, P2), &big_dd_p(y, P2), &mut cc);
        rel_u2(&big_dd(rc(x, y)), &exact)
    })
    .assert_within("SPECIAL-DD-RC-REL-ERR");
}

/// f64 R_C against DLMF 19.2.18–19.2.19 over its stated domain (binary64 inputs).
///
/// Verifies: NUM-007, API-002
#[test]
fn rc_f64_against_closed_forms() {
    let mut cc = consts();
    run(CASES, rc_args(false), |(x, y)| {
        let exact = rc_exact(&big_dd_p(x, P2), &big_dd_p(y, P2), &mut cc);
        ulp_err(rc(x.hi(), y.hi()), &exact)
    })
    .assert_within("SPECIAL-F64-RC-ULP");
}

/// `y` of the AGM slice: log-uniform over the stated domain, `y ≠ 1`.
fn agm_y(dd: bool) -> BoxedStrategy<DoubleDouble> {
    let s = if dd {
        pos_dd(E_MIN, E_MAX).boxed()
    } else {
        pos_f64(E_MIN, E_MAX)
            .prop_map(DoubleDouble::from_f64)
            .boxed()
    };
    s.prop_filter("y = 1 is K = E's 0/0", |y| *y != DoubleDouble::ONE)
        .boxed()
}

/// Double-double R_F(0, y, 1) and R_D(0, y, 1) against the AGM (an algorithm independent of
/// Carlson's), at the R_F and R_D bounds.
///
/// Verifies: NUM-007
#[test]
fn rf_rd_dd_against_agm() {
    let mut cc = consts();
    let (z, one) = (DoubleDouble::ZERO, DoubleDouble::ONE);
    let mut w_rd = Worst::default();
    run(CASES, agm_y(true), |y| {
        let (k, d) = agm_rf_rd(&big_dd_p(y, P2), &mut cc);
        w_rd.see(rel_u2(&big_dd(rd(z, y, one)), &d), || format!("{y:?}"));
        rel_u2(&big_dd(rf(z, y, one)), &k)
    })
    .assert_within("SPECIAL-DD-RF-REL-ERR");
    w_rd.assert_within("SPECIAL-DD-RD-REL-ERR");
}

/// f64 R_F(0, y, 1) and R_D(0, y, 1) against the AGM, at the f64 bounds.
///
/// Verifies: NUM-007, API-002
#[test]
fn rf_rd_f64_against_agm() {
    let mut cc = consts();
    let mut w_rd = Worst::default();
    run(CASES, agm_y(false), |y| {
        let (k, d) = agm_rf_rd(&big_dd_p(y, P2), &mut cc);
        w_rd.see(ulp_err(rd(0.0, y.hi(), 1.0), &d), || format!("{y:?}"));
        ulp_err(rf(0.0, y.hi(), 1.0), &k)
    })
    .assert_within("SPECIAL-F64-RF-ULP");
    w_rd.assert_within("SPECIAL-F64-RD-ULP");
}

// --- consistency checks ----------------------------------------------------------------------

/// Carlson 1995's real check values (Section 3) in f64, each within its vector's tolerance (one
/// unit of the last published digit); R_C(0, 1/4) = π and R_C(9/4, 2) = ln 2 in double-double
/// against astro-float's constants at the R_C bound.
///
/// Verifies: NUM-007
#[test]
fn carlson_1995_check_values() {
    Bound::load("SPECIAL-CHECK-RF-1-2-0").check(rf(1.0, 2.0, 0.0));
    Bound::load("SPECIAL-CHECK-RF-HALF-1-0").check(rf(0.5, 1.0, 0.0));
    Bound::load("SPECIAL-CHECK-RF-2-3-4").check(rf(2.0, 3.0, 4.0));
    Bound::load("SPECIAL-CHECK-RJ-0-1-2-3").check(rj(0.0, 1.0, 2.0, 3.0));
    Bound::load("SPECIAL-CHECK-RJ-2-3-4-5").check(rj(2.0, 3.0, 4.0, 5.0));
    Bound::load("SPECIAL-CHECK-RD-0-2-1").check(rd(0.0, 2.0, 1.0));
    Bound::load("SPECIAL-CHECK-RD-2-3-4").check(rd(2.0, 3.0, 4.0));

    let mut cc = consts();
    let dd = DoubleDouble::from_f64;
    let bound = Bound::load("SPECIAL-DD-RC-REL-ERR").allowed();
    let pi = rel_u2(&big_dd(rc(dd(0.0), dd(0.25))), &cc.pi(P, RM));
    let ln2 = rel_u2(&big_dd(rc(dd(9.0) / dd(4.0), dd(2.0))), &cc.ln_2(P, RM));
    println!("R_C(0, 1/4) - pi: {pi} u^2; R_C(9/4, 2) - ln 2: {ln2} u^2");
    assert!(pi <= bound && ln2 <= bound);
}

/// Relative difference of two double-double values, in u².
fn rel_diff(a: DoubleDouble, b: DoubleDouble) -> f64 {
    rel_u2(&big_dd(a), &big_dd(b))
}

/// Carlson 1995's addition theorems (49), (50), (51), (53) and the sum (54) in double-double,
/// with `x, y, p` small integers and `λ` a power of two, so that `μ = xy/λ` and every argument
/// is exact. Each identity equates sums of positive terms, so the relative difference of its two
/// sides is at most the sum of their registered bounds plus the few u² of the double-double
/// additions and of the closed-form term of (53) and (54): it is checked against three times the
/// largest bound involved (two for the sides, one as a generous allowance for the rest).
///
/// Verifies: NUM-007
#[test]
fn carlson_1995_addition_theorems() {
    let b_rf = Bound::load("SPECIAL-DD-RF-REL-ERR").allowed();
    let b_rc = Bound::load("SPECIAL-DD-RC-REL-ERR").allowed();
    let b_rd = Bound::load("SPECIAL-DD-RD-REL-ERR").allowed();
    let b_rj = Bound::load("SPECIAL-DD-RJ-REL-ERR").allowed();
    let d = |v: i32| DoubleDouble::from_i32(v);
    let three = d(3);
    let mut worst = [0.0_f64; 5];
    for x in 1..=8 {
        for y in 1..=8 {
            for k in -2..=3 {
                let (x, y) = (d(x), d(y));
                let lam = DoubleDouble::ONE.ldexp(k);
                let mu = x * y / lam; // exact: lam is a power of two
                let mu_c = x * x / lam; // λμ = x² for (50), the case y = x of (49)
                // (49)
                let lhs = rf(x + lam, y + lam, lam) + rf(x + mu, y + mu, mu);
                worst[0] = worst[0].max(rel_diff(lhs, rf(x, y, DoubleDouble::ZERO)));
                // (50)
                let lhs = rc(lam, x + lam) + rc(mu_c, x + mu_c);
                worst[1] = worst[1].max(rel_diff(lhs, rc(DoubleDouble::ZERO, x)));
                // (51), (52), for p = 1, ..., 4
                for p in 1..=4 {
                    let p = d(p);
                    let a = p * p * (lam + mu + x + y);
                    let b = p * (p + lam) * (p + mu);
                    let lhs = rj(x + lam, y + lam, lam, p + lam)
                        + rj(x + mu, y + mu, mu, p + mu)
                        + three * rc(a, b);
                    worst[2] = worst[2].max(rel_diff(lhs, rj(x, y, DoubleDouble::ZERO, p)));
                }
                // (53)
                let lhs = rd(lam, x + lam, y + lam)
                    + rd(mu, x + mu, y + mu)
                    + three / (y * (x + y + lam + mu).sqrt());
                worst[3] = worst[3].max(rel_diff(lhs, rd(DoubleDouble::ZERO, x, y)));
                // (54), with z = λ
                let z = lam;
                let lhs = rd(x, y, z) + rd(y, z, x) + rd(z, x, y);
                worst[4] = worst[4].max(rel_diff(lhs, three / (x.sqrt() * y.sqrt() * z.sqrt())));
            }
        }
    }
    println!("addition theorems (49), (50), (51), (53), (54): max {worst:?} u^2");
    let allowed = [b_rf, b_rc, b_rj.max(b_rc), b_rd, b_rd].map(|b| 3.0 * b);
    for (w, a) in worst.iter().zip(allowed) {
        assert!(*w <= a, "addition theorem: {w} u^2 > {a} u^2 ({worst:?})");
    }
}

// --- special values and the f64 rounding rule (API-002) ---------------------------------------

fn special_values<T: Special>() {
    let (z, one, two) = (T::ZERO, T::ONE, T::TWO);
    let (inf, nan) = (T::from_f64(f64::INFINITY), T::from_f64(f64::NAN));
    let neg = -one;
    let neg_zero = T::from_f64(-0.0);
    // NaN in, NaN out; negative arguments (no Cauchy principal value) give NaN.
    for v in [nan, neg] {
        assert!(rf(v, one, two).is_nan() && rf(one, two, v).is_nan());
        assert!(rc(v, one).is_nan() && rc(one, v).is_nan());
        assert!(rd(v, one, two).is_nan() && rd(one, two, v).is_nan());
        assert!(rj(v, one, two, one).is_nan() && rj(one, two, one, v).is_nan());
    }
    // Divergent integrals give +∞ (−0 counts as zero).
    assert!(rf(z, z, one) == inf && rf(z, neg_zero, z) == inf);
    assert!(rc(one, z) == inf && rc(z, neg_zero) == inf);
    assert!(rd(one, one, z) == inf && rd(z, z, one) == inf);
    assert!(rj(one, one, one, z) == inf && rj(z, one, z, two) == inf);
    // An infinite argument of a convergent integral gives +0.
    let is_pos_zero = |v: T| v == z && !v.to_f64().is_sign_negative();
    assert!(is_pos_zero(rf(inf, one, two)) && is_pos_zero(rf(z, one, inf)));
    assert!(is_pos_zero(rc(inf, one)) && is_pos_zero(rc(one, inf)));
    assert!(is_pos_zero(rd(one, inf, two)) && is_pos_zero(rd(z, one, inf)));
    assert!(is_pos_zero(rj(one, two, inf, one)) && is_pos_zero(rj(one, two, one, inf)));
    // Infinity and divergence together (∞ · 0) give NaN.
    assert!(rf(z, z, inf).is_nan() && rc(inf, z).is_nan());
    assert!(rd(inf, one, z).is_nan() && rj(inf, one, one, z).is_nan());
}

/// The special values of ADR-0008 and the documented domain errors, exactly, in both precisions.
///
/// Verifies: API-002, NUM-007
#[test]
fn special_values_in_both_precisions() {
    special_values::<f64>();
    special_values::<DoubleDouble>();
}

/// For random binary64 inputs in each stated domain, the f64 result is the double-double result
/// rounded once to nearest, bit for bit.
///
/// Verifies: API-002
#[test]
fn f64_is_the_double_double_result_rounded_once() {
    let arg = || {
        prop_oneof![
            8 => pos_f64(E_MIN, E_MAX),
            1 => Just(0.0),
        ]
    };
    let dd = DoubleDouble::from_f64;
    let same =
        |a: f64, b: DoubleDouble| a.to_bits() == b.to_f64().to_bits() || (a.is_nan() && b.is_nan());
    let mut checked = 0;
    run(
        CASES,
        (arg(), arg(), arg(), pos_f64(E_MIN, E_MAX)),
        |(x, y, z, p)| {
            assert!(same(rf(x, y, z), rf(dd(x), dd(y), dd(z))), "rf {x} {y} {z}");
            assert!(same(rc(x, p), rc(dd(x), dd(p))), "rc {x} {p}");
            assert!(same(rd(x, y, p), rd(dd(x), dd(y), dd(p))), "rd {x} {y} {p}");
            assert!(
                same(rj(x, y, z, p), rj(dd(x), dd(y), dd(z), dd(p))),
                "rj {x} {y} {z} {p}"
            );
            checked += 1;
            0.0
        },
    );
    assert_eq!(checked, CASES);
}

/// The out-of-domain guard of R_D and R_J (issue #26 fix, `outside_domain_nan` in
/// `carlson.rs`): where the integral converges but an argument is so far below the largest that
/// it underflows to zero after the scaling by `4⁻ᵏ`, the kernel returns `+∞`; the result is NaN
/// instead (outside the stated domains, no stated bound). Each case below reaches the guard
/// (removing it turns every one into `+∞`), in double-double and in f64. The R_J cases have
/// finite true values (checked with mpmath at 200 bits), so there the NaN replaces a wrong `+∞`,
/// not a true overflow.
///
/// Verifies: NUM-007
#[test]
fn rd_rj_underflowed_arguments_give_nan_not_infinity() {
    let sub = f64::from_bits(1); // 2^-1074, the smallest subnormal
    let small = f64::from_bits(1 << 24); // lint: allow-literal(2^-1050, a subnormal)
    let (big, mid) = (2.0_f64.powi(1000), 2.0_f64.powi(100)); // lint: allow-literal(arguments 2^1000 and 2^100, far outside the stated domains)
    let rd_cases = [[big, big, sub], [0.0, big, sub], [small, mid, small]];
    // True values finite (mpmath, 200 bits): log2 R_J = −491.7, −541.7 and −591.3.
    let tiny = 2.0_f64.powi(-300); // lint: allow-literal(p = 2^-300, below the stated domain)
    let rj_cases = [
        [1.0, 1.0, big, tiny],
        [1.0, mid, big, tiny],
        [mid, mid, big, tiny],
    ];
    let dd = DoubleDouble::from_f64;
    for [x, y, z] in rd_cases {
        let (a, b) = (rd(x, y, z), rd(dd(x), dd(y), dd(z)));
        assert!(
            a.is_nan() && b.is_nan(),
            "rd({x:e}, {y:e}, {z:e}) = {a:e}, {b:?}"
        );
    }
    for [x, y, z, p] in rj_cases {
        let (a, b) = (rj(x, y, z, p), rj(dd(x), dd(y), dd(z), dd(p)));
        assert!(
            a.is_nan() && b.is_nan(),
            "rj({x:e}, {y:e}, {z:e}, {p:e}) = {a:e}, {b:?}"
        );
    }
}

// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-008, API-002: Legendre's K(k), E(k), F(φ, k), E(φ, k) and Π(φ, α², k) in double-double and
//! f64 against independent oracles, at the bounds pre-registered in
//! `tests/vectors/special-functions.toml`, over each vector's domain.
//!
//! Oracles (ADR-0008 option D1), all independent of Carlson's duplication algorithm:
//! * **K and E(k):** astro-float at test time through the arithmetic-geometric mean, DLMF 19.8.5
//!   and 19.8.6, at 384 bits.
//! * **F, E(φ, k), Π:** the mpmath golden tables `tests/vectors/golden/ellip_{f,einc,pi}.csv`
//!   (TST-006): every row in double-double, the rows with zero trailing words in f64.
//! * **The edge k² → 1 − 2⁻¹⁰⁰** (which no golden row reaches: their moduli are binary64 or
//!   double-words near binary64 values, so 1 − k² ≥ about 2⁻⁵²) and further random inputs over the
//!   whole domain: astro-float at test time through the descending Landen transformation, DLMF
//!   19.8.11–19.8.15, iterated until the modulus is below 2⁻¹⁹², where F(φ, k) = E(φ, k) = φ and
//!   Π(φ, α², k) = atan(√(1 − α²) tan φ)/√(1 − α²) (the integrals 19.2.4, 19.2.5, 19.2.7 at
//!   k = 0) up to a relative O(k²) below 2⁻³⁸⁰. When the transformed amplitude φ₁ exceeds π/2,
//!   the integral at φ₁ is taken as twice the complete integral minus the integral at π − φ₁
//!   (DLMF 19.2.10; for Π from the even, π-periodic integrand of 19.2.7), with the complete
//!   integrals from the AGM, DLMF 19.8.5–19.8.8. The test `landen_oracle_matches_golden_tables`
//!   checks this oracle against a deterministic subset of the three golden tables (every edge
//!   row, the head of each stratum, every fourth remaining row).
//!
//! Error units: `u² = 2⁻¹⁰⁶` relative for double-double (for E(φ, k): error divided by F(φ, k),
//! as the vector states); ulp of the exact result for f64.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    reason = "test file: a failed unwrap is a test failure; K, E, F, R_C are mathematical names"
)]

mod common;

use astro_float::{BigFloat, Consts};
use common::{
    Bound, P, RM, Row, Worst, big_dd, big_dd_p, consts, golden, parse_dec, rel_u2, to_f64, ulp_err,
};
use ferro_fidelity_special::{
    DoubleDouble, Real, Special, ellipe, ellipeinc, ellipf, ellipk, ellippi,
};
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

/// Cases per property test of K and E(k) (one AGM each).
const CASES: u32 = 2048; // lint: allow-literal(proptest case count, not physical)
/// Cases per property test of the incomplete integrals (one Landen recursion each).
const CASES_LANDEN: u32 = 512; // lint: allow-literal(proptest case count, not physical)
/// Oracle working precision (bits): `P`, far beyond the 106 of a double-double.
const PO: usize = P;
/// The Landen recursion stops once the modulus is below `2^-LANDEN_STOP` (truncation O(k²)).
const LANDEN_STOP: i32 = 192;
/// Exponent of the edge of the domain: k² ≤ 1 − 2⁻¹⁰⁰, i.e. 1 − |k| ≥ about 2⁻¹⁰¹.
const EDGE_EXP: i32 = -101;

type Dd = DoubleDouble;

// --- oracle -----------------------------------------------------------------------------------

fn bf(n: i32) -> BigFloat {
    BigFloat::from_i32(n, PO)
}

/// `(K, E, Π(α², k))` for `0 ≤ k < 1` given `k′ = √(1 − k²) > 0` and `α² < 1`, by the AGM
/// (DLMF 19.8.5–19.8.8, a₀ = 1, g₀ = k′, p₀² = 1 − α², Q₀ = 1).
fn agm_complete(
    k: &BigFloat,
    kp: &BigFloat,
    a2: &BigFloat,
    cc: &mut Consts,
) -> (BigFloat, BigFloat, BigFloat) {
    let (one, two) = (bf(1), bf(2));
    let (mut a, mut g) = (one.clone(), kp.clone());
    let mut p = one.sub(a2, PO, RM).sqrt(PO, RM);
    let mut q = one.clone();
    let mut sum_q = BigFloat::new(PO);
    let mut sum_c = k.mul(k, PO, RM).div(&two, PO, RM); // 2^(0−1) c₀², c₀² = k²
    let mut w = one.clone(); // 2^(n−1) for n = 1
    let tiny = -i32::try_from(PO).unwrap();
    for _ in 0..PO {
        let ag = a.mul(&g, PO, RM);
        let pp = p.mul(&p, PO, RM);
        let eps = pp.sub(&ag, PO, RM).div(&pp.add(&ag, PO, RM), PO, RM);
        sum_q = sum_q.add(&q, PO, RM);
        q = q.mul(&eps, PO, RM).div(&two, PO, RM);
        p = pp.add(&ag, PO, RM).div(&p.mul(&two, PO, RM), PO, RM);
        let c = a.sub(&g, PO, RM).div(&two, PO, RM);
        sum_c = sum_c.add(&w.mul(&c.mul(&c, PO, RM), PO, RM), PO, RM);
        let small = |x: &BigFloat| x.is_zero() || x.exponent().unwrap() < tiny;
        let done = small(&c) && small(&q);
        a = a.add(&g, PO, RM).div(&two, PO, RM);
        g = ag.sqrt(PO, RM);
        w = w.mul(&two, PO, RM);
        if done {
            break;
        }
    }
    let pi = cc.pi(PO, RM);
    let kk = pi.div(&a.mul(&two, PO, RM), PO, RM);
    let e = kk.mul(&one.sub(&sum_c, PO, RM), PO, RM);
    let om = one.sub(a2, PO, RM);
    let pc = pi.div(&a.mul(&bf(4), PO, RM), PO, RM).mul(
        &two.add(&a2.div(&om, PO, RM).mul(&sum_q, PO, RM), PO, RM),
        PO,
        RM,
    );
    (kk, e, pc)
}

/// R_C(x, y) for x > 0, y > 0: DLMF 19.2.18 (x < y), 19.2.19 (x > y), x^(−1/2) for x = y.
fn rc_exact(x: &BigFloat, y: &BigFloat, cc: &mut Consts) -> BigFloat {
    match x.cmp(y).unwrap() {
        0 => bf(1).div(&x.sqrt(PO, RM), PO, RM),
        c if c < 0 => {
            let d = y.sub(x, PO, RM);
            d.div(x, PO, RM)
                .sqrt(PO, RM)
                .atan(PO, RM, cc)
                .div(&d.sqrt(PO, RM), PO, RM)
        }
        _ => {
            let d = x.sub(y, PO, RM);
            d.div(x, PO, RM)
                .sqrt(PO, RM)
                .atanh(PO, RM, cc)
                .div(&d.sqrt(PO, RM), PO, RM)
        }
    }
}

/// `(F, E, Π)` at `(φ, α², k)`.
struct Legendre {
    f: BigFloat,
    e: BigFloat,
    p: BigFloat,
}

/// The descending Landen recursion (module documentation) for `0 ≤ φ ≤ π/2`, `0 ≤ k < 1` with
/// `k′ = √(1 − k²)`, `α² < 1`.
fn landen(phi: &BigFloat, a2: &BigFloat, k: &BigFloat, kp: &BigFloat, cc: &mut Consts) -> Legendre {
    let one = bf(1);
    if phi.is_zero() {
        let z = BigFloat::new(PO);
        return Legendre {
            f: z.clone(),
            e: z.clone(),
            p: z,
        };
    }
    if k.is_zero() || k.exponent().unwrap() < -LANDEN_STOP {
        let p = if a2.is_zero() {
            phi.clone()
        } else {
            let s = one.sub(a2, PO, RM).sqrt(PO, RM);
            s.mul(&phi.tan(PO, RM, cc), PO, RM)
                .atan(PO, RM, cc)
                .div(&s, PO, RM)
        };
        return Legendre {
            f: phi.clone(),
            e: phi.clone(),
            p,
        };
    }
    let two = bf(2);
    let opk = one.add(kp, PO, RM); // 1 + k′
    // 19.8.11, in forms without cancellation: k₁ = (1 − k′)/(1 + k′) = k²/(1 + k′)²,
    // k₁′ = 2√k′/(1 + k′).
    let k1 = k.mul(k, PO, RM).div(&opk.mul(&opk, PO, RM), PO, RM);
    let kp1 = kp.sqrt(PO, RM).mul(&two, PO, RM).div(&opk, PO, RM);
    let phi1 = phi.add(
        &kp.mul(&phi.tan(PO, RM, cc), PO, RM).atan(PO, RM, cc),
        PO,
        RM,
    );
    let k2 = k.mul(k, PO, RM);
    // 19.8.15
    let om = one.sub(a2, PO, RM);
    let w2 = k2.sub(a2, PO, RM).div(&om, PO, RM);
    let a12 = a2.mul(&w2, PO, RM).div(&opk.mul(&opk, PO, RM), PO, RM);
    let pi = cc.pi(PO, RM);
    let half_pi = pi.div(&two, PO, RM);
    let reflect = phi1.cmp(&half_pi).unwrap() > 0;
    let inner = if reflect {
        let r = landen(&pi.sub(&phi1, PO, RM), &a12, &k1, &kp1, cc);
        let (kc, ec, pc) = agm_complete(&k1, &kp1, &a12, cc);
        Legendre {
            f: kc.mul(&two, PO, RM).sub(&r.f, PO, RM),
            e: ec.mul(&two, PO, RM).sub(&r.e, PO, RM),
            p: pc.mul(&two, PO, RM).sub(&r.p, PO, RM),
        }
    } else {
        landen(&phi1, &a12, &k1, &kp1, cc)
    };
    // 19.8.13
    let f = one.add(&k1, PO, RM).mul(&inner.f, PO, RM).div(&two, PO, RM);
    let s1 = phi1.sin(PO, RM, cc);
    let e = opk
        .mul(&inner.e, PO, RM)
        .div(&two, PO, RM)
        .sub(&kp.mul(&f, PO, RM), PO, RM)
        .add(
            &one.sub(kp, PO, RM).mul(&s1, PO, RM).div(&two, PO, RM),
            PO,
            RM,
        );
    // 19.8.14
    let rc_term = if a12.is_zero() {
        BigFloat::new(PO)
    } else {
        let c1 = one.div(&s1.mul(&s1, PO, RM), PO, RM);
        opk.mul(&a12, PO, RM)
            .mul(&rc_exact(&c1, &c1.sub(&a12, PO, RM), cc), PO, RM)
    };
    let p = w2
        .sub(a2, PO, RM)
        .div(&opk, PO, RM)
        .mul(&inner.p, PO, RM)
        .add(&k2.mul(&f, PO, RM), PO, RM)
        .sub(&rc_term, PO, RM)
        .div(&k2.sub(a2, PO, RM).mul(&two, PO, RM), PO, RM);
    Legendre { f, e, p }
}

/// The exact `(F, E(φ, k), Π)` at double-double `(φ, α², k)` with `0 ≤ φ < π`, `k² < 1`,
/// `α² < 1`. For `φ > π/2` it uses `F(φ) = 2K − F(π − φ)` and likewise for E and Π (DLMF 19.2.10;
/// for Π from the even, π-periodic integrand of 19.2.7), with the complete integrals by the AGM.
fn legendre_exact(phi: Dd, a2: Dd, k: Dd, cc: &mut Consts) -> Legendre {
    let k = big_dd_p(k.abs(), PO);
    let one = bf(1);
    let kp = one
        .sub(&k, PO, RM)
        .mul(&one.add(&k, PO, RM), PO, RM)
        .sqrt(PO, RM);
    let (phi, a2) = (big_dd_p(phi, PO), big_dd_p(a2, PO));
    let pi = cc.pi(PO, RM);
    let two = bf(2);
    if phi.cmp(&pi.div(&two, PO, RM)).unwrap() > 0 {
        let r = landen(&pi.sub(&phi, PO, RM), &a2, &k, &kp, cc);
        let (kc, ec, pc) = agm_complete(&k, &kp, &a2, cc);
        return Legendre {
            f: kc.mul(&two, PO, RM).sub(&r.f, PO, RM),
            e: ec.mul(&two, PO, RM).sub(&r.e, PO, RM),
            p: pc.mul(&two, PO, RM).sub(&r.p, PO, RM),
        };
    }
    landen(&phi, &a2, &k, &kp, cc)
}

/// The exact complete `(K, E, Π(α², k))` at double-double `(α², k)`.
fn complete3_exact(a2: Dd, k: Dd, cc: &mut Consts) -> (BigFloat, BigFloat, BigFloat) {
    let k = big_dd_p(k.abs(), PO);
    let one = bf(1);
    let kp = one
        .sub(&k, PO, RM)
        .mul(&one.add(&k, PO, RM), PO, RM)
        .sqrt(PO, RM);
    agm_complete(&k, &kp, &big_dd_p(a2, PO), cc)
}

/// The exact `(K, E)` at double-double `k` with `k² < 1`.
fn complete_exact(k: Dd, cc: &mut Consts) -> (BigFloat, BigFloat) {
    let k = big_dd_p(k.abs(), PO);
    let one = bf(1);
    let kp = one
        .sub(&k, PO, RM)
        .mul(&one.add(&k, PO, RM), PO, RM)
        .sqrt(PO, RM);
    let (kk, e, _) = agm_complete(&k, &kp, &BigFloat::new(PO), cc);
    (kk, e)
}

/// `|computed − exact| / scale` in u².
fn err_over_u2(computed: Dd, exact: &BigFloat, scale: &BigFloat) -> f64 {
    let d = big_dd(computed).sub(exact, P, RM).abs();
    if d.is_zero() {
        return 0.0;
    }
    to_f64(&d.div(&scale.abs(), P, RM)) / common::U2
}

// --- strategies -------------------------------------------------------------------------------

fn normal(e: i32, frac: u64) -> f64 {
    let biased = u64::try_from(e + f64::MAX_EXP - 1).unwrap();
    f64::from_bits((biased << 52) | (frac >> 12)) // lint: allow-literal(binary64 fraction width)
}

/// A double-word with leading word `hi` and a random trailing word, `|lo| < ulp(hi)/4`.
fn with_lo(hi: f64, t: f64) -> Dd {
    Dd::from_parts(hi, hi * t * f64::EPSILON / 8.0)
}

/// `1 − d`, d log-uniform in `[2^e_lo, 2^e_hi)` (binary64 d, exact double-word difference),
/// with d > 2⁻¹⁰¹ strictly by at least 2⁻¹⁵³ so that k² ≤ 1 − 2⁻¹⁰⁰.
fn near_one(e_lo: i32, e_hi: i32) -> impl Strategy<Value = Dd> + Clone {
    (e_lo..e_hi, any::<u64>())
        .prop_map(|(e, frac)| Dd::ONE - Dd::from_f64(normal(e, frac | 1 << 12)))
}

/// Double-double moduli over k² ≤ 1 − 2⁻¹⁰⁰, both signs, with the edge strata.
fn k_dd() -> BoxedStrategy<Dd> {
    let k = prop_oneof![
        3 => (0.0_f64..1.0, -1.0_f64..1.0).prop_map(|(h, t)| with_lo(h, t)),
        2 => near_one(-53, -2),
        2 => near_one(EDGE_EXP, -53),
        1 => near_one(EDGE_EXP, EDGE_EXP + 4),
    ];
    (k, any::<bool>())
        .prop_map(|(k, neg)| if neg { -k } else { k })
        .boxed()
}

/// Binary64 moduli, |k| < 1.
fn k_f64() -> BoxedStrategy<f64> {
    prop_oneof![
        3 => -1.0_f64..1.0,
        2 => (-53_i32..-2, any::<u64>(), any::<bool>()).prop_map(|(e, f, neg)| {
            let k = 1.0 - normal(e, f);
            if neg { -k } else { k }
        }),
    ]
    .prop_filter("|k| < 1", |k| k.abs() < 1.0)
    .boxed()
}

const C0: f64 = core::f64::consts::FRAC_PI_2;

/// Amplitudes in [0, π/2]: uniform, near π/2 (binary64 and double-word, down to about 10⁻³³ from
/// π/2), near π/4 (the switch of the cos φ evaluation) and small.
fn phi_dd() -> BoxedStrategy<Dd> {
    let c1 = ferro_fidelity_special::DoubleDouble::FRAC_PI_2.lo();
    prop_oneof![
        3 => (0.0_f64..C0, -1.0_f64..1.0).prop_map(|(h, t)| with_lo(h, t)),
        2 => (-52_i32..-1, any::<u64>(), -1.0_f64..1.0).prop_map(|(e, f, t)| with_lo(C0 - normal(e, f), t)),
        1 => (0.0_f64..0.999).prop_map(move |t| Dd::from_parts(C0, c1 * t)),
        1 => (-1.0_f64..1.0, -1.0_f64..1.0)
            .prop_map(|(d, t)| with_lo(core::f64::consts::FRAC_PI_4 * (1.0 + d / 256.0), t)), // lint: allow-literal(spread 2^-8 around pi/4, a sampling stratum)
        1 => (-60_i32..-1, any::<u64>(), -1.0_f64..1.0).prop_map(|(e, f, t)| with_lo(normal(e, f), t)),
    ]
    .prop_filter("phi <= pi/2", |p| *p < Dd::FRAC_PI_2)
    .boxed()
}

fn phi_f64() -> BoxedStrategy<f64> {
    prop_oneof![
        3 => 0.0_f64..C0,
        2 => (-52_i32..-1, any::<u64>()).prop_map(|(e, f)| C0 - normal(e, f)),
        1 => (-1.0_f64..1.0).prop_map(|d| core::f64::consts::FRAC_PI_4 * (1.0 + d / 256.0)), // lint: allow-literal(spread 2^-8 around pi/4, a sampling stratum)
        1 => (-60_i32..-1, any::<u64>()).prop_map(|(e, f)| normal(e, f)),
    ]
    .boxed()
}

/// `1 − 2⁻²⁰`, the upper end of the Π domain.
fn n_max() -> f64 {
    1.0 - 2.0_f64.powi(-20) // lint: allow-literal(the registered domain end 1 - 2^-20)
}

/// Characteristics in [−1, 1 − 2⁻²⁰] (double-double), with both sub-domains and their edges.
fn a2_dd() -> BoxedStrategy<Dd> {
    prop_oneof![
        2 => (-0.5_f64..n_max(), -1.0_f64..1.0).prop_map(|(h, t)| with_lo(h, t)),
        2 => (-1.0_f64..-0.5, -1.0_f64..1.0).prop_map(|(h, t)| with_lo(h, t)),
        1 => (-60_i32..-3, any::<u64>()).prop_map(|(e, f)| Dd::from_f64(n_max()) - Dd::from_f64(normal(e, f))),
        1 => (-1.0_f64..1.0, -1.0_f64..1.0).prop_map(|(d, t)| with_lo(-0.5 + d / 1024.0, t)), // lint: allow-literal(spread 2^-10 around -1/2, a sampling stratum)
        1 => Just(Dd::from_f64(-1.0)),
    ]
    .prop_filter("alpha^2 in [-1, 1 - 2^-20]", |a| {
        *a >= Dd::from_f64(-1.0) && *a <= Dd::from_f64(n_max())
    })
    .boxed()
}

fn a2_f64() -> BoxedStrategy<f64> {
    prop_oneof![
        2 => -0.5_f64..n_max(),
        2 => -1.0_f64..-0.5,
        1 => (-52_i32..-3, any::<u64>()).prop_map(|(e, f)| n_max() - normal(e, f)),
        1 => Just(-1.0),
    ]
    .boxed()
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

// --- K and E(k) against the AGM -----------------------------------------------------------------

/// Double-double K(k) and E(k) against the AGM over k² ≤ 1 − 2⁻¹⁰⁰, including the edge.
///
/// Verifies: NUM-008
#[test]
fn k_e_dd_against_agm() {
    let mut cc = consts();
    let (mut wk, mut we) = (Worst::default(), Worst::default());
    run(CASES, k_dd(), |k| {
        let (kk, e) = complete_exact(k, &mut cc);
        wk.see(rel_u2(&big_dd(ellipk(k)), &kk), || format!("{k:?}"));
        we.see(rel_u2(&big_dd(ellipe(k)), &e), || format!("{k:?}"));
    });
    // E at k² = 1 and K, E at k = 0 (special values, exact).
    for k in [Dd::ONE, -Dd::ONE] {
        we.see(rel_u2(&big_dd(ellipe(k)), &bf(1)), || format!("{k:?}"));
    }
    wk.assert_within("SPECIAL-DD-ELLIPK-REL-ERR");
    we.assert_within("SPECIAL-DD-ELLIPE-REL-ERR");
}

/// f64 K(k) and E(k) against the AGM over |k| < 1 (and |k| = 1 for E).
///
/// Verifies: NUM-008, API-002
#[test]
fn k_e_f64_against_agm() {
    let mut cc = consts();
    let (mut wk, mut we) = (Worst::default(), Worst::default());
    run(CASES, k_f64(), |k| {
        let (kk, e) = complete_exact(Dd::from_f64(k), &mut cc);
        wk.see(ulp_err(ellipk(k), &kk), || format!("{k:?}"));
        we.see(ulp_err(ellipe(k), &e), || format!("{k:?}"));
    });
    for k in [1.0, -1.0] {
        we.see(ulp_err(ellipe(k), &bf(1)), || format!("{k:?}"));
    }
    wk.assert_within("SPECIAL-F64-ELLIPK-ULP");
    we.assert_within("SPECIAL-F64-ELLIPE-ULP");
}

// --- F, E(φ, k), Π against the golden tables ----------------------------------------------------

/// The worst errors over golden table `ellip_f`: (double-double, f64).
fn f_golden() -> (Worst, Worst) {
    let mut cc = consts();
    let (mut wd, mut w64) = (Worst::default(), Worst::default());
    for row in golden("ellip_f", 2) {
        let exact = parse_dec(&row.reference, &mut cc);
        let a = row.dd();
        wd.see(rel_u2(&big_dd(ellipf(a[0], a[1])), &exact), || {
            format!("{:?}", row.args)
        });
        if let Some(x) = row.f64s() {
            w64.see(ulp_err(ellipf(x[0], x[1]), &exact), || format!("{x:?}"));
        }
    }
    (wd, w64)
}

/// The worst errors over golden table `ellip_einc`: (double-double error / F, f64 ulps). F at
/// each row, the normaliser of the double-double vector, is the double-double F(φ, k) (its
/// relative error, at most 1024 u², changes the ratio by a factor 1 ± 2⁻⁹⁶).
fn einc_golden() -> (Worst, Worst) {
    let mut cc = consts();
    let (mut wd, mut w64) = (Worst::default(), Worst::default());
    for row in golden("ellip_einc", 2) {
        let exact = parse_dec(&row.reference, &mut cc);
        let a = row.dd();
        let f = big_dd(ellipf(a[0], a[1]));
        wd.see(err_over_u2(ellipeinc(a[0], a[1]), &exact, &f), || {
            format!("{:?}", row.args)
        });
        if let Some(x) = row.f64s() {
            w64.see(ulp_err(ellipeinc(x[0], x[1]), &exact), || format!("{x:?}"));
        }
    }
    (wd, w64)
}

/// The worst errors over golden table `ellip_pi`: (double-double for α² ≥ −½, double-double
/// for α² < −½, f64).
fn pi_golden() -> (Worst, Worst, Worst) {
    let mut cc = consts();
    let (mut wd, mut wneg, mut w64) = (Worst::default(), Worst::default(), Worst::default());
    for row in golden("ellip_pi", 3) {
        let exact = parse_dec(&row.reference, &mut cc);
        let a = row.dd();
        let e = rel_u2(&big_dd(ellippi(a[0], a[1], a[2])), &exact);
        let w = if a[1] < Dd::from_f64(-0.5) {
            &mut wneg
        } else {
            &mut wd
        };
        w.see(e, || format!("{:?}", row.args));
        if let Some(x) = row.f64s() {
            w64.see(ulp_err(ellippi(x[0], x[1], x[2]), &exact), || {
                format!("{x:?}")
            });
        }
    }
    (wd, wneg, w64)
}

/// Double-double F(φ, k) over the golden table.
///
/// Verifies: NUM-008
#[test]
fn f_dd_against_golden_table() {
    f_golden().0.assert_within("SPECIAL-DD-ELLIPF-REL-ERR");
}

/// f64 F(φ, k) over the golden table's binary64 rows.
///
/// Verifies: NUM-008, API-002
#[test]
fn f_f64_against_golden_table() {
    f_golden().1.assert_within("SPECIAL-F64-ELLIPF-ULP");
}

/// Double-double E(φ, k) over the golden table, error divided by F(φ, k).
///
/// Verifies: NUM-008
#[test]
fn einc_dd_against_golden_table() {
    einc_golden().0.assert_within("SPECIAL-DD-ELLIPEINC-ERR");
}

/// f64 E(φ, k) over the golden table's binary64 rows.
///
/// Verifies: NUM-008, API-002
#[test]
fn einc_f64_against_golden_table() {
    einc_golden().1.assert_within("SPECIAL-F64-ELLIPEINC-ULP");
}

/// Double-double Π(φ, α², k) over the golden table, per sub-domain of α².
///
/// Verifies: NUM-008
#[test]
fn pi_dd_against_golden_table() {
    let (wd, wneg, _) = pi_golden();
    wd.assert_within("SPECIAL-DD-ELLIPPI-REL-ERR");
    wneg.assert_within("SPECIAL-DD-ELLIPPI-NEG-REL-ERR");
}

/// f64 Π(φ, α², k) over the golden table's binary64 rows.
///
/// Verifies: NUM-008, API-002
#[test]
fn pi_f64_against_golden_table() {
    pi_golden().2.assert_within("SPECIAL-F64-ELLIPPI-ULP");
}

// --- F, E(φ, k), Π against the Landen oracle ----------------------------------------------------

/// Rows of the oracle check taken from the head of each sampling stratum.
const STRATUM_HEAD: usize = 4;
/// Of the remaining sampled rows, every `SUBSET_STEP`-th is checked.
const SUBSET_STEP: usize = 4;

/// The deterministic subset of golden table `name` checked against the Landen oracle in the PR
/// tier: every edge row, the first [`STRATUM_HEAD`] rows of each sampling stratum, and every
/// [`SUBSET_STEP`]-th of the remaining rows. The table header gives the edge-row count
/// (`# rows: N (E edge rows ...`) and each stratum's row count in order (`# stratum (C rows)`),
/// and the generator writes the edge rows first, then the strata in that order
/// (tools/vectors_gen/golden.py, `sample`).
fn oracle_subset(name: &str, arity: usize) -> Vec<Row> {
    let path = common::root()
        .join("tests/vectors/golden")
        .join(format!("{name}.csv"));
    let text = std::fs::read_to_string(path).unwrap();
    let count = |line: &str, prefix: &str| -> usize {
        line.strip_prefix(prefix)
            .and_then(|r| r.split_whitespace().next())
            .and_then(|n| n.parse().ok())
            .unwrap()
    };
    let mut edges = 0;
    let mut strata = Vec::new();
    for line in text.lines().filter(|l| l.starts_with('#')) {
        if let Some(rest) = line.strip_prefix("# rows: ") {
            edges = count(rest.split_once('(').unwrap().1, "");
        } else if line.starts_with("# stratum (") {
            strata.push(count(line, "# stratum ("));
        }
    }
    let rows = golden(name, arity);
    assert_eq!(
        edges + strata.iter().sum::<usize>(),
        rows.len(),
        "{name}: header counts"
    );
    let mut keep = vec![false; rows.len()];
    keep[..edges].fill(true);
    let mut start = edges;
    for c in strata {
        let mut rest = 0;
        for (j, k) in keep[start..start + c].iter_mut().enumerate() {
            if j < STRATUM_HEAD {
                *k = true;
            } else {
                *k = rest % SUBSET_STEP == 0;
                rest += 1;
            }
        }
        start += c;
    }
    rows.into_iter()
        .zip(keep)
        .filter_map(|(r, k)| k.then_some(r))
        .collect()
}

/// The oracle itself: the Landen recursion reproduces the golden tables to far below every bound
/// (2⁻¹⁴⁰ relative; the tables carry 45 digits, about 2⁻¹⁴⁹). In the PR tier it checks the
/// deterministic subset of [`oracle_subset`] (every edge row, the head of each stratum and every
/// fourth remaining row), so that it stays well under a minute in a debug build; every row of
/// the three tables is covered by the golden-table tests themselves, which compare the
/// implementation with the tables directly.
#[test]
fn landen_oracle_matches_golden_tables() {
    let mut cc = consts();
    let limit = 2.0_f64.powi(-140) / common::U2; // lint: allow-literal(oracle agreement 2^-140, far below every bound)
    let mut worst = 0.0_f64;
    let mut n = 0;
    let mut check = |rows: Vec<Row>, pick: &dyn Fn(&[Dd], &mut Consts) -> BigFloat| {
        for row in rows {
            let exact = parse_dec(&row.reference, &mut cc);
            let got = pick(&row.dd(), &mut cc);
            let e = rel_u2(&got, &exact);
            assert!(e <= limit, "Landen oracle off by {e} u^2 at {:?}", row.args);
            worst = worst.max(e);
            n += 1;
        }
    };
    check(oracle_subset("ellip_f", 2), &|a, cc| {
        legendre_exact(a[0], Dd::ZERO, a[1], cc).f
    });
    check(oracle_subset("ellip_einc", 2), &|a, cc| {
        legendre_exact(a[0], Dd::ZERO, a[1], cc).e
    });
    check(oracle_subset("ellip_pi", 3), &|a, cc| {
        legendre_exact(a[0], a[1], a[2], cc).p
    });
    println!("Landen oracle against {n} golden rows: max {worst} u^2 (limit {limit})");
}

/// Double-double F, E(φ, k) and Π against the Landen oracle on random inputs over the whole
/// domain, with a third of the moduli at the edge 2⁻¹⁰¹ ≤ 1 − |k| < 2⁻⁵³ (k² up to 1 − 2⁻¹⁰⁰).
///
/// Verifies: NUM-008
#[test]
fn legendre_dd_against_landen() {
    let mut cc = consts();
    let (mut wf, mut we, mut wp, mut wneg) = (
        Worst::default(),
        Worst::default(),
        Worst::default(),
        Worst::default(),
    );
    run(CASES_LANDEN, (phi_dd(), a2_dd(), k_dd()), |(phi, a2, k)| {
        let x = legendre_exact(phi, a2, k, &mut cc);
        let case = || format!("phi {phi:?} alpha2 {a2:?} k {k:?}");
        wf.see(rel_u2(&big_dd(ellipf(phi, k)), &x.f), case);
        we.see(err_over_u2(ellipeinc(phi, k), &x.e, &x.f), case);
        let e = rel_u2(&big_dd(ellippi(phi, a2, k)), &x.p);
        if a2 < Dd::from_f64(-0.5) {
            wneg.see(e, case);
        } else {
            wp.see(e, case);
        }
    });
    wf.assert_within("SPECIAL-DD-ELLIPF-REL-ERR");
    we.assert_within("SPECIAL-DD-ELLIPEINC-ERR");
    wp.assert_within("SPECIAL-DD-ELLIPPI-REL-ERR");
    wneg.assert_within("SPECIAL-DD-ELLIPPI-NEG-REL-ERR");
}

/// Double-double F, E(φ, k) and Π against the Landen oracle with every modulus at the edge,
/// 2⁻¹⁰¹ < 1 − |k| < 2⁻⁹⁷ (k² from 1 − 2⁻¹⁰⁰ to about 1 − 2⁻⁹⁶), and φ near π/2 in half the cases.
///
/// Verifies: NUM-008
#[test]
fn legendre_dd_at_the_modulus_edge() {
    let mut cc = consts();
    let (mut wf, mut we, mut wp, mut wneg) = (
        Worst::default(),
        Worst::default(),
        Worst::default(),
        Worst::default(),
    );
    let k_edge = (near_one(EDGE_EXP, EDGE_EXP + 4), any::<bool>())
        .prop_map(|(k, neg)| if neg { -k } else { k });
    let phi = prop_oneof![
        1 => phi_dd(),
        // π/2 − d as a double-word, d in [2⁻¹⁰⁵, 2⁻¹). Dd::FRAC_PI_2 exceeds π/2 by under
        // 2⁻¹⁰⁹ and the next double-word below it is below π/2, so `φ < Dd::FRAC_PI_2` is
        // exactly `φ ≤ π/2` here.
        1 => (-105_i32..-1, any::<u64>())
            .prop_map(|(e, f)| Dd::FRAC_PI_2 - Dd::from_f64(normal(e, f))),
    ]
    .prop_filter("phi <= pi/2", |p| *p < Dd::FRAC_PI_2);
    run(CASES_LANDEN / 2, (phi, a2_dd(), k_edge), |(phi, a2, k)| {
        let x = legendre_exact(phi, a2, k, &mut cc);
        let case = || format!("phi {phi:?} alpha2 {a2:?} k {k:?}");
        wf.see(rel_u2(&big_dd(ellipf(phi, k)), &x.f), case);
        we.see(err_over_u2(ellipeinc(phi, k), &x.e, &x.f), case);
        let e = rel_u2(&big_dd(ellippi(phi, a2, k)), &x.p);
        if a2 < Dd::from_f64(-0.5) {
            wneg.see(e, case);
        } else {
            wp.see(e, case);
        }
    });
    wf.assert_within("SPECIAL-DD-ELLIPF-REL-ERR");
    we.assert_within("SPECIAL-DD-ELLIPEINC-ERR");
    wp.assert_within("SPECIAL-DD-ELLIPPI-REL-ERR");
    wneg.assert_within("SPECIAL-DD-ELLIPPI-NEG-REL-ERR");
}

/// f64 F, E(φ, k) and Π against the Landen oracle on random binary64 inputs over the domain.
///
/// Verifies: NUM-008, API-002
#[test]
fn legendre_f64_against_landen() {
    let mut cc = consts();
    let (mut wf, mut we, mut wp) = (Worst::default(), Worst::default(), Worst::default());
    run(
        CASES_LANDEN,
        (phi_f64(), a2_f64(), k_f64()),
        |(phi, a2, k)| {
            let d = Dd::from_f64;
            let x = legendre_exact(d(phi), d(a2), d(k), &mut cc);
            let case = || format!("phi {phi:?} alpha2 {a2:?} k {k:?}");
            wf.see(ulp_err(ellipf(phi, k), &x.f), case);
            we.see(ulp_err(ellipeinc(phi, k), &x.e), case);
            wp.see(ulp_err(ellippi(phi, a2, k), &x.p), case);
        },
    );
    wf.assert_within("SPECIAL-F64-ELLIPF-ULP");
    we.assert_within("SPECIAL-F64-ELLIPEINC-ULP");
    wp.assert_within("SPECIAL-F64-ELLIPPI-ULP");
}

// --- special values and the f64 rounding rule (API-002) ---------------------------------------

fn special_values<T: Special>() {
    let (z, one, half) = (T::ZERO, T::ONE, T::HALF);
    let (inf, nan) = (T::from_f64(f64::INFINITY), T::from_f64(f64::NAN));
    let neg_zero = T::from_f64(-0.0);
    let two = T::TWO;
    // K(0) = E(0) = π/2, K(±1) = +∞, E(±1) = 1.
    assert!(ellipk(z) == T::FRAC_PI_2 && ellipe(z) == T::FRAC_PI_2);
    assert!(ellipk(one) == inf && ellipk(-one) == inf);
    assert!(ellipe(one) == one && ellipe(-one) == one);
    // F, E(φ, k), Π at φ = ±0 are ±0.
    let is_zero_with_sign = |v: T, neg: bool| v == z && v.to_f64().is_sign_negative() == neg;
    for k in [z, half, one] {
        assert!(
            is_zero_with_sign(ellipf(z, k), false) && is_zero_with_sign(ellipf(neg_zero, k), true)
        );
        assert!(is_zero_with_sign(ellipeinc(z, k), false));
        assert!(is_zero_with_sign(ellippi(z, half, k), false));
    }
    // Π(φ, 0, k) = F(φ, k) exactly.
    assert_eq!(ellippi(one, z, half), ellipf(one, half));
    // NaN in, NaN out; |k| > 1, α² > 1, infinite φ or α² give NaN.
    for v in [nan, two, -two] {
        assert!(ellipk(v).is_nan() && ellipe(v).is_nan());
        assert!(ellipf(one, v).is_nan() && ellipeinc(one, v).is_nan());
        assert!(ellippi(one, half, v).is_nan());
    }
    for v in [nan, inf, -inf] {
        assert!(ellipf(v, half).is_nan() && ellipeinc(v, half).is_nan());
        assert!(ellippi(v, half, half).is_nan() && ellippi(one, v, half).is_nan());
    }
    assert!(ellippi(one, two, half).is_nan());
    // Odd in φ, and F(φ + π, k) = 2K + F(φ, k) (DLMF 19.2.10) beyond π/2 (no stated bound).
    assert_eq!(ellipf(-one, half), -ellipf(one, half));
    let shifted = ellipf(one + T::PI, half);
    let expected = ellipk(half) * two + ellipf(one, half);
    assert!((shifted - expected).abs() <= expected * T::from_f64(1e-14)); // lint: allow-literal(loose check outside the stated domain)
}

/// The special values of ADR-0008 and NUM-008 and the documented domain errors, in both
/// precisions.
///
/// Verifies: API-002, NUM-008
#[test]
fn special_values_in_both_precisions() {
    special_values::<f64>();
    special_values::<DoubleDouble>();
}

/// Moduli for the checks at φ ≈ π/2: one moderate, and two at the edge (1 − k = 2⁻⁸⁰, and
/// 1 − k just above 2⁻¹⁰¹, where k² reaches 1 − 2⁻¹⁰⁰), where an error in φ near π/2 is amplified
/// by 1/k′ up to 2⁵⁰.
fn half_pi_moduli() -> [Dd; 3] {
    let edge = Dd::ONE - Dd::from_f64(2.0_f64.powi(EDGE_EXP) * (1.0 + f64::EPSILON));
    [
        Dd::from_f64(0.75), // lint: allow-literal(an arbitrary moderate modulus)
        Dd::ONE - Dd::from_f64(2.0_f64.powi(-80)), // lint: allow-literal(1 - k = 2^-80, a modulus near the edge)
        edge,
    ]
}

/// At φ = `Dd::FRAC_PI_2` (the double-double nearest π/2, which exceeds π/2 by about 2⁻¹⁰⁹),
/// F, E(φ, k) and Π equal their exact values at that φ within the registered bounds, also at the
/// edge of the modulus domain, and differ from K, E(k) and the complete Π by the exact
/// increment (positive: φ > π/2), not by its negative. A φ just above π/2 with `φ.hi ≤ c₀` must
/// not be folded back below π/2 by `cos²φ`.
///
/// Verifies: NUM-008
#[test]
fn incomplete_at_half_pi_meets_complete() {
    let mut cc = consts();
    let bf_ = Bound::load("SPECIAL-DD-ELLIPF-REL-ERR").allowed();
    let be = Bound::load("SPECIAL-DD-ELLIPEINC-ERR").allowed();
    let bp = Bound::load("SPECIAL-DD-ELLIPPI-REL-ERR").allowed();
    let bk = Bound::load("SPECIAL-DD-ELLIPK-REL-ERR").allowed();
    let a2 = Dd::from_f64(0.5); // lint: allow-literal(an arbitrary characteristic in the domain)
    let phi = Dd::FRAC_PI_2;
    for k in half_pi_moduli() {
        let x = legendre_exact(phi, a2, k, &mut cc);
        let (f, e, p) = (ellipf(phi, k), ellipeinc(phi, k), ellippi(phi, a2, k));
        let ef = rel_u2(&big_dd(f), &x.f);
        let ee = err_over_u2(e, &x.e, &x.f);
        let ep = rel_u2(&big_dd(p), &x.p);
        println!("phi = Dd::FRAC_PI_2, k = {k:?}: F {ef}, E {ee}, Pi {ep} u^2");
        assert!(ef <= bf_ && ee <= be && ep <= bp, "k {k:?}: {ef} {ee} {ep}");
        // F − K against the exact increment, within the F and K bounds (absolute, scaled by K).
        let (kk, ek, pk) = complete3_exact(a2, k, &mut cc);
        let tol = (bf_ + bk) * common::U2 * to_f64(&kk);
        for (got, exact, complete) in [(f - ellipk(k), &x.f, &kk), (e - ellipe(k), &x.e, &ek)] {
            let inc = exact.sub(complete, P, RM);
            assert!(
                (got.to_f64() - to_f64(&inc)).abs() <= tol,
                "k {k:?}: increment {got:?} vs exact {}",
                to_f64(&inc)
            );
        }
        let inc = to_f64(&x.p.sub(&pk, P, RM));
        assert!(
            inc > 0.0,
            "the exact Pi increment is positive at phi > pi/2"
        );
    }
}

/// F(π/2 ± δ, k) − K(k) for δ ∈ {2⁻¹⁰⁰, 2⁻⁸⁰, 2⁻⁶⁰} has the sign of ±δ and the exact magnitude
/// (about δ/k′), checked against the Landen oracle extended by F(φ) = 2K − F(π − φ); F itself is
/// within its bound of the exact value. φ = `Dd::FRAC_PI_2` ± δ (π/2 + about 2⁻¹⁰⁹ ± δ).
///
/// Verifies: NUM-008
#[test]
fn f_across_half_pi_has_the_right_increment() {
    let mut cc = consts();
    let bf_ = Bound::load("SPECIAL-DD-ELLIPF-REL-ERR").allowed();
    let bk = Bound::load("SPECIAL-DD-ELLIPK-REL-ERR").allowed();
    let deltas = [-100, -80, -60].map(|e| 2.0_f64.powi(e)); // lint: allow-literal(offsets 2^-100, 2^-80, 2^-60 from pi/2)
    for k in half_pi_moduli() {
        let kk = big_dd(ellipk(k));
        let tol = (bf_ + bk) * common::U2 * to_f64(&kk);
        for d in deltas {
            for sign in [1.0, -1.0] {
                let phi = Dd::FRAC_PI_2 + Dd::from_f64(sign * d);
                let x = legendre_exact(phi, Dd::ZERO, k, &mut cc);
                let f = ellipf(phi, k);
                let e = rel_u2(&big_dd(f), &x.f);
                assert!(e <= bf_, "F at pi/2 {sign} {d}, k {k:?}: {e} u^2");
                let got = (f - ellipk(k)).to_f64();
                let (exact, _, _) = complete3_exact(Dd::ZERO, k, &mut cc);
                let inc = to_f64(&x.f.sub(&exact, P, RM));
                assert!(
                    (got - inc).abs() <= tol,
                    "F - K at pi/2 {sign} {d}, k {k:?}: {got} vs exact {inc}"
                );
                if inc.abs() > tol {
                    assert_eq!(got.signum(), sign, "sign of F - K at pi/2 {sign} {d}");
                }
            }
        }
    }
}

/// F, E(φ, k) and Π are non-decreasing in φ on fine double-double grids across π/2 (steps 2⁻¹⁰⁶,
/// the spacing of the trailing word there, and 2⁻⁸⁰), for the moduli of
/// [`half_pi_moduli`]. A function is checked on a grid only where the step changes it by more
/// than 2⁻⁹⁰ (about h/k′ for F and Π, h·k′ for E near π/2): a smaller change is below the
/// registered errors (a few u²), where rounding may order neighbours either way.
///
/// Verifies: NUM-008
#[test]
fn incomplete_integrals_are_monotone_across_half_pi() {
    let a2 = Dd::from_f64(0.5); // lint: allow-literal(an arbitrary characteristic in the domain)
    let steps = [-106, -80].map(|e| 2.0_f64.powi(e)); // lint: allow-literal(grid steps 2^-106 and 2^-80)
    let n = 64; // lint: allow-literal(grid half-width, not physical)
    let min_increment = 2.0_f64.powi(-90); // lint: allow-literal(smallest increment tested, far above the registered errors)
    for k in half_pi_moduli() {
        let a = k.abs();
        let kp = ((Dd::ONE - a) * (Dd::ONE + a)).sqrt().to_f64();
        for h in steps {
            // dF/dφ and dΠ/dφ are about 1/k′ near π/2, dE/dφ about k′.
            let (test_fp, test_e) = (h / kp >= min_increment, h * kp >= min_increment);
            let mut prev: Option<(Dd, Dd, Dd)> = None;
            for j in -n..=n {
                let phi = Dd::FRAC_PI_2 + Dd::from_f64(f64::from(j) * h);
                let cur = (ellipf(phi, k), ellipeinc(phi, k), ellippi(phi, a2, k));
                if let Some(p) = prev {
                    let fp = cur.0 >= p.0 && cur.2 >= p.2;
                    assert!(
                        !test_fp || fp,
                        "F or Pi not monotone at {phi:?}, k {k:?}, step {h}"
                    );
                    assert!(
                        !test_e || cur.1 >= p.1,
                        "E not monotone at {phi:?}, k {k:?}, step {h}"
                    );
                }
                prev = Some(cur);
            }
        }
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
    run(CASES, (phi_f64(), a2_f64(), k_f64()), |(phi, a2, k)| {
        assert!(same(ellipk(k), ellipk(d(k))), "K {k}");
        assert!(same(ellipe(k), ellipe(d(k))), "E {k}");
        assert!(same(ellipf(phi, k), ellipf(d(phi), d(k))), "F {phi} {k}");
        assert!(
            same(ellipeinc(phi, k), ellipeinc(d(phi), d(k))),
            "E {phi} {k}"
        );
        assert!(
            same(ellippi(phi, a2, k), ellippi(d(phi), d(a2), d(k))),
            "Pi {phi} {a2} {k}"
        );
        checked += 1;
    });
    assert_eq!(checked, CASES);
}

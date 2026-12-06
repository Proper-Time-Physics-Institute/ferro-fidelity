// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-002, NUM-004: the f64 and double-double backends against an arbitrary-precision oracle
//! (`astro-float`, MIT, 384-bit working precision or more), as `proptest` property tests.
//!
//! Every operation has a pre-registered bound in `tests/vectors/real-backends.toml` (proved
//! bounds cite their theorem; elementary-function bounds are engineering bounds) or, for the f64
//! elementary functions of the pinned `libm` crate (ADR-0008 option B2), in
//! `tests/vectors/elementary-functions.toml` (vectors `REAL-F64-*-ULP`, engineering targets). Each test runs a
//! deterministic `proptest` runner (`ChaCha` seed, no failure persistence), asserts every case
//! against the bound, and prints the largest error it saw, the bound and the number of cases.
//!
//! Error units: `u² = 2⁻¹⁰⁶` (relative or absolute, as the vector says) for double-double; ulp of
//! the exact result for f64. Inputs are normalised double-words `hi + lo` with `hi = ±m·2ᵉ`,
//! `m ∈ [1, 2)` uniform in its 52 fraction bits, `lo = hi·t·2⁻⁵³`, `t ∈ (−1, 1)`.

#![allow(
    clippy::unwrap_used,
    reason = "test file: a failed unwrap is a test failure with a clear message"
)]

mod common;

use astro_float::{BigFloat, Consts, RoundingMode, Sign};
use ferro_fidelity_real::{DoubleDouble, Real};
use proptest::prelude::*;
use proptest::test_runner::{Config, RngAlgorithm, TestCaseError, TestRng, TestRunner};
use std::cell::{Cell, RefCell};

/// Oracle working precision (bits): far beyond the 106 of a double-double.
const P: usize = 384;
const RM: RoundingMode = RoundingMode::ToEven;
/// Cases per operation (basic operations, elementary functions).
const BASIC_CASES: u32 = 4096; // lint: allow-literal(proptest case count, not physical)
const ELEMENTARY_CASES: u32 = 1024; // lint: allow-literal(proptest case count, not physical)

/// Scale of the exact lift of a subnormal binary64 into the normal range (`x·2^54` is normal and
/// exact for every subnormal `x`).
const SUBNORMAL_LIFT: i32 = 54;

/// The exact value of `x` in the oracle. `BigFloat::from_f64` does not convert subnormals
/// exactly (it returns 0 for the smallest one), so a subnormal is lifted by `2^54` (exact),
/// converted, and scaled back by an exponent shift (exact). Self-checked in
/// `oracle_conversion_of_subnormals`.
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

fn big_dd<R: Real>(x: R) -> BigFloat {
    let (h, l) = x.to_parts();
    big(h).add(&big(l), P, RM)
}

/// Nearest-ish `f64` of a `BigFloat` (truncated to the leading 64-bit word; used only to report
/// and compare errors, where 1e-19 relative is ample). Self-checked in `oracle_conversion`.
fn to_f64(b: &BigFloat) -> f64 {
    if b.is_zero() {
        return 0.0;
    }
    let Some((m, _, s, e, _)) = b.as_raw_parts() else {
        return f64::NAN;
    };
    let top = *m.last().unwrap();
    // The mantissa is 0.1xxx... in binary: value = top / 2^64 * 2^e.
    let hi32 = f64::from(u32::try_from(top >> 32).unwrap());
    let lo32 = f64::from(u32::try_from(top & 0xffff_ffff).unwrap());
    let frac = hi32.mul_add(2.0_f64.powi(32), lo32) * 2.0_f64.powi(-64); // lint: allow-literal(2^32 and 2^64, word-size constants)
    // Scale in two steps so that a subnormal result is not flushed by `powi` underflowing.
    let v = if e < f64::MIN_EXP {
        frac * 2.0_f64.powi(e + SUBNORMAL_LIFT) * 2.0_f64.powi(-SUBNORMAL_LIFT)
    } else {
        frac * 2.0_f64.powi(e)
    };
    if s == Sign::Neg { -v } else { v }
}

const U2: f64 = f64::EPSILON * f64::EPSILON / 4.0; // 2^-106

fn rel_u2(computed: &BigFloat, exact: &BigFloat) -> f64 {
    let d = computed.sub(exact, P, RM).abs();
    if exact.is_zero() {
        return if d.is_zero() { 0.0 } else { f64::INFINITY };
    }
    to_f64(&d.div(&exact.abs(), P, RM)) / U2
}

fn abs_u2(computed: &BigFloat, exact: &BigFloat) -> f64 {
    to_f64(&computed.sub(exact, P, RM).abs()) / U2
}

/// Error of an f64 result in ulps of the exact value (binary64 ulp of [2^(e-1), 2^e) is 2^(e-53)).
/// The division by the ulp is an exponent shift in the oracle, so it also works where `2^(e-53)`
/// or the error itself is below the binary64 range.
fn ulp_err(computed: f64, exact: &BigFloat) -> f64 {
    let mut d = big(computed).sub(exact, P, RM).abs();
    if d.is_nan() {
        return f64::NAN;
    }
    if d.is_zero() {
        return 0.0;
    }
    if exact.is_zero() || d.is_inf() {
        return f64::INFINITY;
    }
    let e = exact.exponent().unwrap();
    let de = d.exponent().unwrap();
    d.set_exponent(de - (e - 53)); // lint: allow-literal(binary64 significand width 53)
    to_f64(&d)
}

fn normal(neg: bool, e: i32, frac: u64) -> f64 {
    let bits = (u64::try_from(1023 + e).unwrap() << 52) | (frac >> 12); // lint: allow-literal(binary64 exponent bias)
    let x = f64::from_bits(bits);
    if neg { -x } else { x }
}

/// Normalised double-words with leading exponent in `e_range`.
fn dd(e_range: std::ops::RangeInclusive<i32>) -> impl Strategy<Value = DoubleDouble> + Clone {
    (any::<bool>(), e_range, any::<u64>(), -1.0_f64..1.0).prop_map(|(neg, e, frac, t)| {
        let hi = normal(neg, e, frac);
        DoubleDouble::from_parts(hi, hi * t * f64::EPSILON / 2.0)
    })
}

/// Double-words uniform in `[lo, hi]` (leading word uniform, trailing word as in [`dd`]).
fn dd_uniform(lo: f64, hi: f64) -> impl Strategy<Value = DoubleDouble> + Clone {
    (lo..=hi, -1.0_f64..1.0)
        .prop_map(|(x, t)| DoubleDouble::from_parts(x, x * t * f64::EPSILON / 2.0))
}

/// Double-words with log-uniform magnitude in `[2^lo_e, 2^hi_e]` and random sign.
fn dd_log(lo_e: i32, hi_e: i32) -> impl Strategy<Value = DoubleDouble> + Clone {
    dd(lo_e..=hi_e - 1)
}

fn f64s(e_range: std::ops::RangeInclusive<i32>) -> impl Strategy<Value = f64> + Clone {
    (any::<bool>(), e_range, any::<u64>()).prop_map(|(neg, e, frac)| normal(neg, e, frac))
}

/// Positive binary64 numbers, log-uniform in `[2^lo_e, 2^(hi_e + 1))`.
fn pos(e_range: std::ops::RangeInclusive<i32>) -> impl Strategy<Value = f64> + Clone {
    f64s(e_range).prop_map(f64::abs)
}

/// Subnormal binary64 numbers (non-zero, random sign, fraction bits uniform).
fn subnormals() -> impl Strategy<Value = f64> + Clone {
    let fraction = (1_u64 << 52) - 1; // lint: allow-literal(binary64 fraction mask, 52 bits)
    (any::<bool>(), any::<u64>()).prop_map(move |(neg, bits)| {
        let x = f64::from_bits((bits & fraction).max(1));
        if neg { -x } else { x }
    })
}

/// Binary64 exponents of the normal range, `[2^-1022, 2^1024)`.
fn all_exponents() -> std::ops::RangeInclusive<i32> {
    f64::MIN_EXP - 1..=f64::MAX_EXP - 1
}

/// Oracle precision for an f64 argument `x = m·2^e`: `P` plus `|e|` bits, so that the reduction of
/// a huge trigonometric argument and the cancellation in `exp(x) − 1` or `1 + x` for a tiny one
/// still leave `P` correct bits.
fn prec_for(x: f64) -> usize {
    let e = big(x).exponent().unwrap_or(0);
    P + usize::try_from(e.unsigned_abs()).unwrap()
}

/// Run `cases` deterministic cases, assert each error against the vector bound, print the max.
fn check<S: Strategy>(id: &str, cases: u32, strategy: S, err: impl Fn(S::Value) -> f64)
where
    S::Value: std::fmt::Debug,
{
    let v = common::Bound::load(id);
    let bound = v.allowed();
    let cfg = Config {
        cases,
        failure_persistence: None,
        ..Config::default()
    };
    let mut runner =
        TestRunner::new_with_rng(cfg, TestRng::deterministic_rng(RngAlgorithm::ChaCha));
    let max = Cell::new(0.0_f64);
    let worst = RefCell::new(String::new());
    let result = runner.run(&strategy, |x| {
        let label = format!("{x:?}");
        let e = err(x);
        if e > max.get() || e.is_nan() {
            max.set(e);
            *worst.borrow_mut() = label;
        }
        if e.is_nan() || e > bound {
            return Err(TestCaseError::fail(format!("{id}: error {e} > {bound}")));
        }
        Ok(())
    });
    println!(
        "{id}: max error {:.4} {} over {cases} cases (bound {bound}); worst input {}",
        max.get(),
        v.unit,
        worst.borrow()
    );
    result.unwrap();
    v.check(max.get());
}

/// The `BigFloat → f64` helper recovers binary64 values (it is used to report every error).
#[test]
fn oracle_conversion() {
    let samples = [1.0, -0.75, 3.0e-300, 1.0e300, core::f64::consts::PI]; // lint: allow-literal(conversion self-check samples)
    for x in samples {
        let back = to_f64(&big(x));
        assert!((back - x).abs() <= x.abs() * f64::EPSILON, "{x} -> {back}");
    }
    assert_eq!(big(1.0).exponent(), Some(1));
}

/// The oracle holds subnormal binary64 numbers exactly: known subnormals (the smallest, the
/// largest, one in between, and negatives) round-trip through it, and each equals `2^-54` times
/// the exactly converted normal number `x·2^54`.
#[test]
fn oracle_conversion_of_subnormals() {
    let samples = [
        f64::from_bits(1),
        f64::from_bits(0x000f_ffff_ffff_ffff), // lint: allow-literal(bit pattern of the largest subnormal)
        f64::from_bits(0x0000_0000_dead_beef), // lint: allow-literal(bit pattern of a subnormal)
        -f64::from_bits(2),
        -f64::MIN_POSITIVE / 2.0,
    ];
    let lift = 2.0_f64.powi(SUBNORMAL_LIFT);
    for x in samples {
        assert!(x.abs() < f64::MIN_POSITIVE && x != 0.0);
        let b = big(x);
        assert_eq!(
            to_f64(&b).to_bits(),
            x.to_bits(),
            "{x:e} does not round-trip"
        );
        let scaled = b.mul(&BigFloat::from_f64(lift, P), P, RM);
        assert_eq!(
            scaled.cmp(&BigFloat::from_f64(x * lift, P)),
            Some(0),
            "{x:e} is not held exactly"
        );
    }
}

/// Verifies: NUM-002, NUM-003
#[test]
fn dd_add_sub_within_jmp2017_theorem_3_1() {
    let s = (dd(-60..=60), dd(-60..=60));
    check("REAL-DD-ADD-REL-ERR", BASIC_CASES, s.clone(), |(a, b)| {
        rel_u2(&big_dd(a + b), &big_dd(a).add(&big_dd(b), P, RM))
    });
    // Same exponents force heavy cancellation, the hard case of Alg. 6.
    check("REAL-DD-SUB-REL-ERR", BASIC_CASES, s, |(a, b)| {
        rel_u2(&big_dd(a - b), &big_dd(a).sub(&big_dd(b), P, RM))
    });
    check(
        "REAL-DD-SUB-REL-ERR",
        BASIC_CASES,
        (dd(0..=0), dd(0..=0)),
        |(a, b)| rel_u2(&big_dd(a - b), &big_dd(a).sub(&big_dd(b), P, RM)),
    );
}

/// Verifies: NUM-002, NUM-003
#[test]
fn dd_mul_scale_muladd_within_jmp2017() {
    check(
        "REAL-DD-MUL-REL-ERR",
        BASIC_CASES,
        (dd(-60..=60), dd(-60..=60)),
        |(a, b)| rel_u2(&big_dd(a * b), &big_dd(a).mul(&big_dd(b), P, RM)),
    );
    check(
        "REAL-DD-SCALE-REL-ERR",
        BASIC_CASES,
        (dd(-60..=60), f64s(-60..=60)),
        |(a, k)| rel_u2(&big_dd(a.scale(k)), &big_dd(a).mul(&big(k), P, RM)),
    );
    check(
        "REAL-DD-MULADD-ERR",
        BASIC_CASES,
        (dd(-30..=30), dd(-30..=30), dd(-60..=60)),
        |(a, b, c)| {
            let ab = big_dd(a).mul(&big_dd(b), P, RM);
            let exact = ab.add(&big_dd(c), P, RM);
            let scale = ab.abs().add(&big_dd(c).abs(), P, RM);
            let d = big_dd(a.mul_add(b, c)).sub(&exact, P, RM).abs();
            to_f64(&d.div(&scale, P, RM)) / U2
        },
    );
}

/// Verifies: NUM-002, NUM-003
#[test]
fn dd_div_recip_sqrt_within_proved_bounds() {
    check(
        "REAL-DD-DIV-REL-ERR",
        BASIC_CASES,
        (dd(-60..=60), dd(-60..=60)),
        |(a, b)| rel_u2(&big_dd(a / b), &big_dd(a).div(&big_dd(b), P, RM)),
    );
    check("REAL-DD-RECIP-REL-ERR", BASIC_CASES, dd(-200..=200), |a| {
        rel_u2(&big_dd(a.recip()), &big_dd(a).reciprocal(P, RM))
    });
    check(
        "REAL-DD-HYPOT-REL-ERR",
        BASIC_CASES,
        (dd(-200..=200), dd(-200..=200)),
        |(a, b)| {
            let (x, y) = (big_dd(a), big_dd(b));
            let exact = x.mul(&x, P, RM).add(&y.mul(&y, P, RM), P, RM).sqrt(P, RM);
            rel_u2(&big_dd(a.hypot(b)), &exact)
        },
    );
    check("REAL-DD-SQRT-REL-ERR", BASIC_CASES, dd(-200..=200), |a| {
        let a = a.abs();
        rel_u2(&big_dd(a.sqrt()), &big_dd(a).sqrt(P, RM))
    });
}

/// Verifies: NUM-002
#[test]
fn dd_exp_family_within_engineering_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    check(
        "REAL-DD-EXP-REL-ERR",
        ELEMENTARY_CASES,
        dd_uniform(-600.0, 700.0), // lint: allow-literal(NUM-002 test domain, see vector)
        |x| {
            let exact = big_dd(x).exp(P, RM, &mut cc.borrow_mut());
            rel_u2(&big_dd(x.exp()), &exact)
        },
    );
    let expm1 = |x: DoubleDouble| {
        let exact = big_dd(x)
            .exp(P, RM, &mut cc.borrow_mut())
            .sub(&big(1.0), P, RM);
        rel_u2(&big_dd(x.exp_m1()), &exact)
    };
    check(
        "REAL-DD-EXPM1-REL-ERR",
        ELEMENTARY_CASES,
        dd_uniform(-30.0, 30.0), // lint: allow-literal(NUM-002 test domain, see vector)
        expm1,
    );
    check(
        "REAL-DD-EXPM1-REL-ERR",
        ELEMENTARY_CASES,
        dd_log(-40, -1),
        expm1,
    );
    check(
        "REAL-DD-POWF-REL-ERR",
        ELEMENTARY_CASES,
        (dd_uniform(1.0e-3, 1.0e3), dd_uniform(-20.0, 20.0)), // lint: allow-literal(NUM-002 test domain, see vector)
        |(x, y)| {
            let exact = big_dd(x).pow(&big_dd(y), P, RM, &mut cc.borrow_mut());
            rel_u2(&big_dd(x.powf(y)), &exact)
        },
    );
}

/// Verifies: NUM-002
#[test]
fn dd_log_family_within_engineering_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let ln = |x: DoubleDouble| {
        let x = x.abs();
        let exact = big_dd(x).ln(P, RM, &mut cc.borrow_mut());
        rel_u2(&big_dd(x.ln()), &exact)
    };
    check("REAL-DD-LN-REL-ERR", ELEMENTARY_CASES, dd(-500..=500), ln);
    check(
        "REAL-DD-LN-REL-ERR",
        ELEMENTARY_CASES,
        dd_log(-60, -4).prop_map(|d| DoubleDouble::ONE + d),
        ln,
    );
    let ln1p = |x: DoubleDouble| {
        let exact = big_dd(x)
            .add(&big(1.0), P, RM)
            .ln(P, RM, &mut cc.borrow_mut());
        rel_u2(&big_dd(x.ln_1p()), &exact)
    };
    check(
        "REAL-DD-LN1P-REL-ERR",
        ELEMENTARY_CASES,
        dd_uniform(-0.9, 100.0), // lint: allow-literal(NUM-002 test domain, see vector)
        ln1p,
    );
    check(
        "REAL-DD-LN1P-REL-ERR",
        ELEMENTARY_CASES,
        dd_log(-40, -1),
        ln1p,
    );
}

/// Verifies: NUM-002
#[test]
fn dd_trig_within_engineering_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let dom = dd_uniform(-1.0e4, 1.0e4); // lint: allow-literal(NUM-002 test domain, see vector)
    check("REAL-DD-SIN-ABS-ERR", ELEMENTARY_CASES, dom.clone(), |x| {
        abs_u2(
            &big_dd(x.sin()),
            &big_dd(x).sin(P, RM, &mut cc.borrow_mut()),
        )
    });
    check("REAL-DD-COS-ABS-ERR", ELEMENTARY_CASES, dom, |x| {
        abs_u2(
            &big_dd(x.cos()),
            &big_dd(x).cos(P, RM, &mut cc.borrow_mut()),
        )
    });
    let unit = dd_uniform(-0.999, 0.999); // lint: allow-literal(NUM-002 test domain, see vector)
    check(
        "REAL-DD-ASIN-ABS-ERR",
        ELEMENTARY_CASES,
        unit.clone(),
        |x| {
            abs_u2(
                &big_dd(x.asin()),
                &big_dd(x).asin(P, RM, &mut cc.borrow_mut()),
            )
        },
    );
    check("REAL-DD-ACOS-ABS-ERR", ELEMENTARY_CASES, unit, |x| {
        abs_u2(
            &big_dd(x.acos()),
            &big_dd(x).acos(P, RM, &mut cc.borrow_mut()),
        )
    });
    let side = dd_uniform(-1.0e3, 1.0e3); // lint: allow-literal(NUM-002 test domain, see vector)
    check(
        "REAL-DD-ATAN2-ABS-ERR",
        ELEMENTARY_CASES,
        (side.clone(), side),
        |(y, x)| {
            let mut cc = cc.borrow_mut();
            let (by, bx) = (big_dd(y), big_dd(x));
            let base = by.div(&bx, P, RM).atan(P, RM, &mut cc);
            let pi = cc.pi(P, RM);
            let exact = if x.hi() > 0.0 {
                base
            } else if y.hi() >= 0.0 {
                base.add(&pi, P, RM)
            } else {
                base.sub(&pi, P, RM)
            };
            abs_u2(&big_dd(y.atan2(x)), &exact)
        },
    );
}

/// Verifies: NUM-002, NUM-003
#[test]
fn f64_basic_operations_are_correctly_rounded() {
    let pair = (f64s(-100..=100), f64s(-100..=100));
    check("REAL-F64-ADD-ULP", BASIC_CASES, pair.clone(), |(a, b)| {
        ulp_err(add(a, b), &big(a).add(&big(b), P, RM))
    });
    check("REAL-F64-SUB-ULP", BASIC_CASES, pair.clone(), |(a, b)| {
        ulp_err(sub(a, b), &big(a).sub(&big(b), P, RM))
    });
    check("REAL-F64-MUL-ULP", BASIC_CASES, pair.clone(), |(a, b)| {
        ulp_err(mul(a, b), &big(a).mul(&big(b), P, RM))
    });
    check("REAL-F64-DIV-ULP", BASIC_CASES, pair, |(a, b)| {
        ulp_err(div(a, b), &big(a).div(&big(b), P, RM))
    });
    check("REAL-F64-SQRT-ULP", BASIC_CASES, f64s(-100..=100), |a| {
        let a = a.abs();
        ulp_err(Real::sqrt(a), &big(a).sqrt(P, RM))
    });
    check("REAL-F64-RECIP-ULP", BASIC_CASES, f64s(-100..=100), |a| {
        ulp_err(Real::recip(a), &big(a).reciprocal(P, RM))
    });
    check(
        "REAL-F64-MULADD-ULP",
        BASIC_CASES,
        (f64s(-50..=50), f64s(-50..=50), f64s(-100..=100)),
        |(a, b, c)| {
            let exact = big(a).mul(&big(b), P, RM).add(&big(c), P, RM);
            ulp_err(Real::mul_add(a, b, c), &exact)
        },
    );
}

/// The four operations through the `Real` bound (for f64 they are the hardware operations).
fn add<R: Real>(a: R, b: R) -> R {
    a + b
}
fn sub<R: Real>(a: R, b: R) -> R {
    a - b
}
fn mul<R: Real>(a: R, b: R) -> R {
    a * b
}
fn div<R: Real>(a: R, b: R) -> R {
    a / b
}

/// The f64 sine and cosine, from the pinned `libm` crate, are within their pre-registered ulp
/// bounds on uniform arguments and on log-uniform arguments over the whole normal range (the
/// oracle carries `P + |e|` bits, enough for the argument reduction).
///
/// Verifies: NUM-004
#[test]
fn f64_sin_cos_within_preregistered_ulp_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let uniform = -1.0e4..1.0e4; // lint: allow-literal(test domain, as for the double-double trigonometric functions)
    let sin = |x: f64| {
        let exact = big(x).sin(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::sin(x), &exact)
    };
    let cos = |x: f64| {
        let exact = big(x).cos(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::cos(x), &exact)
    };
    check("REAL-F64-SIN-ULP", ELEMENTARY_CASES, uniform.clone(), sin);
    check(
        "REAL-F64-SIN-ULP",
        ELEMENTARY_CASES,
        f64s(all_exponents()),
        sin,
    );
    check("REAL-F64-COS-ULP", ELEMENTARY_CASES, uniform, cos);
    check(
        "REAL-F64-COS-ULP",
        ELEMENTARY_CASES,
        f64s(all_exponents()),
        cos,
    );
}

/// The f64 arc sine, arc cosine and four-quadrant arc tangent are within their pre-registered ulp
/// bounds. `atan2` is drawn over the whole normal range in both arguments, excluding pairs whose
/// result would be subnormal (`|y/x| < 2·2^-1022`), and on a uniform square.
///
/// Verifies: NUM-004
#[test]
fn f64_inverse_trig_within_preregistered_ulp_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let unit = -1.0..=1.0;
    let small = f64s(f64::MIN_EXP - 1..=-1);
    let asin = |x: f64| {
        let exact = big(x).asin(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::asin(x), &exact)
    };
    let acos = |x: f64| {
        let exact = big(x).acos(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::acos(x), &exact)
    };
    check("REAL-F64-ASIN-ULP", ELEMENTARY_CASES, unit.clone(), asin);
    check("REAL-F64-ASIN-ULP", ELEMENTARY_CASES, small.clone(), asin);
    check("REAL-F64-ACOS-ULP", ELEMENTARY_CASES, unit, acos);
    check("REAL-F64-ACOS-ULP", ELEMENTARY_CASES, small, acos);
    let atan2 = |(y, x): (f64, f64)| {
        let mut cc = cc.borrow_mut();
        let base = big(y).div(&big(x), P, RM).atan(P, RM, &mut cc);
        let pi = cc.pi(P, RM);
        let exact = if x > 0.0 {
            base
        } else if y.is_sign_positive() {
            base.add(&pi, P, RM)
        } else {
            base.sub(&pi, P, RM)
        };
        ulp_err(Real::atan2(y, x), &exact)
    };
    let side = -1.0e3..1.0e3; // lint: allow-literal(test domain, as for the double-double atan2)
    check(
        "REAL-F64-ATAN2-ULP",
        ELEMENTARY_CASES,
        (side.clone(), side).prop_filter("not both zero", |&(y, x)| y != 0.0 || x != 0.0),
        atan2,
    );
    check(
        "REAL-F64-ATAN2-ULP",
        ELEMENTARY_CASES,
        (f64s(all_exponents()), f64s(all_exponents())).prop_filter("normal result", |&(y, x)| {
            (y / x).abs() >= 2.0 * f64::MIN_POSITIVE
        }),
        atan2,
    );
}

/// The f64 exponential and `exp_m1` are within their pre-registered ulp bounds on their stated
/// domains, uniform and (for small `|x|`) log-uniform.
///
/// Verifies: NUM-004
#[test]
fn f64_exp_family_within_preregistered_ulp_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let exp = |x: f64| {
        let exact = big(x).exp(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::exp(x), &exact)
    };
    let expm1 = |x: f64| {
        let p = prec_for(x);
        let exact = big(x)
            .exp(p, RM, &mut cc.borrow_mut())
            .sub(&big(1.0), p, RM);
        ulp_err(Real::exp_m1(x), &exact)
    };
    let exp_domain = -708.0..=709.7; // lint: allow-literal(domain of REAL-F64-EXP-ULP, see vector)
    let expm1_domain = -40.0..=709.7; // lint: allow-literal(domain of REAL-F64-EXPM1-ULP, see vector)
    check("REAL-F64-EXP-ULP", ELEMENTARY_CASES, exp_domain, exp);
    check(
        "REAL-F64-EXP-ULP",
        ELEMENTARY_CASES,
        f64s(f64::MIN_EXP - 1..=8), // lint: allow-literal(|x| < 2^9 stays inside the domain)
        exp,
    );
    check("REAL-F64-EXPM1-ULP", ELEMENTARY_CASES, expm1_domain, expm1);
    check(
        "REAL-F64-EXPM1-ULP",
        ELEMENTARY_CASES,
        f64s(f64::MIN_EXP - 1..=4), // lint: allow-literal(|x| < 2^5 stays inside the domain)
        expm1,
    );
}

/// The f64 natural logarithm and `ln_1p` are within their pre-registered ulp bounds: `ln` over
/// every normal positive number, around 1 and near 1; `ln_1p` on (−1, 1], for small `|x|` and
/// up to 2^1000.
///
/// Verifies: NUM-004
#[test]
fn f64_log_family_within_preregistered_ulp_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let ln = |x: f64| {
        let exact = big(x).ln(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::ln(x), &exact)
    };
    check(
        "REAL-F64-LN-ULP",
        ELEMENTARY_CASES,
        pos(all_exponents()),
        ln,
    );
    check("REAL-F64-LN-ULP", ELEMENTARY_CASES, 0.5..=2.0, ln);
    check(
        "REAL-F64-LN-ULP",
        ELEMENTARY_CASES,
        f64s(-60..=-4).prop_map(|d| 1.0 + d), // lint: allow-literal(offsets below 2^-3, as for the double-double ln)
        ln,
    );
    let ln1p = |x: f64| {
        let p = prec_for(x);
        let exact = big(x).add(&big(1.0), p, RM).ln(p, RM, &mut cc.borrow_mut());
        ulp_err(Real::ln_1p(x), &exact)
    };
    check(
        "REAL-F64-LN1P-ULP",
        ELEMENTARY_CASES,
        (-1.0..=1.0).prop_filter("inside (-1, 1]", |&x| x > -1.0),
        ln1p,
    );
    check(
        "REAL-F64-LN1P-ULP",
        ELEMENTARY_CASES,
        f64s(f64::MIN_EXP - 1..=-2),
        ln1p,
    );
    check(
        "REAL-F64-LN1P-ULP",
        ELEMENTARY_CASES,
        pos(-1..=999), // lint: allow-literal(up to 2^1000, the domain of REAL-F64-LN1P-ULP)
        ln1p,
    );
}

/// The f64 power and `hypot` are within their pre-registered ulp bounds: `powf` for x in
/// [2^-20, 2^20] (log-uniform and uniform) and y uniform in [−50, 50]; `hypot` over pairs whose
/// result cannot overflow (log-uniform below 2^1022) and on a uniform square.
///
/// Verifies: NUM-004
#[test]
fn f64_powf_hypot_within_preregistered_ulp_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let powf = |(x, y): (f64, f64)| {
        let exact = big(x).pow(&big(y), P, RM, &mut cc.borrow_mut());
        ulp_err(Real::powf(x, y), &exact)
    };
    let e_max = 20; // lint: allow-literal(x in [2^-20, 2^20], the domain of REAL-F64-POWF-ULP)
    let y_max = 50.0; // lint: allow-literal(y in [-50, 50], the domain of REAL-F64-POWF-ULP)
    let (x_lo, x_hi) = (2.0_f64.powi(-e_max), 2.0_f64.powi(e_max));
    check(
        "REAL-F64-POWF-ULP",
        ELEMENTARY_CASES,
        (pos(-e_max..=e_max - 1), -y_max..=y_max),
        powf,
    );
    check(
        "REAL-F64-POWF-ULP",
        ELEMENTARY_CASES,
        (x_lo..=x_hi, -y_max..=y_max),
        powf,
    );
    let hypot = |(x, y): (f64, f64)| {
        let (bx, by) = (big(x), big(y));
        let exact = bx
            .mul(&bx, P, RM)
            .add(&by.mul(&by, P, RM), P, RM)
            .sqrt(P, RM);
        ulp_err(Real::hypot(x, y), &exact)
    };
    let below_overflow = f64::MIN_EXP - 1..=f64::MAX_EXP - 3;
    check(
        "REAL-F64-HYPOT-ULP",
        ELEMENTARY_CASES,
        (f64s(below_overflow.clone()), f64s(below_overflow)),
        hypot,
    );
    let side = -1.0e3..1.0e3; // lint: allow-literal(uniform test square)
    check(
        "REAL-F64-HYPOT-ULP",
        ELEMENTARY_CASES,
        (side.clone(), side),
        hypot,
    );
}

/// The f64 tangent and arc tangent, from the pinned `libm` crate, are within their pre-registered
/// ulp bounds on all finite arguments: uniform and log-uniform over the whole normal range (the
/// oracle carries `P + |e|` bits, enough for the argument reduction of `tan`).
///
/// Verifies: NUM-004
#[test]
fn f64_tan_atan_within_preregistered_ulp_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let tan = |x: f64| {
        let exact = big(x).tan(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::tan(x), &exact)
    };
    let atan = |x: f64| {
        let exact = big(x).atan(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::atan(x), &exact)
    };
    let uniform = -1.0e4..1.0e4; // lint: allow-literal(uniform test range, as for the f64 sine)
    check("REAL-F64-TAN-ULP", ELEMENTARY_CASES, uniform.clone(), tan);
    check(
        "REAL-F64-TAN-ULP",
        ELEMENTARY_CASES,
        f64s(all_exponents()),
        tan,
    );
    check("REAL-F64-ATAN-ULP", ELEMENTARY_CASES, uniform, atan);
    check(
        "REAL-F64-ATAN-ULP",
        ELEMENTARY_CASES,
        f64s(all_exponents()),
        atan,
    );
}

/// The unreduced double-double sine kernel is accurate in the relative sense on
/// `2⁻⁹⁰⁰ ≤ |x| ≤ π/4` (uniform and log-uniform), the property the `atan` budget and several L1
/// budgets rely on.
///
/// Verifies: NUM-005, NUM-002
#[test]
fn dd_sin_small_within_relative_bound() {
    let cc = RefCell::new(Consts::new().unwrap());
    let sin = |x: DoubleDouble| {
        let exact = big_dd(x).sin(P, RM, &mut cc.borrow_mut());
        rel_u2(&big_dd(x.sin()), &exact)
    };
    let quarter = core::f64::consts::FRAC_PI_4;
    check(
        "REAL-DD-SIN-SMALL-REL-ERR",
        ELEMENTARY_CASES,
        dd_uniform(-quarter, quarter),
        sin,
    );
    check(
        "REAL-DD-SIN-SMALL-REL-ERR",
        ELEMENTARY_CASES,
        dd_log(-900, -1), // lint: allow-literal(2^-900 <= |x| < 2^-1, the domain of REAL-DD-SIN-SMALL-REL-ERR)
        sin,
    );
}

/// The double-double tangent's absolute error divided by `1 + tan² x` is within its bound on
/// `|x| ≤ 10⁴` (uniform and log-uniform), and the arc tangent's relative error is within its
/// bound on `2⁻⁹⁰⁰ ≤ |x| ≤ max finite` (log-uniform over the whole range and uniform near 0).
///
/// Verifies: NUM-005, NUM-002
#[test]
fn dd_tan_atan_within_engineering_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let tan = |x: DoubleDouble| {
        let exact = big_dd(x).tan(P, RM, &mut cc.borrow_mut());
        let norm = exact.mul(&exact, P, RM).add(&big(1.0), P, RM);
        let d = big_dd(x.tan()).sub(&exact, P, RM).abs();
        to_f64(&d.div(&norm, P, RM)) / U2
    };
    let tan_max = 1.0e4; // lint: allow-literal(|x| <= 1e4, the domain of REAL-DD-TAN-NORM-ERR)
    check(
        "REAL-DD-TAN-NORM-ERR",
        ELEMENTARY_CASES,
        dd_uniform(-tan_max, tan_max),
        tan,
    );
    check(
        "REAL-DD-TAN-NORM-ERR",
        ELEMENTARY_CASES,
        dd_log(-900, 13).prop_filter("inside |x| <= 1e4", move |x| x.abs().hi() <= tan_max), // lint: allow-literal(2^13 > 1e4, filtered to the domain)
        tan,
    );
    // Near the poles (k + 1/2)π, where 1 + tan² is large: offsets log-uniform in [2^-60, 2^-1).
    let poles = 3000_i32; // lint: allow-literal(number of poles drawn from, (k + 1/2)pi < 1e4)
    check(
        "REAL-DD-TAN-NORM-ERR",
        ELEMENTARY_CASES,
        (-poles..poles, dd_log(-60, -1)).prop_map(|(k, d)| {
            DoubleDouble::PI * (DoubleDouble::from_i32(k) + DoubleDouble::HALF) + d
        }),
        tan,
    );
    let atan = |x: DoubleDouble| {
        let exact = big_dd(x).atan(P, RM, &mut cc.borrow_mut());
        rel_u2(&big_dd(x.atan()), &exact)
    };
    check(
        "REAL-DD-ATAN-REL-ERR",
        ELEMENTARY_CASES,
        dd(-900..=f64::MAX_EXP - 1), // lint: allow-literal(2^-900 <= |x| <= max finite, the domain of REAL-DD-ATAN-REL-ERR)
        atan,
    );
    check(
        "REAL-DD-ATAN-REL-ERR",
        ELEMENTARY_CASES,
        dd_uniform(-4.0, 4.0),
        atan,
    );
}

/// Special values of the new functions (NUM-005 acceptance: `tan 0 = 0`), checked exactly: signs
/// of zeros are kept by the odd functions, `atan(±∞) = ±π/2`, NaN in gives NaN out.
///
/// Verifies: NUM-005, NUM-004
#[test]
#[allow(
    clippy::float_cmp,
    reason = "special values have exact expected results"
)]
fn tan_atan_special_values() {
    let dd_zero = DoubleDouble::ZERO;
    for z in [dd_zero, -dd_zero] {
        assert_eq!(z.tan().hi().to_bits(), z.hi().to_bits());
        assert_eq!(z.atan().hi().to_bits(), z.hi().to_bits());
        assert_eq!(
            z.sin().hi(),
            0.0,
            "sin 0 = 0 (REAL-DD-SIN-SMALL-REL-ERR, x = 0)"
        );
    }
    for z in [0.0_f64, -0.0] {
        assert_eq!(Real::tan(z).to_bits(), z.to_bits());
        assert_eq!(Real::atan(z).to_bits(), z.to_bits());
    }
    let inf = DoubleDouble::from_f64(f64::INFINITY);
    assert_eq!(inf.atan(), DoubleDouble::FRAC_PI_2);
    assert_eq!((-inf).atan(), -DoubleDouble::FRAC_PI_2);
    assert!(inf.tan().is_nan());
    let nan = DoubleDouble::from_f64(f64::NAN);
    assert!(nan.tan().is_nan() && nan.atan().is_nan());
    assert_eq!(Real::atan(f64::INFINITY), core::f64::consts::FRAC_PI_2);
    assert!(Real::tan(f64::INFINITY).is_nan());
}

/// The f64 hyperbolic functions, from the pinned `libm` crate, are within their pre-registered
/// ulp bounds: `sinh`, `cosh` on `|x| ≤ 709` (uniform, and log-uniform below 2^9), `tanh` on all
/// finite arguments (uniform near 0 and log-uniform over the normal range).
///
/// Verifies: NUM-004
#[test]
fn f64_hyperbolic_within_preregistered_ulp_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let sinh = |x: f64| {
        let exact = big(x).sinh(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::sinh(x), &exact)
    };
    let cosh = |x: f64| {
        let exact = big(x).cosh(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::cosh(x), &exact)
    };
    let tanh = |x: f64| {
        let exact = big(x).tanh(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::tanh(x), &exact)
    };
    let x_max = 709.0; // lint: allow-literal(|x| <= 709, the domain of REAL-F64-SINH-ULP and REAL-F64-COSH-ULP)
    let below = f64s(f64::MIN_EXP - 1..=8); // lint: allow-literal(|x| < 2^9 stays inside |x| <= 709)
    check("REAL-F64-SINH-ULP", ELEMENTARY_CASES, -x_max..=x_max, sinh);
    check("REAL-F64-SINH-ULP", ELEMENTARY_CASES, below.clone(), sinh);
    check("REAL-F64-COSH-ULP", ELEMENTARY_CASES, -x_max..=x_max, cosh);
    check("REAL-F64-COSH-ULP", ELEMENTARY_CASES, below, cosh);
    let near = -20.0..=20.0; // lint: allow-literal(uniform test range where tanh is not yet +-1)
    check("REAL-F64-TANH-ULP", ELEMENTARY_CASES, near, tanh);
    check(
        "REAL-F64-TANH-ULP",
        ELEMENTARY_CASES,
        f64s(all_exponents()),
        tanh,
    );
}

/// The f64 inverse hyperbolic functions are within their pre-registered ulp bounds: `asinh` on
/// all finite arguments, `acosh` on [1, max finite] (log-uniform, and `1 + d` for small `d`),
/// `atanh` on (−1, 1) (uniform, and log-uniform towards 0).
///
/// Verifies: NUM-004
#[test]
fn f64_inverse_hyperbolic_within_preregistered_ulp_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let asinh = |x: f64| {
        let exact = big(x).asinh(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::asinh(x), &exact)
    };
    let acosh = |x: f64| {
        let exact = big(x).acosh(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::acosh(x), &exact)
    };
    let atanh = |x: f64| {
        let exact = big(x).atanh(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::atanh(x), &exact)
    };
    let near = -4.0..=4.0;
    check("REAL-F64-ASINH-ULP", ELEMENTARY_CASES, near, asinh);
    check(
        "REAL-F64-ASINH-ULP",
        ELEMENTARY_CASES,
        f64s(all_exponents()),
        asinh,
    );
    check(
        "REAL-F64-ACOSH-ULP",
        ELEMENTARY_CASES,
        pos(0..=f64::MAX_EXP - 1),
        acosh,
    );
    check(
        "REAL-F64-ACOSH-ULP",
        ELEMENTARY_CASES,
        pos(-60..=-1).prop_map(|d| 1.0 + d), // lint: allow-literal(offsets 2^-60 <= d < 1 above x = 1)
        acosh,
    );
    check(
        "REAL-F64-ATANH-ULP",
        ELEMENTARY_CASES,
        (-1.0..=1.0).prop_filter("inside (-1, 1)", |x: &f64| x.abs() < 1.0),
        atanh,
    );
    check(
        "REAL-F64-ATANH-ULP",
        ELEMENTARY_CASES,
        f64s(f64::MIN_EXP - 1..=-1),
        atanh,
    );
}

/// The double-double hyperbolic functions are within their relative bounds: `sinh` on
/// `2⁻⁹⁰⁰ ≤ |x| ≤ 600`, `cosh` on `|x| ≤ 600`, `tanh` on `2⁻⁹⁰⁰ ≤ |x| ≤ max finite` (uniform and
/// log-uniform).
///
/// Verifies: NUM-005, NUM-002
#[test]
fn dd_hyperbolic_within_engineering_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let sinh = |x: DoubleDouble| {
        let exact = big_dd(x).sinh(P, RM, &mut cc.borrow_mut());
        rel_u2(&big_dd(x.sinh()), &exact)
    };
    let cosh = |x: DoubleDouble| {
        let exact = big_dd(x).cosh(P, RM, &mut cc.borrow_mut());
        rel_u2(&big_dd(x.cosh()), &exact)
    };
    let tanh = |x: DoubleDouble| {
        let exact = big_dd(x).tanh(P, RM, &mut cc.borrow_mut());
        rel_u2(&big_dd(x.tanh()), &exact)
    };
    let x_max = 600.0; // lint: allow-literal(|x| <= 600, the domain of REAL-DD-SINH-REL-ERR and REAL-DD-COSH-REL-ERR)
    let below = dd_log(-900, 9); // lint: allow-literal(2^-900 <= |x| < 2^9, inside |x| <= 600)
    check(
        "REAL-DD-SINH-REL-ERR",
        ELEMENTARY_CASES,
        dd_uniform(-x_max, x_max),
        sinh,
    );
    check(
        "REAL-DD-SINH-REL-ERR",
        ELEMENTARY_CASES,
        below.clone(),
        sinh,
    );
    check(
        "REAL-DD-COSH-REL-ERR",
        ELEMENTARY_CASES,
        dd_uniform(-x_max, x_max),
        cosh,
    );
    check("REAL-DD-COSH-REL-ERR", ELEMENTARY_CASES, below, cosh);
    check(
        "REAL-DD-TANH-REL-ERR",
        ELEMENTARY_CASES,
        dd_uniform(-20.0, 20.0), // lint: allow-literal(uniform test range where tanh is not yet +-1)
        tanh,
    );
    check(
        "REAL-DD-TANH-REL-ERR",
        ELEMENTARY_CASES,
        dd(-900..=f64::MAX_EXP - 1), // lint: allow-literal(2^-900 <= |x| <= max finite, the domain of REAL-DD-TANH-REL-ERR)
        tanh,
    );
}

/// The double-double inverse hyperbolic functions are within their relative bounds: `asinh` on
/// `2⁻⁹⁰⁰ ≤ |x| ≤ 2¹⁰⁰⁰`, `acosh` on `1 ≤ x ≤ 2¹⁰⁰⁰` (log-uniform, and `1 + d` for
/// `2⁻¹⁰⁰ ≤ d < 1`), `atanh` on `2⁻⁹⁰⁰ ≤ |x|`, `1 − |x| ≥ 2⁻¹⁰⁰` (log-uniform, and `±(1 − d)` for
/// `2⁻¹⁰⁰ ≤ d < ½`, keeping only inputs with `1 − |x| ≥ 2⁻¹⁰⁰` exactly).
///
/// Verifies: NUM-005, NUM-002
#[test]
fn dd_inverse_hyperbolic_within_engineering_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let asinh = |x: DoubleDouble| {
        let exact = big_dd(x).asinh(P, RM, &mut cc.borrow_mut());
        rel_u2(&big_dd(x.asinh()), &exact)
    };
    let acosh = |x: DoubleDouble| {
        let exact = big_dd(x).acosh(P, RM, &mut cc.borrow_mut());
        rel_u2(&big_dd(x.acosh()), &exact)
    };
    let atanh = |x: DoubleDouble| {
        let exact = big_dd(x).atanh(P, RM, &mut cc.borrow_mut());
        rel_u2(&big_dd(x.atanh()), &exact)
    };
    let atanh_gap_min = 2.0_f64.powi(-100); // lint: allow-literal(1 - |x| >= 2^-100, the domain of REAL-DD-ATANH-REL-ERR)
    check(
        "REAL-DD-ASINH-REL-ERR",
        ELEMENTARY_CASES,
        dd_log(-900, 1000), // lint: allow-literal(2^-900 <= |x| <= 2^1000, the domain of REAL-DD-ASINH-REL-ERR)
        asinh,
    );
    check(
        "REAL-DD-ASINH-REL-ERR",
        ELEMENTARY_CASES,
        dd_uniform(-4.0, 4.0),
        asinh,
    );
    check(
        "REAL-DD-ACOSH-REL-ERR",
        ELEMENTARY_CASES,
        dd_log(0, 1000).prop_map(DoubleDouble::abs), // lint: allow-literal(1 <= x <= 2^1000, the domain of REAL-DD-ACOSH-REL-ERR)
        acosh,
    );
    check(
        "REAL-DD-ACOSH-REL-ERR",
        ELEMENTARY_CASES,
        dd_log(-100, 0).prop_map(|d| DoubleDouble::ONE + d.abs()), // lint: allow-literal(offsets 2^-100 <= d < 1 above x = 1)
        acosh,
    );
    check(
        "REAL-DD-ATANH-REL-ERR",
        ELEMENTARY_CASES,
        dd_log(-900, 0), // lint: allow-literal(2^-900 <= |x| < 1, inside the domain of REAL-DD-ATANH-REL-ERR)
        atanh,
    );
    check(
        "REAL-DD-ATANH-REL-ERR",
        ELEMENTARY_CASES,
        (any::<bool>(), dd_log(-100, -1)) // lint: allow-literal(offsets 2^-100 <= d < 1/2, the edge of the domain of REAL-DD-ATANH-REL-ERR)
            .prop_map(|(neg, d)| {
                let x = DoubleDouble::ONE - d.abs();
                if neg { -x } else { x }
            })
            .prop_filter("1 - |x| >= 2^-100 exactly", move |x| {
                let gap = big(1.0).sub(&big_dd(x.abs()), P, RM);
                gap.cmp(&big(atanh_gap_min)).is_some_and(|c| c >= 0)
            }),
        atanh,
    );
}

/// Special values of the hyperbolic and inverse hyperbolic functions, checked exactly (NUM-005
/// acceptance: `atanh(±1) = ±∞`, `acosh 1 = 0`): signs of zeros kept by the odd functions,
/// infinities, domain errors return NaN, NaN in gives NaN out.
///
/// Verifies: NUM-005, NUM-004
#[test]
#[allow(
    clippy::float_cmp,
    reason = "special values have exact expected results"
)]
fn hyperbolic_special_values() {
    let one = DoubleDouble::ONE;
    let inf = DoubleDouble::from_f64(f64::INFINITY);
    let nan = DoubleDouble::from_f64(f64::NAN);
    let odd: [fn(DoubleDouble) -> DoubleDouble; 4] = [
        DoubleDouble::sinh,
        DoubleDouble::tanh,
        DoubleDouble::asinh,
        DoubleDouble::atanh,
    ];
    let odd64: [fn(f64) -> f64; 4] = [Real::sinh, Real::tanh, Real::asinh, Real::atanh];
    for z in [DoubleDouble::ZERO, -DoubleDouble::ZERO] {
        for f in odd {
            assert_eq!(f(z).hi().to_bits(), z.hi().to_bits());
        }
        assert_eq!(z.cosh(), one);
    }
    for z in [0.0_f64, -0.0] {
        for f in odd64 {
            assert_eq!(f(z).to_bits(), z.to_bits());
        }
        assert_eq!(Real::cosh(z), 1.0);
    }
    for s in [one, -one] {
        assert_eq!(s.atanh().hi(), s.hi() * f64::INFINITY);
        assert_eq!(Real::atanh(s.hi()), s.hi() * f64::INFINITY);
        let signed_inf = DoubleDouble::from_f64(s.hi() * f64::INFINITY);
        assert_eq!(signed_inf.sinh().hi(), s.hi() * f64::INFINITY);
        assert_eq!(signed_inf.asinh().hi(), s.hi() * f64::INFINITY);
        assert_eq!(signed_inf.tanh(), s);
        assert_eq!(signed_inf.cosh().hi(), f64::INFINITY);
    }
    let acosh_one = one.acosh();
    assert_eq!(acosh_one.hi().to_bits(), 0.0_f64.to_bits());
    assert_eq!(acosh_one.lo(), 0.0);
    assert_eq!(Real::acosh(1.0_f64).to_bits(), 0.0_f64.to_bits());
    assert_eq!(inf.acosh().hi(), f64::INFINITY);
    let below_one = DoubleDouble::from_parts(1.0, -f64::EPSILON * f64::EPSILON);
    assert!(below_one.acosh().is_nan() && DoubleDouble::ZERO.acosh().is_nan());
    let above_one = DoubleDouble::from_parts(1.0, f64::EPSILON * f64::EPSILON);
    assert!(above_one.atanh().is_nan() && (-above_one).atanh().is_nan());
    assert!(Real::acosh(0.5_f64).is_nan() && Real::atanh(2.0_f64).is_nan());
    for f in [
        DoubleDouble::sinh,
        DoubleDouble::cosh,
        DoubleDouble::tanh,
        DoubleDouble::asinh,
        DoubleDouble::acosh,
        DoubleDouble::atanh,
    ] {
        assert!(f(nan).is_nan());
    }
    // Overflow beyond the stated domains gives +-inf, not NaN.
    let huge = DoubleDouble::from_f64(f64::from(1_u16 << 10)); // 1024 > ln(max finite)
    assert_eq!(huge.sinh().hi(), f64::INFINITY);
    assert_eq!((-huge).sinh().hi(), f64::NEG_INFINITY);
    assert_eq!(huge.cosh().hi(), f64::INFINITY);
}

/// `2^x` in the oracle, at precision `p`.
fn big_exp2(x: &BigFloat, p: usize, cc: &mut Consts) -> BigFloat {
    big(2.0).pow(x, p, RM, cc)
}

/// The f64 cube root, `exp2`, `log2` and `log10`, from the pinned `libm` crate, are within their
/// pre-registered ulp bounds: `cbrt` on all finite arguments, `exp2` on [−1022, 1023.9] (uniform,
/// and log-uniform near 0), `log2` and `log10` on every normal positive number, around 1 and near 1.
///
/// Verifies: NUM-004
#[test]
fn f64_cbrt_exp2_log2_log10_within_preregistered_ulp_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let cbrt = |x: f64| ulp_err(Real::cbrt(x), &big(x).cbrt(P, RM));
    check(
        "REAL-F64-CBRT-ULP",
        ELEMENTARY_CASES,
        f64s(all_exponents()),
        cbrt,
    );
    check("REAL-F64-CBRT-ULP", ELEMENTARY_CASES, -8.0..=8.0, cbrt);
    check("REAL-F64-CBRT-ULP", ELEMENTARY_CASES, subnormals(), cbrt);
    let exp2 = |x: f64| {
        let exact = big_exp2(&big(x), prec_for(x), &mut cc.borrow_mut());
        ulp_err(Real::exp2(x), &exact)
    };
    let exp2_domain = -1022.0..=1023.9; // lint: allow-literal(domain of REAL-F64-EXP2-ULP, see vector)
    check("REAL-F64-EXP2-ULP", ELEMENTARY_CASES, exp2_domain, exp2);
    check(
        "REAL-F64-EXP2-ULP",
        ELEMENTARY_CASES,
        f64s(f64::MIN_EXP - 1..=8), // lint: allow-literal(|x| < 2^9 stays inside the domain)
        exp2,
    );
    let log2 = |x: f64| {
        let exact = big(x).log2(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::log2(x), &exact)
    };
    let log10 = |x: f64| {
        let exact = big(x).log10(prec_for(x), RM, &mut cc.borrow_mut());
        ulp_err(Real::log10(x), &exact)
    };
    let near_one = f64s(-60..=-4).prop_map(|d| 1.0 + d); // lint: allow-literal(offsets below 2^-3, as for ln)
    for (id, f) in [
        ("REAL-F64-LOG2-ULP", &log2 as &dyn Fn(f64) -> f64),
        ("REAL-F64-LOG10-ULP", &log10),
    ] {
        check(id, ELEMENTARY_CASES, pos(all_exponents()), f);
        check(id, ELEMENTARY_CASES, 0.5..=2.0, f);
        check(id, ELEMENTARY_CASES, near_one.clone(), f);
    }
}

/// The double-double cube root is within its relative bound on `2⁻⁹⁰⁰ ≤ |x| ≤ 2¹⁰⁰⁰`, and `exp2`
/// on `−900 ≤ x ≤ 1023` (uniform, and log-uniform near 0).
///
/// Verifies: NUM-005, NUM-002
#[test]
fn dd_cbrt_exp2_within_engineering_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let cbrt = |x: DoubleDouble| rel_u2(&big_dd(x.cbrt()), &big_dd(x).cbrt(P, RM));
    check(
        "REAL-DD-CBRT-REL-ERR",
        ELEMENTARY_CASES,
        dd_log(-900, 1000), // lint: allow-literal(2^-900 <= |x| <= 2^1000, the domain of REAL-DD-CBRT-REL-ERR)
        cbrt,
    );
    check(
        "REAL-DD-CBRT-REL-ERR",
        ELEMENTARY_CASES,
        dd_uniform(-8.0, 8.0),
        cbrt,
    );
    let exp2 = |x: DoubleDouble| {
        let exact = big_exp2(&big_dd(x), P, &mut cc.borrow_mut());
        rel_u2(&big_dd(x.exp2()), &exact)
    };
    check(
        "REAL-DD-EXP2-REL-ERR",
        ELEMENTARY_CASES,
        dd_uniform(-900.0, 1023.0), // lint: allow-literal(domain of REAL-DD-EXP2-REL-ERR, see vector)
        exp2,
    );
    check(
        "REAL-DD-EXP2-REL-ERR",
        ELEMENTARY_CASES,
        dd_log(-60, 9), // lint: allow-literal(|x| < 2^9 stays inside the domain)
        exp2,
    );
}

/// The double-double `log2` and `log10` are within their relative bounds on `x = m·2ᵏ`,
/// `k ∈ [−900, 1000]`, and on `x = 1 + d`, `|d| ∈ [2⁻⁶⁰, 0.1]` (log-uniform and uniform `d`).
///
/// Verifies: NUM-005, NUM-002
#[test]
fn dd_log2_log10_within_engineering_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    let log2 = |x: DoubleDouble| {
        let exact = big_dd(x).log2(P, RM, &mut cc.borrow_mut());
        rel_u2(&big_dd(x.log2()), &exact)
    };
    let log10 = |x: DoubleDouble| {
        let exact = big_dd(x).log10(P, RM, &mut cc.borrow_mut());
        rel_u2(&big_dd(x.log10()), &exact)
    };
    let d_max = 0.1; // lint: allow-literal(|d| <= 0.1, the domain of REAL-DD-LOG2-REL-ERR and REAL-DD-LOG10-REL-ERR)
    let d_min = 2.0_f64.powi(-60); // lint: allow-literal(|d| >= 2^-60, the same domain)
    let scaled = dd(-900..=1000).prop_map(DoubleDouble::abs); // lint: allow-literal(k in [-900, 1000], the same domain)
    let offsets_log = dd_log(-60, -4).prop_map(|d| DoubleDouble::ONE + d); // lint: allow-literal(2^-60 <= |d| < 2^-4 <= 0.1)
    let offsets_uniform = dd_uniform(-d_max, d_max)
        .prop_filter("|d| >= 2^-60", move |d| d.abs().hi() >= d_min)
        .prop_map(|d| DoubleDouble::ONE + d);
    for (id, f) in [
        (
            "REAL-DD-LOG2-REL-ERR",
            &log2 as &dyn Fn(DoubleDouble) -> f64,
        ),
        ("REAL-DD-LOG10-REL-ERR", &log10),
    ] {
        check(id, ELEMENTARY_CASES, scaled.clone(), f);
        check(id, ELEMENTARY_CASES, offsets_log.clone(), f);
        check(id, ELEMENTARY_CASES, offsets_uniform.clone(), f);
    }
}

/// Special values of `cbrt`, `exp2`, `log2` and `log10`, checked exactly (NUM-005 acceptance:
/// `cbrt(−x) = −cbrt x`): signed zeros and infinities, `exp2(0) = 1`, `log2` exact at powers of
/// two, `log2(1) = log10(1) = 0`, domain errors return NaN; and `log10(10)` within the
/// pre-registered bound of 1, which checks the double-word constant `1/ln 10`.
///
/// Verifies: NUM-005, NUM-004
#[test]
#[allow(
    clippy::float_cmp,
    reason = "special values have exact expected results"
)]
fn cbrt_exp2_log_special_values() {
    let one = DoubleDouble::ONE;
    let inf = DoubleDouble::from_f64(f64::INFINITY);
    let nan = DoubleDouble::from_f64(f64::NAN);
    for z in [DoubleDouble::ZERO, -DoubleDouble::ZERO] {
        assert_eq!(z.cbrt().hi().to_bits(), z.hi().to_bits());
        assert_eq!(z.exp2(), one);
        assert_eq!(z.log2().hi(), f64::NEG_INFINITY);
        assert_eq!(z.log10().hi(), f64::NEG_INFINITY);
    }
    for z in [0.0_f64, -0.0] {
        assert_eq!(Real::cbrt(z).to_bits(), z.to_bits());
        assert_eq!(Real::exp2(z), 1.0);
    }
    // Odd cube root, bit for bit, on a few double-words.
    let mut x = DoubleDouble::from_parts(core::f64::consts::PI, f64::EPSILON);
    for _ in 0..8 {
        assert_eq!((-x).cbrt(), -x.cbrt());
        assert_eq!(Real::cbrt(-x.hi()), -Real::cbrt(x.hi()));
        x = x * x + one;
    }
    assert_eq!(inf.cbrt(), inf);
    assert_eq!((-inf).cbrt(), -inf);
    assert_eq!(inf.exp2(), inf);
    assert_eq!((-inf).exp2(), DoubleDouble::ZERO);
    assert_eq!(DoubleDouble::from_f64(f64::from(1_u16 << 11)).exp2(), inf);
    assert_eq!(inf.log2(), inf);
    assert_eq!(inf.log10(), inf);
    for k in -8..=8 {
        let p = DoubleDouble::TWO.powi(k);
        assert_eq!(p.log2(), DoubleDouble::from_i32(k));
        assert_eq!(DoubleDouble::from_i32(k).exp2(), p);
        assert_eq!(Real::log2(p.hi()), f64::from(k));
    }
    assert_eq!(one.log2().hi().to_bits(), 0.0_f64.to_bits());
    assert_eq!(one.log10().hi().to_bits(), 0.0_f64.to_bits());
    assert_eq!(Real::log10(1.0_f64).to_bits(), 0.0_f64.to_bits());
    for f in [
        DoubleDouble::cbrt,
        DoubleDouble::exp2,
        DoubleDouble::log2,
        DoubleDouble::log10,
    ] {
        assert!(f(nan).is_nan());
    }
    assert!((-one).log2().is_nan() && (-one).log10().is_nan());
    assert!(Real::log2(-1.0_f64).is_nan() && Real::log10(-1.0_f64).is_nan());
    let ten = DoubleDouble::from_f64(10.0);
    let err = big_dd(ten.log10()).sub(&big(1.0), P, RM).abs();
    let bound = common::Bound::load("REAL-DD-LOG10-REL-ERR");
    let e = to_f64(&err) / U2;
    assert!(e <= bound.allowed(), "log10(10) - 1 = {e} u^2");
}

/// Subnormal arguments where a pre-registered f64 domain includes them and the result is in the
/// normal range: `cos`, `exp`, `cosh` (result 1), `acos` (result π/2), `atan2` with a subnormal
/// argument and a normal result, and `hypot` with one subnormal and one normal argument. (Odd
/// functions of a subnormal, `exp_m1` and `ln_1p` have subnormal results, outside "results in the
/// normal range"; `ln`, `log2`, `log10`, `exp2` and `powf` domains exclude subnormals. `cbrt` is in
/// its own test.)
///
/// Verifies: NUM-004
#[test]
fn f64_subnormal_arguments_within_preregistered_ulp_bounds() {
    let cc = RefCell::new(Consts::new().unwrap());
    check("REAL-F64-COS-ULP", ELEMENTARY_CASES, subnormals(), |x| {
        ulp_err(Real::cos(x), &big(x).cos(P, RM, &mut cc.borrow_mut()))
    });
    check("REAL-F64-EXP-ULP", ELEMENTARY_CASES, subnormals(), |x| {
        ulp_err(Real::exp(x), &big(x).exp(P, RM, &mut cc.borrow_mut()))
    });
    check("REAL-F64-COSH-ULP", ELEMENTARY_CASES, subnormals(), |x| {
        ulp_err(Real::cosh(x), &big(x).cosh(P, RM, &mut cc.borrow_mut()))
    });
    check("REAL-F64-ACOS-ULP", ELEMENTARY_CASES, subnormals(), |x| {
        ulp_err(Real::acos(x), &big(x).acos(P, RM, &mut cc.borrow_mut()))
    });
    let atan2 = |(y, x): (f64, f64)| {
        let mut cc = cc.borrow_mut();
        let base = big(y).div(&big(x), P, RM).atan(P, RM, &mut cc);
        let pi = cc.pi(P, RM);
        let exact = if x > 0.0 {
            base
        } else if y.is_sign_positive() {
            base.add(&pi, P, RM)
        } else {
            base.sub(&pi, P, RM)
        };
        ulp_err(Real::atan2(y, x), &exact)
    };
    let normal = |(y, x): &(f64, f64)| (y / x).abs() >= 2.0 * f64::MIN_POSITIVE;
    check(
        "REAL-F64-ATAN2-ULP",
        ELEMENTARY_CASES,
        (f64s(all_exponents()), subnormals()),
        atan2,
    );
    check(
        "REAL-F64-ATAN2-ULP",
        ELEMENTARY_CASES,
        (subnormals(), subnormals()).prop_filter("normal result", normal),
        atan2,
    );
    check(
        "REAL-F64-ATAN2-ULP",
        ELEMENTARY_CASES,
        (subnormals(), f64s(f64::MIN_EXP - 1..=0)).prop_filter("normal result", normal),
        atan2,
    );
    check(
        "REAL-F64-HYPOT-ULP",
        ELEMENTARY_CASES,
        (subnormals(), f64s(f64::MIN_EXP - 1..=f64::MAX_EXP - 3)),
        |(x, y)| {
            let (bx, by) = (big(x), big(y));
            let exact = bx
                .mul(&bx, P, RM)
                .add(&by.mul(&by, P, RM), P, RM)
                .sqrt(P, RM);
            ulp_err(Real::hypot(x, y), &exact)
        },
    );
}

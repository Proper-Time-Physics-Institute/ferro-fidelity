// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-037: every measure reproduces the pre-registered known answers of
//! `tests/vectors/oracle.toml` exactly (computed by hand and in exact rational arithmetic, never by
//! astro-float), and every edge case of ADR-0014's table holds.
//!
//! The exact inputs are built from their words (`Dy::to_big`), not by astro-float arithmetic.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::float_cmp,
    reason = "test code: a failed check is a test failure; known answers are compared exactly"
)]

mod common;

use astro_float::BigFloat;
use common::vectors::Bound;
use common::{Dy, pow2};
use ferro_fidelity_fixed::{Fixed, FixedPoint, Rounding};
use ferro_fidelity_oracle::{
    Rational, exact_f64, lsb_error, lsb_error_f64, rel_u2, signed_lsb_error, signed_rel_u2,
    signed_ulps_binade, ulps_binade, ulps_spacing,
};
use ferro_fidelity_real::{DoubleDouble, Real};

type Q15 = Fixed<1, 15>;

/// Assert that `measured` is the registered value exactly (every row has `abs = 0`).
fn check(id: &str, measured: f64) {
    let b = Bound::load(id);
    assert_eq!(b.abs, 0.0, "{id}: known answers are exact");
    println!("{id}: {measured} (registered {})", b.value);
    b.check(measured);
    assert_eq!(
        measured.to_bits(),
        b.value.to_bits(),
        "{id}: not bit-identical"
    );
}

fn big(m: i128, e: i64) -> BigFloat {
    Dy::int(m, e).to_big()
}

/// Verifies: NUM-037
#[test]
fn ulps_binade_of_next_up_one() {
    let computed = 1.0 + f64::EPSILON;
    check(
        "ORACLE-ULPS-BINADE-NEXTUP-ONE",
        ulps_binade(computed, &big(1, 0)),
    );
}

/// Verifies: NUM-037
#[test]
fn ulps_binade_uses_the_exact_values_binade_below_two() {
    let computed = 2.0 - f64::EPSILON;
    check(
        "ORACLE-ULPS-BINADE-BELOW-TWO",
        ulps_binade(computed, &big(2, 0)),
    );
}

/// Verifies: NUM-037
#[test]
fn ulps_just_below_one_in_both_measures() {
    // exact = 1 − 2^-54 = (2^54 − 1) · 2^-54.
    let exact = big((1 << 54) - 1, -54); // lint: allow-literal(the exponent 54 of 1 - 2^-54)
    check(
        "ORACLE-ULPS-BINADE-JUST-BELOW-ONE",
        ulps_binade(1.0, &exact),
    );
    check(
        "ORACLE-ULPS-BINADE-JUST-BELOW-ONE",
        ulps_spacing(1.0, &exact),
    );
}

/// Verifies: NUM-037
#[test]
fn subnormal_exact_value_in_both_measures() {
    let computed = pow2(-1074); // lint: allow-literal(the smallest subnormal exponent)
    let exact = big(3, -1075); // lint: allow-literal(3 · 2^-1075, the registered exact value)
    check(
        "ORACLE-ULPS-BINADE-SUBNORMAL",
        ulps_binade(computed, &exact),
    );
    check(
        "ORACLE-ULPS-SPACING-SUBNORMAL",
        ulps_spacing(computed, &exact),
    );
}

/// Verifies: NUM-037
#[test]
fn exact_value_beyond_the_binary64_range() {
    let exact = big(1, 1024); // lint: allow-literal(2^1024, the registered exact value)
    check(
        "ORACLE-ULPS-BINADE-BEYOND-RANGE",
        ulps_binade(f64::MAX, &exact),
    );
    check(
        "ORACLE-ULPS-SPACING-BEYOND-RANGE",
        ulps_spacing(f64::MAX, &exact),
    );
}

/// Verifies: NUM-037
#[test]
fn signed_ulps_binade_is_negative_below() {
    let computed = 1.0 - f64::EPSILON / 2.0;
    check(
        "ORACLE-SIGNED-ULPS-BINADE-NEXTDOWN-ONE",
        signed_ulps_binade(computed, &big(1, 0)),
    );
}

/// Verifies: NUM-037
#[test]
fn rel_u2_of_a_constructed_double_word() {
    let computed = DoubleDouble::from_parts(1.0, pow2(-100)); // lint: allow-literal(the registered low word 2^-100)
    assert_eq!(computed.to_parts(), (1.0, pow2(-100))); // lint: allow-literal(the registered low word 2^-100)
    check("ORACLE-REL-U2-DOUBLE-WORD", rel_u2(computed, &big(1, 0)));
}

/// Verifies: NUM-037, NUM-027
#[test]
fn lsb_error_of_a_third_rounds_up() {
    let third = Rational::new(1, 3).unwrap();
    let computed = Q15::from_raw(10_923).unwrap(); // lint: allow-literal(the registered raw result 10923)
    assert_eq!(lsb_error(computed, &third), Rational::new(1, 3).unwrap());
    check(
        "ORACLE-LSB-ERROR-Q15-THIRD",
        lsb_error_f64(computed, &third),
    );
    // The upward rounding: the nearest binary64 to 1/3 is below it, the reported one above it.
    assert!(lsb_error(computed, &third).to_f64_down() < lsb_error_f64(computed, &third));
}

/// Verifies: NUM-037, NUM-027
#[test]
fn lsb_error_at_the_half_lsb_ties_in_every_mode() {
    let half = Bound::load("ORACLE-LSB-ERROR-Q15-TIES").value;
    let expected = Rational::from_f64(half).unwrap();
    for (sign, t) in [(1, pow2(-16)), (-1, -pow2(-16))] {
        // lint: allow-literal(the registered ties ±2^-16)
        let exact = Rational::dyadic(sign, -16).unwrap(); // lint: allow-literal(the registered ties ±2^-16)
        for mode in Rounding::ALL {
            let computed = Q15::checked_from_f64(t, mode).unwrap();
            // The registered results: Floor 0 and -1, TowardZero 0 and 0, HalfEven 0 and 0,
            // HalfAwayFromZero 1 and -1.
            let registered = match (mode, sign) {
                (Rounding::Floor, 1) | (Rounding::TowardZero | Rounding::HalfEven, _) => 0,
                (Rounding::Floor, _) => -1,
                (_, s) => s,
            };
            assert_eq!(computed.to_raw(), registered, "{mode:?} {sign}");
            assert_eq!(lsb_error(computed, &exact), expected, "{mode:?} {sign}");
            check("ORACLE-LSB-ERROR-Q15-TIES", lsb_error_f64(computed, &exact));
        }
    }
}

/// Verifies: NUM-037, NUM-027
#[test]
fn signed_lsb_error_carries_the_sign() {
    let id = "ORACLE-SIGNED-LSB-ERROR-Q15-HALF";
    let v = Bound::load(id).value;
    let plus = Rational::dyadic(1, -16).unwrap(); // lint: allow-literal(the registered exact value 2^-16)
    let minus = Rational::dyadic(-1, -16).unwrap(); // lint: allow-literal(the registered exact value -2^-16)
    let below = signed_lsb_error(Q15::ZERO, &plus);
    assert_eq!(below, Rational::from_f64(v).unwrap());
    check(id, below.to_f64_up());
    let one = Q15::from_raw(1).unwrap();
    assert_eq!(
        signed_lsb_error(one, &plus),
        Rational::from_f64(-v).unwrap()
    );
    assert_eq!(
        signed_lsb_error(Q15::ZERO, &minus),
        Rational::from_f64(-v).unwrap()
    );
}

/// The outcome classes of ADR-0014's edge-case table.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Expect {
    Nan,
    Zero,
    PosInf,
    NegInf,
}

fn matches(got: f64, want: Expect) -> bool {
    match want {
        Expect::Nan => got.is_nan(),
        Expect::Zero => got == 0.0,
        Expect::PosInf => got == f64::INFINITY,
        Expect::NegInf => got == f64::NEG_INFINITY,
    }
}

/// Every row of ADR-0014's edge-case table, over the five f64 and double-double measures,
/// counted against ORACLE-EDGE-CASE-MISMATCHES (0). No call panics.
///
/// Verifies: NUM-037, API-008
#[test]
fn edge_cases_follow_the_table() {
    use Expect::{Nan, NegInf, PosInf, Zero};
    let one = exact_f64(1.0);
    let zero = exact_f64(0.0);
    let neg_zero = exact_f64(-0.0);
    let beyond = big(1, 1024); // lint: allow-literal(an exact value beyond the binary64 range)
    let nan = exact_f64(f64::NAN);
    let tiny = pow2(-1074); // lint: allow-literal(the smallest subnormal exponent)
    let inf = f64::INFINITY;
    // (computed, exact, unsigned expectation, signed expectation)
    let f64_rows: Vec<(f64, &BigFloat, Expect, Expect)> = vec![
        (f64::NAN, &one, Nan, Nan),
        (1.0, &nan, Nan, Nan),
        (f64::NAN, &nan, Nan, Nan),
        (1.0, &one, Zero, Zero),
        (0.0, &zero, Zero, Zero),
        (0.0, &neg_zero, Zero, Zero),
        (-0.0, &zero, Zero, Zero),
        (tiny, &zero, PosInf, PosInf),
        (-1.0, &zero, PosInf, NegInf),
        (inf, &one, PosInf, PosInf),
        (-inf, &one, PosInf, NegInf),
        (inf, &beyond, PosInf, PosInf),
        (-inf, &beyond, PosInf, NegInf),
    ];
    let mut mismatches = 0;
    let mut cases = 0;
    for &(c, t, unsigned, signed) in &f64_rows {
        for (name, got, want) in [
            ("ulps_binade", ulps_binade(c, t), unsigned),
            ("ulps_spacing", ulps_spacing(c, t), unsigned),
            ("signed_ulps_binade", signed_ulps_binade(c, t), signed),
        ] {
            cases += 1;
            if !matches(got, want) {
                mismatches += 1;
                println!("mismatch: {name}({c:e}, {t:?}) = {got}, want {want:?}");
            }
        }
    }
    let dd = DoubleDouble::from_parts;
    let dd_rows: Vec<(DoubleDouble, &BigFloat, Expect, Expect)> = vec![
        (dd(f64::NAN, 0.0), &one, Nan, Nan),
        (dd(1.0, 0.0), &nan, Nan, Nan),
        (dd(1.0, 0.0), &one, Zero, Zero),
        (dd(0.0, 0.0), &zero, Zero, Zero),
        (dd(0.0, 0.0), &neg_zero, Zero, Zero),
        (dd(tiny, 0.0), &zero, PosInf, PosInf),
        (dd(-1.0, 0.0), &zero, PosInf, NegInf),
        (dd(inf, 0.0), &one, PosInf, PosInf),
        (dd(-inf, 0.0), &one, PosInf, NegInf),
        (dd(inf, 0.0), &beyond, PosInf, PosInf),
    ];
    for &(c, t, unsigned, signed) in &dd_rows {
        for (name, got, want) in [
            ("rel_u2", rel_u2(c, t), unsigned),
            ("signed_rel_u2", signed_rel_u2(c, t), signed),
        ] {
            cases += 1;
            if !matches(got, want) {
                mismatches += 1;
                println!("mismatch: {name}({c:?}, {t:?}) = {got}, want {want:?}");
            }
        }
    }
    println!("ORACLE-EDGE-CASE-MISMATCHES: {mismatches} over {cases} results");
    Bound::load("ORACLE-EDGE-CASE-MISMATCHES").check_count(mismatches);
}

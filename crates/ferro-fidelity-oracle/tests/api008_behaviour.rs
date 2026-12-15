// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! API-008: the oracle's measures never panic on non-finite, zero or subnormal input; each sweep's
//! report equals the measures recomputed one by one; exhaustive sweeps visit every input and
//! refuse formats over their limit; the library has no `unsafe` and no unwrap, expect or panic!;
//! the compile_fail doctests that keep fixed point out of `Real` are present; and the copied exact
//! reference still matches ferro-fidelity-fixed's (ADR-0014, D1).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::float_cmp,
    reason = "test code: a failed check is a test failure; reports are compared exactly"
)]

mod common;

use astro_float::BigFloat;
use common::pow2;
use common::vectors::{Bound, root};
use ferro_fidelity_fixed::{Fixed, FixedPoint, Rounding, UFixed};
use ferro_fidelity_oracle::{
    BINARY_EXHAUSTIVE_MAX_WIDTH, F64Measure, FixedInputs, PRECISION, Rational, Report, SweepError,
    UNARY_EXHAUSTIVE_MAX_WIDTH, draws_f64, exact_f64, lsb_error, lsb_error_f64, rel_u2,
    signed_lsb_error, signed_rel_u2, signed_ulps_binade, sweep_dd, sweep_f64, sweep_fixed_binary,
    sweep_fixed_unary, to_f64_nearest, ulps_binade, ulps_spacing,
};
use ferro_fidelity_real::{DoubleDouble, Real};

/// Binary64 inputs of every kind: NaN, ±∞, ±0, subnormals, normals and the extremes.
fn awkward() -> Vec<f64> {
    vec![
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        pow2(-1074),  // lint: allow-literal(the smallest subnormal)
        -pow2(-1074), // lint: allow-literal(the smallest subnormal)
        f64::MIN_POSITIVE,
        1.0,
        -1.0,
        f64::MAX,
        -f64::MAX,
    ]
}

/// Every measure on every pair of awkward inputs returns without a panic, and the magnitudes are
/// never negative.
///
/// Verifies: API-008
#[test]
fn measures_never_panic_on_awkward_inputs() {
    let mut exacts: Vec<BigFloat> = awkward().into_iter().map(exact_f64).collect();
    exacts.push(common::Dy::int(3, 1030).to_big()); // lint: allow-literal(an exact value beyond the binary64 range)
    let mut calls = 0_u32;
    for &c in &awkward() {
        for t in &exacts {
            for v in [ulps_binade(c, t), ulps_spacing(c, t)] {
                assert!(v.is_nan() || v >= 0.0);
            }
            let _ = signed_ulps_binade(c, t);
            for &lo in &awkward() {
                let dd = DoubleDouble::from_parts(c, lo);
                let v = rel_u2(dd, t);
                assert!(v.is_nan() || v >= 0.0);
                let _ = signed_rel_u2(dd, t);
                calls += 2;
            }
            let _ = to_f64_nearest(t);
            calls += 4;
        }
    }
    assert!(calls > 0);
    // The rational constructors refuse rather than lose exactness; the LSB measures on extremes.
    assert_eq!(Rational::new(1, 0), None);
    assert_eq!(Rational::dyadic(1, 190), None); // lint: allow-literal(just past the numerator range)
    assert_eq!(Rational::dyadic(1, -129), None); // lint: allow-literal(just past the denominator range)
    assert_eq!(Rational::from_f64(f64::NAN), None);
    assert_eq!(Rational::from_f64(f64::INFINITY), None);
    assert_eq!(Rational::from_f64(f64::MAX), None);
    let extremes = [
        Rational::zero(),
        Rational::new(i128::MIN, i128::MAX).unwrap(),
        Rational::new(i128::MAX, 1).unwrap(),
        Rational::dyadic(i128::MAX, 62).unwrap(), // lint: allow-literal(the top of the numerator range)
        Rational::dyadic(1, -128).unwrap(), // lint: allow-literal(the bottom of the denominator range)
    ];
    for t in &extremes {
        for x in [
            Fixed::<64, 0>::MIN,
            Fixed::<64, 0>::MAX,
            Fixed::<64, 0>::ZERO,
        ] {
            let e = lsb_error(x, t);
            assert!(!e.is_negative());
            assert!(lsb_error_f64(x, t) >= 0.0);
            assert_eq!(signed_lsb_error(x, t).abs(), e);
        }
        for x in [UFixed::<0, 64>::MAX, UFixed::<0, 64>::ZERO] {
            assert!(lsb_error_f64(x, t).is_finite());
        }
    }
}

/// An infinite exact value has no binade, so every f64 and double-double measure gives NaN for it,
/// whatever the computed value is; and in the u² measures an infinite `hi` gives an infinite
/// result before a NaN `lo` is considered, since `(±∞, NaN)` is the double word of an overflow.
///
/// Verifies: API-008, NUM-037
#[test]
fn infinite_exact_gives_nan_and_infinite_hi_beats_nan_lo() {
    let computed = [
        0.0,
        1.0,
        -2.5, // lint: allow-literal(a sample finite computed value)
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for exact in [exact_f64(f64::INFINITY), exact_f64(f64::NEG_INFINITY)] {
        for &c in &computed {
            assert!(ulps_binade(c, &exact).is_nan(), "ulps_binade({c}, {exact})");
            assert!(
                signed_ulps_binade(c, &exact).is_nan(),
                "signed_ulps_binade({c}, {exact})"
            );
            assert!(
                ulps_spacing(c, &exact).is_nan(),
                "ulps_spacing({c}, {exact})"
            );
            let dd = DoubleDouble::from_parts(c, 0.0);
            assert!(rel_u2(dd, &exact).is_nan(), "rel_u2({c}, {exact})");
            assert!(
                signed_rel_u2(dd, &exact).is_nan(),
                "signed_rel_u2({c}, {exact})"
            );
        }
    }
    let one = exact_f64(1.0);
    // The overflow of an error-free sum: two_sum(MAX, MAX) gives (+inf, NaN).
    for (big, sign) in [(f64::MAX, 1.0), (-f64::MAX, -1.0)] {
        let dd = DoubleDouble::from_parts(big, big);
        let (hi, lo) = dd.to_parts();
        assert!(
            hi.is_infinite() && lo.is_nan(),
            "overflowed double word: ({hi}, {lo})"
        );
        assert_eq!(rel_u2(dd, &one), f64::INFINITY, "rel_u2({hi}, {lo})");
        assert_eq!(
            signed_rel_u2(dd, &one),
            sign * f64::INFINITY,
            "signed_rel_u2({hi}, {lo})"
        );
    }
    // A NaN `lo` under a finite `hi` stays NaN, and a NaN `hi` gives NaN whatever `lo` is.
    assert!(rel_u2(DoubleDouble::from_parts(1.0, f64::NAN), &one).is_nan());
    assert!(rel_u2(DoubleDouble::from_parts(f64::NAN, f64::INFINITY), &one).is_nan());
}

/// The f64 and double-double sweep reports equal the measures recomputed one by one.
///
/// Verifies: API-008, NUM-039
#[test]
fn float_sweeps_report_the_measures_one_by_one() {
    let inputs = draws_f64(7, 300, -4.0, 4.0); // lint: allow-literal(seed and count of a check sweep)
    let f = |x: f64| x * x / 3.0;
    let exact = |x: f64| {
        let rm = astro_float::RoundingMode::ToEven;
        let b = exact_f64(x);
        b.mul(&b, PRECISION, rm).div(&exact_f64(3.0), PRECISION, rm)
    };
    for measure in [F64Measure::UlpsBinade, F64Measure::UlpsSpacing] {
        let report = sweep_f64(&inputs, measure, f, exact);
        let mut expected = Report::new();
        for &x in &inputs {
            let m = match measure {
                F64Measure::UlpsBinade => ulps_binade(f(x), &exact(x)),
                F64Measure::UlpsSpacing => ulps_spacing(f(x), &exact(x)),
            };
            expected.see(x, m);
        }
        assert_eq!(report, expected);
        assert_eq!(report.count, 300); // lint: allow-literal(the count of the check sweep)
        assert!(report.max > 0.0 && report.max <= 1.5); // lint: allow-literal(two roundings, at most 1.5 ulps)
    }
    let dd_inputs: Vec<DoubleDouble> = inputs.iter().map(|&x| DoubleDouble::from_f64(x)).collect();
    let g = |x: DoubleDouble| x * x;
    let dd_exact = |x: DoubleDouble| {
        let (h, _) = x.to_parts();
        let b = exact_f64(h);
        b.mul(&b, PRECISION, astro_float::RoundingMode::ToEven)
    };
    let report = sweep_dd(&dd_inputs, g, dd_exact);
    let mut expected = Report::new();
    for &x in &dd_inputs {
        expected.see(x, rel_u2(g(x), &dd_exact(x)));
    }
    assert_eq!(report, expected);
    assert_eq!(
        report.max, 0.0,
        "the product of two binary64 numbers is exact in double-double"
    );
}

/// The fixed-point sweeps report the LSB errors recomputed one by one, per rounding mode, visit
/// every input when exhaustive, and refuse an exhaustive sweep beyond their width limit.
///
/// Verifies: API-008, NUM-037
#[test]
fn fixed_sweeps_are_exhaustive_and_report_the_measures() {
    type Q15 = Fixed<1, 15>;
    type Q7 = Fixed<1, 7>;
    // Unary: x / 0.75 in Q15 (saturating), against the exact quotient 4x / 3.
    let three_quarters = Q15::from_raw(3 << 13).unwrap(); // 0.75
    let third = |x: Q15, m: Rounding| x.saturating_div(three_quarters, m);
    let exact = |x: Q15| Rational::new(x.to_raw() * 4, 3 << 15); // x / 0.75 = 4 raw / (3 · 2^15)
    let reports = sweep_fixed_unary(FixedInputs::Exhaustive, third, exact).unwrap();
    let all = 1_u64 << Q15::WIDTH;
    for (report, mode) in reports.iter().zip(Rounding::ALL) {
        assert_eq!(report.count, all, "{mode:?}");
        let mut expected = Report::new();
        for raw in Q15::MIN.to_raw()..=Q15::MAX.to_raw() {
            let x = Q15::from_raw(raw).unwrap();
            expected.see(x, lsb_error_f64(third(x, mode), &exact(x).unwrap()));
        }
        assert_eq!(*report, expected, "{mode:?}");
    }
    // Binary: the Q7 product, against the exact product.
    let mul = |x: Q7, y: Q7, m: Rounding| x.saturating_mul(y, m);
    let prod = |x: Q7, y: Q7| Rational::dyadic(x.to_raw() * y.to_raw(), -14); // lint: allow-literal(2 · 7 fractional bits)
    let reports = sweep_fixed_binary(FixedInputs::Exhaustive, mul, prod).unwrap();
    for (report, mode) in reports.iter().zip(Rounding::ALL) {
        assert_eq!(report.count, 1 << (2 * Q7::WIDTH), "{mode:?}");
        assert_eq!(report.nan_count, 0);
    }
    // HalfEven is within half an LSB except where the product saturates: -1 · -1 = 1 becomes
    // MAX = 1 - 2^-7, one LSB off.
    assert_eq!(reports[2].max, 1.0);
    assert_eq!(reports[2].worst, Some((Q7::MIN, Q7::MIN)));
    // Grids and draws.
    let grid = vec![Q15::MIN, Q15::ZERO, Q15::MAX];
    let r = sweep_fixed_unary(FixedInputs::Grid(grid), third, exact).unwrap();
    assert!(r.iter().all(|x| x.count == 3));
    let r = sweep_fixed_binary(
        FixedInputs::Draws { seed: 5, count: 40 }, // lint: allow-literal(seed and count of a check sweep)
        |x: Fixed<32, 32>, y, m| x.saturating_mul(y, m),
        |_, _| None,
    )
    .unwrap();
    assert!(r.iter().all(|x| x.count == 40 && x.nan_count == 40)); // lint: allow-literal(the count of the check sweep)
    // Limits.
    assert_eq!(
        sweep_fixed_unary(FixedInputs::Exhaustive, |x: UFixed<0, 17>, _| x, |_| None),
        Err(SweepError::TooWide {
            width: 17, // lint: allow-literal(one bit over the unary limit)
            limit: UNARY_EXHAUSTIVE_MAX_WIDTH
        })
    );
    assert_eq!(
        sweep_fixed_binary(
            FixedInputs::Exhaustive,
            |x: UFixed<0, 9>, _, _| x,
            |_, _| None
        ),
        Err(SweepError::TooWide {
            width: 9,
            limit: BINARY_EXHAUSTIVE_MAX_WIDTH
        })
    );
}

/// The library sources, without comments.
fn library_code() -> Vec<(String, String)> {
    let dir = root().join("crates/ferro-fidelity-oracle/src");
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "rs") {
            let text = std::fs::read_to_string(&path).unwrap();
            let code: String = text
                .lines()
                .map(|l| l.split("//").next().unwrap_or(""))
                .collect::<Vec<_>>()
                .join("\n");
            out.push((
                path.file_name().unwrap().to_string_lossy().into_owned(),
                code,
            ));
        }
    }
    out.sort();
    out
}

/// No `unsafe`, `.unwrap()`, `.expect(` or `panic!` in library code (AGENTS.md rule 5).
///
/// Verifies: API-008, DEP-014
#[test]
fn library_has_no_unsafe_and_no_unwrap_expect_or_panic() {
    let files = library_code();
    assert!(files.iter().any(|(n, _)| n == "lib.rs"));
    for (name, code) in &files {
        for banned in ["unsafe", ".unwrap()", ".expect(", "panic!("] {
            assert!(!code.contains(banned), "{name} contains {banned}");
        }
    }
}

/// The compile_fail doctests that show fixed point is not `Real` (ADR-0007 Confirmation): their
/// count is ORACLE-FIXED-NOT-REAL-COMPILE-FAIL, each demands E0277 and a `Real` bound, and between
/// them they name `Fixed<1, 15>` and `UFixed<0, 16>`.
///
/// Verifies: API-008, API-006
#[test]
fn fixed_point_is_not_real_doctests_are_present() {
    let lib =
        std::fs::read_to_string(root().join("crates/ferro-fidelity-oracle/src/lib.rs")).unwrap();
    let blocks: Vec<&str> = lib.split("//! ```compile_fail").skip(1).collect();
    let mut names = Vec::new();
    for b in &blocks {
        let body = b.split("//! ```\n").next().unwrap();
        assert!(body.starts_with(",E0277"), "every block expects E0277");
        assert!(body.contains("ferro_fidelity_real::Real"));
        for ty in ["Fixed<1, 15>", "UFixed<0, 16>"] {
            if body.contains(&format!("::{ty}>")) {
                names.push(ty);
            }
        }
    }
    names.sort_unstable();
    assert_eq!(names, ["Fixed<1, 15>", "UFixed<0, 16>"]);
    Bound::load("ORACLE-FIXED-NOT-REAL-COMPILE-FAIL")
        .check_count(u64::try_from(blocks.len()).unwrap());
}

/// The oracle's `src/exact.rs` is ferro-fidelity-fixed's `tests/common/reference.rs`, byte for
/// byte, below the module documentation (ADR-0014, D1: copied, not moved).
///
/// Verifies: NUM-038
#[test]
fn copied_reference_matches_the_fixed_crate() {
    let code = |p: &str| {
        let text = std::fs::read_to_string(root().join(p)).unwrap();
        let start = text
            .find("\n#![allow(")
            .expect("the code starts at the allow block");
        text[start..].to_owned()
    };
    assert_eq!(
        code("crates/ferro-fidelity-oracle/src/exact.rs"),
        code("crates/ferro-fidelity-fixed/tests/common/reference.rs")
    );
}

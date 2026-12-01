// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-003 / DEP-007: one generic algorithm, monomorphised for every backend (no runtime switch).
//!
//! The algorithm is Newton's method for the transcendental equation `x − c·sin x = m` in the
//! unknown `x`. Each backend must converge to its own precision: the residual is checked in units
//! of the backend's epsilon, and the f64 result must agree with the double-double one to f64
//! precision.

#![cfg_attr(all(feature = "f128", ff_nightly), feature(f128))]

use ferro_fidelity_real::{DoubleDouble, Real};

/// Newton iteration for `x − c·sin x = m`, written once for every backend. Returns the root and
/// the absolute residual `|x − c·sin x − m|` at it.
fn newton_root<R: Real>(m: R, c: R) -> (R, R) {
    let mut x = m + c * m.sin();
    for _ in 0..60 {
        let (s, co) = x.sin_cos();
        let step = (x - c * s - m) / (R::ONE - c * co);
        x -= step;
        if step.abs() <= R::EPSILON * x.abs() {
            break;
        }
    }
    (x, (x - c * x.sin() - m).abs())
}

/// Solves `x − c·sin x = m` for `x` by Newton's method with `m = 1` and `c = 0.9` (a hard case
/// for Newton: the derivative `1 − c·cos x` is small near the start) in f64 and in double-double,
/// and checks that each converges to its own precision and that the two roots agree.
///
/// Verifies: NUM-003, DEP-007, TST-005
#[test]
fn generic_newton_iteration_converges_in_each_backend() {
    // Dimensionless test equation (m = 1, c = 0.9): a hard case for Newton.
    let (m, c) = (1.0, 0.9); // lint: allow-literal(dimensionless test equation)
    let (x64, r64) = newton_root::<f64>(m, c);
    let (xdd, rdd) =
        newton_root::<DoubleDouble>(DoubleDouble::from_f64(m), DoubleDouble::from_f64(c));
    println!(
        "f64: x = {x64:.17}, residual {r64:e}; double-double: x = {:?}, residual {:e}",
        xdd.to_parts(),
        rdd.to_f64()
    );
    assert!(r64 <= 4.0 * f64::EPSILON);
    assert!(rdd <= DoubleDouble::EPSILON.scale(4.0));
    assert!((xdd.to_f64() - x64).abs() <= 4.0 * f64::EPSILON * x64);
    assert!(
        xdd.lo() != 0.0,
        "the double-double solution carries a trailing word"
    );
    assert_eq!(<f64 as Real>::NAME, "f64");
    assert_eq!(DoubleDouble::NAME, "double-double");
}

/// The nightly-only binary128 backend agrees with double-double to double-double precision.
///
/// Compiled out on stable; the `f128` job in `.github/workflows/ci.yml` runs it on a pinned
/// nightly and fails if it is compiled out there (FerroAstro issue 37).
///
/// Verifies: DEP-007, NUM-003
#[cfg(all(feature = "f128", ff_nightly))]
#[test]
fn f128_backend_agrees_with_double_double() {
    let two = 2.0; // lint: allow-literal(test argument)
    let checks: [(
        &str,
        fn(f128) -> f128,
        fn(DoubleDouble) -> DoubleDouble,
        f64,
    ); 4] = [
        ("sqrt", Real::sqrt, Real::sqrt, two),
        ("exp", Real::exp, Real::exp, 1.0),
        ("sin", Real::sin, Real::sin, 1.0),
        ("ln", Real::ln, Real::ln, two),
    ];
    for (name, fq, fd, x) in checks {
        let q = fq(<f128 as Real>::from_f64(x));
        let d = fd(DoubleDouble::from_f64(x));
        let (h, l) = d.to_parts();
        let diff = (q - <f128 as Real>::from_parts(h, l)).abs() / q.abs();
        println!(
            "{name}({x}): f128 vs double-double relative difference {:e}",
            Real::to_f64(diff)
        );
        assert!(Real::to_f64(diff) < 1.0e-30, "{name}"); // lint: allow-literal(double-double precision ~ 1e-32)
    }
    assert!(ferro_fidelity_real::F128_AVAILABLE);
}

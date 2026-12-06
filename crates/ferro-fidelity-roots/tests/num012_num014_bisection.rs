// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-012, NUM-014: the bisection runs of `tests/vectors/root-finding.toml` in f64 and
//! double-double, at the pre-registered bounds.
//!
//! Each `-ERR` row bounds the largest error over the bisection, Brent and TOMS 748 runs (and the
//! safeguarded-Newton run where named) of one problem; this release has only bisection (ROADMAP
//! 5.2), so the bisection run must meet the row's bound on its own; the other solvers' runs join
//! the same maximum in later sub-steps. References: the closed forms of the `ROOTS-APS-*-ROOT` rows
//! and the golden table `tests/vectors/golden/aps_roots.csv` (problems 1, 2, 6, 8, 9, 10, 14;
//! TST-006). Errors are measured exactly with astro-float, in units of δ(x*) = abs_tol +
//! rel_tol·|x*| (the run's requested tolerance) or absolutely where the row says so.
//!
//! Every run also counts towards ROOTS-BOUND-BISECT-EVALS (evaluations ≤ N + 4 with the exact N of
//! ADR-0009) and ROOTS-TERMINATION-MISMATCHES (the termination reason as registered), and a run
//! that ends by bracket width must report end values of opposite signs that are f at the reported
//! ends (NUM-012).
//!
//! Brackets and tolerances are those stated in each row's quantity; the f64 APS rows use the
//! paper's criterion (25), abs_tol = 1e-15 and rel_tol = 2 × 1.9073486328e-16.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::too_many_lines,
    reason = "test file: a failed unwrap is a test failure; the case lists are data tables"
)]

mod common;

use astro_float::BigFloat;
use common::{
    Bound, RootRef, WIDTH_ONLY, WIDTH_OR_ZERO, Worst, ZERO_ONLY, aps_tol_f64, consts,
    cubic_expanded, cubic_factored, dd_tol, err_abs, err_in_delta, exact_n, p01, p02n2, p03, p04n4,
    p05, p06n20, p07n10, p08n10, p09n1, p10n5, p11n20, p12n3, p13, p14, p15, pole, resolution,
    stress_tol_f64, summary, tiny_scale,
};
use ferro_fidelity_roots::{
    DoubleDouble, Options, Real, RootResult, Termination, Tolerance, bisect,
};

type Dd = DoubleDouble;

/// How a row measures the error.
#[derive(Clone, Copy)]
enum Unit {
    /// `|x̂ − x*| / δ(x*)`.
    Delta,
    /// `|x̂ − x*|`.
    Absolute,
}

/// One bisection run of the vector file.
struct Case<R: Real> {
    /// The `-ERR` row.
    id: &'static str,
    f: fn(R) -> R,
    a: R,
    b: R,
    tol: Tolerance<R>,
    root: RootRef,
    unit: Unit,
    /// The termination reasons the row accepts.
    expect: &'static [Termination],
}

/// Bracket end 1.5 of APS 1995 problem 5 (ROOTS-*-APS-P05-ERR).
const END_1_5: f64 = 1.5; // lint: allow-literal(bracket [0, 1.5] of ROOTS-*-APS-P05-ERR)
/// Bracket end 2.5 of the cubic and pole stress rows (ROOTS-*-CUBIC-*-ERR, ROOTS-*-POLE-ERR).
const END_2_5: f64 = 2.5; // lint: allow-literal(bracket [0, 2.5] of the ROOTS-*-CUBIC-* and ROOTS-*-POLE-ERR rows)

/// `n` as a backend value.
fn int<R: Real>(n: i32) -> R {
    R::from_i32(n)
}

/// `[−1e4, x]`, the brackets of problems 14 and 15.
fn minus_1e4<R: Real>() -> R {
    R::from_f64(-1e4) // lint: allow-literal(bracket end -1e4 of APS 1995 problems 14 and 15, rows ROOTS-*-APS-P14*/P15*-ERR)
}

/// The f64 runs: the APS suite (ROOTS-F64-APS-*-ERR) and the f64 stress rows.
fn f64_cases() -> Vec<Case<f64>> {
    use RootRef::{ClosedForm, Exact, Golden, Third};
    use Unit::{Absolute, Delta};
    let aps = aps_tol_f64();
    let st = stress_tol_f64();
    let lo2 = 4.0 + 1e-9; // lint: allow-literal(bracket [4 + 1e-9, 9 - 1e-9] of ROOTS-F64-APS-P02N2-ERR)
    let hi2 = 9.0 - 1e-9; // lint: allow-literal(bracket [4 + 1e-9, 9 - 1e-9] of ROOTS-F64-APS-P02N2-ERR)
    let p15_hi = 1e-4; // lint: allow-literal(bracket end 1e-4 of ROOTS-*-APS-P15*-ERR)
    let p11_lo = 0.01; // lint: allow-literal(bracket end 0.01 of ROOTS-*-APS-P11N20-ERR)
    let c = |id, f, a, b, tol, root, unit, expect| Case {
        id,
        f,
        a,
        b,
        tol,
        root,
        unit,
        expect,
    };
    vec![
        c(
            "ROOTS-F64-APS-P01-ERR",
            p01,
            f64::FRAC_PI_2,
            f64::PI,
            aps,
            Golden("P01"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P02N2-ERR",
            p02n2,
            lo2,
            hi2,
            aps,
            Golden("P02N2"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P03-ERR",
            p03,
            -9.0,
            int(31),
            aps,
            ClosedForm("ROOTS-APS-P03-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P04N4-ERR",
            p04n4,
            0.0,
            5.0,
            aps,
            ClosedForm("ROOTS-APS-P04N4-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P05-ERR",
            p05,
            0.0,
            END_1_5,
            aps,
            ClosedForm("ROOTS-APS-P05-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P06N20-ERR",
            p06n20,
            0.0,
            1.0,
            aps,
            Golden("P06N20"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P07N10-ERR",
            p07n10,
            0.0,
            1.0,
            aps,
            ClosedForm("ROOTS-APS-P07N10-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P08N10-ERR",
            p08n10,
            0.0,
            1.0,
            aps,
            Golden("P08N10"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P09N1-ERR",
            p09n1,
            0.0,
            1.0,
            aps,
            Golden("P09N1"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P10N5-ERR",
            p10n5,
            0.0,
            1.0,
            aps,
            Golden("P10N5"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P11N20-ERR",
            p11n20,
            p11_lo,
            1.0,
            aps,
            ClosedForm("ROOTS-APS-P11N20-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P12N3-ERR",
            p12n3,
            1.0,
            int(100),
            aps,
            ClosedForm("ROOTS-APS-P12N3-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P14N10-ERR",
            |x| p14(10, x),
            minus_1e4(),
            f64::FRAC_PI_2,
            aps,
            Golden("P14N10"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P14N30-ERR",
            |x| p14(30, x),
            minus_1e4(),
            f64::FRAC_PI_2,
            aps,
            Golden("P14N30"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P15N30-ERR",
            |x| p15(30, x),
            minus_1e4(),
            p15_hi,
            aps,
            ClosedForm("ROOTS-APS-P15N30-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P15N500-ERR",
            |x| p15(500, x),
            minus_1e4(),
            p15_hi,
            aps,
            ClosedForm("ROOTS-APS-P15N500-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-APS-P13-ERR",
            p13,
            -1.0,
            4.0,
            aps,
            ClosedForm("ROOTS-APS-P13-ROOT"),
            Absolute,
            ZERO_ONLY,
        ),
        c(
            "ROOTS-F64-CUBIC-EXPANDED-ERR",
            cubic_expanded,
            0.0,
            END_2_5,
            st,
            Exact(1.0),
            Absolute,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-CUBIC-FACTORED-ERR",
            cubic_factored,
            0.0,
            END_2_5,
            st,
            Exact(1.0),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-F64-POLE-ERR",
            pole,
            0.0,
            END_2_5,
            st,
            Exact(1.0),
            Delta,
            WIDTH_ONLY,
        ),
        c(
            "ROOTS-F64-TINY-SCALE-ERR",
            tiny_scale,
            0.0,
            1.0,
            st,
            Third,
            Delta,
            WIDTH_ONLY,
        ),
    ]
}

/// The double-double runs: the APS rows with closed-form roots (ROOTS-DD-APS-*-ERR) and the
/// double-double stress rows.
fn dd_cases() -> Vec<Case<Dd>> {
    use RootRef::{ClosedForm, Exact, OnePlus2Pow80, Third};
    use Unit::{Absolute, Delta};
    let t = dd_tol::<Dd>();
    let p15_hi = Dd::from_f64(1e-4); // lint: allow-literal(bracket end 1e-4 of ROOTS-*-APS-P15*-ERR)
    let p11_lo = Dd::from_f64(0.01); // lint: allow-literal(bracket end 0.01 of ROOTS-*-APS-P11N20-ERR)
    let c = |id, f, a, b, root, unit, expect| Case {
        id,
        f,
        a,
        b,
        tol: t,
        root,
        unit,
        expect,
    };
    let d = |x: f64| Dd::from_f64(x);
    vec![
        c(
            "ROOTS-DD-APS-P03-ERR",
            p03,
            d(-9.0),
            int(31),
            ClosedForm("ROOTS-APS-P03-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-DD-APS-P04N4-ERR",
            p04n4,
            d(0.0),
            d(5.0),
            ClosedForm("ROOTS-APS-P04N4-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-DD-APS-P05-ERR",
            p05,
            d(0.0),
            d(END_1_5),
            ClosedForm("ROOTS-APS-P05-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-DD-APS-P07N10-ERR",
            p07n10,
            d(0.0),
            d(1.0),
            ClosedForm("ROOTS-APS-P07N10-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-DD-APS-P11N20-ERR",
            p11n20,
            p11_lo,
            d(1.0),
            ClosedForm("ROOTS-APS-P11N20-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-DD-APS-P12N3-ERR",
            p12n3,
            d(1.0),
            int(100),
            ClosedForm("ROOTS-APS-P12N3-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-DD-APS-P15N30-ERR",
            |x| p15(30, x),
            minus_1e4(),
            p15_hi,
            ClosedForm("ROOTS-APS-P15N30-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-DD-APS-P15N500-ERR",
            |x| p15(500, x),
            minus_1e4(),
            p15_hi,
            ClosedForm("ROOTS-APS-P15N500-ROOT"),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-DD-APS-P13-ERR",
            p13,
            d(-1.0),
            d(4.0),
            ClosedForm("ROOTS-APS-P13-ROOT"),
            Absolute,
            ZERO_ONLY,
        ),
        c(
            "ROOTS-DD-CUBIC-EXPANDED-ERR",
            cubic_expanded,
            d(0.0),
            d(END_2_5),
            Exact(1.0),
            Absolute,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-DD-CUBIC-FACTORED-ERR",
            cubic_factored,
            d(0.0),
            d(END_2_5),
            Exact(1.0),
            Delta,
            WIDTH_OR_ZERO,
        ),
        c(
            "ROOTS-DD-POLE-ERR",
            pole,
            d(0.0),
            d(END_2_5),
            Exact(1.0),
            Delta,
            WIDTH_ONLY,
        ),
        c(
            "ROOTS-DD-TINY-SCALE-ERR",
            tiny_scale,
            d(0.0),
            d(1.0),
            Third,
            Delta,
            WIDTH_ONLY,
        ),
        c(
            "ROOTS-DD-RESOLUTION-ERR",
            resolution,
            d(1.0),
            d(2.0),
            OnePlus2Pow80,
            Delta,
            WIDTH_OR_ZERO,
        ),
    ]
}

/// What a run measured.
struct Outcome {
    id: &'static str,
    err: f64,
    /// Evaluations above the guaranteed bound N + 4 (ROOTS-BOUND-BISECT-EVALS), as a signed number.
    excess: i64,
    /// The termination reason is one the row accepts.
    termination_ok: bool,
    result: String,
}

/// Run `case` with the default cap and measure it.
fn run<R: Real>(case: &Case<R>) -> (Outcome, RootResult<R>) {
    let mut cc = consts();
    let exact: BigFloat = case.root.exact(&mut cc);
    let opts = Options {
        tol: case.tol,
        ..Options::default()
    };
    let r = bisect(case.f, case.a, case.b, &opts);
    let err = match case.unit {
        Unit::Delta => err_in_delta(r.root, &exact, &case.tol),
        Unit::Absolute => err_abs(r.root, &exact),
    };
    let n = exact_n(case.a, case.b, &case.tol);
    // N̂ = cap − 4 over-estimates N by at most 2 (ADR-0009; 1 except just above a power of two).
    let n_hat = r.cap - 4;
    assert!(
        n <= n_hat && n_hat <= n + 2,
        "{}: N = {n}, N_hat = {n_hat}",
        case.id
    );
    if r.termination == Termination::BracketWidth {
        check_sign_change(case, &r);
    }
    let outcome = Outcome {
        id: case.id,
        err,
        excess: i64::from(r.evaluations) - i64::from(n + 4),
        termination_ok: case.expect.contains(&r.termination),
        result: summary(&r),
    };
    (outcome, r)
}

/// NUM-012: a run that ends by bracket width reports end values of opposite signs that are f at
/// the reported ends, and x̂ is the end with the smaller |f|.
fn check_sign_change<R: Real>(case: &Case<R>, r: &RootResult<R>) {
    let b = r.bracket;
    assert!(b.lo < b.hi, "{}: {}", case.id, summary(r));
    assert_eq!((case.f)(b.lo).to_parts(), b.f_lo.to_parts(), "{}", case.id);
    assert_eq!((case.f)(b.hi).to_parts(), b.f_hi.to_parts(), "{}", case.id);
    let opposite = (b.f_lo < R::ZERO && b.f_hi > R::ZERO) || (b.f_lo > R::ZERO && b.f_hi < R::ZERO);
    assert!(opposite, "{}: {}", case.id, summary(r));
    let expect = if Real::abs(b.f_lo) <= Real::abs(b.f_hi) {
        b.lo
    } else {
        b.hi
    };
    assert_eq!(r.root.to_parts(), expect.to_parts(), "{}", case.id);
}

/// Every bisection run of the vector file, in f64 and double-double.
fn all_runs() -> Vec<Outcome> {
    let mut out: Vec<Outcome> = f64_cases().iter().map(|c| run(c).0).collect();
    out.extend(dd_cases().iter().map(|c| run(c).0));
    out
}

/// Each `-ERR` row's bisection run is within the row's bound (ROOTS-F64-APS-*-ERR,
/// ROOTS-DD-APS-*-ERR and the stress rows ROOTS-*-CUBIC-*, -POLE-, -TINY-SCALE-, -RESOLUTION-ERR).
///
/// Verifies: NUM-012
#[test]
fn bisection_errors_within_the_registered_bounds() {
    for o in all_runs() {
        let mut w = Worst::default();
        w.see(o.err, || o.result.clone());
        w.assert_within(o.id);
    }
}

/// ROOTS-BOUND-BISECT-EVALS: no bisection run with the default cap uses more than N + 4
/// evaluations, with the exact N of ADR-0009.
///
/// Verifies: NUM-014, NUM-012
#[test]
fn bisection_evaluations_within_the_guaranteed_bound() {
    let runs = all_runs();
    let worst = runs.iter().max_by_key(|o| o.excess).unwrap();
    let excess = runs.iter().map(|o| o.excess).max().unwrap().max(0);
    println!(
        "largest excess over N + 4: {} at {} ({})",
        worst.excess, worst.id, worst.result
    );
    Bound::load("ROOTS-BOUND-BISECT-EVALS").check(f64::from(u32::try_from(excess).unwrap()));
}

/// ROOTS-TERMINATION-MISMATCHES: every bisection run ends with a reason its row accepts (never
/// by residual with the default residual tolerance 0, never at the cap).
///
/// Verifies: NUM-014
#[test]
fn bisection_terminations_as_registered() {
    let runs = all_runs();
    let bad: Vec<String> = runs
        .iter()
        .filter(|o| !o.termination_ok)
        .map(|o| format!("{}: {}", o.id, o.result))
        .collect();
    println!("{} runs, mismatches: {bad:#?}", runs.len());
    Bound::load("ROOTS-TERMINATION-MISMATCHES").check(f64::from(u32::try_from(bad.len()).unwrap()));
}

/// ROOTS-*-POLE-ERR: the sign change at the pole is reported with a residual of at least
/// 1/(2δ(1)), which is how the caller tells a pole from a root.
///
/// Verifies: NUM-012
#[test]
fn pole_reports_a_large_residual() {
    let f = f64_cases()
        .into_iter()
        .find(|c| c.id == "ROOTS-F64-POLE-ERR")
        .unwrap();
    let (_, r) = run(&f);
    let delta1 = f.tol.abs + f.tol.rel;
    assert!(
        Real::abs(r.f_root) >= 1.0 / (2.0 * delta1),
        "{}",
        summary(&r)
    );
    let d = dd_cases()
        .into_iter()
        .find(|c| c.id == "ROOTS-DD-POLE-ERR")
        .unwrap();
    let (_, r) = run(&d);
    let delta1 = d.tol.abs + d.tol.rel;
    assert!(
        Real::abs(r.f_root) >= Dd::ONE / (Dd::TWO * delta1),
        "{}",
        summary(&r)
    );
}

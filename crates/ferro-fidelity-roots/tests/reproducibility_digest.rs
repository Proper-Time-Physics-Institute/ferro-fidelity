// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-015 (and NUM-006): the reproducibility digest of ferro-fidelity-roots, digest set ROOTS
//! (ADR-0009, section Determinism; ROADMAP sub-step 5.6). Every solver of the crate is run on one
//! fixed, deterministic set of cases; the exact sequence of evaluation points of each run and its
//! full result are hashed with SHA-256, and each digest is compared with the value committed in
//! `tests/vectors/reproducibility-digest.toml` (vectors `ROOTS-F64-REPRO-DIGEST` and
//! `ROOTS-DD-REPRO-DIGEST`, stored as the digest read as a big-endian unsigned decimal integer, so
//! that the ratchet compares it exactly and any change takes the golden-change route, TST-003).
//! Digest sets are frozen once pinned (NUM-006 notes): a solver or case added later gets a new
//! set with its own new vectors.
//!
//! **Cases**, the same in f64 and double-double:
//! * the runs of `tests/common/mod.rs` (`f64_cases`, `dd_cases`): the APS 1995 Table I problems
//!   and the stress functions of `tests/vectors/root-finding.toml` (cubic in Horner and factored
//!   form, pole, tiny scale, and in double-double the 2⁻⁸⁰ resolution case), each with its row's
//!   bracket and tolerance;
//! * behaviour cases with the default options: an even root, an exact zero at an end, NaN at an
//!   end, a NaN hole inside, an infinite end, ends in reverse order, `a == b`, a caller's cap of 5
//!   evaluations, a residual tolerance of 2⁻²⁰ and an absolute tolerance of 2⁻¹⁰.
//!
//! **Solvers**: every case is run with `bisect`, `toms748`, `find_root`, `brent` and
//! `newton_bracketed` twice (no seed, and the seed `(2a + b)/3`). Newton's closure returns f′ from
//! the analytic derivative where the problem has one stated or derived in
//! `tests/num013_num014_newton.rs` (problems 4, 5, 7, 11, 12, 15, the factored cubic and the pole,
//! and the linear behaviour cases) and otherwise the constant chord slope
//! `(f(b) − f(a))/(b − a)` of the input bracket (computed outside the recorded run), a poor
//! derivative that exercises the safeguard.
//!
//! **Bytes hashed** per run, in order: the case and solver names (UTF-8); every point passed to
//! `f` (or to Newton's closure), in order, as the leading and trailing binary64 words of the value
//! (for f64 the trailing word is +0); the number of points (`u32`); then the result: `root`,
//! `f_root`, `bracket.lo`, `bracket.hi`, `bracket.f_lo`, `bracket.f_hi`, `last_x` (two words
//! each), `evaluations`, `cap` and the termination as a stable code (BracketWidth 1, Residual 2,
//! ExactZero 3, IterationCap 4, InvalidBracket 5, NanEncountered 6), each a `u32`. Words and
//! integers are little-endian. As in the other digest tests, every NaN word is hashed as one
//! canonical NaN and the sign of zero is kept (it is part of the result). The test also checks
//! that the number of points recorded equals `evaluations`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::panic,
    reason = "test file: a failed unwrap or an unknown termination is a test failure"
)]

mod common;

use common::{Case, END_1_5, END_2_5, dd_cases, f64_cases, p05};
use ferro_fidelity_roots::{
    DoubleDouble, Options, Real, RootResult, Termination, Tolerance, bisect, brent, find_root,
    newton_bracketed, toms748,
};
use sha2::{Digest, Sha256};

/// Lower end 0.4 of the NaN hole of the behaviour case `nan-hole`.
const HOLE_LO: f64 = 0.4; // lint: allow-literal(NaN hole 0.4 < x < 0.6, as in ROOTS-NAN-INTERIOR-BISECT-EVALS)
/// Upper end 0.6 of the NaN hole.
const HOLE_HI: f64 = 0.6; // lint: allow-literal(NaN hole 0.4 < x < 0.6, as in ROOTS-NAN-INTERIOR-BISECT-EVALS)
/// The root 0.3 of x − 0.3 outside the hole.
const HOLE_ROOT: f64 = 0.3; // lint: allow-literal(f(x) = x - 0.3, as in ROOTS-NAN-INTERIOR-BISECT-EVALS)
/// The caller's cap of the behaviour case `cap-5`.
const CALLER_CAP: u32 = 5;
/// Binary exponent of the residual tolerance 2⁻²⁰ of the behaviour case `residual`.
const RESIDUAL_EXP: i32 = -20;
/// Binary exponent of the absolute tolerance 2⁻¹⁰ of the behaviour case `loose-abs`.
const LOOSE_EXP: i32 = -10;

/// Hashes words and integers, NaNs canonicalised.
struct Hasher {
    sha: Sha256,
    words: usize,
}

impl Hasher {
    fn section(&mut self, name: &str) {
        self.sha.update(name.as_bytes());
    }

    fn real<R: Real>(&mut self, x: R) {
        let (hi, lo) = x.to_parts();
        for w in [hi, lo] {
            let bits = if w.is_nan() {
                f64::NAN.to_bits()
            } else {
                w.to_bits()
            };
            self.sha.update(bits.to_le_bytes());
            self.words += 1;
        }
    }

    fn count(&mut self, n: u32) {
        self.sha.update(n.to_le_bytes());
        self.words += 1;
    }
}

/// The stable code of a termination reason (frozen with the pins).
fn termination_code(t: Termination) -> u32 {
    match t {
        Termination::BracketWidth => 1,
        Termination::Residual => 2,
        Termination::ExactZero => 3,
        Termination::IterationCap => 4,
        Termination::InvalidBracket => 5,
        Termination::NanEncountered => 6,
        other => panic!("termination {other:?} has no digest code: a new digest set is needed"),
    }
}

/// Hash one run: its name, its evaluation points and its result.
fn hash_run<R: Real>(h: &mut Hasher, name: &str, points: &[R], r: &RootResult<R>) {
    let n = u32::try_from(points.len()).unwrap();
    assert_eq!(n, r.evaluations, "{name}: points recorded vs evaluations");
    h.section(name);
    for &x in points {
        h.real(x);
    }
    h.count(n);
    let b = r.bracket;
    for x in [r.root, r.f_root, b.lo, b.hi, b.f_lo, b.f_hi, r.last_x] {
        h.real(x);
    }
    h.count(r.evaluations);
    h.count(r.cap);
    h.count(termination_code(r.termination));
}

fn int<R: Real>(n: i32) -> R {
    R::from_i32(n)
}

/// f′ of problem 4 with n = 4: 4x³.
fn d_p04n4<R: Real>(x: R) -> R {
    int::<R>(4) * x * x * x
}

/// f′ of problem 5: cos x.
fn d_p05<R: Real>(x: R) -> R {
    Real::cos(x)
}

/// f′ of problem 7 with n = 10: 1 + (1 − n)² + 2n(1 − nx).
fn d_p07n10<R: Real>(x: R) -> R {
    let n = int::<R>(10);
    let c = R::ONE - n;
    R::ONE + c * c + R::TWO * n * (R::ONE - n * x)
}

/// f′ of problem 11 with n = 20: 1/((n − 1)x²).
fn d_p11n20<R: Real>(x: R) -> R {
    let n = int::<R>(20);
    R::ONE / ((n - R::ONE) * x * x)
}

/// f′ of problem 12 with n = 3: 1/(3 cbrt(x)²).
fn d_p12n3<R: Real>(x: R) -> R {
    let c = Real::cbrt(x);
    R::ONE / (int::<R>(3) * c * c)
}

/// f′ of problem 15 with n = 30: k e^(kx) on [0, 2e-3/(1 + n)], k = (n + 1)·10³/2, else 0.
fn d_p15n30<R: Real>(x: R) -> R {
    let n = 30;
    let branch = R::from_f64(2e-3) / int::<R>(n + 1); // lint: allow-literal(the branch point 2e-3/(1 + n) of APS 1995 Table I problem 15, as in common::p15)
    if x < R::ZERO || x > branch {
        R::ZERO
    } else {
        let k = int::<R>(n + 1) * R::HALF * int::<R>(1000);
        k * Real::exp(int::<R>(n + 1) * x * R::HALF * int::<R>(1000))
    }
}

/// f′ of t³, t = x − 1: 3t².
fn d_cubic_factored<R: Real>(x: R) -> R {
    let t = x - R::ONE;
    int::<R>(3) * t * t
}

/// f′ of 1/(x − 1): −1/(x − 1)².
fn d_pole<R: Real>(x: R) -> R {
    let t = x - R::ONE;
    -(R::ONE / (t * t))
}

/// f′ = 1 (the linear behaviour cases).
fn d_one<R: Real>(_x: R) -> R {
    R::ONE
}

/// The analytic derivative of the case of row `id`, where there is one.
fn derivative<R: Real>(id: &str) -> Option<fn(R) -> R> {
    let key = id
        .strip_prefix("ROOTS-F64-")
        .or_else(|| id.strip_prefix("ROOTS-DD-"))
        .unwrap_or(id);
    let d: fn(R) -> R = match key {
        "APS-P04N4-ERR" => d_p04n4,
        "APS-P05-ERR" | "p05-inf-end" | "p05-reversed" | "p05-a-eq-b" | "p05-cap-5"
        | "p05-residual" | "p05-loose-abs" => d_p05,
        "APS-P07N10-ERR" => d_p07n10,
        "APS-P11N20-ERR" => d_p11n20,
        "APS-P12N3-ERR" => d_p12n3,
        "APS-P15N30-ERR" => d_p15n30,
        "CUBIC-FACTORED-ERR" => d_cubic_factored,
        "POLE-ERR" => d_pole,
        "exact-end" | "nan-hole" => d_one,
        _ => return None,
    };
    Some(d)
}

/// One case of the digest: a function, its bracket and options.
struct Run<R: Real> {
    name: String,
    f: fn(R) -> R,
    a: R,
    b: R,
    opts: Options<R>,
}

fn from_case<R: Real>(c: &Case<R>) -> Run<R> {
    Run {
        name: c.id.to_owned(),
        f: c.f,
        a: c.a,
        b: c.b,
        opts: Options {
            tol: c.tol,
            ..Options::default()
        },
    }
}

fn even_root<R: Real>(x: R) -> R {
    (x - R::ONE) * (x - R::ONE)
}

fn identity<R: Real>(x: R) -> R {
    x
}

fn ln<R: Real>(x: R) -> R {
    Real::ln(x)
}

fn nan_hole<R: Real>(x: R) -> R {
    if x > R::from_f64(HOLE_LO) && x < R::from_f64(HOLE_HI) {
        R::from_f64(f64::NAN)
    } else {
        x - R::from_f64(HOLE_ROOT)
    }
}

/// The behaviour cases (default options unless stated).
fn behaviour<R: Real>() -> Vec<Run<R>> {
    let d = Options::<R>::default();
    let run = |name: &str, f: fn(R) -> R, a: R, b: R, opts: Options<R>| Run {
        name: name.to_owned(),
        f,
        a,
        b,
        opts,
    };
    let end_1_5 = R::from_f64(END_1_5);
    vec![
        run("even-root", even_root, R::ZERO, R::from_f64(END_2_5), d),
        run("exact-end", identity, R::ZERO, R::ONE, d),
        run("nan-end", ln, -R::ONE, R::TWO, d),
        run("nan-hole", nan_hole, R::ZERO, R::ONE, d),
        run("p05-inf-end", p05, R::ZERO, R::from_f64(f64::INFINITY), d),
        run("p05-reversed", p05, end_1_5, R::ZERO, d),
        run("p05-a-eq-b", p05, end_1_5, end_1_5, d),
        run(
            "p05-cap-5",
            p05,
            R::ZERO,
            end_1_5,
            Options {
                max_evals: Some(CALLER_CAP),
                ..d
            },
        ),
        run(
            "p05-residual",
            p05,
            R::ZERO,
            end_1_5,
            Options {
                f_tol: R::from_f64(f64::powi(2.0, RESIDUAL_EXP)),
                ..d
            },
        ),
        run(
            "p05-loose-abs",
            p05,
            R::ZERO,
            end_1_5,
            Options {
                tol: Tolerance::new(R::from_f64(f64::powi(2.0, LOOSE_EXP)), R::ZERO),
                ..d
            },
        ),
    ]
}

/// The derivative-free solvers, in the order hashed.
const SOLVERS: [&str; 4] = ["bisect", "toms748", "find_root", "brent"];

/// Run derivative-free solver `name` on `f`.
fn solve<R: Real>(name: &str, f: impl FnMut(R) -> R, a: R, b: R, o: &Options<R>) -> RootResult<R> {
    match name {
        "bisect" => bisect(f, a, b, o),
        "toms748" => toms748(f, a, b, o),
        "find_root" => find_root(f, a, b, o),
        "brent" => brent(f, a, b, o),
        other => panic!("unknown solver {other}"),
    }
}

/// Run every solver on every case and hash the runs. Frozen once pinned.
fn hash_roots<R: Real>(h: &mut Hasher, cases: &[Run<R>]) {
    for c in cases {
        let f = c.f;
        for solver in SOLVERS {
            let mut points = Vec::new();
            let r = solve(
                solver,
                |x: R| {
                    points.push(x);
                    f(x)
                },
                c.a,
                c.b,
                &c.opts,
            );
            hash_run(h, &format!("{}/{solver}", c.name), &points, &r);
        }
        // Newton: the analytic derivative, or the chord slope of the input bracket.
        let chord = (f(c.b) - f(c.a)) / (c.b - c.a);
        let df = derivative::<R>(&c.name);
        let seed = (R::TWO * c.a + c.b) / int::<R>(3);
        for (label, s) in [("newton", None), ("newton-seeded", Some(seed))] {
            let mut points = Vec::new();
            let r = newton_bracketed(
                |x: R| {
                    points.push(x);
                    (f(x), df.map_or(chord, |d| d(x)))
                },
                c.a,
                c.b,
                s,
                &c.opts,
            );
            hash_run(h, &format!("{}/{label}", c.name), &points, &r);
        }
    }
}

/// The digest as a big-endian unsigned decimal integer.
fn decimal(bytes: &[u8]) -> String {
    let mut n = bytes.to_vec();
    let mut digits = Vec::new();
    while n.iter().any(|&b| b != 0) {
        let mut rem = 0_u32;
        for b in &mut n {
            let cur = rem * 256 + u32::from(*b);
            *b = u8::try_from(cur / 10).unwrap();
            rem = cur % 10;
        }
        digits.push(char::from_digit(rem, 10).unwrap());
    }
    if digits.is_empty() {
        digits.push('0');
    }
    digits.iter().rev().collect()
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").unwrap();
        s
    })
}

/// Compute a digest and compare it with vector `id`.
fn check_digest(id: &str, feed: impl FnOnce(&mut Hasher)) {
    let mut h = Hasher {
        sha: Sha256::new(),
        words: 0,
    };
    feed(&mut h);
    let words = h.words;
    let bytes = h.sha.finalize();
    let got = decimal(&bytes);
    let v = common::vector(id);
    let expected = v["value"]
        .as_str()
        .expect("digest value is a decimal string");
    println!(
        "{id}: {words} words, SHA-256 {} = {got} (expected {})",
        hex(&bytes),
        expected.trim()
    );
    assert_eq!(got, expected.trim(), "{id}: reproducibility digest changed");
}

/// The SHA-256 digest of the f64 runs of digest set ROOTS (evaluation points and results of every
/// solver) equals the committed value (a regression pin, identical on every supported target).
///
/// Verifies: NUM-015, NUM-006
#[test]
fn f64_roots_runs_match_reproducibility_digest() {
    check_digest("ROOTS-F64-REPRO-DIGEST", |h| {
        let mut cases: Vec<Run<f64>> = f64_cases().iter().map(from_case).collect();
        cases.extend(behaviour());
        hash_roots(h, &cases);
    });
}

/// The SHA-256 digest of the double-double runs of digest set ROOTS (evaluation points and
/// results of every solver) equals the committed value (a regression pin, identical on every
/// supported target).
///
/// Verifies: NUM-015, NUM-006
#[test]
fn dd_roots_runs_match_reproducibility_digest() {
    check_digest("ROOTS-DD-REPRO-DIGEST", |h| {
        let mut cases: Vec<Run<DoubleDouble>> = dd_cases().iter().map(from_case).collect();
        cases.extend(behaviour());
        hash_roots(h, &cases);
    });
}

/// The decimal conversion of the digest is right on values whose decimal form is known by
/// construction.
#[test]
fn digest_decimal_conversion() {
    assert_eq!(decimal(&[0, 0]), "0");
    assert_eq!(decimal(&[1, 0]), (u32::from(u8::MAX) + 1).to_string());
    assert_eq!(decimal(&[u8::MAX; 8]), u64::MAX.to_string());
}

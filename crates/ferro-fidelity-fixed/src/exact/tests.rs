// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Exhaustive tests of the kernels against the exact rational reference of
//! `tests/common/reference.rs` (NUM-027, NUM-028, NUM-029; ADR-0007 "small Q formats
//! exhaustively against exact rational results").
//!
//! Every signed and unsigned format of total width `W ≤ 8` (80 formats; a signed format keeps
//! `I ≥ 1`, so the one-bit signed format `Fixed<1, 0>` with range `{-1, 0}` is included and no
//! signed format with `I = 0` exists) with the `exhaustive` feature, which the CI step
//! "fixed-point exhaustive (release)" turns on, and every format with `W ≤ 5` in the default
//! suite: multiplication and division for every operand pair, requantization between every
//! ordered pair of formats for every raw integer, conversion from binary64 on a quarter-LSB grid
//! and the special values, rounding to an integer, and conversion to binary64; all four modes.
//! The reference rounds through the floor of a rational, the kernels round sign and magnitude.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::needless_pass_by_value,
    clippy::indexing_slicing,
    clippy::nonminimal_bool,
    clippy::manual_assert_eq,
    clippy::semicolon_if_nothing_returned,
    clippy::single_match_else,
    reason = "test code: failures are assertions; measured errors are reported as binary64"
)]

extern crate std;

#[path = "../../tests/common/reference.rs"]
mod reference;
#[path = "../../tests/common/vectors.rs"]
mod vectors;

use super::{Exact, Fit, Format, div_round, fit, from_f64, rescale, shl, shr_round, to_f64};
use crate::Rounding;
use core::cmp::Ordering;
use reference::{Fmt, Int, MODES, Mode};
use std::vec::Vec;
use vectors::Bound;

/// Largest total width of the sweep: every format up to 8 bits with the `exhaustive` feature
/// (the CI step "fixed-point exhaustive (release)"), up to 5 bits in the default suite.
const MAX_WIDTH: u32 = if cfg!(feature = "exhaustive") { 8 } else { 5 };

/// Comparisons made by `kernels_match_the_rational_reference_on_every_small_format`: in the
/// default suite (formats up to 5 bits) and with `exhaustive` (up to 8 bits). The count changes
/// only when a sweep changes, so a feature that compiles but widens nothing fails here.
const KERNEL_CASES: [u64; 2] = [KERNEL_CASES_DEFAULT, KERNEL_CASES_EXHAUSTIVE];
const KERNEL_CASES_DEFAULT: u64 = 232_036; // lint: allow-literal(case count derived from the sweep definition)
const KERNEL_CASES_EXHAUSTIVE: u64 = 14_370_592; // lint: allow-literal(case count derived from the sweep definition)

/// Assert the swept case count of the build. The CI step "fixed-point exhaustive (release)"
/// also sets `FERRO_FIDELITY_FIXED_EXHAUSTIVE=1`, which does not depend on the feature's
/// spelling in `cfg!`, so a step whose feature widened nothing fails rather than passes.
#[allow(
    clippy::assertions_on_constants,
    reason = "the feature check is constant per build; the environment variable is not"
)]
fn check_sweep_width(what: &str, cases: u64, expected: [u64; 2]) {
    let ci_exhaustive = std::env::var_os("FERRO_FIDELITY_FIXED_EXHAUSTIVE").is_some();
    if ci_exhaustive {
        assert!(
            cfg!(feature = "exhaustive"),
            "{what}: exhaustive step without the feature"
        );
        assert_eq!(
            MAX_WIDTH, 8,
            "{what}: exhaustive step sweeps only up to {MAX_WIDTH} bits"
        );
    }
    let want = expected[usize::from(cfg!(feature = "exhaustive") || ci_exhaustive)];
    assert_eq!(cases, want, "{what}: swept case count");
}

fn rounding(m: Mode) -> Rounding {
    match m {
        Mode::Floor => Rounding::Floor,
        Mode::TowardZero => Rounding::TowardZero,
        Mode::HalfEven => Rounding::HalfEven,
        Mode::HalfAwayFromZero => Rounding::HalfAwayFromZero,
    }
}

fn format(f: Fmt) -> Format {
    Format {
        width: f.width,
        frac: f.frac,
        signed: f.signed,
    }
}

fn kernel_place(fmt: Format, e: Exact) -> (Option<i128>, i128, i128) {
    match fit(fmt, e) {
        Fit::InRange(r) => (Some(r), r, r),
        Fit::Overflow { wrapped, positive } => (
            None,
            if positive {
                fmt.max_raw()
            } else {
                fmt.min_raw()
            },
            wrapped,
        ),
    }
}

/// Mismatch count and the largest error per mode (in LSBs), with the strict forms of the
/// bounds of NUM-027 asserted exactly on every rounding.
#[derive(Default)]
struct Tally {
    mismatches: u64,
    cases: u64,
    max_err: [f64; 4],
}

impl Tally {
    fn compare<T: PartialEq + core::fmt::Debug>(
        &mut self,
        got: T,
        want: T,
        what: &dyn Fn() -> std::string::String,
    ) {
        self.cases += 1;
        if got != want {
            if self.mismatches < 10 {
                std::eprintln!("mismatch: {}: kernel {got:?}, reference {want:?}", what());
            }
            self.mismatches += 1;
        }
    }

    /// Record the rounding `r = R(n / d)` of mode `m` (`d > 0`): assert the bounds of NUM-027
    /// exactly and keep the largest `|r - n/d|`.
    fn rounding(&mut self, n: Int, d: Int, r: Int, m: Mode) {
        // e·d = r·d − n, with e the error in LSBs.
        let ed = r.mul(d).sub(n);
        let abs_ed = ed.abs();
        match m {
            // −1 < e ≤ 0
            Mode::Floor => assert!(
                !(ed.cmp(Int::ZERO) == Ordering::Greater) && abs_ed.cmp(d) == Ordering::Less
            ),
            // |e| < 1 and e·t ≤ 0
            Mode::TowardZero => {
                assert!(abs_ed.cmp(d) == Ordering::Less);
                assert!(ed.is_zero() || ed.is_neg() != n.is_neg());
            }
            // |e| ≤ 1/2
            Mode::HalfEven | Mode::HalfAwayFromZero => {
                assert!(abs_ed.shl(1).cmp(d) != Ordering::Greater)
            }
        }
        let e = abs_ed.approx() / d.approx();
        let k = MODES.iter().position(|x| *x == m).unwrap();
        if e > self.max_err[k] {
            self.max_err[k] = e;
        }
    }
}

fn formats() -> Vec<Fmt> {
    Fmt::all_up_to(MAX_WIDTH).collect()
}

fn neg_mag(v: i128) -> (bool, u128) {
    (v < 0, v.unsigned_abs())
}

fn sweep_mul(t: &mut Tally) {
    for f in formats() {
        let fmt = format(f);
        for a in f.raws() {
            for b in f.raws() {
                let n = Int::from_i128(a * b);
                let (neg, mag) = neg_mag(a * b);
                for m in MODES {
                    let k = rescale(neg, mag, 2 * f.frac, f.frac, rounding(m));
                    let r = reference::rescale(n, 2 * f.frac, f.frac, m);
                    t.rounding(n, Int::pow2(f.frac), r, m);
                    t.compare(kernel_place(fmt, k), reference::place(f, r), &|| {
                        std::format!("mul {f:?} {a} {b} {m:?}")
                    });
                }
            }
        }
    }
}

fn sweep_div(t: &mut Tally) {
    for f in formats() {
        let fmt = format(f);
        for a in f.raws() {
            for b in f.raws().filter(|b| *b != 0) {
                // (a 2^F) / b with a positive denominator.
                let (n, d) = if b < 0 { (-a, -b) } else { (a, b) };
                let n = Int::from_i128(n).shl(f.frac);
                let d = Int::from_i128(d);
                for m in MODES {
                    let neg = (a < 0) != (b < 0);
                    let num = shl(false, a.unsigned_abs(), f.frac);
                    assert!(!num.big);
                    let q = div_round(neg, num.mag, b.unsigned_abs(), rounding(m));
                    let k = Exact::from_parts(neg, q);
                    let r = reference::round_div(n, d, m);
                    t.rounding(n, d, r, m);
                    t.compare(kernel_place(fmt, k), reference::place(f, r), &|| {
                        std::format!("div {f:?} {a} {b} {m:?}")
                    });
                }
            }
        }
    }
}

fn sweep_requantize(t: &mut Tally) {
    let all = formats();
    for src in &all {
        for dst in &all {
            for a in src.raws() {
                let (neg, mag) = neg_mag(a);
                let n = Int::from_i128(a);
                for m in MODES {
                    let k = rescale(neg, mag, src.frac, dst.frac, rounding(m));
                    let r = reference::rescale(n, src.frac, dst.frac, m);
                    if dst.frac < src.frac {
                        t.rounding(n, Int::pow2(src.frac - dst.frac), r, m);
                    }
                    t.compare(
                        kernel_place(format(*dst), k),
                        reference::place(*dst, r),
                        &|| std::format!("requantize {src:?} -> {dst:?} {a} {m:?}"),
                    );
                }
            }
        }
    }
}

fn sweep_round_to_int(t: &mut Tally) {
    for f in formats() {
        for a in f.raws() {
            let (neg, mag) = neg_mag(a);
            for m in MODES {
                let q = shr_round(neg, mag, f.frac, rounding(m));
                let k = Int::from_i128(if neg { -(q as i128) } else { q as i128 });
                let r = reference::rescale(Int::from_i128(a), f.frac, 0, m);
                t.rounding(Int::from_i128(a), Int::pow2(f.frac), r, m);
                t.compare(k, r, &|| std::format!("round to int {f:?} {a} {m:?}"));
            }
        }
    }
}

/// `2^e` as binary64 for `-1022 ≤ e ≤ 1023`.
fn pow2(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52) // lint: allow-literal(binary64 exponent bias)
}

fn sweep_from_f64(t: &mut Tally) {
    let max_f = f64::MAX;
    let tiny = f64::from_bits(1);
    for f in formats() {
        let fmt = format(f);
        let quarter = pow2(-(f.frac as i32) - 2);
        let span = 1_i32 << (f.width + 3);
        let mut xs: Vec<f64> = (-span..=span).map(|k| f64::from(k) * quarter).collect();
        xs.extend([
            -0.0,
            tiny,
            -tiny,
            max_f,
            -max_f,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ]);
        for x in xs {
            for m in MODES {
                let k = from_f64(x, f.frac, rounding(m));
                let what = || std::format!("from_f64 {f:?} {x:e} {m:?}");
                if x.is_nan() {
                    t.compare(k, Err(None), &what);
                    continue;
                }
                if x.is_infinite() {
                    t.compare(k, Err(Some(x > 0.0)), &what);
                    continue;
                }
                let Ok(k) = k else {
                    t.compare(true, false, &what);
                    continue;
                };
                let (kc, ks, _) = kernel_place(fmt, k);
                match reference::from_f64(x, f.frac, m) {
                    Some(r) => {
                        let (rc, rs, _) = reference::place(f, r);
                        t.compare((kc, ks), (rc, rs), &what);
                        let (mx, ex) = reference::f64_parts(x);
                        let shift = ex + f.frac as i32;
                        if shift < 0 && shift > -200 {
                            t.rounding(Int::from_i128(mx), Int::pow2(shift.unsigned_abs()), r, m);
                        }
                    }
                    None => {
                        let end = if x > 0.0 {
                            fmt.max_raw()
                        } else {
                            fmt.min_raw()
                        };
                        t.compare((kc, ks), (None, end), &what);
                    }
                }
            }
        }
    }
}

fn to_f64_errors(neg: bool, mag: u128, frac: u32, worst: &mut [f64; 4], mismatches: &mut u64) {
    let raw = if neg {
        Int::from_u128(mag).neg()
    } else {
        Int::from_u128(mag)
    };
    for (k, m) in MODES.iter().enumerate() {
        let y = to_f64(neg, mag, frac, rounding(*m));
        match reference::f64_rounding_error(y, raw, frac, *m) {
            Some(e) => worst[k] = worst[k].max(e),
            None => {
                std::eprintln!("to_f64 {neg} {mag} {frac} {m:?}: {y:e} is not the rounding");
                *mismatches += 1;
            }
        }
    }
}

/// Verifies: NUM-027, NUM-028
#[test]
fn kernels_match_the_rational_reference_on_every_small_format() {
    let mut t = Tally::default();
    sweep_mul(&mut t);
    sweep_div(&mut t);
    sweep_requantize(&mut t);
    sweep_round_to_int(&mut t);
    sweep_from_f64(&mut t);
    std::eprintln!(
        "{} cases, {} mismatches, max errors {:?}",
        t.cases,
        t.mismatches,
        t.max_err
    );
    check_sweep_width("kernels", t.cases, KERNEL_CASES);
    Bound::load("FIXED-EXHAUSTIVE-MISMATCHES").check_count(t.mismatches);
    for (k, id) in [
        "FIXED-FLOOR-ERR",
        "FIXED-TRUNC-ERR",
        "FIXED-HALF-EVEN-ERR",
        "FIXED-HALF-AWAY-ERR",
    ]
    .into_iter()
    .enumerate()
    {
        Bound::load(id).check(t.max_err[k]);
    }
}

/// Verifies: NUM-029
#[test]
fn to_f64_is_exact_up_to_53_bits_and_correctly_rounded_beyond() {
    let mut mismatches = 0;
    let mut exact = [0.0; 4];
    for f in formats() {
        for a in f.raws() {
            let (neg, mag) = neg_mag(a);
            to_f64_errors(neg, mag, f.frac, &mut exact, &mut mismatches);
        }
    }
    // Every magnitude of at most 53 bits, at the extreme scales.
    for j in 0..53 {
        for frac in [0, 64, 128] {
            to_f64_errors(
                false,
                (1_u128 << (j + 1)) - 1,
                frac,
                &mut exact,
                &mut mismatches,
            );
            to_f64_errors(true, 1_u128 << j, frac, &mut exact, &mut mismatches);
        }
    }
    Bound::load("FIXED-TO-F64-EXACT-ERR").check(exact.iter().copied().fold(0.0, f64::max));
    // Beyond 53 bits: 2^j plus offsets around the half-ulp tie 2^(j-53), for both signs.
    let mut worst = [0.0; 4];
    for j in 53..128 {
        let half = 1_u128 << (j - 53);
        let base = 1_u128 << j;
        let top = if j == 127 { u128::MAX } else { (base << 1) - 1 };
        for off in [
            1,
            half - 1,
            half,
            half + 1,
            2 * half,
            3 * half,
            (base >> 1) | 1,
        ] {
            for neg in [false, true] {
                for frac in [0, 64, 128] {
                    to_f64_errors(neg, base | off, frac, &mut worst, &mut mismatches);
                    to_f64_errors(neg, top - off, frac, &mut worst, &mut mismatches);
                }
            }
        }
    }
    assert_eq!(mismatches, 0);
    Bound::load("FIXED-TO-F64-DIRECTED-ERR").check(worst[0].max(worst[1]));
    Bound::load("FIXED-TO-F64-NEAREST-ERR").check(worst[2].max(worst[3]));
}

/// Verifies: NUM-028
#[test]
fn fit_wraps_and_flags_big_magnitudes() {
    // A magnitude of 2^128 or more, from a left shift, is out of every format and wraps to the
    // low bits (here 0, since 2^W divides the shifted value).
    for f in formats() {
        let fmt = format(f);
        for k in [128, 129, 200, 1100] {
            let e = shl(false, 1, k);
            assert!(e.big);
            assert_eq!(
                fit(fmt, e),
                Fit::Overflow {
                    wrapped: 0,
                    positive: true
                }
            );
            let e = shl(true, 3, k);
            assert_eq!(
                fit(fmt, e),
                Fit::Overflow {
                    wrapped: 0,
                    positive: false
                }
            );
        }
        // Shifting zero never overflows.
        assert_eq!(fit(fmt, shl(true, 0, 1100)), Fit::InRange(0));
    }
}

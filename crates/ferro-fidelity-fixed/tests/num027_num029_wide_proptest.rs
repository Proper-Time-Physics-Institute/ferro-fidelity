// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Wide formats (32 to 64 bits) by property tests against the exact rational reference
//! (NUM-027, NUM-028, NUM-029; ADR-0007 "large formats by property tests"). A deterministic
//! runner (`ChaCha`, fixed seed, no failure persistence) draws raw integers uniformly over each
//! format or from its edges, binary64 inputs from random bit patterns and from the format's own
//! values nudged by an ulp, and every mode; every case is compared with the reference and the
//! mismatches counted against FIXED-WIDE-PROPTEST-MISMATCHES.

#![allow(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::needless_pass_by_value,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::nonminimal_bool,
    clippy::manual_assert_eq,
    clippy::semicolon_if_nothing_returned,
    clippy::single_match_else,
    reason = "test code"
)]

mod common;

use common::reference::{self, Int, MODES, next_down, next_up};
use common::vectors::Bound;
use common::{Tally, place, raws, rounding};
use ferro_fidelity_fixed::{Fixed, FixedPoint, UFixed};
use proptest::prelude::*;
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
use std::cell::RefCell;

/// Comparisons made by `wide_formats_match_the_reference_in_property_tests`: requantization,
/// 100 format pairs × `CASES` = 102 400; the operations, 10 formats × `CASES` = 10 240 cases of
/// 10 comparisons each, less one (no division) in the 1 702 cases whose divisor is zero, so
/// 100 698. Total 203 098.
const WIDE_CASES: u64 = 203_098; // lint: allow-literal(derived from the formats, CASES and the strategies)

/// Cases per format and property.
const CASES: u32 = 1024; // lint: allow-literal(case count of the runner, FIXED-WIDE-PROPTEST-MISMATCHES)

fn runner() -> TestRunner {
    let cfg = Config {
        cases: CASES,
        failure_persistence: None,
        ..Config::default()
    };
    TestRunner::new_with_rng(cfg, TestRng::deterministic_rng(RngAlgorithm::ChaCha))
}

/// The magnitudes of exactly 54 significant bits, `[2^53, 2^54)`: the first width at which
/// `to_f64` must round (a raw integer of 53 bits or fewer converts exactly).
const BITS_54: (i128, i128) = (1 << 53, 1 << 54); // lint: allow-literal(2^53 and 2^54, the 54-bit magnitudes)

/// A raw integer of `T`: uniform over the format, within 3 of an end or of zero, or (in a
/// format of at least 55 bits) a magnitude of exactly 54 bits.
fn raw<T: FixedPoint>() -> impl Strategy<Value = i128> {
    let (lo, hi) = (T::MIN.to_raw(), T::MAX.to_raw());
    prop_oneof![
        any::<u64>().prop_map(|b| T::wrapping_from_raw(i128::from(b)).to_raw()),
        (BITS_54.0..BITS_54.1, any::<bool>()).prop_map(move |(m, neg)| {
            let v = if neg { -m } else { m };
            if lo <= v && v <= hi { v } else { 0 }
        }),
        (0..4_i128).prop_map(move |k| lo + k),
        (0..4_i128).prop_map(move |k| hi - k),
        (-3..4_i128).prop_map(move |k| k.clamp(lo, hi)),
    ]
}

#[derive(Default, Debug)]
struct Wide {
    t: Tally,
    /// Largest to_f64 error in ulps: directed modes, nearest modes; and for W ≤ 53.
    directed: f64,
    nearest: f64,
    narrow: f64,
}

impl Wide {
    fn record_f64(
        &mut self,
        y: f64,
        raw: Int,
        frac: u32,
        m: reference::Mode,
        narrow: bool,
        what: impl Fn() -> String,
    ) {
        match reference::f64_rounding_error(y, raw, frac, m) {
            Some(e) => {
                let slot = if narrow {
                    &mut self.narrow
                } else if matches!(m, reference::Mode::Floor | reference::Mode::TowardZero) {
                    &mut self.directed
                } else {
                    &mut self.nearest
                };
                *slot = slot.max(e);
                self.t.compare(true, true, what);
            }
            None => self.t.compare(false, true, what),
        }
    }
}

fn check_ops<T: FixedPoint>(w: &RefCell<Wide>) {
    let strategy = (
        raw::<T>(),
        raw::<T>(),
        0..MODES.len(),
        any::<u64>(),
        0..3_u8,
    );
    runner()
        .run(&strategy, |(a, b, mi, bits, nudge)| {
            let mut w = w.borrow_mut();
            let m = MODES[mi];
            let md = rounding(m);
            let (x, y) = (T::from_raw(a).unwrap(), T::from_raw(b).unwrap());
            let (ra, rb) = (Int::from_i128(a), Int::from_i128(b));
            let f = T::FRAC_BITS;
            let name = format!("{x:?} {y:?} {m:?}");
            for (op, v, got) in [
                (
                    "add",
                    ra.add(rb),
                    raws(x.checked_add(y), x.saturating_add(y), x.wrapping_add(y)),
                ),
                (
                    "sub",
                    ra.sub(rb),
                    raws(x.checked_sub(y), x.saturating_sub(y), x.wrapping_sub(y)),
                ),
                (
                    "neg",
                    ra.neg(),
                    raws(x.checked_neg(), x.saturating_neg(), x.wrapping_neg()),
                ),
            ] {
                if let (Some(c), _, _) = got {
                    w.t.exact(Int::from_i128(c), v);
                }
                w.t.compare(got, place::<T>(v), || format!("{op} {name}"));
            }
            // Widening multiply: exact, sign and magnitude.
            let p = x.widening_mul(y);
            let exact = ra.mul(rb);
            let got = Int::from_u128(p.magnitude());
            let got = if p.is_negative() { got.neg() } else { got };
            w.t.exact(got, exact);
            w.t.compare((got, p.frac_bits()), (exact, 2 * f), || {
                format!("widening_mul {name}")
            });
            let v = reference::rescale(exact, 2 * f, f, m);
            let got = raws(
                x.checked_mul(y, md),
                x.saturating_mul(y, md),
                x.wrapping_mul(y, md),
            );
            w.t.compare(got, place::<T>(v), || format!("mul {name}"));
            if b != 0 {
                let (n, d) = if b < 0 {
                    (ra.neg(), rb.neg())
                } else {
                    (ra, rb)
                };
                let v = reference::round_div(n.shl(f), d, m);
                let got = (
                    x.checked_div(y, md).map(FixedPoint::to_raw),
                    x.saturating_div(y, md).to_raw(),
                );
                let (c, s, _) = place::<T>(v);
                w.t.compare(got, (c, s), || format!("div {name}"));
            }
            let r = reference::rescale(ra, f, 0, m).to_i128();
            w.t.compare(Some(x.round_to_int(md)), r, || {
                format!("round_to_int {name}")
            });
            // To binary64: the value, and the product (up to 128 bits).
            w.record_f64(x.to_f64(md), ra, f, m, T::WIDTH <= 53, || {
                format!("to_f64 {name}")
            });
            let wide = p.to_f64(md);
            w.record_f64(wide, exact, 2 * f, m, false, || {
                format!("product to_f64 {name}")
            });
            // From binary64: random bits, or the value of x nudged by an ulp.
            let near = x.to_f64(md);
            let xf = match nudge {
                0 => f64::from_bits(bits),
                1 => next_up(near),
                _ => next_down(near),
            };
            let got = (
                T::checked_from_f64(xf, md).map(FixedPoint::to_raw),
                T::saturating_from_f64(xf, md).to_raw(),
            );
            let want = if xf.is_nan() {
                (None, 0)
            } else {
                match reference::from_f64(xf, f, m) {
                    Some(v) if xf.is_finite() => {
                        let (c, s, _) = place::<T>(v);
                        (c, s)
                    }
                    _ => (
                        None,
                        if xf > 0.0 {
                            T::MAX.to_raw()
                        } else {
                            T::MIN.to_raw()
                        },
                    ),
                }
            };
            w.t.compare(got, want, || format!("from_f64 {xf:e} {name}"));
            Ok(())
        })
        .unwrap();
}

fn check_requantize<S: FixedPoint, D: FixedPoint>(w: &RefCell<Wide>) {
    let strategy = (raw::<S>(), 0..MODES.len());
    runner()
        .run(&strategy, |(a, mi)| {
            let mut w = w.borrow_mut();
            let m = MODES[mi];
            let md = rounding(m);
            let x = S::from_raw(a).unwrap();
            let v = reference::rescale(Int::from_i128(a), S::FRAC_BITS, D::FRAC_BITS, m);
            let got = raws(
                x.checked_requantize::<D>(md),
                x.saturating_requantize::<D>(md),
                x.wrapping_requantize::<D>(md),
            );
            w.t.compare(got, place::<D>(v), || {
                format!("requantize {x:?} -> {:?} {m:?}", D::default())
            });
            Ok(())
        })
        .unwrap();
}

macro_rules! wide_formats {
    ($m:ident; $($t:ty),*) => {
        $( check_ops::<$t>(&$m); )*
        wide_formats!(@pairs $m; [$($t),*]; [$($t),*]);
    };
    (@pairs $m:ident; [$($s:ty),*]; $all:tt) => { $( wide_formats!(@inner $m; $s; $all); )* };
    (@inner $m:ident; $s:ty; [$($d:ty),*]) => { $( check_requantize::<$s, $d>(&$m); )* };
}

/// Verifies: NUM-027, NUM-028, NUM-029
#[test]
fn wide_formats_match_the_reference_in_property_tests() {
    let w = RefCell::new(Wide::default());
    wide_formats!(w;
        Fixed<16, 16>, Fixed<1, 31>, Fixed<32, 32>, Fixed<1, 63>, Fixed<64, 0>, Fixed<2, 62>,
        UFixed<32, 32>, UFixed<64, 0>, UFixed<2, 62>, UFixed<0, 64>
    );
    let w = w.into_inner();
    eprintln!("{w:?}");
    // The runner is deterministic, so the number of comparisons is fixed by the formats, the
    // case count and the strategies; a change to any of them changes it.
    assert_eq!(w.t.cases, WIDE_CASES, "wide property tests: case count");
    Bound::load("FIXED-WIDE-PROPTEST-MISMATCHES").check_count(w.t.mismatches);
    Bound::load("FIXED-EXACT-OPS-ERR").check(w.t.exact_err);
    Bound::load("FIXED-TO-F64-EXACT-ERR").check(w.narrow);
    Bound::load("FIXED-TO-F64-DIRECTED-ERR").check(w.directed);
    Bound::load("FIXED-TO-F64-NEAREST-ERR").check(w.nearest);
    // The directed bound is strict.
    assert!(w.directed < 1.0);
}

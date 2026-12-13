// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Test helpers of ferro-fidelity-fixed: the exact rational reference ([`reference`]), the vector
//! reader ([`vectors`]) and the bridge between the typed API and the reference.

#![allow(
    dead_code,
    unreachable_pub,
    clippy::unwrap_used,
    clippy::panic,
    clippy::doc_markdown,
    clippy::needless_pass_by_value,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::nonminimal_bool,
    clippy::manual_assert_eq,
    clippy::semicolon_if_nothing_returned,
    clippy::single_match_else,
    reason = "test helper: each test binary uses a subset"
)]

pub mod reference;
pub mod vectors;

use ferro_fidelity_fixed::{FixedPoint, Rounding};
use reference::{Fmt, Int, Mode};

/// The crate's rounding mode for a reference mode.
pub fn rounding(m: Mode) -> Rounding {
    match m {
        Mode::Floor => Rounding::Floor,
        Mode::TowardZero => Rounding::TowardZero,
        Mode::HalfEven => Rounding::HalfEven,
        Mode::HalfAwayFromZero => Rounding::HalfAwayFromZero,
    }
}

/// The reference format of `T`.
pub fn fmt<T: FixedPoint>() -> Fmt {
    Fmt {
        width: T::WIDTH,
        frac: T::FRAC_BITS,
        signed: T::SIGNED,
    }
}

/// The checked, saturating and wrapping results of the typed API as raw integers.
pub fn raws<T: FixedPoint>(c: Option<T>, s: T, w: T) -> (Option<i128>, i128, i128) {
    (c.map(FixedPoint::to_raw), s.to_raw(), w.to_raw())
}

/// Mismatch counter with a short report of the first few.
#[derive(Default, Debug)]
pub struct Tally {
    pub cases: u64,
    pub mismatches: u64,
    /// Largest |result − exact| in LSBs of an operation that does not round (NUM-028).
    pub exact_err: f64,
}

impl Tally {
    pub fn compare<V: PartialEq + core::fmt::Debug>(
        &mut self,
        got: V,
        want: V,
        what: impl Fn() -> String,
    ) {
        self.cases += 1;
        if got != want {
            if self.mismatches < 10 {
                eprintln!("mismatch: {}: got {got:?}, reference {want:?}", what());
            }
            self.mismatches += 1;
        }
    }

    /// Record an in-range result of an exact operation: `got` and `exact` in LSBs.
    pub fn exact(&mut self, got: Int, exact: Int) {
        let e = got.sub(exact).abs().approx();
        if e > self.exact_err {
            self.exact_err = e;
        }
    }
}

/// The reference's three results for the exact integer `v` in `T`'s format.
pub fn place<T: FixedPoint>(v: Int) -> (Option<i128>, i128, i128) {
    reference::place(fmt::<T>(), v)
}

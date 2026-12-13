// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Fixed-point arithmetic (layer L0, ADR-0007, DEP-012).
//!
//! **Formats.** [`Fixed<I, F>`] is a signed two's-complement Q format of `W = I + F` bits, `I`
//! integer bits *including the sign bit* and `F` fractional bits: its values are `r · 2^-F` for
//! the integers `-2^(W-1) ≤ r ≤ 2^(W-1) - 1`. [`UFixed<I, F>`] is the unsigned Q format of
//! `W = I + F` bits: `r · 2^-F` for `0 ≤ r ≤ 2^W - 1`. Signed formats need `I ≥ 1` (the sign
//! bit) and `W ≤ 64`, unsigned ones `1 ≤ W ≤ 64`; any other pair fails to compile when used. The
//! raw integer is stored in an `i64` or `u64`, and products are formed exactly in 128 bits. One
//! LSB, [`FixedPoint::EPSILON`], is `2^-F` (absolute, the same everywhere in the range).
//!
//! Worked example, Q15 = `Fixed<1, 15>`: 16 bits, 1 sign bit and 15 fractional bits; raw
//! integers `-32768 ..= 32767`; values from `MIN = -1` to `MAX = 1 - 2^-15 = 0.999969482421875`
//! in steps of `EPSILON = 2^-15`. Its unsigned counterpart `UFixed<0, 16>` spans `[0, 1 - 2^-16]`.
//! The one-bit signed format `Fixed<1, 0>` holds exactly `{-1, 0}`.
//!
//! **Its own trait.** Both types implement [`FixedPoint`], which is sealed, and neither
//! implements `ferro_fidelity_real::Real` nor depends on that crate: a floating-point algorithm
//! cannot run on fixed-point values by accident (ADR-0007). There are no operator overloads:
//! every operation that can overflow says how in its name.
//!
//! **Rounding** ([`Rounding`]) is defined exactly. For an exact rational result `x` and a target
//! LSB `q = 2^-F`, the result is `q · R(x / q)` with `R` one of
//!
//! | Mode | `R(t)` | error `R(t) - t`, in LSBs |
//! |---|---|---|
//! | [`Rounding::Floor`] | `⌊t⌋` (toward −∞) | in `(-1, 0]` |
//! | [`Rounding::TowardZero`] | `⌊t⌋` for `t ≥ 0`, `⌈t⌉` for `t < 0` | `|e| < 1`, sign opposite to `t` |
//! | [`Rounding::HalfEven`] | nearest integer, ties to the even one | `|e| ≤ 1/2` |
//! | [`Rounding::HalfAwayFromZero`] | nearest integer, ties away from zero | `|e| ≤ 1/2` |
//!
//! Every operation forms its exact result first (sums, differences and products are exact in
//! 128 bits; a quotient is rounded from its exact numerator and denominator), rounds once, and
//! then applies its overflow rule. So when no overflow occurs the error is that of one rounding:
//! zero LSB for [`checked_add`](FixedPoint::checked_add), `checked_sub`, `checked_neg`,
//! [`widening_mul`](FixedPoint::widening_mul) and conversions from integers, and the bound of the
//! table for multiplication, division, requantization and conversion from `f64` (NUM-027).
//!
//! **Overflow** is explicit (NUM-028): `checked_*` returns `None`, `saturating_*` clamps to
//! [`FixedPoint::MIN`] or [`FixedPoint::MAX`] (the error is then unbounded in LSBs, as the
//! method says), `wrapping_*` returns the value congruent to the rounded result modulo `2^W`
//! LSBs. Division has no wrapping form: by zero, [`FixedPoint::checked_div`] gives `None` and
//! [`FixedPoint::saturating_div`] gives `MAX`, `MIN` or zero by the sign of the dividend.
//! Nothing panics and nothing allocates.
//!
//! **Floating point.** [`FixedPoint::to_f64`] rounds the exact value once to binary64 with the
//! given mode (every format value is in the normal range, so the error is below one ulp, or at
//! most half an ulp for the two nearest modes, and is zero whenever `W ≤ 53`);
//! [`FixedPoint::checked_from_f64`] and [`FixedPoint::saturating_from_f64`] round the exact value
//! of a binary64 number to the format with the caller's mode (NUM-029); only after that rounding
//! does the saturating form apply the special-value and clamping rule of Rust's float-to-integer
//! `as` cast (NaN to zero, +∞ to `MAX`, −∞ to `MIN`, out of range to the nearer end), without
//! adopting that cast's truncation.
//!
//! ```
//! use ferro_fidelity_fixed::{Fixed, FixedPoint, Rounding, UFixed};
//!
//! type Q15 = Fixed<1, 15>;
//! assert_eq!((Q15::WIDTH, Q15::MIN.to_raw(), Q15::MAX.to_raw()), (16, -(1 << 15), (1 << 15) - 1));
//! assert_eq!(Q15::EPSILON.to_f64(Rounding::HalfEven), 2f64.powi(-15));
//! let a = Q15::checked_from_f64(0.75, Rounding::HalfEven).unwrap();
//! let b = Q15::checked_from_f64(-0.5, Rounding::HalfEven).unwrap();
//! // -0.375 is exact in Q1.15.
//! let p = a.checked_mul(b, Rounding::HalfEven).unwrap();
//! assert_eq!(p.to_f64(Rounding::HalfEven), -0.375);
//! // -1 is representable, +1 is not.
//! assert_eq!(Q15::MIN.checked_neg(), None);
//! assert_eq!(Q15::MIN.saturating_neg(), Q15::MAX);
//! assert_eq!(Q15::MIN.wrapping_neg(), Q15::MIN);
//! // The exact product of two formats, then rounded once into a third.
//! let w = a.widening_mul(UFixed::<8, 8>::from_raw(0x0180).unwrap()); // 0.75 · 1.5
//! assert_eq!(w.frac_bits(), 23);
//! let r: Fixed<2, 6> = w.checked_requantize(Rounding::Floor).unwrap();
//! assert_eq!(r.to_raw(), 72); // 1.125 · 2^6
//! ```

#![no_std]

// No `extern crate std`: integer arithmetic needs nothing from it. The `std` and `libm` features
// exist so that the L0 build commands of DEP-003 apply to this crate; neither changes a result.

mod exact;
mod types;

pub use types::{Fixed, UFixed, WideProduct};

/// A rounding mode, defined exactly against rational arithmetic (see the crate documentation):
/// the result for an exact value `t` (in LSBs of the target) is the integer `R(t)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Rounding {
    /// Toward negative infinity: `R(t) = ⌊t⌋` (truncation of two's-complement bits).
    Floor,
    /// Toward zero: `R(t) = sign(t) · ⌊|t|⌋` (truncation of the magnitude).
    TowardZero,
    /// To nearest; a tie goes to the even integer.
    HalfEven,
    /// To nearest; a tie goes away from zero.
    HalfAwayFromZero,
}

impl Rounding {
    /// Every mode, in declaration order.
    pub const ALL: [Self; 4] = [
        Self::Floor,
        Self::TowardZero,
        Self::HalfEven,
        Self::HalfAwayFromZero,
    ];
}

pub(crate) mod sealed {
    /// Seals [`crate::FixedPoint`]: only the types of this crate implement it.
    pub trait Sealed: Copy {
        /// `(width, frac, signed)` of the format.
        const SHAPE: (u32, u32, bool);
        /// The raw integer.
        fn raw_i128(self) -> i128;
        /// The value with raw integer `raw`, which the caller has checked is in range.
        fn from_raw_i128_in_range(raw: i128) -> Self;
    }
}

use crate::exact::{Exact, Fit, Format};
use ::core::fmt::Debug;
use ::core::hash::Hash;

/// A fixed-point Q format: the common interface of [`Fixed`] and [`UFixed`] (sealed).
///
/// Every method is exact up to one stated rounding (NUM-027) and handles overflow as its name
/// says (NUM-028). Raw integers are exchanged as `i128`, which holds every raw integer of every
/// format, signed or unsigned.
pub trait FixedPoint: sealed::Sealed + Debug + Default + Eq + Ord + Hash {
    /// Integer bits `I` (for a signed format, including the sign bit).
    const INT_BITS: u32;
    /// Fractional bits `F`: one LSB is `2^-F`.
    const FRAC_BITS: u32;
    /// Total width `W = I + F`, in `1..=64` (`I ≥ 1` for a signed format).
    const WIDTH: u32;
    /// Whether the format is two's-complement signed.
    const SIGNED: bool;
    /// The smallest value.
    const MIN: Self;
    /// The largest value.
    const MAX: Self;
    /// Zero.
    const ZERO: Self;
    /// One LSB, `2^-F`: the absolute spacing of the format's values (zero for `Fixed<1, 0>`,
    /// whose range `{-1, 0}` does not contain it).
    const EPSILON: Self;

    /// The raw integer `r` of the value `r · 2^-F`.
    #[must_use]
    fn to_raw(self) -> i128 {
        self.raw_i128()
    }

    /// The value `raw · 2^-F`, or `None` when `raw` is outside the format's range.
    #[must_use]
    fn from_raw(raw: i128) -> Option<Self> {
        checked(fit::<Self>(Exact::from_i128(raw)))
    }

    /// The value `raw · 2^-F`, clamped to the format's range.
    #[must_use]
    fn saturating_from_raw(raw: i128) -> Self {
        saturating(fit::<Self>(Exact::from_i128(raw)))
    }

    /// The value whose raw integer is congruent to `raw` modulo `2^W` (the low `W` bits).
    #[must_use]
    fn wrapping_from_raw(raw: i128) -> Self {
        wrapping(fit::<Self>(Exact::from_i128(raw)))
    }

    /// The integer `n`, exactly, or `None` when it is out of range.
    #[must_use]
    fn checked_from_int(n: i128) -> Option<Self> {
        checked(fit::<Self>(from_int::<Self>(n)))
    }

    /// The integer `n`, clamped to the format's range.
    #[must_use]
    fn saturating_from_int(n: i128) -> Self {
        saturating(fit::<Self>(from_int::<Self>(n)))
    }

    /// The integer `n` modulo `2^I` (its raw integer `n · 2^F` modulo `2^W`).
    #[must_use]
    fn wrapping_from_int(n: i128) -> Self {
        wrapping(fit::<Self>(from_int::<Self>(n)))
    }

    /// The value rounded to an integer with `mode` (never overflows an `i128`).
    #[must_use]
    fn round_to_int(self, mode: Rounding) -> i128 {
        let r = Exact::from_i128(self.raw_i128());
        let q = exact::shr_round(r.neg, r.mag, Self::FRAC_BITS, mode);
        // q ≤ 2^64, exact in i128.
        let q = i128::try_from(q).unwrap_or(i128::MAX);
        if r.neg { -q } else { q }
    }

    /// `self + rhs`, exact, or `None` on overflow.
    #[must_use]
    fn checked_add(self, rhs: Self) -> Option<Self> {
        checked(fit::<Self>(Exact::from_i128(
            self.raw_i128() + rhs.raw_i128(),
        )))
    }

    /// `self + rhs`, exact, clamped to the range on overflow.
    #[must_use]
    fn saturating_add(self, rhs: Self) -> Self {
        saturating(fit::<Self>(Exact::from_i128(
            self.raw_i128() + rhs.raw_i128(),
        )))
    }

    /// `self + rhs` modulo `2^W` LSBs.
    #[must_use]
    fn wrapping_add(self, rhs: Self) -> Self {
        wrapping(fit::<Self>(Exact::from_i128(
            self.raw_i128() + rhs.raw_i128(),
        )))
    }

    /// `self - rhs`, exact, or `None` on overflow.
    #[must_use]
    fn checked_sub(self, rhs: Self) -> Option<Self> {
        checked(fit::<Self>(Exact::from_i128(
            self.raw_i128() - rhs.raw_i128(),
        )))
    }

    /// `self - rhs`, exact, clamped to the range on overflow.
    #[must_use]
    fn saturating_sub(self, rhs: Self) -> Self {
        saturating(fit::<Self>(Exact::from_i128(
            self.raw_i128() - rhs.raw_i128(),
        )))
    }

    /// `self - rhs` modulo `2^W` LSBs.
    #[must_use]
    fn wrapping_sub(self, rhs: Self) -> Self {
        wrapping(fit::<Self>(Exact::from_i128(
            self.raw_i128() - rhs.raw_i128(),
        )))
    }

    /// `-self`, exact, or `None` on overflow (`MIN` of a signed format; any non-zero value of
    /// an unsigned one).
    #[must_use]
    fn checked_neg(self) -> Option<Self> {
        checked(fit::<Self>(Exact::from_i128(-self.raw_i128())))
    }

    /// `-self`, clamped to the range (`MAX` for a signed `MIN`, zero for an unsigned format).
    #[must_use]
    fn saturating_neg(self) -> Self {
        saturating(fit::<Self>(Exact::from_i128(-self.raw_i128())))
    }

    /// `-self` modulo `2^W` LSBs.
    #[must_use]
    fn wrapping_neg(self) -> Self {
        wrapping(fit::<Self>(Exact::from_i128(-self.raw_i128())))
    }

    /// The exact product `self · rhs` of any two formats, with `F + F'` fractional bits.
    #[must_use]
    fn widening_mul<R: FixedPoint>(self, rhs: R) -> WideProduct {
        WideProduct::of(
            self.raw_i128(),
            Self::FRAC_BITS,
            rhs.raw_i128(),
            R::FRAC_BITS,
        )
    }

    /// `self · rhs` rounded once with `mode`, or `None` on overflow.
    #[must_use]
    fn checked_mul(self, rhs: Self, mode: Rounding) -> Option<Self> {
        self.widening_mul(rhs).checked_requantize(mode)
    }

    /// `self · rhs` rounded once with `mode`, clamped to the range on overflow.
    #[must_use]
    fn saturating_mul(self, rhs: Self, mode: Rounding) -> Self {
        self.widening_mul(rhs).saturating_requantize(mode)
    }

    /// `self · rhs` rounded once with `mode`, then modulo `2^W` LSBs.
    #[must_use]
    fn wrapping_mul(self, rhs: Self, mode: Rounding) -> Self {
        self.widening_mul(rhs).wrapping_requantize(mode)
    }

    /// `self / rhs` rounded once with `mode`, or `None` on overflow or when `rhs` is zero.
    #[must_use]
    fn checked_div(self, rhs: Self, mode: Rounding) -> Option<Self> {
        div_fit::<Self>(self, rhs, mode).and_then(checked)
    }

    /// `self / rhs` rounded once with `mode`, clamped to the range on overflow. Division by
    /// zero follows the registered convention: `MAX` for a positive dividend, `MIN` for a
    /// negative one and zero for zero (NUM-028). There is no wrapping division: a quotient by
    /// zero has no value modulo `2^W`.
    #[must_use]
    fn saturating_div(self, rhs: Self, mode: Rounding) -> Self {
        match div_fit::<Self>(self, rhs, mode) {
            Some(f) => saturating(f),
            None => match self.raw_i128().cmp(&0) {
                ::core::cmp::Ordering::Greater => Self::MAX,
                ::core::cmp::Ordering::Less => Self::MIN,
                ::core::cmp::Ordering::Equal => Self::ZERO,
            },
        }
    }

    /// `self` rounded once into the format `T` with `mode`, or `None` on overflow.
    #[must_use]
    fn checked_requantize<T: FixedPoint>(self, mode: Rounding) -> Option<T> {
        checked(requantize::<Self, T>(self, mode))
    }

    /// `self` rounded once into the format `T` with `mode`, clamped to `T`'s range.
    #[must_use]
    fn saturating_requantize<T: FixedPoint>(self, mode: Rounding) -> T {
        saturating(requantize::<Self, T>(self, mode))
    }

    /// `self` rounded once into the format `T` with `mode`, then modulo `2^W` LSBs of `T`.
    #[must_use]
    fn wrapping_requantize<T: FixedPoint>(self, mode: Rounding) -> T {
        wrapping(requantize::<Self, T>(self, mode))
    }

    /// The exact value of `x` rounded once with `mode`, or `None` when `x` is NaN, infinite or
    /// out of range after rounding.
    #[must_use]
    fn checked_from_f64(x: f64, mode: Rounding) -> Option<Self> {
        exact::from_f64(x, Self::FRAC_BITS, mode)
            .ok()
            .map(fit::<Self>)
            .and_then(checked)
    }

    /// The exact value of `x` rounded once with `mode`, then clamped to the range; NaN gives
    /// zero, +∞ `MAX` and −∞ `MIN` (the special-value and clamping rule of Rust's
    /// float-to-integer `as` cast, applied after the caller's rounding).
    #[must_use]
    fn saturating_from_f64(x: f64, mode: Rounding) -> Self {
        match exact::from_f64(x, Self::FRAC_BITS, mode) {
            Ok(e) => saturating(fit::<Self>(e)),
            Err(Some(true)) => Self::MAX,
            Err(Some(false)) => Self::MIN,
            Err(None) => Self::ZERO,
        }
    }

    /// The value rounded once to binary64 with `mode`: exact when `W ≤ 53`, otherwise within one
    /// ulp (half an ulp for the nearest modes) of the exact value.
    #[must_use]
    fn to_f64(self, mode: Rounding) -> f64 {
        let r = Exact::from_i128(self.raw_i128());
        exact::to_f64(r.neg, r.mag, Self::FRAC_BITS, mode)
    }
}

/// The run-time format of `T`.
const fn format<T: FixedPoint>() -> Format {
    let (width, frac, signed) = T::SHAPE;
    Format {
        width,
        frac,
        signed,
    }
}

fn fit<T: FixedPoint>(e: Exact) -> Fit {
    exact::fit(format::<T>(), e)
}

fn checked<T: FixedPoint>(f: Fit) -> Option<T> {
    match f {
        Fit::InRange(r) => Some(T::from_raw_i128_in_range(r)),
        Fit::Overflow { .. } => None,
    }
}

fn saturating<T: FixedPoint>(f: Fit) -> T {
    match f {
        Fit::InRange(r) => T::from_raw_i128_in_range(r),
        Fit::Overflow { positive: true, .. } => T::MAX,
        Fit::Overflow {
            positive: false, ..
        } => T::MIN,
    }
}

fn wrapping<T: FixedPoint>(f: Fit) -> T {
    match f {
        Fit::InRange(r) | Fit::Overflow { wrapped: r, .. } => T::from_raw_i128_in_range(r),
    }
}

fn from_int<T: FixedPoint>(n: i128) -> Exact {
    exact::shl(n < 0, n.unsigned_abs(), T::FRAC_BITS)
}

fn requantize<S: FixedPoint, T: FixedPoint>(x: S, mode: Rounding) -> Fit {
    let r = Exact::from_i128(x.raw_i128());
    fit::<T>(exact::rescale(
        r.neg,
        r.mag,
        S::FRAC_BITS,
        T::FRAC_BITS,
        mode,
    ))
}

/// The rounded quotient placed in `T`, or `None` for a zero divisor. With `a`, `b` the raw
/// integers, `(a 2^-F) / (b 2^-F) = (a 2^F / b) 2^-F`; `|a| 2^F < 2^(W+F) ≤ 2^128`.
fn div_fit<T: FixedPoint>(a: T, b: T, mode: Rounding) -> Option<Fit> {
    let (a, b) = (
        Exact::from_i128(a.raw_i128()),
        Exact::from_i128(b.raw_i128()),
    );
    if b.mag == 0 {
        return None;
    }
    let n = exact::shl(false, a.mag, T::FRAC_BITS);
    let neg = a.neg != b.neg;
    let q = exact::div_round(neg, n.mag, b.mag, mode);
    Some(fit::<T>(Exact::from_parts(neg, q)))
}

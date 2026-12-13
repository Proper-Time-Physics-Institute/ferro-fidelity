// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The format types [`Fixed`] and [`UFixed`] and the exact product [`WideProduct`].

use crate::exact::{self, Exact, Fit, Format};
use crate::sealed::Sealed;
use crate::{FixedPoint, Rounding};

/// A signed Q format: `I ≥ 1` integer bits including the sign bit, `F` fractional bits,
/// `I + F ≤ 64`; values `r · 2^-F` for `-2^(I+F-1) ≤ r ≤ 2^(I+F-1) - 1`. `Fixed<1, 15>` (Q15) is
/// 16 bits wide and spans `[-1, 1 - 2^-15]`; `Fixed<1, 0>` holds exactly `{-1, 0}`.
///
/// `I = 0` leaves no room for the sign bit and fails to compile:
///
/// ```compile_fail,E0080
/// use ferro_fidelity_fixed::{Fixed, FixedPoint};
/// let _ = Fixed::<0, 8>::MAX;
/// ```
///
/// So do its zero and its default value, and a width above 64:
///
/// ```compile_fail,E0080
/// use ferro_fidelity_fixed::{Fixed, FixedPoint};
/// let _ = Fixed::<0, 8>::ZERO;
/// ```
///
/// ```compile_fail,E0080
/// use ferro_fidelity_fixed::Fixed;
/// let _ = Fixed::<0, 8>::default();
/// ```
///
/// ```compile_fail,E0080
/// use ferro_fidelity_fixed::Fixed;
/// let _ = Fixed::<70, 0>::default();
/// ```
///
/// ```
/// use ferro_fidelity_fixed::{Fixed, FixedPoint};
/// assert_eq!((Fixed::<1, 0>::MIN.to_raw(), Fixed::<1, 0>::MAX.to_raw()), (-1, 0));
/// ```
///
/// Ordering, equality and hashing are those of the value. All arithmetic is in
/// [`FixedPoint`]; there are no operator overloads. A pair `(I, F)` outside the allowed range
/// fails to compile when the type is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fixed<const I: u32, const F: u32> {
    raw: i64,
}

/// An unsigned Q format: `I` integer bits, `F` fractional bits, `1 ≤ I + F ≤ 64`; values
/// `r · 2^-F` for `0 ≤ r ≤ 2^(I+F) - 1`.
///
/// Ordering, equality and hashing are those of the value. All arithmetic is in
/// [`FixedPoint`]; there are no operator overloads. `I + F = 0` fails to compile when the type
/// is used, including through its zero and its default value:
///
/// ```compile_fail,E0080
/// use ferro_fidelity_fixed::{FixedPoint, UFixed};
/// let _ = UFixed::<0, 0>::ZERO;
/// ```
///
/// ```compile_fail,E0080
/// use ferro_fidelity_fixed::UFixed;
/// let _ = UFixed::<0, 0>::default();
/// ```
///
/// ```compile_fail,E0080
/// use ferro_fidelity_fixed::{FixedPoint, UFixed};
/// let _ = UFixed::<0, 0>::MIN;
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UFixed<const I: u32, const F: u32> {
    raw: u64,
}

/// The width `I + F` of a signed format: fails compilation unless `I ≥ 1` (room for the sign
/// bit) and `I + F ≤ 64` (a post-monomorphization error, raised when the type is used).
const fn signed_width(i: u32, f: u32) -> u32 {
    assert!(
        i >= 1 && i <= 64 && f <= 63 && i + f <= 64,
        "a signed Q format needs I >= 1 (the sign bit) and I + F <= 64"
    );
    i + f
}

/// The width `I + F` of an unsigned format: fails compilation unless `1 ≤ I + F ≤ 64`.
const fn unsigned_width(i: u32, f: u32) -> u32 {
    assert!(
        i <= 64 && f <= 64 && i + f >= 1 && i + f <= 64,
        "an unsigned Q format needs 1 <= I + F <= 64"
    );
    i + f
}

impl<const I: u32, const F: u32> Sealed for Fixed<I, F> {
    const SHAPE: (u32, u32, bool) = (signed_width(I, F), F, true);

    fn raw_i128(self) -> i128 {
        // Reading SHAPE forces the format check on every path through a value.
        let _: (u32, u32, bool) = Self::SHAPE;
        i128::from(self.raw)
    }

    fn from_raw_i128_in_range(raw: i128) -> Self {
        // In range by the caller's check, so the conversion cannot fail.
        debug_assert!(
            i64::try_from(raw).is_ok(),
            "raw value out of the storage range"
        );
        Self {
            raw: i64::try_from(raw).unwrap_or(0),
        }
    }
}

impl<const I: u32, const F: u32> FixedPoint for Fixed<I, F> {
    const INT_BITS: u32 = I;
    const FRAC_BITS: u32 = F;
    const WIDTH: u32 = signed_width(I, F);
    const SIGNED: bool = true;
    const MIN: Self = Self {
        raw: i64::MIN >> (64 - Self::WIDTH),
    };
    const MAX: Self = Self {
        raw: i64::MAX >> (64 - Self::WIDTH),
    };
    // Reading WIDTH forces the format check, as MIN, MAX and EPSILON do.
    const ZERO: Self = {
        let _: u32 = Self::WIDTH;
        Self { raw: 0 }
    };
    // 2^-F is representable unless W = 1 (Fixed<1, 0> holds only -1 and 0).
    const EPSILON: Self = Self {
        raw: if Self::WIDTH == 1 { 0 } else { 1 },
    };
}

impl<const I: u32, const F: u32> Sealed for UFixed<I, F> {
    const SHAPE: (u32, u32, bool) = (unsigned_width(I, F), F, false);

    fn raw_i128(self) -> i128 {
        // Reading SHAPE forces the format check on every path through a value.
        let _: (u32, u32, bool) = Self::SHAPE;
        i128::from(self.raw)
    }

    fn from_raw_i128_in_range(raw: i128) -> Self {
        // In range by the caller's check, so the conversion cannot fail.
        debug_assert!(
            u64::try_from(raw).is_ok(),
            "raw value out of the storage range"
        );
        Self {
            raw: u64::try_from(raw).unwrap_or(0),
        }
    }
}

impl<const I: u32, const F: u32> FixedPoint for UFixed<I, F> {
    const INT_BITS: u32 = I;
    const FRAC_BITS: u32 = F;
    const WIDTH: u32 = unsigned_width(I, F);
    const SIGNED: bool = false;
    // Every constant reads WIDTH, which forces the format check.
    const MIN: Self = {
        let _: u32 = Self::WIDTH;
        Self { raw: 0 }
    };
    const MAX: Self = Self {
        raw: u64::MAX >> (64 - Self::WIDTH),
    };
    const ZERO: Self = {
        let _: u32 = Self::WIDTH;
        Self { raw: 0 }
    };
    const EPSILON: Self = {
        let _: u32 = Self::WIDTH;
        Self { raw: 1 }
    };
}

/// The zero of the format (a format outside the allowed range fails to compile).
impl<const I: u32, const F: u32> Default for Fixed<I, F> {
    fn default() -> Self {
        <Self as FixedPoint>::ZERO
    }
}

/// The zero of the format (a format outside the allowed range fails to compile).
impl<const I: u32, const F: u32> Default for UFixed<I, F> {
    fn default() -> Self {
        <Self as FixedPoint>::ZERO
    }
}

/// The exact product of two fixed-point values: `(-1)^neg · magnitude · 2^-frac_bits`, with
/// `magnitude < 2^128` and `frac_bits ≤ 128` (the sum of the factors' fractional bits).
///
/// Returned by [`FixedPoint::widening_mul`]; round it into any format with the `*_requantize`
/// methods, or to binary64 with [`WideProduct::to_f64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WideProduct {
    neg: bool,
    magnitude: u128,
    frac_bits: u32,
}

impl WideProduct {
    /// The product of the raw integers `a` and `b` with `fa` and `fb` fractional bits. Each
    /// magnitude is below 2⁶⁴, so the product's is below 2¹²⁸.
    pub(crate) fn of(a: i128, fa: u32, b: i128, fb: u32) -> Self {
        let magnitude = a.unsigned_abs() * b.unsigned_abs();
        Self {
            neg: (a < 0) != (b < 0) && magnitude != 0,
            magnitude,
            frac_bits: fa + fb,
        }
    }

    /// Whether the product is negative (zero is not).
    #[must_use]
    pub const fn is_negative(&self) -> bool {
        self.neg
    }

    /// The magnitude of the product in units of `2^-frac_bits`.
    #[must_use]
    pub const fn magnitude(&self) -> u128 {
        self.magnitude
    }

    /// The fractional bits of the product: the sum of the factors' fractional bits.
    #[must_use]
    pub const fn frac_bits(&self) -> u32 {
        self.frac_bits
    }

    /// The signed raw integer of the product in units of `2^-frac_bits`, when it fits an `i128`
    /// (always, unless both factors are unsigned with more than 63 bits between them).
    #[must_use]
    pub fn to_i128(&self) -> Option<i128> {
        let m = i128::try_from(self.magnitude).ok()?;
        Some(if self.neg { -m } else { m })
    }

    fn fit<T: FixedPoint>(&self, mode: Rounding) -> Fit {
        let (width, frac, signed) = T::SHAPE;
        let e: Exact = exact::rescale(self.neg, self.magnitude, self.frac_bits, frac, mode);
        exact::fit(
            Format {
                width,
                frac,
                signed,
            },
            e,
        )
    }

    /// The product rounded once into `T` with `mode`, or `None` on overflow.
    #[must_use]
    pub fn checked_requantize<T: FixedPoint>(&self, mode: Rounding) -> Option<T> {
        match self.fit::<T>(mode) {
            Fit::InRange(r) => Some(T::from_raw_i128_in_range(r)),
            Fit::Overflow { .. } => None,
        }
    }

    /// The product rounded once into `T` with `mode`, clamped to `T`'s range.
    #[must_use]
    pub fn saturating_requantize<T: FixedPoint>(&self, mode: Rounding) -> T {
        match self.fit::<T>(mode) {
            Fit::InRange(r) => T::from_raw_i128_in_range(r),
            Fit::Overflow { positive: true, .. } => T::MAX,
            Fit::Overflow {
                positive: false, ..
            } => T::MIN,
        }
    }

    /// The product rounded once into `T` with `mode`, then modulo `2^W` LSBs of `T`.
    #[must_use]
    pub fn wrapping_requantize<T: FixedPoint>(&self, mode: Rounding) -> T {
        match self.fit::<T>(mode) {
            Fit::InRange(r) | Fit::Overflow { wrapped: r, .. } => T::from_raw_i128_in_range(r),
        }
    }

    /// The product rounded once to binary64 with `mode` (within one ulp, half an ulp for the
    /// nearest modes; exact when the magnitude has at most 53 significant bits).
    #[must_use]
    pub const fn to_f64(&self, mode: Rounding) -> f64 {
        exact::to_f64(self.neg, self.magnitude, self.frac_bits, mode)
    }
}

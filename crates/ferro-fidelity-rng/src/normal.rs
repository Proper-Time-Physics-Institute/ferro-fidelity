// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Normal variates by Box–Muller (ADR-0016, F1, as amended at 9.1 and 9.2).
//!
//! `u₁ ∈ (0, 1]` from the first word (two in double-double and f128), `u₂ ∈ [0, 1)` from the next;
//! `r = √(−2 ln u₁)`, `(z₁, z₂) = (r cos 2πu₂, r sin 2πu₂)`. The angle is reduced exactly in
//! integers to an octant `q` and `θ = (π/4)·φ`, `φ ∈ [0, 1]`; `φ = 0` gives `(sin, cos) = (0, 1)`
//! exactly, `φ = 1` (an odd multiple of `π/4`) the registered `√½` for both (F-2), otherwise
//! `sin_cos` of `θ = π_DD × (φ/4)` in double-double, converted once to the backend. `u₁ = 1` takes
//! `ln u₁ = +0` without calling `ln` (F-3); in double-double `u₁ = 1 − v`, `0 < v < 2^-60`, takes
//! `ln u₁ = −(v + v²/2)` with `v²/2` exact from the integer `m²` (F-1).

use crate::uniform::{
    Interval, Width, dyadic, exact_f64, fast_two_sum, low64, pow2_neg, uniform_numerator, width,
};
use crate::{RngError, Stream};
use ferro_fidelity_real::{DoubleDouble, Real};

/// `√½` rounded to nearest binary64 (row RNG-SQRT-HALF-HI, `0x1.6a09e667f3bcdp-1`).
const SQRT_HALF_HI: u64 = 0x3fe6_a09e_667f_3bcd;
/// The rest of `√½` rounded to nearest binary64 (row RNG-SQRT-HALF-LO, `-0x1.bdd3413b26456p-55`).
const SQRT_HALF_LO: u64 = 0xbc8b_dd34_13b2_6456;

/// `(sin, cos)` of the full angle from `(s, c)` of the reduced argument, by the exact symmetries
/// of octant `q` (`OCTANT_MAP` of the 9.1 model).
fn unfold<T: Real>(q: u32, s: T, c: T) -> (T, T) {
    match q % 8 {
        0 => (s, c),
        1 => (c, s),
        2 => (c, -s),
        3 => (s, -c),
        4 => (-s, -c),
        5 => (-c, -s),
        6 => (-c, s),
        _ => (-s, c),
    }
}

/// The octant `q` and the numerator of `φ = num·2^-k` (`k = e − 3`) of `2πu₂`, `u₂ = j·2^-e`:
/// `2πu₂ = (π/4)(q + f)`, `φ = f` for even `q` and `1 − f` for odd `q`.
fn octant(j: u128, e: u32) -> (u32, u128, u32) {
    let k = e - 3;
    let q = u32::try_from(j >> k).unwrap_or(0);
    let p = j & ((1_u128 << k) - 1);
    let num = if q % 2 == 0 { p } else { (1_u128 << k) - p };
    (q, num, k)
}

/// `(sin, cos)` of `2πu₂`, `u₂ = j·2^-106` (`j < 2^106`), in double-double.
fn sin_cos_dd(j: u128) -> (DoubleDouble, DoubleDouble) {
    let (q, num, k) = octant(j, 106);
    let (s, c) = if num == 0 {
        (DoubleDouble::ZERO, DoubleDouble::ONE)
    } else if num == 1_u128 << k {
        let h =
            DoubleDouble::from_parts(f64::from_bits(SQRT_HALF_HI), f64::from_bits(SQRT_HALF_LO));
        (h, h)
    } else {
        // θ = π_DD × (φ/4), φ/4 = num·2^-(k+2) exact in double-double (num ≤ 2^103).
        let quarter: DoubleDouble = dyadic(Width::W106, num, k + 2);
        Real::sin_cos(DoubleDouble::PI * quarter)
    };
    unfold(q, s, c)
}

/// `(sin, cos)` of `2πu₂`, `u₂ = j·2^-113`, in a backend of at least 113 bits (f128; no stated
/// bound, ADR-0016 Scope).
fn sin_cos_wide<T: Real>(j: u128) -> (T, T) {
    let (q, num, k) = octant(j, 113);
    let (s, c) = if num == 0 {
        (T::ZERO, T::ONE)
    } else if num == 1_u128 << k {
        let h = T::HALF.sqrt();
        (h, h)
    } else {
        let quarter: T = dyadic(Width::W113, num, k + 2);
        (T::PI * quarter).sin_cos()
    };
    unfold(q, s, c)
}

/// A double-double rounded once to the backend.
fn to_t<T: Real>(v: DoubleDouble) -> T {
    let (h, l) = v.to_parts();
    T::from_parts(h, l)
}

/// `ln u₁` in double-double for `u₁ = k₁·2^-106 ∈ (0, 1]` (ADR-0016 amendment at 9.2, F-1, F-3).
fn ln_dd<T: Real>(k1: u128, u1: T) -> T {
    let m = (1_u128 << 106) - k1;
    if m == 0 {
        return T::ZERO;
    }
    if m >= 1 << 46 {
        return u1.ln();
    }
    // v = m·2^-106 < 2^-60, exact; v²/2 = m²·2^-213 from the integer m² < 2^92, split into its
    // leading 53 bits and the rest (each exact) and renormalised by `Fast2Sum`; one addition.
    let v = exact_f64(low64(m)) * pow2_neg(106);
    let sq = m * m;
    let len = 128 - sq.leading_zeros();
    let shift = len.saturating_sub(53);
    let hi = exact_f64(low64(sq >> shift)) * pow2_neg(213 - shift);
    let rest = exact_f64(low64(sq & ((1_u128 << shift) - 1))) * pow2_neg(213);
    let (h, l) = fast_two_sum(hi, rest);
    -(T::from_f64(v) + T::from_parts(h, l))
}

/// The pair `(z₁, z₂)` of `words`: f64 takes two words, double-double and f128 four; extra words
/// are ignored (ADR-0016, F1; word order of the amendment at 9.2).
///
/// # Errors
/// [`RngError::WordsShort`] if `words` has fewer words than the backend takes.
pub fn normal_from_words<T: Real>(words: &[u64]) -> Result<(T, T), RngError> {
    let w = width::<T>();
    let n = w.words();
    let first = words.get(..n).ok_or(RngError::WordsShort)?;
    let second = words.get(n..2 * n).ok_or(RngError::WordsShort)?;
    let e = w.bits();
    let (k1, _) = uniform_numerator(e, Interval::OpenClosed, first)?;
    let (j2, _) = uniform_numerator(e, Interval::ClosedOpen, second)?;
    let u1: T = dyadic(w, k1, e);
    let ln = match w {
        Width::W106 => ln_dd(k1, u1),
        Width::W53 | Width::W113 => {
            if k1 == 1_u128 << e {
                T::ZERO
            } else {
                u1.ln()
            }
        }
    };
    let r = (ln * T::from_f64(-2.0)).sqrt();
    let (s, c): (T, T) = match w {
        Width::W53 => {
            let (s, c) = sin_cos_dd(j2 << 53);
            (to_t(s), to_t(c))
        }
        Width::W106 => {
            let (s, c) = sin_cos_dd(j2);
            (to_t(s), to_t(c))
        }
        Width::W113 => sin_cos_wide(j2),
    };
    Ok((r * c, r * s))
}

/// The next normal pair of the stream: [`normal_from_words`] of its next two (f64) or four
/// (double-double, f128) words. Two independent standard normal variates.
pub fn normal_pair<T: Real>(stream: &mut Stream) -> (T, T) {
    let n = 2 * width::<T>().words();
    let mut words = [0_u64; 4];
    stream.fill_u64(words.get_mut(..n).unwrap_or_default());
    normal_from_words(&words).unwrap_or((T::ZERO, T::ZERO))
}

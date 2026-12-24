// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Exact uniform conversions (ADR-0016, D1, as amended 2026-12-23).

use crate::{RngError, Stream};
use ferro_fidelity_real::Real;

/// The interval of a uniform variate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Interval {
    /// `[0, 1)`.
    ClosedOpen,
    /// `(0, 1]`.
    OpenClosed,
    /// `(0, 1)`: one bit fewer, odd numerators (ADR-0016, R1).
    Open,
}

/// The conversion a backend uses, chosen by its machine epsilon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Width {
    /// 53 bits from one word (f64, and any backend with `EPSILON ≥ 2^-52`).
    W53,
    /// 106 bits from two words, the double-double `Fast2Sum` pair (`EPSILON = 2^-104`).
    W106,
    /// 113 bits from two words, split 64 + 49 (f128, `EPSILON ≤ 2^-112`).
    W113,
}

/// `2^-k` for `0 ≤ k ≤ 1022`, exact.
pub(crate) fn pow2_neg(k: u32) -> f64 {
    // The binary64 exponent field of 2^-k is 1023 − k.
    f64::from_bits(u64::from(1023 - k.min(1022)) << 52)
}

/// The conversion width of backend `T`.
pub(crate) fn width<T: Real>() -> Width {
    let eps = T::EPSILON.to_f64();
    if eps.to_bits() == pow2_neg(104).to_bits() {
        Width::W106
    } else if eps <= pow2_neg(112) {
        Width::W113
    } else {
        Width::W53
    }
}

impl Width {
    /// Significand bits of the conversion.
    pub(crate) const fn bits(self) -> u32 {
        match self {
            Self::W53 => 53,
            Self::W106 => 106,
            Self::W113 => 113,
        }
    }

    /// Stream words one uniform takes.
    pub(crate) const fn words(self) -> usize {
        match self {
            Self::W53 => 1,
            Self::W106 | Self::W113 => 2,
        }
    }
}

/// The numerator `N` and exponent `E` of the uniform `N·2^-E` of `words` for a conversion of
/// `bits` = 53, 106 or 113 significand bits (ADR-0016, D1 as amended at 9.2): `[0, 1)` and `(0, 1]`
/// draw `bits` bits, `(0, 1)` one bit fewer with an odd numerator. 53 bits take one word, 106 the
/// top 53 bits of each of two words, 113 all of the first word and the top 49 of the second.
///
/// Exposed for the uniform table rows of `tests/vectors/rng.toml` (every backend, f128 included,
/// on any toolchain); not part of the supported API.
///
/// # Errors
/// [`RngError::WordsShort`] if `words` has fewer words than the conversion takes (one for 53 bits,
/// two otherwise), [`RngError::Unsupported`] for another `bits`.
#[doc(hidden)]
pub fn uniform_numerator(
    bits: u32,
    interval: Interval,
    words: &[u64],
) -> Result<(u128, u32), RngError> {
    let (top, drop) = match bits {
        53 => {
            let w0 = u128::from(*words.first().ok_or(RngError::WordsShort)?);
            (w0 >> 11, w0 >> 12)
        }
        106 | 113 => {
            let [w0, w1] = match words {
                [a, b, ..] => [u128::from(*a), u128::from(*b)],
                _ => return Err(RngError::WordsShort),
            };
            if bits == 106 {
                ((w0 >> 11) << 53 | w1 >> 11, (w0 >> 11) << 52 | w1 >> 12)
            } else {
                (w0 << 49 | w1 >> 15, w0 << 48 | w1 >> 16)
            }
        }
        _ => return Err(RngError::Unsupported),
    };
    let n = match interval {
        Interval::ClosedOpen => top,
        Interval::OpenClosed => top + 1,
        Interval::Open => 2 * drop + 1,
    };
    Ok((n, bits))
}

/// An integer below `2^53` as binary64, exactly.
#[allow(
    clippy::cast_precision_loss,
    reason = "every caller passes an integer below 2^53, which binary64 holds exactly"
)]
pub(crate) fn exact_f64(x: u64) -> f64 {
    x as f64
}

/// The low 64 bits of a `u128` (the caller has masked or shifted it below `2^64`).
#[allow(
    clippy::cast_possible_truncation,
    reason = "callers pass values already below 2^64 (masked or shifted)"
)]
pub(crate) const fn low64(x: u128) -> u64 {
    x as u64
}

/// `Fast2Sum` `(s, t)`, `s = RN(x + y)`, `t = x + y − s` exactly, for `|x| ≥ |y|` or `x = 0`.
pub(crate) fn fast_two_sum(x: f64, y: f64) -> (f64, f64) {
    let s = x + y;
    let t = y - (s - x);
    (s, t)
}

/// The exact value `n·2^-e` in backend `T`, for `n < 2^114` and `e ≤ 1000`: as one binary64 for
/// 53 bits, the `Fast2Sum` pair of the top and the low 53 bits for 106, and the exact sum of three
/// binary64 chunks for more (exact in a backend of at least 113 bits).
pub(crate) fn dyadic<T: Real>(w: Width, n: u128, e: u32) -> T {
    match w {
        Width::W53 => T::from_f64(exact_f64(low64(n)) * pow2_neg(e)),
        Width::W106 => {
            let x = exact_f64(low64(n >> 53)) * pow2_neg(e - 53);
            let y = exact_f64(low64(n & ((1 << 53) - 1))) * pow2_neg(e);
            let (s, t) = fast_two_sum(x, y);
            T::from_parts(s, t)
        }
        Width::W113 => {
            let hi = T::from_f64(exact_f64(low64(n >> 76)) * pow2_neg(e - 76));
            let mid = T::from_f64(exact_f64(low64((n >> 38) & ((1 << 38) - 1))) * pow2_neg(e - 38));
            let lo = T::from_f64(exact_f64(low64(n & ((1 << 38) - 1))) * pow2_neg(e));
            hi + mid + lo
        }
    }
}

/// The uniform of `words` in `interval` (ADR-0016, D1): an exact dyadic rational, every value of
/// the interval equally likely. f64 takes one word, double-double and f128 two; extra words are
/// ignored.
///
/// # Errors
/// [`RngError::WordsShort`] if `words` has fewer words than the backend takes.
pub fn uniform_from_words<T: Real>(interval: Interval, words: &[u64]) -> Result<T, RngError> {
    let w = width::<T>();
    let (n, e) = uniform_numerator(w.bits(), interval, words)?;
    Ok(dyadic(w, n, e))
}

/// The next uniform of the stream in `interval`: [`uniform_from_words`] of the stream's next one
/// (f64) or two (double-double, f128) words.
pub fn uniform_in<T: Real>(stream: &mut Stream, interval: Interval) -> T {
    let w = width::<T>();
    let mut words = [0_u64; 2];
    let take = words.get_mut(..w.words()).unwrap_or_default();
    stream.fill_u64(take);
    let (n, e) = match uniform_numerator(w.bits(), interval, &words) {
        Ok(v) => v,
        Err(_) => (0, w.bits()),
    };
    dyadic(w, n, e)
}

/// The next uniform of the stream on `[0, 1)`.
pub fn uniform<T: Real>(stream: &mut Stream) -> T {
    uniform_in(stream, Interval::ClosedOpen)
}

/// The next uniform of the stream on `(0, 1]`.
pub fn uniform_open_closed<T: Real>(stream: &mut Stream) -> T {
    uniform_in(stream, Interval::OpenClosed)
}

/// The next uniform of the stream on `(0, 1)`.
pub fn uniform_open<T: Real>(stream: &mut Stream) -> T {
    uniform_in(stream, Interval::Open)
}

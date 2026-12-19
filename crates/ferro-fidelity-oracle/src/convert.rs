// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Exact conversion from binary64 into astro-float, and the oracle's own conversion back to
//! binary64, rounded once to nearest with ties to even (ADR-0014, B1; cross-checked against exact
//! rational arithmetic, NUM-038).

use astro_float::{BigFloat, INF_NEG, INF_POS, NAN, Sign, WORD_BIT_SIZE, Word};

/// binary64: 52 fraction bits, exponent bias 1023 (IEEE 754-2019, 3.4).
const FRACTION_BITS: u32 = 52;
/// The exponent of the smallest subnormal, 2⁻¹⁰⁷⁴.
const SUBNORMAL_EXP: i64 = -1074;
/// The smallest normal exponent: binary64 normals are at least 2⁻¹⁰²².
const MIN_NORMAL_EXP: i64 = -1022;
/// Every finite binary64 number is below 2¹⁰²⁴.
const OVERFLOW_EXP: i64 = 1024;
/// The significand width, 53 bits.
const SIGNIFICAND: i64 = 53;

/// The exact value of a binary64 number as an astro-float number: NaN for NaN, ±∞ for ±∞, and
/// otherwise the same value, exactly, subnormals included. The result has a precision of 64 bits,
/// which holds every binary64 significand.
///
/// Unlike `BigFloat::from_f64`, which does not convert every subnormal exactly, it builds the
/// number from the significand and the exponent of `x` (cross-checked, NUM-038).
#[must_use]
pub fn exact_f64(x: f64) -> BigFloat {
    if x.is_nan() {
        return NAN;
    }
    if x.is_infinite() {
        return if x > 0.0 { INF_POS } else { INF_NEG };
    }
    let bits = x.to_bits();
    let sign = if bits >> 63 == 1 {
        Sign::Neg
    } else {
        Sign::Pos
    };
    let biased = (bits >> FRACTION_BITS) & 0x7ff;
    let fraction = bits & ((1_u64 << FRACTION_BITS) - 1);
    // x = m · 2^q.
    let (m, q) = if biased == 0 {
        (fraction, SUBNORMAL_EXP)
    } else {
        (
            fraction | (1_u64 << FRACTION_BITS),
            i64::from(u16::try_from(biased).unwrap_or(0)) - 1075,
        )
    };
    let words = words_of(m);
    // `from_words` reads the words as the mantissa 0.m₁m₂… of `words.len() · WORD_BIT_SIZE` bits,
    // times 2^e: the value m · 2^(e − 64).
    let e = i32::try_from(q + 64).unwrap_or(0);
    let mut b = BigFloat::from_words(&words, Sign::Pos, e);
    if sign == Sign::Neg && !b.is_zero() {
        b.inv_sign();
    }
    b
}

/// The 64-bit significand as astro-float words, least significant first.
fn words_of(m: u64) -> Vec<Word> {
    let per = 64 / WORD_BIT_SIZE;
    (0..per)
        .map(|i| {
            let shift = u32::try_from(i * WORD_BIT_SIZE).unwrap_or(0);
            let part = m.checked_shr(shift).unwrap_or(0);
            Word::try_from(part & word_mask()).unwrap_or(0)
        })
        .collect()
}

fn word_mask() -> u64 {
    u32::try_from(WORD_BIT_SIZE)
        .ok()
        .and_then(|w| 1_u64.checked_shl(w))
        .map_or(u64::MAX, |p| p - 1)
}

/// `x` rounded once to the nearest binary64, ties to even: NaN for NaN, ±∞ for ±∞ and for a
/// finite value that rounds beyond `f64::MAX`, ±0 for a value that rounds below half the smallest
/// subnormal. Equal to [`to_f64_nearest_scaled`] with a shift of 0.
#[must_use]
pub fn to_f64_nearest(x: &BigFloat) -> f64 {
    to_f64_nearest_scaled(x, 0)
}

/// `x · 2^shift` rounded once to the nearest binary64, ties to even (the scaling is exact, so
/// there is one rounding in all). This is the conversion behind every f64 and double-double
/// measure (ADR-0014, B1). It reads astro-float's mantissa words directly and keeps every bit
/// below the rounding position for the sticky bit, so it never rounds twice. Subnormal results
/// are rounded at the subnormal spacing. The exponent arithmetic saturates, so no shift panics.
#[must_use]
pub fn to_f64_nearest_scaled(x: &BigFloat, shift: i64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_inf_pos() {
        return f64::INFINITY;
    }
    if x.is_inf_neg() {
        return f64::NEG_INFINITY;
    }
    let Some((words, _, sign, e, _)) = x.as_raw_parts() else {
        return f64::NAN;
    };
    let magnitude = round_magnitude(words, i64::from(e), shift);
    if sign == Sign::Neg {
        -magnitude
    } else {
        magnitude
    }
}

/// Bit `i` of the integer whose words (least significant first) are `words`.
fn bit(words: &[Word], i: u64) -> bool {
    let w = u64::try_from(WORD_BIT_SIZE).unwrap_or(64);
    let (index, offset) = (i / w, i % w);
    usize::try_from(index)
        .ok()
        .and_then(|k| words.get(k))
        .is_some_and(|word| (word_u64(*word) >> offset) & 1 == 1)
}

/// A word as a `u64` (the same type on 64-bit targets, a widening on 32-bit ones).
#[allow(
    clippy::useless_conversion,
    reason = "astro-float's Word is u64 on 64-bit targets and u32 on 32-bit ones"
)]
fn word_u64(w: Word) -> u64 {
    u64::from(w)
}

/// The bit length of the integer whose words are `words` (0 for zero).
fn bit_length(words: &[Word]) -> u64 {
    let w = u64::try_from(WORD_BIT_SIZE).unwrap_or(64);
    for (k, word) in words.iter().enumerate().rev() {
        if *word != 0 {
            let base = u64::try_from(k).unwrap_or(0) * w;
            return base + w - u64::from(word.leading_zeros());
        }
    }
    0
}

/// The magnitude of the mantissa `words` read as `0.m × 2^e`, times `2^shift`, rounded to nearest
/// binary64 with ties to even.
fn round_magnitude(words: &[Word], e: i64, shift: i64) -> f64 {
    let h = bit_length(words);
    if h == 0 {
        return 0.0;
    }
    let total = u64::try_from(words.len())
        .unwrap_or(0)
        .saturating_mul(u64::try_from(WORD_BIT_SIZE).unwrap_or(64));
    let total = i64::try_from(total).unwrap_or(i64::MAX);
    let hi = i64::try_from(h).unwrap_or(i64::MAX);
    // The integer M of the words has value M · 2^(e − total); with the shift, M · 2^e0.
    let e0 = e.saturating_sub(total).saturating_add(shift);
    // The leading bit has weight 2^t.
    let t = e0.saturating_add(hi - 1);
    if t >= OVERFLOW_EXP {
        return f64::INFINITY;
    }
    // Bits kept: 53 in the normal range, fewer below it.
    let p = if t >= MIN_NORMAL_EXP {
        SIGNIFICAND
    } else {
        t.saturating_add(1 - SUBNORMAL_EXP)
    };
    if p < 0 {
        return 0.0;
    }
    // K: the top p bits of M (or M shifted up when it has fewer than p bits).
    let dropped = hi - p;
    let mut k: u64 = 0;
    let (mut half, mut sticky) = (false, false);
    if dropped <= 0 {
        for i in (0..h).rev() {
            k = (k << 1) | u64::from(bit(words, i));
        }
        k <<= u32::try_from(-dropped).unwrap_or(0);
    } else {
        let d = u64::try_from(dropped).unwrap_or(0);
        for i in (d..h).rev() {
            k = (k << 1) | u64::from(bit(words, i));
        }
        half = bit(words, d - 1);
        sticky = (0..d - 1).any(|i| bit(words, i));
    }
    if half && (sticky || k & 1 == 1) {
        k += 1;
    }
    if p < SIGNIFICAND {
        // Subnormal (or zero): the value is k · 2^-1074.
        return f64::from_bits(k);
    }
    // Normal: the value is k · 2^(t − 52), k in [2^52, 2^53].
    let mut q = t - (SIGNIFICAND - 1);
    if k == 1_u64 << SIGNIFICAND {
        k >>= 1;
        q += 1;
    }
    let biased = q + i64::from(FRACTION_BITS) + 1023;
    if biased >= 0x7ff {
        return f64::INFINITY;
    }
    let biased = u64::try_from(biased).unwrap_or(0);
    f64::from_bits((biased << FRACTION_BITS) | (k & ((1_u64 << FRACTION_BITS) - 1)))
}

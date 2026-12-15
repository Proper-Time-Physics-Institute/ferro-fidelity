// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Test helpers of ferro-fidelity-oracle: the vector reader ([`vectors`]), the oracle's copy of
//! the exact 320-bit reference ([`exact`], the same file as the library's `src/exact.rs`, through
//! `#[path]`), and exact dyadic numbers `m · 2^e` on it, with their exact conversions to and from
//! astro-float. The conversions read and write astro-float's mantissa words directly, so they do
//! not rely on any astro-float arithmetic (NUM-038).

#![allow(
    dead_code,
    unreachable_pub,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    reason = "test helper: each test binary uses a subset"
)]

#[path = "../../src/exact.rs"]
pub mod exact;
pub mod vectors;

use core::cmp::Ordering;

use astro_float::{BigFloat, Sign, WORD_BIT_SIZE, Word};
use exact::Int;

/// Bits of the limbs of [`Int`].
const LIMB: u32 = 64; // lint: allow-literal(the limb width of the 320-bit reference)

/// An exact dyadic number `m · 2^e` (any sign of `m`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dy {
    pub m: Int,
    pub e: i64,
}

/// The five 64-bit limbs of a non-negative `x < 2^320`, least significant first.
pub fn limbs(x: Int) -> [u64; 5] {
    let mut out = [0_u64; 5];
    let mut rest = x;
    for limb in &mut out {
        let (q, r) = Int::div_euclid(rest, Int::pow2(LIMB));
        *limb = u64::try_from(r.to_i128().unwrap()).unwrap();
        rest = q;
    }
    out
}

/// The integer of little-endian 64-bit limbs (at most five).
pub fn from_limbs(ls: &[u64]) -> Int {
    assert!(ls.len() <= 5, "at most 320 bits");
    let mut x = Int::ZERO;
    for (i, &l) in ls.iter().enumerate() {
        x = x.add(Int::from_u128(u128::from(l)).shl(LIMB * u32::try_from(i).unwrap()));
    }
    x
}

/// astro-float words as little-endian 64-bit limbs.
pub fn words_to_u64(words: &[Word]) -> Vec<u64> {
    let per = 64 / WORD_BIT_SIZE; // lint: allow-literal(bits of a u64)
    words
        .chunks(per)
        .map(|c| {
            c.iter().enumerate().fold(0_u64, |acc, (i, &w)| {
                #[allow(clippy::useless_conversion, reason = "Word is u32 on 32-bit targets")]
                let w = u64::from(w);
                acc | (w << (i * WORD_BIT_SIZE))
            })
        })
        .collect()
}

/// Little-endian 64-bit limbs as astro-float words.
pub fn u64_to_words(ls: &[u64]) -> Vec<Word> {
    let per = 64 / WORD_BIT_SIZE; // lint: allow-literal(bits of a u64)
    let mask = 1_u64
        .checked_shl(u32::try_from(WORD_BIT_SIZE).unwrap())
        .map_or(u64::MAX, |p| p - 1);
    ls.iter()
        .flat_map(|&l| {
            (0..per).map(move |i| Word::try_from((l >> (i * WORD_BIT_SIZE)) & mask).unwrap())
        })
        .collect()
}

/// The bit length of `x ≥ 0` (0 for zero; at most 318 bits).
pub fn bit_length(x: Int) -> u32 {
    assert!(!x.is_neg());
    let mut n = 0;
    while n < 318 && x.cmp(Int::pow2(n)) != Ordering::Less {
        // lint: allow-literal(the largest power of two below the sign bit of 320-bit integers)
        n += 1;
    }
    n
}

impl Dy {
    pub fn new(m: Int, e: i64) -> Self {
        Self { m, e }.norm()
    }

    pub fn int(m: i128, e: i64) -> Self {
        Self::new(Int::from_i128(m), e)
    }

    pub fn zero() -> Self {
        Self { m: Int::ZERO, e: 0 }
    }

    /// Strip factors of two from `m` (zero has `e = 0`).
    pub fn norm(self) -> Self {
        if self.m.is_zero() {
            return Self::zero();
        }
        let (mut m, mut e) = (self.m, self.e);
        loop {
            let (q, r) = Int::div_euclid(m, Int::pow2(1));
            if !r.is_zero() {
                return Self { m, e };
            }
            m = q;
            e += 1;
        }
    }

    /// The exact value of a finite binary64 number (the reference's `f64_parts`).
    pub fn from_f64(x: f64) -> Self {
        assert!(x.is_finite());
        let (m, e) = exact::f64_parts(x);
        Self::int(m, i64::from(e))
    }

    pub fn neg(self) -> Self {
        Self {
            m: self.m.neg(),
            e: self.e,
        }
    }

    pub fn abs(self) -> Self {
        Self {
            m: self.m.abs(),
            e: self.e,
        }
    }

    pub fn is_zero(self) -> bool {
        self.m.is_zero()
    }

    /// `self · 2^k`.
    pub fn scale(self, k: i64) -> Self {
        if self.is_zero() {
            self
        } else {
            Self {
                m: self.m,
                e: self.e + k,
            }
        }
    }

    /// The two significands aligned to the smaller exponent, or `None` when that needs more than
    /// 316 bits.
    fn align(self, o: Self) -> Option<(Int, Int, i64)> {
        if self.is_zero() {
            return Some((Int::ZERO, o.m, o.e));
        }
        if o.is_zero() {
            return Some((self.m, Int::ZERO, self.e));
        }
        let e = self.e.min(o.e);
        let (sa, sb) = (self.e - e, o.e - e);
        let fits = |m: Int, s: i64| i64::from(bit_length(m.abs())) + s <= 316; // lint: allow-literal(headroom of the 320-bit integers)
        if !fits(self.m, sa) || !fits(o.m, sb) {
            return None;
        }
        Some((
            self.m.shl(u32::try_from(sa).unwrap()),
            o.m.shl(u32::try_from(sb).unwrap()),
            e,
        ))
    }

    /// The exact sum, or `None` when it does not fit.
    pub fn add(self, o: Self) -> Option<Self> {
        let (a, b, e) = self.align(o)?;
        Some(Self::new(a.add(b), e))
    }

    /// The exact product, or `None` when it does not fit.
    pub fn mul(self, o: Self) -> Option<Self> {
        let bits = bit_length(self.m.abs()) + bit_length(o.m.abs());
        (bits <= 316).then(|| Self::new(self.m.mul(o.m), self.e + o.e)) // lint: allow-literal(headroom of the 320-bit integers)
    }

    /// Exact comparison, or `None` when the alignment does not fit (then the exponents decide).
    pub fn cmp(self, o: Self) -> Ordering {
        if let Some((a, b, _)) = self.align(o) {
            return a.cmp(b);
        }
        // Far apart: the sign and the larger magnitude decide.
        let (sa, sb) = (self.m.is_neg(), o.m.is_neg());
        if sa != sb {
            return if sa {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        let top = |d: Self| d.e + i64::from(bit_length(d.m.abs()));
        let mag = top(self).cmp(&top(o));
        if sa { mag.reverse() } else { mag }
    }

    /// The exponent `E` with `|self| ∈ [2^(E−1), 2^E)` (astro-float's convention).
    pub fn exponent(self) -> i64 {
        self.e + i64::from(bit_length(self.m.abs()))
    }

    /// The exact astro-float number of this value (from its words; no arithmetic).
    pub fn to_big(self) -> BigFloat {
        if self.is_zero() {
            return BigFloat::from_words(&u64_to_words(&[0]), Sign::Pos, 0);
        }
        let ls = limbs(self.m.abs());
        // from_words reads 0.m × 2^E with m the 320-bit word string: value M · 2^(E − 320).
        let e = i32::try_from(self.e + 320).unwrap(); // lint: allow-literal(bits of the five limbs)
        let sign = if self.m.is_neg() {
            Sign::Neg
        } else {
            Sign::Pos
        };
        BigFloat::from_words(&u64_to_words(&ls), sign, e)
    }

    /// The exact value of a finite astro-float number, or `None` when its significant bits do not
    /// fit in 316 bits.
    pub fn from_big(b: &BigFloat) -> Option<Self> {
        if b.is_zero() {
            return Some(Self::zero());
        }
        let (words, _, sign, e, _) = b.as_raw_parts()?;
        let ls = words_to_u64(words);
        let total = 64 * ls.len(); // lint: allow-literal(bits of a u64)
        let bit = |i: usize| (ls[i / 64] >> (i % 64)) & 1 == 1; // lint: allow-literal(bits of a u64)
        let low = (0..total).find(|&i| bit(i))?;
        let high = (0..total).rev().find(|&i| bit(i))?;
        if high - low >= 316 {
            // lint: allow-literal(headroom of the 320-bit integers)
            return None;
        }
        let mut m = Int::ZERO;
        for i in (low..=high).rev() {
            m = m.shl(1).add(if bit(i) { Int::ONE } else { Int::ZERO });
        }
        let m = if sign == Sign::Neg { m.neg() } else { m };
        Some(Self::new(
            m,
            i64::from(e) - i64::try_from(total).unwrap() + i64::try_from(low).unwrap(),
        ))
    }
}

/// The smallest binary64 normal exponent.
pub const MIN_NORMAL_EXP: i64 = -1022; // lint: allow-literal(binary64 normal range)
/// Every finite binary64 is below 2^OVERFLOW_EXP.
pub const OVERFLOW_EXP: i64 = 1024; // lint: allow-literal(binary64 overflow exponent)
/// The largest binary64 exponent.
pub const MAX_EXP: i64 = 1023; // lint: allow-literal(binary64 exponent range)
/// The exponent of the smallest subnormal.
pub const SUBNORMAL_EXP: i64 = -1074; // lint: allow-literal(binary64 subnormal exponent)

/// 2^k as a binary64 built from its bits, for `−1074 ≤ k ≤ 1023`.
pub fn pow2(k: i64) -> f64 {
    assert!((-1074..=1023).contains(&k), "2^{k} is not a binary64"); // lint: allow-literal(binary64 exponent range)
    if k >= MIN_NORMAL_EXP {
        f64::from_bits(u64::try_from(k + 1023).unwrap() << 52) // lint: allow-literal(binary64 bias and fraction width)
    } else {
        f64::from_bits(1_u64 << (k + 1074)) // lint: allow-literal(binary64 subnormal exponent)
    }
}

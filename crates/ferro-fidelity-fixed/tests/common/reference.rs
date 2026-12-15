// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The reference definitions of ADR-0007 over exact rational arithmetic, independent of the
//! crate's kernels (NUM-027, NUM-028, NUM-029).
//!
//! Integers are [`Int`], a 320-bit two's-complement integer (enough for every intermediate:
//! products of two raw integers are below 2¹²⁸, scaled numerators below 2²⁵⁶). A rational
//! result `n / d` (`d > 0`) is rounded by the textbook definition through the floor: with
//! `q₀ = ⌊n/d⌋` and `ρ = n - q₀ d ∈ [0, d)`, Floor is `q₀`; TowardZero is `q₀ + 1` when `n < 0`
//! and `ρ ≠ 0`, else `q₀`; HalfEven and HalfAwayFromZero compare `2ρ` with `d` and break a tie by
//! the parity of `q₀` or the sign of `n`. The crate's kernels work on sign and magnitude instead;
//! the two must agree everywhere.
//!
//! Used by the integration tests (`tests/common/mod.rs`) and, through `#[path]`, by the unit
//! tests of `src/exact.rs`; it depends on nothing but `core`.
//!
//! **Deliberate duplicate (ADR-0014, D1).** `crates/ferro-fidelity-oracle/src/exact.rs` is a copy
//! of this file below this documentation: the oracle (L3) checks its reference library against it
//! (NUM-038), and this crate (L0) may not depend on the oracle, not even as a dev-dependency
//! (DEP-005). The copy is not a move: this file stays until a later decision. A change to the
//! code of either copy is reviewed against the other and made in both.

#![allow(
    dead_code,
    unreachable_pub,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::needless_range_loop,
    clippy::needless_pass_by_value,
    clippy::too_many_lines,
    clippy::nonminimal_bool,
    clippy::manual_assert_eq,
    clippy::semicolon_if_nothing_returned,
    clippy::single_match_else,
    reason = "test reference: each user takes a subset; limb arithmetic casts by design"
)]

use core::cmp::Ordering;

/// A rounding mode of the reference (mapped from the crate's `Rounding` by each user).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Floor,
    TowardZero,
    HalfEven,
    HalfAwayFromZero,
}

pub const MODES: [Mode; 4] = [
    Mode::Floor,
    Mode::TowardZero,
    Mode::HalfEven,
    Mode::HalfAwayFromZero,
];

const LIMBS: usize = 5;

/// A 320-bit two's-complement integer, little-endian 64-bit limbs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Int([u64; LIMBS]);

impl Int {
    pub const ZERO: Self = Self([0; LIMBS]);
    pub const ONE: Self = Self([1, 0, 0, 0, 0]);

    pub fn from_i128(v: i128) -> Self {
        let fill = if v < 0 { u64::MAX } else { 0 };
        Self([v as u64, (v >> 64) as u64, fill, fill, fill])
    }

    pub fn from_u128(v: u128) -> Self {
        Self([v as u64, (v >> 64) as u64, 0, 0, 0])
    }

    /// The value as an `i128`, when it fits.
    pub fn to_i128(self) -> Option<i128> {
        let low = ((u128::from(self.0[1]) << 64) | u128::from(self.0[0])) as i128;
        (Self::from_i128(low) == self).then_some(low)
    }

    pub fn is_neg(self) -> bool {
        self.0[LIMBS - 1] >> 63 == 1
    }

    pub fn is_zero(self) -> bool {
        self.0 == [0; LIMBS]
    }

    pub fn is_odd(self) -> bool {
        self.0[0] & 1 == 1
    }

    pub fn add(self, o: Self) -> Self {
        let mut r = [0; LIMBS];
        let mut carry = 0_u128;
        for i in 0..LIMBS {
            let s = u128::from(self.0[i]) + u128::from(o.0[i]) + carry;
            r[i] = s as u64;
            carry = s >> 64;
        }
        Self(r)
    }

    pub fn neg(self) -> Self {
        let mut r = [0; LIMBS];
        for i in 0..LIMBS {
            r[i] = !self.0[i];
        }
        Self(r).add(Self::ONE)
    }

    pub fn sub(self, o: Self) -> Self {
        self.add(o.neg())
    }

    pub fn abs(self) -> Self {
        if self.is_neg() { self.neg() } else { self }
    }

    /// The product modulo 2³²⁰ (exact whenever the true product fits).
    pub fn mul(self, o: Self) -> Self {
        let mut r = [0_u64; LIMBS];
        for i in 0..LIMBS {
            let mut carry = 0_u128;
            for j in 0..LIMBS - i {
                let t = u128::from(r[i + j]) + u128::from(self.0[i]) * u128::from(o.0[j]) + carry;
                r[i + j] = t as u64;
                carry = t >> 64;
            }
        }
        Self(r)
    }

    /// `self · 2^k` (modulo 2³²⁰), `k < 320`.
    pub fn shl(self, k: u32) -> Self {
        let (w, b) = ((k / 64) as usize, k % 64);
        let mut r = [0_u64; LIMBS];
        for i in (w..LIMBS).rev() {
            let lo = self.0[i - w];
            let below = if b > 0 && i > w {
                self.0[i - w - 1] >> (64 - b)
            } else {
                0
            };
            r[i] = (lo << b) | below;
        }
        Self(r)
    }

    /// 2^k.
    pub fn pow2(k: u32) -> Self {
        Self::ONE.shl(k)
    }

    pub fn cmp(self, o: Self) -> Ordering {
        match (self.is_neg(), o.is_neg()) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            _ => self.0.iter().rev().cmp(o.0.iter().rev()),
        }
    }

    /// An approximation of the value (for reporting measured errors only).
    pub fn approx(self) -> f64 {
        let a = self.abs();
        let two64 = f64::from_bits(0x43f0_0000_0000_0000); // 2^64, the limb radix
        let mut v = 0.0;
        for limb in a.0.iter().rev() {
            v *= two64;
            v += *limb as f64;
        }
        if self.is_neg() { -v } else { v }
    }

    /// Unsigned long division of non-negative `n` by positive `d`: `(⌊n/d⌋, n mod d)`.
    fn divmod_nonneg(n: Self, d: Self) -> (Self, Self) {
        if let (Some(a), Some(b)) = (n.to_i128(), d.to_i128()) {
            return (Self::from_i128(a / b), Self::from_i128(a % b));
        }
        let mut q = Self::ZERO;
        let mut r = Self::ZERO;
        for bit in (0..(64 * LIMBS as u32 - 1)).rev() {
            r = r.shl(1);
            r.0[0] |= (n.0[(bit / 64) as usize] >> (bit % 64)) & 1;
            if r.cmp(d) != Ordering::Less {
                r = r.sub(d);
                q.0[(bit / 64) as usize] |= 1 << (bit % 64);
            }
        }
        (q, r)
    }

    /// Euclidean division by positive `d`: `(⌊n/d⌋, n - d⌊n/d⌋)`, remainder in `[0, d)`.
    pub fn div_euclid(n: Self, d: Self) -> (Self, Self) {
        assert!(!d.is_neg() && !d.is_zero(), "divisor must be positive");
        if !n.is_neg() {
            return Self::divmod_nonneg(n, d);
        }
        let (q, r) = Self::divmod_nonneg(n.neg(), d);
        if r.is_zero() {
            (q.neg(), r)
        } else {
            (q.neg().sub(Self::ONE), d.sub(r))
        }
    }
}

/// `R(n / d)` for `d > 0`, by the definitions of the module documentation.
pub fn round_div(n: Int, d: Int, mode: Mode) -> Int {
    let (q0, rho) = Int::div_euclid(n, d);
    let twice = rho.shl(1);
    let up = match mode {
        Mode::Floor => false,
        Mode::TowardZero => n.is_neg() && !rho.is_zero(),
        Mode::HalfEven => match twice.cmp(d) {
            Ordering::Less => false,
            Ordering::Greater => true,
            Ordering::Equal => q0.is_odd(),
        },
        Mode::HalfAwayFromZero => match twice.cmp(d) {
            Ordering::Less => false,
            Ordering::Greater => true,
            Ordering::Equal => !n.is_neg(),
        },
    };
    if up { q0.add(Int::ONE) } else { q0 }
}

/// `R(n · 2^(from - to))`: the integer `n` in LSBs `2^-from` rescaled to LSBs `2^-to`.
pub fn rescale(n: Int, from: u32, to: u32, mode: Mode) -> Int {
    if to >= from {
        n.shl(to - from)
    } else {
        round_div(n, Int::pow2(from - to), mode)
    }
}

/// A Q format of the reference: width, fractional bits, signedness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fmt {
    pub width: u32,
    pub frac: u32,
    pub signed: bool,
}

impl Fmt {
    pub fn min(self) -> Int {
        if self.signed {
            Int::pow2(self.width - 1).neg()
        } else {
            Int::ZERO
        }
    }

    pub fn max(self) -> Int {
        if self.signed {
            Int::pow2(self.width - 1).sub(Int::ONE)
        } else {
            Int::pow2(self.width).sub(Int::ONE)
        }
    }

    /// Every format with total width at most `max_width`, signed and unsigned, every split.
    pub fn all_up_to(max_width: u32) -> impl Iterator<Item = Self> {
        (1..=max_width).flat_map(|width| {
            (0..=width).flat_map(move |frac| {
                [true, false]
                    .into_iter()
                    .map(move |signed| Self { width, frac, signed })
                    // a signed format keeps at least one integer bit, the sign bit
                    .filter(|f| !f.signed || f.frac < f.width)
            })
        })
    }

    /// Every raw integer of the format, as `i128` (small formats only).
    pub fn raws(self) -> impl Iterator<Item = i128> {
        let lo = self.min().to_i128().unwrap_or(0);
        let hi = self.max().to_i128().unwrap_or(0);
        lo..=hi
    }
}

/// The three overflow behaviours applied to the exact integer `v` (in LSBs of `fmt`):
/// `(checked, saturating, wrapping)`.
pub fn place(fmt: Fmt, v: Int) -> (Option<i128>, i128, i128) {
    let (min, max) = (fmt.min(), fmt.max());
    let checked = if v.cmp(min) == Ordering::Less || v.cmp(max) == Ordering::Greater {
        None
    } else {
        v.to_i128()
    };
    let saturating = if v.cmp(min) == Ordering::Less {
        min
    } else if v.cmp(max) == Ordering::Greater {
        max
    } else {
        v
    };
    // (v - min) mod 2^W + min.
    let (_, m) = Int::div_euclid(v.sub(min), Int::pow2(fmt.width));
    let wrapping = m.add(min);
    (
        checked,
        saturating.to_i128().unwrap_or(0),
        wrapping.to_i128().unwrap_or(0),
    )
}

/// The exact value of a finite binary64 number as `(m, e)` with `x = m · 2^e`.
pub fn f64_parts(x: f64) -> (i128, i32) {
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let fraction = i128::from(bits & ((1_u64 << 52) - 1));
    // binary64 encoding (IEEE 754-2019 section 3.4): exponent bias 1023, 52 fraction bits.
    let (m, e) = if biased == 0 {
        (fraction, -1074) // lint: allow-literal(binary64 subnormal exponent, encoding constant)
    } else {
        (fraction | (1 << 52), biased - 1075) // lint: allow-literal(binary64 bias + 52, encoding constant)
    };
    (if bits >> 63 == 1 { -m } else { m }, e)
}

/// `R(x · 2^frac)` for a finite `x`, or `None` when `|x · 2^frac| ≥ 2^137` (out of every format;
/// its sign is that of `x`).
pub fn from_f64(x: f64, frac: u32, mode: Mode) -> Option<Int> {
    let (m, e) = f64_parts(x);
    let k = e + frac as i32;
    if k > 136 {
        return if m == 0 { Some(Int::ZERO) } else { None };
    }
    if k >= 0 {
        return Some(Int::from_i128(m).shl(k as u32));
    }
    if -k > 300 {
        // |x 2^frac| < 2^53 2^-300: below a half LSB, never a tie.
        return Some(round_div(Int::from_i128(m.signum()), Int::pow2(2), mode));
    }
    Some(round_div(Int::from_i128(m), Int::pow2((-k) as u32), mode))
}

/// When the binary64 number `y` is the correct rounding of the exact value `raw · 2^-frac`
/// (`|raw| < 2^128`, `frac ≤ 128`) with `mode`, its error in ulps (`|y - v|` over the gap between
/// the two binary64 neighbours of `v`; 0 when `y = v`); `None` when it is not. `y` is correct when
/// it equals the value, or the value lies strictly between `y` and its neighbour on the other side
/// and `y` is the one `mode` selects.
pub fn f64_rounding_error(y: f64, raw: Int, frac: u32, mode: Mode) -> Option<f64> {
    if raw.is_zero() {
        return (y.to_bits() == 0).then_some(0.0);
    }
    if !y.is_finite() || y == 0.0 {
        return None;
    }
    // Scale by 2^(frac + 181): every neighbour of a value of at least 2^-frac / 2 in magnitude has
    // an ulp of at least 2^(-frac-53), so all three are integers below 2^319.
    let k = frac as i32 + 181;
    let scaled = |z: f64| -> Option<Int> {
        let (m, e) = f64_parts(z);
        let s = e + k;
        (0..=265)
            .contains(&s)
            .then(|| Int::from_i128(m).shl(s as u32))
    };
    let v = raw.shl(181);
    let (ys, up, down) = (scaled(y)?, scaled(next_up(y))?, scaled(next_down(y))?);
    let (lo, hi) = match ys.cmp(v) {
        Ordering::Equal => return Some(0.0),
        Ordering::Less => (ys, up),
        Ordering::Greater => (down, ys),
    };
    if !(lo.cmp(v) == Ordering::Less && v.cmp(hi) == Ordering::Less) {
        return None;
    }
    let y_is_lo = ys == lo;
    let err = ys.sub(v).abs().approx() / hi.sub(lo).approx();
    let correct = match mode {
        Mode::Floor => y_is_lo,
        Mode::TowardZero => y_is_lo != v.is_neg(),
        Mode::HalfEven | Mode::HalfAwayFromZero => match v.sub(lo).cmp(hi.sub(v)) {
            Ordering::Less => y_is_lo,
            Ordering::Greater => !y_is_lo,
            Ordering::Equal => {
                if mode == Mode::HalfEven {
                    f64_parts(y).0 & 1 == 0
                } else {
                    let other = if y_is_lo { hi } else { lo };
                    ys.abs().cmp(other.abs()) == Ordering::Greater
                }
            }
        },
    };
    correct.then_some(err)
}

pub fn next_up(y: f64) -> f64 {
    if y == 0.0 {
        return f64::from_bits(1);
    }
    let b = y.to_bits();
    f64::from_bits(if y > 0.0 { b + 1 } else { b - 1 })
}

pub fn next_down(y: f64) -> f64 {
    -next_up(-y)
}

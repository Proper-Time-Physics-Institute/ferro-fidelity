// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The plan: twiddles, chirps and `B` (ADR-0015, "Chirp generation", "Twiddle factors", "Plan
//! contents"; amendment of 2026-12-22, F-1, F-3, F-4).

use crate::transform::{bluestein, radix2, scale_inverse};
use crate::{FftError, lengths, plan_len, work_len};
use ferro_fidelity_real::{DoubleDouble, Real};

/// `√½` rounded to nearest binary64 (row FFT-SQRT-HALF-HI, `0x1.6a09e667f3bcdp-1`).
const SQRT_HALF_HI: u64 = 0x3fe6_a09e_667f_3bcd;
/// The rest of `√½` rounded to nearest binary64 (row FFT-SQRT-HALF-LO, `-0x1.bdd3413b26456p-55`).
const SQRT_HALF_LO: u64 = 0xbc8b_dd34_13b2_6456;

/// An exact conversion of an integer below `2^53` to binary64.
#[allow(
    clippy::cast_precision_loss,
    reason = "every caller passes an integer below 2^53, which binary64 holds exactly"
)]
fn exact_f64(x: u64) -> f64 {
    x as f64
}

/// `2^-k` for `k ≤ 62`, exact.
fn pow2_neg(k: u32) -> f64 {
    1.0 / exact_f64(1_u64 << k)
}

/// `e^(−iφ)`, `φ = (π/4)·s/den`, as double-double `(cos φ, −sin φ)` (ADR-0015, Chirp generation).
///
/// The octant `q = ⌊s/den⌋` and `p′` (`p` for even `q`, `den − p` for odd `q`) reduce the angle
/// exactly to `θ = (π/4)·p′/den ∈ [0, π/4]`. `p′ = 0` gives `(0, 1)` exactly (F-1) and
/// `p′ = den` the correctly rounded `√½` for both (F-3); otherwise `θ = π_DD × (p′/(4·den))`, a
/// double-double division of exact integers and a product, and `sin_cos(θ)`.
pub(crate) fn unit_dd(s: u64, den: u64) -> (DoubleDouble, DoubleDouble) {
    let q = s / den;
    let p = s % den;
    let pp = if q % 2 == 0 { p } else { den - p };
    // The p′ = 0 branch is defensive: `sin_cos(π_DD·0)` already gives exactly (+0, 1), so removing
    // it changes no result (an equivalent mutant, review of #95); it states F-1 in the code.
    let (st, ct) = if pp == 0 {
        (DoubleDouble::ZERO, DoubleDouble::ONE)
    } else if pp == den {
        let h =
            DoubleDouble::from_parts(f64::from_bits(SQRT_HALF_HI), f64::from_bits(SQRT_HALF_LO));
        (h, h)
    } else {
        let quo =
            DoubleDouble::from_f64(exact_f64(pp)) / DoubleDouble::from_f64(exact_f64(4 * den));
        let theta = DoubleDouble::PI * quo;
        Real::sin_cos(theta)
    };
    // (cos φ, sin φ) from (sin θ, cos θ) by the exact symmetries of octant q.
    let (c, sn) = match q % 8 {
        0 => (ct, st),
        1 => (st, ct),
        2 => (-st, ct),
        3 => (-ct, st),
        4 => (-ct, -st),
        5 => (-st, -ct),
        6 => (st, -ct),
        _ => (ct, -st),
    };
    (c, -sn)
}

/// A double-double rounded to the backend (`from_parts`: once for f64, exact for double-double).
pub(crate) fn to_t<T: Real>(v: DoubleDouble) -> T {
    let (h, l) = v.to_parts();
    T::from_parts(h, l)
}

/// The twiddle `ω_L^k = e^(−2πik/L)` of a power-of-two length `L` (`k < L/2`).
fn twiddle_dd(k: usize, len: usize) -> (DoubleDouble, DoubleDouble) {
    unit_dd(8 * k as u64, len as u64)
}

/// The chirp `cⱼ = e^(−πi j²/n)`: `r = j² mod 2n` exactly in `u64`, `φ = (π/4)·4r/n`.
fn chirp_dd(j: usize, n: usize) -> (DoubleDouble, DoubleDouble) {
    let (j, n) = (j as u64, n as u64);
    let r = (j * j) % (2 * n);
    unit_dd(4 * r, n)
}

/// A built transform plan for one length `n` (ADR-0015; API-010).
///
/// The plan slice it borrows holds, in order:
///
/// * radix-2 (`n = 2^k`): the twiddles `ω_n^k`, `k < n/2`, real parts then imaginary parts
///   (`n` reals);
/// * Bluestein (`m` the convolution length): the twiddles of length `m` (`m` reals), the chirp
///   `cⱼ`, `j < n`, real then imaginary parts (`2n`), and `B = DFT_m(b)`, real then imaginary
///   parts (`2m`): `3m + 2n` reals.
///
/// See the accessors [`Plan::twiddles`], [`Plan::chirp`] and [`Plan::chirp_spectrum`].
#[derive(Debug, Clone, Copy)]
pub struct Plan<'a, T: Real> {
    n: usize,
    m: usize,
    radix2: bool,
    data: &'a [T],
    limit: T,
    inv_n: T,
}

impl<'a, T: Real> Plan<'a, T> {
    /// Builds the plan of length `n` into `plan` (at least [`plan_len`]`(n)` reals), using `work`
    /// (at least [`work_len`]`(n)` reals; empty for `n = 2^k`) as scratch for `B`, which is computed
    /// in double-double (four binary64 words per complex value) and rounded once to the backend.
    ///
    /// # Errors
    ///
    /// [`FftError::ZeroLength`], [`FftError::TooLong`], [`FftError::PlanShort`] or
    /// [`FftError::WorkShort`], before any write to `plan` or `work`.
    pub fn new(n: usize, plan: &'a mut [T], work: &mut [T]) -> Result<Self, FftError> {
        let (m, radix2) = lengths(n)?;
        let plen = plan_len(n).ok_or(FftError::TooLong)?;
        let wlen = work_len(n).ok_or(FftError::TooLong)?;
        if plan.len() < plen {
            return Err(FftError::PlanShort);
        }
        if work.len() < wlen {
            return Err(FftError::WorkShort);
        }
        let (plan, _) = plan.split_at_mut(plen);
        let (work, _) = work.split_at_mut(wlen);
        let max = T::from_f64(f64::MAX);
        if radix2 {
            fill_twiddles(n, plan);
            let k = n.trailing_zeros();
            // MAX/(2n), exact: a product by a power of two.
            let limit = max * T::from_f64(pow2_neg(k + 1));
            let inv_n = T::from_f64(pow2_neg(k));
            let plan: &'a [T] = plan;
            return Ok(Self {
                n,
                m,
                radix2,
                data: plan,
                limit,
                inv_n,
            });
        }
        let (tw, rest) = plan.split_at_mut(m);
        let (ch, bb) = rest.split_at_mut(2 * n);
        fill_twiddles(m, tw);
        fill_chirp_and_b(n, m, ch, bb, work);
        // Ĝ_n = max_k |B̂_k|/√n from the plan's own B̂; the limit MAX/(2√2·Ĝ_n·m·n) in round to
        // nearest, times (1 − 2^-48) (F-4).
        let (bre, bim) = bb.split_at(m);
        let mut big = T::ZERO;
        for (r, i) in bre.iter().zip(bim) {
            big = Real::max(big, Real::hypot(*r, *i));
        }
        let nn = T::from_f64(exact_f64(n as u64));
        let g = big / Real::sqrt(nn);
        let denom = T::TWO * Real::sqrt(T::TWO) * g * T::from_f64(exact_f64(m as u64)) * nn;
        let limit = max / denom * T::from_f64(1.0 - pow2_neg(48));
        let inv_n = to_t(DoubleDouble::ONE / DoubleDouble::from_f64(exact_f64(n as u64)));
        let plan: &'a [T] = plan;
        Ok(Self {
            n,
            m,
            radix2,
            data: plan,
            limit,
            inv_n,
        })
    }

    /// The transform length `n`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Always `false`: a plan has `n ≥ 1`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The radix-2 length of the plan's transforms: `n` for `n = 2^k`, Bluestein's `m` otherwise.
    #[must_use]
    pub fn conv_len(&self) -> usize {
        self.m
    }

    /// True for `n = 2^k` (radix-2), false for Bluestein.
    #[must_use]
    pub fn is_radix2(&self) -> bool {
        self.radix2
    }

    /// The no-overflow limit on `max |xⱼ|` (complex modulus) of ADR-0015: `MAX/(2n)` for radix-2,
    /// exact; for Bluestein `MAX/(2√2·Ĝ_n·m·n)` with `Ĝ_n = max_k |B̂_k|/√n` from the plan's own
    /// `B̂`, computed in round to nearest and multiplied by `1 − 2^-48`, so that it never exceeds
    /// the exact limit and lies within `2^-45` of it (amendment of 2026-12-22, F-4). `MAX` is the
    /// largest finite binary64 value.
    #[must_use]
    pub fn input_limit(&self) -> T {
        self.limit
    }

    /// The twiddle table `ω_L^k`, `k < L/2` (`L` = [`Plan::conv_len`]), as (real, imaginary) parts.
    #[must_use]
    pub fn twiddles(&self) -> (&[T], &[T]) {
        // Two halves of m/2 reals each (for n = 1, two empty slices: the plan's one real is
        // unused).
        let half = self.m / 2;
        let (re, rest) = self.data.split_at(half.min(self.data.len()));
        let (im, _) = rest.split_at(half.min(rest.len()));
        (re, im)
    }

    /// The chirp `cⱼ = e^(−πi j²/n)`, `j < n`, as (real, imaginary) parts; empty for radix-2.
    #[must_use]
    pub fn chirp(&self) -> (&[T], &[T]) {
        if self.radix2 {
            return (&[], &[]);
        }
        let (_, rest) = self.data.split_at(self.m);
        let (ch, _) = rest.split_at(2 * self.n);
        ch.split_at(self.n)
    }

    /// `B = DFT_m(b)` of the conjugate chirp, as (real, imaginary) parts; empty for radix-2.
    #[must_use]
    pub fn chirp_spectrum(&self) -> (&[T], &[T]) {
        if self.radix2 {
            return (&[], &[]);
        }
        let (_, rest) = self.data.split_at(self.m + 2 * self.n);
        rest.split_at(self.m)
    }

    fn check(&self, re: &[T], im: &[T], work: &[T]) -> Result<(), FftError> {
        if re.len() != self.n || im.len() != self.n {
            return Err(FftError::LengthMismatch);
        }
        if !self.radix2 && work.len() < 2 * self.m {
            return Err(FftError::WorkShort);
        }
        Ok(())
    }

    /// The forward transform `X_k = Σⱼ xⱼ ωₙ^(jk)` in place, unscaled (ADR-0015 E1).
    ///
    /// # Errors
    ///
    /// [`FftError::LengthMismatch`] unless `re` and `im` have length `n`; [`FftError::WorkShort`]
    /// for a Bluestein plan with `work` shorter than [`work_len`]`(n)`. Both before any write.
    pub fn forward(&self, re: &mut [T], im: &mut [T], work: &mut [T]) -> Result<(), FftError> {
        self.check(re, im, work)?;
        self.forward_unchecked(re, im, work);
        Ok(())
    }

    /// The inverse transform `xⱼ = (1/n) Σₖ X_k ωₙ^(−jk)` in place: `conj(forward(conj X))`, then
    /// the scale by `1/n` (exact `2^-k` for `n = 2^k`; otherwise the product by `1/n` computed in
    /// double-double and rounded to the backend).
    ///
    /// # Errors
    ///
    /// As [`Plan::forward`], before any write.
    pub fn inverse(&self, re: &mut [T], im: &mut [T], work: &mut [T]) -> Result<(), FftError> {
        self.check(re, im, work)?;
        for v in im.iter_mut() {
            *v = -*v;
        }
        self.forward_unchecked(re, im, work);
        scale_inverse(re, im, self.inv_n);
        Ok(())
    }

    fn forward_unchecked(&self, re: &mut [T], im: &mut [T], work: &mut [T]) {
        let (twr, twi) = self.twiddles();
        if self.radix2 {
            radix2(re, im, twr, twi);
            return;
        }
        let (chr, chi) = self.chirp();
        let (br, bi) = self.chirp_spectrum();
        bluestein(re, im, work, self.m, twr, twi, chr, chi, br, bi);
    }
}

/// Fills `tw` (length `len`) with the twiddles of the power-of-two length `len`.
fn fill_twiddles<T: Real>(len: usize, tw: &mut [T]) {
    let half = len / 2;
    let (twr, twi) = tw.split_at_mut(half);
    for (k, (r, i)) in twr.iter_mut().zip(twi.iter_mut()).enumerate() {
        let (c, s) = twiddle_dd(k, len);
        *r = to_t(c);
        *i = to_t(s);
    }
}

/// Stores a double-double as two backend values holding its binary64 words.
fn put<T: Real>(hi: &mut T, lo: &mut T, v: DoubleDouble) {
    let (h, l) = v.to_parts();
    *hi = T::from_f64(h);
    *lo = T::from_f64(l);
}

/// Reads a double-double stored by [`put`].
fn get<T: Real>(hi: T, lo: T) -> DoubleDouble {
    DoubleDouble::from_parts(hi.to_f64(), lo.to_f64())
}

/// Fills the chirp (`ch`, `2n` reals) and `B` (`bb`, `2m` reals) of a Bluestein plan.
///
/// `B = DFT_m(b)`, `b_j = c̄_j` for `j < n`, `b_(m−j) = c̄_j` for `1 ≤ j < n`, 0 elsewhere, is
/// computed in double-double by the radix-2 algorithm (ADR-0015, Plan contents) on four arrays of
/// binary64 words of length `m`: the real high and low words in `bb`, the imaginary ones in
/// `work`. The butterflies of one stage are applied twiddle by twiddle (each twiddle generated
/// once per stage); within a stage they act on disjoint pairs, so the result is that of the
/// block-by-block order. Then each `B_k` is rounded to the backend into `bb`.
#[allow(
    clippy::indexing_slicing,
    reason = "every index is below m or n, the lengths of the slices split from the checked plan \
              and work slices"
)]
fn fill_chirp_and_b<T: Real>(n: usize, m: usize, ch: &mut [T], bb: &mut [T], work: &mut [T]) {
    let (chr, chi) = ch.split_at_mut(n);
    let (rh, rl) = bb.split_at_mut(m);
    let (ih, il) = work.split_at_mut(m);
    for k in 0..m {
        rh[k] = T::ZERO;
        rl[k] = T::ZERO;
        ih[k] = T::ZERO;
        il[k] = T::ZERO;
    }
    for j in 0..n {
        let (c, s) = chirp_dd(j, n);
        chr[j] = to_t(c);
        chi[j] = to_t(s);
        let ms = -s;
        put(&mut rh[j], &mut rl[j], c);
        put(&mut ih[j], &mut il[j], ms);
        if j != 0 {
            put(&mut rh[m - j], &mut rl[m - j], c);
            put(&mut ih[m - j], &mut il[m - j], ms);
        }
    }
    // Bit-reversal permutation (swaps only), as in transform::bitrev.
    let mut j = 0_usize;
    for i in 1..m {
        let mut bit = m >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            rh.swap(i, j);
            rl.swap(i, j);
            ih.swap(i, j);
            il.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= m {
        let half = len / 2;
        let stride = m / len;
        for k in 0..half {
            let (wr, wi) = twiddle_dd(k * stride, m);
            let mut st = 0;
            while st < m {
                let a = st + k;
                let b = a + half;
                let br = get(rh[b], rl[b]);
                let bi = get(ih[b], il[b]);
                let tr = wr * br - wi * bi;
                let ti = wr * bi + wi * br;
                let ar = get(rh[a], rl[a]);
                let ai = get(ih[a], il[a]);
                put(&mut rh[a], &mut rl[a], ar + tr);
                put(&mut ih[a], &mut il[a], ai + ti);
                put(&mut rh[b], &mut rl[b], ar - tr);
                put(&mut ih[b], &mut il[b], ai - ti);
                st += len;
            }
        }
        len <<= 1;
    }
    // Round each B_k once to the backend: slot k and m + k of bb are read before they are written.
    for k in 0..m {
        let re = get(rh[k], rl[k]);
        let im = get(ih[k], il[k]);
        rh[k] = to_t(re);
        rl[k] = to_t(im);
    }
}

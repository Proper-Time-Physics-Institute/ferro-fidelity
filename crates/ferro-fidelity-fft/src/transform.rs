// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The transforms in ADR-0015's fixed order: radix-2 decimation in time and Bluestein.

use ferro_fidelity_real::Real;

/// `w·b` without FMA: `(wᵣbᵣ − wᵢbᵢ, wᵣbᵢ + wᵢbᵣ)`, each product rounded, then the difference and
/// the sum (ADR-0015, Radix-2 algorithm; the single product site of the crate).
#[inline]
fn cmul<T: Real>(wr: T, wi: T, br: T, bi: T) -> (T, T) {
    (wr * br - wi * bi, wr * bi + wi * br)
}

/// The bit-reversal permutation of both slices (swaps only, exact).
fn bitrev<T: Real>(re: &mut [T], im: &mut [T]) {
    let n = re.len().min(im.len());
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
}

/// The radix-2 transform in place of `re`, `im` (length a power of two `L ≤ 2·len(twr)`,
/// typically equal), with the twiddle table `ω_T^k`, `k < T/2`, of a power-of-two `T = 2·len(twr)`
/// (index `k·T/L` for stage length `L`).
///
/// Stages of increasing length; within a stage, blocks in increasing order and, within a block,
/// `k < L/2` in increasing order: `t = w·b` by [`cmul`], then `a + t` and `a − t` componentwise.
#[allow(
    clippy::indexing_slicing,
    reason = "a < b < n and k·stride < T/2 by construction; n ≤ T, the lengths the plan checked"
)]
pub(crate) fn radix2<T: Real>(re: &mut [T], im: &mut [T], twr: &[T], twi: &[T]) {
    let n = re.len();
    bitrev(re, im);
    let ntab = 2 * twr.len();
    let mut len = 2;
    while len <= n {
        let half = len >> 1;
        let stride = ntab / len;
        let mut st = 0;
        while st < n {
            for k in 0..half {
                let w = k * stride;
                let a = st + k;
                let b = a + half;
                let (tr, ti) = cmul(twr[w], twi[w], re[b], im[b]);
                let (ar, ai) = (re[a], im[a]);
                re[a] = ar + tr;
                im[a] = ai + ti;
                re[b] = ar - tr;
                im[b] = ai - ti;
            }
            st += len;
        }
        len <<= 1;
    }
}

/// `2^-k` for `k ≤ 62`, exact.
fn pow2_neg<T: Real>(k: u32) -> T {
    #[allow(
        clippy::cast_precision_loss,
        reason = "2^k with k ≤ 62 is exact in binary64"
    )]
    let p = (1_u64 << k) as f64;
    T::from_f64(1.0 / p)
}

/// Bluestein's transform in ADR-0015's five steps, with the work slice holding `a` (real parts in
/// `work[..m]`, imaginary in `work[m..2m]`).
#[allow(
    clippy::too_many_arguments,
    reason = "the plan's slices, passed split as the plan stores them"
)]
#[allow(
    clippy::indexing_slicing,
    reason = "indices below n or m, the lengths the plan and the transform checked"
)]
pub(crate) fn bluestein<T: Real>(
    re: &mut [T],
    im: &mut [T],
    work: &mut [T],
    m: usize,
    twr: &[T],
    twi: &[T],
    chr: &[T],
    chi: &[T],
    br: &[T],
    bi: &[T],
) {
    let n = re.len();
    let (wre, rest) = work.split_at_mut(m);
    let (wim, _) = rest.split_at_mut(m);
    // 1. a_j = x_j c_j for j < n, 0 for n ≤ j < m.
    for j in 0..m {
        if j < n {
            let (r, i) = cmul(chr[j], chi[j], re[j], im[j]);
            wre[j] = r;
            wim[j] = i;
        } else {
            wre[j] = T::ZERO;
            wim[j] = T::ZERO;
        }
    }
    // 2. A = DFT_m(a).
    radix2(wre, wim, twr, twi);
    // 3. C_k = B_k A_k.
    for k in 0..m {
        let (r, i) = cmul(br[k], bi[k], wre[k], wim[k]);
        wre[k] = r;
        wim[k] = i;
    }
    // 4. y = (1/m) conj(DFT_m(conj C)), the scale exact.
    for v in wim.iter_mut() {
        *v = -*v;
    }
    radix2(wre, wim, twr, twi);
    let sc: T = pow2_neg(m.trailing_zeros());
    // 5. X_k = c_k y_k for k < n.
    for k in 0..n {
        let yr = sc * wre[k];
        let yi = sc * -wim[k];
        let (r, i) = cmul(chr[k], chi[k], yr, yi);
        re[k] = r;
        im[k] = i;
    }
}

/// The inverse's final step after `forward(conj X)`: `re ← s·re`, `im ← s·(−im)`, with `s = 1/n`
/// (an exact `2^-k` for `n = 2^k`).
///
/// Every product of the crate by a plan constant has the constant first (`w·b`, `s·x`), so that a
/// dual backend forms its derivative parts by the same products in the same order as the plain
/// transform of those parts (ADR-0015, Dual numbers; a double-word product need not commute bit
/// for bit).
pub(crate) fn scale_inverse<T: Real>(re: &mut [T], im: &mut [T], s: T) {
    for (r, i) in re.iter_mut().zip(im.iter_mut()) {
        *r = s * *r;
        *i = s * -*i;
    }
}

// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Carlson's symmetric elliptic integrals R_F, R_C, R_D and R_J for real arguments, by the
//! duplication algorithms of Carlson 1995 (B. C. Carlson, "Numerical computation of real or
//! complex elliptic integrals", Numerical Algorithms, doi:10.1007/BF02198293; arXiv:math/9409227v1,
//! PDF sha256 f96f7c6c79c782fc3c134f7ccf826cea9bef5595a138f881eedd33e806898a50). Equation numbers
//! below are those of that paper. Definitions: DLMF 19.16.1, 19.16.2, 19.16.5 and 19.2.17.
//!
//! The algorithms are generic over [`Real`] and are monomorphised at `DoubleDouble`; the f64 entry
//! points of the crate round that result once (ADR-0008 option C1).
//!
//! **Truncation.** Each algorithm iterates the duplication theorem until `4⁻ⁿ Q < |Aₙ|` and then
//! sums Carlson's truncated series, which Carlson states returns the integral with relative error
//! less than `r` for real variables, assuming roundoff negligible. Here `r = u²/16 = 2⁻¹¹⁰`
//! (NUM-007). The factors of `Q` ((9), (16), (25), (35)) are rounded **up** to a power of two,
//! which only adds iterations: `(3r)^(−1/6) = 2^18.07 ≤ 2¹⁹`, `(3r)^(−1/8) = 2^13.55 ≤ 2¹⁴`,
//! `(r/4)^(−1/6) = 2^18.67 ≤ 2¹⁹`. The stopping test compares binary64 approximations of `Q`
//! and `Aₙ` (a threshold only; the margin of the rounded-up factors covers its rounding).
//!
//! **Series.** The truncated series (14), (20), (32) and (41) are written over a common integer
//! denominator, so every coefficient is an exact binary64 integer and one division remains
//! (NUM-006: no constant is computed at run time from a platform function).
//!
//! **R_J.** The argument `1 + e_m` of the R_C terms of (23) is formed as
//! `2√p_m (p_m + λ_m)/d_m`, never as `1 + e_m` by addition, which cancels as `e_m → −1`
//! (ADR-0008, NUM-007). The identity follows from (26)–(28): with `a, b, c, s` the square roots
//! of `x_m, y_m, z_m, p_m`, `4⁻³ᵐ δ = (p_m − x_m)(p_m − y_m)(p_m − z_m) = (s − a)(s − b)(s − c) d_m`
//! (the differences shrink by 4 per step), and
//! `(s + a)(s + b)(s + c) + (s − a)(s − b)(s − c) = 2s(s² + ab + ac + bc) = 2s(p_m + λ_m)`, so
//! `d_m² (1 + e_m) = d_m² + 4⁻³ᵐ δ = 2s(p_m + λ_m) d_m`. All its terms are non-negative.
//!
//! **Scaling.** Before the duplication the arguments are multiplied by `4⁻ᵏ` (exactly, by two
//! binary64 powers of two) so that the largest lies in `[1, 4)`, and the result is multiplied by
//! `2⁻ᵏ` (R_F, R_C, homogeneous of degree −1/2) or `2⁻³ᵏ` (R_D, R_J, degree −3/2). This is exact
//! barring underflow and keeps the sums of the first step finite for arguments up to the largest
//! binary64; inside the stated domain (`[2⁻¹⁰⁰, 2¹⁰⁰]`) no word underflows.
//!
//! **Domains and special values** (API-002, ADR-0008): a NaN argument, or a negative one (no
//! Cauchy principal values, ADR-0008), gives NaN. Where the integral diverges (two zero arguments
//! of R_F; `y = 0` for R_C; `z = 0` or `x = y = 0` for R_D; `p = 0` or two zeros among `x, y, z`
//! for R_J) the result is `+∞`; an infinite argument otherwise gives `+0` (the integral tends to
//! 0); both at once (`∞ · 0`) give NaN. `−0` counts as zero.

use ferro_fidelity_real::Real;

/// Upper limit on duplication steps. Inside the stated domain the stopping rule ends the loop
/// after at most about 25 steps; the limit only guarantees termination outside it.
const MAX_STEPS: u32 = 128;

/// `2¹⁹ ≥ (3r)^(−1/6)` with `r = 2⁻¹¹⁰`: the factor of `Q` in (9).
const Q_FACTOR_RF: f64 = 524_288.0;
/// `2¹⁴ ≥ (3r)^(−1/8)`: the factor of `Q` in (16).
const Q_FACTOR_RC: f64 = 16_384.0;
/// `2¹⁹ ≥ (r/4)^(−1/6)`: the factor of `Q` in (25) and (35).
const Q_FACTOR_RJ_RD: f64 = 524_288.0;

/// Exponent bias and field position of binary64.
const EXP_BIAS: i32 = 1023;
const EXP_SHIFT: u32 = 52;
const EXP_MASK: u64 = 0x7ff;
/// The scaling exponent `k` is clamped to `[−K_MAX, K_MAX]` so that `2^(∓k)` are normal binary64.
const K_MAX: i32 = 511;

fn nan<R: Real>() -> R {
    R::from_f64(f64::NAN)
}

fn infinity<R: Real>() -> R {
    R::from_f64(f64::INFINITY)
}

/// `2ⁿ` for `|n| ≤ K_MAX`, built from its bits (exact).
fn pow2(n: i32) -> f64 {
    let biased = u64::try_from(n.clamp(-K_MAX, K_MAX) + EXP_BIAS).unwrap_or(0);
    f64::from_bits(biased << EXP_SHIFT)
}

/// The scaling exponent `k` of the arguments, from the largest leading word `m > 0`:
/// `m·4⁻ᵏ ∈ [1, 4)` (clamped, see [`K_MAX`]).
fn scaling_exponent(m: f64) -> i32 {
    let biased = i32::try_from((m.to_bits() >> EXP_SHIFT) & EXP_MASK).unwrap_or(EXP_BIAS);
    i32::div_euclid(biased - EXP_BIAS, 2).clamp(-K_MAX, K_MAX)
}

/// Shared classification of the arguments (see the module documentation).
enum Class<R> {
    /// The result is decided without the algorithm.
    Done(R),
    /// Finite, non-negative and convergent: run the algorithm after scaling by `4⁻ᵏ`, where
    /// `2⁻ᵏ` is the field.
    Scale(f64),
}

fn classify<R: Real>(args: &[R], diverges: bool) -> Class<R> {
    if args.iter().any(|a| a.is_nan() || *a < R::ZERO) {
        return Class::Done(nan());
    }
    let infinite = args.iter().any(|a| !a.is_finite());
    if diverges {
        return Class::Done(if infinite { nan() } else { infinity() });
    }
    if infinite {
        return Class::Done(R::ZERO);
    }
    let largest = args.iter().fold(0.0_f64, |m, a| {
        let h = a.to_parts().0;
        if h > m { h } else { m }
    });
    Class::Scale(pow2(-scaling_exponent(largest)))
}

fn is_zero<R: Real>(x: R) -> bool {
    x == R::ZERO
}

/// The binary64 magnitude of `x` (a stopping threshold only).
fn mag<R: Real>(x: R) -> f64 {
    x.abs().to_f64()
}

/// `R_F(x, y, z)` (DLMF 19.16.1), Carlson 1995 algorithm for R_F, (9)–(14).
pub(crate) fn rf<R: Real>(x: R, y: R, z: R) -> R {
    let zeros = [x, y, z].into_iter().filter(|&a| is_zero(a)).count();
    match classify(&[x, y, z], zeros >= 2) {
        Class::Done(v) => v,
        Class::Scale(s) => rf_kernel(
            x.scale(s).scale(s),
            y.scale(s).scale(s),
            z.scale(s).scale(s),
        )
        .scale(s),
    }
}

/// `R_C(x, y)` (DLMF 19.2.17), Carlson 1995 algorithm for R_C, (16)–(20).
pub(crate) fn rc<R: Real>(x: R, y: R) -> R {
    match classify(&[x, y], is_zero(y)) {
        Class::Done(v) => v,
        Class::Scale(s) => rc_kernel(x.scale(s).scale(s), y.scale(s).scale(s)).scale(s),
    }
}

/// `R_D(x, y, z)` (DLMF 19.16.5), Carlson 1995 algorithm for R_D, (34)–(41).
pub(crate) fn rd<R: Real>(x: R, y: R, z: R) -> R {
    let diverges = is_zero(z) || (is_zero(x) && is_zero(y));
    match classify(&[x, y, z], diverges) {
        Class::Done(v) => v,
        Class::Scale(s) => outside_domain_nan(
            rd_kernel(
                x.scale(s).scale(s),
                y.scale(s).scale(s),
                z.scale(s).scale(s),
            )
            .scale(s)
            .scale(s)
            .scale(s),
        ),
    }
}

/// `R_J(x, y, z, p)` (DLMF 19.16.2), Carlson 1995 algorithm for R_J, (24)–(32), with `1 + e_m`
/// reformulated (module documentation).
pub(crate) fn rj<R: Real>(x: R, y: R, z: R, p: R) -> R {
    let zeros = [x, y, z].into_iter().filter(|&a| is_zero(a)).count();
    match classify(&[x, y, z, p], zeros >= 2 || is_zero(p)) {
        Class::Done(v) => v,
        Class::Scale(s) => outside_domain_nan(
            rj_kernel(
                x.scale(s).scale(s),
                y.scale(s).scale(s),
                z.scale(s).scale(s),
                p.scale(s).scale(s),
            )
            .scale(s)
            .scale(s)
            .scale(s),
        ),
    }
}

/// The result of R_D or R_J for arguments where the integral converges: it is finite, so an
/// infinite value can only come from scaled arguments that underflowed outside the stated domain
/// (issue #26: with IEEE 754 division a zero divisor gives `+∞` rather than NaN); such a result
/// is NaN, as before.
fn outside_domain_nan<R: Real>(v: R) -> R {
    if v.is_finite() {
        v
    } else {
        R::from_f64(f64::NAN)
    }
}

/// R_F for finite non-negative arguments with at most one zero.
fn rf_kernel<R: Real>(x0: R, y0: R, z0: R) -> R {
    // (9): A₀ and Q.
    let a0 = (x0 + y0 + z0) / R::from_f64(3.0);
    let (dx, dy, dz) = (a0 - x0, a0 - y0, a0 - z0);
    let mut q = Q_FACTOR_RF * mag(dx).max(mag(dy)).max(mag(dz));
    let (mut x, mut y, mut z, mut a) = (x0, y0, z0, a0);
    let mut four_n = 1.0_f64;
    let mut steps = 0;
    // Compute A_m until 4⁻ⁿ Q < |Aₙ| (the factor 4⁻ⁿ is applied to q in place).
    while q >= mag(a) && steps < MAX_STEPS {
        let (sx, sy, sz) = (Real::sqrt(x), Real::sqrt(y), Real::sqrt(z));
        // (10)
        let lambda = sx * sy + sx * sz + sy * sz;
        a = (a + lambda).scale(0.25);
        // (11)
        x = (x + lambda).scale(0.25);
        y = (y + lambda).scale(0.25);
        z = (z + lambda).scale(0.25);
        q *= 0.25;
        four_n *= 4.0;
        steps += 1;
    }
    // (12): X = (A₀ − x)/(4ⁿ Aₙ), Y likewise, Z = −X − Y.
    let d = a.scale(four_n);
    let (xx, yy) = (dx / d, dy / d);
    let zz = -(xx + yy);
    // (13)
    let e2 = xx * yy - zz * zz;
    let e3 = xx * yy * zz;
    // (14): 1 − E₂/10 + E₃/14 + E₂²/24 − 3E₂E₃/44, over the common denominator 9240.
    let series = (e2.scale(-924.0) + e3.scale(660.0) + (e2 * e2).scale(385.0)
        - (e2 * e3).scale(630.0))
        / R::from_f64(9240.0);
    (R::ONE + series) / Real::sqrt(a)
}

/// R_C for `x ≥ 0`, `y > 0`, both finite.
fn rc_kernel<R: Real>(x0: R, y0: R) -> R {
    // (16)
    let a0 = (x0 + y0.scale(2.0)) / R::from_f64(3.0);
    let mut q = Q_FACTOR_RC * mag(a0 - x0);
    let (mut x, mut y, mut a) = (x0, y0, a0);
    let mut four_n = 1.0_f64;
    let mut steps = 0;
    while q >= mag(a) && steps < MAX_STEPS {
        // (17)
        let lambda = (Real::sqrt(x) * Real::sqrt(y)).scale(2.0) + y;
        a = (a + lambda).scale(0.25);
        // (18)
        x = (x + lambda).scale(0.25);
        y = (y + lambda).scale(0.25);
        q *= 0.25;
        four_n *= 4.0;
        steps += 1;
    }
    // (19)
    let s = (y0 - a0) / a.scale(four_n);
    // (20): 1 + 3s²/10 + s³/7 + 3s⁴/8 + 9s⁵/22 + 159s⁶/208 + 9s⁷/8, over the common
    // denominator 80080 (Horner form).
    let mut h = s.scale(90090.0) + R::from_f64(61215.0);
    h = h * s + R::from_f64(32760.0);
    h = h * s + R::from_f64(30030.0);
    h = h * s + R::from_f64(11440.0);
    h = h * s + R::from_f64(24024.0);
    let series = s * s * h / R::from_f64(80080.0);
    (R::ONE + series) / Real::sqrt(a)
}

/// The truncated series of (32) and (41): `1 − 3E₂/14 + E₃/6 + 9E₂²/88 − 3E₄/22 − 9E₂E₃/52 +
/// 3E₅/26`, over the common denominator 24024.
fn rj_series<R: Real>(e2: R, e3: R, e4: R, e5: R) -> R {
    let num = e2.scale(-5148.0) + e3.scale(4004.0) + (e2 * e2).scale(2457.0)
        - e4.scale(3276.0)
        - (e2 * e3).scale(4158.0)
        + e5.scale(2772.0);
    R::ONE + num / R::from_f64(24024.0)
}

/// R_D for finite non-negative `x, y` (at most one zero) and finite `z > 0`.
fn rd_kernel<R: Real>(x0: R, y0: R, z0: R) -> R {
    // (35)
    let a0 = (x0 + y0 + z0.scale(3.0)) / R::from_f64(5.0);
    let (dx, dy, dz) = (a0 - x0, a0 - y0, a0 - z0);
    let mut q = Q_FACTOR_RJ_RD * mag(dx).max(mag(dy)).max(mag(dz));
    let (mut x, mut y, mut z, mut a) = (x0, y0, z0, a0);
    let mut four_n = 1.0_f64;
    let mut sum = R::ZERO;
    let mut steps = 0;
    while q >= mag(a) && steps < MAX_STEPS {
        let (sx, sy, sz) = (Real::sqrt(x), Real::sqrt(y), Real::sqrt(z));
        // (36)
        let lambda = sx * sy + sx * sz + sy * sz;
        // The sum of (34)/(41): 4⁻ᵐ / (√z_m (z_m + λ_m)), positive terms.
        sum += Real::recip(sz * (z + lambda)).scale(1.0 / four_n);
        a = (a + lambda).scale(0.25);
        // (37)
        x = (x + lambda).scale(0.25);
        y = (y + lambda).scale(0.25);
        z = (z + lambda).scale(0.25);
        q *= 0.25;
        four_n *= 4.0;
        steps += 1;
    }
    // (38)
    let d = a.scale(four_n);
    let (xx, yy) = (dx / d, dy / d);
    let zz = -(xx + yy) / R::from_f64(3.0);
    // (39), (40)
    let xy = xx * yy;
    let z2 = zz * zz;
    let e2 = xy - z2.scale(6.0);
    let e3 = (xy.scale(3.0) - z2.scale(8.0)) * zz;
    let e4 = ((xy - z2) * z2).scale(3.0);
    let e5 = xy * z2 * zz;
    // (41)
    let lead = rj_series(e2, e3, e4, e5) / (a * Real::sqrt(a));
    lead.scale(1.0 / four_n) + sum.scale(3.0)
}

/// R_J for finite non-negative `x, y, z` (at most one zero) and finite `p > 0`.
fn rj_kernel<R: Real>(x0: R, y0: R, z0: R, p0: R) -> R {
    // (24), (25)
    let a0 = (x0 + y0 + z0 + p0.scale(2.0)) / R::from_f64(5.0);
    let (dx, dy, dz, dp) = (a0 - x0, a0 - y0, a0 - z0, a0 - p0);
    let mut q = Q_FACTOR_RJ_RD * mag(dx).max(mag(dy)).max(mag(dz)).max(mag(dp));
    let (mut x, mut y, mut z, mut p, mut a) = (x0, y0, z0, p0, a0);
    let mut four_n = 1.0_f64;
    let mut sum = R::ZERO;
    let mut steps = 0;
    while q >= mag(a) && steps < MAX_STEPS {
        let (sx, sy, sz, sp) = (Real::sqrt(x), Real::sqrt(y), Real::sqrt(z), Real::sqrt(p));
        // (26)
        let lambda = sx * sy + sx * sz + sy * sz;
        // (28): d_m, and 1 + e_m = 2√p_m (p_m + λ_m)/d_m (module documentation).
        let d = (sp + sx) * (sp + sy) * (sp + sz);
        let one_plus_e = (sp * (p + lambda)).scale(2.0) / d;
        // The sum of (23)/(32): 4⁻ᵐ R_C(1, 1 + e_m)/d_m, positive terms.
        sum += (rc_kernel(R::ONE, one_plus_e) / d).scale(1.0 / four_n);
        a = (a + lambda).scale(0.25);
        // (27)
        x = (x + lambda).scale(0.25);
        y = (y + lambda).scale(0.25);
        z = (z + lambda).scale(0.25);
        p = (p + lambda).scale(0.25);
        q *= 0.25;
        four_n *= 4.0;
        steps += 1;
    }
    // (29)
    let d = a.scale(four_n);
    let (xx, yy, zz) = (dx / d, dy / d, dz / d);
    let pp = -(xx + yy + zz).scale(0.5);
    // (30), (31)
    let xyz = xx * yy * zz;
    let p2 = pp * pp;
    let e2 = xx * yy + xx * zz + yy * zz - p2.scale(3.0);
    let e3 = xyz + (e2 * pp).scale(2.0) + (p2 * pp).scale(4.0);
    let e4 = (xyz.scale(2.0) + e2 * pp + (p2 * pp).scale(3.0)) * pp;
    let e5 = xyz * p2;
    // (32)
    let lead = rj_series(e2, e3, e4, e5) / (a * Real::sqrt(a));
    lead.scale(1.0 / four_n) + sum.scale(6.0)
}

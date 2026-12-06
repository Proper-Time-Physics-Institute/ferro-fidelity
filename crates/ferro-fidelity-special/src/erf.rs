// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The error function erf, the complementary error function erfc (DLMF 7.2.1, 7.2.2), the
//! standard normal distribution function Φ and its inverse Φ⁻¹, as decided in ADR-0008 (table (b),
//! rows 3 and 4) and required by NUM-009 and NUM-010.
//!
//! **erf** (NUM-009). For `|x| ≤ 2` the series DLMF 7.6.2,
//! `erf x = (2/√π) e^(−x²) Σₙ 2ⁿ x^(2n+1)/(1·3···(2n+1))`, whose terms are all positive (no
//! cancellation), summed by Horner's rule as `x·(1 + y/3·(1 + y/5·(1 + …)))` with `y = 2x²`. The
//! number of terms `n` is the first with term `τₙ ≤ 2⁻¹¹⁰` (`tolerance`) and ratio
//! `τₙ₊₁/τₙ = y/(2n + 3) ≤ ½`, so the geometric tail is below `τₙ`; since the sum is at least 1,
//! the truncation is below `2⁻¹¹⁰` relative (49 terms at `|x| = 2`). For `|x| > 2`,
//! `erf x = sign(x)(1 − erfc|x|)`, where `erfc/erf ≤ 0.0047` damps the error of erfc.
//!
//! **erfc** (NUM-009). erfc is never formed as `1 − erf` where `erfc < ½`:
//! * `x < 0`: `erfc x = 1 + erf|x|` (positive terms), with `erf|x|` as above; for `|x| > 2` that
//!   is `1 + (1 − erfc|x|)`, written `2 − erfc|x|`;
//! * `0 ≤ x ≤ 0.476936` (where `erfc ≥ ½`, `erfc(0.4769362762…) = ½`): `1 − erf x`, whose
//!   amplification `erf/erfc` is at most 1;
//! * `x > 0.476936`: the continued fraction DLMF 7.9.2,
//!   `√π e^(x²) erfc x = 2x/(2x² + 1 − 1·2/(2x² + 5 − 3·4/(2x² + 9 − …)))`, i.e. partial
//!   numerators `aₖ = (2k − 1)(2k)` and denominators `bₖ = 2x² + 4k + 1`, evaluated backwards
//!   (`tₙ = bₙ`, `tₖ₋₁ = bₖ₋₁ − aₖ/tₖ`), so `erfc x = (2/√π) x e^(−x²)/t₀`.
//!
//! **Truncation of the continued fraction.** DLMF 7.9.2 is the even part of the continued
//! fraction `√π e^(x²) erfc x = 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + …))))` (DLMF 7.9.1, written
//! there as `x/(x² + (1/2)/(1 + 1/(x² + (3/2)/(1 + …))))`, an equivalence transformation with the
//! same convergents; DLMF 7.9 states that 7.9.2 is its even part), whose partial numerators `k/2`
//! are positive, so its convergents `Sₘ` alternate about the value; the
//! truncation of 7.9.2 after `bₙ` is `S₂ₙ₊₁` (checked with mpmath 1.4.1 at 400 bits), so its
//! relative error is at most `|S₂ₙ₊₂ − S₂ₙ₊₁|/S`. Writing 7.9.1 as `S = 1/K`,
//! `K = x + (1/2)/(x + 1/(x + …))` with convergents `Kₘ = Aₘ/Bₘ` (`B₀ = 1`, `B₁ = x`,
//! `Bₘ = x Bₘ₋₁ + (m/2) Bₘ₋₂`), `|Sₘ − Sₘ₋₁|/S = |Kₘ − Kₘ₋₁| K/(Kₘ Kₘ₋₁)` with
//! `|Kₘ − Kₘ₋₁| = Dₘ = a₁···aₘ/(Bₘ Bₘ₋₁)` and `K/(Kₘ Kₘ₋₁) ≤ F = (x + 1/(2x))/x²` (every
//! convergent lies between `x` and `K₁ = x + 1/(2x)`). In binary64, `qₘ = Bₘ/Bₘ₋₁ = x + (m/2)/qₘ₋₁`
//! (`q₁ = x`), `Dₘ = Dₘ₋₁ (m/2)/(qₘ qₘ₋₁)`, `D₁ = 1/(2x)`, and `n = m/2` for the first even `m`
//! with `rₘ = Dₘ F ≤ 2⁻¹¹⁰` (a threshold only; since `Dₘ` decreases, `D₂ₙ₊₂ ≤ D₂ₙ`). Checked
//! against mpmath 1.4.1 at 400 bits on 20 points of `[0.476937, 27]`: the truncation is at most
//! `2⁻¹¹¹·⁸`. The number of terms grows towards the lower end of the branch: 1764 at
//! `x = 0.476937`, 402 at `x = 1`, 108 at `x = 2`, 21 at `x = 6` and 8 at `x = 25`; a cost, not an
//! accuracy question (ADR-0008, SPECIAL-DD-ERFC-REL-ERR).
//!
//! **Run time** (measured once on one x86_64 machine, rustc 1.99.0; not a requirement): erfc, and
//! so Φ, takes up to about 90 µs in a release build (about 225 µs unoptimised) near `x = 0.477`,
//! 13 µs at `x = 1` and under 4 µs from `x = 3` on; Φ⁻¹ takes up to about 45 µs in a release build
//! (about 150 µs unoptimised), the most for `min(p, 1 − p)` just below 1/8, and 3 to 15 µs
//! elsewhere.
//!
//! **e^(−x²).** With `x = h + l`, `h² = p + e` exactly (`two_prod`), and
//! `e^(−x²) = e^(−p) · e^(−(e + l(2h + l)))`: the argument of the first factor is an exact binary64
//! number and the second is within a few ulps of 1, so the rounding of `x²` is not amplified by
//! the condition number `x²` of the exponential (the error of the input `x` itself still is).
//!
//! **Φ** (NUM-010) is defined by `Φ(x) = (2π)^(−1/2) ∫₋∞ˣ e^(−s²/2) ds`;
//! `Φ(x) = ½ erfc(−x/√2)` follows from this definition and DLMF 7.2.2 by the substitution
//! `s = −√2 t` (not a DLMF statement). It is evaluated as written, with `−x/√2` formed as `x`
//! times a double-word `1/√2`.
//!
//! **Φ⁻¹** (NUM-010): with `q = min(p, 1 − p)` (`1 − p` formed from the exact input by one
//! subtraction), Newton's method on `½ erf(x/√2) = p − ½` (`p − ½` formed from the exact input)
//! when `q ≥ 1/8` (roots `|x| ≤ 1.15`), and on `Φ(x) = q` for `q < 1/8`, using
//! `Φ⁻¹(1 − q) = −Φ⁻¹(q)`. The derivative is `φ(x) = e^(−x²/2)/√(2π)`. The seed is a binary64
//! root of the same equation (the central one directly, the tail one as `ln Φ(x) = ln q` from
//! `x₀ = −√(−2 ln q)`, left of the root because `erfc z < e^(−z²)` for `z > 0`, DLMF 7.8, with
//! `ln Φ` concave), computed with these algorithms instantiated in binary64; the double-double
//! iteration stops when a Newton step is at most `2⁻⁹⁰` of `|x|` (after applying it, the error
//! left is of the order of the square of that step), so the seed does not enter the bound.
//!
//! **Binary64 operations.** The binary64 seed calls `ln` and `sqrt` on `f64` values through the
//! [`Real`] trait (`Real::ln(x)`, never `x.ln()`): with the `std` feature the inherent `f64`
//! methods would be the platform's libm and could change the seed's last bits, and through it the
//! trailing word of a result, between feature sets and platforms (NUM-006). Every method of
//! [`Real`] in this crate is called with path syntax, which `tests/num006_source_scan.rs` checks.
//!
//! **Domains and special values** (API-002): NaN gives NaN; `erf(±0) = ±0`, `erf(±∞) = ±1`,
//! `erfc(−∞) = 2`, `erfc(+∞) = +0`; erfc is `+0` for `x ≥ 27.3`, where `erfc x < 2⁻¹⁰⁸⁰` lies
//! below half the smallest subnormal binary64 (no bound is stated beyond `x = 25`, the format limit
//! of the double word); `Φ(−∞) = 0`, `Φ(+∞) = 1` (and `Φ(x)` is `0` for `x < −64`, `1` for
//! `x > 64`); `Φ⁻¹(0) = −∞`, `Φ⁻¹(½) = 0`, `Φ⁻¹(1) = +∞`, NaN outside `[0, 1]`. Nothing panics.

use ferro_fidelity_real::{Real, eft::two_prod};

/// `2/√π` as a double word: the binary64 nearest, and the binary64 nearest the remainder
/// (mpmath 1.4.1 at 300 bits).
const TWO_OVER_SQRT_PI: (f64, f64) = (core::f64::consts::FRAC_2_SQRT_PI, 1.533_545_961_316_588e-17);
/// `1/√2` as a double word (as above).
const FRAC_1_SQRT_2: (f64, f64) = (core::f64::consts::FRAC_1_SQRT_2, -4.833_646_656_726_457e-17);
/// `1/√(2π)` as a double word (as above).
const FRAC_1_SQRT_2PI: (f64, f64) = (0.398_942_280_401_432_7, -2.492_327_202_277_73e-17);
/// `√(2π)` rounded to binary64 (seed only).
const SQRT_2PI: f64 = 2.506_628_274_631_000_7;

/// erf uses its series up to `|x| = 2` (ADR-0008).
const ERF_SERIES_MAX: f64 = 2.0;
/// erfc is `1 − erf` only up to here, where `erfc ≥ ½` (ADR-0008).
const ERFC_SWITCH: f64 = 0.476_936;
/// From here on `erfc x < 2⁻¹⁰⁸⁰` (mpmath 1.4.1): the result is `+0` (and erf is `±1`).
const ERFC_ZERO: f64 = 27.3;
/// Beyond `|x| = 64` Φ is returned as 0 or 1 (`Φ(−38.5) < 2⁻¹⁰⁷⁴`).
const NCDF_SATURATE: f64 = 64.0;
/// Φ⁻¹ uses the tail equation `Φ(x) = q` for `q = min(p, 1 − p) < 1/8`.
const NCDF_INV_TAIL: f64 = 0.125;
/// Termination limits (inside the stated domains the stopping rules end the loops far earlier).
const MAX_SERIES_TERMS: u32 = 256;
const MAX_CF_TERMS: u32 = 8192;
const MAX_SEED_STEPS: u32 = 64;
const MAX_NEWTON_STEPS: u32 = 8;
/// Relative step at which the binary64 seed iteration stops (`2⁻⁵⁰`).
const SEED_STEP: f64 = 8.881_784_197_001_252e-16;
/// Relative step at which the double-double Newton iteration stops (`2⁻⁹⁰`).
const NEWTON_STEP: f64 = 8.077_935_669_463_161e-28;
/// Seed of Φ⁻¹ when `ln q` is not finite (outside the domain of the bound).
const TAIL_FLOOR: f64 = -40.0;

fn nan<R: Real>() -> R {
    R::from_f64(f64::NAN)
}

fn dw<R: Real>(c: (f64, f64)) -> R {
    R::from_parts(c.0, c.1)
}

/// The truncation target: `ε/64`, `2⁻¹¹⁰` for double-double (`u²/16`), `2⁻⁵⁸` for binary64.
fn tolerance<R: Real>() -> f64 {
    R::EPSILON.to_f64() / 64.0
}

/// `e^(−x²)` for finite `x` with `x² < 746` (module documentation).
fn exp_neg_sq<R: Real>(x: R) -> R {
    let (h, l) = x.to_parts();
    let (p, e) = two_prod(h, h);
    let rest = R::from_f64(e) + R::from_f64(l) * (R::from_f64(2.0 * h) + R::from_f64(l));
    Real::exp(R::from_f64(-p)) * Real::exp(-rest)
}

/// erf by the series DLMF 7.6.2, for `|x| ≤ 2` (odd in `x`).
fn erf_series<R: Real>(x: R) -> R {
    let y = (x * x).scale(2.0);
    let yf = y.to_f64();
    let tol = tolerance::<R>();
    let mut n: u32 = 0;
    let mut term = 1.0_f64;
    while n < MAX_SERIES_TERMS {
        let ratio = yf / f64::from(2 * n + 3);
        if term <= tol && ratio <= 0.5 {
            break;
        }
        term *= ratio;
        n += 1;
    }
    let mut s = R::ONE;
    for k in (1..=n).rev() {
        s = R::ONE + y * s / R::from_f64(f64::from(2 * k + 1));
    }
    dw::<R>(TWO_OVER_SQRT_PI) * x * exp_neg_sq(x) * s
}

/// The number of terms of DLMF 7.9.2 for `x > 0` (module documentation).
fn cf_terms(x: f64, tol: f64) -> u32 {
    // r₁ = D₁·F with D₁ = a₁/(B₁B₀) = (1/2)/x and F = (x + 1/(2x))/x².
    let f = (x + 0.5 / x) / (x * x);
    let mut r = 0.5 / x * f;
    let mut q_prev = x;
    let mut m: u32 = 2;
    while m < 2 * MAX_CF_TERMS {
        let a = f64::from(m) * 0.5;
        let q = x + a / q_prev;
        r = r * a / (q * q_prev);
        if m & 1 == 0 && r <= tol {
            return m / 2;
        }
        q_prev = q;
        m += 1;
    }
    MAX_CF_TERMS
}

/// erfc by the continued fraction DLMF 7.9.2, for `0.476936 < x < 27.3`.
fn erfc_cf<R: Real>(x: R) -> R {
    let n = cf_terms(x.to_f64(), tolerance::<R>());
    let z2 = (x * x).scale(2.0);
    let mut t = z2 + R::from_f64(f64::from(4 * n + 1));
    for k in (1..=n).rev() {
        let a = R::from_f64(f64::from((2 * k - 1) * (2 * k)));
        t = z2 + R::from_f64(f64::from(4 * k - 3)) - a / t;
    }
    dw::<R>(TWO_OVER_SQRT_PI) * x * exp_neg_sq(x) / t
}

/// erf(x) (module documentation).
pub(crate) fn erf<R: Real>(x: R) -> R {
    if x.is_nan() {
        return x;
    }
    if x == R::ZERO {
        // ±0 with the sign of x in both words, so that the f64 result keeps it.
        return if x.to_parts().0.is_sign_negative() {
            -R::ZERO
        } else {
            R::ZERO
        };
    }
    let a = x.abs();
    if a <= R::from_f64(ERF_SERIES_MAX) {
        return erf_series(x);
    }
    let v = if a.to_parts().0 >= ERFC_ZERO {
        R::ONE
    } else {
        R::ONE - erfc_cf(a)
    };
    if x < R::ZERO { -v } else { v }
}

/// erfc(x) (module documentation).
pub(crate) fn erfc<R: Real>(x: R) -> R {
    if x.is_nan() {
        return x;
    }
    if x < R::ZERO {
        let a = -x;
        return if a <= R::from_f64(ERF_SERIES_MAX) {
            R::ONE + erf_series(a)
        } else if a.to_parts().0 >= ERFC_ZERO {
            R::TWO
        } else {
            R::TWO - erfc_cf(a)
        };
    }
    if x <= R::from_f64(ERFC_SWITCH) {
        return R::ONE - erf_series(x);
    }
    if x.to_parts().0 >= ERFC_ZERO {
        return R::ZERO;
    }
    erfc_cf(x)
}

/// Φ(x) = ½ erfc(−x/√2) (module documentation).
pub(crate) fn norm_cdf<R: Real>(x: R) -> R {
    if x.is_nan() {
        return x;
    }
    let h = x.to_parts().0;
    if h > NCDF_SATURATE {
        return R::ONE;
    }
    if h < -NCDF_SATURATE {
        return R::ZERO;
    }
    erfc(-(x * dw::<R>(FRAC_1_SQRT_2))).scale(0.5)
}

/// The standard normal density `φ(x) = e^(−x²/2)/√(2π)` (the derivative in Newton's method).
fn norm_pdf<R: Real>(x: R) -> R {
    exp_neg_sq(x * dw::<R>(FRAC_1_SQRT_2)) * dw::<R>(FRAC_1_SQRT_2PI)
}

/// Newton's method `x ← x − g(x)/φ(x)` from `x`, stopping when a step is at most `step` of `|x|`
/// or is not finite.
fn newton<R: Real>(mut x: R, g: impl Fn(R) -> R, step: f64, max_steps: u32) -> R {
    for _ in 0..max_steps {
        let d = g(x) / norm_pdf(x);
        if !d.is_finite() {
            break;
        }
        x -= d;
        if d.abs().to_f64() <= step * x.abs().to_f64() {
            break;
        }
    }
    x
}

/// The root of `½ erf(x/√2) = c` for `|c| ≤ 3/8`.
fn norm_inv_central<R: Real>(c: R) -> R {
    let cf = c.to_f64();
    let seed = newton(
        SQRT_2PI * cf,
        |x: f64| erf(x * FRAC_1_SQRT_2.0) * 0.5 - cf,
        SEED_STEP,
        MAX_SEED_STEPS,
    );
    newton(
        R::from_f64(seed),
        |x: R| erf(x * dw::<R>(FRAC_1_SQRT_2)).scale(0.5) - c,
        NEWTON_STEP,
        MAX_NEWTON_STEPS,
    )
}

/// The root `x < 0` of `Φ(x) = q` for `0 < q < 1/8`.
fn norm_inv_tail<R: Real>(q: R) -> R {
    let lq = Real::ln(q.to_f64());
    let mut x = -Real::sqrt(-2.0 * lq);
    if !x.is_finite() {
        x = TAIL_FLOOR;
    }
    // Binary64 seed: Newton's method on ln Φ(x) = ln q (increasing from the left).
    for _ in 0..MAX_SEED_STEPS {
        let cdf = norm_cdf(x);
        if cdf <= 0.0 {
            break;
        }
        let d = (Real::ln(cdf) - lq) * cdf / norm_pdf(x);
        if !d.is_finite() {
            break;
        }
        x -= d;
        if d.abs() <= SEED_STEP * x.abs() {
            break;
        }
    }
    newton(
        R::from_f64(x),
        |x: R| norm_cdf(x) - q,
        NEWTON_STEP,
        MAX_NEWTON_STEPS,
    )
}

/// Φ⁻¹(p) (module documentation).
pub(crate) fn norm_inv<R: Real>(p: R) -> R {
    if p.is_nan() || p < R::ZERO || p > R::ONE {
        return nan();
    }
    if p == R::ZERO {
        return R::from_f64(f64::NEG_INFINITY);
    }
    if p == R::ONE {
        return R::from_f64(f64::INFINITY);
    }
    if p == R::HALF {
        return R::ZERO;
    }
    let lower = p < R::HALF;
    let q = if lower { p } else { R::ONE - p };
    if q >= R::from_f64(NCDF_INV_TAIL) {
        return norm_inv_central(p - R::HALF);
    }
    let x = norm_inv_tail(q);
    if lower { x } else { -x }
}

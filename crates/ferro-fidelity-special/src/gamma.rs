// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! ln |Γ(x)| and Γ(x) for real x (DLMF 5.2.1), as decided in ADR-0008 (table (b), row 5) and
//! required by NUM-011. No step subtracts two large terms to obtain a small ln Γ.
//!
//! **The series near the zeros of ln Γ** (at 1 and 2): DLMF 5.7.3,
//! `ln Γ(1 + z) = −ln(1 + z) + z(1 − γ) + Σₖ₌₂^∞ (−1)ᵏ (ζ(k) − 1) zᵏ/k` (`|z| < 2`). Write
//! `S(z) = z(1 − γ) + Σₖ₌₂⁵³ (−1)ᵏ (ζ(k) − 1) zᵏ/k`, 52 terms of the sum, evaluated by Horner's rule
//! from the constant table `gamma_coeffs` (generated once by `tools/gamma_coeffs.py` with
//! mpmath); for `|z| ≤ ½` the neglected tail is below `2⁻¹¹³`. Then
//! * `x ∈ [1, 3/2]`, `z = x − 1`: `ln Γ(x) = S(z) − ln_1p(z)`;
//! * `x ∈ (3/2, 2]`, `z = x − 2`: with DLMF 5.5.1, `ln Γ(2 + z) = ln(1 + z) + ln Γ(1 + z) = S(z)`
//!   (the logarithms cancel exactly, so none is evaluated);
//! * `x ∈ (0, ½]`: `ln Γ(x) = ln Γ(1 + x) − ln x = (S(x) − ln_1p(x)) − ln x` (DLMF 5.5.1);
//! * `x ∈ (½, 1)`, `z = x − 1`: `ln Γ(x) = ln Γ(2 + z) − ln x = S(z) − ln x`.
//!
//! **`x ∈ (2, 20)`**: downward recurrence DLMF 5.5.1 to `y = x − n ∈ (1, 2]`,
//! `ln Γ(x) = ln Γ(y) + ln((x − 1)(x − 2)···(x − n))`, one logarithm of a product of `n ≤ 18`
//! factors, each formed from the exact input.
//!
//! **`x ≥ 20`**: the Stirling series DLMF 5.11.1 without shift,
//! `ln Γ(x) = ((x − ½) ln x − x) + (½ ln 2π + Σₖ₌₁¹⁵ B₂ₖ/(2k(2k − 1) x^(2k−1)))`; the first
//! neglected term is below `2⁻¹¹⁰` at `x = 20` and bounds the remainder (DLMF 5.11(ii)). Beyond the
//! stated domain (`x > 2¹⁰⁰⁰`) the leading part is written `(x − ½)(ln x − 1) − ½`, so that it
//! overflows to `+∞` only where ln Γ does (from about `x = 2.5·10³⁰⁵`).
//!
//! **Negative x**: for `−20 ≤ x < 0`, upward recurrence DLMF 5.5.1 to `y = x + n ∈ (1, 2]`,
//! `ln |Γ(x)| = ln Γ(y) − ln |x(x + 1)···(x + n − 1)|` (`n ≤ 21`), each factor formed from the exact
//! input; the sign of Γ is the sign of the product. For `x < −20` only, the reflection formula
//! DLMF 5.5.3, `ln |Γ(x)| = ln(π/|sin πx|) − ln Γ(1 − x)`, with `sin πx` from the exact reduction
//! `r = x − round(x)`, `|r| ≤ ½`: `|sin πr| = sin(π|r|)` for `|r| ≤ ¼` and `cos(π(½ − |r|))`
//! for `|r| > ¼` (`½ − |r|` exact), so the argument of the double-double kernel never exceeds
//! `π/4` and no `π/2` constant is involved; `sin πx = (−1)^round(x) sin πr`.
//!
//! **Γ**: `Γ(n) = (n − 1)!` exactly for the integers `1 ≤ n ≤ 23` (every factorial up to 22! is a
//! binary64 number, formed by exact binary64 products); otherwise `Γ(x) = exp(ln Γ(x))` for
//! `x > 0` and, for `−150 ≤ x < 0`, the reflection formula DLMF 5.5.3,
//! `Γ(x) = π/(sin(πx) Γ(1 − x))`, with `sin πx` as above. Below `x = −150` (outside the stated
//! domain) `Γ(x) = ±exp(ln |Γ(x)|)`, which underflows gracefully.
//!
//! **Binary64 operations** on `f64` values use path syntax (`Real::floor(v)`), never the inherent
//! methods (NUM-006, `tests/num006_source_scan.rs`).
//!
//! **Special values** (API-002, ADR-0008): NaN gives NaN; `ln |Γ|` is `+∞` at `±0`, at the
//! negative integers and at `+∞`, NaN at `−∞`; `Γ(±0) = ±∞`, `Γ(+∞) = +∞`, `Γ` is NaN at the
//! negative integers and at `−∞`; Γ overflows to `+∞` from about `x = 171.62` and for
//! `0 < x < 1/f64::MAX`. The sign of Γ (returned by [`ln_gamma_signed`]) is `±1`, NaN where Γ is
//! NaN (`−1` at `−0`). Nothing panics.

use crate::gamma_coeffs::{HALF_LN_2PI, ONE_MINUS_EULER_GAMMA, STIRLING, ZETA_SERIES};
use ferro_fidelity_real::Real;

/// The Stirling series is used from here on (ADR-0008).
const STIRLING_FROM: f64 = 20.0;
/// The reflection formula of ln |Γ| is used only below here (ADR-0008).
const REFLECT_BELOW: f64 = -20.0;
/// The series around 1 covers `[1, 3/2]`, the one around 2 `(3/2, 2]` (ADR-0008).
const SERIES_SPLIT: f64 = 1.5;
/// `2¹⁰⁰⁰`, the upper end of the stated domain of ln Γ; beyond it the Stirling leading part is
/// rearranged so that it overflows only with ln Γ.
const LN_GAMMA_DOMAIN_MAX: f64 = 1.071_508_607_186_267_3e301;
/// Γ(n) = (n − 1)! exactly for the integers n up to here (22! < 2⁵³ · 2¹⁹ is a binary64 number).
const EXACT_FACTORIAL_MAX: f64 = 23.0;
/// Γ uses the reflection formula for `x` down to here (the stated domain); below, `±exp(ln |Γ|)`.
const GAMMA_REFLECT_MIN: f64 = -150.0;
/// `|r| ≤ ¼`: `sin(π|r|)` directly; above, `cos(π(½ − |r|))`.
const QUARTER: f64 = 0.25;

fn nan<R: Real>() -> R {
    R::from_f64(f64::NAN)
}

fn inf<R: Real>() -> R {
    R::from_f64(f64::INFINITY)
}

fn dw<R: Real>(c: (f64, f64)) -> R {
    R::from_parts(c.0, c.1)
}

/// True when the integer-valued binary64 `v` is odd.
fn is_odd(v: f64) -> bool {
    v - 2.0 * Real::floor(v * 0.5) > 0.5
}

/// `S(z) = z(1 − γ) + Σₖ₌₂⁵³ (−1)ᵏ (ζ(k) − 1) zᵏ/k` (DLMF 5.7.3 without `−ln(1 + z)`), `|z| ≤ ½`.
fn zeta_series<R: Real>(z: R) -> R {
    let mut acc = R::ZERO;
    for &c in ZETA_SERIES.iter().rev() {
        acc = acc * z + dw(c);
    }
    (acc * z + dw(ONE_MINUS_EULER_GAMMA)) * z
}

/// ln Γ(y) for `y ∈ [1, 2]` by DLMF 5.7.3 around 1 or 2.
fn ln_gamma_one_two<R: Real>(y: R) -> R {
    if y <= R::from_f64(SERIES_SPLIT) {
        let z = y - R::ONE;
        zeta_series(z) - Real::ln_1p(z)
    } else {
        zeta_series(y - R::TWO)
    }
}

/// The Stirling series DLMF 5.11.1 for `x ≥ 20` (`+∞` where ln Γ overflows).
fn stirling<R: Real>(x: R) -> R {
    let w = Real::recip(x);
    let w2 = w * w;
    let mut acc = R::ZERO;
    for &c in STIRLING.iter().rev() {
        acc = acc * w2 + dw(c);
    }
    let tail = dw::<R>(HALF_LN_2PI) + acc * w;
    let ln_x = Real::ln(x);
    let v = if x.to_parts().0 <= LN_GAMMA_DOMAIN_MAX {
        ((x - R::HALF) * ln_x - x) + tail
    } else {
        (x - R::HALF) * (ln_x - R::ONE) + (tail - R::HALF)
    };
    if v.is_finite() { v } else { inf() }
}

/// ln Γ(x) for finite `x > 0`.
fn ln_gamma_positive<R: Real>(x: R) -> R {
    if x <= R::HALF {
        return (zeta_series(x) - Real::ln_1p(x)) - Real::ln(x);
    }
    if x < R::ONE {
        return zeta_series(x - R::ONE) - Real::ln(x);
    }
    if x <= R::TWO {
        return ln_gamma_one_two(x);
    }
    if x < R::from_f64(STIRLING_FROM) {
        // n = ⌈x − 2⌉ ∈ [1, 18], so that y = x − n ∈ (1, 2].
        let n = -Real::floor(R::TWO - x).to_parts().0;
        let mut p = R::ONE;
        let mut j = 1.0;
        while j <= n {
            p *= x - R::from_f64(j);
            j += 1.0;
        }
        return ln_gamma_one_two(x - R::from_f64(n)) + Real::ln(p);
    }
    stirling(x)
}

/// `(|sin πx|, sin πx < 0)` for finite non-integer `x`, from `r = x − round(x)` (module
/// documentation).
fn sin_pi<R: Real>(x: R) -> (R, bool) {
    let n = Real::round(x);
    let r = x - n;
    let a = r.abs();
    let s = if a <= R::from_f64(QUARTER) {
        Real::sin(R::PI * a)
    } else {
        Real::cos(R::PI * (R::HALF - a))
    };
    let (nh, nl) = n.to_parts();
    let odd = is_odd(nh) != is_odd(nl);
    (s, odd != (r < R::ZERO))
}

/// `(ln |Γ(x)|, sign of Γ(x))` for finite non-integer `x < 0`.
fn ln_gamma_negative<R: Real>(x: R) -> (R, R) {
    if x >= R::from_f64(REFLECT_BELOW) {
        // n = ⌊2 − x⌋ ∈ [2, 22), so that y = x + n ∈ (1, 2].
        let n = Real::floor(R::TWO - x).to_parts().0;
        let mut p = x;
        let mut j = 1.0;
        while j < n {
            p *= x + R::from_f64(j);
            j += 1.0;
        }
        let sign = if p < R::ZERO { -R::ONE } else { R::ONE };
        let v = ln_gamma_one_two(x + R::from_f64(n)) - Real::ln(p.abs());
        return (v, sign);
    }
    let (s, neg) = sin_pi(x);
    let v = Real::ln(R::PI / s) - ln_gamma_positive(R::ONE - x);
    (v, if neg { -R::ONE } else { R::ONE })
}

/// `(ln |Γ(x)|, sign of Γ(x))` (module documentation).
pub(crate) fn ln_gamma_signed<R: Real>(x: R) -> (R, R) {
    if x.is_nan() {
        return (x, x);
    }
    if x == R::ZERO {
        let neg = x.to_parts().0.is_sign_negative();
        return (inf(), if neg { -R::ONE } else { R::ONE });
    }
    if !x.is_finite() {
        return if x > R::ZERO {
            (x, R::ONE)
        } else {
            (nan(), nan())
        };
    }
    if x > R::ZERO {
        return (ln_gamma_positive(x), R::ONE);
    }
    if Real::floor(x) == x {
        return (inf(), nan());
    }
    ln_gamma_negative(x)
}

/// ln |Γ(x)| (module documentation).
pub(crate) fn ln_gamma<R: Real>(x: R) -> R {
    ln_gamma_signed(x).0
}

/// Γ(x) for finite `x > 0`.
fn gamma_positive<R: Real>(x: R) -> R {
    if x <= R::from_f64(EXACT_FACTORIAL_MAX) && Real::floor(x) == x {
        // (n − 1)! by exact binary64 products (every partial product is below 2⁵³ · 2¹⁹ and has
        // at most 53 significant bits).
        let n = x.to_parts().0;
        let mut f = 1.0;
        let mut k = 2.0;
        while k < n {
            f *= k;
            k += 1.0;
        }
        return R::from_f64(f);
    }
    Real::exp(ln_gamma_positive(x))
}

/// Γ(x) (module documentation).
pub(crate) fn gamma<R: Real>(x: R) -> R {
    if x.is_nan() {
        return x;
    }
    if x == R::ZERO {
        return if x.to_parts().0.is_sign_negative() {
            -inf::<R>()
        } else {
            inf()
        };
    }
    if !x.is_finite() {
        return if x > R::ZERO { x } else { nan() };
    }
    if x > R::ZERO {
        return gamma_positive(x);
    }
    if Real::floor(x) == x {
        return nan();
    }
    if x >= R::from_f64(GAMMA_REFLECT_MIN) {
        let (s, neg) = sin_pi(x);
        let mut v = R::PI / (s * gamma_positive(R::ONE - x));
        if !v.is_finite() {
            // Only an overflow next to a pole (|x| or |x − n| below about 1/f64::MAX, outside the
            // stated domain) gets here: the quotient of finite non-zero numbers is infinite.
            v = inf();
        }
        return if neg { -v } else { v };
    }
    let (l, sign) = ln_gamma_negative(x);
    Real::exp(l) * sign
}

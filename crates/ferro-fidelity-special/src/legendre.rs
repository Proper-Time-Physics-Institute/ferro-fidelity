// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Legendre's elliptic integrals K(k), E(k), F(φ, k), E(φ, k) and Π(φ, α², k) (modulus `k`,
//! characteristic `α²`, DLMF 19.2(ii)) through Carlson's symmetric integrals, as decided in
//! ADR-0008 (table (b), row 2) and required by NUM-008.
//!
//! **Formulas.** DLMF 19.25.1, 19.25.5, 19.25.9 and 19.25.14 with `c = csc²φ`, rewritten by the
//! homogeneity of R_F (degree −1/2), R_D and R_J (degree −3/2): multiplying every argument by
//! `sin²φ` gives
//!
//! * `F(φ, k) = sin φ · R_F(cos²φ, cos²φ + k′² sin²φ, 1)`,
//! * `E(φ, k) = F(φ, k) − (k²/3) sin³φ · R_D(cos²φ, cos²φ + k′² sin²φ, 1)`,
//! * `Π(φ, α², k) = F(φ, k) + (α²/3) sin³φ · R_J(cos²φ, cos²φ + k′² sin²φ, 1, cos²φ + (1 − α²) sin²φ)`,
//! * `K(k) = R_F(0, k′², 1)` (DLMF 19.25.1), and the complete Π as
//!   `K(k) + (α²/3) R_J(0, k′², 1, 1 − α²)` (DLMF 19.25.2, used only for |φ| > π/2),
//! * `E(k) = k′² [R_F(0, 1, k′²) + (k²/3) R_D(0, 1, k′²)]` (Carlson 1995 eq. (7) with the
//!   arguments permuted; every term non-negative, so no cancellation).
//!
//! The second argument `c − k² ∝ 1 − k² sin²φ` is formed as `cos²φ + k′² sin²φ` and the fourth
//! argument of R_J, `c − α² ∝ 1 − α² sin²φ`, as `cos²φ + (1 − α²) sin²φ`: sums of non-negative
//! terms, never a computed product subtracted from 1 (which would amplify its error by up to
//! `1/p ≈ 2²⁰` at `α² = 1 − 2⁻²⁰`). `k′² = (1 − |k|)(1 + |k|)` and `1 − α²` are formed from the
//! exact inputs (one double-word subtraction each).
//!
//! **sin φ and cos φ** are each evaluated where they are accurate in the relative sense: for
//! `φ ≤ π/4` both from the double-double sine and cosine kernel on the unreduced argument; for
//! `φ > π/4` from `t = π/2 − φ`, formed in double-word arithmetic from the three-word constant
//! [`FRAC_PI_2_3`](ferro_fidelity_real::FRAC_PI_2_3) as `((c₀ − φ) + c₁) + c₂`, with `sin φ = cos t` and `cos φ = sin t`
//! (ADR-0008, budgets citing REAL-DD-SIN-SMALL-REL-ERR).
//!
//! **Outside 0 ≤ φ ≤ π/2** (no stated bound): F, E(φ, k) and Π are odd in φ, and
//! `F(φ + mπ, k) = 2mK(k) + F(φ, k)`, likewise with E(k) (DLMF 19.2.10) and with the complete Π
//! (the integrand of DLMF 19.2.7 is even and π-periodic in θ). An
//! argument with `|φ.hi| > c₀` (the binary64 `π/2`, just below `π/2`) is reduced to
//! `r = φ − mπ`, `m = round(φ/π)`, with `mπ` formed exactly from the three words of `π/2`; `φ`
//! with `|φ.hi| ≤ c₀`, which includes the whole stated domain, is used unchanged. A double-word
//! `|r|` can still exceed π/2 by up to about half an ulp of `c₀`; that is detected exactly by the
//! sign of `t = ((c₀ − |r|) + c₁) + c₂` and handled by the reflection
//! `F(|r|) = 2K − F(π − |r|)` (likewise E and Π), so that the functions are continuous and
//! increasing across π/2.
//!
//! **Domains and special values** (API-002): a NaN argument, an infinite `φ` or `α²`, `|k| > 1`
//! (`k² > 1` is not provided) or `α² > 1` (the Cauchy principal value is out of scope, ADR-0008)
//! gives NaN. `K(0) = E(0) = π/2` (the double-double `π/2`, rounded once for f64),
//! `K(±1) = +∞`, `E(±1) = 1`, `F(0, k) = E(0, k) = Π(0, α², k) = 0` (with the sign of a zero
//! `φ`), and `Π(φ, 0, k) = F(φ, k)` bit for bit.

use crate::carlson::{rd, rf, rj};
use ferro_fidelity_real::{FRAC_PI_2_3, Real, eft::two_prod};

/// `π/4` rounded to binary64: the switch between the direct and the complementary evaluation of
/// `cos φ` (either side is accurate; the switch only has to be fixed).
const FRAC_PI_4: f64 = core::f64::consts::FRAC_PI_4;

fn nan<R: Real>() -> R {
    R::from_f64(f64::NAN)
}

fn three<R: Real>() -> R {
    R::from_f64(3.0)
}

/// `k′² = 1 − k² = (1 − |k|)(1 + |k|)`, from the exact input.
fn kp2<R: Real>(k: R) -> R {
    let a = k.abs();
    (R::ONE - a) * (R::ONE + a)
}

/// True when `k` is NaN or `|k| > 1` (outside the provided domain).
fn bad_modulus<R: Real>(k: R) -> bool {
    k.is_nan() || k.abs() > R::ONE
}

/// `(sin φ, |cos φ|, beyond)` for `0 ≤ φ`, `φ.hi ≤ c₀` (and the few ulps above `c₀` a reduction
/// can leave), each accurate in the relative sense (module documentation). `beyond` is true when
/// `φ > π/2`, decided against the three-word π/2: `t = ((c₀ − φ) + c₁) + c₂ < 0`. A double-word
/// `φ` can exceed π/2 by up to about half an ulp of `c₀` while `φ.hi ≤ c₀`; there `cos φ < 0`,
/// which `cos²φ` cannot show, so the caller reflects instead (`F(φ) = 2K − F(π − φ)`).
fn sin_cos_first_quadrant<R: Real>(phi: R) -> (R, R, bool) {
    if phi.to_parts().0 <= FRAC_PI_4 {
        let (s, c) = Real::sin_cos(phi);
        (s, c, false)
    } else {
        let [c0, c1, c2] = FRAC_PI_2_3;
        let t = ((R::from_f64(c0) - phi) + R::from_f64(c1)) + R::from_f64(c2);
        let (st, ct) = Real::sin_cos(t);
        // sin(π − φ) = sin φ and |cos(π − φ)| = |cos φ|: for t < 0 these are the sine and cosine
        // of π − φ = π/2 + |t| ≤ π/2 as well.
        (ct, st.abs(), t < R::ZERO)
    }
}

/// `φ = mπ + r`: returns `(m, r)`, with `m = 0` and `r = φ` whenever `|φ.hi| ≤ c₀`.
fn reduce_phi<R: Real>(phi: R) -> (f64, R) {
    let [c0, c1, c2] = FRAC_PI_2_3;
    let h = phi.to_parts().0;
    if h.abs() <= c0 {
        return (0.0, phi);
    }
    let m = Real::round(R::from_f64(h / core::f64::consts::PI)).to_f64();
    let mut r = phi;
    for ci in [c0, c1, c2] {
        // m·(2cᵢ) exactly: 2cᵢ is exact and two_prod returns the exact product as two words.
        let (p, e) = two_prod(m, 2.0 * ci);
        r = r - R::from_f64(p) - R::from_f64(e);
    }
    (m, r)
}

/// The arguments `(cos²φ, cos²φ + k′² sin²φ)` and `sin²φ`.
fn xy<R: Real>(s: R, c: R, kp2: R) -> (R, R, R) {
    let s2 = s * s;
    let x = c * c;
    (x, x + kp2 * s2, s2)
}

/// Evaluate an odd, quasi-periodic incomplete integral: `core(sin r, cos r)` on `|r|` with the
/// sign of `r` (reflected about π/2 when `|r| > π/2`), plus `2m · complete()` (module
/// documentation).
fn incomplete<R: Real>(phi: R, core: impl Fn(R, R) -> R, complete: impl Fn() -> R) -> R {
    let (m, r) = reduce_phi(phi);
    let negative = r.to_parts().0.is_sign_negative();
    let (s, c, beyond) = sin_cos_first_quadrant(r.abs());
    // For π/2 < |r| (by at most a few ulps of c₀), (s, c) are those of π − |r| and the integral is
    // 2·complete − core(π − |r|) (DLMF 19.2.10 with m = 1).
    let v = if beyond {
        complete().scale(2.0) - core(s, c)
    } else {
        core(s, c)
    };
    let v = if negative { -v } else { v };
    if m == 0.0 {
        v
    } else {
        v + R::from_f64(2.0 * m) * complete()
    }
}

/// `K(k) = R_F(0, k′², 1)` (DLMF 19.25.1).
pub(crate) fn ellip_k<R: Real>(k: R) -> R {
    if bad_modulus(k) {
        return nan();
    }
    if k == R::ZERO {
        return R::FRAC_PI_2;
    }
    rf(R::ZERO, kp2(k), R::ONE)
}

/// `E(k) = k′² [R_F(0, 1, k′²) + (k²/3) R_D(0, 1, k′²)]` (Carlson 1995 eq. (7), arguments
/// permuted).
pub(crate) fn ellip_e<R: Real>(k: R) -> R {
    if bad_modulus(k) {
        return nan();
    }
    if k == R::ZERO {
        return R::FRAC_PI_2;
    }
    if k.abs() == R::ONE {
        return R::ONE;
    }
    let kp2 = kp2(k);
    let k2 = k * k;
    kp2 * (rf(R::ZERO, R::ONE, kp2) + k2 / three::<R>() * rd(R::ZERO, R::ONE, kp2))
}

/// `F(φ, k) = sin φ · R_F(cos²φ, cos²φ + k′² sin²φ, 1)` (DLMF 19.25.5 by homogeneity).
pub(crate) fn ellip_f<R: Real>(phi: R, k: R) -> R {
    if bad_modulus(k) || !phi.is_finite() {
        return nan();
    }
    let kp2 = kp2(k);
    incomplete(phi, |s, c| f_core(s, c, kp2), || rf(R::ZERO, kp2, R::ONE))
}

fn f_core<R: Real>(s: R, c: R, kp2: R) -> R {
    let (x, y, _) = xy(s, c, kp2);
    s * rf(x, y, R::ONE)
}

/// `E(φ, k) = F(φ, k) − (k²/3) sin³φ · R_D(cos²φ, cos²φ + k′² sin²φ, 1)` (DLMF 19.25.9 by
/// homogeneity).
pub(crate) fn ellip_einc<R: Real>(phi: R, k: R) -> R {
    if bad_modulus(k) || !phi.is_finite() {
        return nan();
    }
    let kp2 = kp2(k);
    let k2 = k * k;
    incomplete(
        phi,
        |s, c| {
            let (x, y, s2) = xy(s, c, kp2);
            let f = s * rf(x, y, R::ONE);
            f - k2 / three::<R>() * (s2 * s) * rd(x, y, R::ONE)
        },
        || ellip_e(k),
    )
}

/// `Π(φ, α², k) = F(φ, k) + (α²/3) sin³φ · R_J(cos²φ, cos²φ + k′² sin²φ, 1,
/// cos²φ + (1 − α²) sin²φ)` (DLMF 19.25.14 by homogeneity).
pub(crate) fn ellip_pi<R: Real>(phi: R, alpha2: R, k: R) -> R {
    if bad_modulus(k) || !phi.is_finite() || !alpha2.is_finite() || alpha2 > R::ONE {
        return nan();
    }
    let kp2 = kp2(k);
    let one_m_a2 = R::ONE - alpha2;
    let a2_3 = alpha2 / three::<R>();
    incomplete(
        phi,
        |s, c| {
            let (x, y, s2) = xy(s, c, kp2);
            let f = s * rf(x, y, R::ONE);
            if alpha2 == R::ZERO {
                return f;
            }
            let p = x + one_m_a2 * s2;
            f + a2_3 * (s2 * s) * rj(x, y, R::ONE, p)
        },
        || {
            let kk = rf(R::ZERO, kp2, R::ONE);
            if alpha2 == R::ZERO {
                kk
            } else {
                kk + a2_3 * rj(R::ZERO, kp2, R::ONE, one_m_a2)
            }
        },
    )
}

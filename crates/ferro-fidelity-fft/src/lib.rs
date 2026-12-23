// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Fast Fourier transform over [`Real`] (layer L2, ADR-0015, DEP-016).
//!
//! The discrete Fourier transform of complex data of any length `1 ≤ n ≤ N_max`, on split real
//! and imaginary caller slices, in place:
//!
//! * `forward` computes `X_k = Σⱼ xⱼ ωₙ^(jk)`, `ωₙ = e^(−2πi/n)`, unscaled;
//! * `inverse` computes `xⱼ = (1/n) Σₖ X_k ωₙ^(−jk)` (founder decision Q4, ADR-0015 E1).
//!
//! **Algorithms.** For `n = 2^k` (`k ≤ 30`) an iterative radix-2 decimation-in-time transform:
//! the bit-reversal permutation, then stages of increasing length, each butterfly
//! `(a, b) ← (a + w·b, a − w·b)` with the complex product `(wᵣbᵣ − wᵢbᵢ, wᵣbᵢ + wᵢbᵣ)`, each
//! product rounded, then the difference and the sum. For every other `n ≤ 2^29` Bluestein's
//! chirp-z algorithm through a radix-2 convolution of length `m`, the smallest power of two with
//! `m ≥ 2n − 1` (founder decision Q1). Both orders are fixed (ADR-0015, "Radix-2 algorithm" and
//! "Bluestein's algorithm"); the calibration model replays them and the digest pins them.
//!
//! **Plans.** [`Plan::new`] fills a caller plan slice of [`plan_len`]`(n)` reals: the twiddle
//! table, and for Bluestein the chirp `cⱼ = e^(−πi j²/n)` and `B = DFT_m` of the conjugate chirp.
//! Every twiddle and chirp is generated directly, never by recurrence: the angle is reduced exactly
//! in integers to an octant, `θ = π_DD × (p′/(4·den))` is formed in double-double and
//! `DoubleDouble::sin_cos(θ)` is rounded to the backend with `from_parts`; `θ = 0` gives exactly
//! `(1, 0)` and `θ = π/4` the correctly rounded `√½` (ADR-0015 amendment of 2026-12-22, F-1 and
//! F-3). `B` is computed in double-double by the radix-2 algorithm and rounded once to the
//! backend; for that, [`Plan::new`] also takes the caller's work slice of [`work_len`]`(n)` reals
//! as scratch (ADR-0015 amendment of 2026-12-22, ROADMAP 8.3).
//!
//! **Error bound and domain** (NUM-040): in the relative 2-norm over the whole vector, for finite
//! inputs with `max |xⱼ| ≤` [`Plan::input_limit`] (no overflow) and no product below the normal
//! range (no underflow),
//!
//! * radix-2: `ε₂(n) = log₂ n · η / (1 − log₂ n · η)`, `η = μ + γ₄(√2 + μ)` (Higham 2002,
//!   Theorem 24.2, 2nd ed.; checked against the restatement in Brisebarre et al., ACM TOMS
//!   46(2), 2020, Theorem 3, ADR-0015 amendment of 2026-12-22), `μ` the
//!   twiddle error;
//! * Bluestein: `ε_B = G_n(1 + κ)e₄ + κ`, the complete expression of ADR-0015's amendment (F-5),
//!   about `G_n · (2 log₂ m + 4) · η` with `G_n = ‖B‖∞/√n` between 2.03 and 2.45 for the
//!   registered lengths;
//! * the inverse adds the error σ of the 1/n scale (0 for `n = 2^k`).
//!
//! The constants of f64 and double-double and the value of every bound per registered length are
//! in `tests/vectors/fft.toml` (rows `FFT-<B>-N<n>-FWD-BOUND`, `-RT-BOUND`). Outside the
//! no-underflow hypothesis the bound gains the absolute term τ (rows `FFT-<B>-N<n>-TAU`).
//! NaN and infinities propagate by IEEE arithmetic without a panic. f128 builds without a stated
//! bound; dual numbers transform their derivative parts exactly as plain data (ADR-0015, Dual
//! numbers).
//!
//! **Determinism** (NUM-006, NUM-041): round to nearest, no reassociation, the fixed orders above,
//! no CPU-feature dispatch and no fused multiply-add anywhere: [`FMA_SITES`] is empty and a source
//! scan checks it (`tests/num041_fma_sites.rs`).
//!
//! The crate is `no_std` without `alloc`, with the same `std` and `libm` features as
//! `ferro-fidelity-real` (forwarded, changing no result), and builds for wasm32 (DEP-016). No
//! function panics or allocates (API-010).
//!
//! ```
//! use ferro_fidelity_fft::{plan_len, work_len, Plan};
//!
//! let n = 12; // not a power of two: Bluestein
//! let mut plan = vec![0.0_f64; plan_len(n).unwrap()];
//! let mut work = vec![0.0_f64; work_len(n).unwrap()];
//! let plan = Plan::new(n, &mut plan, &mut work).unwrap();
//! let x: Vec<f64> = (0..n).map(|j| f64::from(u8::try_from(j).unwrap())).collect();
//! let (mut re, mut im) = (x.clone(), vec![0.0; n]);
//! plan.forward(&mut re, &mut im, &mut work).unwrap();
//! plan.inverse(&mut re, &mut im, &mut work).unwrap();
//! for (a, b) in re.iter().zip(&x) {
//!     assert!((a - b).abs() <= 1e-13 * 12.0);
//! }
//! ```

#![no_std]

// No `extern crate std` or `alloc`: nothing in this crate needs them, and the `std` feature only
// forwards to `ferro-fidelity-real/std`, changing no result.

mod plan;
mod transform;

pub use ferro_fidelity_real::{DoubleDouble, Real};
pub use plan::Plan;

/// The sites of the crate allowed to call a fused multiply-add (`mul_add`, `fma` or an FMA
/// intrinsic), each as `"<file under src/>::<enclosing fn>"` (NUM-041; ADR-0015 G1). Empty: the
/// crate fuses nothing, and a source check (`tests/num041_fma_sites.rs`, row
/// FFT-FMA-SITES-MISMATCHES) fails on any call. The list covers this crate's own source only: the
/// double-double arithmetic of `ferro-fidelity-real` fuses internally, under that crate's rules.
pub const FMA_SITES: &[&str] = &[];

/// The largest power-of-two length, `2^30` (ADR-0015, Upper limit).
pub const MAX_LEN_POW2: usize = 1 << 30;

/// The largest length that is not a power of two, `2^29` (its Bluestein length is at most `2^30`).
pub const MAX_LEN_OTHER: usize = 1 << 29;

/// An invalid input, returned before any write to a caller slice (API-010).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FftError {
    /// `n = 0`.
    ZeroLength,
    /// `n` above [`MAX_LEN_POW2`] (a power of two) or [`MAX_LEN_OTHER`] (any other `n`).
    TooLong,
    /// The real and imaginary slices are not both of length `n`.
    LengthMismatch,
    /// The plan slice is shorter than [`plan_len`]`(n)`.
    PlanShort,
    /// The work slice is shorter than [`work_len`]`(n)`.
    WorkShort,
}

impl core::fmt::Display for FftError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::ZeroLength => "zero length",
            Self::TooLong => "length above the limit",
            Self::LengthMismatch => "data slices not of length n",
            Self::PlanShort => "plan slice too short",
            Self::WorkShort => "work slice too short",
        })
    }
}

/// Bluestein's convolution length for `n` (not a power of two, `n ≤ MAX_LEN_OTHER`): the smallest
/// power of two `m ≥ 2n − 1`.
fn conv_len(n: usize) -> Option<usize> {
    n.checked_mul(2)?
        .checked_sub(1)?
        .checked_next_power_of_two()
}

/// Checks `n` and returns `(m, algorithm is radix-2)`, `m = n` for radix-2.
fn lengths(n: usize) -> Result<(usize, bool), FftError> {
    if n == 0 {
        return Err(FftError::ZeroLength);
    }
    if n.is_power_of_two() {
        return if n <= MAX_LEN_POW2 {
            Ok((n, true))
        } else {
            Err(FftError::TooLong)
        };
    }
    if n > MAX_LEN_OTHER {
        return Err(FftError::TooLong);
    }
    conv_len(n).map(|m| (m, false)).ok_or(FftError::TooLong)
}

/// The plan length for `n`, in reals: `n` for `n = 2^k`; `3m + 2n` otherwise (`m` Bluestein's
/// convolution length); `None` for `n = 0` or `n` above the limit (API-010). Computed with checked
/// arithmetic, so it never overflows `usize` (wasm32 included).
#[must_use]
pub fn plan_len(n: usize) -> Option<usize> {
    let (m, radix2) = lengths(n).ok()?;
    if radix2 {
        Some(n)
    } else {
        m.checked_mul(3)?.checked_add(n.checked_mul(2)?)
    }
}

/// The work length for `n`, in reals: `0` for `n = 2^k`; `2m` otherwise; `None` for `n = 0` or
/// `n` above the limit (API-010).
#[must_use]
pub fn work_len(n: usize) -> Option<usize> {
    let (m, radix2) = lengths(n).ok()?;
    if radix2 { Some(0) } else { m.checked_mul(2) }
}

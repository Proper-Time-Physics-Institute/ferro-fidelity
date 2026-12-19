// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Report-only sweeps (API-008, NUM-039): run a function or kernel over an input set and return
//! the largest measure, the input that produced it, the input count and the NaN count. A sweep
//! asserts nothing; a test compares its report with a registered vector.

use astro_float::BigFloat;
use ferro_fidelity_fixed::{FixedPoint, Rounding};
use ferro_fidelity_real::DoubleDouble;

use crate::measures::{lsb_error_f64, rel_u2, ulps_binade, ulps_spacing};
use crate::rational::Rational;

/// Unary fixed-point sweeps are exhaustive for formats of at most this many bits (API-008).
pub const UNARY_EXHAUSTIVE_MAX_WIDTH: u32 = 16;
/// Binary fixed-point sweeps are exhaustive for formats of at most this many bits (API-008).
pub const BINARY_EXHAUSTIVE_MAX_WIDTH: u32 = 8;

/// The result of a sweep. `max` is the largest measure over the inputs whose measure is not NaN
/// (0 when there is none), `worst` the first input that reached it (`None` when there is none),
/// `count` the number of inputs and `nan_count` the number whose measure was NaN (for fixed point,
/// also the inputs whose exact value the caller declined to give).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report<I> {
    /// The largest measure that is not NaN.
    pub max: f64,
    /// The first input that produced `max`.
    pub worst: Option<I>,
    /// The number of inputs.
    pub count: u64,
    /// The number of inputs whose measure was NaN or undefined.
    pub nan_count: u64,
}

impl<I: Copy> Report<I> {
    /// An empty report.
    #[must_use]
    pub fn new() -> Self {
        Self {
            max: 0.0,
            worst: None,
            count: 0,
            nan_count: 0,
        }
    }

    /// Record the measure `m` of `input`. A strictly larger measure replaces the worst input, so
    /// the first input to reach the maximum is kept.
    pub fn see(&mut self, input: I, m: f64) {
        self.count += 1;
        if m.is_nan() {
            self.nan_count += 1;
        } else if self.worst.is_none() || m > self.max {
            self.max = m;
            self.worst = Some(input);
        }
    }
}

impl<I: Copy> Default for Report<I> {
    fn default() -> Self {
        Self::new()
    }
}

/// The f64 measure a sweep reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F64Measure {
    /// [`ulps_binade`] (the default measure).
    UlpsBinade,
    /// [`ulps_spacing`].
    UlpsSpacing,
}

/// `SplitMix64` (Steele, Lea and Flood, OOPSLA 2014), the generator of the workspace's digest tests:
/// a deterministic stream of 64-bit words from a seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// A generator with the given seed.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next 64-bit word.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// `count` binary64 numbers drawn by `SplitMix64` from `seed`, uniform in `[lo, hi]`: each is
/// `lo + (hi − lo) · u` with `u = k · 2⁻⁵³` for a drawn 53-bit integer `k` (IEEE basic operations
/// only, so the same on every target). If `hi − lo` overflows, the draws are not finite.
#[must_use]
pub fn draws_f64(seed: u64, count: usize, lo: f64, hi: f64) -> Vec<f64> {
    let mut g = SplitMix64::new(seed);
    let scale = f64::from_bits(0x3ca0_0000_0000_0000); // 2^-53
    (0..count)
        .map(|_| {
            let k = g.next_u64() >> 11;
            // k < 2^53, so the conversion is exact: split into two 32-bit halves.
            let hi32 = f64::from(u32::try_from(k >> 32).unwrap_or(0));
            let lo32 = f64::from(u32::try_from(k & 0xffff_ffff).unwrap_or(0));
            let u = hi32.mul_add(f64::from_bits(0x41f0_0000_0000_0000), lo32) * scale; // 2^32
            (hi - lo).mul_add(u, lo)
        })
        .collect()
}

/// Run `f` over `inputs` and measure each result against `exact(x)` with `measure`.
pub fn sweep_f64<F, E>(inputs: &[f64], measure: F64Measure, mut f: F, mut exact: E) -> Report<f64>
where
    F: FnMut(f64) -> f64,
    E: FnMut(f64) -> BigFloat,
{
    let mut report = Report::new();
    for &x in inputs {
        let (y, t) = (f(x), exact(x));
        let m = match measure {
            F64Measure::UlpsBinade => ulps_binade(y, &t),
            F64Measure::UlpsSpacing => ulps_spacing(y, &t),
        };
        report.see(x, m);
    }
    report
}

/// Run `f` over `inputs` and measure each double-double result against `exact(x)` with
/// [`rel_u2`].
pub fn sweep_dd<F, E>(inputs: &[DoubleDouble], mut f: F, mut exact: E) -> Report<DoubleDouble>
where
    F: FnMut(DoubleDouble) -> DoubleDouble,
    E: FnMut(DoubleDouble) -> BigFloat,
{
    let mut report = Report::new();
    for &x in inputs {
        let (y, t) = (f(x), exact(x));
        report.see(x, rel_u2(y, &t));
    }
    report
}

/// The inputs of a fixed-point sweep.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FixedInputs<I> {
    /// Every input: every value of the format (unary, at most
    /// [`UNARY_EXHAUSTIVE_MAX_WIDTH`] bits) or every pair (binary, at most
    /// [`BINARY_EXHAUSTIVE_MAX_WIDTH`] bits).
    Exhaustive,
    /// The caller's inputs, in order.
    Grid(Vec<I>),
    /// `count` inputs drawn by `SplitMix64` from `seed`, each raw integer wrapped into the format.
    Draws {
        /// The `SplitMix64` seed.
        seed: u64,
        /// The number of inputs.
        count: usize,
    },
}

/// Why a sweep did not run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SweepError {
    /// An exhaustive sweep was asked for a format wider than the limit.
    TooWide {
        /// The format's width in bits.
        width: u32,
        /// The largest width an exhaustive sweep of this arity accepts.
        limit: u32,
    },
}

impl core::fmt::Display for SweepError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TooWide { width, limit } => write!(
                f,
                "an exhaustive sweep needs a format of at most {limit} bits, this one has {width}"
            ),
        }
    }
}

impl std::error::Error for SweepError {}

/// Every value of `T`, in raw order.
fn every<T: FixedPoint>() -> Vec<T> {
    (T::MIN.to_raw()..=T::MAX.to_raw())
        .filter_map(T::from_raw)
        .collect()
}

/// A value of `T` from a drawn word, wrapped into the format.
fn drawn<T: FixedPoint>(g: &mut SplitMix64) -> T {
    T::wrapping_from_raw(i128::from(g.next_u64()))
}

fn measure_into<I: Copy, T: FixedPoint>(
    reports: &mut [Report<I>; 4],
    input: I,
    results: impl Fn(Rounding) -> T,
    exact: Option<&Rational>,
) {
    for (report, mode) in reports.iter_mut().zip(Rounding::ALL) {
        let m = exact.map_or(f64::NAN, |t| lsb_error_f64(results(mode), t));
        report.see(input, m);
    }
}

/// Run a unary fixed-point kernel over `inputs` in each rounding mode and report its LSB error
/// ([`lsb_error_f64`]) against `exact(x)`, one report per mode in the order of
/// [`Rounding::ALL`]. `exact` may return `None` for an input where the operation is undefined;
/// that input counts as NaN.
///
/// # Errors
/// [`SweepError::TooWide`] for an exhaustive sweep of a format wider than
/// [`UNARY_EXHAUSTIVE_MAX_WIDTH`] bits.
pub fn sweep_fixed_unary<T, K, E>(
    inputs: FixedInputs<T>,
    mut kernel: K,
    mut exact: E,
) -> Result<[Report<T>; 4], SweepError>
where
    T: FixedPoint,
    K: FnMut(T, Rounding) -> T,
    E: FnMut(T) -> Option<Rational>,
{
    let xs = match inputs {
        FixedInputs::Exhaustive => {
            if T::WIDTH > UNARY_EXHAUSTIVE_MAX_WIDTH {
                return Err(SweepError::TooWide {
                    width: T::WIDTH,
                    limit: UNARY_EXHAUSTIVE_MAX_WIDTH,
                });
            }
            every::<T>()
        }
        FixedInputs::Grid(v) => v,
        FixedInputs::Draws { seed, count } => {
            let mut g = SplitMix64::new(seed);
            (0..count).map(|_| drawn::<T>(&mut g)).collect()
        }
    };
    let mut reports = [Report::new(); 4];
    for x in xs {
        let t = exact(x);
        let results: Vec<T> = Rounding::ALL.iter().map(|&m| kernel(x, m)).collect();
        measure_into(&mut reports, x, |m| pick(&results, m, x), t.as_ref());
    }
    Ok(reports)
}

/// Run a binary fixed-point kernel over `inputs` in each rounding mode and report its LSB error
/// against `exact(x, y)`, one report per mode in the order of [`Rounding::ALL`]. `exact` may
/// return `None` where the operation is undefined (a zero divisor, say); that pair counts as NaN.
///
/// # Errors
/// [`SweepError::TooWide`] for an exhaustive sweep of a format wider than
/// [`BINARY_EXHAUSTIVE_MAX_WIDTH`] bits.
pub fn sweep_fixed_binary<T, K, E>(
    inputs: FixedInputs<(T, T)>,
    mut kernel: K,
    mut exact: E,
) -> Result<[Report<(T, T)>; 4], SweepError>
where
    T: FixedPoint,
    K: FnMut(T, T, Rounding) -> T,
    E: FnMut(T, T) -> Option<Rational>,
{
    let pairs = match inputs {
        FixedInputs::Exhaustive => {
            if T::WIDTH > BINARY_EXHAUSTIVE_MAX_WIDTH {
                return Err(SweepError::TooWide {
                    width: T::WIDTH,
                    limit: BINARY_EXHAUSTIVE_MAX_WIDTH,
                });
            }
            let all = every::<T>();
            all.iter()
                .flat_map(|&x| all.iter().map(move |&y| (x, y)))
                .collect()
        }
        FixedInputs::Grid(v) => v,
        FixedInputs::Draws { seed, count } => {
            let mut g = SplitMix64::new(seed);
            (0..count)
                .map(|_| {
                    let x = drawn::<T>(&mut g);
                    (x, drawn::<T>(&mut g))
                })
                .collect()
        }
    };
    let mut reports = [Report::new(); 4];
    for (x, y) in pairs {
        let t = exact(x, y);
        let results: Vec<T> = Rounding::ALL.iter().map(|&m| kernel(x, y, m)).collect();
        measure_into(&mut reports, (x, y), |m| pick(&results, m, x), t.as_ref());
    }
    Ok(reports)
}

/// The result for `mode` from the per-mode results (in the order of [`Rounding::ALL`]).
fn pick<T: FixedPoint>(results: &[T], mode: Rounding, fallback: T) -> T {
    Rounding::ALL
        .iter()
        .position(|&m| m == mode)
        .and_then(|i| results.get(i))
        .copied()
        .unwrap_or(fallback)
}

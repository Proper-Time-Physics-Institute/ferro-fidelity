// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Speed of the portable f64 path (the pinned pure-Rust `libm` crate behind `Real for f64`,
//! ADR-0008 option B2, NUM-004) against the platform libm (the inherent `f64` methods of `std`),
//! ROADMAP step 4.1b. Results and method: `docs/validation/f64-libm-benchmark.md`.
//!
//! Not a test and not part of any CI tier: a `harness = false` bench target, built by
//! `cargo clippy --all-targets` but run only on request:
//!
//! ```text
//! cargo bench -p ferro-fidelity-real --bench f64_libm_vs_std            # every function
//! cargo bench -p ferro-fidelity-real --bench f64_libm_vs_std -- exp     # names containing "exp"
//! ```
//!
//! This file lives under `benches/`, outside `src/`, so the NUM-004 and NUM-006 source scans
//! (which cover the library sources only) do not apply to it: calling the inherent `f64` methods
//! is its purpose. Nothing here is linked into the library.
//!
//! Method. Each function gets `N` inputs drawn once from a fixed seeded distribution (`SplitMix64`,
//! seed `SEED` plus the row index; domains in `rows`). A sample times `PASSES` passes over the
//! inputs, each call wrapped in [`black_box`] on its input and its result, so calls are independent
//! (throughput, not latency) and nothing is hoisted or vectorised. After `WARMUP` discarded
//! samples, `SAMPLES` samples of the two paths alternate (which path goes first alternates too),
//! so slow drift in machine load hits both alike. Printed per function: the median ns/call of each
//! path with its interquartile range, the median of the per-sample ratios libm/std with its
//! interquartile range, and how many of the `N` results differ in their bits between the paths.
//! The `dd_exp` row is a scale reference: double-double `exp` against `std` f64 `exp` (its last
//! column counts double-double results whose leading part differs from `std`).

use std::hint::black_box;
use std::time::Instant;

use ferro_fidelity_real::{DoubleDouble, Real};

/// Inputs per function.
const N_U32: u32 = 1024;
const N: usize = N_U32 as usize;
/// Passes over the inputs per sample (`N · PASSES` calls per sample).
const PASSES: u32 = 16;
/// Discarded warm-up samples per path.
const WARMUP: usize = 10;
/// Timed samples per path.
const SAMPLES: usize = 201;
/// Base seed of the input generator.
const SEED: u64 = 0x4F1B_0D5E_ED00_2026;

/// `SplitMix64` (Steele, Lea and Flood 2014), enough for reproducible benchmark inputs.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform on `[0, 1)` with 52 random bits.
    fn unit(&mut self) -> f64 {
        f64::from_bits(0x3FF0_0000_0000_0000 | (self.next_u64() >> 12)) - 1.0
    }

    /// Uniform on `[lo, hi)`.
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.unit().mul_add(hi - lo, lo)
    }
}

/// Input distribution of one argument.
#[derive(Clone, Copy)]
enum Dist {
    /// Uniform on `[lo, hi)`.
    Uniform(f64, f64),
    /// `2^u` with `u` uniform on `[lo, hi)` (log-uniform, for logarithms and roots).
    LogUniform(f64, f64),
}

impl Dist {
    fn draw(self, rng: &mut SplitMix64) -> f64 {
        match self {
            Self::Uniform(lo, hi) => rng.uniform(lo, hi),
            Self::LogUniform(lo, hi) => rng.uniform(lo, hi).exp2(),
        }
    }

    fn describe(self) -> String {
        match self {
            Self::Uniform(lo, hi) => format!("U[{lo}, {hi})"),
            Self::LogUniform(lo, hi) => format!("2^U[{lo}, {hi})"),
        }
    }
}

/// Order statistics of a sample.
struct Summary {
    q1: f64,
    median: f64,
    q3: f64,
}

/// Quartiles by the nearest-rank rule (the sample size is odd, so the median is a sample value).
fn summary(mut v: Vec<f64>) -> Summary {
    v.sort_by(f64::total_cmp);
    let at = |num: usize| v.get(num * (v.len() - 1) / 4).copied().unwrap_or(f64::NAN);
    Summary {
        q1: at(1),
        median: at(2),
        q3: at(3),
    }
}

/// ns per call of `f` over `inputs`, one sample.
fn time<T: Copy, R>(inputs: &[T], f: &impl Fn(T) -> R) -> f64 {
    let start = Instant::now();
    for _ in 0..PASSES {
        for &x in inputs {
            black_box(f(black_box(x)));
        }
    }
    start.elapsed().as_secs_f64() * 1e9 / f64::from(PASSES * N_U32)
}

/// One table row: times both paths, alternating, and prints the result.
fn row<T: Copy, R>(
    name: &str,
    domain: &str,
    inputs: &[T],
    ours: impl Fn(T) -> R,
    platform: impl Fn(T) -> f64,
    differ: usize,
) {
    for _ in 0..WARMUP {
        black_box(time(inputs, &ours));
        black_box(time(inputs, &platform));
    }
    let mut a = Vec::with_capacity(SAMPLES);
    let mut b = Vec::with_capacity(SAMPLES);
    let mut r = Vec::with_capacity(SAMPLES);
    for s in 0..SAMPLES {
        let (ta, tb) = if s % 2 == 0 {
            let ta = time(inputs, &ours);
            (ta, time(inputs, &platform))
        } else {
            let tb = time(inputs, &platform);
            (time(inputs, &ours), tb)
        };
        a.push(ta);
        b.push(tb);
        r.push(ta / tb);
    }
    let (a, b, r) = (summary(a), summary(b), summary(r));
    println!(
        "| {name} | {domain} | {:.2} [{:.2}, {:.2}] | {:.2} [{:.2}, {:.2}] | {:.2} [{:.2}, {:.2}] | {differ} |",
        a.median, a.q1, a.q3, b.median, b.q1, b.q3, r.median, r.q1, r.q3
    );
}

/// Number of results whose bits differ between the two paths.
fn count_differ<T: Copy>(inputs: &[T], f: impl Fn(T) -> f64, g: impl Fn(T) -> f64) -> usize {
    inputs
        .iter()
        .filter(|&&x| f(x).to_bits() != g(x).to_bits())
        .count()
}

/// True when the row `name` is selected by the command-line `filter`.
fn selected(filter: Option<&str>, name: &str) -> bool {
    filter.is_none_or(|f| name.contains(f))
}

/// A benchmark row with one argument (`ours` and `platform` are function items, so each is
/// monomorphised and called directly, never through a pointer).
fn unary(
    k: u64,
    name: &str,
    [d]: [Dist; 1],
    ours: impl Fn(f64) -> f64 + Copy,
    platform: impl Fn(f64) -> f64 + Copy,
) {
    let mut rng = SplitMix64(SEED.wrapping_add(k));
    let inputs: Vec<f64> = (0..N).map(|_| d.draw(&mut rng)).collect();
    let differ = count_differ(&inputs, ours, platform);
    row(name, &d.describe(), &inputs, ours, platform, differ);
}

/// A benchmark row with two arguments drawn independently.
fn binary(
    k: u64,
    name: &str,
    d: [Dist; 2],
    ours: impl Fn(f64, f64) -> f64 + Copy,
    platform: impl Fn(f64, f64) -> f64 + Copy,
) {
    let mut rng = SplitMix64(SEED.wrapping_add(k));
    let inputs: Vec<(f64, f64)> = (0..N)
        .map(|_| (d[0].draw(&mut rng), d[1].draw(&mut rng)))
        .collect();
    let o = |(x, y)| ours(x, y);
    let p = |(x, y)| platform(x, y);
    let differ = count_differ(&inputs, o, p);
    let domain = format!("{} × {}", d[0].describe(), d[1].describe());
    row(name, &domain, &inputs, o, p, differ);
}

/// `fma`: three arguments drawn independently from `d`.
fn fma_row(k: u64, d: Dist) {
    let mut rng = SplitMix64(SEED.wrapping_add(k));
    let inputs: Vec<(f64, f64, f64)> = (0..N)
        .map(|_| (d.draw(&mut rng), d.draw(&mut rng), d.draw(&mut rng)))
        .collect();
    let o = |(a, b, c): (f64, f64, f64)| <f64 as Real>::mul_add(a, b, c);
    let p = |(a, b, c): (f64, f64, f64)| f64::mul_add(a, b, c);
    let differ = count_differ(&inputs, o, p);
    let domain = format!("{0} × {0} × {0}", d.describe());
    row("fma", &domain, &inputs, o, p, differ);
}

/// Scale reference: double-double `exp` (column "libm") against `std` f64 `exp`, same inputs.
fn dd_exp_row(k: u64, d: Dist) {
    let mut rng = SplitMix64(SEED.wrapping_add(k));
    let inputs: Vec<(DoubleDouble, f64)> = (0..N)
        .map(|_| {
            let x = d.draw(&mut rng);
            (DoubleDouble::from_f64(x), x)
        })
        .collect();
    let o = |(x, _): (DoubleDouble, f64)| <DoubleDouble as Real>::exp(x);
    let p = |(_, x): (DoubleDouble, f64)| f64::exp(x);
    let differ = inputs
        .iter()
        .filter(|&&i| o(i).to_f64().to_bits() != p(i).to_bits())
        .count();
    row("dd_exp", &d.describe(), &inputs, o, p, differ);
}

/// One row per function: `unary` or `binary`, the seed offset, the name, then the distribution of
/// each argument.
macro_rules! rows {
    ($filter:expr; $($kind:ident $k:literal $f:ident $($d:expr),+;)*) => {$(
        if selected($filter, stringify!($f)) {
            $kind($k, stringify!($f), [$($d),+], <f64 as Real>::$f, f64::$f);
        }
    )*};
}

fn main() {
    use Dist::{LogUniform as L, Uniform as U};
    const PI: f64 = core::f64::consts::PI;
    let filter = std::env::args().skip(1).find(|a| !a.starts_with('-'));
    let filter = filter.as_deref();
    println!(
        "{N} inputs per function, {PASSES} passes per sample, {WARMUP} warm-up and {SAMPLES} timed \
         samples per path, seed {SEED:#x}"
    );
    println!(
        "| function | inputs | libm ns/call median [q1, q3] | std ns/call median [q1, q3] | \
         ratio libm/std median [q1, q3] | results differing (of {N}) |"
    );
    println!("|---|---|---|---|---|---|");
    rows! { filter;
        unary 1 sqrt L(-30.0, 30.0);
        unary 2 sin U(-PI, PI);
        unary 3 cos U(-PI, PI);
        unary 4 tan U(-1.5, 1.5);
        unary 5 asin U(-1.0, 1.0);
        unary 6 acos U(-1.0, 1.0);
        unary 7 atan U(-10.0, 10.0);
        binary 8 atan2 U(-10.0, 10.0), U(-10.0, 10.0);
        unary 9 exp U(-50.0, 50.0);
        unary 10 exp_m1 U(-2.0, 2.0);
        unary 11 exp2 U(-50.0, 50.0);
        unary 12 ln L(-30.0, 30.0);
        unary 13 ln_1p U(-0.5, 2.0);
        unary 14 log2 L(-30.0, 30.0);
        unary 15 log10 L(-30.0, 30.0);
        binary 16 powf U(0.1, 10.0), U(-10.0, 10.0);
        binary 17 hypot U(-1000.0, 1000.0), U(-1000.0, 1000.0);
        unary 18 sinh U(-20.0, 20.0);
        unary 19 cosh U(-20.0, 20.0);
        unary 20 tanh U(-5.0, 5.0);
        unary 21 asinh U(-100.0, 100.0);
        unary 22 acosh U(1.0, 100.0);
        unary 23 atanh U(-0.99, 0.99);
        unary 24 cbrt U(-1000.0, 1000.0);
    }
    if selected(filter, "fma") {
        fma_row(25, U(-1.0, 1.0));
    }
    if selected(filter, "dd_exp") {
        dd_exp_row(26, U(-50.0, 50.0));
    }
}

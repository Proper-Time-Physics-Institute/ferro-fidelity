<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# f64 path: pinned `libm` against the platform libm

ROADMAP step 4.1b. [ADR-0008](../adr/0008-elementary-and-special-functions.md) (option B2) takes
every f64 function beyond `+ − × ÷` from the pure-Rust `libm` crate, pinned to `=0.2.16`, instead
of the platform's libm, and accepts the speed cost "pending measurement"; NUM-004 notes ask for
the f64 cost against the `std` path. This page reports that measurement. It decides nothing: whether
the cost is acceptable is the maintainer's call.

## Method

* **Harness:** `crates/ferro-fidelity-real/benches/f64_libm_vs_std.rs`, a `harness = false` bench
  target with no new dependency (`std::hint::black_box`, `std::time::Instant`). No CI tier runs it;
  `cargo clippy --all-targets` compiles it. Run it with
  `cargo bench -p ferro-fidelity-real --bench f64_libm_vs_std` (append `-- <name>` to select rows).
* **Paths compared:** "libm" is the `Real for f64` method (`<f64 as Real>::sin`, which calls
  `libm::sin`); "std" is the inherent `f64` method (`f64::sin`), which on x86_64 Linux calls the
  system C library's libm. Both are passed as function items, so each is monomorphised and called
  directly. The bench lives under `benches/`, outside `src/`: the NUM-004 scan covers
  `src/f64_impl.rs`, `src/f64_math.rs` and `src/eft.rs` only, and the NUM-006 scan covers
  `ferro-fidelity-special/src/` only, so neither applies to it and neither was changed. Nothing in
  `benches/` is linked into the library.
* **Inputs:** 1024 per function, drawn once from SplitMix64 with seed `0x4F1B0D5EED002026` plus the
  row index, from the distributions in the table (`U[a, b)` uniform; `2^U[a, b)` log-uniform;
  binary and ternary functions draw each argument independently). Typical domains were chosen, away
  from special cases and huge-argument reduction.
* **Timing:** a sample is 16 passes over the 1024 inputs (16 384 calls), each call with
  `black_box` on its input and result, so calls are independent: this is throughput, not latency,
  and includes the loop overhead (about 1.4 ns per call, see `sqrt`, a single instruction on both
  paths). Per function, 10 warm-up samples per path are discarded, then 201 samples of each path
  alternate (the first path alternates too), so drift in load affects both alike. A run reports
  per path the median ns/call with its interquartile range, and the median of the 201 paired
  per-sample ratios libm/std.
* **Runs:** 5 runs, 20 s apart, of the same release binary, pinned with `taskset -c 8` to one
  logical CPU of a performance core. The table gives, per function, the median of the 5 run medians
  and in brackets the smallest and largest run median.
* **Bit differences:** the last column counts inputs (of 1024) where the two paths return
  different bits. It is deterministic; accuracy of the libm path against an oracle is tested
  separately (NUM-004 vectors `REAL-F64-*-ULP`).

## Machine

| | |
|---|---|
| CPU | 13th Gen Intel Core i9-13900 (8 performance cores with 2 threads each, 16 efficiency cores; 32 logical CPUs), FMA and AVX2 present |
| Pinning | logical CPU 8 (a performance core, max 5.6 GHz); its hyperthread sibling was not reserved |
| Governor | `performance`, turbo enabled |
| Load | shared machine, **heavily loaded**: 1-minute load average 30 to 43 on 32 logical CPUs during the runs |
| OS, C library | Linux x86_64, glibc 2.39 (Ubuntu build `2.39-0ubuntu8.12`, from `ldd --version`); its libm is the "std" path |
| Toolchain | rustc 1.99.0 (b940084d7 2026-09-28), `bench` profile (release defaults, no LTO, no `target-cpu`) |
| `libm` crate | 0.2.16 (workspace pin) |
| Date | 2026-12-06 |

## Results

ns per call (throughput), median of 5 run medians, [smallest, largest run median].

| Function | Inputs | libm ns/call | std ns/call | Ratio libm/std | Bits differ (of 1024) |
|---|---|---|---|---|---|
| sqrt | 2^U[−30, 30) | 1.4 [1.3, 1.4] | 1.4 [1.3, 1.4] | 1.00 [1.00, 1.00] | 0 |
| sin | U[−π, π) | 10.8 [10.5, 13.9] | 10.9 [10.5, 14.6] | 0.97 [0.95, 0.98] | 30 |
| cos | U[−π, π) | 11.0 [10.7, 14.3] | 10.8 [10.6, 14.6] | 0.99 [0.98, 1.00] | 32 |
| tan | U[−1.5, 1.5) | 11.9 [11.7, 16.2] | 12.1 [11.9, 15.7] | 1.02 [1.01, 1.03] | 35 |
| asin | U[−1, 1) | 8.3 [8.1, 11.0] | 13.8 [13.6, 18.3] | 0.60 [0.60, 0.60] | 54 |
| acos | U[−1, 1) | 8.1 [7.8, 10.4] | 14.3 [13.8, 18.6] | 0.56 [0.56, 0.57] | 92 |
| atan | U[−10, 10) | 8.4 [8.2, 11.0] | 8.4 [8.1, 11.7] | 1.00 [0.95, 1.01] | 61 |
| atan2 | U[−10, 10)² | 23.8 [21.3, 26.8] | 23.4 [20.4, 27.4] | 1.02 [0.98, 1.03] | 187 |
| exp | U[−50, 50) | 7.6 [5.6, 8.0] | 4.9 [3.2, 5.2] | 1.55 [1.53, 1.74] | 109 |
| exp_m1 | U[−2, 2) | 12.7 [12.6, 15.3] | 11.5 [11.0, 14.5] | 1.08 [1.08, 1.09] | 0 |
| exp2 | U[−50, 50) | 2.6 [2.4, 3.5] | 2.2 [2.1, 2.9] | 1.15 [1.15, 1.21] | 0 |
| ln | 2^U[−30, 30) | 5.0 [4.5, 6.2] | 3.5 [3.1, 4.7] | 1.43 [1.43, 1.46] | 25 |
| ln_1p | U[−0.5, 2) | 8.3 [7.9, 10.8] | 11.7 [10.8, 13.7] | 0.75 [0.74, 0.76] | 0 |
| log2 | 2^U[−30, 30) | 5.9 [5.6, 8.0] | 3.1 [2.9, 4.9] | 1.96 [1.65, 1.96] | 1 |
| log10 | 2^U[−30, 30) | 6.5 [6.0, 8.3] | 6.3 [5.9, 9.0] | 1.02 [0.93, 1.03] | 54 |
| powf | x U[0.1, 10), y U[−10, 10) | 34.3 [33.2, 44.9] | 9.4 [9.2, 13.2] | 3.61 [3.42, 3.64] | 84 |
| hypot | U[−1000, 1000)² | 2.9 [2.9, 4.6] | 12.2 [11.9, 14.1] | 0.25 [0.24, 0.31] | 122 |
| sinh | U[−20, 20) | 11.2 [10.9, 16.2] | 15.0 [14.4, 20.0] | 0.76 [0.76, 0.81] | 3 |
| cosh | U[−20, 20) | 7.6 [7.2, 11.1] | 4.9 [4.7, 7.3] | 1.55 [1.53, 1.57] | 94 |
| tanh | U[−5, 5) | 17.3 [11.5, 18.0] | 18.1 [12.2, 19.0] | 0.94 [0.94, 0.96] | 100 |
| asinh | U[−100, 100) | 12.5 [9.6, 13.2] | 9.1 [6.3, 9.4] | 1.43 [1.38, 1.51] | 21 |
| acosh | U[1, 100) | 10.9 [8.7, 11.8] | 7.9 [5.8, 8.4] | 1.40 [1.37, 1.49] | 33 |
| atanh | U[−0.99, 0.99) | 18.1 [14.2, 18.9] | 18.7 [15.8, 19.4] | 0.93 [0.91, 0.99] | 363 |
| cbrt | U[−1000, 1000) | 9.8 [9.3, 13.9] | 10.2 [9.7, 15.8] | 0.94 [0.88, 0.96] | 0 |
| fma | U[−1, 1)³ | 1.6 [1.5, 2.0] | 1.9 [1.8, 2.3] | 0.89 [0.83, 0.90] | 0 |
| **Reference:** double-double `exp` vs std f64 `exp` | U[−50, 50) | 243.5 [233.5, 255.7] | 3.4 [3.3, 5.8] | 69.7 [43.4, 71.0] | — |

The ratio is "libm time / std time": above 1 the pinned path is slower, below 1 it is faster.
The reference row times the double-double `exp` of `ferro-fidelity-real` against std's f64 `exp`
on the same inputs; it shows the scale of a double-double call (the cost every f64 special
function of `ferro-fidelity-special` pays, ADR-0008 option C1), not a like-for-like comparison.

## Caveats

* **Shared, heavily loaded machine.** The load average was close to or above the number of logical
  CPUs throughout, and the hyperthread sibling of the pinned CPU was not reserved. Absolute times
  move between runs by up to about 40 % (for example std `exp`: 3.2 to 5.2 ns, apparently bimodal),
  while the paired ratios move much less (for most functions by a few hundredths; `exp`, `log2`,
  `hypot`, `atanh` and `cbrt` by up to 0.3); read the ratios, not the absolute
  times. The double-double reference ratio is the least stable (43 to 71) because its std
  denominator is short and bimodal; the double-double time itself (234 to 256 ns) is steadier.
* **One machine, one session.** 5 runs within two minutes on one x86_64 CPU, one glibc version
  (2.39) and one compiler. Other platform libms (macOS, Windows, musl, other glibc versions) and
  other CPUs (aarch64, wasm32, where there is no platform libm to compare with) were not measured
  and may rank differently.
* **Throughput, typical domains.** Independent calls on inputs in the ranges listed; latency-bound
  code (one call feeding the next), huge arguments of the trigonometric functions, subnormals and
  special values were not measured. Loop overhead (about 1.4 ns) is included in both columns,
  which pulls the ratios of the cheapest functions (`sqrt`, `fma`, `exp2`) towards 1.
* **No cross-crate inlining tuning.** Default release profile without LTO or `target-cpu`; the
  `libm` calls are ordinary calls into the `libm` crate, std's go through the C library. The
  `libm` 0.2.16 `fma` selects the hardware FMA instruction at run time on this CPU (its x86
  arch module), which is why it is not slower than std here.
* **Bit differences are not errors.** A differing result means the two libraries round
  differently; which is closer to the exact value is not measured here (NUM-004 tests the libm
  path against astro-float at its pre-registered bounds).

## Decision

Founder decision (2026-12-23, maintainer session questionnaire, answer "Keep pinned libm (Recommended)"): keep the pinned `libm` crate (ADR-0008 option B2) as the f64 path and accept the
cost measured here, so that f64 results stay bit-identical on every platform. ROADMAP step 4.1b is
closed. A rerun on a quiet machine or on other targets may refine the numbers but does not reopen
the decision.

## Conclusion

On this machine and these inputs, the pinned `libm` path is within ±5 % of the platform libm for
`sqrt`, `sin`, `cos`, `tan`, `atan`, `atan2` and `log10`; faster for `asin`, `acos`, `ln_1p`,
`sinh`, `tanh`, `atanh`, `cbrt`, `fma` and `hypot` (ratios 0.25 to 0.94); and slower for
`exp_m1` (1.08), `exp2` (1.15), `acosh` (1.40), `ln` and `asinh` (1.43), `exp` and `cosh` (1.55),
`log2` (1.96) and `powf` (3.61). A double-double `exp` costs about 240 ns per call, some 30 times
the libm f64 `exp`. Whether this cost is acceptable for the reproducibility ADR-0008 buys is left
to the maintainer; a rerun on a quiet machine, and on the consumers' other targets, would firm up
the absolute numbers.

<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# ferro-fidelity-fft

Fast Fourier transform over `Real` (layer L2, [ADR-0015](../../docs/adr/0015-fft.md),
NUM-040, NUM-041, API-010, DEP-016).

* **Lengths.** Every `1 ≤ n ≤ 2^30` for powers of two (radix-2, decimation in time) and
  `n ≤ 2^29` otherwise (Bluestein's chirp-z algorithm through a radix-2 convolution of length
  `m`, the smallest power of two `≥ 2n − 1`).
* **Definition.** `forward` computes `X_k = Σⱼ xⱼ e^(−2πi jk/n)`, unscaled; `inverse` scales by
  `1/n`. Both work in place on split real and imaginary slices.
* **Storage.** No allocation: the caller provides the plan slice (`plan_len(n)` reals) and the
  work slice (`work_len(n)` reals, empty for `n = 2^k`); `Plan::new(n, plan, work)` fills the
  plan, using the work slice as scratch. Invalid input returns an `FftError` before any write.
* **Accuracy.** Twiddles and chirps are generated directly (never by recurrence) in
  double-double and rounded once; `B = DFT_m` of the conjugate chirp is computed in
  double-double. The stated relative 2-norm bounds of f64 and double-double, per registered
  length, are in `tests/vectors/fft.toml`; they hold for inputs within `Plan::input_limit()` and
  without underflow.
* **Determinism.** A fixed operation order, round to nearest, no fused multiply-add anywhere
  (`FMA_SITES` is empty), no CPU-feature dispatch; every product has the plan constant first, so
  dual numbers transform their derivative parts as plain data, word for word apart from the
  sign of a zero (FFT-DUAL-LINEARITY-MISMATCHES; ADR-0015's amendments of 2026-12-22 and
  2026-12-23).
* **Reproducibility.** The digest set FFT (NUM-041, ROADMAP 8.4,
  `tests/reproducibility_digest.rs`) pins every plan word and transform bit of both algorithms at
  every registered length in f64 and double-double (regression pins in
  `tests/vectors/reproducibility-digest.toml`), on x86_64, aarch64 and the libm build.
* `no_std` without `alloc`, the `std` and `libm` features of `ferro-fidelity-real`, no `unsafe`,
  builds for wasm32.

```rust
use ferro_fidelity_fft::{plan_len, work_len, Plan};

let n = 100;
let mut plan = vec![0.0_f64; plan_len(n).unwrap()];
let mut work = vec![0.0_f64; work_len(n).unwrap()];
let plan = Plan::new(n, &mut plan, &mut work).unwrap();
let (mut re, mut im) = (vec![1.0; n], vec![0.0; n]);
plan.forward(&mut re, &mut im, &mut work).unwrap(); // re[0] ≈ 100, the rest ≈ 0
```

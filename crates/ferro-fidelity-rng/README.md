<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# ferro-fidelity-rng

Counter-based random numbers over `Real` (layer L2,
[ADR-0016](../../docs/adr/0016-random-numbers.md), NUM-042, NUM-043, API-011, DEP-017).
**Not cryptographic:** never use it for keys, nonces or any security purpose.

* **Generator.** `philox4x64_10(counter, key)`: Philox4x64-10 (Salmon, Moraes, Dror and Shaw
  2011), a 256-bit counter under a 128-bit key giving four 64-bit words, integer arithmetic only.
  It reproduces the Random123 known answers and NumPy 2.2.6's Philox streams.
* **Keys.** `Key::new(k0, k1)` takes the key words; `Key::from_seed(seed, stream)` is
  `(S(seed), S(stream))`, `S` the first output of `SplitMix64` (Steele, Lea and Flood 2014). The
  two forms share one key space: use one form per application.
* **Streams.** `Stream::new(key, counter)` owns its state; block `i` is
  `philox4x64_10(counter + i, key)`. `Stream::at(key, counter, word)` positions at any word in
  O(1). The counter wraps after `2^256` blocks without a panic.
* **Uniforms.** `uniform` (`[0, 1)`), `uniform_open_closed` (`(0, 1]`), `uniform_open`
  (`(0, 1)`), `uniform_in` and the word-level `uniform_from_words`: exact dyadic rationals, every
  value of the interval equally likely. f64 takes 1 word (53 bits; 52 on the open interval),
  double-double 2 (106; 105), f128 2 (113; 112).
* **Integers.** `below(stream, s)` in `[0, s)`, exactly uniform (Lemire 2019, Algorithm 5 with
  rejection); `s = 0` returns `RngError::EmptyRange` and leaves the stream unchanged.
* **Normals.** `normal_pair` and the word-level `normal_from_words`: Box–Muller, `u₁ ∈ (0, 1]`
  from the first word (two in double-double), `u₂ ∈ [0, 1)` from the next. The angle is reduced
  exactly to an octant; odd multiples of `π/4` use the registered `√½`; `u₁ = 1` gives zeros;
  in double-double, `ln u₁` for `1 − u₁ < 2^-60` is `−(v + v²/2)` with `v²/2` exact.
* **Accuracy.** Uniforms and integers are exact. Each normal output is within `4.0000001 u` (f64)
  or `257.13207 u²` (double-double) of the exact transform of its uniforms
  (`tests/vectors/rng.toml`); measured on the golden table: 2.62 u and 2.81 u². f128 normals have
  no stated bound.
* **Determinism.** Fixed operation orders, no fused multiply-add in this crate's source
  (`FMA_SITES` is empty; the double-double arithmetic of ferro-fidelity-real uses a correctly
  rounded `fma` internally), no CPU-feature dispatch.
* **Reproducibility.** The digest set RNG (NUM-043, ROADMAP 9.4,
  `tests/reproducibility_digest.rs`) pins every word of the block function, the keys, the streams
  and the integers, and every uniform and normal variate of its frozen runs in f64 and
  double-double, signed zeros included (regression pins in
  `tests/vectors/reproducibility-digest.toml`), on x86_64, aarch64 and the libm build. f128 is
  not in the set.
* **Statistical batteries.** Run once, informational: `docs/validation/rng-batteries-9.3.md`.
* `no_std` without `alloc`, the `std` and `libm` features of `ferro-fidelity-real`, no `unsafe`,
  no panics, builds for wasm32.

```rust
use ferro_fidelity_rng::{below, normal_pair, uniform, Key, Stream};

let mut s = Stream::new(Key::from_seed(42, 0), [0; 4]);
let u: f64 = uniform(&mut s);
let die = below(&mut s, 6).unwrap() + 1;
let (z1, z2): (f64, f64) = normal_pair(&mut s);
```

---
status: proposed
date: 2026-12-23
decision-makers: PTPI founder (step 9 as the next step and the answers to Q1–Q5, 2026-12-23); ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Random numbers

Related: [ADR-0001](0001-charter-scope-and-layering.md) (L2 row: "counter-based RNG (Philox/Threefry class, from Salmon et al. 2011 with its known-answer vectors)", crate `ferro-fidelity-rng`), [ADR-0002](0002-real-scalar-and-precision-modes.md) (`Real`, double-double), [ADR-0003](0003-test-vector-provenance-format.md) (vectors), [ADR-0004](0004-clean-room-and-consumer-contributions.md) (clean room), [ADR-0008](0008-elementary-and-special-functions.md) (the bounds of `ln`, `sqrt`, `sin_cos` that a normal variate inherits), NUM-006 (reproducibility), NUM-042, NUM-043, API-011, DEP-017 (new, draft).

## Context and Problem Statement
ROADMAP step 9 provides a random-number generator at L2. The founder chose step 9 as the next step on 2026-12-23, after step 8. ADR-0001 already fixes the class: a counter-based generator of the Philox/Threefry family from Salmon, Moraes, Dror and Shaw (2011), "Parallel random numbers: as easy as 1, 2, 3", with the known-answer vectors published with it.

The need is stated generically. Today the consumer and this repository generate seeded test data with hand-written SplitMix64 helpers copied into each test file (three copies in the consumer's tests, one in this repository's FFT digest test), and use a property-testing library's own generator for fuzzing. Planned consumer work (uncertainty propagation by sampling, for example drawing orbit-element sets from a fitted covariance) needs reproducible uniform and normal variates in f64 and double-double, the same on every target, and independent streams that do not overlap.

What a general-purpose generator would not give:
* **Bit-identical streams on every target and every build** (NUM-006). Generators that depend on platform word size, SIMD dispatch or floating point in the core differ between targets.
* **Random access and independent streams.** A counter-based generator computes block i of stream k directly as f(i, k): no state to carry, no jump polynomials, no overlap analysis.
* **Exact conversions.** Uniforms that are exact dyadic rationals with zero bias, integers in a range with zero bias, and stated accuracy for every non-uniform variate.

This ADR decides:
* the scope of the first crate;
* the generator, its stream model and its seeding;
* the reproducibility contract;
* the conversions to f64 and double-double uniforms and to integers in a range;
* which non-uniform distributions are in scope now;
* the API and storage;
* the evidence plan.

Cryptographic use is out of scope: the crate states that its output is not suitable for keys, nonces or any security purpose (Salmon et al. 2011 do not claim cryptographic strength for Philox).

## Decision Drivers
* NUM-006: bit-identical output on every supported target for the same key, counter and pinned commit. The generator core uses integer arithmetic only; no floating point, no CPU-feature dispatch, no platform-dependent word size.
* Known-answer vectors from the reference publication, with provenance (ADR-0003), and an independent second implementation to cross-check long streams.
* Exactness first: every uniform is an exact dyadic rational; every integer in a range has exactly equal probability; a non-uniform variate states its error against the exact transform of its input uniforms.
* L2 rules: `no_std` without `alloc`, wasm32 in both feature sets, no `unsafe`, no panics, caller storage, generic over `Real` for the conversions.
* Minimal first scope; growth on filed requirements (ADR-0001).

## Considered Options

### A. Generator
* A1: Philox4x64-10: a 256-bit counter (four 64-bit words), a 128-bit key (two 64-bit words), ten rounds; each round is two 64×64→128-bit multiplications by fixed constants, xors and a word permutation, with the key bumped by Weyl constants between rounds (chosen, founder decision Q1).
* A2: Philox4x32-10: the same structure on 32-bit words (128-bit counter, 64-bit key), 32×32→64-bit multiplications; the default of the reference implementation.
* A3: Threefry4x64-20: additions, rotations and xors only (no multiplication), twenty rounds.
* A4: a small-state generator (xoshiro256\*\*, PCG64, SplitMix64): fast, but sequential state, so streams need jump functions and overlap arguments; outside ADR-0001's class.

### B. Stream model
* B1: counter-based: the caller's key names a stream, the counter names a block; a `Stream` value holds (key, counter, buffered block, position) and advances the counter by one per block (proposed).
* B2: a global or thread-local generator: excluded (state hidden from the caller, not reproducible).

### C. Seeding
* C1: the caller passes the key and the starting counter; a helper forms the key from a 64-bit seed and a 64-bit stream index as the two key words directly (proposed; Salmon et al. 2011 design Philox so that any key, including structured ones such as consecutive integers, gives an independent stream; to be confirmed against the paper at registration).
* C2: derive the key from a seed by SplitMix64 (Steele, Lea and Flood 2014).
* C3: both (chosen, founder decision Q2).

### D. Uniform conversions
* D1: f64 uniforms from the top 53 bits of one 64-bit word, u = ⌊w / 2^11⌋ · 2^-53 in [0, 1); the open interval (0, 1) from one bit fewer, (2⌊w / 2^12⌋ + 1) · 2^-53, and the half-open (0, 1] by (⌊w / 2^11⌋ + 1) · 2^-53; double-double uniforms from two words, u = (a · 2^53 + b) · 2^-106 with a, b the top 53 bits of each word, formed as a = a·2^-53, b = b·2^-106 and renormalised by Fast2Sum, which is exact here (proposed).
* D2: the "drop into the exponent" trick (fill the mantissa of a number in [1, 2) and subtract 1): exact but only 52 bits, and not generic over `Real`.
* D3: floating-point multiplication of a 64-bit integer by 2^-64: rounds, so values are not equally likely.

### E. Integers in a range
* E1: Lemire's multiply-and-reject method (Lemire 2019) on 64-bit words with a 128-bit product: exactly uniform on [0, s) for every 1 ≤ s < 2^64 (`s: u64`; the full range [0, 2^64) is a raw word), almost never more than one word (proposed).
* E2: modulo reduction (biased); E3: plain rejection on a power-of-two mask (exact, more words on average).

### F. Non-uniform distributions
* F1: normal variates by the Box–Muller transform, trigonometric form: two uniforms u₁ in (0, 1] and u₂ in [0, 1) give z₁ = √(−2 ln u₁) cos 2πu₂ and z₂ = √(−2 ln u₁) sin 2πu₂, exactly two words (f64) or four (double-double) per pair, no rejection (chosen, founder decision Q3).
* F2: the ziggurat (Marsaglia and Tsang 2000): faster, needs a committed table computed in high precision and rejection steps with `exp`; stream consumption varies.
* F3: uniforms and integers only in the first crate.

### G. Storage and API
* G1: plain values (`Philox4x64`, `Stream`) the caller owns, no allocation; the block function is public (proposed).

## Decision Outcome
Chosen: A1, B1, C3, D1, E1, F1 and G1. **Founder decisions (2026-12-23, maintainer session questionnaire, answers as given):** Q1 "Philox4x64-10 (Recommended)" (A1); Q2 "Both" (C3: the direct key and a key derived from one seed by SplitMix64); Q3 "Uniform, integers, Box–Muller (Recommended)" (F1); Q4 "Once, informational (Recommended)" (the batteries run once at 9.3, report attached, no merge gate); Q5 "New code only (Recommended)" (the consumer keeps its test-only SplitMix64 helpers and uses the crate in new code). The questions are closed (below).

### Scope
The block function Philox4x64-10 and a stream over it; 64-bit words; f64 and double-double uniforms on [0, 1), (0, 1) and (0, 1]; unbiased integers in [0, s); normal variates by Box–Muller in f64 and double-double. f128 gets the exact uniform conversions; its normal variates build without stated bounds. Not cryptographic.

### Crate
`ferro-fidelity-rng`, layer L2 (already placed in `tools/check_layers.py`), depending at run time only on `ferro-fidelity-real` (for `Real` and the functions Box–Muller uses), `no_std` without `alloc`, the `std` and `libm` features of `ferro-fidelity-real` forwarded, no `unsafe`, wasm32 in both feature sets (DEP-017).

### Generator (A1)
Philox4x64-10 exactly as Salmon et al. 2011 define it: the multipliers M₀ = 0xD2E7470EE14C6C93 and M₁ = 0xCA5A826395121157, the Weyl constants W₀ = 0x9E3779B97F4A7C15 and W₁ = 0xBB67AE8584CAA73B, ten rounds, the key bumped by the Weyl constants between consecutive rounds (nine bumps for ten rounds). The constants and this round and key-bump schedule were stated from memory of the paper and are confirmed against it and the known-answer vectors (amendment 2026-12-23). The multiplications use Rust's `u128`, which is exact on every target, including wasm32. The constants are registered with provenance and checked by the known-answer vectors; nothing in this ADR is a measured number.

### Stream model and seeding (B1, C3)
A stream is (key, counter). Block i of the stream is Philox(counter₀ + i, key), where the 256-bit counter adds with carry across its words and wraps after 2^256 blocks (documented, never reached in practice, never a panic). Each block gives four 64-bit words, used in order. `Stream::at(key, counter, word)` positions a stream anywhere in O(1): skipping ahead is setting the counter. Two streams with different keys never share an input block (counter, key); that their output words behave as independent is a statistical property of the generator (Salmon et al. 2011), not a consequence of the inputs being distinct. Two ways to form a key (founder decision Q2, "Both"):
* **Direct (C1):** `Key::new(seed, stream)` returns the key words (seed, stream) unchanged.
* **Derived (C2):** `Key::from_seed(seed, stream)` returns (k₀, k₁) = (S(seed), S(stream)), where S(x) is the first output of SplitMix64 started from state x (Steele, Lea and Flood 2014): x′ = x + γ (mod 2^64) with γ = 0x9E3779B97F4A7C15, then z = x′; z = (z ⊕ (z ≫ 30)) · 0xBF58476D1CE4E5B9; z = (z ⊕ (z ≫ 27)) · 0x94D049BB133111EB; S(x) = z ⊕ (z ≫ 31), all products mod 2^64. These are the constants of the widely used public-domain reference implementation (S. Vigna's `splitmix64.c`, CC0/public domain); they are the paper's `mix64variant13` (Stafford's Mix13), not the `mix64` of its `nextLong` (amendment 2026-12-23). S is a bijection on 64-bit words (the increment and every xorshift and odd multiplication are invertible), so the map (seed, stream) → key is injective: distinct pairs give distinct keys and so streams that never share a block. The derivation is a pure function of its two arguments; no state is shared across streams or calls. **The two forms share one key space** and are not jointly injective: `Key::new(S(s), S(t))` equals `Key::from_seed(s, t)`. This is accepted, not separated: the key is 128 bits and every 128-bit value is a valid direct key, so no domain-separation word can keep the derived keys out of the direct form's space without shrinking one of the two forms. A collision needs a caller to pass S-images to `Key::new` (deliberately, or with probability 2^-128 per pair for unrelated inputs). Rule, stated in the crate documentation and API-011's notes: **use one key form per application.** Its known-answer rows come from running the public-domain reference implementation (cited by URL, retrieval date and hash) in the generator at 9.1, with a second independent permissively licensed source if one is found; until 9.1 no SplitMix64 value is registered or claimed here.

### Uniform conversions (D1)
* **f64:** u = ⌊w / 2^11⌋ · 2^-53. Every one of the 2^53 values k · 2^-53, 0 ≤ k < 2^53, has probability exactly 2^-53 when w is uniform on 64-bit words; the conversion is a multiplication by a power of two, exact in round-to-nearest.
* **Double-double:** two words w₁, w₂, a = ⌊w₁ / 2^11⌋, b = ⌊w₂ / 2^11⌋, u = (a · 2^53 + b) · 2^-106, formed from a · 2^-53 and b · 2^-106 by Fast2Sum, which is exact because the sum is an integer below 2^106 times 2^-106. Every one of the 2^106 values has probability exactly 2^-106.
* **Intervals (review of the design, R1):** an odd numerator needs one bit more than the significand, so the open interval draws one bit fewer.
  * [0, 1): f64 k · 2^-53, k = ⌊w / 2^11⌋ < 2^53 (2^53 values, 0 to 1 − 2^-53); double-double (a · 2^53 + b) · 2^-106 with a, b < 2^53 (2^106 values, 0 to 1 − 2^-106).
  * (0, 1]: f64 (k + 1) · 2^-53, 1 ≤ k + 1 ≤ 2^53 (2^53 values, 2^-53 to 1; k + 1 ≤ 2^53 has at most 53 significant bits, and 2^53 · 2^-53 = 1 exactly); double-double a · 2^-53 + (b + 1) · 2^-106 (2^106 values, 2^-106 to 1), both parts exact (b + 1 ≤ 2^53) and renormalised by Fast2Sum, an error-free transformation, so the pair is the exact sum.
  * (0, 1): f64 (2k′ + 1) · 2^-53 with k′ = ⌊w / 2^12⌋ < 2^52 (2^52 values, 2^-53 to 1 − 2^-53): 2k′ + 1 < 2^53 is exact in binary64, and every value lies strictly inside (0, 1). Double-double a · 2^-53 + (2b′ + 1) · 2^-106 with a < 2^53 from the first word and b′ = ⌊w₂ / 2^12⌋ < 2^52 from the second (2^105 values, 2^-106 to 1 − 2^-106): the low part (2b′ + 1) · 2^-106 has at most 53 significant bits, both parts are exact, Fast2Sum gives the exact pair, and the value is strictly inside (0, 1) because 1 ≤ 2b′ + 1 ≤ 2^53 − 1.
  * Every value of each interval has exactly the same probability (each comes from the same number of input words); bias 0.
* **Generic over `Real`:** the conversions use only `from_f64` of exact dyadic values, `scale` by powers of two and the double-double Fast2Sum the backend already provides; f128 uses 113 bits from two words for [0, 1) and (0, 1] and 112 bits for (0, 1), split 64 + 49, not 53 + 53 as in double-double: the whole first word w₁ and the top bits of the second w₂, numerator (w₁ · 2^49 + ⌊w₂ / 2^15⌋) · 2^-113 on [0, 1), that plus 2^-113 on (0, 1], and (2 · (w₁ · 2^48 + ⌊w₂ / 2^16⌋) + 1) · 2^-113 on (0, 1) (every numerator within its 113-bit significand; clarified at 9.2, as the table rng_uniforms.csv holds).

### Integers in a range (E1)
Lemire 2019 (the nearly divisionless method, the paper's Algorithm 5; amendment 2026-12-23): m = w · s as a 128-bit product; if the low 64 bits are below (2^64 − s) mod s, reject and draw again; the result is the high 64 bits. Exactly uniform on [0, s). The number of words consumed depends on the data but is deterministic for a given stream. s = 0 returns an error.

### Normal variates (F1; founder decision Q3)
Box–Muller, trigonometric form, with u₁ in (0, 1] and u₂ in [0, 1): r = √(−2 ln u₁), (z₁, z₂) = (r cos 2πu₂, r sin 2πu₂). The angle 2πu₂ is reduced as in ADR-0015 (the integer k of u₂ = k · 2^-53 gives an exact octant and a remainder), so `sin_cos` is called on an argument in [0, π/4] in double-double and converted once, which keeps its registered bound. Accuracy is stated per output against the exact transform of the same input uniforms: an engineering bound from the registered rows of `ln`, `sqrt` and `sin_cos` (ADR-0008) and the arithmetic rows, derived in sub-step 9.1 and registered in 9.2, as for the FFT's plan rows. The variates are bit-identical across targets because the functions they use are (NUM-006). The tail of the exact transform is bounded: |z| ≤ √(−2 ln 2^-53) ≈ 8.57 in f64 and √(−2 ln 2^-106) ≈ 12.1 in double-double, a property of the method; computed outputs may exceed it by their rounding error (amendment 2026-12-23).

### API (G1; API-011; sketch, names may change in review, behaviour may not)
* `philox4x64_10(counter: [u64; 4], key: [u64; 2]) -> [u64; 4]`: the block function.
* `Key::new(k0, k1)` (direct), `Key::from_seed(seed, stream)` (SplitMix64-derived, above); `Counter` as `[u64; 4]`.
* `Stream::new(key, counter)`, `Stream::at(key, counter, word_index)`, `next_u64`, `fill_u64(&mut [u64])`, `position()`.
* `uniform::<T: Real>(&mut Stream) -> T` and the open and half-open variants; `below(&mut Stream, s: u64) -> Result<u64, RngError>`; `normal_pair::<T: Real>(&mut Stream) -> (T, T)`.
* `RngError` (`#[non_exhaustive]`): `EmptyRange` for s = 0. No other entry point can fail.
* Word-level forms (added at 9.2, amendment 2026-12-23, ROADMAP 9.2): `uniform_from_words::<T: Real>(interval, &[u64]) -> T` and `normal_from_words::<T: Real>(&[u64]) -> (T, T)` apply the conversions to given words (the stream functions are these applied to the stream's next words); `#[doc(hidden)] pub fn philox4x64_rounds(counter, key, rounds)` (the block function with a round count, `philox4x64_10` being 10 rounds) and `#[doc(hidden)] pub fn splitmix64_s(x)` (the S of `Key::from_seed`), exposed for the registered rows.

### Determinism (NUM-043)
The word stream is a pure function of (key, counter, position) on every target. The conversions are exact. Box–Muller follows a fixed operation order with no FMA in this crate's source (an empty registered list of FMA sites, scanned as in ADR-0012; the double-double arithmetic of ferro-fidelity-real uses a correctly rounded `fma` internally, under its own rules). Digest set RNG pins the block function, the streams, the conversions and the normal variates in f64 and double-double, also in the `digest (aarch64)` job.

### Evidence (to be pre-registered in `tests/vectors/rng.toml` before any Rust)
* **Known-answer vectors** of Philox4x64-10 from the reference implementation's `kat_vectors` file (Random123, D. E. Shaw Research, BSD-3-Clause), with source URL, retrieval date and the file's hash.
* **Key-derivation rows:** S(x) for chosen x (0, 1, 2^64 − 1, γ, powers of two) and `Key::from_seed` for chosen (seed, stream) pairs, from the public-domain SplitMix64 reference run in the generator (9.1); an injectivity check on a reduced word width (exhaustive) and on sampled pairs.
* **Independent cross-check:** long streams (millions of blocks over several keys and counters, including carries across counter words) against an independent permissively licensed implementation of Philox4x64-10 (NumPy's `numpy.random.Philox`, BSD-3-Clause) in the generator, pinned by hash.
* **Exact conversion rows:** chosen words (0, 2^64 − 1, powers of two, words straddling the 11- and 12-bit drops) map to stated dyadic values in every interval and backend; for each backend and interval, rows pinning the smallest and the largest value (for (0, 1): 2^-53 and 1 − 2^-53 in f64, 2^-106 and 1 − 2^-106 in double-double, 2^-113 and 1 − 2^-113 in f128 without stated bounds) and a check that every value lies in its interval (an open-interval value never equals 0 or 1); the double-double Fast2Sum exactness on the boundary cases; probability-exactness by counting (every value maps from exactly 2^11 words, or 2^12 for the open interval's 52-bit draw).
* **Integer rows:** for small s, an exhaustive count over a reduced word width in the generator shows exact uniformity of the method; registered rejection thresholds for chosen s; the error row for s = 0.
* **Normal rows:** per-output error against mpmath's transform of the same uniforms at ≥ 256 bits, over seeded streams and the boundary uniforms (u₁ = 2^-53 and 1, u₂ at octant boundaries), bounded by the stated rows; the tail bound.
* **Behaviour rows:** counter carry across all four words and the wrap at 2^256; `Stream::at` equal to stepping; errors before any change of state.
* **Statistical batteries (founder decision Q4, "Once, informational"):** TestU01's BigCrush and PractRand run once at sub-step 9.3 on the crate's output (the f64 and raw-word streams of several keys, including `Key::from_seed` keys). The report (command lines, versions, seeds, the batteries' summaries) is attached to the 9.3 PR and committed under `docs/validation/rng-batteries-9.3.md`; it is informational, not a merge gate and not a registered row. The licences were checked on 2026-12-23: TestU01 is distributed under the Apache License 2.0 since 2020-11-09 (its copyright page), PractRand is released to the public domain (its `license.txt`). No battery code is vendored or added as a dependency: they are built and run outside the repository and its CI. Salmon et al. 2011 report that Philox passes TestU01's BigCrush; this crate's evidence of correctness is the known-answer and cross-check rows.
* **Digest set RNG** (sub-step 9.4). Implemented 2026-12-23 in `crates/ferro-fidelity-rng/tests/reproducibility_digest.rs`: three regression pins in `tests/vectors/reproducibility-digest.toml`, the integer runs (block function, keys, streams with carries and the wrap, positioning, integers, errors; RNG-WORDS-REPRO-DIGEST) and per backend the uniforms and normal variates (RNG-F64-REPRO-DIGEST, RNG-DD-REPRO-DIGEST), signed zeros kept, so the zero signs of u₁ = 1 (either sign by F-3) are pinned; run natively, in the libm build and in the `digest (aarch64)` job. f128 is not in the set (the nightly follow-up job).

### Consumer use
Founder decision Q5, "New code only": the consumer keeps its existing test-only SplitMix64 helpers and uses the crate in new code; any later replacement is the consumer's own change.

### Consequences
* Good: reproducible on every target by construction; random access and independent streams without jump polynomials; exact uniforms and integers; one generic crate for f64 and double-double.
* Good: known-answer vectors from the reference publication plus an independent implementation, both permissively licensed.
* Bad: Philox4x64 is slower than a small-state generator on targets without fast 64×64→128 multiplication (wasm32 in particular).
* Bad: Box–Muller is slower than the ziggurat and inherits the error bounds of `ln`, `sqrt` and `sin_cos`.

### Confirmation
The rows above, pre-registered before the crate; the digest set RNG; review of this ADR.

## Pros and Cons of the Options

### A. Generator
* A1 (proposed). Good: 64-bit outputs map directly to 53- and 106-bit uniforms and to Lemire's method; known-answer vectors in the reference file; an independent BSD implementation exists. Bad: needs 128-bit products (exact but slower on wasm32).
* A2. Good: the reference default; only 32×32→64 products. Bad: two words per f64 uniform, four per double-double; no widely used independent 4x32 stream implementation to cross-check against beyond the reference.
* A3. Good: no multiplication at all. Bad: twenty rounds; fewer independent implementations.
* A4. Bad: outside ADR-0001's class; sequential state.

### C. Seeding
* C1. Good: nothing hidden; any (seed, stream) is a valid key. Bad: callers who think of one seed must also choose a stream index.
* C2. Good: well-mixed keys from small or structured seeds. Bad: an extra mixing function to specify and test; Philox is designed to accept structured keys, so the gain is mainly convenience.
* C3 (chosen, founder decision Q2: both C1 and C2). Good: callers choose the form that fits. Bad: the two forms share one key space and can collide if mixed, so the crate states "use one key form per application".

### D. Uniforms
* D1 (proposed). Good: exact, every value equally likely, generic. Bad: [0, 1) includes 0 (variants given).
* D2. Bad: 52 bits, not generic. D3. Bad: biased by rounding.

### E. Integers
* E1 (proposed). Good: exact, about one word. E2. Bad: biased. E3. Good: exact. Bad: up to twice the words.

### F. Normals
* F1 (proposed). Good: no tables, fixed consumption, accuracy from registered rows. Bad: slower; three function calls per pair.
* F2. Good: fast. Bad: a committed table, rejection, variable consumption, a separate tail method.
* F3. Good: smallest first crate. Bad: the consumer's sampling need waits.

## Founder decisions (2026-12-23; the open questions, closed)
Answered in the maintainer session questionnaire of 2026-12-23 (answers as given, above): Q1 Philox4x64-10; Q2 both key forms; Q3 uniforms, integers and Box–Muller; Q4 batteries once, informational; Q5 new code only. The questions as asked:
* **Q1. Generator.** Philox4x64-10 (recommended: 64-bit words fit the f64 and double-double conversions, and an independent BSD implementation exists for cross-checks), or Philox4x32-10 (the reference default), or Threefry4x64-20, or both Philox4x64-10 and Threefry4x64-20.
* **Q2. Seeding.** The caller's key used directly as (seed, stream index) (recommended), or a key derived from a single seed by SplitMix64, or both.
* **Q3. Distributions in the first crate.** Uniforms, integers and normals by Box–Muller (recommended), or normals by the ziggurat instead, or uniforms and integers only.
* **Q4. Statistical batteries.** Run TestU01's BigCrush and PractRand once on the crate's output in sub-step 9.3 and attach the report, informational only (recommended: both are permissively licensed, the runs take hours, and correctness rests on the known-answer and cross-check rows), or a manual CI job that runs them on demand, or none.
* **Q5. Consumer adoption.** Leave the consumer's test-only SplitMix64 helpers alone and use the crate in new code only (recommended), or have the consumer replace them after 9.3.

## Amendment 2026-12-23 (ROADMAP 9.1; engineering, no founder decision)
The generator of sub-step 9.1 (`tools/vectors_gen/rng_model.py`, modes `rng-*`) checked the details this ADR stated from memory:
* **Philox4x64-10, confirmed.** The multipliers are Salmon et al. 2011's for Philox-4×64 (section 5: "0xCA5A826395121157 and 0xD2E7470EE14C6C93"); the Weyl constants are the paper's ARS round-key constants (golden ratio and √3 − 1). The word assignment (M₀ multiplies counter word 0, M₁ word 2; W₀ bumps key word 0, W₁ word 1) and the schedule (ten rounds, the key bumped before every round but the first: nine bumps) are fixed by the six `philox4x64` records of Random123's `tests/kat_vectors` (rounds 7 and 10, commit 9545ff6413f258be2f04c1d319d99aaef7521150, SHA-256 aab5ebabf40003f63d6d87b24cbd2c8a02652e00cf8bad64226fd50586929183, retrieved 2026-12-23), all reproduced. The Random123 file is BSD-3-Clause ("Copyright 2010-2012, D. E. Shaw Research"); its six records are transcribed with their line numbers, the file is not committed.
* **Cross-check.** NumPy 2.2.6's `numpy.random.Philox` (BSD-3-Clause) increments its counter before producing a block, so its first block is Philox(counter + 1, key); with its counter set to the case's counter − 1, three streams of 2^20 blocks and four short streams crossing a carry into counter words 1, 2 and 3 and the 2^256 wrap agree word for word (SHA-256 recorded in the generator).
* **SplitMix64, attribution corrected.** Steele, Lea and Flood 2014 (author's copy, SHA-256 b649fa7c…) define GOLDEN_GAMMA = 0x9e3779b97f4a7c15 as above, but their `nextLong` mixes with `mix64`, the MurmurHash3 finaliser (shifts 33, 33, 33; multipliers 0xff51afd7ed558ccd, 0xc4ceb9fe1a85ec53). The S of this ADR (shifts 30, 27, 31; multipliers 0xbf58476d1ce4e5b9, 0x94d049bb133111eb) is the paper's `mix64variant13`, David Stafford's Mix13 variant, which the paper uses for its gamma values and the public-domain `splitmix64.c` (S. Vigna; https://prng.di.unimi.it/splitmix64.c redirects to https://prng.di.unimi.it/splitmix.c, whose SHA-256 920282fc… is pinned; retrieved 2026-12-23) uses for its output. S is unchanged; it is "SplitMix64 as in the public-domain reference", reproduced on ten states (run with gcc 13.3.0), and its inverse is checked by construction.
* **Lemire 2019:** the method is the paper's Algorithm 5 (arXiv:1805.10941v4), with the threshold t = 2^L mod s of its Lemma 4.1; the generator's function, run on every word, is exhaustively unbiased on 8-bit words for every s and on chosen 16-bit sizes.
* **Double-double values near 1 (review of #99).** A double-double uniform just below 1 renormalises to hi = 1.0 with a negative lo: the largest [0, 1) value 1 − 2^-106 is the pair (1.0, −2^-106), and the largest (0, 1) value likewise. Interval membership is a property of the full pair: code reading only the leading word sees 1.0. The generator's checks and the crate's tests use the full value.
* **Normal variates, stated bound.** Composed from the registered rows (registered in 9.2 rounded up to eight digits: 4.0000001 u and 257.13207 u²): f64 4.0000000000000212 u (ln at most 1 ulp, i.e. 2u relative, halved by the square root; sqrt and the product correctly rounded; the trigonometric values from the double-double path rounded once), double-double 257.13206794869277 u² (ln 128 → 64 under the square root, sqrt 3.125, the reduced argument 5 plus π_DD's 0.08, cos's absolute 128 u² as at most 181 u² relative on [0, π/4], the product 5). The model (measured at 320 bits): correctly rounded 2.62 u and 2.55 u²; at the bounds (every sign pattern) 3.39 u and 257.13206794869277 u² — the double-double model attains the bound. The model applies REAL-DD-MUL-REL-ERR to θ′ with φ down to 2^-103 and to r·s with s down to (π/4)·2^-103 ≈ 2^-103.35 (corrected at 9.2), below that row's sampled exponents (|exponent| ≤ 60): an assumption, like the ln near 1 (finding F-1).
* **Tail.** √(−2 ln 2^-53) = 8.5716743486529050 and √(−2 ln 2^-106) = 12.122178116110504 bound the exact transform only: computed outputs exceed it by their rounding (in f64, √(−2 ln 2^-53) computed is 8.5716743486529055). The bound on computed outputs is the tail times (1 + registered bound · u), and the Decision Outcome's tail statement refers to the exact transform.
* **Odd multiples of π/4.** The reduced argument (π_DD/4)·1 exceeds π/4 (π_DD = π + 3.0·10⁻³³), outside REAL-DD-SIN-SMALL-REL-ERR's domain; there the crate returns the correctly rounded √½ for both values (as ADR-0015, amendment F-3).
* **Findings for 9.2** (in ROADMAP 9.1): F-1 the double-double ln near 1 (|1 − u₁| < 2^-60 is outside REAL-DD-LN-REL-ERR's domain); F-3 ln 1 = +0 exactly as a behaviour row; F-5 in double-double the stated bound binds (a 4× target would exceed it); F-8 no row may claim |z| ≤ √(−2 ln 2^-p) for computed outputs; F-9 the multiplication row applied below its sampled exponents (above).

## Amendment 2026-12-23 (ROADMAP 9.2; engineering, no founder decision)
Sub-step 9.2 registers `tests/vectors/rng.toml` and the golden tables `rng_uniforms.csv`, `rng_integers.csv` and `rng_normals.csv` (mode `vectors_gen rng-vectors`, regenerated byte for byte by `rng-vectors-verify` in the python CI job). It settles the 9.1 findings:
* **F-1, the double-double ln near 1.** REAL-DD-LN-REL-ERR covers 1 + d only for |d| ≥ 2^-60. For u₁ in (0, 1] with numerator k₁ (u₁ = k₁ · 2^-106), the crate computes m = 2^106 − k₁ in integers; when m < 2^46 (v = 1 − u₁ = m · 2^-106 < 2^-60) it uses ln u₁ = −(v + v²/2): v is exact in one binary64 word (m < 2^46); v²/2 = m² · 2^-213 is formed exactly from the integer m² < 2^92 (computed in `u128`, split into its leading 53 bits and the rest, each exact in binary64 and scaled by a power of two, no underflow since v²/2 ≥ 2^-213), so the rng crate needs no FMA and no product at all here. A split by truncation can leave the rest at or above half an ulp of the leading part, which is not a normalised double word, so the pair is first renormalised by Fast2Sum (exact, the leading part being the larger), which restores the precondition of the addition theorem. Then one double-word addition, REAL-DD-ADD-REL-ERR's proved 3 u² (JMP 2017, Theorem 3.1, which holds at any exponent absent underflow and overflow). The truncation error is |ln(1 − v) + v + v²/2| ≤ v³/(3(1 − v)), at most v²/(3(1 − v)) relative; measured at 320 bits it is 2.0345·10⁻⁵ u² (about 2^-14/3) at the largest v (m = 2^46 − 1; `rng_vectors.dd_ln_near_one`), at most 2.04·10⁻⁵ u² rounded up. The ln's relative error is therefore at most 3.0000204 u² (3.00002034505 rounded up; corrected at review, the figures stated as upper bounds are rounded up), inside the 128 u² of the ln row that the stated normal bound uses; the bound is unchanged, and the model keeps the larger 128 u² there (conservative). The normal table includes inputs with m = 2^j, j ∈ {0, 1, 10, 30, 45, 46, 47, 60}, and m = 2^46 − 1 (the largest truncation) and 2^46 + 1, on both sides of 2^-60.
* **F-2, odd multiples of π/4:** the registered √½ words RNG-SQRT-HALF-HI/LO (the same words as FFT-SQRT-HALF-HI/LO) and the row RNG-NORMAL-SQRT-HALF-MISMATCHES.
* **F-3, ln 1:** for k₁ = 2^p (m = 0) the crate uses ln u₁ = +0 without calling ln; then −2 · (+0) = −0 and r = √(−0) = −0 in IEEE arithmetic, so r is a zero and z₁ = r cos 2πu₂, z₂ = r sin 2πu₂ are zeros, of either sign. The registered, observable property (RNG-NORMAL-LN-ONE-MISMATCHES, through `normal_from_words`) is that both outputs are zero; their sign is not specified, as for the exact zeros of the REL-BOUND rows.
* **F-4, the f64 trigonometric values** come from the double-double path rounded once, so the f64 normal bound rests on the double-double rows, not on REAL-F64-SIN/COS-ULP (stated in RNG-F64-NORMAL-REL-BOUND).
* **F-5, binding bounds:** the stated bound binds in both backends: the at-bound model is 3.39 u (f64) and 257.13206794869277 u² (double-double), so a 4× target would exceed the bound; no target rows are registered, only RNG-F64/DD-NORMAL-REL-BOUND (4.0000001 u, 257.13207 u²).
* **F-6, NumPy's counter convention** (first block at its counter + 1) is stated in every RNG-PHILOX-STREAM-* row.
* **F-7, SplitMix64's attribution** (the paper's `mix64variant13`, Stafford's Mix13) is in every RNG-SPLITMIX-* row's citation.
* **F-8, the tail:** RNG-F64/DD-NORMAL-TAIL-BOUND bound the computed outputs by the exact tail times (1 + registered bound · u); RNG-F64/DD-NORMAL-EXACT-TAIL give √(−2 ln 2^-p) as a property of the exact transform only.
* **F-9, the multiplication row below its sampled exponents:** REAL-DD-MUL-REL-ERR's quantity samples |exponent| ≤ 60, but its value is the proved bound of JMP 2017 Theorem 5.4, which holds at any exponent absent underflow and overflow; the nonzero products of the normal variate are above 2^-160 (θ′ ≥ (π/4) · 2^-103 ≈ 2^-103.35, r ≥ √(2 · 2^-106) = 2^-52.5 for u₁ < 1, |sin θ′| ≥ (2/π) θ′ > 2^-104), far from the double-double underflow threshold 2^-960 (REAL-DD-RANGE-MISMATCHES). Applying the proved bound there is a stated assumption on the sampling, not on the bound.
* **Word order of `normal_pair`** (fixed here; ADR-0016 said only "a fixed number of words"): u₁ on (0, 1] from the first word (two in double-double), u₂ on [0, 1) from the next; two words per pair in f64, four in double-double (RNG-F64/DD-NORMAL-WORDS). The order is pinned on the public API by RNG-*-NORMAL-STREAM-ORDER-MISMATCHES and RNG-*-UNIFORM-STREAM-ORDER-MISMATCHES (the stream functions equal the word-level forms applied to the stream's next words).
* **Entry points the rows need** (added to the API above): the table rows apply the conversions to arbitrary words, including words a stream cannot be made to produce on demand (0, 2^64 − 1, the boundary words), through `uniform_from_words` and `normal_from_words`; the 7-round known answers use `philox4x64_rounds`; the SplitMix64 rows and RNG-KEY-FORMS-SHARED-SPACE-MISMATCHES use `splitmix64_s`, so no test carries its own copy of the constants (AGENTS.md rule 1).
* **Uniform table:** for every backend and interval, the boundary words and 32 seeded word tuples per backend (SHA-256 of `rng:vectors:uniform:<backend>`), with the exact numerator and exponent and, in f64 and double-double, the binary64 words.
* **Integer table:** Lemire's Algorithm 5 on the stream of key and counter of the Random123 "pi" record (kat_vectors lines 40 and 43), 64 draws for each of ten sizes, with the stream position after each draw (a rejection consumes one more word).

## Amendment 2026-12-23 (ROADMAP 9.3; engineering, no founder decision)
Sub-step 9.3 adds the crate `crates/ferro-fidelity-rng`. No golden change: 112 of the 116 rows of `tests/vectors/rng.toml` hold as registered (103 on computed f64 and double-double values or backend-independent integers, and the 9 f128 COUNT, SMALLEST and LARGEST rows, whose registered quantities are numerators, on the numerators), and the 4 f128 rows RNG-F128-UNIFORM-TABLE-MISMATCHES, -MEMBERSHIP-MISMATCHES, -WORDS and -STREAM-ORDER-MISMATCHES are checked by proxy on the numerators (on f128 values open until the nightly follow-up job; founder decision 2026-12-23: a separate PR after 9.3); measured on the normal table: 2.624 u (f64, bound 4.0000001 u) and 2.812 u² (double-double, bound 257.13207 u²). Engineering choices within the API sketch:
* **Errors.** `RngError` (`#[non_exhaustive]`) has `EmptyRange` (`below` with s = 0, before any change of state) and two errors of the word-level forms: `WordsShort` (fewer words than the backend takes) and `Unsupported` (`uniform_numerator` asked for a width other than 53, 106 or 113 bits). The word-level functions `uniform_from_words` and `normal_from_words` return `Result`; the stream functions `uniform*` and `normal_pair` cannot fail and return values.
* **Stream equality** compares the logical state: the key, the next word (its block counter and index) and the position, not the cached block, so `Stream::at(key, counter, w)` equals `Stream::new(key, counter)` after `w` words. `RngError::Unsupported` comes only from the doc-hidden `uniform_numerator`.
* **Intervals.** A public `Interval` enum (`ClosedOpen`, `OpenClosed`, `Open`) and `uniform_in(stream, interval)`, beside `uniform` (`[0, 1)`), `uniform_open_closed` and `uniform_open`.
* **Backend dispatch** by `T::EPSILON`: `2^-104` takes the 106-bit double-double construction, `≤ 2^-112` the 113-bit one (f128), every other backend the 53-bit one.
* **Further doc-hidden entry points** for the rows, beside `philox4x64_rounds` and `splitmix64_s`: `lemire_threshold(s)` (the RNG-LEMIRE-THRESHOLD rows) and `uniform_numerator(bits, interval, words)` (the f128 rows on a stable toolchain). Not part of the supported API.
* **f128.** The crate has the features `std` and `libm` only (DEP-017) and no build script; an f128 backend of ferro-fidelity-real, enabled by the application on a nightly toolchain, gets the exact 113-bit uniforms through the generic code (the value assembled from three exact chunks of at most 38 bits). The f128 rows are checked by proxy on the numerators of the crate's conversion (`uniform_numerator`, the same function the conversion uses); the f128 values themselves are not tested in this repository yet (the nightly follow-up job; it must also kill three mutants that survive the f128 value tests of the 9.3 review: `Width::W113` taking 3 words, `pow2_neg(e - 75)` in the high chunk, `eps < pow2_neg(112)` in the dispatch). f128 normal variates are computed in the backend directly (√½ as `T::HALF.sqrt()`, `sin_cos` of `π·φ/4` in T), with no stated bound (Scope).
* **F-1 checks.** Beyond the REL-BOUND rows, one test checks the near-one double-double `ln` bit for bit against −(v + v²/2) for m < 2^46, with v²/2 rounded to a double-double independently of the crate; another, for 2^46 ≤ m ≤ 2^61 (the normal table has no m in [2^48, 2^60)), checks RNG-DD-NORMAL-REL-BOUND against astro-float (largest 1.72 u²) and that the output is the backend's `ln` bit for bit. Moving the threshold to 2^54 … 2^60 is detected; replacing the branch by the backend's `ln`, or moving the threshold to 2^45 or 2^47 … 2^53, is not: there the series and the double-double `ln` of ferro-fidelity-real agree bit for bit on every input tried (v³/3 is below double-double resolution), so the branch guarantees the bound without changing an output observed so far.
* **Batteries** (Q4; `docs/validation/rng-batteries-9.3.md`). The 9.3 result is TestU01 1.2.3 BigCrush, with 160 of 160 statistics passed on both streams: the raw words under key (0, 0), and `uniform::<f64>` under `Key::from_seed(20261223, 0)`. PractRand was not run. Founder decision (2026-12-23): it is replaced by an in-house statistical battery, designed in a later ADR as a separate work item, not part of 9.3.

Clean room for 9.3: written from Salmon et al. 2011, Steele, Lea and Flood 2014, Lemire 2019, Box and Muller 1958, Joldes, Muller and Popescu 2017 and this ADR; the Random123 and NumPy outputs are used as data (registered rows) only; no generator implementation source was read.

## Amendment 2026-12-23 (9.3 follow-up; engineering, no founder decision)
The follow-up to 9.3 (the non-blocking notes of the #104 review and the f128 job of the founder decision of 2026-12-23):
* **f128 on values.** The informational CI job `f128 rng` (GitHub-hosted, the pinned nightly of the `f128` job, not a required check) runs `tests/num042_f128_values.rs` with ferro-fidelity-real's `f128` feature and the cfg `ff_rng_f128`: the 4 rows RNG-F128-UNIFORM-TABLE-MISMATCHES, -MEMBERSHIP-MISMATCHES, -WORDS and -STREAM-ORDER-MISMATCHES on f128 values, bit for bit through `f128::to_bits`. With it all 116 rows are checked as registered; in the required jobs the 4 rows stay checked by proxy on the numerators. The three f128 survivors of the 9.3 review (`Width::W113` taking 3 words, `pow2_neg(e - 75)` in the high chunk, `eps < pow2_neg(112)`) fail that job. f128 normal variates still have no stated bound and no row.
* **F-1 threshold from below.** It cannot be pinned by outputs: every threshold tried from 1 (the series never used, the same as replacing the branch by the backend's `ln`) through 2^20, 2^40, 2^45, 2^47 and 2^53 gives the same bits on every test, because there the series and the double-double `ln` of ferro-fidelity-real agree bit for bit. 2^54 … 2^60 fail `near_one_threshold_holds_from_above`. The series stays for its proven bound (3.0000204 u², finding F-1); the backend's `ln` has no stated bound for |d| < 2^-60.
* **u₁ = 1.** The test now also checks the zeros bit for bit against `r₀·c` and `r₀·s`, `r₀ = √(−2·(+0))` in the backend, so `ln 1 = −0` (which gives `r = +0` instead of `−0`) fails, in f64 and double-double. The sign is the one F-3 of the 9.2 amendment specifies (`ln u₁ = +0`); the check is an assertion beside RNG-NORMAL-LN-ONE-MISMATCHES, whose quantity (zeros of either sign) is unchanged.
* **Stream equality.** A test now tells apart two streams with the same key and next word but different positions (`Stream::at(key, c, 4)` and `Stream::new(key, c + 1)`).
* **FMA.** "No FMA" means this crate's own source (`FMA_SITES` empty); the double-double arithmetic of ferro-fidelity-real uses a correctly rounded `fma` in its error-free product.

## More Information
Literature (bibliographic details recalled; checked at registration):
* J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw, "Parallel random numbers: as easy as 1, 2, 3", Proc. SC'11, 2011 (Philox and Threefry; their known-answer vectors are in the Random123 distribution's `tests/kat_vectors`, BSD-3-Clause).
* D. Lemire, "Fast random integer generation in an interval", ACM TOMACS 29(1), 2019.
* G. E. P. Box and M. E. Muller, "A note on the generation of random normal deviates", Ann. Math. Statist. 29, 610–611, 1958.
* G. Marsaglia and W. W. Tsang, "The ziggurat method for generating random variables", J. Stat. Softw. 5(8), 2000 (for Q3 only).
* G. L. Steele, D. Lea and C. H. Flood, "Fast splittable pseudorandom number generators", OOPSLA 2014 (SplitMix64; the key derivation of Q2). The reference implementation used for the key-derivation rows is S. Vigna's public-domain `splitmix64.c` (prng.di.unimi.it), to be retrieved with its hash at 9.1.
* L. Devroye, *Non-Uniform Random Variate Generation*, Springer 1986 (made freely available by the author).
* P. L'Ecuyer and R. Simard, "TestU01: a C library for empirical testing of random number generators", ACM TOMS 33(4), 2007 (TestU01 is distributed under the Apache License 2.0 since 2020-11-09, per its copyright page, retrieved 2026-12-23); PractRand by C. Doty-Humphrey, released to the public domain (its license.txt, retrieved 2026-12-23).

Clean room (ADR-0004; AGENTS.md rule 7): written from the papers above and the licence pages named; no GPL, LGPL or non-free numerical source was read (no GSL, Numerical Recipes or R sources). The Random123 known-answer file (BSD-3-Clause) is data, retrieved for its provenance; no generator implementation was read for this ADR. The SplitMix64 constants above are stated from memory of the public-domain reference and are checked at 9.1.

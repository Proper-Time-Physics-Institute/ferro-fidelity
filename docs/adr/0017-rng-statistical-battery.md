---
status: proposed
date: 2026-12-23
decision-makers: PTPI founder (the decision to write an in-house battery, and the answers to Q1–Q5, 2026-12-23); ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# An in-house statistical test battery for the random-number crate

Related: [ADR-0001](0001-charter-scope-and-layering.md) (layers; a new crate needs an ADR), [ADR-0002](0002-real-scalar-and-precision-modes.md) (double-double), [ADR-0003](0003-test-vector-provenance-format.md) (vectors), [ADR-0004](0004-clean-room-and-consumer-contributions.md) (clean room), [ADR-0008](0008-elementary-and-special-functions.md) (the bounds of `exp`, `ln`, `erfc` and `ln_gamma` that a p-value inherits), [ADR-0014](0014-high-precision-oracle.md) (the other L3 tooling crate), [ADR-0015](0015-fft.md) (the FFT a spectral test would use), [ADR-0016](0016-random-numbers.md) (the generator under test, its Q4 and its 9.3 amendment), NUM-006, NUM-042, NUM-043, TST-006. New requirements (draft): NUM-044, NUM-045, TST-008, API-013, DEP-019.

## Context and Problem Statement
ADR-0016 (founder decision Q4) ran two external statistical batteries once at sub-step 9.3, informational only. TestU01 BigCrush ran and passed 160 of 160 statistics on both streams (`docs/validation/rng-batteries-9.3.md`). PractRand did not run: its official download was unavailable and the only working copy was an unofficial mirror. **Founder decision (2026-12-23, maintainer session questionnaire, answer as given): "Write our own"**, replacing PractRand by a battery designed and built in this repository.

What an in-house battery adds over a one-off external run:
* **Repeatability.** It runs in this repository's toolchain, on every target, at any time, with pinned code; its statistics and p-values are bit-reproducible (NUM-006), so a run is a pinned artefact, not a log.
* **Reviewed null distributions.** Every test states its null distribution, its source and whether that distribution is exact or asymptotic; every p-value states its accuracy. An external battery's internals are taken on trust.
* **Coverage of the conversions.** The external runs saw raw words and f64 uniforms. The in-house battery can also take double-double uniforms, integers from `below` and normal variates, through the crate's own API.
* **Clean room.** It is written from papers and publication text (ADR-0004), with no battery source read.

What it does not replace:
* **Correctness evidence.** That the crate computes Philox4x64-10 is shown by the known-answer and cross-check rows of `tests/vectors/rng.toml`, not by any statistical test. A battery can only fail to find a pattern.
* **The BigCrush result.** It stays the external evidence recorded at 9.3. The in-house battery is internal evidence beside it, not a re-run of it.

This ADR decides the test set, how p-values are computed and how accurate they are, the pass and fail rules, the stream sizes and run-time budget, where the code lives, how a run is reported, how the battery itself is validated, and the evidence and requirements. It writes no code.

## Decision Drivers
* Every test's null distribution comes from a cited paper or publication, and is classed **exact** (a finite formula or recurrence), **asymptotic with a stated error** or **asymptotic** (no stated error). A test without a published null distribution (one calibrated only by simulation) is out of scope: calibrating by simulation needs a trusted generator, which is what is under test.
* p-values with a stated accuracy, computed from functions whose bounds are already stated (ADR-0008), without `1 − P` cancellation.
* The battery must catch known-weak generators (a battery that fails nothing is not evidence) and must not reject a good one more often than its rule predicts.
* Bit-reproducible results on every target (NUM-006): a run's statistics and p-values are a pure function of the generator, the key, the parameters and the pinned commit.
* Layer rules (ADR-0001, DEP-005): the battery is never a run-time or dev dependency of `ferro-fidelity-rng` or of any crate below L3.
* Run time within the hosted CI's limits for any CI job (this repository is public and never uses the self-hosted runners), and an unbounded manual size for releases.

## Considered Options

### A. Test set
* **A1. Core set** (eight families, all with exact or bounded-error nulls; the table below).
* **A2. Core set plus a spectral (DFT) test** on `ferro-fidelity-fft`, and the two-level KS/AD statistics of D2.
* **A3. Minimal set**: frequency, serial, matrix rank and birthday spacings.

| Family | Statistic | Null distribution | Class | Source |
|---|---|---|---|---|
| Frequency (monobit, and block frequency) | sum of ±1 bits; per-block χ² | binomial; χ² with integer degrees of freedom | exact (binomial sum); asymptotic (χ²) | NIST SP 800-22 §2.1–2.2; Knuth §3.3.2 A |
| Serial (overlapping m-bit patterns) | ψ²ₘ, ∇ψ²ₘ, ∇²ψ²ₘ | χ² with 2^(m−1) and 2^(m−2) degrees of freedom | asymptotic | Good 1953, NIST SP 800-22 §2.11; Knuth §3.3.2 B |
| Gap | gap lengths between visits to [α, β) | geometric cell probabilities, χ² | asymptotic (χ² over exact cells) | Knuth §3.3.2 D |
| Birthday spacings | number of repeated spacings among m birthdays in n days | Poisson(λ = m³/(4n)) | asymptotic | Marsaglia (Diehard); Knuth §3.3.2 J; L'Ecuyer and Simard 2007 |
| Collision | number of collisions of n balls in k urns | exact distribution by recurrence | exact | Knuth §3.3.2 I |
| Matrix rank over GF(2) | rank of L × K binary matrices | product formula for P(rank = r) | exact cell probabilities, χ² across classes | Marsaglia (Diehard binary rank); Kovalenko 1972; NIST SP 800-22 §2.5 |
| Linear complexity | Berlekamp–Massey linear complexity of M-bit blocks | closed-form distribution of the linear complexity of a random sequence | exact cell probabilities, χ² across classes | Rueppel 1986; NIST SP 800-22 §2.10 |
| Random walks | maximum excursion and final position of ±1 walks | binomial / reflection-principle formulas | exact | Feller vol. 1 ch. III; NIST SP 800-22 §2.13; L'Ecuyer and Simard 2007 (walk family) |

For A2, the spectral test (NIST SP 800-22 §2.6) has a known error in the variance of its statistic in earlier revisions of the publication. The corrected revision's value would be used, and the test classed as asymptotic. The Marsaglia–Tsang 2002 tests (gcd, gorilla) are calibrated by simulation in that paper, so they are out of scope by the first driver.

### B. p-value computation
* **B1. Finite sums in double-double from existing functions.** Each p-value comes from finite sums over terms built from `exp`, `ln_gamma`, `erfc` and exact integer arithmetic:
  * A χ² tail with integer degrees of freedom ν is computed directly:
    * for even ν, Q = e^(−x/2) Σ_{j<ν/2} (x/2)^j / j!;
    * for odd ν, Q = erfc(√(x/2)) plus a finite sum of the same kind with Γ(j + 3/2).
  * A Poisson or binomial tail is a finite sum of positive terms.
  * The tail asked for is always summed directly, never formed as 1 − P.
  * Terms are formed in log space, through `ln_gamma` and `exp`, when they would underflow.
  * The relative error bound is derived from the ADR-0008 bounds of those functions plus the summation's rounding, registered per family, and capped by a registered limit on ν and on the number of terms.
* **B2. New L1 functions.** Add the regularized incomplete gamma and beta to `ferro-fidelity-special`, with stated bounds (an ADR-0008 amendment; ROADMAP already lists them under "Later ADRs"). The battery then uses them.
* **B3. f64 only.** Use B1's formulas in f64, with a looser stated bound.

### C. Discrete statistics
* **C1.** Report both one-sided p-values pL = P(X ≥ x) and pR = P(X ≤ x) for a discrete statistic, as L'Ecuyer and Simard 2007 do, and judge each against the rule.

### D. Pass and fail rule
* **D1. Suspicious window with one follow-up.** p (either side) < 10⁻¹⁰ is a **failure**. p in [10⁻¹⁰, 10⁻⁴) is **suspicious**. A suspicious statistic is re-run once on a fresh, independent key (a pre-registered derivation, not a choice made after seeing the result). It fails if the re-run is suspicious or worse on the same side. The expected number of suspicious first results for a good generator is stated in the report (2 × 10⁻⁴ per two-sided statistic).
* **D2. Two-level.** Each test runs r times on independent keys. The r first-level p-values are compared with the uniform distribution by Kolmogorov–Smirnov, using the exact finite-n distribution of Marsaglia, Tsang and Wang 2003, and by Anderson–Darling, using the approximation of Marsaglia and Marsaglia 2004 with that paper's stated error. The second-level p-value is judged by D1's thresholds.
* **D3. Both.** D1 per statistic; D2 for the families with continuous (or nearly continuous) first-level p-values.

### E. Stream sizes and where it runs
* **E1. Progressive sizes.** Every test runs at lengths 2^20, 2^21, … bytes, doubling until a stated ceiling, and reports the first length at which anything fails. This is PractRand's progressive mode, which is what the founder decision replaces.
  * The CI ceiling is 2^34 bytes (16 GiB of generator output), in an informational job on GitHub-hosted runners.
  * The release ceiling is 2^40 bytes (1 TiB), run manually and reported in `docs/validation/`.
* **E2. Manual only**, at the release ceiling, like the 9.3 BigCrush run.
* **E3. A required CI gate** at a small fixed size (2^28 bytes).

### F. Where the code lives
* **F1. New L3 crate `ferro-fidelity-battery`, `publish = false`.** It sits in `tools/check_layers.py` at layer 3. It depends on `ferro-fidelity-rng`, `ferro-fidelity-special` and `ferro-fidelity-real` (and on `ferro-fidelity-fft` under A2). It uses `std`, since L3 tooling is not bound by the L2 `no_std` rule. It has a small binary that runs a battery and writes the report. No crate below L3 depends on it, including through dev-dependencies (DEP-019).
* **F2. The same crate, published.** It exposes a word-source trait, so that consumers can run the battery on any generator.
* **F3. Python under `tools/`.** Rejected: too slow for 2^34 bytes or more, and the battery's own p-value arithmetic would not be the reviewed Rust.

### G. Inputs under test
* **G1.** Raw 64-bit words, and the bit stream they define (least significant bit first, word order as ADR-0016). f64 uniforms on [0, 1), mapped to bits by their 53-bit numerators. Double-double uniforms, by their 106-bit numerators. `below(s)` for chosen s, by a χ² on the s cells and the integer tests. Normal variates, by the probability-integral transform through `norm_cdf` (ADR-0008), then the uniform tests. The keys are `Key::new` and `Key::from_seed`, and streams that cross counter carries.

## Decision Outcome
Chosen: A1, B1, C1, D1, E1, F1 and G1.

### Decision (founder, 2026-12-23)
The founder answered all five questions with the recommended option, on 2026-12-23 (maintainer session questionnaire, relayed by the coordinator; answers as given):
* **Test set:** A1, the core set of eight families.
* **Pass rule:** D1, the suspicious window [1e-10, 1e-4) with one re-run on a pre-registered fresh key.
* **Size and where it runs:** E1, progressive sizes; an informational hosted-CI job up to 2^34 bytes; a manual run up to 2^40 bytes per release.
* **p-value functions:** B1, double-double finite sums from the existing exp, ln_gamma and erfc.
* **Crate:** F1, an internal L3 crate with publish = false.

C1 (both one-sided p-values of a discrete statistic) and G1 (the inputs under test) were not questions; they follow from A1 and from ADR-0016's API. The questions are closed (below).

### Validation of the battery itself (TST-008)
A battery is evidence only if it is shown to work. Before any run on the real generator is reported:
* **Null distributions checked independently.** For small parameters, the generator (12.1) enumerates every outcome exhaustively, or computes the exact distribution in mpmath at ≥ 256 bits, and compares every registered cell probability and tail with the crate's. NIST SP 800-22's worked examples (input bits and expected p-values, printed in the publication) are registered as rows.
* **Weak generators must fail.** These canaries are pre-registered with the size at which each must fail:
  * Philox4x64 reduced to 1, 2, 3 and 4 rounds, through the doc-hidden `philox4x64_rounds` of ADR-0016. Salmon et al. 2011 report that too few rounds fail Crush-class tests.
  * A plain 64-bit counter.
  * A 32-bit linear congruential generator, using its low bits.
  * RANDU.
  * A generator that repeats with a short period.

  Each canary must fail at or below its registered size.
* **A good generator must not be rejected too often.** Philox4x64-10 is run over many registered keys. The count of failures and suspicious results is compared with the rule's expectation. This is a calibration of the rule, reported, not a proof.

### Accuracy (NUM-044)
Each p-value states its class (exact, asymptotic with a stated error, or asymptotic) and its relative error bound from B1 (or B2). A reported p-value is never more precise than its bound allows. A p-value below the smallest positive double-double is reported as its log₁₀ from the log-space sum, never as 0.

### Determinism (NUM-045)
Statistics and p-values are bit-reproducible for the same generator, key, parameters and pinned commit on every supported target. There is no floating-point reduction whose order depends on threads, and no FMA. A digest set BATTERY pins a fixed small run (all families, one key, 2^24 bytes), in the `digest (aarch64)` job too.

### Reporting
* A run writes `docs/validation/rng-battery-<date>.md`. It records the commit, command line, keys, sizes, and every statistic with its value, pL and pR, class and verdict, plus the summary (failures, suspicious results and their follow-ups).
* It also writes a machine-readable JSON file beside the report, with a SHA-256 of that file recorded in the report.
* The 9.3 BigCrush report stays as it is. The first in-house report cross-references it, and states for the reduced-round canaries the size at which each first fails.

### API (API-013; a sketch, names may change in review, behaviour may not)
* A `WordSource` trait (`next_u64`).
* A `Battery` built from registered parameters.
* `run(source, sizes) -> Report`.
* `Report` with per-statistic records and verdicts.
* Every error is a value; nothing panics on any input.

### Crate (DEP-019)
The F1 placement. A `tools/test_repo_meta.py` check (as for DEP-017) confirms that no crate below L3 names `ferro-fidelity-battery` in any dependency table.

### Evidence (to be pre-registered in `tests/vectors/battery.toml` before any Rust)
* Cell probabilities and tails for each family at registered small parameters, from the generator (exhaustive or mpmath ≥ 256 bits).
* The NIST SP 800-22 worked examples.
* The p-value accuracy bounds per family.
* The canary rows (generator, size, expected failing family).
* The calibration summary for Philox4x64-10 over the registered keys.
* The digest set BATTERY.

### Consequences
* Good: a repeatable battery with stated nulls and p-value accuracy; reduced-round canaries show its power; it covers the crate's conversions, not only raw words; clean room.
* Good, under B1: no new special functions.
* Bad: a new crate to maintain. An in-house battery is younger and less tried than TestU01 or PractRand; its power against unknown weaknesses is unproven beyond the canaries.
* Bad: asymptotic nulls (χ², Poisson) have no stated error in general. Their p-values are labelled asymptotic, and extreme p-values from them carry less weight.

### Confirmation
The rows above, pre-registered before the crate; the canaries failing at their registered sizes; the digest set BATTERY; review of this ADR.

## Pros and Cons of the Options

### A. Test set
* A1, good: every null is exact or a χ² over exact cells, and each family targets a known weakness class: bias, short-range correlation, linear structure over GF(2), lattice structure, collisions.
* A1, bad: there is no spectral test, so periodic structure is caught only indirectly (serial, walks).
* A2, good: adds the spectral test, and exercises `ferro-fidelity-fft` as a consumer.
* A2, bad: the spectral test's null has a history of errors; it adds an FFT dependency to the battery.
* A3, good: small.
* A3, bad: misses gap, collision, linear complexity and walk-type weaknesses, so it is weaker than the PractRand it replaces.

### B. p-values
* B1, good: reuses functions with stated bounds, and needs no new L1 work.
* B1, bad: integer degrees of freedom only, and capped sizes; that is adequate for these families.
* B2, good: general, and useful beyond the battery.
* B2, bad: two new special functions with bounds and vectors, a step-4-sized piece of work first.
* B3, good: simple.
* B3, bad: f64 tails lose relative accuracy far out, exactly where the rule looks.

### D. Rule
* D1, good: simple; it matches how BigCrush results are read; the follow-up key is pre-registered.
* D1, bad: it judges statistics one at a time, so a mild, consistent bias can stay below the window.
* D2, good: sensitive to mild, consistent deviations.
* D2, bad: r times the cost; the AD approximation adds a stated but non-zero error.
* D3: both, at D2's cost.

### E. Size
* E1, good: reports where a weakness appears (PractRand's strength), and is affordable in hosted CI at 2^34.
* E1, bad: two configurations.
* E2: cheapest, but not repeatable in CI.
* E3: a gate at 2^28 is weak evidence, and a statistical gate fails a good generator at its rule's rate, which is a flaky gate.

### F. Crate
* F1, good: inside the layer rules; not a public API to support.
* F2, good: usable by consumers on other generators.
* F2, bad: a public API and semver surface for test tooling.

## Founder questions (decided 2026-12-23; each answered with the recommended option (a), see Decision)
1. **Test set.** (a) A1, the core set of eight families (Recommended); (b) A2, the core set plus the spectral test on `ferro-fidelity-fft`; (c) A3, the minimal set.
2. **Pass rule.** (a) D1, the suspicious window [10⁻¹⁰, 10⁻⁴) with one re-run on a pre-registered fresh key (Recommended); (b) D2, two-level KS/AD over r keys; (c) D3, both.
3. **Size and where it runs.** (a) E1: progressive sizes, an informational hosted-CI job up to 2^34 bytes, and a manual run up to 2^40 bytes per release (Recommended); (b) E2: manual runs only; (c) E3: a required CI gate at 2^28 bytes.
4. **p-value functions.** (a) B1: finite sums in double-double from the existing `exp`, `ln_gamma` and `erfc` (Recommended); (b) B2: first add the regularized incomplete gamma and beta to `ferro-fidelity-special` (an ADR-0008 amendment); (c) B3: f64 only.
5. **Crate.** (a) F1: an internal L3 crate, `publish = false` (Recommended); (b) F2: a published L3 crate that can test any generator.

## More Information
Literature (bibliographic details recalled; checked at registration):
* D. E. Knuth, *The Art of Computer Programming*, vol. 2, *Seminumerical Algorithms*, 3rd ed., Addison-Wesley 1997, §3.3 (frequency, serial, gap, poker, coupon collector, collision, birthday spacings).
* G. Marsaglia, the Diehard battery's test descriptions (birthday spacings, binary rank), 1995.
* G. Marsaglia and W. W. Tsang, "Some difficult-to-pass tests of randomness", J. Stat. Softw. 7(3), 2002 (read for scope; its tests are calibrated by simulation and are out of scope here).
* G. Marsaglia, W. W. Tsang and J. Wang, "Evaluating Kolmogorov's distribution", J. Stat. Softw. 8(18), 2003.
* G. Marsaglia and J. Marsaglia, "Evaluating the Anderson–Darling distribution", J. Stat. Softw. 9(2), 2004.
* P. L'Ecuyer and R. Simard, "TestU01: a C library for empirical testing of random number generators", ACM TOMS 33(4), 2007 (the paper only; definitions of the tests and of the reporting of pL and pR).
* A. Rukhin et al., NIST SP 800-22 Rev. 1a, "A statistical test suite for random and pseudorandom number generators for cryptographic applications", 2010 (the publication text and its worked examples only).
* R. A. Rueppel, *Analysis and Design of Stream Ciphers*, Springer 1986 (distribution of the linear complexity).
* I. N. Kovalenko, "Distribution of the linear rank of a random matrix", Theory Probab. Appl. 17, 1972.
* I. J. Good, "The serial test for sampling numbers and other tests for randomness", Proc. Cambridge Philos. Soc. 49, 1953.
* W. Feller, *An Introduction to Probability Theory and Its Applications*, vol. 1, 3rd ed., Wiley 1968, ch. III.
* M. Matsumoto and T. Nishimura, on the linear-complexity and rank tests (exact reference to be fixed at registration).
* J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw, "Parallel random numbers: as easy as 1, 2, 3", Proc. SC'11, 2011 (reduced-round Philox and Crush-resistance).

Clean room (ADR-0004; AGENTS.md rule 7): written from the papers and publication text above. No source code of TestU01, PractRand, Dieharder (GPL; never opened) or the NIST STS was read, and none is to be read for the steps of this ADR; the NIST SP 800-22 worked examples are data printed in the publication.

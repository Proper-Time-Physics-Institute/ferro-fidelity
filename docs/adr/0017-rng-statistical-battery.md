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
* Every test's null distribution comes from a cited paper or publication, and is classed **exact** (a finite formula or recurrence), **χ² over exact cells** (exact cell probabilities, asymptotic only in the χ² step) or **asymptotic** (no stated error). A test without a published null distribution (one calibrated only by simulation) is out of scope: calibrating by simulation needs a trusted generator, which is what is under test.
* p-values with a stated accuracy within the stated domains of the functions they use (ADR-0008; engineering bounds, as all double-double bounds there are), each tail summed directly, without `1 − P` cancellation.
* The battery must catch known-weak generators (a battery that fails nothing is not evidence) and must not reject a good one more often than its rule predicts.
* Bit-reproducible results on every target (NUM-006): a run's statistics and p-values are a pure function of the generator, the key, the parameters and the pinned commit.
* Layer rules (ADR-0001, DEP-005): the battery is never a run-time or dev dependency of `ferro-fidelity-rng` or of any crate below L3.
* Run time within the hosted CI's limits for any CI job (this repository is public and never uses the self-hosted runners), and an unbounded manual size for releases.

## Considered Options

### A. Test set
* **A1. Core set** (eight families; their null classes are in the table below).
* **A2. Core set plus a spectral (DFT) test** on `ferro-fidelity-fft`, and the two-level KS/AD statistics of D2.
* **A3. Minimal set**: frequency, serial, matrix rank and birthday spacings.

| Family | Statistic | Null distribution | Class | Source |
|---|---|---|---|---|
| Frequency (monobit, and block frequency) | number of ones; per-block χ² (N blocks, ν = N) | binomial; for block frequency a sum of N squared standardized binomials, approximated by χ² with ν = N | exact (monobit, binomial tails); asymptotic (block frequency) | NIST SP 800-22 §2.1–2.2 (statistics; this ADR's nulls are the exact ones); Knuth §3.3.2 A |
| Serial (overlapping m-bit patterns) | ∇ψ²ₘ and ∇²ψ²ₘ only (ψ²ₘ itself is not χ²-distributed and is not judged), m ≥ 3 | χ² with 2^(m−1) and 2^(m−2) degrees of freedom (Good 1953) | asymptotic | Good 1953; NIST SP 800-22 §2.11; Knuth §3.3.2 B |
| Gap | gap lengths between visits to [α, β) | geometric cell probabilities, χ² | χ² over exact cells | Knuth §3.3.2 C |
| Birthday spacings | number of repeated spacings among m birthdays in n days | Poisson(λ = m³/(4n)) | asymptotic | Marsaglia (Diehard); Knuth §3.3.2 J; L'Ecuyer and Simard 2007 |
| Collision | number of collisions of n balls in k urns; at larger sizes the sum over independent sub-runs of fixed (n, k) | exact distribution by recurrence; the sum's by convolution | exact | Knuth §3.3.2 I |
| Matrix rank over GF(2) | rank of L × K binary matrices | product formula for P(rank = r) (exact, for the actual L × K, not NIST's 32 × 32 values) | χ² over exact cells | Marsaglia (Diehard binary rank); Kovalenko 1972; NIST SP 800-22 §2.5 |
| Linear complexity | Berlekamp–Massey linear complexity of M-bit blocks | Rueppel's closed-form distribution for finite M (not NIST's printed πᵢ) | χ² over exact cells | Rueppel 1986; NIST SP 800-22 §2.10 |
| Random walks | maximum excursion and final position of ±1 walks | binomial / reflection-principle formulas (exact; NIST §2.13 uses an asymptotic normal series instead) | exact | Feller vol. 1 ch. III; NIST SP 800-22 §2.13; L'Ecuyer and Simard 2007 (walk family) |

For A2, the spectral test (NIST SP 800-22 §2.6) has a known error in the variance of its statistic in earlier revisions of the publication. The corrected revision's value would be used, and the test classed as asymptotic. The Marsaglia–Tsang 2002 tests (gcd, gorilla) are calibrated by simulation in that paper, so they are out of scope by the first driver.

### B. p-value computation
* **B1. Sums in double-double from existing functions.** Each p-value is a sum of positive terms built from the existing double-double functions and exact integer arithmetic. The rules below are the amendment of 2026-12-23 after the refuting check (see Decision).
  * The original wording also named `erfc` for odd ν; that use is dropped (below).
  * Each tail is summed directly, never formed as 1 − (the other tail). The table at the end of this item says which tail each statistic uses.
  * A tail is either a **finite sum**, or a **convergent positive-term series** truncated with a registered geometric remainder bound. The series case arises for the Poisson right tail P(X ≥ k) = Σ_{j≥k} e^(−λ) λ^j / j! and for the χ² left tail. Once the term ratio r_j = λ/(j + 1) (or (x/2)/(ν/2 + j + 1)) is at most ½, the remainder after a term t_j is at most t_j · r_j/(1 − r_j) ≤ t_j. Summation stops when that remainder is at most 2⁻¹¹⁰ times the partial sum, and the remainder bound is part of the stated error.
  * **χ² with even ν only.** Every registered parameter set gives an even number of degrees of freedom ν. Per family:
    * Block frequency: ν = N, the number of blocks, so N is even.
    * Serial: ∇ψ²ₘ has ν = 2^(m−1) and ∇²ψ²ₘ has ν = 2^(m−2), both even for m ≥ 3.
    * Gap: ν = (number of cells) − 1, so the number of cells is odd.
    * Rank: three classes, ν = 2.
    * Linear complexity: ν = (number of classes) − 1, so the number of classes is odd (seven, ν = 6, as NIST uses).

    The crate rejects an odd ν with an error. The right tail is then the finite sum Q(ν, x) = e^(−x/2) Σ_{j<ν/2} (x/2)^j / j!. The left tail is the series e^(−x/2) Σ_{j≥0} (x/2)^(ν/2+j) / (ν/2 + j)!.
  * With even ν, no tail needs `erfc` or `erf`. `erfc` appears only in the NIST reference path (Validation), never in a verdict.
  * **Log space throughout.**
    * Each term's logarithm comes by recurrence, ln t_{j+1} = ln t_j + ln(a) − ln(j + 1), using `ln`. `ln_gamma` is used only for a starting term ln k! with k beyond a registered limit, inside its stated domain.
    * `ln` is used only inside its registered domain (REAL-DD-LN-REL-ERR): x = m·2^k with k in [−500, 500], and x = 1 + d with |d| in [2⁻⁶⁰, 0.1].
      * The arguments a (λ or x/2) and j + 1 are therefore capped at [2⁻⁵⁰⁰, 2⁵⁰⁰], with j + 1 ≤ the registered term cap.
      * An argument within 2⁻⁶⁰ of 1 but not equal to 1 is an error. ln 1 = 0 is exact.
      * The final ln of the scaled sum S = 1 + T (T ≥ 0) is ln S. When T < 2⁻⁶⁰ it is taken as T − T²/2, whose relative error T²/3 is below 2⁻¹²⁰.
    * The sum is taken as exp(ln t_max) · Σ exp(ln t_j − ln t_max). Every `exp` argument is therefore in [−77, 0]: terms below 2⁻¹¹⁰ of the maximum are dropped, and the dropped mass is bounded and counted in the error.
    * The result is ln p, a double-double. Nothing underflows, and no p-value is 0.
  * **Stated error.** The bound is on ln p, absolute, and so on p relative. It is derived from the ADR-0008 engineering bounds of `exp` and `ln` (128 u² relative on their domains), the double-double summation rounding, the truncation and dropped-mass bounds, and the error of the statistic itself, amplified by the tail's sensitivity: for a χ² statistic x computed with relative error ε_x, the bound adds (x/2 + ν/2) · ε_x. The bound is registered per family with caps on ν, on the number of terms and on x.
  * Tails used:

    | Statistic | Tails | How each is computed |
    |---|---|---|
    | χ² statistics (block frequency, serial differences, gap, rank, linear complexity) | both | right: finite sum; left: series |
    | Monobit (number of ones, binomial) | both | finite sums |
    | Collision count, single or summed | both | finite sums over the exact distribution |
    | Birthday spacings (Poisson) | both | left: finite sum; right: series |
    | Walks (binomial and reflection) | both | finite sums |
* **B2. New L1 functions.** Add the regularized incomplete gamma and beta to `ferro-fidelity-special`, with stated bounds (an ADR-0008 amendment; ROADMAP already lists them under "Later ADRs"). The battery then uses them.
* **B3. f64 only.** Use B1's formulas in f64, with a looser stated bound.

### C. Discrete statistics
* **C1.** Report both one-sided p-values for every statistic, discrete or continuous, as L'Ecuyer and Simard 2007 define them: **pR = P[X ≥ x]** (right) and **pL = P[X ≤ x]** (left). Judge each against the rule. For a discrete statistic, pL + pR = 1 + P[X = x].

### D. Pass and fail rule
* **D1. Suspicious window with one follow-up.** pL or pR < 10⁻¹⁰ is a **failure**. pL or pR in [10⁻¹⁰, 10⁻⁴) is **suspicious**.
  * **Decidability.** The rule compares ln p with ln 10⁻¹⁰ and ln 10⁻⁴. When the stated error interval of ln p contains a threshold, the worse class is taken (failure over suspicious, suspicious over pass). Every p-value is a finite ln p within its stated error (B1), so every judgement is decided.
  * **Follow-up.** A suspicious result is re-run once, at the same size and on the same input form, on the follow-up key Key::from_seed(FOLLOWUP_SEED, i).
    * i is the judgement's registered index over (input form, parameter set, statistic, size, side). FOLLOWUP_SEED is registered. So each judgement has its own fresh key, fixed before any run.
    * Run keys, calibration keys and follow-up keys are all formed with `Key::from_seed`. That form and `Key::new` share one key space (ADR-0016, 9.3), so the battery uses only `Key::from_seed`. A registered check shows that the seed sets of the three uses are disjoint, which makes their keys distinct, because `from_seed` is injective.
    * The result fails if the re-run is suspicious or worse on the same side.
  * **Run-level rates.** A run makes K judgements: statistics × 2 sides × sizes (15 for CI, 21 for release), summed over the input forms (K = 1740 for CI and 2436 for a release, by the 12.1 amendment). K is printed in the report. For a good generator, and treating the follow-up as independent, the family-wise false-failure probability is at most K · (10⁻¹⁰ + 10⁻⁴ · 10⁻⁴) = K · (10⁻¹⁰ + 10⁻⁸). The judgements at nested prefix sizes are correlated, so this is a union bound, not a Poisson expectation. The bound has three qualifications:
    * It holds for p-values whose null is exact: only monobit and collision (after the 12.1 amendment's F-2, the walk family is χ² over exact cells). For the χ²-over-exact-cells class (gap, rank, linear complexity, walks, below(s)) and the asymptotic class (serial, birthday spacings, block frequency) it holds only as far as the approximation does in the tail, which is not claimed.
    * A first-run failure (p < 10⁻¹⁰) has no re-run.
    * Taking the worse class on a straddle widens both rates by the probability mass within one error bound of a threshold.
  * **Asymptotic classes.** A failure from an asymptotic-class statistic is reported as a failure, marked "asymptotic null". Each family's registered validity conditions (Validation) keep its parameters where the approximation is standard; far-tail accuracy of the χ² and Poisson approximations is not claimed.
* **D2. Two-level.** Each test runs r times on independent keys. The r first-level p-values are compared with the uniform distribution by Kolmogorov–Smirnov, using the exact finite-n distribution of Marsaglia, Tsang and Wang 2003, and by Anderson–Darling, using the approximation of Marsaglia and Marsaglia 2004 with that paper's stated error. The second-level p-value is judged by D1's thresholds.
* **D3. Both.** D1 per statistic; D2 for the families with continuous (or nearly continuous) first-level p-values.

### E. Stream sizes and where it runs
* **E1. Progressive sizes.** Every test runs at lengths 2^20, 2^21, … bytes, doubling until a stated ceiling, and reports the first length at which anything fails. This is PractRand's progressive mode, which is what the founder decision replaces. Each size is a prefix of the next, so the counting families update incrementally and total work is about twice that of the largest size.
  * The CI ceiling is 2^34 bytes (16 GiB of generator output), in an informational job on GitHub-hosted runners.
  * The release ceiling is 2^40 bytes (1 TiB), run manually and reported in `docs/validation/`.
* **E2. Manual only**, at the release ceiling, like the 9.3 BigCrush run.
* **E3. A required CI gate** at a small fixed size (2^28 bytes).

### F. Where the code lives
* **F1. New L3 crate `ferro-fidelity-battery`, `publish = false`.** It sits in `tools/check_layers.py` at layer 3. It depends on `ferro-fidelity-rng`, `ferro-fidelity-special` and `ferro-fidelity-real` (and on `ferro-fidelity-fft` under A2). It uses `std`, since L3 tooling is not bound by the L2 `no_std` rule. It has a small binary that runs a battery and writes the report. No crate below L3 depends on it, including through dev-dependencies (DEP-019).
* **F2. The same crate, published.** It exposes a word-source trait, so that consumers can run the battery on any generator.
* **F3. Python under `tools/`.** Rejected: too slow for 2^34 bytes or more, and the battery's own p-value arithmetic would not be the reviewed Rust.

### G. Inputs under test
* **G1.** The inputs under test, and the keys:
  * Raw 64-bit words, and the bit stream they define (least significant bit first, word order as ADR-0016).
  * f64 uniforms on [0, 1), mapped to bits by their 53-bit numerators.
  * Double-double uniforms, by their 106-bit numerators.
  * `below(s)` for chosen s, by a χ² on the s cells and the integer tests.
  * Normal variates, by the probability-integral transform through `norm_cdf` (ADR-0008). Box–Muller resolution and the rounding of `norm_cdf` make the low bits of the transformed value non-uniform. This path therefore uses only the top 32 bits of the transformed uniform, and only the coarse families: frequency, serial with m ≤ 8, gap and collision. It never feeds rank or linear complexity.
  * The keys are `Key::new` and `Key::from_seed`, and streams that cross counter carries.

## Decision Outcome
Chosen: A1, B1, C1, D1, E1, F1 and G1.

### Decision (founder, 2026-12-23)
The founder answered all five questions with the recommended option, on 2026-12-23 (maintainer session questionnaire, relayed by the coordinator). The list below summarises those answers; the recorded option texts are those of the Founder questions section, each option (a):
* **Test set:** A1, the core set of eight families.
* **Pass rule:** D1, the suspicious window [1e-10, 1e-4) with one re-run on a pre-registered fresh key.
* **Size and where it runs:** E1, progressive sizes; an informational hosted-CI job up to 2^34 bytes; a manual run up to 2^40 bytes per release.
* **p-value functions:** B1, reuse of the existing double-double functions; no new special function. The option text named finite sums from `exp`, `ln_gamma` and `erfc`; for how that is refined, see the engineering amendment below.
* **Crate:** F1, an internal L3 crate with publish = false.

C1 (both one-sided p-values) and G1 (the inputs under test) were not questions; they follow from A1 and from ADR-0016's API. The questions are closed (below).

**Engineering amendment within B1 (2026-12-23, after the refuting check; no founder decision).** The four changes keep B1 as the founder chose it, the reuse of existing functions with no new special function:
* Tails may be convergent positive-term series with a registered truncation bound, not only finite sums.
* Sums are formed in log space from `exp` and `ln`, with `ln_gamma` only for large starting factorials.
* χ² parameters are restricted to even ν, so `erfc` leaves the verdict path and survives only in the NIST reference path.
* pR and pL follow L'Ecuyer and Simard 2007.

### Validation of the battery itself (TST-008)
A battery is evidence only if it is shown to work. Before any run on the real generator is reported:
* **Null distributions checked independently.** For small parameters, the generator (12.1) either enumerates every outcome exhaustively or computes the exact distribution in mpmath at ≥ 256 bits, and compares every registered cell probability and tail with the crate's.
* **NIST worked examples: a separate reference path.** NIST SP 800-22 prints its worked examples with its own approximate formulas: erfc for the monobit test, the 32 × 32 rank probabilities 0.2888 / 0.5776 / 0.1336, and an asymptotic normal series for cumulative sums. The battery's exact nulls cannot reproduce those p-values, and are not claimed to. Instead:
  * A test-only module computes NIST's printed formulas, used only for these examples and never for a verdict.
  * The registered rows check two things.
    * The battery's **raw counts** for each example input are the printed ones exactly: the number of ones, the rank counts, the block counts and the excursion.
    * The reference path reproduces the printed derived statistics and p-values within their printed digits: the χ² statistic and its p-value, the erfc-based monobit p-value, and the cumulative-sums series.
  * The χ² statistic is not claimed to match. With NIST's constants the rank example gives χ² = 0.596953 and p = 0.741948, the printed values. With the exact 3 × 3 probabilities (168, 294 and 50 of 512 matrices) the battery gives χ² = 0.394558 and p = 0.820962.
  * The examples lie below the battery's validity gate: monobit with n = 10, the rank example with N = 2 and expected counts of about 0.67, and a block-frequency example with odd ν. The statistic and count functions can be called below the gate. Only the p-value and verdict functions enforce it, and the reference path is test-only.
  * Where the exact null is also defined, its p-value for the same input is registered beside the printed one, as a stated different-formula value, not a match.
* **Validity conditions and the size map.** For each family, 12.1 registers:
  * the rule that maps each progressive size to its parameters (n, m, k, block length, number of blocks, sub-runs);
  * the conditions that keep the null valid: every χ² cell has an expected count of at least 5; birthday spacings have λ ≤ 16 with the day count and sample size in the ranges L'Ecuyer and Simard 2007 use; collision runs with n and k at most their registered limits, so the exact recurrence is tractable (larger sizes add independent sub-runs whose summed count has the convolved exact null).

  The crate refuses parameters outside these conditions.
* **Bit packing of narrow generators.** A canary with w-bit outputs (w < 64), such as RANDU or the low 16 bits of a 32-bit LCG, has those w bits packed least significant bit first into a continuous bit stream. That stream is then read as u64 words in the same order as the battery reads Philox words.
* **Weak generators must fail.** These canaries are pre-registered with the size at which each must fail:
  * Philox4x64 reduced to 1, 2, 3 and 4 rounds, through the doc-hidden `philox4x64_rounds` of ADR-0016. Salmon et al. 2011 report that too few rounds fail Crush-class tests.
  * A plain 64-bit counter.
  * A 32-bit linear congruential generator, using its low bits.
  * RANDU.
  * A generator that repeats with a short period.

  Each canary must fail at or below its registered size. The sizes are registered from what the cited papers report where they report it, and otherwise from a stated estimate. A canary that is not caught at its size is a reported finding of the battery's weakness. Its size can change only through a golden change that gives the observed size and the reason, never silently, and a change that weakens the battery is put to the founder.
* **A good generator must not be rejected too often.** Philox4x64-10 is run over R registered independent keys (R registered, at least 100) at a registered calibration size, as one run per key. Within a key the judgements are correlated, so the unit of the test is the key.
  * The acceptance criterion is registered: no key may have a failure; and the number of keys with at least one suspicious first result must not exceed the 1 − 10⁻³ quantile of Binomial(R, min(1, K_c · 10⁻⁴)), where K_c is the number of judgements per key at that size. K_c already counts both sides, so each judgement contributes its one-sided window probability, at most 10⁻⁴.
  * A calibration that fails this criterion blocks reporting runs until it is explained.

### Accuracy (NUM-044)
Each p-value carries its class (exact, χ² over exact cells, or asymptotic) and the stated absolute error bound of its ln p from B1. That bound is an engineering bound, inherited from ADR-0008's double-double bounds. It holds only within the registered domains of the functions used. The B1 construction keeps every argument inside them:
* Every summation `exp` argument is in [−77, 0], inside REAL-DD-EXP-REL-ERR's [−600, 700].
* `ln` is used only on REAL-DD-LN-REL-ERR's domain, through the caps of B1.
* `ln_gamma` is used only on its stated domain.
* The report gives ln p and log₁₀ p for every p-value.
* p itself is given only when ln p ≥ −600, the lower end of REAL-DD-EXP-REL-ERR's registered domain (p ≥ e⁻⁶⁰⁰, about 2.65 · 10⁻²⁶¹). The format limit, −916 ln 2 = −634.92, is below that end. For ln p < −600 the report shows "below e⁻⁶⁰⁰" and the log value instead.
* Nothing is reported as 0, and no reported p-value has more digits than its bound supports.
* An input that would take a computation outside a stated domain, such as an odd ν or a statistic above its registered cap, is an error, not a p-value without a bound.

### Determinism (NUM-045)
Statistics and p-values are bit-reproducible for the same generator, key, parameters and pinned commit on every supported target. There is no floating-point reduction whose order depends on threads, and no FMA in this crate's source. The double-double primitives of `ferro-fidelity-real` keep their documented exactly rounded fma inside `two_prod`, which is deterministic. A digest set BATTERY pins a fixed small run (all families, one key, 2^24 bytes), in the `digest (aarch64)` job too.

### Reporting
* A run writes `docs/validation/rng-battery-<date>.md`. It records:
  * the commit, command line, keys and sizes;
  * every statistic with its value, pR = P[X ≥ x] and pL = P[X ≤ x] (each as ln p, log₁₀ p and, when ln p ≥ −600, p), its error bound, class and verdict;
  * the number of judgements K and the union bound of D1;
  * the summary: failures, suspicious results and their follow-ups.
* It also writes a machine-readable JSON file beside the report, with a SHA-256 of that file recorded in the report.
* The 9.3 BigCrush report stays as it is. The first in-house report cross-references it, and states for the reduced-round canaries the size at which each first fails.

### API (API-013; a sketch, names may change in review, behaviour may not)
* A `WordSource` trait (`next_u64`).
* A `Battery` built from registered parameters.
* `run(source, sizes) -> Report`.
* `Report` with per-statistic records (value, pR, pL as ln p with its bound, class, verdict) and the first failing size.
* Every error is a value; nothing panics on any input.

### Crate (DEP-019)
The F1 placement. A `tools/tests/test_repo_meta.py` check (as for DEP-017) confirms that no crate below L3 names `ferro-fidelity-battery` in any dependency table.

### Evidence (to be pre-registered in `tests/vectors/battery.toml` before any Rust)
* Cell probabilities and tails for each family at registered small parameters, from the generator (exhaustive or mpmath ≥ 256 bits).
* The NIST SP 800-22 worked examples:
  * the raw counts matched exactly;
  * the derived statistics and p-values matched through the reference path, within their printed digits;
  * the exact-null χ² and p-value registered beside them as different-formula values.
* The p-value accuracy bounds per family, the truncation rule and the caps on ν, terms and x.
* The size-to-parameter map and the validity conditions per family.
* FOLLOWUP_SEED, R, the calibration size and the calibration acceptance quantile.
* The run-time budget: per family, the cost model and its cap on size.
  * Linear complexity costs O(M) per bit for block length M, so it is capped at 2^30 bytes.
  * Memory is at most 1 GiB, for example birthday-spacing sorts of at most 2^24 values and collision tables of at most 2^30 bits.
  * The CI job's measured time stays within 300 minutes on one hosted runner. It is measured at 12.5, and if it is over budget the job's ceiling comes down below 2^34 bytes, recorded as a finding.
* The canary rows (generator, size, expected failing family).
* The calibration summary for Philox4x64-10 over the registered keys.
* The digest set BATTERY.

### Consequences
* Good: a repeatable battery with stated nulls and p-value accuracy within stated domains; reduced-round canaries show its power; it covers the crate's conversions, not only raw words; clean room.
* Good, under B1: no new special functions.
* Bad: a new crate to maintain. An in-house battery is younger and less tried than TestU01 or PractRand; its power against unknown weaknesses is unproven beyond the canaries.
* Bad: asymptotic nulls (χ², Poisson) have no stated error in general. Their p-values are labelled asymptotic, and extreme p-values from them carry less weight.

### Confirmation
The rows above, pre-registered before the crate; the canaries failing at their registered sizes; the digest set BATTERY; review of this ADR.

### Amendment 2026-12-24 (ROADMAP 12.1, engineering; no founder decision)
The generator of 12.1 (`tools/vectors_gen/battery_model.py`) fixes the parameters that this ADR leaves to it, and records these findings for 12.2:
* **F-1, stop rule.** B1 states the geometric remainder bound once the term ratio is at most ½. The bound t_j·r_j/(1 − r_j) holds whenever r_j < 1 and the ratios r_i are non-increasing for every i ≥ j. Every B1 tail has that property by construction: λ/(j + 1), (x/2)/(ν/2 + j + 1), (k − j)/λ and (n − k − j)/(k + j + 1) all decrease in j. A run-time comparison of consecutive ratios proves nothing about later ones and is not used; the property is stated per tail instead. The binomial tails need the general form: near the centre of Binomial(2^43, ½) the ratio stays above ½ for about 2^41 terms, while the general form stops after about 2·10^7 terms. A finite sum may stop by the same rule. The term cap is 2^26. The stop test is evaluated in log space, ln t_j + ln(r/(1 − r)) ≤ −110 ln 2 + ln S, with ln(1 − r) taken as −r below r = 2^-60, so its arguments stay inside the registered ln domain; the exp arguments of the sum itself stay in [−77, 0].
* **F-2, walks.** The exact null of one long walk's maximum excursion is an alternating reflection sum, not a positive-term one, and is not tractable exactly at 2^43 steps. The walk family therefore uses walks of length ℓ = 1024 (as L'Ecuyer and Simard 2007): the exact distributions of the final position H and of the maximum excursion max_k |S_k| (reflection principle), judged by χ² over exact cells, the extreme cells merged until every expected count is at least 5 and the number of cells is odd. Its class is χ² over exact cells, not exact as the table above says. The final position of one long walk is the monobit count.
* **F-3, χ² left tail at x = 0.** P(X ≤ 0) = 0 and ln(x/2) is outside the registered ln domain for x/2 < 2^-500. Proposed for 12.2: report pL as below e^-600 with the upper bound (x/2)^(ν/2)/(ν/2)! when x/2 ≥ 2^-500, and as below e^-600 with no value when x = 0; the verdict is a failure in both cases.
* **F-4, NIST section 2.11.4.** Step (5) prints p-values 0.9057 and 0.8805, inconsistent with its own formula and with section 2.11.6, which prints 0.808792 and 0.670320; the reference path reproduces the latter.
* **F-5, NIST section 2.13.4.** The printed 0.4116588 is reproduced to within 2·10⁻⁷ (0.41165862) by NIST's formula with its summation bounds truncated toward zero; floor gives 0.4115847. The section 2.13.8 values (0.219194, 0.114866) are reproduced at their printed digits with either reading.
* **F-6, canaries.** A Python probe of the cheap families (monobit, serial with m = 3 and 8, rank 32 × 32; right tails) at 2^20 bytes catches every canary: Philox4x64 at 1, 2 and 3 rounds and the counter in all four families, Philox4x64 at 4 rounds (key (0, 0), counters from 0) and the low 16 bits of the LCG 69069x + 1 mod 2^32 by rank only, RANDU by serial, and the 2^12-word period by serial and rank. Philox4x64-10 passes. 12.2 registers each canary's failing size as 2^20 bytes with the families observed; 12.3 confirms them with every family.
* **Error bound of ln p (NUM-044).** The stated bound is accumulated operation by operation along the computation, from the registered rows: every ln (REAL-DD-LN-REL-ERR, relative to its result), every integer multiplication such as ν/2·ln a or n·ln 2 (REAL-DD-MUL-REL-ERR), every addition (REAL-DD-ADD-REL-ERR, relative to its result), ln k! by the ln recurrence up to k = 4096 and by ln Γ(k + 1) above it (SPECIAL-DD-LNGAMMA-ERR, 256·max(1, |ln Γ|) u²), the subtraction of ln t_max, every term's exp (REAL-DD-EXP-REL-ERR), the J − 1 additions of the sum, the final ln and the addition of ln t_max, plus the remainder and dropped-mass bounds, with a second-order allowance of 2^-40 relative. The final combination counts each term's error once, weighted by its share t_j/S of the sum (the error of ln t_max cancels when it is added back; only the rounding of the subtraction remains), and each kind of operation has its own part of the bound. Two checks: all 104 tail cases are rerun with every operation moved by its full registered bound in five sign patterns (all +, all −, alternating and two seeded ones), and every error stays within the stated bound (the CI step `battery-tails`; pytest runs 97 of them); and, per kind (ln, exp, addition, the subtraction of ln t_max, multiplication, ln Γ, the additions of the sum), one case moved in that kind alone moves ln p by at most that kind's part and by at least a tenth of it, so a missing or shrunken term fails. ln p is clamped to at most 0.
* **Entry item for 12.2: the statistic's own error.** The bound covers the tail computation for an exact statistic; `ln_p_bound` takes the amplified error of the statistic itself (for χ², (x/2 + ν/2)·ε_x, `chi2_sensitivity`; a test checks that amplification against mpmath on both tails), but no tail computation supplies ε_x yet. 12.2 registers it per family. For the near-1 side at large x or n (where summing is impractical: χ²'s left tail at ν = 2, x = 20000 takes 11231 terms), 12.2 decides whether to use the complement there, where the tail is not small and cancellation is harmless.
* **Parameters** (raw-word input; 12.2 registers them): monobit over all bits; block frequency with N = 64 blocks; serial with m = 3, 8 and 16 (ν up to 2^15); gap on the top 32 bits of each word with [0, 1/8) and t = 16 (17 cells); birthday spacings with n = 2^e birthdays, e = clamp(log₂ size − 13, 12, 22), d = 3e − 4 day bits and λ = 4 per run, the runs' counts summed (λ at most 2^17); collision with n = 2^14 balls in k = 2^20 urns and at most 1024 sub-runs; rank 32 × 32 and 64 × 64; linear complexity with M = 1024 (seven classes from Rueppel's exact count for M = 1024) on at most 2^30 bytes; walks of length 1024; merged walk cells are odd in number for H and for the maximum. below(s) is judged by a χ² on s = 3 and s = 1023 cells.
* **Input forms and K.** A run (CI or release) covers five forms: raw words, f64 and double-double uniforms (their 53- and 106-bit numerators packed least significant bit first; every bit family), normal variates (top 32 bits of the probability-integral transform; monobit, block frequency, serial with m = 3 and 8, gap and collision) and below(s). Judgements per size: 32, 32, 32, 16 and 4, so 116; K = 1740 for CI (15 sizes) and 2436 for a release (21 sizes); raw words alone 480 and 672. The follow-up key of a judgement is Key::from_seed(FOLLOWUP_SEED, i), i its index over (size, form, family, statistic, side) in that order, 0 ≤ i < 2436.
* **Seeds and calibration.** Run, calibration and follow-up keys are Key::from_seed(seed, i) with three distinct seeds (the first 8 bytes of SHA-256 of a fixed label each); R = 128 keys at 2^24 bytes, all five forms; K_c = 580; the acceptance quantile is 17 keys.
* **Cost model.** Word operations and peak memory per family and size; linear complexity dominates (about 1.4·10^11 word operations at its 2^30-byte cap), and peak memory is at most 64 MiB (birthday sorts of 2^22 values). Time is measured at 12.5.
* **Entry item for 12.2: the collision tail (N5).** At n = 2^14 balls in k = 2^20 urns, one sub-run's null has about 128 expected collisions and its far tails reach far below the binary64 range; the sum over up to 1024 sub-runs (mean about 131072) cannot be convolved in linear space, where its tails underflow (P about e^-131072). Before 12.2 registers collision rows, the generator needs a log-space convolution of the per-run null and the tail model of the sum; until then the collision family has nulls checked only at the small parameters.
* **References (AGENTS.md rule 7).** Papers and publication text only; no code reference, permissive or otherwise, and no battery source code: D. E. Knuth, TAOCP vol. 2, 3rd ed., 1997, §3.3.2 A (frequency), B (serial), C (gap) and I (collision, the occupancy recurrence), §3.3.4 (the LCG multiplier 69069 and RANDU); W. Feller, An Introduction to Probability Theory and Its Applications vol. 1, 3rd ed., 1968, ch. III (the reflection principle); I. N. Kovalenko 1972 (the GF(2) rank count); R. A. Rueppel, Analysis and Design of Stream Ciphers, 1986 (the linear-complexity count); E. R. Berlekamp 1968 and J. L. Massey 1969 (the algorithm); P. L'Ecuyer and R. Simard 2007 (the paper: pR and pL, the walk statistics); NIST SP 800-22 Rev. 1a, 2010 (the publication text: its formulas, worked examples and section 3.10 limits); I. J. Good 1953 (serial); J. K. Salmon et al. 2011 (reduced-round Philox).
* **Canary findings, scope.** F-6 is now a test at 2^20 bytes (`tools/tests/test_vectors_gen_battery.py`), which pins the families that catch each canary; Philox4x64 at 4 rounds is caught by rank only, with key (0, 0).

## Pros and Cons of the Options

### A. Test set
* A1, good: each family targets a known weakness class: bias, short-range correlation, linear structure over GF(2), lattice structure, collisions. Monobit, collision and the walks have exact nulls, and gap, rank and linear complexity are χ² over exact cells; serial, birthday spacings and block frequency are asymptotic.
* A1, bad: there is no spectral test, so periodic structure is caught only indirectly (serial, walks).
* A2, good: adds the spectral test, and exercises `ferro-fidelity-fft` as a consumer.
* A2, bad: the spectral test's null has a history of errors; it adds an FFT dependency to the battery.
* A3, good: small.
* A3, bad: misses gap, collision, linear complexity and walk-type weaknesses, so it is weaker than the PractRand it replaces.

### B. p-values
* B1, good: reuses functions with stated bounds, and needs no new L1 work.
* B1, bad: even degrees of freedom only, and capped ν, terms and statistic size; the parameter sets of these families can always be chosen with even ν.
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
* J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw, "Parallel random numbers: as easy as 1, 2, 3", Proc. SC'11, 2011 (reduced-round Philox and Crush-resistance).

Clean room (ADR-0004; AGENTS.md rule 7): written from the papers and publication text above. No source code of TestU01, PractRand, Dieharder (GPL; never opened) or the NIST STS was read, and none is to be read for the steps of this ADR; the NIST SP 800-22 worked examples are data printed in the publication.

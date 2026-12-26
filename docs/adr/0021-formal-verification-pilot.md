---
status: proposed
date: 2026-12-26
decision-makers: PTPI founder (the pilot itself, decision of 2026-12-26 quoted in the Context); ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# A formal-verification pilot: Kani, Verus and Lean

Related: [ADR-0002](0002-real-scalar-and-precision-modes.md) (the `Real` backends and the
error-free transformations), [ADR-0004](0004-clean-room-and-consumer-contributions.md)
(clean room), [ADR-0005](0005-evidence-gated-merges-and-ratchet.md) (evidence gates),
[ADR-0007](0007-fixed-point-separate-from-real.md) (fixed point),
[ADR-0016](0016-random-numbers.md) (the RNG counter and Lemire's method). FerroAstro is
covered by the pilot's recommendation (Decision, item 6); it gets its own ADR only if the
founder adopts a tool for it.

## Context and Problem Statement
Today's assurance is empirical. Bounds are stated and pre-registered (TST-001 to TST-006),
checked against an independent high-precision oracle (ADR-0014), and protected by
planted-mutant checks, the ratchet and cross-platform digests. That shows the code meets its
bounds on every registered input. It does not prove it does so on every input. No formal
verification tool is used in ferro-fidelity or FerroAstro: a search of both repositories at
65c5fb8 and 03560cf finds no Verus, Kani, Prusti, Creusot or Aeneas.

On 2026-12-26 the founder asked for a pilot of Kani, Lean and Verus "to find how to do formal
verification of the entire code base". The question this ADR answers is how to run that pilot
so that its three results can be compared and turned into a per-layer recommendation.

## Decision Drivers
- Comparable results: at least one property is attempted by two tools, so effort and run time
  can be set side by side.
- Coverage of the code's real shape: integer and bit-level code (fixed point, the RNG counter,
  Lemire, the vector parsers) and floating-point numerics (error-free transformations,
  double-double, the stated error bounds of L1 and L2).
- No change to shipped behaviour: the pilot adds proofs and harnesses, never edits a library
  function's semantics, and adds no run-time dependency (DEP-023).
- Clean room (AGENTS.md rule 7, ADR-0004): permissive tools and libraries only; no GPL or LGPL
  source is read or linked.
- Lean proofs are built only in the Lean-lane session, under the host account reserved for Lean
  builds. The maintainer session plans, states and reviews the Lean target but never builds
  Lean on this host.
- CI cost: proof jobs are informational at first and run on GitHub-hosted runners only
  (ferro-fidelity is public).

## The three tools

| | Kani | Verus | Lean 4 |
|---|---|---|---|
| Kind | Bounded model checker over Rust MIR, through CBMC; bit-precise | Deductive verifier for annotated Rust, discharged by an SMT solver | Interactive theorem prover with a proof library |
| Proves for our code | Absence of panics, overflow, out-of-bounds and `unwrap` failure on every input within stated bounds; functional properties against a reference spec written in Rust; bit-level floating-point facts, since CBMC models IEEE 754 binary32/64 bit-precisely | Functional correctness of integer, array and control-flow code against `requires`/`ensures` specs, unbounded (loop invariants); floating point is limited (no rounding model to reason about error bounds) | Any mathematical statement, including the rounding-error bounds of L1 and L2 (γₙ-style bounds, the exactness of 2Sum, Fast2Sum and 2Prod, double-double bounds), given an IEEE binary64 model |
| Ties to the Rust code | Directly: harnesses are `#[kani::proof]` functions next to the code, compiled with the real crate. Inline assembly is not supported, so any path through it (for example `libm::fma`, below) needs a soft build or a stub | Directly, but only for code written inside `verus!{}` with its own annotations; checking the shipped crate means either annotating it or keeping a verified copy | Indirectly. The founder chose (Q1) the **shared specification**: the Lean proof is about a model, and Kani proves the Rust agrees with a Rust transcription of that model (section 3). Charon/Aeneas translation is used only for T1 (integer code); it has no floating-point support. Hand transcription alone is not used |
| Bounded or not | Bounded (loops unrolled to a stated depth; small fixed-size code is complete) | Unbounded | Unbounded |
| Licence | Apache-2.0 OR MIT. Back end CBMC: a BSD-style licence with an attribution clause, entry check at 15.1; SAT solvers (CaDiCaL, MiniSat: MIT) | MIT; `vstd` MIT; solver Z3 MIT | Lean 4 Apache-2.0; Mathlib Apache-2.0; Charon and Aeneas Apache-2.0 (entry check at 15.1) |
| Toolchain and pinning | `kani-verifier` crate at a pinned version, which brings its own pinned nightly Rust; GitHub action pinned by SHA | A pinned release binary (SHA-256 recorded), with its own pinned Rust toolchain and Z3 | `lean-toolchain` file, `lake-manifest.json` pinning Mathlib by commit, Charon/Aeneas pinned by commit |
| Expected CI cost | Minutes per harness for integer code; bit-precise f64 arithmetic can take much longer (measured in the pilot) | Seconds to minutes per module | A cold Mathlib build is long; with the published Mathlib cache, minutes |
| Main risk | State explosion on floating point and loops; only as strong as its bounds | Annotation burden and divergence from the shipped code | No ready IEEE binary64 model in Mathlib; the Rust-to-Lean link is the weak point |

**Not used:** Flocq (a Coq library) is LGPL-3.0, so it is neither read nor ported. The Lean IEEE
model is written from published descriptions: IEEE 754-2019, Boldo and Melquiond's book and
papers as text, Muller et al.'s *Handbook of Floating-Point Arithmetic*, and the error-free
transformation papers already cited in ADR-0002 and `eft.rs`. Prusti, Creusot and hax are
noted as alternatives, not piloted.

### Tool trade-offs
Kani and Verus are both piloted because they trade the same things in opposite directions.
- **Kani** is a bounded model checker. It needs little specification, models floating point
  bit-precisely, and runs on the shipped code (except through inline assembly, which it does not
  support). But its proofs hold only within the
  stated bounds (loop unwinding, input ranges), and its cost can blow up, especially on
  floating-point arithmetic.
- **Verus** is deductive and unbounded, so a proved property holds for every input. But it needs
  heavy specification (pre- and postconditions, loop invariants), supports floating point only
  minimally, and accepts only a restricted subset of Rust, so code must be written or copied in
  its style.
- **Lean** is the only one of the three that proves error-bound theorems. It works on a model
  of the code, not on the code itself, so it needs a link to the Rust (section 3 below; Q1).

## Considered Options
- **P1: pilot all three tools on overlapping targets** (the founder's request), then recommend.
- P2: pilot one tool at a time, Kani first. Cheaper, but the comparison the founder asked
  for comes late.
- P3: adopt a single tool everywhere now. Premature: no measurement exists.

## Decision Outcome
Chosen: **P1**, with the targets, measures and plan below, and the founder's answers to Q1 to Q5 (Q1 a, Q2 a, Q3 a, Q4 a, Q5 a).

### Decision (founder, 2026-12-26)
The founder answered the five questions on 2026-12-26. The answers as given:
- **Q1, the Rust-to-Lean link:** "Shared spec + Kani (Recommended)". The founder first asked
  "Why Kani and Veris. What are the trade-offs"; after the trade-offs above were explained,
  the founder chose this option. The Lean proof is about a model function, and a Kani harness
  proves the Rust equals that model bit for bit.
- **Q2 and Q4:** "Separate crate; info CI (Recommended)". Verus code lives in the unpublished
  `verify/verus-pilot/` crate, with a Kani equivalence proof against the shipped code, and the
  proof jobs are informational on GitHub-hosted runners.
- **Q3:** "Hand to [the Lean-lane session] (Recommended)". The Lean proofs go to the Lean-lane
  session, with the hand-off packet sent to it by the maintainer session. (The option named that
  session by an internal label, replaced here in brackets.)
- **Q5:** "ff + FerroAstro (Recommended)". The report recommends per layer for both
  ferro-fidelity and FerroAstro, with cost estimates.

### 1. Pilot targets
Three small targets, each attempted by more than one tool where the tool can express it, so
the results compare.

| Target | Code | Property | Kani | Verus | Lean |
|---|---|---|---|---|---|
| **T1, the 256-bit counter** | `ferro-fidelity-rng` `stream.rs`: `counter_add`, `Stream::at` | (i) `counter_add(c, n)`, read as a 256-bit integer, equals (c + n) mod 2²⁵⁶ and never panics; (ii) `Stream::at(k, c, w)` equals (`PartialEq`, which compares the logical state and ignores the block cache) `Stream::new(k, c)` advanced by w words | (i) complete: four words, no unbounded loop. (ii) bounded: w ≤ 8 words, with the Philox refill stubbed, which is sound because equality ignores the cache. For all w, (ii) follows inductively from (i) and the one-word step, which Kani proves for symbolic state | (i) and (ii), unbounded (induction on w), in the pilot crate | (i) and (ii) on the Aeneas translation of `counter_add` and the stepping logic; the files are generated by the maintainer session (a Rust-side step), checked by a Lean build in the Lean-lane session |
| **T2, error-free transformations** | `ferro-fidelity-real` `eft.rs`: `two_sum`, `fast_two_sum`, `two_prod` | s = RN(a + b) and s + t = a + b exactly for finite a, b whose sum does not overflow; the same for Fast2Sum under its exponent precondition; for 2Prod, p = RN(a·b) and p + e = a·b exactly, barring overflow and underflow of e. `two_prod` computes e with `fma`, a single rounding of a·b − p | the link only (section 3): native ops equal the transcribed model; and the EFT identities themselves, bit-precise, as a measured cross-check (f32 analogues if f64 does not finish) | records that rounding is not expressible | the main proof, on the IEEE model with RN(+), RN(×) and fma as single-rounding primitives |
| **T3, fixed point and Lemire** | `ferro-fidelity-fixed` `exact.rs`: `shr_round`, `div_round`, `rescale`, `fit`, `wrap` (all within u128/i128); `ferro-fidelity-rng` `integer.rs`: `lemire_threshold`, `below` | no panic or overflow on any input; each named function equals its definition computed in a reference of wider width (u128 inputs need a 256-bit reference written in the harness, as two u128 halves); `lemire_threshold(s)` = 2⁶⁴ mod s (= (−s) mod s); `below` terminates its loop iteration with a value in [0, s), and the uniformity lemma (each value in [0, s) is hit by exactly ⌊2⁶⁴/s⌋ accepted products) | all except the uniformity lemma at 64 bits; `below` with a stubbed stream and an unwind bound of 2 iterations; the uniformity lemma exhaustively on u8 and u16 analogues of the same code | Lemire: the threshold and the uniformity lemma at 64 bits, unbounded | not attempted |

T1 compares all three tools on the same integer property. T2 compares Kani and Lean on the
same floating-point property. T3 measures Kani at a scale nearer a whole crate, and compares Kani
(small analogues) with Verus (full width) on the uniformity lemma.

**FMA in `two_prod`.** `two_prod` calls `f64_math::fma`, which calls `libm::fma` from the pinned
`libm` 0.2.16. With its `arch` feature that path uses run-time CPU detection and inline assembly
on x86_64 (`vfmadd213sd`) and aarch64 (`fmadd`). Kani does not support inline assembly. Two
routes were weighed:
- **Chosen: build `libm` with its `force-soft-floats` feature under `cfg(kani)` only.** Kani then
  checks the correctly rounded soft-float `fma` path, that is real Rust code from the same pinned
  crate. What is proved: `two_prod`'s exactness, given the soft path. What is not proved: that the
  hardware instruction the shipped build uses agrees with the soft path. That agreement rests on
  IEEE 754 requiring fma to be correctly rounded, and on the existing cross-platform digests,
  which already compare x86_64 and aarch64 bit for bit. The cost is SAT effort: a soft 64-bit fma
  is large for a bit-precise checker. If it does not finish within the job's time limit, that is a
  recorded result, and the route falls back to the stub below for `two_prod` only.
- Rejected as the primary route: `kani::stub(fma, model)`. A stub replaces the shipped code, so
  the result would be an assumption about `fma`, not a proof about it.

### 2. What each attempt records
For every tool and target: the property as stated; whether it was proved, partly proved (with
which bound or which precondition), or not expressible; the proof effort (person-hours and
lines of harness, spec or proof, counted separately from the code); the wall-clock and CPU
time on the CI runner, cold and cached as defined per tool below; peak memory; anything the tool found (a bug,
an unstated precondition, a misleading doc); and the maintenance cost, meaning what has to
change when the code changes.

**Cold and cached.** Kani has no proof cache: cold means a fresh runner with the toolchain
installed from scratch, cached means the toolchain restored from the Actions cache; the proof
itself always reruns. Verus: cold is a full verification, cached is the same run with the
toolchain cached (Verus also reruns its proofs). Lean: cold builds Mathlib from source, cached
uses the published Mathlib cache and rebuilds only `proofs/lean/`.

**Planted mutants.** Every (tool, target) pair has at least one planted mutant, committed as a
reproducible patch under `verify/mutants/` (for example a dropped carry, a swapped operand, an
off-by-one threshold, a wrong rounding direction). "Fails" means: Kani reports a failed check or
a counterexample; Verus reports a failed `ensures` or assertion; Lean fails to build. A Lean proof
is about the model, so only the Kani link of section 3 can catch a mutant of the Rust code; the
Lean mutant is a mutant of the transcribed model, and both the Lean build and the Kani link
must then fail.

### 3. The Rust-to-Lean link and the Lean hand-off
The founder chose the shared specification (Q1). For T2 it has three parts:
1. **The model, in Lean.** The Lean-lane session writes an IEEE 754 binary64 model at the bit
   level: the encoding, RN(+), RN(−), RN(×) and fma as single-rounding primitives, each defined
   on the sign, exponent and significand fields. The EFT theorems are proved about this model.
2. **The transcription, in Rust.** The maintainer session transcribes the model's bit-level
   definitions of RN(+), RN(×) and fma as Rust integer code (`u64` and `u128` arithmetic on the
   fields), line for line, in a `#[cfg(kani)]` module. The Lean-lane session reviews the
   transcription against the Lean source, and a refuting check reviews it again; the review is
   recorded in the pilot report.
3. **The link, in Kani.** Kani proves the transcription equals the native `f64` operation
   (`+`, `*`, and the soft-float `fma` above) bit for bit on all finite inputs whose results do
   not overflow. Inputs or results that are NaN are assumed away, because NaN payloads are not
   deterministic across platforms. This validates the model itself against the real operations.
   The EFT result then carries over: the Rust `two_sum`, `fast_two_sum` and `two_prod` are
   compositions of those operations, so the Lean theorem about the model's composition applies to
   them.

The link is therefore not "Rust equals a model of `two_sum`", which would be nearly a tautology,
but "each native operation equals the bit-level model the theorem is about".

**Hand-off packet** to the Lean-lane session: the T1 and T2 statements; the list of model
primitives (encoding, RN(+), RN(−), RN(×), fma, all as single-rounding primitives); the required
facts with their sources (section References); the pinned `lean-toolchain` and Mathlib commit;
for T1, the Aeneas files generated by the maintainer session with the Charon/Aeneas commits that
produced them; and the location `proofs/lean/` in this repository. GitHub-hosted CI may build the
Lean project; the host-account rule concerns builds on this host only. Until the hand-off is
accepted, 15.4 is blocked, not skipped.

### 4. Where proofs live
- Kani harnesses: `#[cfg(kani)]` modules inside each crate, so they compile against the real
  code and are invisible to normal builds. `cfg(kani)` is added to the workspace `check-cfg`
  list in `Cargo.toml`, so `clippy -D warnings` stays clean.
- Verus: a separate unpublished crate `verify/verus-pilot/` holding the annotated copy of each
  target. It is excluded from the Cargo workspace (`exclude` in the root `Cargo.toml`). A Kani
  equivalence proof, not random tests, shows the copy and the shipped function agree for T1
  and Lemire on all inputs (within the T1 bound for `Stream::at`). The pilot measures whether
  annotating the shipped crate in place would be workable.
- Lean: `proofs/lean/` (a Lake project), with the model, the statements, and for T1 the generated
  Aeneas files and the pinned Charon/Aeneas commits that produced them.
- Mutant patches: `verify/mutants/`.
- REUSE: `REUSE.toml` covers `proofs/lean/`, `verify/` and any generated files (Apache-2.0,
  with the generator named for generated files).

### 5. CI plan
One informational workflow, `formal.yml`, on `ubuntu-24.04` GitHub-hosted runners, never a
required check during the pilot, triggered by `pull_request` and `push` only. Three jobs, each
with a `timeout-minutes` limit:
- `kani`: the pinned action, harnesses selected by name. `cargo kani setup` downloads its
  bundle without a published hash; recording and checking that hash is a 15.1 item.
- `verus`: the pinned release binary, its SHA-256 checked before use.
- `lean`: the elan installer pinned by SHA (or its SHA-256 checked), the pinned toolchain,
  `lake exe cache get`, then `lake build`.

Each job records its time and result in the pilot report. Every action is pinned by SHA, with
`permissions: contents: read` and `persist-credentials: false`. Making any job required is a
founder decision after the report.

### 6. The pilot report and the recommendation
`docs/validation/formal-verification-pilot.md` gives the table of section 2 for every
attempt. It ends with a recommendation per layer and per crate family of ferro-fidelity
(L0 arithmetic, fixed point, L1 functions, L2 algorithms, L3 tooling) and of FerroAstro
(time and frames, force models, propagators, the Orekit port crates). For each, it names
which tool (or none) and which property class: no-panic, functional and bit-exact, or
error-bound. It also estimates the cost of covering the whole code base that way. Adoption
is then a founder decision, with its own ADR per repository.

### Consequences
- Good: the founder's question gets a measured answer instead of an opinion; the no-panic rule
  (AGENTS.md rule 5) gets a first proof-based check; T2 is the first machine-checked statement
  about ff's floating-point core.
- Bad: three new toolchains to pin and audit; the Lean target depends on another session's
  capacity; bit-precise f64 checking, above all the soft-float fma, may be too slow, which is
  itself a pilot result; the hardware fma path is covered by IEEE 754 and the digests, not by a
  proof.
- Neutral: no shipped behaviour changes, no vector or golden value changes, no run-time
  dependency is added.

### Confirmation
TST-009 and TST-010 (pilot conduct and CI), DEP-023 (tools stay out of the run-time graph and
pass the licence audit). A refuting check of each pilot PR tries planted mutants against the
proofs.

## More Information

### ROADMAP
Step 15, with sub-steps 15.1 to 15.5 (ROADMAP "Step 15 in detail"). It runs in parallel with
steps 3, 12, 13 and 14. It touches no crate's public API.

### References (AGENTS.md rule 7)
- Kani: the Kani Rust Verifier documentation and repository (Apache-2.0/MIT); CBMC (Clarke,
  Kroening and Lerda 2004) for its bit-precise floating-point model.
- Verus: Lattuada et al., "Verus: Verifying Rust Programs using Linear Ghost Types", OOPSLA
  2023, and the Verus documentation (MIT).
- Lean 4 and Mathlib documentation (Apache-2.0).
- Aeneas: Ho and Protzenko, "Aeneas: Rust verification by functional translation", ICFP 2022,
  and the Charon/Aeneas repositories.
- Floating-point model: IEEE 754-2019; Muller et al., *Handbook of Floating-Point Arithmetic*,
  2nd ed., 2018; Boldo and Melquiond, *Computer Arithmetic and Formal Proofs*, 2017, as text
  only; Joldes, Muller and Popescu 2017 (ACM TOMS 44(2)) for the error-free transformations,
  as `eft.rs` cites.
- Not read: Flocq (LGPL-3.0), or any GPL or LGPL source.

### Founder questions (decided 2026-12-26; see Decision)
1. **Q1, the Rust-to-Lean link for T2.**
   - (a) Shared spec: the Lean proof is about a model function, and a Kani harness proves the
     Rust equals the model bit for bit. *Recommended:* it uses two pilot tools together and
     needs no float support from the translator.
   - (b) Charon/Aeneas translation first, falling back to (a).
   - (c) Hand transcription, reviewed.
2. **Q2, where Verus code lives during the pilot.**
   - (a) A separate unpublished `verify/verus-pilot/` crate with an equivalence check against
     the shipped code. *Recommended:* it leaves shipped crates untouched.
   - (b) Annotate the shipped crate in place behind a feature.
3. **Q3, the Lean hand-off.**
   - (a) The Lean-lane session takes the Lean proofs as a Lean-lane item, and the maintainer
     session sends the packet. *Recommended.*
   - (b) Defer the Lean target until that session has capacity, and run Kani and Verus now.
4. **Q4, the pilot's CI.**
   - (a) Informational jobs on GitHub-hosted runners, never required during the pilot.
     *Recommended.*
   - (b) Run the proofs locally only and report, with no CI jobs.
5. **Q5, scope of the report.**
   - (a) Recommend per layer for both ferro-fidelity and FerroAstro, with cost estimates.
     *Recommended:* it answers "the entire code base".
   - (b) ferro-fidelity only, with FerroAstro in a later pilot.

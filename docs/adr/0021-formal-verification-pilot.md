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
- Lean builds run only as `workflow_user`, and the Lean lane belongs to the workflow_user session
  (w7:p9). This session (w7:pA) plans and reviews the Lean target but never runs Lean.
- CI cost: proof jobs are informational at first and run on GitHub-hosted runners only
  (ferro-fidelity is public).

## The three tools

| | Kani | Verus | Lean 4 |
|---|---|---|---|
| Kind | Bounded model checker over Rust MIR, through CBMC; bit-precise | Deductive verifier for annotated Rust, discharged by an SMT solver | Interactive theorem prover with a proof library |
| Proves for our code | Absence of panics, overflow, out-of-bounds and `unwrap` failure on every input within stated bounds; functional properties against a reference spec written in Rust; bit-level floating-point facts, since CBMC models IEEE 754 binary32/64 bit-precisely | Functional correctness of integer, array and control-flow code against `requires`/`ensures` specs, unbounded (loop invariants); floating point is limited (no rounding model to reason about error bounds) | Any mathematical statement, including the rounding-error bounds of L1 and L2 (γₙ-style bounds, the exactness of 2Sum, Fast2Sum and 2Prod, double-double bounds), given an IEEE binary64 model |
| Ties to the Rust code | Directly: harnesses are `#[kani::proof]` functions next to the code, compiled with the real crate | Directly, but only for code written inside `verus!{}` with its own annotations; checking the shipped crate means either annotating it or keeping a verified shadow copy | Indirectly. Three ways, ranked in the pilot: (a) translation of the Rust into Lean by Charon and Aeneas; (b) a shared specification, the Lean proof about a model function plus a Kani harness proving the Rust equals that model bit for bit on the same inputs; (c) hand transcription, reviewed (weakest) |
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
  bit-precisely, and runs on the unchanged shipped code. But its proofs hold only within the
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
  `verify/verus-pilot/` crate, with an equivalence check against the shipped code, and the
  proof jobs are informational on GitHub-hosted runners.
- **Q3:** "Hand to w7:p9 (Recommended)". The T2 Lean proof goes to the workflow_user session's
  Lean lane, with the packet sent by herdr.
- **Q5:** "ff + FerroAstro (Recommended)". The report recommends per layer for both
  ferro-fidelity and FerroAstro, with cost estimates.

### 1. Pilot targets
Three small targets, each attempted by more than one tool where the tool can express it, so
the results compare.

| Target | Code | Property | Kani | Verus | Lean |
|---|---|---|---|---|---|
| **T1, the 256-bit counter** | `ferro-fidelity-rng`: `counter_add` and `Stream::at` (`stream.rs`) | `counter_add(c, n)` read as a 256-bit integer equals (c + n) mod 2²⁵⁶; never panics; `Stream::at(k, c, w)` is in the same logical state as `Stream::new(k, c)` advanced by w words | yes (complete: four words, no unbounded loop) | yes (unbounded spec) | yes, via Charon/Aeneas (option a) |
| **T2, error-free transformations** | `ferro-fidelity-real`: `two_sum`, `fast_two_sum`, `two_prod` (`eft.rs`) | s = RN(a + b) and s + t = a + b exactly for all finite a, b without overflow; the same for Fast2Sum under its exponent precondition; p + e = a·b for 2Prod barring overflow and underflow of e | yes, bit-precise (measured; may need f32 analogues if f64 does not finish) | expected not expressible (records why) | yes: the main proof, on the IEEE model; tied to Rust by option (b) or (a) |
| **T3, fixed point and Lemire** | `ferro-fidelity-fixed` exact arithmetic (`exact.rs`), `lemire_threshold` and `below` (`integer.rs`) | no panic or overflow on any input; each operation equals its mathematical definition in a wider integer type, with the stated rounding and saturation; Lemire's result is uniform-unbiased by construction (the rejection threshold is (−s) mod s) | yes (all three) | Lemire only | not attempted |

T1 compares all three tools on the same integer property. T2 compares Kani and Lean on the
same floating-point property. T3 measures Kani at a scale nearer a whole crate.

### 2. What each attempt records
For every tool and target: the property as stated; whether it was proved, partly proved (with
which bound or which precondition), or not expressible; the proof effort (person-hours and
lines of harness, spec or proof, counted separately from the code); the wall-clock and CPU
time of a cold and a cached run on the CI runner; peak memory; anything the tool found (a bug,
an unstated precondition, a misleading doc); and the maintenance cost, meaning what has to
change when the code changes. A planted mutant in each target, for example a dropped carry,
a swapped operand or an off-by-one threshold, must make the proof fail. Otherwise the proof
is vacuous.

### 3. The Lean lane hand-off
The Lean work runs in the workflow_user session (w7:p9), which builds Lean as
`workflow_user`; this session writes the target's statement, reviews the proof and integrates
the result. The hand-off packet is the T2 statement, the IEEE model's required facts with
their sources, the pinned `lean-toolchain` and Mathlib commit, and the location
`proofs/lean/` in this repository. GitHub-hosted CI may build the Lean project, because the
"only as workflow_user" rule is about this host's accounts, not about CI runners. Until the
hand-off is accepted, 15.4 is blocked, not skipped.

### 4. Where proofs live
- Kani harnesses: `#[cfg(kani)]` modules inside each crate, so they compile against the real
  code and are invisible to normal builds.
- Verus: a separate unpublished crate `verify/verus-pilot/` holding the annotated copy of each
  target, plus a Kani or test check that the copy and the shipped function agree bit for bit
  on random and edge inputs. The pilot measures whether annotating the shipped crate in place
  is workable.
- Lean: `proofs/lean/` (a Lake project), with the model, the statements and, for option (a), the
  generated Aeneas files and the pinned Charon/Aeneas commits that produced them.

### 5. CI plan
One informational workflow, `formal.yml`, on `ubuntu-24.04` GitHub-hosted runners, never a
required check during the pilot. Three jobs:
- `kani`: the pinned action, harnesses selected by name;
- `verus`: the pinned release binary, its SHA-256 checked before use;
- `lean`: elan with the pinned toolchain, `lake exe cache get`, then `lake build`.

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
  capacity; bit-precise f64 checking may be too slow, which is itself a pilot result.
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
   - (a) The workflow_user session (w7:p9) takes the T2 proof as a Lean-lane item, and I send
     the packet by herdr. *Recommended.*
   - (b) Defer the Lean target until that session has capacity, and run Kani and Verus now.
4. **Q4, the pilot's CI.**
   - (a) Informational jobs on GitHub-hosted runners, never required during the pilot.
     *Recommended.*
   - (b) Run the proofs locally only and report, with no CI jobs.
5. **Q5, scope of the report.**
   - (a) Recommend per layer for both ferro-fidelity and FerroAstro, with cost estimates.
     *Recommended:* it answers "the entire code base".
   - (b) ferro-fidelity only, with FerroAstro in a later pilot.

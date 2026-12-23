<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Statistical batteries for ferro-fidelity-rng (ROADMAP 9.3)

These batteries were run once on 2026-12-23. The results are **informational only**: they are not
a merge gate, and they are not part of the repository or CI (founder decision Q4, ADR-0016). No
battery code is vendored or committed. The batteries, the harness and the feeder were built in a
scratch directory outside the repository and deleted afterwards.

## What was run

| Run | Battery | Input | Key and counter | Statistics | Result |
|---|---|---|---|---|---|
| 1 | TestU01 BigCrush | raw stream words, each 64-bit word read as two 32-bit words, low half first (`unif01_CreateExternGenBits`) | `Key::new(0, 0)`, counter 0 | 160 | all passed |
| 2 | TestU01 BigCrush | `uniform::<f64>` on [0, 1), one stream word per value (`unif01_CreateExternGen01`) | `Key::from_seed(20261223, 0)`, counter 0 | 160 | all passed |
| — | PractRand | — | — | — | **not run** (see below) |

TestU01 reports a test as failed when its p-value falls outside [0.001, 0.999]. Every p-value was
inside that range:

* Run 1: smallest 1.1·10⁻³ (`smultin_MultinomialOver`), then 2.8·10⁻³
  (`sknuth_CouponCollector`); largest 0.9985 (`sknuth_MaxOft`).
* Run 2: smallest 0.02 (`smarsa_MatrixRank`, `snpair_ClosePairs`); largest 0.9960
  (`snpair_ClosePairs`).

Over 160 statistics, values this close to the thresholds are expected. Wall time was 2 h 00 min for
run 1 and 2 h 36 min for run 2, the two running in parallel. TestU01 reports CPU time of 1 h 38 min
and 1 h 40 min.

## Software and build

* **TestU01 1.2.3** (P. L'Ecuyer and R. Simard): `TestU01.zip` from
  `http://simul.iro.umontreal.ca/testu01/TestU01.zip`, retrieved 2026-12-23, SHA-256
  `bc1d1dd2aea7ed3b3d28eaad2c8ee55913f11ce67aec8fe4f643c1c0d2ed1cac`. Its licence was checked
  again on 2026-12-23. The copyright page says TestU01 is under the Apache License 2.0 since
  2020-11-09, and that this notice replaces the file headers. Built with `./configure && make`
  (GCC 13.3.0, x86_64, Intel Core i9-13900).
* **Harness**: a 20-line C program that reads the stream from stdin and calls
  `bbattery_BigCrush`. It was written for this run and is not kept; its SHA-256 was
  `6f0a0822064f0f2be88f9ba394c7e2ad927e6ef9759feb3794660b063fff6176`.
* **Feeder**: a scratch binary built in release mode on this crate at the 9.3 working tree. It
  writes little-endian 64-bit words: either `Stream::next_u64` or the bits of `uniform::<f64>`.
  Before the runs, the feeder's first block under key (0, 0) and counter 0 matched the Random123
  known answer (row RNG-PHILOX4X64-R10-KAT-L41).
* **Commands** (in the scratch directory):
  * `rnggen raw64 key 0 0 | ./tu_stdin bits big philox4x64-10-raw32-key-0-0`
  * `rnggen f64 seed 20261223 0 | ./tu_stdin u01 big philox4x64-10-f64-from_seed-20261223-0`

## PractRand: not run

PractRand (C. Doty-Humphrey; public domain by its `license.txt`, rechecked 2026-12-23) was not
run.

* The official SourceForge download of 0.95 failed: it returned 403 and 404 errors from the
  mirrors.
* A GitHub mirror of the releases was built in scratch: `tylov-fork/PractRand` at commit
  `8ffe325`, with its licence text matching.
* The session's permission policy refused both attempts to run it: first to 2⁴⁰ bytes, then to
  2³⁵ bytes with a time limit.

PractRand is therefore open. A run from an official source, up to 2⁴⁰ bytes, can be added to this
report later if the founder wants it.

## Scope of the evidence

These batteries are empirical and single-seed. They check the stream and the f64 conversion
against known kinds of statistical defect. They prove nothing about the generator, and they do
not test double-double uniforms, integers or normals. The registered rows of
`tests/vectors/rng.toml` are the specification. The crate is **not cryptographic**.

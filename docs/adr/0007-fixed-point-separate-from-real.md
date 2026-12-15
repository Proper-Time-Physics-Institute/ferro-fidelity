---
status: proposed
date: 2026-11-30
decision-makers: ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Fixed point is a separate trait from `Real`

## Context and Problem Statement
L0 will hold fixed-point types `Fixed<I, F>` (signed and unsigned Q formats) beside the
floating-point `Real` trait (ADR-0002). `Real` promises floating-point behaviour: `sqrt`,
transcendental functions, NaN and infinity, relative error. If a Q type implemented `Real`,
floating-point algorithms written against `Real` would silently run in fixed point, with
saturation and absolute (LSB) error where they assume relative error.

## Decision Outcome
`Fixed<I, F>` lives in its own L0 crate (`ferro-fidelity-fixed`) behind **its own trait**, and
**does not implement `Real`**. It provides explicit rounding modes (at least truncate toward
negative infinity, truncate toward zero, round-half-even and round-half-away-from-zero), each
**defined exactly against rational arithmetic**; saturating, wrapping and checked operations as
distinct, explicit methods; and exact widening multiply. Conversions between fixed and floating
point are explicit functions with a stated rounding mode. Errors are stated in LSBs.

The fixed-point crate does not depend on `ferro-fidelity-real` (a same-layer dependency would be
allowed by ADR-0001, but none is needed); the oracle (L3) relates the two.

Testing: small Q formats exhaustively against exact rational results; large formats by property
tests against the oracle.

### Conventions proposed for the first implementation (amendment, 2026-12-12, proposed)
Recorded with the requirements NUM-027 to NUM-029, API-006 and DEP-012, for the maintainer to
accept or change before the crate merges (the ADR stays `proposed`):

* **Formats.** `Fixed<I, F>` is signed two's complement of `W = I + F` bits with `I` integer bits
  **including the sign bit**; `UFixed<I, F>` is unsigned of `W = I + F` bits. Worked example:
  Q15 = `Fixed<1, 15>` is 16 bits (1 sign bit, 15 fractional bits), raw integers
  -32768..=32767, values from `MIN = -1` to `MAX = 1 - 2^-15` in steps of `EPSILON = 2^-15`.
  A signed format needs `I ≥ 1` (room for the sign bit): `Fixed<0, F>` fails to compile. The
  one-bit signed format `Fixed<1, 0>` is kept; its range is `{-1, 0}`. Unsigned formats take any
  `1 ≤ W ≤ 64`. Every width is stored in an `i64` or `u64`, and every product, quotient numerator
  and rescaling is formed exactly in 128 bits (`i128`/`u128`).
* **The trait** is `FixedPoint`, sealed (only this crate's types implement it), with the format
  constants `INT_BITS`, `FRAC_BITS`, `WIDTH`, `SIGNED`, `MIN`, `MAX`, `ZERO` and `EPSILON` (one
  LSB, `2^-F`; the name follows `Real::EPSILON`, read as the spacing of the values, which for
  fixed point is absolute and the same over the whole range; zero for `Fixed<1, 0>`, which cannot
  hold it), raw-integer access, the operations below and conversions; raw integers are exchanged
  as `i128`, which holds every raw integer of every format.
* **Rounding modes** `Floor`, `TowardZero`, `HalfEven`, `HalfAwayFromZero` (`#[non_exhaustive]`),
  each the integer `R(t)` of the exact result `t` in LSBs of the target, defined through `⌊t⌋`.
  Every operation rounds **once**, from its exact result.
* **Operations.** Addition, subtraction and negation (exact); multiplication and division of one
  format rounded once; `widening_mul` of any two formats to an exact `WideProduct` (magnitude
  below 2¹²⁸, the sum of the fractional bits); requantization into any format. Each in a
  `checked_*` (`None` on overflow), `saturating_*` (clamped) and `wrapping_*` (modulo 2^W LSBs,
  applied after the one rounding) form, except division, which has **no wrapping form** (a
  quotient by zero has no natural value and the standard integer division panics there, which this
  crate may not). **No operator overloads.** Division by zero: `checked_div` gives `None`;
  `saturating_div` follows a registered convention, `MAX` for a positive dividend, `MIN` for a
  negative one and zero for `0/0` (vector rows FIXED-SATDIV-*).
* **Floating point.** `to_f64(mode)` rounds once to binary64 (exact when `W ≤ 53`);
  `checked_from_f64` and `saturating_from_f64` round the exact binary64 value once with the
  caller's mode; only then does the saturating form apply the special-value and clamping rule of
  Rust's float-to-integer `as` cast: NaN gives `None` or zero, +∞ `None` or `MAX`, −∞ `None` or
  `MIN`, an out-of-range rounded value `None` or the nearer end (the cast's truncation is not
  adopted). There is no wrapping conversion from `f64`.
* **Evidence.** The definitions are pre-registered in `tests/vectors/fixed-point.toml`; the kernels
  are compared with an independent rational reference over every format with `W ≤ 8` (all
  operand pairs, all modes; requantization between every pair of such formats), the typed API on
  every format with `W ≤ 4` and listed formats of 8 bits, wide formats by property tests,
  and an exact-rational golden table (`tests/vectors/golden/fixed_point.csv`, Python `fractions`).
  The default test suite runs a sample (formats up to 5 and 4 bits); the full set of formats up to
  8 bits runs in release in the CI step "fixed-point exhaustive (release)" on every PR. Until the
  L3 oracle crate exists, the in-crate exact reference (rational arithmetic on 320-bit integers in
  the crate's tests) stands in for it as the independent oracle of the large formats.

**Not claimed by this amendment** (follow-ups, not decisions):

* Width-dependent storage (a 16-bit format in an `i16`): every width uses an `i64` or `u64` now.
* Mixed-format division and checked/saturating/wrapping multiplication: only `widening_mul` and
  requantization take two different formats.
* A reproducibility digest set for the crate (a follow-up PR after the crate merges; landed as
  digest set FIXED, vectors FIXED-REPRO-DIGEST and FIXED-REPRO-DIGEST-RUNS, NUM-006 notes).

### Consequences
* Good: the type system stops floating-point algorithms from running on fixed-point values.
* Bad: generic code that wants to cover both must be written against two traits.

### Confirmation
When `ferro-fidelity-fixed` arrives: the exhaustive rounding tests, and a compile-fail test that
`Fixed<I, F>` does not satisfy a `Real` bound, placed in the oracle crate (L3), which depends on
both. Nothing else confirms this ADR until the crate exists. (Landed with the oracle, ADR-0014:
two `compile_fail` doctests in `crates/ferro-fidelity-oracle/src/lib.rs`, for `Fixed<1, 15>` and
`UFixed<0, 16>`, counted by vector ORACLE-FIXED-NOT-REAL-COMPILE-FAIL.)

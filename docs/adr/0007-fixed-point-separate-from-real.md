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

### Consequences
* Good: the type system stops floating-point algorithms from running on fixed-point values.
* Bad: generic code that wants to cover both must be written against two traits.

### Confirmation
When `ferro-fidelity-fixed` arrives: the exhaustive rounding tests, and a compile-fail test that
`Fixed<I, F>` does not satisfy a `Real` bound, placed in the oracle crate (L3), which depends on
both. Nothing else confirms this ADR until the crate exists.

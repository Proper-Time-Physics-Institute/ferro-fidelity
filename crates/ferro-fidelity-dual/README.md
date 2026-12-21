<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ferro-fidelity-dual

The dual-number `Real` backend of ferro-fidelity (layer L0;
[ADR-0013](../../docs/adr/0013-dual-number-real-backend.md)): `Dual<R, N>` carries a value of a
base backend `R` (`f64`, double-double) and `N` first-order derivative components, and implements
`Real`, so any `Real`-generic code computes its values and their directional derivatives
(forward-mode automatic differentiation). Not published yet (pre-0.1).

**Contents** (ROADMAP 11.3): the type with its constructors `constant`, `variable`, `new` and
accessors `value`, `derivative`; the `Real` implementation with a derivative rule for every method
(the formulas of ADR-0013 and its amendment of 2026-12-20, finding 3), zero-direction terms skipped,
and the conventions at non-differentiable points (D1); the constants `LN_2_PARTS` and
`LN_10_PARTS`; and `jacobian_chunked`, an m × n Jacobian in ⌈n/N⌉ evaluations into caller slices.

* **Values** are bit-identical to `R`'s for every expression (NUM-034).
* **Derivatives** have a stated bound per rule and backend, registered in
  `tests/vectors/dual.toml` (`DUAL-<B>-<FN>-DERIV-NORM-ERR`, NUM-035) on each base function's
  stated domain; outside those domains no bound is stated.
* **Comparisons, `is_*`, `total_cmp`, `to_f64` and `to_parts`** see the value only; code that
  leaves `Real` drops derivatives (ADR-0013 C1).
* **Reproducibility:** value and derivative bits are pinned by the digest set DUAL
  (`tests/reproducibility_digest.rs`, ROADMAP 11.4, NUM-036), identical on every supported
  target and in both feature sets.

```rust
use ferro_fidelity_dual::{Dual, Real};

// d/dx (x² sin x) at x = 1, evaluated by generic code on a dual with one direction.
fn g<R: Real>(x: R) -> R { x * x * x.sin() }
let y = g(Dual::<f64, 1>::variable(1.0, 0));
assert_eq!(y.value(), g(1.0_f64)); // bit-identical value
let exact = 2.0 * Real::sin(1.0_f64) + Real::cos(1.0_f64);
assert!((y.derivative()[0] - exact).abs() < 1e-15);
```

`no_std` without `alloc`, features `std` (default) and `libm` as `ferro-fidelity-real`; run-time
dependency `ferro-fidelity-real` only; builds for wasm32 (DEP-013).

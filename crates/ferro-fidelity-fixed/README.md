<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ferro-fidelity-fixed

Fixed-point arithmetic (layer L0 of ferro-fidelity;
[ADR-0007](../../docs/adr/0007-fixed-point-separate-from-real.md)). Not published yet (pre-0.1).

```rust
use ferro_fidelity_fixed::{Fixed, FixedPoint, Rounding, UFixed};

type Q15 = Fixed<1, 15>; // signed, 16 bits, [-1, 1)
let a = Q15::checked_from_f64(0.75, Rounding::HalfEven).unwrap();
let b = Q15::checked_from_f64(-0.5, Rounding::HalfEven).unwrap();
assert_eq!(a.checked_mul(b, Rounding::HalfEven).unwrap().to_f64(Rounding::HalfEven), -0.375);
assert_eq!(Q15::MIN.checked_neg(), None);
let u: UFixed<0, 8> = a.saturating_requantize(Rounding::Floor); // 0.75 in U0.8
assert_eq!(u.to_raw(), 192);
```

* **Formats**: `Fixed<I, F>` signed two's complement with `I ≥ 1` integer bits *including the
  sign bit* and `F` fractional bits (`Fixed<0, F>` does not compile); `UFixed<I, F>` unsigned.
  Total width `W = I + F ≤ 64`; one LSB, `EPSILON`, is `2^-F`. Worked example: Q15 =
  `Fixed<1, 15>` is 16 bits, raw integers -32768..=32767, values `[-1, 1 - 2^-15]` in steps of
  `2^-15`; `Fixed<1, 0>` holds exactly `{-1, 0}`. Raw integers are exchanged as `i128`.
* **Own trait**: both implement the sealed `FixedPoint` trait; neither implements `Real`, and
  the crate does not depend on `ferro-fidelity-real` (DEP-012). No operator overloads.
* **Rounding** (`Rounding::Floor`, `TowardZero`, `HalfEven`, `HalfAwayFromZero`), defined
  exactly: the result for an exact rational `t` (in LSBs of the target) is `R(t)`, with error in
  `(-1, 0]`, below 1 in magnitude, and at most 1/2 LSB respectively. Every operation forms its
  exact result first and rounds once (NUM-027).
* **Overflow**: `checked_*` (`None`), `saturating_*` (clamped) and `wrapping_*` (modulo `2^W`
  LSBs) forms of add, sub, neg, mul, requantization and integer conversion; division has checked
  and saturating forms only. Add, sub, neg, integer conversion and `widening_mul` (any two
  formats, returning an exact `WideProduct`) are exact (NUM-028). Division by zero: `None`, or
  under saturation `MAX`/`MIN`/zero by the sign of the dividend.
* **Binary64**: `to_f64(mode)` (exact for `W ≤ 53`), `checked_from_f64` and
  `saturating_from_f64`, each rounding once with the caller's mode (NUM-029); the saturating
  form then applies the special-value and clamping rule of Rust's float-to-integer `as` cast
  (NaN to zero, ±∞ to `MAX`/`MIN`), not its truncation.
* **Evidence**: bounds and mismatch counts pre-registered in `tests/vectors/fixed-point.toml`;
  the kernels against an independent exact rational reference over every format of up to 8 bits
  (all operand pairs, all modes, requantization between every pair of formats), the typed API on
  every format of up to 4 bits and listed 8-bit formats, property tests on formats of 16 to 64
  bits, and the golden table `tests/vectors/golden/fixed_point.csv` (Python `fractions`). The
  default suite runs the sweeps up to 5 and 4 bits; the test-only feature `exhaustive` widens them
  to 8 bits, run in release by the CI step "fixed-point exhaustive (release)".
* `no_std` without `alloc`, features `std` (default) and `libm` that change nothing; builds for
  wasm32; no dependency.

Licence: Apache-2.0.

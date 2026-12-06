<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ferro-fidelity-special

Special functions with stated, tested error bounds, in `f64` and double-double (layer L1 of
ferro-fidelity; [ADR-0008](../../docs/adr/0008-elementary-and-special-functions.md)). Not
published yet (pre-0.1).

**Contents so far:** Carlson's symmetric elliptic integrals of real arguments, R_F, R_C, R_D and
R_J (`rf`, `rc`, `rd`, `rj`; requirement NUM-007), by the duplication algorithms of Carlson 1995
(arXiv:math/9409227) with truncation tolerance u²/16; and Legendre's elliptic integrals K(k),
E(k), F(φ, k), E(φ, k) and Π(φ, α², k) (`ellipk`, `ellipe`, `ellipf`, `ellipeinc`, `ellippi`;
modulus k, characteristic α²; NUM-008), from Carlson's integrals by DLMF 19.25 written with
arguments formed without subtraction (ADR-0008); and erf, erfc, Φ and Φ⁻¹ (`erf`, `erfc`,
`norm_cdf`, `norm_inv`; NUM-009, NUM-010): erf by the positive-term series DLMF 7.6.2 for |x| ≤ 2
and 1 − erfc beyond; erfc never as 1 − erf where erfc < ½ (1 + erf|x| for x < 0, 1 − erf only
for 0 ≤ x ≤ 0.476936, the continued fraction DLMF 7.9.2 above); Φ(x) = ½ erfc(−x/√2); Φ⁻¹ by
Newton's method from a binary64 seed; and ln |Γ| and Γ (`ln_gamma`, `ln_gamma_signed`, `gamma`;
NUM-011): the series DLMF 5.7.3 around 1 and 2 (minus ln x on (0, 1)), downward recurrence on
(2, 20), the Stirling series DLMF 5.11.1 from 20, upward recurrence on [−20, 0) and the
reflection formula DLMF 5.5.3 only below −20; Γ = exp(ln Γ) for x > 0 (exact factorials for the
integers 1 to 23) and the reflection formula for x < 0. The coefficients are a constant table
generated once by `tools/gamma_coeffs.py` (mpmath).

```rust
use ferro_fidelity_special::{DoubleDouble, rf};

let f: f64 = rf(1.0, 2.0, 4.0);
let dd: DoubleDouble = rf(DoubleDouble::ONE, DoubleDouble::TWO, DoubleDouble::from_f64(4.0));
assert_eq!(f, dd.to_f64()); // the f64 result is the double-double result rounded once
```

* **API** (API-002): one sealed trait `Special` for `f64` and `DoubleDouble`, and free generic
  functions. Each f64 result is the double-double result rounded once to nearest.
* **Bounds** (engineering targets, `tests/vectors/special-functions.toml`): double-double relative
  error ≤ 256 u² (R_F, R_C) and ≤ 512 u² (R_D, R_J), u² = 2⁻¹⁰⁶, for arguments in
  {0} ∪ [2⁻¹⁰⁰, 2¹⁰⁰]; ≤ 512 u² (K), 1024 u² (E, F), 2048 u² (Π, −½ ≤ α² ≤ 1 − 2⁻²⁰) and
  4096 u² (Π, −1 ≤ α² < −½), and E(φ, k) with error / F(φ, k) ≤ 2048 u², for 0 ≤ φ ≤ π/2 and
  k² ≤ 1 − 2⁻¹⁰⁰ (E also at k² = 1); erf ≤ 256 u² (x = 0 or |x| ≥ 2⁻⁹⁰⁰), erfc ≤ 512 u²
  (x ≤ 6) and 8192 u² (6 < x ≤ 25), Φ ≤ 2048 u² (x ≥ −8) and 32768 u² (−35 ≤ x < −8), Φ⁻¹
  ≤ 4096 u² relative in x (min(p, 1 − p) ≥ 2⁻⁸⁹⁰); ln Γ absolute error / max(1, |ln |Γ||)
  ≤ 256 u² (2⁻¹⁰⁰⁰ ≤ x ≤ 2¹⁰⁰⁰) and 1024 u² (−1000 ≤ x < 0), Γ relative error / (1 + |ln Γ(x)|)
  ≤ 512 u² (2⁻¹⁰⁰⁰ ≤ x ≤ 169) and / (1 + |ln Γ(1 − x)|) ≤ 2048 u² (−150 ≤ x < 0), negative x at
  distance ≥ 2⁻³⁰ from an integer; f64 ≤ 1 ulp (ln Γ: ulps of max(1, |ln |Γ||)); as each
  function's rustdoc states. Checked against mpmath golden tables (`tests/vectors/golden/`) and astro-float (R_C
  closed forms; the AGM for K and E; the Landen transformation for F, E(φ, k) and Π near
  k² = 1).
* **Domain errors** return NaN (Φ⁻¹ outside [0, 1]), divergent integrals `+∞`, Φ⁻¹(0) = −∞
  and Φ⁻¹(1) = +∞; Γ(±0) = ±∞, Γ is NaN at the negative integers and ln |Γ| is +∞ at the
  non-positive integers; nothing panics. Cauchy principal values
  (also Π with α² > 1), k² > 1 and complex arguments are out of scope.
* `no_std`, features `std` (default) and `libm` as in `ferro-fidelity-real` (neither changes a
  result); builds for wasm32. Its only dependency is `ferro-fidelity-real` (DEP-008).

Licence: Apache-2.0.

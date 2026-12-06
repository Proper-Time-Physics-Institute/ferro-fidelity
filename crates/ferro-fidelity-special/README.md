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
Newton's method from a binary64 seed. ln Γ and Γ follow (ROADMAP step 4).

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
  ≤ 4096 u² relative in x (min(p, 1 − p) ≥ 2⁻⁸⁹⁰); f64 ≤ 1 ulp; as each function's rustdoc
  states. Checked against mpmath golden tables (`tests/vectors/golden/`) and astro-float (R_C
  closed forms; the AGM for K and E; the Landen transformation for F, E(φ, k) and Π near
  k² = 1).
* **Domain errors** return NaN (Φ⁻¹ outside [0, 1]), divergent integrals `+∞`, Φ⁻¹(0) = −∞
  and Φ⁻¹(1) = +∞; nothing panics. Cauchy principal values
  (also Π with α² > 1), k² > 1 and complex arguments are out of scope.
* `no_std`, features `std` (default) and `libm` as in `ferro-fidelity-real` (neither changes a
  result); builds for wasm32. Its only dependency is `ferro-fidelity-real` (DEP-008).

Licence: Apache-2.0.

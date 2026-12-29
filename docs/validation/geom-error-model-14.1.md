<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Error model of the 3D vectors and rotations (ROADMAP 14.1, ADR-0020)

This note gives the proof and the exact constant of every bound in ADR-0020's error-bound table,
the registered thresholds, and the outcome of ADR-0020's source entry checks. It is written before
any Rust (TST-006). ROADMAP 14.2 registers `tests/vectors/geom.toml` from it and from the generator
`tools/vectors_gen/geom_model.py` (modes `geom-bounds`, `geom-conventions`, `geom-dot2`,
`geom-model`, `geom-sources`, `geom-verify`).

Every bound below is a **closed form with no first-order truncation**: it is an upper bound under
the hypotheses of section 1, not an estimate. The generator evaluates each closed form at
256 bits and pins it to its leading term to 10⁻⁶ relative (`first_order_findings`). The leading
terms are the "first order" column of section 6.

## 1. Model and hypotheses

* fl(x ∘ y) = (x ∘ y)(1 + δ), |δ| ≤ ε for ∘ ∈ {+, −, ×} and |δ| ≤ ε_d for ÷ (Higham's standard
  model). Multiplication by 2, ½ and 4 and negation are exact.
* `hypot` has relative error ≤ h, `sqrt` ≤ r, `sin` and `cos` absolute error ≤ s each, `atan2`
  absolute error ≤ a.
* No overflow or underflow in an intermediate (stated hypothesis; 14.2's rows stay inside it, and the
  D3 range rule enforces it for Dot2).
* γₙ = nε/(1 − nε).

Backend constants (`PARAMS`, built from the registered rows, which the tests read from the vector
files):

| | ε | ε_d | h | s | a | r |
|---|---|---|---|---|---|---|
| F64 | u = 2⁻⁵³ (0.5 ulp) | u | 4u (hypot 2 ulp) | 2u (sin, cos 1 ulp, \|y\| ≤ 1) | 8u (atan2 2 ulp, ulp(π) = 4u) | u |
| DD | 5u² (max of add 3, sub 3, mul 5) | 9.8u² | 8u² | 128u² | 128u² | 3.125u² |

u² = 2⁻¹⁰⁶. The F64 values of h, s and a are **libm engineering targets** (ADR-0008), not proved
bounds; every F64 bound that uses them inherits that status. The DD values are the registered
proved rows.

## 2. Lemmas

**Lemma D (inner products).** For a recursive sum s = ((x₁y₁ + x₂y₂) + …) + xₙyₙ,
|fl(s) − s| ≤ γₙ Σ|xᵢyᵢ|. *Proof.* By induction: the term xᵢyᵢ passes through one multiplication
and at most n − 1 additions (the first term n − 1, term i ≥ 2 through n − i + 1), so
fl(s) = Σ xᵢyᵢ(1 + θᵢ) with |θᵢ| ≤ γₙ by Higham's Lemma 3.1 on products of (1 + δ) factors, which
is itself elementary: Π(1 + δⱼ)^{±1} − 1 ≤ γₖ for k factors with kε < 1. ∎ The same argument with
signed terms gives the signed sums of `cross` (n = 2) and the Hamilton product (n = 4).

**Lemma H (hypot tree).** `hypot(hypot(x, y), z)` and `hypot(hypot(q₀, q₁), hypot(q₂, q₃))` have
relative error ≤ ν = (1 + h)² − 1. *Proof.* hypot is homogeneous and ∂ log hypot(t, z)/∂ log t =
t²/(t² + z²) ≤ 1, so a relative error θ in an argument moves the result by at most |θ| relatively;
two levels compose to (1 + h)² − 1. ∎

**Lemma N (normalisation).** Computing xᵢ / n̂ with n̂ = ‖x‖(1 + ν'), |ν'| ≤ ν, gives
x̂ᵢ = (xᵢ/‖x‖)(1 + δᵢ)/(1 + ν'). Per component the relative error is at most
m = (1 + ε_d)/(1 − ν) − 1, so ‖x̂ − x/‖x‖‖ ≤ m and |‖x̂‖ − 1| ≤ m, and ‖x̂‖² − 1 lies in
[((1 − ε_d)/(1 + ν))² − 1, ((1 + ε_d)/(1 − ν))² − 1]. ∎

**Lemma C (direction of a perturbed vector).** If ‖y − x‖ ≤ t‖x‖ with t < 1, the angle between x and
y is at most asin t, so ‖y/‖y‖ − x/‖x‖‖ ≤ chord(t) = √(2 − 2√(1 − t²)) (≈ t). ∎

**Lemma A (atan2 of a perturbed point).** If ‖(ŷ, x̂) − (y, x)‖ ≤ D·ρ with ρ = ‖(y, x)‖ and D < 1,
the segment between the points stays at distance ≥ ρ(1 − D) from the origin, and |∇ atan2| = 1/dist,
so the angle moves by at most D/(1 − D). When y ≥ 0 on the segment (the middle Euler angle β of a
proper sequence, `angle`, `to_axis_angle`) or x > 0 on it (β of a Tait–Bryan sequence) atan2 is
continuous there and the bound is on the angle itself. Otherwise (the outer Euler angles α and γ,
whose point can cross the negative x-axis) the bound holds **modulo 2π**: the error is the
distance on the circle, and α = π − 10⁻¹⁷ may come back as −π + 10⁻¹⁷. ∎

**Lemma Q (quaternion distance).** For unit p and any a, b, d(a ⊗ p, b ⊗ p) = d(a, b) (‖p‖ = 1 makes
right multiplication an isometry), so errors of a composition chain add (triangle inequality).
‖a ⊗ b‖ = ‖a‖‖b‖ for all quaternions. ∎

## 3. The bounds

Quaternion errors are d(q̂, q) = min(‖q̂ − q‖, ‖q̂ + q‖) between the stored quaternion and the exact
unit quaternion of the reference rotation (ADR-0020). δ = ‖q‖² − 1 of a stored quaternion,
|δ| ≤ δ_max (section 4).

1. **dot**: Lemma D with n = 3: γ₃ Σ|aᵢbᵢ|.
2. **cross**: per component γ₂(|aⱼbₖ| + |aₖbⱼ|) (Lemma D, n = 2); in norm,
   Σᵢ(|aⱼbₖ| + |aₖbⱼ|)² ≤ 2 Σ_{j≠k} aⱼ²bₖ² ≤ 2‖a‖²‖b‖², so ‖e‖ ≤ √2·γ₂‖a‖‖b‖. Relative to
   ‖a × b‖ = ‖a‖‖b‖ sin θ the error grows as 1/sin θ.
3. **norm_sq**: γ₃ relative (non-negative terms). **norm**: ν (Lemma H).
   **normalize**: m per component (Lemma N).
4. **angle** = atan2(‖a × b‖, a·b): with r = ‖a‖‖b‖, |ΔS| ≤ √2γ₂r + ν(r + √2γ₂r) (cross, then
   its norm) and |ΔC| ≤ γ₃r; D = √((√2γ₂ + ν(1 + √2γ₂))² + γ₃²); bound D/(1 − D) + a (Lemma A),
   uniform in θ ∈ [0, π].
5. **then** (renormalise(q_b ⊗ q_a)): the product's rounding is ≤ γ₄ times a four-term sum per
   component, and by Cauchy–Schwarz over the four components ‖e‖ ≤ 2γ₄‖q_a‖‖q_b‖ = 2γ₄‖q_b ⊗ q_a‖
   (Lemma Q). Lemma C turns that into chord(2γ₄) on the direction; Lemma N adds m.
   **d ≤ chord(2γ₄) + m.** It holds whatever the inputs' norms, because the direction of q_b ⊗ q_a
   is n(q_b) ⊗ n(q_a). A chain of n compositions: d ≤ n(chord(2γ₄) + m) (Lemma Q).
6. **to_matrix**: Mᵢᵢ = 1 − 2(qⱼ² + qₖ²): with t = qⱼ² + qₖ² ≤ 1 + δ_max, the rounding is
   ρ_d = 2γ₂(1 + δ_max) + ε(1 + 2δ_max + 2γ₂(1 + δ_max)). Mᵢⱼ = 2(qᵢqⱼ ∓ q₀qₖ): with
   2(|qᵢqⱼ| + |q₀qₖ|) ≤ ‖q‖², ρ_o = γ₂(1 + δ_max). (ρ_d, ρ_o name the rounding of `to_matrix`; c_d
   is ADR-0020's name for the excess of `between`'s branch test, item 14.) The formula on a stored q = σu (σ² = 1 + δ,
   u unit) is **exactly M = R + δ(R − I)** (R the rotation of u), so against R the diagonal moves
   by ≤ 2|δ| and the off-diagonal by ≤ |δ| (the ADR's "3|δ_q|" is replaced by these).
7. **apply**: per component, Lemma D gives γ₃‖M̂ᵢ‖‖v‖, plus the row's rounding
   DM = √(ρ_d² + 2ρ_o²), and ‖Mᵢ‖ ≤ 1 + 2δ_max; the δ part is δ(R − I)v with ‖R − I‖₂ ≤ 2.
   **‖fl − Rv‖ ≤ (√3(γ₃(1 + 2δ_max + DM) + DM) + 2δ_max)‖v‖**, so c_q = 2 exactly (the ADR's
   first-order estimate was 3).
8. **Shepperd kernel (Lemma S)**, for M = R + E with max|Eᵢⱼ| ≤ η. The candidates are
   t₀ = 1 + tr M and tₖ = 1 + 2Mₖₖ − tr M, with exact values 4qₖ² of R plus at most 3η (t₀) or 5η
   (tₖ). Their rounding: tr̂ is within 3γ₂(1 + η); t₀ then within e₀ = 3γ₂(1 + η) + ε(4 + 3η + tr̂ err);
   tₖ = (1 + 2Mₖₖ) − tr̂ within e₁ = a_k + T + ε(4 + 5η + a_k + T), where a_k = ε(3 + 2η) bounds
   the rounding of 1 + 2Mₖₖ and T = 3γ₂(1 + η) that of tr̂ (the third term is the subtraction's
   rounding of a result of magnitude ≤ 4 + 5η plus the two operand errors); likewise
   e₀ = T + ε(4 + 3η + T). Δt = max(e₀, e₁) + 5η.
   The four exact candidates sum to 4, so the largest is ≥ 1; the chosen one's exact value is
   ≥ 1 − 2Δt. q̂ₖ = ½√t̂ₖ has relative error κ = max(√(1 + Δt/t_min)(1 + r) − 1,
   1 − √(1 − Δt/t_min)(1 − r)). The other three are (Mₐ_b ± M_bₐ)/(4q̂ₖ), whose exact numerators
   are 4qₖq_l (checked exactly at every pivot), |4qₖq_l| ≤ 2: absolute part
   A = (2η + ε(2 + 2η))(1 + ε_d)/(2√t_min(1 − κ)), relative part B = (1 + ε_d)/(1 − κ) − 1.
   E_q = max(κ, B) + √3A; **d ≤ chord(E_q) + m** (Lemmas C, N).
9. **from_matrix** = E1 check + Lemma S at η, for every rotation R with max|M − R| ≤ η. An input that
   passes E1 is within η ≤ 3(τ_O + 4γ₃ + 2ε) of a rotation: with M = UH the polar decomposition
   (Higham 1986), ‖M − U‖₂ = maxᵢ|σᵢ − 1| = maxᵢ|σᵢ² − 1|/(σᵢ + 1) ≤ ‖MᵀM − I‖₂ ≤ 3 max|MᵀM − I|,
   and the check's own rounding adds 4γ₃ + 2ε per entry (rows of norm ≤ 2). E1 also checks
   |det M − 1| ≤ τ_O: a reflection has MᵀM = I and det M = −1 and returns `Improper`.
10. **from_axis_angle**: n̂ by Lemma N; (ŝ, ĉ) within s of (sin θ/2, cos θ/2) (θ/2 exact); the
    vector part ŝn̂ᵢ(1 + δ) is within s(1 + m)(1 + ε) + m(1 + ε) + ε. With
    E = √(s² + (s(1 + m)(1 + ε) + m(1 + ε) + ε)²): **d ≤ chord(E) + m.** The ADR's first-order
    statement √2s + 2(2h + ε) left out the ε of the products ŝn̂ᵢ; the leading term is
    √(s² + (s + m + ε)²) + m.
11. **to_axis_angle, angle**: θ = 2 atan2(‖v‖, q₀) with ‖v‖ from Lemma H: the point (‖v‖, q₀) moves
    by ≤ ν‖q‖, so **|Δθ| ≤ 2(ν/(1 − ν) + a)** (Lemma A). atan2 is scale-invariant, so δ does not
    enter.
12. **from_euler**: three axis quaternions (ĉ, ŝeᵢ), each within √2s of a unit quaternion
    (direction error chord(√2s), Lemma C), and two `then`s. **d ≤ 3 chord(√2s) + 2(chord(2γ₄) + m)**
    (Lemma Q).
13. **to_euler**: from `to_matrix`, the entries are within e_d = ρ_d + 2δ_max (diagonal) and
    e_o = ρ_o + δ_max (off-diagonal) of R. Tait–Bryan: β = atan2(pM_{ik}, hypot(M_{ii}, M_{ij}))
    with (y, x) = (sin β, cos β) on the unit circle: Δy ≤ e_o,
    Δx ≤ √(e_d² + e_o²) + h(1 + √(e_d² + e_o²)); proper Euler: β = atan2(hypot(M_{ij}, M_{im}),
    M_{ii}) with Δy ≤ √2e_o + h(1 + √2e_o), Δx ≤ e_d. **β: D_β/(1 − D_β) + a**, uniform in β. The
    outer angles are atan2 of two entries of a vector of length |cos β| (Tait–Bryan: one diagonal and
    one off-diagonal, D = √(e_d² + e_o²)) or |sin β| (proper: two off-diagonals, D = √2e_o):
    **α, γ: D/(ρ − D) + a modulo 2π, ρ = |cos β| or |sin β|** (Lemma A: the rows of 14.2 compare
    α and γ on the circle). Below τ_E the gimbal-lock rule applies; the
    composite-angle identity of ADR-0020 is checked exactly for all twelve sequences at both
    singular values. The degenerate round trip, O(τ_E) + O(ε), is not a proved bound in this scope
    (section 7).
14. **between** (main branch): û, v̂ by Lemma N; |fl(û·v̂) − u·v| ≤ 2m + m² + γ₃(1 + m)²;
    e_c = that + ε(2 + that) for ĉ = 1 + fl(û·v̂); e_w = 2m + m² + √2γ₂(1 + m)² for ŵ = û × v̂.
    The exact raw vector (1 + cos φ, sin φ n) has length 2cos(φ/2). **d ≤ chord(√(e_c² + e_w²) /
    (2 cos(φ/2))) + m.** The branch test uses ĉ, so the true 1 + u·v can exceed τ_B by
    **c_d = e_c** (ADR-0020's c_d; not the `to_matrix` rounding ρ_d of item 6).
15. **between** (antiparallel branch, ĉ < τ_B, so 1 + u·v < τ_B + c_d): `orthogonal` normalises
    û again, so ũ is within e_u = m + chord(m) of u, and forms x̂ = ũ × e_k. In IEEE arithmetic
    that product is exact (each component is ±ũⱼ or 0); under the model of section 1 each
    component carries a relative error ≤ γ₂, so x̂·ũ = Σxᵢθᵢũᵢ with x·ũ = 0 gives
    |n(x̂)·ũ| ≤ γ₂‖ũ‖/(1 − γ₂). The two normalisations of the axis (in `orthogonal`, then C1 on
    (0, a)) divide every component by a common computed norm, which does not move the direction,
    and multiply each by its own (1 + δᵢ), |δᵢ| ≤ ε_d, which moves it by at most chord(ε_d) each.
    So the stored axis a' satisfies |a'·u| ≤ (γ₂/(1 − γ₂) + 2 chord(ε_d))(1 + m) + e_u. The
    rotation by π about a unit a' maps u to 2(a'·u)a' − u, and ‖−u − v‖ = 2cos(φ/2) ≤
    √(2(τ_B + c_d)). With the rounding of `apply` itself (item 7, the #111 review's omitted term):
    **‖fl(apply(q, u)) − v‖ ≤ √(2(τ_B + c_d)) + 2|a'·u| + B_apply**, which is O(√ε). In this
    branch the result is not close to the minimal rotation; only the image of u is bounded. The
    bound needs c_d = e_c: with ρ_d in its place, measured errors near the threshold exceed it
    for f64 (ratio 1.04, family `between_threshold`; the test `test_antiparallel_bound_needs_c_d`);
    for double-double the substitution stays below the bound (0.976 and 0.983).
16. **TRIAD (Lemma T)**: t̂₁ within m; x̂ = t̂₁ × n(û₂) within E_x = m(1 + m) + m + √2γ₂(1 + m)² of
    u₁ × u₂ (length sin φ₁); t̂₂ within E₂ = chord(E_x / sin φ₁) + m; t̂₃ = t̂₁ × t̂₂ within
    E₃ = m(1 + E₂) + E₂ + √2γ₂(1 + m)(1 + E₂). Each frame is within E = √(m² + E₂² + E₃²)
    (Frobenius); R̂ = T̂_v T̂_uᵀ is within η = E_v + E_u + E_vE_u + γ₃(√3 + E_v)(√3 + E_u) of R
    (T orthogonal; the nine three-term sums by Lemma D). **d ≤ Lemma S at η.** The pairs are refused
    as `Parallel` when the computed ‖x̂‖ < τ_T.
17. **quaternion_rate** = ½ q ⊗ (0, ω): ‖e‖ ≤ ½·2γ₄‖q‖‖ω‖ = **γ₄‖q‖‖ω‖** (the ADR's 2γ₄ was loose
    by 2; with IEEE arithmetic the zero term makes it γ₃, but the bound keeps γ₄ so that it holds in
    the perturbed model, which perturbs an exact addition of zero).
18. **angular_velocity** = 2 vec(q* ⊗ q̇): three components of a Hamilton product, ‖e‖ ≤
    2·√3γ₄‖q‖‖q̇‖. For a raw q the true angular velocity of n(q) is 2 vec(q* ⊗ q̇)/‖q‖², so the
    formula itself deviates by 2|δ|/(1 + δ)·‖q‖‖q̇‖. **Bound (2√3γ₄ + 2|δ|/(1 − |δ|))‖q‖‖q̇‖.**
19. **dot_accurate, cross_accurate** (f64, D3): Ogita, Rump and Oishi 2005, Prop. 5.5 with (5.6):
    |res − s| ≤ u|s| + γₙ²Σ|aᵢbᵢ| + 5nη (n = 3, and n = 2 per cross component), η = 2⁻¹⁰⁷⁴. Range
    rule, checked before any arithmetic: every operand finite with |x| ≤ 2⁹⁹⁶ (the split computes
    (2²⁷ + 1)x, finite for |x| ≤ 2⁹⁹⁶), and fl(max|a|·max|b|) ≤ 2⁹⁹⁶; otherwise `OutOfRange`.
    a = b = (2⁶⁰⁰, 0, 0) is refused; (2⁴⁹⁸, 0, 0)·(2⁴⁹⁸, 0, 0) = 2⁹⁹⁶ is accepted and finite.

## 4. Thresholds

| | F64 | DD | rule |
|---|---|---|---|
| δ_max (\|‖q‖² − 1\| of every stored quaternion) | ((1 + u)/(1 − ν))² − 1 ≈ 18u | ≈ 10.32 ε_DD | Lemma N, exact |
| τ_O (E1: max\|MᵀM − I\| and \|det M − 1\|) | 1024ε = 2⁻⁴³ | 1024ε | > 4·(to_matrix diagonal bound), so every stored rotation's matrix passes (checked in the model) |
| τ_B (between, antiparallel) | 64ε | 64ε | > e_c (23ε F64, 15.3ε DD), so the main branch has cos(φ/2) ≥ √((τ_B − e_c)/2) > 0 |
| τ_E (to_euler gimbal lock) | 2⁻²⁶ | 2⁻⁵² | a power of two within a factor 2 of √ε: outer-angle error and degenerate error both O(√ε) |
| τ_T (TRIAD parallel pair) | 2⁻²⁶ | 2⁻⁵² | as τ_E |

## 5. Evidence (generator, before any Rust)

* `geom-conventions`: exact checks at 256 bits: M v = q v q*; `a.then(b)` applies a first; Shepperd
  recovers q at every pivot; `inverse`; all twelve sequences give Rᵢ(α)Rⱼ(β)Rₖ(γ) and round-trip;
  the gimbal-lock composite angle α + σγ for all twelve at both singular values; TRIAD maps u₁ to
  v₁ and reproduces the rotation; the kinematics by exact differentiation; the canonical sign
  (+0 zeros, q₀ = 0 flip); a reflection refused as `Improper`.
* `geom-conventions` also checks the behaviour per backend: NotOrthonormal for a matrix outside
  E1, ZeroVector and NonFinite, `between(eᵢ, −eᵢ)` through the antiparallel branch, TRIAD's
  `Parallel` below τ_T and acceptance above it, and Shepperd's tie rule (the first largest
  candidate).
* `geom-model`: every bound against two models on registered input families (`FAMILY_SIZES`:
  near-parallel and near-antiparallel pairs, 1 + u·v within c_d of τ_B (both branches), small and
  near-π angles, each Shepperd pivot, matrices inside the E1 region checked against their polar
  factor, every Euler sequence near gimbal lock, near-parallel TRIAD pairs, raw quaternions off the
  unit sphere). The tests assert how many measurements each operation and each Shepperd pivot
  received, not only the family sizes:
  binary64 (Python floats, no FMA, correctly rounded functions) and the perturbed model (every
  operation at its full registered bound, five sign patterns). Largest measured error / bound
  (full run):

| operation | F64 | DD | | operation | F64 | DD |
|---|---|---|---|---|---|---|
| dot | 0.9999 | 0.9998 | | to_matrix | 0.9494 | 0.8031 |
| cross (component) | 1.0000 | 1.0000 | | apply | 0.6966 | 0.6124 |
| cross (norm) | 0.7071 | 0.7055 | | from_matrix | 0.4414 | 0.3341 |
| norm_sq | 0.9999 | 1.0000 | | from_axis_angle | 0.4386 | 0.8321 |
| norm | 0.9999 | 1.0000 | | to_axis_angle | 0.7304 | 0.9348 |
| normalize | 0.9999 | 1.0000 | | from_euler | 0.2783 | 0.6098 |
| angle | 0.6134 | 0.8758 | | to_euler β | 0.4314 | 0.6315 |
| then | 0.5448 | 0.4311 | | to_euler α, γ | 0.4512 | 0.6284 |
| then, 8-chain | 0.0834 | 0.1328 | | between | 0.5659 | 0.4972 |
| δ_max | 1.0000 | 1.0000 | | between, antiparallel | 0.9245 | 0.9168 |
| η of an E1-region input / η(τ_O) | 0.1238 | 0.1416 | | from_matrix, E1 region | 0.0143 | 0.0182 |
| quaternion_rate | 0.4983 | 0.4992 | | TRIAD | 0.0189 | 0.0203 |
| angular_velocity | 0.9998 | 1.0000 | | Dot2 (f64) | 0.9835 | — |

  The bounds the adversary attains (ratio ≈ 1) have no slack in their proofs; the antiparallel
  bound is attained to 0.92 near its threshold. The TRIAD bound is loose (a worst-case
  composition), which is safe. These are the five registered sign patterns; the refuting check's
  extra random patterns reached up to 0.99 (DD `to_matrix`) and never exceeded a bound.
* Planted errors are caught: `tools/geom_mutants.py` (committed; bytecode off, the model restored
  in a `finally` block) runs 41 mutants of the model (bound constants, operation order, signs,
  branch rules, refusals and the NonFinite guard, every threshold multiplied and divided by 2, the
  tie rule, the higher-order terms of the closed forms, Dot2), and every one fails a test. The
  thresholds are probed at half and twice their value (`geom-conventions`).

## 6. Leading terms (in units of each backend's ε)

| bound | F64 | DD |
|---|---|---|
| dot (× Σ\|aᵢbᵢ\|) | 3 | 3 |
| cross (× ‖a‖‖b‖) | 2√2 = 2.83 | 2.83 |
| norm | 8 | 3.2 |
| normalize | 9 | 5.16 |
| angle | 19.24 | 32.33 |
| then (d) | 17 | 13.16 |
| to_matrix diagonal / off-diagonal | 41 / 20 | 25.64 / 12.32 |
| apply (× ‖v‖) | 51.15 | 35.79 |
| from_matrix at η = 0 (d) | 19.23 | 15.98 |
| from_axis_angle (d) | 21.17 | 45.95 |
| to_axis_angle | 32 | 57.6 |
| from_euler (d) | 42.49 | 134.93 |
| to_euler β, Tait–Bryan / proper | 61.50 / 60.19 | 58.07 / 57.53 |
| to_euler outer numerator D, Tait–Bryan / proper | 45.62 / 28.28 | 28.45 / 17.42 |
| between branch-test excess c_d (= e_c) | 23 | 15.32 |
| quaternion_rate (× ‖q‖‖ω‖) | 4 | 4 |
| angular_velocity at δ = 0 (× ‖q‖‖q̇‖) | 13.86 | 13.86 |
| δ_max | 18 | 10.32 |

`geom-bounds` prints the closed forms at 256 bits.

## 7. Open points

* The degenerate `to_euler` round trip is O(τ_E) + O(ε) and is checked, not proved; 14.2 registers
  it as an engineering row.
* The TRIAD bound is a worst-case composition and measured ≤ 2 % of it; it is safe, not tight.
* The from_matrix bound at η(τ_O) is measured at ≤ 2 % on the E1-region family: the η(τ_O) of
  item 9 is a worst case over all directions of E, and the polar factor absorbs most of E.
* `Dual` derivative parts keep engineering tolerances (ADR-0020); 14.2 registers them.
* f128 has no stated bound in this scope.

## 8. Source entry checks (ADR-0020, Source checks)

| source | status | outcome |
|---|---|---|
| Ogita, Rump and Oishi 2005 | verified against the published text (2026-12-24) | Prop. 5.5 and (5.6) as used; checked by exact simulation (`geom-dot2`, worst ratio 0.98) |
| Dekker 1971 | verified through ORO 2005 (Split, TwoProduct) | the split's overflow limit: \|x\| ≤ 2⁹⁹⁶; the range rule adds the product condition |
| Higham 2002 | book not accessible here; equation number not confirmed | Lemma D is proved above; no row rests on the book's numbering; the citation stays as attribution |
| Higham 1986 | not read | the polar-factor inequality used for η(τ_O) is proved in item 9 |
| Shepperd 1978 | attribution only | the candidate and numerator identities are proved in item 8 and checked exactly at every pivot |
| Shuster 1993 | the scan could not be read as text | the convention is ADR-0020's own; M v = q v q* and the composition order checked exactly |
| Shoemake 1994 | not accessible here | the axis-and-parity scheme defined in ADR-0020, checked exactly for all twelve sequences and both singular values |
| Black 1964; Shuster and Oh 1981 | not read | the TRIAD construction checked exactly (u₁ ↦ v₁, the rotation reproduced) |
| Markley and Crassidis 2014 | not read | the kinematics checked by exact differentiation |

References (AGENTS.md rule 7): the papers above as cited in ADR-0020, and the IEEE 754-2019 model.
No implementation was read: no Orekit, Hipparchus or GPL code.

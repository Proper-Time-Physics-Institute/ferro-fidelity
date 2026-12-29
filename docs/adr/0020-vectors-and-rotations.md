---
status: proposed
date: 2026-12-24
decision-makers: PTPI founder (3D vectors and rotations in ferro-fidelity, "Both, interpolation first", 2026-12-23; design in parallel and the answers to G1–G5, 2026-12-24); ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# 3D vectors and rotations

Related: [ADR-0001](0001-charter-scope-and-layering.md) (layers), [ADR-0002](0002-real-scalar-and-precision-modes.md) (reproducibility), [ADR-0003](0003-test-vector-provenance-format.md) (vectors), [ADR-0004](0004-clean-room-and-consumer-contributions.md) (clean room), [ADR-0008](0008-elementary-and-special-functions.md) (the bounds of `sqrt`, `hypot`, `sin_cos` and `atan2` this ADR builds on), [ADR-0013](0013-dual-number-real-backend.md) (`Dual`), ADR-0019 (interpolation, drafted in parallel; it is the first of the two requests). FerroAstro [ADR-0021](https://github.com/Proper-Time-Physics-Institute/FerroAstro/blob/main/docs/adr/0021-orekit-port.md) D-10 and its OREKIT-PORT-PLAN.md phase O1 are the request.

## Context and Problem Statement
FerroAstro's Orekit port lane (FerroAstro ADR-0021) ports Orekit on top of ferro-fidelity's clean-room numerics. Its decision D-10 asks for generic 3D vectors and rotations (quaternions) in ferro-fidelity, generic over `Real` so that double-double and dual numbers work, written from papers. The port plan counts the use: 387 imports of the Java 3D vector class and 276 of its field form, and 144 of the rotation class and its field form. Every port phase from O3 on (frames, attitudes, orbits, forces) needs them. On 2026-12-23 the founder chose "Both, interpolation first": interpolation (ADR-0019) comes first, and this ADR is drafted in parallel on 2026-12-24, as a design only.

ferro-fidelity has no geometry type today. FerroAstro's ladder crates hold private 3-vectors and rotation matrices in f64, written for their own needs.

The clean-room rule (ADR-0004) applies in full. This design uses published papers and textbooks only: Higham 2002 for the error analysis; Ogita, Rump and Oishi 2005 and Dekker 1971 for compensated products; Shepperd 1978 for the quaternion from a rotation matrix; Shuster 1993 for the representations and conventions; Black 1964 and Shuster and Oh 1981 for TRIAD; Markley and Crassidis 2014 for quaternion kinematics. No Orekit or Hipparchus source was read; Hipparchus is never an ff reference.

## Decision Drivers
* NUM-006: bit-identical results on every supported target for the same inputs and pinned commit; a fixed operation order; no FMA in this crate's source.
* A stated error bound for every operation, in the units of the backend (u for f64, the registered double-double bounds for DD), derived before any measurement, as ADR-0008 and ADR-0016 do.
* Generic over `Real`, so that `f64`, the double-double backend and `Dual<R, N>` all work through one implementation, and the Orekit field classes collapse into one generic type (OREKIT-PORT-PLAN.md, "Java-to-Rust hazards").
* L2 rules: `no_std` without `alloc`, wasm32 in both feature sets, no `unsafe`, no panics, `Copy` values.
* The operations that lose accuracy by cancellation (cross product of nearly parallel vectors, small rotation angles, the quaternion from a matrix, Euler angles near gimbal lock) are named, and their bounds say how accuracy degrades, not just "≤ c u".
* Minimal first scope; growth on filed requirements (ADR-0001).

## Considered Options

### A. Scope
* A1: vectors (`Vec3`), unit-quaternion rotations (`Rotation`), a small 3×3 matrix (`Mat3`), the representations (axis–angle, matrix, the twelve Euler/Cardan sequences), rotations from vector pairs (TRIAD, minimal rotation), and quaternion kinematics (rate from angular velocity, angular velocity from rate) (proposed).
* A2: A1 without the kinematics.
* A3: A1 plus spherical interpolation of rotations (slerp); overlaps ADR-0019.

### B. Rotation convention
* B1: active rotations, v' = R v = q v q*, composition by name (`a.then(b)` applies `a` first), documented in one place; FerroAstro's port maps Orekit's convention in its own port crate (proposed).
* B2: adopt the convention of the Java library the port follows, in ferro-fidelity.

### C. Normalisation
* C1: every `Rotation` value holds a unit quaternion within a registered tolerance: normalised on construction from raw components and after every composition, and canonical in sign (q₀ ≥ 0) (proposed).
* C2: normalised on construction only; composition does not renormalise, so the norm drifts by up to 2γ₄ per composition.
* C3: never normalised; the caller is responsible.

### D. Accuracy of products for f64
* D1: plain products and sums in a fixed order, with absolute bounds; accuracy-critical callers use the double-double backend.
* D2: compensated dot and cross products for f64 (the Dot2 algorithm of Ogita, Rump and Oishi 2005, with Dekker's FMA-free TwoProduct).
* D3: D1 as the default, and D2 as separate `dot_accurate` and `cross_accurate` functions for f64 (proposed).

### E. Non-orthonormal matrix input
* E1: `Rotation::from_matrix` checks orthonormality against a registered tolerance and returns an error beyond it; the caller orthonormalises (proposed).
* E2: E1, plus a separate nearest-rotation projection (the polar factor by Newton iteration, Higham 1986).

## Decision Outcome
Chosen: A1, B1, C1, D3 and E1 (founder decisions 2026-12-24; see the Decision section below).

### Scope
* `Vec3<R>`: `x`, `y`, `z`; addition, subtraction, negation, scaling, `dot`, `cross`, `norm_sq`, `norm`, `normalize` (an error for a zero or non-finite vector), `angle` (between two vectors), `orthogonal` (a unit vector orthogonal to the input, by a fixed rule: for û = normalize(a), take the axis e_k of the component of smallest magnitude, the first in the order x, y, z on a tie, and return normalize(û × e_k); since |ûₖ| ≤ 1/√3, ‖û × e_k‖ ≥ √(2/3), so the result is well conditioned).
* `Mat3<R>`: rows, product with a vector and a matrix, transpose; used for rotation matrices and their inputs, not a general linear-algebra type (that is `ferro-fidelity-lsq`).
* `Rotation<R>`: a unit quaternion (q₀, q₁, q₂, q₃) with private fields. Constructors: `from_quaternion` (normalises; an error for zero or non-finite components), `from_axis_angle`, `from_matrix` (Shepperd 1978, after the orthonormality and determinant checks, E1), `from_euler(seq, α, β, γ)` for the twelve sequences, `between(u, v)` (the minimal rotation taking û to v̂), `from_vector_pairs(u₁, u₂, v₁, v₂)` (TRIAD). Operations: `apply`, `apply_inverse`, `then`, `inverse`, `to_matrix`, `to_axis_angle`, `angle`, `to_euler(seq)`.
* Kinematics: `quaternion_rate(q, ω)` = ½ q ⊗ (0, ω) for an angular velocity ω in the body frame, its inertial-frame twin, and `angular_velocity(q, q̇)` = 2 vec(q* ⊗ q̇). These act on raw quaternion 4-tuples (`[R; 4]`), never normalised or canonicalised, so an ODE state that integrates q does not jump from q to −q; `Rotation::quaternion()` and `Rotation::from_quaternion` convert at the boundary.
* Not in scope: slerp and rotation interpolation (A3 or ADR-0019), general matrices, higher-order rotation derivatives (they come from `Dual` and its planned extension, FerroAstro ADR-0021 D-11), the frame and attitude classes themselves (they are Orekit's and are ported in FerroAstro).

### Conventions
* Active rotation (B1): `r.apply(v)` returns q v q*, the vector v rotated in a fixed frame; `r.to_matrix()` is the matrix M with M v = `r.apply(v)`. `a.then(b)` is the rotation that applies `a` and then `b`, so `a.then(b).apply(v)` = `b.apply(a.apply(v))`, and its quaternion is q_b ⊗ q_a (Hamilton product, Shuster 1993 §5 for the two product conventions).
* Canonical sign (C1): q and −q are the same rotation; every `Rotation` is stored with q₀ > 0, or, when q₀ = 0, with its first non-zero vector component positive, and every stored zero component is +0.0 (a −0.0 is replaced by +0.0), so equality and digests are bit-stable. Every operation that can change the sign re-canonicalises, including `inverse` when q₀ = 0 (the conjugate then has a negative first non-zero component). Equality and `angle` are then defined on the stored quaternion. The rule is discontinuous at q₀ = 0 (rotations by π): two nearly equal rotations near π can be stored with opposite signs, so every quaternion error in this ADR is measured modulo sign (below). The flip is decided on the value part (`Dual` compares by value), so a `Dual` derivative can change sign at a flip; the API documentation says so.
* Euler and Cardan sequences: the twelve axis sequences (i, j, k) with j ≠ i and k ≠ j: six Tait–Bryan sequences with three distinct axes (XYZ, XZY, YXZ, YZX, ZXY, ZYX) and six proper Euler sequences with k = i (XYX, XZX, YXY, YZY, ZXZ, ZYZ). `from_euler((i, j, k), α, β, γ)` is the rotation with matrix Rᵢ(α) Rⱼ(β) Rₖ(γ), the product of elementary active rotations (intrinsic rotations about the body axes in the order written); in `then` notation it is rotₖ(γ).then(rotⱼ(β)).then(rotᵢ(α)). The extrinsic form is the reversed sequence and is not a separate API. For a sequence, p = +1 when (i, j, m) is a cyclic permutation of (x, y, z), with m the axis other than i and j, and p = −1 otherwise.
* Gimbal lock, one rule for all twelve sequences. A Tait–Bryan sequence is singular at cos β = 0, a proper Euler sequence at sin β = 0. `to_euler` computes β by `atan2` from the matrix (never snapped to the singular value) and computes the sine or cosine that vanishes as a `hypot` of two matrix entries; when that value is below the registered threshold τ_E (one threshold for all twelve sequences, fixed in 14.1), it returns γ = 0, α = `atan2`(p·M_{mj}, M_{jj}) (M_{rc}: row r, column c of `to_matrix`, the column of axis j, which Rⱼ(β) leaves fixed), and the `Degenerate` flag. Derivation: Rⱼ(β) e_j = e_j, so M e_j = Rᵢ(α + σγ) e_j = cos(α + σγ) e_j + p sin(α + σγ) e_m, where the composite angle about axis i is α + σγ with σ = p·sign(sin β) for Tait–Bryan sequences (Rⱼ(±π/2) carries e_k to ±p e_i) and σ = sign(cos β) for proper Euler sequences (β = 0 gives Rᵢ(α + γ), β = π gives Rᵢ(α − γ) Rⱼ(π)). So the returned α is the composite angle α + σγ of the input. The round trip `from_euler(to_euler(M))` differs from M by O(τ_E) + O(ε) in the degenerate branch.

### Error bounds
Notation (Higham 2002, §3.1): ε is the backend's bound on the relative error of one addition, subtraction or multiplication (u = 2⁻⁵³ for f64; for double-double the largest of the registered DD addition and multiplication bounds); γₙ = nε/(1 − nε). The elementary functions enter through their registered rows: h for `hypot` (relative), s for `sin_cos` (absolute, per component), a for `atan2` (absolute), r for `sqrt`. For double-double these are proved bounds (REAL-DD-HYPOT-REL-ERR, REAL-DD-SIN-ABS-ERR, REAL-DD-COS-ABS-ERR, REAL-DD-ATAN2-ABS-ERR, REAL-DD-SQRT-REL-ERR). For f64 they are the libm **engineering targets** in ulp of ADR-0008 (REAL-F64-HYPOT-ULP, REAL-F64-SIN-ULP, REAL-F64-ATAN2-ULP, REAL-F64-SQRT-ULP), checked against astro-float, not proved; every f64 bound below that uses h, s or a inherits that status. Conversion: k ulp of a result y is at most k·2u·|y|, so a 2 ulp `hypot` gives h ≤ 4u; |`atan2`| ≤ π and ulp(π) = 2⁻⁵¹ = 4u, so a 2 ulp `atan2` gives a ≤ 8u; a sine or cosine in [−1, 1] has ulp ≤ 2u, so a k ulp `sin_cos` gives s ≤ 2k·u. The bounds below are the first-order statements this design commits to. ROADMAP 14.1 writes each one with its full proof and the exact constant, in the error-model note, before 14.2 registers the rows, as ADR-0016 did at 9.1. Every bound assumes no overflow or underflow in an intermediate (a stated hypothesis; the rows check it). **Quaternion errors are measured modulo sign**: d(q̂, q) = min(‖q̂ − q‖, ‖q̂ + q‖), because of the canonical-sign discontinuity at q₀ = 0; a quaternion bound below is a bound on d. For small errors, d is half the angle of the rotation q̂ q* to first order, so a bound on d is equivalently a bound on the rotation-angle error.

| Operation | Bound | Notes |
|---|---|---|
| `dot(a, b)` | \|fl − a·b\| ≤ γ₃ Σ\|aᵢbᵢ\| ≤ γ₃‖a‖‖b‖ | recursive sum in the order x, y, z (Higham 2002, eq. 3.5) |
| `cross(a, b)` | per component \|eᵢ\| ≤ γ₂(\|aⱼbₖ\| + \|aₖbⱼ\|); ‖e‖ ≤ √2·γ₂‖a‖‖b‖ | **absolute**: relative to ‖a × b‖ the error grows as 1/sin θ for the angle θ between a and b, so a nearly parallel pair loses accuracy |
| `cross_accurate`, `dot_accurate` (f64, D3) | \|fl − s\| ≤ u\|s\| + γ₂²(\|aⱼbₖ\| + \|aₖbⱼ\|) + 10η per component; dot: u\|s\| + γ₃²Σ\|aᵢbᵢ\| + 15η, with η = 2⁻¹⁰⁷⁴ | Dot2 (Ogita, Rump and Oishi 2005, Prop. 5.5 and (5.6), the 5nη term covering underflow: TwoProduct is inexact once a product falls below about 2⁻⁹⁶⁹) with Dekker's TwoProduct by splitting (Dekker 1971): no FMA. Return types `Result<f64, GeomError>` and `Result<Vec3<f64>, GeomError>`. **Range rule, checked before any arithmetic:** every operand is finite with \|x\| ≤ 2⁹⁹⁶ (Dekker's split computes (2²⁷ + 1)·x), and fl(maxᵢ\|aᵢ\| · maxⱼ\|bⱼ\|) ≤ 2⁹⁹⁶; otherwise `OutOfRange`. Under the rule every product is at most 2⁹⁹⁶(1 + u), every partial sum of at most three products and their error terms stays below 2⁹⁹⁸, and every intermediate is finite; without the second condition, operands in range such as a = b = (2⁶⁰⁰, 0, 0) would overflow a product and return NaN. The cross product applies the rule to the operand maxima over all components (conservative) |
| `norm_sq(a)` | relative ≤ γ₃ | non-negative terms |
| `norm(a)` | relative ≤ 2h + h² | `hypot(hypot(x, y), z)`: no spurious overflow or underflow; the relative condition number of `hypot` in each argument is at most 1, so the inner error passes through undamped and no more |
| `normalize(a)` | per component relative ≤ 2h + ε + O(ε²); \|‖â‖ − 1\| ≤ 2h + 2ε + O(ε²) | an error for a zero, subnormal-norm or non-finite vector |
| `angle(a, b)` | absolute ≤ √2·γ₂ + γ₃ + 2h + a + O(ε²), uniform in θ ∈ [0, π] | `atan2(‖a × b‖, a·b)`: with r = ‖a‖‖b‖, dθ = (c·ds − s·dc)/r², so the absolute error is bounded for every θ, unlike `acos` of the normalised dot product, which loses half the digits near 0 and π |
| `then` (Hamilton product) | per component ≤ γ₄‖q‖‖p‖; ‖e‖ ≤ 2γ₄, then the C1 renormalisation adds 2h + ε (relative, per component); in d | each component is a signed four-term dot product (Cauchy–Schwarz). A chain of n compositions accumulates: d ≤ n(2γ₄ + 2h + ε) + O(ε²); C1 bounds the norm, not this growth |
| `to_matrix` | \|ΔMᵢᵢ\| ≤ 2γ₂ + u, \|ΔMᵢⱼ\| ≤ γ₂ (i ≠ j), plus 2\|δ_q\| on the diagonal and \|δ_q\| off it (14.1: M = R + δ_q(R − I)) | Mᵢᵢ = 1 − 2(q_j² + q_k²), Mᵢⱼ = 2(qᵢqⱼ ∓ q₀q_k), using 2(\|qᵢqⱼ\| + \|q₀q_k\|) ≤ ‖q‖² = 1; δ_q = ‖q‖² − 1 of the stored quaternion (C1 bounds it) |
| `apply(v)`, `apply_inverse(v)` | ‖fl − Rv‖ ≤ (√3(3 + √33)·ε + c_q\|δ_q\|)‖v‖ + O(ε²) | `apply` forms `to_matrix` and then M v (M ᵀv for `apply_inverse`), so a caller that applies one rotation to many vectors calls `to_matrix` once; per component, γ₃ from the row's dot product (rows are unit) plus ‖ΔMᵢ‖ ≤ √33·ε from the to_matrix row; c_q = 2 exactly (14.1; the first-order estimate here was 3) |
| `from_matrix` (Shepperd) | d ≤ c_S(ε + η) | η is the input's distance from orthonormality. E1 checks both ‖MᵀM − I‖_max ≤ τ_O and \|det M − 1\| ≤ τ_O (registered tolerance): a reflection such as diag(1, 1, −1) has MᵀM = I but det M = −1 and returns the error `Improper`, not a rotation. Shepperd picks the largest of 1 + tr M and 1 + 2Mₖₖ − tr M; the four sum to 4, so the chosen 4qₖ² ≥ 1 and qₖ ≥ ½: no division by a small number. c_S is fixed in 14.1 |
| `from_axis_angle(n, θ)` | d ≤ √2·s + (2h + ε) + (2h + ε) + O(ε²) | θ/2 is exact (a power-of-two scaling); n is normalised first (2h + ε per component); the sine and cosine errors combine as √2·s in the 4-norm; the C1 renormalisation adds the last 2h + ε |
| `to_axis_angle`, `angle` | absolute angle error ≤ 2(2h + a) + O(ε²) | θ = 2·`atan2`(‖(q₁, q₂, q₃)‖, q₀) with q₀ ≥ 0, so θ ∈ [0, π]; accurate near 0 and near π, unlike 2·`acos`(q₀). The axis is undefined at θ = 0: an `Identity` result, not a NaN |
| `from_euler` | d ≤ 3√2·s + 2(2γ₄ + 2h + ε) + O(ε²) | three axis quaternions (√2·s each) and two renormalised compositions |
| `to_euler` | β: absolute ≤ c_E·ε + a, uniformly; α and γ: absolute ≤ c_E·ε / \|cos β\| + a (Tait–Bryan) or c_E·ε / \|sin β\| + a (proper Euler) | the middle angle by `atan2` of a `hypot` and a matrix entry, not `asin` or `acos`; the outer angles are `atan2` of two entries each of magnitude about \|cos β\| (or \|sin β\|), so their accuracy degrades as the reciprocal; below τ_E the gimbal-lock rule of the Conventions section applies; c_E is fixed in 14.1 |
| `between(u, v)` | d ≤ c_B ε / cos(φ/2) for the angle φ between u and v; in the antiparallel branch, the result maps û to within √(2(τ_B + c_d)) ≤ √(2τ_B) + c_d/√(2τ_B) of v̂ (plus the 14.1 axis and `apply` terms), which is O(√ε) | q ∝ (1 + û·v̂, û × v̂). When the computed 1 + fl(û·v̂) < τ_B the axis is `orthogonal(û)` and the angle is π. The test uses the computed value, so the true 1 + û·v̂ can exceed τ_B by c_d, an absolute excess (the normalisation and dot-product errors; 14.1: c_d = e_c of the note, 23ε for f64 and 15.32ε for double-double), hence the excess term above, which is O(√ε), not O(ε). In this branch the result is **not** close to the minimal rotation: it is a rotation by π about a fixed-rule axis orthogonal to û, while the minimal rotation's axis is û × v̂ normalised, undetermined at φ = π and arbitrarily sensitive near it; only the image of û is bounded. With τ_B = c·ε (c fixed in 14.1), cos(φ/2) ≥ √(τ_B/2) in the main branch, so both branches are accurate to O(√ε) near antiparallel and to O(ε) away from it |
| `from_vector_pairs` (TRIAD) | ‖ΔR‖ ≤ c_T ε / sin φ₁ + c_T ε / sin φ₂ for the angles φ₁ (u₁, u₂) and φ₂ (v₁, v₂) | `Parallel` when either pair is parallel (the normalisation of u₁ × u₂ or v₁ × v₂ fails, or sin φ is below a registered threshold). The orthonormal triads give R = T_v T_uᵀ, converted by the Shepperd kernel directly, without `from_matrix`'s orthonormality check, so a near-parallel input fails as `Parallel`, never as `NotOrthonormal` |
| `quaternion_rate`, `angular_velocity` | ≤ 2γ₄‖q‖‖ω‖ (rate); ≤ 4γ₄‖q‖‖q̇‖ + 2\|δ_q\|‖q̇‖ (angular velocity, δ_q = ‖q‖² − 1 of the raw input) | exact algebra on raw 4-tuples; the ½ and 2 are exact; ω = 2 vec(q* ⊗ q̇) assumes a unit q, hence the δ_q term |

Compensation and FMA: this crate's source has no `mul_add` or other fused operation (empty `FMA_SITES`, NUM-006). The f64 compensated products (D3) use Dekker's splitting TwoProduct, which needs no FMA. The double-double backend's own arithmetic, inside `ferro-fidelity-real`, uses a correctly rounded `fma` (ADR-0002 amendments); that is the backend's business and is reproducible because the operation is correctly rounded.

### Genericity over `Real`, double-double and `Dual`
Every type is generic over `R: Real`. The bounds above hold for `f64` and double-double with their own ε, h, s, a. For `Dual<R, N>`, ADR-0013 makes the value part bit-identical to the base backend, so the value bounds carry over unchanged. The derivative parts have no stated bound in this first scope. Registered rows check them against analytic derivatives (for example d/dθ of a rotation about a fixed axis applied to a fixed vector) with engineering tolerances, as ADR-0013's composition rows do. Every branch (Shepperd's pivot, the canonical sign, the gimbal-lock and antiparallel rules) is decided on the value part, so a derivative is that of the branch taken; at a branch boundary the API documentation states that the derivative is one-sided.

### Normalisation (C1)
Every `Rotation` satisfies |‖q‖² − 1| ≤ δ_max, a registered tolerance derived in 14.1 from the renormalisation bound. The norm is the pairwise tree `hypot(hypot(q₀, q₁), hypot(q₂, q₃))`, relative error ≤ 2h; each of the four divisions adds ε, so |‖q̂‖ − 1| ≤ 2h + ε and |‖q̂‖² − 1| ≤ 4h + 2ε to first order; 14.1 fixed δ_max to the exact ((1 + ε_d)/(1 − ν))² − 1, which this first-order 4h + 4ε covers. The property test evaluates q·q exactly (in the oracle's arithmetic), not in the backend. Renormalisation after `then` costs one norm and four divisions; it keeps every stored quaternion's norm within δ_max whatever the chain length, which C2 cannot. It does not stop the rotation error of a chain from growing: n compositions give d ≤ n(2γ₄ + 2h + ε) + O(ε²).

### API
* `Vec3`, `Mat3` and `Rotation` are `Copy`, `no_std` without `alloc`, no `unsafe`, no panics.
* Every fallible constructor returns `Result<_, GeomError>`; `GeomError` is `#[non_exhaustive]` (`ZeroVector`, `NonFinite`, `NotOrthonormal`, `Improper` (det M < 0, a reflection), `Parallel`, `OutOfRange`).
* `to_euler` returns the angles with a `Degenerate` flag; `to_axis_angle` returns `Identity` at θ = 0.
* The conventions section above is reproduced in the crate's documentation.

### Crate
New L2 crate `ferro-fidelity-geom`, depending only on `ferro-fidelity-real` (`std` and `libm` features as in DEP-017); `ferro-fidelity-dual` and `ferro-fidelity-oracle` only as dev-dependencies for the tests. ADR-0001's L2 row gains "3D vectors and rotations" when the crate lands (14.3).

### Vectors and evidence
* A generator under `tools/vectors_gen/` (mpmath at ≥ 256 bits) is committed first (TST-006): reference results for every operation on registered input families. The families include near-parallel cross products, small and near-π angles, each of Shepperd's four pivots, every Euler sequence including inputs near gimbal lock, antiparallel `between` inputs and near-parallel TRIAD pairs.
* `tests/vectors/geom.toml`: exact known answers (rotations by π about the axes, whose quaternions and matrices are exact; sign canonicalisation; identity cases), bound rows for each operation in f64 and double-double (the largest measured error must stay inside the 14.1 bound), behaviour rows (each `GeomError`), and `Dual` derivative rows.
* Digest set GEOM (NUM-052) in the native and `digest (aarch64)` jobs.

### Consequences
* Good: one implementation serves f64, double-double and `Dual`, and the Orekit field twins collapse into it; every operation has a stated bound, and the cancellation-prone ones state how they degrade.
* Good: the angle and axis–angle extractions use `atan2`, so they stay accurate near 0 and π.
* Bad: C1's renormalisation after every composition changes bits against an implementation that does not renormalise, so FerroAstro's parity checks against Orekit for long composition chains are in the band class (FerroAstro ADR-0021 already puts generic numerics there).
* Bad: the derivative parts of `Dual` results carry no proved bound in this scope.

### Confirmation
The 14.1 error-model note, reviewed before any measurement; the rows of `tests/vectors/geom.toml`, pre-registered before the crate; the digest set GEOM; review of this ADR.

## Decision (founder, 2026-12-24)
Answers as given, maintainer session questionnaire of 2026-12-24:
* **G1 Scope:** "Full + kinematics (Recommended)": A1. Vectors, rotations, the representations, TRIAD and minimal rotation, and the quaternion kinematics are in the first scope; slerp is not.
* **G2 Convention:** "Neutral, map in FA (Recommended)": B1. Active rotations with `then` composition, documented once in the crate; FerroAstro maps the Java library's convention in its port crate.
* **G3 Normalisation:** "Every operation (Recommended)": C1. Every constructor and every composition renormalises and stores the canonical sign, so |‖q‖² − 1| ≤ δ_max holds for every `Rotation` value.
* **G4 and G5 Products and matrices:** "Plain + accurate; reject (Recommended)": D3 and E1. Plain products by default, plus FMA-free compensated `dot_accurate` and `cross_accurate` for f64; `from_matrix` rejects an input beyond the registered orthonormality tolerance, and no nearest-rotation projection is in the first scope. The refuting check of 2026-12-24 found that orthonormality alone admits reflections; E1's check therefore also tests det M (engineering, within E1: an improper matrix is not a rotation).

## Source checks (2026-12-24)
Each published statement the error-bound table relies on, checked against the published text where it was available, otherwise left as an entry check of ROADMAP 14.1 (the error-model note must confirm it before 14.2 registers any row):
* **Ogita, Rump and Oishi 2005: verified** against the published paper (SIAM J. Sci. Comput. 26(6), 1955–1988; the authors' copy). Proposition 5.5: for Dot2 (Algorithm 5.3), assuming n·eps < 1 and no underflow, |res − xᵀy| ≤ eps|xᵀy| + γₙ²|xᵀ||y|, with an extra 5n·eta under underflow, (5.6). The table's `cross_accurate` (n = 2) and `dot_accurate` (n = 3) rows are this statement. Algorithm 3.3 (TwoProduct, Veltkamp's product after Dekker's Split, Algorithm 3.2 with factor 2^27 + 1 for binary64) uses no FMA; Theorem 3.4, (3.3)–(3.4), gives a·b = x + y exactly without underflow.
* **Dekker 1971: verified through Ogita, Rump and Oishi 2005**, which state Split and TwoProduct with their properties and cite Dekker 1971 as reference [10]; Dekker's own paper was not read. The split's overflow limit (|a| ≤ about 2^996, where factor·a stays finite) is derived here from Algorithm 3.2, not quoted; 14.1 fixes the exact threshold.
* **Higham 2002: entry check at 14.1.** The inner-product bound |xᵀy − fl(xᵀy)| ≤ γₙ|xᵀ||y| for recursive summation (§3.1) and the γₙ notation are standard and are the basis of the `dot`, `cross`, `then`, `to_matrix` and `apply` rows; the equation number and the statement are to be confirmed against the book at 14.1. The other constants in those rows (√2·γ₂, 2γ₄, 3γ₃, √3(1 + √11)·γ₃) are derived in this ADR from that bound, not quoted.
* **Shepperd 1978: entry check at 14.1** for the attribution and the published form of the method. The pivot argument the table uses is verified here by algebra, independent of the paper: with 4q₀² = 1 + tr M and 4qₖ² = 1 + 2Mₖₖ − tr M (k = 1, 2, 3), the four candidates sum to 4 for any rotation matrix, so the largest is at least 1 and the chosen component is at least ½.
* **Shuster 1993: entry check at 14.1** for the two quaternion-product conventions (§5) and the Euler-sequence naming; the published scan could not be read as text here. The design's convention (active, q_b ⊗ q_a for `a.then(b)`) is stated in this ADR on its own terms and is tested by the doc test of API-016, so it does not rest on the citation.
* **Black 1964, Shuster and Oh 1981, Markley and Crassidis 2014: entry checks at 14.1** (TRIAD and the kinematics equations); the kinematics are exact algebra, and their error rows are derived here.

## Pros and Cons of the Options
* A2 is smaller but leaves the attitude kinematics to the port, written once per call site; A3 duplicates ADR-0019's design work.
* B2 would tie ferro-fidelity's public convention to one consumer's upstream; B1 keeps ferro-fidelity neutral and the mapping lives with the port.
* C2 and C3 are cheaper per composition but give bounds that grow with the length of a chain.
* D1 alone leaves near-parallel cross products with only an absolute bound in f64; D2 alone makes every f64 call pay for compensation.
* E2 adds an iteration with its own convergence and bound; it can come later on a filed requirement.

## Founder questions (decided 2026-12-24; see the Decision section above)
1. **G1 Scope.** (a) Vectors, rotations, the representations, TRIAD and minimal rotation, plus quaternion kinematics (A1). **Recommended**: frames and attitudes need the rates from the first port phase that uses them. (b) The same without kinematics (A2). (c) A1 plus slerp of rotations (A3).
2. **G2 Rotation convention.** (a) Active rotations with `then` composition, documented once; FerroAstro maps the Java library's convention in its port crate (B1). **Recommended**: ferro-fidelity stays neutral. (b) Adopt the Java library's convention in ferro-fidelity (B2).
3. **G3 Normalisation.** (a) Renormalise on every construction and composition, canonical sign q₀ ≥ 0 (C1). **Recommended**: every bound holds uniformly, whatever the chain length. *(Corrected 2026-12-24 after the refuting check: renormalisation keeps the norm within δ_max whatever the chain length, but the rotation error of a chain still grows as n(2γ₄ + 2h + ε); see Normalisation. The founder's answer is unchanged.)* (b) Normalise on construction only (C2). (c) Never (C3).
4. **G4 Accurate products for f64.** (a) Plain products only (D1). (b) Compensated products only (D2). (c) Plain by default, plus FMA-free compensated `dot_accurate` and `cross_accurate` (D3). **Recommended**: near-parallel vectors are common in frame construction, and the default stays cheap.
5. **G5 Non-orthonormal matrices.** (a) Reject beyond a registered tolerance (E1). **Recommended** for the first scope. (b) Also a nearest-rotation projection (E2).

## Amendment 2026-12-26 (ROADMAP 14.1; engineering, no founder decision)
The error-model note [`docs/validation/geom-error-model-14.1.md`](../validation/geom-error-model-14.1.md) proves every bound of the table above as a closed form with no first-order truncation; the generator `tools/vectors_gen/geom_model.py` evaluates each at 256 bits, pins it to its leading term, and checks it against a binary64 model and a perturbed model (every operation at its full registered bound, five sign patterns) on registered input families: no measured error exceeds its bound. The founder decisions (A1, B1, C1, D3, E1) are unchanged. Changes to the table's first-order statements:
* **Constants fixed.** δ_max = ((1 + ε_d)/(1 − ν))² − 1 with ν = (1 + h)² − 1 (≈ 4h + 2ε_d; 18u for f64, 10.32 ε for double-double), attained by the perturbed model. τ_O = 1024ε, τ_B = 64ε, τ_E = τ_T = 2⁻²⁶ (f64) and 2⁻⁵² (double-double); every stored rotation's `to_matrix` passes E1, and an input passing E1 is within 3(τ_O + 4γ₃ + 2ε) of a rotation. c_q = 2 exactly: the formula on a stored q is M = R + δ(R − I), so `to_matrix` moves the diagonal by 2|δ| and the off-diagonal by |δ| (not 3|δ|). c_S, c_E, c_B, c_T and c_d are the closed forms of the note's items 8, 13, 14, 16 and 14 (c_d = e_c) (f64 leading terms: Shepperd 19.2ε at η = 0; Euler β 61.5ε, outer numerator 45.6ε (Tait–Bryan) and 28.3ε (proper); c_d 23ε).
* **Corrections.** `from_axis_angle` leaves out the rounding of the products s·n̂ᵢ: the bound is chord(E) + m with E = √(s² + (s(1 + m)(1 + ε) + m(1 + ε) + ε)²), leading term √(s² + (s + m + ε)²) + m. `quaternion_rate` is γ₄‖q‖‖ω‖ (the table's 2γ₄ was loose by 2); `angular_velocity` is (2√3γ₄ + 2|δ|/(1 − |δ|))‖q‖‖q̇‖ (the table's 4γ₄ loose by 2/√3). `angle` is D/(1 − D) + a with D = √((√2γ₂ + ν(1 + √2γ₂))² + γ₃²), below the table's sum. `to_euler`: β has its own closed form per class; the outer angles are D/(ρ − D) + a with ρ = |cos β| or |sin β|.
* **#111 review.** The antiparallel `between` bound now includes the rounding of `apply`: ‖fl(apply(q, u)) − v‖ ≤ √(2(τ_B + c_d)) + 2|a'·u| + B_apply, with |a'·u| ≤ (γ₂/(1 − γ₂) + 2 chord(ε_d))(1 + m) + e_u (the note's item 15). **c_d** here and in the table above is the excess of the branch test, e_c of the note's item 14 (23ε for f64); the rounding of a `to_matrix` entry is named ρ_d, ρ_o in the note, and for f64 the bound is exceeded with ρ_d in place of c_d (ratio 1.04); for double-double the same substitution stays below the bound (0.976 and 0.983), so the distinguishing test is the f64 one.
* **Outer Euler angles.** α and γ are bounded modulo 2π (their atan2 point can cross the negative x-axis): 14.2's rows compare them on the circle.
* **Operation order.** The algorithms of `geom_model.py` fix the operation order the crate follows at 14.3 (left-to-right sums, the pairwise norm tree, Shepperd's candidates as (1 + 2Mₖₖ) − tr M, `apply` through `to_matrix`, TRIAD as T_v T_uᵀ by three-term dot products, `orthogonal` normalising its argument first); every bound counts the roundings of that order.
* **Source checks.** Ogita, Rump and Oishi 2005 verified; Dekker 1971 through them. Higham 2002, Higham 1986, Shepperd 1978, Shuster 1993, Shoemake 1994, Black 1964, Shuster and Oh 1981 and Markley and Crassidis 2014 could not be read here: each statement the table uses is proved in the note or checked exactly by `geom-conventions` (all twelve sequences and their gimbal-lock composite angle, every Shepperd pivot, the TRIAD construction, the kinematics by exact differentiation), so no bound rests on a citation; the citations stay as attribution.
* **Open.** The degenerate `to_euler` round trip (O(τ_E) + O(ε)) is checked, not proved; the TRIAD bound is safe but loose (measured ≤ 2 % of it); f128 has no bound.

## More Information
* Black, H. D. (1964). A passive system for determining the attitude of a satellite. AIAA Journal 2(7), 1350–1351.
* Dekker, T. J. (1971). A floating-point technique for extending the available precision. Numerische Mathematik 18, 224–242.
* Higham, N. J. (1986). Computing the polar decomposition, with applications. SIAM J. Sci. Stat. Comput. 7(4), 1160–1174.
* Higham, N. J. (2002). Accuracy and Stability of Numerical Algorithms, 2nd ed. SIAM. Chapters 3 and 4.
* Markley, F. L. and Crassidis, J. L. (2014). Fundamentals of Spacecraft Attitude Determination and Control. Springer. Chapters 2 and 3.
* Ogita, T., Rump, S. M. and Oishi, S. (2005). Accurate sum and dot product. SIAM J. Sci. Comput. 26(6), 1955–1988.
* Shepperd, S. W. (1978). Quaternion from rotation matrix. Journal of Guidance and Control 1(3), 223–224.
* Shuster, M. D. (1993). A survey of attitude representations. Journal of the Astronautical Sciences 41(4), 439–517.
* Shuster, M. D. and Oh, S. D. (1981). Three-axis attitude determination from vector observations. Journal of Guidance and Control 4(1), 70–77.
* Requirements: NUM-050, NUM-051, NUM-052, API-016, DEP-022 (draft). ROADMAP step 14. ADR-0019 (interpolation) uses NUM-046, NUM-047, API-014 and DEP-020; NUM-048, NUM-049, API-015 and DEP-021 are unused (left by the parallel numbering).
* Shoemake, K. (1994). Euler angle conversion. Graphics Gems IV, 222–229 (the axis-and-parity description of the twelve sequences; entry check at 14.1).

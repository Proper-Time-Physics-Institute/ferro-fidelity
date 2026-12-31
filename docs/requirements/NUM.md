<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NUM: numerical methods

Scope: numerical properties of the code: precision modes, error bounds, reproducibility. Changes
to `statement` or `acceptance` in this file need a maintainer's approval through the ratchet
(ORG-008), because values and tolerances live there. Seeded only with the requirement that the
workspace lint table enforces; numerical requirements arrive with the crates (ROADMAP).

### NUM-001 — Floating-point lints

```yaml
id: NUM-001
title: "Exact float comparison, lossy casts and lossy literals are denied workspace-wide"
status: draft
criticality: high
verification: test
statement: >-
  The workspace lint table SHALL deny clippy's float_cmp, float_cmp_const,
  cast_precision_loss, cast_possible_truncation, cast_sign_loss and
  lossy_float_literal, and SHALL keep suboptimal_flops at warn (never
  allow), so that no fused multiply-add is introduced without a visible
  decision.
acceptance: >-
  tools/tests/test_repo_meta.py checks each level in Cargo.toml; clippy -D
  warnings (STD-002) then enforces them.
source: >-
  FerroAstro root Cargo.toml lint table and docs/validation/float-reproducibility.md
  at commit 2dafac1.
parent: null
related: [API-001]
notes: >-
  The reproducibility contract itself (fixed summation order, FMA only where
  written) becomes a NUM requirement with ferro-fidelity-real.
```

### NUM-002 — Extended precision validated against an arbitrary-precision oracle

```yaml
id: NUM-002
title: "Real backends property-tested against an arbitrary-precision oracle with stated bounds"
status: draft
criticality: high
verification: test
statement: >-
  The f64 and double-double backends of ferro-fidelity-real SHALL be
  validated against an arbitrary-precision oracle (astro-float, pure Rust,
  MIT) in property tests covering +, −, ×, ÷, scale, mul_add, reciprocal,
  sqrt, hypot and every elementary function of the `Real` trait, each with
  a pre-registered error bound in tests/vectors/real-backends.toml.
acceptance: >-
  The property tests in crates/ferro-fidelity-real/tests/dep012_ulp_bounds.rs
  pass for every listed operation at its pre-registered bound. Bounds for
  double-word (double-double) results are stated in units of u² = 2⁻¹⁰⁶,
  where u = 2⁻⁵³ is the binary64 unit roundoff, relative unless marked
  absolute; f64 bounds are in ulp of binary64. Proved bounds cite their
  theorem (Joldes, Muller & Popescu 2017; Lefèvre et al. 2023); engineering
  bounds for the elementary functions are labelled as such.
source: >-
  Derived from FerroAstro DEP-012 at commit 2dafac1 (statement and
  acceptance, restricted to this crate); moved with ferro-fidelity-real
  (docs/governance/MOVE-PLAN-ferroastro-real.md, condition 1).
parent: null
related: [NUM-003, DEP-007]
notes: >-
  FerroAstro keeps DEP-012 with a cross-reference to this requirement and a
  thin test that its pinned ferro-fidelity commit still meets it. The
  operation list here is the one the moved tests cover; FerroAstro's wording
  ("every transcendental the force model uses") is consumer-specific and is
  not carried over. The REAL-DD-EXP-REL-ERR test domain is [−600, 700]
  (the trailing word underflows below about −634.8; bound unchanged).
```

### NUM-003 — Arithmetic generic over a `Real` trait

```yaml
id: NUM-003
title: "A Real trait with f64, double-double and optional f128 backends, chosen by monomorphisation"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-real SHALL provide a `Real` scalar trait with backends
  f64, double-double (FMA-based error-free transformations) and an optional
  f128. The precision mode SHALL be a type parameter resolved by
  monomorphisation, not a runtime switch; the f64 backend SHALL compile to
  the inherent f64 operations (zero-cost f64); nothing SHALL depend on x87
  80-bit arithmetic.
acceptance: >-
  Generic code compiles and runs with each backend by monomorphisation:
  crates/ferro-fidelity-real/tests/num006_backends.rs runs one generic
  Newton iteration in f64 and double-double, each converging to within 4
  epsilons of its own precision, and (on the pinned nightly, f128 job)
  checks f128 against double-double; the unit tests in src/ (error-free
  transformations, double-double, compensated summation) and the property
  tests citing this requirement pass.
source: >-
  Derived from the arithmetic part of FerroAstro NUM-006 at commit 2dafac1;
  moved with ferro-fidelity-real
  (docs/governance/MOVE-PLAN-ferroastro-real.md, condition 1).
parent: null
related: [NUM-001, NUM-002, DEP-007]
notes: >-
  FerroAstro keeps the rest of NUM-006: its f64-path benchmark band
  (NUM006-F64-BENCH-RATIO) and the tests in its other crates that cite it.
  Test file names keep their FerroAstro names (num006_backends.rs,
  dep012_ulp_bounds.rs) so that history follows them. Scope of "zero-cost
  f64" since ADR-0008: the inherent-f64 property holds for + − × ÷ only;
  sqrt, fma and the f64 elementary functions come from the pinned pure-Rust
  libm crate (ADR-0008 option B2, NUM-004; sqrt and fma are correctly
  rounded, so their bits do not change, and libm maps them to the hardware
  instruction on SSE2, AArch64 and wasm32). The statement is therefore
  narrower than its current text reads and is to be amended when maintainer
  approval through the ratchet is available.
```

### NUM-004 — Portable f64 elementary functions

```yaml
id: NUM-004
title: "Every f64 function of ferro-fidelity-real other than + − × ÷ comes from the pinned pure-Rust libm crate, with stated ulp bounds"
status: draft
criticality: high
verification: test
statement: >-
  Under every feature set, the f64 backend of ferro-fidelity-real SHALL take
  sqrt, fma and every elementary function (sin, cos, tan, asin, acos, atan,
  atan2, exp, exp_m1, exp2, ln, ln_1p, log2, log10, powf, hypot, sinh, cosh,
  tanh, asinh, acosh, atanh, cbrt) from the pure-Rust `libm` crate pinned to
  an exact version, never from the platform's libm, and each such function
  SHALL meet the ulp bound and domain pre-registered for it in
  tests/vectors/elementary-functions.toml.
acceptance: >-
  Property tests against astro-float (384 bits) pass for every vector
  REAL-F64-*-ULP of tests/vectors/elementary-functions.toml at its
  pre-registered bound (1 or 2 ulp of the exact result, results in the
  normal range) over its stated domain; the workspace Cargo.toml pins
  `libm` with `=`; no f64 function of the crate calls an inherent `f64`
  method other than the basic operations (checked by a source scan test).
source: >-
  ADR-0008 (option B2); maintainer decision record, issue #2 (point 1);
  accuracy statements in the header comments of libm 0.2.16 (exp, log,
  log1p, exp2, sin, cos, tan, pow, tanh, asinh, acosh, atanh), as listed in
  ADR-0008.
  Consumer requirement, issue #3 (consumer:ferroastro).
parent: null
related: [NUM-002, NUM-003, NUM-006, DEP-003]
notes: >-
  The bounds are engineering targets, not proofs: 1 ulp where the libm
  source claims less than 1 ulp or "nearly rounded" (and cbrt, a CORE-MATH
  port), 2 ulp elsewhere. The f64 cost against the std path is measured in
  docs/validation/f64-libm-benchmark.md (ROADMAP 4.1b; the cost is accepted
  and 4.1b closed, founder decision 2026-12-23). The `std` feature no longer selects
  the math backend and the `libm` feature stays as an empty feature so the
  DEP-003 commands keep working. NUM-003's "zero-cost f64" wording is read
  as covering the basic operations; changing its text is left to the
  maintainer (ORG-008). A libm version bump is reviewed like a golden change.
```

### NUM-005 — Complete double-double elementary set

```yaml
id: NUM-005
title: "Double-double tan, atan, sinh, cosh, tanh, asinh, acosh, atanh, cbrt, exp2, log2 and log10 with pre-registered bounds"
status: draft
criticality: high
verification: test
statement: >-
  The `Real` trait SHALL provide tan, atan, sinh, cosh, tanh, asinh, acosh,
  atanh, cbrt, exp2, log2 and log10 for every backend, and the
  double-double implementations SHALL meet the bounds and domains
  pre-registered in tests/vectors/elementary-functions.toml. The binary64
  seeds of the double-double atan2 and cbrt SHALL come from the portable
  f64 path (NUM-004).
acceptance: >-
  Property tests against astro-float (384 bits) pass for every vector
  REAL-DD-*-ERR of tests/vectors/elementary-functions.toml at its bound
  (u² = 2⁻¹⁰⁶; 256 u² relative for atan, the hyperbolic and inverse
  hyperbolic functions, exp2, log2 and log10; 64 u² for cbrt; 256 u² for tan
  normalised by 1 + tan²x on |x| ≤ 10⁴; and 64 u² relative for sin on
  |x| ≤ π/4, REAL-DD-SIN-SMALL-REL-ERR, the dependency of several L1
  budgets); special values (tan 0 = 0,
  atanh(±1) = ±∞, acosh 1 = 0, cbrt(−x) = −cbrt x) are checked exactly.
source: >-
  ADR-0008, first-release table (a); maintainer decision record, issue #2;
  double-word operation bounds of Joldes, Muller & Popescu 2017,
  doi:10.1145/3121432, as recorded in tests/vectors/real-backends.toml.
  Consumer requirement, issue #3 (consumer:ferroastro).
parent: NUM-002
related: [NUM-004, NUM-006]
notes: >-
  Engineering bounds from operation counts, labelled as such in the
  vectors; no published bound covers these implementations. The f128
  backend implements the methods but states no bound, as today.
```

### NUM-006 — Reproducibility contract

```yaml
id: NUM-006
title: "Same inputs and pinned commit give bit-identical results on every supported target"
status: draft
criticality: high
verification: test
statement: >-
  Code in L0 and L1 SHALL use round-to-nearest-even only, no fast-math or
  algebraic float intrinsics and no reassociation, FMA only where the source
  writes mul_add or fma, a fixed evaluation and summation order, no run-time
  CPU-feature dispatch, and constants written as exact binary64 values or
  normalised double-word pairs. For the same inputs and the same pinned
  commit, every f64 and double-double function of ferro-fidelity-real and
  ferro-fidelity-special SHALL return bit-identical results on every
  supported target (IEEE binary64 arithmetic without excess precision;
  32-bit x86 without SSE2 is not supported).
acceptance: >-
  A test evaluates every f64 and double-double function on a fixed grid of
  inputs and compares a SHA-256 digest of the output bits with a committed
  digest; the test passes natively on x86_64 Linux and on a second
  architecture or wasm32 run in CI (the job lands with the implementation
  and is named in this requirement before it moves to approved).
source: >-
  ADR-0008 (reproducibility rules); NUM-001 notes ("the reproducibility
  contract itself becomes a NUM requirement with ferro-fidelity-real");
  FerroAstro docs/validation/float-reproducibility.md at commit 2dafac1.
  Consumer requirement, issue #3 (consumer:ferroastro).
parent: null
related: [NUM-001, NUM-004, DEP-003]
notes: >-
  The digest is a defined value pinned in a vector when the test lands; it
  changes only through the golden-change route (TST-003). Implemented by
  crates/ferro-fidelity-real/tests/reproducibility_digest.rs with the
  vectors REAL-F64-REPRO-DIGEST and REAL-DD-REPRO-DIGEST
  (tests/vectors/reproducibility-digest.toml), regression pins set when
  the test landed. Digest sets are frozen: those two vectors cover exactly
  the functions that existed at commit dfdf135 (set v1), and a function
  added later never joins an existing set but gets a new set with its own
  new vectors on the same grid and hashing (set ELEM2,
  REAL-F64-REPRO-DIGEST-ELEM2 and REAL-DD-REPRO-DIGEST-ELEM2, holds the
  twelve functions of ROADMAP sub-steps 4.2 to 4.4), so an existing pin
  changes only when an output it covers changes. The second-architecture run is the CI job
  `digest (aarch64)` in .github/workflows/ci.yml (GitHub-hosted
  ubuntu-24.04-arm); a required check since 2026-12-19 (founder decision;
  Protect Main ruleset). NaN payloads are
  not hashed (one canonical NaN), since IEEE 754 leaves them to the
  platform; `max`/`min` order signed zeros explicitly so that they are
  hashed as raw bits. A wasm32 run under a WASI runtime is a possible
  follow-up. ferro-fidelity-special has its own digest test
  (crates/ferro-fidelity-special/tests/reproducibility_digest.rs, also run
  by the digest (aarch64) job) with digest set CARLSON
  (SPECIAL-F64-REPRO-DIGEST-CARLSON and SPECIAL-DD-REPRO-DIGEST-CARLSON:
  R_F, R_C, R_D, R_J), pinned when the crate landed, and digest set
  LEGENDRE (SPECIAL-F64-REPRO-DIGEST-LEGENDRE and
  SPECIAL-DD-REPRO-DIGEST-LEGENDRE: K, E(k), F, E(φ, k), Π, grid seed 5),
  pinned when Legendre's integrals landed (ROADMAP sub-step 4.6, second
  half), and digest set ERF (SPECIAL-F64-REPRO-DIGEST-ERF and
  SPECIAL-DD-REPRO-DIGEST-ERF: erf, erfc, Φ, Φ⁻¹, grid seed 6, with Φ⁻¹
  inputs in both tails), pinned when those functions landed (ROADMAP
  sub-step 4.7), and digest set GAMMA (SPECIAL-F64-REPRO-DIGEST-GAMMA and
  SPECIAL-DD-REPRO-DIGEST-GAMMA: ln |Γ| with the sign of Γ, and Γ, grid
  seed 7, with scaled and near-integer inputs), pinned when those functions
  landed (ROADMAP sub-step 4.8) and identical with default features and
  with --no-default-features --features libm. Because ferro-fidelity-special links the standard library
  under its `std` feature, an inherent f64 method such as `x.ln()` would be
  the platform's libm there and the pinned `libm` crate only without it;
  crates/ferro-fidelity-special/tests/num006_source_scan.rs therefore
  requires path syntax (`Real::ln(x)`) for every rounding method in the
  crate's sources (the banned forms and normalisation of
  ferro-fidelity-real's NUM-004 scan), with a negative test. Found by
  review before merge: the binary64 seed of Φ⁻¹ called the inherent ln and
  sqrt, so the trailing word of some tail results depended on the feature
  set; fixed before merge, and the ERF digest is identical with default
  features and with --no-default-features --features libm. The rust job
  of .github/workflows/ci.yml runs the digest tests of both crates a second
  time with --no-default-features --features libm against the same pins.
  ferro-fidelity-roots has its own digest test
  (crates/ferro-fidelity-roots/tests/reproducibility_digest.rs, digest set
  ROOTS, vectors ROOTS-F64-REPRO-DIGEST and ROOTS-DD-REPRO-DIGEST; NUM-015),
  run by the same digest (aarch64) job and the same step without std.
  So has ferro-fidelity-quad
  (crates/ferro-fidelity-quad/tests/reproducibility_digest.rs, digest set
  QUAD, vectors QUAD-F64-REPRO-DIGEST and QUAD-DD-REPRO-DIGEST; NUM-020),
  run by the same job and step.
  So has ferro-fidelity-lsq
  (crates/ferro-fidelity-lsq/tests/reproducibility_digest.rs, digest set
  LSQ, vectors LSQ-F64-REPRO-DIGEST and LSQ-DD-REPRO-DIGEST with their run
  counts LSQ-F64-REPRO-DIGEST-RUNS and LSQ-DD-REPRO-DIGEST-RUNS, as for
  FIXED; NUM-026, ROADMAP 7.7), run by the same job and step. Its problems
  are a frozen list named in the test, so a problem added to a golden table
  later does not join the set; as for QUAD, its double-double runs avoid
  the open double-double defects (issue #26), and its overflow and
  near-threshold cases run in f64 only.
  So has ferro-fidelity-fixed
  (crates/ferro-fidelity-fixed/tests/reproducibility_digest.rs, digest set
  FIXED, one digest vector FIXED-REPRO-DIGEST, since the crate has no f64
  and double-double split, and its run count FIXED-REPRO-DIGEST-RUNS, the
  number of named runs hashed, so that a run that drops out or is added
  fails with a count rather than only a changed digest; NUM-027, NUM-028,
  NUM-029), run by the same job and step; its raw integers are hashed as i128 and its other integers and
  binary64 bits little-endian, as in the other sets. Like every pin of this file it is a regression pin set on the
  branch that adds the test, before merge, as ROOTS-F64-REPRO-DIGEST was,
  not a pre-registered value.
  So has ferro-fidelity-oracle
  (crates/ferro-fidelity-oracle/tests/reproducibility_digest.rs, digest set
  ORACLE, vectors ORACLE-REPRO-DIGEST and its run count
  ORACLE-REPRO-DIGEST-RUNS; NUM-039), run by the same digest (aarch64) job
  but not by the step without std: the oracle is L3 tooling that uses std
  and has no libm feature (DEP-014). Its pins are regression pins set on
  the branch that adds the crate, like the others.
  ferro-fidelity-special no longer declares `extern crate std` (nothing
  needed it), but that alone does not hide the inherent f64 methods, since
  std stays in the crate graph through ferro-fidelity-real's std feature,
  which the nightly f128 backend needs for its std f128 methods.
```

### NUM-007 — Carlson symmetric elliptic integrals

```yaml
id: NUM-007
title: "R_F, R_C, R_D and R_J for real arguments by Carlson's duplication algorithm, with pre-registered bounds"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-special SHALL provide R_F(x, y, z), R_C(x, y), R_D(x, y, z)
  and R_J(x, y, z, p) for real arguments, in f64 and double-double, by the
  duplication algorithms of Carlson 1995 with a truncation tolerance r of at
  most u²/16, with the argument 1 + e_m of R_J's R_C terms formed as
  2√p_m (p_m + λ_m)/d_m (no cancellation), meeting the bounds and domains
  pre-registered in
  tests/vectors/special-functions.toml.
acceptance: >-
  Double-double: relative error at most 256 u² (R_F, R_C) and 512 u² (R_D,
  R_J) for arguments in {0} ∪ [2⁻¹⁰⁰, 2¹⁰⁰] with at most one zero (R_F, R_J;
  one of x, y for R_D) and y, z, p > 0 as each integral needs; f64: 1 ulp
  on the same domain (vectors SPECIAL-DD-RF/RC/RD/RJ-REL-ERR and
  SPECIAL-F64-RF/RC/RD/RJ-ULP). Oracles: astro-float for R_C (DLMF
  19.2.18–19.2.19, and R_C(x, x) = x^(−1/2) from 19.2.17 when x = y) and for R_F(0, y, 1), R_D(0, y, 1) through K and E by the
  AGM (DLMF 19.8.5–19.8.6); mpmath golden tables (TST-006) for general
  arguments; Carlson 1995's real check values and its checks (49)–(51) as
  consistency tests.
source: >-
  Carlson, B. C. 1995, Numerical computation of real or complex elliptic
  integrals, Numerical Algorithms, doi:10.1007/BF02198293
  (arXiv:math/9409227v1), eqs. (9)–(14), (16), (25), (35) and Section 3;
  DLMF §19.36(i); ADR-0008.
  Consumer requirement, issue #3 (consumer:ferroastro).
parent: null
related: [NUM-008, API-002, DEP-008, TST-006]
notes: >-
  Carlson 1995 bounds the truncation error by r for real variables but
  assumes roundoff negligible against r, which double-double arithmetic at
  r ≈ u² is not; the bounds are therefore engineering bounds. Cauchy
  principal values (p < 0, y < 0) and complex arguments are out of scope
  (ADR-0008). Implemented in crates/ferro-fidelity-special/src/carlson.rs
  (ROADMAP sub-step 4.6, first half); tested by
  crates/ferro-fidelity-special/tests/num007_carlson.rs against the golden
  tables carlson_rf/rd/rj (pins in tests/vectors/special-references.toml),
  astro-float (R_C closed forms; R_F(0, y, 1) and R_D(0, y, 1) by the AGM),
  Carlson's check values (vectors SPECIAL-CHECK-*) and the addition
  theorems (49)–(51), (53) and the sum (54). Largest errors measured when
  the crate landed (x86_64): double-double R_F 6.3 u², R_C 5.7 u², R_D 6.5
  u², R_J 12.8 u²; f64 at most 0.5 ulp for each (the rounding of a
  double-double result). Choices not spelled out in ADR-0008: the factors
  of Q are rounded up to powers of two (2¹⁹, 2¹⁴, 2¹⁹), which only adds
  duplication steps; the truncated series are written over integer common
  denominators (9240, 80080, 24024); the arguments are scaled exactly by
  4⁻ᵏ so that the largest lies in [1, 4), and the result by 2⁻ᵏ or 2⁻³ᵏ
  (homogeneity), which keeps intermediate sums finite up to the largest
  binary64.
```

### NUM-008 — Legendre elliptic integrals

```yaml
id: NUM-008
title: "K, E, F(φ, k), E(φ, k) and Π(φ, α², k) through Carlson's integrals, with pre-registered bounds"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-special SHALL provide the complete integrals K(k), E(k)
  and the incomplete integrals F(φ, k), E(φ, k), Π(φ, α², k) (modulus k,
  characteristic α², DLMF notation), in f64 and double-double, through
  DLMF 19.25.1, 19.25.5, 19.25.9 and 19.25.14 written by homogeneity with
  arguments cos²φ, cos²φ + k′² sin²φ (formed without subtraction) and 1,
  and for Π the fourth argument of R_J formed as cos²φ + (1 − α²) sin²φ
  (never 1 − α² sin²φ), with 1 − α² from the exact input α²,
  with cos φ = sin(π/2 − φ) for φ > π/4 (E(k) as
  k′²[R_F(0, 1, k′²) + (k²/3) R_D(0, 1, k′²)], from Carlson 1995 eq. (7),
  which has no cancellation), meeting the bounds and domains
  pre-registered in tests/vectors/special-functions.toml.
acceptance: >-
  Double-double relative error at most 512 u² (K), 1024 u² (E and F),
  2048 u² (Π for −½ ≤ α² ≤ 1 − 2⁻²⁰) and 4096 u² (Π for −1 ≤ α² < −½),
  and error of E(φ, k) divided by F(φ, k) at most 2048 u² (the subtraction
  in 19.25.9 cancels as k² → 1), for 0 ≤ φ ≤ π/2 and k² ≤ 1 − 2⁻¹⁰⁰ (E
  also at k² = 1); the E, E(φ, k) and Π-split values were corrected on
  2026-12-06, before implementation, because the written budgets did not
  close; f64:
  1 ulp relative on the same domains (vectors SPECIAL-DD-ELLIP*,
  SPECIAL-F64-ELLIP*-ULP). Oracles: astro-float
  AGM for K and E (DLMF 19.8.5–19.8.6); mpmath golden tables for F, E(φ, k)
  and Π; special values K(0) = E(0) = π/2, K(±1) = +∞, E(±1) = 1, F(0, k) = 0.
source: >-
  NIST DLMF §19.25 (19.25.1, 19.25.5, 19.25.9, 19.25.14) and §19.8;
  Carlson 1995, doi:10.1007/BF02198293, eq. (7); ADR-0008.
  Consumer requirement, issue #3 (consumer:ferroastro).
parent: NUM-007
related: [API-002, TST-006]
notes: >-
  Engineering bounds (operation count over the NUM-007 bounds and the
  elementary bounds). Π with α² > 1 (principal value) is out of scope.
  Whether the API also offers the parameter m = k² is an open question in
  ADR-0008's PR.
  Implemented in crates/ferro-fidelity-special/src/legendre.rs (ROADMAP
  sub-step 4.6, second half) as ellipk, ellipe, ellipf, ellipeinc and
  ellippi (modulus k, characteristic α²; no entry point for m = k²);
  tested by crates/ferro-fidelity-special/tests/num008_legendre.rs against
  astro-float (K and E by the AGM, DLMF 19.8.5–19.8.6), the golden tables
  ellip_f, ellip_einc and ellip_pi (pins SPECIAL-GOLDEN-ELLIP-F/EINC/PI-ROWS
  in tests/vectors/special-references.toml), and an astro-float oracle by
  the descending Landen transformation (DLMF 19.8.11–19.8.15, with the
  complete integrals by DLMF 19.8.5–19.8.8), which reaches the edge
  k² → 1 − 2⁻¹⁰⁰ that no golden row reaches and is itself checked against
  every golden row (agreement better than 10⁻¹² u²). Largest errors
  measured when the functions landed (x86_64): double-double K 5.6 u²,
  E 7.7 u², F 5.8 u², E(φ, k) 6.6 u² (error / F), Π 6.3 u²
  (−½ ≤ α² ≤ 1 − 2⁻²⁰) and 10.4 u² (−1 ≤ α² < −½); f64 at most 0.5 ulp
  for each. Choices not spelled out in ADR-0008: π/2 − φ uses the
  three-word constant FRAC_PI_2_3, made public in ferro-fidelity-real for
  this; for φ ≤ π/4 sin φ and cos φ come from the unreduced kernel, for
  φ > π/4 from t = π/2 − φ as cos t and sin t; K(0) = E(0) return the
  double-double π/2; Π(φ, 0, k) returns F(φ, k) bit for bit; outside the
  stated domain (no stated bound) negative φ uses oddness and |φ| above the
  binary64 π/2 the quasi-periodicity DLMF 19.2.10 (for Π with the complete
  Π of DLMF 19.25.2); a double-word φ just above π/2 (up to half an ulp of
  the binary64 π/2) is detected by the sign of ((c₀ − φ) + c₁) + c₂ and
  reflected, F(φ) = 2K − F(π − φ) (likewise E and Π), so that the
  functions stay continuous and increasing across π/2 (tests
  incomplete_at_half_pi_meets_complete, f_across_half_pi_has_the_right_increment,
  incomplete_integrals_are_monotone_across_half_pi); |k| > 1 and α² > 1
  return NaN.
```

### NUM-009 — Error function and complementary error function

```yaml
id: NUM-009
title: "erf and erfc with pre-registered bounds"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-special SHALL provide erf and erfc in f64 and
  double-double, erf by the positive-term series DLMF 7.6.2 for |x| ≤ 2
  and as 1 − erfc beyond, erfc as 1 + erf(|x|) for x < 0, as 1 − erf only
  for 0 ≤ x ≤ 0.476936 (where erfc ≥ ½), and directly by the continued
  fraction DLMF 7.9.2 for x > 0.476936 (never as 1 − erf where erfc < ½,
  which would amplify erf's error by erf/erfc), meeting the bounds and
  domains pre-registered in
  tests/vectors/special-functions.toml.
acceptance: >-
  Double-double relative error at most 256 u² for erf (x = 0 or
  |x| ≥ 2⁻⁹⁰⁰), 512 u² for erfc with x ≤ 6, and 8192 u² for erfc with
  6 < x ≤ 25; f64: 1 ulp on the same domains (vectors SPECIAL-DD-ERF-REL-ERR,
  SPECIAL-DD-ERFC-REL-ERR, SPECIAL-DD-ERFC-TAIL-REL-ERR, SPECIAL-F64-ERF-ULP,
  SPECIAL-F64-ERFC-ULP). Oracle: mpmath golden tables (TST-006); identities
  erf + erfc = 1 and erf(−x) = −erf(x); special values erf(±0) = ±0,
  erf(±∞) = ±1, erfc(−∞) = 2, erfc(+∞) = +0.
source: >-
  NIST DLMF §§7.2, 7.6 (7.6.2), 7.9 (7.9.2), 7.12(i); ADR-0008.
  Consumer requirement, issue #3 (consumer:ferroastro).
parent: null
related: [NUM-010, API-002, TST-006]
notes: >-
  Engineering bounds. The tail bound grows because x² formed in double-word
  arithmetic (≤ 5 u², JMP 2017 Thm 5.4) is amplified by the condition
  number ≈ x² of exp(−x²); erfc(25.25) ≈ 2⁻⁹¹⁶ is the format limit.
  Implemented in crates/ferro-fidelity-special/src/erf.rs (ROADMAP
  sub-step 4.7) as erf and erfc (trait methods error_fn, error_fn_c);
  tested by crates/ferro-fidelity-special/tests/num009_num010_erf_normal.rs
  against the golden tables erf and erfc (pins SPECIAL-GOLDEN-ERF-ROWS and
  SPECIAL-GOLDEN-ERFC-ROWS in tests/vectors/special-references.toml), with
  the identities erf(−x) = −erf(x) (bit for bit) and erf + erfc = 1.
  Largest errors measured when the functions landed (x86_64): double-double
  erf 4.2 u², erfc 4.9 u² (x ≤ 6) and 3.7 u² (6 < x ≤ 25); f64 at most
  0.5 ulp for each. Choices not spelled out in ADR-0008: e^(−x²) is formed
  as e^(−p)·e^(−(e + l(2h + l))) from the exact square h² = p + e of the
  leading word h (two_prod), so the rounding of x² is not amplified by x²
  (the tail budget assumed it is); the series is summed by Horner's rule
  until the term is below 2⁻¹¹⁰ with ratio ≤ ½ (49 terms at |x| = 2); the
  number of terms of DLMF 7.9.2 comes from a binary64 bound on the
  difference of consecutive convergents of DLMF 7.9.1 (of which 7.9.2 is
  the even part), 1764 terms just above x = 0.476936, 402 at x = 1, 21 at
  x = 6, 8 at x = 25, truncation at most 2⁻¹¹¹·⁸ on 20 checked points
  (mpmath 1.4.1); for x < −2, 1 + erf|x| is written 2 − erfc|x|; erfc is
  +0 for x ≥ 27.3 (erfc < 2⁻¹⁰⁸⁰) and erf ±1 for |x| ≥ 27.3.
```

### NUM-010 — Normal distribution function and its inverse

```yaml
id: NUM-010
title: "Φ and Φ⁻¹ with pre-registered bounds"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-special SHALL provide the standard normal distribution
  function Φ(x) = ½ erfc(−x/√2) and its inverse Φ⁻¹(p) in f64 and
  double-double, Φ⁻¹ by Newton's method on ½ erf(x/√2) = p − ½ near the
  centre and on Φ(x) = p in the tails, meeting the bounds and domains
  pre-registered in tests/vectors/special-functions.toml.
acceptance: >-
  Double-double: Φ relative error at most 2048 u² for x ≥ −8 and 32768 u²
  for −35 ≤ x < −8; Φ⁻¹ relative error in x at most 4096 u² for
  min(p, 1 − p) ≥ 2⁻⁸⁹⁰ (roots in x ≥ −35, the Φ domain), Φ⁻¹(½) = 0 exactly; f64: 1 ulp on the same domains
  (vectors SPECIAL-DD-NCDF-REL-ERR, SPECIAL-DD-NCDF-TAIL-REL-ERR,
  SPECIAL-DD-NCDFINV-REL-ERR, SPECIAL-F64-NCDF-ULP, SPECIAL-F64-NCDFINV-ULP).
  Oracle: mpmath golden tables (TST-006); Φ(Φ⁻¹(p)) = p within the bounds;
  Φ⁻¹(0) = −∞, Φ⁻¹(1) = +∞, NaN outside [0, 1].
source: >-
  Definition of Φ (Φ(x) = (2π)^(−1/2) ∫ from −∞ to x of exp(−s²/2) ds), from
  which Φ(x) = ½ erfc(−x/√2) follows with NIST DLMF 7.2.2 by substitution;
  ADR-0008.
  Consumer requirement, issue #3 (consumer:ferroastro).
parent: NUM-009
related: [API-002, TST-006]
notes: >-
  Engineering bounds. The seed of the Newton iteration does not enter the
  bound. Wichura's AS 241 was considered and not opened; no claim rests on
  it. Implemented in crates/ferro-fidelity-special/src/erf.rs (ROADMAP
  sub-step 4.7) as norm_cdf and norm_inv (trait methods normal_cdf,
  normal_inv); tested by
  crates/ferro-fidelity-special/tests/num009_num010_erf_normal.rs against
  the golden tables ncdf and ncdf_inv (pins SPECIAL-GOLDEN-NCDF-ROWS and
  SPECIAL-GOLDEN-NCDF-INV-ROWS; the ncdf_inv table reaches min(p, 1 − p) =
  2⁻⁸⁹⁰ in the lower tail and 1.4·10⁻²⁶⁸ ≈ 2⁻⁸⁸⁹·⁸ in the upper one, as
  the double words (1, −q)), with the round trip Φ(Φ⁻¹(p)) = p within the allowance
  derived from the registered bounds and Φ⁻¹(1 − p) = −Φ⁻¹(p) bit for bit.
  Largest errors measured when the functions landed (x86_64): double-double
  Φ 70 u² (x ≥ −8) and 1689 u² (−35 ≤ x < −8), Φ⁻¹ 4.3 u² (relative in x);
  f64 at most 0.5 ulp for each. Choices not spelled out in ADR-0008: the
  central equation is used for q = min(p, 1 − p) ≥ 1/8 (roots |x| ≤ 1.15)
  and the tail equation below; the binary64 seed is the root of the same
  equation found with these algorithms instantiated in binary64, every
  binary64 function through Real and so the pinned libm crate (the tail
  one as ln Φ(x) = ln q from −√(−2 ln q), which approaches the root
  monotonically from the left); the double-double iteration stops after a
  step of at most 2⁻⁹⁰ |x| (at most eight steps); Φ is 0 for x < −64 and 1
  for x > 64.
```

### NUM-011 — Gamma and log-gamma

```yaml
id: NUM-011
title: "ln Γ and Γ with pre-registered bounds"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-special SHALL provide ln |Γ(x)| (with the sign of Γ) and
  Γ(x) for real x in f64 and double-double, without subtracting large terms
  to obtain a small ln Γ: the series DLMF 5.7.3 around 1 and 2 (and with
  ln x on (0, 1)), downward recurrence DLMF 5.5.1 on (2, 20), the unshifted
  Stirling series DLMF 5.11.1 for x ≥ 20, upward recurrence on [−20, 0) and
  the reflection formula DLMF 5.5.3 only for x < −20, meeting the bounds and
  domains
  pre-registered in tests/vectors/special-functions.toml.
acceptance: >-
  Double-double: ln Γ error divided by max(1, |ln Γ(x)|) at most 256 u² for
  2⁻¹⁰⁰⁰ ≤ x ≤ 2¹⁰⁰⁰ and 1024 u² for −1000 ≤ x < 0; Γ relative error divided
  by 1 + |ln |Γ(x)|| at most 512 u² for 2⁻¹⁰⁰⁰ ≤ x ≤ 169 and 2048 u² for
  −150 ≤ x < 0; negative x at distance at least 2⁻³⁰ from an integer; f64:
  1 ulp (ln Γ in ulps of max(1, |ln Γ|)) on the same domains (vectors
  SPECIAL-DD-LNGAMMA-*, SPECIAL-DD-GAMMA-*, SPECIAL-F64-LNGAMMA-ULP,
  SPECIAL-F64-GAMMA-ULP). Oracle: mpmath golden tables (TST-006); Γ(n) =
  (n − 1)! exactly for small n; Γ(½)² = π within the bound; Γ(±0) = ±∞,
  NaN at negative integers.
source: >-
  NIST DLMF §5.5 (5.5.1, 5.5.3), §5.7 (5.7.3) and §5.11 (5.11.1, 5.11(ii));
  ADR-0008.
  Consumer requirement, issue #3 (consumer:ferroastro).
parent: null
related: [API-002, TST-006]
notes: >-
  The Stirling remainder is bounded by the first neglected term for real
  positive z (DLMF 5.11(ii)); rounding is not, so the bounds are
  engineering bounds. Γ = exp(ln Γ) turns an absolute error of ln Γ into a
  relative error of Γ, hence the normalisation. Lanczos's approximation was
  considered and not opened. Implemented in
  crates/ferro-fidelity-special/src/gamma.rs (ROADMAP sub-step 4.8) as
  ln_gamma, ln_gamma_signed (ln |Γ| with the sign of Γ) and gamma (trait
  methods ln_gamma_fn, ln_gamma_signed_fn, gamma_fn); the coefficients
  (1 − γ, (−1)ᵏ(ζ(k) − 1)/k for k = 2…53, B₂ₖ/(2k(2k − 1)) for k = 1…15,
  ½ ln 2π) are the generated file
  crates/ferro-fidelity-special/src/gamma_coeffs.rs, written by
  tools/gamma_coeffs.py (mpmath 1.4.1 at 256 bits, confirmed at 384 bits;
  provenance header with the command and the script's SHA-256) and checked
  byte for byte by tools/tests/test_gamma_coeffs.py. Tested by
  crates/ferro-fidelity-special/tests/num011_gamma.rs against the golden
  tables lngamma and gamma (pins SPECIAL-GOLDEN-LNGAMMA-ROWS and
  SPECIAL-GOLDEN-GAMMA-ROWS in tests/vectors/special-references.toml),
  with Γ(n) = (n − 1)! exactly for 1 ≤ n ≤ 23, Γ(½)² = π and the
  recurrence DLMF 5.5.1 within allowances derived from the registered
  bounds. Largest errors measured when the functions landed (x86_64), in
  the quantity of each vector: double-double ln Γ 2.7 u² (x > 0; by region
  (0, ½] 1.3, (½, 1) 0.66, [1, 2] 0.65, (2, 20) 1.2, x ≥ 20 2.7) and 3.5 u²
  (x < 0; [−20, 0) 2.0, x < −20 3.3 to 3.5); Γ 2.1 u² (x > 0) and 3.3 u²
  (x < 0); f64 at most 0.5 ulp for each. Choices not spelled out in
  ADR-0008: the series is summed by Horner's rule with the coefficients
  (ζ(k) − 1)/k rounded once each as double words (the code does not
  divide); around 1 the logarithm is ln_1p(z); Γ(n) for the integers
  1 ≤ n ≤ 23 is the exact binary64 factorial; for x > 2¹⁰⁰⁰ (outside the
  stated domain) the Stirling leading part is (x − ½)(ln x − 1) − ½ so that
  it overflows only where ln Γ does (about x = 2.5·10³⁰⁵); Γ below x = −150
  (outside the domain) is ±exp(ln |Γ|), underflowing to ±0; ln |Γ(−∞)| is
  NaN (Γ has no limit there).
```

### NUM-012 — Bracketing root finders: bisection, Brent and TOMS 748

```yaml
id: NUM-012
title: "Bisection, Brent and TOMS 748 return a bracket holding a sign change of the computed f, within the pre-registered error and evaluation bounds"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-roots SHALL provide, generic over Real and tested in f64
  and double-double, bisection, Brent's method (Brent 1971) and TOMS 748
  (Alefeld, Potra & Shi 1995, Algorithm 4.2 with mu = 0.5 and the modified
  bracket subroutine of their Section 6) for a real scalar f on a bracket
  [a, b] with a sign change. On termination by bracket width the reported
  bracket SHALL hold a sign change of the computed f (end values of
  opposite signs, as evaluated) and SHALL be at most 2 delta(x_hat) wide,
  with delta(x) = max(abs_tol, 2^-1022) + max(rel_tol, EPSILON) |x|, and
  x_hat SHALL be the end with the smaller |f|. Each solver SHALL meet the
  root-error and evaluation-count bounds pre-registered in
  tests/vectors/root-finding.toml.
acceptance: >-
  For every run of tests/vectors/root-finding.toml: the root error is at
  most the registered bound (rows ROOTS-F64-APS-*-ERR, ROOTS-DD-APS-*-ERR
  and the stress rows ROOTS-*-CUBIC-*, -POLE-, -TINY-SCALE-,
  -RESOLUTION-ERR), with x* from the ROOTS-APS-*-ROOT rows or, for APS
  problems 1, 2, 6, 8, 9, 10 and 14, from the mpmath golden table of
  ROADMAP sub-step 5.1; the evaluation counts are at most value +
  tolerance (rows ROOTS-F64-APS-*-EVALS-*, ROOTS-DD-APS-*-EVALS-*) and
  within the guaranteed bounds (ROOTS-BOUND-BISECT-EVALS,
  ROOTS-BOUND-BRENT-EVALS, ROOTS-BOUND-TOMS748-EVALS); a property test
  checks, for random brackets and tolerances, that a run ending by
  bracket width reports end values of opposite signs equal to f evaluated
  at the reported ends, and a width at most 2 delta(x_hat).
source: >-
  Brent, R. P. 1971, The Computer Journal 14(4), 422-425,
  doi:10.1093/comjnl/14.4.422 (Sections 2, 3, 6, 7); Alefeld, G. E.,
  Potra, F. A. & Shi, Y. 1995, ACM TOMS 21(3), 327-344,
  doi:10.1145/210089.210111 (Sections 4-6, Tables I, IV-VI); ADR-0009.
  Consumer requirement, issue #13 (consumer:ferroastro).
parent: null
related: [NUM-013, NUM-014, NUM-015, API-003, DEP-009]
notes: >-
  The error bound is |x_hat - x*| <= 2 delta + w, where w = E_f/|f'(x*)|
  is the band in which the computed sign of f can be wrong; the registered
  bounds are 3 + w/delta (one delta of slack) rounded up to a tenth, from
  per-case operation-count budgets (engineering targets). The f64
  evaluation rows reproduce the paper's termination criterion (25)
  (abs_tol = 1e-15, rel_tol = 2 x 1.9073486328e-16) and are published
  counts with a stated margin; the double-double evaluation rows are
  engineering targets. A bracketing solver finds a sign change of the
  computed f, which may be a pole or a discontinuity (ROOTS-*-POLE-ERR)
  or, where f underflows, an exact zero of the computed f away from the
  mathematical root (ROOTS-*-APS-P13-ERR); the reported residual and
  termination reason say which. Brent's method is from the 1971 paper;
  its book chapter (Brent 1973, ch. 4) was not opened. The generator of the golden table of x* for problems 1, 2, 6, 8, 9, 10
  and 14 (table aps_roots, ROADMAP sub-step 5.1) is
  tools/vectors_gen/roots.py; it reproduces the registered closed-form
  roots to full precision (tools/tests/test_vectors_gen.py). The table
  is committed as tests/vectors/golden/aps_roots.csv (8 rows), pinned by
  ROOTS-GOLDEN-APS-ROOTS-ROWS in tests/vectors/roots-references.toml.
  Bisection (sub-step 5.2) is tested against every -ERR row in
  crates/ferro-fidelity-roots/tests/num012_num014_bisection.rs. TOMS 748
  (sub-step 5.3, find_root) is tested against every -ERR row and every
  -EVALS-TOMS748 row in
  crates/ferro-fidelity-roots/tests/num012_num014_toms748.rs; each run
  must meet a row's bound on its own, so the row's maximum is over the
  bisection and TOMS 748 runs until Brent lands. Brent (sub-step 5.4,
  the procedure zero of Brent 1971, with delta(x_hat) in place of its tol
  = 2 macheps |b| + t) is tested against every -ERR row and every
  -EVALS-BRENT row in
  crates/ferro-fidelity-roots/tests/num012_num014_brent.rs, with the same
  rows' tolerances, so each row's maximum is now over the bisection, Brent
  and TOMS 748 runs, and all its runs are checked against
  ROOTS-TERMINATION-MISMATCHES. The -ERR
  rows that name the safeguarded-Newton run (sub-step 5.5) also bound
  the Newton runs (NUM-013), tested in
  crates/ferro-fidelity-roots/tests/num013_num014_newton.rs. The f64 TOMS 748 counts
  are measured with the rows' tolerances (abs_tol = 1e-15, rel_tol = 2 x
  1.9073486328e-16), for which delta is the paper's tole and the width
  test its criterion (25). The two tiny-scale TOMS 748 and Brent runs end
  with an exact zero of the computed f (the first secant point is the
  number nearest 1/3, where 2^-700 (3x - 1) evaluates to 0); by
  maintainer decision of 2026-12-06 their rows were corrected post hoc to
  accept bracket width or exact zero (bounds unchanged), and every TOMS
  748 and Brent run is checked against ROOTS-TERMINATION-MISMATCHES.
```

### NUM-013 — Safeguarded Newton on a bracket

```yaml
id: NUM-013
title: "Safeguarded Newton keeps a bracket, falls back to bisection, and ends with a bracket at most 2 delta wide"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-roots SHALL provide a safeguarded Newton method, generic
  over Real, for a closure returning (f(x), f'(x)) on a bracket [a, b]
  with a sign change and an optional seed in it. It SHALL keep a bracket
  with a sign change of the computed f; SHALL replace the Newton step by
  a bisection whenever the Newton point is not finite or not strictly
  inside the bracket, the step is longer than half the step before last,
  or the bracket is wider than half its width 4 iterations earlier
  (every evaluation after the ends and the seed, closing evaluations
  included, counts as an iteration); and, when a
  Newton step is shorter than delta, SHALL evaluate f at delta from the
  iterate towards the far end so that the bracket can close to at most
  2 delta. It SHALL meet the error bounds of the rows of
  tests/vectors/root-finding.toml that name the safeguarded-Newton run.
acceptance: >-
  Double-double and f64 runs on APS problems 4, 5, 7, 11, 12 and 15
  (n = 30) and on the stress cases CUBIC-FACTORED and POLE meet the
  registered error bounds; ROOTS-DD-APS-P05-EVALS-NEWTON (at most 12
  evaluations from the seed 0.5) and ROOTS-DD-APS-P04N4-EVALS-NEWTON (at
  most 15 from the seed 1.25) hold; ROOTS-BOUND-NEWTON-EVALS
  (5(N + 2) + 4) holds for every run.
source: >-
  ADR-0009 (the safeguard is this repository's design; the step-length
  rule is Brent 1971's Section 3 rule, applied to Newton steps).
  Consumer requirement, issue #13 (consumer:ferroastro).
parent: NUM-012
related: [NUM-014, API-003]
notes: >-
  Newton without a bracket, Halley's and higher-order methods, and
  polishing of multiple roots are out of scope (ADR-0009). The derivative
  is the caller's; its error enters only the speed, never the bracket.
  Implemented as newton_bracketed (sub-step 5.5): one call of the closure
  returning (f, f') is one evaluation; the seed is evaluated after the
  ends (ignored when not finite or not strictly inside) and starts the
  first Newton step, later steps start from the best end; a zero, NaN or
  infinite f' is a bisection, not an error. Tests:
  crates/ferro-fidelity-roots/tests/num013_num014_newton.rs (the -ERR
  rows that name the Newton run, without a seed and, for the two
  -EVALS-NEWTON rows, from their seeds; ROOTS-BOUND-NEWTON-EVALS;
  ROOTS-TERMINATION-MISMATCHES) and api003_num014_newton_behaviour.rs
  (derivative cases, behaviour rows, property tests with lying
  derivatives that also check the 4-iteration window rule on the points
  evaluated). The vector file states f' for problems 4 and 5 and the
  stress rows only; for problems 7, 11, 12 and 15 the tests derive f'
  analytically. The seeded run of ROOTS-DD-APS-P05-EVALS-NEWTON ends with
  an exact zero after 7 evaluations; by maintainer decision of 2026-12-06
  that row was corrected post hoc to accept bracket width or exact zero
  (bounds unchanged), and the termination check covers it.
```

### NUM-014 — Termination is always reported; no silent iteration cap

```yaml
id: NUM-014
title: "Every solver reports why it stopped, the bracket and residual reached and the evaluations used, under a cap justified by its guaranteed bound"
status: draft
criticality: high
verification: test
statement: >-
  Every solver of ferro-fidelity-roots SHALL return, for every input, a
  result holding the estimate x_hat, its residual f(x_hat) as evaluated,
  the bracket reached with its end values, the number of evaluations
  used, the cap in force and one termination reason of: converged by
  bracket width, converged by residual, exact zero, iteration cap reached,
  invalid bracket, NaN encountered. The default cap SHALL be the solver's
  guaranteed bound (bisection N + 4, TOMS 748 4(N + 2) + 3, Brent
  2(N + 1)^2 + 2, safeguarded Newton 5(N + 2) + 4, with N =
  ceil(log2((b - a)/(2 delta_min))) computed from binary exponents), a
  caller may lower it, and reaching it SHALL be reported as iteration cap
  reached with the bracket reached, never as convergence. A run SHALL
  report converged by residual only when |f(x_hat)| <= f_tol with
  f_tol > 0 given by the caller.
acceptance: >-
  ROOTS-TERMINATION-MISMATCHES (no run ends with a reason other than the
  registered one); ROOTS-EVEN-ROOT-EVALS, ROOTS-EXACT-ENDPOINT-EVALS,
  ROOTS-NAN-ENDPOINT-EVALS, ROOTS-NAN-INTERIOR-BISECT-EVALS,
  ROOTS-CAP-BISECT-EVALS, ROOTS-CAP-BISECT-WIDTH and
  ROOTS-INVALID-INFINITE-ENDPOINT-EVALS exactly; the ROOTS-BOUND-*-EVALS
  rows; a property test that, for random caps below the default, every
  run either converges within the cap or reports iteration cap reached
  with evaluations equal to the cap and a bracket holding a sign change.
source: >-
  ROADMAP step 5 ("every solver returns the bracket or residual it
  reached and never silently hits an iteration cap"); APS 1995 Sections
  1, 4, 5 (TOMS 748 bound); Brent 1971 Sections 1-3 (bisection and
  Brent bounds); ADR-0009.
  Consumer requirement, issue #13 (consumer:ferroastro).
parent: null
related: [NUM-012, NUM-013, API-003]
notes: >-
  With the default cap, iteration cap reached is unreachable unless a
  guaranteed bound fails (the ROOTS-BOUND rows catch that). N is at most
  2046 for any finite bracket, so every default cap is finite. Brent's
  bound is loose (about 8.4 million evaluations at N = 2046); it is a
  backstop, not an expected count. N is computed as N_hat, the
  smallest n >= 0 with h_w (2^52 + 4) <= delta_w (2^52 - 4) 2^n, compared
  exactly on the integer significands and exponents of the leading
  binary64 words h_w of hi/2 - lo/2 and delta_w of delta_min (the slack
  covers their rounding), capped at 2046; so N <= N_hat <= N + 1. Tests:
  crates/ferro-fidelity-roots/tests/api003_num014_behaviour.rs
  (cap_estimate_never_falls_short_of_n, regression cases of review). Bisection's rows
  (ROOTS-BOUND-BISECT-EVALS, ROOTS-TERMINATION-MISMATCHES for its runs,
  the behaviour rows) and the property tests on random brackets and caps
  are in crates/ferro-fidelity-roots/tests/, with TOMS 748 and Brent
  counterparts (api003_num014_toms748_behaviour.rs,
  api003_num014_brent_behaviour.rs, api003_num014_newton_behaviour.rs;
  ROOTS-BOUND-TOMS748-EVALS, ROOTS-BOUND-BRENT-EVALS and
  ROOTS-BOUND-NEWTON-EVALS in num012_num014_toms748.rs,
  num012_num014_brent.rs and num013_num014_newton.rs).
```

### NUM-015 — Deterministic iterates on every target

```yaml
id: NUM-015
title: "Same inputs, same f and pinned commit give the same sequence of evaluation points and the same result bits on every supported target"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-roots SHALL follow the reproducibility rules of NUM-006
  (round-to-nearest-even only, no fast-math, no reassociation, FMA only
  where written, fixed evaluation order, no run-time CPU-feature
  dispatch, exact constants) and SHALL compute its cap from binary
  exponents, not from a platform logarithm. For the same inputs, the same
  deterministic f and the same pinned commit, every solver SHALL evaluate
  f at the same sequence of points and return a bit-identical result on
  every supported target, in f64 and double-double.
acceptance: >-
  A digest test (set ROOTS) runs every solver on the problems of
  tests/vectors/root-finding.toml in f64 and double-double, hashes the
  sequence of evaluation points and the result fields (SHA-256 of the
  bits, NaN canonicalised as in NUM-006) and compares with digest vectors
  pinned when the crate lands; the test passes natively on x86_64 Linux
  and in the digest (aarch64) job.
source: >-
  NUM-006 and ADR-0008 (reproducibility rules, extended to L2 here);
  ADR-0009.
  Consumer requirement, issue #13 (consumer:ferroastro).
parent: null
related: [NUM-006, NUM-012, NUM-014]
notes: >-
  Determinism of f itself is the caller's responsibility; a test closure
  that uses only + - x / and Real methods of the pinned crates is
  deterministic by NUM-006. The digest pins are regression pins, set when
  the crate lands, and change only through the golden-change route.
  Implemented by crates/ferro-fidelity-roots/tests/reproducibility_digest.rs
  (digest set ROOTS, ROADMAP sub-step 5.6): bisect, toms748, find_root,
  brent and newton_bracketed (unseeded and seeded at (2a + b)/3, with the
  analytic derivative where one is stated or derived and otherwise the
  chord slope of the input bracket) on every f64 and double-double case of
  the APS and stress rows of tests/vectors/root-finding.toml and on
  behaviour cases (even root, exact zero at an end, NaN at an end and
  inside, infinite end, reversed ends, a = b, a caller's cap, a residual
  tolerance, a loose absolute tolerance); per run the names, every
  evaluation point in order, their count and every RootResult field (the
  termination as a stable code) are hashed as little-endian words with
  SHA-256, NaN canonicalised and the sign of zero kept as in NUM-006. The
  vectors ROOTS-F64-REPRO-DIGEST and ROOTS-DD-REPRO-DIGEST
  (tests/vectors/reproducibility-digest.toml) are regression pins set
  before merge, identical on x86_64 Linux in debug and release, with
  -C target-cpu=native and with --no-default-features --features libm;
  the test runs in the digest (aarch64) job and in the rust job's digest
  step without std. The set is frozen: a solver or case added later gets
  a new set with new vectors.
```

### NUM-016 — Gauss–Legendre and Gauss–Kronrod nodes and weights

```yaml
id: NUM-016
title: "Gauss–Kronrod tables within 2^-106 of their references, and run-time Gauss–Legendre nodes and weights within the pre-registered bounds"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-quad SHALL provide the Gauss–Kronrod pairs G7K15, G10K21,
  G15K31, G20K41, G25K51 and G30K61 on [-1, 1] as committed tables (nodes
  in ascending order, their complements 1 - |x|, Kronrod and Gauss
  weights), each entry the normalised double-word pair nearest to a
  45-digit reference produced by a generator under tools/vectors_gen/
  merged before the tables (TST-006), and SHALL compute Gauss–Legendre
  nodes and weights for any n at run time, generic over Real, by
  Newton's method on P_n with the three-term recurrence, reporting any
  node whose Newton iteration did not meet its stopping test. Tables and
  run-time rules SHALL meet the bounds pre-registered in
  tests/vectors/quadrature.toml.
acceptance: >-
  QUAD-GK-TABLE-ROUNDING (every table entry within 2^-106 relative of the
  generator's 45-digit reference); QUAD-F64-GK-EXACTNESS and
  QUAD-DD-GK-EXACTNESS (each pair integrates x^k exactly up to degree
  3n + 1 (Kronrod) and 2n - 1 (Gauss) within (m + 4) EPSILON sum|w x^k|);
  QUAD-F64-GL-NODES-ERR, QUAD-DD-GL-NODES-ERR, QUAD-F64-GL-WEIGHTS-ERR and
  QUAD-DD-GL-WEIGHTS-ERR (run-time nodes and weights for n in {5, 10, 20,
  40, 64, 100, 128} against the reference table, and for n in {7, 10, 15,
  20, 25, 30} against the Gauss nodes of the Kronrod tables); the rule
  rows QUAD-*-POLY-GL*-ERR, QUAD-*-POLY-K*-ERR and QUAD-*-BJL0[1-4]-GL*-ERR.
source: >-
  Bailey, D. H., Jeyabalan, K. & Li, X. S. 2005, Experimental Mathematics
  14(3), 317-329, doi:10.1080/10586458.2005.10128931 (Section 3: Newton
  on P_n, the starting values, the derivative formula); Gonnet, P. 2010,
  arXiv:1003.4629 (Section 2.4: degrees of G_n and K_(2n+1)); ADR-0010.
  Consumer requirement, issue #21 (consumer:ferroastro).
parent: null
related: [NUM-017, NUM-018, TST-006, DEP-010]
notes: >-
  The Kronrod generator (ROADMAP sub-step 6.1) solves the orthogonality
  conditions of the Stieltjes polynomial exactly in rational arithmetic,
  refines its roots and those of P_n at 256 and 384 bits (same 45
  digits required), and solves the exactness conditions for the weights
  at both precisions; Kronrod 1965 and Laurie 1997 were not opened and
  their methods are not used. The run-time weight bound grows like n^2
  because a weight's sensitivity to its node does; the bounds are
  engineering targets calibrated on the binary64 part of the calibration
  model tools/quad_calibration.py (--gauss-legendre; ADR-0010).
  1 - x^2 is formed as (1 - x)(1 + x). The Newton stopping test is
  |dx| <= 2 EPSILON max(|x|, 1/8), then one more step, at most 100 steps
  (ADR-0010 corrected by maintainer decision of 2026-12-06: the purely
  relative test 2 EPSILON |x| first stated cannot be met by a node near
  0, whose correction stalls at the absolute rounding level; f64 n = 124
  reported such a node). No order converges short of it for n <= 1000
  (f64) and n <= 256 (double-double).
```

### NUM-017 — Adaptive Gauss–Kronrod driver

```yaml
id: NUM-017
title: "The globally adaptive Gauss–Kronrod driver meets the pre-registered error, estimate and evaluation bounds on the test suite"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-quad SHALL provide, generic over Real and tested in f64
  and double-double, a globally adaptive Gauss–Kronrod integrator that
  bisects the segment with the largest error estimate E = |K - G| + rho,
  rho = (m + 2) EPSILON hw sum|w_k f(x_k)| (no further scaling), until the
  Neumaier sum of the estimates is at most tau = abs' + rel' |I_hat| with
  abs' = max(abs, 2^-1022) and rel' = max(rel, 4 EPSILON), storing its
  segments in a caller-supplied slice (a max-heap with a total tie-break)
  or an internal array of 256 segments, as offsets from the nearer end of
  the original interval. On infinite intervals it SHALL use the map
  x = a + (1 - s)/s formed from the distance 1 - s. Each run SHALL meet
  the error, estimate and evaluation rows of tests/vectors/quadrature.toml
  that name the Gauss–Kronrod driver (GK, GKPLAIN, GK256).
acceptance: >-
  For every GK run of tests/vectors/quadrature.toml (Bailey, Jeyabalan &
  Li 2005 problems 1-14, APSIDAL1-3, PEAK, OSC, RUNGE, GAUSS2, DISC, in
  f64 with G7K15 and in double-double with G15K31, rel = 1e-12 and 1e-28,
  abs = 0): |I_hat - I| is at most the -ERR row's bound in units of tau;
  where an -EST row exists, |I_hat - I| <= E_hat; the evaluations are at
  most the -EVALS row; the termination is the one registered there
  (QUAD-TERMINATION-MISMATCHES); the plain-closure rows (GKPLAIN) end
  with interval resolution and an estimate covering the error; the
  capacity row QUAD-DD-APSIDAL1-GK256-EVALS ends with capacity exhausted
  after exactly 15841 evaluations.
source: >-
  Gonnet, P. 2010, arXiv:1003.4629 (Section 2.4: Piessens' estimate
  |G - K|, QUADPACK's scaling and why it is not used; Section 5);
  Bailey, Jeyabalan & Li 2005 (Section 6: test problems and the map
  s = 1/(t + 1)); ADR-0010.
  Consumer requirement, issue #21 (consumer:ferroastro).
parent: null
related: [NUM-016, NUM-019, NUM-020, API-004]
notes: >-
  For a black-box f no estimate is a bound; the rows register per case
  whether the estimate must cover the true error (not for DISC, where
  Gonnet 2010 reports false positives at discontinuities). The error
  bound B = 1 + R/tau has R = 64 EPSILON int|f| (f64) or 256 EPSILON
  int|f| (double-double) for f's own evaluation error. Evaluation targets
  are engineering targets calibrated on the model tools/quad_calibration.py
  (about twice its counts plus one rule application; each row records the
  model's SHA-256, command, count and termination, and
  tools/tests/test_quad_calibration.py checks the hash and re-runs a
  subset), not published counts. The internal default stays at 256
  segments (no_std and wasm32 stacks); double-double runs on
  endpoint-singular cases pass a caller-supplied slice of 1024 segments,
  and with 256 segments the two-sided inverse-square-root case exhausts
  the capacity (registered). The double-double OSC run is registered as
  roundoff limited (tau below the rounding floor at int|f|/|I| = 80).
  Measured with the implementation of ROADMAP 6.3 (2026-12-06): every
  GK, GKPLAIN and GK256 row passes in f64 and double-double, with the
  model's termination, evaluations and segment count on every run except
  QUAD-DD-APSIDAL1-GKPLAIN (11315 evaluations against the model's 11253:
  the model breaks the final tie between the two equal end segments by
  list order, the implementation by ADR-0010's total tie-break, lower end
  first, and the lower end can still be bisected once). ADR-0010 now states
  that order explicitly; with it the model gives 11315 evaluations and 183
  segments on that run and is unchanged on every other GK run (the model
  and the rows that pin its hash change together, in a golden-change PR).
  Applied on 2026-12-06: the model and the 201 rows that pin its hash were
  updated together; the target 22537 is kept.
```

### NUM-018 — Tanh–sinh with level refinement

```yaml
id: NUM-018
title: "Tanh–sinh quadrature with nested levels, complements from exp and a conservative level-difference estimate meets the pre-registered bounds"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-quad SHALL provide, generic over Real and tested in f64
  and double-double, tanh–sinh quadrature x = tanh((pi/2) sinh t) with
  nodes t = k 2^-m at level m (odd k only for m > 0), each node's
  complement 1 - |x| = 2q/(1 + q) and weight from q = exp(-pi sinh|t|),
  nodes used while q >= EPSILON^2, a Neumaier sum in the order center,
  right side outwards, left side outwards, and the estimate E_m =
  |S_m - S_(m-1)| + the outermost terms + 64 EPSILON h hw sum|terms|, with
  convergence allowed from level 3 and default maximum level 8 (f64) and
  10 (double-double). With a plain closure a node whose abscissa is not
  distinct from an end (f64: the binary64 a + d or b - d equals the end;
  double-double: the double-word end +- d formed by exact two_sum
  equals the end, tested as that equality, never as a threshold on d)
  SHALL end
  the sweep on that side, and a run that then does
  not converge SHALL report interval resolution when the outermost terms
  of a cut side alone exceed tau, and level limit otherwise. Each run SHALL meet the
  rows of tests/vectors/quadrature.toml that name tanh–sinh (TS, TSPLAIN).
acceptance: >-
  For every TS run: |I_hat - I| within the -ERR row (converged runs),
  |I_hat - I| <= E_hat where an -EST row exists, evaluations within the
  -EVALS row and the registered termination (converged on Bailey,
  Jeyabalan & Li 2005 problems 1-14, APSIDAL1-3 with distances, RUNGE and
  GAUSS2; level limit on PEAK, OSC and DISC; on the TSPLAIN rows
  interval resolution in f64 and level limit in double-double); QUAD-BOUND-TS-EVALS; the calibration model
  tools/quad_calibration.py reproduces the recorded counts
  (tools/tests/test_quad_calibration.py).
source: >-
  Bailey, Jeyabalan & Li 2005, Sections 3-5 (tanh–sinh, h = 2^-k levels,
  the complement 1 - x_j, the secondary epsilon, the estimate of Section
  5, which is not used for the reported estimate); Takahasi & Mori 1974
  (origin; not opened); ADR-0010.
  Consumer requirement, issue #21 (consumer:ferroastro).
parent: null
related: [NUM-019, NUM-020, API-004]
notes: >-
  Nodes are computed at run time from two exp calls each, not tabulated.
  Level counts per finite piece are 1 + 2 floor(t_max 2^m) with t_max =
  3.8268 (f64) and 4.5196 (double-double). The level-difference estimate
  overestimates the error of S_m for double-exponential convergence; it
  costs one level. Tanh–sinh is not adaptive in x: interior peaks and
  jumps end with level limit (and, for PEAK and DISC, an estimate that
  need not cover the error). Measured with the implementation of ROADMAP
  6.4 (2026-12-06): every TS and TSPLAIN row passes in f64 and
  double-double; largest |I_hat - I|/tau 3.3e-4 (f64) and 9.4e-4
  (double-double) on the converging runs, largest |I_hat - I|/E_hat 0.021
  on the runs with an -EST row; the termination, evaluations and level
  equal the calibration model's on all 48 runs and on the behaviour rows.
  The test integrand of BJL14 is written to return +0 where
  e^(-t) underflows: the double-double cos has no stated bound beyond
  |t| = 1e4 and returns NaN at t of about 1e37, which the outermost
  level-0 node on the ray reaches (the model's e^(-t) cos t is 0 there).
```

### NUM-019 — Quadrature termination is always reported; no silent budget

```yaml
id: NUM-019
title: "Every integrator reports the estimate, error estimate, evaluations, subintervals or level and why it stopped, under a budget justified by its guaranteed bound"
status: draft
criticality: high
verification: test
statement: >-
  Every integrator of ferro-fidelity-quad SHALL return, for every input, a
  result holding the value, the error estimate, the tolerance in force,
  the evaluations used, the evaluation budget in force, the segments or
  pieces in use, the last level completed, the last abscissa evaluated
  and one termination reason of: converged, evaluation budget, capacity
  exhausted, level limit, interval resolution, roundoff limited, NaN
  encountered, non-finite value, invalid input. It SHALL report converged
  only when the error estimate is at most tau. The default budget SHALL
  be the method's guaranteed bound (Gauss–Kronrod m(2C - 1) for m Kronrod
  nodes and capacity C; tanh–sinh the node count of the maximum level per
  piece); a step that would exceed a lower caller budget SHALL not be
  started and SHALL be reported as evaluation budget. A NaN or infinite
  value of f SHALL stop the run with NaN encountered or non-finite value
  and its abscissa; f SHALL never be evaluated at a finite end.
acceptance: >-
  QUAD-TERMINATION-MISMATCHES; QUAD-BOUND-GK-EVALS and QUAD-BOUND-TS-EVALS;
  the exact behaviour rows QUAD-*-NAN-*-EVALS, QUAD-*-INF-*-EVALS,
  QUAD-INVALID-NAN-END-EVALS, QUAD-EQUAL-ENDS-EVALS,
  QUAD-REVERSED-MISMATCHES, QUAD-DIVERGENT-CONVERGED-RUNS,
  QUAD-*-BUDGET-*-EVALS, QUAD-*-BLIND-BUMP-*-EVALS and
  QUAD-DD-APSIDAL1-GK256-EVALS; a property test that, for random budgets
  below the default, every run either converges within the budget or
  reports evaluation budget with evaluations at most the budget.
source: >-
  ADR-0010; ADR-0009 (the same rule for root finding); issue #21 ("an
  honest report of the estimate reached and why it stopped, never failing
  silently").
  Consumer requirement, issue #21 (consumer:ferroastro).
parent: null
related: [NUM-014, NUM-017, NUM-018, API-004]
notes: >-
  The blind-bump rows register a known false convergence (value 0,
  estimate 0, converged, true integral 2^-20 sqrt(2 pi)): converged means
  E_hat <= tau, never |I_hat - I| <= tau for a black-box f.
```

### NUM-020 — Deterministic quadrature on every target

```yaml
id: NUM-020
title: "Same inputs, same f and pinned commit give the same evaluation points and result bits on every supported target"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-quad SHALL follow the reproducibility rules of NUM-006
  (round-to-nearest-even only, no fast-math, no reassociation, FMA only
  where written, fixed evaluation and summation order, no run-time
  CPU-feature dispatch, constants as exact binary64 values or normalised
  double-word pairs). For the same inputs, the same deterministic f and
  the same pinned commit, every integrator and rule SHALL evaluate f at
  the same sequence of points and return a bit-identical result on every
  supported target, in f64 and double-double.
acceptance: >-
  A digest test (set QUAD) runs every integrator and rule on the cases of
  tests/vectors/quadrature.toml in f64 and double-double, hashes the
  evaluation points in order and every result field (SHA-256, NaN
  canonicalised and the sign of zero kept as in NUM-006) and compares with
  digest vectors pinned when the crate lands; it passes natively on
  x86_64 Linux and in the digest (aarch64) job.
source: >-
  NUM-006, NUM-015 and ADR-0008 (reproducibility rules); ADR-0010.
  Consumer requirement, issue #21 (consumer:ferroastro).
parent: null
related: [NUM-006, NUM-015, NUM-017, NUM-018]
notes: >-
  The heap's tie-break (piece, origin end, offset) and the recomputed
  Neumaier sums make the order of segment processing a function of the
  computed values only. The digest pins are regression pins set when the
  crate lands (ROADMAP sub-step 6.6).
  Implemented by crates/ferro-fidelity-quad/tests/reproducibility_digest.rs
  (digest set QUAD, ROADMAP sub-step 6.6): gauss_legendre_nodes (n = 1, 2,
  5, 20, 64 and a buffer one short), gauss_legendre_rule (n = 5, 20) and
  gauss_kronrod_rule (every pair) on fixed-rule cases (finite, rays,
  (-inf, inf), plain and point closures, reversed, equal and NaN ends);
  integrate and integrate_with_workspace (1024 segments) and tanh_sinh,
  with plain and point closures, on every case of the GK and TS rows of
  tests/vectors/quadrature.toml with the rows' tolerance, and on behaviour
  cases (rays, reversed, equal and NaN ends, NaN and +inf from f, the
  default options, caller budgets, the pair G30K61, a 4-segment workspace,
  a maximum level of 2), so that in each backend the runs end with all
  nine termination reasons. Per run the name, every point passed to f in
  order (the abscissa and, for a point closure, both distances), their
  count and every result field (NodeReport, RuleSum and the Gauss value,
  every QuadResult field with the termination as a stable code, and the
  segments in use of a caller workspace) are hashed as little-endian
  words with SHA-256, NaN canonicalised and the sign of zero kept as in
  NUM-006. The vectors QUAD-F64-REPRO-DIGEST and QUAD-DD-REPRO-DIGEST
  (tests/vectors/reproducibility-digest.toml) are regression pins set
  before merge, identical on x86_64 Linux in debug and release, with
  -C target-cpu=native and with --no-default-features --features libm;
  they must also hold in the digest (aarch64) job, which runs the test,
  as does the rust job's digest step without std. The inputs avoid the
  open double-double defects whose fixes would otherwise move the frozen
  set: no value passes through the double-double reciprocal or division
  of +0 and nothing comes near +-MAX (issue #26; the test asserts that f
  is finite outside the NaN and +inf runs), and no sin or cos is taken
  beyond |x| = 1e4 (issue #28). The set is frozen: a rule, integrator or
  case added later gets a new set with new vectors.
```

### NUM-021 — Weighted linear least squares by Householder QR with column pivoting

```yaml
id: NUM-021
title: "Least-squares solutions by column-pivoted Householder QR on the equilibrated design, with diagonal weights or a full observation covariance, meet the pre-registered backward and forward error rows"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-lsq SHALL solve min ||W^(1/2)(b - Ax)||_2 for a real m x n
  design, generic over Real and tested in f64 and double-double, by
  Householder QR with column pivoting (column norms recomputed at every
  step, lowest index on ties) on the design with every column scaled
  exactly by a power of two to a 2-norm in [3/4, 3/2), with
  diagonal weights applied as row scaling by sqrt(w_i) and the rows
  sorted by decreasing infinity-norm (stable on the original index), or
  with a full symmetric positive definite observation covariance V applied
  by whitening with its Cholesky factor. It SHALL return the raw
  residuals b - A x_hat computed from the original data for every row
  (rows of weight 0 included, as prediction residuals), the weighted sum
  of squares over the rows of positive weight, the rows used and the
  degrees of freedom, and SHALL meet the error rows of
  tests/vectors/least-squares.toml, whose units are gamma_(N_T) (backward
  error) and eps_T = sqrt(n) gamma_(N_T) with N_T = n(5m + 32) + 2, m the
  rows in the factorization (the constant derived in ADR-0011, Appendix
  A, for the algorithm as specified there), the Wedin bound W_x with
  eps = eps_T and kappa_2 of the equilibrated design (forward error) and
  U_r = (2 + 2 kappa_2) eps_T ||b|| + eps_T ||A_s|| ||x_s|| +
  gamma_(n+1)(||b|| + sqrt(n) ||A_s|| ||x_s||) (residual), with
  gamma_k = k u/(1 - k u), u = 2^-53 (f64) and u = 10 * 2^-106
  (double-double). Accuracy rows SHALL compare with the exact solution of
  the rounded data the solver receives, never with that of decimal data.
acceptance: >-
  For every full-rank row of the WELL, GRADED, TRENDHARM, GLS and NIST
  families of tests/vectors/least-squares.toml in f64 and double-double:
  the -BWD rows (normwise backward error of the equilibrated problem,
  Walden-Karlson-Sun with theta = 1, relative to ||[A_s, b]||_F, at most 1
  in units of gamma_(N_T), for m <= 128), the -FWD rows (at most 1 in
  units of W_x) and the -RES rows (at most 1 in units of U_r), these two
  registered only where the oracle's exact kappa_2(A_s) eps_T < 1 (W_x
  and U_r are defined and Wedin's theorem applies only then; full rank
  does not imply it), any other row registering status and rank only;
  the NIST
  estimate rows of Norris, Pontius, NoInt1, NoInt2, Filip, Longley and
  Wampler1-5 (f64 Filip FullRank with rank 11, N_T = 4864, eps_T =
  1.8e-12, its -FWD unit W_x about 3.2e-2; the
  double-double rows within 5e-15 |v_NIST| + U_v + Delta_v of the
  certificate, Delta_v the data-rounding shift computed by the
  generator); the TRENDHARM rows at m = 512 and m = 12500, n = 31; the
  GLS rows with eps_T replaced by eps_G = eps_T + sqrt(n) eps_W in the
  -BWD unit, in W_x and in the ||A_s|| ||x_s|| terms of U_r, and by
  eps_T + eps_W in its eps ||b|| terms, eps_W = sqrt(m/2) m gamma_(m+1)
  kappa_2(V) + gamma_m cond_2(R_V^T) (the derived columnwise whitening
  term of ADR-0011; eps_W = 3.3e-7 and eps_G = 6.5e-7 for rho = 0.999,
  m = 64, n = 4, in f64); the
  -OPS rows (operations counted by a test-only counting backend at most
  1.25 F + 64(m + n^2), F the formula of ADR-0011 including the divisions
  of the norm pass).
source: >-
  ADR-0011, Appendix A (the backward error and its constant, derived from
  the arithmetic model); Higham, N. J. 2002, Accuracy and Stability of
  Numerical Algorithms, 2nd ed., SIAM, doi:10.1137/1.9780898718027 (Thm
  20.1, Wedin's perturbation bound, cited; Thms 19.4 and 20.3 as pointers
  only; section 19.4 row sorting after Powell & Reid 1969 and Cox & Higham
  1998; all Higham numbers to be verified against the 2nd edition);
  Businger & Golub 1965, doi:10.1007/BF01436084; van der Sluis 1969,
  doi:10.1007/BF02165096; NIST StRD linear least squares regression data
  sets (public domain); ADR-0011.
  Consumer requirement, issue #32 (consumer:ferroastro).
parent: null
related: [NUM-022, NUM-023, NUM-024, NUM-026, API-005, TST-006]
notes: >-
  Maintainer decision DP-2 (Q2b, relayed 2026-12-06): no c = 1 in
  Higham's gamma-tilde; ADR-0011 Appendix A derives gamma_(5L+31) per
  reflector application and N_T = n(5m + 32) + 2 for the solve (Higham's
  gamma-tilde_mn with c = 5 + (32n + 2)/(mn)), under no underflow or
  overflow and N_T u < 1; the solver sets eps_T = +inf when N_T u > 1/2.
  The -BWD rows are proved bounds (rigorous); the -FWD and -RES rows are
  proved bounds (rigorous) resting also on Wedin's theorem as cited; the
  GLS rows stay first-order engineering targets (eps_W). At n = 31, eps_T
  is 8.0e-10 (f64) and 8.8e-25 (double-double) at m = 8300, 1.2e-9 and
  1.3e-24 at m = 12500. The double-double u covers the proved operation
  bounds of tests/vectors/real-backends.toml (largest: division, 9.8 *
  2^-106). The stiff-weight rows of GRADED use the same normwise units,
  proved for either row order where kappa_2(A_s) eps_T < 1 (otherwise
  status and rank only); no row-wise bound is registered (the
  row-wise bound of Cox & Higham involves a growth factor that is
  exponential in n in the worst case). The values are produced by the
  generator of ROADMAP 7.1 and registered in 7.2, before any
  implementation.
```

### NUM-022 — Numerical rank, condition estimate and status are always reported

```yaml
id: NUM-022
title: "Every least-squares solve reports its numerical rank, the columns set aside, a condition estimate and a status; rank deficiency and ill-conditioning are never silent"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-lsq SHALL accept pivot k of the equilibrated factor only
  when |r_kk| > tau_r |r_11|, with tau_r = max(m, n) EPSILON by default
  (caller-settable; NaN or negative replaced by the default), set the
  remaining columns aside (coefficient 0, covariance NaN, indices at the
  tail of the reported pivot order), estimate kappa_1 of the accepted
  triangular factor by Hager's method in Higham's form (at most 5
  iterations plus Higham's alternative vector), and report one status of:
  full rank (rank n and kappa_hat eps_T < 1/2), ill-conditioned (rank n
  and kappa_hat eps_T >= 1/2), rank deficient (rank < n, including fewer
  used rows than columns), covariance not positive definite, non-finite
  input (any NaN or infinity in A, b, a weight or V), invalid input,
  workspace too small, overflow (a non-finite intermediate or output from
  finite inputs). For the last five, every
  requested output SHALL be NaN and the rank 0.
acceptance: >-
  LSQ-STATUS-MISMATCHES = 0 over every row of
  tests/vectors/least-squares.toml in f64 and double-double; the rank
  rows of RANKDEF (exact ranks from rational arithmetic) and NEARRANK;
  the KAHAN rows (rank reported n, status ill-conditioned: the registered
  known limitation of column pivoting); the -COND rows (kappa_hat /
  kappa_1 within the registered target [1/10, 1 + 2 n gamma_n]); the
  exact behaviour rows (NaN and infinity in A, b, weights and V, zero
  dimensions, wrong lengths, a negative weight, a workspace one short, an
  all-zero design, m < n).
source: >-
  Higham 2002, section 15.3; Hager 1984, doi:10.1137/0905023; Higham
  1988, doi:10.1145/50063.214386; Kahan 1966, doi:10.4153/CMB-1966-083-2;
  Drmac & Bujanovic 2008, doi:10.1145/1377612.1377616; ADR-0011.
  Consumer requirement, issue #32 (consumer:ferroastro).
parent: null
related: [NUM-021, NUM-023, API-005]
notes: >-
  The default tau_r is the SVD-rank convention applied to the
  equilibrated pivots; in f64 it is 1.6e-15 at m = 7, 1.8e-14 at m = 80
  and 1.8e-12 at m = 8300, so it is close to the consumer's present fixed
  1e-12 only for m of about 4500-8300 (ADR-0011, maintainer decision
  DP-1, Q1a, relayed 2026-12-06). A rank-deficient solve returns the
  basic solution (DP-4, Q4a); the minimum-norm solution is deferred. With
  eps_T of ADR-0011 Appendix A the ill-conditioned boundary
  1/(2 eps_T) is 6.3e8 at m = 8300 and 4.2e8 at m = 12500 (n = 31, f64). The condition estimate is a lower
  estimate of kappa_1 in exact arithmetic and a proxy, not a bound, for
  the kappa_2 of the forward-error theorem.
```

### NUM-023 — Parameter covariance

```yaml
id: NUM-023
title: "The unscaled parameter covariance (A^T W A)^-1 and the residual variance are returned within the pre-registered rows"
status: draft
criticality: high
verification: test
statement: >-
  When requested, ferro-fidelity-lsq SHALL write the full unscaled
  covariance C = (A^T W A)^-1 = P D (R_s^T R_s)^-1 D P^T, formed from the
  triangular inverse of the equilibrated factor, into a caller n x n slice
  (both triangles; rows and columns of set-aside columns NaN), and SHALL
  report the residual variance s^2 = rss/(rows used - rank) (NaN when that
  is 0), leaving the choice between C and s^2 C to the caller.
acceptance: >-
  The -COV rows of tests/vectors/least-squares.toml (relative 2-norm error
  of D^-1 C D^-1 at most 1 in units of W_C = (2 + 2n) kappa_2^2 eps_T,
  eps_T of NUM-021; a first-order engineering target) in
  f64 and double-double; the -SIGMA rows (engineering targets: first
  order, built on W_C and a linearisation of sqrt(C_jj), not a proved
  bound): max_j |sigma_hat_j - sigma_j| /
  U_sigma,j <= 1 with sigma_j = s sqrt(C_jj) and the absolute unit
  U_sigma,j = sqrt(C_jj) (U_s + s_hat W_C ||C_s|| / (2 C_s,jj)),
  U_s = U_r/sqrt(dof) + gamma_(m+2) s_hat, which holds for s = 0
  (Wampler1, Wampler2); the double-double NIST standard deviations and
  residual standard deviation within 5e-15 |v_NIST| + U + Delta of the
  certificate (5e-15 term 0 for a certified 0); Wampler1 gives s^2 = 0
  with 15 degrees of freedom.
source: >-
  Higham 2002, section 14.2 and Thm 8.5; NIST StRD certified values;
  ADR-0011.
  Consumer requirement, issue #32 (consumer:ferroastro).
parent: null
related: [NUM-021, NUM-022, API-005]
notes: >-
  W_C is a first-order engineering bound (ADR-0011). The consumer uses
  today one diagonal entry times s^2; the full matrix is asked for the
  correlations between parameters.
```

### NUM-024 — Cholesky with a failure report

```yaml
id: NUM-024
title: "Cholesky factorization and solve of a symmetric positive definite matrix meet Higham's componentwise bounds and report the breakdown column"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-lsq SHALL factor a symmetric n x n matrix (upper
  triangle read, column-major) as R^T R in place, generic over Real, every
  inner product in increasing index order, stopping at the first pivot
  d_j that is not positive and finite and reporting j and d_j; SHALL solve
  A x = b by the two triangular substitutions; SHALL report a Hager-
  Higham estimate of kappa_1(A); and SHALL report workspace too small,
  invalid input, non-finite input or overflow (a non-finite solution)
  instead of a factored or solved result. A completed factorization SHALL satisfy
  |R_hat^T R_hat - A| <= gamma_(n+1) |R_hat^T||R_hat| and a solve
  |b - A x_hat| <= gamma_(3n+1) |R_hat^T||R_hat||x_hat| componentwise,
  with gamma_k as in NUM-021; a matrix with lambda_min(D^-1 A D^-1) >
  n gamma_(n+1)/(1 - gamma_(n+1)), D = diag(a_ii)^(1/2), SHALL factor.
acceptance: >-
  The -CHOL-BWD and -CHOL-SOLVE rows of tests/vectors/least-squares.toml
  (proved bounds, at most 1 in units of gamma_(n+1) and gamma_(3n+1)) on
  the Pascal (exact integer factors), Hilbert and WELL-type SPD families
  in f64 and double-double; the success-condition rows; the breakdown rows
  (indefinite integer matrices with the exact breakdown column, a zero
  pivot, NaN and infinity) with their registered column; the -COND rows
  of the CHOL family.
source: >-
  Higham 2002, Thms 10.3, 10.4 and 10.7 (after Demmel 1989); ADR-0011.
  Consumer requirement, issue #32 (consumer:ferroastro).
parent: null
related: [NUM-021, NUM-022, API-005]
notes: >-
  The theorem numbers are those of the second edition as cited; ADR-0011
  records that they are checked against the book before acceptance.
  Whitening of a full observation covariance (NUM-021) uses this
  factorization.
```

### NUM-025 — Small symmetric eigen-solver by cyclic Jacobi

```yaml
id: NUM-025
title: "Eigenvalues and eigenvectors of a symmetric matrix of order at most 64 by cyclic Jacobi, relatively accurate on positive definite matrices within Demmel and Veselic's bound"
status: draft
criticality: medium
verification: test
statement: >-
  ferro-fidelity-lsq SHALL compute the eigenvalues (ascending, stable
  sort) and optionally the eigenvectors of a symmetric n x n matrix,
  n <= 64, generic over Real, by cyclic two-sided Jacobi by rows with
  Rutishauser's rotation (t = sign(zeta)/(|zeta| + sqrt(1 + zeta^2)) for
  |zeta| <= 2^500, t = 1/(2 zeta) above; no hypot) and the
  stopping test |h_ij| <= EPSILON sqrt|h_ii| sqrt|h_jj|, converging when a
  sweep skips every pair, with a default cap of 50 sweeps, reporting the
  sweeps, the rotations and the final off-diagonal measure, and reporting
  sweep limit, non-finite input, invalid input, dimension too large or
  overflow instead of a converged result.
acceptance: >-
  The -EIG-REL rows of tests/vectors/least-squares.toml on positive
  definite matrices (graded H = DAD, D over 1e+-10; Hilbert; 1-2-1
  tridiagonal) at most 1 in units of (u M (182 sqrt(2n - 4) + 104) +
  n EPSILON) 8 kappa(A_0), M the rotations reported; the -EIG-VEC rows
  (Demmel-Veselic Thm 3.11 with 8 kappa(A_0)); the engineering rows
  -EIG-ABS, -EIG-ORTH and -EIG-RESID (units S n u, S the sweeps) on every
  EIG matrix including indefinite ones; the -SWEEPS rows; the behaviour
  rows (n = 65, a cap of 1, NaN, a diagonal matrix with zero rotations,
  n = 1).
source: >-
  Demmel, J. & Veselic, K. 1992, SIAM J. Matrix Anal. Appl. 13(4),
  1204-1245, doi:10.1137/0613074 (Algorithm 3.1, Thm 3.2, Cor. 3.4,
  Thm 3.11); Rutishauser 1966, doi:10.1007/BF02165223; ADR-0011.
  Consumer requirement, issue #32 (consumer:ferroastro).
parent: null
related: [NUM-023, API-005]
notes: >-
  The order cap n <= 64 (DimensionTooLarge above) is maintainer decision
  DP-3 (Q3a, relayed 2026-12-06). Cor. 3.4 has max over the iterates of kappa(A_m) in place of
  8 kappa(A_0); the factor 8 is empirical (Demmel and Veselic observed at
  most 1.82 in random tests, and isolated examples near 8 are reported),
  so the rows say so. The bound is first order in u.
```

### NUM-026 — Deterministic least squares on every target

```yaml
id: NUM-026
title: "Same inputs and pinned commit give bit-identical outputs and result fields of every ferro-fidelity-lsq entry point on every supported target"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-lsq SHALL follow the reproducibility rules of NUM-006
  (round-to-nearest-even only, no fast-math, no reassociation, FMA only
  where written, fixed summation order, no run-time CPU-feature dispatch,
  constants as exact binary64 values or normalised double-word pairs), with
  every tie (pivot, row sort, eigenvalue sort, estimator index) broken by
  the lowest original index, so that for the same inputs and pinned commit
  every output and result field is bit-identical on every supported
  target, in f64 and double-double.
acceptance: >-
  A digest test (set LSQ, ROADMAP 7.7) runs every entry point on the cases
  of tests/vectors/least-squares.toml and the behaviour cases in f64 and
  double-double, hashes every output slice and result field (SHA-256, NaN
  canonicalised and the sign of zero kept as in NUM-006) and compares with
  digest vectors pinned when the set lands; it passes natively on x86_64
  Linux and in the digest (aarch64) job.
source: >-
  NUM-006, NUM-015, NUM-020; ADR-0011.
  Consumer requirement, issue #32 (consumer:ferroastro).
parent: null
related: [NUM-006, NUM-021, NUM-024, NUM-025]
notes: >-
  The digest pins are regression pins set when the set lands. Implemented
  in ROADMAP 7.7 by crates/ferro-fidelity-lsq/tests/reproducibility_digest.rs
  (digest set LSQ): every entry point (cholesky, cholesky_solve,
  solve_least_squares, symmetric_eigen, the workspace-size functions and
  the rank-tolerance options) on every problem of the committed golden
  tables whose inputs are committed (a frozen list of names in the test)
  and on behaviour cases that give every status (double-double: every
  status except Overflow, issue #26), hashing every output slice, every
  result field and the workspace contents the solver documents on return;
  vectors LSQ-F64-REPRO-DIGEST, LSQ-DD-REPRO-DIGEST and their run counts
  in tests/vectors/reproducibility-digest.toml,
  regression pins set on the branch that adds the test, identical in
  debug and release, with -C target-cpu=native and with both feature
  sets. Run by the digest (aarch64) job and by the rust job's digest step
  without std (NUM-006 notes). The overflow and near-threshold cases (every
  Overflow status, the Jacobi inputs of the review of PR #67) run in f64
  only, so that the double-double runs stay within the backend's stated
  range and away from the open defects of issue #26.
```

### NUM-027 — Fixed-point rounding modes defined exactly against rational arithmetic

```yaml
id: NUM-027
title: "Every rounded fixed-point result is R(t) of its exact rational value t, for the four modes of ADR-0007, rounded once"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-fixed SHALL provide the rounding modes toward negative
  infinity (Floor), toward zero (TowardZero), to nearest with ties to even
  (HalfEven) and to nearest with ties away from zero (HalfAwayFromZero),
  each defined for an exact rational t (the exact result in LSBs of the
  target format) through q0 = floor(t) and rho = t - q0: Floor gives q0;
  TowardZero gives q0 + 1 when t < 0 and rho != 0, else q0; HalfEven and
  HalfAwayFromZero give q0 when rho < 1/2 and q0 + 1 when rho > 1/2, and on
  a tie the even integer or the one away from zero. Multiplication,
  division, requantization between any two formats, rounding to an
  integer and conversion from binary64 SHALL each form the exact result
  and round it once, so that the error before any overflow handling is in
  (-1, 0] LSB (Floor), of magnitude below 1 LSB and of sign opposite to t
  (TowardZero), and at most 1/2 LSB (both nearest modes). Formats use the
  Q notation of ADR-0007, I counting the sign bit of a signed format: for
  example Q15 = Fixed<1, 15> has W = 16 bits, raw integers -32768 to
  32767, MIN = -1, MAX = 1 - 2^-15 and one LSB (EPSILON) = 2^-15, and a
  product rounded to Q15 has an error of at most 2^-16 under HalfEven.
acceptance: >-
  FIXED-EXHAUSTIVE-MISMATCHES = 0: the kernels against an independent
  rational reference over every signed (I >= 1) and unsigned Q format of
  total width W <= 8 (in the CI step "fixed-point exhaustive (release)";
  W <= 5 in the default suite), every split of W, all operand pairs, all
  four modes; mul,
  div, from binary64 on a grid of quarter LSBs, requantization between
  every pair of such formats); FIXED-TYPED-MISMATCHES = 0 for the typed
  API on every format with W <= 4 and the listed formats of 8 bits;
  FIXED-WIDE-PROPTEST-MISMATCHES = 0 on the listed formats of 16 to 64
  bits; FIXED-GOLDEN-MISMATCHES = 0 over
  tests/vectors/golden/fixed_point.csv; the maximum errors of the
  exhaustive sweep within FIXED-FLOOR-ERR, FIXED-TRUNC-ERR,
  FIXED-HALF-EVEN-ERR and FIXED-HALF-AWAY-ERR, with the strict
  inequalities and signs of the statement asserted; FIXED-F64-SUBNORMAL.
source: >-
  ADR-0007 and its 2026-12-12 amendment (proposed); the rounding-direction
  attributes roundTowardNegative, roundTowardZero, roundTiesToEven and
  roundTiesToAway of IEEE Std 754-2019, section 4.3, applied to the
  fixed-point grid; ROADMAP step 2.
parent: null
related: [NUM-028, NUM-029, API-006]
notes: >-
  No issue is cited: the crate is ROADMAP step 2 and ADR-0007, planned by
  the charter (ADR-0001), not an L1/L2 growth on demand. The
  error bounds are consequences of the definitions (exact), not
  engineering targets.
```

### NUM-028 — Explicit overflow behaviour and exact fixed-point operations

```yaml
id: NUM-028
title: "Fixed-point add, sub, neg, mul, div, requantize and integer conversion come in checked, saturating and wrapping forms; add, sub, neg and widening multiply are exact"
status: draft
criticality: high
verification: test
statement: >-
  For every operation that can leave its format, ferro-fidelity-fixed
  SHALL provide distinct methods: checked (None when the rounded exact
  result is out of range), saturating (the rounded result clamped to the
  format's range) and, for every operation except division, wrapping (the
  integer congruent to the rounded result modulo 2^W, in the format's
  range). Division SHALL have no wrapping form. Addition, subtraction,
  negation and conversion from an integer SHALL be exact when in range,
  and the widening multiply SHALL return the exact product of any two
  formats (magnitude below 2^128, fractional bits the sum of the factors').
  No operation SHALL panic or allocate. Division by zero SHALL give None
  (checked) and, under saturation, the registered convention: MAX for a
  positive dividend, MIN for a negative one, zero for 0/0.
acceptance: >-
  The checked, saturating and wrapping results equal the reference's in
  every case counted by FIXED-EXHAUSTIVE-MISMATCHES,
  FIXED-TYPED-MISMATCHES, FIXED-WIDE-PROPTEST-MISMATCHES and
  FIXED-GOLDEN-MISMATCHES; FIXED-EXACT-OPS-ERR (0 LSB) for add, sub, neg,
  integer conversion and the widening multiply; the division-by-zero
  convention on every format of the sweeps and in the rows
  FIXED-SATDIV-POS-BY-ZERO, FIXED-SATDIV-NEG-BY-ZERO and
  FIXED-SATDIV-ZERO-BY-ZERO (deviation 0 LSB, checked None).
source: >-
  ADR-0007 and its 2026-12-12 amendment (proposed); ROADMAP step 2.
parent: null
related: [NUM-027, API-006]
notes: >-
  The saturating division-by-zero convention is a registered design
  choice (maintainer decision on the ADR-0007 amendment), not mathematics.
  There is no wrapping division: a quotient by zero has no natural value
  modulo 2^W, and Rust's integer division panics there, which this crate
  may not.
```

### NUM-029 — Explicit conversions between fixed point and binary64

```yaml
id: NUM-029
title: "Fixed-point to binary64 and binary64 to fixed-point conversions round once with a stated mode"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-fixed SHALL convert a fixed-point value (and an exact
  widening product) to binary64 by rounding its exact value once with a
  caller-given rounding mode of NUM-027 applied to the binary64 grid
  (exact whenever the value has at most 53 significant bits, in particular
  for W <= 53), and SHALL convert a binary64 number to a format by rounding
  its exact value once with a caller-given mode, in a checked form (None
  for NaN, an infinity or an out-of-range result) and a saturating form.
  The saturating form SHALL first round the exact value with the
  caller-chosen mode and only then apply the special-value and clamping
  rule of Rust's float-to-integer `as` cast (NaN to zero, +infinity to
  MAX, -infinity to MIN, an out-of-range rounded value to the nearer end);
  it does not adopt that cast's truncation. There SHALL be
  no wrapping conversion from binary64. No conversion SHALL be implicit.
acceptance: >-
  FIXED-TO-F64-EXACT-ERR (0 ulp) for every value of every format with
  W <= 8 and of the listed wide formats with W <= 53;
  FIXED-TO-F64-NEAREST-ERR (at most 1/2 ulp) and FIXED-TO-F64-DIRECTED-ERR
  (below 1 ulp, on the correct side) for the wide formats and products, with
  the result checked exactly to be the neighbour the mode selects; the
  conversions from binary64 within the mismatch counts of NUM-027; the
  rows FIXED-SATF64-NAN, FIXED-SATF64-POS-INF, FIXED-SATF64-NEG-INF,
  FIXED-F64-SIGNED-ZERO and FIXED-F64-SUBNORMAL (deviation 0 LSB, the
  checked form None where the row says so).
source: >-
  ADR-0007 and its 2026-12-12 amendment (proposed); IEEE Std 754-2019,
  section 4.3 (rounding-direction attributes) and section 3.4 (binary64
  encoding); The Rust Reference, "Type cast expressions", numeric cast
  from a float to an integer (its special-value and clamping rule only;
  the rounding is the caller's mode).
parent: null
related: [NUM-027, API-006]
notes: >-
  Every non-zero value of every format, and every non-zero widening
  product, lies in the normal range of binary64, so no subnormal or
  overflow case arises in the conversion to binary64.
```

### NUM-030 — Embedded Runge–Kutta pairs with error control

```yaml
id: NUM-030
title: "DOPRI5 5(4) and DOP853 8(5,3) for y' = f(t, y), generic over Real, with the HNW I scaled RMS error norm and step-size controller"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-ode SHALL integrate explicit initial-value problems
  y' = f(t, y), y in R^n, forward or backward in t, with the embedded
  Runge–Kutta pairs DOPRI5 (Dormand–Prince 5(4)) and DOP853 (8th order with
  the 8(5,3) error estimator), generic over Real. Steps SHALL be accepted
  when the scaled RMS error norm with scalar or per-component absolute and
  relative tolerances is at most 1, and chosen by the step-size controller
  defined in ADR-0012 with its per-method exponent (DOPRI5 err^(-1/5);
  DOP853 err^(-1/8) on its combined 5th/3rd-order estimate), evaluated in
  f64 for every backend. The formulas, exponents and constants SHALL be the
  ones registered with provenance in the vector file; the literature they
  are attributed to is confirmed at registration, and the requirement does
  not rest on an unchecked citation; the initial step SHALL
  be the caller's or HNW I's starting-step algorithm; the last step SHALL
  land on t_end exactly. Every run SHALL end with a reported termination
  (reached, terminal event, step budget, rejection limit, step-size
  underflow, rhs failure, NaN, non-finite value, invalid input) and never
  panic. The coefficients SHALL be computed or refined in at least 50-digit
  arithmetic (the 30-digit published decimals hold only to about 1e-30,
  short of double-double) and verified, before they are committed, by the
  Butcher order conditions of the main and embedded weights and the
  row-sum conditions in at least 50-digit arithmetic.
acceptance: >-
  Against rows pre-registered in tests/vectors/ode.toml before any Rust:
  (a) order-condition residuals below the registered bound (generator,
  TST-006); (b) observed global order 5 and 8 in fixed-step mode on the
  harmonic oscillator within the registered window; (c) for every
  registered problem (the nonlinear problems LORENZ, BRUSSEL and RIGID
  with mpmath odefun references, stated by their own literature and not
  as Hairer, Nørsett & Wanner's published problems; linear
  systems with closed-form exp(At), scalar closed forms) and tolerance, the
  global error at t_end within the registered factor of the tolerance, the
  log-log slope of error against tolerance in the registered band, and the
  registered termination, in f64 and double-double; (d) the behaviour rows
  with their exact terminations. All windows, factors and bands are TO BE
  MEASURED on the calibration model and registered; none is stated here.
source: >-
  ADR-0012; ADR-0001 amendment 2026-12-13 (founder decision); Dormand &
  Prince 1980, J. Comput. Appl. Math. 6, 19–26; Prince & Dormand 1981,
  J. Comput. Appl. Math. 7, 67–75; Hairer, Nørsett & Wanner 1993, Solving
  ODEs I, 2nd ed., §II.4 and §II.10. Consumer: FerroAstro ADR-0020 and its
  NUM-026 (FerroAstro PR #84; M5).
parent: null
related: [NUM-006, NUM-031, NUM-032, NUM-033]
notes: >-
  New 2026-12-13 (ROADMAP step 10). The DOP853 table is transcribed from
  SciPy's BSD-3 table of Hairer's coefficients and verified independently,
  as FerroAstro's tools/abm_dp8.py does for its start-up copy, which then
  moves here (bit-identical on FerroAstro's side). HNW section numbers
  other than §II.10 and the problem list are to be confirmed against the
  book at registration, as are the section and equation of the two
  controller exponents (the -1/8 of DOP853 corrects a draft that used the
  lower member's order plus one, review of FerroAstro #84, 2026-12-13). Deferred methods (Gragg–Bulirsch–Stoer,
  variable-order Adams, stiff BDF/LSODA, PI control) get their own
  requirements when filed. Registered 2026-12-18 (ROADMAP 10.2) in
  tests/vectors/ode.toml: the controller and starting-step constants with
  provenance (ODE-CTRL-*, ODE-START-*; beta = 0), the coefficient rows
  (ODE-COEF-*), the references (ODE-REF-*) and the calibrated windows,
  factors, bands and behaviour rows. Until the crate exists (10.3) the
  tests citing this requirement test the generator and its calibration
  model, not ferro-fidelity-ode.
```

### NUM-031 — Dense output and switching-function events

```yaml
id: NUM-031
title: "Continuous extensions of order 4 (DOPRI5) and 7 (DOP853) and event location on caller switching functions g(t, y)"
status: draft
criticality: high
verification: test
statement: >-
  When dense output is requested, ferro-fidelity-ode SHALL provide each
  accepted step's published continuous extension (DOPRI5 order 4, DOP853
  order 7 with its extra stages), covering the sensitivities of NUM-032
  when they are integrated, and SHALL serve requested output times from
  it without shortening a step. It SHALL locate the roots of caller
  switching functions g(t, y) on the interpolant with ferro-fidelity-roots
  (ADR-0009) to a caller time tolerance, with a direction filter, terminal
  and non-terminal events, events reported in time order (ties by event
  index), and a terminal event ending the run at the located time. An
  even number of roots inside one step is not detected; this limitation
  SHALL be documented and shown by a behaviour row.
acceptance: >-
  (a) The order conditions of the continuous extensions verified in at
  least 50-digit arithmetic (generator); (b) the observed order of the
  interpolation error inside steps on the harmonic oscillator within the
  registered window; (c) on registered problems with closed-form crossing
  times, every event located within the caller tolerance plus the
  registered allowance, with the registered direction and order; (d) the
  step sequence and y bit-identical with and without dense output, output
  times and non-terminal events (asserted under NUM-033). Windows and
  allowances are TO BE MEASURED and registered.
source: >-
  ADR-0012; Hairer, Nørsett & Wanner 1993, Solving ODEs I, dense output
  and DOP853 sections (to be confirmed at registration); ADR-0009. Consumer: FerroAstro NUM-027 (PR #84).
parent: null
related: [NUM-012, NUM-030, NUM-032, NUM-033]
notes: >-
  New 2026-12-13. Uses the same-layer edge to ferro-fidelity-roots allowed
  by the maintainer decision of 2026-11-30 (DEP-005, DEP-015). Windows and
  allowances registered 2026-12-18 (ROADMAP 10.2: ODE-*-DENSE-ORDER,
  ODE-*-EVENTS-*, ODE-*-BEHAV-EVEN-ROOTS-*); until 10.4 the citing tests
  test the generator, not the crate. Since ROADMAP 10.4 (2026-12-19) the
  crate's tests (crates/ferro-fidelity-ode/tests/num031_dense_events.rs)
  check every one of these rows, with ODE-BEHAV-TERMINAL-EVENT and
  ODE-BEHAV-EVENT-TIES; (d) is asserted under NUM-033 since 10.5
  (ODE-INVARIANT-OUTPUT-TIMES- and -EVENTS-MISMATCHES). A g that
  is exactly 0 at a step end is not reported (ADR-0012's strict test,
  kept by the crate; an open point).
```

### NUM-032 — Variational (forward-sensitivity) augmentation

```yaml
id: NUM-032
title: "State-transition matrix and parameter sensitivities integrated alongside the solution in the same steps and stages, excluded from the error norm by default"
status: draft
criticality: high
verification: test
statement: >-
  On request ferro-fidelity-ode SHALL integrate, from a caller-supplied
  Jacobian (df/dy and df/dp), the variational equations Phi' = (df/dy) Phi,
  Phi(t0) = I, and the sensitivities S' = (df/dy) S + df/dp, S(t0) = 0 or
  given, with the same stages and accepted steps as y, so that Phi and S
  are the derivatives of the numerical solution with respect to y0 and p
  for the accepted step sequence treated as fixed.
  By default they SHALL be excluded from the error norm; an option SHALL
  include them. Dense output and checkpoints SHALL cover them.
acceptance: >-
  On registered problems: (a) Phi against exp(A (t − t0)) for the linear
  systems; (b) the harmonic oscillator's dy/d omega against its closed
  form; (c) the composition error ||Phi(t2,t0) − Phi(t2,t1) Phi(t1,t0)||
  and |det Phi − 1| on Hamiltonian problems; (d) Phi against forward
  differences of the numerical solution with the step sequence frozen;
  each within its registered band, in f64 and double-double; (e) y
  bit-identical with and without sensitivities under the default
  (asserted under NUM-033). Bands are TO BE MEASURED and registered.
source: >-
  ADR-0012; Hairer, Nørsett & Wanner 1993, Solving ODEs I, §I.14 (section to
  be confirmed); Bock 1981 (internal numerical differentiation). Consumer:
  FerroAstro NUM-028 (PR #84), the state-transition matrix of M5.
parent: null
related: [NUM-030, NUM-031, NUM-033]
notes: >-
  New 2026-12-13. At a located event Phi and S are reported as integrated
  (uncorrected), for terminal and non-terminal events alike; the
  event-time correction f·dt_e/dy0 with the total derivative dg/dt is the
  caller's (ADR-0012). How the Jacobian is obtained is the caller's concern;
  FerroAstro's force-model Jacobians and their checker stay in FerroAstro.
  The default (excluded from the error norm) is a recommendation of
  ADR-0012, not a founder decision. Bands registered 2026-12-18 (ROADMAP
  10.2: ODE-*-PHI-ERR, -DYDP-ERR, -DET-ERR, -COMPOSE-ERR, -FD-ERR).
  Checked on the crate since ROADMAP 10.4 (2026-12-19,
  crates/ferro-fidelity-ode/tests/num032_sensitivities.rs, with
  ODE-BEHAV-JAC-FAILED); every row holds after the golden change of the
  -FD-ERR bands (PR #77, rounding floor; ODE-F64-DOP853-LOGI-FD-ERR
  measures 9.76e-9 against its band 1.4e-7, model 2.31e-9).
```

### NUM-033 — Deterministic ODE solutions on every target

```yaml
id: NUM-033
title: "Same inputs and pinned commit give bit-identical step sequences, states, interpolants, sensitivities and result fields of ferro-fidelity-ode on every supported target"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-ode SHALL follow the reproducibility rules of NUM-006, so
  that for the same inputs, a deterministic f and the same pinned commit
  the step sequence, every state, the interpolant, the sensitivities and
  every result field are bit-identical on every supported target in f64
  and double-double. Requesting dense output, output times, non-terminal
  events or (with the default error norm) sensitivities SHALL NOT change
  the step sequence or y. A run resumed from a checkpoint after any
  accepted step SHALL continue bit for bit.
acceptance: >-
  A digest test (set ODE) runs every method on the registered problems and
  behaviour cases in f64 and double-double, hashes every evaluation point,
  output slice and result field (SHA-256, NaN canonicalised as in NUM-006)
  and compares with digest vectors pinned when the set lands; it passes
  natively on x86_64 Linux and in the digest (aarch64) job. Tests assert
  bit-identity of y and the step sequence with and without each optional
  output, and of a checkpointed-and-resumed run against an uninterrupted
  one. A controller test records the f64 error norms of a run in each
  backend and recomputes every step size from them with an independent f64
  implementation of the registered formula; the sequences must be equal
  bit for bit. A source check fails on any mul_add or fma outside the
  sites listed in the crate.
source: >-
  NUM-006, NUM-015, NUM-020, NUM-026; ADR-0012. Consumer: FerroAstro NUM-029
  (PR #84; FerroAstro CI-010 resume).
parent: null
related: [NUM-006, NUM-030, NUM-031, NUM-032]
notes: >-
  New 2026-12-13. The digest pins are regression pins set when the set
  lands. The bit-identity rows (ODE-INVARIANT-*-MISMATCHES, ODE-FMA-SITES-
  MISMATCHES) were registered 2026-12-18 (ROADMAP 10.2); the controller
  test recomputes with the registered constants ODE-CTRL-*. Since ROADMAP
  10.5 (2026-12-19) the crate's tests check them:
  crates/ferro-fidelity-ode/tests/num033_invariance.rs (dense output,
  output times, non-terminal events, excluded sensitivities, resume from
  the first 5 checkpoints, also with Phi and S, and the step sizes
  recomputed from the recorded f64 norms; every row 0 in f64 and
  double-double) and num033_fma_sites.rs (no mul_add or fma outside the
  crate's FMA_SITES, which is empty). The digest set ODE
  (tests/reproducibility_digest.rs) is pinned by ODE-F64-REPRO-DIGEST,
  ODE-DD-REPRO-DIGEST and their -RUNS rows in
  tests/vectors/reproducibility-digest.toml, regression pins set when the
  set landed (identical in debug and release, with -C target-cpu=native
  and without std), and runs in the digest (aarch64) job.
```

### NUM-034 — Dual-number value part bit-identical to the base arithmetic

```yaml
id: NUM-034
title: "Every operation of Dual<R, N> computes its value part by exactly the base operation of R on the value parts, so values are bit-identical to R's"
status: draft
criticality: high
verification: test
statement: >-
  For every Real operation and every N, the value part of a
  ferro-fidelity-dual result SHALL be computed by exactly the same
  operation of the base backend R (f64 or double-double) on the value parts
  of the arguments, with no fusion, reordering or use of derivative parts,
  so that any expression evaluated on Dual<R, N> has a value part
  bit-identical to the same expression evaluated on R. Bit identity
  covers every non-NaN result, signed zeros and infinities included;
  where R's result is NaN the value part SHALL be NaN, and its payload
  and sign bit are not claimed.
acceptance: >-
  On the grid of every Real method in tests/vectors/dual.toml, f64 and
  double-double, N in {0, 1, 4}, the count of results whose value bits
  differ from the plain R result is 0, NaN results compared as NaN-ness
  only (rows DUAL-*-VALUE-BITS-MISMATCHES);
  a property test over random arguments and seeds finds no difference; the
  registered composition functions give bit-identical values.
source: >-
  ADR-0013 (founder decision 2026-12-13, recorded in the maintainer
  session's questionnaire, recorded as D-F in FerroAstro ADR-0020 (FerroAstro #86, merged 2d6f716)
  (FerroAstro PR #86): the production dual type lives in ferro-fidelity
  L0); NUM-006. Consumer: FerroAstro ADR-0020, D-C.
parent: null
related: [NUM-006, NUM-035, NUM-036, API-007]
notes: >-
  New 2026-12-13. The property consumers rely on: computing derivatives
  never changes the values a code path produces. ROADMAP 11.2
  (2026-12-21): rows DUAL-F64-VALUE-BITS-MISMATCHES and
  DUAL-DD-VALUE-BITS-MISMATCHES registered in tests/vectors/dual.toml, on
  the grids of tests/vectors/golden/dual_derivatives.csv and the points of
  dual_compositions.csv. ROADMAP 11.3 (2026-12-21): both rows hold on the
  crate (0 of 16 056 results per backend), with a property test over
  every operation (tests/num034_value_bits.rs).
```

### NUM-035 — Stated accuracy of every dual-number derivative rule

```yaml
id: NUM-035
title: "Each derivative rule of Dual<R, N> has a stated per-rule, per-direction error bound normalised by the sum of its terms' magnitudes on its function's ADR-0008 domain, skips zero-direction terms, and is tested against high-precision derivatives"
status: draft
criticality: high
verification: test
statement: >-
  Every Real operation of ferro-fidelity-dual SHALL propagate derivatives
  by a stated rule (product, quotient and chain rules; f'(v) evaluated with
  R's own functions). For each derivative component j, a term of the
  rule whose direction component is exactly zero SHALL contribute exactly
  0 and SHALL NOT be evaluated; a component with every term skipped SHALL
  be +0. For inputs with exact derivative parts, each derivative
  component SHALL satisfy |computed - exact| <= k_FN · u · sum_i w_ij,
  where t_ij = f'_i(v)·d_ij are the exact terms of the rule, w_ij =
  |t_ij| (or c_i·|d_ij| where f'_i comes from a base function with an
  absolute ADR-0008 bound of scale c_i, as stated per row), u is 2^-53
  (f64) or the bound is in units of u^2 = 2^-106 (double-double), and
  k_FN is a constant per rule and backend, on the function's stated
  domain of ADR-0008. For one-term rules this is a relative bound; for
  multi-term rules (mul, div, atan2, hypot, mul_add, powf, rem_euclid) it
  holds through cancellation of the terms. Each k_FN SHALL be registered
  in tests/vectors/dual.toml before the code. Outside a base function's
  stated domain the derivative SHALL have no stated bound, and the crate's
  documentation SHALL say so.
acceptance: >-
  For every operation, f64 and double-double, the maximum derivative error
  on the registered grid against mpmath derivatives at >= 256 bits (closed
  form f' at the exact input; golden tables generated under
  tools/vectors_gen/, TST-006), normalised by u·sum_i w_ij (u^2 for
  double-double), is within its row (DUAL-F64-<FN>-DERIV-NORM-ERR,
  DUAL-DD-<FN>-DERIV-NORM-ERR), on grids that for every multi-term rule
  include points of near and exact cancellation of the terms; behaviour
  rows show the zero-direction cases exact (sqrt at +0 with dx = 0 gives
  0; powf(-2, 3) with dx = 1, dy = 0 gives 12; powi(0, 0) gives 0); the registered
  composition functions (a rational function, a product of
  transcendentals, the inverse-square law and its Jacobian, an
  Arenstorf-type right-hand side) meet their calibrated targets; central
  differences with step h = eps^(1/3)·max(1, |x|) (eps the backend's
  EPSILON: 2^-52 in f64, 2^-104 in double-double; step and band to be
  registered in sub-step 11.2) agree within their smoke band. The
  constants k_FN and the targets are TO BE MEASURED on the calibration
  model and pre-registered; none is stated here.
source: >-
  ADR-0013; ADR-0008 (base bounds and domains); Griewank & Walther 2008,
  Evaluating Derivatives, 2nd ed., Ch. 3 (recalled, to be confirmed).
  Consumer: FerroAstro ADR-0020 D-C (the derivative rules carry the
  accuracy of its production Jacobians).
parent: null
related: [NUM-004, NUM-005, NUM-034, NUM-036, API-007]
notes: >-
  New 2026-12-13. This requirement carries the clause "the derivative rules
  need stated accuracy" raised in the review of FerroAstro #86. Errors of
  compositions accumulate and are not bounded by it; the composition rows
  measure them on registered functions. ROADMAP 11.1 (2026-12-19): the
  generator under tools/vectors_gen/ (dual_*.py; modes dual-tables,
  dual-model, dual-compose, dual-conventions, dual-verify) computes the
  closed-form derivatives at 256 bits (checked at 384 bits and against
  a numerical derivative at three times the precision), the weights W and the calibration model's errors on which
  the k_FN of ROADMAP 11.2 are to be calibrated; its findings (formulas the
  ADR leaves open, double-double powf and issue #26 at the conventions, tan
  near its poles) are listed in the ROADMAP 11.1 row and settled or
  recorded by the ADR-0013 amendment of 2026-12-20 (powf by the reuse
  form; the double-double tan derivative on |tan x| <= 1; issue #26 fixed
  before 11.2). ROADMAP 11.2 (2026-12-21): tests/vectors/dual.toml
  registers k_FN for every operation and backend (rows
  DUAL-<B>-<FN>-DERIV-NORM-ERR, 4 times the model's error at the base
  functions' bounds), the composition targets and smoke bands, the
  central-difference step factor EPSILON^(1/3) and the constants ln 2
  and ln 10, with the golden tables dual_derivatives.csv and
  dual_compositions.csv. Until 11.3, the tests
  citing NUM-035 in TRACE.md test the generator, not a crate. ROADMAP
  11.3 (2026-12-21): crates/ferro-fidelity-dual implements the rules;
  every DERIV-NORM-ERR row holds on the crate in f64 and double-double
  (largest measured k: f64 7.3 for powi, double-double 125 u^2 for
  powf), and so do the composition and smoke rows (tests
  num035_derivatives.rs, num035_compositions.rs; the golden decimals'
  own resolution, half a unit in their 40th digit, is allowed for).
```

### NUM-036 — Deterministic dual-number results on every target

```yaml
id: NUM-036
title: "Value and derivative bits of Dual<R, N> are identical on every supported target for the same inputs and pinned commit"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-dual SHALL follow NUM-006's reproducibility rules in its
  derivative computations as well (fixed order, FMA only where written, no
  CPU-feature dispatch), so that value and derivative parts are
  bit-identical on every supported target in f64 and double-double for the
  same inputs and pinned commit.
acceptance: >-
  Digest set DUAL hashes value and derivative bits of every operation on
  the registered grids (SHA-256, NaN canonicalised as in NUM-006) and
  matches digest vectors pinned when the set lands, natively on x86_64
  Linux and in the digest (aarch64) job.
source: >-
  NUM-006; ADR-0013.
parent: null
related: [NUM-006, NUM-034, NUM-035]
notes: >-
  New 2026-12-13. The pins are regression pins set when the set lands.
  ROADMAP 11.4 (2026-12-21): digest set DUAL
  (crates/ferro-fidelity-dual/tests/reproducibility_digest.rs) with the
  pins DUAL-F64-REPRO-DIGEST and DUAL-DD-REPRO-DIGEST and their run counts
  (125 runs each) in tests/vectors/reproducibility-digest.toml: every
  operation's grid rows (value and derivative bits on Dual<R, 1> and
  Dual<R, 4>), the DUAL-CONV-* cases and the composition points with
  jacobian_chunked; identical in debug, release, with -C target-cpu=native
  and in the libm build; run in the digest (aarch64) job.
```
### NUM-037 — Oracle error measures defined exactly

```yaml
id: NUM-037
title: "The oracle's ulp, u^2 and LSB measures follow their ADR-0014 definitions exactly, edge cases included"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-oracle SHALL compute: ulps_binade, the error of an f64
  result over 2^(e-53) for the exact value's binade [2^(e-1), 2^e) with an
  unbounded exponent (not the IEEE spacing); ulps_spacing, the same over
  the IEEE spacing 2^max(e-53, -1074) (2^971 beyond the binary64 range);
  rel_u2, the relative error of a double-double result (hi + lo formed
  exactly) in units of 2^-106; lsb_error, the exact rational error of a
  fixed-point raw in LSBs of its format, with lsb_error_f64 rounding it
  toward +inf; and signed variants carrying the sign of computed - exact.
  The f64 and double-double measures SHALL compute the ratio at 384 bits
  and round it once to the nearest binary64, ties to even. Their edge
  cases SHALL be as ADR-0014 states: NaN in gives NaN; an exact error of
  0 gives 0; an exact value of 0 with a nonzero error, and an infinite
  computed value with a finite exact value, give +inf (±inf for the
  signed variants); a finite exact value beyond the binary64 range uses
  the formula.
acceptance: >-
  Every row of tests/vectors/oracle.toml for these measures (known
  answers computed by hand or in exact rational arithmetic, never by
  astro-float) is reproduced exactly, including next_up(1) against 1,
  the binade edge below 2 and the exact value 1 - 2^-54, a subnormal
  exact value where ulps_binade and ulps_spacing differ by the stated
  factor, an exact value beyond the binary64 range, the NaN, infinite
  and zero rows, the signs of the signed variants, a constructed double
  word for rel_u2, and Q15 ties and half-LSB cases for lsb_error in every
  rounding mode.
source: >-
  ADR-0014; ADR-0001 (L3 oracle); the existing measurement helpers of
  crates/ferro-fidelity-real/tests/dep012_ulp_bounds.rs and
  crates/ferro-fidelity-special/tests/common/mod.rs; J.-M. Muller, On the
  definition of ulp(x), INRIA RR-5504, 2005.
parent: null
related: [NUM-002, NUM-004, NUM-005, NUM-027, NUM-038]
notes: >-
  New 2026-12-14. ulps_binade is the definition the registered ulp bounds
  were measured with, so a later migration of a crate's tests to the
  oracle keeps every registered bound. The existing helpers round the
  ratio twice (truncate to 64 bits, then round), and the oracle rounds
  once, so a measured value can move by one binary64 ulp of the ratio
  near a midpoint (ADR-0014, B1). Two edge cases were decided with the
  crate (#65) and are stated in ADR-0014: an infinite exact value gives
  NaN in every f64 and double-double measure, since the error is
  undefined there; and in rel_u2 and signed_rel_u2 an infinite hi gives
  the infinite result before a NaN lo is considered, since (±inf, NaN)
  is the normal double-word result of an overflow. The computed-binade spacing (Goldberg; the quad
  num016 table helper) is a third definition the oracle does not adopt.
```

### NUM-038 — The oracle's reference arithmetic is cross-checked against exact rationals

```yaml
id: NUM-038
title: "Every astro-float operation the oracle relies on agrees exactly with exact rational arithmetic on a registered input set"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-oracle SHALL test every astro-float operation it uses
  (exact conversion from binary64, addition, subtraction, absolute value,
  exponent read and set, multiplication and division at its precision,
  comparison, and conversion to binary64 with ties to even) against exact
  rational arithmetic on 320-bit integers (the oracle's copy of the exact
  reference of ferro-fidelity-fixed's tests), and every comparison SHALL
  agree exactly.
acceptance: >-
  A test runs a few hundred inputs per operation, including binade edges,
  subnormals, cancellation and both rounding directions of the final
  conversion, and its mismatch count matches the registered row
  ORACLE-ASTRO-CROSSCHECK-MISMATCHES (value 0, exact).
source: >-
  ADR-0014 (C1, D1); ADR-0004 (clean room: the exact reference is our own
  code).
parent: null
related: [NUM-037, NUM-027]
notes: >-
  New 2026-12-14. The exact reference is copied from ferro-fidelity-fixed's
  tests, not moved, because an L0 crate may not depend on L3 (DEP-005);
  both copies state the duplication.
```

### NUM-039 — Deterministic oracle reports on every target

```yaml
id: NUM-039
title: "The oracle's measures and sweep reports are bit-identical on every supported target for the same inputs and pinned commit"
status: draft
criticality: medium
verification: test
statement: >-
  ferro-fidelity-oracle SHALL compute every measure and sweep report
  deterministically, so that the same inputs give bit-identical results on
  every supported target; sweeps that draw inputs SHALL use SplitMix64 with
  a caller seed.
acceptance: >-
  Digest set ORACLE hashes the reports of fixed sweeps of every measure
  (SHA-256, NaN canonicalised and integers little-endian as in NUM-006)
  and matches a digest vector pinned when the set lands (a regression pin,
  as the ROOTS pin was), natively on x86_64 Linux and in the digest
  (aarch64) job.
source: >-
  NUM-006; ADR-0014.
parent: null
related: [NUM-006, NUM-037]
notes: >-
  New 2026-12-14.
```

### NUM-040 — FFT error bounds

```yaml
id: NUM-040
title: "The FFT meets its stated relative 2-norm error bound and its calibrated targets for every length, by radix-2 for powers of two and Bluestein otherwise, forward and inverse, in f64 and double-double"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-fft SHALL compute the forward (unscaled) and inverse
  (scaled by 1/n) discrete Fourier transform of complex data of every
  length 1 <= n <= 2^30 for n = 2^k and n <= 2^29 otherwise: by iterative
  radix-2 decimation in time for n = 2^k, and by Bluestein's chirp-z
  algorithm through a radix-2 convolution of the smallest power-of-two
  length m >= 2n - 1 otherwise. For finite inputs with max |x_j| at most
  the no-overflow limit of ADR-0015 (MAX/(2n) for radix-2;
  MAX/(2·sqrt(2)·G_n·m·n) for Bluestein, G_n = max|B_k|/sqrt(n), which the
  plan computes and exposes as input_limit) and with no product
  underflowing (the hypothesis of the standard model; outside it an
  absolute term derived at registration is added), the relative 2-norm
  error against the
  exact transform of the given inputs SHALL be at most the stated bound of
  ADR-0015: log2(n)·eta/(1 - log2(n)·eta), eta = mu + gamma_4·(sqrt(2) +
  mu), for radix-2 (Higham 2002, Thm 24.2); the derived Bluestein bound
  G_n·(kappa + 2·eps_2(m) + sqrt(2)·gamma_2 + beta) + kappa with its
  second-order terms for other n; plus sigma, the error of the 1/n scale
  (0 for n = 2^k), for the inverse; with the double-double constants
  derived from the registered double-double arithmetic rows. The results
  SHALL also meet the engineering targets registered for the golden
  signals and lengths. Twiddles and chirps SHALL be generated directly
  (never by recurrence), the angle reduced exactly in integers to [0,
  pi/4], evaluated by the double-double sin_cos and converted with
  from_parts.
acceptance: >-
  The FFT-* accuracy rows of tests/vectors/fft.toml (stated bound and
  calibrated target per backend, algorithm and length, forward and
  inverse(forward)); the plan rows (twiddle and chirp errors against
  correctly rounded values, beta, G_n); and the exact rows (impulse, n = 1,
  zero input), measured against golden DFTs computed by mpmath at >= 256
  bits from the exactly representable inputs (TST-006); the behaviour rows
  at the hypotheses' edges: the worst-case input s·conj(c_j) at s =
  input_limit (finite, within the bound) and at 4 × input_limit for
  n = 100 and 1000 (overflow propagated, no panic), and an input whose
  products underflow.
source: >-
  ADR-0015; Higham, Accuracy and Stability of Numerical Algorithms, 2nd
  ed., SIAM 2002, section 3.6 and Ch. 24; Bluestein 1970; Schatzman 1996.
parent: null
related: [NUM-006, NUM-041, API-010]
notes: >-
  New 2026-12-21. Founder decisions of 2026-12-21 (maintainer session
  questionnaire): any n via Bluestein (Q1), stated bounds for f64 and
  double-double (Q2), forward unscaled and inverse 1/n (Q4). Theorem 24.2
  is recalled and checked against the book at registration (ROADMAP 8.2);
  the Bluestein bound is derived in ADR-0015, not published, and is
  re-derived independently at 8.2 before registration. Review of PR #91
  (2026-12-21): the first stated overflow hypothesis, max |x_j| <=
  MAX/(2m), did not exclude overflow for Bluestein (the pointwise product
  overflows at half that limit for n = 100 and 1000); replaced by the
  per-algorithm limits above. ROADMAP 8.1 (2026-12-21): the generator
  (tools/vectors_gen/fft_model.py, fft_cli.py) computes the references
  at 320 bits, G_n, mu, beta, the no-overflow limits, the stated bounds
  (the Bluestein bound in full) and the calibration model; every model
  run at the registered lengths is within its stated bound. Findings
  F-1 to F-8 for 8.2 are listed in ROADMAP 8.1. ROADMAP 8.2 (2026-12-22):
  tests/vectors/fft.toml and the committed golden table (every length
  n <= 128; the full table regenerated and pinned) registered by the
  fft-vectors mode, with ADR-0015's engineering amendment of 2026-12-22
  settling F-1 to F-8 (exact units at theta = 0; overflow rows at the
  measured multiples; exact power-of-two scales; input_limit in round to
  nearest times (1 - 2^-48); the complete Bluestein expression; the
  double-double constants derived from the rows, with the no-underflow
  threshold 2^-960 of REAL-DD-RANGE-MISMATCHES; the bound binding where
  4 × the model exceeds it; beta up to 0.95 u). Entry checks: the
  Bluestein bound re-derived independently in the amendment; the absolute
  underflow term tau derived and registered per length; Theorem 24.2 is
  NOT yet checked against the book: founder decision of 2026-12-22
  (maintainer session questionnaire, answer "Merge, keep it open"): 8.2
  merges with that check open, and it must be closed before 8.3 merges
  (recorded on PR #93). The acceptance's "4 × input_limit for n =
  100 and 1000" is read, per ADR-0015's amendment (F-2), as 2^k ×
  input_limit with k the registered multiple (FFT-F64-N<n>-OVERFLOW-EXP:
  7 for n = 100, 8 for n = 1000), where the f64 replay first overflows;
  the property rows (linearity, shift, Parseval) and the underflow row
  (bound plus the registered tau) are registered too; lengths above 128
  are measured against the regenerated full table (FFT-GOLDEN-FULL-ROWS)
  in a CI job that must be required before 8.3 merges. Theorem 24.2
  check closed 2026-12-22 by a paper source (founder decision, answer
  "Accept a paper source"): Brisebarre, Joldeş, Muller, Naneş and Picot,
  ACM TOMS 46(2), 2020, DOI 10.1145/3368619 (HAL hal-01949458v2), whose
  Theorem 3 restates Higham 2002 (2nd ed.) Theorem 24.2 with the
  registered constants; the book itself was not read (ADR-0015
  amendment of 2026-12-22, the crate). ROADMAP 8.3 (2026-12-22): the
  crate meets every accuracy, plan, property and behaviour row of both
  backends (largest forward error f64 2.96e-16 radix-2 and 4.45e-16
  Bluestein, double-double 2.01e-32 and 3.78e-32, at most 25 % of any
  target); the lengths above 128 are tested against the regenerated full
  table in the CI job `fft generator` (tests/full_tables.rs).
  FFT-DUAL-LINEARITY-MISMATCHES, reworded by the golden-change PR #94 (a
  zero of either sign in both words counts as equal, every other word bit
  for bit), holds (evidence of the zero-sign differences: the example
  dual_zero_sign_probe).
```

### NUM-041 — Deterministic FFT results on every target

```yaml
id: NUM-041
title: "FFT plans and transforms are bit-identical on every supported target for the same inputs and pinned commit"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-fft SHALL follow NUM-006's reproducibility rules: the
  fixed operation order of ADR-0015 for both algorithms (radix-2
  butterflies; Bluestein's chirp product, forward transform, pointwise
  product, inverse transform and final chirp product), no FMA (an empty
  registered list of FMA sites), no reassociation and no CPU-feature
  dispatch, so that plans (twiddles, chirps, the transformed chirp B) and
  transforms are bit-identical on every supported target in f64 and
  double-double for the same inputs and pinned commit.
acceptance: >-
  Digest set FFT hashes the plans and the forward and inverse transforms
  of the registered signals for both algorithms (SHA-256, NaN canonicalised
  as in NUM-006) and matches digest vectors pinned when the set lands,
  natively on x86_64 Linux and in the digest (aarch64) job; a source scan
  finds no mul_add or fma call outside the empty FMA_SITES list
  (FFT-FMA-SITES-MISMATCHES, 0 calls).
source: >-
  NUM-006; ADR-0015; ADR-0001 (L2 row: fixed summation order, no implicit
  FMA).
parent: null
related: [NUM-006, NUM-040]
notes: >-
  New 2026-12-21. The pins are regression pins set when the set lands.
  ROADMAP 8.1 (2026-12-21): the generator's f64 model is an exact
  binary64 replay of ADR-0015's operation order without FMA (one product
  site), checked bit for bit against the same order on 53-bit integer
  arithmetic, so a planted FMA or inexact scale fails pytest (no
  rounding-changing reordering of a single operation was found to test:
  the commutative swaps give the same bits);
  a test counts every rounded operation of the fixed order. ROADMAP 8.2
  (2026-12-22): FFT-FMA-SITES-MISMATCHES and FFT-PLAN-REUSE-MISMATCHES
  (plans and transforms repeated give the same bits) are registered in
  tests/vectors/fft.toml; the digest rows come with the set (8.4).
  ROADMAP 8.3 (2026-12-22): the crate has no FMA (FMA_SITES empty,
  tests/num041_fma_sites.rs) and puts the plan constant first in every
  product (w·b, s·x): a double-word product need not commute bit for bit,
  so the order is part of the contract (ADR-0015 amendment of 2026-12-22,
  the crate); plans and transforms repeat bit for bit
  (FFT-PLAN-REUSE-MISMATCHES). tests/num041_order.rs replays ADR-0015's
  order from its text in double-double and compares the crate's B and its
  forward and inverse transforms (n = 3, 100, 64) bit for bit, so a
  swapped operand order fails before the digest set FFT (8.4) pins the
  results. ROADMAP 8.4 (2026-12-23): the digest set FFT
  (crates/ferro-fidelity-fft/tests/reproducibility_digest.rs) hashes, per
  backend, every registered length's plan (sizes, input_limit, every word
  of the twiddles, the chirp and B) and forward and inverse transforms
  (the committed golden signals up to n = 128, a frozen seeded signal
  above), the error cases and dual runs (n = 8, 12, 100), and is pinned in
  FFT-F64-REPRO-DIGEST and FFT-DD-REPRO-DIGEST (60 and 52 runs). The plan
  tables keep the signs of their zeros, so the digest pins them bit for
  bit, signed zeros included; it runs in the digest (aarch64) job and the
  libm digest step. Mutants of a twiddle bit, a chirp bit, a swapped
  operand in a double-word product, a dropped trailing word and a skipped
  run each fail it.
```
### NUM-042 — Exact random words, uniforms and integers; stated accuracy of normal variates

```yaml
id: NUM-042
title: "The RNG's words match the reference Philox, its uniforms and integers in a range are exact with zero bias, and its normal variates state their accuracy"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-rng SHALL compute the block function of ADR-0016 (Philox4x64-10) exactly as Salmon
  et al. 2011 define it, so that its words equal the reference known-answer
  vectors and an independent implementation's streams; SHALL convert words
  to f64 and double-double uniforms on [0, 1), (0, 1) and (0, 1] as exact
  dyadic rationals, every value of an interval equally likely: 2^53 (f64)
  and 2^106 (double-double) values on [0, 1) and (0, 1], and 2^52 and
  2^105 on the open interval (0, 1), whose values lie strictly inside
  (0, 1); SHALL return integers in [0, s) with exactly equal
  probability (Lemire 2019 with rejection); and SHALL state, per output,
  the error of each normal variate against the exact transform of its input
  uniforms (ADR-0016, Box–Muller).
acceptance: >-
  Known-answer rows from the reference publication's vector file and
  long-stream cross-check rows against an independent permissively licensed
  implementation (exact); exact conversion rows for chosen words in every
  interval and backend; integer-method rows (exhaustive uniformity on a
  reduced word width, rejection thresholds); normal-variate rows bounded by
  stated bounds derived from the registered rows of ln, sqrt and sin_cos;
  all in tests/vectors/rng.toml, registered before the crate.
source: >-
  ADR-0016; ADR-0001 (L2 row: counter-based RNG with its known-answer
  vectors); ADR-0008 (the function bounds a normal variate inherits).
parent: null
related: [NUM-006, NUM-043, API-011]
notes: >-
  New 2026-12-23 (design, ROADMAP step 9). Founder decisions of
  2026-12-23 (maintainer session questionnaire, recorded in ADR-0016):
  Philox4x64-10; both key forms; uniforms, integers and Box–Muller;
  statistical batteries once at 9.3, informational; consumer use in new
  code only. ROADMAP 9.1 (2026-12-23): the generator under
  tools/vectors_gen (modes rng-*) reproduces the six Random123 Philox4x64
  known answers, agrees with NumPy 2.2.6's Philox over 3 x 2^20 blocks and
  the carry and wrap cases, reproduces the public-domain SplitMix64
  reference, shows every conversion exact and every value inside its
  interval (double-double on the full pair: 1 - 2^-106 is (1.0, -2^-106)),
  Lemire's Algorithm 5 exhaustively unbiased, and the Box-Muller model within
  its stated per-output bound (f64 4.0000000000000212 u, double-double
  257.13206794869277 u^2, to be registered rounded up; model at the
  bounds 3.39 u and 257.13206794869277 u^2, which attains the double-double
  bound), and computed outputs within tail x (1 + bound u) (the exact tail
  sqrt(-2 ln 2^-p) bounds the exact transform only); findings for 9.2 in
  ROADMAP 9.1. ROADMAP 9.2 (2026-12-23): tests/vectors/rng.toml (116 rows)
  and the golden tables rng_uniforms.csv, rng_integers.csv and
  rng_normals.csv, generated by vectors_gen rng-vectors and regenerated
  byte for byte by rng-vectors-verify; the normal bounds registered as
  4.0000001 u and 257.13207 u^2 (both binding), the tail of computed outputs
  as the exact tail times (1 + bound u); the double-double ln for
  1 - u1 < 2^-60 is -(v + v^2/2), within 3.0000204 u^2, rounded up
  (ADR-0016 amendment of 2026-12-23, ROADMAP 9.2, finding F-1).
  ROADMAP 9.3 (2026-12-23): in crates/ferro-fidelity-rng 112 of the 116
  rows hold as registered: 103 on computed f64 and double-double values or
  backend-independent integers, and the 9 f128 COUNT, SMALLEST and LARGEST
  rows (numerator quantities) on numerators (tests num042_philox.rs,
  num042_uniform.rs, num042_integers.rs, num042_normals.rs): largest
  relative error of a normal output over the golden table 2.624 u (f64)
  and 2.812 u^2 (double-double); largest computed |z| within the tail
  bounds; the F-1 series bit for bit below 2^46 and, for
  2^46 <= m <= 2^61, the bound against astro-float (1.72 u^2). The f128
  rows TABLE, MEMBERSHIP, WORDS and STREAM-ORDER are checked by proxy
  (numerators) in the required jobs, and on f128 values, bit for bit, in
  the informational job f128 rng on the pinned nightly
  (num042_f128_values.rs, 9.3 follow-up; founder decision 2026-12-23).
  Statistical batteries once,
  informational: docs/validation/rng-batteries-9.3.md.
```

### NUM-043 — Deterministic random streams on every target

```yaml
id: NUM-043
title: "RNG words, uniforms, integers and normal variates are bit-identical on every supported target for the same key, counter and pinned commit"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-rng SHALL follow NUM-006's reproducibility rules: integer
  arithmetic only in the generator core, no floating point and no
  CPU-feature dispatch there; exact conversions; a fixed operation order
  with no FMA (an empty registered list of FMA sites) for the normal
  variates; so that words, uniforms, integers and normal variates are
  bit-identical on every supported target in f64 and double-double for the
  same key, counter and pinned commit.
acceptance: >-
  Digest set RNG hashes the block function, streams over several keys and
  counters (counter carries included), the conversions, the integers in a
  range and the normal variates (SHA-256, NaN canonicalised as in NUM-006)
  and matches digest vectors pinned when the set lands, natively on x86_64
  Linux and in the digest (aarch64) job; a source scan finds no mul_add or
  fma call outside the empty FMA_SITES list.
source: >-
  NUM-006; ADR-0016.
parent: null
related: [NUM-006, NUM-042]
notes: >-
  New 2026-12-23. The pins are regression pins set when the set lands
  (ROADMAP 9.4). ROADMAP 9.1: the word stream is checked as a pure function
  of (key, counter): the cross-check streams' SHA-256 are recorded and
  reproduced, including the carry across all four counter words and the
  wrap at 2^256. ROADMAP 9.2 (2026-12-23): the stream digests, carry, wrap,
  positioning, repetition and FMA-site rows are registered in
  tests/vectors/rng.toml; the digest set itself is ROADMAP 9.4. ROADMAP 9.3
  (2026-12-23): the crate meets the stream digest, carry, wrap,
  positioning and repetition rows (num042_philox.rs) and the FMA-site row
  (num043_fma_sites.rs, FMA_SITES empty, recursive source scan); the digest
  set RNG and its aarch64 run remain ROADMAP 9.4. ROADMAP 9.4 (2026-12-23):
  the digest set RNG (crates/ferro-fidelity-rng/tests/reproducibility_digest.rs)
  hashes the block function over frozen counters (carries and the wrap
  included) and keys, the key derivation, streams and positioning, the
  integers in twelve ranges and the error cases (RNG-WORDS-REPRO-DIGEST, 67
  runs), and per backend the uniforms on all three intervals and the normal
  variates from the golden tables' words, the u1 = 1 and odd-multiple-of-pi/4
  cases and frozen streams (RNG-F64-REPRO-DIGEST, RNG-DD-REPRO-DIGEST, 9 runs
  each), signed zeros kept; identical in debug, release, target-cpu=native
  and the libm build, and run in the digest (aarch64) job. f128 is not in the
  set.
```

### NUM-044 — Battery null distributions and p-values with stated class and accuracy

```yaml
id: NUM-044
title: "Every statistic of the in-house battery has a cited null distribution with a stated class, and every p-value is a log-space double-double with a stated error bound inside the stated domains of the functions it uses"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-battery SHALL use, for every statistic, a null
  distribution from a cited paper or publication, classed exact, chi2 over
  exact cells, or asymptotic, and none calibrated only by simulation. It
  SHALL compute both one-sided p-values pR = P[X >= x] and pL = P[X <= x]
  (L'Ecuyer and Simard 2007), each tail summed directly and never formed
  as one minus the other tail, as a finite sum or a convergent
  positive-term series truncated with a registered geometric remainder
  bound, in log space from exp and ln of ferro-fidelity-real (ln_gamma of
  ferro-fidelity-special only for large starting factorials), with every
  argument inside the registered domains of those functions
  (REAL-DD-EXP-REL-ERR, REAL-DD-LN-REL-ERR). It SHALL accept
  only even degrees of freedom for chi2 statistics and return an error for
  inputs outside the registered caps. It SHALL report each p-value as
  ln p with a registered absolute error bound (an engineering bound from
  ADR-0008, including truncation, dropped terms and the amplification of
  the statistic's own rounding), give p itself only when ln p >= -600 (the registered domain of
  REAL-DD-EXP-REL-ERR), and
  never report 0.
acceptance: >-
  Rows in tests/vectors/battery.toml, produced by a committed generator
  (TST-006): per-family cell probabilities and both tails at small
  registered parameters, from exhaustive enumeration or mpmath at >= 256
  bits, are reproduced within the registered bound; far-tail rows below
  e^-600 are reproduced in ln p; a source check finds no p-value formed as
  one minus the complementary tail; an odd degree of freedom and an input
  above a cap return errors.
source: >-
  ADR-0017 (founder decisions 2026-12-23: A1, B1; engineering amendment
  within B1 of the same day); ADR-0008.
parent: null
related: [NUM-042, NUM-045, TST-008]
notes: >-
  New 2026-12-23 (design, ROADMAP step 12). The NIST SP 800-22 worked
  examples are checked through a separate test-only reference path
  (TST-008), not through these nulls.
  ROADMAP 12.1 (2026-12-24): the generator models the nulls and the B1
  tails (tools/vectors_gen/battery_model.py, mode battery-verify); findings
  F-1 (stop rule for any non-increasing ratio below 1), F-2 (walk family
  chi2 over exact cells) and F-3 (chi2 left tail at x = 0) are in the
  ADR-0017 amendment of 2026-12-24. The stated bound on ln p is
  accumulated per operation from the registered rows and checked by
  rerunning the 104 tail cases with each operation moved by its full
  bound (all 104 in CI, step battery-tails; 97 in pytest) and each kind
  of operation alone against its own part of the bound. The statistic's own
  error (the amplification (x/2 + nu/2) eps_x for chi2) is not yet in
  any computed bound: ln_p_bound takes it and a test checks the
  amplification against mpmath, but 12.2 supplies eps_x per family.
```

### NUM-045 — Deterministic battery results on every target

```yaml
id: NUM-045
title: "Battery statistics and p-values are bit-identical on every supported target for the same generator, key, parameters and pinned commit"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-battery SHALL follow NUM-006's reproducibility rules: no
  floating-point reduction whose order depends on threads, no FMA in this
  crate's source, a fixed operation order; so that its statistics and p-values are bit-identical on
  every supported target for the same generator, key, parameters and
  pinned commit.
acceptance: >-
  Digest set BATTERY hashes a fixed small run (every family, one key, 2^24
  bytes) and matches digest vectors pinned when the set lands, natively on
  x86_64 Linux and in the digest (aarch64) job; a source scan finds no
  mul_add or fma call.
source: >-
  NUM-006; ADR-0017.
parent: null
related: [NUM-006, NUM-043, NUM-044]
notes: >-
  New 2026-12-23 (design, ROADMAP step 12). The pins are regression pins
  set when the set lands (ROADMAP 12.4).
```

### NUM-046 — Interpolation: stated rounding bounds per method, checked against the oracle

```yaml
id: NUM-046
title: "Every ferro-fidelity-interp method states its rounding-error bound and calibrated target per backend, and computed results stay within both on the registered cases"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-interp SHALL state, for polynomial evaluation (with
  derivatives), barycentric Lagrange interpolation, confluent Hermite
  interpolation (with derivatives), natural and clamped cubic splines and
  bilinear grid interpolation, a rounding-error bound per backend (cited and
  checked against its source at registration, or derived in ADR-0019 and
  re-derived at registration) and a calibrated target; on every registered
  case the computed result SHALL be within both. Truncation error SHALL be
  documented as the classical remainder and SHALL NOT be claimed for
  caller data.
acceptance: >-
  For each method, backend (f64, double-double) and registered case,
  tests load the -BOUND and -TARGET rows of tests/vectors/interp.toml and
  check the measured error against an mpmath reference at >= 256 bits;
  truncation rows on registered smooth functions check the documented
  remainder; exact node hits return the data exactly.
source: >-
  ADR-0019 (source-check table); Higham 2002 (eq. 5.3, Theorem 9.12);
  Higham 2004 (IMA J. Numer. Anal. 24); Hall and Meyer 1976 (J. Approx.
  Theory 16).
parent: null
related: [NUM-006, NUM-047, API-014]
notes: >-
  New 2026-12-24 (design, ROADMAP step 13; founder decisions 2026-12-24:
  A1, D1, E1, caller node order, no truncation estimate). Constants still
  marked "entry check" in ADR-0019 are checked against their primary
  sources at 13.1.
```

### NUM-047 — Deterministic interpolation results on every target

```yaml
id: NUM-047
title: "Interpolation results are bit-identical on every supported target for the same inputs and pinned commit"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-interp SHALL follow NUM-006's reproducibility rules: a
  fixed operation order per method as ADR-0019 pins it (in particular,
  spline and bilinear complements computed directly from the abscissa,
  b = x_{i+1} - x and (1 - t) = (x1 - x)/(x1 - x0), never as h - a or
  1 - t), no FMA in this crate's source, no CPU-feature dispatch; so that
  its results are bit-identical on every supported target for the same
  inputs and pinned commit.
acceptance: >-
  Digest set INTERP hashes every method's outputs on the registered cases
  in f64 and double-double and matches digest vectors pinned when the set
  lands, natively on x86_64 Linux and in the digest (aarch64) job; a source
  scan finds no mul_add or fma call (empty FMA_SITES).
source: >-
  NUM-006; ADR-0019.
parent: null
related: [NUM-006, NUM-046]
notes: >-
  New 2026-12-24 (design, ROADMAP step 13). The pins are regression pins
  set when the set lands (ROADMAP 13.4).
```

### NUM-050 — Stated error bounds of the 3D vector operations

```yaml
id: NUM-050
title: "Every Vec3 operation in f64 and double-double meets the error bound derived in the ROADMAP 14.1 error model, including the absolute bound of the cross product and the uniform absolute bound of the angle"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-geom SHALL compute dot, cross, norm_sq, norm, normalize
  and angle, and in f64 dot_accurate and cross_accurate (which SHALL
  check ADR-0020's range rule before any arithmetic and return
  OutOfRange outside it, so no intermediate overflows), in a fixed
  operation order without FMA, and each SHALL meet the bound of ADR-0020's
  error-bound table in the exact form proved in the ROADMAP 14.1 error
  model, in the backend's units (u for f64, the registered double-double
  bounds for double-double), under the stated no-overflow hypotheses.
acceptance: >-
  For each operation and backend, the largest error over the registered
  input families of tests/vectors/geom.toml (including near-parallel
  cross products, small and near-pi angles and the extremes of the
  hypot scaling), measured against the mpmath reference of the committed
  generator, does not exceed the registered bound row; and range rows
  for dot_accurate and cross_accurate return OutOfRange when an operand
  exceeds 2^996 or fl(max|a_i| * max|b_j|) exceeds 2^996 (for example
  a = b = (2^600, 0, 0)), and return a finite result at the boundary of
  the rule.
source: >-
  ADR-0020 (error bounds); Higham 2002 (Ch. 3); Ogita, Rump and Oishi 2005
  (Dot2); Dekker 1971 (TwoProduct).
parent: null
related: [NUM-006, NUM-051, NUM-052, API-016]
notes: >-
  New 2026-12-24 (design, ROADMAP step 14; founder decisions 2026-12-24:
  A1, D3). ADR-0019 (interpolation) uses NUM-046 and NUM-047. ROADMAP 14.1
  (2026-12-26): every bound's proof and closed form in
  docs/validation/geom-error-model-14.1.md, evaluated by the generator
  (tools/vectors_gen/geom_model.py, mode geom-bounds); the bound rows of
  14.2 register those closed forms. ROADMAP 14.2 (2026-12-29): the bound
  rows GEOM-F64/DD-<OP>-BOUND of tests/vectors/geom.toml over the cases of
  tests/vectors/golden/geom_cases.csv (the 14.1 families: near-parallel and
  near-antiparallel pairs, small and near-pi angles, scalings 2^-40 to
  2^40), and the Dot2 rows with their range cases (ADR-0020 amendment of
  2026-12-29).
```

### NUM-051 — Stated error bounds of the rotations

```yaml
id: NUM-051
title: "Every Rotation operation in f64 and double-double meets its ADR-0020 bound, and every stored quaternion is unit within the registered tolerance"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-geom SHALL implement then, inverse, apply,
  apply_inverse, to_matrix, from_matrix (Shepperd 1978), from_axis_angle,
  to_axis_angle, angle, from_euler and to_euler for the twelve sequences,
  between, from_vector_pairs (TRIAD) and the quaternion kinematics, each
  meeting the bound of ADR-0020's error-bound table in the exact form
  proved in the ROADMAP 14.1 error model; every Rotation value SHALL
  satisfy |q.q - 1| <= the registered delta_max and the canonical sign
  of ADR-0020 (q0 > 0, or the first non-zero vector component positive
  when q0 = 0, every zero stored as +0.0); every quaternion error SHALL be
  measured modulo sign, d(q', q) = min(|q' - q|, |q' + q|); and
  from_matrix SHALL reject a matrix whose determinant is not within the
  registered tolerance of +1 (a reflection is not a rotation).
acceptance: >-
  Bound rows of tests/vectors/geom.toml for each operation and backend
  over the registered families (each of Shepperd's four pivots, every
  Euler sequence including near gimbal lock with the outer-angle bounds
  in 1/|cos beta| or 1/|sin beta|, antiparallel between, near-parallel
  TRIAD pairs, rotations near pi on both sides of the canonical-sign
  switch, and composition chains against the accumulated bound
  n(2 gamma_4 + 2h + eps)) are met in d against the generator's mpmath
  reference; reflection rows (for example diag(1, 1, -1)) return
  Improper; a property test evaluates q.q exactly and checks delta_max
  and the canonical sign after every constructor, composition and
  inverse.
source: >-
  ADR-0020; Shepperd 1978; Shuster 1993; Black 1964; Shuster and Oh 1981;
  Markley and Crassidis 2014.
parent: null
related: [NUM-006, NUM-050, NUM-052, API-016]
notes: >-
  New 2026-12-24 (design, ROADMAP step 14). Dual derivative parts carry no
  proved bound in this scope; their rows use engineering tolerances.
  ROADMAP 14.1 (2026-12-26): every bound's proof and closed form, and the
  thresholds tau_O, tau_B, tau_E, tau_T and delta_max, in
  docs/validation/geom-error-model-14.1.md and the generator
  (tools/vectors_gen/geom_model.py); quaternion errors are measured modulo
  sign; c_q = 2 exactly (M = R + delta (R - I)). ROADMAP 14.2
  (2026-12-29): tests/vectors/geom.toml registers the thresholds, delta_max,
  the bound rows of every Rotation operation in f64 and double-double over
  tests/vectors/golden/geom_cases.csv (each Shepperd pivot, every sequence
  near gimbal lock, products near pi on both sides of the canonical-sign
  switch, 8-step chains, antiparallel and threshold between, near-parallel
  TRIAD), the calibrated degenerate to_euler round trip and the Dual rows;
  Rotation inputs are built with the #[doc(hidden)] Rotation::from_stored
  (ADR-0020 amendment of 2026-12-29).
```

### NUM-052 — Deterministic geometry results on every target

```yaml
id: NUM-052
title: "ferro-fidelity-geom results are bit-identical on every supported target for the same inputs and pinned commit"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-geom SHALL follow NUM-006's reproducibility rules: a
  fixed operation order, no FMA in this crate's source (FMA_SITES empty),
  no target-dependent dispatch; so that its results are bit-identical on
  every supported target for the same inputs, backend and pinned commit.
acceptance: >-
  Digest set GEOM hashes the outputs of every operation on the registered
  families in f64 and double-double and matches digest vectors pinned
  when the set lands, natively on x86_64 Linux and in the digest (aarch64)
  job; a source scan finds no mul_add or fma call in the crate.
source: >-
  NUM-006; ADR-0020.
parent: null
related: [NUM-006, NUM-050, NUM-051]
notes: >-
  New 2026-12-24 (design, ROADMAP step 14). The pins are regression pins
  set when the set lands (ROADMAP 14.4).
```

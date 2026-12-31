<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# API: public library API

Scope: properties every public crate API must have. Seeded only with the requirement the
workspace lint table enforces; API requirements for real crates arrive with them.

### API-001 — Safe, documented, panic-averse library code

```yaml
id: API-001
title: "unsafe is forbidden, public items are documented, and library code does not unwrap"
status: draft
criticality: high
verification: test
statement: >-
  The workspace SHALL forbid unsafe code (`unsafe_code = "forbid"`), deny
  missing documentation (`missing_docs = "deny"`) and deny `unwrap` in
  library code (`clippy::unwrap_used = "deny"`), and every crate SHALL
  inherit the workspace lint table (`[lints] workspace = true`). Tests may
  unwrap (clippy.toml).
acceptance: >-
  tools/tests/test_repo_meta.py checks the three lint levels and that every
  crate under crates/ has `[lints] workspace = true`; clippy -D warnings
  (STD-002) then enforces them.
source: >-
  FerroAstro AGENTS.md rule 5, docs/standards/rust.md, FerroAstro API-002.
parent: null
related: [STD-002, NUM-001]
notes: >-
  The test checks the configuration, not that the lints bite; FerroAstro's
  compile-fail lint canary (tools/lint_canary.py) is not carried over yet.
```

### API-002 — Special-function API, domains and special values

```yaml
id: API-002
title: "Special functions are generic over f64 and double-double, document bound and domain, and return NaN instead of panicking"
status: draft
criticality: high
verification: test
statement: >-
  Every public function of ferro-fidelity-special SHALL be callable for f64
  and DoubleDouble through one trait, SHALL state its error bound and the
  domain over which it holds in its rustdoc (matching the pre-registered
  vector), SHALL return NaN for an argument outside its mathematical domain
  or a NaN argument and never panic, and SHALL return the special values
  listed in ADR-0008. Each f64 result SHALL be the double-double result
  rounded once to nearest. Where a function's stated domain is narrower
  than its mathematical domain (for example the double-double sin, cos and
  tan, bounded only for |x| ≤ 10⁴), its rustdoc SHALL say explicitly that
  results outside the stated domain carry no stated bound, while NaN and
  infinity behaviour stays as documented.
acceptance: >-
  Unit tests check the special values of ADR-0008 exactly in both
  precisions; a property test checks that, for random inputs in each
  domain, the f64 result equals the double-double result rounded to
  nearest; a doc test per function shows the bound and domain text.
source: >-
  ADR-0008 (options A1, C1); AGENTS.md rules 3 and 5.
  Consumer requirement, issue #3 (consumer:ferroastro).
parent: null
related: [API-001, NUM-007, NUM-008, NUM-009, NUM-010, NUM-011]
notes: >-
  Outside the stated domain but inside the mathematical domain a function
  returns a value with no stated bound, documented as such. For the
  double-double sin, cos and tan of ferro-fidelity-real (|x| > 10⁴) the
  same rustdoc rule applies (maintainer answer of 2026-12-05). In
  ferro-fidelity-special the trait is the sealed `Special` (implemented for
  f64 and DoubleDouble only, so methods can be added without a breaking
  change), with free generic functions `rf`, `rc`, `rd`, `rj`; tests in
  crates/ferro-fidelity-special/tests/num007_carlson.rs
  (special_values_in_both_precisions,
  f64_is_the_double_double_result_rounded_once) and one doc test per
  function. Beyond ADR-0008's list: an infinite argument of a convergent
  integral gives +0, and an infinite argument together with a divergence
  (∞ · 0) gives NaN. Legendre's integrals (NUM-008) add ellipk, ellipe,
  ellipf, ellipeinc and ellippi with tests in
  crates/ferro-fidelity-special/tests/num008_legendre.rs
  (special_values_in_both_precisions,
  f64_is_the_double_double_result_rounded_once); beyond ADR-0008's list
  (K(±1) = +∞, E(±1) = 1): K(0) = E(0) = π/2, F, E(φ, k) and Π at φ = ±0
  are ±0, and |k| > 1, α² > 1 (principal value) and an infinite φ or α²
  give NaN. erf, erfc, Φ and Φ⁻¹ (NUM-009, NUM-010) add the free functions
  erf, erfc, norm_cdf and norm_inv (trait methods error_fn, error_fn_c,
  normal_cdf, normal_inv, named so that they cannot collide with inherent
  f64 methods) with tests in
  crates/ferro-fidelity-special/tests/num009_num010_erf_normal.rs
  (special_values_in_both_precisions,
  outside_the_domains_results_are_finite_or_documented,
  f64_is_the_double_double_result_rounded_once); beyond ADR-0008's list:
  erfc(±0) = 1, Φ(0) = ½, Φ(−∞) = 0, Φ(+∞) = 1, Φ⁻¹(−0) = −∞, NaN in
  gives NaN, erfc is +0 from x = 27.3 on and Φ saturates at 0 and 1 beyond
  |x| = 64. ln Γ and Γ (NUM-011) add the free functions ln_gamma,
  ln_gamma_signed and gamma (trait methods ln_gamma_fn, ln_gamma_signed_fn,
  gamma_fn, named so that they cannot collide with the unstable inherent
  f64 methods gamma and ln_gamma of the standard library) with tests in
  crates/ferro-fidelity-special/tests/num011_gamma.rs
  (special_values_in_both_precisions,
  outside_the_domains_results_are_finite_or_documented,
  f64_is_the_double_double_result_rounded_once); beyond ADR-0008's list
  (Γ(±0) = ±∞, Γ NaN at the negative integers and −∞, ln Γ +∞ at the
  non-positive integers): ln |Γ(±0)| = +∞, ln Γ(+∞) = Γ(+∞) = +∞,
  ln |Γ(−∞)| is NaN, the sign of Γ is −1 at −0 and NaN where Γ is NaN, Γ
  overflows to +∞ from about x = 171.62 and for 0 < x < 1/f64::MAX.
```

### API-003 — Root-finding API: generic, closure-based, always-reporting, allocation-free

```yaml
id: API-003
title: "Root finders are generic over Real, take closures, return a result that always reports the bracket, residual, evaluations and termination reason, and never panic or allocate"
status: draft
criticality: high
verification: test
statement: >-
  Every public solver of ferro-fidelity-roots SHALL be a function generic
  over T: Real taking the function as a closure (FnMut(T) -> T, or
  FnMut(T) -> (T, T) for safeguarded Newton), the bracket ends in either
  order and an options value (absolute and relative tolerance on x, an
  optional residual tolerance, an optional cap), and SHALL return a
  #[must_use] result struct holding x_hat, f(x_hat), the bracket reached
  with its end values, the evaluations used, the cap in force, the last
  point evaluated and a termination-reason enum, for every input,
  without panicking, without allocating and without a Result error
  path. Sign tests SHALL compare each value with zero (for double-double:
  the sign of the leading word, and of the trailing word when the leading
  word is zero); no solver SHALL multiply function values to test signs.
  Tolerances below the floors (2^-1022 absolute, EPSILON relative) SHALL
  be raised to the floors and the floors documented.
acceptance: >-
  The exact rows ROOTS-EVEN-ROOT-EVALS, ROOTS-EXACT-ENDPOINT-EVALS,
  ROOTS-NAN-ENDPOINT-EVALS, ROOTS-NAN-INTERIOR-BISECT-EVALS,
  ROOTS-CAP-BISECT-* and ROOTS-INVALID-INFINITE-ENDPOINT-EVALS pass in
  both precisions; ROOTS-*-TINY-SCALE-ERR passes (a product test would
  reject that bracket); a unit test calls each solver with the bracket
  ends swapped and gets the same result; a doc test per solver shows the
  result fields; the crate builds with no_std and has no alloc
  dependency (DEP-009).
source: >-
  ADR-0009; ROADMAP step 5; AGENTS.md rules 3 and 5.
  Consumer requirement, issue #13 (consumer:ferroastro).
parent: null
related: [API-001, NUM-012, NUM-013, NUM-014, DEP-009]
notes: >-
  The termination enum is #[non_exhaustive] (maintainer decision of
  2026-12-06, ADR-0009, ADR-0006 pre-0.1 stability): callers match it
  with a wildcard arm; the six reasons are fixed by this requirement.
  Sub-step 5.2 (bisect) is tested in
  crates/ferro-fidelity-roots/tests/api003_num014_behaviour.rs; beyond
  ADR-0009's rules: a cap reached before both ends are evaluated (caps 0
  and 1) reports x_hat = NaN and the input bracket with the values
  evaluated so far; a residual met at f(a) before f(b) is evaluated
  reports x_hat = a; for a non-finite end the reported cap is the
  caller's, or 0; tolerances that are negative or NaN are raised to the
  floors like zero, and +inf is lowered to TOL_MAX = f64::MAX (so
  rel·|x| is never inf·0 = NaN; an overflowing delta stops a run by width
  once it has a bracket); a negative or NaN f_tol never stops a run.
```

### API-004 — Quadrature API: generic, closure-based, always-reporting, allocation-free

```yaml
id: API-004
title: "Integrators are generic over Real, take plain or point closures, return a result that always reports value, estimate, evaluations and termination, and never panic or allocate"
status: draft
criticality: high
verification: test
statement: >-
  Every public integrator of ferro-fidelity-quad SHALL be a function
  generic over T: Real taking the integrand as a plain closure
  (FnMut(T) -> T) or a point closure receiving x with its distances to
  both ends (computed without cancellation; +inf for an infinite end),
  ends a and b (finite or infinite, in either order) and an options value
  (absolute and relative tolerance, Kronrod pair, optional evaluation
  budget, optional maximum level), and SHALL return a #[must_use] result
  struct with a #[non_exhaustive] termination enum (NUM-019), for every
  input, without panicking, without allocating and without a Result error
  path. Fixed rules SHALL return a rule sum without an error estimate.
  a > b SHALL give the bitwise negation of the result for (b, a); a == b
  SHALL give +0, estimate 0, converged and no evaluation; a NaN end SHALL
  give invalid input and no evaluation. Tolerances below the floors
  (2^-1022 absolute, 4 EPSILON relative), negative or NaN SHALL be raised
  to the floors, +inf lowered to f64::MAX, and the floors documented.
acceptance: >-
  QUAD-INVALID-NAN-END-EVALS, QUAD-EQUAL-ENDS-EVALS and
  QUAD-REVERSED-MISMATCHES in both precisions; the point-closure rows
  (APSIDAL1-3, BJL06, BJL07) pass; a doc test per integrator shows the
  result fields; the crate builds with no_std and has no alloc dependency
  (DEP-010); integrate_with_workspace accepts a caller slice of any
  length >= 2.
source: >-
  ADR-0010; ADR-0009 and API-003 (the result-type pattern); AGENTS.md
  rules 3 and 5.
  Consumer requirement, issue #21 (consumer:ferroastro).
parent: null
related: [API-003, NUM-016, NUM-017, NUM-018, NUM-019, DEP-010]
notes: >-
  The termination enum is #[non_exhaustive] (ADR-0006 pre-0.1 stability,
  as API-003). The default workspace of integrate is a stack array of 256
  segments, kept at 256 because a larger stack array is a problem for
  no_std and wasm32 (maintainer decision of 2026-12-06); cases that need
  more (the double-double two-sided inverse-square-root case needs 1024)
  use integrate_with_workspace with the caller's slice, so a std caller
  may pass a Vec's slice. The fixed rule (gauss_legendre_rule, ROADMAP
  6.2; choices accepted by maintainer decision of 2026-12-06) maps an
  infinite interval by the F1 map of ADR-0010 (x = a + (1 - s)/s,
  (-inf, inf) split at 0, 2n evaluations); slices of different lengths,
  or a node whose abscissa is not strictly inside the interval (plain
  closure: x equal to a finite end; point closure: a distance not
  positive; either: x not finite), give value and abs_sum NaN with no
  evaluation; a NaN or infinite value of f propagates into the value as
  NaN or another non-finite value (an infinity becomes NaN through the
  Neumaier sum), since a rule sum has no termination reason. The fixed
  Gauss–Kronrod rule (gauss_kronrod_rule, ROADMAP 6.3) follows the same
  input rules and returns (K as a RuleSum, G). Choices of the adaptive
  driver (ROADMAP 6.3) that ADR-0010 leaves open: heap ties go to the
  lower piece, then the lower end (a, or s = 0 on a ray), then the smaller
  offset; before a bisection every node of both halves is checked to be
  strictly inside (as for the fixed rules), and a half that fails is
  reported as IntervalResolution, like the half-width limit (this
  reaches only rays at a non-zero finite end and intervals of a few ulps,
  no registered run); the same failure in the first application, a
  workspace shorter than the pieces (CapacityExhausted) and a budget below
  the first application (EvaluationBudget) report value NaN, estimate
  +inf and no evaluation; an overflow of a segment's sums from finite
  values of f stops the run as NonFiniteValue; on a ray the Jacobian 1/s^2
  is applied as two divisions, so that f = 0 stays 0 where 1/s^2
  overflows; InvalidInput reports estimate +inf. Review of 6.3: when every
  segment is finite but the sum I_hat or E_hat is not (an overflow), the
  run stops with NonFiniteValue and reports that sum (a NaN E_hat as
  +inf), instead of bisecting on (a value of +inf would otherwise meet
  tau = +inf); a plain closure is never evaluated at an x that rounds to a
  finite end, so near a large finite end (f64: the ray from 1e14) it stops
  with IntervalResolution, even with no evaluation, and the documentation
  recommends WithDistances; a point closure may receive x equal to a
  finite end, its distances positive. Choices of tanh-sinh (ROADMAP 6.4)
  that ADR-0010 leaves open: the nodes of each level are fixed before f
  is called, once per run: K, the last k with q >= EPSILON^2 at the top
  level min(max_level, 29), is found by bisection, and level m uses the k
  <= K >> (top - m) (the per-node q test whenever q is monotone in t, so
  the default budget, the node count of max_level times the pieces, is
  exact); per side the last node strictly inside is found the same way
  (the end test is monotone in the distance) and every node is checked
  again before f is called, a refused node ending that side; the
  outermost term of the estimate is the one of the outermost node
  evaluated on each side at that level (as the calibration model); the
  interval-resolution test after max_level sums the outermost terms of the
  cut sides only; S_m = h (hw T_m) per piece, the pieces added by
  Neumaier summation, (-inf, 0] first; level 0 has no estimate, so a stop
  after it reports estimate +inf; a stop before level 0 completes reports
  value NaN, estimate +inf and level 0; the order of the tests is budget
  (a level that does not fit is not started), then a piece center that is
  not strictly inside (IntervalResolution, no evaluation), NaN or +-inf
  from f (the last completed level is reported, last_x the point), an
  overflow of S_m or E_m (NonFiniteValue at that level), convergence from
  level 3; by an implementation limit a level above 29 is never started:
  it is counted as more nodes than any u32 budget, whatever its end cuts
  (without cuts level 30 has more than u32::MAX nodes; with heavy cuts it
  might fit), so it ends the run as EvaluationBudget, and the default
  budget saturates; an overflow reported as NonFiniteValue may carry the
  value NaN rather than +-inf (an infinite term inside a Neumaier sum, for
  example f = 1 on [-MAX, MAX]); with a plain closure the end test also
  applies to the finite end of a ray (the model tests finite pieces only;
  no registered run differs); subintervals is the number of pieces, 0 for
  equal ends. The calibration model tools/quad_calibration.py follows the
  implementation on two of these choices since the golden-change PR of
  2026-12-06 (maintainer decision): the interval-resolution test after
  max_level sums the outermost terms of the cut sides only, and the
  estimate after level 0 alone is +inf. No registered row changed.
```

### API-005 — Least-squares API: generic, slice-based, always-reporting, allocation-free

```yaml
id: API-005
title: "Least-squares, Cholesky and eigen entry points are generic over Real, take column-major caller slices and a caller workspace, return a result with a status for every input, and never panic or allocate"
status: draft
criticality: high
verification: test
statement: >-
  Every public entry point of ferro-fidelity-lsq SHALL be a function
  generic over T: Real taking matrices as column-major caller slices with
  their dimensions, the outputs and a workspace of reals and indices as
  caller slices (sizes given by public functions), and SHALL return a
  #[must_use] result struct with a #[non_exhaustive] status enum, for
  every input, without panicking, without allocating and without a Result
  error path. The least-squares solver SHALL read the design and data
  without modifying them and SHALL report the raw residual of every row,
  including rows of weight 0; Cholesky and the eigen-solver SHALL read only
  the upper triangle of their symmetric input.
acceptance: >-
  The exact behaviour rows of tests/vectors/least-squares.toml in both
  precisions; a doc test per entry point shows the result fields; a test
  passes slices one element short of every required length and gets the
  status, not a panic; the crate builds with no_std and has no alloc
  dependency (DEP-011).
source: >-
  ADR-0011; ADR-0009 and ADR-0010 (the result-type pattern); AGENTS.md
  rules 3 and 5.
  Consumer requirement, issue #32 (consumer:ferroastro).
parent: null
related: [API-003, API-004, NUM-021, NUM-022, NUM-024, NUM-025, DEP-011]
notes: >-
  The status enums are #[non_exhaustive] (ADR-0006 pre-0.1 stability). Maintainer
  decisions of ADR-0011 (relayed 2026-12-06): the default rank tolerance
  is max(m, n) EPSILON (DP-1, Q1a); a rank-deficient solve returns the
  basic solution with status RankDeficient, minimum-norm deferred (DP-4,
  Q4a); the eigen-solver returns DimensionTooLarge for n > 64 (DP-3,
  Q3a); the FullRank / IllConditioned boundary uses the derived eps_T of
  ADR-0011 Appendix A (DP-2, Q2b).
```

### API-006 — Fixed-point API: its own sealed trait, explicit operations, no panics

```yaml
id: API-006
title: "Fixed<I, F> and UFixed<I, F> sit behind their own sealed FixedPoint trait, never implement Real, have no operator overloads, and never panic or allocate"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-fixed SHALL expose the signed Fixed<I, F> and unsigned
  UFixed<I, F> Q formats (W = I + F <= 64 bits; I counts the sign bit of a
  signed format and SHALL be at least 1, so that Fixed<0, F> fails to
  compile; UFixed needs W >= 1) through a sealed FixedPoint trait of its
  own carrying the format constants (INT_BITS, FRAC_BITS, WIDTH, SIGNED,
  MIN, MAX, ZERO, EPSILON = one LSB = 2^-F (0 for Fixed<1, 0>)), raw-integer constructors and accessors, the operations of NUM-028
  and the conversions of NUM-029, each with the rounding mode as an
  explicit argument where one applies. The types SHALL NOT implement
  ferro-fidelity-real's Real trait or any arithmetic operator trait (Add,
  Sub, Mul, Div, Neg and their assigning forms), and no public function
  SHALL panic or allocate on any input.
acceptance: >-
  A test pins the worked example: Q15 = Fixed<1, 15> has WIDTH 16, raw
  MIN -2^15 (value -1), raw MAX 2^15 - 1 (value 1 - 2^-15) and EPSILON
  2^-15; UFixed<0, 16> has raw MIN 0, raw MAX 2^16 - 1 (value 1 - 2^-16)
  and EPSILON 2^-16; Fixed<1, 0> holds exactly {-1, 0}. A compile_fail
  doc test (error E0080) shows that Fixed<0, 8> does not compile. A test
  calls every public method on the extremes (MIN, MAX, zero, one
  LSB) of formats of 1, 8, 32 and 64 bits, signed and unsigned, with every
  mode, without a panic; a source scan of the crate finds no `impl` of an
  operator trait, no `extern crate alloc` or `std`, no `unwrap`/`expect`/
  `panic!` in library code; a doc test per family shows the use. The
  compile-fail test that Fixed<I, F> does not satisfy a Real bound
  belongs to the oracle crate (L3, ADR-0007 Confirmation) and is not part
  of this acceptance until that crate exists.
source: >-
  ADR-0007 and its 2026-12-12 amendment (proposed); AGENTS.md rules 3 and 5.
parent: null
related: [API-001, NUM-027, NUM-028, NUM-029, DEP-012]
notes: >-
  FixedPoint is sealed so that the generic requantization and widening
  multiply may rely on the format shape of their type arguments; the
  Rounding enum is #[non_exhaustive] (ADR-0006 pre-0.1 stability) so that
  further modes can be added. EPSILON follows the name of Real::EPSILON
  (the spacing of the values; for fixed point absolute and uniform); it is
  zero for Fixed<1, 0>, whose range {-1, 0} does not contain 2^-0 = 1.
```

### API-007 — Dual-number backend API and its conventions

```yaml
id: API-007
title: "Dual<R, N> implements Real for every R: Real, documents what leaves Real, registers its non-differentiable conventions, provides chunked Jacobians, and never panics or allocates"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-dual SHALL provide Dual<R: Real, const N: usize> (N >= 0)
  implementing ferro-fidelity-real's Real, with constructors for constants,
  seeded variables and explicit derivative parts, accessors for value and
  derivatives, and a helper that computes an n x m Jacobian into a caller
  slice in ceil(n/N) evaluations. Constants and from_* conversions SHALL
  have zero derivatives; to_f64 and to_parts SHALL return the value part's
  conversion and drop the derivatives; comparisons, total_cmp, is_finite
  and is_nan SHALL act on the value part only; NAME SHALL be "dual". The
  conventions at non-differentiable points of ADR-0013 (abs at ±0, max/min
  ties including equal nonzero values (derivatives of the first
  argument), floor, round, rem_euclid, sqrt at +0, hypot(0, 0),
  atan2(0, 0), acos/asin/acosh/atanh at their domain ends, powi and powf
  with exponent 0, powf at base 0 and at negative base with dy != 0, the
  logarithms at their poles) SHALL hold as registered, after zero-direction
  terms are skipped (NUM-035). powi SHALL handle n = i32::MIN without
  integer overflow (x^(n-1) as powi(x, n)/x). No public function SHALL
  panic or allocate.
acceptance: >-
  Behaviour rows DUAL-CONV-* (exact) for every convention, f64 and
  double-double; tests that constants and conversions carry zero
  derivatives, that to_f64/to_parts equal the value part's, that
  comparisons ignore derivatives; the Jacobian helper equals column-wise
  seeding for n in {1, N, N + 1, 3N}; a test calls every method on extreme
  inputs (±0, ±∞, NaN, subnormals, max finite; powi with n in {0, 1, -1,
  i32::MAX, i32::MIN}) without a panic, and the row DUAL-CONV-POWI-MIN; a source
  scan finds no extern crate alloc, no unwrap/expect/panic! in library code;
  a doc test shows a Jacobian computed through generic Real code.
source: >-
  ADR-0013; ADR-0002 and its 2026-12-13 amendment; AGENTS.md rule 5.
parent: null
related: [API-001, NUM-034, NUM-035, DEP-013]
notes: >-
  New 2026-12-13. Paths that leave Real drop derivatives silently by
  design (ADR-0013 C1); consumers cross-check by central differences.
  ROADMAP 11.2 (2026-12-21): the 51 DUAL-CONV-* rows are registered in
  tests/vectors/dual.toml, each for f64 and double-double (issue #26 fixed
  first, founder decision 2026-12-20), with the case in a fixed
  parseable form in its notes; DUAL-CONV-POWI-MIN among them. ROADMAP
  11.3 (2026-12-21): every DUAL-CONV-* row holds on the crate in both
  backends; the other acceptance clauses are tests in
  crates/ferro-fidelity-dual/tests/api007_conventions.rs and the crate's
  doc test. The helper is jacobian_chunked(f, x, xd, yd, jac): f(xd, yd)
  evaluates on the caller's dual work slices xd (length n) and yd (length
  m), every output reset to 0 before each evaluation, and jac (length
  m·n) is row-major, jac[i·n + j] = ∂f_i/∂x_j (the work slices keep it
  free of allocation; ADR-0013 amendment of 2026-12-21).
```
### API-008 — Oracle API: named measures, report-only sweeps, no panics

```yaml
id: API-008
title: "The oracle exposes its measures under names that state their definition, sweeps that report and never assert, never panics on non-finite input, and confirms that fixed point is not Real"
status: draft
criticality: medium
verification: test
statement: >-
  ferro-fidelity-oracle SHALL provide the measures of NUM-037 as free
  functions named ulps_binade, signed_ulps_binade, ulps_spacing, rel_u2,
  signed_rel_u2, lsb_error, signed_lsb_error and lsb_error_f64, whose
  documentation states the definition and that ulps_binade is not the IEEE
  spacing; it SHALL re-export astro-float's BigFloat at its pinned version.
  Sweep functions SHALL return a report (the largest measure, the input
  that produced it, the input count and the NaN count; per rounding mode
  for fixed point) and SHALL NOT assert; they SHALL be exhaustive for unary
  fixed-point kernels up to 16 bits and binary kernels up to 8 bits, and
  otherwise take a caller grid or SplitMix64 draws. No public function
  SHALL panic on NaN, infinite or zero input. A compile_fail doctest SHALL
  show that Fixed<1, 15> and UFixed<0, 16> do not satisfy a Real bound
  (ADR-0007 Confirmation).
acceptance: >-
  Tests call every measure on NaN, ±inf, ±0 and subnormal inputs without
  a panic; a test checks that each sweep's report equals the measures
  recomputed one by one, and that exhaustive sweeps visit every input; the
  compile_fail doctest is present and (on nightly rustdoc) fails with
  E0277; a source scan finds no unsafe and no unwrap/expect/panic! in
  library code.
source: >-
  ADR-0014; ADR-0007 (Confirmation); AGENTS.md rule 5.
parent: null
related: [API-006, NUM-037, DEP-014]
notes: >-
  New 2026-12-14. The public API exposes astro-float's BigFloat, so an
  astro-float upgrade is an API change and takes the golden-change route.
```

### API-009 — ODE API: generic, slice-based, always-reporting, allocation-free

```yaml
id: API-009
title: "integrate is generic over Real, takes the system, state, options, caller workspace and an observer as caller-owned values, returns a result that always reports t, counters, last step, last error norm and termination, and never panics or allocates"
status: draft
criticality: high
verification: test
statement: >-
  The public entry point of ferro-fidelity-ode SHALL be a function generic
  over T: Real taking a caller system (rhs reporting Ok or Failed; a
  Jacobian for sensitivities), t0, the state y (with Phi and S when
  sensitivities are requested) as a caller slice updated in place, t_end,
  an options value (method, scalar or per-component absolute and relative
  tolerances, optional h0, h_min, h_max, step budget and consecutive-
  rejection limit, dense output, sensitivities None, Stm or StmAndParams
  with the error norm Excluded by default or Included), a caller workspace
  slice of the length given by a public workspace_len function, and a step
  observer (accepted steps, output times, events). It SHALL return a
  #[must_use] result struct (t, steps_accepted, steps_rejected,
  rhs_evaluations, h_last, error_norm_last as f64, termination) with a
  #[non_exhaustive] termination enum (Reached, TerminalEvent, StepBudget,
  RejectionLimit, StepSizeUnderflow, RhsFailed, NanEncountered,
  NonFiniteValue, InvalidInput, SpanOverflow) for every input, without
  panicking, without allocating and without a Result error path. Invalid
  input (negative or NaN tolerances, NaN or infinite t0, t_end, y0 or h0,
  h0 = 0 or of the wrong sign, h_min > h_max, a slice of the wrong length)
  SHALL give InvalidInput before any evaluation of f; t_end = t0 SHALL give
  Reached with no evaluation and y unchanged; in fixed-step mode a span
  t_end - t0 that is not finite SHALL give SpanOverflow with no evaluation
  and y unchanged (ADR-0012 as amended 2026-12-19); t_end < t0 SHALL
  integrate backward. A NaN among the values of f SHALL give
  NanEncountered and an infinity among them NonFiniteValue, f's values
  checked before the new state. max_steps None SHALL mean the registered default budget
  (ODE-CTRL-DEFAULT-MAX-STEPS); max_consecutive_rejections None SHALL mean
  no limit. A Checkpoint SHALL hold everything the controller needs to
  continue a run bit for bit (NUM-033).
acceptance: >-
  The behaviour rows of tests/vectors/ode.toml (ODE-*-BEHAV-*, exact) in
  both precisions; a doc test shows the result fields; a test passes every
  slice one element short of its required length and gets InvalidInput,
  not a panic (ODE-BEHAV-WRONG-LENGTH-MISMATCHES); the crate builds with
  no_std and has no alloc dependency (DEP-015).
source: >-
  ADR-0012 (API sketch, Error control, Determinism); ADR-0009, ADR-0010
  and ADR-0011 (the result-type pattern); AGENTS.md rules 3 and 5.
  Consumer: FerroAstro ADR-0020, NUM-026 to NUM-029 (PR #84).
parent: null
related: [API-003, API-004, API-005, NUM-030, NUM-031, NUM-032, NUM-033, DEP-015]
notes: >-
  New 2026-12-18 (ROADMAP 10.2), with the vector file, as ADR-0012's
  Confirmation plans. Names in ADR-0012's sketch may change in review;
  fields and reasons may not. The termination enum is #[non_exhaustive]
  (ADR-0006 pre-0.1 stability). The precedence of f's values over the new
  state and the StepSizeUnderflow threshold are registered in 10.2
  (ADR-0012 as amended 2026-12-18); the last step, landing on t_end, is
  never tested for underflow (ADR-0012 as amended 2026-12-19, review of
  PR #75). In frozen-step mode the last step is the N-th or, earlier, the
  first whose size would reach or pass t_end; the remaining sizes are not
  used (ADR-0012 as amended 2026-12-23, issue #82; rows
  ODE-*-BEHAV-FROZEN-*).
```

### API-010 — FFT API: generic, plan and work in caller slices, in place, never panics or allocates

```yaml
id: API-010
title: "The FFT is generic over Real, builds its plan into a caller plan slice, transforms split real and imaginary caller slices in place with a caller work slice, returns a Result for invalid input before any write, and never panics or allocates"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-fft SHALL provide, for T: Real, public functions giving
  the plan length and the work length for n (n and 0 for n = 2^k; 3m + 2n
  and 2m otherwise, m the Bluestein convolution length; none for n = 0 or
  n above the limit), a plan constructor taking n, a caller plan slice and
  a caller work slice (scratch for B; empty for n = 2^k), and forward (unscaled) and inverse (scaled by 1/n) transforms in place on
  split real and imaginary caller slices with a caller work slice
  (ADR-0015; founder decision Q4). Invalid input (n = 0, n above 2^30 for
  n = 2^k or above 2^29 otherwise, slices of unequal or wrong length, a
  plan or work slice too short) SHALL return a #[non_exhaustive] FftError
  before any write. n = 1 SHALL be the identity; a power-of-two plan SHALL
  accept an empty work slice. The plan SHALL expose input_limit, the
  no-overflow limit on max |x_j| of ADR-0015 (MAX/(2n) for radix-2;
  MAX/(2·sqrt(2)·Ĝ_n·m·n) for Bluestein, Ĝ_n from the plan's own B̂,
  computed in round to nearest and multiplied by (1 - 2^-48), so that it
  never exceeds the exact limit and is within 2^-45 of it; ADR-0015
  amendment of 2026-12-22, F-4). NaN and infinities SHALL propagate by IEEE
  arithmetic without a panic. No public function SHALL panic or allocate.
acceptance: >-
  Behaviour rows (exact) for every error case, with a check that no slice
  is written on error (FFT-ERRORS-NO-WRITE-MISMATCHES), and for the length
  functions at the limits (FFT-LEN-FUNCTIONS-MISMATCHES); the input-limit
  rows FFT-<B>-N<n>-INPUT-LIMIT; FFT-NONFINITE-NO-PANIC-MISMATCHES; a
  test calls every function with NaN, infinite, zero and
  subnormal data without a panic, for both algorithms; a doc test shows a
  forward and inverse round trip for a length that is not a power of two;
  a source scan finds no extern crate alloc and no unwrap, expect or
  panic! in library code.
source: >-
  ADR-0015 (API; F1); AGENTS.md rule 5.
parent: null
related: [API-001, NUM-040, DEP-016]
notes: >-
  New 2026-12-21. Names are a sketch in ADR-0015 and may change in review;
  behaviour may not. ROADMAP 8.2 (2026-12-22): rows registered in
  tests/vectors/fft.toml; input_limit's rounding settled by ADR-0015's
  amendment (F-4, review of PR #91: NUM-006 allows round to nearest only).
  ROADMAP 8.3 (2026-12-22): the constructor also takes the work slice
  (ADR-0015 amendment of 2026-12-22, the crate: B in double-double needs
  4m binary64 words for an f64 plan, more than the plan slice's 3m + 2n
  when m > 2n); plan_len and work_len are unchanged. Implemented by
  ferro-fidelity-fft, tested by tests/api010_num040_exact.rs,
  num040_plan.rs and num040_properties.rs.
```
### API-011 — RNG API: caller-owned streams, random access, never panics or allocates

```yaml
id: API-011
title: "The RNG exposes its block function and caller-owned streams with O(1) positioning, generic uniform and normal conversions, an integer-in-range draw that returns a Result, and never panics or allocates"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-rng SHALL provide the block function of ADR-0016 as a
  public pure function of (counter, key); a stream value owned by the
  caller, built from a key and a counter and positioned at any word in
  O(1); two key constructors, the direct key (seed, stream index) and a
  key derived from a seed and a stream index by SplitMix64 as ADR-0016
  specifies (a pure, injective function with no shared state); f64 and double-double uniform conversions generic over T: Real;
  an integer draw in [0, s), 1 <= s < 2^64, that returns a #[non_exhaustive] RngError for
  s = 0 before any change of the stream's state; and normal variates as
  ADR-0016 decides (Box–Muller). The 256-bit counter SHALL
  wrap after 2^256 blocks without a panic. No public function SHALL panic
  or allocate.
acceptance: >-
  Key-derivation rows (SplitMix64 known answers and injectivity);
  behaviour rows for the error case (no change of state), the counter carry
  across all four words and the wrap, and positioning equal to stepping; a
  test calls every function at the boundaries without a panic; a source
  scan finds no extern crate alloc and no unwrap, expect or panic! in
  library code.
source: >-
  ADR-0016 (API; G1); AGENTS.md rule 5.
parent: null
related: [API-001, NUM-042, DEP-017]
notes: >-
  New 2026-12-23. Names are a sketch in ADR-0016 and may change in review;
  behaviour may not. Both key forms by founder decision Q2 (2026-12-23).
  The two forms share one key space (Key::new(S(s), S(t)) equals
  Key::from_seed(s, t)); the crate documents "use one key form per
  application" (ADR-0016). The integer draw covers 1 <= s < 2^64.
  ROADMAP 9.2 (2026-12-23): registered in tests/vectors/rng.toml (key,
  stream, word-count, table, empty-range and behaviour rows); normal_pair
  takes u1 on (0, 1] from the first word (two in double-double) and u2 on
  [0, 1) from the next (ADR-0016 amendment of 2026-12-23, ROADMAP 9.2).
  The same amendment adds the word-level forms uniform_from_words and
  normal_from_words (the stream functions are them applied to the stream's
  next words) and the #[doc(hidden)] pub functions philox4x64_rounds and
  splitmix64_s that the registered rows test. ROADMAP 9.3 (2026-12-23):
  implemented in crates/ferro-fidelity-rng; RngError has EmptyRange and,
  for the word-level forms, WordsShort and Unsupported; a public Interval
  enum with uniform_in; doc-hidden lemire_threshold and uniform_numerator
  for the rows (ADR-0016 amendment for 9.3). Unsupported is returned only
  by the doc-hidden uniform_numerator (a width other than 53, 106 or 113
  bits), never by a supported function. Every public function is
  called at its boundaries without a panic (api011_boundaries.rs); the
  source scan of DEP-017's repository check finds no alloc, unsafe,
  unwrap, expect or panic! in library code.
```

### API-012 — Vector harness API: lookup by id, typed getters, golden tables, digest primitives and recipes

```yaml
id: API-012
title: "ferro-fidelity-vectors loads each vector file lazily once per process, returns rows by id and groups by prefix with a stated count, parses values exactly, checks golden tables against their pins, and provides one shared set of digest primitives with a named recipe per crate"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-vectors SHALL provide: each tests/vectors/<file>.toml
  parsed lazily, once per test process; a row lookup that panics naming
  the file and id when absent; a prefix lookup that panics unless exactly
  the stated number of rows match; typed getters for the value spellings
  the files use (TOML integer and float, decimal-integer string of any
  length, decimal real string returned as checked text) and for
  tolerances, panicking with file, id and field on a missing field or a
  wrong type; exact parsers, each rejecting any other spelling, of
  binary64 in float.hex() form, of raw-bit binary64 (f64: and 16 hex
  digits, every bit pattern including infinities and NaNs kept bit for
  bit) and of hex u64 and u128 integers of any width; a reader of the
  golden-table container for the format ids ferro-fidelity-golden-csv/1,
  ferro-fidelity-dual-csv/1, ferro-fidelity-fft-csv/1 and
  ferro-fidelity-rng-csv/1, with a cell getter for every spelling of
  ADR-0018's mechanical cell survey (text, empty or placeholder, decimal
  integers, hex u64 and u128, float.hex and raw-bit binary64, double-word
  column pairs, decimal reals as checked text, semicolon lists of values
  or hi:lo double words, space-separated 16-digit u64 words) and a check
  of row count and SHA-256 against a pin row, panicking on any other
  format id; the digest
  primitives of ADR-0018 (raw bytes and text, u8, u32, u64, i128, u128, a
  tag byte, a single binary64 word with NaN canonicalised and the sign of
  zero kept, a double word, lists with no prefix or a u64 length prefix,
  counted and uncounted names), writing to SHA-256 or to a byte buffer;
  one named recipe per crate fixing that crate's framing choices; the
  digest as a decimal big-endian integer, checked against a digest row
  with or without a run-count row; SplitMix64; and SHA-256 counter-mode
  test words.
acceptance: >-
  The crate's own tests (ROADMAP 3.1c) against the pre-registered rows of
  tests/vectors/vectors-harness.toml: every getter on every value spelling
  present in the vector files; the parser edge cases (float.hex, raw bits
  with infinities and NaN payloads, hex integers at their widths); every
  cell getter on every spelling of the survey, with a tools/ check that
  reclassifies every cell of every committed golden table by column and
  fails on a spelling no getter covers; every committed golden table read
  and checked against its pin; every primitive and recipe
  against its framed-sample SHA-256; negative controls (missing id, wrong
  type, wrong count, unknown format id, wrong SHA-256) each panic with the
  named file, id and field. Each recipe reproduces its crate's current
  digest pins (at the latest in that crate's migration).
source: >-
  ADR-0018 (API, revisions of 2026-12-23); ADR-0003; TST-006.
related: [TST-007, DEP-018, NUM-006]
notes: >-
  New 2026-12-23 (design, ROADMAP step 3); revised the same day after a
  refuting check. The harness returns binary64 values, double words and
  integers, not workspace types, so it depends on no workspace crate
  (DEP-018). ROADMAP 3.1a (2026-12-24): the generator's model fixes the
  exact spellings (lowercase hex, signed exponents, no leading zeros)
  and makes each recipe refuse items its crate never hashes and each
  primitive refuse a value outside its Rust type (ADR-0018 amendment of
  2026-12-24).
```

### API-013 — Battery API: word sources, registered batteries, reports, never panics

```yaml
id: API-013
title: "The battery takes any word source, runs registered batteries at progressive sizes and returns a report of per-statistic records and verdicts, and never panics"
status: draft
criticality: medium
verification: test
statement: >-
  ferro-fidelity-battery SHALL expose a word-source trait, a battery built
  from registered parameters, a run over a list of sizes that returns a
  report with, per statistic, its value, pR = P[X >= x] and pL = P[X <= x]
  as ln p with their error bounds, its class and its verdict, and the
  first size at which anything fails; every
  error SHALL be a value, and no input SHALL cause a panic.
acceptance: >-
  Tests drive the battery from ferro-fidelity-rng streams (raw words, f64
  and double-double uniforms, below, normal variates through norm_cdf) and
  from the canary sources, and check the report's fields against the
  registered rows; error inputs return errors.
source: >-
  ADR-0017 (API sketch; founder decisions 2026-12-23).
parent: null
related: [API-011, TST-008, DEP-019]
notes: >-
  New 2026-12-23 (design, ROADMAP step 12). The crate is not published
  (publish = false), so this API is internal tooling, not a semver surface.
```

### API-014 — Interpolation API: caller-owned buffers, explicit range policy, never panics or allocates

```yaml
id: API-014
title: "ferro-fidelity-interp takes caller-owned buffers, validates before writing, makes extrapolation explicit, and never panics or allocates"
status: draft
criticality: medium
verification: test
statement: >-
  ferro-fidelity-interp SHALL expose polynomial evaluation with
  derivatives, a barycentric Lagrange interpolant, a confluent Hermite
  interpolant returning the value and derivatives, natural and clamped
  cubic splines returning the value and first and second derivatives, and
  bilinear grid interpolation returning the value and both first partials;
  all storage SHALL be caller-owned; every input SHALL be validated before
  any write; evaluation outside the data range SHALL be an error unless the
  caller opts in; every error SHALL be a value, and no input SHALL cause a
  panic or an allocation.
acceptance: >-
  Tests cover every error variant (empty input, length mismatch, short
  buffer, non-increasing knots or axes, duplicate nodes with +0 and -0
  equal, zero multiplicity, non-finite nodes or abscissae under either
  domain, span overflow, barycentric weight or intermediate range, out of
  range, too many derivatives) and check that no output buffer is written
  on error; a seeded no-panic property test of at least 1e5 random inputs
  per entry point, including non-finite values and short buffers, returns
  Ok or Err and never panics; the wasm32 builds without alloc succeed.
source: >-
  ADR-0019 (API sketch).
parent: null
related: [API-010, API-011, NUM-046, DEP-020]
notes: >-
  New 2026-12-24 (design, ROADMAP step 13).
```

### API-016 — Geometry API: Copy values, errors as values, one documented convention

```yaml
id: API-016
title: "Vec3, Mat3 and Rotation are Copy, generic over Real, no_std without alloc, never panic, return errors as values and document one rotation convention"
status: draft
criticality: medium
verification: test
statement: >-
  ferro-fidelity-geom SHALL expose Vec3, Mat3 and Rotation as Copy types
  generic over Real (so f64, double-double and Dual work), without alloc
  or unsafe; every fallible constructor SHALL return a Result with the
  non-exhaustive GeomError; no input SHALL cause a panic; and the crate
  documentation SHALL state the rotation convention, the composition
  order of then, the canonical sign and the gimbal-lock and antiparallel
  rules of ADR-0020; the kinematics functions SHALL act on raw quaternion
  4-tuples, never normalised or canonicalised.
acceptance: >-
  Tests instantiate every operation with f64, the double-double backend
  and Dual; behaviour rows of tests/vectors/geom.toml check each GeomError
  (zero, non-finite, non-orthonormal, improper (a reflection such as
  diag(1, 1, -1)), parallel, out of range) and the degenerate flags, and
  that the kinematics return their raw input sign; a property test over arbitrary bit patterns finds no
  panic; a doc test shows a.then(b).apply(v) = b.apply(a.apply(v)).
source: >-
  ADR-0020 (API, conventions); FerroAstro ADR-0021 D-10 (the request).
parent: null
related: [API-011, NUM-050, NUM-051, DEP-022]
notes: >-
  New 2026-12-24 (design, ROADMAP step 14; founder decisions 2026-12-24:
  B1, C1, E1). ADR-0019 uses API-014. ROADMAP 14.2 (2026-12-29): the
  behaviour rows of tests/vectors/geom.toml over
  tests/vectors/golden/geom_behaviour.csv (known answers, every GeomError,
  the branch and threshold rules, the raw sign of the kinematics), the
  no-panic and Dual value rows; the rows build Rotation inputs with
  Rotation::from_stored, a #[doc(hidden)] constructor that keeps the given
  components unchanged (ADR-0020 amendment of 2026-12-29).
```

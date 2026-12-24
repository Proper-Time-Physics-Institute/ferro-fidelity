---
status: proposed
date: 2026-12-05
decision-makers: ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Elementary and special functions

## Context and Problem Statement
The maintainer's decision record of 2026-12-06 (issue #2), with FerroAstro's consumer requirement
(issue #3, `consumer:ferroastro`), makes elementary and special functions
the first numerics package after the move of `ferro-fidelity-real` (ROADMAP step 4, package A of
FerroAstro's solvers scoping proposal). It fixes three things this ADR builds on: (1) tighten and
extend the double-double functions, add special functions with stated bounds, and remove the
dependence of the f64 path on the platform libm; (2) reference values come from `astro-float` at
test time where it has the function, otherwise from golden values generated once by an external
arbitrary-precision tool and committed with full provenance; the library itself runs only in
Rust; (3) bounds are pre-registered and property-tested, proved bounds are added function by
function where a published proof exists, and there is no interval or directed-rounding arithmetic.

Today `ferro-fidelity-real` (L0) has, for double-double, its own `sin`, `cos`, `atan2`, `asin`,
`acos`, `exp`, `exp_m1`, `ln`, `ln_1p` and `powf` (`src/dd_math.rs`) with pre-registered
engineering bounds of 128 u² (256 u² for `powf`), u = 2⁻⁵³, tested against astro-float
(`tests/vectors/real-backends.toml`, NUM-002). The f64 functions are the platform's (`std`) or the
pure-Rust `libm` crate's (feature `libm`), so f64 results that pass through `sin` or `exp` may
differ by ulps between platforms. The trait has no `tan`, `atan`, hyperbolic functions, `cbrt`,
`exp2`, `log2` or `log10`, and the workspace has no special function.

This ADR decides where the functions live, which come first, how the f64 path becomes portable,
which oracle checks which function, and how bounds are stated and later proved. It writes no code:
the requirements (NUM-004 to NUM-011, API-002, DEP-008, TST-006) and the bounds
(`tests/vectors/elementary-functions.toml`, `tests/vectors/special-functions.toml`) are
pre-registered with it, before any implementation exists.

## Decision Drivers
* Every function states its bound and domain and is checked against an independent oracle
  (AGENTS.md rule 3); nothing claims more precision than a source or an operation count supports.
* Bit-identical results across supported targets for the same inputs and the same pinned commit
  (both consumers rely on reproducible bits).
* The layering of ADR-0001: no upward dependency, no cycle; L0 and L1 stay `no_std` and build for
  wasm32 (DEP-003).
* One algorithm to verify per function and precision, generic over `Real` where possible
  (ADR-0002).
* Clean room (ADR-0004, rule 7): algorithms from papers, the NIST DLMF and permissively licensed
  code only.
* Bounded maintenance: growth only on a decision or a filed requirement.

## Considered Options

### A. Crate layout
* **A1. Elementary functions stay in `ferro-fidelity-real` (L0) as `Real` methods; a new L1 crate
  `ferro-fidelity-special` holds the special functions.**
* A2. Everything in `ferro-fidelity-real`.
* A3. Everything in a new L1 crate, including the elementary functions now in `dd_math.rs`.
* A4. One L1 crate per family (`-erf`, `-gamma`, `-elliptic`).

### B. The f64 elementary path
* B1. Keep today's split: `std` (platform libm) by default, the `libm` crate under `no_std`.
* **B2. The pure-Rust `libm` crate always, under every feature set, pinned to an exact version.**
* B3. Own f64 implementations, generic over `Real`.
* B4. Correctly rounded implementations for every function (CORE-MATH-style).
* B5. B2 by default plus an opt-in feature that restores the platform libm for speed.

### C. The f64 special functions
* **C1. Evaluate the double-double kernel and round once to binary64.**
* C2. Separate f64 algorithms (for example the `libm` crate's `erf`, `erfc`, `tgamma`, `lgamma_r`,
  or Cody's rational approximations).

### D. Oracles
* **D1. astro-float at test time for every function it has, or that a short exact identity
  reduces to functions it has; committed golden tables from mpmath for the rest.**
* D2. Golden tables for everything.
* D3. Oracles written in astro-float for every function, including series for erf and Γ.

### E. Assurance
* **E1. Pre-registered tested bounds now; a proved bound replaces a tested one function by function
  when a published or machine-checked proof covers the implemented algorithm including rounding.**
* E2. Wait for proofs before shipping.
* E3. Interval or directed-rounding enclosures (excluded by issue #2).

## Decision Outcome
Chosen: **A1, B2, C1, D1, E1**, as follows.

### Layout (A1)
| Crate | Layer | Contents |
|---|---|---|
| `ferro-fidelity-real` | L0 | The `Real` trait gains `tan`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `cbrt`, `exp2`, `log2`, `log10`, for f64 (from the `libm` crate, B2), double-double (`dd_math.rs`) and f128. |
| `ferro-fidelity-special` (new) | L1 | erf, erfc, Φ, Φ⁻¹, ln Γ, Γ; Carlson's R_F, R_D, R_J, R_C; Legendre's K, E, F, E(φ, k), Π. Depends at run time only on `ferro-fidelity-real`. |

Why: the elementary functions are already part of the `Real` contract (ADR-0002 promises
transcendental functions, and generic code in every layer calls them through the trait); their
double-double versions need the crate's private constants and constructors; and moving the
existing ones to L1 would leave a trait in L0 without implementations or force an upward
dependency (A3). ADR-0001 lists "elementary and special functions" under L1; this ADR refines that
row: **functions that are methods of `Real` live with `Real` in L0; every other function lives in
L1.** Special functions are not trait methods, are larger, and depend on the elementary set, so
they get their own crate (rejecting A2). One L1 crate with one module per family is enough until a
family is large enough to split by its own ADR (rejecting A4). Adding trait methods is a breaking
change for implementers of `Real` outside this repository; before 0.1.0 that needs no shim
(ADR-0006). The f128 backend implements the new methods with the pinned nightly's `f128` methods
where they exist and otherwise by the identities used for double-double; as today it carries no
stated bound.

`ferro-fidelity-special` is `no_std` with the same `std`/`libm` features as `ferro-fidelity-real`
and builds for wasm32 (DEP-003, DEP-008). Its public API is a trait implemented for `f64` and
`DoubleDouble`, so callers write `erf(x)` for either type; the algorithms are crate-private
functions generic over `Real` (API-002).

### First release, in priority order
(a) **Elementary** (L0, f64 and double-double; f64 from the `libm` crate):

| # | Functions | Double-double algorithm | Bound (pre-registered) |
|---|---|---|---|
| 1 | Portable f64 path for every existing and new function (B2); the binary64 seeds of `atan2` and `cbrt` come from it | — | f64: 1 or 2 ulp per function (below) |
| 2 | `atan`, `tan` | `atan(x) = atan2(x, 1)` (the existing Newton step); `tan = sin/cos` from one reduction | atan 256 u² relative, all finite x; tan: error/(1 + tan²x) ≤ 256 u², \|x\| ≤ 10⁴ |
| 3 | `sinh`, `cosh`, `tanh` | from `exp_m1` (`sinh = (E + E/(E + 1))/2`, E = expm1(\|x\|)) and `exp` | 256 u² relative; \|x\| ≤ 600 (sinh, cosh), all finite (tanh) |
| 4 | `asinh`, `acosh`, `atanh` | `ln_1p` forms: `asinh x = ln_1p(x + x²/(1 + √(1 + x²)))`, `acosh x = ln_1p(t + √(2t + t²))` with t = x − 1, `atanh x = ½ ln_1p(2x/(1 − x))`; `ln(2x)` for large x | 256 u² relative |
| 5 | `cbrt` | one Newton step in double-double from the binary64 `cbrt` | 64 u² relative |
| 6 | `exp2`, `log2`, `log10` | `exp2`: exact split x = n + f, `2ⁿ · exp(f ln 2)`; `log2`, `log10`: `ln` times a double-double constant | 256 u² relative |

None of these has a published error analysis for this implementation; every double-double bound is
an engineering bound from an operation count over the proved double-word operations (Joldes,
Muller & Popescu 2017, JMP; ≤ 5 u² for a product, 9.8 u² for a quotient) and the existing 128 u²
elementary bounds, with about a factor of two to spare, as for the existing functions. The sine,
cosine and tangent keep the tested domain \|x\| ≤ 10⁴ of today's three-word π/2 reduction; outside
it the functions return the same algorithm's result with no stated bound, and the rustdoc says so
explicitly (API-002); NaN and infinity behaviour stays as documented. A
large-argument reduction (Payne and Hanek 1983, not opened) is left to a later ADR.

(b) **Special** (L1, f64 and double-double, f64 by C1):

| # | Function | Algorithm and source | Domain of the stated bound | Double-double bound |
|---|---|---|---|---|
| 1 | R_F, R_C, R_D, R_J (real arguments) | Duplication algorithm, Carlson 1995, eqs. (9)–(14), (16), (25), (35); truncation tolerance r ≤ u²/16. R_J's R_C(1, 1 + e_m) takes 1 + e_m = 2√p_m (p_m + λ_m)/d_m (derived from Carlson's (24)–(28); positive terms), never 1 + e_m by addition, which cancels as e_m → −1. R_C oracle: DLMF 19.2.18–19.2.19, and R_C(x, x) = x^(−1/2) from the definition 19.2.17 for x = y | arguments in {0} ∪ [2⁻¹⁰⁰, 2¹⁰⁰], at most one zero (R_F, R_J; one of x, y for R_D); y, z, p > 0 where the integral needs it; no Cauchy principal values | 256 u² (R_F, R_C), 512 u² (R_D, R_J) relative |
| 2 | K(k), E(k), F(φ, k), E(φ, k), Π(φ, α², k) | DLMF 19.25.1, 19.25.5, 19.25.9, 19.25.14 with c = csc²φ, rewritten by the homogeneity of R_F, R_D, R_J (substitute t → λt in their integrals) as R_F(cos²φ, cos²φ + k′² sin²φ, 1) etc. (second argument formed without subtraction, and for Π the fourth argument of R_J as cos²φ + (1 − α²) sin²φ, never as 1 − α² sin²φ, which would amplify the error of α² sin²φ by up to 2²⁰; 1 − α² and k′² = (1 − k)(1 + k) are formed from the exact inputs; cos φ = sin(π/2 − φ) for φ > π/4, so that sin φ and cos φ are accurate in the relative sense); E(k) = k′²[R_F(0, 1, k′²) + (k²/3) R_D(0, 1, k′²)] (Carlson 1995 eq. (7) with the arguments permuted; no cancellation); modulus k and characteristic α² as in DLMF | 0 ≤ φ ≤ π/2, k² ≤ 1 − 2⁻¹⁰⁰ (E(k) also at k² = 1); Π: −1 ≤ α² ≤ 1 − 2⁻²⁰ | 512 u² (K), 1024 u² (E, widened from 512), 1024 u² (F), 2048 u² (Π, −½ ≤ α²), 4096 u² (Π, −1 ≤ α² < −½) relative; E(φ, k): error/F(φ, k) ≤ 2048 u² (widened from 1024) |
| 3 | erf, erfc | erf: series DLMF 7.6.2 (positive terms, no cancellation) for \|x\| ≤ 2, 1 − erfc beyond (erfc/erf ≤ 0.0047 there, so erfc's relative error is damped). erfc: 1 + erf(\|x\|) for x < 0; 1 − erf only for 0 ≤ x ≤ 0.476936, where erfc ≥ ½ and the amplification erf/erfc ≤ 1; the Laplace continued fraction DLMF 7.9.2 directly for x > 0.476936. erfc is never 1 − erf where erfc < ½, because 1 − erf turns erf's absolute error into a relative error of erfc amplified by erf/erfc (≈ 213 at erfc ≈ 0.0047) | erf: x = 0 or \|x\| ≥ 2⁻⁹⁰⁰; erfc: x ≤ 6, and 6 < x ≤ 25 | erf 256 u²; erfc 512 u² (x ≤ 6), 8192 u² (6 < x ≤ 25) relative |
| 4 | Φ, Φ⁻¹ | Φ(x) = ½ erfc(−x/√2), which follows from the definition Φ(x) = (2π)^(−1/2) ∫₋∞ˣ e^(−s²/2) ds and DLMF 7.2.2 by substitution (a consequence of the definition, not a DLMF statement); Φ⁻¹ by Newton's method on ½ erf(x/√2) = p − ½ in the centre and on Φ(x) = p in the tails, from a binary64 seed, so that the seed does not enter the bound; Φ⁻¹(1 − q) = −Φ⁻¹(q) | Φ: x ≥ −8, and −35 ≤ x < −8; Φ⁻¹: min(p, 1 − p) ≥ 2⁻⁸⁹⁰ (so the root lies in x ≥ −35, the Φ domain) | Φ 2048 u² (x ≥ −8), 32768 u² (−35 ≤ x < −8); Φ⁻¹ 4096 u² relative in x |
| 5 | ln Γ, Γ | No step subtracts two large terms to get a small ln Γ. Near the zeros: DLMF 5.7.3, ln Γ(1 + z) = −ln(1 + z) + z(1 − γ) + Σₖ≥₂ (−1)ᵏ(ζ(k) − 1)zᵏ/k (\|z\| < 2), around 1 for x ∈ [1, 3/2] and, with DLMF 5.5.1, as ln Γ(2 + z) = z(1 − γ) + Σₖ≥₂ (−1)ᵏ(ζ(k) − 1)zᵏ/k around 2 for x ∈ (3/2, 2], \|z\| ≤ ½, 52 terms to 2⁻¹¹⁰; for x ∈ (0, 1) the same series minus ln x; for x ∈ (2, 20) downward recurrence to (1, 2] with one logarithm of the product; for x ≥ 20 the unshifted Stirling series DLMF 5.11.1, 15 terms. Negative x: upward recurrence (DLMF 5.5.1) for −20 ≤ x < 0, reflection DLMF 5.5.3 only for x < −20 (sin(πx) from the exact reduction of x modulo 2). Γ = ±exp(ln \|Γ\|) for x > 0, Γ(x) = π/(sin(πx) Γ(1 − x)) for x < 0. The ζ(k) − 1, γ and Bernoulli coefficients are a constant table produced once by a committed mpmath generator that lands with the implementation (TST-006), not in this PR | ln Γ: 2⁻¹⁰⁰⁰ ≤ x ≤ 2¹⁰⁰⁰ and −1000 ≤ x < 0; Γ: 2⁻¹⁰⁰⁰ ≤ x ≤ 169 and −150 ≤ x < 0; negative x at distance ≥ 2⁻³⁰ from an integer | ln Γ: error / max(1, \|ln Γ\|) ≤ 256 u² (x > 0), 1024 u² (x < 0); Γ: relative error / (1 + \|ln \|Γ\|\|) ≤ 512 u² (x > 0), 2048 u² (x < 0) |

Every f64 special function is the double-double result rounded once to nearest (C1), with a
pre-registered bound of **1 ulp** (relative; for ln Γ, ulps of max(1, \|ln Γ\|)) on the same
domains. Rationale: when the double-double relative error is at most c·u² = c·2⁻¹⁰⁶, that error is
less than c·2⁻⁵³ ulp (ulp(y) > 2⁻⁵³\|y\| for a normal binary64 y), so the rounded result is within
½ + c·2⁻⁵³ ulp, which is below 1 ulp for every c in the tables (the largest, for Γ, is below
2^21.5, giving ½ + 2⁻³¹ ulp); 1 ulp is the conservative
statement of that consequence, and a later tightening is a golden change only.

Domain limits come from the format, not from measurements: double-word results below 2⁻⁹¹⁶ have a
subnormal trailing word and hold fewer than 106 bits (the REAL-DD-EXP-REL-ERR note), hence erfc
≤ 25 (erfc(25.25) ≈ 2⁻⁹¹⁶), Φ ≥ −35 (Φ(−35.5) ≈ 2⁻⁹¹⁶), min(p, 1 − p) ≥ 2⁻⁸⁹⁰ (Φ⁻¹(2⁻⁸⁹⁰) ≈ −34.998, inside the Φ domain) and Γ(x) for x ≥ −150;
Γ ≤ 169 keeps ln Γ inside the tested domain of `exp` (≤ 700). The thresholds were computed with
mpmath 1.4.1 at 50 digits.

**How the double-double bounds are justified.** The truncation parts have published bounds where
they are named: Carlson 1995 states that each algorithm returns the integral "with relative error
less in magnitude than r" for real variables, assuming roundoff negligible against r (so r ≤ u²/16
makes truncation ≤ 1/16 u²); DLMF 5.11(ii) bounds the Stirling remainder for real positive z by the
first neglected term, with the same sign; DLMF 7.12(i) does the same for the asymptotic expansion of
erfc; the positive-term series 7.6.2 has a geometric tail bound. **Rounding errors are not covered
by any of these**, so every double-double bound in the tables is an **engineering bound** from an
operation count, and is labelled so in its vector. Where a quantity's conditioning makes a fixed
relative bound impossible for the chosen algorithm, the bound is normalised (Γ by 1 + \|ln \|Γ\|\|,
since Γ = exp(ln Γ) turns an absolute error of ln Γ into a relative error of Γ; tan by 1 + tan²x;
E(φ, k) by F(φ, k), because F − (k²/3) sin³φ R_D cancels as φ → π/2 and k² → 1)
or split into domain pieces (erfc and Φ in the tails, where forming x² in double-word arithmetic,
≤ 5 u² by JMP Thm 5.4, is amplified by the condition number ≈ x² of exp(−x²)). Inverse functions are
stated relative in their result.

**Budgets.** Every double-double vector records a one-line error budget (inputs' errors times their
condition numbers, and every subtraction of nearly equal quantities) computed from registered
bounds. All budgets close. Three did not with the first pre-registered values and were corrected
on 2026-12-06, before any implementation, by the maintainer's decision (each vector records the
old value): SPECIAL-DD-ELLIPE-REL-ERR 512 → 1024 u² (budget about 550), SPECIAL-DD-ELLIPEINC-ERR
1024 → 2048 u² (budget about 1544), and Π split: SPECIAL-DD-ELLIPPI-REL-ERR keeps 2048 u² on
−½ ≤ α² ≤ 1 − 2⁻²⁰, SPECIAL-DD-ELLIPPI-NEG-REL-ERR holds 4096 u² on −1 ≤ α² < −½ (budget about 2600).
Budgets that need sin to be accurate in the relative sense on small arguments cite
REAL-DD-SIN-SMALL-REL-ERR (64 u² relative for \|x\| ≤ π/4, the existing kernel without reduction):
atan near 0, F, E(φ, k), Π, ln Γ for x < −20 and Γ for x < 0. cos φ near π/2 is evaluated as
sin(π/2 − φ), with π/2 − φ formed in double-word arithmetic from the three-word constant
`FRAC_PI_2_3` of `ferro-fidelity-real` (π/2 to about 160 bits) as ((c₀ − φ) + c₁) + c₂. The f64
entries inherit their double-double budgets.

Special values (API-002): erf(±0) = ±0, erf(±∞) = ±1, erfc(−∞) = 2, erfc(+∞) = +0; Φ⁻¹(0) = −∞,
Φ⁻¹(½) = 0, Φ⁻¹(1) = +∞; Γ(±0) = ±∞, Γ at negative integers and −∞ is NaN, ln Γ at non-positive
integers is +∞; K(±1) = +∞, E(±1) = 1; R_F with two zero arguments is +∞; NaN in, NaN out; a
mathematical domain error returns NaN; nothing panics.

### The f64 path (B2)
Under every feature set, every binary64 function of `ferro-fidelity-real` other than the IEEE 754
basic operations (+, −, ×, ÷) is taken from the pure-Rust `libm` crate (rust-lang, MIT; a port of
musl's libm, much of it Sun Microsystems' code, with some CORE-MATH routines, per its
LICENSE.txt), pinned exactly (`=0.2.16` today). This includes `sqrt` and `fma`, which IEEE 754
requires to be correctly rounded, so where `libm` maps them to the hardware instruction (its `arch`
module does so for SSE2, AArch64 and wasm32) the bits are the same as the software path. The `std`
feature stops selecting the math backend; the `libm` feature is kept, empty, so that the DEP-003
build commands keep working.

Reproducibility argument: the same Rust source, compiled for any target whose f64 arithmetic is
IEEE binary64 in round-to-nearest without excess precision, executes the same sequence of correctly
rounded operations and so returns the same bits. Rust does not contract a·b + c into an FMA unless
the code asks for it (NUM-001 keeps `suboptimal_flops` visible), offers no way to change the
rounding mode in safe code, and the workspace forbids `unsafe`. Excluded: 32-bit x86 without SSE2
(x87 excess precision; the `libm` crate's `i586` module uses x87 instructions there). The platform
libm (B1) differs by vendor and version, which is exactly what makes results non-portable today.

Accuracy claims of the `libm` 0.2.16 sources (header comments, opened): `exp` and `log` "less than
1 ulp" ("according to an error analysis", the analysis itself not opened), `log1p` 1 ulp, `exp2`
"peak error < 0.503 ulp for normalized results", `sin`, `cos`, `tan` and `pow` "nearly rounded",
`tanh` "up to 2ulp", `asinh` 1.6 ulp, `acosh` 2 ulp, `atanh` 1.7 ulp (the last four as comments on
sub-ranges); `cbrt` is a port of CORE-MATH's binary64 `cbrt` (file header). No statement was found
for `asin`, `acos`, `atan`, `atan2`, `expm1`, `sinh`, `cosh`, `log2`, `log10` or `hypot`. The
pre-registered f64 bounds are 1 ulp where the source claims < 1 ulp or "nearly rounded" (and for
`cbrt`), 2 ulp otherwise; all are **engineering targets** checked against astro-float, not proofs.

Cost: (1) the platform libm is often faster; no benchmark has been run, and the implementation PR
measures the f64 cost against `std` (NUM-004 notes); (2) results that pass through an elementary f64
function may move by an ulp once, so consumers' f64 goldens that depend on them need a one-time
golden change (TST-003) when they bump their pin; (3) the `libm` version becomes part of the
reproducibility contract: a version bump is reviewed like a golden change. B3 was rejected for now
(the largest work: twenty-odd f64 algorithms to write and verify, for no gain in reproducibility
over B2); B4 is the ideal (bits independent of the implementation) and individual functions may
move to correctly rounded ones by a later ADR; B5 was rejected because Cargo feature unification
lets any crate in a build graph switch it on and silently break a consumer's reproducibility.

**C1 over C2.** One algorithm per special function covers both precisions, so one set of tests
verifies both; the f64 bound follows from the double-double bound; Φ⁻¹ and Carlson's integrals are
not in `libm` at all, so C2 would mix sources. Cost: an f64 special-function call does
double-double work, expected to be an order of magnitude slower than a tuned binary64 code (not
measured); a binary64-specific algorithm can be added later behind the same bound.

### Oracles (D1)
* **astro-float at test time** (MIT, pure Rust, 384 bits, round-to-even, as in NUM-002), version
  0.9.6 with astro-float-num 0.3.7 (Cargo.lock), whose `BigFloat` provides `sqrt`, `cbrt`, `exp`,
  `ln`, `log2`, `log10`, `pow`, `powi`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`,
  `tanh`, `asinh`, `acosh`, `atanh` and the constants π, e, ln 2, ln 10 (checked in its source). It
  checks every elementary function in both precisions (`atan2` by quadrant from `atan`; `exp_m1`,
  `ln_1p` with guard bits), **R_C** by DLMF 19.2.18 (x < y) and 19.2.19 (x > y), with
  R_C(x, x) = x^(−1/2) for x = y, from the definition 19.2.17 (both closed forms are 0/0 there), and **K and E(k)** by the
  arithmetic-geometric mean, DLMF 19.8.5–19.8.6 (an algorithm independent of Carlson's, which also
  checks R_F(0, y, 1) and R_D(0, y, 1) on that slice).
* **Golden tables from mpmath** (BSD-3-Clause, pure Python; version pinned in the generator,
  1.4.1 when checked) for what astro-float lacks: erf, erfc, Φ, Φ⁻¹, ln Γ, Γ, R_F, R_D, R_J on
  general arguments, F, E(φ, k), Π. mpmath is used as a black box (its source is not read). Each
  table records the tool, its version, the working precision (at least 256 bits, with a check at a
  higher precision that the rounded values do not change) and the exact command, and is produced by
  a generator script committed under `tools/vectors_gen/` **in an earlier PR than the table**
  (TST-006, as FerroAstro's TST rule requires; TST-003 already rejects a computed-reference vector
  generated by a commit of its own PR). Inputs are stored exactly (binary64 or double-word pairs in
  hexadecimal), outputs as decimal strings of at least 40 significant digits. Because the vector
  schema has no input field, a table lives in `tests/vectors/golden/<name>.csv` and is pinned by one
  schema-valid `computed-reference` vector whose `value` is the row count and whose `source` holds
  the table's SHA-256; a pytest check recomputes the hash. The generator is never a dependency of
  the library.
* **Consistency checks** that need no oracle: Carlson 1995's check values (15 digits) for R_F,
  R_C, R_J, R_D at real arguments and its addition checks (49)–(51); erf + erfc = 1; Γ(n) = (n − 1)!; the reflection and recurrence
  formulas; Φ(Φ⁻¹(p)) = p within the stated bounds.

D2 was rejected because test-time evaluation covers every input proptest draws rather than a fixed
table; D3 because an oracle that implements the same series as the code under test is not
independent.

### Assurance (E1) and reproducibility rules
Bounds are those of the two vector files, committed with this ADR before any implementation. A
bound that a measurement exceeds is not widened: the algorithm is fixed, or the domain is narrowed
for a stated format reason with the maintainer's approval (the precedent is REAL-DD-EXP-REL-ERR).

**Adding a proved bound later.** A PR (1) cites a published theorem or commits a machine-checked
proof that covers the implemented algorithm *including its rounding errors*, under stated
hypotheses (no overflow or underflow, the domain); (2) changes the vector's `kind` from `defined`
to `analytic`, its `source` and `citation` to the proof, and its tolerance to the proved bound if
that is smaller (a tightening, `golden-change` label); (3) never widens a tolerance on the strength
of a proof; (4) is approved by the maintainer, since `NUM` acceptance text is on the ORG-008
surface. Candidates: the Carlson truncation bound plus a rounding analysis; the double-word
operation bounds are already proved (JMP 2017).

**Reproducibility rules (NUM-006):** round-to-nearest-even only; no fast-math or algebraic float
intrinsics, no reassociation; FMA only where the source writes `mul_add` or `fma`; a fixed
evaluation and summation order (no parallel reductions in L0 and L1); no run-time CPU-feature
dispatch; constants written as exact binary64 values or normalised double-word pairs, never
computed at run time from a platform function; the `libm` version pinned exactly.

### Out of scope (later ADRs)
Bessel functions, hypergeometric functions, the Riemann zeta function, complex arguments
(including Carlson's complex case, whose bounds Carlson 1995 calls not rigorous), Cauchy principal
values of R_J and R_C and Π with α² > 1, the incomplete gamma and beta functions, large-argument
reduction for the double-double trigonometric functions, f128 bounds, and an alternative
parameter m = k² for the elliptic integrals (possible later addition; the first release uses the
modulus k only).

### Consequences
* Good: f64 results become bit-identical across supported targets; every new function has a
  pre-registered bound and domain and an independent oracle.
* Good: one generic algorithm per special function serves f64 and double-double, and later f128.
* Good: the split by "trait method or not" gives a simple rule for future functions.
* Bad: adding methods to `Real` breaks outside implementers (none known; allowed before 0.1.0).
* Bad: f64 elementary functions may be slower than the platform's, and consumers' f64 goldens may
  move by an ulp once; f64 special functions cost double-double work.
* Bad: all double-double bounds are engineering bounds until proofs arrive; several are normalised
  or split by domain, which makes them harder to read.
* Bad: golden tables add a file format beside the vector schema; a table edit that keeps its row
  count changes only the `source` hash, which the ratchet does not treat as a golden change.
  Therefore `tests/vectors/golden/` is added to the CODEOWNERS meta surface (ORG-008) **in the PR
  that lands the generator** (not in this PR), so that every table change needs maintainer review.
* Bad: NUM-003's statement ("the f64 backend SHALL compile to the inherent f64 operations") reads
  wider than what holds after this ADR: the inherent property covers + − × ÷ only, while sqrt, fma
  and the elementary functions come from the pinned `libm` crate (NUM-004). NUM-003's notes say so;
  its statement is to be amended when maintainer approval through the ratchet is available.
* Bad: the speed of the `libm` f64 path is accepted pending measurement; a benchmark against the
  platform libm runs before the first tagged release (ROADMAP step 4.1b). Measured in
  docs/validation/f64-libm-benchmark.md; Founder decision (2026-12-23, maintainer session questionnaire, answer "Keep pinned libm (Recommended)"): the cost is accepted and 4.1b is closed.

### Confirmation
Today, review: this ADR, the requirements and both vector files land before any implementation
(TST-002 pre-registration, checked by commit order in review); `trace.py --check` validates the
vector files against the schema. With the implementation: the property tests citing NUM-004 to
NUM-011 against astro-float and the golden tables, at the pre-registered bounds;
`tools/check_layers.py` with `ferro-fidelity-special` placed in L1 (DEP-005, DEP-008); the wasm32 job
building the new crate (DEP-003); the cross-target digest test of NUM-006; the generator-before-table
order of TST-006 by review and the TST-003 ratchet rule.

## Pros and Cons of the Options

### A. Layout
* A1: good, follows the existing trait and keeps L0 self-contained; bad, refines ADR-0001's table.
* A2: good, one crate; bad, L0 grows beyond arithmetic and the special functions are not trait
  methods.
* A3: good, matches ADR-0001's wording literally; bad, needs an upward dependency or an empty
  trait, and moves code consumers already use.
* A4: good, small crates; bad, premature, more manifests and CI entries.

### B. f64 path
* B1: good, fastest; bad, not reproducible across platforms (the problem to solve).
* B2: good, reproducible, MIT, already a dependency, documented accuracy claims; bad, possibly
  slower, version becomes part of the contract.
* B3: good, full control; bad, most work, nothing gained in reproducibility over B2.
* B4: good, bits independent of implementation; bad, large porting effort, not available for every
  function in a permissive pure-Rust form today.
* B5: good, speed for those who want it; bad, feature unification can silently disable
  reproducibility.

### C. f64 special functions
* C1: good, one algorithm, derived bound; bad, slower.
* C2: good, faster; bad, two algorithms per function and incomplete coverage.

### D. Oracles
* D1: good, broad randomised coverage where possible, provenance elsewhere; bad, two mechanisms.
* D2: good, one mechanism; bad, fixed inputs only.
* D3: good, all in Rust; bad, not independent of the implementation.

### E. Assurance
* E1: good, ships now with honest labels; bad, engineering bounds only at first.
* E2: good, strongest claims; bad, research-grade delay.
* E3: excluded by the maintainer (issue #2): conflicts with the round-to-nearest rules.

## More Information
Sources **opened** for this ADR (retrieved 2026-12-05):
* Carlson, B. C., "Numerical computation of real or complex elliptic integrals", arXiv:math/9409227v1
  (PDF sha256 f96f7c6c79c782fc3c134f7ccf826cea9bef5595a138f881eedd33e806898a50); published in
  Numerical Algorithms, doi:10.1007/BF02198293 (DOI from the arXiv record; volume and pages not
  checked). Used: algorithms (9)–(14), (16), (25), (35), the error statement and the remark that
  roundoff is assumed negligible, the complex-case caveat, the check values of Section 3.
* NIST DLMF §§5.5 (5.5.1, 5.5.3), 5.7 (5.7.3; note it carries ζ(k) − 1 and −ln(1 + z), valid for \|z\| < 2), 5.11 (5.11.1, 5.11(ii), 5.11.10–5.11.11), 7.2 (7.2.1, 7.2.2), 7.6
  (7.6.1, 7.6.2), 7.9 (7.9.2), 7.12 (7.12.1, 7.12(i)), 19.2(iv) (19.2.17–19.2.20), 19.8 (19.8.5,
  19.8.6), 19.25 (19.25.1, .2, .5, .9, .14), 19.36 (19.36(i), (ii)), https://dlmf.nist.gov/.
* `libm` 0.2.16 sources (MIT): LICENSE.txt, `src/math/arch/mod.rs` and the header comments named
  above; `astro-float-num` 0.3.7 sources (MIT): the list of `BigFloat` functions; mpmath 1.4.1
  package metadata (licence) and function list (not its source).
* Not re-opened, cited as recorded in `tests/vectors/real-backends.toml` with PDF hashes: Joldes,
  Muller & Popescu 2017, doi:10.1145/3121432; Lefèvre et al. 2023, doi:10.1145/3568672.

Sources **considered but not opened** (no claim in this repository rests on them; DOIs from
memory, to be checked before use): Wichura 1988, Algorithm AS 241, Applied Statistics 37(3),
doi:10.2307/2347330 (inverse normal); Cody 1969, Math. Comp. 23, doi:10.1090/S0025-5718-1969-0247736-4
(erf rational approximations); Lanczos 1964, SIAM J. Numer. Anal. B 1, doi:10.1137/0701008 (gamma);
Payne & Hanek 1983, SIGNUM Newsletter 18(1), doi:10.1145/1057600.1057602 (argument reduction);
Carlson 1979, Numer. Math. 33 (ref. [5] of Carlson 1995, the real-variable error analysis).

Related: issues #2 (maintainer decisions) and #3 (consumer requirement); ADR-0001 (layers, refined here), ADR-0002 (`Real`), ADR-0003 (vectors), ADR-0004 (clean
room), ADR-0005 (ratchet), ADR-0006 (pinning); ROADMAP step 4; requirements NUM-004 to NUM-011,
API-002, DEP-008, TST-006.

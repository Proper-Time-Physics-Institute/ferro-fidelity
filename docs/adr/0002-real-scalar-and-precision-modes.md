---
status: proposed
date: 2026-11-30
decision-makers: ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# `Real` scalar trait and precision modes

**Provenance.** Imported from FerroAstro ADR-0002 ("`Real` scalar trait and precision modes",
status proposed there, dated 2026-10-14) at commit 2dafac1. The decision is restated for this
repository; FerroAstro-specific motivation is kept as context. **The move of `ferroastro-real`
into this repository as `ferro-fidelity-real` is pending its own PR**
([MOVE-PLAN-ferroastro-real.md](../governance/MOVE-PLAN-ferroastro-real.md)); until it lands, the
implementation lives in FerroAstro and this ADR describes the contract the moved crate keeps.

## Context and Problem Statement
Long runs and reference reproduction need more precision than f64 (FerroAstro's Journal #4: f64
round-off on Mercury is 2.47 m over 40 years), while speed needs f64. Rust has no stable 80-bit
type, and `f128` is nightly-only. The same need appears in the oracle, which must measure f64 and
fixed-point kernels against something more precise.

## Decision Outcome
A crate-owned `Real` trait in L0 with backends **f64** (default), **double-double** (FMA-based
TwoProd; arithmetic algorithms with published error proofs, Joldes, Muller and Popescu 2017) and
**f128** (nightly-only feature, compiled out on stable). Precision is a type parameter, not a
runtime switch. Error-free transformations and compensated (Neumaier) summation live in the same
crate. `rug`/GMP is excluded (LGPL, no wasm32). `Real` is a floating-point trait (sqrt,
transcendental functions, NaN behaviour); fixed-point types do not implement it (ADR-0007).

### Consequences
* Good: algorithms in L1 and L2 are written once, generic over `Real`, and run in any precision.
* Bad: the f128 backend depends on a pinned nightly and needs its own CI job, which is enabled
  with the crate (a commented template is in `.github/workflows/ci.yml`).

### Confirmation
When `ferro-fidelity-real` arrives: property tests against an arbitrary-precision reference
(FerroAstro uses `astro-float`, MIT) with documented ulp bounds (FerroAstro DEP-012), the
monomorphisation tests across backends (FerroAstro NUM-006), and the f128 job on a pinned nightly
with `--no-tests=fail`. Today no code implements this ADR, so nothing in this repository confirms
it yet.

## Amendment 2026-12-13 (proposed, with ADR-0013)
An implementation of `Real` may carry more than a value: the dual-number backend `Dual<R, N>` of
[ADR-0013](0013-dual-number-real-backend.md) carries first-order derivatives. For such a
backend, the operations that leave `Real` (`to_f64`, `to_parts`, comparisons, `total_cmp`,
`is_finite`, `is_nan`) see the value part only, and `to_f64`/`to_parts` drop the derivatives;
a backend's stated bounds apply to its value part (the dual's value is bit-identical to its base
backend's). `Real`'s documentation gains a paragraph saying so. No method is added to `Real`
and no existing backend changes. The precision backends stay f64, double-double and f128;
`Dual<R, N>` is a derived wrapper over one of them, with no precision mode of its own. Nesting
(`Dual<Dual<R, N>, M>`) is permitted by the types and carries mixed second-order terms by the
same rules, but no bound is stated for it and no vector covers it.

## Amendment 2026-12-20 (proposed; founder decision 2026-12-20, issue #26)
The double-double backend's contract for non-finite values and signed zeros is tightened. Until
now `dd.rs` promised only that an overflow or a NaN makes the leading word non-finite, and in
practice gave NaN where IEEE 754 gives an infinity: `1/(+0)`, `∞ + 1`, `MAX + MAX`, and an
intermediate overflow of Knuth's 2Sum when an operand is near the overflow threshold, also when
the exact sum is finite (issue #26). From this amendment:

- **Single-word operands.** On operands with a zero trailing word, `+`, `−`, `×`, `÷`, `recip`,
  `sqrt`, negation and `abs` give the IEEE 754 class and sign of the binary64 operation: division
  by a signed zero gives a correctly signed infinity, overflow gives a correctly signed infinity,
  an infinite operand propagates as in IEEE 754, NaN propagates, and signed zeros follow IEEE 754
  (row REAL-DD-ARITH-SPECIAL-MISMATCHES).
- **No spurious overflow.** When the exact result is finite, in the normal range and at most
  `MAX` less about one ulp in magnitude, the result is finite and meets the operation's proved
  bound in either operand order (rows REAL-DD-RANGE-MISMATCHES and
  REAL-DD-DIV-SCALED-RANGE-MISMATCHES).
- **powf.** `powf` follows the special cases of IEEE 754 `pow` and ISO C Annex F.10.4.4,
  including a negative base with an integral exponent, `(−1)^y |x|^y`, and `pow(x, ±0) = 1`
  (rows REAL-DD-POWF-SPECIAL-MISMATCHES and REAL-DD-POWF-WIDE-EXPONENT-MISMATCHES; the parity
  and integrality of a double-double exponent use its trailing word). `pow(x, 1) = x` exactly:
  `exp(ln x)` overflows early near `MAX` and rounds elsewhere (on the digest grid an error of
  about `0.05 u²` to `11 u²` of the result, now zero).
- **Trailing word.** A non-finite result has a zero trailing word (row
  REAL-DD-NONFINITE-TRAILING-MISMATCHES).
- **Quotients by extreme divisors.** A divisor outside `[2^-900, 2^900]` in magnitude is scaled
  together with the dividend by `2^-(k+1)`, `k` its binary exponent, into `[1/2, 1)`, so that its
  reciprocal neither overflows nor has a correction term below the normal range, and the scaled
  dividend, the quotient times a factor below 1, stays finite whenever the quotient is; such
  quotients become accurate to the division bound where they were not (rows
  REAL-DD-DIV-SCALED-RANGE-MISMATCHES and REAL-DD-RANGE-MISMATCHES).
- **No new infinities outside stated domains.** Where the IEEE 754 arithmetic would otherwise turn
  an out-of-domain NaN into a wrong infinity or angle, the function keeps NaN (`sin`, `cos` and
  `sin_cos` past the three-word reduction, `rem_euclid` with a quotient beyond the binary64 range,
  and R_D, R_J of ferro-fidelity-special when scaled arguments underflow), and `atan2` scales
  arguments outside `[2^-500, 2^500]` by a power of two (results inside are unchanged) and gives
  IEEE 754's angles for infinite arguments.
- **One out-of-domain NaN becomes finite.** Legendre's `F(φ, k)` of ferro-fidelity-special at
  `φ = 7.407196256800469·10⁴¹` (outside its stated domain) is now finite, `7.407196256800469·10⁴¹`
  for `k = ±7.68·10⁻¹²²`, correct to binary64 against mpmath, where it was NaN; `E(φ, k)` there
  stays NaN. No bound is stated outside the domain (NUM.md), so both are permitted; the change
  is two words of SPECIAL-F64-REPRO-DIGEST-LEGENDRE.

The error bounds of the finite operations are unchanged. Results on non-finite and signed-zero
inputs change, so the frozen digest sets that feed such inputs change with the fix (a golden
change). The elementary functions' other special values (for example `sin` at `±MAX`, which stays
NaN) are outside this amendment.


## Amendment 2026-12-23 (proposed; engineering, issue #85)
The elementary functions' special values, which the amendment of 2026-12-20 left out, follow
IEEE 754 §9.2 and ISO C Annex F (F.10). No founder decision is taken: the amendment completes the
contract of 2026-12-20 for the remaining functions, and no stated bound changes.

- **f64 backend.** The pinned `libm` functions already give the Annex F special values: signed
  zeros kept by the odd functions, `f(±∞)` and `f(NaN)` as F.10 states, `atan2` by F.10.1.4 and
  `hypot` by F.10.4.3; `rem_euclid` is this repository's `fmod`-based definition (row
  REAL-F64-ELEM-SPECIAL-MISMATCHES, checked against a table written out independently of `libm`).
  The f64 backend is the reference for the double-double backend.
- **Double-double, single-word operands.** On operands with a zero trailing word the
  double-double elementary functions give the f64 backend's class and sign, a non-finite result
  with a zero trailing word (row REAL-DD-ELEM-SPECIAL-MISMATCHES): `sin(−0) = asin(−0) = −0`,
  `floor(−0) = round(−0) = −0`, `atan2(−0, x > 0) = −0` and its underflowing cases,
  `hypot(±∞, NaN) = +∞`, and `rem_euclid` at signed zeros, infinite divisors and, on single-word
  operands, quotients beyond the binary64 range (computed exactly through `fmod`).
- **Tiny arguments.** `sin`, `tan`, `asin`, `atan`, `sinh`, `tanh`, `asinh`, `atanh`, `exp_m1` and
  `ln_1p` of a single-word argument with `0 < |x| < 2^-900`, below their stated domains, return
  `x` exactly (row REAL-DD-ELEM-TINY-EXACT-MISMATCHES). The deviation of the exact value from
  `x` is, for the odd functions, `|f(x) − x| ≤ |x|³ < 2^-2700` (the first omitted Taylor term
  is `x³/3!` or `x³/3`), and for `exp_m1` and `ln_1p`, `f(x) − x = ±x²/2 + O(x³)`, so
  `|f(x) − x| < x² < 2^-1800` (a relative deviation of about `|x|/2`, not `x²`). In every case
  the deviation is far below half the smallest subnormal, `2^-1075`, so the exact value lies
  strictly inside the rounding interval of `x` and its correctly rounded double-word is `(x, 0)`:
  the trailing part rounds away (review of PR #100).
- **Outside the stated domains** (row REAL-DD-ELEM-GUARD-MISMATCHES; no accuracy is claimed there):
  `sin`, `cos`, `tan` and `sin_cos` of a finite argument too large for the three-word reduction are
  finite and bounded (the f64 backend's value of the leading word), not NaN and not the unbounded
  values the reduction produced; `atan2` of extreme arguments keeps its stated accuracy through
  the scaling of 2026-12-20; `rem_euclid` of double-word operands with a quotient beyond the
  binary64 range stays NaN. This replaces the 2026-12-20 bullet that `sin`, `cos` and `sin_cos`
  past the reduction keep NaN.

Results on special and huge arguments change, so the frozen digest sets that feed such inputs
change with the fix (a golden change): REAL-DD-REPRO-DIGEST, REAL-DD-REPRO-DIGEST-ELEM2 and,
through the trigonometric functions of huge arguments, SPECIAL-F64-REPRO-DIGEST-LEGENDRE and
SPECIAL-DD-REPRO-DIGEST-LEGENDRE: Legendre's `F(φ, k)`, `E(φ, k)` and `Π(φ, n, k)` of
ferro-fidelity-special at `|φ| > 10⁴` (outside their stated domain) become finite where they were
NaN, with values that follow the integrals' linear growth in `φ` (for example `F(φ, k) ≈ φ` for a
small `k`); no bound is stated there (NUM.md). Carlson's `R_D` and `R_J` guards of
ferro-fidelity-special are outside this amendment.

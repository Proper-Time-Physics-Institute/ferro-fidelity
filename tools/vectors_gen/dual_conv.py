# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The convention and zero-direction cases of ADR-0013 D1 (ROADMAP 11.1; NUM-035, API-007).

Each case is an exact behaviour row that ROADMAP 11.2 registers (``DUAL-CONV-*``): an operation at
a non-differentiable point, or with a direction component exactly zero, and the derivative that
ADR-0013 states for each component (:attr:`Case.expected`, transcribed from the ADR with the clause
it comes from). The rules of :mod:`vectors_gen.dual_model` are evaluated on IEEE binary64
(:class:`vectors_gen.dual_model.FloatArith`) and must give exactly that value in f64.

The double-double backend is evaluated on the same IEEE model: since the fix of issue #26 (PR #87)
its arithmetic and ``powf`` give IEEE 754 results at zero divisors, infinities and signed zeros
(ADR-0002 as amended 2026-12-20), and the row REAL-DD-DUAL-BASE-OPS-MISMATCHES of
``tests/vectors/real-backends.toml`` checks the 46 base operations these cases use against binary64
in Rust. Each case must give the ADR's value on both backends (:func:`failures`); the record of
operations that divide by zero or have an infinite operand (``nonfinite``) is kept as information.
A case with ``expected = None`` is a point the ADR does not decide (none since the amendment of
2026-12-20; :func:`undecided`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from vectors_gen import dual_model as dm

INF = math.inf
NAN = math.nan


@dataclass(frozen=True)
class Case:
    """One convention case: the operation, its arguments, directions and the ADR's values."""

    cid: str
    op: str
    args: tuple[float, ...]
    dirs: tuple[tuple[float, ...], ...]
    expected: tuple[str, ...] | None
    clause: str
    param: Any = None


def _c(cid: str, op: str, args: tuple[float, ...], dirs: tuple[tuple[float, ...], ...],  # noqa: PLR0913, PLR0917
       expected: tuple[str, ...] | None, clause: str, param: object = None) -> Case:  # fmt: skip
    return Case(cid, op, args, dirs, expected, clause, param)


U1 = ((1.0,), (-1.0,))
XY = ((1.0, 0.0), (0.0, 1.0))
CASES: tuple[Case, ...] = (
    _c("ABS-PLUS-ZERO", "abs", (0.0,), U1, ("1", "-1"), "abs: at +-0, sign(+0) dx = dx"),
    _c("ABS-MINUS-ZERO", "abs", (-0.0,), U1, ("1", "-1"), "abs: at +-0, sign(+0) dx = dx"),
    _c("MAX-TIE-ZEROS", "max", (0.0, -0.0), XY, ("1", "0"),
       "max: a tie (including +0 against -0): the first argument's derivatives"),
    _c("MAX-TIE-ZEROS-SWAPPED", "max", (-0.0, 0.0), XY, ("1", "0"),
       "max: a tie: self's derivatives, whichever bit pattern R returns"),
    _c("MAX-TIE-EQUAL", "max", (2.0, 2.0), XY, ("1", "0"), "max: equal nonzero values: self's"),
    _c("MAX-UNEQUAL", "max", (1.0, 2.0), XY, ("0", "1"), "max: the selected argument's"),
    _c("MAX-NAN-SELF", "max", (NAN, 3.0), XY, ("0", "1"), "max: one NaN: the argument R returns"),
    _c("MAX-NAN-OTHER", "max", (3.0, NAN), XY, ("1", "0"), "max: one NaN: the argument R returns"),
    _c("MIN-TIE-ZEROS", "min", (0.0, -0.0), XY, ("1", "0"),
       "min: a tie (including +0 against -0): the first argument's derivatives"),
    _c("MIN-UNEQUAL", "min", (1.0, 2.0), XY, ("1", "0"), "min: the selected argument's"),
    _c("MIN-NAN-SELF", "min", (NAN, 3.0), XY, ("0", "1"), "min: one NaN: the argument R returns"),
    _c("FLOOR", "floor", (2.5,), U1, ("0", "0"), "floor: derivative 0"),
    _c("FLOOR-INTEGER", "floor", (3.0,), U1, ("0", "0"), "floor: derivative 0"),
    _c("ROUND-HALF", "round", (2.5,), U1, ("0", "0"), "round: derivative 0"),
    _c("ROUND-MINUS-HALF", "round", (-0.5,), U1, ("0", "0"), "round: derivative 0"),
    _c("REM-EUCLID", "rem_euclid", (7.5, 2.0), XY, ("1", "-3"),
       "rem_euclid(x, y): dx - n dy, n the integer quotient used for the value"),
    _c("REM-EUCLID-NEGATIVE", "rem_euclid", (-7.5, 2.0), XY, ("1", "4"),
       "rem_euclid(x, y): dx - n dy (n = floor(-3.75) = -4)"),
    _c("SQRT-ZERO", "sqrt", (0.0,), ((0.0,), (1.0,), (-1.0,)), ("0", "inf", "-inf"),
       "zero-direction skipping (sqrt at +0 with dx = 0 gives 0); sqrt at +0, dx != 0: +-inf "
       "with the sign of dx"),
    _c("SQRT-MINUS-ZERO", "sqrt", (-0.0,), U1, ("inf", "-inf"),
       "sqrt at -0, dx != 0: -0 is treated as +0, +-inf with the sign of dx (ADR-0013 as amended "
       "2026-12-20); the value sqrt(-0) = -0 is unchanged"),
    _c("HYPOT-ORIGIN", "hypot", (0.0, 0.0), (*XY, (1.0, 1.0)), ("0", "0", "0"),
       "hypot(0, 0), nonzero directions: derivative 0"),
    _c("ATAN2-ORIGIN", "atan2", (0.0, 0.0), (*XY, (1.0, 1.0)), ("0", "0", "0"),
       "atan2(0, 0), nonzero directions: derivative 0"),
    _c("ASIN-ONE", "asin", (1.0,), U1, ("inf", "-inf"), "asin at +-1: +-inf by the formula's sign"),
    _c("ASIN-MINUS-ONE", "asin", (-1.0,), U1, ("inf", "-inf"),
       "asin at +-1: +-inf by the formula's sign"),
    _c("ACOS-ONE", "acos", (1.0,), U1, ("-inf", "inf"), "acos at +-1: +-inf by the formula's sign"),
    _c("ACOS-MINUS-ONE", "acos", (-1.0,), U1, ("-inf", "inf"),
       "acos at +-1: +-inf by the formula's sign"),
    _c("ACOSH-ONE", "acosh", (1.0,), U1, ("inf", "-inf"),
       "acosh at 1: +-inf by the formula's sign"),
    _c("ATANH-ONE", "atanh", (1.0,), U1, ("inf", "-inf"), "atanh at +-1: +-inf by the formula"),
    _c("ATANH-MINUS-ONE", "atanh", (-1.0,), U1, ("inf", "-inf"),
       "atanh at +-1: +-inf by the formula"),
    _c("POWI-ZERO-ZERO", "powi", (0.0,), U1, ("0", "0"),
       "powi(x, 0): the dx-term is 0 for every x, including 0 (powi(0, 0) gives 0)", 0),
    _c("POWI-TWO-ZERO", "powi", (2.0,), U1, ("0", "0"), "powi(x, 0): the dx-term is 0", 0),
    _c("POWI-MIN", "powi", (1.0,), ((1.0,),), ("-2147483648",),
       "powi(x, i32::MIN): x^(n-1) as powi(x, n)/x, no integer overflow, no panic", dm.I32_MIN),
    _c("POWI-MIN-NEGATIVE", "powi", (-1.0,), ((1.0,),), ("2147483648",),
       "powi(x, i32::MIN): x^(n-1) as powi(x, n)/x", dm.I32_MIN),
    _c("POWF-ZERO-ZERO", "powf", (0.0, 0.0), ((1.0, 0.0),), ("0",),
       "powf(x, 0): the dx-term is 0 for every x, including 0", dm.POWF_RULE),
    _c("POWF-TWO-ZERO", "powf", (2.0, 0.0), ((1.0, 0.0),), ("0",),
       "powf(x, 0): the dx-term is 0", dm.POWF_RULE),
    _c("POWF-ZERO-BASE-DX-Y2", "powf", (0.0, 2.0), ((1.0, 0.0),), ("0",),
       "powf(0, y), dx != 0: 0 for y > 1", dm.POWF_RULE),
    _c("POWF-ZERO-BASE-DX-Y1", "powf", (0.0, 1.0), ((1.0, 0.0),), ("1",),
       "powf(0, y), dx != 0: dx for y = 1", dm.POWF_RULE),
    _c("POWF-ZERO-BASE-DX-YHALF", "powf", (0.0, 0.5), ((1.0, 0.0),), ("inf",),
       "powf(0, y), dx != 0: +-inf for y < 1", dm.POWF_RULE),
    _c("POWF-ZERO-BASE-DX-YNEG", "powf", (0.0, -1.0), ((1.0, 0.0),), ("-inf",),
       "powf(0, y), dx != 0: +-inf for y < 1 (the formula's sign: y < 0)", dm.POWF_RULE),
    _c("POWF-ZERO-BASE-DY-Y2", "powf", (0.0, 2.0), ((0.0, 1.0),), ("0",),
       "powf(0, y), dy != 0: the dy-term is 0 for y > 0", dm.POWF_RULE),
    _c("POWF-ZERO-BASE-DY-YNEG", "powf", (0.0, -1.0), ((0.0, 1.0),), ("-inf",),
       "powf(0, y), dy != 0: for y <= 0 the formula (ln 0 * 0^-1 = -inf)", dm.POWF_RULE),
    _c("POWF-ZERO-BASE-DY-Y0", "powf", (0.0, 0.0), ((0.0, 1.0),), ("-inf",),
       "powf(0, y), dy != 0: for y <= 0 the formula (ln 0 * 0^0 = -inf)", dm.POWF_RULE),
    _c("POWF-NEG-BASE", "powf", (-2.0, 3.0), ((1.0, 0.0), (0.0, 1.0)), ("12", "nan"),
       "zero-direction skipping (powf(-2, 3), dx = 1, dy = 0 gives 12); x < 0, dy != 0: NaN",
       dm.POWF_RULE),
    _c("LN-ZERO", "ln", (0.0,), U1, ("inf", "-inf"), "ln at +0, dx != 0: +-inf by the formula"),
    _c("LOG2-ZERO", "log2", (0.0,), U1, ("inf", "-inf"), "log2 at +0: +-inf by the formula"),
    _c("LOG10-ZERO", "log10", (0.0,), U1, ("inf", "-inf"), "log10 at +0: +-inf by the formula"),
    _c("LN1P-MINUS-ONE", "ln_1p", (-1.0,), U1, ("inf", "-inf"),
       "ln_1p at -1, dx != 0: +-inf by the formula"),
    _c("CONST-NAN", "sqrt", (-1.0,), ((0.0,),), ("0",),
       "a constant has zero derivatives even where its value is NaN"),
    _c("CONST-INF", "exp", (1000.0,), ((0.0,),), ("0",),
       "a constant has zero derivatives even where its value is infinite"),
    _c("SKIP-INF-COEFFICIENT", "mul", (INF, 2.0), ((1.0, 0.0), (0.0, 1.0)), ("2", "inf"),
       "a skipped term's coefficient is not formed: inf * 0 does not turn 0 into NaN"),
    _c("NAN-VALUE", "sin", (NAN,), ((1.0,),), ("nan",),
       "NaN values, nonzero direction: IEEE arithmetic of the rule"),
    _c("ABS-NAN", "abs", (NAN,), ((1.0,),), ("nan",),
       "NaN values, nonzero direction: IEEE arithmetic of the rule"),
)  # fmt: skip


def matches(token: str, x: float) -> bool:
    """Return a transcribed value against a computed one: 0 matches either zero, NaN matches NaN."""
    if token == "nan":  # noqa: S105 - a transcribed value, not a password
        return math.isnan(x)
    return float(token) == x


@dataclass
class Outcome:
    """One case evaluated on one backend."""

    case: Case
    backend: str
    derivs: list[float]
    nonfinite: bool

    @property
    def ok(self) -> bool:
        """Every component equals the ADR's value (False when the ADR does not decide)."""
        exp = self.case.expected
        return exp is not None and all(matches(t, d) for t, d in zip(exp, self.derivs, strict=True))


def evaluate(case: Case, backend: str) -> Outcome:
    """Return the case on the convention model of ``backend``."""
    A = dm.FloatArith(backend)
    r = dm.apply(A, case.op, list(case.args), list(case.dirs), case.param)
    return Outcome(case, backend, [float(d) for d in r.derivs], A.nonfinite)


def component(case: Case, backend: str, j: int) -> tuple[float, bool]:
    """Component ``j`` on the model of ``backend`` and whether it is inexact there.

    Inexact: the double-double rule passed a powf that double-double does not compute exactly
    (:attr:`vectors_gen.dual_model.FloatArith.inexact`) and the component is finite and nonzero,
    so the crate's value is within the operation's registered k, not equal to the ADR's value.
    """
    A = dm.FloatArith(backend)
    d = float(dm.apply(A, case.op, list(case.args), [case.dirs[j]], case.param).derivs[0])
    return d, A.inexact and math.isfinite(d) and d != 0.0


def dd_inexact() -> set[tuple[str, int]]:
    """Return the double-double components within k, not exact (case id, component)."""
    return {(c.cid, j) for c in CASES for j in range(len(c.dirs)) if component(c, "DD", j)[1]}


#: The Rust double-double backend on the convention cases (review of ROADMAP 11.2): a scratch
#: probe evaluated every case's rule with ``ferro_fidelity_real::DoubleDouble`` at f7d913d (issue
#: #26 fixed) and found every component equal to the ADR's value (hi exact, lo 0; NaN and the
#: signed infinities as stated) except these, as (hi, lo). The pytest check ties
#: :func:`dd_inexact` to this record and the value to the registered k; the crate's own test
#: (ROADMAP 11.3) evaluates every case on the crate.
DD_RUST_PROBE: dict[tuple[str, int], tuple[float, float]] = {
    ("POWF-NEG-BASE", 0): (12.0, 9.038581441840642e-32),
}


def failures(backend: str) -> list[str]:
    """Cases whose model on ``backend`` differs from the ADR's values (must be empty)."""
    out = []
    for c in CASES:
        o = evaluate(c, backend)
        if c.expected is not None and not o.ok:
            out.append(f"DUAL-CONV-{c.cid}: {backend} model {o.derivs}, ADR {list(c.expected)}")
    return out


def f64_failures() -> list[str]:
    """Cases whose f64 model differs from the ADR's values (must be empty)."""
    return failures("F64")


def nonfinite_cases() -> list[str]:
    """Cases whose double-double rule divides by zero or has an infinite operand (information)."""
    return [c.cid for c in CASES if evaluate(c, "DD").nonfinite]


def undecided() -> list[str]:
    """Cases ADR-0013 does not decide, with the model's value."""
    return [f"DUAL-CONV-{c.cid}: {c.clause}; model f64 {evaluate(c, 'F64').derivs}"
            for c in CASES if c.expected is None]  # fmt: skip

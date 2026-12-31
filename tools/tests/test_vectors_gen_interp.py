# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the interpolation part of ``vectors_gen`` (ROADMAP 13.1; TST-006, ADR-0019).

Independent checks of the generator model: the exact references against constructions written
here (Vandermonde and confluent Vandermonde solves, a dense moment solve with the spline's
interpolation, continuity and end conditions checked, the expanded bilinear form); the rounding
model against Python's binary64; every stated bound recomputed here from the ADR-0019 amendment's
formulas and proved per case by the interval enclosure; the refuting check's reproducers beyond
the withdrawn bounds; the behaviour outcomes against a table written from the ADR; the truncation
rows within their remainders; planted false bounds caught. No numeric literal is an expected
value (TST-001): expected values come from the cited formulas or from independent computations.
"""

from __future__ import annotations

import functools
import math
import random
import sys
import tomllib
from collections.abc import Sequence
from fractions import Fraction

import mpmath
import pytest
from mpmath import mp, mpf

from vectors_gen import golden
from vectors_gen import interp_vectors as iv

F = Fraction
U53 = F(1, 2**53)

# --- the registered ids (counts and names asserted) ----------------------------------------------

CASE_IDS = (
    "HORNER-DYADIC-3", "HORNER-SEEDED-8", "HORNER-LEADING-8", "HORNER-CANCEL-5",
    "HORNER-ROUNDED-FACT-38", "HORNER-DERIV-REPRO-8", "HORNER-DERIV-REPRO-16", "LAGRANGE-EQUI-5",
    "LAGRANGE-CHEB-8",
    "LAGRANGE-CALLER-ORDER-4", "LAGRANGE-NODE-HIT",
    "HERMITE-M2-3", "HERMITE-MIXED-3", "HERMITE-DUAL-PRIME-4", "HERMITE-EVAL-C0",
    "HERMITE-EVAL-TOP", "HERMITE-COEFFS-M4", "HERMITE-DD-REPRO-2NODES",
    "HERMITE-DD-REPRO-CONFLUENT", "HERMITE-ROUNDED-FACT-M23", "HERMITE-ROUNDED-FACT-M37-DD",
    "SPLINE-NATURAL-6", "SPLINE-CLAMPED-6", "SPLINE-NATURAL-1",
    "SPLINE-TIE-KNOT", "SPLINE-EVAL-M1-NEAR-X0", "SPLINE-EVAL-M0-NEAR-X1",
    "SPLINE-EVAL-M1-EXTRAPOLATE", "SPLINE-EVAL-VALUES", "SPLINE-MOMENTS-ALT-CLAMPED-32",
    "SPLINE-MOMENTS-QUAD-CLAMPED-32", "SPLINE-COMPLEMENT-REPRO", "BILINEAR-3X3",
    "BILINEAR-COMPLEMENT-REPRO",
)  # fmt: skip
F64_ONLY = (
    "HORNER-DERIV-REPRO-8", "HORNER-DERIV-REPRO-16",
    "HERMITE-DD-REPRO-CONFLUENT", "SPLINE-COMPLEMENT-REPRO", "BILINEAR-COMPLEMENT-REPRO",
)  # fmt: skip
#: Multiplicity 37 divides by 36!, exact in double-double only; binary64 refuses it.
DD_ONLY = ("HERMITE-ROUNDED-FACT-M37-DD",)
TRUNC_IDS = (
    "TRUNC-LAGRANGE-SIN-EQUI-8", "TRUNC-LAGRANGE-EXP-CHEB-8", "TRUNC-LAGRANGE-RUNGE-EQUI-12",
    "TRUNC-LAGRANGE-RUNGE-CHEB-12", "TRUNC-HERMITE-SIN-M2-4", "TRUNC-SPLINE-CLAMPED-SIN-8",
    "TRUNC-SPLINE-CLAMPED-X4-8", "TRUNC-BILINEAR-SINCOS",
)  # fmt: skip
#: Expected behaviour outcomes, written from ADR-0019 "Validation and edges" (not from the model).
BEHAVIOUR = {
    "HORNER-EMPTY": "Empty",
    "HORNER-K171": "TooManyDerivatives",  # 171! overflows binary64
    "HORNER-K170": None,
    "HORNER-X-NAN": "NotFinite",
    "HORNER-X-NAN-K171": "NotFinite",  # NotFinite comes before TooManyDerivatives
    # One row per adjacent pair of each method's pinned order (the first error wins):
    "HORNER-EMPTY-X-NAN": "Empty",
    "LAGRANGE-EMPTY-LENGTH": "Empty",
    "LAGRANGE-LENGTH-NAN": "LengthMismatch",
    "LAGRANGE-NAN-DUPLICATE": "NotFinite",
    "LAGRANGE-DUPLICATE-SPAN": "DuplicateNode",
    "LAGRANGE-WEIGHT-OUT": "WeightRange",
    "LAGRANGE-OUT-ELL": "OutOfRange",
    "LAGRANGE-SUM-OVERFLOW": "IntermediateRange",  # the sum is not finite
    "LAGRANGE-WEIGHT-SUBNORMAL": "WeightRange",  # a subnormal product, finite reciprocal
    "HERMITE-EMPTY-LENGTH": "Empty",
    "HERMITE-LENGTH-NAN": "LengthMismatch",
    "HERMITE-NAN-ZERO-MULT": "NotFinite",
    "HERMITE-ZERO-MULT-24": "ZeroMultiplicity",
    "HERMITE-MULT-24-DUPLICATE": "TooManyDerivatives",
    "HERMITE-DUPLICATE-SPAN": "DuplicateNode",
    "HERMITE-SPAN-OUT": "SpanOverflow",
    "SPLINE-EMPTY-LENGTH": "Empty",
    "SPLINE-LENGTH-NAN": "LengthMismatch",
    "SPLINE-NAN-NOT-INCREASING": "NotFinite",
    "SPLINE-NOT-INCREASING-SPAN": "NotIncreasing",
    "SPLINE-SPAN-OUT": "SpanOverflow",
    "BILINEAR-EMPTY-LENGTH": "Empty",
    "BILINEAR-LENGTH-NAN": "LengthMismatch",
    "BILINEAR-NAN-NOT-INCREASING": "NotFinite",
    "BILINEAR-NOT-INCREASING-SPAN": "NotIncreasing",
    "BILINEAR-SPAN-OUT": "SpanOverflow",
    "LAGRANGE-EMPTY": "Empty",
    "LAGRANGE-LENGTH": "LengthMismatch",
    "LAGRANGE-NODE-NAN": "NotFinite",
    "LAGRANGE-X-INF-EXTRAP": "NotFinite",  # +-inf x under either domain
    "LAGRANGE-X-NAN": "NotFinite",  # NaN would pass Inside (every comparison false)
    "LAGRANGE-SIGNED-ZERO-NODES": "DuplicateNode",  # +0 and -0 are one node
    "LAGRANGE-SPAN": "SpanOverflow",
    "LAGRANGE-WEIGHT-RANGE": "WeightRange",  # the product of differences underflows to 0
    "LAGRANGE-ELL-UNDERFLOW": "IntermediateRange",  # l(x) underflows while x is not a node
    "LAGRANGE-ELL-UNDERFLOW-SUM-FINITE": "IntermediateRange",  # l(x) = 0: the floor check
    "LAGRANGE-OUT-OF-RANGE": "OutOfRange",
    "LAGRANGE-EXTRAPOLATE": None,
    "HERMITE-ZERO-MULT": "ZeroMultiplicity",
    "HERMITE-MULT-24": "TooManyDerivatives",  # 23! is not exact in binary64
    "HERMITE-MULT-23": None,  # 22! is exact
    "HERMITE-MULT-37-DD": None,  # 36! is exact in double-double
    "HERMITE-MULT-38-DD": "TooManyDerivatives",  # 37! is not
    "HERMITE-REPEATED-NODE": "DuplicateNode",  # repetition goes through mult
    "HERMITE-DATA-LENGTH": "LengthMismatch",
    "SPLINE-ONE-KNOT": "Empty",
    "SPLINE-NOT-INCREASING": "NotIncreasing",
    "SPLINE-DECREASING": "NotIncreasing",
    "SPLINE-X-NAN": "NotFinite",
    "SPLINE-OUT-OF-RANGE": "OutOfRange",
    "SPLINE-EXTRAPOLATE": None,
    "SPLINE-LAST-KNOT": None,
    "BILINEAR-GRID-LENGTH": "LengthMismatch",
    "BILINEAR-Y-OUT": "OutOfRange",
    "BILINEAR-SPAN": "SpanOverflow",
    "BILINEAR-Y-INF": "NotFinite",
    # ROADMAP 13.2, founder decision 2026-12-29: a subnormal l(x) is refused at evaluation.
    "LAGRANGE-ELL-SUBNORMAL": "IntermediateRange",
    # Review of 13.2: every partial product of l(x) counts, and the floor is pinned per backend.
    "LAGRANGE-ELL-PARTIAL-SUBNORMAL": "IntermediateRange",  # the final l(x) is normal
    "LAGRANGE-ELL-AT-FLOOR": None,  # computed |l(x)| = 2^-1022: x - 1 rounds to -1
    "LAGRANGE-ELL-BELOW-FLOOR": "IntermediateRange",  # the largest subnormal
    "LAGRANGE-ELL-AT-FLOOR-DD": None,  # computed |l(x)| = 2^-960: the low word underflows
    "LAGRANGE-ELL-BELOW-FLOOR-DD": "IntermediateRange",  # just below 2^-960, normal in binary64
    # Caller buffers: BufferShort after LengthMismatch and before NotFinite (amendment 2026-12-29).
    "LAGRANGE-LENGTH-WEIGHTS-SHORT": "LengthMismatch",
    "LAGRANGE-WEIGHTS-SHORT-NAN": "BufferShort",
    "LAGRANGE-WEIGHTS-SHORT": "BufferShort",
    "HERMITE-LENGTH-COEFFS-SHORT": "LengthMismatch",
    "HERMITE-COEFFS-SHORT-NAN": "BufferShort",
    "HERMITE-COEFFS-SHORT": "BufferShort",
    "SPLINE-LENGTH-MOMENTS-SHORT": "LengthMismatch",
    "SPLINE-WORK-SHORT-NAN": "BufferShort",
    "SPLINE-MOMENTS-SHORT": "BufferShort",
    "SPLINE-WORK-SHORT": "BufferShort",
    "SPLINE-BUFFERS-EXACT": None,  # moments n + 1 and work spline_work_len(n + 1) = n + 1
}


# Verifies: TST-006, NUM-046
def test_registered_ids_and_counts() -> None:
    """The registered case, behaviour and truncation sets, by id."""
    cs = iv.cases()
    assert tuple(c.cid for c in cs) == CASE_IDS
    assert len({c.cid for c in cs}) == len(CASE_IDS)
    for c in cs:
        expect = ("F64",) if c.cid in F64_ONLY else ("DD",) if c.cid in DD_ONLY else iv.BACKENDS
        assert c.backends == expect, c.cid
    assert [b for b, _, _ in iv.BEHAVIOUR] == list(BEHAVIOUR)
    assert tuple(r.tid for r in iv.truncation_rows()) == TRUNC_IDS
    assert len(iv.ENTRY_CHECKS) == len(ENTRY_ITEMS)
    outs = list(iv.outcomes())
    assert len(outs) == sum(len(c.backends) for c in cs)


# --- independent references ----------------------------------------------------------------------


def solve(a: list[list[Fraction]], b: list[Fraction]) -> list[Fraction]:
    """Exact Gaussian elimination with partial pivoting on nonzero entries."""
    n = len(b)
    m = [[*row[:], rhs] for row, rhs in zip(a, b, strict=True)]
    for col in range(n):
        piv = next(r for r in range(col, n) if m[r][col] != 0)
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r != col and m[r][col] != 0:
                f = m[r][col] / m[col][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    return [m[i][n] / m[i][i] for i in range(n)]


def poly_derivs(c: Sequence[Fraction], x: Fraction, k: int) -> list[Fraction]:
    """p^(j)(x) of sum c_i x^i, directly."""
    return [
        sum(
            (F(math.factorial(i), math.factorial(i - j)) * ci * x ** (i - j)
             for i, ci in enumerate(c) if i >= j),
            F(0),
        )
        for j in range(k + 1)
    ]  # fmt: skip


def confluent_poly(
    nodes: Sequence[Fraction], mult: Sequence[int], data: Sequence[Fraction]
) -> list[Fraction]:
    """Monomial coefficients of the Hermite interpolant by a confluent Vandermonde solve."""
    n = sum(mult)
    rows, rhs = [], []
    pos = 0
    for x, m in zip(nodes, mult, strict=True):
        for r in range(m):
            rows.append([
                F(math.factorial(i), math.factorial(i - r)) * x ** (i - r) if i >= r else F(0)
                for i in range(n)
            ])  # fmt: skip
            rhs.append(data[pos + r])
        pos += m
    return solve(rows, rhs)


def exact_outputs(case: iv.Case) -> list[Fraction]:
    return [iv.Exact().val(v) for v in iv.run(iv.Exact(), case)]


# Verifies: TST-006, NUM-046
def test_horner_and_lagrange_references() -> None:
    """Exact Horner and Lagrange references against direct constructions."""
    for c in iv.cases():
        p = c.inputs
        if c.method == "horner":
            assert exact_outputs(c) == poly_derivs(p["coeffs"], p["x"], p["k"]), c.cid
        if c.method == "lagrange":
            nodes = p["nodes"]
            van = [[x**i for i in range(len(nodes))] for x in nodes]
            co = solve(van, list(p["values"]))
            assert exact_outputs(c) == [poly_derivs(co, p["x"], 0)[0]], c.cid


# Verifies: TST-006, NUM-046
def test_hermite_references() -> None:
    """Hermite values, derivatives and Newton coefficients, independently."""
    for c in iv.cases():
        p = c.inputs
        if c.method == "hermite":
            co = confluent_poly(p["nodes"], p["mult"], p["data"])
            assert exact_outputs(c) == poly_derivs(co, p["x"], p["k"]), c.cid
        if c.method == "hermite-coeffs":
            co = confluent_poly(p["nodes"], p["mult"], p["data"])
            z = iv.expand(p["nodes"], p["mult"])
            newton = exact_outputs(c)
            for t in (F(1, 3), F(-2, 7), F(5, 2)):
                v, prod = F(0), F(1)
                for k, ck in enumerate(newton):
                    v += ck * prod
                    prod *= t - z[k]
                assert v == poly_derivs(co, t, 0)[0], c.cid


def spline_pieces(
    xs: Sequence[Fraction], ys: Sequence[Fraction], end: iv.End
) -> list[list[Fraction]]:
    """Monomial cubic per interval, by a dense solve of all 4n coefficient conditions."""
    n = len(xs) - 1
    size = 4 * n
    rows: list[list[Fraction]] = []
    rhs: list[Fraction] = []

    def row(piece: int, x: Fraction, d: int) -> list[Fraction]:
        r = [F(0)] * size
        for i in range(d, 4):
            r[4 * piece + i] = F(math.factorial(i), math.factorial(i - d)) * x ** (i - d)
        return r

    for i in range(n):
        rows += [row(i, xs[i], 0), row(i, xs[i + 1], 0)]
        rhs += [ys[i], ys[i + 1]]
    for i in range(1, n):
        for d in (1, 2):
            a, b = row(i - 1, xs[i], d), row(i, xs[i], d)
            rows.append([u - v for u, v in zip(a, b, strict=True)])
            rhs.append(F(0))
    if end.clamped:
        rows += [row(0, xs[0], 1), row(n - 1, xs[n], 1)]
        rhs += [end.left or F(0), end.right or F(0)]
    else:
        rows += [row(0, xs[0], 2), row(n - 1, xs[n], 2)]
        rhs += [F(0), F(0)]
    sol = solve(rows, rhs)
    return [sol[4 * i : 4 * i + 4] for i in range(n)]


# Verifies: TST-006, NUM-046
def test_spline_references() -> None:
    """Spline values against a dense C2 solve with the end conditions."""
    for c in iv.cases():
        if c.method != "spline":
            continue
        p = c.inputs
        pieces = spline_pieces(p["xs"], p["ys"], p["end"])
        i = iv.cell(p["xs"], p["x"])
        assert exact_outputs(c) == poly_derivs(pieces[i], p["x"], 2), c.cid
        moments = iv.spline_moments(iv.Exact(), p["xs"], p["ys"], p["end"])
        for k, xk in enumerate(p["xs"]):
            piece = pieces[min(k, len(pieces) - 1)]
            assert moments[k] == poly_derivs(piece, xk, 2)[2], c.cid


# Verifies: TST-006, NUM-046
def test_spline_eval_and_moment_references() -> None:
    """Given-moment cubics by a 4x4 solve; solved moments against the dense C2 solve."""
    for c in iv.cases():
        p = c.inputs
        if c.method == "spline-eval":
            (x0, x1), (y0, y1), (m0, m1) = p["xs"], p["ys"], p["moments"]
            rows = [[x**i for i in range(4)] for x in (x0, x1)]
            rows += [[F(0), F(0), F(2), 6 * x] for x in (x0, x1)]
            co = solve(rows, [y0, y1, m0, m1])
            assert exact_outputs(c) == poly_derivs(co, p["x"], 2), c.cid
        if c.method == "spline-moments":
            pieces = spline_pieces(p["xs"], p["ys"], p["end"])
            want = [
                poly_derivs(pc, xk, 2)[2]
                for pc, xk in zip([*pieces, pieces[-1]], p["xs"], strict=True)
            ]
            assert exact_outputs(c) == want, c.cid


# Verifies: TST-006, NUM-046
def test_bilinear_references() -> None:
    """Bilinear value and partials against the expanded form."""
    for c in iv.cases():
        if c.method != "bilinear":
            continue
        p = c.inputs
        xs, ys, g, x, y = p["xs"], p["ys"], p["grid"], p["x"], p["y"]
        nx = len(xs)
        ix, iy = iv.cell(xs, x), iv.cell(ys, y)
        f00, f10 = g[iy * nx + ix], g[iy * nx + ix + 1]
        f01, f11 = g[(iy + 1) * nx + ix], g[(iy + 1) * nx + ix + 1]
        hx, hy = xs[ix + 1] - xs[ix], ys[iy + 1] - ys[iy]
        t, s = (x - xs[ix]) / hx, (y - ys[iy]) / hy
        cross = f00 - f10 - f01 + f11
        want = [
            f00 + (f10 - f00) * t + (f01 - f00) * s + cross * t * s,
            ((f10 - f00) + cross * s) / hx,
            ((f01 - f00) + cross * t) / hy,
        ]
        assert exact_outputs(c) == want, c.cid


# Verifies: TST-006, NUM-046
def test_inputs_are_binary64() -> None:
    """Every registered input is a binary64 value."""
    for c in iv.cases():
        assert iv.input_findings(c) == [], c.cid
        for v in c.inputs.values():
            vals = v if isinstance(v, list) else [v]
            for q in vals:
                if isinstance(q, Fraction):
                    assert Fraction(float(q)) == q, c.cid


# --- the arithmetic models -----------------------------------------------------------------------


# Verifies: TST-006, NUM-047
def test_rounding_model_is_binary64() -> None:
    """Rounded(53) equals Python's binary64 on every case and on samples."""
    for c in iv.cases():
        assert iv.native_findings(c) == [], c.cid
    rng = random.Random("interp-test-rounding")  # noqa: S311 - reproducible samples
    for _ in range(2000):  # lint: allow-literal(sample count)
        q = Fraction(rng.randint(-(2**80), 2**80), rng.randint(1, 2**70))
        assert iv.round_frac(q, 53) == Fraction(float(q))


# Verifies: TST-006, NUM-047
def test_horner_value_entries_agree() -> None:
    """Horner and horner_derivs give the same value bits, every backend."""
    for c in iv.cases():
        if c.method != "horner":
            continue
        p = c.inputs
        for b in c.backends:
            ar = iv.Rounded(iv.PREC[b], iv.FLOOR[b])
            v = iv.horner(ar, p["coeffs"], p["x"])
            d = iv.horner_derivs(iv.Rounded(iv.PREC[b], iv.FLOOR[b]), p["coeffs"], p["x"], 0)
            assert v == d[0], c.cid
        assert iv.horner(iv.Exact(), p["coeffs"], p["x"]) == poly_derivs(p["coeffs"], p["x"], 0)[0]


# Verifies: TST-006, NUM-046
def test_double_double_unit_is_the_registered_division_bound() -> None:
    """The double-double e is the largest registered operation bound."""
    with iv.REAL_ROWS.open("rb") as fh:
        reg = {r["id"]: r["tolerance"]["abs"] for r in tomllib.load(fh)["vector"]}
    for op, rid in (("add", "REAL-DD-ADD-REL-ERR"), ("sub", "REAL-DD-SUB-REL-ERR"),
                    ("mul", "REAL-DD-MUL-REL-ERR"), ("div", "REAL-DD-DIV-REL-ERR")):  # fmt: skip
        assert iv.dd_bounds()[op] == F(str(reg[rid])) / 2**106, op
    rows = iv.dd_bounds()
    assert set(rows) == set(iv.OPS)
    assert iv.unit("DD") == max(rows.values())
    assert iv.unit("F64") == U53


# --- the stated bounds, recomputed here ----------------------------------------------------------


def g(k: int, e: Fraction) -> Fraction:
    return k * e / (1 - k * e)


def basis(nodes: Sequence[Fraction], x: Fraction) -> list[Fraction]:
    out = []
    for j in range(len(nodes)):
        vals = [F(1) if i == j else F(0) for i in range(len(nodes))]
        co = solve([[v**i for i in range(len(nodes))] for v in nodes], vals)
        out.append(poly_derivs(co, x, 0)[0])
    return out


def delta_m(
    xs: Sequence[Fraction], ys: Sequence[Fraction], end: iv.End, e: Fraction
) -> tuple[Fraction, list[Fraction]]:
    """The amendment's delta_M, with the moments from the dense C2 solve."""
    n = len(xs) - 1
    h = [xs[i + 1] - xs[i] for i in range(n)]
    dv = [(ys[i + 1] - ys[i]) / h[i] for i in range(n)]
    eta = g(2, e) + g(4, e) * (1 + g(2, e)) / (1 - g(1, e))
    r = F(0)
    idx = range(n + 1) if end.clamped else range(1, n)
    for i in idx:
        if end.clamped and i == 0:
            r = max(r, g(5, e) * 6 * (abs(dv[0]) + abs(end.left or F(0))) / (2 * h[0]))
        elif end.clamped and i == n:
            r = max(r, g(5, e) * 6 * (abs(dv[-1]) + abs(end.right or F(0))) / (2 * h[-1]))
        else:
            r = max(r, g(5, e) * 6 * (abs(dv[i]) + abs(dv[i - 1])) / (2 * (h[i - 1] + h[i])))
    pieces = spline_pieces(xs, ys, end)
    mom = [poly_derivs(pc, xk, 2)[2] for pc, xk in zip([*pieces, pieces[-1]], xs, strict=True)]
    dm = (2 * r + 3 * eta * max(abs(v) for v in mom)) / (1 - 3 * eta) if len(idx) else F(0)
    return dm, mom


def eval_bound(  # noqa: PLR0913, PLR0917
    xs: Sequence[Fraction],
    ys: Sequence[Fraction],
    mom: Sequence[Fraction],
    dm: Fraction,
    x: Fraction,
    e: Fraction,
) -> list[Fraction]:
    """The amendment's s, s', s'' bounds (counts 12/8/7, 9/5/5, 5)."""
    i = iv.cell(xs, x)
    hh, a, b = xs[i + 1] - xs[i], abs(x - xs[i]), abs(xs[i + 1] - x)
    m0, m1 = abs(mom[i]) + dm, abs(mom[i + 1]) + dm
    bs = (
        g(12, e) * (m0 * b**3 + m1 * a**3) / (6 * hh)
        + g(8, e) * (abs(ys[i]) / hh + m0 * hh / 6) * b
        + g(7, e) * (abs(ys[i + 1]) / hh + m1 * hh / 6) * a
        + dm * ((a**3 + b**3) / (6 * hh) + hh * (a + b) / 6)
    )
    b1 = (
        g(9, e) * (m1 * a**2 + m0 * b**2) / (2 * hh)
        + g(5, e) * abs(ys[i + 1] - ys[i]) / hh
        + g(5, e) * (m0 + m1) * hh / 6
        + dm * ((a**2 + b**2) / (2 * hh) + hh / 3)
    )
    b2 = g(5, e) * (m0 * b + m1 * a) / hh + dm * (a + b) / hh
    return [bs, b1, b2]


def longest(z: Sequence[Fraction], i: int, d: int) -> int:
    """Longest rounding path into table entry (i, d), recursively (amendment §3 counts).

    Memoised per call: the recursion visits each (i, d) once, so the depth-37 tables of the
    rounded-j! cases (ROADMAP 13.2) stay quadratic instead of exponential.
    """
    zz = tuple(z)

    @functools.cache
    def rec(i: int, d: int) -> int:
        if d == 0:
            return 0
        if zz[i] == zz[i - d]:
            return 0 if d <= 2 else 1
        return 3 + max(rec(i, d - 1), rec(i - 1, d - 1))

    return rec(i, d)


def recomputed_bound(c: iv.Case, backend: str) -> list[Fraction]:  # noqa: PLR0911, PLR0912
    """The ADR-0019 amendment's bounds, typed again from its text."""
    e = iv.unit(backend)
    p = c.inputs
    if c.method == "horner":
        a, x = p["coeffs"], p["x"]
        n = len(a) - 1
        out = []
        for j in range(p["k"] + 1):
            s = sum(
                (math.comb(i, j) * abs(a[i]) * abs(x) ** (i - j) for i in range(j, n + 1)), F(0)
            )
            out.append(math.factorial(j) * g(2 * n + (j >= 3), e) * s if j <= n else F(0))
        return out
    if c.method == "lagrange":
        nodes, f, x = p["nodes"], p["values"], p["x"]
        if x in nodes:  # the exact-hit branch returns f_j: no rounding
            return [F(0)]
        n = len(nodes) - 1
        return [
            g(5 * n + 5, e)
            * sum((abs(lj * fj) for lj, fj in zip(basis(nodes, x), f, strict=True)), F(0))
        ]
    if c.method in ("hermite", "hermite-coeffs"):
        z = iv.expand(p["nodes"], p["mult"])
        nn = len(z)
        # |T| by its definition, entries added.
        owner = [i for i, m in enumerate(p["mult"]) for _ in range(m)]
        first = [sum(p["mult"][:i]) for i in range(len(p["mult"]))]
        t = [abs(p["data"][first[owner[i]]]) for i in range(nn)]
        for d in range(1, nn):
            for i in range(nn - 1, d - 1, -1):
                if z[i] == z[i - d]:
                    t[i] = abs(p["data"][first[owner[i]] + d]) / math.factorial(d)
                else:
                    t[i] = (t[i] + t[i - 1]) / abs(z[i] - z[i - d])
        if c.method == "hermite-coeffs":
            return [g(longest(z, k, k), e) * t[k] for k in range(nn)]
        out = []
        for j in range(p["k"] + 1):
            tot = F(0)
            for k in range(j, nn):
                ev = 3 * (nn - 1) if k == nn - 1 else 3 * k + 1
                dist = [abs(p["x"] - zi) for zi in z[:k]]
                # e_{k-j} of the distances: the coefficient of s^j in prod (d_i + s).
                poly = [F(1)]
                for dd in dist:
                    poly = [
                        a * dd + (poly[i - 1] if i else F(0)) for i, a in enumerate([*poly, F(0)])
                    ]
                coef = poly[j] if j < len(poly) else F(0)
                tot += g(longest(z, k, k) + ev + (j >= 3), e) * t[k] * coef
            out.append(math.factorial(j) * tot)
        return out
    if c.method == "spline":
        dm, mom = delta_m(p["xs"], p["ys"], p["end"], e)
        return eval_bound(p["xs"], p["ys"], mom, dm, p["x"], e)
    if c.method == "spline-eval":
        return eval_bound(p["xs"], p["ys"], p["moments"], F(0), p["x"], e)
    if c.method == "spline-moments":
        dm, mom = delta_m(p["xs"], p["ys"], p["end"], e)
        natural = not p["end"].clamped
        return [F(0) if natural and k in (0, len(mom) - 1) else dm for k in range(len(mom))]
    xs, ys, gr, x, y = p["xs"], p["ys"], p["grid"], p["x"], p["y"]
    ix, iy = iv.cell(xs, x), iv.cell(ys, y)
    nx = len(xs)
    f00, f10 = gr[iy * nx + ix], gr[iy * nx + ix + 1]
    f01, f11 = gr[(iy + 1) * nx + ix], gr[(iy + 1) * nx + ix + 1]
    hx, hy = xs[ix + 1] - xs[ix], ys[iy + 1] - ys[iy]
    t, tb = (x - xs[ix]) / hx, (xs[ix + 1] - x) / hx
    s, sb = (y - ys[iy]) / hy, (ys[iy + 1] - y) / hy
    val = g(11, e) * (abs(tb * sb * f00) + abs(t * sb * f10) + abs(tb * s * f01) + abs(t * s * f11))
    fx = g(8, e) * (abs(sb) * (abs(f10) + abs(f00)) + abs(s) * (abs(f11) + abs(f01))) / hx
    fy = g(8, e) * (abs(tb) * (abs(f01) + abs(f00)) + abs(t) * (abs(f11) + abs(f10))) / hy
    return [val, fx, fy]


# Verifies: TST-006, NUM-046
def test_stated_bounds_match_their_formulas() -> None:
    """Every stated bound equals the amendment's formula, retyped here."""
    for c in iv.cases():
        for b in c.backends:
            assert iv.stated(c, b) == recomputed_bound(c, b), (c.cid, b)


# Verifies: TST-006, NUM-046
def test_path_counts() -> None:
    """The divided-difference and Newton evaluation rounding counts."""
    # ADR §3's 3d + 1 (valid, loose by one), and the exact longest paths the bounds use.
    assert [iv.table_count(d) for d in range(4)] == [3 * d + 1 for d in range(4)]
    a, b = F(1, 4), F(3, 4)
    assert iv.table_counts([a, b], [1, 1]) == [0, 3]  # one difference quotient
    assert iv.table_counts([a, b], [2, 1]) == [0, 0, 6]  # f'(a) exact, then two levels
    assert iv.table_counts([a], [4]) == [0, 0, 0, 1]  # the third derivative over 3! divides once
    assert iv.table_counts([a, b, F(1)], [1, 1, 1]) == [0, 3, 6]
    # N = 3: c_0 and c_1 are added (1 + 3k), the top c_2 is not (3 (N - 1)).
    assert [iv.eval_count(k, 3) for k in range(3)] == [1, 4, 6]


# Verifies: TST-006, NUM-046
def test_every_stated_bound_is_proved_by_its_enclosure() -> None:
    """Enclosure, model and rounded result within every stated bound."""
    for o in iv.outcomes():
        assert iv.outcome_findings(o) == [], (o.case.cid, o.backend)
        assert o.tiny == 0
        for b, enc, mod, rnd in zip(o.bound, o.enclosure, o.model, o.rounded, strict=True):
            assert mod <= enc <= b
            assert rnd <= b
            assert (mod > 0) == (enc > 0), o.case.cid  # the model moves every rounded output


# Verifies: TST-006, NUM-046
def test_targets_are_four_times_the_model_rounded_up() -> None:
    """Targets: 4 x the model, rounded up to two significant digits."""
    for o in iv.outcomes():
        for mod, tgt in zip(o.model, o.target, strict=True):
            if mod == 0:
                assert tgt == 0
                continue
            four = 4 * mod  # ADR-0019 "Calibrated targets": 4 x the model
            assert tgt >= four
            digits = mpmath.nstr(
                mpf(tgt.numerator) / tgt.denominator, 3, min_fixed=-math.inf, max_fixed=-math.inf
            )
            mant = digits.split("e")[0].replace("-", "").replace(".", "").rstrip("0")
            assert len(mant) <= 2, digits


# --- reproducers ---------------------------------------------------------------------------------


def outcome_of(cid: str, backend: str = "F64") -> iv.Outcome:
    return iv.outcome(next(c for c in iv.cases() if c.cid == cid), backend)


# Verifies: TST-006, NUM-046
def test_horner_derivative_reproducers_beat_the_withdrawn_bound() -> None:
    """Horner derivatives beyond gamma_{2(n-j)}, within gamma_2n."""
    for n in (8, 16):
        o = outcome_of(f"HORNER-DERIV-REPRO-{n}")
        p = o.case.inputs
        j = n - 1
        former = math.factorial(j) * iv.former_horner_bound(p["coeffs"], p["x"], j)
        assert o.rounded[j] > former
        assert o.rounded[j] <= o.bound[j]


# Verifies: TST-006, NUM-046
def test_divided_difference_reproducers_beat_the_withdrawn_bound() -> None:
    """Two-node and confluent coefficients beyond gamma_K, K the depth."""
    for cid, depth in (("HERMITE-DD-REPRO-2NODES", 1), ("HERMITE-DD-REPRO-CONFLUENT", 2)):
        o = outcome_of(cid)
        p = o.case.inputs
        tab = iv.hermite_abs_table(p["nodes"], p["mult"], p["data"])
        assert o.rounded[depth] > iv.gamma(depth, U53) * tab[depth], cid
        assert o.rounded[depth] <= o.bound[depth], cid
        # The figures the ADR-0019 amendment quotes (seeded 4000-draw search), to two decimals.
        figure = {"HERMITE-DD-REPRO-2NODES": "2.63", "HERMITE-DD-REPRO-CONFLUENT": "3.45"}[cid]
        assert f"{float(o.rounded[depth] / (U53 * tab[depth])):.2f}" == figure, cid


# Verifies: TST-006, NUM-046
def test_node_hit_is_exact() -> None:
    """An exact node hit returns the data exactly, bound 0, both backends."""
    c = next(c for c in iv.cases() if c.cid == "LAGRANGE-NODE-HIT")
    j = c.inputs["nodes"].index(c.inputs["x"])
    for b in c.backends:
        o = iv.outcome(c, b)
        assert o.exact == [c.inputs["values"][j]]
        assert o.bound == [0]
        assert o.enclosure == [0]
        assert o.rounded == [0]


# Verifies: TST-006, NUM-047
def test_spline_complement_reproducer() -> None:
    """B = x1 - x directly holds the bound; b = h - a misses it."""
    o = outcome_of("SPLINE-COMPLEMENT-REPRO")
    p = o.case.inputs
    x0, x1, x, y0 = (float(p["xs"][0]), float(p["xs"][1]), float(p["x"]), float(p["ys"][0]))
    h = x1 - x0
    former = Fraction(y0 / h * (h - (x - x0)))
    assert o.rounded[0] <= o.bound[0]
    assert abs(former - o.exact[0]) > 2**30 * o.bound[0]  # lint: allow-literal(nine decades)


# Verifies: TST-006, NUM-047
def test_bilinear_complement_reproducer() -> None:
    """The direct complement holds the bound; 1 - t misses it by far."""
    o = outcome_of("BILINEAR-COMPLEMENT-REPRO")
    former = abs(iv.former_bilinear_value(o.case) - o.exact[0])
    assert o.rounded[0] <= o.bound[0]
    assert former > 2**30 * o.bound[0]  # lint: allow-literal(nine decades past the bound)
    # The figure ADR-0019 §5 quotes: the withdrawn order's error relative to |p|, in u.
    assert f"{float(former / (U53 * abs(o.exact[0]))):.1e}" == "2.4e+12"


# --- behaviour and edges -------------------------------------------------------------------------


# Verifies: TST-006, API-014
def test_behaviour_outcomes_match_the_adr_table() -> None:
    """Every behaviour input gets the variant ADR-0019 assigns it."""
    assert dict(iv.behaviour()) == BEHAVIOUR


# Verifies: TST-006, API-014
def test_derivative_limits_are_literal() -> None:
    """170! is the largest finite factorial; 22! and 36! the largest exact (53 and 106 bits)."""
    assert iv.MAX_FACT_F64 == 170
    assert iv.EXACT_FACT == {"F64": 22, "DD": 36}
    assert math.isfinite(float(math.factorial(170)))
    with pytest.raises(OverflowError):
        float(math.factorial(171))

    def odd_bits(j: int) -> int:
        f = math.factorial(j)
        return (f // (f & -f)).bit_length()

    assert odd_bits(22) <= 53 < odd_bits(23)
    assert odd_bits(36) <= 106 < odd_bits(37)
    rows = {b: p for b, _, p in iv.BEHAVIOUR}
    assert rows["HORNER-K170"]["k"] == 170
    assert rows["HORNER-K171"]["k"] == 171
    assert rows["HERMITE-MULT-23"]["mult"] == [23]
    assert rows["HERMITE-MULT-24"]["mult"] == [24]
    assert rows["HERMITE-MULT-37-DD"]["mult"] == [37]
    assert rows["HERMITE-MULT-38-DD"]["mult"] == [38]


# Verifies: TST-006, NUM-047
def test_cell_search_tie_rules() -> None:
    """Interior knots go right; the last knot and above use the last cell."""
    axis = [F(0), F(1), F(2), F(3)]
    assert iv.cell(axis, F(1)) == 1
    assert iv.cell(axis, F(2)) == 2
    assert iv.cell(axis, F(3)) == 2
    assert iv.cell(axis, F(7)) == 2
    assert iv.cell(axis, F(-1)) == 0
    assert iv.cell(axis, F(1, 2)) == 0


# Verifies: TST-006, API-014
def test_subnormal_ell_is_refused_and_only_by_its_check() -> None:
    """The review's case: l(x) subnormal, the sum and result finite; the bound would fail."""
    p = next(q for b, _, q in iv.BEHAVIOUR if b == "LAGRANGE-ELL-SUBNORMAL")
    nodes, vals, x = p["nodes"], p["values"], p["x"]
    assert x not in nodes
    assert min(nodes) <= x <= max(nodes)
    ell = math.prod(x - v for v in nodes)
    assert ell != 0.0
    assert abs(ell) < sys.float_info.min  # below the binary64 normal range
    ws = [1.0 / math.prod(xj - xk for k, xk in enumerate(nodes) if k != j)
          for j, xj in enumerate(nodes)]  # fmt: skip
    tot = math.fsum(w * f / (x - xj) for w, f, xj in zip(ws, vals, nodes, strict=True))
    assert math.isfinite(tot)
    assert math.isfinite(ell * tot)
    # The binary64 result against the exact interpolant: outside gamma_{5n+5} sum |l_j f_j|.
    fn, fv, fx = [F(v) for v in nodes], [F(v) for v in vals], F(x)
    basis = [math.prod(((fx - xk) / (xj - xk) for k, xk in enumerate(fn) if k != j), start=F(1))
             for j, xj in enumerate(fn)]  # fmt: skip
    exact = sum((b_ * f for b_, f in zip(basis, fv, strict=True)), F(0))
    got = F(iv.lagrange_eval(iv.Native(), fn, fv, fx))
    n = len(nodes) - 1
    g = (5 * n + 5) * U53 / (1 - (5 * n + 5) * U53)
    assert abs(got - exact) > g * sum((abs(b_ * f) for b_, f in zip(basis, fv, strict=True)), F(0))
    assert f"{float(abs(got - exact) / abs(exact)):.1e}" == "1.9e-10"  # the review's figure
    assert iv.validate("lagrange", p) == "IntermediateRange"


# Verifies: TST-006, API-014
def test_partial_subnormal_ell_is_refused() -> None:
    """Review of 13.2: a subnormal partial product of l(x) with a normal final l(x) is refused."""
    p = next(q for b, _, q in iv.BEHAVIOUR if b == "LAGRANGE-ELL-PARTIAL-SUBNORMAL")
    nodes, vals, x = p["nodes"], p["values"], p["x"]
    assert x not in nodes
    assert min(nodes) <= x <= max(nodes)
    partial = (x - nodes[0]) * (x - nodes[1])
    assert partial != 0.0
    assert abs(partial) < sys.float_info.min  # the running product is subnormal
    assert abs(partial * (x - nodes[2])) >= sys.float_info.min  # the final l(x) is normal
    fn, fv, fx = [F(v) for v in nodes], [F(v) for v in vals], F(x)
    basis = [math.prod(((fx - xk) / (xj - xk) for k, xk in enumerate(fn) if k != j), start=F(1))
             for j, xj in enumerate(fn)]  # fmt: skip
    exact = sum((b_ * f for b_, f in zip(basis, fv, strict=True)), F(0))
    got = F(iv.lagrange_eval(iv.Native(), fn, fv, fx))
    n = len(nodes) - 1
    g = (5 * n + 5) * U53 / (1 - (5 * n + 5) * U53)
    assert abs(got - exact) > g * sum((abs(b_ * f) for b_, f in zip(basis, fv, strict=True)), F(0))
    assert f"{float(abs(got - exact) / abs(exact)):.1e}" == "6.3e-11"  # the review's figure
    assert iv.validate("lagrange", p) == "IntermediateRange"
    assert iv.validate("lagrange", {**p, "x": 0.5}) is None  # the same data, a normal product


# Verifies: TST-006, API-014
def test_spline_work_len() -> None:
    """One work entry per knot from 2 knots on, None below (ADR-0019 amendment 2026-12-29)."""
    assert [iv.spline_work_len(k) for k in range(5)] == [None, None, 2, 3, 4]


# Verifies: TST-006, NUM-046
def test_rounded_factorial_path_is_exercised() -> None:
    """Registered outputs of order j >= 23 (f64) and j >= 37 (double-double), with j! inexact."""
    assert iv.fact_const(iv.Rounded(53, iv.FLOOR["F64"]), 23) != math.factorial(23)
    assert iv.fact_const(iv.Rounded(53, iv.FLOOR["F64"]), 22) == math.factorial(22)
    assert iv.fact_const(iv.Rounded(106, iv.FLOOR["DD"]), 37) != math.factorial(37)
    assert iv.fact_const(iv.Rounded(106, iv.FLOOR["DD"]), 36) == math.factorial(36)
    reach: dict[str, int] = {"F64": 0, "DD": 0}
    mults: set[int] = set()
    for c in iv.cases():
        if c.method not in ("horner", "hermite"):
            continue
        deg = len(c.inputs["coeffs"]) - 1 if c.method == "horner" else sum(c.inputs["mult"]) - 1
        if c.method == "hermite":
            mults |= set(c.inputs["mult"])
        exact = exact_outputs(c)
        for b in c.backends:
            top = min(c.inputs["k"], deg)
            assert exact[top] != 0, c.cid  # the output is not an exact zero
            reach[b] = max(reach[b], top)
    assert reach["F64"] >= 23
    assert reach["DD"] >= 37
    assert {23, 37} <= mults  # the largest exact r! divisions: 22! (f64) and 36! (double-double)


# Verifies: TST-006, API-014
def test_lagrange_dual_limitation_at_a_node() -> None:
    """The exact-hit branch loses the derivative; Hermite gives p'(x_j)."""
    branch, exact = iv.lagrange_dual_at_node()
    nodes = [F(k) for k in range(4)]
    co = solve([[v**i for i in range(4)] for v in nodes], [F(1), F(3), F(-2), F(5)])
    assert exact == poly_derivs(co, F(1), 1)[1]
    assert branch == 0
    assert exact != branch


# Verifies: TST-006, NUM-046
def test_bilinear_underflow_edge() -> None:
    """The gamma_11 bound assumes no underflow; the edge row shows why."""
    exact, got, bound, tiny = iv.bilinear_underflow_edge()
    assert exact == F(2) ** 700 * F(2) ** -600 / (F(2) ** 600 + F(2) ** -600)
    assert got == 0
    assert abs(got - exact) > bound
    assert tiny > 0


# --- truncation ----------------------------------------------------------------------------------


# Verifies: TST-006, NUM-046
def test_truncation_rows() -> None:
    """Observed sup within every claimed remainder; Runge as documented."""
    rows = {r.tid: r for r in iv.truncation_rows()}
    for r in rows.values():
        if r.remainder is not None:
            assert 0 < r.observed <= r.remainder, r.tid
    equi, cheb = rows["TRUNC-LAGRANGE-RUNGE-EQUI-12"], rows["TRUNC-LAGRANGE-RUNGE-CHEB-12"]
    assert equi.remainder is None
    assert cheb.remainder is None
    assert equi.observed > 1 > cheb.observed
    # x^4 on uniform knots: the clamped spline's error is the cubic Hermite term h^4 f''''/384.
    with mp.workprec(iv.REF_BITS):
        h = mpf(1) / 4
        want = h**4 * math.factorial(4) / (2**7 * 3)
        x4 = rows["TRUNC-SPLINE-CLAMPED-X4-8"].observed
        assert abs(x4 - want) < want * mpf(2) ** -200


# Verifies: TST-006, NUM-046
def test_truncation_remainders_recomputed() -> None:
    """Every claimed remainder retyped from its formula (bound constant and sample grid)."""
    rows = {r.tid: r for r in iv.truncation_rows()}
    with mp.workprec(iv.REF_BITS):

        def grid(lo: mpf, hi: mpf, n: int) -> list[mpf]:
            return [lo + (hi - lo) * mpf(i) / n for i in range(n + 1)]

        def prod(z: Sequence[mpf], x: mpf) -> mpf:
            out = mpf(1)
            for v in z:
                out *= x - v
            return out

        def lag(nodes: list[mpf], dmax: mpf) -> mpf:
            pts = [
                x for x in grid(min(nodes), max(nodes), iv.SAMPLES * len(nodes)) if x not in nodes
            ]
            return dmax / mpmath.factorial(len(nodes)) * max(abs(prod(nodes, x)) for x in pts)

        want = {
            "TRUNC-LAGRANGE-SIN-EQUI-8": lag([mpf(i) / 8 for i in range(9)], mpf(1)),
            "TRUNC-LAGRANGE-EXP-CHEB-8": lag(
                [mpmath.cos((2 * i + 1) * mpmath.pi / 18) for i in range(9)], mpmath.e
            ),
            "TRUNC-SPLINE-CLAMPED-SIN-8": mpf(5) / 384 * (mpf(1) / 4) ** 4,
            "TRUNC-SPLINE-CLAMPED-X4-8": mpf(5) / 384 * (mpf(1) / 4) ** 4 * math.factorial(4),
            "TRUNC-BILINEAR-SINCOS": ((mpf(1) / 2) ** 2 + (mpf(1) / 4) ** 2) / 8,
        }
        hn = [mpf(i) / 3 for i in range(4)]
        z = [v for v in hn for _ in range(2)]
        pts = [x for x in grid(hn[0], hn[-1], iv.SAMPLES * 4) if x not in hn]
        want["TRUNC-HERMITE-SIN-M2-4"] = max(abs(prod(z, x)) for x in pts) / mpmath.factorial(8)
        for tid, w in want.items():
            assert abs(rows[tid].remainder - w) <= w * mpf(2) ** -200, tid
    assert iv.SAMPLES == 64


# Verifies: TST-006, NUM-046
def test_calibration_patterns_pinned() -> None:
    """The nine sign patterns of ADR-0019's model, and what each one moves."""
    assert iv.PATTERNS == ("plus", "minus", "alt", "r0", "r1", "r2", "r3", "u0", "u1")
    seqs = {}
    for p in iv.PATTERNS:
        sg = iv.Signs(p)
        seqs[p] = [sg.next() for _ in range(64)]
    assert set(seqs["plus"]) == {1}
    assert set(seqs["minus"]) == {-1}
    assert seqs["alt"] == [F(1) if i % 2 == 0 else F(-1) for i in range(64)]
    for p in ("r0", "r1", "r2", "r3"):
        assert set(seqs[p]) == {1, -1}, p
    for p in ("u0", "u1"):
        assert all(-1 <= v <= 1 for v in seqs[p])
        assert any(abs(v) != 1 for v in seqs[p]), p
    assert len({tuple(v) for v in seqs.values()}) == len(iv.PATTERNS)


# --- planted false bounds are caught -------------------------------------------------------------


# Verifies: TST-006, NUM-046
def test_planted_false_bounds_are_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """The verifier rejects bounds that are too small."""
    cases = {c.cid: c for c in iv.cases()}
    monkeypatch.setattr(iv, "table_counts", lambda nodes, mult: [0] * sum(mult))
    assert iv.outcome_findings(iv.outcome(cases["HERMITE-DD-REPRO-2NODES"], "F64"))
    monkeypatch.undo()
    real = iv.horner_bound
    monkeypatch.setattr(
        iv,
        "horner_bound",
        lambda a, x, k, e: [
            math.factorial(j) * iv.former_horner_bound(a, x, j) if j < len(a) - 1 else b
            for j, b in enumerate(real(a, x, k, e))
        ],
    )
    assert iv.outcome_findings(iv.outcome(cases["HORNER-DERIV-REPRO-8"], "F64"))
    monkeypatch.undo()
    monkeypatch.setattr(iv, "gamma", lambda k, e: k * e / 2 / (1 - k * e))
    assert any(iv.outcome_findings(iv.outcome(c, "F64")) for c in cases.values())


# --- entry checks and the CLI --------------------------------------------------------------------

#: Every constant ADR-0019 marked "entry check" (source-check table and §1-3).
ENTRY_ITEMS = ("Horner forward error", "Horner derivatives", "Barycentric first form",
               "Tridiagonal solve", "Divided differences")  # fmt: skip


# Verifies: TST-006, NUM-046
def test_entry_checks_resolved() -> None:
    """Each entry-check constant resolved: read, or derived and proved."""
    items = [i for i, _, _ in iv.ENTRY_CHECKS]
    for name in ENTRY_ITEMS:
        assert sum(i.startswith(name) for i in items) == 1, name
    assert {s for _, s, _ in iv.ENTRY_CHECKS} == {"derived here"}


# Verifies: TST-006, NUM-046
@pytest.mark.parametrize(
    "mode",
    [
        "interp-cases",
        "interp-bounds",
        "interp-behaviour",
        "interp-truncation",
        "interp-entry-checks",
        "interp-verify",
    ],
)
def test_cli_modes(mode: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Every interp-* mode runs and the verify mode finds nothing."""
    assert golden.main([mode]) == 0
    out = capsys.readouterr().out.splitlines()
    want = {
        "interp-cases": len(CASE_IDS),
        "interp-behaviour": len(BEHAVIOUR) + 2,
        "interp-truncation": len(TRUNC_IDS),
        "interp-entry-checks": len(ENTRY_ITEMS),
        "interp-verify": 1,
    }
    if mode in want:
        assert len(out) == want[mode]

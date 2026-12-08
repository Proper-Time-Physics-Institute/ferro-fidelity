# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Reference solutions of the ADR-0011 test problems (ROADMAP 7.1; TST-006, NUM-021 to NUM-025).

Every reference is computed for the **rounded data the solver receives** (ADR-0011, "Two kinds of
reference"), with mpmath as a black box:

* **Least squares** by two independent routes: mpmath's QR (``mp.qr``) at the working precision
  (256 bits) and at the check precision (384 bits), and the normal equations A_s^T A_s y = A_s^T b
  solved by mpmath's Cholesky at :data:`NORMAL_PREC` (768) bits. The coefficients from all three
  must round to the same 45 significant digits; the residual vector and the covariance, written
  from the 384-bit route, must round to the same digits as the normal equations (components below
  10^-45 of their vector's norm in both are written as 0). A_s is the exactly weighted (sqrt(w_i)
  at the working precision; rows of zero weight left out) or whitened (by mpmath's Cholesky factor
  of V) design with the solver's power-of-two equilibration, which is reproduced from the exact
  column norms.
* **kappa_2(A_s)** and ||A_s||_2 from the singular values of the QR route's R (``mp.svd_r``) at 256
  and 384 bits (equal to 45 digits); **kappa_2(V)** and cond_2(R_V^T) = || |R_V^-T| |R_V^T| ||_2
  for the GLS problems.
* **Backward error** of any candidate solution: Walden, Karlson & Sun's normwise backward error
  with weight theta = 1 (``backward_error``), with sigma_min of the m x (n + m) matrix
  [A, phi (I - r r^T/||r||^2)] obtained on the invariant subspace span(A, r) (an (n + 1)-square
  eigenproblem) and phi^2 on its orthogonal complement.
* **Cholesky:** exact rational pivots d_j of A = L D L^T (``fractions.Fraction``), the factor
  R = sqrt(D) L^T at 256 and 384 bits, the exact breakdown column, the exact kappa_1(A), and
  kappa_2 of D^-1 A D^-1 (D = diag(a_jj)^(1/2)) from ``mp.eigsy``.
* **Eigen-decompositions** by ``mp.eigsy`` at 256 and 384 bits (equal to 45 digits); eigenvectors
  only for eigenvalues whose relative gap exceeds :data:`VECTOR_GAP`, normalised so that the first
  entry of largest magnitude (to a relative 2^-(prec/2)) is positive.

mpmath's sources are not read (clean room, ADR-0004).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import mpmath
from mpmath import mp, mpf

from vectors_gen.lsq_model import eps_t, gamma
from vectors_gen.lsq_problems import LsqProblem, MatrixProblem, dd_value, exact_ldl, to_fraction

Num = Any
NORMAL_PREC = 768
VECTOR_GAP = Fraction(1, 10**20)


class ReferenceError(ArithmeticError):
    """The routes of a reference disagree, or a reference cannot be computed."""


def fmt(v: Num, digits: int) -> str:
    """Round to ``digits`` significant digits: ``-d.ddd...e+N``, or ``0`` (as the golden tables)."""
    if not isinstance(v, mpmath.mpf) or not mp.isfinite(v):
        msg = f"reference value {v!r} is not a finite real"
        raise ReferenceError(msg)
    if v == 0:
        return "0"
    return str(
        mp.nstr(v, digits, min_fixed=0, max_fixed=0, strip_zeros=False, show_zero_exponent=True)
    )


def _mp(q: Fraction) -> Num:
    return mpf(q.numerator) / q.denominator


def exponent_from_square(sq: Num) -> int:
    """Return e = floor(log2(norm) + 1/2) from norm^2 (exact Fraction or mpf); 0 for a zero norm."""
    if sq == 0:
        return 0
    q = to_fraction(sq)
    # norm >= 2^(e - 1/2)  <=>  norm^2 >= 2^(2e - 1); e is the largest such integer
    k = (q.numerator.bit_length() - q.denominator.bit_length()) // 2 + 1
    while Fraction(2) ** (2 * k - 1) > q:
        k -= 1
    while Fraction(2) ** (2 * k + 1) <= q:
        k += 1
    return k


@dataclass
class Scaled:
    """The exactly weighted or whitened, equilibrated problem at one precision."""

    cols: list[list[Num]]  # A_s, rows used, original row order
    b: list[Num]
    exps: list[int]
    rows: list[int]
    raw_cols: list[list[Num]]  # unequilibrated (weighted or whitened) design
    chol_v: Any = None  # lower Cholesky factor of V (GLS)
    ties: list[int] = field(default_factory=list)  # columns whose norm is at a tie 2^(e - 1/2)


def scaled_problem(p: LsqProblem, prec: int) -> Scaled:
    """A_s, b_s and the exponents e_j (column j of the weighted design times 2^-e_j)."""
    m, n = p.m, p.n
    with mp.workprec(prec):
        a = [[_mp(dd_value(p.a[j * m + i])) for i in range(m)] for j in range(n)]
        b = [_mp(dd_value(v)) for v in p.b]
        lv = None
        if p.cov is not None:
            vm = mp.matrix(m, m)
            for j in range(m):
                for i in range(m):
                    vm[i, j] = _mp(dd_value(p.cov[max(i, j) * m + min(i, j)]))
            lv = mp.cholesky(vm)
            raw = [_lower_solve(lv, c, m) for c in a]
            b = _lower_solve(lv, b, m)
            rows = list(range(m))
            sq: list[Num] = [mp.fsum(v * v for v in c) for c in raw]
        elif p.weights is not None:
            w = [dd_value(v) for v in p.weights]
            rows = [i for i in range(m) if w[i] > 0]
            sw = [mp.sqrt(_mp(w[i])) for i in rows]
            raw = [[s * c[i] for s, i in zip(sw, rows, strict=True)] for c in a]
            b = [s * b[i] for s, i in zip(sw, rows, strict=True)]
            sq = [sum((w[i] * dd_value(p.a[j * m + i]) ** 2 for i in rows), Fraction(0))
                  for j in range(n)]  # fmt: skip
        else:
            rows = list(range(m))
            raw = a
            sq = [sum((dd_value(p.a[j * m + i]) ** 2 for i in rows), Fraction(0))
                  for j in range(n)]  # fmt: skip
        exps = [exponent_from_square(s) for s in sq]
        cols = [[v * mpf(2) ** -e for v in c] for c, e in zip(raw, exps, strict=True)]
        ties = [j for j, (s, e) in enumerate(zip(sq, exps, strict=True)) if _at_tie(s, e)]
        return Scaled(cols, list(b), exps, rows, raw, lv, ties)


#: A column norm within a relative 2^-TIE_LOG2 of a tie 2^(e - 1/2) of the equilibration is "at a
#: tie": its exponent then depends on the rounding of the computed norm (for example the column of
#: ones with m = 2^(2k+1) rows, whose norm is exactly 2^(k + 1/2)).
TIE_LOG2 = 40


def _at_tie(sq: Num, e: int) -> bool:
    if sq == 0:
        return False
    q = to_fraction(sq) / Fraction(2) ** (2 * e - 1)
    return abs(q - 1) < Fraction(1, 2**TIE_LOG2)


def _lower_solve(low: Num, c: Sequence[Num], m: int) -> list[Num]:
    x: list[Num] = []
    for i in range(m):
        x.append((c[i] - mp.fsum(low[i, k] * x[k] for k in range(i))) / low[i, i])
    return x


def _matrix(cols: Sequence[Sequence[Num]]) -> Num:
    m, n = len(cols[0]), len(cols)
    out = mp.matrix(m, n)
    for j in range(n):
        for i in range(m):
            out[i, j] = cols[j][i]
    return out


@dataclass
class Route:
    """One route's solution of the scaled problem."""

    xs: list[Num]
    x: list[Num]
    r: list[Num]
    cov: list[list[Num]]  # C = D C_s D, original column order
    sigmas: list[Num] = field(default_factory=list)


def qr_route(p: LsqProblem, prec: int) -> tuple[Route, Scaled]:
    """Least squares by mpmath's QR at ``prec`` bits."""
    sp = scaled_problem(p, prec)
    n = p.n
    with mp.workprec(prec):
        q, r = mp.qr(_matrix(sp.cols), mode="skinny")
        qtb = q.T * mp.matrix(sp.b)
        xs = mp.lu_solve(r, qtb)
        rinv = mp.inverse(r)
        cs = rinv * rinv.T
        sig = sorted(mp.svd_r(r, compute_uv=False), reverse=True)
        return _finish(sp, [xs[i] for i in range(n)], cs, list(sig)), sp


def normal_route(p: LsqProblem, prec: int = NORMAL_PREC) -> Route:
    """Least squares by the normal equations, solved by mpmath's Cholesky at ``prec`` bits."""
    sp = scaled_problem(p, prec)
    n = p.n
    with mp.workprec(prec):
        a = _matrix(sp.cols)
        g = a.T * a
        xs = mp.cholesky_solve(g, a.T * mp.matrix(sp.b))
        cs = mp.inverse(g)
        return _finish(sp, [xs[i] for i in range(n)], cs, [])


def _finish(sp: Scaled, xs: list[Num], cs: Num, sig: list[Num]) -> Route:
    n = len(xs)
    m = len(sp.b)
    x = [v * mpf(2) ** -e for v, e in zip(xs, sp.exps, strict=True)]
    r = [sp.b[i] - mp.fsum(sp.cols[j][i] * xs[j] for j in range(n)) for i in range(m)]
    cov = [[cs[i, j] * mpf(2) ** -(sp.exps[i] + sp.exps[j]) for j in range(n)] for i in range(n)]
    return Route(xs, x, r, cov, sig)


def _agree(
    name: str,
    values: Sequence[Sequence[Num]],
    digits: int,
    *,
    floor: bool,
    scale: Num = None,
) -> list[str]:
    """Strings of ``values[0]``, which must equal those of every other route.

    With ``floor``, components at most 10^-digits ``scale`` (default: the largest component) in
    every route are written as 0.
    """
    out = []
    with mp.workprec(64):
        if scale is None:
            scale = max((abs(v) for v in values[0]), default=mpf(0))
        tiny = scale * mpf(10) ** -digits
    for i, v in enumerate(values[0]):
        others = [vals[i] for vals in values[1:]]
        if floor and all(abs(t) <= tiny for t in [v, *others]):
            out.append("0")
            continue
        s = fmt(v, digits)
        for t in others:
            if fmt(t, digits) != s:
                msg = f"{name}[{i}]: routes give {s} and {fmt(t, digits)}"
                raise ReferenceError(msg)
        out.append(s)
    return out


@dataclass
class LsqReference:
    """45-digit reference strings of one least-squares problem (rounded data)."""

    x: list[str]
    r: list[str]
    cov: list[str]  # row-major n x n
    scalars: dict[str, str]
    exps: list[int]
    rows: list[int]
    ties: list[int]
    kappa2: Num
    norm_as: Num
    norm_xs: Num
    norm_b: Num
    norm_r: Num
    gls: dict[str, Num] = field(default_factory=dict)


def lsq_reference(p: LsqProblem, prec: int, check_prec: int, digits: int) -> LsqReference:
    """Return the reference of a full-rank problem; every route must agree (module docstring)."""
    work, sp = qr_route(p, prec)
    check, sp2 = qr_route(p, check_prec)
    normal = normal_route(p, max(NORMAL_PREC, 2 * check_prec))
    if sp.exps != sp2.exps:
        msg = f"{p.name}: equilibration exponents differ between precisions"
        raise ReferenceError(msg)
    x = _agree(f"{p.name} x", [work.x, check.x, normal.x], digits, floor=False)
    with mp.workprec(check_prec):
        nb = mp.sqrt(mp.fsum(v * v for v in sp2.b))
    r = _agree(f"{p.name} r", [check.r, normal.r], digits, floor=True, scale=nb)
    flat_c = [v for row in check.cov for v in row]
    flat_n = [v for row in normal.cov for v in row]
    cov = _agree(f"{p.name} cov", [flat_c, flat_n], digits, floor=True)
    with mp.workprec(check_prec):
        k2 = check.sigmas[0] / check.sigmas[-1]
        k2w = work.sigmas[0] / work.sigmas[-1]
        nas = check.sigmas[0]
        nxs = mp.sqrt(mp.fsum(v * v for v in check.xs))
        nr = mp.sqrt(mp.fsum(v * v for v in check.r))
        nrn = mp.sqrt(mp.fsum(v * v for v in normal.r))
    scal = {
        "kappa2": _agree("kappa2", [[k2], [k2w]], digits, floor=False)[0],
        "norm_As": _agree("norm_As", [[nas], [work.sigmas[0]]], digits, floor=False)[0],
        "norm_xs": fmt(nxs, digits),
        "norm_b": fmt(nb, digits),
        "norm_r": _agree("norm_r", [[nr], [nrn]], digits, floor=True, scale=nb)[0],
    }
    ref = LsqReference(x, r, cov, scal, sp.exps, sp.rows, sp.ties, k2, nas, nxs, nb, nr)
    if p.cov is not None:
        ref.gls = gls_terms(p, check_prec)
        scal["kappa2_V"] = fmt(ref.gls["kappa2_V"], digits)
        scal["cond2_RVT"] = fmt(ref.gls["cond2_RVT"], digits)
    return ref


def sigma_ratio(a: Sequence[tuple[float, float]], m: int, n: int, prec: int = 256) -> Num:
    """sigma_min/sigma_max of the equilibrated (unweighted) design ``a`` (column-major)."""
    p = LsqProblem("ratio", "", "", m, n, tuple(a), tuple((1.0, 0.0) for _ in range(m)))
    sp = scaled_problem(p, prec)
    with mp.workprec(prec):
        sig = mp.svd_r(_matrix(sp.cols), compute_uv=False)
        return min(sig) / max(sig)


def gls_terms(p: LsqProblem, prec: int = 256) -> dict[str, Num]:
    """kappa_2(V), cond_2(R_V^T), eps_W and eps_G of ADR-0011 (f64 and double-double)."""
    m, n = p.m, p.n
    if p.cov is None:
        msg = "not a GLS problem"
        raise ReferenceError(msg)
    with mp.workprec(prec):
        vm = mp.matrix(m, m)
        for j in range(m):
            for i in range(m):
                vm[i, j] = _mp(dd_value(p.cov[max(i, j) * m + min(i, j)]))
        ev = mp.eigsy(vm, eigvals_only=True)
        kv = max(ev) / min(ev)
        low = mp.cholesky(vm)  # V = L L^T, R_V = L^T, R_V^-T = L^-1
        li = mp.inverse(low)
        prod = mp.matrix(m, m)
        for i in range(m):
            for j in range(m):
                prod[i, j] = mp.fsum(abs(li[i, k]) * abs(low[k, j]) for k in range(m))
        cond = max(mp.svd_r(prod, compute_uv=False))
        out: dict[str, Num] = {"kappa2_V": kv, "cond2_RVT": cond}
        for prec_name in ("F64", "DD"):
            g1, g0 = _mp(gamma(m + 1, prec_name)), _mp(gamma(m, prec_name))
            ew = mp.sqrt(mpf(m) / 2) * m * g1 * kv + g0 * cond
            out[f"eps_W_{prec_name}"] = ew
            out[f"eps_G_{prec_name}"] = eps_t(m, n, prec_name) + mp.sqrt(n) * ew
        return out


# ------------------------------------------------------------------- units and errors
def forward_unit(kappa2: Num, eps: Num, norm_r: Num, norm_as: Num, norm_xs: Num) -> Num:
    """Return W_x = k e/(1 - k e) (2 + (k + 1) ||r||/(||A_s|| ||x_s||)) (Wedin); inf if k e >= 1."""
    ke = kappa2 * eps
    if ke >= 1:
        return mp.inf
    return ke / (1 - ke) * (2 + (kappa2 + 1) * norm_r / (norm_as * norm_xs))


def residual_unit(  # noqa: PLR0913 - the quantities of the unit's formula
    kappa2: Num, eps: Num, *, n: int, gamma_n1: Num, norm_b: Num, norm_as: Num, norm_xs: Num
) -> Num:
    """Return U_r = (2 + 2k) e ||b|| + e ||A_s|| ||x_s|| + g (||b|| + sqrt(n) ||A_s|| ||x_s||).

    k = kappa_2(A_s), e = eps_T, g = gamma_(n+1), x_s the returned scaled solution (ADR-0011).
    """
    return (
        (2 + 2 * kappa2) * eps * norm_b
        + eps * norm_as * norm_xs
        + gamma_n1 * (norm_b + mp.sqrt(n) * norm_as * norm_xs)
    )


def backward_error(cols: Sequence[Sequence[Num]], b: Sequence[Num], y: Sequence[Num]) -> Num:
    """Walden-Karlson-Sun eta_F(y) for min ||(A + dA) y - (b + db)||, ||[dA, db]||_F, theta = 1.

    eta = min(phi, sigma_min([A, phi (I - r r^T/||r||^2)])) with r = b - A y,
    phi = sqrt(mu) ||r||/||y||, mu = ||y||^2/(1 + ||y||^2) (Higham 2002, Section 20.7, to be
    verified). The m x m Gram matrix A A^T + phi^2 (I - r r^T/||r||^2) leaves span(A, r)
    invariant and is phi^2 I on its complement, so sigma_min^2 is the least eigenvalue on the
    span (an orthonormal basis W by QR of [A, r]) or phi^2 when the complement is not empty.
    Computed at the caller's precision.
    """
    m, n = len(b), len(cols)
    r = [b[i] - mp.fsum(cols[j][i] * y[j] for j in range(n)) for i in range(m)]
    nr2 = mp.fsum(v * v for v in r)
    if nr2 == 0:
        return mpf(0)
    ny2 = mp.fsum(v * v for v in y)
    mu = ny2 / (1 + ny2)
    phi2 = mu * nr2 / ny2 if ny2 else mp.inf
    if phi2 == mp.inf:
        return mp.sqrt(nr2)
    if m <= n + 1:  # no complement: the m x m Gram matrix itself
        w = mp.eye(m)
    else:
        w, _ = mp.qr(_matrix([*cols, r]), mode="skinny")
    k = w.cols
    wa = w.T * _matrix(cols)
    wr = w.T * mp.matrix(r)
    gram = wa * wa.T
    for i in range(k):
        for j in range(k):
            gram[i, j] += phi2 * ((1 if i == j else 0) - wr[i] * wr[j] / nr2)
    lam = min(mp.eigsy(gram, eigvals_only=True))
    if m > k:
        lam = min(lam, phi2)
    return min(mp.sqrt(phi2), mp.sqrt(max(lam, mpf(0))))


# ------------------------------------------------------------------- Cholesky and eigen
@dataclass
class CholReference:
    """Reference data of a CHOL problem."""

    pivots: list[Fraction]
    breakdown: int
    r: list[str]  # column-major upper factor (rows 0..j of column j), when positive definite
    kappa2_h: Num
    lambda_min_h: Num
    kappa1: Fraction | None
    x: list[str] = field(default_factory=list)


def chol_reference(p: MatrixProblem, prec: int, check_prec: int, digits: int) -> CholReference:
    """Exact pivots and breakdown, the factor at two precisions, kappa_2(H), exact kappa_1(A)."""
    n = p.n
    ds, col = exact_ldl(p)
    rows = [[dd_value(p.a[j * n + i]) for j in range(n)] for i in range(n)]
    strings: list[str] = []
    xs: list[str] = []
    kappa1 = None
    with mp.workprec(prec):
        hm = mp.matrix(n, n)
        for i in range(n):
            for j in range(n):
                hm[i, j] = _mp(rows[i][j]) / mp.sqrt(_mp(rows[i][i]) * _mp(rows[j][j]))
        ev = mp.eigsy(hm, eigvals_only=True) if all(rows[i][i] > 0 for i in range(n)) else None
    lam_min = min(ev) if ev is not None else mp.nan
    k2 = max(ev) / min(ev) if ev is not None and min(ev) > 0 else mp.inf
    if col == 0:
        factors = [_chol_strings(rows, ds, pr, digits) for pr in (prec, check_prec)]
        if factors[0] != factors[1]:
            msg = f"{p.name}: the Cholesky factor differs between {prec} and {check_prec} bits"
            raise ReferenceError(msg)
        strings = factors[0]
        inv = _rational_inverse(rows)
        kappa1 = _norm1(rows) * _norm1(inv)
        bvec = [dd_value(v) for v in p.b]
        xq = [sum((inv[i][j] * bvec[j] for j in range(n)), Fraction(0)) for i in range(n)]
        with mp.workprec(prec):
            xs = [fmt(_mp(v), digits) for v in xq]
    return CholReference(ds, col, strings, k2, lam_min, kappa1, xs)


def _chol_strings(
    rows: list[list[Fraction]], ds: list[Fraction], prec: int, digits: int
) -> list[str]:
    """R = sqrt(D) L^T from the exact L D L^T, entries at ``prec`` bits."""
    n = len(rows)
    a = [list(r) for r in rows]
    low = [[Fraction(0)] * n for _ in range(n)]
    for j in range(n):
        low[j][j] = Fraction(1)
        for i in range(j + 1, n):
            low[i][j] = a[i][j] / ds[j]
            for k in range(j + 1, n):
                a[i][k] -= low[i][j] * a[j][k]
    out = []
    with mp.workprec(prec):
        for j in range(n):
            for i in range(j + 1):
                out.append(fmt(mp.sqrt(_mp(ds[i])) * _mp(low[j][i]), digits))
    return out


def _rational_inverse(rows: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(rows)
    aug = [[*r, *[Fraction(int(i == j)) for j in range(n)]] for i, r in enumerate(rows)]
    for c in range(n):
        piv = next(r for r in range(c, n) if aug[r][c] != 0)
        aug[c], aug[piv] = aug[piv], aug[c]
        pv = aug[c][c]
        aug[c] = [v / pv for v in aug[c]]
        for r in range(n):
            if r != c and aug[r][c] != 0:
                f = aug[r][c]
                aug[r] = [x - f * y for x, y in zip(aug[r], aug[c], strict=True)]
    return [row[n:] for row in aug]


def _norm1(rows: list[list[Fraction]]) -> Fraction:
    n = len(rows)
    return max(sum((abs(rows[i][j]) for i in range(n)), Fraction(0)) for j in range(n))


@dataclass
class EigReference:
    """Reference eigenvalues (ascending) and the vectors of well-separated eigenvalues."""

    values: list[str]
    vectors: dict[int, list[str]]
    exact_values: list[Num]
    kappa_a0: Num  # kappa_2 of D^-1 H D^-1, D = diag(H)^(1/2) (SPD only, else NaN)
    norm2: Num


def _eig_at(p: MatrixProblem, prec: int) -> tuple[list[Num], list[list[Num]]]:
    n = p.n
    with mp.workprec(prec):
        hm = mp.matrix(n, n)
        for i in range(n):
            for j in range(n):
                hm[i, j] = _mp(dd_value(p.a[max(i, j) * n + min(i, j)]))
        ev, q = mp.eigsy(hm)
        order = sorted(range(n), key=lambda i: ev[i])
        vals = [ev[i] for i in order]
        vecs = []
        for i in order:
            v = [q[k, i] for k in range(n)]
            # the first entry within a relative 2^-(prec/2) of the largest magnitude (entries of
            # equal magnitude, as in symmetric vectors, must not depend on the last bits)
            big = max(abs(t) for t in v) * (1 - mpf(2) ** -(prec // 2))
            first = next(t for t in v if abs(t) >= big)
            vecs.append([-t for t in v] if first < 0 else v)
        return vals, vecs


def eig_reference(p: MatrixProblem, prec: int, check_prec: int, digits: int) -> EigReference:
    """Eigenvalues at two precisions (equal to 45 digits) and the well-separated eigenvectors."""
    n = p.n
    v1, q1 = _eig_at(p, prec)
    v2, q2 = _eig_at(p, check_prec)
    vals = _agree(f"{p.name} eigenvalues", [v1, v2], digits, floor=True)
    vecs: dict[int, list[str]] = {}
    with mp.workprec(check_prec):
        scale = max(abs(v) for v in v2)
        for i in range(n):
            gaps = [abs(v2[i] - v2[k]) for k in (i - 1, i + 1) if 0 <= k < n]
            if all(g > scale * _mp(VECTOR_GAP) for g in gaps):
                vecs[i] = _agree(f"{p.name} vector {i}", [q1[i], q2[i]], digits, floor=True)
        kappa = mp.nan
        diag = [_mp(dd_value(p.a[i * n + i])) for i in range(n)]
        if min(v2) > 0:
            a0 = mp.matrix(n, n)
            for i in range(n):
                for j in range(n):
                    a0[i, j] = _mp(dd_value(p.a[max(i, j) * n + min(i, j)])) / mp.sqrt(
                        diag[i] * diag[j]
                    )
            e0 = mp.eigsy(a0, eigvals_only=True)
            kappa = max(e0) / min(e0)
        return EigReference(vals, vecs, v2, kappa, max(abs(v) for v in v2))

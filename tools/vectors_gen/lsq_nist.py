# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The NIST StRD linear regression data sets of ADR-0011 (ROADMAP 7.1; TST-006, NUM-021).

NIST Statistical Reference Datasets, linear least squares regression
(https://www.itl.nist.gov/div898/strd/lls/lls.shtml; public domain, works of the US Government):
Norris, Pontius, NoInt1, NoInt2, Filip, Longley and Wampler1 to Wampler5. The ``.dat`` files are
**not committed**: :func:`fetch` downloads each into a local cache directory (default
``tools/.cache/nist-strd``, or ``$FF_NIST_STRD_DIR``), and every file, cached or downloaded, must
match the SHA-256 pinned in :data:`DATASETS` before it is read.

Two kinds of reference, never mixed (ADR-0011):

* **Exact decimal data.** The certified values are checked against the exact least-squares
  solution of the decimal data: the normal equations solved in rational arithmetic
  (``fractions.Fraction``; exact), and again by mpmath's QR at 256 bits (equal to 45 digits). Each
  estimate, standard deviation, the residual standard deviation and R^2 must round to NIST's 15
  certified significant digits (a certified 0 must be exactly 0).
* **Rounded data.** The problems the solvers receive: binary64 (``F64``) or the nearest double
  word (``DD``) of every decimal datum, polynomial columns formed as each power of the rounded
  abscissa rounded once. Their references come from :mod:`vectors_gen.lsq_reference` like every
  other family; :func:`rounding_shift` records the difference between the two kinds.
"""

from __future__ import annotations

import hashlib
import os
import re
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from mpmath import mp, mpf

from vectors_gen.lsq_problems import LsqProblem, round_to
from vectors_gen.quadrature import solve_rational

Num = Any
BASE_URL = "https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/"
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / ".cache" / "nist-strd"
CACHE_ENV = "FF_NIST_STRD_DIR"
CERT_DIGITS = 15
CHECK_PREC = 256
DIGITS = 45


class NistError(RuntimeError):
    """A data set cannot be fetched, verified or parsed, or a certificate check fails."""


@dataclass(frozen=True)
class Dataset:
    """One StRD data set: its file's SHA-256 and its model."""

    name: str
    sha256: str
    degree: int  # polynomial degree in the single predictor; 0 for a linear model in all x
    intercept: bool
    difficulty: str


#: The 11 data sets with their pinned SHA-256 (retrieved 2026-12-07; Filip and Longley equal the
#: hashes recorded in ADR-0011).
DATASETS: tuple[Dataset, ...] = (
    Dataset("Norris", "5ab6906c68a9c4b2eb1661c0cd7d2a09f5a469a6d4e05b6b691f190f5f7b944f", 1,
            True, "lower"),
    Dataset("Pontius", "de60baa5dc66fd804f9316f895bc5aa2b8f791c09d1ecc1ec39f8b199b8c15c7", 2,
            True, "lower"),
    Dataset("NoInt1", "d8234c428dedaa9de23b67df7d04aeee83befae73ceb6b38321b224955a9b667", 1,
            False, "average"),
    Dataset("NoInt2", "a71c2810b1edcef8fec6b864c20c5f9d9908e530282a174772ce610999ca7c69", 1,
            False, "average"),
    Dataset("Filip", "403b34689e401d915cb28bd69311d3ca5c3007d88d3b670b00e3203042315072", 10,
            True, "higher"),
    Dataset("Longley", "fc4b0c824f8f0b834eb8e7d1c4c7e0b3cebdd7987bcb085e8f5e1007582480ea", 0,
            True, "higher"),
    Dataset("Wampler1", "8bcd6f00dbe8c307ebc5c971e12b950eb3cdb75afbc2b38573082b5fcb0d7fbc", 5,
            True, "higher"),
    Dataset("Wampler2", "01ba5f08b5b9f84431f3754216e006939a80264a1caa69fe08b3cbc543f9ee3e", 5,
            True, "higher"),
    Dataset("Wampler3", "c5b025f6ebf0365de92d80e478ad826b01a6dfdafb71964ea8bae7eec993ce53", 5,
            True, "higher"),
    Dataset("Wampler4", "dcff32075a52ecf31af70dad340776237544b1a29b5034a40f8b3e6b607cf9c1", 5,
            True, "higher"),
    Dataset("Wampler5", "c4e260a6638db61287bfea75a2dd3b324c86c5d40931ddc6d8fab0c0305ffa39", 5,
            True, "higher"),
)  # fmt: skip
BY_NAME = {d.name: d for d in DATASETS}


def cache_dir() -> Path:
    """Return the cache directory of the downloaded files."""
    env = os.environ.get(CACHE_ENV)
    return Path(env) if env else DEFAULT_CACHE


class NotCachedError(NistError):
    """A data set is not in the cache and downloading was not allowed (offline use)."""


def missing(directory: Path | None = None) -> list[str]:
    """Return the names of the data sets whose file is not in the cache."""
    where = cache_dir() if directory is None else directory
    return [ds.name for ds in DATASETS if not (where / f"{ds.name}.dat").is_file()]


def fetch(ds: Dataset, directory: Path | None = None, *, download: bool = True) -> bytes:
    """Return the verified bytes of ``ds``'s file, downloading it into the cache if needed.

    A cached or downloaded file whose SHA-256 differs from the pin raises :class:`NistError`;
    with ``download=False`` a file missing from the cache raises :class:`NotCachedError` (the
    pytest tests then skip; they never use the network).
    """
    where = cache_dir() if directory is None else directory
    path = where / f"{ds.name}.dat"
    if path.is_file():
        data = path.read_bytes()
    elif not download:
        msg = f"{ds.name}.dat is not in {where}; run `uv run python -m vectors_gen lsq-nist`"
        raise NotCachedError(msg)
    else:
        url = BASE_URL + f"{ds.name}.dat"
        req = urllib.request.Request(url, headers={"User-Agent": "vectors_gen"})  # noqa: S310
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https URL
            data = resp.read()
        if hashlib.sha256(data).hexdigest() == ds.sha256:
            where.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    got = hashlib.sha256(data).hexdigest()
    if got != ds.sha256:
        msg = f"{ds.name}.dat: sha256 {got}, pinned {ds.sha256}"
        raise NistError(msg)
    return data


@dataclass(frozen=True)
class Parsed:
    """The certified values and the exact decimal data of one file."""

    estimates: list[str]
    sds: list[str]
    residual_sd: str
    r_squared: str
    y: list[Fraction]
    xs: list[list[Fraction]]  # one list per predictor


_LINES_RE = re.compile(r"(Certified Values|Data)\s*\(lines\s+(\d+)\s+to\s+(\d+)\)")
_PARAM_RE = re.compile(r"^\s*B\d+\s+(\S+)\s+(\S+)\s*$")


def parse(text: str) -> Parsed:
    """Parse a StRD ``.dat`` file (the line ranges stated in its header)."""
    ranges = {m.group(1): (int(m.group(2)), int(m.group(3))) for m in _LINES_RE.finditer(text)}
    if set(ranges) != {"Certified Values", "Data"}:
        msg = "no line ranges in the header"
        raise NistError(msg)
    lines = text.splitlines()
    c0, c1 = ranges["Certified Values"]
    cert = lines[c0 - 1 : c1]
    est, sds = [], []
    resid = rsq = ""
    for i, ln in enumerate(cert):
        m = _PARAM_RE.match(ln)
        if m:
            est.append(m.group(1))
            sds.append(m.group(2))
        elif ln.strip().startswith("Standard Deviation") and i and "Residual" in cert[i - 1]:
            resid = ln.split()[-1]
        elif ln.strip().startswith("R-Squared"):
            rsq = ln.split()[-1]
    d0, d1 = ranges["Data"]
    rows = [ln.split() for ln in lines[d0 - 1 : d1] if ln.strip()]
    y = [Fraction(r[0]) for r in rows]
    xs = [[Fraction(r[k]) for r in rows] for k in range(1, len(rows[0]))]
    if not est or not resid or not rsq:
        msg = "certified values not found"
        raise NistError(msg)
    return Parsed(est, sds, resid, rsq, y, xs)


def design(ds: Dataset, xs: list[list[Num]], power: Callable[[Num, int], Num]) -> list[list[Num]]:
    """Columns of the model: 1 (if an intercept), then x^k (polynomial) or every predictor."""
    m = len(xs[0])
    cols: list[list[Num]] = [[1] * m] if ds.intercept else []
    if ds.degree:
        cols += [[power(x, k) for x in xs[0]] for k in range(1, ds.degree + 1)]
    else:
        cols += [list(c) for c in xs]
    return cols


@dataclass(frozen=True)
class ExactSolution:
    """The exact least-squares quantities of the decimal data."""

    x: list[Fraction]
    rss: Fraction
    dof: int
    cov: list[list[Fraction]]  # (A^T A)^-1
    r_squared: Fraction


def exact_solution(ds: Dataset, p: Parsed) -> ExactSolution:
    """Solve the normal equations of the exact decimal data in rational arithmetic."""
    cols = design(ds, p.xs, lambda x, k: x**k)
    cols = [[Fraction(v) for v in c] for c in cols]
    n, m = len(cols), len(p.y)
    g = [[sum((a * b for a, b in zip(ci, cj, strict=True)), Fraction(0)) for cj in cols]
         for ci in cols]  # fmt: skip
    rhs = [sum((a * b for a, b in zip(c, p.y, strict=True)), Fraction(0)) for c in cols]
    x = solve_rational(g, rhs)
    res = [p.y[i] - sum((cols[j][i] * x[j] for j in range(n)), Fraction(0)) for i in range(m)]
    rss = sum((r * r for r in res), Fraction(0))
    inv_cols = [solve_rational(g, [Fraction(int(i == j)) for i in range(n)]) for j in range(n)]
    cov = [[inv_cols[j][i] for j in range(n)] for i in range(n)]
    if ds.intercept:
        ybar = sum(p.y, Fraction(0)) / m
        tot = sum(((v - ybar) ** 2 for v in p.y), Fraction(0))
    else:
        tot = sum((v * v for v in p.y), Fraction(0))
    return ExactSolution(x, rss, m - n, cov, 1 - rss / tot)


def _q(v: Fraction) -> Num:
    return mpf(v.numerator) / v.denominator


def _digits(v: Num, digits: int) -> str:
    if v == 0:
        return "0"
    return str(mp.nstr(v, digits, min_fixed=0, max_fixed=0, strip_zeros=False,
                       show_zero_exponent=True))  # fmt: skip


def _same_value(ours: Num, cert: str) -> bool:
    """``ours`` rounded to 15 significant digits equals the certified decimal (0 exactly 0)."""
    c = Fraction(cert)
    if c == 0:
        return bool(ours == 0)
    return Fraction(_digits(ours, CERT_DIGITS)) == c


@dataclass(frozen=True)
class CertificateCheck:
    """The outcome of one data set's certificate check."""

    name: str
    sha256: str
    failures: list[str]
    checked: int
    qr_digits_agree: bool
    exact: ExactSolution
    sd: list[Num]
    residual_sd: Num


def certificate_check(ds: Dataset, text: str) -> CertificateCheck:
    """Check every certified value against the exact (45-digit) solution of the decimal data."""
    p = parse(text)
    ex = exact_solution(ds, p)
    failures: list[str] = []
    with mp.workprec(CHECK_PREC):
        s2 = _q(ex.rss) / ex.dof if ex.dof else mpf(0)
        sd = [mp.sqrt(s2 * _q(ex.cov[j][j])) for j in range(len(ex.x))]
        rsd = mp.sqrt(s2)
        checks = [
            *((f"B{j} estimate", _q(v), c) for j, (v, c) in enumerate(zip(ex.x, p.estimates,
                                                                            strict=True))),
            *((f"B{j} standard deviation", v, c) for j, (v, c) in enumerate(zip(sd, p.sds,
                                                                                  strict=True))),
            ("residual standard deviation", rsd, p.residual_sd),
            ("R-squared", _q(ex.r_squared), p.r_squared),
        ]  # fmt: skip
        for what, ours, cert in checks:
            if not _same_value(ours, cert):
                failures.append(f"{ds.name} {what}: ours {_digits(ours, 20)}, certified {cert}")
        # second route: mpmath's QR of the decimal data at 256 bits, equal to 45 digits
        cols = design(ds, [[_q(v) for v in c] for c in p.xs], lambda x, k: x**k)
        a = mp.matrix(len(p.y), len(cols))
        for j, c in enumerate(cols):
            for i, v in enumerate(c):
                a[i, j] = v
        q, r = mp.qr(a, mode="skinny")
        xq = mp.lu_solve(r, q.T * mp.matrix([_q(v) for v in p.y]))
        agree = all(_digits(xq[j], DIGITS) == _digits(_q(v), DIGITS) for j, v in enumerate(ex.x))
    if not agree:
        failures.append(f"{ds.name}: QR at {CHECK_PREC} bits and the exact solution differ")
    return CertificateCheck(ds.name, ds.sha256, failures, len(checks), agree, ex, sd, rsd)


def rounded_problem(ds: Dataset, text: str, precision: str) -> LsqProblem:
    """Return the rounded problem: data rounded once, powers of the rounded abscissa once."""
    p = parse(text)
    xr = [[Fraction(*_pair_sum(round_to(v, precision))) for v in c] for c in p.xs]
    cols = design(ds, xr, lambda x, k: x**k)
    m, n = len(p.y), len(cols)
    a = tuple(round_to(Fraction(v), precision) for c in cols for v in c)
    b = tuple(round_to(v, precision) for v in p.y)
    return LsqProblem(
        f"NIST-{ds.name.upper()}-{precision}", "NIST", precision, m, n, a, b,
        note=f"{ds.name}.dat (sha256 {ds.sha256[:12]}...), {ds.difficulty} difficulty",
    )  # fmt: skip


def _pair_sum(x: tuple[float, float]) -> tuple[int, int]:
    q = Fraction(x[0]) + Fraction(x[1])
    return q.numerator, q.denominator


def rounding_shift(exact_x: list[Fraction], rounded_x: list[Num]) -> Num:
    """max_j |x_rounded,j - x_exact,j| / |x_exact,j| (the data's own rounding, ADR-0011)."""
    with mp.workprec(CHECK_PREC):
        return max(abs(r - _q(e)) / abs(_q(e)) for e, r in zip(exact_x, rounded_x, strict=True))

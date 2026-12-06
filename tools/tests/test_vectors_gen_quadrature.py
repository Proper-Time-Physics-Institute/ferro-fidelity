# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the quadrature part of ``vectors_gen`` (ROADMAP 6.1; TST-006, NUM-016, ADR-0010).

The Gauss-Kronrod and Gauss-Legendre references are checked against independent derivations:
the exact triple-product integrals against exact polynomial integration, the Stieltjes polynomial
against the calibration model's monomial-basis solve (exact equality), the Gauss nodes against
the eigenvalues of the Jacobi matrix (Golub & Welsch's characterisation, with mpmath's ``eigsy``)
and against mpmath's own Gauss-Legendre nodes, the rules against exactness with exact rational
moments, and the G7K15 and G10K21 pairs against the constants published in QUADPACK (``qk15.f``
and ``qk21.f``, public domain, https://netlib.org/quadpack/, retrieved 2026-12-06; only the data
statements were read). Every closed form of ``tests/vectors/quadrature.toml`` is recomputed by
mpmath quadrature. No numeric literal is an expected value (TST-001).
"""

from __future__ import annotations

import dataclasses
import itertools
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from mpmath import mp

import quad_calibration as qc
from vectors_gen import golden, kronrod_rust
from vectors_gen import quadrature as q

TOOLS = Path(__file__).resolve().parent.parent
VECTORS = TOOLS.parent / "tests" / "vectors" / "quadrature.toml"
PREC = golden.DEFAULT_PREC
GK = golden.GK_TABLE
GL = golden.GL_TABLE
SMALL_GL = (5, 6, 7, 8)  # Gauss-Legendre orders of the fast table tests

# QUADPACK qk15.f and qk21.f data statements (xgk, wgk, wg: nodes x >= 0 descending and their
# weights), 16 significant digits as published; strings, so they are not code literals.
QUADPACK = {
    7: (
        ["0.9914553711208126e+00", "0.9491079123427585e+00", "0.8648644233597691e+00",
         "0.7415311855993944e+00", "0.5860872354676911e+00", "0.4058451513773972e+00",
         "0.2077849550078985e+00", "0.0e+00"],
        ["0.2293532201052922e-01", "0.6309209262997855e-01", "0.1047900103222502e+00",
         "0.1406532597155259e+00", "0.1690047266392679e+00", "0.1903505780647854e+00",
         "0.2044329400752989e+00", "0.2094821410847278e+00"],
        ["0.1294849661688697e+00", "0.2797053914892767e+00", "0.3818300505051189e+00",
         "0.4179591836734694e+00"],
    ),
    10: (
        ["0.9956571630258081e+00", "0.9739065285171717e+00", "0.9301574913557082e+00",
         "0.8650633666889845e+00", "0.7808177265864169e+00", "0.6794095682990244e+00",
         "0.5627571346686047e+00", "0.4333953941292472e+00", "0.2943928627014602e+00",
         "0.1488743389816312e+00", "0.0000000000000000e+00"],
        ["0.1169463886737187e-01", "0.3255816230796473e-01", "0.5475589657435200e-01",
         "0.7503967481091995e-01", "0.9312545458369761e-01", "0.1093871588022976e+00",
         "0.1234919762620659e+00", "0.1347092173114733e+00", "0.1427759385770601e+00",
         "0.1477391049013385e+00", "0.1494455540029169e+00"],
        ["0.6667134430868814e-01", "0.1494513491505806e+00", "0.2190863625159820e+00",
         "0.2692667193099964e+00", "0.2955242247147529e+00"],
    ),
}  # fmt: skip


@pytest.fixture(autouse=True)
def working_precision() -> Iterator[None]:
    with mp.workprec(PREC):
        yield


@pytest.fixture(scope="module")
def gk_text() -> str:
    return golden.generate(golden.Params(GK))


@pytest.fixture(scope="module")
def pairs() -> dict[int, q.KronrodPair]:
    return {n: q.kronrod_pair(n, PREC) for n in q.KRONROD_N}


def tiny(log2: int) -> Any:
    return mp.ldexp(1, log2)


def body(text: str) -> list[list[str]]:
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    return [ln.split(",") for ln in lines]


def fields(text: str) -> dict[str, str]:
    header = [ln for ln in text.splitlines() if ln.startswith("#")]
    return dict(ln[2:].split(": ", 1) for ln in header if ": " in ln)


def significant(s: str) -> int:
    return len(s.split("e", maxsplit=1)[0].lstrip("-").replace(".", ""))


def poly_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def integral(p: list[Fraction]) -> Fraction:
    return sum((c * q.moment(i) for i, c in enumerate(p)), Fraction(0))


def jacobi_eigenvalues(n: int) -> list[Any]:
    """Gauss nodes as eigenvalues of the symmetric Jacobi matrix of the Legendre recurrence."""
    beta = [mp.mpf(k) / mp.sqrt(4 * k * k - 1) for k in range(1, n)]
    a = mp.zeros(n, n)
    for i, b in enumerate(beta):
        a[i, i + 1] = a[i + 1, i] = b
    return sorted(mp.eigsy(a, eigvals_only=True))


# --- exact rational part ----------------------------------------------------------------------


# Verifies: NUM-016
def test_legendre_triple_products_match_exact_integration() -> None:
    polys = [q.legendre_monomial(k) for k in range(10)]
    for j in range(10):
        for k in range(10):
            for n in range(10):
                expected = integral(poly_mul(poly_mul(polys[j], polys[k]), polys[n]))
                assert q.legendre_triple(j, k, n) == expected, (j, k, n)


# Verifies: NUM-016
@pytest.mark.parametrize("n", q.KRONROD_N)
def test_stieltjes_polynomial_meets_its_conditions_exactly(n: int) -> None:
    e = q.to_monomial(q.stieltjes_legendre(n))
    pn = q.legendre_monomial(n)
    assert len(e) == n + 2
    assert e[-1] != 0
    for k in range(n + 1):
        xk = [Fraction(0)] * k + [Fraction(1)]
        assert integral(poly_mul(poly_mul(e, xk), pn)) == 0, k
    # Control: not orthogonal to the next power of the non-trivial parity (n + 1 or n + 2).
    m = n + 1 if n % 2 == 0 else n + 2
    xm = [Fraction(0)] * m + [Fraction(1)]
    assert integral(poly_mul(poly_mul(e, xm), pn)) != 0


# Verifies: NUM-016
@pytest.mark.parametrize("n", q.KRONROD_N)
def test_stieltjes_polynomial_equals_the_calibration_models_exactly(n: int) -> None:
    """Two derivations (Legendre basis here, monomial basis in quad_calibration.py) agree."""
    e = q.to_monomial(q.stieltjes_legendre(n))
    assert [c / e[-1] for c in e] == qc.stieltjes(n)


def test_rational_solver_rejects_a_singular_system() -> None:
    one = Fraction(1)
    with pytest.raises(q.QuadratureError):
        q.solve_rational([[one, one], [one, one]], [one, one])
    with pytest.raises(q.QuadratureError):
        q.stieltjes_legendre(0)


# --- the rules --------------------------------------------------------------------------------


# Verifies: NUM-016
@pytest.mark.parametrize("n", q.KRONROD_N)
def test_kronrod_pair_structure_and_exactness(n: int, pairs: dict[int, q.KronrodPair]) -> None:
    pair = pairs[n]
    x = pair.nodes
    assert len(x) == 2 * n + 1
    assert all(-1 < a < b < 1 for a, b in itertools.pairwise(x))
    assert all(x[i] == -x[2 * n - i] for i in range(2 * n + 1))  # exactly symmetric
    assert all(w > 0 for w in (*pair.kronrod, *pair.gauss))
    assert list(x[1::2]) == q.gauss_nodes(n, PREC)
    assert all(c == 1 - abs(v) for c, v in zip(pair.complements, x, strict=True))
    bound = tiny(q.CHECK_LOG2 - PREC)
    for k in range(3 * n + 2):
        assert q.exactness_residual(x, pair.kronrod, k, PREC) <= bound
    # The degree is exactly 3n + 1 (3n + 2 for odd n by symmetry): the next even power fails.
    first_even = 3 * n + 2 if n % 2 == 0 else 3 * n + 3
    assert q.exactness_residual(x, pair.kronrod, first_even, PREC) > tiny(-100)
    assert q.exactness_residual(x[1::2], pair.gauss, 2 * n, PREC) > tiny(-100)


# Verifies: NUM-016
@pytest.mark.parametrize("n", q.KRONROD_N)
def test_gauss_nodes_equal_the_jacobi_matrix_eigenvalues(n: int) -> None:
    for got, ref in zip(q.gauss_nodes(n, PREC), jacobi_eigenvalues(n), strict=True):
        assert abs(got - ref) <= tiny(-240)


# Verifies: NUM-016
@pytest.mark.parametrize("degree", [2, 3, 4, 5, 6])
def test_gauss_legendre_matches_mpmaths_gauss_legendre_nodes(degree: int) -> None:
    """mpmath's GaussLegendre rule of degree m has 3 * 2^(m - 1) nodes (n = 6, 12, ..., 96)."""
    from mpmath.calculus.quadrature import GaussLegendre  # noqa: PLC0415

    theirs = sorted((x, w) for x, w in GaussLegendre(mp).calc_nodes(degree, PREC) if x >= 0)
    ours = q.gauss_legendre(3 * 2 ** (degree - 1), PREC)
    assert len(ours) == len(theirs)
    for (x, w), (tx, tw) in zip(ours, theirs, strict=True):
        assert abs(x - tx) <= tiny(-240)
        assert abs(w / tw - 1) <= tiny(-230)


# Verifies: NUM-016
def test_verification_rejects_broken_pairs(pairs: dict[int, q.KronrodPair]) -> None:
    good = pairs[7]
    bumped = list(good.kronrod)
    bumped[3] *= 1 + tiny(-200)
    swapped = list(good.nodes)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    negative = list(good.gauss)
    negative[0] = -negative[0]
    wrong_g = list(good.gauss)
    wrong_g[1] *= 1 + tiny(-200)
    for bad in (
        dataclasses.replace(good, kronrod=tuple(bumped)),
        dataclasses.replace(good, nodes=tuple(swapped)),
        dataclasses.replace(good, gauss=tuple(negative)),
        dataclasses.replace(good, gauss=tuple(wrong_g)),
        dataclasses.replace(good, gauss=good.gauss[:-1]),
    ):
        with pytest.raises(q.QuadratureError):
            q.verify_pair(bad)


# Verifies: NUM-016
@pytest.mark.parametrize("n", sorted(QUADPACK))
def test_kronrod_pairs_match_the_published_quadpack_constants(
    n: int, pairs: dict[int, q.KronrodPair]
) -> None:
    """QUADPACK lists x >= 0 descending, 16 significant digits: ours rounded to 16 digits match."""
    xgk, wgk, wg = QUADPACK[n]
    pair = pairs[n]

    def same(ours: Any, published: str) -> bool:
        return Fraction(mp.nstr(ours, 16, min_fixed=0, max_fixed=0)) == Fraction(published)

    for i, (xs, ws) in enumerate(zip(xgk, wgk, strict=True)):
        k = 2 * n - i
        assert pair.nodes[k] == 0 if Fraction(xs) == 0 else same(pair.nodes[k], xs), xs
        assert same(pair.kronrod[k], ws), ws
    for i, ws in enumerate(wg):
        assert same(pair.gauss[n - 1 - i], ws), ws


# Verifies: NUM-016
@pytest.mark.parametrize("n", q.KRONROD_N)
def test_kronrod_pairs_agree_with_the_calibration_model(
    n: int, pairs: dict[int, q.KronrodPair]
) -> None:
    """The model's 80-digit tables (polyroots, Vandermonde weights) agree to 1e-60."""
    model = qc.kronrod_table(n)
    pair = pairs[n]
    tol = mp.mpf(10) ** -60
    for ours, theirs in (
        (pair.nodes, model.nodes),
        (pair.kronrod, model.kronrod),
        (pair.gauss, model.gauss),
    ):
        for a, b in zip(ours, theirs, strict=True):
            assert abs(a - mp.mpf(b)) <= tol


# --- the tables -------------------------------------------------------------------------------


# Verifies: TST-006, NUM-016
def test_kronrod_table_is_deterministic_and_round_trips(gk_text: str, tmp_path: Path) -> None:
    params = golden.Params(GK)
    out = tmp_path / "gauss_kronrod.csv"
    cmd = [sys.executable, "-m", "vectors_gen", "generate", GK, "--out", str(out)]
    subprocess.run(cmd, cwd=TOOLS, check=True)  # noqa: S603
    assert out.read_bytes() == gk_text.encode("utf-8")
    f = fields(gk_text)
    assert f["format"] == golden.FORMAT
    assert f["table"] == GK
    assert f["tool"].startswith(f"mpmath {golden.PINNED_MPMATH} (BSD-3-Clause)")
    assert f["working_precision_bits"] == str(golden.DEFAULT_PREC)
    assert f["check_precision_bits"].startswith(str(golden.DEFAULT_CHECK_PREC))
    assert f["digits"].startswith(str(golden.DEFAULT_DIGITS))
    assert f["seed"].startswith("none")
    assert f["generator_source_sha256"] == golden.source_sha256()
    assert f["command"] == params.command()
    assert golden.params_from_table(gk_text) == params
    assert golden.data_rows(gk_text) == sum(2 * n + 1 for n in q.KRONROD_N)
    assert golden.check_table(out) == []
    out.write_bytes(gk_text.replace("G7K15,7,3,", "G7K15,7,4,", 1).encode("utf-8"))
    assert golden.check_table(out) != []


# Verifies: TST-006, NUM-016
def test_kronrod_table_digits_symmetry_and_exactness_of_the_printed_values(gk_text: str) -> None:
    rows = body(gk_text)
    assert rows[0] == kronrod_rust.COLUMNS
    by_pair: dict[int, list[list[str]]] = {}
    for row in rows[1:]:
        by_pair.setdefault(int(row[1]), []).append(row)
    assert sorted(by_pair) == sorted(q.KRONROD_N)
    for n, rs in by_pair.items():
        assert [int(r[2]) for r in rs] == list(range(2 * n + 1))
        for r in rs:
            for s in r[3:7]:
                assert s in {"", "0"} or significant(s) == golden.DEFAULT_DIGITS
        nodes = [mp.mpf(r[3]) for r in rs]
        comp = [mp.mpf(r[4]) for r in rs]
        wk = [mp.mpf(r[5]) for r in rs]
        wg = [mp.mpf(r[6]) for r in rs[1::2]]
        assert all(r[6] == "" for r in rs[0::2])
        for i in range(2 * n + 1):
            assert rs[i][3].lstrip("-") == rs[2 * n - i][3].lstrip("-")
            assert rs[i][5] == rs[2 * n - i][5]
            assert abs(comp[i] - (1 - abs(nodes[i]))) <= mp.mpf(10) ** -45
        # The printed digits are exact to their rounding: residual within (k + 2) 1e-44 sum|w x^k|.
        for k in range(3 * n + 2):
            assert q.exactness_residual(nodes, wk, k, PREC) <= (k + 2) * mp.mpf(10) ** -44
        for k in range(2 * n):
            assert q.exactness_residual(nodes[1::2], wg, k, PREC) <= (k + 2) * mp.mpf(10) ** -44


# Verifies: TST-006, NUM-016
def test_legendre_table_rows_digits_and_determinism(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(q, "LEGENDRE_N", SMALL_GL)
    params = golden.Params(GL)
    text = golden.generate(params)
    assert golden.generate(params) == text
    f = fields(text)
    assert f["table"] == GL
    assert f["command"] == params.command()
    rows = body(text)
    assert rows[0] == ["n", "index", "node", "weight"]
    assert golden.data_rows(text) == sum((n + 1) // 2 for n in SMALL_GL)
    for n in SMALL_GL:
        rs = [r for r in rows[1:] if r[0] == str(n)]
        assert [int(r[1]) for r in rs] == list(range(n // 2, n))
        ref = q.gauss_nodes(n, PREC)
        for r in rs:
            x, w = mp.mpf(r[2]), mp.mpf(r[3])
            assert abs(x - ref[int(r[1])]) <= mp.mpf(10) ** -45
            assert (
                abs(w / q.gauss_weight_closed_form(n, ref[int(r[1])], PREC) - 1)
                <= mp.mpf(10) ** -44
            )
            assert r[2] == "0" or significant(r[2]) == golden.DEFAULT_DIGITS
            assert significant(r[3]) == golden.DEFAULT_DIGITS
        assert (rs[0][2] == "0") == (n % 2 == 1)


# Verifies: NUM-016
def test_legendre_rules_cover_the_roadmap_orders() -> None:
    assert q.LEGENDRE_N[0] == 5
    assert q.LEGENDRE_N[-1] == 128
    assert list(q.LEGENDRE_N) == list(range(q.LEGENDRE_N[0], q.LEGENDRE_N[-1] + 1))
    rows = q.gauss_legendre(q.LEGENDRE_N[-1], PREC)
    assert len(rows) == q.LEGENDRE_N[-1] // 2
    assert all(w > 0 for _, w in rows)


# Verifies: TST-006
@pytest.mark.parametrize("table", [GK, GL])
def test_unsampled_tables_reject_sampling_options_and_low_precision(table: str) -> None:
    for params in (
        golden.Params(table, rows=golden.DEFAULT_ROWS + 1),
        golden.Params(table, seed=golden.DEFAULT_SEED + 1),
        golden.Params(table, prec=golden.MIN_PREC - 1),
        golden.Params(table, digits=golden.MIN_DIGITS - 1),
    ):
        with pytest.raises(golden.GoldenError):
            golden.generate(params)
    assert golden.main(["generate", table, "--seed", "7"]) == 2


# Verifies: TST-006
def test_precision_disagreement_fails_generation() -> None:
    params = golden.Params(GK)
    with mp.workprec(PREC):
        a = [mp.mpf(1) / 3]
        b = [mp.mpf(1) / 3 + tiny(-140)]
    assert golden._same_digits("x", a, a, params) == golden._same_digits("x", a, a, params)
    with pytest.raises(golden.GoldenError):
        golden._same_digits("x", a, b, params)


# --- the Rust tables --------------------------------------------------------------------------


# Verifies: NUM-016, TST-006
def test_rust_tables_are_the_nearest_double_words(gk_text: str, tmp_path: Path) -> None:
    ref = tmp_path / "gauss_kronrod.csv"
    ref.write_bytes(gk_text.encode("utf-8"))
    rs = tmp_path / "kronrod_tables.rs"
    assert golden.main(["rust-kronrod", str(ref), "--out", str(rs)]) == 0
    text = rs.read_text(encoding="utf-8")
    assert golden.main(["rust-kronrod", str(ref), "--check", str(rs)]) == 0
    assert f"sha256:{golden.file_sha256(ref)}" in text
    assert f"generator_source_sha256: {golden.source_sha256()}" in text
    for n in q.KRONROD_N:
        name = f"G{n}K{2 * n + 1}"
        for suffix, count in (
            ("NODES", 2 * n + 1),
            ("COMPLEMENTS", 2 * n + 1),
            ("KRONROD_WEIGHTS", 2 * n + 1),
            ("GAUSS_WEIGHTS", n),
        ):
            assert f"pub(crate) const {name}_{suffix}: [(f64, f64); {count}] = [" in text
    for row in body(gk_text)[1:]:
        for s in row[3:7]:
            if not s:
                continue
            hi, lo = kronrod_rust.double_word(s)
            exact = Fraction(s)
            assert hi == float(exact)
            assert (
                Fraction(hi) + Fraction(lo) == exact
                or abs(Fraction(hi) + Fraction(lo) - exact) <= abs(exact) / 2**106
            )
            assert abs(Fraction(lo)) <= Fraction(abs(hi)) / 2**53  # |lo| <= ulp(hi)/2
            assert f"({kronrod_rust.rust_float(hi)}, {kronrod_rust.rust_float(lo)})" in text
    rs.write_text(text.replace("pub(crate) const G7K15_NODES", "pub const G7K15_NODES"), "utf-8")
    assert golden.main(["rust-kronrod", str(ref), "--check", str(rs)]) == 1


# Verifies: NUM-016, TST-006
def test_committed_rust_tables_are_regenerated_from_the_committed_reference() -> None:
    """The crate's ``kronrod_tables.rs`` is ``rust-kronrod`` of the committed reference table
    (``--check``: byte for byte except the generator hash line)."""
    root = TOOLS.parent
    ref = root / kronrod_rust.REFERENCE_REL
    rs = root / kronrod_rust.RUST_OUT_REL
    assert kronrod_rust.check(ref, rs, golden.source_sha256()) == []
    assert f"sha256:{golden.file_sha256(ref)}" in rs.read_text(encoding="utf-8")


# Verifies: TST-006
def test_legendre_subset_check_compares_the_header_and_the_chosen_orders(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Negative controls of the fast pin check of ``gauss_legendre``
    (``golden.check_legendre_subset``), on a small table."""
    monkeypatch.setattr(q, "LEGENDRE_N", SMALL_GL)
    path = tmp_path / f"{GL}.csv"
    text = golden.generate(golden.Params(GL))
    path.write_bytes(text.encode("utf-8"))
    assert golden.check_legendre_subset(path, (5, 7)) == []
    assert golden.check_legendre_subset(path, SMALL_GL) == []
    # An edited row of a checked order, or of the header, is found.
    path.write_bytes(text.replace("\n7,4,", "\n7,5,", 1).encode("utf-8"))
    assert golden.check_legendre_subset(path, (5, 7)) != []
    path.write_bytes(text.replace("# seed: none", "# seed: 1", 1).encode("utf-8"))
    assert golden.check_legendre_subset(path, (5,)) != []
    # A dropped row of a checked order is found; an order outside the subset is not checked
    # (the SHA-256 pin and the full `vectors_gen check` cover it).
    lines = text.splitlines(keepends=True)
    path.write_bytes("".join(ln for ln in lines if not ln.startswith("7,4,")).encode("utf-8"))
    assert golden.check_legendre_subset(path, (7,)) != []
    assert golden.check_legendre_subset(path, (5, 6, 8)) == []
    assert golden.check_table(path) != []
    with pytest.raises(golden.GoldenError, match="not in the table"):
        golden.check_legendre_subset(path, (4,))
    (tmp_path / "other").mkdir()
    other = tmp_path / "other" / f"{GK}.csv"
    other.write_bytes(golden.generate(golden.Params(golden.ROOTS_TABLE)).encode("utf-8"))
    with pytest.raises(golden.GoldenError, match="subset check"):
        golden.check_legendre_subset(other, (5,))
    # The pin check uses the subset for the named file only.
    path.write_bytes(text.encode("utf-8"))
    pin = {
        "id": "X-PIN",
        "source": f"tests/vectors/golden/{path.name} sha256:{golden.file_sha256(path)}",
        "value": golden.data_rows(text),
    }
    subsets = {path.name: (5,)}
    assert golden.pin_findings(tmp_path, [[pin]], subsets=subsets) == []
    path.write_bytes(text.replace("\n5,3,", "\n5,9,", 1).encode("utf-8"))
    pin["source"] = f"tests/vectors/golden/{path.name} sha256:{golden.file_sha256(path)}"
    assert golden.pin_findings(tmp_path, [[pin]], subsets=subsets) != []


# Verifies: TST-006
def test_legendre_check_orders_cover_small_and_the_largest_orders() -> None:
    orders = golden.LEGENDRE_CHECK_ORDERS
    assert set(orders) <= set(q.LEGENDRE_N)
    assert q.LEGENDRE_N[0] in orders
    assert q.LEGENDRE_N[-1] in orders
    assert len(orders) < len(q.LEGENDRE_N) // 2


def test_rust_reference_parser_rejects_malformed_tables(gk_text: str) -> None:
    with pytest.raises(kronrod_rust.RustTableError):
        kronrod_rust.parse_reference("a,b\n1,2\n")
    with pytest.raises(kronrod_rust.RustTableError):
        kronrod_rust.parse_reference(gk_text.replace("G7K15,7,1,", "G7K15,7,2,", 1))
    lines = gk_text.splitlines()
    dropped = "\n".join(ln for ln in lines if not ln.startswith("G30K61,30,60,")) + "\n"
    with pytest.raises(kronrod_rust.RustTableError):
        kronrod_rust.parse_reference(dropped)


def test_rust_float_literals_round_trip() -> None:
    for x in (1 / 3, -2 / 7, 2.0**-60, -(2.0**70), 0.0, -0.0, 1.0):
        lit = kronrod_rust.rust_float(x)
        assert float(lit.replace("_", "")) == x
        assert str(float(lit.replace("_", ""))) == str(x)


# --- closed forms of the vector file ----------------------------------------------------------


def value_rows() -> dict[str, dict[str, Any]]:
    with VECTORS.open("rb") as fh:
        rows = tomllib.load(fh)["vector"]
    return {v["id"]: v for v in rows if str(v["id"]).endswith("-VALUE")}


# Verifies: NUM-017, NUM-018
def test_every_value_row_has_a_closed_form_with_its_exact_text() -> None:
    rows = value_rows()
    cases = {c.vector_id: c for c in q.closed_forms()}
    assert sorted(cases) == sorted(rows)
    for vid, case in cases.items():
        assert case.quantity == rows[vid]["quantity"], vid


# Verifies: NUM-017, NUM-018
@pytest.mark.parametrize("case", q.closed_forms(), ids=lambda c: c.vector_id)
def test_closed_form_matches_the_registered_value(case: q.ClosedForm) -> None:
    row = value_rows()[case.vector_id]
    with mp.workdps(60):
        closed = +case.closed()
        value = mp.mpf(str(row["value"]))
        tol = row["tolerance"]
        if "rel" in tol:
            assert abs(value - closed) <= mp.mpf(tol["rel"]) * abs(closed)
        elif tol.get("abs") == 0:
            if case.vector_id == "QUAD-DISC-VALUE":
                # Exact: I = 1 - c, with c = <m>/2^<e> as the row's quantity states it.
                m = re.search(r"c = (\d+)/2\^(\d+)", row["quantity"])
                assert m is not None
                c = Fraction(int(m[1]), 2 ** int(m[2]))
                assert Fraction(str(row["value"])) == 1 - c
                assert closed == mp.mpf((1 - c).numerator) / (1 - c).denominator
            else:
                assert value == closed
        else:
            # The blind bump: a printed decimal, its own rounding in the last of its digits.
            assert abs(value - closed) <= mp.mpf(10) ** -45


# Verifies: NUM-017, NUM-018
@pytest.mark.parametrize("case", q.closed_forms(), ids=lambda c: c.vector_id)
def test_closed_form_agrees_with_mpmath_quadrature(case: q.ClosedForm) -> None:
    closed, numeric = q.check_closed_form(case)
    with mp.workdps(q.CLOSED_FORM_DPS):
        assert abs(numeric - closed) <= mp.mpf(10) ** -q.CLOSED_FORM_DIGITS * abs(closed)


# Verifies: NUM-017
def test_point_forms_equal_the_plain_integrands() -> None:
    for case in q.closed_forms():
        if case.point is None:
            continue
        with mp.workdps(60):
            a, b = case.breaks()[0], case.breaks()[-1]
            for t in (mp.mpf(1) / 7, mp.mpf(1) / 2, mp.mpf(5) / 6):
                x = a + t * (b - a)
                assert abs(case.point(x, x - a, b - x) / case.f(x) - 1) <= mp.mpf(10) ** -50


# Verifies: NUM-017, NUM-018
def test_closed_forms_agree_with_the_calibration_model() -> None:
    """The calibration model's integrands and closed forms are the same functions."""
    model = qc._cases()
    model["BLIND-BUMP"] = qc._bump()
    for case in q.closed_forms():
        name = case.vector_id.removeprefix("QUAD-").removesuffix("-VALUE")
        other = model[name]
        with mp.workdps(60):
            assert abs(other.exact() - case.closed()) <= mp.mpf(10) ** -55 * abs(case.closed())
            a, b = case.breaks()[0], case.breaks()[-1]
            lo = a if mp.isfinite(a) else mp.mpf(-3)
            hi = b if mp.isfinite(b) else lo + 6
            for t in (mp.mpf(1) / 7, mp.mpf(3) / 5):
                x = lo + t * (hi - lo)
                assert other.f(x) == case.f(x) or abs(other.f(x) - case.f(x)) <= mp.mpf(
                    10
                ) ** -55 * abs(case.f(x)), (name, x)


# Verifies: NUM-017, NUM-018
def test_closed_form_command_reports_no_finding() -> None:
    assert golden.closed_form_findings() == []

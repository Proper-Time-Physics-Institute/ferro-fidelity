# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the mpmath golden-table generator ``vectors_gen`` (TST-006, ADR-0008).

The smoke tests check that each table computes the intended function, against closed forms and
definitions from the NIST Digital Library of Mathematical Functions (DLMF, https://dlmf.nist.gov/;
equation numbers cited per test), evaluated with other mpmath functions (pi, sqrt, factorial, quad,
agm). They use no numeric literal as an expected value (TST-001).
"""

from __future__ import annotations

import math
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import mpmath
import pytest
from mpmath import mp

from vectors_gen import golden
from vectors_gen.specs import SPECS

TOOLS = Path(__file__).resolve().parent.parent
ROOT = TOOLS.parent
VECTOR_DIR = ROOT / "tests" / "vectors"
GOLDEN_DIR = VECTOR_DIR / "golden"
SMALL = 6  # sampled rows per table in the fast tests


@pytest.fixture(autouse=True)
def working_precision() -> Iterator[None]:
    """Build the smoke-test arguments and expected values at the generator's precision."""
    with mp.workprec(golden.DEFAULT_PREC):
        yield


def small_params(table: str, **kw: Any) -> golden.Params:
    return golden.Params(table=table, rows=SMALL, **kw)


def ev(table: str, *args: Any) -> Any:
    """Evaluate a table's reference function at mpf arguments, at the default precision."""
    with mp.workprec(golden.DEFAULT_PREC):
        return SPECS[table].evaluate([mp.mpf(a) for a in args])


def close(a: Any, b: Any) -> bool:
    """Agreement to 2^-200 relative (2^-200 absolute at 0): far below the 45 printed digits."""
    with mp.workprec(golden.DEFAULT_PREC):
        tol = mp.ldexp(1, -200)
        return bool(abs(a - b) <= tol * max(abs(b), 1 if b == 0 else 0))


# --- determinism ------------------------------------------------------------------------------


# Verifies: TST-006
@pytest.mark.parametrize("table", sorted(SPECS))
def test_generator_is_deterministic(table: str) -> None:
    """Two runs give byte-identical tables; another seed gives other inputs (control)."""
    first = golden.generate(small_params(table))
    assert golden.generate(small_params(table)) == first
    assert golden.generate(small_params(table, seed=golden.DEFAULT_SEED + 1)) != first


# Verifies: TST-006
def test_command_line_run_matches_and_is_reproducible(tmp_path: Path) -> None:
    """A fresh process writes the same bytes as the in-process run, twice."""
    outs = []
    for i in range(2):
        out = tmp_path / f"ncdf_inv_{i}.csv"
        cmd = [sys.executable, "-m", "vectors_gen", "generate", "ncdf_inv", "--rows", str(SMALL)]
        subprocess.run([*cmd, "--out", str(out)], cwd=TOOLS, check=True)  # noqa: S603
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]
    assert outs[0] == golden.generate(small_params("ncdf_inv")).encode("utf-8")


# --- format and provenance --------------------------------------------------------------------


# Verifies: TST-006
def test_header_records_provenance_and_the_command_round_trips(tmp_path: Path) -> None:
    params = small_params("carlson_rj")
    text = golden.generate(params)
    header = [ln for ln in text.splitlines() if ln.startswith("#")]
    fields = dict(ln[2:].split(": ", 1) for ln in header if ": " in ln)
    assert fields["format"] == golden.FORMAT
    assert fields["tool"].startswith(f"mpmath {golden.PINNED_MPMATH} (BSD-3-Clause)")
    assert fields["working_precision_bits"] == str(golden.DEFAULT_PREC)
    assert fields["check_precision_bits"].startswith(str(golden.DEFAULT_CHECK_PREC))
    assert fields["digits"].startswith(str(golden.DEFAULT_DIGITS))
    assert fields["seed"].startswith(str(golden.DEFAULT_SEED))
    assert fields["generator_source_sha256"] == golden.source_sha256()
    assert fields["command"] == params.command()
    assert golden.params_from_table(text) == params
    spec = SPECS["carlson_rj"]
    assert golden.data_rows(text) == len(spec.edges) + SMALL
    path = tmp_path / "carlson_rj.csv"
    path.write_bytes(text.encode("utf-8"))
    assert golden.check_table(path) == []
    # A table made by an earlier generator revision with the same output still checks clean...
    older = text.replace(golden.source_sha256(), "f" * 64)
    path.write_bytes(older.encode("utf-8"))
    assert golden.check_table(path) == []
    # ...but any other header change is a difference.
    path.write_bytes(text.replace("# table: carlson_rj", "# table: other").encode("utf-8"))
    assert golden.check_table(path) != []


# Verifies: TST-006
@pytest.mark.parametrize("table", sorted(SPECS))
def test_rows_are_exact_normalised_in_domain_and_correctly_digited(table: str) -> None:
    spec = SPECS[table]
    rows = golden.sample(spec, 64, golden.DEFAULT_SEED)
    assert len(rows) == len(spec.edges) + 64
    with_lo = 0
    for row in rows:
        assert len(row) == len(spec.args)
        for hi, lo in row:
            assert hi + lo == hi
            assert abs(lo) <= math.ulp(hi) / 4
        with_lo += any(lo != 0 for _, lo in row)
        assert spec.in_domain(tuple(Fraction(hi) + Fraction(lo) for hi, lo in row))
    assert 0 < with_lo < len(rows)  # both binary64 and double-word inputs are present
    text = golden.generate(small_params(table))
    body = [ln for ln in text.splitlines() if not ln.startswith("#")][1:]
    for line in body:
        value = line.split(",")[-1]
        assert value == "0" or len(value.split("e")[0].lstrip("-").replace(".", "")) == (
            golden.DEFAULT_DIGITS
        )


# Verifies: TST-006
def test_parameters_below_adr_0008_limits_are_rejected() -> None:
    bad = [
        small_params("erf", prec=golden.MIN_PREC - 1),
        small_params("erf", check_prec=golden.DEFAULT_PREC),
        small_params("erf", digits=golden.MIN_DIGITS - 1),
        small_params("no_such_function"),
    ]
    for params in bad:
        with pytest.raises(golden.GoldenError):
            golden.generate(params)


# Verifies: TST-006
def test_an_unpinned_mpmath_version_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mpmath, "__version__", "0.0.0")
    with pytest.raises(golden.GoldenError, match="pinned"):
        golden.generate(small_params("erf"))


# --- the computed functions (DLMF) ------------------------------------------------------------


# Verifies: TST-006
def test_gamma_and_ln_gamma_special_values() -> None:
    """Gamma(1/2) = sqrt(pi) (DLMF 5.4.6); Gamma(n) = (n - 1)! (DLMF 5.4.1); ln of both."""
    half = mp.mpf(1) / 2
    assert close(ev("gamma", half), mp.sqrt(mp.pi))
    assert close(ev("lngamma", half), mp.log(mp.sqrt(mp.pi)))
    for n in range(1, 12):
        assert close(ev("gamma", n), mp.factorial(n - 1))
        assert close(ev("lngamma", n), mp.log(mp.factorial(n - 1)))
    # Gamma(-1/2) = -2 sqrt(pi) (DLMF 5.5.1 from 5.4.6); ln |Gamma(-1/2)|.
    assert close(ev("gamma", -half), -2 * mp.sqrt(mp.pi))
    assert close(ev("lngamma", -half), mp.log(2 * mp.sqrt(mp.pi)))


# Verifies: TST-006
def test_erf_erfc_and_phi_against_their_definitions() -> None:
    """erf by its integral (DLMF 7.2.1), erfc = 1 - erf (7.2.2), Phi(x) = erfc(-x/sqrt 2)/2."""
    assert ev("erf", 0) == 0
    assert close(ev("erfc", 0), 1)
    assert close(ev("ncdf", 0), mp.mpf(1) / 2)
    for x in (mp.mpf(1), mp.mpf(1) / 2, mp.mpf(3)):
        with mp.workprec(golden.DEFAULT_PREC):
            integral = 2 / mp.sqrt(mp.pi) * mp.quad(lambda t: mp.exp(-(t**2)), [0, x])
            assert close(ev("erf", x), integral)
            assert close(ev("erfc", x), 1 - integral)
            assert close(ev("erf", -x), -integral)  # DLMF 7.4.1
            assert close(ev("ncdf", x * mp.sqrt(2)), (1 + integral) / 2)


# Verifies: TST-006
def test_phi_inverse_inverts_phi() -> None:
    """Phi(Phi^-1(p)) = p, including the deep tail p = 2^-890 and its mirror image."""
    for p in (
        mp.ldexp(1, -890),
        mp.mpf(1) / 4,
        mp.mpf(1) / 2,
        mp.mpf(39) / 40,
        1 - mp.ldexp(1, -53),
    ):
        x = ev("ncdf_inv", p)
        assert close(ev("ncdf", x), p)


# Verifies: TST-006
def test_carlson_integrals_special_values_and_definition() -> None:
    """DLMF 19.20: R_F(x,x,x) = x^-1/2, R_F(0,y,y) = pi/(2 sqrt y), R_D(x,x,x) = R_J(x,x,x,x)
    = x^-3/2; R_F by its integral (DLMF 19.16.1)."""
    for x in (mp.mpf(1), mp.mpf(3) / 7, mp.ldexp(1, -100), mp.ldexp(1, 100)):
        assert close(ev("carlson_rf", x, x, x), x ** (-mp.mpf(1) / 2))
        assert close(ev("carlson_rf", 0, x, x), mp.pi / (2 * mp.sqrt(x)))
        assert close(ev("carlson_rd", x, x, x), x ** (-mp.mpf(3) / 2))
        assert close(ev("carlson_rj", x, x, x, x), x ** (-mp.mpf(3) / 2))
    with mp.workprec(golden.DEFAULT_PREC):
        # DLMF 19.16.1 with t = s^2, which removes the slow t^(-3/2) decay for the quadrature.
        def integrand(s: Any) -> Any:
            return 2 * s / mp.sqrt((s * s + 1) * (s * s + 2) * (s * s + 4))

        integral = mp.quad(integrand, [0, 1, mp.inf]) / 2
        assert close(ev("carlson_rf", 1, 2, 4), integral)


# Verifies: TST-006
def test_legendre_integrals_special_values() -> None:
    """F(phi, 0) = E(phi, 0) = phi (DLMF 19.6.9); K(0) = pi/2 (19.6.1); K(k) = pi/(2 agm(1, k'))
    (19.8.5); Pi(phi, 0, k) = F(phi, k) (19.2.7 at alpha^2 = 0)."""
    half_pi = mp.pi / 2
    for phi in (mp.mpf(1) / 3, mp.mpf(1), half_pi):
        assert close(ev("ellip_f", phi, 0), phi)
        assert close(ev("ellip_einc", phi, 0), phi)
    assert close(ev("ellip_f", half_pi, 0), half_pi)
    for k in (mp.mpf(1) / 2, mp.mpf(9) / 10, 1 - mp.ldexp(1, -40)):
        with mp.workprec(golden.DEFAULT_PREC):
            k_prime = mp.sqrt((1 - k) * (1 + k))
            agm_k = mp.pi / (2 * mp.agm(1, k_prime))
        assert close(ev("ellip_f", half_pi, k), agm_k)
        assert close(ev("ellip_pi", half_pi, 0, k), agm_k)
        assert close(ev("ellip_pi", mp.mpf(1), 0, k), ev("ellip_f", mp.mpf(1), k))


# Verifies: TST-006
def test_off_diagonal_conventions_against_quadrature() -> None:
    """Conventions a closed form at a special point cannot see, checked against an independent
    mpmath quadrature of the defining integral: E(phi, k) at k != 0 (modulus k, not m = k^2;
    DLMF 19.2.5), Pi at alpha^2 < 0 and 0 < alpha^2 < 1 (the sign of the characteristic; DLMF
    19.2.7), R_D and R_J at distinct arguments (which argument is distinguished; DLMF 19.16.5,
    19.16.2, with t = s^2 for the infinite range)."""
    phi, k = mp.mpf(1), mp.mpf(9) / 10
    e_int = mp.quad(lambda t: mp.sqrt(1 - k**2 * mp.sin(t) ** 2), [0, phi])
    assert close(ev("ellip_einc", phi, k), e_int)
    k = mp.mpf(1) / 2
    for alpha2 in (-mp.mpf(1) / 2, mp.mpf(1) / 2):

        def pi_integrand(t: Any, a2: Any = alpha2) -> Any:
            s2 = mp.sin(t) ** 2
            return 1 / (mp.sqrt(1 - k**2 * s2) * (1 - a2 * s2))

        assert close(ev("ellip_pi", phi, alpha2, k), mp.quad(pi_integrand, [0, phi]))

    x, y, z, p = mp.mpf(1), mp.mpf(2), mp.mpf(4), mp.mpf(3)

    def rd_integrand(s: Any) -> Any:
        t = s * s
        return 2 * s / (mp.sqrt((t + x) * (t + y)) * (t + z) ** (mp.mpf(3) / 2))

    def rj_integrand(s: Any) -> Any:
        t = s * s
        return 2 * s / (mp.sqrt((t + x) * (t + y) * (t + z)) * (t + p))

    three_halves = mp.mpf(3) / 2
    assert close(ev("carlson_rd", x, y, z), three_halves * mp.quad(rd_integrand, [0, 1, mp.inf]))
    assert close(ev("carlson_rj", x, y, z, p), three_halves * mp.quad(rj_integrand, [0, 1, mp.inf]))
    # Control: the permuted arguments give a different value, so the checks above are sensitive.
    assert not close(ev("carlson_rd", z, y, x), ev("carlson_rd", x, y, z))
    assert not close(ev("carlson_rj", x, y, p, z), ev("carlson_rj", x, y, z, p))
    assert not close(ev("ellip_einc", phi, k * k), ev("ellip_einc", phi, k))


# Verifies: TST-006
def test_phi_inverse_upper_tail_double_words() -> None:
    """Phi^-1 at p = 1 - q given as the double word (1, -q), down to q = 2^-890: 1 - p is formed
    exactly, so Phi^-1(1 - q) = -Phi^-1(q) holds to full precision."""
    spec = SPECS["ncdf_inv"]
    for e in (-60, -300, -890):
        q = math.ldexp(1.0, e)
        upper = golden.reference(spec, ((1.0, -q),), golden.DEFAULT_PREC, golden.DEFAULT_DIGITS)
        lower = golden.reference(spec, ((q, 0.0),), golden.DEFAULT_PREC, golden.DEFAULT_DIGITS)
        assert upper == lower.removeprefix("-")
    rows = golden.sample(spec, 256, golden.DEFAULT_SEED)
    deep = [lo for ((hi, lo),) in rows if hi == 1.0 and lo < 0 and -lo < math.ldexp(1.0, -500)]
    assert deep  # the stratum reaches far below the binary64 spacing at 1


# Verifies: TST-006
def test_ln_gamma_samples_the_stirling_region() -> None:
    rows = golden.sample(SPECS["lngamma"], golden.DEFAULT_ROWS, golden.DEFAULT_SEED)
    stirling = [hi for ((hi, _),) in rows if 20 <= hi < math.ldexp(1.0, 20)]
    assert len(stirling) >= golden.DEFAULT_ROWS // 16


# --- pinning (TST-006 acceptance) -------------------------------------------------------------


def load_vector_files() -> list[list[dict[str, Any]]]:
    return [
        tomllib.loads(p.read_text(encoding="utf-8")).get("vector", [])
        for p in sorted(VECTOR_DIR.glob("*.toml"))
    ]


def pin_vector(name: str, sha: str, value: int) -> dict[str, Any]:
    return {"id": "X-PIN", "source": f"tests/vectors/golden/{name} sha256:{sha}", "value": value}


# Verifies: TST-006
def test_committed_golden_tables_are_pinned_and_reproducible() -> None:
    """Each committed table: one pin with its SHA-256 and row count; regenerated byte for byte."""
    assert golden.pin_findings(GOLDEN_DIR, load_vector_files()) == []


# Verifies: TST-006
def test_pin_check_detects_each_failure(tmp_path: Path) -> None:
    """Negative controls for the pin check on a synthetic golden directory."""
    path = tmp_path / "erf.csv"
    path.write_bytes(golden.generate(golden.Params("erf", rows=2)).encode("utf-8"))
    sha, rows = golden.file_sha256(path), golden.data_rows(path.read_text(encoding="utf-8"))
    check: Callable[[list[dict[str, Any]]], list[str]] = lambda vecs: golden.pin_findings(  # noqa: E731
        tmp_path, [vecs]
    )
    assert check([pin_vector("erf.csv", sha, rows)]) == []
    assert check([])  # unpinned table
    assert check([pin_vector("erf.csv", "0" * 64, rows)])  # wrong hash
    assert check([pin_vector("erf.csv", sha, rows + 1)])  # wrong row count
    assert check([pin_vector("erf.csv", sha, rows), pin_vector("erf.csv", sha, rows)])  # two pins
    assert check([pin_vector("erf.csv", sha, rows), pin_vector("gone.csv", sha, rows)])  # dangling
    # A hand edit with a matching new pin still fails: the recorded command does not reproduce it.
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[-1] = lines[-1].rsplit(",", 1)[0] + ",0\n"
    path.write_bytes("".join(lines).encode("utf-8"))
    edited = golden.file_sha256(path)
    assert any("regenerated" in f for f in check([pin_vector("erf.csv", edited, rows)]))

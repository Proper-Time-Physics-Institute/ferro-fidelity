# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests of the ADR-0011 pre-registration (ROADMAP 7.2; TST-002, TST-006, NUM-021 to NUM-025).

``tests/vectors/least-squares.toml`` and the committed tables ``tests/vectors/golden/lsq_*.csv``
against the generator (:mod:`vectors_gen.lsq_vectors`, on the outputs of ROADMAP 7.1):

* every error row of every full-rank least-squares run (``-BWD``, ``-FWD``, ``-RES``, ``-COV``,
  ``-SIGMA-J<j>``, ``-CERT-*``) is recomputed from the committed tables alone and must equal the
  committed row, large problems included (their scalar references are committed);
* every row of the runs of the pytest subset (the calibration model on the small problems, as in
  ``test_vectors_gen_lsq.py``) is regenerated and must equal the committed row, field by field,
  with no row missing or extra; the global rows (pins, TRENDHARM inputs, behaviour, the status
  total) likewise;
* the committed subsets follow their rule (:func:`vectors_gen.lsq_vectors.keep_row`), their
  ``# subset`` header lines and the full-table pins agree, and the byte check detects an edit;
* the ``-BWD`` export format and its consumer, on the model's own solutions and negative controls.

The full regeneration (every table byte for byte, every model run, the whole vector file) is
``vectors_gen lsq-verify``, the CI job ``lsq generator``. No numeric literal is an expected value
(TST-001).
"""

from __future__ import annotations

import hashlib
import re
import tomllib
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from mpmath import mp

from vectors_gen import lsq_model, lsq_tables
from vectors_gen import lsq_problems as probs
from vectors_gen import lsq_vectors as lv

GOLDEN = lv.GOLDEN_DIR
TABLES = lsq_tables.FAMILY_TABLES


@pytest.fixture(scope="module")
def committed() -> dict[str, str]:
    return {name: (GOLDEN / f"{name}.csv").read_bytes().decode("utf-8") for name in TABLES}


@pytest.fixture(scope="module")
def tables(committed: dict[str, str]) -> dict[str, lv.Table]:
    return {name: lv.parse_table(text) for name, text in committed.items()}


@pytest.fixture(scope="module")
def vectors() -> dict[str, dict[str, Any]]:
    data = tomllib.loads(lv.VECTOR_FILE.read_text(encoding="utf-8"))
    return {str(v["id"]): v for v in data["vector"]}


@pytest.fixture(scope="module")
def ctx() -> lv.Context:
    text = lv.VECTOR_FILE.read_text(encoding="utf-8")
    return lv.Context(lv.model_sha256(), lv.committed_generated_by(text))


def _small_runs() -> Iterator[lsq_tables.Registered]:
    """The pytest subset of the runs, without the slow double-double m = 512 runs."""
    with mp.workprec(53):  # the CLI's precision, which the constructions assume
        regs = lsq_tables.registered_runs(small=True)
    for reg in regs:
        p = reg.problem
        if isinstance(p, probs.LsqProblem) and reg.precision == "DD" and p.m > lv.LARGE_M:
            continue
        yield reg


@pytest.fixture(scope="module")
def runs() -> list[tuple[lsq_tables.Registered, lsq_tables.Run]]:
    return [(reg, lsq_tables.execute(reg)) for reg in _small_runs()]


def _stems(vectors: dict[str, dict[str, Any]], suffix: str) -> list[str]:
    return sorted(vid.removesuffix(suffix) for vid in vectors if vid.endswith(suffix))


def _table_of(stem: str) -> str:
    return lv.FAMILY_TABLE[stem.split("-")[2]]


# --- the vector file against the generator ---------------------------------------------------


# Verifies: TST-002, TST-006, NUM-021, NUM-023
def test_error_rows_are_recomputed_from_the_committed_tables(
    vectors: dict[str, dict[str, Any]], tables: dict[str, lv.Table], ctx: lv.Context
) -> None:
    """Every full-rank least-squares run: its error rows from the tables alone, field by field."""
    checked = 0
    families = {"CHOL", "EIG"}
    for stem in _stems(vectors, "-RANK"):
        table = tables[_table_of(stem)]
        info = lv.info_from_table(stem, table)
        if info.problem.family in families or vectors[f"{stem}-RANK"]["value"] < info.problem.n:
            continue
        fresh = {row["id"]: row for row in lv.accuracy_rows(info, table, ctx)}
        # the -BWD row exactly for m <= 128; -FWD, -RES (and -COV) exactly where kappa_2 eps < 1
        prefix = f"{stem}-"
        kinds = ("-BWD", "-FWD", "-RES", "-COV", "-SIGMA-J", "-CERT-")
        committed_ids = {
            vid for vid in vectors if vid.startswith(prefix) and any(k in vid for k in kinds)
        }
        assert set(fresh) == committed_ids, stem
        for vid, row in fresh.items():
            assert row == vectors[vid], vid
        checked += len(fresh)
    assert checked > 0


# Verifies: TST-002, TST-006, NUM-021, NUM-022, NUM-024, NUM-025
def test_rows_of_the_pytest_runs_are_regenerated(
    runs: list[tuple[lsq_tables.Registered, lsq_tables.Run]],
    vectors: dict[str, dict[str, Any]],
    tables: dict[str, lv.Table],
    ctx: lv.Context,
) -> None:
    """The model on the pytest subset: every row of each run, and no other row of that run."""
    for reg, run in runs:
        fresh = lv.run_rows(reg, run, tables, ctx)
        stem = lv.vector_id(reg.run_id)
        ids = {row["id"] for row in fresh}
        mine = {
            vid
            for vid in vectors
            if vid.startswith(f"{stem}-")
            and vid.removeprefix(f"{stem}-").split("-")[0]
            in ("STATUS", "RANK", "COND", "OPS", "BWD", "FWD", "RES", "COV", "SIGMA", "CERT",
                "CHOL", "COLUMN", "VBREAK", "SWEEPS", "EIG")
        }  # fmt: skip
        assert ids == mine, stem
        for row in fresh:
            assert row == vectors[row["id"]], row["id"]


# Verifies: TST-002, NUM-021, NUM-022, NUM-025
def test_global_rows_are_regenerated(
    vectors: dict[str, dict[str, Any]], committed: dict[str, str], ctx: lv.Context
) -> None:
    fresh = [*lv.pin_rows(committed, ctx), *lv.trendharm_rows(), *lv.behaviour_rows()]
    for row in fresh:
        assert row == vectors[row["id"]], row["id"]
    stems = {lv.vector_id(r.run_id) for r in lsq_tables.registered_runs(families=("lsq_kahan",))}
    assert all(f"{s}-STATUS" in vectors for s in stems)
    assert "LSQ-STATUS-MISMATCHES" in vectors


# Verifies: TST-002, TST-006
def test_vector_file_is_rendered_from_its_rows(vectors: dict[str, dict[str, Any]]) -> None:
    """The committed text is exactly :func:`render` of its rows (no hand edit of the text)."""
    text = lv.VECTOR_FILE.read_text(encoding="utf-8")
    assert lv.render(list(vectors.values())) == text
    assert text.startswith(lv.HEADER)


# Verifies: TST-002, NUM-022
def test_every_run_has_a_status_and_the_calibrated_rows_cite_the_model(
    vectors: dict[str, dict[str, Any]],
) -> None:
    with mp.workprec(53):
        regs = lsq_tables.registered_runs(families=("lsq_rankdef", "lsq_kahan", "lsq_chol"))
    for reg in regs:
        assert f"{lv.vector_id(reg.run_id)}-STATUS" in vectors
    sha = lv.model_sha256()
    calibrated = [v for v in vectors.values() if "lsq_model.py (sha256:" in v["source"]]
    assert calibrated
    for v in calibrated:
        assert f"lsq_model.py (sha256:{sha};" in v["source"], v["id"]
    # every double-double calibrated row carries the provisional caveat (ADR-0011 Evidence)
    for v in vectors.values():
        if "-DD-" in v["id"] and "class: calibrated" in v["notes"]:
            assert "Provisional calibration" in v["notes"], v["id"]
            assert re.search(r"ROADMAP 7\.[3-6]", v["notes"]), v["id"]


# Verifies: TST-006, NUM-021, NUM-023, NUM-024, NUM-025
def test_model_outputs_are_within_the_registered_error_rows(
    runs: list[tuple[lsq_tables.Registered, lsq_tables.Run]],
    vectors: dict[str, dict[str, Any]],
    tables: dict[str, lv.Table],
) -> None:
    """No registered bound or target already fails on the model's outputs (the pytest runs)."""
    found = [f for reg, run in runs for f in lv.model_findings(reg, run, tables, vectors)]
    assert found == []
    # negative control: a row tightened to 0 is reported
    reg, run = next((r, x) for r, x in runs if f"{lv.vector_id(r.run_id)}-FWD" in vectors)
    vid = f"{lv.vector_id(reg.run_id)}-FWD"
    tight = {**vectors, vid: {**vectors[vid], "tolerance": {"abs": 0.0}}}
    assert any(vid in f for f in lv.model_findings(reg, run, tables, tight))


def _gamma(k: int, prec: str) -> Any:
    """gamma_k = k u/(1 - k u) as an mpf, from the exact rational (ADR-0011)."""
    u = lsq_model.UNIT_ROUNDOFF[prec]
    g = Fraction(k) * u / (1 - k * u)
    return mp.mpf(g.numerator) / g.denominator


def exact_units(  # noqa: PLR0915 - one formula per row kind
    vectors: dict[str, dict[str, Any]], tables: dict[str, lv.Table]
) -> dict[str, Any]:
    """Every unit built from table scalars, recomputed at 256 bits from the table strings.

    Independent of lsq_vectors' unit code: only the metadata (problem size, weights, V, the rows
    used) comes from ``lsq_vectors.info_from_table``; the formulas are ADR-0011's, written out
    here. Covers -BWD, -FWD, -RES, -COV of every full-rank least-squares run (weighted and GLS
    included), and the NIST -SIGMA-J<j>, -CERT-EST-J<j>, -CERT-SD-J<j> and -CERT-RSD rows.
    """
    out: dict[str, Any] = {}
    with mp.workprec(256):
        for stem in _stems(vectors, "-RANK"):
            table = tables[_table_of(stem)]
            info = lv.info_from_table(stem, table)
            p = info.problem
            if p.family in ("CHOL", "EIG") or vectors[f"{stem}-RANK"]["value"] < p.n:
                continue
            name, m, n, prec = p.name, info.rows_used, p.n, info.precision

            def val(qty: str, i: str = "", j: str = "", t: lv.Table = table, nm: str = name) -> Any:
                return mp.mpf(t.get(nm, qty, i, j).split(",")[0])

            k, a_s, x_s, b, r = (
                val(q) for q in ("kappa2", "norm_As", "norm_xs", "norm_b", "norm_r")
            )
            g_t = _gamma(n * (5 * m + 32) + 2, prec)
            eps_t = mp.sqrt(n) * g_t
            eps_w = mp.mpf(0)
            if info.covariance:
                eps_w = mp.sqrt(mp.mpf(m) / 2) * m * _gamma(m + 1, prec) * val("kappa2_V")
                eps_w += _gamma(m, prec) * val("cond2_RVT")
            eps = eps_t + mp.sqrt(n) * eps_w
            if f"{stem}-BWD" in vectors:
                out[f"{stem}-BWD"] = g_t + eps_w
            if f"{stem}-FWD" not in vectors:
                continue
            ke = k * eps
            w_x = ke / (1 - ke) * (2 + (k + 1) * r / (a_s * x_s))
            xs_up = (1 + w_x) * x_s
            u_r = (2 + 2 * k) * (eps_t + eps_w) * b + eps * a_s * xs_up
            u_r += _gamma(n + 1, prec) * (b + mp.sqrt(n) * a_s * xs_up)
            w_c = (2 + 2 * n) * k**2 * eps
            out[f"{stem}-FWD"], out[f"{stem}-RES"] = w_x, u_r
            if f"{stem}-COV" in vectors:
                out[f"{stem}-COV"] = w_c
            if p.family != "NIST":
                continue
            dof = m - n
            g2 = _gamma(m + 2, prec)
            s_up = (val("residual_sd") + u_r / mp.sqrt(dof)) / (1 - g2)
            u_s = u_r / mp.sqrt(dof) + g2 * s_up
            c_norm = (k / a_s) ** 2
            label = f"{name.rsplit('-', 1)[0]}-EXACT"
            five = 5 * mp.mpf(10) ** -15
            for j in range(n):
                e = int(table.get(name, "e", "", str(j)))
                cjj = val("C", str(j), str(j))
                u_sig = mp.sqrt(cjj) * (u_s + s_up * w_c * c_norm / (2 * cjj * mp.mpf(4) ** e))
                out[f"{stem}-SIGMA-J{j}"] = u_sig
                if prec == "DD":
                    cert_x = val("cert_estimate", "", str(j), nm=label)
                    cert_sd = val("cert_sd", "", str(j), nm=label)
                    out[f"{stem}-CERT-EST-J{j}"] = (
                        five * abs(cert_x) + w_x * x_s * mp.mpf(2) ** -e
                        + abs(val("delta_x", "", str(j)))
                    )  # fmt: skip
                    out[f"{stem}-CERT-SD-J{j}"] = (
                        five * abs(cert_sd) + u_sig + abs(val("delta_sd", "", str(j)))
                    )
            if prec == "DD":
                cert = val("cert_residual_sd", nm=label)
                out[f"{stem}-CERT-RSD"] = five * abs(cert) + u_s + abs(val("delta_residual_sd"))
    return out


def unit_shortfalls(vectors: dict[str, dict[str, Any]], units: dict[str, Any]) -> list[str]:
    """The rows whose registered tolerance is below the exact unit."""
    return [
        vid
        for vid, unit in units.items()
        if Fraction(vectors[vid]["tolerance"]["abs"]) < lsq_model.mpf_fraction(unit)
    ]


# Verifies: TST-002, NUM-021, NUM-023
def test_registered_units_are_never_below_the_exact_unit(
    vectors: dict[str, dict[str, Any]], tables: dict[str, lv.Table]
) -> None:
    """Every unit built from table scalars, recomputed independently: tolerance >= exact unit.

    A written bound is rounded up to binary64, never tightened. Every registered row of the kinds
    of :func:`exact_units` is covered (and each covered id is a registered row).
    """
    units = exact_units(vectors, tables)
    assert unit_shortfalls(vectors, units) == []
    kind = re.compile(r"-(BWD|FWD|RES|COV|SIGMA-J\d+|CERT-EST-J\d+|CERT-SD-J\d+|CERT-RSD)$")
    registered = {vid for vid in vectors if kind.search(vid) and vid.split("-")[2] != "CHOL"}
    assert set(units) == registered


# --- the committed subsets --------------------------------------------------------------------


# Verifies: TST-006
def test_committed_subsets_follow_their_rule(
    committed: dict[str, str], vectors: dict[str, dict[str, Any]]
) -> None:
    subsets = [name for name, text in committed.items() if lv.SUBSET_FULL_RE.search(text)]
    assert subsets
    for name in subsets:
        text = committed[name]
        table = lv.parse_table(text)
        sampled = lv.sample(table.problems.values())
        assert f"# subset_sample: {', '.join(sampled)} " in text
        assert lv.SUBSET_RULE + "\n" in text
        for line in text.splitlines():
            if line and not line.startswith("#") and not line.startswith("problem,"):
                problem, qty, _ = line.split(",", 2)
                assert lv.keep_row(table.problems[problem], qty, sampled), line
        # every problem keeps its scalar references
        for p in table.problems.values():
            assert table.has(p.name, "kappa2"), p.name
        rows, sha = lv.full_pin(text)
        pin = vectors[f"LSQ-GOLDEN-{name.removeprefix('lsq_').upper()}-FULL-ROWS"]
        assert pin["value"] == rows
        assert f"content-sha256 {sha}" in pin["source"]
    # the tables the rule leaves whole carry no subset lines
    for name, text in committed.items():
        if name not in subsets:
            assert "# subset" not in text
            assert lv.subset_text(text) == text


# Verifies: TST-006
def test_subset_rule_and_byte_check_on_a_synthetic_table() -> None:
    """keep_row, sample, subset_text, content_sha256 and subset_findings, negative controls."""
    head = "".join(
        [
            "# header\n",
            "# problem: WELL-512X31-A-F64; F64; 512 x 31; a\n",
            "# problem: WELL-512X31-B-F64; F64; 512 x 31; b\n",
            "# problem: WELL-20X5-C-F64; F64; 20 x 5; c\n",
            "# generator_source_sha256: " + "0" * 64 + "\n",
            "# command: x\n",
            "problem,quantity,i,j,hi,lo,reference\n",
        ]
    )
    body = "".join(
        f"{p},{q},0,,,,1\n"
        for p in ("WELL-512X31-A-F64", "WELL-512X31-B-F64", "WELL-20X5-C-F64")
        for q in ("A", "x", "kappa2")
    )
    full = head + body
    sub = lv.subset_text(full)
    table = lv.parse_table(full)
    sampled = lv.sample(table.problems.values())
    assert len(sampled) == 1  # one stratum (WELL, 512)
    other = ({"WELL-512X31-A-F64", "WELL-512X31-B-F64"} - set(sampled)).pop()
    assert f"{other},kappa2" in sub
    assert f"{other},A" not in sub
    assert f"{other},x" in sub  # the -FWD reference of every problem is committed
    assert "WELL-20X5-C-F64,A" in sub
    assert f"{sampled[0]},A" in sub
    assert lv.full_pin(sub) == (lv.data_rows(full), lv.content_sha256(full))
    assert lv.subset_findings("t", sub, full) == []
    # the generator hash line is not compared; any other byte is
    other_hash = sub.replace("0" * 64, "f" * 64)
    assert lv.subset_findings("t", other_hash, full) == []
    assert lv.content_sha256(full) == lv.content_sha256(full.replace("0" * 64, "f" * 64))
    edited = sub.replace("WELL-20X5-C-F64,x,0,,,,1", "WELL-20X5-C-F64,x,0,,,,2")
    assert lv.subset_findings("t", edited, full) != []
    dropped = sub.replace("WELL-20X5-C-F64,x,0,,,,1\n", "")
    assert lv.subset_findings("t", dropped, full) != []
    # TRENDHARM's design is never committed, even for a sampled problem
    small_m, big_m = probs.TRENDHARM_M
    tp = lv.TableProblem(f"TRENDHARM-M{small_m}-BOTH", "BOTH", small_m, 31, "t")
    assert not lv.keep_row(tp, "A", [tp.name])
    assert lv.keep_row(tp, "b", [tp.name])
    big = lv.TableProblem(f"TRENDHARM-M{big_m}-BOTH", "BOTH", big_m, 31, "t")
    assert lv.sample([tp, big]) == [tp.name]
    assert lv.keep_row(big, "b", [])  # TRENDHARM data always (the design is formed in Rust)
    assert not lv.keep_row(big, "r", [])
    # one sample per precision: an f64 and a double-double stratum of the same (family, m)
    f64 = lv.TableProblem("WELL-512X31-A-F64", "F64", 512, 31, "a")
    dd = lv.TableProblem("WELL-512X31-A-DD", "DD", 512, 31, "a")
    assert sorted(lv.sample([f64, dd])) == sorted([f64.name, dd.name])


# Verifies: TST-006
def test_committed_tables_record_the_generator_of_their_pins(
    committed: dict[str, str], vectors: dict[str, dict[str, Any]]
) -> None:
    """Each pin's generated_by names a generator commit (TST-003: not a commit of this PR)."""
    for name, text in committed.items():
        pin = vectors[f"LSQ-GOLDEN-{name.removeprefix('lsq_').upper()}-ROWS"]
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert f"tests/vectors/golden/{name}.csv sha256:{sha}" in pin["source"]
        assert pin["generated_by"].startswith("tools/vectors_gen@")
        assert pin["kind"] == "computed-reference"


# --- the -BWD export ---------------------------------------------------------------------------


# Verifies: TST-006, NUM-021
def test_bwd_export_round_trip_and_consumer(
    runs: list[tuple[lsq_tables.Registered, lsq_tables.Run]],
    vectors: dict[str, dict[str, Any]],
    tmp_path: Path,
) -> None:
    """The model's solutions of three -BWD runs pass; a perturbed or missing solution fails."""
    chosen = [
        (reg, run)
        for reg, run in runs
        if f"{lv.vector_id(reg.run_id)}-BWD" in vectors and reg.problem.family == "WELL"
    ][:3]
    assert chosen
    sols = {}
    for reg, run in chosen:
        assert isinstance(run, lsq_model.LsqRun)
        sols[lv.vector_id(reg.run_id)] = [probs.round_to(v, reg.precision) for v in run.x]
    path = tmp_path / "export.csv"
    path.write_text(lv.render_bwd_export(sols), encoding="utf-8")
    parsed = lv.parse_bwd_export(path.read_text(encoding="utf-8"))
    assert parsed == sols
    problems = {lv.vector_id(reg.run_id): reg.problem for reg, _ in chosen}
    rows = {f"{k}-BWD": vectors[f"{k}-BWD"] for k in problems}
    assert lv.bwd_export_findings(parsed, problems, rows) == []
    stem = next(iter(problems))
    bad = dict(parsed)
    hi, lo = bad[stem][0]
    bad[stem] = [(hi * 2 + 1, lo), *bad[stem][1:]]
    assert lv.bwd_export_findings(bad, problems, rows) != []
    missing = {k: v for k, v in parsed.items() if k != stem}
    assert lv.bwd_export_findings(missing, problems, rows) != []
    with pytest.raises(lv.VectorError):
        lv.parse_bwd_export("run_id,j,hi,lo\n")

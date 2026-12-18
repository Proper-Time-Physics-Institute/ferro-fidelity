# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Pre-registration of ADR-0011: the committed golden subsets and the vector file (ROADMAP 7.2).

Two jobs, both on the outputs of the ROADMAP 7.1 generator (its tables and its calibration model);
this module computes no new reference:

* **The size of the golden tables** (ADR-0011, Evidence, option (c), maintainer decision of
  2026-12-08). :func:`keep_row` is the rule that selects the committed rows of a full table, from
  its ``# problem:`` header lines alone: every row of every problem with at most
  :data:`LARGE_M` rows (and of every Cholesky and eigen problem); for a problem with more rows,
  its scalar references, equilibration exponents and solution x (:data:`SCALAR_QUANTITIES`)
  always, the data b of every TRENDHARM problem (the Rust test forms the design itself, ADR-0011,
  TRENDHARM), and every other row only when the problem is in the sample, never the TRENDHARM
  design ``A``. The sample takes, in each stratum (family, m, precision) of the large problems
  with m <= :data:`INPUT_LIMIT_M`, the one problem whose SHA-256 of ``"<SUBSET_SALT>:<name>"`` is
  smallest; strata above that size are not sampled (TRENDHARM m = 12 500 keeps b and x, not its
  residual vector r). A table
  from which the rule drops nothing is committed whole; otherwise the committed file is the full
  table's header, four ``# subset...`` lines (the rule, the sample, the full table's row count
  and its content hash) and the kept rows, in the full table's order. :func:`content_sha256`
  hashes a table without its ``# generator_source_sha256:`` line, so a pin of a full table that
  is not committed survives a refactor of the generator that leaves the output unchanged (as
  ``vectors_gen check`` does).
* **The vector file** ``tests/vectors/least-squares.toml``: :func:`run_rows` turns one calibration
  run and the table references into the rows of ADR-0011's Evidence section for that run, and
  :func:`render` writes the file. Bound units are evaluated from the tables' scalar references
  (kappa_2(A_s), ||A_s||_2, ||x_s||_2, ||b||_2, kappa_2(V), cond_2(R_V^T), the Cholesky and eigen
  scalars) with the formulas of ADR-0011 and Appendix A; statuses, ranks, sweeps and operation
  counts are the model's (:mod:`vectors_gen.lsq_model`). ``vectors_gen lsq-verify`` regenerates
  the file from the full tables and every model run and compares it byte for byte; the pytest
  subset regenerates the rows of the runs it executes.

The ``-BWD`` export (ADR-0011, Evidence): the Rust test of ROADMAP 7.4 (7.5 for GLS) writes the
solution of every ``-BWD`` run to a file in the format of :func:`parse_bwd_export`, and
:func:`bwd_export_findings` evaluates eta_F/||[A_s, b]||_F against the row's bound with the
generator's :func:`vectors_gen.lsq_reference.backward_error` at 256 bits. The format and the
consumer land here; the check runs once the Rust exists.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from mpmath import mp, mpf

from vectors_gen import lsq_model as model
from vectors_gen import lsq_problems as probs
from vectors_gen import lsq_reference as ref

Num = Any
Row = dict[str, Any]

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parent
VECTOR_FILE = REPO / "tests" / "vectors" / "least-squares.toml"
GOLDEN_DIR = REPO / "tests" / "vectors" / "golden"
MODEL_FILE = Path(model.__file__)

#: Problems with more rows than this are "large" (also the ``-BWD`` limit of ADR-0011).
LARGE_M = 128
#: Strata of large problems above this size contribute no inputs to the committed subset.
INPUT_LIMIT_M = 4096
SUBSET_SALT = f"{probs.LSQ_SEED}:lsq-subset"
#: References kept for every problem, large or not: the scalars, the exponents of D and the
#: solution x (the reference of the -FWD rows).
SCALAR_QUANTITIES = frozenset({"kappa2", "norm_As", "norm_xs", "norm_b", "norm_r", "e", "x"})
SUBSET_RULE = (
    "# subset: ADR-0011 Evidence option (c), ROADMAP 7.2: the rows kept by "
    "vectors_gen.lsq_vectors.keep_row (every row of a problem with m <= 128 and of every Cholesky "
    "and eigen problem; for m > 128 the scalar references, the exponents e and the solution x of "
    "every problem, the data b of every TRENDHARM problem, and every row of the sampled problems, "
    "the TRENDHARM design A excepted)"
)
SOURCE_HASH_RE = re.compile(r"^# generator_source_sha256: [0-9a-f]{64}\n", re.MULTILINE)
SUBSET_FULL_RE = re.compile(
    r"^# subset_full_rows: (?P<rows>\d+)\n# subset_full_content_sha256: (?P<sha>[0-9a-f]{64})$",
    re.MULTILINE,
)

PREC_TEXT = {"F64": "f64", "DD": "double-double"}
EPS_TEXT = {"F64": "2^-52", "DD": "2^-104"}
U_TEXT = {"F64": "u = 2^-53", "DD": "u = 10 * 2^-106"}
EPSILON = {"F64": Fraction(1, 2**52), "DD": Fraction(1, 2**104)}
RETRIEVED = "2026-12-08"
ADR_CITATION = (
    "docs/adr/0011-least-squares.md (Evidence; Appendix A for N_T and eps_T); "
    "tools/vectors_gen/README.md"
)
HIGHAM = (
    "Higham, N. J. 2002, Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM, "
    "doi:10.1137/1.9780898718027"
)
DV = (
    "Demmel, J. & Veselic, K. 1992, Jacobi's method is more accurate than QR, SIAM J. Matrix "
    "Anal. Appl. 13(4), 1204-1245, doi:10.1137/0613074"
)
NIST_CITATION = (
    "NIST Statistical Reference Datasets, linear least squares regression, "
    "https://www.itl.nist.gov/div898/strd/lls/lls.shtml (public domain; the committed files "
    "tests/vectors/nist-strd/ with their pinned SHA-256)"
)
VERIFIED = (
    "Pre-registered in ROADMAP 7.2 on 2026-12-08, before any implementation of "
    "ferro-fidelity-lsq exists; not yet measured."
)
#: Rows registered after ROADMAP 7.2 (id fragment -> retrieved, verified_by): the Hilbert
#: eigenproblems of issue #38, added 2026-12-09 before the eigen-solver of ROADMAP 7.6.
LATER_REGISTRATIONS = {
    "-EIG-HILBERT-": (
        "2026-12-09",
        "Pre-registered on 2026-12-09 (issue #38, maintainer decision: Hilbert eigenproblems "
        "added to the EIG family), before the eigen-solver of ROADMAP 7.6 exists; not yet "
        "measured.",
    ),
}
PROVED_RATIONALE = (
    "Proved bound, pre-registered before any implementation; a measurement above it is a defect "
    "of the implementation, never a reason to widen the bound (TST-003, TST-004)."
)
#: An -EIG-REL row whose unit B (at the model's M) is at least this allows a relative eigenvalue
#: error of 10 % or more: it is registered for completeness and says that it is nearly vacuous
#: (B < 1) or does not constrain (B >= 1), as ADR-0011 (Evidence) words it.
EIG_REL_VACUOUS_B = Fraction(1, 10)
#: An -EIG-VEC row whose B_i are all at least this, for any M, cannot fail: ||+-v_hat - v||_2 <= 2.
EIG_VEC_VACUOUS_B = 2
#: Provenance statements of a table pin (table -> text appended to the pin's source). A table
#: whose generator commit differs from the other tables' says which commit generated it; that
#: commit is the pin's generated_by (lsq-vectors --generated-by <table>=<generator>).
PIN_PROVENANCE = {
    "lsq_eig": (
        " The table, its Hilbert rows (EIG-HILBERT-*, issue #38) included, was generated by the "
        "generator of commit 602626e45cae3ed2330b852598a0fbbc6ba5ac89 (PR #58), the pin's "
        "generated_by."
    ),
}


def _vacuous_text(allows: str, *, nearly: bool = False) -> str:
    """Return the sentence of an eigen row that cannot (or barely can) constrain the implementation.

    ``nearly``: the bound still constrains, but only weakly (ADR-0011's "nearly vacuous").
    """
    verdict = "is nearly vacuous" if nearly else "does not constrain the implementation"
    return (
        f"Registered for completeness: at this conditioning the bound {verdict} ({allows}). The "
        "tolerance is the proved bound as registered, never widened (TST-003, TST-004)."
    )


ENGINEERING_RATIONALE = (
    "Pre-registered engineering target (written before any implementation exists); not a proof. "
    "If a measurement exceeds it, the algorithm is fixed; the bound is not widened without the "
    "maintainer's approval (TST-003, TST-004)."
)
EXACT_RATIONALE = "Exact: a specification of the behaviour decided in ADR-0011."
CALIBRATED_RATIONALE = (
    "Exact: the value the calibration model gives for this run (no theorem fixes it); a "
    "different value from the implementation is investigated against the model before anything "
    "changes, and a change goes through the golden-change route (TST-003)."
)
#: Where the Rust lands, per family (the sub-step that verifies the double-double calibration).
SUBSTEP = {
    "WELL": "7.4", "GRADED": "7.4", "NEARRANK": "7.4", "RANKDEF": "7.4", "KAHAN": "7.4",
    "TRENDHARM": "7.4", "NIST": "7.4", "GLS": "7.5", "CHOL": "7.3", "EIG": "7.6",
}  # fmt: skip
FAMILY_TABLE = {
    "WELL": "lsq_well", "GRADED": "lsq_graded", "NEARRANK": "lsq_nearrank",
    "RANKDEF": "lsq_rankdef", "KAHAN": "lsq_kahan", "TRENDHARM": "lsq_trendharm",
    "NIST": "lsq_nist", "GLS": "lsq_gls", "CHOL": "lsq_chol", "EIG": "lsq_eig",
}  # fmt: skip
WORK = 256


class VectorError(RuntimeError):
    """The vector rows cannot be assembled (a missing reference or an inconsistent model)."""


# ----------------------------------------------------------------------------- tables
@dataclass(frozen=True)
class TableProblem:
    """A problem as a table's ``# problem:`` line describes it."""

    name: str
    precision: str
    m: int
    n: int
    note: str
    flags: str = ""

    @property
    def family(self) -> str:
        """The family: the name up to the first hyphen (WELL, ..., EIG)."""
        return self.name.split("-")[0]

    @property
    def large(self) -> bool:
        """Whether the problem has more than :data:`LARGE_M` rows (least squares only)."""
        return self.family not in ("CHOL", "EIG") and self.m > LARGE_M


@dataclass
class Table:
    """A parsed golden table: its problems and its references by (problem, quantity)."""

    problems: dict[str, TableProblem]
    values: dict[tuple[str, str], dict[tuple[str, str], str]] = field(default_factory=dict)

    def get(self, problem: str, quantity: str, i: str = "", j: str = "") -> str:
        """Return the reference string of one row (:class:`VectorError` if absent)."""
        try:
            return self.values[(problem, quantity)][(i, j)]
        except KeyError:
            msg = f"{problem}: no {quantity}[{i},{j}] in the table"
            raise VectorError(msg) from None

    def has(self, problem: str, quantity: str) -> bool:
        """Whether the table has any row of ``quantity`` for ``problem``."""
        return (problem, quantity) in self.values

    def column(self, problem: str, quantity: str) -> dict[tuple[str, str], str]:
        """Every row of ``quantity`` for ``problem``, keyed by (i, j)."""
        return self.values.get((problem, quantity), {})


def parse_problem_line(line: str) -> TableProblem:
    """Parse ``# problem: NAME; PREC; M x N[, flags]; note``."""
    name, prec, size, note = line.removeprefix("# problem: ").split("; ", 3)
    dims, _, flags = size.partition(", ")
    m_text, n_text = dims.split(" x ")
    return TableProblem(name, prec, int(m_text), int(n_text), note, flags)


def parse_table(text: str) -> Table:
    """Parse a golden least-squares table (full or subset)."""
    table = Table({})
    for line in text.splitlines():
        if line.startswith("# problem: "):
            p = parse_problem_line(line)
            table.problems[p.name] = p
        elif line and not line.startswith("#") and not line.startswith("problem,"):
            problem, qty, i, j, hi, lo, value = line.split(",", 6)
            text_v = value if value else f"{hi},{lo}"
            table.values.setdefault((problem, qty), {})[(i, j)] = text_v
    return table


def content_sha256(text: str) -> str:
    """SHA-256 of a table's UTF-8 bytes without its ``# generator_source_sha256:`` line."""
    return hashlib.sha256(SOURCE_HASH_RE.sub("", text, count=1).encode("utf-8")).hexdigest()


def data_rows(text: str) -> int:
    """Count the data rows of a table (as :func:`vectors_gen.golden.data_rows`)."""
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    return max(len(lines) - 1, 0)


def subset_key(name: str) -> str:
    """Return the sampling key of a problem: SHA-256 of ``"<SUBSET_SALT>:<name>"``."""
    return hashlib.sha256(f"{SUBSET_SALT}:{name}".encode()).hexdigest()


def sample(problems: Iterable[TableProblem]) -> list[str]:
    """Return the sample: per stratum (family, m, precision), m <= INPUT_LIMIT_M, least key."""
    strata: dict[tuple[str, int, str], list[TableProblem]] = {}
    for p in problems:
        if p.large and p.m <= INPUT_LIMIT_M:
            strata.setdefault((p.family, p.m, p.precision), []).append(p)
    return sorted(min(group, key=lambda q: subset_key(q.name)).name for group in strata.values())


def keep_row(p: TableProblem, quantity: str, sampled: Sequence[str]) -> bool:
    """Whether the committed subset keeps a row of ``quantity`` of problem ``p``."""
    if not p.large:
        return True
    if quantity in SCALAR_QUANTITIES:
        return True
    if p.family == "TRENDHARM" and quantity == "b":
        return True  # the Rust test forms the design; with b every TRENDHARM run is offline
    if p.name not in sampled:
        return False
    return not (p.family == "TRENDHARM" and quantity == "A")


def subset_text(full: str) -> str:
    """Return the committed form of a full table: itself if nothing is dropped, else the subset."""
    table_problems = [
        parse_problem_line(ln) for ln in full.splitlines() if ln.startswith("# problem: ")
    ]
    by_name = {p.name: p for p in table_problems}
    sampled = sample(table_problems)
    lines = full.splitlines(keepends=True)
    head_end = next(i for i, ln in enumerate(lines) if ln.startswith("problem,")) + 1
    kept = []
    for ln in lines[head_end:]:
        name, qty, _rest = ln.split(",", 2)
        # rows of a label without a problem line (NIST-<name>-EXACT: the certificate) are kept
        if name not in by_name or keep_row(by_name[name], qty, sampled):
            kept.append(ln)
    if len(kept) == len(lines) - head_end:
        return full
    extra = [
        SUBSET_RULE + "\n",
        f"# subset_sample: {', '.join(sampled) if sampled else 'none'} (per stratum (family, m, "
        "precision) "
        f'with m <= {INPUT_LIMIT_M}: the smallest SHA-256("{SUBSET_SALT}:<problem>"))\n',
        f"# subset_full_rows: {data_rows(full)}\n",
        f"# subset_full_content_sha256: {content_sha256(full)}\n",
    ]
    gen = next(i for i, ln in enumerate(lines) if ln.startswith("# generator_source_sha256:"))
    return "".join([*lines[:gen], *extra, *lines[gen:head_end], *kept])


def full_pin(text: str) -> tuple[int, str]:
    """(row count, content SHA-256) of the full table behind a committed table."""
    m = SUBSET_FULL_RE.search(text)
    if m is None:
        return data_rows(text), content_sha256(text)
    return int(m["rows"]), m["sha"]


def subset_findings(name: str, committed: str, full: str) -> list[str]:
    """Compare a committed table with the subset of a regenerated full table (TST-006).

    Byte for byte, except the ``# generator_source_sha256:`` line (as ``vectors_gen check``).
    """
    fresh = subset_text(full)
    recorded = SOURCE_HASH_RE.search(committed)
    if recorded is not None:
        fresh = SOURCE_HASH_RE.sub(lambda _m: recorded.group(0), fresh, count=1)
    if fresh == committed:
        return []
    old, new = committed.splitlines(), fresh.splitlines()
    for k, (a, b) in enumerate(zip(old, new, strict=False), start=1):
        if a != b:
            return [f"{name}:{k}: committed {a!r} != subset of the regenerated table {b!r}"]
    return [f"{name}: committed {len(old)} lines, subset of the regenerated table {len(new)}"]


# ------------------------------------------------------------------------- arithmetic
def num(text: str) -> Num:
    """Read a 45-digit reference string as an mpf at the working precision."""
    return mpf(text)


def q(v: Fraction) -> Num:
    """Convert a Fraction to an mpf at the working precision."""
    return mpf(v.numerator) / v.denominator


def up(x: Num) -> float:
    """Return the smallest binary64 number >= x (a written bound is never tightened)."""
    exact = model.mpf_fraction(mpf(x))
    f = float(exact)
    if Fraction(f) < exact:
        f = math.nextafter(f, math.inf)
    return f


def short(x: Num, digits: int = 4) -> str:
    """Format a number for the text fields."""
    if not mp.isfinite(x):
        return str(x)
    if x == 0:
        return "0"
    return str(mp.nstr(mpf(x), digits, min_fixed=-4, max_fixed=6))


def gamma(k: int, precision: str) -> Num:
    """gamma_k of ADR-0011 as an mpf."""
    return q(model.gamma(k, precision))


def model_sha256() -> str:
    """SHA-256 of ``lsq_model.py``, recorded by every calibrated row."""
    return hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------- rows
@dataclass(frozen=True)
class Context:
    """What every row shares: the model's hash and the generator commit of each table.

    ``generated_by`` maps each table (``lsq_eig``, ...) to the ``tools/vectors_gen@<commit>`` of
    the generator that produced it, which the table's pins record.
    """

    model_sha: str
    generated_by: Mapping[str, str]

    @property
    def model_ref(self) -> str:
        """The calibration model as calibrated rows cite it."""
        return (
            f"tools/vectors_gen/lsq_model.py (sha256:{self.model_sha}; command: cd tools && uv "
            "run python -m vectors_gen lsq-model), the ADR-0011 algorithms in binary64 (exact) "
            "and in mpmath at 106 bits, not the Rust implementation"
        )


def _row(  # noqa: PLR0913 - the fields of a vector row
    vid: str,
    requirement: Sequence[str],
    quantity: str,
    value: Any,  # noqa: ANN401 - int, float or a numeric string
    unit: str,
    *,
    source: str,
    tolerance: Mapping[str, float | int],
    rationale: str,
    notes: str,
    kind: str = "defined",
    citation: str = ADR_CITATION,
) -> Row:
    retrieved, verified = next(
        (later for frag, later in LATER_REGISTRATIONS.items() if frag in vid),
        (RETRIEVED, VERIFIED),
    )
    return {
        "id": vid,
        "requirement": list(requirement),
        "quantity": quantity,
        "value": value,
        "unit": unit,
        "kind": kind,
        "source": source,
        "citation": citation,
        "retrieved": retrieved,
        "tolerance": dict(tolerance),
        "tolerance_rationale": rationale,
        "verified_by": verified,
        "notes": notes,
    }


def dd_caveat(family: str, precision: str) -> str:
    """Return the provisional-calibration caveat of a double-double calibrated row."""
    if precision != "DD":
        return ""
    return (
        " Provisional calibration (ADR-0011 Evidence, correction of 2026-12-08): the "
        "double-double model is mpmath at 106 bits with every input rounded to 106 bits, not the "
        "double-word algorithms of the backend, so this value is verified against the Rust "
        f"double-double output in ROADMAP {SUBSTEP[family]}, which lands that solver; a "
        "difference goes through the golden-change route (TST-003)."
    )


@dataclass(frozen=True)
class RunInfo:
    """One registered run as the rows need it."""

    run_id: str
    precision: str
    problem: TableProblem
    weighted: bool
    covariance: bool
    rows_used: int
    integer: bool


def run_info(reg: Any, table: Table) -> RunInfo:  # noqa: ANN401 - lsq_tables.Registered
    """Describe a registered run (``vectors_gen.lsq_tables.Registered``) for the rows."""
    p = reg.problem
    tp = table.problems[p.name]
    weights = getattr(p, "weights", None)
    cov = getattr(p, "cov", None)
    rows = tp.m
    if weights is not None:
        rows = sum(1 for v in weights if probs.dd_value(v) > 0)
    return RunInfo(vector_id(reg.run_id), reg.precision, tp, weights is not None, cov is not None,
                   rows,
                   bool(getattr(p, "integer", False)))  # fmt: skip


def info_from_table(run_id: str, table: Table) -> RunInfo:
    """Describe a run from its table alone (the problem line and the weights), for the tests.

    ``run_id`` is a vector-id stem ``LSQ-<F64|DD>-<problem>``; the problem is found by name.
    """
    _, precision, base = run_id.split("-", 2)
    found = [
        tp
        for name, tp in table.problems.items()
        if vector_id(name) in (f"{base}-{precision}", f"{base}-BOTH")
    ]
    if len(found) != 1:
        msg = f"{run_id}: no problem in the table"
        raise VectorError(msg)
    tp = found[0]
    weighted = "diagonal weights" in tp.flags
    rows = tp.m
    if weighted:
        rows = sum(1 for v in table.column(tp.name, "w").values() if float.fromhex(v.split(",")[0]))
    integer = table.has(tp.name, "rank_exact")
    return RunInfo(run_id, precision, tp, weighted, "covariance V" in tp.flags, rows, integer)


def accuracy_rows(info: RunInfo, table: Table, ctx: Context) -> list[Row]:
    """Return the error rows of a full-rank least-squares run (they need no model output)."""
    with mp.workprec(WORK):  # the scalars are read at the working precision, not the ambient one
        u = lsq_units(info, table)
        if u is None:
            msg = f"{info.run_id}: no reference in the table"
            raise VectorError(msg)
        return _accuracy_rows(info, None, u, table, ctx)


def vector_id(run_id: str) -> str:
    """Return the vector-id stem of a run: the model's run id with every "." written "P"."""
    return run_id.replace(".", "P")


def _describe(info: RunInfo) -> str:
    p = info.problem
    flags = ", diagonal weights" if info.weighted else ""
    flags += ", observation covariance V (whitening)" if info.covariance else ""
    solver = {"CHOL": "cholesky", "EIG": "symmetric_eigen"}.get(p.family, "solve_least_squares")
    return (
        f"{solver} in {PREC_TEXT[info.precision]} on {p.name} ({p.m} x {p.n}{flags}; {p.note}; "
        f"inputs and references: tests/vectors/golden/{FAMILY_TABLE[p.family]}.csv)"
    )


def _lsq_options(info: RunInfo) -> str:
    return (
        "default options (rank tolerance max(m, n) EPSILON, EPSILON = "
        f"{EPS_TEXT[info.precision]}), residuals and the covariance requested"
    )


@dataclass(frozen=True)
class Units:
    """The bound units of a least-squares run (ADR-0011)."""

    n_t: int
    eps_t: Num
    eps_w: Num  # 0 without V
    kappa2: Num
    norm_as: Num
    norm_xs: Num
    norm_b: Num
    norm_r: Num
    n: int

    @property
    def eps(self) -> Num:
        """eps_T, or eps_G = eps_T + sqrt(n) eps_W with V."""
        return self.eps_t + mp.sqrt(mpf(self.n)) * self.eps_w


def lsq_units(info: RunInfo, table: Table) -> Units | None:
    """Return the units of a full-rank run, or None when the table has no reference."""
    name = info.problem.name
    if not table.has(name, "kappa2"):
        return None
    n = info.problem.n
    eps_w = mpf(0)
    if info.covariance:
        m = info.problem.m
        kv, cond = num(table.get(name, "kappa2_V")), num(table.get(name, "cond2_RVT"))
        eps_w = (
            mp.sqrt(mpf(m) / 2) * m * gamma(m + 1, info.precision) * kv
            + gamma(m, info.precision) * cond
        )
    return Units(
        model.n_total(info.rows_used, n),
        model.eps_t(info.rows_used, n, info.precision),
        eps_w,
        num(table.get(name, "kappa2")),
        num(table.get(name, "norm_As")),
        num(table.get(name, "norm_xs")),
        num(table.get(name, "norm_b")),
        num(table.get(name, "norm_r")),
        n,
    )


def forward_unit(u: Units) -> Num:
    """W_x with eps (eps_T, or eps_G with V)."""
    return ref.forward_unit(u.kappa2, u.eps, u.norm_r, u.norm_as, u.norm_xs)


def residual_unit(u: Units, precision: str) -> Num:
    """U_r, with ||x_hat_s|| bounded by (1 + W_x) ||x_s|| (the forward bound)."""
    n = u.n
    xs_up = (1 + forward_unit(u)) * u.norm_xs
    eps_b = u.eps_t + u.eps_w
    return (
        (2 + 2 * u.kappa2) * eps_b * u.norm_b
        + u.eps * u.norm_as * xs_up
        + gamma(n + 1, precision) * (u.norm_b + mp.sqrt(n) * u.norm_as * xs_up)
    )


def cov_unit(u: Units) -> Num:
    """W_C = (2 kappa_2^2 + 2 n kappa_2^2) eps."""
    return (2 + 2 * u.n) * u.kappa2**2 * u.eps


def _eps_text(info: RunInfo, u: Units) -> str:
    m, n = info.rows_used, info.problem.n
    base = (
        f"eps_T = sqrt(n) gamma_(N_T) = {short(u.eps_t)} with N_T = n(5m + 32) + 2 = {u.n_t} "
        f"(m = {m} rows used, n = {n}), gamma_k = k u/(1 - k u), {U_TEXT[info.precision]}"
    )
    if info.covariance:
        base += (
            f"; eps_W = sqrt(m/2) m gamma_(m+1) kappa_2(V) + gamma_m cond_2(R_V^T) = "
            f"{short(u.eps_w)}, eps_G = eps_T + sqrt(n) eps_W = {short(u.eps)}"
        )
    return base


def _scalars_text(u: Units) -> str:
    return (
        f"kappa_2(A_s) = {short(u.kappa2, 6)}, ||A_s||_2 = {short(u.norm_as, 6)}, "
        f"||x_s||_2 = {short(u.norm_xs, 6)}, ||b||_2 = {short(u.norm_b, 6)}, "
        f"||r||_2 = {short(u.norm_r, 6)} (the table's 45-digit references)"
    )


def _status_row(info: RunInfo, status: str, ctx: Context, *, exact: str = "") -> Row:
    fam = info.problem.family
    req = {"CHOL": ["NUM-024"], "EIG": ["NUM-025"]}.get(fam, ["NUM-022"])
    if exact:
        cls = f"class: {exact}."
        src = f"{exact[0].upper()}{exact[1:]}; the calibration model agrees ({ctx.model_ref})."
    else:
        cls = "class: calibrated."
        src = f"Calibrated on the model {ctx.model_ref}: status {status}."
    return _row(
        f"{info.run_id}-STATUS",
        req,
        f"status mismatches of {_describe(info)}; the run must report status {status}",
        0,
        "status mismatches",
        source=src,
        tolerance={"abs": 0},
        rationale=CALIBRATED_RATIONALE if not exact else EXACT_RATIONALE,
        notes=cls + ("" if exact else dd_caveat(fam, info.precision)),
    )


def lsq_rows(info: RunInfo, run: Any, table: Table, ctx: Context) -> list[Row]:  # noqa: ANN401 - a model run
    """Return the rows of one least-squares run (``run`` a ``lsq_model.LsqRun``)."""
    p = info.problem
    rows: list[Row] = []
    exact = ""
    if p.family == "GLS" and "NOTPD" in p.name:
        col = int(table.get(p.name, "breakdown_V", "", "0"))
        if run.v_breakdown_column != col:
            msg = f"{info.run_id}: model breakdown column {run.v_breakdown_column} != exact {col}"
            raise VectorError(msg)
        exact = (
            f"exact: the rational LDL^T of V breaks down at column {col} (pivot "
            f"{short(num(table.get(p.name, 'breakdown_V', '', '1')), 6)}, the table's breakdown_V)"
        )
    rows.append(_status_row(info, run.status, ctx, exact=exact))
    if run.status == "CovarianceNotPositiveDefinite":
        rows.append(
            _row(
                f"{info.run_id}-VBREAK-COLUMN",
                ["NUM-022", "NUM-024"],
                f"v_breakdown_column (1-based) reported by {_describe(info)}",
                run.v_breakdown_column,
                "column",
                source=f"Exact: {exact}.",
                tolerance={"abs": 0},
                rationale=EXACT_RATIONALE,
                notes="class: exact (rational arithmetic); the model agrees.",
            )
        )
        return rows
    rank_src = f"Calibrated on the model {ctx.model_ref}: rank {run.rank}."
    rank_cls = "class: calibrated."
    if info.integer and table.has(p.name, "rank_exact"):
        exact_rank = int(table.get(p.name, "rank_exact"))
        if exact_rank != run.rank:
            msg = f"{info.run_id}: model rank {run.rank} != exact rank {exact_rank}"
            raise VectorError(msg)
        rank_src += (
            f" Equal to the exact rank from rational arithmetic (rank_exact = {exact_rank})."
        )
        rank_cls = "class: calibrated, equal to the exact rank."
    rows.append(
        _row(
            f"{info.run_id}-RANK",
            ["NUM-022"],
            f"rank reported by {_describe(info)}, {_lsq_options(info)}",
            run.rank,
            "columns",
            source=rank_src,
            tolerance={"abs": 0},
            rationale=CALIBRATED_RATIONALE,
            notes=rank_cls + dd_caveat(p.family, info.precision),
        )
    )
    n = p.n
    if run.rank >= 1:
        with mp.workprec(WORK):
            ratio = mpf(run.cond_estimate) / mpf(run.kappa1_r)
            hi = 2 * n * gamma(n, info.precision)
            if not (mpf(1) / 10 <= ratio <= 1 + hi):
                msg = f"{info.run_id}: model estimator ratio {short(ratio, 8)} outside the target"
                raise VectorError(msg)
            rows.append(
                _row(
                    f"{info.run_id}-COND",
                    ["NUM-022"],
                    f"q = kappa_hat_1/kappa_1(R_s) - 1 for {_describe(info)}: kappa_hat_1 the "
                    "reported cond_estimate, kappa_1(R_s) the exact 1-norm condition number of "
                    "the computed leading rank x rank triangular factor; the test passes when "
                    "-0.9 <= q <= tolerance.abs, the target interval [1/10, 1 + 2n gamma_n] of "
                    "ADR-0011",
                    0.0,
                    "dimensionless",
                    source=(
                        f"Engineering target [1/10, 1 + 2n gamma_n], n = {n}, 2n gamma_n = "
                        f"{short(hi)} ({U_TEXT[info.precision]}); the model's ratio is "
                        f"{short(ratio, 8)} ({ctx.model_ref})."
                    ),
                    tolerance={"abs": up(hi)},
                    rationale=ENGINEERING_RATIONALE,
                    notes=(
                        "class: engineering target (Hager's estimate is a lower bound in exact "
                        "arithmetic; the upper end allows for its rounding). Evaluating "
                        "kappa_1(R_s) needs the computed factor: an export as for -BWD, or a "
                        "higher-precision evaluation, is the business of ROADMAP "
                        f"{SUBSTEP[p.family]}."
                    ),
                )
            )
    if info.precision == "F64" and run.ops_formula:
        bound = model.ops_bound(run.rows_used, n, run.ops_formula)
        if run.ops > bound:
            msg = f"{info.run_id}: model count {run.ops} above its bound"
            raise VectorError(msg)
        rows.append(
            _row(
                f"{info.run_id}-OPS",
                ["NUM-021"],
                f"floating-point operations (+, -, x, /, sqrt, multiplications by a power of two "
                f"included) counted by the test-only counting backend wrapping f64 for "
                f"{_describe(info)}, {_lsq_options(info)}; the test passes when operations <= "
                "tolerance.abs (one-sided)",
                0,
                "operations",
                source=(
                    "Engineering target 1.25 F + 64(m + n^2) with F = "
                    f"{float(run.ops_formula):.6g} "
                    f"(the formula of ADR-0011 Evidence, m = {run.rows_used}, n = {n}), floored: "
                    f"{math.floor(bound)}; the model counts {run.ops} ({ctx.model_ref})."
                ),
                tolerance={"abs": math.floor(bound)},
                rationale=ENGINEERING_RATIONALE,
                notes="class: engineering target (operation counts, ADR-0011 Error model).",
            )
        )
    if run.rank < n:
        return rows
    with mp.workprec(WORK):  # the scalars are read at the working precision, not the ambient one
        u = lsq_units(info, table)
        if u is None:
            msg = f"{info.run_id}: full rank but no reference in the table"
            raise VectorError(msg)
        rows += _accuracy_rows(info, run, u, table, ctx)
    return rows


def _accuracy_rows(info: RunInfo, run: Any, u: Units, table: Table, ctx: Context) -> list[Row]:  # noqa: ANN401 - a model run
    p = info.problem
    rows: list[Row] = []
    gls = info.covariance
    eng = gls  # the GLS units are first order (eps_W)
    cls_proved = (
        "class: engineering target (eps_W is first order; the eps_T part is proved)."
        if eng
        else "class: proved bound, rigorous (Theorem A7 of ADR-0011 Appendix A)."
    )
    if info.rows_used <= LARGE_M:
        g = gamma(u.n_t, info.precision)
        bwd = g + u.eps_w
        unit_text = (
            f"gamma_(N_T) + eps_W = eps_G/sqrt(n) = {short(bwd)} (gamma_(N_T) = {short(g)})"
            if gls
            else f"gamma_(N_T) = {short(g)}"
        )
        rows.append(
            _row(
                f"{info.run_id}-BWD",
                ["NUM-021"],
                "eta_F(x_hat_s)/||[A_s, b]||_F for "
                f"{_describe(info)}, {_lsq_options(info)}: x_hat_s = D^-1 x_hat the returned "
                "solution scaled by the oracle's power-of-two D, eta_F the normwise backward error "
                "of Walden, Karlson & Sun 1995 (theta = 1) for the "
                + ("exact whitened" if gls else "exactly weighted, equilibrated")
                + " problem (A_s, b); evaluated by the generator from the exported x_hat "
                "(vectors_gen.lsq_vectors.bwd_export_findings)",
                0.0,
                "dimensionless (relative to ||[A_s, b]||_F)",
                source=(
                    f"Bound 1 unit of {unit_text}; {_eps_text(info, u)}. Theorem A7 exhibits a "
                    "perturbation with ||[dA, db]||_F <= gamma_(N_T) ||[A_s, b]||_F"
                    + ("; the whitening adds eps_W per column (first order)." if gls else ".")
                ),
                tolerance={"abs": up(bwd)},
                rationale=ENGINEERING_RATIONALE if eng else PROVED_RATIONALE,
                notes=cls_proved
                + " The exported x_hat is evaluated once the Rust exists (ROADMAP "
                + f"{SUBSTEP[p.family]}); the model's own ratio is in `vectors_gen lsq-model`.",
                citation=ADR_CITATION
                + "; Walden, B., Karlson, R. & Sun, J. 1995, Optimal backward perturbation bounds "
                "for the linear least squares problem, Numer. Linear Algebra Appl. 2(3), 271-286, "
                "doi:10.1002/nla.1680020308; "
                + HIGHAM
                + ", section 20.7 (to be verified against the 2nd edition)",
            )
        )
    if u.kappa2 * u.eps >= 1:
        return rows
    w_x = forward_unit(u)
    eps_name = "eps_G" if gls else "eps_T"
    wedin = (
        f"Wedin's bound W_x = k e/(1 - k e) (2 + (k + 1) ||r||/(||A_s|| ||x_s||)) with k = "
        f"kappa_2(A_s), e = {eps_name}: W_x = {short(w_x)}; {_eps_text(info, u)}; "
        f"{_scalars_text(u)}"
    )
    rows.append(
        _row(
            f"{info.run_id}-FWD",
            ["NUM-021"],
            f"||D^-1(x_hat - x)||_2/||D^-1 x||_2 for {_describe(info)}, {_lsq_options(info)}: "
            "x the exact solution of the rounded data (the table's x), D the oracle's "
            "power-of-two scaling",
            0.0,
            "dimensionless (relative, 2-norm of the scaled solution)",
            source=f"Bound 1 unit of {wedin}. Registered because kappa_2(A_s) {eps_name} = "
            f"{short(u.kappa2 * u.eps)} < 1.",
            tolerance={"abs": up(w_x)},
            rationale=ENGINEERING_RATIONALE if eng else PROVED_RATIONALE,
            notes=(
                cls_proved
                if eng
                else "class: proved bound, rigorous (Theorem A7 with Wedin's theorem as cited)."
            ),
            citation=ADR_CITATION + "; " + HIGHAM + ", Thm 20.1 (to be verified)",
        )
    )
    u_r = residual_unit(u, info.precision)
    rows.append(
        _row(
            f"{info.run_id}-RES",
            ["NUM-021"],
            f"||r_hat - r||_2 for {_describe(info)}, {_lsq_options(info)}: r_hat "
            + (
                "the returned whitened residual"
                if gls
                else "sqrt(w_i) times the returned raw residual of each row used (formed exactly)"
                if info.weighted
                else "the returned raw residual"
            )
            + ", r the exact one of the rounded data (the table's r)",
            0.0,
            "absolute (units of b"
            + (", whitened" if gls else ", weighted" if info.weighted else "")
            + ")",
            source=(
                f"Bound 1 unit of U_r = (2 + 2k) {eps_name if not gls else '(eps_T + eps_W)'} "
                f"||b|| + {eps_name} ||A_s|| X + gamma_(n+1)(||b|| + sqrt(n) ||A_s|| X) = "
                f"{short(u_r)}, X = (1 + W_x) ||x_s||_2 an upper bound on ||x_hat_s||_2 by the "
                f"-FWD bound (W_x = {short(w_x)}); {eps_name}, kappa_2(A_s) and the norms as in "
                "the -FWD row."
            ),
            tolerance={"abs": up(u_r)},
            rationale=ENGINEERING_RATIONALE if eng else PROVED_RATIONALE,
            notes=(
                cls_proved
                if eng
                else "class: proved bound, rigorous (Theorem A7 with Wedin's theorem as cited)."
            )
            + " ADR-0011 writes U_r with ||x_hat_s||; X replaces it by its upper bound so that the "
            "unit is fixed before the run.",
        )
    )
    w_c = cov_unit(u)
    if not (p.family == "TRENDHARM" and p.m > INPUT_LIMIT_M) and (
        p.n * cov_reference_floor(p, table) <= w_c / 100
    ):
        rows.append(
            _row(
                f"{info.run_id}-COV",
                ["NUM-023"],
                f"||D^-1(C_hat - C)D^-1||_2/||D^-1 C D^-1||_2 for {_describe(info)}, "
                f"{_lsq_options(info)}: C_hat the returned unscaled covariance, C = (A^T W A)^-1 "
                "of the rounded data (the table's C)",
                0.0,
                "dimensionless (relative, 2-norm)",
                source=(
                    f"Bound 1 unit of W_C = (2 kappa_2^2 + 2n kappa_2^2) {eps_name} = "
                    f"{short(w_c)}; {eps_name} and kappa_2(A_s) as in the -FWD row."
                ),
                tolerance={"abs": up(w_c)},
                rationale=ENGINEERING_RATIONALE,
                notes="class: engineering target (first order, ADR-0011 E1). Registered on the "
                f"rows where -FWD is (kappa_2(A_s) {eps_name} < 1) and the table resolves C_s "
                "(vectors_gen.lsq_vectors.cov_reference_floor).",
            )
        )
    if p.family == "NIST":
        rows += _nist_rows(info, u, table, ctx)
    return rows


def cov_reference_floor(p: TableProblem, table: Table) -> Num:
    """Return a bound on the relative resolution of the table's C in scaled coordinates.

    The 7.1 generator writes an entry of C as 0 when every route puts it below 1e-45 of the
    largest |C_ij| (original coordinates). With C_s = D^-1 C D^-1, D = diag(2^-e_j), such an entry
    is known to 1e-45 max|C_ij| 2^(e_i + e_j) <= 1e-45 2^(2(e_max - e_min)) max|C_s,ij|, so this
    returns 1e-45 2^(2(e_max - e_min)) (from the table's e alone); the -COV row is registered
    only when n times it is at most 1 % of W_C (it excludes the GRADED column-scaled rows, whose
    exponents span -45..39).
    """
    exps = [int(table.get(p.name, "e", "", str(j))) for j in range(p.n)]
    return mpf(10) ** -45 * mpf(2) ** (2 * (max(exps) - min(exps)))


def _sigma_units(info: RunInfo, u: Units, table: Table) -> tuple[list[Num], Num, Num]:
    """(U_sigma,j per j, U_s, s_up) of ADR-0011 for a NIST problem."""
    p = info.problem
    m, n = p.m, p.n
    dof = m - n
    s = num(table.get(p.name, "residual_sd"))
    u_r = residual_unit(u, info.precision)
    g = gamma(m + 2, info.precision)
    s_up = (s + u_r / mp.sqrt(dof)) / (1 - g)
    u_s = u_r / mp.sqrt(dof) + g * s_up
    w_c = cov_unit(u)
    c_s_norm = (u.kappa2 / u.norm_as) ** 2
    out = []
    for j in range(n):
        cjj = num(table.get(p.name, "C", str(j), str(j)))
        e = int(table.get(p.name, "e", "", str(j)))
        csjj = cjj * mpf(2) ** (2 * e)
        out.append(mp.sqrt(cjj) * (u_s + s_up * w_c * c_s_norm / (2 * csjj)))
    return out, u_s, s_up


def _nist_rows(info: RunInfo, u: Units, table: Table, ctx: Context) -> list[Row]:
    p = info.problem
    rows: list[Row] = []
    usig, u_s, s_up = _sigma_units(info, u, table)
    w_x = forward_unit(u)
    for j in range(p.n):
        rows.append(
            _row(
                f"{info.run_id}-SIGMA-J{j}",
                ["NUM-023"],
                f"|sigma_hat_j - sigma_j| for j = {j} (0-based), sigma_hat_j = sqrt(s_hat^2 "
                f"C_hat_jj) from the returned residual variance and covariance of "
                f"{_describe(info)}, {_lsq_options(info)}; sigma_j = s sqrt(C_jj) of the rounded "
                "data (the table's sd); with the other -SIGMA rows of this run, ADR-0011's max_j "
                "|sigma_hat_j - sigma_j|/U_sigma,j <= 1",
                0.0,
                "absolute (units of the coefficient's standard deviation)",
                source=(
                    f"Bound 1 unit of U_sigma,j = sqrt(C_jj) (U_s + s_hat W_C ||C_s||/(2 C_s,jj)) "
                    f"= {short(usig[j])}, U_s = U_r/sqrt(dof) + gamma_(m+2) s_hat = {short(u_s)}, "
                    f"with s_hat bounded by (s + U_r/sqrt(dof))/(1 - gamma_(m+2)) = "
                    f"{short(s_up)}, dof = {p.m - p.n}, ||C_s|| = (kappa_2/||A_s||)^2; "
                    "the other quantities as in the -FWD and -RES rows."
                ),
                tolerance={"abs": up(usig[j])},
                rationale=ENGINEERING_RATIONALE,
                notes="class: engineering target (first order: built on W_C and a "
                "linearisation of sqrt(C_jj), ADR-0011). One row per j in place of the max over "
                "j, so that each U_sigma,j is written out; s_hat in the unit is replaced by its "
                "upper bound so that the unit is fixed before the run.",
            )
        )
    if info.precision != "DD":
        return rows
    label = f"{p.name.rsplit('-', 1)[0]}-EXACT"
    for j in range(p.n):
        rows += _cert_rows(info, label, j, w_x, u, usig[j], table)
    cert = table.get(label, "cert_residual_sd")
    delta = abs(num(table.get(p.name, "delta_residual_sd")))
    tol = 5 * mpf(10) ** -15 * abs(num(cert)) + u_s + delta
    rows.append(
        _cert_row(
            info,
            f"{info.run_id}-CERT-RSD",
            "residual standard deviation s_hat = sqrt(residual_variance)",
            cert,
            tol,
            f"U_s = {short(u_s)} (as in the -SIGMA rows), Delta = |s_rounded - s_exact| = "
            f"{short(delta)} (the table's delta_residual_sd)",
        )
    )
    return rows


def _cert_rows(  # noqa: PLR0913, PLR0917 - the parts of the tolerance
    info: RunInfo, label: str, j: int, w_x: Num, u: Units, usig: Num, table: Table
) -> list[Row]:
    p = info.problem
    e = int(table.get(p.name, "e", "", str(j)))
    u_x = w_x * u.norm_xs * mpf(2) ** -e
    cert_x = table.get(label, "cert_estimate", "", str(j))
    dx = abs(num(table.get(p.name, "delta_x", "", str(j))))
    cert_sd = table.get(label, "cert_sd", "", str(j))
    dsd = abs(num(table.get(p.name, "delta_sd", "", str(j))))
    five = 5 * mpf(10) ** -15
    return [
        _cert_row(
            info,
            f"{info.run_id}-CERT-EST-J{j}",
            f"estimate x_hat_j, j = {j} (0-based)",
            cert_x,
            five * abs(num(cert_x)) + u_x + dx,
            f"U_v = W_x ||x_s||_2 2^-e_j = {short(u_x)} (W_x = {short(w_x)}, e_j = {e}), "
            f"Delta = |x_rounded - x_exact| = {short(dx)} (the table's delta_x)",
        ),
        _cert_row(
            info,
            f"{info.run_id}-CERT-SD-J{j}",
            f"standard deviation sigma_hat_j = sqrt(s_hat^2 C_hat_jj), j = {j} (0-based)",
            cert_sd,
            five * abs(num(cert_sd)) + usig + dsd,
            f"U_v = U_sigma,j = {short(usig)} (as the -SIGMA row), Delta = |sd_rounded - "
            f"sd_exact| = {short(dsd)} (the table's delta_sd)",
        ),
    ]


def _cert_row(  # noqa: PLR0913, PLR0917 - the fields of a certificate row
    info: RunInfo, vid: str, what: str, cert: str, tol: Num, parts: str
) -> Row:
    zero = num(cert) == 0
    first = "0, the certified value being 0" if zero else "half a unit in the 15th digit"
    return _row(
        vid,
        ["NUM-021", "NUM-023"] if "EST" in vid else ["NUM-023"],
        f"{what} returned by {_describe(info)}, {_lsq_options(info)}, compared with NIST's "
        "certified value (the exact decimal data)",
        cert,
        "as the certified value",
        source=(
            f"NIST StRD certified value {cert} (15 significant digits, computed by NIST in "
            "500-digit arithmetic; the table's cert_* row). Tolerance 5e-15 |v_NIST| + U_v + "
            f"Delta_v of ADR-0011 (the first term {first}): "
            f"{parts}."
        ),
        tolerance={"abs": up(tol)},
        rationale=ENGINEERING_RATIONALE,
        notes="class: published-derived (NIST's certified value; the tolerance adds the "
        "double-double unit of the row and the generator's data-rounding shift). The certificate "
        "rows are registered in double-double only (ADR-0011: no f64 row reproduces NIST's "
        "digits).",
        kind="measured",
        citation=NIST_CITATION + "; " + ADR_CITATION,
    )


# ------------------------------------------------------------------------- Cholesky
def chol_rows(info: RunInfo, run: Any, problem: Any, table: Table, ctx: Context) -> list[Row]:  # noqa: ANN401
    """Return the rows of one Cholesky run (``run`` a ``lsq_model.CholeskyRun``)."""
    p = info.problem
    n = p.n
    exact = ""
    if "THM107" in p.name:
        if run.status != "Factored":
            msg = f"{info.run_id}: Theorem 10.7 says Factored, the model says {run.status}"
            raise VectorError(msg)
        lam = num(table.get(p.name, "lambda_min_H"))
        g = gamma(n + 1, info.precision)
        exact = (
            f"proved: Theorem 10.7 ({HIGHAM}, after Demmel 1989; to be verified) gives Factored, "
            f"lambda_min(D^-1 A D^-1) = {short(lam, 6)} > n gamma_(n+1)/(1 - gamma_(n+1)) = "
            f"{short(n * g / (1 - g), 6)}"
        )
    breakdown = table.column(p.name, "breakdown")
    if breakdown:
        col = int(breakdown[("", "0")])
        if run.column != col:
            msg = f"{info.run_id}: model column {run.column} != exact breakdown column {col}"
            raise VectorError(msg)
        exact = f"exact: the rational LDL^T breaks down at column {col} (the table's breakdown)"
    rows = [_status_row(info, run.status, ctx, exact=exact)]
    rows.append(
        _row(
            f"{info.run_id}-COLUMN",
            ["NUM-024"],
            f"column reported by {_describe(info)} (1-based breakdown column; 0 when factored)",
            run.column,
            "column",
            source=(f"{exact[0].upper()}{exact[1:]}." if exact.startswith("exact") else
                    f"Calibrated on the model {ctx.model_ref}: column {run.column}."),
            tolerance={"abs": 0},
            rationale=EXACT_RATIONALE if exact.startswith("exact") else CALIBRATED_RATIONALE,
            notes=("class: exact (rational arithmetic); the model agrees." if exact.startswith(
                "exact") else "class: calibrated." + dd_caveat(p.family, info.precision)),
        )
    )  # fmt: skip
    if run.status != "Factored":
        return rows
    with mp.workprec(WORK):
        kappa1 = num(table.get(p.name, "kappa1"))
        ratio = mpf(run.cond_estimate) / kappa1
        hi = 2 * n * gamma(n, info.precision) * kappa1
        if not (mpf(1) / 10 <= ratio <= 1 + hi):
            msg = f"{info.run_id}: model estimator ratio {short(ratio, 8)} outside the target"
            raise VectorError(msg)
        g1, g3 = gamma(n + 1, info.precision), gamma(3 * n + 1, info.precision)
    desc = _describe(info)
    rows += [
        _row(
            f"{info.run_id}-CHOL-BWD",
            ["NUM-024"],
            f"max over i, j of |R_hat^T R_hat - A|_ij/(|R_hat^T||R_hat|)_ij for the factor R_hat "
            f"returned by {desc}, evaluated exactly",
            0.0,
            "dimensionless (componentwise relative)",
            source=f"Bound 1 unit of gamma_(n+1) = {short(g1)} (Theorem 10.3: |R_hat^T R_hat - A| "
            f"<= gamma_(n+1) |R_hat^T||R_hat|), n = {n}, {U_TEXT[info.precision]}.",
            tolerance={"abs": up(g1)},
            rationale=PROVED_RATIONALE,
            notes="class: proved bound (Higham 2002 Thm 10.3, cited; to be verified against the "
            "2nd edition).",
            citation=ADR_CITATION + "; " + HIGHAM + ", Thm 10.3",
        ),
        _row(
            f"{info.run_id}-CHOL-SOLVE",
            ["NUM-024"],
            f"max over i of |b - A x_hat|_i/(|R_hat^T||R_hat||x_hat|)_i for x_hat from "
            f"cholesky_solve with the factor of {desc} and the table's b, evaluated exactly",
            0.0,
            "dimensionless (componentwise relative)",
            source=f"Bound 1 unit of gamma_(3n+1) = {short(g3)} (Theorem 10.4: (A + dA) x_hat = b, "
            f"|dA| <= gamma_(3n+1) |R_hat^T||R_hat|), n = {n}, {U_TEXT[info.precision]}.",
            tolerance={"abs": up(g3)},
            rationale=PROVED_RATIONALE,
            notes="class: proved bound (Higham 2002 Thm 10.4, cited; to be verified against the "
            "2nd edition).",
            citation=ADR_CITATION + "; " + HIGHAM + ", Thm 10.4",
        ),
        _row(
            f"{info.run_id}-COND",
            ["NUM-024"],
            f"q = kappa_hat_1(A)/kappa_1(A) - 1 for {desc}: kappa_hat_1 the reported "
            "cond_estimate (Hager-Higham with solves by R_hat), kappa_1(A) the exact 1-norm "
            "condition number (the table's kappa1); the test passes when -0.9 <= q <= "
            "tolerance.abs, the target interval [1/10, 1 + 2n gamma_n kappa_1(A)]",
            0.0,
            "dimensionless",
            source=f"Engineering target [1/10, 1 + 2n gamma_n kappa_1(A)], n = {n}, kappa_1(A) = "
            f"{short(kappa1, 6)}, 2n gamma_n kappa_1(A) = {short(hi)}; the model's ratio is "
            f"{short(ratio, 8)} ({ctx.model_ref}).",
            tolerance={"abs": up(hi)},
            rationale=ENGINEERING_RATIONALE,
            notes="class: engineering target, decided in ROADMAP 7.2 (ADR-0011 fixes the target "
            "of the least-squares -COND rows only; NUM-024 asks for Cholesky -COND rows). The "
            "upper end of the least-squares rows, 1 + 2n gamma_n, is scaled by kappa_1(A) because "
            "the estimate is formed from two triangular solves with the computed factor, whose "
            "rounding moves it by about kappa_1(A) u relative; the model's ratio exceeds 1 + 2n "
            "gamma_n on the double-double SPD kappa = 1e24 row (by 1.4e-9) and stays inside the "
            "scaled target on every row.",
        ),
    ]
    return rows


def _full_matrix(a: Sequence[Any], n: int) -> list[Any]:
    """Return the symmetric matrix from its upper triangle (column-major), as read."""
    return [a[max(i, j) * n + min(i, j)] for j in range(n) for i in range(n)]


# ---------------------------------------------------------------------------- eigen
def eig_rows(info: RunInfo, run: Any, table: Table, ctx: Context) -> list[Row]:  # noqa: ANN401
    """Return the rows of one eigen run (``run`` a ``lsq_model.EigenRun``)."""
    p = info.problem
    n = p.n
    desc = _describe(info) + ", eigenvectors requested, default cap of 50 sweeps"
    rows = [_status_row(info, run.status, ctx)]
    rows.append(
        _row(
            f"{info.run_id}-SWEEPS",
            ["NUM-025"],
            f"sweeps reported by {desc}; the test passes when sweeps <= tolerance.abs (one-sided)",
            0,
            "sweeps",
            source=f"Engineering target: the model's count plus 2, {run.sweeps} + 2 "
            f"({ctx.model_ref}; rotations {run.rotations}).",
            tolerance={"abs": run.sweeps + 2},
            rationale=ENGINEERING_RATIONALE,
            notes="class: engineering target (calibrated)." + dd_caveat(p.family, info.precision),
        )
    )
    u_num = q(model.UNIT_ROUNDOFF[info.precision])
    tol_eps = EPSILON[info.precision]
    spd = table.has(p.name, "kappa_A0")
    with mp.workprec(WORK):
        lead = 182 * mp.sqrt(max(2 * n - 4, 0)) + 104
        if spd:
            k0 = num(table.get(p.name, "kappa_A0"))
            b_model = (u_num * run.rotations * lead + n * q(tol_eps)) * 8 * k0
            rel_rationale, rel_notes = PROVED_RATIONALE, ""
            if b_model >= q(EIG_REL_VACUOUS_B):
                pct = "more than 100 %" if b_model >= 1 else f"{int(mp.nint(100 * b_model))} %"
                rel_rationale = _vacuous_text(
                    f"at the model's M = {run.rotations}, B = {short(b_model)}, so 1 unit allows "
                    f"a relative eigenvalue error of up to {short(b_model)}, {pct}",
                    nearly=b_model < 1,
                )
                rel_notes = " " + rel_rationale
            rows.append(
                _row(
                    f"{info.run_id}-EIG-REL",
                    ["NUM-025"],
                    f"max over j of |lambda_hat_j - lambda_j|/lambda_j for {desc}, lambda_j the "
                    "table's eigenvalues (ascending), in units of B = (u M (182 sqrt(2n - 4) + "
                    "104) + n EPSILON) 8 kappa(A_0), M the rotations reported and kappa(A_0) the "
                    "table's kappa_A0",
                    0.0,
                    "units of B (evaluated with the reported M)",
                    source=f"Bound 1 unit of B, {U_TEXT[info.precision]}, EPSILON = "
                    f"{EPS_TEXT[info.precision]}, n = {n} (sqrt(2n - 4) read as 0 for n < 2), "
                    f"kappa(A_0) = {short(k0, 6)}; at the model's M = {run.rotations}, B = "
                    f"{short(b_model)}.",
                    tolerance={"abs": 1.0},
                    rationale=rel_rationale,
                    notes="class: proved bound, first order, with the empirical factor 8 in place "
                    "of max_m kappa(A_m)/kappa(A_0) (Demmel & Veselic 1992, Cor. 3.4; their "
                    "random tests stayed below 1.82, isolated examples near 8)." + rel_notes,
                    citation=ADR_CITATION + "; " + DV + ", Thm 3.2 and Cor. 3.4",
                )
            )
            vectors = table.column(p.name, "vector")
            have = sorted({int(i) for i, _ in vectors})
            if spd and have and n > 1:
                lam = [num(table.get(p.name, "value", str(i))) for i in range(n)]
                # B_i without its M terms, a lower bound on B_i for any reported M.
                vec_floor = min(
                    mp.sqrt(n - 1) * n * q(tol_eps) * 8 * k0
                    / min(abs(lam[k] - lam[i]) / mp.sqrt(lam[i] * lam[k])
                          for k in range(n) if k != i)
                    for i in have
                )  # fmt: skip
                vec_rationale, vec_notes = PROVED_RATIONALE, ""
                if vec_floor >= EIG_VEC_VACUOUS_B:
                    vec_rationale = _vacuous_text(
                        "the row cannot fail: ||+-v_hat_i - v_i||_2 <= 2 always for unit vectors, "
                        f"while every B_i is at least {short(vec_floor)} for any M, from its term "
                        "(n - 1)^(1/2) n EPSILON 8 kappa(A_0)/relgap_i alone"
                    )
                    vec_notes = " " + vec_rationale
                rows.append(
                    _row(
                        f"{info.run_id}-EIG-VEC",
                        ["NUM-025"],
                        f"max over the eigenvalues i with a reference vector in the table "
                        f"({len(have)} of {n}) of min over the sign of ||+-v_hat_i - "
                        f"v_i||_2/B_i for {desc}, B_i = ((n - 1)^(1/2) (n EPSILON + M (182 "
                        "sqrt(2n - 4) + 104) u) 8 kappa(A_0))/relgap_i + 46 M u, relgap_i = "
                        "min over k != i of |lambda_k - lambda_i|/sqrt(lambda_i lambda_k) from the "
                        "table's eigenvalues, M the rotations reported",
                        0.0,
                        "units of B_i (evaluated with the reported M)",
                        source=f"Bound 1 unit of B_i (Demmel & Veselic 1992, Thm 3.11, with 8 "
                        f"kappa(A_0) for max_m kappa(A_m)); {U_TEXT[info.precision]}, n = {n}, "
                        f"kappa(A_0) = {short(k0, 6)}.",
                        tolerance={"abs": 1.0},
                        rationale=vec_rationale,
                        notes="class: proved bound, first order, with the empirical factor 8. The "
                        "relative gap is written as in the theorem as quoted by ADR-0011; its "
                        "exact form is to be verified against the paper, like the theorem "
                        "numbers. Only eigenvalues separated by more than 1e-20 of the largest "
                        "have a reference vector (tools/vectors_gen/lsq_reference.py)." + vec_notes,
                        citation=ADR_CITATION + "; " + DV + ", Thm 3.11",
                    )
                )
        if run.sweeps == 0:
            return rows
    sn = f"S n u with S the sweeps reported, n = {n}, {U_TEXT[info.precision]}"
    for suffix, what, unit in (
        ("ABS", "max over j of |lambda_hat_j - lambda_j|", f"S n u ||H||_2 ({sn}, ||H||_2 the "
         "table's norm2)"),
        ("ORTH", "||V_hat^T V_hat - I||_2", sn),
        ("RESID", "||H V_hat - V_hat Lambda_hat||_2", f"S n u ||H||_2 ({sn}, ||H||_2 the table's "
         "norm2)"),
    ):  # fmt: skip
        rows.append(
            _row(
                f"{info.run_id}-EIG-{suffix}",
                ["NUM-025"],
                f"{what} for {desc}, in units of {unit}",
                0.0,
                "units of the stated bound (evaluated with the reported S)",
                source=f"Engineering target: at most 1 unit ({unit}); Jacobi is backward stable "
                "with absolute errors p(n) u ||H||_2 for an unspecified slowly growing p "
                "(Demmel & Veselic 1992, Section 1).",
                tolerance={"abs": 1.0},
                rationale=ENGINEERING_RATIONALE,
                notes="class: engineering target (ADR-0011, G1, any symmetric H).",
                citation=ADR_CITATION + "; " + DV + ", Section 1",
            )
        )
    return rows


# ------------------------------------------------------------------------ dispatch
def run_rows(reg: Any, run: Any, tables: Mapping[str, Table], ctx: Context) -> list[Row]:  # noqa: ANN401
    """Every row of one registered run (``reg`` a :class:`vectors_gen.lsq_tables.Registered`)."""
    family = reg.problem.family
    table = tables[FAMILY_TABLE[family]]
    info = run_info(reg, table)
    if run.underflows or run.overflows:
        msg = f"{info.run_id}: the model saw an underflow or overflow"
        raise VectorError(msg)
    if family == "CHOL":
        return chol_rows(info, run, reg.problem, table, ctx)
    if family == "EIG":
        return eig_rows(info, run, table, ctx)
    return lsq_rows(info, run, table, ctx)


def pin_rows(committed: Mapping[str, str], ctx: Context) -> list[Row]:
    """Return the pins of the committed tables (file hash and rows) and of the full tables."""
    rows: list[Row] = []
    for name in sorted(committed):
        text = committed[name]
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        full_rows, full_sha = full_pin(text)
        subset = SUBSET_FULL_RE.search(text) is not None
        tag = name.removeprefix("lsq_").upper()
        command = f"cd tools && uv run python -m vectors_gen generate {name}"
        engine = {
            "name": "mpmath",
            "version": "1.4.1",
            "settings": "256-bit working precision, 384-bit check, normal equations at 768 bits, "
            "45 significant digits; no sampling of inputs (fixed constructions, seed 20261207)",
        }
        what = "the committed subset (ADR-0011 Evidence option (c))" if subset else "the table"
        rows.append(
            {
                **_row(
                    f"LSQ-GOLDEN-{tag}-ROWS",
                    ["TST-006", "NUM-021"],
                    f"number of data rows of tests/vectors/golden/{name}.csv, {what}; the file's "
                    "SHA-256 is in source",
                    data_rows(text),
                    "rows",
                    source=(
                        f"tests/vectors/golden/{name}.csv sha256:{sha}. Generated by "
                        f"tools/vectors_gen (ROADMAP 7.1, merged earlier; generated_by) with: "
                        f"{command}"
                        + (
                            " --out <full table>, then cd tools && uv run python -m vectors_gen "
                            f"lsq-subset <full table> --out ../tests/vectors/golden/{name}.csv "
                            "(vectors_gen.lsq_vectors.keep_row)"
                            if subset
                            else f" --out ../tests/vectors/golden/{name}.csv"
                        )
                        + ". Reproduced by `vectors_gen lsq-verify` (CI) and, for the problems "
                        "with m <= 128, by the pytest pin check." + PIN_PROVENANCE.get(name, "")
                    ),
                    tolerance={"abs": 0},
                    rationale="Exact: the row count of the committed file. Any change of the "
                    "file changes its SHA-256 and goes through the golden-change route (TST-003, "
                    "TST-006).",
                    notes="class: exact (a file pin).",
                    kind="computed-reference",
                    citation="mpmath 1.4.1 (BSD-3-Clause), https://mpmath.org/; " + ADR_CITATION,
                ),
                "generated_by": ctx.generated_by[name],
                "engine": engine,
            }
        )
        if subset:
            rows.append(
                {
                    **_row(
                        f"LSQ-GOLDEN-{tag}-FULL-ROWS",
                        ["TST-006", "NUM-021"],
                        f"number of data rows of the full table {name} (not committed; "
                        "regenerated by the CI job `lsq generator`), whose content SHA-256 (the "
                        "table without its generator_source_sha256 line) is in source",
                        full_rows,
                        "rows",
                        source=(
                            f"Full table {name}, content-sha256 {full_sha}. Generated by "
                            f"tools/vectors_gen with: {command}. `vectors_gen lsq-verify` "
                            "regenerates it byte for byte, compares its row count and content "
                            "hash with this row and checks that the committed subset is exactly "
                            "its rows kept by vectors_gen.lsq_vectors.keep_row."
                        ),
                        tolerance={"abs": 0},
                        rationale="Exact: the row count of the full table; a change of the full "
                        "table goes through the golden-change route (TST-003, TST-006).",
                        notes="class: exact (a pin of a regenerated table).",
                        kind="computed-reference",
                        citation="mpmath 1.4.1 (BSD-3-Clause), https://mpmath.org/; "
                        + ADR_CITATION,
                    ),
                    "generated_by": ctx.generated_by[name],
                    "engine": engine,
                }
            )
    return rows


def trendharm_rows() -> list[Row]:
    """Return the TRENDHARM frequencies, which the Rust test needs to form the design."""
    rows = []
    for k, (text, nu) in enumerate(zip(probs.TRENDHARM_NU, probs.trendharm_nu(), strict=True)):
        rows.append(
            _row(
                f"LSQ-TRENDHARM-NU-{k + 1:02d}",
                ["NUM-021"],
                f"frequency nu_{k + 1} of the TRENDHARM design (binary64; columns 2k + 2 and "
                "2k + 3, 0-based, of the design hold RN(sin nu_k t_j) and RN(cos nu_k t_j), the "
                "first three 1, t_j and RN(t_j^2), t_j = RN((2j - (m - 1))/(m - 1)))",
                nu,
                "radians per unit t",
                source=f"Defined in tools/vectors_gen/lsq_problems.py (TRENDHARM_NU entry "
                f"{text!r}; a product a*b is RN(a b)); the value printed is the shortest decimal "
                "that reads back as that binary64 number.",
                tolerance={"abs": 0},
                rationale="Exact: an input of the test problem, read as binary64.",
                notes="class: exact (definition). The design is not tabulated (ADR-0011, "
                "TRENDHARM): the Rust test forms it with the leading word of the double-double "
                "sin and cos, which the generator checked gives the same binary64 numbers.",
            )
        )
    return rows


BEHAVIOUR: tuple[tuple[str, Sequence[str], str, str], ...] = (
    ("NONFINITE-LSQ", ["NUM-022", "API-005"],
     "solve_least_squares runs (f64 and double-double) with one entry replaced in turn by NaN, "
     "+inf and -inf: A[0, 0] and A[m-1, n-1] and b[0] of WELL-20X5-K1E1-R1E-3, w[0] of "
     "GRADED-20X5-K1E4-ROWS-SORTED, and V[0, 0] and V[0, 1] (with V[1, 0]) of GLS-RHO0.5",
     "status NonFiniteInput, rank 0, x and every requested output NaN"),
    ("NONFINITE-CHOL", ["NUM-024", "API-005"],
     "cholesky runs (f64 and double-double) on CHOL-PASCAL-N4 with a[0, 0], then a[0, 3], "
     "replaced in turn by NaN, +inf and -inf, and cholesky_solve runs with the factor of "
     "CHOL-PASCAL-N4 and b[0] = NaN or +-inf",
     "cholesky: status NonFiniteInput; cholesky_solve: status NonFiniteInput with b untouched"),
    ("NONFINITE-EIG", ["NUM-025", "API-005"],
     "symmetric_eigen runs (f64 and double-double) on EIG-N2 with h[0, 0], then h[0, 1], "
     "replaced in turn by NaN, +inf and -inf",
     "status NonFiniteInput"),
    ("ZERO-DIMENSION", ["NUM-022", "API-005"],
     "runs (f64 and double-double) of solve_least_squares with m = 0 or n = 0, of cholesky and "
     "cholesky_solve with n = 0 and of symmetric_eigen with n = 0",
     "status InvalidInput (rank 0 and outputs NaN for solve_least_squares)"),
    ("WRONG-LENGTH", ["NUM-022", "API-005"],
     "runs (f64 and double-double) on WELL-20X5-K1E1-R1E-3 (diagonal weights of 1 and a V of "
     "the identity for the weight slices) with exactly one slice one element short of its "
     "required length in turn: a (m n), b (m), the weights (m), V (m^2), x (n), pivots (n), "
     "residuals (m), whitened residuals (m), covariance (n^2); and cholesky with a.len() = n^2 "
     "- 1, cholesky_solve with r.len() = n^2 - 1 or b.len() = n - 1, symmetric_eigen with "
     "a.len() = n^2 - 1 or values.len() = n - 1",
     "status InvalidInput, no panic"),
    ("NEGATIVE-WEIGHT", ["NUM-022", "API-005"],
     "solve_least_squares runs (f64 and double-double) on GRADED-20X5-K1E4-ROWS-SORTED with w[0] "
     "replaced by -1, then by the negative number of least magnitude",
     "status InvalidInput, rank 0, outputs NaN"),
    ("WORKSPACE-SHORT", ["NUM-022", "NUM-024", "API-005"],
     "runs (f64 and double-double) of solve_least_squares on WELL-20X5-K1E1-R1E-3 (without "
     "weights, with diagonal weights and with V) with the real workspace, then the index "
     "workspace, one element shorter than lsq_workspace_len, and of cholesky on CHOL-PASCAL-N4 "
     "with work.len() = cholesky_work_len(n) - 1",
     "status WorkspaceTooSmall (cholesky: a untouched)"),
    ("ZERO-DESIGN", ["NUM-022", "API-005"],
     "solve_least_squares runs (f64 and double-double) with A = 0 (20 x 5) and the b of "
     "WELL-20X5-K1E1-R1E-3",
     "status RankDeficient, rank 0, x = 0 (every column set aside), residuals equal to b, "
     "covariance NaN"),
    ("SQUARE", ["NUM-022", "NUM-023", "API-005"],
     "solve_least_squares runs (f64 and double-double) on KAHAN-N30 (m = n = 30)",
     "dof 0 and residual_variance NaN (the status and rank are those of the KAHAN rows)"),
    ("WIDE", ["NUM-022", "API-005"],
     "solve_least_squares runs (f64 and double-double) with m = 3 < n = 5: the first three rows "
     "of the A and b of WELL-20X5-K1E1-R1E-3",
     "status RankDeficient with rank at most 3, the set-aside coefficients 0"),
    ("WAMPLER1-DOF", ["NUM-023", "API-005"],
     "solve_least_squares runs (f64 and double-double) on NIST-WAMPLER1 (an exact fit of the "
     "rounded data: the table's reference residual and sd are 0)",
     "rows used 21, rank 6 and dof 15; s^2 is the computed residual variance (not required to be "
     "0: the model gives a tiny positive value), judged by the -RES and -SIGMA rows"),
    ("RANK-TOL", ["NUM-022", "API-005"],
     "solve_least_squares runs (f64 and double-double) on WELL-20X5-K1E1-R1E-3 with rank_tol = "
     "NaN, then -1, then +inf",
     "NaN and -1: rank_tolerance reported equal to the default max(m, n) EPSILON and the "
     "result of the default options; +inf: status RankDeficient, rank 0"),
    ("EIG-TOO-LARGE", ["NUM-025", "API-005"],
     "symmetric_eigen runs (f64 and double-double) on the 65 x 65 identity",
     "status DimensionTooLarge, the slices untouched"),
    ("EIG-SWEEP-CAP", ["NUM-025"],
     "symmetric_eigen runs (f64 and double-double) on EIG-TRIDIAG121-N8 with max_sweeps = 1",
     "status SweepLimit with sweeps 1"),
    ("EIG-DIAGONAL", ["NUM-025"],
     "symmetric_eigen runs (f64 and double-double) on EIG-DIAG-N6",
     "status Converged, rotations 0, sweeps 1, the eigenvalues the diagonal sorted ascending "
     "(bitwise) and the eigenvectors the permuted identity"),
    ("EIG-N1", ["NUM-025"],
     "symmetric_eigen runs (f64 and double-double) on EIG-N1",
     "status Converged, rotations 0, the eigenvalue equal to the input bitwise and the "
     "eigenvector (1)"),
    ("EIG-ZETA-INF", ["NUM-025"],
     "symmetric_eigen runs (f64 and double-double) on H = [[0, 2^-1000], [2^-1000, 2^1000]] "
     "(zeta = 2^1000/(2 2^-1000) overflows to +inf)",
     "status Converged (not Overflow), t = 0 so the eigenvalues are exactly 0 and 2^1000 and the "
     "eigenvectors the identity"),
    ("OVERFLOW-WEIGHTS", ["NUM-022", "API-005"],
     "solve_least_squares runs (f64 and double-double) on WELL-20X5-K1E1-R1E-3 with column 0 of "
     "A multiplied by 2^1000 and every weight 2^100 (sqrt(w_i) a_i0 overflows)",
     "status Overflow, rank 0, outputs NaN"),
    ("OVERFLOW-RSS", ["NUM-022", "API-005"],
     "solve_least_squares runs (f64 and double-double) on WELL-20X5-K1E1-R5E-1 with b "
     "multiplied by 2^520 (||r||_2 about 10^156, so rss = ||r||^2 overflows)",
     "status Overflow, rank 0, outputs NaN"),
    ("OVERFLOW-WHITENING", ["NUM-022", "API-005"],
     "solve_least_squares runs (f64 and double-double) on GLS-RHO0.5 with V multiplied by "
     "2^-600 and A and b by 2^800 (the whitened columns overflow)",
     "status Overflow, rank 0, outputs NaN"),
    ("OVERFLOW-JACOBI", ["NUM-025", "API-005"],
     "symmetric_eigen runs (f64 and double-double) on H = [[2^1023, 2^1023], [2^1023, 2^1023]] "
     "(zeta = 0, t = 1, h_jj + t h_ij = 2^1024 overflows)",
     "status Overflow"),
    ("OVERFLOW-SOLVE", ["NUM-024", "API-005"],
     "cholesky_solve runs (f64 and double-double) with the factor of diag(2^-1022, 1) and b = "
     "(2^600, 1) (y_1 = 2^1111 overflows)",
     "status Overflow, b NaN"),
)  # fmt: skip


def behaviour_rows() -> list[Row]:
    """Return the exact behaviour rows of ADR-0011 (Evidence, Behaviour)."""
    rows = []
    for tag, req, runs, expect in BEHAVIOUR:
        rows.append(
            _row(
                f"LSQ-BEHAV-{tag}-MISMATCHES",
                req,
                f"number of {runs} that do not report: {expect}",
                0,
                "runs",
                source="Specification (ADR-0011: Rank and statuses, Overflow, API, Symmetric "
                "eigen-solver; Evidence, Behaviour).",
                tolerance={"abs": 0},
                rationale=EXACT_RATIONALE,
                notes="class: specification.",
            )
        )
    rows.append(
        _row(
            "LSQ-STATUS-MISMATCHES",
            ["NUM-022", "NUM-024", "NUM-025"],
            "number of registered runs of this file, f64 and double-double, whose status differs "
            "from the status written in its -STATUS row (the sum of the -STATUS rows)",
            0,
            "runs",
            source="Specification (ADR-0011 Evidence, Per row: LSQ-STATUS-MISMATCHES, a count "
            "that must be 0); the statuses are those of the -STATUS rows.",
            tolerance={"abs": 0},
            rationale=EXACT_RATIONALE,
            notes="class: specification over the calibrated and exact -STATUS rows.",
        )
    )
    return rows


# ---------------------------------------------------------------------------- render
HEADER = """\
# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
# Pre-registered acceptance vectors of ferro-fidelity-lsq (L2), the dense least squares, Cholesky
# and symmetric eigen-solver of ADR-0011 (ROADMAP step 7, package D): least squares (NUM-021),
# rank, condition estimate and status (NUM-022), covariance (NUM-023), Cholesky (NUM-024), Jacobi
# (NUM-025) and API behaviour (API-005), in f64 and double-double. Committed in ROADMAP 7.2 BEFORE
# the crate or any implementation exists (TST-002). Generated, never edited by hand:
#   cd tools && uv run python -m vectors_gen lsq-vectors --generated-by <commit> \\
#       [--generated-by <table>=<commit> ...] --tables <directory of the full tables> \\
#       --out ../tests/vectors/least-squares.toml
# from the ROADMAP 7.1 generator's tables (tests/vectors/golden/lsq_*.csv) and calibration model
# (tools/vectors_gen/lsq_model.py); `vectors_gen lsq-verify` (CI job `lsq generator`)
# regenerates it byte for byte from the full tables and every model run.
#
# Conventions. Run ids LSQ-<F64|DD>-<problem>, the problem as in the tables without its precision
# suffix and with "." written "P" (GLS-RHO0.5 -> GLS-RHO0P5). -STATUS: value 0, the status the
# run must report in the quantity. -RANK, -COLUMN,
# -VBREAK-COLUMN: exact integers. Error rows (-BWD, -FWD, -RES, -COV, -SIGMA-J<j>, -CHOL-BWD,
# -CHOL-SOLVE): value 0, tolerance.abs = the bound in the row's unit (rounded up to binary64), the
# unit's formula and inputs in source; the eigen rows (-EIG-*) depend on the rotations or sweeps
# the run reports, so their value is 0 and tolerance.abs = 1 in units of the stated formula.
# -COND: q = ratio - 1 with -0.9 <= q <= tolerance.abs. -OPS, -SWEEPS: value 0, one-sided
# (count <= tolerance.abs); -OPS for the f64 least-squares runs only (ADR-0011 gives the formula F
# for least squares, NUM-021; none for Cholesky or Jacobi). -CERT-*: NIST's certified value,
# tolerance 5e-15|v| + U_v + Delta_v. -FWD, -RES and -COV only where kappa_2(A_s) eps < 1 (eps =
# eps_T, or eps_G with V); -BWD only for m <= 128 and full rank (rank n). The rows of a problem
# whose inputs are not committed (the WELL m = 512 problems not sampled, the residual of
# TRENDHARM m = 12 500) run against the regenerated full tables, in a required status check
# (the `lsq generator` job, required since 2026-12-08; ADR-0011, Evidence).
# The notes give each row's class: proved bound, engineering target, calibrated, exact,
# specification or published-derived. Double-double calibrated rows are provisional until the
# Rust double-double output is compared with them (ADR-0011 Evidence, correction of 2026-12-08).
schema_version = 1
"""


def _toml_value(v: Any) -> str:  # noqa: ANN401 - a TOML scalar or table
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        text = repr(v)
        return text if any(c in text for c in ".en") else text + ".0"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=True)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml_value(x)}" for k, x in v.items()) + " }"
    msg = f"cannot write {v!r} as TOML"
    raise VectorError(msg)


ORDER = (
    "id", "requirement", "quantity", "value", "unit", "kind", "source", "citation", "retrieved",
    "tolerance", "tolerance_rationale", "verified_by", "generated_by", "engine", "notes",
)  # fmt: skip


def render(rows: Sequence[Row]) -> str:
    """Render the vector file."""
    out = [HEADER]
    for row in rows:
        out.append("\n[[vector]]\n")
        for key in ORDER:
            if key in row:
                out.append(f"{key} = {_toml_value(row[key])}\n")
    return "".join(out)


def all_rows(
    runs: Sequence[tuple[Any, Any]], committed: Mapping[str, str], ctx: Context
) -> list[Row]:
    """Every row of the file: pins, per-run rows, TRENDHARM inputs, behaviour and the total."""
    tables = {name: parse_table(text) for name, text in committed.items()}
    rows = pin_rows(committed, ctx)
    for reg, run in runs:
        rows += run_rows(reg, run, tables, ctx)
    return [*rows, *trendharm_rows(), *behaviour_rows()]


PIN_ID_RE = re.compile(r"^LSQ-GOLDEN-(?P<tag>[A-Z]+)-ROWS$")


def committed_generated_by(text: str) -> dict[str, str]:
    """Return each table's generated_by, from the committed file's pins (reused on regeneration)."""
    found: dict[str, str] = {}
    for vector in tomllib.loads(text).get("vector", []):
        m = PIN_ID_RE.match(str(vector.get("id", "")))
        if m is not None and "generated_by" in vector:
            found["lsq_" + m["tag"].lower()] = str(vector["generated_by"])
    if not found:
        msg = "least-squares.toml has no generated_by"
        raise VectorError(msg)
    return found


def generated_by_map(values: Sequence[str], tables: Iterable[str]) -> dict[str, str]:
    """Return each table's generator from the ``--generated-by`` values.

    One ``<generator>`` for every table, and any number of ``<table>=<generator>`` for the tables
    that another commit's generator produced.
    """
    tables = list(tables)
    default = [v for v in values if "=" not in v]
    if len(default) != 1:
        msg = "--generated-by: give exactly one <generator> without a table"
        raise VectorError(msg)
    out = dict.fromkeys(tables, default[0])
    for value in values:
        if "=" in value:
            table, gen = value.split("=", 1)
            if table not in out:
                msg = f"--generated-by: unknown table {table!r}"
                raise VectorError(msg)
            out[table] = gen
    return out


def toml_findings(committed: str, fresh: str) -> list[str]:
    """Compare the committed vector file with a regenerated one, line by line."""
    if committed == fresh:
        return []
    old, new = committed.splitlines(), fresh.splitlines()
    for k, (a, b) in enumerate(zip(old, new, strict=False), start=1):
        if a != b:
            return [f"least-squares.toml:{k}: committed {a!r} != regenerated {b!r}"]
    return [f"least-squares.toml: committed {len(old)} lines, regenerated {len(new)}"]


# ------------------------------------------------------------------ the model's errors
def _ratio(found: list[str], vid: str, value: Num, rows: Mapping[str, Row]) -> None:
    """Record a finding when ``value`` exceeds the tolerance of row ``vid`` (if registered)."""
    if vid in rows and value > mpf(rows[vid]["tolerance"]["abs"]):
        found.append(f"{vid}: the model gives {short(value)} > {rows[vid]['tolerance']['abs']}")


def _sym_norm2(e: Num, limit: Num = None) -> Num:
    """Return the 2-norm of a symmetric matrix, or its Frobenius norm when that is <= limit."""
    frob = mp.mnorm(e, "f")
    if frob == 0 or (limit is not None and frob <= limit):
        return frob
    with mp.workprec(64):  # the entries are exact at the working precision; 64 bits suffice
        return max(abs(v) for v in mp.eigsy(e, eigvals_only=True))


def model_findings(  # noqa: PLR0912, PLR0915 - one check per row kind
    reg: Any,  # noqa: ANN401 - lsq_tables.Registered
    run: Any,  # noqa: ANN401 - a model run
    tables: Mapping[str, Table],
    rows: Mapping[str, Row],
) -> list[str]:
    """Check the calibration model's own outputs against the registered error rows of a run.

    Not a test of the Rust: a sanity check that no registered bound or target is already
    exceeded by the algorithm in the model's arithmetic (ADR-0011's statements in exact
    arithmetic at 256 bits; the eigen units with the model's rotations and sweeps).
    """
    p = reg.problem
    family = p.family
    table = tables[FAMILY_TABLE[family]]
    stem = vector_id(reg.run_id)
    found: list[str] = []
    with mp.workprec(WORK):
        if family == "CHOL":
            if run.status != "Factored":
                return found
            n = p.n
            a = [[q(probs.dd_value(p.a[max(i, j) * n + min(i, j)])) for j in range(n)]
                 for i in range(n)]  # fmt: skip
            r = [[mpf(run.r[j][i]) if i <= j else mpf(0) for j in range(n)] for i in range(n)]
            prod = [[mp.fsum(r[k][i] * r[k][j] for k in range(n)) for j in range(n)]
                    for i in range(n)]  # fmt: skip
            absp = [[mp.fsum(abs(r[k][i]) * abs(r[k][j]) for k in range(n)) for j in range(n)]
                    for i in range(n)]  # fmt: skip
            bwd = max(abs(prod[i][j] - a[i][j]) / absp[i][j] for i in range(n) for j in range(n))
            _ratio(found, f"{stem}-CHOL-BWD", bwd, rows)
            x = [mpf(v) for v in model.cholesky_solve(reg.precision, run, p.b)]
            b = [q(probs.dd_value(v)) for v in p.b]
            res = max(
                abs(b[i] - mp.fsum(a[i][j] * x[j] for j in range(n)))
                / mp.fsum(absp[i][j] * abs(x[j]) for j in range(n))
                for i in range(n)
            )
            _ratio(found, f"{stem}-CHOL-SOLVE", res, rows)
            return found
        if family == "EIG":
            n = p.n
            if not run.vectors:
                return found
            a = mp.matrix([[q(probs.dd_value(p.a[max(i, j) * n + min(i, j)])) for j in range(n)]
                           for i in range(n)])  # fmt: skip
            vals = [mpf(v) for v in run.values]
            refv = [num(table.get(p.name, "value", str(i))) for i in range(n)]
            vm = mp.matrix(n, n)
            for j in range(n):
                for i in range(n):
                    vm[i, j] = mpf(run.vectors[j][i])
            u = q(model.UNIT_ROUNDOFF[reg.precision])
            norm2 = num(table.get(p.name, "norm2"))
            lead = 182 * mp.sqrt(max(2 * n - 4, 0)) + 104
            if run.sweeps:
                unit = run.sweeps * n * u
                _ratio(found, f"{stem}-EIG-ABS",
                       max(abs(x - y) for x, y in zip(vals, refv, strict=True)) / (unit * norm2),
                       rows)  # fmt: skip
                orth = _sym_norm2(vm.T * vm - mp.eye(n), unit)
                _ratio(found, f"{stem}-EIG-ORTH", orth / unit, rows)
                resid = a * vm - vm * mp.diag(vals)
                limit = (unit * norm2) ** 2
                resid2 = _sym_norm2(resid.T * resid, limit)
                _ratio(found, f"{stem}-EIG-RESID", mp.sqrt(resid2) / (unit * norm2), rows)
            if f"{stem}-EIG-REL" in rows:
                k0 = num(table.get(p.name, "kappa_A0"))
                big = (u * run.rotations * lead + n * q(EPSILON[reg.precision])) * 8 * k0
                rel = max(abs(x - y) / y for x, y in zip(vals, refv, strict=True))
                _ratio(found, f"{stem}-EIG-REL", rel / big, rows)
            if f"{stem}-EIG-VEC" in rows:
                k0 = num(table.get(p.name, "kappa_A0"))
                worst = mpf(0)
                for (i_text, _), _v in table.column(p.name, "vector").items():
                    i = int(i_text)
                    gap = min(abs(refv[k] - refv[i]) / mp.sqrt(refv[i] * refv[k])
                              for k in range(n) if k != i)  # fmt: skip
                    big = (mp.sqrt(n - 1) * (n * q(EPSILON[reg.precision]) + run.rotations
                           * lead * u) * 8 * k0) / gap + 46 * run.rotations * u  # fmt: skip
                    ref_vec = [num(table.get(p.name, "vector", str(i), str(k))) for k in range(n)]
                    dist = min(
                        mp.sqrt(mp.fsum((sgn * vm[k, i] - ref_vec[k]) ** 2 for k in range(n)))
                        for sgn in (1, -1)
                    )
                    worst = max(worst, dist / big)
                _ratio(found, f"{stem}-EIG-VEC", worst, rows)
            return found
        if run.rank < p.n or f"{stem}-FWD" not in rows:
            return found
        n = p.n
        exps = [int(table.get(p.name, "e", "", str(j))) for j in range(n)]
        x = [num(table.get(p.name, "x", "", str(j))) for j in range(n)]
        xh = [mpf(v) for v in run.x]
        two = [mpf(2) ** e for e in exps]
        err = mp.sqrt(mp.fsum(((y - z) * t) ** 2 for y, z, t in zip(xh, x, two, strict=True)))
        norm_x = mp.sqrt(mp.fsum((z * t) ** 2 for z, t in zip(x, two, strict=True)))
        _ratio(found, f"{stem}-FWD", err / norm_x, rows)
        raw = [mpf(v) for v in run.residuals]
        if p.cov is not None:
            sp = ref.scaled_problem(p, WORK)
            whitened = ref._lower_solve(sp.chol_v, raw, p.m)
            rhat = dict(enumerate(whitened))
        elif p.weights is not None:
            rhat = {i: mp.sqrt(q(probs.dd_value(w))) * raw[i] for i, w in enumerate(p.weights)
                    if probs.dd_value(w) > 0}  # fmt: skip
        else:
            rhat = dict(enumerate(raw))
        rref = table.column(p.name, "r")
        _ratio(found, f"{stem}-RES",
               mp.sqrt(mp.fsum((rhat[int(i)] - num(v)) ** 2 for (i, _), v in rref.items())),
               rows)  # fmt: skip
        if f"{stem}-COV" in rows and run.covariance is not None:
            c = mp.matrix(n, n)
            ch = mp.matrix(n, n)
            for i in range(n):
                for j in range(n):
                    lo, hi = min(i, j), max(i, j)
                    c[i, j] = num(table.get(p.name, "C", str(lo), str(hi))) * two[i] * two[j]
                    ch[i, j] = mpf(run.covariance[i][j]) * two[i] * two[j]
            _ratio(found, f"{stem}-COV", _sym_norm2(ch - c) / _sym_norm2(c), rows)
        if family == "NIST":
            s2 = mpf(run.residual_variance)
            shat = mp.sqrt(s2) if s2 > 0 else mpf(0)
            for j in range(n):
                sdh = shat * mp.sqrt(mpf(run.covariance[j][j]))
                sd = num(table.get(p.name, "sd", "", str(j)))
                _ratio(found, f"{stem}-SIGMA-J{j}", abs(sdh - sd), rows)
                for tag, got in ((f"{stem}-CERT-EST-J{j}", xh[j]), (f"{stem}-CERT-SD-J{j}", sdh)):
                    if tag in rows:
                        _ratio(found, tag, abs(got - num(str(rows[tag]["value"]))), rows)
            if f"{stem}-CERT-RSD" in rows:
                cert = num(str(rows[f"{stem}-CERT-RSD"]["value"]))
                _ratio(found, f"{stem}-CERT-RSD", abs(shat - cert), rows)
    return found


# ----------------------------------------------------------------------- -BWD export
EXPORT_FORMAT = "ferro-fidelity-lsq-bwd-export/1"


def parse_bwd_export(text: str) -> dict[str, list[tuple[float, float]]]:
    """Parse an export of the Rust solutions of the ``-BWD`` runs.

    Format ``ferro-fidelity-lsq-bwd-export/1``: ``#`` comment lines (the first must be
    ``# format: ferro-fidelity-lsq-bwd-export/1``), the column line ``run_id,j,hi,lo``, then one
    line per coefficient: the run id of the ``-BWD`` row without the suffix, the 0-based column
    index (original column order, the returned x_hat, not scaled) and the coefficient as an exact
    double word in ``float.hex()`` (``lo`` = ``0x0.0p+0`` for f64).
    """
    lines = [ln for ln in text.splitlines() if ln]
    if not lines or lines[0] != f"# format: {EXPORT_FORMAT}":
        msg = f"not a {EXPORT_FORMAT} file"
        raise VectorError(msg)
    body = [ln for ln in lines if not ln.startswith("#")]
    if not body or body[0] != "run_id,j,hi,lo":
        msg = "missing the column line run_id,j,hi,lo"
        raise VectorError(msg)
    out: dict[str, dict[int, tuple[float, float]]] = {}
    for ln in body[1:]:
        run_id, j, hi, lo = ln.split(",")
        out.setdefault(run_id, {})[int(j)] = (float.fromhex(hi), float.fromhex(lo))
    return {k: [v[j] for j in range(len(v))] for k, v in out.items()}


def bwd_ratio(problem: Any, x_hat: Sequence[tuple[float, float]]) -> Num:  # noqa: ANN401
    """eta_F(D^-1 x_hat)/||[A_s, b]||_F, D the oracle's scaling (256 bits; ADR-0011 -BWD)."""
    sp = ref.scaled_problem(problem, WORK)
    with mp.workprec(WORK):
        y = [q(probs.dd_value(v)) * mpf(2) ** e for v, e in zip(x_hat, sp.exps, strict=True)]
        eta = ref.backward_error(sp.cols, sp.b, y)
        size = mp.sqrt(mp.fsum(v * v for c in sp.cols for v in c) + mp.fsum(v * v for v in sp.b))
        return eta / size


def bwd_export_findings(
    export: Mapping[str, Sequence[tuple[float, float]]],
    problems: Mapping[str, Any],
    vectors: Mapping[str, Row],
) -> list[str]:
    """Check exported solutions against their ``-BWD`` rows: eta_F/||[A_s, b]||_F <= abs.

    ``problems`` maps a run id to its :class:`vectors_gen.lsq_problems.LsqProblem`; ``vectors``
    maps a vector id to its row. Every ``-BWD`` row must have an exported solution.
    """
    findings = []
    wanted = sorted(vid.removesuffix("-BWD") for vid in vectors if vid.endswith("-BWD"))
    for run_id in wanted:
        if run_id not in export:
            findings.append(f"{run_id}: no exported solution")
            continue
        p = problems[run_id]
        if len(export[run_id]) != p.n:
            findings.append(f"{run_id}: {len(export[run_id])} coefficients, need {p.n}")
            continue
        ratio = bwd_ratio(p, export[run_id])
        bound = Fraction(vectors[f"{run_id}-BWD"]["tolerance"]["abs"])
        if model.mpf_fraction(ratio) > bound:
            findings.append(f"{run_id}: eta_F/||[A_s, b]||_F = {short(ratio)} > {float(bound)}")
    return findings


def render_bwd_export(solutions: Mapping[str, Sequence[tuple[float, float]]]) -> str:
    """Write solutions in the export format (the Rust test writes the same)."""
    out = [f"# format: {EXPORT_FORMAT}\n", "run_id,j,hi,lo\n"]
    for run_id in sorted(solutions):
        for j, (hi, lo) in enumerate(solutions[run_id]):
            out.append(f"{run_id},{j},{hi.hex()},{lo.hex()}\n")
    return "".join(out)

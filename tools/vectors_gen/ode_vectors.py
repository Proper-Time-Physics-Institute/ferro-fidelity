# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Pre-registration of ADR-0012: the vector file ``tests/vectors/ode.toml`` (ROADMAP 10.2).

Every row of ADR-0012's Evidence section, in f64 and double-double, assembled from the outputs of
the ROADMAP 10.1 generator (its coefficient check, its references and its calibration model,
:mod:`vectors_gen.ode_tableaus`, :mod:`vectors_gen.ode_problems`, :mod:`vectors_gen.ode_model`);
this module computes no new reference and states no new algorithm. Row families:

* **Controller and starting-step constants** (:data:`CONTROLLER`, :data:`START`): the values of
  ADR-0012's error control with their provenance. They are the source of truth for the
  calibration model's constants: a pytest check ties ``ode_model.DEFAULT_CONTROLLER`` and
  ``ode_model.ORDER`` to these rows, and the NUM-033 controller check recomputes the model's
  step sizes from them (:func:`registered_controller`).
* **Coefficients** (TST-006): the order-condition residual bounds, the agreement of the refined
  DOP853 table with its decimals (ADR-0012's Coefficients section as amended in 10.2) and a pin
  of the coefficient table's content (not committed until the crate's tables land in 10.3).
* **References**: y(t_end), Phi(t_end, t0), dy/d omega and the crossing times of every problem,
  45 digits, agreeing at 256 and 384 bits (:func:`vectors_gen.ode_problems.reference`).
* **Calibrated rows** (engineering targets, not published counts): the fixed-step and dense
  orders, the global error of every accuracy run against its tolerance, the slope of log error
  against log tolerance, the events, the sensitivities, and the behaviour runs the model can
  reach, each from the model with a stated margin (:data:`MARGIN`).
* **Specifications**: behaviour the model does not reach (a failing rhs, a terminal event, ties,
  invalid slices) and the bit-identity rows of NUM-033, all exact.

``vectors_gen ode-vectors --out ../tests/vectors/ode.toml`` writes the file;
``vectors_gen ode-verify`` regenerates it and compares it byte for byte (CI job
``ode generator``); the pytest subset regenerates the constant, specification and closed-form
reference rows and checks the recorded model hash (:func:`model_sha256`).

The double-double rows are calibrated on mpmath at 106 bits with each coefficient rounded to its
double word, not on double-word arithmetic: they are verified against the Rust double-double
output when the solver lands (10.3, 10.4), and a difference takes the golden-change route.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import Any

from mpmath import mp, mpf

from vectors_gen import ode_model as om
from vectors_gen import ode_problems as op
from vectors_gen import ode_tableaus as ot

Num = Any
Row = dict[str, Any]

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parent
VECTOR_FILE = REPO / "tests" / "vectors" / "ode.toml"
MODEL_FILES = ("ode_model.py", "ode_problems.py", "ode_tableaus.py")
RETRIEVED = "2026-12-18"
#: The merged ROADMAP 10.1 generator, whose references these rows hold (10.2 renamed three
#: problems and added the frozen-step mode; no reference value changed, which ``ode-verify``
#: re-checks by regenerating every row). The pin covers the values only (and the table's content
#: hash): that commit has no ode-vectors mode, so the row ids and texts come from this module
#: (GENERATED_BY_NOTE says so in each row).
GENERATED_BY = "tools/vectors_gen@3ff1215b1ece5213b139dd2c188b73ff4ef49415"
GENERATED_BY_NOTE = (
    " generated_by pins the value (and for the table its content hash): the ROADMAP 10.1 "
    "generator at that commit computes it; the row's id and text come from the ode-vectors mode "
    "of ROADMAP 10.2, which that commit does not have."
)
ENGINE = {
    "name": "mpmath",
    "version": "1.4.1",
    "settings": "256-bit working precision, 384-bit check, 45 significant digits; odefun "
    "(Taylor series) for the problems without a closed form",
}
ADR = "docs/adr/0012-generic-ode-solvers.md (ADR-0012)"
HNW = (
    "Hairer, E., Norsett, S. P. & Wanner, G. 1993, Solving Ordinary Differential Equations I: "
    "Nonstiff Problems, 2nd ed., Springer Series in Computational Mathematics 8 (HNW I)"
)
#: The documentation of Hairer & Wanner's codes, the published source of the default constants.
CODES = (
    "Hairer, E. & Wanner, G., the Fortran codes dopri5.f and dop853.f (version of April 25, 1996, "
    "latest correction August 8, 2005; Copyright (c) 2004 Ernst Hairer, BSD-style licence), "
    "whose headers state 'THIS CODE IS DESCRIBED IN' HNW I; documentation comments read in the "
    "copies bundled with SciPy v1.11.0 (BSD-3-Clause), scipy/integrate/dop/, commit "
    "2e16ec5bc62b7b7db21b37b838fc771c7d232006; only the comment block 'SOPHISTICATED SETTING OF "
    "PARAMETERS' was read, not the code"
)
GENERATOR = "tools/vectors_gen (ROADMAP 10.1)"
VERIFIED = (
    "Generated by `cd tools && uv run python -m vectors_gen ode-vectors --out "
    "../tests/vectors/ode.toml` on 2026-12-18; `vectors_gen ode-verify` (CI job `ode generator`) "
    "regenerates the file byte for byte; tools/tests/test_vectors_gen_ode.py regenerates the "
    "constant, specification and closed-form reference rows and checks the model hash."
)
#: Margin on a calibrated measure: the bound is MARGIN times the model's value, rounded up to
#: two significant digits (the Rust rounds differently from the model, most of all in
#: double-double, and its step sequence may differ by a step).
MARGIN = 4
#: An order window is max(ORDER_WINDOW_MIN, 1.5 x the model's largest deviation), rounded up to
#: 0.05.
ORDER_WINDOW_MIN = 0.25
#: Smallest band of a -SLOPE row; wider where one run's error moving by the factor MARGIN that
#: its -ERR row allows would move the slope further (:func:`slope_band`).
SLOPE_BAND = 0.1
BACKENDS = ("F64", "DD")
PREC_TEXT = {"F64": "f64", "DD": "double-double"}
#: Tolerances of the event and sensitivity runs (rtol = atol), per backend and method.
RUN_TOL = {
    ("F64", om.Method.DOPRI5): 1e-8,
    ("F64", om.Method.DOP853): 1e-10,
    ("DD", om.Method.DOPRI5): 1e-10,
    ("DD", om.Method.DOP853): 1e-20,
}
#: Event time tolerance of the model's location (the Rust passes it to find_root).
EVENT_TOL = {"F64": 1e-12, "DD": 1e-24}
#: Forward-difference increments of the frozen-step check: about sqrt(EPSILON).
FD_DELTA = {"F64": Fraction(1, 2**26), "DD": Fraction(1, 2**52)}
#: Rounding floor of a -FD-ERR band (:func:`fd_band`): two runs, each with an accumulated
#: rounding error of about sqrt(N) EPSILON Y.
FD_RUNS = 2
FD_RATIONALE = (
    f"The model's value times {MARGIN} plus the rounding floor of the forward difference, "
    f"{FD_RUNS} sqrt(N) EPSILON Y / delta, rounded up to two significant digits (N the accepted "
    "steps, Y the largest |y_i| at which the frozen run evaluates f, EPSILON the backend's, 2^-52 "
    "or 2^-104; N and Y in the notes). Each of the two runs y(y0 + delta e_j) and y(y0) rounds y "
    "about once per step, by up to about EPSILON |y| (a few rounding errors of half an ulp each); "
    "taken as independent, the N rounding errors of one run add like a random walk to about "
    "sqrt(N) EPSILON Y at t_end (the propagation taken as of order 1: the logistic contracts, the "
    "Brusselator settles on its limit cycle). The two runs' errors do not cancel, and the "
    "difference divides them by delta; an implementation whose steps differ from the model's in "
    "the last bits (the starting step's power, for example) draws other rounding errors, so the "
    "model's own draw is not a bound. Checked on the model (2026-12-19, `vectors_gen "
    "ode-fd-check`, tools/vectors_gen/ode_fd_check.py): with the starting step moved by up to 4 "
    "ulps either way, over all eight rows the measure rose to at most 10.7 times the model's value"
    " (F64 DOP853 LOGI), never above the model's value plus 6.2 EPSILON Y / delta, and the floor "
    "is at least 4.1 times the largest rise (F64 DOP853 BRUSSEL). Independent roundings and "
    "propagation of order 1 are assumptions: FMA, the order of the stage sums and the power "
    "function are not sampled. The accuracy of Phi and S is not controlled under the default "
    "(ADR-0012, Consequences)."
)
#: Wrong-Jacobian variants of :mod:`vectors_gen.ode_fd_check`, as the rationale names them.
FD_VARIANT_TEXT = {
    "flip": "its sign flipped",
    "1e-2": "times 1 + 1e-2",
    "1e-4": "times 1 + 1e-4",
    "1e-6": "times 1 + 1e-6",
}
#: Measured by ``vectors_gen ode-fd-check`` on 2026-12-19, per -FD-ERR row: over the starting
#: step moved by -4 to +4 ulps, the largest measure over the model's value, over the band, and
#: the unrounded floor over the largest rise; then per wrong-Jacobian variant, the smallest
#: measure over the band among the problem's Jacobian entries and that entry (r, c). Recorded,
#: not recomputed by ``ode-vectors``; pytest re-measures the f64 sign flips of every entry.
FD_CHECKED: dict[str, tuple[float, float, float, dict[str, tuple[float, str]]]] = {
    "ODE-F64-DOPRI5-LOGI-FD-ERR": (1.273, 0.0397, 100.0, {
        "flip": (2.62e10, "(0,0)"), "1e-2": (71.4, "(0,0)"), "1e-4": (0.776, "(0,0)"),
        "1e-6": (0.0387, "(0,0)")}),
    "ODE-F64-DOPRI5-BRUSSEL-FD-ERR": (4.338, 0.122, 9.41, {
        "flip": (1.15e5, "(0,0)"), "1e-2": (9.56e3, "(0,0)"), "1e-4": (95.5, "(0,0)"),
        "1e-6": (0.949, "(0,0)")}),
    "ODE-F64-DOP853-LOGI-FD-ERR": (10.67, 0.176, 5.81, {
        "flip": (3.93e10, "(0,0)"), "1e-2": (107.0, "(0,0)"), "1e-4": (1.13, "(0,0)"),
        "1e-6": (0.0277, "(0,0)")}),
    "ODE-F64-DOP853-BRUSSEL-FD-ERR": (3.007, 0.238, 4.14, {
        "flip": (1.15e5, "(0,0)"), "1e-2": (9.56e3, "(0,0)"), "1e-4": (95.5, "(0,0)"),
        "1e-6": (1.03, "(0,0)")}),
    "ODE-DD-DOPRI5-LOGI-FD-ERR": (3.535, 0.0206, 65.6, {
        "flip": (1.31e18, "(0,0)"), "1e-2": (3.57e9, "(0,0)"), "1e-4": (3.72e7, "(0,0)"),
        "1e-6": (3.72e5, "(0,0)")}),
    "ODE-DD-DOPRI5-BRUSSEL-FD-ERR": (1.780, 0.0563, 35.3, {
        "flip": (4.85e12, "(0,0)"), "1e-2": (4.04e11, "(0,0)"), "1e-4": (4.03e9, "(0,0)"),
        "1e-6": (4.03e7, "(0,0)")}),
    "ODE-DD-DOP853-LOGI-FD-ERR": (1.035, 0.0147, 1910.0, {
        "flip": (7.15e17, "(0,0)"), "1e-2": (1.95e9, "(0,0)"), "1e-4": (2.03e7, "(0,0)"),
        "1e-6": (2.03e5, "(0,0)")}),
    "ODE-DD-DOP853-BRUSSEL-FD-ERR": (5.646, 0.0978, 11.4, {
        "flip": (2.73e12, "(0,0)"), "1e-2": (2.27e11, "(0,0)"), "1e-4": (2.27e9, "(0,0)"),
        "1e-6": (2.27e7, "(0,0)")}),
}  # fmt: skip
#: The evidence of the -FD-ERR rows, changed by their golden change (TST-003, 2026-12-19).
FD_RETRIEVED = "2026-12-19"
FD_VERIFIED = (
    "Band of the golden change of 2026-12-19 (ROADMAP 10.4; the model's value times 4 plus the "
    "rounding floor of the forward difference, tools/vectors_gen/ode_vectors.py fd_band): "
    "generated by `cd tools && uv run python -m vectors_gen ode-vectors --out "
    "../tests/vectors/ode.toml` on 2026-12-19 and regenerated byte for byte by `vectors_gen "
    "ode-verify` (CI job `ode generator`); the start-step spread (+-4 ulps) and the wrong-Jacobian "
    "detection of the rationale measured on 2026-12-19 by `cd tools && uv run python -m "
    "vectors_gen ode-fd-check` (tools/vectors_gen/ode_fd_check.py); "
    "tools/tests/test_vectors_gen_ode.py checks fd_band against hand values, every band against "
    "N and Y in the notes, and that a sign flip of every f64 Jacobian entry exceeds the band by "
    "the recorded factor."
)


def _ratio(x: float) -> str:
    """Format a measured ratio as the -FD-ERR rationale prints it (three digits, e.g. 1.15e5)."""
    if x >= 1000:
        mant, exp = f"{x:.2e}".split("e")
        return f"{mant}e{int(exp)}"
    return f"{x:.3g}"


def fd_rationale(vid: str) -> str:
    """Return the -FD-ERR row's rationale: :data:`FD_RATIONALE` and :data:`FD_CHECKED`."""
    over_model, over_band, cover, detect = FD_CHECKED[vid]
    n = op.BY_ID[vid.split("-")[3]].dim
    parts = []
    for variant, text in FD_VARIANT_TEXT.items():
        ratio, entry = detect[variant]
        verdict = "not caught" if ratio <= 1 else "caught, under 2" if ratio < 2 else "caught"
        parts.append(f"{text} {_ratio(ratio)} ({verdict}; entry {entry})")
    entries = "its one entry" if n == 1 else f"the weakest of its {n * n} entries"
    return (
        f"{FD_RATIONALE} This row: over the +-4 ulp starting steps the largest measure is "
        f"{over_model:.1f} times the model's value and {over_band:.3g} of the band, the floor "
        f"{_ratio(cover)} times the largest rise. One Jacobian entry wrong, the measure over the "
        f"band for {entries} (above 1 is caught): " + "; ".join(parts) + "."
    )


COMPOSE_T1 = Fraction(5)
CALIBRATED_RATIONALE = (
    "Engineering target calibrated on the model (not a published count): the model's value times "
    f"{MARGIN}, rounded up to two significant digits."
)
EXACT_RATIONALE = "Exact: a specification of the behaviour decided in ADR-0012."
REFERENCE_RATIONALE = (
    "Decimal representation of the reference to 45 significant digits, equal at 256 and 384 bits; "
    "the rounding of the decimal string is below 1e-44 relative."
)


def model_sha256() -> str:
    """SHA-256 over the model's sources (name, NUL, bytes, NUL), recorded by calibrated rows."""
    h = hashlib.sha256()
    for name in MODEL_FILES:
        path = TOOLS / "vectors_gen" / name
        h.update(name.encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def model_ref() -> str:
    """Return the calibration model as the calibrated rows cite it."""
    return (
        f"tools/vectors_gen/ode_model.py with ode_problems.py and ode_tableaus.py (sha256 of the "
        f"three: {model_sha256()}; command: cd tools && uv run python -m vectors_gen ode-vectors), "
        "the ADR-0012 algorithms in mpmath at 53 bits (f64) and 106 bits (double-double), not the "
        "Rust implementation"
    )


def up(x: float, digits: int = 2) -> float:
    """``x`` rounded up to ``digits`` significant digits (0 stays 0)."""
    if x <= 0:
        return 0.0
    e = math.floor(math.log10(x)) - (digits - 1)
    scaled = Fraction(x) / Fraction(10) ** e
    m = math.ceil(scaled)
    return float(f"{m}e{e}")


def short(x: float) -> str:
    """Return a measured value as the notes print it."""
    return f"{x:.3g}"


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
    citation: str = ADR,
) -> Row:
    return {
        "id": vid,
        "requirement": list(requirement),
        "quantity": quantity,
        "value": value,
        "unit": unit,
        "kind": kind,
        "source": source,
        "citation": citation,
        "retrieved": RETRIEVED,
        "tolerance": dict(tolerance),
        "tolerance_rationale": rationale,
        "verified_by": VERIFIED,
        "notes": notes,
    }


def _dd_note(backend: str) -> str:
    if backend != "DD":
        return ""
    return (
        " Double-double: calibrated on mpmath at 106 bits with double-word coefficients, not on "
        "double-word arithmetic; verified against the Rust output when the solver lands, and a "
        "difference takes the golden-change route (TST-003)."
    )


# ---------------------------------------------------------------------------------- constants
@dataclass(frozen=True)
class Constant:
    """A registered constant of the error control or the starting step."""

    tag: str
    quantity: str
    value: Any  # int, float or decimal string
    exact: Fraction
    source: str
    citation: str
    notes: str


def _ctl(method: str, fac: str, facmin: str, facmax: str, alpha: Fraction) -> list[Constant]:
    doc = "dopri5.f" if method == "DOPRI5" else "dop853.f"
    return [
        Constant(
            f"{method}-FAC",
            f"{method} safety factor fac of the step-size controller",
            fac,
            Fraction(fac),
            f"Default of WORK(2), 'THE SAFETY FACTOR IN STEP SIZE PREDICTION', in the header of "
            f"{doc}; HNW I Sec. II.4 (step-size selection, the factor fac) for its role.",
            f"{CODES}; {HNW}, Sec. II.4; {ADR}",
            "h_new = h min(facmax, max(facmin, fac err^(-alpha))) (ADR-0012, Error control).",
        ),
        Constant(
            f"{method}-FACMIN",
            f"{method} smallest step ratio facmin = min h_new/h",
            facmin,
            Fraction(facmin),
            f"Default of WORK(3) in the header of {doc}: 'THE NEW STEP SIZE IS CHOSEN SUBJECT TO "
            "THE RESTRICTION WORK(3) <= HNEW/HOLD <= WORK(4)'.",
            f"{CODES}; {ADR}",
            "Applies to accepted and rejected steps alike.",
        ),
        Constant(
            f"{method}-FACMAX",
            f"{method} largest step ratio facmax = max h_new/h",
            facmax,
            Fraction(facmax),
            f"Default of WORK(4) in the header of {doc} (same restriction).",
            f"{CODES}; {ADR}",
            "Replaced by 1 on the step after a rejection (ODE-CTRL-NO-GROWTH-AFTER-REJECT).",
        ),
        Constant(
            f"{method}-ALPHA",
            f"{method} exponent alpha of err^(-alpha) in the step factor",
            f"{alpha.numerator / alpha.denominator}",
            alpha,
            "ADR-0012, Error control: DOPRI5 alpha = 1/5 (embedded order 4, err ~ h^5; HNW I "
            "Sec. II.4, step-size formula with q = 4); DOP853 alpha = 1/8 (the combined 5th/3rd "
            "order estimate behaves like h^8; HNW I Sec. II.10; the 1/6 of a draft was corrected "
            "at the review of FerroAstro #84).",
            f"{HNW}, Sec. II.4 and II.10; {ADR}",
            f"Exactly {alpha}, computed in f64 as 1.0 / {alpha.denominator}.0 (the controller "
            "arithmetic is f64 for every backend).",
        ),
        Constant(
            f"{method}-BETA",
            f"{method} Lund-stabilisation exponent beta (err_old^beta term)",
            0,
            Fraction(0),
            "ADR-0012 (B1, B3): a plain controller; PI and stabilised control are deferred. "
            + (
                "Hairer's dopri5.f defaults to beta = 0.04 (WORK(5), 'THE BETA FOR STABILIZED "
                "STEP SIZE CONTROL (SEE SECTION IV.2)', i.e. Hairer & Wanner's Solving ODEs II); "
                "this registration departs from that default and uses beta = 0, so step "
                "sequences are not those of dopri5.f with its defaults."
                if method == "DOPRI5"
                else "Hairer's dop853.f defaults to beta = 0 (WORK(5), 'DEFAULT 0.0D0'), the "
                "value registered here."
            ),
            f"{CODES}; {ADR}",
            "Not a tuning knob of the first crate: the controller has no beta term.",
        ),
    ]


def _start(tag: str, quantity: str, value: str, notes: str = "") -> Constant:
    return Constant(
        f"START-{tag}",
        quantity,
        value,
        Fraction(value),
        "HNW I Sec. II.4, the starting-step algorithm ('Starting step size', steps (a) to (f)) as "
        "ADR-0012 states it; the constants were recalled from Hairer's codes when ADR-0012 was "
        "written and the page of HNW I has not been re-read for this registration (WORK(7) of "
        "dopri5.f and dop853.f documents only that an initial guess is computed by HINIT).",
        f"{HNW}, Sec. II.4; {ADR}",
        notes
        or "d0 = ||y0||, d1 = ||f(t0, y0)||, d2 = ||f(t0 + h0, y0 + h0 f0) - f0|| / h0 "
        "(scaled RMS norms of ADR-0012); h0 = 0.01 d0/d1, or 1e-6 if d0 or d1 is below 1e-5; "
        "h1 = (0.01/max(d1, d2))^(1/k), or max(1e-6, 1e-3 h0) if max(d1, d2) <= 1e-15; "
        "h = min(100 h0, h1).",
    )


CONTROLLER: tuple[Constant, ...] = (
    *_ctl("DOPRI5", "0.9", "0.2", "10", Fraction(1, 5)),
    *_ctl("DOP853", "0.9", "0.333", "6", Fraction(1, 8)),
    Constant(
        "NO-GROWTH-AFTER-REJECT",
        "largest step ratio on the step after a rejected step",
        1,
        Fraction(1),
        "ADR-0012, Error control: 'No growth right after a rejection'; HNW I Sec. II.4 (facmax = 1 "
        "after a rejection).",
        f"{HNW}, Sec. II.4; {ADR}",
        "min(1, factor) on the first accepted step after a rejection; a rejected step's factor is "
        "max(facmin, fac err^(-alpha)).",
    ),
    Constant(
        "DOP853-E3-WEIGHT",
        "weight of E3^2 in the DOP853 combined estimate err = |h| E5^2 / sqrt(E5^2 + w E3^2)",
        "0.01",
        Fraction(1, 100),
        "ADR-0012, Error control (the form of Hairer's DOP853 as SciPy, BSD-3, reproduces it; "
        "HNW I Sec. II.10).",
        f"{HNW}, Sec. II.10; SciPy (BSD-3-Clause) scipy/integrate/_ivp/rk.py, class DOP853; {ADR}",
        "err = 0 when E5 = E3 = 0.",
    ),
    Constant(
        "ACCEPT-THRESHOLD",
        "a step is accepted when its error norm err is at most this",
        1,
        Fraction(1),
        "ADR-0012, Error control: 'Accept when err <= 1'; HNW I Sec. II.4.",
        f"{HNW}, Sec. II.4; {ADR}",
        "Scaled RMS norm over the controlled components.",
    ),
    Constant(
        "DEFAULT-MAX-STEPS",
        "default step budget (accepted steps) when max_steps is None",
        100000,
        Fraction(100000),
        "IWORK(1) of dopri5.f and dop853.f: 'THIS IS THE MAXIMAL NUMBER OF ALLOWED STEPS. THE "
        "DEFAULT VALUE (FOR IWORK(1)=0) IS 100000.'",
        f"{CODES}; {ADR}",
        "The model counts accepted steps against it; reaching it ends the run with StepBudget.",
    ),
    _start("H0-FRACTION", "factor 0.01 of the first guess h0 = 0.01 d0/d1", "0.01"),
    _start("D-THRESHOLD", "threshold below which d0 or d1 gives h0 = 1e-6", "1e-5"),
    _start("H0-SMALL", "first guess h0 when d0 or d1 is below the threshold", "1e-6"),
    _start("H1-FRACTION", "numerator 0.01 of h1 = (0.01/max(d1, d2))^(1/k)", "0.01"),
    _start("D-ZERO", "max(d1, d2) at or below which h1 = max(1e-6, 1e-3 h0)", "1e-15"),
    _start("H1-FLOOR", "floor 1e-6 of the fallback h1 = max(1e-6, 1e-3 h0)", "1e-6"),
    _start("H1-FALLBACK", "factor 1e-3 of the fallback h1 = max(1e-6, 1e-3 h0)", "1e-3"),
    _start("GROWTH", "cap factor of h = min(100 h0, h1)", "100"),
    _start(
        "DOPRI5-K",
        "order exponent k of h1 for DOPRI5",
        "5",
        "ADR-0012: k = 5 for DOPRI5 (the same order as the controller exponent).",
    ),
    _start(
        "DOP853-K",
        "order exponent k of h1 for DOP853",
        "8",
        "ADR-0012: k = 8 for DOP853 (the same order as the controller exponent).",
    ),
    Constant(
        "UNDERFLOW-FACTOR",
        "StepSizeUnderflow when a step other than the last (the step landing on t_end, never "
        "tested) has |h| <= c EPSILON |t| or h = 0, t the step's start; this is c",
        16,
        Fraction(16),
        "This registration (ADR-0012 names StepSizeUnderflow but no threshold); the calibration "
        "model's rule, tools/vectors_gen/ode_model.py.",
        ADR,
        "EPSILON is Real::EPSILON of the backend (2^-52, 2^-104); the comparison is in f64 for "
        "every backend, like the controller. The last step is shortened to t_end - t and taken "
        "however small (ODE-*-BEHAV-ULP-REMAINDER-*-MISMATCHES).",
    ),
)


def constant_rows() -> list[Row]:
    """Return the rows of the error-control and starting-step constants (NUM-030)."""
    out = []
    for c in CONTROLLER:
        exact = c.exact.denominator == 1 or float(c.exact) == c.exact
        value = int(c.exact) if c.exact.denominator == 1 else float(c.exact)
        out.append(
            _row(
                f"ODE-CTRL-{c.tag}" if not c.tag.startswith("START-") else f"ODE-{c.tag}",
                ["NUM-030"],
                c.quantity,
                value,
                "dimensionless",
                source=c.source,
                tolerance={"abs": 0},
                rationale="Exact: a defined constant of the algorithm"
                + (
                    "."
                    if exact
                    else f" (the decimal value is exactly {c.exact}; in f64 it is the nearest "
                    "binary64, as for any decimal constant)."
                ),
                notes="class: exact. " + c.notes,
                citation=c.citation,
            )
        )
    return out


def registered_controller() -> dict[om.Method, tuple[float, float, float, float]]:
    """(fac, facmin, facmax, alpha) per method, from the registered constants (not the model)."""
    by_tag = {c.tag: c.exact for c in CONTROLLER}
    return {
        m: (
            float(by_tag[f"{m.value}-FAC"]),
            float(by_tag[f"{m.value}-FACMIN"]),
            float(by_tag[f"{m.value}-FACMAX"]),
            1.0 / float(1 / by_tag[f"{m.value}-ALPHA"]),
        )
        for m in om.Method
    }


# ---------------------------------------------------------------------------------- coefficients
@dataclass(frozen=True)
class Coefficients:
    """What the coefficient rows need from :mod:`vectors_gen.ode_tableaus`."""

    max_residual: dict[str, float]
    decimal_findings: int
    dense_row_deviation: float
    free_directions: tuple[int, int]
    tableau_rows: int
    tableau_sha: str


def tableau_content_sha256(text: str) -> str:
    """SHA-256 of the table without its ``# generator_source_sha256:`` line."""
    kept = [ln for ln in text.splitlines(keepends=True) if not ln.startswith("# generator_source")]
    return hashlib.sha256("".join(kept).encode("utf-8")).hexdigest()


def coefficients() -> Coefficients:
    """Verify both tables again and pin the coefficient table (about a minute)."""
    rep = ot.dop853_report()
    text = ot.tableau_text("0" * 64)
    rows = sum(1 for ln in text.splitlines() if ln and not ln.startswith("#")) - 1
    return Coefficients(
        {k: float(v) for k, v in rep.max_residual.items()},
        len(rep.decimal_findings),
        float(rep.dense_row_deviation),
        rep.free_directions,
        rows,
        tableau_content_sha256(text),
    )


COEF_TAGS = {
    "row sums": ("ROW-SUMS", "the row-sum conditions c_i = sum_j a_ij of all 16 stages"),
    "b order 8": ("B-ORDER8", "the 200 order conditions of order <= 8 of the weights b"),
    "b-hat5 order 5": ("BHAT5-ORDER5", "the 17 conditions of order <= 5 of the 5th-order "
                       "embedded weights"),
    "b-hat3 order 3": ("BHAT3-ORDER3", "the 4 conditions of order <= 3 of the 3rd-order embedded "
                       "weights"),
    "dense order 7": ("DENSE-ORDER7", "the 85 conditions of order <= 7 of the continuous "
                      "extension at theta = 1/8, ..., 7/8"),
}  # fmt: skip
COEF_SOURCE = (
    "Generator of ROADMAP 10.1 (tools/vectors_gen/ode_tableaus.py; `cd tools && uv run python -m "
    "vectors_gen ode-tableaus`): DOP853 refined from SciPy's 30-digit transcription (BSD-3-Clause, "
    "scipy/integrate/_ivp/dop853_coefficients.py) of Hairer's published table, with the Q(sqrt 6) "
    "closed forms fixed, at 256 and 384 bits (equal to 50 digits), checked at 384 bits."
)
COEF_CITATION = (
    "Prince, P. J. & Dormand, J. R. 1981, High order embedded Runge-Kutta formulae, J. Comput. "
    f"Appl. Math. 7, 67-75; {HNW}, Sec. II.10; {ADR}, Coefficients"
)


def coefficient_rows(c: Coefficients) -> list[Row]:
    """Residual bounds, decimal agreement and the table pin (TST-006, NUM-030, NUM-031)."""
    rows = [
        _row(
            "ODE-COEF-DOPRI5-RESIDUAL",
            ["TST-006", "NUM-030", "NUM-031"],
            "largest |residual| of the DOPRI5 row sums, order conditions of b (order 5) and b-hat "
            "(order 4) and of the order-4 continuous extension, in exact rational arithmetic",
            0,
            "dimensionless",
            source="Generator of ROADMAP 10.1 (tools/vectors_gen/ode_tableaus.py, dopri5_check): "
            "every DOPRI5 coefficient is a rational (Dormand & Prince 1980), checked exactly.",
            tolerance={"abs": 0},
            rationale="Exact: the rational coefficients satisfy the conditions exactly.",
            notes="class: exact. Also checked: b is not of order 6 (11 order-6 conditions "
            "nonzero), so the pair is 5(4).",
            citation="Dormand, J. R. & Prince, P. J. 1980, A family of embedded Runge-Kutta "
            f"formulae, J. Comput. Appl. Math. 6, 19-26; {HNW}, Sec. II.5; {ADR}, Coefficients",
        )
    ]
    for name, (tag, what) in COEF_TAGS.items():
        rows.append(
            _row(
                f"ODE-COEF-DOP853-{tag}-RESIDUAL",
                ["TST-006", "NUM-030", "NUM-031"],
                f"largest |residual| of {what}, refined DOP853 table, at 384 bits",
                0,
                "dimensionless",
                source=COEF_SOURCE,
                tolerance={"abs": float(f"1e{ot.RESIDUAL_BOUND_EXP}")},
                rationale="ADR-0012, Coefficients: verified in at least 50-digit arithmetic; the "
                "bound is 1e-50.",
                notes=f"class: specification. Measured {short(c.max_residual[name])}.",
                citation=COEF_CITATION,
            )
        )
    rows += [
        _row(
            "ODE-COEF-DOP853-DECIMAL-MISMATCHES",
            ["TST-006", "NUM-030"],
            "number of refined DOP853 coefficients of the stages 2-12, the weights b and the "
            "error weights off their published decimal by more than one unit in its last digit, "
            "plus extra-stage and dense-output coefficients off by more than 1e-27 of the largest "
            "entry of their row",
            0,
            "coefficients",
            source=COEF_SOURCE,
            tolerance={"abs": 0},
            rationale="Exact: the refined table is the published one made consistent.",
            notes=f"class: specification. Measured {c.decimal_findings}.",
            citation=COEF_CITATION,
        ),
        _row(
            "ODE-COEF-DOP853-DENSE-ROW-AGREE",
            ["TST-006", "NUM-031"],
            "largest |refined - published decimal| over the largest |decimal| of its row, over the "
            "extra stages 14-16 and the dense-output matrix D of DOP853",
            0,
            "dimensionless",
            source=COEF_SOURCE,
            tolerance={"abs": float(ot.DENSE_ROW_AGREE)},
            rationale="ADR-0012, Coefficients as amended in ROADMAP 10.2: these decimals are "
            "consistent only to about 28 digits (several end in zeros), so they are met to 1e-27 "
            "row-relative, not to their 30 digits.",
            notes=f"class: specification. Measured {short(c.dense_row_deviation)}.",
            citation=COEF_CITATION,
        ),
        _row(
            "ODE-COEF-DOP853-FREE-DIRECTIONS-MAIN",
            ["TST-006", "NUM-030"],
            "free directions of the order conditions of the stages 2-12, b and the error weights "
            "(after the closed forms are fixed), resolved by the minimum-norm correction",
            c.free_directions[0],
            "directions",
            source=COEF_SOURCE,
            tolerance={"abs": 0},
            rationale="Exact: a property of the refinement, recorded because the minimum-norm "
            "choice decides the low words of the double-double table.",
            notes="class: exact.",
            citation=COEF_CITATION,
        ),
        _row(
            "ODE-COEF-DOP853-FREE-DIRECTIONS-DENSE",
            ["TST-006", "NUM-031"],
            "free directions of the conditions of the extra stages and D, resolved by the "
            "minimum-norm correction (the table is the consistent point nearest the decimals)",
            c.free_directions[1],
            "directions",
            source=COEF_SOURCE,
            tolerance={"abs": 0},
            rationale="Exact: a property of the refinement (ADR-0012, Coefficients, amendment of "
            "ROADMAP 10.2).",
            notes="class: exact.",
            citation=COEF_CITATION,
        ),
        {
            **_row(
                "ODE-COEF-TABLEAU-ROWS",
                ["TST-006", "NUM-030", "NUM-031"],
                "number of data rows of the coefficient table of both methods (not committed "
                "here; it lands with the crate's tables in ROADMAP 10.3), whose content SHA-256 "
                "(the table without its generator_source_sha256 line) is in source",
                c.tableau_rows,
                "rows",
                source=f"Coefficient table ode_tableaus, content-sha256 {c.tableau_sha}. "
                "Generated by tools/vectors_gen with: cd tools && uv run python -m vectors_gen "
                "ode-tableaus --out <file> (values at 50 digits, exact rationals, double words "
                "hi and lo); `vectors_gen ode-verify` regenerates it and compares its row count "
                "and content hash with this row.",
                tolerance={"abs": 0},
                rationale="Exact: the row count of the table; a change of the table goes through "
                "the golden-change route (TST-003, TST-006).",
                notes="class: exact (a pin of a regenerated table)." + GENERATED_BY_NOTE,
                kind="computed-reference",
                citation=f"mpmath 1.4.1 (BSD-3-Clause), https://mpmath.org/; {COEF_CITATION}",
            ),
            "generated_by": GENERATED_BY,
            "engine": {
                "name": "mpmath",
                "version": "1.4.1",
                "settings": "Gauss-Newton refinement at 256 and 384 bits, equal to 50 digits; "
                "residuals checked at 384 bits",
            },
        },
    ]
    return rows


# ---------------------------------------------------------------------------------- references
def _closed_source(p: op.Problem) -> str:
    return f"Closed form of {p.pid} ({p.description}); tools/vectors_gen/ode_problems.py."


def _ref_row(  # noqa: PLR0913, PLR0917 - the fields of a reference row
    vid: str, p: op.Problem, quantity: str, value: str, requirement: Sequence[str], extra: str = ""
) -> Row:
    if p.odefun_reference:
        return {
            **_row(
                vid,
                requirement,
                quantity,
                value,
                "dimensionless",
                source=f"mpmath odefun (Taylor series) from y0 at 256 bits and again at 384 bits, "
                f"equal to 45 digits; {p.description}. Problem: {p.source}.",
                tolerance={"rel": 1e-44},
                rationale=REFERENCE_RATIONALE,
                notes="class: reference. Not one of HNW I's published problems (ROADMAP 10.2)."
                + extra
                + GENERATED_BY_NOTE,
                kind="computed-reference",
                citation=f"mpmath 1.4.1 (BSD-3-Clause), https://mpmath.org/; {ADR}, Evidence",
            ),
            "generated_by": GENERATED_BY,
            "engine": ENGINE,
        }
    return _row(
        vid,
        requirement,
        quantity,
        value,
        "dimensionless",
        source=_closed_source(p)
        + " Printed with mpmath 1.4.1 at 256 and 384 bits, equal to 45 digits; closed forms of y, "
        "Phi and dy/d omega cross-checked against mpmath odefun, crossing times checked as roots "
        "of g (vectors_gen ode-verify).",
        tolerance={"rel": 1e-44} if value != "0" else {"abs": 0},
        rationale=REFERENCE_RATIONALE if value != "0" else "Exact zero.",
        notes="class: reference." + extra,
        kind="analytic",
        citation=f"{ADR}, Evidence",
    )


def reference_rows(problems: Sequence[op.Problem]) -> list[Row]:
    """y(t_end), Phi and dy/dp where closed, and the crossing times (45 digits)."""
    rows: list[Row] = []
    for p in problems:
        for k, v in enumerate(op.reference(p, p.t_end)):
            rows.append(_ref_row(
                f"ODE-REF-{p.pid}-Y{k}", p, f"y_{k}({p.t_end}) of {p.pid}", v,
                ["NUM-030"],
            ))  # fmt: skip
        if p.stm is not None:
            n = p.dim
            for line in op._closed_rows(p):
                _pid, _c, quantity, idx, _t, v = line.split(",")
                i = int(idx)
                if quantity == "phi":
                    vid = f"ODE-REF-{p.pid}-PHI{i // n}{i % n}"
                    what = f"Phi_({i // n},{i % n})({p.t_end}, {p.t0}) of {p.pid}"
                else:
                    vid = f"ODE-REF-{p.pid}-DYDP{i}"
                    what = f"d y_{i} / d omega at t = {p.t_end} of {p.pid}"
                rows.append(_ref_row(vid, p, what, v, ["NUM-032"]))
        for ev in p.events:
            with mp.workprec(op.REF_CHECK_PREC):
                hi = [(op.fmt(t), d) for t, d in ev.crossings()]
            with mp.workprec(op.REF_PREC):
                lo = [(op.fmt(t), d) for t, d in ev.crossings()]
            if hi != lo:
                msg = f"{ev.name}: crossings differ between precisions"
                raise op.OdeReferenceError(msg)
            for k, (t, d) in enumerate(hi):
                rows.append(_ref_row(
                    f"ODE-REF-EVENT-{ev.name}-T{k}", p,
                    f"time of crossing {k} of the event {ev.name} of {p.pid} "
                    f"({'rising' if d > 0 else 'falling'})", t, ["NUM-031"],
                ))  # fmt: skip
    return rows


# ---------------------------------------------------------------------------------- model runs
def _to_fraction(x: Num) -> Fraction:
    man, exp = mpf(x).man_exp
    return Fraction(int(man)) * Fraction(2) ** int(exp)


@cache
def _ref(pid: str) -> tuple[Num, ...]:
    p = op.BY_ID.get(pid, BACKWARD)
    return tuple(op.solution(p, p.t_end, op.REF_PREC))


def _rel_error(y: Sequence[Num], ref: Sequence[Num]) -> float:
    with mp.workprec(op.REF_PREC):
        return float(max(abs(a - b) / max(1, abs(b)) for a, b in zip(y, ref, strict=True)))


def _logi_back_exact(t: Num) -> list[Num]:
    """Logistic solution through (10, y10) with y10 the binary64 start of the backward run."""
    y10 = op._m(BACK_Y10)
    return [1 / (1 + (1 - y10) / y10 * mp.exp(-(t - 10)))]


def _logi_y10() -> Fraction:
    with mp.workprec(op.REF_PREC):
        return Fraction(float(op._logi_exact(mpf(10))[0]))


BACK_Y10 = _logi_y10()
BACKWARD = dataclasses.replace(
    op.BY_ID["LOGI"], pid="LOGIBACK", description="LOGI from t = 10 back to 0, y(10) rounded to "
    "binary64", t0=Fraction(10), t_end=Fraction(0), y0=(BACK_Y10,), exact=_logi_back_exact,
    events=(),
)  # fmt: skip


@dataclass(frozen=True)
class Job:
    """One unit of model work (picklable): a kind, a run id and its parameters."""

    kind: str
    run_id: str
    pid: str
    backend: str
    method: om.Method
    tol: float


def _sens_opts(job: Job, **kw: Any) -> om.Options:  # noqa: ANN401
    return om.Options(job.method, job.tol, job.tol, sensitivities=True, **kw)


def _phi(run: om.Run, n: int) -> list[list[Num]]:
    return [[run.y[n + r * n + c] for c in range(n)] for r in range(n)]


def fd_measure(problem: op.Problem, job: Job, h0: float | None = None) -> dict[str, Any]:
    """Measure -FD-ERR of ``job`` on ``problem`` (its Jacobian may be a perturbed one).

    The sensitivities come from a run with the default error norm (starting step ``h0`` when
    given, as :mod:`vectors_gen.ode_fd_check` moves it); the two forward-difference runs repeat
    its accepted steps frozen and use only ``f``. Returns the measure, the accepted steps and Y,
    the largest ``|y_i|`` at which the unperturbed frozen run evaluates ``f``.
    """
    p = dataclasses.replace(problem, events=())
    base = om.integrate(p, _sens_opts(job) if h0 is None else _sens_opts(job, h0=h0), job.backend)
    n = p.dim
    frozen = om.Options(job.method, job.tol, job.tol, step_sizes=tuple(base.hs))
    seen = [0.0]

    def rhs(t: Num, y: om.Vec) -> om.Vec:
        seen[0] = max(seen[0], *(abs(float(v)) for v in y))
        return p.rhs(t, y)

    y0 = om.integrate(dataclasses.replace(p, rhs=rhs), frozen, job.backend).y
    delta = FD_DELTA[job.backend]
    worst = 0.0
    for col in range(n):
        pert = tuple(v + (delta if i == col else 0) for i, v in enumerate(p.y0))
        yd = om.integrate(dataclasses.replace(p, y0=pert), frozen, job.backend).y
        with mp.workprec(op.REF_PREC):
            for r in range(n):
                fd = (yd[r] - y0[r]) / op._m(delta)
                worst = max(worst, float(abs(fd - base.y[n + r * n + col])))
    return {"fd": worst, "steps": len(base.hs), "ymax": seen[0]}


def run_job(job: Job) -> dict[str, Any]:  # noqa: PLR0911, PLR0915 - one branch per kind
    """Execute one job; return plain data (floats, ints, strings)."""
    if job.kind == "accuracy":
        p = op.BY_ID[job.pid]
        run = om.integrate(p, om.Options(job.method, job.tol, job.tol), job.backend)
        return {
            "termination": run.termination.value, "y": [op.fmt(v) for v in run.y],
            "accepted": run.steps_accepted,
            "rejected": run.steps_rejected, "evals": run.rhs_evaluations,
            "underflow": run.underflow,
        }  # fmt: skip
    if job.kind == "order":
        steps = ORDER_STEPS[(job.backend, job.method)]
        return {
            "fixed": om.fixed_step_order(job.method, job.backend, steps),
            "dense": om.dense_order(job.method, job.backend, DENSE_STEPS),
        }
    if job.kind == "events":
        p = _event_problem(job.pid)
        run = om.integrate(
            p, om.Options(job.method, job.tol, job.tol, event_tol=EVENT_TOL[job.backend]),
            job.backend,
        )  # fmt: skip
        ev = p.events[0]
        want = [(t, d) for t, d in ev.crossings() if ev.direction in (0, d)]
        with mp.workprec(op.REF_PREC):
            terr = (
                float(max(abs(t - w) for (_, t, _), (w, _) in zip(run.events, want, strict=True)))
                if len(run.events) == len(want)
                else -1.0
            )
        dirs_ok = [d for _, _, d in run.events] == [d for _, d in want]
        return {"count": len(run.events), "want": len(want), "terr": terr, "dirs_ok": dirs_ok,
                "termination": run.termination.value}  # fmt: skip
    if job.kind == "even-roots":
        p = _even_roots_problem()
        h_max = None if job.pid == "ONE-STEP" else float(EVEN_ROOTS_HMAX)
        run = om.integrate(p, om.Options(job.method, job.tol, job.tol, h_max=h_max), job.backend)
        return {"count": len(run.events), "termination": run.termination.value}
    if job.kind in {"phi", "phi-incl"}:
        p = dataclasses.replace(op.BY_ID[job.pid], events=())
        run = om.integrate(
            p, _sens_opts(job, include_sensitivities=job.kind == "phi-incl"), job.backend
        )  # fmt: skip
        n = p.dim
        assert p.stm is not None  # noqa: S101 - registered problems have one
        with mp.workprec(op.REF_PREC):
            phi = p.stm(op._m(p.t_end))
            got = _phi(run, n)
            perr = float(max(abs(got[r][c] - phi[r][c]) / max(1, abs(phi[r][c]))
                             for r in range(n) for c in range(n)))  # fmt: skip
            out: dict[str, Any] = {"phi": perr, "termination": run.termination.value}
            if p.sens is not None:
                s = p.sens(op._m(p.t_end))
                out["dydp"] = float(max(abs(run.y[n + n * n + r] - s[r]) / max(1, abs(s[r]))
                                        for r in range(n)))  # fmt: skip
            if p.hamiltonian and n == 2:
                out["det"] = float(abs(got[0][0] * got[1][1] - got[0][1] * got[1][0] - 1))
        return out
    if job.kind == "compose":
        p = dataclasses.replace(op.BY_ID[job.pid], events=())
        a = om.integrate(dataclasses.replace(p, t_end=COMPOSE_T1), _sens_opts(job), job.backend)
        n = p.dim
        p1 = dataclasses.replace(
            p, t0=COMPOSE_T1, y0=tuple(_to_fraction(v) for v in a.y[:n]), events=()
        )  # fmt: skip
        b = om.integrate(p1, _sens_opts(job), job.backend)
        c = om.integrate(p, _sens_opts(job), job.backend)
        with mp.workprec(op.REF_PREC):
            pa, pb, pc = _phi(a, n), _phi(b, n), _phi(c, n)
            prod = [[sum((pb[r][k] * pa[k][q] for k in range(n)), mpf(0)) for q in range(n)]
                    for r in range(n)]  # fmt: skip
            worst = float(max(abs(pc[r][q] - prod[r][q]) for r in range(n) for q in range(n)))
        return {"compose": worst}
    if job.kind == "fd":
        return fd_measure(op.BY_ID[job.pid], job)
    if job.kind == "invariance":
        p = dataclasses.replace(op.BY_ID[job.pid], events=())
        opts = om.Options(job.method, job.tol, job.tol)
        base = om.integrate(p, opts, job.backend)
        sens = om.integrate(p, dataclasses.replace(opts, sensitivities=True), job.backend)
        ctl = registered_controller()[job.method]
        again = om.recompute_steps(
            base.attempted[0], base.norms, fac=ctl[0], facmin=ctl[1], facmax=ctl[2], alpha=ctl[3]
        )  # fmt: skip
        return {
            "sens_mismatch": int(sens.y[: p.dim] != base.y or sens.hs != base.hs),
            "ctl_mismatch": int(again[:-1] != base.attempted[:-1]),
        }
    if job.kind == "behaviour":
        p, opts = BEHAVIOUR_RUNS[job.run_id](job.backend)
        run = om.integrate(p, opts, job.backend)
        return {
            "termination": run.termination.value, "accepted": run.steps_accepted,
            "rejected": run.steps_rejected, "evals": run.rhs_evaluations,
            "t": float(run.t), "all_negative": all(h < 0 for h in run.hs),
            "signed": all(h * (p.t_end - p.t0) > 0 for h in run.hs),
            "at_end": bool(run.t == op._m(p.t_end)),
            "err": _rel_error(run.y, _ref(p.pid)) if p.pid == "LOGIBACK" else 0.0,
        }  # fmt: skip
    msg = f"unknown job kind {job.kind}"
    raise ValueError(msg)


ORDER_STEPS = {
    ("F64", om.Method.DOPRI5): (32, 64, 128, 256),
    ("F64", om.Method.DOP853): (8, 16, 32, 64),
    ("DD", om.Method.DOPRI5): (64, 128, 256),
    ("DD", om.Method.DOP853): (32, 64, 128),
}
DENSE_STEPS = (20, 40, 80)

EVENT_PROBLEMS = ("HO", "HOFALL", "ECOS", "LOGI")
EVEN_ROOTS_HALF = Fraction(1, 2**10)
EVEN_ROOTS_HMAX = Fraction(1, 2**11)
#: Centre of the two roots: not a dyadic rational, so no root falls on a step end.
EVEN_ROOTS_CENTRE = Fraction(1001, 1000)


def _event_problem(pid: str) -> op.Problem:
    if pid != "HOFALL":
        return op.BY_ID[pid]
    p = op.BY_ID["HO"]
    ev = dataclasses.replace(p.events[0], name="HO-Y0-FALLING", direction=-1)
    return dataclasses.replace(p, pid="HOFALL", events=(ev,))


def _even_roots_problem() -> op.Problem:
    """HO with g = (t - c)^2 - delta^2: two roots c +- delta, closer than a step."""
    p = op.BY_ID["HO"]
    d = op._m(EVEN_ROOTS_HALF)

    def centre() -> Num:
        return op._m(EVEN_ROOTS_CENTRE)

    def crossings() -> list[tuple[Num, int]]:
        return [(centre() - d, -1), (centre() + d, 1)]

    ev = op.Event("EVEN-ROOTS", lambda t, y: (t - centre()) ** 2 - d * d, 0, crossings)
    return dataclasses.replace(p, pid="EVENROOTS", events=(ev,))


def _f_breaks(kind: str) -> op.Problem:
    """Y' = -y for t <= 1/2, then a NaN, +inf or -inf from f."""
    bad = {"NAN": mpf("nan"), "POSINF": mpf("inf"), "NEGINF": mpf("-inf")}[kind]

    def rhs(t: Num, y: list[Num]) -> list[Num]:
        return [bad] if t > mpf(1) / 2 else [-y[0]]

    return op.Problem(
        f"BREAK{kind}", f"y' = -y, f = {kind} for t > 1/2", "behaviour", False, Fraction(0),
        Fraction(1), (Fraction(1),), rhs,
    )  # fmt: skip


def _blowup() -> op.Problem:
    return op.Problem(
        "BLOWUP", "y' = y^2, y(0) = 1, singular at t = 1, integrated to t = 2", "behaviour",
        False, Fraction(0), Fraction(2), (Fraction(1),), lambda t, y: [y[0] * y[0]],
    )  # fmt: skip


BehaviourFactory = Callable[[str], tuple[op.Problem, om.Options]]
HO = op.BY_ID["HO"]
BEH_TOL = {"F64": 1e-8, "DD": 1e-16}
#: HO to t_end = 1 with h0 = h_max = 0.1: in f64 ten steps stop at 1 - 2^-53, an ulp short of
#: t_end, and the last step is 2^-53 long, far below the underflow threshold.
ULP_REMAINDER = dataclasses.replace(HO, t_end=Fraction(1), events=())
ULP_REMAINDER_OPTS: dict[str, Any] = {"rtol": 1e-3, "atol": 1e-3, "h0": 0.1, "h_max": 0.1}
#: Frozen step sizes whose running sum passes t_end = 1 (0.75 + 0.75 > 1) and reaches it exactly
#: before the last size (0.5 + 0.5 = 1): the step that would reach or pass t_end is the last
#: (ADR-0012 as amended 2026-12-23, issue #82). Dyadic, so every sum is exact in both backends.
FROZEN_OVERSHOOT = (0.75, 0.75, 0.75)
FROZEN_REACH = (0.5, 0.5, 0.5)
#: HO without events from t = 1 back to 0, for the backward frozen run.
FROZEN_BACKWARD = dataclasses.replace(HO, t0=Fraction(1), t_end=Fraction(0), events=())


def _b(problem: op.Problem, method: om.Method, **kw: Any) -> BehaviourFactory:  # noqa: ANN401
    def make(backend: str) -> tuple[op.Problem, om.Options]:
        tol = BEH_TOL[backend]
        args = {"rtol": tol, "atol": tol, **kw}
        return problem, om.Options(method, **args)

    return make


BEHAVIOUR_RUNS: dict[str, BehaviourFactory] = {
    "BUDGET": _b(HO, om.Method.DOP853, max_steps=3),
    "REJECTION-LIMIT": _b(HO, om.Method.DOPRI5, h0=8.0, max_consecutive_rejections=2),
    "UNDERFLOW": _b(_blowup(), om.Method.DOPRI5),
    "NAN": _b(_f_breaks("NAN"), om.Method.DOPRI5),
    "POSINF": _b(_f_breaks("POSINF"), om.Method.DOPRI5),
    "NEGINF": _b(_f_breaks("NEGINF"), om.Method.DOP853),
    "RTOL-NEGATIVE": _b(HO, om.Method.DOPRI5, rtol=-1e-8),
    "ATOL-NEGATIVE": _b(HO, om.Method.DOP853, atol=-1e-8),
    "RTOL-NAN": _b(HO, om.Method.DOPRI5, rtol=math.nan),
    "ATOL-NAN": _b(HO, om.Method.DOP853, atol=math.nan),
    "EQUAL-ENDS": _b(dataclasses.replace(HO, t_end=HO.t0, events=()), om.Method.DOPRI5),
    "BACKWARD-DOPRI5": _b(BACKWARD, om.Method.DOPRI5),
    "BACKWARD-DOP853": _b(BACKWARD, om.Method.DOP853),
    "ULP-REMAINDER-DOPRI5": _b(ULP_REMAINDER, om.Method.DOPRI5, **ULP_REMAINDER_OPTS),
    "ULP-REMAINDER-DOP853": _b(ULP_REMAINDER, om.Method.DOP853, **ULP_REMAINDER_OPTS),
    "FROZEN-OVERSHOOT": _b(ULP_REMAINDER, om.Method.DOPRI5, step_sizes=FROZEN_OVERSHOOT),
    "FROZEN-REACH": _b(ULP_REMAINDER, om.Method.DOP853, step_sizes=FROZEN_REACH),
    "FROZEN-OVERSHOOT-BACKWARD": _b(
        FROZEN_BACKWARD, om.Method.DOPRI5, step_sizes=tuple(-h for h in FROZEN_OVERSHOOT)
    ),
}
BEHAVIOUR_TEXT = {
    "BUDGET": ("HO, DOP853, max_steps = 3", "StepBudget with exactly 3 accepted steps and t < "
               "t_end"),
    "REJECTION-LIMIT": ("HO, DOPRI5, h0 = 8, max_consecutive_rejections = 2",
                        "RejectionLimit with 0 accepted and 2 rejected steps"),
    "UNDERFLOW": ("y' = y^2, y(0) = 1 (singular at t = 1) on [0, 2], DOPRI5",
                  "StepSizeUnderflow before t_end (the step sizes collapse at the singularity)"),
    "NAN": ("y' = -y on [0, 1] with f = NaN for t > 1/2, DOPRI5",
            "NanEncountered with t <= 1/2 (the last accepted state)"),
    "POSINF": ("y' = -y on [0, 1] with f = +inf for t > 1/2, DOPRI5",
               "NonFiniteValue with t <= 1/2"),
    "NEGINF": ("y' = -y on [0, 1] with f = -inf for t > 1/2, DOP853",
               "NonFiniteValue with t <= 1/2"),
    "RTOL-NEGATIVE": ("HO, DOPRI5, rtol = -1e-8", "InvalidInput with no evaluation"),
    "ATOL-NEGATIVE": ("HO, DOP853, atol = -1e-8", "InvalidInput with no evaluation"),
    "RTOL-NAN": ("HO, DOPRI5, rtol = NaN", "InvalidInput with no evaluation"),
    "ATOL-NAN": ("HO, DOP853, atol = NaN", "InvalidInput with no evaluation"),
    "EQUAL-ENDS": ("HO with t_end = t0, DOPRI5", "Reached with no evaluation, no step and y "
                   "bit-identical to y0"),
    "BACKWARD-DOPRI5": ("LOGI backward from t = 10 (y(10) rounded to binary64) to 0, DOPRI5",
                        "Reached at t = 0 exactly, every step negative"),
    "BACKWARD-DOP853": ("LOGI backward from t = 10 (y(10) rounded to binary64) to 0, DOP853",
                        "Reached at t = 0 exactly, every step negative"),
    "ULP-REMAINDER-DOPRI5": ("HO on [0, 1] without events, DOPRI5, rtol = atol = 1e-3, h0 = h_max "
                             "= 0.1 (in f64 the steps stop at 1 - 2^-53, an ulp short of t_end)",
                             "Reached at t = t_end exactly (the last step, however short, is "
                             "never StepSizeUnderflow)"),
    "ULP-REMAINDER-DOP853": ("HO on [0, 1] without events, DOP853, rtol = atol = 1e-3, h0 = h_max "
                             "= 0.1 (in f64 the steps stop at 1 - 2^-53, an ulp short of t_end)",
                             "Reached at t = t_end exactly (the last step, however short, is "
                             "never StepSizeUnderflow)"),
    "FROZEN-OVERSHOOT": ("HO on [0, 1] without events, DOPRI5, frozen step sizes (0.75, 0.75, "
                         "0.75) (their running sum passes t_end at the second size)",
                         "Reached at t = t_end exactly after 2 accepted steps, every step "
                         "positive (the step whose size would reach or pass t_end is the last, "
                         "shortened to t_end - t; the third size is not used)"),
    "FROZEN-REACH": ("HO on [0, 1] without events, DOP853, frozen step sizes (0.5, 0.5, 0.5) "
                     "(their running sum reaches t_end exactly at the second size)",
                     "Reached at t = t_end exactly after 2 accepted steps, every step positive "
                     "(the third size is not used)"),
    "FROZEN-OVERSHOOT-BACKWARD": ("HO without events from t = 1 back to 0, DOPRI5, frozen step "
                                  "sizes (-0.75, -0.75, -0.75)",
                                  "Reached at t = t_end exactly after 2 accepted steps, every "
                                  "step negative (the third size is not used)"),
}  # fmt: skip


def _expected(name: str, r: Mapping[str, Any]) -> bool:  # noqa: PLR0911 - one rule per row
    """Whether a model behaviour run shows the registered specification."""
    term = r["termination"]
    if name == "BUDGET":
        return bool(term == "StepBudget" and r["accepted"] == 3 and not r["at_end"])
    if name == "REJECTION-LIMIT":
        return bool(term == "RejectionLimit" and r["accepted"] == 0 and r["rejected"] == 2)
    if name == "UNDERFLOW":
        return bool(term == "StepSizeUnderflow" and not r["at_end"])
    if name == "NAN":
        return bool(term == "NanEncountered" and r["t"] <= 0.5)
    if name in {"POSINF", "NEGINF"}:
        return bool(term == "NonFiniteValue" and r["t"] <= 0.5)
    if name.endswith(("-NEGATIVE", "-NAN")):
        return bool(term == "InvalidInput" and r["evals"] == 0)
    if name == "EQUAL-ENDS":
        return bool(term == "Reached" and r["evals"] == 0 and r["accepted"] == 0)
    if name.startswith("ULP-REMAINDER"):
        return bool(term == "Reached" and r["at_end"])
    if name.startswith("FROZEN"):
        return bool(term == "Reached" and r["at_end"] and r["accepted"] == 2 and r["signed"])
    return bool(term == "Reached" and r["at_end"] and r["all_negative"])


# ---------------------------------------------------------------------------------- jobs
ACCURACY_PROBLEMS = tuple(p.pid for p in op.PROBLEMS)
PHI_PROBLEMS = ("HO", "LIN3")
FD_PROBLEMS = ("LOGI", "BRUSSEL")


def all_jobs(*, accuracy: bool = True) -> list[Job]:
    """Every model job, in a fixed order."""
    jobs: list[Job] = []
    pairs = [(b, m) for b in BACKENDS for m in om.Method]
    for b, m in pairs:
        jobs.append(Job("order", f"ODE-{b}-{m.value}", "HO", b, m, 0.0))
    if accuracy:
        for reg in om.registered_runs():
            jobs.append(Job("accuracy", reg.run_id, reg.problem, reg.backend, reg.opts.method,
                            reg.opts.rtol))  # fmt: skip
    for b, m in pairs:
        tol = RUN_TOL[(b, m)]
        base = f"ODE-{b}-{m.value}"
        for pid in EVENT_PROBLEMS:
            jobs.append(Job("events", f"{base}-{pid}", pid, b, m, tol))
        for pid in PHI_PROBLEMS:
            jobs.append(Job("phi", f"{base}-{pid}", pid, b, m, tol))
        jobs.append(Job("phi-incl", f"{base}-LIN3", "LIN3", b, m, tol))
        jobs.append(Job("compose", f"{base}-HO", "HO", b, m, tol))
        for pid in FD_PROBLEMS:
            jobs.append(Job("fd", f"{base}-{pid}", pid, b, m, tol))
        for pid in ("HO", "LIN3", "LOGI"):
            jobs.append(Job("invariance", f"{base}-{pid}", pid, b, m, tol))
    for b in BACKENDS:
        for name in BEHAVIOUR_RUNS:
            jobs.append(Job("behaviour", name, "", b, om.Method.DOPRI5, 0.0))
    for b in BACKENDS:
        jobs.append(Job("even-roots", "ONE-STEP", "ONE-STEP", b, om.Method.DOP853, 1e-6))
        jobs.append(Job("even-roots", "HMAX", "HMAX", b, om.Method.DOP853, 1e-6))
    return jobs


def _job_key(j: Job) -> str:
    return f"{j.kind}|{j.run_id}|{j.backend}|{j.method.value}"


def run_jobs(jobs: Sequence[Job], workers: int) -> dict[str, dict[str, Any]]:
    """Run the jobs (in parallel when ``workers`` > 1); results keyed by :func:`_job_key`."""
    order = sorted(jobs, key=lambda j: -_cost(j))
    if workers <= 1:
        results = [run_job(j) for j in order]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_job, order, chunksize=1))
    return {_job_key(j): r for j, r in zip(order, results, strict=True)}


def _cost(j: Job) -> float:
    """Return a rough cost, so the longest jobs start first."""
    if j.kind == "accuracy":
        expo = 0.2 if j.method is om.Method.DOPRI5 else 0.125
        return float((8.0 if j.backend == "DD" else 1.0) / max(j.tol, 1e-30) ** expo)
    return 10.0


# ---------------------------------------------------------------------------------- rows
def _order_window(devs: Sequence[float]) -> float:
    w = max(ORDER_WINDOW_MIN, 1.5 * max(abs(d) for d in devs))
    return math.ceil(w * 20 - 1e-9) / 20


def order_rows(res: Mapping[str, dict[str, Any]]) -> list[Row]:
    """Fixed-step and dense orders on HO (NUM-030 (b), NUM-031 (b))."""
    rows = []
    for b in BACKENDS:
        for m in om.Method:
            r = res[f"order|ODE-{b}-{m.value}|{b}|{m.value}"]
            nominal = {om.Method.DOPRI5: 5, om.Method.DOP853: 8}[m]
            dense = {om.Method.DOPRI5: 4, om.Method.DOP853: 7}[m]
            steps = ORDER_STEPS[(b, m)]
            fixed = r["fixed"]
            w = _order_window([o - nominal for o in fixed])
            rows.append(_row(
                f"ODE-{b}-{m.value}-ORDER", ["NUM-030"],
                f"observed global order of {m.value} in fixed-step mode on HO over [0, 10], "
                f"{PREC_TEXT[b]}: every slope -d log(err)/d log(N) between successive step "
                f"counts N in {list(steps)} (err = max_i |y_i - y_i(10)| / max(1, |y_i(10)|))",
                nominal, "order", source=f"Nominal order of {m.value}; window calibrated on "
                f"{model_ref()}.", tolerance={"abs": w},
                rationale=f"Every observed slope within nominal +- window; window = max("
                f"{ORDER_WINDOW_MIN}, 1.5 x the model's largest deviation), rounded up to 0.05.",
                notes="class: calibrated. Model slopes: "
                + ", ".join(f"{o:.3f}" for o in fixed) + "." + _dd_note(b),
            ))  # fmt: skip
            dn = r["dense"]
            w = _order_window([o - (dense + 1) for o in dn])
            rows.append(_row(
                f"ODE-{b}-{m.value}-DENSE-ORDER", ["NUM-031"],
                f"observed order of the local interpolation error of the order-{dense} continuous "
                f"extension of {m.value} at theta = 1/2, {PREC_TEXT[b]}: one step of size "
                f"h = 10/N, N in {list(DENSE_STEPS)}, from the exact HO state at t = 1, against "
                "the exact solution at t + h/2; the local error has order dense order + 1",
                dense + 1, "order", source=f"Dense order {dense} of {m.value} (HNW I Sec. II.6 "
                f"and II.10); window calibrated on {model_ref()}.", tolerance={"abs": w},
                rationale=f"Every observed slope within (dense order + 1) +- window; window = "
                f"max({ORDER_WINDOW_MIN}, 1.5 x the model's largest deviation), rounded up to "
                "0.05.",
                notes="class: calibrated. Model slopes: "
                + ", ".join(f"{o:.3f}" for o in dn) + "." + _dd_note(b),
                citation=f"{HNW}, Sec. II.6 and II.10; {ADR}, Evidence",
            ))  # fmt: skip
    return rows


def slope_band(tols: Sequence[float]) -> float:
    """max(SLOPE_BAND, the largest slope change from one error moving by MARGIN), up to 0.05.

    With x = ln tol, a change ln(MARGIN) of one y moves the least-squares slope by
    ln(MARGIN) |x_i - mean x| / sum (x - mean x)^2.
    """
    xs = [math.log(t) for t in tols]
    mx = sum(xs) / len(xs)
    sxx = sum((x - mx) ** 2 for x in xs)
    worst = math.log(MARGIN) * max(abs(x - mx) for x in xs) / sxx
    return math.ceil(max(SLOPE_BAND, worst) * 20 - 1e-9) / 20


def accuracy_rows(
    res: Mapping[str, dict[str, Any]], refs: Mapping[str, Sequence[str]]
) -> list[Row]:
    """Global error against tolerance, and the proportionality slope (NUM-030 (c)).

    The error is measured against the 45-digit references ``refs`` (problem -> y(t_end)).
    """
    rows: list[Row] = []
    groups: dict[tuple[str, om.Method, str], list[tuple[float, float]]] = {}
    for reg in om.registered_runs():
        r = res[f"accuracy|{reg.run_id}|{reg.backend}|{reg.opts.method.value}"]
        p = op.BY_ID[reg.problem]
        tol = reg.opts.rtol
        if r["termination"] != "Reached" or r["underflow"]:
            msg = f"{reg.run_id}: {r['termination']} underflow {r['underflow']}"
            raise ValueError(msg)
        with mp.workprec(op.REF_PREC):
            err = _rel_error([mpf(v) for v in r["y"]], [mpf(v) for v in refs[p.pid]])
        ratio = err / tol
        groups.setdefault((reg.backend, reg.opts.method, p.pid), []).append((tol, err))
        rows.append(_row(
            f"{reg.run_id}-ERR", ["NUM-030"],
            f"{reg.opts.method.value} on {p.pid} ({p.description}) over [{p.t0}, {p.t_end}], "
            f"{PREC_TEXT[reg.backend]}, rtol = atol = {tol:g}, default options: the run ends with "
            "Reached at t_end, and max_i |y_i - y_i(t_end)| / max(1, |y_i(t_end)|) / tol is at "
            "most tolerance.abs (references ODE-REF-" + p.pid + "-Y*)",
            0, "tolerance", source=f"Calibrated on {model_ref()}.",
            tolerance={"abs": up(MARGIN * ratio)}, rationale=CALIBRATED_RATIONALE,
            notes=f"class: calibrated. Model: error/tol {short(ratio)}, accepted {r['accepted']}, "
            f"rejected {r['rejected']}, evaluations {r['evals']}." + _dd_note(reg.backend),
        ))  # fmt: skip
    for (b, m, pid), pts in groups.items():
        tols, errs = [t for t, _ in pts], [e for _, e in pts]
        slope = om.proportionality_slope(errs, tols)
        rows.append(_row(
            f"ODE-{b}-{m.value}-{pid}-SLOPE", ["NUM-030"],
            f"least-squares slope of log(error) against log(tol) over the {len(tols)} accuracy "
            f"runs ODE-{b}-{m.value}-{pid}-T* (tolerance proportionality)",
            round(slope, 3), "dimensionless", source=f"Calibrated on {model_ref()}.",
            tolerance={"abs": slope_band(tols)},
            rationale=f"The model's slope +- the band: max({SLOPE_BAND}, the largest change of "
            f"the slope when one run's error moves by the factor {MARGIN} its -ERR row allows), "
            "rounded up to 0.05.",
            notes="class: calibrated." + _dd_note(b),
        ))  # fmt: skip
    return rows


def event_rows(res: Mapping[str, dict[str, Any]]) -> list[Row]:
    """Event location on closed-form crossings (NUM-031 (c))."""
    rows: list[Row] = []
    for b in BACKENDS:
        for m in om.Method:
            tol = RUN_TOL[(b, m)]
            for pid in EVENT_PROBLEMS:
                r = res[f"events|ODE-{b}-{m.value}-{pid}|{b}|{m.value}"]
                p = _event_problem(pid)
                ev = p.events[0]
                if r["count"] != r["want"] or not r["dirs_ok"] or r["termination"] != "Reached":
                    msg = f"events {b} {m.value} {pid}: {r}"
                    raise ValueError(msg)
                filt = {0: "both directions", 1: "rising only", -1: "falling only"}[ev.direction]
                base = f"ODE-{b}-{m.value}-{pid}-EVENTS"
                what = (f"{m.value} on {op.BY_ID.get(pid, op.BY_ID['HO']).pid}, "
                        f"{PREC_TEXT[b]}, rtol = atol = {tol:g}, event {ev.name} ({filt}), time "
                        f"tolerance {EVENT_TOL[b]:g}")  # fmt: skip
                rows.append(_row(
                    f"{base}-COUNT", ["NUM-031"],
                    f"{what}: number of reported events, in time order, each with the direction "
                    f"of ODE-REF-EVENT-{p.events[0].name.replace('-FALLING', '')}-T* (filtered)",
                    r["want"], "events", source=f"Closed-form crossings in (t0, t_end] "
                    f"({p.description}); the model ({model_ref()}) reports the same.",
                    tolerance={"abs": 0},
                    rationale="Exact: every crossing has one sign change between step ends "
                    "(checked on the model).",
                    notes="class: exact." + _dd_note(b),
                ))  # fmt: skip
                rows.append(_row(
                    f"{base}-TERR", ["NUM-031"],
                    f"{what}: max |t_located - t_crossing| over the events",
                    0, "time", source=f"Calibrated on {model_ref()}: bisection on the "
                    "continuous extension to the time tolerance.",
                    tolerance={"abs": up(EVENT_TOL[b] + MARGIN * r["terr"])},
                    rationale=f"The time tolerance plus {MARGIN} times the model's error (the "
                    "interpolant's error moves the root), rounded up to two significant digits.",
                    notes=f"class: calibrated. Model: {short(r['terr'])}." + _dd_note(b),
                ))  # fmt: skip
    for b in BACKENDS:
        one = res[f"even-roots|ONE-STEP|{b}|DOP853"]
        hmax = res[f"even-roots|HMAX|{b}|DOP853"]
        lim = "ADR-0012, Dense output and events: only end-point signs are compared"
        rows.append(_row(
            f"ODE-{b}-BEHAV-EVEN-ROOTS-ONE-STEP-EVENTS", ["NUM-031"],
            f"HO, DOP853, {PREC_TEXT[b]}, rtol = atol = 1e-6, event g = (t - c)^2 - 2^-20 with c "
            "= 1001/1000 rounded to the backend (roots c +- 2^-10, inside one step): number of "
            "reported events",
            one["count"], "events", source=f"{lim}; the model ({model_ref()}) places both roots "
            "in one step.", tolerance={"abs": 0},
            rationale="Exact: the documented limitation (an even number of roots inside one step "
            "is not detected), shown as a behaviour row (NUM-031).",
            notes="class: exact (a documented limitation).",
        ))  # fmt: skip
        rows.append(_row(
            f"ODE-{b}-BEHAV-EVEN-ROOTS-HMAX-EVENTS", ["NUM-031"],
            f"as ODE-{b}-BEHAV-EVEN-ROOTS-ONE-STEP-EVENTS with h_max = 2^-11: number of "
            "reported events",
            hmax["count"], "events", source=f"{lim}; h_max bounds the risk; model: "
            f"{model_ref()}.", tolerance={"abs": 0},
            rationale="Exact: with h_max below the root spacing both roots are found.",
            notes="class: exact.",
        ))  # fmt: skip
    return rows


def _sens_row(  # noqa: PLR0913 - the row's fields and an optional band
    backend: str,
    vid: str,
    quantity: str,
    value: float,
    *,
    extra: str = "",
    band: tuple[float, str] | None = None,
) -> Row:
    if band is None:
        band = (
            up(MARGIN * value) if value > 0 else 0.0,
            CALIBRATED_RATIONALE + " The accuracy of Phi and S is not controlled under the "
            "default (ADR-0012, Consequences); the band records it.",
        )
    return _row(
        vid, ["NUM-032"], quantity, 0, "dimensionless",
        source=f"Calibrated on {model_ref()}.",
        tolerance={"abs": band[0]}, rationale=band[1],
        notes=f"class: calibrated. Model: {short(value)}.{extra}" + _dd_note(backend),
    )  # fmt: skip


def fd_band(backend: str, value: float, steps: int, ymax: float) -> float:
    """Band of a -FD-ERR row: MARGIN x the model plus the rounding floor (:data:`FD_RATIONALE`)."""
    eps = 2.0 ** -om.EPS_BITS[backend]
    floor = FD_RUNS * math.sqrt(steps) * eps * ymax / float(FD_DELTA[backend])
    return up(MARGIN * value + floor)


def sensitivity_rows(res: Mapping[str, dict[str, Any]]) -> list[Row]:
    """Phi, dy/d omega, det Phi, composition and frozen-step differences (NUM-032)."""
    rows: list[Row] = []
    for b in BACKENDS:
        for m in om.Method:
            tol = RUN_TOL[(b, m)]
            base = f"ODE-{b}-{m.value}"
            run = f"{m.value}, {PREC_TEXT[b]}, rtol = atol = {tol:g}, sensitivities excluded "
            run += "from the error norm (the default)"

            for pid in PHI_PROBLEMS:
                r = res[f"phi|{base}-{pid}|{b}|{m.value}"]
                p = op.BY_ID[pid]
                rows.append(_sens_row(b,
                    f"{base}-{pid}-PHI-ERR",
                    f"{run}, {pid} over [{p.t0}, {p.t_end}]: max_ij |Phi_ij - Phi_ij(t_end)| / "
                    f"max(1, |Phi_ij(t_end)|) against the closed form (ODE-REF-{pid}-PHI*)",
                    r["phi"],
                ))  # fmt: skip
                if "dydp" in r:
                    rows.append(_sens_row(b,
                        f"{base}-{pid}-DYDP-ERR",
                        f"{run}, {pid}: max_i |S_i - dy_i/d omega| / max(1, |dy_i/d omega|) at "
                        f"t_end against the closed form (ODE-REF-{pid}-DYDP*)", r["dydp"],
                    ))  # fmt: skip
                if "det" in r:
                    rows.append(_sens_row(b,
                        f"{base}-{pid}-DET-ERR",
                        f"{run}, {pid} (Hamiltonian): |det Phi(t_end, t0) - 1|", r["det"],
                    ))  # fmt: skip
            r = res[f"phi-incl|{base}-LIN3|{b}|{m.value}"]
            rows.append(_sens_row(b,
                f"{base}-LIN3-PHI-INCL-ERR",
                f"as {base}-LIN3-PHI-ERR with the sensitivities included in the error norm "
                "(Included)", r["phi"],
            ))  # fmt: skip
            r = res[f"compose|{base}-HO|{b}|{m.value}"]
            rows.append(_sens_row(b,
                f"{base}-HO-COMPOSE-ERR",
                f"{run}, HO: max_ij |Phi(10, 0) - Phi(10, 5) Phi(5, 0)|_ij, the three matrices "
                "from separate runs (0 to 10; 0 to 5; 5 to 10 from the computed y(5))",
                r["compose"],
            ))  # fmt: skip
            for pid in FD_PROBLEMS:
                r = res[f"fd|{base}-{pid}|{b}|{m.value}"]
                p = op.BY_ID[pid]
                d = FD_DELTA[b]
                vid = f"{base}-{pid}-FD-ERR"
                rows.append(_sens_row(b,
                    vid,
                    f"{run}, {pid} over [{p.t0}, {p.t_end}]: max_ij |Phi_ij - (y_i(y0 + delta "
                    f"e_j) - y_i(y0)) / delta| with delta = 2^-{d.denominator.bit_length() - 1} "
                    "and the accepted step sequence of the run frozen (forward differences of "
                    "the numerical solution)", r["fd"],
                    extra=f" Steps: {r['steps']}. Y: {short(r['ymax'])}.",
                    band=(fd_band(b, r["fd"], r["steps"], r["ymax"]), fd_rationale(vid)),
                ))  # fmt: skip
                rows[-1] |= {"retrieved": FD_RETRIEVED, "verified_by": FD_VERIFIED}
    return rows


def behaviour_rows(res: Mapping[str, dict[str, Any]]) -> list[Row]:
    """Behaviour rows the model reaches (NUM-030 (d), API-009), checked on the model."""
    rows: list[Row] = []
    for b in BACKENDS:
        for name, (setup, spec) in BEHAVIOUR_TEXT.items():
            r = res[f"behaviour|{name}|{b}|DOPRI5"]
            if not _expected(name, r):
                msg = f"behaviour {name} {b}: {r}"
                raise ValueError(msg)
            # A setup that states both tolerances (ULP-REMAINDER: 1e-3) carries no default clause.
            tols = "" if "rtol = atol" in setup else f", rtol = atol = {BEH_TOL[b]:g} unless stated"
            rows.append(_row(
                f"ODE-{b}-BEHAV-{name}-MISMATCHES", ["NUM-030", "API-009"],
                f"{setup}, {PREC_TEXT[b]}{tols}: 1 if the run does not end with {spec}, else 0",
                0, "runs", source=f"ADR-0012, Error control and API (terminations); the model "
                f"({model_ref()}) shows it.", tolerance={"abs": 0}, rationale=EXACT_RATIONALE,
                notes=f"class: exact. Model: {r['termination']} at t = {r['t']!r}, accepted "
                f"{r['accepted']}, "
                f"rejected {r['rejected']}, evaluations {r['evals']}.",
            ))  # fmt: skip
            if name.startswith("BACKWARD"):
                rows.append(_row(
                    f"ODE-{b}-BEHAV-{name}-ERR", ["NUM-030"],
                    f"{setup}, {PREC_TEXT[b]}, rtol = atol = {BEH_TOL[b]:g}: |y(0) - y_ref(0)| / "
                    "tol, y_ref the logistic solution through the rounded y(10) (backward, the "
                    "logistic amplifies an error by y(0)(1 - y(0)) / (y(10)(1 - y(10))), about "
                    "5.5e3, so the bound is large in units of tol)",
                    0, "tolerance", source=f"Calibrated on {model_ref()}.",
                    tolerance={"abs": up(MARGIN * r["err"] / BEH_TOL[b])},
                    rationale=CALIBRATED_RATIONALE,
                    notes=f"class: calibrated. Model: {short(r['err'] / BEH_TOL[b])}."
                    + _dd_note(b),
                ))  # fmt: skip
    return rows


SPEC_ROWS: tuple[tuple[str, Sequence[str], str], ...] = (
    (
        "BEHAV-RHS-FAILED",
        ["NUM-030", "API-009"],
        "y' = -y on [0, 1] whose rhs reports Failed for t > 1/2, each method: 1 if a run does "
        "not end "
        "with RhsFailed at the last accepted t <= 1/2 with y the last accepted state",
    ),
    (
        "BEHAV-JAC-FAILED",
        ["NUM-032", "API-009"],
        "HO with sensitivities whose jac reports Failed for t > 1/2, each method: 1 if a run "
        "does not "
        "end with RhsFailed at the last accepted t <= 1/2",
    ),
    (
        "BEHAV-TERMINAL-EVENT",
        ["NUM-031", "API-009"],
        "LOGI with the event y = 3/4 (rising) terminal, each method and the tolerance of "
        "ODE-*-LOGI-EVENTS: 1 if a run does not end with TerminalEvent at a t bit-identical to the "
        "time the same event reports as non-terminal, with y the interpolated state there",
    ),
    (
        "BEHAV-EVENT-TIES",
        ["NUM-031"],
        "HO with two identical event functions y_0 (indices 0 and 1), each method: 1 if the "
        "reports "
        "of a crossing are not in index order (0, then 1) at bit-identical times",
    ),
    (
        "BEHAV-WRONG-LENGTH",
        ["API-009"],
        "y, a per-component tolerance, Phi/S or the workspace one element short of its required "
        "length, each method: 1 if a run does not end with InvalidInput without evaluating f",
    ),
    (
        "BEHAV-NONFINITE-INPUT",
        ["API-009"],
        "t0, t_end, y0 or h0 NaN or infinite, h0 = 0 or of the wrong sign, h_min > h_max, each "
        "method: 1 if a run does not end with InvalidInput without evaluating f",
    ),
    (
        "BEHAV-HMIN",
        ["NUM-030", "API-009"],
        "the problem of ODE-*-BEHAV-UNDERFLOW-MISMATCHES with h_min = 1e-3: 1 if a run does not "
        "end "
        "with StepSizeUnderflow at the first step whose size would fall below h_min",
    ),
    (
        "INVARIANT-DENSE",
        ["NUM-033", "NUM-031"],
        "every accuracy run of this file with and without dense output: runs whose step "
        "sequence, y "
        "or result fields differ bit for bit",
    ),
    (
        "INVARIANT-OUTPUT-TIMES",
        ["NUM-033", "NUM-031"],
        "every event run of this file with and without 100 requested output times: runs whose step "
        "sequence, y or result fields differ",
    ),
    (
        "INVARIANT-EVENTS",
        ["NUM-033", "NUM-031"],
        "every event run of this file with and without its non-terminal events: runs whose step "
        "sequence, y or result fields differ",
    ),
    (
        "INVARIANT-SENSITIVITIES",
        ["NUM-033", "NUM-032"],
        "every run of HO, LIN3 and LOGI in the sensitivity tolerances of this file with and "
        "without "
        "sensitivities (excluded from the norm): runs whose step sequence or y differ",
    ),
    (
        "INVARIANT-RESUME",
        ["NUM-033"],
        "every accuracy run of this file resumed from a checkpoint after each of its first 5 "
        "accepted "
        "steps: resumed runs whose step sequence, y, Phi, S or result fields differ from the "
        "uninterrupted run",
    ),
    (
        "INVARIANT-CONTROLLER",
        ["NUM-033", "NUM-030"],
        "every accuracy run of this file: runs whose attempted step sizes differ from those "
        "recomputed from the recorded f64 error norms with the constants ODE-CTRL-* by an "
        "independent f64 implementation (the shortened last step checked as t_end - t)",
    ),
    (
        "FMA-SITES",
        ["NUM-033"],
        "mul_add or fma calls in ferro-fidelity-ode outside the sites listed in the crate",
    ),
)


def spec_rows(res: Mapping[str, dict[str, Any]] | None) -> list[Row]:
    """Exact specification rows; the model's invariance evidence where it has some."""
    rows = []
    sens_bad = ctl_bad = 0
    if res is not None:
        for k, r in res.items():
            if k.startswith("invariance|"):
                sens_bad += r["sens_mismatch"]
                ctl_bad += r["ctl_mismatch"]
    for tag, req, quantity in SPEC_ROWS:
        note = "class: exact (a specification; the model does not reach it)."
        if res is not None and tag == "INVARIANT-SENSITIVITIES":
            note = f"class: exact. Model (HO, LIN3, LOGI; every method and backend): {sens_bad}."
        if res is not None and tag == "INVARIANT-CONTROLLER":
            note = (
                "class: exact. Model (HO, LIN3, LOGI; every method and backend, recomputed from "
                f"the constants ODE-CTRL-*): {ctl_bad}."
            )
        rows.append(_row(
            f"ODE-{tag}-MISMATCHES", req, quantity, 0, "runs" if tag != "FMA-SITES" else "calls",
            source="ADR-0012 (Determinism; Dense output and events; Variational augmentation; "
            "API); NUM-033 acceptance.", tolerance={"abs": 0}, rationale=EXACT_RATIONALE,
            notes=note + " Both backends.",
        ))  # fmt: skip
        if tag == "INVARIANT-CONTROLLER":
            # Reworded 2026-12-19: the landing step is checked, not excepted (review of PR #79).
            rows[-1] |= {"retrieved": RUNS_RETRIEVED, "verified_by": RUNS_VERIFIED}
    if res is not None and (sens_bad or ctl_bad):
        msg = f"model invariance: sensitivities {sens_bad}, controller {ctl_bad}"
        raise ValueError(msg)
    return rows


#: The evidence of the rows changed or added after ROADMAP 10.5 (PR #79 review, 2026-12-19): the
#: run-count rows ODE-INVARIANT-*-RUNS and the reworded ODE-INVARIANT-CONTROLLER-MISMATCHES.
RUNS_RETRIEVED = "2026-12-19"
RUNS_VERIFIED = (
    "Generated by `cd tools && uv run python -m vectors_gen ode-vectors --out "
    "../tests/vectors/ode.toml` on 2026-12-19; `vectors_gen ode-verify` (CI job `ode generator`) "
    "regenerates the file byte for byte; tools/tests/test_vectors_gen_ode.py regenerates the "
    "specification rows and recounts the -RUNS rows from the committed rows (run_count_rows)."
)
#: Accepted steps after which ODE-INVARIANT-RESUME-MISMATCHES resumes each run (its text).
RESUME_STEPS = 5
_ACCURACY_ID = re.compile(r"^ODE-(F64|DD)-(DOPRI5|DOP853)-[A-Z0-9]+-T[0-9]+-ERR$")
_EVENTS_ID = re.compile(r"^ODE-(F64|DD)-(DOPRI5|DOP853)-[A-Z0-9]+-EVENTS-COUNT$")
_SENS_ID = re.compile(r"^ODE-(F64|DD)-(DOPRI5|DOP853)-(HO-PHI|LIN3-PHI|LOGI-FD)-ERR$")


def run_count_rows(rows: Sequence[Row]) -> list[Row]:
    """Count from ``rows`` the runs of each ODE-INVARIANT-*-MISMATCHES row.

    Dense output and the controller run every accuracy row; output times and events every
    -EVENTS-COUNT row; sensitivities every HO-PHI, LIN3-PHI and LOGI-FD row; resume every accuracy
    and sensitivity run after each of its first RESUME_STEPS accepted steps.
    """
    ids = [str(r["id"]) for r in rows]
    acc = sum(1 for i in ids if _ACCURACY_ID.match(i))
    ev = sum(1 for i in ids if _EVENTS_ID.match(i))
    sens = sum(1 for i in ids if _SENS_ID.match(i))
    counts = (
        ("DENSE", ["NUM-033", "NUM-031"], acc, "one per accuracy row (-T<nn>-ERR) of this file"),
        ("OUTPUT-TIMES", ["NUM-033", "NUM-031"], ev, "one per -EVENTS-COUNT row of this file"),
        ("EVENTS", ["NUM-033", "NUM-031"], ev, "one per -EVENTS-COUNT row of this file"),
        (
            "SENSITIVITIES", ["NUM-033", "NUM-032"], sens,
            "one per HO-PHI, LIN3-PHI and LOGI-FD -ERR row of this file",
        ),
        (
            "RESUME", ["NUM-033"], RESUME_STEPS * (acc + sens),
            f"{RESUME_STEPS} per accuracy row and per HO-PHI, LIN3-PHI and LOGI-FD -ERR row "
            "(resumed after each of the first accepted steps)",
        ),
        (
            "CONTROLLER", ["NUM-033", "NUM-030"], acc,
            "one per accuracy row (-T<nn>-ERR) of this file",
        ),
    )  # fmt: skip
    out = []
    for tag, req, n, how in counts:
        row = _row(
            f"ODE-INVARIANT-{tag}-RUNS", req,
            f"the number of runs over which ODE-INVARIANT-{tag}-MISMATCHES is counted, both "
            f"backends: {how}", n, "runs",
            source="ADR-0012 (Determinism); NUM-033 acceptance; counted from the rows of this "
            "file.",
            tolerance={"abs": 0}, rationale=EXACT_RATIONALE,
            notes="class: exact. A run list that shrinks or grows fails the test (review of PR "
            "#79).",
        )  # fmt: skip
        out.append(row | {"retrieved": RUNS_RETRIEVED, "verified_by": RUNS_VERIFIED})
    return out


# ---------------------------------------------------------------------------------- file
HEADER = """\
# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
# Pre-registered acceptance vectors of ferro-fidelity-ode (L2), the generic ODE solvers of ADR-0012
# (ROADMAP step 10): DOPRI5 and DOP853 with error control (NUM-030), dense output and events
# (NUM-031), the variational augmentation (NUM-032), determinism (NUM-033) and the API (API-009),
# in f64 and double-double. Committed in ROADMAP 10.2 BEFORE the crate or any implementation exists
# (TST-002). GENERATED: do not edit by hand. `cd tools && uv run python -m vectors_gen ode-vectors
# --out ../tests/vectors/ode.toml` writes it from the merged generator of ROADMAP 10.1
# (tools/vectors_gen/ode_*.py); `vectors_gen ode-verify` (CI job `ode generator`) regenerates it
# byte for byte. EPSILON is Real::EPSILON (2^-52 for f64, 2^-104 for double-double).
#
# Problems (tools/vectors_gen/ode_problems.py; every input a binary64 value): HO (harmonic
# oscillator, omega = 1, [0, 10]), LIN3 (y' = A y, non-normal 3x3, [0, 5]), SQR, ECOS and LOGI
# (scalar closed forms), and LORENZ, BRUSSEL and RIGID (nonlinear, references by mpmath odefun).
# The last three are stated by their own literature with parameters chosen here; they do not claim
# to be the problems of Hairer, Norsett & Wanner I's comparisons, a list ADR-0012 recalled without
# checking the book (renamed in 10.2 from HNW's LRNZ, BRUS, EULR). The Arenstorf orbit and the
# Pleiades are left out as orbit problems (ADR-0001 as amended).
#
# Conventions. -ERR, -TERR rows: value 0, tolerance.abs = the largest admissible measure, in the
# unit stated (for accuracy runs, the error divided by the tolerance). -ORDER rows: value = the
# nominal order, tolerance.abs = the window. -SLOPE rows: value = the model's slope, abs = the band.
# -COUNT, -EVENTS and -MISMATCHES rows: exact. Accuracy runs use rtol = atol = the tolerance of
# their id (T08 = 1e-8), default options and the starting step of ODE-START-*; the error is
# max_i |y_i - y_i(t_end)| / max(1, |y_i(t_end)|). Each row's notes give its class: exact,
# specification, reference or calibrated.
#
# Calibration. Calibrated rows are engineering targets from the model in mpmath at 53 and 106 bits
# (not the Rust implementation; the double-double rows are verified against the Rust when the
# solver lands, 10.3 and 10.4), with the margin of each row's rationale; each records the SHA-256 of
# the model's sources (ode_model.py, ode_problems.py, ode_tableaus.py), which pytest checks. The
# digest set ODE (NUM-033) is pinned when it lands (10.5), in reproducibility-digest.toml.
schema_version = 1
"""

ORDER_KEYS = (
    "id", "requirement", "quantity", "value", "unit", "kind", "source", "citation", "retrieved",
    "tolerance", "tolerance_rationale", "verified_by", "generated_by", "engine", "notes",
)  # fmt: skip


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
    raise TypeError(msg)


def render(rows: Sequence[Row]) -> str:
    """Render the vector file."""
    out = [HEADER]
    for row in rows:
        out.append("\n[[vector]]\n")
        for key in ORDER_KEYS:
            if key in row:
                out.append(f"{key} = {_toml_value(row[key])}\n")
    return "".join(out)


def _references_one(pid: str) -> list[Row]:
    return reference_rows([op.BY_ID[pid]])


def all_rows(workers: int) -> list[Row]:
    """Every row of the file (minutes: the full model and the odefun references)."""
    jobs = all_jobs()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            refs_f = [pool.submit(_references_one, p.pid) for p in op.PROBLEMS]
            coef_f = pool.submit(coefficients)
            res = run_jobs(jobs, workers)
            refs = [r for f in refs_f for r in f.result()]
            coef = coef_f.result()
    else:
        res = run_jobs(jobs, 1)
        refs = reference_rows(op.PROBLEMS)
        coef = coefficients()
    rows = [
        *constant_rows(),
        *coefficient_rows(coef),
        *refs,
        *order_rows(res),
        *accuracy_rows(res, reference_values(refs)),
        *event_rows(res),
        *sensitivity_rows(res),
        *behaviour_rows(res),
        *spec_rows(res),
    ]
    return [*rows, *run_count_rows(rows)]


def reference_values(rows: Sequence[Row]) -> dict[str, list[str]]:
    """Problem -> y(t_end) as 45-digit strings, from the reference rows."""
    out: dict[str, list[str]] = {}
    for p in op.PROBLEMS:
        pat = re.compile(rf"^ODE-REF-{p.pid}-Y[0-9]+$")
        out[p.pid] = [str(r["value"]) for r in rows if pat.match(str(r["id"]))]
        if len(out[p.pid]) != p.dim:
            msg = f"{p.pid}: {len(out[p.pid])} references for dimension {p.dim}"
            raise ValueError(msg)
    return out


def toml_findings(committed: str, fresh: str) -> list[str]:
    """Compare the committed vector file with a regenerated one, line by line."""
    if committed == fresh:
        return []
    old, new = committed.splitlines(), fresh.splitlines()
    for k, (a, b) in enumerate(zip(old, new, strict=False), start=1):
        if a != b:
            return [f"ode.toml:{k}: committed {a!r} != regenerated {b!r}"]
    return [f"ode.toml: committed {len(old)} lines, regenerated {len(new)}"]

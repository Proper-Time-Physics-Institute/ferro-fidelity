# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The figures ADR-0011 states, recomputed and compared (ROADMAP 7.1; TST-006, NUM-021).

ADR-0011 lists the figures it quotes from the generator in one fenced block of type
``adr-figures`` (section "Evidence"), one ``<key> = <value>`` per line. Each value is compared with
the generator's number rounded to the significant digits written (an ``N_T`` value exactly), so a
change of the generator or of the ADR that moves a quoted figure fails ``vectors_gen lsq-verify``
(the full set: the epsilon_T table, Filip, the data-rounding shifts, GLS, the Appendix A ratios
and the operation-count margins) and the pytest check of the cheap figures.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from mpmath import mp, mpf

from vectors_gen import lsq_model as model
from vectors_gen import lsq_nist as nist
from vectors_gen import lsq_problems as probs
from vectors_gen import lsq_reference as ref

Num = Any
ADR = Path(__file__).resolve().parents[2] / "docs" / "adr" / "0011-least-squares.md"
BLOCK_RE = re.compile(r"^```adr-figures\n(?P<body>.*?)^```", re.MULTILINE | re.DOTALL)
#: The sizes of the epsilon_T table of the ADR.
SIZES = ((512, 31), (8300, 31), (12500, 31), (82, 11), (64, 4))


def stated(text: str | None = None) -> dict[str, str]:
    """Return the ADR's ``adr-figures`` block as {key: value text}."""
    body = BLOCK_RE.search(ADR.read_text(encoding="utf-8") if text is None else text)
    if body is None:
        msg = "ADR-0011 has no adr-figures block"
        raise ValueError(msg)
    out = {}
    for line in body.group("body").splitlines():
        if line.strip() and not line.startswith("#"):
            key, value = (part.strip() for part in line.rsplit(" = ", 1))
            out[key] = value
    return out


def matches(text: str, value: Num) -> bool:
    """Whether ``value`` rounded to the significant digits of ``text`` equals ``text``."""
    mantissa = re.split(r"[eE]", text)[0].lstrip("-").replace(".", "").lstrip("0")
    digits = max(len(mantissa), 1)
    with mp.workprec(256):
        return Fraction(mp.nstr(mpf(value), digits, min_fixed=-30, max_fixed=30)) == Fraction(text)


def _q(v: Fraction) -> Num:
    return mpf(v.numerator) / v.denominator


def cheap_values() -> dict[str, Num]:
    """Return N_T, N_T u, epsilon_T, 1/(2 epsilon_T), the Filip, shift and GLS figures."""
    out: dict[str, Num] = {}
    with mp.workprec(256):
        for m, n in SIZES:
            out[f"N_T m={m} n={n}"] = model.n_total(m, n)
            for prec in model.PRECISIONS:
                e = model.eps_t(m, n, prec)
                out[f"N_T u {prec} m={m} n={n}"] = _q(
                    model.n_total(m, n) * model.UNIT_ROUNDOFF[prec]
                )
                out[f"eps_T {prec} m={m} n={n}"] = e
                out[f"1/(2 eps_T) {prec} m={m} n={n}"] = 1 / (2 * e)
        for name in ("Filip", "Longley", "Wampler2"):
            ds = nist.BY_NAME[name]
            text = nist.load(ds).decode("utf-8")
            chk = nist.certificate_check(ds, text)
            for prec in model.PRECISIONS:
                p = nist.rounded_problem(ds, text, prec)
                r = ref.lsq_reference(p, 256, 384, 45)
                route, _ = ref.qr_route(p, 384)
                out[f"{name} {prec} shift"] = nist.rounding_shift(chk.exact.x, route.x)
                if name != "Filip":
                    continue
                e = model.eps_t(p.m, p.n, prec)
                out[f"Filip {prec} kappa2"] = r.kappa2
                out[f"Filip {prec} eps_T"] = e
                out[f"Filip {prec} kappa2 eps_T"] = r.kappa2 * e
                out[f"Filip {prec} n kappa2 eps_T"] = p.n * r.kappa2 * e
                out[f"Filip {prec} norm_r"] = r.norm_r
                out[f"Filip {prec} norm_As norm_xs"] = r.norm_as * r.norm_xs
                out[f"Filip {prec} norm_b"] = r.norm_b
                out[f"Filip {prec} 1/kappa2"] = 1 / r.kappa2
                out[f"Filip {prec} residual term"] = (
                    (r.kappa2 + 1) * r.norm_r / (r.norm_as * r.norm_xs)
                )
                out[f"Filip {prec} W_x"] = ref.forward_unit(
                    r.kappa2, e, r.norm_r, r.norm_as, r.norm_xs
                )
        for kp in probs.kahan_problems():
            run = model.solve_lsq(kp.precision, kp.m, kp.n, kp.a, kp.b)
            tau = _q(model.default_rank_tol(kp.m, kp.n, kp.precision))
            r11 = abs(mpf(run.r_factor[0][0]))
            piv = min(abs(mpf(run.r_factor[j][j])) for j in range(run.rank)) / r11
            out[f"KAHAN {kp.precision} min pivot ratio/tau_r"] = piv / tau
            out[f"KAHAN {kp.precision} sigma_min/sigma_max"] = ref.sigma_ratio(kp.a, kp.m, kp.n)
            out[f"KAHAN {kp.precision} kappa1 estimate eps_T"] = run.cond_estimate * run.eps_t
            out[f"KAHAN {kp.precision} kappa2/kappa1 estimate"] = (
                1 / out[f"KAHAN {kp.precision} sigma_min/sigma_max"] / run.cond_estimate
            )
            out[f"KAHAN {kp.precision} pivot ratio |r_11/r_nn|"] = 1 / piv
        for p in probs.gls_problems():
            if "NOTPD" in p.name or p.precision != "F64":
                continue
            t = ref.gls_terms(p)
            rho = p.name.split("-")[1].removeprefix("RHO")
            out[f"GLS rho={rho} kappa2_V"] = t["kappa2_V"]
            out[f"GLS rho={rho} cond2_RVT"] = t["cond2_RVT"]
            out[f"GLS rho={rho} F64 eps_W"] = t["eps_W_F64"]
            out[f"GLS rho={rho} F64 eps_G"] = t["eps_G_F64"]
    return out


def appendix_values(worst: Mapping[str, float], *, quick: bool) -> dict[str, Num]:
    """Return the Appendix A worst ratios as figures (``appendix`` or ``appendix quick``)."""
    prefix = "appendix quick" if quick else "appendix"
    return {f"{prefix} {k}": mpf(v) for k, v in worst.items()}


def ops_values(runs: Sequence[tuple[Any, Any]]) -> dict[str, Num]:
    """Return the -OPS margins of the model runs (count/F for GLS and large problems, /bound)."""
    gls: list[Fraction] = []
    gls_bound: list[Fraction] = []
    large: list[Fraction] = []
    bound: list[Fraction] = []
    for reg, run in runs:
        if not isinstance(run, model.LsqRun) or not run.ops_formula:
            continue
        f = run.ops_formula
        bound.append(run.ops / model.ops_bound(run.rows_used, reg.problem.n, f))
        if reg.problem.cov is not None:
            gls.append(run.ops / f)
            gls_bound.append(bound[-1])
        elif f > 10**5:
            large.append(run.ops / f)
    return {
        "ops GLS count/F max": _q(max(gls)),
        "ops GLS count/bound max": _q(max(gls_bound)),
        "ops other count/F max (F > 1e5)": _q(max(large)),
        "ops count/bound max": _q(max(bound)),
    }


def findings(
    computed: Mapping[str, Num], *, require_all: bool, text: str | None = None
) -> list[str]:
    """Compare the ADR's figures with ``computed``; with ``require_all``, every figure."""
    out = []
    for key, value in stated(text).items():
        if key not in computed:
            if require_all:
                out.append(f"ADR-0011 figure {key!r} is not computed by the generator")
            continue
        got = computed[key]
        ok = Fraction(int(got)) == Fraction(value) if key.startswith("N_T m=") else (
            matches(value, got))  # fmt: skip
        if not ok:
            with mp.workprec(64):
                out.append(
                    f"ADR-0011 states {key} = {value}; the generator gives {mp.nstr(got, 6)}"
                )
    return out


def render(computed: Mapping[str, Num]) -> list[str]:
    """Return the computed figures as ``key = value`` lines (6 significant digits)."""
    with mp.workprec(64):
        return [f"{k} = {mp.nstr(mpf(v), 6)}" for k, v in computed.items()]

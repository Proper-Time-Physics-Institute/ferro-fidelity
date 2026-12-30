# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Mutation harness of the interpolation generator model (ROADMAP 13.1; ADR-0019; TST-006).

Each mutant replaces one exact text in ``vectors_gen/interp_vectors.py`` (it must occur once), runs
a check with bytecode writing off and every ``__pycache__`` cleared, and the file is restored in a
``finally`` block (checked byte for byte at the end). Families:

* ``behaviour``: model, validation-order, constant and pinning mutants; killed when the interp
  test file (``tests/test_vectors_gen_interp.py``) fails. The validation-order mutants are made
  mechanically: every adjacent pair of each method's tuple in
  :data:`vectors_gen.interp_vectors.ORDER` (the pinned order :func:`validate` runs) is swapped.
* ``count``: mutants that lower a count in a stated bound; killed when ``interp_vectors.verify()``
  (the interval enclosures, not the formula test) reports a finding. EXPECTED_COUNT_SURVIVORS are
  the survivors the ADR-0019 amendment of 2026-12-26 justifies.

Usage: ``uv run python interp_mutants.py [behaviour|count|all] [--only SUBSTRING]``; exit status 1
if a mutant pattern is missing, a behaviour mutant survives, or the count survivors differ from
EXPECTED_COUNT_SURVIVORS. A full run takes about an hour.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SRC = TOOLS / "vectors_gen" / "interp_vectors.py"
TEST = "tests/test_vectors_gen_interp.py"

Mutant = tuple[str, str, str]

BEHAVIOUR: list[Mutant] = [
    (
        "horner value add->sub only",
        "        y = A.add(A.mul(xa, y), A.c(a))\n    return y",
        "        y = A.sub(A.mul(xa, y), A.c(a))\n    return y",
    ),
    (
        "horner add->sub",
        "        y = A.add(A.mul(xa, y), A.c(a))",
        "        y = A.sub(A.mul(xa, y), A.c(a))",
    ),
    (
        "horner_derivs ascending j",
        "        for j in range(min(k, n - i), 0, -1):",
        "        for j in range(1, min(k, n - i) + 1):",
    ),
    (
        "horner_bound 2n-1",
        "        cnt = 2 * n + (1 if j >= 3 else 0)",
        "        cnt = 2 * n - 1 + (1 if j >= 3 else 0)",
    ),
    (
        "lagrange_bound 5n+4",
        "    return gamma(5 * n + 5, e) * s",
        "    return gamma(5 * n + 4, e) * s",
    ),
    (
        "lagrange no exact hit",
        "        if x == xj:\n            return A.c(fj)",
        "        if False:\n            return A.c(fj)",
    ),
    (
        "hermite d=2 doubles",
        "                    c[i] = A.pow2(f, -1)",
        "                    c[i] = A.pow2(f, 1)",
    ),
    (
        "eval_count top",
        "    return 3 * (nn - 1) if k == nn - 1 else 3 * k + 1",
        "    return 3 * nn - 2 if k == nn - 1 else 3 * k + 1",
    ),
    (
        "table DP +3 -> +2",
        "                cnt[i] = 3 + max(cnt[i], cnt[i - 1])",
        "                cnt[i] = 2 + max(cnt[i], cnt[i - 1])",
    ),
    (
        "spline rhs sign",
        "            rhs.append(A.mul(six, A.sub(d[i], d[i - 1])))",
        "            rhs.append(A.mul(six, A.sub(d[i - 1], d[i])))",
    ),
    (
        "thomas u add",
        "        u.append(A.sub(dia[i], A.mul(li, sup[i - 1])))",
        "        u.append(A.add(dia[i], A.mul(li, sup[i - 1])))",
    ),
    ("spline b = h - a", "    b = A.sub(x1, xa)\n    b3", "    b = A.sub(h, a)\n    b3"),
    (
        "bilinear tb = 1 - t",
        "    tb = A.div(A.sub(x1, xa), hx)",
        "    tb = A.sub(A.c(Fraction(1)), t)",
    ),
    ("bilinear_bound g10", "    val = gamma(11, e) * (", "    val = gamma(10, e) * ("),
    (
        "spline_bound g11",
        "        gamma(12, e) * (m0 * b**3 + m1 * a**3) / (6 * hh)",
        "        gamma(11, e) * (m0 * b**3 + m1 * a**3) / (6 * hh)",
    ),
    ("cell tie strict", "        if x >= axis[mid]:", "        if x > axis[mid]:"),
    (
        "validate no zero mult",
        '            return any(m == 0 for m in p["mult"])',
        "            return False",
    ),
    (
        "perturbed no move",
        "        return q * (1 + self.signs.next() * self.bounds[op])",
        "        return q * (1 + 0 * self.signs.next() * self.bounds[op])",
    ),
    (
        "interval half e",
        "            ei = iv.mpf(e.numerator) / iv.mpf(e.denominator)",
        "            ei = iv.mpf(e.numerator) / iv.mpf(2 * e.denominator)",
    ),
    (
        "round tie odd",
        "    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2 == 1):",
        "    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2 == 0):",
    ),
    ("gamma numerator", "    return k * e / (1 - k * e)", "    return k * e / (1 + k * e)"),
    (
        "abs table subtracts",
        "                t[i] = (t[i] + t[i - 1]) / abs(z[i] - z[i - d])",
        "                t[i] = abs(t[i] - t[i - 1]) / abs(z[i] - z[i - d])",
    ),
    (
        "eta gamma3",
        "    eta = g2 + g4 * (1 + g2) / (1 - g1)",
        "    eta = g2 + gamma(3, e) * (1 + g2) / (1 - g1)",
    ),
    ("dd div row is mul", '    "div": "REAL-DD-DIV-REL-ERR",', '    "div": "REAL-DD-MUL-REL-ERR",'),
    ("weight range ignored", "            return _weights_bad(nodes)", "            return False"),
    (
        "ell subnormal ignored",
        "        low = low or abs(ell) < floor",
        "        low = False",
    ),
    (
        "ell final product only",
        "        low = low or abs(ell) < floor",
        "        low = abs(ell) < floor",
    ),
    ("ell floor 1e-200", '    floor = ELL_FLOOR[p.get("backend", "F64")]', "    floor = 1e-200"),
    (
        "ell floor halved",
        '    floor = ELL_FLOOR[p.get("backend", "F64")]',
        '    floor = ELL_FLOOR[p.get("backend", "F64")] / 2',
    ),
    (
        "ell dd floor is f64",
        '    floor = ELL_FLOOR[p.get("backend", "F64")]',
        '    floor = ELL_FLOOR["F64"]',
    ),
    ("target factor 3", "TARGET_FACTOR = 4", "TARGET_FACTOR = 3"),
    (
        "hermite eval ascending j",
        "        for j in range(min(k, nn - 1 - lv), 0, -1):",
        "        for j in range(1, min(k, nn - 1 - lv) + 1):",
    ),
    ("bilinear partial g7", "    fx = gamma(8, e) * (", "    fx = gamma(7, e) * ("),
    ("MAX_FACT_F64 169", "MAX_FACT_F64 = 170", "MAX_FACT_F64 = 169"),
    ("MAX_FACT_F64 171", "MAX_FACT_F64 = 170", "MAX_FACT_F64 = 171"),
    (
        "EXACT_FACT F64 21",
        'EXACT_FACT = {"F64": 22, "DD": 36}',
        'EXACT_FACT = {"F64": 21, "DD": 36}',
    ),
    (
        "EXACT_FACT DD 37",
        'EXACT_FACT = {"F64": 22, "DD": 36}',
        'EXACT_FACT = {"F64": 22, "DD": 37}',
    ),
    (
        "weight floor only zero",
        "        if abs(w) < FLOOR_F64 or not math.isfinite(w)",
        "        if w == 0.0 or not math.isfinite(w)",
    ),
    (
        "sum check dropped",
        "    return not math.isfinite(tot) or not math.isfinite(ell * tot)  # the sum or the result",  # noqa: E501
        "    return False  # the sum or the result",
    ),
    (
        "pattern alt dropped",
        'PATTERNS = ("plus", "minus", "alt", "r0", "r1", "r2", "r3", "u0", "u1")',
        'PATTERNS = ("plus", "minus", "r0", "r1", "r2", "r3", "u0", "u1")',
    ),
    ("samples 32", "SAMPLES = 64", "SAMPLES = 32"),
    (
        "spline remainder 4/384",
        "rows.append(Truncation(tid, obs, mpf(5) / 384 * (xs[1] - xs[0]) ** 4 * d4))",
        "rows.append(Truncation(tid, obs, mpf(6) / 384 * (xs[1] - xs[0]) ** 4 * d4))",
    ),
    (
        "bilinear remainder /4",
        'rows.append(Truncation("TRUNC-BILINEAR-SINCOS", obs, (hx**2 + hy**2) / 8))',
        'rows.append(Truncation("TRUNC-BILINEAR-SINCOS", obs, (hx**2 + hy**2) / 4))',
    ),
    (
        "exp dmax 3",
        'lag("TRUNC-LAGRANGE-EXP-CHEB-8", mpmath.exp, cheb8, mpmath.e)',
        'lag("TRUNC-LAGRANGE-EXP-CHEB-8", mpmath.exp, cheb8, mpf(3))',
    ),
    (
        "hermite remainder 7!",
        "            rem = max(rem, abs(_node_prod(z, x)) / mpmath.factorial(8))",
        "            rem = max(rem, abs(_node_prod(z, x)) / mpmath.factorial(7))",
    ),
]

COUNT: list[Mutant] = [
    (
        "moment bound |M| without dm",
        "    m0, m1 = abs(mom[i]) + dm, abs(mom[i + 1]) + dm",
        "    m0, m1 = abs(mom[i]), abs(mom[i + 1])",
    ),
    (
        "horner 2n->2n-1",
        "        cnt = 2 * n + (1 if j >= 3 else 0)",
        "        cnt = 2 * n - 1 + (1 if j >= 3 else 0)",
    ),
    ("horner j>=3 +1 dropped", "        cnt = 2 * n + (1 if j >= 3 else 0)", "        cnt = 2 * n"),
    ("lagrange 5n+4", "    return gamma(5 * n + 5, e) * s", "    return gamma(5 * n + 4, e) * s"),
    (
        "hermite DP +3 -> +2",
        "                cnt[i] = 3 + max(cnt[i], cnt[i - 1])",
        "                cnt[i] = 2 + max(cnt[i], cnt[i - 1])",
    ),
    (
        "hermite DP confluent 1 -> 0",
        "                cnt[i] = 0 if d <= 2 else 1",
        "                cnt[i] = 0",
    ),
    (
        "hermite eval top -1",
        "    return 3 * (nn - 1) if k == nn - 1 else 3 * k + 1",
        "    return 3 * (nn - 1) - 1 if k == nn - 1 else 3 * k + 1",
    ),
    (
        "hermite eval 3k",
        "    return 3 * (nn - 1) if k == nn - 1 else 3 * k + 1",
        "    return 3 * (nn - 1) if k == nn - 1 else 3 * k",
    ),
    (
        "hermite j>=3 +1 dropped",
        "            cnt = tc[kk] + eval_count(kk, nn) + (1 if j >= 3 else 0)",
        "            cnt = table_count(kk) + eval_count(kk, nn)",
    ),
    ("eta no g2", "    eta = g2 + g4 * (1 + g2) / (1 - g1)", "    eta = g4 * (1 + g2) / (1 - g1)"),
    (
        "eta g4->g3",
        "    eta = g2 + g4 * (1 + g2) / (1 - g1)",
        "    eta = g2 + gamma(3, e) * (1 + g2) / (1 - g1)",
    ),
    (
        "eta g4->g1",
        "    eta = g2 + g4 * (1 + g2) / (1 - g1)",
        "    eta = g2 + g1 * (1 + g2) / (1 - g1)",
    ),
    ("3eta->eta", "(2 * big_r + 3 * eta * norm_m)", "(2 * big_r + eta * norm_m)"),
    ("no 1-3eta", "/ (1 - 3 * eta)", "/ 1"),
    ("2R->R", "(2 * big_r + 3 * eta * norm_m)", "(big_r + 3 * eta * norm_m)"),
    (
        "R g5->g4",
        "        big_r = max(big_r, g5 * rho / dii)",
        "        big_r = max(big_r, g4 * rho / dii)",
    ),
    (
        "R g5->g1",
        "        big_r = max(big_r, g5 * rho / dii)",
        "        big_r = max(big_r, g1 * rho / dii)",
    ),
    (
        "s 12->11",
        "        gamma(12, e) * (m0 * b**3 + m1 * a**3) / (6 * hh)",
        "        gamma(11, e) * (m0 * b**3 + m1 * a**3) / (6 * hh)",
    ),
    (
        "s 8->7",
        "        + gamma(8, e) * (y0 / hh + m0 * hh / 6) * b",
        "        + gamma(7, e) * (y0 / hh + m0 * hh / 6) * b",
    ),
    (
        "s 7->6",
        "        + gamma(7, e) * (y1 / hh + m1 * hh / 6) * a",
        "        + gamma(6, e) * (y1 / hh + m1 * hh / 6) * a",
    ),
    (
        "s' 9->8",
        "        gamma(9, e) * (m1 * a**2 + m0 * b**2) / (2 * hh)",
        "        gamma(8, e) * (m1 * a**2 + m0 * b**2) / (2 * hh)",
    ),
    (
        "s' data 5->4",
        "        + gamma(5, e) * abs(ys[i + 1] - ys[i]) / hh",
        "        + gamma(4, e) * abs(ys[i + 1] - ys[i]) / hh",
    ),
    (
        "s' t3 5->4",
        "        + gamma(5, e) * (m1 + m0) * hh / 6",
        "        + gamma(4, e) * (m1 + m0) * hh / 6",
    ),
    (
        "s'' 5->4",
        "    bs2 = gamma(5, e) * (m0 * b + m1 * a) / hh",
        "    bs2 = gamma(4, e) * (m0 * b + m1 * a) / hh",
    ),
    (
        "s dM coef halved",
        "        + dm * ((b**3 + a**3) / (6 * hh) + hh * (a + b) / 6)",
        "        + dm * ((b**3 + a**3) / (6 * hh) + hh * (a + b) / 6) / 2",
    ),
    (
        "s' dM coef halved",
        "        + dm * ((a**2 + b**2) / (2 * hh) + hh / 3)",
        "        + dm * ((a**2 + b**2) / (2 * hh) + hh / 3) / 2",
    ),
    (
        "s'' dM coef halved",
        "    bs2 = gamma(5, e) * (m0 * b + m1 * a) / hh + dm * (a + b) / hh",
        "    bs2 = gamma(5, e) * (m0 * b + m1 * a) / hh + dm * (a + b) / hh / 2",
    ),
    ("bilinear 11->10", "    val = gamma(11, e) * (", "    val = gamma(10, e) * ("),
    ("bilinear fx 8->7", "    fx = gamma(8, e) * (", "    fx = gamma(7, e) * ("),
    ("bilinear fy 8->7", "    fy = gamma(8, e) * (", "    fy = gamma(7, e) * ("),
    (
        "hermite DP max -> min",
        "                cnt[i] = 3 + max(cnt[i], cnt[i - 1])",
        "                cnt[i] = 3 + min(cnt[i], cnt[i - 1])",
    ),
    (
        "unit DD = mul row",
        "    return max(op_bounds(backend).values())",
        "    return op_bounds(backend)['mul']",
    ),
]

#: Count mutants the amendment justifies (conservative +1s; delta_M's norm-inequality ingredients;
#: the second-order gamma * delta_M terms of the |M| + delta_M substitution).
EXPECTED_COUNT_SURVIVORS = frozenset(
    {
        "moment bound |M| without dm",
        "horner j>=3 +1 dropped",
        "hermite j>=3 +1 dropped",
        "eta g4->g3",
        "no 1-3eta",
        "2R->R",
        "R g5->g4",
        "s dM coef halved",
        "s' dM coef halved",
        "s'' dM coef halved",
    }
)


def order_mutants(text: str) -> list[Mutant]:
    """Swap every adjacent pair of each method's pinned order in ``ORDER``."""
    out = []
    start = text.index("ORDER: dict[str, tuple[str, ...]] = {")
    end = text.index("}  # fmt: skip", start)
    for line in text[start:end].split("\n")[1:]:
        m = re.match(r'^\s*"(?P<meth>\w+)": \((?P<body>[^)]*)\),', line)
        if not m:
            continue
        names = [n.strip().strip('"') for n in m["body"].split(",")]
        for i in range(len(names) - 1):
            swapped = [*names[:i], names[i + 1], names[i], *names[i + 2 :]]
            new = line.replace(m["body"], ", ".join(f'"{n}"' for n in swapped))
            out.append((f"order {m['meth']} {names[i]} <-> {names[i + 1]}", line, new))
    return out


def clear() -> None:
    """Remove every __pycache__ under tools/."""
    for d in TOOLS.rglob("__pycache__"):
        shutil.rmtree(d, ignore_errors=True)


def killed(family: str) -> bool:
    """Run the family's check on the current (mutated) source; True if it fails."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if family == "behaviour":
        cmd = ["uv", "run", "pytest", "-q", "-x", "-p", "no:cacheprovider", TEST]
    else:
        prog = "import sys; from vectors_gen import interp_vectors as m; "
        prog += "sys.exit(1 if m.verify() else 0)"
        cmd = ["uv", "run", "python", "-B", "-c", prog]
    run = subprocess.run(cmd, cwd=TOOLS, env=env, capture_output=True, check=False)  # noqa: S603
    return run.returncode != 0


def main() -> int:
    """Run the selected families; return the exit status."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("family", nargs="?", default="all", choices=["behaviour", "count", "all"])
    ap.add_argument("--only", default="", help="run only mutants whose name contains this")
    args = ap.parse_args()
    orig = SRC.read_text(encoding="utf-8")
    fams = ["behaviour", "count"] if args.family == "all" else [args.family]
    plan = []
    for fam in fams:
        muts = BEHAVIOUR + order_mutants(orig) if fam == "behaviour" else COUNT
        plan += [(fam, m) for m in muts if args.only in m[0]]
    bad = 0
    survivors = set()
    try:
        for fam, (name, a, b) in plan:
            if orig.count(a) != 1:
                print(f"{fam} {name}: PATTERN x{orig.count(a)}", flush=True)
                bad += 1
                continue
            SRC.write_text(orig.replace(a, b), encoding="utf-8")
            clear()
            dead = killed(fam)
            print(f"{fam} {name}: {'killed' if dead else 'SURVIVED'}", flush=True)
            if not dead:
                survivors.add((fam, name))
    finally:
        SRC.write_text(orig, encoding="utf-8")
        clear()
    if SRC.read_text(encoding="utf-8") != orig:
        print("source not restored", file=sys.stderr)
        return 1
    beh = {n for f, n in survivors if f == "behaviour"}
    cnt = {n for f, n in survivors if f == "count"}
    bad += len(beh)
    if "count" in fams and not args.only and cnt != EXPECTED_COUNT_SURVIVORS:
        print(f"count survivors differ: {sorted(cnt ^ EXPECTED_COUNT_SURVIVORS)}")
        bad += 1
    print(f"{len(plan)} mutants; survivors: behaviour {sorted(beh)}, count {sorted(cnt)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

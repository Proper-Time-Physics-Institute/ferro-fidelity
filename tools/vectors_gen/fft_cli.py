# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The ``fft-*`` modes of ``python -m vectors_gen`` (ROADMAP 8.1; ADR-0015; TST-006).

Nothing these modes write is committed in 8.1; ROADMAP 8.2 registers ``tests/vectors/fft.toml``
and the golden tables from them.

* ``fft-tables [--backend B] [--n N] [--small] [--out F]``: the golden DFT table: for every
  backend, registered length, signal and index, the exactly representable input (hex words) and
  the exact DFT (:func:`vectors_gen.fft_model.reference`, REF_BITS bits, printed on the grid
  2^-GRID_BITS max|X|, so exact zeros print as 0).
* ``fft-plans [--small]``: per backend and length: m, G_n (exact B, checked against the review
  table), the measured twiddle and chirp errors mu against their bound, beta against its bound,
  the no-overflow limit, and the f64 replay at the limit (finite) and the smallest power-of-two
  multiple of it that overflows (the worst-case input of ADR-0015).
* ``fft-model [--small] [--jobs N]``: the calibration model, correctly rounded and with every
  double-word operation at its bound (sampled sign patterns: lower bounds), forward and round trip,
  against the stated bounds; the engineering target 4 x the model rounded up to two digits.
* ``fft-bounds``: the stated bounds per backend and length (Theorem 24.2; the Bluestein bound in
  full and to first order; the reference's own bound).
* ``fft-verify [--small] [--jobs N]``: every check: the reference against direct summation
  (every index up to n = 64, else 0, 1, n - 1 and 16 seeded indices) and Parseval's identity, G_n
  against its lower bound and the review table, mu and beta within their bounds, every model run
  within the stated bounds, the f64 replay finite at the no-overflow limit, no value below the
  normal range (f64: every product and the 2^-log2 m scale; double-double: every model result
  below 2^-960) for the registered signals and lengths, and the table byte-identical when generated
  twice.
* ``fft-vectors [--jobs N] [--full-out F]``: write ``tests/vectors/fft.toml`` and the committed
  golden table ``tests/vectors/golden/fft_transforms.csv`` (ROADMAP 8.2,
  :mod:`vectors_gen.fft_vectors`); the full table, pinned by FFT-GOLDEN-FULL-ROWS, is generated
  to pin it and written to ``--full-out`` if given.
* ``fft-vectors-verify [--jobs N] [--full DIR]``: regenerate both files and compare them byte for
  byte (the full table's pin included, so the full table is regenerated too), check the committed
  table is the full table's rows with n <= 128, and write the full table to ``DIR`` if given
  (ROADMAP 8.3's Rust test reads it there).
"""

from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath
from mpmath import mp, mpf, nstr

from vectors_gen import fft_model as fm

#: Golden values are printed on the grid 2^-GRID_BITS max|X| (exact zeros print as 0).
GRID_BITS = 256
#: Significant digits of the golden values.
DIGITS = 40
#: Agreement required between the reference and direct summation, relative to max|X|.
DIRECT_TOL_BITS = 280
#: Largest length summed directly at every index (larger: 0, 1, n - 1 and seeded indices).
DIRECT_ALL = 64
#: Note of the f64 model lines: its at-bound runs move only the plan's double-double values.
F64_NOTE = "; f64 moves only the plan's double-double theta and sin_cos)"
#: Seeded indices summed directly above DIRECT_ALL.
DIRECT_SAMPLES = 16
#: Signals checked by direct summation (every signal is checked by Parseval's identity).
DIRECT_SIGNALS = ("data", "tone_off", "chirp")


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``fft-*`` subcommands to a subparsers object."""
    tab = sub.add_parser("fft-tables", help="golden DFT table (ROADMAP 8.1)")
    tab.add_argument("--backend", choices=fm.BACKENDS, help="one backend only")
    tab.add_argument("--n", type=int, help="one length only")
    tab.add_argument("--small", action="store_true", help="the pytest subset of lengths")
    tab.add_argument("--out", type=Path, help="output file (default: standard output)")
    pla = sub.add_parser("fft-plans", help="G_n, mu, beta and the no-overflow limits")
    pla.add_argument("--small", action="store_true", help="the pytest subset of lengths")
    mod = sub.add_parser("fft-model", help="the ADR-0015 calibration model")
    mod.add_argument("--small", action="store_true", help="the pytest subset of lengths")
    mod.add_argument("--jobs", type=int, default=1, help="worker processes")
    sub.add_parser("fft-bounds", help="the stated bounds per backend and length")
    ver = sub.add_parser("fft-verify", help="every FFT generator check (ROADMAP 8.1)")
    ver.add_argument("--small", action="store_true", help="the pytest subset")
    ver.add_argument("--jobs", type=int, default=1, help="worker processes")
    vec = sub.add_parser("fft-vectors", help="write tests/vectors/fft.toml and its table (8.2)")
    vec.add_argument("--jobs", type=int, default=1, help="worker processes")
    vec.add_argument("--full-out", type=Path, help="also write the full table to this file")
    vv = sub.add_parser("fft-vectors-verify", help="regenerate fft.toml and its tables (8.2)")
    vv.add_argument("--jobs", type=int, default=1, help="worker processes")
    vv.add_argument(
        "--full", type=Path, help="write the regenerated full table into this directory"
    )


def _hex(a: fm.BF) -> tuple[str, str]:
    """Return a value of at most 106 bits as hi and lo binary64 hex words."""
    hi = fm.to_float(a)
    lo = fm.to_float(fm.exact_add(a, fm.neg(fm.from_float(hi))))
    return hi.hex(), lo.hex()


def _golden(v: fm.BF, grid: mpf) -> str:
    with mp.workprec(fm.REF_BITS + 16):
        x = fm.to_mpf(v)
        if grid == 0:
            return "0"
        r = mpmath.nint(x / grid) * grid
        return "0" if r == 0 else nstr(r, DIGITS, strip_zeros=False)


TABLE_SPDX = """\
# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""


def table_text(source_sha: str, backends: Sequence[str], small: bool, only_n: int | None) -> str:
    """Return the golden DFT table (CSV with a provenance header)."""
    lines = [
        *TABLE_SPDX.splitlines(),
        "# Golden table generated by tools/vectors_gen; never edit by hand (TST-006, ADR-0015).",
        "# format: ferro-fidelity-fft-csv/1",
        f"# generator_source_sha256: {source_sha}",
        f"# reference: radix-2 or Bluestein at {fm.REF_BITS} bits with correctly rounded "
        "twiddles and chirps; values on the grid 2^-"
        f"{GRID_BITS} max|X|, {DIGITS} significant digits",
        "backend,n,signal,j,x_re_hi,x_re_lo,x_im_hi,x_im_lo,X_re,X_im",
    ]
    for b in backends:
        for n in fm.lengths(b, small):
            if only_n is not None and n != only_n:
                continue
            for name in fm.SIGNALS:
                x = fm.cached_signal(name, n, b)
                ref = fm.cached_reference(name, n, b)
                with mp.workprec(fm.REF_BITS):
                    big = max(
                        (max(abs(fm.to_mpf(r)), abs(fm.to_mpf(i))) for r, i in ref),
                        default=mpf(0),
                    )
                    grid = big * mpf(2) ** -GRID_BITS
                for j in range(n):
                    rh, rl = _hex(x[j][0])
                    ih, il = _hex(x[j][1])
                    lines.append(
                        f"{b},{n},{name},{j},{rh},{rl},{ih},{il},"
                        f"{_golden(ref[j][0], grid)},{_golden(ref[j][1], grid)}"
                    )
    return "\n".join(lines) + "\n"


def direct_indices(n: int) -> list[int]:
    """Return the indices summed directly (all up to DIRECT_ALL, else 0, 1, n - 1 and seeded)."""
    if n <= DIRECT_ALL:
        return list(range(n))
    rng = random.Random(fm.seed_of(f"k:{n}"))  # noqa: S311 - not security
    return sorted({0, 1, n - 1, *(rng.randrange(n) for _ in range(DIRECT_SAMPLES))})


def parseval_error(x: Sequence[tuple[fm.BF, fm.BF]], ref: Sequence[tuple[fm.BF, fm.BF]]) -> mpf:
    """Return |sum|X|^2 - n sum|x|^2| / (n sum|x|^2) of the reference (0 for a zero input)."""
    n = len(x)
    with mp.workprec(fm.DIRECT_BITS):
        ex = sum((fm.to_mpf(a) ** 2 + fm.to_mpf(b) ** 2 for a, b in x), mpf(0))
        eX = sum((fm.to_mpf(a) ** 2 + fm.to_mpf(b) ** 2 for a, b in ref), mpf(0))
        if ex == 0:
            return eX
        return abs(eX - n * ex) / (n * ex)


def direct_findings(small: bool) -> list[str]:
    """Check the reference against direct summation and Parseval's identity at DIRECT_BITS."""
    found: list[str] = []
    for b in fm.BACKENDS:
        for n in fm.lengths(b, small):
            for name in fm.SIGNALS:
                x = fm.cached_signal(name, n, b)
                ref = fm.cached_reference(name, n, b)
                pe = parseval_error(x, ref)
                with mp.workprec(fm.DIRECT_BITS):
                    if pe > mpf(2) ** -DIRECT_TOL_BITS:
                        found.append(f"reference {b} n={n} {name}: Parseval off by {nstr(pe, 3)}")
                if name not in DIRECT_SIGNALS:
                    continue
                with mp.workprec(fm.DIRECT_BITS):
                    big = max(max(abs(fm.to_mpf(r)), abs(fm.to_mpf(i))) for r, i in ref)
                    tol = big * mpf(2) ** -DIRECT_TOL_BITS
                    for k in direct_indices(n):
                        dr, di = fm.direct_dft(x, k)
                        err = max(abs(fm.to_mpf(ref[k][0]) - dr), abs(fm.to_mpf(ref[k][1]) - di))
                        if err > tol:
                            found.append(f"reference {b} n={n} {name} k={k}: off by {nstr(err, 3)}")
    return found


def plan_lines(small: bool) -> tuple[list[str], list[str]]:
    """Return the plan measures (one line per backend and length) and their findings."""
    lines: list[str] = []
    found: list[str] = []
    for b in fm.BACKENDS:
        c = fm.constants(b)
        for n in fm.lengths(b, small):
            plan = fm.make_plan(n, b)
            mtw, mch = fm.mu_measured(n, b)
            line = f"FFT-PLAN {b} n={n} m={plan.m} mu_tw={nstr(mtw, 4)} mu_ch={nstr(mch, 4)}"
            line += f" mu_bound={nstr(c.mu, 4)}"
            if max(mtw, mch) > c.mu:
                found.append(f"{b} n={n}: twiddle/chirp error {nstr(max(mtw, mch), 4)} > mu bound")
            if fm.is_pow2(n):
                lim, down = fm.input_limit(plan, mpf(0))
            else:
                g = fm.g_n(n)
                beta = fm.beta_measured(plan)
                bb = fm.beta_bound(n, b)
                lim, down = fm.input_limit(plan, beta)
                line += f" G_n={nstr(g, 12)} beta={nstr(beta, 4)} beta_bound={nstr(bb, 4)}"
                with mp.workprec(80):
                    if g < mpmath.sqrt(2 - mpf(1) / n):
                        found.append(f"G_{n} = {nstr(g, 6)} below sqrt(2 - 1/n)")
                    if abs(g - mpf(fm.REVIEW_G[n])) > mpf("0.0051"):
                        found.append(
                            f"G_{n} = {nstr(g, 6)} differs from the review's {fm.REVIEW_G[n]}"
                        )
                if beta > bb:
                    found.append(f"{b} n={n}: beta {nstr(beta, 4)} > bound {nstr(bb, 4)}")
            line += f" input_limit={nstr(lim, 17)} ({down.hex()})"
            if b == "F64":
                fin, k = fm.overflow_edge(n)
                line += f" edge_finite={fin} overflow_at=2^{k}*limit"
                if not fin:
                    found.append(f"F64 n={n}: overflow at the no-overflow limit")
            lines.append(line)
    return lines, found


def _task(args: tuple[int, str, str]) -> fm.Run:
    n, b, mode = args
    return fm.model_run(n, b, mode)


def model_runs(small: bool, jobs: int) -> list[fm.Run]:
    """Every model run: correctly rounded, and every double-word operation at its bound."""
    tasks = []
    for b in fm.BACKENDS:
        for n in fm.lengths(b, small):
            tasks.append((n, b, "cr"))
            for pat in fm.PATTERNS[: 2 if small else None]:
                tasks.append((n, b, pat))
    if jobs <= 1:
        return [_task(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(_task, tasks, chunksize=1))


def model_lines(runs: Sequence[fm.Run]) -> tuple[list[str], list[str]]:
    """One line per backend and length (cr and the largest at-bound run), with findings."""
    lines: list[str] = []
    found: list[str] = []
    keys = sorted({(r.backend, r.n) for r in runs}, key=lambda k: (k[0], k[1]))
    for b, n in keys:
        rs = [r for r in runs if (r.backend, r.n) == (b, n)]
        cr = next(r for r in rs if r.mode == "cr")
        worst = max(rs, key=lambda r: (r.forward, r.roundtrip))
        wrt = max(r.roundtrip for r in rs)
        bd = fm.bounds(n, b)
        sampled = len(rs) - 1
        lines.append(
            f"FFT-MODEL {b} n={n} forward cr={nstr(cr.forward, 4)}"
            f" at-bound={nstr(worst.forward, 4)}"
            f" ({worst.mode}, {worst.worst_signal}) target={nstr(fm.target(worst.forward), 2)}"
            f" bound={nstr(bd.forward, 4)} | roundtrip cr={nstr(cr.roundtrip, 4)}"
            f" at-bound={nstr(wrt, 4)} target={nstr(fm.target(wrt), 2)}"
            f" bound={nstr(bd.roundtrip, 4)} | {sampled} sign patterns sampled (lower bound"
            + (F64_NOTE if b == "F64" else ")")
        )
        for r in rs:
            if r.forward > bd.forward:
                found.append(f"{b} n={n} {r.mode}: forward {nstr(r.forward, 4)} > bound")
            if r.roundtrip > bd.roundtrip:
                found.append(f"{b} n={n} {r.mode}: round trip {nstr(r.roundtrip, 4)} > bound")
    return lines, found


def bound_lines() -> list[str]:
    """Return the stated bounds per backend and length."""
    lines = []
    for b in fm.BACKENDS:
        c = fm.constants(b)
        lines.append(
            f"FFT-CONST {b} u={nstr(c.u, 6)} mu={nstr(c.mu, 6)} eta={nstr(c.eta, 6)}"
            f" kappa={nstr(c.kappa, 6)} sigma={nstr(c.sigma, 6)}"
            + (
                " (double-double constants derived from the registered rows, ADR-0015 F-6)"
                if b == "DD"
                else ""
            )
        )
        for n in fm.lengths(b):
            bd = fm.bounds(n, b)
            extra = ""
            if not fm.is_pow2(n):
                g = fm.g_n_upper(n)
                fo = fm.first_order_bluestein(n, c, g, fm.beta_bound(n, b))
                extra = f" first_order={nstr(fo, 6)}"
            lines.append(
                f"FFT-BOUND {b} n={n} forward={nstr(bd.forward, 6)} inverse={nstr(bd.inverse, 6)}"
                f" roundtrip={nstr(bd.roundtrip, 6)}{extra}"
                f" reference={nstr(fm.reference_bound(n), 3)}"
            )
    return lines


def tiny_findings(small: bool) -> list[str]:
    """Check no value falls below the normal range for the registered signals and lengths.

    f64: every product of the replay and the exact 2^-log2(m) scale, below 2^-1022. Double-double:
    every result of the correctly rounded model (forward), below 2^-960 (ADR-0015, no underflow).
    """
    found = []
    for b in fm.BACKENDS:
        for n in fm.lengths(b, small):
            for name in fm.SIGNALS:
                k = fm.tiny_products_f64(n, name) if b == "F64" else fm.tiny_results_dd(n, name)
                if k:
                    found.append(f"{b} n={n} {name}: {k} values below the normal range")
    return found


def run(args: argparse.Namespace, source_sha: str) -> list[str]:  # noqa: PLR0911, PLR0912 - one per mode
    """Execute one ``fft-*`` mode; return the findings."""
    if args.cmd == "fft-tables":
        backends = [args.backend] if args.backend else list(fm.BACKENDS)
        text = table_text(source_sha, backends, args.small, args.n)
        if args.out is None:
            sys.stdout.write(text)
        else:
            args.out.write_bytes(text.encode("utf-8"))
        return []
    if args.cmd == "fft-plans":
        lines, found = plan_lines(args.small)
        print("\n".join(lines))
        return found
    if args.cmd == "fft-model":
        lines, found = model_lines(model_runs(args.small, args.jobs))
        print("\n".join(lines))
        return found
    if args.cmd in ("fft-vectors", "fft-vectors-verify"):
        from vectors_gen import fft_vectors as fv  # noqa: PLC0415 - fft_vectors imports this module

        files, full = fv.generate(args.jobs)
        if args.cmd == "fft-vectors":
            fv.write(files)
            if args.full_out is not None:
                args.full_out.write_bytes(full.encode("utf-8"))
            print(f"fft-vectors: wrote {fv.VECTOR_FILE} and {fv.GOLDEN_DIR / fv.TABLE}")
            return []
        found = fv.file_findings(files) + fv.subset_findings(full, files.table)
        if args.full is not None:
            args.full.mkdir(parents=True, exist_ok=True)
            (args.full / fv.FULL_TABLE).write_bytes(full.encode("utf-8"))
        print(f"fft-vectors-verify: {'identical' if not found else f'{len(found)} findings'}")
        return found
    if args.cmd == "fft-bounds":
        print("\n".join(bound_lines()))
        return []
    found = direct_findings(args.small)
    lines, f2 = plan_lines(args.small)
    print("\n".join(lines))
    found += f2
    mlines, f3 = model_lines(model_runs(args.small, args.jobs))
    print("\n".join(mlines))
    found += f3
    found += tiny_findings(args.small)
    for b in fm.BACKENDS:
        bad, worst = fm.reduction_indices(b)
        print(f"FFT-REDUCTION {b}: {bad} plan points with sin_cos index k != 0; "
              f"largest theta.hi/(pi/2) = {worst!r}")  # fmt: skip
        if bad:
            found.append(f"{b}: {bad} plan points reduce with k != 0 (outside SIN-SMALL's domain)")
    t1 = table_text(source_sha, ["F64"], True, 12)
    t2 = table_text(source_sha, ["F64"], True, 12)
    if t1 != t2:
        found.append("fft-tables is not deterministic")
    print(f"fft-verify: {'no finding' if not found else f'{len(found)} findings'}")
    return found

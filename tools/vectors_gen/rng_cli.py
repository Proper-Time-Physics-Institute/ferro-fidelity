# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The ``rng-*`` modes of ``python -m vectors_gen`` (ROADMAP 9.1; ADR-0016; TST-006).

Nothing these modes write is committed in 9.1; ROADMAP 9.2 registers ``tests/vectors/rng.toml``
from them (:mod:`vectors_gen.rng_model` holds the model).

* ``rng-kat``: the six Philox4x64 records of Random123's ``kat_vectors`` (rounds 7 and 10) against
  :func:`~vectors_gen.rng_model.philox4x64`, with the file's provenance.
* ``rng-streams [--small] [--numpy]``: the long-stream cross-check cases: each stream's SHA-256
  against the value recorded from NumPy's ``numpy.random.Philox``; with ``--numpy`` NumPy is run
  again (``uv run --with numpy==2.2.6``) with its counter set to the case's counter - 1 (NumPy
  increments before each block).
* ``rng-keys``: the SplitMix64 key derivation: the reference's known answers, S^-1(S(x)) = x, and
  ``Key::from_seed`` for chosen pairs.
* ``rng-conversions``: per backend and interval the number of values, the smallest and largest,
  the preimage count, and the exactness and membership checks (double-double on the full pair).
* ``rng-integers``: Lemire's Algorithm 5: exhaustive counts on 8-bit words (every s) and 16-bit
  words (chosen s), and the 64-bit thresholds of chosen s.
* ``rng-normal [--small]``: the Box-Muller model per backend: correctly rounded and at the
  registered bounds (every sign pattern, measured at 320 bits), against the stated per-output bound
  rounded up as 9.2 registers it; computed |z| against tail x (1 + bound u) and exact |z| against
  the exact tail; the sqrt(1/2) case at odd multiples of pi/4 checked structurally.
* ``rng-verify [--small] [--numpy]``: every check above; a finding is any mismatch, any value
  outside its interval, any biased count, or a model error above the stated bound.
* ``rng-vectors``: write ``tests/vectors/rng.toml`` and its three golden tables (ROADMAP 9.2,
  :mod:`vectors_gen.rng_vectors`).
* ``rng-vectors-verify``: regenerate the four files and compare them byte for byte (python CI
  job).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
from fractions import Fraction
from typing import Any

from mpmath import nstr

from vectors_gen import rng_model as rm

#: Seeded Box-Muller input pairs per backend (full run, --small).
BM_SEEDED = {"F64": (4000, 40), "DD": (600, 10)}
#: Seeded words per conversion check (full, --small).
CONV_SAMPLES = (20000, 256)


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``rng-*`` subcommands to a subparsers object."""
    sub.add_parser("rng-kat", help="Philox4x64 known-answer vectors (ROADMAP 9.1)")
    st = sub.add_parser("rng-streams", help="long-stream cross-check against NumPy's Philox")
    st.add_argument("--small", action="store_true", help="only the short carry cases")
    st.add_argument("--numpy", action="store_true", help="run NumPy's Philox again")
    sub.add_parser("rng-keys", help="SplitMix64 key derivation")
    sub.add_parser("rng-conversions", help="exact uniform conversions")
    sub.add_parser("rng-integers", help="Lemire's method: exhaustive counts and thresholds")
    no = sub.add_parser("rng-normal", help="the Box-Muller model against its stated bound")
    no.add_argument("--small", action="store_true", help="the pytest subset of inputs")
    ver = sub.add_parser("rng-verify", help="every random-number generator check (9.1)")
    ver.add_argument("--small", action="store_true", help="the pytest subset")
    ver.add_argument("--numpy", action="store_true", help="also run NumPy's Philox")
    sub.add_parser("rng-vectors", help="write tests/vectors/rng.toml and its tables (9.2)")
    sub.add_parser("rng-vectors-verify", help="regenerate rng.toml and its tables (9.2)")


def kat_lines() -> tuple[list[str], list[str]]:
    """Return the known-answer lines and findings."""
    lines = [
        f"RNG-KAT source {rm.KAT_URL} sha256 {rm.KAT_SHA256} retrieved {rm.KAT_RETRIEVED} "
        "(Random123, D. E. Shaw Research, BSD-3-Clause)"
    ]
    for k in rm.KAT:
        got = rm.philox4x64(k.counter, k.key, k.rounds)
        ok = tuple(got) == k.expected
        lines.append(
            f"RNG-KAT line {k.line} Philox4x64-{k.rounds}: "
            + " ".join(f"{w:016x}" for w in got)
            + (" ok" if ok else " MISMATCH")
        )
    return lines, rm.kat_failures()


def _numpy_sha256(case: rm.StreamCase) -> str:
    np: Any = importlib.import_module("numpy")  # optional, only with --numpy

    ctr = rm.counter_add(case.counter, -1)
    g = np.random.Philox(
        key=np.array(case.key, dtype=np.uint64), counter=np.array(ctr, dtype=np.uint64)
    )
    raw = g.random_raw(4 * case.blocks)
    return hashlib.sha256(np.asarray(raw, dtype="<u8").tobytes()).hexdigest()


def stream_lines(small: bool, numpy: bool) -> tuple[list[str], list[str]]:
    """Return the cross-check lines and findings."""
    lines, found = [], []
    for case in rm.STREAM_CASES:
        if small and not case.small:
            continue
        got = rm.stream_case_sha256(case)
        ok = got == case.sha256
        extra = ""
        if numpy:
            np_sha = _numpy_sha256(case)
            extra = " numpy " + ("equal" if np_sha == got else "DIFFERS")
            if np_sha != got:
                found.append(f"stream {case.name}: NumPy's Philox differs")
        lines.append(
            f"RNG-STREAM {case.name} blocks {case.blocks} sha256 {got}"
            + (" ok" if ok else " MISMATCH")
            + extra
        )
        if not ok:
            found.append(f"stream {case.name}: sha256 {got} != recorded {case.sha256}")
    return lines, found


def key_lines() -> tuple[list[str], list[str]]:
    """Return the key-derivation lines and findings."""
    lines = [
        f"RNG-SPLITMIX reference {rm.SPLITMIX_URL} sha256 {rm.SPLITMIX_SHA256} retrieved "
        f"{rm.SPLITMIX_RETRIEVED}; paper {rm.SPLITMIX_PAPER_URL} sha256 {rm.SPLITMIX_PAPER_SHA256}"
    ]
    for x, first, _ in rm.SPLITMIX_REF:
        lines.append(
            f"RNG-SPLITMIX S({x:#018x}) = {rm.splitmix_s(x):#018x} (reference {first:#018x})"
        )
    for seed, stream in ((0, 0), (0, 1), (1, 0), (rm.MASK64, rm.MASK64), (42, 7)):
        k = rm.key_from_seed(seed, stream)
        lines.append(f"RNG-KEY from_seed({seed:#x}, {stream:#x}) = ({k[0]:#018x}, {k[1]:#018x})")
    return lines, rm.splitmix_failures()


def conversion_lines(small: bool) -> tuple[list[str], list[str]]:
    """Return the conversion facts and findings."""
    lines = []
    names = {"co": "[0, 1)", "oc": "(0, 1]", "oo": "(0, 1)"}
    for backend in rm.BITS:
        for interval in rm.INTERVALS:
            count, lo, hi = rm.interval_facts(backend, interval)
            lines.append(
                f"RNG-UNIFORM {backend} {names[interval]}: 2^{count.bit_length() - 1} values, "
                f"smallest {_dyadic(lo)}, largest {_dyadic(hi)}, "
                f"{rm.preimage_count(backend, interval)} input tuples per value"
            )
    s, t = rm.dd_near_one()
    lines.append(
        f"RNG-UNIFORM DD largest [0, 1) value 1 - 2^-106 is the pair ({s!r}, {t!r}): hi = 1.0, "
        "lo < 0; checks use the full pair"
    )
    found = rm.conversion_failures(CONV_SAMPLES[small]) + rm.reduced_preimage_failures()
    if not (s == 1.0 and Fraction(s) + Fraction(t) == 1 - Fraction(1, 1 << 106)):
        found.append("DD 1 - 2^-106 is not (1.0, -2^-106)")
    return lines, found


def _dyadic(x: Fraction) -> str:
    if x in (0, 1):
        return str(x)
    e = x.denominator.bit_length() - 1
    if x.numerator == 1:
        return f"2^-{e}"
    if x.numerator == x.denominator - 1:
        return f"1 - 2^-{e}"
    return f"{x.numerator}/2^{e}"


def integer_lines() -> tuple[list[str], list[str]]:
    """Return the integer-method lines and findings."""
    found = rm.lemire_exhaustive_failures(8, range(1, 256))
    found += rm.lemire_exhaustive_failures(16, rm.LEMIRE_SIZES_16)
    lines = [
        "RNG-LEMIRE exhaustive: 8-bit words, every s in [1, 256); 16-bit words, s in "
        + ", ".join(map(str, rm.LEMIRE_SIZES_16))
    ]
    for s in rm.LEMIRE_SIZES_64:
        lines.append(f"RNG-LEMIRE L = 64 s = {s:#x}: threshold {rm.lemire_threshold(s):#x}")
    return lines, found


def normal_lines(small: bool) -> tuple[list[str], list[str]]:
    """Return the Box-Muller model lines and findings."""
    lines, found = [], []
    for backend in ("F64", "DD"):
        res = rm.box_muller_measure(backend, BM_SEEDED[backend][small])
        bound = rm.stated_bound(backend)
        registered = rm.registered_bound(backend)
        unit = "u" if backend == "F64" else "u^2"
        lines.append(
            f"RNG-NORMAL {backend}: correctly rounded {nstr(res.cr, 4)} {unit}, at the bounds "
            f"{nstr(res.worst, 20)} {unit} ({res.patterns} sign patterns, every pattern), stated "
            f"bound {nstr(bound, 20)} {unit} (registered rounded up: {nstr(registered, 8)}); "
            f"largest |z| computed {nstr(res.largest_z, 20)} (bound tail x (1 + bound u) = "
            f"{nstr(rm.computed_tail_bound(backend), 20)}), exact {nstr(res.largest_ref, 20)} "
            f"(tail of the exact transform {nstr(rm.tail_bound(backend), 20)})"
        )
        if res.worst > registered:
            found.append(f"Box-Muller {backend}: model {res.worst} above the registered bound")
        if res.largest_z > rm.computed_tail_bound(backend):
            found.append(f"Box-Muller {backend}: computed |z| above tail x (1 + bound u)")
        if res.largest_ref > rm.tail_bound(backend):
            found.append(f"Box-Muller {backend}: exact |z| above the exact tail")
    found += rm.sqrt_half_failures()
    lines.append("RNG-NORMAL odd multiples of pi/4: the sqrt(1/2) pair (structural check)")
    lines.append("RNG-NORMAL bound rows read: " + ", ".join(rm.BOUND_ROWS))
    return lines, found


def run(args: argparse.Namespace, source_sha: str) -> list[str]:
    """Execute one ``rng-*`` mode; return the findings."""
    small = getattr(args, "small", False)
    numpy = getattr(args, "numpy", False)
    if args.cmd in ("rng-vectors", "rng-vectors-verify"):
        from vectors_gen import rng_vectors as rv  # noqa: PLC0415 - rng_vectors imports this module

        files = rv.generate()
        if args.cmd == "rng-vectors":
            rv.write(files)
            print(f"rng-vectors: wrote {rv.VECTOR_FILE} and {len(files.tables)} tables")
            return []
        found = rv.file_findings(files)
        for f in found:
            print(f)
        print(f"rng-vectors-verify: {'identical' if not found else f'{len(found)} findings'}")
        return found
    parts = {
        "rng-kat": kat_lines,
        "rng-keys": key_lines,
        "rng-integers": integer_lines,
    }
    if args.cmd in parts:
        lines, found = parts[args.cmd]()
    elif args.cmd == "rng-streams":
        lines, found = stream_lines(small, numpy)
    elif args.cmd == "rng-conversions":
        lines, found = conversion_lines(small)
    elif args.cmd == "rng-normal":
        lines, found = normal_lines(small)
    else:
        lines, found = [f"RNG-VERIFY source sha256 {source_sha}"], []
        for part in (
            kat_lines(),
            stream_lines(small, numpy),
            key_lines(),
            conversion_lines(small),
            integer_lines(),
            normal_lines(small),
        ):
            lines += part[0]
            found += part[1]
        lines.append(f"rng-verify: {'no finding' if not found else f'{len(found)} findings'}")
    print("\n".join(lines))
    return found

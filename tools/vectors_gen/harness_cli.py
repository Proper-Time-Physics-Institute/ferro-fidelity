# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The ``harness-*`` modes of ``python -m vectors_gen`` (ROADMAP 3.1a; ADR-0018; TST-006).

Nothing these modes write is committed in 3.1a; ROADMAP 3.1b registers
``tests/vectors/vectors-harness.toml`` from them (:mod:`vectors_gen.harness_model` holds the
model).

* ``harness-parsers``: every parser edge case of ADR-0018's pre-registration with its outcome
  (the bit pattern or integer, the checked text, the ``(hi, lo)`` list, or ``reject``).
* ``harness-frames``: the sample digest of every recipe-free primitive and of every recipe
  (SHA-256, decimal digest, run count), and the decimal conversion cases.
* ``harness-inputs``: the first SplitMix64 outputs of the sample seeds and the SHA-256
  counter-mode words of the sample labels.
* ``harness-verify``: the independent checks: each accepted ``float.hex()`` case against
  ``float.fromhex``; a seeded sweep of binary64 bit patterns through ``float.hex()`` and back; the
  recipes against the hashers in each crate's ``tests/reproducibility_digest.rs``; SplitMix64
  against the public-domain reference's outputs recorded in :mod:`vectors_gen.rng_model`; the
  counter-mode words against that model's seeded stream. A finding is any disagreement.
"""

from __future__ import annotations

import argparse
import math
import random
import re
import struct
from pathlib import Path

from vectors_gen import harness_model as hm
from vectors_gen import rng_model as rm

REPO = Path(__file__).resolve().parents[2]
#: Seed and size of the float.hex() round-trip sweep.
SWEEP_SEED = 20261224
SWEEP_SAMPLES = 20000
#: The crate whose ``tests/reproducibility_digest.rs`` each recipe reproduces.
RECIPE_CRATES = {r.name: f"ferro-fidelity-{r.name.lower()}" for r in hm.RECIPES}


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``harness-*`` subcommands to a subparsers object."""
    sub.add_parser("harness-parsers", help="vector-harness parser edge cases (ROADMAP 3.1a)")
    sub.add_parser("harness-frames", help="vector-harness digest primitive and recipe samples")
    sub.add_parser("harness-inputs", help="vector-harness SplitMix64 and counter-mode samples")
    sub.add_parser("harness-verify", help="every vector-harness generator check (3.1a)")


def _show(v: object) -> str:
    if v is None:
        return "reject"
    if isinstance(v, int):
        return f"{v:#x}" if v >= 0 else str(v)
    if isinstance(v, list):
        if all(isinstance(w, int) for w in v):
            return " ".join(f"{w:#018x}" for w in v)
        return ";".join(f"{a:#018x}:{b:#018x}" for a, b in v)
    return repr(v)


def parser_lines() -> tuple[list[str], list[str]]:
    """Return the parser edge-case lines and findings."""
    lines = [
        f"VH-PARSE {c.name} {c.parser}({c.text!r}) = {_show(hm.run_case(c))} ({c.why})"
        for c in hm.PARSER_CASES
    ]
    return lines, hm.parser_case_failures()


def frame_lines() -> tuple[list[str], list[str]]:
    """Return the primitive, recipe and decimal-conversion sample lines."""
    lines = []
    for name, (sha, dec, runs) in hm.primitive_samples().items():
        lines.append(f"VH-FRAME primitive {name}: sha256 {sha} decimal {dec} runs {runs}")
    for name, (sha, dec, runs) in hm.recipe_samples().items():
        lines.append(f"VH-FRAME recipe {name}: sha256 {sha} decimal {dec} runs {runs}")
    for name, b in hm.DECIMAL_CASES:
        lines.append(f"VH-DECIMAL {name}: {b.hex()} = {hm.decimal(b)}")
    return lines, []


def input_lines() -> tuple[list[str], list[str]]:
    """Return the test-input sample lines."""
    lines = []
    for seed in hm.SPLITMIX_SEEDS:
        g = hm.SplitMix64(seed)
        words = [g.next_u64() for _ in range(hm.SPLITMIX_SAMPLE_LEN)]
        lines.append(f"VH-SPLITMIX seed {seed:#x}: " + " ".join(f"{w:#018x}" for w in words))
    for label, n in hm.SHA256_WORDS_SAMPLES:
        words = hm.sha256_words(label, n)
        lines.append(f"VH-SHA256-WORDS {label!r} n {n}: " + " ".join(f"{w:#018x}" for w in words))
    return lines, []


def sweep_failures(samples: int = SWEEP_SAMPLES) -> list[str]:
    """Return findings of a seeded sweep: every finite bit pattern survives ``float.hex()``."""
    rnd = random.Random(SWEEP_SEED)  # noqa: S311 - a seeded test sweep, not cryptographic
    out = []
    for _ in range(samples):
        bits = rnd.getrandbits(64)
        x = struct.unpack("<d", struct.pack("<Q", bits))[0]
        if not math.isfinite(x):
            continue
        try:
            got = hm.parse_hex_f64(x.hex())
        except hm.RejectedError as exc:
            out.append(f"{bits:#018x}: float.hex() {x.hex()!r} rejected ({exc})")
            continue
        if got != bits:
            out.append(f"{bits:#018x}: {x.hex()!r} parsed as {got:#018x}")
    return out


def _body(src: str, fn: str) -> str | None:
    """Return the body of the first method ``fn`` in a Rust source, up to its closing brace."""
    m = re.search(rf"\n    fn {fn}\b[^\n]*\{{\n(.*?)\n    \}}\n", src, flags=re.S)
    return m[1] if m else None


def survey(src: str) -> tuple[bool, int | None, bool | None, int | None]:
    """Read a digest test's hasher choices: run counting, size width, list prefix, bool width."""
    name = _body(src, "name")
    counts = name is not None and "runs += 1" in name
    size = _body(src, "size")
    width = None if size is None else 4 if "u32::try_from" in size else 8
    lst = _body(src, "reals") or _body(src, "words") or _body(src, "dual")
    prefix = None if lst is None else "self.size(" in lst
    flag = _body(src, "flag")
    bool_bytes = None if flag is None else 1 if "[u8::from(b)]" in flag else 4
    return counts, width, prefix, bool_bytes


def recipe_source_failures(repo: Path = REPO) -> list[str]:
    """Return disagreements between each recipe and its crate's digest test."""
    out = []
    for r in hm.RECIPES:
        path = repo / "crates" / RECIPE_CRATES[r.name] / "tests" / "reproducibility_digest.rs"
        got = survey(path.read_text(encoding="utf-8"))
        want = (r.names_count_runs, r.size_bytes, r.list_prefix, r.bool_bytes)
        if got != want:
            out.append(f"recipe {r.name}: model {want}, {path.name} reads {got}")
    return out


def input_failures() -> list[str]:
    """Return findings of the test inputs against the 9.1 model's references."""
    out = []
    for x, first, second in rm.SPLITMIX_REF:
        g = hm.SplitMix64(x)
        if (g.next_u64(), g.next_u64()) != (first, second):
            out.append(f"SplitMix64 from state {x:#x} differs from the reference")
    stream = rm._seeded(b"vectors-harness")  # the 9.1 model's own seeded stream
    if hm.sha256_words("vectors-harness", 9) != [next(stream) for _ in range(9)]:
        out.append("sha256_words differs from rng_model._seeded")
    return out


def run(args: argparse.Namespace, source_sha: str) -> list[str]:
    """Execute one ``harness-*`` mode; return the findings."""
    parts = {
        "harness-parsers": parser_lines,
        "harness-frames": frame_lines,
        "harness-inputs": input_lines,
    }
    if args.cmd in parts:
        lines, found = parts[args.cmd]()
    else:
        lines, found = [f"VH-VERIFY source sha256 {source_sha}"], []
        for part in (parser_lines(), frame_lines(), input_lines()):
            lines += part[0]
            found += part[1]
        found += sweep_failures() + recipe_source_failures() + input_failures()
        lines.append(f"harness-verify: {'no finding' if not found else f'{len(found)} findings'}")
    print("\n".join(lines))
    return found

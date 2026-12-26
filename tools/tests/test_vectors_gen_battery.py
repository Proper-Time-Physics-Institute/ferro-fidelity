# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the statistical-battery part of ``vectors_gen`` (ROADMAP 12.1; TST-008, ADR-0017).

Independent checks of the battery model:

* Every closed-form null (binomial, collision occupancy, GF(2) rank, Rueppel's linear-complexity
  count, gap lengths, walk final position and maximum excursion) agrees with exhaustive
  enumeration, and a planted error in each is caught.
* The registered double-double bounds the model uses equal their rows in tests/vectors.
* The B1 log-space tails agree with mpmath's incomplete gamma and exact sums, and with closed
  forms recomputed here; odd nu and ln-domain violations are refused.
* The NIST SP 800-22 worked examples reproduce their printed raw counts and values (a planted
  wrong count is caught), and the floor reading of the cumulative-sums bounds misses the printed
  value (finding F-5).
* Every progressive size satisfies its validity conditions with even nu, and the calibration
  quantile is the exact binomial quantile.
* The seeds are disjoint, LSB-first packing round-trips, and at 2^16 and 2^20 bytes every canary
  fails while Philox4x64-10 does not.
* The stated bound on ln p: each kind of operation, moved alone by its full registered bound,
  moves ln p by at most that kind's part of the bound and by at least a tenth of it; and the
  bound's formula (slack, remainder, dropped mass) is pinned.

Expected values come from the cited sources' data or from independent computations, with three
exceptions: the judgement counts, the size rules and the calibration figures are the registered
parameters 12.2 will register (pinned here as literals), and the canary families at 2^20 bytes are
the observed snapshot of F-6.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import math
import tomllib
from fractions import Fraction
from pathlib import Path

import mpmath
import pytest
from mpmath import mp, mpf

from vectors_gen import battery_cli, golden
from vectors_gen import battery_model as bm

_LC_PROBS = bm.lc_class_probs
VECTORS = Path(__file__).resolve().parents[2] / "tests" / "vectors"


def _tol(name: str) -> float:
    for f in ("real-backends.toml", "special-functions.toml"):
        data = tomllib.loads((VECTORS / f).read_text(encoding="utf-8"))
        for rows in data.values():
            if isinstance(rows, list):
                for r in rows:
                    if r.get("id") == name:
                        return float(r["tolerance"]["abs"])
    raise KeyError(name)


# Verifies: TST-006, NUM-044
def test_bounds_equal_their_registered_rows() -> None:
    values = (bm.DD_EXP, bm.DD_LN, bm.DD_ADD, bm.DD_MUL, bm.DD_LNGAMMA)
    assert {name: _tol(name) for name in bm.BOUND_ROWS} == dict(
        zip(bm.BOUND_ROWS, values, strict=True)
    )


# Verifies: TST-008
def test_every_null_agrees_with_enumeration() -> None:
    assert bm.null_failures() == []


# Verifies: TST-008
@pytest.mark.parametrize(
    ("name", "wrong"),
    [
        ("gf2_rank_prob", lambda rows, cols, r: Fraction(1, (1 << r) + 1)),
        ("lc_count", lambda n, lc: 1 << min(2 * lc, 2 * (n - lc))),
        ("occupancy", lambda n, k: [Fraction(1, n + 1)] * (n + 1)),
        ("walk_reflection_max", lambda length, z: Fraction(z, length + 1)),
    ],
)
def test_planted_wrong_null_is_caught(
    name: str, wrong: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, name, wrong)
    assert bm.null_failures()


# Verifies: TST-008
@pytest.mark.parametrize(
    ("name", "wrong"),
    [
        ("gap_probs", lambda p, t: [p * (1 - p) ** r for r in range(t)] + [(1 - p) ** (t + 1)]),
        ("gap_probs", lambda p, t: [p * (1 - p) ** (r + 1) for r in range(t)] + [(1 - p) ** t]),
        ("binomial_pmf", lambda n: [Fraction(math.comb(n, k), 1 << n) for k in range(n)] + [0]),
    ],
)
def test_planted_wrong_gap_or_binomial_is_caught(
    name: str, wrong: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, name, wrong)
    assert bm.null_failures()


# Verifies: TST-008
@pytest.mark.parametrize(
    ("name", "wrong"),
    [
        ("walk_joint", lambda length: {(0, 0): 1 << length}),
        ("single_walk_max_tail", lambda n, z: Fraction(0)),
        (
            "lc_class_probs",
            lambda m: [_LC_PROBS(m)[1], _LC_PROBS(m)[0], *_LC_PROBS(m)[2:]],
        ),
    ],
)
def test_planted_wrong_walk_or_lc_class_is_caught(
    name: str, wrong: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, name, wrong)
    assert bm.null_failures()


# Verifies: TST-008
def test_planted_wrong_convolution_power_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    def wrong(a: dict[int, Fraction], r: int) -> dict[int, Fraction]:
        result: dict[int, Fraction] = {0: Fraction(1)}
        base = a
        while r:
            if r & 1:
                result = bm.convolve(result, base)
            r >>= 1
            if r:
                base = bm.convolve(base, a)  # base * a instead of base squared
        return result

    monkeypatch.setattr(bm, "convolve_power", wrong)
    assert bm.null_failures()


# Verifies: TST-008
def test_rank_classes_3x3_by_direct_count() -> None:
    # Count the rank of every 3 x 3 binary matrix here, by determinant and row checks.
    def rank3(m: int) -> int:
        rows = [(m >> (3 * i)) & 7 for i in range(3)]
        if not any(rows):
            return 0
        span = {0}
        for r in rows:
            span |= {s ^ r for s in span}
        return len(span).bit_length() - 1

    counts = [0, 0, 0, 0]
    for m in range(1 << 9):
        counts[rank3(m)] += 1
    total = 1 << 9
    want = [
        Fraction(counts[3], total),
        Fraction(counts[2], total),
        Fraction(counts[0] + counts[1], total),
    ]
    assert bm.rank_classes(3, 3) == want


# Verifies: TST-008
def test_linear_complexity_classes_tend_to_nists_limits() -> None:
    # The finite-M class probabilities are close to NIST's printed limiting values (section 3.10),
    # but not equal to them.
    probs = bm.lc_class_probs(bm.LC_BLOCK)
    assert probs != list(bm.NIST_LC_PI)
    assert all(abs(p - q) < Fraction(1, 10**5) for p, q in zip(probs, bm.NIST_LC_PI, strict=True))


# Verifies: NUM-044
def test_tails_agree_with_mpmath() -> None:
    found, rows = bm.tail_failures()
    assert found == []
    assert all(status == "ok" for _, status, *_ in rows)


# Verifies: NUM-044
def test_tails_against_closed_forms() -> None:
    with mp.workprec(bm.REF_BITS):
        # Q(2, x) = e^(-x/2) and Q(4, x) = e^(-x/2)(1 + x/2).
        for x in (Fraction(3), Fraction(91, 7)):
            xv = mpf(x.numerator) / x.denominator
            assert abs(bm.chi2_right(2, x).ln_p + xv / 2) < mpf(2) ** -200
            want = -xv / 2 + mpmath.log(1 + xv / 2)
            assert abs(bm.chi2_right(4, x).ln_p - want) < mpf(2) ** -200
        # Poisson(lam): P(X <= 0) = e^-lam; P(X >= 1) = 1 - e^-lam.
        lam = Fraction(5, 2)
        lv = mpf(5) / 2
        assert abs(bm.poisson_left(lam, 0).ln_p + lv) < mpf(2) ** -200
        assert abs(bm.poisson_right(lam, 1).ln_p - mpmath.log(-mpmath.expm1(-lv))) < mpf(2) ** -100
        # Binomial(n, 1/2): P(X >= n) = 2^-n.
        assert abs(bm.binomial_right(40, 40).ln_p + 40 * mpmath.log(2)) < mpf(2) ** -200


# Verifies: NUM-044
def test_odd_nu_and_ln_domain_are_refused() -> None:
    with pytest.raises(ValueError, match="odd"):
        bm.chi2_right(3, Fraction(1))
    with pytest.raises(ValueError, match="domain"):
        bm.chi2_right(2, Fraction(2, 1) + Fraction(1, 1 << 62))  # x/2 within 2^-60 of 1
    with pytest.raises(ValueError, match="domain"):
        bm.poisson_right(Fraction(1, 1 << 600), 1)


# Verifies: NUM-044
def test_stated_bound_grows_with_terms() -> None:
    with mp.workprec(bm.REF_BITS):
        small = bm.ln_p_bound(bm.chi2_right(4, Fraction(10)))
        large = bm.ln_p_bound(bm.chi2_right(256, Fraction(10)))
    assert 0 < small < large


def _slow(case: tuple[str, tuple[object, ...]]) -> bool:
    # The nu = 2^16 chi^2 tails and the lambda = 2^17 Poisson tails (tens of thousands of terms)
    # run in `battery-tails` only.
    _, args = case
    return args[0] == 1 << 16 or args[0] == Fraction(1 << 17)


#: The seven tail cases pytest deselects for time; CI runs them in `battery-tails`.
SLOW_CASE_IDS = {
    "chi2-right(65536, Fraction(66622, 1))",
    "chi2-left(65536, Fraction(66622, 1))",
    "poisson-right(Fraction(131072, 1), 133072)",
    "poisson-left(Fraction(131072, 1), 133072)",
    "chi2-left(65536, Fraction(4, 1))",
    "chi2-left(65536, Fraction(1, 1048576))",
    "poisson-right(Fraction(131072, 1), 0)",
}


def _case_id(c: tuple[str, tuple[object, ...]]) -> str:
    return f"{c[0]}({', '.join(repr(a) for a in c[1])})"


# Verifies: NUM-044
def test_tail_case_counts_are_pinned() -> None:
    cases = bm.perturb_cases()
    assert len(cases) == 104
    assert len({_case_id(c) for c in cases}) == 104
    assert {_case_id(c) for c in cases if _slow(c)} == SLOW_CASE_IDS
    assert len(SLOW_CASE_IDS) == 7
    assert len(bm.PATTERNS) == 5
    assert set(bm.PATTERNS) == {"plus", "minus", "alternate", "hash0", "hash1"}


# Verifies: NUM-044
@pytest.mark.parametrize(
    "case", [c for c in bm.perturb_cases() if not _slow(c)], ids=lambda c: f"{c[0]}{c[1]}"
)
def test_perturbed_runs_stay_within_the_stated_bound(case: tuple[str, tuple[object, ...]]) -> None:
    assert bm.perturbed_failures([case]) == []


# Verifies: NUM-044
def test_understated_bound_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    # A bound that keeps only the exp term of the old formula fails the perturbed runs.
    real = bm._sum_logspace

    def thin(*args: object, **kwargs: object) -> bm.Tail:
        t = real(*args, **kwargs)  # type: ignore[arg-type]
        t.err = mpf(bm.DD_EXP)
        return t

    monkeypatch.setattr(bm, "_sum_logspace", thin)
    assert bm.perturbed_failures(
        [("binomial-right", (1000, 560)), ("chi2-left", (16, Fraction(7)))]
    )


#: One case per kind of operation, chosen so that the kind enters ln p directly (it dominates its
#: own part of the bound): the start term's n ln 2 (mul), ln a of a one-term series (ln), the two
#: ln Gamma of ln n! - ln k! (lngamma), the final addition of a one-term sum (add), its exp (exp),
#: and the additions of a 190-term sum (sum).
LN_GAMMA_N = 1000  # n = 10^4 and k = n - 10: both ln n! and ln k! by ln Gamma (above 4096)
KIND_CASES = {
    "sub": ("binomial-right", (1000, 500)),
    "mul": ("binomial-right", (1000, 900)),
    "ln": ("chi2-left", (2, Fraction(1, 1 << 19))),
    "lngamma": ("binomial-right", (10 * LN_GAMMA_N, 10 * LN_GAMMA_N - 10)),
    "add": ("chi2-right", (2, Fraction(1000))),
    "exp": ("chi2-right", (2, Fraction(1000))),
    "sum": ("binomial-right", (1000, 500)),
}


# Verifies: NUM-044
@pytest.mark.parametrize("kind", list(KIND_CASES))
def test_each_operation_kind_is_bounded_by_its_own_part(kind: str) -> None:
    name, args = KIND_CASES[kind]
    f = bm.TAIL_FUNCS[name]
    with mp.workprec(bm.REF_BITS):
        base = f(*args)
        assert base.parts is not None
        part = base.parts[kind]
        allowance = (base.remainder + base.dropped) / bm.u2()
        devs = [
            abs(f(*args, ops=bm.Ops(p, only=kind)).ln_p - base.ln_p) / bm.u2() for p in bm.PATTERNS
        ]
    assert part > 0
    assert max(devs) <= part * (1 + mpf(2) ** -30) + allowance
    assert max(devs) >= part / 10


#: The first 16 signs of each pattern (+1 / -1), and the seeded patterns' seeds.
PATTERN_SIGNS = {
    "plus": [1] * 16,
    "minus": [-1] * 16,
    "alternate": [1, -1] * 8,
    "hash0": [1, 1, -1, -1, -1, 1, 1, 1, -1, -1, -1, -1, -1, 1, -1, 1],
    "hash1": [-1, 1, 1, 1, -1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, -1],
}
PATTERN_SEEDS = {"hash0": 0, "hash1": 1}


# Verifies: NUM-044
@pytest.mark.parametrize("pattern", list(PATTERN_SIGNS))
def test_pattern_signs_and_size_are_pinned(pattern: str) -> None:
    with mp.workprec(bm.REF_BITS):
        ops = bm.Ops(pattern)
        deltas = [ops.delta(bm.DD_LN, "ln") for _ in range(16)]
        unit = bm.DD_LN * bm.u2()
        assert [1 if d > 0 else -1 for d in deltas] == PATTERN_SIGNS[pattern]
        assert all(abs(d) == unit for d in deltas)
        if pattern in PATTERN_SEEDS:
            # The seeded sign: the low bit of the first byte of SHA-256("<seed>:<i>"), i from 1.
            seed = PATTERN_SEEDS[pattern]
            want = [
                1 if hashlib.sha256(f"{seed}:{i}".encode()).digest()[0] & 1 else -1
                for i in range(1, 17)
            ]
            assert want == PATTERN_SIGNS[pattern]


# Verifies: NUM-044
def test_each_operation_is_moved_by_exactly_its_registered_bound() -> None:
    with mp.workprec(bm.REF_BITS):
        u2 = bm.u2()
        for sign, pattern in ((1, "plus"), (-1, "minus")):
            for bound, kind in (
                (bm.DD_LN, "ln"),
                (bm.DD_EXP, "exp"),
                (bm.DD_ADD, "add"),
                (bm.DD_ADD, "sub"),
                (bm.DD_ADD, "sum"),
                (bm.DD_MUL, "mul"),
                (bm.DD_LNGAMMA, "lngamma"),
            ):
                assert bm.Ops(pattern, only=kind).delta(bound, kind) == sign * bound * u2
                assert (
                    bm.Ops(pattern, only="ln").delta(bound, kind)
                    == (kind == "ln") * sign * bound * u2
                )
            ops = bm.Ops(pattern)
            assert ops.ln(3).v == mpmath.log(3) * (1 + sign * bm.DD_LN * u2)
            x, y = bm.Val(mpf(5), {}), bm.Val(mpf(2), {})
            assert ops.add(x, y).v == 7 * (1 + sign * bm.DD_ADD * u2)
            assert ops.mul(9, y).v == 18 * (1 + sign * bm.DD_MUL * u2)
            arg = 5 * LN_GAMMA_N  # an argument above the recurrence limit
            g = mpmath.loggamma(arg)
            assert ops.lngamma(arg).v == g + sign * bm.DD_LNGAMMA * u2 * g


# Verifies: NUM-044
def test_statistic_sensitivity_enters_the_bound_and_covers_the_tails() -> None:
    with mp.workprec(bm.REF_BITS):
        eps = mpf(2) ** -80
        for nu, x in (
            (2, Fraction(1, 8)),
            (4, Fraction(10)),
            (16, Fraction(3)),
            (64, Fraction(90)),
        ):
            xv = bm.to_mp(x)
            sens = bm.chi2_sensitivity(nu, x, eps / bm.u2())
            for side in ("right", "left"):
                moved = abs(
                    mpmath.log(bm.chi2_ref(nu, x * (1 + Fraction(1, 1 << 80)), side))
                    - mpmath.log(bm.chi2_ref(nu, x, side))
                )
                assert moved <= sens * bm.u2() * (1 + mpf(2) ** -20)
            t = bm.chi2_right(nu, x)
            assert bm.ln_p_bound(t, sens) == t.err + sens
            assert sens == (xv / 2 + mpf(nu) / 2) * eps / bm.u2()


# Verifies: NUM-044
def test_bound_formula_is_pinned() -> None:
    with mp.workprec(bm.REF_BITS):
        for name, args in (("binomial-right", (1000, 0)), ("poisson-right", (Fraction(8), 3))):
            t = bm.TAIL_FUNCS[name](*args)
            assert t.parts is not None
            assert t.parts["remainder"] == t.remainder / bm.u2()
            assert t.parts["dropped"] == t.dropped / bm.u2()
            want = mpmath.fsum(t.parts.values()) * (1 + mpf(2) ** -40) + mpf(2) ** -200 / bm.u2()
            assert t.err == want
            assert bm.ln_p_bound(t) == t.err
        assert bm.poisson_right(Fraction(8), 3).remainder > 0
        assert bm.binomial_right(1000, 0).dropped > 0


# Verifies: NUM-044
def test_dropped_mass_path_runs() -> None:
    # Summing Binomial(1000, 1/2) upwards from 0 starts at terms far below e^-77 of the largest:
    # they are dropped, counted, and the tail still agrees with the exact sum.
    with mp.workprec(bm.REF_BITS):
        t = bm.binomial_right(1000, 0)
        exact = bm.binomial_ref(1000, 0, "right")
        err = abs(t.ln_p - mpmath.log(bm.to_mp(exact)))
    assert t.dropped_terms > 0
    assert t.dropped > 0
    assert err <= t.remainder + t.dropped
    assert bm.perturbed_failures([("binomial-right", (1000, 0))]) == []


# Verifies: NUM-044
def test_ln_p_is_clamped_to_zero() -> None:
    with mp.workprec(bm.REF_BITS):
        assert bm.poisson_left(Fraction(4), 400).ln_p <= 0
        assert bm.binomial_left(100, 100).ln_p <= 0


# Verifies: TST-008
def test_nist_examples_reproduce_the_printed_values() -> None:
    _, found = bm.nist_lines()
    assert found == []


# Verifies: TST-008
def test_planted_wrong_nist_count_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    ex = bm.NIST_EXAMPLES[0]
    wrong = bm.NistExample(ex.section, ex.test, ex.eps, ex.params, (ex.counts[0] + 2,), ex.printed)
    monkeypatch.setattr(bm, "NIST_EXAMPLES", (wrong, *bm.NIST_EXAMPLES[1:]))
    _, found = bm.nist_lines()
    assert found


# Verifies: TST-008
def test_cusum_floor_reading_misses_the_printed_value() -> None:
    ex = next(e for e in bm.NIST_EXAMPLES if e.section == "2.13.4")
    n = len(ex.eps)
    with mp.workprec(bm.REF_BITS):
        z, p = bm.NistRef.cusum(ex.eps, 0)
        sq = mpmath.sqrt(n)
        floor_p = mpf(1)
        top = math.floor(Fraction(n, z) - 1) // 4 + 1
        for k in range(math.floor(Fraction(-n, z) + 1) // 4, top):
            floor_p -= mpmath.ncdf((4 * k + 1) * z / sq) - mpmath.ncdf((4 * k - 1) * z / sq)
        for k in range(math.floor(Fraction(-n, z) - 3) // 4, top):
            floor_p += mpmath.ncdf((4 * k + 3) * z / sq) - mpmath.ncdf((4 * k + 1) * z / sq)
    printed = mpf(ex.printed[0])
    assert abs(floor_p - printed) > abs(p - printed)
    assert not bm._matches(floor_p, ex.printed[0], ex.section)


# Verifies: TST-008, NUM-044
def test_every_size_is_valid_with_even_nu() -> None:
    _, found = bm.size_lines()
    assert found == []
    for fam in bm.FAMILIES:
        for e in bm.SIZE_EXPS:
            p = bm.size_params(fam, e)
            assert p.nu is None or p.nu % 2 == 0
            assert p.bytes_read <= 1 << e
    assert set(bm.CI_SIZE_EXPS) <= set(bm.SIZE_EXPS)


# Verifies: TST-008
def test_judgement_counts_and_size_rules_are_pinned() -> None:
    per_size = {f: bm.judgements_per_size(f) for f in bm.FORMS}
    assert per_size == {"words": 32, "f64": 32, "dd": 32, "normal": 16, "below": 4}
    assert bm.judgements(bm.CI_SIZE_EXPS) == 480
    assert bm.judgements(bm.SIZE_EXPS) == 672
    assert bm.judgements(bm.CI_SIZE_EXPS, bm.FORMS) == 1740  # lint: allow-literal(registered K)
    assert bm.judgements(bm.SIZE_EXPS, bm.FORMS) == 2436  # lint: allow-literal(registered K)
    assert bm.judgements(bm.SIZE_EXPS, bm.FORMS) == len(bm.SIZE_EXPS) * sum(per_size.values())
    assert bm.statistics("walk") == 2
    assert [
        bm.size_params("birthday", e).values["n"].bit_length() - 1 for e in (20, 25, 35, 40)
    ] == [
        12,
        12,
        22,
        22,
    ]
    assert bm.size_params("collision", 40).values["runs"] == 1 << 10
    assert bm.size_params("collision", 20).values["runs"] == (1 << 17) // (1 << 14)
    for e in bm.SIZE_EXPS:
        v = bm.size_params("walk", e).values
        assert v["cells_H"] % 2 == 1
        assert v["cells_M"] % 2 == 1
    # Follow-up indices cover 0 .. K - 1 exactly once.
    idx = [
        bm.followup_index(form, fam, st, e, side)
        for e in bm.SIZE_EXPS
        for form in bm.FORMS
        for fam in bm.FORM_FAMILIES[form]
        for st in range(bm.statistics(fam))
        for side in (0, 1)
    ]
    assert sorted(idx) == list(range(bm.judgements(bm.SIZE_EXPS, bm.FORMS)))


# Verifies: TST-008
def test_merge_cells_reaches_odd_cells_of_at_least_five() -> None:
    probs = [Fraction(math.comb(10, k), 1 << 10) for k in range(11)]
    for count in (40, 64, 200):
        cells = bm.merge_cells(probs, count)
        assert len(cells) % 2 == 1
        assert min(cells) * count >= 5
        assert sum(cells) == 1
    # A distribution already valid but with an even number of cells is merged once more.
    even = [Fraction(1, 4)] * 4
    assert len(bm.merge_cells(even, 100)) == 3


# Verifies: TST-008
def test_calibration_and_size_parameters_are_pinned() -> None:
    assert bm.CAL_KEYS == 128
    assert bm.CAL_SIZE_EXP == 24
    assert Fraction(1, 1000) == bm.CAL_LEVEL
    k_c, _, q = bm.calibration()
    assert (k_c, q) == (580, 17)
    assert bm.WALK_LENGTH == 1 << 10
    assert bm.LC_BLOCK == 1 << 10
    assert bm.LC_SIZE_CAP_EXP == 30
    assert (bm.COLLISION_N, bm.COLLISION_K, bm.COLLISION_RUNS_CAP) == (1 << 14, 1 << 20, 1 << 10)
    assert bm.BLOCK_COUNT == 64
    assert bm.SERIAL_M == (3, 8, 16)
    assert (Fraction(1, 8), 16) == (bm.GAP_P, bm.GAP_T)


# Verifies: TST-008
def test_calibration_quantile_is_the_exact_binomial_quantile() -> None:
    k_c, p, q = bm.calibration()
    assert p == min(Fraction(1), k_c * Fraction(1, 10**4))

    def cdf(x: int) -> Fraction:
        return sum(
            (math.comb(bm.CAL_KEYS, i) * p**i * (1 - p) ** (bm.CAL_KEYS - i) for i in range(x + 1)),
            Fraction(0),
        )

    assert cdf(q) >= 1 - bm.CAL_LEVEL
    assert q == 0 or cdf(q - 1) < 1 - bm.CAL_LEVEL


# Verifies: TST-008
def test_seeds_are_disjoint_and_keys_distinct() -> None:
    assert bm.key_failures() == []


# Verifies: TST-008
def test_pack_lsb_round_trips() -> None:
    values = [w & ((1 << 31) - 1) for w in itertools.islice(bm.philox_words(10), 64)]
    words = list(bm.pack_lsb(iter(values), 31))
    stream = sum(w << (64 * i) for i, w in enumerate(words))
    unpacked = [(stream >> (31 * i)) & 0x7FFFFFFF for i in range(len(words) * 64 // 31)]
    assert unpacked == values[: len(unpacked)]


# Verifies: TST-008
def test_every_canary_fails_and_the_control_does_not() -> None:
    lines, found = bm.canary_lines(16)
    assert found == []
    by_name = dict(zip(bm.CANARIES, lines, strict=True))
    assert "not caught" in by_name["philox-10"]
    assert all("-> fails" in line for name, line in by_name.items() if name != "philox-10")


#: Families each canary is caught by at 2^20 bytes in the Python probe (F-6), as observed.
CANARY_FAMILIES_2_20 = {
    "philox-1": {"monobit", "serial3", "serial8", "rank32"},
    "philox-2": {"monobit", "serial3", "serial8", "rank32"},
    "philox-3": {"monobit", "serial3", "serial8", "rank32"},
    "philox-4": {"rank32"},
    "counter": {"monobit", "serial3", "serial8", "rank32"},
    "lcg32-low16": {"rank32"},
    "randu": {"serial3", "serial8"},
    "short-period": {"serial3", "serial8", "rank32"},
    "philox-10": set(),
}


# Verifies: TST-008
def test_canaries_at_2_20_bytes_are_caught_by_the_observed_families() -> None:
    lines, found = bm.canary_lines(20)
    assert found == []
    for name, line in zip(bm.CANARIES, lines, strict=True):
        tail = line.split("-> ", 1)[1]
        got = set(tail.removeprefix("fails ").split(", ")) if tail.startswith("fails") else set()
        assert got == CANARY_FAMILIES_2_20[name], name


# Verifies: TST-006
def test_cli_mode_runs() -> None:
    parser = golden.build_parser()
    args = parser.parse_args(["battery-nist"])
    assert isinstance(args, argparse.Namespace)
    assert battery_cli.run(args, "0" * 64) == []
    assert list(itertools.islice(bm.counter_words(), 3)) == [0, 1, 2]

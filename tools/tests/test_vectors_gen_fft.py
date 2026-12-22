# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the FFT part of ``vectors_gen`` (ROADMAP 8.1; TST-006, ADR-0015).

Independent checks of the generator: the reference DFT against direct summation at higher
precision; the octant reduction against the plain angle; the plans' twiddles and chirps against
correctly rounded values (within the stated mu) and exact at the octant points; G_n from the exact
B at least sqrt(2 - 1/n) and equal to the review's table to its two decimals; beta within its
bound; the f64 transform an exact binary64 replay (a planted twiddle sign or butterfly order
error is caught against the reference); the round trip; the at-bound model moving each
double-word operation by exactly its registered bound and never below the correctly rounded
error on the registered signals; every model run within the stated bounds; the complete Bluestein
bound at least its first-order form and close to it; the f64 replay finite at the no-overflow
limit; the engineering target rule; and the table deterministic. No numeric literal is an expected
value (TST-001): expected values come from independent computations.
"""

from __future__ import annotations

import math
import random
import re
import tomllib
from fractions import Fraction
from pathlib import Path

import mpmath
import pytest
from mpmath import mp, mpf

from vectors_gen import dual_model, fft_cli, golden
from vectors_gen import fft_model as fm
from vectors_gen import fft_vectors as fv

SMALL_F64 = fm.lengths("F64", small=True)
SMALL_DD = fm.lengths("DD", small=True)


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize("n", [n for n in SMALL_F64 if n <= 16])
def test_reference_equals_direct_summation(n: int) -> None:
    for name in ("data", "tone_off", "chirp"):
        x = fm.cached_signal(name, n, "F64")
        ref = fm.cached_reference(name, n, "F64")
        with mp.workprec(fm.DIRECT_BITS):
            big = max(max(abs(fm.to_mpf(r)), abs(fm.to_mpf(i))) for r, i in ref)
            for k in range(n):
                dr, di = fm.direct_dft(x, k)
                assert abs(fm.to_mpf(ref[k][0]) - dr) <= big * fm.reference_bound(n) * 4
                assert abs(fm.to_mpf(ref[k][1]) - di) <= big * fm.reference_bound(n) * 4


# Verifies: TST-006, NUM-040
def test_octant_reduction_matches_the_plain_angle() -> None:
    for den in (3, 7, 8, 100, 1009):  # lint: allow-literal(test denominators)
        for s in range(0, 8 * den, max(1, den // 5)):
            got = fm.unit_exact(s, den, 120)
            with mp.workprec(200):
                phi = mpmath.pi / 4 * mpf(s) / den
                assert abs(fm.to_mpf(got[0]) - mpmath.cos(phi)) < mpf(2) ** -110
                assert abs(fm.to_mpf(got[1]) + mpmath.sin(phi)) < mpf(2) ** -110


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize("backend", fm.BACKENDS)
def test_twiddles_and_chirps_within_mu_and_exact_at_octants(backend: str) -> None:
    c = fm.constants(backend)
    for n in (8, 12, 100):
        tw, ch = fm.mu_measured(n, backend)
        assert tw <= c.mu
        assert ch <= c.mu
        plan = fm.make_plan(n, backend)
        length = plan.m
        for k in range(length // 2):
            if (4 * k) % length == 0:  # a multiple of pi/2: exactly 1 or -i
                want = fm.unit_exact(*fm.twiddle_s(k, length), fm.REF_BITS)
                with mp.workprec(400):
                    assert fm.to_mpf(plan.tw[k][0]) == fm.to_mpf(want[0])
                    assert fm.to_mpf(plan.tw[k][1]) == fm.to_mpf(want[1])


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize("n", sorted(fm.SMALL_BLUESTEIN_N["F64"]))
def test_g_n_lower_bound_and_review_table(n: int) -> None:
    g = fm.g_n(n)
    with mp.workprec(80):
        assert g >= mpmath.sqrt(2 - mpf(1) / n)
        assert abs(g - mpf(fm.REVIEW_G[n])) <= mpf("0.005") + mpf(10) ** -12


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize("backend", fm.BACKENDS)
def test_beta_within_its_bound(backend: str) -> None:
    for n in fm.SMALL_BLUESTEIN_N[backend]:
        plan = fm.make_plan(n, backend)
        assert fm.beta_measured(plan) <= fm.beta_bound(n, backend)


# Verifies: TST-006, NUM-040, NUM-041
def test_f64_replay_is_binary64_without_fma() -> None:
    # A butterfly product (wr br - wi bi): two rounded products, then a rounded difference.
    # An input where a fused wr*br - (wi*bi) would differ: the replay must give the unfused one.
    rng = random.Random(fm.seed_of("fma-test"))  # noqa: S311
    for _ in range(1000):
        wr, wi, br, bi = (rng.uniform(-1, 1) for _ in range(4))
        p1, p2 = wr * br, wi * bi
        fused = float(Fraction(wr) * Fraction(br) - Fraction(p2))
        if fused != p1 - p2:
            break
    else:
        pytest.fail("no input separates fused from unfused")
    tr, ti = fm._cmul_f64(wr, wi, br, bi)
    assert tr == p1 - p2
    assert tr != fused
    assert ti == wr * bi + wi * br


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize("n", SMALL_F64)
def test_f64_model_within_bound_and_round_trip(n: int) -> None:
    run = fm.model_run(n, "F64", "cr")
    bd = fm.bounds(n, "F64")
    assert run.forward <= bd.forward
    assert run.roundtrip <= bd.roundtrip


# Verifies: TST-006, NUM-040
def test_planted_twiddle_error_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 16
    real = fm.unit_dd

    def wrong(s: int, den: int, signs: fm.Signs | None) -> tuple[fm.BF, fm.BF]:
        c, ms = real(s, den, signs)
        return c, fm.neg(ms)  # +sin instead of -sin

    monkeypatch.setattr(fm, "unit_dd", wrong)
    run = fm.model_run(n, "F64", "cr", ("data",))
    assert run.forward > fm.bounds(n, "F64").forward


# Verifies: TST-006, NUM-040
def test_planted_conjugated_twiddle_in_the_butterfly_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def wrong(re: list[float], im: list[float], twr: list[float], twi: list[float]) -> None:
        n = len(re)
        fm.bitrev(re, im)  # type: ignore[arg-type]
        length = 2
        while length <= n:
            half = length >> 1
            stride = 2 * len(twr) // length
            for st in range(0, n, length):
                for k in range(half):
                    a, b = st + k, st + k + half
                    wr, wi = twr[k * stride], twi[k * stride]
                    tr = wr * re[b] + wi * im[b]  # the conjugated twiddle
                    ti = wr * im[b] - wi * re[b]
                    re[a], re[b] = re[a] + tr, re[a] - tr
                    im[a], im[b] = im[a] + ti, im[a] - ti
            length <<= 1

    monkeypatch.setattr(
        fm, "radix2_f64", lambda re, im, twr, twi, _cmul=None: wrong(re, im, twr, twi)
    )
    run = fm.model_run(16, "F64", "cr", ("data",))
    assert run.forward > fm.bounds(16, "F64").forward


# Verifies: TST-006, NUM-040
def test_at_bound_moves_each_operation_by_its_registered_bound() -> None:
    bounds = dual_model.base_bounds()["DD"]
    for op in ("add", "sub", "mul"):
        for sign, pattern in ((1, "plus"), (-1, "minus")):
            A = fm.BinArith(fm.DD_BITS, fm.Signs(pattern, "test"))
            a = fm.rnd(3 << 200, -200, fm.DD_BITS)
            b = fm.rnd((5 << 199) + 1, -200, fm.DD_BITS)
            got = getattr(A, op)(a, b)
            with mp.workprec(400):
                ea, eb = fm.to_mpf(a), fm.to_mpf(b)
                exact = {"add": ea + eb, "sub": ea - eb, "mul": ea * eb}[op]
                rel = (fm.to_mpf(got) - exact) / exact
                want = sign * mpf(bounds[op]) * fm.UNIT["DD"]
                # Moved by the bound (to 2^-20 of it), then rounded once (at most 2^-106).
                assert abs(rel - want) <= mpf(2) ** -106 + abs(want) * mpf(2) ** -18


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize("n", SMALL_DD)
def test_dd_model_within_bound_and_at_least_cr(n: int) -> None:
    cr = fm.model_run(n, "DD", "cr")
    worst = max((fm.model_run(n, "DD", p) for p in fm.PATTERNS[:2]), key=lambda r: r.forward)
    bd = fm.bounds(n, "DD")
    assert worst.forward <= bd.forward
    assert worst.roundtrip <= bd.roundtrip
    assert worst.forward >= cr.forward
    if n > 1:  # the at-bound model must actually move the operations
        assert worst.forward > cr.forward


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize("n", sorted(fm.SMALL_BLUESTEIN_N["F64"]))
def test_complete_bluestein_bound_close_to_first_order(n: int) -> None:
    c = fm.constants("F64")
    g = fm.g_n_upper(n)
    beta = fm.beta_bound(n, "F64")
    full = fm.eps_bluestein(n, c, g, beta)
    first = fm.first_order_bluestein(n, c, g, beta)
    assert full >= first
    assert full - first <= first * mpf(2) ** -40


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize("n", [4, 12, 100])
def test_f64_replay_finite_at_the_no_overflow_limit(n: int) -> None:
    finite, k = fm.overflow_edge(n)
    assert finite
    assert 1 <= k <= 64


# Verifies: TST-006
def test_target_rule_rounds_four_times_up_to_two_digits() -> None:
    with mp.workprec(80):
        for v in (mpf("1.234e-16"), mpf("2.5e-30"), mpf(7)):
            t = fm.target(v)
            assert t >= 4 * v
            e = int(mpmath.floor(mpmath.log10(4 * v))) - 1
            assert t - 4 * v < mpf(10) ** e
            assert mpmath.nint(t / mpf(10) ** e) == t / mpf(10) ** e


# Verifies: TST-006, NUM-041
def test_signals_and_table_deterministic() -> None:
    a = fm.signal("data", 12, "DD")
    b = fm.signal("data", 12, "DD")
    assert a == b
    sha = golden.source_sha256()
    t1 = fft_cli.table_text(sha, ["F64"], True, 7)
    t2 = fft_cli.table_text(sha, ["F64"], True, 7)
    assert t1 == t2
    assert t1.count("\n") == len(fft_cli.table_text(sha, ["F64"], True, 7).splitlines())


# Verifies: TST-006
def test_verify_small_has_no_finding(capsys: pytest.CaptureFixture[str]) -> None:
    args = golden.build_parser().parse_args(["fft-verify", "--small"])
    assert fft_cli.run(args, golden.source_sha256()) == []
    assert "no finding" in capsys.readouterr().out


BIT_LENGTHS = (8, 64, 1024, 3, 7, 12, 100, 1009)  # lint: allow-literal(registered lengths)


# Verifies: TST-006, NUM-040, NUM-041
@pytest.mark.parametrize("n", BIT_LENGTHS)
def test_f64_replay_bit_identical_to_a_53_bit_model(n: int) -> None:
    # The float replay against the same order on 53-bit integer arithmetic (one rounding per
    # operation, exact power-of-two scale): any FMA or inexact scale shows up here.
    plan = fm.make_plan(n, "F64")
    for name in fm.SIGNALS:
        x = fm.cached_signal(name, n, "F64")
        got = fm.forward_f64(fm.bf_to_f64(list(x)), plan)
        want = fm.bf_to_f64(fm.forward_bin(x, plan, fm.BinArith(53)))
        assert got == want, name


# Verifies: TST-006, NUM-040, NUM-041
@pytest.mark.parametrize("n", [8, 3, 12, 100])
def test_operation_count_of_the_fixed_order(n: int) -> None:
    # Every rounded operation of ADR-0015's order is counted once; the exact scales are not.
    plan = fm.make_plan(n, "DD")
    A = fm.BinArith(fm.DD_BITS)
    fm.forward_bin(fm.cached_signal("data", n, "DD"), plan, A)
    if fm.is_pow2(n):
        lg = n.bit_length() - 1
        assert A.ops == 5 * n * lg
    else:
        m = plan.m
        lg = m.bit_length() - 1
        assert A.ops == 12 * n + 6 * m + 10 * m * lg


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize("n", [3, 5, 7, 12])
def test_g_n_against_a_direct_sum(n: int) -> None:
    # B_k = sum over |j| < n of exp(+i pi j^2/n) exp(-2 pi i jk/m), summed directly.
    m = fm.conv_len(n)
    with mp.workprec(160):
        best = mpf(0)
        for k in range(m):
            acc = mpmath.mpc(0)
            for j in range(-(n - 1), n):
                acc += mpmath.expjpi(mpf(j * j) / n - mpf(2 * j * k) / m)
            best = max(best, abs(acc))
        direct = best / mpmath.sqrt(n)
        assert abs(fm.g_n(n) - direct) <= direct * mpf(10) ** -30


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize("n", [5, 12, 100])
def test_input_limit_is_the_adr_expression(n: int) -> None:
    plan = fm.make_plan(n, "F64")
    beta = fm.beta_measured(plan)
    lim, down = fm.input_limit(plan, beta)
    with mp.workprec(200):
        gh = max(abs(mpmath.mpc(fm.to_mpf(r), fm.to_mpf(i))) for r, i in plan.big_b)
        gh /= mpmath.sqrt(n)
        want = mpf(fm.MAX_F64) / (2 * mpmath.sqrt(2) * gh * (1 + beta) * plan.m * n)
        assert abs(lim - want) <= want * mpf(2) ** -150
        assert mpf(down) <= want
        assert mpf(math.nextafter(down, math.inf)) > want


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize("pattern", ["plus", "minus"])
def test_theta_zero_gives_exactly_one_even_at_the_bounds(pattern: str) -> None:
    # Finding F-1: the angle 0 is exact (1, 0) whatever the sin_cos error.
    for den in (8, 12):
        got = fm.unit_dd(0, den, fm.Signs(pattern, "theta0"))
        assert got == ((1, 0), (0, 0))


# Verifies: TST-006, NUM-040
def test_sin_cos_at_the_bounds_moves_both_parts() -> None:
    bounds = dual_model.base_bounds()["DD"]
    s, den = 3, 8  # an angle inside (0, pi/4) after reduction
    cr = fm.unit_dd(s, den, None)
    w = fm.unit_dd(s, den, fm.Signs("plus", "sincos"))
    with mp.workprec(400):
        dc = abs(fm.to_mpf(w[0]) - fm.to_mpf(cr[0]))
        ds = abs(fm.to_mpf(w[1]) - fm.to_mpf(cr[1]))
        u = fm.UNIT["DD"]
        assert dc + ds >= min(bounds["sin_small"], bounds["cos"]) * u / 2


# Verifies: TST-006, NUM-040
def test_eta_kappa_sigma_from_their_definitions() -> None:
    c = fm.constants("F64")
    with mp.workprec(200):
        g4 = 4 * c.u / (1 - 4 * c.u)
        g2 = 2 * c.u / (1 - 2 * c.u)
        assert c.eta == c.mu + g4 * (mpmath.sqrt(2) + c.mu)
        assert c.kappa == c.mu * (1 + mpmath.sqrt(2) * g2) + mpmath.sqrt(2) * g2
        assert c.sigma > 2 * c.u


# Verifies: TST-006, NUM-040
def test_six_sign_patterns_differ_and_each_moves_the_result() -> None:
    roadmap = (Path(__file__).resolve().parents[2] / "docs/governance/ROADMAP.md").read_text()
    assert "six sampled sign patterns" in roadmap
    streams = set()
    for p in fm.PATTERNS:
        sg = fm.Signs(p, "patterns")
        streams.add(tuple(sg.next() for _ in range(64)))
    documented = 6  # lint: allow-literal("six sampled sign patterns" in ROADMAP 8.1)
    assert len(streams) == len(fm.PATTERNS) == documented
    n = 12  # lint: allow-literal(a registered Bluestein length)
    cr = fm.model_run(n, "DD", "cr", ("data",)).forward
    errs = [fm.model_run(n, "DD", p, ("data",)).forward for p in fm.PATTERNS]
    assert all(e > cr for e in errs)
    assert len(set(errs)) > 1


# Verifies: TST-006, NUM-040
def test_reference_against_direct_sum_for_a_bluestein_length_above_16() -> None:
    n = 100
    for name in ("data", "chirp"):
        x = fm.cached_signal(name, n, "F64")
        ref = fm.cached_reference(name, n, "F64")
        with mp.workprec(fm.DIRECT_BITS):
            big = max(max(abs(fm.to_mpf(r)), abs(fm.to_mpf(i))) for r, i in ref)
            for k in fft_cli.direct_indices(n):
                dr, di = fm.direct_dft(x, k)
                assert abs(fm.to_mpf(ref[k][0]) - dr) <= big * mpf(2) ** -fft_cli.DIRECT_TOL_BITS
                assert abs(fm.to_mpf(ref[k][1]) - di) <= big * mpf(2) ** -fft_cli.DIRECT_TOL_BITS
        assert fft_cli.parseval_error(x, ref) <= mpf(2) ** -fft_cli.DIRECT_TOL_BITS


# --- the stated bounds, recomputed here from their definitions (not from the module) ------------

_VEC = Path(__file__).resolve().parents[2] / "tests/vectors"


def _dd_rows() -> dict[str, mpf]:
    rows = {}
    for name in ("real-backends.toml", "elementary-functions.toml"):
        with (_VEC / name).open("rb") as fh:
            for r in tomllib.load(fh)["vector"]:
                rows[r["id"]] = mpf(r["tolerance"]["abs"])
    return {
        "add": rows["REAL-DD-ADD-REL-ERR"],
        "sub": rows["REAL-DD-SUB-REL-ERR"],
        "mul": rows["REAL-DD-MUL-REL-ERR"],
        "div": rows["REAL-DD-DIV-REL-ERR"],
        "sin": rows["REAL-DD-SIN-SMALL-REL-ERR"],
        "cos": rows["REAL-DD-COS-ABS-ERR"],
    }


def _indep(backend: str) -> tuple[mpf, mpf, mpf, mpf]:
    """u, mu, sigma and mu_DD from ADR-0015's definitions and the registered rows."""
    r = _dd_rows()
    U = mpf(2) ** -106
    dth = ((1 + U) * (1 + r["div"] * U) * (1 + r["mul"] * U) - 1) * mpmath.pi / 4
    mdd = mpmath.sqrt((r["sin"] * U + dth) ** 2 + (r["cos"] * U + dth) ** 2)
    if backend == "F64":
        u = mpf(2) ** -53
        rr = u * (1 + r["div"] * U) + r["div"] * U
        return u, u * (1 + mdd) + mdd, (1 + u) * (1 + rr) - 1, mdd
    u = max(r["add"], r["sub"], r["mul"]) * U
    return u, mdd, (1 + r["div"] * U) * (1 + r["mul"] * U) - 1, mdd


def _eps2(n: int, u: mpf, mu: mpf) -> mpf:
    lg = int(mpmath.log(n, 2) + mpf("0.5"))
    g4 = 4 * u / (1 - 4 * u)
    eta = mu + g4 * (mpmath.sqrt(2) + mu)
    return lg * eta / (1 - lg * eta)


def _g_direct(n: int) -> mpf:
    m = fm.conv_len(n)
    best = mpf(0)
    for k in range(m):
        acc = mpmath.mpc(0)
        for j in range(-(n - 1), n):
            acc += mpmath.expjpi(mpf(j * j) / n - mpf(2 * j * k) / m)
        best = max(best, abs(acc))
    g = best / mpmath.sqrt(n)
    return mpmath.ceil(g * mpf(10) ** 11) / mpf(10) ** 11


def _bounds(n: int, backend: str) -> tuple[mpf, mpf, mpf, mpf]:
    """Forward, inverse, round trip and beta_bound, from the definitions."""
    u, mu, sigma, _ = _indep(backend)
    if fm.is_pow2(n):
        f = _eps2(n, u, mu)
        return f, f, f + f * (1 + f), mpf(0)
    m = fm.conv_len(n)
    ud, mud, _, _ = _indep("DD")
    bdd = _eps2(m, ud, mud) * mpmath.sqrt(m) * (1 + mud) + mpmath.sqrt(2 * n - 1) * mud
    beta = (mpf(2) ** -53) * (1 + bdd) + bdd if backend == "F64" else bdd
    e2 = _eps2(m, u, mu)
    g2 = mpmath.sqrt(2) * 2 * u / (1 - 2 * u)
    kap = mu * (1 + g2) + g2
    e3 = kap + e2 * (1 + kap) + (beta + g2 * (1 + beta)) * (1 + kap) * (1 + e2)
    e4 = e3 + e2 * (1 + e3)
    f = _g_direct(n) * (1 + kap) * e4 + kap
    i = (1 + f) * (1 + sigma) - 1
    return f, i, f + i * (1 + f), beta


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize(
    ("n", "backend"),
    [
        (2, "F64"),
        (65536, "F64"),  # lint: allow-literal(registered radix-2 length 2^16)
        (16, "DD"),
        (3, "F64"),
        (12, "F64"),
        (5, "DD"),
        (12, "DD"),
    ],  # lint: allow-literal(lengths)
)
def test_stated_bounds_equal_their_definitions(n: int, backend: str) -> None:
    with mp.workprec(200):
        f, i, rt, beta = _bounds(n, backend)
        got = fm.bounds(n, backend)
        tol = mpf(2) ** -150
        assert abs(got.forward - f) <= f * tol
        assert abs(got.inverse - i) <= i * tol
        assert abs(got.roundtrip - rt) <= rt * tol
        if not fm.is_pow2(n):
            assert abs(fm.beta_bound(n, backend) - beta) <= beta * tol


# Verifies: TST-006, NUM-040
def test_constants_equal_their_definitions() -> None:
    with mp.workprec(200):
        for b in fm.BACKENDS:
            u, mu, sigma, mdd = _indep(b)
            c = fm.constants(b)
            assert abs(c.u - u) <= u * mpf(2) ** -150
            assert abs(c.mu - mu) <= mu * mpf(2) ** -150
            assert abs(c.sigma - sigma) <= sigma * mpf(2) ** -150
            assert abs(fm.mu_dd_bound() - mdd) <= mdd * mpf(2) ** -150


# Verifies: TST-006, NUM-040
def test_radix2_f64_bounds_by_hand() -> None:
    # The reviewer's hand calculation (review of PR #92): eta = mu + gamma_4 (sqrt2 + mu) with
    # mu ~ u gives about u (1 + 4 sqrt2) = 6.657 u; eps2 = lg eta/(1 - lg eta).
    hand = {2: "7.39059e-16", 65536: "1.18249e-14"}  # lint: allow-literal(reviewer's hand values)
    for n, v in hand.items():
        assert mpmath.nstr(fm.bounds(n, "F64").forward, 6) == v


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize("n", [1, 2, 64, 4096])  # lint: allow-literal(lengths)
def test_radix2_input_limit_is_max_over_2n(n: int) -> None:
    plan = fm.make_plan(n, "F64")
    lim, down = fm.input_limit(plan, mpf(0))
    assert down == fm.MAX_F64 / (2 * n)
    with mp.workprec(200):
        assert lim == mpf(fm.MAX_F64) / (2 * n)


# Verifies: TST-006, NUM-040
@pytest.mark.parametrize("n", [5, 12])
def test_signal_definitions_recomputed(n: int) -> None:
    # ADR-0015's signals, recomputed here from their definitions and rounded to binary64.
    def rn(v: mpf) -> float:
        return float(v)

    def unit(num: int, den: int) -> tuple[mpf, mpf]:
        with mp.workprec(400):
            t = 2 * mpmath.pi * mpf(num) / den
            c, s = mpmath.cos(t), mpmath.sin(t)
            # exact zeros where the angle is a multiple of pi/2
            if (4 * num) % den == 0:
                c, s = mpmath.nint(c), mpmath.nint(s)
            return c, s

    k0 = max(1, n // 5)
    want: dict[str, list[tuple[float, float]]] = {
        "impulse0": [(1.0 if j == 0 else 0.0, 0.0) for j in range(n)],
        "impulse": [(1.0 if j == n // 3 else 0.0, 0.0) for j in range(n)],
        "constant": [(0.75, -0.5)] * n,  # lint: allow-literal(ADR-0015's constant 3/4 - i/2)
        "tone": [tuple(rn(v) for v in unit(k0 * j, n)) for j in range(n)],  # type: ignore[misc]
        "tone_off": [tuple(rn(v) for v in unit((8 * k0 + 3) * j, 8 * n)) for j in range(n)],  # type: ignore[misc]
        "chirp": [tuple(rn(v) for v in unit(j * j, 2 * n)) for j in range(n)],  # type: ignore[misc]
    }
    cancel = []
    for j in range(n):
        c, s = unit(k0 * j, n)
        with mp.workprec(400):
            cancel.append((rn(1 + c / 2**20), rn(s / 2**20)))
    want["cancel"] = cancel
    rng = random.Random(fm.seed_of(f"data:{n}:F64"))  # noqa: S311
    data = []
    for _ in range(n):
        a = (rng.getrandbits(54) - 2**53) / 2**53
        b = (rng.getrandbits(54) - 2**53) / 2**53
        data.append((a, b))
    want["data"] = data
    for name, w in want.items():
        assert fm.bf_to_f64(list(fm.cached_signal(name, n, "F64"))) == w, name


# ---------------------------------------------------------------------------------- ROADMAP 8.2
REPO = Path(__file__).resolve().parents[2]


def _fft_rows() -> dict[str, dict[str, object]]:
    data = tomllib.loads(fv.VECTOR_FILE.read_text(encoding="utf-8"))
    return {str(r["id"]): r for r in data["vector"]}


def _tol(row: dict[str, object], key: str = "abs") -> float:
    return float(row["tolerance"][key])  # type: ignore[index]


# Verifies: TST-002, NUM-040, NUM-041, API-010
def test_fft_toml_specification_rows_regenerate() -> None:
    """The rows that need no model run are regenerated exactly (the rest by fft-vectors-verify)."""
    rows = _fft_rows()
    for row in fv.spec_rows():
        assert rows[row["id"]] == row, row["id"]


# Verifies: TST-002, NUM-040
def test_fft_toml_records_the_current_model() -> None:
    sha = fv.model_sha256()
    computed = [r for r in _fft_rows().values() if "Computed with" in str(r["source"])]
    assert computed
    for r in computed:
        assert sha in str(r["source"]), r["id"]


# Verifies: TST-002, NUM-040, NUM-041, API-010
def test_fft_toml_has_every_row() -> None:
    ids = set(_fft_rows())
    for b in fm.BACKENDS:
        for n in fm.lengths(b):
            for kind in ("FWD", "RT"):
                assert f"FFT-{b}-N{n}-{kind}-BOUND" in ids
                assert f"FFT-{b}-N{n}-{kind}-TARGET" in ids
            assert f"FFT-{b}-N{n}-INPUT-LIMIT" in ids
            assert f"FFT-{b}-N{n}-TAU" in ids
            if not fm.is_pow2(n):
                assert f"FFT-{b}-N{n}-BETA" in ids
                assert f"FFT-N{n}-G" in ids
        for name in ("LINEARITY", "SHIFT", "PARSEVAL"):
            assert f"FFT-{b}-{name}-RATIO" in ids
        for name in ("OVERFLOW-EDGE", "UNDERFLOW"):
            assert f"FFT-{b}-{name}-MISMATCHES" in ids
    # The names ADR-0015 gives its rows are among them.
    for named in ("FFT-F64-TWIDDLE-ULP", "FFT-DD-TWIDDLE-ERR", "FFT-F64-CHIRP-ULP",
                  "FFT-DD-CHIRP-ERR", "FFT-DUAL-LINEARITY-MISMATCHES",
                  "FFT-FMA-SITES-MISMATCHES"):  # fmt: skip
        assert named in ids


# Verifies: TST-006, NUM-040
def test_fft_full_table_row_count_is_every_index() -> None:
    """FFT-GOLDEN-FULL-ROWS counts every index of every signal and registered length."""
    rows = _fft_rows()
    expected = sum(
        n * len(fm.SIGNALS) for b in fm.BACKENDS for n in fm.lengths(b)
    )  # recounted here, not by fft_vectors
    assert rows["FFT-GOLDEN-FULL-ROWS"]["value"] == expected
    committed = sum(
        n * len(fm.SIGNALS) for b in fm.BACKENDS for n in fm.lengths(b) if n <= fv.COMMIT_MAX
    )
    assert rows["FFT-GOLDEN-ROWS"]["value"] == committed


# Verifies: TST-002, NUM-040
def test_fft_margin_is_the_adr_s() -> None:
    """MARGIN is read from ADR-0015's text, not from the generator."""
    text = " ".join((REPO / "docs/adr/0015-fft.md").read_text(encoding="utf-8").split())
    m = re.search(
        r"They are (\d+) \N{MULTIPLICATION SIGN} the model's value rounded up to two",
        text,
    )
    assert m
    assert int(m.group(1)) == fv.MARGIN


def _interval(text: str) -> tuple[float, float]:
    """The interval a value printed with its significant digits stands for."""
    digits = len(text.replace("-", "").replace(".", "").split("e")[0].lstrip("0"))
    v = float(text)
    if v == 0:
        return 0.0, 0.0
    half = float(mpf(10) ** (math.floor(math.log10(v)) - digits + 1) / 2)
    return v - half, v + half


# Verifies: TST-002, NUM-040
def test_fft_targets_follow_the_calibration_convention() -> None:
    """Each target is min(up2(MARGIN x the printed at-bound figure), the bound row's value).

    The figure is allowed anywhere in its printed interval: a target or a bound row raised or
    lowered by hand, a changed MARGIN or rounding rule is caught without rerunning the model.
    """
    rows = _fft_rows()
    pat = re.compile(r"at the bounds ([0-9][0-9.e+-]*) ")
    checked = 0
    for vid, r in rows.items():
        if not vid.endswith("-TARGET"):
            continue
        m = pat.search(str(r["notes"]))
        assert m, vid
        lo, hi = _interval(m.group(1))
        bound = _tol(rows[vid.replace("-TARGET", "-BOUND")])
        k = _tol(r)
        t_lo = min(fv.up(fv.MARGIN * lo, 2), bound) if lo > 0 else 0.0
        t_hi = min(fv.up(fv.MARGIN * hi, 2), bound) if hi > 0 else 0.0
        assert t_lo <= k <= t_hi, (vid, k, t_lo, t_hi)
        assert k <= bound, vid
        assert ("F-7" in str(r["tolerance_rationale"])) == (k == bound and k > 0), vid
        checked += 1
    assert checked == 2 * sum(len(fm.lengths(b)) for b in fm.BACKENDS)


# Verifies: TST-002, NUM-040
@pytest.mark.parametrize(
    ("n", "backend"),
    [
        (2, "F64"),
        (3, "F64"),
        (100, "F64"),
        (1 << max(fm.RADIX2_K["F64"]), "F64"),
        (5, "DD"),
        (16, "DD"),
        (1 << 10, "DD"),
    ],
)
def test_fft_bound_rows_are_the_stated_bounds(n: int, backend: str) -> None:
    """Each -BOUND row is the stated bound (pinned independently above) rounded up to 6 digits."""
    rows = _fft_rows()
    bd = fm.bounds(n, backend)
    for kind, val in (("FWD", bd.forward), ("RT", bd.roundtrip)):
        k = _tol(rows[f"FFT-{backend}-N{n}-{kind}-BOUND"])
        assert k >= float(val)
        assert k <= float(val) * (1 + 1e-5)  # lint: allow-literal(six significant digits)


# Verifies: TST-002, NUM-040
def test_fft_n1_rows_are_exact() -> None:
    rows = _fft_rows()
    for b in fm.BACKENDS:
        for kind in ("FWD", "RT"):
            assert _tol(rows[f"FFT-{b}-N1-{kind}-BOUND"]) == 0
            assert _tol(rows[f"FFT-{b}-N1-{kind}-TARGET"]) == 0


# Verifies: TST-002, NUM-040, API-010
@pytest.mark.parametrize("n", [3, 5, 12, 100])  # lint: allow-literal(lengths)
def test_fft_input_limit_rows_recomputed(n: int) -> None:
    """The Bluestein limit from an independent G_n (direct sum) and the ADR expression."""
    rows = _fft_rows()
    m = 1
    while m < 2 * n - 1:
        m *= 2
    with mp.workprec(200):
        # B_k = sum over the conjugate chirp's support, directly (not fft_model's transform).
        big = mpf(0)
        for k in range(m):
            s = mpmath.mpc(0)
            for j in range(-(n - 1), n):
                s += mpmath.expjpi(mpf(j * j) / n) * mpmath.expjpi(-2 * mpf(k * (j % m)) / m)
            big = max(big, abs(s))
        lim = mpf(fm.MAX_F64) / (2 * mpmath.sqrt(2) * (big / mpmath.sqrt(n)) * m * n)
        for b in fm.BACKENDS:
            row = rows[f"FFT-{b}-N{n}-INPUT-LIMIT"]
            v = mpf(str(row["value"]))
            assert v >= lim
            assert v <= lim * (1 + mpf(10) ** -16)  # lint: allow-literal(17 digits, rounded up)
            assert _tol(row, "rel") == float(mpf(2) ** -fv.LIMIT_TOL_EXP)
    for b in fm.BACKENDS:
        row = (
            rows[f"FFT-{b}-N1024-INPUT-LIMIT"] if b == "F64" else rows[f"FFT-{b}-N4096-INPUT-LIMIT"]
        )
        nn = 1024 if b == "F64" else 4096  # lint: allow-literal(lengths)
        assert float(str(row["value"])) == fm.MAX_F64 / (2 * nn)


# Verifies: TST-002, NUM-040
@pytest.mark.parametrize(
    ("n", "backend"), [(8, "F64"), (100, "F64"), (5, "DD"), (1 << max(fm.RADIX2_K["DD"]), "DD")]
)
def test_fft_tau_rows_recomputed(n: int, backend: str) -> None:
    """tau from the amendment's formula, written out here (not fft_model.tau)."""
    e0 = mpf(2) ** (-1075 if backend == "F64" else -1072)  # lint: allow-literal(the ADR's e0)
    with mp.workprec(200):

        def t2(k: int) -> mpf:
            return 2 * int(math.log2(k)) * k * e0

        if fm.is_pow2(n):
            t = t2(n)
        else:
            m = 1
            while m < 2 * n - 1:
                m *= 2
            g = fm.g_n_upper(n)
            r2 = mpmath.sqrt(2)
            t = (2 * r2 * g * n * e0 + t2(m) * g * mpmath.sqrt(mpf(n) / m) + 2 * r2 * e0
                 + t2(m) / m + mpmath.sqrt(2 * n) * e0 + 2 * r2 * e0 * mpmath.sqrt(n))  # fmt: skip
        row = _fft_rows()[f"FFT-{backend}-N{n}-TAU"]
        assert (
            abs(mpf(str(row["value"])) - t) <= t * mpf(10) ** -16
        )  # lint: allow-literal(17 digits)


# Verifies: TST-002, NUM-040
@pytest.mark.parametrize("n", [3, 5, 1009])  # lint: allow-literal(lengths)
def test_fft_g_rows_are_the_exact_g(n: int) -> None:
    row = _fft_rows()[f"FFT-N{n}-G"]
    with mp.workprec(200):
        assert abs(mpf(str(row["value"])) - fm.g_n(n)) <= mpf(10) ** -14  # lint: allow-literal


# Verifies: TST-002, API-010
def test_fft_len_function_row_states_the_formulas() -> None:
    """The plan_len/work_len values in FFT-LEN-FUNCTIONS-MISMATCHES follow ADR-0015's formulas."""
    text = str(_fft_rows()["FFT-LEN-FUNCTIONS-MISMATCHES"]["quantity"])
    pat = re.compile(r"n = ([0-9^+ -]+?) -> (None|Some\((\d+)\)), (None|Some\((\d+)\))")
    seen = 0
    for m in pat.finditer(text):
        n = int(eval(m.group(1).replace("^", "**")))  # noqa: S307 - our own row text
        lim2, limb = 1 << 30, 1 << 29  # lint: allow-literal(ADR-0015 N_max)
        expect: tuple[int | None, int | None]
        if n == 0 or (fm.is_pow2(n) and n > lim2) or (not fm.is_pow2(n) and n > limb):
            expect = (None, None)
        elif fm.is_pow2(n):
            expect = (n, 0)
        else:
            mm = 1
            while mm < 2 * n - 1:
                mm *= 2
            expect = (3 * mm + 2 * n, 2 * mm)
        got = tuple(None if g is None else int(g) for g in (m.group(3), m.group(5)))
        assert got == expect, m.group(0)
        seen += 1
    assert seen == 7  # lint: allow-literal(the row's cases)


# Verifies: TST-002, NUM-040
def test_fft_sampled_rows_say_lower_bound() -> None:
    for vid, r in _fft_rows().items():
        if vid.endswith("-TARGET") and _tol(r) > 0:
            assert "lower bound" in str(r["tolerance_rationale"]), vid


# Verifies: TST-002, NUM-040
def test_fft_overflow_exponents_are_the_replay_s() -> None:
    rows = _fft_rows()
    for n in fv.OVERFLOW_N:
        fin, k = fm.overflow_edge(n)
        assert fin
        assert rows[f"FFT-F64-N{n}-OVERFLOW-EXP"]["value"] == k


# Verifies: TST-002, NUM-040, API-010
def test_fft_every_derived_row_matches_the_generator() -> None:
    """Every bound, tau, input-limit, beta, twiddle and chirp row against the generator (S7).

    About 30 CPU-seconds (the exact B of n = 65521 dominates): a tightened, widened or changed
    value of any of these rows fails pytest, not only the fft generator job.
    """
    rows = _fft_rows()
    for b in fm.BACKENDS:
        for n in fm.lengths(b):
            bd = fm.bounds(n, b)
            for kind, val in (("FWD", bd.forward), ("RT", bd.roundtrip)):
                assert _tol(rows[f"FFT-{b}-N{n}-{kind}-BOUND"]) == fv.up(val, 6), (b, n, kind)
            for fresh in (fv._limit_row(b, n), fv._tau_row(b, n)):
                assert rows[fresh["id"]] == fresh, fresh["id"]
            if not fm.is_pow2(n):
                beta_row = rows[f"FFT-{b}-N{n}-BETA"]
                assert _tol(beta_row) == fv.up(fm.beta_bound(n, b), 6), (b, n)
    rho = fv._component_rho("F64")
    with mp.workprec(200):
        f64_tol = fv.up(mpf(1) / 2 + rho * mpf(2) ** 53, 15)
    dd_tol = fv.up(fm.mu_dd_bound() / fm.UNIT["DD"], 6)
    for name in ("TWIDDLE", "CHIRP"):
        assert _tol(rows[f"FFT-F64-{name}-ULP"]) == f64_tol
        assert _tol(rows[f"FFT-DD-{name}-ERR"]) == dd_tol


# Verifies: TST-002, NUM-040
@pytest.mark.parametrize("backend", fm.BACKENDS)
def test_plan_sin_cos_arguments_stay_in_the_small_domain(backend: str) -> None:
    """Every plan point given to sin_cos reduces with k = 0 (ADR-0015 amendment, F-3).

    The crate's sin_cos reduces with k = round(theta.hi / FRAC_PI_2_3[0]); REAL-DD-SIN-SMALL-
    REL-ERR holds only for k = 0. theta = pi/4 (p' = den) is special-cased to sqrt(1/2).
    """
    bad, worst = fm.reduction_indices(backend)
    assert bad == 0
    assert fm.round_half_away(worst) == 0
    # The special case is needed: theta = pi_DD/4 itself would reduce with k = 1.
    th = fm.BinArith(fm.DD_BITS).mul(fm._pi_dd(), fm.BinArith(fm.DD_BITS).div_int(1, 4))
    assert fm.round_half_away(fm.to_float(th) / fm.FRAC_PI_2_HI) != 0


# Verifies: TST-002, NUM-040
def test_plan_uses_sqrt_half_at_pi_over_4() -> None:
    hi, lo = fm.sqrt_half_words()
    with mp.workprec(400):
        exact = mpmath.sqrt(mpf(1) / 2)
        assert hi == float(exact)
        assert lo == float(exact - mpf(hi))
    rows = _fft_rows()
    assert float(str(rows["FFT-SQRT-HALF-HI"]["value"])) == hi
    assert float(str(rows["FFT-SQRT-HALF-LO"]["value"])) == lo
    # An odd multiple of pi/4: twiddle k = L/8 of a length L >= 8 (angle pi/4).
    c, s = fm.unit_dd(*fm.twiddle_s(1, 8), None)
    want = fm.exact_add(fm.from_float(hi), fm.from_float(lo))
    assert c == want
    assert s == fm.neg(want)


# Verifies: TST-002, NUM-040
def test_model_pi_is_the_crate_s() -> None:
    """The model's pi_DD is the crate's DoubleDouble::PI words, read from dd.rs."""
    text = (REPO / "crates/ferro-fidelity-real/src/dd.rs").read_text(encoding="utf-8")
    m = re.search(
        r"const PI: Self = Self::from_normalized\(core::f64::consts::PI, ([0-9_.e-]+)\);", text
    )
    assert m
    assert (math.pi, float(m.group(1).replace("_", ""))) == fm.PI_DD_WORDS


# Verifies: TST-006
def test_check_mode_regenerates_the_fft_table() -> None:
    """`vectors_gen check` on the committed FFT table regenerates it (review of #93)."""
    assert golden.main(["check", str(fv.GOLDEN_DIR / fv.TABLE)]) == 0

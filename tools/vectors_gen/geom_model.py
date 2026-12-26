# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Error model of ADR-0020, 3D vectors and rotations (ROADMAP 14.1; TST-006, NUM-050, NUM-051).

The full proofs are in ``docs/validation/geom-error-model-14.1.md``. This module holds:

* :data:`PARAMS` -- the per-backend constants every bound is built from (the registered rows of
  ``real-backends.toml`` and ``elementary-functions.toml``, converted as ADR-0020 states).
* The bound functions (``bound_*``), each the closed form proved in the note: no first-order
  truncation, so each is a rigorous upper bound under the note's hypotheses (no overflow or
  underflow in an intermediate).
* The thresholds :func:`thresholds` (tau_O, tau_B, tau_E, tau_T and delta_max).
* The algorithms (``alg_*``), written once against :class:`Arith`, in the operation order the crate
  must follow (14.3): the order is part of the contract, since every bound counts its roundings.
* Three arithmetics: :class:`Exact` (mpmath at :data:`REF_BITS` bits, the reference),
  :class:`Binary64` (Python floats, IEEE binary64 round to nearest, no FMA; elementary functions
  correctly rounded through mpmath) and :class:`Perturbed` (mpmath, every operation moved by its
  full registered bound with a chosen sign: the adversary inside the error model).
* :func:`model_findings` -- every bound against the measured error of both models on the registered
  input families (:func:`families`).
* Dot2 (:func:`dot2`, :func:`cross2`) in exact binary64, checked against exact rationals.

Clean room (ADR-0004): the bounds are derived in the note from the floating-point model and the
cited papers' statements; no Orekit, Hipparchus or other implementation was read.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Protocol

import mpmath
from mpmath import mp, mpf

#: Precision of the reference (bits).
REF_BITS = 256

#: A backend number: float (binary64) or mpf (reference and perturbed models); mpmath is untyped.
Num = Any
V3 = tuple[Num, Num, Num]
Q4 = tuple[Num, Num, Num, Num]
M3 = tuple[V3, V3, V3]


def _mpf(x: object) -> mpf:
    return x if isinstance(x, mpf) else mpf(x)


def _m3(rows: Sequence[Sequence[Num]]) -> M3:
    """Return a 3x3 nested sequence as an M3."""
    return (
        (rows[0][0], rows[0][1], rows[0][2]),
        (rows[1][0], rows[1][1], rows[1][2]),
        (rows[2][0], rows[2][1], rows[2][2]),
    )


# --- Per-backend constants ----------------------------------------------------------------------


@dataclass(frozen=True)
class Params:
    """The backend's error constants (ADR-0020, Error bounds; all exact rationals as mpf).

    eps: addition, subtraction, multiplication (relative); eps_div: division (relative); h: hypot
    (relative); s: sin and cos (absolute, each); a: atan2 (absolute); r: sqrt (relative).
    """

    name: str
    eps: mpf
    eps_div: mpf
    h: mpf
    s: mpf
    a: mpf
    r: mpf
    rows: tuple[str, ...]


def _u(k: int) -> mpf:
    return mpf(2) ** (-k)


#: F64: u = 2^-53 for the four operations and sqrt (correctly rounded, REAL-F64-*-ULP 0.5 ulp);
#: the libm engineering targets in ulp converted as ADR-0020 states: hypot 2 ulp -> 4u relative,
#: sin/cos 1 ulp -> 2u absolute (|y| <= 1, ulp <= 2u), atan2 2 ulp -> 8u absolute (ulp(pi) = 4u).
#: DD: the registered relative and absolute rows in units of u^2 = 2^-106 (eps = the largest of
#: add 3, sub 3, mul 5; div 9.8; hypot 8; sin, cos and atan2 128; sqrt 3.125).
def _params() -> dict[str, Params]:
    with mp.workprec(REF_BITS):
        return _PARAMS_SPEC()


def _PARAMS_SPEC() -> dict[str, Params]:  # noqa: N802 - built at REF_BITS by _params
    return {
        "F64": Params(
            "F64",
            eps=_u(53),
            eps_div=_u(53),
            h=4 * _u(53),
            s=2 * _u(53),
            a=8 * _u(53),
            r=_u(53),
            rows=(
                "REAL-F64-ADD-ULP",
                "REAL-F64-SUB-ULP",
                "REAL-F64-MUL-ULP",
                "REAL-F64-DIV-ULP",
                "REAL-F64-SQRT-ULP",
                "REAL-F64-HYPOT-ULP",
                "REAL-F64-SIN-ULP",
                "REAL-F64-COS-ULP",
                "REAL-F64-ATAN2-ULP",
            ),
        ),
        "DD": Params(
            "DD",
            eps=5 * _u(106),
            eps_div=mpf(49) / 5 * _u(106),
            h=8 * _u(106),
            s=128 * _u(106),
            a=128 * _u(106),
            r=mpf(25) / 8 * _u(106),
            rows=(
                "REAL-DD-ADD-REL-ERR",
                "REAL-DD-SUB-REL-ERR",
                "REAL-DD-MUL-REL-ERR",
                "REAL-DD-DIV-REL-ERR",
                "REAL-DD-SQRT-REL-ERR",
                "REAL-DD-HYPOT-REL-ERR",
                "REAL-DD-SIN-ABS-ERR",
                "REAL-DD-COS-ABS-ERR",
                "REAL-DD-ATAN2-ABS-ERR",
            ),
        ),
    }


PARAMS: dict[str, Params] = _params()

#: The registered values the PARAMS above are built from: (row id, file, value in the row's unit).
#: The tests read the files and check each against this table (the constants are not retyped).
PARAM_SOURCES: dict[str, tuple[str, str]] = {
    "REAL-F64-ADD-ULP": ("real-backends.toml", "0.5"),
    "REAL-F64-SUB-ULP": ("real-backends.toml", "0.5"),
    "REAL-F64-MUL-ULP": ("real-backends.toml", "0.5"),
    "REAL-F64-DIV-ULP": ("real-backends.toml", "0.5"),
    "REAL-F64-SQRT-ULP": ("real-backends.toml", "0.5"),
    "REAL-F64-HYPOT-ULP": ("elementary-functions.toml", "2.0"),
    "REAL-F64-SIN-ULP": ("elementary-functions.toml", "1.0"),
    "REAL-F64-COS-ULP": ("elementary-functions.toml", "1.0"),
    "REAL-F64-ATAN2-ULP": ("elementary-functions.toml", "2.0"),
    "REAL-DD-ADD-REL-ERR": ("real-backends.toml", "3.0"),
    "REAL-DD-SUB-REL-ERR": ("real-backends.toml", "3.0"),
    "REAL-DD-MUL-REL-ERR": ("real-backends.toml", "5.0"),
    "REAL-DD-DIV-REL-ERR": ("real-backends.toml", "9.8"),
    "REAL-DD-SQRT-REL-ERR": ("real-backends.toml", "3.125"),
    "REAL-DD-HYPOT-REL-ERR": ("real-backends.toml", "8.0"),
    "REAL-DD-SIN-ABS-ERR": ("real-backends.toml", "128.0"),
    "REAL-DD-COS-ABS-ERR": ("real-backends.toml", "128.0"),
    "REAL-DD-ATAN2-ABS-ERR": ("real-backends.toml", "128.0"),
}


def gamma(n: int, eps: mpf) -> mpf:
    """gamma_n = n eps / (1 - n eps) (Higham 2002, section 3.1)."""
    return n * eps / (1 - n * eps)


def chord(t: mpf) -> mpf:
    """Lemma C: the largest distance between unit vectors n(x) and n(y) when ||y - x|| <= t ||x||.

    The angle between x and y is at most asin(t) (t < 1), and the chord of angle phi is
    2 sin(phi / 2) = sqrt(2 - 2 cos phi); at phi = asin(t) that is sqrt(2 - 2 sqrt(1 - t^2)).
    """
    t = _mpf(t)
    if t >= 1:
        return mpf(2)
    return mpmath.sqrt(2 - 2 * mpmath.sqrt(1 - t * t))


def nu(p: Params) -> mpf:
    """Lemma H: relative error of a two-level hypot tree (3- or 4-vector norm): (1 + h)^2 - 1."""
    return (1 + p.h) ** 2 - 1


def m_norm(p: Params) -> mpf:
    """Lemma N: per-component relative error of normalize (and of the C1 renormalisation).

    x_i / ||x|| computed as x_i (1 + d) / (||x|| (1 + nu)), |d| <= eps_div, |nu| <= nu(p):
    (1 + eps_div) / (1 - nu) - 1 is the larger side.
    """
    return (1 + p.eps_div) / (1 - nu(p)) - 1


def delta_max(p: Params) -> mpf:
    """|q.q - 1| of every stored quaternion (C1): ((1 + eps_div) / (1 - nu))^2 - 1 (Lemma N)."""
    return ((1 + p.eps_div) / (1 - nu(p))) ** 2 - 1


@dataclass(frozen=True)
class Thresholds:
    """The registered thresholds of ADR-0020 (ROADMAP 14.1)."""

    tau_o: mpf  # orthonormality and determinant (E1)
    tau_b: mpf  # antiparallel branch of between
    tau_e: mpf  # gimbal lock of to_euler
    tau_t: mpf  # TRIAD parallel pair
    delta_max: mpf  # |q.q - 1| of a stored quaternion


#: tau_O = 1024 eps, tau_B = 64 eps; tau_E = tau_T = 2^-26 (F64) and 2^-52 (DD), about sqrt(eps).
TAU_O_EPS = 1024
TAU_B_EPS = 64
TAU_E_EXP = {"F64": 26, "DD": 52}


def thresholds(p: Params) -> Thresholds:
    """Return the thresholds for backend ``p`` (the note, section 4)."""
    tau_e = mpf(2) ** (-TAU_E_EXP[p.name])
    return Thresholds(
        tau_o=TAU_O_EPS * p.eps,
        tau_b=TAU_B_EPS * p.eps,
        tau_e=tau_e,
        tau_t=tau_e,
        delta_max=delta_max(p),
    )


# --- Bounds (the note, section 3; each a rigorous closed form) ----------------------------------


def bound_dot(p: Params) -> mpf:
    """|fl(a.b) - a.b| <= gamma_3 sum |a_i b_i| (coefficient of sum |a_i b_i|)."""
    return gamma(3, p.eps)


def bound_cross_component(p: Params) -> mpf:
    """|e_i| <= gamma_2 (|a_j b_k| + |a_k b_j|)."""
    return gamma(2, p.eps)


def bound_cross_norm(p: Params) -> mpf:
    """||e|| <= sqrt(2) gamma_2 ||a|| ||b||."""
    return mpmath.sqrt(2) * gamma(2, p.eps)


def bound_norm_sq(p: Params) -> mpf:
    """Relative error of norm_sq: gamma_3."""
    return gamma(3, p.eps)


def bound_norm(p: Params) -> mpf:
    """Relative error of norm = hypot(hypot(x, y), z): (1 + h)^2 - 1."""
    return nu(p)


def bound_normalize(p: Params) -> mpf:
    """Per-component relative error of normalize, and |norm(a_hat) - 1|: Lemma N."""
    return m_norm(p)


def bound_angle(p: Params) -> mpf:
    """Absolute error of angle(a, b) = atan2(||a x b||, a.b), uniform in theta.

    With r = ||a|| ||b||: |dS| <= sqrt2 g2 r + nu (r + sqrt2 g2 r), |dC| <= g3 r;
    D = ||(dS, dC)|| / r;
    the arc from (S, C) to (S^, C^) stays at distance >= r - |d| from the origin, so the angle moves
    by at most D / (1 - D); plus atan2's own a.
    """
    g2, g3, n = gamma(2, p.eps), gamma(3, p.eps), nu(p)
    ds = mpmath.sqrt(2) * g2 + n * (1 + mpmath.sqrt(2) * g2)
    d = mpmath.sqrt(ds**2 + g3**2)
    return d / (1 - d) + p.a


def bound_hamilton_rel(p: Params) -> mpf:
    """||fl(p x q) - p x q|| <= 2 gamma_4 ||p|| ||q|| (= 2 gamma_4 ||p x q||)."""
    return 2 * gamma(4, p.eps)


def bound_then(p: Params) -> mpf:
    """d(then) <= chord(2 gamma_4) + m (Lemmas C and N; the product's norm is ||p|| ||q||)."""
    return chord(bound_hamilton_rel(p)) + m_norm(p)


def to_matrix_entry_errors(p: Params) -> tuple[mpf, mpf]:
    """Return (rho_d, rho_o): the rounding of a diagonal and an off-diagonal entry, |q|^2 <= 1 + dm.

    Not c_d: in ADR-0020, c_d is the excess of between's branch test (:func:`between_errors`).
    """
    dm = delta_max(p)
    g2 = gamma(2, p.eps)
    rho_d = 2 * g2 * (1 + dm) + p.eps * (1 + 2 * dm + 2 * g2 * (1 + dm))
    rho_o = g2 * (1 + dm)
    return rho_d, rho_o


def bound_to_matrix(p: Params) -> tuple[mpf, mpf]:
    """Per-entry error of to_matrix against the exact matrix R of the stored rotation.

    M (the formula on the stored q, q.q = 1 + delta) equals R + delta (R - I): diagonal entries move
    by at most 2|delta|, off-diagonal by |delta|; plus the rounding (rho_d, rho_o).
    """
    dm = delta_max(p)
    rho_d, rho_o = to_matrix_entry_errors(p)
    return rho_d + 2 * dm, rho_o + dm


def bound_apply(p: Params) -> mpf:
    """||fl(apply(q, v)) - R v|| <= B ||v||.

    B = sqrt3 (g3 (1 + 2 dm + DM) + DM) + 2 dm, DM = sqrt(rho_d^2 + 2 rho_o^2) (a row's rounding);
    the 2 dm is ||delta (R - I)||_2 <= 2|delta| (c_q = 2).
    """
    dm = delta_max(p)
    rho_d, rho_o = to_matrix_entry_errors(p)
    dmr = mpmath.sqrt(rho_d**2 + 2 * rho_o**2)
    g3 = gamma(3, p.eps)
    return mpmath.sqrt(3) * (g3 * (1 + 2 * dm + dmr) + dmr) + 2 * dm


def shepperd_eq(p: Params, eta: mpf) -> mpf:
    """Lemma S: d(Shepperd kernel + renormalisation) for M = R + E, max|E_ij| <= eta.

    E_t bounds the rounding of the four candidates; dt = E_t + 5 eta their total error; the chosen
    candidate's exact value is >= 1 - 2 dt; kappa the relative error of q_k; A, B the absolute and
    relative parts of the error of the other three; E_q = max(kappa, B) + sqrt3 A;
    d <= chord(E_q) + m.
    """
    e, g2 = p.eps, gamma(2, p.eps)
    tr = 3 * g2 * (1 + eta)
    e0 = tr + e * (4 + 3 * eta + tr)
    a_k = e * (3 + 2 * eta)
    e1 = a_k + tr + e * (4 + 5 * eta + a_k + tr)
    dt = max(e0, e1) + 5 * eta
    t_min = 1 - 2 * dt
    up = mpmath.sqrt(1 + dt / t_min) * (1 + p.r) - 1
    dn = 1 - mpmath.sqrt(1 - dt / t_min) * (1 - p.r)
    kappa = max(up, dn)
    a_abs = (2 * eta + e * (2 + 2 * eta)) * (1 + p.eps_div) / (2 * mpmath.sqrt(t_min) * (1 - kappa))
    b_rel = (1 + p.eps_div) / (1 - kappa) - 1
    e_q = max(kappa, b_rel) + mpmath.sqrt(3) * a_abs
    return chord(e_q) + m_norm(p)


def bound_from_matrix(p: Params, eta: mpf) -> mpf:
    """d(from_matrix) <= Lemma S at eta, for every rotation R with max|M - R| <= eta."""
    return shepperd_eq(p, eta)


def eta_of_tau_o(p: Params) -> mpf:
    """Bound the distance eta of an input passing E1 from a rotation: <= 3 tau_O'.

    max|M - U| <= ||M^T M - I||_2, U the polar factor (Higham 1986):
    ||M - U||_2 <= ||M^T M - I||_2 / (1 + sigma_min) <= ||M^T M - I||_2,
    and the spectral norm is at most 3 times the largest entry; tau_O' = tau_O plus the check's own
    rounding (a three-term dot product of rows of norm <= 2: gamma_3 * 4, then the subtraction).
    """
    th = thresholds(p)
    return 3 * (th.tau_o + 4 * gamma(3, p.eps) + 2 * p.eps)


def bound_from_axis_angle(p: Params) -> mpf:
    """Bound d(from_axis_angle) by chord(E) + m.

    E = ||(s, s (1 + m)(1 + eps) + m (1 + eps) + eps)||.
    """
    m = m_norm(p)
    vec = p.s * (1 + m) * (1 + p.eps) + m * (1 + p.eps) + p.eps
    e = mpmath.sqrt(p.s**2 + vec**2)
    return chord(e) + m


def bound_to_axis_angle(p: Params) -> mpf:
    """Absolute error of the angle 2 atan2(||v||, q0): 2 (nu / (1 - nu) + a)."""
    n = nu(p)
    return 2 * (n / (1 - n) + p.a)


def bound_from_euler(p: Params) -> mpf:
    """d(from_euler) <= 3 chord(sqrt2 s) + 2 (chord(2 gamma_4) + m)."""
    return 3 * chord(mpmath.sqrt(2) * p.s) + 2 * bound_then(p)


def euler_entry_errors(p: Params) -> tuple[mpf, mpf]:
    """(e_d, e_o): to_matrix entry errors against R (bound_to_matrix)."""
    return bound_to_matrix(p)


def bound_to_euler_beta(p: Params, proper: bool) -> mpf:
    """Absolute error of the middle angle, uniform in beta."""
    e_d, e_o = euler_entry_errors(p)
    if proper:
        # beta = atan2(hypot(M_ij, M_im), M_ii): y from two off-diagonals, x a diagonal
        dy = mpmath.sqrt(2) * e_o
        dy = dy + p.h * (1 + dy)
        dx = e_d
    else:
        # beta = atan2(p M_ik, hypot(M_ii, M_ij)): y an off-diagonal, x from a diagonal and an off
        dy = e_o
        dx = mpmath.sqrt(e_d**2 + e_o**2)
        dx = dx + p.h * (1 + dx)
    d = mpmath.sqrt(dx**2 + dy**2)
    return d / (1 - d) + p.a


def outer_numer(p: Params, proper: bool) -> mpf:
    """D of the outer angles: atan2 of two entries of magnitude |cos b| (TB) or |sin b| (proper)."""
    e_d, e_o = euler_entry_errors(p)
    if proper:
        return mpmath.sqrt(2) * e_o
    return mpmath.sqrt(e_d**2 + e_o**2)


def bound_to_euler_outer(p: Params, proper: bool, radius: mpf) -> mpf:
    """Absolute error of alpha and gamma: D / (radius - D) + a, radius = |cos b| or |sin b|."""
    d = outer_numer(p, proper)
    return d / (_mpf(radius) - d) + p.a


def between_errors(p: Params) -> tuple[mpf, mpf]:
    """(e_c, e_w): errors of the computed 1 + u.v and u x v from the normalised inputs."""
    m = m_norm(p)
    e_dot = 2 * m + m * m + gamma(3, p.eps) * (1 + m) ** 2
    e_c = e_dot + p.eps * (2 + e_dot)
    e_w = 2 * m + m * m + mpmath.sqrt(2) * gamma(2, p.eps) * (1 + m) ** 2
    return e_c, e_w


def bound_between(p: Params, cos_half: mpf) -> mpf:
    """d(between) in the main branch: chord(E / (2 cos(phi/2))) + m, E = ||(e_c, e_w)||."""
    e_c, e_w = between_errors(p)
    e = mpmath.sqrt(e_c**2 + e_w**2)
    return chord(e / (2 * _mpf(cos_half))) + m_norm(p)


def bound_between_anti(p: Params) -> mpf:
    """Bound the antiparallel branch's image ||fl(apply(q, u_n)) - v_n||.

    The bound is sqrt(2 (tau_B + c_d)) + 2 |a'.u_n| + B_apply, with c_d = e_c (the branch-test
    excess, :func:`between_errors`) and |a'.u_n| <= (g2 / (1 - g2) + 2 chord(eps_d)) (1 + m) + e_u:
    u~ = normalize(u^) is within e_u = m + chord(m) of u_n; x = u~ x e_k is computed with relative
    error <= gamma_2 per component, so |n(x^).u~| <= g2 / (1 - g2) ||u~||; the two normalisations of
    the axis (orthogonal's, then C1's) scale its components by (1 + d_i), |d_i| <= eps_d, around a
    common factor, so the direction moves by at most 2 chord(eps_d). B_apply is the rounding of
    apply (#111 review).
    """
    th = thresholds(p)
    c_d, _ = between_errors(p)
    m = m_norm(p)
    g2 = gamma(2, p.eps)
    e_u = m + chord(m)
    a_dot = (g2 / (1 - g2) + 2 * chord(p.eps_div)) * (1 + m) + e_u
    return mpmath.sqrt(2 * (th.tau_b + c_d)) + 2 * a_dot + bound_apply(p)


def bound_between_anti_with(p: Params, excess: mpf) -> mpf:
    """Return the antiparallel bound with ``excess`` in place of c_d (evidence only, 14.1 check)."""
    th = thresholds(p)
    return (
        bound_between_anti(p)
        - mpmath.sqrt(2 * (th.tau_b + between_errors(p)[0]))
        + mpmath.sqrt(2 * (th.tau_b + excess))
    )


def triad_eta(p: Params, sin1: mpf, sin2: mpf) -> mpf:
    """Frobenius error of R^ = T_v T_u^T (Lemma T), from the two pairs' sines."""
    m = m_norm(p)
    g2, g3 = gamma(2, p.eps), gamma(3, p.eps)

    def triad(sin_phi: mpf) -> mpf:
        e_x = m * (1 + m) + m + mpmath.sqrt(2) * g2 * (1 + m) ** 2
        e_2 = chord(e_x / _mpf(sin_phi)) + m
        e_3 = m * (1 + e_2) + e_2 + mpmath.sqrt(2) * g2 * (1 + m) * (1 + e_2)
        return mpmath.sqrt(m * m + e_2 * e_2 + e_3 * e_3)

    eu, ev = triad(sin1), triad(sin2)
    r3 = mpmath.sqrt(3)
    # ||T^_v T^_u^T - T_v T_u^T||_F <= E_v + E_u + E_v E_u (T orthogonal), plus the rounding of the
    # nine three-term dot products:
    # gamma_3 ||T^_v||_F ||T^_u||_F <= gamma_3 (sqrt3 + E_v)(sqrt3 + E_u)
    return ev + eu + ev * eu + g3 * (r3 + ev) * (r3 + eu)


def bound_triad(p: Params, sin1: mpf, sin2: mpf) -> mpf:
    """d(TRIAD) <= Lemma S at eta = the Frobenius error of R^ (max entry <= Frobenius)."""
    return shepperd_eq(p, triad_eta(p, sin1, sin2))


def bound_rate(p: Params) -> mpf:
    """||fl(quaternion_rate) - exact|| <= gamma_4 ||q|| ||omega|| (the 1/2 is exact)."""
    return gamma(4, p.eps)


def bound_angular_velocity(p: Params, dq: mpf) -> mpf:
    """Bound ||fl(angular_velocity) - omega_true|| / (||q|| ||q_dot||).

    The bound is 2 sqrt3 gamma_4 + 2 |dq| / (1 - |dq|).

    omega_true = 2 vec(n(q)* x d/dt n(q)) = 2 vec(q* x q_dot) / ||q||^2 for a raw q, dq = q.q - 1.
    """
    return 2 * mpmath.sqrt(3) * gamma(4, p.eps) + 2 * abs(_mpf(dq)) / (1 - abs(_mpf(dq)))


#: First-order constants (the note's table): the leading term of each closed form. The tests check
#: |closed form / first order - 1| <= 1e-6 at the backend's eps, which pins every closed form.
def first_order(p: Params) -> dict[str, mpf]:
    """Return the leading term of each closed-form bound (the note, section 3)."""
    e, h, s, a, r, ed = p.eps, p.h, p.s, p.a, p.r, p.eps_div
    r2, r3 = mpmath.sqrt(2), mpmath.sqrt(3)
    m = 2 * h + ed
    dm = 4 * h + 2 * ed
    ed_m, eo_m = 5 * e + 2 * dm, 2 * e + dm
    th = thresholds(p)
    return {
        "dot": 3 * e,
        "cross_component": 2 * e,
        "cross_norm": 2 * r2 * e,
        "norm_sq": 3 * e,
        "to_euler_beta_tb": mpmath.sqrt((mpmath.sqrt(ed_m**2 + eo_m**2) + h) ** 2 + eo_m**2) + a,
        "to_euler_beta_proper": mpmath.sqrt((r2 * eo_m + h) ** 2 + ed_m**2) + a,
        "to_euler_outer_tb": mpmath.sqrt(ed_m**2 + eo_m**2),
        "to_euler_outer_proper": r2 * eo_m,
        "between_anti": mpmath.sqrt(2 * (th.tau_b + 2 * m + 5 * e))
        + 4 * m
        + 4 * e
        + 4 * ed
        + r3 * (3 + mpmath.sqrt(33)) * e
        + 2 * dm,
        "between_anti_linear": 4 * m + 4 * e + 4 * ed + r3 * (3 + mpmath.sqrt(33)) * e + 2 * dm,
        "triad_right_angles": _triad_first(p),
        "norm": 2 * h,
        "normalize": m,
        "angle": mpmath.sqrt((2 * r2 * e + 2 * h) ** 2 + 9 * e * e) + a,
        "then": 8 * e + m,
        "to_matrix_diag": 5 * e + 2 * dm,
        "to_matrix_off": 2 * e + dm,
        "apply": r3 * (3 + mpmath.sqrt(33)) * e + 2 * dm,
        "from_matrix_0": (mpf(13) / 2 + r3) * e + r + ed + m,
        "from_axis_angle": mpmath.sqrt(s * s + (s + m + e) ** 2) + m,
        "to_axis_angle": 2 * (2 * h + a),
        "from_euler": 3 * r2 * s + 2 * (8 * e + m),
        "rate": 4 * e,
        "angular_velocity_0": 8 * r3 * e,
        "between_excess": 2 * m + 5 * e,
        "delta_max": dm,
    }


def _triad_first(p: Params) -> mpf:
    """Leading term of the TRIAD bound at sin(phi_1) = sin(phi_2) = 1 (Lemma T, then Lemma S)."""
    e, r2, r3 = p.eps, mpmath.sqrt(2), mpmath.sqrt(3)
    m = 2 * p.h + p.eps_div
    e_x = 2 * m + 2 * r2 * e
    e_2 = e_x + m
    e_3 = m + e_2 + 2 * r2 * e
    eta = 2 * mpmath.sqrt(m * m + e_2 * e_2 + e_3 * e_3) + 9 * e
    kappa = (13 * e + 5 * eta) / 2 + p.r
    return kappa + p.eps_div + r3 * (eta + e) + m


def closed_forms(p: Params) -> dict[str, mpf]:
    """Return the closed forms matching :func:`first_order`'s keys."""
    md, mo = bound_to_matrix(p)
    return {
        "dot": bound_dot(p),
        "cross_component": bound_cross_component(p),
        "cross_norm": bound_cross_norm(p),
        "norm_sq": bound_norm_sq(p),
        "to_euler_beta_tb": bound_to_euler_beta(p, proper=False),
        "to_euler_beta_proper": bound_to_euler_beta(p, proper=True),
        "to_euler_outer_tb": outer_numer(p, proper=False),
        "to_euler_outer_proper": outer_numer(p, proper=True),
        "between_anti": bound_between_anti(p),
        "between_anti_linear": bound_between_anti(p)
        - mpmath.sqrt(2 * (thresholds(p).tau_b + between_errors(p)[0])),
        "triad_right_angles": bound_triad(p, mpf(1), mpf(1)),
        "norm": bound_norm(p),
        "normalize": bound_normalize(p),
        "angle": bound_angle(p),
        "then": bound_then(p),
        "to_matrix_diag": md,
        "to_matrix_off": mo,
        "apply": bound_apply(p),
        "from_matrix_0": bound_from_matrix(p, mpf(0)),
        "from_axis_angle": bound_from_axis_angle(p),
        "to_axis_angle": bound_to_axis_angle(p),
        "from_euler": bound_from_euler(p),
        "rate": bound_rate(p),
        "angular_velocity_0": bound_angular_velocity(p, mpf(0)),
        "between_excess": between_errors(p)[0],
        "delta_max": delta_max(p),
    }


def first_order_findings(p: Params) -> list[str]:
    """Report a closed form more than 1e-6 (relative) away from its leading term."""
    found: list[str] = []
    with mp.workprec(REF_BITS):
        fo, cf = first_order(p), closed_forms(p)
        if set(fo) != set(cf):
            return [f"GEOM-FIRST-ORDER {p.name}: key sets differ"]
        for k in sorted(fo):
            ratio = cf[k] / fo[k]
            if abs(ratio - 1) > mpf("1e-6"):
                found.append(
                    f"GEOM-FIRST-ORDER {p.name} {k}: closed / first order = "
                    f"{mpmath.nstr(ratio, 10)}"
                )
    return found


@dataclass(frozen=True)
class SourceCheck:
    """One entry check of ADR-0020's source-checks section (ROADMAP 14.1)."""

    source: str
    status: str
    outcome: str


#: The entry checks and their outcome. No bound rests on a citation the note does not prove itself:
#: where the primary text was not accessible, the statement is proved in the note (or checked
#: exactly by geom-conventions) and the citation stays as attribution only.
SOURCE_CHECKS: tuple[SourceCheck, ...] = (
    SourceCheck(
        "Ogita, Rump and Oishi 2005",
        "verified against the published text (2026-12-24)",
        "Prop. 5.5 and (5.6) as used by the D3 rows; checked by exact simulation (geom-dot2)",
    ),
    SourceCheck(
        "Dekker 1971",
        "verified through Ogita, Rump and Oishi 2005 (Split, TwoProduct; their reference [10])",
        "split overflow limit fixed in the note: (2^27 + 1)|x| is finite for |x| <= 2^996; "
        "the range rule adds fl(max|a| max|b|) <= 2^996 (#111 review)",
    ),
    SourceCheck(
        "Higham 2002",
        "book not accessible here; equation number not confirmed",
        "the inner-product bound |x^T y - fl(x^T y)| <= gamma_n |x|^T |y| is proved in the note "
        "(Lemma D); every row rests on that proof; the citation stays as attribution",
    ),
    SourceCheck(
        "Higham 1986",
        "polar factor, used for eta(tau_O); not read",
        "||M - U||_2 = max|sigma_i - 1| <= ||M^T M - I||_2 / (1 + sigma_min) proved in the note",
    ),
    SourceCheck(
        "Shepperd 1978",
        "attribution only; the published form not accessible here",
        "the four candidates and the six off-diagonal identities proved in the note (Lemma S) and "
        "checked exactly at every pivot (geom-conventions)",
    ),
    SourceCheck(
        "Shuster 1993",
        "the scan could not be read as text",
        "the convention is ADR-0020's own (active, q_b x q_a for a.then(b)); M v = q v q* and the "
        "composition order checked exactly",
    ),
    SourceCheck(
        "Shoemake 1994",
        "not accessible here",
        "the axis-and-parity scheme is defined in ADR-0020 and checked exactly for all twelve "
        "sequences, including the composite angle at gimbal lock",
    ),
    SourceCheck(
        "Black 1964; Shuster and Oh 1981",
        "TRIAD construction; not read",
        "T_v T_u^T maps u1 to v1 and the u-plane to the v-plane: checked exactly",
    ),
    SourceCheck(
        "Markley and Crassidis 2014",
        "kinematics; not read",
        "q_dot = 1/2 q x (0, omega) for a body-frame omega and omega = 2 vec(q* x q_dot) "
        "checked by exact differentiation of q(t) = q_a x exp(t omega / 2)",
    ),
)


def expected_operations() -> set[str]:
    """Every operation name the model must measure for each backend."""
    return {
        "dot",
        "cross",
        "cross_component",
        "norm_sq",
        "norm",
        "normalize",
        "angle",
        "then",
        "then_chain8",
        "delta_max",
        "apply",
        "apply_inverse",
        "to_matrix",
        "from_matrix",
        "from_axis_angle",
        "to_axis_angle",
        "from_euler",
        "to_euler_beta",
        "to_euler_outer",
        "between",
        "between_anti",
        "triad",
        "eta_of_tau_o",
        "from_matrix_e1",
        "rate",
        "angular_velocity",
    }


# --- Arithmetics ----------------------------------------------------------------------------------


class Arith(Protocol):
    """The operations the algorithms use; ``half``, ``twice``, ``four`` and ``neg`` are exact."""

    def c(self, x: object) -> Num: ...  # noqa: D102
    def add(self, x: Num, y: Num) -> Num: ...  # noqa: D102
    def sub(self, x: Num, y: Num) -> Num: ...  # noqa: D102
    def mul(self, x: Num, y: Num) -> Num: ...  # noqa: D102
    def div(self, x: Num, y: Num) -> Num: ...  # noqa: D102
    def sqrt(self, x: Num) -> Num: ...  # noqa: D102
    def hypot(self, x: Num, y: Num) -> Num: ...  # noqa: D102
    def sin_cos(self, x: Num) -> tuple[Num, Num]: ...  # noqa: D102
    def atan2(self, y: Num, x: Num) -> Num: ...  # noqa: D102


class Exact:
    """mpmath at REF_BITS bits: the reference."""

    def c(self, x: object) -> mpf:  # noqa: D102
        return _mpf(x)

    def add(self, x: Num, y: Num) -> mpf:  # noqa: D102
        return _mpf(x) + y

    def sub(self, x: Num, y: Num) -> mpf:  # noqa: D102
        return _mpf(x) - y

    def mul(self, x: Num, y: Num) -> mpf:  # noqa: D102
        return _mpf(x) * y

    def div(self, x: Num, y: Num) -> mpf:  # noqa: D102
        return _mpf(x) / y

    def sqrt(self, x: Num) -> mpf:  # noqa: D102
        return mpmath.sqrt(x)

    def hypot(self, x: Num, y: Num) -> mpf:  # noqa: D102
        return mpmath.hypot(x, y)

    def sin_cos(self, x: Num) -> tuple[mpf, mpf]:  # noqa: D102
        return mpmath.sin(x), mpmath.cos(x)

    def atan2(self, y: Num, x: Num) -> mpf:  # noqa: D102
        return mpmath.atan2(y, x)


def _cr(x: mpf) -> float:
    """Round an mpf to the nearest binary64 (ties to even)."""
    return float(mpmath.mpf(x))


class Binary64:
    """IEEE binary64, round to nearest, no FMA (Python floats); correctly rounded functions.

    Correctly rounded functions are within every registered ulp target, so this is one admissible
    backend inside the error model, not the worst case (that is :class:`Perturbed`).
    """

    def c(self, x: object) -> float:  # noqa: D102
        return float(_mpf(x))

    def add(self, x: Num, y: Num) -> float:  # noqa: D102
        return float(x) + float(y)

    def sub(self, x: Num, y: Num) -> float:  # noqa: D102
        return float(x) - float(y)

    def mul(self, x: Num, y: Num) -> float:  # noqa: D102
        return float(x) * float(y)

    def div(self, x: Num, y: Num) -> float:  # noqa: D102
        return float(x) / float(y)

    def sqrt(self, x: Num) -> float:  # noqa: D102
        return math.sqrt(float(x))

    def hypot(self, x: Num, y: Num) -> float:  # noqa: D102
        return _cr(mpmath.hypot(mpf(float(x)), mpf(float(y))))

    def sin_cos(self, x: Num) -> tuple[float, float]:  # noqa: D102
        t = mpf(float(x))
        return _cr(mpmath.sin(t)), _cr(mpmath.cos(t))

    def atan2(self, y: Num, x: Num) -> float:  # noqa: D102
        return _cr(mpmath.atan2(mpf(float(y)), mpf(float(x))))


class Perturbed:
    """mpmath; every operation's result moved by its full registered bound, sign from ``signs``.

    ``signs`` cycles: a sequence of +1/-1 (all +, all -, alternating, or seeded). Relative bounds
    multiply by (1 + sign * bound); absolute ones (sin, cos, atan2) add sign * bound.
    """

    def __init__(self, p: Params, signs: Sequence[int]) -> None:
        self.p = p
        self.signs = list(signs)
        self.k = 0

    def _s(self) -> int:
        v = self.signs[self.k % len(self.signs)]
        self.k += 1
        return v

    def c(self, x: object) -> mpf:  # noqa: D102
        return _mpf(x)

    def _rel(self, v: mpf, b: mpf) -> mpf:
        return v * (1 + self._s() * b)

    def add(self, x: Num, y: Num) -> mpf:  # noqa: D102
        return self._rel(_mpf(x) + y, self.p.eps)

    def sub(self, x: Num, y: Num) -> mpf:  # noqa: D102
        return self._rel(_mpf(x) - y, self.p.eps)

    def mul(self, x: Num, y: Num) -> mpf:  # noqa: D102
        return self._rel(_mpf(x) * y, self.p.eps)

    def div(self, x: Num, y: Num) -> mpf:  # noqa: D102
        return self._rel(_mpf(x) / y, self.p.eps_div)

    def sqrt(self, x: Num) -> mpf:  # noqa: D102
        return self._rel(mpmath.sqrt(x), self.p.r)

    def hypot(self, x: Num, y: Num) -> mpf:  # noqa: D102
        return self._rel(mpmath.hypot(x, y), self.p.h)

    def sin_cos(self, x: Num) -> tuple[mpf, mpf]:  # noqa: D102
        return mpmath.sin(x) + self._s() * self.p.s, mpmath.cos(x) + self._s() * self.p.s

    def atan2(self, y: Num, x: Num) -> mpf:  # noqa: D102
        return mpmath.atan2(y, x) + self._s() * self.p.a


def sign_patterns(seed_label: str) -> list[tuple[str, list[int]]]:
    """Return the sign patterns of every perturbed run: all +, all -, alternating, two seeded."""
    out: list[tuple[str, list[int]]] = [("plus", [1]), ("minus", [-1]), ("alt", [1, -1])]
    for k in (1, 2):
        rng = random.Random(f"geom-14.1:{seed_label}:{k}")  # noqa: S311 - not security
        out.append((f"seeded{k}", [rng.choice((-1, 1)) for _ in range(97)]))
    return out


# --- Algorithms (the operation order is the contract for 14.3) ----------------------------------


class GeomError(Exception):
    """A GeomError of ADR-0020 (its variant name in ``kind``)."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


def dot(ar: Arith, a: V3, b: V3) -> Num:
    """((a0 b0 + a1 b1) + a2 b2)."""
    return ar.add(ar.add(ar.mul(a[0], b[0]), ar.mul(a[1], b[1])), ar.mul(a[2], b[2]))


def cross(ar: Arith, a: V3, b: V3) -> V3:
    """(a1 b2 - a2 b1, a2 b0 - a0 b2, a0 b1 - a1 b0)."""
    return (
        ar.sub(ar.mul(a[1], b[2]), ar.mul(a[2], b[1])),
        ar.sub(ar.mul(a[2], b[0]), ar.mul(a[0], b[2])),
        ar.sub(ar.mul(a[0], b[1]), ar.mul(a[1], b[0])),
    )


def norm_sq(ar: Arith, a: V3) -> Num:
    """((x x + y y) + z z)."""
    return ar.add(ar.add(ar.mul(a[0], a[0]), ar.mul(a[1], a[1])), ar.mul(a[2], a[2]))


def norm(ar: Arith, a: V3) -> Num:
    """hypot(hypot(x, y), z)."""
    return ar.hypot(ar.hypot(a[0], a[1]), a[2])


def normalize(ar: Arith, a: V3) -> V3:
    """Return (x / n, y / n, z / n), n = norm(a); ZeroVector for n = 0, NonFinite if not finite."""
    if not all(mpmath.isfinite(_mpf(c)) for c in a):
        raise GeomError("NonFinite")
    n = norm(ar, a)
    if _mpf(n) == 0:
        raise GeomError("ZeroVector")
    return (ar.div(a[0], n), ar.div(a[1], n), ar.div(a[2], n))


def angle(ar: Arith, a: V3, b: V3) -> Num:
    """atan2(norm(cross(a, b)), dot(a, b))."""
    return ar.atan2(norm(ar, cross(ar, a, b)), dot(ar, a, b))


def orthogonal(ar: Arith, a: V3) -> V3:
    """normalize(normalize(a) x e_k), e_k the axis of the smallest |component| (first on a tie)."""
    u = normalize(ar, a)
    mags = [abs(_mpf(c)) for c in u]
    k = mags.index(min(mags))
    e = tuple(ar.c(1 if i == k else 0) for i in range(3))
    return normalize(ar, cross(ar, u, e))


def hamilton(ar: Arith, p: Q4, q: Q4) -> Q4:
    """Return p x q, each component a left-to-right signed sum of four products."""

    def s4(terms: Sequence[tuple[int, Num, Num]]) -> Num:
        acc = ar.mul(terms[0][1], terms[0][2])
        if terms[0][0] < 0:
            acc = -acc
        for sg, x, y in terms[1:]:
            t = ar.mul(x, y)
            acc = ar.add(acc, t) if sg > 0 else ar.sub(acc, t)
        return acc

    p0, p1, p2, p3 = p
    q0, q1, q2, q3 = q
    return (
        s4([(1, p0, q0), (-1, p1, q1), (-1, p2, q2), (-1, p3, q3)]),
        s4([(1, p0, q1), (1, p1, q0), (1, p2, q3), (-1, p3, q2)]),
        s4([(1, p0, q2), (-1, p1, q3), (1, p2, q0), (1, p3, q1)]),
        s4([(1, p0, q3), (1, p1, q2), (-1, p2, q1), (1, p3, q0)]),
    )


def qnorm(ar: Arith, q: Q4) -> Num:
    """hypot(hypot(q0, q1), hypot(q2, q3)) (the pairwise tree)."""
    return ar.hypot(ar.hypot(q[0], q[1]), ar.hypot(q[2], q[3]))


def canonical(ar: Arith, q: Q4) -> Q4:
    """q0 > 0, or q0 = 0 and the first non-zero vector component > 0; every zero is +0."""
    vals = [_mpf(c) for c in q]
    flip = False
    for v in vals:
        if v != 0:
            flip = v < 0
            break
    out = [(-c if flip else c) for c in q]
    return tuple(ar.c(0) if _mpf(c) == 0 else c for c in out)


def renormalize(ar: Arith, q: Q4) -> Q4:
    """C1: q / qnorm(q), canonical sign."""
    if not all(mpmath.isfinite(_mpf(c)) for c in q):
        raise GeomError("NonFinite")
    n = qnorm(ar, q)
    if _mpf(n) == 0:
        raise GeomError("ZeroVector")
    return canonical(ar, tuple(ar.div(c, n) for c in q))


def then(ar: Arith, a: Q4, b: Q4) -> Q4:
    """a.then(b): renormalize(q_b x q_a)."""
    return renormalize(ar, hamilton(ar, b, a))


def inverse(ar: Arith, q: Q4) -> Q4:
    """Return the conjugate, re-canonicalised (needed when q0 = 0)."""
    return canonical(ar, (q[0], -q[1], -q[2], -q[3]))


def to_matrix(ar: Arith, q: Q4) -> M3:
    """M_ii = 1 - 2(q_j^2 + q_k^2); M_ij = 2(q_i q_j -+ q0 q_k) (active: M v = q v q*)."""
    q0, q1, q2, q3 = q
    one = ar.c(1)

    def diag(x: Num, y: Num) -> Num:
        return ar.sub(one, 2 * ar.add(ar.mul(x, x), ar.mul(y, y)))

    def off(x: Num, y: Num, z: Num, w: Num, plus: bool) -> Num:
        t1, t2 = ar.mul(x, y), ar.mul(z, w)
        return 2 * (ar.add(t1, t2) if plus else ar.sub(t1, t2))

    return (
        (diag(q2, q3), off(q1, q2, q0, q3, False), off(q1, q3, q0, q2, True)),
        (off(q1, q2, q0, q3, True), diag(q1, q3), off(q2, q3, q0, q1, False)),
        (off(q1, q3, q0, q2, False), off(q2, q3, q0, q1, True), diag(q1, q2)),
    )


def apply(ar: Arith, q: Q4, v: V3) -> V3:
    """to_matrix, then each row's dot product with v."""
    m = to_matrix(ar, q)
    return (dot(ar, m[0], v), dot(ar, m[1], v), dot(ar, m[2], v))


def apply_inverse(ar: Arith, q: Q4, v: V3) -> V3:
    """to_matrix, then each column's dot product with v (M^T v)."""
    m = to_matrix(ar, q)
    cols = tuple((m[0][c], m[1][c], m[2][c]) for c in range(3))
    return (dot(ar, cols[0], v), dot(ar, cols[1], v), dot(ar, cols[2], v))


def shepperd_pivot(ar: Arith, m: M3) -> tuple[int, list[Num]]:
    """Return the pivot (the first largest candidate) and the four candidates of Shepperd's method.

    t_0 = 1 + tr M and t_k = (1 + 2 M_kk) - tr M, tr M = (M_00 + M_11) + M_22.
    """
    one = ar.c(1)
    tr = ar.add(ar.add(m[0][0], m[1][1]), m[2][2])
    t = [ar.add(one, tr)] + [ar.sub(ar.add(one, 2 * m[k][k]), tr) for k in range(3)]
    tv = [_mpf(x) for x in t]
    return tv.index(max(tv)), t


def shepperd(ar: Arith, m: M3) -> Q4:
    """Shepperd's method: the largest of 1 + tr M and 1 + 2 M_kk - tr M (first on a tie)."""
    k, t = shepperd_pivot(ar, m)
    qk = ar.sqrt(t[k]) / 2
    f = 4 * qk
    if k == 0:
        q = (
            qk,
            ar.div(ar.sub(m[2][1], m[1][2]), f),
            ar.div(ar.sub(m[0][2], m[2][0]), f),
            ar.div(ar.sub(m[1][0], m[0][1]), f),
        )
    elif k == 1:
        q = (
            ar.div(ar.sub(m[2][1], m[1][2]), f),
            qk,
            ar.div(ar.add(m[0][1], m[1][0]), f),
            ar.div(ar.add(m[0][2], m[2][0]), f),
        )
    elif k == 2:
        q = (
            ar.div(ar.sub(m[0][2], m[2][0]), f),
            ar.div(ar.add(m[0][1], m[1][0]), f),
            qk,
            ar.div(ar.add(m[1][2], m[2][1]), f),
        )
    else:
        q = (
            ar.div(ar.sub(m[1][0], m[0][1]), f),
            ar.div(ar.add(m[0][2], m[2][0]), f),
            ar.div(ar.add(m[1][2], m[2][1]), f),
            qk,
        )
    return renormalize(ar, q)


def from_matrix(ar: Arith, m: M3, tau_o: mpf) -> Q4:
    """Check E1 (max|M^T M - I| and |det M - 1| <= tau_O), then Shepperd.

    NotOrthonormal and Improper are the two errors of E1.
    """
    if not all(mpmath.isfinite(_mpf(x)) for row in m for x in row):
        raise GeomError("NonFinite")
    cols = tuple((m[0][c], m[1][c], m[2][c]) for c in range(3))
    worst = mpf(0)
    for i in range(3):
        for j in range(3):
            g = dot(ar, cols[i], cols[j])
            d = ar.sub(g, ar.c(1 if i == j else 0))
            worst = max(worst, abs(_mpf(d)))
    if worst > tau_o:
        raise GeomError("NotOrthonormal")
    det = dot(ar, m[0], cross(ar, m[1], m[2]))
    if abs(_mpf(ar.sub(det, ar.c(1)))) > tau_o:
        raise GeomError("Improper")
    return shepperd(ar, m)


def from_quaternion(ar: Arith, q: Q4) -> Q4:
    """renormalize(q) (C1)."""
    return renormalize(ar, q)


def from_axis_angle(ar: Arith, n: V3, theta: Num) -> Q4:
    """n^ = normalize(n); (s, c) = sin_cos(theta / 2); renormalize((c, s n^))."""
    u = normalize(ar, n)
    s, c = ar.sin_cos(_half(theta))
    return renormalize(ar, (c, ar.mul(s, u[0]), ar.mul(s, u[1]), ar.mul(s, u[2])))


def _half(x: Num) -> Num:
    return x / 2


def to_angle(ar: Arith, q: Q4) -> Num:
    """2 atan2(hypot(hypot(q1, q2), q3), q0)."""
    v = ar.hypot(ar.hypot(q[1], q[2]), q[3])
    return 2 * ar.atan2(v, q[0])


AXES = "XYZ"
#: The twelve sequences: six Tait-Bryan (three distinct axes) and six proper Euler (k = i).
SEQUENCES = (
    "XYZ",
    "XZY",
    "YXZ",
    "YZX",
    "ZXY",
    "ZYX",
    "XYX",
    "XZX",
    "YXY",
    "YZY",
    "ZXZ",
    "ZYZ",
)


def seq_parts(seq: str) -> tuple[int, int, int, int, bool]:
    """(i, j, k, p, proper) with p = +1 when (i, j, m) is cyclic, m the axis other than i and j."""
    i, j, k = (AXES.index(c) for c in seq)
    m = 3 - i - j
    p = 1 if (j - i) % 3 == 1 else -1
    _ = m
    return i, j, k, p, k == i


def axis_quat(ar: Arith, axis: int, theta: Num) -> Q4:
    """(cos theta/2, sin theta/2 e_axis), not renormalised (the note: sqrt2 s each)."""
    s, c = ar.sin_cos(_half(theta))
    z = ar.c(0)
    v = [z, z, z]
    v[axis] = s
    return (c, v[0], v[1], v[2])


def from_euler(ar: Arith, seq: str, alpha: Num, beta: Num, gamma_: Num) -> Q4:
    """R_i(alpha) R_j(beta) R_k(gamma) = rot_k(gamma).then(rot_j(beta)).then(rot_i(alpha))."""
    i, j, k, _, _ = seq_parts(seq)
    qa, qb, qg = axis_quat(ar, i, alpha), axis_quat(ar, j, beta), axis_quat(ar, k, gamma_)
    return then(ar, then(ar, qg, qb), qa)


def to_euler(ar: Arith, q: Q4, seq: str, tau_e: mpf) -> tuple[Num, Num, Num, bool]:
    """(alpha, beta, gamma, degenerate) from to_matrix (ADR-0020, Conventions)."""
    i, j, k, p, proper = seq_parts(seq)
    m = to_matrix(ar, q)
    mm = 3 - i - j
    if proper:
        sb = ar.hypot(m[i][j], m[i][mm])
        beta = ar.atan2(sb, m[i][i])
        small = sb
    else:
        cb = ar.hypot(m[i][i], m[i][j])
        beta = ar.atan2(p * m[i][k], cb)
        small = cb
    if _mpf(small) < tau_e:
        return ar.atan2(p * m[mm][j], m[j][j]), beta, ar.c(0), True
    if proper:
        gam = ar.atan2(m[i][j], p * m[i][mm])
        alp = ar.atan2(m[j][i], -p * m[mm][i])
    else:
        gam = ar.atan2(-p * m[i][j], m[i][i])
        alp = ar.atan2(-p * m[j][k], m[k][k])
    return alp, beta, gam, False


def between(ar: Arith, u: V3, v: V3, tau_b: mpf) -> tuple[Q4, bool]:
    """Return the minimal rotation taking u^ to v^, and whether the antiparallel branch ran."""
    uh, vh = normalize(ar, u), normalize(ar, v)
    c = ar.add(ar.c(1), dot(ar, uh, vh))
    if _mpf(c) < tau_b:
        ax = orthogonal(ar, uh)
        return renormalize(ar, (ar.c(0), ax[0], ax[1], ax[2])), True
    w = cross(ar, uh, vh)
    return renormalize(ar, (c, w[0], w[1], w[2])), False


def triad(ar: Arith, u1: V3, u2: V3, v1: V3, v2: V3, tau_t: mpf) -> Q4:  # noqa: PLR0913, PLR0917
    """Return R = T_v T_u^T by the Shepperd kernel, without E1's check.

    t1 = n(x1), t2 = n(t1 x n(x2)), t3 = t1 x t2.
    """

    def frame(a: V3, b: V3) -> tuple[V3, V3, V3]:
        t1 = normalize(ar, a)
        x = cross(ar, t1, normalize(ar, b))
        if _mpf(norm(ar, x)) < tau_t:
            raise GeomError("Parallel")
        t2 = normalize(ar, x)
        return t1, t2, cross(ar, t1, t2)

    tu, tv = frame(u1, u2), frame(v1, v2)
    r = tuple(
        tuple(
            dot(ar, (tv[0][a], tv[1][a], tv[2][a]), (tu[0][b], tu[1][b], tu[2][b]))
            for b in range(3)
        )
        for a in range(3)
    )
    return shepperd(ar, _m3(r))


def quaternion_rate(ar: Arith, q: Q4, w: V3) -> Q4:
    """1/2 q x (0, omega) (body-frame omega), on a raw 4-tuple."""
    r = hamilton(ar, q, (ar.c(0), w[0], w[1], w[2]))
    return (r[0] / 2, r[1] / 2, r[2] / 2, r[3] / 2)


def angular_velocity(ar: Arith, q: Q4, qd: Q4) -> V3:
    """2 vec(q* x q_dot), on raw 4-tuples."""
    r = hamilton(ar, (q[0], -q[1], -q[2], -q[3]), qd)
    return (2 * r[1], 2 * r[2], 2 * r[3])


# --- Exact references -----------------------------------------------------------------------------


EX = Exact()


def unit_q(q: Q4) -> Q4:
    """n(q) in mpmath."""
    n = mpmath.sqrt(sum(_mpf(c) ** 2 for c in q))
    return tuple(_mpf(c) / n for c in q)


def qdist(a: Q4, b: Q4) -> mpf:
    """d(a, b) = min(||a - b||, ||a + b||) (the error measure of ADR-0020)."""
    dm = mpmath.sqrt(sum((_mpf(x) - _mpf(y)) ** 2 for x, y in zip(a, b, strict=True)))
    dp = mpmath.sqrt(sum((_mpf(x) + _mpf(y)) ** 2 for x, y in zip(a, b, strict=True)))
    return min(dm, dp)


def vdist(a: Sequence[Num], b: Sequence[Num]) -> mpf:
    """Euclidean distance."""
    return mpmath.sqrt(sum((_mpf(x) - _mpf(y)) ** 2 for x, y in zip(a, b, strict=True)))


def rot_matrix(q: Q4) -> M3:
    """Exact rotation matrix of n(q) (active)."""
    return to_matrix(EX, unit_q(q))


def rotate(q: Q4, v: V3) -> V3:
    """Exact q v q* for n(q)."""
    u = unit_q(q)
    r = hamilton(
        EX,
        hamilton(EX, u, (mpf(0), _mpf(v[0]), _mpf(v[1]), _mpf(v[2]))),
        (u[0], -u[1], -u[2], -u[3]),
    )
    return (r[1], r[2], r[3])


# --- Dot2 (Ogita, Rump and Oishi 2005, Algorithm 5.3; Dekker's split, no FMA) ---------------------

SPLIT_FACTOR = float(2**27 + 1)
#: Range rule of ADR-0020 (D3): operands finite with |x| <= 2^996, and fl(max|a| max|b|) <= 2^996.
RANGE_LIMIT = 2.0**996
ETA = 2.0**-1074
#: Seeded Dot2 samples (full run, the pytest subset).
DOT2_SAMPLES = (4000, 1500)


def _two_sum(a: float, b: float) -> tuple[float, float]:
    x = a + b
    z = x - a
    return x, (a - (x - z)) + (b - z)


def _split(a: float) -> tuple[float, float]:
    c = SPLIT_FACTOR * a
    x = c - (c - a)
    return x, a - x


def _two_product(a: float, b: float) -> tuple[float, float]:
    x = a * b
    a1, a2 = _split(a)
    b1, b2 = _split(b)
    return x, a2 * b2 - (((x - a1 * b1) - a2 * b1) - a1 * b2)


def range_ok(a: Sequence[float], b: Sequence[float]) -> bool:
    """Evaluate the D3 range rule as the crate must (before any arithmetic)."""
    if not all(math.isfinite(x) and abs(x) <= RANGE_LIMIT for x in (*a, *b)):
        return False
    return max(abs(x) for x in a) * max(abs(x) for x in b) <= RANGE_LIMIT


def dot2(a: Sequence[float], b: Sequence[float]) -> float:
    """Dot2 in binary64: [p, s] = TwoProduct(a0, b0); then TwoProduct and TwoSum per term."""
    if not range_ok(a, b):
        raise GeomError("OutOfRange")
    p, s = _two_product(a[0], b[0])
    for x, y in zip(a[1:], b[1:], strict=True):
        h, r = _two_product(x, y)
        p, q = _two_sum(p, h)
        s = s + (q + r)
    return p + s


def cross2(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """cross_accurate: each component the 2-term Dot2 of (a_j, a_k) . (b_k, -b_j)."""
    if not range_ok(a, b):
        raise GeomError("OutOfRange")
    return (
        dot2((a[1], a[2]), (b[2], -b[1])),
        dot2((a[2], a[0]), (b[0], -b[2])),
        dot2((a[0], a[1]), (b[1], -b[0])),
    )


def dot2_bound(terms: Sequence[tuple[float, float]], exact: Fraction) -> Fraction:
    """ORO Prop. 5.5 with (5.6): u|s| + gamma_n^2 sum|a_i b_i| + 5 n eta (exact rationals)."""
    n = len(terms)
    u = Fraction(1, 2**53)
    g = n * u / (1 - n * u)
    tot = sum((abs(Fraction(x) * Fraction(y)) for x, y in terms), Fraction(0))
    return u * abs(exact) + g * g * tot + 5 * n * Fraction(ETA)


def dot2_findings(samples: int = DOT2_SAMPLES[0]) -> tuple[list[str], dict[str, float]]:
    """Dot2 and cross2 against exact rationals on seeded cancelling inputs; the range rule."""
    found: list[str] = []
    rng = random.Random("geom-14.1:dot2")  # noqa: S311 - not security
    worst = 0.0
    for t in range(samples):
        e = rng.choice((0, 30, 300, -300, 600, -900))
        a = [rng.uniform(-1, 1) * 2.0 ** (e + rng.randint(-20, 20)) for _ in range(3)]
        b = [rng.uniform(-1, 1) * 2.0**-e for _ in range(3)]
        if t % 3 == 0:  # nearly cancelling: b2 chosen so a.b ~ 0
            b[2] = -(a[0] * b[0] + a[1] * b[1]) / a[2] if a[2] != 0 else b[2]
        if not range_ok(a, b):
            continue
        ex = sum((Fraction(x) * Fraction(y) for x, y in zip(a, b, strict=True)), Fraction(0))
        res = dot2(a, b)
        err = abs(Fraction(res) - ex)
        bd = dot2_bound(list(zip(a, b, strict=True)), ex)
        if err > bd:
            found.append(f"GEOM-DOT2 sample {t}: error {float(err)} > bound {float(bd)}")
        if bd > 0:
            worst = max(worst, float(err / bd))
        c = cross2(a, b)
        for i, (j, k) in enumerate(((1, 2), (2, 0), (0, 1))):
            exc = Fraction(a[j]) * Fraction(b[k]) - Fraction(a[k]) * Fraction(b[j])
            terms = [(a[j], b[k]), (a[k], -b[j])]
            bc = dot2_bound(terms, exc)
            if abs(Fraction(c[i]) - exc) > bc:
                found.append(f"GEOM-CROSS2 sample {t} component {i}: error > bound")
    # the range rule: a = b = (2^600, 0, 0) is in the operand range but its product overflows
    big = (2.0**600, 0.0, 0.0)
    try:
        dot2(big, big)
        found.append("GEOM-DOT2-RANGE: (2^600, 0, 0) . (2^600, 0, 0) accepted")
    except GeomError as exc:
        if exc.kind != "OutOfRange":
            found.append(f"GEOM-DOT2-RANGE: wrong error {exc.kind}")
    edge = (2.0**498, 0.0, 0.0)
    if not range_ok(edge, edge) or not math.isfinite(dot2(edge, edge)):
        found.append("GEOM-DOT2-RANGE: (2^498, 0, 0) . (2^498, 0, 0) = 2^996 refused or not finite")
    for bad in ((2.0**997, 0.0, 0.0), (math.inf, 0.0, 0.0), (math.nan, 0.0, 0.0)):
        if range_ok(bad, (1.0, 0.0, 0.0)):
            found.append(f"GEOM-DOT2-RANGE: operand {bad[0]} accepted")
    return found, {"dot2_worst_ratio": worst}


# --- Input families and the model checks -------------------------------------------------------


def _rand_unit(rng: random.Random) -> V3:
    while True:
        v = (mpf(rng.gauss(0, 1)), mpf(rng.gauss(0, 1)), mpf(rng.gauss(0, 1)))
        n = mpmath.sqrt(sum(c * c for c in v))
        if n > mpf("1e-3"):
            return (v[0] / n, v[1] / n, v[2] / n)


def _perp(u: V3, rng: random.Random) -> V3:
    w = _rand_unit(rng)
    d = sum(a * b for a, b in zip(u, w, strict=True))
    x = tuple(b - d * a for a, b in zip(u, w, strict=True))
    n = mpmath.sqrt(sum(c * c for c in x))
    return (x[0] / n, x[1] / n, x[2] / n)


def _tilt(u: V3, phi: mpf, rng: random.Random) -> V3:
    """Return a unit vector at angle phi from u."""
    w = _perp(u, rng)
    return tuple(mpmath.cos(phi) * a + mpmath.sin(phi) * b for a, b in zip(u, w, strict=True))


def _rand_rot(rng: random.Random) -> Q4:
    q = (mpf(rng.gauss(0, 1)), mpf(rng.gauss(0, 1)), mpf(rng.gauss(0, 1)), mpf(rng.gauss(0, 1)))
    return unit_q(q)


def _axis_rot(axis: V3, theta: mpf) -> Q4:
    return (mpmath.cos(theta / 2), *(mpmath.sin(theta / 2) * c for c in axis))


#: Registered family sizes per operation (full run, --small); the tests assert these counts.
FAMILY_SIZES: dict[str, tuple[int, int]] = {
    "vector": (60, 12),
    "angle": (60, 12),
    "then": (40, 8),
    "apply": (40, 8),
    "from_matrix": (40, 8),
    "from_axis_angle": (40, 8),
    "to_axis_angle": (40, 8),
    "euler": (24, 12),
    "between": (40, 8),
    "triad": (24, 6),
    "kinematics": (40, 8),
    "between_threshold": (60, 16),
    "e1_region": (24, 8),
}


@dataclass
class Report:
    """The largest measured error / bound per (backend, model, operation)."""

    worst: dict[tuple[str, str, str], float]
    found: list[str]
    cases: dict[str, int]
    #: how many measurements each (backend, operation) received (summed over the models), and the
    #: Shepperd pivots met by the from_matrix family ("pivot0" .. "pivot3")
    counts: dict[tuple[str, str], int]
    #: ratios that are evidence, not bounds (no finding): see :func:`_run_family`
    extra: dict[str, float]


def _record(rep: Report, key: tuple[str, str, str], err: mpf, bnd: mpf, what: str) -> None:
    ratio = float(err / bnd) if bnd > 0 else (0.0 if err == 0 else math.inf)
    rep.worst[key] = max(rep.worst.get(key, 0.0), ratio)
    ck = (key[0], key[2])
    rep.counts[ck] = rep.counts.get(ck, 0) + 1
    if err > bnd:
        rep.found.append(
            f"GEOM {key[0]} {key[1]} {key[2]}: {what}: error {mpmath.nstr(err, 6)} > bound "
            f"{mpmath.nstr(bnd, 6)}"
        )


def _perturbed_factory(p: Params, signs: list[int]) -> Callable[[], Arith]:
    def make() -> Arith:
        return Perturbed(p, signs)

    return make


def _models(p: Params, label: str) -> list[tuple[str, Callable[[], Arith]]]:
    out: list[tuple[str, Callable[[], Arith]]] = []
    if p.name == "F64":
        out.append(("binary64", Binary64))
    for name, signs in sign_patterns(label):
        out.append((name, _perturbed_factory(p, signs)))
    return out


def rnd(p: Params, x: object) -> mpf:
    """Round an input to the backend's format: binary64 (F64) or a 106-bit significand (DD)."""
    if p.name == "F64":
        return mpf(float(_mpf(x)))
    with mp.workprec(106):
        return +_mpf(x)


def rv(p: Params, v: Sequence[Num]) -> tuple[mpf, ...]:
    """:func:`rnd` per component."""
    return tuple(rnd(p, c) for c in v)


def _ip(ar: Arith, p: Params, v: Sequence[Num]) -> tuple[Num, ...]:
    """Return the rounded input in the model's own type (exact: it is representable)."""
    return tuple(ar.c(c) for c in rv(p, v))


def model_findings(small: bool = False) -> Report:
    """Every bound against both models on the registered families (the note, section 5)."""
    with mp.workprec(REF_BITS):
        rep = Report({}, [], {}, {}, {})
        for bk, p in PARAMS.items():
            th = thresholds(p)
            idx = 1 if small else 0
            for op, sizes in FAMILY_SIZES.items():
                n = sizes[idx]
                rng = random.Random(f"geom-14.1:{bk}:{op}")  # noqa: S311 - not security
                rep.cases[f"{bk}:{op}"] = n
                _run_family(rep, p, th, op, n, rng)
        return rep


def _run_family(  # noqa: PLR0912, PLR0913, PLR0915, PLR0917 - one family per branch
    rep: Report, p: Params, th: Thresholds, op: str, n: int, rng: random.Random
) -> None:
    bk = p.name
    for t in range(n):
        if op in ("vector", "angle"):
            u = _rand_unit(rng)
            phi = [
                mpf(10) ** -rng.randint(0, 12),
                mpmath.pi - mpf(10) ** -rng.randint(1, 12),
                mpf(rng.uniform(0, 3.1)),
            ][t % 3]
            sa, sb = mpf(2) ** rng.randint(-40, 40), mpf(2) ** rng.randint(-40, 40)
            a0 = tuple(sa * c for c in u)
            b0 = tuple(sb * c for c in _tilt(u, phi, rng))
            for mname, mk in _models(p, f"{bk}:{op}:{t}"):
                ar = mk()
                a, b = _ip(ar, p, a0), _ip(ar, p, b0)
                ae, be = rv(p, (a0)), rv(p, (b0))
                key = (bk, mname, op)
                if op == "vector":
                    absab = sum(abs(x * y) for x, y in zip(ae, be, strict=True))
                    _record(
                        rep,
                        (bk, mname, "dot"),
                        abs(_mpf(dot(ar, a, b)) - dot(EX, ae, be)),
                        bound_dot(p) * absab,
                        f"case {t}",
                    )
                    ce = cross(EX, ae, be)
                    cc = cross(ar, a, b)
                    na, nb = norm(EX, ae), norm(EX, be)
                    _record(
                        rep,
                        (bk, mname, "cross"),
                        vdist(cc, ce),
                        bound_cross_norm(p) * na * nb,
                        f"case {t}",
                    )
                    for i, (j, k) in enumerate(((1, 2), (2, 0), (0, 1))):
                        bd = bound_cross_component(p) * (abs(ae[j] * be[k]) + abs(ae[k] * be[j]))
                        _record(
                            rep,
                            (bk, mname, "cross_component"),
                            abs(_mpf(cc[i]) - ce[i]),
                            bd,
                            f"case {t}",
                        )
                    _record(
                        rep,
                        (bk, mname, "norm_sq"),
                        abs(_mpf(norm_sq(ar, a)) / norm_sq(EX, ae) - 1),
                        bound_norm_sq(p),
                        f"case {t}",
                    )
                    _record(
                        rep,
                        (bk, mname, "norm"),
                        abs(_mpf(norm(ar, a)) / na - 1),
                        bound_norm(p),
                        f"case {t}",
                    )
                    nh = normalize(ar, a)
                    ne = normalize(EX, ae)
                    worst = max(abs(_mpf(x) / y - 1) for x, y in zip(nh, ne, strict=True) if y != 0)
                    _record(rep, (bk, mname, "normalize"), worst, bound_normalize(p), f"case {t}")
                else:
                    _record(
                        rep,
                        key,
                        abs(_mpf(angle(ar, a, b)) - angle(EX, ae, be)),
                        bound_angle(p),
                        f"case {t}",
                    )
        elif op == "then":
            qa, qb = _rand_rot(rng), _rand_rot(rng)
            if t % 4 == 0:
                qa = tuple(mpf("0.5") for _ in range(4))
                qb = qa
            for mname, mk in _models(p, f"{bk}:{op}:{t}"):
                ar = mk()
                a, b = _ip(ar, p, qa), _ip(ar, p, qb)
                ae, be = rv(p, (qa)), rv(p, (qb))
                exact = unit_q(hamilton(EX, be, ae))
                _record(
                    rep,
                    (bk, mname, "then"),
                    qdist(then(ar, a, b), exact),
                    bound_then(p),
                    f"case {t}",
                )
                # a chain of 8 compositions
                cur, cex = a, unit_q(ae)
                for _ in range(8):
                    cur = then(ar, cur, b)
                    cex = unit_q(hamilton(EX, unit_q(be), cex))
                _record(
                    rep, (bk, mname, "then_chain8"), qdist(cur, cex), 8 * bound_then(p), f"case {t}"
                )
                # the stored norm (C1)
                for qq in (then(ar, a, b), from_quaternion(ar, a)):
                    dq = abs(sum(_mpf(c) ** 2 for c in qq) - 1)
                    _record(rep, (bk, mname, "delta_max"), dq, th.delta_max, f"case {t}")
        elif op == "apply":
            q0 = _rand_rot(rng)
            v0 = tuple(c * mpf(2) ** rng.randint(-30, 30) for c in _rand_unit(rng))
            for mname, mk in _models(p, f"{bk}:{op}:{t}"):
                ar = mk()
                q = renormalize(ar, _ip(ar, p, q0))
                v = _ip(ar, p, v0)
                ve = rv(p, (v0))
                nv = norm(EX, ve)
                _record(
                    rep,
                    (bk, mname, "apply"),
                    vdist(apply(ar, q, v), rotate(q, ve)),
                    bound_apply(p) * nv,
                    f"case {t}",
                )
                inv = (q[0], -_mpf(q[1]), -_mpf(q[2]), -_mpf(q[3]))
                _record(
                    rep,
                    (bk, mname, "apply_inverse"),
                    vdist(apply_inverse(ar, q, v), rotate(inv, ve)),
                    bound_apply(p) * nv,
                    f"case {t}",
                )
                md, mo = bound_to_matrix(p)
                mh, me = to_matrix(ar, q), rot_matrix(q)
                for r in range(3):
                    for c in range(3):
                        _record(
                            rep,
                            (bk, mname, "to_matrix"),
                            abs(_mpf(mh[r][c]) - me[r][c]),
                            md if r == c else mo,
                            f"case {t}",
                        )
        elif op == "from_matrix":
            # each of Shepperd's four pivots: near identity, and near pi about x, y, z
            k = t % 4
            if k == 0:
                q0 = _axis_rot(_rand_unit(rng), mpf(rng.uniform(0, 1)))
            else:
                ax = [mpf(0), mpf(0), mpf(0)]
                ax[k - 1] = mpf(1)
                w = _rand_unit(rng)
                axv = unit_q((mpf(0), *(ax[i] + mpf("0.3") * w[i] for i in range(3))))[1:]
                q0 = _axis_rot(axv, mpmath.pi - mpf(rng.uniform(0, 0.5)))
            mex = rot_matrix(q0)
            for mname, mk in _models(p, f"{bk}:{op}:{t}"):
                ar = mk()
                mi = tuple(tuple(ar.c(rnd(p, x)) for x in row) for row in mex)
                piv, _ = shepperd_pivot(ar, _m3(mi))
                pk = (bk, f"pivot{piv}")
                rep.counts[pk] = rep.counts.get(pk, 0) + 1
                eta = max(abs(rnd(p, mex[r][c]) - mex[r][c]) for r in range(3) for c in range(3))
                try:
                    qh = from_matrix(ar, _m3(mi), th.tau_o)
                except GeomError as exc:
                    rep.found.append(
                        f"GEOM {bk} {mname} from_matrix: case {t} refused ({exc.kind})"
                    )
                    continue
                _record(
                    rep,
                    (bk, mname, "from_matrix"),
                    qdist(qh, q0),
                    bound_from_matrix(p, eta),
                    f"case {t} pivot {k}",
                )
                # to_matrix of a stored rotation must pass E1 (tau_O is wide enough)
                q = renormalize(ar, _ip(ar, p, q0))
                try:
                    from_matrix(ar, to_matrix(ar, q), th.tau_o)
                except GeomError as exc:
                    rep.found.append(f"GEOM {bk} {mname} E1: to_matrix output refused ({exc.kind})")
        elif op == "from_axis_angle":
            ax0 = tuple(c * mpf(2) ** rng.randint(-20, 20) for c in _rand_unit(rng))
            th0 = [
                mpf(10) ** -rng.randint(1, 15),
                mpmath.pi - mpf(10) ** -rng.randint(1, 15),
                mpf(rng.uniform(-6, 6)),
                mpmath.pi,
            ][t % 4]
            for mname, mk in _models(p, f"{bk}:{op}:{t}"):
                ar = mk()
                axe = rv(p, (ax0))
                the = rnd(p, th0)
                exact = _axis_rot(normalize(EX, axe), the)
                _record(
                    rep,
                    (bk, mname, "from_axis_angle"),
                    qdist(from_axis_angle(ar, _ip(ar, p, ax0), ar.c(rnd(p, th0))), exact),
                    bound_from_axis_angle(p),
                    f"case {t}",
                )
        elif op == "to_axis_angle":
            th0 = [
                mpf(10) ** -rng.randint(1, 15),
                mpmath.pi - mpf(10) ** -rng.randint(1, 15),
                mpf(rng.uniform(0, 3.14)),
            ][t % 3]
            q0 = _axis_rot(_rand_unit(rng), th0)
            for mname, mk in _models(p, f"{bk}:{op}:{t}"):
                ar = mk()
                q = renormalize(ar, _ip(ar, p, q0))
                exact = to_angle(EX, unit_q(q))
                _record(
                    rep,
                    (bk, mname, "to_axis_angle"),
                    abs(_mpf(to_angle(ar, q)) - exact),
                    bound_to_axis_angle(p),
                    f"case {t}",
                )
        elif op == "euler":
            for seq in SEQUENCES:
                _, _, _, _, proper = seq_parts(seq)
                al, ga = mpf(rng.uniform(-3, 3)), mpf(rng.uniform(-3, 3))
                if proper:
                    be = [
                        mpf(rng.uniform(0.1, 3.0)),
                        mpf(10) ** -rng.randint(3, 6),
                        mpmath.pi - mpf(10) ** -rng.randint(3, 6),
                    ][t % 3]
                else:
                    be = [
                        mpf(rng.uniform(-1.5, 1.5)),
                        mpmath.pi / 2 - mpf(10) ** -rng.randint(3, 6),
                        -mpmath.pi / 2 + mpf(10) ** -rng.randint(3, 6),
                    ][t % 3]
                for mname, mk in _models(p, f"{bk}:{op}:{t}:{seq}"):
                    ar = mk()
                    a_in, b_in, g_in = (rnd(p, x) for x in (al, be, ga))
                    qe = from_euler(EX, seq, a_in, b_in, g_in)
                    qh = from_euler(ar, seq, ar.c(a_in), ar.c(b_in), ar.c(g_in))
                    _record(
                        rep,
                        (bk, mname, "from_euler"),
                        qdist(qh, qe),
                        bound_from_euler(p),
                        f"case {t} {seq}",
                    )
                    q = renormalize(ar, _ip(ar, p, qe))
                    ea = to_euler(EX, unit_q(q), seq, mpf(0))
                    eh = to_euler(ar, q, seq, th.tau_e)
                    radius = abs(mpmath.sin(ea[1])) if proper else abs(mpmath.cos(ea[1]))
                    if eh[3]:
                        rep.found.append(
                            f"GEOM {bk} {mname} to_euler: case {t} {seq} degenerate above tau_E"
                        )
                        continue
                    _record(
                        rep,
                        (bk, mname, "to_euler_beta"),
                        abs(_mpf(eh[1]) - ea[1]),
                        bound_to_euler_beta(p, proper),
                        f"case {t} {seq}",
                    )
                    if radius > 2 * outer_numer(p, proper):
                        ob = bound_to_euler_outer(p, proper, radius)
                        _record(
                            rep,
                            (bk, mname, "to_euler_outer"),
                            abs(_wrap(_mpf(eh[0]) - ea[0])),
                            ob,
                            f"case {t} {seq} alpha",
                        )
                        _record(
                            rep,
                            (bk, mname, "to_euler_outer"),
                            abs(_wrap(_mpf(eh[2]) - ea[2])),
                            ob,
                            f"case {t} {seq} gamma",
                        )
        elif op == "between":
            u0 = _rand_unit(rng)
            kind = t % 4
            if kind == 0:
                phi = mpf(rng.uniform(0, 3))
            elif kind == 1:
                phi = mpf(10) ** -rng.randint(1, 15)
            elif kind == 2:
                phi = mpmath.pi - mpf(10) ** -rng.randint(3, 6)
            else:
                phi = mpmath.pi - mpf(10) ** -rng.randint(20, 40)
            v0 = _tilt(u0, phi, rng)
            sc_u, sc_v = mpf(2) ** rng.randint(-10, 10), mpf(2) ** rng.randint(-10, 10)
            ui, vi = tuple(sc_u * c for c in u0), tuple(sc_v * c for c in v0)
            for mname, mk in _models(p, f"{bk}:{op}:{t}"):
                ar = mk()
                ue, ve = normalize(EX, rv(p, (ui))), normalize(EX, rv(p, (vi)))
                q, anti = between(ar, _ip(ar, p, ui), _ip(ar, p, vi), th.tau_b)
                if anti:
                    img = apply(ar, q, _ip(ar, p, ue))
                    _record(
                        rep,
                        (bk, mname, "between_anti"),
                        vdist(img, ve),
                        bound_between_anti(p),
                        f"case {t}",
                    )
                else:
                    cexact = 1 + dot(EX, ue, ve)
                    if cexact <= 0:
                        rep.found.append(
                            f"GEOM {bk} {mname} between: case {t} main branch at c <= 0"
                        )
                        continue
                    exact = unit_q((cexact, *cross(EX, ue, ve)))
                    cos_half = mpmath.sqrt(cexact / 2)
                    _record(
                        rep,
                        (bk, mname, "between"),
                        qdist(q, exact),
                        bound_between(p, cos_half),
                        f"case {t}",
                    )
        elif op == "triad":
            u1 = _rand_unit(rng)
            phi1 = [mpf(rng.uniform(0.2, 2.9)), mpf(10) ** -rng.randint(2, 6)][t % 2]
            u2 = _tilt(u1, phi1, rng)
            r0 = _rand_rot(rng)
            v1, v2 = rotate(r0, u1), rotate(r0, u2)
            for mname, mk in _models(p, f"{bk}:{op}:{t}"):
                ar = mk()
                ins = [rv(p, (x)) for x in (u1, u2, v1, v2)]
                try:
                    a1, a2, b1, b2 = (_ip(ar, p, x) for x in (u1, u2, v1, v2))
                    qh = triad(ar, a1, a2, b1, b2, th.tau_t)
                except GeomError as exc:
                    rep.found.append(f"GEOM {bk} {mname} triad: case {t} refused ({exc.kind})")
                    continue
                qe = triad(EX, ins[0], ins[1], ins[2], ins[3], mpf(0))
                s1 = norm(EX, cross(EX, normalize(EX, ins[0]), normalize(EX, ins[1])))
                s2 = norm(EX, cross(EX, normalize(EX, ins[2]), normalize(EX, ins[3])))
                _record(
                    rep, (bk, mname, "triad"), qdist(qh, qe), bound_triad(p, s1, s2), f"case {t}"
                )
        elif op == "between_threshold":
            # 1 + u.v within c_d of tau_B: both branches, at the threshold that decides them
            c_d = between_errors(p)[0]
            target = th.tau_b + mpf(rng.uniform(-1, 1)) * c_d
            u0 = _rand_unit(rng)
            v0 = _tilt(u0, mpmath.acos(target - 1), rng)
            alt = bound_between_anti_with(p, to_matrix_entry_errors(p)[0])
            for mname, mk in _models(p, f"{bk}:{op}:{t}"):
                ar = mk()
                ue, ve = normalize(EX, rv(p, u0)), normalize(EX, rv(p, v0))
                q, anti = between(ar, _ip(ar, p, u0), _ip(ar, p, v0), th.tau_b)
                if anti:
                    err = vdist(apply(ar, q, _ip(ar, p, ue)), ve)
                    _record(
                        rep, (bk, mname, "between_anti"), err, bound_between_anti(p), f"case {t}"
                    )
                    # evidence that the bound needs c_d = e_c: with the to_matrix diagonal rounding
                    # in its place the same errors exceed it (the 14.1 refuting check, p4)
                    ekey = f"{bk}:anti_vs_rho_d"
                    rep.extra[ekey] = max(rep.extra.get(ekey, 0.0), float(err / alt))
                else:
                    cexact = 1 + dot(EX, ue, ve)
                    exact = unit_q((cexact, *cross(EX, ue, ve)))
                    bnd = bound_between(p, mpmath.sqrt(cexact / 2))
                    _record(rep, (bk, mname, "between"), qdist(q, exact), bnd, f"case {t}")
        elif op == "e1_region":
            # inputs inside the E1 region but not rotations: R + E with |M^T M - I| up to ~tau_O,
            # checked against the polar factor U (the rotation they are within eta(tau_O) of)
            rm0 = rot_matrix(_rand_rot(rng))
            e0 = [[mpf(rng.uniform(-1, 1)) for _ in range(3)] for _ in range(3)]
            scale = th.tau_o / 3
            for _ in range(60):
                mm = _m3([[rm0[i][j] + scale * e0[i][j] for j in range(3)] for i in range(3)])
                mr = _m3([[rnd(p, x) for x in row] for row in mm])
                try:
                    from_matrix(EX, mr, th.tau_o)
                    break
                except GeomError:
                    scale /= 2
            u_pol = polar_factor(mr)
            eta = max(abs(mr[i][j] - u_pol[i][j]) for i in range(3) for j in range(3))
            q_u = shepperd(EX, u_pol)
            for mname, mk in _models(p, f"{bk}:{op}:{t}"):
                ar = mk()
                _record(rep, (bk, mname, "eta_of_tau_o"), eta, eta_of_tau_o(p), f"case {t}")
                try:
                    qh = from_matrix(ar, _m3([[ar.c(x) for x in row] for row in mr]), th.tau_o)
                except GeomError as exc:
                    rep.found.append(f"GEOM {bk} {mname} e1_region: case {t} refused ({exc.kind})")
                    continue
                bnd = bound_from_matrix(p, eta_of_tau_o(p))
                _record(rep, (bk, mname, "from_matrix_e1"), qdist(qh, q_u), bnd, f"case {t}")
        elif op == "kinematics":
            q0 = _rand_rot(rng)
            scale = 1 + mpf(rng.uniform(-1, 1)) * mpf(10) ** -rng.randint(10, 14)
            q0 = tuple(scale * c for c in q0)
            w0 = tuple(c * mpf(2) ** rng.randint(-10, 10) for c in _rand_unit(rng))
            qd0 = tuple(mpf(rng.gauss(0, 1)) * mpf(2) ** rng.randint(-10, 10) for _ in range(4))
            for mname, mk in _models(p, f"{bk}:{op}:{t}"):
                ar = mk()
                qe, we, qde = rv(p, (q0)), rv(p, (w0)), rv(p, (qd0))
                nq = mpmath.sqrt(sum(c * c for c in qe))
                rate_ex = quaternion_rate(EX, qe, we)
                _record(
                    rep,
                    (bk, mname, "rate"),
                    vdist(quaternion_rate(ar, _ip(ar, p, q0), _ip(ar, p, w0)), rate_ex),
                    bound_rate(p) * nq * norm(EX, we),
                    f"case {t}",
                )
                dq = nq * nq - 1
                uq = unit_q(qe)
                # the true angular velocity of n(q) under q_dot: 2 vec(q* x q_dot) / ||q||^2
                w_true = tuple(c / (nq * nq) for c in angular_velocity(EX, qe, qde))
                _ = uq
                nqd = mpmath.sqrt(sum(c * c for c in qde))
                _record(
                    rep,
                    (bk, mname, "angular_velocity"),
                    vdist(angular_velocity(ar, _ip(ar, p, q0), _ip(ar, p, qd0)), w_true),
                    bound_angular_velocity(p, dq) * nq * nqd,
                    f"case {t}",
                )


def _wrap(x: mpf) -> mpf:
    """Reduce an angle difference to (-pi, pi]."""
    two_pi = 2 * mpmath.pi
    y = x - two_pi * mpmath.floor((x + mpmath.pi) / two_pi)
    return y


# --- Structural checks (exact; the conventions of ADR-0020) ------------------------------------


def convention_findings() -> list[str]:  # noqa: PLR0912, PLR0915 - one check per convention
    """Check the conventions exactly: rotation, then, to_matrix, Shepperd, Euler, TRIAD, rates."""
    found: list[str] = []
    with mp.workprec(REF_BITS):
        rng = random.Random("geom-14.1:conventions")  # noqa: S311 - not security
        tol = mpf(2) ** -200
        for t in range(24):
            qa, qb = _rand_rot(rng), _rand_rot(rng)
            v = _rand_unit(rng)
            # M v = q v q*
            m = to_matrix(EX, qa)
            mv = tuple(sum(m[r][c] * v[c] for c in range(3)) for r in range(3))
            if vdist(mv, rotate(qa, v)) > tol:
                found.append(f"GEOM-CONV to_matrix case {t}: M v != q v q*")
            # a.then(b).apply(v) = b.apply(a.apply(v))
            ab = then(EX, qa, qb)
            if vdist(rotate(ab, v), rotate(qb, rotate(qa, v))) > tol:
                found.append(f"GEOM-CONV then case {t}")
            # Shepperd recovers q (mod sign), every pivot
            if qdist(shepperd(EX, m), qa) > tol:
                found.append(f"GEOM-CONV shepperd case {t}")
            # inverse
            if vdist(rotate(inverse(EX, canonical(EX, qa)), rotate(qa, v)), v) > tol:
                found.append(f"GEOM-CONV inverse case {t}")
            # Euler: construct then extract, every sequence; matrix R_i R_j R_k
            for seq in SEQUENCES:
                i, j, k, _, proper = seq_parts(seq)
                al, ga = mpf(rng.uniform(-3, 3)), mpf(rng.uniform(-3, 3))
                be = mpf(rng.uniform(0.2, 2.9)) if proper else mpf(rng.uniform(-1.4, 1.4))
                q = from_euler(EX, seq, al, be, ga)
                mq = rot_matrix(q)
                prod = _matmul(_matmul(_elem(i, al), _elem(j, be)), _elem(k, ga))
                if max(abs(mq[r][c] - prod[r][c]) for r in range(3) for c in range(3)) > tol:
                    found.append(f"GEOM-CONV from_euler {seq} case {t}: not R_i R_j R_k")
                a2, b2, g2, deg = to_euler(EX, q, seq, mpf(0))
                if (
                    deg
                    or abs(_wrap(a2 - al)) > tol
                    or abs(b2 - be) > tol
                    or abs(_wrap(g2 - ga)) > tol
                ):
                    found.append(f"GEOM-CONV to_euler {seq} case {t}: round trip")
            # kinematics: q(t) = q_a x exp(t omega / 2): q_dot(0) = 1/2 q_a x (0, omega)
            w = tuple(c * mpf(rng.uniform(0.1, 3)) for c in _rand_unit(rng))
            wn = mpmath.sqrt(sum(c * c for c in w))
            axis = tuple(c / wn for c in w)

            def first(s: mpf, qa: Q4 = qa, axis: V3 = axis, wn: mpf = wn) -> mpf:
                return hamilton(EX, qa, _axis_rot(axis, wn * s))[0]

            qdot = mpmath.diff(first, 0)
            if abs(qdot - quaternion_rate(EX, qa, w)[0]) > mpf(2) ** -100:
                found.append(f"GEOM-CONV kinematics case {t}: q_dot")
            if vdist(angular_velocity(EX, qa, quaternion_rate(EX, qa, w)), w) > tol:
                found.append(f"GEOM-CONV kinematics case {t}: omega round trip")
        # TRIAD: T_v T_u^T maps u1 to v1 and u1 x u2 to the direction of v1 x v2
        for t in range(12):
            r0 = _rand_rot(rng)
            u1, u2 = _rand_unit(rng), _rand_unit(rng)
            v1, v2 = rotate(r0, u1), rotate(r0, u2)
            qt = triad(EX, u1, u2, v1, v2, mpf(0))
            if qdist(qt, r0) > tol or vdist(rotate(qt, u1), v1) > tol:
                found.append(f"GEOM-CONV triad case {t}")
        # gimbal lock: the composite angle alpha + sigma gamma, every sequence, both singular values
        for seq in SEQUENCES:
            i, j, k, p, proper = seq_parts(seq)
            for sing in (mpf(0), mpmath.pi) if proper else (mpmath.pi / 2, -mpmath.pi / 2):
                al, ga = mpf("0.7"), mpf("0.3")
                q = from_euler(EX, seq, al, sing, ga)
                a2, _, g2, deg = to_euler(EX, q, seq, mpf(2) ** -26)
                sigma = (
                    mpmath.sign(mpmath.cos(sing)) if proper else p * mpmath.sign(mpmath.sin(sing))
                )
                if not deg or g2 != 0 or abs(_wrap(a2 - (al + sigma * ga))) > tol:
                    found.append(f"GEOM-CONV gimbal {seq} at {mpmath.nstr(sing, 4)}")
        # canonical sign: zeros are +0, q0 = 0 with negative first vector component flips
        c = canonical(Binary64(), (-0.0, -0.5, 0.5, 0.0))
        if (
            c != (0.0, 0.5, -0.5, 0.0)
            or math.copysign(1.0, c[0]) < 0
            or math.copysign(1.0, c[3]) < 0
        ):
            found.append(f"GEOM-CONV canonical sign: {c}")
        # a reflection passes orthonormality but not the determinant (E1)
        try:
            from_matrix(
                EX,
                ((mpf(1), mpf(0), mpf(0)), (mpf(0), mpf(1), mpf(0)), (mpf(0), mpf(0), mpf(-1))),
                mpf(2) ** -40,
            )
            found.append("GEOM-CONV reflection accepted")
        except GeomError as exc:
            if exc.kind != "Improper":
                found.append(f"GEOM-CONV reflection: {exc.kind}")
    return found


def _threshold_findings(bk: str, p: Params, th: Thresholds, rng: random.Random) -> list[str]:  # noqa: PLR0912 - one rule per threshold
    """Check each threshold decides on the right side within a factor 2, and the NonFinite guard."""
    found: list[str] = []
    ars: list[tuple[str, Arith]] = [("exact", EX)] + (
        [("binary64", Binary64())] if bk == "F64" else []
    )
    for an, ar in ars:
        one, zero = ar.c(1), ar.c(0)
        # E1: max|M^T M - I| = tau_O / 2 accepted, 2 tau_O refused (diag(s, 1, 1), s^2 - 1 = x)
        for x, refuse in ((th.tau_o / 2, False), (2 * th.tau_o, True)):
            sx = ar.c(rnd(p, mpmath.sqrt(1 + x)))
            mat = ((sx, zero, zero), (zero, one, zero), (zero, zero, one))
            try:
                from_matrix(ar, mat, th.tau_o)
                if refuse:
                    found.append(f"GEOM-THRESHOLD {bk} {an}: E1 accepted |M^T M - I| = 2 tau_O")
            except GeomError as exc:
                if not refuse or exc.kind != "NotOrthonormal":
                    found.append(
                        f"GEOM-THRESHOLD {bk} {an}: E1 at {mpmath.nstr(x, 3)} gave {exc.kind}"
                    )
        # from_matrix's NonFinite guard: a NaN or infinite entry is refused as NonFinite before any
        # arithmetic (without the guard an infinity would reach E1 and come back NotOrthonormal)
        for bad in (math.nan, math.inf):
            x = ar.c(bad)
            try:
                from_matrix(ar, ((x, zero, zero), (zero, one, zero), (zero, zero, one)), th.tau_o)
                found.append(f"GEOM-THRESHOLD {bk} {an}: from_matrix accepted a {bad} entry")
            except GeomError as exc:
                if exc.kind != "NonFinite":
                    found.append(f"GEOM-THRESHOLD {bk} {an}: from_matrix {bad} gave {exc.kind}")
        # between: 1 + u.v = tau_B / 2 takes the antiparallel branch, 2 tau_B the main one
        u0 = _rand_unit(rng)
        for c, want_anti in ((th.tau_b / 2, True), (2 * th.tau_b, False)):
            v0 = _tilt(u0, mpmath.acos(c - 1), rng)
            _, anti = between(ar, _ip(ar, p, u0), _ip(ar, p, v0), th.tau_b)
            if anti != want_anti:
                found.append(f"GEOM-THRESHOLD {bk} {an}: between at 1 + u.v = {mpmath.nstr(c, 3)}")
        # TRIAD: sin(phi) = tau_T / 2 refused, 2 tau_T accepted
        u1 = _rand_unit(rng)
        for phi, refuse in ((th.tau_t / 2, True), (2 * th.tau_t, False)):
            a1, a2 = _ip(ar, p, u1), _ip(ar, p, _tilt(u1, phi, rng))
            try:
                triad(ar, a1, a2, a1, a2, th.tau_t)
                if refuse:
                    found.append(f"GEOM-THRESHOLD {bk} {an}: TRIAD accepted sin(phi) = tau_T / 2")
            except GeomError as exc:
                if refuse and exc.kind == "Parallel":
                    continue
                found.append(
                    f"GEOM-THRESHOLD {bk} {an}: TRIAD at {mpmath.nstr(phi, 3)} gave {exc.kind}"
                )
        # to_euler: |cos beta| (Tait-Bryan) or |sin beta| (proper) = tau_E / 2 is degenerate,
        # 2 tau_E is not
        for seq in ("XYZ", "ZXZ"):
            proper = seq_parts(seq)[4]
            for x, want_deg in ((th.tau_e / 2, True), (2 * th.tau_e, False)):
                beta = mpmath.asin(x) if proper else mpmath.acos(x)
                q = renormalize(ar, _ip(ar, p, from_euler(EX, seq, mpf("0.3"), beta, mpf("0.2"))))
                if to_euler(ar, q, seq, th.tau_e)[3] != want_deg:
                    found.append(f"GEOM-THRESHOLD {bk} {an}: to_euler {seq} at {mpmath.nstr(x, 3)}")
    return found


def behaviour_findings() -> list[str]:  # noqa: PLR0912 - one check per behaviour
    """Check the errors and branch rules per backend: each refusal and tie rule must fire."""
    found: list[str] = []
    with mp.workprec(REF_BITS):
        rng = random.Random("geom-14.1:behaviour")  # noqa: S311 - not security
        for bk, p in PARAMS.items():
            th = thresholds(p)
            ars: list[tuple[str, Arith]] = [("exact", EX)] + (
                [("binary64", Binary64())] if bk == "F64" else []
            )
            for an, ar in ars:
                one, zero = ar.c(1), ar.c(0)
                # NotOrthonormal: a scaled axis, |M^T M - I| = 8 tau_O, det within tau_O of 1 or not
                big = ar.c(1 + 4 * th.tau_o) if an == "exact" else ar.c(float(1 + 4 * th.tau_o))
                bad = ((big, zero, zero), (zero, one, zero), (zero, zero, one))
                if _mpf(big) != 1:
                    try:
                        from_matrix(ar, bad, th.tau_o)
                        found.append(f"GEOM-BEHAVIOUR {bk} {an}: non-orthonormal input accepted")
                    except GeomError as exc:
                        if exc.kind != "NotOrthonormal":
                            found.append(
                                f"GEOM-BEHAVIOUR {bk} {an}: non-orthonormal gave {exc.kind}"
                            )
                # ZeroVector and NonFinite
                for vec, kind in (
                    ((zero, zero, zero), "ZeroVector"),
                    ((ar.c(math.nan), zero, one), "NonFinite"),
                ):
                    try:
                        normalize(ar, vec)
                        found.append(f"GEOM-BEHAVIOUR {bk} {an}: normalize accepted {kind} input")
                    except GeomError as exc:
                        if exc.kind != kind:
                            found.append(
                                f"GEOM-BEHAVIOUR {bk} {an}: normalize gave {exc.kind} not {kind}"
                            )
                # between(e_i, -e_i): the antiparallel branch, about the smallest-component axis
                for i in range(3):
                    e = tuple(one if j == i else zero for j in range(3))
                    ne = tuple(-one if j == i else zero for j in range(3))
                    try:
                        q, anti = between(ar, e, ne, th.tau_b)
                    except GeomError as exc:
                        found.append(
                            f"GEOM-BEHAVIOUR {bk} {an}: between(e_{i}, -e_{i}) gave {exc.kind}"
                        )
                        continue
                    img = rotate(q, tuple(_mpf(x) for x in e))
                    if not anti or vdist(img, tuple(_mpf(x) for x in ne)) > 16 * p.eps:
                        found.append(f"GEOM-BEHAVIOUR {bk} {an}: between(e_{i}, -e_{i}) wrong")
                # TRIAD Parallel: refused far below tau_T, accepted far above it
                u1 = _rand_unit(rng)
                for phi, refuse in ((th.tau_t / 64, True), (th.tau_t * 64, False)):
                    u2 = _tilt(u1, phi, rng)
                    a1, a2 = _ip(ar, p, u1), _ip(ar, p, u2)
                    try:
                        triad(ar, a1, a2, a1, a2, th.tau_t)
                        if refuse:
                            found.append(
                                f"GEOM-BEHAVIOUR {bk} {an}: TRIAD at phi = tau_T/64 accepted"
                            )
                    except GeomError as exc:
                        if not refuse or exc.kind != "Parallel":
                            found.append(
                                f"GEOM-BEHAVIOUR {bk} {an}: TRIAD at phi {mpmath.nstr(phi, 3)} "
                                f"gave {exc.kind}"
                            )
            found += _threshold_findings(bk, p, th, rng)
            # Shepperd's tie rule: rotations by pi about (1, 1, 0)/sqrt2 and (0, 1, 1)/sqrt2 tie two
            # candidates; the first wins (pivots 1 and 2)
            r2 = 1 / mpmath.sqrt(2)
            for axis, want in (((r2, r2, mpf(0)), 1), ((mpf(0), r2, r2), 2), ((r2, mpf(0), r2), 1)):
                k, _ = shepperd_pivot(EX, rot_matrix(_axis_rot(axis, mpmath.pi)))
                if k != want:
                    found.append(
                        f"GEOM-BEHAVIOUR {bk}: Shepperd tie about {axis} chose pivot {k}, "
                        f"not {want}"
                    )
    return found


def polar_factor(m: M3) -> M3:
    """Return the orthogonal polar factor U = M (M^T M)^(-1/2) at the reference precision."""
    a = mpmath.matrix([[m[i][j] for j in range(3)] for i in range(3)])
    u = a * mpmath.inverse(mpmath.sqrtm(a.T * a))
    return _m3([[u[i, j] for j in range(3)] for i in range(3)])


def _elem(axis: int, th: mpf) -> M3:
    c, s = mpmath.cos(th), mpmath.sin(th)
    m = [[mpf(1) if r == cc else mpf(0) for cc in range(3)] for r in range(3)]
    b, cc = (axis + 1) % 3, (axis + 2) % 3
    m[b][b], m[b][cc], m[cc][b], m[cc][cc] = c, -s, s, c
    return _m3(m)


def _matmul(a: M3, b: M3) -> M3:
    return _m3([[sum(a[r][k] * b[k][c] for k in range(3)) for c in range(3)] for r in range(3)])


def bound_table(p: Params) -> list[tuple[str, mpf]]:
    """Return the constant bounds of backend p (for the note and the CLI)."""
    th = thresholds(p)
    md, mo = bound_to_matrix(p)
    rows = [
        ("dot (x sum|a_i b_i|)", bound_dot(p)),
        ("cross component (x |a_j b_k| + |a_k b_j|)", bound_cross_component(p)),
        ("cross norm (x ||a|| ||b||)", bound_cross_norm(p)),
        ("norm_sq (relative)", bound_norm_sq(p)),
        ("norm (relative)", bound_norm(p)),
        ("normalize (relative, per component)", bound_normalize(p)),
        ("angle (absolute)", bound_angle(p)),
        ("then (d)", bound_then(p)),
        ("to_matrix diagonal", md),
        ("to_matrix off-diagonal", mo),
        ("apply (x ||v||)", bound_apply(p)),
        ("from_matrix at eta = 0 (d)", bound_from_matrix(p, mpf(0))),
        ("from_matrix at eta(tau_O) (d)", bound_from_matrix(p, eta_of_tau_o(p))),
        ("from_axis_angle (d)", bound_from_axis_angle(p)),
        ("to_axis_angle (absolute)", bound_to_axis_angle(p)),
        ("from_euler (d)", bound_from_euler(p)),
        ("to_euler beta, Tait-Bryan", bound_to_euler_beta(p, proper=False)),
        ("to_euler beta, proper", bound_to_euler_beta(p, proper=True)),
        ("to_euler outer numerator D, Tait-Bryan", outer_numer(p, proper=False)),
        ("to_euler outer numerator D, proper", outer_numer(p, proper=True)),
        ("between excess c_d (= e_c)", between_errors(p)[0]),
        ("between antiparallel image", bound_between_anti(p)),
        ("quaternion_rate (x ||q|| ||omega||)", bound_rate(p)),
        ("angular_velocity at dq = 0 (x ||q|| ||q_dot||)", bound_angular_velocity(p, mpf(0))),
        ("delta_max", th.delta_max),
        ("tau_O", th.tau_o),
        ("tau_B", th.tau_b),
        ("tau_E = tau_T", th.tau_e),
    ]
    return rows


def all_combinations() -> list[tuple[str, str]]:
    """(backend, operation) pairs the model covers (for the count assertions)."""
    return list(itertools.product(PARAMS, FAMILY_SIZES))

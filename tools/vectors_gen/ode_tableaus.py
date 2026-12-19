# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Runge-Kutta tables of ADR-0012 (ROADMAP 10.1; NUM-030, NUM-031, TST-006): build and verify.

Two methods, as ADR-0012 chooses them (A1):

* **DOPRI5**, the Dormand-Prince 5(4) pair (Dormand & Prince 1980, J. Comput. Appl. Math. 6,
  19-26; Hairer, Norsett & Wanner, *Solving Ordinary Differential Equations I*, 2nd ed. 1993,
  "HNW I", Sec. II.5 table of DOPRI5 and Sec. II.6 dense output; sections recalled, confirmed
  at registration). Every coefficient is a rational, held here as :class:`fractions.Fraction`,
  so its order conditions are checked **exactly** (residual 0). The continuous extension is the
  order-4 one of Hairer's code, in the nested form
  ``y(theta) = y0 + theta (F0 + (1 - theta) (F1 + theta (F2 + (1 - theta) F3)))`` with
  ``F0 = dy``, ``F1 = h k1 - dy``, ``F2 = 2 dy - h (k1 + k7)``, ``F3 = h sum_i d_i k_i``.
* **DOP853**, Dormand & Prince's 8th-order formula with the 8(5,3) error estimator and the
  order-7 continuous extension with three extra stages (Prince & Dormand 1981, J. Comput. Appl.
  Math. 7, 67-75; HNW I Sec. II.10). Its 30-significant-digit decimals (``*_DECIMAL`` below) were
  transcribed from SciPy's BSD-3-Clause ``scipy/integrate/_ivp/dop853_coefficients.py``, which
  reproduces Hairer's published table, the same source as FerroAstro's ``tools/abm_dp8.py``
  (ADR-0012, "Coefficients"). Those decimals hold only to about 1e-30, short of double-double
  (u = 2^-104 ~ 4.9e-32), so the table is **refined**:

  1. every coefficient whose decimal is identified as an element of Q(sqrt 6) with small
     integers (``CLOSED_*`` below: the nodes c_i, rows 2-8 of A, a_(11,4), a_(11,5), the
     3rd-order weights and a_(14,13)) is fixed at that exact
     value; the identification is itself checked here (it must agree with the decimal to its
     30 digits);
  2. the other coefficients are refined by a minimum-norm Gauss-Newton iteration (in relative
     variables dx_k / x_k, the Jacobian by central differences) from the
     decimals on the order conditions, in two phases: (I) the stages 2-12 and the weights b and
     the 5th-order error weights, on the row sums, the 200 conditions of order <= 8 of b, the 17
     of order <= 5 of the 5th-order embedded weights and the 4 of order <= 3 of the 3rd-order
     embedded weights; (II) the extra stages 14-16 and the dense-output coefficients D, on their
     row sums and the 85 conditions of order <= 7 of the continuous extension at the seven
     points theta = 1/8, ..., 7/8 (a polynomial identity of degree 7 vanishing at theta = 0,
     so seven points decide it);
  3. the refinement runs at 256 and at 384 bits; both must give the same values to 50 digits.
     Every phase-I value must agree with its decimal to one unit in the decimal's last digit
     (30 significant digits; 28 for the 5th-order error weights), so the refined table is the
     published one, made consistent. The phase-II decimals are not consistent to 30 digits:
     the nearest consistent table (in relative variables) moves them by up to 1.6e-28 of the
     largest entry of their row (several D decimals end in zeros, a sign of fewer correct
     digits), so phase II is held to :data:`DENSE_ROW_AGREE` (1e-27) row-relative instead;
  4. the refined values are verified at the check precision: every residual below
     :data:`RESIDUAL_BOUND` (1e-50).

  Where the published construction leaves a parameter free, the minimum-norm correction picks
  the consistent table nearest the published decimals; that choice is a property of this
  generator, recorded here and in ADR-0012's Evidence when the table is registered (ROADMAP 10.2).

Rounding to double-word pairs: ``hi`` is the binary64 nearest the value, ``lo`` the binary64
nearest the remainder, so ``hi + lo`` is the normalised double word nearest the value
(``|lo| <= ulp(hi)/2``). Nothing here is an implementation reference for the Rust crate; mpmath
(BSD-3-Clause) is used as a black box through its public API; its source is not read
(ADR-0004). No GPL or LGPL ODE code and no Hipparchus source was read.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from typing import Any

from mpmath import eigsy, matrix, mp, mpf, nstr, sqrt

Num = Any  # Fraction or mpmath mpf
Tree = tuple[Any, ...]  # a rooted tree: the sorted tuple of its children
QS6 = tuple[Fraction, Fraction]  # a + b sqrt(6)

WORK_PREC = 256
CHECK_PREC = 384
AGREE_DIGITS = 50
AGREE = f"1e-{AGREE_DIGITS}"
#: Phase II (extra stages and D): largest |refined - decimal| over the largest |decimal| of the
#: row. Measured: 1.6e-28, so the decimals of the dense output are consistent to about
#: 28 digits, not 30 (several of them end in zeros); phase I meets one unit in the last digit.
DENSE_ROW_AGREE = "1e-27"
DECIMAL_DIGITS = 30
RESIDUAL_BOUND_EXP = -50
#: Bound on every order-condition residual of a refined table at the check precision (ADR-0012:
#: "at least 50-digit arithmetic").
RESIDUAL_BOUND = f"1e{RESIDUAL_BOUND_EXP}"
MAX_NEWTON = 8
#: Relative eigenvalue of J^T J below which a direction is free (singular value ratio 1e-20).
#: Measured gap: the smallest genuine singular value ratio is about 3e-12, the free directions
#: 1e-30 or below.
NULL_EIGEN = "1e-40"
DENSE_THETAS = tuple(Fraction(k, 8) for k in range(1, 8))


# ---------------------------------------------------------------------------------- DOP853 decimals
# Transcribed from SciPy's BSD-3-Clause dop853_coefficients.py (0-based indices; row 12 of A is b).
C_DECIMAL: tuple[str, ...] = (
    "0.0",
    "0.526001519587677318785587544488e-01",
    "0.789002279381515978178381316732e-01",
    "0.118350341907227396726757197510",
    "0.281649658092772603273242802490",
    "0.333333333333333333333333333333",
    "0.25",
    "0.307692307692307692307692307692",
    "0.651282051282051282051282051282",
    "0.6",
    "0.857142857142857142857142857142",
    "1.0",
    "1.0",
    "0.1",
    "0.2",
    "0.777777777777777777777777777778",
)
A_DECIMAL: dict[int, dict[int, str]] = {
    1: {
        0: "5.26001519587677318785587544488e-2",
    },
    2: {
        0: "1.97250569845378994544595329183e-2",
        1: "5.91751709536136983633785987549e-2",
    },
    3: {
        0: "2.95875854768068491816892993775e-2",
        2: "8.87627564304205475450678981324e-2",
    },
    4: {
        0: "2.41365134159266685502369798665e-1",
        2: "-8.84549479328286085344864962717e-1",
        3: "9.24834003261792003115737966543e-1",
    },
    5: {
        0: "3.7037037037037037037037037037e-2",
        3: "1.70828608729473871279604482173e-1",
        4: "1.25467687566822425016691814123e-1",
    },
    6: {
        0: "3.7109375e-2",
        3: "1.70252211019544039314978060272e-1",
        4: "6.02165389804559606850219397283e-2",
        5: "-1.7578125e-2",
    },
    7: {
        0: "3.70920001185047927108779319836e-2",
        3: "1.70383925712239993810214054705e-1",
        4: "1.07262030446373284651809199168e-1",
        5: "-1.53194377486244017527936158236e-2",
        6: "8.27378916381402288758473766002e-3",
    },
    8: {
        0: "6.24110958716075717114429577812e-1",
        3: "-3.36089262944694129406857109825",
        4: "-8.68219346841726006818189891453e-1",
        5: "2.75920996994467083049415600797e1",
        6: "2.01540675504778934086186788979e1",
        7: "-4.34898841810699588477366255144e1",
    },
    9: {
        0: "4.77662536438264365890433908527e-1",
        3: "-2.48811461997166764192642586468",
        4: "-5.90290826836842996371446475743e-1",
        5: "2.12300514481811942347288949897e1",
        6: "1.52792336328824235832596922938e1",
        7: "-3.32882109689848629194453265587e1",
        8: "-2.03312017085086261358222928593e-2",
    },
    10: {
        0: "-9.3714243008598732571704021658e-1",
        3: "5.18637242884406370830023853209",
        4: "1.09143734899672957818500254654",
        5: "-8.14978701074692612513997267357",
        6: "-1.85200656599969598641566180701e1",
        7: "2.27394870993505042818970056734e1",
        8: "2.49360555267965238987089396762",
        9: "-3.0467644718982195003823669022",
    },
    11: {
        0: "2.27331014751653820792359768449",
        3: "-1.05344954667372501984066689879e1",
        4: "-2.00087205822486249909675718444",
        5: "-1.79589318631187989172765950534e1",
        6: "2.79488845294199600508499808837e1",
        7: "-2.85899827713502369474065508674",
        8: "-8.87285693353062954433549289258",
        9: "1.23605671757943030647266201528e1",
        10: "6.43392746015763530355970484046e-1",
    },
    12: {
        0: "5.42937341165687622380535766363e-2",
        5: "4.45031289275240888144113950566",
        6: "1.89151789931450038304281599044",
        7: "-5.8012039600105847814672114227",
        8: "3.1116436695781989440891606237e-1",
        9: "-1.52160949662516078556178806805e-1",
        10: "2.01365400804030348374776537501e-1",
        11: "4.47106157277725905176885569043e-2",
    },
    13: {
        0: "5.61675022830479523392909219681e-2",
        6: "2.53500210216624811088794765333e-1",
        7: "-2.46239037470802489917441475441e-1",
        8: "-1.24191423263816360469010140626e-1",
        9: "1.5329179827876569731206322685e-1",
        10: "8.20105229563468988491666602057e-3",
        11: "7.56789766054569976138603589584e-3",
        12: "-8.298e-3",
    },
    14: {
        0: "3.18346481635021405060768473261e-2",
        5: "2.83009096723667755288322961402e-2",
        6: "5.35419883074385676223797384372e-2",
        7: "-5.49237485713909884646569340306e-2",
        10: "-1.08347328697249322858509316994e-4",
        11: "3.82571090835658412954920192323e-4",
        12: "-3.40465008687404560802977114492e-4",
        13: "1.41312443674632500278074618366e-1",
    },
    15: {
        0: "-4.28896301583791923408573538692e-1",
        5: "-4.69762141536116384314449447206",
        6: "7.68342119606259904184240953878",
        7: "4.06898981839711007970213554331",
        8: "3.56727187455281109270669543021e-1",
        12: "-1.39902416515901462129418009734e-3",
        13: "2.9475147891527723389556272149",
        14: "-9.15095847217987001081870187138",
    },
}
E5_DECIMAL: dict[int, str] = {
    0: "0.1312004499419488073250102996e-1",
    5: "-0.1225156446376204440720569753e+1",
    6: "-0.4957589496572501915214079952",
    7: "0.1664377182454986536961530415e+1",
    8: "-0.3503288487499736816886487290",
    9: "0.3341791187130174790297318841",
    10: "0.8192320648511571246570742613e-1",
    11: "-0.2235530786388629525884427845e-1",
}
BHAT3_DECIMAL: dict[int, str] = {
    0: "0.244094488188976377952755905512",
    8: "0.733846688281611857341361741547",
    11: "0.220588235294117647058823529412e-1",
}
D_DECIMAL: dict[int, dict[int, str]] = {
    0: {
        0: "-0.84289382761090128651353491142e+1",
        5: "0.56671495351937776962531783590",
        6: "-0.30689499459498916912797304727e+1",
        7: "0.23846676565120698287728149680e+1",
        8: "0.21170345824450282767155149946e+1",
        9: "-0.87139158377797299206789907490",
        10: "0.22404374302607882758541771650e+1",
        11: "0.63157877876946881815570249290",
        12: "-0.88990336451333310820698117400e-1",
        13: "0.18148505520854727256656404962e+2",
        14: "-0.91946323924783554000451984436e+1",
        15: "-0.44360363875948939664310572000e+1",
    },
    1: {
        0: "0.10427508642579134603413151009e+2",
        5: "0.24228349177525818288430175319e+3",
        6: "0.16520045171727028198505394887e+3",
        7: "-0.37454675472269020279518312152e+3",
        8: "-0.22113666853125306036270938578e+2",
        9: "0.77334326684722638389603898808e+1",
        10: "-0.30674084731089398182061213626e+2",
        11: "-0.93321305264302278729567221706e+1",
        12: "0.15697238121770843886131091075e+2",
        13: "-0.31139403219565177677282850411e+2",
        14: "-0.93529243588444783865713862664e+1",
        15: "0.35816841486394083752465898540e+2",
    },
    2: {
        0: "0.19985053242002433820987653617e+2",
        5: "-0.38703730874935176555105901742e+3",
        6: "-0.18917813819516756882830838328e+3",
        7: "0.52780815920542364900561016686e+3",
        8: "-0.11573902539959630126141871134e+2",
        9: "0.68812326946963000169666922661e+1",
        10: "-0.10006050966910838403183860980e+1",
        11: "0.77771377980534432092869265740",
        12: "-0.27782057523535084065932004339e+1",
        13: "-0.60196695231264120758267380846e+2",
        14: "0.84320405506677161018159903784e+2",
        15: "0.11992291136182789328035130030e+2",
    },
    3: {
        0: "-0.25693933462703749003312586129e+2",
        5: "-0.15418974869023643374053993627e+3",
        6: "-0.23152937917604549567536039109e+3",
        7: "0.35763911791061412378285349910e+3",
        8: "0.93405324183624310003907691704e+2",
        9: "-0.37458323136451633156875139351e+2",
        10: "0.10409964950896230045147246184e+3",
        11: "0.29840293426660503123344363579e+2",
        12: "-0.43533456590011143754432175058e+2",
        13: "0.96324553959188282948394950600e+2",
        14: "-0.39177261675615439165231486172e+2",
        15: "-0.14972683625798562581422125276e+3",
    },
}

# Closed forms (a, b) = a + b sqrt(6), 0-based indices as in the decimals above. Identified from
# the 30-digit decimals by integer relations [x, 1, sqrt 6] with coefficients below 1e6 (an
# accidental relation at 30 digits has probability about 1e-12); checked by `closed_form_findings`.
CLOSED_C: tuple[QS6, ...] = (
    (Fraction(0), Fraction(0)),
    (Fraction(4, 45), Fraction(-2, 135)),
    (Fraction(2, 15), Fraction(-1, 45)),
    (Fraction(1, 5), Fraction(-1, 30)),
    (Fraction(1, 5), Fraction(1, 30)),
    (Fraction(1, 3), Fraction(0)),
    (Fraction(1, 4), Fraction(0)),
    (Fraction(4, 13), Fraction(0)),
    (Fraction(127, 195), Fraction(0)),
    (Fraction(3, 5), Fraction(0)),
    (Fraction(6, 7), Fraction(0)),
    (Fraction(1), Fraction(0)),
    (Fraction(1), Fraction(0)),
    (Fraction(1, 10), Fraction(0)),
    (Fraction(1, 5), Fraction(0)),
    (Fraction(7, 9), Fraction(0)),
)
CLOSED_A: dict[tuple[int, int], QS6] = {
    (1, 0): (Fraction(4, 45), Fraction(-2, 135)),
    (2, 0): (Fraction(1, 30), Fraction(-1, 180)),
    (2, 1): (Fraction(1, 10), Fraction(-1, 60)),
    (3, 0): (Fraction(1, 20), Fraction(-1, 120)),
    (3, 2): (Fraction(3, 20), Fraction(-1, 40)),
    (4, 0): (Fraction(77, 500), Fraction(107, 3000)),
    (4, 2): (Fraction(-201, 500), Fraction(-197, 1000)),
    (4, 3): (Fraction(56, 125), Fraction(73, 375)),
    (5, 0): (Fraction(1, 27), Fraction(0)),
    (5, 3): (Fraction(4, 27), Fraction(1, 108)),
    (5, 4): (Fraction(4, 27), Fraction(-1, 108)),
    (6, 0): (Fraction(19, 512), Fraction(0)),
    (6, 3): (Fraction(59, 512), Fraction(23, 1024)),
    (6, 4): (Fraction(59, 512), Fraction(-23, 1024)),
    (6, 5): (Fraction(-9, 512), Fraction(0)),
    (7, 0): (Fraction(13772, 371293), Fraction(0)),
    (7, 3): (Fraction(51544, 371293), Fraction(368, 28561)),
    (7, 4): (Fraction(51544, 371293), Fraction(-368, 28561)),
    (7, 5): (Fraction(-5688, 371293), Fraction(0)),
    (7, 6): (Fraction(3072, 371293), Fraction(0)),
    (10, 3): (Fraction(354216, 112847), Fraction(94326, 112847)),
    (10, 4): (Fraction(354216, 112847), Fraction(-94326, 112847)),
    (13, 12): (Fraction(-4149, 500000), Fraction(0)),
}
CLOSED_BHAT3: dict[int, QS6] = {
    0: (Fraction(31, 127), Fraction(0)),
    8: (Fraction(12675, 17272), Fraction(0)),
    11: (Fraction(3, 136), Fraction(0)),
}
CLOSED_D: dict[tuple[int, int], QS6] = {}

# ---------------------------------------------------------------------------------- DOPRI5
F = Fraction
DOPRI5_C: tuple[Fraction, ...] = (F(0), F(1, 5), F(3, 10), F(4, 5), F(8, 9), F(1), F(1))
DOPRI5_A: tuple[dict[int, Fraction], ...] = (
    {},
    {0: F(1, 5)},
    {0: F(3, 40), 1: F(9, 40)},
    {0: F(44, 45), 1: F(-56, 15), 2: F(32, 9)},
    {0: F(19372, 6561), 1: F(-25360, 2187), 2: F(64448, 6561), 3: F(-212, 729)},
    {0: F(9017, 3168), 1: F(-355, 33), 2: F(46732, 5247), 3: F(49, 176), 4: F(-5103, 18656)},
    {0: F(35, 384), 2: F(500, 1113), 3: F(125, 192), 4: F(-2187, 6784), 5: F(11, 84)},
)
#: The 5th-order weights b (= row 7 of A: first same as last).
DOPRI5_B: dict[int, Fraction] = dict(DOPRI5_A[6])
#: The 4th-order embedded weights b-hat.
DOPRI5_BHAT: dict[int, Fraction] = {
    0: F(5179, 57600),
    2: F(7571, 16695),
    3: F(393, 640),
    4: F(-92097, 339200),
    5: F(187, 2100),
    6: F(1, 40),
}
#: Hairer's dense-output coefficients d_i of the order-4 continuous extension (F3 above).
DOPRI5_D: dict[int, Fraction] = {
    0: F(-12715105075, 11282082432),
    2: F(87487479700, 32700410799),
    3: F(-10690763975, 1880347072),
    4: F(701980252875, 199316789632),
    5: F(-1453857185, 822651844),
    6: F(69997945, 29380423),
}
del F


# ---------------------------------------------------------------------------------- trees
@dataclass(frozen=True)
class RootedTree:
    """A rooted tree with its order |t| and density gamma(t) (HNW I Sec. II.2)."""

    tree: Tree
    order: int
    gamma: int


def _order(t: Tree) -> int:
    return 1 + sum(_order(c) for c in t)


def _gamma(t: Tree) -> int:
    return _order(t) * math.prod(_gamma(c) for c in t)


def _extend(
    smaller: Sequence[Tree], rest: int, start: int, children: list[Tree], out: list[Tree]
) -> None:
    """Append every multiset of ``smaller[start:]`` trees of total order ``rest``, as a tree."""
    if rest == 0:
        out.append(tuple(sorted(children, key=repr)))
        return
    for idx in range(start, len(smaller)):
        o = _order(smaller[idx])
        if o <= rest:
            _extend(smaller, rest - o, idx, [*children, smaller[idx]], out)


@cache
def rooted_trees(max_order: int) -> tuple[RootedTree, ...]:
    """Every rooted tree with at most ``max_order`` vertices, by order (1, 1, 2, 4, 9, 20, ...)."""
    by_order: list[list[Tree]] = [[], [()]]
    for n in range(2, max_order + 1):
        smaller = [t for k in range(1, n) for t in by_order[k]]
        found: list[Tree] = []

        _extend(smaller, n - 1, 0, [], found)
        by_order.append(sorted(set(found), key=repr))
    return tuple(RootedTree(t, n, _gamma(t)) for n in range(1, max_order + 1) for t in by_order[n])


def stage_weights(
    a: Sequence[Mapping[int, Num]], trees: Sequence[RootedTree], one: Num
) -> dict[Tree, list[Num]]:
    """Return g(t) per tree: g(leaf) = 1, g([t1..tm])_i = prod_k (A g(t_k))_i, per stage i."""
    s = len(a)
    memo: dict[Tree, list[Num]] = {(): [one] * s}
    ag: dict[Tree, list[Num]] = {}

    def a_times(t: Tree) -> list[Num]:
        if t not in ag:
            g = weights(t)
            ag[t] = [sum((v * g[j] for j, v in a[i].items()), one * 0) for i in range(s)]
        return ag[t]

    def weights(t: Tree) -> list[Num]:
        if t not in memo:
            out = [one] * s
            for child in t:
                av = a_times(child)
                out = [x * y for x, y in zip(out, av, strict=True)]
            memo[t] = out
        return memo[t]

    for rt in trees:
        weights(rt.tree)
    return memo


def order_residuals(
    a: Sequence[Mapping[int, Num]],
    b: Mapping[int, Num],
    max_order: int,
    one: Num,
    memo: dict[Tree, list[Num]] | None = None,
) -> list[Num]:
    """``sum_i b_i g_i(t) - 1/gamma(t)`` for every tree of order <= ``max_order``."""
    trees = rooted_trees(max_order)
    g = memo if memo is not None else stage_weights(a, trees, one)
    return [
        sum((v * g[rt.tree][j] for j, v in b.items()), one * 0) - one / rt.gamma for rt in trees
    ]


def row_sum_residuals(a: Sequence[Mapping[int, Num]], c: Sequence[Num], one: Num) -> list[Num]:
    """``sum_j a_ij - c_i`` for every stage."""
    return [sum(row.values(), one * 0) - ci for row, ci in zip(a, c, strict=True)]


def dense_weights(
    theta: Num, f_terms: Sequence[Mapping[int, Num]], stages: int, one: Num
) -> list[Num]:
    """Weights b_j(theta) of ``theta (F0 + (1 - theta) (F1 + theta (F2 + ...))))``.

    ``f_terms[r]`` holds the stage coefficients of ``F_r / h``.
    """
    acc = [one * 0] * stages
    for r in range(len(f_terms) - 1, -1, -1):
        acc = [x + f_terms[r].get(j, one * 0) for j, x in enumerate(acc)]
        factor = theta if r % 2 == 0 else one - theta
        acc = [x * factor for x in acc]
    return acc


def nested_terms(
    b: Mapping[int, Num], fsal: int, extra: Sequence[Mapping[int, Num]], one: Num
) -> list[dict[int, Num]]:
    """``F0 = dy``, ``F1 = h k_0 - dy``, ``F2 = 2 dy - h (k_0 + k_fsal)``, then ``extra``, per h."""
    f0 = dict(b)
    f1 = {j: -v for j, v in b.items()}
    f1[0] = f1.get(0, one * 0) + one
    f2 = {j: 2 * v for j, v in b.items()}
    f2[0] = f2.get(0, one * 0) - one
    f2[fsal] = f2.get(fsal, one * 0) - one
    return [f0, f1, f2, *(dict(e) for e in extra)]


def dense_residuals(
    a: Sequence[Mapping[int, Num]],
    f_terms: Sequence[Mapping[int, Num]],
    max_order: int,
    one: Num,
    thetas: Sequence[Fraction] = DENSE_THETAS,
) -> list[Num]:
    """``sum_j b_j(theta) g_j(t) - theta^|t|/gamma(t)`` per tree of order <= max_order, theta."""
    trees = rooted_trees(max_order)
    g = stage_weights(a, trees, one)
    out: list[Num] = []
    for th in thetas:
        theta = one * th.numerator / th.denominator
        bt = dense_weights(theta, f_terms, len(a), one)
        for rt in trees:
            gt = g[rt.tree]
            out.append(sum((x * y for x, y in zip(bt, gt, strict=True)), one * 0)
                       - theta**rt.order / rt.gamma)  # fmt: skip
    return out


# ---------------------------------------------------------------------------------- DOPRI5 check
@dataclass(frozen=True)
class ExactReport:
    """Exact order-condition residuals of DOPRI5 (all must be 0)."""

    row_sums: list[Fraction]
    main: list[Fraction]
    embedded: list[Fraction]
    dense: list[Fraction]
    main_order6_nonzero: int


def dopri5_check() -> ExactReport:
    """Check DOPRI5 exactly: row sums; b order 5; b-hat order 4; dense order 4 at seven theta."""
    one = Fraction(1)
    a = DOPRI5_A
    g = stage_weights(a, rooted_trees(6), one)
    sixth = order_residuals(a, DOPRI5_B, 6, one, g)[len(rooted_trees(5)) :]
    terms = nested_terms(DOPRI5_B, 6, [DOPRI5_D], one)
    return ExactReport(
        row_sums=row_sum_residuals(a, DOPRI5_C, one),
        main=order_residuals(a, DOPRI5_B, 5, one),
        embedded=order_residuals(a, DOPRI5_BHAT, 4, one),
        dense=dense_residuals(a, terms, 4, one),
        main_order6_nonzero=sum(1 for r in sixth if r != 0),
    )


# ---------------------------------------------------------------------------------- DOP853
Key = tuple[Any, ...]  # ("A", i, j), ("E5", j) or ("D", r, j)


def _qs6(v: QS6) -> Num:
    return mpf(v[0].numerator) / v[0].denominator + mpf(v[1].numerator) / v[1].denominator * sqrt(6)


def decimal_values() -> dict[Key, str]:
    """Every transcribed DOP853 decimal by key."""
    out: dict[Key, str] = {}
    for i, row in A_DECIMAL.items():
        for j, v in row.items():
            out[("A", i, j)] = v
    for j, v in E5_DECIMAL.items():
        out[("E5", j)] = v
    for r, row in D_DECIMAL.items():
        for j, v in row.items():
            out[("D", r, j)] = v
    return out


def closed_values() -> dict[Key, QS6]:
    """Every coefficient fixed at a closed form, by key."""
    out: dict[Key, QS6] = {("A", i, j): v for (i, j), v in CLOSED_A.items()}
    out.update({("D", r, j): v for (r, j), v in CLOSED_D.items()})
    return out


@dataclass
class Dop853:
    """A DOP853 table at one precision (mpf values; keys as :func:`decimal_values`)."""

    prec: int
    values: dict[Key, Num]
    newton_steps: tuple[int, int]
    free_directions: tuple[int, int]

    def c(self) -> list[Num]:
        """Return the nodes c_1..c_16."""
        return [_qs6(v) for v in CLOSED_C]

    def a(self, stages: int = 16) -> list[dict[int, Num]]:
        """Rows of A (row 12, 0-based, is b)."""
        rows: list[dict[int, Num]] = [{} for _ in range(stages)]
        for key, v in self.values.items():
            if key[0] == "A" and key[1] < stages:
                rows[key[1]][key[2]] = v
        return rows

    def b(self) -> dict[int, Num]:
        """Return the 8th-order weights b."""
        return {k[2]: v for k, v in self.values.items() if k[0] == "A" and k[1] == 12}

    def e5(self) -> dict[int, Num]:
        """Return the 5th-order error weights (b - b-hat5)."""
        return {k[1]: v for k, v in self.values.items() if k[0] == "E5"}

    def bhat3(self) -> dict[int, Num]:
        """Return the 3rd-order embedded weights."""
        return {j: _qs6(v) for j, v in CLOSED_BHAT3.items()}

    def bhat5(self) -> dict[int, Num]:
        """Return the 5th-order embedded weights b - E5."""
        b, e5 = self.b(), self.e5()
        return {j: b.get(j, mpf(0)) - e5.get(j, mpf(0)) for j in sorted(set(b) | set(e5))}

    def d(self) -> list[dict[int, Num]]:
        """Return the four rows of the dense-output matrix D (F3..F6 per h)."""
        rows: list[dict[int, Num]] = [{} for _ in range(4)]
        for key, v in self.values.items():
            if key[0] == "D":
                rows[key[1]][key[2]] = v
        return rows


def _phase1(t: Dop853) -> list[Num]:
    one = mpf(1)
    a = t.a(12)
    trees = rooted_trees(8)
    g = stage_weights(a, trees, one)
    return [
        *row_sum_residuals(a, t.c()[:12], one),
        *order_residuals(a, t.b(), 8, one, g),
        *order_residuals(a, t.bhat5(), 5, one, g),
        *order_residuals(a, t.bhat3(), 3, one, g),
    ]


def _phase2(t: Dop853) -> list[Num]:
    one = mpf(1)
    a = t.a(16)
    terms = nested_terms(t.b(), 12, t.d(), one)
    return [*row_sum_residuals(a, t.c(), one)[13:], *dense_residuals(a, terms, 7, one)]


def _min_norm_step(jac: list[list[Num]], res: list[Num]) -> tuple[list[Num], int]:
    """Minimum-norm least-squares dx with J dx ~ -r, and the numerical rank of J.

    ``jac`` is m x n (conditions x unknowns). The normal matrix J^T J is diagonalised by
    mpmath's ``eigsy``; eigenvalues below :data:`NULL_EIGEN` times the largest count as zero (a
    null direction of J: a parameter the conditions leave free; the same threshold at every
    precision, so both refinements take the same steps), so dx is the pseudo-inverse solution,
    orthogonal to every free direction (in the relative variables of :func:`_gauss_newton`).
    """
    m, n = len(jac), len(jac[0])
    normal = matrix(n, n)
    for p in range(n):
        for q in range(p, n):
            v = sum(jac[i][p] * jac[i][q] for i in range(m))
            normal[p, q] = v
            normal[q, p] = v
    jtr = [sum(jac[i][p] * res[i] for i in range(m)) for p in range(n)]
    evals, evecs = eigsy(normal)
    top = max(evals[k] for k in range(n))
    tiny = top * mpf(NULL_EIGEN)
    dx = [mpf(0)] * n
    rank = 0
    for k in range(n):
        if evals[k] <= tiny:
            continue
        rank += 1
        coef = sum(evecs[p, k] * jtr[p] for p in range(n)) / evals[k]
        dx = [x - coef * evecs[p, k] for p, x in enumerate(dx)]
    return dx, rank


def _gauss_newton(
    t: Dop853, keys: Sequence[Key], fn: Callable[[Dop853], list[Num]]
) -> tuple[int, int]:
    """Refine ``t.values[keys]`` until max |fn| is at round-off.

    Returns the number of Gauss-Newton steps and the number of free directions (unknowns minus
    the numerical rank of the last Jacobian). The Jacobian is formed by central differences with
    step 2^-(prec/3), so its error (about 2^-(2 prec/3)) only slows the iteration.
    """
    target = mpf(2) ** (-(mp.prec - 32))
    free = 0
    # Relative variables: the correction minimises sum (dx_k / x_k)^2, so a small coefficient is
    # not moved further, relative to its size, than a large one.
    scale = {key: abs(t.values[key]) for key in keys}
    for step in range(MAX_NEWTON + 1):
        res = fn(t)
        if max(abs(r) for r in res) <= target:
            return step, free
        if step == MAX_NEWTON:
            break
        delta = mpf(2) ** (-(mp.prec // 3))
        jac_cols = []
        for key in keys:
            x0 = t.values[key]
            t.values[key] = x0 + delta * scale[key]
            up = fn(t)
            t.values[key] = x0 - delta * scale[key]
            down = fn(t)
            t.values[key] = x0
            jac_cols.append([(u - d) / (2 * delta) for u, d in zip(up, down, strict=True)])
        jac = [[jac_cols[k][i] for k in range(len(keys))] for i in range(len(res))]
        dx, rank = _min_norm_step(jac, res)
        free = len(keys) - rank
        for key, d in zip(keys, dx, strict=True):
            t.values[key] += d * scale[key]
    worst = nstr(max(abs(r) for r in fn(t)), 5)
    msg = f"DOP853 refinement did not converge at {mp.prec} bits (max residual {worst})"
    raise ArithmeticError(msg)


@cache
def dop853(prec: int = WORK_PREC) -> Dop853:
    """Return the refined DOP853 table at ``prec`` bits (see the module docstring)."""
    with mp.workprec(prec):
        closed = closed_values()
        values: dict[Key, Num] = {}
        for key, dec in decimal_values().items():
            values[key] = _qs6(closed[key]) if key in closed else mpf(dec)
        t = Dop853(prec, values, (0, 0), (0, 0))
        free = [k for k in values if k not in closed]
        phase1 = [k for k in free if (k[0] == "A" and k[1] <= 12) or k[0] == "E5"]
        phase2 = [k for k in free if k not in phase1]
        s1, f1 = _gauss_newton(t, phase1, _phase1)
        s2, f2 = _gauss_newton(t, phase2, _phase2)
        t.newton_steps = (s1, s2)
        t.free_directions = (f1, f2)
        return t


@dataclass(frozen=True)
class Dop853Report:
    """Verification of the refined DOP853 table."""

    max_residual: dict[str, Num]  # by condition set, at the check precision
    agree_digits_ok: bool  # 256- and 384-bit refinements equal to AGREE_DIGITS digits
    decimal_findings: list[str]  # refined values off their 30-digit decimals
    closed_findings: list[str]  # closed forms off their decimals
    newton_steps: tuple[int, int]
    free_directions: tuple[int, int]
    dense_row_deviation: Num  # largest phase-II |refined - decimal| / row maximum


def dop853_residuals(t: Dop853) -> dict[str, list[Num]]:
    """Every condition set of the table, evaluated at the current precision."""
    one = mpf(1)
    a12, a16 = t.a(12), t.a(16)
    g = stage_weights(a12, rooted_trees(8), one)
    terms = nested_terms(t.b(), 12, t.d(), one)
    return {
        "row sums": row_sum_residuals(a16, t.c(), one),
        "b order 8": order_residuals(a12, t.b(), 8, one, g),
        "b-hat5 order 5": order_residuals(a12, t.bhat5(), 5, one, g),
        "b-hat3 order 3": order_residuals(a12, t.bhat3(), 3, one, g),
        "dense order 7": dense_residuals(a16, terms, 7, one),
    }


def significant_digits(dec: str) -> int:
    """Return the number of significant digits of a decimal string such as ``-0.1225e+1``."""
    mant = dec.lstrip("+-").split("e")[0].split("E")[0].replace(".", "").lstrip("0")
    return max(len(mant), 1)


def _off_decimal(x: Num, dec: str) -> bool:
    """Whether ``x`` is off the decimal by more than one unit in its last significant digit.

    The transcribed decimals have 28 to 30 significant digits (the 5th-order error weights 28);
    shorter ones such as ``0.25`` are exact and must be met to the working precision's round-off.
    """
    d = mpf(dec)
    if d == 0:
        return bool(x != 0)
    digits = significant_digits(dec)
    if digits < DECIMAL_DIGITS - 2:
        return bool(abs(x - d) > abs(d) * mpf(2) ** (-(WORK_PREC - 8)))
    unit = mpf(10) ** (math.floor(float(mp.log10(abs(d)))) - (digits - 1))
    return bool(abs(x - d) > unit)


def closed_form_findings() -> list[str]:
    """Every closed form must agree with its transcribed decimal to the decimal's 30 digits."""
    out: list[str] = []
    with mp.workprec(WORK_PREC):
        dec = decimal_values()
        for key, v in closed_values().items():
            if _off_decimal(_qs6(v), dec[key]):
                out.append(f"closed form {key} differs from its decimal {dec[key]}")
        for i, (v, d) in enumerate(zip(CLOSED_C, C_DECIMAL, strict=True)):
            if _off_decimal(_qs6(v), d):
                out.append(f"closed node c[{i}] differs from its decimal {d}")
        for j, v in CLOSED_BHAT3.items():
            if _off_decimal(_qs6(v), BHAT3_DECIMAL[j]):
                out.append(f"closed b-hat3[{j}] differs from its decimal {BHAT3_DECIMAL[j]}")
    return out


def _is_dense_key(key: Key) -> bool:
    """Whether a coefficient belongs to phase II (the extra stages 14-16 and D)."""
    return bool(key[0] == "D" or (key[0] == "A" and key[1] >= 13))


def dense_row_deviation(t: Dop853) -> dict[Key, Num]:
    """|refined - decimal| over the largest |decimal| of its row, for the phase-II coefficients."""
    dec = decimal_values()
    rowmax: dict[tuple[str, int], Num] = {}
    for key, v in dec.items():
        if _is_dense_key(key):
            rk = (key[0], key[1])
            rowmax[rk] = max(rowmax.get(rk, mpf(0)), abs(mpf(v)))
    return {
        key: abs(v - mpf(dec[key])) / rowmax[(key[0], key[1])]
        for key, v in t.values.items()
        if _is_dense_key(key)
    }


def dop853_report() -> Dop853Report:
    """Refine at both precisions and verify at the check precision (ROADMAP 10.1)."""
    work, check = dop853(WORK_PREC), dop853(CHECK_PREC)
    with mp.workprec(CHECK_PREC):
        agree = all(
            abs(work.values[k] - check.values[k]) <= abs(check.values[k]) * mpf(AGREE)
            for k in work.values
        )
        recheck = Dop853(CHECK_PREC, {k: mpf(v) for k, v in work.values.items()}, (0, 0), (0, 0))
        res = dop853_residuals(recheck)
        worst = {name: max(abs(r) for r in rs) for name, rs in res.items()}
        dec = decimal_values()
        off = [
            f"refined {k} = {nstr(v, 35)} is off its decimal {dec[k]}"
            for k, v in work.values.items()
            if not _is_dense_key(k) and _off_decimal(v, dec[k])
        ]
        dense_dev = dense_row_deviation(work)
        off += [
            f"refined {k} = {nstr(work.values[k], 35)} is {nstr(d, 3)} (row-relative) off its "
            f"decimal {dec[k]}, above {DENSE_ROW_AGREE}"
            for k, d in dense_dev.items()
            if d > mpf(DENSE_ROW_AGREE)
        ]
    return Dop853Report(
        worst,
        agree,
        off,
        closed_form_findings(),
        work.newton_steps,
        work.free_directions,
        max(dense_dev.values()),
    )


# ---------------------------------------------------------------------------------- double words
def double_word(x: Num) -> tuple[float, float]:
    """Return the normalised double word nearest ``x`` (mpf or Fraction): hi, then lo nearest."""
    if isinstance(x, Fraction):
        hi = float(x)
        lo = float(x - Fraction(hi))
        return hi, lo
    with mp.workprec(max(mp.prec, 256)):
        hi = float(x)
        lo = float(x - mpf(hi))
    return hi, lo


TABLE_DIGITS = 50


def _row(method: str, kind: str, i: int, j: int, x: Num) -> str:
    hi, lo = double_word(x)
    if isinstance(x, Fraction):
        with mp.workprec(CHECK_PREC):
            v = mpf(x.numerator) / x.denominator
            text = f"{x.numerator}/{x.denominator}" if x.denominator != 1 else f"{x.numerator}"
            dec = nstr(v, TABLE_DIGITS, min_fixed=1, max_fixed=0) if v != 0 else "0"
        return f"{method},{kind},{i},{j},{dec},{text},{hi.hex()},{lo.hex()}"
    with mp.workprec(CHECK_PREC):
        dec = nstr(x, TABLE_DIGITS, min_fixed=1, max_fixed=0) if x != 0 else "0"
    return f"{method},{kind},{i},{j},{dec},,{hi.hex()},{lo.hex()}"


def tableau_text(source_sha: str) -> str:  # noqa: PLR0912 - one branch per table section
    """Return the coefficient table of both methods as CSV (ROADMAP 10.1; not committed here).

    Columns: method, kind (c, a, b, bhat, e5, bhat3, d), 0-based indices i and j, the value at
    50 significant digits, the exact rational where there is one (DOPRI5, and the DOP853
    coefficients that are rational), and the double word hi, lo in ``float.hex()``.
    """
    rep = dopri5_check()
    if any(rep.row_sums) or any(rep.main) or any(rep.embedded) or any(rep.dense):
        msg = "DOPRI5 fails its exact order conditions"
        raise ArithmeticError(msg)
    d853 = dop853_report()
    bound = mpf(RESIDUAL_BOUND)
    bad = [k for k, v in d853.max_residual.items() if v > bound]
    if bad or not d853.agree_digits_ok or d853.decimal_findings or d853.closed_findings:
        msg = f"DOP853 verification failed: {bad} {d853.decimal_findings} {d853.closed_findings}"
        raise ArithmeticError(msg)
    lines = [
        "# format: ferro-fidelity-golden-csv/1",
        "# table: ode_tableaus (ROADMAP 10.1; committed with the crate's tables)",
        "# function: DOPRI5 (exact rationals) and DOP853 (refined, see ode_tableaus.py)",
        f"# precision: refined at {WORK_PREC} and {CHECK_PREC} bits, equal to {AGREE_DIGITS} "
        f"digits; residuals below {RESIDUAL_BOUND} at {CHECK_PREC} bits",
        "# double word: hi = binary64 nearest, lo = binary64 nearest (value - hi)",
        f"# generator_source_sha256: {source_sha}",
        "method,kind,i,j,value,exact,hi,lo",
    ]
    for i, c in enumerate(DOPRI5_C):
        lines.append(_row("DOPRI5", "c", i, 0, c))
    for i, row in enumerate(DOPRI5_A):
        for j, v in sorted(row.items()):
            lines.append(_row("DOPRI5", "a", i, j, v))
    for kind, wts in (("b", DOPRI5_B), ("bhat", DOPRI5_BHAT), ("d", DOPRI5_D)):
        for j, v in sorted(wts.items()):
            lines.append(_row("DOPRI5", kind, 0, j, v))
    t = dop853(WORK_PREC)
    with mp.workprec(WORK_PREC):
        for i, (a, b) in enumerate(CLOSED_C):
            lines.append(
                _row("DOP853", "c", i, 0, a) if b == 0 else _row("DOP853", "c", i, 0, _qs6((a, b)))
            )
        closed = closed_values()
        for key in sorted(t.values, key=repr):
            v = t.values[key]
            cf = closed.get(key)
            x: Num = cf[0] if cf is not None and cf[1] == 0 else v
            if key[0] == "A":
                kind, i, j = ("b", 0, key[2]) if key[1] == 12 else ("a", key[1], key[2])
            elif key[0] == "E5":
                kind, i, j = "e5", 0, key[1]
            else:
                kind, i, j = "d", key[1], key[2]
            lines.append(_row("DOP853", kind, i, j, x))
        for j, (a, _b) in sorted(CLOSED_BHAT3.items()):
            lines.append(_row("DOP853", "bhat3", 0, j, a))
    return "\n".join(lines) + "\n"

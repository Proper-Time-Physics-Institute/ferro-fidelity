// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Test helpers of the least-squares solver (ROADMAP sub-steps 7.4 and 7.5): a reader of the
//! golden least-squares tables `tests/vectors/golden/lsq_*.csv` (committed subsets or regenerated
//! full tables; format `ferro-fidelity-golden-csv/1`, tools/vectors_gen/README.md), the TRENDHARM
//! design formed from the registered frequencies (ADR-0011, TRENDHARM), and one solve of a table
//! problem in a backend, with the residuals and the covariance requested (and, with `V`, the
//! whitened residuals), as every registered run's quantity says.

use super::{Bound, has, input, parse_hex, root, vector};
use ferro_fidelity_lsq::{
    DoubleDouble, LsqOptions, LsqOutputs, LsqResult, LsqStatus, LsqWorkspace, Real, Weights,
    WeightsKind, lsq_workspace_len, solve_least_squares,
};
use measures::{
    cc, cert_distance, cond_lower, cond_q, covariance_error, f, forward, kappa1_upper, le,
    residual, sigma_hat, sqrt_of,
};
use std::collections::BTreeMap;
use std::path::Path;

/// The least-squares tables: the families of ROADMAP 7.4 and (7.5) GLS.
pub const LSQ_TABLES: [&str; 8] = [
    "lsq_well",
    "lsq_graded",
    "lsq_nearrank",
    "lsq_rankdef",
    "lsq_kahan",
    "lsq_trendharm",
    "lsq_nist",
    "lsq_gls",
];

/// A least-squares problem of a golden table: its `# problem:` line and every row of it that the
/// table holds (inputs as exact double words, references as 45-digit strings).
#[derive(Clone)]
pub struct LsqProblem {
    pub name: String,
    pub precision: String,
    pub m: usize,
    pub n: usize,
    pub weighted: bool,
    /// Column-major `m × n`, `None` where the table has no row (an input not committed).
    pub a: Vec<Option<(f64, f64)>>,
    pub b: Vec<Option<(f64, f64)>>,
    pub w: Vec<Option<(f64, f64)>>,
    /// The upper triangle of `V` (column-major `m × m`, GLS problems only; the strict lower
    /// triangle `None`).
    pub v: Vec<Option<(f64, f64)>>,
    /// The reference solution `x` (original column order) and residual `r` (weighted, rows of
    /// positive weight), the oracle's exponents `e`, by index.
    pub x: BTreeMap<usize, String>,
    pub r: BTreeMap<usize, String>,
    pub e: BTreeMap<usize, i32>,
    /// The reference covariance `C` (original coordinates) by `(i, j)`, `i ≤ j`, and the
    /// reference standard deviations `sd` by index (NIST), where the table holds them.
    pub c: BTreeMap<(usize, usize), String>,
    pub sd: BTreeMap<usize, String>,
    /// Scalar references by quantity (`kappa2`, `norm_As`, ..., `rank_exact`).
    pub scalars: BTreeMap<String, String>,
}

impl LsqProblem {
    /// The family: the name up to the first hyphen.
    pub fn family(&self) -> &str {
        self.name.split('-').next().unwrap()
    }

    /// The base of the run ids: the name without its precision suffix, "." written "P".
    pub fn base(&self) -> String {
        self.name
            .strip_suffix(&format!("-{}", self.precision))
            .unwrap()
            .replace('.', "P")
    }

    pub fn runs_in(&self, precision: &str) -> bool {
        self.precision == "BOTH" || self.precision == precision
    }

    /// The run id `LSQ-<tag>-<base>`.
    pub fn run_id(&self, tag: &str) -> String {
        format!("LSQ-{tag}-{}", self.base())
    }

    /// Whether every input row (`A`, `b`, the weights, the upper triangle of `V`) is in the
    /// table.
    pub fn inputs_complete(&self) -> bool {
        let m = self.m;
        self.a.iter().all(Option::is_some)
            && self.b.iter().all(Option::is_some)
            && (!self.weighted || self.w.iter().all(Option::is_some))
            && (self.v.is_empty() || (0..m).all(|j| (0..=j).all(|i| self.v[i + j * m].is_some())))
    }

    /// Whether the problem has a full observation covariance `V` (GLS).
    pub fn has_v(&self) -> bool {
        !self.v.is_empty()
    }

    /// Whether the residual reference `r` is in the table.
    pub fn has_residual(&self) -> bool {
        !self.r.is_empty()
    }
}

/// Every least-squares problem of the table text, in table order.
pub fn parse_lsq_table(text: &str) -> Vec<LsqProblem> {
    let mut order: Vec<LsqProblem> = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("# problem: ") {
            let parts: Vec<&str> = rest.splitn(4, "; ").collect();
            let (dims, flags) = parts[2].split_once(", ").unwrap_or((parts[2], ""));
            let (m, n) = dims.split_once(" x ").unwrap();
            let (m, n): (usize, usize) = (m.parse().unwrap(), n.parse().unwrap());
            order.push(LsqProblem {
                name: parts[0].to_owned(),
                precision: parts[1].to_owned(),
                m,
                n,
                weighted: flags == "diagonal weights",
                a: vec![None; m * n],
                b: vec![None; m],
                w: if flags == "diagonal weights" {
                    vec![None; m]
                } else {
                    Vec::new()
                },
                v: if flags == "covariance V" {
                    vec![None; m * m]
                } else {
                    Vec::new()
                },
                x: BTreeMap::new(),
                r: BTreeMap::new(),
                e: BTreeMap::new(),
                c: BTreeMap::new(),
                sd: BTreeMap::new(),
                scalars: BTreeMap::new(),
            });
        }
    }
    let index: BTreeMap<String, usize> = order
        .iter()
        .enumerate()
        .map(|(k, p)| (p.name.clone(), k))
        .collect();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    assert_eq!(
        lines.next().unwrap(),
        "problem,quantity,i,j,hi,lo,reference"
    );
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        assert_eq!(f.len(), 7, "{line}");
        // NIST's `-EXACT` rows (certificates and the exact decimal data's solution) belong to
        // no problem line; the certificate values are read from the vector rows.
        let Some(&k) = index.get(f[0]) else {
            assert!(f[0].ends_with("-EXACT"), "{line}");
            continue;
        };
        let p = &mut order[k];
        let dw = || Some((parse_hex(f[4]), parse_hex(f[5])));
        let idx = |s: &str| -> usize { s.parse().unwrap() };
        match f[1] {
            "A" => {
                let (i, j) = (idx(f[2]), idx(f[3]));
                p.a[i + j * p.m] = dw();
            }
            "b" => p.b[idx(f[2])] = dw(),
            "w" => p.w[idx(f[2])] = dw(),
            "V" => {
                let (i, j) = (idx(f[2]), idx(f[3]));
                p.v[i + j * p.m] = dw();
            }
            "x" => {
                p.x.insert(idx(f[3]), f[6].to_owned());
            }
            "r" => {
                p.r.insert(idx(f[2]), f[6].to_owned());
            }
            "e" => {
                p.e.insert(idx(f[3]), f[6].parse().unwrap());
            }
            "C" => {
                p.c.insert((idx(f[2]), idx(f[3])), f[6].to_owned());
            }
            "sd" => {
                p.sd.insert(idx(f[3]), f[6].to_owned());
            }
            q if f[2].is_empty() && f[3].is_empty() => {
                p.scalars.insert(q.to_owned(), f[6].to_owned());
            }
            _ => {}
        }
    }
    order
}

/// Every problem of the committed table `name` (`tests/vectors/golden/<name>.csv`).
pub fn lsq_table(name: &str) -> Vec<LsqProblem> {
    let path = root().join(format!("tests/vectors/golden/{name}.csv"));
    parse_lsq_table(&std::fs::read_to_string(&path).unwrap())
}

/// Every problem of a table file at `path`.
pub fn lsq_table_at(path: &Path) -> Vec<LsqProblem> {
    parse_lsq_table(&std::fs::read_to_string(path).unwrap())
}

/// Every problem of the least-squares tables (committed forms).
pub fn all_lsq_problems() -> Vec<LsqProblem> {
    LSQ_TABLES.iter().flat_map(|t| lsq_table(t)).collect()
}

// --- TRENDHARM ---------------------------------------------------------------------------------

/// The 14 registered frequencies `ν_k` (`LSQ-TRENDHARM-NU-01` to `-14`).
pub fn trendharm_nu() -> Vec<f64> {
    (1..=14)
        .map(|k| {
            let b = Bound::load(&format!("LSQ-TRENDHARM-NU-{k:02}"));
            assert_eq!(b.abs, 0.0);
            b.value
        })
        .collect()
}

/// The grid `t_j = RN((2j − (m − 1))/(m − 1))` (one correctly rounded binary64 division of exact
/// integers), as the quantity of `LSQ-TRENDHARM-NU-01` defines it.
pub fn trendharm_grid(m: usize) -> Vec<f64> {
    let den = f64::from(u32::try_from(m - 1).unwrap());
    (0..m)
        .map(|j| {
            let num = i64::try_from(2 * j).unwrap() - i64::try_from(m - 1).unwrap();
            f64::from(i32::try_from(num).unwrap()) / den
        })
        .collect()
}

/// The exact argument `ν·t` as a double word (an error-free product).
pub fn trendharm_argument(nu: f64, t: f64) -> DoubleDouble {
    let (h, l) = ferro_fidelity_real::eft::two_prod(nu, t);
    DoubleDouble::from_parts(h, l)
}

/// The TRENDHARM design, column-major `m × 31`: `1`, `t_j`, `RN(t_j²)`, then for each `ν_k` the
/// leading words of the double-double `sin(ν_k t_j)` and `cos(ν_k t_j)` of the exact argument
/// (ADR-0011, TRENDHARM: "the Rust test forms it as the leading word of the double-double
/// sin/cos").
pub fn trendharm_design(m: usize) -> Vec<f64> {
    let t = trendharm_grid(m);
    let nu = trendharm_nu();
    let mut a = Vec::with_capacity(m * (3 + 2 * nu.len()));
    a.extend(t.iter().map(|_| f64::from(1_u8)));
    a.extend(t.iter().copied());
    a.extend(t.iter().map(|&x| x * x));
    for &v in &nu {
        let sc: Vec<(f64, f64)> = t
            .iter()
            .map(|&x| {
                let (s, c) = Real::sin_cos(trendharm_argument(v, x));
                (s.to_parts().0, c.to_parts().0)
            })
            .collect();
        a.extend(sc.iter().map(|p| p.0));
        a.extend(sc.iter().map(|p| p.1));
    }
    a
}

/// Fill the TRENDHARM design into a problem (its table has no `A` rows).
pub fn with_trendharm_design(mut p: LsqProblem) -> LsqProblem {
    assert_eq!(p.family(), "TRENDHARM");
    let a = trendharm_design(p.m);
    assert_eq!(a.len(), p.m * p.n);
    p.a = a.into_iter().map(|v| Some((v, 0.0))).collect();
    p
}

// --- one solve ---------------------------------------------------------------------------------

/// The outputs of one solve: the result, `x̂`, the pivots, the raw residuals, the whitened
/// residuals (with `V`; empty otherwise), the covariance (`n × n`) and the workspace (whose first
/// `m·n` reals hold the factor, leading dimension `m`).
pub struct Solved<R> {
    pub res: LsqResult<R>,
    pub x: Vec<R>,
    pub pivots: Vec<usize>,
    pub residuals: Vec<R>,
    pub whitened: Vec<R>,
    pub covariance: Vec<R>,
    pub reals: Vec<R>,
}

impl<R: Real> Solved<R> {
    /// The computed factor `R_s` (leading `rank × rank` upper triangle, column-major, zero below).
    pub fn factor(&self, m: usize) -> Vec<R> {
        let k = self.res.rank;
        let mut r = vec![R::ZERO; k * k];
        for j in 0..k {
            for i in 0..=j {
                r[i + j * k] = self.reals[i + j * m];
            }
        }
        r
    }
}

/// The inputs `A`, `b` and the weights of a problem in backend `R`.
pub fn inputs<R: Real>(p: &LsqProblem) -> (Vec<R>, Vec<R>, Vec<R>) {
    let a = p.a.iter().map(|v| input::<R>(v.unwrap())).collect();
    let b = p.b.iter().map(|v| input::<R>(v.unwrap())).collect();
    let w = p.w.iter().map(|v| input::<R>(v.unwrap())).collect();
    (a, b, w)
}

/// The observation covariance `V` of a GLS problem in backend `R`, column-major `m × m` with the
/// table's upper triangle mirrored into the lower one (the solver reads only the upper triangle);
/// `None` without `V`.
pub fn v_input<R: Real>(p: &LsqProblem) -> Option<Vec<R>> {
    let m = p.m;
    p.has_v().then(|| {
        (0..m * m)
            .map(|k| {
                let (i, j) = (k % m, k / m);
                input::<R>(p.v[i.min(j) + i.max(j) * m].unwrap())
            })
            .collect()
    })
}

/// Solve with the given inputs (diagonal weights `w` or a covariance `v`, at most one), the
/// given options, the residuals and the covariance requested, and (with `v`) the whitened
/// residuals.
pub fn solve_with<R: Real>(
    a: &[R],
    m: usize,
    n: usize,
    b: &[R],
    w: Option<&[R]>,
    v: Option<&[R]>,
    options: &LsqOptions<R>,
) -> Solved<R> {
    assert!(w.is_none() || v.is_none());
    let (weights, kind) = match (w, v) {
        (Some(w), _) => (Weights::Diagonal(w), WeightsKind::Diagonal),
        (None, Some(v)) => (Weights::Covariance(v), WeightsKind::Covariance),
        (None, None) => (Weights::None, WeightsKind::None),
    };
    let (nr, ni) = lsq_workspace_len(m, n, kind);
    let mut reals = vec![R::ZERO; nr];
    let mut indices = vec![0_usize; ni];
    let mut x = vec![R::ZERO; n];
    let mut pivots = vec![0_usize; n];
    let mut residuals = vec![R::ZERO; m];
    let mut whitened = vec![R::ZERO; if v.is_some() { m } else { 0 }];
    let mut covariance = vec![R::ZERO; n * n];
    let res = solve_least_squares(
        a,
        m,
        n,
        b,
        weights,
        options,
        LsqOutputs {
            x: &mut x,
            pivots: &mut pivots,
            residuals: Some(&mut residuals),
            whitened_residuals: v.is_some().then_some(whitened.as_mut_slice()),
            covariance: Some(&mut covariance),
        },
        LsqWorkspace {
            reals: &mut reals,
            indices: &mut indices,
        },
    );
    Solved {
        res,
        x,
        pivots,
        residuals,
        whitened,
        covariance,
        reals,
    }
}

/// Solve a table problem in backend `R` with the default options (the residuals and the
/// covariance requested, and the whitened residuals with `V`).
pub fn solve<R: Real>(p: &LsqProblem) -> Solved<R> {
    let (a, b, w) = inputs::<R>(p);
    let w = p.weighted.then_some(w.as_slice());
    let v = v_input::<R>(p);
    solve_with(&a, p.m, p.n, &b, w, v.as_deref(), &LsqOptions::default())
}

/// The status a least-squares `-STATUS` row requires.
pub fn expected_lsq_status(id: &str) -> LsqStatus {
    let q = vector(id)["quantity"].as_str().unwrap();
    let name = q
        .split("the run must report status ")
        .nth(1)
        .unwrap()
        .trim();
    match name {
        "FullRank" => LsqStatus::FullRank,
        "IllConditioned" => LsqStatus::IllConditioned,
        "RankDeficient" => LsqStatus::RankDeficient,
        "CovarianceNotPositiveDefinite" => LsqStatus::CovarianceNotPositiveDefinite,
        other => panic!("{id}: unexpected least-squares status {other}"),
    }
}

/// The entries of a TRENDHARM design (`m` rows, column-major, as [`trendharm_design`] forms it)
/// whose sin/cos columns are not the correctly rounded binary64 value of the exact sin/cos of the
/// exact argument `ν_k t_j` (astro-float at 256 bits: an entry `y` is correct when the exact value
/// lies strictly between the midpoints of `y` and its two binary64 neighbours), and the first
/// three columns not equal to `1`, `t_j` and `RN(t_j²)`.
pub fn trendharm_rounding_failures(m: usize, design: &[f64]) -> Vec<String> {
    use super::RM;
    use astro_float::BigFloat;
    const WP: usize = 256; // lint: allow-literal(working precision of the exact sin and cos)
    let t = trendharm_grid(m);
    let nu = trendharm_nu();
    let mut cc = super::consts();
    let big = |x: f64| super::big_f64(x, WP);
    let neighbour = |y: f64, up: bool| -> f64 {
        // The adjacent binary64 number (y finite, |y| <= 1).
        if y == 0.0 {
            let tiny = f64::from_bits(1);
            return if up { tiny } else { -tiny };
        }
        let bits = y.to_bits();
        let away = (y > 0.0) == up;
        f64::from_bits(if away { bits + 1 } else { bits - 1 })
    };
    let half = BigFloat::from_f64(0.5, WP);
    let mut bad = Vec::new();
    for j in 0..m {
        let expect = [f64::from(1_u8), t[j], t[j] * t[j]];
        for (c, &v) in expect.iter().enumerate() {
            if design[j + c * m].to_bits() != v.to_bits() {
                bad.push(format!("column {c} row {j}"));
            }
        }
    }
    for (k, &v) in nu.iter().enumerate() {
        for (j, &x) in t.iter().enumerate() {
            let arg = big(v).mul(&big(x), WP, RM);
            for (c, exact) in [
                (3 + 2 * k, arg.sin(WP, RM, &mut cc)),
                (4 + 2 * k, arg.cos(WP, RM, &mut cc)),
            ] {
                let y = design[j + c * m];
                let lo = big(y)
                    .add(&big(neighbour(y, false)), WP, RM)
                    .mul(&half, WP, RM);
                let hi = big(y)
                    .add(&big(neighbour(y, true)), WP, RM)
                    .mul(&half, WP, RM);
                let inside =
                    exact.cmp(&lo).is_some_and(|o| o > 0) && exact.cmp(&hi).is_some_and(|o| o < 0);
                if !inside {
                    bad.push(format!("column {c} row {j}"));
                }
            }
        }
    }
    bad
}

pub mod measures {
    //! The exact measures of the rows (astro-float).
    use super::super::{P, RM, big_f64, consts, exact, parse_dec, to_f64, vector};
    use super::LsqProblem;
    use astro_float::{BigFloat, Consts};
    use ferro_fidelity_lsq::Real;

    /// Precision of the inversion of `R_s` (κ up to 1e40 loses 133 bits of 1024).
    pub const INV: usize = 1024; // lint: allow-literal(working precision of the exact inversion)

    pub fn zero() -> BigFloat {
        BigFloat::from_f64(0.0, P)
    }

    /// `2^e` exactly.
    fn pow2(e: i32) -> BigFloat {
        let mut one = BigFloat::from_f64(1.0, P);
        one.set_exponent(one.exponent().unwrap() + e);
        one
    }

    /// `sqrt(Σ v_i²)` at precision P.
    fn norm(v: &[BigFloat]) -> BigFloat {
        let mut s = zero();
        for t in v {
            s = s.add(&t.mul(t, P, RM), P, RM);
        }
        s.sqrt(P, RM)
    }

    /// `≤`.
    pub fn le(a: &BigFloat, b: &BigFloat) -> bool {
        a.cmp(b).is_some_and(|c| c <= 0)
    }

    /// The -FWD measure `‖D⁻¹(x̂ − x)‖₂/‖D⁻¹x‖₂`.
    pub fn forward<R: Real>(p: &LsqProblem, x: &[R], cc: &mut Consts) -> BigFloat {
        let mut err = Vec::new();
        let mut refs = Vec::new();
        for j in 0..p.n {
            let s = pow2(p.e[&j]);
            let xr = parse_dec(&p.x[&j], cc);
            let xh = exact(x[j]);
            err.push(xh.sub(&xr, P, RM).mul(&s, P, RM));
            refs.push(xr.mul(&s, P, RM));
        }
        norm(&err).div(&norm(&refs), P, RM)
    }

    /// The -RES measure `‖r̂ − r‖₂` (`r̂_i = √w_i·(b − Ax̂)_i` for weighted problems; with `V`
    /// the caller passes the returned whitened residuals, which are used as they are).
    pub fn residual<R: Real>(p: &LsqProblem, res: &[R], cc: &mut Consts) -> BigFloat {
        let mut d = Vec::new();
        for (&i, s) in &p.r {
            let mut rh = exact(res[i]);
            if p.weighted {
                let (h, l) = p.w[i].unwrap();
                let w = big_f64(h, P).add(&big_f64(l, P), P, RM);
                rh = rh.mul(&w.sqrt(P, RM), P, RM);
            }
            d.push(rh.sub(&parse_dec(s, cc), P, RM));
        }
        norm(&d)
    }

    /// `κ₁(R)` of the `k × k` upper triangular `r` (column-major), from its exact entries.
    pub fn kappa1_upper<R: Real>(r: &[R], k: usize) -> BigFloat {
        let e: Vec<BigFloat> = r
            .iter()
            .map(|&v| {
                let (h, l) = v.to_parts();
                big_f64(h, INV).add(&big_f64(l, INV), INV, RM)
            })
            .collect();
        // X = R⁻¹ column by column (back substitution at INV bits).
        let mut inv = vec![BigFloat::from_f64(0.0, INV); k * k];
        for c in 0..k {
            for i in (0..=c).rev() {
                let mut s = if i == c {
                    BigFloat::from_f64(1.0, INV)
                } else {
                    BigFloat::from_f64(0.0, INV)
                };
                for j in i + 1..=c {
                    s = s.sub(&e[i + j * k].mul(&inv[j + c * k], INV, RM), INV, RM);
                }
                inv[i + c * k] = s.div(&e[i + i * k], INV, RM);
            }
        }
        let col_max = |m: &[BigFloat]| {
            let mut best = BigFloat::from_f64(0.0, INV);
            for j in 0..k {
                let mut s = BigFloat::from_f64(0.0, INV);
                for i in 0..k {
                    s = s.add(&m[i + j * k].abs(), INV, RM);
                }
                if s.cmp(&best).is_some_and(|c| c > 0) {
                    best = s;
                }
            }
            best
        };
        col_max(&e).mul(&col_max(&inv), INV, RM)
    }

    /// `q = κ̂₁/κ₁ − 1` at precision P.
    pub fn cond_q<R: Real>(estimate: R, kappa1: &BigFloat) -> BigFloat {
        let (h, l) = estimate.to_parts();
        let est = big_f64(h, P).add(&big_f64(l, P), P, RM);
        est.div(kappa1, P, RM)
            .sub(&BigFloat::from_f64(1.0, P), P, RM)
    }

    /// The lower end `L` of a -COND target, from the row's quantity ("passes when L <= q").
    pub fn cond_lower(id: &str) -> f64 {
        let q = vector(id)["quantity"].as_str().unwrap();
        let rest = q.split("the test passes when ").nth(1).unwrap();
        rest.split(" <= q").next().unwrap().trim().parse().unwrap()
    }

    /// `|v − c|` for the certified value `c` of row `id` (NIST's decimal string, the row's
    /// value) and the row's tolerance.
    pub fn cert_distance(v: &BigFloat, id: &str, cc: &mut Consts) -> (BigFloat, f64) {
        let row = vector(id);
        let cert = row["value"].as_str().unwrap();
        let tol = row["tolerance"]["abs"].as_float().unwrap();
        (v.sub(&parse_dec(cert, cc), P, RM).abs(), tol)
    }

    /// Precision (bits) of the Jacobi evaluation of a symmetric 2-norm (the entries are rounded
    /// to it from their exact values; relative error about `2^-180` in the result).
    pub const JAC: usize = 192; // lint: allow-literal(working precision of the oracle's symmetric 2-norm)
    /// The off-diagonal threshold of [`sym_norm2`] relative to the Frobenius norm: `2^-THRESHOLD`.
    const THRESHOLD: i32 = 160; // lint: allow-literal(negligible off-diagonal entry, 2^-160 of the norm)
    /// The sweep cap of [`sym_norm2`] (cyclic Jacobi converges quadratically; far more than enough).
    const SWEEPS: usize = 64; // lint: allow-literal(sweep cap of the oracle's Jacobi iteration)

    /// `‖H‖₂ = max_i |λ_i|` of a symmetric `n × n` matrix (column-major, both triangles) by cyclic
    /// Jacobi at [`JAC`] bits (Golub & Van Loan 2013, §8.5, the symmetric Schur rotation): a pair
    /// is skipped when `|h_pq| ≤ 2^-160·‖H‖_F`, and the iteration stops after a sweep without a
    /// rotation, so the remaining off-diagonal part `E` moves every eigenvalue by at most
    /// `‖E‖₂ ≤ n·2^-160·‖H‖_F` (Weyl), far below the 3 significant digits the tests print. Panics
    /// (a test failure) if the cap of 64 sweeps is reached.
    pub fn sym_norm2(h: &[BigFloat], n: usize) -> BigFloat {
        let mut h: Vec<BigFloat> = h.iter().map(|v| v.clone().mul(&one(), JAC, RM)).collect();
        let mut frob = BigFloat::from_f64(0.0, JAC);
        for v in &h {
            frob = frob.add(&v.mul(v, JAC, RM), JAC, RM);
        }
        let frob = frob.sqrt(JAC, RM);
        if frob.is_zero() {
            return frob;
        }
        let mut tiny = frob.clone();
        tiny.set_exponent(tiny.exponent().unwrap() - THRESHOLD);
        let two = BigFloat::from_f64(2.0, JAC);
        let mut converged = false;
        for _ in 0..SWEEPS {
            let mut rotated = false;
            for p in 0..n {
                for q in p + 1..n {
                    let apq = h[p + q * n].clone();
                    if apq.abs().cmp(&tiny).is_some_and(|c| c <= 0) {
                        continue;
                    }
                    rotated = true;
                    let theta = h[q + q * n].sub(&h[p + p * n], JAC, RM).div(
                        &two.mul(&apq, JAC, RM),
                        JAC,
                        RM,
                    );
                    let root = one()
                        .add(&theta.mul(&theta, JAC, RM), JAC, RM)
                        .sqrt(JAC, RM);
                    let mut t = one().div(&theta.abs().add(&root, JAC, RM), JAC, RM);
                    if theta.is_negative() {
                        t = t.neg();
                    }
                    let c = one().div(
                        &one().add(&t.mul(&t, JAC, RM), JAC, RM).sqrt(JAC, RM),
                        JAC,
                        RM,
                    );
                    let s = t.mul(&c, JAC, RM);
                    let rot = |x: &BigFloat, y: &BigFloat| {
                        (
                            c.mul(x, JAC, RM).sub(&s.mul(y, JAC, RM), JAC, RM),
                            s.mul(x, JAC, RM).add(&c.mul(y, JAC, RM), JAC, RM),
                        )
                    };
                    for k in 0..n {
                        let (x, y) = rot(&h[k + p * n], &h[k + q * n]);
                        h[k + p * n] = x;
                        h[k + q * n] = y;
                    }
                    for k in 0..n {
                        let (x, y) = rot(&h[p + k * n], &h[q + k * n]);
                        h[p + k * n] = x;
                        h[q + k * n] = y;
                    }
                    h[p + q * n] = BigFloat::from_f64(0.0, JAC);
                    h[q + p * n] = BigFloat::from_f64(0.0, JAC);
                }
            }
            if !rotated {
                converged = true;
                break;
            }
        }
        assert!(converged, "sym_norm2: Jacobi did not converge");
        let mut best = BigFloat::from_f64(0.0, JAC);
        for i in 0..n {
            let a = h[i + i * n].abs();
            if a.cmp(&best).is_some_and(|c| c > 0) {
                best = a;
            }
        }
        best
    }

    fn one() -> BigFloat {
        BigFloat::from_f64(1.0, JAC)
    }

    /// The -COV measure `‖D⁻¹(Ĉ − C)D⁻¹‖₂/‖D⁻¹CD⁻¹‖₂`, `Ĉ` the returned covariance (`n × n`,
    /// column-major), `C` the table's reference and `D⁻¹ = diag(2^e_j)` the oracle's scaling.
    pub fn covariance_error<R: Real>(p: &LsqProblem, chat: &[R], cc: &mut Consts) -> BigFloat {
        let n = p.n;
        assert_eq!(
            p.c.len(),
            n * (n + 1) / 2,
            "{}: reference C incomplete",
            p.name
        );
        let mut c = Vec::with_capacity(n * n);
        let mut d = Vec::with_capacity(n * n);
        for j in 0..n {
            for i in 0..n {
                let s = pow2(p.e[&i] + p.e[&j]);
                let r = parse_dec(&p.c[&(i.min(j), i.max(j))], cc).mul(&s, P, RM);
                let h = exact(chat[i + j * n]).mul(&s, P, RM);
                d.push(h.sub(&r, P, RM));
                c.push(r);
            }
        }
        sym_norm2(&d, n).div(&sym_norm2(&c, n), P, RM)
    }

    /// `σ̂_j = √(ŝ²·Ĉ_jj)` from the returned residual variance and covariance diagonal entry, at
    /// precision P (the product is exact there; 0 when `ŝ² = 0`).
    pub fn sigma_hat<R: Real>(s2: R, cjj: R) -> BigFloat {
        let prod = exact(s2).mul(&exact(cjj), P, RM);
        prod.sqrt(P, RM)
    }

    /// `√v` of a backend value at precision P (0 for 0).
    pub fn sqrt_of<R: Real>(v: R) -> BigFloat {
        exact(v).sqrt(P, RM)
    }

    pub fn f(b: &BigFloat) -> f64 {
        to_f64(b)
    }

    pub fn cc() -> Consts {
        consts()
    }
}

// --- explicit calls (behaviour tests) ----------------------------------------------------------

/// The bits of a backend value (both words).
pub fn bits<R: Real>(x: R) -> (u64, u64) {
    let (h, l) = x.to_parts();
    (h.to_bits(), l.to_bits())
}

/// Equal slices, bit for bit.
pub fn same_bits<R: Real>(a: &[R], b: &[R]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| bits(x) == bits(y))
}

/// Equal results, every field bit for bit (NaN fields equal when both are NaN with the same bits).
pub fn same_result<R: Real>(a: &LsqResult<R>, b: &LsqResult<R>) -> bool {
    let reals = |r: &LsqResult<R>| {
        [
            r.rss,
            r.residual_variance,
            r.cond_estimate,
            r.rank_tolerance,
            r.cov_cond_estimate,
            r.v_breakdown_pivot,
        ]
        .map(bits)
    };
    (
        a.status,
        a.rank,
        a.rows_used,
        a.dof,
        a.estimator_iterations,
        a.v_breakdown_column,
    ) == (
        b.status,
        b.rank,
        b.rows_used,
        b.dof,
        b.estimator_iterations,
        b.v_breakdown_column,
    ) && reals(a) == reals(b)
}

/// The table precision a backend's runs use: `F64` for f64, `DD` for double-double.
fn tag_of(backend: &str) -> &'static str {
    match backend {
        "f64" => "F64",
        "double-double" => "DD",
        other => panic!("no runs for backend {other}"),
    }
}

/// The problem `base` (the name without its precision suffix) of the committed table `table` that
/// serves the backend named `backend` (`Real::NAME`).
pub fn problem(table: &str, base: &str, backend: &str) -> LsqProblem {
    let tag = tag_of(backend);
    lsq_table(table)
        .into_iter()
        .find(|p| p.runs_in(tag) && p.name.strip_suffix(&format!("-{}", p.precision)) == Some(base))
        .unwrap_or_else(|| panic!("no problem {base} for {tag} in {table}"))
}

/// One call of `solve_least_squares` with every slice length chosen: the inputs, the options, the
/// lengths of the outputs (`None`: not requested) and how many elements the workspaces lack.
#[derive(Clone)]
pub struct Call<R> {
    pub a: Vec<R>,
    pub m: usize,
    pub n: usize,
    pub b: Vec<R>,
    pub w: Option<Vec<R>>,
    /// `V`, column-major `m × m` (both triangles).
    pub v: Option<Vec<R>>,
    pub options: LsqOptions<R>,
    pub x_len: usize,
    pub pivots_len: usize,
    pub residuals_len: Option<usize>,
    pub whitened_len: Option<usize>,
    pub covariance_len: Option<usize>,
    pub reals_short: usize,
    pub indices_short: usize,
}

/// The outputs of a [`Call`].
pub struct Called<R> {
    pub res: LsqResult<R>,
    pub x: Vec<R>,
    pub pivots: Vec<usize>,
    pub residuals: Option<Vec<R>>,
    pub whitened: Option<Vec<R>>,
    pub covariance: Option<Vec<R>>,
}

impl<R: Real> Call<R> {
    /// The call of a table problem: its inputs (weights, or `V` mirrored into both triangles),
    /// the default options, `x`, the pivots and the residuals requested, full workspaces.
    pub fn from_problem(p: &LsqProblem) -> Self {
        let a = p.a.iter().map(|v| input::<R>(v.unwrap())).collect();
        let b = p.b.iter().map(|v| input::<R>(v.unwrap())).collect();
        let w = p
            .weighted
            .then(|| p.w.iter().map(|v| input::<R>(v.unwrap())).collect());
        let v = v_input::<R>(p);
        Self {
            a,
            m: p.m,
            n: p.n,
            b,
            w,
            v,
            options: LsqOptions::default(),
            x_len: p.n,
            pivots_len: p.n,
            residuals_len: Some(p.m),
            whitened_len: None,
            covariance_len: None,
            reals_short: 0,
            indices_short: 0,
        }
    }

    /// Request every output: the residuals, the covariance and (with `V`) the whitened
    /// residuals.
    pub fn all_outputs(mut self) -> Self {
        self.residuals_len = Some(self.m);
        self.covariance_len = Some(self.n * self.n);
        if self.v.is_some() {
            self.whitened_len = Some(self.m);
        }
        self
    }

    /// The weights kind of this call.
    pub fn kind(&self) -> WeightsKind {
        if self.v.is_some() {
            WeightsKind::Covariance
        } else if self.w.is_some() {
            WeightsKind::Diagonal
        } else {
            WeightsKind::None
        }
    }

    /// Run the call (outputs pre-filled with 1/2, so that a write is visible).
    pub fn run(self) -> Called<R> {
        let weights = if let Some(v) = &self.v {
            Weights::Covariance(v.as_slice())
        } else if let Some(w) = &self.w {
            Weights::Diagonal(w.as_slice())
        } else {
            Weights::None
        };
        let (nr, ni) = lsq_workspace_len(self.m, self.n, self.kind());
        let mut reals = vec![R::ZERO; nr.saturating_sub(self.reals_short)];
        let mut indices = vec![0_usize; ni.saturating_sub(self.indices_short)];
        let mut x = vec![R::HALF; self.x_len];
        let mut pivots = vec![usize::MAX; self.pivots_len];
        let mut residuals = self.residuals_len.map(|k| vec![R::HALF; k]);
        let mut whitened = self.whitened_len.map(|k| vec![R::HALF; k]);
        let mut covariance = self.covariance_len.map(|k| vec![R::HALF; k]);
        let res = solve_least_squares(
            &self.a,
            self.m,
            self.n,
            &self.b,
            weights,
            &self.options,
            LsqOutputs {
                x: &mut x,
                pivots: &mut pivots,
                residuals: residuals.as_deref_mut(),
                whitened_residuals: whitened.as_deref_mut(),
                covariance: covariance.as_deref_mut(),
            },
            LsqWorkspace {
                reals: &mut reals,
                indices: &mut indices,
            },
        );
        Called {
            res,
            x,
            pivots,
            residuals,
            whitened,
            covariance,
        }
    }
}

// --- runs shared with the Cholesky tests (ROADMAP 7.4 and 7.5 extend their rows) -------------

/// The status mismatches of every committed least-squares run of the families of ROADMAP 7.4 and
/// the GLS runs of 7.5 (f64 and double-double; the 22 WELL m = 512 runs whose inputs are not
/// committed are counted by `full_tables.rs`), for `LSQ-STATUS-MISMATCHES`.
pub fn committed_status_mismatches() -> usize {
    let mut mismatches = 0;
    for p in all_lsq_problems() {
        let p = if p.family() == "TRENDHARM" {
            with_trendharm_design(p)
        } else if p.inputs_complete() {
            p
        } else {
            continue;
        };
        for tag in ["F64", "DD"] {
            if !p.runs_in(tag) {
                continue;
            }
            let expected = expected_lsq_status(&format!("{}-STATUS", p.run_id(tag)));
            let status = if tag == "F64" {
                solve::<f64>(&p).res.status
            } else {
                solve::<DoubleDouble>(&p).res.status
            };
            mismatches += usize::from(status != expected);
        }
    }
    mismatches
}

/// The least-squares mismatches of `LSQ-BEHAV-ZERO-DIMENSION-MISMATCHES` in backend `R`:
/// `m = 0` and `n = 0` (with the other dimension of WELL-20X5-K1E1-R1E-3) report `InvalidInput`,
/// rank 0, outputs NaN.
pub fn zero_dimension_lsq_mismatches<R: Real>() -> usize {
    let well = problem("lsq_well", "WELL-20X5-K1E1-R1E-3", R::NAME);
    let base = Call::<R>::from_problem(&well);
    let mut mismatches = 0;
    for (m, n) in [(0, base.n), (base.m, 0)] {
        let mut c = base.clone();
        c.m = m;
        c.n = n;
        let out = c.run();
        let nan = |v: &[R]| v.iter().all(|&x| Real::is_nan(x));
        mismatches += usize::from(
            out.res.status != LsqStatus::InvalidInput
                || out.res.rank != 0
                || !nan(&out.x[..n])
                || !nan(&out.residuals.as_ref().unwrap()[..m]),
        );
    }
    mismatches
}

/// The least-squares mismatches of `LSQ-BEHAV-WRONG-LENGTH-MISMATCHES` in backend `R`, on
/// WELL-20X5-K1E1-R1E-3 with diagonal weights of 1 and, for the `V` slices, `V = I`: exactly one
/// slice one element short in turn (`a`, `b`, the weights, `V`, `x`, the pivots, the residuals,
/// the whitened residuals, the covariance) reports `InvalidInput` (no panic). Each call requests
/// only `x`, the pivots and the residuals, plus the one optional output whose slice is short, so
/// that `InvalidInput` comes from the length check under test. The calls with `V`, with the
/// whitened residuals and with the covariance were vacuous in ROADMAP 7.4 (`Weights::Covariance`
/// and a requested covariance were `InvalidInput` there anyway; amended 2026-12-08 at the
/// referee's review of PR #43); ROADMAP 7.5 lands both and re-establishes the three runs: the
/// same calls with every slice at its full length (`V`, the whitened residuals, the covariance)
/// must report a normal status, which this function asserts before counting, so that each
/// shortened call's `InvalidInput` can only come from its length check.
pub fn wrong_length_lsq_mismatches<R: Real>() -> usize {
    let well = problem("lsq_well", "WELL-20X5-K1E1-R1E-3", R::NAME);
    let mut base = Call::<R>::from_problem(&well);
    assert!(base.covariance_len.is_none() && base.whitened_len.is_none());
    let (m, n) = (base.m, base.n);
    let identity: Vec<R> = (0..m * m)
        .map(|k| if k % m == k / m { R::ONE } else { R::ZERO })
        .collect();
    base.w = Some(vec![R::ONE; m]);
    let with_v = |c: &Call<R>| {
        let mut c = c.clone();
        c.w = None;
        c.v = Some(identity.clone());
        c
    };
    // The controls: the V call, the whitened residuals and the covariance at full length.
    let mut full_v = with_v(&base);
    full_v.whitened_len = Some(m);
    let mut full_cov = base.clone();
    full_cov.covariance_len = Some(n * n);
    for c in [with_v(&base), full_v, full_cov] {
        let status = c.run().res.status;
        assert!(
            matches!(status, LsqStatus::FullRank | LsqStatus::IllConditioned),
            "wrong-length control: status {status:?} with every slice at its full length"
        );
    }
    let mut calls = Vec::new();
    // `a` one short: the solver sees a.len() = m n - 1.
    let mut c = base.clone();
    c.a.pop();
    calls.push(c);
    let mut c = base.clone();
    c.b.pop();
    calls.push(c);
    let mut c = base.clone();
    c.w.as_mut().unwrap().pop();
    calls.push(c);
    let mut c = with_v(&base);
    c.v.as_mut().unwrap().pop();
    calls.push(c);
    let mut c = base.clone();
    c.x_len = n - 1;
    calls.push(c);
    let mut c = base.clone();
    c.pivots_len = n - 1;
    calls.push(c);
    let mut c = base.clone();
    c.residuals_len = Some(m - 1);
    calls.push(c);
    let mut c = with_v(&base);
    c.whitened_len = Some(m - 1);
    calls.push(c);
    let mut c = base;
    c.covariance_len = Some(n * n - 1);
    calls.push(c);
    calls
        .into_iter()
        .filter(|c| c.clone().run().res.status != LsqStatus::InvalidInput)
        .count()
}

/// The least-squares mismatches of `LSQ-BEHAV-WORKSPACE-SHORT-MISMATCHES` in backend `R`, on
/// WELL-20X5-K1E1-R1E-3 without weights, with diagonal weights (of 1) and with `V` (`= I`): the
/// real workspace, then the index workspace, one element shorter than `lsq_workspace_len` reports
/// `WorkspaceTooSmall`.
pub fn workspace_short_lsq_mismatches<R: Real>() -> usize {
    let well = problem("lsq_well", "WELL-20X5-K1E1-R1E-3", R::NAME);
    let none = Call::<R>::from_problem(&well);
    let m = none.m;
    let mut diagonal = none.clone();
    diagonal.w = Some(vec![R::ONE; m]);
    let mut covariance = none.clone();
    covariance.v = Some(
        (0..m * m)
            .map(|k| if k % m == k / m { R::ONE } else { R::ZERO })
            .collect(),
    );
    let mut mismatches = 0;
    for c in [none, diagonal, covariance] {
        for (r, i) in [(1, 0), (0, 1)] {
            let mut d = c.clone();
            d.reals_short = r;
            d.indices_short = i;
            mismatches += usize::from(d.run().res.status != LsqStatus::WorkspaceTooSmall);
        }
    }
    mismatches
}

// --- the measures of one registered run --------------------------------------------------------

/// The measures of one run.
pub struct Measured {
    pub id: String,
    pub status_mismatch: bool,
    pub line: String,
    /// measure/tolerance per row kind (FWD, RES, COND, COV, SIGMA, CERT, CERT-SD).
    pub ratios: BTreeMap<&'static str, f64>,
    pub failures: Vec<String>,
    /// The run has a -RES row but the table has no residual reference `r` (the row runs on the
    /// full table, `full_tables.rs`).
    pub res_skipped: bool,
}

/// Check a measure `v ≤ tol` of row `rid`, recording the ratio and any failure.
fn check_le(
    rid: &str,
    kind: &'static str,
    v: &astro_float::BigFloat,
    ratios: &mut BTreeMap<&'static str, f64>,
    failures: &mut Vec<String>,
) {
    let row = Bound::load(rid);
    assert_eq!(row.value, 0.0, "{rid}");
    let tol = super::big_f64(row.abs, super::P);
    let r = f(v) / row.abs;
    let e = ratios.entry(kind).or_insert(r);
    if r > *e {
        *e = r;
    }
    if !le(v, &tol) {
        failures.push(format!("{rid}: measure {:e} above {:e}", f(v), row.abs));
    }
}

/// Measure one run of problem `p` in backend `R` (`tag` F64 or DD).
pub fn measure<R: Real>(tag: &str, p: &LsqProblem) -> (Measured, Solved<R>) {
    let id = p.run_id(tag);
    let s = solve::<R>(p);
    let mut failures = Vec::new();
    let mut ratios = BTreeMap::new();
    let mut cc = cc();

    let status_id = format!("{id}-STATUS");
    assert_eq!(Bound::load(&status_id).exact_integer(), 0);
    let expected = expected_lsq_status(&status_id);
    let status_mismatch = s.res.status != expected;
    if status_mismatch {
        failures.push(format!(
            "{status_id}: status {:?}, expected {expected:?}",
            s.res.status
        ));
    }
    // Every run has a -RANK row except the GLS run whose V is not positive definite, which has a
    // -VBREAK-COLUMN row instead.
    let rank_id = format!("{id}-RANK");
    let vbreak_id = format!("{id}-VBREAK-COLUMN");
    assert!(
        has(&rank_id) != has(&vbreak_id),
        "{id}: -RANK or -VBREAK-COLUMN"
    );
    if has(&rank_id) {
        let rank = Bound::load(&rank_id).exact_integer();
        if s.res.rank != rank {
            failures.push(format!("{rank_id}: rank {}, expected {rank}", s.res.rank));
        }
    } else {
        let column = Bound::load(&vbreak_id).exact_integer();
        if s.res.v_breakdown_column != column {
            failures.push(format!(
                "{vbreak_id}: column {}, expected {column}",
                s.res.v_breakdown_column
            ));
        }
    }

    let fwd_id = format!("{id}-FWD");
    if has(&fwd_id) {
        check_le(
            &fwd_id,
            "FWD",
            &forward(p, &s.x, &mut cc),
            &mut ratios,
            &mut failures,
        );
    }
    let res_id = format!("{id}-RES");
    let res_skipped = has(&res_id) && !p.has_residual();
    if has(&res_id) && p.has_residual() {
        // With V the reference is the whitened residual, and so is the measured one.
        let r = if p.has_v() { &s.whitened } else { &s.residuals };
        let v = residual(p, r, &mut cc);
        check_le(&res_id, "RES", &v, &mut ratios, &mut failures);
    }
    let cond_id = format!("{id}-COND");
    if has(&cond_id) {
        let k = s.res.rank;
        let kappa = kappa1_upper(&s.factor(p.m), k);
        let q = cond_q(s.res.cond_estimate, &kappa);
        let row = Bound::load(&cond_id);
        assert_eq!(row.value, 0.0);
        let lower = cond_lower(&cond_id);
        let lo_ok = le(&super::big_f64(lower, super::P), &q);
        let hi_ok = le(&q, &super::big_f64(row.abs, super::P));
        ratios.insert("COND", f(&q) / row.abs);
        ratios.insert("COND-q", f(&q));
        if !(lo_ok && hi_ok) {
            failures.push(format!(
                "{cond_id}: q = {:e} outside [{lower}, {:e}]",
                f(&q),
                row.abs
            ));
        }
    }
    let cov_id = format!("{id}-COV");
    if has(&cov_id) {
        let v = covariance_error(p, &s.covariance, &mut cc);
        check_le(&cov_id, "COV", &v, &mut ratios, &mut failures);
    }
    for j in 0..p.n {
        let sid = format!("{id}-SIGMA-J{j}");
        let did = format!("{id}-CERT-SD-J{j}");
        if !has(&sid) && !has(&did) {
            continue;
        }
        let sd = sigma_hat(s.res.residual_variance, s.covariance[j + j * p.n]);
        if has(&sid) {
            let d = sd
                .sub(&super::parse_dec(&p.sd[&j], &mut cc), super::P, super::RM)
                .abs();
            check_le(&sid, "SIGMA", &d, &mut ratios, &mut failures);
        }
        if has(&did) {
            let (d, tol) = cert_distance(&sd, &did, &mut cc);
            let r = f(&d) / tol;
            let e = ratios.entry("CERT-SD").or_insert(r);
            if r > *e {
                *e = r;
            }
            if !le(&d, &super::big_f64(tol, super::P)) {
                failures.push(format!("{did}: |sigma - cert| = {:e} above {tol:e}", f(&d)));
            }
        }
    }
    for j in 0..p.n {
        let cid = format!("{id}-CERT-EST-J{j}");
        if has(&cid) {
            let (d, tol) = cert_distance(&super::exact(s.x[j]), &cid, &mut cc);
            let r = f(&d) / tol;
            let e = ratios.entry("CERT").or_insert(r);
            if r > *e {
                *e = r;
            }
            if !le(&d, &super::big_f64(tol, super::P)) {
                failures.push(format!("{cid}: |x - cert| = {:e} above {tol:e}", f(&d)));
            }
        }
    }
    let rsd_id = format!("{id}-CERT-RSD");
    if has(&rsd_id) {
        let shat = sqrt_of(s.res.residual_variance);
        let (d, tol) = cert_distance(&shat, &rsd_id, &mut cc);
        let r = f(&d) / tol;
        let e = ratios.entry("CERT").or_insert(r);
        if r > *e {
            *e = r;
        }
        if !le(&d, &super::big_f64(tol, super::P)) {
            failures.push(format!("{rsd_id}: |s - cert| = {:e} above {tol:e}", f(&d)));
        }
    }

    let line = format!(
        "{:<44} {:<15} {:>3} {:>2} cond {:>10.3e} {}",
        id,
        format!("{:?}", s.res.status),
        s.res.rank,
        s.res.estimator_iterations,
        s.res.cond_estimate.to_f64(),
        ratios
            .iter()
            .map(|(k, v)| format!("{k} {v:.3e}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    (
        Measured {
            id,
            status_mismatch,
            line,
            ratios,
            failures,
            res_skipped,
        },
        s,
    )
}

/// The operations of the f64 solve of `p` counted by the counting backend, with the residuals and
/// the covariance requested (and the whitened residuals with `V`), as the -OPS rows say, and
/// whether its results (status, rank, `x̂`, the residuals, the whitened residuals, the covariance,
/// the condition estimates) equal the plain f64 run bit for bit.
pub fn count_operations(p: &LsqProblem) -> (u64, bool) {
    use super::counting::{Counted, take};
    let (a, b, w) = inputs::<f64>(p);
    let v = v_input::<f64>(p);
    let wrap = |v: &[f64]| v.iter().map(|&x| Counted(x)).collect::<Vec<_>>();
    let (ca, cb, cw) = (wrap(&a), wrap(&b), wrap(&w));
    let cv = v.as_deref().map(wrap);
    take();
    let counted = solve_with(
        &ca,
        p.m,
        p.n,
        &cb,
        p.weighted.then_some(cw.as_slice()),
        cv.as_deref(),
        &LsqOptions::default(),
    );
    let ops = take();
    let plain = solve_with(
        &a,
        p.m,
        p.n,
        &b,
        p.weighted.then_some(w.as_slice()),
        v.as_deref(),
        &LsqOptions::default(),
    );
    let same_vec = |c: &[Counted], f: &[f64]| {
        c.len() == f.len() && c.iter().zip(f).all(|(c, f)| c.0.to_bits() == f.to_bits())
    };
    let same = counted.res.status == plain.res.status
        && counted.res.rank == plain.res.rank
        && same_vec(&counted.x, &plain.x)
        && same_vec(&counted.residuals, &plain.residuals)
        && same_vec(&counted.whitened, &plain.whitened)
        && same_vec(&counted.covariance, &plain.covariance)
        && counted.res.cond_estimate.0.to_bits() == plain.res.cond_estimate.to_bits()
        && counted.res.cov_cond_estimate.0.to_bits() == plain.res.cov_cond_estimate.to_bits();
    (ops, same)
}

// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Test helpers of ferro-fidelity-ode: a minimal reader of the vector files `tests/vectors/*.toml`
//! (ADR-0003; the schema itself is validated by `tools/trace.py --check`), the exact measure
//! (astro-float) of the global error against the 45-digit references, the registered test problems
//! of `tools/vectors_gen/ode_problems.py` written for every backend, and a recording observer.
//! Adapted from ferro-fidelity-quad's `tests/common/mod.rs` (each crate's tests stand alone).

#![allow(
    clippy::type_complexity,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::panic,
    clippy::too_many_lines,
    unreachable_pub,
    dead_code,
    reason = "test helper: a missing or malformed vector is a test failure; each test binary uses \
              a subset of the helpers"
)]

use astro_float::{BigFloat, Consts, Radix, RoundingMode, Sign};
use ferro_fidelity_ode::{
    AcceptedStep, Direction, EventReport, EventSpec, Jacobian, Method, OdeResult, Options, Real,
    RhsStatus, StepObserver, System, Termination, Tolerance, integrate, workspace_len,
};
use std::path::PathBuf;

/// Oracle working precision (bits): far beyond the 106 of a double-double and the about 150 bits
/// of a 45-digit reference.
pub const P: usize = 384;
pub const RM: RoundingMode = RoundingMode::ToEven;

/// The workspace root.
pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every vector of `tests/vectors/ode.toml`, in file order, read once per test binary (the file
/// does not change while the tests run).
fn ode_vectors_cached() -> &'static [toml::Table] {
    static CACHE: std::sync::OnceLock<Vec<toml::Table>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let path = root().join("tests/vectors/ode.toml");
        let doc: toml::Table = toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        doc["vector"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_table().unwrap().clone())
            .collect()
    })
}

/// Every vector of `tests/vectors/ode.toml`, in file order.
pub fn ode_vectors() -> Vec<toml::Table> {
    ode_vectors_cached().to_vec()
}

/// The table of vector `id` of `tests/vectors/ode.toml`.
pub fn vector(id: &str) -> toml::Table {
    ode_vectors_cached()
        .iter()
        .find(|v| v["id"].as_str() == Some(id))
        .cloned()
        .unwrap_or_else(|| panic!("no vector {id} in tests/vectors/ode.toml"))
}

/// A row's `quantity` text.
pub fn quantity(id: &str) -> String {
    vector(id)["quantity"].as_str().unwrap().to_owned()
}

/// A numeric TOML value, or a decimal string that parses as a binary64 number.
fn number(x: &toml::Value) -> Option<f64> {
    x.as_float()
        .or_else(|| {
            x.as_integer()
                .and_then(|i| i32::try_from(i).ok())
                .map(f64::from)
        })
        .or_else(|| x.as_str()?.parse().ok())
}

/// One vector's value, tolerance and unit (numeric values only).
pub struct Bound {
    pub id: String,
    pub value: f64,
    pub abs: f64,
    pub rel: f64,
    pub unit: String,
}

impl Bound {
    /// Look up `id` in `tests/vectors/ode.toml`.
    pub fn load(id: &str) -> Self {
        let v = vector(id);
        let tol = v["tolerance"].as_table().unwrap();
        Self {
            id: id.to_owned(),
            value: number(&v["value"]).unwrap(),
            abs: tol.get("abs").and_then(number).unwrap_or(0.0),
            rel: tol.get("rel").and_then(number).unwrap_or(0.0),
            unit: v["unit"].as_str().unwrap().to_owned(),
        }
    }

    /// The allowed absolute deviation, `max(abs, rel·|value|)`.
    pub fn allowed(&self) -> f64 {
        self.abs.max(self.rel * self.value.abs())
    }

    /// True when `measured` is within the tolerance.
    pub fn holds(&self, measured: f64) -> bool {
        (measured - self.value).abs() <= self.allowed()
    }

    /// Assert that `measured` is within the tolerance.
    pub fn check(&self, measured: f64) {
        assert!(
            self.holds(measured),
            "{}: measured {measured} {}, expected {} within {}",
            self.id,
            self.unit,
            self.value,
            self.allowed()
        );
    }

    /// The value of an exact row, bit for bit (a defined constant).
    pub fn exact(&self) -> f64 {
        assert!(self.abs == 0.0 && self.rel == 0.0, "{}: not exact", self.id);
        self.value
    }

    /// The value as an exact count.
    pub fn count(&self) -> u32 {
        let n = self.exact();
        assert!(n >= 0.0 && n.fract() == 0.0, "{}: not a count", self.id);
        format!("{n}").parse().unwrap()
    }
}

/// The number written after the first occurrence of `key` in `text` (up to `,`, `)`, `;`, `:` or a
/// space), parsed as f64 (`NaN` and `inf` included).
pub fn number_after(text: &str, key: &str) -> f64 {
    let at = text
        .find(key)
        .unwrap_or_else(|| panic!("no `{key}` in `{text}`"));
    let rest = &text[at + key.len()..];
    let end = rest.find([',', ')', ';', ':', ' ']).unwrap_or(rest.len());
    rest[..end]
        .parse()
        .unwrap_or_else(|_| panic!("no number after `{key}` in `{text}`"))
}

/// The model's counts `(accepted, rejected, evaluations)` of a run as a row's notes state them
/// (`… accepted A, rejected R, evaluations E`); `None` when the notes do not give all three.
pub fn counts_in_notes(notes: &str) -> Option<(u32, u32, u32)> {
    let keys = [", accepted ", ", rejected ", ", evaluations "];
    if !keys.iter().all(|k| notes.contains(k)) {
        return None;
    }
    let count = |key: &str| -> u32 { format!("{}", number_after(notes, key)).parse().unwrap() };
    Some((count(keys[0]), count(keys[1]), count(keys[2])))
}

/// The notes of row `id` (empty when it has none).
pub fn notes(id: &str) -> String {
    vector(id)
        .get("notes")
        .and_then(|n| n.as_str())
        .unwrap_or_default()
        .to_owned()
}

/// The model's counts of row `id` (see [`counts_in_notes`]).
pub fn model_counts(id: &str) -> Option<(u32, u32, u32)> {
    counts_in_notes(&notes(id))
}

/// `None` when the run's counts equal the model's counts in `notes` (the notes of row `id`), else
/// a description of the difference. Fails closed: notes that give no counts are a difference, so
/// a reworded note cannot silently drop the check (review of PR #76).
pub fn counts_differ_in<R: Real>(id: &str, notes: &str, r: &OdeResult<R>) -> Option<String> {
    let got = (r.steps_accepted, r.steps_rejected, r.rhs_evaluations);
    let Some(want) = counts_in_notes(notes) else {
        return Some(format!(
            "{id}: the notes give no model counts (`accepted A, rejected R, evaluations E`), run \
             {got:?}"
        ));
    };
    (got != want).then(|| {
        format!("{id}: accepted/rejected/evaluations {got:?}, the model's (notes) {want:?}")
    })
}

/// [`counts_differ_in`] with the notes of row `id` as registered.
pub fn counts_differ<R: Real>(id: &str, r: &OdeResult<R>) -> Option<String> {
    counts_differ_in(id, &notes(id), r)
}

/// The tolerance `10^-NN` of a tag `TNN` in a row id (the f64 nearest, as the model's `1e-NN`).
pub fn tol_of_id(id: &str) -> f64 {
    let tag = id
        .split('-')
        .find(|p| p.len() == 3 && p.starts_with('T') && p[1..].chars().all(|c| c.is_ascii_digit()))
        .unwrap_or_else(|| panic!("no tolerance tag in {id}"));
    format!("1e-{}", &tag[1..]).parse().unwrap()
}

/// The method named in a row id.
pub fn method_of_id(id: &str) -> Method {
    if id.contains("-DOP853-") {
        Method::Dop853
    } else if id.contains("-DOPRI5-") {
        Method::Dopri5
    } else {
        panic!("no method in {id}")
    }
}

// --- exact measures ---------------------------------------------------------------------------

pub fn consts() -> Consts {
    Consts::new().unwrap()
}

/// A decimal string at precision `P`.
pub fn parse_dec(s: &str, cc: &mut Consts) -> BigFloat {
    let b = BigFloat::parse(s, Radix::Dec, P, RM, cc);
    assert!(!b.is_nan(), "unparsable reference {s}");
    b
}

/// The exact value of a finite binary64 at precision `P` (no subnormal occurs here).
pub fn big_f64(x: f64) -> BigFloat {
    assert!(x == 0.0 || x.abs() >= f64::MIN_POSITIVE, "subnormal {x}");
    BigFloat::from_f64(x, P)
}

/// The exact value of `hi + lo` of a finite backend value.
pub fn big<R: Real>(x: R) -> BigFloat {
    let (h, l) = x.to_parts();
    assert!(h.is_finite() && l.is_finite(), "non-finite {x:?}");
    big_f64(h).add(&big_f64(l), P, RM)
}

/// Nearest-ish `f64` of a `BigFloat` (for comparisons with bounds).
pub fn to_f64(b: &BigFloat) -> f64 {
    if b.is_zero() {
        return 0.0;
    }
    if b.is_inf() {
        return if b.is_negative() {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let Some((m, _, s, e, _)) = b.as_raw_parts() else {
        return f64::NAN;
    };
    let top = *m.last().unwrap();
    let hi32 = f64::from(u32::try_from(top >> 32).unwrap());
    let lo32 = f64::from(u32::try_from(top & 0xffff_ffff).unwrap());
    let frac = hi32.mul_add(2.0_f64.powi(32), lo32) * 2.0_f64.powi(-64); // lint: allow-literal(2^32 and 2^64, word-size constants)
    let v = frac * 2.0_f64.powi(e);
    if s == Sign::Neg { -v } else { v }
}

/// The references `ODE-REF-<P>-Y<i>` of problem `pid` (45-digit decimals).
pub fn references(pid: &str, n: usize, cc: &mut Consts) -> Vec<BigFloat> {
    (0..n)
        .map(|i| {
            let v = vector(&format!("ODE-REF-{pid}-Y{i}"));
            parse_dec(v["value"].as_str().unwrap(), cc)
        })
        .collect()
}

/// The error measure of the vector file: `max_i |y_i − ref_i| / max(1, |ref_i|)`, exactly.
pub fn global_error<R: Real>(y: &[R], refs: &[BigFloat]) -> f64 {
    let one = BigFloat::from_f64(1.0, P);
    y.iter()
        .zip(refs)
        .map(|(&v, r)| {
            let d = big(v).sub(r, P, RM).abs();
            let s = if r.abs().cmp(&one).unwrap_or(0) > 0 {
                r.abs()
            } else {
                one.clone()
            };
            to_f64(&d.div(&s, P, RM))
        })
        .fold(0.0, f64::max)
}

// --- problems ---------------------------------------------------------------------------------

/// A registered test problem (tools/vectors_gen/ode_problems.py): every input a binary64 value.
#[derive(Clone, Copy)]
pub struct Problem {
    pub pid: &'static str,
    pub n: usize,
    /// The end of the span `[0, t_end]`.
    pub t_end: i32,
    /// `y0` as numerator/denominator pairs (exact binary64 values).
    pub y0: &'static [(i32, i32)],
}

/// The eight problems of the accuracy rows.
pub const PROBLEMS: [Problem; 8] = [
    Problem {
        pid: "HO",
        n: 2,
        t_end: 10,
        y0: &[(1, 1), (0, 1)],
    },
    Problem {
        pid: "LIN3",
        n: 3,
        t_end: 5,
        y0: &[(1, 1), (0, 1), (1, 1)],
    },
    Problem {
        pid: "SQR",
        n: 1,
        t_end: 4,
        y0: &[(1, 1)],
    },
    Problem {
        pid: "ECOS",
        n: 1,
        t_end: 10,
        y0: &[(1, 1)],
    },
    Problem {
        pid: "LOGI",
        n: 1,
        t_end: 10,
        y0: &[(1, 2)],
    },
    Problem {
        pid: "LORENZ",
        n: 3,
        t_end: 1,
        y0: &[(-8, 1), (8, 1), (27, 1)],
    },
    Problem {
        pid: "BRUSSEL",
        n: 2,
        t_end: 10,
        y0: &[(3, 2), (3, 1)],
    },
    Problem {
        pid: "RIGID",
        n: 3,
        t_end: 10,
        y0: &[(1, 1), (0, 1), (7, 8)],
    },
];

pub fn problem(pid: &str) -> Problem {
    *PROBLEMS.iter().find(|p| p.pid == pid).unwrap()
}

fn int<R: Real>(k: i32) -> R {
    R::from_i32(k)
}

fn frac<R: Real>(a: i32, b: i32) -> R {
    R::from_i32(a) / R::from_i32(b)
}

impl Problem {
    pub fn y0<R: Real>(&self) -> Vec<R> {
        self.y0.iter().map(|&(a, b)| frac(a, b)).collect()
    }

    /// `f(t, y)`, written as `tools/vectors_gen/ode_problems.py` writes it.
    pub fn rhs<R: Real>(&self, t: R, y: &[R], dy: &mut [R]) {
        match self.pid {
            "HO" => {
                // omega = 1
                let w = R::ONE;
                dy[0] = y[1];
                dy[1] = -w * w * y[0];
            }
            "LIN3" => {
                let a: [[R; 3]; 3] = [
                    [frac(-1, 2), int(2), int(1)],
                    [int(-2), frac(-1, 2), frac(3, 4)],
                    [R::ZERO, R::ZERO, frac(-1, 4)],
                ];
                for (d, row) in dy.iter_mut().zip(a) {
                    let mut s = R::ZERO;
                    for (c, &v) in row.iter().zip(y) {
                        s += *c * v;
                    }
                    *d = s;
                }
            }
            "SQR" => dy[0] = int::<R>(-2) * t * y[0] * y[0],
            "ECOS" => dy[0] = y[0] * Real::cos(t),
            "LOGI" => dy[0] = y[0] * (R::ONE - y[0]),
            "LORENZ" => {
                let (s, r) = (int::<R>(10), int::<R>(28));
                // beta = 8/3 rounded to binary64 (the problem integrated in every precision)
                let b = R::from_f64(8.0 / 3.0);
                dy[0] = s * (y[1] - y[0]);
                dy[1] = y[0] * (r - y[2]) - y[1];
                dy[2] = y[0] * y[1] - b * y[2];
            }
            "BRUSSEL" => {
                dy[0] = R::ONE + y[0] * y[0] * y[1] - int::<R>(4) * y[0];
                dy[1] = int::<R>(3) * y[0] - y[0] * y[0] * y[1];
            }
            "RIGID" => {
                let (i1, i2, i3) = (frac::<R>(1, 2), int::<R>(2), int::<R>(3));
                dy[0] = (i2 - i3) / i1 * y[1] * y[2];
                dy[1] = (i3 - i1) / i2 * y[2] * y[0];
                dy[2] = (i1 - i2) / i3 * y[0] * y[1];
            }
            other => panic!("unknown problem {other}"),
        }
    }

    /// Check that the span `[0, t_end]` here is the one a row's text states.
    pub fn check_span(&self, id: &str) {
        let q = quantity(id);
        assert!(
            q.contains(&format!("over [0, {}]", self.t_end)),
            "{id}: span of {} not in `{q}`",
            self.pid
        );
    }
}

/// A [`System`] from a problem, counting evaluations.
pub struct Sys {
    pub p: Problem,
    pub evals: u32,
}

impl<R: Real> System<R> for Sys {
    fn dim(&self) -> usize {
        self.p.n
    }
    fn rhs(&mut self, t: R, y: &[R], dy: &mut [R]) -> RhsStatus {
        self.evals += 1;
        self.p.rhs(t, y, dy);
        RhsStatus::Ok
    }
}

// --- runs -------------------------------------------------------------------------------------

/// One attempted step as an observer saw it.
#[derive(Debug, Clone, Copy)]
pub struct Seen {
    pub t: f64,
    pub h: f64,
    pub err: f64,
    pub accepted: bool,
    /// The end of an accepted step as `(hi, lo)` (the start for a rejected one).
    pub end: (f64, f64),
}

/// Records every attempted step.
#[derive(Default)]
pub struct Recorder {
    pub steps: Vec<Seen>,
}

impl<R: Real> StepObserver<R> for Recorder {
    fn accepted(&mut self, s: &AcceptedStep<'_, R>) {
        self.steps.push(Seen {
            t: s.t_start.to_f64(),
            h: s.h.to_f64(),
            err: s.error_norm,
            accepted: true,
            end: s.t.to_parts(),
        });
    }
    fn rejected(&mut self, t: R, h: R, err: f64) {
        self.steps.push(Seen {
            t: t.to_f64(),
            h: h.to_f64(),
            err,
            accepted: false,
            end: t.to_parts(),
        });
    }
}

/// A run of `sys` from `t0` to `t_end`: the result, the final state and the recorded steps.
pub fn run_system<R: Real, S: System<R>>(
    sys: &mut S,
    t0: R,
    y0: &[R],
    t_end: R,
    opts: &Options<'_, R>,
) -> (OdeResult<R>, Vec<R>, Vec<Seen>) {
    let mut y = y0.to_vec();
    let mut ws = vec![R::ZERO; workspace_len(opts.method, sys.dim())];
    let mut rec = Recorder::default();
    let r = integrate(sys, t0, &mut y, t_end, opts, &mut ws, &mut rec);
    (r, y, rec.steps)
}

/// A run of problem `p` over its span with `method` and `rtol = atol = tol`.
pub fn run_problem<R: Real>(
    p: Problem,
    method: Method,
    tol: f64,
) -> (OdeResult<R>, Vec<R>, Vec<Seen>) {
    let t = R::from_f64(tol);
    let opts = Options::new(method, Tolerance::scalar(t, t));
    let mut sys = Sys { p, evals: 0 };
    let out = run_system(&mut sys, R::ZERO, &p.y0(), int(p.t_end), &opts);
    assert_eq!(
        out.0.rhs_evaluations, sys.evals,
        "{} evaluation count",
        p.pid
    );
    out
}

/// True when a run reached `t_end` exactly.
pub fn reached<R: Real>(r: &OdeResult<R>, t_end: R) -> bool {
    r.termination == Termination::Reached && r.t == t_end
}

/// Least-squares slope of `log(err)` against `log(tol)` (the model's `proportionality_slope`).
pub fn slope(errors: &[f64], tols: &[f64]) -> f64 {
    let xs: Vec<f64> = tols.iter().map(|t| t.ln()).collect();
    let ys: Vec<f64> = errors.iter().map(|e| e.ln()).collect();
    let k = f64::from(u32::try_from(xs.len()).unwrap());
    let mx = xs.iter().sum::<f64>() / k;
    let my = ys.iter().sum::<f64>() / k;
    let num: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    let den: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
    num / den
}

// --- Jacobians (tools/vectors_gen/ode_problems.py) ---------------------------------------------

impl Problem {
    /// The number of parameters of the registered `∂f/∂p` (HO: `ω`; the others none).
    pub fn n_params(&self) -> usize {
        usize::from(self.pid == "HO")
    }

    /// `∂f/∂y` (row-major), written as `ode_problems.py` writes it.
    pub fn jac<R: Real>(&self, t: R, y: &[R], j: &mut [R]) {
        let z = R::ZERO;
        let rows: Vec<R> = match self.pid {
            "HO" => {
                let w = R::ONE;
                vec![z, R::ONE, -w * w, z]
            }
            "LIN3" => vec![
                frac(-1, 2),
                int(2),
                int(1),
                int(-2),
                frac(-1, 2),
                frac(3, 4),
                z,
                z,
                frac(-1, 4),
            ],
            "SQR" => vec![int::<R>(-4) * t * y[0]],
            "ECOS" => vec![Real::cos(t)],
            "LOGI" => vec![R::ONE - R::TWO * y[0]],
            "BRUSSEL" => vec![
                R::TWO * y[0] * y[1] - int::<R>(4),
                y[0] * y[0],
                int::<R>(3) - R::TWO * y[0] * y[1],
                -y[0] * y[0],
            ],
            other => panic!("no Jacobian written for {other}"),
        };
        j.copy_from_slice(&rows);
    }

    /// `∂f/∂p` (`n × n_params`, row-major): HO's `∂f/∂ω = (0, −2ω y₀)`.
    pub fn dfdp<R: Real>(&self, y: &[R], out: &mut [R]) {
        if self.pid == "HO" {
            let w = R::ONE;
            out[0] = R::ZERO;
            out[1] = -R::TWO * w * y[0];
        }
    }
}

/// A [`Jacobian`] system from a problem, counting evaluations of `f` and of the Jacobian.
pub struct JacSys {
    pub p: Problem,
    pub evals: u32,
    pub jac_evals: u32,
}

impl JacSys {
    pub fn new(pid: &str) -> Self {
        Self {
            p: problem(pid),
            evals: 0,
            jac_evals: 0,
        }
    }
}

impl<R: Real> System<R> for JacSys {
    fn dim(&self) -> usize {
        self.p.n
    }
    fn rhs(&mut self, t: R, y: &[R], dy: &mut [R]) -> RhsStatus {
        self.evals += 1;
        self.p.rhs(t, y, dy);
        RhsStatus::Ok
    }
}

impl<R: Real> Jacobian<R> for JacSys {
    fn n_params(&self) -> usize {
        self.p.n_params()
    }
    fn jac(&mut self, t: R, y: &[R], dfdy: &mut [R], dfdp: &mut [R]) -> RhsStatus {
        self.jac_evals += 1;
        self.p.jac(t, y, dfdy);
        self.p.dfdp(y, dfdp);
        RhsStatus::Ok
    }
}

/// `Φ(t0) = I` and `S(t0) = 0` for dimension `n` and `p` parameters.
pub fn identity_sens<R: Real>(n: usize, p: usize) -> Vec<R> {
    let mut v = vec![R::ZERO; n * n + n * p];
    for i in 0..n {
        v[i * n + i] = R::ONE;
    }
    v
}

// --- events -----------------------------------------------------------------------------------

/// A switching function of the registered event problems.
#[derive(Clone, Copy, Debug)]
pub enum G {
    /// `g = y₀ − c`.
    Level(f64),
    /// `g = t − c` (exactly 0 at `t = c`, whatever the interpolant's rounding).
    Time(f64),
    /// `g = (t − c)² − d²` with `c = num/den` rounded to the backend.
    EvenRoots { num: i32, den: i32, d: f64 },
    /// `g = t − c`, but NaN for `lo < t < hi`.
    TimeNanOn { c: f64, lo: f64, hi: f64 },
}

impl G {
    /// The value of `g` at `(t, y)`.
    pub fn at<R: Real>(self, t: R, y: &[R]) -> R {
        match self {
            G::Level(c) => y[0] - R::from_f64(c),
            G::Time(c) => t - R::from_f64(c),
            G::EvenRoots { num, den, d } => {
                let c = R::from_i32(num) / R::from_i32(den);
                let d = R::from_f64(d);
                (t - c) * (t - c) - d * d
            }
            G::TimeNanOn { c, lo, hi } => {
                if t > R::from_f64(lo) && t < R::from_f64(hi) {
                    R::from_f64(f64::NAN)
                } else {
                    t - R::from_f64(c)
                }
            }
        }
    }
}

/// One entry of an [`EventObserver`]'s shared log, in the order the callbacks came.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Call {
    /// `accepted`, with the step's end.
    Accepted((f64, f64)),
    /// `output`, with the output index.
    Output(usize),
    /// `event`, with the event index.
    Event(usize),
}

/// One event of an [`EventObserver`].
#[derive(Clone, Copy, Debug)]
pub struct Ev {
    pub g: G,
    pub direction: Direction,
    pub terminal: bool,
    pub time_tol: Option<f64>,
}

/// A reported event: index, time as `(hi, lo)`, direction, terminal flag, and the state.
#[derive(Clone, Debug)]
pub struct Seen2 {
    pub index: usize,
    pub t: (f64, f64),
    pub direction: Direction,
    pub terminal: bool,
    pub y: Vec<(f64, f64)>,
    pub sens: Vec<(f64, f64)>,
}

/// An observer with events and output times that records the reports, the outputs and the steps.
pub struct EventObserver<R> {
    pub events: Vec<Ev>,
    pub reports: Vec<Seen2>,
    pub times: Vec<R>,
    pub outputs: Vec<(usize, (f64, f64), Vec<(f64, f64)>)>,
    pub steps: Recorder,
    /// Every `accepted`, `output` and `event` call, in order.
    pub log: Vec<Call>,
}

impl<R: Real> EventObserver<R> {
    pub fn new(events: Vec<Ev>) -> Self {
        Self {
            events,
            reports: Vec::new(),
            times: Vec::new(),
            outputs: Vec::new(),
            steps: Recorder::default(),
            log: Vec::new(),
        }
    }
}

impl<R: Real> StepObserver<R> for EventObserver<R> {
    fn accepted(&mut self, s: &AcceptedStep<'_, R>) {
        self.log.push(Call::Accepted(s.t.to_parts()));
        self.steps.accepted(s);
    }
    fn rejected(&mut self, t: R, h: R, err: f64) {
        StepObserver::<R>::rejected(&mut self.steps, t, h, err);
    }
    fn event_count(&self) -> usize {
        self.events.len()
    }
    fn event_spec(&self, i: usize) -> EventSpec<R> {
        let e = self.events[i];
        EventSpec {
            direction: e.direction,
            terminal: e.terminal,
            time_tol: e.time_tol.map(R::from_f64),
        }
    }
    fn g(&mut self, i: usize, t: R, y: &[R]) -> R {
        self.events[i].g.at(t, y)
    }
    fn event(&mut self, r: &EventReport<'_, R>) {
        self.log.push(Call::Event(r.index));
        self.reports.push(Seen2 {
            index: r.index,
            t: r.t.to_parts(),
            direction: r.direction,
            terminal: r.terminal,
            y: r.y.iter().map(|v| v.to_parts()).collect(),
            sens: r.sens.iter().map(|v| v.to_parts()).collect(),
        });
    }
    fn output_times(&self) -> &[R] {
        &self.times
    }
    fn output(&mut self, i: usize, t: R, y: &[R], _sens: &[R]) {
        self.log.push(Call::Output(i));
        self.outputs
            .push((i, t.to_parts(), y.iter().map(|v| v.to_parts()).collect()));
    }
}

/// The parts of every value of a slice (bitwise comparison of states).
pub fn parts<R: Real>(v: &[R]) -> Vec<(f64, f64)> {
    v.iter().map(|x| x.to_parts()).collect()
}

/// Assert that a `-MISMATCHES` row's count is the registered one, listing the misses.
pub fn check_mismatches(id: &str, misses: &[String]) {
    let want = Bound::load(id).count();
    for m in misses {
        println!("{id}: {m}");
    }
    assert_eq!(
        u32::try_from(misses.len()).unwrap(),
        want,
        "{id}: {}",
        misses.join("; ")
    );
}

/// The model's step count `Steps: N` in a row's notes; fails closed when the notes give none.
pub fn steps_in_notes(id: &str) -> u32 {
    let n = notes(id);
    assert!(
        n.contains("Steps: "),
        "{id}: the notes give no model step count"
    );
    format!("{}", number_after(&n, "Steps: ").trunc())
        .parse()
        .unwrap()
}

/// The exact binary64 value `a/b` of a dyadic hand value (`3/8`), for hand-value tests.
pub fn q(a: i32, b: i32) -> f64 {
    f64::from(a) / f64::from(b)
}

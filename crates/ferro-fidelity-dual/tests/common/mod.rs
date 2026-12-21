// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Test helpers of ferro-fidelity-dual: a minimal reader of `tests/vectors/dual.toml` (ADR-0003;
//! the schema itself is validated by `tools/trace.py --check`) and of the golden tables
//! `tests/vectors/golden/dual_*.csv`, a parser of their binary64 hex numbers, the operations of
//! the tables applied to any `Real` (the plain backend and duals alike), the registered composition
//! functions, and the exact error measures (astro-float). Adapted from ferro-fidelity-ode's
//! `tests/common/mod.rs` (each crate's tests stand alone).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    unreachable_pub,
    dead_code,
    reason = "test helper: a missing or malformed vector is a test failure; each test binary uses \
              a subset of the helpers"
)]

use astro_float::{BigFloat, Consts, Radix, RoundingMode, Sign};
use ferro_fidelity_dual::{DoubleDouble, Dual, Real};
use std::path::PathBuf;

/// Oracle working precision (bits): far beyond the 106 of a double-double and the about 133 bits
/// of a 40-digit golden derivative.
pub const P: usize = 384;
pub const RM: RoundingMode = RoundingMode::ToEven;

/// The workspace root.
pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

// --- vectors ----------------------------------------------------------------------------------

fn vectors_cached() -> &'static [toml::Table] {
    static CACHE: std::sync::OnceLock<Vec<toml::Table>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| read_vectors("tests/vectors/dual.toml"))
}

/// Every vector of a vector file, in file order.
pub fn read_vectors(rel: &str) -> Vec<toml::Table> {
    let path = root().join(rel);
    let doc: toml::Table = toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    doc["vector"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_table().unwrap().clone())
        .collect()
}

/// Every vector of `tests/vectors/dual.toml`, in file order.
pub fn vectors() -> &'static [toml::Table] {
    vectors_cached()
}

/// The table of vector `id` of `tests/vectors/dual.toml`.
pub fn vector(id: &str) -> toml::Table {
    vectors_cached()
        .iter()
        .find(|v| v["id"].as_str() == Some(id))
        .cloned()
        .unwrap_or_else(|| panic!("no vector {id} in tests/vectors/dual.toml"))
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
    /// Look up `id` in `tests/vectors/dual.toml`.
    pub fn load(id: &str) -> Self {
        Self::from_table(id, &vector(id))
    }

    /// Look up `id` in another vector file (`rel` from the workspace root).
    pub fn load_from(rel: &str, id: &str) -> Self {
        let v = read_vectors(rel)
            .into_iter()
            .find(|v| v["id"].as_str() == Some(id))
            .unwrap_or_else(|| panic!("no vector {id} in {rel}"));
        Self::from_table(id, &v)
    }

    fn from_table(id: &str, v: &toml::Table) -> Self {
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

    /// The value of an exact row.
    pub fn exact(&self) -> f64 {
        assert!(self.abs == 0.0 && self.rel == 0.0, "{}: not exact", self.id);
        self.value
    }

    /// The value as an exact count.
    pub fn count(&self) -> u64 {
        let n = self.exact();
        assert!(n >= 0.0 && n.fract() == 0.0, "{}: not a count", self.id);
        format!("{n}").parse().unwrap()
    }
}

/// The text of field `key` of row `id`.
pub fn text(id: &str, key: &str) -> String {
    vector(id)[key].as_str().unwrap().to_owned()
}

// --- numbers ----------------------------------------------------------------------------------

/// `2^e` for any `e` in the binary64 range, as a product of exact powers (no intermediate
/// rounding: the final product is a power of two, subnormal included).
pub fn pow2(e: i32) -> f64 {
    let mut v = 1.0_f64;
    let mut e = e;
    while e > 1000 {
        v *= 2.0_f64.powi(1000);
        e -= 1000;
    }
    while e < -1000 {
        v *= 2.0_f64.powi(-1000);
        e += 1000;
    }
    v * 2.0_f64.powi(e)
}

/// A binary64 number in the tables' forms: `[-]0x<h>.<hhh>p<±e>`, `nan`, `inf`, `-inf`, or a
/// decimal.
pub fn parse_f64(s: &str) -> f64 {
    let s = s.trim();
    match s {
        "nan" => return f64::NAN,
        "inf" => return f64::INFINITY,
        "-inf" => return f64::NEG_INFINITY,
        _ => {}
    }
    let (neg, body) = s.strip_prefix('-').map_or((false, s), |b| (true, b));
    let Some(hex) = body.strip_prefix("0x") else {
        return s.parse().unwrap_or_else(|_| panic!("not a number: {s}"));
    };
    let (mant, exp) = hex.split_once('p').unwrap();
    let (int, frac) = mant.split_once('.').unwrap_or((mant, ""));
    let digits = format!("{int}{frac}");
    let m = u64::from_str_radix(&digits, 16).unwrap();
    let shift = i32::try_from(4 * frac.len()).unwrap();
    let e: i32 = exp.parse().unwrap();
    assert!(m < (1_u64 << 53), "more than 53 bits: {s}");
    #[allow(clippy::cast_precision_loss, reason = "m < 2^53: exact")]
    let v = (m as f64) * pow2(e - shift);
    if neg { -v } else { v }
}

/// A value of backend `R` in the tables' forms: one binary64 (`f64`) or `hi:lo`.
pub fn parse_r<R: Real>(s: &str) -> R {
    match s.split_once(':') {
        Some((h, l)) => R::from_parts(parse_f64(h), parse_f64(l)),
        None => R::from_f64(parse_f64(s)),
    }
}

/// The bits of a value of backend `R` (both words), NaN as NaN-ness only.
pub fn bits<R: Real>(x: R) -> Option<(u64, u64)> {
    if x.is_nan() {
        return None;
    }
    let (h, l) = x.to_parts();
    Some((h.to_bits(), l.to_bits()))
}

/// The backend's unit of the error measures: 2^-53 (f64) or 2^-106 (double-double).
pub fn unit_bits(backend: &str) -> i32 {
    match backend {
        "F64" => 53,
        "DD" => 106,
        _ => panic!("backend {backend}"),
    }
}

// --- exact measures ---------------------------------------------------------------------------

pub fn consts() -> Consts {
    Consts::new().unwrap()
}

/// A decimal string at precision `P`.
pub fn parse_dec(s: &str, cc: &mut Consts) -> BigFloat {
    let b = BigFloat::parse(s, Radix::Dec, P, RM, cc);
    assert!(!b.is_nan(), "unparsable decimal {s}");
    b
}

/// The exact value of a finite binary64 (subnormals scaled exactly).
pub fn big_f64(x: f64) -> BigFloat {
    assert!(x.is_finite(), "non-finite {x}");
    if x != 0.0 && x.abs() < f64::MIN_POSITIVE {
        let scale = BigFloat::from_f64(pow2(64), P);
        return BigFloat::from_f64(x * pow2(64), P).div(&scale, P, RM);
    }
    BigFloat::from_f64(x, P)
}

/// The exact value of `hi + lo` of a finite backend value.
pub fn big<R: Real>(x: R) -> BigFloat {
    let (h, l) = x.to_parts();
    big_f64(h).add(&big_f64(l), P, RM)
}

/// The binary64 nearest to `b` (ties to even), for finite normal magnitudes.
pub fn nearest_f64(b: &BigFloat) -> f64 {
    if b.is_zero() {
        return 0.0;
    }
    let mut r = b.clone();
    r.set_precision(53, RM).unwrap();
    let Some((m, _, s, e, _)) = r.as_raw_parts() else {
        return f64::NAN;
    };
    let top = *m.last().unwrap();
    let hi32 = f64::from(u32::try_from(top >> 32).unwrap());
    let lo32 = f64::from(u32::try_from(top & 0xffff_ffff).unwrap());
    let frac = hi32.mul_add(pow2(32), lo32) * pow2(-64);
    let v = frac * pow2(e);
    if s == Sign::Neg { -v } else { v }
}

/// A backend value nearest to `b`: one binary64 for f64, `(hi, lo)` each rounded for the
/// double-double.
pub fn round_to<R: Real>(b: &BigFloat) -> R {
    let hi = nearest_f64(b);
    if R::NAME == "f64" {
        return R::from_f64(hi);
    }
    let lo = nearest_f64(&b.sub(&big_f64(hi), P, RM));
    R::from_parts(hi, lo)
}

/// The significant digits of the golden tables' decimals, as their header states (`… N
/// significant digits`).
pub fn golden_digits(table_name: &str) -> i32 {
    let line = table_comments(table_name)
        .into_iter()
        .find(|l| l.contains("significant digits"))
        .unwrap();
    let before = line.split(" significant digits").next().unwrap();
    before.rsplit(' ').next().unwrap().parse().unwrap()
}

/// The decimal exponent of the leading digit of a decimal string (`0.00123` → −3, `45.6` → 1).
fn decimal_exponent(s: &str) -> Option<i32> {
    let s = s.trim().trim_start_matches('-');
    let (mant, exp) = s.split_once(['e', 'E']).unwrap_or((s, "0"));
    let exp: i32 = exp.parse().unwrap();
    let (int, frac) = mant.split_once('.').unwrap_or((mant, ""));
    let int = int.trim_start_matches('0');
    if !int.is_empty() {
        return Some(i32::try_from(int.len()).unwrap() - 1 + exp);
    }
    let zeros = frac.len() - frac.trim_start_matches('0').len();
    if zeros == frac.len() {
        return None; // zero
    }
    Some(-(i32::try_from(zeros).unwrap() + 1) + exp)
}

/// Half a unit in the last place of a decimal printed to `digits` significant digits: the
/// resolution of a golden value (0 for a zero).
pub fn half_unit(s: &str, digits: i32, cc: &mut Consts) -> BigFloat {
    match decimal_exponent(s) {
        None => BigFloat::from_f64(0.0, P),
        Some(e) => parse_dec(&format!("5e{}", e - digits), cc),
    }
}

/// `max(0, |computed − exact| − resolution) / (unit · weight)` with `unit = 2^-unit_bits`, the
/// resolution being the golden decimal's own rounding (half a unit in its last significant
/// digit); a weight of 0 gives 0 for a result within the resolution and +∞ otherwise; a
/// non-finite computed value gives +∞.
pub fn norm_err<R: Real>(
    computed: R,
    exact: &BigFloat,
    resolution: &BigFloat,
    weight: &BigFloat,
    unit_bits: i32,
) -> f64 {
    if !computed.is_finite() {
        return f64::INFINITY;
    }
    let d = big(computed).sub(exact, P, RM).abs().sub(resolution, P, RM);
    if d.is_negative() || d.is_zero() {
        return 0.0;
    }
    if weight.is_zero() {
        return f64::INFINITY;
    }
    let unit = big_f64(pow2(-unit_bits));
    let e = d.div(&unit.mul(weight, P, RM), P, RM);
    to_f64(&e)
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
    if e > 1000 {
        return if s == Sign::Neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if e < -1000 {
        return 0.0;
    }
    let top = *m.last().unwrap();
    let hi32 = f64::from(u32::try_from(top >> 32).unwrap());
    let lo32 = f64::from(u32::try_from(top & 0xffff_ffff).unwrap());
    let frac = hi32.mul_add(pow2(32), lo32) * pow2(-64);
    let v = frac * pow2(e);
    if s == Sign::Neg { -v } else { v }
}

// --- operations of the tables -----------------------------------------------------------------

/// The extra parameter of an operation: `scale`'s binary64 factor or `powi`'s exponent.
#[derive(Clone, Copy, Debug)]
pub enum Param {
    None,
    Scale(f64),
    Powi(i32),
}

/// Parse a table's `param` field for operation `op`.
pub fn parse_param(op: &str, s: &str) -> Param {
    match op {
        "scale" => Param::Scale(parse_f64(s)),
        "powi" => Param::Powi(s.trim().parse().unwrap()),
        _ => Param::None,
    }
}

/// The number of arguments of a table operation.
pub fn arity(op: &str) -> usize {
    match op {
        "add" | "sub" | "mul" | "div" | "max" | "min" | "hypot" | "atan2" | "powf"
        | "rem_euclid" => 2,
        "mul_add" => 3,
        _ => 1,
    }
}

/// Operation `op` of the golden tables (`tools/vectors_gen/dual_model.py` `RULES`) on any `Real`,
/// with the arguments in the tables' order (`atan2`: (y, x), `mul_add`: (x, a, b)).
pub fn apply<T: Real>(op: &str, a: &[T], p: Param) -> T {
    match op {
        "add" => a[0] + a[1],
        "sub" => a[0] - a[1],
        "mul" => a[0] * a[1],
        "div" => a[0] / a[1],
        "max" => a[0].max(a[1]),
        "min" => a[0].min(a[1]),
        "mul_add" => a[0].mul_add(a[1], a[2]),
        "neg" => -a[0],
        "recip" => a[0].recip(),
        "scale" => match p {
            Param::Scale(k) => a[0].scale(k),
            _ => panic!("scale without k"),
        },
        "abs" => a[0].abs(),
        "sqrt" => a[0].sqrt(),
        "cbrt" => a[0].cbrt(),
        "hypot" => a[0].hypot(a[1]),
        "exp" => a[0].exp(),
        "exp_m1" => a[0].exp_m1(),
        "exp2" => a[0].exp2(),
        "ln" => a[0].ln(),
        "log2" => a[0].log2(),
        "log10" => a[0].log10(),
        "ln_1p" => a[0].ln_1p(),
        "powf" => a[0].powf(a[1]),
        "powi" => match p {
            Param::Powi(n) => a[0].powi(n),
            _ => panic!("powi without n"),
        },
        "sin" => a[0].sin(),
        "cos" => a[0].cos(),
        "sin_cos.sin" => a[0].sin_cos().0,
        "sin_cos.cos" => a[0].sin_cos().1,
        "tan" => a[0].tan(),
        "asin" => a[0].asin(),
        "acos" => a[0].acos(),
        "atan" => a[0].atan(),
        "atanh" => a[0].atanh(),
        "atan2" => a[0].atan2(a[1]),
        "sinh" => a[0].sinh(),
        "cosh" => a[0].cosh(),
        "tanh" => a[0].tanh(),
        "asinh" => a[0].asinh(),
        "acosh" => a[0].acosh(),
        "floor" => a[0].floor(),
        "round" => a[0].round(),
        "rem_euclid" => a[0].rem_euclid(a[1]),
        _ => panic!("unknown operation {op}"),
    }
}

// --- golden tables ----------------------------------------------------------------------------

/// The data lines of a golden table (comments and the header skipped), split into fields.
pub fn table(name: &str) -> Vec<Vec<String>> {
    let path = root().join("tests/vectors/golden").join(name);
    let text = std::fs::read_to_string(&path).unwrap();
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .skip(1)
        .map(|l| l.split(',').map(str::to_owned).collect())
        .collect()
}

/// The comment lines of a golden table.
pub fn table_comments(name: &str) -> Vec<String> {
    let path = root().join("tests/vectors/golden").join(name);
    std::fs::read_to_string(&path)
        .unwrap()
        .lines()
        .filter(|l| l.starts_with('#'))
        .map(str::to_owned)
        .collect()
}

/// One row of `dual_derivatives.csv`.
#[derive(Clone, Debug)]
pub struct DerivRow {
    pub op: String,
    pub backend: String,
    pub case: usize,
    pub component: usize,
    pub args: Vec<String>,
    pub param: Param,
    pub dirs: Vec<String>,
    pub exact: String,
    pub weight: String,
}

/// Every row of `tests/vectors/golden/dual_derivatives.csv`.
pub fn deriv_rows() -> Vec<DerivRow> {
    table("dual_derivatives.csv")
        .into_iter()
        .map(|f| {
            assert_eq!(f.len(), 9, "malformed row {f:?}");
            let op = f[0].clone();
            DerivRow {
                param: parse_param(&op, &f[5]),
                op,
                backend: f[1].clone(),
                case: f[2].parse().unwrap(),
                component: f[3].parse().unwrap(),
                args: f[4].split(';').map(str::to_owned).collect(),
                dirs: f[6].split(';').map(str::to_owned).collect(),
                exact: f[7].clone(),
                weight: f[8].clone(),
            }
        })
        .collect()
}

/// The derivative component that a row's operation gives on `Dual<R, 1>` inputs seeded with the
/// row's directions, and the value part.
pub fn eval_row<R: Real>(row: &DerivRow) -> (R, R) {
    let args: Vec<Dual<R, 1>> = row
        .args
        .iter()
        .zip(&row.dirs)
        .map(|(a, d)| Dual::new(parse_r::<R>(a), [parse_r::<R>(d)]))
        .collect();
    let r = apply(&row.op, &args, row.param);
    (r.value(), r.derivative()[0])
}

/// The id piece of a table operation (`sin_cos.sin` → `SIN-COS-SIN`, `exp_m1` → `EXP-M1`).
pub fn op_id(op: &str) -> String {
    op.to_uppercase().replace(['.', '_'], "-")
}

// --- composition functions --------------------------------------------------------------------

/// The registered composition functions (`tools/vectors_gen/dual_compose.py`), operation for
/// operation; `mu` of AREN is read from the table's header.
pub fn compose<T: Real>(fid: &str, x: &[T]) -> Vec<T> {
    let c = |n: i32| T::from_i32(n);
    match fid {
        "RAT" => {
            let xx = x[0] * x[0];
            let num = (xx * x[1] - c(3) * x[0]) + c(1);
            let den = (c(1) + xx) + x[1] * x[1];
            vec![num / den]
        }
        "TRANS" => {
            let e = x[0].sin().exp();
            let a = x[1].atan2(x[0]);
            let s = (c(1) + x[1] * x[1]).sqrt();
            vec![(e * a) * s]
        }
        "ISQ" => {
            let s = (x[0] * x[0] + x[1] * x[1]) + x[2] * x[2];
            let n3 = s * s.sqrt();
            x.iter().map(|&ri| -(ri / n3)).collect()
        }
        "AREN" => {
            let (mu_v, mup_v) = aren_mu();
            let (xv, y, vx, vy) = (x[0], x[1], x[2], x[3]);
            let (mu, mup) = (T::from_f64(mu_v), T::from_f64(mup_v));
            let a1 = xv + mu;
            let a2 = xv - mup;
            let yy = y * y;
            let s1 = a1 * a1 + yy;
            let s2 = a2 * a2 + yy;
            let d1 = s1 * s1.sqrt();
            let d2 = s2 * s2.sqrt();
            let two = c(2);
            let ax = ((xv + two * vy) - (mup * a1) / d1) - (mu * a2) / d2;
            let ay = ((y - two * vx) - (mup * y) / d1) - (mu * y) / d2;
            vec![vx, vy, ax, ay]
        }
        _ => panic!("unknown function {fid}"),
    }
}

/// AREN's `mu` as written in the composition table's header (a binary64 constant of the test
/// function) and `mu' = 1 − mu` rounded once to binary64.
pub fn aren_mu() -> (f64, f64) {
    let line = table_comments("dual_compositions.csv")
        .into_iter()
        .find(|l| l.contains("function AREN"))
        .unwrap();
    let mu: f64 = line.split("mu = ").nth(1).unwrap().trim().parse().unwrap();
    (mu, 1.0 - mu)
}

/// One point of `dual_compositions.csv`: the function, backend, point index, arguments and exact
/// Jacobian (rows × columns).
#[derive(Clone, Debug)]
pub struct ComposePoint {
    pub fid: String,
    pub backend: String,
    pub point: usize,
    pub args: Vec<String>,
    pub jac: Vec<Vec<String>>,
}

/// Every point of `tests/vectors/golden/dual_compositions.csv`, in file order.
pub fn compose_points() -> Vec<ComposePoint> {
    let mut out: Vec<ComposePoint> = Vec::new();
    for f in table("dual_compositions.csv") {
        assert_eq!(f.len(), 7, "malformed row {f:?}");
        let (fid, backend) = (f[0].clone(), f[1].clone());
        let point: usize = f[2].parse().unwrap();
        let (row, col): (usize, usize) = (f[3].parse().unwrap(), f[4].parse().unwrap());
        let fresh = out
            .last()
            .is_none_or(|p| p.fid != fid || p.backend != backend || p.point != point);
        if fresh {
            out.push(ComposePoint {
                fid,
                backend,
                point,
                args: f[5].split(';').map(str::to_owned).collect(),
                jac: Vec::new(),
            });
        }
        let p = out.last_mut().unwrap();
        if p.jac.len() <= row {
            p.jac.resize(row + 1, Vec::new());
        }
        assert_eq!(p.jac[row].len(), col, "columns out of order");
        p.jac[row].push(f[6].clone());
    }
    out
}

/// The Jacobian of a composition at `x` on duals with 4 directions (`x_j` seeded as
/// `variable(x_j, j)`), and the duals' value parts.
pub fn dual_jacobian<R: Real>(fid: &str, x: &[R]) -> (Vec<Vec<R>>, Vec<R>) {
    let xd: Vec<Dual<R, 4>> = x
        .iter()
        .enumerate()
        .map(|(j, &v)| Dual::variable(v, j))
        .collect();
    let out = compose(fid, &xd);
    let jac = out
        .iter()
        .map(|o| o.derivative()[..x.len()].to_vec())
        .collect();
    (jac, out.iter().map(Dual::value).collect())
}

/// The double-double backend under its table name.
pub type Dd = DoubleDouble;

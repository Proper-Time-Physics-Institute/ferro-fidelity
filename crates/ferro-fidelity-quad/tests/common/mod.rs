// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Test helpers of ferro-fidelity-quad: a minimal reader of the vector files `tests/vectors/*.toml`
//! (ADR-0003; the schema itself is validated by `tools/trace.py --check`), readers of the golden
//! tables `tests/vectors/golden/gauss_legendre.csv` and `gauss_kronrod.csv` (format
//! `ferro-fidelity-golden-csv/1`, tools/vectors_gen/README.md), and the exact measures
//! (astro-float) of node, weight and rule errors. Adapted from ferro-fidelity-roots'
//! `tests/common/mod.rs` (each crate's tests stand alone).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::panic,
    clippy::too_many_lines,
    unreachable_pub,
    dead_code,
    reason = "test helper: a missing or malformed vector or table is a test failure; each test \
              binary uses a subset of the helpers"
)]

use astro_float::{BigFloat, Consts, Radix, RoundingMode, Sign};
use ferro_fidelity_quad::{Point, Real, Termination};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Oracle working precision (bits) of the error measures: far beyond the 106 of a double-double
/// and the about 150 bits of a 45-digit reference.
pub const P: usize = 384;
pub const RM: RoundingMode = RoundingMode::ToEven;

/// The workspace root.
pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The table of vector `id`, from whichever file of `tests/vectors/` has it.
pub fn vector(id: &str) -> toml::Table {
    find_vector(id).unwrap_or_else(|| panic!("no vector {id} in tests/vectors"))
}

/// The table of vector `id`, if a file of `tests/vectors/` has it.
pub fn find_vector(id: &str) -> Option<toml::Table> {
    let dir = root().join("tests/vectors");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "toml"))
        .collect();
    files.sort();
    for path in files {
        let doc: toml::Table = toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let found = doc["vector"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["id"].as_str() == Some(id))
            .and_then(toml::Value::as_table);
        if let Some(v) = found {
            return Some(v.clone());
        }
    }
    None
}

/// A numeric TOML value, or a decimal string that is a binary64 number exactly (checked by the
/// round trip of the printed shortest representation).
fn number(x: &toml::Value) -> Option<f64> {
    x.as_float()
        .or_else(|| {
            x.as_integer()
                .and_then(|i| i32::try_from(i).ok())
                .map(f64::from)
        })
        .or_else(|| {
            let s = x.as_str()?;
            let v: f64 = s.parse().ok()?;
            (format!("{v}") == s).then_some(v)
        })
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
    /// Look up `id` in `tests/vectors/*.toml`.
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

    /// Assert that `measured` is within the tolerance.
    pub fn check(&self, measured: f64) {
        let ok = (measured - self.value).abs() <= self.allowed();
        assert!(
            ok,
            "{}: measured {measured} {}, expected {} within {}",
            self.id,
            self.unit,
            self.value,
            self.allowed()
        );
    }

    /// The value as an exact count (specification rows).
    pub fn count(&self) -> u32 {
        assert!(self.abs == 0.0 && self.rel == 0.0, "{}: not exact", self.id);
        let n = self.value;
        assert!(n >= 0.0 && n.fract() == 0.0, "{}: not a count", self.id);
        format!("{n}").parse().unwrap()
    }
}

/// The exact value of a `QUAD-*-VALUE` row (a decimal string or a binary64 number).
pub fn closed_form(id: &str, cc: &mut Consts) -> BigFloat {
    let v = vector(id);
    match &v["value"] {
        toml::Value::String(s) => parse_dec(s, cc),
        other => BigFloat::from_f64(number(other).unwrap(), P),
    }
}

// --- golden tables ---------------------------------------------------------------------------

/// The data lines of a golden table, after checking its column header.
fn table_rows(name: &str, columns: &str) -> Vec<Vec<String>> {
    let path = root().join("tests/vectors/golden").join(name);
    let text = std::fs::read_to_string(&path).unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    assert_eq!(lines.next().unwrap(), columns, "{}", path.display());
    lines
        .map(|l| l.split(',').map(str::to_owned).collect())
        .collect()
}

/// One reference row of `gauss_legendre`: the 0-based index in the ascending rule, and the node
/// and weight as 45-digit decimal strings (nodes `x ≥ 0` only).
pub struct LegendreRow {
    pub index: usize,
    pub node: String,
    pub weight: String,
}

/// The rows of `gauss_legendre.csv` by order `n`.
pub fn legendre_table() -> BTreeMap<usize, Vec<LegendreRow>> {
    let mut out: BTreeMap<usize, Vec<LegendreRow>> = BTreeMap::new();
    for f in table_rows("gauss_legendre.csv", "n,index,node,weight") {
        assert_eq!(f.len(), 4);
        out.entry(f[0].parse().unwrap())
            .or_default()
            .push(LegendreRow {
                index: f[1].parse().unwrap(),
                node: f[2].clone(),
                weight: f[3].clone(),
            });
    }
    out
}

/// One row of `gauss_kronrod.csv`, decimal strings (`gauss_weight` empty on Kronrod-only nodes).
pub struct KronrodRow {
    pub pair: String,
    pub n: usize,
    pub index: usize,
    pub node: String,
    pub complement: String,
    pub kronrod_weight: String,
    pub gauss_weight: String,
}

/// The rows of `gauss_kronrod.csv`, in table order.
pub fn kronrod_table() -> Vec<KronrodRow> {
    table_rows(
        "gauss_kronrod.csv",
        "pair,n,index,node,complement,kronrod_weight,gauss_weight",
    )
    .into_iter()
    .map(|f| {
        assert_eq!(f.len(), 7);
        KronrodRow {
            pair: f[0].clone(),
            n: f[1].parse().unwrap(),
            index: f[2].parse().unwrap(),
            node: f[3].clone(),
            complement: f[4].clone(),
            kronrod_weight: f[5].clone(),
            gauss_weight: f[6].clone(),
        }
    })
    .collect()
}

// --- oracle ----------------------------------------------------------------------------------

pub fn consts() -> Consts {
    Consts::new().unwrap()
}

/// A decimal string at precision `P`.
pub fn parse_dec(s: &str, cc: &mut Consts) -> BigFloat {
    let b = BigFloat::parse(s, Radix::Dec, P, RM, cc);
    assert!(!b.is_nan(), "unparsable reference {s}");
    b
}

/// Scale of the exact lift of a subnormal binary64 into the normal range (`x·2^54` is normal and
/// exact for every subnormal `x`).
const SUBNORMAL_LIFT: i32 = 54;

/// The exact value of a finite binary64 at precision `p` (subnormals lifted and scaled back, as
/// in ferro-fidelity-roots' oracle).
pub fn big_f64(x: f64, p: usize) -> BigFloat {
    if x != 0.0 && x.abs() < f64::MIN_POSITIVE {
        let mut b = BigFloat::from_f64(x * 2.0_f64.powi(SUBNORMAL_LIFT), p);
        let e = b.exponent().unwrap();
        b.set_exponent(e - SUBNORMAL_LIFT);
        b
    } else {
        BigFloat::from_f64(x, p)
    }
}

/// The exact value of `hi + lo` of a finite backend value.
pub fn big<R: Real>(x: R) -> BigFloat {
    let (h, l) = x.to_parts();
    assert!(h.is_finite() && l.is_finite(), "non-finite {x:?}");
    big_f64(h, P).add(&big_f64(l, P), P, RM)
}

/// The exact value of a double word `(hi, lo)`.
pub fn big_dw((h, l): (f64, f64)) -> BigFloat {
    big_f64(h, P).add(&big_f64(l, P), P, RM)
}

/// Nearest-ish `f64` of a `BigFloat` (for error reports and comparisons with bounds).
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

/// `|a − b|` as an `f64`.
pub fn abs_diff(a: &BigFloat, b: &BigFloat) -> f64 {
    to_f64(&a.sub(b, P, RM).abs())
}

/// `|a − b| / |b|` as an `f64`.
pub fn rel_diff(a: &BigFloat, b: &BigFloat) -> f64 {
    to_f64(&a.sub(b, P, RM).abs().div(&b.abs(), P, RM))
}

/// The backend's EPSILON as an `f64` (`2⁻⁵²` for f64, `2⁻¹⁰⁴` for double-double; exact).
pub fn eps<R: Real>() -> f64 {
    R::EPSILON.to_f64()
}

/// The largest value seen and where, for the reports of the `-ERR` rows.
#[derive(Default)]
pub struct Worst {
    pub value: f64,
    pub at: String,
}

impl Worst {
    pub fn see(&mut self, value: f64, at: impl FnOnce() -> String) {
        assert!(!value.is_nan(), "NaN measure at {}", at());
        if self.at.is_empty() || value > self.value {
            self.value = value;
            self.at = at();
        }
    }
}

// --- the test integrals of the GK and TS rows ----------------------------------------------

/// The requested relative tolerance of every run (stated in each row's quantity).
pub fn requested_rel<R: Real>() -> R {
    if R::EPSILON.to_f64() >= f64::EPSILON {
        R::from_f64(1e-12) // lint: allow-literal(rel = 1e-12 of every f64 row's quantity)
    } else {
        R::from_f64(1e-28) // lint: allow-literal(rel = 1e-28 of every double-double row's quantity)
    }
}

/// A test integral of quadrature.toml: ends, the plain closure and the point closure if the
/// registered runs use one.
pub struct Case<R> {
    pub name: &'static str,
    pub a: R,
    pub b: R,
    pub plain: fn(R) -> R,
    pub point: Option<fn(&Point<R>) -> R>,
}

pub fn int<R: Real>(n: i32) -> R {
    R::from_i32(n)
}

/// The cases of the GK and TS rows, as in `tools/quad_calibration.py` and the rows' quantities.
pub fn cases<R: Real>() -> Vec<Case<R>> {
    let inf = R::from_f64(f64::INFINITY);
    let (zero, one, half_pi) = (R::ZERO, R::ONE, R::FRAC_PI_2);
    let c = |name, a, b, plain, point| Case {
        name,
        a,
        b,
        plain,
        point,
    };
    vec![
        c("BJL01", zero, one, |t: R| t * Real::ln_1p(t), None),
        c("BJL02", zero, one, |t: R| t * t * Real::atan(t), None),
        c(
            "BJL03",
            zero,
            half_pi,
            |t: R| Real::exp(t) * Real::cos(t),
            None,
        ),
        c(
            "BJL04",
            zero,
            one,
            |t: R| {
                let r = Real::sqrt(R::TWO + t * t);
                Real::atan(r) / ((R::ONE + t * t) * r)
            },
            None,
        ),
        c("BJL05", zero, one, |t: R| Real::sqrt(t) * Real::ln(t), None),
        c(
            "BJL06",
            zero,
            one,
            |t: R| Real::sqrt((R::ONE - t) * (R::ONE + t)),
            Some(|p: &Point<R>| Real::sqrt(p.to_b * (R::ONE + p.x))),
        ),
        c(
            "BJL07",
            zero,
            one,
            |t: R| Real::sqrt(t) / Real::sqrt((R::ONE - t) * (R::ONE + t)),
            Some(|p: &Point<R>| Real::sqrt(p.x) / Real::sqrt(p.to_b * (R::ONE + p.x))),
        ),
        c(
            "BJL08",
            zero,
            one,
            |t: R| {
                let l = Real::ln(t);
                l * l
            },
            None,
        ),
        c("BJL09", zero, half_pi, |u: R| Real::ln(Real::sin(u)), None),
        c(
            "BJL10",
            zero,
            half_pi,
            |u: R| Real::sqrt(Real::cos(u) / Real::sin(u)),
            None,
        ),
        c("BJL11", zero, inf, |t: R| R::ONE / (R::ONE + t * t), None),
        c(
            "BJL12",
            zero,
            inf,
            |t: R| Real::exp(-t) / Real::sqrt(t),
            None,
        ),
        c(
            "BJL13",
            zero,
            inf,
            |t: R| Real::exp(-Real::scale(t * t, 0.5)),
            None,
        ),
        c(
            "BJL14",
            zero,
            inf,
            // e^(−t) cos t is +0 once e^(−t) underflows (t > 745): written out, because the
            // double-double cos has no stated bound beyond |t| = 1e4 and returns NaN for
            // t ≈ 1e37, which tanh–sinh's outermost level-0 node on the ray reaches.
            |t: R| {
                let e = Real::exp(-t);
                if e == R::ZERO {
                    R::ZERO
                } else {
                    e * Real::cos(t)
                }
            },
            None,
        ),
        c(
            "APSIDAL1",
            one,
            int(3),
            |x: R| R::ONE / Real::sqrt((x - R::ONE) * (int::<R>(3) - x)),
            Some(|p: &Point<R>| R::ONE / Real::sqrt(p.to_a * p.to_b)),
        ),
        c(
            "APSIDAL2",
            one,
            int(3),
            |x: R| R::ONE / (x * Real::sqrt((x - R::ONE) * (int::<R>(3) - x))),
            Some(|p: &Point<R>| R::ONE / (p.x * Real::sqrt(p.to_a * p.to_b))),
        ),
        c(
            "APSIDAL3",
            one,
            one + Real::powi(R::TWO, -20),
            |x: R| {
                let b = R::ONE + Real::powi(R::TWO, -20);
                R::ONE / (x * Real::sqrt((x - R::ONE) * (b - x)))
            },
            Some(|p: &Point<R>| R::ONE / (p.x * Real::sqrt(p.to_a * p.to_b))),
        ),
        c(
            "PEAK",
            zero,
            one,
            |x: R| {
                let d = x - int::<R>(5) / int::<R>(16);
                R::ONE / (d * d + Real::powi(R::TWO, -20))
            },
            None,
        ),
        c(
            "OSC",
            zero,
            one,
            |x: R| Real::exp(x) * Real::cos(int::<R>(100) * x),
            None,
        ),
        c(
            "RUNGE",
            -one,
            one,
            |x: R| R::ONE / (R::ONE + int::<R>(25) * x * x),
            None,
        ),
        c("GAUSS2", -inf, inf, |x: R| Real::exp(-(x * x)), None),
        c(
            "DISC",
            zero,
            one,
            // The jump at the binary64 number nearest 1/3 (exact in both precisions).
            |x: R| {
                if x >= R::from_f64(1.0 / 3.0) {
                    R::ONE
                } else {
                    R::ZERO
                }
            },
            None,
        ),
    ]
}

/// The termination named by "expected termination: …" in a row's quantity.
pub fn expected_termination(id: &str) -> Termination {
    let v = vector(id);
    let q = v["quantity"].as_str().unwrap();
    let rest = q.split("expected termination: ").nth(1).unwrap();
    let name = rest.split([';', ',', '(']).next().unwrap().trim();
    match name {
        "converged" => Termination::Converged,
        "interval resolution" => Termination::IntervalResolution,
        "capacity exhausted" => Termination::CapacityExhausted,
        "roundoff limited" => Termination::RoundoffLimited,
        "evaluation budget" => Termination::EvaluationBudget,
        "level limit" => Termination::LevelLimit,
        other => panic!("{id}: unknown termination {other}"),
    }
}

/// True when the vector `id` exists.
pub fn has(id: &str) -> bool {
    find_vector(id).is_some()
}

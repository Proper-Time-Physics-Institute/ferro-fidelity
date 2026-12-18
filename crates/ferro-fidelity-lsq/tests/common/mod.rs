// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Test helpers of ferro-fidelity-lsq: a reader of `tests/vectors/least-squares.toml` (ADR-0003;
//! the schema itself is validated by `tools/trace.py --check`), a reader of the golden table
//! `tests/vectors/golden/lsq_chol.csv` (format `ferro-fidelity-golden-csv/1`,
//! tools/vectors_gen/README.md) and exact arithmetic (astro-float at a precision at which every
//! sum and product used here is exact). Adapted from ferro-fidelity-quad's `tests/common/mod.rs`
//! (each crate's tests stand alone). The least-squares tables and solves of ROADMAP 7.4 are in
//! [`lsq`].

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::panic,
    clippy::too_many_lines,
    clippy::suboptimal_flops,
    clippy::needless_range_loop,
    unreachable_pub,
    dead_code,
    reason = "test helper: a missing or malformed vector or table is a test failure; each test \
              binary uses a subset of the helpers"
)]

use astro_float::{BigFloat, Consts, Radix, RoundingMode, Sign};
use ferro_fidelity_lsq::{CholeskyStatus, Real};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

pub mod counting;
pub mod eig;
pub mod lsq;

/// Precision (bits) of the exact measures. Every value here is a binary64 number, a double word
/// (the exact sum of two binary64 numbers), or a product of at most three such values: each is an
/// integer multiple of `2^-3222` (three factors of at least `2^-1074`) of magnitude below
/// `2^3072`, so it and every sum of fewer than `2^20` of them fit in `3222 + 3072 + 20 = 6314`
/// bits; the product of such a sum with a binary64 tolerance fits in `6314 + 53` bits. At 8192
/// bits every sum, difference and product formed by the measures is therefore exact.
pub const EXACT: usize = 8192; // lint: allow-literal(exact-arithmetic precision derived above, not an expected value)
/// Precision (bits) of the ratio measures against 45-digit references.
pub const P: usize = 384;
pub const RM: RoundingMode = RoundingMode::ToEven;

/// The workspace root.
pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every vector of `tests/vectors/least-squares.toml` by id (parsed once).
fn lsq_vectors() -> &'static BTreeMap<String, toml::Table> {
    static CELL: OnceLock<BTreeMap<String, toml::Table>> = OnceLock::new();
    CELL.get_or_init(|| {
        let path = root().join("tests/vectors/least-squares.toml");
        let doc: toml::Table = toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        doc["vector"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| {
                let t = v.as_table().unwrap().clone();
                (t["id"].as_str().unwrap().to_owned(), t)
            })
            .collect()
    })
}

/// The table of vector `id` of `tests/vectors/least-squares.toml`.
pub fn vector(id: &str) -> &'static toml::Table {
    lsq_vectors()
        .get(id)
        .unwrap_or_else(|| panic!("no vector {id} in tests/vectors/least-squares.toml"))
}

/// True when the vector `id` exists.
pub fn has(id: &str) -> bool {
    lsq_vectors().contains_key(id)
}

/// Every vector id with the given prefix and suffix, in id order.
pub fn ids_matching(prefix: &str, suffix: &str) -> Vec<String> {
    lsq_vectors()
        .keys()
        .filter(|k| k.starts_with(prefix) && k.ends_with(suffix))
        .cloned()
        .collect()
}

/// A numeric TOML value.
fn number(x: &toml::Value) -> Option<f64> {
    x.as_float().or_else(|| {
        x.as_integer()
            .and_then(|i| i32::try_from(i).ok())
            .map(f64::from)
    })
}

/// One vector's value, tolerance and unit (numeric values only).
pub struct Bound {
    pub id: String,
    pub value: f64,
    pub abs: f64,
    pub unit: String,
}

impl Bound {
    /// Look up `id` in `tests/vectors/least-squares.toml`.
    pub fn load(id: &str) -> Self {
        let v = vector(id);
        let tol = v["tolerance"].as_table().unwrap();
        assert!(tol.get("rel").is_none(), "{id}: unexpected rel tolerance");
        Self {
            id: id.to_owned(),
            value: number(&v["value"]).unwrap(),
            abs: tol.get("abs").and_then(number).unwrap(),
            unit: v["unit"].as_str().unwrap().to_owned(),
        }
    }

    /// The value as an exact non-negative integer (count, column, ...).
    pub fn exact_integer(&self) -> usize {
        assert!(self.abs == 0.0, "{}: not exact", self.id);
        let n = self.value;
        assert!(n >= 0.0 && n.fract() == 0.0, "{}: not an integer", self.id);
        format!("{n}").parse().unwrap()
    }
}

/// The status a `-STATUS` row requires: its quantity ends with "the run must report status X".
pub fn expected_cholesky_status(id: &str) -> CholeskyStatus {
    let q = vector(id)["quantity"].as_str().unwrap();
    let name = q
        .split("the run must report status ")
        .nth(1)
        .unwrap()
        .trim();
    match name {
        "Factored" => CholeskyStatus::Factored,
        "NotPositiveDefinite" => CholeskyStatus::NotPositiveDefinite,
        other => panic!("{id}: unexpected Cholesky status {other}"),
    }
}

// --- the golden table lsq_chol -----------------------------------------------------------------

/// A Cholesky problem of `lsq_chol.csv`: its name with the precision suffix, the precision
/// (`F64`, `DD` or `BOTH`), the order, the upper triangle of `A` and `b` as exact double words,
/// and the scalar references by quantity (45-digit decimal strings or integers).
pub struct CholProblem {
    pub name: String,
    pub precision: String,
    pub n: usize,
    /// Column-major `n × n`; the strict lower triangle is `None`.
    pub a: Vec<Option<(f64, f64)>>,
    pub b: Vec<(f64, f64)>,
    pub scalars: BTreeMap<String, String>,
    /// `breakdown` row: j = 0 the 1-based column, j = 1 the exact pivot.
    pub breakdown: BTreeMap<usize, String>,
}

impl CholProblem {
    /// The run ids of this problem: `LSQ-F64-<base>` and/or `LSQ-DD-<base>`, the base being the
    /// name without its precision suffix.
    pub fn base(&self) -> String {
        self.name
            .strip_suffix(&format!("-{}", self.precision))
            .unwrap()
            .to_owned()
    }

    pub fn runs_in(&self, precision: &str) -> bool {
        self.precision == "BOTH" || self.precision == precision
    }
}

pub fn parse_hex(s: &str) -> f64 {
    let (neg, s) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let s = s.strip_prefix("0x").unwrap();
    let (mant, exp) = s.split_once('p').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let (int, frac) = mant.split_once('.').unwrap_or((mant, ""));
    let int: u64 = u64::from_str_radix(int, 16).unwrap();
    let frac_bits = u32::try_from(frac.len() * 4).unwrap();
    let frac_v: u64 = if frac.is_empty() {
        0
    } else {
        u64::from_str_radix(frac, 16).unwrap()
    };
    // int is 0 or 1 and frac has 13 hex digits (52 bits) in float.hex(); assemble exactly.
    assert!(int <= 1 && frac_bits <= 52, "unexpected hex float {s}");
    let m = (int << frac_bits) | frac_v;
    let m = f64::from(u32::try_from(m >> 32).unwrap()) * 2.0_f64.powi(32) // lint: allow-literal(2^32, word size)
        + f64::from(u32::try_from(m & 0xffff_ffff).unwrap());
    let e = exp - i32::try_from(frac_bits).unwrap();
    let v = if m == 0.0 { 0.0 } else { ldexp(m, e) };
    if neg { -v } else { v }
}

/// `m·2^e` exactly for an integer `m < 2^53` whose result is a binary64 number (subnormal results
/// included: the scaling is split so that only the last step can round, and it does not).
fn ldexp(m: f64, e: i32) -> f64 {
    let mut v = m;
    let mut e = e;
    while e > 0 {
        let s = e.min(1000);
        v *= 2.0_f64.powi(s);
        e -= s;
    }
    while e < 0 {
        let s = (-e).min(1000);
        v *= 2.0_f64.powi(-s);
        e += s;
    }
    v
}

/// Every problem of `lsq_chol.csv`, in table order.
pub fn chol_problems() -> Vec<CholProblem> {
    let path = root().join("tests/vectors/golden/lsq_chol.csv");
    let text = std::fs::read_to_string(&path).unwrap();
    let mut order: Vec<CholProblem> = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("# problem: ") {
            let parts: Vec<&str> = rest.split("; ").collect();
            let (n, n2) = parts[2].split_once(" x ").unwrap();
            assert_eq!(n, n2);
            let n: usize = n.parse().unwrap();
            order.push(CholProblem {
                name: parts[0].to_owned(),
                precision: parts[1].to_owned(),
                n,
                a: vec![None; n * n],
                b: vec![(f64::NAN, f64::NAN); n],
                scalars: BTreeMap::new(),
                breakdown: BTreeMap::new(),
            });
        }
    }
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    assert_eq!(
        lines.next().unwrap(),
        "problem,quantity,i,j,hi,lo,reference"
    );
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        assert_eq!(f.len(), 7, "{line}");
        let p = order.iter_mut().find(|p| p.name == f[0]).unwrap();
        let dw = || (parse_hex(f[4]), parse_hex(f[5]));
        match f[1] {
            "A" => {
                let (i, j): (usize, usize) = (f[2].parse().unwrap(), f[3].parse().unwrap());
                assert!(i <= j);
                p.a[i + j * p.n] = Some(dw());
            }
            "b" => {
                let i: usize = f[2].parse().unwrap();
                p.b[i] = dw();
            }
            "breakdown" => {
                p.breakdown.insert(f[3].parse().unwrap(), f[6].to_owned());
            }
            "R" | "x" => {}
            q => {
                p.scalars.insert(q.to_owned(), f[6].to_owned());
            }
        }
    }
    for p in &order {
        for j in 0..p.n {
            for i in 0..=j {
                assert!(
                    p.a[i + j * p.n].is_some(),
                    "{}: A({i}, {j}) missing",
                    p.name
                );
            }
        }
        assert!(p.b.iter().all(|v| v.0.is_finite()), "{}: b missing", p.name);
    }
    order
}

/// The input of a run in backend `R`: a double word for double-double, the binary64 number for
/// f64 (whose problems have `lo = 0`).
pub fn input<R: Real>((hi, lo): (f64, f64)) -> R {
    if R::EPSILON.to_f64() >= f64::EPSILON {
        assert!(lo == 0.0, "an f64 input with a nonzero low word");
    }
    R::from_parts(hi, lo)
}

/// The column-major `n × n` input matrix of a problem in backend `R`, its strict lower triangle
/// filled with NaN (it must be neither read nor written).
pub fn matrix<R: Real>(p: &CholProblem) -> Vec<R> {
    p.a.iter()
        .map(|v| v.map_or_else(|| R::from_f64(f64::NAN), input::<R>))
        .collect()
}

// --- exact arithmetic --------------------------------------------------------------------------

pub fn consts() -> Consts {
    Consts::new().unwrap()
}

/// Scale of the exact lift of a subnormal binary64 into the normal range.
const SUBNORMAL_LIFT: i32 = 54;

/// The exact value of a finite binary64 at precision `p`.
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

/// The exact value of a finite backend value (`hi + lo`) at precision [`EXACT`].
pub fn exact<R: Real>(x: R) -> BigFloat {
    let (h, l) = x.to_parts();
    assert!(h.is_finite() && l.is_finite(), "non-finite {x:?}");
    big_f64(h, EXACT).add(&big_f64(l, EXACT), EXACT, RM)
}

/// A decimal string at precision [`P`].
pub fn parse_dec(s: &str, cc: &mut Consts) -> BigFloat {
    let b = BigFloat::parse(s, Radix::Dec, P, RM, cc);
    assert!(!b.is_nan(), "unparsable reference {s}");
    b
}

/// Nearest-ish `f64` of a `BigFloat` (for reports; the pass/fail decisions are exact comparisons).
pub fn to_f64(b: &BigFloat) -> f64 {
    if b.is_zero() {
        return 0.0;
    }
    let Some((m, _, s, e, _)) = b.as_raw_parts() else {
        return f64::NAN;
    };
    let top = *m.last().unwrap();
    let hi32 = f64::from(u32::try_from(top >> 32).unwrap());
    let lo32 = f64::from(u32::try_from(top & 0xffff_ffff).unwrap());
    let frac = hi32.mul_add(2.0_f64.powi(32), lo32) * 2.0_f64.powi(-64); // lint: allow-literal(2^32 and 2^64, word-size constants)
    let v = if e > 1000 {
        f64::INFINITY
    } else if e < -1000 {
        0.0
    } else {
        frac * 2.0_f64.powi(e)
    };
    if s == Sign::Neg { -v } else { v }
}

/// `num/den` as an `f64` for reports (0 when both are 0).
pub fn ratio_f64(num: &BigFloat, den: &BigFloat) -> f64 {
    if num.is_zero() {
        return 0.0;
    }
    to_f64(&num.div(den, P, RM))
}

/// Exactly `num ≤ tol·den` (both non-negative, `tol` a binary64 number).
pub fn within(num: &BigFloat, tol: f64, den: &BigFloat) -> bool {
    let rhs = big_f64(tol, EXACT).mul(den, EXACT, RM);
    num.cmp(&rhs).is_some_and(|c| c <= 0)
}

/// The largest measure seen per row kind and where (for the reports).
#[derive(Default)]
pub struct Worst {
    pub value: f64,
    pub at: String,
}

impl Worst {
    pub fn see(&mut self, value: f64, at: &str) {
        assert!(!value.is_nan(), "NaN measure at {at}");
        if self.at.is_empty() || value > self.value {
            self.value = value;
            at.clone_into(&mut self.at);
        }
    }
}

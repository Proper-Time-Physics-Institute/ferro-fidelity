// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Test helpers of ferro-fidelity-special: a minimal reader of the vector files
//! `tests/vectors/*.toml` (the ADR-0003 rule: a measured `x` passes when
//! `|x − value| ≤ max(abs, rel·|value|)`; the schema itself is validated by `tools/trace.py
//! --check`), a reader of the golden tables `tests/vectors/golden/*.csv` (format
//! `ferro-fidelity-golden-csv/1`, tools/vectors_gen/README.md), and the astro-float oracle
//! helpers (384-bit working precision, round-to-even, as in NUM-002).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    unreachable_pub,
    dead_code,
    reason = "test helper: a missing or malformed vector or table is a test failure; each test \
              binary uses a subset of the helpers"
)]

use astro_float::{BigFloat, Consts, Radix, RoundingMode, Sign};
use ferro_fidelity_special::{DoubleDouble, Real};
use std::path::PathBuf;

/// Oracle working precision (bits): far beyond the 106 of a double-double.
pub const P: usize = 384;
pub const RM: RoundingMode = RoundingMode::ToEven;
/// `u² = 2⁻¹⁰⁶`.
pub const U2: f64 = f64::EPSILON * f64::EPSILON / 4.0;
/// Binary64 significand width.
const SIGNIFICAND_BITS: i32 = 53;

/// The workspace root.
pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// One vector's value, tolerance and unit.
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
        let num = |x: &toml::Value| {
            x.as_float().or_else(|| {
                x.as_integer()
                    .and_then(|i| i32::try_from(i).ok())
                    .map(f64::from)
            })
        };
        let tol = v["tolerance"].as_table().unwrap();
        Self {
            id: id.to_owned(),
            value: num(&v["value"]).unwrap(),
            abs: tol.get("abs").and_then(num).unwrap_or(0.0),
            rel: tol.get("rel").and_then(num).unwrap_or(0.0),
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
}

/// The table of vector `id`, from whichever file of `tests/vectors/` has it.
pub fn vector(id: &str) -> toml::Table {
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
            return v.clone();
        }
    }
    panic!("no vector {id} in {}", dir.display());
}

// --- golden tables ---------------------------------------------------------------------------

/// One row of a golden table: the exact double-word inputs and the decimal reference.
pub struct Row {
    pub args: Vec<(f64, f64)>,
    pub reference: String,
}

impl Row {
    /// The inputs as double-words (exact: the table stores normalised pairs).
    pub fn dd(&self) -> Vec<DoubleDouble> {
        self.args
            .iter()
            .map(|&(h, l)| DoubleDouble::from_parts(h, l))
            .collect()
    }

    /// The inputs as binary64, when every trailing word is zero (rows usable for f64).
    pub fn f64s(&self) -> Option<Vec<f64>> {
        self.args
            .iter()
            .all(|&(_, l)| l == 0.0)
            .then(|| self.args.iter().map(|&(h, _)| h).collect())
    }
}

/// Parse a `float.hex()` string of a normal binary64 or zero (the only ones the generator writes
/// for Carlson inputs), exactly, from its bits.
pub fn parse_hex(s: &str) -> f64 {
    let (neg, body) = s.strip_prefix('-').map_or((false, s), |b| (true, b));
    let body = body.strip_prefix("0x").expect("hex float");
    let (mant, exp) = body.split_once('p').expect("hex exponent");
    let (lead, frac) = mant.split_once('.').expect("hex point");
    let exp: i32 = exp.parse().unwrap();
    let x = match lead {
        "0" => {
            assert!(frac.chars().all(|c| c == '0'), "subnormal input {s}");
            0.0
        }
        "1" => {
            let digits = format!("{frac:0<13}");
            let bits = u64::from_str_radix(&digits, 16).unwrap();
            let biased = u64::try_from(exp + f64::MAX_EXP - 1).unwrap();
            f64::from_bits((biased << (SIGNIFICAND_BITS - 1)) | bits)
        }
        _ => panic!("not a normalised hex float: {s}"),
    };
    if neg { -x } else { x }
}

/// The data rows of `tests/vectors/golden/<name>.csv`, with `arity` double-word inputs each.
pub fn golden(name: &str, arity: usize) -> Vec<Row> {
    let path = root()
        .join("tests/vectors/golden")
        .join(format!("{name}.csv"));
    let text = std::fs::read_to_string(&path).unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    assert_eq!(header.len(), 2 * arity + 1, "{name}: header {header:?}");
    lines
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 2 * arity + 1, "{name}: row {l}");
            Row {
                args: (0..arity)
                    .map(|i| (parse_hex(f[2 * i]), parse_hex(f[2 * i + 1])))
                    .collect(),
                reference: f[2 * arity].to_owned(),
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

/// The exact value of a normal or zero binary64 at precision `p`.
pub fn big_p(x: f64, p: usize) -> BigFloat {
    assert!(
        x == 0.0 || x.abs() >= f64::MIN_POSITIVE,
        "subnormal oracle input"
    );
    BigFloat::from_f64(x, p)
}

pub fn big(x: f64) -> BigFloat {
    big_p(x, P)
}

/// The exact value of `hi + lo` at precision `p`.
pub fn big_dd_p<R: Real>(x: R, p: usize) -> BigFloat {
    let (h, l) = x.to_parts();
    let lo = if l != 0.0 && l.abs() < f64::MIN_POSITIVE {
        BigFloat::new(p) // a subnormal trailing word: below every bound here, treated as 0
    } else {
        big_p(l, p)
    };
    big_p(h, p).add(&lo, p, RM)
}

pub fn big_dd<R: Real>(x: R) -> BigFloat {
    big_dd_p(x, P)
}

/// Nearest-ish `f64` of a `BigFloat` (leading 64-bit word; for error reports only).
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
    let v = frac * 2.0_f64.powi(e);
    if s == Sign::Neg { -v } else { v }
}

/// Relative error of `computed` against `exact`, in `u²`.
pub fn rel_u2(computed: &BigFloat, exact: &BigFloat) -> f64 {
    let d = computed.sub(exact, P, RM).abs();
    if exact.is_zero() {
        return if d.is_zero() { 0.0 } else { f64::INFINITY };
    }
    to_f64(&d.div(&exact.abs(), P, RM)) / U2
}

/// Error of an f64 result in ulps of the exact value (ulp of `[2^(e−1), 2^e)` is `2^(e−53)`).
pub fn ulp_err(computed: f64, exact: &BigFloat) -> f64 {
    if !computed.is_finite() {
        return f64::INFINITY;
    }
    let mut d = big(computed).sub(exact, P, RM).abs();
    if d.is_zero() {
        return 0.0;
    }
    if exact.is_zero() {
        return f64::INFINITY;
    }
    let e = exact.exponent().unwrap();
    let de = d.exponent().unwrap();
    d.set_exponent(de - (e - SIGNIFICAND_BITS));
    to_f64(&d)
}

/// Largest error seen, with the case that produced it.
#[derive(Default)]
pub struct Worst {
    pub max: f64,
    pub case: String,
    pub count: usize,
}

impl Worst {
    pub fn see(&mut self, err: f64, case: impl FnOnce() -> String) {
        self.count += 1;
        if err.is_nan() || err > self.max {
            self.max = err;
            self.case = case();
        }
    }

    /// Print the maximum and assert it against vector `id`.
    pub fn assert_within(&self, id: &str) {
        let b = Bound::load(id);
        println!(
            "{id}: max {} {} over {} cases (bound {}), at {}",
            self.max,
            b.unit,
            self.count,
            b.allowed(),
            self.case
        );
        assert!(self.count > 0, "{id}: no case");
        assert!(
            !self.max.is_nan() && self.max <= b.allowed(),
            "{id}: max {} > bound {} at {}",
            self.max,
            b.allowed(),
            self.case
        );
    }
}

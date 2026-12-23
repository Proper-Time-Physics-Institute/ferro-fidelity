// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Test helpers of ferro-fidelity-rng: a minimal reader of `tests/vectors/rng.toml` (ADR-0003; the
//! schema itself is validated by `tools/trace.py --check`) and of the golden tables
//! `tests/vectors/golden/rng_*.csv`, parsers of the rows' integers and hex words, the seeded test
//! words (SHA-256 counter mode, as `tools/vectors_gen/rng_model.py`'s `_seeded`) and the exact
//! measures (astro-float). Adapted from ferro-fidelity-fft's `tests/common/mod.rs` (each crate's
//! tests stand alone).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    unreachable_pub,
    dead_code,
    reason = "test helper: a missing or malformed vector is a test failure; each test binary uses \
              a subset of the helpers"
)]

use astro_float::{BigFloat, Consts, Radix, RoundingMode, Sign};
use ferro_fidelity_rng::{DoubleDouble, Interval, Real};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

/// Oracle working precision (bits): beyond the about 133 bits of a 40-digit golden decimal.
pub const P: usize = 256;
pub const RM: RoundingMode = RoundingMode::ToEven;

/// The workspace root.
pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn vectors_cached() -> &'static [toml::Table] {
    static CACHE: std::sync::OnceLock<Vec<toml::Table>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let path = root().join("tests/vectors/rng.toml");
        let doc: toml::Table = toml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        doc["vector"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_table().unwrap().clone())
            .collect()
    })
}

/// Every vector of `tests/vectors/rng.toml`, in file order.
pub fn vectors() -> &'static [toml::Table] {
    vectors_cached()
}

/// The table of vector `id` (fails if absent: every row is loaded by id, fail closed).
pub fn vector(id: &str) -> toml::Table {
    vectors_cached()
        .iter()
        .find(|v| v["id"].as_str() == Some(id))
        .cloned()
        .unwrap_or_else(|| panic!("no vector {id} in tests/vectors/rng.toml"))
}

/// The ids of the rows starting with `prefix` (at least one, fail closed).
pub fn ids(prefix: &str) -> Vec<String> {
    let v: Vec<String> = vectors()
        .iter()
        .filter_map(|v| v["id"].as_str())
        .filter(|id| id.starts_with(prefix))
        .map(str::to_owned)
        .collect();
    assert!(!v.is_empty(), "no rows {prefix}*");
    v
}

/// The text of field `key` of row `id`.
pub fn text(id: &str, key: &str) -> String {
    vector(id)[key].as_str().unwrap().to_owned()
}

/// The `tolerance.abs` of a row (0 if absent).
pub fn abs_tol(id: &str) -> f64 {
    let v = vector(id);
    let t = v["tolerance"].as_table().unwrap();
    t.get("abs").map_or(0.0, |x| {
        x.as_float()
            .or_else(|| x.as_integer().map(|i| i as f64))
            .unwrap()
    })
}

/// The value of an exact count row (tolerance 0), as an integer.
pub fn count(id: &str) -> u64 {
    let v = vector(id);
    let t = v["tolerance"].as_table().unwrap();
    assert!(
        t.get("abs").and_then(toml::Value::as_integer) == Some(0)
            || t.get("abs").and_then(toml::Value::as_float) == Some(0.0),
        "{id}: not exact"
    );
    match &v["value"] {
        toml::Value::Integer(i) => u64::try_from(*i).unwrap(),
        toml::Value::String(s) => s.parse().unwrap(),
        x => panic!("{id}: not a count: {x:?}"),
    }
}

/// The value of a row as a big unsigned integer (decimal string or integer), little-endian
/// 64-bit limbs.
pub fn big_value(id: &str) -> Vec<u64> {
    match &vector(id)["value"] {
        toml::Value::Integer(i) => vec![u64::try_from(*i).unwrap()],
        toml::Value::String(s) => decimal_limbs(s),
        x => panic!("{id}: not an integer: {x:?}"),
    }
}

/// A decimal string as little-endian 64-bit limbs.
pub fn decimal_limbs(s: &str) -> Vec<u64> {
    let mut limbs: Vec<u64> = vec![0];
    for ch in s.trim().chars() {
        let d = u64::from(
            ch.to_digit(10)
                .unwrap_or_else(|| panic!("not decimal: {s}")),
        );
        let mut carry = u128::from(d);
        for l in &mut limbs {
            let v = u128::from(*l) * 10 + carry;
            *l = v as u64;
            carry = v >> 64;
        }
        if carry != 0 {
            limbs.push(carry as u64);
        }
    }
    limbs
}

/// Little-endian limbs, trimmed of high zeros, for comparisons.
pub fn trim(mut v: Vec<u64>) -> Vec<u64> {
    while v.len() > 1 && *v.last().unwrap() == 0 {
        v.pop();
    }
    v
}

/// Words given most significant first (as a row reads them) as little-endian limbs.
pub fn msw_first(words: &[u64]) -> Vec<u64> {
    trim(words.iter().rev().copied().collect())
}

/// Every `0x…` hex number in `s`, in order.
pub fn hex_numbers(s: &str) -> Vec<u64> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = 0;
    while i + 1 < b.len() {
        if b[i] == b'0' && b[i + 1] == b'x' {
            let mut j = i + 2;
            while j < b.len() && b[j].is_ascii_hexdigit() {
                j += 1;
            }
            out.push(u64::from_str_radix(&s[i + 2..j], 16).unwrap());
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// The `n`-th integer after the text `after` in `s` (decimal).
pub fn int_after(s: &str, after: &str) -> u64 {
    let rest = &s[s
        .find(after)
        .unwrap_or_else(|| panic!("no {after:?} in {s}"))
        + after.len()..];
    let digits: String = rest
        .trim_start()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().unwrap()
}

/// The counter and key of a row whose quantity reads `counter (0x…, 0x…, 0x…, 0x…) under key
/// (0x…, 0x…)`.
pub fn counter_key(quantity: &str) -> ([u64; 4], [u64; 2]) {
    let c = &quantity[quantity.find("counter (").unwrap()..];
    let h = hex_numbers(c);
    ([h[0], h[1], h[2], h[3]], [h[4], h[5]])
}

/// The seeded test words of a label: SHA-256 counter mode, `sha256(label || i as u64 LE)` read as
/// four little-endian words (as the 9.1 model's `_seeded`).
pub fn seeded(label: &str, n: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(n);
    let mut i: u64 = 0;
    while out.len() < n {
        let mut h = Sha256::new();
        h.update(label.as_bytes());
        h.update(i.to_le_bytes());
        let d = h.finalize();
        for c in d.chunks_exact(8) {
            out.push(u64::from_le_bytes(c.try_into().unwrap()));
        }
        i += 1;
    }
    out.truncate(n);
    out
}

/// SHA-256 of a text, lowercase hex.
pub fn sha256_hex(text: &str) -> String {
    let d = Sha256::digest(text.as_bytes());
    d.iter().fold(String::new(), |mut s, b| {
        use std::fmt::Write;
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// The text of golden table `name` (`tests/vectors/golden/<name>`).
pub fn golden(name: &str) -> String {
    std::fs::read_to_string(root().join("tests/vectors/golden").join(name)).unwrap()
}

/// The data rows of a golden CSV (no comments, no header), split on commas.
pub fn data_rows(text: &str) -> Vec<Vec<String>> {
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .skip(1)
        .map(|l| l.split(',').map(str::to_owned).collect())
        .collect()
}

/// Check a golden table against its pin row: row count and the content SHA-256 in `source`.
pub fn check_pin(name: &str, id: &str) -> String {
    let t = golden(name);
    let rows = data_rows(&t).len() as u64;
    assert_eq!(rows, count(id), "{id}: row count of {name}");
    let src = text(id, "source");
    let sha = src
        .split("sha256:")
        .nth(1)
        .unwrap()
        .chars()
        .take(64)
        .collect::<String>();
    assert_eq!(sha256_hex(&t), sha, "{id}: SHA-256 of {name}");
    t
}

/// A binary64 number in hex form `[-]0x<h>.<hhh>p<±e>`.
pub fn parse_hex_f64(s: &str) -> f64 {
    let s = s.trim();
    let (neg, body) = s.strip_prefix('-').map_or((false, s), |b| (true, b));
    let hex = body
        .strip_prefix("0x")
        .unwrap_or_else(|| panic!("not hex: {s}"));
    let (mant, exp) = hex.split_once('p').unwrap();
    let (int, frac) = mant.split_once('.').unwrap_or((mant, ""));
    let m = u64::from_str_radix(&format!("{int}{frac}"), 16).unwrap();
    let shift = i32::try_from(4 * frac.len()).unwrap();
    let e: i32 = exp.parse().unwrap();
    let v = (m as f64) * 2.0_f64.powi(e - shift);
    if neg { -v } else { v }
}

/// The interval of a table's `co`, `oc`, `oo` code.
pub fn interval(code: &str) -> Interval {
    match code {
        "co" => Interval::ClosedOpen,
        "oc" => Interval::OpenClosed,
        "oo" => Interval::Open,
        x => panic!("unknown interval {x}"),
    }
}

pub const INTERVALS: [Interval; 3] = [Interval::ClosedOpen, Interval::OpenClosed, Interval::Open];

/// The code of an interval in the row ids and tables.
pub fn code(i: Interval) -> &'static str {
    match i {
        Interval::ClosedOpen => "co",
        Interval::OpenClosed => "oc",
        Interval::Open => "oo",
    }
}

pub fn consts() -> Consts {
    Consts::new().unwrap()
}

/// The exact value of a finite binary64.
pub fn big_f64(x: f64) -> BigFloat {
    assert!(x.is_finite(), "non-finite {x}");
    BigFloat::from_f64(x, P)
}

/// The exact value of `hi + lo` of a finite backend value.
pub fn big<T: Real>(x: T) -> BigFloat {
    let (h, l) = x.to_parts();
    big_f64(h).add(&big_f64(l), P, RM)
}

/// `n·2^-e` exactly (`n` a hex string below `2^128`, `e ≤ 1000`).
pub fn big_dyadic(n_hex: &str, e: u32, _cc: &mut Consts) -> BigFloat {
    let n = u128::from_str_radix(n_hex, 16).unwrap_or_else(|_| panic!("bad hex {n_hex}"));
    let hi = BigFloat::from_u64((n >> 64) as u64, P);
    let lo = BigFloat::from_u64(n as u64, P);
    let two64 = BigFloat::from_f64(2.0_f64.powi(64), P);
    let v = hi.mul(&two64, P, RM).add(&lo, P, RM);
    v.mul(
        &BigFloat::from_f64(2.0_f64.powi(-i32::try_from(e).unwrap()), P),
        P,
        RM,
    )
}

/// A decimal string at precision `P`.
pub fn dec(s: &str, cc: &mut Consts) -> BigFloat {
    let b = BigFloat::parse(s, Radix::Dec, P, RM, cc);
    assert!(!b.is_nan(), "unparsable decimal {s}");
    b
}

/// `|a − b|` as an f64 (rounded; the measures compare it with bounds).
pub fn abs_diff(a: &BigFloat, b: &BigFloat) -> BigFloat {
    a.sub(b, P, RM).abs()
}

/// A `BigFloat` as an f64 (rounded to 64 bits, then to f64; for comparisons with bounds).
pub fn to_f64(b: &BigFloat) -> f64 {
    if b.is_zero() {
        return 0.0;
    }
    if b.is_inf_pos() {
        return f64::INFINITY;
    }
    let mut r = b.clone();
    r.set_precision(64, RM).unwrap();
    let Some((m, _, s, e, _)) = r.as_raw_parts() else {
        return f64::NAN;
    };
    let top = *m.last().unwrap();
    let v = (top as f64) * 2.0_f64.powi(e - 64);
    if s == Sign::Neg { -v } else { v }
}

/// `a = b` exactly (by the exact difference).
pub fn eq(a: &BigFloat, b: &BigFloat) -> bool {
    a.sub(b, P, RM).is_zero()
}

/// `a < b` exactly.
pub fn lt(a: &BigFloat, b: &BigFloat) -> bool {
    let d = b.sub(a, P, RM);
    !d.is_zero() && d.is_positive()
}

/// Whether two backend values are bit-identical in both words.
pub fn same_bits<T: Real>(a: T, b: T) -> bool {
    let (ah, al) = a.to_parts();
    let (bh, bl) = b.to_parts();
    ah.to_bits() == bh.to_bits() && al.to_bits() == bl.to_bits()
}

/// The unit of a backend's relative measure: `2^-53` (f64) or `2^-106` (double-double).
pub fn unit<T: Real>() -> f64 {
    if T::NAME == DoubleDouble::NAME {
        2.0_f64.powi(-106)
    } else {
        2.0_f64.powi(-53)
    }
}

/// The table code of a backend.
pub fn tag<T: Real>() -> &'static str {
    if T::NAME == DoubleDouble::NAME {
        "DD"
    } else {
        "F64"
    }
}

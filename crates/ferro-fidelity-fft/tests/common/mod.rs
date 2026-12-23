// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Test helpers of ferro-fidelity-fft: a minimal reader of `tests/vectors/fft.toml` (ADR-0003; the
//! schema itself is validated by `tools/trace.py --check`) and of the golden table
//! `tests/vectors/golden/fft_transforms.csv`, a parser of its binary64 hex words, the registered
//! lengths, plans and transforms for any `Real`, and the exact measures (astro-float): relative
//! 2-norm errors against the golden decimals, and high-precision twiddles, chirps and `B`
//! (independent of the crate's double-double generation). Adapted from ferro-fidelity-dual's
//! `tests/common/mod.rs` (each crate's tests stand alone).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    unreachable_pub,
    dead_code,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::suboptimal_flops,
    clippy::float_cmp,
    clippy::collapsible_if,
    clippy::format_collect,
    clippy::cast_sign_loss,
    reason = "test helper: a missing or malformed vector is a test failure; each test binary uses \
              a subset of the helpers"
)]

use astro_float::{BigFloat, Consts, Radix, RoundingMode, Sign};
use ferro_fidelity_fft::{DoubleDouble, Plan, Real, plan_len, work_len};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Oracle working precision (bits): beyond the about 133 bits of a 40-digit golden decimal and the
/// 106 of a double-double.
pub const P: usize = 256;
pub const RM: RoundingMode = RoundingMode::ToEven;

/// The workspace root.
pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

// --- vectors ----------------------------------------------------------------------------------

fn vectors_cached() -> &'static [toml::Table] {
    static CACHE: std::sync::OnceLock<Vec<toml::Table>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let path = root().join("tests/vectors/fft.toml");
        let doc: toml::Table = toml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        doc["vector"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_table().unwrap().clone())
            .collect()
    })
}

/// Every vector of `tests/vectors/fft.toml`, in file order.
pub fn vectors() -> &'static [toml::Table] {
    vectors_cached()
}

/// The table of vector `id` (fails if absent: every row is loaded by id, fail closed).
pub fn vector(id: &str) -> toml::Table {
    if id.starts_with("REAL-") {
        let path = root().join("tests/vectors/real-backends.toml");
        let doc: toml::Table = toml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        return doc["vector"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_table().unwrap().clone())
            .find(|v| v["id"].as_str() == Some(id))
            .unwrap_or_else(|| panic!("no vector {id} in tests/vectors/real-backends.toml"));
    }
    vectors_cached()
        .iter()
        .find(|v| v["id"].as_str() == Some(id))
        .cloned()
        .unwrap_or_else(|| panic!("no vector {id} in tests/vectors/fft.toml"))
}

/// A numeric TOML value, or a decimal string that parses as a binary64 number.
fn number(x: &toml::Value) -> Option<f64> {
    x.as_float()
        .or_else(|| x.as_integer().map(|i| i as f64))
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

    /// The bound of a `defined` row with value 0: its `tolerance.abs`.
    pub fn limit(&self) -> f64 {
        assert!(self.value == 0.0, "{}: not a zero-target row", self.id);
        self.abs
    }

    /// The exact count of an exact row.
    pub fn count(&self) -> u64 {
        assert!(self.abs == 0.0 && self.rel == 0.0, "{}: not exact", self.id);
        assert!(
            self.value >= 0.0 && self.value.fract() == 0.0,
            "{}: not a count",
            self.id
        );
        self.value as u64
    }
}

/// The text of field `key` of row `id`.
pub fn text(id: &str, key: &str) -> String {
    vector(id)[key].as_str().unwrap().to_owned()
}

/// The registered lengths of a backend (`"F64"`, `"DD"`), from the rows `FFT-<B>-N<n>-FWD-BOUND`.
pub fn lengths(backend: &str) -> Vec<usize> {
    let pre = format!("FFT-{backend}-N");
    let mut out: Vec<usize> = vectors()
        .iter()
        .filter_map(|v| {
            let id = v["id"].as_str()?;
            id.strip_prefix(&pre)?
                .strip_suffix("-FWD-BOUND")?
                .parse()
                .ok()
        })
        .collect();
    out.sort_unstable();
    out
}

/// The registered Bluestein lengths of a backend.
pub fn bluestein_lengths(backend: &str) -> Vec<usize> {
    lengths(backend)
        .into_iter()
        .filter(|n| !n.is_power_of_two())
        .collect()
}

/// The backend tag of a `Real` type.
pub fn tag<T: Real>() -> &'static str {
    if T::NAME == "f64" { "F64" } else { "DD" }
}

/// The unit roundoff of a backend: `2^-53` (f64) or `2^-106` (double-double).
pub fn unit<T: Real>() -> f64 {
    if T::NAME == "f64" {
        pow2(-53)
    } else {
        pow2(-106)
    }
}

// --- numbers ----------------------------------------------------------------------------------

/// `2^e` for any `e` in the binary64 range (subnormals included), exactly.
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

/// A binary64 number in the table's hex form `[-]0x<h>.<hhh>p<±e>`, or a decimal.
pub fn parse_f64(s: &str) -> f64 {
    let s = s.trim();
    let (neg, body) = s.strip_prefix('-').map_or((false, s), |b| (true, b));
    let Some(hex) = body.strip_prefix("0x") else {
        return s.parse().unwrap_or_else(|_| panic!("not a number: {s}"));
    };
    let (mant, exp) = hex.split_once('p').unwrap();
    let (int, frac) = mant.split_once('.').unwrap_or((mant, ""));
    let m = u64::from_str_radix(&format!("{int}{frac}"), 16).unwrap();
    let shift = i32::try_from(4 * frac.len()).unwrap();
    let e: i32 = exp.parse().unwrap();
    assert!(m < (1_u64 << 53), "more than 53 bits: {s}");
    let v = (m as f64) * pow2(e - shift);
    if neg { -v } else { v }
}

pub fn consts() -> Consts {
    Consts::new().unwrap()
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
pub fn big<T: Real>(x: T) -> BigFloat {
    let (h, l) = x.to_parts();
    big_f64(h).add(&big_f64(l), P, RM)
}

/// A decimal string at precision `P`.
pub fn dec(s: &str, cc: &mut Consts) -> BigFloat {
    let b = BigFloat::parse(s, Radix::Dec, P, RM, cc);
    assert!(!b.is_nan(), "unparsable decimal {s}");
    b
}

/// A `BigFloat` as the nearest-ish `f64` (for comparisons with bounds).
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
    let v = (top as f64) * pow2(e - 64);
    if s == Sign::Neg { -v } else { v }
}

/// `a > b` (by the sign of the exact difference).
pub fn gt(a: &BigFloat, b: &BigFloat) -> bool {
    let d = a.sub(b, P, RM);
    !d.is_zero() && d.is_positive()
}

/// `|a|² + |b|²` style helpers on complex `BigFloat` pairs.
pub fn abs2(re: &BigFloat, im: &BigFloat) -> BigFloat {
    re.mul(re, P, RM).add(&im.mul(im, P, RM), P, RM)
}

// --- golden table -----------------------------------------------------------------------------

/// One transform of the golden table: the exact input words and the exact DFT decimals.
#[derive(Clone)]
pub struct Golden {
    pub backend: String,
    pub n: usize,
    pub signal: String,
    /// `(re_hi, re_lo, im_hi, im_lo)` per index.
    pub x: Vec<(f64, f64, f64, f64)>,
    /// `(X_re, X_im)` decimals per index.
    pub big_x: Vec<(String, String)>,
}

impl Golden {
    /// The input as backend values.
    pub fn input<T: Real>(&self) -> (Vec<T>, Vec<T>) {
        self.x
            .iter()
            .map(|&(a, b, c, d)| (T::from_parts(a, b), T::from_parts(c, d)))
            .unzip()
    }
}

/// The data lines of a golden table text (after its header line), in order.
fn data_lines(text: &str) -> impl Iterator<Item = &str> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .filter(|l| !l.is_empty())
}

/// Parses a golden table text into transforms keyed by (backend, n, signal).
pub fn parse_golden(text: &str) -> BTreeMap<(String, usize, String), Golden> {
    let mut out: BTreeMap<(String, usize, String), Golden> = BTreeMap::new();
    for line in data_lines(text) {
        let f: Vec<&str> = line.split(',').collect();
        assert_eq!(f.len(), 10, "malformed golden row {line}");
        let n: usize = f[1].parse().unwrap();
        let key = (f[0].to_owned(), n, f[2].to_owned());
        let g = out.entry(key).or_insert_with(|| Golden {
            backend: f[0].to_owned(),
            n,
            signal: f[2].to_owned(),
            x: Vec::new(),
            big_x: Vec::new(),
        });
        let j: usize = f[3].parse().unwrap();
        assert_eq!(j, g.x.len(), "golden rows out of order: {line}");
        g.x.push((
            parse_f64(f[4]),
            parse_f64(f[5]),
            parse_f64(f[6]),
            parse_f64(f[7]),
        ));
        g.big_x.push((f[8].to_owned(), f[9].to_owned()));
    }
    out
}

/// The SHA-256 (hex) of a text.
pub fn sha256_hex(text: &str) -> String {
    let d = Sha256::digest(text.as_bytes());
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// The number of data rows of a golden table text.
pub fn row_count(text: &str) -> usize {
    data_lines(text).count()
}

/// The committed golden table, checked against its pin FFT-GOLDEN-ROWS (row count and SHA-256).
pub fn committed_golden() -> &'static BTreeMap<(String, usize, String), Golden> {
    static CACHE: std::sync::OnceLock<BTreeMap<(String, usize, String), Golden>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let text = std::fs::read_to_string(root().join("tests/vectors/golden/fft_transforms.csv"))
            .unwrap();
        check_pin(&text, "FFT-GOLDEN-ROWS", "sha256:");
        parse_golden(&text)
    })
}

/// Checks a table text against its pin row: the row count, and the SHA-256 written after
/// `marker` in the row's source.
pub fn check_pin(text: &str, id: &str, marker: &str) {
    let pin = Bound::load(id);
    assert_eq!(
        row_count(text) as u64,
        pin.count(),
        "{id}: row count differs from the pin"
    );
    let src = self::text(id, "source");
    let at = src
        .find(marker)
        .unwrap_or_else(|| panic!("{id}: no {marker} in source"));
    let want: String = src[at + marker.len()..]
        .chars()
        .take_while(char::is_ascii_hexdigit)
        .collect();
    assert_eq!(want.len(), 64, "{id}: no SHA-256 after {marker}");
    assert_eq!(sha256_hex(text), want, "{id}: SHA-256 differs from the pin");
}

// --- plans and transforms ---------------------------------------------------------------------

/// A plan's storage: the plan slice and the work slice of length `n`.
pub struct Store<T: Real> {
    pub plan: Vec<T>,
    pub work: Vec<T>,
}

impl<T: Real> Store<T> {
    pub fn new(n: usize) -> Self {
        Self {
            plan: vec![T::ZERO; plan_len(n).unwrap()],
            work: vec![T::ZERO; work_len(n).unwrap()],
        }
    }

    /// Builds the plan (the work slice is reused by the transforms).
    pub fn plan(&mut self, n: usize) -> (Plan<'_, T>, &mut [T]) {
        let plan = Plan::new(n, &mut self.plan, &mut self.work).unwrap();
        (plan, &mut self.work)
    }
}

/// `forward(x)` as new vectors.
pub fn forward<T: Real>(
    plan: &Plan<'_, T>,
    work: &mut [T],
    re: &[T],
    im: &[T],
) -> (Vec<T>, Vec<T>) {
    let (mut r, mut i) = (re.to_vec(), im.to_vec());
    plan.forward(&mut r, &mut i, work).unwrap();
    (r, i)
}

/// `inverse(x)` as new vectors.
pub fn inverse<T: Real>(
    plan: &Plan<'_, T>,
    work: &mut [T],
    re: &[T],
    im: &[T],
) -> (Vec<T>, Vec<T>) {
    let (mut r, mut i) = (re.to_vec(), im.to_vec());
    plan.inverse(&mut r, &mut i, work).unwrap();
    (r, i)
}

/// The relative 2-norm error `‖computed − exact‖₂ / ‖exact‖₂` (exact given as `BigFloat` pairs);
/// `+∞` for a non-finite computed value.
pub fn rel2<T: Real>(re: &[T], im: &[T], exact: &[(BigFloat, BigFloat)]) -> f64 {
    let mut num = BigFloat::from_f64(0.0, P);
    let mut den = BigFloat::from_f64(0.0, P);
    for ((r, i), (er, ei)) in re.iter().zip(im).zip(exact) {
        if !r.is_finite() || !i.is_finite() {
            return f64::INFINITY;
        }
        let dr = big(*r).sub(er, P, RM);
        let di = big(*i).sub(ei, P, RM);
        num = num.add(&abs2(&dr, &di), P, RM);
        den = den.add(&abs2(er, ei), P, RM);
    }
    if den.is_zero() {
        return if num.is_zero() { 0.0 } else { f64::INFINITY };
    }
    to_f64(&num.div(&den, P, RM).sqrt(P, RM))
}

/// The golden DFT of a transform as `BigFloat` pairs.
pub fn exact_dft(g: &Golden, cc: &mut Consts) -> Vec<(BigFloat, BigFloat)> {
    g.big_x
        .iter()
        .map(|(a, b)| (dec(a, cc), dec(b, cc)))
        .collect()
}

/// The significant digits of the golden decimals, as the committed table's header states
/// (`… N significant digits`).
pub fn golden_digits() -> i32 {
    static CACHE: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| {
        let text = std::fs::read_to_string(root().join("tests/vectors/golden/fft_transforms.csv"))
            .unwrap();
        let line = text
            .lines()
            .find(|l| l.starts_with('#') && l.contains("significant digits"))
            .unwrap();
        let before = line.split(" significant digits").next().unwrap();
        before.rsplit(' ').next().unwrap().parse().unwrap()
    })
}

/// The decimal exponent of the leading digit of a decimal string (`None` for zero).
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
        return None;
    }
    Some(-(i32::try_from(zeros).unwrap() + 1) + exp)
}

/// Half a unit in the last place of a golden decimal (0 for an exact zero): the decimal's own
/// rounding, which no computed value can resolve.
pub fn resolution(s: &str, cc: &mut Consts) -> BigFloat {
    match decimal_exponent(s) {
        None => BigFloat::from_f64(0.0, P),
        Some(e) => dec(&format!("5e{}", e - golden_digits()), cc),
    }
}

/// The golden resolutions of a transform, per component.
pub fn exact_resolution(g: &Golden, cc: &mut Consts) -> Vec<(BigFloat, BigFloat)> {
    g.big_x
        .iter()
        .map(|(a, b)| (resolution(a, cc), resolution(b, cc)))
        .collect()
}

/// As [`rel2`], with each component's difference reduced by the golden decimal's resolution
/// (`max(0, |computed − exact| − resolution)`), so that an exactly computed value measures 0.
pub fn rel2_res<T: Real>(
    re: &[T],
    im: &[T],
    exact: &[(BigFloat, BigFloat)],
    res: &[(BigFloat, BigFloat)],
) -> f64 {
    let mut num = BigFloat::from_f64(0.0, P);
    let mut den = BigFloat::from_f64(0.0, P);
    let zero = BigFloat::from_f64(0.0, P);
    let cut = |d: BigFloat, r: &BigFloat| {
        let v = d.abs().sub(r, P, RM);
        if v.is_negative() { zero.clone() } else { v }
    };
    for (((r, i), (er, ei)), (rr, ri)) in re.iter().zip(im).zip(exact).zip(res) {
        if !r.is_finite() || !i.is_finite() {
            return f64::INFINITY;
        }
        let dr = cut(big(*r).sub(er, P, RM), rr);
        let di = cut(big(*i).sub(ei, P, RM), ri);
        num = num.add(&abs2(&dr, &di), P, RM);
        den = den.add(&abs2(er, ei), P, RM);
    }
    if den.is_zero() {
        return if num.is_zero() { 0.0 } else { f64::INFINITY };
    }
    to_f64(&num.div(&den, P, RM).sqrt(P, RM))
}

/// The exact input of a transform as `BigFloat` pairs.
pub fn exact_input(g: &Golden) -> Vec<(BigFloat, BigFloat)> {
    g.x.iter()
        .map(|&(a, b, c, d)| {
            (
                big_f64(a).add(&big_f64(b), P, RM),
                big_f64(c).add(&big_f64(d), P, RM),
            )
        })
        .collect()
}

/// The forward and round-trip errors of one golden transform in backend `T`.
pub fn errors<T: Real>(g: &Golden, cc: &mut Consts) -> (f64, f64) {
    let mut st = Store::<T>::new(g.n);
    let (plan, work) = st.plan(g.n);
    let (xr, xi) = g.input::<T>();
    let (fr, fi) = forward(&plan, work, &xr, &xi);
    let fwd = rel2_res(&fr, &fi, &exact_dft(g, cc), &exact_resolution(g, cc));
    let (rr, ri) = inverse(&plan, work, &fr, &fi);
    let rt = rel2(&rr, &ri, &exact_input(g));
    (fwd, rt)
}

/// The largest forward and round-trip errors of every transform of one (backend, n) in a parsed
/// table, checked against the rows FFT-<B>-N<n>-{FWD,RT}-{BOUND,TARGET}; returns the maxima and
/// the failures.
pub fn check_length<T: Real>(
    table: &BTreeMap<(String, usize, String), Golden>,
    n: usize,
    cc: &mut Consts,
) -> ((f64, f64), Vec<String>) {
    let b = tag::<T>();
    let mut fwd = 0.0_f64;
    let mut rt = 0.0_f64;
    let mut seen = 0;
    for ((bk, nk, _), g) in table.range((b.to_owned(), n, String::new())..) {
        if bk != b || *nk != n {
            break;
        }
        let (f, r) = errors::<T>(g, cc);
        fwd = fwd.max(f);
        rt = rt.max(r);
        seen += 1;
    }
    let mut fails = Vec::new();
    if seen != 8 {
        fails.push(format!(
            "{b} n = {n}: {seen} signals in the table, 8 expected"
        ));
    }
    for (kind, got) in [("FWD", fwd), ("RT", rt)] {
        for which in ["BOUND", "TARGET"] {
            let id = format!("FFT-{b}-N{n}-{kind}-{which}");
            let lim = Bound::load(&id).limit();
            if !(got <= lim) {
                fails.push(format!("{id}: measured {got:.4e} > {lim:.4e}"));
            }
        }
    }
    ((fwd, rt), fails)
}

// --- high-precision references (independent of the crate's plan generation) ------------------

/// `e^(−iφ)`, `φ = (π/4)·s/den`, at precision `P`, with the angle reduced exactly in integers to
/// an octant (so exactly 0 and ±1 where due).
pub fn unit_exact(s: u64, den: u64, cc: &mut Consts) -> (BigFloat, BigFloat) {
    let q = s / den;
    let p = s % den;
    let pp = if q % 2 == 0 { p } else { den - p };
    let zero = BigFloat::from_f64(0.0, P);
    let one = BigFloat::from_f64(1.0, P);
    let (st, ct) = if pp == 0 {
        (zero, one)
    } else {
        let pi = cc.pi(P, RM);
        let th =
            pi.mul(&BigFloat::from_u64(pp, P), P, RM)
                .div(&BigFloat::from_u64(4 * den, P), P, RM);
        (th.sin(P, RM, cc), th.cos(P, RM, cc))
    };
    let (c, sn) = match q % 8 {
        0 => (ct, st),
        1 => (st, ct),
        2 => (st.neg(), ct),
        3 => (ct.neg(), st),
        4 => (ct.neg(), st.neg()),
        5 => (st.neg(), ct.neg()),
        6 => (st, ct.neg()),
        _ => (ct, st.neg()),
    };
    (c, sn.neg())
}

/// The exact twiddle `ω_L^k` (`k < L/2`).
pub fn twiddle_exact(k: usize, len: usize, cc: &mut Consts) -> (BigFloat, BigFloat) {
    unit_exact(8 * k as u64, len as u64, cc)
}

/// The exact chirp `cⱼ = e^(−πi j²/n)`.
pub fn chirp_exact(j: usize, n: usize, cc: &mut Consts) -> (BigFloat, BigFloat) {
    let (j, n) = (j as u64, n as u64);
    unit_exact(4 * ((j * j) % (2 * n)), n, cc)
}

/// The exact `B = DFT_m(b)` of a Bluestein length `n`, by a radix-2 transform at precision `P`
/// with exact twiddles (an error far below 2^-200 relative to ‖B‖∞).
pub fn b_exact(n: usize, cc: &mut Consts) -> Vec<(BigFloat, BigFloat)> {
    let m = (2 * n - 1).next_power_of_two();
    let zero = BigFloat::from_f64(0.0, P);
    let mut re = vec![zero.clone(); m];
    let mut im = vec![zero; m];
    for j in 0..n {
        let (c, s) = chirp_exact(j, n, cc);
        let ms = s.neg();
        re[j] = c.clone();
        im[j] = ms.clone();
        if j != 0 {
            re[m - j] = c;
            im[m - j] = ms;
        }
    }
    let tw: Vec<(BigFloat, BigFloat)> = (0..m / 2).map(|k| twiddle_exact(k, m, cc)).collect();
    let mut j = 0_usize;
    for i in 1..m {
        let mut bit = m >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= m {
        let half = len / 2;
        let stride = m / len;
        for st in (0..m).step_by(len) {
            for k in 0..half {
                let (wr, wi) = &tw[k * stride];
                let (a, b) = (st + k, st + k + half);
                let tr = wr.mul(&re[b], P, RM).sub(&wi.mul(&im[b], P, RM), P, RM);
                let ti = wr.mul(&im[b], P, RM).add(&wi.mul(&re[b], P, RM), P, RM);
                let (ar, ai) = (re[a].clone(), im[a].clone());
                re[a] = ar.add(&tr, P, RM);
                im[a] = ai.add(&ti, P, RM);
                re[b] = ar.sub(&tr, P, RM);
                im[b] = ai.sub(&ti, P, RM);
            }
        }
        len <<= 1;
    }
    re.into_iter().zip(im).collect()
}

/// The f64 ulp error of a component against its exact value (ADR rows FFT-F64-TWIDDLE-ULP): in
/// ulps of the exact value's binade, `2^(e−52)` for `2^e ≤ |exact| < 2^(e+1)`; an exact zero must
/// be computed as 0.
pub fn ulps(v: f64, exact: &BigFloat) -> f64 {
    if exact.is_zero() {
        return if v == 0.0 { 0.0 } else { f64::INFINITY };
    }
    let e = exact.exponent().unwrap() - 1; // |exact| in [2^e, 2^(e+1))
    let d = big_f64(v).sub(exact, P, RM).abs();
    to_f64(&d) / pow2(e - 52)
}

/// The double-double value `hi + lo` of a `DoubleDouble` as `BigFloat`.
pub fn big_dd(x: DoubleDouble) -> BigFloat {
    big(x)
}

// --- plan rows ----------------------------------------------------------------------------------

/// The measures of the plan rows over a set of lengths of one backend.
#[derive(Debug, Default)]
pub struct PlanMeasures {
    /// Largest twiddle error: f64 ulps (componentwise), double-double u² (complex).
    pub twiddle: f64,
    /// Largest chirp error, as `twiddle`.
    pub chirp: f64,
    /// Exact-unit and √½ mismatches (FFT-PLAN-EXACT-UNITS-MISMATCHES).
    pub exact_units: u64,
    /// Failures of the per-length rows (β, G_n, input limit).
    pub fails: Vec<String>,
}

/// The reduced angle `p′` and `den` of `(s, den)`, and whether it is an exact unit (`p′ = 0`) or
/// an odd multiple of π/4 (`p′ = den`).
fn reduced(s: u64, den: u64) -> u64 {
    let q = s / den;
    let p = s % den;
    if q % 2 == 0 { p } else { den - p }
}

/// The error of one computed unit `(cr, ci)` against the exact `(er, ei)`: f64 the larger
/// componentwise ulp error, double-double the complex error in u².
fn unit_error<T: Real>(cr: T, ci: T, er: &BigFloat, ei: &BigFloat) -> f64 {
    if T::NAME == "f64" {
        ulps(cr.to_f64(), er).max(ulps(ci.to_f64(), ei))
    } else {
        let dr = big(cr).sub(er, P, RM);
        let di = big(ci).sub(ei, P, RM);
        to_f64(&abs2(&dr, &di).sqrt(P, RM)) / pow2(-106)
    }
}

/// Checks an exact unit or a √½ point: every component exactly its value (√½ as the registered
/// FFT-SQRT-HALF-HI, plus -LO in double-double, with the sign of the exact value).
fn exact_unit_ok<T: Real>(cr: T, ci: T, er: &BigFloat, ei: &BigFloat, pp: u64) -> bool {
    let half = (
        Bound::load("FFT-SQRT-HALF-HI").value,
        Bound::load("FFT-SQRT-HALF-LO").value,
    );
    let one = |c: T, e: &BigFloat| -> bool {
        let want: T = if pp == 0 {
            T::from_f64(to_f64(e))
        } else {
            let sgn = if e.is_negative() { -1.0 } else { 1.0 };
            if T::NAME == "f64" {
                T::from_f64(sgn * half.0)
            } else {
                T::from_parts(sgn * half.0, sgn * half.1)
            }
        };
        let (a, b) = c.to_parts();
        let (x, y) = want.to_parts();
        a == x && b == y || (a == 0.0 && x == 0.0 && b == 0.0 && y == 0.0)
    };
    one(cr, er) && one(ci, ei)
}

/// Measures the plan rows of backend `T` over the lengths `ns`: twiddle and chirp errors, exact
/// units, and for Bluestein lengths β (FFT-<B>-N<n>-BETA), G_n of the reference B
/// (FFT-N<n>-G) and `Plan::input_limit` (FFT-<B>-N<n>-INPUT-LIMIT, one-sided); radix-2 limits are
/// checked to be exactly MAX/(2n) against the same row.
pub fn plan_rows<T: Real>(ns: &[usize]) -> PlanMeasures {
    let mut cc = consts();
    let mut out = PlanMeasures::default();
    let b = tag::<T>();
    for &n in ns {
        let mut st = Store::<T>::new(n);
        let (plan, _) = st.plan(n);
        let m = plan.conv_len();
        let (twr, twi) = plan.twiddles();
        for k in 0..m / 2 {
            let (s, den) = (8 * k as u64, m as u64);
            let (er, ei) = twiddle_exact(k, m, &mut cc);
            let pp = reduced(s, den);
            if pp == 0 || pp == den {
                if !exact_unit_ok(twr[k], twi[k], &er, &ei, pp) {
                    out.exact_units += 1;
                }
            }
            out.twiddle = out.twiddle.max(unit_error(twr[k], twi[k], &er, &ei));
        }
        let lim_row = Bound::load(&format!("FFT-{b}-N{n}-INPUT-LIMIT"));
        let lim = plan.input_limit().to_f64();
        let lim_hi = plan.input_limit();
        if plan.is_radix2() {
            let want = f64::MAX / (2.0 * n as f64);
            if lim != want || lim_hi.to_parts().1 != 0.0 {
                out.fails.push(format!(
                    "{b} n = {n}: input_limit {lim:e} != MAX/(2n) {want:e}"
                ));
            }
            if !(lim <= lim_row.value && lim >= lim_row.value * (1.0 - lim_row.rel)) {
                out.fails
                    .push(format!("{}: {lim:e} outside the row", lim_row.id));
            }
            continue;
        }
        let (chr, chi) = plan.chirp();
        for j in 0..n {
            let (er, ei) = chirp_exact(j, n, &mut cc);
            let jj = j as u64;
            let pp = reduced(4 * ((jj * jj) % (2 * n as u64)), n as u64);
            if pp == 0 || pp == n as u64 {
                if !exact_unit_ok(chr[j], chi[j], &er, &ei, pp) {
                    out.exact_units += 1;
                }
            }
            out.chirp = out.chirp.max(unit_error(chr[j], chi[j], &er, &ei));
        }
        // β and G_n against the exact B.
        let bx = b_exact(n, &mut cc);
        let mut bmax = BigFloat::from_f64(0.0, P);
        let mut emax = BigFloat::from_f64(0.0, P);
        let (br, bi) = plan.chirp_spectrum();
        for (k, (xr, xi)) in bx.iter().enumerate() {
            let a = abs2(xr, xi).sqrt(P, RM);
            if gt(&a, &bmax) {
                bmax = a;
            }
            let dr = big(br[k]).sub(xr, P, RM);
            let di = big(bi[k]).sub(xi, P, RM);
            let e = abs2(&dr, &di).sqrt(P, RM);
            if gt(&e, &emax) {
                emax = e;
            }
        }
        let beta = to_f64(&emax.div(&bmax, P, RM));
        let beta_row = Bound::load(&format!("FFT-{b}-N{n}-BETA"));
        if !(beta <= beta_row.limit()) {
            out.fails.push(format!(
                "{}: beta {beta:e} > {:e}",
                beta_row.id,
                beta_row.limit()
            ));
        }
        let g = to_f64(&bmax.div(&BigFloat::from_u64(n as u64, P).sqrt(P, RM), P, RM));
        let g_row = Bound::load(&format!("FFT-N{n}-G"));
        if (g - g_row.value).abs() > g_row.rel * g_row.value {
            out.fails.push(format!(
                "{}: reference G_n {g} vs {}",
                g_row.id, g_row.value
            ));
        }
        // input_limit: in [value (1 - rel), value], one-sided (F-4). The row's value is the exact
        // limit rounded up to 17 significant digits, so an excess over the exact limit smaller
        // than about 1e-17 relative would not show here; the crate's factor (1 - 2^-48) keeps the
        // result about 3.6e-15 relative below the exact limit, far beyond that resolution.
        let v = lim_row.value;
        let tol = lim_row.rel;
        let limb = big(lim_hi);
        let vb = BigFloat::from_f64(v, P);
        let lo = vb.mul(&BigFloat::from_f64(1.0 - tol, P), P, RM);
        if gt(&limb, &vb) || gt(&lo, &limb) {
            out.fails.push(format!(
                "{}: input_limit {lim:e} outside [{:e}, {v:e}]",
                lim_row.id,
                v * (1.0 - tol)
            ));
        }
        println!(
            "{b} n = {n}: beta {beta:.3e} (row {:.3e}), G_n {g:.12}, limit {lim:.6e}",
            beta_row.limit()
        );
    }
    out
}

/// The lengths of backend `b` whose transforms the committed golden table holds (the others are
/// measured against the regenerated full table, `tests/full_tables.rs`).
pub fn committed_lengths(b: &str) -> Vec<usize> {
    let mut ns: Vec<usize> = committed_golden()
        .keys()
        .filter(|(bk, _, _)| bk == b)
        .map(|(_, n, _)| *n)
        .collect();
    ns.dedup();
    ns
}

/// The registered lengths of backend `b` not in the committed table.
pub fn full_only_lengths(b: &str) -> Vec<usize> {
    let c = committed_lengths(b);
    lengths(b).into_iter().filter(|n| !c.contains(n)).collect()
}

/// Checks the four plan-unit rows (FFT-F64-TWIDDLE-ULP, -CHIRP-ULP, FFT-DD-TWIDDLE-ERR,
/// -CHIRP-ERR) and FFT-PLAN-EXACT-UNITS-MISMATCHES against measures.
pub fn check_plan_units<T: Real>(m: &PlanMeasures) -> Vec<String> {
    let (tw, ch) = if T::NAME == "f64" {
        ("FFT-F64-TWIDDLE-ULP", "FFT-F64-CHIRP-ULP")
    } else {
        ("FFT-DD-TWIDDLE-ERR", "FFT-DD-CHIRP-ERR")
    };
    let mut fails = m.fails.clone();
    for (id, got) in [(tw, m.twiddle), (ch, m.chirp)] {
        let lim = Bound::load(id).limit();
        if !(got <= lim) {
            fails.push(format!("{id}: {got:e} > {lim:e}"));
        }
    }
    let want = Bound::load("FFT-PLAN-EXACT-UNITS-MISMATCHES").count();
    if m.exact_units != want {
        fails.push(format!(
            "FFT-PLAN-EXACT-UNITS-MISMATCHES: {} mismatches",
            m.exact_units
        ));
    }
    fails
}

// --- property and behaviour rows ----------------------------------------------------------------

/// The number after `key = ` in the quantity text of row `id` (a constant the row registers).
pub fn quantity_number(id: &str, key: &str) -> f64 {
    let q = text(id, "quantity");
    let at = q
        .find(&format!("{key} = "))
        .unwrap_or_else(|| panic!("{id}: no {key} in quantity"));
    let rest = &q[at + key.len() + 3..];
    let num: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | '-' | '+'))
        .collect();
    num.parse()
        .unwrap_or_else(|_| panic!("{id}: bad {key} {num}"))
}

/// The exponent `e` of the first `2^-e` in the quantity text of row `id`.
pub fn quantity_pow2(id: &str) -> i32 {
    let q = text(id, "quantity");
    let at = q
        .find("2^-")
        .unwrap_or_else(|| panic!("{id}: no 2^- in quantity"));
    let num: String = q[at + 3..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    -num.parse::<i32>().unwrap()
}

/// The backend's addition and product rounding units of the property and behaviour rows:
/// `2^-53` in f64; `REAL-DD-ADD-REL-ERR` and `REAL-DD-MUL-REL-ERR` times `2^-106` in double-double.
pub fn round_units<T: Real>() -> (f64, f64) {
    if T::NAME == "f64" {
        (pow2(-53), pow2(-53))
    } else {
        (
            Bound::load("REAL-DD-ADD-REL-ERR").limit() * pow2(-106),
            Bound::load("REAL-DD-MUL-REL-ERR").limit() * pow2(-106),
        )
    }
}

/// `‖a‖₂` of backend values in high precision.
pub fn norm<T: Real>(re: &[T], im: &[T]) -> BigFloat {
    let mut s = BigFloat::from_f64(0.0, P);
    for (r, i) in re.iter().zip(im) {
        s = s.add(&abs2(&big(*r), &big(*i)), P, RM);
    }
    s.sqrt(P, RM)
}

/// The forward bound of a length.
pub fn fwd_bound<T: Real>(n: usize) -> f64 {
    Bound::load(&format!("FFT-{}-N{n}-FWD-BOUND", tag::<T>())).limit()
}

/// The ratios of the linearity, shift (radix-2, n ≥ 2) and Parseval rows of backend `T` over the
/// lengths `ns` of a parsed table (largest ratio of each).
pub fn property_ratios<T: Real>(
    table: &BTreeMap<(String, usize, String), Golden>,
    ns: &[usize],
) -> (f64, f64, f64) {
    let b = tag::<T>();
    let (ub_add, _) = round_units::<T>();
    let kappa = quantity_number(&format!("FFT-{b}-SHIFT-RATIO"), "kappa");
    let (mut lin, mut shift, mut pars) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &n in ns {
        let eps = fwd_bound::<T>(n);
        let mut st = Store::<T>::new(n);
        let (plan, work) = st.plan(n);
        let get = |sig: &str| &table[&(b.to_owned(), n, sig.to_owned())];
        // Parseval, every signal.
        for ((bk, nk, _), g) in table.range((b.to_owned(), n, String::new())..) {
            if bk != b || *nk != n {
                break;
            }
            let (xr, xi) = g.input::<T>();
            let (fr, fi) = forward(&plan, work, &xr, &xi);
            let nx = norm(&xr, &xi);
            let nf = norm(&fr, &fi);
            let nn = BigFloat::from_u64(n as u64, P);
            let lhs = nf.mul(&nf, P, RM);
            let rhs = nx.mul(&nx, P, RM).mul(&nn, P, RM);
            if rhs.is_zero() {
                continue;
            }
            let r = to_f64(&lhs.sub(&rhs, P, RM).abs().div(&rhs, P, RM)) / (2.0 * eps + eps * eps);
            pars = pars.max(r);
        }
        // Linearity: x = data, y = tone_off, z = x + y in the backend.
        let (xr, xi) = get("data").input::<T>();
        let (yr, yi) = get("tone_off").input::<T>();
        let zr: Vec<T> = xr.iter().zip(&yr).map(|(a, c)| *a + *c).collect();
        let zi: Vec<T> = xi.iter().zip(&yi).map(|(a, c)| *a + *c).collect();
        let (fxr, fxi) = forward(&plan, work, &xr, &xi);
        let (fyr, fyi) = forward(&plan, work, &yr, &yi);
        let (fzr, fzi) = forward(&plan, work, &zr, &zi);
        let mut d = BigFloat::from_f64(0.0, P);
        for k in 0..n {
            let dr = big(fzr[k])
                .sub(&big(fxr[k]), P, RM)
                .sub(&big(fyr[k]), P, RM);
            let di = big(fzi[k])
                .sub(&big(fxi[k]), P, RM)
                .sub(&big(fyi[k]), P, RM);
            d = d.add(&abs2(&dr, &di), P, RM);
        }
        let den = norm(&fxr, &fxi).add(&norm(&fyr, &fyi), P, RM);
        let l = to_f64(&d.sqrt(P, RM).div(&den, P, RM)) / (ub_add + eps * (3.0 + ub_add));
        lin = lin.max(l);
        // Shift (radix-2 lengths n >= 2): F(Sx)_k = w^k F(x)_k with the plan's twiddles.
        if n.is_power_of_two() && n >= 2 {
            let sr: Vec<T> = (0..n).map(|j| xr[(j + n - 1) % n]).collect();
            let si: Vec<T> = (0..n).map(|j| xi[(j + n - 1) % n]).collect();
            let (fsr, fsi) = forward(&plan, work, &sr, &si);
            let (twr, twi) = plan.twiddles();
            let mut d = BigFloat::from_f64(0.0, P);
            for k in 0..n {
                let (wr, wi) = if k < n / 2 {
                    (twr[k], twi[k])
                } else {
                    (-twr[k - n / 2], -twi[k - n / 2])
                };
                let pr = wr * fxr[k] - wi * fxi[k];
                let pi = wr * fxi[k] + wi * fxr[k];
                let dr = big(fsr[k]).sub(&big(pr), P, RM);
                let di = big(fsi[k]).sub(&big(pi), P, RM);
                d = d.add(&abs2(&dr, &di), P, RM);
            }
            let r = to_f64(&d.sqrt(P, RM).div(&norm(&fxr, &fxi), P, RM))
                / (2.0 * eps + kappa * (1.0 + eps));
            shift = shift.max(r);
        }
    }
    (lin, shift, pars)
}

/// Checks the three property rows of backend `T` against ratios.
pub fn check_properties<T: Real>(r: (f64, f64, f64)) -> Vec<String> {
    let b = tag::<T>();
    let mut fails = Vec::new();
    for (name, got) in [("LINEARITY", r.0), ("SHIFT", r.1), ("PARSEVAL", r.2)] {
        let id = format!("FFT-{b}-{name}-RATIO");
        let lim = Bound::load(&id).limit();
        if !(got <= lim) {
            fails.push(format!("{id}: ratio {got:e} > {lim}"));
        }
    }
    fails
}

/// The overflow-edge mismatches of backend `T` over lengths `ns` (FFT-<B>-OVERFLOW-EDGE-MISMATCHES):
/// at `s = input_limit()` the worst-case input (`s·cⱼ` with the table's chirp signal for
/// Bluestein, `(s, 0)` for radix-2) must give a finite output with `X/s` within the forward bound
/// plus the input's rounding of the exact transform of `c`.
pub fn overflow_edge_mismatches<T: Real>(
    table: &BTreeMap<(String, usize, String), Golden>,
    ns: &[usize],
    cc: &mut Consts,
) -> Vec<String> {
    let b = tag::<T>();
    let (_, ub_mul) = round_units::<T>();
    let mut fails = Vec::new();
    for &n in ns {
        let eps = fwd_bound::<T>(n);
        let mut st = Store::<T>::new(n);
        let (plan, work) = st.plan(n);
        let s = plan.input_limit();
        let (cr, ci, exact): (Vec<T>, Vec<T>, Vec<(BigFloat, BigFloat)>) = if plan.is_radix2() {
            let zero = BigFloat::from_f64(0.0, P);
            let mut ex = vec![(zero.clone(), zero.clone()); n];
            ex[0].0 = BigFloat::from_u64(n as u64, P);
            (vec![T::ONE; n], vec![T::ZERO; n], ex)
        } else {
            let g = &table[&(b.to_owned(), n, "chirp".to_owned())];
            let (r, i) = g.input::<T>();
            (r, i, exact_dft(g, cc))
        };
        let xr: Vec<T> = cr.iter().map(|v| *v * s).collect();
        let xi: Vec<T> = ci.iter().map(|v| *v * s).collect();
        let (fr, fi) = forward(&plan, work, &xr, &xi);
        if fr.iter().chain(&fi).any(|v| !v.is_finite()) {
            fails.push(format!("{b} n = {n}: non-finite output at the limit"));
            continue;
        }
        let sb = big(s);
        let mut num = BigFloat::from_f64(0.0, P);
        let mut den = BigFloat::from_f64(0.0, P);
        for k in 0..n {
            let dr = big(fr[k]).div(&sb, P, RM).sub(&exact[k].0, P, RM);
            let di = big(fi[k]).div(&sb, P, RM).sub(&exact[k].1, P, RM);
            num = num.add(&abs2(&dr, &di), P, RM);
            den = den.add(&abs2(&exact[k].0, &exact[k].1), P, RM);
        }
        let e = to_f64(&num.div(&den, P, RM).sqrt(P, RM));
        let lim = eps + ub_mul * (1.0 + eps);
        if !(e <= lim) {
            fails.push(format!("{b} n = {n}: X/s error {e:e} > {lim:e}"));
        }
    }
    fails
}

/// The underflow mismatches of backend `T` over lengths `ns` (FFT-<B>-UNDERFLOW-MISMATCHES).
pub fn underflow_mismatches<T: Real>(ns: &[usize]) -> Vec<String> {
    let b = tag::<T>();
    let e = quantity_pow2(&format!("FFT-{b}-UNDERFLOW-MISMATCHES"));
    let v = pow2(e);
    let mut fails = Vec::new();
    for &n in ns {
        let eps = fwd_bound::<T>(n);
        let tau = Bound::load(&format!("FFT-{b}-N{n}-TAU")).value;
        let mut st = Store::<T>::new(n);
        let (plan, work) = st.plan(n);
        let x = vec![T::from_f64(v); n];
        let (fr, fi) = forward(&plan, work, &x, &x);
        if fr.iter().chain(&fi).any(|v| !v.is_finite()) {
            fails.push(format!("{b} n = {n}: non-finite output"));
            continue;
        }
        let xv = big_f64(v).mul(&BigFloat::from_u64(n as u64, P), P, RM);
        let mut num = BigFloat::from_f64(0.0, P);
        for k in 0..n {
            let (er, ei) = if k == 0 {
                (xv.clone(), xv.clone())
            } else {
                (BigFloat::from_f64(0.0, P), BigFloat::from_f64(0.0, P))
            };
            num = num.add(
                &abs2(&big(fr[k]).sub(&er, P, RM), &big(fi[k]).sub(&ei, P, RM)),
                P,
                RM,
            );
        }
        let err = num.sqrt(P, RM);
        let nx = abs2(&xv, &xv).sqrt(P, RM);
        let lim = nx
            .mul(&BigFloat::from_f64(eps, P), P, RM)
            .add(&big_f64(tau), P, RM);
        if gt(&err, &lim) {
            fails.push(format!(
                "{b} n = {n}: error {:e} > {:e}",
                to_f64(&err),
                to_f64(&lim)
            ));
        }
    }
    fails
}

/// The number right after `prefix` in the quantity text of row `id`.
pub fn quantity_after(id: &str, prefix: &str) -> f64 {
    let q = text(id, "quantity");
    let at = q
        .find(prefix)
        .unwrap_or_else(|| panic!("{id}: no {prefix:?} in quantity"));
    let num: String = q[at + prefix.len()..]
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    num.parse().unwrap()
}

/// The rule of FFT-DUAL-LINEARITY-MISMATCHES (reworded by the golden-change PR #94), as its
/// quantity states it; the tests check that the row still says so (fail closed).
pub const DUAL_WORD_RULE: &str = "a word that is a zero (of either sign) in both counts as equal; every other word compares bit for bit";

/// The row's word comparison: equal bits, or both words a zero of either sign (a zero never equals
/// a non-zero).
pub fn dual_word_eq(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0)
}

/// The dual mismatches of FFT-DUAL-LINEARITY-MISMATCHES for backend `T` over lengths `ns`: with
/// each signal as the values, tone_off as derivative part 1 and chirp as part 2, the output
/// derivative components (forward and inverse) that differ from the transform of the parts as
/// plain data, compared word by word by [`dual_word_eq`]. Checks first that the row states that
/// rule.
pub fn dual_mismatches<T: Real>(
    table: &BTreeMap<(String, usize, String), Golden>,
    ns: &[usize],
) -> u64 {
    use ferro_fidelity_dual::Dual;
    let q = text("FFT-DUAL-LINEARITY-MISMATCHES", "quantity");
    assert!(
        q.contains(DUAL_WORD_RULE),
        "FFT-DUAL-LINEARITY-MISMATCHES no longer states the word rule the test implements"
    );
    let b = tag::<T>();
    let same = |x: T, y: T| {
        let ((xh, xl), (yh, yl)) = (x.to_parts(), y.to_parts());
        dual_word_eq(xh, yh) && dual_word_eq(xl, yl)
    };
    let mut bad = 0;
    for &n in ns {
        let (d1r, d1i) = table[&(b.to_owned(), n, "tone_off".to_owned())].input::<T>();
        let (d2r, d2i) = table[&(b.to_owned(), n, "chirp".to_owned())].input::<T>();
        let mut st = Store::<T>::new(n);
        let (plan, work) = st.plan(n);
        let mut sd = Store::<Dual<T, 2>>::new(n);
        let (pd, wd) = sd.plan(n);
        let parts = [
            [
                forward(&plan, work, &d1r, &d1i),
                forward(&plan, work, &d2r, &d2i),
            ],
            [
                inverse(&plan, work, &d1r, &d1i),
                inverse(&plan, work, &d2r, &d2i),
            ],
        ];
        for ((bk, nk, _), g) in table.range((b.to_owned(), n, String::new())..) {
            if bk != b || *nk != n {
                break;
            }
            let (vr, vi) = g.input::<T>();
            let xr: Vec<Dual<T, 2>> = (0..n).map(|j| Dual::new(vr[j], [d1r[j], d2r[j]])).collect();
            let xi: Vec<Dual<T, 2>> = (0..n).map(|j| Dual::new(vi[j], [d1i[j], d2i[j]])).collect();
            for (dir, want) in parts.iter().enumerate() {
                let (yr, yi) = if dir == 0 {
                    forward(&pd, wd, &xr, &xi)
                } else {
                    inverse(&pd, wd, &xr, &xi)
                };
                for (c, (wr, wi)) in want.iter().enumerate() {
                    for k in 0..n {
                        for (got, want) in [
                            (yr[k].derivative()[c], wr[k]),
                            (yi[k].derivative()[c], wi[k]),
                        ] {
                            if !same(got, want) {
                                bad += 1;
                                if std::env::var_os("FFT_DEBUG").is_some() {
                                    println!(
                                        "{b} n = {n} {} dir {dir} c {c} k {k}: {got:?} vs {want:?}",
                                        g.signal
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    bad
}

// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-036 (and NUM-006): the reproducibility digest set DUAL of ferro-fidelity-dual (ROADMAP
//! sub-step 11.4, ADR-0013 Determinism). The test hashes value and derivative bits of `Dual<R, N>`
//! in f64 and double-double over a frozen list of runs and compares the SHA-256 with the regression
//! pins DUAL-F64-REPRO-DIGEST and DUAL-DD-REPRO-DIGEST of
//! `tests/vectors/reproducibility-digest.toml`, and the number of named runs with their `-RUNS`
//! rows. The encoding is the ROOTS/QUAD/LSQ/ODE one: reals as their leading and trailing binary64
//! words, sizes as u64, little-endian, NaN words hashed as one canonical NaN, the digest read as a
//! big-endian unsigned integer.
//!
//! The runs, in order (each a name group):
//! 1. `constants`: `LN_2_PARTS` and `LN_10_PARTS` as backend values.
//! 2. One run per operation of the frozen list [`OPS`]: every row of the backend's grid in
//!    `tests/vectors/golden/dual_derivatives.csv` (the table is frozen by its SHA-256, registered in
//!    DUAL-GOLDEN-DERIV-ROWS), each as its case and component index, then the value and derivative
//!    of the operation on `Dual<R, 1>` seeded with the row's directions, then the value and all four
//!    derivative components on `Dual<R, 4>` seeded with (direction, 0, argument, −direction).
//! 3. One run per convention row `DUAL-CONV-*` of `tests/vectors/dual.toml` (the number checked
//!    against API-007's notes): the value and all four derivative components of the case on
//!    `Dual<R, 4>`, the case's components first and the rest zero.
//! 4. One run per point of the backend in `tests/vectors/golden/dual_compositions.csv` (frozen by its
//!    SHA-256, registered in DUAL-GOLDEN-COMPOSE-ROWS): the function's value parts and Jacobian on
//!    `Dual<R, 4>`, then the Jacobian of `jacobian_chunked` with two directions per evaluation.
//!
//! The grids lie inside the stated domains; the conventions are registered rows; so the inputs avoid
//! the open special-value questions of the elementary functions (issue #85) except where a
//! registered convention row fixes the expected result.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::print_stdout,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{
    Dd, Param, apply, compose, compose_points, deriv_rows, dual_jacobian, parse_f64, parse_r, root,
    text, vectors,
};
use ferro_fidelity_dual::{Dual, LN_2_PARTS, LN_10_PARTS, Real, jacobian_chunked};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// The operations of digest set DUAL, in run order (frozen with the pins; every operation of the
/// golden table, `sin_cos` as its two parts).
const OPS: [&str; 41] = [
    "add",
    "sub",
    "mul",
    "div",
    "mul_add",
    "neg",
    "recip",
    "scale",
    "abs",
    "max",
    "min",
    "sqrt",
    "cbrt",
    "hypot",
    "exp",
    "exp_m1",
    "exp2",
    "ln",
    "log2",
    "log10",
    "ln_1p",
    "powf",
    "powi",
    "sin",
    "cos",
    "sin_cos.sin",
    "sin_cos.cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atanh",
    "atan2",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "floor",
    "round",
    "rem_euclid",
];

// --- hashing -----------------------------------------------------------------------------------

/// Hashes names, words and sizes (NaN words canonicalised) and counts the named runs.
struct Hasher {
    sha: Sha256,
    runs: u64,
    words: u64,
}

impl Hasher {
    fn name(&mut self, name: &str) {
        self.runs += 1;
        self.sha.update(name.as_bytes());
    }

    fn real<R: Real>(&mut self, x: R) {
        let (hi, lo) = x.to_parts();
        for w in [hi, lo] {
            let bits = if w.is_nan() {
                f64::NAN.to_bits()
            } else {
                w.to_bits()
            };
            self.sha.update(bits.to_le_bytes());
            self.words += 1;
        }
    }

    fn dual<R: Real, const N: usize>(&mut self, x: &Dual<R, N>) {
        self.real(x.value());
        for &d in x.derivative() {
            self.real(d);
        }
    }

    fn size(&mut self, n: usize) {
        self.sha.update(u64::try_from(n).unwrap().to_le_bytes());
        self.words += 1;
    }
}

// --- frozen inputs ----------------------------------------------------------------------------------

/// The SHA-256 (lower-case hex) of a golden table as registered in the `source` of row `id`.
fn registered_sha(id: &str) -> String {
    let source = text(id, "source");
    let at = source.find("sha256:").unwrap();
    source[at + "sha256:".len()..]
        .chars()
        .take_while(char::is_ascii_hexdigit)
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").unwrap();
        s
    })
}

/// The golden tables are the registered ones (the grids of the set are frozen with the pins).
fn check_tables() {
    for (id, name) in [
        ("DUAL-GOLDEN-DERIV-ROWS", "dual_derivatives.csv"),
        ("DUAL-GOLDEN-COMPOSE-ROWS", "dual_compositions.csv"),
    ] {
        let bytes = std::fs::read(root().join("tests/vectors/golden").join(name)).unwrap();
        assert_eq!(
            hex(&Sha256::digest(&bytes)),
            registered_sha(id),
            "{name}: not the table registered in {id}"
        );
    }
}

// --- conventions -----------------------------------------------------------------------------------

/// The bracketed list after `key = [` in a row's notes, split at top-level separators `sep`.
fn list(notes: &str, key: &str, sep: char) -> Option<Vec<String>> {
    let at = notes.find(&format!("{key} = ["))?;
    let rest = &notes[at + key.len() + 4..];
    let end = rest.find(']').unwrap();
    Some(
        rest[..end]
            .split(sep)
            .map(|s| s.trim().to_owned())
            .collect(),
    )
}

/// The scalar after `key = ` up to `;`.
fn scalar(notes: &str, key: &str) -> Option<String> {
    let at = notes.find(&format!("{key} = "))?;
    let rest = &notes[at + key.len() + 3..];
    Some(rest[..rest.find(';').unwrap()].trim().to_owned())
}

/// A convention case on `Dual<R, 4>`: the case's components first, the rest zero.
fn convention<R: Real>(id: &str) -> Dual<R, 4> {
    let notes = text(id, "notes");
    let op = scalar(&notes, "op").unwrap();
    let args: Vec<f64> = list(&notes, "args", ',')
        .unwrap()
        .iter()
        .map(|s| parse_f64(s))
        .collect();
    let dirs: Vec<Vec<f64>> = list(&notes, "dirs", ';')
        .unwrap()
        .iter()
        .map(|c| c.split(',').map(|s| parse_f64(s.trim())).collect())
        .collect();
    let param = scalar(&notes, "param").map_or(Param::None, |p| common::parse_param(&op, &p));
    assert!(dirs.len() <= 4, "{id}: more than four components");
    let duals: Vec<Dual<R, 4>> = (0..args.len())
        .map(|i| {
            let mut d = [R::ZERO; 4];
            for (o, comp) in d.iter_mut().zip(&dirs) {
                *o = R::from_f64(comp[i]);
            }
            Dual::new(R::from_f64(args[i]), d)
        })
        .collect();
    apply(&op, &duals, param)
}

/// The number of convention rows as API-007's notes state it (not read from the vector file).
fn registered_convention_rows() -> usize {
    let api = std::fs::read_to_string(root().join("docs/requirements/API.md")).unwrap();
    let text = api.split_whitespace().collect::<Vec<_>>().join(" ");
    let at = text.find(" DUAL-CONV-* rows are registered").unwrap();
    text[..at].rsplit(' ').next().unwrap().parse().unwrap()
}

// --- the runs ---------------------------------------------------------------------------------------

fn hash_constants<R: Real>(h: &mut Hasher) {
    h.name("constants");
    h.real(R::from_parts(LN_2_PARTS.0, LN_2_PARTS.1));
    h.real(R::from_parts(LN_10_PARTS.0, LN_10_PARTS.1));
}

fn hash_grids<R: Real>(h: &mut Hasher, backend: &str) {
    let rows = deriv_rows();
    let in_table: BTreeSet<&str> = rows
        .iter()
        .filter(|r| r.backend == backend)
        .map(|r| r.op.as_str())
        .collect();
    let frozen: BTreeSet<&str> = OPS.into_iter().collect();
    assert_eq!(
        in_table, frozen,
        "{backend}: operations of the golden table"
    );
    for op in OPS {
        h.name(&format!("grid {op}"));
        for row in rows.iter().filter(|r| r.backend == backend && r.op == op) {
            h.size(row.case);
            h.size(row.component);
            let args: Vec<R> = row.args.iter().map(|a| parse_r::<R>(a)).collect();
            let dirs: Vec<R> = row.dirs.iter().map(|d| parse_r::<R>(d)).collect();
            let one: Vec<Dual<R, 1>> = args
                .iter()
                .zip(&dirs)
                .map(|(&a, &d)| Dual::new(a, [d]))
                .collect();
            h.dual(&apply(op, &one, row.param));
            let four: Vec<Dual<R, 4>> = args
                .iter()
                .zip(&dirs)
                .map(|(&a, &d)| Dual::new(a, [d, R::ZERO, a, -d]))
                .collect();
            h.dual(&apply(op, &four, row.param));
        }
    }
}

fn hash_conventions<R: Real>(h: &mut Hasher) {
    let ids: Vec<String> = vectors()
        .iter()
        .filter_map(|v| v["id"].as_str())
        .filter(|id| id.starts_with("DUAL-CONV-"))
        .map(str::to_owned)
        .collect();
    assert_eq!(
        ids.len(),
        registered_convention_rows(),
        "convention rows of tests/vectors/dual.toml"
    );
    for id in &ids {
        h.name(id);
        h.dual(&convention::<R>(id));
    }
}

fn hash_compositions<R: Real>(h: &mut Hasher, backend: &str) {
    for p in compose_points().iter().filter(|p| p.backend == backend) {
        h.name(&format!("compose {} {}", p.fid, p.point));
        let x: Vec<R> = p.args.iter().map(|a| parse_r::<R>(a)).collect();
        let (jac, values) = dual_jacobian(&p.fid, &x);
        for v in values {
            h.real(v);
        }
        for row in jac {
            for e in row {
                h.real(e);
            }
        }
        let m = p.jac.len();
        let n = x.len();
        let mut xd = vec![Dual::<R, 2>::constant(R::ZERO); n];
        let mut yd = vec![Dual::<R, 2>::constant(R::ZERO); m];
        let mut out = vec![R::ZERO; m * n];
        let fid = p.fid.clone();
        jacobian_chunked(
            |xs: &[Dual<R, 2>], ys: &mut [Dual<R, 2>]| {
                for (o, v) in ys.iter_mut().zip(compose(&fid, xs)) {
                    *o = v;
                }
            },
            &x,
            &mut xd,
            &mut yd,
            &mut out,
        )
        .unwrap();
        h.size(m);
        h.size(n);
        for e in out {
            h.real(e);
        }
    }
}

// --- the digest ---------------------------------------------------------------------------------------

/// The vector `id` of `tests/vectors/reproducibility-digest.toml`.
fn digest_vector(id: &str) -> toml::Table {
    let path = root().join("tests/vectors/reproducibility-digest.toml");
    let doc: toml::Table = toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    doc["vector"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_table().unwrap())
        .find(|t| t["id"].as_str() == Some(id))
        .unwrap_or_else(|| panic!("no vector {id} in tests/vectors/reproducibility-digest.toml"))
        .clone()
}

/// The digest as a big-endian unsigned decimal integer.
fn decimal(bytes: &[u8]) -> String {
    let mut n = bytes.to_vec();
    let mut digits = Vec::new();
    while n.iter().any(|&b| b != 0) {
        let mut rem = 0_u32;
        for b in &mut n {
            let cur = rem * 256 + u32::from(*b);
            *b = u8::try_from(cur / 10).unwrap();
            rem = cur % 10;
        }
        digits.push(char::from_digit(rem, 10).unwrap());
    }
    if digits.is_empty() {
        digits.push('0');
    }
    digits.iter().rev().collect()
}

/// Compute the digest of backend `R` and compare it and its run count with the vectors `id` and
/// `<id>-RUNS`.
fn check_digest<R: Real>(id: &str, backend: &str) {
    check_tables();
    let mut h = Hasher {
        sha: Sha256::new(),
        runs: 0,
        words: 0,
    };
    hash_constants::<R>(&mut h);
    hash_grids::<R>(&mut h, backend);
    hash_conventions::<R>(&mut h);
    hash_compositions::<R>(&mut h, backend);
    let (runs, words) = (h.runs, h.words);
    let bytes = h.sha.finalize();
    let got = decimal(&bytes);
    let expected = digest_vector(id)["value"]
        .as_str()
        .expect("digest value is a decimal string")
        .trim()
        .to_owned();
    let runs_id = format!("{id}-RUNS");
    let expected_runs = digest_vector(&runs_id)["value"]
        .as_integer()
        .expect("run count is an integer");
    println!(
        "{id}: {runs} named runs, {words} words, SHA-256 {} = {got} (expected {expected}, \
         {expected_runs} runs)",
        hex(&bytes)
    );
    assert_eq!(
        i64::try_from(runs).unwrap(),
        expected_runs,
        "{runs_id}: number of named runs changed"
    );
    assert_eq!(got, expected, "{id}: reproducibility digest changed");
}

/// The SHA-256 digest of the f64 runs of digest set DUAL (value and derivative bits on the grids,
/// the conventions and the compositions) equals the committed value, and so does the number of
/// named runs (regression pins, identical on every supported target).
///
/// Verifies: NUM-036, NUM-006
#[test]
fn f64_dual_runs_match_reproducibility_digest() {
    check_digest::<f64>("DUAL-F64-REPRO-DIGEST", "F64");
}

/// The SHA-256 digest of the double-double runs of digest set DUAL equals the committed value, and
/// so does the number of named runs (regression pins, identical on every supported target).
///
/// Verifies: NUM-036, NUM-006
#[test]
fn dd_dual_runs_match_reproducibility_digest() {
    check_digest::<Dd>("DUAL-DD-REPRO-DIGEST", "DD");
}

/// The decimal conversion of the digest is right on values whose decimal form is known by
/// construction.
#[test]
fn digest_decimal_conversion() {
    assert_eq!(decimal(&[0, 0]), "0");
    assert_eq!(decimal(&[1, 0]), (u32::from(u8::MAX) + 1).to_string());
    assert_eq!(decimal(&[u8::MAX; 8]), u64::MAX.to_string());
}

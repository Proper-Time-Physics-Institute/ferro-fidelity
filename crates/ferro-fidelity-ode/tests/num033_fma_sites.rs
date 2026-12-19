// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-033 (ADR-0012, Determinism: "FMA only where written"): no code of ferro-fidelity-ode calls
//! a fused multiply-add outside the sites listed in the crate ([`FMA_SITES`], empty), counted
//! against the row ODE-FMA-SITES-MISMATCHES of `tests/vectors/ode.toml` (exact, 0 calls).
//!
//! The scan is syntactic and covers every syntax: every file under `src/`, whole (unit-test
//! modules included), with comments, string and char literals removed, read as identifiers (so
//! that a spaced call or one split over lines is found). A call is any identifier `mul_add` (method, `Real::`,
//! `T::`, `f64::` or `<f64>::` path) or `fma`, `fmaf`, `fmaf16`, `fmaf32`, `fmaf64`, `fmaf128`
//! (`libm::fma`, `f64_math::fma`, the intrinsics), followed by `(` or used as a path value. Its
//! site is `<file>::<the nearest enclosing fn>`. The NUM-006 scan (`num006_source_scan.rs`)
//! already bans the method-call syntax `x.mul_add(…)`; this scan adds the path forms, which that
//! scan allows for the other rounding functions.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::Bound;
use ferro_fidelity_ode::FMA_SITES;

/// The identifiers that name a fused multiply-add.
const FMA_NAMES: &[&str] = &[
    "mul_add", "fma", "fmaf", "fmaf16", "fmaf32", "fmaf64", "fmaf128",
];

/// The source with `//` and `/* */` comments, string literals and char literals blanked out
/// (lifetimes are kept). The same normalisation as `num006_source_scan.rs`.
fn strip(src: &str) -> String {
    let c: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < c.len() {
        let next = c.get(i + 1).copied();
        match c[i] {
            '/' if next == Some('/') => {
                while i < c.len() && c[i] != '\n' {
                    i += 1;
                }
                continue;
            }
            '/' if next == Some('*') => {
                i += 2;
                while i < c.len() && !(c[i - 1] == '*' && c[i] == '/') {
                    i += 1;
                }
                out.push(' ');
            }
            '"' => {
                i += 1;
                while i < c.len() && c[i] != '"' {
                    i += if c[i] == '\\' { 2 } else { 1 };
                }
                out.push_str("\"\"");
            }
            '\'' if c.get(i + 2) == Some(&'\'') => {
                i += 2;
                out.push_str("' '");
            }
            '\'' if next == Some('\\') => {
                i += 2;
                while i < c.len() && c[i] != '\'' {
                    i += 1;
                }
                out.push_str("' '");
            }
            ch => out.push(ch),
        }
        i += 1;
    }
    out
}

/// The identifiers of `code` with their byte offsets (an identifier never spans whitespace, so
/// `f64 :: mul_add (` and a call split over lines give `mul_add`).
fn identifiers(code: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut start = None;
    for (k, ch) in code.char_indices().chain([(code.len(), ' ')]) {
        let word = ch.is_alphanumeric() || ch == '_';
        match (start, word) {
            (None, true) => start = Some(k),
            (Some(s), false) => {
                out.push((s, &code[s..k]));
                start = None;
            }
            _ => {}
        }
    }
    out
}

/// Every fused multiply-add in `src` as its site `<file>::<fn>`, the nearest `fn name` declared
/// before it (`<file>::<top level>` before any), one entry per call. A `fn` followed by `(` is a
/// function-pointer type, not a declaration.
fn fma_calls(file: &str, src: &str) -> Vec<String> {
    let code = strip(src);
    let ids = identifiers(&code);
    let mut current = "<top level>";
    let mut out = Vec::new();
    for (k, &(at, id)) in ids.iter().enumerate() {
        if id == "fn" {
            let rest = code[at + id.len()..].trim_start();
            let declares = rest
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric() || c == '_');
            if let (true, Some(&(_, name))) = (declares, ids.get(k + 1)) {
                current = name;
            }
        }
        if FMA_NAMES.contains(&id) {
            out.push(format!("{file}::{current}"));
        }
    }
    out
}

/// The calls of `src` outside `sites`.
fn outside(file: &str, src: &str, sites: &[&str]) -> Vec<String> {
    fma_calls(file, src)
        .into_iter()
        .filter(|s| !sites.contains(&s.as_str()))
        .collect()
}

/// No fused multiply-add in ferro-fidelity-ode outside [`FMA_SITES`]; the count is the row's.
///
/// Verifies: NUM-033
#[test]
fn no_fma_outside_the_listed_sites() {
    let id = "ODE-FMA-SITES-MISMATCHES";
    let row = Bound::load(id);
    assert_eq!(row.unit, "calls", "{id}: unit");
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "rs"))
        .collect();
    files.sort();
    assert!(files.len() > 1, "no source files found in {dir}");
    let mut found = Vec::new();
    let mut listed_seen = Vec::new();
    for path in &files {
        let src = std::fs::read_to_string(path).unwrap();
        let file = path.file_name().unwrap().to_string_lossy().into_owned();
        found.extend(outside(&file, &src, FMA_SITES));
        listed_seen.extend(fma_calls(&file, &src));
    }
    // A listed site without a call is stale and must be removed from the list.
    for site in FMA_SITES {
        assert!(
            listed_seen.iter().any(|s| s == site),
            "FMA_SITES lists {site}, which has no fused multiply-add"
        );
    }
    println!(
        "{id}: {} calls outside FMA_SITES {FMA_SITES:?}",
        found.len()
    );
    assert_eq!(
        u32::try_from(found.len()).unwrap(),
        row.count(),
        "{id}: fused multiply-adds outside the listed sites: {found:?}"
    );
}

/// The scan finds every syntax of a fused multiply-add and its enclosing function, ignores
/// comments, literals and longer identifiers, and admits a listed site only.
///
/// Verifies: NUM-033
#[test]
fn the_scan_finds_every_fma_syntax() {
    let found = [
        "fn a(x: f64) -> f64 { x.mul_add(x, x) }",
        "fn a<T: Real>(x: T) -> T { Real::mul_add(x, x, x) }",
        "fn a<T: Real>(x: T) -> T { T::mul_add(x, x, x) }",
        "fn a(x: f64) -> f64 { f64 :: mul_add\n (x, x, x) }",
        "fn a(x: f64) -> f64 { <f64>::mul_add(x, x, x) }",
        "fn a(x: f64) -> f64 { libm::fma(x, x, x) }",
        "fn a(x: f64) -> f64 { ferro_fidelity_real::f64_math::fma(x, x, x) }",
        "fn a(x: f64) -> f64 { core::intrinsics::fmaf64(x, x, x) }",
        "fn a(x: f32) -> f32 { libm::fmaf(x, x, x) }",
        "fn a() -> fn(f64, f64, f64) -> f64 { f64::mul_add }",
        "#[cfg(test)] mod tests { fn a(x: f64) -> f64 { x.mul_add(x, x) } }",
    ];
    for src in found {
        assert_eq!(outside("t.rs", src, &[]), ["t.rs::a"], "not found: {src}");
        assert!(
            outside("t.rs", src, &["t.rs::a"]).is_empty(),
            "listed: {src}"
        );
        assert_eq!(
            outside("t.rs", src, &["t.rs::b"]).len(),
            1,
            "other site: {src}"
        );
    }
    let ignored = [
        "fn a(x: f64) -> f64 { x * x + x } // x.mul_add(x, x)",
        "fn a() -> &'static str { \"fma(x, y, z)\" } /* Real::mul_add */",
        "fn fmax(x: f64) -> f64 { let mul_adder = x; fmaxf(mul_adder) }",
    ];
    for src in ignored {
        assert!(outside("t.rs", src, &[]).is_empty(), "reported: {src}");
    }
    // The enclosing function is the nearest one before the call.
    let two = "fn a(x: f64) -> f64 { x } fn b(x: f64) -> f64 { x.mul_add(x, x) }";
    assert_eq!(outside("t.rs", two, &[]), ["t.rs::b"]);
}

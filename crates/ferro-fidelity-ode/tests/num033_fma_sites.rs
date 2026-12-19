// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-033 (ADR-0012, Determinism: "FMA only where written"): no code of ferro-fidelity-ode calls
//! a fused multiply-add outside the sites listed in the crate ([`FMA_SITES`], empty), counted
//! against the row ODE-FMA-SITES-MISMATCHES of `tests/vectors/ode.toml` (exact, 0 calls).
//!
//! The scan is syntactic: every `.rs` file under `src/` at any depth, whole (unit-test modules
//! included), with comments (nested block comments included), string literals (raw strings
//! `r"…"` and `r#"…"#` with any number of `#` included) and char literals removed, read as
//! identifiers (so that a spaced call or one split over lines is found). A call is an identifier
//! with one of the listed names: `mul_add` (method, `Real::`, `T::`, `f64::` or `<f64>::` path),
//! `fma`, `fmaf`, `fmaf16`, `fmaf32`, `fmaf64`, `fmaf128` (`libm::fma`, `f64_math::fma`, the
//! intrinsics), the `fmuladd*` intrinsics, the Arm `vfma*`/`vfms*` and the x86
//! `_*fmadd*`/`_*fmsub*`/`_*fnmadd*`/`_*fnmsub*` intrinsics, whether called or used as a path
//! value. Its site is `<path under src/>::<the nearest enclosing fn>`. The NUM-006 scan (`num006_source_scan.rs`)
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

/// Whether `id` names a fused multiply-add: one of [`FMA_NAMES`], a `core::intrinsics::fmuladd*`
/// intrinsic, an Arm `vfma*`/`vfms*` intrinsic or an x86 `*fmadd*`, `*fmsub*`, `*fnmadd*`,
/// `*fnmsub*` intrinsic.
fn is_fma(id: &str) -> bool {
    FMA_NAMES.contains(&id)
        || id.starts_with("fmuladd")
        || id.starts_with("vfma")
        || id.starts_with("vfms")
        || ["fmadd", "fmsub", "fnmadd", "fnmsub"]
            .iter()
            .any(|f| id.starts_with('_') && id.contains(f))
}

/// Every `.rs` file under `dir`, at any depth, sorted.
fn rs_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut todo = vec![dir.to_path_buf()];
    while let Some(d) = todo.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                todo.push(p);
            } else if p.extension().is_some_and(|e| e == "rs") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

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
                // Block comments nest in Rust.
                let mut depth = 1;
                i += 2;
                while i < c.len() && depth > 0 {
                    if c[i] == '/' && c.get(i + 1) == Some(&'*') {
                        depth += 1;
                        i += 2;
                    } else if c[i] == '*' && c.get(i + 1) == Some(&'/') {
                        depth -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                out.push(' ');
                continue;
            }
            'r' if raw_string_hashes(&c, i).is_some() => {
                // A raw string `r"…"` or `r#…#"…"#…#` (also after `b` or `c`): it ends at the
                // first `"` followed by the same number of `#`, with no escapes.
                let hashes = raw_string_hashes(&c, i).unwrap_or(0);
                i += 2 + hashes;
                while i < c.len()
                    && !(c[i] == '"' && (1..=hashes).all(|h| c.get(i + h) == Some(&'#')))
                {
                    i += 1;
                }
                i += hashes;
                out.push_str("\"\"");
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

/// The number of `#` of a raw string literal starting with the `r` at `i`, or `None` if `c[i]`
/// does not start one (the `r` must not end a longer identifier other than the prefixes `b`
/// and `c`).
fn raw_string_hashes(c: &[char], i: usize) -> Option<usize> {
    let ident = |ch: char| ch.is_alphanumeric() || ch == '_';
    if i > 0 && ident(c[i - 1]) {
        let prefix = c[i - 1] == 'b' || c[i - 1] == 'c';
        if !(prefix && (i < 2 || !ident(c[i - 2]))) {
            return None;
        }
    }
    let hashes = c[i + 1..].iter().take_while(|&&ch| ch == '#').count();
    (c.get(i + 1 + hashes) == Some(&'"')).then_some(hashes)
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
        if is_fma(id) {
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
    let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
    let files = rs_files(dir);
    assert!(
        files.len() > 1,
        "no source files found in {}",
        dir.display()
    );
    let mut found = Vec::new();
    let mut listed_seen = Vec::new();
    for path in &files {
        let src = std::fs::read_to_string(path).unwrap();
        let file = path
            .strip_prefix(dir)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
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
        "fn a(x: f64) -> f64 { let _s = r#\"a\"b\"#; x.mul_add(x, x) }",
        "fn a(x: f64) -> f64 { let _s = br##\"a\"#b\"##; x.mul_add(x, x) }",
        "fn a(x: f64) -> f64 { let _s = r\"a\\\"; x.mul_add(x, x) }",
        "fn a(x: f64) -> f64 { /* /* */ */ x.mul_add(x, x) }",
        "fn a(x: f64) -> f64 { core::intrinsics::fmuladdf64(x, x, x) }",
        "fn a(x: f64) -> f64 { core::intrinsics::fmuladdf32(x, x, x) }",
        "fn a(x: X) -> X { core::arch::aarch64::vfmaq_f64(x, x, x) }",
        "fn a(x: X) -> X { core::arch::x86_64::_mm_fmadd_pd(x, x, x) }",
        "fn a(x: X) -> X { core::arch::x86_64::_mm256_fnmsub_ps(x, x, x) }",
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
        "fn a() -> &'static str { r#\"x.mul_add(x, x) \" fma(x)\"# }",
        "fn a(x: f64) -> f64 { /* /* */ x.mul_add(x, x) */ x }",
        "fn a(var: f64, bar: f64) -> f64 { var * bar }",
    ];
    for src in ignored {
        assert!(outside("t.rs", src, &[]).is_empty(), "reported: {src}");
    }
    // The enclosing function is the nearest one before the call.
    let two = "fn a(x: f64) -> f64 { x } fn b(x: f64) -> f64 { x.mul_add(x, x) }";
    assert_eq!(outside("t.rs", two, &[]), ["t.rs::b"]);
}

/// The source walk recurses: a `.rs` file in a nested module directory is scanned.
///
/// Verifies: NUM-033
#[test]
fn the_source_walk_recurses() {
    let root = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("num033_fma_walk");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("sub/deeper")).unwrap();
    std::fs::write(root.join("lib.rs"), "mod sub;").unwrap();
    std::fs::write(root.join("sub/mod.rs"), "mod deeper;").unwrap();
    std::fs::write(
        root.join("sub/deeper/x.rs"),
        "fn a(x: f64) -> f64 { x.mul_add(x, x) }",
    )
    .unwrap();
    std::fs::write(root.join("sub/notes.txt"), "x.mul_add(x, x)").unwrap();
    let files = rs_files(&root);
    let names: Vec<_> = files
        .iter()
        .map(|p| {
            p.strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect();
    assert_eq!(names, ["lib.rs", "sub/deeper/x.rs", "sub/mod.rs"]);
    let src = std::fs::read_to_string(&files[1]).unwrap();
    assert_eq!(outside(&names[1], &src, &[]), ["sub/deeper/x.rs::a"]);
    std::fs::remove_dir_all(&root).unwrap();
}

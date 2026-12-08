// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-006 ("no feature changes a result"), extended to this crate by NUM-026: no code of
//! ferro-fidelity-lsq calls a rounding method in method-call syntax, an `f64::…` function of
//! that name, or the `%` operator. Under
//! the `std` feature the crate links the standard library, so `x.ln()` on an `f64` would resolve to
//! the inherent method, the platform's libm, instead of the pinned `libm` crate behind
//! [`Real`](ferro_fidelity_lsq::Real) (ADR-0008 option B2), and a result could change between
//! feature sets and platforms. A text scan cannot tell an `f64` receiver from a generic one, so
//! the rule is syntactic: every such method is called with path syntax (`Real::ln(x)`,
//! `Real::sqrt(x)`), which always means the trait method. Banned forms and normalisation are
//! those of ferro-fidelity-real's NUM-004 scan (`crates/ferro-fidelity-real/tests/num004_source_scan.rs`,
//! copied here so that each crate's tests stand alone): every file under `src/`, whole, except
//! `#[cfg(test)] mod … { … }` blocks, with comments (so also doc tests), string and char literals
//! removed and all whitespace deleted before matching (so `. ln (`, `f64 :: sqrt` and calls split
//! over lines are caught). This file is ferro-fidelity-quad's `tests/num006_num020_source_scan.rs`
//! with the crate name and requirement changed.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

/// Inherent `f64` methods that round or call the platform's libm (`core`/`std` names). Bit
/// operations that never round (`abs`, `max`, `min`, `copysign`, `is_finite`, `is_nan`,
/// `total_cmp`, `to_bits`, `from_bits`) are allowed.
const ROUNDING_METHODS: &[&str] = &[
    "sqrt",
    "cbrt",
    "mul_add",
    "hypot",
    "recip",
    "sin",
    "cos",
    "tan",
    "sin_cos",
    "asin",
    "acos",
    "atan",
    "atan2",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "exp",
    "exp2",
    "exp_m1",
    "ln",
    "log",
    "log2",
    "log10",
    "ln_1p",
    "powi",
    "powf",
    "floor",
    "ceil",
    "round",
    "round_ties_even",
    "trunc",
    "fract",
    "rem_euclid",
    "div_euclid",
    "to_degrees",
    "to_radians",
];

/// The source with `//` and `/* */` comments, string literals and char literals blanked out
/// (lifetimes are kept).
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

/// `code` without its `#[cfg(test)] mod name { … }` blocks (braces matched on stripped code, where
/// no brace can hide in a comment or literal). A `#[cfg(test)]` on anything else stays scanned.
fn without_test_modules(code: &str) -> String {
    let mut out = String::new();
    let mut rest = code;
    while let Some(at) = rest.find("#[cfg(test)]") {
        let after = &rest[at + "#[cfg(test)]".len()..];
        let item = after.trim_start();
        let Some(open) = item.find('{') else { break };
        let header: String = item[..open]
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let is_mod = header.strip_prefix("mod ").is_some_and(|name| {
            !name.is_empty() && name.chars().all(|ch| ch.is_alphanumeric() || ch == '_')
        });
        if !is_mod {
            out.push_str(&rest[..at + "#[cfg(test)]".len()]);
            rest = after;
            continue;
        }
        let mut depth = 0_usize;
        let mut end = None;
        for (k, ch) in item[open..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(open + k + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end) = end else {
            // Unbalanced: scan everything rather than skip an unbounded region.
            break;
        };
        out.push_str(&rest[..at]);
        rest = &item[end..];
    }
    out.push_str(rest);
    out
}

/// True when `code[at..]` starts with `pat` and the character after it cannot continue an
/// identifier (so `f64::ln` does not match `f64::ln_1p`).
fn ends_identifier(code: &str, end: usize) -> bool {
    code[end..]
        .chars()
        .next()
        .is_none_or(|ch| !(ch.is_alphanumeric() || ch == '_'))
}

/// Every banned form in `src` (see the module documentation); `strict` adds `cfg(feature`
/// (unused here: the crate root's `cfg(feature = "std")` only links the standard library).
fn violations(file: &str, src: &str, strict: bool) -> Vec<String> {
    let code: String = without_test_modules(&strip(src))
        .chars()
        .filter(|ch| !ch.is_whitespace())
        .collect();
    let mut found = Vec::new();
    let mut report = |what: &str, at: usize| {
        let lo = code[..at]
            .char_indices()
            .rev()
            .nth(30)
            .map_or(0, |(k, _)| k);
        let hi = code[at..]
            .char_indices()
            .nth(40)
            .map_or(code.len(), |(k, _)| at + k);
        found.push(format!("{file}: `{what}` near `{}`", &code[lo..hi]));
    };
    for name in ROUNDING_METHODS {
        for prefix in [".", "f64::", "<f64>::"] {
            let pat = format!("{prefix}{name}");
            for (at, _) in code.match_indices(&pat) {
                let end = at + pat.len();
                let call = prefix != "." || code[end..].starts_with('(');
                if call && ends_identifier(&code, end) {
                    report(&pat, at);
                }
            }
        }
    }
    let mut banned = vec![
        "%",
        ".$",
        "core::intrinsics",
        "std::intrinsics",
        "core::f64::math",
        "std::f64::math",
    ];
    if strict {
        banned.push("cfg(feature");
    }
    for pat in banned {
        for (at, _) in code.match_indices(pat) {
            report(pat, at);
        }
    }
    found
}

/// No source file of the crate calls a rounding method in method-call syntax, an `f64::…`
/// rounding function, `%`, a macro method call on a metavariable or an intrinsic.
///
/// Verifies: NUM-006, NUM-026
#[test]
fn lsq_calls_no_inherent_rounding_method() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "rs"))
        .collect();
    files.sort();
    assert!(files.len() > 1, "no source files found in {dir}");
    let mut found = Vec::new();
    for path in &files {
        let src = std::fs::read_to_string(path).unwrap();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        found.extend(violations(&name, &src, false));
    }
    assert!(
        found.is_empty(),
        "method-call syntax for rounding functions (use Real::name(x)):\n{}",
        found.join("\n")
    );
}

/// The scanner reports every banned form, including spaced, split, fully qualified and macro
/// forms, ignores comments, literals, path calls through the trait and `#[cfg(test)]` modules,
/// and still scans code after one.
///
/// Verifies: NUM-006
#[test]
fn source_scan_detects_inherent_calls() {
    let banned = [
        ("let lq = q.to_f64().ln();", false),
        ("let x = -(-2.0 * lq).sqrt();", false),
        ("let y = x . sqrt ();", false),
        ("let y = x\n    .sin_cos()\n;", false),
        ("let y = a.mul_add(b, c);", false),
        ("let y = f64 :: sqrt (x);", false),
        ("let y = <f64>::exp(x);", false),
        ("let f = f64::ln;", false),
        ("let y = core::f64::math::sqrt(x);", false),
        ("let y = std::intrinsics::sqrtf64(x);", false),
        ("let r = a % b;", false),
        (
            "macro_rules! u { ($n:ident) => { fn $n(x: f64) -> f64 { x.$n() } } }",
            false,
        ),
        (
            "#[cfg(test)] fn helper() {} fn f(x: f64) -> f64 { x.round() }",
            false,
        ),
        (
            "#[cfg(test)] mod tests { fn t() {} } fn f(x: f64) -> f64 { x.floor() }",
            false,
        ),
    ];
    for (src, strict) in banned {
        assert!(
            !violations("t", src, strict).is_empty(),
            "not reported: {src}"
        );
    }
    let none = Vec::<String>::new();
    let ignored = [
        "let lq = Real::ln(q.to_f64()); let x = -Real::sqrt(-2.0 * lq); // x.ln() is not used",
        "let s = \"x.sin()\"; /* y.cos() */ let c = '%';",
        "let y = R::exp(x).abs().max(z).scale(0.5); let c = core::f64::consts::FRAC_1_SQRT_2;",
        "let k = i32::div_euclid(a, 2); #[cfg(test)] mod tests { fn t() { let _ = 1.0_f64.sqrt() % 2.0; } }",
    ];
    for src in ignored {
        assert_eq!(violations("t", src, false), none, "{src}");
    }
}

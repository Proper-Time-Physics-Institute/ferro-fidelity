// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-004 acceptance: no f64 function of the crate calls an inherent `f64` method that rounds,
//! or the `%` operator (which lowers to the platform's `fmod`); every such operation goes through
//! `src/f64_math.rs`, which calls only the pinned `libm` crate. Scanned: the binary64 modules
//! `f64_impl.rs`, `f64_math.rs` and `eft.rs`, whole files except `#[cfg(test)] mod … { … }`
//! blocks, with comments, string and char literals removed and all whitespace deleted before
//! matching (so `. sqrt (`, `f64 :: sqrt` and calls split over lines are caught). The
//! double-double modules reach binary64 functions through `f64_math` as well (`m::…`), but their
//! receivers cannot be told apart from double-double ones by a text scan, so they are covered by
//! review and the reproducibility digest (NUM-006) instead.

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

/// Every banned form in `src` (see the module documentation); `strict` adds the bans of
/// `f64_math.rs` (`cfg(feature`).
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

/// The binary64 modules call no rounding inherent `f64` method, no `%`, no macro method call on a
/// metavariable and no intrinsic; `f64_math.rs` has no feature switch and calls the `libm` crate
/// for each of its functions.
///
/// Verifies: NUM-004
#[test]
fn f64_path_calls_no_inherent_rounding_method() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    let mut found = Vec::new();
    for file in ["f64_impl.rs", "f64_math.rs", "eft.rs"] {
        let src = std::fs::read_to_string(format!("{dir}/{file}")).unwrap();
        found.extend(violations(file, &src, file == "f64_math.rs"));
    }
    assert!(
        found.is_empty(),
        "inherent f64 calls:\n{}",
        found.join("\n")
    );

    let math = std::fs::read_to_string(format!("{dir}/f64_math.rs")).unwrap();
    let code = strip(&math);
    let functions = code.matches("pub fn ").count();
    let libm_calls = code.matches("libm::").count();
    assert!(functions > 0, "f64_math.rs defines no function");
    assert_eq!(
        functions, libm_calls,
        "every function of f64_math.rs is one libm call"
    );
}

/// The scanner reports every banned form, including spaced, split, fully qualified and macro
/// forms, ignores comments, literals and `#[cfg(test)]` modules, and still scans code after one.
///
/// Verifies: NUM-004
#[test]
fn source_scan_detects_inherent_calls() {
    let banned = [
        ("let y = x.sqrt();", false),
        ("let y = x . sqrt ();", false),
        ("let y = x\n    .sin()\n;", false),
        ("let y = f64::mul_add(a, b, c);", false),
        ("let y = f64 :: sqrt (x);", false),
        ("let y = <f64>::exp(x);", false),
        ("let f = f64::ln;", false),
        ("let y = core::f64::sqrt(x);", false),
        ("let y = core::f64::math::sqrt(x);", false),
        ("let y = std::intrinsics::sqrtf64(x);", false),
        ("let r = a % b;", false),
        (
            "macro_rules! u { ($n:ident) => { fn $n(x: f64) -> f64 { x.$n() } } }",
            false,
        ),
        (
            "#[cfg(feature = \"std\")] fn s(x: f64) -> f64 { libm::sqrt(x) }",
            true,
        ),
        (
            "#[cfg(test)] fn helper() {} fn f(x: f64) -> f64 { x.cos() }",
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
        "let y = m::sqrt(x); // x.sqrt() is not used",
        "let s = \"x.sin()\"; /* y.cos() */ let c = '%';",
        "let y = libm::sin(x).abs().max(z); let l = f64::ln_2_like; fn sqrt(self) {}",
        "let y = m::ln_1p(x); #[cfg(test)] mod tests { fn t() { let _ = 1.0_f64.sqrt() % 2.0; } }",
    ];
    for src in ignored {
        assert_eq!(violations("t", src, true), none, "{src}");
    }
}

// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-004 acceptance: no f64 function of the crate calls an inherent `f64` method that rounds,
//! or the `%` operator (which lowers to the platform's `fmod`); every such operation goes through
//! `src/f64_math.rs`, which calls only the pinned `libm` crate. Scanned: the binary64 modules
//! `f64_impl.rs`, `f64_math.rs` and `eft.rs`, comments and string literals removed. The
//! double-double modules reach binary64 functions through `f64_math` as well (`m::…`), but their
//! receivers cannot be told apart from double-double ones by a text scan, so they are covered by
//! review and the reproducibility digest (NUM-006) instead.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test file: a failed unwrap is a test failure with a clear message"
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

/// The source with `//` comments, `/* */` comments and string literals blanked out.
fn strip(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut chars = src.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '/' if chars.peek() == Some(&'/') => {
                for d in chars.by_ref() {
                    if d == '\n' {
                        out.push('\n');
                        break;
                    }
                }
            }
            '/' if chars.peek() == Some(&'*') => {
                let mut prev = ' ';
                for d in chars.by_ref() {
                    if prev == '*' && d == '/' {
                        break;
                    }
                    prev = d;
                }
                out.push(' ');
            }
            '"' => {
                let mut escaped = false;
                for d in chars.by_ref() {
                    if !escaped && d == '"' {
                        break;
                    }
                    escaped = !escaped && d == '\\';
                }
                out.push_str("\"\"");
            }
            _ => out.push(c),
        }
    }
    out
}

/// Every `.name(` method call and `f64::name(` path call of a rounding method, and every `%`.
fn violations(file: &str, src: &str) -> Vec<String> {
    let code = strip(src);
    let mut found = Vec::new();
    for (n, line) in code.lines().enumerate() {
        for name in ROUNDING_METHODS {
            for prefix in [".", "f64::"] {
                let pat = format!("{prefix}{name}(");
                if line.contains(&pat) {
                    found.push(format!("{file}:{}: `{pat}` in `{}`", n + 1, line.trim()));
                }
            }
        }
        if line.contains('%') {
            found.push(format!("{file}:{}: `%` in `{}`", n + 1, line.trim()));
        }
    }
    found
}

/// The binary64 modules call no rounding inherent `f64` method and no `%`; `f64_math.rs` calls the
/// `libm` crate for each of its functions.
///
/// Verifies: NUM-004
#[test]
fn f64_path_calls_no_inherent_rounding_method() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    let mut found = Vec::new();
    for file in ["f64_impl.rs", "f64_math.rs", "eft.rs"] {
        let src = std::fs::read_to_string(format!("{dir}/{file}")).unwrap();
        // The unit tests at the end of a module are not part of the f64 path.
        let lib = src.split("#[cfg(test)]").next().unwrap();
        found.extend(violations(file, lib));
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

/// The scanner finds what it is meant to find and ignores comments and strings.
///
/// Verifies: NUM-004
#[test]
fn source_scan_detects_inherent_calls() {
    assert_eq!(violations("t", "let y = x.sqrt();").len(), 1);
    assert_eq!(violations("t", "let y = f64::mul_add(a, b, c);").len(), 1);
    assert_eq!(violations("t", "let r = a % b;").len(), 1);
    let none = Vec::<String>::new();
    let ignored = [
        "let y = m::sqrt(x); // x.sqrt() is not used",
        "let s = \"x.sin()\"; /* y.cos() */",
        "let y = libm::sin(x).abs().max(z);",
    ];
    for src in ignored {
        assert_eq!(violations("t", src), none, "{src}");
    }
}

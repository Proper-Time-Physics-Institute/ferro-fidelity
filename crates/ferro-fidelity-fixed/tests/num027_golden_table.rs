// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Every row of the golden table `tests/vectors/golden/fixed_point.csv` (exact references from
//! Python fractions, tools/vectors_gen; format `ferro-fidelity-golden-csv/1`), reproduced
//! exactly by the typed API (NUM-027, NUM-028, NUM-029, TST-006).

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::doc_markdown,
    clippy::needless_pass_by_value,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::nonminimal_bool,
    clippy::manual_assert_eq,
    clippy::semicolon_if_nothing_returned,
    clippy::single_match_else,
    reason = "test code: a malformed row is a failure"
)]

mod common;

use common::vectors::{Bound, root};
use ferro_fidelity_fixed::{Fixed, FixedPoint, Rounding, UFixed};

/// One data row: `op,mode,fmt,fmt_out,a,b,checked,saturating,wrapping`.
struct Row<'a> {
    op: &'a str,
    mode: Option<Rounding>,
    fmt: &'a str,
    fmt_out: &'a str,
    a: &'a str,
    b: &'a str,
    checked: &'a str,
    saturating: &'a str,
    wrapping: &'a str,
}

fn mode(s: &str) -> Option<Rounding> {
    match s {
        "floor" => Some(Rounding::Floor),
        "trunc" => Some(Rounding::TowardZero),
        "half_even" => Some(Rounding::HalfEven),
        "half_away" => Some(Rounding::HalfAwayFromZero),
        "-" => None,
        other => panic!("unknown mode {other}"),
    }
}

fn int(s: &str) -> i128 {
    s.parse().unwrap_or_else(|_| panic!("not an integer: {s}"))
}

fn f64_field(s: &str) -> f64 {
    let hex = s
        .strip_prefix("f64:")
        .unwrap_or_else(|| panic!("not a binary64 field: {s}"));
    f64::from_bits(u64::from_str_radix(hex, 16).unwrap())
}

fn opt(c: Option<i128>) -> String {
    c.map_or_else(|| "none".to_owned(), |v| v.to_string())
}

/// The row's three result fields as the typed API computes them, for a row of format `T`.
fn eval<T: FixedPoint>(r: &Row<'_>) -> (String, String, String) {
    let a = || T::from_raw(int(r.a)).unwrap();
    let b = || T::from_raw(int(r.b)).unwrap();
    let m = || r.mode.unwrap();
    let three = |c: Option<T>, s: T, w: T| {
        (
            opt(c.map(FixedPoint::to_raw)),
            s.to_raw().to_string(),
            w.to_raw().to_string(),
        )
    };
    let dash = || "-".to_owned();
    match r.op {
        "add" => three(
            a().checked_add(b()),
            a().saturating_add(b()),
            a().wrapping_add(b()),
        ),
        "sub" => three(
            a().checked_sub(b()),
            a().saturating_sub(b()),
            a().wrapping_sub(b()),
        ),
        "neg" => three(a().checked_neg(), a().saturating_neg(), a().wrapping_neg()),
        "mul" => three(
            a().checked_mul(b(), m()),
            a().saturating_mul(b(), m()),
            a().wrapping_mul(b(), m()),
        ),
        "div" => (
            opt(a().checked_div(b(), m()).map(FixedPoint::to_raw)),
            a().saturating_div(b(), m()).to_raw().to_string(),
            dash(),
        ),
        "to_int" => (a().round_to_int(m()).to_string(), dash(), dash()),
        "to_f64" => (
            format!("f64:{:016x}", a().to_f64(m()).to_bits()),
            dash(),
            dash(),
        ),
        "from_f64" => {
            let x = f64_field(r.a);
            (
                opt(T::checked_from_f64(x, m()).map(FixedPoint::to_raw)),
                T::saturating_from_f64(x, m()).to_raw().to_string(),
                dash(),
            )
        }
        "requant" => requant_from::<T>(r),
        other => panic!("unknown op {other}"),
    }
}

fn requant<S: FixedPoint, D: FixedPoint>(r: &Row<'_>) -> (String, String, String) {
    let a = S::from_raw(int(r.a)).unwrap();
    let m = r.mode.unwrap();
    (
        opt(a.checked_requantize::<D>(m).map(FixedPoint::to_raw)),
        a.saturating_requantize::<D>(m).to_raw().to_string(),
        a.wrapping_requantize::<D>(m).to_raw().to_string(),
    )
}

/// Calls `$f::<T>` (a generic function path) for the type named by `$name`, the formats of the
/// table's header (tools/vectors_gen/fixed_point.py FORMATS).
macro_rules! dispatch {
    ($name:expr, $f:ident, $($arg:tt)*) => {
        match $name {
            "S1.7" => $f::<Fixed<1, 7>>($($arg)*),
            "S4.4" => $f::<Fixed<4, 4>>($($arg)*),
            "U0.8" => $f::<UFixed<0, 8>>($($arg)*),
            "U8.0" => $f::<UFixed<8, 0>>($($arg)*),
            "S1.15" => $f::<Fixed<1, 15>>($($arg)*),
            "S16.16" => $f::<Fixed<16, 16>>($($arg)*),
            "U16.16" => $f::<UFixed<16, 16>>($($arg)*),
            "S1.31" => $f::<Fixed<1, 31>>($($arg)*),
            "S8.24" => $f::<Fixed<8, 24>>($($arg)*),
            "S32.32" => $f::<Fixed<32, 32>>($($arg)*),
            "U32.32" => $f::<UFixed<32, 32>>($($arg)*),
            "S1.63" => $f::<Fixed<1, 63>>($($arg)*),
            "S64.0" => $f::<Fixed<64, 0>>($($arg)*),
            "S2.62" => $f::<Fixed<2, 62>>($($arg)*),
            "U0.64" => $f::<UFixed<0, 64>>($($arg)*),
            "U64.0" => $f::<UFixed<64, 0>>($($arg)*),
            other => panic!("format {other} is not in the dispatch list"),
        }
    };
}

fn requant_from<S: FixedPoint>(r: &Row<'_>) -> (String, String, String) {
    macro_rules! to {
        ($($name:literal => $d:ty),* $(,)?) => {
            match r.fmt_out {
                $( $name => requant::<S, $d>(r), )*
                other => panic!("format {other} is not in the dispatch list"),
            }
        };
    }
    to!(
        "S1.7" => Fixed<1, 7>, "S4.4" => Fixed<4, 4>, "U0.8" => UFixed<0, 8>, "U8.0" => UFixed<8, 0>,
        "S1.15" => Fixed<1, 15>, "S16.16" => Fixed<16, 16>, "U16.16" => UFixed<16, 16>,
        "S1.31" => Fixed<1, 31>, "S8.24" => Fixed<8, 24>, "S32.32" => Fixed<32, 32>,
        "U32.32" => UFixed<32, 32>, "S1.63" => Fixed<1, 63>, "S64.0" => Fixed<64, 0>,
        "S2.62" => Fixed<2, 62>, "U0.64" => UFixed<0, 64>, "U64.0" => UFixed<64, 0>,
    )
}

/// Verifies: NUM-027, NUM-028, NUM-029, TST-006
#[test]
fn every_golden_row_is_reproduced_exactly() {
    let path = root().join("tests/vectors/golden/fixed_point.csv");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    assert_eq!(
        lines.next(),
        Some("op,mode,fmt,fmt_out,a,b,checked,saturating,wrapping")
    );
    let (mut rows, mut mismatches) = (0_u64, 0_u64);
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        let [op, m, fmt, fmt_out, a, b, checked, saturating, wrapping] = f[..] else {
            panic!("malformed row {line}");
        };
        let row = Row {
            op,
            mode: mode(m),
            fmt,
            fmt_out,
            a,
            b,
            checked,
            saturating,
            wrapping,
        };
        let got = dispatch!(row.fmt, eval, &row);
        let want = (
            row.checked.to_owned(),
            row.saturating.to_owned(),
            row.wrapping.to_owned(),
        );
        rows += 1;
        if got != want {
            if mismatches < 10 {
                eprintln!("{line}: got {got:?}");
            }
            mismatches += 1;
        }
    }
    eprintln!("{rows} rows, {mismatches} mismatches");
    // Every row of the pinned table was read and compared: a truncated table fails here.
    Bound::load("FIXED-GOLDEN-FIXED-POINT-ROWS").check_count(rows);
    Bound::load("FIXED-GOLDEN-MISMATCHES").check_count(mismatches);
}

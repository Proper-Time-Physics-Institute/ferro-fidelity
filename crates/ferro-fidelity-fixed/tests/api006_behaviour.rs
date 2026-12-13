// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! API behaviour of ferro-fidelity-fixed (API-006, DEP-012): every public method on the extremes
//! of formats of 1, 8, 32 and 64 bits in every mode without a panic, and a source scan for
//! operator overloads, panicking calls and the standard library in library code.

#![allow(
    clippy::unwrap_used,
    clippy::nonminimal_bool,
    clippy::manual_assert_eq,
    clippy::semicolon_if_nothing_returned,
    clippy::single_match_else,
    reason = "test code"
)]

mod common;

use common::vectors::{Bound, root};
use ferro_fidelity_fixed::{Fixed, FixedPoint, Rounding, UFixed};

fn extremes<T: FixedPoint>() -> [T; 5] {
    [
        T::MIN,
        T::MAX,
        T::ZERO,
        T::EPSILON,
        T::wrapping_from_raw(-1),
    ]
}

/// Calls every method on every pair of extremes; the results are discarded, the absence of a
/// panic (in a debug build, with overflow checks) is the assertion.
fn exercise<T: FixedPoint>() {
    let floats = [
        0.0,
        -0.0,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for a in extremes::<T>() {
        let _ = (
            T::from_raw(a.to_raw()),
            T::saturating_from_raw(i128::MAX),
            T::wrapping_from_raw(i128::MIN),
        );
        let _ = (
            T::checked_from_int(i128::MAX),
            T::saturating_from_int(i128::MIN),
            T::wrapping_from_int(i128::MAX),
        );
        let _ = (a.checked_neg(), a.saturating_neg(), a.wrapping_neg());
        for m in Rounding::ALL {
            let _ = (a.round_to_int(m), a.to_f64(m));
            let _ = a.checked_requantize::<Fixed<64, 0>>(m);
            let _ = a.saturating_requantize::<UFixed<0, 64>>(m);
            let _ = a.wrapping_requantize::<Fixed<1, 0>>(m);
            for x in floats {
                let _ = (T::checked_from_f64(x, m), T::saturating_from_f64(x, m));
            }
        }
        for b in extremes::<T>() {
            let _ = (a.checked_add(b), a.saturating_add(b), a.wrapping_add(b));
            let _ = (a.checked_sub(b), a.saturating_sub(b), a.wrapping_sub(b));
            let w = a.widening_mul(b);
            let _ = (w.to_i128(), w.magnitude(), w.is_negative(), w.frac_bits());
            for m in Rounding::ALL {
                let _ = (
                    a.checked_mul(b, m),
                    a.saturating_mul(b, m),
                    a.wrapping_mul(b, m),
                );
                let _ = (a.checked_div(b, m), a.saturating_div(b, m));
                let _ = (
                    w.checked_requantize::<Fixed<1, 7>>(m),
                    w.saturating_requantize::<UFixed<64, 0>>(m),
                );
                let _ = (w.wrapping_requantize::<Fixed<1, 63>>(m), w.to_f64(m));
            }
        }
    }
}

/// Verifies: API-006
#[test]
fn no_method_panics_on_the_extremes() {
    exercise::<Fixed<1, 0>>();
    exercise::<UFixed<1, 0>>();
    exercise::<UFixed<0, 1>>();
    exercise::<Fixed<1, 7>>();
    exercise::<UFixed<8, 0>>();
    exercise::<Fixed<16, 16>>();
    exercise::<UFixed<0, 32>>();
    exercise::<Fixed<64, 0>>();
    exercise::<Fixed<2, 62>>();
    exercise::<Fixed<1, 63>>();
    exercise::<UFixed<64, 0>>();
    exercise::<UFixed<0, 64>>();
}

/// Verifies: API-006, DEP-012
#[test]
fn library_sources_have_no_operator_overloads_panics_or_std() {
    let src = root().join("crates/ferro-fidelity-fixed/src");
    // Every .rs file under src/, at any depth, except the unit-test modules listed here.
    let unit_tests = [src.join("exact/tests.rs")];
    assert!(unit_tests.iter().all(|p| p.is_file()), "{unit_tests:?}");
    let mut files = Vec::new();
    let mut dirs = vec![src];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") && !unit_tests.contains(&path) {
                files.push(path);
            }
        }
    }
    files.sort();
    assert_ne!(files.len(), 0);
    let forbidden_impls = [
        "Add", "Sub", "Mul", "Div", "Neg", "Rem", "Shl", "Shr", "Not", "BitAnd", "BitOr", "BitXor",
    ];
    for path in files {
        let text = std::fs::read_to_string(&path).unwrap();
        // Library code only: the unit-test modules are excluded above.
        let code: String = text
            .lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");
        for op in forbidden_impls {
            for form in [
                format!("impl {op} for"),
                format!("impl {op}Assign for"),
                format!("ops::{op}"),
            ] {
                assert!(!code.contains(&form), "{}: {form}", path.display());
            }
            assert!(
                !code.contains(&format!(" {op}<")),
                "{}: generic {op}",
                path.display()
            );
        }
        for bad in [
            ".unwrap()",
            ".expect(",
            "panic!(",
            "unreachable!(",
            "todo!(",
            "extern crate std",
            "extern crate alloc",
            "Real",
        ] {
            assert!(!code.contains(bad), "{}: {bad}", path.display());
        }
    }
}

/// Largest |got − want| in LSBs, and the number of `checked_*` results whose `Some`/`None` is
/// not the registered one.
#[derive(Default)]
struct Special {
    dev: f64,
    wrong_option: u64,
}

impl Special {
    fn raw(&mut self, got: i128, want: i128) {
        let d = got.abs_diff(want);
        let d = u32::try_from(d).map_or(f64::INFINITY, f64::from);
        self.dev = self.dev.max(d);
    }
}

/// The registered special cases of NUM-028 and NUM-029 on one format, accumulated per row id.
fn specials<T: FixedPoint>(rows: &mut std::collections::BTreeMap<&'static str, Special>) {
    let tiny = f64::from_bits(1);
    for m in Rounding::ALL {
        for a in [
            T::MAX,
            T::EPSILON,
            T::MIN,
            T::ZERO,
            T::wrapping_from_raw(-1),
        ] {
            let (want, id) = match a.to_raw().signum() {
                1 => (T::MAX, "FIXED-SATDIV-POS-BY-ZERO"),
                -1 => (T::MIN, "FIXED-SATDIV-NEG-BY-ZERO"),
                _ => (T::ZERO, "FIXED-SATDIV-ZERO-BY-ZERO"),
            };
            let r = rows.entry(id).or_default();
            r.raw(a.saturating_div(T::ZERO, m).to_raw(), want.to_raw());
            r.wrong_option += u64::from(a.checked_div(T::ZERO, m).is_some());
        }
        for (x, want, id) in [
            (f64::NAN, T::ZERO, "FIXED-SATF64-NAN"),
            (f64::INFINITY, T::MAX, "FIXED-SATF64-POS-INF"),
            (f64::NEG_INFINITY, T::MIN, "FIXED-SATF64-NEG-INF"),
        ] {
            let r = rows.entry(id).or_default();
            r.raw(T::saturating_from_f64(x, m).to_raw(), want.to_raw());
            r.wrong_option += u64::from(T::checked_from_f64(x, m).is_some());
        }
        let r = rows.entry("FIXED-F64-SIGNED-ZERO").or_default();
        for z in [0.0, -0.0] {
            match T::checked_from_f64(z, m) {
                Some(v) => r.raw(v.to_raw(), 0),
                None => r.wrong_option += 1,
            }
            r.raw(T::saturating_from_f64(z, m).to_raw(), 0);
        }
        // ±2^-1074 is far below half an LSB of every format: 0, except −1 LSB for the negative
        // one under Floor (out of range, so None and 0 when saturated, for an unsigned format).
        let r = rows.entry("FIXED-F64-SUBNORMAL").or_default();
        r.raw(T::saturating_from_f64(tiny, m).to_raw(), 0);
        let floor_neg = m == Rounding::Floor;
        let want = if floor_neg && T::SIGNED { -1 } else { 0 };
        r.raw(T::saturating_from_f64(-tiny, m).to_raw(), want);
        match (T::checked_from_f64(-tiny, m), floor_neg && !T::SIGNED) {
            (None, true) => {}
            (Some(v), false) => r.raw(v.to_raw(), want),
            _ => r.wrong_option += 1,
        }
    }
}

/// Verifies: NUM-028, NUM-029
#[test]
fn registered_special_cases_hold_on_every_listed_format() {
    let mut rows = std::collections::BTreeMap::new();
    specials::<Fixed<1, 0>>(&mut rows);
    specials::<Fixed<1, 15>>(&mut rows);
    specials::<Fixed<16, 16>>(&mut rows);
    specials::<Fixed<1, 63>>(&mut rows);
    specials::<Fixed<64, 0>>(&mut rows);
    specials::<UFixed<0, 1>>(&mut rows);
    specials::<UFixed<0, 16>>(&mut rows);
    specials::<UFixed<0, 64>>(&mut rows);
    specials::<UFixed<64, 0>>(&mut rows);
    assert_eq!(rows.len(), 8);
    for (id, r) in rows {
        assert_eq!(
            r.wrong_option, 0,
            "{id}: a checked result has the wrong Some/None"
        );
        Bound::load(id).check(r.dev);
    }
}

// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The public typed API against the exact rational reference, exhaustively on small formats
//! (NUM-027, NUM-028, NUM-029, API-006): every format with `W ≤ 4`, signed and unsigned, every
//! split, and the listed formats of 8 bits; every operand pair and mode. Requantization
//! between every ordered pair of formats with `W ≤ 3`.

#![allow(
    clippy::unwrap_used,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::doc_markdown,
    clippy::needless_pass_by_value,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::nonminimal_bool,
    clippy::manual_assert_eq,
    clippy::semicolon_if_nothing_returned,
    clippy::single_match_else,
    reason = "test code; small loop bounds"
)]

mod common;

use common::reference::{self, Int, MODES};
use common::vectors::Bound;
use common::{Tally, place, raws, rounding};
use ferro_fidelity_fixed::{Fixed, FixedPoint, Rounding, UFixed};

fn all_raws<T: FixedPoint>() -> impl Iterator<Item = i128> {
    T::MIN.to_raw()..=T::MAX.to_raw()
}

fn values<T: FixedPoint>() -> Vec<T> {
    all_raws::<T>().map(|r| T::from_raw(r).unwrap()).collect()
}

fn check_format<T: FixedPoint>(t: &mut Tally) {
    let name = || format!("{:?}", T::default());
    let modulus = 1_i128 << T::WIDTH;
    // Raw integers: in range, and around the range for the three constructors.
    for r in (T::MIN.to_raw() - modulus)..=(T::MAX.to_raw() + modulus) {
        let v = Int::from_i128(r);
        let got = raws(
            T::from_raw(r),
            T::saturating_from_raw(r),
            T::wrapping_from_raw(r),
        );
        t.compare(got, place::<T>(v), || format!("{} from_raw {r}", name()));
    }
    // Integers.
    let span = 1_i128 << (T::INT_BITS + 1);
    for n in -span..=span {
        let v = Int::from_i128(n).shl(T::FRAC_BITS);
        let got = raws(
            T::checked_from_int(n),
            T::saturating_from_int(n),
            T::wrapping_from_int(n),
        );
        if let (Some(c), _, _) = got {
            t.exact(Int::from_i128(c), v);
        }
        t.compare(got, place::<T>(v), || format!("{} from_int {n}", name()));
    }
    let xs = values::<T>();
    for &a in &xs {
        let ra = Int::from_i128(a.to_raw());
        for m in MODES {
            let want = reference::rescale(ra, T::FRAC_BITS, 0, m).to_i128();
            t.compare(Some(a.round_to_int(rounding(m))), want, || {
                format!("{} round_to_int {a:?}", name())
            });
            // Every value of a format of at most 8 bits is a binary64 number.
            let y = a.to_f64(rounding(m));
            t.compare(
                reference::f64_rounding_error(y, ra, T::FRAC_BITS, m),
                Some(0.0),
                || format!("{} to_f64 {a:?} {m:?}", name()),
            );
        }
        let neg = ra.neg();
        let got = raws(a.checked_neg(), a.saturating_neg(), a.wrapping_neg());
        if let (Some(c), _, _) = got {
            t.exact(Int::from_i128(c), neg);
        }
        t.compare(got, place::<T>(neg), || format!("{} neg {a:?}", name()));
        for &b in &xs {
            let rb = Int::from_i128(b.to_raw());
            for (op, v, got) in [
                (
                    "add",
                    ra.add(rb),
                    raws(a.checked_add(b), a.saturating_add(b), a.wrapping_add(b)),
                ),
                (
                    "sub",
                    ra.sub(rb),
                    raws(a.checked_sub(b), a.saturating_sub(b), a.wrapping_sub(b)),
                ),
            ] {
                if let (Some(c), _, _) = got {
                    t.exact(Int::from_i128(c), v);
                }
                t.compare(got, place::<T>(v), || {
                    format!("{} {op} {a:?} {b:?}", name())
                });
            }
            let w = a.widening_mul(b);
            t.compare(w.frac_bits(), 2 * T::FRAC_BITS, || {
                format!("{} wide frac", name())
            });
            let exact = ra.mul(rb);
            t.exact(Int::from_i128(w.to_i128().unwrap()), exact);
            t.compare(Int::from_i128(w.to_i128().unwrap()), exact, || {
                format!("{} widening_mul {a:?} {b:?}", name())
            });
            for m in MODES {
                let md = rounding(m);
                let v = reference::rescale(exact, 2 * T::FRAC_BITS, T::FRAC_BITS, m);
                let got = raws(
                    a.checked_mul(b, md),
                    a.saturating_mul(b, md),
                    a.wrapping_mul(b, md),
                );
                t.compare(got, place::<T>(v), || {
                    format!("{} mul {a:?} {b:?} {m:?}", name())
                });
                // Division has checked and saturating forms only (NUM-028).
                let got = (
                    a.checked_div(b, md).map(FixedPoint::to_raw),
                    a.saturating_div(b, md).to_raw(),
                );
                let want = if b.to_raw() == 0 {
                    // The registered convention (NUM-028): None; MAX/MIN/0 by the dividend's sign.
                    let sat = match a.to_raw().signum() {
                        1 => T::MAX.to_raw(),
                        -1 => T::MIN.to_raw(),
                        _ => 0,
                    };
                    (None, sat)
                } else {
                    let (n, d) = if b.to_raw() < 0 {
                        (ra.neg(), rb.neg())
                    } else {
                        (ra, rb)
                    };
                    let (c, s, _) = place::<T>(reference::round_div(n.shl(T::FRAC_BITS), d, m));
                    (c, s)
                };
                t.compare(got, want, || format!("{} div {a:?} {b:?} {m:?}", name()));
            }
        }
    }
    // From binary64 on the quarter-LSB grid over twice the range, and the special values.
    let quarter = 0.25 / f64::from(1_u32 << T::FRAC_BITS);
    let span = 1_i32 << (T::WIDTH + 3);
    let mut grid: Vec<f64> = (-span..=span).map(|k| f64::from(k) * quarter).collect();
    grid.extend([
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::MAX,
        -f64::MAX,
    ]);
    for x in grid {
        for m in MODES {
            let md = rounding(m);
            let got = (
                T::checked_from_f64(x, md).map(FixedPoint::to_raw),
                T::saturating_from_f64(x, md).to_raw(),
            );
            let want = if x.is_nan() {
                (None, 0)
            } else {
                match reference::from_f64(x, T::FRAC_BITS, m) {
                    Some(v) if x.is_finite() => {
                        let (c, s, _) = place::<T>(v);
                        (c, s)
                    }
                    _ => (
                        None,
                        if x > 0.0 {
                            T::MAX.to_raw()
                        } else {
                            T::MIN.to_raw()
                        },
                    ),
                }
            };
            t.compare(got, want, || format!("{} from_f64 {x:e} {m:?}", name()));
        }
    }
}

fn check_requantize<S: FixedPoint, D: FixedPoint>(t: &mut Tally) {
    for a in values::<S>() {
        let ra = Int::from_i128(a.to_raw());
        for m in MODES {
            let md = rounding(m);
            let v = reference::rescale(ra, S::FRAC_BITS, D::FRAC_BITS, m);
            let got = raws(
                a.checked_requantize::<D>(md),
                a.saturating_requantize::<D>(md),
                a.wrapping_requantize::<D>(md),
            );
            t.compare(got, place::<D>(v), || {
                format!("requantize {a:?} -> {:?} {m:?}", D::default())
            });
            // The same through an exact product with one (when 1 is representable in S).
            if let Some(one) = S::checked_from_int(1) {
                let w = a.widening_mul(one);
                let got = raws(
                    w.checked_requantize::<D>(md),
                    w.saturating_requantize::<D>(md),
                    w.wrapping_requantize::<D>(md),
                );
                t.compare(got, place::<D>(v), || {
                    format!("product requantize {a:?} {m:?}")
                });
            }
        }
    }
}

/// Comparisons made by `typed_api_matches_the_reference_on_small_formats` in the default suite
/// and with the `exhaustive` feature; they change only when the sweep changes.
const TYPED_CASES_DEFAULT: u64 = 60_496; // lint: allow-literal(case count derived from the sweep definition)
const TYPED_CASES_EXHAUSTIVE: u64 = 4_898_162; // lint: allow-literal(case count derived from the sweep definition)

macro_rules! formats {
    ($t:ident; $($ty:ty),* $(,)?) => { $( check_format::<$ty>(&mut $t); )* };
}

macro_rules! pairs {
    ($t:ident; [$($s:ty),*]) => { pairs!(@outer $t; [$($s),*]; [$($s),*]); };
    (@outer $t:ident; [$($s:ty),*]; $all:tt) => { $( pairs!(@inner $t; $s; $all); )* };
    (@inner $t:ident; $s:ty; [$($d:ty),*]) => { $( check_requantize::<$s, $d>(&mut $t); )* };
}

/// Verifies: NUM-027, NUM-028, NUM-029, API-006
#[test]
fn typed_api_matches_the_reference_on_small_formats() {
    let mut t = Tally::default();
    // Every format with W <= 4 (signed formats need I >= 1), in every build.
    formats!(t;
        Fixed<1, 0>,
        Fixed<1, 1>, Fixed<2, 0>,
        Fixed<1, 2>, Fixed<2, 1>, Fixed<3, 0>,
        Fixed<1, 3>, Fixed<2, 2>, Fixed<3, 1>, Fixed<4, 0>,
        UFixed<0, 1>, UFixed<1, 0>,
        UFixed<0, 2>, UFixed<1, 1>, UFixed<2, 0>,
        UFixed<0, 3>, UFixed<1, 2>, UFixed<2, 1>, UFixed<3, 0>,
        UFixed<0, 4>, UFixed<1, 3>, UFixed<2, 2>, UFixed<3, 1>, UFixed<4, 0>,
    );
    // The 8-bit formats (65 536 operand pairs each) with the `exhaustive` feature, which the CI
    // step "fixed-point exhaustive (release)" turns on.
    if cfg!(feature = "exhaustive") {
        formats!(t;
            Fixed<1, 7>, Fixed<4, 4>, Fixed<8, 0>,
            UFixed<0, 8>, UFixed<4, 4>, UFixed<8, 0>,
        );
    }
    pairs!(t; [
        Fixed<1, 0>, Fixed<1, 1>, Fixed<2, 0>, Fixed<1, 2>, Fixed<2, 1>, Fixed<3, 0>,
        UFixed<0, 1>, UFixed<1, 0>, UFixed<0, 2>, UFixed<1, 1>, UFixed<2, 0>,
        UFixed<0, 3>, UFixed<1, 2>, UFixed<2, 1>, UFixed<3, 0>
    ]);
    eprintln!("{t:?}");
    // Comparisons made in the default suite and with `exhaustive` (the six 8-bit formats above).
    // The CI step "fixed-point exhaustive (release)" also sets FERRO_FIDELITY_FIXED_EXHAUSTIVE=1,
    // which does not depend on the feature's spelling in `cfg!`: a feature that widened nothing
    // fails here instead of passing.
    let ci_exhaustive = std::env::var_os("FERRO_FIDELITY_FIXED_EXHAUSTIVE").is_some();
    assert!(!ci_exhaustive || cfg!(feature = "exhaustive"));
    let want = if cfg!(feature = "exhaustive") || ci_exhaustive {
        TYPED_CASES_EXHAUSTIVE
    } else {
        TYPED_CASES_DEFAULT
    };
    assert_eq!(t.cases, want, "typed API: swept case count");
    Bound::load("FIXED-TYPED-MISMATCHES").check_count(t.mismatches);
    Bound::load("FIXED-EXACT-OPS-ERR").check(t.exact_err);
}

/// Verifies: API-006
#[test]
fn format_constants_follow_the_q_notation() {
    type S = Fixed<1, 15>;
    type U = UFixed<0, 16>;
    type B = Fixed<1, 0>;
    assert_eq!(
        (S::INT_BITS, S::FRAC_BITS, S::WIDTH, S::SIGNED),
        (1, 15, 16, true)
    );
    assert_eq!(
        (U::INT_BITS, U::FRAC_BITS, U::WIDTH, U::SIGNED),
        (0, 16, 16, false)
    );
    // Q15: raw integers -2^15 ..= 2^15 - 1, values [-1, 1 - 2^-15] in steps of EPSILON = 2^-15.
    assert_eq!(S::MIN.to_raw(), -(1 << 15));
    assert_eq!(S::MAX.to_raw(), (1 << 15) - 1);
    assert_eq!(S::EPSILON.to_raw(), 1);
    assert_eq!(
        S::MIN.to_f64(Rounding::Floor).to_bits(),
        (-1.0_f64).to_bits()
    );
    let eps15 = 2f64.powi(-15);
    assert_eq!(
        S::EPSILON.to_f64(Rounding::Floor).to_bits(),
        eps15.to_bits()
    );
    assert_eq!(
        S::MAX.to_f64(Rounding::Floor).to_bits(),
        (1.0 - eps15).to_bits()
    );
    // UFixed<0, 16>: raw integers 0 ..= 2^16 - 1, values [0, 1 - 2^-16] in steps of 2^-16.
    let eps16 = 2f64.powi(-16);
    assert_eq!(U::MIN.to_raw(), 0);
    assert_eq!(U::MAX.to_raw(), (1 << 16) - 1);
    assert_eq!(U::EPSILON.to_raw(), 1);
    assert_eq!(
        U::EPSILON.to_f64(Rounding::Floor).to_bits(),
        eps16.to_bits()
    );
    assert_eq!(
        U::MAX.to_f64(Rounding::Floor).to_bits(),
        (1.0 - eps16).to_bits()
    );
    // The ends are the ends: one EPSILON further overflows.
    assert_eq!(S::MAX.checked_add(S::EPSILON), None);
    assert_eq!(S::MAX.wrapping_add(S::EPSILON), S::MIN);
    assert_eq!(U::MAX.checked_add(U::EPSILON), None);
    assert_eq!(U::ZERO.checked_sub(U::EPSILON), None);
    assert_eq!(U::ZERO.wrapping_sub(U::EPSILON), U::MAX);
    // The one-bit signed format holds exactly {-1, 0}; its EPSILON (1) is not representable.
    assert_eq!(
        (B::MIN.to_raw(), B::MAX.to_raw(), B::EPSILON.to_raw()),
        (-1, 0, 0)
    );
    assert_eq!(S::checked_from_int(1), None);
    assert_eq!(S::checked_from_int(-1), Some(S::MIN));
    assert_eq!(Rounding::ALL.len(), MODES.len());
}

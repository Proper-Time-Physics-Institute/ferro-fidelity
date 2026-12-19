// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The coefficient sets of one step of each method, from the committed table
//! ([`crate::tableau`]), and the error weights derived from it.

use crate::Method;
use crate::tableau::{
    DOP853_A1, DOP853_A2, DOP853_A3, DOP853_A4, DOP853_A5, DOP853_A6, DOP853_A7, DOP853_A8,
    DOP853_A9, DOP853_A10, DOP853_A11, DOP853_A13, DOP853_A14, DOP853_A15, DOP853_B, DOP853_BHAT3,
    DOP853_C, DOP853_D0, DOP853_D1, DOP853_D2, DOP853_D3, DOP853_E5, DOPRI5_A1, DOPRI5_A2,
    DOPRI5_A3, DOPRI5_A4, DOPRI5_A5, DOPRI5_A6, DOPRI5_B, DOPRI5_BHAT, DOPRI5_C, DOPRI5_D, Dw,
    Term,
};

/// `a + b` as an unevaluated sum `(s, e)`, exactly (Knuth's two-sum).
const fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// `x − y` of two double words, renormalised (the accurate double-word sum; relative error a
/// small multiple of `2⁻¹⁰⁶`).
const fn dw_sub(x: Dw, y: Dw) -> Dw {
    let (s, e) = two_sum(x.0, -y.0);
    let (t, f) = two_sum(x.1, -y.1);
    let (s, e) = two_sum(s, e + t);
    two_sum(s, e + f)
}

/// An error weight `x − y` at stage `j`.
const fn diff(j: usize, x: Term, y: Term) -> Term {
    let (hi, lo) = dw_sub((x.1, x.2), (y.1, y.2));
    (j, hi, lo)
}

/// An error weight `−y` at stage `j`.
const fn neg(j: usize, y: Term) -> Term {
    (j, -y.1, -y.2)
}

/// DOPRI5's error weights `b − b̂` (stages 0 and 2 to 6; stage 1 has none), each the double word
/// of the difference of the table's double words; the error vector is `e = h·Σ (b − b̂)ⱼ kⱼ`.
pub const DOPRI5_ERROR_WEIGHTS: [Term; 6] = [
    diff(0, DOPRI5_B[0], DOPRI5_BHAT[0]),
    diff(2, DOPRI5_B[1], DOPRI5_BHAT[1]),
    diff(3, DOPRI5_B[2], DOPRI5_BHAT[2]),
    diff(4, DOPRI5_B[3], DOPRI5_BHAT[3]),
    diff(5, DOPRI5_B[4], DOPRI5_BHAT[4]),
    neg(6, DOPRI5_BHAT[5]),
];

/// DOP853's 3rd-order error weights `e⁽³⁾ = b − b̂₃` (stages 0 and 5 to 11; `b̂₃` is non-zero at
/// stages 0, 8 and 11 only), double words as for [`DOPRI5_ERROR_WEIGHTS`].
pub const DOP853_E3_WEIGHTS: [Term; 8] = [
    diff(0, DOP853_B[0], DOP853_BHAT3[0]),
    (5, DOP853_B[1].1, DOP853_B[1].2),
    (6, DOP853_B[2].1, DOP853_B[2].2),
    (7, DOP853_B[3].1, DOP853_B[3].2),
    diff(8, DOP853_B[4], DOP853_BHAT3[1]),
    (9, DOP853_B[5].1, DOP853_B[5].2),
    (10, DOP853_B[6].1, DOP853_B[6].2),
    diff(11, DOP853_B[7], DOP853_BHAT3[2]),
];

/// The error estimator of a method.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Estimator {
    /// `e = h·Σ wⱼ kⱼ`, `err = ‖e‖`.
    Dopri5(&'static [Term]),
    /// `E₅ = ‖Σ e⁽⁵⁾ⱼ kⱼ‖`, `E₃ = ‖Σ e⁽³⁾ⱼ kⱼ‖`, `err = |h|·E₅²/√(E₅² + 0.01·E₃²)`.
    Dop853 {
        e5: &'static [Term],
        e3: &'static [Term],
    },
}

/// The coefficients of one step.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Scheme {
    /// Stages per step, the first-same-as-last one included.
    pub(crate) stages: usize,
    /// Nodes `c_i`, at least `stages` of them (and those of the extra stages after them).
    pub(crate) c: &'static [Dw],
    /// Rows 1 to `stages − 2` of `A` (row `i − 1` here is stage `i`); the last stage is evaluated
    /// at the new state `y + h·Σ bⱼ kⱼ`.
    pub(crate) a: &'static [&'static [Term]],
    /// The weights `b`.
    pub(crate) b: &'static [Term],
    /// The error estimator.
    pub(crate) estimator: Estimator,
    /// The rows of `A` of the extra stages of the continuous extension (stage `stages + i` is row
    /// `i`; none for DOPRI5).
    pub(crate) dense_a: &'static [&'static [Term]],
    /// The coefficients of `F₃, F₄, …` per `h` of the nested continuous extension (DOPRI5's `d`;
    /// DOP853's rows of `D`).
    pub(crate) dense_d: &'static [&'static [Term]],
}

const DOPRI5_ROWS: [&[Term]; 5] = [&DOPRI5_A1, &DOPRI5_A2, &DOPRI5_A3, &DOPRI5_A4, &DOPRI5_A5];
const DOP853_ROWS: [&[Term]; 11] = [
    &DOP853_A1,
    &DOP853_A2,
    &DOP853_A3,
    &DOP853_A4,
    &DOP853_A5,
    &DOP853_A6,
    &DOP853_A7,
    &DOP853_A8,
    &DOP853_A9,
    &DOP853_A10,
    &DOP853_A11,
];

const DOP853_DENSE_A: [&[Term]; 3] = [&DOP853_A13, &DOP853_A14, &DOP853_A15];
const DOP853_DENSE_D: [&[Term]; 4] = [&DOP853_D0, &DOP853_D1, &DOP853_D2, &DOP853_D3];
const DOPRI5_DENSE_D: [&[Term]; 1] = [&DOPRI5_D];

/// Row 6 of DOPRI5's `A` equals `b` (first same as last); kept for the table check.
const _: () = assert!(DOPRI5_A6.len() == DOPRI5_B.len());

/// The scheme of `method`.
pub(crate) const fn scheme(method: Method) -> Scheme {
    match method {
        Method::Dopri5 => Scheme {
            stages: 7,
            c: &DOPRI5_C,
            a: &DOPRI5_ROWS,
            b: &DOPRI5_B,
            estimator: Estimator::Dopri5(&DOPRI5_ERROR_WEIGHTS),
            dense_a: &[],
            dense_d: &DOPRI5_DENSE_D,
        },
        Method::Dop853 => Scheme {
            stages: 13,
            c: &DOP853_C,
            a: &DOP853_ROWS,
            b: &DOP853_B,
            estimator: Estimator::Dop853 {
                e5: &DOP853_E5,
                e3: &DOP853_E3_WEIGHTS,
            },
            dense_a: &DOP853_DENSE_A,
            dense_d: &DOP853_DENSE_D,
        },
    }
}

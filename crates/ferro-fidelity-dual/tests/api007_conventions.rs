// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! API-007: the conventions at non-differentiable points and zero-direction skipping of ADR-0013
//! (every `DUAL-CONV-*` row, evaluated on the crate in f64 and double-double), constants and
//! conversions, comparisons on the value only, the chunked Jacobian helper, no panic on extreme
//! inputs, the crate's ln 2 and ln 10 against their rows, and a source scan of the library code.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::print_stdout,
    clippy::float_cmp,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure; exact \
              comparisons are the point of the convention rows"
)]

mod common;

use common::{Bound, Dd, Param, apply, arity, big, consts, parse_f64, pow2, text, vectors};
use ferro_fidelity_dual::{Dual, JacobianError, LN_2_PARTS, LN_10_PARTS, Real, jacobian_chunked};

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

/// One convention case: the operation, arguments, directions per component (one per argument),
/// parameter, expected component values and the double-double tolerance rows.
struct Case {
    op: String,
    args: Vec<f64>,
    dirs: Vec<Vec<f64>>,
    param: Param,
    expected: Vec<f64>,
    dd_within: Vec<Option<String>>,
}

fn case(id: &str) -> Case {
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
    let param = match scalar(&notes, "param") {
        Some(p) => common::parse_param(&op, &p),
        None => Param::None,
    };
    let expected: Vec<f64> = list(&notes, "expected", ',')
        .unwrap()
        .iter()
        .map(|s| parse_f64(s))
        .collect();
    let dd_within = list(&notes, "dd_within", ',').map_or_else(
        || vec![None; expected.len()],
        |l| l.into_iter().map(|s| (s != "exact").then_some(s)).collect(),
    );
    assert!(
        dirs.iter().all(|c| c.len() == args.len()),
        "{id}: directions per argument"
    );
    assert_eq!(
        dirs.len(),
        expected.len(),
        "{id}: one expected value per component"
    );
    assert_eq!(
        dd_within.len(),
        expected.len(),
        "{id}: dd_within per component"
    );
    Case {
        op,
        args,
        dirs,
        param,
        expected,
        dd_within,
    }
}

/// The derivative components of a case on `Dual<R, 4>`: the case's components first, then, with
/// `extra`, one more component whose direction is 1 for every argument (the rest zero).
fn evaluate_with<R: Real>(c: &Case, extra: bool) -> Vec<R> {
    assert!(c.dirs.len() <= 3, "more than three components");
    let duals: Vec<Dual<R, 4>> = (0..c.args.len())
        .map(|i| {
            let mut d = [R::ZERO; 4];
            for (o, comp) in d.iter_mut().zip(&c.dirs) {
                *o = R::from_f64(comp[i]);
            }
            if extra {
                d[c.dirs.len()] = R::ONE;
            }
            Dual::new(R::from_f64(c.args[i]), d)
        })
        .collect();
    let r = apply(&c.op, &duals, c.param);
    r.derivative()[..c.dirs.len()].to_vec()
}

/// The derivative components of a case (see [`evaluate_with`]).
fn evaluate<R: Real>(c: &Case) -> Vec<R> {
    evaluate_with(c, false)
}

/// Components are independent: a further nonzero component (which forms every coefficient)
/// changes no component of the case, bit for bit (NaN as NaN). Zero-direction terms are then
/// skipped per component, not only when every component is zero.
fn independence_mismatches<R: Real>(id: &str, c: &Case, backend: &str) -> Vec<String> {
    let alone = evaluate::<R>(c);
    let with = evaluate_with::<R>(c, true);
    alone
        .iter()
        .zip(&with)
        .enumerate()
        .filter(|(_, (a, b))| common::bits(**a) != common::bits(**b))
        .map(|(j, (a, b))| {
            format!("{id} {backend} component {j}: {a:?} alone, {b:?} with a further component")
        })
        .collect()
}

/// True when a computed component matches the expected value: 0 matches either zero, NaN any
/// NaN, ±∞ by sign, anything else exactly (both words).
fn matches<R: Real>(got: R, want: f64) -> bool {
    if want.is_nan() {
        return got.is_nan();
    }
    if want == 0.0 {
        return got == R::ZERO;
    }
    let (h, l) = got.to_parts();
    h == want && l == 0.0
}

/// The mismatches of one convention row over both backends.
fn row_mismatches(id: &str) -> Vec<String> {
    let c = case(id);
    let mut misses = Vec::new();
    for (j, (got, &want)) in evaluate::<f64>(&c).iter().zip(&c.expected).enumerate() {
        if !matches(*got, want) {
            misses.push(format!("{id} f64 component {j}: {got:?}, expected {want}"));
        }
    }
    for (j, ((got, &want), within)) in evaluate::<Dd>(&c)
        .iter()
        .zip(&c.expected)
        .zip(&c.dd_within)
        .enumerate()
    {
        let ok = match within {
            None => matches(*got, want),
            Some(row) => {
                // |computed − expected| ≤ k u² |expected|, k of the named derivative row.
                let k = Bound::load(row).allowed();
                let err = (*got - Dd::from_f64(want)).abs().to_f64();
                got.is_finite() && err <= k * pow2(-106) * want.abs()
            }
        };
        if !ok {
            misses.push(format!(
                "{id} DD component {j}: {got:?}, expected {want} ({within:?})"
            ));
        }
    }
    misses
}

/// Every `DUAL-CONV-*` row holds on the crate in f64 and double-double; and, for each case, a
/// further component (direction 1 along every argument) leaves the case's components unchanged.
///
/// Verifies: API-007, NUM-035
#[test]
fn every_convention_row_holds_in_both_backends() {
    let ids: Vec<String> = vectors()
        .iter()
        .filter_map(|v| v["id"].as_str())
        .filter(|id| id.starts_with("DUAL-CONV-"))
        .map(str::to_owned)
        .collect();
    assert!(!ids.is_empty(), "no convention rows");
    let mut fails = Vec::new();
    for id in &ids {
        let misses = row_mismatches(id);
        let c = case(id);
        let mut indep = independence_mismatches::<f64>(id, &c, "f64");
        indep.extend(independence_mismatches::<Dd>(id, &c, "DD"));
        fails.extend(indep);
        let want = Bound::load(id).count();
        if u64::try_from(misses.len()).unwrap() != want {
            fails.push(format!(
                "{id}: {} mismatches, row {want}: {misses:?}",
                misses.len()
            ));
        }
    }
    println!("{} convention rows checked", ids.len());
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// DUAL-CONV-POWF-NEG-BASE's double-double component, pinned tighter than the registered k of
/// DUAL-DD-POWF-DERIV-NORM-ERR (review of PR #88): it is exactly the rule's reuse form
/// 3·(powf(−2, 3)/(−2)) on `DoubleDouble`, and within the base powf bound REAL-DD-POWF-REL-ERR
/// of the exact 12 (the rule's division and product are exact here: powf(−2, 3)/(−2) is within
/// powf's error of 4, and 3·4 is exact in double-double).
///
/// Verifies: API-007, NUM-035
#[test]
fn powf_negative_base_double_double_component_is_tight() {
    let id = "DUAL-CONV-POWF-NEG-BASE";
    let c = case(id);
    let got = evaluate::<Dd>(&c)[0];
    let (x, y) = (Dd::from_f64(c.args[0]), Dd::from_f64(c.args[1]));
    let rule = y * (x.powf(y) / x);
    assert_eq!(got.to_parts(), rule.to_parts(), "{id}: not the reuse form");
    let want = c.expected[0];
    let mut cc = consts();
    let exact = common::parse_dec(&format!("{want}"), &mut cc);
    let d = big(got).sub(&exact, common::P, common::RM).abs();
    let e = common::to_f64(&d) / (pow2(-106) * want.abs());
    let base = Bound::load_from("tests/vectors/real-backends.toml", "REAL-DD-POWF-REL-ERR");
    println!(
        "{id} double-double component 0: {e:.3} u^2 (base powf bound {})",
        base.allowed()
    );
    assert!(
        e <= base.allowed(),
        "{id}: {e} u^2 above the base powf bound"
    );
}

/// Constants and conversions into `Real` carry zero derivatives; `NAME` is "dual"; conversions
/// out of `Real`, comparisons and predicates see the value only.
///
/// Verifies: API-007
#[test]
fn constants_conversions_and_comparisons_see_the_value() {
    type D = Dual<Dd, 2>;
    assert_eq!(D::NAME, "dual");
    for c in [
        D::ZERO,
        D::ONE,
        D::TWO,
        D::HALF,
        D::PI,
        D::TAU,
        D::FRAC_PI_2,
        D::LN_2,
        D::EPSILON,
        D::from_f64(core::f64::consts::E),
        D::from_parts(1.0, pow2(-60)),
        D::from_i32(i32::MIN),
        D::default(),
    ] {
        assert!(c.derivative().iter().all(|&d| d == Dd::ZERO));
    }
    assert_eq!(D::PI.value().to_parts(), Dd::PI.to_parts());
    assert_eq!(D::EPSILON.value().to_parts(), Dd::EPSILON.to_parts());
    let a = D::new(
        Dd::ONE + Dd::HALF + Dd::from_f64(pow2(-60)),
        [Dd::ONE, -Dd::TWO],
    );
    let b = D::new(a.value(), [Dd::PI, Dd::ZERO]);
    assert_eq!(a.to_f64(), a.value().to_f64());
    assert_eq!(a.to_parts(), a.value().to_parts());
    assert!(
        a == b,
        "equal values compare equal whatever the derivatives"
    );
    assert_eq!(a.partial_cmp(&b), Some(core::cmp::Ordering::Equal));
    assert_eq!(a.total_cmp(&b), core::cmp::Ordering::Equal);
    let c = D::new(Dd::TWO, [Dd::ZERO, Dd::ZERO]);
    assert!(a < c);
    assert!(c > a);
    assert!(a.is_finite() && !a.is_nan());
    let n = D::new(Dd::from_f64(f64::NAN), [Dd::ONE, Dd::ONE]);
    assert!(n.is_nan() && !n.is_finite());
    let v = D::variable(Dd::TWO, 1);
    assert_eq!(v.derivative()[0], Dd::ZERO);
    assert_eq!(v.derivative()[1], Dd::ONE);
    // A direction beyond N seeds nothing (no panic).
    assert!(
        D::variable(Dd::ONE, 7)
            .derivative()
            .iter()
            .all(|&d| d == Dd::ZERO)
    );
}

/// N = 0 behaves exactly like R.
///
/// Verifies: API-007, NUM-034
#[test]
fn no_directions_behaves_like_the_base() {
    fn h<R: Real>(x: R) -> R {
        (x.sin() * x.exp() + x.sqrt()) / x.hypot(x.cos())
    }
    let p = f64::HALF / f64::TWO + f64::HALF;
    let y = h(Dual::<f64, 0>::from_f64(p));
    assert_eq!(y.to_f64().to_bits(), h(p).to_bits());
    let q = Dd::from_parts(p, pow2(-70));
    assert_eq!(h(Dual::<Dd, 0>::constant(q)).to_parts(), h(q).to_parts());
}

/// A generic test function Rⁿ → Rᵐ (m = 3).
fn g<R: Real>(x: &[R], out: &mut [R]) {
    let s = x.iter().fold(R::ZERO, |a, &b| a + b * b);
    let p = x.iter().fold(R::ONE, |a, &b| a * (R::ONE + b).sin());
    out[0] = s.sqrt();
    out[1] = p;
    out[2] = x.first().copied().unwrap_or(R::ZERO).atan2(s + R::ONE);
}

/// The Jacobian by column-wise seeding: one evaluation on `Dual<R, 1>` per column.
fn columnwise<R: Real>(x: &[R]) -> Vec<R> {
    let n = x.len();
    let mut jac = vec![R::ZERO; 3 * n];
    for j in 0..n {
        let xd: Vec<Dual<R, 1>> = x
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                if k == j {
                    Dual::variable(v, 0)
                } else {
                    Dual::constant(v)
                }
            })
            .collect();
        let mut yd = [Dual::<R, 1>::default(); 3];
        g(&xd, &mut yd);
        for i in 0..3 {
            jac[i * n + j] = yd[i].derivative()[0];
        }
    }
    jac
}

fn chunked<R: Real, const N: usize>(x: &[R]) -> Vec<R> {
    let n = x.len();
    let mut xd = vec![Dual::<R, N>::default(); n];
    let mut yd = [Dual::<R, N>::default(); 3];
    let mut jac = vec![R::ZERO; 3 * n];
    jacobian_chunked(
        |a: &[Dual<R, N>], b: &mut [Dual<R, N>]| g(a, b),
        x,
        &mut xd,
        &mut yd,
        &mut jac,
    )
    .unwrap();
    // The values are the plain function's.
    let mut plain = [R::ZERO; 3];
    g(x, &mut plain);
    for (y, p) in yd.iter().zip(plain) {
        assert_eq!(y.value().to_parts(), p.to_parts());
    }
    jac
}

/// The helper equals column-wise seeding bit for bit for n in {1, N, N + 1, 3N}.
///
/// Verifies: API-007
#[test]
fn chunked_jacobian_equals_columnwise_seeding() {
    const N: usize = 3;
    for n in [1, N, N + 1, 3 * N] {
        let x: Vec<Dd> = (0..n)
            .map(|k| Dd::from_i32(i32::try_from(k).unwrap() + 1) / Dd::from_i32(7))
            .collect();
        let a = chunked::<Dd, N>(&x);
        let b = columnwise(&x);
        let pa: Vec<_> = a.iter().map(|v| v.to_parts()).collect();
        let pb: Vec<_> = b.iter().map(|v| v.to_parts()).collect();
        assert_eq!(pa, pb, "n = {n}");
        let xf: Vec<f64> = x.iter().map(|v| v.to_f64()).collect();
        let af: Vec<u64> = chunked::<f64, N>(&xf).iter().map(|v| v.to_bits()).collect();
        let bf: Vec<u64> = columnwise(&xf).iter().map(|v| v.to_bits()).collect();
        assert_eq!(af, bf, "f64, n = {n}");
    }
}

/// The helper's errors write nothing and never panic.
///
/// Verifies: API-007
#[test]
fn chunked_jacobian_rejects_bad_lengths() {
    let f = |_: &[Dual<f64, 2>], _: &mut [Dual<f64, 2>]| {};
    let x = [1.0, 2.0];
    let mut xd = [Dual::<f64, 2>::default(); 2];
    let mut yd = [Dual::<f64, 2>::default(); 3];
    let mut short = [0.0; 5];
    assert_eq!(
        jacobian_chunked(f, &x, &mut xd, &mut yd, &mut short),
        Err(JacobianError::LengthMismatch)
    );
    let mut jac = [0.0; 6];
    let mut xd1 = [Dual::<f64, 2>::default(); 1];
    assert_eq!(
        jacobian_chunked(f, &x, &mut xd1, &mut yd, &mut jac),
        Err(JacobianError::LengthMismatch)
    );
    let g0 = |_: &[Dual<f64, 0>], _: &mut [Dual<f64, 0>]| {};
    let mut xd0 = [Dual::<f64, 0>::default(); 2];
    let mut yd0 = [Dual::<f64, 0>::default(); 3];
    assert_eq!(
        jacobian_chunked(g0, &x, &mut xd0, &mut yd0, &mut jac),
        Err(JacobianError::NoDirections)
    );
    assert_eq!(
        jacobian_chunked(g0, &[], &mut [], &mut yd0, &mut []),
        Ok(())
    );
}

const OPS: &[&str] = &[
    "add",
    "sub",
    "mul",
    "div",
    "max",
    "min",
    "mul_add",
    "neg",
    "recip",
    "scale",
    "abs",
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

fn extremes() -> Vec<f64> {
    vec![
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(1),
        -f64::MIN_POSITIVE / 2.0,
        f64::MAX,
        f64::MIN,
        1.0,
        -1.0,
    ]
}

fn no_panic_on<R: Real>() {
    let xs = extremes();
    let dirs = [
        R::ZERO,
        R::ONE,
        R::from_f64(f64::NAN),
        R::from_f64(f64::INFINITY),
    ];
    let params = [
        Param::Powi(0),
        Param::Powi(1),
        Param::Powi(-1),
        Param::Powi(i32::MAX),
        Param::Powi(i32::MIN),
    ];
    for op in OPS {
        let m = arity(op);
        let ps: Vec<Param> = match *op {
            "powi" => params.to_vec(),
            "scale" => xs.iter().map(|&k| Param::Scale(k)).collect(),
            _ => vec![Param::None],
        };
        let count = xs.len().pow(u32::try_from(m).unwrap());
        for idx in 0..count {
            let mut k = idx;
            let args: Vec<Dual<R, 2>> = (0..m)
                .map(|i| {
                    let v = xs[k % xs.len()];
                    k /= xs.len();
                    Dual::new(R::from_f64(v), [dirs[(idx + i) % dirs.len()], R::ONE])
                })
                .collect();
            for &p in &ps {
                let _ = apply(op, &args, p);
            }
        }
    }
}

/// Every method on extreme inputs (±0, ±∞, NaN, subnormals, max finite; powi with n in {0, 1,
/// −1, `i32::MAX`, `i32::MIN`}) without a panic, in both backends.
///
/// Verifies: API-007
#[test]
fn every_method_survives_extreme_inputs() {
    no_panic_on::<f64>();
    no_panic_on::<Dd>();
}

/// The crate's ln 2 and ln 10 are the registered double words.
///
/// Verifies: NUM-035
#[test]
fn ln2_and_ln10_are_the_registered_constants() {
    let val = |id: &str| -> f64 { text(id, "value").parse().unwrap() };
    assert_eq!(LN_2_PARTS.0, val("DUAL-F64-LN2"));
    assert_eq!(LN_2_PARTS.0, val("DUAL-DD-LN2-HI"));
    assert_eq!(LN_2_PARTS.1, val("DUAL-DD-LN2-LO"));
    assert_eq!(LN_10_PARTS.0, val("DUAL-F64-LN10"));
    assert_eq!(LN_10_PARTS.0, val("DUAL-DD-LN10-HI"));
    assert_eq!(LN_10_PARTS.1, val("DUAL-DD-LN10-LO"));
    // As used by the rules: f64 takes the high word, the double-double both.
    assert_eq!(f64::from_parts(LN_10_PARTS.0, LN_10_PARTS.1), LN_10_PARTS.0);
    assert_eq!(
        Dd::from_parts(LN_2_PARTS.0, LN_2_PARTS.1).to_parts(),
        LN_2_PARTS
    );
}

/// The library code has no `extern crate alloc` or `std`, no `unwrap`, `expect`, `panic!`,
/// `unreachable!`, `todo!` or `unsafe`.
///
/// Verifies: API-007, DEP-013
#[test]
fn library_source_scan() {
    let src = common::root().join("crates/ferro-fidelity-dual/src");
    // Every `.rs` file under `src/` at any depth.
    let mut paths = Vec::new();
    let mut todo = vec![src];
    while let Some(dir) = todo.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                todo.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                paths.push(path);
            }
        }
    }
    let mut files = 0;
    for path in paths {
        files += 1;
        let code: String = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");
        for bad in [
            "extern crate alloc",
            "extern crate std",
            ".unwrap()",
            ".expect(",
            "panic!",
            "unreachable!",
            "todo!",
            "unsafe",
        ] {
            assert!(!code.contains(bad), "{}: {bad}", path.display());
        }
    }
    assert!(files > 1, "no sources scanned");
}

/// One case of a multi-term rule on `Dual<R, 1>`: arguments and their one direction each.
fn skip_case<R: Real>(op: &str, args: &[(f64, f64)]) -> R {
    let duals: Vec<Dual<R, 1>> = args
        .iter()
        .map(|&(v, d)| Dual::new(R::from_f64(v), [R::from_f64(d)]))
        .collect();
    apply(op, &duals, Param::None).derivative()[0]
}

/// One zero-direction skip case: the operation, `(value, direction)` per argument, and the
/// expected derivative component.
type SkipCase<'a> = (&'a str, &'a [(f64, f64)], f64);

/// Zero-direction skipping in the multi-term rules (ADR-0013, "Zero-direction terms are
/// skipped"): a term whose direction component is zero is not formed even where its coefficient
/// is infinite or NaN, so the component is the other terms' value. Each case gives the skipped
/// term an infinite or NaN coefficient (powf's and mul's are pinned by convention rows).
///
/// Verifies: NUM-035, API-007
#[test]
fn multi_term_rules_skip_zero_direction_terms() {
    let inf = f64::INFINITY;
    // (operation, (value, direction) per argument, expected component)
    let cases: &[SkipCase<'_>] = &[
        // (dx − (x/y)·dy)/y with y = 0: x/y = ∞, dy = 0 → dx/y = 1/0 = ∞.
        ("div", &[(1.0, 1.0), (0.0, 0.0)], inf),
        // (x·dx + y·dy)/h with x = ∞, dx = 0: y·dy/h = 1/∞ = 0.
        ("hypot", &[(inf, 0.0), (1.0, 1.0)], 0.0),
        // atan2(y, x) with y = ∞, dx = 0: (y/h)·dx skipped, ((x/h)·dy)/h = 0.
        ("atan2", &[(inf, 1.0), (1.0, 0.0)], 0.0),
        // mul_add(x, a, b) with x = ∞, dx = da = 0: the component is db.
        ("mul_add", &[(inf, 0.0), (2.0, 0.0), (1.0, 1.0)], 1.0),
        // mul_add with x = ∞, da = 0, dx = 1: x·da skipped, the component is a·dx = 2.
        ("mul_add", &[(inf, 1.0), (2.0, 0.0), (1.0, 0.0)], 2.0),
        // rem_euclid(x, 0) with dy = 0: n is not formed, the component is dx.
        ("rem_euclid", &[(1.0, 1.0), (0.0, 0.0)], 1.0),
    ];
    let mut fails = Vec::new();
    for &(op, args, want) in cases {
        let f = skip_case::<f64>(op, args);
        let d = skip_case::<Dd>(op, args);
        if !matches(f, want) {
            fails.push(format!("{op} f64: {f:?}, expected {want}"));
        }
        if !matches(d, want) {
            fails.push(format!("{op} DD: {d:?}, expected {want}"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The number of registered convention rows as API-007's notes state it (`the N DUAL-CONV-*
/// rows`), read from the requirement text, not from the vector file.
fn registered_convention_rows() -> usize {
    let api = std::fs::read_to_string(common::root().join("docs/requirements/API.md")).unwrap();
    let text = api.split_whitespace().collect::<Vec<_>>().join(" ");
    let at = text.find(" DUAL-CONV-* rows are registered").unwrap();
    text[..at].rsplit(' ').next().unwrap().parse().unwrap()
}

/// The convention test fails closed: exactly the rows API-007's notes count are present.
///
/// Verifies: API-007
#[test]
fn every_registered_convention_row_is_present() {
    let n = vectors()
        .iter()
        .filter_map(|v| v["id"].as_str())
        .filter(|id| id.starts_with("DUAL-CONV-"))
        .count();
    assert_eq!(
        n,
        registered_convention_rows(),
        "DUAL-CONV-* rows in tests/vectors/dual.toml"
    );
}

/// A component all of whose terms are skipped is +0, bit for bit (ADR-0013; the registered
/// rows match either zero, this test checks the documented sign): every operation of the golden
/// table at its first point, with component 0 carrying the point's directions and component 1
/// +0, then −0, along every argument. `max` and `min` copy the selected argument's derivatives (D1) and
/// are excluded.
///
/// Verifies: NUM-035, API-007
#[test]
fn fully_skipped_components_are_plus_zero() {
    fn check<R: Real>(backend: &str, z: R) -> Vec<String> {
        let mut fails = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for row in common::deriv_rows() {
            if row.backend != backend || ["max", "min"].contains(&row.op.as_str()) {
                continue;
            }
            if !seen.insert(row.op.clone()) {
                continue;
            }
            let args: Vec<Dual<R, 2>> = row
                .args
                .iter()
                .zip(&row.dirs)
                .map(|(a, d)| Dual::new(common::parse_r::<R>(a), [common::parse_r::<R>(d), z]))
                .collect();
            let r = apply(&row.op, &args, row.param);
            let (h, l) = r.derivative()[1].to_parts();
            if h.to_bits() != 0 || l.to_bits() != 0 {
                fails.push(format!(
                    "{} {backend} (zero direction {z:?}): {h:?} {l:?}",
                    row.op
                ));
            }
        }
        assert!(!seen.is_empty(), "no {backend} operations");
        fails
    }
    let mut fails = Vec::new();
    for sign in [1, -1] {
        let z = f64::from(sign) * 0.0;
        fails.extend(check::<f64>("F64", z));
        fails.extend(check::<Dd>("DD", Dd::from_f64(z)));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// `jacobian_chunked` resets every output before each evaluation: an `f` that leaves an output
/// unwritten gives a zero row, whatever the caller's `yd` held.
///
/// Verifies: API-007
#[test]
fn chunked_jacobian_resets_unwritten_outputs() {
    const N: usize = 2;
    fn h<R: Real>(x: &[R], out: &mut [R]) {
        out[0] = x.iter().fold(R::ZERO, |a, &b| a + b * b);
        // out[1] is left as the helper gives it.
    }
    let x: Vec<Dd> = (1..=5).map(Dd::from_i32).collect();
    let n = x.len();
    let mut xd = vec![Dual::<Dd, N>::default(); n];
    let mut yd = [Dual::<Dd, N>::new(Dd::TWO, [Dd::ONE; N]); 2];
    let mut jac = vec![Dd::ONE; 2 * n];
    jacobian_chunked(
        |a: &[Dual<Dd, N>], b: &mut [Dual<Dd, N>]| h(a, b),
        &x,
        &mut xd,
        &mut yd,
        &mut jac,
    )
    .unwrap();
    for (j, v) in jac[n..].iter().enumerate() {
        assert_eq!(v.to_parts(), (0.0, 0.0), "unwritten output, column {j}");
    }
    assert_eq!(yd[1].value().to_parts(), (0.0, 0.0));
    for (j, (v, &xj)) in jac[..n].iter().zip(&x).enumerate() {
        assert_eq!(v.to_parts(), (xj + xj).to_parts(), "d(sum x^2)/dx_{j}");
    }
}

// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Box–Muller normals against `tests/vectors/rng.toml` and `tests/vectors/golden/rng_normals.csv`
//! (ROADMAP 9.3): the relative bounds over the table, the tails, the word count and order, the
//! registered `√½` at odd multiples of `π/4` (F-2) and `u₁ = 1` (F-3).

#![allow(
    clippy::doc_markdown,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure; the casts of the F-1 check round on purpose (nearest binary64 of an integer)"
)]

mod common;

use astro_float::BigFloat;
use common::{
    P, RM, abs_diff, abs_tol, big, big_f64, check_pin, consts, count, counter_key, data_rows, dec,
    lt, same_bits, tag, text, to_f64, unit, vector,
};
use ferro_fidelity_rng::{DoubleDouble, Key, Real, Stream, normal_from_words, normal_pair};

/// The normal table's rows of a backend: (k1, j2, words, z1*, z2*) with z* as decimal text.
fn rows<T: Real>() -> Vec<(u128, u128, Vec<u64>, String, String)> {
    let t = check_pin("rng_normals.csv", "RNG-GOLDEN-NORMAL-ROWS");
    let out: Vec<_> = data_rows(&t)
        .into_iter()
        .filter(|r| r[0] == tag::<T>())
        .map(|r| {
            let words = r[3]
                .split(' ')
                .map(|w| u64::from_str_radix(w, 16).unwrap())
                .collect();
            (
                u128::from_str_radix(&r[1], 16).unwrap(),
                u128::from_str_radix(&r[2], 16).unwrap(),
                words,
                r[4].clone(),
                r[5].clone(),
            )
        })
        .collect();
    assert!(!out.is_empty(), "no {} rows", tag::<T>());
    out
}

/// The words per uniform of a backend (rows RNG-*-UNIFORM-WORDS).
fn uniform_words<T: Real>() -> usize {
    usize::try_from(count(&format!("RNG-{}-UNIFORM-WORDS", tag::<T>()))).unwrap()
}

/// Significand bits of a backend's uniforms.
fn bits<T: Real>() -> u32 {
    if uniform_words::<T>() == 1 { 53 } else { 106 }
}

/// The `[0, 1)` words of numerator `j` (`top = j`).
fn co_words<T: Real>(j: u128) -> Vec<u64> {
    if bits::<T>() == 53 {
        vec![(j as u64) << 11]
    } else {
        let mask = (1_u128 << 53) - 1;
        vec![((j >> 53) as u64) << 11, ((j & mask) as u64) << 11]
    }
}

/// The relative error of `z` against `z*` in the backend's unit (0 if both are zero; infinite if
/// only `z*` is zero).
fn rel_err<T: Real>(z: T, want: &BigFloat) -> f64 {
    let got = big(z);
    if want.is_zero() {
        return if got.is_zero() { 0.0 } else { f64::INFINITY };
    }
    let r = abs_diff(&got, want).div(&want.abs(), P, RM);
    to_f64(&r) / unit::<T>()
}

fn rel_bound<T: Real>() {
    let id = format!("RNG-{}-NORMAL-REL-BOUND", tag::<T>());
    let mut cc = consts();
    let mut worst = 0.0_f64;
    let mut at = String::new();
    for (k1, j2, w, z1, z2) in rows::<T>() {
        let (a, b): (T, T) = normal_from_words(&w).unwrap();
        for (z, s) in [(a, &z1), (b, &z2)] {
            let e = rel_err(z, &dec(s, &mut cc));
            if e > worst || e.is_nan() {
                worst = e;
                at = format!("k1 {k1:x} j2 {j2:x}");
            }
        }
    }
    eprintln!("{id}: measured {worst} at {at}");
    assert!(
        worst <= abs_tol(&id),
        "{id}: {worst} > {} at {at}",
        abs_tol(&id)
    );
}

/// The largest relative error over the table's rows (rows RNG-{F64,DD}-NORMAL-REL-BOUND).
///
/// Verifies: NUM-042
#[test]
fn normals_meet_the_relative_bound() {
    rel_bound::<f64>();
    rel_bound::<DoubleDouble>();
}

fn tails<T: Real>() {
    let b = tag::<T>();
    let mut cc = consts();
    let exact = dec(
        &text(&format!("RNG-{b}-NORMAL-EXACT-TAIL"), "value"),
        &mut cc,
    );
    // sqrt(2 p ln 2), p the uniform bits: the exact transform's largest |z| (u1 = 2^-p).
    let ln2 = cc.ln_2(P, RM);
    let p = big_f64(f64::from(bits::<T>()));
    let analytic = ln2.mul(&p, P, RM).mul(&big_f64(2.0), P, RM).sqrt(P, RM);
    let rel = to_f64(&abs_diff(&analytic, &exact).div(&exact, P, RM));
    let tol = vector(&format!("RNG-{b}-NORMAL-EXACT-TAIL"))["tolerance"]["rel"]
        .as_float()
        .unwrap();
    assert!(rel <= tol, "{b}: exact tail {rel}");
    let bound = big_f64(abs_tol(&format!("RNG-{b}-NORMAL-TAIL-BOUND")));
    let mut largest = big_f64(0.0);
    for (k1, _, w, _, _) in rows::<T>() {
        let (a, c): (T, T) = normal_from_words(&w).unwrap();
        for z in [a, c] {
            let m = big(z).abs();
            assert!(
                !lt(&bound, &m),
                "{b}: |z| above the tail bound at k1 {k1:x}"
            );
            if lt(&largest, &m) {
                largest = m;
            }
        }
    }
    let n = uniform_words::<T>();
    // All-zero words: u1 = 2^-p, the smallest (oc numerator 1), u2 = 0.
    let smallest = vec![0_u64; 2 * n];
    let (a, _): (T, T) = normal_from_words(&smallest).unwrap();
    assert!(!lt(&bound, &big(a).abs()), "{b}: smallest u1");
    eprintln!(
        "RNG-{b}-NORMAL-TAIL-BOUND: largest computed |z| {}",
        to_f64(&largest)
    );
}

/// The computed tails stay within the tail bounds and the exact tails equal `√(2p ln 2)` (rows
/// RNG-{F64,DD}-NORMAL-TAIL-BOUND, -EXACT-TAIL).
///
/// Verifies: NUM-042
#[test]
fn tails_stay_within_their_bounds() {
    tails::<f64>();
    tails::<DoubleDouble>();
}

fn stream_order<T: Real>() {
    let b = tag::<T>();
    let n = usize::try_from(count(&format!("RNG-{b}-NORMAL-WORDS"))).unwrap();
    let (c, k) = counter_key(&text("RNG-PHILOX-STREAM-SEEDED-SHA256", "quantity"));
    let mut s = Stream::new(Key::new(k[0], k[1]), c);
    let mut t = s.clone();
    let mut bad = 0_u64;
    let calls = 1_u64 << 12;
    for _ in 0..calls {
        let (a, z) = normal_pair::<T>(&mut s);
        let mut w = [0_u64; 4];
        t.fill_u64(&mut w[..n]);
        let (x, y): (T, T) = normal_from_words(&w[..n]).unwrap();
        bad += u64::from(!same_bits(a, x)) + u64::from(!same_bits(z, y));
    }
    assert_eq!(
        bad,
        count(&format!("RNG-{b}-NORMAL-STREAM-ORDER-MISMATCHES"))
    );
    assert_eq!(s.position(), calls * n as u64, "{b}: words per pair");
    assert!(
        normal_from_words::<T>(&[0; 4][..n - 1]).is_err(),
        "{b}: short words"
    );
}

/// `normal_pair` takes the registered words, in order (rows RNG-{F64,DD}-NORMAL-WORDS,
/// -STREAM-ORDER-MISMATCHES).
///
/// Verifies: NUM-042, API-011
#[test]
fn normal_pairs_take_words_in_order() {
    stream_order::<f64>();
    stream_order::<DoubleDouble>();
}

/// Whether both words of `z` are zeros (of either sign).
fn is_zero<T: Real>(z: T) -> bool {
    let (a, b) = z.to_parts();
    a.to_bits() << 1 == 0 && b.to_bits() << 1 == 0
}

/// The registered `√½` of the backend.
fn sqrt_half<T: Real>() -> T {
    let hi = f64::from_bits(
        u64::from_str_radix(&hex_of(&text("RNG-SQRT-HALF-HI", "notes")), 16).unwrap(),
    );
    let lo = vector("RNG-SQRT-HALF-LO")["value"]
        .as_float()
        .unwrap_or_else(|| text("RNG-SQRT-HALF-LO", "value").parse().unwrap());
    let hi_v = vector("RNG-SQRT-HALF-HI")["value"]
        .as_float()
        .unwrap_or_else(|| text("RNG-SQRT-HALF-HI", "value").parse().unwrap());
    assert_eq!(
        hi.to_bits(),
        hi_v.to_bits(),
        "RNG-SQRT-HALF-HI: value and hex"
    );
    if bits::<T>() == 53 {
        T::from_f64(hi)
    } else {
        T::from_parts(hi, lo)
    }
}

/// The bits of the hex float `0x1.<13 hex>p-1` in a row's notes.
fn hex_of(notes: &str) -> String {
    let s = &notes[notes.find("0x1.").unwrap() + 4..];
    let frac: String = s.chars().take(13).collect();
    let bits = (0x3fe_u64 << 52) | u64::from_str_radix(&frac, 16).unwrap();
    format!("{bits:x}")
}

fn sqrt_half_case<T: Real>() -> u64 {
    let h = sqrt_half::<T>();
    let n = uniform_words::<T>();
    let p = bits::<T>();
    let mut bad = 0_u64;
    for (_, _, w, _, _) in rows::<T>() {
        let first = &w[..n];
        let mut zero = first.to_vec();
        zero.extend(co_words::<T>(0));
        let (r, z) = normal_from_words::<T>(&zero).unwrap();
        bad += u64::from(!is_zero(z));
        for (i, (sc, ss)) in [(1, 1), (-1, 1), (-1, -1), (1, -1)].into_iter().enumerate() {
            let j = (2 * i as u128 + 1) << (p - 3);
            let mut words = first.to_vec();
            words.extend(co_words::<T>(j));
            let (z1, z2) = normal_from_words::<T>(&words).unwrap();
            let want1 = r * if sc > 0 { h } else { -h };
            let want2 = r * if ss > 0 { h } else { -h };
            bad += u64::from(!same_bits(z1, want1) || !same_bits(z2, want2));
        }
    }
    bad
}

/// At odd multiples of `π/4` both factors are the registered `√½` with the right signs (rows
/// RNG-SQRT-HALF-HI/LO, RNG-NORMAL-SQRT-HALF-MISMATCHES).
///
/// Verifies: NUM-042
#[test]
fn odd_multiples_of_a_quarter_pi_use_the_registered_root_half() {
    let bad = sqrt_half_case::<f64>() + sqrt_half_case::<DoubleDouble>();
    assert_eq!(bad, count("RNG-NORMAL-SQRT-HALF-MISMATCHES"));
}

/// `u₁ = 1` with every `u₂` of the table: (outputs that are not zero, outputs whose bits differ
/// from `r₀·c` and `r₀·s` with `r₀ = √(−2·(+0))` computed in the backend, i.e. with `ln 1 = +0`
/// exactly, not `−0`). The signs of `c` and `s` come from the same row with its own `u₁ < 1`:
/// there `z = r·c` with `r > 0`, so `r₀·z` has the sign of `r₀·c`.
fn ln_one_case<T: Real>() -> (u64, u64) {
    let n = uniform_words::<T>();
    // The (0, 1] numerator of u₁ = 1: 2^53 (f64, one word) or 2^106 (double-double, two).
    let full = 1_u128 << if n == 1 { 53 } else { 106 };
    let r0 = (T::ZERO * T::from_f64(-2.0)).sqrt();
    let (mut bad, mut sign) = (0_u64, 0_u64);
    for (k1, _, w, _, _) in rows::<T>() {
        let mut words = vec![u64::MAX; n];
        words.extend_from_slice(&w[n..2 * n]);
        let (z1, z2) = normal_from_words::<T>(&words).unwrap();
        bad += u64::from(!is_zero(z1)) + u64::from(!is_zero(z2));
        if k1 != full {
            let (c, s) = normal_from_words::<T>(&w).unwrap();
            sign += u64::from(!same_bits(z1, r0 * c)) + u64::from(!same_bits(z2, r0 * s));
        }
    }
    (bad, sign)
}

/// `u₁ = 1` gives zeros (row RNG-NORMAL-LN-ONE-MISMATCHES), and the zeros are those of
/// `ln 1 = +0` bit for bit (sign included), so a `−0` there is caught.
///
/// The sign check is an additional assertion, not the row's quantity: the row counts outputs that
/// are not zero and accepts zeros of either sign. Its source is the ADR-0016 amendment of
/// 2026-12-23 for 9.2, finding F-3: the crate uses `ln u₁ = +0` (so `r = √(−2·(+0)) = −0`); and
/// the amendment for the 9.3 follow-up. Its target, 0 mismatches, is the row's value, 0.
///
/// Verifies: NUM-042
#[test]
fn unit_u1_gives_zeros() {
    let (b64, s64) = ln_one_case::<f64>();
    let (bdd, sdd) = ln_one_case::<DoubleDouble>();
    let want = count("RNG-NORMAL-LN-ONE-MISMATCHES");
    assert_eq!(b64 + bdd, want);
    assert_eq!(s64 + sdd, want, "zeros of ln 1 = -0, not +0");
}

/// The double-double words of `u₁ = 1 − m·2^-106` (the `(0, 1]` numerator `2^106 − m`) followed
/// by the words of `u₂ = 0`.
fn near_one_words(m: u128) -> Vec<u64> {
    let top = (1_u128 << 106) - m - 1;
    let mask = (1_u128 << 53) - 1;
    vec![
        ((top >> 53) as u64) << 11,
        ((top & mask) as u64) << 11,
        0,
        0,
    ]
}

/// F-1 bit for bit: for `u₁ = 1 − v`, `v = m·2^-106 < 2^-60`, the double-double `ln u₁` is
/// `−(v + v²/2)`, `v²/2 = m²·2^-213` exact as a double-double and one double-double addition
/// (ADR-0016 amendment 2026-12-23), so `z₁` at `u₂ = 0` is `√(−2 ln u₁)` of that value. The
/// rounding of `v²/2` to a double-double is computed here independently of the crate (nearest
/// binary64 of the integer `m²`, then the exact remainder). Inputs: every double-double row of the
/// normal table with `m < 2^46`, `m` = 1, 2, 3, `2^46 − 1`, and `m` from the seeded test words.
/// Under row RNG-DD-NORMAL-REL-BOUND, whose notes register the construction; target 0.
///
/// Verifies: NUM-042
#[test]
fn near_one_double_double_ln_is_the_registered_series() {
    let limit = 1_u128 << 46;
    let mut ms: Vec<u128> = rows::<DoubleDouble>()
        .into_iter()
        .map(|(k1, ..)| (1_u128 << 106) - k1)
        .filter(|&m| m > 0 && m < limit)
        .collect();
    assert!(!ms.is_empty(), "no table rows near u1 = 1");
    ms.extend([1, 2, 3, limit - 1]);
    ms.extend(
        common::seeded("rng:tests:f1", 1 << 10)
            .into_iter()
            .map(|w| u128::from(w) % (limit - 1) + 1),
    );
    let two = DoubleDouble::from_f64(-2.0);
    let mut bad = 0_u64;
    for m in ms {
        let scale = 2.0_f64.powi(-213);
        let sq = m * m;
        let hi_int = sq as f64;
        let rest = i128::try_from(sq).unwrap() - i128::try_from(hi_int as u128).unwrap();
        let half_sq = DoubleDouble::from_parts(hi_int * scale, rest as f64 * scale);
        let v = DoubleDouble::from_f64((m as f64) * 2.0_f64.powi(-106));
        let ln = -(v + half_sq);
        let want = (ln * two).sqrt();
        let (z1, z2): (DoubleDouble, DoubleDouble) = normal_from_words(&near_one_words(m)).unwrap();
        bad += u64::from(!same_bits(z1, want * DoubleDouble::ONE) || !is_zero(z2));
    }
    assert_eq!(
        bad, 0,
        "RNG-DD-NORMAL-REL-BOUND (F-1): pairs off the registered series"
    );
}

/// The F-1 threshold, from above: for `u₁ = 1 − m·2^-106` with `2^46 ≤ m ≤ 2^61` (outside the
/// series' range) the double-double output meets RNG-DD-NORMAL-REL-BOUND against the exact
/// `√(−2 ln u₁)` (astro-float at 256 bits), and equals `√(−2 ln u₁)` with the backend's `ln`
/// bit for bit (ADR-0016 amendment 2026-12-23: the series only for `m < 2^46`). The normal table
/// has no `m` in `[2^48, 2^60)`; here `m` runs over every power of two from `2^46` to `2^61`, its
/// neighbours `± 1`, and seeded values spread evenly in `log₂ m`.
///
/// Verifies: NUM-042
#[test]
fn near_one_threshold_holds_from_above() {
    let id = "RNG-DD-NORMAL-REL-BOUND";
    let bound = abs_tol(id);
    let (lo, hi) = (46_u32, 61_u32);
    let mut ms: Vec<u128> = Vec::new();
    for e in lo..=hi {
        let p = 1_u128 << e;
        ms.extend([p, p + 1]);
        if e > lo {
            ms.push(p - 1);
        }
    }
    for w in common::seeded("rng:tests:f1-threshold", 1 << 9) {
        let e = lo + u32::try_from(w % u64::from(hi - lo)).unwrap();
        let frac = u128::from(w >> 8) & ((1_u128 << e) - 1);
        ms.push((1_u128 << e) | frac);
    }
    let mut cc = consts();
    let two = DoubleDouble::from_f64(-2.0);
    let mut worst = 0.0_f64;
    let mut bad = 0_u64;
    for m in ms {
        let words = near_one_words(m);
        let (z1, z2): (DoubleDouble, DoubleDouble) = normal_from_words(&words).unwrap();
        let u1: DoubleDouble = ferro_fidelity_rng::uniform_from_words(
            ferro_fidelity_rng::Interval::OpenClosed,
            &words,
        )
        .unwrap();
        bad += u64::from(!same_bits(z1, (u1.ln() * two).sqrt()) || !is_zero(z2));
        let k1 = (1_u128 << 106) - m;
        let u = common::big_dyadic(&format!("{k1:x}"), 106, &mut cc);
        let exact = u.ln(P, RM, &mut cc).mul(&big_f64(-2.0), P, RM).sqrt(P, RM);
        let e = rel_err(z1, &exact);
        if e > worst {
            worst = e;
        }
        bad += u64::from(e.is_nan() || e > bound);
    }
    eprintln!("{id}: near-one threshold, measured {worst} u^2 for 2^46 <= m <= 2^61");
    assert_eq!(
        bad, 0,
        "{id}: outputs off the bound or off the backend's ln above the threshold"
    );
}

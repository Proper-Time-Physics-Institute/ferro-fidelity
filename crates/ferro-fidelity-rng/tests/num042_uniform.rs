// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The exact uniform conversions against `tests/vectors/rng.toml` and
//! `tests/vectors/golden/rng_uniforms.csv` (ROADMAP 9.3): the facts of every interval and backend,
//! the table, membership, word counts and the stream order.

#![allow(
    clippy::doc_markdown,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{
    INTERVALS, big, big_dyadic, big_value, check_pin, code, consts, count, counter_key, data_rows,
    eq, interval, lt, parse_hex_f64, same_bits, text, trim, vector,
};
use ferro_fidelity_rng::{
    DoubleDouble, Interval, Key, Real, Stream, uniform, uniform_from_words, uniform_in,
    uniform_numerator, uniform_open, uniform_open_closed,
};

/// The stream of row RNG-PHILOX-STREAM-SEEDED-SHA256.
fn seeded_stream() -> Stream {
    let (c, k) = counter_key(&text("RNG-PHILOX-STREAM-SEEDED-SHA256", "quantity"));
    Stream::new(Key::new(k[0], k[1]), c)
}

/// Significand bits and words of a table backend.
fn bits_words(b: &str) -> (u32, usize) {
    match b {
        "F64" => (53, 1),
        "DD" => (106, 2),
        _ => (113, 2),
    }
}

/// The three golden tables match their pins (rows RNG-GOLDEN-*-ROWS).
///
/// Verifies: TST-006, NUM-042
#[test]
fn golden_tables_are_pinned() {
    check_pin("rng_uniforms.csv", "RNG-GOLDEN-UNIFORM-ROWS");
    check_pin("rng_integers.csv", "RNG-GOLDEN-INTEGER-ROWS");
    check_pin("rng_normals.csv", "RNG-GOLDEN-NORMAL-ROWS");
}

/// Count, smallest and largest numerator of every interval and backend (rows
/// RNG-{F64,DD,F128}-UNIFORM-{CO,OC,OO}-{COUNT,SMALLEST,LARGEST}), through the crate's
/// conversion: the extreme words give the extreme numerators, and the numerators step by 1 (2 for
/// the open interval, odd), so the count is (largest − smallest)/step + 1.
///
/// Verifies: NUM-042
#[test]
fn interval_facts_hold() {
    for b in ["F64", "DD", "F128"] {
        let (bits, n) = bits_words(b);
        for iv in INTERVALS {
            let id = |f: &str| format!("RNG-{b}-UNIFORM-{}-{f}", code(iv).to_uppercase());
            let lo = uniform_numerator(bits, iv, &[0; 2][..n]).unwrap();
            let hi = uniform_numerator(bits, iv, &[u64::MAX; 2][..n]).unwrap();
            assert_eq!((lo.1, hi.1), (bits, bits), "{b}: exponent");
            let step = if iv == Interval::Open { 2 } else { 1 };
            let cnt = (hi.0 - lo.0) / step + 1;
            assert_eq!(
                trim(limbs(lo.0)),
                trim(big_value(&id("SMALLEST"))),
                "{}",
                id("SMALLEST")
            );
            assert_eq!(
                trim(limbs(hi.0)),
                trim(big_value(&id("LARGEST"))),
                "{}",
                id("LARGEST")
            );
            assert_eq!(
                trim(limbs(cnt)),
                trim(big_value(&id("COUNT"))),
                "{}",
                id("COUNT")
            );
        }
    }
}

fn limbs(x: u128) -> Vec<u64> {
    vec![x as u64, (x >> 64) as u64]
}

/// The largest double-double uniform below 1 is the pair (1.0, −2^-106) (rows
/// RNG-DD-UNIFORM-NEAR-ONE-HI/LO).
///
/// Verifies: NUM-042
#[test]
fn double_double_near_one_is_the_full_pair() {
    let num = |id: &str| -> f64 {
        let v = vector(id);
        v["value"]
            .as_float()
            .or_else(|| v["value"].as_str().and_then(|s| s.parse().ok()))
            .unwrap()
    };
    let hi = num("RNG-DD-UNIFORM-NEAR-ONE-HI");
    let lo = num("RNG-DD-UNIFORM-NEAR-ONE-LO");
    for iv in [Interval::ClosedOpen, Interval::Open] {
        let u: DoubleDouble = uniform_from_words(iv, &[u64::MAX, u64::MAX]).unwrap();
        let (h, l) = u.to_parts();
        assert_eq!(
            (h.to_bits(), l.to_bits()),
            (hi.to_bits(), lo.to_bits()),
            "{iv:?}"
        );
    }
}

/// Every table row: the conversion equals numerator·2^-exponent exactly and its binary64 words
/// equal the row's, bit for bit (rows RNG-{F64,DD}-UNIFORM-TABLE-MISMATCHES); for f128 the
/// numerator of the crate's conversion (RNG-F128-UNIFORM-TABLE-MISMATCHES, the value itself under
/// the nightly f128 test).
///
/// Verifies: NUM-042
#[test]
fn uniform_table_holds() {
    let t = check_pin("rng_uniforms.csv", "RNG-GOLDEN-UNIFORM-ROWS");
    let mut cc = consts();
    let mut bad = std::collections::BTreeMap::<String, u64>::new();
    let mut seen = std::collections::BTreeMap::<String, u64>::new();
    for r in data_rows(&t) {
        let (b, iv) = (r[0].as_str(), interval(&r[1]));
        let mut words = vec![u64::from_str_radix(&r[2], 16).unwrap()];
        if !r[3].is_empty() {
            words.push(u64::from_str_radix(&r[3], 16).unwrap());
        }
        let (bits, _) = bits_words(b);
        let e: u32 = r[5].parse().unwrap();
        let num = u128::from_str_radix(&r[4], 16).unwrap();
        let mut ok = uniform_numerator(bits, iv, &words).unwrap() == (num, e);
        let exact = big_dyadic(&r[4], e, &mut cc);
        match b {
            "F64" => {
                let u: f64 = uniform_from_words(iv, &words).unwrap();
                ok &= eq(&big(u), &exact) && same_bits(u, parse_hex_f64(&r[6]));
                ok &= parse_hex_f64(&r[7]) == 0.0;
            }
            "DD" => {
                let u: DoubleDouble = uniform_from_words(iv, &words).unwrap();
                let want = DoubleDouble::from_parts(parse_hex_f64(&r[6]), parse_hex_f64(&r[7]));
                let (h, l) = u.to_parts();
                ok &= eq(&big(u), &exact)
                    && h.to_bits() == parse_hex_f64(&r[6]).to_bits()
                    && l.to_bits() == parse_hex_f64(&r[7]).to_bits()
                    && same_bits(u, want);
            }
            _ => {}
        }
        *seen.entry(b.to_owned()).or_default() += 1;
        if !ok {
            if std::env::var("RNG_DEBUG").is_ok() {
                eprintln!("bad row {r:?}");
            }
            *bad.entry(b.to_owned()).or_default() += 1;
        }
    }
    for b in ["F64", "DD", "F128"] {
        assert!(seen.get(b).copied().unwrap_or(0) > 0, "{b}: no table rows");
        let id = format!("RNG-{b}-UNIFORM-TABLE-MISMATCHES");
        assert_eq!(bad.get(b).copied().unwrap_or(0), count(&id), "{id}");
    }
}

/// Interval membership of `u` (the full value).
fn inside<T: Real>(u: T, iv: Interval) -> bool {
    let v = big(u);
    let zero = big(T::ZERO);
    let one = big(T::ONE);
    match iv {
        Interval::ClosedOpen => !lt(&v, &zero) && lt(&v, &one),
        Interval::OpenClosed => lt(&zero, &v) && !lt(&one, &v),
        Interval::Open => lt(&zero, &v) && lt(&v, &one),
    }
}

fn membership<T: Real>(b: &str) {
    let (_, n) = bits_words(b);
    let t = check_pin("rng_uniforms.csv", "RNG-GOLDEN-UNIFORM-ROWS");
    let mut bad = 0_u64;
    for iv in INTERVALS {
        for r in data_rows(&t).iter().filter(|r| r[0] == b) {
            let mut w = vec![u64::from_str_radix(&r[2], 16).unwrap()];
            if !r[3].is_empty() {
                w.push(u64::from_str_radix(&r[3], 16).unwrap());
            }
            if !inside(uniform_from_words::<T>(iv, &w).unwrap(), iv) {
                bad += 1;
            }
        }
        let mut s = seeded_stream();
        let mut w = [0_u64; 2];
        for _ in 0..((1_u64 << 16) / n as u64) {
            s.fill_u64(&mut w[..n]);
            if !inside(uniform_from_words::<T>(iv, &w[..n]).unwrap(), iv) {
                bad += 1;
            }
        }
    }
    assert_eq!(
        bad,
        count(&format!("RNG-{b}-UNIFORM-MEMBERSHIP-MISMATCHES"))
    );
}

/// Every value lies in its interval (rows RNG-{F64,DD}-UNIFORM-MEMBERSHIP-MISMATCHES; the
/// double-double value as the full pair).
///
/// Verifies: NUM-042
#[test]
fn uniforms_lie_in_their_interval() {
    membership::<f64>("F64");
    membership::<DoubleDouble>("DD");
}

/// The f128 rows' membership by numerator (on any toolchain): 0 ≤ N < 2^113 on `[0, 1)`,
/// 0 < N ≤ 2^113 on `(0, 1]`, 0 < N < 2^113 and odd on `(0, 1)` (row
/// RNG-F128-UNIFORM-MEMBERSHIP-MISMATCHES).
///
/// Verifies: NUM-042
#[test]
fn f128_numerators_lie_in_their_interval() {
    let t = check_pin("rng_uniforms.csv", "RNG-GOLDEN-UNIFORM-ROWS");
    let top = 1_u128 << 113;
    let mut bad = 0_u64;
    let ok = |iv: Interval, n: u128| match iv {
        Interval::ClosedOpen => n < top,
        Interval::OpenClosed => n > 0 && n <= top,
        Interval::Open => n > 0 && n < top && n % 2 == 1,
    };
    for iv in INTERVALS {
        for r in data_rows(&t).iter().filter(|r| r[0] == "F128") {
            let w = [
                u64::from_str_radix(&r[2], 16).unwrap(),
                u64::from_str_radix(&r[3], 16).unwrap(),
            ];
            if !ok(iv, uniform_numerator(113, iv, &w).unwrap().0) {
                bad += 1;
            }
        }
        let mut s = seeded_stream();
        let mut w = [0_u64; 2];
        for _ in 0..(1_u64 << 15) {
            s.fill_u64(&mut w);
            if !ok(iv, uniform_numerator(113, iv, &w).unwrap().0) {
                bad += 1;
            }
        }
    }
    assert_eq!(bad, count("RNG-F128-UNIFORM-MEMBERSHIP-MISMATCHES"));
}

fn stream_order<T: Real>(b: &str) {
    let mut bad = 0_u64;
    let mut words = 0_u64;
    for iv in INTERVALS {
        let mut a = seeded_stream();
        let mut w = seeded_stream();
        let mut c = seeded_stream();
        let n0 = a.position();
        for _ in 0..(1_u64 << 12) {
            let u: T = match iv {
                Interval::ClosedOpen => uniform(&mut a),
                Interval::OpenClosed => uniform_open_closed(&mut a),
                Interval::Open => uniform_open(&mut a),
            };
            if !same_bits(u, uniform_in::<T>(&mut c, iv)) {
                bad += 1;
            }
            let mut ws = [0_u64; 2];
            let n = usize::try_from(count(&format!("RNG-{b}-UNIFORM-WORDS"))).unwrap();
            w.fill_u64(&mut ws[..n]);
            if !same_bits(u, uniform_from_words::<T>(iv, &ws[..n]).unwrap()) {
                bad += 1;
            }
        }
        words = (a.position() - n0) >> 12;
    }
    assert_eq!(
        bad,
        count(&format!("RNG-{b}-UNIFORM-STREAM-ORDER-MISMATCHES"))
    );
    assert_eq!(
        words,
        count(&format!("RNG-{b}-UNIFORM-WORDS")),
        "{b}: words per uniform"
    );
}

/// The stream conversions equal the word-level form on the stream's next words, and take the
/// registered number of words (rows RNG-{F64,DD}-UNIFORM-STREAM-ORDER-MISMATCHES, -WORDS).
///
/// Verifies: NUM-042, API-011
#[test]
fn stream_uniforms_take_words_in_order() {
    stream_order::<f64>("F64");
    stream_order::<DoubleDouble>("DD");
}

/// The word-level form needs the backend's words (API-011).
///
/// Verifies: API-011
#[test]
fn short_words_are_an_error() {
    assert!(uniform_from_words::<f64>(Interval::ClosedOpen, &[]).is_err());
    assert!(uniform_from_words::<DoubleDouble>(Interval::ClosedOpen, &[0]).is_err());
    assert!(uniform_numerator(113, Interval::Open, &[0]).is_err());
}

/// f128 on a stable toolchain, at the numerator level: the 113-bit conversion reads exactly the
/// registered words (one is too few, extra words are ignored), and the numerators taken in stream
/// order from the seeded stream equal those of the next two words (rows RNG-F128-UNIFORM-WORDS,
/// RNG-F128-UNIFORM-STREAM-ORDER-MISMATCHES; the f128 values themselves need a nightly toolchain,
/// ROADMAP 9.3 open point).
///
/// Verifies: NUM-042, API-011
#[test]
fn f128_conversion_reads_two_words_in_order() {
    let n = usize::try_from(count("RNG-F128-UNIFORM-WORDS")).unwrap();
    let mut bad = 0_u64;
    for iv in INTERVALS {
        assert!(uniform_numerator(113, iv, &[0; 2][..n - 1]).is_err());
        let mut a = seeded_stream();
        let mut b = seeded_stream();
        for _ in 0..(1_u64 << 12) {
            let mut w = [0_u64; 3];
            a.fill_u64(&mut w[..n]);
            let mut v = [0_u64; 2];
            b.fill_u64(&mut v[..n]);
            w[n] = u64::MAX;
            if uniform_numerator(113, iv, &w).unwrap() != uniform_numerator(113, iv, &v).unwrap() {
                bad += 1;
            }
        }
        assert_eq!(a.position(), (1 << 12) * n as u64);
    }
    assert_eq!(bad, count("RNG-F128-UNIFORM-STREAM-ORDER-MISMATCHES"));
}

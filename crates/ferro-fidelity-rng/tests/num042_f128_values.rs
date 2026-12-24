// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The f128 uniform rows on f128 values (ROADMAP 9.3 follow-up): RNG-F128-UNIFORM-TABLE-MISMATCHES,
//! -MEMBERSHIP-MISMATCHES, -WORDS and -STREAM-ORDER-MISMATCHES. The other test files check these
//! rows by proxy, on the integer numerators, on any toolchain; this file checks the f128 values
//! themselves, bit for bit, and compiles only with the cfg `ff_rng_f128` on a nightly toolchain with
//! ferro-fidelity-real's `f128` feature (the informational CI job `f128 rng`):
//!
//! ```sh
//! RUSTFLAGS="--cfg ff_rng_f128" cargo +nightly-2026-10-15 nextest run -p ferro-fidelity-rng \
//!     --features ferro-fidelity-real/f128 -E 'binary(num042_f128_values)'
//! ```
//!
//! Without the cfg the file is empty. The values are compared through `f128::to_bits`, never through
//! `Real::to_parts` (two binary64 words hold only 106 of the 113 bits).

#![cfg_attr(ff_rng_f128, feature(f128))]
#![cfg(ff_rng_f128)]
#![allow(
    clippy::doc_markdown,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure; a numerator \
              below 2^114 converts to f128 exactly"
)]

mod common;

use common::{INTERVALS, check_pin, count, counter_key, data_rows, interval, text};
use ferro_fidelity_rng::{
    Interval, Key, Stream, uniform, uniform_from_words, uniform_in, uniform_open,
    uniform_open_closed,
};

/// The stream of row RNG-PHILOX-STREAM-SEEDED-SHA256.
fn seeded_stream() -> Stream {
    let (c, k) = counter_key(&text("RNG-PHILOX-STREAM-SEEDED-SHA256", "quantity"));
    Stream::new(Key::new(k[0], k[1]), c)
}

/// The words of one f128 uniform (row RNG-F128-UNIFORM-WORDS).
fn words_per_uniform() -> usize {
    usize::try_from(count("RNG-F128-UNIFORM-WORDS")).unwrap()
}

/// `2^-e` exactly, as the binary128 word with biased exponent `16383 − e` (normal for `e < 16383`).
fn pow2_neg(e: u32) -> f128 {
    f128::from_bits(u128::from(16383 - e) << 112) // lint: allow-literal(binary128 exponent bias and field position, IEEE 754 format constants)
}

/// `n·2^-e`, exact for `n ≤ 2^113`.
fn dyadic(n: u128, e: u32) -> f128 {
    (n as f128) * pow2_neg(e)
}

/// Every f128 row of the uniform table: `uniform_from_words(interval, words)` equals
/// `numerator·2^-exponent` bit for bit (row RNG-F128-UNIFORM-TABLE-MISMATCHES, on values).
///
/// Verifies: NUM-042
#[test]
fn f128_uniform_table_holds_on_values() {
    let t = check_pin("rng_uniforms.csv", "RNG-GOLDEN-UNIFORM-ROWS");
    let (mut seen, mut bad) = (0_u64, 0_u64);
    for r in data_rows(&t).iter().filter(|r| r[0] == "F128") {
        let w = [
            u64::from_str_radix(&r[2], 16).unwrap(),
            u64::from_str_radix(&r[3], 16).unwrap(),
        ];
        let num = u128::from_str_radix(&r[4], 16).unwrap();
        let e: u32 = r[5].parse().unwrap();
        let u: f128 = uniform_from_words(interval(&r[1]), &w).unwrap();
        seen += 1;
        if u.to_bits() != dyadic(num, e).to_bits() {
            if std::env::var("RNG_DEBUG").is_ok() {
                eprintln!("bad row {r:?}");
            }
            bad += 1;
        }
    }
    assert!(seen > 0, "no f128 table rows");
    assert_eq!(bad, count("RNG-F128-UNIFORM-TABLE-MISMATCHES"));
}

fn inside(u: f128, iv: Interval) -> bool {
    match iv {
        Interval::ClosedOpen => u >= 0.0 && u < 1.0,
        Interval::OpenClosed => u > 0.0 && u <= 1.0,
        Interval::Open => u > 0.0 && u < 1.0,
    }
}

/// Every f128 value of the table's words and of the first 2^16 words of the seeded stream lies in
/// its interval (row RNG-F128-UNIFORM-MEMBERSHIP-MISMATCHES, on values).
///
/// Verifies: NUM-042
#[test]
fn f128_uniforms_lie_in_their_interval() {
    let t = check_pin("rng_uniforms.csv", "RNG-GOLDEN-UNIFORM-ROWS");
    let n = words_per_uniform();
    let mut bad = 0_u64;
    for iv in INTERVALS {
        for r in data_rows(&t).iter().filter(|r| r[0] == "F128") {
            let w = [
                u64::from_str_radix(&r[2], 16).unwrap(),
                u64::from_str_radix(&r[3], 16).unwrap(),
            ];
            bad += u64::from(!inside(uniform_from_words(iv, &w).unwrap(), iv));
        }
        let mut s = seeded_stream();
        let mut w = [0_u64; 2];
        for _ in 0..((1_u64 << 16) / n as u64) {
            s.fill_u64(&mut w[..n]);
            bad += u64::from(!inside(uniform_from_words(iv, &w[..n]).unwrap(), iv));
        }
    }
    assert_eq!(bad, count("RNG-F128-UNIFORM-MEMBERSHIP-MISMATCHES"));
}

/// 4096 calls of each stream conversion per interval equal `uniform_from_words` on the stream's
/// next words, bit for bit, and each call takes the registered number of words (rows
/// RNG-F128-UNIFORM-STREAM-ORDER-MISMATCHES and RNG-F128-UNIFORM-WORDS, on values).
///
/// Verifies: NUM-042, API-011
#[test]
fn f128_stream_uniforms_take_words_in_order() {
    let n = words_per_uniform();
    let mut bad = 0_u64;
    for iv in INTERVALS {
        let mut a = seeded_stream();
        let mut c = seeded_stream();
        let mut w = seeded_stream();
        let n0 = a.position();
        for _ in 0..(1_u64 << 12) {
            let u: f128 = match iv {
                Interval::ClosedOpen => uniform(&mut a),
                Interval::OpenClosed => uniform_open_closed(&mut a),
                Interval::Open => uniform_open(&mut a),
            };
            bad += u64::from(u.to_bits() != uniform_in::<f128>(&mut c, iv).to_bits());
            let mut ws = [0_u64; 2];
            w.fill_u64(&mut ws[..n]);
            bad += u64::from(
                u.to_bits() != uniform_from_words::<f128>(iv, &ws[..n]).unwrap().to_bits(),
            );
        }
        assert_eq!(
            (a.position() - n0) >> 12,
            count("RNG-F128-UNIFORM-WORDS"),
            "{iv:?}: words per uniform"
        );
        assert_eq!(a.position(), c.position(), "{iv:?}: uniform_in words");
    }
    assert_eq!(bad, count("RNG-F128-UNIFORM-STREAM-ORDER-MISMATCHES"));
}

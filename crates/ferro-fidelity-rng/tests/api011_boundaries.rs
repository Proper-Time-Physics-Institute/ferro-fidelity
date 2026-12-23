// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! API-011: every public function of ferro-fidelity-rng at its boundaries returns without a panic
//! (extreme keys, counters and positions, the wrap, extreme words in every interval and backend,
//! the extreme range sizes and the error cases).

#![allow(
    clippy::doc_markdown,
    clippy::unwrap_used,
    reason = "test file: a failed unwrap is a test failure"
)]

use ferro_fidelity_rng::{
    DoubleDouble, Interval, Key, RngError, Stream, below, lemire_threshold, normal_from_words,
    normal_pair, philox4x64_10, philox4x64_rounds, splitmix64_s, uniform, uniform_from_words,
    uniform_in, uniform_numerator, uniform_open, uniform_open_closed,
};

const EDGE: [u64; 5] = [0, 1, 1 << 63, u64::MAX - 1, u64::MAX];
const INTERVALS: [Interval; 3] = [Interval::ClosedOpen, Interval::OpenClosed, Interval::Open];

/// The block function, the keys and the streams at extreme values, through the wrap.
///
/// Verifies: API-011
#[test]
fn generator_and_streams_at_the_boundaries() {
    for &a in &EDGE {
        for &b in &EDGE {
            let c = [a, b, a, b];
            let _ = philox4x64_10(c, [a, b]);
            let _ = philox4x64_rounds(c, [a, b], 0);
            let _ = philox4x64_rounds(c, [a, b], 1);
            let _ = splitmix64_s(a);
            for key in [Key::new(a, b), Key::from_seed(a, b)] {
                for &w in &EDGE {
                    let mut s = Stream::at(key, [u64::MAX; 4], w);
                    assert_eq!(s.position(), w);
                    let mut buf = [0_u64; 9];
                    s.fill_u64(&mut buf);
                    s.fill_u64(&mut []);
                    let _ = s.next_u64();
                    assert_eq!(s.position(), w.wrapping_add(10));
                    assert_eq!(s.key(), key);
                }
            }
        }
    }
}

/// The conversions, integers and normals at extreme words, with the error cases.
///
/// Verifies: API-011
#[test]
fn conversions_at_the_boundaries() {
    for &a in &EDGE {
        for &b in &EDGE {
            let w = [a, b, a, b];
            for iv in INTERVALS {
                let _: f64 = uniform_from_words(iv, &w).unwrap();
                let _: DoubleDouble = uniform_from_words(iv, &w).unwrap();
                for bits in [53, 106, 113] {
                    assert!(uniform_numerator(bits, iv, &w).is_ok());
                }
                assert_eq!(
                    uniform_numerator(0, iv, &w),
                    Err(RngError::Unsupported),
                    "unsupported width"
                );
            }
            let _: (f64, f64) = normal_from_words(&w).unwrap();
            let _: (DoubleDouble, DoubleDouble) = normal_from_words(&w).unwrap();
            assert_eq!(normal_from_words::<f64>(&w[..1]), Err(RngError::WordsShort));
            assert_eq!(
                normal_from_words::<DoubleDouble>(&w[..3]),
                Err(RngError::WordsShort)
            );
        }
    }
    let mut s = Stream::new(Key::from_seed(0, 0), [u64::MAX; 4]);
    for _ in 0..8 {
        let _: f64 = uniform(&mut s);
        let _: DoubleDouble = uniform_open(&mut s);
        let _: f64 = uniform_open_closed(&mut s);
        let _: DoubleDouble = uniform_in(&mut s, Interval::Open);
        let _: (f64, f64) = normal_pair(&mut s);
        let _: (DoubleDouble, DoubleDouble) = normal_pair(&mut s);
        for n in [1, 2, 3, 1 << 63, (1 << 63) + 1, u64::MAX - 1, u64::MAX] {
            assert!(below(&mut s, n).unwrap() < n);
            assert!(lemire_threshold(n).unwrap() < n);
        }
    }
    assert_eq!(lemire_threshold(0), Err(RngError::EmptyRange));
    assert_eq!(below(&mut s, 0), Err(RngError::EmptyRange));
    let e = RngError::EmptyRange;
    assert_ne!(format!("{e}"), "");
}

// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-043 (and NUM-006): the reproducibility digest set RNG of ferro-fidelity-rng (ROADMAP
//! sub-step 9.4, ADR-0016 Determinism). The test hashes the bits of the generator's outputs over a
//! frozen list of runs and compares the SHA-256 with the regression pins of
//! `tests/vectors/reproducibility-digest.toml`, and the number of named runs with their `-RUNS`
//! rows:
//! * RNG-WORDS-REPRO-DIGEST: the integer runs, the same for every backend: the block function, the
//!   key derivation, the streams (counter carries and the 2^256 wrap included), positioning, the
//!   integers in a range and the integer error cases.
//! * RNG-F64-REPRO-DIGEST and RNG-DD-REPRO-DIGEST: the floating-point runs of each backend: the
//!   uniforms on all three intervals and the Box–Muller normal variates, from words and from
//!   streams, with the edge cases (u₁ = 1, odd multiples of π/4, u₁ near 1) and the error cases.
//!
//! f128 is not in the set: its values need the nightly feature of ferro-fidelity-real and stay with
//! the nightly follow-up job (founder decision 2026-12-23).
//!
//! The encoding is the ROOTS/QUAD/LSQ/ODE/DUAL/FFT one: reals as their leading and trailing
//! binary64 words, words and sizes as u64, little-endian, NaN words hashed as one canonical NaN, a
//! zero keeps its sign (so the zeros of u₁ = 1, of either sign by ADR-0016 F-3, are pinned bit for
//! bit), the digest read as a big-endian unsigned integer.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::print_stdout,
    clippy::cast_possible_truncation,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{INTERVALS, check_pin, code, data_rows, root, seeded, tag};
use ferro_fidelity_rng::{
    DoubleDouble, Interval, Key, Real, Stream, below, lemire_threshold, normal_from_words,
    normal_pair, philox4x64_10, philox4x64_rounds, splitmix64_s, uniform_from_words, uniform_in,
};
use sha2::{Digest, Sha256};

/// Edge words of the frozen inputs (zero, one, the top bit, all ones and their neighbours).
const EDGE: [u64; 6] = [0, 1, 1 << 63, (1 << 63) - 1, u64::MAX - 1, u64::MAX];

/// The ranges of the integer runs (frozen with the pins): small, a power of two and its
/// neighbours, just above 2^32, the top half and the largest range.
const RANGES: [u64; 12] = [
    1,
    2,
    3,
    7,
    10,
    1 << 32,
    (1 << 32) + 1,
    (1 << 63) - 1,
    1 << 63,
    (1 << 63) + 1,
    u64::MAX - 1,
    u64::MAX,
];

/// The frozen seed of the derived keys and streams (frozen with the pins; the digest set's date).
const SEED: u64 = 20_261_223; // lint: allow-literal(frozen digest input, test-construction data)

/// Words drawn per stream run, and draws per stream-fed uniform, integer and normal run.
const STREAM_WORDS: usize = 64;
const DRAWS: usize = 256;

// --- hashing -----------------------------------------------------------------------------------

/// Hashes names, words, sizes and reals (NaN words canonicalised) and counts the named runs.
struct Hasher {
    sha: Sha256,
    runs: u64,
    words: u64,
}

impl Hasher {
    fn new() -> Self {
        Self {
            sha: Sha256::new(),
            runs: 0,
            words: 0,
        }
    }

    fn name(&mut self, name: &str) {
        self.runs += 1;
        self.sha.update(name.as_bytes());
    }

    fn word(&mut self, w: u64) {
        self.sha.update(w.to_le_bytes());
        self.words += 1;
    }

    fn words(&mut self, ws: &[u64]) {
        self.size(ws.len());
        for &w in ws {
            self.word(w);
        }
    }

    fn size(&mut self, n: usize) {
        self.word(u64::try_from(n).unwrap());
    }

    fn real<R: Real>(&mut self, x: R) {
        let (hi, lo) = x.to_parts();
        for w in [hi, lo] {
            let bits = if w.is_nan() {
                f64::NAN.to_bits()
            } else {
                w.to_bits()
            };
            self.word(bits);
        }
    }

    fn text(&mut self, s: &str) {
        self.sha.update(s.as_bytes());
    }
}

// --- frozen inputs ----------------------------------------------------------------------------------

/// The frozen counters of the block-function and stream runs: zero, all ones, carries into
/// counter words 1, 2 and 3, the last block before the 2^256 wrap, and two seeded counters.
fn counters() -> Vec<[u64; 4]> {
    let s = seeded("digest-rng counters", 8);
    vec![
        [0, 0, 0, 0],
        [u64::MAX; 4],
        [u64::MAX - 1, 0, 0, 0],
        [u64::MAX, u64::MAX - 1, 0, 0],
        [u64::MAX, u64::MAX, u64::MAX - 1, 0],
        [u64::MAX - 2, u64::MAX, u64::MAX, u64::MAX],
        [s[0], s[1], s[2], s[3]],
        [s[4], s[5], s[6], s[7]],
    ]
}

/// The frozen keys: zero, all ones, the direct key (seed, stream) and the derived key of the same
/// pair, and two seeded keys.
fn keys() -> Vec<Key> {
    let s = seeded("digest-rng keys", 4);
    vec![
        Key::new(0, 0),
        Key::new(u64::MAX, u64::MAX),
        Key::new(SEED, 0),
        Key::from_seed(SEED, 0),
        Key::new(s[0], s[1]),
        Key::from_seed(s[2], s[3]),
    ]
}

// --- the integer runs --------------------------------------------------------------------------------

fn hash_words(h: &mut Hasher) {
    let counters = counters();
    let keys = keys();
    h.name("philox4x64_10");
    for c in &counters {
        for k in &keys {
            h.words(&philox4x64_10(*c, k.words()));
        }
    }
    h.name("philox4x64 rounds");
    for rounds in 0..=12 {
        h.words(&philox4x64_rounds(counters[6], keys[4].words(), rounds));
    }
    h.name("splitmix64_s");
    let mut xs = EDGE.to_vec();
    xs.extend(seeded("digest-rng splitmix", 32));
    for x in xs {
        h.word(splitmix64_s(x));
    }
    h.name("key from_seed");
    for seed in EDGE {
        for stream in EDGE {
            h.words(&Key::from_seed(seed, stream).words());
        }
    }
    for (ki, k) in keys.iter().enumerate() {
        for (ci, c) in counters.iter().enumerate() {
            h.name(&format!("stream key {ki} counter {ci}"));
            let mut st = Stream::new(*k, *c);
            let mut out = [0_u64; STREAM_WORDS];
            for w in out.iter_mut().take(STREAM_WORDS / 2) {
                *w = st.next_u64();
            }
            st.fill_u64(&mut out[STREAM_WORDS / 2..]);
            h.words(&out);
            h.word(st.position());
        }
    }
    h.name("stream at");
    for word in [0, 1, 3, 4, 5, 1 << 40, u64::MAX - 1, u64::MAX] {
        for c in [counters[0], counters[1], counters[5]] {
            let mut st = Stream::at(keys[3], c, word);
            h.word(st.position());
            let ws: Vec<u64> = (0..9).map(|_| st.next_u64()).collect();
            h.words(&ws);
            h.word(st.position());
        }
    }
    h.name("lemire_threshold");
    for s in RANGES {
        h.word(lemire_threshold(s).unwrap());
    }
    for s in RANGES {
        h.name(&format!("below {s}"));
        let mut st = Stream::new(keys[3], [0, 0, 0, 0]);
        let xs: Vec<u64> = (0..DRAWS).map(|_| below(&mut st, s).unwrap()).collect();
        h.words(&xs);
        h.word(st.position());
    }
    h.name("integer errors");
    let mut st = Stream::new(keys[0], [0, 0, 0, 0]);
    h.text(&format!("{:?}", below(&mut st, 0).err().unwrap()));
    h.word(st.position());
    h.text(&format!("{:?}", lemire_threshold(0).err().unwrap()));
}

// --- the floating-point runs ---------------------------------------------------------------------------

/// Words per uniform of a backend (1 in f64, 2 in double-double).
fn per_uniform<T: Real>() -> usize {
    if tag::<T>() == "DD" { 2 } else { 1 }
}

/// The word lists of the uniform table rows of a backend and interval (frozen by the table's
/// SHA-256 in RNG-GOLDEN-UNIFORM-ROWS), followed by every word or pair of words from [`EDGE`].
fn uniform_inputs<T: Real>(i: Interval) -> Vec<Vec<u64>> {
    let t = check_pin("rng_uniforms.csv", "RNG-GOLDEN-UNIFORM-ROWS");
    let n = per_uniform::<T>();
    let mut out: Vec<Vec<u64>> = data_rows(&t)
        .into_iter()
        .filter(|r| r[0] == tag::<T>() && r[1] == code(i))
        .map(|r| {
            r[2..2 + n]
                .iter()
                .map(|w| u64::from_str_radix(w, 16).unwrap())
                .collect()
        })
        .collect();
    assert!(!out.is_empty(), "no {} {} rows", tag::<T>(), code(i));
    for a in EDGE {
        if n == 1 {
            out.push(vec![a]);
        } else {
            for b in EDGE {
                out.push(vec![a, b]);
            }
        }
    }
    out
}

/// The word lists of the normal table rows of a backend (frozen by RNG-GOLDEN-NORMAL-ROWS),
/// with the u₁ = 1 cases (u₁'s words all ones) and the odd multiples of π/4 (u₂ = (2i+1)/8)
/// built on each row's u₁.
fn normal_inputs<T: Real>() -> Vec<Vec<u64>> {
    let t = check_pin("rng_normals.csv", "RNG-GOLDEN-NORMAL-ROWS");
    let n = per_uniform::<T>();
    let p: u32 = if n == 1 { 53 } else { 106 };
    let table: Vec<Vec<u64>> = data_rows(&t)
        .into_iter()
        .filter(|r| r[0] == tag::<T>())
        .map(|r| {
            r[3].split(' ')
                .map(|w| u64::from_str_radix(w, 16).unwrap())
                .collect()
        })
        .collect();
    assert!(!table.is_empty(), "no {} normal rows", tag::<T>());
    // The [0, 1) words of numerator j.
    let co = |j: u128| -> Vec<u64> {
        if n == 1 {
            vec![(j as u64) << 11]
        } else {
            let mask = (1_u128 << 53) - 1;
            vec![((j >> 53) as u64) << 11, ((j & mask) as u64) << 11]
        }
    };
    let mut out = table.clone();
    for w in &table {
        let mut one = vec![u64::MAX; n];
        one.extend_from_slice(&w[n..2 * n]);
        out.push(one);
        for i in 0..4_u128 {
            let mut q = w[..n].to_vec();
            q.extend(co((2 * i + 1) << (p - 3)));
            out.push(q);
        }
    }
    out
}

fn hash_backend<T: Real>(h: &mut Hasher) {
    let n = per_uniform::<T>();
    for i in INTERVALS {
        h.name(&format!("uniform words {}", code(i)));
        for w in uniform_inputs::<T>(i) {
            h.words(&w);
            h.real(uniform_from_words::<T>(i, &w).unwrap());
        }
        h.name(&format!("uniform stream {}", code(i)));
        let mut st = Stream::new(Key::from_seed(SEED, 1), [u64::MAX - 1, 0, 0, 0]);
        for _ in 0..DRAWS {
            h.real(uniform_in::<T>(&mut st, i));
        }
        h.word(st.position());
    }
    h.name("normal words");
    for w in normal_inputs::<T>() {
        h.words(&w);
        let (z1, z2) = normal_from_words::<T>(&w).unwrap();
        h.real(z1);
        h.real(z2);
    }
    h.name("normal stream");
    let mut st = Stream::new(Key::from_seed(SEED, 2), [0, 0, 0, 0]);
    for _ in 0..DRAWS {
        let (z1, z2) = normal_pair::<T>(&mut st);
        h.real(z1);
        h.real(z2);
    }
    h.word(st.position());
    h.name("float errors");
    for i in INTERVALS {
        let short = vec![0_u64; n - 1];
        h.text(&format!(
            "{:?}",
            uniform_from_words::<T>(i, &short).err().unwrap()
        ));
    }
    let short = vec![0_u64; 2 * n - 1];
    h.text(&format!(
        "{:?}",
        normal_from_words::<T>(&short).err().unwrap()
    ));
}

// --- the digest ---------------------------------------------------------------------------------------

/// The vector `id` of `tests/vectors/reproducibility-digest.toml`.
fn digest_vector(id: &str) -> toml::Table {
    let path = root().join("tests/vectors/reproducibility-digest.toml");
    let doc: toml::Table = toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    doc["vector"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_table().unwrap())
        .find(|t| t["id"].as_str() == Some(id))
        .unwrap_or_else(|| panic!("no vector {id} in tests/vectors/reproducibility-digest.toml"))
        .clone()
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").unwrap();
        s
    })
}

/// The digest as a big-endian unsigned decimal integer.
fn decimal(bytes: &[u8]) -> String {
    let mut n = bytes.to_vec();
    let mut digits = Vec::new();
    while n.iter().any(|&b| b != 0) {
        let mut rem = 0_u32;
        for b in &mut n {
            let cur = rem * 256 + u32::from(*b);
            *b = u8::try_from(cur / 10).unwrap();
            rem = cur % 10;
        }
        digits.push(char::from_digit(rem, 10).unwrap());
    }
    if digits.is_empty() {
        digits.push('0');
    }
    digits.iter().rev().collect()
}

/// Compare the digest and run count of `h` with the vectors `id` and `<id>-RUNS`.
fn check(id: &str, h: Hasher) {
    let (runs, words) = (h.runs, h.words);
    let bytes = h.sha.finalize();
    let got = decimal(&bytes);
    let expected = digest_vector(id)["value"]
        .as_str()
        .expect("digest value is a decimal string")
        .trim()
        .to_owned();
    let runs_id = format!("{id}-RUNS");
    let expected_runs = digest_vector(&runs_id)["value"]
        .as_integer()
        .expect("run count is an integer");
    println!(
        "{id}: {runs} named runs, {words} words, SHA-256 {} = {got} (expected {expected}, \
         {expected_runs} runs)",
        hex(&bytes)
    );
    assert_eq!(
        i64::try_from(runs).unwrap(),
        expected_runs,
        "{runs_id}: number of named runs changed"
    );
    assert_eq!(got, expected, "{id}: reproducibility digest changed");
}

/// The SHA-256 digest of the integer runs of digest set RNG (block function, keys, streams,
/// positioning, integers, integer errors) equals the committed value, and so does the number of
/// named runs (regression pins, identical on every supported target).
///
/// Verifies: NUM-043, NUM-006
#[test]
fn rng_word_runs_match_reproducibility_digest() {
    let mut h = Hasher::new();
    hash_words(&mut h);
    check("RNG-WORDS-REPRO-DIGEST", h);
}

/// The SHA-256 digest of the f64 runs of digest set RNG (uniforms on all intervals and normal
/// variates, from words and streams, edge and error cases) equals the committed value, and so does
/// the number of named runs.
///
/// Verifies: NUM-043, NUM-006
#[test]
fn f64_rng_runs_match_reproducibility_digest() {
    let mut h = Hasher::new();
    hash_backend::<f64>(&mut h);
    check("RNG-F64-REPRO-DIGEST", h);
}

/// The SHA-256 digest of the double-double runs of digest set RNG equals the committed value, and
/// so does the number of named runs.
///
/// Verifies: NUM-043, NUM-006
#[test]
fn dd_rng_runs_match_reproducibility_digest() {
    let mut h = Hasher::new();
    hash_backend::<DoubleDouble>(&mut h);
    check("RNG-DD-REPRO-DIGEST", h);
}

/// The decimal conversion of the digest is right on values whose decimal form is known by
/// construction.
#[test]
fn digest_decimal_conversion() {
    assert_eq!(decimal(&[0, 0]), "0");
    assert_eq!(decimal(&[1, 0]), (u32::from(u8::MAX) + 1).to_string());
    assert_eq!(decimal(&[u8::MAX; 8]), u64::MAX.to_string());
}

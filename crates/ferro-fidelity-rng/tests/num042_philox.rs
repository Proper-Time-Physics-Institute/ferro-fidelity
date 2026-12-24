// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The generator, the keys and the streams against `tests/vectors/rng.toml` (ROADMAP 9.3): the
//! Philox4x64 known answers (Random123), the long-stream digests (equal to NumPy 2.2.6's Philox),
//! the SplitMix64 reference outputs, both key forms, and the stream behaviour rows.

#![allow(
    clippy::doc_markdown,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{
    big_value, count, counter_key, hex_numbers, ids, int_after, msw_first, seeded, text, trim,
};
use ferro_fidelity_rng::{Key, Stream, philox4x64_10, philox4x64_rounds, splitmix64_s};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

/// `counter + n` modulo `2^256`, independently of the crate (as one 256-bit integer).
fn add(c: [u64; 4], n: u64) -> [u64; 4] {
    let mut out = c;
    let mut carry = u128::from(n);
    for w in &mut out {
        let v = u128::from(*w) + carry;
        *w = v as u64;
        carry = v >> 64;
    }
    out
}

/// Philox4x64-7 and -10 known answers of Random123's `tests/kat_vectors` (rows
/// RNG-PHILOX4X64-R{7,10}-KAT-L*).
///
/// Verifies: NUM-042
#[test]
fn philox_reproduces_the_known_answers() {
    let rows = ids("RNG-PHILOX4X64-");
    assert_eq!(rows.len(), 6, "six known answers");
    for id in rows {
        let q = text(&id, "quantity");
        let (c, k) = counter_key(&q);
        let rounds = u32::try_from(int_after(&q, "Philox4x64-")).unwrap();
        let out = philox4x64_rounds(c, k, rounds);
        assert_eq!(msw_first(&out), trim(big_value(&id)), "{id}");
        if rounds == 10 {
            assert_eq!(philox4x64_10(c, k), out, "{id}: philox4x64_10");
        }
    }
}

/// The SHA-256 of long streams, equal to an independent implementation (rows
/// RNG-PHILOX-STREAM-*-SHA256).
///
/// Verifies: NUM-042, NUM-043
#[test]
fn streams_match_their_digests() {
    let rows = ids("RNG-PHILOX-STREAM-");
    assert_eq!(rows.len(), 7, "seven stream digests");
    for id in rows {
        let q = text(&id, "quantity");
        let (c, k) = counter_key(&q);
        let blocks = int_after(
            &q,
            "words (little-endian u64, block order, four words per block) of",
        );
        let mut s = Stream::new(Key::new(k[0], k[1]), c);
        let mut h = Sha256::new();
        let mut buf = vec![0_u64; 1 << 12];
        let mut left = blocks * 4;
        while left > 0 {
            let n = usize::try_from(left.min(1 << 12)).unwrap();
            s.fill_u64(&mut buf[..n]);
            for w in &buf[..n] {
                h.update(w.to_le_bytes());
            }
            left -= n as u64;
        }
        let d = h.finalize();
        let be: Vec<u64> = d
            .chunks_exact(8)
            .map(|c| u64::from_be_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(msw_first(&be), trim(big_value(&id)), "{id}");
        assert_eq!(s.position(), blocks * 4, "{id}: position");
    }
}

/// The SplitMix64 reference outputs (rows RNG-SPLITMIX-*).
///
/// Verifies: NUM-042, API-011
#[test]
fn splitmix_matches_the_reference() {
    let rows = ids("RNG-SPLITMIX-");
    assert_eq!(rows.len(), 20, "ten states, two outputs each");
    for id in rows {
        let q = text(&id, "quantity");
        let arg = hex_numbers(&q[q.find("which is S(").unwrap()..])[0];
        assert_eq!(trim(vec![splitmix64_s(arg)]), trim(big_value(&id)), "{id}");
    }
}

/// `Key::from_seed` (rows RNG-KEY-FROM-SEED-*), `Key::new` and the shared key space.
///
/// Verifies: API-011
#[test]
fn key_forms_hold() {
    let rows = ids("RNG-KEY-FROM-SEED-");
    let mut pairs = Vec::new();
    for id in rows.iter().filter(|i| !i.ends_with("MISMATCHES")) {
        let q = text(id, "quantity");
        let h = hex_numbers(&q);
        let (seed, stream) = (h[0], h[1]);
        pairs.push((seed, stream));
        let k = Key::from_seed(seed, stream).words();
        assert_eq!(msw_first(&k), trim(big_value(id)), "{id}");
    }
    assert_eq!(pairs.len(), 5);
    let w = seeded("rng:vectors:keys", 2 << 12);
    let sampled: Vec<(u64, u64)> = w.chunks_exact(2).map(|c| (c[0], c[1])).collect();
    let shared = pairs
        .iter()
        .chain(&sampled)
        .filter(|(s, t)| Key::new(splitmix64_s(*s), splitmix64_s(*t)) != Key::from_seed(*s, *t))
        .count() as u64;
    assert_eq!(shared, count("RNG-KEY-FORMS-SHARED-SPACE-MISMATCHES"));
    let mut seen: HashMap<[u64; 2], (u64, u64)> = HashMap::new();
    let mut collisions = 0_u64;
    for &(s, t) in &sampled {
        for p in [(s, t), (t, s), (s, s)] {
            let k = Key::from_seed(p.0, p.1).words();
            if let Some(prev) = seen.insert(k, p) {
                if prev != p {
                    collisions += 1;
                }
            }
        }
    }
    assert_eq!(collisions, count("RNG-KEY-FROM-SEED-DISTINCT-MISMATCHES"));
    let mut bad = 0_u64;
    for id in ids("RNG-PHILOX-STREAM-")
        .iter()
        .chain(&ids("RNG-PHILOX4X64-"))
    {
        let (_, k) = counter_key(&text(id, "quantity"));
        if Key::new(k[0], k[1]).words() != k {
            bad += 1;
        }
    }
    assert_eq!(bad, count("RNG-KEY-NEW-MISMATCHES"));
}

/// The cases of the stream digest rows: (counter, key).
fn stream_cases() -> Vec<([u64; 4], [u64; 2])> {
    ids("RNG-PHILOX-STREAM-")
        .iter()
        .map(|id| counter_key(&text(id, "quantity")))
        .collect()
}

/// Counter carry across the words (row RNG-COUNTER-CARRY-MISMATCHES).
///
/// Verifies: NUM-043, API-011
#[test]
fn counter_carries_across_words() {
    let mut bad = 0_u64;
    for id in ["CARRY-1", "CARRY-2", "CARRY-3"] {
        let id = format!("RNG-PHILOX-STREAM-{id}-SHA256");
        let q = text(&id, "quantity");
        let (c, k) = counter_key(&q);
        let blocks = int_after(
            &q,
            "words (little-endian u64, block order, four words per block) of",
        );
        let mut s = Stream::new(Key::new(k[0], k[1]), c);
        for i in 0..blocks {
            let want = philox4x64_10(add(c, i), k);
            for w in want {
                if s.next_u64() != w {
                    bad += 1;
                }
            }
        }
    }
    assert_eq!(bad, count("RNG-COUNTER-CARRY-MISMATCHES"));
}

/// The wrap at `2^256` (row RNG-COUNTER-WRAP-MISMATCHES).
///
/// Verifies: NUM-043, API-011
#[test]
fn counter_wraps_without_panic() {
    let q = text("RNG-COUNTER-WRAP-MISMATCHES", "quantity");
    let blocks = int_after(&q, "stepped by");
    let c = [u64::MAX; 4];
    let (_, k) = counter_key(&text("RNG-PHILOX-STREAM-WRAP-SHA256", "quantity"));
    let mut s = Stream::new(Key::new(k[0], k[1]), c);
    let mut bad = 0_u64;
    for i in 0..blocks {
        for w in philox4x64_10(add(c, i), k) {
            if s.next_u64() != w {
                bad += 1;
            }
        }
    }
    assert_eq!(add(c, 1), [0; 4], "block 1 at counter 0");
    assert_eq!(bad, count("RNG-COUNTER-WRAP-MISMATCHES"));
}

/// `Stream::at` equals stepping (row RNG-STREAM-AT-MISMATCHES).
///
/// Verifies: API-011
#[test]
fn stream_at_equals_stepping() {
    let q = text("RNG-STREAM-AT-MISMATCHES", "quantity");
    let set = &q[q.find("w in {").unwrap() + 6..q.find('}').unwrap()];
    let ws: Vec<u64> = set
        .split(',')
        .map(|t| {
            let t = t.trim();
            if let Some(rest) = t.strip_prefix("2^20 + ") {
                (1 << 20) + rest.parse::<u64>().unwrap()
            } else {
                t.parse().unwrap()
            }
        })
        .collect();
    assert_eq!(ws.len(), 8);
    let mut bad = 0_u64;
    for (c, k) in stream_cases() {
        let key = Key::new(k[0], k[1]);
        for &w in &ws {
            let mut a = Stream::at(key, c, w);
            let mut b = Stream::new(key, c);
            for _ in 0..w {
                b.next_u64();
            }
            let pa: Vec<u64> = (0..16).map(|_| a.next_u64()).collect();
            let pb: Vec<u64> = (0..16).map(|_| b.next_u64()).collect();
            if pa != pb || a.position() != b.position() || a.position() != w + 16 {
                bad += 1;
            }
        }
    }
    assert_eq!(bad, count("RNG-STREAM-AT-MISMATCHES"));
}

/// Independent streams of one key and counter agree; `fill_u64` equals `next_u64` (row
/// RNG-STREAM-REPEAT-MISMATCHES).
///
/// Verifies: NUM-043, API-011
#[test]
fn streams_repeat() {
    let (c, k) = stream_cases()[2];
    let key = Key::new(k[0], k[1]);
    let mut a = Stream::new(key, c);
    let mut b = Stream::new(key, c);
    let mut fill = vec![0_u64; 1 << 12];
    b.fill_u64(&mut fill);
    let bad = fill.iter().filter(|w| a.next_u64() != **w).count() as u64;
    assert_eq!(bad, count("RNG-STREAM-REPEAT-MISMATCHES"));
    assert_eq!(a, b, "the same state after the same number of words");
}

/// Stream equality is the logical state (key, next word, position), not the cached block:
/// `Stream::at(key, counter, w)` equals `Stream::new(key, counter)` after `w` words, at block
/// boundaries too, and streams of different keys, next words or positions differ.
///
/// Verifies: API-011
#[test]
fn stream_equality_ignores_the_block_cache() {
    for (c, k) in stream_cases() {
        let key = Key::new(k[0], k[1]);
        let mut stepped = Stream::new(key, c);
        for w in 0..9 {
            assert_eq!(Stream::at(key, c, w), stepped, "w = {w}");
            stepped.next_u64();
        }
        assert_ne!(
            Stream::at(key, c, 4),
            Stream::at(key, c, 5),
            "different next word"
        );
        let other = Key::new(k[0] ^ 1, k[1]);
        assert_ne!(
            Stream::at(key, c, 4),
            Stream::at(other, c, 4),
            "different key"
        );
        let later = add(c, 1);
        assert_ne!(
            Stream::at(key, c, 4),
            Stream::at(key, later, 4),
            "different next word"
        );
        // The same key and next word (block `counter + 1`, index 0), different positions (4 and
        // 0): the position term alone tells them apart.
        assert_ne!(
            Stream::at(key, c, 4),
            Stream::new(key, later),
            "different position"
        );
    }
}

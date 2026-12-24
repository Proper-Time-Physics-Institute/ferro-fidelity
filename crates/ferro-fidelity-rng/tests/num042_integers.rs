// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Unbiased integers in a range against `tests/vectors/rng.toml` and
//! `tests/vectors/golden/rng_integers.csv` (ROADMAP 9.3): Lemire 2019 Algorithm 5 thresholds, the
//! draws of the table and the empty range.

#![allow(
    clippy::doc_markdown,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{big_value, check_pin, count, data_rows, hex_numbers, ids, text, trim};
use ferro_fidelity_rng::{Key, RngError, Stream, below, lemire_threshold};

/// The rejection thresholds `t = 2^64 mod s` (rows RNG-LEMIRE-THRESHOLD-*).
///
/// Verifies: NUM-042
#[test]
fn thresholds_hold() {
    let rows = ids("RNG-LEMIRE-THRESHOLD-");
    assert_eq!(rows.len(), 10, "ten sizes");
    for id in rows {
        let q = text(&id, "quantity");
        let s = hex_numbers(&q[q.find("for s = ").unwrap()..])[0];
        assert_eq!(
            trim(vec![lemire_threshold(s).unwrap()]),
            trim(big_value(&id)),
            "{id}"
        );
    }
}

/// The stream of the integer table's header line `# stream: …, key <k0> <k1>, counter <c0> …`.
fn table_stream(text: &str) -> Stream {
    let line = text.lines().find(|l| l.starts_with("# stream:")).unwrap();
    let hex = |tag: &str| -> Vec<u64> {
        let rest = &line[line.find(tag).unwrap() + tag.len()..];
        rest.split([' ', ','])
            .filter(|t| !t.is_empty())
            .take_while(|t| t.chars().all(|c| c.is_ascii_hexdigit()))
            .map(|t| u64::from_str_radix(t, 16).unwrap())
            .collect()
    };
    let k = hex("key ");
    let c = hex("counter ");
    Stream::new(Key::new(k[0], k[1]), [c[0], c[1], c[2], c[3]])
}

/// A hex table field.
fn hex(s: &str) -> u64 {
    u64::from_str_radix(s, 16).unwrap()
}

/// Every draw of the table: value and stream position after the draw (row
/// RNG-INTEGERS-TABLE-MISMATCHES).
///
/// Verifies: NUM-042, API-011
#[test]
fn integer_table_holds() {
    let t = check_pin("rng_integers.csv", "RNG-GOLDEN-INTEGER-ROWS");
    let rows = data_rows(&t);
    let mut sizes: Vec<u64> = rows.iter().map(|r| hex(&r[0])).collect();
    sizes.dedup();
    assert_eq!(sizes.len(), 10, "ten sizes");
    let mut bad = 0_u64;
    for s in sizes {
        let mut st = table_stream(&t);
        for r in rows.iter().filter(|r| hex(&r[0]) == s) {
            let v = below(&mut st, s).unwrap();
            if v != hex(&r[2]) || st.position() != r[3].parse::<u64>().unwrap() {
                bad += 1;
            }
            if v >= s {
                bad += 1;
            }
        }
    }
    assert_eq!(bad, count("RNG-INTEGERS-TABLE-MISMATCHES"));
}

/// `below(stream, 0)` is an error and leaves the stream unchanged (row
/// RNG-INTEGERS-EMPTY-RANGE-MISMATCHES).
///
/// Verifies: API-011
#[test]
fn empty_range_is_an_error_without_a_state_change() {
    let t = check_pin("rng_integers.csv", "RNG-GOLDEN-INTEGER-ROWS");
    let mut bad = 0_u64;
    for pos in [0, 1, 3, 4, (1_u64 << 20) + 3] {
        let base = table_stream(&t);
        let mut st = Stream::at(base.key(), [0; 4], pos);
        let mut twin = st.clone();
        if below(&mut st, 0) != Err(RngError::EmptyRange) {
            bad += 1;
        }
        if st.position() != twin.position() || st.next_u64() != twin.next_u64() {
            bad += 1;
        }
    }
    assert_eq!(bad, count("RNG-INTEGERS-EMPTY-RANGE-MISMATCHES"));
}

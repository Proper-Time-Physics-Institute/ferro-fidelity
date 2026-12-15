// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-006 (with NUM-027, NUM-028 and NUM-029): the reproducibility digest of
//! ferro-fidelity-fixed, digest set FIXED (ADR-0007, the follow-up after the crate). Every
//! operation of the crate is run on one fixed, deterministic grid; every result is hashed with
//! SHA-256, and the digest is compared with the value committed in
//! `tests/vectors/reproducibility-digest.toml` (vector `FIXED-REPRO-DIGEST`, stored as the digest
//! read as a big-endian unsigned decimal integer, so that the ratchet compares it exactly and any
//! change takes the golden-change route, TST-003). Digest sets are frozen once pinned (NUM-006
//! notes): an operation or format added later gets a new set with its own new vector.
//!
//! **Grid.** For each format of [`FORMATS`], in that order: the edge values (`MIN`, `MIN + 1`,
//! `-1`, `ZERO`, `EPSILON`, `2·EPSILON`, `MAX - 1`, `MAX`, raw integers where the format has them)
//! paired with each other, then [`DRAWN`] pairs of raw integers drawn by SplitMix64 (seed
//! [`SEED`]) and wrapped into the format.
//!
//! **Runs per pair `(x, y)`**, hashed in this order: `checked`, `saturating` and `wrapping` add,
//! sub and neg (of `x`); then, for each rounding mode of [`MODES`]: the three forms of mul, checked
//! and saturating div, `round_to_int(x)`, `to_f64(x)`, the exact product `x·y` (sign, magnitude,
//! fractional bits, its `to_f64` and its three requantizations to each target of [`TARGETS`]), the
//! three requantizations of `x` to each target, checked and saturating `from_f64` of a drawn
//! binary64 bit pattern, of `to_f64(x)` and of its two binary64 neighbours, and the round trip
//! `from_f64(to_f64(x))` (checked and saturating), which covers the rounding of the formats wider
//! than 53 bits and not only their bits. Then, once per format and mode, `from_f64` of the special
//! values (NaN, ±∞, ±0, the smallest subnormal, ±`f64::MAX`).
//!
//! **Bytes hashed**: each run's name (UTF-8: the format, the operation and, where it applies, the
//! mode and the target, so that a reordering of [`FORMATS`], [`MODES`] or [`TARGETS`] changes the
//! digest visibly); each raw integer as an `i128`, each `u32` and `u128` little-endian; an
//! `Option` as a tag byte (0 none, 1 some) followed by the value when there is one; a boolean as
//! one byte; each binary64 result as its bits, little-endian, with every NaN hashed as one
//! canonical NaN.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    reason = "test code: a failed check is a test failure"
)]

mod common;

use common::reference::{next_down, next_up};
use common::vectors::{Bound, vector};
use ferro_fidelity_fixed::{Fixed, FixedPoint, Rounding, UFixed, WideProduct};
use sha2::{Digest, Sha256};

/// The formats of digest set FIXED, in hashing order. Frozen once pinned.
const FORMATS: [&str; 15] = [
    "Fixed<1,0>",
    "Fixed<1,7>",
    "Fixed<1,15>",
    "Fixed<16,16>",
    "Fixed<1,31>",
    "Fixed<32,32>",
    "Fixed<2,62>",
    "Fixed<1,63>",
    "Fixed<64,0>",
    "UFixed<0,1>",
    "UFixed<0,8>",
    "UFixed<0,16>",
    "UFixed<32,32>",
    "UFixed<0,64>",
    "UFixed<64,0>",
];

/// The targets of every requantization, in hashing order. Frozen once pinned.
const TARGETS: [&str; 6] = [
    "Fixed<1,15>",
    "Fixed<32,32>",
    "Fixed<64,0>",
    "Fixed<1,63>",
    "UFixed<0,16>",
    "UFixed<64,0>",
];

/// The rounding modes, in hashing order. Frozen once pinned.
const MODES: [(&str, Rounding); 4] = [
    ("Floor", Rounding::Floor),
    ("TowardZero", Rounding::TowardZero),
    ("HalfEven", Rounding::HalfEven),
    ("HalfAwayFromZero", Rounding::HalfAwayFromZero),
];

/// The SplitMix64 seed of the grid.
const SEED: u64 = 11; // lint: allow-literal(the seed of digest set FIXED)

/// Drawn pairs per format.
const DRAWN: usize = 256; // lint: allow-literal(the drawn pairs per format of digest set FIXED)

/// Steele, Lea & Flood 2014 (SplitMix64), as in the other digest tests of the workspace.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15); // lint: allow-literal(SplitMix64 increment, Steele et al. 2014)
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9); // lint: allow-literal(SplitMix64 mixer, Steele et al. 2014)
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb); // lint: allow-literal(SplitMix64 mixer, Steele et al. 2014)
        z ^ (z >> 31)
    }
}

struct Hasher {
    sha: Sha256,
    runs: u64,
}

impl Hasher {
    fn name(&mut self, name: &str) {
        self.runs += 1;
        self.sha.update(name.as_bytes());
    }
    fn raw(&mut self, r: i128) {
        self.sha.update(r.to_le_bytes());
    }
    fn opt(&mut self, r: Option<i128>) {
        match r {
            None => self.sha.update([0]),
            Some(v) => {
                self.sha.update([1]);
                self.raw(v);
            }
        }
    }
    fn f64(&mut self, x: f64) {
        let bits = if x.is_nan() {
            f64::NAN.to_bits()
        } else {
            x.to_bits()
        };
        self.sha.update(bits.to_le_bytes());
    }
    fn product(&mut self, p: &WideProduct) {
        self.sha.update([u8::from(p.is_negative())]);
        self.sha.update(p.magnitude().to_le_bytes());
        self.sha.update(p.frac_bits().to_le_bytes());
    }
}

/// Run `$f::<T>($args)` for the format named `$name`.
macro_rules! dispatch {
    ($name:expr, $f:ident, $($args:expr),*) => {
        match $name {
            "Fixed<1,0>" => $f::<Fixed<1, 0>>($($args),*),
            "Fixed<1,7>" => $f::<Fixed<1, 7>>($($args),*),
            "Fixed<1,15>" => $f::<Fixed<1, 15>>($($args),*),
            "Fixed<16,16>" => $f::<Fixed<16, 16>>($($args),*),
            "Fixed<1,31>" => $f::<Fixed<1, 31>>($($args),*),
            "Fixed<32,32>" => $f::<Fixed<32, 32>>($($args),*),
            "Fixed<2,62>" => $f::<Fixed<2, 62>>($($args),*),
            "Fixed<1,63>" => $f::<Fixed<1, 63>>($($args),*),
            "Fixed<64,0>" => $f::<Fixed<64, 0>>($($args),*),
            "UFixed<0,1>" => $f::<UFixed<0, 1>>($($args),*),
            "UFixed<0,8>" => $f::<UFixed<0, 8>>($($args),*),
            "UFixed<0,16>" => $f::<UFixed<0, 16>>($($args),*),
            "UFixed<32,32>" => $f::<UFixed<32, 32>>($($args),*),
            "UFixed<0,64>" => $f::<UFixed<0, 64>>($($args),*),
            "UFixed<64,0>" => $f::<UFixed<64, 0>>($($args),*),
            other => panic!("no format {other}"),
        }
    };
}

/// The three requantizations of `x` to target `D`.
fn requantize_value<D: FixedPoint, S: FixedPoint>(h: &mut Hasher, x: S, m: Rounding) {
    h.opt(x.checked_requantize::<D>(m).map(FixedPoint::to_raw));
    h.raw(x.saturating_requantize::<D>(m).to_raw());
    h.raw(x.wrapping_requantize::<D>(m).to_raw());
}

/// The three requantizations of an exact product to target `D`.
fn requantize_product<D: FixedPoint>(h: &mut Hasher, p: &WideProduct, m: Rounding) {
    h.opt(p.checked_requantize::<D>(m).map(FixedPoint::to_raw));
    h.raw(p.saturating_requantize::<D>(m).to_raw());
    h.raw(p.wrapping_requantize::<D>(m).to_raw());
}

/// Checked and saturating `from_f64` of `v` in `T`.
fn from_f64<T: FixedPoint>(h: &mut Hasher, v: f64, m: Rounding) {
    h.opt(T::checked_from_f64(v, m).map(FixedPoint::to_raw));
    h.raw(T::saturating_from_f64(v, m).to_raw());
}

/// Every run of one pair `(x, y)` of format `T` named `fmt`.
fn hash_pair<T: FixedPoint>(h: &mut Hasher, fmt: &str, x: T, y: T, bits: u64) {
    h.name(&format!("{fmt} add sub neg"));
    h.opt(x.checked_add(y).map(FixedPoint::to_raw));
    h.raw(x.saturating_add(y).to_raw());
    h.raw(x.wrapping_add(y).to_raw());
    h.opt(x.checked_sub(y).map(FixedPoint::to_raw));
    h.raw(x.saturating_sub(y).to_raw());
    h.raw(x.wrapping_sub(y).to_raw());
    h.opt(x.checked_neg().map(FixedPoint::to_raw));
    h.raw(x.saturating_neg().to_raw());
    h.raw(x.wrapping_neg().to_raw());
    for (mode, m) in MODES {
        h.name(&format!("{fmt} {mode} mul div round to_f64"));
        h.opt(x.checked_mul(y, m).map(FixedPoint::to_raw));
        h.raw(x.saturating_mul(y, m).to_raw());
        h.raw(x.wrapping_mul(y, m).to_raw());
        h.opt(x.checked_div(y, m).map(FixedPoint::to_raw));
        h.raw(x.saturating_div(y, m).to_raw());
        h.raw(x.round_to_int(m));
        let xf = x.to_f64(m);
        h.f64(xf);
        h.name(&format!("{fmt} {mode} widening_mul"));
        let p = x.widening_mul(y);
        h.product(&p);
        h.f64(p.to_f64(m));
        for target in TARGETS {
            h.name(&format!("{fmt} {mode} product requantize {target}"));
            dispatch!(target, requantize_product, h, &p, m);
        }
        for target in TARGETS {
            h.name(&format!("{fmt} {mode} requantize {target}"));
            match target {
                "Fixed<1,15>" => requantize_value::<Fixed<1, 15>, T>(h, x, m),
                "Fixed<32,32>" => requantize_value::<Fixed<32, 32>, T>(h, x, m),
                "Fixed<64,0>" => requantize_value::<Fixed<64, 0>, T>(h, x, m),
                "Fixed<1,63>" => requantize_value::<Fixed<1, 63>, T>(h, x, m),
                "UFixed<0,16>" => requantize_value::<UFixed<0, 16>, T>(h, x, m),
                "UFixed<64,0>" => requantize_value::<UFixed<64, 0>, T>(h, x, m),
                other => panic!("no target {other}"),
            }
        }
        h.name(&format!("{fmt} {mode} from_f64"));
        for v in [f64::from_bits(bits), xf, next_up(xf), next_down(xf)] {
            from_f64::<T>(h, v, m);
        }
        h.name(&format!("{fmt} {mode} round trip"));
        from_f64::<T>(h, xf, m);
    }
}

/// Every run of format `T` named `fmt`.
fn hash_format<T: FixedPoint>(h: &mut Hasher, fmt: &str, rng: &mut SplitMix64) {
    let at = |r: i128| T::from_raw(r);
    let (lo, hi) = (T::MIN.to_raw(), T::MAX.to_raw());
    let eps = T::EPSILON.to_raw();
    let edges: Vec<T> = [lo, lo + 1, -1, 0, eps, 2 * eps, hi - 1, hi]
        .into_iter()
        .filter_map(at)
        .collect();
    for &x in &edges {
        for &y in &edges {
            let bits = rng.next();
            hash_pair(h, fmt, x, y, bits);
        }
    }
    for _ in 0..DRAWN {
        let x = T::wrapping_from_raw(i128::from(rng.next()));
        let y = T::wrapping_from_raw(i128::from(rng.next()));
        let bits = rng.next();
        hash_pair(h, fmt, x, y, bits);
    }
    let smallest = f64::from_bits(1);
    for (mode, m) in MODES {
        h.name(&format!("{fmt} {mode} from_f64 specials"));
        for v in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
            smallest,
            -smallest,
            f64::MAX,
            -f64::MAX,
        ] {
            from_f64::<T>(h, v, m);
        }
    }
}

/// The digest as a big-endian unsigned decimal integer.
fn decimal(bytes: &[u8]) -> String {
    let mut n = bytes.to_vec();
    let mut digits = Vec::new();
    while n.iter().any(|&b| b != 0) {
        let mut rem = 0_u32;
        for b in &mut n {
            let cur = rem * 256 + u32::from(*b); // lint: allow-literal(the byte base)
            *b = u8::try_from(cur / 10).unwrap(); // lint: allow-literal(the decimal base)
            rem = cur % 10; // lint: allow-literal(the decimal base)
        }
        digits.push(char::from_digit(rem, 10).unwrap()); // lint: allow-literal(the decimal base)
    }
    if digits.is_empty() {
        digits.push('0');
    }
    digits.iter().rev().collect()
}

/// The SHA-256 digest of every run of digest set FIXED (every operation of the crate on the fixed
/// grid) equals the committed value (a regression pin, identical on every supported target), and
/// the number of named runs equals `FIXED-REPRO-DIGEST-RUNS`.
///
/// Verifies: NUM-006, NUM-027, NUM-028, NUM-029
#[test]
fn fixed_runs_match_reproducibility_digest() {
    let mut h = Hasher {
        sha: Sha256::new(),
        runs: 0,
    };
    let mut rng = SplitMix64(SEED);
    for fmt in FORMATS {
        dispatch!(fmt, hash_format, &mut h, fmt, &mut rng);
    }
    let runs = h.runs;
    let got = decimal(&h.sha.finalize());
    let id = "FIXED-REPRO-DIGEST";
    let v = vector(id);
    let expected = v["value"]
        .as_str()
        .expect("digest value is a decimal string");
    println!(
        "{id}: {runs} runs, digest {got} (expected {})",
        expected.trim()
    );
    Bound::load("FIXED-REPRO-DIGEST-RUNS").check_count(runs);
    assert_eq!(got, expected.trim(), "{id}: reproducibility digest changed");
}

/// The decimal conversion of the digest is right on values whose decimal form is known by
/// construction.
#[test]
fn digest_decimal_conversion() {
    assert_eq!(decimal(&[0, 0]), "0");
    assert_eq!(decimal(&[1, 0]), (u32::from(u8::MAX) + 1).to_string());
    assert_eq!(decimal(&[u8::MAX; 8]), u64::MAX.to_string());
}

/// One digest format's constants, written out by hand: (name, INT_BITS, FRAC_BITS, WIDTH, SIGNED,
/// MIN raw, MAX raw, EPSILON raw). Independent of the kernel: none is derived from WIDTH or a
/// shift.
type Constants = (&'static str, u32, u32, u32, bool, i128, i128, i128);

#[rustfmt::skip]
const HAND_CONSTANTS: [Constants; 15] = [
    ("Fixed<1,0>", 1, 0, 1, true, -1, 0, 0), // lint: allow-literal(hand-written format constants)
    ("Fixed<1,7>", 1, 7, 8, true, -128, 127, 1), // lint: allow-literal(hand-written format constants)
    ("Fixed<1,15>", 1, 15, 16, true, -32_768, 32_767, 1), // lint: allow-literal(hand-written format constants)
    ("Fixed<16,16>", 16, 16, 32, true, -2_147_483_648, 2_147_483_647, 1), // lint: allow-literal(hand-written format constants)
    ("Fixed<1,31>", 1, 31, 32, true, -2_147_483_648, 2_147_483_647, 1), // lint: allow-literal(hand-written format constants)
    ("Fixed<32,32>", 32, 32, 64, true, -9_223_372_036_854_775_808, 9_223_372_036_854_775_807, 1), // lint: allow-literal(hand-written format constants)
    ("Fixed<2,62>", 2, 62, 64, true, -9_223_372_036_854_775_808, 9_223_372_036_854_775_807, 1), // lint: allow-literal(hand-written format constants)
    ("Fixed<1,63>", 1, 63, 64, true, -9_223_372_036_854_775_808, 9_223_372_036_854_775_807, 1), // lint: allow-literal(hand-written format constants)
    ("Fixed<64,0>", 64, 0, 64, true, -9_223_372_036_854_775_808, 9_223_372_036_854_775_807, 1), // lint: allow-literal(hand-written format constants)
    ("UFixed<0,1>", 0, 1, 1, false, 0, 1, 1), // lint: allow-literal(hand-written format constants)
    ("UFixed<0,8>", 0, 8, 8, false, 0, 255, 1), // lint: allow-literal(hand-written format constants)
    ("UFixed<0,16>", 0, 16, 16, false, 0, 65_535, 1), // lint: allow-literal(hand-written format constants)
    ("UFixed<32,32>", 32, 32, 64, false, 0, 18_446_744_073_709_551_615, 1), // lint: allow-literal(hand-written format constants)
    ("UFixed<0,64>", 0, 64, 64, false, 0, 18_446_744_073_709_551_615, 1), // lint: allow-literal(hand-written format constants)
    ("UFixed<64,0>", 64, 0, 64, false, 0, 18_446_744_073_709_551_615, 1), // lint: allow-literal(hand-written format constants)
];

fn constants_of<T: FixedPoint>() -> (u32, u32, u32, bool, i128, i128, i128) {
    (
        T::INT_BITS,
        T::FRAC_BITS,
        T::WIDTH,
        T::SIGNED,
        T::MIN.to_raw(),
        T::MAX.to_raw(),
        T::EPSILON.to_raw(),
    )
}

/// Every digest format's constants (INT_BITS, FRAC_BITS, WIDTH, SIGNED and the raw MIN, MAX and
/// EPSILON) equal the values written out by hand: the signed formats span `-2^(W-1) ..=
/// 2^(W-1) - 1`, the unsigned ones `0 ..= 2^W - 1`, and EPSILON is one raw step except in
/// `Fixed<1,0>`, which holds only -1 and 0.
///
/// Verifies: API-006, NUM-027
#[test]
fn digest_formats_have_the_hand_written_constants() {
    let names: Vec<&str> = HAND_CONSTANTS.iter().map(|c| c.0).collect();
    assert_eq!(
        names, FORMATS,
        "the table covers exactly the digest formats, in order"
    );
    for (name, i, f, w, signed, min, max, eps) in HAND_CONSTANTS {
        let got = dispatch!(name, constants_of,);
        assert_eq!(got, (i, f, w, signed, min, max, eps), "{name}");
    }
}

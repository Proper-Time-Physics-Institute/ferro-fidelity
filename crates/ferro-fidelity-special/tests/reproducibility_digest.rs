// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-006: the reproducibility digest of ferro-fidelity-special. Every f64 and double-double
//! function of the crate is evaluated on one fixed grid of inputs, the output bits are hashed with
//! SHA-256, and each digest is compared with the value committed in
//! `tests/vectors/reproducibility-digest.toml` (stored as the digest read as a big-endian unsigned
//! decimal integer, so that the ratchet compares it exactly and any change takes the
//! golden-change route, TST-003).
//!
//! Digest set CARLSON (vectors `SPECIAL-F64-REPRO-DIGEST-CARLSON`,
//! `SPECIAL-DD-REPRO-DIGEST-CARLSON`) holds R_F, R_C, R_D and R_J (ROADMAP sub-step 4.6, first
//! half). Digest set LEGENDRE (vectors `SPECIAL-F64-REPRO-DIGEST-LEGENDRE`,
//! `SPECIAL-DD-REPRO-DIGEST-LEGENDRE`) holds K, E(k), F, E(φ, k) and Π (sub-step 4.6, second
//! half), on its own grid (seed 5). Digest set ERF (vectors `SPECIAL-F64-REPRO-DIGEST-ERF`,
//! `SPECIAL-DD-REPRO-DIGEST-ERF`) holds erf, erfc, Φ and Φ⁻¹ (sub-step 4.7), on its own grid
//! (seed 6). Digest set GAMMA (vectors `SPECIAL-F64-REPRO-DIGEST-GAMMA`,
//! `SPECIAL-DD-REPRO-DIGEST-GAMMA`) holds ln |Γ| with the sign of Γ and Γ (sub-step 4.8), on its
//! own grid (seed 7). Digest sets are frozen once pinned (NUM-006 notes): a function added later gets a new
//! set with its own new vectors, so a pin changes only when an output it covers changes.
//!
//! The grid follows `ferro-fidelity-real`'s digest test: `SplitMix64` (Steele, Lea & Flood 2014,
//! "Fast splittable pseudorandom number generators", OOPSLA, doi:10.1145/2660193.2660195) from a
//! fixed seed, so it does not depend on any dependency's version: special values, raw 64-bit
//! patterns (every exponent, subnormals, infinities, NaNs, negative numbers), uniform values in
//! [−1, 1) and in [−2¹⁰, 2¹⁰). The arguments of each call are consecutive grid values, once as
//! drawn (mostly outside the domain: negative, NaN, infinite) and once as absolute values (mostly
//! inside the mathematical domain). NaN results are hashed as one canonical NaN.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    reason = "test file: a failed unwrap is a test failure; R_F etc. are mathematical names"
)]

mod common;

use ferro_fidelity_special::{
    DoubleDouble, Real, Special, ellipe, ellipeinc, ellipf, ellipk, ellippi, erf, erfc, gamma,
    ln_gamma, ln_gamma_signed, norm_cdf, norm_inv, rc, rd, rf, rj,
};
use sha2::{Digest, Sha256};

/// Inputs drawn per family (raw bits, unit interval, moderate range).
const PER_FAMILY: usize = 64;
/// Seed of the grid of digest set CARLSON.
const SEED: u64 = 4;
/// Seed of the grid of digest set LEGENDRE.
const SEED_LEGENDRE: u64 = 5;
/// Seed of the grid of digest set ERF.
const SEED_ERF: u64 = 6;
/// Seed of the grid of digest set GAMMA.
const SEED_GAMMA: u64 = 7;
/// Scale of the extra Γ inputs of digest set GAMMA (`x · 200`, from the grid's `[−1, 1)` and
/// moderate values, so that both sides of the switch points ±20 and the overflow near 171.6 occur).
const GAMMA_SCALE: f64 = 200.0; // lint: allow-literal(digest grid scale, not a reference value)
/// Offsets of the near-integer Γ inputs of digest set GAMMA, `x/2⁸` (`|x| < 1`).
const NEAR_INTEGER_STEP: f64 = 1.0 / 256.0; // lint: allow-literal(digest grid offset 2^-8, not a reference value)
/// Exponents of the Φ⁻¹ tail inputs of digest set ERF (`q = 2^−e (1 + u)`, inside the domain
/// `q ≥ 2⁻⁸⁹⁰`).
const TAIL_EXP_MIN: i32 = 3;
const TAIL_EXP_MAX: i32 = 885;
const TAIL_EXP_STEP: usize = 7;

/// `SplitMix64`, the generator of the input grid (constants from Steele, Lea & Flood 2014).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15); // lint: allow-literal(SplitMix64 increment, Steele et al. 2014)
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9); // lint: allow-literal(SplitMix64 mixer, Steele et al. 2014)
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb); // lint: allow-literal(SplitMix64 mixer, Steele et al. 2014)
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1) with 52 random fraction bits.
    fn unit(&mut self) -> f64 {
        f64::from_bits(1.0_f64.to_bits() | (self.next() >> 12)) - 1.0
    }

    /// Uniform in [−1, 1).
    fn signed_unit(&mut self) -> f64 {
        2.0f64.mul_add(self.unit(), -1.0)
    }
}

/// Special values every function sees.
fn specials() -> Vec<f64> {
    use core::f64::consts::{E, PI};
    vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        2.0,
        PI,
        E,
        f64::EPSILON,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ]
}

/// The binary64 grid: specials, raw bit patterns, [−1, 1) and [−2¹⁰, 2¹⁰).
fn grid(rng: &mut SplitMix64) -> Vec<f64> {
    let moderate = f64::from(1_u32 << 10);
    let mut xs = specials();
    xs.extend((0..PER_FAMILY).map(|_| f64::from_bits(rng.next())));
    xs.extend((0..PER_FAMILY).map(|_| rng.signed_unit()));
    xs.extend((0..PER_FAMILY).map(|_| rng.signed_unit() * moderate));
    xs
}

/// Hashes output words, NaNs canonicalised, and counts them.
struct Hasher {
    sha: Sha256,
    words: usize,
}

impl Hasher {
    fn section(&mut self, name: &str) {
        self.sha.update(name.as_bytes());
    }

    fn real<R: Real>(&mut self, x: R) {
        let (hi, lo) = x.to_parts();
        for w in [hi, lo] {
            let bits = if w.is_nan() {
                f64::NAN.to_bits()
            } else {
                w.to_bits()
            };
            self.sha.update(bits.to_le_bytes());
            self.words += 1;
        }
    }
}

/// Digest set CARLSON: R_F, R_C, R_D, R_J on argument tuples of consecutive grid values, as drawn
/// and as absolute values. `lo_scale` sets the trailing word of the inputs (`0` for f64, `ε/2`
/// for double-double). Frozen once pinned.
fn hash_carlson<R: Special>(h: &mut Hasher, lo_scale: f64) {
    let mut rng = SplitMix64(SEED);
    let xs = grid(&mut rng);
    let a: Vec<R> = xs
        .iter()
        .map(|&x| {
            let t = rng.signed_unit();
            if x.is_finite() {
                R::from_parts(x, x * t * lo_scale)
            } else {
                R::from_f64(x)
            }
        })
        .collect();
    let n = a.len();
    let at = |i: usize| a[i % n];
    for (name, map) in [("drawn", (|x| x) as fn(R) -> R), ("abs", R::abs)] {
        h.section(name);
        h.section("rf");
        for i in 0..n {
            h.real(rf(map(at(i)), map(at(i + 1)), map(at(i + 2))));
        }
        h.section("rc");
        for i in 0..n {
            h.real(rc(map(at(i)), map(at(i + 1))));
        }
        h.section("rd");
        for i in 0..n {
            h.real(rd(map(at(i)), map(at(i + 1)), map(at(i + 2))));
        }
        h.section("rj");
        for i in 0..n {
            h.real(rj(
                map(at(i)),
                map(at(i + 1)),
                map(at(i + 2)),
                map(at(i + 3)),
            ));
        }
    }
}

/// The arguments of a digest set: the grid of `seed` with trailing words `x · t · lo_scale`.
fn grid_args<R: Real>(seed: u64, lo_scale: f64) -> Vec<R> {
    let mut rng = SplitMix64(seed);
    let xs = grid(&mut rng);
    xs.iter()
        .map(|&x| {
            let t = rng.signed_unit();
            if x.is_finite() {
                R::from_parts(x, x * t * lo_scale)
            } else {
                R::from_f64(x)
            }
        })
        .collect()
}

/// Digest set LEGENDRE: K, E(k), F, E(φ, k), Π on argument tuples of consecutive grid values,
/// as drawn and as absolute values (for Π also with the characteristic negated, so that both
/// signs of α² inside the domain occur). Frozen once pinned.
fn hash_legendre<R: Special>(h: &mut Hasher, lo_scale: f64) {
    let a: Vec<R> = grid_args(SEED_LEGENDRE, lo_scale);
    let n = a.len();
    let at = |i: usize| a[i % n];
    for (name, map) in [("drawn", (|x| x) as fn(R) -> R), ("abs", R::abs)] {
        h.section(name);
        h.section("ellipk");
        for i in 0..n {
            h.real(ellipk(map(at(i))));
        }
        h.section("ellipe");
        for i in 0..n {
            h.real(ellipe(map(at(i))));
        }
        h.section("ellipf");
        for i in 0..n {
            h.real(ellipf(map(at(i)), map(at(i + 1))));
        }
        h.section("ellipeinc");
        for i in 0..n {
            h.real(ellipeinc(map(at(i)), map(at(i + 1))));
        }
        h.section("ellippi");
        for i in 0..n {
            let (phi, a2, k) = (map(at(i)), map(at(i + 1)), map(at(i + 2)));
            h.real(ellippi(phi, a2, k));
            h.real(ellippi(phi, -a2, k));
        }
    }
}

/// Digest set ERF: erf, erfc, Φ and Φ⁻¹ on the grid values, as drawn and as absolute values; Φ⁻¹
/// also on `|x|/(1 + |x|)`, which maps the grid into `[0, 1]`, and on probabilities in both tails
/// down to `2⁻⁸⁸⁵`. Frozen once pinned.
fn hash_erf<R: Special>(h: &mut Hasher, lo_scale: f64) {
    let a: Vec<R> = grid_args(SEED_ERF, lo_scale);
    for (name, map) in [("drawn", (|x| x) as fn(R) -> R), ("abs", R::abs)] {
        h.section(name);
        h.section("erf");
        for &x in &a {
            h.real(erf(map(x)));
        }
        h.section("erfc");
        for &x in &a {
            h.real(erfc(map(x)));
        }
        h.section("norm_cdf");
        for &x in &a {
            h.real(norm_cdf(map(x)));
        }
        h.section("norm_inv");
        for &x in &a {
            h.real(norm_inv(map(x)));
        }
    }
    h.section("norm_inv_unit");
    for &x in &a {
        let m = x.abs();
        h.real(norm_inv(m / (R::ONE + m)));
    }
    // Both tails of Φ⁻¹ through the binary64 seed (whose ln and sqrt must not depend on the
    // feature set): q = 2^−e (1 + u), e = 3, 10, …, 885, as p = q and p = 1 − q.
    h.section("norm_inv_tails");
    let mut rng = SplitMix64(SEED_ERF);
    for e in (TAIL_EXP_MIN..=TAIL_EXP_MAX).step_by(TAIL_EXP_STEP) {
        let q = R::from_f64(f64::from_bits(
            (u64::try_from(f64::MAX_EXP - 1 - e).unwrap() << 52) | (rng.next() >> 12), // lint: allow-literal(binary64 fraction width)
        ));
        h.real(norm_inv(q));
        h.real(norm_inv(R::ONE - q));
    }
}

/// Digest set GAMMA: ln |Γ| (with the sign of Γ, from `ln_gamma_signed`), ln |Γ| (from
/// `ln_gamma`) and Γ on the grid values, as drawn and as absolute values, and on the grid values
/// times 200; also on `n + x/2⁸` near the integers `n` of `[−30, 30]`. Frozen once pinned.
fn hash_gamma<R: Special>(h: &mut Hasher, lo_scale: f64) {
    let a: Vec<R> = grid_args(SEED_GAMMA, lo_scale);
    let scale = R::from_f64(GAMMA_SCALE);
    for (name, map) in [("drawn", (|x| x) as fn(R) -> R), ("abs", R::abs)] {
        h.section(name);
        for &x in &a {
            let x = map(x);
            for v in [x, x * scale] {
                let (l, s) = ln_gamma_signed(v);
                h.real(l);
                h.real(s);
                h.real(ln_gamma(v));
                h.real(gamma(v));
            }
        }
    }
    h.section("near_integers");
    let mut rng = SplitMix64(SEED_GAMMA);
    for n in -30..=30 {
        let x = R::from_i32(n) + R::from_f64(rng.signed_unit()).scale(NEAR_INTEGER_STEP);
        h.real(ln_gamma(x));
        h.real(gamma(x));
    }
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

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").unwrap();
        s
    })
}

/// Compute a digest and compare it with vector `id`.
fn check_digest(id: &str, feed: impl FnOnce(&mut Hasher)) {
    let mut h = Hasher {
        sha: Sha256::new(),
        words: 0,
    };
    feed(&mut h);
    let words = h.words;
    let bytes = h.sha.finalize();
    let got = decimal(&bytes);
    let v = common::vector(id);
    let expected = v["value"]
        .as_str()
        .expect("digest value is a decimal string");
    println!(
        "{id}: {words} output words, SHA-256 {} = {got} (expected {})",
        hex(&bytes),
        expected.trim()
    );
    assert_eq!(got, expected.trim(), "{id}: reproducibility digest changed");
}

/// The SHA-256 digest of the f64 Carlson integrals on the fixed grid equals the committed value
/// (a regression pin, identical on every supported target).
///
/// Verifies: NUM-006, NUM-007
#[test]
fn f64_carlson_outputs_match_reproducibility_digest() {
    check_digest("SPECIAL-F64-REPRO-DIGEST-CARLSON", |h| {
        hash_carlson::<f64>(h, 0.0);
    });
}

/// The SHA-256 digest of the double-double Carlson integrals on the fixed grid equals the
/// committed value (a regression pin, identical on every supported target).
///
/// Verifies: NUM-006, NUM-007
#[test]
fn dd_carlson_outputs_match_reproducibility_digest() {
    check_digest("SPECIAL-DD-REPRO-DIGEST-CARLSON", |h| {
        hash_carlson::<DoubleDouble>(h, f64::EPSILON / 2.0);
    });
}

/// The SHA-256 digest of the f64 Legendre integrals on the fixed grid equals the committed value
/// (a regression pin, identical on every supported target).
///
/// Verifies: NUM-006, NUM-008
#[test]
fn f64_legendre_outputs_match_reproducibility_digest() {
    check_digest("SPECIAL-F64-REPRO-DIGEST-LEGENDRE", |h| {
        hash_legendre::<f64>(h, 0.0);
    });
}

/// The SHA-256 digest of the double-double Legendre integrals on the fixed grid equals the
/// committed value (a regression pin, identical on every supported target).
///
/// Verifies: NUM-006, NUM-008
#[test]
fn dd_legendre_outputs_match_reproducibility_digest() {
    check_digest("SPECIAL-DD-REPRO-DIGEST-LEGENDRE", |h| {
        hash_legendre::<DoubleDouble>(h, f64::EPSILON / 2.0);
    });
}

/// The SHA-256 digest of the f64 erf, erfc, Φ and Φ⁻¹ on the fixed grid equals the committed
/// value (a regression pin, identical on every supported target).
///
/// Verifies: NUM-006, NUM-009, NUM-010
#[test]
fn f64_erf_outputs_match_reproducibility_digest() {
    check_digest("SPECIAL-F64-REPRO-DIGEST-ERF", |h| {
        hash_erf::<f64>(h, 0.0);
    });
}

/// The SHA-256 digest of the double-double erf, erfc, Φ and Φ⁻¹ on the fixed grid equals the
/// committed value (a regression pin, identical on every supported target).
///
/// Verifies: NUM-006, NUM-009, NUM-010
#[test]
fn dd_erf_outputs_match_reproducibility_digest() {
    check_digest("SPECIAL-DD-REPRO-DIGEST-ERF", |h| {
        hash_erf::<DoubleDouble>(h, f64::EPSILON / 2.0);
    });
}

/// The SHA-256 digest of the f64 ln |Γ| and Γ on the fixed grid equals the committed value (a
/// regression pin, identical on every supported target).
///
/// Verifies: NUM-006, NUM-011
#[test]
fn f64_gamma_outputs_match_reproducibility_digest() {
    check_digest("SPECIAL-F64-REPRO-DIGEST-GAMMA", |h| {
        hash_gamma::<f64>(h, 0.0);
    });
}

/// The SHA-256 digest of the double-double ln |Γ| and Γ on the fixed grid equals the committed
/// value (a regression pin, identical on every supported target).
///
/// Verifies: NUM-006, NUM-011
#[test]
fn dd_gamma_outputs_match_reproducibility_digest() {
    check_digest("SPECIAL-DD-REPRO-DIGEST-GAMMA", |h| {
        hash_gamma::<DoubleDouble>(h, f64::EPSILON / 2.0);
    });
}

/// The decimal conversion of the digest is right on values whose decimal form is known by
/// construction.
#[test]
fn digest_decimal_conversion() {
    assert_eq!(decimal(&[0, 0]), "0");
    assert_eq!(decimal(&[1, 0]), (u32::from(u8::MAX) + 1).to_string());
    assert_eq!(decimal(&[u8::MAX; 8]), u64::MAX.to_string());
}

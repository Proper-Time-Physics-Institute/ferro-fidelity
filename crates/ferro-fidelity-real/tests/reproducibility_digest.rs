// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-006: the reproducibility digest. Every f64 and double-double function of
//! `ferro-fidelity-real` is evaluated on one fixed grid of inputs, the output bits are hashed with
//! SHA-256, and each digest is compared with the value committed in
//! `tests/vectors/reproducibility-digest.toml` (one f64 and one double-double vector per digest
//! set, below, stored as the digest read as a big-endian unsigned decimal integer so
//! that the ratchet compares it exactly and any change takes the golden-change route, TST-003).
//!
//! The same source run on any supported target (IEEE binary64 without excess precision) must
//! produce the same digest: the elementary functions come from the pinned `libm` crate (NUM-004),
//! never from the platform, and `max`/`min` order signed zeros explicitly (`f64::max` would
//! leave `(+0, −0)` to the platform). One thing IEEE 754 itself leaves to the platform is not
//! hashed as raw bits: a NaN result is hashed as one canonical NaN (the payload and sign of a NaN
//! produced by an invalid operation differ between architectures).
//!
//! Digest sets are frozen. Set v1 (vectors `REAL-F64-REPRO-DIGEST`, `REAL-DD-REPRO-DIGEST`) hashes
//! exactly the functions that existed at commit dfdf135; set ELEM2 (`REAL-*-REPRO-DIGEST-ELEM2`)
//! hashes the twelve functions of ROADMAP sub-steps 4.2 to 4.4. A function added later is never
//! appended to an existing set: it gets a new set with its own new vectors (same grid, same
//! hashing), pinned as a new regression pin, so existing pins change only when an output they
//! cover changes (a golden change, TST-003).
//!
//! The grid is produced by `SplitMix64` (Steele, Lea & Flood 2014, "Fast splittable pseudorandom
//! number generators", OOPSLA, doi:10.1145/2660193.2660195) from a fixed seed, so it does not
//! depend on the version of any dependency: raw 64-bit patterns (every exponent, subnormals,
//! infinities and NaNs), uniform values in [−1, 1) and in [−2¹⁰, 2¹⁰), and a list of special
//! values.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    reason = "test file: a failed unwrap is a test failure with a clear message"
)]

mod common;

use ferro_fidelity_real::{DoubleDouble, Neumaier, Real, eft};
use sha2::{Digest, Sha256};

/// Inputs drawn per family (raw bits, unit interval, moderate range).
const PER_FAMILY: usize = 64;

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

    /// A small integer exponent in [−30, 30].
    fn small_int(&mut self) -> i32 {
        i32::try_from(self.next() % 61).unwrap() - 30
    }
}

/// Special values every function sees.
fn specials() -> Vec<f64> {
    use core::f64::consts::{E, FRAC_PI_2, LN_2, PI};
    vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        2.0,
        PI,
        -PI,
        FRAC_PI_2,
        E,
        LN_2,
        f64::EPSILON,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ]
}

/// The binary64 input grid: specials, raw bit patterns, [−1, 1) and [−2¹⁰, 2¹⁰).
fn grid(rng: &mut SplitMix64) -> Vec<f64> {
    let moderate = f64::from(1_u32 << 10);
    let mut xs = specials();
    xs.extend((0..PER_FAMILY).map(|_| f64::from_bits(rng.next())));
    xs.extend((0..PER_FAMILY).map(|_| rng.signed_unit()));
    xs.extend((0..PER_FAMILY).map(|_| rng.signed_unit() * moderate));
    xs
}

/// A named unary and a named binary operation of a backend.
type Unary<R> = (&'static str, fn(R) -> R);
type Binary<R> = (&'static str, fn(R, R) -> R);

/// Hashes output words, NaNs canonicalised, and counts them.
struct Hasher {
    sha: Sha256,
    words: usize,
}

impl Hasher {
    fn section(&mut self, name: &str) {
        self.sha.update(name.as_bytes());
    }

    fn word(&mut self, x: f64) {
        let bits = if x.is_nan() {
            f64::NAN.to_bits()
        } else {
            x.to_bits()
        };
        self.sha.update(bits.to_le_bytes());
        self.words += 1;
    }

    fn real<R: Real>(&mut self, x: R) {
        let (hi, lo) = x.to_parts();
        self.word(hi);
        self.word(lo);
    }

    fn flag(&mut self, b: bool) {
        self.sha.update([u8::from(b)]);
    }
}

/// The inputs of a backend on the grid: unary arguments `a`, the binary64 grid `ys` behind the
/// second arguments, integer exponents, and argument pairs.
struct Inputs<R> {
    a: Vec<R>,
    ys: Vec<f64>,
    ints: Vec<i32>,
    pairs: Vec<(R, R)>,
}

/// Builds the inputs from `SplitMix64(0)`. `lo_scale` sets the trailing word of the inputs (`0`
/// for f64; `ε/2` for double-double, so the trailing word is a random fraction of half an ulp of
/// the leading one). Every digest set uses these inputs, so they never change.
fn inputs<R: Real>(lo_scale: f64) -> Inputs<R> {
    let mut rng = SplitMix64(0);
    let xs = grid(&mut rng);
    let ys = grid(&mut rng);
    let lift = |x: f64, t: f64| {
        if x.is_finite() {
            R::from_parts(x, x * t * lo_scale)
        } else {
            R::from_f64(x)
        }
    };
    let a: Vec<R> = xs.iter().map(|&x| lift(x, rng.signed_unit())).collect();
    let b: Vec<R> = ys.iter().map(|&y| lift(y, rng.signed_unit())).collect();
    let ints: Vec<i32> = (0..a.len()).map(|_| rng.small_int()).collect();
    // Pairs: the two grids zipped, then every pair of special values.
    let sp: Vec<R> = specials().into_iter().map(R::from_f64).collect();
    let mut pairs: Vec<(R, R)> = a.iter().copied().zip(b.iter().copied()).collect();
    pairs.extend(sp.iter().flat_map(|&p| sp.iter().map(move |&q| (p, q))));
    Inputs { a, ys, ints, pairs }
}

/// Digest set v1, frozen at dfdf135 (vectors `REAL-F64-REPRO-DIGEST`, `REAL-DD-REPRO-DIGEST`):
/// feeds the `Real` operations that existed at that commit into `h`, in that order. Never add a
/// function here; a new function gets a new digest set (see the module documentation).
fn hash_real<R: Real>(h: &mut Hasher, lo_scale: f64) {
    let Inputs { a, ys, ints, pairs } = inputs::<R>(lo_scale);

    let unary: [Unary<R>; 14] = [
        ("neg", |x| -x),
        ("recip", R::recip),
        ("abs", R::abs),
        ("sqrt", R::sqrt),
        ("floor", R::floor),
        ("round", R::round),
        ("sin", R::sin),
        ("cos", R::cos),
        ("asin", R::asin),
        ("acos", R::acos),
        ("exp", R::exp),
        ("exp_m1", R::exp_m1),
        ("ln", R::ln),
        ("ln_1p", R::ln_1p),
    ];
    for (name, f) in unary {
        h.section(name);
        for &x in &a {
            h.real(f(x));
        }
    }
    h.section("sin_cos");
    for &x in &a {
        let (s, c) = x.sin_cos();
        h.real(s);
        h.real(c);
    }
    h.section("predicates");
    for &x in &a {
        h.flag(x.is_finite());
        h.flag(x.is_nan());
    }
    h.section("to_f64");
    for &x in &a {
        h.word(x.to_f64());
    }
    h.section("powi");
    for (&x, &n) in a.iter().zip(&ints) {
        h.real(x.powi(n));
    }
    h.section("scale");
    for (&x, &y) in a.iter().zip(&ys) {
        h.real(x.scale(y));
    }

    let binary: [Binary<R>; 9] = [
        ("add", |x, y| x + y),
        ("sub", |x, y| x - y),
        ("mul", |x, y| x * y),
        ("div", |x, y| x / y),
        ("hypot", R::hypot),
        ("atan2", R::atan2),
        ("powf", R::powf),
        ("rem_euclid", |x, y| x.rem_euclid(y.abs())),
        ("mul_add", |x, y| x.mul_add(y, x)),
    ];
    for (name, f) in binary {
        h.section(name);
        for &(x, y) in &pairs {
            h.real(f(x, y));
        }
    }
    h.section("max_min_cmp");
    for &(x, y) in &pairs {
        h.real(x.max(y));
        h.real(x.min(y));
        h.sha.update([match x.total_cmp(&y) {
            core::cmp::Ordering::Less => b'<',
            core::cmp::Ordering::Equal => b'=',
            core::cmp::Ordering::Greater => b'>',
        }]);
    }
    h.section("neumaier");
    let finite: Vec<R> = a.iter().copied().filter(|x| x.is_finite()).collect();
    h.real(Neumaier::sum(&finite));
    h.section("from_i32");
    for &n in &ints {
        h.real(R::from_i32(n));
    }
}

/// Digest set ELEM2 (vectors `REAL-F64-REPRO-DIGEST-ELEM2`, `REAL-DD-REPRO-DIGEST-ELEM2`): the
/// twelve functions added by ROADMAP sub-steps 4.2 to 4.4, on the same inputs as set v1, in this
/// order. Frozen once pinned, like set v1.
fn hash_elem2<R: Real>(h: &mut Hasher, lo_scale: f64) {
    let a = inputs::<R>(lo_scale).a;
    let unary: [Unary<R>; 12] = [
        ("tan", R::tan),
        ("atan", R::atan),
        ("sinh", R::sinh),
        ("cosh", R::cosh),
        ("tanh", R::tanh),
        ("asinh", R::asinh),
        ("acosh", R::acosh),
        ("atanh", R::atanh),
        ("cbrt", R::cbrt),
        ("exp2", R::exp2),
        ("log2", R::log2),
        ("log10", R::log10),
    ];
    for (name, f) in unary {
        h.section(name);
        for &x in &a {
            h.real(f(x));
        }
    }
}

/// Feeds the binary64-only functions (error-free transformations) on the grid into `h`.
fn hash_f64_extras(h: &mut Hasher) {
    let mut rng = SplitMix64(1);
    let xs = grid(&mut rng);
    let ys = grid(&mut rng);
    for (name, f) in [
        ("two_sum", eft::two_sum as fn(f64, f64) -> (f64, f64)),
        ("two_prod", eft::two_prod),
    ] {
        h.section(name);
        for (&x, &y) in xs.iter().zip(&ys) {
            let (s, e) = f(x, y);
            h.word(s);
            h.word(e);
        }
    }
    h.section("fast_two_sum");
    for (&x, &y) in xs.iter().zip(&ys) {
        let (big, small) = if x.abs() >= y.abs() { (x, y) } else { (y, x) };
        let (s, e) = eft::fast_two_sum(big, small);
        h.word(s);
        h.word(e);
    }
}

/// Feeds the double-double-only functions on the grid into `h`.
fn hash_dd_extras(h: &mut Hasher) {
    let mut rng = SplitMix64(2);
    let xs = grid(&mut rng);
    h.section("ldexp");
    for &x in &xs {
        let d = DoubleDouble::from_parts(x, x * rng.signed_unit() * f64::EPSILON);
        let n = rng.small_int();
        h.real(d.ldexp(n));
        h.word(d.hi());
        h.word(d.lo());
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

/// The SHA-256 digest of every f64 function of the crate on the fixed grid equals the committed
/// value (a regression pin, identical on every supported target).
///
/// Verifies: NUM-006, NUM-004
#[test]
fn f64_outputs_match_reproducibility_digest() {
    check_digest("REAL-F64-REPRO-DIGEST", |h| {
        hash_real::<f64>(h, 0.0);
        hash_f64_extras(h);
    });
}

/// The SHA-256 digest of every double-double function of the crate on the fixed grid equals the
/// committed value (a regression pin, identical on every supported target).
///
/// Verifies: NUM-006
#[test]
fn dd_outputs_match_reproducibility_digest() {
    check_digest("REAL-DD-REPRO-DIGEST", |h| {
        hash_real::<DoubleDouble>(h, f64::EPSILON / 2.0);
        hash_dd_extras(h);
    });
}

/// The SHA-256 digest of the f64 functions of digest set ELEM2 (sub-steps 4.2 to 4.4) on the
/// fixed grid equals the committed value (a regression pin, identical on every supported target).
///
/// Verifies: NUM-006, NUM-004
#[test]
fn f64_elem2_outputs_match_reproducibility_digest() {
    check_digest("REAL-F64-REPRO-DIGEST-ELEM2", |h| hash_elem2::<f64>(h, 0.0));
}

/// The SHA-256 digest of the double-double functions of digest set ELEM2 (sub-steps 4.2 to 4.4)
/// on the fixed grid equals the committed value (a regression pin, identical on every supported
/// target).
///
/// Verifies: NUM-006, NUM-005
#[test]
fn dd_elem2_outputs_match_reproducibility_digest() {
    check_digest("REAL-DD-REPRO-DIGEST-ELEM2", |h| {
        hash_elem2::<DoubleDouble>(h, f64::EPSILON / 2.0);
    });
}

/// The decimal conversion of the digest is right on values whose decimal form is known by
/// construction (powers of 256 and their predecessors).
#[test]
fn digest_decimal_conversion() {
    assert_eq!(decimal(&[0, 0]), "0");
    assert_eq!(decimal(&[1, 0]), (u32::from(u8::MAX) + 1).to_string());
    assert_eq!(decimal(&[u8::MAX; 4]), u32::MAX.to_string());
    assert_eq!(decimal(&[u8::MAX; 8]), u64::MAX.to_string());
}

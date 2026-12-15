// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-039 (with NUM-006): the reproducibility digest of ferro-fidelity-oracle, digest set ORACLE
//! (ADR-0014). Every measure and every sweep is run on one fixed, deterministic grid; every
//! result is hashed with SHA-256, and the digest is compared with the value committed in
//! `tests/vectors/reproducibility-digest.toml` (vector `ORACLE-REPRO-DIGEST`, the digest read as a
//! big-endian unsigned decimal integer), and the number of named runs with
//! `ORACLE-REPRO-DIGEST-RUNS`. Digest sets are frozen once pinned (NUM-006 notes).
//!
//! **Runs**, hashed in this order:
//! 1. `f64 product` and `f64 quotient` for each of [`DRAWN`] pairs `(a, b)` drawn by SplitMix64
//!    (seed [`SEED`]) as binary64 bit patterns (any finite value, subnormals included) and after
//!    them the pairs of [`edges`]: the computed `a·b` (or `a/b`) against the exact product (or the
//!    384-bit quotient), measured by `ulps_binade`, `signed_ulps_binade` and `ulps_spacing`;
//! 2. `dd product` and `dd quotient` for the same pairs as double-doubles: `rel_u2` and
//!    `signed_rel_u2`;
//! 3. `Q15 product` in each rounding mode for [`DRAWN`] drawn Q15 pairs: `signed_lsb_error`
//!    (numerator and denominator) and `lsb_error_f64` of the saturating product;
//! 4. the sweeps: `sweep_f64` of `x·x/3` on drawn inputs in both f64 measures, `sweep_dd` of
//!    `x·x + x`, `sweep_fixed_unary` of the Q15 quotient by 0.75 (exhaustive), `sweep_fixed_binary`
//!    of the Q7 product (exhaustive), of the U0.8 quotient (exhaustive, a zero divisor undefined),
//!    and of the `Fixed<32, 32>` product on drawn pairs; each report's fields.
//!
//! **Bytes hashed**: each run's name (UTF-8); each binary64 result as its bits, little-endian,
//! with every NaN hashed as one canonical NaN; each integer little-endian (`i128` raws and
//! rational parts, `u64` counts); an `Option` as a tag byte (0 none, 1 some) and the value.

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

use astro_float::{BigFloat, RoundingMode};
use common::pow2;
use common::vectors::{Bound, vector};
use ferro_fidelity_fixed::{Fixed, FixedPoint, Rounding, UFixed};
use ferro_fidelity_oracle::{
    F64Measure, FixedInputs, PRECISION, Rational, Report, SplitMix64, draws_f64, exact_f64,
    lsb_error_f64, rel_u2, signed_lsb_error, signed_rel_u2, signed_ulps_binade, sweep_dd,
    sweep_f64, sweep_fixed_binary, sweep_fixed_unary, ulps_binade, ulps_spacing,
};
use ferro_fidelity_real::{DoubleDouble, Real};
use sha2::{Digest, Sha256};

/// The SplitMix64 seed of the grid.
const SEED: u64 = 39; // lint: allow-literal(the seed of digest set ORACLE, after NUM-039)
/// Drawn pairs per group.
const DRAWN: usize = 128; // lint: allow-literal(the drawn pairs per group of digest set ORACLE)
const RM: RoundingMode = RoundingMode::ToEven;

type Q15 = Fixed<1, 15>;
type Q7 = Fixed<1, 7>;
type U8 = UFixed<0, 8>;
type Q32 = Fixed<32, 32>;

struct Hasher {
    sha: Sha256,
    runs: u64,
}

impl Hasher {
    fn name(&mut self, name: &str) {
        self.runs += 1;
        self.sha.update(name.as_bytes());
    }
    fn f64(&mut self, x: f64) {
        let bits = if x.is_nan() {
            f64::NAN.to_bits()
        } else {
            x.to_bits()
        };
        self.sha.update(bits.to_le_bytes());
    }
    fn int(&mut self, v: i128) {
        self.sha.update(v.to_le_bytes());
    }
    fn count(&mut self, v: u64) {
        self.sha.update(v.to_le_bytes());
    }
    fn rational(&mut self, r: &Rational) {
        match r.to_i128_parts() {
            None => self.sha.update([0]),
            Some((n, d)) => {
                self.sha.update([1]);
                self.int(n);
                self.int(d);
            }
        }
    }
    fn report<I: Copy>(&mut self, r: &Report<I>, input: impl Fn(&mut Self, I)) {
        self.f64(r.max);
        match r.worst {
            None => self.sha.update([0]),
            Some(i) => {
                self.sha.update([1]);
                input(self, i);
            }
        }
        self.count(r.count);
        self.count(r.nan_count);
    }
}

/// Hand-picked pairs: subnormal, overflowing and cancelling products and quotients, and the
/// special values.
fn edges() -> Vec<(f64, f64)> {
    let tiny = pow2(-1074); // lint: allow-literal(the smallest subnormal)
    vec![
        (tiny, 0.5),
        (tiny, 3.0),
        (f64::MIN_POSITIVE, 0.75), // lint: allow-literal(0.75 = 3 · 2^-2, the divisor of the sweep)
        (f64::MAX, 2.0),
        (f64::MAX, f64::MAX),
        (1.0 + f64::EPSILON, 1.0 - f64::EPSILON / 2.0),
        (3.0, 7.0),
        (0.0, 1.0),
        (1.0, 0.0),
        (f64::NAN, 1.0),
        (f64::INFINITY, 2.0),
        (-0.0, f64::NEG_INFINITY),
    ]
}

fn drawn_pairs(g: &mut SplitMix64) -> Vec<(f64, f64)> {
    let mut pairs: Vec<(f64, f64)> = (0..DRAWN)
        .map(|_| (f64::from_bits(g.next_u64()), f64::from_bits(g.next_u64())))
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .collect();
    pairs.extend(edges());
    pairs
}

fn f64_runs(h: &mut Hasher, pairs: &[(f64, f64)]) {
    for &(a, b) in pairs {
        let (ea, eb) = (exact_f64(a), exact_f64(b));
        let cases: [(&str, f64, BigFloat); 2] = [
            ("f64 product", a * b, ea.mul(&eb, PRECISION, RM)),
            ("f64 quotient", a / b, ea.div(&eb, PRECISION, RM)),
        ];
        for (name, c, t) in &cases {
            h.name(name);
            h.f64(ulps_binade(*c, t));
            h.f64(signed_ulps_binade(*c, t));
            h.f64(ulps_spacing(*c, t));
        }
    }
}

fn dd_runs(h: &mut Hasher, pairs: &[(f64, f64)]) {
    for &(a, b) in pairs {
        let (da, db) = (DoubleDouble::from_f64(a), DoubleDouble::from_f64(b));
        let (ea, eb) = (exact_f64(a), exact_f64(b));
        let cases: [(&str, DoubleDouble, BigFloat); 2] = [
            ("dd product", da * db, ea.mul(&eb, PRECISION, RM)),
            ("dd quotient", da / db, ea.div(&eb, PRECISION, RM)),
        ];
        for (name, c, t) in &cases {
            h.name(name);
            h.f64(rel_u2(*c, t));
            h.f64(signed_rel_u2(*c, t));
        }
    }
}

fn mode_name(m: Rounding) -> &'static str {
    match m {
        Rounding::Floor => "Floor",
        Rounding::TowardZero => "TowardZero",
        Rounding::HalfEven => "HalfEven",
        _ => "HalfAwayFromZero",
    }
}

fn lsb_runs(h: &mut Hasher, g: &mut SplitMix64) {
    for _ in 0..DRAWN {
        let x = Q15::wrapping_from_raw(i128::from(g.next_u64()));
        let y = Q15::wrapping_from_raw(i128::from(g.next_u64()));
        let exact = Rational::dyadic(x.to_raw() * y.to_raw(), -30).unwrap(); // lint: allow-literal(2 · 15 fractional bits)
        for mode in Rounding::ALL {
            let c = x.saturating_mul(y, mode);
            h.name(&format!("Q15 product {}", mode_name(mode)));
            h.int(x.to_raw());
            h.int(y.to_raw());
            h.rational(&signed_lsb_error(c, &exact));
            h.f64(lsb_error_f64(c, &exact));
        }
    }
}

fn fixed_reports<I: Copy>(
    h: &mut Hasher,
    name: &str,
    reports: &[Report<I>; 4],
    input: impl Fn(&mut Hasher, I) + Copy,
) {
    for (r, mode) in reports.iter().zip(Rounding::ALL) {
        h.name(&format!("{name} {}", mode_name(mode)));
        h.report(r, input);
    }
}

fn sweep_runs(h: &mut Hasher) {
    let inputs = draws_f64(SEED, DRAWN, -4.0, 4.0);
    let f = |x: f64| x * x / 3.0;
    let exact = |x: f64| {
        let b = exact_f64(x);
        b.mul(&b, PRECISION, RM).div(&exact_f64(3.0), PRECISION, RM)
    };
    for (name, m) in [
        ("sweep_f64 ulps_binade", F64Measure::UlpsBinade),
        ("sweep_f64 ulps_spacing", F64Measure::UlpsSpacing),
    ] {
        h.name(name);
        h.report(&sweep_f64(&inputs, m, f, exact), Hasher::f64);
    }
    let dd_inputs: Vec<DoubleDouble> = inputs.iter().map(|&x| DoubleDouble::from_f64(x)).collect();
    let dd_exact = |x: DoubleDouble| {
        let b = exact_f64(x.to_parts().0);
        b.mul(&b, PRECISION, RM).add(&b, PRECISION, RM)
    };
    h.name("sweep_dd x*x+x");
    let r = sweep_dd(&dd_inputs, |x| x * x + x, dd_exact);
    h.report(&r, |h, x: DoubleDouble| {
        let (a, b) = x.to_parts();
        h.f64(a);
        h.f64(b);
    });

    let three_quarters = Q15::from_raw(3 << 13).unwrap(); // 0.75
    let r = sweep_fixed_unary(
        FixedInputs::Exhaustive,
        |x: Q15, m| x.saturating_div(three_quarters, m),
        |x| Rational::new(x.to_raw() * 4, 3 << 15),
    )
    .unwrap();
    fixed_reports(h, "sweep_fixed_unary Q15 / 0.75", &r, |h, x: Q15| {
        h.int(x.to_raw());
    });

    let pair = |h: &mut Hasher, (x, y): (Q7, Q7)| {
        h.int(x.to_raw());
        h.int(y.to_raw());
    };
    let r = sweep_fixed_binary(
        FixedInputs::Exhaustive,
        |x: Q7, y, m| x.saturating_mul(y, m),
        |x, y| Rational::dyadic(x.to_raw() * y.to_raw(), -14), // lint: allow-literal(2 · 7 fractional bits)
    )
    .unwrap();
    fixed_reports(h, "sweep_fixed_binary Q7 product", &r, pair);

    let r = sweep_fixed_binary(
        FixedInputs::Exhaustive,
        |x: U8, y, m| x.saturating_div(y, m),
        |x, y| {
            (y.to_raw() != 0)
                .then(|| Rational::new(x.to_raw(), y.to_raw()))
                .flatten()
        },
    )
    .unwrap();
    fixed_reports(
        h,
        "sweep_fixed_binary U0.8 quotient",
        &r,
        |h, (x, y): (U8, U8)| {
            h.int(x.to_raw());
            h.int(y.to_raw());
        },
    );

    let r = sweep_fixed_binary(
        FixedInputs::Draws {
            seed: SEED,
            count: DRAWN,
        },
        |x: Q32, y, m| x.saturating_mul(y, m),
        |x, y| Rational::dyadic(x.to_raw() * y.to_raw(), -64), // lint: allow-literal(2 · 32 fractional bits)
    )
    .unwrap();
    fixed_reports(
        h,
        "sweep_fixed_binary Fixed<32,32> product",
        &r,
        |h, (x, y): (Q32, Q32)| {
            h.int(x.to_raw());
            h.int(y.to_raw());
        },
    );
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

/// The decimal conversion of the digest is right on values whose decimal form is known by
/// construction.
#[test]
fn digest_decimal_conversion() {
    assert_eq!(decimal(&[0, 0]), "0");
    assert_eq!(decimal(&[1, 0]), (u32::from(u8::MAX) + 1).to_string());
    assert_eq!(decimal(&[u8::MAX; 8]), u64::MAX.to_string());
}

/// The SHA-256 digest of every run of digest set ORACLE equals the committed value (a regression
/// pin, identical on every supported target), and the number of named runs equals
/// `ORACLE-REPRO-DIGEST-RUNS`.
///
/// Verifies: NUM-039, NUM-006
#[test]
fn oracle_runs_match_reproducibility_digest() {
    let mut h = Hasher {
        sha: Sha256::new(),
        runs: 0,
    };
    let mut g = SplitMix64::new(SEED);
    let pairs = drawn_pairs(&mut g);
    f64_runs(&mut h, &pairs);
    dd_runs(&mut h, &pairs);
    lsb_runs(&mut h, &mut g);
    sweep_runs(&mut h);
    let runs = h.runs;
    let got = decimal(&h.sha.finalize());
    let id = "ORACLE-REPRO-DIGEST";
    let expected = vector(id)["value"]
        .as_str()
        .expect("digest value is a decimal string")
        .trim()
        .to_owned();
    println!("{id}: {runs} runs, digest {got} (expected {expected})");
    Bound::load("ORACLE-REPRO-DIGEST-RUNS").check_count(runs);
    assert_eq!(got, expected, "{id}: reproducibility digest changed");
}

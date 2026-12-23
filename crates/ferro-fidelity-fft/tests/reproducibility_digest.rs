// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-041 (and NUM-006): the reproducibility digest set FFT of ferro-fidelity-fft (ROADMAP
//! sub-step 8.4, ADR-0015 Determinism). The test hashes the bits of plans and transforms in f64
//! and double-double over a frozen list of runs and compares the SHA-256 with the regression pins
//! FFT-F64-REPRO-DIGEST and FFT-DD-REPRO-DIGEST of `tests/vectors/reproducibility-digest.toml`,
//! and the number of named runs with their `-RUNS` rows. The encoding is the
//! ROOTS/QUAD/LSQ/ODE/DUAL one: reals as their leading and trailing binary64 words, sizes as u64,
//! little-endian, NaN words hashed as one canonical NaN (a zero keeps its sign), the digest read as
//! a big-endian unsigned integer.
//!
//! The runs, in order (each a name group), for every registered length `n` of the backend (the
//! rows `FFT-<B>-N<n>-FWD-BOUND` of `tests/vectors/fft.toml`, ascending; both algorithms):
//! 1. `plan n`: `n`, `conv_len`, whether radix-2, `input_limit`, then every word of the twiddle
//!    table, the chirp and `B` (the last two empty for radix-2).
//! 2. `transforms n`: for each input, its signal name, then `forward(x)` and `inverse(x)`. The
//!    inputs are every signal of the committed golden table for `n` (its exact input words; the
//!    table is frozen by its SHA-256, registered in FFT-GOLDEN-ROWS) where `n ≤ 128`, and the
//!    frozen test signal [`seeded`] above (the golden table above 128 is not committed).
//!
//! Then:
//! 3. `errors`: every error case of [`error_cases`], as its `Debug` name.
//! 4. `dual n` for [`DUAL_LENGTHS`]: the value and both derivative words of `forward` and
//!    `inverse` on `Dual<R, 2>` of the seeded signal with derivative parts (signal, impulse).
//!
//! The plan tables keep the signs of their zeros, so the digest pins those bit for bit (NUM-041
//! notes). The inputs avoid the open special-value questions of the elementary functions
//! (issue #85): every angle is reduced to `[0, π/4]` before `sin_cos`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::print_stdout,
    clippy::cast_precision_loss,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{Store, committed_golden, lengths, root};
use ferro_fidelity_dual::Dual;
use ferro_fidelity_fft::{DoubleDouble, FftError, Plan, Real, plan_len, work_len};
use sha2::{Digest, Sha256};

/// The lengths of the dual runs (frozen with the pins; a radix-2 and two Bluestein lengths).
const DUAL_LENGTHS: [usize; 3] = [8, 12, 100];

// --- hashing -----------------------------------------------------------------------------------

/// Hashes names, words and sizes (NaN words canonicalised) and counts the named runs.
struct Hasher {
    sha: Sha256,
    runs: u64,
    words: u64,
}

impl Hasher {
    fn name(&mut self, name: &str) {
        self.runs += 1;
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

    fn reals<R: Real>(&mut self, xs: &[R]) {
        self.size(xs.len());
        for &x in xs {
            self.real(x);
        }
    }

    fn size(&mut self, n: usize) {
        self.sha.update(u64::try_from(n).unwrap().to_le_bytes());
        self.words += 1;
    }
}

// --- frozen inputs ----------------------------------------------------------------------------------

/// The frozen test signal of the lengths above the committed golden table: exact binary64 values
/// in `[-1, 1)` from a splitmix64 stream seeded by `n` (53-bit dyadic fractions).
fn seeded<R: Real>(n: usize) -> (Vec<R>, Vec<R>) {
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15 ^ u64::try_from(n).unwrap();
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // A 53-bit dyadic fraction in [-1, 1), exact in binary64 (2^52 = 4503599627370496).
        R::from_f64((z >> 11) as f64 / 4_503_599_627_370_496.0 - 1.0) // lint: allow-literal(2^52, test-construction data)
    };
    let re: Vec<R> = (0..n).map(|_| next()).collect();
    let im: Vec<R> = (0..n).map(|_| next()).collect();
    (re, im)
}

/// The inputs of the transforms run of `n`: the committed golden signals for `n ≤ 128`, else the
/// seeded signal.
fn inputs<R: Real>(backend: &str, n: usize) -> Vec<(String, Vec<R>, Vec<R>)> {
    let golden: Vec<(String, Vec<R>, Vec<R>)> = committed_golden()
        .iter()
        .filter(|((b, gn, _), _)| b == backend && *gn == n)
        .map(|((_, _, sig), g)| {
            let (re, im) = g.input::<R>();
            (sig.clone(), re, im)
        })
        .collect();
    if golden.is_empty() {
        let (re, im) = seeded::<R>(n);
        vec![("seeded".to_owned(), re, im)]
    } else {
        golden
    }
}

/// The error cases: (name, outcome). Each calls the API with one invalid argument.
fn error_cases<R: Real>() -> Vec<(&'static str, FftError)> {
    let mut out = Vec::new();
    let mut plan = vec![R::ZERO; plan_len(12).unwrap()];
    let mut work = vec![R::ZERO; work_len(12).unwrap()];
    let mut short = vec![R::ZERO; 1];
    out.push((
        "new n = 0",
        Plan::<R>::new(0, &mut plan, &mut work).err().unwrap(),
    ));
    let too_long = ferro_fidelity_fft::MAX_LEN_OTHER + 1;
    out.push((
        "new n too long",
        Plan::<R>::new(too_long, &mut plan, &mut work)
            .err()
            .unwrap(),
    ));
    out.push((
        "new plan short",
        Plan::<R>::new(12, &mut short, &mut work).err().unwrap(),
    ));
    let mut no_work: Vec<R> = Vec::new();
    out.push((
        "new work short",
        Plan::<R>::new(12, &mut plan, &mut no_work).err().unwrap(),
    ));
    let p = Plan::<R>::new(12, &mut plan, &mut work).unwrap();
    let mut work2 = vec![R::ZERO; work_len(12).unwrap()];
    let (mut re, mut im) = (vec![R::ZERO; 11], vec![R::ZERO; 12]);
    out.push((
        "forward length mismatch",
        p.forward(&mut re, &mut im, &mut work2).err().unwrap(),
    ));
    let (mut re, mut im) = (vec![R::ZERO; 12], vec![R::ZERO; 12]);
    out.push((
        "forward work short",
        p.forward(&mut re, &mut im, &mut short).err().unwrap(),
    ));
    out.push((
        "inverse work short",
        p.inverse(&mut re, &mut im, &mut short).err().unwrap(),
    ));
    out
}

// --- the runs ---------------------------------------------------------------------------------------

fn hash_lengths<R: Real>(h: &mut Hasher, backend: &str) {
    for n in lengths(backend) {
        let mut st = Store::<R>::new(n);
        let (plan, work) = st.plan(n);
        h.name(&format!("plan {n}"));
        h.size(plan.len());
        h.size(plan.conv_len());
        h.size(usize::from(plan.is_radix2()));
        h.real(plan.input_limit());
        for (re, im) in [plan.twiddles(), plan.chirp(), plan.chirp_spectrum()] {
            h.reals(re);
            h.reals(im);
        }
        h.name(&format!("transforms {n}"));
        for (sig, re, im) in inputs::<R>(backend, n) {
            h.sha.update(sig.as_bytes());
            let (fr, fi) = common::forward(&plan, work, &re, &im);
            h.reals(&fr);
            h.reals(&fi);
            let (ir, ii) = common::inverse(&plan, work, &re, &im);
            h.reals(&ir);
            h.reals(&ii);
        }
    }
}

fn hash_errors<R: Real>(h: &mut Hasher) {
    h.name("errors");
    for (case, e) in error_cases::<R>() {
        h.sha.update(case.as_bytes());
        h.sha.update(format!("{e:?}").as_bytes());
    }
}

fn hash_duals<R: Real>(h: &mut Hasher) {
    for n in DUAL_LENGTHS {
        h.name(&format!("dual {n}"));
        let (re, im) = seeded::<R>(n);
        let (d1r, d1i) = seeded::<R>(n + 1);
        let dual_re: Vec<Dual<R, 2>> = (0..n)
            .map(|j| {
                let imp = if j == 0 { R::ONE } else { R::ZERO };
                Dual::new(re[j], [d1r[j], imp])
            })
            .collect();
        let dual_im: Vec<Dual<R, 2>> = (0..n)
            .map(|j| Dual::new(im[j], [d1i[j], R::ZERO]))
            .collect();
        let mut plan = vec![Dual::<R, 2>::constant(R::ZERO); plan_len(n).unwrap()];
        let mut work = vec![Dual::<R, 2>::constant(R::ZERO); work_len(n).unwrap()];
        let p = Plan::new(n, &mut plan, &mut work).unwrap();
        let mut w2 = vec![Dual::<R, 2>::constant(R::ZERO); work_len(n).unwrap().max(1)];
        for inverse in [false, true] {
            let (mut r, mut i) = (dual_re.clone(), dual_im.clone());
            if inverse {
                p.inverse(&mut r, &mut i, &mut w2).unwrap();
            } else {
                p.forward(&mut r, &mut i, &mut w2).unwrap();
            }
            for x in r.iter().chain(&i) {
                h.real(x.value());
                for &d in x.derivative() {
                    h.real(d);
                }
            }
        }
    }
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

/// Compute the digest of backend `R` and compare it and its run count with the vectors `id` and
/// `<id>-RUNS`.
fn check_digest<R: Real>(id: &str, backend: &str) {
    let mut h = Hasher {
        sha: Sha256::new(),
        runs: 0,
        words: 0,
    };
    hash_lengths::<R>(&mut h, backend);
    hash_errors::<R>(&mut h);
    hash_duals::<R>(&mut h);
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

/// The SHA-256 digest of the f64 runs of digest set FFT (plans, transforms of both algorithms,
/// errors and dual runs) equals the committed value, and so does the number of named runs
/// (regression pins, identical on every supported target).
///
/// Verifies: NUM-041, NUM-006
#[test]
fn f64_fft_runs_match_reproducibility_digest() {
    check_digest::<f64>("FFT-F64-REPRO-DIGEST", "F64");
}

/// The SHA-256 digest of the double-double runs of digest set FFT equals the committed value, and
/// so does the number of named runs (regression pins, identical on every supported target).
///
/// Verifies: NUM-041, NUM-006
#[test]
fn dd_fft_runs_match_reproducibility_digest() {
    check_digest::<DoubleDouble>("FFT-DD-REPRO-DIGEST", "DD");
}

/// The decimal conversion of the digest is right on values whose decimal form is known by
/// construction.
#[test]
fn digest_decimal_conversion() {
    assert_eq!(decimal(&[0, 0]), "0");
    assert_eq!(decimal(&[1, 0]), (u32::from(u8::MAX) + 1).to_string());
    assert_eq!(decimal(&[u8::MAX; 8]), u64::MAX.to_string());
}

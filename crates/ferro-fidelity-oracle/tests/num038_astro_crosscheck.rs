// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-038: every operation the oracle relies on agrees exactly with exact rational arithmetic on
//! 320-bit integers (the oracle's copy of ferro-fidelity-fixed's exact reference, ADR-0014 D1).
//!
//! Operations checked, a few hundred inputs each: the exact conversion from binary64
//! ([`exact_f64`]); astro-float's addition, subtraction, multiplication and division at the
//! oracle's 384 bits; absolute value; exponent read and set; comparison; and the oracle's own
//! conversion back to binary64 with ties to even ([`to_f64_nearest_scaled`]). Inputs include
//! binade edges, subnormals, cancellation and both rounding directions of the final conversion.
//!
//! The reference side never calls astro-float arithmetic: astro-float numbers are read and built
//! from their words (`Dy::from_big`, `Dy::to_big`). Addition, subtraction and multiplication are
//! checked where the exact result fits the reference (then 384 bits hold it exactly too).
//! Division rounds on almost every input; its result `q = M · 2^s` is checked by the exact
//! residual `X = a·2^k − M·b` (a, b the integer significands), which must satisfy `2|X| < b`, or
//! `2|X| = b` with `M` even, for a correctly rounded quotient. `M` has 384 bits, so `X` is formed
//! from the two 192-bit halves of `M`, every intermediate below 2²⁵⁰.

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

use core::cmp::Ordering;

use astro_float::{BigFloat, RoundingMode, Sign};
use common::exact::{Int, Mode, round_div};
use common::vectors::Bound;
use common::{
    Dy, MAX_EXP, MIN_NORMAL_EXP, OVERFLOW_EXP, SUBNORMAL_EXP, bit_length, from_limbs, pow2,
    words_to_u64,
};
use ferro_fidelity_oracle::{PRECISION, SplitMix64, exact_f64, to_f64_nearest_scaled};

const RM: RoundingMode = RoundingMode::ToEven;
/// The seed of the cross-check inputs.
const SEED: u64 = 38; // lint: allow-literal(the cross-check seed, after the requirement number)
/// Drawn inputs per operation (on top of the hand-picked edge cases).
const DRAWN: usize = 256; // lint: allow-literal(drawn inputs per operation)
/// Exponent shifts of the `set_exponent` check, across the binary64 range.
const SET_EXPONENT_SHIFTS: [i64; 6] = [-1100, -60, -1, 1, 60, 1100]; // lint: allow-literal(exponent shifts across the binary64 range)
/// Shifts of the binary64 conversion as the ulp and u² measures use them.
const MEASURE_SHIFTS: [i64; 5] = [-1126, 53, 106, 1074, 1126]; // lint: allow-literal(shifts of the ulp and u^2 measures)
/// The operations NUM-038 names, in the order the test checks them, and the number of inputs each
/// is checked on (deterministic: fixed edges and SplitMix64 draws with [`SEED`]). A change of a
/// count is a change of the cross-check and is made here on purpose.
const EXPECTED_OPS: [(&str, u64); 10] = [
    ("exact_f64", 289),              // lint: allow-literal(pinned input count)
    ("abs", 286),                    // lint: allow-literal(pinned input count)
    ("exponent", 284),               // lint: allow-literal(pinned input count)
    ("set_exponent", 1704),          // lint: allow-literal(pinned input count)
    ("add", 832),                    // lint: allow-literal(pinned input count)
    ("sub", 832),                    // lint: allow-literal(pinned input count)
    ("mul", 832),                    // lint: allow-literal(pinned input count)
    ("cmp", 832),                    // lint: allow-literal(pinned input count)
    ("div", 2216),                   // lint: allow-literal(pinned input count)
    ("to_f64_nearest_scaled", 2587), // lint: allow-literal(pinned input count)
];
/// Half of the 384-bit quotient significand.
const HALF: u32 = 192; // lint: allow-literal(half of the oracle's 384 bits)

/// Hand-picked binary64 edge values: zero, subnormal edges, the normal boundary, binade edges
/// around 1 and 2, and the top of the range, with both signs.
fn edges() -> Vec<f64> {
    let base = [
        0.0,
        pow2(-1074),                   // lint: allow-literal(the smallest subnormal)
        3.0 * pow2(-1074),             // lint: allow-literal(a subnormal with two bits)
        f64::from_bits((1 << 52) - 1), // lint: allow-literal(the largest subnormal)
        f64::MIN_POSITIVE,
        f64::MIN_POSITIVE * (1.0 + f64::EPSILON),
        0.5,
        1.0 - f64::EPSILON / 2.0,
        1.0,
        1.0 + f64::EPSILON,
        2.0 - f64::EPSILON,
        2.0,
        3.0,
        f64::MAX / 2.0,
        f64::MAX,
    ];
    base.iter().flat_map(|&x| [x, -x]).collect()
}

/// A finite binary64 from a drawn word: a random sign and significand, the exponent field drawn
/// over the whole range (subnormals included), never ∞ or NaN.
fn drawn_f64(g: &mut SplitMix64) -> f64 {
    loop {
        let x = f64::from_bits(g.next_u64());
        if x.is_finite() {
            return x;
        }
    }
}

/// A binary64 whose exponent is within `spread` binades of 2^0 (for pairs whose exact sums and
/// products fit the 320-bit reference).
fn near_one(g: &mut SplitMix64, spread: u64) -> f64 {
    let w = g.next_u64();
    let exp = 1023 - spread / 2 + (w >> 52) % (spread + 1); // lint: allow-literal(binary64 exponent bias)
    let sign = w & (1 << 63); // lint: allow-literal(the binary64 sign bit)
    f64::from_bits(sign | (exp << 52) | (g.next_u64() >> 12)) // lint: allow-literal(binary64 fraction width)
}

/// A random dyadic number with a significand of `bits` bits (top bit set) and exponent `e`.
fn wide(g: &mut SplitMix64, bits: u32, e: i64) -> Dy {
    let mut m = Int::ONE;
    for _ in 1..bits {
        m = m.shl(1).add(if g.next_u64() & 1 == 1 {
            Int::ONE
        } else {
            Int::ZERO
        });
    }
    let m = if g.next_u64() & 1 == 1 { m.neg() } else { m };
    Dy::new(m, e)
}

struct Tally {
    mismatches: u64,
    per_op: Vec<(&'static str, u64)>,
}

impl Tally {
    fn check(&mut self, op: &'static str, ok: bool, what: impl FnOnce() -> String) {
        match self.per_op.iter_mut().find(|(n, _)| *n == op) {
            Some((_, c)) => *c += 1,
            None => self.per_op.push((op, 1)),
        }
        if !ok {
            self.mismatches += 1;
            println!("mismatch in {op}: {}", what());
        }
    }
}

/// The correctly rounded binary64 (ties to even) of the exact value `d · 2^shift`, by the
/// reference alone: the significand is rounded with `round_div`, and the result is assembled by
/// exact binary64 multiplication by a power of two.
fn reference_f64(d: Dy, shift: i64) -> f64 {
    if d.is_zero() {
        return 0.0;
    }
    let neg = d.m.is_neg();
    let m = d.m.abs();
    let e = d.e + shift;
    let h = i64::from(bit_length(m));
    let t = e + h - 1; // |value| in [2^t, 2^(t+1))
    let mag = if t >= OVERFLOW_EXP {
        f64::INFINITY
    } else {
        let p = if t >= -1022 { 53 } else { t + 1075 }; // lint: allow-literal(binary64 significand and subnormal range)
        if p < 0 {
            0.0
        } else {
            let drop = h - p;
            let k = if drop > 0 {
                round_div(m, Int::pow2(u32::try_from(drop).unwrap()), Mode::HalfEven)
            } else {
                m.shl(u32::try_from(-drop).unwrap())
            };
            let k = k.to_i128().unwrap();
            // value = k · 2^(e + drop); k ≤ 2^53 is exact in binary64.
            let q = e + drop;
            let kf = k.to_string().parse::<f64>().unwrap();
            if q < MIN_NORMAL_EXP {
                // k · 2^q with q ≥ -1074: k·2^(q+64) is normal, then an exact scaling.
                kf * pow2(q + 64) * pow2(-64) // lint: allow-literal(a scaling step that keeps the product exact)
            } else if q > MAX_EXP {
                kf * pow2(1023) * pow2(q - 1023) // lint: allow-literal(binary64 exponent range)
            } else {
                kf * pow2(q)
            }
        }
    };
    if neg { -mag } else { mag }
}

/// The exact residual check of a 384-bit quotient `q ≈ a / b` (see the module documentation).
fn quotient_is_correct(a: Dy, b: Dy, q: &BigFloat) -> bool {
    let negative = a.m.is_neg() != b.m.is_neg();
    let Some((words, _, sign, eq, _)) = q.as_raw_parts() else {
        return false;
    };
    if (sign == Sign::Neg) != negative {
        return false;
    }
    let ls = words_to_u64(words);
    if ls.len() * 64 != PRECISION {
        // lint: allow-literal(bits of a u64)
        return false;
    }
    // q = M · 2^s with M = Mh · 2^192 + Ml, 2^383 ≤ M < 2^384.
    let (ml, mh) = (from_limbs(&ls[..3]), from_limbs(&ls[3..]));
    if mh.cmp(Int::pow2(HALF - 1)) == Ordering::Less {
        return false;
    }
    let s = i64::from(eq) - i64::try_from(PRECISION).unwrap();
    let (ma, mb) = (a.m.abs(), b.m.abs());
    // X = ma · 2^k − M · mb, with k = ea − s − eb.
    let k = a.e - s - b.e;
    let up = k - i64::from(HALF);
    assert!(
        up >= 0 && i64::from(bit_length(ma)) + up <= 300, // lint: allow-literal(headroom of the 320-bit integers)
        "division input outside the checked range"
    );
    let h = ma.shl(u32::try_from(up).unwrap()).sub(mh.mul(mb));
    if h.abs().cmp(Int::pow2(100)).is_ge() {
        // lint: allow-literal(any correct quotient has |H| far below 2^100)
        return false;
    }
    let x = h.shl(HALF).sub(ml.mul(mb));
    let twice = x.abs().shl(1);
    match twice.cmp(mb) {
        Ordering::Less => true,
        Ordering::Equal => !ml.is_odd(),
        Ordering::Greater => false,
    }
}

/// Every astro-float operation the oracle uses, and the oracle's own binary64 conversion, agree
/// exactly with the 320-bit exact reference: the mismatch count is ORACLE-ASTRO-CROSSCHECK-
/// MISMATCHES (0), over a few hundred inputs per operation.
///
/// Verifies: NUM-038
#[test]
fn astro_float_agrees_with_exact_rationals() {
    let mut g = SplitMix64::new(SEED);
    let mut t = Tally {
        mismatches: 0,
        per_op: Vec::new(),
    };
    let p = PRECISION;

    // Singles: the edges and drawn values over the whole binary64 range.
    let mut singles = edges();
    singles.extend((0..DRAWN).map(|_| drawn_f64(&mut g)));
    for &x in &singles {
        let b = exact_f64(x);
        let d = Dy::from_f64(x);
        t.check("exact_f64", Dy::from_big(&b) == Some(d), || {
            format!("{x:e}")
        });
        t.check("abs", Dy::from_big(&b.abs()) == Some(d.abs()), || {
            format!("{x:e}")
        });
        if !d.is_zero() {
            t.check(
                "exponent",
                b.exponent().map(i64::from) == Some(d.exponent()),
                || format!("{x:e}"),
            );
            for k in SET_EXPONENT_SHIFTS {
                let mut s = b.clone();
                s.set_exponent(i32::try_from(d.exponent() + k).unwrap());
                t.check("set_exponent", Dy::from_big(&s) == Some(d.scale(k)), || {
                    format!("{x:e} by {k}")
                });
            }
        }
    }
    // NaN and the infinities convert to themselves.
    t.check("exact_f64", exact_f64(f64::NAN).is_nan(), || "NaN".into());
    t.check("exact_f64", exact_f64(f64::INFINITY).is_inf_pos(), || {
        "+inf".into()
    });
    t.check(
        "exact_f64",
        exact_f64(f64::NEG_INFINITY).is_inf_neg(),
        || "-inf".into(),
    );

    // Pairs for add, sub, mul and cmp: the edges near 1, cancellation, and drawn pairs within 200
    // binades of each other (so that the exact results fit the reference).
    let mut pairs: Vec<(Dy, Dy)> = Vec::new();
    let near: Vec<f64> = edges()
        .into_iter()
        .filter(|x| *x == 0.0 || (0.25..=4.0).contains(&x.abs())) // lint: allow-literal(the binades around 1 and 2)
        .collect();
    for &x in &near {
        for &y in &near {
            pairs.push((Dy::from_f64(x), Dy::from_f64(y)));
        }
    }
    for _ in 0..DRAWN {
        let x = near_one(&mut g, 200); // lint: allow-literal(binades spread of the drawn pairs)
        let y = near_one(&mut g, 200); // lint: allow-literal(binades spread of the drawn pairs)
        pairs.push((Dy::from_f64(x), Dy::from_f64(y)));
        // Cancellation: y close to x, so x − y loses most of its bits.
        let close = f64::from_bits(x.to_bits() ^ (g.next_u64() & 0xff)); // lint: allow-literal(flip a few low bits)
        pairs.push((Dy::from_f64(x), Dy::from_f64(close)));
    }
    // The oracle subtracts an exact value of up to 384 bits from a binary64: wide minus f64.
    for _ in 0..DRAWN / 4 {
        let x = near_one(&mut g, 8); // lint: allow-literal(binades spread)
        let w = wide(&mut g, 250, -250); // lint: allow-literal(a 250-bit exact value near 1)
        pairs.push((Dy::from_f64(x), w));
    }
    for &(a, b) in &pairs {
        let (ba, bb) = (a.to_big(), b.to_big());
        if let Some(sum) = a.add(b) {
            t.check(
                "add",
                Dy::from_big(&ba.add(&bb, p, RM)) == Some(sum),
                || format!("{a:?} + {b:?}"),
            );
        }
        if let Some(diff) = a.add(b.neg()) {
            t.check(
                "sub",
                Dy::from_big(&ba.sub(&bb, p, RM)) == Some(diff),
                || format!("{a:?} - {b:?}"),
            );
        }
        if let Some(prod) = a.mul(b) {
            t.check(
                "mul",
                Dy::from_big(&ba.mul(&bb, p, RM)) == Some(prod),
                || format!("{a:?} * {b:?}"),
            );
        }
        let want = a.cmp(b);
        let got = ba.cmp(&bb).map(|c| c.cmp(&0));
        t.check("cmp", got == Some(want), || format!("{a:?} vs {b:?}"));
    }

    // Division at 384 bits: binary64 by binary64 over the whole range, and wide by binary64.
    let mut divisions: Vec<(Dy, Dy)> = Vec::new();
    for &x in &singles {
        for &y in &[
            1.0,
            3.0,
            -7.0,
            f64::MIN_POSITIVE,
            pow2(SUBNORMAL_EXP),
            f64::MAX,
        ] {
            if x != 0.0 {
                divisions.push((Dy::from_f64(x), Dy::from_f64(y)));
            }
        }
    }
    for _ in 0..DRAWN {
        let (x, y) = (drawn_f64(&mut g), drawn_f64(&mut g));
        if x != 0.0 && y != 0.0 {
            divisions.push((Dy::from_f64(x), Dy::from_f64(y)));
        }
        let w = wide(&mut g, 200, -200); // lint: allow-literal(a 200-bit dividend near 1)
        divisions.push((w, Dy::from_f64(near_one(&mut g, 40)))); // lint: allow-literal(binades spread)
    }
    for &(a, b) in &divisions {
        let q = a.to_big().div(&b.to_big(), p, RM);
        t.check("div", quotient_is_correct(a, b, &q), || {
            format!("{a:?} / {b:?}")
        });
    }

    // The oracle's binary64 conversion (ties to even, one rounding) against the reference.
    let mut conversions: Vec<(Dy, i64)> = Vec::new();
    for _ in 0..DRAWN {
        // Wide values over the whole exponent range, past both ends.
        let bits = 54 + u32::try_from(g.next_u64() % 240).unwrap(); // lint: allow-literal(significand widths 54..293)
        let e = i64::try_from(g.next_u64() % 2400).unwrap() - 1500; // lint: allow-literal(exponents beyond both ends of binary64)
        conversions.push((wide(&mut g, bits, e - i64::from(bits)), 0));
    }
    for _ in 0..DRAWN {
        // Exact ties and their neighbours, both directions: a 53-bit significand (or fewer, in the
        // subnormal range), then a half, then nothing, or a sticky bit just above or below.
        let top = i64::try_from(g.next_u64() % 2200).unwrap() - 1120; // lint: allow-literal(binary64 exponent range and beyond)
        // A 53-bit significand, odd or even.
        let k = Int::from_i128(i128::from((g.next_u64() >> 12) | (1 << 52))); // lint: allow-literal(binary64 fraction width)
        let base = k.shl(70).add(Int::pow2(69)); // lint: allow-literal(a tie bit 70 bits below the top)
        for adjust in [Int::ZERO, Int::ONE, Int::ONE.neg()] {
            let m = base.add(adjust);
            let m = if g.next_u64() & 1 == 1 { m.neg() } else { m };
            conversions.push((Dy::new(m, top - 123), 0)); // lint: allow-literal(53 + 70 significand bits)
        }
    }
    // Carries: magnitudes just below a power of two with more than 53 significand bits, which
    // round up to that power, so the 53-bit significand overflows into the next binade (the carry
    // in `round_magnitude`). Across the range, at the normal/subnormal boundary (a subnormal that
    // rounds up to 2^-1022) and at the top (just below 2^1024, which rounds to infinity).
    let mut tops: Vec<i64> = (0..DRAWN / 2)
        .map(|_| i64::try_from(g.next_u64() % 2100).unwrap() - 1070) // lint: allow-literal(binary64 exponent range)
        .collect();
    tops.extend([MIN_NORMAL_EXP, MIN_NORMAL_EXP + 1, 1, 1023, OVERFLOW_EXP]); // lint: allow-literal(the binades around 2^0 and below 2^1024)
    for top in tops {
        // 2^(53+r) − j with 1 ≤ j ≤ 2^(r−1): above the last midpoint below 2^(53+r) or on it (a tie
        // whose even neighbour is the power), so it rounds up to 2^(53+r).
        let r = 2 + u32::try_from(g.next_u64() % 69).unwrap(); // lint: allow-literal(extra significand bits 2..70)
        let half = 1_u128 << (r - 1);
        let j = 1 + u128::from(g.next_u64()) % half;
        let m = Int::pow2(53 + r).sub(Int::from_u128(j)); // lint: allow-literal(binary64 significand width)
        let m = if g.next_u64() & 1 == 1 { m.neg() } else { m };
        // The value is just below 2^top.
        conversions.push((Dy::new(m, top - 53 - i64::from(r)), 0)); // lint: allow-literal(binary64 significand width)
    }
    // Shifts as the measures use them.
    for &x in &singles {
        for shift in MEASURE_SHIFTS {
            conversions.push((Dy::from_f64(x), shift));
        }
    }
    for &(d, shift) in &conversions {
        let got = to_f64_nearest_scaled(&d.to_big(), shift);
        let want = reference_f64(d, shift);
        t.check(
            "to_f64_nearest_scaled",
            got.to_bits() == want.to_bits(),
            || format!("{d:?} · 2^{shift}: got {got:e}, want {want:e}"),
        );
    }
    let directions = conversions
        .iter()
        .filter_map(|&(d, s)| {
            let r = reference_f64(d, s);
            r.is_finite()
                .then(|| Dy::from_f64(r.abs()).add(d.abs().scale(s).neg()))
                .flatten()
                .map(|e| e.m.cmp(Int::ZERO))
        })
        .fold((0, 0), |(up, down), c| match c {
            Ordering::Greater => (up + 1, down),
            Ordering::Less => (up, down + 1),
            Ordering::Equal => (up, down),
        });

    for (op, n) in &t.per_op {
        println!("{op}: {n} inputs");
    }
    println!(
        "conversion rounding directions among the comparable cases: {} up, {} down",
        directions.0, directions.1
    );
    println!("ORACLE-ASTRO-CROSSCHECK-MISMATCHES: {}", t.mismatches);
    // Every operation is checked, in this order, on exactly the pinned number of inputs, so a
    // branch that stops checking (or an operation that drops out) fails here.
    let got: Vec<(&str, u64)> = t.per_op.clone();
    assert_eq!(
        got,
        EXPECTED_OPS.to_vec(),
        "operations checked and their input counts"
    );
    assert!(
        directions.0 > 0 && directions.1 > 0,
        "both rounding directions"
    );
    Bound::load("ORACLE-ASTRO-CROSSCHECK-MISMATCHES").check_count(t.mismatches);
}

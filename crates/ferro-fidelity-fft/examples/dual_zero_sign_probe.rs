// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Probe of FFT-DUAL-LINEARITY-MISMATCHES (ADR-0015, Dual numbers; amendment of 2026-12-22, the
//! crate): the derivative parts of a dual transform against the plain transform of those parts,
//! compared word by word.
//!
//! Lengths 2^0 to 2^7, 3, 5, 6, 7, 12, 100, 1000, 1009, 1024 and 1025; f64 and double-double;
//! forward and inverse; three signals (seeded uniform data from a splitmix64 stream, independent
//! of the repository's signal code; an impulse at 0; a constant), two derivative parts each.
//! Prints, per backend, the number of components compared, how many differ, how many of those
//! differ only in the sign of a zero (a zero value or a zero trailing word), how many differ
//! otherwise, and the first difference in hex. Exits with status 1 if any difference is not a
//! sign of zero.
//!
//! Run: `cargo run --release -p ferro-fidelity-fft --example dual_zero_sign_probe`.

#![allow(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::unreadable_literal,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::indexing_slicing,
    clippy::suboptimal_flops,
    clippy::too_many_lines,
    clippy::doc_markdown,
    reason = "a probe: a failed unwrap or index is a probe failure; exact comparisons are its \
              purpose; the generator is the scratch probe's, unchanged"
)]

use ferro_fidelity_dual::Dual;
use ferro_fidelity_fft::{DoubleDouble, Plan, Real, plan_len, work_len};

/// splitmix64, giving uniform values in [-1, 1).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) / ((1_u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// Transforms `re`, `im` in place with a fresh plan of length `n`.
fn run<T: Real>(n: usize, re: &mut [T], im: &mut [T], inv: bool) {
    let mut p = vec![T::ZERO; plan_len(n).unwrap()];
    let mut w = vec![T::ZERO; work_len(n).unwrap()];
    let plan = Plan::new(n, &mut p, &mut w).unwrap();
    if inv {
        plan.inverse(re, im, &mut w).unwrap();
    } else {
        plan.forward(re, im, &mut w).unwrap();
    }
}

#[derive(Default)]
struct Tally {
    comps: u64,
    differ: u64,
    zero_sign_only: u64,
    other: u64,
    example: Option<String>,
}

/// `(differs, only in the sign of a zero)` of two values' words.
fn classify(a: (f64, f64), b: (f64, f64)) -> (bool, bool) {
    if a.0.to_bits() == b.0.to_bits() && a.1.to_bits() == b.1.to_bits() {
        return (false, false);
    }
    let eqw = |x: f64, y: f64| x.to_bits() == y.to_bits() || (x == 0.0 && y == 0.0);
    (true, eqw(a.0, b.0) && eqw(a.1, b.1))
}

fn probe<T: Real>(name: &str, ns: &[usize], t: &mut Tally) {
    let mut rng = Rng(0x5eed_0000 ^ name.len() as u64);
    for &n in ns {
        for sig in 0..3 {
            let mut v = |k: usize, salt: f64| -> (T, T) {
                match sig {
                    0 => (T::from_f64(rng.next()), T::from_f64(rng.next())),
                    1 if k == 0 => (T::ONE, T::ZERO),
                    1 => (T::ZERO, T::ZERO),
                    _ => (T::from_f64(salt), T::from_f64(-salt)),
                }
            };
            let vals: Vec<(T, T)> = (0..n).map(|k| v(k, 0.75)).collect();
            let d1: Vec<(T, T)> = (0..n).map(|k| v(k, 0.5)).collect();
            let d2: Vec<(T, T)> = (0..n).map(|k| v(k, -0.25)).collect();
            for inv in [false, true] {
                let mut xr: Vec<Dual<T, 2>> = (0..n)
                    .map(|j| Dual::new(vals[j].0, [d1[j].0, d2[j].0]))
                    .collect();
                let mut xi: Vec<Dual<T, 2>> = (0..n)
                    .map(|j| Dual::new(vals[j].1, [d1[j].1, d2[j].1]))
                    .collect();
                run(n, &mut xr, &mut xi, inv);
                for (p, d) in [&d1, &d2].iter().enumerate() {
                    let mut pr: Vec<T> = d.iter().map(|z| z.0).collect();
                    let mut pi: Vec<T> = d.iter().map(|z| z.1).collect();
                    run(n, &mut pr, &mut pi, inv);
                    for k in 0..n {
                        for (got, want) in [
                            (xr[k].derivative()[p], pr[k]),
                            (xi[k].derivative()[p], pi[k]),
                        ] {
                            t.comps += 1;
                            let (g, w) = (got.to_parts(), want.to_parts());
                            let (diff, zso) = classify(g, w);
                            if !diff {
                                continue;
                            }
                            t.differ += 1;
                            if zso {
                                t.zero_sign_only += 1;
                            } else {
                                t.other += 1;
                            }
                            if t.example.is_none() {
                                t.example = Some(format!(
                                    "{name} n={n} sig={sig} inv={inv} part={p} k={k}: \
                                     dual=({:#018x},{:#018x}) plain=({:#018x},{:#018x})",
                                    g.0.to_bits(),
                                    g.1.to_bits(),
                                    w.0.to_bits(),
                                    w.1.to_bits()
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
}

fn main() {
    let mut ns: Vec<usize> = (0..=7).map(|k| 1_usize << k).collect();
    ns.extend([3, 5, 6, 7, 12, 100, 1000, 1009, 1024, 1025]);
    let mut other = 0;
    for name in ["F64", "DD"] {
        let mut t = Tally::default();
        if name == "F64" {
            probe::<f64>(name, &ns, &mut t);
        } else {
            probe::<DoubleDouble>(name, &ns, &mut t);
        }
        println!(
            "{name}: components {} differ {} differ_zero_sign_only {} differ_other {} example: {}",
            t.comps,
            t.differ,
            t.zero_sign_only,
            t.other,
            t.example.unwrap_or_default()
        );
        other += t.other;
    }
    if other != 0 {
        std::process::exit(1);
    }
}

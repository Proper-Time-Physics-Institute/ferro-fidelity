// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-041 (ADR-0015, the fixed operation order; amendment of 2026-12-22, the crate: every
//! product has the plan constant first): the crate's double-double results are bit-identical to an
//! independent replay of ADR-0015's order written here from its text, for the plan's `B`
//! (Bluestein n = 3 and 100; the f64 plan's `B` is the same values rounded once) and for forward
//! transforms (n = 3, 100 and the radix-2 n = 64). A double-word product need not commute bit for
//! bit, so a swapped operand order in a butterfly product or in a complex product fails here.
//! This is a specification check, not a registered value: the regression pins of the results are
//! the digest set FFT of ROADMAP 8.4.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure; the lengths \
              cast to f64 are below 2^53"
)]

mod common;

use common::{Store, committed_golden};
use ferro_fidelity_fft::{DoubleDouble as Dd, Real};

/// `√½` as registered (FFT-SQRT-HALF-HI, -LO).
fn sqrt_half() -> Dd {
    Dd::from_parts(
        common::Bound::load("FFT-SQRT-HALF-HI").value,
        common::Bound::load("FFT-SQRT-HALF-LO").value,
    )
}

/// ADR-0015, Chirp generation: `e^(−iφ)`, `φ = (π/4)·s/den`, in double-double.
fn unit(s: u64, den: u64) -> (Dd, Dd) {
    let q = s / den;
    let p = s % den;
    let pp = if q % 2 == 0 { p } else { den - p };
    let (st, ct) = if pp == 0 {
        (Dd::ZERO, Dd::ONE)
    } else if pp == den {
        (sqrt_half(), sqrt_half())
    } else {
        let quo = Dd::from_f64(pp as f64) / Dd::from_f64((4 * den) as f64);
        Real::sin_cos(Dd::PI * quo)
    };
    let (c, sn) = match q % 8 {
        0 => (ct, st),
        1 => (st, ct),
        2 => (-st, ct),
        3 => (-ct, st),
        4 => (-ct, -st),
        5 => (-st, -ct),
        6 => (st, -ct),
        _ => (ct, -st),
    };
    (c, -sn)
}

/// The radix-2 transform in ADR-0015's order (bit reversal; stages; blocks; k), each product
/// `w·b` with the twiddle first, on double-double values, with the twiddle `ω_L^k` given by `tw`.
fn radix2(re: &mut [Dd], im: &mut [Dd], tw: &dyn Fn(usize, usize) -> (Dd, Dd)) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        for st in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = tw(k, len);
                let (a, b) = (st + k, st + k + len / 2);
                let tr = wr * re[b] - wi * im[b];
                let ti = wr * im[b] + wi * re[b];
                let (ar, ai) = (re[a], im[a]);
                re[a] = ar + tr;
                im[a] = ai + ti;
                re[b] = ar - tr;
                im[b] = ai - ti;
            }
        }
        len <<= 1;
    }
}

/// B = DFT_m(b) of ADR-0015 (Plan contents), in double-double.
fn b_ref(n: usize) -> (Vec<Dd>, Vec<Dd>) {
    let m = (2 * n - 1).next_power_of_two();
    let (mut re, mut im) = (vec![Dd::ZERO; m], vec![Dd::ZERO; m]);
    for j in 0..n {
        let jj = j as u64;
        let (c, s) = unit(4 * ((jj * jj) % (2 * n as u64)), n as u64);
        re[j] = c;
        im[j] = -s;
        if j != 0 {
            re[m - j] = c;
            im[m - j] = -s;
        }
    }
    radix2(&mut re, &mut im, &|k, len| {
        unit(8 * (k * (m / len)) as u64, m as u64)
    });
    (re, im)
}

fn bits(x: Dd) -> (u64, u64) {
    let (h, l) = x.to_parts();
    (h.to_bits(), l.to_bits())
}

/// Verifies: NUM-041
#[test]
fn plan_b_follows_the_fixed_order_with_the_constant_first() {
    for n in [3_usize, 100] {
        let (rr, ri) = b_ref(n);
        let mut st = Store::<Dd>::new(n);
        let (plan, _) = st.plan(n);
        let (br, bi) = plan.chirp_spectrum();
        assert!(
            br.iter().zip(&rr).all(|(a, b)| bits(*a) == bits(*b))
                && bi.iter().zip(&ri).all(|(a, b)| bits(*a) == bits(*b)),
            "double-double B of n = {n} differs from the replay of ADR-0015's order"
        );
        let mut sf = Store::<f64>::new(n);
        let (pf, _) = sf.plan(n);
        let (fr, fi) = pf.chirp_spectrum();
        for k in 0..rr.len() {
            let (a, b) = (rr[k].to_parts(), ri[k].to_parts());
            assert!(
                fr[k].to_bits() == (a.0 + a.1).to_bits()
                    && fi[k].to_bits() == (b.0 + b.1).to_bits(),
                "f64 B of n = {n} at k = {k} is not the double-double B rounded once"
            );
        }
    }
}

/// The forward transform in ADR-0015's order (both algorithms), every product with the plan
/// constant first, using the crate's own plan values.
fn forward_ref(n: usize, xr: &[Dd], xi: &[Dd]) -> (Vec<Dd>, Vec<Dd>) {
    let mut st = Store::<Dd>::new(n);
    let (plan, _) = st.plan(n);
    let (twr, twi) = plan.twiddles();
    let m = plan.conv_len();
    let tw = |k: usize, len: usize| {
        let i = k * (m / len);
        (twr[i], twi[i])
    };
    let cmul = |wr: Dd, wi: Dd, br: Dd, bi: Dd| (wr * br - wi * bi, wr * bi + wi * br);
    if plan.is_radix2() {
        let (mut r, mut i) = (xr.to_vec(), xi.to_vec());
        radix2(&mut r, &mut i, &tw);
        return (r, i);
    }
    let (chr, chi) = plan.chirp();
    let (br, bi) = plan.chirp_spectrum();
    let (mut r, mut i) = (vec![Dd::ZERO; m], vec![Dd::ZERO; m]);
    for j in 0..n {
        (r[j], i[j]) = cmul(chr[j], chi[j], xr[j], xi[j]);
    }
    radix2(&mut r, &mut i, &tw);
    for k in 0..m {
        (r[k], i[k]) = cmul(br[k], bi[k], r[k], i[k]);
    }
    for v in &mut i {
        *v = -*v;
    }
    radix2(&mut r, &mut i, &tw);
    let sc = Dd::from_f64(1.0 / m as f64);
    let (mut yr, mut yi) = (vec![Dd::ZERO; n], vec![Dd::ZERO; n]);
    for k in 0..n {
        (yr[k], yi[k]) = cmul(chr[k], chi[k], sc * r[k], sc * -i[k]);
    }
    (yr, yi)
}

/// Verifies: NUM-041
#[test]
fn forward_follows_the_fixed_order_with_the_constant_first() {
    for n in [3_usize, 100, 64] {
        let g = &committed_golden()[&("DD".to_owned(), n, "data".to_owned())];
        let (xr, xi) = g.input::<Dd>();
        let (rr, ri) = forward_ref(n, &xr, &xi);
        let mut st = Store::<Dd>::new(n);
        let (plan, work) = st.plan(n);
        let (cr, ci) = common::forward(&plan, work, &xr, &xi);
        assert!(
            cr.iter().zip(&rr).all(|(a, b)| bits(*a) == bits(*b))
                && ci.iter().zip(&ri).all(|(a, b)| bits(*a) == bits(*b)),
            "double-double forward of n = {n} differs from the replay of ADR-0015's order"
        );
    }
}

/// `Plan::twiddles` returns two halves of `m/2` reals each (two empty slices for n = 1).
///
/// Verifies: API-010
#[test]
fn twiddle_halves_have_equal_lengths() {
    for n in [1_usize, 2, 8, 3, 100] {
        let mut st = Store::<f64>::new(n);
        let (plan, _) = st.plan(n);
        let (r, i) = plan.twiddles();
        assert_eq!(r.len(), plan.conv_len() / 2, "n = {n}");
        assert_eq!(i.len(), plan.conv_len() / 2, "n = {n}");
    }
}

/// The inverse in ADR-0015's order: `conj(forward(conj X))`, then `s·x` with the constant `s = 1/n`
/// (an exact `2^-k` for `n = 2^k`, else the double-double `1/n`) first.
///
/// Verifies: NUM-041
#[test]
fn inverse_follows_the_fixed_order_with_the_constant_first() {
    for n in [3_usize, 100, 64] {
        let g = &committed_golden()[&("DD".to_owned(), n, "data".to_owned())];
        let (xr, xi) = g.input::<Dd>();
        let ci: Vec<Dd> = xi.iter().map(|v| -*v).collect();
        let (yr, yi) = forward_ref(n, &xr, &ci);
        let s = if n.is_power_of_two() {
            Dd::from_f64(1.0 / n as f64)
        } else {
            Dd::ONE / Dd::from_f64(n as f64)
        };
        let rr: Vec<Dd> = yr.iter().map(|v| s * *v).collect();
        let ri: Vec<Dd> = yi.iter().map(|v| s * -*v).collect();
        let mut st = Store::<Dd>::new(n);
        let (plan, work) = st.plan(n);
        let (cr, cim) = common::inverse(&plan, work, &xr, &xi);
        assert!(
            cr.iter().zip(&rr).all(|(a, b)| bits(*a) == bits(*b))
                && cim.iter().zip(&ri).all(|(a, b)| bits(*a) == bits(*b)),
            "double-double inverse of n = {n} differs from the replay of ADR-0015's order"
        );
    }
}

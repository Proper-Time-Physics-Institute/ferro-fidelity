// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Double-double elementary functions (this crate's own; no published bound applies).
//!
//! Algorithms (all arithmetic in double-double unless noted):
//!
//! * `exp_m1(r)` for `|r| ≤ ln2/2`: `r` is divided by `2⁶`, the Taylor series
//!   `Σ₁¹⁴ rⁿ/n!` is summed by Horner's rule, and `expm1(2x) = expm1(x)(expm1(x) + 2)` is applied
//!   six times (the doubling keeps the relative accuracy of `expm1` near 0).
//! * `exp(x)`: Cody–Waite reduction `x = k ln2 + r` with a three-word `ln2`, then
//!   `exp(x) = 2ᵏ (1 + expm1(r))`.
//! * `ln(x)`: `x = 2ᵏ m` with `m ∈ [√½, √2)`, `ln x = k ln2 + 2 atanh((m − 1)/(m + 1))`, the
//!   `atanh` series summed to 22 terms (`|z| ≤ 0.1716`, last term < 10⁻³⁴). `ln_1p(x)` uses the
//!   same series on `z = x/(2 + x)` for `x ∈ (−0.29, 0.41)` (where `|z| ≤ 0.1716`).
//! * `sin`, `cos`: reduction by `π/2` (three-word constant) to `|r| ≤ π/4`, Taylor series to
//!   degree 33/32.
//! * `atan2(y, x)`: one Newton step from the binary64 `atan2` on `sin`/`cos`
//!   (quadratic convergence: 53 → 106 bits). `asin`, `acos` via `atan2` with `√((1−x)(1+x))`.
//! * `atan(x) = atan2(x, 1)`; `tan = sin/cos` from one reduction (ADR-0008 table (a), row 2).
//! * `sinh`, `tanh` from `expm1(|x|)`, `cosh` from `exp(|x|)`, all terms positive (row 3);
//!   `asinh`, `acosh`, `atanh` as `ln_1p` of arguments formed without cancellation (row 4).
//! * `cbrt`: one Newton step from the binary64 seed (row 5). `exp2 = 2ⁿ exp(f ln 2)` with an
//!   exact split `x = n + f`; `log2 = k + ln(m)/ln 2` from the reduction of `ln`;
//!   `log10 = ln · (1/ln 10)` (row 6).
//!
//! Error bounds are engineering bounds from operation counts, pre-registered (before the first
//! measurement) in `tests/vectors/real-backends.toml` (and, for the functions added by ADR-0008,
//! `tests/vectors/elementary-functions.toml`) and checked against `astro-float` by the
//! NUM-002 property tests.

use crate::dd::{DoubleDouble, FRAC_PI_2_3, LN_2_3};
use crate::{Real, f64_math as m};

type Dd = DoubleDouble;

/// `1/n!` for `n = 0…33` as normalised double-double pairs (computed with mpmath at 400 bits and
/// split with round-to-nearest; checked against astro-float in the unit tests).
const INV_FACT: [(f64, f64); 34] = [
    (1.0, 0.0),
    (1.0, 0.0),
    (0.5, 0.0),
    (0.166_666_666_666_666_66, 9.251_858_538_542_97e-18),
    (0.041_666_666_666_666_664, 2.312_964_634_635_742_7e-18),
    (0.008_333_333_333_333_333, 1.156_482_317_317_871_4e-19),
    (0.001_388_888_888_888_889, -5.300_543_954_373_577e-20),
    (0.000_198_412_698_412_698_4, 1.720_955_829_342_070_5e-22),
    (2.480_158_730_158_73e-5, 2.151_194_786_677_588_2e-23),
    (2.755_731_922_398_589_3e-6, -1.858_393_274_046_472e-22),
    (2.755_731_922_398_589e-7, 2.376_771_462_225_029_7e-23),
    (2.505_210_838_544_172e-8, -1.448_814_070_935_912e-24),
    (2.087_675_698_786_81e-9, -1.207_345_059_113_26e-25),
    (1.605_904_383_682_161_3e-10, 1.258_529_458_875_209_8e-26),
    (1.147_074_559_772_972_5e-11, 2.065_551_275_283_074_5e-28),
    (7.647_163_731_819_816e-13, 7.038_728_777_334_53e-30),
    (4.779_477_332_387_385e-14, 4.399_205_485_834_081e-31),
    (2.811_457_254_345_520_6e-15, 1.650_884_273_086_143_3e-31),
    (1.561_920_696_858_622_5e-16, 1.191_067_966_027_375_4e-32),
    (8.220_635_246_624_33e-18, 2.214_189_411_960_426_5e-34),
    (4.110_317_623_312_165e-19, 1.441_297_337_865_952_7e-36),
    (1.957_294_106_339_126_3e-20, -1.364_350_383_008_790_8e-36),
    (8.896_791_392_450_574e-22, -7.911_402_614_872_376e-38),
    (3.868_170_170_630_684e-23, -8.843_177_655_482_344e-40),
    (1.611_737_571_096_118_4e-24, -3.684_657_356_450_976_6e-41),
    (6.446_950_284_384_474e-26, -1.933_040_423_370_346_5e-42),
    (2.479_596_263_224_797_6e-27, -1.295_373_096_476_522_9e-43),
    (9.183_689_863_795_546e-29, 1.430_315_039_678_732_2e-45),
    (3.279_889_237_069_838e-30, 1.511_754_274_402_987_9e-46),
    (1.130_996_288_644_771_6e-31, 1.049_801_541_295_950_6e-47),
    (3.769_987_628_815_905_4e-33, 2.587_034_783_275_032_4e-49),
    (1.216_125_041_553_518e-34, 5.586_290_567_888_806e-51),
    (3.800_390_754_854_743_4e-36, 1.745_715_802_465_251_8e-52),
    (1.151_633_562_077_195e-37, -6.099_574_457_884_54e-54),
];

fn inv_fact(n: usize) -> Dd {
    INV_FACT
        .get(n)
        .map_or(Dd::ZERO, |&(h, l)| Dd::from_normalized(h, l))
}

/// Largest argument of `exp` before overflow, and smallest before underflow to zero.
const EXP_MAX: f64 = 709.78;
const EXP_MIN: f64 = -745.2;

/// Index `k` of the Cody–Waite reduction `x − k·c` (a small integer, exact in binary64).
fn reduction_index(x: Dd, c: f64) -> f64 {
    m::round(x.hi() / c)
}

/// `x − k·(c₀ + c₁ + c₂)` with each `k·cᵢ` formed exactly.
fn reduce(x: Dd, k: f64, c: [f64; 3]) -> Dd {
    let mut r = x;
    for ci in c {
        let (p, e) = crate::eft::two_prod(k, ci);
        r -= Dd::from_normalized(p, 0.0) + Dd::from_f64(e);
    }
    r
}

/// `expm1(r)` for `|r| ≤ ln2/2` (about 0.35).
fn expm1_small(r: Dd) -> Dd {
    const HALVINGS: i32 = 6;
    let x = r.ldexp(-HALVINGS);
    // Horner: x·(1 + x/2! + x²/3! + … + x¹³/14!).
    let mut acc = inv_fact(14);
    for n in (1..14).rev() {
        acc = acc * x + inv_fact(n);
    }
    let mut s = acc * x;
    for _ in 0..HALVINGS {
        s = s * (s + Dd::TWO);
    }
    s
}

/// `exp(x)`. Below `x ≈ −634.8` the result is under `2⁻⁹¹⁶`, its trailing word is subnormal and
/// the double-word format holds fewer than 106 bits (accuracy degrades towards binary64).
pub(crate) fn exp(x: Dd) -> Dd {
    if x.is_nan() {
        return x;
    }
    if x.hi() > EXP_MAX {
        return Dd::from_f64(f64::INFINITY);
    }
    if x.hi() < EXP_MIN {
        return Dd::ZERO;
    }
    let k = reduction_index(x, LN_2_3[0]);
    let r = reduce(x, k, LN_2_3);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "|k| <= 1076 after the range checks above"
    )]
    let ki = k as i32;
    (expm1_small(r) + Dd::ONE).ldexp(ki)
}

/// Below this magnitude (`2^-900`, the lower end of the stated domains of the odd functions),
/// `sin`, `tan`, `asin`, `atan`, `sinh`, `tanh`, `asinh`, `atanh`, `exp_m1` and `ln_1p` return the
/// argument. The exact value differs from `x` by `|f(x) − x| <= |x|³ < 2^-2700` for the eight odd
/// functions and by `|f(x) − x| < x² < 2^-1800` for `exp_m1` and `ln_1p` (a relative deviation
/// of about `|x|/2`). Either is far below half the smallest subnormal, so the correctly rounded
/// double-word is `(x, 0)`; forming it through products would underflow to a signed zero
/// (issue #85, row REAL-DD-ELEM-TINY-EXACT-MISMATCHES).
///
/// Below the threshold the full computation is not always right: measured on `x = ±2^e`, the
/// leading word of `sinh` and `exp_m1` is wrong for `e <= -1069` and that of `tanh` for
/// `e <= -1070`. From `2^-1068` to `2^-537` it gives the value of `(x, 0)`, but `sinh`, `tanh`,
/// `asinh` and `atanh` of negative `x` (and `sinh` at `2^-537`) return the trailing word `−0.0`
/// where this path returns `+0.0`. So a threshold moved within `(2^-1068, 2^-537]` changes no
/// value, only the sign of a zero trailing word: `2^-1022` changes it at `−f64::MIN_POSITIVE` and
/// is killed by the `dd` and `dd_elem2` reproducibility digests; `2^-901` has no digest input in
/// range and survives. The test `tiny_threshold_pinned_from_above` pins it from above, at
/// arguments whose correctly rounded double-word has a non-zero trailing word.
const TINY: f64 = f64::from_bits(0x07b0_0000_0000_0000);

/// Whether `x` is a non-zero argument below [`TINY`] in magnitude.
fn is_tiny(x: Dd) -> bool {
    x.hi() != 0.0 && x.hi().abs() < TINY
}

/// `exp(x) − 1`.
pub(crate) fn exp_m1(x: Dd) -> Dd {
    if is_tiny(x) {
        return x;
    }
    if x.abs().hi() <= 0.5 * LN_2_3[0] {
        expm1_small(x)
    } else {
        exp(x) - Dd::ONE
    }
}

/// `2 atanh(z) = 2(z + z³/3 + z⁵/5 + …)` for `|z| ≤ 0.1716` (22 terms).
fn two_atanh_small(z: Dd) -> Dd {
    const TERMS: i32 = 22;
    let w = z * z;
    let mut acc = Dd::ONE / Dd::from_i32(2 * TERMS + 1);
    for j in (0..TERMS).rev() {
        acc = acc * w + Dd::ONE / Dd::from_i32(2 * j + 1);
    }
    (acc * z).scale(2.0)
}

/// The result of `ln` (and of `log2`, `log10`) where it is a special value: NaN for NaN and
/// `x < 0`, `−∞` for `±0`, `+∞` for `+∞`; `None` for finite positive `x`.
fn ln_special(x: Dd) -> Option<Dd> {
    if x.is_nan() || x.hi() < 0.0 {
        return Some(Dd::from_f64(f64::NAN));
    }
    if x.hi() == 0.0 {
        return Some(Dd::from_f64(f64::NEG_INFINITY));
    }
    if x.hi() == f64::INFINITY {
        return Some(x);
    }
    None
}

/// `(k, ln m)` with `x = 2ᵏ m`, `m ∈ [√½, √2)`, for finite positive `x`: the exact reduction of
/// `ln` and its series part.
fn ln_reduce(x: Dd) -> (i32, Dd) {
    // x = 2^k · mant with mant in [sqrt(1/2), sqrt(2)).
    let mut k = 0_i32;
    let mut mant = x;
    while mant.hi() >= core::f64::consts::SQRT_2 {
        mant = mant.ldexp(-1);
        k += 1;
    }
    while mant.hi() < core::f64::consts::FRAC_1_SQRT_2 {
        mant = mant.ldexp(1);
        k -= 1;
    }
    let z = (mant - Dd::ONE) / (mant + Dd::ONE);
    (k, two_atanh_small(z))
}

/// `ln(x)`.
pub(crate) fn ln(x: Dd) -> Dd {
    if let Some(special) = ln_special(x) {
        return special;
    }
    let (k, series) = ln_reduce(x);
    if k == 0 {
        series
    } else {
        let kf = f64::from(k);
        let mut kln2 = Dd::ZERO;
        for c in LN_2_3 {
            let (p, e) = crate::eft::two_prod(kf, c);
            kln2 += Dd::from_normalized(p, 0.0) + Dd::from_f64(e);
        }
        kln2 + series
    }
}

/// `ln(1 + x)`. The direct series needs `|x/(2 + x)| ≤ 0.1716` (the range its 22 terms are
/// sized for), i.e. `x ∈ (−0.29, 0.41)`; outside it `ln(1 + x)` loses nothing, since
/// `|ln(1 + x)| > 0.34` there. (A first version used the series up to `|x| < ½`, where
/// `|z|` reaches ⅓ and the truncated series erred by 274 u²; the NUM-002 test caught it.)
pub(crate) fn ln_1p(x: Dd) -> Dd {
    if is_tiny(x) || x.hi() == 0.0 {
        // ±0 keeps its sign; a tiny argument is its own image.
        return x;
    }
    if x.hi() > -0.29 && x.hi() < 0.41 {
        two_atanh_small(x / (Dd::TWO + x))
    } else {
        ln(Dd::ONE + x)
    }
}

/// A reduced argument above this magnitude means the three-word reduction has failed (a correct
/// reduction gives `|r| ≤ π/4 ≈ 0.785` plus rounding).
const REDUCED_LIMIT: f64 = 0.8;

/// `(sin r, cos r)` for `|r| ≤ π/4` by Taylor series (degrees 33 and 32).
fn sin_cos_small(r: Dd) -> (Dd, Dd) {
    // With t = −r²: sin r = r Σ tᵏ/(2k+1)!, cos r = Σ tᵏ/(2k)!, k = 0…16 (Horner in t).
    let t = -(r * r);
    let mut s = inv_fact(33);
    let mut c = inv_fact(32);
    for k in (0..16).rev() {
        s = s * t + inv_fact(2 * k + 1);
        c = c * t + inv_fact(2 * k);
    }
    (s * r, c)
}

/// `(sin x, cos x)`.
pub(crate) fn sin_cos(x: Dd) -> (Dd, Dd) {
    if !x.is_finite() {
        let nan = Dd::from_f64(f64::NAN);
        return (nan, nan);
    }
    if is_tiny(x) {
        return (x, Dd::ONE);
    }
    let k = reduction_index(x, FRAC_PI_2_3[0]);
    let r = reduce(x, k, FRAC_PI_2_3);
    if r.hi().is_nan() || r.hi().abs() > REDUCED_LIMIT {
        // An argument too large for the three-word reduction (outside the stated domain, no
        // accuracy claimed): the f64 backend's sine and cosine of the leading word, finite and
        // bounded, rather than NaN or the unbounded series values of a failed reduction
        // (issue #85, row REAL-DD-ELEM-GUARD-MISMATCHES).
        return (Dd::from_f64(m::sin(x.hi())), Dd::from_f64(m::cos(x.hi())));
    }
    let (s, c) = sin_cos_small(r);
    // Quadrant of k (mod 4).
    let q = k - 4.0 * m::floor(k / 4.0);
    if q < 0.5 {
        (s, c)
    } else if q < 1.5 {
        (c, -s)
    } else if q < 2.5 {
        (-s, -c)
    } else {
        (-c, s)
    }
}

/// `atan2(y, x)`.
pub(crate) fn atan2(y: Dd, x: Dd) -> Dd {
    if x.is_nan() || y.is_nan() {
        return Dd::from_f64(f64::NAN);
    }
    if y.hi() == 0.0 && x.hi() == 0.0 {
        return Dd::from_f64(m::atan2(y.hi(), x.hi()));
    }
    if !x.is_finite() || !y.is_finite() {
        return atan2_infinite(y.hi(), x.hi());
    }
    let a = atan2_finite(y, x);
    if a.hi() == 0.0 {
        // A zero angle (y = ±0 with x > 0, or an underflowing y/x) has the sign of y (ISO C
        // F.10.1.4; issue #85).
        return Dd::from_f64(if y.hi().is_sign_negative() { -0.0 } else { 0.0 });
    }
    a
}

/// [`atan2`] of finite arguments, not both zero.
fn atan2_finite(y: Dd, x: Dd) -> Dd {
    let big = if x.hi().abs() > y.hi().abs() {
        x.hi().abs()
    } else {
        y.hi().abs()
    };
    if !(ATAN2_SMALL..=ATAN2_LARGE).contains(&big) {
        // Scale both arguments by the same power of two (exact barring underflow of the smaller,
        // which then lies more than 2^450 below the larger and does not change the angle at this
        // precision), so that x² + y² neither overflows nor underflows; the angle is unchanged.
        let k = -exponent_any(big);
        return atan2_finite(y.ldexp(k), x.ldexp(k));
    }
    let z0 = Dd::from_f64(m::atan2(y.hi(), x.hi()));
    let r = (x * x + y * y).sqrt();
    let (xx, yy) = (x / r, y / r);
    let (s, c) = sin_cos(z0);
    if xx.abs().hi() > yy.abs().hi() {
        z0 + (yy - s) / c
    } else {
        z0 - (xx - c) / s
    }
}

/// The range of the larger argument of [`atan2`] in which `x² + y²` is formed unscaled
/// (`2^-500` and `2^500`): outside it both arguments are scaled by a power of two (issue #26:
/// with IEEE 754 overflow and division by zero, an unscaled `x² + y²` of extreme arguments gives
/// a wrong angle rather than NaN).
const ATAN2_SMALL: f64 = f64::from_bits(0x20b0_0000_0000_0000);
const ATAN2_LARGE: f64 = f64::from_bits(0x5f30_0000_0000_0000);

/// `atan2` with an infinite argument (neither NaN), as IEEE 754 and ISO C F.10.1.4 give it:
/// `±0` or `±π` for a finite `y` and `x = ±∞`, `±π/2` for `y = ±∞` and a finite `x`, `±π/4` or
/// `±3π/4` for two infinities; the sign is that of `y`.
fn atan2_infinite(y: f64, x: f64) -> Dd {
    let quarter = Dd::FRAC_PI_2.ldexp(-1);
    let a = if y.is_finite() {
        if x > 0.0 { Dd::ZERO } else { Dd::PI }
    } else if x.is_finite() {
        Dd::FRAC_PI_2
    } else if x > 0.0 {
        quarter
    } else {
        Dd::FRAC_PI_2 + quarter
    };
    if y.is_sign_negative() { -a } else { a }
}

/// The unbiased binary exponent of a finite non-zero `x`, subnormals included.
fn exponent_any(x: f64) -> i32 {
    let lift = if x.abs() < f64::MIN_POSITIVE { 54 } else { 0 };
    let bits = (x * m::ldexp(1.0, lift)).to_bits();
    let biased = i32::try_from((bits >> 52) & 0x7ff).unwrap_or(1023);
    biased - 1023 - lift
}

/// Above `2^ATAN_SCALE_EXP` in magnitude, [`atan`] scales both arguments of [`atan2`] by
/// `2^−ATAN_SHIFT` (exact), so that `x²` in the norm `√(x² + 1)` of `atan2` cannot overflow; the
/// quotient, and so the angle, is unchanged.
const ATAN_SCALE_EXP: i32 = 500;
const ATAN_SHIFT: i32 = 600;

/// `atan(x) = atan2(x, 1)` (ADR-0008 table (a), row 2): the existing Newton step on `sin`/`cos`
/// from the binary64 seed of the portable `libm` path. Near 0 the step uses the unreduced
/// small-argument series (`REAL-DD-SIN-SMALL-REL-ERR`) and `y/r = x`, so the error stays relative
/// (budget of `REAL-DD-ATAN-REL-ERR`).
pub(crate) fn atan(x: Dd) -> Dd {
    if x.is_nan() || x.hi() == 0.0 || is_tiny(x) {
        // NaN in, NaN out; ±0 keeps its sign.
        return x;
    }
    if !x.is_finite() {
        return if x.hi() > 0.0 {
            Dd::FRAC_PI_2
        } else {
            -Dd::FRAC_PI_2
        };
    }
    if x.abs().hi() > m::ldexp(1.0, ATAN_SCALE_EXP) {
        atan2(x.ldexp(-ATAN_SHIFT), Dd::ONE.ldexp(-ATAN_SHIFT))
    } else {
        atan2(x, Dd::ONE)
    }
}

/// `tan(x) = sin(x)/cos(x)` from one three-word `π/2` reduction (the existing [`sin_cos`]
/// kernel) and one double-word division (ADR-0008 table (a), row 2). The derivative of `tan` is
/// `1 + tan²`, so the absolute error of the reduced argument makes the error proportional to
/// `1 + tan² x` near the poles; `REAL-DD-TAN-NORM-ERR` bounds the error normalised by it.
pub(crate) fn tan(x: Dd) -> Dd {
    if x.hi() == 0.0 || is_tiny(x) {
        // ±0 keeps its sign.
        return x;
    }
    let (s, c) = sin_cos(x);
    s / c
}

/// `mag` with the sign of `x` (for the odd functions, which work on `|x|`).
fn with_sign_of(x: Dd, mag: Dd) -> Dd {
    if x.hi() < 0.0 { -mag } else { mag }
}

/// Above this `|x|` (beyond the stated domains `|x| ≤ 600`, below the overflow threshold of
/// `exp` at 709.78) `sinh` and `cosh` are `e^|x| / 2`, where `e^−|x|` is far below the format.
const HYPERBOLIC_LARGE: f64 = 700.0;

/// `e^a / 2 = (e^(a/2) / 2) · e^(a/2)` for large `a > 0` (no overflow before the result does);
/// `+∞` when the result overflows. Outside every stated domain; no stated bound.
fn half_exp_large(a: Dd) -> Dd {
    let h = exp(a.ldexp(-1));
    let r = h.ldexp(-1) * h;
    if r.is_finite() {
        r
    } else {
        Dd::from_f64(f64::INFINITY)
    }
}

/// `sinh(x) = sign(x) (E + E/(E + 1))/2` with `E = expm1(|x|)` (ADR-0008 table (a), row 3): all
/// terms positive, so nothing cancels, and `expm1` keeps the error relative near 0 (budget of
/// `REAL-DD-SINH-REL-ERR`). `e^|x|/2` above [`HYPERBOLIC_LARGE`].
pub(crate) fn sinh(x: Dd) -> Dd {
    if x.is_nan() || x.hi() == 0.0 || is_tiny(x) {
        // NaN in, NaN out; ±0 keeps its sign.
        return x;
    }
    let a = x.abs();
    let mag = if a.hi() > HYPERBOLIC_LARGE {
        half_exp_large(a)
    } else {
        let e = exp_m1(a);
        (e + e / (e + Dd::ONE)).ldexp(-1)
    };
    with_sign_of(x, mag)
}

/// `cosh(x) = (e + 1/e)/2` with `e = exp(|x|)` (ADR-0008 table (a), row 3): all terms positive
/// (budget of `REAL-DD-COSH-REL-ERR`). `e^|x|/2` above [`HYPERBOLIC_LARGE`].
pub(crate) fn cosh(x: Dd) -> Dd {
    if x.is_nan() {
        return x;
    }
    let a = x.abs();
    if a.hi() > HYPERBOLIC_LARGE {
        return half_exp_large(a);
    }
    let e = exp(a);
    (e + e.recip()).ldexp(-1)
}

/// Above this `|x|`, `tanh(x)` is `±1`: `1 − tanh|x| = 2/(e^(2|x|) + 1) < 2⁻¹¹⁴` there, below
/// 0.004 u² relative.
const TANH_SATURATION: f64 = 40.0;

/// `tanh(x) = sign(x) E/(E + 2)` with `E = expm1(2|x|)` (ADR-0008 table (a), row 3; the doubling
/// is exact), saturating to `±1` above [`TANH_SATURATION`]. No subtraction; `expm1` keeps the
/// error relative near 0 (budget of `REAL-DD-TANH-REL-ERR`).
pub(crate) fn tanh(x: Dd) -> Dd {
    if x.is_nan() || x.hi() == 0.0 || is_tiny(x) {
        return x;
    }
    let a = x.abs();
    let mag = if a.hi() > TANH_SATURATION {
        Dd::ONE
    } else {
        let e = exp_m1(a.ldexp(1));
        e / (e + Dd::TWO)
    };
    with_sign_of(x, mag)
}

/// Above `2^LARGE_ARG_EXP`, `asinh(x) = ln 2 + ln|x|` and `acosh(x) = ln 2 + ln x`: the neglected
/// terms are `±1/(4x²) < 2⁻¹²²`, far below the bound relative to a result above 42, and `x²` in
/// the general formulas would overflow above `2⁵¹¹`.
const LARGE_ARG_EXP: i32 = 60;

/// `ln 2 + ln a` for `a > 2^LARGE_ARG_EXP` (positive terms).
fn ln_twice(a: Dd) -> Dd {
    Dd::LN_2 + ln(a)
}

/// `asinh(x) = sign(x) ln_1p(|x| + x²/(1 + √(1 + x²)))` (ADR-0008 table (a), row 4): the argument
/// of `ln_1p` is formed from positive terms only, and `ln_1p` keeps the error relative near 0
/// (budget of `REAL-DD-ASINH-REL-ERR`); `ln 2 + ln|x|` for very large `|x|`.
pub(crate) fn asinh(x: Dd) -> Dd {
    if x.is_nan() || x.hi() == 0.0 || !x.is_finite() || is_tiny(x) {
        // NaN in, NaN out; ±0 and ±∞ are their own images, and so is a tiny argument.
        return x;
    }
    let a = x.abs();
    let mag = if a.hi() > m::ldexp(1.0, LARGE_ARG_EXP) {
        ln_twice(a)
    } else {
        let a2 = a * a;
        ln_1p(a + a2 / (Dd::ONE + (Dd::ONE + a2).sqrt()))
    };
    with_sign_of(x, mag)
}

/// `acosh(x) = ln_1p(t + √(t(t + 2)))` with `t = x − 1` (ADR-0008 table (a), row 4; `t(t + 2)` is
/// `2t + t²` with one operation fewer, positive terms). `t` is the only subtraction and is formed
/// from the exact input (budget of `REAL-DD-ACOSH-REL-ERR`); `ln 2 + ln x` for very large `x`.
pub(crate) fn acosh(x: Dd) -> Dd {
    if x.is_nan() || x < Dd::ONE {
        return Dd::from_f64(f64::NAN);
    }
    if !x.is_finite() {
        return x;
    }
    if x.hi() > m::ldexp(1.0, LARGE_ARG_EXP) {
        return ln_twice(x);
    }
    let t = x - Dd::ONE;
    ln_1p(t + (t * (t + Dd::TWO)).sqrt())
}

/// `atanh(x) = sign(x) ln_1p(2|x|/(1 − |x|))/2` (ADR-0008 table (a), row 4): `1 − |x|` from the
/// exact input is the only subtraction, the doubling and halving are exact, and `ln_1p` keeps the
/// error relative near 0 (budget of `REAL-DD-ATANH-REL-ERR`).
pub(crate) fn atanh(x: Dd) -> Dd {
    if x.is_nan() || x.hi() == 0.0 || is_tiny(x) {
        return x;
    }
    let a = x.abs();
    if a > Dd::ONE {
        return Dd::from_f64(f64::NAN);
    }
    if a == Dd::ONE {
        return with_sign_of(x, Dd::from_f64(f64::INFINITY));
    }
    with_sign_of(x, ln_1p(a.ldexp(1) / (Dd::ONE - a)).ldexp(-1))
}

/// 3, the divisor of the cube-root Newton step.
const THREE: Dd = Dd::from_normalized(3.0, 0.0);

/// `cbrt(x)`: one Newton step `y + (x/y² − y)/3` in double-word arithmetic from the binary64
/// seed `y = cbrt(hi)` of the portable `libm` path (ADR-0008 table (a), row 5). `y²` is formed
/// exactly (`two_prod`); the seed's relative error `e` leaves about `e²` (quadratic convergence);
/// `x/y² − y` cancels, but its error is absolute on the scale of `y` and is divided by 3 before it
/// is added (budget of `REAL-DD-CBRT-REL-ERR`). Odd by construction: the step runs on `|x|`.
pub(crate) fn cbrt(x: Dd) -> Dd {
    if x.is_nan() || x.hi() == 0.0 || !x.is_finite() {
        // NaN in, NaN out; ±0 and ±∞ are their own cube roots.
        return x;
    }
    let a = x.abs();
    let y = m::cbrt(a.hi());
    let (p, e) = crate::eft::two_prod(y, y);
    let y2 = Dd::from_normalized(p, e);
    let yd = Dd::from_f64(y);
    with_sign_of(x, yd + (a / y2 - yd) / THREE)
}

/// At and above this argument `2^x` overflows; below [`EXP2_UNDERFLOW`] it is `+0` (half the
/// smallest subnormal rounds to 0).
const EXP2_OVERFLOW: f64 = 1024.0;
const EXP2_UNDERFLOW: f64 = -1075.0;

/// `exp2(x) = 2ⁿ exp(f ln 2)` with `x = n + f` split exactly (`n` the nearest integer, `|f| ≤ ½`),
/// so the scaling by `2ⁿ` is exact and the product `f · ln 2` (double-word `ln 2`) enters `exp`
/// with weight `|f ln 2| ≤ 0.35` (ADR-0008 table (a), row 6; budget of `REAL-DD-EXP2-REL-ERR`).
pub(crate) fn exp2(x: Dd) -> Dd {
    if x.is_nan() {
        return x;
    }
    if x.hi() >= EXP2_OVERFLOW {
        return Dd::from_f64(f64::INFINITY);
    }
    if x.hi() < EXP2_UNDERFLOW {
        return Dd::ZERO;
    }
    let n = x.round();
    let f = x - n;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "n is an integer in [-1075, 1024] after the range checks above"
    )]
    let ni = n.hi() as i32;
    exp(f * Dd::LN_2).ldexp(ni)
}

/// `log2(x) = k + ln(m)/ln 2` from the exact reduction `x = 2ᵏ m` of [`ln`] (ADR-0008 table (a),
/// row 6): the integer part is exact, the series part `|ln(m)/ln 2| ≤ ½` is divided by the
/// double-word `ln 2` (budget of `REAL-DD-LOG2-REL-ERR`).
pub(crate) fn log2(x: Dd) -> Dd {
    if let Some(special) = ln_special(x) {
        return special;
    }
    let (k, series) = ln_reduce(x);
    let q = series / Dd::LN_2;
    if k == 0 { q } else { Dd::from_i32(k) + q }
}

/// `1/ln 10 = log₁₀ e` as a normalised double-word pair: the leading word is `LOG10_E` (correctly
/// rounded), the trailing word the rounded remainder (mpmath 1.2.1 at 400 bits); the pair is
/// within `2⁻¹¹⁰` relative of `1/ln 10`.
const INV_LN_10: Dd = Dd::from_normalized(core::f64::consts::LOG10_E, 1.098_319_650_216_765e-17);

/// `log10(x) = ln(x) · (1/ln 10)` with a double-word constant (ADR-0008 table (a), row 6; budget
/// of `REAL-DD-LOG10-REL-ERR`).
pub(crate) fn log10(x: Dd) -> Dd {
    let l = ln(x);
    if l.is_finite() { l * INV_LN_10 } else { l }
}

/// `√((1 − x)(1 + x))`, accurate near `|x| = 1`.
fn cofunction(x: Dd) -> Dd {
    ((Dd::ONE - x) * (Dd::ONE + x)).sqrt()
}

/// `asin(x)` for `|x| ≤ 1`.
pub(crate) fn asin(x: Dd) -> Dd {
    if x.hi() == 0.0 || is_tiny(x) {
        // ±0 keeps its sign; a tiny argument is its own image (issue #85).
        return x;
    }
    if x.abs() > Dd::ONE {
        return Dd::from_f64(f64::NAN);
    }
    atan2(x, cofunction(x))
}

/// `acos(x)` for `|x| ≤ 1`.
pub(crate) fn acos(x: Dd) -> Dd {
    if x.abs() > Dd::ONE {
        return Dd::from_f64(f64::NAN);
    }
    atan2(cofunction(x), x)
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "error-free transformations and special values have exact expected results"
)]
mod tests {
    use super::*;

    /// Special values and exact identities.
    ///
    /// Verifies: NUM-002
    #[test]
    fn special_values() {
        assert_eq!(exp(Dd::ZERO), Dd::ONE);
        assert_eq!(ln(Dd::ONE), Dd::ZERO);
        assert!(ln(Dd::from_f64(-1.0)).is_nan());
        assert_eq!(ln(Dd::ZERO).hi(), f64::NEG_INFINITY);
        assert_eq!(exp(Dd::from_f64(1.0e3)).hi(), f64::INFINITY); // lint: allow-literal(beyond the overflow threshold)
        assert_eq!(sin_cos(Dd::ZERO), (Dd::ZERO, Dd::ONE));
        assert!(asin(Dd::TWO).is_nan());
        let pi = atan2(Dd::ZERO, Dd::from_f64(-1.0));
        assert!((pi - Dd::PI).abs() <= Dd::EPSILON);
        let two = exp(Dd::LN_2);
        assert!((two - Dd::TWO).abs() <= Dd::EPSILON.scale(4.0));
    }
}

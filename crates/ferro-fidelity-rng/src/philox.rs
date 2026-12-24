// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Philox4x64 (Salmon, Moraes, Dror and Shaw 2011) and `SplitMix64`'s output function (ADR-0016,
//! Generator and Stream model and seeding).

/// Multiplier of counter word 0 (Salmon et al. 2011, section 5; ADR-0016 amendment 2026-12-23).
const M0: u64 = 0xD2E7_470E_E14C_6C93;
/// Multiplier of counter word 2.
const M1: u64 = 0xCA5A_8263_9512_1157;
/// Weyl constant added to key word 0 between rounds (the golden ratio).
const W0: u64 = 0x9E37_79B9_7F4A_7C15;
/// Weyl constant added to key word 1 between rounds (√3 − 1).
const W1: u64 = 0xBB67_AE85_84CA_A73B;

/// The high and low words of the exact 128-bit product `a·b`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the two halves of a 128-bit product, each exactly 64 bits by the shift and the mask"
)]
fn mulhilo(a: u64, b: u64) -> (u64, u64) {
    let p = u128::from(a) * u128::from(b);
    ((p >> 64) as u64, p as u64)
}

/// One Philox-4×64 round: two 64×64→128-bit products, xors with the key and a word permutation.
fn round(x: [u64; 4], k: [u64; 2]) -> [u64; 4] {
    let [x0, x1, x2, x3] = x;
    let (h0, l0) = mulhilo(M0, x0);
    let (h1, l1) = mulhilo(M1, x2);
    [h1 ^ x1 ^ k[0], l1, h0 ^ x3 ^ k[1], l0]
}

/// Philox4x64 with `rounds` rounds of a 256-bit counter (four words) under a 128-bit key (two
/// words): the key is bumped by the Weyl constants before every round but the first (`rounds − 1`
/// bumps). [`philox4x64_10`] is this with 10 rounds.
///
/// Exposed for the 7-round known answers of `tests/vectors/rng.toml` (ADR-0016 amendment
/// 2026-12-23, ROADMAP 9.2); not part of the supported API.
#[doc(hidden)]
#[must_use]
pub fn philox4x64_rounds(counter: [u64; 4], key: [u64; 2], rounds: u32) -> [u64; 4] {
    let mut x = counter;
    let mut k = key;
    for r in 0..rounds {
        if r != 0 {
            k = [k[0].wrapping_add(W0), k[1].wrapping_add(W1)];
        }
        x = round(x, k);
    }
    x
}

/// The block function Philox4x64-10: four 64-bit output words of a 256-bit counter under a
/// 128-bit key (ADR-0016, A1). Integer arithmetic only, bit-identical on every target (NUM-006).
#[must_use]
pub fn philox4x64_10(counter: [u64; 4], key: [u64; 2]) -> [u64; 4] {
    philox4x64_rounds(counter, key, 10)
}

/// `SplitMix64`'s increment γ (Steele, Lea and Flood 2014, `GOLDEN_GAMMA`).
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// `S(x)`: the first output of `SplitMix64` started from state `x`, the mixing function of
/// [`Key::from_seed`](crate::Key::from_seed): `z = x + γ`, then Stafford's Mix13 (the paper's
/// `mix64variant13`, as in S. Vigna's public-domain reference; ADR-0016 amendment 2026-12-23). A
/// bijection on 64-bit words.
///
/// Exposed for the `SplitMix64` rows of `tests/vectors/rng.toml`; not part of the supported API.
#[doc(hidden)]
#[must_use]
pub fn splitmix64_s(x: u64) -> u64 {
    let mut z = x.wrapping_add(GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

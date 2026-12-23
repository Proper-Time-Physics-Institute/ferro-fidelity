// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Unbiased integers in a range (ADR-0016, E1): Lemire 2019, Algorithm 5.

use crate::uniform::low64;
use crate::{RngError, Stream};

/// The rejection threshold `t = 2^64 mod s` of Lemire 2019, Algorithm 5 (its Lemma 4.1): a draw
/// whose 128-bit product `w·s` has its low 64 bits below `t` is rejected.
///
/// Exposed for the threshold rows of `tests/vectors/rng.toml` (ADR-0016 amendment, ROADMAP 9.3);
/// not part of the supported API.
///
/// # Errors
/// [`RngError::EmptyRange`] for `s = 0`.
#[doc(hidden)]
pub fn lemire_threshold(s: u64) -> Result<u64, RngError> {
    if s == 0 {
        return Err(RngError::EmptyRange);
    }
    // (2^64 − s) mod s = 2^64 mod s.
    Ok(s.wrapping_neg() % s)
}

/// An integer in `[0, s)` from the stream, every value with exactly the same probability (Lemire
/// 2019, Algorithm 5 with rejection). Takes one word, and one more per rejection (at most a
/// fraction `s/2^64` of draws).
///
/// # Errors
/// [`RngError::EmptyRange`] for `s = 0`, before the stream is touched.
pub fn below(stream: &mut Stream, s: u64) -> Result<u64, RngError> {
    let t = lemire_threshold(s)?;
    loop {
        let m = u128::from(stream.next_u64()) * u128::from(s);
        if low64(m) >= t {
            return Ok(low64(m >> 64));
        }
    }
}

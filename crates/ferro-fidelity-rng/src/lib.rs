// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Counter-based random numbers (layer L2, ADR-0016, DEP-017).
//!
//! **Generator.** [`philox4x64_10`]: Philox4x64-10 of Salmon, Moraes, Dror and Shaw (2011), a
//! 256-bit counter under a 128-bit key giving four 64-bit words per block, in integer arithmetic
//! only, so the words are bit-identical on every target (NUM-006, NUM-043).
//!
//! **Streams.** A [`Stream`] is a key and a starting counter; block `i` is
//! `philox4x64_10(counter + i, key)`, four words per block, in order. [`Stream::at`] positions a
//! stream at any word in O(1). The 256-bit counter wraps after `2^256` blocks without a panic. A
//! [`Key`] is formed directly ([`Key::new`]) or from a seed and a stream index by `SplitMix64`
//! ([`Key::from_seed`]); the two forms share one key space, so **use one key form per
//! application** (ADR-0016, C3).
//!
//! **Conversions** (exact, zero bias; ADR-0016, D1 as amended):
//!
//! * uniforms on `[0, 1)`, `(0, 1]` and `(0, 1)` ([`uniform`], [`uniform_open_closed`],
//!   [`uniform_open`], [`uniform_in`], word-level [`uniform_from_words`]): every value an exact
//!   dyadic rational, every value of the interval equally likely; f64 takes one word (53 bits, 52
//!   for the open interval), double-double two (106 bits, 105), f128 two (113 bits, 112). A
//!   double-double uniform just below 1 is the pair `(1.0, −2^-106)`: interval membership is a
//!   property of the full value, not of its leading word;
//! * integers in `[0, s)` ([`below`]): Lemire 2019, Algorithm 5 with rejection, exactly uniform;
//! * normal variates ([`normal_pair`], word-level [`normal_from_words`]): Box–Muller, trigonometric
//!   form, two words per pair in f64 and four in double-double.
//!
//! **Error bound and domain** (NUM-042): uniforms and integers are exact. Each normal output is
//! within a relative `4.0000001 u` (f64, `u = 2^-53`) or `257.13207 u²` (double-double,
//! `u² = 2^-106`) of the exact transform of its input uniforms (rows RNG-F64-NORMAL-REL-BOUND,
//! RNG-DD-NORMAL-REL-BOUND, from the registered rows of `ln`, `sqrt` and `sin_cos`); an exactly
//! zero output of the exact transform is computed as a zero of either sign. Computed outputs are
//! at most the exact tail `√(−2 ln 2^-p)` times `(1 + bound·u)` in magnitude (`p` = 53 or 106).
//! f128 gets the exact uniforms; its normal variates have no stated bound.
//!
//! **Determinism** (NUM-043): the word stream is a pure function of the key, the counter and the
//! position; the conversions follow fixed operation orders, and this crate's own source calls no
//! fused multiply-add ([`FMA_SITES`] is empty; `tests/num043_fma_sites.rs`). The double-double
//! arithmetic of `ferro-fidelity-real` uses the correctly rounded `fma` of its error-free product,
//! under that crate's rules; a correctly rounded `fma` gives the same bits on every target.
//!
//! **Not cryptographic.** The output is not suitable for keys, nonces or any security purpose.
//!
//! The crate is `no_std` without `alloc`, with the `std` and `libm` features of
//! `ferro-fidelity-real` (forwarded, changing no result), and builds for wasm32 (DEP-017). No
//! function panics or allocates (API-011).
//!
//! ```
//! use ferro_fidelity_rng::{below, normal_pair, uniform, Key, Stream};
//!
//! let mut s = Stream::new(Key::from_seed(42, 0), [0; 4]);
//! let u: f64 = uniform(&mut s);
//! assert!((0.0..1.0).contains(&u));
//! let k = below(&mut s, 6).unwrap();
//! assert!(k < 6);
//! let (z1, z2): (f64, f64) = normal_pair(&mut s);
//! assert!(z1.is_finite() && z2.is_finite());
//! ```

#![no_std]

// No `extern crate std` or `alloc`: nothing in this crate needs them, and the `std` feature only
// forwards to `ferro-fidelity-real/std`, changing no result.

mod integer;
mod normal;
mod philox;
mod stream;
mod uniform;

pub use ferro_fidelity_real::{DoubleDouble, Real};
pub use integer::below;
#[doc(hidden)]
pub use integer::lemire_threshold;
pub use normal::{normal_from_words, normal_pair};
pub use philox::philox4x64_10;
#[doc(hidden)]
pub use philox::{philox4x64_rounds, splitmix64_s};
pub use stream::{Key, Stream};
#[doc(hidden)]
pub use uniform::uniform_numerator;
pub use uniform::{
    Interval, uniform, uniform_from_words, uniform_in, uniform_open, uniform_open_closed,
};

/// The sites of the crate allowed to call a fused multiply-add (`mul_add`, `fma` or an FMA
/// intrinsic), each as `"<file under src/>::<enclosing fn>"` (NUM-043; ADR-0016, Determinism).
/// Empty: the crate fuses nothing, and a source check (`tests/num043_fma_sites.rs`, row
/// RNG-FMA-SITES-MISMATCHES) fails on any call. The list covers this crate's own source only: the
/// double-double arithmetic of `ferro-fidelity-real` fuses internally, under that crate's rules.
pub const FMA_SITES: &[&str] = &[];

/// An invalid input (API-011). Returned before the stream is changed.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RngError {
    /// [`below`] with `s = 0`.
    EmptyRange,
    /// A word-level conversion given fewer words than the backend takes.
    WordsShort,
    /// [`uniform_numerator`] with a width other than 53, 106 or 113 bits. Only that doc-hidden
    /// function, which exists for the registered rows, returns it; no supported function does.
    Unsupported,
}

impl core::fmt::Display for RngError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::EmptyRange => "empty range: s = 0",
            Self::WordsShort => "fewer words than the conversion takes",
            Self::Unsupported => "unsupported conversion width",
        })
    }
}

impl core::error::Error for RngError {}

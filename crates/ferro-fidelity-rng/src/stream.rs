// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Keys and streams (ADR-0016, B1 and C3).

use crate::philox::{philox4x64_10, splitmix64_s};

/// A 128-bit Philox key: the name of a stream (ADR-0016, C3).
///
/// Two forms: [`Key::new`] takes the key words directly; [`Key::from_seed`] derives them from a
/// seed and a stream index by `SplitMix64`. The two forms share one key space (`Key::new(S(s),
/// S(t))` equals `Key::from_seed(s, t)`), so **use one key form per application** (ADR-0016).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key {
    words: [u64; 2],
}

impl Key {
    /// The key with words `(k0, k1)`, unchanged (ADR-0016, C1).
    #[must_use]
    pub const fn new(k0: u64, k1: u64) -> Self {
        Self { words: [k0, k1] }
    }

    /// The key `(S(seed), S(stream))`, `S` the first output of `SplitMix64` started from the given
    /// state (ADR-0016, C2). Injective: distinct `(seed, stream)` pairs give distinct keys.
    #[must_use]
    pub fn from_seed(seed: u64, stream: u64) -> Self {
        Self::new(splitmix64_s(seed), splitmix64_s(stream))
    }

    /// The two key words.
    #[must_use]
    pub const fn words(self) -> [u64; 2] {
        self.words
    }
}

/// `counter + n` with carry across the four words, modulo `2^256` (ADR-0016, B1).
pub(crate) fn counter_add(counter: [u64; 4], n: u64) -> [u64; 4] {
    let mut out = counter;
    let mut carry = n;
    for w in &mut out {
        let (s, c) = w.overflowing_add(carry);
        *w = s;
        carry = u64::from(c);
        if carry == 0 {
            break;
        }
    }
    out
}

/// `counter − 1` modulo `2^256`.
fn counter_prev(counter: [u64; 4]) -> [u64; 4] {
    let mut out = counter;
    for w in &mut out {
        let (d, borrow) = w.overflowing_sub(1);
        *w = d;
        if !borrow {
            break;
        }
    }
    out
}

/// A stream of 64-bit words: the outputs of Philox4x64-10 on consecutive counters under one key,
/// four words per block, in order (ADR-0016, B1).
///
/// Block `i` of the stream is `philox4x64_10(counter₀ + i, key)`; the 256-bit counter adds with
/// carry across its words and wraps after `2^256` blocks without a panic. The word stream is a
/// pure function of the key, the starting counter and the position (NUM-043). Not suitable for any
/// cryptographic purpose.
///
/// Two streams are equal when they produce the same words from here on and report the same
/// [`Stream::position`]: equal keys, the same next word (its block counter and index in the block)
/// and equal positions. The cached block does not take part, so `Stream::at(key, counter, w)`
/// equals `Stream::new(key, counter)` after `w` words.
#[derive(Debug, Clone)]
pub struct Stream {
    key: [u64; 2],
    /// The counter of the next block to compute.
    next: [u64; 4],
    /// The current block.
    block: [u64; 4],
    /// Index of the next word of `block` (4: the block is used up).
    index: usize,
    /// Words taken since the stream's origin (wrapping).
    position: u64,
}

impl Stream {
    /// The stream of `key` from block `counter`, at word 0.
    #[must_use]
    pub const fn new(key: Key, counter: [u64; 4]) -> Self {
        Self {
            key: key.words,
            next: counter,
            block: [0; 4],
            index: 4,
            position: 0,
        }
    }

    /// The stream of `key` from block `counter`, positioned at word `word` in O(1): the next word
    /// is word `word` of the stream, as if `word` words had been taken from [`Stream::new`].
    #[must_use]
    pub fn at(key: Key, counter: [u64; 4], word: u64) -> Self {
        let mut s = Self::new(key, counter_add(counter, word / 4));
        let skip = usize::from(u8::try_from(word % 4).unwrap_or(0));
        if skip != 0 {
            s.refill();
            s.index = skip;
        }
        s.position = word;
        s
    }

    /// The block counter and the index within it of the next word (the logical state, without
    /// the cache).
    fn next_word(&self) -> ([u64; 4], usize) {
        if self.index >= 4 {
            (self.next, 0)
        } else {
            (counter_prev(self.next), self.index)
        }
    }

    /// The key of the stream.
    #[must_use]
    pub const fn key(&self) -> Key {
        Key::new(self.key[0], self.key[1])
    }

    /// The number of words taken since the stream's origin (`Stream::new`'s word 0), modulo
    /// `2^64`.
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    fn refill(&mut self) {
        self.block = philox4x64_10(self.next, self.key);
        self.next = counter_add(self.next, 1);
        self.index = 0;
    }

    /// The next word of the stream.
    pub fn next_u64(&mut self) -> u64 {
        if self.index >= 4 {
            self.refill();
        }
        let w = self.block.get(self.index).copied().unwrap_or(0);
        self.index += 1;
        self.position = self.position.wrapping_add(1);
        w
    }

    /// Fill `out` with the next words of the stream, in order (the same words as repeated
    /// [`Stream::next_u64`]).
    pub fn fill_u64(&mut self, out: &mut [u64]) {
        for w in out {
            *w = self.next_u64();
        }
    }
}

impl PartialEq for Stream {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
            && self.position == other.position
            && self.next_word() == other.next_word()
    }
}

impl Eq for Stream {}

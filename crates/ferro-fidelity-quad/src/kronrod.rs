// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The Gauss–Kronrod pairs and their committed double-word tables (ADR-0010 option B1, NUM-016).

use crate::kronrod_tables as t;

/// A Gauss–Kronrod pair `G_n K_(2n+1)` on `[−1, 1]` (ADR-0010).
///
/// `G_n` is exact for polynomials of degree at most `2n − 1` and `K_(2n+1)` for degree at most
/// `3n + 1` (Gonnet 2010, Section 2.4). The nodes and weights are committed tables
/// ([`KronrodPair::table`]), generated from 45-digit references by `tools/vectors_gen`
/// (ROADMAP sub-step 6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KronrodPair {
    /// 7 Gauss and 15 Kronrod points.
    G7K15,
    /// 10 Gauss and 21 Kronrod points.
    G10K21,
    /// 15 Gauss and 31 Kronrod points.
    G15K31,
    /// 20 Gauss and 41 Kronrod points.
    G20K41,
    /// 25 Gauss and 51 Kronrod points.
    G25K51,
    /// 30 Gauss and 61 Kronrod points.
    G30K61,
}

/// The committed table of a [`KronrodPair`]: every entry is the normalised double word
/// `(hi, lo)` nearest to its 45-digit reference (`|lo| ≤ ulp(hi)/2`, so `hi + lo` is within
/// `2⁻¹⁰⁶` relative of the reference; QUAD-GK-TABLE-ROUNDING). `f64` uses the leading words.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KronrodTable {
    /// The `2n + 1` Kronrod nodes `x_k ∈ (−1, 1)`, ascending.
    pub nodes: &'static [(f64, f64)],
    /// The complements `1 − |x_k|`, stored rather than computed (no cancellation near `±1`).
    pub complements: &'static [(f64, f64)],
    /// The `2n + 1` Kronrod weights.
    pub kronrod_weights: &'static [(f64, f64)],
    /// The `n` Gauss weights, on the Gauss nodes, which are the Kronrod nodes of odd index
    /// (0-based).
    pub gauss_weights: &'static [(f64, f64)],
}

impl KronrodPair {
    /// The six pairs of ADR-0010, by increasing order.
    pub const ALL: [Self; 6] = [
        Self::G7K15,
        Self::G10K21,
        Self::G15K31,
        Self::G20K41,
        Self::G25K51,
        Self::G30K61,
    ];

    /// `n`, the number of Gauss points.
    #[must_use]
    pub const fn gauss_points(self) -> usize {
        match self {
            Self::G7K15 => 7,
            Self::G10K21 => 10,
            Self::G15K31 => 15,
            Self::G20K41 => 20,
            Self::G25K51 => 25,
            Self::G30K61 => 30,
        }
    }

    /// `2n + 1`, the number of Kronrod points (the evaluations of one application of the pair).
    #[must_use]
    pub const fn kronrod_points(self) -> usize {
        2 * self.gauss_points() + 1
    }

    /// The committed double-word table of the pair.
    #[must_use]
    pub const fn table(self) -> KronrodTable {
        match self {
            Self::G7K15 => KronrodTable {
                nodes: &t::G7K15_NODES,
                complements: &t::G7K15_COMPLEMENTS,
                kronrod_weights: &t::G7K15_KRONROD_WEIGHTS,
                gauss_weights: &t::G7K15_GAUSS_WEIGHTS,
            },
            Self::G10K21 => KronrodTable {
                nodes: &t::G10K21_NODES,
                complements: &t::G10K21_COMPLEMENTS,
                kronrod_weights: &t::G10K21_KRONROD_WEIGHTS,
                gauss_weights: &t::G10K21_GAUSS_WEIGHTS,
            },
            Self::G15K31 => KronrodTable {
                nodes: &t::G15K31_NODES,
                complements: &t::G15K31_COMPLEMENTS,
                kronrod_weights: &t::G15K31_KRONROD_WEIGHTS,
                gauss_weights: &t::G15K31_GAUSS_WEIGHTS,
            },
            Self::G20K41 => KronrodTable {
                nodes: &t::G20K41_NODES,
                complements: &t::G20K41_COMPLEMENTS,
                kronrod_weights: &t::G20K41_KRONROD_WEIGHTS,
                gauss_weights: &t::G20K41_GAUSS_WEIGHTS,
            },
            Self::G25K51 => KronrodTable {
                nodes: &t::G25K51_NODES,
                complements: &t::G25K51_COMPLEMENTS,
                kronrod_weights: &t::G25K51_KRONROD_WEIGHTS,
                gauss_weights: &t::G25K51_GAUSS_WEIGHTS,
            },
            Self::G30K61 => KronrodTable {
                nodes: &t::G30K61_NODES,
                complements: &t::G30K61_COMPLEMENTS,
                kronrod_weights: &t::G30K61_KRONROD_WEIGHTS,
                gauss_weights: &t::G30K61_GAUSS_WEIGHTS,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_lengths_match_the_pair() {
        for p in KronrodPair::ALL {
            let tab = p.table();
            assert_eq!(tab.nodes.len(), p.kronrod_points());
            assert_eq!(tab.complements.len(), p.kronrod_points());
            assert_eq!(tab.kronrod_weights.len(), p.kronrod_points());
            assert_eq!(tab.gauss_weights.len(), p.gauss_points());
        }
    }
}

// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The Gauss–Kronrod rule on one segment and the globally adaptive Gauss–Kronrod driver
//! (ADR-0010 options C1, D1, F1, G1, H1; NUM-017, NUM-019, API-004).
//!
//! Globally adaptive subdivision as QUADPACK's QAG, described in Gonnet 2010, Section 2.4 (neither
//! QUADPACK's sources nor its book were opened): apply the pair to the whole interval (or to each
//! piece of an infinite one), then repeatedly bisect the segment with the largest error estimate.
//! The segments live in a binary max-heap inside a caller-supplied slice (no allocation); every
//! segment is described by offsets from the end of its piece that it is nearer to, so that the
//! distance of every node to that end is formed without cancellation.

use crate::kronrod::{KronrodPair, KronrodTable};
use crate::types::{Integrand, Options, Point, QuadResult, RuleSum, Termination};
use core::cmp::Ordering;
use ferro_fidelity_real::{Neumaier, Real};

/// The capacity of the internal segment array of [`integrate`] (ADR-0010, maintainer decision of
/// 2026-12-06): larger capacities go through [`integrate_with_workspace`].
pub const DEFAULT_CAPACITY: usize = 256;

/// The resolution factor of ADR-0010: a segment is not bisected once its half-width is at most
/// `2¹²·EPSILON` times the magnitude of its abscissae (plain closure on a finite piece) or of its
/// offset from its origin end (point closure, rays).
pub const RESOLUTION_FACTOR: f64 = 4096.0;

/// `2⁻⁹⁶⁰`: a segment with a smaller half-width is never bisected (ADR-0010).
pub const RESOLUTION_FLOOR: f64 = f64::from_bits(((1023 - 960) as u64) << 52);

/// The end of its piece from which a [`Segment`]'s offsets are measured (ADR-0010 G1).
///
/// On a ray (an infinite end), the piece is the variable `s ∈ (0, 1]` of the map
/// `x = a + (1 − s)/s` (or `x = b − (1 − s)/s`), whose lower end `s = 0` is the infinite end and
/// whose upper end `s = 1` is the finite one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SegmentOrigin {
    /// The whole piece (before its first bisection); offsets are not used.
    Whole,
    /// Offsets from the lower end of the piece (`a`, or `s = 0` on a ray).
    Lower,
    /// Offsets from the upper end of the piece (`b`, or `s = 1` on a ray).
    Upper,
}

/// One segment of the adaptive Gauss–Kronrod driver, an element of the caller's workspace of
/// [`integrate_with_workspace`] (ADR-0010 C1).
///
/// A workspace is any slice of segments, for example `[Segment::EMPTY; 1024]` or a `Vec`'s slice;
/// its contents on entry are ignored. After a run, the first [`QuadResult::subintervals`] entries
/// are the segments in use, as a binary max-heap on the error estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment<T> {
    piece: u8,
    origin: SegmentOrigin,
    u0: T,
    u1: T,
    value: T,
    estimate: T,
    difference: T,
    rounding: T,
}

impl<T: Real> Segment<T> {
    /// An unused segment (all values zero), to initialise a workspace.
    pub const EMPTY: Self = Self {
        piece: 0,
        origin: SegmentOrigin::Whole,
        u0: T::ZERO,
        u1: T::ZERO,
        value: T::ZERO,
        estimate: T::ZERO,
        difference: T::ZERO,
        rounding: T::ZERO,
    };

    /// The piece (0, or 1 for the second piece `[0, ∞)` of `(−∞, ∞)`).
    #[must_use]
    pub fn piece(&self) -> u8 {
        self.piece
    }

    /// The end from which [`Segment::offsets`] are measured.
    #[must_use]
    pub fn origin(&self) -> SegmentOrigin {
        self.origin
    }

    /// The offsets `(u0, u1)`, `u0 < u1`, of the segment from its origin end (`(0, 0)` for a
    /// whole piece).
    #[must_use]
    pub fn offsets(&self) -> (T, T) {
        (self.u0, self.u1)
    }

    /// The Kronrod value `K` of the segment.
    #[must_use]
    pub fn value(&self) -> T {
        self.value
    }

    /// The error estimate `E = |K − G| + ρ`.
    #[must_use]
    pub fn error_estimate(&self) -> T {
        self.estimate
    }

    /// `|K − G|`.
    #[must_use]
    pub fn difference(&self) -> T {
        self.difference
    }

    /// The rounding floor `ρ = (m + 2)·EPSILON·hw·Σ|w_k f(x_k)|`.
    #[must_use]
    pub fn rounding_floor(&self) -> T {
        self.rounding
    }

    /// True when `self` is taken before `other` from the heap: the larger error estimate, ties
    /// broken by piece, then by origin end, then by the smaller offset, so the order is total
    /// (ADR-0010).
    #[must_use]
    pub fn precedes(&self, other: &Self) -> bool {
        match Real::total_cmp(&self.estimate, &other.estimate) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => match (self.piece, self.origin).cmp(&(other.piece, other.origin)) {
                Ordering::Less => true,
                Ordering::Greater => false,
                Ordering::Equal => Real::total_cmp(&self.u0, &other.u0) == Ordering::Less,
            },
        }
    }
}

impl<T: Real> Default for Segment<T> {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// How a piece maps its variable to abscissae.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Kind<T> {
    /// `[a, b]` finite.
    Finite { a: T, b: T },
    /// `[a, ∞)` by `x = a + (1 − s)/s`; `end`: `a` is an end of the caller's interval (not the
    /// split point 0 of `(−∞, ∞)`).
    Upper { a: T, end: bool },
    /// `(−∞, b]` by `x = b − (1 − s)/s`.
    Lower { b: T, end: bool },
}

/// One piece: its map and its half-length `H` (`b/2 − a/2`, or `1/2` for a ray in `s`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Piece<T> {
    pub(crate) kind: Kind<T>,
    pub(crate) h: T,
}

/// The interval `[lo, hi]`, `lo < hi`, in one or two pieces.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry<T> {
    pub(crate) pieces: [Piece<T>; 2],
    pub(crate) count: usize,
}

impl<T: Real> Geometry<T> {
    pub(crate) fn new(lo: T, hi: T) -> Self {
        let half = T::HALF;
        let finite = (Real::is_finite(lo), Real::is_finite(hi));
        let one = |kind| Piece { kind, h: half };
        match finite {
            (true, true) => {
                let p = Piece {
                    kind: Kind::Finite { a: lo, b: hi },
                    h: Real::scale(hi, 0.5) - Real::scale(lo, 0.5),
                };
                Self {
                    pieces: [p, p],
                    count: 1,
                }
            }
            (true, false) => {
                let p = one(Kind::Upper { a: lo, end: true });
                Self {
                    pieces: [p, p],
                    count: 1,
                }
            }
            (false, true) => {
                let p = one(Kind::Lower { b: hi, end: true });
                Self {
                    pieces: [p, p],
                    count: 1,
                }
            }
            (false, false) => Self {
                pieces: [
                    one(Kind::Lower {
                        b: T::ZERO,
                        end: false,
                    }),
                    one(Kind::Upper {
                        a: T::ZERO,
                        end: false,
                    }),
                ],
                count: 2,
            },
        }
    }

    fn piece(&self, i: u8) -> Piece<T> {
        if i == 0 {
            self.pieces[0]
        } else {
            self.pieces[1]
        }
    }
}

/// `+∞` in place of a NaN that came from an overflow of non-NaN operands (double-double
/// arithmetic can turn an overflow into NaN).
pub(crate) fn overflow_to_inf<T: Real>(d: T) -> T {
    if Real::is_nan(d) {
        T::from_f64(f64::INFINITY)
    } else {
        d
    }
}

/// The half-width of a segment.
fn half_width<T: Real>(piece: &Piece<T>, s: &Segment<T>) -> T {
    match s.origin {
        SegmentOrigin::Whole => piece.h,
        _ => Real::scale(s.u1, 0.5) - Real::scale(s.u0, 0.5),
    }
}

/// One node of a segment: the point handed to `f`, and `s` on a ray (the Jacobian is `1/s²`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Node<T> {
    pub(crate) point: Point<T>,
    pub(crate) s: Option<T>,
}

/// The node `ξ` (with complement `c = 1 − |ξ|`) of segment `seg` (half-width `hw`) on `piece`,
/// or `None` when it is not strictly inside (with a plain closure: an abscissa equal to a finite
/// end; with a point closure: a distance not positive; with either: an abscissa not finite).
pub(crate) fn node<T: Real>(
    piece: &Piece<T>,
    seg: &Segment<T>,
    hw: T,
    xi: T,
    c: T,
    uses_distances: bool,
) -> Option<Node<T>> {
    let far = |u: T| overflow_to_inf((piece.h - u) + piece.h);
    let near = if xi < T::ZERO {
        seg.u0 + hw * c
    } else if xi > T::ZERO {
        seg.u1 - hw * c
    } else {
        Real::scale(seg.u0, 0.5) + Real::scale(seg.u1, 0.5)
    };
    // Distances to the lower and upper ends of the piece.
    let (to_lo, to_hi) = match seg.origin {
        SegmentOrigin::Whole => {
            if xi < T::ZERO {
                let d = hw * c;
                (d, far(d))
            } else if xi > T::ZERO {
                let d = hw * c;
                (far(d), d)
            } else {
                (hw, far(hw))
            }
        }
        SegmentOrigin::Lower => (near, far(near)),
        SegmentOrigin::Upper => (far(near), near),
    };
    let inf = T::from_f64(f64::INFINITY);
    let (point, s, inside) = match piece.kind {
        Kind::Finite { a, b } => {
            let x = if to_lo <= to_hi { a + to_lo } else { b - to_hi };
            let p = Point {
                x,
                to_a: to_lo,
                to_b: to_hi,
            };
            (p, None, a < x && x < b)
        }
        Kind::Upper { a, end } => {
            let off = to_hi / to_lo;
            let x = a + off;
            let p = Point {
                x,
                to_a: if end { off } else { inf },
                to_b: inf,
            };
            (p, Some(to_lo), !end || x > a)
        }
        Kind::Lower { b, end } => {
            let off = to_hi / to_lo;
            let x = b - off;
            let p = Point {
                x,
                to_a: inf,
                to_b: if end { off } else { inf },
            };
            (p, Some(to_lo), !end || x < b)
        }
    };
    let positive = point.to_a > T::ZERO && point.to_b > T::ZERO && s.is_none_or(|s| s > T::ZERO);
    let ok = Real::is_finite(point.x) && positive && (uses_distances || inside);
    ok.then_some(Node { point, s })
}

/// The table entry `(hi, lo)` in `T`.
fn entry<T: Real>(e: Option<&(f64, f64)>) -> T {
    e.map_or(T::ZERO, |&(h, l)| T::from_parts(h, l))
}

/// True when every node of `seg` is strictly inside its piece (checked before `f` is called).
fn nodes_inside<T: Real>(
    piece: &Piece<T>,
    seg: &Segment<T>,
    table: &KronrodTable,
    uses_distances: bool,
) -> bool {
    let hw = half_width(piece, seg);
    table.nodes.iter().zip(table.complements).all(|(x, c)| {
        node(
            piece,
            seg,
            hw,
            entry(Some(x)),
            entry(Some(c)),
            uses_distances,
        )
        .is_some()
    })
}

/// Why a rule application stopped early.
#[derive(Debug, Clone, Copy)]
enum Fault {
    /// A node is not strictly inside (nothing was evaluated).
    Outside,
    /// `f` returned NaN.
    Nan,
    /// `f` returned `±∞`, or the segment's sums overflowed.
    NonFinite,
}

/// The evaluation counter and the last abscissa.
#[derive(Debug, Clone, Copy)]
struct Counter<T> {
    evaluations: u32,
    last_x: T,
}

/// The result of one application of the pair on a segment (before the segment is stored).
#[derive(Debug, Clone, Copy)]
struct Application<T> {
    k: T,
    g: T,
    abs_sum: T,
}

/// Apply the pair on `seg`: fill its value, estimate, difference and floor. With `stop`, a NaN or
/// infinite value of `f` (or an overflow of the sums) stops at once with a [`Fault`]; without, it
/// propagates into the sums (the fixed rule).
fn apply<T: Real, I: Integrand<T>>(
    f: &mut I,
    piece: &Piece<T>,
    seg: &mut Segment<T>,
    table: &KronrodTable,
    counter: &mut Counter<T>,
    stop: bool,
) -> Result<Application<T>, Fault> {
    if !nodes_inside(piece, seg, table, I::USES_DISTANCES) {
        return Err(Fault::Outside);
    }
    let hw = half_width(piece, seg);
    let mut k = Neumaier::<T>::new();
    let mut g = Neumaier::<T>::new();
    let mut abs_sum = Neumaier::<T>::new();
    for (i, ((x, c), w)) in table
        .nodes
        .iter()
        .zip(table.complements)
        .zip(table.kronrod_weights)
        .enumerate()
    {
        let n = node(
            piece,
            seg,
            hw,
            entry(Some(x)),
            entry(Some(c)),
            I::USES_DISTANCES,
        )
        .ok_or(Fault::Outside)?;
        let fx = f.eval(&n.point);
        counter.evaluations = counter.evaluations.saturating_add(1);
        counter.last_x = n.point.x;
        if stop && Real::is_nan(fx) {
            return Err(Fault::Nan);
        }
        if stop && !Real::is_finite(fx) {
            return Err(Fault::NonFinite);
        }
        // The Jacobian 1/s² of a ray, applied as two divisions so that f = 0 stays 0.
        let v = n.s.map_or(fx, |s| (fx / s) / s);
        let wk: T = entry(Some(w));
        k.add(wk * v);
        abs_sum.add(Real::abs(wk * v));
        // The Gauss nodes are the Kronrod nodes of odd index.
        if i & 1 == 1 {
            let wg: T = entry(table.gauss_weights.get(i / 2));
            g.add(wg * v);
        }
    }
    let m = table.nodes.len();
    let (k, g, abs_sum) = (hw * k.total(), hw * g.total(), hw * abs_sum.total());
    let difference = Real::abs(k - g);
    let m_plus_2 = f64::from(u32::try_from(m + 2).unwrap_or(u32::MAX));
    let rounding = Real::scale(T::EPSILON, m_plus_2) * abs_sum;
    let estimate = difference + rounding;
    if stop && !(Real::is_finite(k) && Real::is_finite(estimate)) {
        return Err(Fault::NonFinite);
    }
    seg.value = k;
    seg.difference = difference;
    seg.rounding = rounding;
    seg.estimate = estimate;
    Ok(Application { k, g, abs_sum })
}

/// One application of the Gauss–Kronrod pair `pair` to `∫_a^b f` (ADR-0010, NUM-016): the
/// Kronrod sum `K` as a [`RuleSum`] and the Gauss value `G` (no error estimate: `|K − G|` is what
/// the adaptive driver makes of them).
///
/// The map is the one of the driver's first application: the half-length `H = b/2 − a/2`, nodes
/// at the distance `H·c_k` from the nearer end with the stored complements `c_k = 1 − |x_k|`; an
/// infinite interval by `x = a + (1 − s)/s` with the Jacobian `1/s²` (`(−∞, ∞)` split at 0, two
/// applications, `(−∞, 0]` first). The nodes are evaluated in ascending table order and both sums
/// are Neumaier's.
///
/// **Input rules** as [`gauss_legendre_rule`](crate::gauss_legendre_rule): `a > b` gives the
/// bitwise negation of `K` and `G` from the same points; `a == b` gives `+0` with no evaluation;
/// a NaN end, or a node not strictly inside the interval, gives NaN with no evaluation. A NaN or
/// infinite value of `f` propagates into the sums.
///
/// ```
/// use ferro_fidelity_quad::{KronrodPair, Real, gauss_kronrod_rule};
///
/// // ∫_0^1 x^22 dx = 1/23: degree 22 = 3n + 1 is within the degree of exactness of K15.
/// let (k, g) = gauss_kronrod_rule(|t: f64| Real::powi(t, 22), 0.0, 1.0, KronrodPair::G7K15);
/// assert_eq!(k.evaluations, 15);
/// assert!((k.value - 1.0 / 23.0).abs() < 1e-16);
/// assert!((g - 1.0 / 23.0).abs() > 1e-6); // G7 is exact only to degree 13
/// ```
pub fn gauss_kronrod_rule<T: Real, I: Integrand<T>>(
    mut f: I,
    a: T,
    b: T,
    pair: KronrodPair,
) -> (RuleSum<T>, T) {
    let nan = T::from_f64(f64::NAN);
    let invalid = (
        RuleSum {
            value: nan,
            abs_sum: nan,
            evaluations: 0,
        },
        nan,
    );
    if Real::is_nan(a) || Real::is_nan(b) {
        return invalid;
    }
    if a == b {
        let zero = RuleSum {
            value: T::ZERO,
            abs_sum: T::ZERO,
            evaluations: 0,
        };
        return (zero, T::ZERO);
    }
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let geometry = Geometry::new(lo, hi);
    let table = pair.table();
    let pieces = geometry.pieces.get(..geometry.count).unwrap_or(&[]);
    let all_inside = pieces
        .iter()
        .all(|p| nodes_inside(p, &Segment::EMPTY, &table, I::USES_DISTANCES));
    if !all_inside {
        return invalid;
    }
    let mut counter = Counter {
        evaluations: 0,
        last_x: nan,
    };
    let (mut k, mut g, mut abs_sum) = (T::ZERO, T::ZERO, T::ZERO);
    for p in pieces {
        let mut seg = Segment::EMPTY;
        let Ok(r) = apply(&mut f, p, &mut seg, &table, &mut counter, false) else {
            return invalid;
        };
        k += r.k;
        g += r.g;
        abs_sum += r.abs_sum;
    }
    let sign = |v: T| if a < b { v } else { -v };
    (
        RuleSum {
            value: sign(k),
            abs_sum,
            evaluations: counter.evaluations,
        },
        sign(g),
    )
}

/// The default evaluation budget `m(2C − 1)`, computed in `u64` and saturated to `u32::MAX`
/// (ADR-0010, NUM-019): the guaranteed bound of a run with `C` segments of `m` nodes, so that
/// with the default budget [`Termination::EvaluationBudget`] cannot occur.
#[must_use]
pub fn default_max_evals(pair: KronrodPair, capacity: usize) -> u32 {
    let m = u64::try_from(pair.kronrod_points()).unwrap_or(u64::MAX);
    let c = u64::try_from(capacity).unwrap_or(u64::MAX);
    let bound = m.saturating_mul(c.saturating_mul(2).saturating_sub(1));
    u32::try_from(bound).unwrap_or(u32::MAX)
}

/// Move the element at `i` up the max-heap `h`.
fn sift_up<T: Real>(h: &mut [Segment<T>], mut i: usize) {
    while i > 0 {
        let parent = (i - 1) / 2;
        let swap = matches!((h.get(i), h.get(parent)), (Some(c), Some(p)) if c.precedes(p));
        if !swap {
            break;
        }
        h.swap(i, parent);
        i = parent;
    }
}

/// Move the element at `i` down the max-heap `h`.
fn sift_down<T: Real>(h: &mut [Segment<T>], mut i: usize) {
    loop {
        let mut best = i;
        for child in [2 * i + 1, 2 * i + 2] {
            if matches!((h.get(child), h.get(best)), (Some(c), Some(b)) if c.precedes(b)) {
                best = child;
            }
        }
        if best == i {
            break;
        }
        h.swap(i, best);
        i = best;
    }
}

/// True when the top segment may not be bisected: its half-width is at or below the resolution
/// limit of ADR-0010, or a node of a child would not be strictly inside.
fn unresolvable<T: Real, I: Integrand<T>>(
    piece: &Piece<T>,
    top: &Segment<T>,
    children: &[Segment<T>; 2],
    table: &KronrodTable,
) -> bool {
    let hw = half_width(piece, top);
    let limit = match piece.kind {
        Kind::Finite { a, b } if !I::USES_DISTANCES => {
            let position = match top.origin {
                SegmentOrigin::Whole => Real::max(Real::abs(a), Real::abs(b)),
                SegmentOrigin::Lower => Real::max(Real::abs(a + top.u0), Real::abs(a + top.u1)),
                SegmentOrigin::Upper => Real::max(Real::abs(b - top.u0), Real::abs(b - top.u1)),
            };
            Real::scale(T::EPSILON, RESOLUTION_FACTOR) * position
        }
        _ => Real::scale(T::EPSILON, RESOLUTION_FACTOR) * top.u0,
    };
    hw <= limit
        || hw < T::from_f64(RESOLUTION_FLOOR)
        || !children
            .iter()
            .all(|c| nodes_inside(piece, c, table, I::USES_DISTANCES))
}

/// The two halves of `top` (offsets only).
fn bisect<T: Real>(piece: &Piece<T>, top: &Segment<T>) -> [Segment<T>; 2] {
    let child = |origin, u0, u1| Segment {
        piece: top.piece,
        origin,
        u0,
        u1,
        ..Segment::EMPTY
    };
    if top.origin == SegmentOrigin::Whole {
        [
            child(SegmentOrigin::Lower, T::ZERO, piece.h),
            child(SegmentOrigin::Upper, T::ZERO, piece.h),
        ]
    } else {
        let mid = Real::scale(top.u0, 0.5) + Real::scale(top.u1, 0.5);
        [
            child(top.origin, top.u0, mid),
            child(top.origin, mid, top.u1),
        ]
    }
}

/// Add `seg` to the heap `ws[..used]` (the caller has checked that there is room).
fn push<T: Real>(ws: &mut [Segment<T>], used: &mut usize, seg: Segment<T>) {
    if let Some(slot) = ws.get_mut(*used) {
        *slot = seg;
        *used += 1;
        sift_up(ws.get_mut(..*used).unwrap_or(&mut []), *used - 1);
    }
}

/// The adaptive driver on `[lo, hi]`, `lo < hi`.
fn drive<T: Real, I: Integrand<T>>(
    f: &mut I,
    lo: T,
    hi: T,
    o: &Options<T>,
    ws: &mut [Segment<T>],
) -> QuadResult<T> {
    let pair = o.pair_in_force();
    let table = pair.table();
    let m = u32::try_from(pair.kronrod_points()).unwrap_or(u32::MAX);
    let max_evals = o
        .max_evals
        .unwrap_or_else(|| default_max_evals(pair, ws.len()));
    let geometry = Geometry::new(lo, hi);
    let nan = T::from_f64(f64::NAN);
    let inf = T::from_f64(f64::INFINITY);
    let mut counter = Counter {
        evaluations: 0,
        last_x: nan,
    };
    let mut used: usize = 0;
    let result =
        |value: T, estimate: T, counter: &Counter<T>, used: usize, termination| QuadResult {
            value,
            error_estimate: estimate,
            tolerance: o.tol.tau(value),
            evaluations: counter.evaluations,
            max_evals,
            subintervals: u32::try_from(used).unwrap_or(u32::MAX),
            level: 0,
            last_x: counter.last_x,
            termination,
        };
    // The first application on every piece.
    let pieces = u32::try_from(geometry.count).unwrap_or(u32::MAX);
    if ws.len() < geometry.count {
        return result(nan, inf, &counter, 0, Termination::CapacityExhausted);
    }
    if m.saturating_mul(pieces) > max_evals {
        return result(nan, inf, &counter, 0, Termination::EvaluationBudget);
    }
    for i in 0..geometry.count {
        let index = u8::try_from(i).unwrap_or(u8::MAX);
        let piece = geometry.piece(index);
        let mut seg = Segment {
            piece: index,
            ..Segment::EMPTY
        };
        if !nodes_inside(&piece, &seg, &table, I::USES_DISTANCES) {
            return result(nan, inf, &counter, used, Termination::IntervalResolution);
        }
        if let Err(fault) = apply(f, &piece, &mut seg, &table, &mut counter, true) {
            return result(nan, inf, &counter, used, termination_of(fault));
        }
        push(ws, &mut used, seg);
    }
    loop {
        let heap = ws.get(..used).unwrap_or(&[]);
        let mut value = Neumaier::<T>::new();
        let mut estimate = Neumaier::<T>::new();
        for s in heap {
            value.add(s.value);
            estimate.add(s.estimate);
        }
        let (value, estimate) = (value.total(), estimate.total());
        // Finite segments whose sum overflows (to ±∞, or NaN in double-double): no further
        // bisection can make the sum finite, so the run stops (never `Converged` with a
        // non-finite value; ADR-0010 as amended in review of ROADMAP 6.3).
        if !(Real::is_finite(value) && Real::is_finite(estimate)) {
            let estimate = if Real::is_nan(estimate) {
                inf
            } else {
                estimate
            };
            return result(value, estimate, &counter, used, Termination::NonFiniteValue);
        }
        let stop = |t| result(value, estimate, &counter, used, t);
        if estimate <= o.tol.tau(value) {
            return stop(Termination::Converged);
        }
        let Some(&top) = heap.first() else {
            return stop(Termination::CapacityExhausted);
        };
        if top.difference <= top.rounding {
            return stop(Termination::RoundoffLimited);
        }
        let piece = geometry.piece(top.piece);
        let mut children = bisect(&piece, &top);
        if unresolvable::<T, I>(&piece, &top, &children, &table) {
            return stop(Termination::IntervalResolution);
        }
        if used >= ws.len() {
            return stop(Termination::CapacityExhausted);
        }
        if counter.evaluations.saturating_add(m.saturating_mul(2)) > max_evals {
            return stop(Termination::EvaluationBudget);
        }
        for child in &mut children {
            if let Err(fault) = apply(f, &piece, child, &table, &mut counter, true) {
                return result(value, estimate, &counter, used, termination_of(fault));
            }
        }
        // Replace the parent by the first child, then add the second.
        let [first, second] = children;
        if let Some(slot) = ws.first_mut() {
            *slot = first;
        }
        sift_down(ws.get_mut(..used).unwrap_or(&mut []), 0);
        push(ws, &mut used, second);
    }
}

/// The termination reason of a fault.
fn termination_of(fault: Fault) -> Termination {
    match fault {
        Fault::Outside => Termination::IntervalResolution,
        Fault::Nan => Termination::NanEncountered,
        Fault::NonFinite => Termination::NonFiniteValue,
    }
}

/// `∫_a^b f(x) dx` by the globally adaptive Gauss–Kronrod driver with the caller's workspace `ws`
/// as the segment store (ADR-0010 C1, D1, F1; NUM-017, NUM-019, API-004).
///
/// **Algorithm.** The pair [`Options::pair_in_force`] (G7K15 in f64, G15K31 in double-double) is
/// applied to the whole interval, or to each piece of an infinite one (`[a, ∞)` by
/// `x = a + (1 − s)/s`, `s ∈ (0, 1]`, with the Jacobian `1/s²` and `x − a` formed as `d/s` from
/// the distance `d = 1 − s`; `(−∞, b]` mirrored; `(−∞, ∞)` split at 0, `(−∞, 0]` first). Each
/// segment's estimate is `E = |K − G| + ρ` with `ρ = (m + 2)·EPSILON·hw·Σ|w_k f(x_k)|` (no
/// QUADPACK scaling). Then, each step: (1) `Î = Σ K_i` and `Ê = Σ E_i` by Neumaier summation over
/// the workspace in its order; (2) `Ê ≤ τ`: [`Termination::Converged`]; (3) the worst segment
/// (the heap top, ties broken by piece, origin end and offset) has `|K − G| ≤ ρ`:
/// [`Termination::RoundoffLimited`]; (4) it may not be bisected: its half-width is at most
/// `2¹²·EPSILON·max(|x_lo|, |x_hi|)` (plain closure on a finite piece) or `2¹²·EPSILON·u0` (point
/// closure, rays), or below `2⁻⁹⁶⁰`, or a node of a half would not be strictly inside:
/// [`Termination::IntervalResolution`]; (5) no free segment: [`Termination::CapacityExhausted`];
/// (6) the two halves would exceed the budget: [`Termination::EvaluationBudget`]; (7) otherwise
/// both halves are evaluated and replace it.
///
/// **Segments** are stored as offsets from the end of their piece that they are nearer to: the
/// first bisection of a piece gives `[0, H]` from `a` and `[0, H]` from `b`
/// (`H = b/2 − a/2`; `b − a` is never formed), and every node's distance to that end is
/// `u0 + hw·c_k` or `u1 − hw·c_k` with the stored complements `c_k = 1 − |x_k|`, so a point closure
/// ([`WithDistances`](crate::WithDistances)) sees the distance to a singular end to full relative
/// precision.
///
/// **Budget** (NUM-019): `p` pieces and capacity `C = ws.len()` allow at most `C − p` bisections,
/// so at most `m(2C − p)` evaluations; the default budget is `m(2C − 1)`
/// ([`default_max_evals`]), so that with the defaults the budget never stops a run. The counter
/// never exceeds the budget in force.
///
/// **Non-finite values.** A NaN or `±∞` from `f` stops the run at once with
/// [`Termination::NanEncountered`] or [`Termination::NonFiniteValue`] (as does an overflow of a
/// segment's sums), reporting the totals of the last complete state (value NaN and estimate `+∞`
/// if the first application failed) and the abscissa in `last_x`. When the segments are finite
/// but their sum `Î` or `Ê` is not (an overflow, for example two spikes each holding more than
/// half of `f64::MAX`), the run stops with [`Termination::NonFiniteValue`], reporting that
/// non-finite sum (an estimate that is NaN as `+∞`), instead of bisecting on. A workspace shorter than the
/// number of pieces gives [`Termination::CapacityExhausted`], a budget below the first
/// application [`Termination::EvaluationBudget`], both with no evaluation.
///
/// **Input rules** (API-004): `a > b` integrates over `[b, a]` from the same points and negates
/// the value bitwise (every other field unchanged); `a == b` gives `+0`, estimate 0 and
/// [`Termination::Converged`] with no evaluation; a NaN end gives [`Termination::InvalidInput`],
/// value NaN, with no evaluation. `f` is never evaluated at a finite end in distance terms (both
/// distances are positive) nor at an infinite abscissa. A plain closure only sees abscissae
/// distinct from the ends; with a point closure the abscissa `x` may round to a finite end (for
/// example on `[1, 1 + EPSILON]`), its distances still positive.
///
/// **Plain closures near a large finite end.** A plain closure is never evaluated at an abscissa
/// that rounds to a finite end, so nodes closer to an end than half an ulp of it cannot be used.
/// On a ray from a large finite end this happens at once: in f64, `∫_(10¹⁴)^∞ x⁻² dx` with a plain
/// closure stops with [`Termination::IntervalResolution`], value NaN and no evaluation (the
/// nodes near `s = 1` round to `a`), and `[4·10¹³, ∞)` stops with `IntervalResolution` after one
/// application with an estimate far above `τ`. The same happens on a finite interval whose
/// width is a few ulps of its ends. Such runs are reported, never `Converged`; pass the
/// integrand as a point closure ([`WithDistances`](crate::WithDistances)), which receives the
/// offset from the end exactly and is evaluated there.
///
/// After the run the first [`QuadResult::subintervals`] entries of `ws` are the segments in use
/// (a max-heap); `Î` and `Ê` are their Neumaier sums in that order. Same inputs, same `f`: the
/// same evaluation points and bit-identical results on every target (NUM-020).
///
/// ```
/// use ferro_fidelity_quad::{DoubleDouble, Options, Point, Real, Segment, WithDistances};
/// use ferro_fidelity_quad::integrate_with_workspace;
///
/// // ∫_1^3 dx/√((x − 1)(3 − x)) = π in double-double, with the distances to the ends.
/// let mut ws = vec![Segment::<DoubleDouble>::EMPTY; 1024];
/// let o = Options::with_tol(DoubleDouble::ZERO, DoubleDouble::from_f64(1e-20));
/// let f = WithDistances(|p: &Point<DoubleDouble>| Real::recip(Real::sqrt(p.to_a * p.to_b)));
/// let r = integrate_with_workspace(f, DoubleDouble::ONE, DoubleDouble::from_f64(3.0), &o, &mut ws);
/// assert!(r.converged());
/// assert!(Real::abs(r.value - DoubleDouble::PI) <= r.error_estimate);
/// ```
pub fn integrate_with_workspace<T: Real, I: Integrand<T>>(
    mut f: I,
    a: T,
    b: T,
    o: &Options<T>,
    ws: &mut [Segment<T>],
) -> QuadResult<T> {
    let nan = T::from_f64(f64::NAN);
    let pair = o.pair_in_force();
    let max_evals = o
        .max_evals
        .unwrap_or_else(|| default_max_evals(pair, ws.len()));
    let empty = |value: T, estimate: T, termination| QuadResult {
        value,
        error_estimate: estimate,
        tolerance: o.tol.tau(value),
        evaluations: 0,
        max_evals,
        subintervals: 0,
        level: 0,
        last_x: nan,
        termination,
    };
    if Real::is_nan(a) || Real::is_nan(b) {
        return empty(nan, T::from_f64(f64::INFINITY), Termination::InvalidInput);
    }
    if a == b {
        return empty(T::ZERO, T::ZERO, Termination::Converged);
    }
    if a < b {
        drive(&mut f, a, b, o, ws)
    } else {
        let r = drive(&mut f, b, a, o, ws);
        QuadResult {
            value: -r.value,
            ..r
        }
    }
}

/// `∫_a^b f(x) dx` by the globally adaptive Gauss–Kronrod driver with an internal array of
/// [`DEFAULT_CAPACITY`] = 256 segments on the stack (about 15 KiB in f64, 28 KiB in
/// double-double); see [`integrate_with_workspace`] for the algorithm, the reported fields and
/// the input rules, and for capacities above 256 (ADR-0010).
///
/// ```
/// use ferro_fidelity_quad::{Options, Real, Termination, integrate};
///
/// // ∫_0^1 t ln(1 + t) dt = 1/4 (Bailey, Jeyabalan & Li 2005, problem 1).
/// let r = integrate(|t: f64| t * Real::ln_1p(t), 0.0, 1.0, &Options::with_tol(0.0, 1e-12));
/// assert_eq!(r.termination, Termination::Converged);
/// assert!((r.value - 0.25).abs() <= r.error_estimate);
/// assert!(r.evaluations <= r.max_evals);
/// ```
pub fn integrate<T: Real, I: Integrand<T>>(f: I, a: T, b: T, o: &Options<T>) -> QuadResult<T> {
    let mut ws = [Segment::<T>::EMPTY; DEFAULT_CAPACITY];
    integrate_with_workspace(f, a, b, o, &mut ws)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolution_floor_is_two_to_the_minus_960() {
        assert_eq!(
            RESOLUTION_FLOOR.to_bits(),
            Real::powi(2.0_f64, -960).to_bits() // lint: allow-literal(2^-960, ADR-0010 resolution floor)
        );
        assert_eq!(
            RESOLUTION_FACTOR.to_bits(),
            Real::powi(2.0_f64, 12).to_bits() // lint: allow-literal(2^12, ADR-0010 resolution factor)
        );
    }

    #[test]
    fn default_budget_is_saturated() {
        assert_eq!(
            default_max_evals(KronrodPair::G7K15, DEFAULT_CAPACITY),
            15 * (2 * 256 - 1)
        );
        assert_eq!(
            default_max_evals(KronrodPair::G15K31, DEFAULT_CAPACITY),
            31 * (2 * 256 - 1)
        );
        assert_eq!(default_max_evals(KronrodPair::G30K61, usize::MAX), u32::MAX);
        assert_eq!(default_max_evals(KronrodPair::G7K15, 0), 0);
    }
}

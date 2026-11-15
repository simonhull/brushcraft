//! A finest preview made again after a landing from what it is, where that is what making it
//! from the store gives (the parent module's "Landing").
//!
//! # Why a landing need not replay
//!
//! A preview's point is its base's point `b` moved by every dab shown that moves it, in order:
//! `p = (((b + m₁) + m₂) + … + mₙ)` in `f32`, each move `mᵢ` a function of the point's pen-down
//! bits and the dab alone, and a dab that doesn't move the point left out. Once the oldest `k`
//! dabs have landed, the preview made from the store is `p' = ((b' + mₖ₊₁) + … + mₙ)`, `b'` the
//! store's point now. The sums aren't associative, so `p'` can't be had from `p` in general.
//! But where **`b'` is `b`, bit for bit, and none of the landed dabs moved the point**, the two
//! sums are the same additions in the same order: `p'` is `p`.
//!
//! That is nearly every point of a landing's tiles. A landing rounds a tile's corrections as it
//! writes them, but a vertex none of its dabs moved keeps its stored bits unless the tile's
//! scale grew, and so keeps its position; and the landing's tiles are every tile its dabs reach
//! and their neighbours, most of whose points lie outside every one of those dabs. So each
//! previewed tile keeps the block it was made from ([`Kept`]), and a landing compares: a point
//! whose base moved, or that a landed dab moved, is made again from the store's point by the
//! dabs still shown, and every other is left as it is. Nothing is assumed of what the landing
//! wrote: the store's bits are looked at, point by point.
//!
//! A point drawn as another stroke's preview draws it (the parent module's "Seams") isn't the
//! tile's own sum: it is made again, for the stitch that follows to draw the other's bits there
//! as it does after any remake.

use std::collections::HashSet;
use std::hash::BuildHasherDefault;

use brush::{Imprint, Smoothstep, draw_imprint_vertex};
use geom::{GatheredBlock, TileKey, Vec3};

use super::seams::{Place, PlaceHasher, place_of};
use super::{Tag, bounds_of, touches};
use crate::action::{Action, Draw};

/// What a finest preview made over the store keeps beside it, for a landing to make it again
/// from what it is ([`Standing`]).
///
/// **Valid while** the tile is shown by stroke `op` ([`super::Showing::Of`]), its preview in the
/// store the one made from `base` and moved since by every dab of `op` shown, and nothing else:
/// - `base` is the store's block the preview was gathered from, as [`super::gather`] read it, or
///   the block a landing last compared it with; `None` where that is the tile's pen-down block, bit
///   for bit (nothing its block reads had landed as it was gathered), which the store keeps beside
///   the preview: one copy serves both;
/// - `last` numbers the newest dab that moved a point of it, counting every dab the strokes have
///   shown from the first ([`super::Preview::number_of`]).
///
/// It is made as the preview is kept ([`super::Preview::keep`]), replaced as a landing makes the
/// preview again, and dropped wherever the tile stops being that stroke's preview: taken over by
/// a later stroke, cleared, lost, or handed to a remake, which gathers afresh. A landing that
/// finds none, or one of another stroke, or blocks that don't hold the same slots, makes the
/// preview from the store as before: nothing is ever shown that rests on a stale one.
#[derive(Debug)]
pub(super) struct Kept {
    /// The stroke whose preview it is of.
    pub(super) op: Tag,
    /// The store's block the preview's points were last made from; `None` if that is its
    /// pen-down block.
    pub(super) base: Option<GatheredBlock>,
    /// The number of the newest dab that moved a point of the preview.
    pub(super) last: u64,
    /// About the bytes it holds, its place in the previews' map included: worked out once.
    pub(super) bytes: usize,
}

impl Kept {
    /// What is kept of stroke `op`'s preview made from `base`, last moved by dab `last`.
    pub(super) fn new(op: Tag, base: Option<GatheredBlock>, last: u64) -> Self {
        let block = base.as_ref().map_or(0, block_bytes);
        let bytes = size_of::<TileKey>() + size_of::<Self>() + block;
        Self {
            op,
            base,
            last,
            bytes,
        }
    }
}

/// About the bytes `block`'s points take, from its sizes: no point is walked.
fn block_bytes(block: &GatheredBlock) -> usize {
    let rings = (0..4).filter_map(|c| block.corner(c));
    let ring_points: usize = rings.map(|ring| 1 + 2 * ring.valence()).sum();
    (block.padded().len() + ring_points) * size_of::<Vec3>()
}

/// The places a preview draws as another's: looked up at every point of a tile that has any.
type Places = HashSet<Place, BuildHasherDefault<PlaceHasher>>;

/// What making a preview again from what it is came to ([`Standing::settle`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Outcome {
    /// Not looked at yet.
    Unsettled,
    /// The blocks don't hold the same slots (never: all are gathered over the tile's region):
    /// nothing was changed, and the preview is made from the store.
    Unmatched,
    /// Every point is as it was: the store holds the preview already.
    Same,
    /// Some point changed: the preview is handed over again.
    Changed,
}

/// A finest preview being made again after a landing from what it is (see the module notes).
#[derive(Debug)]
pub(super) struct Standing<'a> {
    /// The tile.
    pub(super) key: TileKey,
    /// Its preview as the store held it, then as making it from the store gives it.
    pub(super) block: GatheredBlock,
    /// The store's block of it now, its ring gathered: its base from here on.
    pub(super) now: GatheredBlock,
    /// The block its preview was made from ([`Kept::base`]); `None` if that is `pen_down`.
    pub(super) base: Option<GatheredBlock>,
    /// Its pen-down block, which every point's move is weighed at.
    pub(super) pen_down: GatheredBlock,
    /// For a preview drawing another's bits at some points: its block of places and those places
    /// (the parent module's "Seams").
    pub(super) drawn_as: Option<(&'a GatheredBlock, &'a [Place])>,
    /// What it came to.
    pub(super) outcome: Outcome,
}

impl Standing<'_> {
    /// Makes the preview what gathering the store's tile and moving it by `shown` gives, bit for
    /// bit: `landed` are the dabs just landed, which its points were moved by until now, and
    /// `shown` those still shown, in order, both the preview's stroke's.
    ///
    /// A point is made again from the store's by `shown` if the store's point isn't its base's,
    /// a dab of `landed` moved it, or it draws another preview's bits; else it stands (module
    /// notes). The moves are [`super::move_by`]'s: the draw action's, weighed at the pen-down
    /// point, a point without a displacement keeping its bits, a point that isn't finite (or
    /// whose pen-down point isn't) left as the store has it.
    pub(super) fn settle(&mut self, landed: &[Imprint], shown: &[Imprint]) {
        let matched = self.block.same_slots(&self.now)
            && self
                .base
                .as_ref()
                .is_none_or(|base| self.block.same_slots(base))
            && self.block.same_slots(&self.pen_down)
            && self
                .drawn_as
                .is_none_or(|(places, _)| self.block.same_slots(places));
        if !matched {
            self.outcome = Outcome::Unmatched;
            return;
        }
        // A dab whose sphere the pen-down box misses moves no point of the tile.
        let bounds = bounds_of(&self.pen_down);
        let near = |dabs: &[Imprint]| -> Vec<Imprint> {
            let near = dabs.iter().filter(|dab| touches(bounds.as_ref(), dab));
            near.copied().collect()
        };
        let (landed, shown) = (near(landed), near(shown));
        let others: Places = self
            .drawn_as
            .map(|(_, places)| places.iter().copied().collect())
            .unwrap_or_default();
        let mut places = self.drawn_as.map(|(block, _)| block.points());
        let finite = |v: &Vec3| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
        let mut changed = false;
        let from = self.base.as_ref().unwrap_or(&self.pen_down);
        let points = self
            .block
            .points_mut()
            .zip(self.now.points())
            .zip(from.points().zip(self.pen_down.points()));
        for ((point, now), (base, at)) in points {
            // In step with the points, slot by slot.
            let place = places.as_mut().and_then(Iterator::next);
            let anothers = place
                .and_then(|place| place_of(*place))
                .is_some_and(|place| others.contains(&place));
            let weighed = finite(at);
            let at = [at.x, at.y, at.z];
            let stands = !anothers
                && now.to_bits() == base.to_bits()
                && !(weighed && landed.iter().any(|dab| weight(dab, at).is_some()));
            if stands {
                continue;
            }
            let mut moved = *now;
            if weighed {
                for dab in &shown {
                    if !finite(&moved) {
                        break;
                    }
                    if let Some(w) = weight(dab, at) {
                        let [x, y, z] = Draw::moved(dab, w);
                        moved = moved + Vec3::new(x, y, z);
                    }
                }
            }
            changed |= moved.to_bits() != point.to_bits();
            *point = moved;
        }
        self.outcome = if changed {
            Outcome::Changed
        } else {
            Outcome::Same
        };
    }
}

/// The displacement `dab` moves a point by whose pen-down position is `at`; `None` where it
/// moves it by none (out of its radius, on its rim, or of none at the falloff's edge).
fn weight(dab: &Imprint, at: [f32; 3]) -> Option<f32> {
    draw_imprint_vertex(&Smoothstep, dab, at).filter(|&w| w != 0.0)
}

#[cfg(test)]
#[expect(clippy::missing_panics_doc, reason = "tests panic to fail")]
mod tests;

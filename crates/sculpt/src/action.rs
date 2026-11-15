//! The action a dab carries out on the vertices it reaches: how it moves one, and how far it can.
//!
//! One action so far, [`Draw`]. A dab carries no action of its own yet ([`stroke::Dab`] has no
//! tag for one), so every dab is draw's, and the code that lands dabs, previews them and bounds
//! them names [`Draw`] where it would otherwise ask the dab.
//!
//! **The move and its span are one trait's.** Every path that moves a vertex by a dab (the finest
//! work, the previews shown ahead of it) takes the move from [`Action::moved`]; the bound on
//! where a stroke's dabs still to land can take a tile, which a later stroke relies on to skip the
//! tiles its reads can't reach ([`dab_span`]; the stroke-while-landing spec, "What a new stroke
//! reads"), takes [`Action::span`]. A read that trusts a span too small reads a stale tile and
//! nothing notices, so the span isn't a separate function to remember: an action can't be
//! written without one, beside the move it bounds. When dabs come to say their action,
//! [`dab_span`] dispatches on it as the landing does.

use brush::{Imprint, Smoothstep, draw_imprint_vertex, draw_move};
use store::Aabb;
use stroke::Dab;

use crate::apply::imprint_of;

/// How far a vertex can be moved along each axis.
///
/// The least of the move's components (each at most 0) and the most (each at least 0). Spans of
/// moves made one after another add up, axis by axis ([`add_span`]).
pub type Span = ([f64; 3], [f64; 3]);

/// Adds `part` to `sum`, axis by axis: the span of a move of span `sum` followed by one of span
/// `part`.
pub fn add_span(sum: &mut Span, part: Span) {
    let (low, high) = sum;
    let lows = low.iter_mut().zip(part.0);
    for (total, least) in lows {
        *total += least;
    }
    let highs = high.iter_mut().zip(part.1);
    for (total, most) in highs {
        *total += most;
    }
}

/// What an action does to a vertex a dab of it reaches, and the bound on it.
pub(crate) trait Action {
    /// The move of a vertex whose displacement by the dab `imprint` is `w` (the action's
    /// weighing of the vertex, [`brush::draw_imprint_vertex`] for draw): what its position
    /// changes by.
    fn moved(imprint: &Imprint, w: f32) -> [f32; 3];

    /// The span of every move the dab `imprint` can give a vertex: whatever the vertex and its
    /// weight, each component of [`Action::moved`] lies within it, the rounding of the `f32`
    /// arithmetic included. Never too small: a later stroke skips the tiles it says a dab can't
    /// take into a read's way.
    ///
    /// **What it assumes of the weighing,** which is done outside the trait (each path weighs a
    /// vertex itself, with [`brush::draw_imprint_vertex`] or [`brush::draw_imprint`], and hands
    /// the displacement to [`Action::moved`]): the displacement `w` a vertex is given is never
    /// larger in size than the dab's strength, nor of the other sign (`|w| ≤ |strength|`, up to
    /// the rounding the span allows for). A weighing that could give more (a falloff above 1,
    /// an alpha that amplifies) needs a span that says so.
    fn span(imprint: &Imprint) -> Span;

    /// The span of every move the dab `imprint` can give a vertex it gives at most `share` of its
    /// strength (0 to 1, [`Action::share_within`]; 1 for any vertex), measured along `direction`
    /// (any vector, of any length): the dot product of [`Action::moved`] with `direction` lies
    /// between the least (at most 0) and the most (at least 0) given, the rounding of the `f32`
    /// arithmetic included. Never too small, as [`Action::span`], which is this along each axis
    /// at the whole strength, and under the same assumption of the weighing.
    ///
    /// What it says that the axes' spans don't: which way a move goes. A move along a diagonal
    /// spans its whole length along every axis, and next to nothing across itself.
    fn span_along(imprint: &Imprint, direction: [f64; 3], share: f64) -> (f64, f64);

    /// The largest share of its strength, 0 to 1, that the dab `imprint` gives a vertex whose
    /// position, as the dab weighs it (at its stroke's pen-down), lies in the box `within`.
    /// Never too small, as the spans.
    ///
    /// **What it assumes of the weighing** besides what [`Action::span`] does: that a vertex
    /// is weighed by where it lies at the dab's stroke's pen-down alone, and never more than a
    /// vertex nearer the dab's centre is (a falloff that only falls, as the brush's are). A
    /// weighing by anything else (an alpha's pattern, the vertex's own normal) needs a share
    /// that says so: 1 is always right.
    fn share_within(imprint: &Imprint, within: &Aabb) -> f64;
}

/// The draw action: every vertex in the dab's sphere moves along the dab's normal, by the dab's
/// strength weighed by its falloff.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Draw;

impl Draw {
    /// How much nearer the dab's centre than a box's nearest point a dab's largest weight in
    /// the box is taken ([`Action::share_within`]), as a share of that distance and of the
    /// centre's largest coordinate (or 1): the distance of a vertex in the box, worked out in
    /// `f32` from coordinates that size, is off by some `1e-7` of them, a hundredth of this.
    const NEARER: f64 = 1e-5;
    /// How far past the exact bound the `f32` arithmetic of a move may land, as a share of the
    /// strength: the falloff's weight may round a few `1e-7` out of `0..=1`, and so may each
    /// product.
    const ROUNDING: f64 = 1e-6;
}

impl Action for Draw {
    #[inline]
    fn moved(imprint: &Imprint, w: f32) -> [f32; 3] {
        draw_move(imprint, w)
    }

    /// Draw's displacement of a vertex is the dab's strength times a weight between 0 and 1,
    /// and its move that displacement along the dab's normal: never against the strength's
    /// sign, never off the normal. So a move lies between nothing and the dab's whole move
    /// ([`Action::moved`] at the full strength, the very function, so the direction can't
    /// differ), component by component; the span is that, a little apart for the rounding.
    fn span(imprint: &Imprint) -> Span {
        let whole = Self::moved(imprint, imprint.strength).map(f64::from);
        let slack = Self::ROUNDING * f64::from(imprint.strength.abs());
        (
            whole.map(|part| part.min(0.0) - slack),
            whole.map(|part| part.max(0.0) + slack),
        )
    }

    /// A move is the dab's whole move ([`Action::moved`] at the full strength) times a weight
    /// between 0 and `share`, the same for its three components: so along `direction` it lies
    /// between nothing and that share of the whole move's length there. Each component may be
    /// off by the rounding [`Action::span`] allows it (a share of the whole strength, whatever
    /// the vertex's own), which `direction` weighs by its own components' sizes.
    fn span_along(imprint: &Imprint, direction: [f64; 3], share: f64) -> (f64, f64) {
        let whole = Self::moved(imprint, imprint.strength).map(f64::from);
        let along = dot(whole, direction) * share;
        let slack = Self::ROUNDING * f64::from(imprint.strength.abs()) * taxicab(direction);
        (along.min(0.0) - slack, along.max(0.0) + slack)
    }

    /// Draw weighs a vertex by its distance from the dab's centre, through the smoothstep
    /// falloff hardened ([`brush::draw_imprint_vertex`], what every path that lands or shows a
    /// dab weighs with), which never rises with the distance. So no vertex in the box is given
    /// more than a point at the box's least distance from the centre: the weight is taken
    /// there, at a distance a little less ([`Draw::NEARER`]) so that no rounding of a vertex's
    /// own distance, in `f32`, can put it nearer. The falloff's own rounding is the spans'
    /// ([`Draw::ROUNDING`]).
    ///
    /// The whole strength for a dab whose strength or radius isn't a positive, finite number,
    /// or where the share can't be said.
    fn share_within(imprint: &Imprint, within: &Aabb) -> f64 {
        let strength = imprint.strength.abs();
        let sized = strength.is_finite() && strength > 0.0 && imprint.radius.is_finite();
        if !sized {
            return 1.0;
        }
        let (low, high) = (within.min(), within.max());
        let sides = [(low.x, high.x), (low.y, high.y), (low.z, high.z)];
        let parts = imprint.center.iter().zip(sides);
        // From the centre to the box's nearest point, in `f64`.
        let to_box: Vec<f64> = parts
            .map(|(&at, (least, most))| f64::from(at.max(least).min(most)) - f64::from(at))
            .collect();
        let distance = to_box.iter().map(|part| part * part).sum::<f64>().sqrt();
        let size = imprint
            .center
            .iter()
            .fold(1.0_f64, |size, &at| size.max(f64::from(at.abs())));
        let nearer = distance.mul_add(1.0 - Self::NEARER, -(Self::NEARER * size));
        if nearer.is_nan() || nearer <= 0.0 {
            // At the centre, or as near as makes no difference (or not a number).
            return 1.0;
        }
        // A point that far from the centre, along the first axis: only the distance counts.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rounded to f32 as a vertex is; the distance was shortened by far more"
        )]
        let at = [
            imprint.center[0] + nearer as f32,
            imprint.center[1],
            imprint.center[2],
        ];
        let weighed = draw_imprint_vertex(&Smoothstep, imprint, at);
        let share = weighed.map_or(0.0, |w| f64::from(w.abs() / strength));
        if share.is_nan() { 1.0 } else { share.min(1.0) }
    }
}

/// The dot product of `a` and `b`.
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    let products = a.iter().zip(b).map(|(a, b)| a * b);
    products.sum()
}

/// The sizes of `v`'s components, summed: the most the dot product of `v` with a vector whose
/// components are each at most 1 in size can be.
fn taxicab(v: [f64; 3]) -> f64 {
    let sizes = v.iter().map(|part| part.abs());
    sizes.sum()
}

/// How far `dab` can move a vertex once it lands, along each axis: its action's span
/// (draw's, the one action a dab can be of; an action says its span beside its move).
///
/// A stroke's dabs still to land move a vertex by the sum of such moves ([`add_span`]): what a
/// later stroke bounds a tile's future by, before it is made.
///
/// A dab the brush can't apply (its landing fails at it, so it moves nothing) spans its strength
/// every way, and one whose strength isn't finite spans everything: a bound that can't be said
/// is no bound, and the tiles it reaches are all asked for.
#[must_use]
pub fn dab_span(dab: &Dab) -> Span {
    if let Ok(imprint) = imprint_of(dab) {
        return Draw::span(&imprint);
    }
    let strength = f64::from(dab.strength.abs());
    let every_way = if strength.is_finite() {
        strength
    } else {
        f64::INFINITY
    };
    ([-every_way; 3], [every_way; 3])
}

/// How far `dab` can move a vertex once it lands, measured along each of `directions`.
///
/// For each (any vector), the least (at most 0) and the most (at least 0) of the move's dot
/// product with it, its action's ([`dab_span`] is this along the axes, with no box).
///
/// `within` is the box of a tile's positions at the pen-down of the dab's stroke, where the dab
/// weighs them: the spans are then of the tile's vertices alone, which a dab whose centre lies
/// off the tile gives only a share of its strength (its falloff there, at most). `None` for any
/// vertex the dab reaches, the whole strength.
///
/// Summed over a stroke's dabs still to land, direction by direction, they bound a tile's
/// future as the axes' spans do, and say besides which way it goes: dabs raising a ridge along a
/// diagonal span the ridge's whole height along every axis, but next to nothing across the
/// diagonal, so a read beside the ridge is known not to reach it.
///
/// A dab the brush can't apply spans its strength every way, so along a direction that strength
/// times the sizes of the direction's components summed; one whose strength isn't finite spans
/// everything.
#[must_use]
pub fn dab_span_along<const N: usize>(
    dab: &Dab,
    directions: &[[f64; 3]; N],
    within: Option<&Aabb>,
) -> [(f64, f64); N] {
    if let Ok(imprint) = imprint_of(dab) {
        let share = within.map_or(1.0, |within| Draw::share_within(&imprint, within));
        return directions.map(|direction| Draw::span_along(&imprint, direction, share));
    }
    let strength = f64::from(dab.strength.abs());
    directions.map(|direction| {
        let every_way = if strength.is_finite() {
            strength * taxicab(direction)
        } else {
            f64::INFINITY
        };
        (-every_way, every_way)
    })
}

#[cfg(test)]
#[expect(clippy::missing_panics_doc, reason = "tests panic to fail")]
mod tests {
    use brush::draw_imprint_move;
    use geom::Vec3;

    use super::*;

    /// A small deterministic generator (xorshift64*), so the cases are the same every run.
    struct Rng(u64);

    impl Rng {
        /// The generator for `seed`.
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }

        /// A number in `0..1`.
        fn unit(&mut self) -> f32 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
            f32::from(u16::try_from(bits >> 48).expect("sixteen bits")) / 65_536.0
        }
    }

    /// A dab at `center` along `normal` (made a unit vector), of `radius` and `strength`.
    fn dab(center: [f32; 3], normal: [f32; 3], radius: f32, strength: f32) -> Dab {
        let length = normal.iter().map(|part| part * part).sum::<f32>().sqrt();
        Dab {
            position: center,
            normal: normal.map(|part| part / length),
            radius,
            strength,
            ..Dab::default()
        }
    }

    /// A number between `low` and `high`.
    fn between(rng: &mut Rng, low: f32, high: f32) -> f32 {
        low + (high - low) * rng.unit()
    }

    #[test]
    fn a_span_along_an_axis_is_the_axis_span_and_along_any_direction_holds_every_move() {
        let mut rng = Rng::new(7);
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for _ in 0..200 {
            let normal = [0, 1, 2].map(|_| between(&mut rng, -1.0, 1.0));
            let center = [0, 1, 2].map(|_| between(&mut rng, -1.0, 1.0));
            let strength = between(&mut rng, -0.05, 0.05);
            let placed = dab(center, normal, between(&mut rng, 0.01, 0.3), strength);
            let (least, most) = dab_span(&placed);
            let on_axes = dab_span_along(&placed, &axes, None);
            assert_eq!(on_axes.map(|(low, _)| low), least, "the axes' least");
            assert_eq!(on_axes.map(|(_, high)| high), most, "the axes' most");
            // A vertex in its sphere moves within the span along any direction.
            let imprint = imprint_of(&placed).expect("an imprint");
            let directions =
                [0, 1, 2, 3].map(|_| [0, 1, 2].map(|_| f64::from(between(&mut rng, -1.0, 1.0))));
            let spans = dab_span_along(&placed, &directions, None);
            for _ in 0..20 {
                let at = [0, 1, 2]
                    .map(|k: usize| center[k] + between(&mut rng, -1.0, 1.0) * placed.radius);
                let Some(moved) = draw_imprint_move(&Smoothstep, &imprint, at) else {
                    continue;
                };
                let checks = directions.iter().zip(spans);
                for (direction, (low, high)) in checks {
                    let along = dot(moved.map(f64::from), *direction);
                    assert!(
                        low <= along && along <= high,
                        "{placed:?} moves {at:?} by {along} along {direction:?}, outside \
                         {low} to {high}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_share_within_a_box_holds_every_vertex_in_it_and_falls_with_its_distance() {
        let mut rng = Rng::new(11);
        let mut partly = 0;
        for round in 0..400 {
            let center = [0, 1, 2].map(|_| between(&mut rng, -1.5, 1.5));
            let radius = between(&mut rng, 0.005, 0.3);
            let strength = between(&mut rng, -0.05, 0.05);
            let mut placed = dab(center, [0.3, -0.5, 0.8], radius, strength);
            // Every hardness, a disc's included.
            placed.hardness = [0.0, 0.3, 0.9, 0.999, 1.0][round % 5];
            let imprint = imprint_of(&placed).expect("an imprint");
            // A box somewhere about the centre, up to half a radius a side.
            let low = [0, 1, 2].map(|k: usize| center[k] + between(&mut rng, -1.0, 0.8) * radius);
            let high = [0, 1, 2].map(|k: usize| low[k] + between(&mut rng, 0.0, 0.5) * radius);
            let corners = [low, high].map(|[x, y, z]| Vec3::new(x, y, z));
            let within = Aabb::from_points(corners).expect("a box");
            let share = Draw::share_within(&imprint, &within);
            assert!((0.0..=1.0).contains(&share), "a share: {share}");
            partly += usize::from(share > 0.0 && share < 1.0);
            // The spans within the box are the whole spans' share, and their rounding.
            let direction = [[0.2, 0.9, -0.4]];
            let [(whole_low, whole_high)] = dab_span_along(&placed, &direction, None);
            let [(low_in, high_in)] = dab_span_along(&placed, &direction, Some(&within));
            assert!(whole_low <= low_in && high_in <= whole_high, "never more");
            // No vertex in the box is given more than the share, nor moved outside the spans:
            // the box's nearest point to the centre, which is given the most, and any other.
            let nearest = [0, 1, 2].map(|k: usize| center[k].max(low[k]).min(high[k]));
            let inside =
                (0..40).map(|_| [0, 1, 2].map(|k: usize| between(&mut rng, low[k], high[k])));
            let vertices: Vec<[f32; 3]> = std::iter::once(nearest).chain(inside).collect();
            for at in vertices {
                let Some(weighed) = draw_imprint_vertex(&Smoothstep, &imprint, at) else {
                    continue;
                };
                let given = f64::from(weighed.abs()) / f64::from(strength.abs());
                assert!(
                    given <= share + Draw::ROUNDING,
                    "{placed:?} gives the vertex at {at:?} {given} of its strength, more than \
                     the {share} of the box {within:?}"
                );
                let moved = Draw::moved(&imprint, weighed).map(f64::from);
                let along = dot(moved, direction[0]);
                assert!(
                    low_in <= along && along <= high_in,
                    "{along} of {low_in}..{high_in}"
                );
            }
        }
        assert!(partly > 100, "boxes given part of the strength: {partly}");
    }

    #[test]
    fn a_dab_that_cant_be_applied_spans_its_strength_every_way_whatever_the_box() {
        let within = Aabb::from_points([Vec3::new(5.0, 5.0, 5.0), Vec3::new(6.0, 6.0, 6.0)]);
        let within = within.expect("a box");
        let direction = [[1.0, -2.0, 0.5]];
        for strength in [f32::NAN, f32::INFINITY] {
            let wild = Dab {
                strength,
                normal: [0.0, 0.0, 1.0],
                radius: 0.1,
                ..Dab::default()
            };
            let [(low, high)] = dab_span_along(&wild, &direction, Some(&within));
            assert_eq!((low, high), (f64::NEG_INFINITY, f64::INFINITY));
        }
        let flat = Dab {
            strength: 0.25,
            normal: [0.0, 0.0, 1.0],
            radius: -1.0,
            ..Dab::default()
        };
        if imprint_of(&flat).is_err() {
            let [(low, high)] = dab_span_along(&flat, &direction, Some(&within));
            assert_eq!(
                (low, high),
                (-0.25 * 3.5, 0.25 * 3.5),
                "its strength every way"
            );
        }
    }
}

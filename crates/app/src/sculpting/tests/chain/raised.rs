//! A `Down` over a stroke that moved the surface far: raised it into a ridge several brush radii
//! high, or dug it as deep.
//!
//! The surface such a stroke leaves lies far from the surface as stored: the bound on where a
//! tile can lie says which way it went and how far its falloff takes it.

use super::*;
use crate::sculpting::over::{DIAGONALS, Region};

/// How many times the earlier stroke of these tests runs to and fro: its dabs pile up on the same
/// tiles.
const PASSES: u32 = 6;

/// The earlier stroke's strength, as a factor of the default, raising: with [`PASSES`] passes of
/// a 40 pixel brush, a ridge several radii of the later stroke's brush high.
const RAISED: f32 = 6.0;

/// The same, digging.
const DUG: f32 = -6.0;

/// Where the later stroke's pen comes down, on the earlier stroke's middle, and its first drag.
const PEN: ((f64, f64), (f64, f64)) = ((160.0, 105.0), (163.0, 105.5));

/// A stroke of `earlier`'s samples, drawn with a 40 pixel brush `factor` times as strong as the
/// default, its pen lifted, none of it landed, on a face of 4 × 4 tiles.
///
/// What a later stroke reads of it is kept up, no future is made ahead, and the brush is set to
/// the later stroke's: [`ORDINARY_RADIUS`] pixels, the default strength.
fn piled(epoch: Instant, factor: f32, earlier: &[PenSample]) -> Chain {
    let level = Level::new(BACKLOG_LEVEL).expect("a level");
    let config = StoreConfig::new(256 << 20, 1).with_display(level);
    let mut run = Chain::new(epoch, Some(config));
    let strong = |brush: &mut Sculpting, times: f32| {
        brush.strength_factor = times;
        brush.settings = brush.settings.clone().with_strength(strength(times));
    };
    strong(&mut run.brush, factor);
    run.frame(earlier);
    assert_eq!(run.ops().len(), 1, "the earlier stroke is under way");
    strong(&mut run.brush, 1.0);
    run.brush.set_radius(ORDINARY_RADIUS);
    run.prepare();
    run.brush.ahead.clear();
    run
}

/// The earlier stroke's samples: to and fro, then up.
fn piling() -> Vec<PenSample> {
    let mut samples = to_and_fro(PASSES);
    samples.push(sample(Phase::Up, ACROSS.0, 0.0));
    taken_up_to_now(samples)
}

/// The later stroke's samples: down at [`PEN`], its first drag, then on along the earlier stroke
/// and up.
fn later() -> Vec<PenSample> {
    let (at, then) = PEN;
    let on = (4..=10).map(|k| {
        let k = f64::from(k);
        sample(Phase::Drag, (at.0 + 3.0 * k, at.1 + 0.5 * k), 0.8)
    });
    let samples = [sample(Phase::Down, at, 0.8), sample(Phase::Drag, then, 0.8)];
    let up = sample(Phase::Up, (at.0 + 30.0, at.1 + 5.0), 0.0);
    let all = samples.into_iter().chain(on).chain(std::iter::once(up));
    taken_up_to_now(all.collect())
}

/// Asserts that the region each tile can lie in holds every position of its future, made now.
///
/// For every tile the strokes under way change ([`Moves::region`]): what a read that doesn't
/// reach the region relies on. Returns how many tiles' futures a dab touches.
fn assert_regions_hold_futures(run: &mut Chain, case: &str) -> usize {
    run.prepare();
    let moves = Moves::of(&run.brush.strokes);
    let changed: Vec<TileKey> = moves.tiles().copied().collect();
    let store = run.project.store();
    let chain = chain_of(&run.brush.strokes).expect("made by prepare");
    let futures = Futures::new(store, &run.brush.state, &chain).expect("a chain");
    let made = futures.futures_with_positions_of(store, &changed);
    let index = run.picker.index_mut();
    let mut touched = 0;
    let futures_made = changed.iter().zip(made);
    for (key, future) in futures_made {
        let (_, Some(positions)) = future.expect("a future") else {
            continue;
        };
        touched += 1;
        let region = moves.region(index, key).expect("a tile of the index");
        let (low, high) = region.corners;
        let slabs = region.along.iter().zip(DIAGONALS);
        for (&(least, most), [dx, dy, dz]) in slabs {
            let across = DVec3::new(dx, dy, dz);
            for p in &positions {
                let p = DVec3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z));
                let inside = p.x >= low.x
                    && p.y >= low.y
                    && p.z >= low.z
                    && p.x <= high.x
                    && p.y <= high.y
                    && p.z <= high.z;
                let at = p.dot(across);
                assert!(
                    inside && at >= least && at <= most,
                    "{case}, tile {key:?}: its future's point {p:?} isn't in its region \
                     {region:?} (across {across:?}: {at})"
                );
            }
        }
    }
    touched
}

#[test]
fn the_region_a_tile_can_lie_in_holds_its_future() {
    let mut ordinary = across_many_tiles(Some(ORDINARY_RADIUS));
    assert!(assert_regions_hold_futures(&mut ordinary, "ordinary") > 4);
    ordinary.cut();
    ordinary.land_some(40);
    assert!(assert_regions_hold_futures(&mut ordinary, "half landed") > 2);
    ordinary.brush.abandon();
    ordinary.close();

    let mut big = across_many_tiles(None);
    assert!(assert_regions_hold_futures(&mut big, "a big brush") > 10);
    big.brush.set_radius(ORDINARY_RADIUS);
    big.frame(&stroke(((150.0, 80.0), (170.0, 125.0)), 30));
    assert_eq!(big.ops().len(), 2, "begun over the first");
    assert!(assert_regions_hold_futures(&mut big, "two strokes") > 10);
    big.brush.abandon();
    big.close();

    for factor in [RAISED, DUG] {
        let mut run = piled(Instant::now(), factor, &piling());
        let case = format!("piled, strength {factor}");
        let touched = assert_regions_hold_futures(&mut run, &case);
        assert!(touched > 10, "{case}: tiles its dabs touch: {touched}");
        // Part of it landed: the regions are of the tiles as stored now.
        run.cut();
        run.land_some(20);
        let landing = format!("{case}, part landed");
        assert!(assert_regions_hold_futures(&mut run, &landing) > 10);
        // A stroke over it, begun and placed on its futures: the two together.
        run.frame(&later());
        assert_eq!(run.ops().len(), 2, "begun over the first");
        let both = format!("{case}, and a stroke over it");
        assert!(assert_regions_hold_futures(&mut run, &both) > 10);
        run.brush.abandon();
        run.close();
    }
}

#[test]
fn dabs_along_a_diagonal_are_bounded_across_it_and_by_their_falloff_at_the_tile() {
    // A dab along the diagonal of x and y: it spans its strength's share of each axis, and
    // nothing across the diagonal.
    let along = (0.5_f32).sqrt();
    let dab = Dab {
        position: [0.0, 0.0, 0.0],
        normal: [along, along, 0.0],
        radius: 0.1,
        strength: 0.02,
        ..Dab::default()
    };
    let mut reach = Reach::default();
    reach.count(&dab);
    let whole = f64::from(dab.strength);
    let ([lx, ly, lz], [hx, hy, hz]) = reach.span;
    let close = |a: f64, b: f64| (a - b).abs() < 1e-5 * whole;
    let on_axes = whole * f64::from(along);
    assert!(close(hx, on_axes) && close(hy, on_axes), "{:?}", reach.span);
    assert!(close(lx, 0.0) && close(ly, 0.0) && close(lz, 0.0) && close(hz, 0.0));
    // DIAGONALS' first two are (1, 1, 0), along the dab's normal, and (1, -1, 0), across it.
    let [(least, most), (across_least, across_most), ..] = reach.along;
    assert!(
        close(least, 0.0) && close(most, 2.0 * on_axes),
        "{least} {most}"
    );
    assert!(
        across_least <= 0.0 && across_most >= 0.0 && across_most - across_least < 1e-5 * whole,
        "across the diagonal the dab moves nothing: {across_least} {across_most}"
    );

    // The same dab counted on a tile whose box lies toward its rim: its falloff's share there.
    let tile_box = |from: f32, to: f32| {
        let corners = [Vec3::new(from, -0.01, -0.01), Vec3::new(to, 0.01, 0.01)];
        store::Aabb::from_points(corners).expect("a box")
    };
    let spanned = |within: &store::Aabb| {
        let mut of_tile = Reach::default();
        of_tile.count_within(&dab, within);
        of_tile.span.1[0]
    };
    let (under, halfway, rim, beyond) = (
        spanned(&tile_box(-0.02, 0.02)),
        spanned(&tile_box(0.05, 0.08)),
        spanned(&tile_box(0.09, 0.12)),
        spanned(&tile_box(0.11, 0.14)),
    );
    assert!(close(under, on_axes), "a tile under its centre: {under}");
    // Smoothstep at half the radius leaves half the strength.
    assert!(
        halfway >= 0.5 * on_axes && halfway < 0.51 * on_axes,
        "halfway to its rim: {halfway} of {on_axes}"
    );
    assert!(rim > 0.0 && rim < 0.03 * on_axes, "at its rim: {rim}");
    assert!(
        (0.0..1e-5 * whole).contains(&beyond),
        "past its rim, its rounding alone: {beyond}"
    );
}

#[test]
fn a_region_is_met_only_between_its_planes() {
    // A tile's box grown along the diagonal of x and y by 1: the grown box holds the corner
    // (1, 0), the region doesn't.
    let boxed = |low: f64, high: f64| (DVec3::new(low, low, 0.0), DVec3::new(high, high, 0.1));
    let (stored, corners) = (boxed(0.0, 0.1), boxed(0.0, 1.1));
    let mut along = [(f64::NEG_INFINITY, f64::INFINITY); DIAGONALS.len()];
    // Along (1, 1, 0) from the stored box's least to its most and the move's length more;
    // across it, (1, -1, 0), the stored box alone.
    along[0] = (stored.0.x + stored.0.y, stored.1.x + stored.1.y + 2.0);
    along[1] = (stored.0.x - stored.1.y, stored.1.x - stored.0.y);
    let region = Region { corners, along };
    let ball = |x: f64, y: f64, radius: f64| region.ball_meets(DVec3::new(x, y, 0.05), radius);
    assert!(ball(0.5, 0.5, 0.01), "on the diagonal");
    assert!(ball(1.05, 1.05, 0.01), "at its far end");
    assert!(
        !ball(1.0, 0.1, 0.01),
        "in the box's corner, off the diagonal"
    );
    assert!(
        ball(1.0, 0.1, 0.7),
        "a ball wide enough reaches the diagonal"
    );
    assert!(!ball(1.3, 1.3, 0.01), "past the box");
    let cast = |from: (f64, f64), to: (f64, f64)| {
        let origin = DVec3::new(from.0, from.1, 0.05);
        let direction = DVec3::new(to.0 - from.0, to.1 - from.1, 0.0);
        Ray::new(origin, direction).expect("a ray")
    };
    let crossing = cast((1.0, 0.0), (0.0, 1.0));
    assert!(region.ray_meets(&crossing, 1.0), "across the diagonal");
    assert!(!region.ray_meets(&crossing, 0.3), "stopping short of it");
    let through_the_corner = cast((0.6, 0.0), (1.1, 0.4));
    assert!(
        !region.ray_meets(&through_the_corner, 1.0),
        "off the diagonal"
    );
    assert!(
        ray_meets_box(&through_the_corner, 1.0, corners.0, corners.1),
        "which the box alone would count"
    );
}

//! A `Down` over a stroke that moved the surface far: raised it into a ridge several brush radii
//! high, or dug it as deep.
//!
//! The surface such a stroke leaves lies far from the surface as stored, so what a `Down` over
//! it reads (where its ray hits, the radius it freezes there, the tiles about that hit) can't be
//! told from the stored surface: the hover is routed on the futures as the `Down` is, the bound
//! on where a tile can lie says which way it went and how far its falloff takes it, and a `Down`
//! with no hover asks for its ray's futures before it reads about a hit.

use super::*;
use crate::sculpting::ahead::{Listing, grid_hit};
use crate::sculpting::over::{DIAGONALS, Region};

/// How many times the earlier stroke of these tests runs to and fro: its dabs pile up on the same
/// tiles.
const PASSES: u32 = 6;

/// The earlier stroke's strength, as a factor of the default, raising.
///
/// With [`PASSES`] passes of a 40 pixel brush, a ridge some ten radii of the later stroke's
/// brush high: four tenths of the sphere's radius, well short of the camera, which a stroke many
/// times as strong would raise the surface past.
const RAISED: f32 = 0.5;

/// The same, digging.
const DUG: f32 = -0.5;

/// Where the later stroke's pen comes down, on the earlier stroke's middle, and its first drag.
const PEN: ((f64, f64), (f64, f64)) = ((160.0, 105.0), (163.0, 105.5));

/// A stroke of `earlier`'s samples, drawn with a 40 pixel brush `factor` times as strong as the
/// default, its pen lifted, none of it landed, on a face of 4 × 4 tiles ([`piled_at`]).
fn piled(epoch: Instant, factor: f32, earlier: &[PenSample]) -> Chain {
    piled_at(BACKLOG_LEVEL, epoch, factor, earlier)
}

/// The level whose faces are 8 × 8 tiles: the earlier stroke changes over a hundred of them, of
/// which a later stroke with a small brush reads a dozen.
const FINE_LEVEL: u8 = 9;

/// A stroke of `earlier`'s samples, drawn with a 40 pixel brush `factor` times as strong as the
/// default, its pen lifted, none of it landed, on tiles of `level`.
///
/// What a later stroke reads of it is kept up, no future is made ahead, and the brush is set to
/// the later stroke's: [`ORDINARY_RADIUS`] pixels, the default strength.
fn piled_at(level: u8, epoch: Instant, factor: f32, earlier: &[PenSample]) -> Chain {
    let level = Level::new(level).expect("a level");
    let config = StoreConfig::new(512 << 20, 1).with_display(level);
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

/// How far the newest stroke's first dab lies from where the pen's ray through `at` hits the
/// surface as stored, in that dab's radii: how far the strokes before it move the surface there.
fn moved_in_radii(run: &mut Chain, at: (f64, f64)) -> f64 {
    let projector = ViewProjector::new(&run.camera.view(size()).expect("a view"));
    let screen = ScreenPoint::new(at.0, at.1).expect("a pixel");
    let ray = projector.ray(screen).expect("a ray");
    let mut surface = StoreSurface::new(run.project.store(), run.picker.index_mut());
    let stored = surface.raycast(&ray).expect("on the stored surface");
    surface.finish().expect("read");
    let newest = run.brush.strokes.last().expect("a stroke");
    let dab = newest.dabs.front().expect("its first dab");
    let [x, y, z] = dab.position;
    let center = DVec3::new(f64::from(x), f64::from(y), f64::from(z));
    let apart = center - stored.position;
    apart.dot(apart).sqrt() / f64::from(dab.radius)
}

/// Asserts that a `Down` at [`PEN`] after a hover there makes no future.
///
/// Over a stroke `factor` times the default's strength still to land whole: neither its routing
/// nor the step of its first drag makes one, every one it reads having been made as the pen
/// hovered; and the surface it began on lies far from the stored one.
fn assert_a_hover_leaves_nothing_to_make(factor: f32) {
    let mut run = piled(Instant::now(), factor, &piling());
    let (at, then) = PEN;
    run.hover(at);
    assert_eq!(run.brush.ahead.listing, Listing::About, "listed whole");
    assert!(run.brush.ahead.todo.is_empty(), "and made");
    let ahead = run.brush.ahead.tiles.len();
    assert!(ahead > 0, "futures are made as the pen hovers");
    run.assert_nothing_reserved();
    take_made();
    let down = sample(Phase::Down, at, 0.8);
    assert_eq!(run.route(&down), Route::Brush, "on the surface it leaves");
    assert!(run.routed_over(), "begun over the earlier stroke");
    assert_eq!(
        take_made(),
        0,
        "its routing makes no future ({ahead} ahead)"
    );
    let first = run.frame(&[down, sample(Phase::Drag, then, 0.8)]);
    assert!(first.dabs_shown > 0, "its first dab is shown: {first:?}");
    assert_eq!(run.ops().len(), 2, "over the earlier stroke");
    assert_eq!(
        take_made(),
        0,
        "its first drag makes no future ({ahead} ahead, {} installed)",
        run.installed().len()
    );
    let moved = moved_in_radii(&mut run, at);
    assert!(
        moved > 2.0,
        "the surface it began on lies far from the stored one: {moved:.2} radii"
    );
    run.brush.abandon();
    run.close();
}

#[test]
fn a_down_after_a_hover_over_a_raised_stroke_makes_no_future() {
    assert_a_hover_leaves_nothing_to_make(RAISED);
}

#[test]
fn a_down_after_a_hover_over_a_dug_stroke_makes_no_future() {
    assert_a_hover_leaves_nothing_to_make(DUG);
}

#[test]
fn the_futures_listed_under_a_hover_hold_what_a_down_there_reads() {
    // Over hits (on the ridge, down its side, at its foot, off it) and radii, the `Down` a
    // little beside the hover, as far as the list stands for: its routing, which begins the
    // stroke and installs its first drag's reach, makes no future.
    for factor in [RAISED, DUG] {
        let mut run = piled(Instant::now(), factor, &piling());
        let hovers = [
            (160.0, 105.0),
            (142.0, 102.0),
            (176.0, 107.5),
            (160.0, 112.0),
            (158.0, 96.0),
            (160.0, 125.0),
        ];
        let mut over_the_stroke = 0;
        for radius in [4.0_f32, ORDINARY_RADIUS, 14.0, 40.0] {
            run.brush.set_radius(radius);
            for at in hovers {
                run.hover(at);
                assert_eq!(run.brush.ahead.listing, Listing::About, "listed whole");
                let ahead = run.brush.ahead.tiles.len();
                run.assert_nothing_reserved();
                let beside = f64::from(radius) * 0.2;
                for (dx, dy) in [(0.0, 0.0), (beside, 0.0), (-beside * 0.7, beside * 0.7)] {
                    let down = sample(Phase::Down, (at.0 + dx, at.1 + dy), 0.8);
                    take_made();
                    let routed = run.route(&down);
                    let made = take_made();
                    let installed = match &run.brush.routed {
                        Some(Routed::Over(over)) => over.begun.installed.len(),
                        _ => 0,
                    };
                    assert_eq!(
                        made, 0,
                        "strength {factor}, radius {radius}, hover {at:?}, down {dx:.1} {dy:.1} \
                         beside it ({routed:?}): {made} futures made, {ahead} ahead, \
                         {installed} installed"
                    );
                    over_the_stroke += usize::from(installed > 0);
                    run.brush.unroute(&mut run.project);
                }
            }
        }
        assert!(
            over_the_stroke > 20,
            "Downs that read the stroke's futures: {over_the_stroke}"
        );
        run.brush.abandon();
        run.close();
    }
}

#[test]
fn on_finer_tiles_a_down_after_a_hover_makes_no_future() {
    // The stroke changes over a hundred tiles; a `Down` with a small brush reads a few tens of
    // them, where the stroke left them. The hover lists those first, and at most half as many
    // again (what it can't tell is out of the way before its future is made); then what only
    // the display previews of its first dabs read (here every display tile is drawn, the
    // coarsest too, so that is the rest). Neither the `Down`'s routing nor its first drag makes
    // a future. The drag is a quarter of a radius on, as far as a hover's list allows a `Down`
    // to stray.
    let earlier = piling();
    let hovers = [(160.0, 105.0), (145.0, 102.5), (178.0, 108.0)];
    for factor in [RAISED, DUG] {
        for at in hovers {
            for radius in [4.0_f32, ORDINARY_RADIUS] {
                let mut run = piled_at(FINE_LEVEL, Instant::now(), factor, &earlier);
                run.brush.set_radius(radius);
                let changed = run.brush.strokes.first().map_or(0, |piled| {
                    let remaining = piled.remaining.as_ref();
                    remaining.map_or(0, |remaining| remaining.reach.len())
                });
                assert!(changed > 100, "the stroke changes many tiles: {changed}");
                take_made();
                run.hover(at);
                let ahead = take_made();
                assert_eq!(ahead, run.brush.ahead.tiles.len(), "each made once");
                let own = run.brush.ahead.own;
                assert!(own > 0 && own < changed, "its own, not every tile: {own}");
                let on = f64::from(radius) * 0.25;
                let then = (at.0 + on * 0.9, at.1 + on * 0.3);
                let down = sample(Phase::Down, at, 0.8);
                assert_eq!(run.route(&down), Route::Brush);
                let routing = take_made();
                let first = run.frame(&[down, sample(Phase::Drag, then, 0.8)]);
                assert!(first.dabs_shown > 0, "its first dab is shown: {first:?}");
                let (step, installed) = (take_made(), run.installed().len());
                assert_eq!(
                    (routing, step),
                    (0, 0),
                    "strength {factor}, radius {radius}, at {at:?}: futures made by its routing \
                     and its first drag ({ahead} made ahead, {installed} installed, {changed} \
                     changed)"
                );
                assert!(
                    2 * own <= 3 * installed,
                    "strength {factor}, radius {radius}, at {at:?}: {own} futures listed for \
                     its own reads, of which it installed {installed} with its previews'"
                );
                run.brush.abandon();
                run.close();
            }
        }
    }
}

/// How the later stroke's pen comes down in [`drawn_over`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Coming {
    /// Once the earlier stroke has landed: the oracle.
    Waited,
    /// At once, with no hover before: every future it reads is made by its `Down`.
    Cold,
    /// After a hover that made every future listed.
    Hovered,
    /// After a hover cut short, every other future it listed made and no more: the `Down` finds
    /// some at hand and makes the rest.
    HalfHovered,
}

/// The later stroke's dabs and every tile once both strokes have landed.
///
/// The later stroke is drawn over an earlier one of strength `factor` as `coming` says. With
/// them, how many futures its `Down`'s routing and the step of its first drag made.
fn drawn_over(
    epoch: Instant,
    factor: f32,
    (earlier, later): (&[PenSample], &[PenSample]),
    coming: Coming,
) -> (Drawn, (usize, usize)) {
    let mut run = piled(epoch, factor, earlier);
    let (down, rest) = later.split_first().expect("a Down");
    let (drag, rest) = rest.split_first().expect("a drag");
    match coming {
        Coming::Waited => run.land_all(),
        Coming::Cold => {}
        Coming::Hovered => {
            run.hover(pixel_of(down));
        }
        Coming::HalfHovered => {
            run.hover(pixel_of(down));
            // As if the pen had come down before the rest was made: any of them may be
            // missing, and the `Down` makes what it lacks.
            let made: Vec<TileKey> = run.brush.ahead.tiles.keys().copied().collect();
            let lost = made.iter().step_by(2);
            for key in lost {
                run.brush.ahead.tiles.remove(key);
                run.brush.ahead.shapes.remove(key);
            }
            assert!(!run.brush.ahead.tiles.is_empty(), "some are at hand");
        }
    }
    take_made();
    assert_eq!(run.route(down), Route::Brush);
    let routing = take_made();
    run.frame(&[*down, *drag]);
    let first = take_made();
    let over = if coming == Coming::Waited { 1 } else { 2 };
    assert_eq!(run.ops().len(), over, "{coming:?}: the strokes under way");
    run.frame(rest);
    let rows = run.rows();
    run.land_all();
    ((rows, run.close()), (routing, first))
}

#[test]
fn a_stroke_over_a_raised_or_dug_stroke_places_the_dabs_of_waiting_however_its_pen_comes() {
    for factor in [RAISED, DUG] {
        let epoch = Instant::now();
        let (earlier, later) = (piling(), later());
        let both = (earlier.as_slice(), later.as_slice());
        let ((waited_rows, waited_tiles), _) = drawn_over(epoch, factor, both, Coming::Waited);
        let placed = waited_rows.last().map_or(0, Vec::len);
        assert!(placed > 5, "the later stroke places dabs: {placed}");
        for coming in [Coming::Cold, Coming::Hovered, Coming::HalfHovered] {
            let ((rows, tiles), made) = drawn_over(epoch, factor, both, coming);
            assert_eq!(
                rows.last(),
                waited_rows.last(),
                "strength {factor}, {coming:?}: the later stroke's dabs, bit for bit"
            );
            assert!(
                tiles == waited_tiles,
                "strength {factor}, {coming:?}: the same tiles, bit for bit"
            );
            match coming {
                Coming::Cold => {
                    assert!(made.0 > 0, "cold, its routing makes its futures");
                    assert_eq!(
                        made.1, 0,
                        "cold, its first drag's futures were made with its Down's"
                    );
                }
                Coming::Hovered => assert_eq!(made, (0, 0), "hovered, none is made"),
                Coming::HalfHovered => assert!(made.0 > 0, "half hovered, the rest is made"),
                Coming::Waited => {}
            }
        }
    }
}

#[test]
fn a_cold_down_over_a_piled_stroke_makes_about_the_futures_it_reads() {
    // What a `Down` reads is what one after a hover installs, each future's box known as it is
    // listed. A cold one knows only where each tile can lie: it makes more, but not the pile.
    for factor in [RAISED, DUG] {
        let epoch = Instant::now();
        let (earlier, later) = (piling(), later());
        let (down, rest) = later.split_first().expect("a Down");
        let drag = rest.first().expect("a drag");
        let read_by = |hovered: bool| -> (usize, usize, usize) {
            let mut run = piled(epoch, factor, &earlier);
            if hovered {
                run.hover(pixel_of(down));
            }
            take_made();
            assert_eq!(run.route(down), Route::Brush);
            run.frame(&[*down, *drag]);
            let made = take_made();
            let installed = run.installed().len();
            let changed = run.brush.strokes.first().map_or(0, |piled| {
                let remaining = piled.remaining.as_ref();
                remaining.map_or(0, |remaining| remaining.reach.len())
            });
            run.brush.abandon();
            run.close();
            (made, installed, changed)
        };
        let (_, read, changed) = read_by(true);
        let (made, installed, _) = read_by(false);
        assert_eq!(made, installed, "cold, each future installed is made once");
        assert!(read > 0, "a Down there reads futures");
        assert!(
            made <= 2 * read,
            "strength {factor}: a cold Down made {made} futures where one after a hover \
             installed {read}, of {changed} tiles the stroke changes"
        );
    }
}

#[test]
fn a_hover_over_strokes_still_landing_reserves_no_op_and_leaves_the_store_as_it_was() {
    let mut run = piled(Instant::now(), RAISED, &piling());
    let before = positions(&mut run.project);
    let (op, kept, rows) = {
        let store = run.project.store();
        (store.current_op(), store.pen_down_tiles(), run.rows())
    };
    for at in [(160.0, 105.0), (150.0, 103.0), (171.0, 110.0)] {
        run.hover(at);
        assert!(!run.brush.ahead.tiles.is_empty(), "futures are made there");
        assert!(run.brush.routed.is_none(), "nothing routed");
        run.assert_nothing_reserved();
        let store = run.project.store();
        assert_eq!(store.current_op(), op, "the earlier stroke's op is current");
        assert_eq!(store.reading_op(), None, "no reserved op's shapes are read");
        assert_eq!(store.pen_down_tiles(), kept, "no pen-down shape kept more");
    }
    assert_eq!(run.ops(), op.into_iter().collect::<Vec<_>>(), "one stroke");
    assert_eq!(run.rows(), rows, "its dabs as they were");
    assert!(
        positions(&mut run.project) == before,
        "every tile as it was, bit for bit"
    );
    run.brush.abandon();
    run.close();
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

#[test]
fn a_ray_through_a_seam_of_two_grids_hits_one_of_them() {
    // Two tiles of 3 × 3 vertices side by side, sharing the edge at x = 1, slanted so no
    // coordinate is round: a ray through the shared edge, through a vertex of it and through an
    // edge inside a tile hits a grid, as the surface's own raycast does.
    let grid = |from: f32| -> Vec<Vec3> {
        let rows = (0..3_u8).flat_map(|j| (0..3_u8).map(move |i| (f32::from(i), f32::from(j))));
        let points = rows.map(|(i, j)| {
            let (x, y) = (from + i * 0.5, j * 0.37);
            Vec3::new(x, y, 0.3 * x - 0.21 * y)
        });
        points.collect()
    };
    let (left, right) = (grid(0.0), grid(1.0));
    let down = |x: f64, y: f64| {
        let origin = DVec3::new(x + 0.3, y - 0.2, 2.0);
        let target = DVec3::new(x, y, 0.3 * x - 0.21 * y);
        Ray::new(origin, target - origin).expect("a ray")
    };
    let hits = |ray: &Ray| [&left, &right].map(|tile| grid_hit(ray, tile, 3));
    let on_the_seam = [
        (1.0, 0.1),
        (1.0, 0.37),
        (1.0, 0.555),
        (1.0, 0.0),
        (1.0, 0.74),
    ];
    for (x, y) in on_the_seam {
        let found = hits(&down(x, y));
        let nearest = found.into_iter().flatten().reduce(f64::min);
        let at = nearest.expect("a ray through the seam hits a tile");
        assert!((at - 1.0).abs() < 1e-5, "at the point aimed at: {at}");
    }
    // An edge and a vertex inside the left tile: hit there, and not on the right one.
    for (x, y) in [(0.5, 0.2), (0.5, 0.37), (0.25, 0.185)] {
        let [on_left, on_right] = hits(&down(x, y));
        assert!(
            on_left.is_some_and(|at| (at - 1.0).abs() < 1e-5),
            "{on_left:?}"
        );
        assert_eq!(on_right, None, "off the right tile");
    }
    // Off both, and a grid that isn't one.
    assert_eq!(hits(&down(2.5, 0.2)), [None, None]);
    assert_eq!(
        grid_hit(&down(0.5, 0.2), &left, 4),
        None,
        "not a grid of that side"
    );
}

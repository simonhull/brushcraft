//! The futures made ahead of a `Down`, while the pen hovers over strokes still landing, and
//! installed ahead of a pen drawing over them.
//!
//! "Warming under a hovering pen" in the module notes of [`super`]: the futures kept made
//! ([`Ahead`]), when they are listed and made ([`Sculpting::list_to_warm`],
//! [`Sculpting::make_ahead`]), which are listed, the hover routed on the futures as its `Down`
//! would be ([`Sculpting::list_ahead`], [`Aim`]), when they are let go
//! ([`Sculpting::keep_ahead`]), and the futures installed ahead of a drawing pen
//! ([`Sculpting::install_ahead`]).

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use geom::{TileKey, Vec3};
use render::camera::View;
use sculpt::{Future, Futures};
use store::{OpId, TileStore};
use stroke::{DVec3, Dab, Projector, REACH_RADII, Radius, Ray, ScreenPoint, SizeMode};

use super::over::{
    DisplayReads, FUTURES_TIME, Moves, Read, box_distance_squared, chain_of, display_reads,
    install_in_time, needed, needed_past, ray_meets_box, rounded_up, widened,
};
use super::{AHEAD_DABS, CATCH_UP_STARVED, Pending, Scene, Sculpting, StrokeOp, ViewProjector};
use crate::camera::Pixel;

/// How long the futures to make ahead wait for time the catch-up leaves before a batch of them
/// is made all the same, ahead of it ([`crate::frame::Brush::prepare`]).
///
/// The catch-up comes first: landing is what ends the strokes. But a `prepare` whose catch-up
/// takes all its time, call after call, still makes a batch of futures this often.
pub(super) const AHEAD_STARVED: Duration = CATCH_UP_STARVED;

/// How far a hovering pen moves, in brush radii, before the futures to make ahead are listed
/// again for where it is ([`Sculpting::list_to_warm`]).
///
/// Nearer than this, the list made for where it was stands: the futures kept and those still
/// to make are about the same tiles.
pub(super) const RELIST_RADII: f64 = 0.25;

/// How fast a hovering pen moves, in brush radii a second, past which no future is made ahead
/// for where it is: it is leaving, and the futures would be of a place it has left.
///
/// Ten times the stroke's reach a second: slower, the pen is still within reach of where the
/// list was made a tenth of a second on.
pub(super) const HOVER_FAST: f64 = 10.0 * REACH_RADII;

/// How long a tablet says nothing more of a hovering pen before the pen is taken to hold still,
/// however fast its last reports had it ([`HOVER_FAST`]).
///
/// A moving pen is reported every few milliseconds; a frame that finds the last report unchanged
/// may only have come sooner than the next one.
pub(super) const HOVER_SETTLED: Duration = Duration::from_millis(50);

/// The most futures kept made ahead of a `Down` ([`Ahead`]): those nearest the hovering pen.
///
/// A future is a tile's corrections and the positions they leave it at, some tens of kilobytes,
/// held beside the store's budget, so they are few; a `Down` reading more makes the rest as it
/// comes.
pub(super) const AHEAD_MOST: usize = 128;

/// The most tiles whose futures are made ahead that have the seams about them noted in one
/// `prepare` ([`Sculpting::note_seams_ahead`]).
///
/// The clock is looked at before each: a tile costs some tens of microseconds a preview about
/// it, the first time.
pub(super) const SEAMS_A_CALL: usize = 8;

/// How far about where a pen hovers its `Down` may hit the surface before the futures to make
/// ahead are listed again, in brush radii: what the list allows for
/// ([`Sculpting::list_ahead`]).
///
/// Twice [`RELIST_RADII`]: the list stands while the pen is within that of where it was made,
/// across the view, and a surface that slants from the view puts the hit as far again along it.
pub(super) const DOWN_RADII: f64 = 2.0 * RELIST_RADII;

/// How far the list of the futures to make ahead for where a pen hovers has got
/// ([`Sculpting::list_ahead`]): it is made in two parts, the second once the first is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Listing {
    /// The tiles along the pen's ray: those a raycast there reads, whose futures say where the
    /// ray hits the surface the strokes leave.
    #[default]
    Ray,
    /// Those are made, and the tiles about that hit are listed: every one is made, or in the
    /// list to make.
    About,
}

/// What is to be done of the futures made ahead, in one `prepare`
/// ([`Sculpting::list_to_warm`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Warming {
    /// Nothing: no pen hovers over strokes still landing, or every future listed is made.
    Nothing,
    /// Nothing now, the pen moving fast: the frame after looks again, when it may have slowed.
    /// It is no work a `prepare` has left (nothing is to be called again for it): frames come
    /// while the pen moves, and while the strokes' dabs are queued.
    Later,
    /// Futures are listed to make.
    Now,
}

/// The futures made ahead of a `Down`, under a hovering pen, off the pen's path (see "Warming
/// under a hovering pen" in the module notes).
///
/// The futures of every stroke under way as they were made, up to the newest (`after`): what a
/// stroke begun after that one reads, so its `Down` installs them without making them
/// ([`super::over::install`]), and knows each tile's box exactly ([`needed`]). They are kept beside
/// the strokes, not in the store: no op is reserved for a pen that only hovers.
///
/// **They stay right** while the stroke `after` is under way and nothing but the strokes' own
/// landing writes the store. What that rests on, all of it:
///
/// - **A future doesn't change as its strokes land:** it is what their landing leaves, however far
///   the landing has got (a stroke before `after` that ends has landed just that), bit for bit
///   ([`sculpt::Futures`], "Bit for bit").
/// - **None of the strokes places a dab more:** they are made only with every pen up, the strokes
///   sealed ([`Sculpting::list_to_warm`]).
/// - **The strokes under way change in four ways only:** a stroke begins, the newest (it reads
///   them, if it begins right after `after`); the oldest ends, every dab landed (its futures are
///   the tiles then); the oldest drops dabs, and ends in that call with every stroke after it
///   ([`Sculpting::take_later`]), `after` among them; or all go (an abandon). An op is never handed
///   out twice, so `after` names one stroke for good.
/// - **Nothing but landing writes corrections while strokes are under way,** and the store's
///   current op is the oldest stroke's the whole time: every edit of it is that stroke's, and no
///   other op begins before the strokes' own. A restore's strokes resume before any `Down`, and no
///   future is made while one waits to resume.
///
/// **They fail closed** where one of those doesn't hold. They are read only by a stroke begun
/// right after `after`, over a store that is the one they were made over and whose current op is
/// still the oldest stroke's ([`Ahead::of`]): anything that began or ended an op behind the
/// brush's back (a save moving the op off, another writer) leaves them unread. They are let go
/// once `after` is no longer under way ([`Sculpting::keep_ahead`]), and outright by every path
/// of the brush that isn't a stroke's own placing and landing: a restore's strokes taken on, a
/// save, a close, a flush, an abandon. **A path added later that writes corrections outside a
/// stroke's landing (undo and redo, above all) must let them go too** ([`Ahead::clear`]): no
/// tag of the store's says such a write happened.
#[derive(Debug, Default)]
pub(super) struct Ahead {
    /// The op of the newest stroke under way as they were made; `None` with none made.
    pub(super) after: Option<OpId>,
    /// The store they were made over; `None` with none made.
    pub(super) store: Option<store::StoreId>,
    /// Each tile's future, with its box.
    pub(super) tiles: BTreeMap<TileKey, Future>,
    /// The positions each of those futures leaves its tile at, row-major, for the tiles a dab
    /// touches: what the hover's ray is cast on, to list about its hit
    /// ([`Sculpting::hit_ahead`]). Read by nothing else: a stroke reads a future installed.
    pub(super) shapes: BTreeMap<TileKey, Vec<Vec3>>,
    /// The tiles listed for `target` whose futures couldn't be made: not tried again for it.
    /// The `Down` that reads one says why.
    pub(super) unmade: BTreeSet<TileKey>,
    /// The tiles whose futures were made for `target`: kept while its list stands, whatever a
    /// later listing of it reads (a guess that filled a batch and fell out of the list, a tile
    /// the list no longer reaches as the strokes land on), so none is made twice for one place.
    /// They are let go for another place, if nothing there could read them
    /// ([`Sculpting::list_about`]).
    pub(super) made_here: BTreeSet<TileKey>,
    /// Per display tile, the tiles the strokes still change that a later stroke's display
    /// preview of it reads ([`display_reads`]), once a list has asked for them
    /// ([`Sculpting::under_displays`]): made once for the strokes the futures are of, which only
    /// land on from there (a tile landed is passed over as the list is made).
    pub(super) under: Option<DisplayReads>,
    /// How many of `listed`, from its first, a `Down`'s own reads are: those after them are
    /// what only its first dabs' display previews read.
    pub(super) own: usize,
    /// How far the list for `target` has got.
    pub(super) listing: Listing,
    /// When the list for `target` was last made whole ([`Sculpting::list_about`]), and how many
    /// dabs the strokes under way had landed by then ([`Sculpting::landed`]): it is made again
    /// as they land on ([`Sculpting::list_to_warm`]).
    pub(super) listed_at: Option<(Instant, u64)>,
    /// What they were listed for: where the pen hovered, the view, and the brush's radius in
    /// pixels then.
    pub(super) target: Option<(Pixel, View, Radius)>,
    /// The tiles still to make for `target`, the next to make last.
    pub(super) todo: Vec<TileKey>,
    /// When a batch of them was last made; `None` if none was since they were let go.
    pub(super) made_at: Option<Instant>,
    /// The tiles listed for `target`, the nearest its hit first ([`Sculpting::list_ahead`]):
    /// those a `Down` there reads, whose futures are made, or to make.
    pub(super) listed: Vec<TileKey>,
    /// How many of `listed`, from its first, have had the seams about them noted ahead
    /// ([`Sculpting::note_seams_ahead`]) since they were listed.
    pub(super) seamed: usize,
}

impl Ahead {
    /// The futures made ahead that a stroke begun over `earlier` reads from `store`: those of
    /// exactly these strokes, the newest of them the one they were made up to, over this very
    /// store, its current op still the oldest stroke's (see [`Ahead`], "They fail closed").
    /// `None` otherwise, or if none is made: the stroke makes its own.
    pub(super) fn of(
        &self,
        store: &TileStore,
        earlier: &[Pending],
    ) -> Option<&BTreeMap<TileKey, Future>> {
        let newest = earlier.last().map(|stroke| stroke.op.id());
        let oldest = earlier.first().and_then(|stroke| match &stroke.op {
            StrokeOp::Begun(op) => Some(*op),
            StrokeOp::Reserved { .. } => None,
        });
        let theirs = newest.is_some() && newest == self.after;
        let unchanged =
            self.store == Some(store.id()) && oldest.is_some() && store.current_op() == oldest;
        (theirs && unchanged).then_some(&self.tiles)
    }

    /// Lets every future go, and what was listed.
    pub(super) fn clear(&mut self) {
        *self = Self::default();
    }
}

impl Sculpting {
    /// Lets the futures made ahead go once the stroke they were made up to is no longer under
    /// way (see [`Ahead`]): looked at as each step and each `prepare` begins.
    pub(super) fn keep_ahead(&mut self) {
        let after = self.ahead.after;
        let mut under_way = self.strokes.iter().map(|stroke| stroke.op.id());
        if !under_way.any(|op| Some(op) == after) {
            self.ahead.clear();
        }
    }

    /// How many dabs the strokes under way have landed, together: what tells a list of futures
    /// to make ahead that the surface as stored has moved since it was made ([`Ahead`]'s
    /// `listed_at`).
    pub(super) fn landed(&self) -> u64 {
        let landed = self.strokes.iter().map(|stroke| u64::from(stroke.landed));
        landed.sum()
    }

    /// Whether futures are to be made ahead of a `Down` where the pen hovers over the strokes
    /// under way (see "Warming under a hovering pen" in the module notes), listing them first
    /// where the pen has moved on, and listing on once the first part of a list is made
    /// ([`Sculpting::list_ahead`]).
    ///
    /// Only where a `Down` would begin over the strokes under way
    /// ([`Sculpting::route_on_futures`]) and what a later stroke reads of each is made, every pen
    /// up: their futures are final then. Not for a pen moving fast ([`HOVER_FAST`]): the list
    /// stands as it is, and the frame after looks again, when the pen may have slowed. The
    /// list is begun again only once the pen is a quarter of a radius from where it was made
    /// ([`RELIST_RADII`]), or the view or the radius changed; the futures made stay, those
    /// still near. Where it stands, whole and made, it is made again for the same place as the
    /// strokes land on, every [`AHEAD_STARVED`] at most: what a tile's bound reaches moves with
    /// the tile as stored, and a `Down` asks by the bound as it is then.
    pub(super) fn list_to_warm(&mut self, scene: &mut Scene<'_>) -> Warming {
        let Some((at, view)) = self.warm.wanted else {
            return Warming::Nothing;
        };
        let newest = self.strokes.last().map(|stroke| stroke.op.id());
        let over = newest.is_some() && self.restored.is_empty() && self.deferred.is_empty();
        let sealed = self.strokes.iter().all(|stroke| {
            let remaining = stroke.remaining.as_ref();
            remaining.is_some_and(|remaining| remaining.edits.is_sealed())
        });
        if !over || !sealed || self.pen_on_stroke() {
            return Warming::Nothing;
        }
        if self.warm.fast {
            return Warming::Later;
        }
        let theirs = Some(scene.project.store().id());
        if self.ahead.after != newest || self.ahead.store != theirs {
            self.ahead.clear();
            self.ahead.after = newest;
            self.ahead.store = theirs;
        }
        let radius = self.settings.radius();
        let stands = self.ahead.target.is_some_and(|(was, through, with)| {
            let gone = (at.x - was.x).hypot(at.y - was.y);
            through == view && with == radius && gone <= RELIST_RADII * f64::from(radius.get())
        });
        if !stands {
            self.ahead.target = Some((at, view, radius));
            self.ahead.listing = Listing::Ray;
            self.ahead.listed_at = None;
            self.ahead.unmade.clear();
            self.ahead.made_here.clear();
            self.list_ahead(scene, at);
        }
        // Where the list is made for: where the pen was as it was begun, while it stands.
        let aimed = self.ahead.target.map_or(at, |(was, ..)| was);
        // Its first part made, the list goes on about the hit that part's futures say.
        if self.ahead.todo.is_empty() && self.ahead.listing == Listing::Ray {
            self.list_ahead(scene, aimed);
        }
        // Whole and made, it is made again as the strokes land on, now and then: a tile whose
        // future isn't made is asked for by where it can lie, a box about the tile as it is
        // stored now, which their landing moves. What a `Down` would ask for by it now is
        // listed, and made, before the `Down` does.
        let landed = self.landed();
        let whole = self.ahead.todo.is_empty() && self.ahead.listing == Listing::About;
        let listed_at = self.ahead.listed_at;
        let stale =
            listed_at.is_some_and(|(made, then)| then != landed && made.elapsed() >= AHEAD_STARVED);
        if stands && whole && stale {
            self.list_ahead(scene, aimed);
        }
        if self.ahead.todo.is_empty() {
            Warming::Nothing
        } else {
            Warming::Now
        }
    }

    /// Makes futures listed ahead in the time a `prepare` has left before `deadline`, a call's
    /// futures time at most ([`FUTURES_TIME`]); none if this call made its batch first
    /// (`made_first`, the futures having waited long: [`AHEAD_STARVED`]). Returns whether some
    /// are still to make.
    pub(super) fn make_ahead_in_time(
        &mut self,
        scene: &mut Scene<'_>,
        made_first: bool,
        deadline: Instant,
    ) -> bool {
        if !made_first {
            let until = deadline.min(Instant::now() + FUTURES_TIME);
            self.make_ahead(scene, Some(until));
        }
        !self.ahead.todo.is_empty()
    }

    /// Makes the futures listed ahead ([`Sculpting::list_to_warm`]), a workers' batch together
    /// ([`TileStore::workers`]) on the store's workers: batches while the clock is before
    /// `until`, or with `None` exactly one, whatever the time.
    pub(super) fn make_ahead(&mut self, scene: &mut Scene<'_>, until: Option<Instant>) {
        if self.ahead.todo.is_empty() {
            return;
        }
        let store = scene.project.store();
        let futures = chain_of(&self.strokes).map(|chain| Futures::new(store, &self.state, &chain));
        let Some(Ok(futures)) = futures else {
            // Nothing more is listed for this place: a `Down` there says why.
            self.ahead.todo.clear();
            self.ahead.listing = Listing::About;
            return;
        };
        let mut owed = until.is_none();
        while !self.ahead.todo.is_empty()
            && (owed || until.is_some_and(|until| Instant::now() < until))
        {
            owed = false;
            let most = store.workers().max(1);
            let split = self.ahead.todo.len().saturating_sub(most);
            let batch = self.ahead.todo.split_off(split);
            #[cfg(test)]
            super::tests::count_made(batch.len());
            let made = futures.futures_with_positions_of(store, &batch);
            let made = batch.into_iter().zip(made);
            for (key, future) in made {
                // One that can't be made is left to the `Down` that reads it, which says why.
                let Ok((future, positions)) = future else {
                    self.ahead.unmade.insert(key);
                    continue;
                };
                self.ahead.tiles.insert(key, future);
                self.ahead.made_here.insert(key);
                if let Some(positions) = positions {
                    self.ahead.shapes.insert(key, positions);
                }
            }
            self.ahead.made_at = Some(Instant::now());
        }
        // The rays' futures made, the list goes on about the hit they say, in this call: so
        // there is more to make while the list isn't whole, and a call that asks says so.
        let listed_on = self
            .ahead
            .target
            .filter(|_| self.ahead.todo.is_empty() && self.ahead.listing == Listing::Ray);
        if let Some((at, ..)) = listed_on {
            self.list_ahead(scene, at);
        }
    }

    /// Lists futures to make ahead for a pen hovering at `at`: those a `Down` there reads
    /// ([`needed`]), the next part of the list each call, the futures the part before listed
    /// being made ([`Listing`]).
    ///
    /// **A `Down` is routed, and its stroke begun, on the surface the strokes leave**
    /// ([`Sculpting::route_on_futures`]), which may lie far from the surface as stored: a
    /// stroke that raised a ridge several brush radii high has the ray hit the ridge's top, the
    /// brush's radius frozen at that depth, and the first drag walk about that hit. So the
    /// hover is routed there too ([`Aim`]), with nothing reserved and nothing installed:
    ///
    /// 1. **Along the pen's ray** ([`Listing::Ray`], [`Sculpting::list_along`]): the tiles a
    ///    raycast there reads, up to the nearest hit known (none at first: the whole ray). Rays a
    ///    quarter of a radius to each side are listed with it ([`rays_about`]): the list stands
    ///    while the pen is that near ([`RELIST_RADII`]), and its `Down` casts its own ray.
    /// 2. **About the hit** ([`Listing::About`], [`Sculpting::list_about`]), once those are made:
    ///    the ray is cast on their shapes ([`Sculpting::hit_ahead`]), and the tiles within the
    ///    stroke's reach of its hit are listed ([`stroke::REACH_RADII`] radii, the radius the
    ///    `Down` would freeze there: the first drag's walk, which holds the first dab's area
    ///    normal, its previews' reads and the hit's normals), [`DOWN_RADII`] radii wider for a
    ///    `Down` that comes beside the hover.
    ///
    /// Each part is listed with the futures made so far at hand, so a tile whose future is made
    /// is asked for by where it is, not by where it might have gone, and the nearest the hit
    /// come first ([`Sculpting::nearest_first`]). After the stroke's own reads come those only
    /// the display previews of its first dabs make ([`Sculpting::under_displays`]).
    ///
    /// The list is a guess about what to make, never about what is right: a `Down` reads what
    /// it reads, takes what is made ahead only by the rule of [`Ahead::of`], and makes what it
    /// lacks. A raycast that fails lists nothing and says nothing: the `Down` reports what it
    /// meets.
    pub(super) fn list_ahead(&mut self, scene: &mut Scene<'_>, at: Pixel) {
        self.ahead.todo.clear();
        let Some(aim) = self.aim(scene, at) else {
            self.ahead.listing = Listing::About;
            return;
        };
        if self.ahead.listing == Listing::Ray {
            let todo = self.list_along(scene, &aim);
            if !todo.is_empty() {
                self.ahead.todo = todo;
                return;
            }
        }
        // Every future the rays read is made (or can't be): about the hit they say.
        self.list_about(scene, &aim);
    }

    /// What a `Down` at `at` is aimed at, as far as the futures made ahead say ([`Aim`]); `None`
    /// if the view casts no ray through `at`.
    fn aim(&self, scene: &mut Scene<'_>, at: Pixel) -> Option<Aim> {
        let projector = scene.projector;
        let pixels = f64::from(self.settings.radius().get());
        let rays = rays_about(&projector, at, RELIST_RADII * pixels);
        let pen = *rays.first()?;
        let (hit, as_stored) = self.hit_ahead(scene, &pen);
        Some(Aim {
            pen,
            rays,
            hit,
            as_stored,
            size: (pixels, self.settings.size_mode()),
            projector,
        })
    }

    /// Whether tile `key`'s future is neither made ahead nor known not to be makeable for
    /// where the pen hovers: it is still to make.
    fn lacking(&self, key: &TileKey) -> bool {
        !self.ahead.tiles.contains_key(key) && !self.ahead.unmade.contains(key)
    }

    /// `keys`, the nearest `aim`'s hit first.
    ///
    /// By how far each tile lies from the hit: its future's box if that is made, else the box
    /// it can lie in; then, as that is no distance for the tiles under the hit (nor for any,
    /// before the hit is known), by how far the tile as stored lies from the pen's ray.
    fn nearest_first(
        &self,
        scene: &mut Scene<'_>,
        aim: &Aim,
        keys: BTreeSet<TileKey>,
    ) -> Vec<TileKey> {
        let (store, index) = (&*scene.project.store(), &*scene.index);
        let made = self.ahead.of(store, &self.strokes);
        let moves = Moves::of(&self.strokes);
        let center = aim.hit.map(|hit| aim.pen.at(hit));
        let far = |key: &TileKey| -> (f64, f64) {
            let future = made.and_then(|made| made.get(key));
            let exact = future.and_then(Future::bounds).map(widened);
            let corners = exact.or_else(|| moves.grown(index, key));
            let from_hit = center.zip(corners).map_or(0.0, |(center, (low, high))| {
                box_distance_squared(center, low, high)
            });
            let stored = index.bvh().bounds(key).map(|bounds| bounds.aabb.centroid());
            let from_ray = stored.map_or(0.0, |narrow| {
                let [x, y, z] = [narrow.x, narrow.y, narrow.z].map(f64::from);
                let middle = DVec3::new(x, y, z);
                let off = middle - aim.pen.closest_to(middle);
                off.dot(off)
            });
            (from_hit, from_ray)
        };
        let mut keyed: Vec<((f64, f64), TileKey)> =
            keys.into_iter().map(|key| (far(&key), key)).collect();
        keyed.sort_by(|(a, _), (b, _)| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        keyed.into_iter().map(|(_, key)| key).collect()
    }

    /// The first part of a hover's list ([`Listing::Ray`]): the tiles `aim`'s rays read whose
    /// futures are still to make, the next to make last. None if every future the rays read is
    /// made.
    ///
    /// The rays read a few tiles, and the futures listed are made together, a workers' batch
    /// ([`TileStore::workers`]): so what is left of the batch is filled on a guess, with the
    /// tiles about the ray's hit as far as it is known yet (on the surface as stored, if no
    /// future says), nearest the ray first. Most of them the second part lists anyway.
    fn list_along(&self, scene: &mut Scene<'_>, aim: &Aim) -> Vec<TileKey> {
        let (workers, wanted, guessed) = {
            let (store, index) = (&*scene.project.store(), &*scene.index);
            let made = self.ahead.of(store, &self.strokes);
            let asked = |reads: &[Read]| {
                needed(store, index, &self.strokes, reads, made).unwrap_or_default()
            };
            let guess = aim.hit.or(aim.as_stored).map(|depth| aim.about(depth));
            let guessed = guess.map(|about| asked(&[about])).unwrap_or_default();
            (store.workers().max(1), asked(&aim.along()), guessed)
        };
        let room = AHEAD_MOST.saturating_sub(self.ahead.tiles.len());
        let mut todo = self.nearest_first(scene, aim, wanted);
        todo.retain(|key| self.lacking(key));
        todo.truncate(room);
        if todo.is_empty() {
            return todo;
        }
        let batch = workers.min(room);
        let fill = self.nearest_first(scene, aim, guessed);
        let fill: Vec<TileKey> = fill
            .into_iter()
            .filter(|key| self.lacking(key) && !todo.contains(key))
            .take(batch.saturating_sub(todo.len()))
            .collect();
        todo.extend(fill);
        todo.reverse();
        todo
    }

    /// The tiles the strokes under way still change that only the display previews of a stroke
    /// begun at `aim`'s hit read: those under the display tiles drawn above the tiles its first
    /// dab's sphere reads, and around them ([`display_reads`], kept until the futures made ahead
    /// are let go). None for a brush that shows no dab ahead, or with no hit to go by.
    ///
    /// A stroke's dabs are shown without them (a display preview whose futures aren't in stays
    /// the earlier stroke's until a `prepare` has made it this stroke's): but each is a workers'
    /// batch of futures that some `prepare` between the pen's frames then makes, and holds the
    /// frame after for. Made ahead, they go in as the dabs are shown.
    fn under_displays(&mut self, scene: &mut Scene<'_>, aim: &Aim) -> BTreeSet<TileKey> {
        let showing = self.preview.is_some();
        let Some(depth) = aim.hit.or(aim.as_stored).filter(|_| showing) else {
            return BTreeSet::new();
        };
        let drawn = scene.drawn;
        let (store, index) = (&*scene.project.store(), &*scene.index);
        let center = aim.pen.at(depth);
        let radius = (1.0 + DOWN_RADII) * aim.frozen(depth);
        let dab = Read::Ball {
            center,
            radius: rounded_up(center, radius),
        };
        let made = self.ahead.of(store, &self.strokes);
        let reached = needed(store, index, &self.strokes, &[dab], made).unwrap_or_default();
        let above = reached.iter().flat_map(sculpt::display_ancestors);
        let displays: BTreeSet<TileKey> = above.filter(|display| drawn.draws(display)).collect();
        if displays.is_empty() {
            return BTreeSet::new();
        }
        let strokes = &self.strokes;
        let under = self
            .ahead
            .under
            .get_or_insert_with(|| display_reads(store, strokes));
        let moves = Moves::of(strokes);
        let read = displays.iter().filter_map(|display| under.get(display));
        let still = read.flatten().filter(|key| moves.changed(key));
        still.copied().collect()
    }

    /// The second part of a hover's list ([`Listing::About`]), which makes it whole: the tiles
    /// `aim`'s rays and a stroke begun at its hit read, the nearest the hit first, then those
    /// only its first dabs' display previews read ([`Sculpting::under_displays`]); those whose
    /// futures aren't made to make.
    ///
    /// At most [`AHEAD_MOST`] futures are kept, and none is let go while half that are: a pen
    /// that comes back finds them, and none is made twice. Past that, those made for another
    /// place that nothing here could read, wherever their futures lie, are let go (a hover that
    /// wanders keeps what is still near); the others are kept, read or not, and so are those
    /// made for this place (`made_here`): a tile whose future is at hand and out of a read's way
    /// is known to be, where one let go would be asked for again by its bound, and made again.
    /// With them goes what was noted ahead of the seams about tiles no longer listed, where no
    /// preview holds it ([`sculpt::Preview::let_go_unheld_seams`]).
    fn list_about(&mut self, scene: &mut Scene<'_>, aim: &Aim) {
        self.ahead.listing = Listing::About;
        let mut reads = aim.along();
        // About the hit; or, with none known though the ray hits the surface as stored (a
        // surface dug away under the pen, say), about that, on a guess.
        let about = aim.hit.or(aim.as_stored);
        reads.extend(about.map(|depth| aim.about(depth)));
        let (wanted, bound) = {
            let (store, index) = (&*scene.project.store(), &*scene.index);
            let made = self.ahead.of(store, &self.strokes);
            let wanted = needed(store, index, &self.strokes, &reads, made);
            let bound = needed(store, index, &self.strokes, &reads, None);
            (wanted, bound)
        };
        let (Ok(wanted), Ok(mut bound)) = (wanted, bound) else {
            return;
        };
        // What the stroke's own reads need first, the nearest its hit first; then what only
        // the display previews of its first dabs read, the nearest first too.
        let shown = self.under_displays(scene, aim);
        let beyond: BTreeSet<TileKey> = shown.difference(&wanted).copied().collect();
        let mut nearest = self.nearest_first(scene, aim, wanted);
        let own = nearest.len();
        nearest.extend(self.nearest_first(scene, aim, beyond));
        bound.extend(shown);
        let ahead = &mut self.ahead;
        if ahead.tiles.len() > AHEAD_MOST / 2 {
            let near = |key: &TileKey| bound.contains(key) || ahead.made_here.contains(key);
            ahead.tiles.retain(|key, _| near(key));
            ahead.shapes.retain(|key, _| near(key));
        }
        let room = AHEAD_MOST.saturating_sub(ahead.tiles.len());
        let lacking = nearest
            .iter()
            .filter(|key| !ahead.tiles.contains_key(key) && !ahead.unmade.contains(key));
        let mut todo: Vec<TileKey> = lacking.take(room).copied().collect();
        todo.reverse();
        let kept = |key: &TileKey| ahead.tiles.contains_key(key) || todo.contains(key);
        ahead.own = nearest.iter().take(own).filter(|key| kept(key)).count();
        let listed: Vec<TileKey> = nearest.into_iter().filter(kept).collect();
        ahead.todo = todo;
        let landed = self.landed();
        self.ahead.listed_at = Some((Instant::now(), landed));
        // The same list again (made again as the strokes landed on): what is noted of its
        // seams stands.
        if self.ahead.listed == listed {
            return;
        }
        self.ahead.listed = listed;
        if let Some(preview) = &mut self.preview {
            preview.let_go_unheld_seams(scene.project.store(), &self.ahead.listed);
        }
        self.ahead.seamed = 0;
    }

    /// Where `ray` first meets the surface the strokes under way leave, as its parameter, as far
    /// as the futures made ahead say; and where it meets the surface as stored.
    ///
    /// The first is the nearest of its hits on the futures' shapes ([`Ahead`]'s `shapes`) and
    /// its hit on the surface as stored, if that is on a tile the strokes don't change (which
    /// it stays); `None` if it meets neither. The second is its hit on the surface as stored
    /// whatever tile that is on: a first guess, before any future is made.
    ///
    /// The first is the hit a `Down` along `ray` is begun at, once every future the ray reads is
    /// made ([`Listing::Ray`]): no tile whose future isn't made lies in the ray's way before
    /// it. But for one case, left as a guess: a ray whose hit on the stored surface is on a
    /// tile the strokes change, and that misses that tile's future, may hit behind it a tile
    /// they don't change, which this doesn't find.
    ///
    /// For listing only ([`Sculpting::list_ahead`]): it reads the store's tiles through its
    /// caches, as picking does, and writes nothing.
    pub(super) fn hit_ahead(&self, scene: &mut Scene<'_>, ray: &Ray) -> (Option<f64>, Option<f64>) {
        let shapes = self.ahead.shapes.iter().filter_map(|(key, positions)| {
            let bounds = self.ahead.tiles.get(key)?.bounds()?;
            let (low, high) = widened(bounds);
            if !ray_meets_box(ray, f64::INFINITY, low, high) {
                return None;
            }
            grid_hit(ray, positions, key.side())
        });
        let on_futures = shapes.reduce(f64::min);
        let narrow = store::Ray::new(ray.origin().to_f32(), ray.direction().to_f32());
        let stored = narrow.and_then(|narrow| {
            let hit = scene.index.raycast(scene.project.store(), &narrow);
            hit.ok().flatten()
        });
        let moves = Moves::of(&self.strokes);
        let unchanged = stored.filter(|hit| !moves.changed(&hit.key));
        let on_stored = unchanged.map(|hit| f64::from(hit.t));
        let hits = [on_futures, on_stored];
        let known = hits.into_iter().flatten().reduce(f64::min);
        (known, stored.map(|hit| f64::from(hit.t)))
    }

    /// Notes ahead, for the previews about the tiles whose futures are made ahead, what the
    /// first stitch of a stroke begun there looks up ([`sculpt::Preview::warm_seams`]): the
    /// tiles listed, nearest first as their futures were made, a tile at a time while the clock
    /// is before `deadline`, [`SEAMS_A_CALL`] a call at most. Returns whether it noted some and
    /// some are still to note.
    ///
    /// Nor is anything noted, or asked for, while the open strokes hold more than half their
    /// share of the store's budget: what is noted ahead counts with their pen-down data, and
    /// must never take the room a stroke's futures need.
    ///
    /// A call out of time notes nothing and asks for nothing: a `prepare` that says more is
    /// wanted has always done some of it, so a loop whose frames overrun isn't kept turning for
    /// work no call gets to. The tiles left wait for a `prepare` with time, which every frame
    /// brings while the strokes land; and a `Down` that finds none noted notes them itself.
    ///
    /// Only once every future listed for where the pen hovers is made, up to the newest stroke
    /// under way: the tiles those futures are of are the ones a `Down` there reads of the
    /// strokes under way, so the ones its first dabs' previews meet theirs on. Never for a pen
    /// moving fast (`warming`, [`Sculpting::list_to_warm`]'s answer), as no future is.
    ///
    /// What is noted follows from the mesh alone, so nothing here can go stale.
    pub(super) fn note_seams_ahead(
        &mut self,
        scene: &mut Scene<'_>,
        warming: Warming,
        deadline: Instant,
    ) -> bool {
        let newest = self.strokes.last().map(|stroke| stroke.op.id());
        let hovering = self.warm.wanted.is_some() && !self.warm.fast;
        let made = warming != Warming::Later
            && self.ahead.todo.is_empty()
            && self.ahead.listing == Listing::About
            && self.ahead.target.is_some()
            && self.ahead.after == newest;
        let Some(preview) = self.preview.as_mut().filter(|_| hovering && made) else {
            return false;
        };
        let left = self.ahead.listed.iter().skip(self.ahead.seamed);
        let next: Vec<TileKey> = left.take(SEAMS_A_CALL).copied().collect();
        let mut noted = false;
        for tile in &next {
            // Looked at before every tile: one beside a coarse display tile lists many.
            if Instant::now() >= deadline {
                break;
            }
            // No room to note ahead (the open strokes hold half their share): no more is asked.
            if !preview.warm_seams(scene.project.store(), std::slice::from_ref(tile)) {
                return false;
            }
            self.ahead.seamed += 1;
            noted = true;
        }
        noted && self.ahead.seamed < self.ahead.listed.len()
    }

    /// Installs, ahead of a pen drawing over strokes still landing, the futures its next samples
    /// read: those about where its dabs head ([`AHEAD_DABS`] spacings past its last, within the
    /// stroke's reach, as [`Sculpting::warm_ahead`] warms the ground there), for as long as the
    /// call's futures time lasts ([`super::over::FUTURES_TIME`]). So a sample's own reads find them
    /// installed, and its step makes none.
    ///
    /// Installing a future early is always right: it is the surface the stroke reads there,
    /// whenever it comes to read it.
    pub(super) fn install_ahead(&mut self, scene: &mut Scene<'_>) {
        let Some((newest, earlier)) = self.strokes.split_last_mut() else {
            return;
        };
        let [Some(previous), Some(last)] = newest.heading else {
            return;
        };
        let StrokeOp::Reserved { token, installed } = &mut newest.op else {
            return;
        };
        let at = |dab: &Dab| {
            let [x, y, z] = dab.position;
            DVec3::new(f64::from(x), f64::from(y), f64::from(z))
        };
        #[expect(
            clippy::cast_precision_loss,
            reason = "a few spacings ahead, a small count"
        )]
        let center = at(&last) + (at(&last) - at(&previous)) * (AHEAD_DABS as f64);
        let reach = REACH_RADII * f64::from(last.radius);
        let read = Read::Ball {
            center,
            radius: rounded_up(center, reach),
        };
        let store = scene.project.store();
        let ahead = self.ahead.of(store, earlier);
        let past = Some((&*token, &*installed));
        let Ok(wanted) = needed_past(store, scene.index, earlier, &[read], ahead, past) else {
            return;
        };
        let missing: Vec<TileKey> = wanted.difference(installed).copied().collect();
        install_in_time(
            scene.project,
            scene.index,
            (&self.state, ahead),
            earlier,
            (token, installed),
            &missing,
            &mut self.installing,
        );
    }
}

/// What a `Down` where a pen hovers is aimed at ([`Sculpting::list_ahead`]): its rays, and
/// where the pen's hits the surface the strokes under way leave, as far as the futures made
/// ahead say.
#[derive(Debug, Clone)]
struct Aim {
    /// The pen's ray.
    pen: Ray,
    /// The rays a `Down` there may cast while the list stands: the pen's, first, and those
    /// beside it ([`rays_about`]).
    rays: Vec<Ray>,
    /// Where the pen's ray hits the surface the strokes leave, as its parameter
    /// ([`Sculpting::hit_ahead`]); `None` if no hit is known.
    hit: Option<f64>,
    /// Where it hits the surface as stored, whatever tile that is on: a first guess.
    as_stored: Option<f64>,
    /// The brush's size, in pixels or world units as its mode says.
    size: (f64, SizeMode),
    /// The view the rays are cast through.
    projector: ViewProjector,
}

impl Aim {
    /// The radius a stroke begun where the pen's ray hits at `depth` freezes, in world units
    /// (as the stroke engine freezes it: a screen radius at the hit's depth).
    fn frozen(&self, depth: f64) -> f64 {
        let (size, mode) = self.size;
        match mode {
            SizeMode::Screen => size * self.projector.world_per_pixel(depth),
            SizeMode::World => size,
        }
    }

    /// What a stroke begun where the pen's ray hits at `depth` reads about that hit: its reach
    /// ([`REACH_RADII`] radii), and [`DOWN_RADII`] more for a `Down` beside the hover.
    fn about(&self, depth: f64) -> Read {
        let center = self.pen.at(depth);
        let reach = (REACH_RADII + DOWN_RADII) * self.frozen(depth);
        Read::Ball {
            center,
            radius: rounded_up(center, reach),
        }
    }

    /// What the raycasts of a `Down` there read: each ray up to the hit, if one is known, else
    /// without end.
    ///
    /// A ray beside the pen's hits about as deep as the pen's: within a radius more, as its
    /// parameter (a unit of which is a world unit along the view, at least).
    fn along(&self) -> Vec<Read> {
        let until = self.hit.map_or(f64::INFINITY, |hit| hit + self.frozen(hit));
        let rays = self.rays.iter().map(|&ray| Read::Ray { ray, until });
        rays.collect()
    }
}

/// The pen's ray through `at` as `projector` casts it, first, and the rays `beside` pixels from
/// it to each side, above and below.
///
/// Where a `Down` may come while a hover's list stands ([`Sculpting::list_ahead`]). Empty if no
/// ray goes through `at`; a ray beside it that the view doesn't cast is left out.
fn rays_about(projector: &ViewProjector, at: Pixel, beside: f64) -> Vec<Ray> {
    let through = |dx: f64, dy: f64| -> Option<Ray> {
        let screen = ScreenPoint::new(at.x + dx, at.y + dy).ok()?;
        projector.ray(screen)
    };
    let Some(pen) = through(0.0, 0.0) else {
        return Vec::new();
    };
    let sides = [(beside, 0.0), (-beside, 0.0), (0.0, beside), (0.0, -beside)];
    let around = sides.into_iter().filter_map(|(dx, dy)| through(dx, dy));
    std::iter::once(pen).chain(around).collect()
}

/// The least parameter at which `ray` crosses the grid of `side` vertices a side with
/// `positions`, row-major; `None` if it crosses none, or `positions` isn't such a grid.
///
/// Each quad as the two triangles the surface is cast on (split along the diagonal from its
/// least corner), in `f64`: for a hover's guess of where its `Down` hits
/// ([`Sculpting::hit_ahead`]). A row of quads whose box the ray misses is passed over whole:
/// the list is made on the frame loop's thread, in time the catch-up would land dabs in.
pub(super) fn grid_hit(ray: &Ray, positions: &[Vec3], side: u32) -> Option<f64> {
    let width = usize::try_from(side).ok().filter(|&width| width >= 2)?;
    if positions.len() != width * width {
        return None;
    }
    let wide = |v: &Vec3| DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z));
    let rows = positions.chunks_exact(width);
    let pairs = rows.clone().zip(rows.skip(1));
    // The rows of quads the ray may cross: those whose two rows of vertices lie in a box the
    // ray meets (a box with no finite point is crossed by nothing).
    let crossed = pairs.filter(|(row, next)| {
        let points = row.iter().chain(next.iter()).copied();
        let around = store::Aabb::from_points(points).map(widened);
        around.is_some_and(|(low, high)| ray_meets_box(ray, f64::INFINITY, low, high))
    });
    let quads = crossed.flat_map(|(row, next)| row.windows(2).zip(next.windows(2)));
    let hits = quads.flat_map(|(near, far)| {
        let corners = match (near, far) {
            ([low, right], [up, across]) => Some((wide(low), wide(right), wide(up), wide(across))),
            _ => None,
        };
        let triangles = corners.map(|(low, right, up, across)| {
            [
                triangle_hit(ray, [low, right, across]),
                triangle_hit(ray, [low, across, up]),
            ]
        });
        triangles.into_iter().flatten().flatten()
    });
    hits.reduce(f64::min)
}

/// How far outside a triangle's edges, in its corners' weights, a ray still counts as crossing
/// it ([`triangle_hit`]).
///
/// Enough that a ray through an edge two triangles share, or two tiles (a pen over a seam of
/// the mesh), hits one of them despite rounding. The surface's own raycast allows as much.
const EDGE_SLACK: f64 = 1e-6;

/// The parameter at which `ray` crosses the triangle of `corners`, from either side; `None` if
/// it misses it (by more than [`EDGE_SLACK`]), runs along it, or crosses its plane behind the
/// ray's origin.
fn triangle_hit(ray: &Ray, [corner, second, third]: [DVec3; 3]) -> Option<f64> {
    let (to_second, to_third) = (second - corner, third - corner);
    let across = ray.direction().cross(to_third);
    let determinant = to_second.dot(across);
    if determinant == 0.0 {
        return None;
    }
    let from = ray.origin() - corner;
    let around = from.cross(to_second);
    // The weights of the second and third corners, and the ray's parameter.
    let weights = [from.dot(across), ray.direction().dot(around)].map(|part| part / determinant);
    let parameter = to_third.dot(around) / determinant;
    let [toward_second, toward_third] = weights;
    let inside = toward_second >= -EDGE_SLACK
        && toward_third >= -EDGE_SLACK
        && toward_second + toward_third <= 1.0 + EDGE_SLACK;
    (inside && parameter >= 0.0).then_some(parameter)
}

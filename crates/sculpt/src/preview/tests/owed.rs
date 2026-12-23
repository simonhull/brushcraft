//! What is shown while landings are owed ([`Preview::land_later`]), against a store that never
//! got them.
//!
//! The claim of a landing taken in later is that the previews go on showing, exactly, the
//! surface as it was before the landing. So each run here is drawn twice: once noting its
//! landings and leaving them owed, as the brush does, and once (**the oracle**) holding the
//! landed dabs back from the store altogether until the first run takes them in, and landing
//! them at once then. After every step the two show the same, bit for bit: every finest
//! preview's every point, every display preview's positions, normals, roughness and bound, and
//! what the previews keep of the tiles reached.
//!
//! Each call that makes a preview from the store's tiles takes the landings owed in first; one
//! test per such call, which fails with the call's guard taken out.

use std::collections::{BTreeMap, BTreeSet};

use geom::{Channel, FaceId, TileKey, Vec3};
use store::{CacheError, OpId, PenDownReading, Project, ReservedOp, SpatialIndex, TileStore};
use stroke::Dab;

use super::{at_once, base, finest_tiles, level, open_copy, path};
use crate::apply::apply_dabs;
use crate::preview::{DrawsAll, OpenStrokes, Preview, Settling, display_ancestors};
use crate::state::Stroke;
use crate::testing::{TestDir, dab, vertex};
use crate::{Futures, PenDownTiles, StrokeEdits};

/// Two strokes as the previews read them: the earlier one's op begun, the later one's reserved
/// behind it over futures all installed, but for the display previews', which are in only if
/// `displays_ready`.
struct Two<'a> {
    /// The store.
    store: &'a mut TileStore,
    /// The spatial index, refitted over the futures.
    index: &'a SpatialIndex,
    /// The earlier stroke's op, begun.
    earlier: OpId,
    /// The later stroke's, reserved.
    later: &'a ReservedOp,
    /// Whether a display preview of the later stroke's may be made.
    displays_ready: bool,
}

impl OpenStrokes for Two<'_> {
    fn current(&mut self) -> (PenDownReading<'_>, &SpatialIndex) {
        (self.store.read_pen_down(), self.index)
    }

    fn read(&mut self, op: OpId) -> Result<(PenDownReading<'_>, &SpatialIndex), CacheError> {
        if op == self.earlier {
            return Ok(self.current());
        }
        Ok((self.store.read_pen_down_of(self.later)?, self.index))
    }

    fn reserved(&self, op: OpId) -> bool {
        op == self.later.op()
    }

    fn ready(&mut self, op: OpId, _dabs: &[Dab], displays: &[TileKey]) -> bool {
        op != self.later.op() || displays.is_empty() || self.displays_ready
    }
}

/// Which tiles a renderer draws as a step's dabs are shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Draws {
    /// Every tile.
    All,
    /// The finest tiles alone: no display preview is made.
    Finest,
    /// The display tiles alone: the finest tiles reached are held with no preview.
    Display,
}

impl Draws {
    /// Whether tile `key` is drawn.
    fn draws(self, key: &TileKey) -> bool {
        let display = key.channel() == Channel::DISPLAY;
        match self {
            Self::All => true,
            Self::Finest => !display,
            Self::Display => display,
        }
    }
}

/// What a step of a [`Pair`] does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// Shows this many more dabs of the earlier stroke.
    Earlier(usize, Draws),
    /// Shows this many more dabs of the later stroke, over its futures.
    Over(usize, Draws),
    /// Applies the earlier stroke's oldest this many dabs shown and notes them landed, to be
    /// taken in later ([`Preview::land_later_over`]).
    Later(usize),
    /// Applies the earlier stroke's oldest this many dabs shown and lands them at once
    /// ([`Preview::land_over`]).
    Land(usize),
    /// Takes in the landings owed ([`Preview::settle_over`]).
    Settle,
    /// Makes the finest previews a renderer waits for ([`Preview::make_waiting_over`]).
    WaitingFinest,
    /// Makes the display previews a renderer waits for.
    WaitingDisplay,
    /// Applies this many dabs of the earlier stroke at once, far from every dab shown, and
    /// notes them ([`Preview::note_applied_over`]).
    Applied(usize),
    /// Makes every preview again ([`Preview::rebase_over`]).
    Rebase,
    /// The later stroke's display futures are in from here on.
    Ready,
    /// Makes the later stroke's display previews that waited for their futures
    /// ([`Preview::take_over_displays`]).
    TakeOver,
    /// Frees every tile the store can let go of.
    Evict,
}

/// How a run takes the landings a [`Step::Later`] notes.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Landings {
    /// As the brush does: noted, and taken in by the calls that must.
    Owed,
    /// The oracle: the dabs of a [`Step::Later`] are held back from the store until the step
    /// where the other run took its landings in (per step, whether it owed nothing after it),
    /// then applied and landed at once, before that step.
    ///
    /// While it holds dabs back, it makes no display preview as a later stroke's dabs are shown
    /// ([`Preview::wait_as_with_landings_owed`]): the other run makes none on the pen's path
    /// with landings owed, which is a matter of when a preview is made, not of what one shows.
    HeldBack(Vec<bool>),
}

/// A display preview as the store holds it, bit for bit: its positions, its normals, its
/// roughness, its bound and whether it is held.
type DisplayBits = (Vec<[u32; 3]>, Vec<[u32; 3]>, Vec<u8>, u32, bool);

/// What is shown and kept after a step.
#[derive(Debug, PartialEq, Eq)]
struct Shown {
    /// Each finest preview's every point, its ring and its base-vertex rings' included.
    finest: BTreeMap<TileKey, Vec<[u32; 3]>>,
    /// Each display preview.
    display: BTreeMap<TileKey, DisplayBits>,
    /// The tiles reached, what each shows and for which stroke it was looked at, and the tiles
    /// held: what the calls to come go by.
    kept: String,
    /// Each finest tile neither held nor previewed, which a renderer draws from the store: its
    /// own positions.
    own: BTreeMap<TileKey, Vec<[u32; 3]>>,
    /// The same tiles' every point, the ring included: what their border normals are made of.
    ringed: BTreeMap<TileKey, Vec<[u32; 3]>>,
    /// How many landings were owed.
    owed: usize,
}

impl Shown {
    /// What `preview` shows in `store` now.
    fn of(store: &mut TileStore, preview: &Preview) -> Self {
        let bits = |v: &Vec3| v.to_bits();
        let finest = store.previewed().map(|&key| {
            let block = store.preview(&key).expect("previewed");
            (key, block.points().map(bits).collect())
        });
        let finest: BTreeMap<TileKey, Vec<[u32; 3]>> = finest.collect();
        let display = store.display_previewed().filter_map(|&key| {
            let shown = store.display_preview(&key)?;
            let positions = shown.positions.iter().map(bits).collect();
            let normals = shown.normals.iter().map(bits).collect();
            let rest = (shown.roughness.clone(), shown.bound.to_bits(), shown.held);
            Some((key, (positions, normals, rest.0, rest.1, rest.2)))
        });
        let display: BTreeMap<TileKey, DisplayBits> = display.collect();
        let mut own = BTreeMap::new();
        let mut ringed = BTreeMap::new();
        for key in finest_tiles(store) {
            if store.preview_held(&key) || finest.contains_key(&key) {
                continue;
            }
            let block = store.positions_with_ring(key).expect("gathered");
            let q = i64::from(block.quads());
            let rows = (0..=q).flat_map(|j| (0..=q).map(move |i| (i, j)));
            own.insert(key, rows.map(|(i, j)| block.get(i, j).to_bits()).collect());
            ringed.insert(key, block.points().map(bits).collect());
        }
        Self {
            finest,
            display,
            kept: format!("{:?} {:?}", preview.reached, preview.held),
            own,
            ringed,
            owed: preview.owed(),
        }
    }
}

/// Two strokes' previews through a run: the earlier stroke's dabs placed, the later one
/// reserved behind it with the future of every tile installed.
struct Pair {
    /// The directory the project is in.
    _dir: TestDir,
    /// The project.
    project: Project,
    /// Its spatial index.
    index: SpatialIndex,
    /// The session's stroke state.
    state: Stroke,
    /// The previews.
    preview: Preview,
    /// The earlier stroke's op.
    earlier: OpId,
    /// The later stroke's.
    later: ReservedOp,
    /// The earlier stroke's dabs, those shown first.
    first: Vec<Dab>,
    /// The later stroke's dabs.
    second: Vec<Dab>,
    /// Dabs of the earlier stroke far from the others, for [`Step::Applied`].
    far: Vec<Dab>,
    /// How many of `first`, `second` and `far` have been shown or applied.
    used: [usize; 3],
    /// How many of `first` have landed in the store.
    landed: usize,
    /// How many dabs the oracle holds back from the store.
    held_back: usize,
    /// Whether the later stroke's display futures are in.
    displays_ready: bool,
    /// How the landings are taken in.
    landings: Landings,
}

impl Pair {
    /// The strokes over a copy of the tests' base, no dab shown. The earlier stroke runs
    /// across a face and over its edges, or, if `within`, stays inside one tile, the tiles
    /// around it reached by none of its dabs.
    fn new(landings: Landings, within: bool) -> Self {
        let dir = TestDir::new();
        let base = base(&dir);
        let (mut project, mut index, _) = open_copy(&dir, &base, "owed");
        if within {
            // Ground sculpted before: every vertex has a correction for a landing to round.
            let before = path(project.store(), 30);
            at_once(&mut project, &mut index, &before);
        }
        let earlier = project.begin_stroke_and_wait().unwrap();
        let first = if within {
            inside(project.store())
        } else {
            path(project.store(), 30)
        };
        // On the face opposite the stroke's: nothing shown is near.
        let far: Vec<Dab> = (0..4_u32)
            .map(|n| {
                let key = TileKey::displacement(FaceId::new(1), level(), 0, 0).unwrap();
                let centre = vertex(project.store(), key, 20 + n * 6, 24);
                dab(centre, 0.05, 0.003, 0.2, 200 + n)
            })
            .collect();
        let state = Stroke::new(project.store());
        let all: BTreeSet<TileKey> = finest_tiles(project.store()).into_iter().collect();
        let mut edits = StrokeEdits::new(earlier, None);
        {
            let store = project.store();
            let pen_down = PenDownTiles::of_oldest(store, earlier, &all).unwrap();
            edits.place(store, &first, &pen_down).unwrap();
            edits.seal();
        }
        let later = project.begin_stroke_after().unwrap();
        {
            let store = project.store();
            let futures = Futures::new(store, &state, &[&edits]).unwrap();
            for &key in &all {
                let future = futures.future_of(store, key).unwrap();
                store
                    .install_pen_down_of(&later, key, future, Some(earlier))
                    .unwrap();
            }
        }
        let keys: Vec<TileKey> = all.iter().copied().collect();
        index.refit(project.store(), &keys).unwrap();
        // Across the earlier stroke's tiles, on the surface it will leave: small dabs along a
        // row, every third wide enough to take tiles over whole.
        let second: Vec<Dab> = {
            let mut reading = project.store().read_pen_down_of(&later).unwrap();
            (0..12_u32)
                .map(|n| {
                    let (tx, ty) = (u16::from(n % 2 == 1), u16::from(n % 4 >= 2));
                    let key = TileKey::displacement(FaceId::new(0), level(), tx, ty).unwrap();
                    let (i, j) = ((n * 17 + 5) % 65, (n * 11 + 30) % 65);
                    let at = usize::try_from(j * 65 + i).unwrap();
                    let centre = reading.pen_down_positions(key).unwrap()[at];
                    let radius = if n % 3 == 2 { 0.12 } else { 0.04 };
                    let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
                    dab(centre, radius, 0.003 * sign, 0.1, 100 + n)
                })
                .collect()
        };
        Self {
            _dir: dir,
            project,
            index,
            state,
            preview: Preview::new(),
            earlier,
            later,
            first,
            second,
            far,
            used: [0; 3],
            landed: 0,
            held_back: 0,
            displays_ready: false,
            landings,
        }
    }

    /// Applies the earlier stroke's next `count` dabs to the store.
    fn apply(&mut self, count: usize) {
        let dabs = &self.first[self.landed..self.landed + count];
        apply_dabs(self.project.store(), &mut self.index, &mut self.state, dabs).unwrap();
        self.landed += count;
    }

    /// Takes step number `n`, `step`.
    fn take(&mut self, n: usize, step: Step) {
        // The oracle lands what it held back before the step where the other run took its
        // landings in: with the tiles that have no preview looked at where that run's call
        // looks at them.
        let takes_in = match &self.landings {
            Landings::Owed => false,
            Landings::HeldBack(settled) => settled[n],
        };
        let mut with = 0;
        if takes_in && self.held_back > 0 {
            let held = std::mem::take(&mut self.held_back);
            self.apply(held);
            match step {
                Step::Later(_) | Step::Land(_) => with = held,
                Step::Settle => self.land(held, true),
                Step::Earlier(..)
                | Step::Over(..)
                | Step::WaitingFinest
                | Step::WaitingDisplay
                | Step::Applied(_)
                | Step::Rebase
                | Step::Ready
                | Step::TakeOver
                | Step::Evict => self.land(held, false),
            }
        }
        let (earlier, later) = (self.earlier, self.later.op());
        match step {
            Step::Earlier(count, draws) => {
                let dabs = self.first[self.used[0]..self.used[0] + count].to_vec();
                self.used[0] += count;
                self.show(n, earlier, &dabs, draws);
            }
            Step::Over(count, draws) => {
                let dabs = self.second[self.used[1]..self.used[1] + count].to_vec();
                self.used[1] += count;
                self.preview
                    .wait_as_with_landings_owed(self.held_back > 0);
                self.show(n, later, &dabs, draws);
            }
            Step::Later(count) if self.landings == Landings::Owed => {
                self.apply(count);
                self.over(|preview, two| preview.land_later_over(two, count, &DrawsAll).map(drop));
            }
            Step::Later(count) if takes_in => {
                self.apply(count);
                self.land(count + with, true);
            }
            Step::Later(count) => self.held_back += count,
            Step::Land(count) => {
                self.apply(count);
                self.land(count + with, true);
            }
            Step::Settle => {
                self.over(|preview, two| preview.settle_over(two, &DrawsAll).map(drop));
            }
            Step::WaitingFinest => {
                let keys = finest_tiles(self.project.store());
                self.over(|preview, two| preview.make_waiting_over(two, &keys).map(drop));
            }
            Step::WaitingDisplay => {
                let finest = finest_tiles(self.project.store());
                let above: BTreeSet<TileKey> = finest.iter().flat_map(display_ancestors).collect();
                let keys: Vec<TileKey> = above.into_iter().collect();
                self.over(|preview, two| preview.make_waiting_over(two, &keys).map(drop));
            }
            Step::Applied(count) => {
                let dabs = self.far[self.used[2]..self.used[2] + count].to_vec();
                self.used[2] += count;
                let store = self.project.store();
                apply_dabs(store, &mut self.index, &mut self.state, &dabs).unwrap();
                self.over(|preview, two| preview.note_applied_over(two, earlier, &dabs));
            }
            Step::Rebase => self.over(|preview, two| preview.rebase_over(two).map(drop)),
            Step::Ready => self.displays_ready = true,
            Step::TakeOver => {
                self.over(|preview, two| preview.take_over_displays(two, &DrawsAll).map(drop));
            }
            Step::Evict => self.project.store().evict_all().unwrap(),
        }
    }

    /// Shows `dabs` of stroke `op` to a renderer drawing what `draws` says, in step `n`.
    fn show(&mut self, n: usize, op: OpId, dabs: &[Dab], renderer: Draws) {
        let drawn = move |key: &TileKey| renderer.draws(key);
        let mut shown = 0;
        self.over(|preview, two| {
            shown = preview.show_over(two, op, dabs, &drawn)?.dabs;
            Ok(())
        });
        assert_eq!(shown, dabs.len(), "step {n}: every dab shown");
    }

    /// Calls `f` with the previews and the strokes as they read them.
    fn over(
        &mut self,
        f: impl FnOnce(&mut Preview, &mut Two<'_>) -> Result<(), crate::SculptError>,
    ) {
        let mut two = Two {
            store: self.project.store(),
            index: &self.index,
            earlier: self.earlier,
            later: &self.later,
            displays_ready: self.displays_ready,
        };
        f(&mut self.preview, &mut two).unwrap();
    }

    /// Lands the oldest `count` dabs shown at once; `all` says whether tiles with no preview are
    /// looked at.
    fn land(&mut self, count: usize, all: bool) {
        let drawn = move |_: &TileKey| all;
        self.over(|preview, two| preview.land_over(two, count, &drawn).map(drop));
    }

    /// Ends the strokes and closes the project.
    fn end(mut self) {
        self.preview.end_stroke(self.project.store()).unwrap();
        drop(self.project.drop_stroke_after(self.later));
        self.project.end_unrecorded_stroke().unwrap();
        drop(self.project.close(false));
    }
}

/// Thirty dabs inside one tile of face 0, up to its edges: every third strong enough to grow
/// the tile's scales, so a landing rounds the whole tile again, the rows the tiles around it
/// read included.
fn inside(store: &mut TileStore) -> Vec<Dab> {
    let key = TileKey::displacement(FaceId::new(0), level(), 0, 0).unwrap();
    (0..30_u32)
        .map(|n| {
            let (i, j) = (10 + (n * 13) % 45, 10 + (n * 29) % 45);
            let centre = vertex(store, key, i, j);
            let strength = if n % 3 == 2 { 0.3 } else { 0.002 };
            dab(centre, 0.1, strength, 0.2, n)
        })
        .collect()
}

/// Takes `steps` with the landings taken in as `landings` says (`within` as [`Pair::new`]);
/// returns what is shown after each, and how often the landings were taken in, per reason.
fn drawn(steps: &[Step], landings: Landings, within: bool) -> (Vec<Shown>, Vec<u64>) {
    let mut pair = Pair::new(landings, within);
    let mut shown = Vec::with_capacity(steps.len());
    for (n, &step) in steps.iter().enumerate() {
        pair.take(n, step);
        shown.push(Shown::of(pair.project.store(), &pair.preview));
    }
    let settled = pair.preview.settled().iter().map(|tally| tally.count);
    let settled: Vec<u64> = settled.collect();
    pair.end();
    (shown, settled)
}

/// What a run of [`assert_shows_the_store_before`] found.
struct Found {
    /// What the brush's way showed after each step.
    shown: Vec<Shown>,
    /// How often its landings were taken in, per reason ([`Settling::index`]).
    settled: Vec<u64>,
    /// How many tiles drawn from the store, neither held nor previewed, read a ring the
    /// landings owed had changed, summed over the steps with landings owed.
    later_rings: usize,
}

impl Found {
    /// How often the landings were taken in for `why`.
    fn settled_for(&self, why: Settling) -> u64 {
        self.settled[why.index()]
    }
}

/// Asserts that `steps` show what a store that never got the landings owed shows.
///
/// Their landings noted and taken in later, after every step, bit for bit; and a tile drawn
/// from the store has its own positions as that store has them.
fn assert_shows_the_store_before(steps: &[Step]) -> Found {
    assert_shown_before(steps, false)
}

/// [`assert_shows_the_store_before`] of the earlier stroke across a face, or `within` a tile.
fn assert_shown_before(steps: &[Step], within: bool) -> Found {
    let (shown, settled) = drawn(steps, Landings::Owed, within);
    let taken_in: Vec<bool> = shown.iter().map(|after| after.owed == 0).collect();
    let (oracle, _) = drawn(steps, Landings::HeldBack(taken_in), within);
    let mut owing = 0;
    let mut later_rings = 0;
    let pairs = shown.iter().zip(&oracle).zip(steps).enumerate();
    for (n, ((with, without), step)) in pairs {
        let owed = with.owed;
        owing += usize::from(owed > 0);
        assert!(
            with.finest == without.finest,
            "finest previews differ after step {n}, {step:?}, {owed} landings owed"
        );
        assert!(
            with.display == without.display,
            "display previews differ after step {n}, {step:?}, {owed} landings owed"
        );
        assert!(
            with.kept == without.kept,
            "what is kept of the tiles reached differs after step {n}, {step:?}, {owed} owed"
        );
        assert!(
            with.own == without.own,
            "a tile drawn from the store moved after step {n}, {step:?}, {owed} landings owed"
        );
        if owed == 0 {
            assert!(
                with.ringed == without.ringed,
                "the stores differ after step {n}, {step:?}, nothing owed"
            );
        } else {
            let rings = with
                .ringed
                .iter()
                .filter(|&(key, ring)| without.ringed.get(key) != Some(ring));
            later_rings += rings.count();
        }
    }
    assert!(owing > 0, "landings were left owed");
    let previewed = shown.iter().any(|after| after.finest.len() > 1);
    assert!(previewed, "finest previews were shown");
    Found {
        shown,
        settled,
        later_rings,
    }
}

#[test]
fn two_strokes_with_landings_owed_show_the_store_that_never_got_them() {
    // The later stroke's dabs shown between the earlier one's landings, its display previews
    // waiting for their futures and then made, a renderer's waiting tiles, the store's tiles
    // let go: at every step, what a store without the landings owed shows.
    let steps = [
        Step::Earlier(30, Draws::All),
        Step::Over(3, Draws::All),
        Step::Later(2),
        Step::Evict,
        Step::Later(3),
        Step::Ready,
        Step::TakeOver,
        Step::Later(1),
        Step::Over(3, Draws::All),
        Step::Later(4),
        Step::Settle,
        Step::Later(2),
        Step::Over(2, Draws::All),
        Step::WaitingFinest,
        Step::Later(5),
        Step::Land(3),
        Step::Later(4),
        Step::Over(4, Draws::All),
        Step::Later(5),
        // The earlier stroke's last dab: taken in as it is noted.
        Step::Later(1),
    ];
    let found = assert_shows_the_store_before(&steps);
    let last = found.shown.last().unwrap();
    assert_eq!(last.owed, 0, "the last landing is taken in as it is noted");
    assert_eq!(found.settled_for(Settling::LastDab), 1);
    let mixed = found.shown.iter().any(|after| after.kept.contains("Some("));
    assert!(mixed, "the later stroke took tiles over");
}

#[test]
fn a_strokes_own_new_dabs_take_the_landings_owed_in_first() {
    // Gathered from the store's tiles: over the store as the previews know it.
    let steps = [
        Step::Earlier(12, Draws::All),
        Step::Later(3),
        Step::Earlier(9, Draws::All),
        Step::Later(4),
        Step::Earlier(9, Draws::All),
    ];
    let found = assert_shows_the_store_before(&steps);
    assert_eq!(found.settled_for(Settling::OwnDabs), 2);
    assert_eq!(found.shown.last().unwrap().owed, 0);
}

#[test]
fn a_finest_preview_a_renderer_waits_for_takes_the_landings_owed_in_first() {
    // Held with no preview (no finest tile was drawn as the dabs were shown), then wanted.
    let steps = [
        Step::Earlier(12, Draws::Display),
        Step::Later(3),
        Step::WaitingFinest,
        Step::Later(2),
    ];
    let found = assert_shows_the_store_before(&steps);
    assert_eq!(found.settled_for(Settling::Waiting), 1);
    let (noted, made) = (&found.shown[1], &found.shown[2]);
    assert!(
        noted.finest.is_empty(),
        "no finest preview until one is wanted"
    );
    assert!(!made.finest.is_empty(), "made once wanted");
    assert_eq!(made.owed, 0, "over the store as it is");
    assert!(found.shown[3].owed > 0, "the next landing is owed again");
}

#[test]
fn a_display_preview_made_over_the_store_takes_the_landings_owed_in_first() {
    // No display tile was drawn as the dabs were shown; a renderer wants them later.
    let steps = [
        Step::Earlier(12, Draws::Finest),
        Step::Later(3),
        Step::WaitingDisplay,
        Step::Later(2),
    ];
    let found = assert_shows_the_store_before(&steps);
    assert_eq!(found.settled_for(Settling::Waiting), 1);
    let (noted, made) = (&found.shown[1], &found.shown[2]);
    assert!(
        noted.display.is_empty(),
        "no display preview until one is wanted"
    );
    assert!(!made.display.is_empty(), "made once wanted");
    assert_eq!(made.owed, 0, "over the store as it is");
}

#[test]
fn a_display_preview_made_in_the_oldest_strokes_name_takes_the_landings_owed_in_first() {
    // The later stroke's dabs reach display tiles none has a preview of, and its futures for
    // them aren't in: each is made for the oldest stroke meanwhile, over the store's tiles.
    // Not as its dabs are shown, on the pen's path, where no landing is taken in: once a
    // renderer asks for them.
    let steps = [
        Step::Earlier(30, Draws::Finest),
        Step::Later(3),
        Step::Over(4, Draws::All),
        Step::WaitingDisplay,
        Step::Later(2),
        Step::Over(4, Draws::All),
    ];
    let found = assert_shows_the_store_before(&steps);
    assert_eq!(found.settled_for(Settling::Waiting), 1);
    assert_eq!(found.settled.iter().sum::<u64>(), 1, "taken in once");
    let (shown, made) = (&found.shown[2], &found.shown[3]);
    assert!(
        shown.owed > 0,
        "showing a later stroke's dabs takes no landing in"
    );
    assert!(
        shown.display.is_empty(),
        "and makes no display preview meanwhile"
    );
    assert!(!made.display.is_empty(), "made in the oldest stroke's name");
    assert_eq!(made.owed, 0, "over the store as it is");
    let last = found.shown.last().unwrap();
    assert!(last.owed > 0, "nor do its next dabs");
}

#[test]
fn a_rebase_with_no_display_preview_takes_the_landings_owed_in_first() {
    // Nothing but the rebase's own finest remake reads the store here.
    let steps = [
        Step::Earlier(12, Draws::Finest),
        Step::Later(3),
        Step::Rebase,
        Step::Later(2),
    ];
    let found = assert_shows_the_store_before(&steps);
    assert_eq!(found.settled_for(Settling::Rebase), 1);
    assert!(found.shown.iter().all(|after| after.display.is_empty()));
    assert_eq!(found.shown[2].owed, 0, "over the store as it is");
}

#[test]
fn dabs_applied_at_once_take_the_landings_owed_in_first() {
    let steps = [
        Step::Earlier(12, Draws::All),
        Step::Later(3),
        Step::Applied(2),
        Step::Later(2),
    ];
    let found = assert_shows_the_store_before(&steps);
    assert_eq!(found.settled_for(Settling::Applied), 1);
    assert_eq!(found.shown[2].owed, 0, "over the store as it is");
}

#[test]
fn a_later_strokes_display_preview_made_with_landings_owed_shows_the_store_before_them() {
    // Its futures are in, but a display preview reads the store's tiles too (its bound, and
    // the tiles changed since its record): none is made of the later stroke's while landings
    // are owed, and those that waited are made once they are taken in.
    let steps = [
        Step::Earlier(30, Draws::All),
        Step::Ready,
        Step::Later(3),
        Step::Over(3, Draws::All),
        Step::Later(4),
        Step::Over(5, Draws::All),
        Step::TakeOver,
        Step::Later(2),
        Step::Over(4, Draws::All),
        Step::Settle,
        Step::TakeOver,
    ];
    let found = assert_shows_the_store_before(&steps);
    assert_eq!(
        found.settled_for(Settling::Display),
        1,
        "as they are taken over"
    );
    assert_eq!(found.settled_for(Settling::Asked), 1);
    assert!(found.shown[5].owed > 0 && found.shown[8].owed > 0);
    assert_eq!(found.shown[6].owed, 0, "taken in before one is made");
    assert!(
        found.shown[6].display != found.shown[5].display,
        "the later stroke's are made off the pen's path"
    );
}

#[test]
fn a_tile_drawn_from_the_store_beside_a_landing_owed_reads_its_ring_from_the_store_as_it_is() {
    // What "the surface before the landing" doesn't cover: a tile neither held nor previewed
    // is drawn from the store, its own positions the same before and after a landing (which
    // moved none of them), its ring the store's now. Its border normals, which a renderer
    // makes of the ring, follow the landing while the preview beside it doesn't yet.
    let steps = [
        Step::Earlier(30, Draws::All),
        Step::Later(5),
        Step::Later(5),
        Step::Later(5),
        Step::Settle,
    ];
    let found = assert_shown_before(&steps, true);
    let beside = found.shown.iter().map(|after| after.own.len()).min();
    assert!(
        beside > Some(0),
        "tiles beside the stroke's are drawn from the store"
    );
    assert!(
        found.later_rings > 0,
        "a landing owed changed the ring of a tile drawn from the store"
    );
}

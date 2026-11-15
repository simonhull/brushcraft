//! Landings that make previews again from what they are, and landings taken in later.
//!
//! Each against the plain way: a landing that makes each preview from the store's tile and
//! every dab still shown, at once. The same previews after every step, bit for bit.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use geom::{TileKey, Vec3};
use store::{Project, SpatialIndex, TileStore};
use stroke::Dab;

use super::super::tests::{base, finest_tiles, open_copy, path};
use super::super::{DrawsAll, Preview, PreviewStats};
use crate::apply::apply_dabs;
use crate::state::Stroke;
use crate::testing::TestDir;

/// A display preview as the store holds it, bit for bit: its positions, its normals, its
/// roughness, its bound and whether it is held.
type DisplayBits = (Vec<[u32; 3]>, Vec<[u32; 3]>, Vec<u8>, u32, bool);

/// What the previews show and keep after a step.
#[derive(Debug, PartialEq, Eq)]
struct Shown {
    /// Each finest preview's every point, its ring and its base-vertex rings' included.
    finest: BTreeMap<TileKey, Vec<[u32; 3]>>,
    /// Each display preview.
    display: BTreeMap<TileKey, DisplayBits>,
    /// The tiles reached, what each shows and for which stroke it was looked at, and the tiles
    /// held: what the calls to come go by.
    reached: String,
}

impl Shown {
    /// What `preview` shows in `store` now.
    fn of(store: &TileStore, preview: &Preview) -> Self {
        let bits = |v: &Vec3| v.to_bits();
        let finest = store.previewed().map(|&key| {
            let block = store.preview(&key).expect("previewed");
            (key, block.points().map(bits).collect())
        });
        let display = store.display_previewed().filter_map(|&key| {
            let shown = store.display_preview(&key)?;
            let positions = shown.positions.iter().map(bits).collect();
            let normals = shown.normals.iter().map(bits).collect();
            let rest = (shown.roughness.clone(), shown.bound.to_bits(), shown.held);
            Some((key, (positions, normals, rest.0, rest.1, rest.2)))
        });
        Self {
            finest: finest.collect(),
            display: display.collect(),
            reached: format!("{:?} {:?}", preview.reached, preview.held),
        }
    }
}

/// What a step of [`drawn`] does.
#[derive(Debug, Clone, Copy)]
enum Step {
    /// Shows this many more dabs of the stroke.
    Show(usize),
    /// Applies the oldest this many dabs shown, and lands them.
    Land(usize),
    /// Lands the oldest this many dabs shown unapplied: dropped.
    Drop(usize),
    /// Frees every tile the store can let go of: the next read loads and evaluates it again.
    Evict,
    /// Applies the oldest this many dabs shown and notes them landed, their landing to be
    /// taken in later ([`Preview::land_later`]).
    Later(usize),
    /// Takes in the landings noted ([`Preview::settle`]).
    Settle,
    /// Makes the previews a renderer waits for, of every finest tile
    /// ([`Preview::make_waiting`]).
    Waiting,
    /// Makes every preview again over the store ([`Preview::rebase`]).
    Rebase,
}

/// Whether a run takes each landing in as it is noted, or later.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Landings {
    /// Later: [`Step::Later`] leaves what is shown, and the calls that read the store's tiles
    /// take the landings in themselves.
    Deferred,
    /// The oracle: [`Step::Later`] applies its dabs and no more, and they are landed at once
    /// ([`Preview::land`], looking at no tile without a preview) before whichever step next
    /// reads the store's tiles, as the deferred run takes them in there.
    AtOnce,
}

/// One stroke's previews through a run.
struct Run {
    /// The directory the project is in.
    _dir: TestDir,
    /// The project.
    project: Project,
    /// Its spatial index.
    index: SpatialIndex,
    /// The stroke's state.
    stroke: Stroke,
    /// Its previews.
    preview: Preview,
    /// Its dabs, those shown first.
    dabs: Vec<Dab>,
    /// How many of them are shown, landed or not.
    shown: usize,
    /// How many have landed.
    landed: usize,
    /// How its landings are taken in.
    landings: Landings,
    /// How many dabs [`Step::Later`] applied that the oracle hasn't landed yet.
    unlanded: usize,
    /// How long its [`Step::Land`]s' landings took, their dabs' finest work left out.
    landing: Duration,
}

impl Run {
    /// A stroke of `count` dabs begun over a copy of the tests' base, none shown; `afresh` has
    /// every landing make its previews from the store.
    fn new(count: u32, afresh: bool) -> Self {
        let dir = TestDir::new();
        let base = base(&dir);
        let (mut project, index, _) = open_copy(&dir, &base, "run");
        let dabs = path(project.store(), count);
        let stroke = Stroke::new(project.store());
        let mut preview = Preview::new();
        preview.remake_every_landing(afresh);
        project.begin_stroke_and_wait().unwrap();
        Self {
            _dir: dir,
            project,
            index,
            stroke,
            preview,
            dabs,
            shown: 0,
            landed: 0,
            landings: Landings::Deferred,
            unlanded: 0,
            landing: Duration::ZERO,
        }
    }

    /// The oracle's landing of the dabs [`Step::Later`] applied, before a step that reads the
    /// store's tiles; `all` says whether tiles without a preview are looked at.
    fn land_unlanded(&mut self, all: bool) {
        let count = std::mem::take(&mut self.unlanded);
        if self.landings == Landings::AtOnce && count > 0 {
            let store = self.project.store();
            let drawn = move |_: &TileKey| all;
            self.preview
                .land(store, &self.index, count, &drawn)
                .unwrap();
        }
    }

    /// Takes `step`; returns what a landing did.
    fn take(&mut self, step: Step) -> Option<PreviewStats> {
        // A landing takes those owed with it, in one: so does the oracle's.
        let mut with = 0;
        match step {
            Step::Later(_) | Step::Evict => {}
            Step::Land(_) | Step::Drop(_) => with = std::mem::take(&mut self.unlanded),
            Step::Settle => self.land_unlanded(true),
            Step::Show(_) | Step::Waiting | Step::Rebase => self.land_unlanded(false),
        }
        let store = self.project.store();
        match step {
            Step::Show(count) => {
                let dabs = &self.dabs[self.shown..self.shown + count];
                let shown = self.preview.show(store, &self.index, dabs, &DrawsAll);
                assert_eq!(shown.unwrap().dabs, count, "shown");
                self.shown += count;
                None
            }
            Step::Land(count) => {
                let dabs = &self.dabs[self.landed..self.landed + count];
                apply_dabs(store, &mut self.index, &mut self.stroke, dabs).unwrap();
                self.landed += count;
                let began = Instant::now();
                let landed = self
                    .preview
                    .land(store, &self.index, count + with, &DrawsAll);
                self.landing += began.elapsed();
                Some(landed.unwrap())
            }
            Step::Drop(count) => {
                self.landed += count;
                let landed = self
                    .preview
                    .land(store, &self.index, count + with, &DrawsAll);
                Some(landed.unwrap())
            }
            Step::Evict => {
                store.evict_all().unwrap();
                None
            }
            Step::Later(count) => {
                let dabs = &self.dabs[self.landed..self.landed + count];
                apply_dabs(store, &mut self.index, &mut self.stroke, dabs).unwrap();
                self.landed += count;
                if self.landings == Landings::AtOnce {
                    self.unlanded += count;
                    return None;
                }
                let noted = self
                    .preview
                    .land_later(store, &self.index, count, &DrawsAll);
                Some(noted.unwrap())
            }
            Step::Settle => Some(self.preview.settle(store, &self.index, &DrawsAll).unwrap()),
            Step::Waiting => {
                let keys = finest_tiles(store);
                let made = self.preview.make_waiting(store, &self.index, &keys);
                made.unwrap();
                None
            }
            Step::Rebase => Some(self.preview.rebase(store, &self.index).unwrap()),
        }
    }

    /// Ends the stroke and closes the project.
    fn end(mut self) {
        self.preview.end_stroke(self.project.store()).unwrap();
        self.project.end_unrecorded_stroke().unwrap();
        drop(self.project.close(false));
    }
}

/// Takes `steps` over a stroke of `count` dabs; returns what is shown after each, what each
/// landing did, and the most previews that had something kept for a landing.
fn drawn(count: u32, steps: &[Step], afresh: bool) -> (Vec<Shown>, Vec<PreviewStats>, usize) {
    let mut run = Run::new(count, afresh);
    let mut shown = Vec::new();
    let mut landings = Vec::new();
    let mut kept = 0;
    for &step in steps {
        landings.extend(run.take(step));
        shown.push(Shown::of(run.project.store(), &run.preview));
        kept = kept.max(run.preview.kept_for_landings().0);
    }
    run.end();
    (shown, landings, kept)
}

/// Asserts that `steps` over a stroke of `count` dabs show the same whether each landing makes
/// its previews again from what they are or from the store, and that the first way handed the
/// store fewer previews.
fn assert_stands(count: u32, steps: &[Step]) {
    let (standing, stood, kept) = drawn(count, steps, false);
    let (afresh, remade, none_kept) = drawn(count, steps, true);
    assert!(kept > 0, "previews had their bases kept");
    assert!(
        none_kept > 0,
        "kept all the same when every landing remakes"
    );
    assert_eq!(standing.len(), afresh.len());
    let pairs = standing.iter().zip(&afresh).zip(steps).enumerate();
    for (n, ((with, without), step)) in pairs {
        assert!(
            with.finest == without.finest,
            "finest previews differ after step {n}, {step:?}"
        );
        assert!(
            with.display == without.display,
            "display previews differ after step {n}, {step:?}"
        );
        assert!(
            with.reached == without.reached,
            "what is kept of the tiles reached differs after step {n}, {step:?}"
        );
    }
    let previewed = standing.iter().any(|shown| shown.finest.len() > 1);
    let displayed = standing.iter().any(|shown| !shown.display.is_empty());
    assert!(previewed && displayed, "finest and display previews shown");
    let set = |landings: &[PreviewStats]| -> usize {
        landings.iter().map(|landing| landing.tiles_set).sum()
    };
    assert!(
        set(&stood) < set(&remade),
        "previews that stood weren't handed over again: {} against {}",
        set(&stood),
        set(&remade)
    );
}

#[test]
fn a_strokes_previews_made_again_from_what_they_are_are_those_made_from_the_store() {
    // Batches of every size, down to the last dab: a preview no dab still shown moves goes.
    let steps = [
        Step::Show(30),
        Step::Land(1),
        Step::Land(3),
        Step::Land(2),
        Step::Land(7),
        Step::Land(1),
        Step::Land(5),
        Step::Land(4),
        Step::Land(6),
        Step::Land(1),
    ];
    assert_stands(30, &steps);
}

#[test]
fn landings_between_a_strokes_new_dabs_leave_what_showing_them_all_at_once_leaves() {
    // The pen still drawing as its stroke lands: dabs shown between landings move previews a
    // landing made again, and reach tiles a landing found untouched.
    let steps = [
        Step::Show(8),
        Step::Land(2),
        Step::Show(5),
        Step::Land(3),
        Step::Land(1),
        Step::Show(1),
        Step::Show(9),
        Step::Land(6),
        Step::Show(7),
        Step::Land(4),
        Step::Land(9),
        Step::Land(5),
    ];
    assert_stands(30, &steps);
}

#[test]
fn dabs_dropped_unapplied_leave_the_previews_made_from_the_store_without_them() {
    // Dropped dabs land with the store as it was: every point they moved is made again though
    // its base hasn't changed.
    let steps = [
        Step::Show(24),
        Step::Land(4),
        Step::Drop(3),
        Step::Land(2),
        Step::Drop(6),
        Step::Drop(1),
        Step::Land(5),
    ];
    assert_stands(24, &steps);
}

#[test]
fn tiles_evicted_between_landings_are_compared_as_those_read_again() {
    // What a preview was made from is its own copy: the store may let the tile go and
    // evaluate it again, to the same bits.
    let steps = [
        Step::Show(20),
        Step::Land(3),
        Step::Evict,
        Step::Land(2),
        Step::Show(4),
        Step::Evict,
        Step::Land(6),
        Step::Land(5),
    ];
    assert_stands(24, &steps);
}

/// Takes `steps` over a stroke of `count` dabs, its landings taken in as `landings` says;
/// returns what is shown after each step, and how many landings were owed then.
fn deferred(count: u32, steps: &[Step], landings: Landings) -> Vec<(Shown, usize)> {
    let mut run = Run::new(count, false);
    run.landings = landings;
    let mut shown = Vec::new();
    for &step in steps {
        run.take(step);
        let owed = run.preview.owed();
        // A step that makes previews from the store's tiles has taken every landing in.
        let reads_the_store = matches!(
            step,
            Step::Show(_) | Step::Rebase | Step::Land(_) | Step::Drop(_) | Step::Settle
        );
        assert!(
            !reads_the_store || owed == 0,
            "{step:?} left {owed} landings owed"
        );
        shown.push((Shown::of(run.project.store(), &run.preview), owed));
    }
    run.end();
    shown
}

/// Asserts that landings taken in later show what landing at once shows.
///
/// `steps` over a stroke of `count` dabs show, after each landing noted, what they showed
/// before it, and wherever none is owed what landing the same dabs at once shows.
fn assert_taken_in_later(count: u32, steps: &[Step]) {
    let later = deferred(count, steps, Landings::Deferred);
    let at_once = deferred(count, steps, Landings::AtOnce);
    let mut left_owed = 0;
    let mut before: Option<&Shown> = None;
    let pairs = later.iter().zip(&at_once).zip(steps).enumerate();
    for (n, (((shown, owed), (oracle, _)), step)) in pairs {
        if *owed > 0 {
            left_owed += 1;
        }
        if let (Step::Later(_), true, Some(before)) = (step, *owed > 0, before) {
            assert!(
                shown.finest == before.finest && shown.display == before.display,
                "a landing not taken in changed what is shown: step {n}, {step:?}"
            );
            assert!(shown.reached == before.reached, "step {n}: what is kept");
        }
        // The oracle lands before the step that reads the store: it is at the deferred run's
        // state wherever that one owes nothing, and has landed nothing a `Later` step applied.
        if *owed == 0 && !matches!(step, Step::Later(_)) {
            assert!(
                shown.finest == oracle.finest,
                "finest previews differ from those landed at once after step {n}, {step:?}"
            );
            assert!(
                shown.display == oracle.display,
                "display previews differ from those landed at once after step {n}, {step:?}"
            );
            assert!(
                shown.reached == oracle.reached,
                "what is kept differs from a landing at once after step {n}, {step:?}"
            );
        }
        before = Some(shown);
    }
    assert!(left_owed > 0, "landings were left to take in later");
}

#[test]
fn landings_taken_in_later_show_the_surface_before_them_and_then_what_landing_at_once_shows() {
    let steps = [
        Step::Show(30),
        Step::Later(1),
        Step::Later(3),
        Step::Later(2),
        Step::Settle,
        Step::Later(7),
        Step::Settle,
        Step::Later(1),
        Step::Later(5),
        Step::Later(4),
        Step::Settle,
        Step::Land(2),
        Step::Later(4),
        // The stroke's last dab landed: taken in at once, and no preview is left.
        Step::Later(1),
    ];
    assert_taken_in_later(30, &steps);
    let later = deferred(30, &steps, Landings::Deferred);
    let (last, owed) = later.last().unwrap();
    assert_eq!(*owed, 0, "the last landing is taken in as it is noted");
    assert!(last.finest.is_empty(), "no preview left");
}

#[test]
fn a_call_that_reads_the_stores_tiles_takes_the_landings_owed_in_first() {
    // The stroke's own new dabs gather tiles from the store, a renderer's waiting tiles are
    // made from it, a rebase makes everything again, and a landing taken in at once takes the
    // earlier ones with it.
    let steps = [
        Step::Show(10),
        Step::Later(2),
        Step::Show(6),
        Step::Later(3),
        Step::Later(1),
        Step::Waiting,
        Step::Show(8),
        Step::Later(4),
        Step::Rebase,
        Step::Later(2),
        Step::Evict,
        Step::Land(3),
        Step::Later(5),
        Step::Drop(2),
        Step::Settle,
    ];
    assert_taken_in_later(24, &steps);
}

#[test]
fn what_is_kept_for_landings_is_counted_with_the_previews_state_and_goes_with_them() {
    let mut run = Run::new(12, false);
    run.take(Step::Show(12));
    let (kept, bytes) = run.preview.kept_for_landings();
    let store = run.project.store();
    assert_eq!(
        kept,
        store.previewed().count(),
        "a block kept for each preview made over the store's tile"
    );
    assert!(bytes > 0, "and counted");
    assert!(
        store.pen_down_bytes() >= bytes,
        "in the store's budget, with the previews' states: {} of {bytes}",
        store.pen_down_bytes()
    );
    // A landing replaces them, and the last leaves none: no preview is left to make again.
    run.take(Step::Land(5));
    let (after, _) = run.preview.kept_for_landings();
    assert_eq!(after, run.project.store().previewed().count());
    run.take(Step::Land(7));
    assert_eq!(
        run.preview.kept_for_landings(),
        (0, 0),
        "gone with the previews"
    );
    run.end();
}

/// A measurement, printed and asserting nothing of time: what landing a stroke's dabs costs
/// the previews, batch by batch, made again from what they are and made from the store.
///
/// The tests' stroke, 240 dabs shown across four tiles a face (each dab about a sixth of a
/// tile wide, so a batch's dabs move a part of the points of the tiles they reach), landed five
/// at a time; the finest work is left out of the time.
#[test]
#[ignore = "a measurement, printed: run it alone on a quiet machine, with --no-capture"]
fn landing_a_stroke_five_dabs_at_a_time_is_timed() {
    for afresh in [true, false, true, false] {
        let mut run = Run::new(240, afresh);
        run.take(Step::Show(240));
        let mut set = 0;
        for _ in 0..47 {
            set += run.take(Step::Land(5)).map_or(0, |landed| landed.tiles_set);
        }
        let way = if afresh {
            "made from the store"
        } else {
            "made again from what they are"
        };
        println!(
            "  47 landings, previews {way}: {:.2?} in all, {set} previews handed over",
            run.landing
        );
        run.end();
    }
}

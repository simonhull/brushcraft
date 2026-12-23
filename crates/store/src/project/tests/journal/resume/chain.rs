//! Restoring a chain of open strokes.
//!
//! A crash with several strokes open, the oldest landing and the later ones begun behind it,
//! their dabs placed and none landed, restores every one of them in op order: each resumes once
//! the one before it has landed and ended, on the surface it left. A stroke whose earlier one
//! can't be used can't be either, and a closed stroke never hides an open one.

use super::roll_over::{crash_now, fail_and_roll_over, landing_with_shapes};
use super::*;
use crate::project::tests::journal::pen_down::assert_save_point;
use crate::tiles::{PenDownPoint, ReservedOp};

/// A stroke begun behind the newest open one: its op reserved, its dabs journalled, none landed.
pub(super) struct Behind {
    /// The op reserved for it.
    pub(super) reserved: ReservedOp,
    /// The edit of each dab, by index.
    pub(super) edits: Vec<Edit>,
    /// The dabs placed so far.
    placed: u32,
}

impl Behind {
    /// Begins a stroke behind the newest open one on `project`, with room for `count` dabs on
    /// the finest level, their edits from `seed`.
    pub(super) fn begin(project: &mut Project, count: u32, seed: u64) -> Self {
        let edits = top_edits(&project.store().working().mesh(), count, seed);
        let reserved = project.begin_stroke_after().unwrap();
        Self {
            reserved,
            edits,
            placed: 0,
        }
    }

    /// Its op.
    pub(super) fn op(&self) -> OpId {
        self.reserved.op()
    }

    /// Places the next `count` dabs: journals them.
    pub(super) fn place(&mut self, project: &mut Project, count: u32) {
        let next = self.placed + count;
        project
            .journal_placed_after(&self.reserved, &dabs(self.placed..next))
            .unwrap();
        self.placed = next;
    }

    /// Its edits, the token given up: the project it was reserved on has crashed.
    pub(super) fn crashed(self) -> Vec<Edit> {
        self.reserved.abandon_with_store_gone();
        self.edits
    }
}

/// Every stroke `found` offers, each usable: their ops, in the order offered.
pub(super) fn usable(found: Vec<Result<OpenStroke, JournalUnusable>>) -> Vec<OpenStroke> {
    let usable = found
        .into_iter()
        .map(|stroke| stroke.expect("a stroke to land"));
    usable.collect()
}

/// Resumes `open`, a stroke a restore found whose dabs are `edits`, waits until it may land, lands
/// every dab not landed into `project` and `map`, and ends it.
pub(super) fn resume_and_land(
    project: &mut Project,
    open: OpenStroke,
    edits: &[Edit],
    map: &mut CorrectionMap,
) {
    let stroke = resume(project, open, edits);
    land_the_rest(project, stroke, map);
}

/// Resumes `open`, a stroke a restore found whose dabs are `edits`: it is the open stroke again.
fn resume(project: &mut Project, open: OpenStroke, edits: &[Edit]) -> Stroke {
    let (op, landed) = (open.op(), open.landed());
    let placed = landed + u32::try_from(open.dabs().len()).unwrap();
    project.resume_stroke(open).unwrap();
    assert_eq!(project.store().current_op(), Some(op), "its op again");
    Stroke {
        op,
        edits: edits.to_vec(),
        placed,
        landed,
    }
}

/// Waits until `stroke`, the open one, may land, lands every dab of it not landed into `project`
/// and `map`, and ends it.
fn land_the_rest(project: &mut Project, mut stroke: Stroke, map: &mut CorrectionMap) {
    project.wait_to_land().unwrap();
    let left = stroke.placed - stroke.landed;
    stroke.land(project, map, left);
    project.end_unrecorded_stroke().unwrap();
}

/// Asserts that a restore of `dir`'s recovery file again finds no stroke open, and the tiles of
/// `map`. Closes it.
fn assert_restores_finished(dir: &TestDir, map: &CorrectionMap) {
    let mut again = restore(dir);
    assert!(again.take_open_strokes().is_empty(), "every stroke ended");
    assert_tiles(&mut again, map, "restored again");
    again.close(false).unwrap();
}

#[test]
fn two_open_strokes_restore_in_op_order_and_the_later_lands_on_the_surface_the_earlier_left() {
    // The review's first scratch case: a 20 placed and 8 landed, b behind it with 3 placed, b's
    // batch the file's last.
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let mut project = new_project(&dir);
    let mut a = begin_on_top(&mut project, 20, 141);
    a.place(&mut project, 20);
    a.land(&mut project, &mut map, 8);
    let mut b = Behind::begin(&mut project, 3, 142);
    b.place(&mut project, 3);
    flush(&mut project);
    let b_op = b.op();
    let last = batches(&mut project).pop().unwrap();
    assert_eq!(last.op(), b_op, "b's batch last");
    drop(project);
    let b_edits = b.crashed();

    let mut restored = restore(&dir);
    assert_tiles(&mut restored, &map, "a's 8 dabs landed");
    let [first, second]: [OpenStroke; 2] = usable(restored.take_open_strokes()).try_into().unwrap();
    assert_eq!((first.op(), first.landed()), (a.op, 8), "a first");
    assert_eq!(first.dabs(), dabs(8..20), "a's dabs not landed");
    assert_eq!(first.pen_down(), PenDown::Base, "a's own surface");
    assert_eq!(first.after(), None, "a waits for none");
    assert_eq!((second.op(), second.landed()), (b_op, 0), "then b");
    assert_eq!(second.dabs(), dabs(0..3), "b's dabs");
    assert_eq!(second.pen_down(), PenDown::After(a.op), "after a");
    assert_eq!(second.after(), Some(a.op), "b waits for a");
    assert!(restored.take_open_strokes().is_empty(), "taken once");

    // b resumes only once a has landed and ended.
    let early = restored.resume_stroke(second).unwrap_err();
    assert!(
        matches!(early.error(), ProjectError::NotResumable(op) if *op == b_op),
        "{early:?}"
    );
    let given_back = early.into_stroke();
    resume_and_land(&mut restored, first, &a.edits, &mut map);
    resume_and_land(&mut restored, given_back, &b_edits, &mut map);
    crash::poll_until_idle(&mut restored);
    assert_tiles(&mut restored, &map, "every dab of a, then every dab of b");
    restored.close(true).unwrap();
    assert_restores_finished(&dir, &map);
}

#[test]
fn three_open_strokes_restore_in_op_order_each_on_the_surface_the_one_before_left() {
    // b's and c's batches are not the file's last: a's count alone came after them.
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let mut project = new_project(&dir);
    let mut a = begin_on_top(&mut project, 30, 143);
    a.place(&mut project, 30);
    a.land(&mut project, &mut map, 5);
    let mut b = Behind::begin(&mut project, 12, 144);
    b.place(&mut project, 8);
    flush(&mut project);
    b.place(&mut project, 4);
    let mut c = Behind::begin(&mut project, 6, 145);
    c.place(&mut project, 6);
    a.land(&mut project, &mut map, 4);
    flush(&mut project);
    a.land(&mut project, &mut map, 3);
    flush(&mut project);
    let ops = [a.op, b.op(), c.op()];
    assert_eq!(
        batches(&mut project).pop().unwrap(),
        batch_of(a.op, 30..30, 12),
        "a's count last"
    );
    drop(project);
    let (b_edits, c_edits) = (b.crashed(), c.crashed());

    let mut restored = restore(&dir);
    assert_tiles(&mut restored, &map, "a's 12 dabs landed");
    let found = usable(restored.take_open_strokes());
    let offered: Vec<(OpId, u32, usize, PenDown)> = found
        .iter()
        .map(|open| (open.op(), open.landed(), open.dabs().len(), open.pen_down()))
        .collect();
    assert_eq!(
        offered,
        vec![
            (ops[0], 12, 18, PenDown::Base),
            (ops[1], 0, 12, PenDown::After(ops[0])),
            (ops[2], 0, 6, PenDown::After(ops[1])),
        ],
        "in op order, each after the one before"
    );
    let every_edit = [a.edits, b_edits, c_edits];
    let landing = found.into_iter().zip(&every_edit);
    for (open, edits) in landing {
        resume_and_land(&mut restored, open, edits, &mut map);
    }
    crash::poll_until_idle(&mut restored);
    assert_tiles(&mut restored, &map, "every dab of each, in op order");
    restored.close(true).unwrap();
    assert_restores_finished(&dir, &map);
}

#[test]
fn strokes_never_resumed_keep_their_ops_from_being_handed_out_and_are_closed_by_the_next_op() {
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let mut project = new_project(&dir);
    let mut a = begin_on_top(&mut project, 20, 146);
    a.place(&mut project, 20);
    a.land(&mut project, &mut map, 4);
    let mut b = Behind::begin(&mut project, 3, 147);
    b.place(&mut project, 3);
    flush(&mut project);
    a.land(&mut project, &mut map, 2);
    flush(&mut project);
    let b_op = b.op();
    drop(project);
    drop(b.crashed());

    let mut restored = restore(&dir);
    assert_eq!(usable(restored.take_open_strokes()).len(), 2, "both found");
    let next = restored.begin_stroke().unwrap();
    assert!(
        next > b_op,
        "{next:?} after b's {b_op:?}, which only its batches hold"
    );
    restored.end_unrecorded_stroke().unwrap();
    restored.close(true).unwrap();
    assert_restores_finished(&dir, &map);
}

#[test]
fn an_unusable_oldest_stroke_makes_every_later_one_unusable() {
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let mut project = new_project(&dir);
    // A roll-over in the middle of a stroke that kept no shapes: its pen-down is unknown.
    let mut a = begin_on_top(&mut project, 20, 148);
    a.place(&mut project, 10);
    flush(&mut project);
    a.land(&mut project, &mut map, 4);
    fail_and_roll_over(&mut project);
    let mut b = Behind::begin(&mut project, 3, 149);
    b.place(&mut project, 3);
    let mut c = Behind::begin(&mut project, 2, 150);
    c.place(&mut project, 2);
    flush(&mut project);
    let b_op = b.op();
    drop(project);
    drop((b.crashed(), c.crashed()));

    let mut restored = restore(&dir);
    let found: Vec<Result<(), JournalUnusable>> = restored
        .take_open_strokes()
        .into_iter()
        .map(|found| found.map(drop))
        .collect();
    let a_why = JournalUnusable::PenDownUnknown;
    let b_why = JournalUnusable::EarlierUnusable {
        earlier: a.op,
        why: Box::new(a_why.clone()),
    };
    let c_why = JournalUnusable::EarlierUnusable {
        earlier: b_op,
        why: Box::new(b_why.clone()),
    };
    assert_eq!(
        found,
        vec![Err(a_why), Err(b_why), Err(c_why)],
        "each with its own reason, the earlier's behind it"
    );
    assert_tiles(&mut restored, &map, "the tiles restored alone");
    restored.close(false).unwrap();
}

#[test]
fn a_stroke_begun_after_the_one_before_ended_restores_from_its_own_cut() {
    // The review's second scratch case: a ended, b begun, its cut durable and 2 of its dabs
    // landed; its batches went from after a to its own save point.
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let mut project = new_project(&dir);
    let mut a = begin_on_top(&mut project, 20, 151);
    a.place(&mut project, 20);
    a.land(&mut project, &mut map, 6);
    let mut b = Behind::begin(&mut project, 8, 152);
    b.place(&mut project, 5);
    flush(&mut project);
    a.land(&mut project, &mut map, 14);
    project.end_unrecorded_stroke().unwrap();
    let b_op = b.op();
    let begun = project.begin_reserved_stroke(b.reserved);
    assert_eq!(begun.map_err(|e| e.into_parts().1).unwrap(), b_op);
    let mut b = Stroke {
        op: b_op,
        edits: b.edits,
        placed: 5,
        landed: 0,
    };
    project.wait_to_land().unwrap();
    flush(&mut project);
    b.place(&mut project, 3);
    b.land(&mut project, &mut map, 2);
    flush(&mut project);
    let named: Vec<PenDown> = batches(&mut project)
        .iter()
        .filter(|batch| batch.op() == b_op)
        .map(DabBatch::pen_down)
        .collect();
    assert_eq!(named.first(), Some(&PenDown::After(a.op)), "{named:?}");
    let Some(&PenDown::At(cut)) = named.last() else {
        panic!("its own cut last: {named:?}");
    };
    drop(project);

    let mut restored = restore(&dir);
    let [open]: [OpenStroke; 1] = usable(restored.take_open_strokes()).try_into().unwrap();
    assert_eq!((open.op(), open.landed()), (b_op, 2), "b alone, 2 landed");
    assert_eq!(open.dabs(), dabs(2..8), "its dabs not landed");
    assert_eq!(open.pen_down(), PenDown::At(cut), "its own cut");
    assert_eq!(open.after(), None, "nothing to wait for");
    let edits = b.edits;
    resume_and_land(&mut restored, open, &edits, &mut map);
    crash::poll_until_idle(&mut restored);
    assert_tiles(&mut restored, &map, "every dab of a, then of b");
    restored.close(true).unwrap();
    assert_restores_finished(&dir, &map);
}

/// A project whose stroke b waited, its op not begun, through a roll-over.
///
/// The stroke before it, a, has landed 20 dabs and ended, into `map`; b has placed 5 of its 8.
/// The fresh file names no save point for the surface b waits on, so its one batch there says it
/// is unknown. The edits are from `seed`. A stroke before a moved every vertex b moves, half
/// as far, so b finds sculpting in each tile it changes.
fn waiting_through_a_roll_over(
    dir: &TestDir,
    map: &mut CorrectionMap,
    seed: u64,
) -> (Project, Behind) {
    let mut project = new_project(dir);
    let under_b: Vec<Edit> = top_edits(&mesh(), 8, seed + 1)
        .into_iter()
        .map(|edit| Edit {
            c: edit.c * 0.5,
            ..edit
        })
        .collect();
    project.begin_stroke_and_wait().unwrap();
    apply_dabs(project.store(), map, &under_b);
    project.end_unrecorded_stroke().unwrap();
    let mut a = begin_on_top(&mut project, 20, seed);
    a.place(&mut project, 20);
    let mut b = Behind::begin(&mut project, 8, seed + 1);
    b.place(&mut project, 3);
    a.land(&mut project, map, 20);
    project.end_unrecorded_stroke().unwrap();
    flush(&mut project);
    b.place(&mut project, 2);
    fail_and_roll_over(&mut project);
    flush(&mut project);
    assert_eq!(batches(&mut project), vec![unknown(b.op())], "b waits");
    (project, b)
}

/// The batch a stroke `op` waiting through a roll-over ([`waiting_through_a_roll_over`]) has.
fn unknown(op: OpId) -> DabBatch {
    batch_at(op, PenDown::Unknown, 0..5, 0).with_dab_format(FORMAT)
}

/// Begins the op of `b`, the stroke before it ended: it is the open stroke from now on.
fn begin_op(project: &mut Project, b: Behind) -> Stroke {
    let op = b.op();
    let begun = project.begin_reserved_stroke(b.reserved);
    assert_eq!(begun.map_err(|e| e.into_parts().1).unwrap(), op, "its op");
    Stroke {
        op,
        edits: b.edits,
        placed: b.placed,
        landed: 0,
    }
}

/// The save point the last batch of `project`'s recovery file names.
fn last_named(project: &mut Project) -> u64 {
    let written = batches(project);
    let Some(PenDown::At(cut)) = written.last().map(DabBatch::pen_down) else {
        panic!("its own cut last: {written:?}");
    };
    cut
}

/// The surface a stroke found as it began, as the live project had it.
struct Found {
    /// The save point its batches name.
    cut: u64,
    /// The dabs landed before it.
    map: CorrectionMap,
    /// The live pen-down shape of each tile its landed dabs changed.
    shapes: BTreeMap<TileKey, PenDownShape>,
}

impl Found {
    /// The surface of a stroke that has landed nothing, begun on the dabs of `map`, its batches
    /// naming the save point at `cut`.
    fn untouched(cut: u64, map: &CorrectionMap) -> Self {
        Self {
            cut,
            map: map.clone(),
            shapes: BTreeMap::new(),
        }
    }
}

/// Crashes `project` and asserts that a restore offers its one open stroke, `b`, whole.
///
/// The save point its batches name must hold `found`, the surface it found, and its pen-down
/// shapes be the live ones. `map` holds the dabs landed, and the rest must land where the live
/// project would have put them.
fn assert_crash_restores(
    dir: &TestDir,
    project: Project,
    b: &Stroke,
    map: &mut CorrectionMap,
    found: &Found,
) {
    let recovery = project.recovery_path().unwrap().to_path_buf();
    crash_now(project);
    assert_save_point(&recovery, found.cut, &found.map, "the surface b found");
    let mut restored = restore(dir);
    assert_tiles(&mut restored, map, "a, and b's dabs landed");
    let [open]: [OpenStroke; 1] = usable(restored.take_open_strokes()).try_into().unwrap();
    assert_eq!((open.op(), open.landed()), (b.op, b.landed), "b alone");
    assert_eq!(open.dabs(), dabs(b.landed..b.placed), "its dabs not landed");
    assert_eq!(open.pen_down(), PenDown::At(found.cut), "its own cut");
    assert_eq!(open.after(), None, "nothing to wait for");
    let changed = keys_of(&mesh(), &b.edits[..b.landed as usize]);
    let keys: BTreeSet<TileKey> = open.pen_down_keys().copied().collect();
    assert_eq!(keys, changed, "the tiles its landed dabs changed");
    let resumed = resume(&mut restored, open, &b.edits);
    for key in &changed {
        let live = found.shapes.get(key);
        assert!(live.is_some(), "{key:?}: a live shape to compare");
        assert_eq!(
            restored.store().pen_down_shape(key),
            live,
            "{key:?}: the live shape, bit for bit"
        );
    }
    land_the_rest(&mut restored, resumed, map);
    crash::poll_until_idle(&mut restored);
    assert_tiles(&mut restored, map, "every dab of a, then of b");
    restored.close(true).unwrap();
    assert_restores_finished(dir, map);
}

/// Asserts that a stroke waiting through a roll-over, which then begins, places 3 more dabs and
/// lands `landed`, is restored whole after a crash. The edits are from `seed`.
fn assert_waiting_stroke_survives_a_roll_over(seed: u64, landed: u32) {
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let (mut project, waiting) = waiting_through_a_roll_over(&dir, &mut map, seed);
    let mut b = begin_op(&mut project, waiting);
    project.wait_to_land().unwrap();
    b.place(&mut project, 3);
    flush(&mut project);
    let cut = last_named(&mut project);
    let own_cut = batch_at(b.op, PenDown::At(cut), 5..8, 0).with_dab_format(FORMAT);
    assert_eq!(
        batches(&mut project),
        vec![unknown(b.op), own_cut],
        "unknown, then its own cut"
    );
    let mut found = Found::untouched(cut, &map);
    let to_change: Vec<TileKey> = keys_of(&mesh(), &b.edits[..landed as usize])
        .into_iter()
        .collect();
    assert!(
        to_change
            .iter()
            .all(|key| project.store().working().contains(key)),
        "it changes tiles sculpted before it"
    );
    project.store().keep_pen_down(&to_change).unwrap();
    let shapes = to_change
        .iter()
        .map(|key| (*key, project.store().pen_down_shape(key).unwrap().clone()));
    found.shapes = shapes.collect();
    b.land(&mut project, &mut map, landed);
    flush(&mut project);
    assert!(project.open_stroke_restorable(), "the app is told it is");
    assert_crash_restores(&dir, project, &b, &mut map, &found);
}

#[test]
fn a_waiting_stroke_whole_before_the_roll_over_is_restorable_once_its_op_begins() {
    // Nothing is placed or landed after its op begins, so no dab or count carries its own cut.
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let (mut project, waiting) = waiting_through_a_roll_over(&dir, &mut map, 172);
    let b = begin_op(&mut project, waiting);
    project.wait_to_land().unwrap();
    flush(&mut project);
    assert!(project.open_stroke_restorable(), "the app is told it is");
    assert!(project.flushed(), "and that the file holds it");
    let settled = project.store().open_pen_down();
    let Some(PenDownPoint::Known(PenDown::At(cut))) = settled else {
        panic!("its own cut is durable: {settled:?}");
    };
    let found = Found::untouched(cut, &map);
    assert_crash_restores(&dir, project, &b, &mut map, &found);
}

/// The batch of no dabs that says stroke `op`'s surface, unknown until then ([`unknown`]), is the
/// save point at `cut`.
fn now_known(op: OpId, cut: u64) -> DabBatch {
    batch_at(op, PenDown::At(cut), 5..5, 0).with_dab_format(FORMAT)
}

/// Asserts that the frame loop's calls alone flush the batch naming a waiting stroke's own cut.
///
/// It is written once, and the project isn't flushed before. `unflushed` more dabs are placed
/// before the stroke's op begins, so with some its cut is a flush's, and with none it is the save
/// point the file has. The edits are from `seed`.
fn assert_own_cut_flushes_by_itself(seed: u64, unflushed: u32) {
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let (mut project, mut waiting) = waiting_through_a_roll_over(&dir, &mut map, seed);
    waiting.place(&mut project, unflushed);
    let b = begin_op(&mut project, waiting);
    assert!(!project.flushed(), "its own cut isn't in a batch yet");
    crash::poll_until_idle(&mut project);
    assert!(project.open_stroke_restorable(), "its cut is durable");
    assert!(!project.flushed(), "but no batch names it");

    // A tick starts the flush, held in flight with the batch in its cut.
    let later = Instant::now() + FLUSH_INTERVAL * 2;
    project.writer.as_ref().unwrap().pause(true);
    project.tick(later).unwrap();
    assert!(!project.writer.as_ref().unwrap().is_idle(), "in flight");
    assert!(!project.store().has_journal_work(), "not due twice");
    assert!(!project.flushed(), "not durable yet");
    project.writer.as_ref().unwrap().pause(false);
    crash::poll_until_idle(&mut project);
    assert!(project.flushed(), "durable");
    let cut = last_named(&mut project);
    let written = batches(&mut project);
    let last = batch_at(b.op, PenDown::At(cut), b.placed..b.placed, 0).with_dab_format(FORMAT);
    assert_eq!(written.last(), Some(&last), "of no dabs");
    let naming_it = written
        .iter()
        .filter(|batch| batch.pen_down() == PenDown::At(cut));
    assert_eq!(naming_it.count(), 1, "{written:?}");

    let points = project.store().working().save_points().unwrap();
    project.tick(later + FLUSH_INTERVAL * 2).unwrap();
    assert!(project.writer.as_ref().unwrap().is_idle(), "nothing due");
    flush(&mut project);
    assert_eq!(batches(&mut project), written, "written once");
    assert_eq!(
        project.store().working().save_points().unwrap(),
        points,
        "no flush since"
    );
    let found = Found::untouched(cut, &map);
    assert_crash_restores(&dir, project, &b, &mut map, &found);
}

#[test]
fn a_waiting_stroke_s_own_cut_is_flushed_once_with_no_dab_placed_or_landed_since() {
    assert_own_cut_flushes_by_itself(174, 0);
    assert_own_cut_flushes_by_itself(176, 2);
}

/// Asserts that a crash once a waiting stroke's own cut is durable, but not yet the batch naming
/// it, restores the tiles alone. The arguments are as for [`assert_own_cut_flushes_by_itself`].
fn assert_unnamed_cut_restores_the_tiles_alone(seed: u64, unflushed: u32) {
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let (mut project, mut waiting) = waiting_through_a_roll_over(&dir, &mut map, seed);
    waiting.place(&mut project, unflushed);
    let b = begin_op(&mut project, waiting);
    crash::poll_until_idle(&mut project);
    let settled = project.store().open_pen_down();
    assert!(
        matches!(settled, Some(PenDownPoint::Known(PenDown::At(_)))),
        "its own cut is durable: {settled:?}"
    );
    let written = batches(&mut project);
    assert!(
        written
            .iter()
            .all(|batch| batch.op() == b.op && batch.pen_down() == PenDown::Unknown),
        "no batch names it: {written:?}"
    );
    assert!(!project.flushed(), "so the app isn't told it is safe");
    crash_now(project);
    assert_tiles_alone(restore(&dir), &map, &JournalUnusable::PenDownUnknown);
}

#[test]
fn a_crash_before_a_waiting_stroke_s_own_cut_is_named_restores_the_tiles_alone() {
    assert_unnamed_cut_restores_the_tiles_alone(186, 0);
    assert_unnamed_cut_restores_the_tiles_alone(188, 2);
}

#[test]
fn a_stroke_behind_one_a_roll_over_left_unknown_restores_and_lands_after_it() {
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let (mut project, waiting) = waiting_through_a_roll_over(&dir, &mut map, 190);
    let mut c = Behind::begin(&mut project, 4, 192);
    c.place(&mut project, 3);
    // Both wait through a second roll-over: c names b still, whose surface is unknown again.
    fail_and_roll_over(&mut project);
    flush(&mut project);
    let (b_op, c_op) = (waiting.op(), c.op());
    let c_batch = batch_at(c_op, PenDown::After(b_op), 0..3, 0).with_dab_format(FORMAT);
    assert_eq!(
        batches(&mut project),
        vec![unknown(b_op), c_batch.clone()],
        "both written again"
    );
    let mut b = begin_op(&mut project, waiting);
    flush(&mut project);
    let cut = last_named(&mut project);
    assert_eq!(
        batches(&mut project),
        vec![unknown(b_op), c_batch, now_known(b_op, cut)],
        "b's own cut, and nothing more of c"
    );
    let a_left = map.clone();
    b.land(&mut project, &mut map, 2);
    flush(&mut project);
    assert!(
        project.open_stroke_restorable() && project.flushed(),
        "safe"
    );
    let recovery = project.recovery_path().unwrap().to_path_buf();
    crash_now(project);
    let c_edits = c.crashed();
    assert_save_point(&recovery, cut, &a_left, "the surface b found");

    let mut restored = restore(&dir);
    assert_tiles(&mut restored, &map, "a, and b's 2 dabs landed");
    let [first, second]: [OpenStroke; 2] = usable(restored.take_open_strokes()).try_into().unwrap();
    assert_eq!((first.op(), first.landed()), (b_op, 2), "b first");
    assert_eq!(first.dabs(), dabs(2..5), "b's dabs not landed");
    assert_eq!(first.pen_down(), PenDown::At(cut), "b's own cut");
    assert_eq!((second.op(), second.landed()), (c_op, 0), "then c");
    assert_eq!(second.dabs(), dabs(0..3), "c's dabs");
    assert_eq!(second.after(), Some(b_op), "c waits for b");
    resume_and_land(&mut restored, first, &b.edits, &mut map);
    assert_tiles(&mut restored, &map, "the surface b leaves c");
    resume_and_land(&mut restored, second, &c_edits, &mut map);
    crash::poll_until_idle(&mut restored);
    assert_tiles(&mut restored, &map, "every dab of a, of b, then of c");
    restored.close(true).unwrap();
    assert_restores_finished(&dir, &map);
}

#[test]
fn a_waiting_stroke_restored_after_its_own_cut_writes_nothing_until_it_lands() {
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let (mut project, waiting) = waiting_through_a_roll_over(&dir, &mut map, 184);
    drop(begin_op(&mut project, waiting));
    flush(&mut project);
    crash_now(project);
    let mut restored = restore(&dir);
    let written = batches(&mut restored);
    let [open]: [OpenStroke; 1] = usable(restored.take_open_strokes()).try_into().unwrap();
    restored.resume_stroke(open).unwrap();
    assert!(!restored.store().has_journal_work(), "the file says it all");
    flush(&mut restored);
    assert_eq!(batches(&mut restored), written, "nothing written again");
    restored.close(false).unwrap();
}

#[test]
fn a_flush_abandoned_with_a_waiting_stroke_s_own_cut_writes_it_with_the_next() {
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let (mut project, waiting) = waiting_through_a_roll_over(&dir, &mut map, 178);
    let b = begin_op(&mut project, waiting);
    let (_, cut) = project.store().cut_journal().unwrap();
    assert!(!project.store().has_journal_work(), "in flight");
    project.store().drop_journal_cut();
    assert!(!project.flushed(), "due again");
    flush(&mut project);
    let named = last_named(&mut project);
    assert_eq!(cut, vec![now_known(b.op, named)], "the batch dropped");
    assert_eq!(
        batches(&mut project),
        vec![unknown(b.op), now_known(b.op, named)],
        "written once"
    );
    project.close(false).unwrap();
}

#[test]
fn a_roll_over_before_or_after_a_waiting_stroke_s_own_cut_is_written_carries_it() {
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let (mut project, waiting) = waiting_through_a_roll_over(&dir, &mut map, 180);
    let mut b = begin_op(&mut project, waiting);
    // The flush that was to write it fails.
    let whole = |op, cut, placed| {
        vec![batch_at(op, PenDown::At(cut), 0..placed, 0).with_dab_format(FORMAT)]
    };
    let points = fail_and_roll_over(&mut project);
    flush(&mut project);
    assert_eq!(
        batches(&mut project),
        whole(b.op, points[0], 5),
        "carried, naming the fresh file's cut, and nothing more due"
    );
    assert!(project.flushed(), "nothing due");
    // The next one fails too, the batch naming its cut written.
    b.place(&mut project, 1);
    let again = fail_and_roll_over(&mut project);
    flush(&mut project);
    assert_eq!(
        batches(&mut project),
        whole(b.op, again[0], 6),
        "carried again"
    );
    assert!(project.flushed(), "nothing due");
    let found = Found::untouched(again[0], &map);
    assert_crash_restores(&dir, project, &b, &mut map, &found);
}

#[test]
fn a_save_after_a_waiting_stroke_s_own_cut_is_written_leaves_nothing_due() {
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let (mut project, waiting) = waiting_through_a_roll_over(&dir, &mut map, 182);
    let mut b = begin_op(&mut project, waiting);
    flush(&mut project);
    let cut = last_named(&mut project);
    assert_eq!(
        batches(&mut project),
        vec![unknown(b.op), now_known(b.op, cut)],
        "its own cut"
    );
    b.land(&mut project, &mut map, 5);
    assert_saved(project.save_as(&dir.path("p.bcrf")));
    flush(&mut project);
    assert_eq!(batches(&mut project), Vec::new(), "every dab in the save");
    assert!(project.flushed(), "nothing due");
    // A save in the middle of a stroke that landed dabs: no save point holds its surface, ever.
    b.place(&mut project, 1);
    flush(&mut project);
    flush(&mut project);
    let after_save = batch_at(b.op, PenDown::Unknown, 5..6, 5).with_dab_format(FORMAT);
    assert_eq!(batches(&mut project), vec![after_save], "once");
    assert!(project.flushed(), "an unknown that stays is due no batch");
    assert!(!project.open_stroke_restorable(), "and said so");
    project.close(false).unwrap();
}

#[test]
fn a_roll_over_between_two_strokes_keeps_the_waiting_one_restorable() {
    assert_waiting_stroke_survives_a_roll_over(166, 0);
    assert_waiting_stroke_survives_a_roll_over(168, 2);
}

#[test]
fn a_stroke_after_one_that_ended_in_the_file_resumes_at_once_on_the_restored_tiles() {
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let mut project = new_project(&dir);
    let mut a = begin_on_top(&mut project, 10, 153);
    a.place(&mut project, 10);
    let mut b = Behind::begin(&mut project, 4, 154);
    b.place(&mut project, 4);
    a.land(&mut project, &mut map, 10);
    project.end_unrecorded_stroke().unwrap();
    flush(&mut project);
    let b_op = b.op();
    drop(project);
    let b_edits = b.crashed();

    let mut restored = restore(&dir);
    assert_tiles(&mut restored, &map, "every dab of a");
    let [open]: [OpenStroke; 1] = usable(restored.take_open_strokes()).try_into().unwrap();
    assert_eq!(open.op(), b_op, "b alone: a's batches close it");
    assert_eq!(open.pen_down(), PenDown::After(a.op), "named after a");
    assert_eq!(
        open.after(),
        None,
        "a ended in the file: the tiles are its surface"
    );
    resume_and_land(&mut restored, open, &b_edits, &mut map);
    crash::poll_until_idle(&mut restored);
    assert_tiles(&mut restored, &map, "every dab of b on them");
    restored.close(true).unwrap();
    assert_restores_finished(&dir, &map);
}

#[test]
fn a_dropped_stroke_s_closing_batch_last_never_hides_the_open_one_before_it() {
    // The review's third scratch case.
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let mut project = new_project(&dir);
    let mut a = begin_on_top(&mut project, 20, 155);
    a.place(&mut project, 10);
    a.land(&mut project, &mut map, 4);
    let mut b = Behind::begin(&mut project, 3, 156);
    b.place(&mut project, 3);
    flush(&mut project);
    let b_op = b.op();
    assert_eq!(project.drop_stroke_after(b.reserved), vec![b_op]);
    flush(&mut project);
    let last = batches(&mut project).pop().unwrap();
    assert_eq!(
        (last.op(), last.landed(), last.placed()),
        (b_op, 3, 3),
        "b's closing batch last"
    );
    drop(project);

    let mut restored = restore(&dir);
    let [open]: [OpenStroke; 1] = usable(restored.take_open_strokes()).try_into().unwrap();
    assert_eq!((open.op(), open.landed()), (a.op, 4), "a, still open");
    assert_eq!(open.dabs(), dabs(4..10), "its dabs not landed");
    resume_and_land(&mut restored, open, &a.edits, &mut map);
    assert_tiles(&mut restored, &map, "every dab of a");
    restored.close(false).unwrap();
}

#[test]
fn a_roll_over_with_strokes_open_behind_the_landing_one_keeps_them_all_restorable() {
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let (mut project, landing, live) = landing_with_shapes(&dir, &mut map, 157);
    let mut b = Behind::begin(&mut project, 4, 158);
    b.place(&mut project, 4);
    let mut c = Behind::begin(&mut project, 2, 159);
    c.place(&mut project, 2);
    let points = fail_and_roll_over(&mut project);
    let [cut, _] = points[..] else {
        panic!("the pen-down cut and the fill's own: {points:?}");
    };
    let (a_op, b_op, c_op) = (landing.op, b.op(), c.op());
    let carried = vec![
        batch_at(a_op, PenDown::At(cut), 9..30, 9).with_dab_format(FORMAT),
        batch_at(b_op, PenDown::After(a_op), 0..4, 0).with_dab_format(FORMAT),
        batch_at(c_op, PenDown::After(b_op), 0..2, 0).with_dab_format(FORMAT),
    ];
    assert_eq!(batches(&mut project), carried, "each carried, in op order");
    crash_now(project);
    let behind = [b.crashed(), c.crashed()];

    let mut restored = restore(&dir);
    let found = usable(restored.take_open_strokes());
    let offered: Vec<(OpId, PenDown)> = found
        .iter()
        .map(|open| (open.op(), open.pen_down()))
        .collect();
    assert_eq!(
        offered,
        vec![
            (a_op, PenDown::At(cut)),
            (b_op, PenDown::After(a_op)),
            (c_op, PenDown::After(b_op)),
        ],
        "every one restorable"
    );
    let mut found = found.into_iter();
    restored.resume_stroke(found.next().unwrap()).unwrap();
    let changed = keys_of(&mesh(), &landing.edits[..9]);
    for key in &changed {
        assert_eq!(
            restored.store().pen_down_shape(key),
            live.get(key),
            "{key:?}: a's live shape"
        );
    }
    let mut a = Stroke {
        op: a_op,
        edits: landing.edits,
        placed: 30,
        landed: 9,
    };
    a.land(&mut restored, &mut map, 21);
    restored.end_unrecorded_stroke().unwrap();
    let rest = found.zip(&behind);
    for (open, edits) in rest {
        resume_and_land(&mut restored, open, edits, &mut map);
    }
    crash::poll_until_idle(&mut restored);
    assert_tiles(&mut restored, &map, "every dab of each, in op order");
    restored.close(false).unwrap();
}

#[test]
fn a_roll_over_with_a_landed_stroke_open_keeps_the_one_behind_it_restorable() {
    // Every dab of a has landed, but its stroke hasn't ended: the carry closes it in the fresh
    // file, so b's surface is the state it holds.
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let (mut project, mut landing, _) = landing_with_shapes(&dir, &mut map, 160);
    // Every tile it changes keeps its shape before its first edit, so the roll-over carries it.
    let rest: Vec<TileKey> = keys_of(&mesh(), &landing.edits[12..]).into_iter().collect();
    project.store().keep_pen_down(&rest).unwrap();
    landing.land(&mut project, &mut map, 21);
    let mut b = Behind::begin(&mut project, 4, 161);
    b.place(&mut project, 4);
    fail_and_roll_over(&mut project);
    let a_op = landing.op;
    crash_now(project);
    let b_edits = b.crashed();

    let mut restored = restore(&dir);
    assert_tiles(&mut restored, &map, "every dab of a");
    let [open]: [OpenStroke; 1] = usable(restored.take_open_strokes()).try_into().unwrap();
    assert_eq!(open.pen_down(), PenDown::After(a_op), "after a");
    assert_eq!(open.after(), None, "a closed in the fresh file");
    resume_and_land(&mut restored, open, &b_edits, &mut map);
    assert_tiles(&mut restored, &map, "every dab of b on a's");
    restored.close(false).unwrap();
}

#[test]
fn a_stroke_named_after_one_the_file_holds_nothing_of_is_unusable() {
    let after_none = |op: OpId| {
        let later = next_op(next_op(op));
        vec![batch_at(later, PenDown::After(next_op(op)), 0..3, 0).with_dab_format(FORMAT)]
    };
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let stroke = crash_landing(new_project(&dir), &mut map, 162);
    append_and_save(&dir, &after_none(stroke.op));
    assert_eq!(
        offered_ops(restore(&dir)),
        vec![Ok(stroke.op), Err(JournalUnusable::Mismatch)],
        "nothing says the one it names closed, so no chain starts there, and that one isn't the \
         open one before it"
    );

    // With no stroke open before it: its surface is in no save point.
    let alone = TestDir::new();
    let ended = crash_ended(&alone, &mut CorrectionMap::new(), 163);
    append_and_save(&alone, &after_none(ended));
    assert_eq!(
        offered_ops(restore(&alone)),
        vec![Err(JournalUnusable::PenDownUnknown)]
    );
}

#[test]
fn a_stroke_whose_dabs_landed_on_an_unknown_surface_stays_unusable_whatever_it_names_later() {
    // The stroke's second batch names a save point the file holds: only what its first one,
    // its surface unknown, counts landed tells the two cases apart.
    let offered_with = |landed: u32, seed: u64| {
        let dir = TestDir::new();
        let ended = crash_ended(&dir, &mut CorrectionMap::new(), seed);
        let file = ProjectFile::open(&candidate(&dir).path).unwrap();
        let cut = file.last_save_point().unwrap();
        drop(file);
        let op = next_op(ended);
        let named = [
            batch_at(op, PenDown::Unknown, 0..5, landed).with_dab_format(FORMAT),
            batch_at(op, PenDown::At(cut), 5..8, landed).with_dab_format(FORMAT),
        ];
        append_and_save(&dir, &named);
        (op, offered_ops(restore(&dir)))
    };
    let (_, landed) = offered_with(1, 170);
    assert_eq!(
        landed,
        vec![Err(JournalUnusable::Mismatch)],
        "a dab landed before its own cut: no save point holds the surface it found"
    );
    let (op, waiting) = offered_with(0, 171);
    assert_eq!(waiting, vec![Ok(op)], "none landed: the cut holds it");
}

/// The op of each stroke `restored` offers, or why it can't be landed. Closes it.
pub(super) fn offered_ops(mut restored: Project) -> Vec<Result<OpId, JournalUnusable>> {
    let offered = restored
        .take_open_strokes()
        .into_iter()
        .map(|found| found.map(|open| open.op()));
    let ops: Vec<Result<OpId, JournalUnusable>> = offered.collect();
    restored.close(false).unwrap();
    ops
}

/// Crashes a project in `dir` whose one stroke, of 10 dabs with `seed`, has ended, every dab
/// landed before any flush: its edits are in the file, and no batch of it. Returns its op.
fn crash_ended(dir: &TestDir, map: &mut CorrectionMap, seed: u64) -> OpId {
    let mut project = new_project(dir);
    let mut ended = begin_on_top(&mut project, 10, seed);
    ended.place(&mut project, 10);
    ended.land(&mut project, map, 10);
    project.end_unrecorded_stroke().unwrap();
    flush(&mut project);
    drop(project);
    ended.op
}

/// Appends `extra` to the recovery file in `dir`, with a save point of their own.
pub(super) fn append_and_save(dir: &TestDir, extra: &[DabBatch]) {
    let mut file = ProjectFile::open(&candidate(dir).path).unwrap();
    let framed: Vec<Vec<u8>> = extra
        .iter()
        .map(|batch| frame_batch(batch).unwrap())
        .collect();
    file.append_batches(&framed).unwrap();
    file.save().unwrap();
}

#[test]
fn a_damaged_batch_among_interleaved_ones_makes_only_the_strokes_it_may_end_unusable() {
    let dir = TestDir::new();
    let mut map = CorrectionMap::new();
    let mut project = new_project(&dir);
    let mut a = begin_on_top(&mut project, 20, 164);
    a.place(&mut project, 20);
    a.land(&mut project, &mut map, 3);
    let mut b = Behind::begin(&mut project, 6, 165);
    b.place(&mut project, 4);
    flush(&mut project);
    b.place(&mut project, 2);
    flush(&mut project);
    a.land(&mut project, &mut map, 2);
    flush(&mut project);
    // a 0..20, b 0..4, b 4..6, a's count: b's second may have been a's closing batch, and was
    // b's; a's count after it says a is open still, so only b, last before the damage, can't
    // be finished.
    let b_op = b.op();
    let ops: Vec<OpId> = batches(&mut project).iter().map(DabBatch::op).collect();
    assert_eq!(ops, vec![a.op, b_op, b_op, a.op]);
    let loc = project.store().working().batch_locations().nth(2).unwrap();
    let path = project.recovery_path().unwrap().to_path_buf();
    drop(project);
    drop(b.crashed());
    damage(&path, loc);
    let mut restored = restore(&dir);
    let found: Vec<Result<OpId, JournalUnusable>> = restored
        .take_open_strokes()
        .into_iter()
        .map(|found| found.map(|open| open.op()))
        .collect();
    assert_eq!(found, vec![Ok(a.op), Err(JournalUnusable::Damaged)]);
    restored.close(false).unwrap();
}

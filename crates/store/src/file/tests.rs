//! Tests of the project file: its format, locking, reads, saves and compaction.

use std::path::Path;

use geom::{Channel, FaceId, LayerId, Level, Vec3};

use super::calls::{Call, Kind, fail, made};
use super::format::{ENTRY_LEN, parse_index_payload};
use super::*;
use crate::bounds;
use crate::bytes::KEY_LEN;
use crate::fixture::{self, mesh, meta};
use crate::stroke_record::tests::wobbly;
use crate::test_dir::TestDir;

fn key(face: u32, tx: u16) -> TileKey {
    TileKey::displacement(FaceId::new(face), Level::new(9).unwrap(), tx, 0).unwrap()
}

fn tile(seed: f32) -> CorrectionTile {
    let values: Vec<Vec3> = (0..65 * 65u16)
        .map(|k| Vec3::new(0.0, seed, seed * f32::from(k % 7)))
        .collect();
    CorrectionTile::from_values(65, &values).unwrap()
}

fn op(seq: u64) -> OpId {
    OpId::new(0, seq).unwrap()
}

/// The next number of a `SplitMix64` sequence at `state`, so failures replay.
fn next_random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Writes `count` random records to `f`, tiles and bounds of a few dozen keys, each with the
/// stamp after `stamp`'s (which it moves on) or, with `at`, that stamp; returns their names.
fn random_writes(
    f: &mut ProjectFile,
    rng: &mut u64,
    stamp: &mut Stamp,
    at: Option<Stamp>,
    count: u64,
) -> Vec<Name> {
    (0..count)
        .map(|_| {
            let r = next_random(rng);
            let face = u32::try_from(r % 6).unwrap();
            let tx = u16::try_from((r >> 8) % 8).unwrap();
            let k = key(face, tx);
            let write = at.unwrap_or_else(|| {
                *stamp = stamp.next();
                *stamp
            });
            #[expect(
                clippy::cast_precision_loss,
                reason = "a small seed for a tile's values"
            )]
            let seed = ((r >> 16) % 1000) as f32 / 1000.0;
            if (r >> 32).is_multiple_of(3) {
                let known = !(r >> 40).is_multiple_of(4);
                f.write_bounds(k, known.then(|| bound(seed)).as_ref(), write)
                    .unwrap();
                Name::Bounds(k)
            } else {
                f.write_displacement_stamped(k, op(r >> 48), write, &tile(seed))
                    .unwrap();
                Name::Tile(k)
            }
        })
        .collect()
}

/// Every save point derived through cuts and full Indexes is its chain read back, bit for
/// bit, and extends the one before.
///
/// Rounds alternate at random between a plain save and a recovery flush's save point at a
/// cut: records written past the cut, then some written at it after them (the flush's own
/// copies), so the save point names the cut's state and the records past it wait. Every
/// full Index is written at a cut with records past it, so the derivation of a full Index
/// from the cut's delta is covered, not only the delta's.
#[test]
fn derived_save_points_are_their_chains_through_random_cuts_and_full_indexes() {
    for seed in 1..=6_u64 {
        let dir = TestDir::new();
        let path = dir.path("p.bcrf");
        let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
        let mut rng = seed;
        let mut stamp = Stamp::ZERO;
        let mut previous: Option<BaseFile> = None;
        let mut full_at_cut = 0;
        for round in 0..50 {
            let what = format!("seed {seed}, round {round}");
            let before = 1 + next_random(&mut rng) % 6;
            random_writes(&mut f, &mut rng, &mut stamp, None, before);
            let full = f.last_index().is_none() || f.deltas + 1 >= FULL_EVERY;
            if full || next_random(&mut rng).is_multiple_of(2) {
                let at = stamp;
                f.open_cut(at);
                let past = 1 + next_random(&mut rng) % 5;
                random_writes(&mut f, &mut rng, &mut stamp, None, past);
                let copies = next_random(&mut rng) % 4;
                random_writes(&mut f, &mut rng, &mut stamp, Some(at), copies);
                f.write_save_point().unwrap();
                full_at_cut += usize::from(full);
            } else {
                f.save().unwrap();
            }
            let base = f.base().unwrap();
            let rebuilt = f.base_at(base.save_point()).unwrap().unwrap();
            assert!(base.same_state(&rebuilt), "{what}: the chain's state");
            if let Some(previous) = &previous {
                assert!(base.extends(previous), "{what}: extends the one before");
            }
            previous = Some(base);
        }
        assert!(
            full_at_cut >= 4,
            "seed {seed}: {full_at_cut} full Indexes at a cut"
        );
        let last = previous.unwrap();
        drop(f);
        let reopened = ProjectFile::open(&path).unwrap();
        assert!(
            reopened.base().unwrap().same_state(&last),
            "seed {seed}: reopened at the last save point"
        );
    }
}

#[test]
fn a_full_index_its_derived_maps_disagree_with_is_refused_before_it_is_written() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(0.5)).unwrap();
    f.save().unwrap();
    // Delta saves up to the one before the next full Index.
    for seq in 2..=FULL_EVERY {
        f.write_displacement(key(1, 0), op(u64::from(seq)), &tile(0.25))
            .unwrap();
        f.save().unwrap();
    }
    let points = f.save_points().unwrap();
    // A new tile, which the skewed derivation leaves out.
    f.write_displacement(key(2, 0), op(100), &tile(0.125))
        .unwrap();
    f.skew_derivation = true;
    let refused = f.save();
    assert!(
        matches!(
            refused,
            Err(FileError::SavePointMismatch {
                named: 2,
                derived: 1
            })
        ),
        "{refused:?}"
    );
    assert_eq!(f.save_points().unwrap(), points, "no Index written");
    // Cut back as after any failed save, the next one derives right, and is the full Index.
    f.discard_unsaved().unwrap();
    f.write_displacement(key(2, 0), op(100), &tile(0.125))
        .unwrap();
    let at = f.save().unwrap();
    assert_eq!(f.deltas, 0, "a full Index");
    let base = f.base().unwrap();
    assert_eq!(base.save_point().offset, at);
    assert!(base.same_state(&f.base_at(base.save_point()).unwrap().unwrap()));
    drop(f);
    let reopened = ProjectFile::open(&path).unwrap();
    assert_eq!(
        reopened.read_displacement(&key(2, 0)).unwrap(),
        Some((op(100), tile(0.125))),
        "saved by the save after"
    );
}

#[test]
fn a_save_point_extends_only_the_one_before_it_in_the_same_open_file() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(0.5)).unwrap();
    f.save().unwrap();
    let first = f.base().unwrap();
    assert!(!first.extends(&first), "the first save point extends none");

    // A byte-for-byte copy holds the same save point, but not as this file made it.
    let copy_path = dir.path("q.bcrf");
    std::fs::copy(&path, &copy_path).unwrap();
    let mut copy = ProjectFile::open(&copy_path).unwrap();
    let loaded = copy.base().unwrap();
    assert_eq!(
        loaded.save_point(),
        first.save_point(),
        "the same save point"
    );
    assert!(!loaded.extends(&first), "loaded from the file: no parent");

    f.write_displacement(key(2, 0), op(2), &tile(0.25)).unwrap();
    f.save().unwrap();
    let second = f.base().unwrap();
    assert!(second.extends(&first), "derived from the first");
    assert!(!first.extends(&second), "not the other way");

    // The copy saves the same records: a save point with the same parent, in another file.
    copy.write_displacement(key(2, 0), op(2), &tile(0.25))
        .unwrap();
    copy.save().unwrap();
    let copied = copy.base().unwrap();
    assert_eq!(
        copied.save_point(),
        second.save_point(),
        "the same save point"
    );
    assert!(!copied.extends(&first), "another open file");

    f.save().unwrap();
    let third = f.base().unwrap();
    assert!(third.extends(&second), "the one before");
    assert!(!third.extends(&first), "only the one before");
    let reloaded = f.base_at(second.save_point()).unwrap().unwrap();
    assert!(third.extends(&reloaded), "the save point before, read back");
    assert!(!reloaded.extends(&first), "read back: no parent");
}

#[test]
fn tiles_survive_save_and_reopen() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(0.5)).unwrap();
    f.write_displacement(key(2, 3), op(2), &tile(-0.25))
        .unwrap();
    f.save().unwrap();
    drop(f);
    let opened = ProjectFile::open(&path).unwrap();
    assert_eq!(
        opened.read_displacement(&key(1, 0)).unwrap(),
        Some((op(1), tile(0.5))),
        "tile 1"
    );
    assert_eq!(
        opened.read_displacement(&key(2, 3)).unwrap(),
        Some((op(2), tile(-0.25))),
        "tile 2"
    );
    assert_eq!(
        opened.read_displacement(&key(3, 0)).unwrap(),
        None,
        "absent"
    );
    assert_eq!(opened.head(), Some(op(2)), "head op");
}

#[test]
fn records_after_the_last_save_point_are_discarded_on_open() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(0.5)).unwrap();
    f.save().unwrap();
    let saved = f.len();
    // Whole records, but no save point: an operation that never finished.
    f.write_displacement(key(1, 0), op(2), &tile(0.75)).unwrap();
    f.write_displacement(key(2, 0), op(3), &tile(0.25)).unwrap();
    drop(f);
    let opened = ProjectFile::open(&path).unwrap();
    assert_eq!(
        opened.read_displacement(&key(1, 0)).unwrap(),
        Some((op(1), tile(0.5))),
        "the saved tile, not the later one"
    );
    assert!(
        !opened.contains(&key(2, 0)),
        "a tile written after it is gone"
    );
    assert_eq!(opened.head(), Some(op(1)), "the save point's head");
    assert_eq!(
        std::fs::metadata(&path).unwrap().len(),
        saved,
        "cut back to the save point"
    );
}

#[test]
fn delta_indexes_stay_small_and_chain_correctly() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    for k in 0..200 {
        f.write_displacement(key(k, 0), op(u64::from(k) + 1), &tile(0.1))
            .unwrap();
    }
    let full = f.save().unwrap();
    let mut seq = 1000;
    for round in 0..40u32 {
        seq += 1;
        let t = tile(f32::from(u16::try_from(round).unwrap()));
        f.write_displacement(key(round % 200, 0), op(seq), &t)
            .unwrap();
        f.save().unwrap();
    }
    assert!(f.index_len(full).unwrap() > 200 * 24, "first index is full");
    assert!(
        f.last_index_len().unwrap() < 200,
        "later indexes are deltas (one entry)"
    );
    drop(f);
    let opened = ProjectFile::open(&path).unwrap();
    assert_eq!(opened.keys().count(), 200, "all tiles live");
    assert_eq!(
        opened.read_displacement(&key(39, 0)).unwrap().unwrap().1,
        tile(39.0),
        "last write wins"
    );
}

#[test]
fn bad_header_is_rejected() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    std::fs::write(&path, b"NOTAPROJECTFILE!").unwrap();
    assert!(
        matches!(ProjectFile::open(&path), Err(FileError::BadHeader)),
        "magic"
    );
}

#[test]
fn a_damaged_old_tile_is_caught_when_read() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(0.5)).unwrap();
    f.write_displacement(key(2, 0), op(2), &tile(0.5)).unwrap();
    f.save().unwrap();
    drop(f);
    let mut bytes = std::fs::read(&path).unwrap();
    let start = usize::try_from(ProjectFile::fixture_start()).unwrap();
    bytes[start + 40] ^= 0xFF; // inside the first tile's payload
    std::fs::write(&path, &bytes).unwrap();
    let opened = ProjectFile::open(&path).unwrap();
    assert!(
        matches!(
            opened.read_displacement(&key(1, 0)),
            Err(FileError::Damaged { .. })
        ),
        "checksum"
    );
    assert!(
        opened.read_displacement(&key(2, 0)).unwrap().is_some(),
        "others still readable"
    );
}
/// Every live tile: its op and content.
type State = BTreeMap<TileKey, (OpId, CorrectionTile)>;

/// Every live bound, as bits (`None` if unknown).
type Bounded = BTreeMap<TileKey, Option<[u32; TileBounds::BITS]>>;

/// Bounds made from `seed`: a box around it and, for odd seeds, the cone of everything.
fn bound(seed: f32) -> TileBounds {
    let at = Vec3::new(seed, -seed, 2.0 * seed);
    let cone = if seed.to_bits() % 2 == 1 {
        crate::tile_bounds::NormalCone::EVERYTHING
    } else {
        crate::tile_bounds::NormalCone::from_normals(&[Vec3::new(0.0, 0.0, 1.0)])
    };
    TileBounds {
        aabb: crate::tile_bounds::Aabb::new(at, at + Vec3::new(1.0, 1.0, 1.0)).unwrap(),
        cone,
    }
}

/// The live bounds of `f`, every record read and checked.
fn bounds_of(f: &ProjectFile) -> Bounded {
    let entries: Vec<(TileKey, Loc)> = f.bounds_locations().map(|(key, loc)| (*key, loc)).collect();
    let read = f.read_bounds(&entries).unwrap();
    entries
        .iter()
        .zip(read)
        .map(|((key, _), bounds)| (*key, bounds.map(TileBounds::to_bits)))
        .collect()
}

/// Writes a project with saves, overwrites and trailing unsaved tiles and bounds; returns
/// the states an open can find.
///
/// Recorded at creation and after every save point: the file length and the saved live
/// state (key → (op, tile)), and the saved bounds, known and unknown, each written before or
/// after the tiles of its round.
fn scripted(path: &Path) -> Vec<(u64, State, Bounded)> {
    let mut f = ProjectFile::create(path, meta(), mesh()).unwrap();
    let (mut state, mut bounds) = (BTreeMap::new(), BTreeMap::new());
    let mut log = vec![(f.len(), state.clone(), bounds.clone())];
    let mut seq = 0;
    for round in 0..6u16 {
        let write_bounds = |file: &mut ProjectFile, saved: &mut Bounded| {
            for k in 0..3u32 {
                let at = key(k + u32::from(round % 3), 0);
                let b = (k != u32::from(round) % 3).then(|| bound(f32::from(round + 1)));
                file.write_bounds(at, b.as_ref(), Stamp::ZERO).unwrap();
                saved.insert(at, b.map(TileBounds::to_bits));
            }
        };
        if round % 2 == 0 {
            write_bounds(&mut f, &mut bounds);
        }
        for k in 0..5u32 {
            seq += 1;
            let t = tile(f32::from(round) + 0.1 * f32::from(u16::try_from(k).unwrap()));
            let at = key(k + u32::from(round % 2), 0);
            f.write_displacement(at, op(seq), &t).unwrap();
            state.insert(at, (op(seq), t));
        }
        if round % 2 == 1 {
            write_bounds(&mut f, &mut bounds);
        }
        if round < 5 {
            f.save().unwrap(); // the last round stays unsaved
            log.push((f.len(), state.clone(), bounds.clone()));
        }
    }
    log
}

fn state_of(f: &ProjectFile) -> State {
    f.keys()
        .map(|k| (*k, f.read_displacement(k).unwrap().unwrap()))
        .collect()
}

#[test]
fn truncation_anywhere_opens_at_the_last_complete_save_point() {
    let dir = TestDir::new();
    let full = dir.path("full.bcrf");
    let log = scripted(&full);
    let bytes = std::fs::read(&full).unwrap();
    let mut cuts: Vec<u64> = log.iter().map(|(len, _, _)| *len).collect();
    // Every record boundary too: a crash between any two records.
    cuts.extend(ProjectFile::record_ends(&full));
    let mut x = 0x9E37_79B9_u64;
    let start = ProjectFile::fixture_start();
    for _ in 0..60 {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        cuts.push(start + x % (bytes.len() as u64 - start));
    }
    for cut in cuts {
        let (good_len, want, want_bounds) =
            log.iter().rev().find(|(len, _, _)| *len <= cut).unwrap();
        let kept = &bytes[..usize::try_from(cut).unwrap()];
        // A crash can also leave the file at its full length with the unwritten blocks zeroed.
        let zero_filled = [kept, &vec![0; bytes.len() - kept.len()]].concat();
        for (variant, contents) in [("cut", kept.to_vec()), ("zero-filled", zero_filled)] {
            let path = dir.path("cut.bcrf");
            std::fs::write(&path, &contents).unwrap();
            let mut f = ProjectFile::open(&path).unwrap();
            assert_eq!(&state_of(&f), want, "{variant} at {cut}");
            assert_eq!(&bounds_of(&f), want_bounds, "{variant} at {cut}: bounds");
            // The torn tail is gone and the file is writable again.
            assert_eq!(
                std::fs::metadata(&path).unwrap().len(),
                *good_len,
                "tail cut off: {variant} at {cut}"
            );
            f.write_displacement(key(99, 0), op(10_000), &tile(9.0))
                .unwrap();
            f.save().unwrap();
            drop(f);
            let reopened = ProjectFile::open(&path).unwrap();
            let mut want = want.clone();
            want.insert(key(99, 0), (op(10_000), tile(9.0)));
            assert_eq!(
                state_of(&reopened),
                want,
                "written after the {variant} at {cut}"
            );
            assert_eq!(
                &bounds_of(&reopened),
                want_bounds,
                "bounds after the {variant} at {cut}"
            );
        }
    }
}

#[test]
fn every_save_point_opens_to_its_own_state() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    let mut snapshots = Vec::new();
    for round in 0..40u16 {
        f.write_displacement(
            key(u32::from(round % 7), 0),
            op(u64::from(round) + 1),
            &tile(f32::from(round)),
        )
        .unwrap();
        let point = f.save().unwrap();
        snapshots.push((point, state_of(&f)));
    }
    assert_eq!(
        f.save_points().unwrap(),
        snapshots.iter().map(|(p, _)| *p).collect::<Vec<_>>(),
        "chain"
    );
    drop(f); // save points are opened with a shared lock
    for (point, want) in &snapshots {
        let mut old = ProjectFile::open_at(&path, *point).unwrap();
        assert_eq!(&state_of(&old), want, "save point {point}");
        assert!(
            matches!(
                old.write_displacement(key(0, 0), op(1), &tile(0.0)),
                Err(FileError::ReadOnly)
            ),
            "read-only"
        );
    }
    assert!(
        matches!(
            ProjectFile::open_at(&path, 17),
            Err(FileError::NotASavePoint(17))
        ),
        "not an index"
    );
}

#[test]
fn unknown_record_kinds_are_skipped() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    f.write_bounds(key(1, 0), Some(&bound(1.0)), Stamp::ZERO)
        .unwrap();
    f.save().unwrap();
    f.append_raw(9, b"from a newer version").unwrap();
    f.write_displacement(key(2, 0), op(2), &tile(2.0)).unwrap();
    f.append_raw(200, &[0; 64]).unwrap();
    f.write_bounds(key(2, 0), None, Stamp::ZERO).unwrap();
    f.write_displacement(key(3, 0), op(3), &tile(3.0)).unwrap();
    f.save().unwrap();
    let len = f.len();
    drop(f);
    let opened = ProjectFile::open(&path).unwrap();
    assert_eq!(
        opened.keys().count(),
        3,
        "all three tiles, unknown records skipped"
    );
    assert_eq!(
        bounds_of(&opened),
        BTreeMap::from([(key(1, 0), Some(bound(1.0).to_bits())), (key(2, 0), None)]),
        "and both bounds"
    );
    assert_eq!(opened.len(), len, "nothing cut off");
}

/// A bound record cut short by the end of the file reads as unknown, not as an error, and the
/// records read with it in one window still read as written.
///
/// The window over all of them runs past the end, so each record is read again on its own: the
/// whole ones give their bounds, the cut one nothing.
#[test]
fn a_bound_cut_short_by_the_end_of_the_file_reads_as_unknown() {
    let dir = TestDir::new();
    let path = dir.path("cut.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    for k in 0..3u16 {
        f.write_bounds(key(1, k), Some(&bound(f32::from(k + 1))), Stamp::ZERO)
            .unwrap();
    }
    let mut entries: Vec<(TileKey, Loc)> =
        f.bounds_locations().map(|(key, loc)| (*key, loc)).collect();
    entries.sort_by_key(|(_, loc)| loc.offset);
    let &(_, last) = entries.last().unwrap();
    assert_eq!(
        last.offset + last.len,
        f.len(),
        "the set-up: the last record ends the file"
    );
    OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(last.offset + last.len / 2)
        .unwrap();
    let read = f.read_bounds(&entries).unwrap();
    let want: Vec<Option<[u32; TileBounds::BITS]>> = (0..3u16)
        .map(|k| (k < 2).then(|| bound(f32::from(k + 1)).to_bits()))
        .collect();
    assert_eq!(
        read.into_iter()
            .map(|b| b.map(TileBounds::to_bits))
            .collect::<Vec<_>>(),
        want,
        "the whole records read, the cut one is unknown"
    );
    let alone = f.read_bounds(&entries[2..]).unwrap();
    assert_eq!(alone, vec![None], "read on its own, too");
}

#[test]
fn an_index_names_its_bounds_strictly() {
    let at = |offset| Loc { offset, len: 40 };
    let entries = BTreeMap::from([
        (Name::Tile(key(1, 0)), at(100)),
        (Name::Tile(key(2, 0)), at(140)),
        (
            Name::Bounds(key(1, 0)),
            Loc {
                offset: 180,
                len: bounds::KNOWN_RECORD_LEN,
            },
        ),
    ]);
    let good = index_payload(Coverage::Full, None, None, &entries).unwrap();
    let parsed = parse_index_payload(&good).unwrap();
    assert_eq!(
        parsed.entries,
        entries
            .iter()
            .map(|(name, loc)| (*name, Some(*loc)))
            .collect::<Vec<_>>(),
        "both sections round trip"
    );
    let tiles_only: BTreeMap<Name, Loc> = entries
        .iter()
        .filter(|(name, _)| name.tile().is_some())
        .map(|(name, loc)| (*name, *loc))
        .collect();
    let old = index_payload(Coverage::Full, None, None, &tiles_only).unwrap();
    assert_eq!(
        old.len(),
        good.len() - 4 - ENTRY_LEN,
        "no bounds, no section: the layout of an Index before bounds were kept"
    );
    assert!(parse_index_payload(&old).is_some(), "which still parses");
    let empty_section = [old.as_slice(), &0_u32.to_le_bytes()].concat();
    assert!(
        parse_index_payload(&empty_section).is_none(),
        "an empty bounds section"
    );
    assert!(
        parse_index_payload(&good[..good.len() - 1]).is_none(),
        "a short section"
    );
    // The two tile entries swapped: out of order.
    let mut swapped = good;
    let first = 28;
    let (a, b) = swapped[first..first + 2 * ENTRY_LEN].split_at_mut(ENTRY_LEN);
    a.swap_with_slice(b);
    assert!(parse_index_payload(&swapped).is_none(), "keys out of order");
}

/// A project with three saves of five tiles each, and its bytes.
fn saved_three_times(path: &Path) -> Vec<u8> {
    let mut f = ProjectFile::create(path, meta(), mesh()).unwrap();
    for seq in 1..=15u16 {
        f.write_displacement(
            key(u32::from(seq % 5), 0),
            op(u64::from(seq)),
            &tile(f32::from(seq)),
        )
        .unwrap();
        if seq % 5 == 0 {
            f.save().unwrap();
        }
    }
    drop(f);
    std::fs::read(path).unwrap()
}

#[test]
fn damage_before_later_records_fails_open_and_leaves_the_file() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let good = saved_three_times(&path);
    let start = ProjectFile::fixture_start();
    let first = usize::try_from(start).unwrap();
    // The first record's head: a reserved byte (the head no longer parses), then the low
    // byte of its length (the scan runs off the record boundaries).
    for (what, byte) in [("reserved byte", first + 1), ("length", first + 4)] {
        let mut bad = good.clone();
        bad[byte] ^= 0x01;
        std::fs::write(&path, &bad).unwrap();
        let opened = ProjectFile::open(&path);
        assert!(
            matches!(
                opened,
                Err(FileError::DamagedMidFile { offset }) if offset == start
            ),
            "{what}: {opened:?}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), bad, "{what}: file untouched");
    }
}

#[test]
fn a_torn_tail_is_still_cut_off() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let good = saved_three_times(&path);
    let want = state_of(&ProjectFile::open(&path).unwrap());
    // Half of a further tile record, then bytes that never were a record.
    let record = frame(
        KIND_TILE,
        &tile_payload(key(7, 0), op(99), b"h", 3, &[1, 2, 3]).unwrap(),
    )
    .unwrap();
    let torn = [
        good.as_slice(),
        &record[..record.len() / 2],
        &[0xA5; 300][..],
    ]
    .concat();
    std::fs::write(&path, &torn).unwrap();
    let opened = ProjectFile::open(&path).unwrap();
    assert_eq!(state_of(&opened), want, "the saved state");
    assert_eq!(std::fs::read(&path).unwrap(), good, "the tail is cut off");
}

#[test]
fn unsaved_writes_lost_out_of_order_are_cut_off() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    saved_three_times(&path);
    let mut f = ProjectFile::open(&path).unwrap();
    let want = state_of(&f);
    let saved = f.len();
    // Unsaved, so not synced: writeback may keep B and lose A.
    f.write_displacement(key(7, 0), op(100), &tile(7.0))
        .unwrap();
    let a_end = f.len();
    f.write_displacement(key(8, 0), op(101), &tile(8.0))
        .unwrap();
    drop(f);
    let mut bytes = std::fs::read(&path).unwrap();
    let a = usize::try_from(saved).unwrap()..usize::try_from(a_end).unwrap();
    bytes[a].fill(0);
    std::fs::write(&path, &bytes).unwrap();
    let opened = ProjectFile::open(&path).unwrap();
    assert_eq!(state_of(&opened), want, "the last save, nothing after");
    assert_eq!(
        std::fs::metadata(&path).unwrap().len(),
        saved,
        "cut off at A, with B after it"
    );
}

#[test]
fn tile_records_that_do_not_parse_are_skipped() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    f.save().unwrap();
    // Before the next save point: a payload too short to hold a key, and a tile whose op is
    // `u64::MAX` (the reserved site, as no real op can be).
    f.append_raw(KIND_TILE, b"short").unwrap();
    let mut reserved = tile_payload(key(2, 0), op(2), b"", 0, &[]).unwrap();
    reserved[KEY_LEN..KEY_LEN + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    f.append_raw(KIND_TILE, &reserved).unwrap();
    f.write_displacement(key(3, 0), op(3), &tile(3.0)).unwrap();
    f.save().unwrap();
    let len = f.len();
    drop(f);
    let opened = ProjectFile::open(&path).unwrap();
    assert_eq!(
        opened.keys().copied().collect::<Vec<_>>(),
        vec![key(1, 0), key(3, 0)],
        "recovery goes on past them to the save point"
    );
    assert_eq!(opened.head(), Some(op(3)), "head op");
    assert_eq!(
        std::fs::metadata(&path).unwrap().len(),
        len,
        "nothing cut off"
    );
}

#[test]
fn compaction_leaves_its_source_untouched() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let good = saved_three_times(&path);
    let want = state_of(&ProjectFile::open(&path).unwrap());
    let torn = [good.as_slice(), &[0x5A; 100][..]].concat();
    std::fs::write(&path, &torn).unwrap();
    let out = dir.path("c.bcrf");
    compact(&path, &out).unwrap();
    assert_eq!(
        std::fs::read(&path).unwrap(),
        torn,
        "source bytes unchanged"
    );
    assert_eq!(
        state_of(&ProjectFile::open(&out).unwrap()),
        want,
        "the recovered state"
    );
}

#[test]
fn other_layers_and_channels_round_trip_through_save_open_and_compaction() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let odd = TileKey::new(
        LayerId::new(3),
        Channel::from_raw(7),
        FaceId::new(5),
        Level::new(4).unwrap(),
        0,
        0,
    )
    .unwrap();
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_tile(odd, op(1), b"future header", b"future body")
        .unwrap();
    f.write_displacement(key(1, 0), op(2), &tile(1.0)).unwrap();
    f.save().unwrap();
    drop(f);
    let compacted = dir.path("c.bcrf");
    compact(&path, &compacted).unwrap();
    for p in [&path, &compacted] {
        let opened = ProjectFile::open(p).unwrap();
        let t = opened.read_tile(&odd).unwrap().unwrap();
        assert_eq!(
            (t.op, t.header.as_slice(), t.body.as_slice()),
            (op(1), &b"future header"[..], &b"future body"[..]),
            "{p:?}"
        );
        assert_eq!(opened.head(), Some(op(2)), "head op {p:?}");
    }
}

#[test]
fn compaction_keeps_the_latest_state_and_shrinks_the_file() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    for seq in 1..=100u16 {
        f.write_displacement(
            key(u32::from(seq % 4), 0),
            op(u64::from(seq)),
            &tile(f32::from(seq)),
        )
        .unwrap();
        f.save().unwrap();
    }
    let before = state_of(&f);
    let big = f.len();
    drop(f);
    let out = dir.path("c.bcrf");
    compact(&path, &out).unwrap();
    let c = ProjectFile::open(&out).unwrap();
    assert_eq!(state_of(&c), before, "same latest state");
    assert!(
        c.len() < big / 10,
        "only live records kept: {} vs {big}",
        c.len()
    );
    assert_eq!(c.save_points().unwrap().len(), 1, "one full index");
}

fn small_key(face: u32) -> TileKey {
    TileKey::displacement(FaceId::new(face), Level::new(3).unwrap(), 0, 0).unwrap()
}

fn small_tile(seed: f32) -> CorrectionTile {
    let values: Vec<Vec3> = (0..9 * 9u16)
        .map(|k| Vec3::new(seed * f32::from(k % 5), -seed, 0.25))
        .collect();
    CorrectionTile::from_values(9, &values).unwrap()
}

#[test]
fn a_reader_on_another_thread_reads_what_the_owner_does() {
    let dir = TestDir::new();
    let mut f = ProjectFile::create(&dir.path("p.bcrf"), meta(), mesh()).unwrap();
    let tiles = [(key(1, 0), tile(0.5)), (small_key(2), small_tile(0.125))];
    for (seq, (k, t)) in (1..).zip(&tiles) {
        f.write_displacement(*k, op(seq), t).unwrap();
    }
    f.save().unwrap();
    let jobs: Vec<(TileKey, Loc)> = tiles
        .iter()
        .map(|(k, _)| (*k, f.locate(k).unwrap()))
        .collect();
    let reader = f.reader();
    let read = std::thread::spawn(move || {
        let mut scratch = ReadScratch::new().unwrap();
        let mut slot = bytemuck::zeroed_box::<CorrectionSlot>();
        jobs.iter()
            .map(|(k, loc)| {
                let op = reader
                    .read_displacement_into(k, *loc, &mut slot, &mut scratch)
                    .unwrap();
                (op, slot.to_tile().unwrap())
            })
            .collect::<Vec<_>>()
    })
    .join()
    .unwrap();
    for ((k, t), got) in tiles.iter().zip(read) {
        let owner = f.read_displacement(k).unwrap().unwrap();
        assert_eq!(got, owner, "{k:?}: reader and owner agree");
        assert_eq!(&got.1, t, "{k:?}: the tile written");
    }
    let mut slot = bytemuck::zeroed_box::<CorrectionSlot>();
    let mut scratch = ReadScratch::new().unwrap();
    slot.reset(9).unwrap();
    assert_eq!(
        f.read_displacement_into(&small_key(3), &mut slot, &mut scratch)
            .unwrap(),
        None,
        "absent"
    );
    assert_eq!(slot.side, 9, "an absent tile leaves the slot alone");
}

#[test]
fn a_damaged_record_read_through_a_reader_is_damaged() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    f.write_displacement(key(2, 0), op(2), &tile(2.0)).unwrap();
    f.save().unwrap();
    let loc = f.locate(&key(1, 0)).unwrap();
    let reader = f.reader();
    let mut scratch = ReadScratch::new().unwrap();
    let mut slot = bytemuck::zeroed_box::<CorrectionSlot>();

    // The record of another key at this location.
    let other = f.locate(&key(2, 0)).unwrap();
    assert!(
        matches!(
            reader.read_displacement_into(&key(1, 0), other, &mut slot, &mut scratch),
            Err(FileError::Damaged { offset }) if offset == other.offset
        ),
        "wrong key"
    );
    assert!(
        matches!(
            reader.read_displacement_into(&small_key(1), loc, &mut slot, &mut scratch),
            Err(FileError::Damaged { .. })
        ),
        "a key of another level"
    );

    reader
        .read_displacement_into(&key(1, 0), loc, &mut slot, &mut scratch)
        .unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    let at = usize::try_from(loc.offset + loc.len / 2).unwrap();
    bytes[at] ^= 0x10;
    // The lock is advisory: an outside writer can still damage the file.
    OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .write_all_at(&bytes[at..=at], loc.offset + loc.len / 2)
        .unwrap();
    assert!(
        matches!(
            reader.read_displacement_into(&key(1, 0), loc, &mut slot, &mut scratch),
            Err(FileError::Damaged { offset }) if offset == loc.offset
        ),
        "flipped bit"
    );
    assert!(slot.view().is_err(), "a failed read leaves no tile");
    assert!(
        matches!(
            f.read_displacement_into(&key(1, 0), &mut slot, &mut scratch),
            Err(FileError::Damaged { .. })
        ),
        "the owner's read agrees"
    );
}

#[test]
fn a_reader_lets_go_of_the_file_when_its_owner_drops() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    f.save().unwrap();
    let loc = f.locate(&key(1, 0)).unwrap();
    let reader = f.reader();
    let clone = reader.clone();
    drop(reader);
    drop(f);
    let reopened = ProjectFile::open(&path);
    assert!(
        reopened.is_ok(),
        "the lock went with the owner: {reopened:?}"
    );
    let mut scratch = ReadScratch::new().unwrap();
    let mut slot = bytemuck::zeroed_box::<CorrectionSlot>();
    slot.reset(65).unwrap();
    assert!(
        matches!(
            clone.read_displacement_into(&key(1, 0), loc, &mut slot, &mut scratch),
            Err(FileError::Closed)
        ),
        "a reader of a closed file reads nothing"
    );
    assert!(slot.view().is_err(), "and leaves no tile");
}

#[test]
fn a_body_that_decompresses_short_is_damaged() {
    let dir = TestDir::new();
    let mut f = ProjectFile::create(&dir.path("p.bcrf"), meta(), mesh()).unwrap();
    let k = small_key(1);
    let (header, body) = encode_displacement(&small_tile(0.5)).unwrap();
    // States the right size, but the frame holds one border value less.
    let short = &body[..body.len() - 4];
    let payload = tile_payload(k, op(1), &header, body.len(), &compress(short).unwrap()).unwrap();
    let loc = f.append(KIND_TILE, &payload).unwrap();
    let mut scratch = ReadScratch::new().unwrap();
    let mut slot = bytemuck::zeroed_box::<CorrectionSlot>();
    assert!(
        matches!(
            f.reader()
                .read_displacement_into(&k, loc, &mut slot, &mut scratch),
            Err(FileError::Damaged { offset }) if offset == loc.offset
        ),
        "the reader rejects it"
    );
    assert!(slot.view().is_err(), "and leaves no tile");
    f.live.insert(Name::Tile(k), loc);
    assert!(
        matches!(
            f.read_displacement(&k),
            Err(FileError::Damaged { offset }) if offset == loc.offset
        ),
        "so does the owner"
    );
    assert!(
        matches!(f.read_tile(&k), Err(FileError::Damaged { .. })),
        "and the raw read"
    );
}

#[test]
fn meta_and_mesh_survive_create_and_open() {
    let dir = TestDir::new();
    let path = dir.path("r.bcrf");
    let mesh = Arc::new(geom::cube_sphere(2).unwrap());
    let project = crate::ProjectId::from_bits(42);
    let role = crate::Role::Recovery {
        base: Some(SavePoint {
            project,
            offset: 1234,
            head: Some(op(9)),
        }),
    };
    let meta = Meta::new(project, role, &mesh);
    let mut f = ProjectFile::create(&path, meta.clone(), Arc::clone(&mesh)).unwrap();
    assert_eq!(*f.meta(), meta, "as created");
    assert_eq!(f.keys().count(), 0, "no tiles");
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    let point = f.save().unwrap();
    drop(f);
    let opened = ProjectFile::open(&path).unwrap();
    assert_eq!(*opened.meta(), meta, "the meta, reopened");
    assert_eq!(
        opened.mesh().to_bytes(),
        mesh.to_bytes(),
        "the mesh, reopened"
    );
    assert_eq!(opened.keys().count(), 1, "the tile");
    drop(opened);
    let old = ProjectFile::open_at(&path, point).unwrap();
    assert_eq!(*old.meta(), meta, "the meta, at a save point");
    assert_eq!(
        old.mesh().to_bytes(),
        mesh.to_bytes(),
        "the mesh, at a save point"
    );
}

#[test]
fn a_meta_made_for_another_mesh_creates_nothing() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let other = geom::cube_sphere(2).unwrap();
    let created = ProjectFile::create(&path, fixture::meta_for(&other), mesh());
    assert!(
        matches!(created, Err(FileError::MeshMismatch)),
        "{created:?}"
    );
    assert!(!path.exists(), "no file");
}

#[test]
fn compaction_keeps_the_meta_and_the_mesh() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mesh = Arc::new(geom::cube_sphere(3).unwrap());
    let meta = fixture::meta_for(&mesh);
    let mut f = ProjectFile::create(&path, meta.clone(), Arc::clone(&mesh)).unwrap();
    for seq in 1..=10 {
        f.write_displacement(key(u32::try_from(seq % 3).unwrap(), 0), op(seq), &tile(1.0))
            .unwrap();
        f.save().unwrap();
    }
    drop(f);
    let out = dir.path("c.bcrf");
    compact(&path, &out).unwrap();
    compact_in_place(&path).unwrap();
    for p in [&out, &path] {
        let c = ProjectFile::open(p).unwrap();
        assert_eq!(*c.meta(), meta, "{p:?}: the meta");
        assert_eq!(c.mesh().to_bytes(), mesh.to_bytes(), "{p:?}: the mesh");
        assert_eq!(c.keys().count(), 3, "{p:?}: the tiles");
    }
}

#[test]
fn locations_stay_valid_after_more_appends() {
    let dir = TestDir::new();
    let mut f = ProjectFile::create(&dir.path("p.bcrf"), meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    let first = f.locate(&key(1, 0)).unwrap();
    let reader = f.reader();
    for seq in 2..6 {
        f.write_displacement(key(1, 0), op(seq), &tile(0.5))
            .unwrap();
        f.write_displacement(key(u32::try_from(seq).unwrap(), 0), op(seq), &tile(2.0))
            .unwrap();
        f.save().unwrap();
    }
    let mut scratch = ReadScratch::new().unwrap();
    let mut slot = bytemuck::zeroed_box::<CorrectionSlot>();
    assert_eq!(
        reader
            .read_displacement_into(&key(1, 0), first, &mut slot, &mut scratch)
            .unwrap(),
        op(1),
        "the old record is still there"
    );
    assert_eq!(slot.to_tile().unwrap(), tile(1.0), "with its tile");
    let latest = f.locate(&key(1, 0)).unwrap();
    assert_ne!(latest, first, "a newer record");
    assert_eq!(
        reader
            .read_displacement_into(&key(1, 0), latest, &mut slot, &mut scratch)
            .unwrap(),
        op(5),
        "the newest edit"
    );
    assert_eq!(slot.to_tile().unwrap(), tile(0.5), "the newest tile");
}

/// The format version in a file's header.
fn header_version(path: &Path) -> u16 {
    let bytes = std::fs::read(path).unwrap();
    u16::from_le_bytes([bytes[4], bytes[5]])
}

/// A file written before per-plane scales opens, and its tiles decode as they were written.
///
/// Format version 1, its displacement tiles with one scale in their channel header, opens at its
/// latest save point and at a given one, and its tiles decode as three equal scales, the same
/// values bit for bit. The first record this build appends to it upgrades its header to the
/// current version, so an older reader refuses it whole; until then it is left as it was.
#[test]
fn a_one_scale_file_opens_and_decodes_as_it_was_written() {
    let dir = TestDir::new();
    let path = dir.path("old.bcrf");
    let scale = 0.002_f32;
    let interior: Vec<[i16; 3]> = (0..63 * 63)
        .map(|k: i32| {
            let k = i16::try_from(k % 4000).unwrap();
            [k, -k / 2, k / 3]
        })
        .collect();
    let border: Vec<Vec3> = (0..256_u16)
        .map(|k| Vec3::new(f32::from(k) * 1e-3, 0.5, -0.25))
        .collect();
    let old = CorrectionTile::from_parts(65, [scale; 3], interior, border).unwrap();
    let (header, body) = encode_displacement(&old).unwrap();
    let mut one_scale = header[..2].to_vec();
    one_scale.extend_from_slice(&scale.to_le_bytes());
    let mut writer = ProjectFile::create(&path, meta(), mesh()).unwrap();
    writer
        .write_tile(key(1, 0), op(1), &one_scale, &body)
        .unwrap();
    let point = writer.save().unwrap();
    drop(writer);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[4..6].copy_from_slice(&1_u16.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();

    let bits = |tile: &CorrectionTile| -> Vec<[u32; 3]> {
        (0..65)
            .flat_map(|j| (0..65).map(move |i| (i, j)))
            .map(|(i, j)| tile.get(i, j).unwrap().to_bits())
            .collect()
    };
    let at = ProjectFile::open_at(&path, point).unwrap();
    let (_, at_point) = at.read_displacement(&key(1, 0)).unwrap().unwrap();
    assert_eq!(at_point.scales(), [scale; 3], "three equal scales");
    assert_eq!(bits(&at_point), bits(&old), "decoded as written");
    drop(at);
    let mut opened = ProjectFile::open(&path).unwrap();
    assert_eq!(header_version(&path), 1, "opening writes nothing");
    let (op_read, latest) = opened.read_displacement(&key(1, 0)).unwrap().unwrap();
    assert_eq!(op_read, op(1));
    assert_eq!(latest, old, "the same tile");

    opened
        .write_displacement(key(2, 0), op(2), &tile(0.5))
        .unwrap();
    assert_eq!(
        header_version(&path),
        2,
        "upgraded before its first new record"
    );
    opened.save().unwrap();
    drop(opened);
    let again = ProjectFile::open(&path).unwrap();
    let (_, kept) = again.read_displacement(&key(1, 0)).unwrap().unwrap();
    assert_eq!(bits(&kept), bits(&old), "the old tile, unchanged");
    let (_, new) = again.read_displacement(&key(2, 0)).unwrap().unwrap();
    assert_eq!(new, tile(0.5), "the new tile, with its three scales");
}

/// Files this build creates state the current version; a version this build doesn't read is
/// refused.
#[test]
fn new_files_state_version_2_and_unknown_versions_are_refused() {
    let dir = TestDir::new();
    let path = dir.path("new.bcrf");
    drop(ProjectFile::create(&path, meta(), mesh()).unwrap());
    assert_eq!(header_version(&path), 2);
    let mut bytes = std::fs::read(&path).unwrap();
    for version in [0_u16, 3, u16::MAX] {
        bytes[4..6].copy_from_slice(&version.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        assert!(
            matches!(ProjectFile::open(&path), Err(FileError::BadHeader)),
            "version {version}"
        );
    }
}

/// Going back to the last save point drops every kind of record written since, from the file and
/// from memory, and the file goes on from there as if they had never been.
#[test]
fn discarding_goes_back_to_the_last_save_point() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let stroke = |n| frame_stroke(&wobbly(op(n), 5, n)).unwrap();
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    f.write_displacement(key(2, 0), op(2), &tile(2.0)).unwrap();
    f.write_bounds(key(1, 0), Some(&bound(1.0)), Stamp::ZERO)
        .unwrap();
    f.append_strokes(&[stroke(1)]).unwrap();
    let point = f.save().unwrap();
    let want = state_of(&f);
    let good = std::fs::read(&path).unwrap();

    f.open_cut(Stamp::ZERO);
    f.write_displacement(key(2, 0), op(3), &tile(3.0)).unwrap();
    f.write_displacement(key(3, 0), op(4), &tile(4.0)).unwrap();
    f.write_bounds(key(2, 0), None, Stamp::ZERO).unwrap();
    f.append_strokes(&[stroke(2)]).unwrap();
    f.discard_unsaved().unwrap();
    f.check_live();
    assert_eq!(state_of(&f), want, "as last saved");
    assert_eq!(f.head(), Some(op(2)));
    assert_eq!(f.last_save_point(), Some(point));
    assert_eq!(f.stroke_count(), 1);
    assert!(!f.has_unsaved_records() && f.cut_at().is_none());
    assert_eq!(std::fs::read(&path).unwrap(), good, "cut off");

    // The dropped stroke's op isn't held any more: its record goes in again.
    f.append_strokes(&[stroke(1), stroke(2)]).unwrap();
    assert_eq!(f.stroke_count(), 2, "the second again, not the first");
    f.write_displacement(key(3, 0), op(5), &tile(5.0)).unwrap();
    f.save().unwrap();
    let written = state_of(&f);
    drop(f);
    let opened = ProjectFile::open(&path).unwrap();
    assert_eq!(state_of(&opened), written, "what was written after the cut");
    assert_eq!(opened.stroke_count(), 2);
}

#[test]
fn discarding_before_the_first_save_point_leaves_the_leading_records() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    let good = std::fs::read(&path).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    f.discard_unsaved().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), good);
    assert_eq!((f.keys().count(), f.head()), (0, None));
}

/// A cut that fails leaves the state read the last save point's, and is made by the next try.
#[test]
fn a_cut_that_fails_is_tried_again() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    f.save().unwrap();
    let want = state_of(&f);
    let good = std::fs::read(&path).unwrap();
    f.write_displacement(key(1, 0), op(2), &tile(2.0)).unwrap();
    f.fail_cuts(1);
    assert!(matches!(f.discard_unsaved(), Err(FileError::Io(_))));
    assert_eq!(state_of(&f), want, "the last save point's state");
    assert_ne!(std::fs::read(&path).unwrap(), good, "not cut");
    f.retry_discard().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), good, "cut");
    f.write_displacement(key(1, 0), op(3), &tile(3.0)).unwrap();
    f.retry_discard().unwrap();
    assert!(f.has_unsaved_records(), "nothing left to discard");
}

#[test]
fn a_read_only_file_is_never_cut() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let good = saved_three_times(&path);
    let first = ProjectFile::open(&path).unwrap().save_points().unwrap()[0];
    let mut f = ProjectFile::open_at(&path, first).unwrap();
    assert!(matches!(f.discard_unsaved(), Err(FileError::ReadOnly)));
    f.retry_discard().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), good);
}

/// The header upgraded with a discarded record may never have reached the disk, so the next record
/// upgrades it again.
#[test]
fn a_header_upgraded_since_the_save_point_is_upgraded_again() {
    let dir = TestDir::new();
    let path = dir.path("old.bcrf");
    let mut writer = ProjectFile::create(&path, meta(), mesh()).unwrap();
    writer.save().unwrap();
    drop(writer);
    let set_version_1 = || {
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[4..6].copy_from_slice(&1_u16.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
    };
    set_version_1();
    let mut f = ProjectFile::open(&path).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    f.discard_unsaved().unwrap();
    // The upgrade's page was lost.
    set_version_1();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    assert_eq!(header_version(&path), 2, "upgraded again");
    f.save().unwrap();
    set_version_1();
    f.write_displacement(key(1, 0), op(2), &tile(2.0)).unwrap();
    f.discard_unsaved().unwrap();
    f.write_displacement(key(1, 0), op(2), &tile(2.0)).unwrap();
    assert_eq!(
        header_version(&path),
        1,
        "a save point holds the upgrade: not written again"
    );
}

/// A write of the bytes in `at`, made.
fn wrote(at: std::ops::Range<u64>) -> (Call, bool) {
    let len = at.end - at.start;
    (Call::Write { at: at.start, len }, true)
}

/// A sync, made.
const SYNCED: (Call, bool) = (Call::Sync, true);
/// A sync that failed.
const UNSYNCED: (Call, bool) = (Call::Sync, false);

/// A save syncs the records before the Index that names them, and the Index before it returns.
#[test]
fn a_save_syncs_its_records_then_its_index() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut ends = Vec::new();
    let calls = made(&path, || {
        let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
        ends.push(f.len());
        for seq in 1..=2 {
            f.write_displacement(key(1, 0), op(seq), &tile(1.0))
                .unwrap();
            ends.push(f.len());
            f.save().unwrap();
            ends.push(f.len());
        }
    });
    let [leading, first, saved, second, end] = ends[..] else {
        panic!("{ends:?}");
    };
    assert_eq!(
        calls,
        [
            wrote(0..leading),
            SYNCED,
            wrote(leading..first),
            SYNCED,
            wrote(first..saved),
            SYNCED,
            wrote(saved..second),
            SYNCED,
            wrote(second..end),
            SYNCED,
        ]
    );
}

/// The writer thread's syncs are the file's.
#[test]
fn a_syncer_syncs_the_file() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    let calls = made(&path, || f.syncer().sync_data().unwrap());
    assert_eq!(calls, [SYNCED]);
}

/// The cut is on disk before anything is written over what it took off.
#[test]
fn a_cut_is_synced_before_the_next_record() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    f.save().unwrap();
    let saved = f.len();
    f.write_displacement(key(2, 0), op(2), &tile(2.0)).unwrap();
    let calls = made(&path, || {
        f.discard_unsaved().unwrap();
        f.write_displacement(key(2, 0), op(2), &tile(2.0)).unwrap();
    });
    let cut = (Call::SetLen(saved), true);
    assert_eq!(calls, [cut, SYNCED, wrote(saved..f.len())]);
}

/// A cut that shortened the file and wasn't synced is still to be made: all of it is made again.
#[test]
fn a_cut_whose_sync_fails_is_made_again() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.save().unwrap();
    let saved = f.len();
    let cut = (Call::SetLen(saved), true);
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    fail(&f.file, Kind::Sync, 0, None);
    let failed = made(&path, || {
        assert!(matches!(f.discard_unsaved(), Err(FileError::Io(_))));
    });
    assert_eq!(failed, [cut, UNSYNCED]);
    assert_eq!(std::fs::metadata(&path).unwrap().len(), saved, "cut");
    assert!(f.doubtful, "but not known to be on disk");
    let retried = made(&path, || {
        f.retry_discard().unwrap();
        f.retry_discard().unwrap();
    });
    assert_eq!(retried, [cut, SYNCED], "once");
}

/// A failed save leaves the file taking no record, of any kind, until it is cut back.
#[test]
fn a_failed_save_leaves_the_file_in_doubt() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    for sync in [SaveSync::Records, SaveSync::Index] {
        drop(std::fs::remove_file(&path));
        let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
        f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
        f.fail_next_sync(sync, Pages::Cached);
        f.save().unwrap_err();
        assert!(f.doubtful, "{sync:?}");
        f.retry_discard().unwrap();
        assert!(!f.doubtful, "{sync:?}");
        f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
        f.save().unwrap();
    }
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "still to be cut back")]
fn a_record_written_to_a_file_in_doubt_is_a_bug() {
    let dir = TestDir::new();
    let mut f = ProjectFile::create(&dir.path("p.bcrf"), meta(), mesh()).unwrap();
    f.fail_next_sync(SaveSync::Index, Pages::Cached);
    f.save().unwrap_err();
    drop(f.write_bounds_many([(key(1, 0), None)], Stamp::ZERO));
}

/// Makes the next sync of the file at `path` that `pass` others come before fail.
fn fail_sync_at(path: &Path, pass: u32) {
    fail(&File::open(path).unwrap(), Kind::Sync, pass, None);
}

/// An open for writing syncs the save point it finds, the cut of a torn tail with it; one that
/// never writes syncs nothing.
#[test]
fn a_writable_open_syncs_the_save_point_it_loads() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let good = saved_three_times(&path);
    let first = ProjectFile::open(&path).unwrap().save_points().unwrap()[0];
    let calls = made(&path, || {
        drop(ProjectFile::inspect(&path).unwrap());
        drop(ProjectFile::open_at(&path, first).unwrap());
    });
    assert_eq!(calls, [], "read-only");
    let clean = made(&path, || drop(ProjectFile::open(&path).unwrap()));
    assert_eq!(clean, [SYNCED]);
    std::fs::write(&path, [good.as_slice(), b"torn"].concat()).unwrap();
    let torn = made(&path, || drop(ProjectFile::open(&path).unwrap()));
    let end = good.len() as u64;
    assert_eq!(torn, [(Call::SetLen(end), true), SYNCED], "a torn tail");
}

/// Asserts that opening the file at `path`, its first sync failing, writes its header and all of
/// `mended` again, the same bytes, then syncs once more, and opens as ever.
fn assert_mended(path: &Path, mended: std::ops::Range<u64>) {
    let want = state_of(&ProjectFile::open(path).unwrap());
    let good = std::fs::read(path).unwrap();
    fail_sync_at(path, 0);
    let calls = made(path, || {
        assert_eq!(state_of(&ProjectFile::open(path).unwrap()), want);
    });
    assert_eq!(std::fs::read(path).unwrap(), good, "the same bytes");
    let [UNSYNCED, header, records @ .., SYNCED] = calls.as_slice() else {
        panic!("a failed sync, writes, and a sync: {calls:?}");
    };
    assert_eq!(*header, wrote(0..HEADER_LEN as u64));
    let mut at = mended.start;
    for call in records {
        let &(Call::Write { at: from, len }, true) = call else {
            panic!("only writes: {calls:?}");
        };
        assert_eq!(from, at, "one after another");
        assert!(len <= MEND_PIECE, "in pieces");
        at += len;
    }
    assert_eq!(at, mended.end, "as far as the last save point's end");
}

/// A writable open whose sync fails writes again what may not be on disk: everything after the save
/// point before the last, whatever its kind and length.
#[test]
fn an_open_whose_sync_fails_writes_the_last_save_again() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    let leading = f.len();
    drop(f);
    assert_mended(&path, HEADER_LEN as u64..leading);

    f = ProjectFile::open(&path).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    f.save().unwrap();
    let first = f.len();
    drop(f);
    assert_mended(&path, leading..first);

    f = ProjectFile::open(&path).unwrap();
    f.write_displacement(key(2, 0), op(2), &tile(2.0)).unwrap();
    f.append_strokes(&[frame_stroke(&wobbly(op(2), 5, 2)).unwrap()])
        .unwrap();
    let long = vec![7; usize::try_from(2 * MEND_PIECE).unwrap() + 5];
    f.append_raw(KIND_TILE, &long).unwrap();
    f.save().unwrap();
    let second = f.len();
    drop(f);
    assert_mended(&path, first..second);
}

/// A recovery file's last save point, written with a record past its cut before it, is mended the
/// same way.
#[test]
fn an_open_whose_sync_fails_mends_a_flush_cut_short() {
    let dir = TestDir::new();
    let path = dir.path("r.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    f.save().unwrap();
    let first = f.len();
    let at = Stamp::ZERO;
    f.write_displacement_stamped(key(1, 0), op(2), at, &tile(2.0))
        .unwrap();
    f.open_cut(at);
    f.write_displacement_stamped(key(1, 0), op(3), at.next(), &tile(3.0))
        .unwrap();
    f.write_save_point().unwrap();
    let end = f.len();
    drop(f);
    assert_mended(&path, first..end);
}

/// Bytes that don't read back as they were written are never made to look saved: the open fails.
/// What the save point before the last holds isn't read at all.
#[test]
fn an_open_whose_sync_fails_refuses_a_record_that_does_not_verify() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let mut f = ProjectFile::create(&path, meta(), mesh()).unwrap();
    f.write_displacement(key(1, 0), op(1), &tile(1.0)).unwrap();
    let older = f.locate(&key(1, 0)).unwrap();
    f.save().unwrap();
    f.write_displacement(key(2, 0), op(2), &tile(2.0)).unwrap();
    let newer = f.locate(&key(2, 0)).unwrap();
    f.save().unwrap();
    drop(f);
    fixture::damage(&path, older);
    fail_sync_at(&path, 0);
    let mended = made(&path, || drop(ProjectFile::open(&path).unwrap()));
    let [UNSYNCED, _, wrote_first, .., SYNCED] = mended.as_slice() else {
        panic!("mended: {mended:?}");
    };
    assert!(
        matches!(wrote_first.0, Call::Write { at, .. } if at == newer.offset),
        "from the last save's first record: {wrote_first:?}"
    );
    fixture::damage(&path, newer);
    drop(ProjectFile::open(&path).expect("its sync works: found when read"));
    fail_sync_at(&path, 0);
    let bad = std::fs::read(&path).unwrap();
    let calls = made(&path, || {
        let opened = ProjectFile::open(&path).map(drop);
        assert!(
            matches!(opened, Err(FileError::Damaged { offset }) if offset == newer.offset),
            "{opened:?}"
        );
    });
    assert_eq!(calls, [UNSYNCED, wrote(0..HEADER_LEN as u64)]);
    assert_eq!(std::fs::read(&path).unwrap(), bad, "left as it was");
}

#[test]
fn an_open_whose_second_sync_fails_too_fails() {
    let dir = TestDir::new();
    let path = dir.path("p.bcrf");
    let good = saved_three_times(&path);
    fail_sync_at(&path, 0);
    fail_sync_at(&path, 0);
    let calls = made(&path, || {
        assert!(matches!(ProjectFile::open(&path), Err(FileError::Io(_))));
    });
    assert_eq!(calls.iter().filter(|&&call| call == UNSYNCED).count(), 2);
    assert_eq!(std::fs::read(&path).unwrap(), good, "the same bytes");
}

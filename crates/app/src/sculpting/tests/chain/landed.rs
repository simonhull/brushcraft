//! What landing a stroke does to the previews: a landing whose previews are made again from
//! what they are, and one taken in later, against every preview made from the store's tiles as
//! each batch lands.

use super::*;

/// How a run of [`landings_drawn`] takes its landings in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Landings {
    /// As the brush does: noted, and taken in by the previews when they must
    /// ([`Preview::land_later_over`]).
    Later,
    /// Each as its batch lands ([`Knob::LandsAtOnce`]), the previews it changed under made again
    /// from what they are where they can be.
    AtOnce,
    /// Each as its batch lands, every preview it changed under made from the store's tile and
    /// every dab still shown ([`Preview::remake_every_landing`]): the oracle.
    Afresh,
}

/// What the previews hold after a step of [`landings_drawn`], and how many landings they
/// hadn't taken in then.
type Step = (ShownBits, usize);

/// Draws three strokes of `strokes` (each `Down` to `Up`) on a face of many tiles and lands
/// them, the landings taken in as `landings` says; returns what the previews hold after every
/// step, bit for bit.
///
/// The steps: dabs of the first stroke landing alone; each sample of the second, begun over it
/// (a `Down` arriving mid-way); more of the first landing under both; each sample of the third,
/// over both; more of the first; then, as `end` says, the first landing whole and ending, dabs
/// of the second, and everything, or the first dropping its dabs and the others going with it.
///
/// A step is settled before it is looked at, as [`seams_drawn`]'s are.
fn landings_drawn(
    epoch: Instant,
    strokes: &[Vec<PenSample>; 3],
    landings: Landings,
    end: SeamsEnd,
) -> Vec<Step> {
    let level = Level::new(BACKLOG_LEVEL).expect("a level");
    let config = StoreConfig::new(256 << 20, 1).with_display(level);
    let mut run = Chain::new(epoch, Some(config));
    run.build_display();
    run.brush.set_radius(ORDINARY_RADIUS);
    let at_once = if landings == Landings::Later {
        Knob::None
    } else {
        Knob::LandsAtOnce
    };
    run.brush.knob = at_once;
    let [first, second, third] = strokes;
    let mut shown: Vec<Step> = Vec::new();
    let look = |chain: &mut Chain, steps: &mut Vec<Step>| {
        let owed = chain.brush.preview.as_ref().map_or(0, Preview::owed);
        steps.push((ShownBits::of(chain.project.store()), owed));
    };
    let afresh = |chain: &mut Chain| {
        if let Some(preview) = chain.brush.preview.as_mut() {
            preview.remake_every_landing(landings == Landings::Afresh);
        }
    };
    let settle = |chain: &mut Chain, steps: &mut Vec<Step>| {
        for _ in 0..HOVER_FRAMES {
            let unshown = chain.brush.strokes.iter().any(|stroke| {
                let mut sources = stroke.sources.iter();
                sources.any(|source| !source.shown)
            });
            let preview = chain.brush.preview.as_ref();
            let pending = preview.is_some_and(Preview::displays_pending);
            if !unshown && !pending {
                break;
            }
            if unshown {
                chain.frame(&[]);
            } else {
                chain.prepare();
            }
        }
        look(chain, steps);
    };
    let land = |chain: &mut Chain, steps: &mut Vec<Step>, count: usize| {
        for _ in 0..count {
            afresh(chain);
            assert_eq!(chain.land_one().dabs_applied, 1, "the first lands a dab");
            settle(chain, steps);
        }
    };
    run.frame(first);
    run.prepare();
    run.cut();
    look(&mut run, &mut shown);
    // The first stroke lands alone.
    land(&mut run, &mut shown, 4);
    // A `Down` arrives mid-way: the second stroke, over the first.
    let down = second.first().expect("a Down");
    assert_eq!(run.route(down), Route::Brush, "on the surface");
    for sample in second {
        afresh(&mut run);
        run.frame(std::slice::from_ref(sample));
        settle(&mut run, &mut shown);
    }
    assert_eq!(run.ops().len(), 2, "the second began over the first");
    land(&mut run, &mut shown, 6);
    // A third stroke, over both.
    for sample in third {
        afresh(&mut run);
        run.frame(std::slice::from_ref(sample));
        settle(&mut run, &mut shown);
    }
    assert_eq!(run.ops().len(), 3, "the third began over both");
    land(&mut run, &mut shown, 3);
    if end == SeamsEnd::Dropped {
        run.brush.knob = Knob::LandingFails;
        afresh(&mut run);
        run.land_one();
        assert!(run.ops().is_empty(), "every stroke ended");
        look(&mut run, &mut shown);
        run.brush.abandon();
        run.close();
        return shown;
    }
    // The first lands whole and ends: the second's op begins.
    let mut steps = 0;
    while run.ops().len() > 2 {
        afresh(&mut run);
        run.land_one();
        settle(&mut run, &mut shown);
        steps += 1;
        assert!(steps < 10_000, "the first lands");
    }
    run.cut();
    land(&mut run, &mut shown, 3);
    afresh(&mut run);
    run.land_all();
    look(&mut run, &mut shown);
    run.close();
    shown
}

/// The three strokes of these tests: a long one across the face, a second crossing it, and a
/// third over both.
fn three_strokes() -> [Vec<PenSample>; 3] {
    [
        stroke(((110.0, 100.0), (210.0, 110.0)), 30),
        stroke(((150.0, 101.0), (176.0, 112.0)), 8),
        stroke(((140.0, 110.0), (185.0, 100.0)), 8),
    ]
}

#[test]
fn previews_made_again_from_what_they_are_show_what_those_made_from_the_store_show() {
    // One stroke landing alone, two with seams between them, three in a chain, a `Down`
    // arriving mid-way, and a stroke dropping its dabs: after every landing, the previews made
    // again from what they are against every one made from the store's tile and the dabs
    // still shown, bit for bit.
    for end in [SeamsEnd::Landed, SeamsEnd::Dropped] {
        let epoch = Instant::now();
        let strokes = three_strokes();
        let standing = landings_drawn(epoch, &strokes, Landings::AtOnce, end);
        let afresh = landings_drawn(epoch, &strokes, Landings::Afresh, end);
        assert_eq!(standing.len(), afresh.len(), "{end:?}: the same steps");
        let met = standing.iter().any(|(shown, _)| shown.finest.len() > 1);
        assert!(met, "{end:?}: finest previews were shown");
        let steps = standing.iter().zip(&afresh).enumerate();
        for (step, ((with, _), (without, _))) in steps {
            let same = with == without;
            assert!(same, "{end:?}: the previews differ after step {step}");
            assert!(
                with.cracks.is_empty(),
                "{end:?}: previews apart after step {step}: {} vertices, the first {:?}",
                with.cracks.len(),
                with.cracks.first()
            );
        }
    }
}

#[test]
fn landings_taken_in_later_leave_no_crack_and_end_as_those_taken_in_at_once() {
    // The brush's own way: a landing is noted, and the previews take it in when they must.
    // Until they do, nothing shown changes as a batch lands, and no two previews part; once
    // they have, they hold what taking each landing in at once leaves, bit for bit.
    for end in [SeamsEnd::Landed, SeamsEnd::Dropped] {
        let epoch = Instant::now();
        let strokes = three_strokes();
        let later = landings_drawn(epoch, &strokes, Landings::Later, end);
        let at_once = landings_drawn(epoch, &strokes, Landings::AtOnce, end);
        assert_eq!(later.len(), at_once.len(), "{end:?}: the same steps");
        let owing = later.iter().filter(|(_, owed)| *owed > 0).count();
        assert!(owing > 0, "{end:?}: landings were left to take in later");
        let mut taken_in = 0;
        let steps = later.iter().zip(&at_once).enumerate();
        for (step, ((shown, owed), (oracle, _))) in steps {
            assert!(
                shown.cracks.is_empty(),
                "{end:?}: previews apart after step {step}, {owed} landings owed: {} vertices, \
                 the first {:?}",
                shown.cracks.len(),
                shown.cracks.first()
            );
            if *owed == 0 {
                taken_in += 1;
                let same = shown == oracle;
                assert!(same, "{end:?}: the previews differ after step {step}");
            }
        }
        assert!(taken_in > 1, "{end:?}: and were taken in: {taken_in} steps");
        // A landing not taken in changes nothing shown.
        let pairs = later.iter().zip(later.iter().skip(1)).enumerate();
        let mut unchanged = 0;
        for (step, ((before, owed_before), (after, owed_after))) in pairs {
            // The landing steps come after the first look, one dab each.
            if owed_after.checked_sub(*owed_before) == Some(1) {
                unchanged += 1;
                let same = before == after;
                assert!(same, "{end:?}: step {} changed what is shown", step + 1);
            }
        }
        assert!(unchanged > 0, "{end:?}: landings were noted and left");
    }
}

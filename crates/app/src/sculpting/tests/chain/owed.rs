//! What the brush shows while its previews owe landings ([`Preview::land_later_over`]),
//! against a store that never got them.
//!
//! A landing taken in later claims that the previews go on showing, exactly, the surface as it
//! was before the landing. So three strokes are drawn and landed twice: once as the brush does,
//! its catch-up's landings noted and taken in when a call must or has the time, and once (**the
//! oracle**) with the dabs of every landing the first run owed held back from the store
//! altogether, landed at once at the call where the first run took them in. After every step
//! the two hold the same previews, bit for bit.

use super::*;

/// A step of a run of [`play`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// Every sample of the first stroke, `Down` to `Up`, in one frame.
    First,
    /// The next sample of the second stroke (`1`) or the third (`2`), in a frame of its own:
    /// its `Down` routed first.
    Sample(usize),
    /// A dab of the oldest stroke lands.
    Land,
    /// Dabs of the oldest stroke land, one a step, until it has landed whole and ended.
    LandOut,
    /// The journal is cut.
    Cut,
    /// The oldest stroke's next landing fails: it drops its dabs, and every stroke goes.
    Fail,
    /// Everything lands, as in a flush.
    LandAll,
}

/// One call into the brush, as a run made it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Call {
    /// A frame's step given every sample of the first stroke.
    First,
    /// A frame's step given this sample of this stroke.
    Sample(usize, usize),
    /// A frame's step with no sample: dabs placed and not yet shown are.
    Frame,
    /// A `prepare`: display previews that waited for their futures are made.
    Prepare,
    /// A step that lands a dab.
    Land,
    /// The journal's cut.
    Cut,
    /// A landing that fails.
    Fail,
    /// A flush.
    LandAll,
}

/// A call a run made, and how it left the run.
#[derive(Debug, Clone, Copy)]
struct Made {
    /// The call.
    call: Call,
    /// Whether the previews owed no landing after it.
    owes_nothing: bool,
    /// Whether it ended a step, the run then looked at.
    ends_step: bool,
}

/// What a run holds after a step.
struct After {
    /// The step.
    step: Step,
    /// What the previews hold.
    shown: ShownBits,
    /// How many landings they owe.
    owed: usize,
}

/// How a run of [`play`] takes its landings.
enum Landings<'a> {
    /// As the brush does.
    Owed,
    /// The oracle: these calls again, the dabs of a landing held back wherever the run that
    /// made them owed it after, and landed at once before the call that left it owing nothing.
    HeldBack(&'a [Made]),
}

/// A run under way.
struct Run<'a> {
    /// The brush and its project.
    chain: Chain,
    /// The three strokes' samples.
    strokes: &'a [Vec<PenSample>; 3],
    /// How many samples of each stroke have been given.
    given: [usize; 3],
    /// The calls made, for the oracle to make again.
    made: Vec<Made>,
    /// What the run held after each step.
    after: Vec<After>,
    /// How many landings were taken in on the pen's path: in a frame given a sample.
    on_the_pens_path: usize,
}

impl Run<'_> {
    /// How many landings the previews owe.
    fn owed(&self) -> usize {
        self.chain.brush.preview.as_ref().map_or(0, Preview::owed)
    }

    /// Makes `call`, and notes it.
    fn call(&mut self, call: Call) {
        let chain = &mut self.chain;
        match call {
            Call::First => {
                chain.frame(&self.strokes[0]);
            }
            Call::Sample(stroke, at) => {
                let sample = self.strokes[stroke][at];
                if at == 0 {
                    assert_eq!(chain.route(&sample), Route::Brush, "on the surface");
                }
                let report = chain.frame(std::slice::from_ref(&sample));
                self.on_the_pens_path += report.settles.in_step;
            }
            Call::Frame => {
                chain.frame(&[]);
            }
            Call::Prepare => chain.prepare(),
            Call::Land => {
                assert_eq!(chain.land_one().dabs_applied, 1, "a dab lands");
            }
            Call::Cut => chain.cut(),
            Call::Fail => {
                let knob = std::mem::replace(&mut chain.brush.knob, Knob::LandingFails);
                chain.land_one();
                chain.brush.knob = knob;
                assert!(chain.ops().is_empty(), "every stroke ended");
            }
            Call::LandAll => chain.land_all(),
        }
        self.made.push(Made {
            call,
            owes_nothing: self.owed() == 0,
            ends_step: false,
        });
    }

    /// Frames with no sample until every dab placed is shown, and `prepare`s until no display
    /// preview waits to be made a later stroke's: a step is looked at once it has settled.
    fn settle(&mut self) {
        for _ in 0..HOVER_FRAMES {
            let chain = &self.chain;
            let unshown = chain.brush.strokes.iter().any(|stroke| {
                let mut sources = stroke.sources.iter();
                sources.any(|source| !source.shown)
            });
            let preview = chain.brush.preview.as_ref();
            let pending = preview.is_some_and(Preview::displays_pending);
            if unshown {
                self.call(Call::Frame);
            } else if pending {
                self.call(Call::Prepare);
            } else {
                return;
            }
        }
        panic!("the step never settles");
    }

    /// Notes the end of `step`: what the run holds now.
    fn look(&mut self, step: Step) {
        if let Some(last) = self.made.last_mut() {
            last.ends_step = true;
        }
        let owed = self.owed();
        let shown = ShownBits::of(self.chain.project.store());
        self.after.push(After { step, shown, owed });
    }

    /// Takes `step` as the brush does.
    fn take(&mut self, step: Step) {
        match step {
            Step::First => {
                self.call(Call::First);
                self.call(Call::Prepare);
                self.call(Call::Cut);
            }
            Step::Sample(stroke) => {
                let at = self.given[stroke];
                self.given[stroke] += 1;
                self.call(Call::Sample(stroke, at));
                self.settle();
            }
            Step::Land => {
                self.call(Call::Land);
                self.settle();
            }
            Step::LandOut => {
                let strokes = self.chain.ops().len();
                for _ in 0..10_000 {
                    if self.chain.ops().len() < strokes {
                        return;
                    }
                    self.call(Call::Land);
                    self.settle();
                    self.look(step);
                }
                panic!("the oldest stroke never lands");
            }
            Step::Cut => self.call(Call::Cut),
            Step::Fail => self.call(Call::Fail),
            Step::LandAll => self.call(Call::LandAll),
        }
        if step != Step::LandOut {
            self.look(step);
        }
    }

    /// Makes `calls` again as the oracle: see [`Landings::HeldBack`].
    fn replay(&mut self, calls: &[Made], steps: &[Step]) {
        let mut held = 0;
        let mut steps = steps.iter();
        for made in calls {
            let landing = made.call == Call::Land;
            if made.owes_nothing && held > 0 && !landing {
                self.wait(false);
                for _ in 0..std::mem::take(&mut held) {
                    self.call(Call::Land);
                }
            }
            match (landing, made.owes_nothing) {
                (true, false) => held += 1,
                (true, true) => {
                    self.wait(false);
                    for _ in 0..=std::mem::take(&mut held) {
                        self.call(Call::Land);
                    }
                }
                (false, _) => {
                    self.wait(held > 0);
                    self.call(made.call);
                }
            }
            if made.ends_step {
                let step = *steps.next().expect("a step for each look");
                self.look(step);
            }
        }
    }

    /// Has the previews make no display preview on the pen's path if `waits`, as those that
    /// owe landings make none ([`Preview::wait_as_with_landings_owed`]).
    fn wait(&mut self, waits: bool) {
        if let Some(preview) = self.chain.brush.preview.as_mut() {
            preview.wait_as_with_landings_owed(waits);
        }
    }
}

/// Draws `strokes` through `steps` on a face of many tiles, its landings taken in as
/// `landings` says; returns the run.
fn play<'a>(
    epoch: Instant,
    strokes: &'a [Vec<PenSample>; 3],
    steps: &[Step],
    landings: &Landings<'_>,
) -> Run<'a> {
    let level = Level::new(BACKLOG_LEVEL).expect("a level");
    let config = StoreConfig::new(256 << 20, 1).with_display(level);
    let mut chain = Chain::new(epoch, Some(config));
    chain.build_display();
    chain.brush.set_radius(ORDINARY_RADIUS);
    let mut run = Run {
        chain,
        strokes,
        given: [0; 3],
        made: Vec::new(),
        after: Vec::new(),
        on_the_pens_path: 0,
    };
    match landings {
        Landings::Owed => {
            for &step in steps {
                run.take(step);
            }
        }
        Landings::HeldBack(calls) => {
            run.chain.brush.knob = Knob::LandsAtOnce;
            run.replay(calls, steps);
        }
    }
    run
}

/// The steps of these tests: the first stroke lands alone, a `Down` arrives mid-way and the
/// second stroke is drawn over it, more lands under both, a third is drawn over both, more
/// lands; then, as `end` says, the first lands whole and ends, the second lands a few dabs
/// and everything lands, or the first drops its dabs and the others go with it.
fn steps(strokes: &[Vec<PenSample>; 3], end: SeamsEnd) -> Vec<Step> {
    let mut steps = vec![Step::First];
    steps.extend([Step::Land; 4]);
    steps.extend(strokes[1].iter().map(|_| Step::Sample(1)));
    steps.extend([Step::Land; 6]);
    steps.extend(strokes[2].iter().map(|_| Step::Sample(2)));
    steps.extend([Step::Land; 3]);
    match end {
        SeamsEnd::Dropped => steps.push(Step::Fail),
        SeamsEnd::Landed => {
            steps.push(Step::LandOut);
            steps.push(Step::Cut);
            steps.extend([Step::Land; 3]);
            steps.push(Step::LandAll);
        }
    }
    steps
}

#[test]
fn with_landings_owed_the_previews_show_a_store_that_never_got_them() {
    // One stroke landing alone, two with seams between them, three in a chain, landings
    // between a later stroke's samples, a `Down` arriving mid-way, a stroke dropping its
    // dabs: after every step, the previews of the brush that owes landings against those of
    // one whose store never got them.
    for end in [SeamsEnd::Landed, SeamsEnd::Dropped] {
        let epoch = Instant::now();
        let strokes = [
            stroke(((110.0, 100.0), (210.0, 110.0)), 30),
            stroke(((150.0, 101.0), (176.0, 112.0)), 8),
            stroke(((140.0, 110.0), (185.0, 100.0)), 8),
        ];
        let plan = steps(&strokes, end);
        let brush = play(epoch, &strokes, &plan, &Landings::Owed);
        let looked: Vec<Step> = brush.after.iter().map(|after| after.step).collect();
        let oracle = play(epoch, &strokes, &looked, &Landings::HeldBack(&brush.made));
        assert_eq!(brush.after.len(), oracle.after.len(), "{end:?}: the same steps");
        let owing = brush.after.iter().filter(|after| after.owed > 0).count();
        assert!(owing > 3, "{end:?}: landings were left owed: {owing} steps");
        let over_two = brush.after.iter().any(|after| {
            after.owed > 0 && matches!(after.step, Step::Sample(2)) && after.shown.finest.len() > 1
        });
        assert!(over_two, "{end:?}: also while a third stroke was drawn");
        let pairs = brush.after.iter().zip(&oracle.after).enumerate();
        for (n, (with, without)) in pairs {
            let (step, owed) = (with.step, with.owed);
            assert!(
                with.shown.cracks.is_empty(),
                "{end:?}: previews apart after step {n}, {step:?}, {owed} landings owed: {:?}",
                with.shown.cracks.first()
            );
            assert!(
                with.shown.finest == without.shown.finest,
                "{end:?}: finest previews differ after step {n}, {step:?}, {owed} landings owed"
            );
            assert!(
                with.shown.display == without.shown.display,
                "{end:?}: display previews differ after step {n}, {step:?}, {owed} landings owed"
            );
        }
        assert_eq!(
            brush.on_the_pens_path, 0,
            "{end:?}: no landing is taken in in a frame given a pen sample"
        );
        for mut run in [brush, oracle] {
            if end == SeamsEnd::Dropped {
                run.chain.brush.abandon();
            }
            run.chain.close();
        }
    }
}

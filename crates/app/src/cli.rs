//! The command line: the project to open and how to run.
//!
//! Hand-parsed from `std::env::args`, as the benchmark harness does: `brushcraft PROJECT
//! [--flag VALUE | --flag=VALUE | --switch]…`. Every option has a default, and an unknown one
//! is refused, so a typo never runs with a setting silently ignored.

use std::ffi::{OsStr, OsString};
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use geom::Level;
use render::gpu::AdapterRequest;
use render::surface::Size;

use crate::frame::RecordSetup;
use crate::script::{Script, ScriptPath, Speed};

/// What the app prints when its arguments don't parse.
pub(crate) const USAGE: &str = "\
usage: brushcraft PROJECT [OPTIONS]

Opens the project (a .bcrf file outside the source repository) in a window and draws it.
The pen sculpts where it touches the model ([ and ] its size, - and = its strength); off the
model it orbits. Drag with the left button to orbit, with Shift or the right or middle button
to pan, with Ctrl to zoom; the wheel zooms too. The pen's first barrel button zooms, its
second pans. Ctrl+S saves the project.

options:
  --level N        the finest level of the display layer the store keeps (default 9)
  --budget-mib N   the tile store's memory budget (default 2048)
  --adapter A      the GPU: default (the system's high-performance one), hardware (the
                   default unless it is a CPU rasterizer), software (a CPU rasterizer such as
                   lavapipe), or any other text, matched against the adapters' names
  --size WxH       the window's size, or the offscreen frame's (default 1280x800)
  --frames N       draw N frames, every one, then close: a scripted run
  --script         move the camera along the benchmark path (still, an orbit, a zoom in, a
                   flick, still), drawing every frame, then close: the measured run
  --script-path P  the path --script runs: benchmark (the default); strokes (still, in
                   close, a pen stroke, out, a stroke seen from a distance, round, a fast
                   long stroke across the whole model, again pressed hard, round and down, a
                   stroke of a million-vertex brush, still): the pen's latency, a stroke from
                   afar, a brush keeping up, and a big brush's preview and catch-up; or sweep (still, in close looking at
                   the surface at a slant, one long stroke pressed from none to full, still):
                   how a stroke looks, with --screenshot; or spiral (one stroke 25 s long
                   across the whole sphere): what a stroke's length costs; or spiral-light,
                   that stroke touching down lightly; or near (still, in close, the first
                   of the strokes): what a stroke costs on its own; or over (six pairs of
                   strokes, the later drawn over the earlier while it still lands): what a
                   stroke over one still landing costs; or over-brief (one of
                   those pairs and three strokes at once): that such a run records
  --script-speed X run the path X times as fast (default 1)
  --record FILE    with --script, write a JSON line per frame to FILE: GPU phase times, the
                   owner thread's phases, what was drawn, residency and uploads; in a window
                   with neither --script nor --frames, the same for a live session (the pen's
                   latency of strokes drawn by hand), written as the window closes
  --no-gpu-timing  don't time the GPU, even where it can be (with --script)
  --show-bar       with --script, keep a bar up that answers nothing, at full strength under
                   the pen, so the UI draws in every frame: for measuring what it costs
  --land-at-once   with --script, the previews of a stroke that lands are made again as each
                   batch lands, not when the brush finds the time: the same picture, for
                   measuring what taking the landings in later buys and costs
  --offscreen      no window: draw into a texture (needs --frames or --script)
  --restore        with --offscreen, bring back the project's unsaved work as a window does,
                   saying `restored: FILE`; without it an offscreen run never picks up a
                   recovery file
  --screenshot FILE
                   with --offscreen, write the last frame drawn to FILE as a PNG when the
                   run ends";

/// What ends a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Run {
    /// Nothing: the window is closed.
    Open,
    /// That many frames drawn, every one.
    Frames(u64),
    /// The benchmark camera path ([`crate::script`]) run through, at this speed.
    Script(Speed),
}

/// How the app runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Mode {
    /// What ends the run.
    pub(crate) run: Run,
    /// Whether frames are drawn into a texture, with no window (never with [`Run::Open`]:
    /// nothing would end it).
    pub(crate) offscreen: bool,
}

/// What the command line asks for.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Options {
    /// The project file, as given.
    pub(crate) project: PathBuf,
    /// The finest level of the display layer.
    pub(crate) level: Level,
    /// The tile store's budget, in bytes.
    pub(crate) budget_bytes: usize,
    /// Which GPU to use.
    pub(crate) adapter: AdapterRequest,
    /// The window's or offscreen frame's size.
    pub(crate) size: Size,
    /// How to run.
    pub(crate) mode: Mode,
    /// Where a scripted run's per-frame records go ([`crate::record`]), if anywhere.
    pub(crate) record: Option<PathBuf>,
    /// Whether a scripted run times the GPU's phases, where the device can.
    pub(crate) gpu_timing: bool,
    /// The path a `--script` run follows.
    pub(crate) script_path: ScriptPath,
    /// Where an offscreen run writes its last frame as a PNG ([`crate::screenshot`]), if
    /// anywhere.
    pub(crate) screenshot: Option<PathBuf>,
    /// Whether an offscreen run brings back unsaved work: the kill test's. A measured run must
    /// never pick up a recovery file, so it doesn't unless asked.
    pub(crate) restore: bool,
    /// Whether a scripted run keeps a bar up, for measuring the UI ([`Dialogs::show_test_bar`]).
    ///
    /// [`Dialogs::show_test_bar`]: crate::dialogs::Dialogs::show_test_bar
    pub(crate) show_bar: bool,
    /// Whether a scripted run's brush has its previews take every landing in as its batch
    /// lands, for measuring against taking them in later (`Sculpting::landing_at_once`).
    pub(crate) land_at_once: bool,
}

/// The default finest level: the benchmark project's.
const DEFAULT_LEVEL: u8 = 9;
/// The default budget, in MiB.
const DEFAULT_BUDGET_MIB: usize = 2048;
/// The default size.
const DEFAULT_SIZE: (u32, u32) = (1280, 800);

impl Options {
    /// Parses the arguments after the program name.
    ///
    /// # Errors
    ///
    /// On an unknown option, an option without its value or with one that doesn't parse, no
    /// project or more than one, `--offscreen` without `--frames` or `--script`, both of those,
    /// `--record`, `--script-path`, `--script-speed` or `--show-bar` without `--script`, or
    /// `--screenshot` or `--restore` without `--offscreen`.
    pub(crate) fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Self> {
        let mut project = None;
        let mut level = DEFAULT_LEVEL;
        let mut budget_mib = DEFAULT_BUDGET_MIB;
        let mut adapter = AdapterRequest::Default;
        let mut size = None;
        let mut frames = None;
        let mut script = false;
        let mut speed = None;
        let mut path = None;
        let mut record = None;
        let mut screenshot = None;
        let mut gpu_timing = true;
        let mut offscreen = false;
        let mut restore = false;
        let mut show_bar = false;
        let mut land_at_once = false;
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            if let Some(value) = flag_value(&arg, "--level", &mut args)? {
                level = number(&value, "--level")?;
            } else if let Some(value) = flag_value(&arg, "--budget-mib", &mut args)? {
                budget_mib = number(&value, "--budget-mib")?;
            } else if let Some(value) = flag_value(&arg, "--adapter", &mut args)? {
                adapter = match text(&value, "--adapter")? {
                    "default" => AdapterRequest::Default,
                    "hardware" => AdapterRequest::Hardware,
                    "software" => AdapterRequest::Software,
                    name => AdapterRequest::Named(name.to_owned()),
                };
            } else if let Some(value) = flag_value(&arg, "--size", &mut args)? {
                size = Some(parse_size(text(&value, "--size")?)?);
            } else if let Some(value) = flag_value(&arg, "--frames", &mut args)? {
                let count: u64 = number(&value, "--frames")?;
                ensure!(count > 0, "--frames needs at least 1; {USAGE}");
                frames = Some(count);
            } else if let Some(value) = flag_value(&arg, "--script-speed", &mut args)? {
                let parsed: Speed = text(&value, "--script-speed")?.parse()?;
                speed = Some(parsed);
            } else if let Some(value) = flag_value(&arg, "--script-path", &mut args)? {
                let parsed: ScriptPath = text(&value, "--script-path")?.parse()?;
                path = Some(parsed);
            } else if let Some(value) = flag_value(&arg, "--record", &mut args)? {
                record = Some(PathBuf::from(value));
            } else if let Some(value) = flag_value(&arg, "--screenshot", &mut args)? {
                screenshot = Some(PathBuf::from(value));
            } else if arg == "--script" {
                script = true;
            } else if arg == "--no-gpu-timing" {
                gpu_timing = false;
            } else if arg == "--offscreen" {
                offscreen = true;
            } else if arg == "--restore" {
                restore = true;
            } else if arg == "--show-bar" {
                show_bar = true;
            } else if arg == "--land-at-once" {
                land_at_once = true;
            } else if arg.to_str().is_some_and(|a| a.starts_with('-')) {
                bail!("unknown option {}; {USAGE}", arg.display());
            } else if project.replace(PathBuf::from(arg)).is_some() {
                bail!("more than one project; {USAGE}");
            }
        }
        let project = project.ok_or_else(|| anyhow!("no project given; {USAGE}"))?;
        let run = match (frames, script) {
            (Some(_), true) => bail!("--frames or --script, not both: each ends the run"),
            (Some(frames), false) => Run::Frames(frames),
            (None, true) => Run::Script(speed.unwrap_or(Speed::ONE)),
            (None, false) => Run::Open,
        };
        ensure!(
            !offscreen || run != Run::Open,
            "--offscreen needs --frames or --script: with no window, nothing closes it"
        );
        let scripted = matches!(run, Run::Script(_));
        check_script_only(scripted, speed.is_some() || path.is_some(), show_bar)?;
        ensure!(
            scripted || !land_at_once,
            "--land-at-once goes with --script: it is for measuring"
        );
        ensure!(
            record.is_none() || matches!(run, Run::Script(_) | Run::Open),
            "--record goes with --script, or with a window's open run (a live session)"
        );
        check_offscreen_only(offscreen, screenshot.is_some(), restore)?;
        let mode = Mode { run, offscreen };
        let default_size = Size::new(DEFAULT_SIZE.0, DEFAULT_SIZE.1)
            .ok_or_else(|| anyhow!("the default size is not empty"))?;
        Ok(Self {
            project,
            level: Level::new(level).map_err(|e| anyhow!("--level {level}: {e}"))?,
            budget_bytes: budget_mib
                .checked_mul(1 << 20)
                .ok_or_else(|| anyhow!("--budget-mib {budget_mib} is too large"))?,
            adapter,
            size: size.unwrap_or(default_size),
            mode,
            record,
            gpu_timing,
            script_path: path.unwrap_or_default(),
            screenshot,
            restore,
            show_bar,
            land_at_once,
        })
    }

    /// Whether the run brings back unsaved work as it opens: a window's open run, and an offscreen
    /// run with `--restore`. Never a scripted window, or an offscreen run not asked to: measured
    /// runs must not pick up a recovery file.
    pub(crate) fn restores(&self) -> bool {
        self.restore || (self.mode.run == Run::Open && !self.mode.offscreen)
    }

    /// A `--frames` run's frame count.
    pub(crate) const fn frames(&self) -> Option<u64> {
        match self.mode.run {
            Run::Frames(frames) => Some(frames),
            Run::Open | Run::Script(_) => None,
        }
    }

    /// A `--script` run's camera path.
    pub(crate) fn script(&self) -> Option<Script> {
        match self.mode.run {
            Run::Script(speed) => Some(Script::new(self.script_path, speed)),
            Run::Open | Run::Frames(_) => None,
        }
    }

    /// Whether the run times the GPU: a script's, unless `--no-gpu-timing`.
    pub(crate) const fn times_gpu(&self) -> bool {
        self.gpu_timing && matches!(self.mode.run, Run::Script(_))
    }

    /// What a recorded run's record says of its setting, the GPU timed or not (`gpu_timing`,
    /// as the render thread found), the project beginning to open at `opening`; `None` without
    /// `--record`. Whether the level choice's stages are timed is found as the frame loop starts
    /// ([`crate::start`]).
    pub(crate) fn record_setup(&self, gpu_timing: bool, opening: Instant) -> Option<RecordSetup> {
        self.record.as_ref().map(|path| RecordSetup {
            path: Some(path.clone()),
            project: self.project.display().to_string(),
            gpu_timing,
            lod_timing: false,
            opening,
        })
    }
}

/// Refuses what goes with `--script` alone, on a run that isn't `scripted`: a `path_given` or
/// speed, or `show_bar`.
///
/// # Errors
///
/// If either was given.
fn check_script_only(scripted: bool, path_given: bool, show_bar: bool) -> Result<()> {
    ensure!(
        scripted || !path_given,
        "--script-path and --script-speed go with --script"
    );
    ensure!(
        scripted || !show_bar,
        "--show-bar goes with --script: it is for measuring, and a bar nobody can answer would be \
         in a person's way"
    );
    Ok(())
}

/// Checks what only an offscreen run takes: whether it is one, with `--screenshot` and `--restore`
/// given or not.
///
/// # Errors
///
/// If either is given to a run that isn't.
fn check_offscreen_only(offscreen: bool, screenshot: bool, restore: bool) -> Result<()> {
    ensure!(
        offscreen || !screenshot,
        "--screenshot goes with --offscreen: a window's frames are the compositor's to capture"
    );
    ensure!(
        offscreen || !restore,
        "--restore goes with --offscreen: a window's open run restores by itself, and a scripted \
         one never does"
    );
    Ok(())
}

/// The value of `flag` if `arg` is it, as `flag VALUE` (taking the next argument) or
/// `flag=VALUE`.
///
/// # Errors
///
/// If `arg` is `flag` and no argument follows.
fn flag_value(
    arg: &OsStr,
    flag: &str,
    rest: &mut impl Iterator<Item = OsString>,
) -> Result<Option<OsString>> {
    if arg == flag {
        return rest
            .next()
            .with_context(|| format!("{flag} needs a value; {USAGE}"))
            .map(Some);
    }
    Ok(arg
        .to_str()
        .and_then(|a| a.strip_prefix(flag)?.strip_prefix('='))
        .map(OsString::from))
}

/// `value` as text.
///
/// # Errors
///
/// If it isn't UTF-8.
fn text<'a>(value: &'a OsStr, flag: &str) -> Result<&'a str> {
    value
        .to_str()
        .ok_or_else(|| anyhow!("{flag}: {} isn't text", value.display()))
}

/// `value` parsed as a number.
///
/// # Errors
///
/// If it isn't text or doesn't parse.
fn number<T: FromStr>(value: &OsStr, flag: &str) -> Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    let text = text(value, flag)?;
    text.parse()
        .with_context(|| format!("{flag} {text} isn't a number"))
}

/// A size written `WxH`, both non-zero.
///
/// # Errors
///
/// If it isn't two numbers around an `x`, or either is zero.
fn parse_size(text: &str) -> Result<Size> {
    let (width, height) = text
        .split_once('x')
        .ok_or_else(|| anyhow!("--size {text} isn't WIDTHxHEIGHT"))?;
    let width: u32 = width
        .parse()
        .with_context(|| format!("--size {text}: the width"))?;
    let height: u32 = height
        .parse()
        .with_context(|| format!("--size {text}: the height"))?;
    Size::new(width, height).ok_or_else(|| anyhow!("--size {text} is empty"))
}

#[cfg(test)]
#[expect(clippy::missing_panics_doc, reason = "tests panic to fail")]
mod tests {
    use super::*;

    /// Parses `args` as the arguments after the program name.
    ///
    /// # Errors
    ///
    /// As [`Options::parse`].
    fn parse(args: &[&str]) -> Result<Options> {
        Options::parse(args.iter().map(OsString::from))
    }

    #[test]
    fn a_project_alone_takes_every_default() {
        let options = parse(&["p.bcrf"]).unwrap();
        assert_eq!(options.project, PathBuf::from("p.bcrf"));
        assert_eq!(options.level, Level::new(9).unwrap());
        assert_eq!(options.budget_bytes, 2048 << 20);
        assert_eq!(options.adapter, AdapterRequest::Default);
        assert_eq!(options.size, Size::new(1280, 800).unwrap());
        assert_eq!(options.mode, mode(Run::Open, false));
        assert_eq!((options.record, options.gpu_timing), (None, true));
        assert_eq!(options.screenshot, None);
    }

    #[test]
    fn every_option_in_either_form() {
        let options = parse(&[
            "--level=6",
            "--budget-mib",
            "512",
            "--adapter",
            "software",
            "--size=640x480",
            "--frames",
            "10",
            "--offscreen",
            "p.bcrf",
        ])
        .unwrap();
        assert_eq!(options.level, Level::new(6).unwrap());
        assert_eq!(options.budget_bytes, 512 << 20);
        assert_eq!(options.adapter, AdapterRequest::Software);
        assert_eq!(options.size, Size::new(640, 480).unwrap());
        assert_eq!(options.mode, mode(Run::Frames(10), true));
        assert_eq!(
            parse(&["p.bcrf", "--adapter=4090"]).unwrap().adapter,
            AdapterRequest::Named("4090".to_owned())
        );
        assert_eq!(
            parse(&["p.bcrf", "--frames=3"]).unwrap().mode,
            mode(Run::Frames(3), false)
        );
    }

    #[test]
    fn bad_arguments_are_refused() {
        for args in [
            &[][..],
            &["a.bcrf", "b.bcrf"],
            &["p.bcrf", "--verbose"],
            &["p.bcrf", "--level"],
            &["p.bcrf", "--level", "nine"],
            &["p.bcrf", "--level", "99"],
            &["p.bcrf", "--size", "640"],
            &["p.bcrf", "--size", "0x480"],
            &["p.bcrf", "--frames", "0"],
            &["p.bcrf", "--offscreen"],
            &["p.bcrf", "--script", "--frames", "3"],
            &["p.bcrf", "--frames", "3", "--record", "r.jsonl"],
            &["p.bcrf", "--frames", "3", "--script-speed", "2"],
            &["p.bcrf", "--script", "--script-speed", "0"],
            &["p.bcrf", "--script-path", "strokes"],
            &["p.bcrf", "--show-bar"],
            &["p.bcrf", "--land-at-once"],
            &["p.bcrf", "--frames", "3", "--land-at-once"],
            &["p.bcrf", "--frames", "3", "--show-bar"],
            &["p.bcrf", "--offscreen", "--frames", "3", "--show-bar"],
            &["p.bcrf", "--script", "--script-path", "orbit"],
            &["p.bcrf", "--screenshot", "s.png"],
            &["p.bcrf", "--frames", "3", "--screenshot", "s.png"],
            &["p.bcrf", "--script", "--screenshot=s.png"],
            &["p.bcrf", "--offscreen", "--screenshot", "s.png"],
            &["p.bcrf", "--offscreen", "--frames", "3", "--screenshot"],
            &[
                "p.bcrf",
                "--script-path",
                "sweep",
                "--offscreen",
                "--frames",
                "3",
            ],
        ] {
            assert!(parse(args).is_err(), "{args:?} refused");
        }
    }

    #[test]
    fn a_script_may_show_a_bar_to_measure() {
        let shown = parse(&["p.bcrf", "--script", "--script-path=near", "--show-bar"]).unwrap();
        assert!(shown.show_bar);
        assert_eq!(shown.script_path, ScriptPath::Near);
        assert!(
            !parse(&["p.bcrf", "--script"]).unwrap().show_bar,
            "not by itself"
        );
    }

    #[test]
    fn a_script_runs_offscreen_or_in_a_window_and_may_record() {
        let options = parse(&[
            "p.bcrf",
            "--script",
            "--offscreen",
            "--script-speed=2.5",
            "--record",
            "/tmp/r.jsonl",
            "--no-gpu-timing",
            "--adapter",
            "hardware",
        ])
        .unwrap();
        assert_eq!(
            options.mode,
            mode(Run::Script("2.5".parse().unwrap()), true)
        );
        assert_eq!(options.record, Some(PathBuf::from("/tmp/r.jsonl")));
        assert!(!options.gpu_timing);
        assert_eq!(options.adapter, AdapterRequest::Hardware);
        assert_eq!(
            parse(&["p.bcrf", "--script"]).unwrap().mode,
            mode(Run::Script(Speed::ONE), false),
            "in a window, at real speed"
        );
        assert_eq!(options.script_path, ScriptPath::Benchmark, "by default");
        assert_eq!(
            options.script(),
            Some(Script::benchmark("2.5".parse().unwrap()))
        );
        let strokes = parse(&["p.bcrf", "--script", "--script-path=strokes"]).unwrap();
        assert_eq!(strokes.script(), Some(Script::strokes(Speed::ONE)));
        let live = parse(&["p.bcrf", "--record", "/tmp/live.jsonl"]).unwrap();
        assert_eq!(
            live.mode,
            mode(Run::Open, false),
            "a live session, recorded"
        );
        assert_eq!(live.record, Some(PathBuf::from("/tmp/live.jsonl")));
        assert_eq!(live.script(), None);
    }

    #[test]
    fn an_offscreen_run_may_end_with_a_screenshot() {
        let sweep = parse(&[
            "--offscreen",
            "--script",
            "--script-path",
            "sweep",
            "--screenshot",
            "out.png",
            "--size=640x400",
            "p.bcrf",
        ])
        .unwrap();
        assert_eq!(sweep.mode, mode(Run::Script(Speed::ONE), true));
        assert_eq!(sweep.script(), Some(Script::sweep(Speed::ONE)));
        assert_eq!(sweep.screenshot, Some(PathBuf::from("out.png")));
        assert_eq!(sweep.size, Size::new(640, 400).unwrap());
        let frames = parse(&["p.bcrf", "--offscreen", "--frames=2", "--screenshot=f.png"]).unwrap();
        assert_eq!(frames.mode, mode(Run::Frames(2), true));
        assert_eq!(frames.screenshot, Some(PathBuf::from("f.png")));
    }

    /// The mode `run`, offscreen or not.
    #[test]
    fn only_an_offscreen_run_asks_to_restore_and_a_windows_open_run_does_by_itself() {
        let restores = |args: &[&str]| parse(args).unwrap().restores();
        assert!(restores(&["p.bcrf"]), "a window's open run");
        assert!(!restores(&["p.bcrf", "--frames", "3"]), "a scripted window");
        assert!(!restores(&["p.bcrf", "--script"]), "a measured one");
        assert!(!restores(&["p.bcrf", "--offscreen", "--script"]));
        assert!(restores(&[
            "p.bcrf",
            "--offscreen",
            "--script",
            "--restore"
        ]));
        assert!(restores(&[
            "p.bcrf",
            "--offscreen",
            "--frames=3",
            "--restore"
        ]));
        parse(&["p.bcrf", "--restore"]).unwrap_err();
        parse(&["p.bcrf", "--frames", "3", "--restore"]).unwrap_err();
    }

    const fn mode(run: Run, offscreen: bool) -> Mode {
        Mode { run, offscreen }
    }
}

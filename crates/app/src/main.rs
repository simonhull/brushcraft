//! `brushcraft`: the app. Opens a project and draws it, in a window or offscreen.
//!
//! The main thread owns the project's tile store (it is `!Send`) and runs the frame loop
//! ([`frame`]): input, the brush ([`sculpting`]: the pen sculpts where it touches the surface),
//! the stale-tile feed, the uploads that keep the
//! project's tiles on the GPU ([`uploads`]), then the frame handed to the render thread
//! ([`render_thread`]), which encodes the uploads and the passes, submits and presents them,
//! while the main thread runs the store's jobs. Frames are made only when something asks for
//! one ([`frame::schedule`]). A frame draws the project's surface: the level choice picks the
//! resident tiles to draw, the raster draws their clusters into a visibility buffer, and the
//! shading pass shades it through a MatCap into a linear HDR image, tone mapped, under the debug
//! overlay ([`overlay`]); the camera orbits, pans and zooms with the mouse and the pen
//! ([`navigate`], [`camera`]), and the overlay shows the point of the surface under the
//! pointer, picked by the spatial index ([`pick`]). Keys change how the scene is shown (M the
//! MatCap, W the wireframe, C the debug view of a colour per cluster), each a shading pass alone,
//! and the brush (`[` and `]` its size, `-` and `=` its strength); F frames the model, as opening
//! the project does; Ctrl+S saves ([`saving`]). A window opens a project with what a crash left of
//! it ([`ProjectToOpen::open_restoring`]), saying so on a note the user can answer by going back
//! to the last save, which swaps the project under the running window ([`swap`]). A window's run
//! closes its project once the event loop has ended ([`settled`]), as its [`End`] says: the close
//! bar's Save while dabs still land has the window go at once, and the process finishes unseen,
//! landing and saving with no window, a failure said in a desktop notification ([`notify`]).
//!
//! **Opening a project a finisher holds** takes over from it ([`takeover`]): before any window, the
//! new instance asks the finisher to stop and waits for its locks ([`takeover::make_way`]), then
//! opens the project as usual, restoring what the finisher's recovery file holds, the stroke still
//! landing among it. The finisher listens for that between its batches ([`finish_heard`]), on a
//! socket bound before its window goes ([`listen`]),
//! stops, and exits with success. One that doesn't answer in 5 s, or can't be reached, leaves the
//! window to open with the "Finishing your last session" bar, which opens the project once its
//! locks are free ([`ProjectToOpen::open_when_free`]).
//!
//! In a window ([`window`]) the main thread runs winit's event loop. With `--offscreen
//! --frames N` there is no window: frames are drawn into a texture, so the gate opens and
//! closes a project on lavapipe with no display. With `--script` the camera follows the
//! benchmark path ([`script`]) and every frame is recorded, written with `--record` as JSON lines
//! ([`record`]): the renderer's measured run, which `brushcraft-bench perf` makes its render
//! metrics from. An offscreen run with `--screenshot` writes its last frame as a PNG as it ends
//! ([`screenshot`]). Usage: [`cli::USAGE`].

mod camera;
mod cli;
mod dialogs;
mod frame;
mod navigate;
#[cfg_attr(
    not(target_os = "linux"),
    expect(
        dead_code,
        reason = "elsewhere there is no bus client yet, so what it alone uses goes unused"
    )
)]
mod notify;
mod overlay;
mod pace;
mod paths;
mod pen;
mod pick;
mod record;
mod render_thread;
mod saving;
mod screenshot;
mod script;
mod sculpting;
mod takeover;
#[cfg(test)]
mod test_dir;
#[cfg(test)]
mod testing;
mod uploads;
mod window;

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, mpsc};
use std::time::{Instant, SystemTime};

use anyhow::{Context as _, Result, anyhow, bail};
use render::gpu::{Gpu, GpuError};
use render::surface::{Offscreen, Presentation, Target};
use store::{
    CandidateStatus, Project, ProjectConfig, ProjectError, RecoveryCandidate, SaveOutcome,
    StoreConfig, default_recovery_dir, find_recoveries,
};
use winit::event_loop::EventLoop;

use crate::cli::Options;
use crate::dialogs::{LastStroke, Unfinished};
use crate::frame::schedule::Next;
use crate::frame::{Brush, Finished, GpuWait, NoPen, Owner, Reopen, Setup, Uploads};
use crate::pace::{Pacer, SystemTimer};
use crate::pick::Picker;
use crate::render_thread::{Hooks, RenderThread};
use crate::sculpting::Sculpting;
use crate::takeover::{Patience, SocketDir, Way};
use crate::uploads::GpuResidency;
use crate::window::WindowApp;

/// The site the app's op ids carry: one, until sessions on several machines edit one project.
const SITE: u16 = 1;

/// The app's frame loop: the pen sculpts, the project's tiles kept on the GPU.
pub(crate) type AppOwner = Owner<Sculpting, GpuResidency>;

/// The frame loop over `project` as `setup` says, its tiles kept on `gpu`, wanting its first
/// frame now, picking the surface under the pointer by the project's spatial index.
///
/// # Errors
///
/// If GPU residency or the scene's passes (the level choice, the raster) can't be set up on
/// this GPU, or the spatial index can't be loaded: at startup, never mid-session. The project
/// is closed first.
pub(crate) fn start(mut project: Project, gpu: Arc<Gpu>, mut setup: Setup) -> Result<AppOwner> {
    let ready = GpuResidency::new(gpu, project.store())
        .and_then(|mut residency| {
            // A recorded run with the GPU timed times the level choice's stages too.
            if let Some(record) = setup.record.as_mut().filter(|record| record.gpu_timing) {
                record.lod_timing = residency.enable_timing()?;
            }
            Ok(residency)
        })
        .and_then(|residency| Ok((residency, Picker::load(&mut project)?)));
    match ready {
        Ok((residency, picker)) => {
            let brush = Sculpting::new(&mut project).landing_at_once(setup.land_at_once);
            let owner = Owner::new(project, brush, residency, setup, Instant::now());
            // Opening a project starts framed (a scripted run's path sets its view instead).
            let mut owner = match picker {
                Some(picker) => owner.with_picker(picker).framed(),
                None => owner,
            };
            // The strokes a restore found still landing, before any frame: the first on screen in
            // the first frame.
            owner.resume_stroke();
            Ok(owner)
        }
        Err(error) => {
            let keep = project.has_unsaved_edits();
            match project.close(keep) {
                Ok(()) => Err(error),
                Err(close) => {
                    Err(error.context(format!("and closing the project failed: {close}")))
                }
            }
        }
    }
}

/// How a run went, for the lines printed at its end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Summary {
    /// Frames the render thread finished.
    pub(crate) frames: u64,
    /// The GPU's description.
    pub(crate) adapter: String,
    /// How frames reached the screen.
    pub(crate) presentation: Presentation,
    /// What the GPU held at the end, as the overlay's tiles line shows it.
    pub(crate) tiles: String,
    /// What the last frame read back drew, as the overlay's scene line shows it.
    pub(crate) scene: String,
    /// Where the pen stream came from, as the overlay's pen line shows it.
    pub(crate) pen: String,
    /// A scripted run's phase times ([`frame::PhaseLog::lines`]); empty for an open-ended run.
    pub(crate) phases: Vec<String>,
    /// A recorded run's record lines ([`record`]); empty for any other run.
    pub(crate) records: Vec<String>,
}

impl Summary {
    /// The summary of a window's run that never opened its project: it waited for the session
    /// before to let go of it ([`takeover`]), and was closed first. On `adapter` presenting as
    /// `presentation`, its pen stream as `pen` says.
    pub(crate) fn waited(adapter: String, presentation: Presentation, pen: String) -> Self {
        Self {
            frames: 0,
            adapter,
            presentation,
            tiles: "none: the project never opened".to_owned(),
            scene: "none".to_owned(),
            pen,
            phases: Vec::new(),
            records: Vec::new(),
        }
    }

    /// The summary of `owner`'s run: `adapter` presenting as `presentation`. Take it before
    /// the owner closes.
    pub(crate) fn of(owner: &AppOwner, adapter: String, presentation: Presentation) -> Self {
        let residency = owner.uploads();
        Self {
            frames: owner.finished(),
            adapter,
            presentation,
            tiles: uploads::summary(&residency.stats(), residency.floor_tiles()),
            scene: uploads::scene_summary(residency.scene()),
            pen: owner.pen_status().to_string(),
            phases: owner
                .phase_log()
                .map(frame::PhaseLog::lines)
                .unwrap_or_default(),
            records: owner.record_lines(),
        }
    }
}

/// What becomes of what isn't saved as a window's run ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum End {
    /// It lands, and stays in the recovery file: however a run ends unless the user says otherwise.
    #[default]
    Keep,
    /// It goes: Don't save on the close bar, the one way here.
    Discard,
    /// It lands and is saved with no window, the process finishing unseen
    /// ([`frame::Owner::finish_unseen_unless`]): Save on the close bar while dabs were still
    /// landing, once the recovery file held every dab placed. A failure keeps the recovery file
    /// and says so in a desktop notification ([`notify`]).
    Finish,
}

/// A window's run as it ended: how it went, and its frame loop if it got that far, to close once
/// the window and the event loop are gone, however the run went.
#[derive(Debug)]
pub(crate) struct Ended {
    /// How the run went.
    pub(crate) run: Result<Summary>,
    /// The frame loop, holding the project.
    pub(crate) owner: Option<AppOwner>,
    /// What becomes of what isn't saved.
    pub(crate) end: End,
    /// The takeover socket of a run that ends finishing unseen ([`End::Finish`]), bound before
    /// the window went ([`listen`]); `None` for any other end, or if none could be bound.
    pub(crate) listener: Option<takeover::Listener>,
}

/// A GPU's name and backend, as the overlay and the summary show it.
pub(crate) fn describe_adapter(info: &wgpu::AdapterInfo) -> String {
    format!("{} ({:?})", info.name, info.backend)
}

/// What opening found beyond the project.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum OpenNote {
    /// Its recovery file was restored: it is `path`, written at `when`.
    Restored {
        /// The recovery file, which goes on as the project's.
        path: PathBuf,
        /// When it was last written.
        when: SystemTime,
    },
    /// A recovery file onto an earlier save was found, and not restored.
    EarlierVersion {
        /// What was found.
        candidate: RecoveryCandidate,
    },
    /// Found work went to a copy, saved, and its last strokes, or some of them, couldn't be
    /// finished: the copy holds the rest ([`sculpting::finish_restored`]).
    CopyUnfinished(Unfinished),
}

/// Whether `one` and `other` are one file, however they are spelled: through a symbolic link, with
/// `..` in them, or as two hard links. Paths that can't be followed are no file, so not the same.
fn same_file(one: &Path, other: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let identity = |path| std::fs::metadata(path).map(|file| (file.dev(), file.ino()));
        matches!((identity(one), identity(other)), (Ok(a), Ok(b)) if a == b)
    }
    #[cfg(not(unix))]
    {
        let real = std::fs::canonicalize;
        matches!((real(one), real(other)), (Ok(a), Ok(b)) if a == b)
    }
}

/// Where a copy of `project` goes: beside it as `<stem>-recovered.bcrf`, then `-recovered-2` and so
/// on, whichever name nothing has, a dangling link counting as something, as for
/// [`Project::save_as`].
fn copy_path(project: &Path) -> PathBuf {
    let stem = project.file_stem().unwrap_or_default();
    let named = |suffix: &str| {
        let mut name = stem.to_os_string();
        name.push(suffix);
        name.push(".bcrf");
        project.with_file_name(name)
    };
    let free = |path: &PathBuf| std::fs::symlink_metadata(path).is_err();
    let first = named("-recovered");
    if free(&first) {
        return first;
    }
    let mut numbered = (2_u64..).map(|number| named(&format!("-recovered-{number}")));
    // Every number taken: the first name then, which `save_as` refuses.
    numbered.find(free).unwrap_or(first)
}

/// What a reopen came to.
#[derive(Debug)]
pub(crate) struct Reopened {
    /// The project now open.
    project: Project,
    /// A recovery file set aside, until a stroke or a save.
    kept: Option<PathBuf>,
    /// The save that made a copy.
    copied: Option<SaveOutcome>,
    /// Why a copy couldn't be made, the project then open as before and `note` asking again.
    failed: Option<anyhow::Error>,
    /// What to say about the project, a copy of found work whose last stroke couldn't be finished
    /// included ([`OpenNote::CopyUnfinished`]).
    note: Option<OpenNote>,
}

/// A project checked and ready to open, opened only once the GPU (and the window) are.
///
/// Opening a project makes a recovery file, so a launch that fails before the project opens
/// leaves none behind, and one that fails after closes it.
#[derive(Debug, Clone)]
pub(crate) struct ProjectToOpen {
    /// The project file: absolute, and outside the repository.
    path: PathBuf,
    /// How to open it.
    config: ProjectConfig,
}

/// `project`, its dab journal told the layout of the rows the brush journals.
///
/// The layout is [`stroke::DAB_FORMAT`]. Every project the app opens or restores is passed
/// through here, so no stroke's rows go unlabelled (format 0, which a restore refuses).
fn journalling(mut project: Project) -> Project {
    project.set_dab_format(stroke::DAB_FORMAT);
    project
}

impl ProjectToOpen {
    /// The project `options` name, with a display layer under `options.level` and its recovery
    /// file in the app's recovery directory.
    ///
    /// # Errors
    ///
    /// If the path is refused (missing, or inside the repository) or there is no recovery
    /// directory.
    fn new(options: &Options) -> Result<Self> {
        let path = paths::project(&options.project)?;
        let recovery_dir = default_recovery_dir()
            .ok_or_else(|| anyhow!("neither XDG_STATE_HOME nor HOME is an absolute path"))?;
        let config = ProjectConfig {
            store: StoreConfig::new(options.budget_bytes, SITE).with_display(options.level),
            recovery_dir,
        };
        Ok(Self { path, config })
    }

    /// Opens it.
    ///
    /// # Errors
    ///
    /// If the project doesn't open (it leaves no recovery file then).
    pub(crate) fn open(self) -> Result<Project> {
        let opened = Project::open(&self.path, self.config)
            .with_context(|| format!("opening {}", self.path.display()));
        opened.map(journalling)
    }

    /// The project file.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Opens it as [`ProjectToOpen::open_as`] does, if nobody holds it: `None` while it is locked
    /// ([`takeover::is_locked`]), or the open finds it so. The waiting window's look, every
    /// [`takeover::LOCK_POLL`].
    ///
    /// # Errors
    ///
    /// As [`ProjectToOpen::open_as`], but for the project being held.
    pub(crate) fn open_when_free(
        &self,
        options: &Options,
    ) -> Result<Option<(Project, Option<OpenNote>)>> {
        if takeover::is_locked(&self.path) {
            return Ok(None);
        }
        match self.clone().open_as(options) {
            Ok(opened) => Ok(Some(opened)),
            Err(error) if held_elsewhere(&error) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Opens it as the run in `options` should: bringing back what a crash left, or not.
    ///
    /// # Errors
    ///
    /// As [`ProjectToOpen::open`].
    pub(crate) fn open_as(self, options: &Options) -> Result<(Project, Option<OpenNote>)> {
        if options.restores() {
            self.open_restoring()
        } else {
            Ok((self.open()?, None))
        }
    }

    /// Opens it with what the last run left: its restorable recovery file if it has one, and
    /// otherwise as ever, with a note if there's work on an earlier save.
    ///
    /// # Errors
    ///
    /// As [`ProjectToOpen::open`]. Recovery never fails an open.
    pub(crate) fn open_restoring(self) -> Result<(Project, Option<OpenNote>)> {
        let found = find_recoveries(&self.config.recovery_dir);
        self.open_with(found)
    }

    /// [`ProjectToOpen::open_restoring`], with `found` the listing of recovery files. A listing
    /// that failed, or a restore that does, is said on stderr and the project opens as ever: the
    /// user's project must open, and the recovery file is kept for another try. Files of this
    /// project holding nothing go first. No other file is ever deleted here or by what follows: the
    /// project answers for its own alone, and any other comes back as a note at most.
    ///
    /// # Errors
    ///
    /// As [`ProjectToOpen::open`].
    fn open_with(
        self,
        found: Result<Vec<RecoveryCandidate>, ProjectError>,
    ) -> Result<(Project, Option<OpenNote>)> {
        let found = found.unwrap_or_else(|error| {
            let why = anyhow::Error::new(error);
            saving::log(&format!("brushcraft: looking for recovery files: {why:#}"));
            Vec::new()
        });
        self.sweep_empty(&found);
        let ours = found.into_iter().filter(|found| self.holds_work_of(found));
        let ours: Vec<RecoveryCandidate> = ours.collect();
        let has = |status: CandidateStatus| {
            let mut candidates = ours.iter();
            candidates.find(|candidate| candidate.status == status)
        };
        if let Some(candidate) = has(CandidateStatus::Restorable) {
            match Project::restore(candidate, self.config.clone()).map(journalling) {
                // A save by another instance came between the listing and the restore: the file is
                // on an earlier save now, and is that note's to offer.
                Ok(project) if project.path().is_none() => {
                    if let Err(error) = project.close(true) {
                        let why = anyhow::Error::new(error);
                        saving::log(&format!("brushcraft: closing a restored file: {why:#}"));
                    }
                    let candidate = RecoveryCandidate {
                        status: CandidateStatus::RestorableOnEarlierSave,
                        ..candidate.clone()
                    };
                    let note = OpenNote::EarlierVersion { candidate };
                    return Ok((self.open()?, Some(note)));
                }
                Ok(project) => {
                    let note = OpenNote::Restored {
                        path: candidate.path.clone(),
                        when: candidate.modified,
                    };
                    return Ok((project, Some(note)));
                }
                Err(error) => {
                    let (path, why) = (candidate.path.display(), anyhow::Error::new(error));
                    saving::log(&format!("brushcraft: restoring {path}: {why:#}"));
                }
            }
        }
        let earlier = has(CandidateStatus::RestorableOnEarlierSave).cloned();
        let note = earlier.map(|candidate| OpenNote::EarlierVersion { candidate });
        Ok((self.open()?, note))
    }

    /// Opens the project `reopen` asks for, the one before it having closed.
    ///
    /// A copy that can't be made leaves everything as it was: the recovery file is kept, the
    /// project opens as ever with the note asking again, and [`Reopened::failed`] says why.
    ///
    /// # Errors
    ///
    /// As [`ProjectToOpen::open`]. A copy failing isn't an error.
    pub(crate) fn reopen(&self, reopen: Reopen) -> Result<Reopened> {
        let (project, kept, copied, failed, note) = match reopen {
            Reopen::LastSave { kept } => (self.clone().open()?, Some(kept), None, None, None),
            Reopen::Copy { candidate } => match self.open_copy(&candidate) {
                Ok((project, saved, last)) => {
                    let note = match last {
                        LastStroke::Whole => None,
                        LastStroke::Unfinished(unfinished) => {
                            Some(OpenNote::CopyUnfinished(unfinished))
                        }
                    };
                    (project, None, Some(saved), None, note)
                }
                Err(error) => {
                    let note = OpenNote::EarlierVersion { candidate };
                    (self.clone().open()?, None, None, Some(error), Some(note))
                }
            },
        };
        Ok(Reopened {
            project,
            kept,
            copied,
            failed,
            note,
        })
    }

    /// Restores `candidate` and saves it beside the project, which goes unwritten: the copy is
    /// the project from then on, and its recovery file gives way to one of the copy's. A stroke
    /// the work was still landing lands first, whole, and every stroke begun over it after it
    /// ([`sculpting::finish_restored`]), so the copy holds every dab of them; those that can't be
    /// finished leave the restored tiles, and the [`LastStroke`] returned says so. On an error the
    /// restored project closes again, keeping the recovery file: as it was found if the landing
    /// failed ([`Project::close_untouched`]), so a retry finds the same strokes to land.
    ///
    /// # Errors
    ///
    /// If it can't be restored, its last strokes landed, or the copy saved.
    fn open_copy(
        &self,
        candidate: &RecoveryCandidate,
    ) -> Result<(Project, SaveOutcome, LastStroke)> {
        let restoring = Project::restore(candidate, self.config.clone()).map(journalling);
        let mut project = restoring.context("restoring the work found")?;
        let last = match sculpting::finish_restored(&mut project) {
            Ok(last) => last,
            Err(error) => {
                // As found, for a retry: a close would flush the stroke the failure ended, its
                // dabs not landed counted landed, and the partial landing with it.
                project.close_untouched();
                return Err(error.context("finishing the last stroke of the work found"));
            }
        };
        let path = copy_path(&self.path);
        match project.save_as(&path) {
            Ok(saved) => Ok((project, saved, last)),
            Err(error) => {
                let failed = anyhow::Error::new(error);
                let failed = failed.context(format!("saving {}", path.display()));
                said_too(Err(failed), project.close(true).map_err(Into::into))
            }
        }
    }

    /// Whether `candidate` has work of this project: it has edits, and the file it extends is the
    /// one being opened, whichever way either path spells it. A copy of the project is another
    /// file, and its project id and save points say nothing of that, so they aren't asked. A
    /// candidate with no edits would bring back nothing to tell the user of.
    fn holds_work_of(&self, candidate: &RecoveryCandidate) -> bool {
        candidate.last_edit.is_some() && self.extended_by(candidate)
    }

    /// Whether `candidate` was made on the project being opened.
    fn extended_by(&self, candidate: &RecoveryCandidate) -> bool {
        let extends = candidate.base_path.as_deref();
        extends.is_some_and(|base| same_file(base, &self.path))
    }

    /// Removes this project's recovery files in `found` that hold no edits: a session that died
    /// having drawn nothing leaves one, and nothing else ever would. None of them is in use, as a
    /// listing skips those, and only one on the last save is sure to hold nothing to go back to. A
    /// file that can't be removed is said on stderr and tried at the next open.
    fn sweep_empty(&self, found: &[RecoveryCandidate]) {
        let empty = |candidate: &&RecoveryCandidate| {
            candidate.status == CandidateStatus::Restorable
                && candidate.last_edit.is_none()
                && self.extended_by(candidate)
        };
        let removing = found.iter().filter(empty);
        for candidate in removing {
            if let Err(error) = std::fs::remove_file(&candidate.path) {
                let path = candidate.path.display();
                saving::log(&format!("brushcraft: removing {path}: {error}"));
            }
        }
    }
}

/// Whether `error`, of opening a project, says another process holds it: its project file or
/// its recovery file is locked. A finisher does that until it has saved, or stopped
/// ([`takeover`]).
pub(crate) fn held_elsewhere(error: &anyhow::Error) -> bool {
    let mut causes = error.chain();
    causes.any(|cause| {
        let file = matches!(cause.downcast_ref(), Some(store::FileError::Locked));
        let project = matches!(
            cause.downcast_ref(),
            Some(
                ProjectError::Store(store::FileError::Locked)
                    | ProjectError::NotRestorable(CandidateStatus::ProjectInUse)
            )
        );
        file || project
    })
}

/// Swaps `old`'s project for the one `reopen` asks for on the same `gpu`, as `setup` says.
///
/// The old one closes first, for its file lock. The render thread must have settled
/// ([`RenderThread::settle`]), so none of the old loop's frames reach the new one.
///
/// # Errors
///
/// If the old project doesn't close, or the new one doesn't open or start. A copy failing isn't
/// an error: the project goes on as before, and the title says so.
pub(crate) fn swap(
    old: AppOwner,
    project: &ProjectToOpen,
    reopen: Reopen,
    gpu: Arc<Gpu>,
    setup: Setup,
) -> Result<AppOwner> {
    let carried = old.close_for_reopen()?;
    let reopened = project.reopen(reopen)?;
    let mut owner = start(reopened.project, gpu, setup)?.go_on_from(carried);
    if let Some(kept) = reopened.kept {
        owner = owner.keeping_recovery(kept);
    }
    if let Some(saved) = &reopened.copied {
        owner.copied(saved);
    }
    if let Some(error) = &reopened.failed {
        owner.copy_failed(error);
    }
    if let Some(note) = &reopened.note {
        owner.note(note, Instant::now());
    }
    Ok(owner)
}

/// Runs the app in a window until it closes (or has drawn a scripted run's frames).
///
/// A run that restores (an interactive one) clears its way first ([`takeover::make_way`]): a
/// finisher holding the project is asked to stop, and waited for, before any window; one that
/// doesn't let go has the window wait for it. A scripted or measured run takes nothing over. A
/// run that ends finishing unseen listens for the next instance's takeover in turn.
///
/// # Errors
///
/// If the event loop or the window fails, or the frame loop does.
fn run_window(options: Options, project: ProjectToOpen) -> Result<Summary> {
    let sockets = SocketDir::from_env();
    let way = if options.restores() {
        takeover::make_way(project.path(), sockets.as_ref(), Patience::DEFAULT)
    } else {
        Way::Clear
    };
    let (done, outcome) = mpsc::channel();
    let app = WindowApp::new(options, project, (way, sockets), done);
    let ran = EventLoop::new()
        .context("starting the event loop")?
        .run_app(app)
        .context("running the event loop");
    let Ok(ended) = outcome.try_recv() else {
        ran?;
        bail!("the event loop ended without closing the project");
    };
    let closing = (ended.owner, ended.end);
    // Bound as the window went: openers can ask from then on.
    let listener = ended.listener;
    let ends = Ends {
        close: AppOwner::close,
        discard: AppOwner::discard,
        finish: move |owner: AppOwner| finish_heard(owner, listener, desktop_notification, || {}),
    };
    settled(ended.run, ran, closing, ends)
}

/// The finisher's ears: none here, as there is no takeover socket yet.
#[cfg(not(target_os = "linux"))]
pub(crate) fn listen(
    path: Option<&Path>,
    sockets: Option<&SocketDir>,
) -> Option<takeover::Listener> {
    let _no_socket = (path, sockets);
    None
}

/// The finisher's ears: a takeover socket for the project file at `path` in `sockets`.
///
/// `None` if there is none to listen on, said on stderr. Bound as the window goes, before the
/// landing ([`crate::window`]), so an opener never finds a finisher that can't hear it.
#[cfg(target_os = "linux")]
pub(crate) fn listen(
    path: Option<&Path>,
    sockets: Option<&SocketDir>,
) -> Option<takeover::Listener> {
    let (path, sockets) = (path?, sockets?);
    let bound = takeover::FileIdentity::of(path)
        .map_err(anyhow::Error::new)
        .and_then(|file| takeover::Listener::bind(sockets, file).map_err(anyhow::Error::new));
    match bound {
        Ok(listener) => Some(listener),
        Err(error) => {
            let path = path.display();
            saving::log(&format!("brushcraft: no takeover for {path}: {error:#}"));
            None
        }
    }
}

/// Finishes `owner` unseen ([`Owner::finish_unseen_unless`]), stopping once `listener` hears it
/// asked to; failures are said through `notify`.
///
/// Then it answers everyone who asked, the project closed by then, its locks free
/// ([`takeover::Listener::answer`]). A stop that couldn't make its flush durable is said on
/// stderr: the recovery file holds its last durable save point, which the opener restores. With
/// no listener (no socket could be bound) it finishes all the same: an opener then waits.
///
/// `look` is called at each of the finisher's looks for a takeover, before each batch: nothing
/// for the app, which passes a no-op; a test's progress.
///
/// # Errors
///
/// As [`Owner::finish_unseen_unless`]. A takeover is no failure.
fn finish_heard<B: Brush, U: Uploads>(
    owner: Owner<B, U>,
    mut listener: Option<takeover::Listener>,
    notify: impl FnOnce(&str, &str),
    mut look: impl FnMut(),
) -> Result<()> {
    let asked = || {
        look();
        listener
            .as_mut()
            .is_some_and(takeover::Listener::stop_asked)
    };
    let finished = owner.finish_unseen_unless(notify, asked);
    if let Some(listener) = listener {
        listener.answer();
    }
    match finished? {
        Finished::Done | Finished::Stopped { flushed: true } => {}
        Finished::Stopped { flushed: false } => saving::log(
            "brushcraft: stopped for another window, but crash protection couldn't keep up: the \
             most recent work may not have been kept",
        ),
    }
    Ok(())
}

/// The ways a window's frame loop can close, one for each [`End`].
struct Ends<C, D, F> {
    /// [`End::Keep`]: what it holds lands, and stays in the recovery file.
    close: C,
    /// [`End::Discard`]: what isn't saved goes.
    discard: D,
    /// [`End::Finish`]: it lands and is saved, unseen.
    finish: F,
}

/// How a window's run ended, once its owner has closed, whatever `run` and the event loop's `ran`
/// say: through the one of `ends` its [`End`] says.
///
/// So what it holds lands and the project closes after any failure, unless the user said to drop
/// it. The first error is the one returned, with those after it as its context.
///
/// # Errors
///
/// Any of the three.
fn settled<O>(
    run: Result<Summary>,
    ran: Result<()>,
    (owner, end): (Option<O>, End),
    ends: Ends<
        impl FnOnce(O) -> Result<()>,
        impl FnOnce(O) -> Result<()>,
        impl FnOnce(O) -> Result<()>,
    >,
) -> Result<Summary> {
    let closed = owner.map_or(Ok(()), |owner| match end {
        End::Keep => (ends.close)(owner),
        End::Discard => (ends.discard)(owner),
        End::Finish => (ends.finish)(owner),
    });
    said_too(said_too(run, ran), closed)
}

/// Shows the finisher's word of a failed save as a desktop notification ([`notify::send`]).
///
/// `summary` is its title, `body` its text. With no bus, or none that answers, it is said in the
/// log alone, as the run's error is anyway.
fn desktop_notification(summary: &str, body: &str) {
    if let Err(error) = notify::send(summary, body) {
        let error = anyhow::Error::new(error);
        saving::log(&format!("brushcraft: notifying \"{summary}\": {error:#}"));
    }
}

/// `first`, or `later`'s error if it was fine; if both failed, the first error with the later as
/// its context, so neither goes unsaid.
///
/// # Errors
///
/// Either's.
pub(crate) fn said_too<T>(first: Result<T>, later: Result<()>) -> Result<T> {
    match (first, later) {
        (Ok(value), Ok(())) => Ok(value),
        (Ok(_), Err(error)) | (Err(error), Ok(())) => Err(error),
        (Err(error), Err(cause)) => Err(error.context(format!("and then: {cause:#}"))),
    }
}

/// Runs the app offscreen for `frames` frames, then closes the project.
///
/// The GPU, the target and the render thread come first, the project last. With
/// `--screenshot`, a run that went well writes the last frame it drew once the render thread has
/// stopped.
///
/// # Errors
///
/// If the GPU or the target can't be opened, the project doesn't open, a frame fails, the
/// screenshot can't be written, or the project doesn't close.
fn run_offscreen(options: &Options, project: ProjectToOpen) -> Result<Summary> {
    let gpu = Arc::new(Gpu::open(&options.adapter).context("opening the GPU")?);
    let adapter = describe_adapter(gpu.adapter_info());
    let target = Target::Offscreen(Offscreen::new(&gpu, options.size)?);
    let timing = options.times_gpu();
    let mut render = RenderThread::spawn(Arc::clone(&gpu), target, Hooks::none(), timing)?;
    let opening = Instant::now();
    let (project, note) = project.open_as(options)?;
    if let Some(OpenNote::Restored { path, .. }) = &note {
        writeln!(std::io::stdout(), "restored: {}", path.display())?;
    }
    let presentation = render.presentation();
    let setup = Setup {
        size: Some(options.size),
        interval: window::DEFAULT_INTERVAL,
        presentation,
        blend: render.blend(),
        adapter: adapter.clone(),
        frames: options.frames(),
        script: options.script(),
        record: options.record_setup(render.timing(), opening),
        show_bar: options.show_bar,
        land_at_once: options.land_at_once,
    };
    let mut owner = start(project, Arc::clone(&gpu), setup)?;
    if let Some(note) = &note {
        owner.note(note, Instant::now());
    }
    let ran = drive_offscreen(&mut owner, &mut render);
    let stopped = render.stop().and_then(|stopped| {
        if ran.is_ok()
            && let Some(path) = &options.screenshot
            && let Target::Offscreen(offscreen) = &stopped.target
        {
            screenshot::save(offscreen, &gpu, path)?;
        }
        owner.last_gpu_times(stopped.gpu);
        Ok(())
    });
    let summary = Summary::of(&owner, adapter, presentation);
    let closed = owner.close();
    ran.and(stopped).and(closed)?;
    Ok(summary)
}

/// Runs the frame loop with no event loop until the scripted frames are done.
///
/// Where a window would wait for events it waits for the next frame precisely ([`pace`]), and
/// for the upkeep by a plain sleep; it waits on the render thread directly (which only encodes
/// and submits), but no later than a scripted pen's next sample ([`Owner::pen_due`]), as a
/// window's loop wakes for the pen. It never waits on the GPU: while the GPU is too far behind
/// for the next frame it polls the device every [`frame::GPU_POLL`], running the brush's work
/// between frames or the store's jobs meanwhile. Wherever it would wait, a brush stroke's work
/// between frames comes first ([`Owner::between_frames`]).
///
/// # Errors
///
/// If a frame, the upkeep, the brush, the store's jobs or the render thread fails, or the device
/// is lost.
fn drive_offscreen<B: Brush>(
    owner: &mut Owner<B, GpuResidency>,
    render: &mut RenderThread,
) -> Result<()> {
    let mut pacer = Pacer::default();
    let mut pen = NoPen;
    while !owner.done() {
        let now = Instant::now();
        match owner.next(now) {
            Next::Frame { deadline } => owner.frame(now, deadline, |frame| render.send(frame))?,
            Next::Render if owner.between_frames(now, &mut pen)? => {
                let finished = render.finished()?;
                for presented in finished {
                    owner.shown(presented);
                }
            }
            Next::Render => {
                let presented = match owner.pen_due() {
                    Some(due) => render.wait_until(due)?,
                    None => Some(render.wait()?),
                };
                if let Some(presented) = presented {
                    owner.shown(presented);
                }
            }
            Next::Gpu => match owner.wait_for_gpu(now, &mut pen, || render.gpu_finished())? {
                GpuWait::Ready | GpuWait::Worked => {}
                GpuWait::Idle => std::thread::sleep(frame::GPU_POLL),
            },
            Next::Wait { .. } if owner.between_frames(now, &mut pen)? => {}
            Next::Wait { until } => drop(pacer.wait_until(&mut SystemTimer, until)),
            Next::Idle { upkeep } => {
                std::thread::sleep(upkeep.saturating_duration_since(now));
                owner.upkeep(Instant::now())?;
            }
        }
    }
    Ok(())
}

/// The exit status when no GPU matches `--adapter`: `EX_UNAVAILABLE`, so a caller (the
/// performance suite) can tell a machine with no GPU from a run that failed.
const NO_ADAPTER: u8 = 69;

/// Runs the app ([`run`]); on an error, prints it and exits with a failure, [`NO_ADAPTER`] if
/// no GPU matched.
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // Nothing more to do if stderr is gone.
            drop(writeln!(std::io::stderr(), "Error: {error:?}"));
            let no_adapter = error
                .chain()
                .any(|cause| matches!(cause.downcast_ref(), Some(GpuError::NoAdapter { .. })));
            if no_adapter {
                ExitCode::from(NO_ADAPTER)
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

/// Parses the command line, checks the project, runs, writes a recorded run's record, and
/// prints a line saying how it went.
///
/// # Errors
///
/// If the arguments don't parse, the project doesn't open, the run fails, or the record can't
/// be written.
fn run() -> Result<()> {
    let options = Options::parse(std::env::args_os().skip(1))?;
    let project = ProjectToOpen::new(&options)?;
    let summary = if options.mode.offscreen {
        run_offscreen(&options, project)?
    } else {
        run_window(options.clone(), project)?
    };
    if let Some(path) = &options.record {
        let mut text = summary.records.join("\n");
        text.push('\n');
        std::fs::write(path, text)
            .with_context(|| format!("writing the record to {}", path.display()))?;
    }
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "brushcraft: {} frames on {} ({}); {} closed",
        summary.frames,
        summary.adapter,
        summary.presentation,
        options.project.display()
    )?;
    writeln!(out, "tiles: {}", summary.tiles)?;
    writeln!(out, "scene: {}", summary.scene)?;
    writeln!(out, "pen: {}", summary.pen)?;
    for line in &summary.phases {
        writeln!(out, "{line}")?;
    }
    Ok(())
}

#[cfg(test)]
#[expect(clippy::missing_panics_doc, reason = "tests panic to fail")]
mod tests {
    use std::ffi::OsString;

    use anyhow::{Result, anyhow};
    use geom::{FaceId, Level, TileKey, Vec3, cube_sphere};
    use render::surface::Presentation;

    use super::*;
    use crate::test_dir::TestDir;

    /// The finest level the test projects keep.
    const FINEST: u8 = 3;

    /// Opening a project at `path`, its recovery files in `dir`'s `recovery`.
    fn to_open(dir: &TestDir, path: &Path) -> ProjectToOpen {
        ProjectToOpen {
            path: path.to_owned(),
            config: ProjectConfig {
                store: StoreConfig::new(512 << 20, SITE)
                    .with_display(Level::new(FINEST).expect("a level")),
                recovery_dir: dir.path().join("recovery"),
            },
        }
    }

    /// A saved project called `name` in `dir`, with no edits.
    fn saved(dir: &TestDir, name: &str) -> ProjectToOpen {
        let opening = to_open(dir, &dir.path().join(name));
        let mesh = cube_sphere(1).expect("a cube sphere");
        let mut project = Project::new(mesh, opening.config.clone()).expect("a new project");
        drop(project.save_as(&opening.path).expect("saved"));
        project.close(false).expect("closed");
        opening
    }

    /// The tile the tests edit.
    fn edited_tile() -> TileKey {
        let level = Level::new(FINEST).expect("a level");
        TileKey::displacement(FaceId::new(0), level, 0, 0).expect("a tile")
    }

    /// The surface of the tile the tests edit, in `project`.
    fn surface(project: &mut Project) -> Vec<Vec3> {
        let tile = project.store().evaluate(edited_tile());
        tile.expect("evaluated").to_vec()
    }

    /// Makes one edit of `project`, as a stroke does.
    fn edit(project: &mut Project) {
        edit_by(project, 0.01);
    }

    /// Makes one edit of `project` as a stroke does, moving a vertex by `lift`.
    fn edit_by(project: &mut Project, lift: f32) {
        project.begin_stroke_and_wait().expect("begun");
        let edited = project.store().edit_tile(edited_tile(), |tile| {
            tile.set(1, 1, Vec3::new(0.0, 0.0, lift))
        });
        edited.expect("the tile").expect("edited");
        project.store().close_epoch().expect("closed");
        project.end_unrecorded_stroke().expect("ended");
    }

    /// Opens `project` plainly, edits it and ends with its recovery file left, as a crash does:
    /// that file's path.
    fn left_work(project: &ProjectToOpen) -> PathBuf {
        let mut opened = project.clone().open().expect("opened");
        edit(&mut opened);
        let path = opened.recovery_path().expect("protected").to_owned();
        opened.close(true).expect("closed, the file kept");
        path
    }

    /// `project`'s recovery files as the app lists them.
    fn listed(project: &ProjectToOpen) -> Vec<RecoveryCandidate> {
        find_recoveries(&project.config.recovery_dir).expect("listed")
    }

    /// The recovery files left by `project`, in order.
    fn left(project: &ProjectToOpen) -> Vec<PathBuf> {
        let files = listed(project).into_iter().map(|found| found.path);
        let mut paths: Vec<PathBuf> = files.collect();
        paths.sort();
        paths
    }

    /// Closes `project`, keeping its recovery file if it has edits, as a run's end does.
    fn close(project: Project) {
        let keep = project.has_unsaved_edits();
        project.close(keep).expect("closed");
    }

    /// The dab formats of the batches the recovery file `path` holds, read once closed.
    fn dab_formats(path: &Path) -> Vec<u32> {
        let file = store::ProjectFile::open(path).expect("the recovery file opens");
        let formats = file
            .batches()
            .map(|batch| batch.expect("a batch").dab_format());
        formats.collect()
    }

    /// Journals a dab of a stroke begun on `project`, and closes it keeping its recovery file:
    /// returns the batches' dab formats.
    fn journalled_formats(mut project: Project) -> Vec<u32> {
        project.begin_stroke_and_wait().expect("begun");
        project
            .journal_placed(&[[0; store::DAB_BYTES]])
            .expect("journalled");
        let recovery = project.recovery_path().expect("a recovery file").to_owned();
        project.close(true).expect("closed");
        dab_formats(&recovery)
    }

    #[test]
    fn every_project_the_app_opens_journals_the_brush_s_dab_format() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let opened = opening.clone().open().expect("opened");
        assert_eq!(
            journalled_formats(opened),
            vec![stroke::DAB_FORMAT],
            "opened"
        );
        left_work(&opening);
        let (restored, note) = opening.open_restoring().expect("opened");
        assert!(matches!(note, Some(OpenNote::Restored { .. })), "{note:?}");
        assert_eq!(
            journalled_formats(restored),
            vec![stroke::DAB_FORMAT],
            "restored"
        );
    }

    #[test]
    fn a_restorable_recovery_file_is_restored() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_work(&opening);
        let (project, note) = opening.clone().open_restoring().expect("opened");
        assert!(project.has_unsaved_edits(), "the work is back");
        assert_eq!(project.path(), Some(opening.path.as_path()), "saves here");
        assert_eq!(project.recovery_path(), Some(file.as_path()), "goes on");
        let Some(OpenNote::Restored { path, .. }) = note else {
            panic!("the note says so: {note:?}");
        };
        assert_eq!(path, file);
        close(project);
        assert_eq!(left(&opening), vec![file], "kept while it's unsaved");
    }

    #[test]
    fn the_newest_of_two_is_the_one_restored() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let older = left_work(&opening);
        let newer = left_work(&opening);
        let (project, note) = opening.clone().open_restoring().expect("opened");
        assert_eq!(project.recovery_path(), Some(newer.as_path()));
        assert!(matches!(note, Some(OpenNote::Restored { path, .. }) if path == newer));
        close(project);
        assert!(left(&opening).contains(&older), "the other is left");
    }

    #[test]
    fn a_recovery_file_of_another_project_is_left_alone() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let other = saved(&dir, "second-sculpt.bcrf");
        let theirs = left_work(&other);
        let (project, note) = opening.clone().open_restoring().expect("opened");
        assert_eq!(note, None, "nothing of this project");
        assert!(!project.has_unsaved_edits());
        close(project);
        assert_eq!(left(&opening), vec![theirs], "as it was");
    }

    #[test]
    fn a_copy_of_the_project_is_another_project() {
        // The same project id and save points as the file the work extends: only the path says.
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let copied = to_open(&dir, &dir.path().join("copy.bcrf"));
        std::fs::copy(&opening.path, &copied.path).expect("copied");
        let file = left_work(&opening);
        let (project, note) = copied.clone().open_restoring().expect("opened");
        assert_eq!(note, None, "that work is on the original");
        assert_eq!(project.path(), Some(copied.path.as_path()));
        assert!(!project.has_unsaved_edits());
        close(project);
        assert_eq!(left(&opening), vec![file], "and still there for it");
    }

    #[cfg(unix)]
    #[test]
    fn work_is_found_whichever_way_the_project_is_spelled() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let linked = dir.path().join("linked.bcrf");
        std::os::unix::fs::symlink(&opening.path, &linked).expect("a symbolic link");
        let hard = dir.path().join("hard.bcrf");
        std::fs::hard_link(&opening.path, &hard).expect("a hard link");
        let inner = dir.path().join("inner");
        std::fs::create_dir_all(&inner).expect("a directory");
        let dotted = inner.join("..").join("first-sculpt.bcrf");

        for path in [linked.clone(), hard, dotted] {
            // Made under the real name, opened under this one.
            let file = left_work(&opening);
            let (project, note) = to_open(&dir, &path).open_restoring().expect("opened");
            assert!(project.has_unsaved_edits(), "by {}", path.display());
            assert!(matches!(note, Some(OpenNote::Restored { .. })));
            project.close(false).expect("closed, the file with it");
            assert!(!file.exists(), "that was the one");
        }

        // Made under a link, opened under the real name.
        left_work(&to_open(&dir, &linked));
        let (project, note) = opening.open_restoring().expect("opened");
        assert!(matches!(note, Some(OpenNote::Restored { .. })), "{note:?}");
        project.close(false).expect("closed");
    }

    #[test]
    fn no_recovery_file_opens_as_ever() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let (project, note) = opening.open_restoring().expect("opened");
        assert_eq!(note, None);
        assert!(!project.has_unsaved_edits());
        project.close(false).expect("closed");
    }

    #[test]
    fn a_recovery_file_with_no_edits_brings_nothing_back() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let empty = opening.clone().open().expect("opened");
        let file = empty.recovery_path().expect("protected").to_owned();
        empty.close(true).expect("closed, as a crash leaves it");
        let (project, note) = opening.open_restoring().expect("opened");
        assert_eq!(note, None, "\"Your unsaved work is back\" would be untrue");
        assert_ne!(project.recovery_path(), Some(file.as_path()));
        project.close(false).expect("closed");
    }

    /// Leaves work on `opening`'s current save, then saves the project past it: that file.
    fn left_on_an_earlier_save(opening: &ProjectToOpen) -> PathBuf {
        let file = left_work(opening);
        let mut later = opening.clone().open().expect("opened");
        edit(&mut later);
        drop(later.save().expect("saved"));
        later.close(false).expect("closed");
        file
    }

    #[test]
    fn a_recovery_file_on_an_earlier_save_opens_the_project_with_a_note() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_on_an_earlier_save(&opening);
        let (project, note) = opening.clone().open_restoring().expect("opened");
        assert!(!project.has_unsaved_edits(), "not restored by itself");
        assert_eq!(project.path(), Some(opening.path.as_path()));
        let Some(OpenNote::EarlierVersion { candidate }) = note else {
            panic!("the note asks: {note:?}");
        };
        assert_eq!(candidate.path, file);
        project.close(false).expect("closed");
        assert_eq!(left(&opening), vec![file], "kept for the user's answer");
    }

    #[test]
    fn a_restorable_file_goes_before_one_on_an_earlier_save() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        left_on_an_earlier_save(&opening);
        let latest = left_work(&opening);
        let (project, note) = opening.open_restoring().expect("opened");
        assert!(matches!(note, Some(OpenNote::Restored { path, .. }) if path == latest));
        close(project);
    }

    #[test]
    fn one_that_cannot_be_restored_is_left_alone_with_no_note() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_work(&opening);
        let real = listed(&opening).pop().expect("listed");
        let statuses = [
            CandidateStatus::ProjectMissing,
            CandidateStatus::SavePointMissing,
            CandidateStatus::ProjectInUse,
            CandidateStatus::Damaged,
            CandidateStatus::NeverSaved,
        ];
        for status in statuses {
            let candidate = RecoveryCandidate {
                status,
                ..real.clone()
            };
            let found = Ok(vec![candidate]);
            let (project, note) = opening.clone().open_with(found).expect("opened");
            assert_eq!(note, None, "{status:?}");
            assert!(!project.has_unsaved_edits(), "{status:?}");
            project.close(false).expect("closed");
            assert_eq!(left(&opening), vec![file.clone()], "{status:?}");
        }
    }

    #[test]
    fn a_project_replaced_at_its_path_keeps_the_file_and_shows_nothing() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_work(&opening);
        std::fs::remove_file(&opening.path).expect("removed");
        saved(&dir, "first-sculpt.bcrf");
        let (project, note) = opening.clone().open_restoring().expect("opened");
        assert_eq!(note, None);
        assert!(!project.has_unsaved_edits());
        project.close(false).expect("closed");
        assert_eq!(left(&opening), vec![file]);
    }

    #[test]
    fn a_failing_look_for_recovery_files_opens_the_project_all_the_same() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_work(&opening);
        let failed = Err(ProjectError::Io(std::io::Error::other("no listing")));
        let (project, note) = opening.clone().open_with(failed).expect("opened");
        assert_eq!(note, None);
        project.close(false).expect("closed");
        assert_eq!(left(&opening), vec![file], "kept for the next open");
    }

    #[test]
    fn a_failing_restore_opens_the_project_all_the_same_and_keeps_the_file() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_work(&opening);
        let real = listed(&opening).pop().expect("listed");
        // A listing gone stale: the save point it names isn't the file's.
        let stale = RecoveryCandidate { base: None, ..real };
        let (project, note) = opening.clone().open_with(Ok(vec![stale])).expect("opened");
        assert_eq!(note, None, "nothing was restored");
        assert!(!project.has_unsaved_edits(), "opened as ever");
        assert_ne!(project.recovery_path(), Some(file.as_path()));
        project.close(false).expect("closed");
        assert_eq!(left(&opening), vec![file], "kept");
    }

    /// The options of `args` on `project`.
    fn options(project: &ProjectToOpen, args: &[&str]) -> Options {
        let args = args.iter().map(OsString::from);
        let path = OsString::from(project.path.as_os_str());
        Options::parse(std::iter::once(path).chain(args)).expect("parsed")
    }

    #[test]
    fn scripted_and_offscreen_runs_never_restore_unless_asked() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_work(&opening);
        let measured: [&[&str]; 4] = [
            &["--frames", "3"],
            &["--script"],
            &["--offscreen", "--frames", "3"],
            &["--offscreen", "--script"],
        ];
        for args in measured {
            let run = options(&opening, args);
            let (project, note) = opening.clone().open_as(&run).expect("opened");
            assert_eq!(note, None, "{args:?}");
            assert!(!project.has_unsaved_edits(), "{args:?}");
            project.close(false).expect("closed");
            assert_eq!(left(&opening), vec![file.clone()], "{args:?}");
        }
        let asked: [&[&str]; 3] = [
            &[],
            &["--offscreen", "--frames", "3", "--restore"],
            &["--offscreen", "--script", "--restore"],
        ];
        for args in asked {
            let run = options(&opening, args);
            let (project, note) = opening.clone().open_as(&run).expect("opened");
            assert!(matches!(note, Some(OpenNote::Restored { .. })), "{args:?}");
            close(project);
        }
    }

    #[test]
    fn the_copys_name_is_beside_the_project_and_never_taken() {
        let dir = TestDir::new();
        let project = dir.path().join("first-sculpt.bcrf");
        let first = dir.path().join("first-sculpt-recovered.bcrf");
        let second = dir.path().join("first-sculpt-recovered-2.bcrf");
        let third = dir.path().join("first-sculpt-recovered-3.bcrf");
        assert_eq!(copy_path(&project), first);
        std::fs::write(&first, b"taken").expect("written");
        assert_eq!(copy_path(&project), second);
        std::fs::write(&second, b"taken").expect("written");
        assert_eq!(copy_path(&project), third);
    }

    #[cfg(unix)]
    #[test]
    fn a_dangling_link_takes_a_name_too() {
        // Following it would call the name free, and writing there would land somewhere else.
        let dir = TestDir::new();
        let project = dir.path().join("first-sculpt.bcrf");
        let first = dir.path().join("first-sculpt-recovered.bcrf");
        std::os::unix::fs::symlink(dir.path().join("nowhere"), &first).expect("a link");
        let second = dir.path().join("first-sculpt-recovered-2.bcrf");
        assert_eq!(copy_path(&project), second);
    }

    /// The candidate of the recovery file at `file`.
    fn candidate(project: &ProjectToOpen, file: &Path) -> RecoveryCandidate {
        let mut found = listed(project).into_iter();
        found.find(|found| found.path == file).expect("listed")
    }

    #[test]
    fn open_as_a_copy_saves_beside_the_project_and_leaves_the_project_alone() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let mut crashed = opening.clone().open().expect("opened");
        edit_by(&mut crashed, 0.25);
        let file = crashed.recovery_path().expect("protected").to_owned();
        let found = surface(&mut crashed);
        crashed.close(true).expect("closed, the file kept");
        let mut later = opening.clone().open().expect("opened");
        edit_by(&mut later, 0.5);
        let latest = surface(&mut later);
        drop(later.save().expect("saved"));
        later.close(false).expect("closed");
        assert_ne!(found, latest, "two different surfaces");
        let before = std::fs::read(&opening.path).expect("read");
        let taken = dir.path().join("first-sculpt-recovered.bcrf");
        std::fs::write(&taken, b"somebody's").expect("written");

        let copy = Reopen::Copy {
            candidate: candidate(&opening, &file),
        };
        let reopened = opening.reopen(copy).expect("reopened");
        assert!(reopened.failed.is_none(), "{:?}", reopened.failed);
        assert_eq!(reopened.note, None);
        assert!(reopened.copied.is_some(), "said as a save");
        let mut project = reopened.project;
        let beside = dir.path().join("first-sculpt-recovered-2.bcrf");
        assert_eq!(
            project.path(),
            Some(beside.as_path()),
            "goes on as the copy"
        );
        assert!(!project.has_unsaved_edits(), "it's saved");
        assert_eq!(surface(&mut project), found, "the work found");
        project.close(false).expect("closed");

        assert!(!file.exists(), "in the copy, so no longer found");
        assert_eq!(std::fs::read(&taken).expect("read"), b"somebody's");
        assert_eq!(std::fs::read(&opening.path).expect("read"), before);
        let (mut original, note) = opening.open_restoring().expect("opened");
        assert_eq!(note, None, "nothing more to find");
        assert_eq!(surface(&mut original), latest, "as it was saved");
        original.close(false).expect("closed");
        let (mut kept, _) = to_open(&dir, &beside).open_restoring().expect("opened");
        assert_eq!(surface(&mut kept), found, "and it stays in the file");
        kept.close(false).expect("closed");
    }

    /// Every finest tile of `project`, face by face.
    fn finest_tiles(project: &mut Project) -> Vec<TileKey> {
        let level = Level::new(FINEST).expect("a level");
        let per_side = u16::try_from(level.tiles_per_side()).expect("a few");
        let faces = project.store().mesh().faces();
        let keys = faces.flat_map(|face| {
            (0..per_side).flat_map(move |ty| {
                (0..per_side)
                    .map(move |tx| TileKey::displacement(face, level, tx, ty).expect("a tile"))
            })
        });
        keys.collect()
    }

    /// Every finest tile's surface in `project`, face by face.
    fn every_surface(project: &mut Project) -> Vec<Vec<Vec3>> {
        let keys = finest_tiles(project);
        let store = project.store();
        let tiles = keys
            .into_iter()
            .map(|key| store.evaluate(key).expect("evaluated").to_vec());
        tiles.collect()
    }

    /// The farthest any vertex of `one` is from the same vertex of `other`.
    fn farthest(one: &[Vec<Vec3>], other: &[Vec<Vec3>]) -> f32 {
        assert_eq!(one.len(), other.len(), "the same tiles");
        let tiles = one.iter().zip(other);
        let apart = tiles.flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (*a - *b).length()));
        apart.fold(0.0, f32::max)
    }

    /// The dabs of a stroke over the tile the tests edit, each at one of its vertices, raising the
    /// surface along it.
    fn dabs_on_the_edited_tile(project: &mut Project) -> Vec<stroke::Dab> {
        let vertices = surface(project);
        let at = vertices.iter().step_by(7).take(12);
        let dabs = (0..).zip(at).map(|(seq, p)| {
            let out = p.normalized().expect("a vertex off the centre");
            stroke::Dab {
                position: [p.x, p.y, p.z],
                normal: [out.x, out.y, out.z],
                tangent: [-out.y, out.x, 0.0],
                radius: 0.2,
                strength: 0.05,
                hardness: 0.5,
                seq,
                ..stroke::Dab::default()
            }
        });
        dabs.collect()
    }

    /// Lands `dabs` on `project` as a stroke's finest work, through a stroke state of its own.
    fn land(project: &mut Project, index: &mut store::SpatialIndex, dabs: &[stroke::Dab]) {
        let mut state = sculpt::Stroke::new(project.store());
        sculpt::apply_dabs(project.store(), index, &mut state, dabs).expect("applied");
    }

    /// What [`left_landing_on_an_earlier_save`] leaves.
    struct LeftLanding {
        /// The recovery file.
        file: PathBuf,
        /// The surface the crash left: 3 of the stroke's dabs landed.
        left: Vec<Vec<Vec3>>,
        /// The surface of every dab landed on the save the work was made on, never killed.
        whole: Vec<Vec<Vec3>>,
        /// The stroke's op.
        op: store::OpId,
        /// The stroke's rows not landed, as journalled: those after its first 3.
        rows: Vec<[u8; store::DAB_BYTES]>,
    }

    /// What the stroke [`left_landing_on_an_earlier_save`] leaves is like.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Rows {
        /// Its dabs, in rows of this layout.
        Of(u32),
        /// Its dabs in the brush's layout, the last of them one no landing takes (a normal with
        /// no direction): finishing it fails.
        LastRefused,
    }

    /// A crash with a stroke landing on `opening`, the project saved by a later session since.
    ///
    /// The stroke is journalled in rows as `rows` says, 3 of its dabs landed.
    fn left_landing_on_an_earlier_save(opening: &ProjectToOpen, rows: Rows) -> LeftLanding {
        let mut crashed = opening.clone().open().expect("opened");
        let format = match rows {
            Rows::Of(format) => format,
            Rows::LastRefused => stroke::DAB_FORMAT,
        };
        crashed.set_dab_format(format);
        let mut dabs = dabs_on_the_edited_tile(&mut crashed);
        assert!(dabs.len() > 3, "dabs left to land: {}", dabs.len());
        if rows == Rows::LastRefused
            && let Some(last) = dabs.last_mut()
        {
            last.normal = [0.0; 3];
        }
        let level = crashed.store().display_finest().expect("a display layer");
        let (mut index, _) = crashed.load_index(level, |_, _| {}).expect("an index");
        let op = crashed.begin_stroke_and_wait().expect("begun");
        let journalled: Vec<[u8; store::DAB_BYTES]> =
            dabs.iter().map(|dab| bytemuck::cast(*dab)).collect();
        crashed.journal_placed(&journalled).expect("journalled");
        land(&mut crashed, &mut index, dabs.get(..3).expect("dabs"));
        crashed.journal_landed(3).expect("counted");
        crashed
            .tick(Instant::now() + store::FLUSH_INTERVAL * 2)
            .expect("ticked");
        testing::settle(&mut crashed);
        let left = every_surface(&mut crashed);
        let file = crashed.recovery_path().expect("protected").to_owned();
        // A crash: nothing closes it.
        drop(crashed);
        let whole = if rows == Rows::LastRefused {
            // No landing takes them all.
            left.clone()
        } else {
            let mut never_killed = opening.clone().open().expect("opened");
            let (mut whole_index, _) = never_killed.load_index(level, |_, _| {}).expect("an index");
            never_killed.begin_stroke_and_wait().expect("begun");
            land(&mut never_killed, &mut whole_index, &dabs);
            let whole = every_surface(&mut never_killed);
            never_killed.close(false).expect("closed");
            whole
        };
        let mut later = opening.clone().open().expect("opened");
        edit(&mut later);
        drop(later.save().expect("saved"));
        later.close(false).expect("closed");
        let unlanded = journalled.get(3..).expect("rows").to_vec();
        LeftLanding {
            file,
            left,
            whole,
            op,
            rows: unlanded,
        }
    }

    #[test]
    fn open_as_a_copy_lands_the_last_stroke_whole_first() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let found = left_landing_on_an_earlier_save(&opening, Rows::Of(stroke::DAB_FORMAT));
        assert!(
            farthest(&found.left, &found.whole) > 1e-3,
            "the dabs not landed move the surface"
        );
        let copy = Reopen::Copy {
            candidate: candidate(&opening, &found.file),
        };
        let reopened = opening.reopen(copy).expect("reopened");
        assert!(reopened.failed.is_none(), "{:?}", reopened.failed);
        assert!(reopened.copied.is_some(), "said as a save");
        assert_eq!(reopened.note, None, "nothing more to say");
        let mut project = reopened.project;
        assert!(!project.has_unsaved_edits(), "it's saved");
        // Within the stored rounding of the run never killed: every dab, once.
        let apart = farthest(&every_surface(&mut project), &found.whole);
        assert!(apart < 1e-4, "the copy holds the whole stroke: {apart} off");
        project.close(false).expect("closed");
        assert!(!found.file.exists(), "in the copy, so no longer found");
    }

    /// A crash with a chain landing on `opening`, the project saved by a later session since.
    ///
    /// The first half of [`dabs_on_the_edited_tile`] a stroke with 3 of them landed, the second
    /// half a stroke begun over it ([`Project::begin_stroke_after`]), journalled, none landed.
    /// With `later` [`Later::OffTheModel`], the second stroke's last row is a dab far off the
    /// model, its numbers a dab's all the same. Returns its recovery file, the surface the crash
    /// left, and the surface of the strokes that can be finished landed in turn: both, or the
    /// first alone.
    fn left_a_chain_landing_on_an_earlier_save(
        opening: &ProjectToOpen,
        later_is: Later,
    ) -> (PathBuf, Vec<Vec<Vec3>>, Vec<Vec<Vec3>>) {
        let rows_of = |dabs: &[stroke::Dab]| -> Vec<[u8; store::DAB_BYTES]> {
            dabs.iter().map(|dab| bytemuck::cast(*dab)).collect()
        };
        let mut crashed = opening.clone().open().expect("opened");
        crashed.set_dab_format(stroke::DAB_FORMAT);
        let mut dabs = dabs_on_the_edited_tile(&mut crashed);
        if later_is == Later::OffTheModel
            && let Some(last) = dabs.last_mut()
        {
            last.position = [50.0, 0.0, 0.0];
        }
        let (first, second) = dabs.split_at(dabs.len() / 2);
        assert!(first.len() > 3, "dabs left to land: {}", first.len());
        let level = crashed.store().display_finest().expect("a display layer");
        let (mut index, _) = crashed.load_index(level, |_, _| {}).expect("an index");
        crashed.begin_stroke_and_wait().expect("begun");
        crashed.journal_placed(&rows_of(first)).expect("journalled");
        land(&mut crashed, &mut index, first.get(..3).expect("dabs"));
        crashed.journal_landed(3).expect("counted");
        let later = crashed.begin_stroke_after().expect("reserved");
        crashed
            .journal_placed_after(&later, &rows_of(second))
            .expect("journalled");
        crashed
            .tick(Instant::now() + store::FLUSH_INTERVAL * 2)
            .expect("ticked");
        testing::settle(&mut crashed);
        let left = every_surface(&mut crashed);
        let file = crashed.recovery_path().expect("protected").to_owned();
        // A crash: nothing closes it, and the reserved op goes with its store.
        later.abandon_with_store_gone();
        drop(crashed);
        let mut never_killed = opening.clone().open().expect("opened");
        let (mut whole_index, _) = never_killed.load_index(level, |_, _| {}).expect("an index");
        never_killed.begin_stroke_and_wait().expect("begun");
        land(&mut never_killed, &mut whole_index, first);
        if later_is == Later::Whole {
            never_killed.end_unrecorded_stroke().expect("ended");
            never_killed.begin_stroke_and_wait().expect("begun");
            land(&mut never_killed, &mut whole_index, second);
        }
        let whole = every_surface(&mut never_killed);
        never_killed.close(false).expect("closed");
        let mut session = opening.clone().open().expect("opened");
        edit(&mut session);
        drop(session.save().expect("saved"));
        session.close(false).expect("closed");
        (file, left, whole)
    }

    /// What the second stroke [`left_a_chain_landing_on_an_earlier_save`] leaves is like.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Later {
        /// Its dabs, every one on the model.
        Whole,
        /// Its last row a dab far off the model: seen only against the model, as it resumes.
        OffTheModel,
    }

    #[test]
    fn a_copy_whose_later_stroke_is_off_the_model_lands_the_first_and_says_so() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let (file, left, first_landed) =
            left_a_chain_landing_on_an_earlier_save(&opening, Later::OffTheModel);
        assert!(
            farthest(&left, &first_landed) > 1e-3,
            "the first's dabs not landed move the surface"
        );
        let copy = Reopen::Copy {
            candidate: candidate(&opening, &file),
        };
        let reopened = opening.reopen(copy).expect("reopened");
        assert!(reopened.failed.is_none(), "{:?}", reopened.failed);
        assert!(reopened.copied.is_some(), "the copy is saved all the same");
        assert_eq!(
            reopened.note,
            Some(OpenNote::CopyUnfinished(Unfinished::One)),
            "one stroke couldn't be finished"
        );
        let mut project = reopened.project;
        assert!(!project.has_unsaved_edits(), "it's saved");
        let apart = farthest(&every_surface(&mut project), &first_landed);
        assert!(apart < 1e-4, "the copy holds the first stroke: {apart} off");
        project.close(false).expect("closed");
        assert!(!file.exists(), "in the copy, so no longer found");
    }

    #[test]
    fn open_as_a_copy_lands_every_stroke_of_a_chain_first() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let (file, left, whole) = left_a_chain_landing_on_an_earlier_save(&opening, Later::Whole);
        assert!(
            farthest(&left, &whole) > 1e-3,
            "the dabs not landed move the surface"
        );
        let copy = Reopen::Copy {
            candidate: candidate(&opening, &file),
        };
        let reopened = opening.reopen(copy).expect("reopened");
        assert!(reopened.failed.is_none(), "{:?}", reopened.failed);
        assert!(reopened.copied.is_some(), "said as a save");
        assert_eq!(reopened.note, None, "nothing more to say");
        let mut project = reopened.project;
        assert!(!project.has_unsaved_edits(), "it's saved");
        let apart = farthest(&every_surface(&mut project), &whole);
        assert!(apart < 1e-4, "the copy holds both strokes: {apart} off");
        project.close(false).expect("closed");
        assert!(!file.exists(), "in the copy, so no longer found");
    }

    #[test]
    fn a_copy_whose_last_stroke_cant_be_finished_has_the_tiles_and_says_so() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        // Rows of a layout this app doesn't read.
        let found = left_landing_on_an_earlier_save(&opening, Rows::Of(stroke::DAB_FORMAT + 1));
        let copy = Reopen::Copy {
            candidate: candidate(&opening, &found.file),
        };
        let reopened = opening.reopen(copy).expect("reopened");
        assert!(reopened.failed.is_none(), "{:?}", reopened.failed);
        assert!(reopened.copied.is_some(), "said as a save");
        let note = reopened.note.as_ref().expect("a note");
        assert_eq!(*note, OpenNote::CopyUnfinished(Unfinished::One));
        // The copy is saved: the bar offers no way back, and says what's missing.
        let now = Instant::now();
        let mut dialogs = dialogs::Dialogs::new(
            render::surface::Size::new(640, 400),
            1.0,
            ui::Blend::Display,
            now,
        );
        dialogs.note(note, LastStroke::Whole, now);
        let bar = dialogs.bar().expect("the note");
        let actions: Vec<dialogs::Action> = bar.controls().iter().map(|c| c.action).collect();
        assert_eq!(
            actions,
            [dialogs::Action::Dismiss],
            "nothing but putting it away"
        );
        assert_eq!(bar.title(), "Your work is saved as a copy");
        assert_eq!(bar.details(), [dialogs::UNFINISHED_STROKE]);
        let mut project = reopened.project;
        assert_eq!(every_surface(&mut project), found.left, "the tiles it left");
        project.close(false).expect("closed");
        assert!(!found.file.exists(), "in the copy, so no longer found");
    }

    #[test]
    fn a_copy_whose_last_stroke_fails_to_land_keeps_the_work_and_opens_the_project() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let found = left_landing_on_an_earlier_save(&opening, Rows::LastRefused);
        let candidate = candidate(&opening, &found.file);
        let copy = Reopen::Copy {
            candidate: candidate.clone(),
        };
        let reopened = opening.reopen(copy).expect("reopened");
        let failed = reopened.failed.as_ref().expect("the copy failed");
        assert!(
            format!("{failed:#}").contains("finishing the last stroke"),
            "{failed:#}"
        );
        assert!(reopened.copied.is_none(), "no copy saved");
        assert_eq!(
            reopened.note,
            Some(OpenNote::EarlierVersion { candidate }),
            "the note asks again"
        );
        let project = reopened.project;
        assert_eq!(
            project.path(),
            Some(opening.path.as_path()),
            "the project, as it was"
        );
        project.close(false).expect("closed");
        assert!(found.file.exists(), "the work kept where it was found");
        let beside = dir.path().join("first-sculpt-recovered.bcrf");
        assert!(!beside.exists(), "and no copy left behind");

        // As it was found: a retry restores the same stroke, its dabs not landed all there.
        let again = listed(&opening)
            .into_iter()
            .find(|found_again| found_again.path == found.file);
        let again = again.expect("still listed");
        let mut restored = Project::restore(&again, opening.config).expect("restored");
        let open = restored.take_open_stroke().expect("a stroke found");
        let open = open.expect("its journal usable");
        assert_eq!(open.op(), found.op, "the same stroke");
        assert_eq!(open.landed(), 3, "landed as the crash left it");
        assert_eq!(open.dabs(), found.rows.as_slice(), "the same rows");
        drop(restored.close(true));
    }

    /// Makes `dir`'s directory read-only, or writable again.
    #[cfg(unix)]
    fn writable(dir: &TestDir, writable: bool) {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = if writable { 0o755 } else { 0o555 };
        let permissions = std::fs::Permissions::from_mode(mode);
        std::fs::set_permissions(dir.path().join("sculpts"), permissions).expect("set");
    }

    #[cfg(unix)]
    #[test]
    fn a_copy_that_cant_be_written_keeps_the_work_and_the_project_as_they_were() {
        let dir = TestDir::new();
        let folder = dir.path().join("sculpts");
        std::fs::create_dir_all(&folder).expect("a directory");
        let opening = saved(&dir, "sculpts/first-sculpt.bcrf");
        let file = left_on_an_earlier_save(&opening);
        let found = candidate(&opening, &file);
        let before = std::fs::read(&file).expect("read");

        writable(&dir, false);
        let copy = Reopen::Copy {
            candidate: found.clone(),
        };
        let reopened = opening.reopen(copy).expect("the project still opens");
        writable(&dir, true);

        let failed = reopened.failed.expect("it says why");
        assert!(format!("{failed:#}").contains("-recovered"), "{failed:#}");
        let again = OpenNote::EarlierVersion { candidate: found };
        assert_eq!(reopened.note, Some(again), "and asks again");
        assert!(reopened.copied.is_none());
        let project = reopened.project;
        assert_eq!(project.path(), Some(opening.path.as_path()), "as it was");
        assert!(!project.has_unsaved_edits());
        project.close(false).expect("closed");
        assert_eq!(left(&opening), vec![file.clone()], "still found");
        assert_eq!(std::fs::read(&file).expect("read"), before, "and whole");
        let leftovers = std::fs::read_dir(&folder).expect("listed").count();
        assert_eq!(leftovers, 1, "nothing beside the project");
    }

    #[test]
    fn work_that_cant_be_restored_for_a_copy_keeps_the_file_and_opens_the_project() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_on_an_earlier_save(&opening);
        let stale = RecoveryCandidate {
            base: None,
            ..candidate(&opening, &file)
        };
        let copy = Reopen::Copy { candidate: stale };
        let reopened = opening.reopen(copy).expect("the project still opens");
        assert!(reopened.failed.is_some(), "it says why");
        assert!(reopened.note.is_some(), "and asks again");
        reopened.project.close(false).expect("closed");
        assert_eq!(left(&opening), vec![file]);
    }

    #[test]
    fn use_last_save_opens_the_save_and_reopening_undoes_the_choice() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_work(&opening);
        let kept = file.clone();
        let reopened = opening.reopen(Reopen::LastSave { kept }).expect("reopened");
        assert_eq!(reopened.kept.as_deref(), Some(file.as_path()));
        assert_eq!(reopened.note, None);
        let last_save = reopened.project;
        assert!(!last_save.has_unsaved_edits(), "the last save");
        assert_ne!(last_save.recovery_path(), Some(file.as_path()), "a new one");
        last_save.close(false).expect("closed");
        assert!(file.exists(), "the way back");
        let (project, note) = opening.open_restoring().expect("opened");
        assert!(project.has_unsaved_edits(), "and there it is");
        assert!(matches!(note, Some(OpenNote::Restored { path, .. }) if path == file));
        close(project);
    }

    /// The setup of an offscreen run of `frames` frames on `render`.
    fn offscreen_setup(render: &RenderThread, frames: u64) -> Setup {
        Setup {
            size: render::surface::Size::new(64, 48),
            interval: window::DEFAULT_INTERVAL,
            presentation: render.presentation(),
            blend: render.blend(),
            adapter: "test".to_owned(),
            frames: Some(frames),
            script: None,
            record: None,
            show_bar: false,
            land_at_once: false,
        }
    }

    #[test]
    fn a_frame_loop_taking_over_draws_on_on_the_same_gpu_and_render_thread() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_work(&opening);
        let adapter = render::gpu::AdapterRequest::Software;
        let gpu = Arc::new(Gpu::open(&adapter).expect("GPU tests need lavapipe"));
        let size = render::surface::Size::new(64, 48).expect("non-zero");
        let target = Target::Offscreen(Offscreen::new(&gpu, size).expect("a target"));
        let hooks = Hooks::none();
        let spawned = RenderThread::spawn(Arc::clone(&gpu), target, hooks, false);
        let mut render = spawned.expect("a render thread");

        let (project, note) = opening.clone().open_restoring().expect("opened");
        assert!(matches!(note, Some(OpenNote::Restored { .. })));
        let first = offscreen_setup(&render, 5);
        let mut old = start(project, Arc::clone(&gpu), first).expect("started");
        drive_offscreen(&mut old, &mut render).expect("drawn");
        assert_eq!(old.finished(), 5);

        // One still on its way as the swap begins.
        old.expose();
        let now = Instant::now();
        let sent = old.frame(now, now, |frame| render.send(frame));
        sent.expect("sent");
        render.settle(|frame| old.shown(frame)).expect("settled");
        assert_eq!(old.finished(), 6, "every frame came back to its own loop");

        let second = offscreen_setup(&render, 12);
        let kept = file.clone();
        let reopen = Reopen::LastSave { kept };
        let swapped = swap(old, &opening, reopen, Arc::clone(&gpu), second);
        let mut owner = swapped.expect("swapped");
        assert_eq!(owner.finished(), 6, "the run's frames go on counting");
        assert!(!owner.project().has_unsaved_edits(), "the last save");
        drive_offscreen(&mut owner, &mut render).expect("and it draws");
        assert_eq!(owner.finished(), 12, "to the end");
        let resident = owner.uploads().stats().resident;
        assert!(resident > 0, "its tiles reached the GPU");
        render.stop().expect("stopped");
        owner.close().expect("closed");
        assert!(file.exists(), "no stroke, so the way back stays");
    }

    /// A save by another instance lands between the listing and the restore.
    ///
    /// The file is no longer on the project's last save, so the restore gives a project that can't
    /// save. It is treated as what it now is, and the work stays where it was found, to copy.
    #[test]
    fn a_restore_racing_a_save_opens_the_project_and_offers_the_work() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_work(&opening);
        let stale = listed(&opening);
        assert_eq!(stale[0].status, CandidateStatus::Restorable);
        let mut other = opening.clone().open().expect("opened");
        edit_by(&mut other, 0.5);
        drop(other.save().expect("saved"));
        other.close(false).expect("closed");

        let (project, note) = opening.clone().open_with(Ok(stale)).expect("opened");
        assert_eq!(project.path(), Some(opening.path.as_path()), "it saves");
        assert!(!project.has_unsaved_edits(), "the last save, as it is");
        let Some(OpenNote::EarlierVersion { candidate }) = note else {
            panic!("the note says what was found: {note:?}");
        };
        assert_eq!(candidate.path, file);
        assert!(file.exists(), "the work is kept");
        project.close(false).expect("closed");

        let copied = opening
            .reopen(Reopen::Copy { candidate })
            .expect("reopened");
        assert!(copied.failed.is_none(), "{:?}", copied.failed);
        assert!(copied.copied.is_some(), "and the offer can be taken");
        copied.project.close(false).expect("closed");
    }

    /// Sessions that die with no edits leave files that nothing else ever removes.
    #[test]
    fn empty_recovery_files_do_not_pile_up() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        for _ in 0..5 {
            let (project, _) = opening.clone().open_restoring().expect("opened");
            project.close(true).expect("closed, as a crash leaves it");
        }
        let (project, _) = opening.clone().open_restoring().expect("opened");
        project.close(false).expect("a clean close");
        assert_eq!(left(&opening), Vec::<PathBuf>::new(), "none left behind");
    }

    /// Only files that hold nothing, and only this project's, go.
    #[test]
    fn the_sweep_leaves_work_and_other_projects_files() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let other = saved(&dir, "other.bcrf");
        let work = left_work(&opening);
        let theirs = other.open().expect("opened");
        let empty = theirs.recovery_path().expect("protected").to_owned();
        theirs.close(true).expect("closed, as a crash leaves it");

        let (project, _) = opening.open_restoring().expect("opened");
        close(project);
        assert!(work.exists(), "it holds work");
        assert!(empty.exists(), "it's another project's to sweep");
    }

    /// The sweep is a tidying: a file it can't remove opens the project all the same.
    #[test]
    fn a_sweep_that_fails_opens_the_project_all_the_same() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let (project, _) = opening.clone().open_restoring().expect("opened");
        project.close(true).expect("closed, as a crash leaves it");
        let mut found = listed(&opening);
        found[0].path = opening.config.recovery_dir.join("gone.bcrf");
        let opened = opening.open_with(Ok(found));
        close(opened.expect("opened").0);
    }

    /// A file with another head is another session's: the note it comes back with can be answered,
    /// and a deletion couldn't.
    #[test]
    fn dont_save_leaves_a_file_of_another_session() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let older = left_work(&opening);
        let newer = left_work(&opening);
        let (project, note) = opening.open_restoring().expect("opened");
        assert!(matches!(&note, Some(OpenNote::Restored { path, .. }) if *path == newer));
        project.discard().expect("Don't save");
        assert!(!newer.exists(), "what the user dropped");
        assert!(older.exists(), "it isn't held anywhere else");
    }

    /// A file on an earlier save point is another's, whatever its head.
    #[test]
    fn dont_save_leaves_work_on_an_earlier_save() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let earlier = left_on_an_earlier_save(&opening);
        let later = left_work(&opening);
        let (project, note) = opening.open_restoring().expect("opened");
        assert!(matches!(&note, Some(OpenNote::Restored { path, .. }) if *path == later));
        project.discard().expect("Don't save");
        assert!(earlier.exists(), "the user hasn't dropped this");
    }

    /// A close leaves every other file to the next open, as a save and Don't save do.
    #[test]
    fn closing_leaves_a_copy_of_the_file() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let twin = twin_of(&left_work(&opening));
        let (project, _) = opening.open_restoring().expect("opened");
        close(project);
        assert!(twin.exists(), "nothing was decided");
    }

    /// A project opened without restoring has decided nothing of the files it finds.
    #[test]
    fn a_save_of_a_project_not_restored_leaves_the_files_found() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_work(&opening);
        let mut project = opening.open().expect("opened");
        edit_by(&mut project, 0.25);
        drop(project.save().expect("saved"));
        project.close(false).expect("closed");
        assert!(file.exists(), "not ours to end");
    }

    /// The app only ever deletes the recovery file of the project it has open: an equal head proves
    /// nothing, and a note next time can be answered where a deletion can't.
    #[test]
    fn a_save_leaves_a_file_with_the_restored_files_head() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_work(&opening);
        let twin = twin_of(&file);
        let (mut project, note) = opening.open_restoring().expect("opened");
        let Some(OpenNote::Restored { path, .. }) = note else {
            panic!("restored: {note:?}");
        };
        drop(project.save().expect("saved"));
        project.close(false).expect("closed");
        let other = if path == twin { file } else { twin };
        assert!(!path.exists(), "the file it had open");
        assert!(other.exists(), "and no other");
    }

    /// `file`'s twin, as a crash mid-roll-over leaves one.
    fn twin_of(file: &Path) -> PathBuf {
        let name = file
            .file_name()
            .expect("a name")
            .to_string_lossy()
            .into_owned();
        let (id, _) = name.split_once('-').expect("id and suffix");
        let twin = file.with_file_name(format!("{id}-00000000000000aa.bcrf"));
        std::fs::copy(file, &twin).expect("copied");
        twin
    }

    /// Two sibling sessions on one save point: the older file's work is in no other file.
    ///
    /// A restore that failed for the moment (or a listing that did) opens as ever, so this is how
    /// the second session comes about. A save of the newer work must not take the older.
    #[test]
    fn a_save_keeps_older_work_it_does_not_hold() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let mut first = opening.clone().open().expect("opened");
        edit_by(&mut first, 0.25);
        let before = surface(&mut first);
        let older = first.recovery_path().expect("protected").to_owned();
        first.close(true).expect("closed, the file kept");
        let mut second = opening
            .clone()
            .open()
            .expect("a restore that failed opens as ever");
        project_edit_elsewhere(&mut second);
        second.close(true).expect("closed, the file kept");

        let (mut project, _) = opening.open_restoring().expect("opened");
        drop(project.save().expect("saved"));
        let in_the_save = surface(&mut project);
        project.close(false).expect("closed");
        assert_ne!(in_the_save, before, "the save doesn't hold the older work");
        assert!(older.exists(), "and it is in no file now");
    }

    /// An edit of another vertex than `edit_by`'s.
    fn project_edit_elsewhere(project: &mut Project) {
        project.begin_stroke_and_wait().expect("begun");
        let edited = project.store().edit_tile(edited_tile(), |tile| {
            tile.set(2, 2, Vec3::new(0.0, 0.0, 0.5))
        });
        edited.expect("the tile").expect("edited");
        project.store().close_epoch().expect("closed");
        project.end_unrecorded_stroke().expect("ended");
    }

    /// A crash mid roll-over leaves two files with one head. Don't save takes the one restored, and
    /// the other brings the note back: an extra note, where a deletion couldn't be undone.
    #[test]
    fn dont_save_leaves_a_file_with_the_restored_files_head() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let file = left_work(&opening);
        let twin = twin_of(&file);
        let (project, note) = opening.clone().open_restoring().expect("opened");
        let Some(OpenNote::Restored { path, .. }) = note else {
            panic!("restored: {note:?}");
        };
        project.discard().expect("Don't save");
        let other = if path == twin { file } else { twin };
        assert!(!path.exists(), "the file it had open");
        assert_eq!(left(&opening), vec![other], "and no other");
    }

    /// A run's summary, its details aside.
    fn summary() -> Summary {
        Summary {
            frames: 7,
            adapter: String::new(),
            presentation: Presentation::Offscreen,
            tiles: String::new(),
            scene: String::new(),
            pen: String::new(),
            phases: Vec::new(),
            records: Vec::new(),
        }
    }

    /// The ways to close a test's owner: `close` and `discard`, and a finisher nobody asked for.
    fn ends<C, D>(close: C, discard: D) -> Ends<C, D, impl FnOnce(()) -> Result<()>>
    where
        C: FnOnce(()) -> Result<()>,
        D: FnOnce(()) -> Result<()>,
    {
        Ends {
            close,
            discard,
            finish: |()| panic!("nobody asked to finish unseen"),
        }
    }

    /// However the run or its event loop failed, the frame loop closes: what it holds lands, and
    /// the op ends. An early return on the error would lose them.
    #[test]
    fn a_run_that_failed_still_closes_its_frame_loop_and_says_every_error() {
        let failed = || Err(anyhow!("the device was lost"));
        let cases: [(Result<Summary>, Result<()>); 4] = [
            (Ok(summary()), Ok(())),
            (failed(), Ok(())),
            (Ok(summary()), Err(anyhow!("the loop failed"))),
            (failed(), Err(anyhow!("the loop failed"))),
        ];
        for (run, ran) in cases {
            let failing = run.is_err() || ran.is_err();
            let mut closed = false;
            let closing = |()| {
                closed = true;
                Ok(())
            };
            let outcome = settled(
                run,
                ran,
                (Some(()), End::Keep),
                ends(closing, |()| panic!("nobody said so")),
            );
            assert!(closed, "closed all the same");
            assert_eq!(outcome.is_err(), failing);
        }
        let keep = (Some(()), End::Keep);
        let no_room = || ends(|()| Err(anyhow!("no room")), |()| Ok(()));
        let both = settled(failed(), Ok(()), keep, no_room());
        let said = format!("{:#}", both.expect_err("failed"));
        assert!(
            said.contains("the device was lost") && said.contains("no room"),
            "{said}"
        );
        let closing = settled(Ok(summary()), Ok(()), keep, no_room());
        assert!(closing.is_err(), "a close that failed fails the run");
    }

    #[test]
    fn settled_discards_when_the_run_says_so() {
        let mut discarded = false;
        let discarding = |()| {
            discarded = true;
            Ok(())
        };
        let outcome = settled(
            Ok(summary()),
            Ok(()),
            (Some(()), End::Discard),
            ends(|()| panic!("Don't save lands nothing"), discarding),
        );
        assert!(discarded, "it went the other way");
        outcome.expect("it went well");

        let failed = settled(
            Ok(summary()),
            Ok(()),
            (Some(()), End::Discard),
            ends(|()| Ok(()), |()| Err(anyhow!("no room"))),
        );
        assert!(failed.is_err(), "a discard that failed fails the run");
    }

    /// Save on the close bar while dabs landed: the window has gone, and the owner finishes unseen,
    /// never through the close that leaves the work unsaved.
    #[test]
    fn settled_finishes_when_the_run_says_so() {
        let mut finished = false;
        let outcome = settled(
            Ok(summary()),
            Ok(()),
            (Some(()), End::Finish),
            Ends {
                close: |()| panic!("the save would be left unwritten"),
                discard: |()| panic!("nobody said to drop it"),
                finish: |()| {
                    finished = true;
                    Ok(())
                },
            },
        );
        assert!(finished, "it finished unseen");
        outcome.expect("it went well");

        let failed = settled(
            Ok(summary()),
            Ok(()),
            (Some(()), End::Finish),
            Ends {
                close: |()| Ok(()),
                discard: |()| Ok(()),
                finish: |()| Err(anyhow!("no room")),
            },
        );
        let said = format!(
            "{:#}",
            failed.expect_err("a finisher that failed fails the run")
        );
        assert!(said.contains("no room"), "{said}");
    }

    /// A finisher that never answers: the opener waits its patience, then the window waits with
    /// the bar, saying how long, and opens the project once the locks are free, restoring what the
    /// finisher left.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_unanswered_takeover_waits_with_progress_then_opens() {
        use std::time::Duration;

        use render::surface::Size;
        use ui::Blend;

        use crate::dialogs::Dialogs;
        use crate::takeover::{FileIdentity, Holder, Listener, Patience, SocketDir, Way};

        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let run = options(&opening, &[]);
        // It holds the project, its work in its recovery file, and listens, never reading.
        let mut finisher = opening.clone().open().expect("opened");
        edit(&mut finisher);
        let sockets = SocketDir::at(dir.path().join("brushcraft"));
        let file = FileIdentity::of(&opening.path).expect("its identity");
        let hung = Listener::bind(&sockets, file).expect("bound");
        let held = opening.clone().open().expect_err("held");
        assert!(held_elsewhere(&held), "{held:#}");

        let patience = Patience {
            answer: Duration::from_millis(200),
            release: Duration::from_millis(200),
        };
        let asked = Instant::now();
        let Way::Busy {
            since,
            holder: Holder::Finisher,
        } = takeover::make_way(&opening.path, Some(&sockets), patience)
        else {
            panic!("nobody let go");
        };
        assert!(
            asked.elapsed() >= patience.answer,
            "it waited for an answer"
        );
        let now = Instant::now();
        let mut bar = Dialogs::new(Size::new(640, 400), 1.0, Blend::Display, now);
        bar.last_session(now.saturating_duration_since(since), now);
        let said = bar.bar().expect("the bar");
        assert_eq!(said.title(), "Finishing your last session");
        assert_eq!(
            said.details(),
            ["Your project opens once it's done. 0:00 so far."]
        );
        let waiting = opening.open_when_free(&run).expect("nothing wrong");
        assert!(waiting.is_none(), "still held: the window waits");

        // The finisher goes, keeping its work, as a takeover or a failure leaves it.
        finisher.close(true).expect("closed, the work kept");
        drop(hung);
        let (project, note) = opening
            .open_when_free(&run)
            .expect("opened")
            .expect("free now");
        assert!(matches!(note, Some(OpenNote::Restored { .. })), "{note:?}");
        assert!(project.has_unsaved_edits(), "the work is back");
        close(project);
    }

    #[test]
    fn a_project_nobody_holds_opens_when_free_at_once() {
        let dir = TestDir::new();
        let opening = saved(&dir, "first-sculpt.bcrf");
        let run = options(&opening, &[]);
        let opened = opening.open_when_free(&run).expect("opened");
        let (project, note) = opened.expect("free");
        assert_eq!(note, None);
        close(project);
        let missing = to_open(&dir, &dir.path().join("missing.bcrf"));
        let failed = missing.open_when_free(&run).expect_err("no file");
        assert!(!held_elsewhere(&failed), "an error, not a wait: {failed:#}");
    }
}

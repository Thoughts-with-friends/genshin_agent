//! Background play loop for the app: capture -> mask -> agent step -> input.
//!
//! Runs on its own thread and publishes a [`Status`] snapshot for the UI. Only
//! the latest frame is kept: each step captures a fresh frame, and when
//! inference is slower than [`STEP_MS`] the decision rate simply drops (no
//! queue). The loop fails closed: F8, the Stop button, a lost game window or
//! any agent stop ends the run with every key released.
//!
//! With keyboard/mouse output, the run pauses while the game is not the
//! foreground window: `SendInput` would land in whatever window has focus, so
//! held keys are released and nothing is sent until the game is in front
//! again. With `background` (controller output plus background capture) it
//! keeps playing. Keyboard/mouse input while the game is in the background
//! (using this app, other windows) and the click that brings the game back do
//! not count as taking over; physical controller use always does.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use image::RgbImage;

use crate::agent::{Agent, StepOutcome};
use crate::backend::Backend;
use crate::control::{Event, Owner};
use crate::executor::{InputSink, StepClock};
use crate::frame::prepare;
use crate::hooks::Signals;
use crate::input::{ClientRect, STEP_MS};
use crate::privacy::PrivacyMasks;

/// Physical input this soon after the game regains focus is the focusing click.
pub const REFOCUS_GRACE_MS: u64 = 500;

/// The game window as the runner sees it.
pub trait GameSource {
    /// Client area in screen coordinates.
    ///
    /// # Errors
    /// Fails if the window is gone.
    fn rect(&self) -> anyhow::Result<ClientRect>;
    /// Whether the game has keyboard focus.
    fn focused(&self) -> bool;
    /// Captures the client area at full resolution (before masking).
    ///
    /// # Errors
    /// Fails if the window cannot be captured.
    fn grab(&mut self, rect: ClientRect) -> anyhow::Result<RgbImage>;
}

/// Source of F8 / F9 / physical-input signals and the shared millisecond clock.
pub trait SignalSource {
    /// Signals since the previous call.
    fn poll(&mut self) -> Signals;
    /// Current time on the clock used by [`Signals::user_input_ms`].
    fn now_ms(&self) -> u64;
}

/// What the UI shows; replaced every step.
#[derive(Debug, Clone, Default)]
pub struct Status {
    /// Whether a run is active (including the countdown).
    pub running: bool,
    /// Countdown, setup or stop message.
    pub message: String,
    /// Latest masked model input frame.
    pub preview: Option<Arc<RgbImage>>,
    /// Action executed (or planned, in dry run) at the latest frame.
    pub action: Option<String>,
    /// Latest model thought.
    pub thought: Option<String>,
    /// Who owns the input.
    pub owner: Option<Owner>,
    /// Inference + execution time of the latest step.
    pub step_ms: u64,
    /// Decision rate over the run.
    pub hz: f32,
    /// Steps taken in this run.
    pub steps: u64,
}

/// Status shared between the runner thread and the UI.
pub type SharedStatus = Arc<Mutex<Status>>;

/// Applies `f` to the shared status, ignoring lock poisoning (status is display-only).
pub fn update(status: &SharedStatus, f: impl FnOnce(&mut Status)) {
    f(&mut status.lock().unwrap_or_else(PoisonError::into_inner));
}

/// Settings fixed for one run.
#[derive(Debug, Clone)]
pub struct RunConfig {
    /// No input is sent (planned events are only logged).
    pub dry_run: bool,
    /// Countdown before the first step.
    pub countdown_ms: u64,
    /// Model input size `[width, height]` (the manifest's `image_size`).
    pub image_size: [u32; 2],
    /// Privacy masks applied before anything else sees a frame.
    pub masks: PrivacyMasks,
    /// Stop after this many steps (tests); `None` = until stopped.
    pub max_steps: Option<u64>,
    /// Keep playing while the game is in the background (controller output
    /// with background capture). Otherwise the run pauses until it is in front.
    pub background: bool,
}

fn sleep_checked(ms: u64, stop: &AtomicBool) -> bool {
    let end = Instant::now() + Duration::from_millis(ms);
    while Instant::now() < end {
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    !stop.load(Ordering::Relaxed)
}

/// Runs until stopped and returns the reason. `instruction` is re-read every step.
#[allow(clippy::too_many_arguments)]
pub fn run<B: Backend>(
    agent: &mut Agent<B>,
    game: &mut dyn GameSource,
    signals: &mut dyn SignalSource,
    sink: &mut dyn InputSink,
    cfg: &RunConfig,
    instruction: &Mutex<String>,
    status: &SharedStatus,
    stop: &AtomicBool,
) -> String {
    update(status, |s| {
        *s = Status {
            running: true,
            ..Status::default()
        }
    });
    let reason = run_inner(agent, game, signals, sink, cfg, instruction, status, stop);
    agent.handle(Event::EmergencyStop, sink);
    update(status, |s| {
        s.running = false;
        s.owner = Some(agent.control().owner());
        s.message.clone_from(&reason);
    });
    reason
}

#[allow(clippy::too_many_arguments)]
fn run_inner<B: Backend>(
    agent: &mut Agent<B>,
    game: &mut dyn GameSource,
    signals: &mut dyn SignalSource,
    sink: &mut dyn InputSink,
    cfg: &RunConfig,
    instruction: &Mutex<String>,
    status: &SharedStatus,
    stop: &AtomicBool,
) -> String {
    let mut left = cfg.countdown_ms;
    while left > 0 {
        update(status, |s| {
            s.message = format!("Starting in {}…", left.div_ceil(1000))
        });
        let chunk = left.min(1000);
        if !sleep_checked(chunk, stop) {
            return "stopped".into();
        }
        left -= chunk;
    }
    let _ = signals.poll(); // input during the countdown does not count
    agent.start(signals.now_ms());
    let started = Instant::now();
    let mut steps = 0_u64;
    let mut paused = false;
    let mut was_focused = true;
    let mut ignore_input_until: Option<u64> = None;
    loop {
        if stop.load(Ordering::Relaxed) {
            return "stopped".into();
        }
        let sig = signals.poll();
        if sig.f8 {
            return "F8 emergency stop".into();
        }
        for _ in 0..sig.f9 {
            agent.handle(
                Event::ToggleF9 {
                    at_ms: signals.now_ms(),
                },
                sink,
            );
        }
        if cfg.max_steps.is_some_and(|m| steps >= m) {
            return "finished".into();
        }
        let rect = match game.rect() {
            Ok(r) => r,
            Err(e) => return format!("game window: {e:#}"),
        };
        let focused = game.focused();
        if !focused && !cfg.background {
            was_focused = false;
            if !paused {
                paused = true;
                agent.release_keys(sink);
            }
            update(status, |s| {
                s.message = "paused: game window is not in front (input is not sent)".into()
            });
            if !sleep_checked(u64::from(STEP_MS), stop) {
                return "stopped".into();
            }
            continue;
        }
        paused = false;
        if focused && !was_focused {
            // Ignore the click that brought the game back to the front.
            ignore_input_until = Some(signals.now_ms() + REFOCUS_GRACE_MS);
        }
        was_focused = focused;
        // Keyboard/mouse input only takes over while the game is in front (in the
        // background it is the user working elsewhere); controller use always does.
        // In dry run nothing is sent, so watching must not stop the agent.
        let keyboard = sig
            .user_input_ms
            .filter(|&t| focused && ignore_input_until.is_none_or(|u| t > u));
        if let Some(at_ms) = keyboard.max(sig.pad_input_ms).filter(|_| !cfg.dry_run) {
            agent.handle(Event::UserInput { at_ms }, sink);
        }
        if agent.control().owner() == Owner::Stopped {
            return "stopped by user input".into();
        }
        let t0 = Instant::now();
        let raw = match game.grab(rect) {
            Ok(img) => img,
            Err(e) => return format!("capture: {e:#}"),
        };
        let frame = prepare(raw, &cfg.masks, cfg.image_size);
        let preview = Arc::new(frame.clone());
        agent.set_instruction(&instruction.lock().unwrap_or_else(PoisonError::into_inner));
        let mut clock = StepClock::start();
        let outcome = agent.step(frame, rect, sink, &mut clock, stop, signals.now_ms());
        steps += 1;
        let step_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        let elapsed = started.elapsed().as_secs_f32().max(1e-3);
        update(status, |s| {
            s.preview = Some(preview);
            s.action = agent.last_action().map(str::to_string);
            s.thought = agent.thought().map(str::to_string);
            s.owner = Some(agent.control().owner());
            s.step_ms = step_ms;
            s.steps = steps;
            #[allow(clippy::cast_precision_loss)]
            let hz = steps as f32 / elapsed;
            s.hz = hz;
            s.message = if cfg.dry_run {
                "dry run".into()
            } else {
                "sending input".into()
            };
        });
        if let StepOutcome::Stopped(reason) = outcome {
            return reason;
        }
        // Pace to at most one decision per STEP_MS; slower inference lowers the rate.
        let spent = t0.elapsed().as_millis();
        if spent < u128::from(STEP_MS) {
            let wait = u64::try_from(u128::from(STEP_MS) - spent).unwrap_or(0);
            if !sleep_checked(wait, stop) {
                return "stopped".into();
            }
        }
    }
}

//! One-step agent loop: observe -> infer -> parse -> plan -> execute.
//!
//! Wires [`Control`], a [`Backend`], [`plan_step`] and [`run_plan`] together.
//! Everything fails closed: a backend error, malformed output, an unknown key
//! or a raised stop flag triggers an emergency stop and releases every key.

use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;

use image::RgbImage;

use crate::action;
use crate::backend::{Backend, StepRequest};
use crate::control::{Control, Event};
use crate::executor::{Clock, InputSink, RunOutcome, run_plan};
use crate::input::{ClientRect, Held, plan_step, release_all};

const THOUGHT_START: &str = "<|thought_start|>";
const THOUGHT_END: &str = "<|thought_end|>";
const ACTION_START: &str = "<|action_start|>";
const ACTION_END: &str = "<|action_end|>";

/// Default generation budget: one thought plus one action.
pub const DEFAULT_MAX_TOKENS: u32 = 128;

/// Result of one [`Agent::step`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepOutcome {
    /// The agent does not own the input; nothing was inferred or sent.
    Idle,
    /// One action was executed.
    Acted,
    /// Emergency stop with the reason; all keys were released.
    Stopped(String),
}

/// Splits raw model output into the optional thought and the optional action
/// string (including its start/end tokens).
pub fn split_output(raw: &str) -> (Option<String>, Option<String>) {
    let between = |start: &str, end: &str| {
        let s = raw.find(start)?;
        let e = raw[s..].find(end)? + s;
        Some((s, e + end.len()))
    };
    let thought = between(THOUGHT_START, THOUGHT_END)
        .map(|(s, e)| raw[s + THOUGHT_START.len()..e - THOUGHT_END.len()].trim().to_string());
    let action = between(ACTION_START, ACTION_END).map(|(s, e)| raw[s..e].to_string());
    (thought, action)
}

/// The running agent: backend, ownership state, frame history and held keys.
pub struct Agent<B: Backend> {
    backend: B,
    control: Control,
    history: VecDeque<RgbImage>,
    n_frames: usize,
    instruction: String,
    held: Held,
    thought: Option<String>,
    max_tokens: u32,
}

impl<B: Backend> Agent<B> {
    /// New agent keeping the last `n_frames` frames (the manifest's `frames`).
    pub fn new(backend: B, control: Control, n_frames: usize, instruction: &str) -> Self {
        Self {
            backend,
            control,
            history: VecDeque::with_capacity(n_frames),
            n_frames: n_frames.max(1),
            instruction: instruction.to_string(),
            held: Held::new(),
            thought: None,
            max_tokens: DEFAULT_MAX_TOKENS,
        }
    }

    /// Starts (or restarts) play: clears history and the current thought.
    pub fn start(&mut self, now_ms: u64) {
        self.history.clear();
        self.thought = None;
        self.control.handle(Event::Start { at_ms: now_ms });
    }

    /// Replaces the user instruction (empty = autonomous).
    pub fn set_instruction(&mut self, text: &str) {
        self.instruction = text.to_string();
    }

    /// Applies a control event (user input, F9, F8) and releases keys if required.
    pub fn handle(&mut self, event: Event, sink: &mut dyn InputSink) {
        if self.control.handle(event).release_keys {
            self.release(sink, &Held::new());
        }
    }

    /// Ownership state.
    pub fn control(&self) -> &Control {
        &self.control
    }

    /// The backend (for inspection).
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Keys the agent currently holds.
    pub fn held(&self) -> &Held {
        &self.held
    }

    /// The latest thought; kept until the model emits a new one.
    pub fn thought(&self) -> Option<&str> {
        self.thought.as_deref()
    }

    /// Releases held keys plus `extra` (keys possibly pressed by an interrupted plan).
    fn release(&mut self, sink: &mut dyn InputSink, extra: &Held) {
        let all: Held = self.held.union(extra).copied().collect();
        for ev in release_all(&all) {
            // Best effort: keep releasing the rest even if one send fails.
            let _ = sink.send(ev);
        }
        self.held.clear();
    }

    fn stop(&mut self, reason: String, sink: &mut dyn InputSink, extra: &Held) -> StepOutcome {
        self.control.handle(Event::EmergencyStop);
        self.release(sink, extra);
        StepOutcome::Stopped(reason)
    }

    /// Runs one 200 ms step on a new (already privacy-masked and resized) frame.
    pub fn step(
        &mut self,
        frame: RgbImage,
        rect: ClientRect,
        sink: &mut dyn InputSink,
        clock: &mut dyn Clock,
        stop: &AtomicBool,
        now_ms: u64,
    ) -> StepOutcome {
        self.control.handle(Event::Tick { now_ms });
        if self.history.len() == self.n_frames {
            self.history.pop_front();
        }
        self.history.push_back(frame);
        if !self.control.agent_may_send() {
            return StepOutcome::Idle;
        }

        let req = StepRequest {
            frames: self.history.iter().cloned().collect(),
            instruction: self.instruction.clone(),
            max_tokens: self.max_tokens,
        };
        let none = Held::new();
        let raw = match self.backend.step(&req) {
            Ok(raw) => raw,
            Err(e) => return self.stop(format!("backend: {e:#}"), sink, &none),
        };
        let (thought, action_text) = split_output(&raw);
        if thought.is_some() {
            self.thought = thought;
        }
        let Some(action_text) = action_text else {
            return self.stop(format!("no action in output: {raw:?}"), sink, &none);
        };
        let action = match action::parse(&action_text) {
            Ok(a) => a,
            Err(e) => return self.stop(format!("malformed action: {e}"), sink, &none),
        };
        let (plan, next) = match plan_step(&self.held, &action, rect) {
            Ok(p) => p,
            Err(e) => return self.stop(format!("plan: {e}"), sink, &none),
        };
        match run_plan(&plan, sink, clock, stop) {
            Ok(RunOutcome::Completed) => {
                self.held = next;
                StepOutcome::Acted
            }
            Ok(RunOutcome::Stopped) => self.stop("stop requested".into(), sink, &next),
            Err(e) => self.stop(format!("input: {e:#}"), sink, &next),
        }
    }
}

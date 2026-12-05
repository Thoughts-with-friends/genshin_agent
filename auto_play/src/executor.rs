//! Executes a planned step against an input sink with real or fake time.
//!
//! The stop flag is checked before every event so F8, focus loss or a mode
//! hand-over interrupts within one event. The caller releases held keys
//! (see [`crate::input::release_all`]) after a [`RunOutcome::Stopped`].

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::input::{InputEvent, Timed};

/// Destination of input events (SendInput, a dry-run log, a test recorder).
pub trait InputSink {
    /// Sends one event to the OS (or records it).
    fn send(&mut self, event: InputEvent) -> anyhow::Result<()>;
}

/// Millisecond clock relative to the start of a step.
pub trait Clock {
    /// Milliseconds since the step started.
    fn now_ms(&self) -> u32;
    /// Blocks until `t` milliseconds since the step started.
    fn sleep_until_ms(&mut self, t: u32);
}

/// Wall clock anchored at construction.
pub struct StepClock(Instant);

impl StepClock {
    /// Starts a new step clock now.
    pub fn start() -> Self {
        Self(Instant::now())
    }
}

impl Clock for StepClock {
    fn now_ms(&self) -> u32 {
        self.0.elapsed().as_millis() as u32
    }
    fn sleep_until_ms(&mut self, t: u32) {
        let target = self.0 + Duration::from_millis(u64::from(t));
        let now = Instant::now();
        if target > now {
            std::thread::sleep(target - now);
        }
    }
}

/// How a step run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunOutcome {
    /// All events were sent.
    Completed,
    /// The stop flag was raised; remaining events were not sent.
    Stopped,
}

/// Sends `plan` in time order (stable for equal times), honouring `stop`.
pub fn run_plan(
    plan: &[Timed],
    sink: &mut dyn InputSink,
    clock: &mut dyn Clock,
    stop: &AtomicBool,
) -> anyhow::Result<RunOutcome> {
    let mut ordered: Vec<&Timed> = plan.iter().collect();
    ordered.sort_by_key(|t| t.at_ms);
    for t in ordered {
        if stop.load(Ordering::SeqCst) {
            return Ok(RunOutcome::Stopped);
        }
        clock.sleep_until_ms(t.at_ms);
        if stop.load(Ordering::SeqCst) {
            return Ok(RunOutcome::Stopped);
        }
        sink.send(t.event)?;
    }
    Ok(RunOutcome::Completed)
}

/// Sink that only records events (dry run).
#[derive(Debug, Default)]
pub struct DryRunSink {
    /// Events that would have been sent.
    pub log: Vec<InputEvent>,
}

impl InputSink for DryRunSink {
    fn send(&mut self, event: InputEvent) -> anyhow::Result<()> {
        self.log.push(event);
        Ok(())
    }
}

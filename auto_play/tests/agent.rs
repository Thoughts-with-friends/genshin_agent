use std::sync::atomic::AtomicBool;

use auto_play::agent::{Agent, StepOutcome, split_output};
use auto_play::backend::{Backend, StepRequest};
use auto_play::control::{Control, Mode};
use auto_play::executor::{Clock, DryRunSink};
use auto_play::input::{ClientRect, InputEvent, Key};
use auto_play::prompt::NOOP_ACTION;
use image::RgbImage;

struct Fake {
    outputs: Vec<anyhow::Result<String>>,
    seen_frames: Vec<usize>,
    seen_actions: Vec<Vec<String>>,
}

impl Backend for Fake {
    fn step(&mut self, req: &StepRequest) -> anyhow::Result<String> {
        self.seen_frames.push(req.frames.len());
        self.seen_actions.push(req.past_actions.clone());
        self.outputs.remove(0)
    }
}

struct NoSleep;
impl Clock for NoSleep {
    fn now_ms(&self) -> u32 {
        0
    }
    fn sleep_until_ms(&mut self, _t: u32) {}
}

const RECT: ClientRect = ClientRect {
    left: 0,
    top: 0,
    width: 1280,
    height: 720,
};
const W_HELD: &str = "<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>";

fn frame() -> RgbImage {
    RgbImage::new(4, 4)
}

fn agent(outputs: Vec<anyhow::Result<String>>, mode: Mode) -> Agent<Fake> {
    let mut a = Agent::new(
        Fake {
            outputs,
            seen_frames: vec![],
            seen_actions: vec![],
        },
        Control::new(mode, 1000),
        2,
        "",
    );
    a.start(0);
    a
}

#[test]
fn split_output_extracts_thought_and_action() {
    let raw = format!("<|thought_start|>go north<|thought_end|>{W_HELD}");
    let (thought, action) = split_output(&raw);
    assert_eq!(thought.as_deref(), Some("go north"));
    assert_eq!(action.as_deref(), Some(W_HELD));
    assert_eq!(split_output("garbage"), (None, None));
}

#[test]
fn step_sends_keys_and_keeps_them_held() {
    let mut a = agent(vec![Ok(W_HELD.into())], Mode::Agent);
    let mut sink = DryRunSink::default();
    let out = a.step(
        frame(),
        RECT,
        &mut sink,
        &mut NoSleep,
        &AtomicBool::new(false),
        0,
    );
    assert_eq!(out, StepOutcome::Acted);
    assert_eq!(sink.log, vec![InputEvent::KeyDown(Key::Vk(0x57))]);
    assert!(a.held().contains(&Key::Vk(0x57)));
}

#[test]
fn history_is_capped_at_n_frames() {
    let mut a = agent(
        vec![Ok(W_HELD.into()), Ok(W_HELD.into()), Ok(W_HELD.into())],
        Mode::Agent,
    );
    let mut sink = DryRunSink::default();
    for t in 0..3 {
        a.step(
            frame(),
            RECT,
            &mut sink,
            &mut NoSleep,
            &AtomicBool::new(false),
            t,
        );
    }
    assert_eq!(a.backend().seen_frames, vec![2, 2, 2]); // step 1 is padded to n_frames
    // Each history frame carries the action executed at it, as in training;
    // the padding frame on step 1 carries a no-op.
    let w = W_HELD.to_string();
    assert_eq!(
        a.backend().seen_actions,
        vec![vec![NOOP_ACTION.to_string()], vec![w.clone()], vec![w]]
    );
    assert_eq!(a.last_action(), Some(W_HELD));
}

#[test]
fn frames_the_agent_did_not_act_on_get_noop_actions() {
    let mut a = Agent::new(
        Fake {
            outputs: vec![Ok(W_HELD.into())],
            seen_frames: vec![],
            seen_actions: vec![],
        },
        Control::new(Mode::Copilot, 1000),
        2,
        "",
    );
    a.start(0);
    let mut sink = DryRunSink::default();
    a.handle(auto_play::control::Event::UserInput { at_ms: 0 }, &mut sink);
    assert_eq!(
        a.step(
            frame(),
            RECT,
            &mut sink,
            &mut NoSleep,
            &AtomicBool::new(false),
            100
        ),
        StepOutcome::Idle
    );
    a.step(
        frame(),
        RECT,
        &mut sink,
        &mut NoSleep,
        &AtomicBool::new(false),
        5000,
    );
    assert_eq!(
        a.backend().seen_actions,
        vec![vec![auto_play::prompt::NOOP_ACTION.to_string()]]
    );
}

#[test]
fn malformed_output_stops_and_releases() {
    let mut a = agent(vec![Ok(W_HELD.into()), Ok("nonsense".into())], Mode::Agent);
    let mut sink = DryRunSink::default();
    a.step(
        frame(),
        RECT,
        &mut sink,
        &mut NoSleep,
        &AtomicBool::new(false),
        0,
    );
    let out = a.step(
        frame(),
        RECT,
        &mut sink,
        &mut NoSleep,
        &AtomicBool::new(false),
        200,
    );
    assert!(matches!(out, StepOutcome::Stopped(_)));
    assert_eq!(sink.log.last(), Some(&InputEvent::KeyUp(Key::Vk(0x57))));
    assert!(a.held().is_empty());
    assert!(!a.control().agent_may_send());
}

#[test]
fn backend_error_stops() {
    let mut a = agent(vec![Err(anyhow::anyhow!("down"))], Mode::Agent);
    let mut sink = DryRunSink::default();
    let out = a.step(
        frame(),
        RECT,
        &mut sink,
        &mut NoSleep,
        &AtomicBool::new(false),
        0,
    );
    assert!(matches!(out, StepOutcome::Stopped(_)));
}

#[test]
fn manual_mode_never_calls_backend_or_sends() {
    let mut a = agent(vec![], Mode::Manual);
    let mut sink = DryRunSink::default();
    let out = a.step(
        frame(),
        RECT,
        &mut sink,
        &mut NoSleep,
        &AtomicBool::new(false),
        0,
    );
    assert_eq!(out, StepOutcome::Idle);
    assert!(sink.log.is_empty());
    assert!(a.backend().seen_frames.is_empty());
}

#[test]
fn raised_stop_flag_releases_keys() {
    let mut a = agent(vec![Ok(W_HELD.into())], Mode::Agent);
    let mut sink = DryRunSink::default();
    let out = a.step(
        frame(),
        RECT,
        &mut sink,
        &mut NoSleep,
        &AtomicBool::new(true),
        0,
    );
    assert!(matches!(out, StepOutcome::Stopped(_)));
    assert!(a.held().is_empty());
}

#[test]
fn thought_is_kept_until_replaced() {
    let with_thought = format!("<|thought_start|>find tree<|thought_end|>{W_HELD}");
    let mut a = agent(vec![Ok(with_thought), Ok(W_HELD.into())], Mode::Agent);
    let mut sink = DryRunSink::default();
    a.step(
        frame(),
        RECT,
        &mut sink,
        &mut NoSleep,
        &AtomicBool::new(false),
        0,
    );
    a.step(
        frame(),
        RECT,
        &mut sink,
        &mut NoSleep,
        &AtomicBool::new(false),
        200,
    );
    assert_eq!(a.thought(), Some("find tree"));
}

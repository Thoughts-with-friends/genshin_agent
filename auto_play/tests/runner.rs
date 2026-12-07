//! Play loop with a fake game, fake signals and a scripted backend.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use auto_play::agent::Agent;
use auto_play::backend::{Backend, StepRequest};
use auto_play::control::{Control, Mode, Owner};
use auto_play::executor::DryRunSink;
use auto_play::hooks::Signals;
use auto_play::input::{ClientRect, InputEvent, Key};
use auto_play::privacy::PrivacyMasks;
use auto_play::runner::{GameSource, RunConfig, SharedStatus, SignalSource, run};
use image::{Rgb, RgbImage};

const W_HELD: &str = "<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>";

struct Echo {
    instructions: Vec<String>,
    sizes: Vec<(u32, u32)>,
    first_pixel: Vec<[u8; 3]>,
}

impl Backend for Echo {
    fn step(&mut self, req: &StepRequest) -> anyhow::Result<String> {
        self.instructions.push(req.instruction.clone());
        let last = req.frames.last().unwrap();
        self.sizes.push(last.dimensions());
        self.first_pixel.push(last.get_pixel(0, 0).0);
        Ok(W_HELD.into())
    }
}

/// `focused` is consumed one value per focus check; the last value repeats.
struct Game {
    focused: std::cell::RefCell<Vec<bool>>,
}

impl GameSource for Game {
    fn rect(&self) -> anyhow::Result<ClientRect> {
        Ok(ClientRect {
            left: 0,
            top: 0,
            width: 1280,
            height: 720,
        })
    }
    fn focused(&self) -> bool {
        let mut f = self.focused.borrow_mut();
        if f.len() > 1 { f.remove(0) } else { f.first().copied().unwrap_or(true) }
    }
    fn grab(&mut self, _rect: ClientRect) -> anyhow::Result<RgbImage> {
        Ok(RgbImage::from_pixel(1280, 720, Rgb([200, 200, 200])))
    }
}

struct Script(Vec<Signals>);

impl SignalSource for Script {
    fn poll(&mut self) -> Signals {
        if self.0.is_empty() {
            Signals::default()
        } else {
            self.0.remove(0)
        }
    }
    fn now_ms(&self) -> u64 {
        0
    }
}

fn masks() -> PrivacyMasks {
    PrivacyMasks::from_toml(
        "verified = false\n[[mask]]\nname = \"corner\"\nrect = [0, 0, 64, 64]\n",
    )
    .unwrap()
}

fn cfg(dry_run: bool, max_steps: u64) -> RunConfig {
    RunConfig {
        dry_run,
        countdown_ms: 0,
        image_size: [640, 360],
        masks: masks(),
        max_steps: Some(max_steps),
        background: false,
    }
}

fn agent(mode: Mode) -> Agent<Echo> {
    Agent::new(
        Echo {
            instructions: vec![],
            sizes: vec![],
            first_pixel: vec![],
        },
        Control::new(mode, 1000),
        2,
        "",
    )
}

fn status() -> SharedStatus {
    Arc::new(Mutex::new(Default::default()))
}

#[test]
fn dry_run_masks_resizes_and_publishes_status() {
    let mut a = agent(Mode::Agent);
    let mut sink = DryRunSink::default();
    let st = status();
    let instruction = Mutex::new("open the chest".to_string());
    let reason = run(
        &mut a,
        &mut Game { focused: vec![].into() },
        &mut Script(vec![]),
        &mut sink,
        &cfg(true, 3),
        &instruction,
        &st,
        &AtomicBool::new(false),
    );
    assert_eq!(reason, "finished");
    let b = a.backend();
    assert_eq!(b.sizes, vec![(640, 360); 3]);
    assert_eq!(
        b.first_pixel[0],
        [0, 0, 0],
        "privacy mask applied before the model sees the frame"
    );
    assert_eq!(b.instructions[0], "open the chest");
    let s = st.lock().unwrap();
    assert!(!s.running);
    assert_eq!(s.steps, 3);
    assert_eq!(s.action.as_deref(), Some(W_HELD));
    assert_eq!(s.preview.as_ref().unwrap().dimensions(), (640, 360));
    // The run ends with every key released.
    assert_eq!(sink.log.last(), Some(&InputEvent::KeyUp(Key::Vk(0x57))));
    assert!(a.held().is_empty());
}

#[test]
fn f8_stops_before_any_step() {
    let mut a = agent(Mode::Agent);
    let sig = Signals {
        f8: true,
        ..Signals::default()
    };
    let reason = run(
        &mut a,
        &mut Game { focused: vec![].into() },
        &mut Script(vec![Signals::default(), sig]),
        &mut DryRunSink::default(),
        &cfg(true, 10),
        &Mutex::default(),
        &status(),
        &AtomicBool::new(false),
    );
    assert_eq!(reason, "F8 emergency stop");
    assert!(a.backend().sizes.is_empty());
}

#[test]
fn focus_loss_pauses_and_releases_keys_then_resumes() {
    // Focused step (W held), then the game goes to the background, then back.
    let user = Signals {
        user_input_ms: Some(0),
        ..Signals::default()
    };
    for dry_run in [false, true] {
        let mut a = agent(Mode::Agent);
        let mut sink = DryRunSink::default();
        let reason = run(
            &mut a,
            &mut Game {
                focused: vec![true, false, false, true].into(),
            },
            // Physical input while paused (using this app) and the focusing
            // click must not count as taking over.
            // (The first signal is drained after the countdown.)
            &mut Script(vec![Signals::default(), Signals::default(), user, user, user]),
            &mut sink,
            &cfg(dry_run, 2),
            &Mutex::default(),
            &status(),
            &AtomicBool::new(false),
        );
        assert_eq!(reason, "finished", "dry_run={dry_run}");
        assert_eq!(a.backend().sizes.len(), 2);
        let first_up = sink.log.iter().position(|e| *e == InputEvent::KeyUp(Key::Vk(0x57)));
        let second_down = sink
            .log
            .iter()
            .enumerate()
            .filter(|(_, e)| **e == InputEvent::KeyDown(Key::Vk(0x57)))
            .nth(1)
            .map(|(i, _)| i);
        // W is released on focus loss, before the next step presses it again.
        assert!(first_up.is_some() && first_up < second_down, "{:?}", sink.log);
    }
}

#[test]
fn background_mode_plays_unfocused_and_only_pads_take_over() {
    let keyboard = Signals {
        user_input_ms: Some(0),
        ..Signals::default()
    };
    // Game in the background, user typing elsewhere: keeps playing.
    let mut a = agent(Mode::Agent);
    let reason = run(
        &mut a,
        &mut Game { focused: vec![false].into() },
        &mut Script(vec![Signals::default(), keyboard, keyboard]),
        &mut DryRunSink::default(),
        &RunConfig { background: true, ..cfg(false, 2) },
        &Mutex::default(),
        &status(),
        &AtomicBool::new(false),
    );
    assert_eq!(reason, "finished");
    assert_eq!(a.backend().sizes.len(), 2);

    // A physical controller takes over even in the background.
    let pad = Signals {
        pad_input_ms: Some(0),
        ..Signals::default()
    };
    let mut a = agent(Mode::Agent);
    let reason = run(
        &mut a,
        &mut Game { focused: vec![false].into() },
        &mut Script(vec![Signals::default(), pad]),
        &mut DryRunSink::default(),
        &RunConfig { background: true, ..cfg(false, 2) },
        &Mutex::default(),
        &status(),
        &AtomicBool::new(false),
    );
    assert_eq!(reason, "stopped by user input");
}

#[test]
fn physical_input_stops_agent_mode_only_when_sending() {
    let user = Signals {
        user_input_ms: Some(0),
        ..Signals::default()
    };
    let mut a = agent(Mode::Agent);
    let reason = run(
        &mut a,
        &mut Game { focused: vec![].into() },
        &mut Script(vec![Signals::default(), user]),
        &mut DryRunSink::default(),
        &cfg(false, 5),
        &Mutex::default(),
        &status(),
        &AtomicBool::new(false),
    );
    assert_eq!(reason, "stopped by user input");

    let mut a = agent(Mode::Agent);
    let reason = run(
        &mut a,
        &mut Game { focused: vec![].into() },
        &mut Script(vec![Signals::default(), user]),
        &mut DryRunSink::default(),
        &cfg(true, 2),
        &Mutex::default(),
        &status(),
        &AtomicBool::new(false),
    );
    assert_eq!(reason, "finished");
}

#[test]
fn manual_mode_never_infers() {
    let mut a = agent(Mode::Manual);
    let st = status();
    let reason = run(
        &mut a,
        &mut Game { focused: vec![].into() },
        &mut Script(vec![]),
        &mut DryRunSink::default(),
        &cfg(true, 2),
        &Mutex::default(),
        &st,
        &AtomicBool::new(false),
    );
    assert_eq!(reason, "finished");
    assert!(a.backend().sizes.is_empty());
    assert_eq!(st.lock().unwrap().owner, Some(Owner::Stopped));
}

#[test]
fn stop_flag_ends_the_countdown() {
    let mut a = agent(Mode::Agent);
    let mut c = cfg(true, 10);
    c.countdown_ms = 5000;
    let reason = run(
        &mut a,
        &mut Game { focused: vec![].into() },
        &mut Script(vec![]),
        &mut DryRunSink::default(),
        &c,
        &Mutex::default(),
        &status(),
        &AtomicBool::new(true),
    );
    assert_eq!(reason, "stopped");
}

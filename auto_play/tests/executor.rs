//! Plan execution: ordering, timing and emergency stop (fake clock + recording sink).

use std::sync::atomic::{AtomicBool, Ordering};

use auto_play::executor::{Clock, InputSink, RunOutcome, run_plan};
use auto_play::input::{InputEvent, Key, Timed};

#[derive(Default)]
struct FakeClock {
    now: u32,
    sleeps: Vec<u32>,
}
impl Clock for FakeClock {
    fn now_ms(&self) -> u32 {
        self.now
    }
    fn sleep_until_ms(&mut self, t: u32) {
        self.sleeps.push(t);
        self.now = self.now.max(t);
    }
}

#[derive(Default)]
struct Rec {
    sent: Vec<InputEvent>,
}
impl InputSink for Rec {
    fn send(&mut self, e: InputEvent) -> anyhow::Result<()> {
        self.sent.push(e);
        Ok(())
    }
}

fn plan() -> Vec<Timed> {
    let k = |c| Key::Vk(c);
    vec![
        Timed {
            at_ms: 67,
            event: InputEvent::KeyUp(k(0x57)),
        },
        Timed {
            at_ms: 0,
            event: InputEvent::KeyDown(k(0x57)),
        },
        Timed {
            at_ms: 33,
            event: InputEvent::KeyDown(k(0x20)),
        },
    ]
}

#[test]
fn runs_in_time_order_and_waits() {
    let (mut c, mut s, stop) = (FakeClock::default(), Rec::default(), AtomicBool::new(false));
    assert_eq!(
        run_plan(&plan(), &mut s, &mut c, &stop).unwrap(),
        RunOutcome::Completed
    );
    assert_eq!(
        s.sent,
        vec![
            InputEvent::KeyDown(Key::Vk(0x57)),
            InputEvent::KeyDown(Key::Vk(0x20)),
            InputEvent::KeyUp(Key::Vk(0x57)),
        ]
    );
    assert_eq!(c.sleeps, vec![0, 33, 67]);
}

#[test]
fn stop_flag_halts_before_next_event() {
    let (mut c, mut s, stop) = (FakeClock::default(), Rec::default(), AtomicBool::new(true));
    assert_eq!(
        run_plan(&plan(), &mut s, &mut c, &stop).unwrap(),
        RunOutcome::Stopped
    );
    assert!(s.sent.is_empty());
    let _ = stop.load(Ordering::SeqCst);
}

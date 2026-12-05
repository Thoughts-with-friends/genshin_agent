//! Control ownership across Agent / Manual / Copilot modes.

use auto_play::control::{Control, Event, Mode, Owner};

#[test]
fn starts_stopped_until_start() {
    let c = Control::new(Mode::Agent, 1500);
    assert_eq!(c.owner(), Owner::Stopped);
    assert!(!c.agent_may_send());
}

#[test]
fn agent_mode_pauses_on_user_input_and_needs_restart() {
    let mut c = Control::new(Mode::Agent, 1500);
    c.handle(Event::Start { at_ms: 0 });
    assert!(c.agent_may_send());
    assert!(c.handle(Event::UserInput { at_ms: 100 }).release_keys);
    assert_eq!(c.owner(), Owner::Stopped);
    c.handle(Event::Tick { now_ms: 10_000 });
    assert_eq!(c.owner(), Owner::Stopped); // no auto-resume in Agent mode
}

#[test]
fn manual_mode_never_lets_agent_send() {
    let mut c = Control::new(Mode::Manual, 1500);
    c.handle(Event::Start { at_ms: 0 });
    assert_eq!(c.owner(), Owner::User);
    c.handle(Event::Tick { now_ms: 60_000 });
    c.handle(Event::ToggleF9 { at_ms: 60_001 });
    assert!(!c.agent_may_send());
}

#[test]
fn copilot_hands_over_on_input_and_resumes_after_idle() {
    let mut c = Control::new(Mode::Copilot, 1500);
    c.handle(Event::Start { at_ms: 0 });
    assert_eq!(c.owner(), Owner::Agent);
    assert!(c.handle(Event::UserInput { at_ms: 1000 }).release_keys);
    assert_eq!(c.owner(), Owner::User);
    c.handle(Event::UserInput { at_ms: 2000 });
    c.handle(Event::Tick { now_ms: 3400 });
    assert_eq!(c.owner(), Owner::User); // 1400 ms idle
    c.handle(Event::Tick { now_ms: 3500 });
    assert_eq!(c.owner(), Owner::Agent); // 1500 ms idle
}

#[test]
fn copilot_f9_pins_user_until_f9_again() {
    let mut c = Control::new(Mode::Copilot, 1500);
    c.handle(Event::Start { at_ms: 0 });
    assert!(c.handle(Event::ToggleF9 { at_ms: 10 }).release_keys);
    assert_eq!(c.owner(), Owner::User);
    c.handle(Event::Tick { now_ms: 100_000 });
    assert_eq!(c.owner(), Owner::User); // pinned: no idle resume
    c.handle(Event::ToggleF9 { at_ms: 100_001 });
    assert_eq!(c.owner(), Owner::Agent);
}

#[test]
fn emergency_stop_wins_in_every_mode() {
    for mode in [Mode::Agent, Mode::Manual, Mode::Copilot] {
        let mut c = Control::new(mode, 1500);
        c.handle(Event::Start { at_ms: 0 });
        assert!(c.handle(Event::EmergencyStop).release_keys);
        assert_eq!(c.owner(), Owner::Stopped);
        c.handle(Event::Tick { now_ms: 100_000 });
        c.handle(Event::ToggleF9 { at_ms: 100_001 });
        assert_eq!(c.owner(), Owner::Stopped);
    }
}

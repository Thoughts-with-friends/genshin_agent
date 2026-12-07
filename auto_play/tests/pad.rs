//! Keyboard/mouse events -> virtual pad state (controller output mode).

use auto_play::controller::{ControllerMap, PadButton};
use auto_play::input::{InputEvent, key_from_name};
use auto_play::pad::{LOOK_HOLD_MS, PadMapper, from_raw, pad_active, to_raw};

fn mapper() -> PadMapper {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../spec/controller_map.toml")).unwrap();
    PadMapper::new(&ControllerMap::from_toml(&text).unwrap())
}

fn down(name: &str) -> InputEvent {
    InputEvent::KeyDown(key_from_name(name).unwrap())
}

fn up(name: &str) -> InputEvent {
    InputEvent::KeyUp(key_from_name(name).unwrap())
}

#[test]
fn movement_keys_drive_the_left_stick() {
    let mut m = mapper();
    m.apply(down("W"), 0);
    assert_eq!((m.state(0).lx, m.state(0).ly), (0.0, 1.0));
    m.apply(down("D"), 0);
    let s = m.state(0);
    assert!((s.lx - s.ly).abs() < 1e-6 && (s.lx.hypot(s.ly) - 1.0).abs() < 1e-6);
    m.apply(up("W"), 0);
    m.apply(up("D"), 0);
    assert_eq!((m.state(0).lx, m.state(0).ly), (0.0, 0.0));
}

#[test]
fn mapped_keys_press_buttons_and_triggers() {
    let mut m = mapper();
    m.apply(down("Space"), 0); // A = jump
    m.apply(down("LB"), 0); // mouse left -> X = normal attack
    m.apply(down("RB"), 0); // mouse right -> LT = aim
    let s = m.state(0);
    assert!(s.buttons.contains(&PadButton::A) && s.buttons.contains(&PadButton::X));
    assert!((s.lt - 1.0).abs() < 1e-6);
    m.apply(up("Space"), 0);
    assert!(!m.state(0).buttons.contains(&PadButton::A));
    assert_eq!(m.skipped, 0);
}

#[test]
fn camera_step_deflects_the_right_stick_briefly() {
    let mut m = mapper();
    m.apply(InputEvent::MouseMoveRel { dx: 20, dy: 12 }, 100);
    let s = m.state(100);
    assert!((s.rx - 0.5).abs() < 1e-6, "{s:?}"); // 20 / look_dx_per_chunk 40
    assert!((s.ry + 0.5).abs() < 1e-6, "{s:?}"); // mouse down = stick down
    let later = m.state(100 + LOOK_HOLD_MS);
    assert_eq!((later.rx, later.ry), (0.0, 0.0));
}

#[test]
fn pad_less_events_are_skipped() {
    let mut m = mapper();
    m.apply(InputEvent::MouseMoveAbs { x: 1, y: 1 }, 0);
    m.apply(InputEvent::Wheel(1), 0);
    m.apply(down("T"), 0); // not in the map
    assert_eq!(m.skipped, 3);
    assert!(!pad_active(&m.state(0)));
}

#[test]
fn reset_releases_everything() {
    let mut m = mapper();
    m.apply(down("W"), 0);
    m.apply(down("E"), 0);
    m.apply(InputEvent::MouseMoveRel { dx: 40, dy: 0 }, 0);
    m.reset();
    assert!(!pad_active(&m.state(0)));
}

#[test]
fn raw_report_round_trips() {
    let mut m = mapper();
    m.apply(down("W"), 0);
    m.apply(down("E"), 0);
    let s = m.state(0);
    let back = from_raw(to_raw(&s));
    assert_eq!(back.buttons, s.buttons);
    assert!((back.ly - 1.0).abs() < 1e-3 && pad_active(&back));
}

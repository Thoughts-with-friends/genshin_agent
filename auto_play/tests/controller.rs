//! Gamepad samples -> keyboard/mouse action tokens (spec/controller_map.toml).

use auto_play::action::parse;
use auto_play::controller::{ControllerMap, PadButton, PadState, action_from_samples};

fn map() -> ControllerMap {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../spec/controller_map.toml");
    ControllerMap::from_toml(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn idle() -> PadState {
    PadState::default()
}

#[test]
fn spec_map_loads_and_is_unverified_draft() {
    assert!(!map().verified);
}

#[test]
fn left_stick_maps_to_wasd_with_deadzone() {
    let m = map();
    let up = PadState {
        lx: 0.0,
        ly: 1.0,
        ..idle()
    };
    let up_right = PadState {
        lx: 0.8,
        ly: 0.8,
        ..idle()
    };
    let drift = PadState {
        lx: 0.1,
        ly: 0.2,
        ..idle()
    };
    assert_eq!(m.chunk_keys(&up), vec!["W"]);
    assert_eq!(m.chunk_keys(&up_right), vec!["W", "D"]);
    assert!(m.chunk_keys(&drift).is_empty());
}

#[test]
fn buttons_and_triggers_map_to_keys() {
    let m = map();
    let s = PadState {
        buttons: [PadButton::A, PadButton::X].into(),
        lt: 0.9,
        ..idle()
    };
    let keys = m.chunk_keys(&s);
    assert!(
        keys.contains(&"Space".to_string())
            && keys.contains(&"LB".to_string())
            && keys.contains(&"RB".to_string())
    );
}

#[test]
fn at_most_four_keys_movement_first() {
    let m = map();
    let s = PadState {
        ly: 1.0,
        lx: 1.0,
        buttons: [PadButton::A, PadButton::B, PadButton::X, PadButton::Y].into(),
        ..idle()
    };
    let keys = m.chunk_keys(&s);
    assert_eq!(keys.len(), 4);
    assert_eq!(&keys[..2], &["W", "D"]);
}

#[test]
fn right_stick_accumulates_quantized_camera_delta() {
    let m = map();
    let look = PadState {
        rx: 1.0,
        ry: 1.0,
        ..idle()
    };
    let a = action_from_samples(
        &m,
        &[
            look.clone(),
            look.clone(),
            look.clone(),
            look.clone(),
            look.clone(),
            look,
        ],
    );
    assert!(!a.absolute);
    assert_eq!(a.x % 5, 0);
    assert_eq!(a.y % 4, 0);
    assert_eq!(a.x, 240); // 6 * 40
    assert_eq!(a.y, -144); // stick up = look up = negative dY
    assert_eq!(parse(&a.to_string()).unwrap(), a);
}

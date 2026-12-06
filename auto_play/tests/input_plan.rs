//! Action -> timed input event plan (pure logic, no OS calls).

use auto_play::action::parse;
use auto_play::input::{ClientRect, Held, InputEvent, Key, MouseButton, key_from_name, plan_step};

const RECT: ClientRect = ClientRect {
    left: 100,
    top: 50,
    width: 1920,
    height: 1080,
};

fn events(raw: &str, held: &Held) -> (Vec<(u32, InputEvent)>, Held) {
    let (plan, next) = plan_step(held, &parse(raw).unwrap(), RECT).unwrap();
    (plan.into_iter().map(|t| (t.at_ms, t.event)).collect(), next)
}

#[test]
fn key_names_follow_lumine_runner() {
    assert_eq!(key_from_name("W"), Some(Key::Vk(0x57)));
    assert_eq!(key_from_name("one"), Some(Key::Vk(0x31)));
    assert_eq!(key_from_name("One"), Some(Key::Vk(0x70))); // F1
    assert_eq!(key_from_name("Twelve"), Some(Key::Vk(0x7B))); // F12
    assert_eq!(key_from_name("Caps"), Some(Key::Vk(0x14)));
    assert_eq!(key_from_name("LB"), Some(Key::Mouse(MouseButton::Left)));
    assert_eq!(key_from_name("MB"), Some(Key::Mouse(MouseButton::Middle)));
    assert_eq!(key_from_name("Nope"), None);
}

#[test]
fn keys_pressed_and_released_on_chunk_boundaries() {
    let raw = "<|action_start|>0 0 0 ; W ; W ; W Space ; W ;  ; <|action_end|>";
    let (ev, held) = events(raw, &Held::default());
    let w = key_from_name("W").unwrap();
    let sp = key_from_name("Space").unwrap();
    assert!(ev.contains(&(0, InputEvent::KeyDown(w))));
    assert!(ev.contains(&(67, InputEvent::KeyDown(sp))));
    assert!(ev.contains(&(100, InputEvent::KeyUp(sp))));
    assert!(ev.contains(&(133, InputEvent::KeyUp(w))));
    assert_eq!(
        ev.iter()
            .filter(|(_, e)| *e == InputEvent::KeyDown(w))
            .count(),
        1
    );
    assert!(held.is_empty());
}

#[test]
fn held_keys_carry_into_next_step() {
    let raw = "<|action_start|>0 0 0 ;  ;  ;  ;  ;  ; W<|action_end|>";
    let (_, held) = events(raw, &Held::default());
    let w = key_from_name("W").unwrap();
    assert!(held.contains(&w));
    let (ev, _) = events(
        "<|action_start|>0 0 0 ; W ;  ;  ;  ;  ; <|action_end|>",
        &held,
    );
    assert!(!ev.contains(&(0, InputEvent::KeyDown(w)))); // already down
    assert!(ev.contains(&(33, InputEvent::KeyUp(w))));
}

#[test]
fn relative_move_split_across_chunks_sums_exactly() {
    let (ev, _) = events(
        "<|action_start|>-95 44 0 ;  ;  ;  ;  ;  ; <|action_end|>",
        &Held::default(),
    );
    let (mut sx, mut sy, mut n) = (0, 0, 0);
    for (_, e) in &ev {
        if let InputEvent::MouseMoveRel { dx, dy } = e {
            sx += dx;
            sy += dy;
            n += 1;
        }
    }
    assert_eq!((sx, sy), (-95, 44));
    assert_eq!(n, 6);
}

#[test]
fn absolute_maps_1280x720_to_client_rect() {
    let (ev, _) = events(
        "<|action_start|><use_absolute> 640 360 0 ;  ;  ;  ;  ;  ; <|action_end|>",
        &Held::default(),
    );
    assert!(ev.contains(&(
        0,
        InputEvent::MouseMoveAbs {
            x: 100 + 960,
            y: 50 + 540
        }
    )));
    let (ev, _) = events(
        "<|action_start|><use_absolute> 1279 719 0 ;  ;  ;  ;  ;  ; <|action_end|>",
        &Held::default(),
    );
    assert!(ev.contains(&(
        0,
        InputEvent::MouseMoveAbs {
            x: 100 + 1918,
            y: 50 + 1078
        }
    )));
}

#[test]
fn wheel_emitted_once_in_notches() {
    let (ev, _) = events(
        "<|action_start|>0 0 -2 ;  ;  ;  ;  ;  ; <|action_end|>",
        &Held::default(),
    );
    assert_eq!(
        ev.iter()
            .filter(|(_, e)| matches!(e, InputEvent::Wheel(_)))
            .count(),
        1
    );
    assert!(ev.contains(&(0, InputEvent::Wheel(-2))));
}

#[test]
fn unknown_key_fails_closed() {
    let a = parse("<|action_start|>0 0 0 ; Bogus ;  ;  ;  ;  ; <|action_end|>").unwrap();
    assert!(plan_step(&Held::default(), &a, RECT).is_err());
}

#[test]
fn release_all_ups_every_held_key() {
    let (_, held) = events(
        "<|action_start|>0 0 0 ;  ;  ;  ;  ;  ; W LB<|action_end|>",
        &Held::default(),
    );
    let ups = auto_play::input::release_all(&held);
    assert_eq!(ups.len(), 2);
    assert!(ups.iter().all(|e| matches!(e, InputEvent::KeyUp(_))));
}

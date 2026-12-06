//! Turns one [`Action`] into a timed plan of OS-level input events.
//!
//! Pure logic only: the plan is executed by a platform layer (SendInput on
//! Windows). Key names follow the Lumine runner: lowercase digit words are the
//! number row, capitalised `One`..`Twelve` are F1..F12, `LB`/`RB`/`MB` are mouse
//! buttons.

use std::collections::BTreeSet;

use crate::action::{Action, N_CHUNKS};

/// Duration of one action step in milliseconds.
pub const STEP_MS: u32 = 200;
/// Wheel delta of one notch (Windows `WHEEL_DELTA`).
pub const WHEEL_DELTA: i32 = 120;
/// Width of the model's absolute coordinate space.
pub const ABS_WIDTH: i32 = 1280;
/// Height of the model's absolute coordinate space.
pub const ABS_HEIGHT: i32 = 720;

/// A mouse button.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MouseButton {
    /// Left button (`LB`).
    Left,
    /// Right button (`RB`).
    Right,
    /// Middle button (`MB`).
    Middle,
}

/// A physical key or mouse button.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Key {
    /// Windows virtual-key code.
    Vk(u16),
    /// Mouse button.
    Mouse(MouseButton),
}

/// One input event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputEvent {
    /// Press a key or button.
    KeyDown(Key),
    /// Release a key or button.
    KeyUp(Key),
    /// Relative mouse motion in raw device units.
    MouseMoveRel {
        /// Horizontal delta.
        dx: i32,
        /// Vertical delta.
        dy: i32,
    },
    /// Absolute cursor target in screen pixels.
    MouseMoveAbs {
        /// Screen X.
        x: i32,
        /// Screen Y.
        y: i32,
    },
    /// Wheel motion in notches (positive = away from the user).
    Wheel(i32),
}

/// An event scheduled relative to the start of the step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timed {
    /// Offset from step start in milliseconds.
    pub at_ms: u32,
    /// The event.
    pub event: InputEvent,
}

/// Game client area in screen pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClientRect {
    /// Screen X of the client area's left edge.
    pub left: i32,
    /// Screen Y of the client area's top edge.
    pub top: i32,
    /// Client width in pixels.
    pub width: i32,
    /// Client height in pixels.
    pub height: i32,
}

/// Keys currently held down, carried between steps.
pub type Held = BTreeSet<Key>;

/// Errors while planning a step.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum PlanError {
    /// The action names a key with no mapping; execution must stop (fail closed).
    #[error("unknown key {0:?}")]
    UnknownKey(String),
}

/// Maps an action key name to a key, or `None` if unknown.
pub fn key_from_name(name: &str) -> Option<Key> {
    const DIGITS: [&str; 10] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    ];
    const FKEYS: [&str; 12] = [
        "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven",
        "Twelve",
    ];
    let named = match name {
        "Esc" => Some(0x1B),
        "Tab" => Some(0x09),
        "Caps" => Some(0x14),
        "Shift" => Some(0x10),
        "Ctrl" => Some(0x11),
        "Alt" => Some(0x12),
        "Space" => Some(0x20),
        "Back" => Some(0x08),
        "Enter" => Some(0x0D),
        "Left" => Some(0x25),
        "Up" => Some(0x26),
        "Right" => Some(0x27),
        "Down" => Some(0x28),
        "LB" => return Some(Key::Mouse(MouseButton::Left)),
        "RB" => return Some(Key::Mouse(MouseButton::Right)),
        "MB" => return Some(Key::Mouse(MouseButton::Middle)),
        _ => None,
    };
    if let Some(vk) = named {
        return Some(Key::Vk(vk));
    }
    if name.len() == 1 && name.as_bytes()[0].is_ascii_uppercase() {
        return Some(Key::Vk(u16::from(name.as_bytes()[0])));
    }
    if let Some(i) = DIGITS.iter().position(|d| *d == name) {
        return Some(Key::Vk(0x30 + i as u16));
    }
    FKEYS
        .iter()
        .position(|f| *f == name)
        .map(|i| Key::Vk(0x70 + i as u16))
}

/// Start offset of chunk `i` within the step (0, 33, 67, 100, 133, 167 ms).
pub fn chunk_start_ms(i: usize) -> u32 {
    ((i as u32 * STEP_MS) as f64 / N_CHUNKS as f64).round() as u32
}

/// Splits `total` into `N_CHUNKS` integer parts that sum exactly to `total`.
fn split(total: i32) -> [i32; N_CHUNKS] {
    let n = N_CHUNKS as i32;
    std::array::from_fn(|i| {
        let i = i as i32;
        total * (i + 1) / n - total * i / n
    })
}

/// Plans one step. `held` is the key state left by the previous step; the
/// returned set is the state this step leaves behind.
pub fn plan_step(
    held: &Held,
    action: &Action,
    rect: ClientRect,
) -> Result<(Vec<Timed>, Held), PlanError> {
    let mut plan = Vec::new();
    let mut push = |at_ms, event| plan.push(Timed { at_ms, event });

    if action.absolute {
        let x = rect.left + action.x * rect.width / ABS_WIDTH;
        let y = rect.top + action.y * rect.height / ABS_HEIGHT;
        push(0, InputEvent::MouseMoveAbs { x, y });
    }
    if action.z != 0 {
        push(0, InputEvent::Wheel(action.z));
    }
    let (dxs, dys) = (split(action.x), split(action.y));

    let mut state = held.clone();
    for (i, chunk) in action.chunks.iter().enumerate() {
        let at = chunk_start_ms(i);
        let want: Held = chunk
            .iter()
            .map(|k| key_from_name(k).ok_or_else(|| PlanError::UnknownKey(k.clone())))
            .collect::<Result<_, _>>()?;
        for k in state.difference(&want) {
            push(at, InputEvent::KeyUp(*k));
        }
        for k in want.difference(&state) {
            push(at, InputEvent::KeyDown(*k));
        }
        if !action.absolute && (dxs[i] != 0 || dys[i] != 0) {
            push(
                at,
                InputEvent::MouseMoveRel {
                    dx: dxs[i],
                    dy: dys[i],
                },
            );
        }
        state = want;
    }
    Ok((plan, state))
}

/// Key-up events for every held key (emergency stop, focus loss, mode hand-over).
pub fn release_all(held: &Held) -> Vec<InputEvent> {
    held.iter().map(|k| InputEvent::KeyUp(*k)).collect()
}

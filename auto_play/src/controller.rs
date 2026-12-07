//! Gamepad state -> keyboard/mouse action tokens, driven by `spec/controller_map.toml`.
//!
//! The model's action space stays keyboard/mouse (dataset and paper format);
//! controller play is converted through this table when recording, and any
//! controller activity counts as user input in Copilot mode.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use crate::action::{Action, MAX_KEYS, N_CHUNKS};
use crate::input::key_from_name;

/// A pad control an action key can be mapped to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PadTarget {
    /// A digital button.
    Button(PadButton),
    /// Left trigger (pulled fully).
    LeftTrigger,
    /// Right trigger (pulled fully).
    RightTrigger,
}

/// Digital gamepad buttons (XInput layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PadButton {
    /// A / cross.
    A,
    /// B / circle.
    B,
    /// X / square.
    X,
    /// Y / triangle.
    Y,
    /// Left bumper.
    LB,
    /// Right bumper.
    RB,
    /// Back / view.
    Back,
    /// Start / menu.
    Start,
    /// D-pad up.
    DPadUp,
    /// D-pad right.
    DPadRight,
    /// D-pad down.
    DPadDown,
    /// D-pad left.
    DPadLeft,
    /// Left stick click.
    LThumb,
    /// Right stick click.
    RThumb,
}

impl PadButton {
    const ALL: [PadButton; 14] = [
        Self::A,
        Self::B,
        Self::X,
        Self::Y,
        Self::LB,
        Self::RB,
        Self::Back,
        Self::Start,
        Self::DPadUp,
        Self::DPadRight,
        Self::DPadDown,
        Self::DPadLeft,
        Self::LThumb,
        Self::RThumb,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::X => "X",
            Self::Y => "Y",
            Self::LB => "LB",
            Self::RB => "RB",
            Self::Back => "Back",
            Self::Start => "Start",
            Self::DPadUp => "DPadUp",
            Self::DPadRight => "DPadRight",
            Self::DPadDown => "DPadDown",
            Self::DPadLeft => "DPadLeft",
            Self::LThumb => "LThumb",
            Self::RThumb => "RThumb",
        }
    }
}

/// One sampled gamepad state. Sticks in `[-1, 1]` (up = +y), triggers in `[0, 1]`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PadState {
    /// Pressed digital buttons.
    pub buttons: BTreeSet<PadButton>,
    /// Left stick X.
    pub lx: f32,
    /// Left stick Y.
    pub ly: f32,
    /// Right stick X.
    pub rx: f32,
    /// Right stick Y.
    pub ry: f32,
    /// Left trigger.
    pub lt: f32,
    /// Right trigger.
    pub rt: f32,
}

#[derive(Debug, Clone, Deserialize)]
struct Sticks {
    trigger_threshold: f32,
    move_deadzone: f32,
    look_deadzone: f32,
    look_dx_per_chunk: f32,
    look_dy_per_chunk: f32,
    invert_y: bool,
}

#[derive(Debug, Deserialize)]
struct RawMap {
    verified: bool,
    buttons: BTreeMap<String, String>,
    sticks: Sticks,
}

/// Errors loading a controller map.
#[derive(Debug, thiserror::Error)]
pub enum MapError {
    /// The TOML could not be parsed.
    #[error("controller map: {0}")]
    Toml(#[from] toml::de::Error),
    /// A button name is not a known gamepad input.
    #[error("unknown gamepad input {0:?}")]
    UnknownButton(String),
    /// A mapped key is not in the action vocabulary.
    #[error("unknown action key {0:?}")]
    UnknownKey(String),
}

/// Validated gamepad -> action-key table.
#[derive(Debug, Clone)]
pub struct ControllerMap {
    /// `false` until the layout was checked in-game.
    pub verified: bool,
    buttons: BTreeMap<PadButton, String>,
    lt: Option<String>,
    rt: Option<String>,
    sticks: Sticks,
}

impl ControllerMap {
    /// Parses and validates `spec/controller_map.toml` content.
    pub fn from_toml(text: &str) -> Result<Self, MapError> {
        let raw: RawMap = toml::from_str(text)?;
        let mut buttons = BTreeMap::new();
        let (mut lt, mut rt) = (None, None);
        for (input, key) in raw.buttons {
            if key_from_name(&key).is_none() {
                return Err(MapError::UnknownKey(key));
            }
            match input.as_str() {
                "LT" => lt = Some(key),
                "RT" => rt = Some(key),
                name => {
                    let b = PadButton::ALL
                        .into_iter()
                        .find(|b| b.name() == name)
                        .ok_or_else(|| MapError::UnknownButton(name.to_string()))?;
                    buttons.insert(b, key);
                }
            }
        }
        Ok(Self {
            verified: raw.verified,
            buttons,
            lt,
            rt,
            sticks: raw.sticks,
        })
    }

    /// Pad control that produces each mapped action key (the table read backwards).
    pub fn key_targets(&self) -> Vec<(String, PadTarget)> {
        let mut out: Vec<(String, PadTarget)> = self
            .buttons
            .iter()
            .map(|(b, k)| (k.clone(), PadTarget::Button(*b)))
            .collect();
        out.extend(self.lt.iter().map(|k| (k.clone(), PadTarget::LeftTrigger)));
        out.extend(self.rt.iter().map(|k| (k.clone(), PadTarget::RightTrigger)));
        out
    }

    /// Camera delta per 33 ms chunk at full right-stick deflection, and whether Y is inverted.
    pub const fn look_scale(&self) -> (f32, f32, bool) {
        (
            self.sticks.look_dx_per_chunk,
            self.sticks.look_dy_per_chunk,
            self.sticks.invert_y,
        )
    }

    /// Keys held during one 33 ms chunk: movement first, then buttons, at most four.
    pub fn chunk_keys(&self, s: &PadState) -> Vec<String> {
        let dz = self.sticks.move_deadzone;
        let mut keys: Vec<String> = Vec::new();
        let mut add = |k: &str| {
            if !keys.iter().any(|x| x == k) {
                keys.push(k.to_string());
            }
        };
        if s.ly > dz {
            add("W");
        } else if s.ly < -dz {
            add("S");
        }
        if s.lx > dz {
            add("D");
        } else if s.lx < -dz {
            add("A");
        }
        for (b, key) in &self.buttons {
            if s.buttons.contains(b) {
                add(key);
            }
        }
        let th = self.sticks.trigger_threshold;
        for (value, key) in [(s.lt, &self.lt), (s.rt, &self.rt)] {
            if let Some(key) = key.as_deref().filter(|_| value >= th) {
                add(key);
            }
        }
        keys.truncate(MAX_KEYS);
        keys
    }

    /// Camera delta contributed by one chunk (before quantization).
    pub fn chunk_look(&self, s: &PadState) -> (f32, f32) {
        let dz = self.sticks.look_deadzone;
        let gate = |v: f32| if v.abs() > dz { v } else { 0.0 };
        let sign = if self.sticks.invert_y { 1.0 } else { -1.0 };
        (
            gate(s.rx) * self.sticks.look_dx_per_chunk,
            sign * gate(s.ry) * self.sticks.look_dy_per_chunk,
        )
    }
}

/// Rounds to the dataset quantization (dX step 5 in ±995, dY step 4 in ±996).
fn quantize(v: f32, step: i32, limit: i32) -> i32 {
    ((v / step as f32).round() as i32 * step).clamp(-limit, limit)
}

/// Builds one camera-mode action from six 33 ms gamepad samples.
pub fn action_from_samples(map: &ControllerMap, samples: &[PadState; N_CHUNKS]) -> Action {
    let (mut dx, mut dy) = (0.0, 0.0);
    for s in samples {
        let (x, y) = map.chunk_look(s);
        dx += x;
        dy += y;
    }
    Action {
        absolute: false,
        x: quantize(dx, 5, 995),
        y: quantize(dy, 4, 996),
        z: 0,
        chunks: std::array::from_fn(|i| map.chunk_keys(&samples[i])),
    }
}

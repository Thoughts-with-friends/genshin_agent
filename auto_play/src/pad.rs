//! Controller output: the agent's keyboard/mouse events played on a virtual
//! Xbox 360 pad (ViGEmBus), and physical pads as user input for Copilot.
//!
//! The model's action space stays keyboard/mouse. [`PadMapper`] turns the
//! executor's events into a pad state using `spec/controller_map.toml` read
//! backwards: W/A/S/D move the left stick, mapped keys press buttons or
//! triggers, and each 33 ms mouse step deflects the right stick for that chunk
//! (the camera speed per deflection is `look_*_per_chunk`). Absolute cursor
//! moves (menu clicks), the wheel and unmapped keys cannot be played on a pad
//! and are counted as skipped.

use std::collections::{BTreeMap, BTreeSet};

use crate::controller::{ControllerMap, PadButton, PadState, PadTarget};
use crate::input::{InputEvent, Key, key_from_name};

/// The right stick returns to centre this long after the last camera step.
pub const LOOK_HOLD_MS: u64 = 40;

/// Keyboard/mouse events -> pad state.
#[derive(Debug, Clone)]
pub struct PadMapper {
    targets: BTreeMap<Key, PadTarget>,
    movement: [(Key, f32, f32); 4],
    look: (f32, f32, bool),
    held: BTreeSet<Key>,
    right: (f32, f32),
    right_until_ms: u64,
    /// Events that have no pad equivalent.
    pub skipped: u64,
}

impl PadMapper {
    /// Builds the reverse table; unknown key names in the map are ignored.
    pub fn new(map: &ControllerMap) -> Self {
        let targets = map
            .key_targets()
            .into_iter()
            .filter_map(|(name, t)| key_from_name(&name).map(|k| (k, t)))
            .collect();
        let key = |n| key_from_name(n).expect("movement key");
        Self {
            targets,
            movement: [
                (key("W"), 0.0, 1.0),
                (key("S"), 0.0, -1.0),
                (key("A"), -1.0, 0.0),
                (key("D"), 1.0, 0.0),
            ],
            look: map.look_scale(),
            held: BTreeSet::new(),
            right: (0.0, 0.0),
            right_until_ms: 0,
            skipped: 0,
        }
    }

    /// Applies one event at `now_ms` (any monotonic millisecond clock).
    pub fn apply(&mut self, event: InputEvent, now_ms: u64) {
        match event {
            InputEvent::KeyDown(k) => {
                if self.known(k) {
                    self.held.insert(k);
                } else {
                    self.skipped += 1;
                }
            }
            InputEvent::KeyUp(k) => {
                self.held.remove(&k);
            }
            InputEvent::MouseMoveRel { dx, dy } => {
                let (sx, sy, invert) = self.look;
                let sign = if invert { 1.0 } else { -1.0 };
                #[allow(clippy::cast_precision_loss)]
                let (x, y) = (dx as f32 / sx, sign * dy as f32 / sy);
                self.right = (x.clamp(-1.0, 1.0), y.clamp(-1.0, 1.0));
                self.right_until_ms = now_ms + LOOK_HOLD_MS;
            }
            InputEvent::MouseMoveAbs { .. } | InputEvent::Wheel(_) => self.skipped += 1,
        }
    }

    fn known(&self, k: Key) -> bool {
        self.targets.contains_key(&k) || self.movement.iter().any(|m| m.0 == k)
    }

    /// Pad state at `now_ms`; the right stick re-centres after [`LOOK_HOLD_MS`].
    pub fn state(&self, now_ms: u64) -> PadState {
        let mut s = PadState::default();
        let (mut lx, mut ly) = (0.0_f32, 0.0_f32);
        for (k, x, y) in self.movement {
            if self.held.contains(&k) {
                lx += x;
                ly += y;
            }
        }
        let len = lx.hypot(ly);
        if len > 1.0 {
            (lx, ly) = (lx / len, ly / len);
        }
        (s.lx, s.ly) = (lx, ly);
        if now_ms < self.right_until_ms {
            (s.rx, s.ry) = self.right;
        }
        for k in &self.held {
            match self.targets.get(k) {
                Some(PadTarget::Button(b)) => {
                    s.buttons.insert(*b);
                }
                Some(PadTarget::LeftTrigger) => s.lt = 1.0,
                Some(PadTarget::RightTrigger) => s.rt = 1.0,
                None => {}
            }
        }
        s
    }

    /// Releases everything (stop, hand-over).
    pub fn reset(&mut self) {
        self.held.clear();
        self.right_until_ms = 0;
    }
}

/// Whether a physical pad state is more than resting noise.
pub fn pad_active(s: &PadState) -> bool {
    const STICK: f32 = 0.3;
    const TRIGGER: f32 = 0.5;
    !s.buttons.is_empty()
        || [s.lx, s.ly, s.rx, s.ry].iter().any(|v| v.abs() > STICK)
        || s.lt > TRIGGER
        || s.rt > TRIGGER
}

/// XInput button bits in [`PadButton`] order.
pub const XINPUT_BUTTONS: [(PadButton, u16); 14] = [
    (PadButton::A, 0x1000),
    (PadButton::B, 0x2000),
    (PadButton::X, 0x4000),
    (PadButton::Y, 0x8000),
    (PadButton::LB, 0x0100),
    (PadButton::RB, 0x0200),
    (PadButton::Back, 0x0020),
    (PadButton::Start, 0x0010),
    (PadButton::DPadUp, 0x0001),
    (PadButton::DPadRight, 0x0008),
    (PadButton::DPadDown, 0x0002),
    (PadButton::DPadLeft, 0x0004),
    (PadButton::LThumb, 0x0040),
    (PadButton::RThumb, 0x0080),
];

/// Raw XInput report fields: (buttons, lt, rt, lx, ly, rx, ry).
pub type RawPad = (u16, u8, u8, i16, i16, i16, i16);

/// Pad state -> raw XInput report.
pub fn to_raw(s: &PadState) -> RawPad {
    #[allow(clippy::cast_possible_truncation)]
    let axis = |v: f32| (v.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let trig = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
    let buttons = XINPUT_BUTTONS
        .iter()
        .filter(|(b, _)| s.buttons.contains(b))
        .fold(0, |acc, (_, bit)| acc | bit);
    (buttons, trig(s.lt), trig(s.rt), axis(s.lx), axis(s.ly), axis(s.rx), axis(s.ry))
}

/// Raw XInput report -> pad state.
pub fn from_raw((buttons, lt, rt, lx, ly, rx, ry): RawPad) -> PadState {
    let axis = |v: i16| (f32::from(v) / f32::from(i16::MAX)).clamp(-1.0, 1.0);
    PadState {
        buttons: XINPUT_BUTTONS
            .iter()
            .filter(|(_, bit)| buttons & bit != 0)
            .map(|(b, _)| *b)
            .collect(),
        lx: axis(lx),
        ly: axis(ly),
        rx: axis(rx),
        ry: axis(ry),
        lt: f32::from(lt) / 255.0,
        rt: f32::from(rt) / 255.0,
    }
}

#[cfg(windows)]
pub use win::{PhysicalPads, VirtualPadSink};

#[cfg(windows)]
mod win {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, PoisonError};
    use std::thread::JoinHandle;
    use std::time::Duration;

    use anyhow::Context;
    use vigem_client::{Client, TargetId, XButtons, XGamepad, Xbox360Wired};
    use windows::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};

    use super::{PadMapper, from_raw, pad_active, to_raw};
    use crate::controller::ControllerMap;
    use crate::executor::InputSink;
    use crate::hooks::now_ms;
    use crate::input::InputEvent;

    /// Refresh period of the virtual pad report.
    const TICK_MS: u64 = 8;

    /// Plays input events on a virtual Xbox 360 pad; unplugged on drop.
    pub struct VirtualPadSink {
        mapper: Arc<Mutex<PadMapper>>,
        quit: Arc<AtomicBool>,
        slot: Arc<AtomicU64>,
        thread: Option<JoinHandle<()>>,
    }

    impl VirtualPadSink {
        /// Plugs in a virtual pad.
        ///
        /// # Errors
        /// Fails if the ViGEmBus driver is not installed or the pad cannot be added.
        pub fn new(map: &ControllerMap) -> anyhow::Result<Self> {
            let client = Client::connect().context("ViGEmBus driver not found (install ViGEmBus)")?;
            let mut pad = Xbox360Wired::new(client, TargetId::XBOX360_WIRED);
            pad.plugin().context("plug in virtual pad")?;
            pad.wait_ready().context("virtual pad not ready")?;
            let slot = Arc::new(AtomicU64::new(
                pad.get_user_index().map_or(u64::MAX, u64::from),
            ));
            let mapper = Arc::new(Mutex::new(PadMapper::new(map)));
            let quit = Arc::new(AtomicBool::new(false));
            let (m, q) = (Arc::clone(&mapper), Arc::clone(&quit));
            let thread = std::thread::Builder::new()
                .name("virtual-pad".into())
                .spawn(move || {
                    while !q.load(Ordering::Relaxed) {
                        let s = m.lock().unwrap_or_else(PoisonError::into_inner).state(now_ms());
                        let _ = pad.update(&report(&s));
                        std::thread::sleep(Duration::from_millis(TICK_MS));
                    }
                    let _ = pad.update(&XGamepad::default());
                    let _ = pad.unplug();
                })?;
            Ok(Self {
                mapper,
                quit,
                slot,
                thread: Some(thread),
            })
        }

        /// XInput slot of the virtual pad (so it is not mistaken for the user's pad).
        pub fn slot(&self) -> Option<u32> {
            u32::try_from(self.slot.load(Ordering::Relaxed)).ok()
        }

        /// Events dropped because a pad cannot express them (menu clicks, wheel, unmapped keys).
        pub fn skipped(&self) -> u64 {
            self.mapper.lock().unwrap_or_else(PoisonError::into_inner).skipped
        }
    }

    fn report(s: &crate::controller::PadState) -> XGamepad {
        let (buttons, lt, rt, lx, ly, rx, ry) = to_raw(s);
        XGamepad {
            buttons: XButtons(buttons),
            left_trigger: lt,
            right_trigger: rt,
            thumb_lx: lx,
            thumb_ly: ly,
            thumb_rx: rx,
            thumb_ry: ry,
        }
    }

    impl InputSink for VirtualPadSink {
        fn send(&mut self, event: InputEvent) -> anyhow::Result<()> {
            self.mapper
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .apply(event, now_ms());
            Ok(())
        }
    }

    impl Drop for VirtualPadSink {
        fn drop(&mut self) {
            self.mapper.lock().unwrap_or_else(PoisonError::into_inner).reset();
            self.quit.store(true, Ordering::Relaxed);
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
        }
    }

    /// Physical XInput pads, for Copilot hand-over; the virtual pad's slot is ignored.
    pub struct PhysicalPads {
        /// Slot to ignore (the agent's own virtual pad).
        pub ignore_slot: Option<u32>,
    }

    impl PhysicalPads {
        /// Whether any physical pad is being used right now.
        pub fn active(&self) -> bool {
            (0..4_u32).filter(|i| Some(*i) != self.ignore_slot).any(|i| {
                let mut st = XINPUT_STATE::default();
                // SAFETY: XInputGetState writes into the provided struct only.
                if unsafe { XInputGetState(i, &raw mut st) } != 0 {
                    return false; // not connected
                }
                let g = st.Gamepad;
                pad_active(&from_raw((
                    g.wButtons.0,
                    g.bLeftTrigger,
                    g.bRightTrigger,
                    g.sThumbLX,
                    g.sThumbLY,
                    g.sThumbRX,
                    g.sThumbRY,
                )))
            })
        }
    }
}

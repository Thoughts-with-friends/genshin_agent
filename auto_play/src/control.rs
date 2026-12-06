//! Who controls the game: the agent, the user, or nobody (stopped).
//!
//! - **Agent**: the model plays; any physical user input stops it (explicit restart needed).
//! - **Manual**: the user plays; the agent never sends input (it may only suggest).
//! - **Copilot**: the agent plays until the user touches keyboard, mouse or pad;
//!   control returns after `idle_resume_ms` without user input. F9 hands control
//!   to the user and pins it there until F9 is pressed again.
//!
//! F8 (emergency stop) always wins and needs a new Start.

/// Operating mode chosen in the UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Model plays.
    Agent,
    /// User plays.
    Manual,
    /// Shared control.
    Copilot,
}

/// Current owner of the game input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Owner {
    /// The agent may send input.
    Agent,
    /// The user is playing.
    User,
    /// Nobody: idle or emergency-stopped.
    Stopped,
}

/// Inputs to the state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// Start pressed (after the countdown).
    Start {
        /// Time in ms.
        at_ms: u64,
    },
    /// Physical (non-injected) keyboard, mouse or pad input.
    UserInput {
        /// Time in ms.
        at_ms: u64,
    },
    /// Periodic clock tick.
    Tick {
        /// Time in ms.
        now_ms: u64,
    },
    /// F9 hand-over hotkey.
    ToggleF9 {
        /// Time in ms.
        at_ms: u64,
    },
    /// F8, Stop button, focus loss, malformed output or backend error.
    EmergencyStop,
}

/// Side effects the caller must perform after an event.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Transition {
    /// Release every key the agent holds now.
    pub release_keys: bool,
}

/// Ownership state machine.
#[derive(Debug, Clone)]
pub struct Control {
    mode: Mode,
    owner: Owner,
    last_user_ms: u64,
    pinned: bool,
    idle_resume_ms: u64,
}

impl Control {
    /// New controller in `mode`, stopped until [`Event::Start`].
    pub fn new(mode: Mode, idle_resume_ms: u64) -> Self {
        Self {
            mode,
            owner: Owner::Stopped,
            last_user_ms: 0,
            pinned: false,
            idle_resume_ms,
        }
    }

    /// Current owner.
    pub fn owner(&self) -> Owner {
        self.owner
    }

    /// Current mode.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Whether the agent may send input right now.
    pub fn agent_may_send(&self) -> bool {
        self.owner == Owner::Agent
    }

    fn take_from_agent(&mut self, to: Owner) -> Transition {
        let release_keys = self.owner == Owner::Agent;
        self.owner = to;
        Transition { release_keys }
    }

    /// Applies one event.
    pub fn handle(&mut self, event: Event) -> Transition {
        match event {
            Event::EmergencyStop => {
                // Always release: cheap, idempotent, and covers keys left from any earlier owner.
                self.owner = Owner::Stopped;
                Transition { release_keys: true }
            }
            Event::Start { at_ms } => {
                self.pinned = false;
                self.last_user_ms = at_ms;
                self.owner = if self.mode == Mode::Manual {
                    Owner::User
                } else {
                    Owner::Agent
                };
                Transition::default()
            }
            _ if self.owner == Owner::Stopped => Transition::default(),
            Event::UserInput { at_ms } => {
                self.last_user_ms = at_ms;
                match self.mode {
                    Mode::Agent => self.take_from_agent(Owner::Stopped),
                    Mode::Manual => Transition::default(),
                    Mode::Copilot => self.take_from_agent(Owner::User),
                }
            }
            Event::Tick { now_ms } => {
                let idle = now_ms.saturating_sub(self.last_user_ms) >= self.idle_resume_ms;
                if self.mode == Mode::Copilot && self.owner == Owner::User && !self.pinned && idle {
                    self.owner = Owner::Agent;
                }
                Transition::default()
            }
            Event::ToggleF9 { at_ms } => {
                if self.mode != Mode::Copilot {
                    return Transition::default();
                }
                self.last_user_ms = at_ms;
                if self.owner == Owner::Agent {
                    self.pinned = true;
                    self.take_from_agent(Owner::User)
                } else {
                    self.pinned = false;
                    self.owner = Owner::Agent;
                    Transition::default()
                }
            }
        }
    }
}

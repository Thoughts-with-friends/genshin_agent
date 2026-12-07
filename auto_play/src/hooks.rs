//! Global keyboard/mouse monitor: F8, F9 and physical user input.
//!
//! Low-level hooks (`WH_KEYBOARD_LL`, `WH_MOUSE_LL`) run on a dedicated thread
//! with its own message loop. Events injected by `SendInput` (ours included)
//! carry `LLKHF_INJECTED` / `LLMHF_INJECTED` and are ignored, so only real
//! keyboard and mouse use counts as user input. If the hooks cannot be
//! installed the runner must refuse to start: F8 would not work.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

static F8_PRESSES: AtomicU32 = AtomicU32::new(0);
static F9_PRESSES: AtomicU32 = AtomicU32::new(0);
/// Milliseconds since [`epoch`] of the last physical input, plus one (0 = none yet).
static LAST_USER_INPUT: AtomicU64 = AtomicU64::new(0);

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

/// Milliseconds on the clock shared with [`Signals::user_input_ms`].
pub fn now_ms() -> u64 {
    u64::try_from(epoch().elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn note_user_input() {
    LAST_USER_INPUT.store(now_ms() + 1, Ordering::Relaxed);
}

/// What happened since the previous [`InputMonitor::poll`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Signals {
    /// F8 was pressed (physically).
    pub f8: bool,
    /// Number of physical F9 presses.
    pub f9: u32,
    /// Time ([`now_ms`]) of the latest physical keyboard/mouse input, if any since the last poll.
    pub user_input_ms: Option<u64>,
    /// Time of physical controller use (filled by the app's pad polling, not the hooks).
    pub pad_input_ms: Option<u64>,
}

/// Counters read by [`InputMonitor::poll`]; split out so polling is testable.
#[derive(Debug, Default)]
struct Cursor {
    f8: u32,
    f9: u32,
    user: u64,
}

impl Cursor {
    fn advance(&mut self, f8: u32, f9: u32, user: u64) -> Signals {
        let s = Signals {
            f8: f8 != self.f8,
            f9: f9.wrapping_sub(self.f9),
            user_input_ms: (user != self.user && user != 0).then(|| user - 1),
            pad_input_ms: None,
        };
        (self.f8, self.f9, self.user) = (f8, f9, user);
        s
    }
}

/// Handle to the running hook thread; unhooks on drop.
pub struct InputMonitor {
    cursor: Cursor,
    #[cfg(windows)]
    thread_id: u32,
    #[cfg(windows)]
    join: Option<std::thread::JoinHandle<()>>,
}

impl InputMonitor {
    /// Returns signals since the previous poll (the first poll ignores earlier input).
    pub fn poll(&mut self) -> Signals {
        self.cursor.advance(
            F8_PRESSES.load(Ordering::Relaxed),
            F9_PRESSES.load(Ordering::Relaxed),
            LAST_USER_INPUT.load(Ordering::Relaxed),
        )
    }

    /// Forgets anything that happened before now (call when a run starts).
    pub fn reset(&mut self) {
        let _ = self.poll();
    }
}

#[cfg(windows)]
mod win {
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;

    use anyhow::Context;
    use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
    use windows::Win32::System::Threading::GetCurrentThreadId;
    use windows::Win32::UI::Input::KeyboardAndMouse::{VK_F8, VK_F9};
    use windows::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, DispatchMessageW, GetMessageW, KBDLLHOOKSTRUCT, LLKHF_INJECTED,
        LLMHF_INJECTED, MSG, MSLLHOOKSTRUCT, PostThreadMessageW, SetWindowsHookExW,
        TranslateMessage, UnhookWindowsHookEx, WH_KEYBOARD_LL, WH_MOUSE_LL, WM_KEYDOWN, WM_QUIT,
        WM_SYSKEYDOWN,
    };

    use super::{Cursor, F8_PRESSES, F9_PRESSES, InputMonitor, note_user_input};

    unsafe extern "system" fn keyboard(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 {
            // SAFETY: for WH_KEYBOARD_LL with code >= 0, lparam points to a KBDLLHOOKSTRUCT.
            let k = unsafe { &*(lparam.0 as *const KBDLLHOOKSTRUCT) };
            let down = matches!(u32::try_from(wparam.0), Ok(WM_KEYDOWN | WM_SYSKEYDOWN));
            if (k.flags & LLKHF_INJECTED).0 == 0 && down {
                match u16::try_from(k.vkCode) {
                    Ok(vk) if vk == VK_F8.0 => {
                        F8_PRESSES.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(vk) if vk == VK_F9.0 => {
                        F9_PRESSES.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => note_user_input(),
                }
            }
        }
        // SAFETY: forwarding the unchanged hook arguments.
        unsafe { CallNextHookEx(None, code, wparam, lparam) }
    }

    unsafe extern "system" fn mouse(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 {
            // SAFETY: for WH_MOUSE_LL with code >= 0, lparam points to a MSLLHOOKSTRUCT.
            let m = unsafe { &*(lparam.0 as *const MSLLHOOKSTRUCT) };
            if m.flags & LLMHF_INJECTED == 0 {
                note_user_input();
            }
        }
        // SAFETY: forwarding the unchanged hook arguments.
        unsafe { CallNextHookEx(None, code, wparam, lparam) }
    }

    impl InputMonitor {
        /// Installs the hooks on a new thread.
        ///
        /// # Errors
        /// Fails if either hook cannot be installed; F8 is then unavailable.
        pub fn start() -> anyhow::Result<Self> {
            super::epoch();
            let (tx, rx) = mpsc::channel::<Result<u32, String>>();
            let join = std::thread::Builder::new()
                .name("input-hooks".into())
                .spawn(move || {
                    // SAFETY: hook procedures are 'static functions; hooks are removed before the thread exits.
                    let hooks = unsafe {
                        (
                            SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard), None, 0),
                            SetWindowsHookExW(WH_MOUSE_LL, Some(mouse), None, 0),
                        )
                    };
                    let (kb, ms) = match hooks {
                        (Ok(kb), Ok(ms)) => (kb, ms),
                        (kb, ms) => {
                            // SAFETY: unhooking only the hooks that were installed.
                            unsafe {
                                if let Ok(h) = kb {
                                    let _ = UnhookWindowsHookEx(h);
                                }
                                if let Ok(h) = ms {
                                    let _ = UnhookWindowsHookEx(h);
                                }
                            }
                            let _ = tx.send(Err("SetWindowsHookExW failed".into()));
                            return;
                        }
                    };
                    // SAFETY: no arguments.
                    let _ = tx.send(Ok(unsafe { GetCurrentThreadId() }));
                    let mut msg = MSG::default();
                    // SAFETY: standard message loop on this thread; ends on WM_QUIT or error.
                    unsafe {
                        while GetMessageW(&raw mut msg, None, 0, 0).0 > 0 {
                            let _ = TranslateMessage(&raw const msg);
                            DispatchMessageW(&raw const msg);
                        }
                        let _ = UnhookWindowsHookEx(kb);
                        let _ = UnhookWindowsHookEx(ms);
                    }
                })?;
            let thread_id = rx
                .recv()
                .context("hook thread ended")?
                .map_err(|e| anyhow::anyhow!("{e}: F8 emergency stop unavailable"))?;
            let mut m = Self {
                cursor: Cursor::default(),
                thread_id,
                join: Some(join),
            };
            m.reset();
            Ok(m)
        }
    }

    impl Drop for InputMonitor {
        fn drop(&mut self) {
            // SAFETY: posting WM_QUIT to our own hook thread.
            let _ = unsafe { PostThreadMessageW(self.thread_id, WM_QUIT, WPARAM(0), LPARAM(0)) };
            if let Some(j) = self.join.take() {
                let _ = j.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_reports_only_new_events() {
        let mut c = Cursor::default();
        assert_eq!(c.advance(0, 0, 0), Signals::default());
        assert_eq!(
            c.advance(1, 2, 501),
            Signals {
                f8: true,
                f9: 2,
                user_input_ms: Some(500),
                pad_input_ms: None,
            }
        );
        assert_eq!(c.advance(1, 2, 501), Signals::default());
    }
}

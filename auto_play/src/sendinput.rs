//! Windows `SendInput` sink. Never used in dry-run mode.

use windows::Win32::UI::Input::KeyboardAndMouse::{
    INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBD_EVENT_FLAGS, KEYBDINPUT, KEYEVENTF_KEYUP,
    MOUSE_EVENT_FLAGS, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL, MOUSEINPUT, SendInput,
    VIRTUAL_KEY,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
};

use crate::executor::InputSink;
use crate::input::{InputEvent, Key, MouseButton, WHEEL_DELTA};

/// Sends events to the foreground window through `SendInput`.
#[derive(Debug, Default)]
pub struct SendInputSink;

fn mouse(dx: i32, dy: i32, data: i32, flags: MOUSE_EVENT_FLAGS) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx,
                dy,
                mouseData: data as u32,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

fn keyboard(vk: u16, flags: KEYBD_EVENT_FLAGS) -> INPUT {
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: VIRTUAL_KEY(vk),
                wScan: 0,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

fn button_flags(b: MouseButton, down: bool) -> MOUSE_EVENT_FLAGS {
    match (b, down) {
        (MouseButton::Left, true) => MOUSEEVENTF_LEFTDOWN,
        (MouseButton::Left, false) => MOUSEEVENTF_LEFTUP,
        (MouseButton::Right, true) => MOUSEEVENTF_RIGHTDOWN,
        (MouseButton::Right, false) => MOUSEEVENTF_RIGHTUP,
        (MouseButton::Middle, true) => MOUSEEVENTF_MIDDLEDOWN,
        (MouseButton::Middle, false) => MOUSEEVENTF_MIDDLEUP,
    }
}

/// Converts screen pixels to the 0..=65535 virtual-desktop range used by `MOUSEEVENTF_ABSOLUTE`.
fn normalize(x: i32, y: i32) -> (i32, i32) {
    // SAFETY: GetSystemMetrics has no preconditions.
    let (vx, vy, vw, vh) = unsafe {
        (
            GetSystemMetrics(SM_XVIRTUALSCREEN),
            GetSystemMetrics(SM_YVIRTUALSCREEN),
            GetSystemMetrics(SM_CXVIRTUALSCREEN).max(2),
            GetSystemMetrics(SM_CYVIRTUALSCREEN).max(2),
        )
    };
    ((x - vx) * 65535 / (vw - 1), (y - vy) * 65535 / (vh - 1))
}

fn to_input(e: InputEvent) -> INPUT {
    match e {
        InputEvent::KeyDown(Key::Vk(vk)) => keyboard(vk, KEYBD_EVENT_FLAGS(0)),
        InputEvent::KeyUp(Key::Vk(vk)) => keyboard(vk, KEYEVENTF_KEYUP),
        InputEvent::KeyDown(Key::Mouse(b)) => mouse(0, 0, 0, button_flags(b, true)),
        InputEvent::KeyUp(Key::Mouse(b)) => mouse(0, 0, 0, button_flags(b, false)),
        InputEvent::MouseMoveRel { dx, dy } => mouse(dx, dy, 0, MOUSEEVENTF_MOVE),
        InputEvent::MouseMoveAbs { x, y } => {
            let (nx, ny) = normalize(x, y);
            mouse(
                nx,
                ny,
                0,
                MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            )
        }
        InputEvent::Wheel(n) => mouse(0, 0, n * WHEEL_DELTA, MOUSEEVENTF_WHEEL),
    }
}

impl InputSink for SendInputSink {
    fn send(&mut self, event: InputEvent) -> anyhow::Result<()> {
        let inputs = [to_input(event)];
        // SAFETY: `inputs` is a valid, initialised slice for the duration of the call.
        let sent = unsafe { SendInput(&inputs, std::mem::size_of::<INPUT>() as i32) };
        anyhow::ensure!(
            sent == 1,
            "SendInput was blocked (elevated or protected target?)"
        );
        Ok(())
    }
}

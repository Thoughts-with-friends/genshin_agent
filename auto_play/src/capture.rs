//! Game window lookup and screen capture of its client area (GDI `BitBlt`).
//!
//! Capture copies from the screen, so the game must be visible and in the
//! foreground (borderless/windowed); callers stop the agent on focus loss anyway.

use image::RgbImage;

/// Converts a top-down 32-bit BGRA buffer to RGB; `None` if the size does not match.
pub fn bgra_to_rgb(buf: &[u8], width: u32, height: u32) -> Option<RgbImage> {
    if buf.len() != (width as usize) * (height as usize) * 4 {
        return None;
    }
    let rgb = buf.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0]]).collect();
    RgbImage::from_raw(width, height, rgb)
}

#[cfg(windows)]
pub use win::{GameWindow, capture_screen};

#[cfg(windows)]
mod win {
    use anyhow::{Context, bail};
    use image::RgbImage;
    use windows::Win32::Foundation::{HWND, POINT, RECT};
    use windows::Win32::Graphics::Gdi::{
        BITMAPINFO, BITMAPINFOHEADER, BI_RGB, BitBlt, ClientToScreen, CreateCompatibleBitmap, CreateCompatibleDC,
        DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, GetDIBits, HGDIOBJ, ReleaseDC, SRCCOPY, SelectObject,
    };
    use windows::Win32::UI::WindowsAndMessaging::{FindWindowW, GetClientRect, GetForegroundWindow};
    use windows::core::{HSTRING, PCWSTR};

    use super::bgra_to_rgb;
    use crate::input::ClientRect;

    /// A top-level window found by its exact title.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct GameWindow(HWND);

    impl GameWindow {
        /// Finds a top-level window by exact title (e.g. `原神` or `Genshin Impact`).
        pub fn find(title: &str) -> Option<Self> {
            // SAFETY: both strings are valid NUL-terminated wide strings for the call.
            unsafe { FindWindowW(PCWSTR::null(), &HSTRING::from(title)) }
                .ok()
                .filter(|h| !h.is_invalid())
                .map(Self)
        }

        /// Whether this window has keyboard focus.
        pub fn is_foreground(self) -> bool {
            // SAFETY: no arguments; returns a handle or null.
            let fg = unsafe { GetForegroundWindow() };
            fg == self.0
        }

        /// Client area in screen coordinates.
        ///
        /// # Errors
        /// Fails if the window was closed.
        pub fn client_rect(self) -> anyhow::Result<ClientRect> {
            let mut r = RECT::default();
            let mut origin = POINT::default();
            // SAFETY: valid out-pointers to stack values.
            unsafe {
                GetClientRect(self.0, &raw mut r).context("GetClientRect")?;
                if !ClientToScreen(self.0, &raw mut origin).as_bool() {
                    bail!("ClientToScreen failed");
                }
            }
            Ok(ClientRect { left: origin.x, top: origin.y, width: r.right - r.left, height: r.bottom - r.top })
        }
    }

    /// Copies a screen region into an RGB image.
    ///
    /// # Errors
    /// Fails on an empty region or any GDI error.
    pub fn capture_screen(rect: ClientRect) -> anyhow::Result<RgbImage> {
        let (w, h) = (rect.width, rect.height);
        if w <= 0 || h <= 0 {
            bail!("empty capture region {w}x{h}");
        }
        // SAFETY: every handle created here is released below on all paths
        // after creation; buffers are sized exactly for a 32-bit top-down DIB.
        unsafe {
            let screen = GetDC(None);
            if screen.is_invalid() {
                bail!("GetDC failed");
            }
            let mem = CreateCompatibleDC(Some(screen));
            let bmp = CreateCompatibleBitmap(screen, w, h);
            let old = SelectObject(mem, HGDIOBJ(bmp.0));
            let blit = BitBlt(mem, 0, 0, w, h, Some(screen), rect.left, rect.top, SRCCOPY);
            let mut info = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: w,
                    biHeight: -h, // negative = top-down rows
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut buf = vec![0u8; (w as usize) * (h as usize) * 4];
            SelectObject(mem, old);
            let lines = GetDIBits(mem, bmp, 0, h as u32, Some(buf.as_mut_ptr().cast()), &raw mut info, DIB_RGB_COLORS);
            let _ = DeleteObject(HGDIOBJ(bmp.0));
            let _ = DeleteDC(mem);
            ReleaseDC(None, screen);
            blit.context("BitBlt")?;
            if lines != h {
                bail!("GetDIBits copied {lines} of {h} lines");
            }
            bgra_to_rgb(&buf, w as u32, h as u32).context("capture buffer size")
        }
    }
}

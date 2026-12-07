//! Game window lookup and capture of its client area.
//!
//! Two GDI paths:
//! - [`GameWindow::capture`]: `PrintWindow(PW_RENDERFULLCONTENT)`, works while the
//!   window is covered by other windows (not while minimized).
//! - [`capture_screen`]: `BitBlt` from the screen; the region must be visible.

use image::RgbImage;

use crate::input::ClientRect;

/// Converts a top-down 32-bit BGRA buffer to RGB; `None` if the size does not match.
pub fn bgra_to_rgb(buf: &[u8], width: u32, height: u32) -> Option<RgbImage> {
    if buf.len() != (width as usize) * (height as usize) * 4 {
        return None;
    }
    let rgb = buf
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[2], p[1], p[0]])
        .collect();
    RgbImage::from_raw(width, height, rgb)
}

/// Client area inside a captured window frame: `(x, y, width, height)` in
/// frame pixels, clamped to the frame. `frame_origin` is the frame's top-left
/// corner in screen pixels (DWM extended frame bounds).
pub fn client_crop(
    frame_origin: (i32, i32),
    client: ClientRect,
    frame_width: u32,
    frame_height: u32,
) -> (u32, u32, u32, u32) {
    let clamp = |v: i32, max: u32| u32::try_from(v.max(0)).unwrap_or(0).min(max);
    let x = clamp(client.left - frame_origin.0, frame_width);
    let y = clamp(client.top - frame_origin.1, frame_height);
    let w = clamp(client.width, frame_width - x);
    let h = clamp(client.height, frame_height - y);
    if w == 0 || h == 0 {
        return (0, 0, frame_width, frame_height);
    }
    (x, y, w, h)
}

#[cfg(windows)]
pub use win::{GameWindow, capture_screen, enable_dpi_awareness};

#[cfg(windows)]
mod win {
    use anyhow::{Context, bail};
    use image::RgbImage;
    use windows::Win32::Foundation::{HWND, POINT, RECT};
    use windows::Win32::Graphics::Gdi::{
        BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, ClientToScreen, CreateCompatibleBitmap,
        CreateCompatibleDC, DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, GetDIBits, HDC, HGDIOBJ,
        ReleaseDC, SRCCOPY, SelectObject,
    };
    use windows::Win32::Storage::Xps::{PRINT_WINDOW_FLAGS, PW_CLIENTONLY, PrintWindow};
    use windows::Win32::UI::WindowsAndMessaging::{
        FindWindowW, GetClientRect, GetForegroundWindow, IsIconic, PW_RENDERFULLCONTENT,
    };
    use windows::core::{HSTRING, PCWSTR};

    use super::bgra_to_rgb;
    use crate::input::ClientRect;

    /// Makes this process per-monitor DPI aware so window rects and screen
    /// copies use physical pixels. Call once at startup, before any capture;
    /// without it a 125% display scale yields an 80% crop of the game.
    pub fn enable_dpi_awareness() {
        use windows::Win32::UI::HiDpi::{
            DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
        };
        // SAFETY: process-wide setting; an error only means it was already set.
        let _ =
            unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    }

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

        /// Asks Windows to bring the window to the front; returns whether it now has focus.
        pub fn activate(self) -> bool {
            // SAFETY: plain calls on a window handle; failure is reported via the return value.
            let _ = unsafe { windows::Win32::UI::WindowsAndMessaging::SetForegroundWindow(self.0) };
            self.is_foreground()
        }

        /// Raw window handle (for Windows Graphics Capture).
        pub fn raw(self) -> isize {
            self.0.0 as isize
        }

        /// Window frame (DWM extended frame bounds) in screen pixels: what
        /// Windows Graphics Capture returns for a window.
        ///
        /// # Errors
        /// Fails if the window was closed.
        pub fn frame_rect(self) -> anyhow::Result<RECT> {
            use windows::Win32::Graphics::Dwm::{DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute};
            let mut r = RECT::default();
            // SAFETY: valid out-pointer and matching size for a RECT attribute.
            unsafe {
                DwmGetWindowAttribute(
                    self.0,
                    DWMWA_EXTENDED_FRAME_BOUNDS,
                    (&raw mut r).cast(),
                    u32::try_from(std::mem::size_of::<RECT>()).unwrap_or(16),
                )
            }
            .context("DwmGetWindowAttribute")?;
            Ok(r)
        }

        /// Whether the window is minimized (nothing can be captured then).
        pub fn minimized(self) -> bool {
            // SAFETY: plain query on a window handle.
            unsafe { IsIconic(self.0) }.as_bool()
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
            Ok(ClientRect {
                left: origin.x,
                top: origin.y,
                width: r.right - r.left,
                height: r.bottom - r.top,
            })
        }

        /// Renders the client area even when other windows cover it.
        ///
        /// # Errors
        /// Fails when minimized, closed, or on any GDI error.
        pub fn capture(self) -> anyhow::Result<RgbImage> {
            // SAFETY: plain query on a window handle.
            if unsafe { IsIconic(self.0) }.as_bool() {
                bail!("game window is minimized");
            }
            let r = self.client_rect()?;
            let flags = PRINT_WINDOW_FLAGS(PW_CLIENTONLY.0 | PW_RENDERFULLCONTENT);
            // SAFETY: `mem` is a valid memory DC with a selected bitmap of the client size.
            grab(r.width, r.height, |mem, _| {
                unsafe { PrintWindow(self.0, mem, flags) }
                    .as_bool()
                    .then_some(())
                    .context("PrintWindow")
            })
        }
    }

    /// Copies a visible screen region into an RGB image.
    ///
    /// # Errors
    /// Fails on an empty region or any GDI error.
    pub fn capture_screen(rect: ClientRect) -> anyhow::Result<RgbImage> {
        grab(rect.width, rect.height, |mem, screen| {
            // SAFETY: both DCs are valid for the duration of the call.
            unsafe {
                BitBlt(
                    mem,
                    0,
                    0,
                    rect.width,
                    rect.height,
                    Some(screen),
                    rect.left,
                    rect.top,
                    SRCCOPY,
                )
            }
            .context("BitBlt")
        })
    }

    /// Creates a `w`x`h` bitmap in a memory DC, lets `draw(mem, screen)` fill it, and reads it back.
    fn grab(
        w: i32,
        h: i32,
        draw: impl FnOnce(HDC, HDC) -> anyhow::Result<()>,
    ) -> anyhow::Result<RgbImage> {
        if w <= 0 || h <= 0 {
            bail!("empty capture region {w}x{h}");
        }
        // SAFETY: every handle created here is released below on all paths
        // after creation; the buffer is sized exactly for a 32-bit top-down DIB.
        unsafe {
            let screen = GetDC(None);
            if screen.is_invalid() {
                bail!("GetDC failed");
            }
            let mem = CreateCompatibleDC(Some(screen));
            let bmp = CreateCompatibleBitmap(screen, w, h);
            let old = SelectObject(mem, HGDIOBJ(bmp.0));
            let drawn = draw(mem, screen);
            SelectObject(mem, old);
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
            let lines = GetDIBits(
                mem,
                bmp,
                0,
                h as u32,
                Some(buf.as_mut_ptr().cast()),
                &raw mut info,
                DIB_RGB_COLORS,
            );
            let _ = DeleteObject(HGDIOBJ(bmp.0));
            let _ = DeleteDC(mem);
            ReleaseDC(None, screen);
            drawn?;
            if lines != h {
                bail!("GetDIBits copied {lines} of {h} lines");
            }
            bgra_to_rgb(&buf, w as u32, h as u32).context("capture buffer size")
        }
    }
}

//! Background capture of the game window with Windows Graphics Capture.
//!
//! Unlike a screen copy, this keeps delivering the game's own frames while
//! other windows cover it, so the agent can play in the background with the
//! controller output. A minimized window produces no frames.
//!
//! The capture runs on its own thread and keeps only the newest frame
//! (throttled to [`MIN_INTERVAL`]); [`WindowCapture::grab`] crops the client
//! area out of it on demand.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use image::RgbImage;
use windows_capture::capture::{CaptureControl, Context as CaptureContext, GraphicsCaptureApiHandler};
use windows_capture::frame::Frame;
use windows_capture::graphics_capture_api::InternalCaptureControl;
use windows_capture::settings::{
    ColorFormat, CursorCaptureSettings, DirtyRegionSettings, DrawBorderSettings,
    MinimumUpdateIntervalSettings, SecondaryWindowSettings, Settings,
};
use windows_capture::window::Window;

use crate::capture::{GameWindow, client_crop};
use crate::input::ClientRect;

/// Frames arrive at most this often (the agent needs a few per second).
pub const MIN_INTERVAL: Duration = Duration::from_millis(50);
/// A frame older than this means capture stalled (e.g. the game is minimized).
pub const MAX_AGE: Duration = Duration::from_secs(1);

struct Latest {
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    at: Instant,
}

type Shared = Arc<Mutex<Option<Latest>>>;

struct Handler {
    latest: Shared,
    scratch: Vec<u8>,
}

impl GraphicsCaptureApiHandler for Handler {
    type Flags = Shared;
    type Error = anyhow::Error;

    fn new(ctx: CaptureContext<Self::Flags>) -> Result<Self, Self::Error> {
        Ok(Self {
            latest: ctx.flags,
            scratch: Vec::new(),
        })
    }

    fn on_frame_arrived(
        &mut self,
        frame: &mut Frame,
        _control: InternalCaptureControl,
    ) -> Result<(), Self::Error> {
        let (width, height) = (frame.width(), frame.height());
        let buffer = frame.buffer()?;
        let rgba = buffer.as_nopadding_buffer(&mut self.scratch).to_vec();
        *self.latest.lock().unwrap_or_else(PoisonError::into_inner) = Some(Latest {
            rgba,
            width,
            height,
            at: Instant::now(),
        });
        Ok(())
    }
}

/// A running capture of one window; stopped on drop.
pub struct WindowCapture {
    window: GameWindow,
    latest: Shared,
    control: Option<CaptureControl<Handler, anyhow::Error>>,
}

impl WindowCapture {
    /// Starts capturing `window` (no cursor, no yellow border where Windows allows it).
    ///
    /// # Errors
    /// Fails if Windows Graphics Capture is unavailable for this window.
    pub fn start(window: GameWindow) -> anyhow::Result<Self> {
        let latest: Shared = Arc::default();
        let start = |border| {
            let item = Window::from_raw_hwnd(window.raw() as *mut std::ffi::c_void);
            let settings = Settings::new(
                item,
                CursorCaptureSettings::WithoutCursor,
                border,
                SecondaryWindowSettings::Default,
                MinimumUpdateIntervalSettings::Custom(MIN_INTERVAL),
                DirtyRegionSettings::Default,
                ColorFormat::Rgba8,
                Arc::clone(&latest),
            );
            Handler::start_free_threaded(settings)
        };
        // Removing the border needs a recent Windows 11; fall back to the default.
        let control = start(DrawBorderSettings::WithoutBorder)
            .or_else(|_| start(DrawBorderSettings::Default))
            .map_err(|e| anyhow::anyhow!("Windows Graphics Capture: {e:?}"))?;
        Ok(Self {
            window,
            latest,
            control: Some(control),
        })
    }

    /// The newest frame's client area as RGB.
    ///
    /// # Errors
    /// Fails when no fresh frame arrived (minimized window, capture stopped).
    pub fn grab(&self, rect: ClientRect) -> anyhow::Result<RgbImage> {
        if self.window.minimized() {
            bail!("game window is minimized");
        }
        let guard = self.latest.lock().unwrap_or_else(PoisonError::into_inner);
        let latest = guard.as_ref().context("no frame captured yet")?;
        if latest.at.elapsed() > MAX_AGE {
            bail!("no new frame for {:?}", latest.at.elapsed());
        }
        let frame = self.window.frame_rect()?;
        let (x, y, w, h) = client_crop((frame.left, frame.top), rect, latest.width, latest.height);
        let mut rgb = Vec::with_capacity(w as usize * h as usize * 3);
        let stride = latest.width as usize * 4;
        for row in y..y + h {
            let start = row as usize * stride + x as usize * 4;
            for px in latest.rgba[start..start + w as usize * 4].chunks_exact(4) {
                rgb.extend_from_slice(&px[..3]);
            }
        }
        RgbImage::from_raw(w, h, rgb).context("frame size")
    }
}

impl Drop for WindowCapture {
    fn drop(&mut self) {
        if let Some(c) = self.control.take() {
            let _ = c.stop();
        }
    }
}

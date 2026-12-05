//! Fixed-region privacy masks applied to every recorded frame before it is
//! written to disk or sent to any model (`spec/privacy_masks.toml`).
//!
//! Rectangles are given in the 1280x720 model space and scaled to the frame,
//! rounding outward so a partially covered pixel is always masked.

use image::{Rgb, RgbImage};
use serde::Deserialize;

use crate::input::{ABS_HEIGHT, ABS_WIDTH};

/// One masked rectangle `[x, y, width, height]` in 1280x720 space.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct MaskRect {
    /// Human-readable label (e.g. `uid`).
    pub name: String,
    /// `[x, y, width, height]`.
    pub rect: [i32; 4],
}

/// The set of fixed masks.
#[derive(Debug, Clone, Deserialize)]
pub struct PrivacyMasks {
    /// `false` until positions were checked against real screenshots.
    pub verified: bool,
    /// Rectangles to blacken.
    #[serde(rename = "mask")]
    pub masks: Vec<MaskRect>,
}

/// Errors loading masks.
#[derive(Debug, thiserror::Error)]
pub enum MaskError {
    /// The TOML could not be parsed.
    #[error("privacy masks: {0}")]
    Toml(#[from] toml::de::Error),
    /// A rectangle leaves the 1280x720 space or is empty.
    #[error("mask {0:?} outside 1280x720 or empty")]
    OutOfBounds(String),
}

impl PrivacyMasks {
    /// Parses and validates mask definitions.
    pub fn from_toml(text: &str) -> Result<Self, MaskError> {
        let m: Self = toml::from_str(text)?;
        for r in &m.masks {
            let [x, y, w, h] = r.rect;
            if w <= 0 || h <= 0 || x < 0 || y < 0 || x + w > ABS_WIDTH || y + h > ABS_HEIGHT {
                return Err(MaskError::OutOfBounds(r.name.clone()));
            }
        }
        Ok(m)
    }

    /// Blackens every mask region in `img`, scaled from 1280x720.
    pub fn apply(&self, img: &mut RgbImage) {
        let (iw, ih) = (img.width() as i64, img.height() as i64);
        for r in &self.masks {
            let [x, y, w, h] = r.rect.map(i64::from);
            let (aw, ah) = (i64::from(ABS_WIDTH), i64::from(ABS_HEIGHT));
            let x0 = x * iw / aw;
            let y0 = y * ih / ah;
            let x1 = ((x + w) * iw + aw - 1) / aw;
            let y1 = ((y + h) * ih + ah - 1) / ah;
            for py in y0.max(0)..y1.min(ih) {
                for px in x0.max(0)..x1.min(iw) {
                    img.put_pixel(px as u32, py as u32, Rgb([0, 0, 0]));
                }
            }
        }
    }
}

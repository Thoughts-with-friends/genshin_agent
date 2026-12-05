//! Captured frame -> model input frame.
//!
//! Privacy masks are applied at full resolution *before* resizing, so no
//! downscaled trace of a masked region (e.g. the UID) can survive.

use image::RgbImage;
use image::imageops::{FilterType, resize};

use crate::privacy::PrivacyMasks;

/// Masks `raw` and resizes it to `size` (`[width, height]`, the manifest's `image_size`).
pub fn prepare(mut raw: RgbImage, masks: &PrivacyMasks, size: [u32; 2]) -> RgbImage {
    masks.apply(&mut raw);
    if raw.dimensions() == (size[0], size[1]) {
        return raw;
    }
    resize(&raw, size[0], size[1], FilterType::Triangle)
}

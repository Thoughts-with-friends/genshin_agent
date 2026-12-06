//! Fixed-region privacy masks (spec/privacy_masks.toml).

use auto_play::privacy::{MaskRect, PrivacyMasks};
use image::{Rgb, RgbImage};

fn masks() -> PrivacyMasks {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../spec/privacy_masks.toml");
    PrivacyMasks::from_toml(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn spec_masks_load_and_cover_uid_corner() {
    let m = masks();
    assert!(!m.verified);
    assert!(m.masks.iter().any(|r| r.name == "uid"));
}

#[test]
fn masked_pixels_are_black_and_others_untouched_at_640x360() {
    let m = PrivacyMasks {
        verified: true,
        masks: vec![MaskRect {
            name: "t".into(),
            rect: [1080, 696, 200, 24],
        }],
    };
    let mut img = RgbImage::from_pixel(640, 360, Rgb([200, 100, 50]));
    m.apply(&mut img);
    assert_eq!(img.get_pixel(639, 359), &Rgb([0, 0, 0])); // inside (scaled 540..640, 348..360)
    assert_eq!(img.get_pixel(540, 348), &Rgb([0, 0, 0]));
    assert_eq!(img.get_pixel(539, 348), &Rgb([200, 100, 50]));
    assert_eq!(img.get_pixel(540, 347), &Rgb([200, 100, 50]));
    assert_eq!(img.get_pixel(0, 0), &Rgb([200, 100, 50]));
}

#[test]
fn mask_rounds_outward_so_nothing_leaks_at_odd_sizes() {
    let m = PrivacyMasks {
        verified: true,
        masks: vec![MaskRect {
            name: "t".into(),
            rect: [1, 1, 1, 1],
        }],
    };
    let mut img = RgbImage::from_pixel(320, 180, Rgb([9, 9, 9]));
    m.apply(&mut img);
    assert_eq!(img.get_pixel(0, 0), &Rgb([0, 0, 0])); // 1/4 px rounds out to cover pixel 0
}

#[test]
fn rejects_rect_outside_model_space() {
    let bad = "verified = false\n[[mask]]\nname = \"x\"\nrect = [1200, 700, 200, 24]\n";
    assert!(PrivacyMasks::from_toml(bad).is_err());
}

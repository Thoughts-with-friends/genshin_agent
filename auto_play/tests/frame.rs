use auto_play::frame::prepare;
use auto_play::privacy::PrivacyMasks;
use image::{Rgb, RgbImage};

const MASKS: &str = r#"
verified = false
[[mask]]
name = "uid"
rect = [1080, 696, 200, 24]
"#;

#[test]
fn output_has_model_size() {
    let masks = PrivacyMasks::from_toml(MASKS).unwrap();
    let out = prepare(RgbImage::new(1920, 1080), &masks, [640, 360]);
    assert_eq!(out.dimensions(), (640, 360));
}

#[test]
fn mask_is_applied_before_resize() {
    let masks = PrivacyMasks::from_toml(MASKS).unwrap();
    let raw = RgbImage::from_pixel(1920, 1080, Rgb([255, 255, 255]));
    let out = prepare(raw, &masks, [640, 360]);
    // uid rect centre (1180, 708) in 1280x720 -> (590, 354) in 640x360.
    assert_eq!(out.get_pixel(590, 354), &Rgb([0, 0, 0]));
    assert_eq!(out.get_pixel(100, 100), &Rgb([255, 255, 255]));
}

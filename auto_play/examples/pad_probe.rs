//! Feasibility probe for background play: can the game be captured (Windows
//! Graphics Capture), and does
//! it react to a virtual Xbox 360 pad (ViGEmBus), while another window is in front?
//!
//! It moves the camera right for 1 s and then walks forward for 2 s, so run it
//! with the character standing in an open field. Saves masked frames to
//! `outputs/capture/pad_probe_*.png` and prints how much each step changed the image.
//!
//! Usage: `cargo run --example pad_probe -- [title]` (default title `原神`).

#[cfg(windows)]
fn main() -> anyhow::Result<()> {
    use std::thread::sleep;
    use std::time::Duration;

    use anyhow::Context;
    use auto_play::capture::{GameWindow, enable_dpi_awareness};
    use auto_play::privacy::PrivacyMasks;
    use auto_play::wgc::WindowCapture;
    use image::RgbImage;
    use vigem_client::{Client, TargetId, XGamepad, Xbox360Wired};

    fn diff(a: &RgbImage, b: &RgbImage) -> f64 {
        let n = a.as_raw().len().min(b.as_raw().len()).max(1);
        let sum: u64 = a
            .as_raw()
            .iter()
            .zip(b.as_raw())
            .map(|(x, y)| u64::from(x.abs_diff(*y)))
            .sum();
        sum as f64 / n as f64
    }
    fn brightness(a: &RgbImage) -> f64 {
        let n = a.as_raw().len().max(1);
        a.as_raw().iter().map(|&v| u64::from(v)).sum::<u64>() as f64 / n as f64
    }

    enable_dpi_awareness();
    let title = std::env::args().nth(1).unwrap_or_else(|| "原神".to_string());
    let win = GameWindow::find(&title).with_context(|| format!("window {title:?} not found"))?;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let masks = PrivacyMasks::from_toml(&std::fs::read_to_string(root.join("spec/privacy_masks.toml"))?)?;
    let out = root.join("outputs/capture");
    std::fs::create_dir_all(&out)?;
    let wgc = WindowCapture::start(win)?;
    let grab = |name: &str| -> anyhow::Result<RgbImage> {
        let mut img = wgc.grab(win.client_rect()?).context("Windows Graphics Capture")?;
        masks.apply(&mut img);
        img.save(out.join(format!("pad_probe_{name}.png")))?;
        Ok(img)
    };

    for s in (1..=5).rev() {
        println!("bring ANOTHER window to the front (do not minimize the game)... {s}");
        sleep(Duration::from_secs(1));
    }
    println!("game in front: {}", win.is_foreground());

    // Gate 1: background capture.
    let idle0 = grab("0_idle")?;
    sleep(Duration::from_secs(1));
    let idle1 = grab("1_idle")?;
    println!(
        "capture: brightness {:.1}, idle change {:.2} (0 brightness = black frames)",
        brightness(&idle1),
        diff(&idle0, &idle1)
    );

    // Gate 2: background pad input.
    let client = Client::connect().context("ViGEmBus not available")?;
    let mut pad = Xbox360Wired::new(client, TargetId::XBOX360_WIRED);
    pad.plugin()?;
    pad.wait_ready()?;
    println!("virtual pad on XInput slot {}", pad.get_user_index().unwrap_or(u32::MAX));
    pad.update(&XGamepad::default())?;
    sleep(Duration::from_millis(1500)); // let the game notice the new pad

    let before = grab("2_before_camera")?;
    let mut g = XGamepad { thumb_rx: i16::MAX, ..XGamepad::default() };
    for _ in 0..30 {
        pad.update(&g)?; // refresh every 33 ms like the executor would
        sleep(Duration::from_millis(33));
    }
    pad.update(&XGamepad::default())?;
    sleep(Duration::from_millis(300));
    let camera = grab("3_after_camera")?;

    g = XGamepad { thumb_ly: i16::MAX, ..XGamepad::default() };
    for _ in 0..60 {
        pad.update(&g)?;
        sleep(Duration::from_millis(33));
    }
    pad.update(&XGamepad::default())?;
    sleep(Duration::from_millis(300));
    let walk = grab("4_after_walk")?;
    pad.unplug()?;

    let idle = diff(&idle0, &idle1);
    let cam = diff(&before, &camera);
    let mv = diff(&camera, &walk);
    println!("change: idle {idle:.2}  camera {cam:.2}  walk {mv:.2}");
    println!(
        "verdict: {}",
        if cam > 3.0 * idle.max(1.0) { "the game reacted to the pad in the background" } else { "no clear reaction (check the saved frames)" }
    );
    println!("frames: {}", out.display());
    Ok(())
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Windows only");
}

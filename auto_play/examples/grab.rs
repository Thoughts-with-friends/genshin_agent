//! Captures one frame of the running game, applies the privacy masks and
//! saves only the masked image.
//!
//! Tries Windows Graphics Capture, then `PrintWindow`; if that fails, brings the game to the front and
//! copies its client area from the screen.
//!
//! Usage: `cargo run --example grab -- <out.png> [title]` (default title `原神`).

fn main() -> anyhow::Result<()> {
    use anyhow::{Context, bail};
    use auto_play::capture::{GameWindow, capture_screen, enable_dpi_awareness};
    use auto_play::privacy::PrivacyMasks;

    enable_dpi_awareness();
    let mut args = std::env::args().skip(1);
    let out = args.next().context("usage: grab <out.png> [title]")?;
    let title = args.next().unwrap_or_else(|| "原神".to_string());
    let win = GameWindow::find(&title).with_context(|| format!("window {title:?} not found"))?;
    let rect = win.client_rect()?;
    let wgc = auto_play::wgc::WindowCapture::start(win).ok();
    std::thread::sleep(std::time::Duration::from_millis(500)); // first frame
    let first = wgc.as_ref().map(|c| c.grab(rect));
    let (mut img, how) = match first.unwrap_or_else(|| win.capture()).or_else(|_| win.capture()) {
        Ok(img) => (img, if wgc.is_some() { "Windows Graphics Capture or PrintWindow" } else { "PrintWindow" }),
        Err(e) => {
            eprintln!("PrintWindow failed ({e:#}); falling back to screen copy");
            if !win.is_foreground() && !win.activate() {
                std::thread::sleep(std::time::Duration::from_millis(300));
                if !win.is_foreground() {
                    bail!("could not bring the game to the front; click it and retry");
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(300));
            (capture_screen(win.client_rect()?)?, "BitBlt")
        }
    };
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let masks = PrivacyMasks::from_toml(&std::fs::read_to_string(
        root.join("spec/privacy_masks.toml"),
    )?)?;
    masks.apply(&mut img);
    img.save(&out)?;
    println!("client {rect:?} via {how} saved {out}");
    Ok(())
}

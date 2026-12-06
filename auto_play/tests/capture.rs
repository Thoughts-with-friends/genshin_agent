use auto_play::capture::bgra_to_rgb;

#[test]
fn bgra_is_converted_to_rgb() {
    let img = bgra_to_rgb(&[1, 2, 3, 255, 10, 20, 30, 0], 2, 1).unwrap();
    assert_eq!(img.get_pixel(0, 0).0, [3, 2, 1]);
    assert_eq!(img.get_pixel(1, 0).0, [30, 20, 10]);
    assert!(bgra_to_rgb(&[0; 7], 2, 1).is_none());
}

#[cfg(windows)]
#[test]
fn unknown_window_is_none() {
    assert!(auto_play::capture::GameWindow::find("no-such-window-\u{1F600}").is_none());
}

#[cfg(windows)]
#[test]
fn screen_region_capture_has_requested_size() {
    use auto_play::input::ClientRect;
    let img = auto_play::capture::capture_screen(ClientRect {
        left: 0,
        top: 0,
        width: 16,
        height: 8,
    })
    .unwrap();
    assert_eq!(img.dimensions(), (16, 8));
}

//! Action format round-trip against the shared real-data fixtures.

use auto_play::action::parse;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    raw: String,
    absolute: bool,
    x: i32,
    y: i32,
    z: i32,
    chunks: Vec<Vec<String>>,
}

fn fixtures() -> Vec<Fixture> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../spec/fixtures/actions.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn fixture_roundtrip() {
    for f in fixtures() {
        let a = parse(&f.raw).unwrap();
        assert_eq!(
            (a.absolute, a.x, a.y, a.z),
            (f.absolute, f.x, f.y, f.z),
            "{}",
            f.raw
        );
        assert_eq!(a.chunks.to_vec(), f.chunks, "{}", f.raw);
        assert_eq!(a.to_string(), f.raw);
    }
}

#[test]
fn rejects_malformed() {
    for bad in [
        "",
        "<|action_start|>0 0 0<|action_end|>",
        "<|action_start|>0 0 9 ;  ;  ;  ;  ;  ; <|action_end|>",
        "<|action_start|>0 0 0 ; A B C D E ;  ;  ;  ;  ; <|action_end|>",
    ] {
        assert!(parse(bad).is_err(), "{bad}");
    }
}

//! The Rust prompt must equal the training prompt (golden file written from
//! `train/utils/render.py` and checked by `train/tests/test_render.py`).

use auto_play::prompt::messages;
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Case {
    frames: usize,
    past_actions: Vec<String>,
    instruction: String,
    messages: Vec<Value>,
}

#[test]
fn messages_match_training_golden_file() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/prompt.json");
    let cases: Vec<Case> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert!(cases.len() >= 3);
    for c in cases {
        let urls: Vec<String> = (0..c.frames).map(|i| format!("IMAGE_{i}")).collect();
        assert_eq!(
            messages(&urls, &c.past_actions, &c.instruction).unwrap(),
            c.messages
        );
    }
}

#[test]
fn misaligned_history_is_rejected() {
    assert!(messages(&[], &[], "").is_err());
    assert!(messages(&["a".into(), "b".into()], &[], "").is_err());
}

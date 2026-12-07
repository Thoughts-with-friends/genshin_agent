//! The stage 3 reply layout written by `train/utils/render.py::format_target`
//! splits back into the same thought and action (golden file shared with Python).

use auto_play::agent::split_output;

#[test]
fn training_target_splits_into_thought_and_action() {
    let raw = include_str!("fixtures/thought.json");
    let v: serde_json::Value = serde_json::from_str(raw).unwrap();
    let (thought, action) = split_output(v["target"].as_str().unwrap());
    assert_eq!(thought.as_deref(), v["thought"].as_str());
    assert_eq!(action.as_deref(), v["action"].as_str());
}

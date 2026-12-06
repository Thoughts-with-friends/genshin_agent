//! Chat prompt layout shared with training (`train/utils/render.py`).
//!
//! A fixed system line, then each history frame followed by the action taken
//! at that frame as a separate user message, then the current frame with the
//! optional instruction. The golden file `tests/fixtures/prompt.json` is
//! checked by both the Python and the Rust tests, so the two sides cannot
//! drift apart.

use serde_json::{Value, json};

/// System line used in training.
pub const SYSTEM: &str = "Predict the next game input. Reply with only the action string.";

/// Action string meaning "no input"; used as the history entry for frames
/// where the agent did not act (user in control, dry-run stop, error).
pub const NOOP_ACTION: &str = "<|action_start|>0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>";

/// Builds OpenAI chat messages from image URLs (oldest first, last = current)
/// and the actions taken at every frame but the last.
///
/// # Errors
/// Fails unless there is at least one image and exactly one fewer action
/// than images.
pub fn messages(
    image_urls: &[String],
    past_actions: &[String],
    instruction: &str,
) -> anyhow::Result<Vec<Value>> {
    let Some((current, history)) = image_urls.split_last() else {
        anyhow::bail!("at least one frame is required");
    };
    if past_actions.len() != history.len() {
        anyhow::bail!(
            "{} frames need {} past actions, got {}",
            image_urls.len(),
            history.len(),
            past_actions.len()
        );
    }
    let image = |url: &str| json!({"type": "image_url", "image_url": {"url": url}});
    let mut msgs = Vec::with_capacity(2 * image_urls.len() + 1);
    msgs.push(json!({"role": "system", "content": SYSTEM}));
    for (url, action) in history.iter().zip(past_actions) {
        msgs.push(json!({"role": "user", "content": [image(url)]}));
        msgs.push(json!({"role": "user", "content": format!("Previous action: {action}")}));
    }
    let mut last = vec![image(current)];
    if !instruction.is_empty() {
        last.push(json!({"type": "text", "text": format!("Instruction: {instruction}")}));
    }
    msgs.push(json!({"role": "user", "content": last}));
    Ok(msgs)
}

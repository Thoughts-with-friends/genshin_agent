//! Inference backends: observation history in, raw action text out.
//!
//! Only [`llama_server::LlamaServer`] exists today; a candle backend can be
//! added behind the same trait later.

pub mod llama_server;

use std::collections::BTreeMap;
use std::path::Path;

use image::RgbImage;
use serde::Deserialize;

/// `checkpoints/<name>/manifest.json`, written by `train/export/to_gguf.py`.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct ModelManifest {
    /// Registry name (`lfm3_vl`, `qwen3_5`).
    pub model: String,
    /// Hugging Face base model id.
    pub base: String,
    /// Pinned base revision, if any.
    pub revision: Option<String>,
    /// GGUF quantization type.
    pub quant: String,
    /// Number of history frames the model was trained with.
    pub frames: usize,
    /// Model input frame size `[width, height]`.
    pub image_size: [u32; 2],
    /// Version of `spec/action_format.md` the model speaks.
    pub spec_version: String,
    /// Action token -> id audit from export.
    pub action_token_ids: BTreeMap<String, u32>,
    /// Language model file name inside the checkpoint directory.
    pub model_file: String,
    /// Vision projector file name inside the checkpoint directory.
    pub mmproj_file: String,
}

impl ModelManifest {
    /// Reads `manifest.json` from a checkpoint directory.
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        Ok(serde_json::from_str(&std::fs::read_to_string(
            dir.join("manifest.json"),
        )?)?)
    }
}

/// One inference request: chronological frames (oldest first) and the user instruction.
#[derive(Debug, Clone)]
pub struct StepRequest {
    /// Frames already resized to the manifest's `image_size`.
    pub frames: Vec<RgbImage>,
    /// Action taken at each frame but the last (`frames.len() - 1` entries).
    pub past_actions: Vec<String>,
    /// Instruction text; empty for autonomous mode.
    pub instruction: String,
    /// Generation budget.
    pub max_tokens: u32,
}

/// Turns an observation history into the model's next output text.
pub trait Backend: Send {
    /// Generates the raw output (thought and/or action string) for one step.
    fn step(&mut self, req: &StepRequest) -> anyhow::Result<String>;
}

impl<B: Backend + ?Sized> Backend for Box<B> {
    fn step(&mut self, req: &StepRequest) -> anyhow::Result<String> {
        (**self).step(req)
    }
}

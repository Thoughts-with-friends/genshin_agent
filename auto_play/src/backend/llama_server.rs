//! `llama-server` (llama.cpp) child process and OpenAI-compatible client.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use base64::Engine;
use image::ImageFormat;
use serde_json::{Value, json};

use super::{Backend, ModelManifest, StepRequest};

/// Builds the chat request body: images (oldest first) then the instruction text,
/// matching the training prompt layout in `train/spike/qlora_smoke.py`.
pub fn build_body(req: &StepRequest) -> anyhow::Result<Value> {
    let mut content = Vec::with_capacity(req.frames.len() + 1);
    for frame in &req.frames {
        let mut png = Cursor::new(Vec::new());
        frame.write_to(&mut png, ImageFormat::Png)?;
        let b64 = base64::engine::general_purpose::STANDARD.encode(png.into_inner());
        content.push(json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}}));
    }
    content.push(json!({"type": "text", "text": req.instruction}));
    Ok(json!({
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": req.max_tokens,
        // Native <think> off: thoughts use <|thought_start|> tokens, as in training.
        "chat_template_kwargs": {"enable_thinking": false},
    }))
}

/// Extracts the generated text from a chat completion response.
pub fn parse_body(body: &Value) -> anyhow::Result<String> {
    body["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.trim().to_string())
        .ok_or_else(|| anyhow::anyhow!("unexpected llama-server response: {body}"))
}

/// A running `llama-server`; killed on drop.
pub struct LlamaServer {
    child: Child,
    url: String,
}

impl LlamaServer {
    /// Starts `server_exe` for the checkpoint in `ckpt_dir` and waits until it is healthy.
    pub fn start(server_exe: &Path, ckpt_dir: &Path, port: u16, timeout: Duration) -> anyhow::Result<Self> {
        let manifest = ModelManifest::load(ckpt_dir)?;
        let path = |f: &str| -> PathBuf { ckpt_dir.join(f) };
        let child = Command::new(server_exe)
            .args(["-m"]).arg(path(&manifest.model_file))
            .args(["--mmproj"]).arg(path(&manifest.mmproj_file))
            .args(["-ngl", "99", "-c", "8192", "--host", "127.0.0.1", "--port", &port.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let mut server = Self { child, url: format!("http://127.0.0.1:{port}") };
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = server.child.try_wait()? {
                anyhow::bail!("llama-server exited: {status}");
            }
            if ureq::get(format!("{}/health", server.url)).call().is_ok() {
                return Ok(server);
            }
            if Instant::now() > deadline {
                anyhow::bail!("llama-server did not become healthy");
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    }
}

impl Drop for LlamaServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Backend for LlamaServer {
    fn step(&mut self, req: &StepRequest) -> anyhow::Result<String> {
        let body: Value = ureq::post(format!("{}/v1/chat/completions", self.url))
            .send_json(build_body(req)?)?
            .body_mut()
            .read_json()?;
        parse_body(&body)
    }
}

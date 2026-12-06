//! `llama-server` (llama.cpp) child process and OpenAI-compatible client.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use base64::Engine;
use image::ImageFormat;
use serde_json::{Value, json};

use super::{Backend, ModelManifest, StepRequest};
use crate::prompt;

/// Encodes one frame as a PNG data URL.
///
/// # Errors
/// Fails if PNG encoding fails.
pub fn png_data_url(frame: &image::RgbImage) -> anyhow::Result<String> {
    let mut png = Cursor::new(Vec::new());
    frame.write_to(&mut png, ImageFormat::Png)?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(png.into_inner());
    Ok(format!("data:image/png;base64,{b64}"))
}

/// Builds the chat request body with the training prompt layout ([`prompt::messages`]).
///
/// # Errors
/// Fails if a frame cannot be encoded or frames and past actions do not align.
pub fn build_body(req: &StepRequest) -> anyhow::Result<Value> {
    let urls = req
        .frames
        .iter()
        .map(png_data_url)
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(json!({
        "messages": prompt::messages(&urls, &req.past_actions, &req.instruction)?,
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

/// A running `llama-server`; killed on drop, and by Windows if this process dies.
pub struct LlamaServer {
    child: Child,
    url: String,
    #[cfg(windows)]
    _job: Option<job::KillOnClose>,
}

#[cfg(windows)]
mod job {
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };

    /// Job object that kills its processes when the last handle closes,
    /// including when this process crashes. Stored as an integer: `HANDLE` is not `Send`.
    pub struct KillOnClose(isize);

    impl KillOnClose {
        /// Puts `child` into a new kill-on-close job.
        pub fn assign(child: &Child) -> anyhow::Result<Self> {
            // SAFETY: the job handle is owned by the returned value; the info struct outlives the call.
            unsafe {
                let job = CreateJobObjectW(None, None)?;
                let owned = Self(job.0 as isize);
                let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    (&raw const info).cast(),
                    u32::try_from(size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>())?,
                )?;
                AssignProcessToJobObject(job, HANDLE(child.as_raw_handle()))?;
                Ok(owned)
            }
        }
    }

    impl Drop for KillOnClose {
        fn drop(&mut self) {
            // SAFETY: closing the job handle we own exactly once.
            let _ = unsafe { CloseHandle(HANDLE(self.0 as *mut _)) };
        }
    }
}

impl LlamaServer {
    /// Starts `server_exe` for the checkpoint in `ckpt_dir` and waits until it is healthy.
    pub fn start(
        server_exe: &Path,
        ckpt_dir: &Path,
        port: u16,
        timeout: Duration,
    ) -> anyhow::Result<Self> {
        let manifest = ModelManifest::load(ckpt_dir)?;
        let path = |f: &str| -> PathBuf { ckpt_dir.join(f) };
        let child = Command::new(server_exe)
            .args(["-m"])
            .arg(path(&manifest.model_file))
            .args(["--mmproj"])
            .arg(path(&manifest.mmproj_file))
            .args([
                "-ngl",
                "99",
                "-c",
                "8192",
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        #[cfg(windows)]
        let job = job::KillOnClose::assign(&child).ok(); // best effort; Drop still kills the child
        let mut server = Self {
            child,
            url: format!("http://127.0.0.1:{port}"),
            #[cfg(windows)]
            _job: job,
        };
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

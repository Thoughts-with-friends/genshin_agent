//! `auto_play` desktop app: pick an exported checkpoint, load it into
//! `llama-server`, and let it play (dry run by default).
//!
//! Paths are found relative to the repository root (the first folder above
//! the working directory that contains `checkpoints/`), or set with the
//! environment variables `AUTO_PLAY_ROOT` and `LLAMA_SERVER`.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(not(windows))]
fn main() {
    eprintln!("auto_play only runs on Windows");
}

#[cfg(windows)]
fn main() -> eframe::Result {
    app::run()
}

#[cfg(windows)]
mod app {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, PoisonError};
    use std::thread::JoinHandle;
    use std::time::Duration;

    use anyhow::Context as _;
    use auto_play::agent::Agent;
    use auto_play::backend::llama_server::LlamaServer;
    use auto_play::backend::{Backend, ModelManifest};
    use auto_play::capture::{GameWindow, capture_screen, enable_dpi_awareness};
    use auto_play::control::{Control, Mode, Owner};
    use auto_play::controller::ControllerMap;
    use auto_play::executor::InputSink;
    use auto_play::hooks::{self, InputMonitor, Signals};
    use auto_play::input::{ClientRect, InputEvent};
    use auto_play::pad::{PhysicalPads, VirtualPadSink};
    use auto_play::privacy::PrivacyMasks;
    use auto_play::runner::{self, GameSource, RunConfig, SharedStatus, SignalSource, Status};
    use auto_play::sendinput::SendInputSink;
    use auto_play::wgc::WindowCapture;
    use eframe::egui;
    use image::RgbImage;

    const PORT: u16 = 8090;
    const COUNTDOWN_MS: u64 = 5000;
    const LOAD_TIMEOUT: Duration = Duration::from_secs(180);

    type Model = Box<dyn Backend>;

    pub fn run() -> eframe::Result {
        enable_dpi_awareness();
        let options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_inner_size([980.0, 620.0])
                .with_title("Genshin Agent"),
            ..Default::default()
        };
        eframe::run_native(
            "Genshin Agent",
            options,
            Box::new(|cc| Ok(Box::new(App::new(&cc.egui_ctx)))),
        )
    }

    fn repo_root() -> PathBuf {
        if let Some(root) = std::env::var_os("AUTO_PLAY_ROOT") {
            return PathBuf::from(root);
        }
        let start = std::env::current_dir().unwrap_or_default();
        start
            .ancestors()
            .find(|p| p.join("checkpoints").is_dir())
            .map_or(start.clone(), Path::to_path_buf)
    }

    fn list_checkpoints(root: &Path) -> Vec<String> {
        let mut out: Vec<String> = std::fs::read_dir(root.join("checkpoints"))
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().join("manifest.json").is_file())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        out.sort();
        out
    }

    /// Adds a system font with Japanese glyphs as a fallback, if one is installed.
    fn install_cjk_font(ctx: &egui::Context) {
        let windir =
            std::env::var_os("WINDIR").map_or_else(|| PathBuf::from("C:/Windows"), PathBuf::from);
        let Some(bytes) = ["YuGothM.ttc", "meiryo.ttc", "msgothic.ttc"]
            .iter()
            .find_map(|f| std::fs::read(windir.join("Fonts").join(f)).ok())
        else {
            return;
        };
        let mut fonts = egui::FontDefinitions::default();
        fonts
            .font_data
            .insert("cjk".into(), Arc::new(egui::FontData::from_owned(bytes)));
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            fonts.families.entry(family).or_default().push("cjk".into());
        }
        ctx.set_fonts(fonts);
    }

    /// The game window. Frames come from Windows Graphics Capture (works while
    /// covered; PrintWindow returns nothing useful for the game), or from a
    /// screen copy if that is unavailable (then the game must be in front).
    struct WinGame(GameWindow, Option<WindowCapture>);

    impl GameSource for WinGame {
        fn rect(&self) -> anyhow::Result<ClientRect> {
            self.0.client_rect()
        }
        fn focused(&self) -> bool {
            self.0.is_foreground()
        }
        fn grab(&mut self, rect: ClientRect) -> anyhow::Result<RgbImage> {
            match &self.1 {
                Some(wgc) => wgc.grab(rect),
                None => capture_screen(rect),
            }
        }
    }

    /// Keyboard/mouse hooks plus physical controllers (any pad use is user input).
    struct HookSignals(Arc<Mutex<InputMonitor>>, PhysicalPads);

    impl SignalSource for HookSignals {
        fn poll(&mut self) -> Signals {
            let mut sig = self.0.lock().unwrap_or_else(PoisonError::into_inner).poll();
            if self.1.active() {
                sig.pad_input_ms = Some(hooks::now_ms());
            }
            sig
        }
        fn now_ms(&self) -> u64 {
            hooks::now_ms()
        }
    }

    /// Dry run: input is planned but never sent.
    struct DiscardSink;

    impl InputSink for DiscardSink {
        fn send(&mut self, _event: InputEvent) -> anyhow::Result<()> {
            Ok(())
        }
    }

    /// How the agent's actions reach the game.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Output {
        /// SendInput keyboard and mouse.
        KeyboardMouse,
        /// Virtual Xbox 360 pad (ViGEmBus).
        Controller,
    }

    struct Loaded {
        name: String,
        manifest: ModelManifest,
        model: Option<Model>,
    }

    struct App {
        root: PathBuf,
        checkpoints: Vec<String>,
        selected: String,
        loaded: Option<Loaded>,
        loading: Option<(String, JoinHandle<anyhow::Result<LlamaServer>>)>,
        window_title: String,
        dry_run: bool,
        output: Output,
        mode: Mode,
        idle_resume_ms: u64,
        instruction: Arc<Mutex<String>>,
        instruction_edit: String,
        status: SharedStatus,
        stop: Arc<AtomicBool>,
        worker: Option<JoinHandle<Agent<Model>>>,
        monitor: Result<Arc<Mutex<InputMonitor>>, String>,
        texture: Option<(usize, egui::TextureHandle)>,
        error: String,
    }

    impl App {
        fn new(ctx: &egui::Context) -> Self {
            install_cjk_font(ctx);
            let root = repo_root();
            let checkpoints = list_checkpoints(&root);
            Self {
                selected: checkpoints.first().cloned().unwrap_or_default(),
                checkpoints,
                root,
                loaded: None,
                loading: None,
                window_title: "原神".into(),
                dry_run: true,
                output: Output::KeyboardMouse,
                mode: Mode::Agent,
                idle_resume_ms: 1500,
                instruction: Arc::default(),
                instruction_edit: String::new(),
                status: Arc::default(),
                stop: Arc::new(AtomicBool::new(false)),
                worker: None,
                monitor: InputMonitor::start()
                    .map(|m| Arc::new(Mutex::new(m)))
                    .map_err(|e| format!("{e:#}")),
                texture: None,
                error: String::new(),
            }
        }

        fn server_exe(&self) -> PathBuf {
            std::env::var_os("LLAMA_SERVER").map_or_else(
                || self.root.join("tools/llama.cpp/llama-server.exe"),
                PathBuf::from,
            )
        }

        fn running(&self) -> bool {
            self.worker.is_some()
        }

        fn start_load(&mut self) {
            self.loaded = None; // drops the old server first: one model on the GPU at a time
            let exe = self.server_exe();
            let dir = self.root.join("checkpoints").join(&self.selected);
            let handle =
                std::thread::spawn(move || LlamaServer::start(&exe, &dir, PORT, LOAD_TIMEOUT));
            self.loading = Some((self.selected.clone(), handle));
        }

        fn poll_load(&mut self) {
            if !self.loading.as_ref().is_some_and(|(_, h)| h.is_finished()) {
                return;
            }
            let Some((name, handle)) = self.loading.take() else {
                return;
            };
            let dir = self.root.join("checkpoints").join(&name);
            let result = handle
                .join()
                .map_err(|_| anyhow::anyhow!("loader thread panicked"))
                .and_then(|r| r)
                .and_then(|server| Ok((ModelManifest::load(&dir)?, server)));
            match result {
                Ok((manifest, server)) => {
                    self.loaded = Some(Loaded {
                        name,
                        manifest,
                        model: Some(Box::new(server)),
                    });
                    self.error.clear();
                }
                Err(e) => self.error = format!("load {name}: {e:#}"),
            }
        }

        fn start_run(&mut self) -> anyhow::Result<()> {
            let monitor = self
                .monitor
                .clone()
                .map_err(|e| anyhow::anyhow!("input hooks unavailable ({e}); refusing to start"))?;
            let loaded = self.loaded.as_mut().context("load a model first")?;
            let masks_path = self.root.join("spec/privacy_masks.toml");
            let masks = PrivacyMasks::from_toml(
                &std::fs::read_to_string(&masks_path)
                    .with_context(|| format!("privacy masks {}", masks_path.display()))?,
            )?;
            // Checked here for a clear error; the handle itself is not Send, so the runner looks it up again.
            GameWindow::find(&self.window_title)
                .with_context(|| format!("window {:?} not found", self.window_title))?;
            let title = self.window_title.clone();
            let pad_map = if self.output == Output::Controller && !self.dry_run {
                let path = self.root.join("spec/controller_map.toml");
                Some(ControllerMap::from_toml(
                    &std::fs::read_to_string(&path)
                        .with_context(|| format!("controller map {}", path.display()))?,
                )?)
            } else {
                None
            };
            let model = loaded.model.take().context("model busy")?;
            let cfg = RunConfig {
                dry_run: self.dry_run,
                countdown_ms: COUNTDOWN_MS,
                image_size: loaded.manifest.image_size,
                masks,
                max_steps: None,
                background: self.output == Output::Controller,
            };
            let mut agent = Agent::new(
                model,
                Control::new(self.mode, self.idle_resume_ms),
                loaded.manifest.frames,
                "",
            );
            *self
                .instruction
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = self.instruction_edit.clone();
            self.stop.store(false, Ordering::Relaxed);
            let (instruction, status, stop) = (
                Arc::clone(&self.instruction),
                Arc::clone(&self.status),
                Arc::clone(&self.stop),
            );
            self.worker = Some(std::thread::Builder::new().name("runner".into()).spawn(
                move || {
                    let Some(win) = GameWindow::find(&title) else {
                        runner::update(&status, |s| {
                            s.message = format!("window {title:?} not found")
                        });
                        return agent;
                    };
                    let wgc = match WindowCapture::start(win) {
                        Ok(c) => Some(c),
                        Err(e) if cfg.background => {
                            runner::update(&status, |s| {
                                s.message = format!("background capture unavailable: {e:#}")
                            });
                            return agent;
                        }
                        Err(_) => None, // screen copy; the game must be in front
                    };
                    let mut game = WinGame(win, wgc);
                    let mut ignore_slot = None;
                    let mut sink: Box<dyn InputSink> = if cfg.dry_run {
                        Box::new(DiscardSink)
                    } else if let Some(map) = pad_map {
                        match VirtualPadSink::new(&map) {
                            Ok(pad) => {
                                ignore_slot = pad.slot();
                                Box::new(pad)
                            }
                            Err(e) => {
                                runner::update(&status, |s| s.message = format!("{e:#}"));
                                return agent;
                            }
                        }
                    } else {
                        Box::new(SendInputSink)
                    };
                    let mut signals = HookSignals(monitor, PhysicalPads { ignore_slot });
                    runner::run(
                        &mut agent,
                        &mut game,
                        &mut signals,
                        sink.as_mut(),
                        &cfg,
                        &instruction,
                        &status,
                        &stop,
                    );
                    agent
                },
            )?);
            Ok(())
        }

        fn poll_worker(&mut self) {
            if !self.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                return;
            }
            let Some(handle) = self.worker.take() else {
                return;
            };
            match handle.join() {
                Ok(agent) => {
                    if let Some(l) = self.loaded.as_mut() {
                        l.model = Some(agent.into_backend());
                    }
                }
                Err(_) => {
                    self.loaded = None;
                    self.error = "runner thread panicked; model unloaded".into();
                }
            }
        }

        fn status(&self) -> Status {
            self.status
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        }

        fn model_row(&mut self, ui: &mut egui::Ui) {
            ui.horizontal(|ui| {
                ui.label("Model:");
                let busy = self.running() || self.loading.is_some();
                ui.add_enabled_ui(!busy, |ui| {
                    egui::ComboBox::from_id_salt("ckpt")
                        .selected_text(&self.selected)
                        .show_ui(ui, |ui| {
                            for c in &self.checkpoints {
                                ui.selectable_value(&mut self.selected, c.clone(), c);
                            }
                        });
                    if ui
                        .button("⟳")
                        .on_hover_text("Rescan checkpoints/")
                        .clicked()
                    {
                        self.checkpoints = list_checkpoints(&self.root);
                    }
                    if ui
                        .add_enabled(!self.selected.is_empty(), egui::Button::new("Load"))
                        .clicked()
                    {
                        self.start_load();
                    }
                    if ui
                        .add_enabled(self.loaded.is_some(), egui::Button::new("Unload"))
                        .clicked()
                    {
                        self.loaded = None;
                    }
                });
                match (&self.loading, &self.loaded) {
                    (Some((name, _)), _) => {
                        ui.colored_label(egui::Color32::YELLOW, format!("● Loading {name}…"))
                    }
                    (None, Some(l)) => ui.colored_label(
                        egui::Color32::GREEN,
                        format!(
                            "● Ready: {} ({} frames, {}x{})",
                            l.name,
                            l.manifest.frames,
                            l.manifest.image_size[0],
                            l.manifest.image_size[1]
                        ),
                    ),
                    (None, None) => ui.colored_label(egui::Color32::GRAY, "● Not loaded"),
                };
            });
            if self.checkpoints.is_empty() {
                ui.label(format!(
                    "No exported models in {}",
                    self.root.join("checkpoints").display()
                ));
            }
        }

        fn controls(&mut self, ui: &mut egui::Ui) {
            let running = self.running();
            ui.add_enabled_ui(!running, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Window title:");
                    ui.text_edit_singleline(&mut self.window_title);
                    ui.checkbox(&mut self.dry_run, "Dry run (no input sent)");
                });
                ui.horizontal(|ui| {
                    ui.label("Output:");
                    ui.radio_value(&mut self.output, Output::KeyboardMouse, "Keyboard / mouse");
                    ui.radio_value(&mut self.output, Output::Controller, "Controller (virtual Xbox pad)");
                    if self.output == Output::Controller {
                        ui.label("plays in the background (not minimized); menu clicks and the wheel are skipped");
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Mode:");
                    ui.radio_value(&mut self.mode, Mode::Agent, "Agent");
                    ui.radio_value(&mut self.mode, Mode::Manual, "Manual");
                    ui.radio_value(&mut self.mode, Mode::Copilot, "Copilot");
                    if self.mode == Mode::Copilot {
                        ui.label("resume after idle (ms):");
                        ui.add(egui::DragValue::new(&mut self.idle_resume_ms).range(300..=10_000));
                    }
                });
            });
            if !self.dry_run {
                ui.colored_label(egui::Color32::LIGHT_RED, match self.output {
                    Output::KeyboardMouse => "Real input: the agent will press keys and move the mouse. Automated input may violate the game's Terms of Service.",
                    Output::Controller => "Real input: the agent will drive a virtual controller. Automated input may violate the game's Terms of Service.",
                });
            }
            ui.horizontal(|ui| {
                ui.label("Prompt:");
                let edit = ui.add(
                    egui::TextEdit::singleline(&mut self.instruction_edit)
                        .hint_text("empty = autonomous")
                        .desired_width(520.0),
                );
                if edit.changed() {
                    *self
                        .instruction
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner) = self.instruction_edit.clone();
                }
            });
            ui.horizontal(|ui| {
                let can_start = !running && self.loaded.as_ref().is_some_and(|l| l.model.is_some());
                if ui
                    .add_enabled(can_start, egui::Button::new("▶ Start"))
                    .clicked()
                {
                    if let Err(e) = self.start_run() {
                        self.error = format!("{e:#}");
                    } else {
                        self.error.clear();
                    }
                }
                if ui
                    .add_enabled(running, egui::Button::new("■ Stop"))
                    .clicked()
                {
                    self.stop.store(true, Ordering::Relaxed);
                }
                ui.label("F8: emergency stop   F9: hand over (Copilot)");
            });
            if let Err(e) = &self.monitor {
                ui.colored_label(
                    egui::Color32::RED,
                    format!("Input hooks unavailable, Start is refused: {e}"),
                );
            }
        }

        fn live(&mut self, ui: &mut egui::Ui, s: &Status) {
            ui.horizontal_top(|ui| {
                if let Some(img) = &s.preview {
                    let key = Arc::as_ptr(img) as usize;
                    if self.texture.as_ref().is_none_or(|(k, _)| *k != key) {
                        let size = [img.width() as usize, img.height() as usize];
                        let color = egui::ColorImage::from_rgb(size, img.as_raw());
                        self.texture = Some((
                            key,
                            ui.ctx()
                                .load_texture("preview", color, egui::TextureOptions::LINEAR),
                        ));
                    }
                }
                let (w, h) = (640.0, 360.0);
                match &self.texture {
                    Some((_, tex)) => {
                        ui.image((tex.id(), egui::vec2(w, h)));
                    }
                    None => {
                        ui.add_sized([w, h], egui::Label::new("preview (masked model input)"));
                    }
                }
                ui.vertical(|ui| {
                    let owner = match s.owner {
                        Some(Owner::Agent) => ("AGENT", egui::Color32::GREEN),
                        Some(Owner::User) => ("USER", egui::Color32::LIGHT_BLUE),
                        Some(Owner::Stopped) | None => ("STOPPED", egui::Color32::GRAY),
                    };
                    ui.label(
                        egui::RichText::new(format!("Control: {}", owner.0))
                            .size(22.0)
                            .color(owner.1),
                    );
                    ui.label(format!(
                        "Step: {} ms   {:.1} Hz   #{}",
                        s.step_ms, s.hz, s.steps
                    ));
                    ui.label(format!("Status: {}", s.message));
                    ui.separator();
                    ui.label("Action:");
                    ui.monospace(s.action.as_deref().unwrap_or("-"));
                    ui.label("Thought:");
                    ui.label(s.thought.as_deref().unwrap_or("-"));
                });
            });
        }
    }

    impl eframe::App for App {
        fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
            self.poll_load();
            self.poll_worker();
            let s = self.status();
            egui::CentralPanel::default().show(ui, |ui| {
                self.model_row(ui);
                ui.separator();
                self.controls(ui);
                if !self.error.is_empty() {
                    ui.colored_label(egui::Color32::RED, &self.error);
                }
                ui.separator();
                self.live(ui, &s);
            });
            if self.running() || self.loading.is_some() {
                ui.ctx().request_repaint_after(Duration::from_millis(100));
            }
        }
    }

    impl Drop for App {
        fn drop(&mut self) {
            // Stop the run (releases all keys) before the model server goes away.
            self.stop.store(true, Ordering::Relaxed);
            if let Some(w) = self.worker.take() {
                let _ = w.join();
            }
        }
    }
}

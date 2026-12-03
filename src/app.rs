use crate::chat::ChatSession;
use crate::gen::{find_runs, GenOptions, Generator};
use eframe::egui;
use egui::{Color32, Key};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ChatSettings {
    pub model: Option<String>,
    pub system: String,
    pub temperature: f64,
    pub max_tokens: usize,
    pub seed: u64,
}

impl Default for ChatSettings {
    fn default() -> Self {
        Self {
            model: None,
            system: String::new(),
            temperature: 0.8,
            max_tokens: 200,
            seed: 42,
        }
    }
}

impl ChatSettings {
    fn settings_path() -> PathBuf {
        PathBuf::from("chat-settings.json")
    }

    fn save(&self) -> Result<(), String> {
        let data = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(Self::settings_path(), data).map_err(|e| e.to_string())
    }

    fn load() -> Result<Self, String> {
        let data = std::fs::read_to_string(Self::settings_path()).map_err(|e| e.to_string())?;
        serde_json::from_str(&data).map_err(|e| e.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone)]
struct Message {
    role: Role,
    text: String,
}

pub struct ChatApp {
    settings: ChatSettings,
    runs: Vec<PathBuf>,
    session: Option<Arc<Mutex<ChatSession>>>,
    transcript: Vec<Message>,
    input: String,
    rx: Option<Receiver<String>>,
    stop: Arc<AtomicBool>,
    status: String,
    gpu_label: String,
    generating: bool,
    feed_draft: String,
    teaching: bool,
    teach_rx: Option<Receiver<String>>,
}

const ACCENT: Color32 = Color32::from_rgb(0x4f, 0x9c, 0xff);

impl ChatApp {
    pub fn new(cc: &eframe::CreationContext) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let gpu_label = cc
            .wgpu_render_state
            .as_ref()
            .map(|rs| {
                let info = rs.adapter.get_info();
                format!("{} ({:?})", info.name, info.backend)
            })
            .unwrap_or_else(|| "GPU: using OpenGL fallback".to_string());

        let settings = ChatSettings::load().unwrap_or_default();
        let mut app = Self {
            settings,
            runs: Vec::new(),
            session: None,
            transcript: Vec::new(),
            input: String::new(),
            rx: None,
            stop: Arc::new(AtomicBool::new(false)),
            status: String::new(),
            gpu_label,
            generating: false,
            feed_draft: String::new(),
            teaching: false,
            teach_rx: None,
        };
        app.refresh_runs();
        if let Some(model) = app.settings.model.clone() {
            let exists = app.runs.iter().any(|r| r.display().to_string() == model)
                || Path::new(&model).join("model.safetensors").exists();
            if exists {
                app.load_model(&model);
            } else {
                app.settings.model = None;
                app.status = "saved model not found, pick one on the left".into();
            }
        }
        app
    }

    fn refresh_runs(&mut self) {
        self.runs = find_runs(Path::new("runs"));
    }

    fn load_model(&mut self, path: &str) {
        match Generator::load(Path::new(path)) {
            Ok(gen) => {
                self.session = Some(Arc::new(Mutex::new(ChatSession::new(
                    gen,
                    self.settings.system.clone(),
                ))));
                self.transcript.clear();
                self.settings.model = Some(path.to_string());
                let _ = self.settings.save();
                self.status = format!("loaded {path}");
            }
            Err(e) => {
                self.session = None;
                self.status = format!("load failed: {e}");
            }
        }
    }

    fn pick_run(&mut self, path: String) {
        if self.session.is_some() && self.settings.model.as_deref() == Some(path.as_str()) {
            return;
        }
        self.load_model(&path);
    }

    fn send(&mut self) {
        if self.generating || self.session.is_none() {
            return;
        }
        let msg = self.input.trim().to_string();
        if msg.is_empty() {
            return;
        }
        self.input.clear();
        self.transcript.push(Message {
            role: Role::User,
            text: msg.clone(),
        });
        self.transcript.push(Message {
            role: Role::Assistant,
            text: String::new(),
        });

        let (tx, rx) = std::sync::mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let session = self.session.clone().expect("checked above");
        let opts = GenOptions {
            temperature: self.settings.temperature,
            max_tokens: self.settings.max_tokens,
            seed: self.settings.seed,
        };
        let stop_flag = Arc::clone(&stop);
        std::thread::spawn(move || {
            let mut session = session.lock().unwrap_or_else(|e| e.into_inner());
            let _ = session.send(&msg, &opts, |chunk| {
                let _ = tx.send(chunk.to_string());
                !stop_flag.load(Ordering::Relaxed)
            });
        });
        self.rx = Some(rx);
        self.stop = stop;
        self.generating = true;
    }

    fn poll_generation(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.rx.take() else {
            return;
        };
        let mut done = false;
        loop {
            match rx.try_recv() {
                Ok(chunk) => {
                    if let Some(last) = self.transcript.last_mut() {
                        last.text.push_str(&chunk);
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    done = true;
                    break;
                }
            }
        }
        if done {
            self.generating = false;
        } else {
            self.rx = Some(rx);
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        }
    }

    fn poll_teaching(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.teach_rx.take() else {
            return;
        };
        let mut done = false;
        loop {
            match rx.try_recv() {
                Ok(msg) => self.status = msg,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    done = true;
                    break;
                }
            }
        }
        if done {
            self.teaching = false;
            self.refresh_runs();
        } else {
            self.teach_rx = Some(rx);
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
    }

    fn start_teach(&mut self) {
        if self.teaching || self.session.is_none() {
            return;
        }
        let text = self.feed_draft.trim().to_string();
        if text.is_empty() {
            self.status = "type some knowledge to feed first".into();
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let session = self.session.clone().expect("checked above");
        let seed = self.settings.seed;
        std::thread::spawn(move || {
            let mut session = session.lock().unwrap_or_else(|e| e.into_inner());
            let result = session
                .gen
                .teach(&text, 100, 0.003, seed, |step, total, _| {
                    let _ = tx.send(format!("teaching {step}/{total}"));
                    true
                });
            let _ = tx.send(match result {
                Ok(()) => "knowledge fed into weights (100 steps)".to_string(),
                Err(e) => format!("teach failed: {e}"),
            });
        });
        self.teach_rx = Some(rx);
        self.teaching = true;
        self.feed_draft.clear();
        self.status = "teaching...".into();
    }

    fn start_forget(&mut self) {
        if self.teaching || self.session.is_none() {
            return;
        }
        let session = self.session.clone().expect("checked above");
        std::thread::spawn(move || {
            let mut session = session.lock().unwrap_or_else(|e| e.into_inner());
            let _ = session.gen.forget();
        });
        self.status = "last knowledge removed".into();
    }

    fn settings_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("settings")
            .exact_width(280.0)
            .resizable(false)
            .frame(egui::Frame::new().inner_margin(egui::Margin::same(12)))
            .show(ctx, |ui| {
                ui.heading("Model");
                ui.add_space(6.0);
                if self.runs.is_empty() {
                    ui.label(
                        egui::RichText::new(
                            "no trained models found in runs/\n\ntrain one in a terminal:\n  mi-train-llm train --dataset <text file>",
                        )
                        .weak(),
                    );
                } else {
                    let current = self
                        .settings
                        .model
                        .clone()
                        .unwrap_or_else(|| "pick a model...".to_string());
                    egui::ComboBox::from_id_salt("model_pick")
                        .selected_text(current)
                        .width(ui.available_width())
                        .show_ui(ui, |ui| {
                            for run in self.runs.clone() {
                                let label = run.display().to_string();
                                if ui
                                    .selectable_label(
                                        self.settings.model.as_deref() == Some(label.as_str()),
                                        &label,
                                    )
                                    .clicked()
                                {
                                    self.pick_run(label);
                                }
                            }
                        });
                }
                ui.horizontal(|ui| {
                    if ui.small_button("Refresh").clicked() {
                        self.refresh_runs();
                    }
                });

                ui.add_space(12.0);
                ui.separator();
                ui.add_space(6.0);
                ui.heading("System prompt");
                ui.add_space(4.0);
                let before = self.settings.system.clone();
                egui::TextEdit::multiline(&mut self.settings.system)
                    .hint_text("sets the assistant's persona and rules")
                    .desired_rows(4)
                    .desired_width(ui.available_width())
                    .show(ui);
                if before != self.settings.system {
                    if let Some(session) = &self.session {
                        let mut session = session.lock().unwrap_or_else(|e| e.into_inner());
                        session.set_system(self.settings.system.clone());
                    }
                    let _ = self.settings.save();
                }

                ui.add_space(12.0);
                ui.separator();
                ui.add_space(6.0);
                ui.heading("Knowledge");
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(
                        "fed text is trained into the weights, not pasted into prompts. Erase restores a snapshot.",
                    )
                    .weak()
                    .small(),
                );
                egui::TextEdit::multiline(&mut self.feed_draft)
                    .hint_text("facts to feed into the model...")
                    .desired_rows(3)
                    .desired_width(ui.available_width())
                    .show(ui);
                ui.horizontal(|ui| {
                    if ui.add_enabled(!self.teaching && !self.feed_draft.trim().is_empty(), egui::Button::new("Feed"))
                        .clicked()
                    {
                        self.start_teach();
                    }
                    if ui.add_enabled(!self.teaching, egui::Button::new("Erase last")).clicked() {
                        self.start_forget();
                    }
                    if self.teaching {
                        ui.spinner();
                    }
                });

                ui.add_space(12.0);
                ui.separator();
                ui.add_space(6.0);
                ui.heading("Sampling");
                ui.add_space(4.0);
                ui.add(
                    egui::Slider::new(&mut self.settings.temperature, 0.0..=1.5)
                        .text("Temperature"),
                );
                ui.add(
                    egui::Slider::new(&mut self.settings.max_tokens, 20..=1000)
                        .step_by(10.0)
                        .text("Max reply length"),
                );
                if self.settings.temperature != 0.0 {
                    ui.add(
                        egui::Slider::new(&mut self.settings.seed, 0..=100_000)
                            .step_by(1.0)
                            .text("Seed"),
                    );
                }
            });
    }

    fn chat_panel(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::new().inner_margin(egui::Margin::same(16)))
            .show(ctx, |ui| {
                if self.transcript.is_empty() {
                    ui.vertical_centered(|ui| {
                        ui.add_space(ui.available_height() / 2.0 - 60.0);
                        ui.label(
                            egui::RichText::new("mi-train-llm chat")
                                .strong()
                                .size(20.0)
                                .color(ACCENT),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new(match self.session.is_some() {
                                true => "type below to talk with the loaded model",
                                false => "load a trained model on the left to start chatting",
                            })
                            .weak(),
                        );
                    });
                } else {
                    egui::ScrollArea::vertical()
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            for message in &self.transcript {
                                let (name, color) = match message.role {
                                    Role::User => ("you", Color32::GRAY),
                                    Role::Assistant => ("assistant", ACCENT),
                                };
                                ui.label(egui::RichText::new(name).small().color(color));
                                ui.label(egui::RichText::new(&message.text).size(15.0).color(
                                    match message.role {
                                        Role::User => Color32::from_gray(200),
                                        Role::Assistant => Color32::WHITE,
                                    },
                                ));
                                ui.add_space(8.0);
                            }
                        });
                }

                ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut self.input)
                                .hint_text(if self.session.is_some() {
                                    "say something..."
                                } else {
                                    "load a model first"
                                })
                                .desired_width(ui.available_width() - 110.0),
                        );
                        let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                        if enter {
                            resp.request_focus();
                        }
                        if self.teaching {
                            ui.label(egui::RichText::new("teaching...").weak());
                        } else if self.generating {
                            if ui.button("Stop").clicked() {
                                self.stop.store(true, Ordering::Relaxed);
                            }
                            ui.spinner();
                        } else {
                            let enabled = self.session.is_some() && !self.input.trim().is_empty();
                            if ui
                                .add_enabled(
                                    enabled,
                                    egui::Button::new(egui::RichText::new("Send").strong()),
                                )
                                .clicked()
                                || enter
                            {
                                self.send();
                            }
                        }
                    });
                });
            });
    }

    fn status_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("status_bar")
            .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(12, 6)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.monospace(format!("GPU: {}", self.gpu_label));
                    ui.separator();
                    if !self.status.is_empty() {
                        ui.monospace(&self.status);
                    }
                });
            });
    }

    fn top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top_bar")
            .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(12, 10)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("mi-train-llm chat")
                            .strong()
                            .size(17.0)
                            .color(ACCENT),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let text = if self.generating {
                            "generating..."
                        } else if self.session.is_some() {
                            "ready"
                        } else {
                            "no model"
                        };
                        ui.label(egui::RichText::new(text).weak());
                    });
                });
            });
    }
}

pub fn run() -> Result<(), String> {
    let viewport = egui::ViewportBuilder::default()
        .with_title("mi-train-llm chat")
        .with_inner_size([960.0, 640.0])
        .with_min_inner_size([760.0, 520.0]);
    let options = |renderer: eframe::Renderer| eframe::NativeOptions {
        viewport: viewport.clone(),
        renderer,
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            wgpu_setup: eframe::egui_wgpu::WgpuSetup::CreateNew(
                eframe::egui_wgpu::WgpuSetupCreateNew {
                    power_preference: eframe::wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                },
            ),
            ..Default::default()
        },
        ..Default::default()
    };

    eframe::run_native(
        "mi-train-llm chat",
        options(eframe::Renderer::Wgpu),
        Box::new(|cc| Ok(Box::new(ChatApp::new(cc)))),
    )
    .or_else(|err| {
        eprintln!("GPU renderer unavailable ({}), falling back to OpenGL", err);
        eframe::run_native(
            "mi-train-llm chat",
            options(eframe::Renderer::Glow),
            Box::new(|cc| Ok(Box::new(ChatApp::new(cc)))),
        )
    })
    .map_err(|e| e.to_string())
}

impl eframe::App for ChatApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_generation(ctx);
        self.poll_teaching(ctx);

        self.top_bar(ctx);
        self.settings_panel(ctx);
        self.status_bar(ctx);
        self.chat_panel(ctx);
    }
}

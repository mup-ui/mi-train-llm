use crate::config::TrainConfig;
use crate::trainer::{RunState, TrainerEvent, TrainerHandle};
use eframe::egui;
use egui::{Align2, Color32, FontId, Pos2, Sense, Stroke};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq)]
enum Tab {
    Train,
    Monitor,
    System,
}

pub struct TrainApp {
    config: TrainConfig,
    tab: Tab,
    handle: Option<TrainerHandle>,
    state: RunState,
    steps_done: u64,
    total_steps: u64,
    current_loss: f32,
    best_loss: f32,
    current_lr: f32,
    tokens_per_sec: f32,
    loss_history: Vec<[f64; 2]>,
    log: VecDeque<String>,
    gpu_label: String,
    run_started: Option<Instant>,
    error: Option<String>,
}

const ACCENT: Color32 = Color32::from_rgb(0x4f, 0x9c, 0xff);
const MAX_POINTS: usize = 2048;

impl TrainApp {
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

        let config = TrainConfig::load().unwrap_or_default();

        Self {
            config,
            tab: Tab::Train,
            handle: None,
            state: RunState::Idle,
            steps_done: 0,
            total_steps: 0,
            current_loss: 0.0,
            best_loss: f32::MAX,
            current_lr: 0.0,
            tokens_per_sec: 0.0,
            loss_history: Vec::new(),
            log: VecDeque::new(),
            gpu_label,
            run_started: None,
            error: None,
        }
    }

    fn log_line(&mut self, line: String) {
        let elapsed = self
            .run_started
            .map(|t| format!("[{:>7.1}s] ", t.elapsed().as_secs_f32()))
            .unwrap_or_default();
        self.log.push_back(format!("{}{}", elapsed, line));
        while self.log.len() > 400 {
            self.log.pop_front();
        }
    }

    fn pump_events(&mut self) {
        let handle = self.handle.take();
        if let Some(h) = handle.as_ref() {
            while let Ok(event) = h.try_recv() {
                self.on_event(event);
            }
        }
        self.handle = handle;
    }

    fn on_event(&mut self, event: TrainerEvent) {
        match event {
            TrainerEvent::Started => {
                self.log_line("training run started".to_string());
            }
            TrainerEvent::Step {
                step,
                total,
                loss,
                lr,
                tokens_per_sec,
            } => {
                self.total_steps = total;
                self.steps_done = step;
                self.current_loss = loss;
                self.current_lr = lr;
                self.tokens_per_sec = tokens_per_sec;
                self.best_loss = self.best_loss.min(loss);
                self.push_loss_point(step as f64, loss as f64);
            }
            TrainerEvent::Finished { final_loss } => {
                self.state = RunState::Finished;
                self.log_line(format!("run finished, final loss {:.4}", final_loss));
            }
            TrainerEvent::Failed(reason) => {
                self.state = RunState::Failed;
                self.error = Some(reason.clone());
                self.log_line(format!("run failed: {}", reason));
            }
        }
    }

    fn push_loss_point(&mut self, step: f64, loss: f64) {
        if self.loss_history.len() >= MAX_POINTS {
            self.loss_history = self
                .loss_history
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 2 == 0)
                .map(|(_, p)| *p)
                .collect();
            self.log_line("loss history downsampled".to_string());
        }
        self.loss_history.push([step, loss]);
    }

    fn running(&self) -> bool {
        self.handle
            .as_ref()
            .map(|h| h.is_running() && self.state == RunState::Running)
            .unwrap_or(false)
    }

    fn start_run(&mut self) {
        let handle = TrainerHandle::start(self.config.clone());
        self.handle = Some(handle);
        self.state = RunState::Running;
        self.steps_done = 0;
        self.current_loss = 0.0;
        self.best_loss = f32::MAX;
        self.loss_history.clear();
        self.error = None;
        self.run_started = Some(Instant::now());
        self.log_line(format!(
            "starting run: {} epochs, batch {}, lr {:.1e}, ctx {}, lora rank {}",
            self.config.epochs,
            self.config.batch_size,
            self.config.learning_rate,
            self.config.context_length,
            self.config.lora_rank
        ));
    }

    fn top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top_bar")
            .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(12, 10)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.add(egui::Label::new(
                        egui::RichText::new("mi-train-llm")
                            .strong()
                            .size(18.0)
                            .color(ACCENT),
                    ));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (text, color) = match self.state {
                            RunState::Idle => ("idle", Color32::GRAY),
                            RunState::Running => ("training", Color32::from_rgb(0x3f, 0xc1, 0x6f)),
                            RunState::Finished => ("finished", ACCENT),
                            RunState::Failed => ("failed", Color32::from_rgb(0xe5, 0x53, 0x53)),
                        };
                        ui.label(egui::RichText::new(text).strong().color(color));
                    });
                });
            });
    }

    fn side_nav(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("nav")
            .exact_width(140.0)
            .resizable(false)
            .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(8, 12)))
            .show(ctx, |ui| {
                ui.add_space(4.0);
                for (tab, label) in [
                    (Tab::Train, "Train"),
                    (Tab::Monitor, "Monitor"),
                    (Tab::System, "System"),
                ] {
                    let selected = self.tab == tab;
                    let text = egui::RichText::new(label).size(15.0);
                    let label = if selected { text.strong() } else { text };
                    if ui.selectable_label(selected, label).clicked() {
                        self.tab = tab;
                    }
                    ui.add_space(4.0);
                }
            });
    }

    fn status_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("status_bar")
            .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(12, 6)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.monospace(format!("GPU: {}", self.gpu_label));
                    ui.separator();
                    ui.monospace(format!(
                        "step {}/{}  loss {:.4}  lr {:.2e}  {:.0} tok/s",
                        self.steps_done,
                        self.total_steps,
                        self.current_loss,
                        self.current_lr,
                        self.tokens_per_sec
                    ));
                });
            });
    }

    fn train_panel(&mut self, ctx: &egui::Context) {
        let running = self.running();
        egui::CentralPanel::default()
            .frame(egui::Frame::new().inner_margin(egui::Margin::same(16)))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Model and data");
                    ui.add_space(6.0);
                    ui.add_enabled_ui(!running, |ui| {
                        Self::path_row(ui, "Model", &mut self.config.model_path, true);
                        Self::path_row(ui, "Dataset", &mut self.config.dataset_path, true);
                        Self::path_row(ui, "Output", &mut self.config.output_dir, false);
                    });

                    ui.add_space(12.0);
                    ui.separator();
                    ui.add_space(6.0);
                    ui.heading("Hyperparameters");
                    ui.add_space(6.0);
                    ui.add_enabled_ui(!running, |ui| {
                        let cfg = &mut self.config;
                        ui.add(egui::Slider::new(&mut cfg.epochs, 1..=100).text("Epochs"));
                        ui.add(
                            egui::DragValue::new(&mut cfg.learning_rate)
                                .speed(1e-5)
                                .range(1e-6..=1e-2)
                                .custom_formatter(|v, _| format!("{:.2e}", v))
                                .custom_parser(|s| s.parse::<f64>().ok()),
                        );
                        ui.label("Learning rate");
                        ui.add(
                            egui::Slider::new(&mut cfg.batch_size, 1..=128)
                                .step_by(1.0)
                                .text("Batch size"),
                        );
                        ui.add(
                            egui::Slider::new(&mut cfg.context_length, 128..=32768)
                                .step_by(128.0)
                                .text("Context length"),
                        );
                        ui.add(
                            egui::Slider::new(&mut cfg.lora_rank, 0..=128)
                                .step_by(1.0)
                                .text("LoRA rank (0 = full fine-tune)"),
                        );
                        ui.add(
                            egui::Slider::new(&mut cfg.seed, 0..=100_000)
                                .step_by(1.0)
                                .text("Seed"),
                        );
                    });

                    ui.add_space(12.0);
                    ui.separator();
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        let ready = !running
                            && !self.config.model_path.is_empty()
                            && !self.config.dataset_path.is_empty();
                        if ui
                            .add_enabled(
                                ready,
                                egui::Button::new(egui::RichText::new("Start training").strong()),
                            )
                            .clicked()
                        {
                            self.start_run();
                        }
                        if ui.add_enabled(running, egui::Button::new("Stop")).clicked() {
                            if let Some(h) = self.handle.as_ref() {
                                h.stop();
                            }
                            self.log_line("stop requested".to_string());
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(!running, egui::Button::new("Save config"))
                                .clicked()
                            {
                                let msg = match self.config.save() {
                                    Ok(()) => "config saved".to_string(),
                                    Err(e) => format!("config save failed: {}", e),
                                };
                                self.log_line(msg);
                            }
                            if ui
                                .add_enabled(!running, egui::Button::new("Load config"))
                                .clicked()
                            {
                                let msg = match TrainConfig::load() {
                                    Ok(cfg) => {
                                        self.config = cfg;
                                        "config loaded".to_string()
                                    }
                                    Err(e) => format!("config load failed: {}", e),
                                };
                                self.log_line(msg);
                            }
                        });
                    });

                    if let Some(err) = &self.error {
                        ui.add_space(8.0);
                        ui.label(
                            egui::RichText::new(err).color(Color32::from_rgb(0xe5, 0x53, 0x53)),
                        );
                    }
                });
            });
    }

    fn path_row(ui: &mut egui::Ui, label: &str, value: &mut String, pick_file: bool) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(label).monospace())
                .on_hover_text(match label {
                    "Model" => "Path to the base model to fine-tune",
                    "Dataset" => "Path to the training dataset (one example per line)",
                    _ => "Directory where run checkpoints and logs are written",
                });
            let width = ui.available_width() - 80.0;
            ui.add(
                egui::TextEdit::singleline(value)
                    .desired_width(width.max(240.0))
                    .hint_text(if pick_file {
                        "select a file..."
                    } else {
                        "runs"
                    }),
            );
            if ui.small_button("Browse").clicked() {
                let mut dialog = rfd::FileDialog::new();
                if !pick_file {
                    dialog = dialog.set_directory(".");
                }
                let picked = if pick_file {
                    dialog.pick_file().map(|p| p.display().to_string())
                } else {
                    dialog.pick_folder().map(|p| p.display().to_string())
                };
                if let Some(path) = picked {
                    *value = path;
                }
            }
        });
    }

    fn monitor_panel(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::new().inner_margin(egui::Margin::same(16)))
            .show(ctx, |ui| {
                ui.heading("Monitor");
                ui.add_space(8.0);

                let animated = ctx.animate_value_with_time(
                    egui::Id::new("run_progress"),
                    self.fraction() as f32,
                    0.2,
                );
                ui.add(
                    egui::ProgressBar::new(animated)
                        .show_percentage()
                        .text(format!(
                            "step {}/{}",
                            self.steps_done,
                            self.total_steps.max(1)
                        )),
                );

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    self.stat(ui, "loss", format!("{:.4}", self.current_loss));
                    self.stat(ui, "best", format!("{:.4}", self.best_loss));
                    self.stat(ui, "lr", format!("{:.2e}", self.current_lr));
                    self.stat(ui, "tok/s", format!("{:.0}", self.tokens_per_sec));
                    self.stat(ui, "eta", self.eta_text());
                });

                ui.add_space(12.0);
                loss_chart(ui, &self.loss_history);

                ui.add_space(12.0);
                ui.heading("Log");
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .max_height(ui.available_height())
                    .show(ui, |ui| {
                        for line in &self.log {
                            ui.monospace(line);
                        }
                    });
            });
    }

    fn stat(&self, ui: &mut egui::Ui, name: &str, value: String) {
        ui.vertical(|ui| {
            ui.label(egui::RichText::new(name).small().color(Color32::GRAY));
            ui.monospace(egui::RichText::new(value).strong());
        });
        ui.add_space(16.0);
    }

    fn fraction(&self) -> f64 {
        if self.total_steps == 0 {
            0.0
        } else {
            self.steps_done as f64 / self.total_steps as f64
        }
    }

    fn eta_text(&self) -> String {
        let Some(start) = self.run_started else {
            return "-".to_string();
        };
        if self.steps_done == 0 || self.state != RunState::Running {
            return "-".to_string();
        }
        let per_step = start.elapsed().as_secs_f64() / self.steps_done as f64;
        let remaining = (self.total_steps - self.steps_done) as f64 * per_step;
        format!("{:.0}m {:.0}s", remaining / 60.0, remaining % 60.0)
    }

    fn system_panel(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::new().inner_margin(egui::Margin::same(16)))
            .show(ctx, |ui| {
                ui.heading("System");
                ui.add_space(8.0);
                ui.monospace(format!("GPU: {}", self.gpu_label));
                ui.monospace("Backend: native desktop (wgpu, DirectX 12 or Vulkan)");
                ui.add_space(12.0);
                ui.separator();
                ui.add_space(8.0);
                ui.heading("Requirements");
                ui.add_space(4.0);
                ui.label("Desktop only. This is a native Windows executable, NOT meant for phones or tablets.");
                ui.add_space(6.0);
                for line in [
                    "Windows 10/11 64-bit",
                    "GPU: AMD Radeon or NVIDIA GeForce GTX (Vulkan or DirectX 12 capable)",
                    "CPU alternative: AMD Ryzen (or any modern x86-64 quad-core)",
                    "8 GB RAM minimum",
                    "No browser, no web view, no runtime dependencies",
                ] {
                    ui.label(format!("\u{2022} {}", line));
                }
            });
    }
}

fn loss_chart(ui: &mut egui::Ui, points: &[[f64; 2]]) {
    let size = egui::vec2(ui.available_width(), 200.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::from_gray(16));

    if points.len() < 2 {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "no training data yet",
            FontId::proportional(14.0),
            Color32::GRAY,
        );
        return;
    }

    let max_loss = points.iter().map(|p| p[1]).fold(0.0f64, f64::max).max(0.1) * 1.05;
    let min_step = points.first().map(|p| p[0]).unwrap_or(0.0);
    let max_step = points.last().map(|p| p[0]).unwrap_or(1.0);
    let span = (max_step - min_step).max(1.0);

    for tick in 1..=4 {
        let y = rect.bottom() - rect.height() * (tick as f32 / 5.0);
        painter.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            Stroke::new(1.0_f32, Color32::from_gray(34)),
        );
        painter.text(
            Pos2::new(rect.left() + 6.0, y - 8.0),
            Align2::LEFT_TOP,
            format!("{:.1}", max_loss * tick as f64 / 5.0),
            FontId::monospace(10.0),
            Color32::from_gray(96),
        );
    }

    let mapped: Vec<Pos2> = points
        .iter()
        .map(|p| {
            let x = rect.left() + ((p[0] - min_step) / span) as f32 * rect.width();
            let y = rect.bottom() - (p[1] / max_loss) as f32 * rect.height();
            Pos2::new(x, y)
        })
        .collect();
    painter.add(egui::Shape::line(mapped, Stroke::new(1.5_f32, ACCENT)));
}

impl eframe::App for TrainApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.pump_events();

        self.top_bar(ctx);
        self.side_nav(ctx);
        self.status_bar(ctx);

        match self.tab {
            Tab::Train => self.train_panel(ctx),
            Tab::Monitor => self.monitor_panel(ctx),
            Tab::System => self.system_panel(ctx),
        }

        if self.running() {
            ctx.request_repaint_after(Duration::from_millis(33));
        }
    }
}

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod config;
mod trainer;

use eframe::egui;

fn main() -> eframe::Result {
    let viewport = egui::ViewportBuilder::default()
        .with_title("mi-train-llm")
        .with_inner_size([1120.0, 720.0])
        .with_min_inner_size([880.0, 560.0]);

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
        "mi-train-llm",
        options(eframe::Renderer::Wgpu),
        Box::new(|cc| Ok(Box::new(app::TrainApp::new(cc)))),
    )
    .or_else(|err| {
        eprintln!("GPU renderer unavailable ({}), falling back to OpenGL", err);
        eframe::run_native(
            "mi-train-llm",
            options(eframe::Renderer::Glow),
            Box::new(|cc| Ok(Box::new(app::TrainApp::new(cc)))),
        )
    })
}

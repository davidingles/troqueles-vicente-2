#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod fold_3d;
mod geometry;
mod icons;
mod io_cad;
mod library;
mod model;
mod palletize;
mod parametric;
mod parts;
mod planar;
mod publish;
mod renderer_2d;
mod spatial;
mod templates;
mod viewport_3d;

use app::CadApp;

fn main() -> eframe::Result<()> {
    // Force high-performance discrete GPU (e.g. NVIDIA GTX 1660 Ti) with minimum latency:
    // - PresentMode::AutoNoVsync (Immediate / Mailbox) eliminates the 33-50ms FIFO VSync queue on 60Hz monitors.
    // - desired_maximum_frame_latency = 1 eliminates triple-buffering input lag.
    // - multisampling = 0 avoids 4x MSAA overhead on 4K displays (egui already does per-vertex feathering AA).
    let mut wgpu_setup = eframe::egui_wgpu::WgpuSetupCreateNew::default();
    wgpu_setup.power_preference = eframe::wgpu::PowerPreference::HighPerformance;

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Troqueles Vicente 2.0 — Motor CAD Rust/wgpu Nativo")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 620.0]),
        renderer: eframe::Renderer::Wgpu,
        vsync: false,
        multisampling: 0,
        depth_buffer: 0,
        stencil_buffer: 0,
        dithering: false,
        hardware_acceleration: eframe::HardwareAcceleration::Required,
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            present_mode: eframe::wgpu::PresentMode::AutoNoVsync,
            desired_maximum_frame_latency: Some(1),
            wgpu_setup: eframe::egui_wgpu::WgpuSetup::CreateNew(wgpu_setup),
            ..Default::default()
        },
        ..Default::default()
    };

    eframe::run_native(
        "Troqueles Vicente 2.0",
        options,
        Box::new(|cc| Ok(Box::new(CadApp::new(cc)))),
    )
}

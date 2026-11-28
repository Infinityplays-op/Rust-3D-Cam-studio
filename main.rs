pub mod app;
pub mod cam;
pub mod sender;
pub mod viewport;

use app::ReliefCamApp;
use eframe::egui;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Glow,
        depth_buffer: 24,
        viewport: egui::ViewportBuilder::default()
            .with_title("Rust 3D Relief CAM")
            .with_inner_size([1280.0, 800.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Rust 3D Relief CAM",
        options,
        Box::new(|cc| Ok(Box::new(ReliefCamApp::new(cc)))),
    )
}

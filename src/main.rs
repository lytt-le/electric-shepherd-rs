mod app;
mod autocam;
mod engine;
mod evolve;
mod genome;
mod headless;
mod json;
mod library;
mod palette;
mod render_out;
mod rng;
mod shaders;
mod sound;
mod stream;
mod synth;
mod variations;

use eframe::egui;
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--bench") => return headless::bench(&args[1..]),
        Some("--still") => return headless::still(&args[1..]),
        Some("--video") => return headless::video(&args[1..]),
        Some("--thumbs") => return headless::thumbs(&args[1..]),
        Some("--turntable") => return headless::turntable(&args[1..]),
        Some("--sound-demo") => return headless::sound_demo(&args[1..]),
        Some("--help" | "-h") => {
            println!(
                "electric-shepherd            open the app\n\
                 electric-shepherd --still SEED OUT.png [W H PASSES]   render one sheep\n\
                 electric-shepherd --video OUT [SECONDS] [sheep|flock|endless]   render a video\n\
                 electric-shepherd --turntable SEED OUT.mkv [SECONDS]   one orbit around a sheep\n\
                 electric-shepherd --sound-demo OUT.mkv [SEED]   hear the sound follow the sheep\n\
                 electric-shepherd --bench [N]                         chaos-game throughput"
            );
            return;
        }
        _ => {}
    }

    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    // Vulkan/Metal/DX12 only: the renderer needs shader atomics GL lacks
    setup.instance_descriptor.backends = wgpu::Backends::PRIMARY;
    setup.power_preference = wgpu::PowerPreference::HighPerformance;
    setup.device_descriptor = Arc::new(|adapter| {
        let want = engine::Engine::required_features() | engine::Engine::optional_features();
        let lim = adapter.limits();
        wgpu::DeviceDescriptor {
            label: Some("electric-shepherd"),
            required_features: adapter.features() & want,
            required_limits: wgpu::Limits {
                max_texture_dimension_2d: 8192.min(lim.max_texture_dimension_2d),
                max_storage_buffer_binding_size: lim.max_storage_buffer_binding_size,
                max_buffer_size: lim.max_buffer_size,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        }
    });
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Electric Shepherd")
            .with_app_id("electric-shepherd")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([640.0, 400.0]),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(setup),
            ..Default::default()
        },
        ..Default::default()
    };
    let res = eframe::run_native(
        "Electric Shepherd",
        options,
        Box::new(|cc| match app::App::new(cc) {
            Ok(a) => Ok(Box::new(a) as Box<dyn eframe::App>),
            Err(e) => Err(e.into()),
        }),
    );
    if let Err(e) = res {
        eprintln!("electric-shepherd: {e}");
        std::process::exit(1);
    }
}

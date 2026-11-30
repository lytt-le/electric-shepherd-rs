//! Headless GPU use: benchmarks, CLI stills and tests, with no window.

use crate::engine::{Engine, Mode, Target};
use crate::genome::{self, GenOpts};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub fn device() -> Result<(wgpu::Device, wgpu::Queue), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("no GPU adapter: {e}"))?;
    if !adapter.features().contains(Engine::required_features()) {
        return Err("this GPU lacks 32-bit float atomics (VK_EXT_shader_atomic_float)".into());
    }
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("electric-shepherd headless"),
        required_features: Engine::required_features() | (adapter.features() & Engine::optional_features()),
        required_limits: wgpu::Limits {
            max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
            max_buffer_size: adapter.limits().max_buffer_size,
            ..wgpu::Limits::default()
        },
        ..Default::default()
    }))
    .map_err(|e| e.to_string())
}

pub fn write_png(path: &str, w: u32, h: u32, rgba: &[u8]) -> Result<(), String> {
    let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().map_err(|e| e.to_string())?;
    wr.write_image_data(rgba).map_err(|e| e.to_string())?;
    Ok(())
}

fn engine() -> Arc<Mutex<Engine>> {
    let (d, q) = device().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    Engine::new(d, q)
}

/// `--still SEED OUT.png [W H PASSES]`
pub fn still(args: &[String]) {
    let seed: u32 = args.first().and_then(|s| s.parse().ok()).unwrap_or(1);
    let out = args.get(1).cloned().unwrap_or_else(|| "still.png".into());
    let w: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1280);
    let h: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(720);
    let passes: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(400);
    let eng = engine();
    let mut g = genome::random_genome(seed, &GenOpts::default());
    let mut t = Target::new(eng, w, h, 2, 1024);
    t.auto_fit(&mut g, 30);
    t.set_genome(&g, false);
    t.warm();
    let t0 = Instant::now();
    t.render_still(&g, passes, 48);
    let px = t.read_pixels();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "{} ({}): {}x{}, {:.0}M samples in {:.2}s",
        g.name,
        seed,
        w,
        h,
        t.sample_count / 1e6,
        dt
    );
    write_png(&out, w, h, &px).unwrap();
}

/// `--bench` : samples/second, generic vs specialised shader.
pub fn bench(args: &[String]) {
    let n: u32 = args.first().and_then(|s| s.parse().ok()).unwrap_or(12);
    let eng = engine();
    let mut t = Target::new(eng.clone(), 1920, 1080, 2, 1024);
    let mut totals = [0f64; 2];
    let mut samples = [0f64; 2];
    for i in 0..n {
        let mut g = genome::random_genome(1000 + i * 7919, &GenOpts::default());
        t.auto_fit(&mut g, 20);
        for (mode, spec) in [(0usize, false), (1usize, true)] {
            eng.lock().unwrap().specialise = spec;
            t.set_genome(&g, false);
            if spec {
                t.warm();
            }
            t.mode = Mode::Animate;
            t.decay = 0.93;
            // warm-up
            t.step(64);
            t.present();
            let _ = t.read_pixels();
            let t0 = Instant::now();
            let frames = 20;
            for _ in 0..frames {
                t.step(64);
                t.present();
            }
            let _ = t.read_pixels(); // sync
            let dt = t0.elapsed().as_secs_f64();
            // sample_count decays in animate mode; count what was issued
            let issued = t.n_points() as f64 * 64.0 * frames as f64;
            totals[mode] += dt;
            samples[mode] += issued;
        }
    }
    println!(
        "generic:     {:.0} M samples/s",
        samples[0] / totals[0] / 1e6
    );
    println!(
        "specialised: {:.0} M samples/s",
        samples[1] / totals[1] / 1e6
    );
}

/// `--video OUT [SECONDS] [sheep|flock|endless]` : offline render, no window.
pub fn video(args: &[String]) {
    use crate::library::{Library, RenderSource, Settings};
    let Some(out) = args.first() else {
        eprintln!("usage: --video OUT.mkv [SECONDS] [sheep|flock|endless]");
        std::process::exit(2);
    };
    let mut s = Settings::load();
    if let Some(sec) = args.get(1).and_then(|x| x.parse().ok()) {
        s.render_seconds = sec;
    }
    s.render_source = match args.get(2).map(String::as_str) {
        Some("sheep") => RenderSource::Sheep,
        Some("flock") => RenderSource::Flock,
        _ => RenderSource::Endless,
    };
    let ext = std::path::Path::new(out).extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext.is_empty() {
        s.render_codec = "png".into();
    } else if !crate::render_out::available_codecs().contains(&s.render_codec.as_str())
        || crate::render_out::codec(&s.render_codec).ext != ext
    {
        if let Some(c) = crate::render_out::available_codecs()
            .into_iter()
            .find(|c| crate::render_out::codec(c).ext == ext)
        {
            s.render_codec = c.into();
        }
    }
    let lib = Library::load();
    let eng = engine();
    let mut g = genome::random_genome(crate::rng::random_u32(), &s.gen_opts());
    if g.loop_.animators.is_empty() {
        g.loop_ = genome::random_loop(&mut crate::rng::Rng::random(), &g);
    }
    {
        let mut t = Target::new(eng.clone(), s.render_w, s.render_h, 1, 256);
        t.auto_fit(&mut g, 30);
    }
    let mut job = match crate::render_out::RenderJob::start(eng, &s, &lib, &[], &g, None, out.into()) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let t0 = Instant::now();
    let mut last = 0;
    while job.tick(&s, &lib, std::time::Duration::from_millis(250)) {
        if job.frame / 30 != last {
            last = job.frame / 30;
            eprint!("\r{:?} frame {}/{}   ", job.phase, job.frame, job.total_frames);
        }
    }
    eprintln!();
    println!("{:?}: {} ({} frames in {:.1}s)", job.phase, job.message, job.frame, t0.elapsed().as_secs_f64());
}

/// `--thumbs` : debugging aid, prints fitness stats for a few thumbnails.
pub fn thumbs(args: &[String]) {
    let dir = args.first().cloned().unwrap_or_else(|| ".".into());
    let eng = engine();
    let mut t = Target::new(eng, 256, 160, 1, 128);
    for seed in 1..=8u32 {
        let mut g = genome::random_genome(seed * 7919, &GenOpts::default());
        t.auto_fit(&mut g, 20);
        t.set_genome(&g, false);
        t.mode = Mode::Refine;
        t.reset_points(g.seed.max(1));
        t.step(240);
        t.present();
        let px = t.read_pixels();
        let st = crate::evolve::measure(&px, 256, 160);
        println!(
            "{seed}: cov {:.3} ent {:.2} luma {:.2}±{:.2} col {:.3} edge {:.3} -> {:.2}  (samples {:.1}M, grain {:.3}, glow {:.2})",
            st.coverage, st.entropy, st.mean_luma, st.std_luma, st.colorfulness, st.edge,
            crate::evolve::fitness(&st, &Default::default()), t.sample_count / 1e6, g.render.grain, g.render.glow
        );
        write_png(&format!("{dir}/thumb{seed}.png"), 256, 160, &px).unwrap();
    }
}

/// `--turntable SEED OUT.mkv [SECONDS]` : one full orbit around a sheep.
pub fn turntable(args: &[String]) {
    use crate::library::{Library, RenderSource, Settings};
    let seed: u32 = args.first().and_then(|s| s.parse().ok()).unwrap_or(1);
    let Some(out) = args.get(1) else {
        eprintln!("usage: --turntable SEED OUT.mkv [SECONDS]");
        std::process::exit(2);
    };
    let secs: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8.0);
    let mut s = Settings::load();
    s.render_source = RenderSource::Sheep;
    s.render_seconds = secs;
    let ext = std::path::Path::new(out).extension().and_then(|e| e.to_str()).unwrap_or("");
    if let Some(c) = crate::render_out::available_codecs().into_iter().find(|c| crate::render_out::codec(c).ext == ext) {
        s.render_codec = c.into();
    }
    let eng = engine();
    let mut g = genome::random_genome(seed, &s.gen_opts());
    // nothing but the orbit, so what moves is the viewpoint
    g.loop_ = genome::Loop {
        enabled: true,
        seconds: secs,
        animators: vec![genome::Animator { t: "camorbit".into(), x: None, s: None, q: None, k: 1, a: 1.0, p: 0.0 }],
    };
    {
        let mut t = Target::new(eng.clone(), s.render_w, s.render_h, 1, 256);
        t.auto_fit(&mut g, 30);
    }
    let lib = Library::load();
    let mut job = match crate::render_out::RenderJob::start(eng, &s, &lib, &[], &g, None, out.into()) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let t0 = Instant::now();
    while job.tick(&s, &lib, std::time::Duration::from_millis(250)) {}
    println!("{} ({seed}): {:?} {} in {:.1}s", g.name, job.phase, job.message, t0.elapsed().as_secs_f64());
}

//! The wgpu flame engine.
//!
//! Per frame:
//!   1. (animate mode) fade the accumulation buffer by `decay`
//!   2. chaos game: one compute dispatch iterates every particle N times and
//!      splats each sample into the f32 accumulation buffer with atomics
//!   3. tonemap -> toned (rgba16f)
//!   4. optional a-trous denoise, ping-ponging toned <-> toned_b
//!   5. optional glow (prefilter + separable blur at quarter res)
//!   6. composite -> output (rgba8), which the UI shows and exports read

use crate::evolve::{self, Stats};
use crate::genome::{self, Genome, GpuGenome};
use crate::shaders;
use std::collections::HashMap;
use std::sync::mpsc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// Longest edge of the coarse density grid that auto-framing reads back.
const FIT_MAX: u32 = 256;
/// Iterations per thread per dispatch. Long enough to amortise the state
/// load/store, short enough that no single dispatch runs long.
const MAX_ITERS_PER_DISPATCH: u32 = 48;
/// Most samples folded into the fixed-point lanes between resolves (64-bit
/// path). Bounds the worst case - every sample on one pixel - so the scale
/// never drops below ~70 steps per unit.
const RESOLVE_SAMPLES: u64 = 32 << 20;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ResolveParams {
    n: u32,
    decay: f32,
    inv_scale: f32,
    _a: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
struct ChaosParams {
    center: [f32; 2],
    scale: [f32; 2],
    rot: [f32; 2],
    jitter: f32,
    mirror: f32,
    sym_a: u32,
    sym_b: u32,
    sym_mix: f32,
    has_final: u32,
    num_xforms: u32,
    iters: u32,
    fuse_iters: u32,
    n_points: u32,
    acc_w: u32,
    acc_h: u32,
    seed: u32,
    reset_pos: u32,
    qscale: f32,
    _q: [u32; 3],
    cam: [[f32; 4]; 3],
    center_z: f32,
    persp: f32,
    dof: f32,
    focus: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FadeParams {
    n: u32,
    decay: f32,
    _a: u32,
    _b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ReduceParams {
    acc_size: [u32; 2],
    src_origin: [u32; 2],
    src_size: [u32; 2],
    out_size: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ToneParams {
    out_size: [i32; 2],
    ss: i32,
    de: i32,
    density_scale: f32,
    brightness: f32,
    inv_gamma: f32,
    gamma_threshold: f32,
    vibrancy: f32,
    highlight: f32,
    de_radius: f32,
    de_alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DenoiseParams {
    size: [i32; 2],
    stride: i32,
    _pad: i32,
    sigma_l: f32,
    sigma_a: f32,
    _p2: f32,
    _p3: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BlurParams {
    dir: [f32; 2],
    threshold: f32,
    prefilter: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CompParams {
    background: [f32; 4],
    glow: f32,
    saturation: f32,
    hue_shift: f32,
    contrast: f32,
    vignette: f32,
    grain: f32,
    time: f32,
    _pad: f32,
}

#[derive(Clone)]
struct ChaosPipes {
    splat: wgpu::ComputePipeline,
    fuse: wgpu::ComputePipeline,
}

enum Special {
    Pending,
    Ready(ChaosPipes),
    Failed,
}

pub type StructKey = Vec<Vec<u16>>;

/// Shared pipelines. One per device; any number of [`Target`]s use it.
pub struct Engine {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    chaos_bgl: wgpu::BindGroupLayout,
    chaos_layout: wgpu::PipelineLayout,
    generic: ChaosPipes,
    seed_pipe: wgpu::ComputePipeline,
    special: HashMap<StructKey, Special>,
    special_rx: mpsc::Receiver<(StructKey, Option<ChaosPipes>)>,
    special_tx: mpsc::Sender<(StructKey, Option<ChaosPipes>)>,
    pub specialise: bool,
    /// background compiles in flight; joined on drop, since a driver still
    /// compiling while the process tears down can crash it
    compiles: Vec<std::thread::JoinHandle<()>>,
    /// 64-bit fixed-point splatting (two atomics per sample) is available
    pub int64: bool,
    resolve_bgl: wgpu::BindGroupLayout,
    resolve_pipe: wgpu::ComputePipeline,
    fade_bgl: wgpu::BindGroupLayout,
    fade_pipe: wgpu::ComputePipeline,
    reduce_bgl: wgpu::BindGroupLayout,
    reduce_pipe: wgpu::ComputePipeline,
    tone_bgl: wgpu::BindGroupLayout,
    tone_pipe: wgpu::RenderPipeline,
    dn_bgl: wgpu::BindGroupLayout,
    dn_pipe: wgpu::RenderPipeline,
    blur_bgl: wgpu::BindGroupLayout,
    blur_pipe: wgpu::RenderPipeline,
    comp_bgl: wgpu::BindGroupLayout,
    comp_pipe: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    start: std::time::Instant,
}

fn bgl_entry(binding: u32, vis: wgpu::ShaderStages, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: vis, ty, count: None }
}
fn uniform_ty() -> wgpu::BindingType {
    wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }
}
fn storage_ty(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}
fn tex_ty() -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    }
}

const TONED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

fn compile_chaos(device: &wgpu::Device, layout: &wgpu::PipelineLayout, src: &str, label: &str) -> ChaosPipes {
    compile_chaos_with(device, layout, src, label, false).0
}

fn compile_chaos_with(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    src: &str,
    label: &str,
    with_seed: bool,
) -> (ChaosPipes, Option<wgpu::ComputePipeline>) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let mk = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    (ChaosPipes { splat: mk("iterate_splat"), fuse: mk("iterate_fuse") }, with_seed.then(|| mk("seed_points")))
}

impl Engine {
    pub fn required_features() -> wgpu::Features {
        wgpu::Features::SHADER_FLOAT32_ATOMIC
    }

    /// Used when present: halves the atomics per sample.
    pub fn optional_features() -> wgpu::Features {
        wgpu::Features::SHADER_INT64 | wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS
    }

    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Arc<std::sync::Mutex<Engine>> {
        let cs = wgpu::ShaderStages::COMPUTE;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let chaos_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("chaos"),
            entries: &[
                bgl_entry(0, cs, uniform_ty()),
                bgl_entry(1, cs, uniform_ty()),
                bgl_entry(2, cs, storage_ty(false)),
                bgl_entry(3, cs, storage_ty(false)),
                bgl_entry(4, cs, storage_ty(false)),
            ],
        });
        let chaos_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("chaos"),
            bind_group_layouts: &[Some(&chaos_bgl)],
            immediate_size: 0,
        });
        let int64 = device.features().contains(Self::optional_features())
            && std::env::var("ES_NO_INT64").is_err();
        let generic_src = shaders::chaos_module(None, int64);
        let (generic, seed_pipe) = compile_chaos_with(&device, &chaos_layout, &generic_src, "chaos-generic", true);
        let seed_pipe = seed_pipe.unwrap();

        let compute = |src: &str, entry: &str, bgl: &wgpu::BindGroupLayout| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let fade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fade"),
            entries: &[bgl_entry(0, cs, uniform_ty()), bgl_entry(1, cs, storage_ty(false))],
        });
        let fade_pipe = compute(shaders::ACCUM_UTIL, "fade", &fade_bgl);
        let reduce_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("reduce"),
            entries: &[
                bgl_entry(0, cs, uniform_ty()),
                bgl_entry(1, cs, storage_ty(true)),
                bgl_entry(2, cs, storage_ty(false)),
            ],
        });
        let reduce_pipe = compute(shaders::REDUCE, "reduce", &reduce_bgl);
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resolve"),
            entries: &[
                bgl_entry(0, cs, uniform_ty()),
                bgl_entry(1, cs, storage_ty(false)),
                bgl_entry(2, cs, storage_ty(false)),
            ],
        });
        let resolve_pipe = compute(shaders::RESOLVE, "resolve", &resolve_bgl);

        let render = |fs_src: &str, label: &str, bgl: &wgpu::BindGroupLayout, fmt: wgpu::TextureFormat| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(shaders::post_module(fs_src).into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: fmt,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let tone_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tone"),
            entries: &[bgl_entry(0, fs, uniform_ty()), bgl_entry(1, fs, storage_ty(true))],
        });
        let tone_pipe = render(shaders::FS_TONEMAP, "tonemap", &tone_bgl, TONED_FORMAT);
        let dn_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("denoise"),
            entries: &[bgl_entry(0, fs, uniform_ty()), bgl_entry(1, fs, tex_ty())],
        });
        let dn_pipe = render(shaders::FS_DENOISE, "denoise", &dn_bgl, TONED_FORMAT);
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blur"),
            entries: &[
                bgl_entry(0, fs, uniform_ty()),
                bgl_entry(1, fs, tex_ty()),
                bgl_entry(2, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        });
        let blur_pipe = render(shaders::FS_BLUR, "blur", &blur_bgl, TONED_FORMAT);
        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite"),
            entries: &[
                bgl_entry(0, fs, uniform_ty()),
                bgl_entry(1, fs, tex_ty()),
                bgl_entry(2, fs, tex_ty()),
                bgl_entry(3, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        });
        let comp_pipe = render(shaders::FS_COMPOSITE, "composite", &comp_bgl, OUTPUT_FORMAT);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear-clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (special_tx, special_rx) = mpsc::channel();
        Arc::new(std::sync::Mutex::new(Engine {
            device,
            queue,
            chaos_bgl,
            chaos_layout,
            generic,
            seed_pipe,
            special: HashMap::new(),
            special_rx,
            special_tx,
            specialise: true,
            compiles: vec![],
            int64,
            resolve_bgl,
            resolve_pipe,
            fade_bgl,
            fade_pipe,
            reduce_bgl,
            reduce_pipe,
            tone_bgl,
            tone_pipe,
            dn_bgl,
            dn_pipe,
            blur_bgl,
            blur_pipe,
            comp_bgl,
            comp_pipe,
            sampler,
            start: std::time::Instant::now(),
        }))
    }

    /// The chaos pipelines for this structure. Specialised shaders compile on
    /// a background thread; until one is ready the generic shader is used, so
    /// a new structure never stalls a frame.
    fn chaos_for(&mut self, key: &StructKey) -> ChaosPipes {
        while let Ok((k, p)) = self.special_rx.try_recv() {
            self.special.insert(k, p.map_or(Special::Failed, Special::Ready));
        }
        if !self.specialise {
            return self.generic.clone();
        }
        match self.special.get(key) {
            Some(Special::Ready(p)) => return p.clone(),
            Some(Special::Pending) | Some(Special::Failed) => return self.generic.clone(),
            None => {}
        }
        // bound the cache: a long endless stream visits many structures
        if self.special.len() > 256 {
            self.special.retain(|_, v| matches!(v, Special::Pending));
        }
        self.special.insert(key.clone(), Special::Pending);
        let device = self.device.clone();
        let layout = self.chaos_layout.clone();
        let tx = self.special_tx.clone();
        let k = key.clone();
        let int64 = self.int64;
        self.compiles.retain(|h| !h.is_finished());
        let h = std::thread::spawn(move || {
            let src = shaders::chaos_module(Some(&k), int64);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                compile_chaos(&device, &layout, &src, "chaos-special")
            }));
            let _ = tx.send((k, res.ok()));
        });
        self.compiles.push(h);
        self.generic.clone()
    }

    /// Block until the specialised pipelines for `key` exist (for offline
    /// renders and benchmarks, where a short wait is worth the speed).
    pub fn warm(&mut self, key: &StructKey) {
        if !self.specialise {
            return;
        }
        if matches!(self.special.get(key), Some(Special::Ready(_))) {
            return;
        }
        let src = shaders::chaos_module(Some(key), self.int64);
        let p = compile_chaos(&self.device, &self.chaos_layout, &src, "chaos-special");
        self.special.insert(key.clone(), Special::Ready(p));
    }

    pub fn time(&self) -> f32 {
        (self.start.elapsed().as_secs_f64() % 100.0) as f32
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        for h in self.compiles.drain(..) {
            let _ = h.join();
        }
    }
}

/// A measuring camera: orthographic, no depth of field, given orientation.
#[derive(Clone, Copy)]
struct Probe {
    rows: [[f64; 3]; 3],
    /// apply the image-plane roll
    roll: bool,
}

/// Points sampled for the sound; see the shader's PROBE_N.
pub const PROBE_N: u64 = 4096;
const PROBE_IDLE: u8 = 0;
const PROBE_PENDING: u8 = 1;
const PROBE_READY: u8 = 2;
const PROBE_FAILED: u8 = 3;

/// The readback buffer for the sound probe.
struct SoundProbe {
    buf: wgpu::Buffer,
    state: Arc<AtomicU8>,
    count: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// never clear: keep gathering samples
    Refine,
    /// rolling exposure faded by `decay` each step
    Animate,
}

struct Textures {
    _toned: [wgpu::Texture; 2],
    toned_view: [wgpu::TextureView; 2],
    _glow: [wgpu::Texture; 2],
    glow_view: [wgpu::TextureView; 2],
    glow_w: u32,
    glow_h: u32,
    output: wgpu::Texture,
    pub output_view: wgpu::TextureView,
    pub output_view_srgb: wgpu::TextureView,
}

/// One render target: its particle state, accumulation buffer and output.
pub struct Target {
    engine: Arc<std::sync::Mutex<Engine>>,
    pub width: u32,
    pub height: u32,
    pub ss: u32,
    pub acc_w: u32,
    pub acc_h: u32,
    pub points_side: u32,
    points: wgpu::Buffer,
    rngs: wgpu::Buffer,
    sound_probe: SoundProbe,
    accum: wgpu::Buffer,
    /// fixed-point lanes (64-bit path only)
    accum_i: Option<wgpu::Buffer>,
    resolve_buf: wgpu::Buffer,
    resolve_bg: Option<wgpu::BindGroup>,
    params: wgpu::Buffer,
    genome_buf: wgpu::Buffer,
    chaos_bg: wgpu::BindGroup,
    fade_buf: wgpu::Buffer,
    fade_bg: wgpu::BindGroup,
    tex: Textures,
    fit_w: u32,
    fit_h: u32,
    fit_buf: wgpu::Buffer,
    red_buf: wgpu::Buffer,
    pub sample_count: f64,
    pub fuse_left: u32,
    pub mode: Mode,
    pub decay: f32,
    pub spin_angle: f64,
    /// accumulated camera orbit (from `camera.orbit`), radians
    pub orbit_angle: f64,
    /// camera override while auto-framing measures the sheep
    probe: Option<Probe>,
    pub genome: Option<Genome>,
    num_xforms: u32,
    has_final: bool,
    key: StructKey,
    /// bumped whenever the output texture is recreated
    pub generation: u64,
}

fn make_tex(device: &wgpu::Device, w: u32, h: u32, fmt: wgpu::TextureFormat, extra: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: fmt,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | extra,
        view_formats: &[],
    })
}

fn dispatch_dims(n: u32) -> (u32, u32) {
    let groups = n.div_ceil(shaders::WG);
    if groups <= 65535 {
        (groups, 1)
    } else {
        let x = 65535;
        (x, groups.div_ceil(x))
    }
}

impl Target {
    pub fn new(engine: Arc<std::sync::Mutex<Engine>>, w: u32, h: u32, ss: u32, points_side: u32) -> Target {
        let e = engine.lock().unwrap();
        let device = e.device.clone();
        let w = w.max(16);
        let h = h.max(16);
        let ss = clamp_ss(w, h, ss);
        let side = points_side.clamp(32, 2048);
        let n = side * side;
        let points = storage_buf(&device, (n as u64 + PROBE_N) * 16, "points");
        let rngs = storage_buf(&device, n as u64 * 4, "rngs");
        let accum = storage_buf(&device, (w * ss) as u64 * (h * ss) as u64 * 16, "accum");
        let accum_i = e.int64.then(|| storage_buf(&device, (w * ss) as u64 * (h * ss) as u64 * 16, "accum-i"));
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resolve"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chaos-params"),
            size: std::mem::size_of::<ChaosParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let genome_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("genome"),
            size: std::mem::size_of::<GpuGenome>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fade_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fade"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let red_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reduce"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let chaos_bg = Self::chaos_bind(&e, &params, &genome_buf, &points, &rngs, accum_i.as_ref().unwrap_or(&accum));
        let fade_bg = Self::fade_bind(&e, &fade_buf, &accum);
        let resolve_bg = accum_i.as_ref().map(|ai| Self::resolve_bind(&e, &resolve_buf, &accum, ai));
        let tex = Self::make_textures(&device, w, h);
        let (fit_w, fit_h) = fit_dims(w * ss, h * ss);
        let fit_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fit"),
            size: (FIT_MAX * FIT_MAX * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        drop(e);
        let mut t = Target {
            engine,
            width: w,
            height: h,
            ss,
            acc_w: w * ss,
            acc_h: h * ss,
            points_side: side,
            points,
            rngs,
            sound_probe: SoundProbe {
                buf: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sound-probe"),
                    size: PROBE_N * 16,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(PROBE_IDLE)),
                count: 0,
            },
            accum,
            accum_i,
            resolve_buf,
            resolve_bg,
            params,
            genome_buf,
            chaos_bg,
            fade_buf,
            fade_bg,
            tex,
            fit_w,
            fit_h,
            fit_buf,
            red_buf,
            sample_count: 0.0,
            fuse_left: 0,
            mode: Mode::Refine,
            decay: 0.92,
            spin_angle: 0.0,
            orbit_angle: 0.0,
            probe: None,
            genome: None,
            num_xforms: 1,
            has_final: false,
            key: vec![],
            generation: 0,
        };
        t.reset_points(1);
        t.clear_accum();
        t
    }

    fn chaos_bind(
        e: &Engine,
        params: &wgpu::Buffer,
        genome: &wgpu::Buffer,
        points: &wgpu::Buffer,
        rngs: &wgpu::Buffer,
        accum: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        e.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("chaos"),
            layout: &e.chaos_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: genome.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: points.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: rngs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: accum.as_entire_binding() },
            ],
        })
    }

    fn resolve_bind(e: &Engine, u: &wgpu::Buffer, accum: &wgpu::Buffer, ai: &wgpu::Buffer) -> wgpu::BindGroup {
        e.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resolve"),
            layout: &e.resolve_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: accum.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ai.as_entire_binding() },
            ],
        })
    }

    fn fade_bind(e: &Engine, fade: &wgpu::Buffer, accum: &wgpu::Buffer) -> wgpu::BindGroup {
        e.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fade"),
            layout: &e.fade_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: fade.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: accum.as_entire_binding() },
            ],
        })
    }

    fn make_textures(device: &wgpu::Device, w: u32, h: u32) -> Textures {
        let t0 = make_tex(device, w, h, TONED_FORMAT, wgpu::TextureUsages::empty());
        let t1 = make_tex(device, w, h, TONED_FORMAT, wgpu::TextureUsages::empty());
        let gw = (w >> 2).max(4);
        let gh = (h >> 2).max(4);
        let g0 = make_tex(device, gw, gh, TONED_FORMAT, wgpu::TextureUsages::empty());
        let g1 = make_tex(device, gw, gh, TONED_FORMAT, wgpu::TextureUsages::empty());
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("flame-output"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OUTPUT_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
        });
        let output_view = output.create_view(&Default::default());
        // Values in `output` are display-referred (what a canvas would show).
        // egui samples through an sRGB view so they decode to linear and are
        // re-encoded unchanged on the way to the screen.
        let output_view_srgb = output.create_view(&wgpu::TextureViewDescriptor {
            format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
            ..Default::default()
        });
        Textures {
            toned_view: [t0.create_view(&Default::default()), t1.create_view(&Default::default())],
            _toned: [t0, t1],
            glow_view: [g0.create_view(&Default::default()), g1.create_view(&Default::default())],
            _glow: [g0, g1],
            glow_w: gw,
            glow_h: gh,
            output,
            output_view,
            output_view_srgb,
        }
    }

    pub fn output_view_srgb(&self) -> &wgpu::TextureView {
        &self.tex.output_view_srgb
    }

    /// Ask for a copy of the probe: a sample of splatted points (after the
    /// final transform) with the transform that made each one. Returns at
    /// once; collect the result with `probe_take`.
    pub fn probe_request(&mut self) {
        if self.sound_probe.state.load(Ordering::Acquire) != PROBE_IDLE {
            return;
        }
        let e = self.engine.lock().unwrap();
        let mut enc = e.device.create_command_encoder(&Default::default());
        let n = self.n_points() as u64;
        let count = PROBE_N.min(n);
        enc.copy_buffer_to_buffer(&self.points, n * 16, &self.sound_probe.buf, 0, count * 16);
        e.queue.submit([enc.finish()]);
        self.sound_probe.count = count as usize;
        self.sound_probe.state.store(PROBE_PENDING, Ordering::Release);
        let st = self.sound_probe.state.clone();
        self.sound_probe.buf.slice(..count * 16).map_async(wgpu::MapMode::Read, move |r| {
            st.store(if r.is_ok() { PROBE_READY } else { PROBE_FAILED }, Ordering::Release);
        });
    }

    /// The probe asked for by `probe_request`, once the GPU has delivered it:
    /// `[x, y, z, transform + colour]` per point.
    pub fn probe_take(&mut self) -> Option<Vec<[f32; 4]>> {
        match self.sound_probe.state.load(Ordering::Acquire) {
            PROBE_IDLE => return None,
            PROBE_PENDING => {
                let e = self.engine.lock().unwrap();
                let _ = e.device.poll(wgpu::PollType::Poll);
                drop(e);
                if self.sound_probe.state.load(Ordering::Acquire) == PROBE_PENDING {
                    return None;
                }
            }
            _ => {}
        }
        let st = self.sound_probe.state.load(Ordering::Acquire);
        let n = self.sound_probe.count as u64;
        let out = if st == PROBE_READY {
            let v = match self.sound_probe.buf.slice(..n * 16).get_mapped_range() {
                Ok(m) => bytemuck::cast_slice::<u8, [f32; 4]>(&m).to_vec(),
                Err(_) => Vec::new(),
            };
            self.sound_probe.buf.unmap();
            Some(v)
        } else {
            None
        };
        self.sound_probe.state.store(PROBE_IDLE, Ordering::Release);
        out
    }

    /// Wait for and return a fresh probe (offline rendering).
    pub fn probe_now(&mut self) -> Option<Vec<[f32; 4]>> {
        self.probe_request();
        for _ in 0..1000 {
            {
                let e = self.engine.lock().unwrap();
                let _ = e.device.poll(wgpu::PollType::wait_indefinitely());
            }
            if let Some(v) = self.probe_take() {
                return Some(v);
            }
            if self.sound_probe.state.load(Ordering::Acquire) == PROBE_IDLE {
                return None;
            }
        }
        None
    }

    pub fn n_points(&self) -> u32 {
        self.points_side * self.points_side
    }

    /* ---- particles ---------------------------------------------------- */

    pub fn set_point_count(&mut self, side: u32) {
        let side = side.clamp(32, 2048);
        if side == self.points_side {
            return;
        }
        let e = self.engine.lock().unwrap();
        let n = (side * side) as u64;
        self.points = storage_buf(&e.device, (n + PROBE_N) * 16, "points");
        self.rngs = storage_buf(&e.device, n * 4, "rngs");
        self.chaos_bg = Self::chaos_bind(
            &e,
            &self.params,
            &self.genome_buf,
            &self.points,
            &self.rngs,
            self.accum_i.as_ref().unwrap_or(&self.accum),
        );
        drop(e);
        self.points_side = side;
        let seed = self.genome.as_ref().map_or(1, |g| g.seed);
        self.reset_points(seed);
    }

    fn run_seed(&mut self, seed: u32, reset_pos: bool) {
        let mut p = self.base_params();
        p.seed = seed;
        p.reset_pos = reset_pos as u32;
        let e = self.engine.lock().unwrap();
        e.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        let mut enc = e.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&e.seed_pipe);
            pass.set_bind_group(0, &self.chaos_bg, &[]);
            let (x, y) = dispatch_dims(self.n_points());
            pass.dispatch_workgroups(x, y, 1);
        }
        e.queue.submit([enc.finish()]);
    }

    /// Scatter the particles afresh. Deterministic for a given seed.
    pub fn reset_points(&mut self, seed: u32) {
        self.run_seed(seed, true);
        self.fuse_left = 30;
    }

    /* ---- buffers ------------------------------------------------------ */

    pub fn set_size(&mut self, w: u32, h: u32, ss: u32) -> bool {
        let w = w.max(16);
        let h = h.max(16);
        let ss = clamp_ss(w, h, ss);
        if w == self.width && h == self.height && ss == self.ss {
            return false;
        }
        self.width = w;
        self.height = h;
        self.ss = ss;
        self.acc_w = w * ss;
        self.acc_h = h * ss;
        let e = self.engine.lock().unwrap();
        let bytes = self.acc_w as u64 * self.acc_h as u64 * 16;
        self.accum = storage_buf(&e.device, bytes, "accum");
        self.accum_i = e.int64.then(|| storage_buf(&e.device, bytes, "accum-i"));
        self.chaos_bg = Self::chaos_bind(
            &e,
            &self.params,
            &self.genome_buf,
            &self.points,
            &self.rngs,
            self.accum_i.as_ref().unwrap_or(&self.accum),
        );
        self.fade_bg = Self::fade_bind(&e, &self.fade_buf, &self.accum);
        self.resolve_bg = self.accum_i.as_ref().map(|ai| Self::resolve_bind(&e, &self.resolve_buf, &self.accum, ai));
        self.tex = Self::make_textures(&e.device, w, h);
        drop(e);
        let (fw, fh) = fit_dims(self.acc_w, self.acc_h);
        self.fit_w = fw;
        self.fit_h = fh;
        self.generation += 1;
        self.clear_accum();
        true
    }

    pub fn clear_accum(&mut self) {
        let e = self.engine.lock().unwrap();
        let mut enc = e.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.accum, 0, None);
        if let Some(ai) = &self.accum_i {
            enc.clear_buffer(ai, 0, None);
        }
        e.queue.submit([enc.finish()]);
        self.sample_count = 0.0;
    }

    /* ---- genome ------------------------------------------------------- */

    pub fn set_genome(&mut self, g: &Genome, keep_accum: bool) {
        let packed = genome::pack(g);
        {
            let e = self.engine.lock().unwrap();
            e.queue.write_buffer(&self.genome_buf, 0, bytemuck::bytes_of(packed.gpu.as_ref()));
        }
        self.num_xforms = packed.num_xforms as u32;
        self.has_final = packed.has_final;
        let key = genome::structure_key(g);
        if key != self.key {
            self.key = key;
        }
        self.genome = Some(g.clone());
        if !keep_accum {
            self.clear_accum();
            self.fuse_left = self.fuse_left.max(20);
            // deterministic: the same genome always replays the same sample
            // sequence, so even the grain repeats
            self.run_seed(g.seed.max(1), false);
        }
    }

    /// Precompile this genome's specialised shader now (blocking).
    pub fn warm(&self) {
        self.engine.lock().unwrap().warm(&self.key);
    }

    fn base_params(&self) -> ChaosParams {
        ChaosParams {
            n_points: self.n_points(),
            acc_w: self.acc_w,
            acc_h: self.acc_h,
            num_xforms: self.num_xforms,
            has_final: self.has_final as u32,
            ..Default::default()
        }
    }

    fn chaos_params(&self, iters: u32, fuse: u32) -> ChaosParams {
        let mut p = self.base_params();
        p.iters = iters;
        p.fuse_iters = fuse;
        if let Some(g) = &self.genome {
            let min_dim = self.acc_w.min(self.acc_h) as f64;
            let z = g.camera.zoom;
            p.center = [g.camera.x as f32, g.camera.y as f32];
            p.scale = [(z * min_dim / self.acc_w as f64) as f32, (z * min_dim / self.acc_h as f64) as f32];
            let cam = &g.camera;
            let (rows, roll, persp, dof) = match self.probe {
                Some(pr) => (pr.rows, pr.roll, 0.0, 0.0),
                None => (
                    genome::camera_matrix(cam.yaw + self.orbit_angle, cam.pitch),
                    true,
                    cam.persp.clamp(0.0, 0.95),
                    cam.dof.max(0.0),
                ),
            };
            let rot = if roll { -(cam.rotate + self.spin_angle) } else { 0.0 };
            p.rot = [rot.cos() as f32, rot.sin() as f32];
            for (k, r) in rows.iter().enumerate() {
                p.cam[k] = [r[0] as f32, r[1] as f32, r[2] as f32, 0.0];
            }
            p.center_z = cam.z as f32;
            // perspective is relative to the frame: 1 = the eye sits one
            // frame half-height in front of the centre
            p.persp = (persp * cam.zoom.max(1e-3)) as f32;
            p.dof = dof as f32;
            // largest blur disc: 8% of the frame half-height (in cam0.w)
            p.cam[0][3] = (0.08 / cam.zoom.max(1e-3)) as f32;
            p.focus = cam.focus as f32;
            let r = &g.render;
            let sym_a = r.symmetry.max(1) as u32;
            let sym_b = r.symmetry_b.map_or(sym_a, |b| b.max(1) as u32);
            let sym_mix = r.symmetry_mix.unwrap_or(0.0).clamp(0.0, 1.0);
            p.sym_a = sym_a;
            p.sym_b = sym_b;
            p.sym_mix = if sym_b == sym_a { 0.0 } else { sym_mix as f32 };
            p.mirror = r
                .symmetry_mirror_mix
                .map_or(if r.symmetry_mirror { 1.0 } else { 0.0 }, |m| m.clamp(0.0, 1.0)) as f32;
            p.jitter = (r.jitter * 2.0 / self.acc_h as f64) as f32;
        }
        p
    }

    /* ---- the chaos game ------------------------------------------------ */

    /// Run `passes` iterations of every particle (one sample each).
    pub fn step(&mut self, passes: u32) {
        if self.genome.is_none() {
            return;
        }
        let passes = passes.max(1);
        let mut e = self.engine.lock().unwrap();
        let pipes = e.chaos_for(&self.key);
        let mut enc = e.device.create_command_encoder(&Default::default());
        let n_acc = self.acc_w * self.acc_h;
        let fading = self.mode == Mode::Animate && self.decay < 0.9999;
        let mut decay = if fading { self.decay.max(0.0) } else { 1.0 };
        if decay <= 0.0001 {
            decay = 0.0;
        }

        // the first iterations after a reset are discarded (the "fuse") so
        // points have settled onto the attractor before anything is recorded
        let fuse = self.fuse_left.min(passes);
        let splat_passes = passes - fuse;
        self.fuse_left -= fuse;
        let n_pts = self.n_points() as u64;
        // Split into dispatches of at most MAX_ITERS_PER_DISPATCH, and on the
        // 64-bit path into resolve groups of at most RESOLVE_SAMPLES so the
        // fixed-point scale stays fine.
        let dispatches = splat_passes.div_ceil(MAX_ITERS_PER_DISPATCH).max(1);
        let iters = if splat_passes == 0 { 0 } else { splat_passes.div_ceil(dispatches) };
        let per_group = if e.int64 {
            ((RESOLVE_SAMPLES / (n_pts * iters.max(1) as u64)).max(1) as u32).min(dispatches)
        } else {
            dispatches
        };
        let group_samples = n_pts as f64 * iters as f64 * per_group as f64;
        let qscale = (u32::MAX as f64 / (group_samples * 1.75 + 1.0)).clamp(1.0, 65536.0) as f32;
        let mut p = self.chaos_params(iters, fuse);
        p.qscale = qscale;
        e.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));

        if !e.int64 && decay < 1.0 {
            if decay == 0.0 {
                enc.clear_buffer(&self.accum, 0, None);
            } else {
                let fp = FadeParams { n: n_acc, decay, _a: 0, _b: 0 };
                e.queue.write_buffer(&self.fade_buf, 0, bytemuck::bytes_of(&fp));
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&e.fade_pipe);
                pass.set_bind_group(0, &self.fade_bg, &[]);
                let (x, y) = dispatch_dims(n_acc);
                pass.dispatch_workgroups(x, y, 1);
            }
        }
        let (x, y) = dispatch_dims(self.n_points());
        let (ax, ay) = dispatch_dims(n_acc);
        if fuse > 0 {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.chaos_bg, &[]);
            pass.set_pipeline(&pipes.fuse);
            pass.dispatch_workgroups(x, y, 1);
        }
        // The decay applies once, on the first resolve; later resolves in the
        // same step only add. Two small uniforms cover both cases.
        let res_first = ResolveParams { n: n_acc, decay, inv_scale: 1.0 / qscale, _a: 0 };
        let res_more = ResolveParams { n: n_acc, decay: 1.0, inv_scale: 1.0 / qscale, _a: 0 };
        let mut res_more_bg = None;
        if e.int64 {
            e.queue.write_buffer(&self.resolve_buf, 0, bytemuck::bytes_of(&res_first));
            if dispatches > per_group {
                let u = uniform(&e.device, bytemuck::bytes_of(&res_more));
                res_more_bg = Some(Self::resolve_bind(&e, &u, &self.accum, self.accum_i.as_ref().unwrap()));
            }
        }
        let mut done = 0;
        let mut first = true;
        while done < dispatches || (first && e.int64) {
            let n = if iters == 0 { 0 } else { per_group.min(dispatches - done) };
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &self.chaos_bg, &[]);
                pass.set_pipeline(&pipes.splat);
                for _ in 0..n {
                    pass.dispatch_workgroups(x, y, 1);
                }
                if e.int64 {
                    pass.set_pipeline(&e.resolve_pipe);
                    let bg = if first { self.resolve_bg.as_ref().unwrap() } else { res_more_bg.as_ref().unwrap() };
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(ax, ay, 1);
                }
            }
            done += n.max(1);
            first = false;
            if iters == 0 {
                break;
            }
        }
        e.queue.submit([enc.finish()]);
        if decay < 1.0 {
            self.sample_count *= decay as f64;
        }
        self.sample_count += n_pts as f64 * (iters * dispatches) as f64;
    }

    /* ---- present ------------------------------------------------------ */

    pub fn present(&mut self) {
        let Some(g) = &self.genome else { return };
        let r = &g.render;
        let e = self.engine.lock().unwrap();
        let dev = &e.device;
        let mut enc = dev.create_command_encoder(&Default::default());
        let (w, h) = (self.width, self.height);

        // 1. tonemap
        let samples = self.sample_count.max(1.0);
        let tp = ToneParams {
            out_size: [w as i32, h as i32],
            ss: self.ss as i32,
            de: r.de as i32,
            density_scale: ((w as f64 * h as f64) / samples) as f32,
            brightness: r.brightness as f32,
            inv_gamma: (1.0 / r.gamma.max(0.2)) as f32,
            gamma_threshold: r.gamma_threshold.max(0.0) as f32,
            vibrancy: r.vibrancy.clamp(0.0, 1.0) as f32,
            highlight: r.highlight_power.max(0.0) as f32,
            de_radius: r.de_radius.max(0.0) as f32,
            de_alpha: r.de_alpha.max(0.01) as f32,
        };
        let tone_u = uniform(dev, bytemuck::bytes_of(&tp));
        let tone_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &e.tone_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: tone_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.accum.as_entire_binding() },
            ],
        });
        fullscreen(&mut enc, &e.tone_pipe, &tone_bg, &self.tex.toned_view[0]);

        // 2. denoise
        let mut src = 0usize;
        let dn_passes = r.denoise.round().clamp(0.0, 4.0) as i32;
        if dn_passes > 0 {
            let st = r.denoise_strength.clamp(0.0, 1.0);
            for i in 0..dn_passes {
                let dp = DenoiseParams {
                    size: [w as i32, h as i32],
                    stride: 1 << i,
                    _pad: 0,
                    sigma_l: (0.03 + (0.30 - 0.03) * st) as f32,
                    sigma_a: (0.05 + (0.50 - 0.05) * st) as f32,
                    _p2: 0.0,
                    _p3: 0.0,
                };
                let u = uniform(dev, bytemuck::bytes_of(&dp));
                let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &e.dn_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&self.tex.toned_view[src]),
                        },
                    ],
                });
                fullscreen(&mut enc, &e.dn_pipe, &bg, &self.tex.toned_view[1 - src]);
                src = 1 - src;
            }
        }

        // 3. glow
        let glow_on = r.glow > 0.0005;
        if glow_on {
            let rad = if r.glow_radius != 0.0 { r.glow_radius } else { 1.0 } as f32;
            let (gw, gh) = (self.tex.glow_w as f32, self.tex.glow_h as f32);
            let passes = [
                (BlurParams { dir: [rad / gw, 0.0], threshold: r.glow_threshold as f32, prefilter: 1 }, None, 0usize),
                (BlurParams { dir: [0.0, rad / gh], threshold: 0.0, prefilter: 0 }, Some(0usize), 1usize),
                (BlurParams { dir: [rad * 2.0 / gw, 0.0], threshold: 0.0, prefilter: 0 }, Some(1usize), 0usize),
            ];
            for (bp, from_glow, dst) in passes {
                let u = uniform(dev, bytemuck::bytes_of(&bp));
                let view = match from_glow {
                    None => &self.tex.toned_view[src],
                    Some(i) => &self.tex.glow_view[i],
                };
                let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &e.blur_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&e.sampler) },
                    ],
                });
                fullscreen(&mut enc, &e.blur_pipe, &bg, &self.tex.glow_view[dst]);
            }
        }

        // 4. composite
        let cp = CompParams {
            background: [r.background[0] as f32, r.background[1] as f32, r.background[2] as f32, 0.0],
            glow: if glow_on { r.glow as f32 } else { 0.0 },
            saturation: r.saturation as f32,
            hue_shift: r.hue_shift as f32,
            contrast: r.contrast as f32,
            vignette: r.vignette as f32,
            grain: r.grain as f32,
            time: e.time(),
            _pad: 0.0,
        };
        let u = uniform(dev, bytemuck::bytes_of(&cp));
        let glow_view = if glow_on { &self.tex.glow_view[0] } else { &self.tex.toned_view[src] };
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &e.comp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.tex.toned_view[src]),
                },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(glow_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&e.sampler) },
            ],
        });
        fullscreen(&mut enc, &e.comp_pipe, &bg, &self.tex.output_view);
        e.queue.submit([enc.finish()]);
    }

    /* ---- readback ------------------------------------------------------ */

    /// The composited frame as tightly packed RGBA8, top row first.
    pub fn read_pixels(&self) -> Vec<u8> {
        let e = self.engine.lock().unwrap();
        let (w, h) = (self.width, self.height);
        let row = w * 4;
        let padded = row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buf = e.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: padded as u64 * h as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = e.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.tex.output,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        e.queue.submit([enc.finish()]);
        let data = map_read(&e.device, &buf);
        let mut out = Vec::with_capacity((row * h) as usize);
        for y in 0..h as usize {
            let s = y * padded as usize;
            out.extend_from_slice(&data[s..s + row as usize]);
        }
        out
    }

    /// Alpha (density) of a region of the accumulation buffer, box-summed
    /// into the coarse fit grid.
    fn read_density(&self, rect: (u32, u32, u32, u32)) -> Vec<f32> {
        let e = self.engine.lock().unwrap();
        let (fw, fh) = (self.fit_w, self.fit_h);
        let rp = ReduceParams {
            acc_size: [self.acc_w, self.acc_h],
            src_origin: [rect.0, rect.1],
            src_size: [rect.2, rect.3],
            out_size: [fw, fh],
        };
        e.queue.write_buffer(&self.red_buf, 0, bytemuck::bytes_of(&rp));
        let bg = e.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &e.reduce_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.red_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.accum.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.fit_buf.as_entire_binding() },
            ],
        });
        let bytes = (fw * fh * 4) as u64;
        let rb = e.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fit-read"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = e.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&e.reduce_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(fw.div_ceil(16), fh.div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(&self.fit_buf, 0, &rb, 0, bytes);
        e.queue.submit([enc.finish()]);
        bytemuck::cast_slice(&map_read(&e.device, &rb)).to_vec()
    }

    /// Render `g` wide through the probe camera and return the density box
    /// in the probe's image plane, in world units: (cx, cy, ex, ey).
    fn probe_box(&mut self, g: &Genome, passes: u32) -> Option<[f64; 4]> {
        self.set_genome(g, false);
        self.reset_points(g.seed.max(1));
        self.mode = Mode::Refine;
        self.step(passes + 32);
        let trim = 0.004;

        // returns (total, x0, x1, y0, y1, cellW, cellH) in accum pixels, y down
        let box_of = |t: &Target, rect: (u32, u32, u32, u32), cut: Option<f64>| -> Option<[f64; 7]> {
            let d = t.read_density(rect);
            let (w, h) = (t.fit_w as usize, t.fit_h as usize);
            let total: f64 = d.iter().map(|&v| v as f64).sum();
            if !(total > 0.0) {
                return None;
            }
            let mut col = vec![0f64; w];
            let mut row = vec![0f64; h];
            for y in 0..h {
                for x in 0..w {
                    let v = d[y * w + x] as f64;
                    col[x] += v;
                    row[y] += v;
                }
            }
            let c = cut.unwrap_or(total * trim);
            let bounds = |arr: &[f64]| {
                let n = arr.len();
                let (mut lo, mut hi) = (0usize, n - 1);
                let mut a = 0.0;
                for (k, v) in arr.iter().enumerate() {
                    a += v;
                    if a > c {
                        lo = k;
                        break;
                    }
                }
                a = 0.0;
                for k in (0..n).rev() {
                    a += arr[k];
                    if a > c {
                        hi = k;
                        break;
                    }
                }
                (lo as f64, hi as f64)
            };
            let (bx0, bx1) = bounds(&col);
            let (by0, by1) = bounds(&row);
            let sx = rect.2 as f64 / w as f64;
            let sy = rect.3 as f64 / h as f64;
            Some([
                total,
                rect.0 as f64 + (bx0 + 0.5) * sx,
                rect.0 as f64 + (bx1 + 0.5) * sx,
                rect.1 as f64 + (by0 + 0.5) * sy,
                rect.1 as f64 + (by1 + 0.5) * sy,
                sx,
                sy,
            ])
        };

        let mut bx = box_of(self, (0, 0, self.acc_w, self.acc_h), None)?;
        let cut = bx[0] * trim;
        // grow a span to at least min_len, keeping it inside [0, max]
        let widen = |lo: i64, hi: i64, min_len: i64, max: i64| -> (i64, i64) {
            if min_len > max {
                return (0, max);
            }
            let (mut lo, mut hi) = (lo, hi);
            let grow = min_len - (hi - lo);
            if grow > 0 {
                lo -= grow / 2;
                hi = lo + min_len;
            }
            if lo < 0 {
                hi -= lo;
                lo = 0;
            }
            if hi > max {
                lo -= hi - max;
                hi = max;
            }
            (lo.max(0), hi.min(max))
        };
        // coarse-to-fine: re-reduce just the region the flame landed in
        if bx[5] > 1.001 || bx[6] > 1.001 {
            let sx = widen(
                (bx[1] - bx[5]).floor() as i64,
                (bx[2] + bx[5]).ceil() as i64,
                self.fit_w as i64,
                self.acc_w as i64,
            );
            let sy = widen(
                (bx[3] - bx[6]).floor() as i64,
                (bx[4] + bx[6]).ceil() as i64,
                self.fit_h as i64,
                self.acc_h as i64,
            );
            if sx.1 > sx.0 && sy.1 > sy.0 {
                let rect = (sx.0 as u32, sy.0 as u32, (sx.1 - sx.0) as u32, (sy.1 - sy.0) as u32);
                if let Some(r) = box_of(self, rect, Some(cut)) {
                    bx = r;
                }
            }
        }
        let a_min = self.acc_w.min(self.acc_h) as f64;
        let fx = self.acc_w as f64 / a_min;
        let fy = self.acc_h as f64 / a_min;
        let zw = g.camera.zoom;
        let px2wx = |px: f64| (px / self.acc_w as f64 * 2.0 - 1.0) * fx / zw;
        // buffer rows run top-down; world y runs up
        let px2wy = |py: f64| (1.0 - py / self.acc_h as f64 * 2.0) * fy / zw;
        let (x0, x1) = (px2wx(bx[1]), px2wx(bx[2]));
        let (y0, y1) = (px2wy(bx[3]), px2wy(bx[4]));
        Some([(x0 + x1) / 2.0, (y0 + y1) / 2.0, ((x1 - x0).abs() / 2.0).max(1e-4), ((y1 - y0).abs() / 2.0).max(1e-4)])
    }

    /// Renders wide, finds the density bounding box, and sets the camera so
    /// the flame fills the frame. In 3D a second, side-on measurement finds
    /// the flame's depth too, so the camera orbits about the flame itself.
    pub fn auto_fit(&mut self, g: &mut Genome, passes: u32) {
        let saved = g.camera.clone();
        let m = genome::camera_matrix(saved.yaw + self.orbit_angle, saved.pitch);
        g.camera.x = 0.0;
        g.camera.y = 0.0;
        g.camera.z = 0.0;
        g.camera.zoom = 0.12;
        self.probe = Some(Probe { rows: m, roll: true });
        let front = self.probe_box(g, passes);
        let side = if front.is_some() && genome::is_3d(g) {
            // looking along the camera's x axis: the image x is its depth
            self.probe = Some(Probe { rows: [m[2], m[1], [-m[0][0], -m[0][1], -m[0][2]]], roll: false });
            self.probe_box(g, passes)
        } else {
            None
        };
        self.probe = None;
        let Some([sx, sy, ex, ey]) = front else {
            g.camera = saved;
            self.set_genome(g, false);
            return;
        };
        // undo the roll (camera + spin) to get back to the camera's plane
        let rot = saved.rotate + self.spin_angle;
        let (ca, sa) = (rot.cos(), rot.sin());
        let cx = sx * ca - sy * sa;
        let cy = sx * sa + sy * ca;
        let (cz, ez) = side.map_or((0.0, 0.0), |b| (b[0], b[2]));
        // an orbiting camera sees the side view half the time
        let ex = if genome::orbits(g) { ex.max(ez) } else { ex };
        // camera -> world is the transpose of the rotation
        let w = [
            cx * m[0][0] + cy * m[1][0] + cz * m[2][0],
            cx * m[0][1] + cy * m[1][1] + cz * m[2][1],
            cx * m[0][2] + cy * m[1][2] + cz * m[2][2],
        ];
        let a_min = self.acc_w.min(self.acc_h) as f64;
        let fx = self.acc_w as f64 / a_min;
        let fy = self.acc_h as f64 / a_min;
        // perspective enlarges the near half; leave room for it
        let margin = 1.12;
        let zoom0 = 1.0 / ((ex / fx).max(ey / fy) * margin);
        // keep the eye outside the flame: the eye sits 1/(persp·zoom) in
        // front of the centre, the flame reaches ez (ex when orbiting)
        let mut persp = saved.persp.clamp(0.0, 0.95);
        let reach = if genome::orbits(g) { ez.max(ex) } else { ez } * zoom0;
        if persp * reach > 0.45 {
            persp = 0.45 / reach;
        }
        let near = (1.0 - persp * reach * 0.5).clamp(0.6, 1.0);
        let zoom = zoom0 * near;
        g.camera = saved;
        g.camera.persp = persp;
        g.camera.x = w[0];
        g.camera.y = w[1];
        g.camera.z = w[2];
        g.camera.zoom = zoom.clamp(0.02, 60.0);
        self.set_genome(g, false);
        self.reset_points(g.seed.max(1));
    }

    /// Fitness statistics of the current output.
    pub fn measure(&self) -> Stats {
        let px = self.read_pixels();
        evolve::measure(&px, self.width as usize, self.height as usize)
    }

    /// Render `g` to completion as a still: fresh exposure, `passes` deep.
    pub fn render_still(&mut self, g: &Genome, passes: u32, chunk: u32) {
        self.set_genome(g, false);
        self.reset_points(g.seed.max(1));
        self.clear_accum();
        self.mode = Mode::Refine;
        let mut done = 0;
        while done < passes {
            let n = chunk.min(passes - done);
            self.step(n);
            done += n;
        }
        self.present();
    }
}

fn clamp_ss(w: u32, h: u32, ss: u32) -> u32 {
    let mut ss = ss.clamp(1, 4);
    // guard against absurd accumulation buffers (16 bytes per pixel)
    while (w as u64 * ss as u64) * (h as u64 * ss as u64) > 40_000_000 && ss > 1 {
        ss -= 1;
    }
    ss
}

fn fit_dims(aw: u32, ah: u32) -> (u32, u32) {
    let fs = FIT_MAX as f64 / aw.max(ah) as f64;
    if fs < 1.0 {
        (((aw as f64 * fs).round() as u32).max(1), ((ah as f64 * fs).round() as u32).max(1))
    } else {
        (aw, ah)
    }
}

fn storage_buf(device: &wgpu::Device, size: u64, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn uniform(device: &wgpu::Device, bytes: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

fn fullscreen(enc: &mut wgpu::CommandEncoder, pipe: &wgpu::RenderPipeline, bg: &wgpu::BindGroup, dst: &wgpu::TextureView) {
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: dst,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, bg, &[]);
    pass.draw(0..3, 0..1);
}

fn map_read(device: &wgpu::Device, buf: &wgpu::Buffer) -> Vec<u8> {
    let slice = buf.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let ok = rx.recv().map(|r| r.is_ok()).unwrap_or(false);
    if !ok {
        return vec![0; buf.size() as usize];
    }
    let data = match slice.get_mapped_range() {
        Ok(v) => v.to_vec(),
        Err(_) => return vec![0; buf.size() as usize],
    };
    buf.unmap();
    data
}

//! The window: canvas, toolbar, tabs, keyboard, and the per-frame loop.

use crate::engine::{Engine, Mode, Target};
use crate::evolve::{self, MutateOpts, Population};
use crate::genome::{self, Animator, Genome, Render, Xform, LOOP_TARGETS, MAX_VARS, MAX_XFORMS};
use crate::library::{self, Library, RenderSource, Settings, StreamSource};
use crate::palette::{self, Palette};
use crate::render_out::{self, JobPhase, RenderJob};
use crate::rng::{self, Rng};
use crate::stream::{self, Ctx, Stream};
use crate::variations;
use eframe::egui;
use egui::{Color32, RichText, Slider, Ui};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const THUMB_W: u32 = 256;
const THUMB_H: u32 = 160;
const MAX_PASSES: u32 = 1024;
/// The most any animation advances in one frame: a hitch costs a little
/// speed instead of a visible jump.
const MAX_ANIM_STEP: f64 = 0.05;
/// Seconds a paused picture keeps refining after the camera stops.
const PAUSE_SETTLE: f64 = 2.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tab {
    Sheep,
    Transforms,
    Palette,
    Image,
    Loop,
    Evolve,
    Stream,
    Render,
    Flock,
    Quality,
    Sound,
}

const TABS: &[(Tab, &str)] = &[
    (Tab::Sheep, "Sheep"),
    (Tab::Transforms, "Transforms"),
    (Tab::Palette, "Palette"),
    (Tab::Image, "Image"),
    (Tab::Loop, "Loop"),
    (Tab::Evolve, "Evolve"),
    (Tab::Stream, "Stream"),
    (Tab::Render, "Render"),
    (Tab::Flock, "Flock"),
    (Tab::Quality, "Quality"),
    (Tab::Sound, "Sound"),
];

/// A viewing adjustment layered over whatever is playing. The stream rewrites
/// the genome every frame, so camera edits ride on top of it instead.
#[derive(Clone, Copy, PartialEq)]
struct ViewOffset {
    pan_x: f64,
    pan_y: f64,
    zoom: f64,
    rot: f64,
    yaw: f64,
    pitch: f64,
    /// free-cam travel, in world units
    pos: [f64; 3],
}

impl Default for ViewOffset {
    fn default() -> Self {
        ViewOffset { pan_x: 0.0, pan_y: 0.0, zoom: 1.0, rot: 0.0, yaw: 0.0, pitch: 0.0, pos: [0.0; 3] }
    }
}

impl ViewOffset {
    fn active(&self) -> bool {
        *self != ViewOffset::default()
    }
}

struct QualityPreset {
    label: &'static str,
    points: u32,
    passes: u32,
    ss: u32,
    res: f32,
    fps: f32,
}

const PRESETS: &[QualityPreset] = &[
    QualityPreset { label: "Light", points: 192, passes: 8, ss: 1, res: 0.75, fps: 60.0 },
    QualityPreset { label: "Medium", points: 384, passes: 16, ss: 1, res: 1.0, fps: 60.0 },
    QualityPreset { label: "High", points: 512, passes: 32, ss: 2, res: 1.0, fps: 60.0 },
    QualityPreset { label: "Extreme", points: 1024, passes: 64, ss: 3, res: 1.0, fps: 50.0 },
];

struct PopThumb {
    tex: Option<egui::TextureHandle>,
}

pub struct App {
    engine: Arc<Mutex<Engine>>,
    device: wgpu::Device,
    egui_renderer: Arc<egui::mutex::RwLock<egui_wgpu::Renderer>>,
    view: Target,
    thumb: Target,
    tex_id: egui::TextureId,
    tex_gen: u64,
    s: Settings,
    save_at: Option<Instant>,
    lib: Library,
    g: Genome,
    playing: bool,
    /// the camera moved this frame (free cam, mouse): redraw even if paused
    cam_moved: bool,
    /// while paused, seconds left to keep refining the still picture
    pause_settle: f64,
    stream: Stream,
    loop_phase: f64,
    vo: ViewOffset,
    tab: Tab,
    sel_xf: usize,
    pop: Option<Population>,
    pop_sel: Vec<bool>,
    pop_thumbs: Vec<PopThumb>,
    score_queue: VecDeque<usize>,
    auto_evolve: bool,
    thumb_tex: HashMap<String, (u64, egui::TextureHandle)>,
    thumb_queue: VecDeque<String>,
    /// the sound card, while sound is on
    audio: Option<crate::synth::Output>,
    listen: crate::sound::Analyzer,
    /// what the sound engine was last told, for the Sound tab
    heard: Option<crate::synth::Scene>,
    /// recent hits: (seconds ago, strength, sharpness, brighter)
    recent_hits: Vec<(f64, f32, f32, bool)>,
    toasts: Vec<(String, Instant)>,
    job: Option<RenderJob>,
    codecs: Vec<&'static str>,
    fps_avg: f64,
    adapt_cd: f64,
    last: Instant,
    json_buf: String,
    show_panel: bool,
    fullscreen: bool,
    /// free cam: the pointer is captured, the mouse looks, WASD flies
    free_cam: bool,
    auto_cam: crate::autocam::AutoCam,
    canvas_px: (u32, u32),
    samples_rate: f64,
    last_samples: f64,
    int64: bool,
}

/* ---- small UI helpers ---------------------------------------------------- */

fn row_f(ui: &mut Ui, label: &str, v: &mut f64, r: std::ops::RangeInclusive<f64>) -> bool {
    ui.label(label);
    let c = ui.add(Slider::new(v, r)).changed();
    ui.end_row();
    c
}

fn row_f32(ui: &mut Ui, label: &str, v: &mut f32, r: std::ops::RangeInclusive<f32>) -> bool {
    ui.label(label);
    let c = ui.add(Slider::new(v, r)).changed();
    ui.end_row();
    c
}

fn row_u(ui: &mut Ui, label: &str, v: &mut u32, r: std::ops::RangeInclusive<u32>) -> bool {
    ui.label(label);
    let c = ui.add(Slider::new(v, r)).changed();
    ui.end_row();
    c
}

fn row_b(ui: &mut Ui, label: &str, v: &mut bool) -> bool {
    ui.label(label);
    let c = ui.checkbox(v, "").changed();
    ui.end_row();
    c
}

fn grid(ui: &mut Ui, id: &str, f: impl FnOnce(&mut Ui)) {
    egui::Grid::new(id).num_columns(2).spacing([10.0, 4.0]).show(ui, f);
}

fn hint(ui: &mut Ui, t: &str) {
    ui.label(RichText::new(t).small().weak());
}

fn rgba_to_image(w: u32, h: u32, px: &[u8]) -> egui::ColorImage {
    egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], px)
}

impl App {
    pub fn new(cc: &eframe::CreationContext) -> Result<App, String> {
        let rs = cc.wgpu_render_state.as_ref().ok_or("wgpu is not available")?;
        let feats = rs.device.features();
        let int64 = feats.contains(Engine::optional_features());
        if !int64 && !feats.contains(Engine::required_features()) {
            return Err(
                "This GPU supports neither 64-bit nor float atomics in shaders, which the renderer needs.".into(),
            );
        }
        let engine = Engine::new(rs.device.clone(), rs.queue.clone());
        let s = Settings::load();
        engine.lock().unwrap().specialise = s.specialise;
        let mut view = Target::new(engine.clone(), 640, 400, s.ss, s.points);
        let thumb = Target::new(engine.clone(), THUMB_W, THUMB_H, 1, 128);
        let tex_id = rs.renderer.write().register_native_texture(
            &rs.device,
            view.output_view_srgb(),
            wgpu::FilterMode::Linear,
        );
        let lib = Library::load();
        let look = s.image_look.as_ref().map(|v| genome::render_from_json(Some(v)));
        let mut s = s;
        let mut g = genome::random_genome(rng::random_u32(), &s.gen_opts());
        if s.hold_camera {
            match &s.held_camera {
                Some(c) => genome::hold_camera(&mut g, c),
                None => s.held_camera = Some(g.camera.clone()),
            }
        }
        if s.keep_image {
            if let Some(l) = &look {
                g.render = l.clone();
            }
        }
        view.auto_fit(&mut g, 30);
        let thumb_queue = lib.items.iter().filter(|i| i.thumb.is_none()).map(|i| i.id.clone()).collect();
        let mut app = App {
            engine,
            device: rs.device.clone(),
            egui_renderer: rs.renderer.clone(),
            tex_gen: view.generation,
            view,
            thumb,
            tex_id,
            s,
            save_at: None,
            lib,
            g: g.clone(),
            playing: true,
            cam_moved: false,
            pause_settle: 0.0,
            stream: Stream::default(),
            loop_phase: 0.0,
            vo: ViewOffset::default(),
            tab: Tab::Sheep,
            sel_xf: 0,
            pop: None,
            pop_sel: vec![],
            pop_thumbs: vec![],
            score_queue: VecDeque::new(),
            auto_evolve: false,
            thumb_tex: HashMap::new(),
            thumb_queue,
            audio: None,
            listen: Default::default(),
            heard: None,
            recent_hits: vec![],
            toasts: vec![],
            job: None,
            codecs: render_out::available_codecs(),
            fps_avg: 60.0,
            adapt_cd: 0.0,
            last: Instant::now(),
            json_buf: String::new(),
            show_panel: true,
            fullscreen: false,
            free_cam: false,
            auto_cam: Default::default(),
            canvas_px: (0, 0),
            samples_rate: 0.0,
            last_samples: 0.0,
            int64,
        };
        app.set_genome(g, false, false);
        // debugging aid: open on a given tab
        if app.s.sound_on {
            app.set_sound(true);
        }
        if let Ok(t) = std::env::var("ES_TAB") {
            if let Some((tab, _)) = TABS.iter().find(|(_, n)| n.eq_ignore_ascii_case(&t)) {
                app.tab = *tab;
            }
            if t.eq_ignore_ascii_case("evolve") {
                app.seed_population();
            }
        }
        if !app.codecs.contains(&app.s.render_codec.as_str()) {
            app.s.render_codec = app.codecs.first().copied().unwrap_or("png").into();
        }
        Ok(app)
    }

    fn toast(&mut self, t: impl Into<String>) {
        self.toasts.push((t.into(), Instant::now()));
        if self.toasts.len() > 4 {
            self.toasts.remove(0);
        }
    }

    fn save_settings_soon(&mut self) {
        self.save_at = Some(Instant::now() + Duration::from_millis(500));
    }

    /* ---- genome plumbing --------------------------------------------- */

    fn look(&self) -> Option<Render> {
        if !self.s.keep_image {
            return None;
        }
        Some(
            self.s
                .image_look
                .as_ref()
                .map(|v| genome::render_from_json(Some(v)))
                .unwrap_or_else(|| self.g.render.clone()),
        )
    }

    fn mark_look(&mut self) {
        if self.s.keep_image {
            self.s.image_look = serde_json::to_value(&self.g.render).ok();
            self.save_settings_soon();
        }
    }

    fn view_applied(&self, g: &Genome) -> Genome {
        let mut g = g.clone();
        if let Some(c) = self.s.held() {
            genome::hold_camera(&mut g, c);
        }
        self.apply_view_offset(&mut g);
        // auto cam flies on top of everything else, round the same centre
        crate::autocam::apply(&mut g.camera, &self.auto_cam.offsets(self.s.auto_cam_depth));
        g
    }

    fn apply_view_offset(&self, g: &mut Genome) {
        if !self.vo.active() {
            return;
        }
        let v = self.vo;
        let cam = &mut g.camera;
        cam.zoom *= v.zoom;
        cam.rotate += v.rot;
        cam.yaw += v.yaw;
        cam.pitch = (cam.pitch + v.pitch).clamp(-1.55, 1.55);
        let min_dim = (self.canvas_px.0.min(self.canvas_px.1) as f64).max(1.0);
        let k = 2.0 / (min_dim * cam.zoom);
        let a = -cam.rotate;
        let (ca, sa) = (a.cos(), a.sin());
        let wx = -v.pan_x * k;
        let wy = v.pan_y * k;
        // a step in the image plane, then out into the world
        let (px, py) = (wx * ca - wy * sa, wx * sa + wy * ca);
        let m = genome::camera_matrix(cam.yaw + self.view.orbit_angle, cam.pitch);
        cam.x += px * m[0][0] + py * m[1][0];
        cam.y += px * m[0][1] + py * m[1][1];
        cam.z += px * m[0][2] + py * m[1][2];
        cam.x += v.pos[0];
        cam.y += v.pos[1];
        cam.z += v.pos[2];
    }

    fn set_auto_cam(&mut self, ctx: &egui::Context, on: bool) {
        // auto cam takes over from free cam
        if on && self.free_cam {
            self.set_free_cam(ctx, false);
        }
        self.auto_cam.on = on;
    }

    /// Stop auto cam where it is, keeping the view it had reached.
    fn freeze_auto_cam(&mut self) {
        if !self.auto_cam.active() {
            return;
        }
        let o = self.auto_cam.stop_now(self.s.auto_cam_depth);
        self.vo.yaw += o.yaw;
        self.vo.pitch += o.pitch;
        self.vo.zoom = (self.vo.zoom * o.dolly.exp()).clamp(0.05, 50.0);
        self.vo.rot += o.roll;
    }

    fn set_free_cam(&mut self, ctx: &egui::Context, on: bool) {
        if on {
            self.freeze_auto_cam();
        }
        self.free_cam = on;
        let grab = if on { egui::CursorGrab::Locked } else { egui::CursorGrab::None };
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorGrab(grab));
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorVisible(!on));
        if on {
            self.toast("Free cam: mouse looks, WASD flies, Shift for speed. Esc to stop.");
        }
    }

    /// A faint lattice of dots in the sheep's space, seen through the same
    /// camera as the sheep (same projection as the splat shader), fading
    /// with distance from the eye so it never fills the screen.
    fn draw_grid(&self, ui: &Ui, rect: egui::Rect) {
        let cam = self.live_camera();
        let zoom = cam.zoom.max(1e-3);
        let m = genome::camera_matrix(cam.yaw + self.view.orbit_angle, cam.pitch);
        let persp = cam.persp.clamp(0.0, 0.95);
        let ps = persp * zoom; // as the shader has it
        let half = 1.0 / zoom; // world units per frame half-height
        let has_eye = persp > 0.02;
        let centre = [cam.x, cam.y, cam.z];
        // the eye, or for a flat camera the look-at point
        // dots fade out a little beyond the look-at point
        let (origin, reach) = if has_eye {
            let d = 1.0 / ps;
            (std::array::from_fn::<f64, 3, _>(|k| centre[k] + m[2][k] * d), (d * 1.4).max(2.5 * half))
        } else {
            (centre, 2.5 * half)
        };
        // about eight dots up the frame where the sheep is, on a power of
        // two so the grid stays put while flying; coarser if that would be
        // too many to walk
        let mut spacing = 2f64.powf((half / 4.0).log2().round());
        while reach / spacing > 22.0 {
            spacing *= 2.0;
        }
        let n = (reach / spacing).ceil() as i64;
        let base: [i64; 3] = std::array::from_fn(|k| (origin[k] / spacing).round() as i64);
        let roll = -(cam.rotate + self.view.spin_angle);
        let (rc, rs) = (roll.cos(), roll.sin());
        let (w, h) = (rect.width() as f64, rect.height() as f64);
        let min_dim = w.min(h);
        let (sx, sy) = (zoom * min_dim / w, zoom * min_dim / h);
        let painter = ui.painter_at(rect);
        for i in -n..=n {
            for j in -n..=n {
                for k in -n..=n {
                    let p = [
                        (base[0] + i) as f64 * spacing,
                        (base[1] + j) as f64 * spacing,
                        (base[2] + k) as f64 * spacing,
                    ];
                    let dd = ((p[0] - origin[0]).powi(2) + (p[1] - origin[1]).powi(2) + (p[2] - origin[2]).powi(2)).sqrt();
                    let fade = 1.0 - dd / reach;
                    if fade <= 0.0 {
                        continue;
                    }
                    let wv = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
                    let dot = |r: &[f64; 3]| r[0] * wv[0] + r[1] * wv[1] + r[2] * wv[2];
                    let (cx, cy, cz) = (dot(&m[0]), dot(&m[1]), dot(&m[2]));
                    let den = 1.0 - ps * cz;
                    if den < 0.08 {
                        continue;
                    }
                    let (qx, qy) = (cx / den, cy / den);
                    let (qx, qy) = (qx * rc - qy * rs, qx * rs + qy * rc);
                    let (nx, ny) = (qx * sx, qy * sy);
                    if nx.abs() > 1.05 || ny.abs() > 1.05 {
                        continue;
                    }
                    let pos = egui::pos2(
                        rect.left() + ((nx * 0.5 + 0.5) * w) as f32,
                        rect.top() + ((0.5 - ny * 0.5) * h) as f32,
                    );
                    // nearer dots are a little bigger; all are faint
                    let r = (1.0 / den).clamp(0.9, 2.4) as f32;
                    let a = (fade.powf(1.3) * 0.5).min(0.5) as f32;
                    painter.circle_filled(pos, r, Color32::from_white_alpha((a * 255.0) as u8));
                }
            }
        }
    }

    /// The camera as it is being drawn this frame.
    fn live_camera(&self) -> genome::Camera {
        match &self.view.genome {
            Some(g) => g.camera.clone(),
            None => self.view_applied(&self.g).camera,
        }
    }

    /// Free cam: the mouse turns the camera about its eye, W/S fly along the
    /// view, A/D strafe, Space/Ctrl rise and fall, Shift is faster. Without perspective there is no
    /// eye, so the mouse orbits and W/S zoom.
    fn fly(&mut self, ctx: &egui::Context, dt: f64) {
        use egui::Key;
        if !self.free_cam {
            return;
        }
        let (esc, focused, look, keys) = ctx.input(|i| {
            let mut d = egui::Vec2::ZERO;
            for e in &i.events {
                if let egui::Event::MouseMoved(m) = e {
                    d += *m;
                }
            }
            let k = |key| i.key_down(key);
            (
                i.key_pressed(Key::Escape),
                i.focused,
                d,
                (k(Key::W), k(Key::A), k(Key::S), k(Key::D), i.modifiers.shift, k(Key::Space), i.modifiers.ctrl),
            )
        });
        if esc || !focused {
            self.set_free_cam(ctx, false);
            return;
        }
        // keys belong to flying now: a focused button would take Space as a click
        ctx.memory_mut(|m| {
            if let Some(id) = m.focused() {
                m.surrender_focus(id);
            }
        });
        let (w, a, s, d, fast, up, down) = keys;
        let fwd = (w as i32 - s as i32) as f64;
        let side = (d as i32 - a as i32) as f64;
        let rise = (up as i32 - down as i32) as f64;
        if look == egui::Vec2::ZERO && fwd == 0.0 && side == 0.0 && rise == 0.0 {
            return;
        }
        let cam = self.live_camera();
        let persp = cam.persp * cam.zoom.max(1e-3);
        let has_eye = cam.persp > 0.02;
        // the eye sits this far in front of the look-at point
        let eye_d = if has_eye { 1.0 / persp } else { 0.0 };
        let yaw = cam.yaw + self.view.orbit_angle;
        if look != egui::Vec2::ZERO {
            let k = 0.0035;
            let p1 = (cam.pitch + look.y as f64 * k).clamp(-1.55, 1.55);
            let y1 = yaw + look.x as f64 * k;
            let m0 = genome::camera_matrix(yaw, cam.pitch);
            let m1 = genome::camera_matrix(y1, p1);
            self.vo.yaw += y1 - yaw;
            self.vo.pitch += p1 - cam.pitch;
            // keep the eye where it is: move the look-at point round it
            for k in 0..3 {
                self.vo.pos[k] += (m0[2][k] - m1[2][k]) * eye_d;
            }
        }
        if fwd != 0.0 || side != 0.0 || rise != 0.0 {
            let m = genome::camera_matrix(yaw, cam.pitch);
            let boost = if fast { 4.0 } else { 1.0 };
            let half = 1.0 / cam.zoom.max(1e-3);
            // reach the look-at point in about a second and a half
            let fwd_speed = (0.65 * eye_d).max(1.5 * half) * boost * dt;
            let side_speed = 1.2 * half * boost * dt;
            // the image plane's right, after the roll
            let roll = -(cam.rotate + self.view.spin_angle);
            let (rc, rs) = (roll.cos(), roll.sin());
            for k in 0..3 {
                let right = rc * m[0][k] - rs * m[1][k];
                let up = rs * m[0][k] + rc * m[1][k];
                self.vo.pos[k] += (right * side + up * rise) * side_speed;
            }
            if has_eye {
                // the camera looks down -z
                for k in 0..3 {
                    self.vo.pos[k] -= m[2][k] * fwd * fwd_speed;
                }
            } else {
                self.vo.zoom = (self.vo.zoom * (fwd * 1.8 * boost * dt).exp()).clamp(0.05, 50.0);
            }
        }
        self.cam_moved = true;
        if !self.stream.active && !self.g.loop_enabled() {
            self.touch(true);
        }
        ctx.request_repaint();
    }

    fn set_genome(&mut self, g: Genome, fit: bool, history: bool) {
        if history {
            let cur = self.g.clone();
            self.stream.push_history(Some(&cur), -1);
        }
        self.g = g.normalized();
        self.sel_xf = self.sel_xf.min(self.g.xforms.len().saturating_sub(1));
        if let Some(c) = self.s.held() {
            // the camera carries on as it was: same view, still turning
            genome::hold_camera(&mut self.g, c);
        } else {
            self.view.spin_angle = 0.0;
            self.view.orbit_angle = 0.0;
        }
        self.loop_phase = 0.0;
        if fit {
            let mut g = self.g.clone();
            self.view.auto_fit(&mut g, 30);
            self.g = g;
        }
        let applied = self.view_applied(&self.g);
        self.view.set_genome(&applied, false);
        self.view.reset_points(self.g.seed.max(1));
        self.json_buf.clear();
    }

    /// Push the edited genome to the renderer.
    fn touch(&mut self, clear: bool) {
        self.pause_settle = PAUSE_SETTLE;
        let applied = self.view_applied(&self.g);
        self.view.set_genome(&applied, !clear);
        if clear {
            self.view.clear_accum();
        }
    }

    fn do_random(&mut self) {
        let g = stream::apply_look(genome::random_genome(rng::random_u32(), &self.s.gen_opts()), self.look().as_ref());
        self.set_genome(g, true, true);
        self.toast(format!("New sheep: {}", self.g.name));
    }

    fn do_mutate(&mut self) {
        let mix = if self.s.keep_image { evolve::NO_RENDER_MIX } else { evolve::DEFAULT_MIX };
        let g = evolve::mutate(&self.g, &MutateOpts { strength: self.s.mut_strength, mix, ..Default::default() });
        self.set_genome(g, true, true);
        self.toast(format!("Mutated → {}", self.g.name));
    }

    fn do_fit(&mut self) {
        self.vo = ViewOffset::default();
        if self.stream.active {
            self.toast("View reset");
            return;
        }
        let mut g = self.g.clone();
        self.view.auto_fit(&mut g, 30);
        self.g = g;
        self.touch(true);
        self.toast("Framed");
    }

    fn make_thumb(&mut self, g: &Genome) -> (u32, u32, Vec<u8>) {
        let t = &mut self.thumb;
        t.set_genome(g, false);
        t.mode = Mode::Refine;
        t.reset_points(g.seed.max(1));
        t.step(240);
        t.present();
        (THUMB_W, THUMB_H, t.read_pixels())
    }

    fn do_keep(&mut self) {
        let mut keep = self.view_applied(&self.g).settled();
        keep.camera.rotate += self.view.spin_angle;
        keep.camera.yaw += self.view.orbit_angle;
        let th = self.make_thumb(&keep);
        let id = self.lib.add(&keep, Some(th));
        let name = self.lib.get(&id).map(|i| i.name.clone()).unwrap_or_default();
        self.toast(format!("Kept {name}"));
    }

    fn toggle_stream(&mut self) {
        if self.stream.active {
            self.stream.active = false;
            self.g = self.g.clone().settled();
            self.touch(false);
            self.toast("Stream stopped");
            return;
        }
        self.stream.start(&self.lib, &self.s);
        let endless = self.s.stream_source == StreamSource::Endless || self.stream.list.is_empty();
        self.toast(if endless {
            "Endless stream — drifting from the current sheep".to_string()
        } else {
            format!("Streaming {} sheep", self.stream.list.len())
        });
    }

    fn skip_prev(&mut self) {
        if self.stream.active {
            if let Some(n) = self.stream.skip_prev(&self.s) {
                self.toast(format!("Back to {n}"));
            } else if self.stream.history.is_empty() {
                self.toast("No earlier sheep");
            }
            return;
        }
        match self.stream.history.pop() {
            Some((g, _)) => {
                self.set_genome(g, false, false);
                self.toast(format!("Back to {}", self.g.name));
            }
            None => self.toast("No earlier sheep"),
        }
    }

    fn skip_next(&mut self) {
        if !self.stream.active {
            self.do_random();
        } else if self.stream.skip_next() {
            self.toast("Next sheep");
        }
    }

    fn export_still(&mut self) {
        let (w, h) = if self.s.export_view {
            let k = self.s.export_scale.max(1);
            (self.view.width * k, self.view.height * k)
        } else {
            (self.s.export_w.max(16), self.s.export_h.max(16))
        };
        let name = format!("{}-{}x{}.png", library::sanitise(&self.g.name), w, h);
        let Some(path) = rfd::FileDialog::new()
            .set_directory(render_out::default_picture_dir())
            .set_file_name(&name)
            .add_filter("PNG image", &["png"])
            .save_file()
        else {
            return;
        };
        let mut g = self.view_applied(&self.g).settled();
        if self.stream.active || self.g.loop_enabled() {
            g = self.view.genome.clone().unwrap_or(g).settled();
        }
        // freeze the running roll and orbit where they are
        g.camera.rotate += self.view.spin_angle;
        g.camera.yaw += self.view.orbit_angle;
        let t0 = Instant::now();
        let px = render_out::still(self.engine.clone(), &g, w, h, self.s.export_passes, self.s.points.max(512));
        match crate::headless::write_png(&path.to_string_lossy(), w, h, &px) {
            Ok(()) => self.toast(format!("Saved {} ({:.1}s)", path.display(), t0.elapsed().as_secs_f64())),
            Err(e) => self.toast(format!("Could not save: {e}")),
        }
    }

    fn apply_quality(&mut self, q: &QualityPreset) {
        self.s.points = q.points;
        self.s.passes = q.passes;
        self.s.ss = q.ss;
        self.s.res_scale = q.res;
        self.s.target_fps = q.fps;
        self.s.auto_quality = true;
        self.view.set_point_count(q.points);
        self.canvas_px = (0, 0); // force a resize
        self.save_settings_soon();
        self.toast(format!("Quality: {}", q.label));
    }

    /* ---- evolve ------------------------------------------------------- */

    fn pop_reset_view(&mut self) {
        let n = self.pop.as_ref().map_or(0, |p| p.members.len());
        self.pop_sel = vec![false; n];
        self.pop_thumbs = (0..n).map(|_| PopThumb { tex: None }).collect();
        self.score_queue = (0..n).collect();
    }

    fn seed_population(&mut self) {
        let mut p = Population::new(self.s.pop_size);
        p.mutation_strength = self.s.mut_strength;
        p.mutation_rate = self.s.mut_rate;
        p.fresh_rate = self.s.fresh_rate;
        p.seed_random(&self.s.gen_opts());
        self.pop = Some(p);
        self.pop_reset_view();
    }

    fn seed_population_from(&mut self) {
        let mut p = Population::new(self.s.pop_size);
        let base = self.g.clone().settled();
        p.members.push(evolve::Member { genome: base.clone(), score: 0.0, scored: false });
        while p.members.len() < p.size {
            let g = evolve::mutate(&base, &MutateOpts { strength: self.s.mut_strength, ..Default::default() });
            p.members.push(evolve::Member { genome: g, score: 0.0, scored: false });
        }
        self.pop = Some(p);
        self.pop_reset_view();
    }

    fn next_generation(&mut self, parents: &[Genome]) {
        if self.pop.is_none() {
            self.seed_population();
            return;
        }
        let opts = self.s.gen_opts();
        let p = self.pop.as_mut().unwrap();
        p.size = self.s.pop_size;
        p.mutation_strength = self.s.mut_strength;
        p.mutation_rate = self.s.mut_rate;
        p.fresh_rate = self.s.fresh_rate;
        p.advance(parents, &opts);
        self.pop_reset_view();
    }

    /// Render and score one population member (spread across frames).
    fn score_one(&mut self, ctx: &egui::Context) {
        let Some(i) = self.score_queue.pop_front() else {
            if self.auto_evolve && self.pop.is_some() {
                let best = self
                    .pop
                    .as_ref()
                    .unwrap()
                    .members
                    .iter()
                    .max_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|m| (m.genome.clone(), m.score));
                if let Some((g, sc)) = best {
                    if sc > 0.62 {
                        let th = self.make_thumb(&g);
                        self.lib.add(&g, Some(th));
                    }
                }
                self.next_generation(&[]);
            }
            return;
        };
        let Some(m) = self.pop.as_ref().and_then(|p| p.members.get(i)) else { return };
        let mut g = m.genome.clone();
        self.thumb.auto_fit(&mut g, 20);
        let th = self.make_thumb(&g);
        let st = evolve::measure(&th.2, th.0 as usize, th.1 as usize);
        let score = evolve::fitness(&st, &self.s.fit);
        if let Some(m) = self.pop.as_mut().and_then(|p| p.members.get_mut(i)) {
            m.genome = g;
            m.score = score;
            m.scored = true;
        }
        if let Some(pt) = self.pop_thumbs.get_mut(i) {
            pt.tex = Some(ctx.load_texture(format!("pop{i}"), rgba_to_image(th.0, th.1, &th.2), egui::TextureOptions::LINEAR));
        }
    }

    fn flock_thumb_tex(&mut self, ctx: &egui::Context, id: &str) -> Option<egui::TextureHandle> {
        let it = self.lib.get(id)?;
        let (w, h, px) = it.thumb.as_ref()?;
        let rev = it.thumb_rev;
        if let Some((r, t)) = self.thumb_tex.get(id) {
            if *r == rev {
                return Some(t.clone());
            }
        }
        let t = ctx.load_texture(format!("flock-{id}"), rgba_to_image(*w, *h, px), egui::TextureOptions::LINEAR);
        self.thumb_tex.insert(id.to_string(), (rev, t.clone()));
        Some(t)
    }

    /* ---- per frame ---------------------------------------------------- */

    fn resize_canvas(&mut self, w: u32, h: u32) {
        if (w, h) == self.canvas_px && self.view.ss == self.s.ss.clamp(1, 4) {
            return;
        }
        self.canvas_px = (w, h);
        let rw = ((w as f32 * self.s.res_scale) as u32).max(16);
        let rh = ((h as f32 * self.s.res_scale) as u32).max(16);
        if self.view.set_size(rw, rh, self.s.ss) {
            let applied = self.view_applied(&self.g);
            self.view.set_genome(&applied, false);
        }
        if self.view.generation != self.tex_gen {
            self.tex_gen = self.view.generation;
            self.egui_renderer.write().update_egui_texture_from_wgpu_texture(
                &self.device,
                self.view.output_view_srgb(),
                wgpu::FilterMode::Linear,
                self.tex_id,
            );
        }
    }

    fn simulate(&mut self, dt: f64) {
        let adt = dt.min(MAX_ANIM_STEP);
        if self.stream.active && self.playing {
            let look = self.look();
            let fallback = self.g.clone();
            let mut ctx = Ctx { lib: &self.lib, thumb: &mut self.thumb, settings: &self.s, cast: None, look: look.as_ref() };
            let lp = self.loop_phase;
            self.g = self.stream.step(adt, &fallback, lp, &mut ctx);
            if let Some(t) = self.stream.toast.take() {
                self.toast(t);
            }
        }
        let spin = self.g.camera.spin;
        let orbit = self.g.camera.orbit;
        let loop_on = !self.stream.active && self.g.loop_enabled();
        let flying = self.auto_cam.active();
        let orbiting = orbit.abs() > 1e-6 && !self.free_cam;
        // pause stops the sheep (and its sound), not the camera: auto cam,
        // orbit, free cam and the mouse keep moving round the still sheep
        let cam_moving = flying || orbiting || std::mem::take(&mut self.cam_moved);
        if flying {
            self.auto_cam.step(adt, self.s.auto_cam_speed);
            if let Some(y) = self.auto_cam.take_orbit() {
                // eased out: keep the angle it reached
                self.vo.yaw += y;
            }
        }
        if orbiting {
            self.view.orbit_angle += orbit * adt;
        }
        if self.playing {
            if spin.abs() > 1e-6 {
                self.view.spin_angle += spin * adt;
            }
            if loop_on {
                self.loop_phase += adt / self.g.loop_seconds();
                self.loop_phase -= self.loop_phase.floor();
            }
        }
        let animate = if self.playing {
            self.stream.active || loop_on || flying || spin.abs() > 1e-6 || orbit.abs() > 1e-6
        } else {
            cam_moving
        };
        self.view.mode = if animate { Mode::Animate } else { Mode::Refine };
        let mut d = self.s.decay as f64;
        if self.stream.active {
            d = d.min(0.97);
        }
        let d = d.clamp(0.0, 0.9999);
        // decay is quoted per 60 fps frame
        self.view.decay = if d <= 0.0 { 0.0 } else { d.powf(adt.max(1.0 / 240.0) * 60.0) as f32 };
        // a loop or stream is redrawn from its genome every frame; a still
        // sheep only when touched
        let redraw = loop_on || self.stream.active || flying;
        if self.playing {
            if redraw {
                let g = if loop_on { genome::apply_loop(&self.g, self.loop_phase) } else { self.g.clone() };
                let g = self.view_applied(&g);
                self.view.set_genome(&g, true);
            }
            self.view.step(self.s.passes);
        } else {
            if cam_moving {
                self.pause_settle = PAUSE_SETTLE;
                if redraw {
                    let g = if loop_on { genome::apply_loop(&self.g, self.loop_phase) } else { self.g.clone() };
                    let g = self.view_applied(&g);
                    self.view.set_genome(&g, true);
                }
            }
            // keep drawing while the camera moves, then refine the still
            // picture for a moment and let the GPU rest
            if self.pause_settle > 0.0 {
                self.pause_settle -= dt;
                self.view.step(self.s.passes);
            }
        }
        self.view.present();
    }

    fn adapt_quality(&mut self, dt: f64) {
        if !self.s.auto_quality || !self.playing {
            return;
        }
        self.adapt_cd -= dt;
        if self.adapt_cd > 0.0 || dt >= 0.24 {
            return;
        }
        let floor_ms = 1000.0 / (self.s.target_fps as f64).max(5.0);
        let actual_ms = 1000.0 / self.fps_avg.max(1.0);
        let p = self.s.passes;
        if actual_ms > floor_ms * 1.10 && p > 1 {
            self.s.passes = (p - 1).min(((p as f64) * 0.85).round() as u32).max(1);
            self.adapt_cd = 0.6;
        } else if actual_ms < floor_ms * 0.80 && p < MAX_PASSES {
            self.s.passes = MAX_PASSES.min(p + ((p as f64 * 0.12).round() as u32).max(1));
            self.adapt_cd = 0.35;
        }
    }

    fn keys(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        use egui::Key;
        let pressed: Vec<Key> = ctx.input(|i| {
            i.events
                .iter()
                .filter_map(|e| match e {
                    egui::Event::Key { key, pressed: true, repeat, modifiers, .. }
                        if !modifiers.ctrl && !modifiers.alt && (!repeat || matches!(key, Key::ArrowLeft | Key::ArrowRight)) =>
                    {
                        Some(*key)
                    }
                    _ => None,
                })
                .collect()
        });
        for k in pressed {
            match k {
                Key::R => self.do_random(),
                Key::M => self.do_mutate(),
                Key::F => self.do_fit(),
                Key::K => self.do_keep(),
                Key::C => self.view.clear_accum(),
                Key::E => self.export_still(),
                Key::ArrowLeft => self.skip_prev(),
                Key::ArrowRight => self.skip_next(),
                Key::V | Key::F11 => {
                    self.fullscreen = !self.fullscreen;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
                }
                Key::U => self.show_panel = !self.show_panel,
                Key::P => self.playing = !self.playing,
                Key::T => {
                    let on = !self.auto_cam.on;
                    self.set_auto_cam(ctx, on);
                }
                Key::G => {
                    self.s.show_grid = !self.s.show_grid;
                    self.save_settings_soon();
                }
                Key::H => {
                    self.s.show_overlay = !self.s.show_overlay;
                    self.save_settings_soon();
                }
                Key::Plus | Key::Equals => {
                    self.s.passes = (self.s.passes + (self.s.passes / 4).max(1)).min(MAX_PASSES);
                    self.s.auto_quality = false;
                    self.toast(format!("{} passes per frame (auto quality off)", self.s.passes));
                }
                Key::Minus => {
                    self.s.passes = (self.s.passes - (self.s.passes / 5).max(1).min(self.s.passes - 1)).max(1);
                    self.s.auto_quality = false;
                    self.toast(format!("{} passes per frame (auto quality off)", self.s.passes));
                }
                Key::Escape if self.fullscreen && !self.free_cam => {
                    self.fullscreen = false;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
                }
                _ => {}
            }
        }
    }

    /* ---- panels -------------------------------------------------------- */

    fn toolbar(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Electric Shepherd").strong());
            ui.separator();
            if ui.button(if self.playing { "Pause" } else { "Play" }).on_hover_text("P").clicked() {
                self.playing = !self.playing;
            }
            if ui.button("New").on_hover_text("R — a brand new random sheep").clicked() {
                self.do_random();
            }
            if ui.button("Mutate").on_hover_text("M").clicked() {
                self.do_mutate();
            }
            if ui.button("Fit").on_hover_text("F — frame the sheep and reset the view").clicked() {
                self.do_fit();
            }
            if ui.button("Keep").on_hover_text("K — add to the flock").clicked() {
                self.do_keep();
            }
            let st = if self.stream.active { "Stop stream" } else { "Stream" };
            if ui.selectable_label(self.stream.active, st).clicked() {
                self.toggle_stream();
            }
            if ui.button("< Prev").on_hover_text("← previous sheep").clicked() {
                self.skip_prev();
            }
            if ui.button("Next >").on_hover_text("→ next sheep").clicked() {
                self.skip_next();
            }
            if ui.button("Save PNG").on_hover_text("E — export a high-quality still").clicked() {
                self.export_still();
            }
            ui.separator();
            if ui.selectable_label(self.show_panel, "Panel").on_hover_text("U").clicked() {
                self.show_panel = !self.show_panel;
            }
            ui.separator();
            if ui.checkbox(&mut self.s.show_grid, "Grid").on_hover_text("G: a faint 3D grid, to keep track of where the camera is").changed() {
                self.save_settings_soon();
            }
            let mut ac = self.auto_cam.on;
            if ui
                .checkbox(&mut ac, "Auto cam")
                .on_hover_text("T: the camera flies slowly around and through the sheep, keeping it in view")
                .changed()
            {
                self.set_auto_cam(ui.ctx(), ac);
            }
            let mut fc = self.free_cam;
            if ui
                .checkbox(&mut fc, "Free cam")
                .on_hover_text("Mouse looks, WASD flies, Space rises, Ctrl falls, Shift for speed. Esc to stop.")
                .changed()
            {
                self.set_free_cam(ui.ctx(), fc);
            }
        });
    }

    fn side_panel(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        ui.horizontal_wrapped(|ui| {
            for (t, label) in TABS {
                ui.selectable_value(&mut self.tab, *t, *label);
            }
        });
        ui.separator();
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.style_mut().spacing.slider_width = 150.0;
            let editing_blocked = self.stream.active
                && matches!(self.tab, Tab::Transforms | Tab::Palette | Tab::Loop | Tab::Sheep);
            if editing_blocked {
                hint(ui, "The stream rewrites the sheep every frame. Stop the stream to edit.");
                ui.separator();
            }
            ui.add_enabled_ui(!editing_blocked, |ui| match self.tab {
                Tab::Sheep => self.tab_sheep(ui),
                Tab::Transforms => self.tab_transforms(ui),
                Tab::Palette => self.tab_palette(ui),
                Tab::Image => self.tab_image(ui),
                Tab::Loop => self.tab_loop(ui),
                Tab::Evolve => self.tab_evolve(ui, ctx),
                Tab::Stream => self.tab_stream(ui),
                Tab::Render => self.tab_render(ui),
                Tab::Flock => self.tab_flock(ui, ctx),
                Tab::Quality => self.tab_quality(ui),
                Tab::Sound => self.tab_sound(ui),
            });
        });
    }

    fn tab_sheep(&mut self, ui: &mut Ui) {
        ui.heading(&self.g.name);
        ui.label(format!(
            "gen {} · seed {} · {} xforms{}",
            self.g.generation,
            self.g.seed,
            self.g.xforms.len(),
            if self.g.final_.is_some() { " + final" } else { "" }
        ));
        if !self.g.note.is_empty() {
            hint(ui, &self.g.note.clone());
        }
        ui.horizontal(|ui| {
            ui.label("Name");
            ui.text_edit_singleline(&mut self.g.name);
        });
        ui.collapsing("New sheep", |ui| {
            let mut ch = false;
            grid(ui, "gen", |ui| {
                let mut n = self.s.gen_num_xforms as u32;
                ui.label("Transforms");
                ch |= ui.add(Slider::new(&mut n, 0..=MAX_XFORMS as u32).custom_formatter(|v, _| {
                    if v == 0.0 { "random".into() } else { format!("{v}") }
                })).changed();
                ui.end_row();
                self.s.gen_num_xforms = n as usize;
                let mut mv = self.s.gen_max_vars as u32;
                ch |= row_u(ui, "Max variations", &mut mv, 1..=MAX_VARS as u32);
                self.s.gen_max_vars = mv as usize;
                ch |= row_b(ui, "Tame variations only", &mut self.s.gen_tame);
                ch |= row_b(ui, "3D", &mut self.s.gen_3d);
                ch |= row_f(ui, "Final transform chance", &mut self.s.gen_final_chance, 0.0..=1.0);
                ch |= row_f(ui, "Mutation strength", &mut self.s.mut_strength, 0.05..=1.2);
            });
            if ch {
                self.save_settings_soon();
            }
        });
        ui.collapsing("Camera", |ui| {
            let mut ch = false;
            grid(ui, "cam", |ui| {
                let c = &mut self.g.camera;
                ui.label("Centre x");
                ch |= ui.add(egui::DragValue::new(&mut c.x).speed(0.01)).changed();
                ui.end_row();
                ui.label("Centre y");
                ch |= ui.add(egui::DragValue::new(&mut c.y).speed(0.01)).changed();
                ui.end_row();
                ui.label("Zoom");
                ch |= ui.add(Slider::new(&mut c.zoom, 0.02..=60.0).logarithmic(true)).changed();
                ui.end_row();
                ch |= row_f(ui, "Roll", &mut c.rotate, -std::f64::consts::PI..=std::f64::consts::PI);
                ch |= row_f(ui, "Roll speed (rad/s)", &mut c.spin, -2.0..=2.0);
                ui.label("Centre depth");
                ch |= ui.add(egui::DragValue::new(&mut c.z).speed(0.01)).changed();
                ui.end_row();
                ch |= row_f(ui, "Orbit", &mut c.yaw, -std::f64::consts::PI..=std::f64::consts::PI);
                ch |= row_f(ui, "Tilt", &mut c.pitch, -1.55..=1.55);
                ch |= row_f(ui, "Orbit speed (rad/s)", &mut c.orbit, -1.5..=1.5);
                ch |= row_f(ui, "Perspective", &mut c.persp, 0.0..=0.9);
                ch |= row_f(ui, "Depth of field", &mut c.dof, 0.0..=0.4);
                ch |= row_f(ui, "Focus", &mut c.focus, -2.0..=2.0);
            });
            ui.horizontal(|ui| {
                ui.label("Auto cam speed");
                ch |= ui.add(Slider::new(&mut self.s.auto_cam_speed, 0.1..=3.0)).changed();
            });
            ui.horizontal(|ui| {
                ui.label("Auto cam closest");
                ch |= ui
                    .add(Slider::new(&mut self.s.auto_cam_depth, 1.2..=12.0).logarithmic(true).suffix("x"))
                    .on_hover_text("How much closer than the framed view it flies at its nearest. Above about 3x it passes inside the sheep.")
                    .changed();
            });
            let mut hold = self.s.hold_camera;
            if ui
                .checkbox(&mut hold, "Same camera for every sheep")
                .on_hover_text("Roll, orbit, tilt, perspective, depth of field and their speeds stay put when the sheep changes. Each sheep is still framed to fit.")
                .changed()
            {
                self.s.hold_camera = hold;
                ch = true;
            }
            hint(ui, "Right-drag the picture to orbit; Shift-drag to roll; free cam to fly. Focus is depth from the centre, + nearer.");
            if ch {
                if self.s.hold_camera {
                    self.s.held_camera = Some(self.g.camera.clone());
                }
                self.save_settings_soon();
                self.touch(true);
            }
        });
        ui.collapsing("JSON", |ui| {
            if self.json_buf.is_empty() {
                self.json_buf = self.g.to_json(true);
            }
            ui.horizontal(|ui| {
                if ui.button("Refresh").clicked() {
                    self.json_buf = self.g.to_json(true);
                }
                if ui.button("Apply").clicked() {
                    match Genome::parse(&self.json_buf) {
                        Ok(mut v) => {
                            let g = v.remove(0);
                            self.set_genome(g, false, true);
                            self.toast("Applied");
                        }
                        Err(e) => self.toast(format!("Invalid sheep: {e}")),
                    }
                }
                if ui.button("Copy").clicked() {
                    ui.ctx().copy_text(self.json_buf.clone());
                    self.toast("Copied");
                }
            });
            egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                ui.add(egui::TextEdit::multiline(&mut self.json_buf).code_editor().desired_width(f32::INFINITY));
            });
        });
        ui.horizontal(|ui| {
            if ui.button("Open .sheep.json…").clicked() {
                if let Some(p) = rfd::FileDialog::new().add_filter("Sheep", &["json"]).pick_file() {
                    match std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|t| Genome::parse(&t)) {
                        Ok(mut v) => {
                            let g = v.remove(0);
                            self.set_genome(g, false, true);
                        }
                        Err(e) => self.toast(e),
                    }
                }
            }
            if ui.button("Save .sheep.json…").clicked() {
                let name = format!("{}.sheep.json", library::sanitise(&self.g.name));
                if let Some(p) = rfd::FileDialog::new().set_file_name(&name).save_file() {
                    let txt = self.view_applied(&self.g).settled().to_json(true);
                    match std::fs::write(&p, txt) {
                        Ok(()) => self.toast(format!("Saved {}", p.display())),
                        Err(e) => self.toast(e.to_string()),
                    }
                }
            }
        });
    }

    fn xform_editor(ui: &mut Ui, xf: &mut Xform, n_xf: usize, is_final: bool) -> (bool, bool) {
        // returns (changed, structure changed)
        let mut ch = false;
        let mut st = false;
        grid(ui, "xf", |ui| {
            if !is_final {
                ch |= row_f(ui, "Weight", &mut xf.weight, 0.0..=3.0);
            }
            ch |= row_f(ui, "Colour", &mut xf.color, 0.0..=1.0);
            ch |= row_f(ui, "Colour speed", &mut xf.color_speed, 0.0..=1.0);
            ch |= row_f(ui, "Opacity", &mut xf.opacity, 0.0..=1.0);
        });
        ui.label("Affine   x' = a·x + b·y + c,   y' = d·x + e·y + f");
        let aff = |ui: &mut Ui, m: &mut [f64; 6]| {
            let mut c = false;
            egui::Grid::new(ui.next_auto_id()).show(ui, |ui| {
                for (i, n) in ["a", "b", "c", "d", "e", "f"].iter().enumerate() {
                    ui.label(*n);
                    c |= ui.add(egui::DragValue::new(&mut m[i]).speed(0.005).fixed_decimals(3)).changed();
                    if i == 2 {
                        ui.end_row();
                    }
                }
            });
            c
        };
        ch |= aff(ui, &mut xf.affine);
        ui.horizontal(|ui| {
            ch |= ui.checkbox(&mut xf.use_post, "Post transform").changed();
            if ui.small_button("rotate 90°").clicked() {
                let a = xf.affine;
                xf.affine = [-a[3], -a[4], a[2], a[0], a[1], a[5]];
                ch = true;
            }
            if ui.small_button("reset").clicked() {
                xf.affine = genome::IDENTITY;
                ch = true;
            }
        });
        if xf.use_post {
            ch |= aff(ui, &mut xf.post);
        }
        ui.collapsing("Depth", |ui| {
            hint(ui, "x += xz·z,  y += yz·z,  z' = zx·x + zy·y + zz·z + zt");
            egui::Grid::new("depth").show(ui, |ui| {
                for (i, n) in ["xz", "yz", "zx", "zy", "zz", "zt"].iter().enumerate() {
                    ui.label(*n);
                    ch |= ui.add(egui::DragValue::new(&mut xf.z[i]).speed(0.005).fixed_decimals(3)).changed();
                    if i % 3 == 2 {
                        ui.end_row();
                    }
                }
            });
            ui.horizontal(|ui| {
                if ui.small_button("Extrude").on_hover_text("Random depth and tilt").clicked() {
                    genome::extrude(xf, &mut Rng::random());
                    ch = true;
                }
                if ui.small_button("Flatten").clicked() {
                    xf.z = [0.0; 6];
                    ch = true;
                }
            });
        });
        ui.separator();
        ui.label("Variations");
        let mut remove = None;
        for (vi, ve) in xf.vars.iter_mut().enumerate() {
            ui.push_id(vi, |ui| {
                ui.horizontal(|ui| {
                    let before = ve.v.clone();
                    egui::ComboBox::from_id_salt("v").selected_text(&ve.v).height(400.0).show_ui(ui, |ui| {
                        for v in variations::list() {
                            let r = ui.selectable_value(&mut ve.v, v.name.to_string(), v.name);
                            if !v.tags.is_empty() {
                                r.on_hover_text(v.tags);
                            }
                        }
                    });
                    if ve.v != before {
                        ve.p = variations::defaults(variations::id_of(&ve.v));
                        ch = true;
                        st = true;
                    }
                    ch |= ui.add(egui::DragValue::new(&mut ve.w).speed(0.01).range(-3.0..=3.0)).changed();
                    if ui.small_button("x").clicked() {
                        remove = Some(vi);
                    }
                });
                if let Some(var) = variations::by_name(&ve.v) {
                    for (pi, p) in var.params.iter().enumerate() {
                        ui.horizontal(|ui| {
                            ui.add_space(16.0);
                            ch |= ui.add(Slider::new(&mut ve.p[pi], p.min..=p.max).text(p.name)).changed();
                        });
                    }
                }
            });
        }
        if let Some(i) = remove {
            if xf.vars.len() > 1 {
                xf.vars.remove(i);
                ch = true;
                st = true;
            }
        }
        if xf.vars.len() < MAX_VARS && ui.button("+ Add variation").clicked() {
            xf.vars.push(genome::VarEntry { v: "linear".into(), w: 0.5, p: [0.0; 6] });
            ch = true;
            st = true;
        }
        if !is_final && n_xf > 1 {
            ui.collapsing("Xaos (outgoing weights)", |ui| {
                let x = xf.xaos.get_or_insert_with(|| vec![1.0; n_xf]);
                x.resize(n_xf, 1.0);
                egui::Grid::new("xaos").show(ui, |ui| {
                    for (j, w) in x.iter_mut().enumerate() {
                        ui.label(format!("→ {}", j + 1));
                        ch |= ui.add(egui::DragValue::new(w).speed(0.01).range(0.0..=5.0)).changed();
                        if j % 3 == 2 {
                            ui.end_row();
                        }
                    }
                });
                if ui.small_button("reset").clicked() {
                    xf.xaos = None;
                    ch = true;
                }
            });
        }
        (ch, st)
    }

    fn tab_transforms(&mut self, ui: &mut Ui) {
        let n = self.g.xforms.len();
        ui.horizontal_wrapped(|ui| {
            for i in 0..n {
                ui.selectable_value(&mut self.sel_xf, i, format!("{}", i + 1));
            }
            if self.g.final_.is_some() {
                ui.selectable_value(&mut self.sel_xf, usize::MAX, "final");
            }
        });
        let mut ch = false;
        ui.horizontal(|ui| {
            if n < MAX_XFORMS && ui.button("+ Transform").clicked() {
                let mut r = Rng::random();
                let xf = Xform {
                    affine: genome::random_affine(&mut r, true),
                    vars: genome::random_variation_set(&mut r, 2),
                    color: r.next(),
                    ..Default::default()
                };
                self.g.xforms.push(xf);
                for x in &mut self.g.xforms {
                    x.xaos = None;
                }
                self.sel_xf = self.g.xforms.len() - 1;
                ch = true;
            }
            if n > 1 && self.sel_xf < n && ui.button("− Remove").clicked() {
                self.g.xforms.remove(self.sel_xf);
                for x in &mut self.g.xforms {
                    x.xaos = None;
                }
                self.g.loop_.animators.retain(|a| a.x.is_none_or(|x| x < 0 || (x as usize) < n - 1));
                self.sel_xf = self.sel_xf.min(n - 2);
                ch = true;
            }
            if self.sel_xf < n && n < MAX_XFORMS && ui.button("Duplicate").clicked() {
                let x = self.g.xforms[self.sel_xf].clone();
                self.g.xforms.push(x);
                for x in &mut self.g.xforms {
                    x.xaos = None;
                }
                ch = true;
            }
            if self.g.final_.is_none() {
                if ui.button("+ Final").clicked() {
                    self.g.final_ = Some(Xform::default());
                    self.sel_xf = usize::MAX;
                    ch = true;
                }
            } else if ui.button("− Final").clicked() {
                self.g.final_ = None;
                self.sel_xf = 0;
                ch = true;
            }
        });
        ui.separator();
        let n = self.g.xforms.len();
        let (c, _) = if self.sel_xf == usize::MAX {
            match self.g.final_.as_mut() {
                Some(f) => Self::xform_editor(ui, f, n, true),
                None => (false, false),
            }
        } else {
            self.sel_xf = self.sel_xf.min(n - 1);
            Self::xform_editor(ui, &mut self.g.xforms[self.sel_xf], n, false)
        };
        if c || ch {
            self.touch(true);
        }
    }

    fn tab_palette(&mut self, ui: &mut Ui) {
        // preview strip
        let lut = self.g.palette.build_lut();
        let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 28.0), egui::Sense::hover());
        let p = ui.painter();
        let n = 128;
        for i in 0..n {
            let c = lut[i * 255 / (n - 1)];
            let x0 = rect.left() + rect.width() * i as f32 / n as f32;
            let x1 = rect.left() + rect.width() * (i + 1) as f32 / n as f32 + 0.5;
            let col = Color32::from_rgb(
                (c[0].clamp(0.0, 1.0) * 255.0) as u8,
                (c[1].clamp(0.0, 1.0) * 255.0) as u8,
                (c[2].clamp(0.0, 1.0) * 255.0) as u8,
            );
            p.rect_filled(egui::Rect::from_x_y_ranges(x0..=x1, rect.y_range()), 0.0, col);
        }
        let mut ch = false;
        let pal = &mut self.g.palette;
        grid(ui, "pal", |ui| {
            ui.label("Source");
            let before = (pal.mode.clone(), pal.preset.clone());
            egui::ComboBox::from_id_salt("mode").selected_text(&pal.mode).show_ui(ui, |ui| {
                for m in palette::GEN_MODES {
                    ui.selectable_value(&mut pal.mode, m.to_string(), *m);
                }
                if pal.stops.is_some() {
                    ui.label(RichText::new("(currently baked stops)").weak());
                }
            });
            ui.end_row();
            if pal.mode == "preset" {
                ui.label("Preset");
                let cur = pal.preset.clone().unwrap_or_default();
                egui::ComboBox::from_id_salt("preset").selected_text(&cur).height(400.0).show_ui(ui, |ui| {
                    for name in palette::preset_names() {
                        if ui.selectable_label(cur == name, name).clicked() {
                            pal.preset = Some(name.to_string());
                        }
                    }
                });
                ui.end_row();
            } else {
                ui.label("Seed");
                ui.horizontal(|ui| {
                    let mut sd = pal.seed;
                    if ui.add(egui::DragValue::new(&mut sd)).changed() {
                        pal.seed = sd;
                        pal.stops = None;
                        ch = true;
                    }
                    if ui.small_button("New seed").clicked() {
                        pal.seed = rng::random_u32() % 1_000_000_000;
                        pal.stops = None;
                        ch = true;
                    }
                });
                ui.end_row();
            }
            if (pal.mode.clone(), pal.preset.clone()) != before {
                pal.stops = None;
                ch = true;
            }
            ch |= row_f(ui, "Rotate", &mut pal.rotate, 0.0..=1.0);
            ch |= row_f(ui, "Hue shift", &mut pal.hue_shift, -0.5..=0.5);
            ch |= row_f(ui, "Saturation", &mut pal.saturation, 0.0..=2.0);
            ch |= row_f(ui, "Value", &mut pal.value, 0.2..=2.0);
            ch |= row_f(ui, "Contrast", &mut pal.contrast, 0.3..=2.5);
            ch |= row_b(ui, "Reverse", &mut pal.reverse);
            ch |= row_b(ui, "Smooth", &mut pal.smooth);
        });
        if ui.button("Random palette").clicked() {
            self.g.palette = Palette::random(&mut Rng::random());
            ch = true;
        }
        if ch {
            self.touch(true);
        }
    }

    fn tab_image(&mut self, ui: &mut Ui) {
        let mut keep = self.s.keep_image;
        if ui.checkbox(&mut keep, "Keep this look for new sheep").changed() {
            self.s.keep_image = keep;
            self.s.image_look = if self.s.keep_image { serde_json::to_value(&self.g.render).ok() } else { None };
            self.save_settings_soon();
        }
        hint(
            ui,
            if self.s.keep_image {
                "Everything on this tab carries over to sheep you generate and mutate. Sheep from the flock bring their own look."
            } else {
                "Each new sheep arrives with its own look."
            },
        );
        let mut look = false;
        let mut clear = false;
        let r = &mut self.g.render;
        ui.collapsing("Tone mapping", |ui| {
            grid(ui, "tone", |ui| {
                look |= row_f(ui, "Brightness", &mut r.brightness, 0.2..=14.0);
                look |= row_f(ui, "Gamma", &mut r.gamma, 1.0..=8.0);
                look |= row_f(ui, "Gamma threshold", &mut r.gamma_threshold, 0.0..=0.2);
                look |= row_f(ui, "Vibrancy", &mut r.vibrancy, 0.0..=1.0);
                look |= row_f(ui, "Highlight roll", &mut r.highlight_power, 0.0..=2.0);
            });
        })
        .header_response
        .on_hover_text("How density becomes brightness");
        ui.collapsing("Sampling & filter", |ui| {
            grid(ui, "filt", |ui| {
                look |= row_b(ui, "Density estimation", &mut r.de);
                look |= row_f(ui, "DE radius", &mut r.de_radius, 0.0..=5.0);
                look |= row_f(ui, "DE falloff", &mut r.de_alpha, 0.05..=1.5);
                let j = row_f(ui, "Jitter", &mut r.jitter, 0.0..=3.0);
                look |= j;
                clear |= j;
                ui.label("Denoise passes");
                let mut dn = r.denoise.round() as u32;
                if ui.add(Slider::new(&mut dn, 0..=4)).changed() {
                    r.denoise = dn as f64;
                    look = true;
                }
                ui.end_row();
                look |= row_f(ui, "Denoise strength", &mut r.denoise_strength, 0.0..=1.0);
                ui.label("Symmetry");
                if ui.add(Slider::new(&mut r.symmetry, 1..=16)).changed() {
                    look = true;
                    clear = true;
                }
                ui.end_row();
                let m = row_b(ui, "Mirror", &mut r.symmetry_mirror);
                look |= m;
                clear |= m;
            });
        });
        ui.collapsing("Post processing", |ui| {
            grid(ui, "post", |ui| {
                look |= row_f(ui, "Glow", &mut r.glow, 0.0..=1.5);
                look |= row_f(ui, "Glow radius", &mut r.glow_radius, 0.2..=8.0);
                look |= row_f(ui, "Glow threshold", &mut r.glow_threshold, 0.0..=1.5);
                look |= row_f(ui, "Vignette", &mut r.vignette, 0.0..=1.5);
                look |= row_f(ui, "Grain", &mut r.grain, 0.0..=0.2);
                look |= row_f(ui, "Contrast", &mut r.contrast, 0.2..=2.5);
                look |= row_f(ui, "Saturation", &mut r.saturation, 0.0..=2.5);
                look |= row_f(ui, "Hue shift", &mut r.hue_shift, -0.5..=0.5);
                ui.label("Background");
                let mut c = [r.background[0] as f32, r.background[1] as f32, r.background[2] as f32];
                if ui.color_edit_button_rgb(&mut c).changed() {
                    r.background = [c[0] as f64, c[1] as f64, c[2] as f64];
                    look = true;
                }
                ui.end_row();
            });
        });
        ui.collapsing("Motion", |ui| {
            grid(ui, "motion", |ui| {
                if row_f32(ui, "Trail decay", &mut self.s.decay, 0.0..=0.995) {
                    self.save_settings_soon();
                }
            });
            hint(ui, "How much of the previous exposure survives each frame while anything moves. A still sheep ignores it and keeps refining.");
        });
        if ui.button("Reset all image settings").clicked() {
            self.g.render = Render::default();
            look = true;
            clear = true;
        }
        if look {
            self.touch(clear);
            self.mark_look();
        }
    }

    fn tab_loop(&mut self, ui: &mut Ui) {
        hint(ui, "A sheep is a short animation that returns exactly to where it began.");
        let mut ch = false;
        let n = self.g.xforms.len() as i32;
        grid(ui, "loop", |ui| {
            ch |= row_b(ui, "Enabled", &mut self.g.loop_.enabled);
            ch |= row_f(ui, "Seconds", &mut self.g.loop_.seconds, 0.5..=60.0);
        });
        let mut remove = None;
        for (i, an) in self.g.loop_.animators.iter_mut().enumerate() {
            ui.push_id(i, |ui| {
                ui.group(|ui| {
                    ui.horizontal(|ui| {
                        let label = genome::loop_target(&an.t).map_or(an.t.as_str(), |t| t.label);
                        egui::ComboBox::from_id_salt("t").selected_text(label).show_ui(ui, |ui| {
                            for t in LOOP_TARGETS {
                                if ui.selectable_label(an.t == t.t, t.label).clicked() {
                                    an.t = t.t.into();
                                    an.a = t.def;
                                    an.x = if t.xform { Some(0) } else { None };
                                    an.s = if t.slot { Some(0) } else { None };
                                    an.q = if t.param { Some(0) } else { None };
                                    ch = true;
                                }
                            }
                        });
                        if ui.small_button("x").clicked() {
                            remove = Some(i);
                        }
                    });
                    let tgt = genome::loop_target(&an.t);
                    egui::Grid::new("an").show(ui, |ui| {
                        if tgt.is_some_and(|t| t.xform) {
                            ui.label("Transform");
                            let mut x = an.x.unwrap_or(0);
                            if ui.add(egui::DragValue::new(&mut x).range(-1..=n - 1)).on_hover_text("-1 = final").changed() {
                                an.x = Some(x);
                                ch = true;
                            }
                            ui.end_row();
                        }
                        if tgt.is_some_and(|t| t.slot) {
                            ui.label("Variation slot");
                            let mut s = an.s.unwrap_or(0);
                            if ui.add(egui::DragValue::new(&mut s).range(0..=MAX_VARS - 1)).changed() {
                                an.s = Some(s);
                                ch = true;
                            }
                            ui.end_row();
                        }
                        if tgt.is_some_and(|t| t.param) {
                            ui.label("Parameter");
                            let mut q = an.q.unwrap_or(0);
                            if ui.add(egui::DragValue::new(&mut q).range(0..=5)).changed() {
                                an.q = Some(q);
                                ch = true;
                            }
                            ui.end_row();
                        }
                        ui.label("Cycles");
                        ch |= ui.add(egui::DragValue::new(&mut an.k).range(-8..=8)).changed();
                        ui.end_row();
                        if let Some((lo, hi)) = tgt.and_then(|t| t.amp) {
                            ui.label("Amount");
                            ch |= ui.add(Slider::new(&mut an.a, lo..=hi)).changed();
                            ui.end_row();
                            ui.label("Phase");
                            ch |= ui.add(Slider::new(&mut an.p, 0.0..=1.0)).changed();
                            ui.end_row();
                        }
                    });
                });
            });
        }
        if let Some(i) = remove {
            self.g.loop_.animators.remove(i);
            ch = true;
        }
        ui.horizontal(|ui| {
            if ui.button("+ Channel").clicked() {
                self.g.loop_.animators.push(Animator { t: "spin".into(), x: Some(0), s: None, q: None, k: 1, a: 1.0, p: 0.0 });
                self.g.loop_.enabled = true;
                ch = true;
            }
            if ui.button("Random loop").clicked() {
                self.g.loop_ = genome::random_loop(&mut Rng::random(), &self.g);
                ch = true;
            }
        });
        if ch {
            self.touch(!self.g.loop_enabled());
        }
    }

    fn tab_evolve(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        hint(ui, "Click thumbnails to choose parents, then Breed. Double-click to load one. Or let auto-evolve judge each generation itself.");
        ui.horizontal_wrapped(|ui| {
            if ui.button("New population").clicked() {
                self.seed_population();
            }
            if ui.button("Seed from current").clicked() {
                self.seed_population_from();
            }
            if ui.button(RichText::new("Breed selected").strong()).clicked() {
                let parents: Vec<Genome> = self
                    .pop
                    .as_ref()
                    .map(|p| {
                        p.members
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| self.pop_sel.get(*i).copied().unwrap_or(false))
                            .map(|(_, m)| m.genome.clone())
                            .collect()
                    })
                    .unwrap_or_default();
                if parents.is_empty() {
                    self.toast("Select one or more thumbnails first");
                } else {
                    self.next_generation(&parents);
                }
            }
            if ui.button("Next generation").clicked() {
                self.next_generation(&[]);
            }
            if ui.selectable_label(self.auto_evolve, "Auto-evolve").clicked() {
                self.auto_evolve = !self.auto_evolve;
                if self.auto_evolve && self.pop.is_none() {
                    self.seed_population();
                }
            }
            if ui.button("Keep selected").clicked() {
                let picks: Vec<Genome> = self
                    .pop
                    .as_ref()
                    .map(|p| {
                        p.members
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| self.pop_sel.get(*i).copied().unwrap_or(false))
                            .map(|(_, m)| m.genome.clone())
                            .collect()
                    })
                    .unwrap_or_default();
                for g in &picks {
                    let th = self.make_thumb(g);
                    self.lib.add(g, Some(th));
                }
                self.toast(format!("Kept {}", picks.len()));
            }
        });
        if let Some(p) = &self.pop {
            ui.label(format!("Generation {}{}", p.generation, if self.score_queue.is_empty() { "" } else { " · scoring…" }));
            let mut load = None;
            let w = ((ui.available_width() - 12.0) / 3.0).max(60.0);
            egui::Grid::new("pop").spacing([4.0, 4.0]).show(ui, |ui| {
                for (i, m) in p.members.iter().enumerate() {
                    let sel = self.pop_sel.get(i).copied().unwrap_or(false);
                    ui.vertical(|ui| {
                        let size = egui::vec2(w, w * THUMB_H as f32 / THUMB_W as f32);
                        let resp = match self.pop_thumbs.get(i).and_then(|t| t.tex.as_ref()) {
                            Some(t) => ui.add(egui::Image::new((t.id(), size)).sense(egui::Sense::click())),
                            None => {
                                let (r, resp) = ui.allocate_exact_size(size, egui::Sense::click());
                                ui.painter().rect_filled(r, 2.0, Color32::from_gray(25));
                                resp
                            }
                        };
                        if sel {
                            ui.painter().rect_stroke(resp.rect, 2.0, egui::Stroke::new(2.0, Color32::GOLD), egui::StrokeKind::Inside);
                        }
                        if resp.double_clicked() {
                            load = Some(m.genome.clone());
                        } else if resp.clicked() {
                            if let Some(s) = self.pop_sel.get_mut(i) {
                                *s = !*s;
                            }
                        }
                        ui.label(
                            RichText::new(format!(
                                "{} · {}",
                                m.genome.name,
                                if m.scored { format!("{:.2}", m.score) } else { "–".into() }
                            ))
                            .small(),
                        );
                    });
                    if i % 3 == 2 {
                        ui.end_row();
                    }
                }
            });
            if let Some(g) = load {
                self.set_genome(g, false, true);
            }
        }
        let _ = ctx;
        ui.collapsing("Breeding settings", |ui| {
            let mut ch = false;
            grid(ui, "breed", |ui| {
                let mut ps = self.s.pop_size as u32;
                ch |= row_u(ui, "Population", &mut ps, 3..=18);
                self.s.pop_size = ps as usize;
                ch |= row_f(ui, "Mutation strength", &mut self.s.mut_strength, 0.05..=1.2);
                ch |= row_f(ui, "Mutation rate", &mut self.s.mut_rate, 0.0..=1.0);
                ch |= row_f(ui, "Fresh blood", &mut self.s.fresh_rate, 0.0..=0.6);
            });
            if ch {
                self.save_settings_soon();
            }
        });
        ui.collapsing("Fitness weights", |ui| {
            hint(ui, "What the automatic judge rewards.");
            let mut ch = false;
            grid(ui, "fit", |ui| {
                let f = &mut self.s.fit;
                ch |= row_f(ui, "Coverage", &mut f.coverage, 0.0..=3.0);
                ch |= row_f(ui, "Tonal range", &mut f.entropy, 0.0..=3.0);
                ch |= row_f(ui, "Colourfulness", &mut f.colour, 0.0..=3.0);
                ch |= row_f(ui, "Detail", &mut f.detail, 0.0..=3.0);
                ch |= row_f(ui, "Contrast", &mut f.contrast, 0.0..=3.0);
            });
            if ch {
                self.save_settings_soon();
            }
        });
    }

    fn tab_stream(&mut self, ui: &mut Ui) {
        hint(ui, "Settles on a sheep, plays its loop a few times, then morphs into the next one — forever.");
        let mut ch = false;
        ui.horizontal(|ui| {
            ui.label("Source");
            ch |= ui.radio_value(&mut self.s.stream_source, StreamSource::Flock, "Flock playlist").changed();
            ch |= ui.radio_value(&mut self.s.stream_source, StreamSource::Endless, "Endless — new sheep").changed();
        });
        ui.horizontal_wrapped(|ui| {
            let label = if self.stream.active { "Stop stream" } else { "Start stream" };
            if ui.button(RichText::new(label).strong()).clicked() {
                self.toggle_stream();
            }
            if ui.button("Use whole flock").clicked() {
                if self.lib.items.is_empty() {
                    self.toast("The flock is empty — press K to keep the current sheep");
                } else {
                    self.stream.list = self.lib.items.iter().map(|i| i.id.clone()).collect();
                    self.stream.idx = 0;
                    self.s.stream_source = StreamSource::Flock;
                    ch = true;
                    self.toast(format!("Playlist: {} sheep", self.stream.list.len()));
                }
            }
            if ui.button("+ Add current").clicked() {
                let th = self.make_thumb(&self.g.clone().settled());
                let id = self.lib.add(&self.g.clone().settled(), Some(th));
                if !self.stream.list.contains(&id) {
                    self.stream.list.push(id);
                }
                self.s.stream_source = StreamSource::Flock;
                ch = true;
            }
            if ui.button("Clear list").clicked() {
                self.stream.list.clear();
            }
        });
        self.stream.prune(&self.lib);
        if self.s.stream_source == StreamSource::Flock {
            let mut action: Option<(usize, i32)> = None;
            egui::ScrollArea::vertical().id_salt("pl").max_height(180.0).show(ui, |ui| {
                for (i, id) in self.stream.list.iter().enumerate() {
                    let name = self.lib.get(id).map_or("?", |it| it.name.as_str());
                    ui.horizontal(|ui| {
                        let cur = self.stream.active && i == self.stream.idx;
                        ui.label(RichText::new(format!("{}. {}", i + 1, name)).strong_if(cur));
                        if ui.small_button("up").clicked() {
                            action = Some((i, -1));
                        }
                        if ui.small_button("down").clicked() {
                            action = Some((i, 1));
                        }
                        if ui.small_button("x").clicked() {
                            action = Some((i, 0));
                        }
                    });
                }
            });
            if let Some((i, d)) = action {
                let l = &mut self.stream.list;
                match d {
                    0 => {
                        l.remove(i);
                    }
                    -1 if i > 0 => l.swap(i, i - 1),
                    1 if i + 1 < l.len() => l.swap(i, i + 1),
                    _ => {}
                }
            }
        }
        ui.collapsing("Loops", |ui| {
            grid(ui, "loops", |ui| {
                ch |= row_u(ui, "Loops per sheep", &mut self.s.loops_per_sheep, 1..=20);
                ch |= row_b(ui, "Same length for every sheep", &mut self.s.stream_loop_override);
                if self.s.stream_loop_override {
                    ch |= row_f(ui, "Loop length (s)", &mut self.s.stream_loop_secs, 2.0..=60.0);
                }
                ch |= row_f(ui, "Hold (no loop)", &mut self.s.stream_hold, 0.0..=30.0);
                ch |= row_f(ui, "Transition (s)", &mut self.s.stream_trans, 0.5..=30.0);
                ch |= row_b(ui, "Shuffle", &mut self.s.stream_shuffle);
            });
        });
        ui.collapsing("Drift", |ui| {
            hint(ui, "Between hops, the sheep slowly evolves: each generation is a gentle, position-locked mutation that keeps the camera still.");
            grid(ui, "drift", |ui| {
                ch |= row_b(ui, "Drift", &mut self.s.stream_drift_on);
                ch |= row_u(ui, "Generations", &mut self.s.stream_drift, 1..=20);
                ch |= row_f(ui, "Strength", &mut self.s.stream_drift_strength, 0.02..=0.8);
                ch |= row_u(ui, "Candidates", &mut self.s.stream_drift_tries, 1..=8);
                ch |= row_f(ui, "Eased morph", &mut self.s.stream_drift_hold, 0.0..=1.0);
            });
        });
        ui.collapsing("Endless", |ui| {
            hint(ui, "Where each new sheep comes from (relative weights). Candidates are auditioned offscreen and the best is kept.");
            grid(ui, "endless", |ui| {
                ch |= row_f(ui, "Brand new", &mut self.s.endless_fresh, 0.0..=2.0);
                ch |= row_f(ui, "Mutation", &mut self.s.endless_mutate, 0.0..=2.0);
                ch |= row_f(ui, "Crossbreed flock", &mut self.s.endless_cross, 0.0..=2.0);
                ch |= row_f(ui, "Replay flock", &mut self.s.endless_flock, 0.0..=2.0);
                ch |= row_f(ui, "Mutation strength", &mut self.s.endless_mutate_strength, 0.05..=1.2);
                ch |= row_b(ui, "Avoid repeats", &mut self.s.endless_avoid_repeat);
                ch |= row_u(ui, "Candidates", &mut self.s.endless_tries, 1..=8);
                ch |= row_f(ui, "Good enough score", &mut self.s.endless_min_score, 0.0..=1.0);
            });
        });
        if ch {
            self.save_settings_soon();
        }
    }

    fn tab_render(&mut self, ui: &mut Ui) {
        let mut ch = false;
        ui.heading("Still image");
        grid(ui, "still", |ui| {
            ch |= row_b(ui, "Window shape", &mut self.s.export_view);
            if self.s.export_view {
                ch |= row_u(ui, "Scale", &mut self.s.export_scale, 1..=6);
            } else {
                ch |= row_u(ui, "Width", &mut self.s.export_w, 64..=8192);
                ch |= row_u(ui, "Height", &mut self.s.export_h, 64..=8192);
            }
            ch |= row_u(ui, "Passes", &mut self.s.export_passes, 50..=8000);
        });
        if ui.button("Save PNG…").clicked() {
            self.export_still();
        }
        ui.separator();
        ui.heading("Video");
        if let Some(job) = &mut self.job {
            let p = job.progress();
            ui.add(egui::ProgressBar::new(p).show_percentage());
            match job.phase {
                JobPhase::Casting => {
                    ui.label("Casting: breeding sheep for the timeline…");
                }
                JobPhase::Rendering => {
                    ui.label(format!(
                        "Frame {}/{} at {}×{}{}",
                        job.frame,
                        job.total_frames,
                        job.w,
                        job.h,
                        job.eta_secs().map_or(String::new(), |e| format!(" · {:.0}s left", e))
                    ));
                }
                _ => {
                    ui.label(&job.message);
                }
            }
            let running = matches!(job.phase, JobPhase::Casting | JobPhase::Rendering);
            if running && ui.button("Cancel").clicked() {
                job.cancel();
            }
            if !running && ui.button("Dismiss").clicked() {
                self.job = None;
                self.canvas_px = (0, 0);
            }
            return;
        }
        grid(ui, "video", |ui| {
            ui.label("Source");
            ui.horizontal(|ui| {
                ch |= ui.radio_value(&mut self.s.render_source, RenderSource::Sheep, "This sheep").changed();
                ch |= ui.radio_value(&mut self.s.render_source, RenderSource::Flock, "Flock").changed();
                ch |= ui.radio_value(&mut self.s.render_source, RenderSource::Endless, "Endless").changed();
            });
            ui.end_row();
            ch |= row_f(ui, "Seconds", &mut self.s.render_seconds, 1.0..=600.0);
            ch |= row_u(ui, "Width", &mut self.s.render_w, 64..=7680);
            ch |= row_u(ui, "Height", &mut self.s.render_h, 64..=4320);
            ch |= row_u(ui, "FPS", &mut self.s.render_fps, 12..=120);
            ch |= row_u(ui, "Passes per frame", &mut self.s.render_passes, 20..=4000);
            ch |= row_u(ui, "Supersampling", &mut self.s.render_ss, 1..=3);
            ch |= row_u(ui, "Motion blur samples", &mut self.s.render_shutter, 1..=24);
            ui.label("Auto cam");
            ch |= ui.checkbox(&mut self.s.render_auto_cam, "fly the camera, as Auto cam does").changed();
            ui.end_row();
            ui.label("Codec");
            let cur = render_out::codec(&self.s.render_codec).label;
            egui::ComboBox::from_id_salt("codec").selected_text(cur).show_ui(ui, |ui| {
                for c in &self.codecs {
                    let cd = render_out::codec(c);
                    if ui.selectable_label(self.s.render_codec == cd.id, cd.label).clicked() {
                        self.s.render_codec = cd.id.into();
                        ch = true;
                    }
                }
            });
            ui.end_row();
            if self.s.render_codec != "png" {
                ch |= row_u(ui, "Quality (CRF, lower = better)", &mut self.s.render_crf, 10..=50);
            }
        });
        if self.codecs.len() == 1 {
            hint(ui, "ffmpeg was not found, so video renders as a PNG sequence.");
        }
        let frames = (self.s.render_seconds * self.s.render_fps as f64).round();
        hint(ui, &format!("{} frames · {} passes each", frames, self.s.render_passes));
        if ui.button(RichText::new("Render video…").strong()).clicked() {
            self.start_render();
        }
        if ch {
            self.save_settings_soon();
        }
    }

    fn start_render(&mut self) {
        let codec = render_out::codec(&self.s.render_codec);
        let base = match self.s.render_source {
            RenderSource::Sheep => library::sanitise(&self.g.name),
            _ => "electric-shepherd".into(),
        };
        let name = format!("{}-{}x{}-{}fps", base, self.s.render_w, self.s.render_h, self.s.render_fps);
        let dlg = rfd::FileDialog::new().set_directory(render_out::default_video_dir());
        let out = if codec.id == "png" {
            dlg.set_title("Folder for the PNG frames").pick_folder().map(|d| d.join(&name))
        } else {
            dlg.set_file_name(format!("{name}.{}", codec.ext)).save_file()
        };
        let Some(out) = out else { return };
        let g = self.view_applied(&self.g);
        match RenderJob::start(self.engine.clone(), &self.s, &self.lib, &self.stream.list, &g, self.look(), out) {
            Ok(j) => {
                self.toast(format!("Rendering {} frames at {}×{}", j.total_frames, j.w, j.h));
                self.job = Some(j);
                self.playing = false;
            }
            Err(e) => self.toast(e),
        }
    }

    fn tab_flock(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        ui.horizontal_wrapped(|ui| {
            if ui.button("Keep current").clicked() {
                self.do_keep();
            }
            if ui.button("Import…").clicked() {
                if let Some(files) = rfd::FileDialog::new().add_filter("Sheep / flock", &["json"]).pick_files() {
                    let mut n = 0;
                    for f in files {
                        match std::fs::read_to_string(&f).map_err(|e| e.to_string()).and_then(|t| self.lib.import_text(&t)) {
                            Ok(ids) => {
                                n += ids.len();
                                self.thumb_queue.extend(ids);
                            }
                            Err(e) => self.toast(format!("{}: {e}", f.display())),
                        }
                    }
                    self.toast(format!("Imported {n} sheep"));
                }
            }
            if ui.button("Export flock…").clicked() {
                let name = format!("flock-{}.flock.json", &rng::iso_now()[..10]);
                if let Some(p) = rfd::FileDialog::new().set_file_name(&name).save_file() {
                    match std::fs::write(&p, self.lib.export_text()) {
                        Ok(()) => self.toast(format!("Saved {}", p.display())),
                        Err(e) => self.toast(e.to_string()),
                    }
                }
            }
        });
        ui.label(format!("{} sheep · stored in {}", self.lib.items.len(), library::data_dir().display()));
        let ids: Vec<(String, String, bool)> = self.lib.items.iter().map(|i| (i.id.clone(), i.name.clone(), i.fav)).collect();
        let w = ((ui.available_width() - 12.0) / 3.0).max(60.0);
        let mut load = None;
        let mut del = None;
        let mut fav = None;
        let mut queue = None;
        egui::Grid::new("flock").spacing([4.0, 6.0]).show(ui, |ui| {
            for (k, (id, name, is_fav)) in ids.iter().enumerate() {
                ui.vertical(|ui| {
                    let size = egui::vec2(w, w * THUMB_H as f32 / THUMB_W as f32);
                    let resp = match self.flock_thumb_tex(ctx, id) {
                        Some(t) => ui.add(egui::Image::new((t.id(), size)).sense(egui::Sense::click())),
                        None => {
                            let (r, resp) = ui.allocate_exact_size(size, egui::Sense::click());
                            ui.painter().rect_filled(r, 2.0, Color32::from_gray(25));
                            resp
                        }
                    };
                    if resp.on_hover_text("Click to load").clicked() {
                        load = Some(id.clone());
                    }
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(name).small());
                        if ui.selectable_label(*is_fav, "fav").clicked() {
                            fav = Some(id.clone());
                        }
                        if ui.small_button("+").on_hover_text("Add to playlist").clicked() {
                            queue = Some(id.clone());
                        }
                        if ui.small_button("x").on_hover_text("Delete").clicked() {
                            del = Some(id.clone());
                        }
                    });
                });
                if k % 3 == 2 {
                    ui.end_row();
                }
            }
        });
        if let Some(id) = load {
            if let Some(g) = self.lib.get(&id).map(|i| i.genome.clone()) {
                self.set_genome(g, false, true);
            }
        }
        if let Some(id) = fav {
            self.lib.toggle_fav(&id);
        }
        if let Some(id) = queue {
            if !self.stream.list.contains(&id) {
                self.stream.list.push(id);
            }
            self.toast("Added to playlist");
        }
        if let Some(id) = del {
            self.lib.remove(&id);
            self.thumb_tex.remove(&id);
            self.stream.list.retain(|x| *x != id);
        }
    }

    /* ---- sound ------------------------------------------------------ */

    fn set_sound(&mut self, on: bool) {
        self.s.sound_on = on;
        if on && self.audio.is_none() {
            match crate::synth::Output::open() {
                Ok(o) => self.audio = Some(o),
                Err(e) => self.toast(format!("No sound: {e}")),
            }
        } else if !on {
            self.audio = None;
        }
    }

    /// Hear the sheep on screen: sample where its parts are, and tell the
    /// synth what each sounds like and what just changed.
    fn listen(&mut self, dt: f64) {
        for h in self.recent_hits.iter_mut() {
            h.0 += dt;
        }
        self.recent_hits.retain(|h| h.0 < 1.5);
        let Some(out) = &self.audio else { return };
        let Some(g) = self.view.genome.clone() else { return };
        let probe = self.view.probe_take();
        self.view.probe_request();
        let clock = if self.stream.active {
            self.stream.current.as_ref().map(|c| (self.stream.phase, stream::loop_len(c, &self.s)))
        } else if self.g.loop_enabled() {
            Some((self.loop_phase, self.g.loop_seconds()))
        } else {
            None
        };
        let (scene, hits) = self.listen.update(
            &crate::sound::Frame {
                g: &g,
                probe: probe.as_deref(),
                orbit_angle: self.view.orbit_angle,
                spin_angle: self.view.spin_angle,
                dt,
                loop_clock: clock,
            },
            &self.s,
        );
        if self.playing {
            out.send(scene, &hits);
        } else {
            // paused: the music fades out and its rhythm stops
            out.send(crate::synth::Scene { volume: 0.0, beat_rate: 0.0, ..scene }, &[]);
        }
        for h in hits.iter().filter(|_| self.playing) {
            self.recent_hits.push((0.0, h.strength, h.sharp, h.up));
        }
        self.heard = Some(scene);
    }

    fn tab_sound(&mut self, ui: &mut Ui) {
        let mut on = self.s.sound_on;
        if ui.checkbox(&mut on, "Sound").changed() {
            self.set_sound(on);
            self.save_settings_soon();
        }
        hint(
            ui,
            "Every part of the sheep is a voice, sounding from where that part is. Orbit or fly through it to move \
             among them. Sudden changes strike, slow ones glide.",
        );
        let mut ch = false;
        grid(ui, "snd", |ui| {
            ch |= row_f(ui, "Volume", &mut self.s.sound_volume, 0.0..=1.0);
            ch |= row_f(ui, "Reverb", &mut self.s.sound_reverb, 0.0..=1.0);
            ch |= row_f(ui, "Reactivity", &mut self.s.sound_react, 0.0..=1.0);
            ch |= row_f(ui, "Drones", &mut self.s.sound_drone, 0.0..=1.5);
            ch |= row_f(ui, "Strings", &mut self.s.sound_pluck, 0.0..=1.5);
            ch |= row_f(ui, "Grains", &mut self.s.sound_grain, 0.0..=1.5);
            ch |= row_f(ui, "Spatial", &mut self.s.sound_spatial, 0.0..=1.5);
        });
        ch |= ui.checkbox(&mut self.s.sound_doppler, "Doppler: pitch bends as you fly past").changed();
        ch |= ui.checkbox(&mut self.s.render_audio, "Put the sound in rendered videos").changed();
        hint(ui, "Reactivity: how small a change still strikes. Headphones give the best sense of where things are.");
        if ch {
            self.save_settings_soon();
        }
        ui.separator();
        // what is sounding
        if let Some(sc) = &self.heard {
            ui.label(RichText::new("Voices").strong());
            egui::Grid::new("voices").striped(true).show(ui, |ui| {
                ui.label("");
                ui.label("note");
                ui.label("plays as");
                ui.label("where");
                ui.end_row();
                for (i, v) in sc.voices.iter().enumerate().filter(|(_, v)| v.on) {
                    ui.label(format!("{}", i + 1));
                    ui.label(format!("{} {:.0} Hz", note_name(v.freq), v.freq));
                    let mut kinds = [(v.drone, "drone"), (v.pluck, "string"), (v.grain, "grains")];
                    kinds.sort_by(|a, b| b.0.total_cmp(&a.0));
                    ui.label(if kinds[1].0 > 0.3 { format!("{} + {}", kinds[0].1, kinds[1].1) } else { kinds[0].1.to_string() });
                    // the direction it is heard from (widened as the synth widens it)
                    let [x, _, z] = v.pos;
                    let az = (x * (1.0 + 2.0 * sc.spatial)).atan2(z).to_degrees();
                    let dir = if az.abs() < 4.0 {
                        "ahead".to_string()
                    } else if az.abs() > 176.0 {
                        "behind".to_string()
                    } else {
                        format!("{:.0} deg {}", az.abs(), if az < 0.0 { "left" } else { "right" })
                    };
                    let d = (v.pos[0] * v.pos[0] + v.pos[1] * v.pos[1] + v.pos[2] * v.pos[2]).sqrt();
                    ui.label(format!("{dir}, {d:.2} away"));
                    ui.end_row();
                }
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label("Changes");
                for (age, st, sh, up) in &self.recent_hits {
                    let a = (1.0 - age / 1.5).clamp(0.0, 1.0) as f32;
                    let c = if *up { Color32::from_rgb(255, 220, 120) } else { Color32::from_rgb(120, 150, 255) };
                    let size = 6.0 + 10.0 * st.min(1.2);
                    let (r, _) = ui.allocate_exact_size(egui::vec2(size, 16.0), egui::Sense::hover());
                    ui.painter().rect_filled(
                        egui::Rect::from_center_size(r.center(), egui::vec2(size * (0.4 + 0.6 * sh), size)),
                        2.0,
                        c.gamma_multiply(a),
                    );
                }
            });
            hint(ui, "Gold: brightened. Blue: darkened. Narrow: gradual. Wide: sudden.");
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        } else if self.s.sound_on && self.audio.is_none() {
            ui.label("No sound device was found.");
        }
    }

    fn tab_quality(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            for q in PRESETS {
                if ui.button(q.label).clicked() {
                    self.apply_quality(q);
                }
            }
        });
        let mut ch = false;
        let mut resize = false;
        grid(ui, "q", |ui| {
            ui.label("Particles");
            let mut side = self.s.points;
            if ui
                .add(Slider::new(&mut side, 64..=2048).custom_formatter(|v, _| format!("{}² = {:.2}M", v, v * v / 1e6)))
                .changed()
            {
                self.s.points = side;
                self.view.set_point_count(side);
                ch = true;
            }
            ui.end_row();
            ch |= row_u(ui, "Passes per frame", &mut self.s.passes, 1..=MAX_PASSES);
            let s1 = row_u(ui, "Supersampling", &mut self.s.ss, 1..=4);
            let s2 = row_f32(ui, "Resolution scale", &mut self.s.res_scale, 0.25..=2.0);
            resize = s1 || s2;
            ch |= resize;
            ch |= row_b(ui, "Auto quality", &mut self.s.auto_quality);
            ch |= row_f32(ui, "Target FPS", &mut self.s.target_fps, 15.0..=240.0);
            ui.label("FPS cap");
            ch |= ui
                .add(Slider::new(&mut self.s.fps_cap, 0..=240).custom_formatter(|v, _| {
                    if v == 0.0 { "off".into() } else { format!("{v}") }
                }))
                .changed();
            ui.end_row();
            if row_b(ui, "Specialised shaders", &mut self.s.specialise) {
                self.engine.lock().unwrap().specialise = self.s.specialise;
                ch = true;
            }
            ch |= row_b(ui, "Overlay (H)", &mut self.s.show_overlay);
        });
        hint(
            ui,
            "Specialised shaders compile a variant of the chaos game for each sheep's exact set of variations, \
             in the background. Until it is ready the generic shader runs.",
        );
        ui.label(format!(
            "Splat path: {}",
            if self.int64 { "64-bit fixed-point atomics (2 per sample)" } else { "float atomics (4 per sample)" }
        ));
        if resize {
            self.canvas_px = (0, 0);
        }
        if ch {
            self.save_settings_soon();
        }
    }

    fn overlay(&self, ui: &Ui, rect: egui::Rect) {
        let p = ui.painter_at(rect);
        let mut y = rect.top() + 10.0;
        let x = rect.left() + 12.0;
        let font = egui::FontId::proportional(13.0);
        let shadow = Color32::from_black_alpha(200);
        let line = |t: String, size: f32, y: &mut f32| {
            let f = egui::FontId::proportional(size);
            p.text(egui::pos2(x + 1.0, *y + 1.0), egui::Align2::LEFT_TOP, &t, f.clone(), shadow);
            p.text(egui::pos2(x, *y), egui::Align2::LEFT_TOP, &t, f, Color32::from_gray(230));
            *y += size + 4.0;
        };
        if self.s.show_overlay {
            let g = &self.g;
            line(g.name.clone(), 20.0, &mut y);
            line(
                format!(
                    "gen {} · seed {} · {} xforms{}{}",
                    g.generation,
                    g.seed,
                    g.xforms.len(),
                    if g.final_.is_some() { " + final" } else { "" },
                    if g.render.symmetry > 1 { format!(" · sym {}", g.render.symmetry) } else { String::new() }
                ),
                13.0,
                &mut y,
            );
            let mut vars: Vec<&str> = vec![];
            for xf in &g.xforms {
                for v in &xf.vars {
                    if v.w != 0.0 && !vars.contains(&v.v.as_str()) {
                        vars.push(&v.v);
                    }
                }
            }
            vars.truncate(6);
            line(vars.join(" · "), 13.0, &mut y);
            if self.stream.active {
                let endless = self.s.stream_source == StreamSource::Endless || self.stream.list.is_empty();
                line(self.stream.status(&self.s, endless), 13.0, &mut y);
            } else if g.loop_enabled() {
                line(
                    format!(
                        "loop {}% · {:.1}s · {} channels",
                        (self.loop_phase * 100.0).round(),
                        g.loop_seconds(),
                        g.loop_.animators.len()
                    ),
                    13.0,
                    &mut y,
                );
            }
            if self.vo.active() {
                line("view adjusted — press F to reset".into(), 13.0, &mut y);
            }
        }
        // readout, bottom right
        let txt = format!(
            "{:.0} fps · {} passes · {:.2} G samples/s · {}×{}{}",
            self.fps_avg,
            self.s.passes,
            self.samples_rate / 1e9,
            self.view.width,
            self.view.height,
            if self.playing { "" } else { " · paused" }
        );
        p.text(rect.right_bottom() + egui::vec2(-9.0, -7.0), egui::Align2::RIGHT_BOTTOM, &txt, font.clone(), shadow);
        p.text(rect.right_bottom() + egui::vec2(-10.0, -8.0), egui::Align2::RIGHT_BOTTOM, &txt, font.clone(), Color32::from_gray(200));
        // toasts, bottom left
        let mut ty = rect.bottom() - 12.0;
        for (t, at) in self.toasts.iter().rev() {
            let a = (1.0 - (at.elapsed().as_secs_f32() - 2.5).max(0.0) / 0.5).clamp(0.0, 1.0);
            let galley = p.layout_no_wrap(t.clone(), font.clone(), Color32::from_white_alpha((235.0 * a) as u8));
            let r = egui::Rect::from_min_size(egui::pos2(rect.left() + 12.0, ty - galley.size().y - 8.0), galley.size() + egui::vec2(16.0, 8.0));
            p.rect_filled(r, 6.0, Color32::from_black_alpha((190.0 * a) as u8));
            p.galley(r.min + egui::vec2(8.0, 4.0), galley, Color32::WHITE);
            ty = r.top() - 6.0;
        }
    }

    fn canvas(&mut self, ui: &mut Ui, dt: f64) {
        let rect = ui.max_rect();
        let ppp = ui.ctx().pixels_per_point();
        let w = (rect.width() * ppp).round().max(16.0) as u32;
        let h = (rect.height() * ppp).round().max(16.0) as u32;
        if self.job.is_none() {
            self.resize_canvas(w, h);
            self.simulate(dt);
            self.listen(dt);
        }
        let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        ui.painter().image(
            self.tex_id,
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        if self.s.show_grid && self.job.is_none() {
            self.draw_grid(ui, rect);
        }
        if self.job.is_some() {
            ui.painter().rect_filled(rect, 0.0, Color32::from_black_alpha(150));
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Rendering — see the Render tab",
                egui::FontId::proportional(18.0),
                Color32::WHITE,
            );
        }
        // view interaction: drag pans, right-drag or shift-drag rotates, wheel zooms
        let mut changed = false;
        let shift = ui.input(|i| i.modifiers.shift);
        if shift && (resp.dragged_by(egui::PointerButton::Primary) || resp.dragged_by(egui::PointerButton::Secondary)) {
            self.vo.rot += resp.drag_delta().x as f64 * 0.006;
            changed = true;
        } else if resp.dragged_by(egui::PointerButton::Secondary) {
            let d = resp.drag_delta();
            self.vo.yaw += d.x as f64 * 0.008;
            self.vo.pitch = (self.vo.pitch + d.y as f64 * 0.008).clamp(-1.55, 1.55);
            changed = true;
        } else if resp.dragged_by(egui::PointerButton::Primary) || resp.dragged_by(egui::PointerButton::Middle) {
            let d = resp.drag_delta() * ppp;
            self.vo.pan_x += d.x as f64;
            self.vo.pan_y += d.y as f64;
            changed = true;
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                let f = (scroll as f64 * 0.0025).exp();
                self.vo.zoom = (self.vo.zoom * f).clamp(0.05, 50.0);
                // keep the zoom centred on the canvas centre; scale the pan too
                self.vo.pan_x *= f;
                self.vo.pan_y *= f;
                changed = true;
            }
        }
        if resp.double_clicked() {
            self.vo = ViewOffset::default();
            changed = true;
        }
        if changed {
            self.cam_moved = true;
            if !self.stream.active && !self.g.loop_enabled() {
                self.touch(true);
            }
        }
        self.overlay(ui, rect);
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let now = Instant::now();
        let dt = now.duration_since(self.last).as_secs_f64().clamp(1e-4, 0.25);
        self.last = now;
        self.fps_avg += (1.0 / dt - self.fps_avg) * 0.06;
        let sc = self.view.sample_count;
        let issued = if self.playing { self.view.n_points() as f64 * self.s.passes as f64 / dt } else { 0.0 };
        self.samples_rate += (issued - self.samples_rate) * 0.1;
        self.last_samples = sc;

        self.keys(&ctx);
        self.fly(&ctx, dt);

        if let Some(job) = &mut self.job {
            let running = job.tick(&self.s, &self.lib, Duration::from_millis(40));
            if !running && !job.message.is_empty() && job.phase != JobPhase::Rendering {
                let msg = std::mem::take(&mut job.message);
                job.message = msg.clone();
                if !self.toasts.iter().any(|(t, _)| *t == msg) {
                    self.toast(msg);
                }
            }
        } else {
            // background work: one item per frame keeps frames smooth
            if !self.score_queue.is_empty() || (self.auto_evolve && self.pop.is_some()) {
                self.score_one(&ctx);
            } else if let Some(id) = self.thumb_queue.pop_front() {
                if let Some(g) = self.lib.get(&id).map(|i| i.genome.clone()) {
                    let th = self.make_thumb(&g);
                    self.lib.set_thumb(&id, th);
                }
            }
        }

        if !self.fullscreen || self.show_panel {
            egui::Panel::top("toolbar").show(ui, |ui| self.toolbar(ui));
        }
        if self.show_panel {
            egui::Panel::left("side").resizable(true).default_size(380.0).min_size(280.0).show(ui, |ui| {
                self.side_panel(ui, &ctx);
            });
        }
        egui::CentralPanel::no_frame().show(ui, |ui| self.canvas(ui, dt));

        if self.job.is_none() {
            self.adapt_quality(dt);
        }
        self.toasts.retain(|(_, at)| at.elapsed() < Duration::from_secs(3));
        if let Some(t) = self.save_at {
            if Instant::now() >= t {
                self.s.save();
                self.save_at = None;
            }
        }
        if self.s.fps_cap == 0 || self.job.is_some() {
            ctx.request_repaint();
        } else {
            ctx.request_repaint_after(Duration::from_secs_f64(1.0 / self.s.fps_cap as f64));
        }
    }

    fn on_exit(&mut self) {
        self.s.save();
        self.lib.save();
    }
}

trait StrongIf {
    fn strong_if(self, b: bool) -> Self;
}
impl StrongIf for RichText {
    fn strong_if(self, b: bool) -> Self {
        if b { self.strong() } else { self }
    }
}

fn note_name(f: f32) -> String {
    const N: [&str; 12] = ["A", "A#", "B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#"];
    let semis = (12.0 * (f.max(1.0) / 55.0).log2()).round() as i32;
    let oct = (semis + 9).div_euclid(12) + 1;
    format!("{}{}", N[semis.rem_euclid(12) as usize], oct)
}

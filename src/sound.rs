//! Listening to the sheep. Every frame this turns the sheep on screen into a
//! `Scene` for the synth: one voice per transform, at the place in 3D where
//! that transform's part of the flame actually is (from the GPU's point
//! probe), heard from the camera. It also watches each part change: a sudden
//! change fires a `Hit`, a slow one only glides.
//!
//! What makes each sheep its own:
//! - each variation has its own timbre and way of playing (drone, plucked,
//!   granular), mixed by the variation weights;
//! - a transform's scale sets its octave (small parts are high), its colour
//!   the scale degree, its rotation a tremolo, its shear a detune;
//! - the sheep's structure picks the scale, its palette the key, and each
//!   transform plays a Euclidean rhythm sized by its weight, locked to the loop.

use crate::genome::{self, Genome, Xform};
use crate::library::Settings;
use crate::synth::{Hit, Scene, VoiceSpec, GRAIN_PTS, MAX_VOICES};
use crate::variations as var;

/* ---------------- the listener --------------------------------------------- */

/// The camera as an ear: where it is and which way it faces.
pub struct Listener {
    right: [f64; 3],
    up: [f64; 3],
    back: [f64; 3],
    eye: [f64; 3],
    /// distance from the eye to the look-at point: listener space is scaled by it
    dist: f64,
}

impl Listener {
    pub fn from_camera(c: &genome::Camera, orbit_angle: f64, spin_angle: f64) -> Listener {
        let m = genome::camera_matrix(c.yaw + orbit_angle, c.pitch);
        let rot = -(c.rotate + spin_angle);
        let (rc, rs) = (rot.cos(), rot.sin());
        let right: [f64; 3] = std::array::from_fn(|k| rc * m[0][k] - rs * m[1][k]);
        let up: [f64; 3] = std::array::from_fn(|k| rs * m[0][k] + rc * m[1][k]);
        let zoom = c.zoom.max(1e-3);
        // with perspective the eye is where the picture says; without it,
        // a little way back
        let dist = if c.persp > 0.02 { 1.0 / (c.persp * zoom) } else { 3.0 / zoom };
        let back = m[2];
        let eye = [c.x + back[0] * dist, c.y + back[1] * dist, c.z + back[2] * dist];
        Listener { right, up, back, eye, dist }
    }

    /// world -> listener space (x right, y up, z ahead; look-at point at 1)
    pub fn hear(&self, p: [f64; 3]) -> [f32; 3] {
        let v = [p[0] - self.eye[0], p[1] - self.eye[1], p[2] - self.eye[2]];
        let d = |a: &[f64; 3]| a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
        let k = 1.0 / self.dist;
        [(d(&self.right) * k) as f32, (d(&self.up) * k) as f32, (-d(&self.back) * k) as f32]
    }
}

/* ---------------- what each variation sounds like -------------------------- */

#[derive(Clone, Copy, Default)]
struct Recipe {
    ratio: f64,
    index: f64,
    inharm: f64,
    noise: f64,
    fold: f64,
    drone: f64,
    pluck: f64,
    grain: f64,
}

impl Recipe {
    fn add(&mut self, o: &Recipe, w: f64) {
        self.ratio += o.ratio * w;
        self.index += o.index * w;
        self.inharm += o.inharm * w;
        self.noise += o.noise * w;
        self.fold += o.fold * w;
        self.drone += o.drone * w;
        self.pluck += o.pluck * w;
        self.grain += o.grain * w;
    }
}

fn hash(s: &str) -> u64 {
    // FNV-1a, then a mix: stable across runs and platforms
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 33)
}

/// A deterministic timbre for a variation, steered by what it does.
fn recipe(name: &str, tags: &str, p: &[f64], pdefs: &[var::Param]) -> Recipe {
    const RATIOS: [f64; 14] = [
        1.0,
        2.0,
        3.0,
        0.5,
        1.5,
        std::f64::consts::SQRT_2,
        std::f64::consts::E,
        std::f64::consts::PI,
        1.25,
        4.0,
        5.0,
        0.75,
        1.3333,
        6.0,
    ];
    let h = hash(name);
    let u = |k: u32| ((h >> (k * 5)) & 0x1f) as f64 / 31.0;
    let mut r = Recipe {
        ratio: RATIOS[(h % RATIOS.len() as u64) as usize],
        index: 0.3 + 3.2 * u(1),
        inharm: if u(2) > 0.6 { (u(3) - 0.6) * 2.0 } else { 0.0 },
        noise: 0.12 * u(4),
        fold: if u(5) > 0.7 { (u(6) - 0.4).max(0.0) } else { 0.0 },
        drone: 0.4 + u(7),
        pluck: u(8) * 0.9,
        grain: u(9) * 0.7,
    };
    if tags.contains("random") || tags.contains("blur") {
        r.noise += 0.45;
        r.grain += 0.9;
        r.drone *= 0.5;
    }
    if tags.contains("3d") {
        r.pluck += 0.7;
        r.inharm += 0.3;
    }
    if name == "linear" {
        // plain linear is the purest tone
        r = Recipe { ratio: 1.0, index: 0.2, drone: 1.2, pluck: 0.15, ..Default::default() };
    }
    if tags.contains("periodic") || name.contains("sin") || name.contains("wave") || name.contains("cos") {
        r.fold += 0.35;
        r.pluck += 0.3;
    }
    // where each parameter sits in its range nudges the sound
    for (k, d) in pdefs.iter().enumerate() {
        let span = (d.max - d.min).abs().max(1e-9);
        let t = ((p.get(k).copied().unwrap_or(d.def) - d.min) / span).clamp(0.0, 1.0) - 0.5;
        match k % 3 {
            0 => r.index *= 1.0 + 0.6 * t,
            1 => r.ratio *= 1.0 + 0.08 * t,
            _ => r.fold = (r.fold + 0.3 * t).max(0.0),
        }
    }
    // articulation: normalise so the three ways of playing share one level
    let s = (r.drone + r.pluck + r.grain).max(1e-6);
    r.drone /= s;
    r.pluck /= s;
    r.grain /= s;
    r
}

fn xform_recipe(x: &Xform) -> Recipe {
    let mut out = Recipe::default();
    let total: f64 = x.vars.iter().map(|v| v.w.abs()).sum::<f64>().max(1e-9);
    for v in &x.vars {
        let Some(d) = var::by_name(&v.v) else { continue };
        out.add(&recipe(d.name, d.tags, &v.p, &d.params), v.w.abs() / total);
    }
    out
}

/* ---------------- scales ----------------------------------------------------- */

fn cents(c: &[f64]) -> Vec<f64> {
    c.iter().map(|x| 2f64.powf(x / 1200.0)).collect()
}

fn scales() -> Vec<Vec<f64>> {
    vec![
        vec![1.0, 9.0 / 8.0, 5.0 / 4.0, 3.0 / 2.0, 5.0 / 3.0],                           // major pentatonic
        vec![1.0, 6.0 / 5.0, 4.0 / 3.0, 3.0 / 2.0, 9.0 / 5.0],                           // minor pentatonic
        vec![1.0, 9.0 / 8.0, 6.0 / 5.0, 4.0 / 3.0, 3.0 / 2.0, 5.0 / 3.0, 16.0 / 9.0],    // dorian
        vec![1.0, 9.0 / 8.0, 5.0 / 4.0, 45.0 / 32.0, 3.0 / 2.0, 5.0 / 3.0, 15.0 / 8.0],  // lydian
        vec![1.0, 16.0 / 15.0, 6.0 / 5.0, 4.0 / 3.0, 3.0 / 2.0, 8.0 / 5.0, 9.0 / 5.0],   // phrygian
        (0..6).map(|k| 2f64.powf(k as f64 / 6.0)).collect(),                           // whole tone
        (8..16).map(|k| k as f64 / 8.0).collect(),                                     // harmonics 8-15
        vec![1.0, 9.0 / 8.0, 6.0 / 5.0, 3.0 / 2.0, 8.0 / 5.0],                           // hirajoshi
        cents(&[0.0, 240.0, 480.0, 720.0, 960.0]),                                     // slendro
        cents(&[0.0, 120.0, 270.0, 540.0, 670.0, 785.0, 950.0]),                       // pelog
        cents(&[0.0, 150.0, 300.0, 500.0, 700.0, 850.0, 1000.0]),                      // neutral thirds
        vec![1.0, 25.0 / 21.0, 9.0 / 7.0, 7.0 / 5.0, 5.0 / 3.0, 9.0 / 5.0, 15.0 / 7.0], // Bohlen-Pierce
    ]
}

/// Bjorklund-style Euclidean rhythm as a bit pattern.
fn euclid(pulses: u32, steps: u32, rotate: u32) -> u32 {
    let mut bits = 0u32;
    if pulses == 0 || steps == 0 {
        return 0;
    }
    for k in 0..steps {
        // a step is on when the running total of pulses/steps ticks over
        if (k * pulses) % steps < pulses {
            bits |= 1 << ((k + rotate) % steps);
        }
    }
    bits
}

/* ---------------- what the probe says about each part ---------------------- */

#[derive(Clone, Default)]
struct PartStats {
    count: usize,
    centroid: [f64; 3],
    spread: f64,
    lum: f64,
    hue_x: f64,
    hue_y: f64,
    sat: f64,
    pts: Vec<[f64; 3]>,
}

fn probe_stats(g: &Genome, probe: &[[f32; 4]]) -> Vec<PartStats> {
    let n = g.xforms.len().min(MAX_VOICES);
    let lut = g.palette.build_lut();
    let mut st = vec![PartStats::default(); n];
    for p in probe {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[3].is_finite()) {
            continue;
        }
        let i = p[3].floor().max(0.0) as usize;
        if i >= n {
            continue;
        }
        let c = (p[3] - p[3].floor()).clamp(0.0, 1.0);
        let rgb = lut[((c * 255.0) as usize).min(255)];
        let s = &mut st[i];
        s.count += 1;
        for k in 0..3 {
            s.centroid[k] += p[k] as f64;
        }
        let (r, gg, b) = (rgb[0] as f64, rgb[1] as f64, rgb[2] as f64);
        s.lum += 0.2126 * r + 0.7152 * gg + 0.0722 * b;
        let hsv = crate::palette::rgb2hsv([r, gg, b]);
        let w = hsv[1] * hsv[2];
        s.hue_x += (hsv[0] * std::f64::consts::TAU).cos() * w;
        s.hue_y += (hsv[0] * std::f64::consts::TAU).sin() * w;
        s.sat += hsv[1];
        if s.pts.len() < GRAIN_PTS {
            s.pts.push([p[0] as f64, p[1] as f64, p[2] as f64]);
        }
    }
    // Centre and size by medians: flames throw a few points far out, and a
    // mean or rms would follow them around from frame to frame.
    let mut coords: Vec<[Vec<f64>; 3]> = (0..n).map(|_| [vec![], vec![], vec![]]).collect();
    for p in probe {
        let i = p[3].floor().max(0.0) as usize;
        if i >= n || !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            continue;
        }
        for k in 0..3 {
            coords[i][k].push(p[k] as f64);
        }
    }
    let median = |v: &mut Vec<f64>| -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        let m = v.len() / 2;
        *v.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1
    };
    for (i, s) in st.iter_mut().enumerate() {
        if s.count == 0 {
            continue;
        }
        let k = 1.0 / s.count as f64;
        for c in 0..3 {
            s.centroid[c] = median(&mut coords[i][c]);
        }
        s.lum *= k * g.xforms[i].opacity;
        s.hue_x *= k;
        s.hue_y *= k;
        s.sat *= k;
        let c = s.centroid;
        let mut d: Vec<f64> = (0..coords[i][0].len())
            .map(|j| ((coords[i][0][j] - c[0]).powi(2) + (coords[i][1][j] - c[1]).powi(2) + (coords[i][2][j] - c[2]).powi(2)).sqrt())
            .collect();
        s.spread = median(&mut d);
    }
    st
}

/* ---------------- the analyser --------------------------------------------- */

const NF: usize = 17;
/// how far back a change is measured
const WINDOW: f64 = 0.6;
const HIST: usize = 64;

/// One part of the sheep, as heard over time.
#[derive(Clone, Copy)]
struct Track {
    live: bool,
    /// measured (probe) features, smoothed: [lum, sat, hue x, hue y, spread]
    meas: [f64; 5],
    age: f64,
    /// recent features, with the time and the speed of change at each
    hist: [([f64; NF], f64, f64); HIST],
    head: usize,
    len: usize,
    armed: bool,
    rate: f64,
    dist: f64,
    doppler: f64,
}

impl Default for Track {
    fn default() -> Self {
        Track {
            live: false,
            meas: [0.0; 5],
            age: 0.0,
            hist: [([0.0; NF], 0.0, 0.0); HIST],
            head: 0,
            len: 0,
            armed: true,
            rate: 0.0,
            dist: 0.0,
            doppler: 1.0,
        }
    }
}

fn fdist(a: &[f64; NF], b: &[f64; NF]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt()
}

impl Track {
    fn push(&mut self, f: [f64; NF], now: f64, dt: f64) {
        let speed = if self.len > 0 { fdist(&f, &self.hist[(self.head + HIST - 1) % HIST].0) / dt } else { 0.0 };
        self.hist[self.head] = (f, now, speed);
        self.head = (self.head + 1) % HIST;
        self.len = (self.len + 1).min(HIST);
    }

    /// How much changed over the window, the change in brightness over it,
    /// and how long the change took (seconds).
    fn change(&self, now: f64) -> (f64, f64, f64) {
        let newest = &self.hist[(self.head + HIST - 1) % HIST];
        let mut oldest = newest;
        let mut peak: f64 = 0.0;
        for k in 0..self.len {
            let h = &self.hist[(self.head + HIST - 1 - k) % HIST];
            if now - h.1 > WINDOW {
                break;
            }
            oldest = h;
            peak = peak.max(h.2);
        }
        let mag = fdist(&newest.0, &oldest.0);
        // a change of size `mag` at a peak speed `peak` took about mag / peak
        let dur = if peak > 1e-9 { mag / peak } else { WINDOW };
        (mag, newest.0[0] - oldest.0[0], dur)
    }
}

pub struct Analyzer {
    stats: Vec<PartStats>,
    tracks: [Track; MAX_VOICES],
    /// the whole sheep: image settings, final transform, view
    whole: Track,
    /// where each voice last was, and how loud, for when it vanishes
    last: [([f32; 3], f64, f32); MAX_VOICES],
    beat: f64,
    motion: f64,
    now: f64,
    root: f64,
}

impl Default for Analyzer {
    fn default() -> Self {
        Analyzer {
            stats: vec![],
            tracks: [Track::default(); MAX_VOICES],
            whole: Track::default(),
            last: [([0.0, 0.0, 1.0], 0.0, 220.0); MAX_VOICES],
            beat: 0.0,
            motion: 0.0,
            now: 0.0,
            root: 0.0,
        }
    }
}

/// Fire a hit when a track's change over the window crosses the threshold.
fn detect(t: &mut Track, now: f64, dt: f64, thresh: f64) -> Option<(f64, f32, f32, bool)> {
    let speed = t.hist[(t.head + HIST - 1) % HIST].2;
    let (mag, dlum, dur) = t.change(now);
    if t.age <= WINDOW + 0.4 {
        return None;
    }
    if t.armed && mag > thresh {
        t.armed = false;
        // Sharpness is how fast it is changing now: a jump within a frame is
        // as sharp as it gets; a morph over a few tenths of a second is in
        // between; anything slower is soft.
        let by_speed = ((speed / (thresh * 1.5)).max(1.0).ln() / 20f64.ln()).clamp(0.0, 1.0);
        let by_dur = (1.0 - (dur - dt) / WINDOW).clamp(0.0, 1.0);
        let sharp = by_speed.min(by_dur);
        let strength = (0.2 + 0.5 * (mag / thresh - 1.0).min(2.6)).clamp(0.15, 1.5);
        return Some((mag, strength as f32, sharp as f32, dlum >= 0.0));
    }
    if !t.armed && mag < thresh * 0.6 {
        t.armed = true;
    }
    None
}

pub struct Frame<'a> {
    pub g: &'a Genome,
    /// a fresh probe, when one arrived this frame
    pub probe: Option<&'a [[f32; 4]]>,
    pub orbit_angle: f64,
    pub spin_angle: f64,
    pub dt: f64,
    /// (phase 0..1, seconds) when a loop is playing
    pub loop_clock: Option<(f64, f64)>,
}

impl Analyzer {
    pub fn update(&mut self, f: &Frame, s: &Settings) -> (Scene, Vec<Hit>) {
        let g = f.g;
        let dt = f.dt.clamp(1e-4, 0.25);
        self.now += dt;
        let now = self.now;
        if let Some(p) = f.probe {
            self.stats = probe_stats(g, p);
        }
        let lis = Listener::from_camera(&g.camera, f.orbit_angle, f.spin_angle);
        let all_scales = scales();

        // the sheep's own key and scale
        let lut = g.palette.build_lut();
        let (mut hx, mut hy) = (0.0, 0.0);
        for c in lut.iter().step_by(8) {
            let hsv = crate::palette::rgb2hsv([c[0] as f64, c[1] as f64, c[2] as f64]);
            hx += (hsv[0] * std::f64::consts::TAU).cos() * hsv[1];
            hy += (hsv[0] * std::f64::consts::TAU).sin() * hsv[1];
        }
        let key_hue = hy.atan2(hx).rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU;
        // The key: a semitone round the colour wheel, in whichever octave is
        // nearest the last key, so a change of key is a step, never a leap
        // (the wheel wraps from red back to red).
        let semis = (key_hue * 12.0).floor();
        let mut root = 55.0 * 2f64.powf(semis / 12.0);
        if self.root > 0.0 {
            let best = [-1.0, 0.0, 1.0]
                .iter()
                .map(|k| root * 2f64.powf(*k))
                .filter(|r| (38.0..170.0).contains(r))
                .min_by(|a, b| (a / self.root).ln().abs().total_cmp(&(b / self.root).ln().abs()));
            root = best.unwrap_or(root);
        }
        self.root = root;
        let mut dom = ("linear", 0.0f64);
        let mut tot = std::collections::HashMap::<&str, f64>::new();
        for x in &g.xforms {
            for v in &x.vars {
                *tot.entry(v.v.as_str()).or_default() += v.w.abs() * x.weight;
            }
        }
        for (k, w) in &tot {
            if *w > dom.1 || (*w == dom.1 && *k < dom.0) {
                dom = (k, *w);
            }
        }
        let sid = hash(dom.0)
            ^ (g.xforms.len() as u64).wrapping_mul(0x9e37_79b9)
            ^ (g.render.symmetry.unsigned_abs() as u64) << 7
            ^ (g.final_.is_some() as u64) << 13;
        let scale = &all_scales[(sid % all_scales.len() as u64) as usize];
        let mut scale_arr = [1.0f32; 12];
        for (i, r) in scale.iter().take(12).enumerate() {
            scale_arr[i] = *r as f32;
        }

        // rhythm: lock to the loop when there is one, at 3-8 steps a second
        let (beat, rate) = match f.loop_clock {
            Some((ph, secs)) if secs > 0.1 => {
                let per = 16.0 * (secs * 5.0 / 16.0).round().max(1.0);
                (ph * per, per / secs)
            }
            _ => {
                let rate = 3.5 + (g.seed % 9) as f64 * 0.5;
                self.beat += rate * dt;
                (self.beat, rate)
            }
        };

        let wsum: f64 = g.xforms.iter().map(|x| x.weight.max(0.0)).sum::<f64>().max(1e-9);
        let total_count: usize = self.stats.iter().map(|s| s.count).sum();
        let react = s.sound_react.clamp(0.0, 1.0);
        // the smallest change (in feature units, over the window) that is a hit
        let thresh = 0.6 * (1.0 - react) + 0.1;
        let mut scene = Scene {
            volume: if s.sound_on { s.sound_volume as f32 } else { 0.0 },
            reverb: s.sound_reverb as f32,
            gain_drone: s.sound_drone as f32,
            gain_pluck: s.sound_pluck as f32,
            gain_grain: s.sound_grain as f32,
            beat,
            beat_rate: rate,
            spatial: s.sound_spatial as f32,
            ..Scene::default()
        };
        let mut hits: Vec<(f64, Hit)> = vec![];
        // how bright the image is made, relative to the default
        let exposure = (g.render.brightness / 3.2).max(1e-3).powf(0.5) * (g.render.contrast.max(0.05)).powf(0.3);
        let mut motion = 0.0;
        let n = g.xforms.len().min(MAX_VOICES);
        for i in 0..MAX_VOICES {
            if i >= n {
                if self.tracks[i].live {
                    self.tracks[i].live = false;
                    // ... and one that vanishes is heard going
                    let (pos, share, freq) = self.last[i];
                    if share > 0.04 {
                        let strength = (0.3 + share * 2.0).min(1.2) as f32;
                        hits.push((thresh * 2.0, Hit { pos, strength, sharp: 1.0, up: false, freq }));
                    }
                }
                continue;
            }
            let x = &g.xforms[i];
            let st = self.stats.get(i).filter(|s| s.count >= 6);
            let a = x.affine;
            let det = (a[0] * a[4] - a[1] * a[3]).abs();
            let size = det.sqrt().clamp(0.02, 2.0);
            let rotation = (a[3] - a[1]).atan2(a[0] + a[4]);
            // shear: how unequal the two singular values are
            let (p2, q2) = (a[0] * a[0] + a[1] * a[1] + a[3] * a[3] + a[4] * a[4], det);
            let disc = ((p2 * p2 * 0.25) - q2 * q2).max(0.0).sqrt();
            let s1 = (p2 * 0.5 + disc).sqrt();
            let s2 = (p2 * 0.5 - disc).max(1e-9).sqrt();
            let shear = (s1 / s2 - 1.0).min(4.0);
            let rec = xform_recipe(x);

            // where it is and what colour
            let (world, lum, hx, hy, sat, spread, share) = match st {
                Some(st) => (
                    st.centroid,
                    st.lum,
                    st.hue_x,
                    st.hue_y,
                    st.sat,
                    st.spread,
                    st.count as f64 / total_count.max(1) as f64,
                ),
                None => {
                    let rgb = lut[((x.color.clamp(0.0, 1.0) * 255.0) as usize).min(255)];
                    let lum = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) as f64 * x.opacity;
                    let hsv = crate::palette::rgb2hsv([rgb[0] as f64, rgb[1] as f64, rgb[2] as f64]);
                    let ang = hsv[0] * std::f64::consts::TAU;
                    (
                        [g.camera.x + a[2] * 0.3, g.camera.y + a[5] * 0.3, g.camera.z + x.z[5] * 0.3],
                        lum,
                        ang.cos() * hsv[1],
                        ang.sin() * hsv[1],
                        hsv[1],
                        0.5,
                        x.weight.max(0.0) / wsum,
                    )
                }
            };
            let pos = lis.hear(world);
            let frame_unit = 1.0 / g.camera.zoom.max(1e-3);
            let spread_f = spread / frame_unit;

            // pitch: small parts are high; colour picks the degree
            let oct = ((-size.log2()) * 0.9).round().clamp(-1.0, 3.0) + 1.0;
            let len = scale.len();
            let deg = ((x.color.clamp(0.0, 0.999) * len as f64 * 2.0).floor()) as usize;
            let freq = root * 2f64.powf(oct + (deg / len) as f64) * scale[deg % len];
            let freq = freq.clamp(40.0, 2400.0);

            let hue = hy.atan2(hx).rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU;
            let amp = (share.sqrt() * 0.5 * x.opacity.max(0.1)).min(0.6);
            let pulses = (1.0 + share * 14.0).round().clamp(1.0, 11.0) as u32;
            let mut v = VoiceSpec {
                on: true,
                amp: amp as f32,
                freq: freq as f32,
                ratio: rec.ratio as f32,
                index: rec.index as f32,
                inharm: rec.inharm as f32,
                noise: rec.noise as f32,
                fold: rec.fold as f32,
                drone: rec.drone as f32,
                pluck: rec.pluck as f32,
                grain: rec.grain as f32,
                bright: (lum * 1.4 * exposure).clamp(0.0, 1.0) as f32,
                hue: hue as f32,
                sat: sat.clamp(0.0, 1.0) as f32,
                trem_rate: (rotation.abs() / std::f64::consts::PI * 7.0) as f32,
                trem_depth: (rotation.abs() / std::f64::consts::PI * 0.45) as f32,
                detune: (shear * 0.004).min(0.02) as f32,
                spread: spread_f.clamp(0.1, 1.5) as f32,
                pos,
                doppler: 1.0,
                pattern: euclid(pulses, 16, (i as u32 * 3 + (hash(&x.vars[0].v) % 16) as u32) % 16),
                steps: 16,
                scale: scale_arr,
                scale_len: len.min(12),
                ..VoiceSpec::default()
            };
            if let Some(st) = st {
                for (k, p) in st.pts.iter().take(GRAIN_PTS).enumerate() {
                    v.pts[k] = lis.hear(*p);
                }
                v.n_pts = st.pts.len().min(GRAIN_PTS);
            }

            // ---- change detection ----
            // measured features are lightly smoothed, and count for less when
            // only a few points of this part were sampled
            let t = &mut self.tracks[i];
            let ang = hue * std::f64::consts::TAU;
            let raw = [lum, sat, ang.cos() * sat, ang.sin() * sat, (spread_f + 0.02).ln()];
            if !t.live {
                t.meas = raw;
            }
            let km = 1.0 - (-dt / 0.06f64).exp();
            for k in 0..5 {
                t.meas[k] += km * (raw[k] - t.meas[k]);
            }
            let conf = st.map_or(0.3, |st| st.count as f64 / (st.count as f64 + 80.0));
            let m = t.meas;
            let feat: [f64; NF] = [
                m[0] * 3.0 * exposure,
                m[1] * conf,
                m[2] * conf,
                m[3] * conf,
                size.ln() * 0.6,
                m[4] * 0.15 * conf,
                rec.ratio.ln() * 0.5,
                rec.index * 0.25,
                rec.noise,
                rec.drone,
                rec.pluck,
                rec.grain,
                // as a direction, so turning past half a turn is no jump
                rotation.sin() * 0.5,
                rotation.cos() * 0.5,
                shear * 0.15,
                share.sqrt() * 1.2,
                (x.z.iter().map(|k| k * k).sum::<f64>()).sqrt() * 1.0,
            ];
            let dist = (pos[0] as f64).hypot(pos[1] as f64).hypot(pos[2] as f64);
            let t = &mut self.tracks[i];
            if !t.live {
                *t = Track { live: true, dist, ..Track::default() };
                // a part that appears all at once (not one fading in during a
                // morph) is heard arriving
                if now > 1.0 && share > 0.04 {
                    let strength = (0.3 + share * 2.0).min(1.2) as f32;
                    hits.push((thresh * 2.0, Hit { pos, strength, sharp: 1.0, up: true, freq: freq as f32 }));
                }
            }
            t.age += dt;
            t.push(feat, now, dt);
            let kf = 1.0 - (-dt / 0.1f64).exp();
            let speed = t.hist[(t.head + HIST - 1) % HIST].2;
            t.rate += kf * (speed - t.rate);
            motion += t.rate * amp;
            // notes slide as slowly as the part is changing; a jump snaps
            let glide = (0.45 / (1.0 + t.rate * 2.0)).clamp(0.015, 0.45) as f32;
            if let Some((mag, strength, sharp, up)) = detect(t, now, dt, thresh) {
                if std::env::var_os("ES_SOUND_DEBUG").is_some() {
                    eprintln!("  voice {i} n={} share={share:.3} mag={mag:.2}", st.map_or(0, |s| s.count));
                }
                hits.push((mag, Hit { pos, strength, sharp, up, freq: freq as f32 }));
            }
            // doppler from how fast this part approaches the listener
            if s.sound_doppler {
                let vel = (dist - t.dist) / dt;
                let target = (1.0 - (vel * 0.12).clamp(-0.2, 0.2)).clamp(0.8, 1.25);
                t.doppler += (1.0 - (-dt / 0.15f64).exp()) * (target - t.doppler);
                v.doppler = t.doppler as f32;
            }
            t.dist = dist;
            v.glide = glide;
            self.last[i] = (pos, share, freq as f32);
            scene.voices[i] = v;
        }
        // the whole sheep: the image settings, the final transform and the view
        {
            let r = &g.render;
            let c = &g.camera;
            let fin = g.final_.as_ref();
            let frec = fin.map(xform_recipe).unwrap_or_default();
            // how much the final transform does: 0 for none or a neutral one
            // (as a morph uses when only one side has a final)
            let fin_amt = fin.map_or(0.0, |f| {
                let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
                let zid = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
                let lin: f64 = f.vars.iter().filter(|v| v.v != "linear").map(|v| v.w.abs()).sum();
                f.affine.iter().zip(id.iter()).map(|(a, b)| (a - b).abs()).sum::<f64>()
                    + f.z.iter().zip(zid.iter()).map(|(a, b)| (a - b).abs()).sum::<f64>()
                    + f.color_speed
                    + lin
            });
            let feat: [f64; NF] = [
                // the eye is quick to see the image change, so the ear is too
                exposure.ln() * 5.0,
                (r.gamma.max(0.1)).ln() * 2.5,
                r.vibrancy * 1.5,
                r.saturation * 1.2,
                (r.hue_shift * std::f64::consts::TAU).sin() * 0.8,
                (r.hue_shift * std::f64::consts::TAU).cos() * 0.8,
                r.glow * 1.5,
                // the final transform: how much it does, and its shape and timbre
                fin_amt.min(4.0) * 0.25,
                fin.map_or(0.0, |f| (f.affine[0] - f.affine[4]) * 0.5 + (f.affine[1] - f.affine[3]) * 0.5),
                if fin.is_some() { frec.ratio.max(1e-3).ln() * 0.5 + frec.index * 0.2 } else { 0.04 },
                frec.noise + frec.fold * 0.5 + fin.map_or(0.0, |f| f.color_speed * 0.6 + f.color * 0.4),
                c.yaw.sin() * 0.3,
                c.yaw.cos() * 0.3,
                c.pitch * 0.3,
                c.persp * 0.6,
                c.dof * 3.0,
                // mid-morph, symmetry cross-fades between two counts
                match (r.symmetry_b, r.symmetry_mix) {
                    (Some(b), Some(m)) => r.symmetry as f64 * (1.0 - m) + b as f64 * m,
                    _ => r.symmetry as f64,
                } * 0.15,
            ];
            let w = &mut self.whole;
            if !w.live {
                *w = Track { live: true, ..Track::default() };
            }
            w.age += dt;
            w.push(feat, now, dt);
            if let Some((mag, strength, sharp, up)) = detect(w, now, dt, thresh) {
                if std::env::var_os("ES_SOUND_DEBUG").is_some() {
                    eprintln!("  whole mag={mag:.2}");
                }
                // heard from the middle of the sheep, an octave above the key
                let pos = lis.hear([c.x, c.y, c.z]);
                hits.push((mag, Hit { pos, strength, sharp, up, freq: (root * 4.0) as f32 }));
            }
        }
        // morphing at a steady pace is heard as a swell, not as hits
        let km = 1.0 - (-dt / 0.5f64).exp();
        self.motion += km * ((motion / (thresh * 2.0)).clamp(0.0, 1.0) - self.motion);
        scene.motion = (self.motion * 0.6) as f32;
        // the strongest few changes only: a whole new sheep is one chord, not a din
        hits.sort_by(|a, b| b.0.total_cmp(&a.0));
        hits.truncate(3);
        (scene, hits.into_iter().map(|h| h.1).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::Synth;

    fn run(an: &mut Analyzer, g: &Genome, secs: f64, s: &Settings) -> Vec<Hit> {
        let mut out = vec![];
        let dt = 1.0 / 60.0;
        for _ in 0..(secs / dt) as usize {
            let f = Frame { g, probe: None, orbit_angle: 0.0, spin_angle: 0.0, dt, loop_clock: None };
            out.extend(an.update(&f, s).1);
        }
        out
    }

    #[test]
    fn euclid_rhythms() {
        assert_eq!(euclid(4, 16, 0).count_ones(), 4);
        assert_eq!(euclid(5, 16, 3).count_ones(), 5);
        assert_eq!(euclid(16, 16, 0), 0xffff);
        assert_eq!(euclid(0, 16, 0), 0);
    }

    #[test]
    fn sudden_change_strikes_slow_change_glides() {
        let s = Settings::default();
        let a = genome::random_genome(5, &Default::default());
        let mut b = a.clone();
        b.render.brightness *= 3.0;

        // sudden: one frame
        let mut an = Analyzer::default();
        run(&mut an, &a, 2.0, &s);
        let hits = run(&mut an, &b, 1.0, &s);
        assert!(!hits.is_empty(), "a sudden brightening should strike");
        assert!(hits[0].up && hits[0].sharp > 0.9, "{:?}", hits[0]);

        // slow: over eight seconds
        let mut an = Analyzer::default();
        run(&mut an, &a, 2.0, &s);
        let dt = 1.0 / 60.0;
        let mut hits = vec![];
        for k in 0..(8.0 / dt) as usize {
            let g = genome::interpolate(&a, &b, k as f64 * dt / 8.0, true);
            let f = Frame { g: &g, probe: None, orbit_angle: 0.0, spin_angle: 0.0, dt, loop_clock: None };
            hits.extend(an.update(&f, &s).1);
        }
        assert!(hits.is_empty(), "a slow brightening should glide, not strike: {hits:?}");
    }

    #[test]
    fn synth_keeps_up() {
        // twelve busy voices must render far faster than real time
        let s = Settings::default();
        let g = genome::random_genome(9, &Default::default());
        let mut an = Analyzer::default();
        let (mut sc, _) = an.update(&Frame { g: &g, probe: None, orbit_angle: 0.0, spin_angle: 0.0, dt: 0.016, loop_clock: None }, &s);
        let first = sc.voices[0];
        for (i, v) in sc.voices.iter_mut().enumerate() {
            *v = first;
            v.freq = 110.0 * (1.0 + i as f32 * 0.3);
            v.drone = 0.5;
            v.pluck = 0.5;
            v.grain = 0.5;
            v.noise = 0.3;
        }
        let mut sy = Synth::new(48000.0);
        sy.set_scene(&sc);
        let mut buf = vec![0.0f32; 1024];
        let t0 = std::time::Instant::now();
        let secs = 5.0;
        for _ in 0..(secs * 48000.0 / 512.0) as usize {
            sy.render(&mut buf);
        }
        let el = t0.elapsed().as_secs_f64();
        assert!(buf.iter().all(|x| x.is_finite()));
        assert!(el < secs * 0.25, "{el:.2}s to render {secs}s of sound");
        eprintln!("synth: {secs}s of 12 voices in {el:.3}s");
    }
}

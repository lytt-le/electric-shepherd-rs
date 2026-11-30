//! The sound engine: one voice per transform, placed where that part of the
//! sheep is, heard from the camera. Runs on the audio thread (or offline for
//! video), driven by a `Scene` the analyser (`sound.rs`) rebuilds every frame
//! and by `Hit`s it fires when part of the sheep changes quickly.
//!
//! Everything here is allocation-free once built, so it is safe to run in a
//! real-time callback.

use std::f32::consts::{PI, TAU};

pub const MAX_VOICES: usize = 12;
/// sampled points per voice that grains are placed at
pub const GRAIN_PTS: usize = 24;
const MAX_GRAINS: usize = 96;
const MAX_HITS: usize = 24;
const KS_LEN: usize = 4096;
const ITD_LEN: usize = 64;

/// What one voice should sound like now. Positions are in listener space:
/// x right, y up, z ahead, scaled so the camera's look-at point is 1 away.
#[derive(Clone, Copy)]
pub struct VoiceSpec {
    pub on: bool,
    pub amp: f32,
    pub freq: f32,
    /// FM: modulator ratio and index; a third, inharmonic partial
    pub ratio: f32,
    pub index: f32,
    pub inharm: f32,
    /// breath noise and wavefolding
    pub noise: f32,
    pub fold: f32,
    /// articulation mix: sustained drone, plucked string, granular cloud
    pub drone: f32,
    pub pluck: f32,
    pub grain: f32,
    /// 0..1: the luminance of this part of the sheep -> filter brightness
    pub bright: f32,
    /// hue picks a vowel (formants), saturation how strongly
    pub hue: f32,
    pub sat: f32,
    pub trem_rate: f32,
    pub trem_depth: f32,
    pub detune: f32,
    /// how widely grains scatter in pitch (octaves)
    pub spread: f32,
    pub pos: [f32; 3],
    pub pts: [[f32; 3]; GRAIN_PTS],
    pub n_pts: usize,
    /// pitch multiplier from the listener moving towards / away
    pub doppler: f32,
    /// Euclidean rhythm for plucks: bit k of `pattern` set = pluck on step k
    pub pattern: u32,
    pub steps: u32,
    /// scale degrees (as frequency ratios) grains pick from
    pub scale: [f32; 12],
    pub scale_len: usize,
    /// seconds a change of pitch takes
    pub glide: f32,
}

impl Default for VoiceSpec {
    fn default() -> Self {
        VoiceSpec {
            on: false,
            amp: 0.0,
            freq: 220.0,
            ratio: 1.0,
            index: 0.5,
            inharm: 0.0,
            noise: 0.0,
            fold: 0.0,
            drone: 1.0,
            pluck: 0.0,
            grain: 0.0,
            bright: 0.5,
            hue: 0.0,
            sat: 0.0,
            trem_rate: 0.0,
            trem_depth: 0.0,
            detune: 0.0,
            spread: 0.5,
            pos: [0.0, 0.0, 1.0],
            pts: [[0.0, 0.0, 1.0]; GRAIN_PTS],
            n_pts: 0,
            doppler: 1.0,
            pattern: 0,
            steps: 16,
            scale: [1.0; 12],
            scale_len: 1,
            glide: 0.05,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Scene {
    pub voices: [VoiceSpec; MAX_VOICES],
    pub volume: f32,
    pub reverb: f32,
    pub gain_drone: f32,
    pub gain_pluck: f32,
    pub gain_grain: f32,
    /// 0..1: how much the sheep is morphing right now (a soft swell)
    pub motion: f32,
    /// rhythm clock: position in steps, and steps per second
    pub beat: f64,
    pub beat_rate: f64,
    /// 0..1 stereo width / how strongly position is heard
    pub spatial: f32,
}

impl Default for Scene {
    fn default() -> Self {
        Scene {
            voices: [VoiceSpec::default(); MAX_VOICES],
            volume: 0.0,
            reverb: 0.3,
            gain_drone: 1.0,
            gain_pluck: 1.0,
            gain_grain: 1.0,
            motion: 0.0,
            beat: 0.0,
            beat_rate: 4.0,
            spatial: 1.0,
        }
    }
}

/// A sudden change in part of the sheep.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub pos: [f32; 3],
    /// 0..~1.5: how big the change was
    pub strength: f32,
    /// 0..1: how fast it happened (attack and brightness of the sound)
    pub sharp: f32,
    /// it got brighter (a struck, ringing sound) or darker (a falling thud)
    pub up: bool,
    pub freq: f32,
}

/* ---------------- small DSP parts ----------------------------------------- */

struct Rng(u32);
impl Rng {
    #[inline]
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }
    #[inline]
    fn bi(&mut self) -> f32 {
        self.next() * 2.0 - 1.0
    }
}

/// State-variable filter (Chamberlin, oversampled-stable form by Simper).
#[derive(Clone, Copy, Default)]
struct Svf {
    ic1: f32,
    ic2: f32,
}
impl Svf {
    /// returns (low, band, high)
    #[inline]
    fn run(&mut self, x: f32, g: f32, k: f32) -> (f32, f32, f32) {
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = x - self.ic2;
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        (v2, v1, x - k * v1 - v2)
    }
}
#[inline]
fn svf_g(fc: f32, sr: f32) -> f32 {
    (PI * (fc / sr).clamp(1e-5, 0.49)).tan()
}

#[derive(Clone, Copy, Default)]
struct OnePole {
    y: f32,
}
impl OnePole {
    #[inline]
    fn lp(&mut self, x: f32, a: f32) -> f32 {
        self.y += a * (x - self.y);
        self.y
    }
}
#[inline]
fn lp_coef(fc: f32, sr: f32) -> f32 {
    1.0 - (-TAU * fc / sr).exp()
}
#[inline]
fn smooth_coef(tau: f32, sr: f32) -> f32 {
    1.0 - (-1.0 / (tau * sr)).exp()
}

/// Where a sound at `pos` lands in the two ears.
#[derive(Clone, Copy)]
struct Place {
    gl: f32,
    gr: f32,
    /// interaural delay (samples) and which ear is far
    itd: f32,
    left_far: bool,
    /// lowpass for the far ear and for sounds behind
    shadow: f32,
    back: f32,
    send: f32,
}

fn place(pos: [f32; 3], spatial: f32) -> Place {
    let [x, y, z] = pos;
    let d = (x * x + y * y + z * z).sqrt().max(1e-4);
    // closer is louder; never infinitely so
    let g = (1.0 / d.max(0.22)).min(4.5);
    // The whole sheep spans a narrow angle from the camera, so widen what
    // is heard: at spatial = 1, things sit three times further to the side.
    let az = (x * (1.0 + 2.0 * spatial)).atan2(z);
    let side = az.sin() * spatial.min(1.0);
    // equal-power pan
    let a = (side + 1.0) * PI * 0.25;
    let (gl, gr) = (a.cos(), a.sin());
    let behind = (-(az.cos())).max(0.0) * spatial.min(1.0);
    let _ = y;
    Place {
        gl: gl * g * std::f32::consts::SQRT_2,
        gr: gr * g * std::f32::consts::SQRT_2,
        itd: side.abs() * 0.00066,
        left_far: side > 0.0,
        shadow: side.abs(),
        back: behind,
        send: 0.12 + 0.25 * (d / 3.0).min(1.0),
    }
}

/* ---------------- voices ---------------------------------------------------- */

struct Voice {
    // smoothed parameters
    amp: f32,
    freq: f32,
    index: f32,
    bright: f32,
    drone: f32,
    pluck: f32,
    grain: f32,
    noise: f32,
    fold: f32,
    pos: [f32; 3],
    doppler: f32,
    k_glide: f32,
    // oscillators
    ph_c: f32,
    ph_m: f32,
    ph_d: f32,
    ph_i: f32,
    ph_t: f32,
    ph_s: f32,
    filt: Svf,
    breath: Svf,
    f1: Svf,
    f2: Svf,
    // plucked string
    ks: Box<[f32; KS_LEN]>,
    ks_w: usize,
    ks_prev: f32,
    ks_energy: f32,
    // ears
    itd_l: [f32; ITD_LEN],
    itd_r: [f32; ITD_LEN],
    itd_w: usize,
    sh_l: OnePole,
    sh_r: OnePole,
    back: OnePole,
    place: Place,
}

impl Voice {
    fn new() -> Voice {
        Voice {
            amp: 0.0,
            freq: 220.0,
            index: 0.0,
            bright: 0.5,
            drone: 0.0,
            pluck: 0.0,
            grain: 0.0,
            noise: 0.0,
            fold: 0.0,
            pos: [0.0, 0.0, 1.0],
            doppler: 1.0,
            k_glide: 0.001,
            ph_c: 0.0,
            ph_m: 0.0,
            ph_d: 0.0,
            ph_i: 0.0,
            ph_t: 0.0,
            ph_s: 0.0,
            filt: Svf::default(),
            breath: Svf::default(),
            f1: Svf::default(),
            f2: Svf::default(),
            ks: Box::new([0.0; KS_LEN]),
            ks_w: 0,
            ks_prev: 0.0,
            ks_energy: 0.0,
            itd_l: [0.0; ITD_LEN],
            itd_r: [0.0; ITD_LEN],
            itd_w: 0,
            sh_l: OnePole::default(),
            sh_r: OnePole::default(),
            back: OnePole::default(),
            place: place([0.0, 0.0, 1.0], 1.0),
        }
    }

    fn pluck_now(&mut self, rng: &mut Rng, sr: f32, bright: f32, amp: f32) {
        let len = ((sr / self.freq.max(20.0)) as usize).clamp(2, KS_LEN - 2);
        // a burst of noise, darker for dull parts of the sheep
        let mut lp = 0.0f32;
        let a = 0.08 + 0.9 * bright * bright;
        for k in 0..len {
            lp += a * (rng.bi() - lp);
            let i = (self.ks_w + KS_LEN - len + k) % KS_LEN;
            self.ks[i] += lp * amp;
        }
        self.ks_energy = 1.0;
    }
}

/* ---------------- grains and hits ------------------------------------------- */

#[derive(Clone, Copy, Default)]
struct Grain {
    live: bool,
    t: f32,
    dur: f32,
    ph: f32,
    ph_m: f32,
    freq: f32,
    ratio: f32,
    index: f32,
    amp: f32,
    gl: f32,
    gr: f32,
    send: f32,
    lp: OnePole,
    lpa: f32,
}

#[derive(Clone, Copy, Default)]
struct HitVoice {
    live: bool,
    up: bool,
    t: f32,
    atk: f32,
    dec: f32,
    freq: f32,
    ph: f32,
    ph_m: f32,
    ph_2: f32,
    index: f32,
    amp: f32,
    click: f32,
    gl: f32,
    gr: f32,
    send: f32,
    nlp: OnePole,
}

/* ---------------- reverb: an 8-line feedback delay network ------------------ */

struct Reverb {
    lines: Vec<Vec<f32>>,
    pos: [usize; 8],
    gain: [f32; 8],
    damp: [OnePole; 8],
    damp_a: f32,
}

impl Reverb {
    fn new(sr: f32) -> Reverb {
        const LENS: [usize; 8] = [1117, 1307, 1499, 1693, 1873, 2083, 2287, 2503];
        let scale = sr / 48000.0 * 1.6;
        let t60 = 3.2;
        let mut lines = Vec::new();
        let mut gain = [0.0; 8];
        for (i, l) in LENS.iter().enumerate() {
            let n = ((*l as f32) * scale) as usize;
            gain[i] = 10f32.powf(-3.0 * n as f32 / (sr * t60));
            lines.push(vec![0.0; n.max(8)]);
        }
        Reverb { lines, pos: [0; 8], gain, damp: [OnePole::default(); 8], damp_a: lp_coef(5200.0, sr) }
    }

    #[inline]
    fn run(&mut self, inl: f32, inr: f32) -> (f32, f32) {
        let mut o = [0.0f32; 8];
        for i in 0..8 {
            o[i] = self.lines[i][self.pos[i]];
        }
        // Hadamard mix (orthogonal: energy-preserving), by butterflies
        let mut h = o;
        let mut span = 1;
        while span < 8 {
            for i in (0..8).step_by(span * 2) {
                for j in i..i + span {
                    let (a, b) = (h[j], h[j + span]);
                    h[j] = a + b;
                    h[j + span] = a - b;
                }
            }
            span *= 2;
        }
        let norm = 1.0 / (8.0f32).sqrt();
        for i in 0..8 {
            let inp = if i % 2 == 0 { inl } else { inr };
            let fb = self.damp[i].lp(h[i] * norm * self.gain[i], self.damp_a);
            let n = self.lines[i].len();
            self.lines[i][self.pos[i]] = fb + inp * 0.35;
            self.pos[i] = (self.pos[i] + 1) % n;
        }
        (o[0] + o[2] + o[4] + o[6], o[1] + o[3] + o[5] + o[7])
    }
}

/* ---------------- the synth ------------------------------------------------- */

pub struct Synth {
    sr: f32,
    pub scene: Scene,
    voices: Vec<Voice>,
    grains: [Grain; MAX_GRAINS],
    hits: [HitVoice; MAX_HITS],
    rng: Rng,
    reverb: Reverb,
    beat: f64,
    last_step: i64,
    motion: f32,
    volume: f32,
    reverb_mix: f32,
    lim_env: f32,
    dc_l: (f32, f32),
    dc_r: (f32, f32),
    k_fast: f32,
    k_slow: f32,
}

impl Synth {
    pub fn new(sr: f32) -> Synth {
        Synth {
            sr,
            scene: Scene::default(),
            voices: (0..MAX_VOICES).map(|_| Voice::new()).collect(),
            grains: [Grain::default(); MAX_GRAINS],
            hits: [HitVoice::default(); MAX_HITS],
            rng: Rng(0x9e37_79b9),
            reverb: Reverb::new(sr),
            beat: 0.0,
            last_step: -1,
            motion: 0.0,
            volume: 0.0,
            reverb_mix: 0.3,
            lim_env: 0.0,
            dc_l: (0.0, 0.0),
            dc_r: (0.0, 0.0),
            // a fast change in the sheep stays fast here: ~8 ms
            k_fast: smooth_coef(0.008, sr),
            k_slow: smooth_coef(0.35, sr),
        }
    }

    pub fn set_scene(&mut self, s: &Scene) {
        // keep the clock continuous: jump only if far off
        let diff = s.beat - self.beat;
        if diff.abs() > 0.5 {
            self.beat = s.beat;
            self.last_step = self.beat.floor() as i64;
        } else {
            // nudge towards the picture's clock
            self.beat += diff * 0.1;
        }
        self.scene = *s;
    }

    pub fn hit(&mut self, h: &Hit) {
        let Some(slot) = self.hits.iter_mut().find(|v| !v.live) else { return };
        let sh = h.sharp.clamp(0.0, 1.0);
        let p = place(h.pos, self.scene.spatial);
        // a sharp change strikes in a millisecond; a gentler one swells in
        let atk = 0.0008 + (1.0 - sh).powi(2) * 0.09;
        let dec = if h.up { 0.25 + (1.0 - sh) * 1.1 } else { 0.18 + (1.0 - sh) * 0.5 };
        *slot = HitVoice {
            live: true,
            up: h.up,
            t: 0.0,
            atk,
            dec,
            freq: if h.up { h.freq * if sh > 0.6 { 4.0 } else { 2.0 } } else { h.freq * 1.5 },
            ph: 0.0,
            ph_m: 0.0,
            ph_2: 0.0,
            index: 1.5 + 6.0 * sh,
            amp: (h.strength.clamp(0.0, 1.5) * 0.55).min(0.8),
            click: sh * sh,
            gl: p.gl,
            gr: p.gr,
            send: p.send + 0.15,
            nlp: OnePole::default(),
        };
    }

    fn spawn_grain(&mut self, vi: usize) {
        let spec = &self.scene.voices[vi];
        let v = &self.voices[vi];
        let Some(slot) = self.grains.iter().position(|g| !g.live) else { return };
        let r = &mut self.rng;
        // a random point of this part of the sheep
        let pos = if spec.n_pts > 0 { spec.pts[(r.next() * spec.n_pts as f32) as usize % spec.n_pts] } else { v.pos };
        let p = place(pos, self.scene.spatial);
        let deg = spec.scale[(r.next() * spec.scale_len.max(1) as f32) as usize % spec.scale_len.max(1)];
        let oct = ((r.bi() * spec.spread * 1.5).round()).clamp(-1.0, 3.0);
        let freq = (v.freq * v.doppler * deg * 2f32.powf(oct)).clamp(40.0, 9000.0);
        let dur = 0.018 + (1.0 - v.bright) * 0.09 + r.next() * 0.04;
        self.grains[slot] = Grain {
            live: true,
            t: 0.0,
            dur,
            ph: r.next(),
            ph_m: 0.0,
            freq,
            ratio: spec.ratio,
            index: v.index * 0.6,
            amp: 0.22 * v.amp.sqrt(),
            gl: p.gl,
            gr: p.gr,
            send: p.send,
            lp: OnePole::default(),
            lpa: lp_coef(600.0 + 9000.0 * v.bright * v.bright, self.sr),
        };
    }

    /// Fill `out` (interleaved stereo) with the next samples.
    pub fn render(&mut self, out: &mut [f32]) {
        let sr = self.sr;
        let inv_sr = 1.0 / sr;
        let frames = out.len() / 2;
        // control-rate work, once per block
        let sc = self.scene;
        for (vi, v) in self.voices.iter_mut().enumerate() {
            let s = &sc.voices[vi];
            v.place = place(v.pos, sc.spatial);
            v.k_glide = smooth_coef(s.glide.max(0.005), self.sr);
            if s.on {
                // grains and filter follow position and brightness per block
            } else {
                v.ks_energy *= 0.5;
            }
        }
        let k_fast = self.k_fast;
        let k_slow = self.k_slow;
        for f in 0..frames {
            // rhythm clock
            self.beat += sc.beat_rate * inv_sr as f64;
            let step = self.beat.floor() as i64;
            if step != self.last_step {
                self.last_step = step;
                for vi in 0..MAX_VOICES {
                    let s = sc.voices[vi];
                    if !s.on || s.pluck * sc.gain_pluck < 0.04 || s.steps == 0 {
                        continue;
                    }
                    let k = step.rem_euclid(s.steps as i64) as u32;
                    if s.pattern >> k & 1 == 1 {
                        let v = &mut self.voices[vi];
                        let amp = 0.35 + 0.65 * s.pluck;
                        let b = v.bright;
                        v.pluck_now(&mut self.rng, sr, b, amp);
                    }
                }
            }
            self.motion += k_slow * (sc.motion - self.motion);
            self.volume += k_slow * (sc.volume - self.volume);
            self.reverb_mix += k_slow * (sc.reverb - self.reverb_mix);

            let mut l = 0.0f32;
            let mut r = 0.0f32;
            let mut send = 0.0f32;
            for vi in 0..MAX_VOICES {
                let s = &sc.voices[vi];
                let v = &mut self.voices[vi];
                let on = if s.on { 1.0 } else { 0.0 };
                v.amp += k_fast * (s.amp * on - v.amp);
                if v.amp < 1e-5 && !s.on && v.ks_energy < 1e-4 {
                    continue;
                }
                v.freq += v.k_glide * (s.freq - v.freq);
                v.index += k_fast * (s.index - v.index);
                v.bright += k_fast * (s.bright - v.bright);
                v.drone += k_fast * (s.drone * sc.gain_drone - v.drone);
                v.pluck += k_fast * (s.pluck * sc.gain_pluck - v.pluck);
                v.grain += k_fast * (s.grain * sc.gain_grain - v.grain);
                v.noise += k_fast * (s.noise - v.noise);
                v.fold += k_fast * (s.fold - v.fold);
                v.doppler += k_slow * (s.doppler - v.doppler);
                for k in 0..3 {
                    v.pos[k] += k_fast * (s.pos[k] - v.pos[k]);
                }
                let fq = v.freq * v.doppler;
                // tremolo from the transform's rotation
                v.ph_t = (v.ph_t + s.trem_rate * inv_sr).fract();
                let trem = 1.0 - s.trem_depth * (0.5 + 0.5 * (TAU * v.ph_t).sin());

                // drone: two-operator FM with a detuned twin and an inharmonic partial
                let mut x = 0.0;
                if v.drone > 1e-3 {
                    v.ph_c = (v.ph_c + fq * inv_sr).fract();
                    v.ph_d = (v.ph_d + fq * (1.0 + s.detune) * inv_sr).fract();
                    v.ph_m = (v.ph_m + fq * s.ratio * inv_sr).fract();
                    v.ph_i = (v.ph_i + fq * (2.76 + s.inharm) * inv_sr).fract();
                    let idx = v.index * (0.35 + 0.9 * v.bright);
                    let m = (TAU * v.ph_m).sin() * idx;
                    let mut d = 0.5 * ((TAU * v.ph_c + m).sin() + (TAU * v.ph_d + m * 0.8).sin());
                    d += s.inharm * 0.4 * (TAU * v.ph_i).sin();
                    if v.fold > 0.01 {
                        d = (d * (1.0 + v.fold * 4.0)).sin();
                    }
                    x += d * v.drone;
                }
                // breath
                if v.noise > 1e-3 {
                    let g = svf_g((fq * 3.0).min(12000.0), sr);
                    let (_, bp, _) = v.breath.run(self.rng.bi(), g, 0.7);
                    x += bp * v.noise * 1.6 * (0.3 + v.drone);
                }
                // plucked string
                if v.ks_energy > 1e-4 {
                    let len = (sr / fq.max(20.0)).clamp(2.0, (KS_LEN - 2) as f32);
                    let rp = v.ks_w as f32 + KS_LEN as f32 - len;
                    let i0 = rp.floor() as usize;
                    let fr = rp - rp.floor();
                    let a = v.ks[i0 % KS_LEN];
                    let b = v.ks[(i0 + 1) % KS_LEN];
                    let y = a + (b - a) * fr;
                    // brighter parts ring longer and brighter
                    let damp = 0.985 + 0.0135 * v.bright;
                    let nv = damp * (0.5 * (y + v.ks_prev));
                    v.ks_prev = y;
                    v.ks[v.ks_w] = nv;
                    v.ks_w = (v.ks_w + 1) % KS_LEN;
                    v.ks_energy = v.ks_energy * 0.99995 + y.abs() * 0.00005 * 400.0;
                    x += y * v.pluck.max(0.05) * 0.9;
                }
                // a soft shimmer an octave up while the sheep morphs
                if self.motion > 1e-3 {
                    v.ph_s = (v.ph_s + fq * 2.003 * inv_sr).fract();
                    x += (TAU * v.ph_s).sin() * self.motion * 0.35;
                }
                // colour: brightness opens the filter, hue picks a vowel
                let fc = (fq * (1.2 + 36.0 * v.bright.powf(1.6))).clamp(90.0, 15000.0);
                let (lo, _, _) = v.filt.run(x, svf_g(fc, sr), 1.6 - s.sat * 1.1);
                let (f1, f2) = vowel(s.hue);
                let (_, b1, _) = v.f1.run(lo, svf_g(f1, sr), 0.35);
                let (_, b2, _) = v.f2.run(lo, svf_g(f2, sr), 0.4);
                let voc = s.sat * 0.6;
                let y = (lo * (1.0 - voc) + (b1 + b2 * 0.7) * voc * 1.4) * v.amp * trem;

                // grains
                if v.grain > 1e-3 && s.on {
                    let rate = v.grain * (3.0 + 40.0 * v.amp);
                    if self.rng.next() < rate * inv_sr {
                        self.spawn_grain(vi);
                    }
                }
                let v = &mut self.voices[vi];

                // into the ears: level, far-ear delay and shadow, behind = duller
                let p = v.place;
                let yb = v.back.lp(y, lp_coef(18000.0 - 14000.0 * p.back, sr));
                v.itd_l[v.itd_w] = yb;
                v.itd_r[v.itd_w] = yb;
                let dly = ((p.itd * sr) as usize).min(ITD_LEN - 1);
                let far = v.itd_l[(v.itd_w + ITD_LEN - dly) % ITD_LEN];
                v.itd_w = (v.itd_w + 1) % ITD_LEN;
                let sh_a = lp_coef(20000.0 - 17000.0 * p.shadow, sr);
                let (yl, yr) = if p.left_far {
                    (v.sh_l.lp(far, sh_a), yb)
                } else {
                    (yb, v.sh_r.lp(far, sh_a))
                };
                l += yl * p.gl;
                r += yr * p.gr;
                send += y * p.send;
            }

            // grains
            for g in self.grains.iter_mut() {
                if !g.live {
                    continue;
                }
                g.t += inv_sr;
                if g.t >= g.dur {
                    g.live = false;
                    continue;
                }
                let w = (PI * g.t / g.dur).sin();
                g.ph = (g.ph + g.freq * inv_sr).fract();
                g.ph_m = (g.ph_m + g.freq * g.ratio * inv_sr).fract();
                let x = (TAU * g.ph + g.index * w * (TAU * g.ph_m).sin()).sin() * w * w * g.amp;
                let x = g.lp.lp(x, g.lpa);
                l += x * g.gl;
                r += x * g.gr;
                send += x * g.send;
            }

            // hits: struck and ringing when something brightens, a falling
            // thud when it darkens
            for h in self.hits.iter_mut() {
                if !h.live {
                    continue;
                }
                h.t += inv_sr;
                let env = if h.t < h.atk { h.t / h.atk } else { (-(h.t - h.atk) / h.dec).exp() };
                if h.t > h.atk + h.dec * 7.0 {
                    h.live = false;
                    continue;
                }
                let x = if h.up {
                    h.ph = (h.ph + h.freq * inv_sr).fract();
                    h.ph_m = (h.ph_m + h.freq * 3.53 * inv_sr).fract();
                    h.ph_2 = (h.ph_2 + h.freq * 2.01 * inv_sr).fract();
                    let idx = h.index * (-(h.t) / (h.dec * 0.35)).exp();
                    let bell = (TAU * h.ph + idx * (TAU * h.ph_m).sin()).sin() + 0.4 * (TAU * h.ph_2).sin();
                    let click = if h.t < 0.006 { self.rng.bi() * h.click * (1.0 - h.t / 0.006) } else { 0.0 };
                    bell * env + click
                } else {
                    // pitch falls an octave and a half
                    let f = h.freq * (0.35 + 0.65 * (-(h.t) / (h.dec * 0.5)).exp());
                    h.ph = (h.ph + f * inv_sr).fract();
                    let body = (TAU * h.ph).sin();
                    let n = h.nlp.lp(self.rng.bi(), lp_coef(300.0 + 2500.0 * h.click, sr));
                    (body + n * 1.5) * env
                };
                let x = x * h.amp;
                l += x * h.gl;
                r += x * h.gr;
                send += x * h.send;
            }

            let (rl, rr) = self.reverb.run(send * 0.5, send * 0.5);
            let mut ol = (l + rl * self.reverb_mix * 1.4) * self.volume;
            let mut or = (r + rr * self.reverb_mix * 1.4) * self.volume;
            // DC block
            let yl = ol - self.dc_l.0 + 0.9995 * self.dc_l.1;
            self.dc_l = (ol, yl);
            let yr = or - self.dc_r.0 + 0.9995 * self.dc_r.1;
            self.dc_r = (or, yr);
            ol = yl;
            or = yr;
            // limiter, then a soft clip for anything left
            let pk = ol.abs().max(or.abs());
            self.lim_env = if pk > self.lim_env { pk } else { self.lim_env * 0.99985 };
            let gr = if self.lim_env > 0.8 { 0.8 / self.lim_env } else { 1.0 };
            out[2 * f] = (ol * gr).tanh();
            out[2 * f + 1] = (or * gr).tanh();
        }
    }
}

/// First two formants of a vowel picked round the colour wheel: a e i o u.
fn vowel(hue: f32) -> (f32, f32) {
    const V: [(f32, f32); 5] = [(730.0, 1090.0), (530.0, 1840.0), (270.0, 2290.0), (570.0, 840.0), (300.0, 870.0)];
    let h = hue.rem_euclid(1.0) * 5.0;
    let i = h.floor() as usize % 5;
    let j = (i + 1) % 5;
    let t = h - h.floor();
    (V[i].0 + (V[j].0 - V[i].0) * t, V[i].1 + (V[j].1 - V[i].1) * t)
}

/* ---------------- live output ---------------------------------------------- */

use std::sync::{Arc, Mutex};

/// What the UI thread hands the audio thread.
#[derive(Default)]
pub struct Shared {
    pub scene: Option<Scene>,
    pub hits: Vec<Hit>,
}

/// The sound card. Dropping it stops the sound.
pub struct Output {
    _stream: cpal::Stream,
    pub shared: Arc<Mutex<Shared>>,
}

impl Output {
    pub fn open() -> Result<Output, String> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        let host = cpal::default_host();
        let dev = host.default_output_device().ok_or("no sound output device")?;
        let cfg = dev.default_output_config().map_err(|e| e.to_string())?;
        let sr = cfg.sample_rate();
        let channels = cfg.channels() as usize;
        let config = cpal::StreamConfig { channels: cfg.channels(), sample_rate: sr, buffer_size: cpal::BufferSize::Default };
        let shared = Arc::new(Mutex::new(Shared::default()));
        let sh = shared.clone();
        let mut synth = Synth::new(sr as f32);
        let mut scratch: Vec<f32> = vec![0.0; 8192];
        let stream = dev
            .build_output_stream::<f32, _, _>(
                config,
                move |data: &mut [f32], _| {
                    // never block the audio thread: take what is there
                    if let Ok(mut s) = sh.try_lock() {
                        if let Some(sc) = s.scene.take() {
                            synth.set_scene(&sc);
                        }
                        for h in s.hits.drain(..) {
                            synth.hit(&h);
                        }
                    }
                    let frames = data.len() / channels.max(1);
                    let mut done = 0;
                    while done < frames {
                        let n = (frames - done).min(scratch.len() / 2);
                        synth.render(&mut scratch[..n * 2]);
                        for i in 0..n {
                            let (a, b) = (scratch[2 * i], scratch[2 * i + 1]);
                            let o = &mut data[(done + i) * channels..(done + i + 1) * channels];
                            match channels {
                                1 => o[0] = 0.5 * (a + b),
                                _ => {
                                    o[0] = a;
                                    o[1] = b;
                                    for c in o.iter_mut().skip(2) {
                                        *c = 0.0;
                                    }
                                }
                            }
                        }
                        done += n;
                    }
                },
                |e| eprintln!("electric-shepherd: sound: {e}"),
                None,
            )
            .map_err(|e| e.to_string())?;
        stream.play().map_err(|e| e.to_string())?;
        Ok(Output { _stream: stream, shared })
    }

    pub fn send(&self, scene: Scene, hits: &[Hit]) {
        if let Ok(mut s) = self.shared.lock() {
            s.scene = Some(scene);
            s.hits.extend_from_slice(hits);
            // if the audio thread stalls, don't let hits pile up
            let n = s.hits.len();
            if n > 32 {
                s.hits.drain(..n - 32);
            }
        }
    }
}

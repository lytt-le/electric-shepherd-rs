//! The "sheep": a fully serialisable flame description, its seeded
//! generation, GPU packing, interpolation and the loop.

use crate::json::*;
use crate::palette::Palette;
use crate::rng::{self, Rng};
use crate::variations as var;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::f64::consts::PI;

pub const MAX_XFORMS: usize = 12;
pub const MAX_VARS: usize = 8;
/// Stamped into every exported .sheep.json and checked on load. The app was
/// renamed, but this identifies data, so it keeps the old spelling.
pub const FORMAT: &str = "electric-sheep-local";
pub const VERSION: u32 = 1;
const TAU: f64 = PI * 2.0;

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct VarEntry {
    pub v: String,
    pub w: f64,
    pub p: [f64; 6],
}

impl VarEntry {
    pub fn linear(w: f64) -> Self {
        VarEntry { v: "linear".into(), w, p: [0.0; 6] }
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Xform {
    pub weight: f64,
    pub color: f64,
    pub color_speed: f64,
    pub opacity: f64,
    pub affine: [f64; 6],
    pub post: [f64; 6],
    pub use_post: bool,
    pub vars: Vec<VarEntry>,
    /// outgoing multipliers, None = all 1
    pub xaos: Option<Vec<f64>>,
    /// The depth half of the 3D affine, `[xz, yz, zx, zy, zz, zt]`:
    ///   x' = a·x + b·y + xz·z + c
    ///   y' = d·x + e·y + yz·z + f
    ///   z' = zx·x + zy·y + zz·z + zt
    /// All zero is a flat sheep: every point lies in the z = 0 plane.
    pub z: [f64; 6],
}

pub const IDENTITY: [f64; 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];

impl Default for Xform {
    fn default() -> Self {
        Xform {
            weight: 1.0,
            color: 0.0,
            color_speed: 0.5,
            opacity: 1.0,
            affine: IDENTITY,
            post: IDENTITY,
            use_post: false,
            vars: vec![VarEntry::linear(1.0)],
            xaos: None,
            z: [0.0; 6],
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Camera {
    pub x: f64,
    pub y: f64,
    pub zoom: f64,
    /// roll: rotation in the image plane
    pub rotate: f64,
    /// roll speed, radians per second
    pub spin: f64,
    /// depth of the point the camera looks at
    pub z: f64,
    /// orbit about the vertical axis through the centre
    pub yaw: f64,
    /// tilt above / below
    pub pitch: f64,
    /// perspective strength (0 = orthographic)
    pub persp: f64,
    /// depth-of-field blur per unit of distance from the focal plane
    pub dof: f64,
    /// focal plane, as depth relative to the centre (+ = nearer)
    pub focus: f64,
    /// orbit speed, radians per second
    pub orbit: f64,
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            x: 0.0,
            y: 0.0,
            zoom: 0.45,
            rotate: 0.0,
            spin: 0.0,
            z: 0.0,
            yaw: 0.0,
            pitch: 0.0,
            persp: 0.0,
            dof: 0.0,
            focus: 0.0,
            orbit: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Render {
    pub brightness: f64,
    pub gamma: f64,
    pub gamma_threshold: f64,
    pub vibrancy: f64,
    pub highlight_power: f64,
    pub contrast: f64,
    pub saturation: f64,
    pub hue_shift: f64,
    pub glow: f64,
    pub glow_radius: f64,
    pub glow_threshold: f64,
    pub vignette: f64,
    pub grain: f64,
    pub background: [f64; 3],
    pub symmetry: i32,
    pub symmetry_mirror: bool,
    pub de: bool,
    pub de_radius: f64,
    pub de_alpha: f64,
    pub denoise: f64,
    pub denoise_strength: f64,
    pub jitter: f64,
    /// transient cross-fade fields, present only on a genome mid-morph
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symmetry_b: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symmetry_mix: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symmetry_mirror_mix: Option<f64>,
}

impl Default for Render {
    fn default() -> Self {
        Render {
            brightness: 3.2,
            gamma: 4.0,
            gamma_threshold: 0.02,
            vibrancy: 1.0,
            highlight_power: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            hue_shift: 0.0,
            glow: 0.25,
            glow_radius: 2.0,
            glow_threshold: 0.55,
            vignette: 0.25,
            grain: 0.0,
            background: [0.0, 0.0, 0.0],
            symmetry: 1,
            symmetry_mirror: false,
            de: true,
            de_radius: 1.6,
            de_alpha: 0.45,
            denoise: 0.0,
            denoise_strength: 0.5,
            jitter: 1.0,
            symmetry_b: None,
            symmetry_mix: None,
            symmetry_mirror_mix: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Animator {
    pub t: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub s: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub q: Option<usize>,
    pub k: i32,
    pub a: f64,
    pub p: f64,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Loop {
    pub enabled: bool,
    pub seconds: f64,
    pub animators: Vec<Animator>,
}

impl Default for Loop {
    fn default() -> Self {
        Loop { enabled: false, seconds: 12.0, animators: vec![] }
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Genome {
    pub format: String,
    pub version: u32,
    pub id: String,
    pub name: String,
    pub seed: u32,
    pub generation: u32,
    pub parents: Vec<String>,
    pub created: String,
    pub note: String,
    pub xforms: Vec<Xform>,
    #[serde(rename = "final")]
    pub final_: Option<Xform>,
    pub palette: Palette,
    pub camera: Camera,
    pub render: Render,
    #[serde(rename = "loop")]
    pub loop_: Loop,
}

/* ---------------- construction ---------------------------------------- */

pub fn new_genome(seed: u32) -> Genome {
    Genome {
        format: FORMAT.into(),
        version: VERSION,
        id: rng::new_id(seed),
        name: rng::name_from_seed(seed),
        seed,
        generation: 0,
        parents: vec![],
        created: rng::iso_now(),
        note: String::new(),
        xforms: vec![
            Xform { color: 0.0, affine: [0.5, 0.0, 0.25, 0.0, 0.5, 0.25], ..Default::default() },
            Xform { color: 0.5, affine: [0.5, 0.0, -0.25, 0.0, 0.5, 0.25], ..Default::default() },
            Xform { color: 1.0, affine: [0.5, 0.0, 0.0, 0.0, 0.5, -0.35], ..Default::default() },
        ],
        final_: None,
        palette: Palette::default_for(seed),
        camera: Camera::default(),
        render: Render::default(),
        loop_: Loop::default(),
    }
}

pub fn random_affine(rnd: &mut Rng, tame: bool) -> [f64; 6] {
    // build from rotation / scale / shear / translate so it stays contractive
    let ang = rnd.range(0.0, TAU);
    let sx = rnd.range(if tame { 0.35 } else { 0.15 }, if tame { 0.95 } else { 1.25 });
    let sy = if tame { sx * rnd.range(0.7, 1.3) } else { rnd.range(0.15, 1.25) };
    let shear = rnd.gauss() * if tame { 0.15 } else { 0.45 };
    let tx = rnd.gauss() * if tame { 0.55 } else { 0.9 };
    let ty = rnd.gauss() * if tame { 0.55 } else { 0.9 };
    let (ca, sa) = (ang.cos(), ang.sin());
    let a = ca * sx;
    let d = sa * sx;
    let b = -sa * sy + ca * shear;
    let e = ca * sy + sa * shear;
    [a, b, tx, d, e, ty]
}

pub fn random_variation_set(rnd: &mut Rng, max_vars: usize) -> Vec<VarEntry> {
    let pool = var::TAME;
    let mut n = 1 + if rnd.next() < 0.55 { 0 } else { 1 } + if rnd.next() < 0.22 { 1 } else { 0 };
    n = n.min(if max_vars == 0 { 3 } else { max_vars });
    let mut chosen: Vec<VarEntry> = Vec::new();
    for _ in 0..n {
        let name = pool[rnd.int(pool.len())];
        if chosen.iter().any(|c| c.v == name) {
            continue;
        }
        let def = var::by_name(name).unwrap();
        let mut p = var::defaults(def.id);
        // jitter parameters a little so sheep differ
        for (k, pd) in def.params.iter().enumerate() {
            let span = pd.max - pd.min;
            p[k] = (pd.def + rnd.gauss() * span * 0.12).clamp(pd.min, pd.max);
        }
        chosen.push(VarEntry { v: name.into(), w: 0.0, p });
    }
    // weights: one dominant, others small
    let mut total = 0.0;
    let mut ws = Vec::with_capacity(chosen.len());
    for j in 0..chosen.len() {
        let w = if j == 0 { rnd.range(0.6, 1.15) } else { rnd.range(0.08, 0.5) * rnd.sign() };
        ws.push(w);
        total += f64::abs(w);
    }
    for (c, w) in chosen.iter_mut().zip(ws) {
        c.w = w / total.max(0.001);
    }
    chosen
}

#[derive(Clone, Debug)]
pub struct GenOpts {
    pub num_xforms: usize,
    pub max_vars: usize,
    pub tame: bool,
    pub final_chance: f64,
    /// give the sheep depth: 3D transforms, 3D variations, a 3D camera
    pub depth: bool,
}

impl Default for GenOpts {
    fn default() -> Self {
        GenOpts { num_xforms: 0, max_vars: 3, tame: true, final_chance: 0.35, depth: true }
    }
}

pub fn random_genome(seed: u32, opts: &GenOpts) -> Genome {
    let mut rnd = Rng::new(seed);
    let mut g = new_genome(seed);
    let tame = opts.tame;
    let n = if opts.num_xforms > 0 { opts.num_xforms } else { 2 + rnd.int(4) };
    let n = n.clamp(2, MAX_XFORMS);
    let max_vars = if opts.max_vars == 0 { 3 } else { opts.max_vars };
    g.xforms.clear();
    for i in 0..n {
        let weight = rnd.range(0.25, 1.0);
        let color = if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 };
        let color_speed = rnd.range(0.3, 0.9);
        let opacity = if rnd.next() < 0.12 { rnd.range(0.15, 0.85) } else { 1.0 };
        let affine = random_affine(&mut rnd, tame);
        let use_post = rnd.next() < 0.3;
        let vars = random_variation_set(&mut rnd, max_vars);
        let mut xf = Xform { weight, color, color_speed, opacity, affine, use_post, vars, ..Default::default() };
        if xf.use_post {
            xf.post = random_affine(&mut rnd, true);
        }
        g.xforms.push(xf);
    }
    if rnd.next() < opts.final_chance {
        let affine = random_affine(&mut rnd, true);
        let vars = random_variation_set(&mut rnd, 2);
        g.final_ = Some(Xform { weight: 1.0, color: 0.0, color_speed: 0.0, opacity: 1.0, affine, vars, ..Default::default() });
    }
    g.palette = Palette::random(&mut rnd);
    g.palette.bake();
    g.camera = Camera::default();
    g.render = Render::default();
    g.render.symmetry = if rnd.next() < 0.18 { 2 + rnd.int(5) as i32 } else { 1 };
    g.render.symmetry_mirror = g.render.symmetry > 1 && rnd.next() < 0.4;
    g.render.gamma = rnd.range(3.0, 4.6);
    g.render.brightness = rnd.range(2.4, 4.2);
    g.render.vibrancy = rnd.range(0.6, 1.0);
    g.render.glow = rnd.range(0.0, 0.45);
    g.loop_ = random_loop(&mut rnd, &g);
    if opts.depth {
        // A separate stream, so the planar part of a seed's sheep is
        // unchanged by whether it is given depth.
        let mut r3 = Rng::new(seed ^ 0x3d5e_ed3d);
        make_3d(&mut g, &mut r3);
    }
    g.name = rng::name_from_seed(seed);
    g
}

/* ---------------- depth ------------------------------------------------- */

/// Rotate the 3x4 map [m | t] by a rotation about the x or y axis.
fn tilt3(m: &mut [[f64; 3]; 3], t: &mut [f64; 3], axis: usize, ang: f64) {
    let (c, s) = (ang.cos(), ang.sin());
    // rows mixed: about x mixes rows 1,2; about y mixes rows 0,2
    let (i, j) = if axis == 0 { (1, 2) } else { (0, 2) };
    let (ri, rj) = (m[i], m[j]);
    for k in 0..3 {
        m[i][k] = c * ri[k] - s * rj[k];
        m[j][k] = s * ri[k] + c * rj[k];
    }
    let (ti, tj) = (t[i], t[j]);
    t[i] = c * ti - s * tj;
    t[j] = s * ti + c * tj;
}

/// Give a planar transform a depth row and, often, a tilt out of the plane.
/// A tilt is a rotation, so the map stays exactly as contractive as it was.
pub fn extrude(xf: &mut Xform, rnd: &mut Rng) {
    let a = xf.affine;
    let zz = rnd.range(0.25, 0.8) * rnd.sign();
    let mut m = [[a[0], a[1], 0.0], [a[3], a[4], 0.0], [rnd.gauss() * 0.15, rnd.gauss() * 0.15, zz]];
    let mut t = [a[2], a[5], rnd.gauss() * 0.65];
    if rnd.next() < 0.75 {
        let axis = rnd.int(2);
        let ang = rnd.gauss() * 0.7;
        tilt3(&mut m, &mut t, axis, ang);
    }
    xf.affine = [m[0][0], m[0][1], t[0], m[1][0], m[1][1], t[1]];
    xf.z = [m[0][2], m[1][2], m[2][0], m[2][1], m[2][2], t[2]];
}

pub fn random_3d_var(rnd: &mut Rng, z_only: bool) -> VarEntry {
    let pool = if z_only { var::Z_ONLY } else { var::SOLID_3D };
    let name = pool[rnd.int(pool.len())];
    let def = var::by_name(name).unwrap();
    let mut p = var::defaults(def.id);
    for (k, pd) in def.params.iter().enumerate() {
        let span = pd.max - pd.min;
        p[k] = (pd.def + rnd.gauss() * span * 0.12).clamp(pd.min, pd.max);
    }
    VarEntry { v: name.into(), w: 1.0, p }
}

/// Mix a 3D variation into a transform's set.
pub fn add_3d_var(xf: &mut Xform, rnd: &mut Rng) {
    let u = rnd.next();
    if u < 0.3 && !xf.vars.is_empty() {
        // replace the lead variation outright
        let w = xf.vars[0].w;
        xf.vars[0] = random_3d_var(rnd, false);
        xf.vars[0].w = w;
    } else if xf.vars.len() < MAX_VARS {
        let w3 = rnd.range(0.15, 0.5);
        for v in xf.vars.iter_mut() {
            v.w *= 1.0 - w3;
        }
        let mut v = random_3d_var(rnd, false);
        v.w = w3;
        xf.vars.push(v);
    }
}

/// Does the viewpoint go round the sheep (so every side must fit)?
pub fn orbits(g: &Genome) -> bool {
    g.camera.orbit.abs() > 1e-6 || (g.loop_enabled() && g.loop_.animators.iter().any(|a| a.t == "camorbit"))
}

pub fn is_3d(g: &Genome) -> bool {
    g.xforms.iter().chain(g.final_.iter()).any(|x| x.z.iter().any(|&k| k != 0.0))
        || g.xforms.iter().any(|x| x.vars.iter().any(|v| var::by_name(&v.v).is_some_and(|d| d.three_d)))
}

/// Turn a planar sheep into a 3D one: depth on every transform, some 3D
/// variations, and a camera looking at it from somewhere interesting.
pub fn make_3d(g: &mut Genome, rnd: &mut Rng) {
    for xf in g.xforms.iter_mut() {
        extrude(xf, rnd);
        if rnd.next() < 0.55 {
            add_3d_var(xf, rnd);
        }
        if rnd.next() < 0.2 && xf.vars.len() < MAX_VARS {
            let mut v = random_3d_var(rnd, true);
            v.w = rnd.range(0.1, 0.4) * rnd.sign();
            xf.vars.push(v);
        }
    }
    if let Some(f) = g.final_.as_mut() {
        if rnd.next() < 0.5 {
            extrude(f, rnd);
            // a final transform must not flatten the sheep
            f.z[4] = f.z[4].abs().max(0.6);
        } else {
            f.z = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        }
    }
    let c = &mut g.camera;
    c.yaw = rnd.gauss() * 0.5;
    c.pitch = rnd.range(-0.55, 0.3);
    c.persp = rnd.range(0.12, 0.4);
    c.dof = if rnd.next() < 0.25 { rnd.range(0.01, 0.05) } else { 0.0 };
    c.focus = 0.0;
    let l = &mut g.loop_;
    if rnd.next() < 0.45 {
        // an orbit is the most 3D motion there is: often make it the lead
        let orbit = anim("camorbit", None, if rnd.next() < 0.8 { 1 } else { -1 }, 1.0, 0.0);
        if !l.animators.is_empty() && l.animators[0].t == "camspin" {
            l.animators[0] = orbit;
        } else {
            l.animators.push(orbit);
        }
    }
    if rnd.next() < 0.3 {
        l.animators.push(anim("tilt", None, 1, rnd.range(0.1, 0.3), rnd.next()));
    }
    if c.dof > 0.0 && rnd.next() < 0.5 {
        l.animators.push(anim("focus", None, 1, rnd.range(0.2, 0.6), rnd.next()));
    }
    if !g.xforms.is_empty() && rnd.next() < 0.35 {
        let x = rnd.int(g.xforms.len()) as i32;
        l.animators.push(anim("zshift", Some(x), 1, rnd.range(0.1, 0.35), rnd.next()));
    }
}

/// Give `g` the held camera's view (roll, orbit, tilt, perspective, depth
/// of field and their speeds). Framing (centre and zoom) stays the sheep's.
pub fn hold_camera(g: &mut Genome, c: &Camera) {
    let d = &mut g.camera;
    d.rotate = c.rotate;
    d.spin = c.spin;
    d.yaw = c.yaw;
    d.pitch = c.pitch;
    d.persp = c.persp;
    d.dof = c.dof;
    d.focus = c.focus;
    d.orbit = c.orbit;
}

/// The camera's world-to-camera rotation (rows): yaw about the vertical
/// axis, then pitch about the horizontal.
pub fn camera_matrix(yaw: f64, pitch: f64) -> [[f64; 3]; 3] {
    let (cy, sy) = (yaw.cos(), yaw.sin());
    let (cp, sp) = (pitch.cos(), pitch.sin());
    [[cy, 0.0, sy], [sp * sy, cp, -sp * cy], [-cp * sy, sp, cp * cy]]
}

/* ---------------- validation / normalisation -------------------------- */

impl Genome {
    pub fn normalize(&mut self) {
        self.format = FORMAT.into();
        self.version = VERSION;
        if self.xforms.is_empty() {
            self.xforms.push(Xform::default());
        }
        self.xforms.truncate(MAX_XFORMS);
        let r = &mut self.render;
        r.symmetry = r.symmetry.clamp(1, 32);
        if let Some(b) = r.symmetry_b.as_mut() {
            *b = (*b).clamp(1, 32);
        }
        if let Some(m) = r.symmetry_mix.as_mut() {
            *m = m.clamp(0.0, 1.0);
        }
        if let Some(m) = r.symmetry_mirror_mix.as_mut() {
            *m = m.clamp(0.0, 1.0);
        }
        let n = self.xforms.len();
        for x in self.xforms.iter_mut() {
            normalize_xform(x);
            if let Some(xa) = x.xaos.as_mut() {
                if xa.len() != n {
                    xa.resize(n, 1.0);
                }
            }
        }
        if let Some(f) = self.final_.as_mut() {
            normalize_xform(f);
            // a final transform with no depth row would flatten the sheep
            if f.z.iter().all(|&k| k == 0.0) {
                f.z[4] = 1.0;
            }
        }
        normalize_loop(self);
        let tw: f64 = self.xforms.iter().map(|x| x.weight).sum();
        if tw <= 0.0 {
            self.xforms[0].weight = 1.0;
        }
    }

    pub fn normalized(mut self) -> Self {
        self.normalize();
        self
    }

    /// A genome taken from the middle of a morph carries cross-fade fields
    /// that describe a moment rather than a sheep. Resolve them to whichever
    /// side of the fade had been reached.
    pub fn settle(&mut self) {
        let r = &mut self.render;
        if let Some(mix) = r.symmetry_mix.take() {
            if let Some(b) = r.symmetry_b {
                if mix >= 0.5 {
                    r.symmetry = b;
                }
            }
        }
        r.symmetry_b = None;
        if let Some(mm) = r.symmetry_mirror_mix.take() {
            r.symmetry_mirror = mm >= 0.5;
        }
    }

    pub fn settled(mut self) -> Self {
        self.settle();
        self
    }

    pub fn loop_enabled(&self) -> bool {
        self.loop_.enabled && !self.loop_.animators.is_empty()
    }

    pub fn loop_seconds(&self) -> f64 {
        if !self.loop_enabled() {
            return 0.0;
        }
        self.loop_.seconds.max(0.5)
    }

    /* -------- JSON -------- */

    pub fn to_json(&self, pretty: bool) -> String {
        let mut copy = self.clone();
        copy.palette.bake();
        if pretty {
            serde_json::to_string_pretty(&copy).unwrap_or_default()
        } else {
            serde_json::to_string(&copy).unwrap_or_default()
        }
    }

    pub fn from_json(v: &Value) -> Option<Genome> {
        if !v.is_object() {
            return None;
        }
        let seed = u32_or(v.get("seed"), 1);
        let xforms: Vec<Xform> = v
            .get("xforms")
            .and_then(|x| x.as_array())
            .map(|a| a.iter().filter(|x| x.is_object()).map(xform_from_json).collect())
            .unwrap_or_default();
        let final_ = v.get("final").filter(|f| f.is_object()).map(xform_from_json);
        let cam = v.get("camera");
        let dc = Camera::default();
        let camera = Camera {
            x: num(cam.and_then(|c| c.get("x")), dc.x),
            y: num(cam.and_then(|c| c.get("y")), dc.y),
            zoom: num(cam.and_then(|c| c.get("zoom")), dc.zoom),
            rotate: num(cam.and_then(|c| c.get("rotate")), dc.rotate),
            spin: num(cam.and_then(|c| c.get("spin")), dc.spin),
            z: num(cam.and_then(|c| c.get("z")), dc.z),
            yaw: num(cam.and_then(|c| c.get("yaw")), dc.yaw),
            pitch: num(cam.and_then(|c| c.get("pitch")), dc.pitch),
            persp: num(cam.and_then(|c| c.get("persp")), dc.persp),
            dof: num(cam.and_then(|c| c.get("dof")), dc.dof),
            focus: num(cam.and_then(|c| c.get("focus")), dc.focus),
            orbit: num(cam.and_then(|c| c.get("orbit")), dc.orbit),
        };
        let render = render_from_json(v.get("render"));
        let loop_ = loop_from_json(v.get("loop"));
        let mut g = Genome {
            format: FORMAT.into(),
            version: VERSION,
            id: str_or(v.get("id"), &rng::new_id(seed)),
            name: str_or(v.get("name"), &rng::name_from_seed(seed)),
            seed,
            generation: u32_or(v.get("generation"), 0),
            parents: v
                .get("parents")
                .and_then(|p| p.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                .unwrap_or_default(),
            created: str_or(v.get("created"), &rng::iso_now()),
            note: str_or(v.get("note"), ""),
            xforms,
            final_,
            palette: Palette::from_json(v.get("palette").unwrap_or(&Value::Null), seed),
            camera,
            render,
            loop_,
        };
        g.normalize();
        Some(g)
    }

    pub fn parse(txt: &str) -> Result<Vec<Genome>, String> {
        let v: Value = serde_json::from_str(txt).map_err(|e| e.to_string())?;
        let list: Vec<&Value> = if let Some(a) = v.as_array() {
            a.iter().collect()
        } else if let Some(a) = v.get("sheep").and_then(|s| s.as_array()) {
            a.iter().collect()
        } else {
            vec![&v]
        };
        let out: Vec<Genome> = list.into_iter().filter_map(Genome::from_json).collect();
        if out.is_empty() {
            Err("no sheep found in that JSON".into())
        } else {
            Ok(out)
        }
    }

    /// Dedupe key: structure, palette, camera, symmetry and loop.
    pub fn fingerprint(&self) -> String {
        #[derive(Serialize)]
        struct Fp<'a> {
            x: &'a [Xform],
            f: &'a Option<Xform>,
            p: Value,
            c: &'a Camera,
            sym: i32,
            l: Value,
        }
        let p = match &self.palette.stops {
            Some(s) => serde_json::to_value(s).unwrap_or(Value::Null),
            None => serde_json::to_value(&self.palette.preset).unwrap_or(Value::Null),
        };
        let l = serde_json::json!({
            "e": self.loop_.enabled,
            "s": self.loop_.seconds,
            "a": self.loop_.animators.iter().map(|a| serde_json::json!([a.t, a.x, a.s, a.q, a.k, a.a, a.p])).collect::<Vec<_>>(),
        });
        let fp = Fp { x: &self.xforms, f: &self.final_, p, c: &self.camera, sym: self.render.symmetry, l };
        let s = serde_json::to_string(&fp).unwrap_or_default();
        rng::to_base36(rng::hash_string(&s) as u64)
    }
}

fn normalize_xform(x: &mut Xform) {
    x.weight = finite_or(x.weight, 0.0).clamp(0.0, 100.0);
    x.color = finite_or(x.color, 0.0).clamp(0.0, 1.0);
    x.color_speed = finite_or(x.color_speed, 0.5).clamp(0.0, 1.0);
    x.opacity = finite_or(x.opacity, 1.0).clamp(0.0, 1.0);
    if x.vars.is_empty() {
        x.vars.push(VarEntry::linear(1.0));
    }
    x.vars.truncate(MAX_VARS);
    for k in x.z.iter_mut() {
        *k = finite_or(*k, 0.0);
    }
    for vv in x.vars.iter_mut() {
        if var::by_name(&vv.v).is_none() {
            vv.v = "linear".into();
        }
        vv.w = finite_or(vv.w, 0.0);
    }
}

fn finite_or(x: f64, d: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        d
    }
}

fn xform_from_json(v: &Value) -> Xform {
    let vars = v
        .get("vars")
        .and_then(|a| a.as_array())
        .map(|a| {
            a.iter()
                .map(|e| {
                    let mut p = [0.0; 6];
                    if let Some(pa) = e.get("p").and_then(|p| p.as_array()) {
                        for (i, x) in pa.iter().take(6).enumerate() {
                            p[i] = num(Some(x), 0.0);
                        }
                    }
                    VarEntry { v: str_or(e.get("v"), "linear"), w: num(e.get("w"), 0.0), p }
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    Xform {
        weight: num(v.get("weight"), 0.0),
        color: num(v.get("color"), 0.0),
        color_speed: num(v.get("colorSpeed"), 0.5),
        opacity: num(v.get("opacity"), 1.0),
        affine: arr6(v.get("affine")).unwrap_or(IDENTITY),
        post: arr6(v.get("post")).unwrap_or(IDENTITY),
        use_post: bool_or(v.get("usePost"), false),
        vars,
        xaos: v.get("xaos").and_then(|a| a.as_array()).map(|a| a.iter().map(|x| num(Some(x), 1.0)).collect()),
        z: arr6(v.get("z")).unwrap_or([0.0; 6]),
    }
}

pub fn render_from_json(v: Option<&Value>) -> Render {
    let d = Render::default();
    let Some(v) = v.filter(|v| v.is_object()) else { return d };
    let g = |k: &str, def: f64| num(v.get(k), def);
    let bg = v.get("background").and_then(|b| b.as_array());
    Render {
        brightness: g("brightness", d.brightness),
        gamma: g("gamma", d.gamma),
        gamma_threshold: g("gammaThreshold", d.gamma_threshold),
        vibrancy: g("vibrancy", d.vibrancy),
        highlight_power: g("highlightPower", d.highlight_power),
        contrast: g("contrast", d.contrast),
        saturation: g("saturation", d.saturation),
        hue_shift: g("hueShift", d.hue_shift),
        glow: g("glow", d.glow),
        glow_radius: g("glowRadius", d.glow_radius),
        glow_threshold: g("glowThreshold", d.glow_threshold),
        vignette: g("vignette", d.vignette),
        grain: g("grain", d.grain),
        background: match bg {
            Some(b) if b.len() >= 3 => [num(b.first(), 0.0), num(b.get(1), 0.0), num(b.get(2), 0.0)],
            _ => d.background,
        },
        symmetry: {
            let s = g("symmetry", 1.0);
            if s == 0.0 {
                1
            } else {
                s.round() as i32
            }
        },
        symmetry_mirror: bool_or(v.get("symmetryMirror"), false),
        de: bool_or(v.get("de"), d.de),
        de_radius: g("deRadius", d.de_radius),
        de_alpha: g("deAlpha", d.de_alpha),
        denoise: g("denoise", d.denoise),
        denoise_strength: g("denoiseStrength", d.denoise_strength),
        jitter: g("jitter", d.jitter),
        symmetry_b: v.get("symmetryB").filter(|x| !x.is_null()).map(|x| num(Some(x), 1.0).round() as i32),
        symmetry_mix: v.get("symmetryMix").filter(|x| !x.is_null()).map(|x| num(Some(x), 0.0)),
        symmetry_mirror_mix: v.get("symmetryMirrorMix").filter(|x| !x.is_null()).map(|x| num(Some(x), 0.0)),
    }
}

fn loop_from_json(v: Option<&Value>) -> Loop {
    let Some(v) = v.filter(|v| v.is_object()) else { return Loop::default() };
    let animators = v
        .get("animators")
        .and_then(|a| a.as_array())
        .map(|a| {
            a.iter()
                .filter(|x| x.is_object())
                .map(|an| Animator {
                    t: str_or(an.get("t"), ""),
                    x: an.get("x").filter(|x| !x.is_null()).map(|x| num(Some(x), 0.0) as i32),
                    s: an.get("s").filter(|x| !x.is_null()).map(|x| num(Some(x), 0.0).max(0.0) as usize),
                    q: an.get("q").filter(|x| !x.is_null()).map(|x| num(Some(x), 0.0).max(0.0) as usize),
                    k: num(an.get("k"), 1.0).round() as i32,
                    a: num(an.get("a"), 0.0),
                    p: num(an.get("p"), 0.0),
                })
                .collect()
        })
        .unwrap_or_default();
    Loop { enabled: bool_or(v.get("enabled"), false), seconds: num(v.get("seconds"), 12.0), animators }
}

/* ---------------- packing for the GPU ---------------------------------- */

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuXform {
    /// a b c d
    pub a0: [f32; 4],
    /// e f colorIndex colorSpeed
    pub a1: [f32; 4],
    /// pa pb pc pd
    pub p0: [f32; 4],
    /// pe pf opacity usePost
    pub p1: [f32; 4],
    /// nvars weight zz zt
    pub meta: [f32; 4],
    /// xz yz zx zy
    pub z0: [f32; 4],
    /// per variation: [id, w, p0, p1], [p2, p3, p4, p5]
    pub vars: [[f32; 4]; 16],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuGenome {
    pub xf: [GpuXform; MAX_XFORMS + 1],
    /// 12x12 cumulative selection table, row = previous xform
    pub xaos: [[f32; 4]; 36],
    pub palette: [[f32; 4]; 256],
}

pub struct Packed {
    pub gpu: Box<GpuGenome>,
    pub num_xforms: usize,
    pub has_final: bool,
}

fn pack_xform(x: &Xform) -> GpuXform {
    let a = x.affine;
    let p = x.post;
    let nv = x.vars.len().min(MAX_VARS);
    let mut out = GpuXform {
        a0: [a[0] as f32, a[1] as f32, a[2] as f32, a[3] as f32],
        a1: [a[4] as f32, a[5] as f32, x.color as f32, x.color_speed as f32],
        p0: [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32],
        p1: [p[4] as f32, p[5] as f32, x.opacity as f32, if x.use_post { 1.0 } else { 0.0 }],
        meta: [nv as f32, x.weight as f32, x.z[4] as f32, x.z[5] as f32],
        z0: [x.z[0] as f32, x.z[1] as f32, x.z[2] as f32, x.z[3] as f32],
        vars: [[0.0; 4]; 16],
    };
    for (k, vv) in x.vars.iter().take(nv).enumerate() {
        let id = var::id_of(&vv.v) as f32;
        out.vars[k * 2] = [id, vv.w as f32, vv.p[0] as f32, vv.p[1] as f32];
        out.vars[k * 2 + 1] = [vv.p[2] as f32, vv.p[3] as f32, vv.p[4] as f32, vv.p[5] as f32];
    }
    out
}

pub fn pack(g: &Genome) -> Packed {
    let mut gpu: Box<GpuGenome> = bytemuck::zeroed_box();
    let n = g.xforms.len().min(MAX_XFORMS);
    for i in 0..n {
        gpu.xf[i] = pack_xform(&g.xforms[i]);
    }
    if let Some(f) = &g.final_ {
        gpu.xf[MAX_XFORMS] = pack_xform(f);
    }
    let mut xa = [1.0f32; MAX_XFORMS * MAX_XFORMS];
    for row in 0..MAX_XFORMS {
        let src = &g.xforms[row.min(n - 1)];
        let mut w = [0.0f64; MAX_XFORMS];
        let mut sum = 0.0;
        for col in 0..n {
            let mult = src.xaos.as_ref().and_then(|x| x.get(col)).map_or(1.0, |m| m.max(0.0));
            w[col] = g.xforms[col].weight.max(0.0) * mult;
            sum += w[col];
        }
        if sum <= 0.0 {
            for wc in w.iter_mut().take(n) {
                *wc = 1.0;
            }
            sum = n as f64;
        }
        let mut acc = 0.0;
        for col in 0..MAX_XFORMS {
            if col < n {
                acc += w[col] / sum;
                xa[row * MAX_XFORMS + col] = acc.min(1.0) as f32;
            }
        }
    }
    for i in 0..36 {
        gpu.xaos[i] = [xa[i * 4], xa[i * 4 + 1], xa[i * 4 + 2], xa[i * 4 + 3]];
    }
    gpu.palette = g.palette.build_lut();
    Packed { gpu, num_xforms: n, has_final: g.final_.is_some() }
}

/// What a specialised shader is built for: which variation sits in which
/// slot of which transform. Parameters and weights stay dynamic.
pub fn structure_key(g: &Genome) -> Vec<Vec<u16>> {
    let mut k: Vec<Vec<u16>> = g
        .xforms
        .iter()
        .take(MAX_XFORMS)
        .map(|x| x.vars.iter().take(MAX_VARS).map(|v| var::id_of(&v.v) as u16).collect())
        .collect();
    if let Some(f) = &g.final_ {
        k.push(f.vars.iter().take(MAX_VARS).map(|v| var::id_of(&v.v) as u16).collect());
    } else {
        k.push(vec![]);
    }
    k
}

/* ---------------- interpolation ------------------------------------------ */

#[derive(Clone, Copy, Debug)]
pub struct Decomp {
    pub ax: f64,
    pub lx: f64,
    pub ay: f64,
    pub ly: f64,
    pub tx: f64,
    pub ty: f64,
}

pub fn decompose_affine(m: &[f64; 6]) -> Decomp {
    Decomp {
        ax: m[3].atan2(m[0]),
        lx: (m[0] * m[0] + m[3] * m[3]).sqrt(),
        ay: m[4].atan2(m[1]),
        ly: (m[1] * m[1] + m[4] * m[4]).sqrt(),
        tx: m[2],
        ty: m[5],
    }
}

pub fn compose_affine(d: &Decomp) -> [f64; 6] {
    [d.lx * d.ax.cos(), d.ly * d.ay.cos(), d.tx, d.lx * d.ax.sin(), d.ly * d.ay.sin(), d.ty]
}

fn wrap_pi(mut d: f64) -> f64 {
    while d > PI {
        d -= TAU;
    }
    while d < -PI {
        d += TAU;
    }
    d
}

fn lerp_angle(a: f64, b: f64, t: f64, spins: f64) -> f64 {
    a + (wrap_pi(b - a) + spins * TAU) * t
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Interpolating the two columns as angle+length lets a transform TURN into
/// another instead of collapsing through zero. The second column is carried
/// as its offset from the first, taking the short way round, so the shear
/// never sweeps through a singular matrix and comes out mirrored.
pub fn lerp_affine(m1: &[f64; 6], m2: &[f64; 6], t: f64, spins: f64) -> [f64; 6] {
    let d1 = decompose_affine(m1);
    let d2 = decompose_affine(m2);
    let ax1 = if d1.lx < 1e-6 { d2.ax } else { d1.ax };
    let ax2 = if d2.lx < 1e-6 { d1.ax } else { d2.ax };
    let ay1 = if d1.ly < 1e-6 { d2.ay } else { d1.ay };
    let ay2 = if d2.ly < 1e-6 { d1.ay } else { d2.ay };
    let ax = lerp_angle(ax1, ax2, t, spins);
    let sh1 = ay1 - ax1;
    let sh = sh1 + wrap_pi((ay2 - ax2) - sh1) * t;
    compose_affine(&Decomp {
        ax,
        ay: ax + sh,
        lx: lerp(d1.lx, d2.lx, t),
        ly: lerp(d1.ly, d2.ly, t),
        tx: lerp(d1.tx, d2.tx, t),
        ty: lerp(d1.ty, d2.ty, t),
    })
}

/// A silent copy of the counterpart, so an extra transform fades in where it
/// belongs instead of growing out of the middle of the frame.
fn ghost_of(x: Option<&Xform>) -> Xform {
    match x {
        None => Xform { weight: 0.0, opacity: 0.0, vars: vec![VarEntry::linear(0.0)], ..Default::default() },
        Some(x) => {
            let mut g = x.clone();
            g.weight = 0.0;
            g.opacity = 0.0;
            g
        }
    }
}

fn lerp_xform(x1: &Xform, x2: &Xform, t: f64, spins: f64) -> Xform {
    let mut names: Vec<&str> = Vec::new();
    for v in x1.vars.iter().chain(x2.vars.iter()) {
        if !names.contains(&v.v.as_str()) {
            names.push(&v.v);
        }
    }
    names.truncate(MAX_VARS);
    let vars = names
        .iter()
        .map(|nm| {
            let a = x1.vars.iter().rev().find(|v| v.v == *nm);
            let b = x2.vars.iter().rev().find(|v| v.v == *nm);
            let pa = a.or(b).map_or([0.0; 6], |v| v.p);
            let pb = b.or(a).map_or([0.0; 6], |v| v.p);
            let mut pp = [0.0; 6];
            for k in 0..6 {
                pp[k] = lerp(pa[k], pb[k], t);
            }
            VarEntry { v: nm.to_string(), w: lerp(a.map_or(0.0, |v| v.w), b.map_or(0.0, |v| v.w), t), p: pp }
        })
        .collect();
    Xform {
        weight: lerp(x1.weight, x2.weight, t),
        color: lerp(x1.color, x2.color, t),
        color_speed: lerp(x1.color_speed, x2.color_speed, t),
        opacity: lerp(x1.opacity, x2.opacity, t),
        affine: lerp_affine(&x1.affine, &x2.affine, t, spins),
        use_post: x1.use_post || x2.use_post,
        post: lerp_affine(
            if x1.use_post { &x1.post } else { &IDENTITY },
            if x2.use_post { &x2.post } else { &IDENTITY },
            t,
            0.0,
        ),
        vars,
        xaos: None,
        z: std::array::from_fn(|k| lerp(x1.z[k], x2.z[k], t)),
    }
}

pub fn interpolate(g1: &Genome, g2: &Genome, t: f64, ease: bool) -> Genome {
    let e = if ease { t * t * (3.0 - 2.0 * t) } else { t };
    let n = g1.xforms.len().max(g2.xforms.len());
    let mut a: Vec<Xform> = g1.xforms.clone();
    let mut b: Vec<Xform> = g2.xforms.clone();
    while a.len() < n {
        let gh = ghost_of(b.get(a.len()));
        a.push(gh);
    }
    while b.len() < n {
        let gh = ghost_of(a.get(b.len()));
        b.push(gh);
    }
    let mut xforms: Vec<Xform> = (0..n).map(|i| lerp_xform(&a[i], &b[i], e, 0.0)).collect();
    // xaos is blended rather than dropped for the duration of the morph
    if a.iter().chain(b.iter()).any(|x| x.xaos.is_some()) {
        for i in 0..n {
            let row = (0..n)
                .map(|q| {
                    let xa = a[i].xaos.as_ref().and_then(|x| x.get(q)).copied().unwrap_or(1.0);
                    let xb = b[i].xaos.as_ref().and_then(|x| x.get(q)).copied().unwrap_or(1.0);
                    lerp(xa, xb, e)
                })
                .collect();
            xforms[i].xaos = Some(row);
        }
    }
    let final_ = if g1.final_.is_some() || g2.final_.is_some() {
        // the side without a final gets one that changes nothing: identity,
        // colour passed through, depth kept
        let d = Xform { color_speed: 0.0, z: [0.0, 0.0, 0.0, 0.0, 1.0, 0.0], ..Xform::default() };
        Some(lerp_xform(g1.final_.as_ref().unwrap_or(&d), g2.final_.as_ref().unwrap_or(&d), e, 0.0))
    } else {
        None
    };
    let (c1, c2) = (&g1.camera, &g2.camera);
    let camera = Camera {
        x: lerp(c1.x, c2.x, e),
        y: lerp(c1.y, c2.y, e),
        zoom: lerp(c1.zoom.max(1e-4).ln(), c2.zoom.max(1e-4).ln(), e).exp(),
        rotate: lerp_angle(c1.rotate, c2.rotate, e, 0.0),
        spin: lerp(c1.spin, c2.spin, e),
        z: lerp(c1.z, c2.z, e),
        yaw: lerp_angle(c1.yaw, c2.yaw, e, 0.0),
        pitch: lerp(c1.pitch, c2.pitch, e),
        persp: lerp(c1.persp, c2.persp, e),
        dof: lerp(c1.dof, c2.dof, e),
        focus: lerp(c1.focus, c2.focus, e),
        orbit: lerp(c1.orbit, c2.orbit, e),
    };
    let (r1, r2) = (&g1.render, &g2.render);
    let l = |a: f64, b: f64| lerp(a, b, e);
    let render = Render {
        brightness: l(r1.brightness, r2.brightness),
        gamma: l(r1.gamma, r2.gamma),
        gamma_threshold: l(r1.gamma_threshold, r2.gamma_threshold),
        vibrancy: l(r1.vibrancy, r2.vibrancy),
        highlight_power: l(r1.highlight_power, r2.highlight_power),
        contrast: l(r1.contrast, r2.contrast),
        saturation: l(r1.saturation, r2.saturation),
        hue_shift: l(r1.hue_shift, r2.hue_shift),
        glow: l(r1.glow, r2.glow),
        glow_radius: l(r1.glow_radius, r2.glow_radius),
        glow_threshold: l(r1.glow_threshold, r2.glow_threshold),
        vignette: l(r1.vignette, r2.vignette),
        grain: l(r1.grain, r2.grain),
        background: [
            l(r1.background[0], r2.background[0]),
            l(r1.background[1], r2.background[1]),
            l(r1.background[2], r2.background[2]),
        ],
        // symmetry is cross-faded per sample, not averaged
        symmetry: r1.symmetry,
        symmetry_b: Some(r2.symmetry),
        symmetry_mix: Some(e),
        symmetry_mirror: if e < 0.5 { r1.symmetry_mirror } else { r2.symmetry_mirror },
        symmetry_mirror_mix: Some(l(
            if r1.symmetry_mirror { 1.0 } else { 0.0 },
            if r2.symmetry_mirror { 1.0 } else { 0.0 },
        )),
        // ramp the radius from zero rather than snapping the flag
        de: r1.de || r2.de,
        de_radius: l(if r1.de { r1.de_radius } else { 0.0 }, if r2.de { r2.de_radius } else { 0.0 }),
        de_alpha: l(r1.de_alpha, r2.de_alpha),
        denoise: l(r1.denoise, r2.denoise),
        denoise_strength: l(r1.denoise_strength, r2.denoise_strength),
        jitter: l(r1.jitter, r2.jitter),
    };
    let mut out = Genome {
        format: FORMAT.into(),
        version: VERSION,
        id: "morph".into(),
        name: format!("{} -> {}", g1.name, g2.name),
        seed: g1.seed,
        generation: g1.generation,
        parents: g1.parents.clone(),
        created: g1.created.clone(),
        note: g1.note.clone(),
        xforms,
        final_,
        palette: Palette::lerp(&g1.palette, &g2.palette, e),
        camera,
        render,
        loop_: g1.loop_.clone(),
    };
    out.normalize();
    out
}

/* ===================================================================
   THE LOOP
   Every channel is built so its value at t=1 equals its value at t=0:
     oscillating channels use  a * (sin(2pi(k*t + p)) - sin(2pi*p))
     rotating channels turn k whole times over the loop.
   =================================================================== */

pub struct LoopTarget {
    pub t: &'static str,
    pub label: &'static str,
    pub xform: bool,
    pub ramp: bool,
    pub slot: bool,
    pub param: bool,
    pub amp: Option<(f64, f64)>,
    pub def: f64,
}

const fn lt(
    t: &'static str,
    label: &'static str,
    xform: bool,
    ramp: bool,
    slot: bool,
    param: bool,
    amp: Option<(f64, f64)>,
    def: f64,
) -> LoopTarget {
    LoopTarget { t, label, xform, ramp, slot, param, amp, def }
}

pub const LOOP_TARGETS: &[LoopTarget] = &[
    lt("spin", "Transform spin", true, true, false, false, None, 1.0),
    lt("scale", "Transform scale", true, false, false, false, Some((0.0, 0.7)), 0.15),
    lt("shear", "Transform shear", true, false, false, false, Some((0.0, 1.4)), 0.2),
    lt("orbit", "Transform orbit", true, false, false, false, Some((0.0, 0.6)), 0.08),
    lt("weight", "Transform weight", true, false, false, false, Some((0.0, 0.9)), 0.25),
    lt("color", "Transform colour", true, false, false, false, Some((0.0, 0.5)), 0.15),
    lt("opacity", "Transform opacity", true, false, false, false, Some((0.0, 1.0)), 0.3),
    lt("vweight", "Variation weight", true, false, true, false, Some((0.0, 0.9)), 0.2),
    lt("vparam", "Variation parameter", true, false, true, true, Some((0.0, 1.5)), 0.3),
    lt("palette", "Palette cycle", false, true, false, false, None, 1.0),
    lt("camspin", "Camera spin", false, true, false, false, None, 1.0),
    lt("camzoom", "Camera zoom", false, false, false, false, Some((0.0, 0.5)), 0.08),
    lt("camorbit", "Camera orbit", false, true, false, false, None, 1.0),
    lt("tilt", "Camera tilt", false, false, false, false, Some((0.0, 0.9)), 0.25),
    lt("focus", "Focus pull", false, false, false, false, Some((0.0, 1.5)), 0.4),
    lt("zshift", "Transform depth", true, false, false, false, Some((0.0, 1.0)), 0.25),
];

pub fn loop_target(t: &str) -> Option<&'static LoopTarget> {
    LOOP_TARGETS.iter().find(|x| x.t == t)
}

fn osc(k: f64, p: f64, phase: f64) -> f64 {
    (TAU * (k * phase + p)).sin() - (TAU * p).sin()
}
fn osc_c(k: f64, p: f64, phase: f64) -> f64 {
    (TAU * (k * phase + p)).cos() - (TAU * p).cos()
}

/// This sheep at that point in its loop.
pub fn apply_loop(g: &Genome, phase: f64) -> Genome {
    let mut out = g.clone();
    if !g.loop_enabled() {
        return out;
    }
    let phase = phase - phase.floor();
    for an in &g.loop_.animators {
        let k = (an.k as f64).round().max(1.0);
        let p = an.p;
        let a = an.a;
        let o = osc(k, p, phase);
        let xf: Option<&mut Xform> = match an.x {
            Some(-1) => out.final_.as_mut(),
            Some(x) if x >= 0 && (x as usize) < out.xforms.len() => Some(&mut out.xforms[x as usize]),
            _ => None,
        };
        match an.t.as_str() {
            "spin" => {
                if let Some(xf) = xf {
                    let mut d = decompose_affine(&xf.affine);
                    d.ax += TAU * k * phase;
                    d.ay += TAU * k * phase;
                    xf.affine = compose_affine(&d);
                }
            }
            "scale" => {
                if let Some(xf) = xf {
                    let mut d = decompose_affine(&xf.affine);
                    let sc = (1.0 + a * o).max(0.05);
                    d.lx *= sc;
                    d.ly *= sc;
                    xf.affine = compose_affine(&d);
                }
            }
            "shear" => {
                if let Some(xf) = xf {
                    let mut d = decompose_affine(&xf.affine);
                    d.ay += a * o;
                    xf.affine = compose_affine(&d);
                }
            }
            "orbit" => {
                if let Some(xf) = xf {
                    xf.affine[2] += a * osc_c(k, p, phase);
                    xf.affine[5] += a * osc(k, p, phase);
                }
            }
            "weight" => {
                if let Some(xf) = xf {
                    xf.weight = (xf.weight * (1.0 + a * o)).max(0.001);
                }
            }
            "color" => {
                if let Some(xf) = xf {
                    let cc = xf.color + a * o;
                    xf.color = cc - cc.floor();
                }
            }
            "opacity" => {
                if let Some(xf) = xf {
                    xf.opacity = (xf.opacity + a * o).clamp(0.0, 1.0);
                }
            }
            "vweight" => {
                if let Some(xf) = xf {
                    if let Some(sv) = xf.vars.get_mut(an.s.unwrap_or(0)) {
                        sv.w += a * o;
                    }
                }
            }
            "vparam" => {
                if let Some(xf) = xf {
                    if let Some(sv) = xf.vars.get_mut(an.s.unwrap_or(0)) {
                        let qi = an.q.unwrap_or(0).min(5);
                        let mut val = sv.p[qi] + a * o;
                        if let Some(pd) = var::by_name(&sv.v).and_then(|d| d.params.get(qi)) {
                            val = val.clamp(pd.min, pd.max);
                        }
                        sv.p[qi] = val;
                    }
                }
            }
            "palette" => out.palette.rotate += k * phase,
            "camspin" => out.camera.rotate += TAU * k * phase,
            "camzoom" => out.camera.zoom = (out.camera.zoom * (1.0 + a * o)).max(0.02),
            "camorbit" => out.camera.yaw += TAU * k * phase,
            "tilt" => out.camera.pitch += a * o,
            "focus" => out.camera.focus += a * o,
            "zshift" => {
                if let Some(xf) = xf {
                    xf.z[5] += a * o;
                }
            }
            _ => {}
        }
    }
    out
}

pub fn pick_var_param(xf: &Xform, rnd: &mut Rng) -> Option<(usize, usize)> {
    let mut cand = Vec::new();
    for (s, v) in xf.vars.iter().enumerate() {
        if let Some(def) = var::by_name(&v.v) {
            for q in 0..def.params.len() {
                cand.push((s, q));
            }
        }
    }
    if cand.is_empty() {
        None
    } else {
        Some(cand[rnd.int(cand.len())])
    }
}

fn anim(t: &str, x: Option<i32>, k: i32, a: f64, p: f64) -> Animator {
    Animator { t: t.into(), x, s: None, q: None, k, a, p }
}

pub fn random_loop(rnd: &mut Rng, g: &Genome) -> Loop {
    let mut l = Loop { enabled: true, seconds: rnd.range(8.0, 20.0).round(), animators: vec![] };
    let n = g.xforms.len();
    if n == 0 {
        return l;
    }
    // one headline motion so the loop always reads as moving
    let lead = rnd.next();
    if lead < 0.38 {
        let x = rnd.int(n) as i32;
        l.animators.push(anim("spin", Some(x), 1, 1.0, 0.0));
    } else if lead < 0.60 {
        l.animators.push(anim("camspin", None, 1, 1.0, 0.0));
    } else if lead < 0.78 {
        l.animators.push(anim("palette", None, 1, 1.0, 0.0));
    } else {
        let x = rnd.int(n) as i32;
        let a = rnd.range(0.14, 0.32);
        let p = rnd.next();
        l.animators.push(anim("scale", Some(x), 1, a, p));
    }
    let key = |a: &Animator| format!("{}:{}", a.t, a.x.map_or("-".to_string(), |x| x.to_string()));
    let mut used = vec![key(&l.animators[0])];
    let extra = 2 + rnd.int(3);
    for _ in 0..extra {
        let mut x = rnd.int(n);
        let mut cand: Option<Animator> = None;
        let mut attempt = 0;
        while attempt < 6 && cand.is_none() {
            attempt += 1;
            let pick = rnd.next();
            let xi = Some(x as i32);
            let c: Option<Animator> = if pick < 0.24 {
                pick_var_param(&g.xforms[x], rnd).map(|(s, q)| {
                    let k = 1 + rnd.int(2) as i32;
                    let a = rnd.range(0.12, 0.45);
                    let p = rnd.next();
                    Animator { t: "vparam".into(), x: xi, s: Some(s), q: Some(q), k, a, p }
                })
            } else if pick < 0.40 {
                let k = 1 + rnd.int(2) as i32;
                let a = rnd.range(0.08, 0.24);
                let p = rnd.next();
                Some(anim("scale", xi, k, a, p))
            } else if pick < 0.56 {
                let a = rnd.range(0.08, 0.30);
                let p = rnd.next();
                Some(anim("shear", xi, 1, a, p))
            } else if pick < 0.68 {
                let a = rnd.range(0.10, 0.35);
                let p = rnd.next();
                Some(Animator { t: "vweight".into(), x: xi, s: Some(0), q: None, k: 1, a, p })
            } else if pick < 0.80 {
                let a = rnd.range(0.05, 0.25);
                let p = rnd.next();
                Some(anim("color", xi, 1, a, p))
            } else if pick < 0.88 {
                let a = rnd.range(0.10, 0.40);
                let p = rnd.next();
                Some(anim("weight", xi, 1, a, p))
            } else if pick < 0.95 {
                Some(anim("spin", xi, 1, 1.0, 0.0))
            } else {
                Some(anim("palette", None, 1, 1.0, 0.0))
            };
            let Some(c) = c else {
                x = rnd.int(n);
                continue;
            };
            let kk = key(&c);
            if used.contains(&kk) {
                x = rnd.int(n);
                continue;
            }
            used.push(kk);
            cand = Some(c);
        }
        if let Some(c) = cand {
            l.animators.push(c);
        }
    }
    l
}

fn normalize_loop(g: &mut Genome) {
    let l = &mut g.loop_;
    l.seconds = if l.seconds.is_finite() && l.seconds != 0.0 { l.seconds } else { 12.0 }.clamp(0.5, 600.0);
    l.animators.truncate(24);
    let mut out = Vec::new();
    for an in &l.animators {
        let Some(meta) = loop_target(&an.t) else { continue };
        let mut o = Animator { t: an.t.clone(), x: None, s: None, q: None, k: an.k.clamp(1, 8), a: 0.0, p: 0.0 };
        if meta.xform {
            o.x = Some(an.x.unwrap_or(0).clamp(-1, MAX_XFORMS as i32 - 1));
        }
        if meta.slot {
            o.s = Some(an.s.unwrap_or(0).min(MAX_VARS - 1));
        }
        if meta.param {
            o.q = Some(an.q.unwrap_or(0).min(5));
        }
        if meta.ramp {
            o.a = 1.0;
            o.p = 0.0;
        } else {
            o.a = if an.a.is_finite() { an.a } else { 0.0 }.clamp(-4.0, 4.0);
            let ph = if an.p.is_finite() { an.p } else { 0.0 };
            o.p = ph - ph.floor();
        }
        out.push(o);
    }
    l.animators = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loop_closes() {
        for seed in 1..40u32 {
            let g = random_genome(seed * 7919, &GenOpts::default());
            let a = apply_loop(&g, 0.0);
            let b = apply_loop(&g, 1.0);
            assert_eq!(pack(&a).gpu.xf[0].a0, pack(&b).gpu.xf[0].a0);
        }
    }

    #[test]
    fn json_roundtrip() {
        let g = random_genome(12345, &GenOpts::default());
        let txt = g.to_json(true);
        let back = Genome::parse(&txt).unwrap().remove(0);
        assert_eq!(g.xforms, back.xforms);
        assert_eq!(g.loop_, back.loop_);
        assert_eq!(g.render, back.render);
    }

    #[test]
    fn interpolate_endpoints() {
        let a = random_genome(1, &GenOpts::default());
        let b = random_genome(2, &GenOpts::default());
        let m = interpolate(&a, &b, 0.5, true);
        assert!(m.xforms.len() == a.xforms.len().max(b.xforms.len()));
    }
}

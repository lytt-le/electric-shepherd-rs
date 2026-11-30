//! Mutation, crossover and the fitness heuristic.

use crate::genome::{self as gn, Genome, Xform, MAX_VARS, MAX_XFORMS};
use crate::palette::Palette;
use crate::rng::{self, Rng};
use crate::variations as var;

pub type Mix = &'static [(&'static str, f64)];

pub const DEFAULT_MIX: Mix = &[
    ("all-variations", 1.0),
    ("one-variation", 2.4),
    ("add-variation", 1.2),
    ("remove-variation", 0.7),
    ("variation-params", 2.0),
    ("affine", 2.6),
    ("post-affine", 1.0),
    ("weights", 1.2),
    ("colour", 1.2),
    ("palette", 1.3),
    ("add-xform", 0.7),
    ("remove-xform", 0.5),
    ("symmetry", 0.4),
    ("final-xform", 0.6),
    ("xaos", 0.5),
    ("render", 0.8),
    ("loop", 1.0),
    ("depth", 1.2),
    ("view", 0.5),
];

/// DEFAULT_MIX without the "render" mutation: used when the Image tab's
/// look is being kept across new sheep.
pub const NO_RENDER_MIX: Mix = &[
    ("all-variations", 1.0),
    ("one-variation", 2.4),
    ("add-variation", 1.2),
    ("remove-variation", 0.7),
    ("variation-params", 2.0),
    ("affine", 2.6),
    ("post-affine", 1.0),
    ("weights", 1.2),
    ("colour", 1.2),
    ("palette", 1.3),
    ("add-xform", 0.7),
    ("remove-xform", 0.5),
    ("symmetry", 0.4),
    ("final-xform", 0.6),
    ("xaos", 0.5),
    ("render", 0.0),
    ("loop", 1.0),
    ("depth", 1.2),
    ("view", 0.5),
];

/// Tuned for a drifting lineage: reshape what is there rather than relocate.
pub const DRIFT_MIX: Mix = &[
    ("all-variations", 0.2),
    ("one-variation", 1.3),
    ("add-variation", 0.8),
    ("remove-variation", 0.4),
    ("variation-params", 3.0),
    ("affine", 2.4),
    ("post-affine", 1.0),
    ("weights", 1.4),
    ("colour", 1.6),
    ("palette", 0.7),
    ("add-xform", 0.25),
    ("remove-xform", 0.15),
    ("symmetry", 0.12),
    ("final-xform", 0.35),
    ("xaos", 0.5),
    ("render", 0.6),
    ("loop", 1.2),
    ("depth", 1.6),
    ("view", 0.0),
];

fn pick_weighted(rnd: &mut Rng, table: Mix) -> &'static str {
    let total: f64 = table.iter().map(|x| x.1).sum();
    let mut u = rnd.next() * total;
    for (k, w) in table {
        u -= w;
        if u <= 0.0 {
            return k;
        }
    }
    table.last().unwrap().0
}

fn jitter_affine(rnd: &mut Rng, m: &[f64; 6], amt: f64, lock_pos: bool) -> [f64; 6] {
    let mut d = gn::decompose_affine(m);
    d.ax += rnd.gauss() * amt * 0.9;
    d.ay += rnd.gauss() * amt * 0.9;
    d.lx *= (rnd.gauss() * amt * 0.5).exp();
    d.ly *= (rnd.gauss() * amt * 0.5).exp();
    if !lock_pos {
        d.tx += rnd.gauss() * amt * 0.6;
        d.ty += rnd.gauss() * amt * 0.6;
    }
    d.lx = d.lx.clamp(0.02, 4.0);
    d.ly = d.ly.clamp(0.02, 4.0);
    gn::compose_affine(&d)
}

fn reshape_affine(rnd: &mut Rng, m: &[f64; 6], lock_pos: bool) -> [f64; 6] {
    let mut na = gn::random_affine(rnd, true);
    if lock_pos {
        na[2] = m[2];
        na[5] = m[5];
    }
    na
}

fn mean_translation(xs: &[Xform]) -> (f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    let n = xs.len() as f64;
    (xs.iter().map(|x| x.affine[2]).sum::<f64>() / n, xs.iter().map(|x| x.affine[5]).sum::<f64>() / n)
}

fn random_var_entry(rnd: &mut Rng) -> gn::VarEntry {
    let name = var::TAME[rnd.int(var::TAME.len())];
    let def = var::by_name(name).unwrap();
    let mut p = var::defaults(def.id);
    for (k, pd) in def.params.iter().enumerate() {
        p[k] = (pd.def + rnd.gauss() * (pd.max - pd.min) * 0.15).clamp(pd.min, pd.max);
    }
    let w = rnd.range(0.15, 0.8) * if rnd.next() < 0.2 { -1.0 } else { 1.0 };
    gn::VarEntry { v: name.into(), w, p }
}

fn apply_mutation(g: &mut Genome, kind: &str, rnd: &mut Rng, amt: f64, lock_pos: bool) {
    let xi = rnd.int(g.xforms.len());
    match kind {
        "all-variations" => {
            for x in g.xforms.iter_mut() {
                x.vars = gn::random_variation_set(rnd, 3);
            }
        }
        "one-variation" => {
            let mv = 1 + rnd.int(3);
            g.xforms[xi].vars = gn::random_variation_set(rnd, mv);
        }
        "add-variation" => {
            if g.xforms[xi].vars.len() < MAX_VARS {
                let e = random_var_entry(rnd);
                g.xforms[xi].vars.push(e);
            }
        }
        "remove-variation" => {
            let n = g.xforms[xi].vars.len();
            if n > 1 {
                let k = rnd.int(n);
                g.xforms[xi].vars.remove(k);
            }
        }
        "variation-params" => {
            for vv in g.xforms[xi].vars.iter_mut() {
                let Some(def) = var::by_name(&vv.v) else { continue };
                vv.w += rnd.gauss() * amt * 0.4;
                for (k, pd) in def.params.iter().enumerate() {
                    vv.p[k] = (vv.p[k] + rnd.gauss() * (pd.max - pd.min) * amt * 0.25).clamp(pd.min, pd.max);
                }
            }
        }
        "affine" => {
            let x = &mut g.xforms[xi];
            x.affine = if rnd.next() < 0.35 {
                reshape_affine(rnd, &x.affine, lock_pos)
            } else {
                jitter_affine(rnd, &x.affine, amt, lock_pos)
            };
        }
        "post-affine" => {
            let x = &mut g.xforms[xi];
            if !x.use_post && rnd.next() < 0.5 {
                x.use_post = true;
                x.post = if lock_pos {
                    jitter_affine(rnd, &gn::IDENTITY, amt, true)
                } else {
                    gn::random_affine(rnd, true)
                };
            } else if x.use_post && rnd.next() < 0.2 {
                x.use_post = false;
            } else {
                x.post = jitter_affine(rnd, &x.post, amt * 0.7, lock_pos);
            }
        }
        "weights" => {
            for x in g.xforms.iter_mut() {
                x.weight = (x.weight * (rnd.gauss() * amt).exp()).max(0.02);
            }
        }
        "colour" => {
            for x in g.xforms.iter_mut() {
                if rnd.next() < 0.6 {
                    x.color = (x.color + rnd.gauss() * amt * 0.5).clamp(0.0, 1.0);
                }
                if rnd.next() < 0.3 {
                    x.color_speed = (x.color_speed + rnd.gauss() * amt * 0.3).clamp(0.0, 1.0);
                }
                if rnd.next() < 0.12 {
                    x.opacity = (x.opacity + rnd.gauss() * amt * 0.4).clamp(0.0, 1.0);
                }
            }
        }
        "palette" => {
            if rnd.next() < 0.6 {
                g.palette = Palette::random(rnd);
                g.palette.bake();
            } else {
                g.palette.rotate += rnd.gauss() * 0.2;
                g.palette.hue_shift = (g.palette.hue_shift + rnd.gauss() * 0.15) % 1.0;
                g.palette.saturation = (g.palette.saturation + rnd.gauss() * 0.2).clamp(0.0, 2.0);
            }
        }
        "add-xform" => {
            if g.xforms.len() < MAX_XFORMS {
                let mut na = gn::random_affine(rnd, true);
                if lock_pos {
                    let (mx, my) = mean_translation(&g.xforms);
                    na[2] = mx;
                    na[5] = my;
                }
                let weight = rnd.range(0.2, 0.9);
                let color = rnd.next();
                let color_speed = rnd.range(0.3, 0.9);
                let vars = gn::random_variation_set(rnd, 2);
                let mut nx = Xform { weight, color, color_speed, affine: na, vars, ..Default::default() };
                if gn::is_3d(g) {
                    let t = (nx.affine[2], nx.affine[5]);
                    gn::extrude(&mut nx, rnd);
                    if lock_pos {
                        nx.affine[2] = t.0;
                        nx.affine[5] = t.1;
                        nx.z[5] = g.xforms.iter().map(|x| x.z[5]).sum::<f64>() / g.xforms.len().max(1) as f64;
                    }
                }
                g.xforms.push(nx);
                for x in g.xforms.iter_mut() {
                    x.xaos = None;
                }
            }
        }
        "remove-xform" => {
            if g.xforms.len() > 2 {
                let k = rnd.int(g.xforms.len());
                g.xforms.remove(k);
                for x in g.xforms.iter_mut() {
                    x.xaos = None;
                }
            }
        }
        "symmetry" => {
            g.render.symmetry = if rnd.next() < 0.45 { 1 } else { 2 + rnd.int(7) as i32 };
            g.render.symmetry_mirror = g.render.symmetry > 1 && rnd.next() < 0.45;
        }
        "final-xform" => {
            if g.final_.is_none() && rnd.next() < 0.6 {
                let affine = gn::random_affine(rnd, true);
                let vars = gn::random_variation_set(rnd, 2);
                g.final_ = Some(Xform { weight: 1.0, color_speed: 0.0, affine, vars, ..Default::default() });
            } else if g.final_.is_some() && rnd.next() < 0.25 {
                g.final_ = None;
            } else if let Some(f) = g.final_.as_mut() {
                f.affine = jitter_affine(rnd, &f.affine, amt, lock_pos);
            }
        }
        "xaos" => {
            let n = g.xforms.len();
            for x in g.xforms.iter_mut() {
                if x.xaos.as_ref().map_or(true, |a| a.len() != n) {
                    x.xaos = Some(vec![1.0; n]);
                }
            }
            let a = rnd.int(n);
            let b = rnd.int(n);
            let val = if rnd.next() < 0.3 { 0.0 } else { rnd.range(0.0, 2.2).max(0.0) };
            g.xforms[a].xaos.as_mut().unwrap()[b] = val;
        }
        "depth" => {
            // reshape the third dimension of one transform
            let is3 = gn::is_3d(g);
            let u = rnd.next();
            let x = &mut g.xforms[xi];
            if u < 0.5 || !is3 {
                if x.z.iter().all(|&k| k == 0.0) {
                    gn::extrude(x, rnd);
                } else {
                    for k in 0..6 {
                        if k == 5 && lock_pos {
                            continue;
                        }
                        x.z[k] += rnd.gauss() * amt * if k == 4 { 0.3 } else { 0.25 };
                    }
                    // keep depth contractive
                    x.z[4] = x.z[4].clamp(-0.92, 0.92);
                }
            } else if u < 0.8 {
                gn::add_3d_var(x, rnd);
            } else {
                // re-extrude: a fresh tilt out of the plane
                let keep_t = (x.affine[2], x.affine[5], x.z[5]);
                gn::extrude(x, rnd);
                if lock_pos {
                    x.affine[2] = keep_t.0;
                    x.affine[5] = keep_t.1;
                    x.z[5] = keep_t.2;
                }
            }
        }
        "view" => {
            let c = &mut g.camera;
            c.yaw += rnd.gauss() * 0.4 * amt / 0.35;
            c.pitch = (c.pitch + rnd.gauss() * 0.25 * amt / 0.35).clamp(-1.3, 1.3);
            c.persp = (c.persp + rnd.gauss() * 0.1).clamp(0.0, 0.6);
            if rnd.next() < 0.4 {
                c.dof = if c.dof > 0.0 && rnd.next() < 0.4 { 0.0 } else { rnd.range(0.01, 0.05) };
            }
        }
        "loop" => {
            if g.loop_.animators.is_empty() {
                g.loop_ = gn::random_loop(rnd, g);
                return;
            }
            let r = rnd.next();
            if r < 0.18 {
                g.loop_ = gn::random_loop(rnd, g);
            } else if r < 0.32 && g.loop_.animators.len() > 1 {
                let k = rnd.int(g.loop_.animators.len());
                g.loop_.animators.remove(k);
            } else if r < 0.50 {
                let fresh = gn::random_loop(rnd, g);
                if !fresh.animators.is_empty() {
                    let k = rnd.int(fresh.animators.len());
                    g.loop_.animators.push(fresh.animators[k].clone());
                }
            } else if r < 0.66 {
                g.loop_.seconds = (g.loop_.seconds * (rnd.gauss() * amt * 0.5).exp()).clamp(2.0, 120.0);
            } else {
                let k = rnd.int(g.loop_.animators.len());
                let an = &mut g.loop_.animators[k];
                let meta = gn::loop_target(&an.t);
                if meta.is_some_and(|m| m.ramp) {
                    an.k = (an.k + if rnd.next() < 0.5 { -1 } else { 1 }).clamp(1, 4);
                } else {
                    an.a *= (rnd.gauss() * amt * 0.6).exp();
                    if let Some((lo, hi)) = meta.and_then(|m| m.amp) {
                        an.a = an.a.clamp(lo, hi);
                    }
                    let np = an.p + rnd.gauss() * amt * 0.3;
                    an.p = np - np.floor();
                    if rnd.next() < 0.25 {
                        an.k = ((an.k as f64) + rnd.sign()).round().clamp(1.0, 4.0) as i32;
                    }
                }
            }
        }
        "render" => {
            let r = &mut g.render;
            r.gamma = (r.gamma + rnd.gauss() * amt).clamp(1.2, 8.0);
            r.brightness = (r.brightness * (rnd.gauss() * amt * 0.4).exp()).clamp(0.6, 12.0);
            r.vibrancy = (r.vibrancy + rnd.gauss() * amt * 0.3).clamp(0.0, 1.0);
            if rnd.next() < 0.3 {
                r.glow = (r.glow + rnd.gauss() * 0.2).clamp(0.0, 1.5);
            }
        }
        _ => {}
    }
}

#[derive(Clone)]
pub struct MutateOpts {
    pub seed: Option<u32>,
    pub strength: f64,
    pub mix: Mix,
    pub count: usize,
    pub lock_position: bool,
}

impl Default for MutateOpts {
    fn default() -> Self {
        MutateOpts { seed: None, strength: 0.35, mix: DEFAULT_MIX, count: 0, lock_position: false }
    }
}

pub fn mutate(genome: &Genome, opts: &MutateOpts) -> Genome {
    let mut g = genome.clone().normalized();
    let seed = opts.seed.unwrap_or_else(rng::random_u32);
    let mut rnd = Rng::new(seed);
    let count = if opts.count > 0 { opts.count } else { 1 + if rnd.next() < 0.35 { 1 } else { 0 } };
    let mut kinds = Vec::new();
    for _ in 0..count {
        let kind = pick_weighted(&mut rnd, opts.mix);
        apply_mutation(&mut g, kind, &mut rnd, opts.strength, opts.lock_position);
        kinds.push(kind);
    }
    g.seed = seed;
    g.id = rng::new_id(seed);
    g.generation = genome.generation + 1;
    g.parents = vec![genome.id.clone()];
    g.name = rng::name_from_seed(seed);
    g.note = format!("mutation: {}", kinds.join(", "));
    g.created = rng::iso_now();
    g.normalized()
}

pub const CROSS_MODES: &[&str] = &["alternate", "union", "interpolate"];

pub fn cross(a: &Genome, b: &Genome, seed: Option<u32>) -> Genome {
    let seed = seed.unwrap_or_else(rng::random_u32);
    let mut rnd = Rng::new(seed);
    let mode = CROSS_MODES[rnd.int(CROSS_MODES.len())];
    let mut g;
    match mode {
        "interpolate" => {
            // a crossed sheep is a sheep, not a moment inside a morph
            let t = rnd.range(0.25, 0.75);
            g = gn::interpolate(a, b, t, false).settled();
        }
        "union" => {
            g = a.clone();
            for x in b.xforms.iter() {
                if g.xforms.len() >= MAX_XFORMS {
                    break;
                }
                if rnd.next() < 0.6 {
                    g.xforms.push(x.clone());
                }
            }
            for x in g.xforms.iter_mut() {
                x.xaos = None;
            }
            g.palette = if rnd.next() < 0.5 { a.palette.clone() } else { b.palette.clone() };
            g.final_ = if rnd.next() < 0.5 { a.final_.clone() } else { b.final_.clone() };
        }
        _ => {
            g = a.clone();
            let n = a.xforms.len().max(b.xforms.len());
            g.xforms = (0..n)
                .map(|k| {
                    let src = if k % 2 == 0 { a } else { b };
                    let mut x = src.xforms[k % src.xforms.len()].clone();
                    x.xaos = None;
                    x
                })
                .collect();
            g.palette = if rnd.next() < 0.5 { a.palette.clone() } else { b.palette.clone() };
            g.render.symmetry = if rnd.next() < 0.5 { a.render.symmetry } else { b.render.symmetry };
            g.final_ = if rnd.next() < 0.5 { a.final_.clone() } else { b.final_.clone() };
        }
    }
    g.seed = seed;
    g.id = rng::new_id(seed);
    g.generation = a.generation.max(b.generation) + 1;
    g.parents = vec![a.id.clone(), b.id.clone()];
    g.name = rng::name_from_seed(seed);
    g.note = format!("cross ({}): {} x {}", mode, a.name, b.name);
    g.created = rng::iso_now();
    g.normalized()
}

/* ---------------- fitness ------------------------------------------------- */

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub coverage: f64,
    pub entropy: f64,
    pub mean_luma: f64,
    pub std_luma: f64,
    pub colorfulness: f64,
    pub edge: f64,
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct FitWeights {
    pub coverage: f64,
    pub entropy: f64,
    pub colour: f64,
    pub detail: f64,
    pub contrast: f64,
}

impl Default for FitWeights {
    fn default() -> Self {
        FitWeights { coverage: 1.6, entropy: 1.3, colour: 1.0, detail: 1.5, contrast: 0.8 }
    }
}

fn bell(x: f64, mu: f64, sigma: f64) -> f64 {
    let d = (x - mu) / sigma;
    (-0.5 * d * d).exp()
}

pub fn fitness(s: &Stats, w: &FitWeights) -> f64 {
    if s.coverage < 0.015 {
        return 0.001;
    }
    if s.coverage > 0.96 {
        return 0.01;
    }
    if s.mean_luma > 0.75 {
        return 0.02;
    }
    let s_cov = bell(s.coverage, 0.30, 0.24);
    let s_ent = (s.entropy / 0.62).min(1.0);
    let s_col = (s.colorfulness / 0.22).min(1.0);
    let s_det = (s.edge / 0.075).min(1.0);
    let s_con = (s.std_luma / 0.24).min(1.0);
    let total = w.coverage + w.entropy + w.colour + w.detail + w.contrast;
    if total <= 0.0 {
        return 0.5;
    }
    (w.coverage * s_cov + w.entropy * s_ent + w.colour * s_col + w.detail * s_det + w.contrast * s_con) / total
}

/// Image statistics from an RGBA8 frame (row-major, any orientation).
pub fn measure(px: &[u8], width: usize, height: usize) -> Stats {
    let n = width * height;
    if n == 0 {
        return Stats::default();
    }
    let mut hist = [0f64; 64];
    let (mut lit, mut sum_l, mut sum_l2) = (0usize, 0f64, 0f64);
    let (mut rg, mut yb, mut rg2, mut yb2) = (0f64, 0f64, 0f64, 0f64);
    for i in 0..n {
        let r = px[i * 4] as f64;
        let g = px[i * 4 + 1] as f64;
        let b = px[i * 4 + 2] as f64;
        let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if l > 8.0 {
            lit += 1;
        }
        hist[((l as usize) >> 2).min(63)] += 1.0;
        sum_l += l;
        sum_l2 += l * l;
        let a1 = r - g;
        let b1 = 0.5 * (r + g) - b;
        rg += a1;
        rg2 += a1 * a1;
        yb += b1;
        yb2 += b1 * b1;
    }
    let nf = n as f64;
    let mut entropy = 0.0;
    for h in hist {
        let p = h / nf;
        if p > 0.0 {
            entropy -= p * p.ln();
        }
    }
    let mean_l = sum_l / nf;
    let std_l = (sum_l2 / nf - mean_l * mean_l).max(0.0).sqrt();
    let s_rg = (rg2 / nf - (rg / nf).powi(2)).max(0.0).sqrt();
    let s_yb = (yb2 / nf - (yb / nf).powi(2)).max(0.0).sqrt();
    let colorfulness = (s_rg * s_rg + s_yb * s_yb).sqrt() + 0.3 * ((rg / nf).powi(2) + (yb / nf).powi(2)).sqrt();
    let mut edge = 0.0;
    let mut steps = 0usize;
    let stride = (width / 128).max(1);
    let mut y = stride;
    while y + stride < height {
        let mut x = stride;
        while x + stride < width {
            let o = (y * width + x) * 4;
            let o2 = (y * width + x + stride) * 4;
            let o3 = ((y + stride) * width + x) * 4;
            edge += (px[o] as f64 - px[o2] as f64).abs() + (px[o] as f64 - px[o3] as f64).abs();
            steps += 1;
            x += stride;
        }
        y += stride;
    }
    Stats {
        coverage: lit as f64 / nf,
        entropy: entropy / 64f64.ln(),
        mean_luma: mean_l / 255.0,
        std_luma: std_l / 255.0,
        colorfulness: colorfulness / 255.0,
        edge: if steps > 0 { edge / (steps as f64 * 255.0 * 2.0) } else { 0.0 },
    }
}

/* ---------------- population ---------------------------------------------- */

pub struct Member {
    pub genome: Genome,
    pub score: f64,
    pub scored: bool,
}

pub struct Population {
    pub size: usize,
    pub members: Vec<Member>,
    pub generation: u32,
    pub elite_fraction: f64,
    pub mutation_strength: f64,
    pub mutation_rate: f64,
    pub fresh_rate: f64,
}

impl Population {
    pub fn new(size: usize) -> Self {
        Population {
            size,
            members: vec![],
            generation: 0,
            elite_fraction: 0.34,
            mutation_strength: 0.35,
            mutation_rate: 0.65,
            fresh_rate: 0.15,
        }
    }

    pub fn seed_random(&mut self, opts: &gn::GenOpts) {
        self.members = (0..self.size)
            .map(|_| Member { genome: gn::random_genome(rng::random_u32(), opts), score: 0.0, scored: false })
            .collect();
        self.generation = 0;
    }

    /// Build the next generation from the scores, or from explicit parents.
    pub fn advance(&mut self, explicit: &[Genome], opts: &gn::GenOpts) {
        let mut rnd = Rng::random();
        let pool: Vec<Genome> = if !explicit.is_empty() {
            explicit.to_vec()
        } else {
            let mut sorted: Vec<&Member> = self.members.iter().collect();
            sorted.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
            let k = ((self.size as f64 * self.elite_fraction).round() as usize).max(2);
            sorted.into_iter().take(k).map(|m| m.genome.clone()).collect()
        };
        if pool.is_empty() {
            self.seed_random(opts);
            return;
        }
        let mut next = vec![Member { genome: pool[0].clone(), score: 0.0, scored: false }];
        while next.len() < self.size {
            let u = rnd.next();
            let g = if u < self.fresh_rate {
                gn::random_genome(rnd.next_u32(), opts)
            } else if pool.len() > 1 && u < self.fresh_rate + (1.0 - self.mutation_rate) {
                let ai = rnd.int(pool.len());
                let mut bi = rnd.int(pool.len());
                if ai == bi {
                    bi = (ai + 1) % pool.len();
                }
                let mut g = cross(&pool[ai], &pool[bi], Some(rnd.next_u32()));
                if rnd.next() < 0.5 {
                    g = mutate(&g, &MutateOpts { strength: self.mutation_strength * 0.7, ..Default::default() });
                }
                g
            } else {
                let k = rnd.int(pool.len());
                mutate(&pool[k], &MutateOpts { strength: self.mutation_strength, ..Default::default() })
            };
            next.push(Member { genome: g, score: 0.0, scored: false });
        }
        self.members = next;
        self.generation += 1;
    }
}

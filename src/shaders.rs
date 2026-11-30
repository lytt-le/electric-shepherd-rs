//! WGSL sources.
//!
//! The WebGL original ran the chaos game as two passes per iteration: a
//! fragment pass that advanced a texture of points (ping-ponging two float
//! textures), then a point draw that re-read every point and splatted it
//! with additive blending. Here one compute dispatch does both, and each
//! thread runs many iterations with its point and RNG held in registers, so
//! the per-iteration cost of the old version - a texture write, a texture
//! read and a vertex fetch for every sample - is gone. Splatting uses f32
//! atomics straight into the accumulation buffer.

use crate::genome::{MAX_VARS, MAX_XFORMS};
use crate::variations;

pub const WG: u32 = 256;

pub fn common() -> String {
    format!(
        r#"
const PI: f32 = 3.141592653589793;
const EPS: f32 = 1e-9;
const MAXX: u32 = {maxx}u;
const MAXV: u32 = {maxv}u;

var<private> rng: u32;
var<private> vR2: f32;
var<private> vR: f32;
var<private> vTheta: f32;
var<private> vPhi: f32;

fn hashU(x0: u32) -> u32 {{
  var x = x0;
  x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u;
  return x;
}}
fn rnd() -> f32 {{
  // xorshift32 step + 24-bit output: cheaper than re-hashing per draw, and
  // the state persists per thread across dispatches
  var s = rng;
  s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
  rng = s;
  return f32(s >> 8u) * (1.0 / 16777216.0);
}}
fn hash21(p: vec2f) -> f32 {{
  let h = hashU(bitcast<u32>(i32(p.x) * 374761393i + i32(p.y) * 668265263i + 1013904223i));
  return f32(h & 0x00ffffffu) / 16777216.0;
}}
fn fmod(x: f32, y: f32) -> f32 {{ return x - y * floor(x / y); }}
fn var_prepare(p: vec2f) {{
  vR2 = dot(p, p);
  vR = sqrt(vR2);
  vTheta = atan2(p.x, p.y);
  vPhi = atan2(p.y, p.x);
}}
"#,
        maxx = MAX_XFORMS,
        maxv = MAX_VARS
    )
}

/// The genome uniform + iteration params, shared by every chaos-game entry.
pub fn bindings(int64: bool) -> String {
    let acc = if int64 { "atomic<u64>" } else { "atomic<f32>" };
    BINDINGS.replace("ACCUM_T", acc)
}

const BINDINGS: &str = r#"
struct Xform {
  a0: vec4f,   // a b c d
  a1: vec4f,   // e f color colorSpeed
  p0: vec4f,   // post a b c d
  p1: vec4f,   // post e f, opacity, usePost
  info: vec4f, // nvars weight zz zt
  z0: vec4f,   // xz yz zx zy : the depth terms of the 3D affine
  vars: array<vec4f, 16>,
};
struct GenomeU {
  xf: array<Xform, 13>,
  xaos: array<vec4f, 36>,
  pal: array<vec4f, 256>,
};
struct Params {
  center: vec2f,
  scale: vec2f,
  rot: vec2f,        // cos, sin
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
  _q0: u32,
  _q1: u32,
  _q2: u32,
  // camera orientation: rows of the world -> camera rotation
  cam0: vec4f,
  cam1: vec4f,
  cam2: vec4f,
  center_z: f32,
  persp: f32,
  dof: f32,
  focus: f32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> G: GenomeU;
@group(0) @binding(2) var<storage, read_write> points: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> rngs: array<u32>;
@group(0) @binding(4) var<storage, read_write> accum: array<ACCUM_T>;

fn affine3(x: Xform, p: vec3f) -> vec3f {
  return vec3f(
    x.a0.x * p.x + x.a0.y * p.y + x.z0.x * p.z + x.a0.z,
    x.a0.w * p.x + x.a1.x * p.y + x.z0.y * p.z + x.a1.y,
    x.z0.z * p.x + x.z0.w * p.y + x.info.z * p.z + x.info.w);
}
fn post3(x: Xform, a: vec3f) -> vec3f {
  if (x.p1.w > 0.5) {
    return vec3f(x.p0.x * a.x + x.p0.y * a.y + x.p0.z, x.p0.w * a.x + x.p1.x * a.y + x.p1.y, a.z);
  }
  return a;
}

fn xaos_cdf(row: u32, col: u32) -> f32 {
  let i = row * MAXX + col;
  return G.xaos[i >> 2u][i & 3u];
}
"#;

/// Generic transform application: loops over the variation slots and
/// dispatches through the 81-way switch.
pub const APPLY_GENERIC: &str = r#"
fn apply_xform(row: u32, p: vec3f, c: ptr<function, f32>) -> vec3f {
  let x = G.xf[row];
  let q = affine3(x, p);
  var acc = vec3f(0.0);
  let nv = u32(x.info.x);
  var_prepare(q.xy);
  for (var k = 0u; k < MAXV; k++) {
    if (k >= nv) { break; }
    let va = x.vars[k * 2u];
    let vb = x.vars[k * 2u + 1u];
    acc += apply_variation(u32(va.x), q, va.y, va, vb, x.a0, x.a1);
  }
  *c = x.a1.w * x.a1.z + (1.0 - x.a1.w) * (*c);
  return post3(x, acc);
}
"#;

/// A transform applier specialised to one genome's structure: every slot's
/// variation is known, so each transform becomes straight-line code calling
/// only the variations it uses. The other eighty-odd never reach the GPU
/// compiler, which cuts register pressure (and raises occupancy) a lot.
pub fn apply_specialised(key: &[Vec<u16>]) -> String {
    let mut s = String::new();
    // key: xforms 0..n-1, then the final at the end
    let n = key.len() - 1;
    let mut rows: Vec<(usize, &Vec<u16>)> = key[..n].iter().enumerate().collect();
    rows.push((MAX_XFORMS, &key[n]));
    for (row, vars) in &rows {
        s.push_str(&format!(
            "fn xform_{row}(p: vec3f) -> vec3f {{\n  let x = G.xf[{row}u];\n  \
             let q = affine3(x, p);\n  var acc = vec3f(0.0);\n  var_prepare(q.xy);\n"
        ));
        for (k, vid) in vars.iter().enumerate() {
            s.push_str(&format!(
                "  {{ let va = x.vars[{a}u]; let vb = x.vars[{b}u]; acc += var_{vid}(q, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w, x.a0.x, x.a0.y, x.a0.z, x.a0.w, x.a1.x, x.a1.y); }}\n",
                a = k * 2,
                b = k * 2 + 1
            ));
        }
        s.push_str("  return acc;\n}\n");
    }
    s.push_str(
        "fn apply_xform(row: u32, p: vec3f, c: ptr<function, f32>) -> vec3f {\n  var acc: vec3f;\n  switch row {\n",
    );
    for (row, _) in &rows {
        s.push_str(&format!("    case {row}u: {{ acc = xform_{row}(p); }}\n"));
    }
    s.push_str("    default: { acc = p; }\n  }\n");
    s.push_str(
        "  let x = G.xf[row];\n  *c = x.a1.w * x.a1.z + (1.0 - x.a1.w) * (*c);\n  return post3(x, acc);\n}\n",
    );
    s
}

/// The chaos game itself.
pub const CHAOS: &str = r#"
fn pick_xform(last: u32) -> u32 {
  let u = rnd();
  var sel = 0u;
  for (var i = 0u; i < MAXX; i++) {
    if (i >= P.num_xforms) { break; }
    sel = i;
    if (u <= xaos_cdf(last, i)) { break; }
  }
  return sel;
}

// WGSL lets the compiler assume floats are finite, so NaN/inf are detected
// from the exponent bits, which no optimisation can fold away
fn finite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
fn bad(p: vec3f) -> bool {
  let d = dot(p, p);
  return !finite(p.x) || !finite(p.y) || !finite(p.z) || !finite(d) || d > 1e14;
}

fn palette(c: f32) -> vec3f {
  // linear filtering of the 256-entry LUT, as the original texture did
  let f = clamp(c, 0.0, 1.0) * 256.0 - 0.5;
  let i0 = clamp(i32(floor(f)), 0, 255);
  let i1 = clamp(i32(floor(f)) + 1, 0, 255);
  let t = f - floor(f);
  return mix(G.pal[i0].rgb, G.pal[i1].rgb, t);
}

const PROBE_N: u32 = 4096u;
// the last splatted point (after the final transform), for the sound probe
var<private> probe_p: vec4f;

fn splat(p0: vec3f, c0: f32, sel: u32) {
  let op = G.xf[sel].p1.z;
  var p = p0;
  var c = c0;
  if (P.has_final == 1u) { p = apply_xform(MAXX, p, &c); }
  probe_p = vec4f(p, f32(sel) + min(clamp(c, 0.0, 1.0), 0.9999));
  if (op <= 0.0) { return; }
  if (P.sym_a > 1u || P.sym_b > 1u) {
    var S = P.sym_a;
    if (P.sym_mix > 0.0 && rnd() < P.sym_mix) { S = P.sym_b; }
    if (S > 1u) {
      let k = floor(rnd() * f32(S));
      let a = k * 2.0 * PI / f32(S);
      let sa = sin(a); let ca = cos(a);
      p = vec3f(p.x * ca - p.y * sa, p.x * sa + p.y * ca, p.z);
    }
  }
  if (P.mirror > 0.0 && rnd() < P.mirror * 0.5) { p.x = -p.x; }
  // into camera space: orbit/tilt about the centre, then perspective
  let w = p - vec3f(P.center, P.center_z);
  let cam = vec3f(dot(P.cam0.xyz, w), dot(P.cam1.xyz, w), dot(P.cam2.xyz, w));
  let den = 1.0 - P.persp * cam.z;
  if (den < 0.05) { return; }
  var sp = cam.xy / den;
  if (P.dof > 0.0) {
    // depth of field: scatter over a disc that grows away from the focal plane
    let br = min(P.dof * abs(cam.z - P.focus) / den, P.cam0.w);
    let a = rnd() * 2.0 * PI;
    let rr = br * sqrt(rnd());
    sp += rr * vec2f(cos(a), sin(a));
  }
  sp = vec2f(sp.x * P.rot.x - sp.y * P.rot.y, sp.x * P.rot.y + sp.y * P.rot.x);
  var ndc = sp * P.scale;
  let j0 = rnd(); let j1 = rnd();
  ndc += (vec2f(j0, j1) - 0.5) * P.jitter;
  // ndc +y is up; the buffer's row 0 is the top
  if (!finite(ndc.x) || !finite(ndc.y)) { return; }
  let fx = (ndc.x * 0.5 + 0.5) * f32(P.acc_w);
  let fy = (0.5 - ndc.y * 0.5) * f32(P.acc_h);
  if (fx < 0.0 || fy < 0.0 || fx >= f32(P.acc_w) || fy >= f32(P.acc_h)) { return; }
  let pix = u32(fy) * P.acc_w + u32(fx);
  let col = palette(c) * op;
  SPLAT_WRITE
}

fn run(gid: u32, n: u32, do_splat: bool) {
  if (gid >= P.n_points) { return; }
  // state: xyz, and w = last transform + colour (colour < 1 in the fraction)
  var st = points[gid];
  rng = rngs[gid];
  var p = st.xyz;
  let lw = floor(max(st.w, 0.0));
  var c = st.w - lw;
  var last = min(u32(lw), MAXX - 1u);
  for (var it = 0u; it < n; it++) {
    var sel = pick_xform(last);
    p = apply_xform(sel, p, &c);
    if (bad(p)) {
      p = vec3f(rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0);
      c = rnd();
      sel = 0u;
    }
    c = clamp(c, 0.0, 1.0);
    last = sel;
    if (do_splat) { splat(p, c, sel); }
  }
  points[gid] = vec4f(p, f32(last) + min(c, 0.9999));
  rngs[gid] = rng;
  // a sample of where the flame is, for the sound: after the points proper
  if (do_splat && n > 0u && gid < PROBE_N) {
    points[P.n_points + gid] = probe_p;
  }
}

@compute @workgroup_size(256)
fn iterate_splat(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) nw: vec3u) {
  run(id.x + id.y * nw.x * 256u, P.iters, true);
}

@compute @workgroup_size(256)
fn iterate_fuse(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) nw: vec3u) {
  run(id.x + id.y * nw.x * 256u, P.fuse_iters, false);
}

// Seeds the RNG (always) and the positions (when reset_pos is set). Done on
// the GPU, so a reset never uploads the particle buffer.
@compute @workgroup_size(256)
fn seed_points(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let gid = id.x + id.y * nw.x * 256u;
  if (gid >= P.n_points) { return; }
  var s = hashU(gid * 2654435761u ^ hashU(P.seed + 0x9e3779b9u));
  if (s == 0u) { s = 0x6d2b79f5u; }
  rng = s;
  if (P.reset_pos == 1u) {
    let x = rnd() * 2.0 - 1.0;
    let y = rnd() * 2.0 - 1.0;
    let z = rnd() * 2.0 - 1.0;
    points[gid] = vec4f(x, y, z, rnd() * 0.9999);
  }
  rngs[gid] = rng;
}
"#;

/// f32 atomics: four per sample, straight into the float buffer.
const SPLAT_F32: &str = r#"let idx = pix * 4u;
  atomicAdd(&accum[idx], col.r);
  atomicAdd(&accum[idx + 1u], col.g);
  atomicAdd(&accum[idx + 2u], col.b);
  atomicAdd(&accum[idx + 3u], op);"#;

/// 64-bit atomics: RGBA as four 32-bit fixed-point lanes packed into two
/// u64s, so a sample costs two atomics instead of four. Rounding is
/// stochastic, so quantisation adds no bias, and `qscale` is chosen per step
/// so that no lane can carry into its neighbour even if every sample of the
/// step lands on one pixel. `resolve` folds the lanes into the float buffer.
const SPLAT_U64: &str = r#"let q = col * P.qscale;
  let qa = op * P.qscale;
  let r = u64(u32(q.r + rnd()));
  let g = u64(u32(q.g + rnd()));
  let b = u64(u32(q.b + rnd()));
  let a = u64(u32(qa + rnd()));
  atomicAdd(&accum[pix * 2u], r | (g << 32u));
  atomicAdd(&accum[pix * 2u + 1u], b | (a << 32u));"#;

pub fn chaos_module(specialised: Option<&[Vec<u16>]>, int64: bool) -> String {
    let mut s = common();
    s.push_str(&bindings(int64));
    match specialised {
        None => {
            s.push_str(&variations::wgsl_library());
            s.push_str(APPLY_GENERIC);
        }
        Some(key) => {
            // only the variations this structure uses
            let mut used: Vec<u16> = key.iter().flatten().copied().collect();
            used.sort_unstable();
            used.dedup();
            for id in used {
                s.push_str(&variations::wgsl_fn(&variations::list()[id as usize]));
            }
            s.push_str(&apply_specialised(key));
        }
    }
    s.push_str(&CHAOS.replace("SPLAT_WRITE", if int64 { SPLAT_U64 } else { SPLAT_F32 }));
    s
}

/* ---------------- accumulation utilities ------------------------------- */

pub const ACCUM_UTIL: &str = r#"
struct FadeP { n: u32, decay: f32, _a: u32, _b: u32 };
@group(0) @binding(0) var<uniform> F: FadeP;
@group(0) @binding(1) var<storage, read_write> acc: array<vec4f>;

@compute @workgroup_size(256)
fn fade(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = id.x + id.y * nw.x * 256u;
  if (i >= F.n) { return; }
  acc[i] = acc[i] * F.decay;
}
"#;

/// Folds the fixed-point lanes into the float buffer, applying the trail
/// decay in the same pass (so the 64-bit path needs no separate fade).
pub const RESOLVE: &str = r#"
struct ResP { n: u32, decay: f32, inv_scale: f32, _a: u32 };
@group(0) @binding(0) var<uniform> Q: ResP;
@group(0) @binding(1) var<storage, read_write> acc: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> acci: array<vec4u>;

@compute @workgroup_size(256)
fn resolve(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = id.x + id.y * nw.x * 256u;
  if (i >= Q.n) { return; }
  let q = acci[i];
  // the lanes are (r, g, b, a) in little-endian order
  acc[i] = acc[i] * Q.decay + vec4f(q) * Q.inv_scale;
  acci[i] = vec4u(0u);
}
"#;

/// Box-sums the alpha channel of a region of the accumulation buffer into a
/// small grid, so auto-framing never reads back the whole buffer.
pub const REDUCE: &str = r#"
struct RedP {
  acc_size: vec2u,
  src_origin: vec2u,
  src_size: vec2u,
  out_size: vec2u,
};
@group(0) @binding(0) var<uniform> R: RedP;
@group(0) @binding(1) var<storage, read> acc: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> outg: array<f32>;

@compute @workgroup_size(16, 16)
fn reduce(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= R.out_size.x || id.y >= R.out_size.y) { return; }
  let o = id.xy;
  let lo0 = R.src_origin + (o * R.src_size) / R.out_size;
  var hi = R.src_origin + ((o + 1u) * R.src_size) / R.out_size;
  hi = max(hi, lo0 + 1u);
  let lo = min(lo0, R.acc_size - 1u);
  hi = min(hi, R.acc_size);
  var s = 0.0;
  for (var y = lo.y; y < hi.y; y++) {
    for (var x = lo.x; x < hi.x; x++) {
      s += acc[y * R.acc_size.x + x].a;
    }
  }
  outg[o.y * R.out_size.x + o.x] = s;
}
"#;

/* ---------------- post-processing (fragment) --------------------------- */

pub const VS_QUAD: &str = r#"
struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  var o: VOut;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  // uv origin top-left, matching texture rows
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}
"#;

pub const FS_TONEMAP: &str = r#"
struct ToneP {
  out_size: vec2i,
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
};
@group(0) @binding(0) var<uniform> T: ToneP;
@group(0) @binding(1) var<storage, read> acc: array<vec4f>;

fn block_sum(base: vec2i) -> vec4f {
  var s = vec4f(0.0);
  let aw = T.out_size.x * T.ss;
  for (var y = 0; y < T.ss; y++) {
    for (var x = 0; x < T.ss; x++) {
      let q = base + vec2i(x, y);
      s += acc[q.y * aw + q.x];
    }
  }
  return s;
}

fn calc_alpha(d: f32, ig: f32, lin: f32) -> f32 {
  if (d <= 0.0) { return 0.0; }
  if (lin > 0.0 && d < lin) {
    let f = d / lin;
    return (1.0 - f) * d * (pow(lin, ig) / lin) + f * pow(d, ig);
  }
  return pow(d, ig);
}

@fragment
fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let px = clamp(vec2i(fc.xy), vec2i(0), T.out_size - 1);
  let base = px * T.ss;
  var a = block_sum(base);
  if (T.de == 1) {
    let dn0 = a.a * T.density_scale;
    var rad = T.de_radius / pow(max(dn0, 1e-4), T.de_alpha);
    rad = clamp(rad, 0.0, T.de_radius);
    if (rad > 0.35) {
      let R = rad * f32(T.ss);
      var accv = a * 2.0;
      var wsum = 2.0;
      for (var i = 0; i < 8; i++) {
        let ang = f32(i) * (6.283185307179586 / 8.0);
        let off = vec2i(round(vec2f(cos(ang), sin(ang)) * R));
        let b2 = clamp(base + off, vec2i(0), T.out_size * T.ss - T.ss);
        accv += block_sum(b2);
        wsum += 1.0;
      }
      a = accv / wsum;
    }
  }
  let dn = a.a * T.density_scale;
  if (dn <= 0.0) { return vec4f(0.0); }
  let ls = T.brightness * log(1.0 + dn) / dn;
  let col = a.rgb * T.density_scale * ls;
  let t = dn * ls;
  let alpha = calc_alpha(t, T.inv_gamma, T.gamma_threshold);
  let ratio = select(0.0, alpha / t, t > 0.0);
  let vib = T.vibrancy * ratio * col;
  let nonvib = (1.0 - T.vibrancy) * pow(max(col, vec3f(0.0)), vec3f(T.inv_gamma));
  var outc = vib + nonvib;
  if (T.highlight > 0.0) {
    let mx = max(outc.r, max(outc.g, outc.b));
    if (mx > 1.0) { outc = outc * pow(1.0 / mx, T.highlight); }
  }
  return vec4f(max(outc, vec3f(0.0)), clamp(alpha, 0.0, 1.0));
}
"#;

pub const FS_DENOISE: &str = r#"
struct DnP { size: vec2i, stride: i32, _pad: i32, sigma_l: f32, sigma_a: f32, _p2: f32, _p3: f32 };
@group(0) @binding(0) var<uniform> D: DnP;
@group(0) @binding(1) var tex: texture_2d<f32>;

fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn kw(i: i32) -> f32 { return select(select(0.375, 0.25, i == 1 || i == 3), 0.0625, i == 0 || i == 4); }

@fragment
fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let px = clamp(vec2i(fc.xy), vec2i(0), D.size - 1);
  let c0 = textureLoad(tex, px, 0);
  let l0 = luma(c0.rgb);
  let sl = max(D.sigma_l, 1e-4);
  let sa = max(D.sigma_a, 1e-4);
  var sum = vec3f(0.0);
  var asum = 0.0;
  var wsum = 0.0;
  for (var dy = -2; dy <= 2; dy++) {
    for (var dx = -2; dx <= 2; dx++) {
      let q = clamp(px + vec2i(dx, dy) * D.stride, vec2i(0), D.size - 1);
      let c = textureLoad(tex, q, 0);
      var w = kw(dx + 2) * kw(dy + 2);
      let dl = luma(c.rgb) - l0;
      let da = c.a - c0.a;
      w *= exp(-(dl * dl) / (sl * sl) - (da * da) / (sa * sa));
      sum += c.rgb * w; asum += c.a * w; wsum += w;
    }
  }
  return select(c0, vec4f(sum / wsum, asum / wsum), wsum > 1e-6);
}
"#;

pub const FS_BLUR: &str = r#"
struct BlurP { dir: vec2f, threshold: f32, prefilter: i32 };
@group(0) @binding(0) var<uniform> B: BlurP;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;

fn pre(c: vec3f) -> vec3f { return select(c, max(c - B.threshold, vec3f(0.0)), B.prefilter == 1); }

@fragment
fn fs(@location(0) uv: vec2f) -> @location(0) vec4f {
  var w = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
  var s = pre(textureSampleLevel(tex, smp, uv, 0.0).rgb) * w[0];
  for (var i = 1; i < 5; i++) {
    let ca = pre(textureSampleLevel(tex, smp, uv + B.dir * f32(i), 0.0).rgb);
    let cb = pre(textureSampleLevel(tex, smp, uv - B.dir * f32(i), 0.0).rgb);
    s += (ca + cb) * w[i];
  }
  return vec4f(s, 1.0);
}
"#;

pub const FS_COMPOSITE: &str = r#"
struct CompP {
  background: vec4f,
  glow: f32,
  saturation: f32,
  hue_shift: f32,
  contrast: f32,
  vignette: f32,
  grain: f32,
  time: f32,
  _pad: f32,
};
@group(0) @binding(0) var<uniform> C: CompP;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var glow: texture_2d<f32>;
@group(0) @binding(3) var smp: sampler;

fn rgb2hsv(c: vec3f) -> vec3f {
  let K = vec4f(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
  let p = mix(vec4f(c.bg, K.wz), vec4f(c.gb, K.xy), step(c.b, c.g));
  let q = mix(vec4f(p.xyw, c.r), vec4f(c.r, p.yzx), step(p.x, c.r));
  let d = q.x - min(q.w, q.y);
  let e = 1.0e-10;
  return vec3f(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}
fn hsv2rgb(c: vec3f) -> vec3f {
  let K = vec4f(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
  let p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
  return c.z * mix(K.xxx, clamp(p - K.xxx, vec3f(0.0), vec3f(1.0)), c.y);
}

@fragment
fn fs(@builtin(position) fc: vec4f, @location(0) uv: vec2f) -> @location(0) vec4f {
  let t = textureLoad(tex, vec2i(fc.xy), 0);
  var col = t.rgb;
  if (C.glow > 0.0) { col += textureSampleLevel(glow, smp, uv, 0.0).rgb * C.glow; }
  if (abs(C.hue_shift) > 0.0001 || abs(C.saturation - 1.0) > 0.0001) {
    var h = rgb2hsv(clamp(col, vec3f(0.0), vec3f(4.0)));
    h.x = fract(h.x + C.hue_shift);
    h.y = clamp(h.y * C.saturation, 0.0, 1.0);
    col = hsv2rgb(h);
  }
  col = (col - 0.5) * C.contrast + 0.5;
  col = max(col, vec3f(0.0));
  let a = clamp(t.a, 0.0, 1.0);
  col = col + C.background.rgb * (1.0 - a);
  if (C.vignette > 0.0) {
    // the original's uv had y up; the vignette is symmetric so it is unaffected
    let d = uv - 0.5;
    col *= clamp(1.0 - C.vignette * dot(d, d) * 2.4, 0.0, 1.0);
  }
  if (C.grain > 0.0) {
    let n = fract(sin(dot(uv * vec2f(1234.5678, 8765.4321) + C.time, vec2f(12.9898, 78.233))) * 43758.5453);
    col += (n - 0.5) * C.grain;
  }
  return vec4f(clamp(col, vec3f(0.0), vec3f(1.0)), 1.0);
}
"#;

pub fn post_module(fs: &str) -> String {
    let mut s = String::from(VS_QUAD);
    s.push_str(fs);
    s
}

//! The 81 flam3 / Apophysis variations, as WGSL.
//!
//! Each snippet assigns `v` (vec2f) and must include the weight itself.
//! Symbols in scope: `p` (the affine-mapped point), `r`, `r2`, `theta`
//! (= atan2(p.x, p.y), flam3 convention), `phi` (= atan2(p.y, p.x)), `vw`,
//! affine coefficients `A..F`, parameters `P0..P5`, `rnd()`, `hash21()`,
//! `fmod()` (GLSL-style floored mod), `PI`, `EPS`.
//!
//! Every variation becomes its own WGSL function. The generic shader reaches
//! them through one `switch`; a specialised shader (built per genome
//! structure) calls them directly, which is what lets the compiler drop the
//! other eighty and keep register pressure down.

use std::collections::HashMap;
use std::sync::OnceLock;

pub const MAX_PARAMS: usize = 6;

#[derive(Clone, Copy, Debug)]
pub struct Param {
    pub name: &'static str,
    pub def: f64,
    pub min: f64,
    pub max: f64,
}

#[derive(Debug)]
pub struct Variation {
    pub id: usize,
    pub name: &'static str,
    pub params: Vec<Param>,
    pub wgsl: &'static str,
    pub tags: &'static str,
    /// A native 3D variation: its body reads `p3` and writes `v3`. Planar
    /// variations read `p` and write `v`, and pass depth through as `vw * z`.
    pub three_d: bool,
}

const PI: f64 = std::f64::consts::PI;

fn p(name: &'static str, def: f64, min: f64, max: f64) -> Param {
    Param { name, def, min, max }
}

fn build() -> Vec<Variation> {
    let mut v: Vec<Variation> = Vec::with_capacity(81);
    let mut add = |name: &'static str, params: Vec<Param>, wgsl: &'static str, tags: &'static str| {
        let id = v.len();
        let three_d = tags.contains("3d");
        v.push(Variation { id, name, params, wgsl, tags, three_d });
    };

    /* ---- 0 .. 20 : the classic set ---- */
    add("linear", vec![], "v = vw * p;", "basic");
    add("sinusoidal", vec![], "v = vw * sin(p);", "basic");
    add("spherical", vec![], "v = (vw / (r2 + EPS)) * p;", "basic");
    add("swirl", vec![], "let s = sin(r2); let c = cos(r2); v = vw * vec2f(s*p.x - c*p.y, c*p.x + s*p.y);", "basic");
    add("horseshoe", vec![], "let ir = vw/(r+EPS); v = ir * vec2f((p.x-p.y)*(p.x+p.y), 2.0*p.x*p.y);", "basic");
    add("polar", vec![], "v = vw * vec2f(theta/PI, r - 1.0);", "basic");
    add("handkerchief", vec![], "v = vw * r * vec2f(sin(theta+r), cos(theta-r));", "basic");
    add("heart", vec![], "v = vw * r * vec2f(sin(theta*r), -cos(theta*r));", "basic");
    add("disc", vec![], "let a = theta/PI; v = vw * a * vec2f(sin(PI*r), cos(PI*r));", "basic");
    add("spiral", vec![], "let ir = vw/(r+EPS); v = ir * vec2f(cos(theta)+sin(r), sin(theta)-cos(r));", "basic");
    add("hyperbolic", vec![], "v = vw * vec2f(sin(theta)/(r+EPS), cos(theta)*r);", "basic");
    add("diamond", vec![], "v = vw * vec2f(sin(theta)*cos(r), cos(theta)*sin(r));", "basic");
    add("ex", vec![], "let n0 = sin(theta+r); let n1 = cos(theta-r); let m0 = n0*n0*n0*r; let m1 = n1*n1*n1*r; v = vw*vec2f(m0+m1, m0-m1);", "basic");
    add("julia", vec![], "let a = theta*0.5 + select(PI, 0.0, rnd() < 0.5); let sr = sqrt(r); v = vw*sr*vec2f(cos(a), sin(a));", "basic");
    add("bent", vec![], "var q = p; if (q.x < 0.0) { q.x *= 2.0; } if (q.y < 0.0) { q.y *= 0.5; } v = vw*q;", "basic");
    add("waves", vec![], "let dx = C*C+EPS; let dy = F*F+EPS; v = vw*vec2f(p.x + B*sin(p.y/dx), p.y + E*sin(p.x/dy));", "affine");
    add("fisheye", vec![], "let ir = vw*2.0/(r+1.0); v = ir*vec2f(p.y, p.x);", "basic");
    add("popcorn", vec![], "v = vw*vec2f(p.x + C*sin(tan(3.0*p.y)), p.y + F*sin(tan(3.0*p.x)));", "affine");
    add("exponential", vec![], "let dx = exp(p.x-1.0); let dy = PI*p.y; v = vw*dx*vec2f(cos(dy), sin(dy));", "basic");
    add("power", vec![], "let st = sin(theta); let ct = cos(theta); let pw = pow(max(r,EPS), st); v = vw*pw*vec2f(ct, st);", "basic");
    add("cosine", vec![], "v = vw*vec2f(cos(PI*p.x)*cosh(p.y), -sin(PI*p.x)*sinh(p.y));", "basic");

    /* ---- 21 .. 48 : parameterised classics ---- */
    add("rings", vec![], "let dx = C*C+EPS; let rr = fmod(r+dx, 2.0*dx) - dx + r*(1.0-dx); v = vw*rr*vec2f(cos(theta), sin(theta));", "affine");
    add("fan", vec![], "let dx = PI*(C*C+EPS); let dy = F; let dx2 = 0.5*dx; let a = select(theta+dx2, theta-dx2, fmod(theta+dy, dx) > dx2); v = vw*r*vec2f(cos(a), sin(a));", "affine");
    add("blob", vec![p("low", 0.2, -2.0, 2.0), p("high", 1.2, -2.0, 2.0), p("waves", 4.0, -10.0, 10.0)],
        "let rr = r*(P0 + (P1-P0)*0.5*(sin(P2*theta)+1.0)); v = vw*rr*vec2f(sin(theta), cos(theta));", "");
    add("pdj", vec![p("a", 1.5, -4.0, 4.0), p("b", -2.0, -4.0, 4.0), p("c", 1.0, -4.0, 4.0), p("d", -1.5, -4.0, 4.0)],
        "v = vw*vec2f(sin(P0*p.y) - cos(P1*p.x), sin(P2*p.x) - cos(P3*p.y));", "");
    add("fan2", vec![p("x", 0.5, -2.0, 2.0), p("y", 1.2, -2.0, 2.0)],
        "let dx = PI*(P0*P0+EPS); let dx2 = 0.5*dx; let t = theta + P1 - dx*floor((theta+P1)/dx); let a = select(theta+dx2, theta-dx2, t > dx2); v = vw*r*vec2f(sin(a), cos(a));", "");
    add("rings2", vec![p("val", 0.6, -2.0, 2.0)],
        "let dx = P0*P0+EPS; let rr = r - 2.0*dx*floor((r+dx)/(2.0*dx)) + r*(1.0-dx); v = vw*rr*vec2f(sin(theta), cos(theta));", "");
    add("eyefish", vec![], "v = (vw*2.0/(r+1.0))*p;", "basic");
    add("bubble", vec![], "v = (vw*4.0/(r2+4.0))*p;", "basic");
    add("cylinder", vec![], "v = vw*vec2f(sin(p.x), p.y);", "basic");
    add("perspective", vec![p("angle", 0.62, 0.0, 1.0), p("dist", 1.5, -5.0, 5.0)],
        "let ang = P0*PI*0.5; let vs = sin(ang); let vfc = P1*cos(ang); let den = P1 - p.y*vs; let t = vw/select(den, EPS, abs(den) < EPS); v = t*vec2f(P1*p.x, vfc*p.y);", "");
    add("noise", vec![], "let rr = rnd(); let a = rnd()*2.0*PI; v = vw*rr*vec2f(cos(a)*p.x, sin(a)*p.y);", "random");
    add("julian", vec![p("power", 2.0, -10.0, 10.0), p("dist", 1.0, -4.0, 4.0)],
        "let pw = select(P0, 1.0, abs(P0) < 0.5); let t = floor(abs(pw)*rnd()); let a = (phi + 2.0*PI*t)/pw; let rr = pow(max(r,EPS), P1/pw); v = vw*rr*vec2f(cos(a), sin(a));", "random");
    add("juliascope", vec![p("power", 3.0, -10.0, 10.0), p("dist", 1.0, -4.0, 4.0)],
        "let pw = select(P0, 1.0, abs(P0) < 0.5); let t = floor(abs(pw)*rnd()); var a: f32; if (fmod(t, 2.0) < 0.5) { a = (2.0*PI*t + phi)/pw; } else { a = (2.0*PI*t - phi)/pw; } let rr = pow(max(r,EPS), P1/pw); v = vw*rr*vec2f(cos(a), sin(a));", "random");
    add("blur", vec![], "let rr = vw*rnd(); let a = rnd()*2.0*PI; v = rr*vec2f(cos(a), sin(a));", "random");
    add("gaussian_blur", vec![], "let rr = vw*(rnd()+rnd()+rnd()+rnd()-2.0); let a = rnd()*2.0*PI; v = rr*vec2f(cos(a), sin(a));", "random");
    add("radial_blur", vec![p("angle", 0.5, -1.0, 1.0)],
        "let ang = P0*PI*0.5; let spin = vw*sin(ang); let zm = vw*cos(ang); let rg = rnd()+rnd()+rnd()+rnd()-2.0; let a = phi + spin*rg; let rz = zm*rg - 1.0; v = vec2f(r*cos(a) + rz*p.x, r*sin(a) + rz*p.y);", "random");
    add("pie", vec![p("slices", 6.0, 1.0, 32.0), p("rotation", 0.0, -PI, PI), p("thickness", 0.5, 0.0, 1.0)],
        "let sl = max(P0, 1.0); let t = floor(rnd()*sl + 0.5); let a = P1 + 2.0*PI*(t + rnd()*P2)/sl; let rr = vw*rnd(); v = rr*vec2f(cos(a), sin(a));", "random");
    add("ngon", vec![p("power", 3.0, -5.0, 5.0), p("sides", 5.0, 1.0, 16.0), p("corners", 2.0, -5.0, 5.0), p("circle", 1.0, -5.0, 5.0)],
        "let sides = max(P1, 1.0); let rf = 2.0*PI/sides; let rfac = pow(max(r,EPS), P0) + EPS; var b = phi - rf*floor(phi/rf); if (b > rf*0.5) { b -= rf; } let amp = (P2*(1.0/(cos(b)+EPS) - 1.0) + P3)/rfac; v = vw*amp*p;", "");
    add("curl", vec![p("c1", 0.2, -3.0, 3.0), p("c2", 0.1, -3.0, 3.0)],
        "let re = 1.0 + P0*p.x + P1*(p.x*p.x - p.y*p.y); let im = P0*p.y + 2.0*P1*p.x*p.y; let dd = vw/(re*re + im*im + EPS); v = dd*vec2f(p.x*re + p.y*im, p.y*re - p.x*im);", "");
    add("rectangles", vec![p("x", 0.6, -3.0, 3.0), p("y", 0.6, -3.0, 3.0)],
        "let x = select((2.0*floor(p.x/P0)+1.0)*P0 - p.x, p.x, abs(P0) < EPS); let y = select((2.0*floor(p.y/P1)+1.0)*P1 - p.y, p.y, abs(P1) < EPS); v = vw*vec2f(x, y);", "");
    add("arch", vec![], "let a = rnd()*vw*PI; let sa = sin(a); let ca = cos(a); v = vw*vec2f(sa, sa*sa/select(ca, EPS, abs(ca) < EPS));", "random");
    add("tangent", vec![], "let cy = cos(p.y); v = vw*vec2f(sin(p.x)/select(cy, EPS, abs(cy) < EPS), tan(p.y));", "basic");
    add("square", vec![], "let r0 = rnd(); let r1 = rnd(); v = vw*vec2f(r0-0.5, r1-0.5);", "random");
    add("rays", vec![], "let a = vw*rnd()*PI; let rr = vw/(r2+EPS); let tr = tan(a)*rr; v = tr*vec2f(cos(p.x), sin(p.y));", "random");
    add("blade", vec![], "let rr = rnd()*vw*r; let sb = sin(rr); let cb = cos(rr); v = vw*p.x*vec2f(cb+sb, cb-sb);", "random");
    add("secant2", vec![], "let cr = cos(vw*r); let ic = 1.0/select(cr, EPS, abs(cr) < EPS); let yy = select(ic - 1.0, ic + 1.0, cr < 0.0); v = vec2f(vw*p.x, vw*yy);", "");
    add("twintrian", vec![], "let rr = rnd()*vw*r; let sb = sin(rr); let cb = cos(rr); let l2 = sb*sb; let dd = select(log(max(l2, 1e-30))*0.43429448 + cb, -30.0, l2 < 1e-20); v = vw*p.x*vec2f(dd, dd - sb*PI);", "random");
    add("cross", vec![], "let ss = p.x*p.x - p.y*p.y; let dd = vw*sqrt(1.0/(ss*ss + EPS)); v = dd*p;", "basic");

    /* ---- 49+ : extended set ---- */
    add("disc2", vec![p("rot", 0.3, -3.0, 3.0), p("twist", 0.5, -3.0, 3.0)],
        "let rotp = P0*PI; let add = P1; let sa = sin(add); let ca = cos(add) - 1.0; let t = rotp*(p.x+p.y); let sr = sin(t); let cr = cos(t); let rr = vw*theta/PI; v = vec2f((sr*ca + cr*sa)*rr, (cr*ca - sr*sa)*rr);", "");
    add("flower", vec![p("petals", 6.0, -12.0, 12.0), p("holes", 0.3, -2.0, 2.0)],
        "let rr = (rnd() - P1)*cos(P0*phi); let dd = vw*rr/(r+EPS); v = dd*p;", "random");
    add("conic", vec![p("holes", 0.3, -2.0, 2.0), p("eccentricity", 1.0, -3.0, 3.0)],
        "let ct = p.x/(r+EPS); let dd = vw*(rnd()-P0)*P1/(1.0 + P1*ct + EPS)/(r+EPS); v = dd*p;", "random");
    add("parabola", vec![p("height", 0.5, -3.0, 3.0), p("width", 0.5, -3.0, 3.0)],
        "let sr = sin(r); let cr = cos(r); let r0 = rnd(); let r1 = rnd(); v = vec2f(P0*vw*sr*sr*r0, P1*vw*cr*r1);", "random");
    add("bent2", vec![p("x", 1.3, -3.0, 3.0), p("y", 0.6, -3.0, 3.0)],
        "var q = p; if (q.x < 0.0) { q.x *= P0; } if (q.y < 0.0) { q.y *= P1; } v = vw*q;", "");
    add("bipolar", vec![p("shift", 0.0, -2.0, 2.0)],
        "let x2 = 2.0*p.x; let ps = -PI*0.5*P0; var yy = 0.5*atan2(2.0*p.y, r2 - 1.0) + ps; if (yy > PI*0.5) { yy -= PI; } else if (yy < -PI*0.5) { yy += PI; } let f2 = r2 + 1.0; let g = f2 - x2; if (g < EPS) { v = vec2f(0.0); } else { v = vw*vec2f(0.25*2.0/PI*log((f2+x2)/g), 2.0/PI*yy); }", "");
    add("boarders", vec![],
        "let rx = floor(p.x+0.5); let ry = floor(p.y+0.5); let ox = p.x - rx; let oy = p.y - ry; if (rnd() >= 0.75) { v = vw*vec2f(rx + ox*0.5, ry + oy*0.5); } else { if (abs(ox) >= abs(oy)) { var s = sign(ox); if (s == 0.0) { s = 1.0; } v = vw*vec2f(rx + 0.5*ox + 0.25*s, ry + 0.5*oy + 0.25*oy/select(ox, EPS*s, abs(ox) < EPS)); } else { var s = sign(oy); if (s == 0.0) { s = 1.0; } v = vw*vec2f(rx + 0.5*ox + 0.25*ox/select(oy, EPS*s, abs(oy) < EPS), ry + 0.5*oy + 0.25*s); } }", "random");
    add("butterfly", vec![],
        "let wx = vw*1.30294003; let y2 = p.y*2.0; let ss = sqrt(abs(p.x*p.y)/(EPS + p.x*p.x + y2*y2)); v = wx*ss*vec2f(p.x, y2);", "");
    add("cell", vec![p("size", 0.6, 0.05, 4.0)],
        "let sz = select(P0, 1.0, abs(P0) < EPS); var ix = floor(p.x/sz); var iy = floor(p.y/sz); let dx = p.x - ix*sz; let dy = p.y - iy*sz; if (iy >= 0.0) { if (ix >= 0.0) { iy *= 2.0; ix *= 2.0; } else { iy *= 2.0; ix = -(2.0*ix + 1.0); } } else { if (ix >= 0.0) { iy = -(2.0*iy + 1.0); ix *= 2.0; } else { iy = -(2.0*iy + 1.0); ix = -(2.0*ix + 1.0); } } v = vw*vec2f(dx + ix*sz, -(dy + iy*sz));", "");
    add("cpow", vec![p("r", 1.0, -3.0, 3.0), p("i", 0.1, -3.0, 3.0), p("power", 2.0, -6.0, 6.0)],
        "let pw = select(P2, 1.0, abs(P2) < EPS); let lnr = 0.5*log(r2 + EPS); let va = 2.0*PI/pw; let vc = P0/pw; let vd = P1/pw; let ang = vc*phi + vd*lnr + va*floor(pw*rnd()); let m = vw*exp(vc*lnr - vd*phi); v = m*vec2f(cos(ang), sin(ang));", "random");
    add("curve", vec![p("xamp", 0.5, -3.0, 3.0), p("yamp", 0.5, -3.0, 3.0), p("xlen", 1.0, 0.05, 4.0), p("ylen", 1.0, 0.05, 4.0)],
        "let px = max(P2*P2, 1e-6); let py = max(P3*P3, 1e-6); v = vw*vec2f(p.x + P0*exp(-p.y*p.y/px), p.y + P1*exp(-p.x*p.x/py));", "");
    add("edisc", vec![],
        "let t = r2 + 1.0; let x2 = 2.0*p.x; let a1 = sqrt(max(t+x2, 0.0)); let b1 = sqrt(max(t-x2, 0.0)); let xmax = max((a1+b1)*0.5, 1.0); let lg = log(xmax + sqrt(max(xmax*xmax - 1.0, 0.0))); let ac = -acos(clamp(p.x/xmax, -1.0, 1.0)); let w = vw/11.57034632; var snv = sin(lg); let csv = cos(lg); if (p.y > 0.0) { snv = -snv; } v = w*vec2f(cosh(ac)*csv, sinh(ac)*snv);", "");
    add("elliptic", vec![],
        "let t = r2 + 1.0; let x2 = 2.0*p.x; let xmax = 0.5*(sqrt(max(t+x2, 0.0)) + sqrt(max(t-x2, 0.0))); let a = p.x/max(xmax, EPS); let b0 = 1.0 - a*a; let s0 = xmax - 1.0; let w = vw/(PI*0.5); let b = sqrt(max(b0, 0.0)); let ssx = sqrt(max(s0, 0.0)); let yy = w*log(xmax + ssx); v = vec2f(w*atan2(a, b), select(-yy, yy, p.y > 0.0));", "");
    add("escher", vec![p("beta", 0.3, -PI, PI)],
        "let lnr = 0.5*log(r2 + EPS); let c2 = 0.5*(1.0 + cos(P0)); let d2 = 0.5*sin(P0); let m = vw*exp(c2*lnr - d2*phi); let n = c2*phi + d2*lnr; v = m*vec2f(cos(n), sin(n));", "");
    add("foci", vec![],
        "let ex = exp(clamp(p.x, -20.0, 20.0)); var tmp = 0.5*(ex + 1.0/ex) - cos(p.y); tmp = vw/max(tmp, EPS); v = vec2f(0.5*(ex - 1.0/ex)*tmp, sin(p.y)*tmp);", "");
    add("lazysusan", vec![p("spin", 0.6, -PI, PI), p("twist", 0.3, -3.0, 3.0), p("space", 0.4, -3.0, 3.0), p("x", 0.0, -2.0, 2.0), p("y", 0.0, -2.0, 2.0)],
        "let x = p.x - P3; let y = p.y + P4; let rr = sqrt(x*x + y*y); if (rr < vw) { let a = atan2(y, x) + P0 + P1*(vw - rr); let rw = vw*rr; v = vec2f(rw*cos(a) + P3, rw*sin(a) - P4); } else { let rw = vw*(1.0 + P2/(rr + EPS)); v = vec2f(rw*x + P3, rw*y - P4); }", "");
    add("loonie", vec![],
        "let w2 = vw*vw; if (r2 < w2 && r2 > EPS) { let ff = sqrt(w2/r2 - 1.0); v = ff*vw*p; } else { v = vw*p; }", "");
    add("modulus", vec![p("x", 0.6, 0.05, 3.0), p("y", 0.6, 0.05, 3.0)],
        "let xr = 2.0*P0; let yr = 2.0*P1; var x: f32; var y: f32; if (p.x > P0) { x = -P0 + fmod(p.x + P0, xr); } else if (p.x < -P0) { x = P0 - fmod(P0 - p.x, xr); } else { x = p.x; } if (p.y > P1) { y = -P1 + fmod(p.y + P1, yr); } else if (p.y < -P1) { y = P1 - fmod(P1 - p.y, yr); } else { y = p.y; } v = vw*vec2f(x, y);", "");
    add("oscilloscope", vec![p("separation", 0.6, -3.0, 3.0), p("frequency", 3.0, -20.0, 20.0), p("amplitude", 1.0, -3.0, 3.0), p("damping", 0.0, 0.0, 4.0)],
        "var t: f32; if (P3 == 0.0) { t = P2*cos(P1*p.x) + P0; } else { t = P2*exp(-abs(p.x)*P3)*cos(P1*p.x) + P0; } v = select(vw*p, vw*vec2f(p.x, -p.y), abs(p.y) <= t);", "");
    add("polar2", vec![], "let pv = vw/PI; v = vec2f(pv*theta, pv*0.5*log(r2 + EPS));", "");
    add("popcorn2", vec![p("x", 0.1, -2.0, 2.0), p("y", 0.1, -2.0, 2.0), p("c", 3.0, -6.0, 6.0)],
        "v = vw*vec2f(p.x + P0*sin(tan(p.y*P2)), p.y + P1*sin(tan(p.x*P2)));", "");
    add("scry", vec![], "let t = r2; let dd = 1.0/(r*(t + 1.0/(vw + EPS)) + EPS); v = dd*p;", "");
    add("separation", vec![p("x", 0.5, -3.0, 3.0), p("xinside", 0.2, -3.0, 3.0), p("y", 0.5, -3.0, 3.0), p("yinside", 0.2, -3.0, 3.0)],
        "let sx = P0*P0; let sy = P2*P2; let x = select(-vw*(sqrt(p.x*p.x + sx) + p.x*P1), vw*(sqrt(p.x*p.x + sx) - p.x*P1), p.x > 0.0); let y = select(-vw*(sqrt(p.y*p.y + sy) + p.y*P3), vw*(sqrt(p.y*p.y + sy) - p.y*P3), p.y > 0.0); v = vec2f(x, y);", "");
    add("split", vec![p("xsize", 0.5, -3.0, 3.0), p("ysize", 0.5, -3.0, 3.0)],
        "let x = select(-vw*p.x, vw*p.x, cos(p.y*P1*PI) >= 0.0); let y = select(-vw*p.y, vw*p.y, cos(p.x*P0*PI) >= 0.0); v = vec2f(x, y);", "");
    add("stripes", vec![p("space", 0.4, 0.0, 1.0), p("warp", 0.5, -3.0, 3.0)],
        "let rx = floor(p.x + 0.5); let ox = p.x - rx; v = vw*vec2f(ox*(1.0 - P0) + rx, p.y + ox*ox*P1);", "");
    add("wedge", vec![p("angle", 0.6, -PI, PI), p("hole", 0.0, -2.0, 2.0), p("count", 3.0, 1.0, 16.0), p("swirl", 0.2, -3.0, 3.0)],
        "let cnt = max(P2, 1.0); var a = phi + P3*r; let c = floor((cnt*a + PI)/(2.0*PI)); let cf = 1.0 - P0*cnt/(2.0*PI); a = a*cf + c*P0; let rr = vw*(r + P1); v = rr*vec2f(cos(a), sin(a));", "");
    add("whorl", vec![p("inside", 0.4, -3.0, 3.0), p("outside", 0.6, -3.0, 3.0)],
        "let dn = vw - r; let a = phi + select(P1, P0, r < vw)/select(dn, EPS, abs(dn) < EPS); v = vw*r*vec2f(cos(a), sin(a));", "");
    add("waves2", vec![p("freqx", 2.0, -8.0, 8.0), p("freqy", 2.0, -8.0, 8.0), p("scalex", 0.3, -3.0, 3.0), p("scaley", 0.3, -3.0, 3.0)],
        "v = vw*vec2f(p.x + P2*sin(p.y*P0), p.y + P3*sin(p.x*P1));", "");
    add("exblur", vec![p("radius", 0.15, 0.0, 1.0)],
        "let rr = P0*(rnd()+rnd()+rnd()+rnd()-2.0)*0.5; let a = rnd()*2.0*PI; v = vw*(p + rr*vec2f(cos(a), sin(a)));", "random");
    add("hypertile", vec![p("p", 3.0, 3.0, 12.0), p("q", 7.0, 3.0, 12.0), p("n", 0.0, 0.0, 8.0)],
        "let pp = max(P0, 3.0); let qq = max(P1, 3.0); let cph = cos(PI/pp); let cqh = cos(PI/qq); let den = max(1.0 - cph*cph - cqh*cqh, 1e-6); let rr = sqrt(max((cph*cph + cqh*cqh - 1.0)/den + 1e-9, 0.0)); let a = 2.0*PI*P2/pp; let re = rr*cos(a); let im = rr*sin(a); let dx = 1.0 + re*p.x - im*p.y; let dy = re*p.y + im*p.x; let dd = vw/max(dx*dx + dy*dy, EPS); v = dd*vec2f((p.x+re)*dx + (p.y+im)*dy, (p.y+im)*dx - (p.x+re)*dy);", "");
    add("crackle", vec![p("scale", 1.0, 0.1, 4.0), p("jitter", 0.5, 0.0, 2.0)],
        "let cellp = floor(p*P0); var best = 1e9; var bo = vec2f(0.0); for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) { let g = cellp + vec2f(f32(i), f32(j)); let o = vec2f(hash21(g), hash21(g + 17.3)); let pt = (g + 0.5 + (o - 0.5)*P1)/P0; let d = distance(p, pt); if (d < best) { best = d; bo = pt; } } } v = vw*(bo + (p - bo)*0.35);", "");
    add("super_shape", vec![p("rnd", 0.2, 0.0, 1.0), p("m", 5.0, 0.0, 12.0), p("n1", 1.0, -6.0, 6.0), p("n2", 1.0, -6.0, 6.0), p("n3", 1.0, -6.0, 6.0), p("holes", 0.0, -2.0, 2.0)],
        "let pm4 = P1/4.0; let pneg = -1.0/max(P2, 1e-3); let th = pm4*theta + PI*0.25; let t1 = pow(abs(cos(th)), P3); let t2 = pow(abs(sin(th)), P4); let rr = pow(max(t1+t2, 1e-6), pneg); let rmix = (P0*rnd() + (1.0-P0)*r) - P5; let dd = vw*rmix*rr/(r+EPS); v = dd*p;", "random");

    /* ---- native 3D: bodies read p3 and write v3 ---- */
    add("spherical3D", vec![], "v3 = (vw / (dot(p3, p3) + EPS)) * p3;", "3d");
    add("julia3D", vec![p("power", 2.0, 2.0, 6.0)],
        "let pw = max(round(P0), 2.0); let zz = p3.z / pw; let r2d = p3.x*p3.x + p3.y*p3.y; let cp = (1.0/pw - 1.0)*0.5; let rr = vw * pow(r2d + zz*zz + EPS, cp); let rx = rr * sqrt(r2d); let k = floor(rnd() * pw); let ang = (atan2(p3.y, p3.x) + 2.0*PI*k) / pw; v3 = vec3f(rx*cos(ang), rx*sin(ang), rr*zz);", "3d");
    add("bubble3D", vec![],
        "let rr = dot(p3.xy, p3.xy)*0.25 + 1.0; let t = vw/rr; v3 = vec3f(t*p3.x, t*p3.y, vw*(2.0/rr - 1.0));", "3d");
    add("hemisphere", vec![],
        "let t = vw / sqrt(dot(p3.xy, p3.xy) + 1.0); v3 = vec3f(p3.x*t, p3.y*t, t);", "3d");
    add("blur3D", vec![],
        "let gr = vw*(rnd()+rnd()+rnd()+rnd()-2.0); let u = rnd()*2.0 - 1.0; let a = rnd()*2.0*PI; let sq = sqrt(max(0.0, 1.0 - u*u)); v3 = gr*vec3f(sq*cos(a), sq*sin(a), u);", "3d random");
    add("sinusoidal3D", vec![], "v3 = vw*sin(p3);", "3d");
    add("tube", vec![], "v3 = vw*vec3f(sin(p3.x), p3.y, cos(p3.x));", "3d");
    add("twist3D", vec![p("twist", 1.5, -6.0, 6.0)],
        "let a = P0*p3.z; let ca = cos(a); let sa = sin(a); v3 = vw*vec3f(p3.x*ca - p3.y*sa, p3.x*sa + p3.y*ca, p3.z);", "3d");
    // depth only: these add to z and leave the plane to the other variations
    add("zcone", vec![], "v3 = vec3f(0.0, 0.0, vw*length(p3.xy));", "3d z-only");
    add("zwave", vec![p("freq", 3.0, 0.2, 12.0)], "v3 = vec3f(0.0, 0.0, vw*sin(P0*length(p3.xy)));", "3d z-only");
    v
}

/// Native 3D variations that shape the plane as well as depth.
/// (blur3D is left out of random sheep: at any weight it turns them to fog.)
pub const SOLID_3D: &[&str] = &["spherical3D", "julia3D", "bubble3D", "hemisphere", "sinusoidal3D", "tube", "twist3D"];
/// Variations that only add depth.
pub const Z_ONLY: &[&str] = &["zcone", "zwave"];

/// One variation as a WGSL function of a 3D point.
pub fn wgsl_fn(v: &Variation) -> String {
    let head = format!(
        "fn var_{id}(p3: vec3f, vw: f32, P0: f32, P1: f32, P2: f32, P3: f32, P4: f32, P5: f32, A: f32, B: f32, C: f32, D: f32, E: f32, F: f32) -> vec3f {{\n  ",
        id = v.id
    );
    if v.three_d {
        format!("{head}var v3 = vec3f(0.0);\n  {body}\n  return v3;\n}} // {name}\n", body = v.wgsl, name = v.name)
    } else {
        format!(
            "{head}let p = p3.xy; let r2 = vR2; let r = vR; let theta = vTheta; let phi = vPhi;\n  var v = vec2f(0.0);\n  {body}\n  return vec3f(v, vw * p3.z);\n}} // {name}\n",
            body = v.wgsl,
            name = v.name
        )
    }
}

pub fn list() -> &'static [Variation] {
    static LIST: OnceLock<Vec<Variation>> = OnceLock::new();
    LIST.get_or_init(build)
}

pub fn by_name(name: &str) -> Option<&'static Variation> {
    static MAP: OnceLock<HashMap<&'static str, usize>> = OnceLock::new();
    let map = MAP.get_or_init(|| list().iter().map(|v| (v.name, v.id)).collect());
    map.get(name).map(|&i| &list()[i])
}

pub fn id_of(name: &str) -> usize {
    by_name(name).map(|v| v.id).unwrap_or(0)
}

pub fn defaults(id: usize) -> [f64; 6] {
    let mut out = [0.0; 6];
    if let Some(v) = list().get(id) {
        for (k, pd) in v.params.iter().enumerate().take(MAX_PARAMS) {
            out[k] = pd.def;
        }
    }
    out
}

/// Variations that behave well as the sole/dominant variation of an xform.
pub const TAME: &[&str] = &[
    "linear", "sinusoidal", "spherical", "swirl", "horseshoe", "polar", "handkerchief", "heart", "disc", "spiral",
    "hyperbolic", "diamond", "ex", "julia", "bent", "waves", "fisheye", "popcorn", "exponential", "power", "cosine",
    "rings", "fan", "blob", "pdj", "fan2", "rings2", "eyefish", "bubble", "cylinder", "noise", "julian",
    "juliascope", "ngon", "curl", "rectangles", "arch", "tangent", "square", "rays", "blade", "secant2", "cross",
    "disc2", "flower", "conic", "parabola", "bent2", "bipolar", "butterfly", "cell", "cpow", "curve", "edisc",
    "elliptic", "escher", "foci", "loonie", "modulus", "oscilloscope", "polar2", "popcorn2", "scry", "separation",
    "split", "stripes", "wedge", "whorl", "waves2", "hypertile", "super_shape",
];

/// WGSL: one function per variation, plus the generic switch dispatcher.
pub fn wgsl_library() -> String {
    let mut s = String::with_capacity(32 * 1024);
    for v in list() {
        s.push_str(&wgsl_fn(v));
    }
    s.push_str(
        "fn apply_variation(vid: u32, p: vec3f, vw: f32, pa: vec4f, pb: vec4f, a0: vec4f, a1: vec4f) -> vec3f {\n  switch vid {\n",
    );
    for v in list() {
        s.push_str(&format!(
            "    case {id}u: {{ return var_{id}(p, vw, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w, a0.x, a0.y, a0.z, a0.w, a1.x, a1.y); }}\n",
            id = v.id
        ));
    }
    s.push_str("    default: { return vw * p; }\n  }\n}\n");
    s
}

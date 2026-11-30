//! Deterministic colour palettes for sheep.

use crate::rng::{PalRng, Uniform};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Stop {
    pub p: f64,
    pub c: [f64; 3],
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Palette {
    pub mode: String,
    pub preset: Option<String>,
    pub seed: u32,
    /// When present (and at least two), overrides `mode`.
    pub stops: Option<Vec<Stop>>,
    pub rotate: f64,
    pub hue_shift: f64,
    pub saturation: f64,
    pub value: f64,
    pub contrast: f64,
    pub reverse: bool,
    pub smooth: bool,
}

pub const PRESETS: &[(&str, &[&str])] = &[
    ("ember", &["#050208", "#3d0a1e", "#a11d33", "#f26522", "#ffd166", "#fff6e0"]),
    ("deep sea", &["#01050f", "#032b44", "#046d8b", "#309292", "#8cd790", "#f2f7c4"]),
    ("aurora", &["#02030a", "#123c69", "#12b886", "#8ce99a", "#e599f7", "#ffffff"]),
    ("magma", &["#000004", "#2c115f", "#721f81", "#b73779", "#f1605d", "#feb078", "#fcfdbf"]),
    ("viridis", &["#440154", "#414487", "#2a788e", "#22a884", "#7ad151", "#fde725"]),
    ("twilight", &["#0d0221", "#2c0735", "#6a2c70", "#b83b5e", "#f08a5d", "#f9ed69"]),
    ("neon", &["#03001e", "#7303c0", "#ec38bc", "#fdeff9", "#00f5d4", "#00bbf9"]),
    ("gold leaf", &["#0b0700", "#3b2507", "#8a5a1d", "#d4a04a", "#f7e2a1", "#fffdf5"]),
    ("ice", &["#00030d", "#062c4b", "#1b6ca8", "#57c5f7", "#b8f1ff", "#ffffff"]),
    ("blood orange", &["#0a0000", "#3d0000", "#8c1c13", "#bf4342", "#e7d7c1", "#f5f0e1"]),
    ("jade", &["#001410", "#013220", "#0f7b5f", "#4ecca3", "#b8f2e6", "#f6fff8"]),
    ("ultraviolet", &["#05010f", "#1a0b3d", "#4b1d8f", "#8a4fff", "#c9a7ff", "#f2e9ff"]),
    ("sunset strip", &["#0f0326", "#451952", "#a91d3a", "#f26b0f", "#fcdc94", "#fff8e7"]),
    ("monochrome", &["#000000", "#2b2b2b", "#6e6e6e", "#b4b4b4", "#ffffff"]),
    ("sepia", &["#0c0803", "#33230f", "#6b4b26", "#a97c50", "#d9bb92", "#f4ead6"]),
    ("cyberpunk", &["#010b13", "#0b3954", "#087e8b", "#ff5a5f", "#ffdd4a", "#f5f5f5"]),
    ("peacock", &["#02111b", "#0b3948", "#0f7173", "#2bc4a9", "#d8e4e8", "#f0efeb"]),
    ("candy", &["#12002e", "#5b0e8b", "#e5289e", "#ff8ac6", "#ffe0ef", "#ffffff"]),
    ("forest floor", &["#050a03", "#1b3009", "#41601b", "#7d9a3c", "#c3c98a", "#efe9c4"]),
    ("plasma", &["#0d0887", "#6a00a8", "#b12a90", "#e16462", "#fca636", "#f0f921"]),
    ("inferno", &["#000004", "#420a68", "#932667", "#dd513a", "#fca50a", "#fcffa4"]),
    ("nebula", &["#01000e", "#160a3a", "#4a1e8c", "#9d3bd6", "#ff7bc4", "#ffe8f6"]),
    ("copper", &["#0a0403", "#331810", "#7a3b23", "#c26b3d", "#e8a87c", "#f8e3cf"]),
    ("arctic dusk", &["#050914", "#152238", "#2f4b7c", "#6e93c4", "#bcd4e6", "#f2f6fb"]),
    ("poison", &["#020a02", "#0d2818", "#1f7a3a", "#8fd14f", "#e4ff5c", "#fbffe4"]),
    ("rose quartz", &["#12060c", "#3d1128", "#7d2a4d", "#c76b8b", "#f0b8c4", "#fff0f3"]),
    ("oil slick", &["#000000", "#12263a", "#06bcc1", "#c5d8d1", "#f4d35e", "#ee964b"]),
    ("ash", &["#08080a", "#1f2124", "#4a4e54", "#8e949c", "#c8ced6", "#eef1f5"]),
    ("volcanic", &["#000000", "#1a0000", "#5c0a0a", "#c1272d", "#f7931e", "#fff200", "#ffffff"]),
    ("seafoam", &["#03110f", "#0b2f2a", "#1f6f5c", "#5cc8a0", "#b8e6d0", "#f2fff9"]),
];

pub const GEN_MODES: &[&str] = &["preset", "hue-walk", "complementary", "triadic", "analogous", "mono", "random-smooth"];

pub fn preset_names() -> impl Iterator<Item = &'static str> {
    PRESETS.iter().map(|p| p.0)
}

fn preset(name: &str) -> Option<&'static [&'static str]> {
    PRESETS.iter().find(|p| p.0 == name).map(|p| p.1)
}

pub fn hex2rgb(h: &str) -> [f64; 3] {
    let n = u32::from_str_radix(h.trim_start_matches('#'), 16).unwrap_or(0);
    [((n >> 16) & 255) as f64 / 255.0, ((n >> 8) & 255) as f64 / 255.0, (n & 255) as f64 / 255.0]
}

pub fn hsv2rgb(h: f64, s: f64, v: f64) -> [f64; 3] {
    let h = ((h % 1.0) + 1.0) % 1.0;
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match (i as i64).rem_euclid(6) {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

pub fn rgb2hsv(c: [f64; 3]) -> [f64; 3] {
    let [r, g, b] = c;
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let mut h = 0.0;
    if d > 0.0 {
        h = if mx == r {
            ((g - b) / d) % 6.0
        } else if mx == g {
            (b - r) / d + 2.0
        } else {
            (r - g) / d + 4.0
        };
        h /= 6.0;
        if h < 0.0 {
            h += 1.0;
        }
    }
    [h, if mx == 0.0 { 0.0 } else { d / mx }, mx]
}

impl Palette {
    pub fn default_for(seed: u32) -> Palette {
        let names: Vec<&str> = preset_names().collect();
        let idx = ((seed as i32).unsigned_abs() as usize) % names.len();
        Palette {
            mode: "preset".into(),
            preset: Some(names[idx].to_string()),
            seed: if seed == 0 { 12345 } else { seed },
            stops: None,
            rotate: 0.0,
            hue_shift: 0.0,
            saturation: 1.0,
            value: 1.0,
            contrast: 1.0,
            reverse: false,
            smooth: true,
        }
    }

    pub fn random(rnd: &mut impl Uniform) -> Palette {
        let mut mode = GEN_MODES[(rnd.uniform() * GEN_MODES.len() as f64).floor() as usize];
        if rnd.uniform() < 0.45 {
            mode = "preset";
        }
        let s0 = (rnd.uniform() * 1e9).floor();
        let mut p = Palette::default_for(s0 as u32);
        p.mode = mode.into();
        p.seed = (rnd.uniform() * 1e9).floor() as u32;
        let names: Vec<&str> = preset_names().collect();
        p.preset = Some(names[(rnd.uniform() * names.len() as f64).floor() as usize].to_string());
        p.stops = None;
        p.rotate = if rnd.uniform() < 0.3 { rnd.uniform() } else { 0.0 };
        p.reverse = rnd.uniform() < 0.25;
        p
    }

    /// Build the stop list for this descriptor (ignores `stops`).
    pub fn make_stops(&self) -> Vec<Stop> {
        let mut rnd = PalRng::new(self.seed);
        let mut stops = Vec::new();
        match self.mode.as_str() {
            "preset" => {
                let hs = self
                    .preset
                    .as_deref()
                    .and_then(preset)
                    .unwrap_or_else(|| PRESETS[(rnd.next() * PRESETS.len() as f64).floor() as usize].1);
                let n = hs.len();
                for (i, h) in hs.iter().enumerate() {
                    stops.push(Stop { p: i as f64 / (n - 1) as f64, c: hex2rgb(h) });
                }
            }
            "hue-walk" => {
                let n = 4 + (rnd.next() * 5.0).floor() as usize;
                let mut h = rnd.next();
                let step = rnd.next() * 0.5 - 0.25;
                for i in 0..n {
                    h += step / n as f64 + (rnd.next() - 0.5) * 0.06;
                    let s = 0.45 + rnd.next() * 0.55;
                    let vv = 0.12 + 0.88 * (i as f64 / (n - 1) as f64);
                    stops.push(Stop { p: i as f64 / (n - 1) as f64, c: hsv2rgb(h, s, vv) });
                }
            }
            "complementary" => {
                let h0 = rnd.next();
                let h1 = h0 + 0.5;
                let n = 6;
                for i in 0..n {
                    let t = i as f64 / (n - 1) as f64;
                    let hh = if t < 0.5 { h0 } else { h1 };
                    let hj = hh + (rnd.next() - 0.5) * 0.05;
                    stops.push(Stop {
                        p: t,
                        c: hsv2rgb(hj, 0.35 + 0.6 * (1.0 - (t - 0.5).abs() * 2.0), 0.08 + 0.92 * t),
                    });
                }
            }
            "triadic" => {
                let hb = rnd.next();
                let n = 7;
                for i in 0..n {
                    let tt = i as f64 / (n - 1) as f64;
                    let hi = hb + (tt * 3.0).floor() / 3.0;
                    let s = 0.5 + rnd.next() * 0.5;
                    stops.push(Stop { p: tt, c: hsv2rgb(hi, s, 0.1 + 0.9 * tt) });
                }
            }
            "analogous" => {
                let ha = rnd.next();
                let spread = 0.06 + rnd.next() * 0.14;
                let n = 6;
                for i in 0..n {
                    let ta = i as f64 / (n - 1) as f64;
                    let s = 0.4 + rnd.next() * 0.6;
                    stops.push(Stop { p: ta, c: hsv2rgb(ha + (ta - 0.5) * spread * 2.0, s, 0.06 + 0.94 * ta) });
                }
            }
            "mono" => {
                let hm = rnd.next();
                let sm = 0.2 + rnd.next() * 0.7;
                let n = 5;
                for i in 0..n {
                    let tm = i as f64 / (n - 1) as f64;
                    stops.push(Stop { p: tm, c: hsv2rgb(hm, sm * (1.0 - tm * 0.6), 0.03 + 0.97 * tm) });
                }
            }
            _ => {
                let n = 3 + (rnd.next() * 6.0).floor() as usize;
                for i in 0..n {
                    let c = [rnd.next(), rnd.next(), rnd.next()];
                    stops.push(Stop { p: i as f64 / (n - 1) as f64, c });
                }
                let c0 = stops[0].c;
                stops[0].c = [c0[0] * 0.08, c0[1] * 0.08, c0[2] * 0.08];
            }
        }
        stops
    }

    /// Freeze the generated stops into the palette so it is fully portable.
    pub fn bake(&mut self) {
        if self.stops.as_ref().map_or(true, |s| s.len() < 2) {
            self.stops = Some(self.make_stops());
        }
    }

    /// Resolve to 256 RGBA entries.
    pub fn build_lut(&self) -> [[f32; 4]; 256] {
        let owned;
        let stops: &[Stop] = match &self.stops {
            Some(s) if s.len() >= 2 => s,
            _ => {
                owned = self.make_stops();
                &owned
            }
        };
        let n = stops.len();
        let mut out = [[0f32; 4]; 256];
        let adjust_hsv = self.hue_shift != 0.0 || self.saturation != 1.0 || self.value != 1.0;
        for (i, o) in out.iter_mut().enumerate() {
            let t = i as f64 / 255.0;
            let mut u = t - self.rotate;
            u -= u.floor();
            if self.reverse {
                u = 1.0 - u;
            }
            // binary search for the segment, same result as the linear walk
            let k = {
                let (mut lo, mut hi) = (0usize, n - 2);
                // first k in [0, n-2] such that !(stops[k+1].p < u), else n-2
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if stops[mid + 1].p < u {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                lo
            };
            let (p0, p1) = (stops[k].p, stops[k + 1].p);
            let mut f = if p1 > p0 { (u - p0) / (p1 - p0) } else { 0.0 };
            f = f.clamp(0.0, 1.0);
            if self.smooth {
                f = f * f * (3.0 - 2.0 * f);
            }
            let (c0, c1) = (stops[k].c, stops[k + 1].c);
            let mut c = [c0[0] + (c1[0] - c0[0]) * f, c0[1] + (c1[1] - c0[1]) * f, c0[2] + (c1[2] - c0[2]) * f];
            if adjust_hsv {
                let mut h = rgb2hsv(c);
                h[0] = (h[0] + self.hue_shift) % 1.0;
                h[1] = (h[1] * self.saturation).clamp(0.0, 1.0);
                h[2] = (h[2] * self.value).clamp(0.0, 1.0);
                c = hsv2rgb(h[0], h[1], h[2]);
            }
            if self.contrast != 1.0 {
                for ch in c.iter_mut() {
                    *ch = (*ch - 0.5) * self.contrast + 0.5;
                }
            }
            *o = [c[0].max(0.0) as f32, c[1].max(0.0) as f32, c[2].max(0.0) as f32, 1.0];
        }
        out
    }

    /// Blend two palettes. The original resampled both to 16 smoothstepped
    /// stops, which visibly softened sharp gradients mid-morph; this blends
    /// the two resolved LUTs at 64 points with linear segments, which is
    /// indistinguishable from the exact 256-entry blend.
    pub fn lerp(a: &Palette, b: &Palette, t: f64) -> Palette {
        let la = a.build_lut();
        let lb = b.build_lut();
        const N: usize = 64;
        let mut stops = Vec::with_capacity(N);
        for i in 0..N {
            let idx = ((i as f64 / (N - 1) as f64) * 255.0).round() as usize;
            let (ca, cb) = (la[idx], lb[idx]);
            stops.push(Stop {
                p: i as f64 / (N - 1) as f64,
                c: [
                    ca[0] as f64 + (cb[0] as f64 - ca[0] as f64) * t,
                    ca[1] as f64 + (cb[1] as f64 - ca[1] as f64) * t,
                    ca[2] as f64 + (cb[2] as f64 - ca[2] as f64) * t,
                ],
            });
        }
        Palette {
            mode: "stops".into(),
            preset: None,
            seed: a.seed,
            stops: Some(stops),
            rotate: 0.0,
            hue_shift: 0.0,
            saturation: 1.0,
            value: 1.0,
            contrast: 1.0,
            reverse: false,
            smooth: false,
        }
    }

    /// Lenient parse, mirroring the original's defaults.
    pub fn from_json(v: &serde_json::Value, seed: u32) -> Palette {
        use crate::json::*;
        if !v.is_object() {
            return Palette::default_for(seed);
        }
        let d = Palette::default_for(seed);
        let stops = v.get("stops").and_then(|s| s.as_array()).map(|arr| {
            arr.iter()
                .filter_map(|s| {
                    let c = s.get("c")?.as_array()?;
                    Some(Stop {
                        p: num(s.get("p"), 0.0),
                        c: [
                            num(c.first(), 0.0),
                            num(c.get(1), 0.0),
                            num(c.get(2), 0.0),
                        ],
                    })
                })
                .collect::<Vec<_>>()
        });
        Palette {
            mode: str_or(v.get("mode"), &d.mode),
            preset: v.get("preset").and_then(|p| p.as_str()).map(String::from).or(d.preset),
            seed: u32_or(v.get("seed"), d.seed),
            stops: stops.filter(|s| s.len() >= 2),
            rotate: num(v.get("rotate"), 0.0),
            hue_shift: num(v.get("hueShift"), 0.0),
            saturation: num(v.get("saturation"), 1.0),
            value: num(v.get("value"), 1.0),
            contrast: num(v.get("contrast"), 1.0),
            reverse: bool_or(v.get("reverse"), false),
            smooth: v.get("smooth").map_or(true, |s| s.as_bool() != Some(false)),
        }
    }
}

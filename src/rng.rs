//! Deterministic RNGs, bit-compatible with the JavaScript original so a seed
//! grows the same sheep in both versions.

/// xorshift32, exactly as `FlameGenome.RNG`.
#[derive(Clone, Debug)]
pub struct Rng {
    s: u32,
}

impl Rng {
    pub fn new(seed: u32) -> Self {
        let mut r = Rng { s: if seed == 0 { 0x9e37_79b9 } else { seed } };
        // scramble so nearby seeds diverge quickly
        for _ in 0..8 {
            r.next();
        }
        r
    }

    /// Seeded from the OS clock/entropy, for "a new random one".
    pub fn random() -> Self {
        Rng::new(random_u32())
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let mut s = self.s;
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        self.s = s;
        s
    }

    /// Uniform [0,1).
    #[inline]
    pub fn next(&mut self) -> f64 {
        self.next_u32() as f64 / 4_294_967_296.0
    }

    pub fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }

    pub fn int(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        ((self.next() * n as f64).floor() as usize) % n
    }

    pub fn pick<'a, T>(&mut self, arr: &'a [T]) -> &'a T {
        &arr[self.int(arr.len())]
    }

    pub fn sign(&mut self) -> f64 {
        if self.next() < 0.5 {
            -1.0
        } else {
            1.0
        }
    }

    pub fn gauss(&mut self) -> f64 {
        // 0.7071 rather than FRAC_1_SQRT_2: the JS original uses this literal,
        // and seeds must generate identical sheep in both
        #[allow(clippy::approx_constant)]
        let k = 0.7071;
        (self.next() + self.next() + self.next() + self.next() - 2.0) * k
    }
}

/// The palette module's own xorshift. Note the *arithmetic* `>> 17`: in the
/// original `s` has been coerced to int32 at that point, so the shift is
/// signed. Reproduced exactly so generated palettes match.
#[derive(Clone, Debug)]
pub struct PalRng {
    s: u32,
}

impl PalRng {
    pub fn new(seed: u32) -> Self {
        PalRng { s: if seed == 0 { 1 } else { seed } }
    }
    pub fn next(&mut self) -> f64 {
        let mut s = self.s;
        s ^= s << 13;
        s ^= ((s as i32) >> 17) as u32;
        s ^= s << 5;
        self.s = s;
        s as f64 / 4_294_967_296.0
    }
}

/// A source of [0,1) floats - lets palette generation take either RNG.
pub trait Uniform {
    fn uniform(&mut self) -> f64;
}
impl Uniform for Rng {
    fn uniform(&mut self) -> f64 {
        self.next()
    }
}
impl Uniform for PalRng {
    fn uniform(&mut self) -> f64 {
        self.next()
    }
}

/// FNV-1a over UTF-16 code units, as `hashString`.
pub fn hash_string(s: &str) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for c in s.encode_utf16() {
        h ^= c as u32;
        h = h.wrapping_mul(16_777_619);
    }
    h
}

pub fn to_base36(mut n: u64) -> String {
    if n == 0 {
        return "0".into();
    }
    let digits = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut out = Vec::new();
    while n > 0 {
        out.push(digits[(n % 36) as usize]);
        n /= 36;
    }
    out.reverse();
    String::from_utf8(out).unwrap()
}

const SYLL_A: [&str; 16] = [
    "zar", "mor", "vel", "ith", "kel", "ora", "nyx", "pyr", "sol", "tha", "vor", "lum", "cae", "dre", "fen", "gly",
];
const SYLL_B: [&str; 14] = [
    "ith", "ara", "ox", "une", "aris", "eon", "yss", "ura", "ael", "ind", "orn", "ave", "ise", "ulm",
];

pub fn name_from_seed(seed: u32) -> String {
    let mut r = Rng::new(seed ^ 0x5bf0_3635);
    let a = *r.pick(&SYLL_A);
    let b = *r.pick(&SYLL_B);
    let mut n = String::new();
    n.push_str(a);
    n.push_str(b);
    let mut chars = n.chars();
    let first = chars.next().unwrap().to_ascii_uppercase();
    let b36 = to_base36(seed as u64);
    let tail = if b36.len() > 4 { &b36[b36.len() - 4..] } else { &b36[..] };
    format!("{}{}-{}", first, chars.as_str(), tail)
}

pub fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Non-deterministic 32-bit value (clock + counter mixed through a hash).
pub fn random_u32() -> u32 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static CTR: AtomicU64 = AtomicU64::new(0x2545_f491_4f6c_dd1d);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let c = CTR.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
    let mut x = t ^ c;
    // splitmix64 finaliser
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (x >> 16) as u32
}

pub fn random_f64() -> f64 {
    random_u32() as f64 / 4_294_967_296.0
}

/// ISO-8601 UTC timestamp, like `new Date().toISOString()`.
pub fn iso_now() -> String {
    let ms = now_millis();
    let secs = (ms / 1000) as i64;
    let millis = ms % 1000;
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    // civil-from-days (Howard Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        y,
        m,
        d,
        sod / 3600,
        (sod / 60) % 60,
        sod % 60,
        millis
    )
}

pub fn new_id(seed: u32) -> String {
    format!("s{}-{}", to_base36(seed as u64), to_base36(now_millis()))
}

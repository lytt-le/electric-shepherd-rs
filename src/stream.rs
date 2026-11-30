//! The stream: sit on a sheep and play its loop a few times, then morph into
//! the next one, forever. The next sheep comes from the playlist, or (endless)
//! is bred and auditioned offscreen while the current one plays.

use crate::engine::{Mode, Target};
use crate::evolve::{self, MutateOpts};
use crate::genome::{self, Genome, Render};
use crate::library::{Library, Settings, StreamSource};
use crate::rng;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    Play,
    Trans,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Leg {
    Hop,
    Drift,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BreedKind {
    Drift,
    Endless,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Fit,
    Accum,
    Score,
}

struct Work {
    c: Genome,
    origin: &'static str,
    reframe: bool,
    k: u32,
    stage: Stage,
}

/// Auditions candidates offscreen a slice at a time and keeps the best, so a
/// handover never stalls a frame of the morph.
struct Breeder {
    kind: BreedKind,
    parent: Option<Genome>,
    fit: bool,
    tries: u32,
    pass: f64,
    i: u32,
    best: Option<Genome>,
    best_score: f64,
    best_cov: f64,
    best_origin: &'static str,
    done: bool,
    work: Option<Work>,
}

const ACCUM_TOTAL: u32 = 12;
const ACCUM_SLICE: u32 = 3;
pub const HISTORY_MAX: usize = 40;

/// What the stream needs from the app each frame.
pub struct Ctx<'a> {
    pub lib: &'a Library,
    pub thumb: &'a mut Target,
    pub settings: &'a Settings,
    /// a fixed cast (offline renders) instead of the playlist
    pub cast: Option<&'a [Genome]>,
    /// the look applied to fresh sheep when "keep image" is on
    pub look: Option<&'a Render>,
}

pub struct Stream {
    pub active: bool,
    /// playlist of flock ids
    pub list: Vec<String>,
    pub idx: usize,
    pub t: f64,
    pub mode: Phase,
    pub phase: f64,
    pub loops_left: i32,
    pub current: Option<Genome>,
    pub next: Option<Genome>,
    pub drift_left: u32,
    pub leg: Leg,
    pub last_origin: &'static str,
    breeder: Option<Breeder>,
    /// sheep already seen, with the playlist position each was at
    pub history: Vec<(Genome, isize)>,
    /// set when the stream wants to tell the user something
    pub toast: Option<String>,
}

impl Default for Stream {
    fn default() -> Self {
        Stream {
            active: false,
            list: vec![],
            idx: 0,
            t: 0.0,
            mode: Phase::Play,
            phase: 0.0,
            loops_left: 1,
            current: None,
            next: None,
            drift_left: 0,
            leg: Leg::Hop,
            last_origin: "",
            breeder: None,
            history: vec![],
            toast: None,
        }
    }
}

pub fn drift_generations(s: &Settings) -> u32 {
    if s.stream_drift_on { s.stream_drift.max(1) } else { 0 }
}

/// Seconds per cycle of `g` while streaming; 0 means "no loop, use Hold".
pub fn loop_len(g: &Genome, s: &Settings) -> f64 {
    let own = g.loop_seconds();
    if own <= 0.0 {
        return 0.0;
    }
    if s.stream_loop_override { s.stream_loop_secs.max(0.5) } else { own }
}

pub fn apply_look(mut g: Genome, look: Option<&Render>) -> Genome {
    if let Some(r) = look {
        g.render = r.clone();
    }
    g
}

impl Stream {
    pub fn push_history(&mut self, g: Option<&Genome>, idx: isize) {
        let Some(g) = g else { return };
        if self.history.last().is_some_and(|(h, _)| h.id == g.id) {
            return;
        }
        self.history.push((g.clone().settled(), idx));
        if self.history.len() > HISTORY_MAX {
            self.history.remove(0);
        }
    }

    pub fn is_endless(&self, ctx: &Ctx) -> bool {
        if ctx.cast.is_some() {
            return false;
        }
        ctx.settings.stream_source == StreamSource::Endless || self.list.is_empty()
    }

    pub fn start(&mut self, lib: &Library, s: &Settings) {
        if self.list.is_empty() {
            self.list = lib.items.iter().map(|i| i.id.clone()).collect();
        }
        self.active = true;
        self.restart(s);
    }

    pub fn restart(&mut self, s: &Settings) {
        self.idx = 0;
        self.t = 0.0;
        self.current = None;
        self.next = None;
        self.leg = Leg::Hop;
        self.drift_left = drift_generations(s);
        self.mode = Phase::Play;
        self.phase = 0.0;
        self.loops_left = s.loops_per_sheep.max(1) as i32;
        self.breeder = None;
    }

    pub fn prune(&mut self, lib: &Library) {
        self.list.retain(|id| lib.get(id).is_some());
        if self.idx >= self.list.len() {
            self.idx = 0;
        }
    }

    fn genome_at(&mut self, i: usize, ctx: &Ctx) -> Option<Genome> {
        if let Some(cast) = ctx.cast {
            return (!cast.is_empty()).then(|| cast[i % cast.len()].clone());
        }
        self.prune(ctx.lib);
        if self.list.is_empty() {
            return None;
        }
        ctx.lib.get(&self.list[i % self.list.len()]).map(|it| it.genome.clone())
    }

    fn list_len(&self, ctx: &Ctx) -> usize {
        ctx.cast.map_or(self.list.len(), |c| c.len())
    }

    /* ---- breeding ----------------------------------------------------- */

    fn start_drift(&mut self, parent: &Genome, s: &Settings) {
        self.breeder = Some(Breeder {
            kind: BreedKind::Drift,
            parent: Some(parent.clone()),
            fit: false,
            tries: s.stream_drift_tries.clamp(1, 8),
            pass: 0.45,
            i: 0,
            best: None,
            best_score: -1.0,
            best_cov: 1.0,
            best_origin: "",
            done: false,
            work: None,
        });
    }

    fn start_endless(&mut self, s: &Settings) {
        self.breeder = Some(Breeder {
            kind: BreedKind::Endless,
            parent: None,
            fit: true,
            tries: s.endless_tries.clamp(1, 8),
            pass: s.endless_min_score,
            i: 0,
            best: None,
            best_score: -1.0,
            best_cov: 1.0,
            best_origin: "",
            done: false,
            work: None,
        });
    }

    fn random_flock(lib: &Library, avoid: Option<&str>) -> Option<Genome> {
        if lib.items.is_empty() {
            return None;
        }
        let pool: Vec<&crate::library::Item> = match avoid {
            Some(a) if lib.items.len() > 1 => lib.items.iter().filter(|i| i.genome.name != a).collect(),
            _ => lib.items.iter().collect(),
        };
        let pool = if pool.is_empty() { lib.items.iter().collect() } else { pool };
        let k = (rng::random_f64() * pool.len() as f64) as usize;
        Some(pool[k.min(pool.len() - 1)].genome.clone())
    }

    fn make_endless(&self, ctx: &Ctx) -> (Genome, &'static str, bool) {
        let s = ctx.settings;
        let n = ctx.lib.items.len();
        let w = [
            s.endless_fresh.max(0.0),
            if self.current.is_some() { s.endless_mutate.max(0.0) } else { 0.0 },
            if n >= 2 { s.endless_cross.max(0.0) } else { 0.0 },
            if n >= 1 { s.endless_flock.max(0.0) } else { 0.0 },
        ];
        let total: f64 = w.iter().sum();
        let mut origin = "fresh";
        if total > 0.0 {
            let mut u = rng::random_f64() * total;
            for (i, name) in ["fresh", "mutate", "cross", "flock"].iter().enumerate() {
                u -= w[i];
                if u <= 0.0 {
                    origin = name;
                    break;
                }
            }
            if u > 0.0 {
                origin = "flock";
            }
        }
        let avoid = if s.endless_avoid_repeat { self.current.as_ref().map(|c| c.name.as_str()) } else { None };
        let mut reframe = true;
        let g = match origin {
            "mutate" => self.current.as_ref().map(|c| {
                let mut g = evolve::mutate(c, &MutateOpts { strength: s.endless_mutate_strength, ..Default::default() });
                g.note = format!("endless: mutation of {}", c.name);
                g
            }),
            "cross" => {
                let a = Self::random_flock(ctx.lib, None);
                let b = a.as_ref().and_then(|a| Self::random_flock(ctx.lib, Some(&a.name)));
                match (a, b) {
                    (Some(a), Some(b)) => {
                        let mut g = evolve::cross(&a, &b, None);
                        g.note = format!("endless: {} x {}", a.name, b.name);
                        Some(g)
                    }
                    _ => None,
                }
            }
            "flock" => {
                reframe = false;
                Self::random_flock(ctx.lib, avoid).map(|mut g| {
                    g.note = "endless: from the flock".into();
                    g
                })
            }
            _ => None,
        };
        match g {
            Some(g) => (g, origin, reframe),
            None => {
                let mut g = genome::random_genome(rng::random_u32(), &s.gen_opts());
                g.note = "endless: new".into();
                (g, "fresh", true)
            }
        }
    }

    /// One slice of audition work.
    fn step_breeder(&mut self, ctx: &mut Ctx) {
        let Some(b) = &self.breeder else { return };
        if b.done {
            return;
        }
        if b.work.is_none() {
            let made = match b.kind {
                BreedKind::Drift => {
                    let parent = b.parent.as_ref().unwrap();
                    let mut c = evolve::mutate(
                        parent,
                        &MutateOpts {
                            strength: ctx.settings.stream_drift_strength,
                            mix: evolve::DRIFT_MIX,
                            lock_position: true,
                            ..Default::default()
                        },
                    );
                    // the view never moves within a lineage, only the shape
                    c.camera = parent.camera.clone();
                    c.note = format!("drift from {}", parent.name);
                    (c, "drift", false)
                }
                BreedKind::Endless => self.make_endless(ctx),
            };
            let b = self.breeder.as_mut().unwrap();
            b.work = Some(Work { c: made.0, origin: made.1, reframe: made.2, k: 0, stage: Stage::Fit });
            return;
        }
        let b = self.breeder.as_mut().unwrap();
        let w = b.work.as_mut().unwrap();
        match w.stage {
            Stage::Fit => {
                if let Some(c) = ctx.settings.held() {
                    genome::hold_camera(&mut w.c, c);
                }
                if b.fit && w.reframe {
                    ctx.thumb.auto_fit(&mut w.c, 20);
                }
                ctx.thumb.set_genome(&w.c, false);
                ctx.thumb.mode = Mode::Refine;
                ctx.thumb.reset_points(w.c.seed.max(1));
                w.stage = Stage::Accum;
            }
            Stage::Accum => {
                ctx.thumb.step(8 * ACCUM_SLICE);
                w.k += ACCUM_SLICE;
                if w.k >= ACCUM_TOTAL {
                    w.stage = Stage::Score;
                }
            }
            Stage::Score => {
                ctx.thumb.present();
                let st = ctx.thumb.measure();
                let score = evolve::fitness(&st, &ctx.settings.fit);
                b.i += 1;
                let w = b.work.take().unwrap();
                if score > b.best_score {
                    b.best_score = score;
                    b.best_cov = st.coverage;
                    b.best_origin = w.origin;
                    b.best = Some(w.c);
                }
                if score >= b.pass || b.i >= b.tries {
                    b.done = true;
                }
            }
        }
    }

    fn finish_breeding(&mut self, kind: BreedKind, ctx: &mut Ctx) -> Option<Genome> {
        if self.breeder.as_ref().is_none_or(|b| b.kind != kind) {
            return None;
        }
        // take the best so far; only if there is nothing at all, pay for one
        if self.breeder.as_ref().unwrap().best.is_none() {
            let start = self.breeder.as_ref().unwrap().i;
            let mut guard = 3 + ACCUM_TOTAL.div_ceil(ACCUM_SLICE) + 1;
            while self.breeder.as_ref().is_some_and(|b| !b.done && b.i == start) && guard > 0 {
                self.step_breeder(ctx);
                guard -= 1;
            }
        }
        let b = self.breeder.take().unwrap();
        self.last_origin = b.best_origin;
        let mut c = b.best?;
        if b.kind == BreedKind::Drift && b.best_cov < 0.02 {
            ctx.thumb.auto_fit(&mut c, 20);
        }
        Some(c)
    }

    fn fresh_sheep(ctx: &mut Ctx) -> Genome {
        let mut g = apply_look(genome::random_genome(rng::random_u32(), &ctx.settings.gen_opts()), ctx.look);
        if let Some(c) = ctx.settings.held() {
            genome::hold_camera(&mut g, c);
        }
        ctx.thumb.auto_fit(&mut g, 20);
        g
    }

    fn advance(&mut self, ctx: &mut Ctx) {
        let cur = self.current.clone();
        let idx = self.idx as isize;
        if ctx.cast.is_none() {
            self.push_history(cur.as_ref(), idx);
        }
        let s = ctx.settings;
        if self.drift_left > 0 && ctx.cast.is_none() {
            self.next = self.finish_breeding(BreedKind::Drift, ctx);
            if self.next.is_none() {
                if let Some(c) = &cur {
                    self.start_drift(c, s);
                }
                self.next = self.finish_breeding(BreedKind::Drift, ctx);
            }
            self.leg = Leg::Drift;
            self.drift_left -= 1;
        } else {
            if self.is_endless(ctx) {
                self.next = self.finish_breeding(BreedKind::Endless, ctx);
                if self.next.is_none() {
                    self.start_endless(s);
                    self.next = self.finish_breeding(BreedKind::Endless, ctx);
                }
            } else {
                let n = self.list_len(ctx).max(1);
                self.idx = (self.idx + 1) % n;
                if s.stream_shuffle && self.idx == 0 && ctx.cast.is_none() {
                    shuffle(&mut self.list);
                }
                self.next = self.genome_at(self.idx, ctx);
            }
            self.leg = Leg::Hop;
            self.drift_left = if ctx.cast.is_some() { 0 } else { drift_generations(s) };
        }
        if self.next.is_none() && !self.is_endless(ctx) && self.list_len(ctx) > 0 {
            self.next = self.genome_at(0, ctx);
        }
        if self.next.is_none() {
            if !self.is_endless(ctx) {
                self.toast = Some("Playlist is empty — growing a new sheep".into());
            }
            self.next = Some(Self::fresh_sheep(ctx));
        }
    }

    fn queue_next(&mut self, ctx: &Ctx) {
        if self.breeder.is_some() || ctx.cast.is_some() {
            return;
        }
        let Some(cur) = self.current.clone() else { return };
        if self.drift_left > 0 {
            self.start_drift(&cur, ctx.settings);
        } else if self.is_endless(ctx) {
            self.start_endless(ctx.settings);
        }
    }

    /// Advance by `dt` seconds and return the genome to draw this frame.
    /// `fallback` seeds the stream when it starts with nothing.
    pub fn step(&mut self, dt: f64, fallback: &Genome, start_phase: f64, ctx: &mut Ctx) -> Genome {
        let s = ctx.settings;
        if self.current.is_none() {
            self.current = if self.is_endless(ctx) {
                Some(fallback.clone())
            } else {
                let i = self.idx;
                self.genome_at(i, ctx)
            };
            if self.current.is_none() {
                self.current = Some(fallback.clone());
            }
            self.next = None;
            self.t = 0.0;
            self.mode = Phase::Play;
            self.phase = start_phase;
            self.loops_left = s.loops_per_sheep.max(1) as i32;
            self.drift_left = if ctx.cast.is_some() { 0 } else { drift_generations(s) };
            self.breeder = None;
            self.queue_next(ctx);
        }
        // audition while a sheep plays, never during the morph itself
        if self.mode != Phase::Trans || self.next.is_none() {
            self.step_breeder(ctx);
        }
        let s = ctx.settings;
        let trans = s.stream_trans.max(0.2);
        if self.mode == Phase::Play {
            let cur = self.current.as_ref().unwrap();
            let ls = loop_len(cur, s);
            if ls > 0.0 {
                self.phase += dt / ls;
                while self.phase >= 1.0 {
                    self.phase -= 1.0;
                    self.loops_left -= 1;
                }
            } else {
                self.t += dt;
                if self.t >= s.stream_hold.max(0.2) {
                    self.loops_left = 0;
                }
            }
            let g = genome::apply_loop(cur, self.phase);
            if self.loops_left <= 0 {
                if self.next.is_none() {
                    self.advance(ctx);
                }
                self.mode = Phase::Trans;
                self.t = 0.0;
            }
            return g;
        }
        if self.next.is_none() {
            self.advance(ctx);
        }
        let s = ctx.settings;
        self.t += dt;
        let u = self.t / trans;
        // both ends keep looping; ease the cycle rate from one to the other
        let la = loop_len(self.current.as_ref().unwrap(), s);
        let lb = loop_len(self.next.as_ref().unwrap(), s);
        let ue = u.clamp(0.0, 1.0);
        let ue = ue * ue * (3.0 - 2.0 * ue);
        let lsc = if la > 0.0 && lb > 0.0 { la + (lb - la) * ue } else if la > 0.0 { la } else { lb };
        if lsc > 0.0 {
            self.phase += dt / lsc;
            self.phase -= self.phase.floor();
        }
        if u >= 1.0 {
            self.current = self.next.take();
            self.t = 0.0;
            self.mode = Phase::Play;
            self.loops_left = s.loops_per_sheep.max(1) as i32;
            self.queue_next(ctx);
            return genome::apply_loop(self.current.as_ref().unwrap(), self.phase);
        }
        let smooth = self.leg != Leg::Drift || s.stream_drift_hold > 0.0;
        genome::interpolate(
            &genome::apply_loop(self.current.as_ref().unwrap(), self.phase),
            &genome::apply_loop(self.next.as_ref().unwrap(), self.phase),
            u,
            smooth,
        )
    }

    /// Right arrow: retire this sheep's remaining loops; the usual morph
    /// takes over next frame. Ignored mid-morph.
    pub fn skip_next(&mut self) -> bool {
        if self.current.is_none() || self.mode == Phase::Trans {
            return false;
        }
        self.loops_left = 0;
        true
    }

    /// Left arrow while streaming: morph back to the previous sheep.
    pub fn skip_prev(&mut self, s: &Settings) -> Option<String> {
        if self.current.is_none() || self.mode == Phase::Trans {
            return None;
        }
        let (g, idx) = self.history.pop()?;
        let name = g.name.clone();
        self.next = Some(g);
        self.leg = Leg::Hop;
        if idx >= 0 {
            self.idx = idx as usize;
        }
        self.drift_left = drift_generations(s);
        self.loops_left = 0;
        self.breeder = None;
        Some(name)
    }

    pub fn status(&self, s: &Settings, endless: bool) -> String {
        let per = s.loops_per_sheep.max(1) as i32;
        let on = (per - self.loops_left + 1).clamp(1, per);
        let mut t = String::from("stream · ");
        if self.mode == Phase::Trans {
            t.push_str("transition");
        } else {
            t.push_str(&format!("loop {on}/{per} · {}%", (self.phase * 100.0).round()));
            if let Some(c) = &self.current {
                let l = loop_len(c, s);
                if l > 0.0 {
                    t.push_str(&format!(" · {l:.1}s{}", if s.stream_loop_override { " fixed" } else { "" }));
                }
            }
        }
        let total = drift_generations(s);
        if total > 0 {
            t.push_str(&format!(" · drift {}/{}", total.saturating_sub(self.drift_left).min(total), total));
        }
        if endless {
            t.push_str(" · endless");
            if !self.last_origin.is_empty() {
                t.push_str(&format!(" ({})", self.last_origin));
            }
        } else {
            t.push_str(&format!(" · flock {}/{}", self.idx + 1, self.list.len()));
        }
        t
    }
}

pub fn shuffle<T>(v: &mut [T]) {
    for i in (1..v.len()).rev() {
        let j = (rng::random_f64() * (i + 1) as f64) as usize;
        v.swap(i, j.min(i));
    }
}

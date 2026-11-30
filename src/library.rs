//! The flock (kept sheep) and app settings, persisted under the XDG dirs.
//!
//! The flock lives in `~/.local/share/electric-shepherd/flock.json`, with a
//! PNG thumbnail per sheep alongside it in `thumbs/`. Exported files use the
//! web app's formats, so sheep move freely between the two.

use crate::genome::Genome;
use crate::rng;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

pub const FLOCK_FORMAT: &str = "electric-sheep-local-flock";

pub fn data_dir() -> PathBuf {
    let d = dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join("electric-shepherd");
    let _ = std::fs::create_dir_all(d.join("thumbs"));
    d
}

pub fn config_dir() -> PathBuf {
    let d = dirs::config_dir().unwrap_or_else(|| PathBuf::from(".")).join("electric-shepherd");
    let _ = std::fs::create_dir_all(&d);
    d
}

/// Write `data` to `path` via a temporary file, so a crash mid-write never
/// leaves a truncated flock behind.
fn write_atomic(path: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, data)?;
    std::fs::rename(tmp, path)
}

pub fn sanitise(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let s = s.trim_matches('_').to_string();
    if s.is_empty() { "sheep".into() } else { s }
}

pub struct Item {
    pub id: String,
    pub name: String,
    pub created: String,
    pub fav: bool,
    pub genome: Genome,
    /// RGBA8 thumbnail, if one has been rendered
    pub thumb: Option<(u32, u32, Vec<u8>)>,
    /// bumped when `thumb` changes, so the UI re-uploads its texture
    pub thumb_rev: u64,
}

pub struct Library {
    pub items: Vec<Item>,
    dir: PathBuf,
    rev: u64,
}

impl Library {
    pub fn load() -> Library {
        let dir = data_dir();
        let mut lib = Library { items: vec![], dir: dir.clone(), rev: 1 };
        let Ok(txt) = std::fs::read_to_string(dir.join("flock.json")) else { return lib };
        let Ok(v) = serde_json::from_str::<Value>(&txt) else {
            // keep the unreadable file rather than overwrite it on next save
            let _ = std::fs::copy(dir.join("flock.json"), dir.join("flock.json.corrupt"));
            return lib;
        };
        let list = v.get("items").and_then(|x| x.as_array()).cloned().unwrap_or_default();
        for it in list {
            let Some(g) = it.get("genome").and_then(Genome::from_json) else { continue };
            let id = it.get("id").and_then(|x| x.as_str()).map(String::from).unwrap_or_else(|| g.id.clone());
            let thumb = load_png(&dir.join("thumbs").join(format!("{}.png", sanitise(&id))));
            lib.items.push(Item {
                name: it.get("name").and_then(|x| x.as_str()).map(String::from).unwrap_or_else(|| g.name.clone()),
                created: it.get("created").and_then(|x| x.as_str()).map(String::from).unwrap_or_else(|| g.created.clone()),
                fav: it.get("fav").and_then(|x| x.as_bool()).unwrap_or(false),
                id,
                genome: g,
                thumb,
                thumb_rev: 1,
            });
        }
        lib
    }

    pub fn save(&self) {
        let items: Vec<Value> = self
            .items
            .iter()
            .map(|i| {
                json!({
                    "id": i.id, "name": i.name, "created": i.created, "fav": i.fav,
                    "genome": serde_json::from_str::<Value>(&i.genome.to_json(false)).unwrap_or(Value::Null),
                })
            })
            .collect();
        let doc = json!({ "format": FLOCK_FORMAT, "version": 1, "items": items });
        if let Err(e) = write_atomic(&self.dir.join("flock.json"), doc.to_string().as_bytes()) {
            eprintln!("could not save the flock: {e}");
        }
    }

    pub fn get(&self, id: &str) -> Option<&Item> {
        self.items.iter().find(|i| i.id == id)
    }

    /// Keep a sheep. An identical sheep already kept is updated, not doubled.
    pub fn add(&mut self, g: &Genome, thumb: Option<(u32, u32, Vec<u8>)>) -> String {
        let fp = g.fingerprint();
        self.rev += 1;
        if let Some(i) = self.items.iter_mut().find(|i| i.genome.fingerprint() == fp) {
            if let Some(t) = thumb {
                save_png(&self.dir.join("thumbs").join(format!("{}.png", sanitise(&i.id))), &t);
                i.thumb = Some(t);
                i.thumb_rev = self.rev;
            }
            let id = i.id.clone();
            self.save();
            return id;
        }
        let id = if g.id.is_empty() { rng::new_id(g.seed) } else { g.id.clone() };
        // two different sheep can share an id (a hand-edited one, say)
        let id = if self.get(&id).is_some() { format!("{id}-{}", rng::to_base36(rng::random_u32() as u64)) } else { id };
        if let Some(t) = &thumb {
            save_png(&self.dir.join("thumbs").join(format!("{}.png", sanitise(&id))), t);
        }
        self.items.push(Item {
            id: id.clone(),
            name: g.name.clone(),
            created: if g.created.is_empty() { rng::iso_now() } else { g.created.clone() },
            fav: false,
            genome: g.clone(),
            thumb,
            thumb_rev: self.rev,
        });
        self.save();
        id
    }

    pub fn set_thumb(&mut self, id: &str, t: (u32, u32, Vec<u8>)) {
        self.rev += 1;
        let rev = self.rev;
        if let Some(i) = self.items.iter_mut().find(|i| i.id == id) {
            save_png(&self.dir.join("thumbs").join(format!("{}.png", sanitise(id))), &t);
            i.thumb = Some(t);
            i.thumb_rev = rev;
        }
    }

    pub fn remove(&mut self, id: &str) {
        self.items.retain(|i| i.id != id);
        let _ = std::fs::remove_file(self.dir.join("thumbs").join(format!("{}.png", sanitise(id))));
        self.save();
    }

    pub fn toggle_fav(&mut self, id: &str) {
        if let Some(i) = self.items.iter_mut().find(|i| i.id == id) {
            i.fav = !i.fav;
        }
        self.save();
    }

    /// Everything in the web app's `.flock.json` format.
    pub fn export_text(&self) -> String {
        let sheep: Vec<Value> = self
            .items
            .iter()
            .filter_map(|i| serde_json::from_str::<Value>(&i.genome.to_json(false)).ok())
            .collect();
        serde_json::to_string_pretty(&json!({
            "format": FLOCK_FORMAT, "version": 1, "exported": rng::iso_now(), "sheep": sheep,
        }))
        .unwrap_or_default()
    }

    /// Import any of: one sheep, an array of sheep, or a flock export.
    /// Returns the ids added.
    pub fn import_text(&mut self, txt: &str) -> Result<Vec<String>, String> {
        let list = Genome::parse(txt)?;
        Ok(list.iter().map(|g| self.add(g, None)).collect())
    }
}

pub fn load_png(path: &std::path::Path) -> Option<(u32, u32, Vec<u8>)> {
    let f = std::fs::File::open(path).ok()?;
    let mut dec = png::Decoder::new(std::io::BufReader::new(f));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::ALPHA);
    let mut r = dec.read_info().ok()?;
    let mut buf = vec![0; r.output_buffer_size()?];
    let info = r.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());
    if info.color_type != png::ColorType::Rgba || info.bit_depth != png::BitDepth::Eight {
        return None;
    }
    Some((info.width, info.height, buf))
}

pub fn save_png(path: &std::path::Path, t: &(u32, u32, Vec<u8>)) {
    if let Err(e) = crate::headless::write_png(&path.to_string_lossy(), t.0, t.1, &t.2) {
        eprintln!("could not save {}: {e}", path.display());
    }
}

/* ---------------- settings ------------------------------------------------ */

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
#[serde(rename_all = "lowercase")]
pub enum StreamSource {
    Flock,
    Endless,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
#[serde(rename_all = "lowercase")]
pub enum RenderSource {
    Sheep,
    Flock,
    Endless,
}

#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(default, rename_all = "camelCase")]
pub struct Settings {
    /// particles per side (count = side²)
    pub points: u32,
    pub passes: u32,
    pub ss: u32,
    pub res_scale: f32,
    pub auto_quality: bool,
    pub decay: f32,
    pub target_fps: f32,
    pub fps_cap: u32,
    pub show_overlay: bool,
    pub specialise: bool,
    pub gen_num_xforms: usize,
    pub gen_max_vars: usize,
    pub gen_tame: bool,
    pub gen_final_chance: f64,
    /// new sheep are 3D
    pub gen_3d: bool,
    pub keep_image: bool,
    pub image_look: Option<Value>,
    /// one camera view for every sheep
    pub hold_camera: bool,
    pub held_camera: Option<crate::genome::Camera>,
    pub pop_size: usize,
    pub mut_strength: f64,
    pub mut_rate: f64,
    pub fresh_rate: f64,
    pub fit: crate::evolve::FitWeights,
    pub stream_hold: f64,
    pub stream_trans: f64,
    pub stream_shuffle: bool,
    pub loops_per_sheep: u32,
    pub stream_loop_override: bool,
    pub stream_loop_secs: f64,
    pub endless_fresh: f64,
    pub endless_mutate: f64,
    pub endless_cross: f64,
    pub endless_flock: f64,
    pub endless_mutate_strength: f64,
    pub endless_tries: u32,
    pub endless_min_score: f64,
    pub endless_avoid_repeat: bool,
    pub stream_source: StreamSource,
    pub stream_drift_on: bool,
    pub stream_drift: u32,
    pub stream_drift_strength: f64,
    pub stream_drift_tries: u32,
    pub stream_drift_hold: f64,
    pub export_scale: u32,
    pub export_passes: u32,
    pub export_view: bool,
    pub export_w: u32,
    pub export_h: u32,
    pub render_source: RenderSource,
    pub render_seconds: f64,
    pub render_w: u32,
    pub render_h: u32,
    pub render_fps: u32,
    pub render_passes: u32,
    pub render_ss: u32,
    pub render_shutter: u32,
    pub render_codec: String,
    pub render_crf: u32,
    /// sound
    pub sound_on: bool,
    pub sound_volume: f64,
    pub sound_reverb: f64,
    /// 0..1: how small a change makes a hit
    pub sound_react: f64,
    pub sound_drone: f64,
    pub sound_pluck: f64,
    pub sound_grain: f64,
    pub sound_spatial: f64,
    pub sound_doppler: bool,
    /// put the sound in rendered videos
    pub render_audio: bool,
    /// faint 3D grid of dots over the picture
    pub show_grid: bool,
    /// auto cam: speed (1 = a turn a minute) and how far in it flies
    pub auto_cam_speed: f64,
    pub auto_cam_depth: f64,
    /// rendered video flies the camera like auto cam
    pub render_auto_cam: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            // a native GPU wants far more threads than the WebGL version used
            points: 512,
            passes: 24,
            ss: 2,
            res_scale: 1.0,
            auto_quality: true,
            decay: 0.93,
            target_fps: 60.0,
            fps_cap: 0,
            show_overlay: false,
            specialise: true,
            gen_num_xforms: 0,
            gen_max_vars: 3,
            gen_tame: true,
            gen_final_chance: 0.35,
            gen_3d: true,
            keep_image: true,
            image_look: None,
            hold_camera: true,
            held_camera: None,
            pop_size: 9,
            mut_strength: 0.35,
            mut_rate: 0.65,
            fresh_rate: 0.15,
            fit: Default::default(),
            stream_hold: 6.0,
            stream_trans: 5.0,
            stream_shuffle: false,
            loops_per_sheep: 3,
            stream_loop_override: false,
            stream_loop_secs: 12.0,
            endless_fresh: 1.0,
            endless_mutate: 0.5,
            endless_cross: 0.25,
            endless_flock: 0.25,
            endless_mutate_strength: 0.45,
            endless_tries: 3,
            endless_min_score: 0.42,
            endless_avoid_repeat: true,
            stream_source: StreamSource::Flock,
            stream_drift_on: false,
            stream_drift: 3,
            stream_drift_strength: 0.22,
            stream_drift_tries: 3,
            stream_drift_hold: 0.0,
            export_scale: 2,
            export_passes: 900,
            export_view: true,
            export_w: 1920,
            export_h: 1080,
            render_source: RenderSource::Flock,
            render_seconds: 20.0,
            render_w: 1920,
            render_h: 1080,
            render_fps: 30,
            render_passes: 400,
            render_ss: 2,
            render_shutter: 4,
            render_codec: "libsvtav1".into(),
            render_crf: 28,
            sound_on: true,
            sound_volume: 0.5,
            sound_reverb: 0.35,
            sound_react: 0.5,
            sound_drone: 0.8,
            sound_pluck: 0.8,
            sound_grain: 0.8,
            sound_spatial: 1.0,
            sound_doppler: true,
            render_audio: true,
            show_grid: false,
            auto_cam_speed: 1.0,
            auto_cam_depth: 3.5,
            render_auto_cam: false,
        }
    }
}

impl Settings {
    pub fn load() -> Settings {
        std::fs::read_to_string(config_dir().join("settings.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        if let Ok(t) = serde_json::to_string_pretty(self) {
            let _ = write_atomic(&config_dir().join("settings.json"), t.as_bytes());
        }
    }

    /// The camera every sheep is shown through, when it is held.
    pub fn held(&self) -> Option<&crate::genome::Camera> {
        if self.hold_camera { self.held_camera.as_ref() } else { None }
    }

    pub fn gen_opts(&self) -> crate::genome::GenOpts {
        crate::genome::GenOpts {
            num_xforms: self.gen_num_xforms,
            max_vars: self.gen_max_vars,
            tame: self.gen_tame,
            final_chance: self.gen_final_chance,
            depth: self.gen_3d,
        }
    }
}

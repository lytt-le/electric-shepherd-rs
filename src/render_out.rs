//! Offline rendering: stills and video.
//!
//! Video frames go straight from the GPU into an `ffmpeg` pipe on a writer
//! thread, so encoding overlaps rendering and nothing piles up in memory.
//! Without ffmpeg, frames are written as a numbered PNG sequence instead.

use crate::engine::{Engine, Mode, Target};
use crate::genome::{self, Genome, Render};
use crate::library::{Library, RenderSource, Settings};
use crate::stream::{self, Ctx, Stream};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The soundtrack of a render: the same analyser and synth as the live
/// sound, run offline frame by frame into a WAV that is muxed in at the end.
struct AudioTrack {
    an: crate::sound::Analyzer,
    synth: crate::synth::Synth,
    wav: std::io::BufWriter<std::fs::File>,
    wav_path: PathBuf,
    /// where ffmpeg writes the silent video before muxing
    video_path: PathBuf,
    samples: u64,
    buf: Vec<f32>,
}

const AUDIO_RATE: u32 = 48000;

fn wav_header(w: &mut impl Write, frames: u32) -> std::io::Result<()> {
    let data = frames * 4;
    w.write_all(b"RIFF")?;
    w.write_all(&(36 + data).to_le_bytes())?;
    w.write_all(b"WAVEfmt ")?;
    w.write_all(&16u32.to_le_bytes())?;
    w.write_all(&1u16.to_le_bytes())?; // PCM
    w.write_all(&2u16.to_le_bytes())?;
    w.write_all(&AUDIO_RATE.to_le_bytes())?;
    w.write_all(&(AUDIO_RATE * 4).to_le_bytes())?;
    w.write_all(&4u16.to_le_bytes())?;
    w.write_all(&16u16.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data.to_le_bytes())
}

pub struct Codec {
    pub id: &'static str,
    pub label: &'static str,
    pub ext: &'static str,
}

pub const CODECS: &[Codec] = &[
    Codec { id: "libsvtav1", label: "AV1 (SVT, CPU)", ext: "mkv" },
    Codec { id: "av1_nvenc", label: "AV1 (NVENC)", ext: "mkv" },
    Codec { id: "hevc_nvenc", label: "HEVC (NVENC)", ext: "mp4" },
    Codec { id: "h264_nvenc", label: "H.264 (NVENC)", ext: "mp4" },
    Codec { id: "libx264", label: "H.264 (x264)", ext: "mp4" },
    Codec { id: "libvpx-vp9", label: "VP9 (WebM)", ext: "webm" },
    Codec { id: "libaom-av1", label: "AV1 (libaom, slow)", ext: "mkv" },
    Codec { id: "png", label: "PNG sequence (folder)", ext: "" },
];

/// Which of [`CODECS`] this machine's ffmpeg can actually encode with.
pub fn available_codecs() -> Vec<&'static str> {
    let out = Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output();
    let mut v = vec![];
    if let Ok(o) = out {
        let txt = String::from_utf8_lossy(&o.stdout);
        for c in CODECS {
            if c.id != "png" && txt.lines().any(|l| l.split_whitespace().nth(1) == Some(c.id)) {
                v.push(c.id);
            }
        }
    }
    v.push("png");
    v
}

pub fn codec(id: &str) -> &'static Codec {
    CODECS.iter().find(|c| c.id == id).unwrap_or(&CODECS[CODECS.len() - 1])
}

fn quality_args(id: &str, crf: u32) -> Vec<String> {
    let c = crf.to_string();
    let v: Vec<&str> = match id {
        "libsvtav1" => vec!["-crf", &c, "-preset", "6"],
        "libaom-av1" => vec!["-crf", &c, "-b:v", "0", "-cpu-used", "6", "-row-mt", "1"],
        "libvpx-vp9" => vec!["-crf", &c, "-b:v", "0", "-row-mt", "1", "-deadline", "good", "-cpu-used", "2"],
        "libx264" => vec!["-crf", &c, "-preset", "slow"],
        "h264_nvenc" | "hevc_nvenc" | "av1_nvenc" => vec!["-rc", "vbr", "-cq", &c, "-b:v", "0", "-preset", "p6"],
        _ => vec![],
    };
    v.into_iter().map(String::from).collect()
}

enum Sink {
    Ffmpeg { tx: Option<SyncSender<Vec<u8>>>, child: Child, writer: Option<std::thread::JoinHandle<Result<(), String>>> },
    Png { dir: PathBuf, tx: Option<SyncSender<(u64, Vec<u8>)>>, writer: Option<std::thread::JoinHandle<Result<(), String>>> },
}

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum JobPhase {
    Casting,
    Rendering,
    Done,
    Failed,
    Cancelled,
}

pub struct RenderJob {
    pub phase: JobPhase,
    pub out: PathBuf,
    pub w: u32,
    pub h: u32,
    pub fps: u32,
    pub total_frames: u64,
    pub frame: u64,
    passes: u32,
    subs: u32,
    target: Target,
    thumb: Target,
    sink: Option<Sink>,
    single: Option<Genome>,
    cast: Vec<Genome>,
    cast_target: usize,
    stream: Stream,
    look: Option<Render>,
    pub started: Instant,
    pub message: String,
    loop_phase: f64,
    audio: Option<AudioTrack>,
    auto_cam: Option<crate::autocam::AutoCam>,
}

impl RenderJob {
    /// Begin a render. `current` is the sheep on screen.
    pub fn start(
        engine: Arc<Mutex<Engine>>,
        s: &Settings,
        lib: &Library,
        playlist: &[String],
        current: &Genome,
        look: Option<Render>,
        out: PathBuf,
    ) -> Result<RenderJob, String> {
        let w = (s.render_w.max(16)) & !1;
        let h = (s.render_h.max(16)) & !1;
        let fps = s.render_fps.clamp(1, 240);
        let total_frames = ((s.render_seconds.max(0.1) * fps as f64).round() as u64).max(1);
        let mut cast = vec![];
        let mut single = None;
        match s.render_source {
            RenderSource::Sheep => single = Some(current.clone().settled()),
            RenderSource::Flock => {
                let ids: Vec<String> = if playlist.is_empty() {
                    lib.items.iter().map(|i| i.id.clone()).collect()
                } else {
                    playlist.to_vec()
                };
                cast = ids.iter().filter_map(|id| lib.get(id)).map(|i| i.genome.clone()).collect();
                if cast.is_empty() {
                    return Err("The flock is empty — keep some sheep, or render the current one".into());
                }
                if s.stream_shuffle {
                    stream::shuffle(&mut cast);
                }
            }
            RenderSource::Endless => {}
        }
        let cast_target = if s.render_source == RenderSource::Endless {
            let per = (if s.stream_loop_override { s.stream_loop_secs } else { 12.0 }) * s.loops_per_sheep.max(1) as f64
                + s.stream_trans.max(0.1);
            ((s.render_seconds / per.max(1.0)).ceil() as usize + 1).max(1)
        } else {
            0
        };
        let codec = codec(&s.render_codec);
        let mut audio = None;
        let sink = if codec.id == "png" {
            std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
            let (tx, rx) = sync_channel::<(u64, Vec<u8>)>(4);
            let dir = out.clone();
            let writer = std::thread::spawn(move || {
                for (i, px) in rx {
                    let p = dir.join(format!("frame_{i:05}.png"));
                    crate::headless::write_png(&p.to_string_lossy(), w, h, &px)?;
                }
                Ok(())
            });
            Sink::Png { dir: out.clone(), tx: Some(tx), writer: Some(writer) }
        } else {
            if s.render_audio {
                let ext = out.extension().and_then(|e| e.to_str()).unwrap_or("mkv").to_string();
                let video_path = out.with_extension(format!("video.{ext}"));
                let wav_path = out.with_extension("audio.wav");
                let f = std::fs::File::create(&wav_path).map_err(|e| format!("{}: {e}", wav_path.display()))?;
                let mut wav = std::io::BufWriter::new(f);
                wav_header(&mut wav, 0).map_err(|e| e.to_string())?;
                audio = Some(AudioTrack {
                    an: Default::default(),
                    synth: crate::synth::Synth::new(AUDIO_RATE as f32),
                    wav,
                    wav_path,
                    video_path,
                    samples: 0,
                    buf: vec![],
                });
            }
            let video_out = audio.as_ref().map_or(out.clone(), |a| a.video_path.clone());
            let mut cmd = Command::new("ffmpeg");
            cmd.args(["-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba"])
                .args(["-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i", "-"])
                .args(["-c:v", codec.id])
                .args(quality_args(codec.id, s.render_crf))
                .args(["-pix_fmt", "yuv420p"])
                .args(["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"])
                .arg(&video_out)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::piped());
            let mut child = cmd.spawn().map_err(|e| format!("could not start ffmpeg: {e}"))?;
            let mut stdin = child.stdin.take().unwrap();
            let (tx, rx) = sync_channel::<Vec<u8>>(4);
            let writer = std::thread::spawn(move || {
                for px in rx {
                    stdin.write_all(&px).map_err(|e| format!("ffmpeg stopped accepting frames: {e}"))?;
                }
                Ok(())
            });
            Sink::Ffmpeg { tx: Some(tx), child, writer: Some(writer) }
        };
        let side = s.points.clamp(64, 2048);
        let mut target = Target::new(engine.clone(), w, h, s.render_ss.clamp(1, 3), side);
        target.mode = Mode::Refine;
        let thumb = Target::new(engine, 256, 160, 1, 128);
        let mut stream = Stream::default();
        stream.active = true;
        stream.restart(s);
        Ok(RenderJob {
            phase: if s.render_source == RenderSource::Endless { JobPhase::Casting } else { JobPhase::Rendering },
            out,
            w,
            h,
            fps,
            total_frames,
            frame: 0,
            passes: s.render_passes.max(1),
            subs: s.render_shutter.clamp(1, 24),
            target,
            thumb,
            sink: Some(sink),
            single,
            cast,
            cast_target,
            stream,
            look,
            started: Instant::now(),
            message: String::new(),
            loop_phase: 0.0,
            audio,
            // already flying from the first frame
            auto_cam: s.render_auto_cam.then(|| crate::autocam::AutoCam::flying()),
        })
    }

    pub fn progress(&self) -> f32 {
        match self.phase {
            JobPhase::Casting => 0.1 * self.cast.len() as f32 / self.cast_target.max(1) as f32,
            JobPhase::Rendering => 0.1 + 0.9 * self.frame as f32 / self.total_frames as f32,
            _ => 1.0,
        }
    }

    pub fn eta_secs(&self) -> Option<f64> {
        if self.phase != JobPhase::Rendering || self.frame < 3 {
            return None;
        }
        let el = self.started.elapsed().as_secs_f64();
        Some(el / self.frame as f64 * (self.total_frames - self.frame) as f64)
    }

    pub fn cancel(&mut self) {
        self.finish(true);
        self.phase = JobPhase::Cancelled;
        self.message = "Render cancelled".into();
    }

    /// Do up to `budget` of work. Returns true while the job is running.
    pub fn tick(&mut self, s: &Settings, lib: &Library, budget: std::time::Duration) -> bool {
        let t0 = Instant::now();
        while t0.elapsed() < budget {
            match self.phase {
                JobPhase::Casting => self.cast_one(s, lib),
                JobPhase::Rendering => {
                    if let Err(e) = self.render_frame(s, lib) {
                        self.finish(true);
                        self.phase = JobPhase::Failed;
                        self.message = e;
                    }
                }
                _ => return false,
            }
        }
        matches!(self.phase, JobPhase::Casting | JobPhase::Rendering)
    }

    fn cast_one(&mut self, s: &Settings, lib: &Library) {
        if self.cast.len() >= self.cast_target {
            self.phase = JobPhase::Rendering;
            self.started = Instant::now();
            return;
        }
        // breed and audition one sheep, exactly as the endless stream would
        let fallback = genome::random_genome(crate::rng::random_u32(), &s.gen_opts());
        let mut tmp = Stream::default();
        tmp.active = true;
        let mut ss = s.clone();
        ss.stream_source = crate::library::StreamSource::Endless;
        ss.stream_drift_on = false;
        let mut ctx = Ctx { lib, thumb: &mut self.thumb, settings: &ss, cast: None, look: self.look.as_ref() };
        if self.cast.is_empty() {
            let mut g = stream::apply_look(fallback, self.look.as_ref());
            if let Some(c) = s.held() {
                genome::hold_camera(&mut g, c);
            }
            ctx.thumb.auto_fit(&mut g, 20);
            self.cast.push(g);
            return;
        }
        // force an immediate handover: loops_left 0 makes the next step advance
        let cur = self.cast.last().unwrap().clone();
        tmp.current = Some(cur.clone());
        tmp.loops_left = 0;
        tmp.mode = stream::Phase::Play;
        let _ = tmp.step(0.0, &cur, 0.0, &mut ctx);
        if let Some(n) = tmp.next.take() {
            self.cast.push(n);
        }
    }

    fn genome_at_sub(&mut self, dt: f64, s: &Settings, lib: &Library) -> Genome {
        if let Some(g) = &self.single {
            if g.loop_enabled() {
                self.loop_phase += dt / g.loop_seconds();
                self.loop_phase -= self.loop_phase.floor();
                return genome::apply_loop(g, self.loop_phase);
            }
            return g.clone();
        }
        let fallback = self.cast.first().cloned().unwrap_or_else(|| genome::new_genome(1));
        let mut ctx = Ctx { lib, thumb: &mut self.thumb, settings: s, cast: Some(&self.cast), look: self.look.as_ref() };
        self.stream.step(dt, &fallback, 0.0, &mut ctx)
    }

    fn render_frame(&mut self, s: &Settings, lib: &Library) -> Result<(), String> {
        if self.frame >= self.total_frames {
            self.finish(false);
            if self.phase != JobPhase::Failed {
                self.phase = JobPhase::Done;
                self.message = format!("Saved {}", self.out.display());
            }
            return Ok(());
        }
        let dt = 1.0 / self.fps as f64;
        let sub_dt = dt / self.subs as f64;
        let per_sub = (self.passes / self.subs).max(1);
        self.target.clear_accum();
        let mut last_g = None;
        for k in 0..self.subs {
            let mut g = self.genome_at_sub(if self.frame == 0 && k == 0 { 0.0 } else { sub_dt }, s, lib);
            if let Some(c) = s.held() {
                genome::hold_camera(&mut g, c);
            }
            if let Some(ac) = self.auto_cam.as_mut() {
                ac.step(sub_dt, s.auto_cam_speed);
                crate::autocam::apply(&mut g.camera, &ac.offsets(s.auto_cam_depth));
            }
            let first = self.frame == 0 && k == 0;
            self.target.set_genome(&g, !first);
            if first {
                self.target.reset_points(g.seed.max(1));
            }
            let spin = g.camera.spin;
            if spin.abs() > 1e-6 {
                self.target.spin_angle += spin * sub_dt;
            }
            let orbit = g.camera.orbit;
            if orbit.abs() > 1e-6 {
                self.target.orbit_angle += orbit * sub_dt;
            }
            self.target.step(per_sub);
            last_g = Some(g);
        }
        if let (Some(a), Some(g)) = (self.audio.as_mut(), last_g.as_ref()) {
            let probe = self.target.probe_now();
            let clock = self.single.as_ref().filter(|g| g.loop_enabled()).map(|g| (self.loop_phase, g.loop_seconds()));
            let (scene, hits) = a.an.update(
                &crate::sound::Frame {
                    g,
                    probe: probe.as_deref(),
                    orbit_angle: self.target.orbit_angle,
                    spin_angle: self.target.spin_angle,
                    dt,
                    loop_clock: clock,
                },
                s,
            );
            a.synth.set_scene(&scene);
            for h in &hits {
                a.synth.hit(h);
            }
            let end = ((self.frame + 1) * AUDIO_RATE as u64) / self.fps as u64;
            let n = (end - a.samples) as usize;
            a.buf.resize(n * 2, 0.0);
            a.synth.render(&mut a.buf);
            let mut bytes = Vec::with_capacity(n * 4);
            for x in &a.buf {
                bytes.extend_from_slice(&((x.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
            }
            a.wav.write_all(&bytes).map_err(|e| format!("writing audio: {e}"))?;
            a.samples = end;
        }
        self.target.present();
        let px = self.target.read_pixels();
        match self.sink.as_mut() {
            Some(Sink::Ffmpeg { tx: Some(tx), .. }) => {
                tx.send(px).map_err(|_| self.collect_error().unwrap_or_else(|| "ffmpeg exited early".into()))?
            }
            Some(Sink::Png { tx: Some(tx), .. }) => tx.send((self.frame, px)).map_err(|_| "PNG writer stopped".to_string())?,
            _ => return Err("no output".into()),
        }
        self.frame += 1;
        Ok(())
    }

    fn collect_error(&mut self) -> Option<String> {
        if let Some(Sink::Ffmpeg { child, .. }) = self.sink.as_mut() {
            let _ = child.wait();
            let mut err = String::new();
            if let Some(mut e) = child.stderr.take() {
                use std::io::Read;
                let _ = e.read_to_string(&mut err);
            }
            if !err.trim().is_empty() {
                return Some(format!("ffmpeg: {}", err.trim()));
            }
        }
        None
    }

    fn finish(&mut self, abort: bool) {
        let Some(sink) = self.sink.take() else { return };
        match sink {
            Sink::Ffmpeg { mut tx, mut child, mut writer } => {
                drop(tx.take());
                let wres = writer.take().map(|w| w.join());
                if abort {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = std::fs::remove_file(&self.out);
                    if let Some(a) = self.audio.take() {
                        let _ = std::fs::remove_file(&a.video_path);
                        let _ = std::fs::remove_file(&a.wav_path);
                    }
                    return;
                }
                let status = child.wait();
                let mut err = String::new();
                if let Some(mut e) = child.stderr.take() {
                    use std::io::Read;
                    let _ = e.read_to_string(&mut err);
                }
                let ok = matches!(status, Ok(s) if s.success()) && matches!(wres, Some(Ok(Ok(()))));
                if !ok {
                    self.phase = JobPhase::Failed;
                    self.message = format!("ffmpeg failed: {}", err.trim());
                } else if let Some(a) = self.audio.take() {
                    if let Err(e) = Self::mux(a, &self.out) {
                        self.phase = JobPhase::Failed;
                        self.message = e;
                    }
                }
            }
            Sink::Png { mut tx, mut writer, dir } => {
                drop(tx.take());
                if let Some(Ok(Err(e))) = writer.take().map(|w| w.join()) {
                    self.phase = JobPhase::Failed;
                    self.message = format!("writing PNGs in {}: {e}", dir.display());
                }
            }
        }
    }
}

impl RenderJob {
    /// Put the soundtrack into the video.
    fn mux(a: AudioTrack, out: &std::path::Path) -> Result<(), String> {
        use std::io::{Seek, SeekFrom};
        let mut wav = a.wav;
        wav.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        wav_header(&mut wav, a.samples as u32).map_err(|e| e.to_string())?;
        wav.flush().map_err(|e| e.to_string())?;
        drop(wav);
        let ext = out.extension().and_then(|e| e.to_str()).unwrap_or("");
        let acodec: &[&str] = match ext {
            "mp4" | "mov" => &["-c:a", "aac", "-b:a", "256k"],
            _ => &["-c:a", "libopus", "-b:a", "192k"],
        };
        let res = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(&a.video_path)
            .arg("-i")
            .arg(&a.wav_path)
            .args(["-map", "0:v", "-map", "1:a", "-c:v", "copy"])
            .args(acodec)
            .arg("-shortest")
            .arg(out)
            .output()
            .map_err(|e| format!("could not start ffmpeg: {e}"))?;
        let _ = std::fs::remove_file(&a.wav_path);
        if !res.status.success() {
            return Err(format!("adding the sound failed: {}", String::from_utf8_lossy(&res.stderr).trim()));
        }
        let _ = std::fs::remove_file(&a.video_path);
        Ok(())
    }
}

impl Drop for RenderJob {
    fn drop(&mut self) {
        if self.sink.is_some() {
            self.finish(true);
        }
    }
}

/// Render a high-quality still of `g` at `w`×`h`. Returns RGBA8.
pub fn still(engine: Arc<Mutex<Engine>>, g: &Genome, w: u32, h: u32, passes: u32, points: u32) -> Vec<u8> {
    let mut t = Target::new(engine, w, h, 2, points.clamp(256, 2048));
    t.set_genome(g, false);
    t.warm();
    t.render_still(g, passes, 48);
    t.read_pixels()
}

pub fn default_video_dir() -> PathBuf {
    dirs::video_dir().or_else(dirs::home_dir).unwrap_or_else(|| PathBuf::from("."))
}

pub fn default_picture_dir() -> PathBuf {
    dirs::picture_dir().or_else(dirs::home_dir).unwrap_or_else(|| PathBuf::from("."))
}

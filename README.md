# Electric Shepherd (native)

A native Rust rewrite of [Electric Shepherd](https://github.com/lytt-le/electric-shepherd): a fractal-flame breeder with animated loops, morphing streams, evolution and offline video rendering. It is built on `wgpu` (Vulkan, Metal or DX12) and `egui`.

Sheep are **three-dimensional**: transforms are 3D affine maps, there are native 3D variations, and the camera can orbit, tilt, use perspective and depth of field. Web-app sheep still import, as flat sheep (their depth terms are zero), but 3D sheep do not render in the web app. With the 3D option under Sheep → New sheep turned off, the same seed generates the same sheep as the web app.

## 3D

- **Transforms.** Each transform has a depth row besides its 2D affine (Transforms → Depth): `x += xz·z`, `y += yz·z`, `z' = zx·x + zy·y + zz·z + zt`. *Extrude* gives a transform random depth plus a tilt out of the plane. A tilt is a rotation, so it never makes a transform less contractive.
- **Variations.** All 81 planar variations act on x and y and scale z by their weight. The new native 3D variations are spherical3D, julia3D, bubble3D, hemisphere, blur3D, sinusoidal3D, tube and twist3D. zcone and zwave only add depth.
- **Camera** (Sheep → Camera): orbit, tilt, perspective, depth of field with focus, and orbit speed. *Same camera for every sheep* (on by default) keeps roll, orbit, tilt, perspective, depth of field and their speeds when the sheep changes, in the app, in streams and in rendered video. Each sheep is still centred and zoomed to fit, and a running orbit carries on across sheep. Perspective and blur are relative to the frame, so they look the same at any zoom. *Fit* measures the flame from the front and from the side, so the camera orbits about the flame's real centre. For an orbiting sheep, Fit also leaves room for the side view.
- **Motion.** New loop channels: Camera orbit (one full turn per loop), Camera tilt, Focus pull and Transform depth. Evolution gains *depth* mutations (reshape, extrude or add a 3D variation) and *view* mutations; drift keeps the view fixed.
- **Mouse.** Right-drag orbits and tilts, Shift-drag rolls.

## Build and run

```sh
cargo build --release
./target/release/electric-shepherd
```

Command-line modes (no window):

```sh
electric-shepherd --still SEED OUT.png [W H PASSES]           # render one sheep
electric-shepherd --video OUT.mkv [SECONDS] [sheep|flock|endless]
electric-shepherd --turntable SEED OUT.mkv [SECONDS]          # one orbit around a sheep
electric-shepherd --sound-demo OUT.mkv [SEED]                 # hear the sound follow the sheep
electric-shepherd --bench [N]                                 # chaos-game throughput
```

Video output needs `ffmpeg` on `PATH`. Without it, video falls back to a PNG sequence.

## Sound

Every sheep sounds different, and the sound comes from the sheep itself:

- **Each part of the sheep is a voice, placed where that part is.** The GPU samples 4096 of its points every frame, tagged with the transform that made each one. Each transform's voice sounds from the middle of its part of the flame, and its grains come from the actual sampled points. The listener is the camera, so orbiting, tilting and flying with free cam move you among the voices. Sounds behind you are duller, and nearer ones are louder. With Doppler on, pitch bends as you fly past.
- **What a part sounds like comes from what it is.** Each variation has its own timbre (FM ratio, brightness, noise, folding) and its own mix of three ways of playing: a sustained drone, a plucked string, and a cloud of grains. A transform blends these by its variation weights, and each parameter's setting nudges the sound. A part's size sets its octave (small parts are high). Its colour picks the scale degree, its brightness opens the filter, and its hue picks a vowel. Rotation gives a tremolo and shear gives a detune.
- **The whole sheep picks the music.** Its structure chooses one of twelve scales (including slendro, pelog and Bohlen–Pierce), and its palette sets the key. Each part plucks a Euclidean rhythm sized by its weight, locked to the loop.
- **Change is heard as it happens.** Each part, and the whole image (brightness, gamma, glow, final transform, view), is watched over a 0.6 s window. A sudden change strikes: bright and ringing if that part brightened, a falling thud if it darkened, sounding from where the change was. The faster the change, the sharper the attack. A slow morph doesn't strike. Its notes glide, and a soft shimmer swells while it moves. Parts that appear or vanish all at once are heard arriving or going.

The Sound tab has the mix (volume, reverb, reactivity, drones, strings, grains and spatial width). It also lists what each voice is playing and where it is heard. Rendered videos include the sound (Opus in MKV and WebM, AAC in MP4).

`electric-shepherd --sound-demo OUT.mkv [SEED]` renders a scripted tour: hold, a slow morph, four sudden mutations, a quick morph, then a fly-in. It prints every hit.

## Keys

| Key | Action | Key | Action |
|---|---|---|---|
| R | new random sheep | G | 3D grid on / off |
| T | auto cam on / off | P | play / pause |
| ← / → | previous / next sheep | | |
| M | mutate | E | save PNG still |
| F | frame sheep, reset view | V / F11 | fullscreen |
| K | keep (add to flock) | U | hide / show panel |
| C | clear exposure | H | overlay |
| + / − | passes per frame | | |

**Auto cam** (tick box in the top bar, or T): the camera flies by itself, slowly orbiting, rising and falling, and drifting from a wide view to inside the flame, always looking at the sheep's centre with it in focus. The path is a sum of slow sines with unrelated periods, so it is smooth and never quite repeats, and it eases in and out over four seconds. It rides on top of whatever is playing, so in a stream it follows each sheep's framing through the morphs. Speed and how close it flies are under Sheep → Camera. Turning on free cam takes over from wherever auto cam had got to, and turning on auto cam switches free cam off. Tick "Auto cam" in the Render tab to fly the camera in rendered video too.

**Free cam** (tick box in the top bar): the app captures the mouse. Moving it turns the camera about its eye, W / S fly forward and back, A / D strafe, Space rises, Ctrl falls, and Shift flies 4× faster. Esc, or switching away from the window, releases the mouse. A running camera orbit pauses while free cam is on. Without perspective there is no eye, so the mouse orbits and W / S zoom. Double-click resets the view.

**Pause** (top bar, or P) freezes the sheep and fades the music out, but the camera stays free: free cam, the mouse, auto cam and a camera orbit keep moving round the frozen sheep. A spin freezes with the sheep. When the camera stops, the still picture refines for a moment and then rests.

Mouse on the canvas: drag to pan, wheel to zoom, right-drag to orbit and tilt, Shift-drag to roll, double-click to reset.

## Where things live

- Flock: `~/.local/share/electric-shepherd/flock.json`, plus `thumbs/*.png`
- Settings: `~/.config/electric-shepherd/settings.json`

## Performance

Measured on an RTX 4070 Ti SUPER, 1920×1080 with 2× supersampling, 512² particles, on the same six genomes in both apps (flat sheep, for a like-for-like comparison):

| | samples / s |
|---|---|
| Original (WebGL2, Firefox, same GPU) | 2.1 G |
| Native, generic shader | 4.8 G |
| Native, specialised shader | **5.9 G** (≈2.8×) |
| Native, float-atomic fallback | 3.9 G |

What changed from the WebGL design:

- **Iterate and splat in one compute dispatch.** Each GPU thread keeps its point and RNG in registers for up to 48 iterations and splats every sample with atomics. The WebGL version ping-ponged a float state texture once per iteration and then drew every point as a `GL_POINT` with additive blending.
- **Two atomics per sample instead of four.** Where the GPU supports 64-bit atomics, RGBA goes into two `u64`s as four 32-bit fixed-point lanes. Stochastic rounding keeps the quantisation unbiased. The lanes are sized per step so they can never carry into each other, and a resolve pass folds them into the float buffer, with the trail fade in the same pass. GPUs without 64-bit atomics use `f32` atomics.
- **Per-sheep specialised shaders.** A variant of the chaos game is compiled for each sheep's exact set of variations, on a background thread, so each transform calls only its own variations instead of an 81-way switch. The generic shader runs until it is ready, so a new sheep never stalls a frame. Toggle it in Quality.
- **Particles seeded on the GPU**, so there is no upload on reset.
- **Palette lookup** uses a binary search, and morphs blend palettes at 64 resolved linear stops.
- **Video is piped straight into ffmpeg** (AV1, HEVC, H.264 or VP9; NVENC when available) on a writer thread. The browser version held a WebM or ZIP in memory.

Set `ES_NO_INT64=1` to force the float-atomic path for comparison.

3D costs nothing measurable. The extra depth row and projection are a few multiply-adds per iteration, while the time goes into the splat atomics. The benchmark on 3D sheep gives 5.0 G (generic) and 6.2 G (specialised) samples/s.

## Not ported

- The original audio. Sound was rebuilt from scratch instead (see above).
- Live canvas recording (MediaRecorder). The offline video renderer replaces it and can render far more passes per frame.
- The Windows 98 theme, the mobile layout and the F1 help overlay.

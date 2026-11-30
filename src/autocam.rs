//! Auto cam: a slow, endlessly varying flight around and through the sheep.
//!
//! The camera always looks at the sheep's centre (its fitted look-at point)
//! and moves round it: a steady orbit, a tilt that rises and falls, and a
//! dolly that drifts from a wide view to inside the flame. Our camera keeps
//! its field of view fixed, so moving in is a zoom: the eye sits
//! 1 / (perspective × zoom) from the centre, and at the closest it is inside
//! the flame.
//!
//! Every part of the path is a sum of slow sines with unrelated periods, so
//! it is smooth in position, speed and acceleration and never quite repeats.
//! Switching on or off eases in or out over a few seconds. The path is an
//! offset on top of whatever is playing, so it works the same on a still
//! sheep, a loop or a stream.

/// Seconds to ease in or out.
const EASE: f64 = 4.0;
/// Orbit speed at speed 1 (radians per second): a turn a minute.
const ORBIT: f64 = 0.105;
/// The perspective auto cam needs so moving in is moving closer.
pub const MIN_PERSP: f64 = 0.3;

#[derive(Default)]
pub struct AutoCam {
    pub on: bool,
    /// 0..1 progress of the ease in/out
    u: f64,
    /// path time
    t: f64,
    /// orbit travelled so far
    yaw: f64,
}

/// What auto cam adds to the camera this frame.
#[derive(Clone, Copy, Default)]
pub struct Offsets {
    /// how far eased in, 0..1
    pub amount: f64,
    pub yaw: f64,
    pub pitch: f64,
    /// zoom as a log factor: + is closer
    pub dolly: f64,
    pub roll: f64,
}

fn smooth(u: f64) -> f64 {
    // smootherstep: zero speed and acceleration at both ends
    let u = u.clamp(0.0, 1.0);
    u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
}

impl AutoCam {
    /// Already fully eased in (for renders, which start mid-flight).
    pub fn flying() -> AutoCam {
        AutoCam { on: true, u: 1.0, ..Default::default() }
    }

    /// Anything still moving (on, or easing out)?
    pub fn active(&self) -> bool {
        self.on || self.u > 0.0
    }

    pub fn step(&mut self, dt: f64, speed: f64) {
        let dt = dt.min(0.1);
        self.u = (self.u + if self.on { dt } else { -dt } / EASE).clamp(0.0, 1.0);
        let a = smooth(self.u);
        let speed = speed.clamp(0.05, 4.0);
        self.t += dt * speed;
        self.yaw += ORBIT * speed * a * dt;
    }

    /// When auto cam has eased out completely, the orbit it travelled, to
    /// keep (so the view does not swing back).
    pub fn take_orbit(&mut self) -> Option<f64> {
        if !self.on && self.u == 0.0 && self.yaw != 0.0 {
            let y = self.yaw;
            self.yaw = 0.0;
            return Some(y);
        }
        None
    }

    /// Stop at once and hand back where the camera is, to keep.
    pub fn stop_now(&mut self, depth: f64) -> Offsets {
        let o = self.offsets(depth);
        *self = AutoCam { t: self.t, ..Default::default() };
        o
    }

    /// `depth`: how much closer than the fitted view it goes at the closest.
    pub fn offsets(&self, depth: f64) -> Offsets {
        let a = smooth(self.u);
        if a == 0.0 && self.yaw == 0.0 {
            return Offsets::default();
        }
        let t = self.t;
        let s = |f: f64, p: f64| (f * t + p).sin();
        // the dolly: from a little wider than fitted to `depth` times closer.
        // Cubed, so most of the time is spent outside framing the sheep and
        // the passes through it are brief.
        let lo = 0.85f64.ln();
        let hi = depth.max(1.2).ln();
        let w = 0.5 + 0.5 * (0.62 * s(0.037, 4.0) + 0.38 * s(0.089, 1.3));
        let shape = 2.0 * w * w * w - 1.0;
        Offsets {
            amount: a,
            yaw: self.yaw + a * 0.5 * s(0.061, 0.0),
            pitch: a * (0.42 * s(0.047, 0.7) + 0.18 * s(0.113, 2.1)),
            dolly: a * ((lo + hi) * 0.5 + (hi - lo) * 0.5 * shape),
            roll: a * 0.12 * s(0.029, 0.4),
        }
    }
}

/// Put auto cam's offsets on a camera.
pub fn apply(c: &mut crate::genome::Camera, o: &Offsets) {
    if o.amount <= 0.0 && o.yaw == 0.0 {
        return;
    }
    c.yaw += o.yaw;
    c.pitch = (c.pitch + o.pitch).clamp(-1.4, 1.4);
    c.zoom *= o.dolly.exp();
    c.rotate += o.roll;
    // moving in must mean moving closer, and the sheep stays in focus
    c.persp += (c.persp.max(MIN_PERSP) - c.persp) * o.amount;
    c.focus *= 1.0 - o.amount;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eases_in_and_out_smoothly() {
        let mut a = AutoCam { on: true, ..Default::default() };
        let dt = 1.0 / 60.0;
        let mut prev = a.offsets(5.0);
        let mut prev_v = 0.0;
        for k in 0..(40.0 / dt) as usize {
            if k == (25.0 / dt) as usize {
                a.on = false;
            }
            a.step(dt, 1.0);
            let o = a.offsets(5.0);
            // speed and its change stay small every frame: no jerks
            let v = ((o.yaw - prev.yaw).powi(2) + (o.pitch - prev.pitch).powi(2) + (o.dolly - prev.dolly).powi(2)).sqrt() / dt;
            assert!(v < 0.6, "too fast at {k}: {v}");
            assert!((v - prev_v).abs() / dt < 0.5, "jerk at {k}");
            prev = o;
            prev_v = v;
        }
        // fully eased out: only the orbit travelled is left, to be kept
        assert!(!a.active());
        assert!(a.take_orbit().is_some());
        let o = a.offsets(5.0);
        assert_eq!((o.pitch, o.dolly, o.roll), (0.0, 0.0, 0.0));
    }
}

//! Fixed timestep (accumulator), time_scale, pause e interpolação de transform.
use crate::dt::clamp_dt;
use crate::scene::Transform2D;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TickResult {
    pub steps: u32,
    pub alpha: f32,
    pub fixed_dt: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    pub total_steps: u64,
    pub total_frames: u64,
    pub clamped_frames: u64,
}

#[derive(Debug)]
pub struct FixedTimestep {
    fixed_dt: f32,
    accumulator: f32,
    max_steps_per_frame: u32,
    time_scale: f32,
    paused: bool,
    stats: FrameStats,
}

impl FixedTimestep {
    pub fn new(hz: f32, max_steps_per_frame: u32) -> Self {
        assert!(hz > 0.0 && max_steps_per_frame >= 1);
        Self {
            fixed_dt: 1.0 / hz,
            accumulator: 0.0,
            max_steps_per_frame,
            time_scale: 1.0,
            paused: false,
            stats: FrameStats::default(),
        }
    }
    pub fn fixed_dt(&self) -> f32 {
        self.fixed_dt
    }
    pub fn accumulator(&self) -> f32 {
        self.accumulator
    }
    pub fn time_scale(&self) -> f32 {
        self.time_scale
    }
    pub fn set_time_scale(&mut self, scale: f32) {
        self.time_scale = scale.max(0.0);
    }
    pub fn is_paused(&self) -> bool {
        self.paused
    }
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }
    pub fn stats(&self) -> FrameStats {
        self.stats
    }
    pub fn advance<F: FnMut(f32)>(&mut self, frame_dt: f32, mut on_fixed: F) -> TickResult {
        if self.paused {
            self.stats.total_frames += 1;
            return TickResult {
                steps: 0,
                alpha: (self.accumulator / self.fixed_dt).clamp(0.0, 1.0),
                fixed_dt: self.fixed_dt,
            };
        }
        let max_dt = self.fixed_dt * (self.max_steps_per_frame as f32 + 1.0);
        let scaled = frame_dt.max(0.0) * self.time_scale;
        let clamped_input = scaled > max_dt;
        self.accumulator += clamp_dt(scaled, max_dt);
        let mut steps = 0u32;
        let mut clamped = clamped_input;
        while self.accumulator >= self.fixed_dt && steps < self.max_steps_per_frame {
            on_fixed(self.fixed_dt);
            self.accumulator -= self.fixed_dt;
            steps += 1;
        }
        if self.accumulator >= self.fixed_dt {
            self.accumulator = self.accumulator.min(self.fixed_dt);
            clamped = true;
        }
        self.stats.total_steps += steps as u64;
        self.stats.total_frames += 1;
        if clamped {
            self.stats.clamped_frames += 1;
        }
        TickResult {
            steps,
            alpha: (self.accumulator / self.fixed_dt).clamp(0.0, 1.0),
            fixed_dt: self.fixed_dt,
        }
    }
    pub fn tick_n<F: FnMut(f32)>(&mut self, n: u32, mut on_fixed: F) {
        for _ in 0..n {
            on_fixed(self.fixed_dt);
            self.stats.total_steps += 1;
        }
        self.stats.total_frames += 1;
    }
}

/// Interpolação linear de Transform2D usando o `alpha` retornado por `FixedTimestep::advance`.
pub fn lerp_transform2d(prev: Transform2D, curr: Transform2D, alpha: f32) -> Transform2D {
    let t = alpha.clamp(0.0, 1.0);
    Transform2D {
        position: prev.position + (curr.position - prev.position) * t,
        rotation: prev.rotation + (curr.rotation - prev.rotation) * t,
        scale: prev.scale + (curr.scale - prev.scale) * t,
    }
}

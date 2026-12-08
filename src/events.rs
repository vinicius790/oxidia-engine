//! Eventos double-buffered (v1.0), RNG determinístico PCG32 e easing/tween (v2.0).

/// Eventos visíveis por 2 frames: `update()` descarta os mais antigos.
#[derive(Debug)]
pub struct Events<T> {
    previous: Vec<T>,
    current: Vec<T>,
}
impl<T> Default for Events<T> {
    fn default() -> Self {
        Self { previous: Vec::new(), current: Vec::new() }
    }
}
impl<T> Events<T> {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn send(&mut self, e: T) {
        self.current.push(e);
    }
    pub fn update(&mut self) {
        self.previous.clear();
        std::mem::swap(&mut self.previous, &mut self.current);
    }
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.previous.iter().chain(self.current.iter())
    }
    pub fn len(&self) -> usize {
        self.previous.len() + self.current.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// PCG32 (O'Neill): determinístico entre plataformas.
#[derive(Clone, Debug)]
pub struct Pcg32 {
    state: u64,
    inc: u64,
}
impl Pcg32 {
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut r = Self { state: 0, inc: (stream << 1) | 1 };
        r.next_u32();
        r.state = r.state.wrapping_add(seed);
        r.next_u32();
        r
    }
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(6364136223846793005).wrapping_add(self.inc);
        let xs = (((old >> 18) ^ old) >> 27) as u32;
        xs.rotate_right((old >> 59) as u32)
    }
    /// [0, 1)
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }
    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ease {
    Linear,
    QuadIn,
    QuadOut,
    CubicInOut,
    SineInOut,
}
impl Ease {
    pub fn apply(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Ease::Linear => t,
            Ease::QuadIn => t * t,
            Ease::QuadOut => 1.0 - (1.0 - t) * (1.0 - t),
            Ease::CubicInOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
                }
            }
            Ease::SineInOut => -((std::f32::consts::PI * t).cos() - 1.0) / 2.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Tween {
    pub from: f32,
    pub to: f32,
    pub duration: f32,
    pub ease: Ease,
    elapsed: f32,
}
impl Tween {
    pub fn new(from: f32, to: f32, duration: f32, ease: Ease) -> Self {
        Self { from, to, duration: duration.max(1e-6), ease, elapsed: 0.0 }
    }
    pub fn advance(&mut self, dt: f32) -> f32 {
        self.elapsed = (self.elapsed + dt).min(self.duration);
        self.value()
    }
    pub fn value(&self) -> f32 {
        self.from + (self.to - self.from) * self.ease.apply(self.elapsed / self.duration)
    }
    pub fn finished(&self) -> bool {
        self.elapsed >= self.duration
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn events_live_two_frames() {
        let mut e = Events::new();
        e.send(1);
        e.update();
        assert_eq!(e.len(), 1);
        e.update();
        assert!(e.is_empty());
    }
    #[test]
    fn pcg_deterministic() {
        let (mut a, mut b) = (Pcg32::new(42, 54), Pcg32::new(42, 54));
        for _ in 0..100 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
        assert!((0.0..1.0).contains(&a.next_f32()));
    }
    #[test]
    fn tween_reaches_target() {
        let mut t = Tween::new(0.0, 10.0, 1.0, Ease::CubicInOut);
        t.advance(2.0);
        assert!(t.finished() && (t.value() - 10.0).abs() < 1e-5);
    }
}

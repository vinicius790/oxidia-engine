//! Atlas de texturas (shelf packer), animação de spritesheet, camera shake e sprite batching (v2).
use crate::events::Pcg32;
use crate::math::Vec2;
use crate::rhi::{DrawSprite, RhiDevice};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// Empacotador por prateleiras: simples e determinístico.
pub struct ShelfPacker {
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    row_h: u32,
}
impl ShelfPacker {
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height, x: 0, y: 0, row_h: 0 }
    }
    pub fn pack(&mut self, w: u32, h: u32) -> Option<Rect> {
        if w == 0 || h == 0 || w > self.width {
            return None;
        }
        if self.x + w > self.width {
            self.y += self.row_h;
            self.x = 0;
            self.row_h = 0;
        }
        if self.y + h > self.height {
            return None;
        }
        let r = Rect { x: self.x, y: self.y, w, h };
        self.x += w;
        self.row_h = self.row_h.max(h);
        Some(r)
    }
    /// (uv_min, uv_max) normalizados do retângulo dentro do atlas.
    pub fn uv(&self, r: Rect) -> (Vec2, Vec2) {
        let (fw, fh) = (self.width as f32, self.height as f32);
        (
            Vec2::new(r.x as f32 / fw, r.y as f32 / fh),
            Vec2::new((r.x + r.w) as f32 / fw, (r.y + r.h) as f32 / fh),
        )
    }
}

pub struct SpriteAnimation {
    pub frames: Vec<usize>,
    pub fps: f32,
    pub looped: bool,
    time: f32,
}
impl SpriteAnimation {
    pub fn new(frames: Vec<usize>, fps: f32, looped: bool) -> Self {
        Self { frames, fps: fps.max(1e-3), looped, time: 0.0 }
    }
    pub fn advance(&mut self, dt: f32) -> usize {
        self.time += dt.max(0.0);
        self.frame()
    }
    pub fn frame(&self) -> usize {
        if self.frames.is_empty() {
            return 0;
        }
        let n = (self.time * self.fps) as usize;
        let i = if self.looped { n % self.frames.len() } else { n.min(self.frames.len() - 1) };
        self.frames[i]
    }
    pub fn finished(&self) -> bool {
        !self.looped && (self.time * self.fps) as usize >= self.frames.len()
    }
}

/// Screen shake por "trauma" (quadrático), determinístico via PCG32.
pub struct CameraShake {
    pub trauma: f32,
    pub max_offset: f32,
    pub decay: f32,
    rng: Pcg32,
}
impl CameraShake {
    pub fn new(seed: u64, max_offset: f32, decay: f32) -> Self {
        Self { trauma: 0.0, max_offset, decay, rng: Pcg32::new(seed, 1) }
    }
    pub fn add_trauma(&mut self, t: f32) {
        self.trauma = (self.trauma + t).clamp(0.0, 1.0);
    }
    pub fn update(&mut self, dt: f32) -> Vec2 {
        let s = self.trauma * self.trauma * self.max_offset;
        let off = if s > 0.0 {
            Vec2::new(self.rng.range_f32(-1.0, 1.0) * s, self.rng.range_f32(-1.0, 1.0) * s)
        } else {
            Vec2::ZERO
        };
        self.trauma = (self.trauma - self.decay * dt).max(0.0);
        off
    }
}

/// Acumula sprites com camada e os envia ordenados (estável) ao RHI.
#[derive(Default)]
pub struct SpriteBatch {
    items: Vec<(i32, DrawSprite)>,
}
impl SpriteBatch {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn push(&mut self, layer: i32, s: DrawSprite) {
        self.items.push((layer, s));
    }
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    pub fn flush<R: RhiDevice>(&mut self, rhi: &mut R) -> usize {
        self.items.sort_by_key(|(l, _)| *l);
        let n = self.items.len();
        for (_, s) in self.items.drain(..) {
            rhi.draw_sprite(&s);
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Color;
    use crate::rhi::NullRhi;
    #[test]
    fn packer_wraps_rows_and_rejects_overflow() {
        let mut p = ShelfPacker::new(64, 64);
        let a = p.pack(40, 20).unwrap();
        let b = p.pack(40, 10).unwrap();
        assert_eq!((a.x, a.y), (0, 0));
        assert_eq!((b.x, b.y), (0, 20));
        assert!(p.pack(65, 1).is_none());
        assert!(p.pack(10, 100).is_none());
    }
    #[test]
    fn animation_loops_and_finishes() {
        let mut a = SpriteAnimation::new(vec![5, 6, 7], 10.0, true);
        assert_eq!(a.advance(0.15), 6);
        let mut b = SpriteAnimation::new(vec![1, 2], 10.0, false);
        assert_eq!(b.advance(5.0), 2);
        assert!(b.finished());
    }
    #[test]
    fn shake_decays_to_zero() {
        let mut s = CameraShake::new(7, 1.0, 2.0);
        assert_eq!(s.update(0.1), Vec2::ZERO);
        s.add_trauma(1.0);
        assert!(s.update(0.1).length() >= 0.0);
        for _ in 0..100 {
            s.update(0.1);
        }
        assert_eq!(s.update(0.1), Vec2::ZERO);
    }
    #[test]
    fn batch_sorts_by_layer() {
        let mk = |x: f32| DrawSprite {
            center: Vec2::new(x, 0.0),
            half_extents: Vec2::ONE,
            color: Color::WHITE,
            texture: None,
            rotation: 0.0,
        };
        let mut b = SpriteBatch::new();
        b.push(2, mk(2.0));
        b.push(0, mk(0.0));
        b.push(1, mk(1.0));
        let mut rhi = NullRhi::new(8, 8);
        assert_eq!(b.flush(&mut rhi), 3);
        let xs: Vec<f32> = rhi.sprites.iter().map(|s| s.center.x).collect();
        assert_eq!(xs, vec![0.0, 1.0, 2.0]);
    }
}

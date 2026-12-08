//! Tilemap 2D com culling por frustum ortográfico (v2).
use crate::frustum::{Aabb2, OrthoFrustum};
use crate::math::{Color, Vec2};
use crate::rhi::{DrawSprite, RhiDevice};

pub struct Tilemap {
    pub width: usize,
    pub height: usize,
    pub tile_size: f32,
    /// 0 = vazio; n>0 usa `palette[n-1]`.
    pub tiles: Vec<u16>,
}

impl Tilemap {
    pub fn new(width: usize, height: usize, tile_size: f32) -> Self {
        Self { width, height, tile_size, tiles: vec![0; width * height] }
    }
    pub fn set(&mut self, x: usize, y: usize, t: u16) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        self.tiles[y * self.width + x] = t;
        true
    }
    pub fn get(&self, x: usize, y: usize) -> u16 {
        if x >= self.width || y >= self.height {
            0
        } else {
            self.tiles[y * self.width + x]
        }
    }
    /// Intervalo de tiles [x0,x1) × [y0,y1) que intersecta `view` (origem do mapa em (0,0)).
    pub fn visible_range(&self, view: &Aabb2) -> (usize, usize, usize, usize) {
        let s = self.tile_size;
        let cl = |v: f32, max: usize| (v.max(0.0) as usize).min(max);
        let x0 = cl((view.min.x / s).floor(), self.width);
        let y0 = cl((view.min.y / s).floor(), self.height);
        let x1 = cl((view.max.x / s).ceil() + 1.0, self.width);
        let y1 = cl((view.max.y / s).ceil() + 1.0, self.height);
        (x0, x1.max(x0), y0, y1.max(y0))
    }
    /// Desenha só os tiles visíveis; retorna quantos sprites foram emitidos.
    pub fn render<R: RhiDevice>(&self, rhi: &mut R, view: &OrthoFrustum, palette: &[Color]) -> usize {
        let (x0, x1, y0, y1) = self.visible_range(&view.view);
        let half = self.tile_size * 0.5;
        let mut n = 0;
        for y in y0..y1 {
            for x in x0..x1 {
                let t = self.tiles[y * self.width + x];
                if t == 0 {
                    continue;
                }
                let Some(&color) = palette.get(t as usize - 1) else { continue };
                rhi.draw_sprite(&DrawSprite {
                    center: Vec2::new(x as f32 * self.tile_size + half, y as f32 * self.tile_size + half),
                    half_extents: Vec2::new(half, half),
                    color,
                    texture: None,
                    rotation: 0.0,
                });
                n += 1;
            }
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rhi::NullRhi;
    #[test]
    fn only_visible_tiles_drawn() {
        let mut m = Tilemap::new(100, 100, 1.0);
        for y in 0..100 {
            for x in 0..100 {
                m.set(x, y, 1);
            }
        }
        let mut rhi = NullRhi::new(64, 64);
        let f = OrthoFrustum::from_center(Vec2::new(5.0, 5.0), Vec2::new(2.0, 2.0));
        let n = m.render(&mut rhi, &f, &[Color::RED]);
        assert!(n > 0 && n < 100, "{n}");
        assert_eq!(rhi.draw_count(), n);
    }
}

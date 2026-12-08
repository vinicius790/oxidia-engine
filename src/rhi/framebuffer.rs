use crate::math::Color;
#[derive(Clone, Debug)]
pub struct Framebuffer {
    pub width: u32,
    pub height: u32,
    pub color: Vec<u8>,
    pub depth: Vec<f32>,
}
impl Framebuffer {
    pub fn new(width: u32, height: u32) -> Self {
        let n = (width as usize) * (height as usize);
        Self {
            width,
            height,
            color: vec![0; n * 4],
            depth: vec![1.0; n],
        }
    }
    pub fn clear(&mut self, color: Color, depth: f32) {
        for px in self.color.chunks_exact_mut(4) {
            px[0] = color.r;
            px[1] = color.g;
            px[2] = color.b;
            px[3] = color.a;
        }
        self.depth.fill(depth);
    }
    pub fn set_pixel_depth(&mut self, x: i32, y: i32, color: Color, z: f32) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let idx = (y as u32 * self.width + x as u32) as usize;
        // `>`: z igual sobrepõe (sprites 2D coplanares seguem a ordem de desenho).
        if z > self.depth[idx] {
            return;
        }
        let i = idx * 4;
        if color.a < 255 {
            // Alpha blending: não escreve depth (translúcido).
            let dst = Color::rgba(
                self.color[i],
                self.color[i + 1],
                self.color[i + 2],
                self.color[i + 3],
            );
            let out = color.blend_over(dst);
            self.color[i] = out.r;
            self.color[i + 1] = out.g;
            self.color[i + 2] = out.b;
            self.color[i + 3] = out.a;
            return;
        }
        self.depth[idx] = z;
        self.color[i] = color.r;
        self.color[i + 1] = color.g;
        self.color[i + 2] = color.b;
        self.color[i + 3] = color.a;
    }
    pub fn get_pixel(&self, x: u32, y: u32) -> Color {
        let i = ((y * self.width + x) * 4) as usize;
        Color::rgba(
            self.color[i],
            self.color[i + 1],
            self.color[i + 2],
            self.color[i + 3],
        )
    }
    pub fn fnv1a64(&self) -> u64 {
        let mut hash: u64 = 0xcbf29ce484222325;
        for &b in &self.color {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash
    }
    /// Conta quantos pixels diferem entre dois framebuffers de mesmo tamanho.
    pub fn diff_pixels(&self, other: &Self) -> usize {
        if self.width != other.width || self.height != other.height {
            return (self.width as usize) * (self.height as usize);
        }
        self.color
            .chunks_exact(4)
            .zip(other.color.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count()
    }
    /// PSNR (Peak Signal-to-Noise Ratio em dB) para testes de regressão visual.
    pub fn psnr(&self, other: &Self) -> f64 {
        if self.width != other.width || self.height != other.height || self.color.is_empty() {
            return 0.0;
        }
        let mut mse = 0.0f64;
        for (&a, &b) in self.color.iter().zip(other.color.iter()) {
            let d = a as f64 - b as f64;
            mse += d * d;
        }
        mse /= self.color.len() as f64;
        if mse <= 1e-12 {
            f64::INFINITY
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }
    /// Downsample 2x2 (box filter) para SSAA 2x ou geração de mipmaps.
    pub fn downsample_2x(&self) -> Self {
        let nw = (self.width / 2).max(1);
        let nh = (self.height / 2).max(1);
        let mut out = Self::new(nw, nh);
        for y in 0..nh {
            for x in 0..nw {
                let mut acc = [0u32; 4];
                let mut cnt = 0u32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(self.width - 1);
                        let sy = (y * 2 + dy).min(self.height - 1);
                        let p = self.get_pixel(sx, sy);
                        acc[0] += p.r as u32;
                        acc[1] += p.g as u32;
                        acc[2] += p.b as u32;
                        acc[3] += p.a as u32;
                        cnt += 1;
                    }
                }
                let i = ((y * nw + x) * 4) as usize;
                out.color[i] = (acc[0] / cnt) as u8;
                out.color[i + 1] = (acc[1] / cnt) as u8;
                out.color[i + 2] = (acc[2] / cnt) as u8;
                out.color[i + 3] = (acc[3] / cnt) as u8;
            }
        }
        out
    }
}

//! Geração Procedural, Voxels & Terreno (v5, pure std):
//! - Ruído determinístico Value/Gradient 2D e 3D + FBM (Fractal Brownian Motion)
//! - VoxelChunk 16x16x16 com Greedy Meshing (funde faces coplanares idênticas)
//! - Gerador de Heightmap de terreno com cálculo de normais.

use crate::math::Vec3;

fn hash2(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32)
        .wrapping_mul(374761393)
        .wrapping_add((y as u32).wrapping_mul(668265263))
        .wrapping_add(seed.wrapping_mul(1442695041));
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) & 0x00FF_FFFF) as f32 / 16777216.0
}

fn hash3(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x as u32)
        .wrapping_mul(374761393)
        .wrapping_add((y as u32).wrapping_mul(668265263))
        .wrapping_add((z as u32).wrapping_mul(2147483647))
        .wrapping_add(seed.wrapping_mul(1442695041));
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) & 0x00FF_FFFF) as f32 / 16777216.0
}

fn smooth(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[derive(Clone, Copy, Debug)]
pub struct Noise {
    pub seed: u32,
}

impl Noise {
    pub fn new(seed: u32) -> Self {
        Self { seed }
    }
    pub fn value2d(&self, x: f32, y: f32) -> f32 {
        let ix = x.floor() as i32;
        let iy = y.floor() as i32;
        let fx = smooth(x - ix as f32);
        let fy = smooth(y - iy as f32);
        let a = hash2(ix, iy, self.seed);
        let b = hash2(ix + 1, iy, self.seed);
        let c = hash2(ix, iy + 1, self.seed);
        let d = hash2(ix + 1, iy + 1, self.seed);
        lerp(lerp(a, b, fx), lerp(c, d, fx), fy) * 2.0 - 1.0
    }
    pub fn value3d(&self, x: f32, y: f32, z: f32) -> f32 {
        let (ix, iy, iz) = (x.floor() as i32, y.floor() as i32, z.floor() as i32);
        let (fx, fy, fz) = (smooth(x - ix as f32), smooth(y - iy as f32), smooth(z - iz as f32));
        let c000 = hash3(ix, iy, iz, self.seed);
        let c100 = hash3(ix + 1, iy, iz, self.seed);
        let c010 = hash3(ix, iy + 1, iz, self.seed);
        let c110 = hash3(ix + 1, iy + 1, iz, self.seed);
        let c001 = hash3(ix, iy, iz + 1, self.seed);
        let c101 = hash3(ix + 1, iy, iz + 1, self.seed);
        let c011 = hash3(ix, iy + 1, iz + 1, self.seed);
        let c111 = hash3(ix + 1, iy + 1, iz + 1, self.seed);
        let x00 = lerp(c000, c100, fx);
        let x10 = lerp(c010, c110, fx);
        let x01 = lerp(c001, c101, fx);
        let x11 = lerp(c011, c111, fx);
        lerp(lerp(x00, x10, fy), lerp(x01, x11, fy), fz) * 2.0 - 1.0
    }
    pub fn fbm2d(&self, x: f32, y: f32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
        let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, 1.0, 0.0);
        for _ in 0..octaves {
            sum += self.value2d(x * freq, y * freq) * amp;
            norm += amp;
            amp *= gain;
            freq *= lacunarity;
        }
        if norm > 0.0 { sum / norm } else { 0.0 }
    }
}

// ---------- VoxelChunk 16x16x16 + Greedy Meshing ----------

pub const CHUNK_SIZE: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxelQuad {
    pub origin: [u8; 3],
    pub width: u8,
    pub height: u8,
    /// 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z
    pub face: u8,
    pub block: u16,
}

pub struct VoxelChunk {
    blocks: Vec<u16>,
}

impl Default for VoxelChunk {
    fn default() -> Self {
        Self::new()
    }
}

impl VoxelChunk {
    pub fn new() -> Self {
        Self { blocks: vec![0; CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE] }
    }
    fn idx(x: usize, y: usize, z: usize) -> usize {
        (y * CHUNK_SIZE + z) * CHUNK_SIZE + x
    }
    pub fn get(&self, x: usize, y: usize, z: usize) -> u16 {
        if x < CHUNK_SIZE && y < CHUNK_SIZE && z < CHUNK_SIZE {
            self.blocks[Self::idx(x, y, z)]
        } else {
            0
        }
    }
    pub fn set(&mut self, x: usize, y: usize, z: usize, block: u16) {
        if x < CHUNK_SIZE && y < CHUNK_SIZE && z < CHUNK_SIZE {
            self.blocks[Self::idx(x, y, z)] = block;
        }
    }
    /// Greedy Meshing nas 6 direções: mescla quads coplanares do mesmo `block`.
    pub fn greedy_mesh(&self) -> Vec<VoxelQuad> {
        let mut quads = Vec::new();
        let n = CHUNK_SIZE;
        for axis in 0..3usize {
            let u_axis = (axis + 1) % 3;
            let v_axis = (axis + 2) % 3;
            for back in [false, true] {
                let face = (axis * 2 + if back { 1 } else { 0 }) as u8;
                let mut mask = vec![0u16; n * n];
                for slice in 0..n {
                    mask.fill(0);
                    for v in 0..n {
                        for u in 0..n {
                            let mut p = [0usize; 3];
                            p[axis] = slice;
                            p[u_axis] = u;
                            p[v_axis] = v;
                            let b = self.get(p[0], p[1], p[2]);
                            if b == 0 {
                                continue;
                            }
                            let neighbor = if back {
                                if slice == 0 { 0 } else {
                                    let mut q = p;
                                    q[axis] -= 1;
                                    self.get(q[0], q[1], q[2])
                                }
                            } else if slice + 1 == n {
                                0
                            } else {
                                let mut q = p;
                                q[axis] += 1;
                                self.get(q[0], q[1], q[2])
                            };
                            if neighbor == 0 {
                                mask[v * n + u] = b;
                            }
                        }
                    }
                    // Varredura gulosa na máscara 2D
                    for v in 0..n {
                        let mut u = 0;
                        while u < n {
                            let b = mask[v * n + u];
                            if b == 0 {
                                u += 1;
                                continue;
                            }
                            let mut w = 1;
                            while u + w < n && mask[v * n + (u + w)] == b {
                                w += 1;
                            }
                            let mut h = 1;
                            'grow: while v + h < n {
                                for k in 0..w {
                                    if mask[(v + h) * n + (u + k)] != b {
                                        break 'grow;
                                    }
                                }
                                h += 1;
                            }
                            let mut origin = [0u8; 3];
                            origin[axis] = slice as u8;
                            origin[u_axis] = u as u8;
                            origin[v_axis] = v as u8;
                            quads.push(VoxelQuad {
                                origin,
                                width: w as u8,
                                height: h as u8,
                                face,
                                block: b,
                            });
                            for dv in 0..h {
                                for du in 0..w {
                                    mask[(v + dv) * n + (u + du)] = 0;
                                }
                            }
                            u += w;
                        }
                    }
                }
            }
        }
        quads
    }
}

// ---------- Terreno por Heightmap ----------

pub struct Heightmap {
    pub width: usize,
    pub depth: usize,
    pub heights: Vec<f32>,
}

impl Heightmap {
    pub fn generate(width: usize, depth: usize, noise: Noise, scale: f32, amp: f32) -> Self {
        let mut heights = Vec::with_capacity(width * depth);
        for z in 0..depth {
            for x in 0..width {
                let h = noise.fbm2d(x as f32 * scale, z as f32 * scale, 4, 2.0, 0.5) * amp;
                heights.push(h);
            }
        }
        Self { width, depth, heights }
    }
    pub fn sample(&self, x: usize, z: usize) -> f32 {
        let x = x.min(self.width - 1);
        let z = z.min(self.depth - 1);
        self.heights[z * self.width + x]
    }
    pub fn normal(&self, x: usize, z: usize) -> Vec3 {
        let hl = self.sample(x.saturating_sub(1), z);
        let hr = self.sample(x + 1, z);
        let hd = self.sample(x, z.saturating_sub(1));
        let hu = self.sample(x, z + 1);
        Vec3::new(hl - hr, 2.0, hd - hu).normalized()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_mesh_merges_flat_slab() {
        let mut c = VoxelChunk::new();
        for z in 0..4 {
            for x in 0..4 {
                c.set(x, 0, z, 1);
            }
        }
        // Um bloco 4x1x4 tem exatamente 6 faces fundidas (em vez de 16*6 = 96).
        let quads = c.greedy_mesh();
        assert_eq!(quads.len(), 6);
    }

    #[test]
    fn noise_and_heightmap_are_deterministic() {
        let n = Noise::new(1337);
        let h1 = Heightmap::generate(16, 16, n, 0.1, 10.0);
        let h2 = Heightmap::generate(16, 16, n, 0.1, 10.0);
        assert_eq!(h1.heights, h2.heights);
        assert!(h1.normal(8, 8).y > 0.0);
    }
}

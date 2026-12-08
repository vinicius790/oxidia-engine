//! Pipeline 3D PBR (v3–v4, pure std):
//! - Abstração de CommandBuffer / PipelineDesc / BindGroupLayout (RHI moderna)
//! - Camera3D, Materiais PBR Metallic-Roughness (Cook-Torrance GGX)
//! - Luzes Direcional, Pontual e Spot + ShadowMap2D com PCF 3x3
//! - Atmosfera procedural (Rayleigh/Mie), Visibility Buffer 64-bit
//! - Textura 2D mipmapped (bilinear/trilinear), Grade 3D de Luzes Clustered (Forward+)
//! - G-Buffer Deferred, SSAO em espaço de tela e Passada de Shading PBR Deferred
//! - HdrFramebuffer + Bloom + Tone Mapping (ACES Filmic & AgX) -> Framebuffer RGBA8.

use crate::assets::StaticMesh;
use crate::events::Pcg32;
use crate::math::{Mat4, Vec3, Vec4};
use crate::rhi::Framebuffer;
use crate::spatial3d::Frustum3D;
use std::sync::{Arc, Mutex};

// ---------- Abstrações RHI GPU-ready (v3) ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendMode {
    Opaque,
    AlphaBlend,
    Additive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CullMode {
    None,
    Back,
    Front,
}

#[derive(Clone, Debug)]
pub struct PipelineDesc {
    pub label: String,
    pub vertex_entry: String,
    pub fragment_entry: String,
    pub blend: BlendMode,
    pub cull: CullMode,
    pub depth_write: bool,
}

#[derive(Clone, Debug)]
pub enum RhiCommand {
    BeginPass { label: String, clear_color: Option<[f32; 4]> },
    BindPipeline { id: u32 },
    BindResource { group: u32, binding: u32, resource_id: u32 },
    DrawIndexed { index_count: u32, instance_count: u32 },
    DispatchCompute { x: u32, y: u32, z: u32 },
    EndPass,
}

#[derive(Default, Clone, Debug)]
pub struct CommandEncoder {
    commands: Vec<RhiCommand>,
}

impl CommandEncoder {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn push(&mut self, cmd: RhiCommand) {
        self.commands.push(cmd);
    }
    pub fn commands(&self) -> &[RhiCommand] {
        &self.commands
    }
    pub fn clear(&mut self) {
        self.commands.clear();
    }
}

// ---------- Camera 3D ----------

#[derive(Clone, Copy, Debug)]
pub struct Camera3D {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fovy: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

impl Camera3D {
    pub fn new(eye: Vec3, target: Vec3, aspect: f32) -> Self {
        Self {
            eye,
            target,
            up: Vec3::Y,
            fovy: std::f32::consts::FRAC_PI_3,
            aspect,
            near: 0.1,
            far: 200.0,
        }
    }
    pub fn view(&self) -> Mat4 {
        Mat4::look_at(self.eye, self.target, self.up)
    }
    pub fn projection(&self) -> Mat4 {
        Mat4::perspective(self.fovy, self.aspect, self.near, self.far)
    }
    pub fn view_proj(&self) -> Mat4 {
        self.projection().mul(self.view())
    }
    pub fn frustum(&self) -> Frustum3D {
        Frustum3D::from_view_proj(&self.view_proj())
    }
}

// ---------- PBR Metallic-Roughness (Cook-Torrance GGX) ----------

#[derive(Clone, Copy, Debug)]
pub struct PbrMaterial {
    pub albedo: Vec3,
    pub metallic: f32,
    pub roughness: f32,
    pub ao: f32,
    pub emissive: Vec3,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self {
            albedo: Vec3::new(0.8, 0.8, 0.8),
            metallic: 0.0,
            roughness: 0.5,
            ao: 1.0,
            emissive: Vec3::ZERO,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Light {
    Directional { dir: Vec3, color: Vec3, intensity: f32 },
    Point { pos: Vec3, color: Vec3, intensity: f32, radius: f32 },
    Spot { pos: Vec3, dir: Vec3, color: Vec3, intensity: f32, inner_cos: f32, outer_cos: f32 },
}

fn mul_vec3(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x * b.x, a.y * b.y, a.z * b.z)
}

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    a2 / (std::f32::consts::PI * denom * denom).max(1e-6)
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    n_dot_v / (n_dot_v * (1.0 - k) + k).max(1e-6)
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness)
}

fn fresnel_schlick(cos_theta: f32, f0: Vec3) -> Vec3 {
    let f = (1.0 - cos_theta).clamp(0.0, 1.0).powi(5);
    Vec3::new(
        f0.x + (1.0 - f0.x) * f,
        f0.y + (1.0 - f0.y) * f,
        f0.z + (1.0 - f0.z) * f,
    )
}

/// Avalia iluminação direta PBR (Cook-Torrance GGX) em espaço linear HDR.
pub fn shade_pbr(
    world_pos: Vec3,
    normal: Vec3,
    view_pos: Vec3,
    mat: &PbrMaterial,
    lights: &[Light],
    ambient: Vec3,
) -> Vec3 {
    let n = normal.normalized();
    let v = (view_pos - world_pos).normalized();
    let n_dot_v = n.dot(v).max(1e-4);
    let roughness = mat.roughness.clamp(0.04, 1.0);
    let metallic = mat.metallic.clamp(0.0, 1.0);
    let f0 = Vec3::new(0.04, 0.04, 0.04).lerp(mat.albedo, metallic);

    let mut lo = Vec3::ZERO;
    for light in lights {
        let (l, radiance) = match *light {
            Light::Directional { dir, color, intensity } => ((-dir).normalized(), color * intensity),
            Light::Point { pos, color, intensity, radius } => {
                let delta = pos - world_pos;
                let dist = delta.length().max(1e-4);
                let falloff = (1.0 - (dist / radius.max(1e-3)).powi(4)).clamp(0.0, 1.0);
                let att = (falloff * falloff) / (dist * dist + 1.0);
                (delta * (1.0 / dist), color * (intensity * att))
            }
            Light::Spot { pos, dir, color, intensity, inner_cos, outer_cos } => {
                let delta = pos - world_pos;
                let dist = delta.length().max(1e-4);
                let ldir = delta * (1.0 / dist);
                let theta = (-ldir).dot(dir.normalized());
                let eps = (inner_cos - outer_cos).max(1e-4);
                let cone = ((theta - outer_cos) / eps).clamp(0.0, 1.0);
                let att = cone / (dist * dist + 1.0);
                (ldir, color * (intensity * att))
            }
        };
        let n_dot_l = n.dot(l).max(0.0);
        if n_dot_l <= 0.0 {
            continue;
        }
        let h = (v + l).normalized();
        let n_dot_h = n.dot(h).max(0.0);
        let h_dot_v = h.dot(v).max(0.0);

        let ndf = distribution_ggx(n_dot_h, roughness);
        let g = geometry_smith(n_dot_v, n_dot_l, roughness);
        let f = fresnel_schlick(h_dot_v, f0);

        let specular = f * ((ndf * g) / (4.0 * n_dot_v * n_dot_l).max(1e-4));
        let kd = Vec3::new(1.0 - f.x, 1.0 - f.y, 1.0 - f.z) * (1.0 - metallic);
        let diffuse = mul_vec3(kd, mat.albedo) * (1.0 / std::f32::consts::PI);
        lo = lo + mul_vec3(diffuse + specular, radiance) * n_dot_l;
    }

    let amb = mul_vec3(ambient, mat.albedo) * mat.ao;
    amb + lo + mat.emissive
}

/// Céu atmosférico procedural simplificado (dispersão Rayleigh + disco solar Mie).
pub fn procedural_sky(ray_dir: Vec3, sun_dir: Vec3) -> Vec3 {
    let d = ray_dir.normalized();
    let s = sun_dir.normalized();
    let up = d.y.clamp(0.0, 1.0);
    let horizon = Vec3::new(0.65, 0.78, 0.95);
    let zenith = Vec3::new(0.12, 0.28, 0.65);
    let mut sky = horizon.lerp(zenith, up.powf(0.55));
    let sun_dot = d.dot(s).max(0.0);
    let mie = sun_dot.powf(64.0) * 1.5 + sun_dot.powf(512.0) * 6.0;
    sky = sky + Vec3::new(1.0, 0.92, 0.78) * mie;
    sky
}

// ---------- Shadow Map 2D com PCF 3x3 ----------

pub struct ShadowMap {
    pub width: u32,
    pub height: u32,
    pub depth: Vec<f32>,
    pub light_vp: Mat4,
}

impl ShadowMap {
    pub fn new(width: u32, height: u32, light_vp: Mat4) -> Self {
        Self {
            width,
            height,
            depth: vec![1.0; (width as usize) * (height as usize)],
            light_vp,
        }
    }
    pub fn clear(&mut self) {
        self.depth.fill(1.0);
    }
    pub fn write_depth(&mut self, x: u32, y: u32, z: f32) {
        if x < self.width && y < self.height {
            let idx = (y * self.width + x) as usize;
            if z < self.depth[idx] {
                self.depth[idx] = z;
            }
        }
    }
    /// Amostragem PCF 3x3: retorna fator de iluminação em [0.0 (sombra total), 1.0 (iluminado)].
    pub fn sample_pcf(&self, world_pos: Vec3, bias: f32) -> f32 {
        let p = self
            .light_vp
            .transform_vec4(Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0));
        if p.w.abs() < 1e-6 {
            return 1.0;
        }
        let u = (p.x / p.w) * 0.5 + 0.5;
        let v = 1.0 - ((p.y / p.w) * 0.5 + 0.5);
        let z = (p.z / p.w) * 0.5 + 0.5;
        if u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 || z > 1.0 {
            return 1.0;
        }
        let cx = (u * (self.width as f32 - 1.0)).round() as i32;
        let cy = (v * (self.height as f32 - 1.0)).round() as i32;
        let mut lit = 0.0f32;
        let mut samples = 0.0f32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let sx = (cx + dx).clamp(0, self.width as i32 - 1) as u32;
                let sy = (cy + dy).clamp(0, self.height as i32 - 1) as u32;
                let d = self.depth[(sy * self.width + sx) as usize];
                if z - bias <= d {
                    lit += 1.0;
                }
                samples += 1.0;
            }
        }
        lit / samples
    }
}

// ---------- Visibility Buffer 64-bit ----------

/// Armazena `(mesh_id: u32, tri_id: u32)` empacotados em u64 por pixel (0 = vazio).
pub struct VisibilityBuffer {
    pub width: u32,
    pub height: u32,
    pub ids: Vec<u64>,
    pub depth: Vec<f32>,
}

impl VisibilityBuffer {
    pub fn new(width: u32, height: u32) -> Self {
        let n = (width as usize) * (height as usize);
        Self {
            width,
            height,
            ids: vec![0; n],
            depth: vec![1.0; n],
        }
    }
    pub fn clear(&mut self) {
        self.ids.fill(0);
        self.depth.fill(1.0);
    }
    pub fn pack(mesh_id: u32, tri_id: u32) -> u64 {
        (((mesh_id as u64) + 1) << 32) | (tri_id as u64)
    }
    pub fn unpack(packed: u64) -> Option<(u32, u32)> {
        if packed == 0 {
            return None;
        }
        Some((((packed >> 32) as u32) - 1, (packed & 0xFFFF_FFFF) as u32))
    }
    pub fn write(&mut self, x: u32, y: u32, mesh_id: u32, tri_id: u32, z: f32) {
        if x < self.width && y < self.height {
            let i = (y * self.width + x) as usize;
            if z < self.depth[i] {
                self.depth[i] = z;
                self.ids[i] = Self::pack(mesh_id, tri_id);
            }
        }
    }
    pub fn read(&self, x: u32, y: u32) -> Option<(u32, u32)> {
        if x < self.width && y < self.height {
            Self::unpack(self.ids[(y * self.width + x) as usize])
        } else {
            None
        }
    }
}

// ---------- HDR Framebuffer, Bloom & Tone Mapping (ACES / AgX) ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToneMapper {
    Reinhard,
    AcesFilmic,
    AgX,
}

pub struct HdrFramebuffer {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 3]>,
}

impl HdrFramebuffer {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            pixels: vec![[0.0; 3]; (width as usize) * (height as usize)],
        }
    }
    pub fn set(&mut self, x: u32, y: u32, rgb: Vec3) {
        if x < self.width && y < self.height {
            self.pixels[(y * self.width + x) as usize] = [rgb.x, rgb.y, rgb.z];
        }
    }
    pub fn get(&self, x: u32, y: u32) -> Vec3 {
        let p = self.pixels[(y * self.width + x) as usize];
        Vec3::new(p[0], p[1], p[2])
    }
    /// Bloom simples em espaço linear: extrai pixels acima de `threshold`, aplica blur 3x3 e soma.
    pub fn apply_bloom(&mut self, threshold: f32, intensity: f32) {
        let (w, h) = (self.width as usize, self.height as usize);
        let mut bright = vec![[0.0f32; 3]; w * h];
        for (i, p) in self.pixels.iter().enumerate() {
            let lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            if lum > threshold {
                let s = (lum - threshold) / lum.max(1e-6);
                bright[i] = [p[0] * s, p[1] * s, p[2] * s];
            }
        }
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0.0f32; 3];
                let mut cnt = 0.0f32;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        let b = bright[ny * w + nx];
                        acc[0] += b[0];
                        acc[1] += b[1];
                        acc[2] += b[2];
                        cnt += 1.0;
                    }
                }
                let dst = &mut self.pixels[y * w + x];
                dst[0] += (acc[0] / cnt) * intensity;
                dst[1] += (acc[1] / cnt) * intensity;
                dst[2] += (acc[2] / cnt) * intensity;
            }
        }
    }
    /// Resolve HDR linear para `Framebuffer` RGBA8 sRGB.
    pub fn resolve(&self, exposure: f32, mapper: ToneMapper) -> Framebuffer {
        let mut fb = Framebuffer::new(self.width, self.height);
        for (i, p) in self.pixels.iter().enumerate() {
            let e = [
                (p[0] * exposure).max(0.0),
                (p[1] * exposure).max(0.0),
                (p[2] * exposure).max(0.0),
            ];
            let mapped = match mapper {
                ToneMapper::Reinhard => [e[0] / (1.0 + e[0]), e[1] / (1.0 + e[1]), e[2] / (1.0 + e[2])],
                ToneMapper::AcesFilmic => [aces(e[0]), aces(e[1]), aces(e[2])],
                ToneMapper::AgX => agx_approx(e),
            };
            let srgb = [
                linear_to_srgb(mapped[0]),
                linear_to_srgb(mapped[1]),
                linear_to_srgb(mapped[2]),
            ];
            let o = i * 4;
            fb.color[o] = (srgb[0] * 255.0).round().clamp(0.0, 255.0) as u8;
            fb.color[o + 1] = (srgb[1] * 255.0).round().clamp(0.0, 255.0) as u8;
            fb.color[o + 2] = (srgb[2] * 255.0).round().clamp(0.0, 255.0) as u8;
            fb.color[o + 3] = 255;
        }
        fb
    }
}

fn aces(x: f32) -> f32 {
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

fn agx_approx(rgb: [f32; 3]) -> [f32; 3] {
    // Aproximação sigmoide dessaturada em altas luminâncias (estilo AgX).
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
    let desat = (max_c / (max_c + 2.5)).clamp(0.0, 0.6);
    let lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    let mut out = [0.0; 3];
    for i in 0..3 {
        let v = rgb[i] * (1.0 - desat) + lum * desat;
        let x = v / (v + 0.8);
        out[i] = (x * x * (3.0 - 2.0 * x)).clamp(0.0, 1.0);
    }
    out
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

// ---------- Rasterizador 3D PBR Completo (Software HDR + Shadow Pass) ----------

pub struct PbrInstance<'a> {
    pub mesh: &'a StaticMesh,
    pub model: Mat4,
    pub material: PbrMaterial,
}

fn edge3(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> f32 {
    (cx - ax) * (by - ay) - (cy - ay) * (bx - ax)
}

/// Renderiza uma cena 3D completa com céu atmosférico, sombras PCF 3x3 e shading PBR GGX para `HdrFramebuffer`.
pub fn render_pbr_scene(
    width: u32,
    height: u32,
    camera: &Camera3D,
    instances: &[PbrInstance<'_>],
    lights: &[Light],
    sun_dir: Vec3,
) -> HdrFramebuffer {
    let mut hdr = HdrFramebuffer::new(width, height);
    let mut depth = vec![1.0f32; (width as usize) * (height as usize)];

    // 1) Fundo atmosférico procedural
    let forward = (camera.target - camera.eye).normalized();
    let right = forward.cross(camera.up).normalized();
    let up = right.cross(forward).normalized();
    let half_h = (camera.fovy * 0.5).tan();
    let half_w = half_h * camera.aspect;
    for y in 0..height {
        let sy = 1.0 - 2.0 * ((y as f32 + 0.5) / height as f32);
        for x in 0..width {
            let sx = 2.0 * ((x as f32 + 0.5) / width as f32) - 1.0;
            let ray_dir = (forward + right * (sx * half_w) + up * (sy * half_h)).normalized();
            hdr.set(x, y, procedural_sky(ray_dir, sun_dir));
        }
    }

    // 2) Shadow map direcional 64x64 se existir luz direcional
    let shadow_map = lights.iter().find_map(|l| match *l {
        Light::Directional { dir, .. } => {
            let d = dir.normalized();
            let lvp = Mat4::ortho(-8.0, 8.0, -8.0, 8.0, 0.1, 30.0)
                .mul(Mat4::look_at(-d * 10.0, Vec3::ZERO, Vec3::Y));
            let mut sm = ShadowMap::new(64, 64, lvp);
            for inst in instances {
                let mvp = lvp.mul(inst.model);
                for tri in inst.mesh.indices.chunks_exact(3) {
                    let mut sp = [(0.0f32, 0.0f32, 0.0f32); 3];
                    for k in 0..3 {
                        let p = inst.mesh.positions[tri[k] as usize];
                        let c = mvp.transform_vec4(Vec4::new(p.x, p.y, p.z, 1.0));
                        let iw = if c.w.abs() > 1e-6 { 1.0 / c.w } else { 1.0 };
                        sp[k] = (
                            (c.x * iw * 0.5 + 0.5) * 63.0,
                            (1.0 - (c.y * iw * 0.5 + 0.5)) * 63.0,
                            c.z * iw * 0.5 + 0.5,
                        );
                    }
                    let area = edge3(sp[0].0, sp[0].1, sp[1].0, sp[1].1, sp[2].0, sp[2].1);
                    if area.abs() < 1e-4 {
                        continue;
                    }
                    let min_x = sp[0].0.min(sp[1].0).min(sp[2].0).floor().max(0.0) as u32;
                    let max_x = sp[0].0.max(sp[1].0).max(sp[2].0).ceil().min(63.0) as u32;
                    let min_y = sp[0].1.min(sp[1].1).min(sp[2].1).floor().max(0.0) as u32;
                    let max_y = sp[0].1.max(sp[1].1).max(sp[2].1).ceil().min(63.0) as u32;
                    for sy in min_y..=max_y {
                        for sx in min_x..=max_x {
                            let w0 = edge3(sp[1].0, sp[1].1, sp[2].0, sp[2].1, sx as f32, sy as f32) / area;
                            let w1 = edge3(sp[2].0, sp[2].1, sp[0].0, sp[0].1, sx as f32, sy as f32) / area;
                            let w2 = edge3(sp[0].0, sp[0].1, sp[1].0, sp[1].1, sx as f32, sy as f32) / area;
                            if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                                let z = w0 * sp[0].2 + w1 * sp[1].2 + w2 * sp[2].2;
                                sm.write_depth(sx, sy, z);
                            }
                        }
                    }
                }
            }
            Some(sm)
        }
        _ => None,
    });

    // 3) Passada principal PBR GGX
    let vp = camera.view_proj();
    let ambient = Vec3::new(0.08, 0.10, 0.14);
    for inst in instances {
        let mvp = vp.mul(inst.model);
        for tri in inst.mesh.indices.chunks_exact(3) {
            let mut clip = [Vec4::new(0.0, 0.0, 0.0, 1.0); 3];
            let mut wpos = [Vec3::ZERO; 3];
            let mut wnrm = [Vec3::Y; 3];
            let mut skip = false;
            for k in 0..3 {
                let vi = tri[k] as usize;
                let lp = inst.mesh.positions[vi];
                let ln = *inst.mesh.normals.get(vi).unwrap_or(&Vec3::Y);
                let wp = inst.model.transform_point(lp);
                wpos[k] = wp;
                wnrm[k] = inst.model.transform_dir(ln).normalized();
                clip[k] = mvp.transform_vec4(Vec4::new(lp.x, lp.y, lp.z, 1.0));
                if clip[k].w <= 1e-4 {
                    skip = true;
                }
            }
            if skip {
                continue;
            }
            let mut scr = [(0.0f32, 0.0f32, 0.0f32, 1.0f32); 3];
            for k in 0..3 {
                let iw = 1.0 / clip[k].w;
                scr[k] = (
                    (clip[k].x * iw * 0.5 + 0.5) * (width as f32 - 1.0),
                    (1.0 - (clip[k].y * iw * 0.5 + 0.5)) * (height as f32 - 1.0),
                    clip[k].z * iw * 0.5 + 0.5,
                    iw,
                );
            }
            let area = edge3(scr[0].0, scr[0].1, scr[1].0, scr[1].1, scr[2].0, scr[2].1);
            if area.abs() < 1e-4 {
                continue;
            }
            let min_x = scr[0].0.min(scr[1].0).min(scr[2].0).floor().max(0.0) as u32;
            let max_x = scr[0].0.max(scr[1].0).max(scr[2].0).ceil().min((width - 1) as f32) as u32;
            let min_y = scr[0].1.min(scr[1].1).min(scr[2].1).floor().max(0.0) as u32;
            let max_y = scr[0].1.max(scr[1].1).max(scr[2].1).ceil().min((height - 1) as f32) as u32;
            for py in min_y..=max_y {
                for px in min_x..=max_x {
                    let w0 = edge3(scr[1].0, scr[1].1, scr[2].0, scr[2].1, px as f32, py as f32) / area;
                    let w1 = edge3(scr[2].0, scr[2].1, scr[0].0, scr[0].1, px as f32, py as f32) / area;
                    let w2 = edge3(scr[0].0, scr[0].1, scr[1].0, scr[1].1, px as f32, py as f32) / area;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let z = w0 * scr[0].2 + w1 * scr[1].2 + w2 * scr[2].2;
                    let idx = (py * width + px) as usize;
                    if z >= depth[idx] || z < 0.0 || z > 1.0 {
                        continue;
                    }
                    depth[idx] = z;
                    let p0 = w0 * scr[0].3;
                    let p1 = w1 * scr[1].3;
                    let p2 = w2 * scr[2].3;
                    let inv_p = 1.0 / (p0 + p1 + p2).max(1e-8);
                    let pos = (wpos[0] * p0 + wpos[1] * p1 + wpos[2] * p2) * inv_p;
                    let nrm = (wnrm[0] * p0 + wnrm[1] * p1 + wnrm[2] * p2).normalized();
                    let shadow = shadow_map
                        .as_ref()
                        .map_or(1.0, |sm| 0.25 + 0.75 * sm.sample_pcf(pos, 0.02));
                    let lit = shade_pbr(pos, nrm, camera.eye, &inst.material, lights, ambient);
                    hdr.set(px, py, lit * shadow);
                }
            }
        }
    }
    hdr
}

// ---------- Textura 2D com Cadeia de Mips (Bilinear & Trilinear) ----------

/// Textura 2D RGB em ponto flutuante com cadeia completa de mipmaps (filtro box 2x2).
#[derive(Clone, Debug)]
pub struct Texture2D {
    pub width: u32,
    pub height: u32,
    mips: Vec<(u32, u32, Vec<Vec3>)>,
}

impl Texture2D {
    /// Constrói a textura a partir de bytes RGBA8 (`[r, g, b, a, ...]`) e gera toda a cadeia de mips até 1x1.
    pub fn from_rgba(width: u32, height: u32, rgba: &[u8]) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let n = (w as usize) * (h as usize);
        let mut base = Vec::with_capacity(n);
        for i in 0..n {
            let o = i * 4;
            let (r, g, b) = if o + 2 < rgba.len() {
                (
                    rgba[o] as f32 / 255.0,
                    rgba[o + 1] as f32 / 255.0,
                    rgba[o + 2] as f32 / 255.0,
                )
            } else {
                (0.0, 0.0, 0.0)
            };
            base.push(Vec3::new(r, g, b));
        }

        let mut mips = vec![(w, h, base)];
        let (mut cw, mut ch) = (w, h);
        while cw > 1 || ch > 1 {
            let nw = (cw / 2).max(1);
            let nh = (ch / 2).max(1);
            let prev = &mips.last().unwrap().2;
            let mut next = Vec::with_capacity((nw as usize) * (nh as usize));
            for y in 0..nh {
                let y0 = (y * 2).min(ch - 1) as usize;
                let y1 = (y * 2 + 1).min(ch - 1) as usize;
                for x in 0..nw {
                    let x0 = (x * 2).min(cw - 1) as usize;
                    let x1 = (x * 2 + 1).min(cw - 1) as usize;
                    let stride = cw as usize;
                    let c00 = prev[y0 * stride + x0];
                    let c10 = prev[y0 * stride + x1];
                    let c01 = prev[y1 * stride + x0];
                    let c11 = prev[y1 * stride + x1];
                    next.push((c00 + c10 + c01 + c11) * 0.25);
                }
            }
            mips.push((nw, nh, next));
            cw = nw;
            ch = nh;
        }

        Self { width: w, height: h, mips }
    }

    /// Quantidade total de níveis na cadeia de mipmaps (incluindo nível 0).
    pub fn mip_count(&self) -> usize {
        self.mips.len()
    }

    /// Amostragem bilinear com wrap repetido no nível `mip` (clamped ao último mip).
    pub fn sample_bilinear(&self, mip: usize, u: f32, v: f32) -> Vec3 {
        let level = mip.min(self.mips.len() - 1);
        let (w, h, ref data) = self.mips[level];
        let wi = w as i32;
        let hi = h as i32;
        let fx = u.rem_euclid(1.0) * (w as f32) - 0.5;
        let fy = v.rem_euclid(1.0) * (h as f32) - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();

        let ix0 = x0.rem_euclid(wi) as usize;
        let ix1 = (x0 + 1).rem_euclid(wi) as usize;
        let iy0 = y0.rem_euclid(hi) as usize;
        let iy1 = (y0 + 1).rem_euclid(hi) as usize;
        let stride = w as usize;

        let c00 = data[iy0 * stride + ix0];
        let c10 = data[iy0 * stride + ix1];
        let c01 = data[iy1 * stride + ix0];
        let c11 = data[iy1 * stride + ix1];
        c00.lerp(c10, tx).lerp(c01.lerp(c11, tx), ty)
    }

    /// Amostragem trilinear interpolando entre `floor(lod)` e `ceil(lod)`.
    pub fn sample_trilinear(&self, u: f32, v: f32, lod: f32) -> Vec3 {
        let max_mip = (self.mips.len().saturating_sub(1)) as f32;
        let clamped = lod.clamp(0.0, max_mip);
        let lo = clamped.floor() as usize;
        let hi = (lo + 1).min(self.mips.len() - 1);
        let frac = clamped - lo as f32;
        let c0 = self.sample_bilinear(lo, u, v);
        if lo == hi || frac <= 1e-6 {
            c0
        } else {
            let c1 = self.sample_bilinear(hi, u, v);
            c0.lerp(c1, frac)
        }
    }
}

// ---------- Grade 3D de Luzes Clustered (Forward+ / Clustered Froxels) ----------

fn sphere_intersects_aabb(center: Vec3, radius: f32, bmin: Vec3, bmax: Vec3) -> bool {
    let dx = if center.x < bmin.x {
        bmin.x - center.x
    } else if center.x > bmax.x {
        center.x - bmax.x
    } else {
        0.0
    };
    let dy = if center.y < bmin.y {
        bmin.y - center.y
    } else if center.y > bmax.y {
        center.y - bmax.y
    } else {
        0.0
    };
    let dz = if center.z < bmin.z {
        bmin.z - center.z
    } else if center.z > bmax.z {
        center.z - bmax.z
    } else {
        0.0
    };
    dx * dx + dy * dy + dz * dz <= radius * radius
}

/// Grade 3D de froxels (subdivisão X/Y em tela + fatiamento logarítmico em profundidade) para Clustered Lighting.
#[derive(Clone, Debug)]
pub struct LightClusterGrid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub near: f32,
    pub far: f32,
    clusters: Vec<Vec<usize>>,
}

impl LightClusterGrid {
    pub fn new(nx: usize, ny: usize, nz: usize, near: f32, far: f32) -> Self {
        let nx = nx.max(1);
        let ny = ny.max(1);
        let nz = nz.max(1);
        let near = near.max(1e-4);
        let far = far.max(near + 1e-3);
        Self {
            nx,
            ny,
            nz,
            near,
            far,
            clusters: vec![Vec::new(); nx * ny * nz],
        }
    }

    fn slice_z_bounds(&self, iz: usize) -> (f32, f32) {
        let ratio = self.far / self.near;
        let z0 = self.near * ratio.powf(iz as f32 / self.nz as f32);
        let z1 = self.near * ratio.powf((iz + 1) as f32 / self.nz as f32);
        (z0, z1)
    }

    fn z_to_slice(&self, view_z: f32) -> usize {
        let vz = view_z.clamp(self.near, self.far);
        let denom = (self.far / self.near).ln().max(1e-6);
        let t = (vz / self.near).ln() / denom;
        ((t * self.nz as f32).floor() as isize).clamp(0, self.nz as isize - 1) as usize
    }

    /// Atribui índices de luzes aos froxels cujos AABBs em espaço de visão intersectam o volume da luz.
    pub fn assign_lights(&mut self, camera: &Camera3D, lights: &[Light]) {
        for c in &mut self.clusters {
            c.clear();
        }
        let view = camera.view();
        let half_h = (camera.fovy * 0.5).tan();
        let half_w = half_h * camera.aspect;

        for (li, light) in lights.iter().enumerate() {
            match *light {
                Light::Directional { .. } => {
                    for c in &mut self.clusters {
                        c.push(li);
                    }
                }
                Light::Point { pos, radius, .. } => {
                    let vp = view.transform_point(pos);
                    let r = radius.max(0.0);
                    for iz in 0..self.nz {
                        let (z0, z1) = self.slice_z_bounds(iz);
                        // Em espaço de visão OpenGL a câmera olha para -Z: fatia ocupa [-z1, -z0].
                        if vp.z + r < -z1 || vp.z - r > -z0 {
                            continue;
                        }
                        for iy in 0..self.ny {
                            let ndc_y_top = 1.0 - 2.0 * (iy as f32 / self.ny as f32);
                            let ndc_y_bot = 1.0 - 2.0 * ((iy + 1) as f32 / self.ny as f32);
                            let y_min = (ndc_y_bot * half_h * z0).min(ndc_y_bot * half_h * z1);
                            let y_max = (ndc_y_top * half_h * z0).max(ndc_y_top * half_h * z1);
                            for ix in 0..self.nx {
                                let ndc_x0 = 2.0 * (ix as f32 / self.nx as f32) - 1.0;
                                let ndc_x1 = 2.0 * ((ix + 1) as f32 / self.nx as f32) - 1.0;
                                let x_min = (ndc_x0 * half_w * z0).min(ndc_x0 * half_w * z1);
                                let x_max = (ndc_x1 * half_w * z0).max(ndc_x1 * half_w * z1);
                                let bmin = Vec3::new(x_min, y_min, -z1);
                                let bmax = Vec3::new(x_max, y_max, -z0);
                                if sphere_intersects_aabb(vp, r, bmin, bmax) {
                                    let idx = (iz * self.ny + iy) * self.nx + ix;
                                    self.clusters[idx].push(li);
                                }
                            }
                        }
                    }
                }
                Light::Spot { pos, dir, intensity, outer_cos, .. } => {
                    let vp = view.transform_point(pos);
                    let vdir = view.transform_dir(dir).normalized();
                    let range = (intensity.max(0.0) * 100.0).sqrt().max(1.0);
                    for iz in 0..self.nz {
                        let (z0, z1) = self.slice_z_bounds(iz);
                        if vp.z + range < -z1 || vp.z - range > -z0 {
                            continue;
                        }
                        for iy in 0..self.ny {
                            let ndc_y_top = 1.0 - 2.0 * (iy as f32 / self.ny as f32);
                            let ndc_y_bot = 1.0 - 2.0 * ((iy + 1) as f32 / self.ny as f32);
                            let y_min = (ndc_y_bot * half_h * z0).min(ndc_y_bot * half_h * z1);
                            let y_max = (ndc_y_top * half_h * z0).max(ndc_y_top * half_h * z1);
                            for ix in 0..self.nx {
                                let ndc_x0 = 2.0 * (ix as f32 / self.nx as f32) - 1.0;
                                let ndc_x1 = 2.0 * ((ix + 1) as f32 / self.nx as f32) - 1.0;
                                let x_min = (ndc_x0 * half_w * z0).min(ndc_x0 * half_w * z1);
                                let x_max = (ndc_x1 * half_w * z0).max(ndc_x1 * half_w * z1);
                                let bmin = Vec3::new(x_min, y_min, -z1);
                                let bmax = Vec3::new(x_max, y_max, -z0);
                                if !sphere_intersects_aabb(vp, range, bmin, bmax) {
                                    continue;
                                }
                                if outer_cos >= 0.0 {
                                    // Ponto do AABB mais distante na direção do cone deve estar à frente da origem do spot.
                                    let furthest = Vec3::new(
                                        if vdir.x >= 0.0 { bmax.x } else { bmin.x },
                                        if vdir.y >= 0.0 { bmax.y } else { bmin.y },
                                        if vdir.z >= 0.0 { bmax.z } else { bmin.z },
                                    );
                                    if (furthest - vp).dot(vdir) < 0.0 {
                                        continue;
                                    }
                                }
                                let idx = (iz * self.ny + iy) * self.nx + ix;
                                self.clusters[idx].push(li);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Retorna os índices de luzes ativos no cluster correspondente a `(sx_norm, sy_norm)` em `[0, 1]` e profundidade linear positiva `view_z`.
    pub fn cluster_lights(&self, sx_norm: f32, sy_norm: f32, view_z: f32) -> &[usize] {
        let ix = ((sx_norm.clamp(0.0, 1.0) * self.nx as f32).floor() as usize).min(self.nx - 1);
        let iy = ((sy_norm.clamp(0.0, 1.0) * self.ny as f32).floor() as usize).min(self.ny - 1);
        let iz = self.z_to_slice(view_z);
        let idx = (iz * self.ny + iy) * self.nx + ix;
        &self.clusters[idx]
    }

    /// Total acumulado de atribuições luz->cluster em toda a grade.
    pub fn total_assignments(&self) -> usize {
        self.clusters.iter().map(Vec::len).sum()
    }
}

// ---------- G-Buffer & Rasterização Deferred ----------

/// G-Buffer para pipeline Deferred PBR (albedo, posição mundial, normal, metallic/roughness e profundidade).
#[derive(Clone, Debug)]
pub struct GBuffer {
    pub width: u32,
    pub height: u32,
    pub albedo: Vec<Vec3>,
    pub world_pos: Vec<Vec3>,
    pub normal: Vec<Vec3>,
    /// `[metallic, roughness]` por pixel.
    pub mr: Vec<[f32; 2]>,
    pub depth: Vec<f32>,
}

impl GBuffer {
    pub fn new(width: u32, height: u32) -> Self {
        let n = (width as usize) * (height as usize);
        Self {
            width,
            height,
            albedo: vec![Vec3::ZERO; n],
            world_pos: vec![Vec3::ZERO; n],
            normal: vec![Vec3::ZERO; n],
            mr: vec![[0.0, 0.5]; n],
            depth: vec![1.0; n],
        }
    }

    pub fn clear(&mut self) {
        self.albedo.fill(Vec3::ZERO);
        self.world_pos.fill(Vec3::ZERO);
        self.normal.fill(Vec3::ZERO);
        self.mr.fill([0.0, 0.5]);
        self.depth.fill(1.0);
    }

    /// Escreve um fragmento no G-Buffer caso passe no teste de profundidade (`z < depth[idx]`).
    pub fn write(
        &mut self,
        x: u32,
        y: u32,
        albedo: Vec3,
        world_pos: Vec3,
        normal: Vec3,
        mr: [f32; 2],
        z: f32,
    ) -> bool {
        if x >= self.width || y >= self.height || z < 0.0 || z >= 1.0 {
            return false;
        }
        let idx = (y * self.width + x) as usize;
        if z < self.depth[idx] {
            self.depth[idx] = z;
            self.albedo[idx] = albedo;
            self.world_pos[idx] = world_pos;
            self.normal[idx] = normal.normalized();
            self.mr[idx] = [mr[0].clamp(0.0, 1.0), mr[1].clamp(0.04, 1.0)];
            true
        } else {
            false
        }
    }
}

/// Rasteriza a geometria da cena em um `GBuffer` com interpolação perspectiva de posição e normal.
pub fn rasterize_gbuffer(
    width: u32,
    height: u32,
    camera: &Camera3D,
    instances: &[PbrInstance<'_>],
) -> GBuffer {
    let mut gb = GBuffer::new(width, height);
    if width == 0 || height == 0 {
        return gb;
    }
    let vp = camera.view_proj();
    for inst in instances {
        let mvp = vp.mul(inst.model);
        let normal_mat = inst
            .model
            .inverse()
            .map(Mat4::transpose)
            .unwrap_or(inst.model);
        let mr = [inst.material.metallic, inst.material.roughness];
        for tri in inst.mesh.indices.chunks_exact(3) {
            let mut clip = [Vec4::new(0.0, 0.0, 0.0, 1.0); 3];
            let mut wpos = [Vec3::ZERO; 3];
            let mut wnrm = [Vec3::Y; 3];
            let mut skip = false;
            for k in 0..3 {
                let vi = tri[k] as usize;
                let lp = inst.mesh.positions[vi];
                let ln = *inst.mesh.normals.get(vi).unwrap_or(&Vec3::Y);
                wpos[k] = inst.model.transform_point(lp);
                wnrm[k] = normal_mat.transform_dir(ln).normalized();
                clip[k] = mvp.transform_vec4(Vec4::new(lp.x, lp.y, lp.z, 1.0));
                if clip[k].w <= 1e-4 {
                    skip = true;
                }
            }
            if skip {
                continue;
            }
            let mut scr = [(0.0f32, 0.0f32, 0.0f32, 1.0f32); 3];
            for k in 0..3 {
                let iw = 1.0 / clip[k].w;
                scr[k] = (
                    (clip[k].x * iw * 0.5 + 0.5) * (width - 1) as f32,
                    (1.0 - (clip[k].y * iw * 0.5 + 0.5)) * (height - 1) as f32,
                    clip[k].z * iw * 0.5 + 0.5,
                    iw,
                );
            }
            let area = edge3(scr[0].0, scr[0].1, scr[1].0, scr[1].1, scr[2].0, scr[2].1);
            if area.abs() < 1e-4 {
                continue;
            }
            let min_x = scr[0].0.min(scr[1].0).min(scr[2].0).floor().max(0.0) as u32;
            let max_x = scr[0].0.max(scr[1].0).max(scr[2].0).ceil().min((width - 1) as f32) as u32;
            let min_y = scr[0].1.min(scr[1].1).min(scr[2].1).floor().max(0.0) as u32;
            let max_y = scr[0].1.max(scr[1].1).max(scr[2].1).ceil().min((height - 1) as f32) as u32;
            for py in min_y..=max_y {
                for px in min_x..=max_x {
                    let w0 = edge3(scr[1].0, scr[1].1, scr[2].0, scr[2].1, px as f32, py as f32) / area;
                    let w1 = edge3(scr[2].0, scr[2].1, scr[0].0, scr[0].1, px as f32, py as f32) / area;
                    let w2 = edge3(scr[0].0, scr[0].1, scr[1].0, scr[1].1, px as f32, py as f32) / area;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let z = w0 * scr[0].2 + w1 * scr[1].2 + w2 * scr[2].2;
                    let idx = (py * width + px) as usize;
                    if z >= gb.depth[idx] || z < 0.0 || z >= 1.0 {
                        continue;
                    }
                    let p0 = w0 * scr[0].3;
                    let p1 = w1 * scr[1].3;
                    let p2 = w2 * scr[2].3;
                    let inv_p = 1.0 / (p0 + p1 + p2).max(1e-8);
                    let pos = (wpos[0] * p0 + wpos[1] * p1 + wpos[2] * p2) * inv_p;
                    let nrm = (wnrm[0] * p0 + wnrm[1] * p1 + wnrm[2] * p2).normalized();
                    gb.write(px, py, inst.material.albedo, pos, nrm, mr, z);
                }
            }
        }
    }
    gb
}

// ---------- Screen-Space Ambient Occlusion (SSAO) ----------

/// Calcula fator de oclusão ambiente em espaço de tela (`[0.0, 1.0]`) por pixel via amostragem de hemisfério orientado pela normal.
pub fn compute_ssao(
    gb: &GBuffer,
    camera: &Camera3D,
    radius: f32,
    samples: usize,
    seed: u64,
) -> Vec<f32> {
    let n_pixels = (gb.width as usize) * (gb.height as usize);
    let mut ao = vec![1.0f32; n_pixels];
    if gb.width == 0 || gb.height == 0 || samples == 0 || radius <= 0.0 {
        return ao;
    }

    // Gera kernel determinístico no hemisfério tangente (+Z = normal) com distribuição acelerada próxima à origem.
    let mut rng = Pcg32::new(seed, 0x51A0);
    let mut kernel = Vec::with_capacity(samples);
    for i in 0..samples {
        let phi = rng.next_f32() * std::f32::consts::TAU;
        let cos_theta = rng.next_f32().max(0.08);
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let dir = Vec3::new(sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta);
        let frac = (i as f32 + 0.5) / (samples as f32);
        let scale = 0.1 + 0.9 * (frac * frac) * (0.5 + 0.5 * rng.next_f32());
        kernel.push(dir * scale);
    }

    let view = camera.view();
    let vp = camera.view_proj();
    let w_scale = gb.width.saturating_sub(1) as f32;
    let h_scale = gb.height.saturating_sub(1) as f32;
    let bias = (radius * 0.025).max(1e-3);

    for y in 0..gb.height {
        for x in 0..gb.width {
            let idx = (y * gb.width + x) as usize;
            if gb.depth[idx] >= 1.0 || gb.normal[idx].length() < 1e-5 {
                continue;
            }
            let pos = gb.world_pos[idx];
            let n = gb.normal[idx].normalized();
            let origin_vz = -view.transform_point(pos).z;

            // Base ortonormal orientada pela normal + rotação azimutal determinística por pixel.
            let ref_up = if n.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
            let t0 = ref_up.cross(n).normalized();
            let b0 = n.cross(t0).normalized();
            let hash = ((x as u64).wrapping_mul(73_856_093)
                ^ (y as u64).wrapping_mul(19_349_663)
                ^ seed.wrapping_mul(83_492_791))
                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let angle = ((hash >> 40) as f32 / ((1u32 << 24) as f32)) * std::f32::consts::TAU;
            let (sa, ca) = angle.sin_cos();
            let tangent = t0 * ca + b0 * sa;
            let bitangent = b0 * ca - t0 * sa;

            let mut occlusion = 0.0f32;
            for &k in &kernel {
                let offset = tangent * k.x + bitangent * k.y + n * k.z;
                let sample_world = pos + offset * radius;
                let clip = vp.transform_vec4(Vec4::new(
                    sample_world.x,
                    sample_world.y,
                    sample_world.z,
                    1.0,
                ));
                if clip.w <= 1e-4 {
                    continue;
                }
                let iw = 1.0 / clip.w;
                let sx = clip.x * iw * 0.5 + 0.5;
                let sy = 1.0 - (clip.y * iw * 0.5 + 0.5);
                if sx < 0.0 || sx > 1.0 || sy < 0.0 || sy > 1.0 {
                    continue;
                }
                let px = (sx * w_scale).round() as u32;
                let py = (sy * h_scale).round() as u32;
                let sidx = (py * gb.width + px) as usize;
                if gb.depth[sidx] >= 1.0 {
                    continue;
                }
                let sample_vz = -view.transform_point(sample_world).z;
                let surface_vz = -view.transform_point(gb.world_pos[sidx]).z;
                if sample_vz - surface_vz > bias {
                    let dist_z = (origin_vz - surface_vz).abs();
                    let t = (radius / dist_z.max(1e-4)).clamp(0.0, 1.0);
                    let range_check = t * t * (3.0 - 2.0 * t);
                    occlusion += range_check;
                }
            }
            ao[idx] = (1.0 - occlusion / samples as f32).clamp(0.0, 1.0);
        }
    }
    ao
}

/// Versão multi-thread de [`compute_ssao`] particionando linhas em `pool.parallel_chunks`,
/// com RNG determinístico por linha para saída 100% determinística independentemente do número de threads.
pub fn compute_ssao_parallel(
    gb: &GBuffer,
    camera: &Camera3D,
    radius: f32,
    samples: usize,
    seed: u64,
    pool: &crate::jobs::JobPool,
) -> Vec<f32> {
    let n_pixels = (gb.width as usize) * (gb.height as usize);
    let mut ao = vec![1.0f32; n_pixels];
    if gb.width == 0 || gb.height == 0 || samples == 0 || radius <= 0.0 {
        return ao;
    }

    let mut base_rng = Pcg32::new(seed, 0x51A0);
    let mut kernel = Vec::with_capacity(samples);
    for i in 0..samples {
        let phi = base_rng.next_f32() * std::f32::consts::TAU;
        let cos_theta = base_rng.next_f32().max(0.08);
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let dir = Vec3::new(sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta);
        let frac = (i as f32 + 0.5) / (samples as f32);
        let scale = 0.1 + 0.9 * (frac * frac) * (0.5 + 0.5 * base_rng.next_f32());
        kernel.push(dir * scale);
    }

    let gb = Arc::new(gb.clone());
    let kernel: Arc<[Vec3]> = Arc::from(kernel);
    let view = camera.view();
    let vp = camera.view_proj();
    let w = gb.width as usize;
    let rows = gb.height as usize;
    let w_scale = gb.width.saturating_sub(1) as f32;
    let h_scale = gb.height.saturating_sub(1) as f32;
    let bias = (radius * 0.025).max(1e-3);
    let chunks = (pool.worker_count() * 4).min(rows).max(1);
    let chunk_outputs: Arc<Mutex<Vec<(usize, Vec<f32>)>>> =
        Arc::new(Mutex::new(Vec::with_capacity(chunks)));

    {
        let chunk_outputs = Arc::clone(&chunk_outputs);
        pool.parallel_chunks(rows, chunks, move |start_row, end_row| {
            let mut local = Vec::with_capacity((end_row - start_row) * w);
            for y in start_row..end_row {
                let mut rng =
                    Pcg32::new(seed ^ (y as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15), 17);
                for x in 0..w {
                    let turn = rng.next_f32();
                    let idx = y * w + x;
                    if gb.depth[idx] >= 1.0 || gb.normal[idx].length() < 1e-5 {
                        local.push(1.0);
                        continue;
                    }
                    let pos = gb.world_pos[idx];
                    let n = gb.normal[idx].normalized();
                    let origin_vz = -view.transform_point(pos).z;

                    let ref_up = if n.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
                    let t0 = ref_up.cross(n).normalized();
                    let b0 = n.cross(t0).normalized();
                    let angle = turn * std::f32::consts::TAU;
                    let (sa, ca) = angle.sin_cos();
                    let tangent = t0 * ca + b0 * sa;
                    let bitangent = b0 * ca - t0 * sa;

                    let mut occlusion = 0.0f32;
                    for &k in kernel.iter() {
                        let offset = tangent * k.x + bitangent * k.y + n * k.z;
                        let sample_world = pos + offset * radius;
                        let clip = vp.transform_vec4(Vec4::new(
                            sample_world.x,
                            sample_world.y,
                            sample_world.z,
                            1.0,
                        ));
                        if clip.w <= 1e-4 {
                            continue;
                        }
                        let iw = 1.0 / clip.w;
                        let sx = clip.x * iw * 0.5 + 0.5;
                        let sy = 1.0 - (clip.y * iw * 0.5 + 0.5);
                        if !(0.0..=1.0).contains(&sx) || !(0.0..=1.0).contains(&sy) {
                            continue;
                        }
                        let px = (sx * w_scale).round() as u32;
                        let py = (sy * h_scale).round() as u32;
                        let sidx = (py * gb.width + px) as usize;
                        if gb.depth[sidx] >= 1.0 {
                            continue;
                        }
                        let sample_vz = -view.transform_point(sample_world).z;
                        let surface_vz = -view.transform_point(gb.world_pos[sidx]).z;
                        if sample_vz - surface_vz > bias {
                            let dist_z = (origin_vz - surface_vz).abs();
                            let t = (radius / dist_z.max(1e-4)).clamp(0.0, 1.0);
                            let range_check = t * t * (3.0 - 2.0 * t);
                            occlusion += range_check;
                        }
                    }
                    local.push((1.0 - occlusion / samples as f32).clamp(0.0, 1.0));
                }
            }
            chunk_outputs.lock().unwrap().push((start_row, local));
        });
    }

    for (start_row, local) in chunk_outputs.lock().unwrap().iter() {
        let dst = start_row * w;
        ao[dst..dst + local.len()].copy_from_slice(local);
    }
    ao
}

// ---------- Passada de Shading PBR Deferred (HDR) ----------

/// Executa a passada de iluminação PBR Deferred sobre o `GBuffer`, com suporte opcional a `LightClusterGrid` e `SSAO`.
pub fn shade_deferred_hdr(
    gb: &GBuffer,
    camera: &Camera3D,
    lights: &[Light],
    clusters: Option<&LightClusterGrid>,
    ssao: Option<&[f32]>,
    sun_dir: Vec3,
) -> HdrFramebuffer {
    let mut hdr = HdrFramebuffer::new(gb.width, gb.height);
    if gb.width == 0 || gb.height == 0 {
        return hdr;
    }

    let forward = (camera.target - camera.eye).normalized();
    let right = forward.cross(camera.up).normalized();
    let up = right.cross(forward).normalized();
    let half_h = (camera.fovy * 0.5).tan();
    let half_w = half_h * camera.aspect;
    let view = camera.view();
    let ambient = Vec3::new(0.08, 0.10, 0.14);
    let mut active_lights: Vec<Light> = Vec::with_capacity(lights.len());

    for y in 0..gb.height {
        let sy_sky = 1.0 - 2.0 * ((y as f32 + 0.5) / gb.height as f32);
        let sy_norm = if gb.height > 1 {
            y as f32 / (gb.height - 1) as f32
        } else {
            0.5
        };
        for x in 0..gb.width {
            let idx = (y * gb.width + x) as usize;
            if gb.depth[idx] >= 1.0 || gb.normal[idx].length() < 1e-5 {
                let sx_sky = 2.0 * ((x as f32 + 0.5) / gb.width as f32) - 1.0;
                let ray_dir =
                    (forward + right * (sx_sky * half_w) + up * (sy_sky * half_h)).normalized();
                hdr.set(x, y, procedural_sky(ray_dir, sun_dir));
                continue;
            }
            let pos = gb.world_pos[idx];
            let nrm = gb.normal[idx];
            let [metallic, roughness] = gb.mr[idx];
            let ao = ssao
                .and_then(|s| s.get(idx).copied())
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
            let mat = PbrMaterial {
                albedo: gb.albedo[idx],
                metallic,
                roughness,
                ao,
                emissive: Vec3::ZERO,
            };
            let color = if let Some(grid) = clusters {
                let sx_norm = if gb.width > 1 {
                    x as f32 / (gb.width - 1) as f32
                } else {
                    0.5
                };
                let view_z = (-view.transform_point(pos).z).max(grid.near);
                active_lights.clear();
                for &li in grid.cluster_lights(sx_norm, sy_norm, view_z) {
                    if let Some(&l) = lights.get(li) {
                        active_lights.push(l);
                    }
                }
                shade_pbr(pos, nrm, camera.eye, &mat, &active_lights, ambient)
            } else {
                shade_pbr(pos, nrm, camera.eye, &mat, lights, ambient)
            };
            hdr.set(x, y, color);
        }
    }
    hdr
}

/// Versão multi-thread de [`shade_deferred_hdr`] particionando linhas em `pool.parallel_chunks`
/// (zero `unsafe`), produzindo saída bit-a-bit idêntica à versão sequencial.
pub fn shade_deferred_hdr_parallel(
    gb: &GBuffer,
    camera: &Camera3D,
    lights: &[Light],
    clusters: Option<&LightClusterGrid>,
    ssao: Option<&[f32]>,
    sun_dir: Vec3,
    pool: &crate::jobs::JobPool,
) -> HdrFramebuffer {
    let mut hdr = HdrFramebuffer::new(gb.width, gb.height);
    if gb.width == 0 || gb.height == 0 {
        return hdr;
    }

    let forward = (camera.target - camera.eye).normalized();
    let right = forward.cross(camera.up).normalized();
    let up = right.cross(forward).normalized();
    let half_h = (camera.fovy * 0.5).tan();
    let half_w = half_h * camera.aspect;
    let view = camera.view();
    let eye = camera.eye;
    let ambient = Vec3::new(0.08, 0.10, 0.14);

    let w = gb.width as usize;
    let rows = gb.height as usize;
    let gb = Arc::new(gb.clone());
    let lights: Arc<[Light]> = Arc::from(lights);
    let clusters = clusters.map(|c| Arc::new(c.clone()));
    let ssao: Option<Arc<[f32]>> = ssao.map(Arc::from);

    let chunks = (pool.worker_count() * 4).min(rows).max(1);
    let chunk_outputs: Arc<Mutex<Vec<(usize, Vec<[f32; 3]>)>>> =
        Arc::new(Mutex::new(Vec::with_capacity(chunks)));

    {
        let chunk_outputs = Arc::clone(&chunk_outputs);
        pool.parallel_chunks(rows, chunks, move |start_row, end_row| {
            let mut local = Vec::with_capacity((end_row - start_row) * w);
            let mut active_lights: Vec<Light> = Vec::with_capacity(lights.len());

            for y_usize in start_row..end_row {
                let y = y_usize as u32;
                let sy_sky = 1.0 - 2.0 * ((y as f32 + 0.5) / gb.height as f32);
                let sy_norm = if gb.height > 1 {
                    y as f32 / (gb.height - 1) as f32
                } else {
                    0.5
                };
                for x in 0..gb.width {
                    let idx = (y * gb.width + x) as usize;
                    if gb.depth[idx] >= 1.0 || gb.normal[idx].length() < 1e-5 {
                        let sx_sky = 2.0 * ((x as f32 + 0.5) / gb.width as f32) - 1.0;
                        let ray_dir =
                            (forward + right * (sx_sky * half_w) + up * (sy_sky * half_h))
                                .normalized();
                        let sky = procedural_sky(ray_dir, sun_dir);
                        local.push([sky.x, sky.y, sky.z]);
                        continue;
                    }
                    let pos = gb.world_pos[idx];
                    let nrm = gb.normal[idx];
                    let [metallic, roughness] = gb.mr[idx];
                    let ao = ssao
                        .as_deref()
                        .and_then(|s| s.get(idx).copied())
                        .unwrap_or(1.0)
                        .clamp(0.0, 1.0);
                    let mat = PbrMaterial {
                        albedo: gb.albedo[idx],
                        metallic,
                        roughness,
                        ao,
                        emissive: Vec3::ZERO,
                    };
                    let color = if let Some(grid) = clusters.as_deref() {
                        let sx_norm = if gb.width > 1 {
                            x as f32 / (gb.width - 1) as f32
                        } else {
                            0.5
                        };
                        let view_z = (-view.transform_point(pos).z).max(grid.near);
                        active_lights.clear();
                        for &li in grid.cluster_lights(sx_norm, sy_norm, view_z) {
                            if let Some(&l) = lights.get(li) {
                                active_lights.push(l);
                            }
                        }
                        shade_pbr(pos, nrm, eye, &mat, &active_lights, ambient)
                    } else {
                        shade_pbr(pos, nrm, eye, &mat, &lights, ambient)
                    };
                    local.push([color.x, color.y, color.z]);
                }
            }
            chunk_outputs.lock().unwrap().push((start_row, local));
        });
    }

    for (start_row, local) in chunk_outputs.lock().unwrap().iter() {
        let dst = start_row * w;
        hdr.pixels[dst..dst + local.len()].copy_from_slice(local);
    }
    hdr
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pbr_lit_is_brighter_than_unlit() {
        let mat = PbrMaterial { albedo: Vec3::new(0.8, 0.2, 0.2), metallic: 0.2, roughness: 0.4, ..Default::default() };
        let l = Light::Directional { dir: Vec3::new(0.0, -1.0, 0.0), color: Vec3::ONE, intensity: 3.0 };
        let lit = shade_pbr(Vec3::ZERO, Vec3::Y, Vec3::new(0.0, 2.0, 2.0), &mat, &[l], Vec3::ZERO);
        let dark = shade_pbr(Vec3::ZERO, Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, 2.0, 2.0), &mat, &[l], Vec3::ZERO);
        assert!(lit.x > dark.x + 0.3);
    }

    #[test]
    fn visbuffer_pack_and_hdr_bloom_resolve() {
        let mut vb = VisibilityBuffer::new(8, 8);
        vb.write(3, 4, 7, 99, 0.4);
        vb.write(3, 4, 2, 10, 0.8);
        assert_eq!(vb.read(3, 4), Some((7, 99)));
        let mut hdr = HdrFramebuffer::new(8, 8);
        hdr.set(4, 4, Vec3::new(10.0, 10.0, 10.0));
        hdr.apply_bloom(1.0, 0.5);
        assert!(hdr.get(3, 4).x > 0.1);
        let fb = hdr.resolve(1.0, ToneMapper::AcesFilmic);
        assert!(fb.get_pixel(4, 4).r > 200);
    }

    #[test]
    fn texture2d_mip_chain_and_trilinear_sampling() {
        // Tabuleiro 4x4: branco e preto alternados; box-filter 2x2 gera 0.5 cinza nos mips 1 e 2.
        let mut rgba = Vec::with_capacity(4 * 4 * 4);
        for y in 0..4 {
            for x in 0..4 {
                let c = if (x + y) % 2 == 0 { 255u8 } else { 0u8 };
                rgba.extend_from_slice(&[c, c, c, 255]);
            }
        }
        let tex = Texture2D::from_rgba(4, 4, &rgba);
        assert_eq!(tex.mip_count(), 3); // 4x4 -> 2x2 -> 1x1

        // Centros de texel no mip 0: (0,0) = branco, (1,0) = preto.
        let white = tex.sample_bilinear(0, 0.125, 0.125);
        let black = tex.sample_bilinear(0, 0.375, 0.125);
        assert!((white.x - 1.0).abs() < 1e-4 && (white.y - 1.0).abs() < 1e-4);
        assert!(black.x.abs() < 1e-4 && black.z.abs() < 1e-4);

        // Mips 1 e 2 convergem para média exata 0.5.
        let m1 = tex.sample_bilinear(1, 0.25, 0.25);
        let m2 = tex.sample_bilinear(2, 0.5, 0.5);
        assert!((m1.x - 0.5).abs() < 1e-4 && (m2.x - 0.5).abs() < 1e-4);

        // Trilinear em lod = 0.5 interpola exatamente entre mip 0 (1.0) e mip 1 (0.5) -> 0.75.
        let tri0 = tex.sample_trilinear(0.125, 0.125, 0.0);
        let tri_mid = tex.sample_trilinear(0.125, 0.125, 0.5);
        let tri_top = tex.sample_trilinear(0.125, 0.125, 5.0);
        assert!((tri0.x - 1.0).abs() < 1e-4);
        assert!((tri_mid.x - 0.75).abs() < 1e-4);
        assert!((tri_top.x - 0.5).abs() < 1e-4);

        // Textura retangular 8x4 -> 8x4, 4x2, 2x1, 1x1 (4 mips).
        let rect = Texture2D::from_rgba(8, 4, &vec![128u8; 8 * 4 * 4]);
        assert_eq!(rect.mip_count(), 4);
    }

    #[test]
    fn light_cluster_grid_assigns_and_culls_lights() {
        let mut cam = Camera3D::new(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO, 1.0);
        cam.near = 0.1;
        cam.far = 50.0;
        let mut grid = LightClusterGrid::new(4, 4, 8, cam.near, cam.far);
        let lights = [
            // 0: Pontual local no centro a distância 6.0
            Light::Point { pos: Vec3::ZERO, color: Vec3::new(1.0, 0.6, 0.2), intensity: 8.0, radius: 1.5 },
            // 1: Pontual muito fora do frustum (deve ser totalmente descartada)
            Light::Point { pos: Vec3::new(120.0, 0.0, 0.0), color: Vec3::ONE, intensity: 5.0, radius: 2.0 },
            // 2: Direcional global (presente em todos os 128 clusters)
            Light::Directional { dir: Vec3::new(-0.3, -1.0, -0.2), color: Vec3::ONE, intensity: 2.0 },
            // 3: Spot apontando para a origem a partir de cima
            Light::Spot {
                pos: Vec3::new(0.0, 1.5, 0.0),
                dir: Vec3::new(0.0, -1.0, 0.0),
                color: Vec3::new(0.2, 0.8, 1.0),
                intensity: 4.0,
                inner_cos: 0.9,
                outer_cos: 0.7,
            },
        ];
        grid.assign_lights(&cam, &lights);

        let center = grid.cluster_lights(0.5, 0.5, 6.0);
        assert!(center.contains(&0), "ponto central deve incluir luz pontual 0");
        assert!(!center.contains(&1), "luz fora do frustum não deve aparecer");
        assert!(center.contains(&2), "luz direcional deve estar em todo cluster");
        assert!(center.contains(&3), "spot acima da origem deve cobrir o centro");

        let far_corner = grid.cluster_lights(0.02, 0.02, 45.0);
        assert!(far_corner.contains(&2));
        assert!(!far_corner.contains(&0), "luz pontual próxima não deve vazar para o canto distante");
        assert!(!far_corner.contains(&1));

        let total_clusters = 4 * 4 * 8;
        let assigned = grid.total_assignments();
        assert!(assigned > total_clusters);
        assert!(assigned < total_clusters * lights.len());
    }

    #[test]
    fn deferred_gbuffer_ssao_and_clustered_hdr_pipeline() {
        let mut cam = Camera3D::new(Vec3::new(3.2, 2.8, 3.6), Vec3::new(0.0, 0.5, 0.0), 1.0);
        cam.near = 0.2;
        cam.far = 40.0;

        let floor = StaticMesh::plane(4.0);
        let cube = StaticMesh::cube(0.9);
        let instances = [
            PbrInstance {
                mesh: &floor,
                model: Mat4::IDENTITY,
                material: PbrMaterial {
                    albedo: Vec3::new(0.65, 0.68, 0.72),
                    metallic: 0.05,
                    roughness: 0.75,
                    ..Default::default()
                },
            },
            PbrInstance {
                mesh: &cube,
                model: Mat4::translation(Vec3::new(0.0, 0.9, 0.0)),
                material: PbrMaterial {
                    albedo: Vec3::new(0.85, 0.25, 0.18),
                    metallic: 0.3,
                    roughness: 0.35,
                    ..Default::default()
                },
            },
        ];

        // 1) Rasterização do G-Buffer + validação de write/clear
        let mut gb = rasterize_gbuffer(32, 32, &cam, &instances);
        let geo_pixels = gb.depth.iter().filter(|&&d| d < 1.0).count();
        let sky_pixels = gb.depth.iter().filter(|&&d| d >= 1.0).count();
        assert!(geo_pixels > 100, "cena deve preencher pixels de geometria");
        assert!(sky_pixels > 20, "cena deve manter pixels de céu visíveis");

        // 2) SSAO em espaço de tela
        let ao = compute_ssao(&gb, &cam, 0.9, 16, 1337);
        assert_eq!(ao.len(), 32 * 32);
        let mut min_ao = 1.0f32;
        for i in 0..ao.len() {
            assert!(ao[i].is_finite() && ao[i] >= 0.0 && ao[i] <= 1.0);
            if gb.depth[i] >= 1.0 {
                assert_eq!(ao[i], 1.0);
            } else {
                min_ao = min_ao.min(ao[i]);
            }
        }
        assert!(min_ao < 0.95, "encontro cubo/chão deve produzir oclusão SSAO (min_ao={min_ao})");

        // 3) Shading PBR Deferred com e sem LightClusterGrid
        let lights = [
            Light::Directional {
                dir: Vec3::new(-0.5, -1.0, -0.4),
                color: Vec3::new(1.0, 0.96, 0.88),
                intensity: 2.6,
            },
            Light::Point {
                pos: Vec3::new(1.6, 1.8, 1.4),
                color: Vec3::new(0.25, 0.65, 1.0),
                intensity: 10.0,
                radius: 6.0,
            },
        ];
        let mut grid = LightClusterGrid::new(4, 4, 6, cam.near, cam.far);
        grid.assign_lights(&cam, &lights);
        assert!(grid.total_assignments() > 0);

        let sun_dir = Vec3::new(0.5, 1.0, 0.4).normalized();
        let hdr_clustered = shade_deferred_hdr(&gb, &cam, &lights, Some(&grid), Some(&ao), sun_dir);
        let hdr_direct = shade_deferred_hdr(&gb, &cam, &lights, None, Some(&ao), sun_dir);

        let (mut min_lum, mut max_lum) = (f32::INFINITY, 0.0f32);
        for (pc, pd) in hdr_clustered.pixels.iter().zip(hdr_direct.pixels.iter()) {
            for c in 0..3 {
                assert!(pc[c].is_finite() && pc[c] >= 0.0);
                assert!((pc[c] - pd[c]).abs() < 1e-4, "clustered deve coincidir com shading direto");
            }
            let lum = 0.2126 * pc[0] + 0.7152 * pc[1] + 0.0722 * pc[2];
            min_lum = min_lum.min(lum);
            max_lum = max_lum.max(lum);
        }
        assert!(max_lum - min_lum > 0.2, "saída HDR deve ser não-uniforme");

        let resolved = hdr_clustered.resolve(1.0, ToneMapper::AgX);
        assert_eq!(resolved.width, 32);
        assert_eq!(resolved.height, 32);

        // Valida clear + write explícito no GBuffer
        gb.clear();
        assert!(gb.depth.iter().all(|&d| d == 1.0));
        assert!(gb.write(2, 3, Vec3::ONE, Vec3::ZERO, Vec3::Y, [0.5, 0.25], 0.4));
        assert!(!gb.write(2, 3, Vec3::ZERO, Vec3::ZERO, Vec3::Y, [0.0, 0.9], 0.8));
        assert_eq!(gb.mr[(3 * gb.width + 2) as usize], [0.5, 0.25]);
    }
}

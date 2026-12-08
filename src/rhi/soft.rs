use super::framebuffer::Framebuffer;
use super::png_write::write_rgba_png;
use super::types::{DrawMesh, DrawSprite, RhiDevice, TextureId, Viewport};
use crate::math::{Color, Mat4, Vec2, Vec3, Vec4};
use std::path::Path;

struct SoftTexture {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
struct ClipVert {
    clip: Vec4,
    uv: Vec2,
    color: [f32; 4],
}

impl ClipVert {
    fn lerp(a: Self, b: Self, t: f32) -> Self {
        Self {
            clip: Vec4::new(
                a.clip.x + (b.clip.x - a.clip.x) * t,
                a.clip.y + (b.clip.y - a.clip.y) * t,
                a.clip.z + (b.clip.z - a.clip.z) * t,
                a.clip.w + (b.clip.w - a.clip.w) * t,
            ),
            uv: a.uv + (b.uv - a.uv) * t,
            color: [
                a.color[0] + (b.color[0] - a.color[0]) * t,
                a.color[1] + (b.color[1] - a.color[1]) * t,
                a.color[2] + (b.color[2] - a.color[2]) * t,
                a.color[3] + (b.color[3] - a.color[3]) * t,
            ],
        }
    }
}

/// Clipping homogêneo contra o plano near (`w + z >= 0`), retornando 0, 1 ou 2 triângulos.
fn clip_near(tri: [ClipVert; 3]) -> Vec<[ClipVert; 3]> {
    let dist = |v: &ClipVert| v.clip.w + v.clip.z;
    let mut poly: Vec<ClipVert> = Vec::with_capacity(4);
    for i in 0..3 {
        let a = tri[i];
        let b = tri[(i + 1) % 3];
        let da = dist(&a);
        let db = dist(&b);
        if da >= 0.0 {
            poly.push(a);
            if db < 0.0 {
                let t = da / (da - db);
                poly.push(ClipVert::lerp(a, b, t));
            }
        } else if db >= 0.0 {
            let t = da / (da - db);
            poly.push(ClipVert::lerp(a, b, t));
        }
    }
    if poly.len() < 3 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() - 2);
    for i in 1..(poly.len() - 1) {
        out.push([poly[0], poly[i], poly[i + 1]]);
    }
    out
}

pub struct SoftRhi {
    fb: Framebuffer,
    view_proj: Mat4,
    textures: Vec<SoftTexture>,
    viewport: Viewport,
    bilinear: bool,
}

impl SoftRhi {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            fb: Framebuffer::new(width, height),
            view_proj: Mat4::IDENTITY,
            textures: Vec::new(),
            viewport: Viewport {
                x: 0,
                y: 0,
                width,
                height,
            },
            bilinear: false,
        }
    }
    pub fn set_bilinear(&mut self, enabled: bool) {
        self.bilinear = enabled;
    }
    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.viewport = viewport;
    }
    pub fn viewport(&self) -> Viewport {
        self.viewport
    }
    /// Desenha contorno de retângulo em pixels (debug draw / UI).
    pub fn draw_rect_outline_px(&mut self, x: i32, y: i32, w: i32, h: i32, color: Color) {
        if w <= 0 || h <= 0 {
            return;
        }
        self.draw_line_px(x, y, x + w - 1, y, color);
        self.draw_line_px(x + w - 1, y, x + w - 1, y + h - 1, color);
        self.draw_line_px(x + w - 1, y + h - 1, x, y + h - 1, color);
        self.draw_line_px(x, y + h - 1, x, y, color);
    }
    /// Desenha círculo em pixels (algoritmo de ponto médio) — debug de colliders/raios.
    pub fn draw_circle_px(&mut self, cx: i32, cy: i32, radius: i32, color: Color) {
        if radius <= 0 {
            self.fb.set_pixel_depth(cx, cy, color, 0.0);
            return;
        }
        let (mut x, mut y, mut d) = (radius, 0i32, 1 - radius);
        while x >= y {
            for (px, py) in [
                (cx + x, cy + y), (cx + y, cy + x), (cx - y, cy + x), (cx - x, cy + y),
                (cx - x, cy - y), (cx - y, cy - x), (cx + y, cy - x), (cx + x, cy - y),
            ] {
                self.fb.set_pixel_depth(px, py, color, 0.0);
            }
            y += 1;
            if d < 0 {
                d += 2 * y + 1;
            } else {
                x -= 1;
                d += 2 * (y - x) + 1;
            }
        }
    }
    /// Projeta dois pontos no mundo 3D/2D via `view_proj` e desenha segmento em tela.
    pub fn draw_line_world(&mut self, a: Vec3, b: Vec3, color: Color) {
        let pa = self.view_proj.transform_vec4(Vec4::new(a.x, a.y, a.z, 1.0));
        let pb = self.view_proj.transform_vec4(Vec4::new(b.x, b.y, b.z, 1.0));
        if pa.w.abs() < 1e-6 || pb.w.abs() < 1e-6 {
            return;
        }
        let p0 = self.ndc_to_pixel(Vec3::new(pa.x / pa.w, pa.y / pa.w, pa.z / pa.w));
        let p1 = self.ndc_to_pixel(Vec3::new(pb.x / pb.w, pb.y / pb.w, pb.z / pb.w));
        self.draw_line_px(p0.0, p0.1, p1.0, p1.1, color);
    }
    /// Desenha uma linha 2D em coordenadas de pixel (Bresenham) — útil para gizmos e debug draw.
    pub fn draw_line_px(&mut self, mut x0: i32, mut y0: i32, x1: i32, y1: i32, color: Color) {
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        loop {
            self.fb.set_pixel_depth(x0, y0, color, 0.0);
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }
    fn texel(tex: &SoftTexture, x: u32, y: u32) -> [f32; 4] {
        let i = ((y * tex.width + x) * 4) as usize;
        [
            tex.rgba[i] as f32,
            tex.rgba[i + 1] as f32,
            tex.rgba[i + 2] as f32,
            tex.rgba[i + 3] as f32,
        ]
    }
    fn sample_texture(&self, id: TextureId, u: f32, v: f32) -> Color {
        let Some(tex) = self.textures.get(id.0 as usize) else {
            return Color::MAGENTA;
        };
        let u = u.clamp(0.0, 1.0);
        let v = v.clamp(0.0, 1.0);
        if !self.bilinear || (tex.width == 1 && tex.height == 1) {
            let x = ((u * (tex.width as f32 - 1.0)).round() as u32).min(tex.width - 1);
            let y = ((v * (tex.height as f32 - 1.0)).round() as u32).min(tex.height - 1);
            let i = ((y * tex.width + x) * 4) as usize;
            return Color::rgba(
                tex.rgba[i],
                tex.rgba[i + 1],
                tex.rgba[i + 2],
                tex.rgba[i + 3],
            );
        }
        let fx = u * (tex.width as f32 - 1.0);
        let fy = v * (tex.height as f32 - 1.0);
        let x0 = (fx.floor() as u32).min(tex.width - 1);
        let y0 = (fy.floor() as u32).min(tex.height - 1);
        let x1 = (x0 + 1).min(tex.width - 1);
        let y1 = (y0 + 1).min(tex.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let c00 = Self::texel(tex, x0, y0);
        let c10 = Self::texel(tex, x1, y0);
        let c01 = Self::texel(tex, x0, y1);
        let c11 = Self::texel(tex, x1, y1);
        let mut out = [0u8; 4];
        for ch in 0..4 {
            let top = c00[ch] + (c10[ch] - c00[ch]) * tx;
            let bot = c01[ch] + (c11[ch] - c01[ch]) * tx;
            out[ch] = (top + (bot - top) * ty).round().clamp(0.0, 255.0) as u8;
        }
        Color::rgba(out[0], out[1], out[2], out[3])
    }
    fn ndc_to_pixel(&self, ndc: Vec3) -> (i32, i32, f32) {
        let w = self.viewport.width as f32;
        let h = self.viewport.height as f32;
        let x = ((ndc.x * 0.5 + 0.5) * w) as i32 + self.viewport.x as i32;
        let y = ((1.0 - (ndc.y * 0.5 + 0.5)) * h) as i32 + self.viewport.y as i32;
        (x, y, ndc.z * 0.5 + 0.5)
    }
    fn draw_textured_quad(
        &mut self,
        corners: [Vec2; 4],
        uvs: [Vec2; 4],
        tint: Color,
        tex: Option<TextureId>,
    ) {
        let c = [tint.r as f32, tint.g as f32, tint.b as f32, tint.a as f32];
        let mut verts = [ClipVert {
            clip: Vec4::new(0.0, 0.0, 0.0, 1.0),
            uv: Vec2::ZERO,
            color: c,
        }; 4];
        for i in 0..4 {
            verts[i] = ClipVert {
                clip: self
                    .view_proj
                    .transform_vec4(Vec4::new(corners[i].x, corners[i].y, 0.0, 1.0)),
                uv: uvs[i],
                color: c,
            };
        }
        for tri in [[verts[0], verts[1], verts[2]], [verts[0], verts[2], verts[3]]] {
            for clipped in clip_near(tri) {
                self.raster_clip_tri(clipped, tex);
            }
        }
    }
    fn raster_clip_tri(&mut self, mut tri: [ClipVert; 3], tex: Option<TextureId>) {
        let mut inv_w = [1.0f32; 3];
        let mut pts = [(0i32, 0i32, 0.0f32); 3];
        for i in 0..3 {
            let w = tri[i].clip.w;
            inv_w[i] = if w.abs() > 1e-8 { 1.0 / w } else { 1.0 };
            let ndc = Vec3::new(
                tri[i].clip.x * inv_w[i],
                tri[i].clip.y * inv_w[i],
                tri[i].clip.z * inv_w[i],
            );
            pts[i] = self.ndc_to_pixel(ndc);
        }
        let mut area = edge(pts[0].0, pts[0].1, pts[1].0, pts[1].1, pts[2].0, pts[2].1);
        if area == 0 {
            return;
        }
        // Orienta sempre com area > 0 para aplicar a regra top-left sem duplo desenho em arestas compartilhadas.
        if area < 0 {
            tri.swap(1, 2);
            inv_w.swap(1, 2);
            pts.swap(1, 2);
            area = -area;
        }
        let tl0 = is_top_left(pts[1].0, pts[1].1, pts[2].0, pts[2].1);
        let tl1 = is_top_left(pts[2].0, pts[2].1, pts[0].0, pts[0].1);
        let tl2 = is_top_left(pts[0].0, pts[0].1, pts[1].0, pts[1].1);
        let xs = [pts[0].0, pts[1].0, pts[2].0];
        let ys = [pts[0].1, pts[1].1, pts[2].1];
        let min_x = (*xs.iter().min().unwrap()).max(0);
        let max_x = (*xs.iter().max().unwrap()).min(self.fb.width as i32 - 1);
        let min_y = (*ys.iter().min().unwrap()).max(0);
        let max_y = (*ys.iter().max().unwrap()).min(self.fb.height as i32 - 1);
        let area_f = area as f32;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let e0 = edge(pts[1].0, pts[1].1, pts[2].0, pts[2].1, x, y);
                let e1 = edge(pts[2].0, pts[2].1, pts[0].0, pts[0].1, x, y);
                let e2 = edge(pts[0].0, pts[0].1, pts[1].0, pts[1].1, x, y);
                if (e0 < 0 || (e0 == 0 && !tl0))
                    || (e1 < 0 || (e1 == 0 && !tl1))
                    || (e2 < 0 || (e2 == 0 && !tl2))
                {
                    continue;
                }
                let w0 = e0 as f32 / area_f;
                let w1 = e1 as f32 / area_f;
                let w2 = e2 as f32 / area_f;
                // Interpolação perspective-correct (1/w).
                let p0 = w0 * inv_w[0];
                let p1 = w1 * inv_w[1];
                let p2 = w2 * inv_w[2];
                let psum = p0 + p1 + p2;
                let (b0, b1, b2) = if psum.abs() > 1e-12 {
                    (p0 / psum, p1 / psum, p2 / psum)
                } else {
                    (w0, w1, w2)
                };
                let z = w0 * pts[0].2 + w1 * pts[1].2 + w2 * pts[2].2;
                let u = b0 * tri[0].uv.x + b1 * tri[1].uv.x + b2 * tri[2].uv.x;
                let v = b0 * tri[0].uv.y + b1 * tri[1].uv.y + b2 * tri[2].uv.y;
                let base = Color::rgba(
                    (b0 * tri[0].color[0] + b1 * tri[1].color[0] + b2 * tri[2].color[0])
                        .round()
                        .clamp(0.0, 255.0) as u8,
                    (b0 * tri[0].color[1] + b1 * tri[1].color[1] + b2 * tri[2].color[1])
                        .round()
                        .clamp(0.0, 255.0) as u8,
                    (b0 * tri[0].color[2] + b1 * tri[1].color[2] + b2 * tri[2].color[2])
                        .round()
                        .clamp(0.0, 255.0) as u8,
                    (b0 * tri[0].color[3] + b1 * tri[1].color[3] + b2 * tri[2].color[3])
                        .round()
                        .clamp(0.0, 255.0) as u8,
                );
                let color = if let Some(tid) = tex {
                    let s = self.sample_texture(tid, u, v);
                    Color::rgba(
                        ((s.r as u16 * base.r as u16) / 255) as u8,
                        ((s.g as u16 * base.g as u16) / 255) as u8,
                        ((s.b as u16 * base.b as u16) / 255) as u8,
                        ((s.a as u16 * base.a as u16) / 255) as u8,
                    )
                } else {
                    base
                };
                self.fb.set_pixel_depth(x, y, color, z);
            }
        }
    }
}

/// Regra top-left (y para baixo, área > 0): evita duplo desenho em arestas compartilhadas.
fn is_top_left(ax: i32, ay: i32, bx: i32, by: i32) -> bool {
    (by > ay) || (by == ay && bx < ax)
}

/// Função de aresta em i64: sem overflow com vértices muito fora da tela.
fn edge(ax: i32, ay: i32, bx: i32, by: i32, cx: i32, cy: i32) -> i64 {
    (cx as i64 - ax as i64) * (by as i64 - ay as i64)
        - (cy as i64 - ay as i64) * (bx as i64 - ax as i64)
}

impl RhiDevice for SoftRhi {
    fn width(&self) -> u32 {
        self.fb.width
    }
    fn height(&self) -> u32 {
        self.fb.height
    }
    fn framebuffer(&self) -> &Framebuffer {
        &self.fb
    }
    fn begin_frame(&mut self) {}
    fn clear(&mut self, color: Color) {
        self.fb.clear(color, 1.0);
    }
    fn set_view_proj(&mut self, view_proj: Mat4) {
        self.view_proj = view_proj;
    }
    fn draw_sprite(&mut self, sprite: &DrawSprite) {
        let c = sprite.center;
        let hx = sprite.half_extents.x;
        let hy = sprite.half_extents.y;
        let (s, cos) = sprite.rotation.sin_cos();
        let rot = |p: Vec2| Vec2::new(p.x * cos - p.y * s, p.x * s + p.y * cos);
        let corners = [
            c + rot(Vec2::new(-hx, -hy)),
            c + rot(Vec2::new(hx, -hy)),
            c + rot(Vec2::new(hx, hy)),
            c + rot(Vec2::new(-hx, hy)),
        ];
        let uvs = [
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 0.0),
        ];
        self.draw_textured_quad(corners, uvs, sprite.color, sprite.texture);
    }
    fn draw_mesh(&mut self, mesh: &DrawMesh) {
        let mvp = self.view_proj.mul(mesh.transform);
        for tri in mesh.indices.chunks_exact(3) {
            let mut verts = [ClipVert {
                clip: Vec4::new(0.0, 0.0, 0.0, 1.0),
                uv: Vec2::ZERO,
                color: [255.0; 4],
            }; 3];
            for i in 0..3 {
                let v = &mesh.vertices[tri[i] as usize];
                verts[i] = ClipVert {
                    clip: mvp.transform_vec4(Vec4::new(v.position.x, v.position.y, v.position.z, 1.0)),
                    uv: Vec2::ZERO,
                    color: [v.color.r as f32, v.color.g as f32, v.color.b as f32, v.color.a as f32],
                };
            }
            for clipped in clip_near(verts) {
                self.raster_clip_tri(clipped, None);
            }
        }
    }
    fn end_frame(&mut self) {}
    fn create_texture(&mut self, width: u32, height: u32, rgba: &[u8]) -> Option<TextureId> {
        if width == 0 || height == 0 {
            return None;
        }
        if rgba.len() != (width as usize) * (height as usize) * 4 {
            return None;
        }
        let id = TextureId(self.textures.len() as u32);
        self.textures.push(SoftTexture {
            width,
            height,
            rgba: rgba.to_vec(),
        });
        Some(id)
    }
    fn dump_png(&self, path: &Path) -> std::io::Result<()> {
        write_rgba_png(path, self.fb.width, self.fb.height, &self.fb.color)
    }
}

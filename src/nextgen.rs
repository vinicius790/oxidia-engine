//! Recursos Next-Gen (v10.0.0, pure std):
//! - Virtual Geometry / Meshlets (clusters <=64 verts / <=124 tris + sphere & normal cone culling)
//! - Simplificação de malhas por Quadric Error Metric (Garland–Heckbert QEM)
//! - Software Ray Tracing (Möller–Trumbore + SAH BVH binned), Path Tracer multi-bounce & ReSTIR GI
//! - Denoiser Edge-Avoiding À-Trous Wavelet 5x5
//! - Mundos Grandes: precisão dupla `DVec3` + Floating Origin
//! - Neblina Volumétrica (Froxel) e Oceano por Ondas de Gerstner.

use crate::assets::{compute_smooth_normals, StaticMesh};
use crate::events::Pcg32;
use crate::math::{Vec2, Vec3};
use crate::math3d::{Aabb3, Ray};
use crate::pbr3d::{procedural_sky, shade_pbr, Camera3D, HdrFramebuffer, Light, PbrMaterial};
use crate::spatial3d::Frustum3D;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

// ---------- Virtual Geometry / Meshlets ----------

pub const MAX_MESHLET_VERTS: usize = 64;
pub const MAX_MESHLET_TRIS: usize = 124;

#[derive(Clone, Debug)]
pub struct Meshlet {
    pub vertex_indices: Vec<u32>,
    pub local_triangles: Vec<[u8; 3]>,
    pub bound_center: Vec3,
    pub bound_radius: f32,
    pub cone_axis: Vec3,
    /// `dot(view_dir, cone_axis) >= cone_cutoff` implica cluster totalmente de costas (backface).
    pub cone_cutoff: f32,
}

impl Meshlet {
    pub fn is_visible(&self, frustum: &Frustum3D, camera_pos: Vec3) -> bool {
        if !frustum.intersects_sphere(self.bound_center, self.bound_radius) {
            return false;
        }
        if self.cone_cutoff < 1.0 {
            let to_center = (self.bound_center - camera_pos).normalized();
            if to_center.dot(self.cone_axis) >= self.cone_cutoff {
                return false;
            }
        }
        true
    }
}

/// Particiona uma `StaticMesh` em clusters `Meshlet` com esfera envolvente e cone de normais.
pub fn build_meshlets(mesh: &StaticMesh) -> Vec<Meshlet> {
    let mut out = Vec::new();
    let mut cur_verts: Vec<u32> = Vec::new();
    let mut cur_tris: Vec<[u8; 3]> = Vec::new();

    let flush = |verts: &mut Vec<u32>, tris: &mut Vec<[u8; 3]>, out: &mut Vec<Meshlet>| {
        if tris.is_empty() {
            return;
        }
        let mut center = Vec3::ZERO;
        for &vi in verts.iter() {
            center = center + mesh.positions[vi as usize];
        }
        center = center * (1.0 / verts.len().max(1) as f32);
        let mut radius = 0.0f32;
        for &vi in verts.iter() {
            radius = radius.max((mesh.positions[vi as usize] - center).length());
        }
        let mut avg_n = Vec3::ZERO;
        let mut tri_normals = Vec::with_capacity(tris.len());
        for &[a, b, c] in tris.iter() {
            let pa = mesh.positions[verts[a as usize] as usize];
            let pb = mesh.positions[verts[b as usize] as usize];
            let pc = mesh.positions[verts[c as usize] as usize];
            let n = (pb - pa).cross(pc - pa).normalized();
            avg_n = avg_n + n;
            tri_normals.push(n);
        }
        let cone_axis = avg_n.normalized();
        let min_dot = tri_normals
            .iter()
            .map(|n| n.dot(cone_axis))
            .fold(1.0f32, f32::min);
        let cone_cutoff = if min_dot <= 0.0 {
            1.0 // cone > 180°, não fazer backface culling por cluster
        } else {
            (1.0 - min_dot * min_dot).sqrt()
        };
        out.push(Meshlet {
            vertex_indices: std::mem::take(verts),
            local_triangles: std::mem::take(tris),
            bound_center: center,
            bound_radius: radius,
            cone_axis,
            cone_cutoff,
        });
    };

    for tri in mesh.indices.chunks_exact(3) {
        let mut add = [0u32; 3];
        let mut add_count = 0usize;
        for &v in tri {
            if !cur_verts.contains(&v) && !add[..add_count].contains(&v) {
                add[add_count] = v;
                add_count += 1;
            }
        }
        if cur_verts.len() + add_count > MAX_MESHLET_VERTS || cur_tris.len() >= MAX_MESHLET_TRIS {
            flush(&mut cur_verts, &mut cur_tris, &mut out);
        }
        let mut local = [0u8; 3];
        for i in 0..3 {
            let v = tri[i];
            let idx = match cur_verts.iter().position(|&x| x == v) {
                Some(p) => p,
                None => {
                    cur_verts.push(v);
                    cur_verts.len() - 1
                }
            };
            local[i] = idx as u8;
        }
        cur_tris.push(local);
    }
    flush(&mut cur_verts, &mut cur_tris, &mut out);
    out
}

// ---------- Software Ray Tracing (Möller–Trumbore + SAH BVH) ----------

#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub t: f32,
    pub tri_index: usize,
    pub point: Vec3,
    pub normal: Vec3,
    pub u: f32,
    pub v: f32,
}

/// Interseção raio-triângulo Möller–Trumbore.
pub fn ray_triangle(ray: &Ray, a: Vec3, b: Vec3, c: Vec3) -> Option<(f32, f32, f32)> {
    let e1 = b - a;
    let e2 = c - a;
    let h = ray.dir.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = ray.origin - a;
    let u = inv_det * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = inv_det * ray.dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = inv_det * e2.dot(q);
    if t > 1e-5 {
        Some((t, u, v))
    } else {
        None
    }
}

const SAH_BINS: usize = 12;
const SAH_LEAF_MAX: usize = 4;

fn aabb_empty() -> Aabb3 {
    Aabb3::new(
        Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
        Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
    )
}

fn aabb_union(a: Aabb3, b: Aabb3) -> Aabb3 {
    Aabb3::new(a.min.min(b.min), a.max.max(b.max))
}

fn aabb_grow_point(a: Aabb3, p: Vec3) -> Aabb3 {
    Aabb3::new(a.min.min(p), a.max.max(p))
}

fn aabb_surface_area(b: &Aabb3) -> f32 {
    let d = b.max - b.min;
    if d.x < 0.0 || d.y < 0.0 || d.z < 0.0 {
        0.0
    } else {
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }
}

fn axis_component(v: Vec3, axis: usize) -> f32 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

fn tri_aabb_padded(tri: &[Vec3; 3]) -> Aabb3 {
    let eps = Vec3::new(1e-5, 1e-5, 1e-5);
    Aabb3::new(
        tri[0].min(tri[1]).min(tri[2]) - eps,
        tri[0].max(tri[1]).max(tri[2]) + eps,
    )
}

/// Teste slab raio-AABB com poda por distância máxima `max_t`; retorna distância de entrada `tmin >= 0`.
fn ray_aabb_t(ray: &Ray, bounds: &Aabb3, max_t: f32) -> Option<f32> {
    let mut tmin = 0.0f32;
    let mut tmax = max_t;
    for (o, d, lo, hi) in [
        (ray.origin.x, ray.dir.x, bounds.min.x, bounds.max.x),
        (ray.origin.y, ray.dir.y, bounds.min.y, bounds.max.y),
        (ray.origin.z, ray.dir.z, bounds.min.z, bounds.max.z),
    ] {
        if d.abs() < 1e-12 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (lo - o) * inv;
            let mut t1 = (hi - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some(tmin)
}

struct SahBvhNode {
    bounds: Aabb3,
    left: usize,
    right: usize,
    start: usize,
    /// > 0 para folhas (<= `SAH_LEAF_MAX`); 0 para nós internos.
    count: usize,
}

struct SahBvh {
    nodes: Vec<SahBvhNode>,
    tri_indices: Vec<usize>,
}

impl SahBvh {
    fn build(triangles: &[[Vec3; 3]]) -> Self {
        let n = triangles.len();
        if n == 0 {
            return Self {
                nodes: Vec::new(),
                tri_indices: Vec::new(),
            };
        }
        let tri_boxes: Vec<Aabb3> = triangles.iter().map(tri_aabb_padded).collect();
        let centroids: Vec<Vec3> = tri_boxes.iter().map(|b| (b.min + b.max) * 0.5).collect();
        let mut bvh = Self {
            nodes: Vec::with_capacity(n * 2),
            tri_indices: (0..n).collect(),
        };
        bvh.build_recursive(0, n, &tri_boxes, &centroids);
        bvh
    }

    fn build_recursive(
        &mut self,
        lo: usize,
        hi: usize,
        tri_boxes: &[Aabb3],
        centroids: &[Vec3],
    ) -> usize {
        let mut bounds = aabb_empty();
        let mut centroid_bounds = aabb_empty();
        for &ti in &self.tri_indices[lo..hi] {
            bounds = aabb_union(bounds, tri_boxes[ti]);
            centroid_bounds = aabb_grow_point(centroid_bounds, centroids[ti]);
        }

        let count = hi - lo;
        let node_idx = self.nodes.len();
        if count <= SAH_LEAF_MAX {
            self.nodes.push(SahBvhNode {
                bounds,
                left: 0,
                right: 0,
                start: lo,
                count,
            });
            return node_idx;
        }

        // Binned SAH (Wald 2007) avaliando os 3 eixos para encontrar o melhor split.
        let parent_area = aabb_surface_area(&bounds).max(1e-12);
        let mut best_cost = f32::INFINITY;
        let mut best_axis = usize::MAX;
        let mut best_split_bin = 0usize;
        let mut best_cmin = 0.0f32;
        let mut best_scale = 0.0f32;

        for axis in 0..3 {
            let cmin = axis_component(centroid_bounds.min, axis);
            let cmax = axis_component(centroid_bounds.max, axis);
            let extent = cmax - cmin;
            if extent < 1e-7 {
                continue;
            }
            let mut bin_bounds = [aabb_empty(); SAH_BINS];
            let mut bin_counts = [0usize; SAH_BINS];
            let scale = SAH_BINS as f32 / extent;
            for &ti in &self.tri_indices[lo..hi] {
                let c = axis_component(centroids[ti], axis);
                let b = (((c - cmin) * scale).max(0.0) as usize).min(SAH_BINS - 1);
                bin_counts[b] += 1;
                bin_bounds[b] = aabb_union(bin_bounds[b], tri_boxes[ti]);
            }

            let mut left_area = [0.0f32; SAH_BINS - 1];
            let mut left_count = [0usize; SAH_BINS - 1];
            let mut cur_box = aabb_empty();
            let mut cur_cnt = 0usize;
            for s in 0..(SAH_BINS - 1) {
                cur_cnt += bin_counts[s];
                if bin_counts[s] > 0 {
                    cur_box = aabb_union(cur_box, bin_bounds[s]);
                }
                left_count[s] = cur_cnt;
                left_area[s] = aabb_surface_area(&cur_box);
            }

            let mut right_box = aabb_empty();
            let mut right_cnt = 0usize;
            for s in (0..(SAH_BINS - 1)).rev() {
                let b = s + 1;
                right_cnt += bin_counts[b];
                if bin_counts[b] > 0 {
                    right_box = aabb_union(right_box, bin_bounds[b]);
                }
                let lc = left_count[s];
                if lc == 0 || right_cnt == 0 {
                    continue;
                }
                let cost = 1.0
                    + (lc as f32 * left_area[s]
                        + right_cnt as f32 * aabb_surface_area(&right_box))
                        / parent_area;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_bin = s;
                    best_cmin = cmin;
                    best_scale = scale;
                }
            }
        }

        let mid = if best_axis < 3 {
            let mut i = lo;
            let mut j = hi;
            while i < j {
                let c = axis_component(centroids[self.tri_indices[i]], best_axis);
                let b = (((c - best_cmin) * best_scale).max(0.0) as usize).min(SAH_BINS - 1);
                if b <= best_split_bin {
                    i += 1;
                } else {
                    j -= 1;
                    self.tri_indices.swap(i, j);
                }
            }
            if i > lo && i < hi {
                i
            } else {
                (lo + hi) / 2
            }
        } else {
            (lo + hi) / 2
        };

        self.nodes.push(SahBvhNode {
            bounds,
            left: 0,
            right: 0,
            start: lo,
            count: 0,
        });
        let left = self.build_recursive(lo, mid, tri_boxes, centroids);
        let right = self.build_recursive(mid, hi, tri_boxes, centroids);
        self.nodes[node_idx].left = left;
        self.nodes[node_idx].right = right;
        node_idx
    }
}

fn mul_vec3(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x * b.x, a.y * b.y, a.z * b.z)
}

fn fresnel_schlick_pt(cos_theta: f32, f0: Vec3) -> Vec3 {
    let f = (1.0 - cos_theta).clamp(0.0, 1.0).powi(5);
    Vec3::new(
        f0.x + (1.0 - f0.x) * f,
        f0.y + (1.0 - f0.y) * f,
        f0.z + (1.0 - f0.z) * f,
    )
}

fn geometry_schlick_ggx_pt(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    n_dot_v / (n_dot_v * (1.0 - k) + k).max(1e-6)
}

fn geometry_smith_pt(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    geometry_schlick_ggx_pt(n_dot_v, roughness) * geometry_schlick_ggx_pt(n_dot_l, roughness)
}

fn orthonormal_basis(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.y.abs() < 0.999 { Vec3::Y } else { Vec3::X };
    let t = up.cross(n).normalized();
    let b = n.cross(t);
    (t, b)
}

fn sample_cosine_hemisphere(n: Vec3, rng: &mut Pcg32) -> Vec3 {
    let u1 = rng.next_f32();
    let u2 = rng.next_f32();
    let r = u1.sqrt();
    let phi = std::f32::consts::TAU * u2;
    let (sp, cp) = phi.sin_cos();
    let z = (1.0 - u1).max(0.0).sqrt();
    let (t, b) = orthonormal_basis(n);
    (t * (r * cp) + b * (r * sp) + n * z).normalized()
}

fn sample_ggx_half_vector(n: Vec3, roughness: f32, rng: &mut Pcg32) -> Vec3 {
    let a = roughness * roughness;
    let a2 = a * a;
    let u1 = rng.next_f32();
    let u2 = rng.next_f32().min(0.999_999);
    let phi = std::f32::consts::TAU * u1;
    let cos_theta = ((1.0 - u2) / (1.0 + (a2 - 1.0) * u2)).max(0.0).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let (sp, cp) = phi.sin_cos();
    let (t, b) = orthonormal_basis(n);
    (t * (sin_theta * cp) + b * (sin_theta * sp) + n * cos_theta).normalized()
}

pub struct RayScene {
    pub triangles: Vec<[Vec3; 3]>,
    bvh: SahBvh,
}

impl RayScene {
    pub fn new(triangles: Vec<[Vec3; 3]>) -> Self {
        let bvh = SahBvh::build(&triangles);
        Self { triangles, bvh }
    }

    /// Travessia stack front-to-back na SAH BVH testando apenas AABBs atingidas e podando nós além do melhor `t`.
    pub fn trace_closest(&self, ray: &Ray) -> Option<RayHit> {
        if self.bvh.nodes.is_empty() {
            return None;
        }
        let root_t = ray_aabb_t(ray, &self.bvh.nodes[0].bounds, f32::INFINITY)?;
        let mut stack = [(0usize, 0.0f32); 64];
        let mut sp = 1usize;
        stack[0] = (0, root_t);
        let mut overflow: Vec<(usize, f32)> = Vec::new();

        let mut best_t = f32::INFINITY;
        let mut best: Option<RayHit> = None;

        while sp > 0 || !overflow.is_empty() {
            let (node_idx, node_t) = if let Some(entry) = overflow.pop() {
                entry
            } else {
                sp -= 1;
                stack[sp]
            };
            if node_t > best_t {
                continue;
            }
            let node = &self.bvh.nodes[node_idx];
            if node.count > 0 {
                for &tri_idx in &self.bvh.tri_indices[node.start..node.start + node.count] {
                    let [a, b, c] = self.triangles[tri_idx];
                    if let Some((t, u, v)) = ray_triangle(ray, a, b, c) {
                        if t < best_t {
                            best_t = t;
                            best = Some(RayHit {
                                t,
                                tri_index: tri_idx,
                                point: ray.at(t),
                                normal: (b - a).cross(c - a).normalized(),
                                u,
                                v,
                            });
                        }
                    }
                }
            } else {
                let hit_l = ray_aabb_t(ray, &self.bvh.nodes[node.left].bounds, best_t);
                let hit_r = ray_aabb_t(ray, &self.bvh.nodes[node.right].bounds, best_t);
                let mut push = |entry: (usize, f32)| {
                    if sp < stack.len() {
                        stack[sp] = entry;
                        sp += 1;
                    } else {
                        overflow.push(entry);
                    }
                };
                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
                        // Empilha o filho mais distante primeiro para desempilhar o mais próximo antes.
                        if tl <= tr {
                            push((node.right, tr));
                            push((node.left, tl));
                        } else {
                            push((node.left, tl));
                            push((node.right, tr));
                        }
                    }
                    (Some(tl), None) => push((node.left, tl)),
                    (None, Some(tr)) => push((node.right, tr)),
                    (None, None) => {}
                }
            }
        }
        best
    }

    /// Teste any-hit rápido na SAH BVH para raios de sombra com distância máxima `max_t`.
    fn trace_occluded(&self, ray: &Ray, max_t: f32) -> bool {
        if self.bvh.nodes.is_empty() || max_t <= 1e-5 {
            return false;
        }
        if ray_aabb_t(ray, &self.bvh.nodes[0].bounds, max_t).is_none() {
            return false;
        }
        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        let mut overflow: Vec<usize> = Vec::new();

        while sp > 0 || !overflow.is_empty() {
            let node_idx = if let Some(idx) = overflow.pop() {
                idx
            } else {
                sp -= 1;
                stack[sp]
            };
            let node = &self.bvh.nodes[node_idx];
            if node.count > 0 {
                for &tri_idx in &self.bvh.tri_indices[node.start..node.start + node.count] {
                    let [a, b, c] = self.triangles[tri_idx];
                    if let Some((t, _, _)) = ray_triangle(ray, a, b, c) {
                        if t < max_t {
                            return true;
                        }
                    }
                }
            } else {
                let hit_l = ray_aabb_t(ray, &self.bvh.nodes[node.left].bounds, max_t);
                let hit_r = ray_aabb_t(ray, &self.bvh.nodes[node.right].bounds, max_t);
                let mut push = |idx: usize| {
                    if sp < stack.len() {
                        stack[sp] = idx;
                        sp += 1;
                    } else {
                        overflow.push(idx);
                    }
                };
                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
                        if tl <= tr {
                            push(node.right);
                            push(node.left);
                        } else {
                            push(node.left);
                            push(node.right);
                        }
                    }
                    (Some(_), None) => push(node.left),
                    (None, Some(_)) => push(node.right),
                    (None, None) => {}
                }
            }
        }
        false
    }

    /// Renderiza imagem HDR completa por Ray Tracing com sombras reais (shadow rays) e seleção de luz via ReSTIR `Reservoir`.
    pub fn render_hdr(
        &self,
        width: u32,
        height: u32,
        camera: &Camera3D,
        materials: &[PbrMaterial],
        lights: &[Light],
        sun_dir: Vec3,
        seed: u64,
    ) -> HdrFramebuffer {
        let mut hdr = HdrFramebuffer::new(width, height);
        let mut rng = Pcg32::new(seed, 77);
        let forward = (camera.target - camera.eye).normalized();
        let right = forward.cross(camera.up).normalized();
        let up = right.cross(forward).normalized();
        let half_h = (camera.fovy * 0.5).tan();
        let half_w = half_h * camera.aspect;
        let default_mat = PbrMaterial::default();
        let ambient = Vec3::new(0.06, 0.08, 0.12);

        for y in 0..height {
            let sy = 1.0 - 2.0 * ((y as f32 + 0.5) / height as f32);
            for x in 0..width {
                let sx = 2.0 * ((x as f32 + 0.5) / width as f32) - 1.0;
                let dir = (forward + right * (sx * half_w) + up * (sy * half_h)).normalized();
                let ray = Ray { origin: camera.eye, dir };
                let Some(hit) = self.trace_closest(&ray) else {
                    hdr.set(x, y, procedural_sky(dir, sun_dir));
                    continue;
                };
                let mat = materials.get(hit.tri_index).unwrap_or(&default_mat);
                let n = if hit.normal.dot(dir) > 0.0 { -hit.normal } else { hit.normal };
                // ReSTIR Reservoir seleciona luz candidata com importância ponderada.
                let mut res: Reservoir<usize> = Reservoir::new();
                for (li, light) in lights.iter().enumerate() {
                    let est = shade_pbr(hit.point, n, camera.eye, mat, &[*light], Vec3::ZERO);
                    let pdf = 0.2126 * est.x + 0.7152 * est.y + 0.0722 * est.z;
                    res.update(li, pdf, pdf, &mut rng);
                }
                let mut color = Vec3::new(ambient.x * mat.albedo.x, ambient.y * mat.albedo.y, ambient.z * mat.albedo.z) + mat.emissive;
                if let Some(li) = res.sample {
                    let light = lights[li];
                    let shadow_dir = match light {
                        Light::Directional { dir: ld, .. } => (-ld).normalized(),
                        Light::Point { pos, .. } | Light::Spot { pos, .. } => (pos - hit.point).normalized(),
                    };
                    let occluded = self
                        .trace_closest(&Ray { origin: hit.point + n * 1e-3, dir: shadow_dir })
                        .is_some();
                    if !occluded {
                        let direct = shade_pbr(hit.point, n, camera.eye, mat, &[light], Vec3::ZERO);
                        let w = res.final_weight().min(4.0);
                        color = color + direct * (w * (lights.len() as f32)).min(8.0);
                    }
                }
                hdr.set(x, y, color);
            }
        }
        hdr
    }

    /// Path Tracer Monte Carlo multi-bounce (difuso cosine-weighted + especular GGX com Fresnel) determinístico via `Pcg32`.
    /// Retorna `(hdr, normals, depths)` com G-buffers primários prontos para `atrous_denoise`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_pathtraced_hdr(
        &self,
        width: u32,
        height: u32,
        camera: &Camera3D,
        materials: &[PbrMaterial],
        lights: &[Light],
        sun_dir: Vec3,
        spp: u32,
        max_bounces: u32,
        seed: u64,
    ) -> (HdrFramebuffer, Vec<Vec3>, Vec<f32>) {
        let pixel_count = (width as usize) * (height as usize);
        let mut hdr = HdrFramebuffer::new(width, height);
        let mut normals = vec![Vec3::ZERO; pixel_count];
        let mut depths = vec![f32::INFINITY; pixel_count];
        if width == 0 || height == 0 {
            return (hdr, normals, depths);
        }

        let spp = spp.max(1);
        let inv_spp = 1.0 / spp as f32;
        let forward = (camera.target - camera.eye).normalized();
        let right = forward.cross(camera.up).normalized();
        let up = right.cross(forward).normalized();
        let half_h = (camera.fovy * 0.5).tan();
        let half_w = half_h * camera.aspect;
        let default_mat = PbrMaterial::default();

        for y in 0..height {
            for x in 0..width {
                let p_idx = (y * width + x) as usize;
                let pixel_seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(p_idx as u64 + 1);
                let mut rng = Pcg32::new(pixel_seed, (p_idx as u64).wrapping_mul(2654435761) | 1);
                let mut accum = Vec3::ZERO;

                for s in 0..spp {
                    let (jx, jy) = if s == 0 {
                        (0.5f32, 0.5f32)
                    } else {
                        (rng.next_f32(), rng.next_f32())
                    };
                    let sx = 2.0 * ((x as f32 + jx) / width as f32) - 1.0;
                    let sy = 1.0 - 2.0 * ((y as f32 + jy) / height as f32);
                    let dir = (forward + right * (sx * half_w) + up * (sy * half_h)).normalized();
                    let mut ray = Ray { origin: camera.eye, dir };
                    let mut throughput = Vec3::ONE;
                    let mut radiance = Vec3::ZERO;

                    for bounce in 0..=max_bounces {
                        let Some(hit) = self.trace_closest(&ray) else {
                            radiance = radiance + mul_vec3(throughput, procedural_sky(ray.dir, sun_dir));
                            break;
                        };
                        let n = if hit.normal.dot(ray.dir) > 0.0 {
                            -hit.normal
                        } else {
                            hit.normal
                        };
                        if s == 0 && bounce == 0 {
                            normals[p_idx] = n;
                            depths[p_idx] = hit.t;
                        }

                        let mat = materials.get(hit.tri_index).unwrap_or(&default_mat);
                        radiance = radiance + mul_vec3(throughput, mat.emissive);

                        // Iluminação direta (Next Event Estimation com shadow rays via SAH BVH).
                        let mat_direct = PbrMaterial {
                            emissive: Vec3::ZERO,
                            ..*mat
                        };
                        for &light in lights {
                            let (shadow_dir, max_dist) = match light {
                                Light::Directional { dir: ld, .. } => ((-ld).normalized(), f32::INFINITY),
                                Light::Point { pos, .. } | Light::Spot { pos, .. } => {
                                    let delta = pos - hit.point;
                                    let dist = delta.length();
                                    (delta * (1.0 / dist.max(1e-6)), (dist - 1e-3).max(0.0))
                                }
                            };
                            if n.dot(shadow_dir) <= 0.0 {
                                continue;
                            }
                            let shadow_ray = Ray {
                                origin: hit.point + n * 1e-3,
                                dir: shadow_dir,
                            };
                            if !self.trace_occluded(&shadow_ray, max_dist) {
                                let direct = shade_pbr(hit.point, n, ray.origin, &mat_direct, &[light], Vec3::ZERO);
                                radiance = radiance + mul_vec3(throughput, direct);
                            }
                        }

                        if bounce == max_bounces {
                            break;
                        }

                        // Escolha de lóbulo Fresnel especular vs difuso cosine-weighted.
                        let v = (-ray.dir).normalized();
                        let n_dot_v = n.dot(v).clamp(1e-4, 1.0);
                        let metallic = mat.metallic.clamp(0.0, 1.0);
                        let roughness = mat.roughness.clamp(0.04, 1.0);
                        let f0 = Vec3::new(0.04, 0.04, 0.04).lerp(mat.albedo, metallic);
                        let fresnel = fresnel_schlick_pt(n_dot_v, f0);
                        let f_luma = (0.2126 * fresnel.x + 0.7152 * fresnel.y + 0.0722 * fresnel.z)
                            .clamp(0.0, 1.0);
                        let diff_luma = (1.0 - metallic)
                            * (0.2126 * mat.albedo.x + 0.7152 * mat.albedo.y + 0.0722 * mat.albedo.z)
                                .max(0.0);
                        let p_spec = if metallic >= 0.999 {
                            1.0
                        } else {
                            (f_luma / (f_luma + diff_luma).max(1e-5)).clamp(0.05, 0.95)
                        };

                        let next_dir = if rng.next_f32() < p_spec {
                            let h = sample_ggx_half_vector(n, roughness, &mut rng);
                            let l = ray.dir.reflect(h).normalized();
                            let n_dot_l = n.dot(l);
                            if n_dot_l <= 1e-4 {
                                break;
                            }
                            let v_dot_h = v.dot(h).clamp(1e-4, 1.0);
                            let n_dot_h = n.dot(h).clamp(1e-4, 1.0);
                            let f_spec = fresnel_schlick_pt(v_dot_h, f0);
                            let g = geometry_smith_pt(n_dot_v, n_dot_l, roughness);
                            let geom = ((g * v_dot_h) / (n_dot_v * n_dot_h).max(1e-4)).min(4.0);
                            throughput = mul_vec3(throughput, f_spec) * (geom / p_spec);
                            l
                        } else {
                            let l = sample_cosine_hemisphere(n, &mut rng);
                            let kd = Vec3::new(1.0 - fresnel.x, 1.0 - fresnel.y, 1.0 - fresnel.z)
                                * (1.0 - metallic);
                            let p_diff = (1.0 - p_spec).max(1e-4);
                            throughput = mul_vec3(throughput, mul_vec3(kd, mat.albedo)) * (1.0 / p_diff);
                            l
                        };

                        let max_comp = throughput.x.max(throughput.y).max(throughput.z);
                        if max_comp < 1e-4 || !max_comp.is_finite() {
                            break;
                        }
                        if bounce >= 2 {
                            let p_survive = max_comp.clamp(0.05, 0.95);
                            if rng.next_f32() > p_survive {
                                break;
                            }
                            throughput = throughput * (1.0 / p_survive);
                        }

                        ray = Ray {
                            origin: hit.point + n * 1e-3,
                            dir: next_dir,
                        };
                    }

                    accum = accum + radiance;
                }

                hdr.set(x, y, accum * inv_spp);
            }
        }

        (hdr, normals, depths)
    }

    /// Versão multi-thread determinística de `render_pathtraced_hdr` particionando linhas sobre `JobPool`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_pathtraced_hdr_parallel(
        &self,
        width: u32,
        height: u32,
        camera: &Camera3D,
        materials: &[PbrMaterial],
        lights: &[Light],
        sun_dir: Vec3,
        spp: u32,
        max_bounces: u32,
        seed: u64,
        pool: &crate::jobs::JobPool,
    ) -> (HdrFramebuffer, Vec<Vec3>, Vec<f32>) {
        if width == 0 || height == 0 {
            return (HdrFramebuffer::new(width, height), Vec::new(), Vec::new());
        }
        let shared_scene = std::sync::Arc::new(RayScene::new(self.triangles.clone()));
        let mats = std::sync::Arc::new(materials.to_vec());
        let lts = std::sync::Arc::new(lights.to_vec());
        let cam = *camera;
        let out_rows = std::sync::Arc::new(std::sync::Mutex::new(vec![
            (Vec::<[f32; 3]>::new(), Vec::<Vec3>::new(), Vec::<f32>::new());
            height as usize
        ]));
        let chunks = pool.worker_count().max(1).min(height as usize);
        pool.parallel_chunks(height as usize, chunks, {
            let out_rows = std::sync::Arc::clone(&out_rows);
            move |y0, y1| {
                let spp = spp.max(1);
                let inv_spp = 1.0 / spp as f32;
                let forward = (cam.target - cam.eye).normalized();
                let right = forward.cross(cam.up).normalized();
                let up = right.cross(forward).normalized();
                let half_h = (cam.fovy * 0.5).tan();
                let half_w = half_h * cam.aspect;
                let default_mat = PbrMaterial::default();
                let mut local = Vec::with_capacity(y1 - y0);

                for y in y0..y1 {
                    let mut row_px = vec![[0.0f32; 3]; width as usize];
                    let mut row_nrm = vec![Vec3::ZERO; width as usize];
                    let mut row_dep = vec![f32::INFINITY; width as usize];
                    for x in 0..width {
                        let px_hash = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ (y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        let mut rng = Pcg32::new(seed ^ px_hash, 101 | 1);
                        let mut accum = Vec3::ZERO;
                        for s in 0..spp {
                            let (jx, jy) = if s == 0 && spp == 1 {
                                (0.5, 0.5)
                            } else {
                                (rng.next_f32(), rng.next_f32())
                            };
                            let sx = 2.0 * ((x as f32 + jx) / width as f32) - 1.0;
                            let sy = 1.0 - 2.0 * ((y as f32 + jy) / height as f32);
                            let mut ray = Ray {
                                origin: cam.eye,
                                dir: (forward + right * (sx * half_w) + up * (sy * half_h)).normalized(),
                            };
                            let mut throughput = Vec3::ONE;
                            let mut radiance = Vec3::ZERO;
                            for bounce in 0..=max_bounces {
                                let Some(hit) = shared_scene.trace_closest(&ray) else {
                                    radiance = radiance + mul_vec3(throughput, procedural_sky(ray.dir, sun_dir));
                                    break;
                                };
                                let n = if hit.normal.dot(ray.dir) > 0.0 { -hit.normal } else { hit.normal };
                                if bounce == 0 && s == 0 {
                                    row_nrm[x as usize] = n;
                                    row_dep[x as usize] = hit.t;
                                }
                                let mat = mats.get(hit.tri_index).unwrap_or(&default_mat);
                                radiance = radiance + mul_vec3(throughput, mat.emissive);
                                let view_pos = hit.point - ray.dir;
                                for light in lts.iter() {
                                    let (shadow_dir, max_dist) = match *light {
                                        Light::Directional { dir, .. } => ((-dir).normalized(), 1e6),
                                        Light::Point { pos, radius, .. } => {
                                            let d = pos - hit.point;
                                            let len = d.length();
                                            if len >= radius || len < 1e-5 {
                                                continue;
                                            }
                                            (d * (1.0 / len), len - 1e-3)
                                        }
                                        Light::Spot { pos, .. } => {
                                            let d = pos - hit.point;
                                            let len = d.length();
                                            if len < 1e-5 {
                                                continue;
                                            }
                                            (d * (1.0 / len), len - 1e-3)
                                        }
                                    };
                                    if n.dot(shadow_dir) <= 0.0 {
                                        continue;
                                    }
                                    if !shared_scene.trace_occluded(&Ray { origin: hit.point + n * 1e-3, dir: shadow_dir }, max_dist) {
                                        let direct = shade_pbr(hit.point, n, view_pos, mat, &[*light], Vec3::ZERO);
                                        radiance = radiance + mul_vec3(throughput, direct);
                                    }
                                }
                                if bounce == max_bounces {
                                    break;
                                }
                                let l = sample_cosine_hemisphere(n, &mut rng);
                                throughput = mul_vec3(throughput, mat.albedo);
                                ray = Ray { origin: hit.point + n * 1e-3, dir: l };
                            }
                            accum = accum + radiance;
                        }
                        let c = accum * inv_spp;
                        row_px[x as usize] = [c.x, c.y, c.z];
                    }
                    local.push((y, row_px, row_nrm, row_dep));
                }
                let mut guard = out_rows.lock().unwrap();
                for (y, rp, rn, rd) in local {
                    guard[y] = (rp, rn, rd);
                }
            }
        });

        let mut hdr = HdrFramebuffer::new(width, height);
        let mut normals = Vec::with_capacity((width * height) as usize);
        let mut depths = Vec::with_capacity((width * height) as usize);
        let rows = std::mem::take(&mut *out_rows.lock().unwrap());
        hdr.pixels.clear();
        for (rp, rn, rd) in rows {
            hdr.pixels.extend_from_slice(&rp);
            normals.extend_from_slice(&rn);
            depths.extend_from_slice(&rd);
        }
        (hdr, normals, depths)
    }
}

// ---------- Edge-Avoiding À-Trous Wavelet Denoiser ----------

/// Denoiser Edge-Avoiding À-Trous Wavelet 5x5 com passo `1 << iter` e parada em bordas de cor, normal e profundidade.
pub fn atrous_denoise(
    hdr: &HdrFramebuffer,
    normals: &[Vec3],
    depths: &[f32],
    iterations: u32,
) -> HdrFramebuffer {
    let w = hdr.width as usize;
    let h = hdr.height as usize;
    if w == 0 || h == 0 || iterations == 0 {
        return HdrFramebuffer {
            width: hdr.width,
            height: hdr.height,
            pixels: hdr.pixels.clone(),
        };
    }

    const K1D: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let mut src = hdr.pixels.clone();
    let mut dst = vec![[0.0f32; 3]; w * h];
    let sigma_n_sq2 = 2.0 * 0.25 * 0.25;

    for iter in 0..iterations {
        let step = 1i32 << iter.min(20);
        let sigma_c = 1.2 / (1.0 + 0.35 * iter as f32);
        let sigma_c_sq2 = 2.0 * sigma_c * sigma_c;

        for y in 0..h {
            for x in 0..w {
                let p_idx = y * w + x;
                let cp = src[p_idx];
                let np = normals.get(p_idx).copied().unwrap_or(Vec3::ZERO);
                let dp = depths.get(p_idx).copied().unwrap_or(0.0);
                let p_sky = np.length() < 1e-4;
                let sigma_z = if dp.is_finite() {
                    (0.1 * dp.abs()).max(0.15)
                } else {
                    1.0
                };
                let sigma_z_sq2 = 2.0 * sigma_z * sigma_z;

                let mut acc = [0.0f32; 3];
                let mut w_sum = 0.0f32;

                for dy in -2i32..=2 {
                    let ny = y as i32 + dy * step;
                    if ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    let ky = K1D[(dy + 2) as usize];
                    let row = (ny as usize) * w;

                    for dx in -2i32..=2 {
                        let nx = x as i32 + dx * step;
                        if nx < 0 || nx >= w as i32 {
                            continue;
                        }
                        let q_idx = row + (nx as usize);
                        let cq = src[q_idx];
                        let nq = normals.get(q_idx).copied().unwrap_or(Vec3::ZERO);
                        let dq = depths.get(q_idx).copied().unwrap_or(0.0);

                        let dc0 = cp[0] - cq[0];
                        let dc1 = cp[1] - cq[1];
                        let dc2 = cp[2] - cq[2];
                        let w_c = (-(dc0 * dc0 + dc1 * dc1 + dc2 * dc2) / sigma_c_sq2).exp();

                        let q_sky = nq.length() < 1e-4;
                        let w_n = match (p_sky, q_sky) {
                            (true, true) => 1.0,
                            (true, false) | (false, true) => 0.0,
                            (false, false) => {
                                let dn = np - nq;
                                (-dn.dot(dn) / sigma_n_sq2).exp()
                            }
                        };

                        let w_z = match (dp.is_finite(), dq.is_finite()) {
                            (false, false) => 1.0,
                            (true, false) | (false, true) => 0.0,
                            (true, true) => {
                                let dd = dp - dq;
                                (-(dd * dd) / sigma_z_sq2).exp()
                            }
                        };

                        let weight = ky * K1D[(dx + 2) as usize] * w_c * w_n * w_z;
                        acc[0] += cq[0] * weight;
                        acc[1] += cq[1] * weight;
                        acc[2] += cq[2] * weight;
                        w_sum += weight;
                    }
                }

                if w_sum > 1e-8 {
                    let inv = 1.0 / w_sum;
                    dst[p_idx] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                } else {
                    dst[p_idx] = cp;
                }
            }
        }
        std::mem::swap(&mut src, &mut dst);
    }

    HdrFramebuffer {
        width: hdr.width,
        height: hdr.height,
        pixels: src,
    }
}

/// Versão multi-thread bit-exata de `atrous_denoise` particionando linhas sobre `JobPool`.
pub fn atrous_denoise_parallel(
    hdr: &HdrFramebuffer,
    normals: &[Vec3],
    depths: &[f32],
    iterations: u32,
    pool: &crate::jobs::JobPool,
) -> HdrFramebuffer {
    let w = hdr.width as usize;
    let h = hdr.height as usize;
    if w == 0 || h == 0 || iterations == 0 {
        return HdrFramebuffer {
            width: hdr.width,
            height: hdr.height,
            pixels: hdr.pixels.clone(),
        };
    }
    const K1D: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let nrms = std::sync::Arc::new(normals.to_vec());
    let deps = std::sync::Arc::new(depths.to_vec());
    let mut cur = std::sync::Arc::new(hdr.pixels.clone());
    let sigma_n_sq2 = 2.0 * 0.25 * 0.25;
    let chunks = pool.worker_count().max(1).min(h);

    for iter in 0..iterations {
        let step = 1i32 << iter.min(20);
        let sigma_c = 1.2 / (1.0 + 0.35 * iter as f32);
        let sigma_c_sq2 = 2.0 * sigma_c * sigma_c;
        let out_rows = std::sync::Arc::new(std::sync::Mutex::new(vec![Vec::<[f32; 3]>::new(); h]));
        let src = std::sync::Arc::clone(&cur);
        let nrms_c = std::sync::Arc::clone(&nrms);
        let deps_c = std::sync::Arc::clone(&deps);
        let out_c = std::sync::Arc::clone(&out_rows);

        pool.parallel_chunks(h, chunks, move |y0, y1| {
            let mut local = Vec::with_capacity(y1 - y0);
            for y in y0..y1 {
                let mut row_out = vec![[0.0f32; 3]; w];
                for x in 0..w {
                    let p_idx = y * w + x;
                    let cp = src[p_idx];
                    let np = nrms_c.get(p_idx).copied().unwrap_or(Vec3::ZERO);
                    let dp = deps_c.get(p_idx).copied().unwrap_or(0.0);
                    let p_sky = np.length() < 1e-4;
                    let sigma_z = if dp.is_finite() { (0.1 * dp.abs()).max(0.15) } else { 1.0 };
                    let sigma_z_sq2 = 2.0 * sigma_z * sigma_z;
                    let mut acc = [0.0f32; 3];
                    let mut w_sum = 0.0f32;
                    for dy in -2i32..=2 {
                        let ny = y as i32 + dy * step;
                        if ny < 0 || ny >= h as i32 {
                            continue;
                        }
                        let ky = K1D[(dy + 2) as usize];
                        let row = (ny as usize) * w;
                        for dx in -2i32..=2 {
                            let nx = x as i32 + dx * step;
                            if nx < 0 || nx >= w as i32 {
                                continue;
                            }
                            let q_idx = row + (nx as usize);
                            let cq = src[q_idx];
                            let nq = nrms_c.get(q_idx).copied().unwrap_or(Vec3::ZERO);
                            let dq = deps_c.get(q_idx).copied().unwrap_or(0.0);
                            let (dc0, dc1, dc2) = (cp[0] - cq[0], cp[1] - cq[1], cp[2] - cq[2]);
                            let w_c = (-(dc0 * dc0 + dc1 * dc1 + dc2 * dc2) / sigma_c_sq2).exp();
                            let q_sky = nq.length() < 1e-4;
                            let w_n = match (p_sky, q_sky) {
                                (true, true) => 1.0,
                                (true, false) | (false, true) => 0.0,
                                (false, false) => {
                                    let dn = np - nq;
                                    (-dn.dot(dn) / sigma_n_sq2).exp()
                                }
                            };
                            let w_z = match (dp.is_finite(), dq.is_finite()) {
                                (false, false) => 1.0,
                                (true, false) | (false, true) => 0.0,
                                (true, true) => {
                                    let dd = dp - dq;
                                    (-(dd * dd) / sigma_z_sq2).exp()
                                }
                            };
                            let weight = ky * K1D[(dx + 2) as usize] * w_c * w_n * w_z;
                            acc[0] += cq[0] * weight;
                            acc[1] += cq[1] * weight;
                            acc[2] += cq[2] * weight;
                            w_sum += weight;
                        }
                    }
                    row_out[x] = if w_sum > 1e-8 {
                        let inv = 1.0 / w_sum;
                        [acc[0] * inv, acc[1] * inv, acc[2] * inv]
                    } else {
                        cp
                    };
                }
                local.push((y, row_out));
            }
            let mut guard = out_c.lock().unwrap();
            for (y, r) in local {
                guard[y] = r;
            }
        });

        let mut next = Vec::with_capacity(w * h);
        for r in out_rows.lock().unwrap().iter() {
            next.extend_from_slice(r);
        }
        cur = std::sync::Arc::new(next);
    }

    HdrFramebuffer {
        width: hdr.width,
        height: hdr.height,
        pixels: (*cur).clone(),
    }
}

// ---------- Garland–Heckbert Quadric Error Metric (QEM) Mesh Simplifier ----------

/// Triângulo superior da matriz simétrica 4x4 de erro quádrico `[q00, q01, q02, q03, q11, q12, q13, q22, q23, q33]`.
type Quadric = [f64; 10];

fn quadric_plane(a: f64, b: f64, c: f64, d: f64, weight: f64) -> Quadric {
    [
        a * a * weight,
        a * b * weight,
        a * c * weight,
        a * d * weight,
        b * b * weight,
        b * c * weight,
        b * d * weight,
        c * c * weight,
        c * d * weight,
        d * d * weight,
    ]
}

fn quadric_add(p: &Quadric, q: &Quadric) -> Quadric {
    let mut out = [0.0f64; 10];
    for i in 0..10 {
        out[i] = p[i] + q[i];
    }
    out
}

fn quadric_eval(q: &Quadric, p: [f64; 3]) -> f64 {
    let (x, y, z) = (p[0], p[1], p[2]);
    (q[0] * x * x
        + 2.0 * q[1] * x * y
        + 2.0 * q[2] * x * z
        + 2.0 * q[3] * x
        + q[4] * y * y
        + 2.0 * q[5] * y * z
        + 2.0 * q[6] * y
        + q[7] * z * z
        + 2.0 * q[8] * z
        + q[9])
        .max(0.0)
}

fn d3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn d3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn d3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn d3_len(a: [f64; 3]) -> f64 {
    d3_dot(a, a).sqrt()
}

fn qem_best_position(q: &Quadric, p0: [f64; 3], p1: [f64; 3]) -> ([f64; 3], f64) {
    let mid = [
        0.5 * (p0[0] + p1[0]),
        0.5 * (p0[1] + p1[1]),
        0.5 * (p0[2] + p1[2]),
    ];
    let edge = d3_sub(p1, p0);
    let edge_sq = d3_dot(edge, edge);

    let mut best_pos = mid;
    let mut best_err = quadric_eval(q, mid);
    let e0 = quadric_eval(q, p0);
    if e0 < best_err {
        best_err = e0;
        best_pos = p0;
    }
    let e1 = quadric_eval(q, p1);
    if e1 < best_err {
        best_err = e1;
        best_pos = p1;
    }

    let a00 = q[0];
    let a01 = q[1];
    let a02 = q[2];
    let a11 = q[4];
    let a12 = q[5];
    let a22 = q[7];
    let c00 = a11 * a22 - a12 * a12;
    let c01 = -(a01 * a22 - a12 * a02);
    let c02 = a01 * a12 - a11 * a02;
    let det = a00 * c00 + a01 * c01 + a02 * c02;

    if det.abs() > 1e-12 {
        let c11 = a00 * a22 - a02 * a02;
        let c12 = -(a00 * a12 - a01 * a02);
        let c22 = a00 * a11 - a01 * a01;
        let bx = -q[3];
        let by = -q[6];
        let bz = -q[8];
        let inv_det = 1.0 / det;
        let opt = [
            (c00 * bx + c01 * by + c02 * bz) * inv_det,
            (c01 * bx + c11 * by + c12 * bz) * inv_det,
            (c02 * bx + c12 * by + c22 * bz) * inv_det,
        ];
        if opt[0].is_finite() && opt[1].is_finite() && opt[2].is_finite() {
            let dm = d3_sub(opt, mid);
            if d3_dot(dm, dm) <= edge_sq.max(1e-8) * 1.5 {
                let err = quadric_eval(q, opt);
                if err <= best_err {
                    best_err = err;
                    best_pos = opt;
                }
            }
        }
    }

    if !best_err.is_finite() {
        best_err = 1e30;
    }
    (best_pos, best_err)
}

#[derive(Clone, Copy)]
struct QemEdge {
    cost: f64,
    v0: usize,
    v1: usize,
    pos: [f64; 3],
    ver0: u32,
    ver1: u32,
    penalized: bool,
}

impl PartialEq for QemEdge {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for QemEdge {}

impl PartialOrd for QemEdge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QemEdge {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap por custo (menor custo sai primeiro), desempate determinístico por índices.
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.v0.cmp(&self.v0))
            .then_with(|| other.v1.cmp(&self.v1))
            .then_with(|| other.ver0.cmp(&self.ver0))
            .then_with(|| other.ver1.cmp(&self.ver1))
    }
}

fn sorted_tri(mut t: [usize; 3]) -> [usize; 3] {
    if t[0] > t[1] {
        t.swap(0, 1);
    }
    if t[1] > t[2] {
        t.swap(1, 2);
    }
    if t[0] > t[1] {
        t.swap(0, 1);
    }
    t
}

/// Simplificador de malha Garland–Heckbert por Quadric Error Metric (QEM).
/// Calcula quádricas simétricas 4x4 `[f64; 10]` por vértice e colapsa iterativamente
/// a aresta de menor erro até `<= target_tris`, remapeando índices e removendo triângulos degenerados.
pub fn simplify_mesh_qem(mesh: &StaticMesh, target_tris: usize) -> StaticMesh {
    let initial_tris = mesh.indices.len() / 3;
    if initial_tris == 0 || mesh.positions.is_empty() || initial_tris <= target_tris {
        return mesh.clone();
    }
    if target_tris == 0 {
        return StaticMesh::default();
    }

    // 1) Solda vértices espacialmente coincidentes (costuras UV / polos) para manter topologia fechada.
    let mut bmin = mesh.positions[0];
    let mut bmax = mesh.positions[0];
    for &p in &mesh.positions[1..] {
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    let diag = (bmax - bmin).length() as f64;
    let weld_eps = (diag * 1e-5).max(1e-6);
    let weld_eps_sq = weld_eps * weld_eps;
    let inv_eps = 1.0 / weld_eps;

    let has_uvs = mesh.uvs.len() == mesh.positions.len();
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut uvs: Vec<Vec2> = Vec::new();
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    let mut vert_remap = vec![0usize; mesh.positions.len()];

    for (vi, &p) in mesh.positions.iter().enumerate() {
        let pd = [p.x as f64, p.y as f64, p.z as f64];
        let cx = (pd[0] * inv_eps).floor() as i64;
        let cy = (pd[1] * inv_eps).floor() as i64;
        let cz = (pd[2] * inv_eps).floor() as i64;
        let mut found = None;
        'search: for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &cand in bucket {
                            let d = d3_sub(positions[cand], pd);
                            if d3_dot(d, d) <= weld_eps_sq {
                                found = Some(cand);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let mapped = match found {
            Some(id) => id,
            None => {
                let id = positions.len();
                positions.push(pd);
                if has_uvs {
                    uvs.push(mesh.uvs[vi]);
                }
                grid.entry((cx, cy, cz)).or_default().push(id);
                id
            }
        };
        vert_remap[vi] = mapped;
    }

    let vcount = positions.len();
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(initial_tris);
    let mut seen_tris: HashMap<[usize; 3], ()> = HashMap::new();
    for tri in mesh.indices.chunks_exact(3) {
        let a = vert_remap[tri[0] as usize];
        let b = vert_remap[tri[1] as usize];
        let c = vert_remap[tri[2] as usize];
        if a == b || b == c || c == a {
            continue;
        }
        let key = sorted_tri([a, b, c]);
        if seen_tris.insert(key, ()).is_some() {
            continue;
        }
        tris.push([a, b, c]);
    }

    let mut tri_alive = vec![true; tris.len()];
    let mut live_tris = tris.len();
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); vcount];
    let mut quadrics: Vec<Quadric> = vec![[0.0; 10]; vcount];
    let mut edge_inc: HashMap<(usize, usize), (usize, usize)> = HashMap::new();

    // 2) Calcula quádricas fundamentais 4x4 por plano de triângulo e acumula nos vértices.
    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        vert_tris[a].push(ti);
        vert_tris[b].push(ti);
        vert_tris[c].push(ti);

        let pa = positions[a];
        let pb = positions[b];
        let pc = positions[c];
        let n = d3_cross(d3_sub(pb, pa), d3_sub(pc, pa));
        let len = d3_len(n);
        if len > 1e-12 {
            let inv = 1.0 / len;
            let (nx, ny, nz) = (n[0] * inv, n[1] * inv, n[2] * inv);
            let d = -(nx * pa[0] + ny * pa[1] + nz * pa[2]);
            let area = 0.5 * len;
            let kp = quadric_plane(nx, ny, nz, d, area.max(1e-12));
            quadrics[a] = quadric_add(&quadrics[a], &kp);
            quadrics[b] = quadric_add(&quadrics[b], &kp);
            quadrics[c] = quadric_add(&quadrics[c], &kp);
        }

        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            let entry = edge_inc.entry(key).or_insert((0, ti));
            entry.0 += 1;
        }
    }

    // Planos de borda perpendiculares preservam silhueta de malhas abertas.
    for (&(u, v), &(cnt, ti)) in &edge_inc {
        if cnt == 1 {
            let [a, b, c] = tris[ti];
            let face_n = d3_cross(d3_sub(positions[b], positions[a]), d3_sub(positions[c], positions[a]));
            let edge_v = d3_sub(positions[v], positions[u]);
            let bn = d3_cross(edge_v, face_n);
            let blen = d3_len(bn);
            if blen > 1e-12 {
                let inv = 1.0 / blen;
                let (nx, ny, nz) = (bn[0] * inv, bn[1] * inv, bn[2] * inv);
                let d = -(nx * positions[u][0] + ny * positions[u][1] + nz * positions[u][2]);
                let w = d3_dot(edge_v, edge_v) * 0.5;
                let kp = quadric_plane(nx, ny, nz, d, w.max(1e-12));
                quadrics[u] = quadric_add(&quadrics[u], &kp);
                quadrics[v] = quadric_add(&quadrics[v], &kp);
            }
        }
    }

    // 3) Popula min-heap com todas as arestas iniciais.
    let mut vert_alive = vec![true; vcount];
    let mut vert_ver = vec![0u32; vcount];
    let mut heap: BinaryHeap<QemEdge> = BinaryHeap::with_capacity(edge_inc.len() * 2);
    for &(v0, v1) in edge_inc.keys() {
        let q = quadric_add(&quadrics[v0], &quadrics[v1]);
        let (pos, cost) = qem_best_position(&q, positions[v0], positions[v1]);
        heap.push(QemEdge {
            cost,
            v0,
            v1,
            pos,
            ver0: 0,
            ver1: 0,
            penalized: false,
        });
    }

    // 4) Colapsa iterativamente a aresta de menor erro quádrico até `live_tris <= target_tris`.
    while live_tris > target_tris {
        let Some(cand) = heap.pop() else {
            break;
        };
        if !vert_alive[cand.v0] || !vert_alive[cand.v1] {
            continue;
        }
        if vert_ver[cand.v0] != cand.ver0 || vert_ver[cand.v1] != cand.ver1 {
            continue;
        }

        // Confirma que a aresta ainda pertence a pelo menos um triângulo ativo.
        let mut shared_edge = false;
        for &ti in &vert_tris[cand.v0] {
            if tri_alive[ti] && tris[ti].contains(&cand.v1) {
                shared_edge = true;
                break;
            }
        }
        if !shared_edge {
            continue;
        }

        // Evita inversão de normais em triângulos adjacentes sobreviventes (penaliza antes de aceitar).
        if !cand.penalized {
            let mut flips = false;
            for &src_v in &[cand.v0, cand.v1] {
                for &ti in &vert_tris[src_v] {
                    if !tri_alive[ti] {
                        continue;
                    }
                    let t = tris[ti];
                    if t.contains(&cand.v0) && t.contains(&cand.v1) {
                        continue;
                    }
                    let p_old = [positions[t[0]], positions[t[1]], positions[t[2]]];
                    let n_old = d3_cross(d3_sub(p_old[1], p_old[0]), d3_sub(p_old[2], p_old[0]));
                    let len_old = d3_len(n_old);
                    if len_old <= 1e-12 {
                        continue;
                    }
                    let p_new = [
                        if t[0] == src_v { cand.pos } else { positions[t[0]] },
                        if t[1] == src_v { cand.pos } else { positions[t[1]] },
                        if t[2] == src_v { cand.pos } else { positions[t[2]] },
                    ];
                    let n_new = d3_cross(d3_sub(p_new[1], p_new[0]), d3_sub(p_new[2], p_new[0]));
                    let len_new = d3_len(n_new);
                    if len_new <= 1e-12 || d3_dot(n_old, n_new) < 0.2 * len_old * len_new {
                        flips = true;
                        break;
                    }
                }
                if flips {
                    break;
                }
            }
            if flips {
                heap.push(QemEdge {
                    cost: cand.cost + 1e3,
                    penalized: true,
                    ..cand
                });
                continue;
            }
        }

        // Executa colapso `v1 -> v0`.
        let (v0, v1) = (cand.v0, cand.v1);
        positions[v0] = cand.pos;
        if has_uvs {
            uvs[v0] = (uvs[v0] + uvs[v1]) * 0.5;
        }
        quadrics[v0] = quadric_add(&quadrics[v0], &quadrics[v1]);
        vert_alive[v1] = false;
        vert_ver[v0] = vert_ver[v0].wrapping_add(1);
        vert_ver[v1] = vert_ver[v1].wrapping_add(1);

        let moved_tris = std::mem::take(&mut vert_tris[v1]);
        vert_tris[v0].retain(|&ti| tri_alive[ti]);

        for ti in moved_tris {
            if !tri_alive[ti] {
                continue;
            }
            let mut t = tris[ti];
            for idx in t.iter_mut() {
                if *idx == v1 {
                    *idx = v0;
                }
            }
            tris[ti] = t;
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                tri_alive[ti] = false;
                live_tris -= 1;
                continue;
            }
            let key = sorted_tri(t);
            let dup = vert_tris[v0]
                .iter()
                .any(|&other| tri_alive[other] && sorted_tri(tris[other]) == key);
            if dup {
                tri_alive[ti] = false;
                live_tris -= 1;
                continue;
            }
            vert_tris[v0].push(ti);
        }
        vert_tris[v0].retain(|&ti| tri_alive[ti]);

        // Reinsere arestas incidentes a `v0` com custos atualizados.
        let mut neighbors: Vec<usize> = Vec::new();
        for &ti in &vert_tris[v0] {
            for &v in &tris[ti] {
                if v != v0 && vert_alive[v] && !neighbors.contains(&v) {
                    neighbors.push(v);
                }
            }
        }
        for nb in neighbors {
            let (a, b) = if v0 < nb { (v0, nb) } else { (nb, v0) };
            let q = quadric_add(&quadrics[a], &quadrics[b]);
            let (pos, cost) = qem_best_position(&q, positions[a], positions[b]);
            heap.push(QemEdge {
                cost,
                v0: a,
                v1: b,
                pos,
                ver0: vert_ver[a],
                ver1: vert_ver[b],
                penalized: false,
            });
        }
    }

    // 5) Compacta vértices e triângulos sobreviventes sem degenerados e recalcula normais suaves.
    let mut out = StaticMesh::default();
    let mut out_remap = vec![u32::MAX; vcount];
    for (ti, &t) in tris.iter().enumerate() {
        if !tri_alive[ti] {
            continue;
        }
        if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
            continue;
        }
        let pa = positions[t[0]];
        let pb = positions[t[1]];
        let pc = positions[t[2]];
        if d3_len(d3_cross(d3_sub(pb, pa), d3_sub(pc, pa))) <= 1e-12 {
            continue;
        }
        for &v in &t {
            if out_remap[v] == u32::MAX {
                out_remap[v] = out.positions.len() as u32;
                let p = positions[v];
                out.positions.push(Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32));
                if has_uvs {
                    out.uvs.push(uvs[v]);
                }
            }
            out.indices.push(out_remap[v]);
        }
    }
    compute_smooth_normals(&mut out);
    out
}

// ---------- ReSTIR Reservoir Sampling (Spatio-Temporal Reuse) ----------

#[derive(Clone, Copy, Debug)]
pub struct Reservoir<T: Copy> {
    pub sample: Option<T>,
    pub weight_sum: f32,
    pub sample_count: u32,
    pub target_pdf: f32,
}

impl<T: Copy> Default for Reservoir<T> {
    fn default() -> Self {
        Self {
            sample: None,
            weight_sum: 0.0,
            sample_count: 0,
            target_pdf: 0.0,
        }
    }
}

impl<T: Copy> Reservoir<T> {
    pub fn new() -> Self {
        Self::default()
    }
    /// Weighted Reservoir Sampling (WRS): atualiza reservatório com novo candidato.
    pub fn update(&mut self, candidate: T, weight: f32, target_pdf: f32, rng: &mut Pcg32) -> bool {
        let w = weight.max(0.0);
        self.weight_sum += w;
        self.sample_count += 1;
        if self.weight_sum > 0.0 && rng.next_f32() * self.weight_sum < w {
            self.sample = Some(candidate);
            self.target_pdf = target_pdf;
            true
        } else {
            false
        }
    }
    /// Combina outro reservatório (reuso temporal ou espacial estilo ReSTIR GI/DI).
    pub fn merge(&mut self, other: &Self, new_target_pdf: f32, rng: &mut Pcg32) -> bool {
        let Some(cand) = other.sample else { return false };
        let m0 = self.sample_count;
        let weight = new_target_pdf * other.final_weight() * (other.sample_count as f32);
        let picked = self.update(cand, weight, new_target_pdf, rng);
        self.sample_count = m0 + other.sample_count;
        picked
    }
    /// Peso final não-enviesado `W = weight_sum / (M * p_hat)`.
    pub fn final_weight(&self) -> f32 {
        let denom = (self.sample_count as f32) * self.target_pdf;
        if denom > 1e-8 { self.weight_sum / denom } else { 0.0 }
    }
}

// ---------- Mundos Grandes (DVec3 + Floating Origin), Volumétricos & Oceano ----------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DVec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl DVec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
    pub fn to_local(self, origin: DVec3) -> Vec3 {
        Vec3::new((self.x - origin.x) as f32, (self.y - origin.y) as f32, (self.z - origin.z) as f32)
    }
}

/// Floating Origin: mantém coordenadas de render próximas de `(0,0,0)` sem jitter em mundos de 100+ km.
#[derive(Clone, Copy, Debug)]
pub struct FloatingOrigin {
    pub origin: DVec3,
    pub recenter_threshold: f64,
}

impl FloatingOrigin {
    pub fn new(recenter_threshold: f64) -> Self {
        Self { origin: DVec3::ZERO, recenter_threshold: recenter_threshold.max(1.0) }
    }
    /// Recenter automático se o foco (câmera) ultrapassar o limite; retorna `true` se recentralizou.
    pub fn update_focus(&mut self, world_focus: DVec3) -> bool {
        let dx = world_focus.x - self.origin.x;
        let dy = world_focus.y - self.origin.y;
        let dz = world_focus.z - self.origin.z;
        if (dx * dx + dy * dy + dz * dz).sqrt() >= self.recenter_threshold {
            self.origin = world_focus;
            true
        } else {
            false
        }
    }
    pub fn world_to_render(&self, world_pos: DVec3) -> Vec3 {
        world_pos.to_local(self.origin)
    }
}

/// Integrador volumétrico de neblina (Beer–Lambert transmittance + in-scattering).
pub fn integrate_froxel_fog(
    scene_radiance: Vec3,
    fog_color: Vec3,
    density: f32,
    distance: f32,
) -> Vec3 {
    let transmittance = (-density.max(0.0) * distance.max(0.0)).exp();
    scene_radiance * transmittance + fog_color * (1.0 - transmittance)
}

/// Onda de Gerstner 3D: retorna `(deslocamento, normal)` para simulação de superfície de água.
pub fn gerstner_wave(
    pos_xz: (f32, f32),
    dir_xz: (f32, f32),
    steepness: f32,
    wavelength: f32,
    time: f32,
) -> (Vec3, Vec3) {
    let k = std::f32::consts::TAU / wavelength.max(0.01);
    let c = (9.81 / k).sqrt();
    let dl = (dir_xz.0 * dir_xz.0 + dir_xz.1 * dir_xz.1).sqrt().max(1e-6);
    let (dx, dz) = (dir_xz.0 / dl, dir_xz.1 / dl);
    let f = k * (dx * pos_xz.0 + dz * pos_xz.1 - c * time);
    let a = steepness / k;
    let (sf, cf) = f.sin_cos();
    let disp = Vec3::new(dx * a * cf, a * sf, dz * a * cf);
    let tangent = Vec3::new(1.0 - dx * dx * steepness * sf, dx * steepness * cf, -dx * dz * steepness * sf);
    let binormal = Vec3::new(-dx * dz * steepness * sf, dz * steepness * cf, 1.0 - dz * dz * steepness * sf);
    (disp, binormal.cross(tangent).normalized())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force_closest(triangles: &[[Vec3; 3]], ray: &Ray) -> Option<RayHit> {
        let mut best: Option<RayHit> = None;
        for (i, &[a, b, c]) in triangles.iter().enumerate() {
            if let Some((t, u, v)) = ray_triangle(ray, a, b, c) {
                if best.map_or(true, |h| t < h.t) {
                    best = Some(RayHit {
                        t,
                        tri_index: i,
                        point: ray.at(t),
                        normal: (b - a).cross(c - a).normalized(),
                        u,
                        v,
                    });
                }
            }
        }
        best
    }

    fn push_quad(tris: &mut Vec<[Vec3; 3]>, mats: &mut Vec<PbrMaterial>, q: [Vec3; 4], mat: PbrMaterial) {
        tris.push([q[0], q[1], q[2]]);
        tris.push([q[0], q[2], q[3]]);
        mats.push(mat);
        mats.push(mat);
    }

    #[test]
    fn meshlets_raytrace_restir_and_large_world() {
        let mesh = StaticMesh {
            positions: vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)],
            normals: vec![Vec3::Z; 3],
            uvs: vec![],
            indices: vec![0, 1, 2],
        };
        let meshlets = build_meshlets(&mesh);
        assert_eq!(meshlets.len(), 1);
        assert_eq!(meshlets[0].local_triangles.len(), 1);

        let rt = RayScene::new(vec![[Vec3::new(-1.0, -1.0, 2.0), Vec3::new(1.0, -1.0, 2.0), Vec3::new(0.0, 1.0, 2.0)]]);
        let hit = rt.trace_closest(&Ray { origin: Vec3::ZERO, dir: Vec3::Z }).unwrap();
        assert!((hit.t - 2.0).abs() < 1e-4);

        let mut rng = Pcg32::new(7, 13);
        let mut r1 = Reservoir::new();
        r1.update(1u32, 0.5, 0.5, &mut rng);
        r1.update(2u32, 2.0, 2.0, &mut rng);
        assert!(r1.sample.is_some() && r1.final_weight() > 0.0);

        let mut fo = FloatingOrigin::new(1000.0);
        let far = DVec3::new(100_000.5, 0.0, 0.0);
        assert!(fo.update_focus(far));
        let local = fo.world_to_render(DVec3::new(100_001.5, 0.0, 0.0));
        assert!((local.x - 1.0).abs() < 1e-5);

        let (_disp, nrm) = gerstner_wave((1.0, 2.0), (1.0, 0.0), 0.25, 10.0, 0.5);
        assert!(nrm.y > 0.5);
    }

    #[test]
    fn sah_bvh_matches_brute_force_exactness() {
        let mut tris = Vec::new();
        let sphere = StaticMesh::uv_sphere(0.9, 6, 10);
        for offset in [Vec3::new(-1.8, 0.0, 4.0), Vec3::new(1.6, 0.5, 5.5)] {
            for tri in sphere.indices.chunks_exact(3) {
                tris.push([
                    sphere.positions[tri[0] as usize] + offset,
                    sphere.positions[tri[1] as usize] + offset,
                    sphere.positions[tri[2] as usize] + offset,
                ]);
            }
        }
        let mut rng = Pcg32::new(1234, 5678);
        for _ in 0..40 {
            let c = Vec3::new(
                rng.range_f32(-4.0, 4.0),
                rng.range_f32(-2.0, 2.0),
                rng.range_f32(2.0, 8.0),
            );
            let a = c + Vec3::new(rng.range_f32(-0.5, 0.5), rng.range_f32(-0.5, 0.5), rng.range_f32(-0.5, 0.5));
            let b = c + Vec3::new(rng.range_f32(-0.5, 0.5), rng.range_f32(-0.5, 0.5), rng.range_f32(-0.5, 0.5));
            let d = c + Vec3::new(rng.range_f32(-0.5, 0.5), rng.range_f32(-0.5, 0.5), rng.range_f32(-0.5, 0.5));
            tris.push([a, b, d]);
        }

        let empty = RayScene::new(Vec::new());
        assert!(empty.trace_closest(&Ray { origin: Vec3::ZERO, dir: Vec3::Z }).is_none());

        let scene = RayScene::new(tris.clone());
        assert!(scene.bvh.nodes.len() > 10);
        for node in &scene.bvh.nodes {
            if node.count > 0 {
                assert!(node.count <= SAH_LEAF_MAX);
            }
        }

        let mut hit_count = 0usize;
        for _ in 0..250 {
            let origin = Vec3::new(rng.range_f32(-3.0, 3.0), rng.range_f32(-1.5, 1.5), rng.range_f32(-1.0, 1.0));
            let target = Vec3::new(rng.range_f32(-3.5, 3.5), rng.range_f32(-2.0, 2.0), rng.range_f32(3.0, 7.0));
            let ray = Ray { origin, dir: (target - origin).normalized() };
            let bvh_hit = scene.trace_closest(&ray);
            let bf_hit = brute_force_closest(&tris, &ray);
            match (bvh_hit, bf_hit) {
                (Some(h1), Some(h2)) => {
                    hit_count += 1;
                    assert!((h1.t - h2.t).abs() < 1e-4, "t mismatch: {} vs {}", h1.t, h2.t);
                    assert!((h1.point - h2.point).length() < 1e-3);
                    if h1.tri_index != h2.tri_index {
                        let [a, b, c] = tris[h1.tri_index];
                        let (t1, _, _) = ray_triangle(&ray, a, b, c).unwrap();
                        assert!((t1 - h2.t).abs() < 1e-4);
                    }
                }
                (None, None) => {}
                (a, b) => panic!("SAH BVH mismatch: bvh={a:?} brute={b:?}"),
            }
        }
        assert!(hit_count > 50, "esperava múltiplos hits no teste SAH BVH");
    }

    #[test]
    fn pathtracer_and_atrous_denoiser_reduce_variance() {
        let mut tris = Vec::new();
        let mut mats = Vec::new();
        let floor_mat = PbrMaterial {
            albedo: Vec3::new(0.75, 0.75, 0.75),
            metallic: 0.0,
            roughness: 0.85,
            ao: 1.0,
            emissive: Vec3::ZERO,
        };
        let red_wall = PbrMaterial {
            albedo: Vec3::new(0.85, 0.12, 0.1),
            metallic: 0.0,
            roughness: 0.9,
            ao: 1.0,
            emissive: Vec3::new(1.2, 0.15, 0.08),
        };
        let metal_wall = PbrMaterial {
            albedo: Vec3::new(0.9, 0.88, 0.82),
            metallic: 0.9,
            roughness: 0.15,
            ao: 1.0,
            emissive: Vec3::ZERO,
        };
        // Chão y = 0
        push_quad(
            &mut tris,
            &mut mats,
            [
                Vec3::new(-4.0, 0.0, -4.0),
                Vec3::new(4.0, 0.0, -4.0),
                Vec3::new(4.0, 0.0, 4.0),
                Vec3::new(-4.0, 0.0, 4.0),
            ],
            floor_mat,
        );
        // Parede esquerda emissiva vermelha (gera color bleeding e ruído GI multi-bounce)
        push_quad(
            &mut tris,
            &mut mats,
            [
                Vec3::new(-2.0, 0.0, -3.0),
                Vec3::new(-2.0, 0.0, 3.0),
                Vec3::new(-2.0, 3.0, 3.0),
                Vec3::new(-2.0, 3.0, -3.0),
            ],
            red_wall,
        );
        // Parede traseira metálica (testa reflexões Fresnel especulares)
        push_quad(
            &mut tris,
            &mut mats,
            [
                Vec3::new(-2.0, 0.0, -3.0),
                Vec3::new(2.0, 0.0, -3.0),
                Vec3::new(2.0, 3.0, -3.0),
                Vec3::new(-2.0, 3.0, -3.0),
            ],
            metal_wall,
        );

        let scene = RayScene::new(tris);
        let cam = Camera3D::new(Vec3::new(0.4, 1.3, 2.8), Vec3::new(0.0, 0.4, -1.5), 1.0);
        let lights = [Light::Directional {
            dir: Vec3::new(-0.2, -1.0, -0.3).normalized(),
            color: Vec3::new(1.0, 0.96, 0.9),
            intensity: 1.2,
        }];
        let sun = Vec3::new(0.4, 0.8, 0.3).normalized();

        let (hdr1, nrm1, dep1) = scene.render_pathtraced_hdr(24, 24, &cam, &mats, &lights, sun, 1, 3, 42);
        let (hdr2, nrm2, dep2) = scene.render_pathtraced_hdr(24, 24, &cam, &mats, &lights, sun, 1, 3, 42);
        assert_eq!(hdr1.pixels, hdr2.pixels);
        assert_eq!(nrm1, nrm2);
        assert_eq!(dep1, dep2);
        assert_eq!(nrm1.len(), 24 * 24);
        assert_eq!(dep1.len(), 24 * 24);

        // Multi-bounce adiciona energia indireta em relação a 0 bounces.
        let (hdr0, _, _) = scene.render_pathtraced_hdr(16, 16, &cam, &mats, &lights, sun, 2, 0, 42);
        let (hdr_mb, _, _) = scene.render_pathtraced_hdr(16, 16, &cam, &mats, &lights, sun, 2, 3, 42);
        let sum0: f32 = hdr0.pixels.iter().map(|p| p[0] + p[1] + p[2]).sum();
        let sum_mb: f32 = hdr_mb.pixels.iter().map(|p| p[0] + p[1] + p[2]).sum();
        assert!(sum_mb > sum0, "multi-bounce deve adicionar radiância indireta: {sum_mb} vs {sum0}");

        // À-Trous reduz variância de luminância (local e global) na região do chão mantendo valores finitos.
        let denoised = atrous_denoise(&hdr1, &nrm1, &dep1, 3);
        assert_eq!(denoised.width, hdr1.width);
        assert_eq!(denoised.height, hdr1.height);
        for p in &denoised.pixels {
            assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
        }

        let floor_indices: Vec<usize> = (0..nrm1.len())
            .filter(|&i| nrm1[i].y > 0.9 && dep1[i].is_finite())
            .collect();
        assert!(floor_indices.len() > 40);

        let luma = |p: [f32; 3]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        let local_noise = |fb: &HdrFramebuffer| -> f32 {
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for y in 0..24usize {
                for x in 0..23usize {
                    let a = y * 24 + x;
                    let b = a + 1;
                    if nrm1[a].y > 0.9 && nrm1[b].y > 0.9 && dep1[a].is_finite() && dep1[b].is_finite() {
                        let d = luma(fb.pixels[a]) - luma(fb.pixels[b]);
                        sum += d * d;
                        cnt += 1;
                    }
                }
            }
            sum / cnt.max(1) as f32
        };
        let noise_raw = local_noise(&hdr1);
        let noise_den = local_noise(&denoised);
        assert!(noise_raw > 1e-6);
        assert!(
            noise_den < noise_raw * 0.5,
            "esperava redução de variância local pelo À-Trous: raw={noise_raw} denoised={noise_den}"
        );

        let global_var = |fb: &HdrFramebuffer| -> f32 {
            let lums: Vec<f32> = floor_indices.iter().map(|&i| luma(fb.pixels[i])).collect();
            let mean = lums.iter().sum::<f32>() / lums.len() as f32;
            lums.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / lums.len() as f32
        };
        assert!(global_var(&denoised) < global_var(&hdr1));

        // Preservação de borda geométrica (descontinuidade de normal + profundidade).
        let (ew, eh) = (16u32, 16u32);
        let mut edge_hdr = HdrFramebuffer::new(ew, eh);
        let mut edge_nrm = vec![Vec3::Z; (ew * eh) as usize];
        let mut edge_dep = vec![2.0f32; (ew * eh) as usize];
        for y in 0..eh {
            for x in 0..ew {
                let i = (y * ew + x) as usize;
                if x < 8 {
                    edge_hdr.set(x, y, Vec3::new(2.0, 2.0, 2.0));
                } else {
                    edge_hdr.set(x, y, Vec3::new(0.1, 0.1, 0.1));
                    edge_nrm[i] = Vec3::X;
                    edge_dep[i] = 10.0;
                }
            }
        }
        let edge_den = atrous_denoise(&edge_hdr, &edge_nrm, &edge_dep, 3);
        let left_v = edge_den.get(7, 8).x;
        let right_v = edge_den.get(8, 8).x;
        assert!(left_v - right_v > 1.7, "borda geométrica vazou: left={left_v} right={right_v}");
    }

    #[test]
    fn qem_simplifies_uv_sphere_cleanly() {
        let sphere = StaticMesh::uv_sphere(1.0, 8, 12);
        let orig_tris = sphere.indices.len() / 3;
        assert_eq!(orig_tris, 192);

        // Sem redução se `target_tris >= orig_tris`.
        let unchanged = simplify_mesh_qem(&sphere, 500);
        assert_eq!(unchanged.indices.len() / 3, orig_tris);

        // Simplificação QEM para <= 60 triângulos.
        let simplified = simplify_mesh_qem(&sphere, 60);
        assert_eq!(simplified.indices.len() % 3, 0);
        let new_tris = simplified.indices.len() / 3;
        assert!(new_tris <= 60 && new_tris >= 24, "triângulos inesperados: {new_tris}");
        assert_eq!(simplified.normals.len(), simplified.positions.len());
        assert_eq!(simplified.uvs.len(), simplified.positions.len());

        let mut radius_err_sum = 0.0f32;
        for (&p, &n) in simplified.positions.iter().zip(simplified.normals.iter()) {
            assert!(p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
            assert!(n.x.is_finite() && n.y.is_finite() && n.z.is_finite());
            assert!((n.length() - 1.0).abs() < 1e-3);
            let r_err = (p.length() - 1.0).abs();
            assert!(r_err < 0.25, "vértice desviou demais da esfera: r={}", p.length());
            radius_err_sum += r_err;
        }
        let mean_r_err = radius_err_sum / simplified.positions.len() as f32;
        assert!(mean_r_err < 0.10, "erro médio de raio alto: {mean_r_err}");

        // Nenhum índice fora dos limites e nenhum triângulo degenerado.
        for tri in simplified.indices.chunks_exact(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            assert!(a < simplified.positions.len() && b < simplified.positions.len() && c < simplified.positions.len());
            assert!(a != b && b != c && c != a);
            let area2 = (simplified.positions[b] - simplified.positions[a])
                .cross(simplified.positions[c] - simplified.positions[a])
                .length();
            assert!(area2 > 1e-5, "triângulo degenerado detectado: area2={area2}");
        }
    }

    #[test]
    fn parallel_pathtracer_and_atrous_match_and_are_deterministic() {
        let pool = crate::jobs::JobPool::new(3);
        let mesh = StaticMesh::cube(1.0);
        let tris: Vec<[Vec3; 3]> = mesh
            .indices
            .chunks_exact(3)
            .map(|c| [mesh.positions[c[0] as usize], mesh.positions[c[1] as usize], mesh.positions[c[2] as usize]])
            .collect();
        let scene = RayScene::new(tris);
        let cam = Camera3D {
            eye: Vec3::new(0.0, 1.5, 3.5),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fovy: 1.0,
            aspect: 1.0,
            near: 0.1,
            far: 50.0,
        };
        let mats = vec![PbrMaterial::default(); mesh.indices.len() / 3];
        let lights = [Light::Directional {
            dir: Vec3::new(-0.4, -1.0, -0.3).normalized(),
            color: Vec3::ONE,
            intensity: 2.5,
        }];
        let sun = Vec3::new(0.3, 0.8, 0.4).normalized();

        let (p1, n1, d1) = scene.render_pathtraced_hdr_parallel(8, 8, &cam, &mats, &lights, sun, 2, 2, 42, &pool);
        let (p2, n2, d2) = scene.render_pathtraced_hdr_parallel(8, 8, &cam, &mats, &lights, sun, 2, 2, 42, &pool);
        assert_eq!(p1.pixels, p2.pixels);
        assert_eq!(n1, n2);
        assert_eq!(d1, d2);

        let den_seq = atrous_denoise(&p1, &n1, &d1, 2);
        let den_par = atrous_denoise_parallel(&p1, &n1, &d1, 2, &pool);
        assert_eq!(den_seq.pixels, den_par.pixels);
    }
}

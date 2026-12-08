//! Estruturas espaciais 3D (v4, sem GPU): Frustum3D (Gribb–Hartmann) e BVH de AABBs.
use crate::math::{Mat4, Vec3};
use crate::math3d::{Aabb3, Plane, Ray};
use std::cmp::Ordering;

fn row(m: &Mat4, i: usize) -> [f32; 4] {
    [m.m[i], m.m[4 + i], m.m[8 + i], m.m[12 + i]]
}
fn add4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}
fn sub4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}
fn plane_from(a: [f32; 4]) -> Plane {
    let n = Vec3::new(a[0], a[1], a[2]);
    let l = n.length();
    if l < 1e-12 {
        Plane { normal: n, d: a[3] }
    } else {
        Plane { normal: n * (1.0 / l), d: a[3] / l }
    }
}

/// Seis planos com normais apontando para dentro: esq, dir, baixo, topo, near, far.
#[derive(Clone, Copy, Debug)]
pub struct Frustum3D {
    pub planes: [Plane; 6],
}
impl Frustum3D {
    pub fn from_view_proj(m: &Mat4) -> Self {
        let (r0, r1, r2, r3) = (row(m, 0), row(m, 1), row(m, 2), row(m, 3));
        Self {
            planes: [
                plane_from(add4(r3, r0)),
                plane_from(sub4(r3, r0)),
                plane_from(add4(r3, r1)),
                plane_from(sub4(r3, r1)),
                plane_from(add4(r3, r2)),
                plane_from(sub4(r3, r2)),
            ],
        }
    }
    pub fn contains_point(&self, p: Vec3) -> bool {
        self.planes.iter().all(|pl| pl.distance(p) >= 0.0)
    }
    pub fn intersects_sphere(&self, c: Vec3, r: f32) -> bool {
        self.planes.iter().all(|pl| pl.distance(c) >= -r)
    }
    pub fn intersects_aabb(&self, b: &Aabb3) -> bool {
        for pl in &self.planes {
            let n = pl.normal;
            let p = Vec3::new(
                if n.x >= 0.0 { b.max.x } else { b.min.x },
                if n.y >= 0.0 { b.max.y } else { b.min.y },
                if n.z >= 0.0 { b.max.z } else { b.min.z },
            );
            if pl.distance(p) < 0.0 {
                return false;
            }
        }
        true
    }
}

fn union(a: &Aabb3, b: &Aabb3) -> Aabb3 {
    Aabb3::new(
        Vec3::new(a.min.x.min(b.min.x), a.min.y.min(b.min.y), a.min.z.min(b.min.z)),
        Vec3::new(a.max.x.max(b.max.x), a.max.y.max(b.max.y), a.max.z.max(b.max.z)),
    )
}
fn center(a: &Aabb3) -> Vec3 {
    (a.min + a.max) * 0.5
}
fn axis_of(v: Vec3, axis: usize) -> f32 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

struct BvhNode {
    bounds: Aabb3,
    left: usize,
    right: usize,
    start: usize,
    /// > 0 apenas em folhas.
    count: usize,
}

/// BVH estática (split pela mediana no eixo mais longo). Índices referem-se à entrada de `build`.
pub struct Bvh {
    boxes: Vec<Aabb3>,
    order: Vec<usize>,
    nodes: Vec<BvhNode>,
}
impl Bvh {
    pub fn build(boxes: Vec<Aabb3>) -> Self {
        let n = boxes.len();
        let mut b = Self { boxes, order: (0..n).collect(), nodes: Vec::new() };
        if n > 0 {
            b.build_node(0, n);
        }
        b
    }
    pub fn len(&self) -> usize {
        self.boxes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.boxes.is_empty()
    }
    fn build_node(&mut self, lo: usize, hi: usize) -> usize {
        let mut bounds = self.boxes[self.order[lo]];
        for &i in &self.order[lo + 1..hi] {
            bounds = union(&bounds, &self.boxes[i]);
        }
        let idx = self.nodes.len();
        if hi - lo <= 2 {
            self.nodes.push(BvhNode { bounds, left: 0, right: 0, start: lo, count: hi - lo });
            return idx;
        }
        let ext = bounds.max - bounds.min;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let boxes = &self.boxes;
        self.order[lo..hi].sort_by(|&a, &b| {
            axis_of(center(&boxes[a]), axis)
                .partial_cmp(&axis_of(center(&boxes[b]), axis))
                .unwrap_or(Ordering::Equal)
        });
        let mid = (lo + hi) / 2;
        self.nodes.push(BvhNode { bounds, left: 0, right: 0, start: lo, count: 0 });
        let l = self.build_node(lo, mid);
        let r = self.build_node(mid, hi);
        self.nodes[idx].left = l;
        self.nodes[idx].right = r;
        idx
    }
    /// Índices (ordenados) das caixas que intersectam `q`.
    pub fn query_aabb(&self, q: &Aabb3) -> Vec<usize> {
        let mut out = Vec::new();
        if self.nodes.is_empty() {
            return out;
        }
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let n = &self.nodes[i];
            if !n.bounds.intersects(q) {
                continue;
            }
            if n.count > 0 {
                for &k in &self.order[n.start..n.start + n.count] {
                    if self.boxes[k].intersects(q) {
                        out.push(k);
                    }
                }
            } else {
                stack.push(n.left);
                stack.push(n.right);
            }
        }
        out.sort_unstable();
        out
    }
    /// Caixa mais próxima atingida pelo raio: (índice, distância t).
    pub fn raycast(&self, ray: &Ray) -> Option<(usize, f32)> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best: Option<(usize, f32)> = None;
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let n = &self.nodes[i];
            let Some(t) = ray.hit_aabb(&n.bounds) else { continue };
            if let Some((_, bt)) = best {
                if t > bt {
                    continue;
                }
            }
            if n.count > 0 {
                for &k in &self.order[n.start..n.start + n.count] {
                    if let Some(t) = ray.hit_aabb(&self.boxes[k]) {
                        if best.map_or(true, |(_, bt)| t < bt) {
                            best = Some((k, t));
                        }
                    }
                }
            } else {
                stack.push(n.left);
                stack.push(n.right);
            }
        }
        best
    }
}

/// Grade espacial hash 3D para broadphase O(1) de objetos dinâmicos.
pub struct SpatialHash3D {
    cell_size: f32,
    cells: std::collections::HashMap<(i32, i32, i32), Vec<usize>>,
}

impl SpatialHash3D {
    pub fn new(cell_size: f32) -> Self {
        Self {
            cell_size: cell_size.max(1e-3),
            cells: std::collections::HashMap::new(),
        }
    }
    pub fn clear(&mut self) {
        self.cells.clear();
    }
    fn cell_coord(&self, v: f32) -> i32 {
        (v / self.cell_size).floor() as i32
    }
    pub fn insert(&mut self, id: usize, bounds: &Aabb3) {
        let (x0, x1) = (self.cell_coord(bounds.min.x), self.cell_coord(bounds.max.x));
        let (y0, y1) = (self.cell_coord(bounds.min.y), self.cell_coord(bounds.max.y));
        let (z0, z1) = (self.cell_coord(bounds.min.z), self.cell_coord(bounds.max.z));
        for z in z0..=z1 {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    self.cells.entry((x, y, z)).or_default().push(id);
                }
            }
        }
    }
    pub fn query(&self, bounds: &Aabb3) -> Vec<usize> {
        let (x0, x1) = (self.cell_coord(bounds.min.x), self.cell_coord(bounds.max.x));
        let (y0, y1) = (self.cell_coord(bounds.min.y), self.cell_coord(bounds.max.y));
        let (z0, z1) = (self.cell_coord(bounds.min.z), self.cell_coord(bounds.max.z));
        let mut out = Vec::new();
        for z in z0..=z1 {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    if let Some(list) = self.cells.get(&(x, y, z)) {
                        out.extend_from_slice(list);
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::Pcg32;

    fn cube(c: Vec3, h: f32) -> Aabb3 {
        Aabb3::new(c - Vec3::ONE * h, c + Vec3::ONE * h)
    }

    #[test]
    fn frustum_culls_outside_and_behind() {
        let proj = Mat4::perspective(std::f32::consts::FRAC_PI_2, 1.0, 0.1, 100.0);
        let view = Mat4::look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let f = Frustum3D::from_view_proj(&proj.mul(view));
        assert!(f.intersects_aabb(&cube(Vec3::ZERO, 1.0)));
        assert!(!f.intersects_aabb(&cube(Vec3::new(1000.0, 0.0, 0.0), 1.0)));
        assert!(!f.intersects_aabb(&cube(Vec3::new(0.0, 0.0, 50.0), 1.0)));
        assert!(f.intersects_sphere(Vec3::ZERO, 1.0));
        assert!(!f.intersects_sphere(Vec3::new(0.0, 0.0, 200.0), 1.0));
        assert!(f.contains_point(Vec3::ZERO));
    }

    #[test]
    fn bvh_query_and_raycast() {
        let boxes: Vec<Aabb3> = (0..100).map(|i| cube(Vec3::new(3.0 * i as f32, 0.0, 0.0), 0.5)).collect();
        let bvh = Bvh::build(boxes);
        let q = Aabb3::new(Vec3::new(8.7, -0.1, -0.1), Vec3::new(9.2, 0.1, 0.1));
        assert_eq!(bvh.query_aabb(&q), vec![3]);
        let ray = Ray { origin: Vec3::new(-10.0, 0.0, 0.0), dir: Vec3::X };
        let (i, t) = bvh.raycast(&ray).unwrap();
        assert_eq!(i, 0);
        assert!((t - 9.5).abs() < 1e-4);
    }

    #[test]
    fn bvh_matches_brute_force() {
        let mut rng = Pcg32::new(1, 2);
        let boxes: Vec<Aabb3> = (0..200)
            .map(|_| {
                let c = Vec3::new(rng.range_f32(-50.0, 50.0), rng.range_f32(-50.0, 50.0), rng.range_f32(-50.0, 50.0));
                cube(c, rng.range_f32(0.2, 2.0))
            })
            .collect();
        let bvh = Bvh::build(boxes.clone());
        for _ in 0..20 {
            let c = Vec3::new(rng.range_f32(-50.0, 50.0), rng.range_f32(-50.0, 50.0), rng.range_f32(-50.0, 50.0));
            let q = cube(c, 8.0);
            let brute: Vec<usize> = (0..boxes.len()).filter(|&i| boxes[i].intersects(&q)).collect();
            assert_eq!(bvh.query_aabb(&q), brute);
        }
    }
}

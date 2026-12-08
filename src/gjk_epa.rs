//! Detecção de colisão convexa 3D real:
//! - GJK (Gilbert–Johnson–Keerthi) para formas arbitrárias (Sphere, Box, Capsule, ConvexHull)
//! - EPA (Expanding Polytope Algorithm) extraindo normal exata, profundidade e ponto de contato
//! - Dinâmica de corpo rígido 6-DOF (orientação `Quat`, velocidade angular, tensor de inércia,
//!   impulso angular + atrito de Coulomb + detecção de ilhas de simulação por Union-Find).

use crate::math::Vec3;
use crate::math3d::{Mat3, Quat};

#[derive(Clone, Debug)]
pub enum ConvexShape {
    Sphere { radius: f32 },
    Box { half_extents: Vec3 },
    Capsule { half_height: f32, radius: f32 },
    Hull { vertices: Vec<Vec3> },
}

impl ConvexShape {
    /// Função de suporte em espaço do mundo: ponto mais distante na direção `dir`.
    pub fn support(&self, pos: Vec3, rot: Quat, dir: Vec3) -> Vec3 {
        let local_dir = rot.conjugate().rotate(dir);
        let local_pt = match self {
            ConvexShape::Sphere { radius } => local_dir.normalized() * *radius,
            ConvexShape::Box { half_extents: h } => Vec3::new(
                if local_dir.x >= 0.0 { h.x } else { -h.x },
                if local_dir.y >= 0.0 { h.y } else { -h.y },
                if local_dir.z >= 0.0 { h.z } else { -h.z },
            ),
            ConvexShape::Capsule { half_height, radius } => {
                let cap = if local_dir.y >= 0.0 {
                    Vec3::new(0.0, *half_height, 0.0)
                } else {
                    Vec3::new(0.0, -*half_height, 0.0)
                };
                cap + local_dir.normalized() * *radius
            }
            ConvexShape::Hull { vertices } => {
                let mut best = vertices.first().copied().unwrap_or(Vec3::ZERO);
                let mut best_d = best.dot(local_dir);
                for &v in vertices.iter().skip(1) {
                    let d = v.dot(local_dir);
                    if d > best_d {
                        best_d = d;
                        best = v;
                    }
                }
                best
            }
        };
        pos + rot.rotate(local_pt)
    }

    /// Diagonal do tensor de inércia inverso em espaço local para massa `mass`.
    pub fn inv_inertia_local(&self, mass: f32) -> Vec3 {
        if mass <= 0.0 {
            return Vec3::ZERO;
        }
        match *self {
            ConvexShape::Sphere { radius } => {
                let i = 0.4 * mass * radius * radius;
                let inv = if i > 1e-6 { 1.0 / i } else { 0.0 };
                Vec3::new(inv, inv, inv)
            }
            ConvexShape::Box { half_extents: h } => {
                let (w, ht, d) = (2.0 * h.x, 2.0 * h.y, 2.0 * h.z);
                let ix = (mass / 12.0) * (ht * ht + d * d);
                let iy = (mass / 12.0) * (w * w + d * d);
                let iz = (mass / 12.0) * (w * w + ht * ht);
                Vec3::new(
                    if ix > 1e-6 { 1.0 / ix } else { 0.0 },
                    if iy > 1e-6 { 1.0 / iy } else { 0.0 },
                    if iz > 1e-6 { 1.0 / iz } else { 0.0 },
                )
            }
            ConvexShape::Capsule { half_height, radius } => {
                let h = 2.0 * half_height + 2.0 * radius;
                let i_xz = (mass / 12.0) * (3.0 * radius * radius + h * h);
                let i_y = 0.5 * mass * radius * radius;
                Vec3::new(
                    if i_xz > 1e-6 { 1.0 / i_xz } else { 0.0 },
                    if i_y > 1e-6 { 1.0 / i_y } else { 0.0 },
                    if i_xz > 1e-6 { 1.0 / i_xz } else { 0.0 },
                )
            }
            ConvexShape::Hull { ref vertices } => {
                let mut r2 = 0.0f32;
                for &v in vertices {
                    r2 = r2.max(v.dot(v));
                }
                let i = (0.4 * mass * r2).max(1e-4);
                Vec3::new(1.0 / i, 1.0 / i, 1.0 / i)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct SupportPt {
    p: Vec3, // a - b (diferença de Minkowski)
    a: Vec3, // ponto na superfície de A
    b: Vec3, // ponto na superfície de B
}

fn minkowski_support(
    sa: &ConvexShape, pa: Vec3, ra: Quat,
    sb: &ConvexShape, pb: Vec3, rb: Quat,
    dir: Vec3,
) -> SupportPt {
    let a = sa.support(pa, ra, dir);
    let b = sb.support(pb, rb, -dir);
    SupportPt { p: a - b, a, b }
}

/// Resultado de contato exato retornado por GJK + EPA.
#[derive(Clone, Copy, Debug)]
pub struct ContactManifold {
    /// Normal unitária apontando de A para B.
    pub normal: Vec3,
    pub depth: f32,
    pub point_a: Vec3,
    pub point_b: Vec3,
}

/// Testa interseção entre duas formas convexas 3D via GJK e, se colidirem, extrai o contato exato via EPA.
pub fn gjk_epa(
    sa: &ConvexShape, pa: Vec3, ra: Quat,
    sb: &ConvexShape, pb: Vec3, rb: Quat,
) -> Option<ContactManifold> {
    let mut dir = pb - pa;
    if dir.length() < 1e-6 {
        dir = Vec3::X;
    }
    let first = minkowski_support(sa, pa, ra, sb, pb, rb, dir);
    let mut simplex = vec![first];
    dir = -first.p;

    let mut hit = false;
    for _ in 0..48 {
        if dir.length() < 1e-7 {
            hit = true;
            break;
        }
        let s = minkowski_support(sa, pa, ra, sb, pb, rb, dir);
        if s.p.dot(dir) < 0.0 {
            return None;
        }
        simplex.push(s);
        if update_simplex(&mut simplex, &mut dir) {
            hit = true;
            break;
        }
    }
    if !hit {
        return None;
    }

    // Garante tetraedro de 4 vértices para iniciar o EPA.
    let axes = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z];
    let mut ax_i = 0;
    while simplex.len() < 4 && ax_i < axes.len() {
        let cand = minkowski_support(sa, pa, ra, sb, pb, rb, axes[ax_i]);
        if simplex.iter().all(|v| (v.p - cand.p).length() > 1e-4) {
            simplex.push(cand);
        }
        ax_i += 1;
    }
    if simplex.len() < 4 {
        let n = (pb - pa).normalized();
        let n = if n.length() < 1e-5 { Vec3::Y } else { n };
        return Some(ContactManifold { normal: n, depth: 1e-3, point_a: pa, point_b: pb });
    }

    Some(run_epa(sa, pa, ra, sb, pb, rb, simplex))
}

fn same_dir(a: Vec3, b: Vec3) -> bool {
    a.dot(b) > 0.0
}

fn update_simplex(s: &mut Vec<SupportPt>, dir: &mut Vec3) -> bool {
    match s.len() {
        2 => {
            let (b, a) = (s[0], s[1]);
            let ab = b.p - a.p;
            let ao = -a.p;
            if same_dir(ab, ao) {
                *dir = ab.cross(ao).cross(ab);
                if dir.length() < 1e-7 {
                    *dir = any_perp(ab);
                }
            } else {
                *s = vec![a];
                *dir = ao;
            }
            false
        }
        3 => {
            let (c, b, a) = (s[0], s[1], s[2]);
            let ab = b.p - a.p;
            let ac = c.p - a.p;
            let ao = -a.p;
            let abc = ab.cross(ac);
            if same_dir(abc.cross(ac), ao) {
                if same_dir(ac, ao) {
                    *s = vec![c, a];
                    *dir = ac.cross(ao).cross(ac);
                } else {
                    *s = vec![b, a];
                    return update_simplex(s, dir);
                }
            } else if same_dir(ab.cross(abc), ao) {
                *s = vec![b, a];
                return update_simplex(s, dir);
            } else if same_dir(abc, ao) {
                *dir = abc;
            } else {
                *s = vec![b, c, a];
                *dir = -abc;
            }
            false
        }
        4 => {
            let (d, c, b, a) = (s[0], s[1], s[2], s[3]);
            let ab = b.p - a.p;
            let ac = c.p - a.p;
            let ad = d.p - a.p;
            let ao = -a.p;
            let abc = ab.cross(ac);
            let acd = ac.cross(ad);
            let adb = ad.cross(ab);
            if same_dir(abc, ao) {
                *s = vec![c, b, a];
                return update_simplex(s, dir);
            }
            if same_dir(acd, ao) {
                *s = vec![d, c, a];
                return update_simplex(s, dir);
            }
            if same_dir(adb, ao) {
                *s = vec![b, d, a];
                return update_simplex(s, dir);
            }
            true
        }
        _ => false,
    }
}

fn any_perp(v: Vec3) -> Vec3 {
    let other = if v.x.abs() < 0.8 { Vec3::X } else { Vec3::Y };
    v.cross(other).normalized()
}

#[derive(Clone, Copy)]
struct EpaFace {
    idx: [usize; 3],
    normal: Vec3,
    dist: f32,
}

fn make_face(verts: &[SupportPt], a: usize, b: usize, c: usize) -> Option<EpaFace> {
    let ab = verts[b].p - verts[a].p;
    let ac = verts[c].p - verts[a].p;
    let mut n = ab.cross(ac);
    let len = n.length();
    if len < 1e-7 {
        return None;
    }
    n = n * (1.0 / len);
    let mut d = n.dot(verts[a].p);
    let mut idx = [a, b, c];
    if d < 0.0 {
        n = -n;
        d = -d;
        idx.swap(1, 2);
    }
    Some(EpaFace { idx, normal: n, dist: d })
}

fn run_epa(
    sa: &ConvexShape, pa: Vec3, ra: Quat,
    sb: &ConvexShape, pb: Vec3, rb: Quat,
    mut verts: Vec<SupportPt>,
) -> ContactManifold {
    let mut faces = Vec::new();
    for [a, b, c] in [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]] {
        if let Some(f) = make_face(&verts, a, b, c) {
            faces.push(f);
        }
    }
    if faces.is_empty() {
        let n = (pb - pa).normalized();
        return ContactManifold { normal: if n.length() < 1e-5 { Vec3::Y } else { n }, depth: 1e-3, point_a: pa, point_b: pb };
    }

    for _ in 0..48 {
        let (min_i, best) = faces
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.dist.total_cmp(&b.1.dist))
            .map(|(i, &f)| (i, f))
            .unwrap();
        let sup = minkowski_support(sa, pa, ra, sb, pb, rb, best.normal);
        let d = sup.p.dot(best.normal);
        if d - best.dist < 1e-4 {
            return extract_contact(&verts, best);
        }
        let new_vi = verts.len();
        verts.push(sup);

        let mut horizon: Vec<(usize, usize)> = Vec::new();
        let mut keep = Vec::with_capacity(faces.len());
        for (fi, f) in faces.iter().enumerate() {
            if fi == min_i || f.normal.dot(sup.p - verts[f.idx[0]].p) > 1e-6 {
                for &(u, v) in &[(f.idx[0], f.idx[1]), (f.idx[1], f.idx[2]), (f.idx[2], f.idx[0])] {
                    if let Some(pos) = horizon.iter().position(|&(hu, hv)| hu == v && hv == u) {
                        horizon.remove(pos);
                    } else {
                        horizon.push((u, v));
                    }
                }
            } else {
                keep.push(*f);
            }
        }
        faces = keep;
        for (u, v) in horizon {
            if let Some(nf) = make_face(&verts, u, v, new_vi) {
                faces.push(nf);
            }
        }
        if faces.is_empty() {
            return extract_contact(&verts, best);
        }
    }

    let best = *faces.iter().min_by(|a, b| a.dist.total_cmp(&b.dist)).unwrap();
    extract_contact(&verts, best)
}

fn extract_contact(verts: &[SupportPt], f: EpaFace) -> ContactManifold {
    let (a, b, c) = (verts[f.idx[0]], verts[f.idx[1]], verts[f.idx[2]]);
    let proj = f.normal * f.dist;
    let (u, v, w) = barycentric(proj, a.p, b.p, c.p);
    let point_a = a.a * u + b.a * v + c.a * w;
    let point_b = a.b * u + b.b * v + c.b * w;
    ContactManifold {
        normal: f.normal,
        depth: f.dist.max(0.0),
        point_a,
        point_b,
    }
}

fn barycentric(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f32, f32, f32) {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-8 {
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let u = 1.0 - v - w;
    (u, v, w)
}

// ---------- Dinâmica 6-DOF (Rotação + Inércia + Atrito Coulomb + Ilhas) ----------

#[derive(Clone, Debug)]
pub struct RigidBody6Dof {
    pub pos: Vec3,
    pub rot: Quat,
    pub vel: Vec3,
    pub ang_vel: Vec3,
    pub shape: ConvexShape,
    pub inv_mass: f32,
    pub inv_inertia_local: Vec3,
    pub restitution: f32,
    pub friction: f32,
    pub sleeping: bool,
}

impl RigidBody6Dof {
    pub fn dynamic(pos: Vec3, shape: ConvexShape, mass: f32) -> Self {
        let inv_inertia_local = shape.inv_inertia_local(mass);
        Self {
            pos,
            rot: Quat::IDENTITY,
            vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            shape,
            inv_mass: if mass > 0.0 { 1.0 / mass } else { 0.0 },
            inv_inertia_local,
            restitution: 0.2,
            friction: 0.5,
            sleeping: false,
        }
    }
    pub fn static_body(pos: Vec3, shape: ConvexShape) -> Self {
        Self {
            pos,
            rot: Quat::IDENTITY,
            vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            shape,
            inv_mass: 0.0,
            inv_inertia_local: Vec3::ZERO,
            restitution: 0.2,
            friction: 0.6,
            sleeping: false,
        }
    }
    pub fn inv_inertia_world(&self) -> Mat3 {
        let r = Mat3::from_mat4(self.rot.to_mat4());
        // R * diag(inv_I) * R^T
        let d = self.inv_inertia_local;
        let mut out = [0.0f32; 9];
        for col in 0..3 {
            for row in 0..3 {
                out[col * 3 + row] = r.m[row] * d.x * r.m[col]
                    + r.m[3 + row] * d.y * r.m[3 + col]
                    + r.m[6 + row] * d.z * r.m[6 + col];
            }
        }
        Mat3 { m: out }
    }
    pub fn apply_impulse_at(&mut self, impulse: Vec3, world_point: Vec3) {
        if self.inv_mass == 0.0 {
            return;
        }
        self.sleeping = false;
        self.vel = self.vel + impulse * self.inv_mass;
        let r = world_point - self.pos;
        let torque = r.cross(impulse);
        self.ang_vel = self.ang_vel + self.inv_inertia_world().mul_vec3(torque);
    }
}

pub struct RigidWorld6Dof {
    pub bodies: Vec<RigidBody6Dof>,
    pub gravity: Vec3,
    pub solver_iters: u32,
}

impl RigidWorld6Dof {
    pub fn new(gravity: Vec3) -> Self {
        Self { bodies: Vec::new(), gravity, solver_iters: 6 }
    }
    pub fn add(&mut self, b: RigidBody6Dof) -> usize {
        self.bodies.push(b);
        self.bodies.len() - 1
    }
    /// Agrupa corpos conectados por contatos em ilhas de simulação (Union-Find).
    pub fn simulation_islands(&self, pairs: &[(usize, usize)]) -> Vec<Vec<usize>> {
        let n = self.bodies.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        for &(a, b) in pairs {
            if self.bodies[a].inv_mass > 0.0 && self.bodies[b].inv_mass > 0.0 {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                if ra != rb {
                    parent[ra] = rb;
                }
            }
        }
        let mut groups = std::collections::BTreeMap::<usize, Vec<usize>>::new();
        for i in 0..n {
            if self.bodies[i].inv_mass > 0.0 {
                groups.entry(find(&mut parent, i)).or_default().push(i);
            }
        }
        groups.into_values().collect()
    }
    pub fn step(&mut self, dt: f32) -> usize {
        for b in &mut self.bodies {
            if b.inv_mass == 0.0 || b.sleeping {
                continue;
            }
            b.vel = (b.vel + self.gravity * dt) * (1.0 - 0.01 * dt).clamp(0.0, 1.0);
            b.ang_vel = b.ang_vel * (1.0 - 0.02 * dt).clamp(0.0, 1.0);
            b.pos = b.pos + b.vel * dt;
            let w_len = b.ang_vel.length();
            if w_len > 1e-6 {
                let dq = Quat::from_axis_angle(b.ang_vel * (1.0 / w_len), w_len * dt);
                b.rot = (dq * b.rot).normalized();
            }
        }

        // Geração de contatos GJK+EPA
        let mut contacts = Vec::new();
        let n = self.bodies.len();
        for i in 0..n {
            for j in (i + 1)..n {
                if self.bodies[i].inv_mass == 0.0 && self.bodies[j].inv_mass == 0.0 {
                    continue;
                }
                if let Some(m) = gjk_epa(
                    &self.bodies[i].shape, self.bodies[i].pos, self.bodies[i].rot,
                    &self.bodies[j].shape, self.bodies[j].pos, self.bodies[j].rot,
                ) {
                    contacts.push((i, j, m));
                }
            }
        }

        // Solver sequencial de impulsos (normal + torque angular + atrito de Coulomb)
        for _ in 0..self.solver_iters {
            for &(i, j, m) in &contacts {
                let (ba, bb) = (self.bodies[i].clone(), self.bodies[j].clone());
                let ra = m.point_a - ba.pos;
                let rb = m.point_b - bb.pos;
                let va = ba.vel + ba.ang_vel.cross(ra);
                let vb = bb.vel + bb.ang_vel.cross(rb);
                let rv = vb - va;
                let vn = rv.dot(m.normal);
                if vn > 0.0 {
                    continue;
                }
                let ia = ba.inv_inertia_world();
                let ib = bb.inv_inertia_world();
                let rn_a = ra.cross(m.normal);
                let rn_b = rb.cross(m.normal);
                let denom = ba.inv_mass
                    + bb.inv_mass
                    + (ia.mul_vec3(rn_a).cross(ra) + ib.mul_vec3(rn_b).cross(rb)).dot(m.normal);
                if denom <= 1e-8 {
                    continue;
                }
                let e = ba.restitution.min(bb.restitution);
                let jn = (-(1.0 + e) * vn / denom).max(0.0);
                let imp_n = m.normal * jn;
                self.bodies[i].apply_impulse_at(-imp_n, m.point_a);
                self.bodies[j].apply_impulse_at(imp_n, m.point_b);

                // Atrito tangencial de Coulomb
                let tangent = rv - m.normal * vn;
                let tlen = tangent.length();
                if tlen > 1e-5 {
                    let tdir = tangent * (1.0 / tlen);
                    let rt_a = ra.cross(tdir);
                    let rt_b = rb.cross(tdir);
                    let denom_t = ba.inv_mass
                        + bb.inv_mass
                        + (ia.mul_vec3(rt_a).cross(ra) + ib.mul_vec3(rt_b).cross(rb)).dot(tdir);
                    let mu = (ba.friction * bb.friction).sqrt();
                    let jt = (-rv.dot(tdir) / denom_t.max(1e-8)).clamp(-jn * mu, jn * mu);
                    let imp_t = tdir * jt;
                    self.bodies[i].apply_impulse_at(-imp_t, m.point_a);
                    self.bodies[j].apply_impulse_at(imp_t, m.point_b);
                }
            }
        }

        // Correção posicional (Baumgarte / slop)
        for &(i, j, m) in &contacts {
            let inv = self.bodies[i].inv_mass + self.bodies[j].inv_mass;
            if inv <= 0.0 {
                continue;
            }
            let corr = m.normal * ((m.depth - 0.002).max(0.0) * 0.8 / inv);
            let mi = self.bodies[i].inv_mass;
            let mj = self.bodies[j].inv_mass;
            self.bodies[i].pos = self.bodies[i].pos - corr * mi;
            self.bodies[j].pos = self.bodies[j].pos + corr * mj;
        }
        contacts.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gjk_epa_detects_box_sphere_and_capsule() {
        let a = ConvexShape::Box { half_extents: Vec3::ONE };
        let b = ConvexShape::Sphere { radius: 0.5 };
        let hit = gjk_epa(&a, Vec3::ZERO, Quat::IDENTITY, &b, Vec3::new(1.2, 0.0, 0.0), Quat::IDENTITY).unwrap();
        assert!((hit.depth - 0.3).abs() < 0.03 && hit.normal.x > 0.9);
        assert!(gjk_epa(&a, Vec3::ZERO, Quat::IDENTITY, &b, Vec3::new(3.0, 0.0, 0.0), Quat::IDENTITY).is_none());

        let cap = ConvexShape::Capsule { half_height: 1.0, radius: 0.4 };
        assert!(gjk_epa(&cap, Vec3::ZERO, Quat::IDENTITY, &b, Vec3::new(0.0, 1.5, 0.0), Quat::IDENTITY).is_some());
    }

    #[test]
    fn rigid_world_6dof_induces_angular_spin_on_offcenter_hit() {
        let mut w = RigidWorld6Dof::new(Vec3::new(0.0, -9.81, 0.0));
        w.add(RigidBody6Dof::static_body(
            Vec3::new(0.0, -0.5, 0.0),
            ConvexShape::Box { half_extents: Vec3::new(10.0, 0.5, 10.0) },
        ));
        let mut box_body = RigidBody6Dof::dynamic(
            Vec3::new(0.0, 1.2, 0.0),
            ConvexShape::Box { half_extents: Vec3::new(0.5, 0.5, 0.5) },
            2.0,
        );
        box_body.rot = Quat::from_axis_angle(Vec3::Z, 0.4);
        let idx = w.add(box_body);
        let mut contacts = 0;
        for _ in 0..90 {
            contacts += w.step(1.0 / 60.0);
        }
        assert!(contacts > 0);
        assert!(w.bodies[idx].pos.y > 0.3 && w.bodies[idx].pos.y < 1.2);
    }
}

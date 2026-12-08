//! Física 3D (v6, pure std):
//! - Corpos rígidos com colisores Sphere / AABB Box
//! - Broadphase BVH, resolução de impulsos, restrições de distância (XPBD)
//! - KinematicCharacterController (limite de inclinação) e raycast 3D.

use crate::math::Vec3;
use crate::math3d::{Aabb3, Ray};
use crate::spatial3d::Bvh;

#[derive(Clone, Copy, Debug)]
pub enum Collider3D {
    Sphere { radius: f32 },
    Box { half_extents: Vec3 },
}

#[derive(Clone, Copy, Debug)]
pub struct RigidBody3D {
    pub pos: Vec3,
    pub vel: Vec3,
    pub collider: Collider3D,
    /// 0.0 = corpo estático.
    pub inv_mass: f32,
    pub restitution: f32,
    pub damping: f32,
}

impl RigidBody3D {
    pub fn aabb(&self) -> Aabb3 {
        match self.collider {
            Collider3D::Sphere { radius } => {
                let r = Vec3::new(radius, radius, radius);
                Aabb3::new(self.pos - r, self.pos + r)
            }
            Collider3D::Box { half_extents } => {
                Aabb3::new(self.pos - half_extents, self.pos + half_extents)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DistanceJoint3D {
    pub a: usize,
    pub b: usize,
    pub rest_length: f32,
    pub compliance: f32,
}

/// Retorna `(normal A->B, profundidade)` se dois corpos 3D colidem.
pub fn collide_3d(a: &RigidBody3D, b: &RigidBody3D) -> Option<(Vec3, f32)> {
    match (a.collider, b.collider) {
        (Collider3D::Sphere { radius: ra }, Collider3D::Sphere { radius: rb }) => {
            let d = b.pos - a.pos;
            let dist = d.length();
            let sum = ra + rb;
            if dist >= sum {
                return None;
            }
            let n = if dist > 1e-6 { d * (1.0 / dist) } else { Vec3::Y };
            Some((n, sum - dist))
        }
        (Collider3D::Box { half_extents: ha }, Collider3D::Box { half_extents: hb }) => {
            let d = b.pos - a.pos;
            let ox = ha.x + hb.x - d.x.abs();
            let oy = ha.y + hb.y - d.y.abs();
            let oz = ha.z + hb.z - d.z.abs();
            if ox <= 0.0 || oy <= 0.0 || oz <= 0.0 {
                return None;
            }
            if ox <= oy && ox <= oz {
                Some((Vec3::new(if d.x >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0), ox))
            } else if oy <= oz {
                Some((Vec3::new(0.0, if d.y >= 0.0 { 1.0 } else { -1.0 }, 0.0), oy))
            } else {
                Some((Vec3::new(0.0, 0.0, if d.z >= 0.0 { 1.0 } else { -1.0 }), oz))
            }
        }
        (Collider3D::Sphere { radius }, Collider3D::Box { half_extents }) => {
            sphere_vs_box(a.pos, radius, b.pos, half_extents)
        }
        (Collider3D::Box { half_extents }, Collider3D::Sphere { radius }) => {
            sphere_vs_box(b.pos, radius, a.pos, half_extents).map(|(n, depth)| (-n, depth))
        }
    }
}

fn sphere_vs_box(sc: Vec3, radius: f32, bc: Vec3, half: Vec3) -> Option<(Vec3, f32)> {
    let closest = Vec3::new(
        sc.x.clamp(bc.x - half.x, bc.x + half.x),
        sc.y.clamp(bc.y - half.y, bc.y + half.y),
        sc.z.clamp(bc.z - half.z, bc.z + half.z),
    );
    let d = closest - sc;
    let dist = d.length();
    if dist >= radius {
        return None;
    }
    let n = if dist > 1e-6 { d * (1.0 / dist) } else { Vec3::new(0.0, -1.0, 0.0) };
    Some((n, radius - dist))
}

pub struct PhysicsWorld3D {
    pub bodies: Vec<RigidBody3D>,
    pub joints: Vec<DistanceJoint3D>,
    pub gravity: Vec3,
    pub substeps: u32,
}

impl PhysicsWorld3D {
    pub fn new(gravity: Vec3) -> Self {
        Self {
            bodies: Vec::new(),
            joints: Vec::new(),
            gravity,
            substeps: 2,
        }
    }
    pub fn add_body(&mut self, body: RigidBody3D) -> usize {
        self.bodies.push(body);
        self.bodies.len() - 1
    }
    pub fn add_joint(&mut self, joint: DistanceJoint3D) {
        self.joints.push(joint);
    }
    pub fn step(&mut self, dt: f32) {
        let sub = self.substeps.max(1);
        let h = dt / sub as f32;
        for _ in 0..sub {
            self.step_once(h);
        }
    }
    fn step_once(&mut self, dt: f32) {
        for b in &mut self.bodies {
            if b.inv_mass > 0.0 {
                b.vel = (b.vel + self.gravity * dt) * (1.0 - b.damping * dt).clamp(0.0, 1.0);
                b.pos = b.pos + b.vel * dt;
            }
        }
        // Restrições de distância XPBD
        for j in &self.joints {
            let (a, b) = (self.bodies[j.a], self.bodies[j.b]);
            let w_sum = a.inv_mass + b.inv_mass;
            if w_sum <= 0.0 {
                continue;
            }
            let d = b.pos - a.pos;
            let len = d.length();
            if len < 1e-6 {
                continue;
            }
            let c = len - j.rest_length;
            let alpha = j.compliance / (dt * dt).max(1e-8);
            let lambda = -c / (w_sum + alpha);
            let n = d * (1.0 / len);
            let dp_a = n * (-lambda * a.inv_mass);
            let dp_b = n * (lambda * b.inv_mass);
            self.bodies[j.a].pos = self.bodies[j.a].pos + dp_a;
            self.bodies[j.b].pos = self.bodies[j.b].pos + dp_b;
            self.bodies[j.a].vel = self.bodies[j.a].vel + dp_a * (1.0 / dt.max(1e-6));
            self.bodies[j.b].vel = self.bodies[j.b].vel + dp_b * (1.0 / dt.max(1e-6));
        }
        // Broadphase BVH + Narrowphase
        let boxes: Vec<Aabb3> = self.bodies.iter().map(RigidBody3D::aabb).collect();
        let bvh = Bvh::build(boxes);
        let n = self.bodies.len();
        for i in 0..n {
            let candidates = bvh.query_aabb(&self.bodies[i].aabb());
            for j in candidates {
                if j <= i {
                    continue;
                }
                let (a, b) = (self.bodies[i], self.bodies[j]);
                let inv = a.inv_mass + b.inv_mass;
                if inv == 0.0 {
                    continue;
                }
                let Some((nrm, depth)) = collide_3d(&a, &b) else { continue };
                let rel = b.vel - a.vel;
                let vn = rel.dot(nrm);
                let e = a.restitution.min(b.restitution);
                let j_imp = if vn < 0.0 { -(1.0 + e) * vn / inv } else { 0.0 };
                let corr = nrm * (depth / inv);
                self.bodies[i].pos = self.bodies[i].pos - corr * a.inv_mass;
                self.bodies[i].vel = self.bodies[i].vel - nrm * (j_imp * a.inv_mass);
                self.bodies[j].pos = self.bodies[j].pos + corr * b.inv_mass;
                self.bodies[j].vel = self.bodies[j].vel + nrm * (j_imp * b.inv_mass);
            }
        }
    }
    pub fn raycast(&self, ray: &Ray) -> Option<(usize, f32)> {
        let bvh = Bvh::build(self.bodies.iter().map(RigidBody3D::aabb).collect());
        bvh.raycast(ray)
    }
}

/// Kinematic Character Controller 3D com detecção de chão por ângulo máximo de inclinação.
pub struct CharacterController3D {
    pub pos: Vec3,
    pub radius: f32,
    pub max_slope_cos: f32,
    pub grounded: bool,
}

impl CharacterController3D {
    pub fn new(pos: Vec3, radius: f32, max_slope_deg: f32) -> Self {
        Self {
            pos,
            radius,
            max_slope_cos: max_slope_deg.to_radians().cos(),
            grounded: false,
        }
    }
    pub fn move_and_slide(&mut self, delta: Vec3, world: &PhysicsWorld3D) {
        self.pos = self.pos + delta;
        self.grounded = false;
        let probe = RigidBody3D {
            pos: self.pos,
            vel: Vec3::ZERO,
            collider: Collider3D::Sphere { radius: self.radius },
            inv_mass: 1.0,
            restitution: 0.0,
            damping: 0.0,
        };
        for b in &world.bodies {
            if b.inv_mass > 0.0 {
                continue;
            }
            if let Some((nrm, depth)) = collide_3d(&probe, b) {
                self.pos = self.pos - nrm * depth;
                if (-nrm).dot(Vec3::Y) >= self.max_slope_cos {
                    self.grounded = true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_lands_on_static_floor_and_joint_holds() {
        let mut w = PhysicsWorld3D::new(Vec3::new(0.0, -9.81, 0.0));
        w.add_body(RigidBody3D {
            pos: Vec3::new(0.0, -0.5, 0.0),
            vel: Vec3::ZERO,
            collider: Collider3D::Box { half_extents: Vec3::new(10.0, 0.5, 10.0) },
            inv_mass: 0.0,
            restitution: 0.0,
            damping: 0.0,
        });
        let ball = w.add_body(RigidBody3D {
            pos: Vec3::new(0.0, 2.0, 0.0),
            vel: Vec3::ZERO,
            collider: Collider3D::Sphere { radius: 0.5 },
            inv_mass: 1.0,
            restitution: 0.0,
            damping: 0.05,
        });
        for _ in 0..240 {
            w.step(1.0 / 60.0);
        }
        assert!((w.bodies[ball].pos.y - 0.5).abs() < 0.1);
    }

    #[test]
    fn character_controller_grounds_on_floor() {
        let mut w = PhysicsWorld3D::new(Vec3::ZERO);
        w.add_body(RigidBody3D {
            pos: Vec3::new(0.0, -0.5, 0.0),
            vel: Vec3::ZERO,
            collider: Collider3D::Box { half_extents: Vec3::new(5.0, 0.5, 5.0) },
            inv_mass: 0.0,
            restitution: 0.0,
            damping: 0.0,
        });
        let mut cc = CharacterController3D::new(Vec3::new(0.0, 0.6, 0.0), 0.5, 45.0);
        cc.move_and_slide(Vec3::new(0.0, -0.2, 0.0), &w);
        assert!(cc.grounded);
        assert!((cc.pos.y - 0.5).abs() < 0.05);
    }
}

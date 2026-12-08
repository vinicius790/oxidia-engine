//! Física 2D mínima (v6 std-only): corpos AABB, integração semi-implícita e resolução de impulso.
use crate::math::Vec2;

#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub pos: Vec2,
    pub vel: Vec2,
    pub half: Vec2,
    /// 0.0 = estático.
    pub inv_mass: f32,
    pub restitution: f32,
}

/// (normal de A→B, profundidade) se os AABBs se sobrepõem.
pub fn aabb_overlap(a: &Body, b: &Body) -> Option<(Vec2, f32)> {
    let d = b.pos - a.pos;
    let ox = a.half.x + b.half.x - d.x.abs();
    let oy = a.half.y + b.half.y - d.y.abs();
    if ox <= 0.0 || oy <= 0.0 {
        return None;
    }
    if ox < oy {
        Some((Vec2::new(d.x.signum(), 0.0), ox))
    } else {
        Some((Vec2::new(0.0, d.y.signum()), oy))
    }
}

/// Interseção de círculo vs círculo: retorna `(normal A->B, profundidade)`.
pub fn circle_overlap(pos_a: Vec2, r_a: f32, pos_b: Vec2, r_b: f32) -> Option<(Vec2, f32)> {
    let d = pos_b - pos_a;
    let dist = d.length();
    let sum = r_a + r_b;
    if dist >= sum {
        return None;
    }
    let n = if dist > 1e-6 { d * (1.0 / dist) } else { Vec2::new(0.0, 1.0) };
    Some((n, sum - dist))
}

/// Raycast 2D (slab test) contra um `Body` AABB; retorna distância `t >= 0`.
pub fn raycast_aabb2(origin: Vec2, dir: Vec2, body: &Body) -> Option<f32> {
    let (mut tmin, mut tmax) = (0.0f32, f32::INFINITY);
    for (o, d, lo, hi) in [
        (origin.x, dir.x, body.pos.x - body.half.x, body.pos.x + body.half.x),
        (origin.y, dir.y, body.pos.y - body.half.y, body.pos.y + body.half.y),
    ] {
        if d.abs() < 1e-12 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let (mut t0, mut t1) = ((lo - o) / d, (hi - o) / d);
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

pub struct PhysicsWorld2D {
    pub bodies: Vec<Body>,
    pub gravity: Vec2,
}
impl PhysicsWorld2D {
    pub fn new(gravity: Vec2) -> Self {
        Self { bodies: Vec::new(), gravity }
    }
    /// Retorna `(índice_do_corpo, t)` mais próximo atingido pelo raio 2D.
    pub fn raycast(&self, origin: Vec2, dir: Vec2) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (i, b) in self.bodies.iter().enumerate() {
            if let Some(t) = raycast_aabb2(origin, dir, b) {
                if best.map_or(true, |(_, bt)| t < bt) {
                    best = Some((i, t));
                }
            }
        }
        best
    }
    pub fn step(&mut self, dt: f32) {
        for b in self.bodies.iter_mut().filter(|b| b.inv_mass > 0.0) {
            b.vel += self.gravity * dt;
            b.pos += b.vel * dt;
        }
        let n = self.bodies.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let (a, b) = (self.bodies[i], self.bodies[j]);
                let inv = a.inv_mass + b.inv_mass;
                if inv == 0.0 {
                    continue;
                }
                let Some((nrm, depth)) = aabb_overlap(&a, &b) else { continue };
                let rel = b.vel - a.vel;
                let vn = rel.x * nrm.x + rel.y * nrm.y;
                let e = a.restitution.min(b.restitution);
                let j_imp = if vn < 0.0 { -(1.0 + e) * vn / inv } else { 0.0 };
                let corr = nrm * (depth / inv);
                let (ba, bb) = (&mut self.bodies[i], ());
                let _ = bb;
                ba.pos = ba.pos - corr * a.inv_mass;
                ba.vel = ba.vel - nrm * (j_imp * a.inv_mass);
                let bb = &mut self.bodies[j];
                bb.pos += corr * b.inv_mass;
                bb.vel += nrm * (j_imp * b.inv_mass);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn box_rests_on_floor() {
        let mut w = PhysicsWorld2D::new(Vec2::new(0.0, -10.0));
        w.bodies.push(Body { pos: Vec2::new(0.0, 0.0), vel: Vec2::ZERO, half: Vec2::new(5.0, 0.5), inv_mass: 0.0, restitution: 0.0 });
        w.bodies.push(Body { pos: Vec2::new(0.0, 3.0), vel: Vec2::ZERO, half: Vec2::new(0.5, 0.5), inv_mass: 1.0, restitution: 0.0 });
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        assert!(w.bodies[1].pos.y > 0.9 && w.bodies[1].pos.y < 1.2, "{:?}", w.bodies[1].pos);
    }
}

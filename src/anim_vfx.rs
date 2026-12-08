//! Animação Esquelética, Cinemática Inversa (FABRIK IK) e Partículas VFX (v6, pure std).
use crate::events::Pcg32;
use crate::math::{Color, Mat4, Vec3};
use crate::math3d::Transform3D;

// ---------- Skeleton & Animation Blending ----------

#[derive(Clone, Debug)]
pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    pub bind_local: Transform3D,
}

#[derive(Clone, Debug)]
pub struct Skeleton {
    pub bones: Vec<Bone>,
}

impl Skeleton {
    pub fn new(bones: Vec<Bone>) -> Self {
        Self { bones }
    }
    /// Calcula matrizes globais de cada osso em ordem hierárquica.
    pub fn compute_global_matrices(&self, local_pose: &[Transform3D]) -> Vec<Mat4> {
        let mut globals = vec![Mat4::IDENTITY; self.bones.len()];
        for (i, bone) in self.bones.iter().enumerate() {
            let local = local_pose.get(i).copied().unwrap_or(bone.bind_local).matrix();
            globals[i] = match bone.parent {
                Some(p) if p < i => globals[p].mul(local),
                _ => local,
            };
        }
        globals
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Keyframe {
    pub time: f32,
    pub transform: Transform3D,
}

#[derive(Clone, Debug)]
pub struct BoneTrack {
    pub bone_index: usize,
    pub keyframes: Vec<Keyframe>,
}

#[derive(Clone, Debug)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    pub tracks: Vec<BoneTrack>,
}

impl AnimationClip {
    pub fn sample(&self, skeleton: &Skeleton, time: f32, looped: bool) -> Vec<Transform3D> {
        let t = if self.duration <= 1e-6 {
            0.0
        } else if looped {
            time.rem_euclid(self.duration)
        } else {
            time.clamp(0.0, self.duration)
        };
        let mut pose: Vec<Transform3D> = skeleton.bones.iter().map(|b| b.bind_local).collect();
        for track in &self.tracks {
            if track.keyframes.is_empty() || track.bone_index >= pose.len() {
                continue;
            }
            pose[track.bone_index] = sample_track(&track.keyframes, t);
        }
        pose
    }
}

fn sample_track(keys: &[Keyframe], t: f32) -> Transform3D {
    if keys.len() == 1 || t <= keys[0].time {
        return keys[0].transform;
    }
    for w in keys.windows(2) {
        if t <= w[1].time {
            let span = (w[1].time - w[0].time).max(1e-6);
            let alpha = ((t - w[0].time) / span).clamp(0.0, 1.0);
            return blend_transform(w[0].transform, w[1].transform, alpha);
        }
    }
    keys.last().unwrap().transform
}

pub fn blend_transform(a: Transform3D, b: Transform3D, alpha: f32) -> Transform3D {
    let t = alpha.clamp(0.0, 1.0);
    Transform3D {
        position: a.position.lerp(b.position, t),
        rotation: a.rotation.slerp(b.rotation, t),
        scale: a.scale.lerp(b.scale, t),
    }
}

pub fn blend_poses(a: &[Transform3D], b: &[Transform3D], alpha: f32) -> Vec<Transform3D> {
    a.iter()
        .zip(b.iter())
        .map(|(&ta, &tb)| blend_transform(ta, tb, alpha))
        .collect()
}

/// Solver FABRIK (Forward And Backward Reaching Inverse Kinematics) em 3D.
pub fn solve_fabrik(joints: &mut [Vec3], target: Vec3, iterations: u32, tolerance: f32) {
    let n = joints.len();
    if n < 2 {
        return;
    }
    let lengths: Vec<f32> = joints.windows(2).map(|w| (w[1] - w[0]).length()).collect();
    let total: f32 = lengths.iter().sum();
    let root = joints[0];
    if (target - root).length() >= total {
        let dir = (target - root).normalized();
        for i in 1..n {
            joints[i] = joints[i - 1] + dir * lengths[i - 1];
        }
        return;
    }
    for _ in 0..iterations {
        if (joints[n - 1] - target).length() <= tolerance {
            break;
        }
        // Passada reversa (da ponta à raiz)
        joints[n - 1] = target;
        for i in (0..n - 1).rev() {
            let dir = (joints[i] - joints[i + 1]).normalized();
            joints[i] = joints[i + 1] + dir * lengths[i];
        }
        // Passada direta (da raiz à ponta)
        joints[0] = root;
        for i in 0..n - 1 {
            let dir = (joints[i + 1] - joints[i]).normalized();
            joints[i + 1] = joints[i] + dir * lengths[i];
        }
    }
}

// ---------- Sistema de Partículas Determinístico ----------

#[derive(Clone, Copy, Debug)]
pub struct Particle {
    pub pos: Vec3,
    pub vel: Vec3,
    pub age: f32,
    pub lifetime: f32,
    pub size: f32,
    pub color: Color,
}

#[derive(Clone, Copy, Debug)]
pub struct EmitterConfig {
    pub origin: Vec3,
    pub rate: f32,
    pub lifetime: f32,
    pub min_vel: Vec3,
    pub max_vel: Vec3,
    pub gravity: Vec3,
    pub start_color: Color,
    pub end_color: Color,
    pub max_particles: usize,
}

pub struct ParticleSystem {
    pub config: EmitterConfig,
    pub particles: Vec<Particle>,
    spawn_acc: f32,
    rng: Pcg32,
}

impl ParticleSystem {
    pub fn new(config: EmitterConfig, seed: u64) -> Self {
        Self {
            particles: Vec::with_capacity(config.max_particles),
            config,
            spawn_acc: 0.0,
            rng: Pcg32::new(seed, 9),
        }
    }
    pub fn update(&mut self, dt: f32) {
        let dt = dt.max(0.0);
        self.spawn_acc += self.config.rate * dt;
        while self.spawn_acc >= 1.0 && self.particles.len() < self.config.max_particles {
            self.spawn_acc -= 1.0;
            let vel = Vec3::new(
                self.rng.range_f32(self.config.min_vel.x, self.config.max_vel.x),
                self.rng.range_f32(self.config.min_vel.y, self.config.max_vel.y),
                self.rng.range_f32(self.config.min_vel.z, self.config.max_vel.z),
            );
            self.particles.push(Particle {
                pos: self.config.origin,
                vel,
                age: 0.0,
                lifetime: self.config.lifetime.max(1e-3),
                size: 1.0,
                color: self.config.start_color,
            });
        }
        let g = self.config.gravity;
        let sc = self.config.start_color;
        let ec = self.config.end_color;
        for p in &mut self.particles {
            p.age += dt;
            p.vel = p.vel + g * dt;
            p.pos = p.pos + p.vel * dt;
            let t = (p.age / p.lifetime).clamp(0.0, 1.0);
            p.color = Color::rgba(
                (sc.r as f32 + (ec.r as f32 - sc.r as f32) * t) as u8,
                (sc.g as f32 + (ec.g as f32 - sc.g as f32) * t) as u8,
                (sc.b as f32 + (ec.b as f32 - sc.b as f32) * t) as u8,
                (sc.a as f32 + (ec.a as f32 - sc.a as f32) * t) as u8,
            );
        }
        self.particles.retain(|p| p.age < p.lifetime);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math3d::Quat;

    #[test]
    fn fabrik_reaches_target() {
        let mut arm = [Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 2.0, 0.0)];
        let target = Vec3::new(1.2, 1.0, 0.0);
        solve_fabrik(&mut arm, target, 16, 1e-3);
        assert!((arm[2] - target).length() < 0.02);
    }

    #[test]
    fn clip_samples_and_particles_spawn_expire() {
        let skel = Skeleton::new(vec![
            Bone { name: "root".into(), parent: None, bind_local: Transform3D::default() },
            Bone { name: "tip".into(), parent: Some(0), bind_local: Transform3D::default() },
        ]);
        let clip = AnimationClip {
            name: "move".into(),
            duration: 1.0,
            tracks: vec![BoneTrack {
                bone_index: 1,
                keyframes: vec![
                    Keyframe { time: 0.0, transform: Transform3D::default() },
                    Keyframe {
                        time: 1.0,
                        transform: Transform3D {
                            position: Vec3::new(0.0, 2.0, 0.0),
                            rotation: Quat::IDENTITY,
                            scale: Vec3::ONE,
                        },
                    },
                ],
            }],
        };
        let pose = clip.sample(&skel, 0.5, false);
        assert!((pose[1].position.y - 1.0).abs() < 1e-4);
        assert_eq!(skel.compute_global_matrices(&pose).len(), 2);

        let mut ps = ParticleSystem::new(
            EmitterConfig {
                origin: Vec3::ZERO,
                rate: 20.0,
                lifetime: 0.5,
                min_vel: Vec3::new(-1.0, 1.0, -1.0),
                max_vel: Vec3::new(1.0, 2.0, 1.0),
                gravity: Vec3::new(0.0, -9.8, 0.0),
                start_color: Color::WHITE,
                end_color: Color::rgba(255, 0, 0, 0),
                max_particles: 64,
            },
            42,
        );
        ps.update(0.25);
        assert_eq!(ps.particles.len(), 5);
    }
}

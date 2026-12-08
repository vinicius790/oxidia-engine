use crate::camera::Camera2D;
use crate::ecs::World;
use crate::frustum::Aabb2;
use crate::input::{InputState, Key};
use crate::jobs::JobPool;
use crate::math::{Color, Mat4, Vec2, Vec3};
use crate::rhi::{DrawMesh, DrawSprite, MeshVertex, RhiDevice, SoftRhi};
use crate::scene::{Player, Sprite, Transform2D, Velocity};
use crate::sprite2d::{CameraShake, SpriteBatch};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct DemoConfig {
    pub width: u32,
    pub height: u32,
    pub world_half_height: f32,
    pub player_speed: f32,
}
impl Default for DemoConfig {
    fn default() -> Self {
        Self {
            width: 640,
            height: 360,
            world_half_height: 5.0,
            player_speed: 4.0,
        }
    }
}

pub struct DemoScene {
    pub world: World,
    pub camera: Camera2D,
    pub shake: CameraShake,
    pub input: InputState,
    pub config: DemoConfig,
    pub tick: u64,
    player: crate::ecs::Entity,
    checker: crate::rhi::TextureId,
    orbit_phase: f32,
}

impl DemoScene {
    pub fn new(config: DemoConfig) -> (Self, SoftRhi) {
        let aspect = config.width as f32 / config.height as f32;
        let mut rhi = SoftRhi::new(config.width, config.height);
        let checker = make_checker(&mut rhi);
        let mut world = World::new();

        let player = world.spawn();
        world.insert(
            player,
            Transform2D {
                position: Vec2::new(0.0, -2.0),
                ..Default::default()
            },
        );
        world.insert(player, Velocity::default());
        world.insert(
            player,
            Sprite {
                half_extents: Vec2::new(0.4, 0.4),
                color: Color::YELLOW,
                texture: Some(checker),
            },
        );
        world.insert(
            player,
            Player {
                speed: config.player_speed,
            },
        );

        let ground = world.spawn();
        world.insert(
            ground,
            Transform2D {
                position: Vec2::new(0.0, -3.5),
                ..Default::default()
            },
        );
        world.insert(
            ground,
            Sprite {
                half_extents: Vec2::new(8.0, 0.35),
                color: Color::rgb(40, 120, 60),
                texture: None,
            },
        );

        for i in 0..3 {
            let e = world.spawn();
            let angle = (i as f32) * std::f32::consts::TAU / 3.0;
            world.insert(
                e,
                Transform2D {
                    position: Vec2::new(angle.cos() * 2.0, angle.sin() * 2.0 + 1.0),
                    ..Default::default()
                },
            );
            world.insert(
                e,
                Velocity {
                    linear: Vec2::ZERO,
                    angular: 1.5,
                },
            );
            let color = [Color::RED, Color::CYAN, Color::MAGENTA][i];
            world.insert(
                e,
                Sprite {
                    half_extents: Vec2::new(0.3, 0.3),
                    color,
                    texture: None,
                },
            );
        }

        (
            Self {
                world,
                camera: Camera2D::new(aspect, config.world_half_height),
                shake: CameraShake::new(101, 0.25, 2.5),
                input: InputState::new(),
                config,
                tick: 0,
                player,
                checker,
                orbit_phase: 0.0,
            },
            rhi,
        )
    }

    pub fn player_entity(&self) -> crate::ecs::Entity {
        self.player
    }

    pub fn fixed_update(&mut self, dt: f32) {
        self.tick += 1;
        self.orbit_phase += dt;
        let speed = self
            .world
            .get::<Player>(self.player)
            .map(|p| p.speed)
            .unwrap_or(4.0);
        let axis = Vec2::new(self.input.axis_horizontal(), self.input.axis_vertical());
        let linear = axis.normalized() * speed;
        if let Some(vel) = self.world.get_mut::<Velocity>(self.player) {
            vel.linear = linear;
        }
        let player_vel = self
            .world
            .get::<Velocity>(self.player)
            .map(|v| v.linear)
            .unwrap_or(Vec2::ZERO);
        if let Some(tf) = self.world.get_mut::<Transform2D>(self.player) {
            tf.position += player_vel * dt;
            tf.position.x = tf.position.x.clamp(-7.0, 7.0);
            tf.position.y = tf.position.y.clamp(-3.0, 4.0);
        }
        if self.input.just_pressed(Key::Space) {
            if let Some(tf) = self.world.get_mut::<Transform2D>(self.player) {
                tf.position.y += 1.2;
            }
            self.shake.add_trauma(0.35);
        }
        let satellites: Vec<_> = self
            .world
            .query2_cloned::<Transform2D, Velocity>()
            .into_iter()
            .filter(|(e, _, v)| *e != self.player && v.angular.abs() > 1e-6)
            .collect();
        for (i, (e, _, vel)) in satellites.iter().enumerate() {
            let base = (i as f32) * std::f32::consts::TAU / 3.0;
            let angle = base + self.orbit_phase * vel.angular;
            if let Some(tf) = self.world.get_mut::<Transform2D>(*e) {
                tf.position = Vec2::new(angle.cos() * 2.2, angle.sin() * 1.4 + 1.0);
                tf.rotation += vel.angular * dt;
            }
        }
        let player_pos = self
            .world
            .get::<Transform2D>(self.player)
            .map(|t| t.position)
            .unwrap_or(Vec2::ZERO);
        let cam = self.camera.position;
        let shake_off = self.shake.update(dt);
        self.camera.position = cam + (player_pos - cam) * (1.0 - (-4.0 * dt).exp()) + shake_off * 0.1;
    }

    pub fn tick_n(&mut self, n: u32, dt: f32) {
        for _ in 0..n {
            self.fixed_update(dt);
            self.input.begin_frame();
        }
    }

    pub fn render<R: RhiDevice>(&self, rhi: &mut R) {
        let _ = self.render_with_stats(rhi);
    }

    /// Renderiza a cena usando frustum culling (`OrthoFrustum`) e `SpriteBatch` por camadas;
    /// retorna `(sprites_desenhados, sprites_descartados)`.
    pub fn render_with_stats<R: RhiDevice>(&self, rhi: &mut R) -> (usize, usize) {
        rhi.begin_frame();
        rhi.clear(Color::CORNFLOWER);
        rhi.set_view_proj(self.camera.view_proj());
        let frustum = self.camera.frustum();
        let mut batch = SpriteBatch::new();
        let mut culled = 0usize;
        for (e, tf, sprite) in self.world.query2::<Transform2D, Sprite>() {
            let he = Vec2::new(
                sprite.half_extents.x * tf.scale.x,
                sprite.half_extents.y * tf.scale.y,
            );
            let r = he.x.max(he.y) * 1.42;
            let bounds = Aabb2::new(
                Vec2::new(tf.position.x - r, tf.position.y - r),
                Vec2::new(tf.position.x + r, tf.position.y + r),
            );
            if !frustum.visible(bounds) {
                culled += 1;
                continue;
            }
            let layer = if e == self.player { 10 } else if sprite.texture.is_some() { 5 } else { 0 };
            batch.push(
                layer,
                DrawSprite {
                    center: tf.position,
                    half_extents: he,
                    color: sprite.color,
                    texture: sprite.texture,
                    rotation: tf.rotation,
                },
            );
        }
        let drawn = batch.flush(rhi);
        rhi.draw_mesh(&DrawMesh {
            vertices: vec![
                MeshVertex {
                    position: Vec3::new(-1.0, 3.2, 0.0),
                    color: Color::rgb(255, 180, 60),
                },
                MeshVertex {
                    position: Vec3::new(1.0, 3.2, 0.0),
                    color: Color::rgb(255, 100, 60),
                },
                MeshVertex {
                    position: Vec3::new(0.0, 4.5, 0.0),
                    color: Color::rgb(255, 220, 100),
                },
            ],
            indices: vec![0, 1, 2],
            transform: Mat4::IDENTITY,
        });
        rhi.end_frame();
        let _ = self.checker;
        (drawn, culled)
    }

    pub fn dump_png<R: RhiDevice>(&self, rhi: &R, path: &Path) -> std::io::Result<()> {
        rhi.dump_png(path)
    }

    pub fn parallel_spin_mark(&self, pool: &JobPool) -> u32 {
        let count = self.world.component_count::<Sprite>() as u32;
        if count == 0 {
            return 0;
        }
        let counter = Arc::new(AtomicU32::new(0));
        let c2 = Arc::clone(&counter);
        let n = count as usize;
        pool.parallel_chunks(n, pool.worker_count().max(1), move |start, end| {
            for _ in start..end {
                c2.fetch_add(1, Ordering::Relaxed);
            }
        });
        counter.load(Ordering::Relaxed)
    }
}

fn make_checker(rhi: &mut SoftRhi) -> crate::rhi::TextureId {
    const W: u32 = 8;
    const H: u32 = 8;
    let mut rgba = vec![0u8; (W * H * 4) as usize];
    for y in 0..H {
        for x in 0..W {
            let on = ((x / 2) + (y / 2)) % 2 == 0;
            let i = ((y * W + x) * 4) as usize;
            let v = if on { 255 } else { 40 };
            rgba[i] = v;
            rgba[i + 1] = v;
            rgba[i + 2] = v;
            rgba[i + 3] = 255;
        }
    }
    rhi.create_texture(W, H, &rgba).expect("checker")
}

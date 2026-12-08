use oxidia_engine::{
    Color, DemoConfig, DemoScene, DrawMesh, DrawSprite, JobPool, Key, Mat4, MeshVertex, RhiDevice,
    SoftRhi, Transform2D, Vec2, Vec3,
};

#[test]
fn scene_ticks_move_player() {
    let (mut scene, _) = DemoScene::new(DemoConfig::default());
    let start = scene
        .world
        .get::<Transform2D>(scene.player_entity())
        .unwrap()
        .position;
    scene.input.set_key(Key::Right, true);
    scene.tick_n(60, 1.0 / 60.0);
    let end = scene
        .world
        .get::<Transform2D>(scene.player_entity())
        .unwrap()
        .position;
    assert!(end.x > start.x + 0.5, "{start:?} -> {end:?}");
}

#[test]
fn scene_alive_entities_stable() {
    let (mut scene, _) = DemoScene::new(DemoConfig::default());
    let before = scene.world.alive_count();
    scene.tick_n(30, 1.0 / 60.0);
    assert_eq!(scene.world.alive_count(), before);
    assert!(before >= 5);
}

#[test]
fn render_not_just_clear() {
    let (scene, mut rhi) = DemoScene::new(DemoConfig {
        width: 128,
        height: 72,
        ..Default::default()
    });
    scene.render(&mut rhi);
    let fb = rhi.framebuffer();
    let clear = Color::CORNFLOWER;
    let mut different = 0u32;
    for y in 0..fb.height {
        for x in 0..fb.width {
            if fb.get_pixel(x, y) != clear {
                different += 1;
            }
        }
    }
    assert!(different > 50, "only {different} non-clear");
}

#[test]
fn render_deterministic_hash() {
    let cfg = DemoConfig {
        width: 96,
        height: 54,
        ..Default::default()
    };
    let (mut s1, mut r1) = DemoScene::new(cfg.clone());
    let (mut s2, mut r2) = DemoScene::new(cfg);
    s1.tick_n(15, 1.0 / 60.0);
    s2.tick_n(15, 1.0 / 60.0);
    s1.render(&mut r1);
    s2.render(&mut r2);
    assert_eq!(r1.framebuffer().fnv1a64(), r2.framebuffer().fnv1a64());
}

#[test]
fn dump_png_writes_file() {
    let path = std::env::temp_dir().join("oxidia_engine_scene_test.png");
    let (scene, mut rhi) = DemoScene::new(DemoConfig {
        width: 64,
        height: 36,
        ..Default::default()
    });
    scene.render(&mut rhi);
    scene.dump_png(&rhi, &path).unwrap();
    assert!(std::fs::metadata(&path).unwrap().len() > 32);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn soft_rhi_sprite_and_mesh() {
    let mut rhi = SoftRhi::new(32, 32);
    rhi.begin_frame();
    rhi.clear(Color::BLACK);
    rhi.set_view_proj(Mat4::ortho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0));
    rhi.draw_sprite(&DrawSprite {
        center: Vec2::ZERO,
        half_extents: Vec2::new(0.5, 0.5),
        color: Color::RED,
        texture: None,
        rotation: 0.0,
    });
    rhi.draw_mesh(&DrawMesh {
        vertices: vec![
            MeshVertex {
                position: Vec3::new(-0.2, -0.2, 0.0),
                color: Color::GREEN,
            },
            MeshVertex {
                position: Vec3::new(0.2, -0.2, 0.0),
                color: Color::GREEN,
            },
            MeshVertex {
                position: Vec3::new(0.0, 0.3, 0.0),
                color: Color::GREEN,
            },
        ],
        indices: vec![0, 1, 2],
        transform: Mat4::IDENTITY,
    });
    rhi.end_frame();
    assert_ne!(rhi.framebuffer().get_pixel(16, 16), Color::BLACK);
}

#[test]
fn parallel_spin_matches_sprite_count() {
    let (scene, _) = DemoScene::new(DemoConfig::default());
    let pool = JobPool::new(4);
    assert_eq!(
        scene.parallel_spin_mark(&pool),
        scene.world.component_count::<oxidia_engine::Sprite>() as u32
    );
}

#[test]
fn space_jumps_player() {
    let (mut scene, _) = DemoScene::new(DemoConfig::default());
    let y0 = scene
        .world
        .get::<Transform2D>(scene.player_entity())
        .unwrap()
        .position
        .y;
    scene.input.begin_frame();
    scene.input.set_key(Key::Space, true);
    scene.fixed_update(1.0 / 60.0);
    let y1 = scene
        .world
        .get::<Transform2D>(scene.player_entity())
        .unwrap()
        .position
        .y;
    assert!(y1 > y0 + 1.0);
}

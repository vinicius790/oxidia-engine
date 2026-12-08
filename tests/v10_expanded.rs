//! Suíte expandida v10.0.0: valida todas as integrações profundas e melhorias
//! em Math/Camera/Input/ECS/ArchetypeWorld/PNG-DEFLATE/PSNR/SoftRhi/PBR-3D/
//! RayTrace-HDR/SpatialHash3D/Physics2D/Audio-WAV/Nav8Dir/UI-Text/Script-While/
//! ReliableChannel/Editor-Inspector/DemoScene-Culling.

use oxidia_engine::archetype::ArchetypeTable;
use oxidia_engine::assets::StaticMesh;
use oxidia_engine::audio_dsp::{decode_wav_mono, encode_wav_mono, AdsrEnvelope, AudioBus, BiquadFilter, Oscillator, Waveform};
use oxidia_engine::editor::{inspect_world, pick_aabb, ShaderGraph, ShaderOp};
use oxidia_engine::navigation::NavGrid;
use oxidia_engine::net::{filter_relevant_entities, ReliableChannel};
use oxidia_engine::nextgen::RayScene;
use oxidia_engine::pbr3d::{render_pbr_scene, Camera3D, Light, PbrInstance, PbrMaterial, ToneMapper};
use oxidia_engine::physics2d::{circle_overlap, Body, PhysicsWorld2D};
use oxidia_engine::rhi::Viewport;
use oxidia_engine::scripting::{compile_mini_script, ScriptValue, ScriptVm};
use oxidia_engine::spatial3d::SpatialHash3D;
use oxidia_engine::ui::draw_text_px;
use oxidia_engine::{
    decode_rgba_png, encode_rgba_png, Aabb3, ArchetypeWorld, Camera2D, Color, DemoConfig,
    DemoScene, Entity, Framebuffer, InputState, Mat3, Mat4, MouseButton, Ray, RhiDevice, SoftRhi,
    SparseSet, Sphere, Vec2, Vec3, World,
};

#[test]
fn math_camera_mouse_ecs_query3_and_archetype_world() {
    assert!((Vec2::new(1.0, 0.0).dot(Vec2::new(0.0, 1.0))).abs() < 1e-6);
    assert_eq!(Vec2::new(1.0, 0.0).perp(), Vec2::new(0.0, 1.0));
    let hsv = Color::from_hsv(120.0, 1.0, 1.0);
    assert_eq!((hsv.r, hsv.g, hsv.b), (0, 255, 0));

    let m = Mat4::translation(Vec3::new(1.0, 2.0, 3.0)).mul(Mat4::rotation_z(0.5));
    let inv = m.inverse().unwrap();
    let p = Vec3::new(4.0, -1.0, 2.0);
    assert!(inv.transform_point(m.transform_point(p)).distance(p) < 1e-4);
    assert_eq!(Mat3::IDENTITY.mul_vec3(p), p);
    assert!(Sphere::new(Vec3::ZERO, 1.0).intersects_sphere(&Sphere::new(Vec3::new(1.5, 0.0, 0.0), 1.0)));

    let mut cam = Camera2D::new(16.0 / 9.0, 5.0);
    cam.position = Vec2::new(2.0, -1.0);
    let vp = Vec2::new(640.0, 360.0);
    let screen = cam.world_to_screen(Vec2::new(3.0, 1.0), vp);
    let back = cam.screen_to_world(screen, vp);
    assert!(back.distance(Vec2::new(3.0, 1.0)) < 1e-3);

    let mut inp = InputState::new();
    inp.set_mouse_pos(Vec2::new(10.0, 20.0));
    inp.set_mouse_button(MouseButton::Left, true);
    assert!(inp.just_pressed_mouse(MouseButton::Left));
    assert_eq!(inp.mouse_delta(), Vec2::new(10.0, 20.0));
    inp.add_scroll(2.0);
    assert_eq!(inp.scroll_delta(), 2.0);
    inp.begin_frame();
    assert!(!inp.just_pressed_mouse(MouseButton::Left) && inp.is_mouse_down(MouseButton::Left));

    // SparseSet limpeza de geração obsoleta sem vazar entrada órfã
    let mut ss = SparseSet::<i32>::new();
    ss.insert(Entity::new(0, 0), 10);
    ss.insert(Entity::new(0, 1), 20);
    assert_eq!(ss.len(), 1);
    assert_eq!(ss.get(Entity::new(0, 1)), Some(&20));

    let mut w = World::new();
    let e = w.spawn();
    w.insert(e, 1u32);
    w.insert(e, 2i32);
    w.insert(e, 3.0f32);
    assert_eq!(w.query3::<u32, i32, f32>().len(), 1);
    assert_eq!(w.entity_component_count(e), 3);

    let mut aw = ArchetypeWorld::new();
    let mut tbl = ArchetypeTable::new();
    tbl.register_column::<u32>();
    let aid = aw.ensure_archetype(tbl);
    let row = aw.table_mut(aid).unwrap().push_entity(e);
    aw.table_mut(aid).unwrap().push_value(77u32);
    aw.record_entity(e, aid, row);
    assert_eq!(aw.entity_count(), 1);
    assert!(aw.remove_entity(e));
    assert_eq!(aw.entity_count(), 0);
}

#[test]
fn rhi_deflate_png_psnr_downsample_and_debug_draw() {
    let mut rhi = SoftRhi::new(32, 32);
    rhi.set_viewport(Viewport { x: 0, y: 0, width: 32, height: 32 });
    rhi.clear(Color::rgb(20, 40, 80));
    rhi.draw_rect_outline_px(2, 2, 12, 12, Color::YELLOW);
    rhi.draw_circle_px(20, 20, 5, Color::CYAN);
    rhi.draw_line_world(Vec3::new(-0.5, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0), Color::WHITE);

    let png = encode_rgba_png(32, 32, &rhi.framebuffer().color).unwrap();
    assert!(png.len() < rhi.framebuffer().color.len());
    let (w, h, rgba) = decode_rgba_png(&png).unwrap();
    assert_eq!((w, h), (32, 32));
    assert_eq!(rgba, rhi.framebuffer().color);

    let fb2 = rhi.framebuffer().clone();
    assert_eq!(rhi.framebuffer().diff_pixels(&fb2), 0);
    assert!(rhi.framebuffer().psnr(&fb2).is_infinite());
    assert_eq!(rhi.framebuffer().downsample_2x().width, 16);
}

#[test]
fn real_3d_pbr_render_raytracer_hdr_primitives_and_spatial_hash() {
    let cube = StaticMesh::cube(0.8);
    let sphere = StaticMesh::uv_sphere(0.7, 6, 10);
    let floor = StaticMesh::plane(6.0);
    assert_eq!(cube.indices.len(), 36);
    assert!(!sphere.indices.is_empty());

    let cam = Camera3D::new(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO, 1.5);
    let sun = Vec3::new(0.3, -1.0, -0.4);
    let lights = [
        Light::Directional { dir: sun, color: Vec3::ONE, intensity: 3.0 },
        Light::Point { pos: Vec3::new(-2.0, 2.0, 2.0), color: Vec3::new(1.0, 0.8, 0.5), intensity: 6.0, radius: 10.0 },
    ];
    let hdr = render_pbr_scene(
        32,
        24,
        &cam,
        &[
            PbrInstance { mesh: &floor, model: Mat4::translation(Vec3::new(0.0, -1.0, 0.0)), material: PbrMaterial::default() },
            PbrInstance { mesh: &sphere, model: Mat4::IDENTITY, material: PbrMaterial { albedo: Vec3::new(0.8, 0.1, 0.1), metallic: 0.4, roughness: 0.3, ..Default::default() } },
        ],
        &lights,
        -sun,
    );
    let fb = hdr.resolve(1.0, ToneMapper::AcesFilmic);
    assert_ne!(fb.get_pixel(16, 12), fb.get_pixel(0, 0));

    let rt = RayScene::new(vec![[Vec3::new(-1.0, -1.0, 0.0), Vec3::new(1.0, -1.0, 0.0), Vec3::new(0.0, 1.0, 0.0)]]);
    let rtfb = rt
        .render_hdr(16, 16, &cam, &[PbrMaterial::default()], &lights, -sun, 42)
        .resolve(1.0, ToneMapper::AgX);
    assert!(rtfb.fnv1a64() != 0);

    let mut sh = SpatialHash3D::new(2.0);
    sh.insert(10, &Aabb3::new(Vec3::ZERO, Vec3::ONE));
    sh.insert(20, &Aabb3::new(Vec3::new(10.0, 0.0, 0.0), Vec3::new(11.0, 1.0, 1.0)));
    assert_eq!(sh.query(&Aabb3::new(Vec3::new(-0.5, -0.5, -0.5), Vec3::new(0.5, 0.5, 0.5))), vec![10]);
}

#[test]
fn physics2d_audio_wav_nav8dir_ui_text_script_while_net_editor_and_demo_cull() {
    assert!(circle_overlap(Vec2::ZERO, 1.0, Vec2::new(1.2, 0.0), 0.5).is_some());
    let mut pw2 = PhysicsWorld2D::new(Vec2::ZERO);
    pw2.bodies.push(Body { pos: Vec2::new(5.0, 0.0), vel: Vec2::ZERO, half: Vec2::ONE, inv_mass: 0.0, restitution: 0.0 });
    let (idx, t) = pw2.raycast(Vec2::ZERO, Vec2::new(1.0, 0.0)).unwrap();
    assert_eq!(idx, 0);
    assert!((t - 4.0).abs() < 1e-4);

    let mut bus = AudioBus::new(16000);
    bus.add_node(Oscillator::new(Waveform::Saw, 220.0, 0.8));
    bus.add_node(BiquadFilter::highpass(100.0, 0.707, 16000));
    bus.add_node(AdsrEnvelope::new(0.01, 0.02, 0.6, 0.02, 0.02));
    let pcm = bus.render(256);
    let wav = encode_wav_mono(16000, &pcm);
    let (sr, dec) = decode_wav_mono(&wav).unwrap();
    assert_eq!((sr, dec.len()), (16000, 256));

    let mut g = NavGrid::new(4, 4).unwrap();
    g.set_cost((1, 0), 0).unwrap();
    g.set_cost((0, 1), 0).unwrap();
    // Com quinas (1,0) e (0,1) bloqueadas, path_8dir não corta diagonalmente para (1,1)!
    assert!(g.path_8dir((0, 0), (3, 3)).is_none());
    g.set_cost((1, 0), 1).unwrap();
    let p8 = g.path_8dir((0, 0), (3, 3)).unwrap();
    assert!(p8.len() < 7);

    let mut fb = Framebuffer::new(64, 16);
    assert!(draw_text_px(&mut fb, 2, 2, "OWN 10.0", 1, Color::WHITE) > 20);

    let script = "\
set total = 0
set i = 1
while i <= 5
if i != 3
set total = total + i
else
set total = total + 10
endif
set i = i + 1
endwhile
return total
";
    let code = compile_mini_script(script).unwrap();
    let mut vm = ScriptVm::new();
    // 1 + 2 + 10 + 4 + 5 = 22
    assert_eq!(vm.run(&code, 500), Ok(ScriptValue::Num(22.0)));

    let mut ch_a = ReliableChannel::new();
    let mut ch_b = ReliableChannel::new();
    let p0 = ch_a.next_packet(0, b"hi".to_vec());
    assert_eq!(ch_a.unacked_count(), 1);
    ch_b.on_receive(&p0);
    let reply = ch_b.next_packet(1, b"ok".to_vec());
    ch_a.on_receive(&reply);
    assert_eq!(ch_a.unacked_count(), 0);
    assert_eq!(filter_relevant_entities(Vec3::ZERO, 5.0, &[(1, Vec3::new(3.0, 0.0, 0.0)), (2, Vec3::new(20.0, 0.0, 0.0))]), vec![1]);

    let mut sg = ShaderGraph::new();
    let uv = sg.add_node(ShaderOp::Uv);
    let c = sg.add_node(ShaderOp::ConstVec3([0.5, 0.5, 0.5]));
    let m = sg.add_node(ShaderOp::Mul(uv, c));
    sg.add_node(ShaderOp::OutputColor(m));
    let rgb = sg.eval_cpu(0.8, 0.4).unwrap();
    assert!((rgb[0] - 0.4).abs() < 1e-5 && (rgb[1] - 0.2).abs() < 1e-5);
    assert_eq!(pick_aabb(&Ray { origin: Vec3::ZERO, dir: Vec3::Z }, &[Aabb3::new(Vec3::new(-1.0, -1.0, 3.0), Vec3::new(1.0, 1.0, 5.0))]).unwrap().0, 0);

    let (scene, mut rhi) = DemoScene::new(DemoConfig::default());
    let (drawn, culled) = scene.render_with_stats(&mut rhi);
    assert!(drawn >= 5 && culled == 0);
    assert!(inspect_world(&scene.world).len() >= 5);
}

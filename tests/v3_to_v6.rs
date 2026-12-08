//! Testes de integração cobrindo evoluções v1–v6:
//! ECS (Commands, Observers, Relations, ChangeTicks, Schedule DAG), TaskGraph,
//! RenderGraph, Spatial3D, PAK, PBR 3D/Shadows/HDR/VisBuffer, Assets/VFS/OBJ,
//! Voxels/Noise, Physics3D, Skeleton/FABRIK/Particles e Audio DSP.

use oxidia_engine::anim_vfx::{solve_fabrik, AnimationClip, Bone, BoneTrack, EmitterConfig, Keyframe, ParticleSystem, Skeleton};
use oxidia_engine::assets::{deserialize_scene, optimize_vertex_fetch, parse_obj, serialize_scene, AssetStore, LoadState, ReflectValue, SceneRecord, Vfs};
use oxidia_engine::audio_dsp::{spatialize_stereo, AudioBus, BiquadFilter, DelayLine, Oscillator, Waveform};
use oxidia_engine::pak::{Pak, PakBuilder};
use oxidia_engine::pbr3d::{procedural_sky, shade_pbr, Camera3D, CommandEncoder, HdrFramebuffer, Light, PbrMaterial, RhiCommand, ShadowMap, ToneMapper, VisibilityBuffer};
use oxidia_engine::physics3d::{CharacterController3D, Collider3D, DistanceJoint3D, PhysicsWorld3D, RigidBody3D};
use oxidia_engine::render_graph::RenderGraph;
use oxidia_engine::spatial3d::Bvh;
use oxidia_engine::worldgen::{Heightmap, Noise, VoxelChunk};
use oxidia_engine::{Aabb3, Color, CommandBuffer, JobPool, Mat4, ObserverEvent, Quat, Ray, Schedule, TaskGraph, Transform3D, Vec3, World};
use std::any::TypeId;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
struct Tag;
#[derive(Clone, Copy, Debug)]
struct ChildOf;

#[test]
fn ecs_commands_observers_relations_ticks_and_schedule() {
    let mut w = World::new();
    let added = Arc::new(AtomicUsize::new(0));
    let a2 = Arc::clone(&added);
    w.observe::<u32, _>(ObserverEvent::OnAdd, move |_| {
        a2.fetch_add(1, Ordering::SeqCst);
    });

    let p = w.spawn();
    let c = w.spawn();
    let mut cmd = CommandBuffer::new();
    cmd.insert(p, 10u32);
    cmd.insert(c, 20u32);
    cmd.apply(&mut w);
    assert_eq!(added.load(Ordering::SeqCst), 2);

    w.relations_mut().add::<ChildOf>(c, p);
    assert_eq!(w.relations().targets::<ChildOf>(c), &[p]);
    assert_eq!(w.relations().sources::<ChildOf>(p), &[c]);

    let t0 = w.tick();
    assert!(w.changed_since::<u32>(p, t0));
    w.advance_tick();
    assert!(!w.changed_since::<u32>(p, w.tick()));

    let mut sched = Schedule::new();
    sched.add_system("inc", &[], &[TypeId::of::<u32>()], &[], |world| {
        world.for_each_mut::<u32>(|_, v| *v += 1);
    });
    sched.add_system("read", &[TypeId::of::<u32>()], &[TypeId::of::<Tag>()], &["inc"], |world| {
        let sum: u32 = world.query::<u32>().into_iter().map(|(_, &v)| v).sum();
        world.insert_resource(sum);
    });
    assert_eq!(sched.run(&mut w).unwrap(), 2);
    assert_eq!(w.resource::<u32>(), Some(&32));
}

#[test]
fn task_graph_runs_in_dependency_order() {
    let pool = JobPool::new(4);
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut tg = TaskGraph::new();
    let l1 = Arc::clone(&log);
    let a = tg.add_task(move || l1.lock().unwrap().push(1));
    let l2 = Arc::clone(&log);
    let b = tg.add_task(move || l2.lock().unwrap().push(2));
    tg.add_dependency(a, b);
    assert_eq!(tg.execute(&pool).unwrap(), 2);
    assert_eq!(*log.lock().unwrap(), vec![1, 2]);
}

#[test]
fn render_graph_pbr_shadows_visbuffer_and_hdr() {
    let mut rg = RenderGraph::new();
    let d = rg.add_resource("depth", 64);
    let c = rg.add_resource("color", 128);
    rg.add_pass("zpre", &[], &[d], false);
    rg.add_pass("shade", &[d], &[c], false);
    rg.add_pass("present", &[c], &[], true);
    let compiled = rg.compile();
    assert_eq!(compiled.order.len(), 3);

    let cam = Camera3D::new(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO, 16.0 / 9.0);
    assert!(cam.frustum().contains_point(Vec3::ZERO));

    let mut enc = CommandEncoder::new();
    enc.push(RhiCommand::BeginPass { label: "main".into(), clear_color: Some([0.0; 4]) });
    enc.push(RhiCommand::DrawIndexed { index_count: 3, instance_count: 1 });
    enc.push(RhiCommand::EndPass);
    assert_eq!(enc.commands().len(), 3);

    let mut sm = ShadowMap::new(16, 16, Mat4::ortho(-5.0, 5.0, -5.0, 5.0, -5.0, 5.0));
    sm.clear();
    assert!(sm.sample_pcf(Vec3::ZERO, 0.01) > 0.5);

    let sky = procedural_sky(Vec3::Y, Vec3::Y);
    assert!(sky.x > 0.0 && sky.z > 0.0);
    let pbr = shade_pbr(
        Vec3::ZERO,
        Vec3::Y,
        Vec3::new(0.0, 2.0, 2.0),
        &PbrMaterial::default(),
        &[Light::Point { pos: Vec3::new(0.0, 3.0, 0.0), color: Vec3::ONE, intensity: 10.0, radius: 10.0 }],
        Vec3::ZERO,
    );
    let mut hdr = HdrFramebuffer::new(4, 4);
    hdr.set(1, 1, pbr * 5.0);
    hdr.apply_bloom(0.5, 0.4);
    let fb = hdr.resolve(1.0, ToneMapper::AgX);
    assert!(fb.get_pixel(1, 1).r > 0);

    let mut vb = VisibilityBuffer::new(4, 4);
    vb.write(2, 2, 3, 12, 0.5);
    assert_eq!(vb.read(2, 2), Some((3, 12)));
}

#[test]
fn assets_pak_vfs_voxels_physics3d_anim_and_audio_dsp() {
    let mut pb = PakBuilder::new();
    pb.add("mesh/tri.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n".to_vec());
    let pak = Pak::parse(pb.build()).unwrap();
    assert!(pak.verify_all().is_ok());

    let mut vfs = Vfs::new();
    vfs.mount_pak(pak);
    let obj_src = std::str::from_utf8(vfs.read("mesh/tri.obj").unwrap()).unwrap();
    let mut mesh = parse_obj(obj_src).unwrap();
    optimize_vertex_fetch(&mut mesh);
    assert_eq!(mesh.indices.len(), 3);

    let mut store = AssetStore::new();
    let h = store.insert("mesh/tri.obj", mesh);
    assert_eq!(store.state(h), Some(LoadState::Loaded));

    let mut rec = SceneRecord { name: "Hero".into(), fields: BTreeMap::new() };
    rec.fields.insert("alive".into(), ReflectValue::Bool(true));
    let txt = serialize_scene(&[rec.clone()]);
    assert_eq!(deserialize_scene(&txt).unwrap(), vec![rec]);

    let mut vc = VoxelChunk::new();
    vc.set(0, 0, 0, 1);
    vc.set(1, 0, 0, 1);
    assert_eq!(vc.greedy_mesh().len(), 6);
    let hm = Heightmap::generate(8, 8, Noise::new(7), 0.2, 4.0);
    assert!(hm.normal(4, 4).y > 0.0);

    let mut pw = PhysicsWorld3D::new(Vec3::new(0.0, -9.8, 0.0));
    let floor = pw.add_body(RigidBody3D {
        pos: Vec3::new(0.0, -0.5, 0.0),
        vel: Vec3::ZERO,
        collider: Collider3D::Box { half_extents: Vec3::new(5.0, 0.5, 5.0) },
        inv_mass: 0.0,
        restitution: 0.0,
        damping: 0.0,
    });
    let ball = pw.add_body(RigidBody3D {
        pos: Vec3::new(0.0, 1.5, 0.0),
        vel: Vec3::ZERO,
        collider: Collider3D::Sphere { radius: 0.5 },
        inv_mass: 1.0,
        restitution: 0.1,
        damping: 0.02,
    });
    pw.add_joint(DistanceJoint3D { a: floor, b: ball, rest_length: 1.5, compliance: 0.01 });
    pw.step(1.0 / 60.0);
    assert!(pw.raycast(&Ray { origin: Vec3::new(0.0, 5.0, 0.0), dir: Vec3::new(0.0, -1.0, 0.0) }).is_some());
    let mut cc = CharacterController3D::new(Vec3::new(0.0, 0.55, 0.0), 0.5, 45.0);
    cc.move_and_slide(Vec3::new(0.0, -0.1, 0.0), &pw);
    assert!(cc.grounded);

    let bvh = Bvh::build(vec![Aabb3::new(Vec3::ZERO, Vec3::ONE)]);
    assert_eq!(bvh.len(), 1);

    let skel = Skeleton::new(vec![Bone { name: "r".into(), parent: None, bind_local: Transform3D::default() }]);
    let clip = AnimationClip {
        name: "idle".into(),
        duration: 1.0,
        tracks: vec![BoneTrack {
            bone_index: 0,
            keyframes: vec![Keyframe { time: 0.0, transform: Transform3D { position: Vec3::ZERO, rotation: Quat::IDENTITY, scale: Vec3::ONE } }],
        }],
    };
    assert_eq!(clip.sample(&skel, 0.2, true).len(), 1);
    let mut chain = [Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0)];
    solve_fabrik(&mut chain, Vec3::new(0.0, 1.0, 0.0), 8, 1e-3);
    let mut ps = ParticleSystem::new(
        EmitterConfig {
            origin: Vec3::ZERO,
            rate: 10.0,
            lifetime: 1.0,
            min_vel: Vec3::ZERO,
            max_vel: Vec3::Y,
            gravity: Vec3::ZERO,
            start_color: Color::WHITE,
            end_color: Color::BLACK,
            max_particles: 16,
        },
        1,
    );
    ps.update(0.5);
    assert!(!ps.particles.is_empty());

    let mut bus = AudioBus::new(44100);
    bus.add_node(Oscillator::new(Waveform::Sine, 440.0, 0.5));
    bus.add_node(BiquadFilter::lowpass(2000.0, 0.707, 44100));
    bus.add_node(DelayLine::new(32, 0.2, 0.2));
    assert_eq!(bus.render(128).len(), 128);
    let (l, r) = spatialize_stereo(Vec3::ZERO, Vec3::X, Vec3::new(-2.0, 0.0, 0.0), 0.5, 10.0);
    assert!(l > r);
}

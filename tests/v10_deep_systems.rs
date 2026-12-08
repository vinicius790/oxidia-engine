//! Suíte de integração AAA (pure std): valida os 8 pilares pesados integrados:
//! GJK+EPA 3D + 6-DOF, glTF 2.0/GLB, Recast 3D NavMesh + JPS, Linguagem Script AST/VM,
//! SAH BVH + Path Tracer + À-Trous Denoiser + QEM Simplifier, Texture2D Mipmaps +
//! Clustered Lights + GBuffer + SSAO + Deferred PBR, FFT + SchroederReverb + PolySynth,
//! Client Prediction/Reconciliation + App/Plugin + Parallel Tile Processor.

use oxidia_engine::assets::StaticMesh;
use oxidia_engine::audio_dsp::{
    dominant_frequency_hz, encode_wav_stereo, AudioNode, PolySynth, SchroederReverb, Waveform,
};
use oxidia_engine::gjk_epa::{gjk_epa, ConvexShape, RigidBody6Dof, RigidWorld6Dof};
use oxidia_engine::gltf::{pack_glb, parse_glb};
use oxidia_engine::net::{AuthoritativeServer, PredictedClient, SimState, SnapshotInterpolator};
use oxidia_engine::nextgen::{atrous_denoise, simplify_mesh_qem, RayScene};
use oxidia_engine::pbr3d::{
    compute_ssao, rasterize_gbuffer, shade_deferred_hdr, Camera3D, Light, LightClusterGrid,
    PbrInstance, PbrMaterial, Texture2D, ToneMapper,
};
use oxidia_engine::recast::{bake_navmesh, jps_path, RecastConfig};
use oxidia_engine::scripting::{compile_script, ScriptError, ScriptValue, ScriptVm};
use oxidia_engine::{process_tiles_parallel, App, Color, Framebuffer, JobPool, Mat4, Plugin, Quat, Vec2, Vec3};

#[derive(Clone, Debug, PartialEq)]
struct Mover {
    x: i32,
}
impl SimState for Mover {
    type Input = i32;
    fn apply(&mut self, input: i32) {
        self.x += input;
    }
}

struct InitPlugin;
impl Plugin for InitPlugin {
    fn name(&self) -> &str {
        "init_plugin"
    }
    fn build(&self, app: &mut App) {
        app.insert_resource(10u32);
    }
}

#[test]
fn gjk_epa_6dof_and_gltf_glb_pipeline() {
    let hull = ConvexShape::Hull {
        vertices: vec![
            Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, -1.0, 1.0),
        ],
    };
    let hit = gjk_epa(
        &hull, Vec3::ZERO, Quat::IDENTITY,
        &ConvexShape::Sphere { radius: 0.6 }, Vec3::new(0.0, 1.2, 0.0), Quat::IDENTITY,
    )
    .unwrap();
    assert!(hit.depth > 0.1 && hit.normal.y > 0.5);

    let mut w = RigidWorld6Dof::new(Vec3::new(0.0, -9.8, 0.0));
    w.add(RigidBody6Dof::static_body(Vec3::new(0.0, -0.5, 0.0), ConvexShape::Box { half_extents: Vec3::new(5.0, 0.5, 5.0) }));
    let d1 = w.add(RigidBody6Dof::dynamic(Vec3::new(0.0, 1.0, 0.0), ConvexShape::Sphere { radius: 0.5 }, 1.0));
    let d2 = w.add(RigidBody6Dof::dynamic(Vec3::new(0.5, 1.0, 0.0), ConvexShape::Sphere { radius: 0.5 }, 1.0));
    assert_eq!(w.simulation_islands(&[(d1, d2)]).len(), 1);

    let mut bin = Vec::new();
    for f in [0.0f32, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0] {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    let json = r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#;
    let asset = parse_glb(&pack_glb(json, &bin)).unwrap();
    assert_eq!(asset.meshes[0].positions.len(), 3);
}

#[test]
fn recast_3d_jps_and_full_recursive_scripting_language() {
    let floor = StaticMesh::plane(4.0);
    let baked = bake_navmesh(&floor, RecastConfig { cell_size: 1.0, ..Default::default() });
    assert!(baked.navmesh.find_path(Vec2::new(-3.0, -3.0), Vec2::new(3.0, 3.0)).is_some());
    assert!(jps_path(12, 12, &vec![true; 144], (0, 0), (11, 11)).is_some());

    let src = r#"
        fn fact(n) {
            if n <= 1 { return 1; }
            return n * fact(n - 1);
        }
        let xs = [10, 20, 30];
        return fact(5) + xs[1] + len(xs);
    "#;
    let prog = compile_script(src).unwrap();
    let mut vm = ScriptVm::new();
    // 120 + 20 + 3 = 143
    assert_eq!(vm.eval_program(&prog, 5000), Ok(ScriptValue::Num(143.0)));

    let inf = compile_script("while true { let a = 1; }").unwrap();
    assert_eq!(vm.eval_program(&inf, 100), Err(ScriptError::OutOfFuel));
}

#[test]
fn deferred_pbr_ssao_clustered_sah_bvh_pathtracer_denoiser_and_qem() {
    let tex = Texture2D::from_rgba(8, 8, &vec![200u8; 8 * 8 * 4]);
    assert_eq!(tex.mip_count(), 4);
    assert!(tex.sample_trilinear(0.5, 0.5, 1.5).x > 0.5);

    let sphere = StaticMesh::uv_sphere(1.0, 8, 12);
    let orig_tris = sphere.indices.len() / 3;
    let simp = simplify_mesh_qem(&sphere, orig_tris / 2);
    assert!(simp.indices.len() / 3 <= orig_tris / 2 + 4 && !simp.indices.is_empty());

    let cam = Camera3D::new(Vec3::new(0.0, 2.0, 4.5), Vec3::ZERO, 1.5);
    let lights = [
        Light::Directional { dir: Vec3::new(0.3, -1.0, -0.3), color: Vec3::ONE, intensity: 3.0 },
        Light::Point { pos: Vec3::new(1.5, 1.5, 2.0), color: Vec3::new(1.0, 0.7, 0.4), intensity: 8.0, radius: 10.0 },
    ];
    let mut grid = LightClusterGrid::new(4, 4, 4, 0.1, 40.0);
    grid.assign_lights(&cam, &lights);
    assert!(grid.total_assignments() > 0);

    let gb = rasterize_gbuffer(24, 16, &cam, &[PbrInstance { mesh: &simp, model: Mat4::IDENTITY, material: PbrMaterial::default() }]);
    let ssao = compute_ssao(&gb, &cam, 0.5, 6, 9);
    let hdr = shade_deferred_hdr(&gb, &cam, &lights, Some(&grid), Some(&ssao), Vec3::Y);
    assert!(hdr.resolve(1.0, ToneMapper::AgX).fnv1a64() != 0);

    let tris: Vec<[Vec3; 3]> = simp
        .indices
        .chunks_exact(3)
        .map(|t| [simp.positions[t[0] as usize], simp.positions[t[1] as usize], simp.positions[t[2] as usize]])
        .collect();
    let rt = RayScene::new(tris);
    let (pt, n, d) = rt.render_pathtraced_hdr(12, 8, &cam, &[PbrMaterial::default()], &lights, Vec3::Y, 2, 2, 7);
    let den = atrous_denoise(&pt, &n, &d, 2);
    assert_eq!((den.width, den.height), (12, 8));
}

#[test]
fn audio_fft_reverb_polysynth_net_prediction_and_app_tiles() {
    let mut synth = PolySynth::new(16000, 4);
    synth.note_on(69, 1.0, Waveform::Sine, 0.0);
    let stereo = synth.render_stereo(1024);
    let mono: Vec<f32> = stereo.iter().map(|s| 0.5 * (s[0] + s[1])).collect();
    let hz = dominant_frequency_hz(&mono, 16000);
    assert!((hz - 440.0).abs() < 25.0, "hz={hz}");
    assert!(encode_wav_stereo(16000, &stereo).len() == 44 + 1024 * 4);

    let mut rev = SchroederReverb::new(16000, 0.7, 0.3, 0.5);
    let mut imp = vec![0.0f32; 4096];
    imp[0] = 1.0;
    rev.process(&mut imp, 16000);
    assert!(imp[1000..].iter().any(|&v| v.abs() > 1e-4));

    let mut srv = AuthoritativeServer::new(Mover { x: 0 });
    let mut cli = PredictedClient::new(Mover { x: 0 }, 32);
    cli.predict(2);
    cli.predict(2);
    let (st, ss) = srv.receive_input(1, 1); // servidor divergiu no tick 1 (ex: clamp de velocidade)
    cli.reconcile(st, ss);
    assert_eq!(cli.state.x, 3); // 1 (autoritativo) + 2 (unacked tick 2)

    let mut interp = SnapshotInterpolator::new(8);
    interp.push(0.0, Vec3::ZERO);
    interp.push(1.0, Vec3::new(10.0, 0.0, 0.0));
    assert!((interp.sample(0.5).unwrap().x - 5.0).abs() < 1e-4);

    let mut app = App::new().with_workers(2);
    app.add_plugin(InitPlugin);
    assert_eq!(app.plugin_names(), vec!["init_plugin"]);
    assert_eq!(app.world.resource::<u32>(), Some(&10));
    let mut fb = Framebuffer::new(32, 32);
    fb.clear(Color::BLACK, 1.0);
    let pool = JobPool::new(2);
    process_tiles_parallel(&mut fb, &pool, 16, |x, _, _| Color::rgb(x as u8, 0, 0));
    assert_eq!(fb.get_pixel(15, 0).r, 15);
}

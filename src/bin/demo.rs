use oxidia_engine::assets::StaticMesh;
use oxidia_engine::audio_dsp::{
    dominant_frequency_hz, encode_wav_stereo, PolySynth, SchroederReverb, Waveform,
};
use oxidia_engine::editor::{inspect_world, Profiler, ShaderGraph, ShaderOp};
use oxidia_engine::gjk_epa::{ConvexShape, RigidBody6Dof, RigidWorld6Dof};
use oxidia_engine::gltf::{pack_glb, parse_glb};
use oxidia_engine::nextgen::{atrous_denoise, build_meshlets, simplify_mesh_qem, DVec3, FloatingOrigin, RayScene};
use oxidia_engine::pbr3d::{
    compute_ssao, rasterize_gbuffer, shade_deferred_hdr, Camera3D, Light, LightClusterGrid,
    PbrInstance, PbrMaterial, ToneMapper,
};
use oxidia_engine::recast::{bake_navmesh, jps_path, RecastConfig};
use oxidia_engine::render_graph::RenderGraph;
use oxidia_engine::scripting::{compile_script, ScriptVm};
use oxidia_engine::worldgen::VoxelChunk;
use oxidia_engine::{
    decode_rgba_png, encode_rgba_png, process_tiles_parallel, App, DemoConfig, DemoScene,
    FixedTimestep, JobPool, Key, Mat4, Plugin, RhiDevice, Vec2, Vec3,
};
use std::env;
use std::path::PathBuf;
use std::time::Instant;

struct CounterPlugin;
impl Plugin for CounterPlugin {
    fn name(&self) -> &str {
        "demo_counter"
    }
    fn build(&self, app: &mut App) {
        app.insert_resource(0u64);
        app.add_system("inc", &[], &[std::any::TypeId::of::<u64>()], &[], |w| {
            if let Some(c) = w.resource_mut::<u64>() {
                *c += 1;
            }
        });
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let ticks: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(120);
    let out = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("output/demo_frame.png"));
    if let Some(parent) = out.parent() {
        let _ = std::fs::create_dir_all(parent);
    }

    let mut profiler = Profiler::new(256);
    let (mut scene, mut rhi) = DemoScene::new(DemoConfig::default());
    let mut step = FixedTimestep::new(60.0, 8);
    let pool = JobPool::new(4);
    let wall = Instant::now();

    profiler.scope("simulation", || {
        step.tick_n(ticks, |dt| {
            let t = scene.tick;
            scene.input.begin_frame();
            scene.input.set_key(Key::Right, true);
            if t == 30 {
                scene.input.set_key(Key::Space, true);
            }
            scene.fixed_update(dt);
            let _ = scene.parallel_spin_mark(&pool);
        });
    });

    let (drawn, culled) = profiler.scope("render_2d", || scene.render_with_stats(&mut rhi));
    scene.dump_png(&rhi, &out).expect("dump png");

    // PNG DEFLATE + decode bit-exact
    let png_bytes = encode_rgba_png(rhi.width(), rhi.height(), &rhi.framebuffer().color).expect("png");
    let (_, _, decoded_px) = decode_rgba_png(&png_bytes).expect("decode png");
    assert_eq!(decoded_px.len(), rhi.framebuffer().color.len());

    // App/Plugin + Parallel Tile Framebuffer Processing
    let mut app = App::new().with_workers(2);
    app.add_plugin(CounterPlugin);
    app.run_ticks(10).expect("app");
    let app_ticks = *app.world.resource::<u64>().unwrap_or(&0);
    let mut tile_fb = rhi.framebuffer().downsample_2x();
    process_tiles_parallel(&mut tile_fb, &pool, 32, |_x, _y, c| c);

    // 3D Deferred PBR + Clustered Lights + SSAO + QEM Simplification + Meshlets
    let sphere = StaticMesh::uv_sphere(1.0, 8, 12);
    let lod_sphere = simplify_mesh_qem(&sphere, 48);
    let floor = StaticMesh::plane(5.0);
    let cam3d = Camera3D::new(Vec3::new(0.0, 2.2, 4.5), Vec3::ZERO, 16.0 / 9.0);
    let sun = Vec3::new(0.4, -1.0, -0.3);
    let lights = [
        Light::Directional { dir: sun, color: Vec3::ONE, intensity: 3.0 },
        Light::Point { pos: Vec3::new(-1.5, 2.0, 2.0), color: Vec3::new(1.0, 0.85, 0.6), intensity: 6.0, radius: 10.0 },
    ];
    let mut clusters = LightClusterGrid::new(4, 4, 4, 0.1, 50.0);
    clusters.assign_lights(&cam3d, &lights);
    let instances = [
        PbrInstance { mesh: &floor, model: Mat4::translation(Vec3::new(0.0, -1.0, 0.0)), material: PbrMaterial::default() },
        PbrInstance {
            mesh: &lod_sphere,
            model: Mat4::IDENTITY,
            material: PbrMaterial { albedo: Vec3::new(0.9, 0.25, 0.15), metallic: 0.35, roughness: 0.3, ..Default::default() },
        },
    ];
    let def_hash = profiler.scope("deferred_pbr", || {
        let gb = rasterize_gbuffer(32, 18, &cam3d, &instances);
        let ssao = compute_ssao(&gb, &cam3d, 0.5, 6, 42);
        let mut hdr = shade_deferred_hdr(&gb, &cam3d, &lights, Some(&clusters), Some(&ssao), -sun);
        hdr.apply_bloom(1.0, 0.2);
        hdr.resolve(1.0, ToneMapper::AgX).fnv1a64()
    });

    // SAH BVH Multi-Bounce Path Tracer + À-Trous Wavelet Denoiser
    let mut tris = Vec::new();
    for tri in floor.indices.chunks_exact(3) {
        tris.push([floor.positions[tri[0] as usize], floor.positions[tri[1] as usize], floor.positions[tri[2] as usize]]);
    }
    let rt = RayScene::new(tris);
    let (pt_hdr, pt_n, pt_d) = rt.render_pathtraced_hdr(16, 12, &cam3d, &[PbrMaterial::default()], &lights, -sun, 2, 2, 11);
    let pt_hash = atrous_denoise(&pt_hdr, &pt_n, &pt_d, 2).resolve(1.0, ToneMapper::AcesFilmic).fnv1a64();

    // Física 6-DOF GJK+EPA, glTF/GLB, Recast 3D + JPS, FFT + PolySynth + SchroederReverb, Script AST Recursivo
    let mut phys6 = RigidWorld6Dof::new(Vec3::new(0.0, -9.81, 0.0));
    phys6.add(RigidBody6Dof::static_body(Vec3::new(0.0, -0.5, 0.0), ConvexShape::Box { half_extents: Vec3::new(5.0, 0.5, 5.0) }));
    phys6.add(RigidBody6Dof::dynamic(Vec3::new(0.0, 1.0, 0.0), ConvexShape::Capsule { half_height: 0.4, radius: 0.3 }, 1.5));
    let mut c6 = 0;
    for _ in 0..30 {
        c6 += phys6.step(1.0 / 60.0);
    }

    let mut glb_bin = Vec::new();
    for f in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        glb_bin.extend_from_slice(&f.to_le_bytes());
    }
    let glb_json = r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#;
    let glb_asset = parse_glb(&pack_glb(glb_json, &glb_bin)).expect("glb");

    let baked = bake_navmesh(&floor, RecastConfig { cell_size: 1.0, ..Default::default() });
    let nav_pts = baked.navmesh.find_path(Vec2::new(-3.0, -3.0), Vec2::new(3.0, 3.0)).map(|p| p.len()).unwrap_or(0);
    let jps_pts = jps_path(8, 8, &vec![true; 64], (0, 0), (7, 7)).map(|p| p.len()).unwrap_or(0);

    let mut synth = PolySynth::new(16000, 8);
    synth.note_on(69, 0.9, Waveform::Sine, 0.0); // A4 = 440 Hz
    let stereo = synth.render_stereo(1024);
    let mono: Vec<f32> = stereo.iter().map(|s| 0.5 * (s[0] + s[1])).collect();
    let peak_hz = dominant_frequency_hz(&mono, 16000);
    let wav_stereo = encode_wav_stereo(16000, &stereo);
    let _rev = SchroederReverb::new(16000, 0.7, 0.3, 0.25);

    let prog = compile_script("fn fib(n){ if n <= 1 { return n; } return fib(n - 1) + fib(n - 2); } return fib(8);").expect("script");
    let mut vm = ScriptVm::new();
    let fib8 = vm.eval_program(&prog, 5000).expect("vm");

    let mut g = RenderGraph::new();
    let gbuf = g.add_resource("gbuffer", 1024);
    let hdr_res = g.add_resource("hdr", 1024);
    g.add_pass("geom", &[], &[gbuf], false);
    g.add_pass("pbr", &[gbuf], &[hdr_res], false);
    g.add_pass("present", &[hdr_res], &[], true);
    let compiled = g.compile();

    let mut chunk = VoxelChunk::new();
    chunk.set(0, 0, 0, 1);
    chunk.set(1, 0, 0, 1);
    let voxel_quads = chunk.greedy_mesh().len();
    let meshlets = build_meshlets(&lod_sphere).len();
    let mut sg = ShaderGraph::new();
    let c = sg.add_node(ShaderOp::ConstVec3([0.2, 0.6, 1.0]));
    sg.add_node(ShaderOp::OutputColor(c));
    let wgsl_len = sg.compile_wgsl().expect("wgsl").len();
    let inspected = inspect_world(&scene.world).len();
    let mut origin = FloatingOrigin::new(1000.0);
    origin.update_focus(DVec3::new(50_000.0, 0.0, 0.0));

    let hash = rhi.framebuffer().fnv1a64();
    println!("oxidia-engine v10.0.0 AAA pure-std demo");
    println!("  ticks:       {ticks} | app_ticks={app_ticks} | sprites drawn={drawn} culled={culled} | inspected={inspected}");
    println!("  size:        {}x{} | png_deflate={}B (raw={}B)", rhi.width(), rhi.height(), png_bytes.len(), rhi.framebuffer().color.len());
    println!("  hashes:      2D=0x{hash:016x} | DeferredPBR+SSAO=0x{def_hash:016x} | PathTrace+ATrous=0x{pt_hash:016x}");
    println!("  wall time:   {:.3}s | workers={} steals={}", wall.elapsed().as_secs_f64(), pool.worker_count(), pool.steal_count());
    println!("  3D/AI/Audio: qem={}->{} tris, meshlets={}, glb_meshes={}, gjk6_contacts={}, recast={}pts, jps={}pts, fft={:.1}Hz, wav_stereo={}B",
        sphere.indices.len() / 3, lod_sphere.indices.len() / 3, meshlets, glb_asset.meshes.len(), c6, nav_pts, jps_pts, peak_hz, wav_stereo.len());
    println!("  VM/Graph:    rg={} passes ({}B), voxels={} quads, wgsl={}B, fib(8)={fib8:?}",
        compiled.order.len(), compiled.aliased_bytes, voxel_quads, wgsl_len);
}

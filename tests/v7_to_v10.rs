//! Testes de integração cobrindo evoluções v7–v10:
//! AI/NavMesh Funnel + Crowd + Utility + GOAP, UI Flexbox + A11y + RHI render,
//! VM de Scripting com Fuel + Hot-Reload, ECS Archetype + Snapshot Diff,
//! Networking (BitPack, Rollback GGPO, SimulatedLink), Editor (Undo/Redo, Gizmo,
//! ShaderGraph WGSL, Profiler + Chrome Trace) e Next-Gen (Meshlets, Ray Tracing,
//! ReSTIR Reservoir, Floating Origin, Froxel Fog, Gerstner Waves).

use oxidia_engine::ai_nav::{plan_goap, select_best_utility, step_crowd_avoidance, CrowdAgent, GoapAction, NavMesh, UtilityOption, WorldFacts};
use oxidia_engine::archetype::{ArchetypeTable, WorldSnapshot};
use oxidia_engine::assets::StaticMesh;
use oxidia_engine::editor::{gizmo_axis_delta, CommandHistory, EditorCommand, Profiler, ShaderGraph, ShaderOp};
use oxidia_engine::net::{BitReader, BitWriter, NetPacket, RollbackSession, RollbackState, SimulatedLink};
use oxidia_engine::nextgen::{build_meshlets, gerstner_wave, integrate_froxel_fog, DVec3, FloatingOrigin, RayScene, Reservoir};
use oxidia_engine::scripting::{compile_mini_script, ScriptError, ScriptValue, ScriptVm};
use oxidia_engine::ui::{FlexDirection, UiRect, UiRole, UiStyle, UiTree};
use oxidia_engine::{Entity, NullRhi, Pcg32, Ray, Vec2, Vec3};
use std::collections::BTreeMap;

#[test]
fn ai_navmesh_crowd_utility_and_goap() {
    let mut nm = NavMesh::new();
    let a = nm.add_poly(vec![Vec2::new(0.0, 0.0), Vec2::new(3.0, 0.0), Vec2::new(3.0, 3.0), Vec2::new(0.0, 3.0)], 1.0);
    let b = nm.add_poly(vec![Vec2::new(3.0, 0.0), Vec2::new(6.0, 0.0), Vec2::new(6.0, 3.0), Vec2::new(3.0, 3.0)], 1.0);
    nm.connect(a, b, Vec2::new(3.0, 0.0), Vec2::new(3.0, 3.0));
    let p = nm.find_path(Vec2::new(0.5, 0.5), Vec2::new(5.5, 2.5)).unwrap();
    assert!(p.len() >= 2);

    let mut agents = vec![
        CrowdAgent { pos: Vec2::new(0.0, 0.0), vel: Vec2::ZERO, preferred_vel: Vec2::new(1.0, 0.0), radius: 0.5, max_speed: 2.0 },
        CrowdAgent { pos: Vec2::new(0.6, 0.0), vel: Vec2::ZERO, preferred_vel: Vec2::new(-1.0, 0.0), radius: 0.5, max_speed: 2.0 },
    ];
    step_crowd_avoidance(&mut agents, 0.1);
    assert!(agents[0].pos.x < agents[1].pos.x);

    let opts = [
        UtilityOption { name: "heal", score: |hp: &i32| if *hp < 30 { 1.0 } else { 0.1 } },
        UtilityOption { name: "attack", score: |_: &i32| 0.5 },
    ];
    assert_eq!(select_best_utility(&20, &opts), Some("heal"));

    let start = WorldFacts::from([("key".into(), false), ("open".into(), false)]);
    let goal = WorldFacts::from([("open".into(), true)]);
    let acts = vec![
        GoapAction { name: "get_key".into(), cost: 1, preconditions: BTreeMap::new(), effects: BTreeMap::from([("key".into(), true)]) },
        GoapAction { name: "unlock".into(), cost: 1, preconditions: BTreeMap::from([("key".into(), true)]), effects: BTreeMap::from([("open".into(), true)]) },
    ];
    assert_eq!(plan_goap(&start, &goal, &acts, 32).unwrap(), vec!["get_key", "unlock"]);
}

#[test]
fn ui_flexbox_render_and_scripting_sandbox() {
    let mut ui = UiTree::new();
    let r = ui.add_node(UiRole::Panel, "HUD", UiStyle { direction: FlexDirection::Row, padding: 4.0, gap: 4.0, ..Default::default() }, false);
    let btn = ui.add_node(UiRole::Button, "Start", UiStyle { flex_grow: 1.0, ..Default::default() }, true);
    ui.add_child(r, btn);
    ui.compute_layout(r, UiRect { x: 0.0, y: 0.0, w: 200.0, h: 60.0 });
    let mut rhi = NullRhi::new(200, 60);
    ui.render(&mut rhi, r);
    assert_eq!(rhi.draw_count(), 2);

    let mut vm = ScriptVm::new();
    vm.set_global("hp", ScriptValue::Num(50.0));
    let snap = vm.snapshot_globals();
    let code = compile_mini_script("set hp = hp + 25\nreturn hp").unwrap();
    assert_eq!(vm.run(&code, 64), Ok(ScriptValue::Num(75.0)));
    vm.restore_globals(snap);
    assert_eq!(vm.get_global("hp"), Some(&ScriptValue::Num(50.0)));
    assert_eq!(vm.run(&code, 1), Err(ScriptError::OutOfFuel));
}

#[derive(Clone, Debug, PartialEq)]
struct NetGame {
    pos: [i32; 2],
}
impl RollbackState for NetGame {
    type Input = i32;
    fn step(&mut self, inputs: &[i32]) {
        self.pos[0] += inputs[0];
        self.pos[1] += inputs[1];
    }
    fn checksum(&self) -> u64 {
        (self.pos[0] as u64).wrapping_mul(31) ^ (self.pos[1] as u64)
    }
}

#[test]
fn archetype_snapshot_and_networking_rollback() {
    let mut tbl = ArchetypeTable::new();
    tbl.register_column::<f32>();
    tbl.push_entity(Entity::new(0, 0));
    tbl.push_value(3.0f32);
    assert_eq!(tbl.column::<f32>(), Some(&[3.0][..]));

    let s0 = WorldSnapshot::from_bytes(0, vec![10, 20, 30]);
    let s1 = WorldSnapshot::from_bytes(1, vec![10, 99, 30]);
    let diff = s1.diff_from(&s0);
    assert_eq!(WorldSnapshot::apply_diff(&s0, 1, 3, &diff), s1);

    let mut bw = BitWriter::new();
    bw.write_bits(42, 7);
    let data = bw.finish();
    assert_eq!(BitReader::new(&data).read_bits(7), Some(42));

    let mut rb = RollbackSession::new(NetGame { pos: [0, 0] }, 2, 16);
    rb.advance_local(0, 1);
    rb.advance_local(0, 1);
    assert!(rb.receive_remote(0, 1, 5));
    assert_eq!(rb.state.pos, [2, 10]);

    let mut link = SimulatedLink::new(3, 0.0, 99);
    link.send(0, NetPacket { seq: 1, ack: 0, ack_bits: 0, payload: vec![7] });
    assert!(link.recv_ready(2).is_empty());
    assert_eq!(link.recv_ready(3).len(), 1);
}

struct MoveCmd(f32);
impl EditorCommand<f32> for MoveCmd {
    fn label(&self) -> &str { "move" }
    fn execute(&mut self, s: &mut f32) { *s += self.0; }
    fn undo(&mut self, s: &mut f32) { *s -= self.0; }
}

#[test]
fn editor_and_nextgen_v10_pipeline() {
    let mut val = 0.0f32;
    let mut hist = CommandHistory::new(16);
    hist.apply(Box::new(MoveCmd(2.5)), &mut val);
    assert_eq!(val, 2.5);
    assert!(hist.undo(&mut val) && val == 0.0);
    assert!(hist.redo(&mut val) && val == 2.5);

    let d = gizmo_axis_delta(&Ray { origin: Vec3::new(3.0, 5.0, 0.0), dir: Vec3::new(0.0, -1.0, 0.0) }, Vec3::ZERO, Vec3::X, 0.5);
    assert!((d - 3.0).abs() < 1e-4);

    let mut sg = ShaderGraph::new();
    let a = sg.add_node(ShaderOp::Uv);
    let b = sg.add_node(ShaderOp::ConstVec3([1.0, 1.0, 1.0]));
    let m = sg.add_node(ShaderOp::Mix { a, b, factor: 0.5 });
    sg.add_node(ShaderOp::OutputColor(m));
    assert!(sg.compile_wgsl().unwrap().contains("mix("));

    let mut prof = Profiler::new(16);
    prof.scope("frame", || {});
    assert!(prof.to_chrome_trace_json().contains("frame"));

    let mesh = StaticMesh {
        positions: vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)],
        normals: vec![Vec3::Z; 3],
        uvs: vec![],
        indices: vec![0, 1, 2],
    };
    assert_eq!(build_meshlets(&mesh).len(), 1);

    let rt = RayScene::new(vec![[Vec3::new(-1.0, -1.0, 3.0), Vec3::new(1.0, -1.0, 3.0), Vec3::new(0.0, 1.0, 3.0)]]);
    assert!(rt.trace_closest(&Ray { origin: Vec3::ZERO, dir: Vec3::Z }).is_some());

    let mut rng = Pcg32::new(1, 2);
    let (mut r1, mut r2) = (Reservoir::new(), Reservoir::new());
    r1.update(10u32, 1.0, 1.0, &mut rng);
    r2.update(20u32, 3.0, 3.0, &mut rng);
    r1.merge(&r2, 2.0, &mut rng);
    assert_eq!(r1.sample_count, 2);

    let mut fo = FloatingOrigin::new(500.0);
    assert!(fo.update_focus(DVec3::new(10_000.0, 0.0, 0.0)));
    assert!((fo.world_to_render(DVec3::new(10_002.0, 0.0, 0.0)).x - 2.0).abs() < 1e-5);

    let fogged = integrate_froxel_fog(Vec3::ONE, Vec3::ZERO, 0.5, 4.0);
    assert!(fogged.x < 0.2);
    let (_disp, nrm) = gerstner_wave((0.0, 0.0), (1.0, 0.0), 0.2, 8.0, 1.0);
    assert!(nrm.y > 0.5);
}

//! Núcleo de Editor Visual, Node Graph (Shader WGSL) e Profiler (v9, pure std).
//! - Pilha Undo/Redo (`CommandHistory`)
//! - Matemática de Gizmos 3D (interseção raio-plano, arraste em eixo com snapping)
//! - Shader/Material Node Graph com ordenação topológica, prevenção de ciclos e codegen WGSL
//! - Profiler CPU com percentis (p50/p95/max) e exportação Chrome Trace JSON.

use crate::assets::{ReflectValue, SceneRecord};
use crate::ecs::World;
use crate::math::Vec3;
use crate::math3d::{Aabb3, Plane, Ray};
use crate::scene::{Sprite, Transform2D, Velocity};
use std::collections::BTreeMap;
use std::time::Instant;

// ---------- Undo / Redo ----------

pub trait EditorCommand<S> {
    fn label(&self) -> &str;
    fn execute(&mut self, state: &mut S);
    fn undo(&mut self, state: &mut S);
}

pub struct CommandHistory<S> {
    done: Vec<Box<dyn EditorCommand<S>>>,
    undone: Vec<Box<dyn EditorCommand<S>>>,
    max_depth: usize,
}

impl<S> CommandHistory<S> {
    pub fn new(max_depth: usize) -> Self {
        Self {
            done: Vec::new(),
            undone: Vec::new(),
            max_depth: max_depth.max(1),
        }
    }
    pub fn apply(&mut self, mut cmd: Box<dyn EditorCommand<S>>, state: &mut S) {
        cmd.execute(state);
        self.undone.clear();
        self.done.push(cmd);
        if self.done.len() > self.max_depth {
            self.done.remove(0);
        }
    }
    pub fn undo(&mut self, state: &mut S) -> bool {
        let Some(mut cmd) = self.done.pop() else { return false };
        cmd.undo(state);
        self.undone.push(cmd);
        true
    }
    pub fn redo(&mut self, state: &mut S) -> bool {
        let Some(mut cmd) = self.undone.pop() else { return false };
        cmd.execute(state);
        self.done.push(cmd);
        true
    }
    pub fn can_undo(&self) -> bool {
        !self.done.is_empty()
    }
    pub fn can_redo(&self) -> bool {
        !self.undone.is_empty()
    }
}

// ---------- Gizmos 3D ----------

pub fn snap_f32(val: f32, step: f32) -> f32 {
    if step <= 1e-6 {
        val
    } else {
        (val / step).round() * step
    }
}

pub fn ray_plane_hit(ray: &Ray, plane: &Plane) -> Option<Vec3> {
    let denom = plane.normal.dot(ray.dir);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = -(plane.normal.dot(ray.origin) + plane.d) / denom;
    if t < 0.0 {
        None
    } else {
        Some(ray.at(t))
    }
}

/// Calcula deslocamento escalar ao longo de `axis` mais próximo do raio do mouse.
pub fn gizmo_axis_delta(ray: &Ray, origin: Vec3, axis: Vec3, snap: f32) -> f32 {
    let a = axis.normalized();
    let d = ray.dir.normalized();
    let w0 = origin - ray.origin;
    let b = a.dot(d);
    let denom = 1.0 - b * b;
    if denom.abs() < 1e-5 {
        return 0.0;
    }
    let s = (b * d.dot(w0) - a.dot(w0)) / denom;
    snap_f32(s, snap)
}

// ---------- Shader / Material Node Graph -> WGSL ----------

#[derive(Clone, Debug)]
pub enum ShaderOp {
    ConstVec3([f32; 3]),
    Uv,
    Add(usize, usize),
    Mul(usize, usize),
    Mix { a: usize, b: usize, factor: f32 },
    OutputColor(usize),
}

#[derive(Default, Clone, Debug)]
pub struct ShaderGraph {
    nodes: Vec<ShaderOp>,
}

impl ShaderGraph {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add_node(&mut self, op: ShaderOp) -> usize {
        let id = self.nodes.len();
        self.nodes.push(op);
        id
    }
    fn deps(op: &ShaderOp) -> Vec<usize> {
        match *op {
            ShaderOp::ConstVec3(_) | ShaderOp::Uv => Vec::new(),
            ShaderOp::Add(a, b) | ShaderOp::Mul(a, b) | ShaderOp::Mix { a, b, .. } => vec![a, b],
            ShaderOp::OutputColor(src) => vec![src],
        }
    }
    /// Ordenação topológica com detecção de ciclos + geração de fragment shader WGSL válido.
    pub fn compile_wgsl(&self) -> Result<String, &'static str> {
        let n = self.nodes.len();
        let mut state = vec![0u8; n]; // 0=unvisited, 1=visiting, 2=done
        let mut order = Vec::with_capacity(n);
        fn dfs(i: usize, nodes: &[ShaderOp], st: &mut [u8], out: &mut Vec<usize>) -> Result<(), &'static str> {
            if st[i] == 1 {
                return Err("ciclo no ShaderGraph");
            }
            if st[i] == 2 {
                return Ok(());
            }
            st[i] = 1;
            for d in ShaderGraph::deps(&nodes[i]) {
                if d >= nodes.len() {
                    return Err("no inexistente no ShaderGraph");
                }
                dfs(d, nodes, st, out)?;
            }
            st[i] = 2;
            out.push(i);
            Ok(())
        }
        for i in 0..n {
            if state[i] == 0 {
                dfs(i, &self.nodes, &mut state, &mut order)?;
            }
        }
        let mut out = String::from("@fragment\nfn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n");
        let mut final_var = None;
        for id in order {
            match self.nodes[id] {
                ShaderOp::ConstVec3([r, g, b]) => {
                    out.push_str(&format!("    let n{id} = vec3<f32>({r:.4}, {g:.4}, {b:.4});\n"));
                }
                ShaderOp::Uv => {
                    out.push_str(&format!("    let n{id} = vec3<f32>(uv.x, uv.y, 0.0);\n"));
                }
                ShaderOp::Add(a, b) => {
                    out.push_str(&format!("    let n{id} = n{a} + n{b};\n"));
                }
                ShaderOp::Mul(a, b) => {
                    out.push_str(&format!("    let n{id} = n{a} * n{b};\n"));
                }
                ShaderOp::Mix { a, b, factor } => {
                    out.push_str(&format!("    let n{id} = mix(n{a}, n{b}, {factor:.4});\n"));
                }
                ShaderOp::OutputColor(src) => {
                    final_var = Some(src);
                }
            }
        }
        let res = final_var.ok_or("ShaderGraph sem OutputColor")?;
        out.push_str(&format!("    return vec4<f32>(n{res}, 1.0);\n}}\n"));
        Ok(out)
    }
    /// Avalia o grafo de shader na CPU para preview imediato em `(u, v)`.
    pub fn eval_cpu(&self, u: f32, v: f32) -> Result<[f32; 3], &'static str> {
        let mut cache: Vec<Option<[f32; 3]>> = vec![None; self.nodes.len()];
        fn eval(i: usize, u: f32, v: f32, nodes: &[ShaderOp], cache: &mut [Option<[f32; 3]>]) -> Result<[f32; 3], &'static str> {
            if let Some(val) = cache[i] {
                return Ok(val);
            }
            let val = match nodes[i] {
                ShaderOp::ConstVec3(c) => c,
                ShaderOp::Uv => [u, v, 0.0],
                ShaderOp::Add(a, b) => {
                    let va = eval(a, u, v, nodes, cache)?;
                    let vb = eval(b, u, v, nodes, cache)?;
                    [va[0] + vb[0], va[1] + vb[1], va[2] + vb[2]]
                }
                ShaderOp::Mul(a, b) => {
                    let va = eval(a, u, v, nodes, cache)?;
                    let vb = eval(b, u, v, nodes, cache)?;
                    [va[0] * vb[0], va[1] * vb[1], va[2] * vb[2]]
                }
                ShaderOp::Mix { a, b, factor } => {
                    let va = eval(a, u, v, nodes, cache)?;
                    let vb = eval(b, u, v, nodes, cache)?;
                    [
                        va[0] + (vb[0] - va[0]) * factor,
                        va[1] + (vb[1] - va[1]) * factor,
                        va[2] + (vb[2] - va[2]) * factor,
                    ]
                }
                ShaderOp::OutputColor(src) => eval(src, u, v, nodes, cache)?,
            };
            cache[i] = Some(val);
            Ok(val)
        }
        let out_idx = self
            .nodes
            .iter()
            .position(|op| matches!(op, ShaderOp::OutputColor(_)))
            .ok_or("ShaderGraph sem OutputColor")?;
        eval(out_idx, u, v, &self.nodes, &mut cache)
    }
}

/// Picking 3D no viewport do editor: retorna o índice da caixa mais próxima atingida pelo raio.
pub fn pick_aabb(ray: &Ray, items: &[Aabb3]) -> Option<(usize, f32)> {
    let mut best: Option<(usize, f32)> = None;
    for (i, b) in items.iter().enumerate() {
        if let Some(t) = ray.hit_aabb(b) {
            if best.map_or(true, |(_, bt)| t < bt) {
                best = Some((i, t));
            }
        }
    }
    best
}

/// Inspector automático do `World` via reflexão leve (`SceneRecord`) para exibição/serialização no Editor.
pub fn inspect_world(world: &World) -> Vec<SceneRecord> {
    let mut out = Vec::new();
    for (e, tf) in world.query::<Transform2D>() {
        let mut fields = BTreeMap::new();
        fields.insert("pos".into(), ReflectValue::Vec2(tf.position));
        fields.insert("rot".into(), ReflectValue::Float(tf.rotation));
        fields.insert("scale".into(), ReflectValue::Vec2(tf.scale));
        if let Some(v) = world.get::<Velocity>(e) {
            fields.insert("vel".into(), ReflectValue::Vec2(v.linear));
            fields.insert("ang_vel".into(), ReflectValue::Float(v.angular));
        }
        if let Some(s) = world.get::<Sprite>(e) {
            fields.insert("half_extents".into(), ReflectValue::Vec2(s.half_extents));
        }
        out.push(SceneRecord {
            name: format!("Entity_{}_g{}", e.index, e.generation),
            fields,
        });
    }
    out
}

// ---------- Profiler CPU & Chrome Trace JSON ----------

#[derive(Clone, Debug)]
pub struct ProfileEvent {
    pub name: String,
    pub start_us: u64,
    pub dur_us: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct SpanStats {
    pub count: usize,
    pub p50_us: u64,
    pub p95_us: u64,
    pub max_us: u64,
}

pub struct Profiler {
    epoch: Instant,
    events: Vec<ProfileEvent>,
    max_events: usize,
}

impl Profiler {
    pub fn new(max_events: usize) -> Self {
        Self {
            epoch: Instant::now(),
            events: Vec::new(),
            max_events: max_events.max(16),
        }
    }
    pub fn scope<T>(&mut self, name: &str, f: impl FnOnce() -> T) -> T {
        let start = self.epoch.elapsed().as_micros() as u64;
        let t0 = Instant::now();
        let ret = f();
        let dur = t0.elapsed().as_micros() as u64;
        self.record(name, start, dur);
        ret
    }
    pub fn record(&mut self, name: &str, start_us: u64, dur_us: u64) {
        if self.events.len() >= self.max_events {
            self.events.remove(0);
        }
        self.events.push(ProfileEvent {
            name: name.to_string(),
            start_us,
            dur_us,
        });
    }
    pub fn events(&self) -> &[ProfileEvent] {
        &self.events
    }
    pub fn summarize(&self) -> BTreeMap<String, SpanStats> {
        let mut grouped: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for e in &self.events {
            grouped.entry(e.name.clone()).or_default().push(e.dur_us);
        }
        let mut out = BTreeMap::new();
        for (name, mut durs) in grouped {
            durs.sort_unstable();
            let n = durs.len();
            let p50 = durs[n / 2];
            let p95 = durs[((n as f32 * 0.95) as usize).min(n - 1)];
            let max = durs[n - 1];
            out.insert(name, SpanStats { count: n, p50_us: p50, p95_us: p95, max_us: max });
        }
        out
    }
    /// Exporta eventos no formato Chrome Trace (`chrome://tracing` / Perfetto).
    pub fn to_chrome_trace_json(&self) -> String {
        let mut s = String::from("{\"traceEvents\":[");
        for (i, e) in self.events.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"name\":\"{}\",\"ph\":\"X\",\"ts\":{},\"dur\":{},\"pid\":1,\"tid\":1}}",
                e.name, e.start_us, e.dur_us
            ));
        }
        s.push_str("]}");
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct AddCmd(i32);
    impl EditorCommand<i32> for AddCmd {
        fn label(&self) -> &str { "add" }
        fn execute(&mut self, s: &mut i32) { *s += self.0; }
        fn undo(&mut self, s: &mut i32) { *s -= self.0; }
    }

    #[test]
    fn undo_redo_shader_graph_and_profiler() {
        let mut state = 10;
        let mut hist = CommandHistory::new(8);
        hist.apply(Box::new(AddCmd(5)), &mut state);
        assert_eq!(state, 15);
        assert!(hist.undo(&mut state));
        assert_eq!(state, 10);
        assert!(hist.redo(&mut state));
        assert_eq!(state, 15);

        let mut g = ShaderGraph::new();
        let c = g.add_node(ShaderOp::ConstVec3([1.0, 0.5, 0.2]));
        let uv = g.add_node(ShaderOp::Uv);
        let m = g.add_node(ShaderOp::Mul(c, uv));
        g.add_node(ShaderOp::OutputColor(m));
        let wgsl = g.compile_wgsl().unwrap();
        assert!(wgsl.contains("@fragment") && wgsl.contains("return vec4<f32>"));

        let mut prof = Profiler::new(32);
        prof.record("tick", 0, 120);
        prof.record("tick", 120, 200);
        let stats = prof.summarize();
        assert_eq!(stats["tick"].count, 2);
        assert!(prof.to_chrome_trace_json().contains("\"name\":\"tick\""));
    }
}

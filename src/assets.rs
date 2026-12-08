//! Pipeline de Assets (v5, pure std):
//! - Handles geracionais + AssetServer com estados (Loading/Loaded/Failed)
//! - Reflexão leve (ReflectValue / ReflectStruct) e serialização textual (RON-like)
//! - Parser de malhas Wavefront OBJ + MeshOptimizer (dedup, normais, ordenação de cache)
//! - Virtual File System (VFS) unificando arquivos em memória e pacotes `Pak`.

use crate::math::{Vec2, Vec3};
use crate::pak::Pak;
use std::collections::{BTreeMap, HashMap};
use std::marker::PhantomData;

// ---------- Handles Geracionais & AssetServer ----------

#[derive(Debug)]
pub struct Handle<T> {
    pub index: u32,
    pub generation: u32,
    _marker: PhantomData<fn() -> T>,
}
impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Handle<T> {}
impl<T> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}
impl<T> Eq for Handle<T> {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadState {
    Loading,
    Loaded,
    Failed,
}

struct AssetSlot<T> {
    generation: u32,
    state: LoadState,
    value: Option<T>,
}

pub struct AssetStore<T> {
    slots: Vec<AssetSlot<T>>,
    free: Vec<u32>,
    by_path: BTreeMap<String, Handle<T>>,
}

impl<T> Default for AssetStore<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            by_path: BTreeMap::new(),
        }
    }
}

impl<T> AssetStore<T> {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn reserve(&mut self, path: &str) -> Handle<T> {
        if let Some(&h) = self.by_path.get(path) {
            return h;
        }
        let h = if let Some(idx) = self.free.pop() {
            let slot = &mut self.slots[idx as usize];
            slot.state = LoadState::Loading;
            slot.value = None;
            Handle { index: idx, generation: slot.generation, _marker: PhantomData }
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(AssetSlot { generation: 0, state: LoadState::Loading, value: None });
            Handle { index: idx, generation: 0, _marker: PhantomData }
        };
        self.by_path.insert(path.to_string(), h);
        h
    }
    pub fn insert(&mut self, path: &str, value: T) -> Handle<T> {
        let h = self.reserve(path);
        let slot = &mut self.slots[h.index as usize];
        slot.value = Some(value);
        slot.state = LoadState::Loaded;
        h
    }
    pub fn mark_failed(&mut self, h: Handle<T>) {
        if let Some(slot) = self.slots.get_mut(h.index as usize) {
            if slot.generation == h.generation {
                slot.state = LoadState::Failed;
                slot.value = None;
            }
        }
    }
    pub fn state(&self, h: Handle<T>) -> Option<LoadState> {
        let s = self.slots.get(h.index as usize)?;
        (s.generation == h.generation).then_some(s.state)
    }
    pub fn get(&self, h: Handle<T>) -> Option<&T> {
        let s = self.slots.get(h.index as usize)?;
        (s.generation == h.generation).then_some(s.value.as_ref()).flatten()
    }
    pub fn remove(&mut self, h: Handle<T>) -> Option<T> {
        let s = self.slots.get_mut(h.index as usize)?;
        if s.generation != h.generation {
            return None;
        }
        s.generation = s.generation.wrapping_add(1);
        s.state = LoadState::Failed;
        self.free.push(h.index);
        self.by_path.retain(|_, v| *v != h);
        s.value.take()
    }
}

// ---------- Virtual File System (Overlay + Pak) ----------

#[derive(Default)]
pub struct Vfs {
    overlay: BTreeMap<String, Vec<u8>>,
    paks: Vec<Pak>,
}

impl Vfs {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn mount_memory(&mut self, path: &str, bytes: Vec<u8>) {
        self.overlay.insert(path.to_string(), bytes);
    }
    pub fn mount_pak(&mut self, pak: Pak) {
        self.paks.push(pak);
    }
    /// Busca primeiro no overlay (hot-reload), depois nos paks montados do mais recente ao mais antigo.
    pub fn read(&self, path: &str) -> Option<&[u8]> {
        if let Some(b) = self.overlay.get(path) {
            return Some(b.as_slice());
        }
        for pak in self.paks.iter().rev() {
            if let Some(b) = pak.get(path) {
                return Some(b);
            }
        }
        None
    }
}

// ---------- Reflexão Leve & Serialização de Cena ----------

#[derive(Clone, Debug, PartialEq)]
pub enum ReflectValue {
    Bool(bool),
    Int(i64),
    Float(f32),
    Vec2(Vec2),
    Vec3(Vec3),
    Text(String),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SceneRecord {
    pub name: String,
    pub fields: BTreeMap<String, ReflectValue>,
}

/// Serializa registros de cena em formato textual legível e determinístico.
pub fn serialize_scene(records: &[SceneRecord]) -> String {
    let mut out = String::new();
    for r in records {
        out.push_str(&format!("[{}]\n", r.name));
        for (k, v) in &r.fields {
            let val = match v {
                ReflectValue::Bool(b) => format!("bool:{b}"),
                ReflectValue::Int(i) => format!("int:{i}"),
                ReflectValue::Float(f) => format!("f32:{f}"),
                ReflectValue::Vec2(v) => format!("vec2:{},{}", v.x, v.y),
                ReflectValue::Vec3(v) => format!("vec3:{},{},{}", v.x, v.y, v.z),
                ReflectValue::Text(s) => format!("str:{s}"),
            };
            out.push_str(&format!("{k}={val}\n"));
        }
    }
    out
}

pub fn deserialize_scene(text: &str) -> Result<Vec<SceneRecord>, &'static str> {
    let mut out = Vec::new();
    let mut cur: Option<SceneRecord> = None;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if let Some(r) = cur.take() {
                out.push(r);
            }
            cur = Some(SceneRecord {
                name: line[1..line.len() - 1].to_string(),
                fields: BTreeMap::new(),
            });
            continue;
        }
        let Some(rec) = cur.as_mut() else {
            return Err("campo fora de secao");
        };
        let (k, v) = line.split_once('=').ok_or("linha invalida")?;
        let (ty, payload) = v.split_once(':').ok_or("tipo ausente")?;
        let parsed = match ty {
            "bool" => ReflectValue::Bool(payload.parse().map_err(|_| "bool invalido")?),
            "int" => ReflectValue::Int(payload.parse().map_err(|_| "int invalido")?),
            "f32" => ReflectValue::Float(payload.parse().map_err(|_| "f32 invalido")?),
            "vec2" => {
                let mut it = payload.split(',');
                let x = it.next().ok_or("vec2")?.parse().map_err(|_| "vec2")?;
                let y = it.next().ok_or("vec2")?.parse().map_err(|_| "vec2")?;
                ReflectValue::Vec2(Vec2::new(x, y))
            }
            "vec3" => {
                let mut it = payload.split(',');
                let x = it.next().ok_or("vec3")?.parse().map_err(|_| "vec3")?;
                let y = it.next().ok_or("vec3")?.parse().map_err(|_| "vec3")?;
                let z = it.next().ok_or("vec3")?.parse().map_err(|_| "vec3")?;
                ReflectValue::Vec3(Vec3::new(x, y, z))
            }
            "str" => ReflectValue::Text(payload.to_string()),
            _ => return Err("tipo desconhecido"),
        };
        rec.fields.insert(k.to_string(), parsed);
    }
    if let Some(r) = cur {
        out.push(r);
    }
    Ok(out)
}

// ---------- Malha 3D, Parser OBJ e Otimizador de Vértices ----------

#[derive(Clone, Debug, Default)]
pub struct StaticMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub indices: Vec<u32>,
}

impl StaticMesh {
    /// Gera plano horizontal no plano XZ (`y = 0`) com normal `+Y`.
    pub fn plane(half: f32) -> Self {
        Self {
            positions: vec![
                Vec3::new(-half, 0.0, -half),
                Vec3::new(-half, 0.0, half),
                Vec3::new(half, 0.0, half),
                Vec3::new(half, 0.0, -half),
            ],
            normals: vec![Vec3::Y; 4],
            uvs: vec![Vec2::new(0.0, 0.0), Vec2::new(0.0, 1.0), Vec2::new(1.0, 1.0), Vec2::new(1.0, 0.0)],
            indices: vec![0, 1, 2, 0, 2, 3],
        }
    }
    /// Gera cubo unitário escalado por `half` (24 vértices com normais planas por face).
    pub fn cube(half: f32) -> Self {
        let faces = [
            (Vec3::Z, [Vec3::new(-1.0, -1.0, 1.0), Vec3::new(1.0, -1.0, 1.0), Vec3::new(1.0, 1.0, 1.0), Vec3::new(-1.0, 1.0, 1.0)]),
            (Vec3::new(0.0, 0.0, -1.0), [Vec3::new(1.0, -1.0, -1.0), Vec3::new(-1.0, -1.0, -1.0), Vec3::new(-1.0, 1.0, -1.0), Vec3::new(1.0, 1.0, -1.0)]),
            (Vec3::X, [Vec3::new(1.0, -1.0, 1.0), Vec3::new(1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, -1.0), Vec3::new(1.0, 1.0, 1.0)]),
            (Vec3::new(-1.0, 0.0, 0.0), [Vec3::new(-1.0, -1.0, -1.0), Vec3::new(-1.0, -1.0, 1.0), Vec3::new(-1.0, 1.0, 1.0), Vec3::new(-1.0, 1.0, -1.0)]),
            (Vec3::Y, [Vec3::new(-1.0, 1.0, 1.0), Vec3::new(1.0, 1.0, 1.0), Vec3::new(1.0, 1.0, -1.0), Vec3::new(-1.0, 1.0, -1.0)]),
            (Vec3::new(0.0, -1.0, 0.0), [Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, -1.0, -1.0), Vec3::new(1.0, -1.0, 1.0), Vec3::new(-1.0, -1.0, 1.0)]),
        ];
        let mut mesh = Self::default();
        for (n, verts) in faces {
            let base = mesh.positions.len() as u32;
            for (k, v) in verts.iter().enumerate() {
                mesh.positions.push(*v * half);
                mesh.normals.push(n);
                mesh.uvs.push(match k {
                    0 => Vec2::new(0.0, 0.0),
                    1 => Vec2::new(1.0, 0.0),
                    2 => Vec2::new(1.0, 1.0),
                    _ => Vec2::new(0.0, 1.0),
                });
            }
            mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        mesh
    }
    /// Gera esfera UV com `rings` anéis de latitude e `sectors` setores de longitude.
    pub fn uv_sphere(radius: f32, rings: u32, sectors: u32) -> Self {
        let rings = rings.max(3);
        let sectors = sectors.max(4);
        let mut mesh = Self::default();
        for r in 0..=rings {
            let v = r as f32 / rings as f32;
            let phi = v * std::f32::consts::PI;
            let (sp, cp) = phi.sin_cos();
            for s in 0..=sectors {
                let u = s as f32 / sectors as f32;
                let theta = u * std::f32::consts::TAU;
                let (st, ct) = theta.sin_cos();
                let n = Vec3::new(sp * ct, cp, sp * st);
                mesh.positions.push(n * radius);
                mesh.normals.push(n);
                mesh.uvs.push(Vec2::new(u, v));
            }
        }
        let stride = sectors + 1;
        for r in 0..rings {
            for s in 0..sectors {
                let a = r * stride + s;
                let b = a + stride;
                mesh.indices.extend_from_slice(&[a, b, a + 1, b, b + 1, a + 1]);
            }
        }
        mesh
    }
}

/// Parser de Wavefront OBJ (suporta `v`, `vt`, `vn`, faces triangulares e polígonos em fan).
pub fn parse_obj(src: &str) -> Result<StaticMesh, &'static str> {
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut tex = Vec::new();
    let mut mesh = StaticMesh::default();
    let mut dedup: HashMap<(usize, usize, usize), u32> = HashMap::new();

    for line in src.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = l.split_whitespace().collect();
        match parts[0] {
            "v" if parts.len() >= 4 => {
                let x: f32 = parts[1].parse().map_err(|_| "v")?;
                let y: f32 = parts[2].parse().map_err(|_| "v")?;
                let z: f32 = parts[3].parse().map_err(|_| "v")?;
                pos.push(Vec3::new(x, y, z));
            }
            "vn" if parts.len() >= 4 => {
                let x: f32 = parts[1].parse().map_err(|_| "vn")?;
                let y: f32 = parts[2].parse().map_err(|_| "vn")?;
                let z: f32 = parts[3].parse().map_err(|_| "vn")?;
                nrm.push(Vec3::new(x, y, z).normalized());
            }
            "vt" if parts.len() >= 3 => {
                let u: f32 = parts[1].parse().map_err(|_| "vt")?;
                let v: f32 = parts[2].parse().map_err(|_| "vt")?;
                tex.push(Vec2::new(u, v));
            }
            "f" if parts.len() >= 4 => {
                let mut face = Vec::with_capacity(parts.len() - 1);
                for tok in &parts[1..] {
                    let mut seg = tok.split('/');
                    let vi = seg.next().and_then(|s| s.parse::<usize>().ok()).ok_or("f")?;
                    let ti = seg.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
                    let ni = seg.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
                    let key = (vi, ti, ni);
                    let idx = *dedup.entry(key).or_insert_with(|| {
                        let out_i = mesh.positions.len() as u32;
                        mesh.positions.push(*pos.get(vi.saturating_sub(1)).unwrap_or(&Vec3::ZERO));
                        mesh.uvs.push(if ti > 0 { *tex.get(ti - 1).unwrap_or(&Vec2::ZERO) } else { Vec2::ZERO });
                        mesh.normals.push(if ni > 0 { *nrm.get(ni - 1).unwrap_or(&Vec3::Y) } else { Vec3::ZERO });
                        out_i
                    });
                    face.push(idx);
                }
                for i in 1..(face.len() - 1) {
                    mesh.indices.push(face[0]);
                    mesh.indices.push(face[i]);
                    mesh.indices.push(face[i + 1]);
                }
            }
            _ => {}
        }
    }
    if mesh.normals.iter().all(|n| n.length() < 1e-6) {
        compute_smooth_normals(&mut mesh);
    }
    Ok(mesh)
}

pub fn compute_smooth_normals(mesh: &mut StaticMesh) {
    mesh.normals = vec![Vec3::ZERO; mesh.positions.len()];
    for tri in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let fnrm = (mesh.positions[b] - mesh.positions[a]).cross(mesh.positions[c] - mesh.positions[a]);
        mesh.normals[a] = mesh.normals[a] + fnrm;
        mesh.normals[b] = mesh.normals[b] + fnrm;
        mesh.normals[c] = mesh.normals[c] + fnrm;
    }
    for n in &mut mesh.normals {
        *n = n.normalized();
    }
}

/// Reordena vértices em ordem de primeiro acesso (vertex fetch optimization estilo meshopt).
pub fn optimize_vertex_fetch(mesh: &mut StaticMesh) {
    let mut remap = vec![u32::MAX; mesh.positions.len()];
    let mut new_pos = Vec::with_capacity(mesh.positions.len());
    let mut new_nrm = Vec::with_capacity(mesh.normals.len());
    let mut new_uv = Vec::with_capacity(mesh.uvs.len());
    for idx in &mut mesh.indices {
        let old = *idx as usize;
        if remap[old] == u32::MAX {
            remap[old] = new_pos.len() as u32;
            new_pos.push(mesh.positions[old]);
            new_nrm.push(*mesh.normals.get(old).unwrap_or(&Vec3::Y));
            new_uv.push(*mesh.uvs.get(old).unwrap_or(&Vec2::ZERO));
        }
        *idx = remap[old];
    }
    mesh.positions = new_pos;
    mesh.normals = new_nrm;
    mesh.uvs = new_uv;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asset_store_generation_and_vfs_overlay() {
        let mut store = AssetStore::new();
        let h = store.insert("hero.png", vec![1u8, 2, 3]);
        assert_eq!(store.state(h), Some(LoadState::Loaded));
        assert_eq!(store.get(h), Some(&vec![1, 2, 3]));
        store.remove(h);
        assert!(store.get(h).is_none());

        let mut vfs = Vfs::new();
        vfs.mount_memory("a.txt", b"hot".to_vec());
        assert_eq!(vfs.read("a.txt"), Some(&b"hot"[..]));
    }

    #[test]
    fn scene_roundtrip_and_obj_parse() {
        let mut r = SceneRecord { name: "Player".into(), fields: BTreeMap::new() };
        r.fields.insert("hp".into(), ReflectValue::Int(100));
        r.fields.insert("pos".into(), ReflectValue::Vec3(Vec3::new(1.0, 2.0, 3.0)));
        let txt = serialize_scene(&[r.clone()]);
        assert_eq!(deserialize_scene(&txt).unwrap(), vec![r]);

        let obj = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n";
        let mut m = parse_obj(obj).unwrap();
        assert_eq!(m.indices.len(), 6);
        optimize_vertex_fetch(&mut m);
        assert_eq!(m.positions.len(), 4);
    }
}

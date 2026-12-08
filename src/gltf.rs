//! Parser glTF 2.0 / GLB completo em Rust puro (`std`-only, zero crates):
//! - Parser JSON recursivo completo (`JsonValue`: Null/Bool/Num/Str/Array/Object)
//! - Decoder Base64 (RFC 4648) para data URIs `data:application/octet-stream;base64,...`
//! - Leitor de container binário GLB (`glTF` magic `0x46546C67`, chunks JSON + BIN)
//! - Extração de `bufferViews`, `accessors` (`f32`/`u16`/`u32`), `meshes` → `StaticMesh` e `PbrMaterial`.

use crate::assets::{compute_smooth_normals, StaticMesh};
use crate::math::{Vec2, Vec3};
use crate::pbr3d::PbrMaterial;
use std::collections::BTreeMap;

// ---------- Parser JSON Puro Rust ----------

#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(m) => m.get(key),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_usize(&self) -> Option<usize> {
        self.as_f64().map(|n| n as usize)
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }
    fn parse_val(&mut self) -> Result<JsonValue, &'static str> {
        match self.peek().ok_or("json eof")? {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JsonValue::String),
            b't' => self.expect_kw(b"true").map(|_| JsonValue::Bool(true)),
            b'f' => self.expect_kw(b"false").map(|_| JsonValue::Bool(false)),
            b'n' => self.expect_kw(b"null").map(|_| JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => Err("json token invalido"),
        }
    }
    fn expect_kw(&mut self, kw: &[u8]) -> Result<(), &'static str> {
        let end = self.pos.checked_add(kw.len()).ok_or("json keyword overflow")?;
        if self.bytes.get(self.pos..end) == Some(kw) {
            self.pos = end;
            Ok(())
        } else {
            Err("json keyword")
        }
    }
    fn parse_str(&mut self) -> Result<String, &'static str> {
        self.pos += 1; // '"'
        let mut s = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(s),
                b'\\' => {
                    let esc = *self.bytes.get(self.pos).ok_or("json escape eof")?;
                    self.pos += 1;
                    match esc {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        _ => s.push(esc as char),
                    }
                }
                _ => s.push(b as char),
            }
        }
        Err("json string nao fechada")
    }
    fn parse_num(&mut self) -> Result<JsonValue, &'static str> {
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let num_bytes = self.bytes.get(start..self.pos).ok_or("json num slice")?;
        let s = std::str::from_utf8(num_bytes).map_err(|_| "json num utf8")?;
        s.parse::<f64>().map(JsonValue::Number).map_err(|_| "json num")
    }
    fn parse_arr(&mut self) -> Result<JsonValue, &'static str> {
        self.pos += 1; // '['
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(out));
        }
        loop {
            out.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(out));
                }
                _ => return Err("json array"),
            }
        }
    }
    fn parse_obj(&mut self) -> Result<JsonValue, &'static str> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err("json key");
            }
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err("json :");
            }
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err("json obj"),
            }
        }
    }
}

pub fn parse_json(src: &str) -> Result<JsonValue, &'static str> {
    let mut p = JsonParser { bytes: src.as_bytes(), pos: 0 };
    p.parse_val()
}

// ---------- Decoder Base64 ----------

pub fn decode_base64(input: &str) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut vals = [0u8; 4];
    let mut n = 0usize;
    let mut pads = 0usize;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                pads += 1;
                0
            }
            _ => return Err("base64 invalido"),
        };
        vals[n] = v;
        n += 1;
        if n == 4 {
            out.push((vals[0] << 2) | (vals[1] >> 4));
            if pads < 2 {
                out.push((vals[1] << 4) | (vals[2] >> 2));
            }
            if pads < 1 {
                out.push((vals[2] << 6) | vals[3]);
            }
            n = 0;
            pads = 0;
        }
    }
    Ok(out)
}

// ---------- glTF 2.0 / GLB Loader ----------

#[derive(Clone, Debug)]
pub struct GltfAsset {
    pub meshes: Vec<StaticMesh>,
    pub materials: Vec<PbrMaterial>,
}

/// Constrói um arquivo binário GLB 2.0 válido a partir de JSON + buffer BIN (útil p/ export/testes).
pub fn pack_glb(json_str: &str, bin: &[u8]) -> Vec<u8> {
    let mut j = json_str.as_bytes().to_vec();
    while j.len() % 4 != 0 {
        j.push(b' ');
    }
    let mut b = bin.to_vec();
    while b.len() % 4 != 0 {
        b.push(0);
    }
    let total = 12 + 8 + j.len() + if b.is_empty() { 0 } else { 8 + b.len() };
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(j.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(&j);
    if !b.is_empty() {
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
        out.extend_from_slice(&b);
    }
    out
}

fn read_u32_le(s: &[u8], off: usize) -> Result<u32, &'static str> {
    let end = off.checked_add(4).ok_or("u32 offset overflow")?;
    let b: [u8; 4] = s
        .get(off..end)
        .ok_or("buffer truncado (u32)")?
        .try_into()
        .map_err(|_| "buffer truncado (u32)")?;
    Ok(u32::from_le_bytes(b))
}

fn read_u16_le(s: &[u8], off: usize) -> Result<u16, &'static str> {
    let end = off.checked_add(2).ok_or("u16 offset overflow")?;
    let b: [u8; 2] = s
        .get(off..end)
        .ok_or("buffer truncado (u16)")?
        .try_into()
        .map_err(|_| "buffer truncado (u16)")?;
    Ok(u16::from_le_bytes(b))
}

fn read_f32_le(s: &[u8], off: usize) -> Result<f32, &'static str> {
    let end = off.checked_add(4).ok_or("f32 offset overflow")?;
    let b: [u8; 4] = s
        .get(off..end)
        .ok_or("buffer truncado (f32)")?
        .try_into()
        .map_err(|_| "buffer truncado (f32)")?;
    Ok(f32::from_le_bytes(b))
}

/// Carrega container binário GLB 2.0.
pub fn parse_glb(bytes: &[u8]) -> Result<GltfAsset, &'static str> {
    if bytes.len() < 20 {
        return Err("glb curto");
    }
    let magic = read_u32_le(bytes, 0)?;
    let version = read_u32_le(bytes, 4)?;
    if magic != 0x46546C67 || version != 2 {
        return Err("glb cabecalho invalido");
    }
    let mut pos = 12usize;
    let mut json_chunk: Option<&str> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    while pos.checked_add(8).is_some_and(|end| end <= bytes.len()) {
        let clen = read_u32_le(bytes, pos)? as usize;
        let ctype = read_u32_le(bytes, pos + 4)?;
        let data_start = pos + 8;
        let data_end = data_start.checked_add(clen).ok_or("glb chunk overflow")?;
        let data = bytes.get(data_start..data_end).ok_or("glb chunk truncado")?;
        if ctype == 0x4E4F534A {
            json_chunk = Some(std::str::from_utf8(data).map_err(|_| "glb json utf8")?);
        } else if ctype == 0x004E4942 {
            bin_chunk = Some(data);
        }
        pos = data_end;
    }
    let json = json_chunk.ok_or("glb sem chunk JSON")?;
    parse_gltf_json(json, bin_chunk)
}

/// Carrega glTF 2.0 JSON (suporta data URI Base64 ou buffer BIN externo/embutido).
pub fn parse_gltf_json(json_src: &str, embedded_bin: Option<&[u8]>) -> Result<GltfAsset, &'static str> {
    let root = parse_json(json_src)?;
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    if let Some(bufs) = root.get("buffers").and_then(JsonValue::as_array) {
        for (i, b) in bufs.iter().enumerate() {
            if let Some(uri) = b.get("uri").and_then(JsonValue::as_str) {
                if let Some((_, b64)) = uri.split_once("base64,") {
                    buffers.push(decode_base64(b64)?);
                } else {
                    buffers.push(Vec::new());
                }
            } else if i == 0 {
                buffers.push(embedded_bin.unwrap_or(&[]).to_vec());
            } else {
                buffers.push(Vec::new());
            }
        }
    }

    let views = root.get("bufferViews").and_then(JsonValue::as_array).unwrap_or(&[]);
    let accessors = root.get("accessors").and_then(JsonValue::as_array).unwrap_or(&[]);

    let read_accessor = |acc_idx: usize| -> Result<(&[u8], usize, usize, usize), &'static str> {
        let acc = accessors.get(acc_idx).ok_or("accessor invalido")?;
        let bv_idx = acc.get("bufferView").and_then(JsonValue::as_usize).ok_or("bufferView")?;
        let bv = views.get(bv_idx).ok_or("bv invalido")?;
        let buf_i = bv.get("buffer").and_then(JsonValue::as_usize).unwrap_or(0);
        let bv_off = bv.get("byteOffset").and_then(JsonValue::as_usize).unwrap_or(0);
        let acc_off = acc.get("byteOffset").and_then(JsonValue::as_usize).unwrap_or(0);
        let count = acc.get("count").and_then(JsonValue::as_usize).ok_or("count")?;
        let comp = acc.get("componentType").and_then(JsonValue::as_usize).ok_or("componentType")?;
        let stride = bv.get("byteStride").and_then(JsonValue::as_usize).unwrap_or(0);
        let start = bv_off.checked_add(acc_off).ok_or("accessor offset overflow")?;
        let buf = buffers.get(buf_i).ok_or("buffer invalido")?;
        let slice = buf.get(start..).ok_or("accessor out of bounds")?;
        Ok((slice, count, comp, stride))
    };

    let mut materials = Vec::new();
    if let Some(mats) = root.get("materials").and_then(JsonValue::as_array) {
        for m in mats {
            let mut mat = PbrMaterial::default();
            if let Some(pbr) = m.get("pbrMetallicRoughness") {
                if let Some(c) = pbr.get("baseColorFactor").and_then(JsonValue::as_array) {
                    if let (Some(r), Some(g), Some(b)) = (c.first(), c.get(1), c.get(2)) {
                        mat.albedo = Vec3::new(
                            r.as_f64().unwrap_or(1.0) as f32,
                            g.as_f64().unwrap_or(1.0) as f32,
                            b.as_f64().unwrap_or(1.0) as f32,
                        );
                    }
                }
                if let Some(met) = pbr.get("metallicFactor").and_then(JsonValue::as_f64) {
                    mat.metallic = met as f32;
                }
                if let Some(rgh) = pbr.get("roughnessFactor").and_then(JsonValue::as_f64) {
                    mat.roughness = rgh as f32;
                }
            }
            materials.push(mat);
        }
    }

    let mut meshes = Vec::new();
    if let Some(ms) = root.get("meshes").and_then(JsonValue::as_array) {
        for m in ms {
            let Some(prims) = m.get("primitives").and_then(JsonValue::as_array) else { continue };
            for prim in prims {
                let mut sm = StaticMesh::default();
                let attrs = prim.get("attributes").ok_or("attributes")?;
                if let Some(pi) = attrs.get("POSITION").and_then(JsonValue::as_usize) {
                    let (s, cnt, _, stride) = read_accessor(pi)?;
                    let step = stride.max(12);
                    for i in 0..cnt {
                        let o = i.checked_mul(step).ok_or("position offset overflow")?;
                        let x = read_f32_le(s, o)?;
                        let y = read_f32_le(s, o.checked_add(4).ok_or("position offset overflow")?)?;
                        let z = read_f32_le(s, o.checked_add(8).ok_or("position offset overflow")?)?;
                        sm.positions.push(Vec3::new(x, y, z));
                    }
                }
                if let Some(ni) = attrs.get("NORMAL").and_then(JsonValue::as_usize) {
                    let (s, cnt, _, stride) = read_accessor(ni)?;
                    let step = stride.max(12);
                    for i in 0..cnt {
                        let o = i.checked_mul(step).ok_or("normal offset overflow")?;
                        let x = read_f32_le(s, o)?;
                        let y = read_f32_le(s, o.checked_add(4).ok_or("normal offset overflow")?)?;
                        let z = read_f32_le(s, o.checked_add(8).ok_or("normal offset overflow")?)?;
                        sm.normals.push(Vec3::new(x, y, z));
                    }
                }
                if let Some(ti) = attrs.get("TEXCOORD_0").and_then(JsonValue::as_usize) {
                    let (s, cnt, _, stride) = read_accessor(ti)?;
                    let step = stride.max(8);
                    for i in 0..cnt {
                        let o = i.checked_mul(step).ok_or("texcoord offset overflow")?;
                        let u = read_f32_le(s, o)?;
                        let v = read_f32_le(s, o.checked_add(4).ok_or("texcoord offset overflow")?)?;
                        sm.uvs.push(Vec2::new(u, v));
                    }
                }
                if let Some(ii) = prim.get("indices").and_then(JsonValue::as_usize) {
                    let (s, cnt, comp, _) = read_accessor(ii)?;
                    for i in 0..cnt {
                        let idx = match comp {
                            5123 => {
                                let o = i.checked_mul(2).ok_or("index u16 overflow")?;
                                read_u16_le(s, o)? as u32
                            }
                            5125 => {
                                let o = i.checked_mul(4).ok_or("index u32 overflow")?;
                                read_u32_le(s, o)?
                            }
                            5121 => *s.get(i).ok_or("index u8 truncado")? as u32,
                            _ => return Err("index componentType"),
                        };
                        sm.indices.push(idx);
                    }
                } else {
                    sm.indices = (0..sm.positions.len() as u32).collect();
                }
                if sm.normals.is_empty() {
                    compute_smooth_normals(&mut sm);
                }
                meshes.push(sm);
            }
        }
    }

    Ok(GltfAsset { meshes, materials })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glb_roundtrip_parses_mesh_and_pbr_material() {
        let mut bin = Vec::new();
        for f in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        for i in [0u16, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let json = r#"{
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 42}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 6}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.9, 0.2, 0.1, 1.0], "metallicFactor": 0.8, "roughnessFactor": 0.25}}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}]
        }"#;
        let glb = pack_glb(json, &bin);
        let asset = parse_glb(&glb).unwrap();
        assert_eq!(asset.meshes.len(), 1);
        assert_eq!(asset.meshes[0].positions.len(), 3);
        assert_eq!(asset.meshes[0].indices, vec![0, 1, 2]);
        assert_eq!(asset.materials.len(), 1);
        assert!((asset.materials[0].metallic - 0.8).abs() < 1e-5);
        assert_eq!(decode_base64("T1dO").unwrap(), b"OWN");
    }

    #[test]
    fn corrupt_or_truncated_glb_never_panics() {
        // Empty and short slices
        assert!(parse_glb(&[]).is_err());
        assert!(parse_glb(&[0u8; 19]).is_err());
        assert!(parse_glb(&[0xFFu8; 64]).is_err());

        // Truncated BIN buffer with large accessor count
        let json_trunc_pos = r#"{
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 4}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 4}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 100, "type": "VEC3"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]
        }"#;
        let glb_trunc_pos = pack_glb(json_trunc_pos, &[0u8; 4]);
        assert!(parse_glb(&glb_trunc_pos).is_err());

        // Truncated NORMAL, TEXCOORD_0, and indices (u16, u32, u8)
        for comp in [5121usize, 5123, 5125] {
            let json_trunc_idx = format!(
                r#"{{
                    "asset": {{"version": "2.0"}},
                    "buffers": [{{"byteLength": 12}}],
                    "bufferViews": [
                        {{"buffer": 0, "byteOffset": 0, "byteLength": 12}},
                        {{"buffer": 0, "byteOffset": 12, "byteLength": 0}}
                    ],
                    "accessors": [
                        {{"bufferView": 0, "componentType": 5126, "count": 1, "type": "VEC3"}},
                        {{"bufferView": 1, "componentType": {comp}, "count": 10, "type": "SCALAR"}}
                    ],
                    "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1}}]}}]
                }}"#
            );
            let glb_idx = pack_glb(&json_trunc_idx, &[0u8; 12]);
            assert!(parse_glb(&glb_idx).is_err());
        }

        // Every prefix truncation of a valid GLB
        let valid_json = r#"{
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 12}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 12}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 1, "type": "VEC3"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]
        }"#;
        let valid_glb = pack_glb(valid_json, &[0u8; 12]);
        for cut in 0..valid_glb.len() {
            let _ = parse_glb(&valid_glb[..cut]);
        }
    }
}

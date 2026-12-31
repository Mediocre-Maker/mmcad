//! Part-preserving `.glb` reader.
//!
//! `mmcad_core::import` merges a file into one mesh and keeps material names only. Region compare
//! needs node, mesh and material names per primitive, so this reader keeps them apart. Coordinates
//! follow the same Y-up to Z-up rule as the core importer.

use mmcad_core::math::Vec3;
use serde_json::Value;
use std::collections::HashMap;
use std::rc::Rc;

// glTF lets many nodes share one mesh, skin or accessor, so a small file can describe a huge
// scene. These limits are on what the file expands to, and are checked before anything is copied.
const MAX_BYTES: usize = 256 * 1024 * 1024;
const MAX_JSON_BYTES: usize = 32 * 1024 * 1024;
const MAX_TRIS: usize = 2_000_000;
const MAX_VERTS: usize = 4_000_000;
const MAX_PARTS: usize = 100_000;
const MAX_JOINTS: usize = 500_000;
const MAX_JOINT_SETS: usize = 4;
const MAX_NAME_BYTES: usize = 4096;

type Mat4 = [[f64; 4]; 4];

const IDENTITY: Mat4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// One glTF primitive placed in the world, with the names it can be selected by.
pub struct Part {
    pub material: Rc<str>,
    pub mesh: Rc<str>,
    pub node: Rc<str>,
    /// Only vertices that belong to a triangle.
    pub verts: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
}

pub struct Model {
    pub parts: Vec<Part>,
    /// Named nodes with their world position (for `measure: {from, to}`).
    pub nodes: Vec<(Rc<str>, Vec3)>,
}

impl Model {
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut hi = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for p in &self.parts {
            for v in &p.verts {
                lo = Vec3::new(lo.x.min(v.x), lo.y.min(v.y), lo.z.min(v.z));
                hi = Vec3::new(hi.x.max(v.x), hi.y.max(v.y), hi.z.max(v.z));
            }
        }
        (lo, hi)
    }
}

fn mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut m = [[0.0; 4]; 4];
    for (r, row) in m.iter_mut().enumerate() {
        for (c, out) in row.iter_mut().enumerate() {
            *out = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
        }
    }
    m
}

fn apply(m: &Mat4, p: [f64; 3]) -> [f64; 3] {
    let f = |r: usize| m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3];
    [f(0), f(1), f(2)]
}

fn column_major(a: &[f64]) -> Mat4 {
    let mut m = IDENTITY;
    for c in 0..4 {
        for r in 0..4 {
            m[r][c] = a[c * 4 + r];
        }
    }
    m
}

fn floats<const N: usize>(node: &Value, key: &str, default: [f64; N]) -> Result<[f64; N], String> {
    let Some(v) = node.get(key) else { return Ok(default) };
    let a = v.as_array().filter(|a| a.len() == N).ok_or_else(|| format!("node '{key}' must hold {N} numbers"))?;
    let mut out = default;
    for (o, x) in out.iter_mut().zip(a) {
        *o = x.as_f64().ok_or_else(|| format!("node '{key}' must hold {N} numbers"))?;
    }
    Ok(out)
}

fn local_matrix(node: &Value) -> Result<Mat4, String> {
    if node.get("matrix").is_some() {
        return Ok(column_major(&floats::<16>(node, "matrix", [0.0; 16])?));
    }
    let t = floats(node, "translation", [0.0; 3])?;
    let s = floats(node, "scale", [1.0; 3])?;
    let q = floats(node, "rotation", [0.0, 0.0, 0.0, 1.0])?;
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n < 1e-12 {
        return Err("node 'rotation' has zero length".into());
    }
    let [x, y, z, w] = [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
    let r = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ];
    let mut m = IDENTITY;
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = r[i][j] * s[j];
        }
        m[i][3] = t[i];
    }
    Ok(m)
}

/// An optional index or count. Negative, fractional and non-numeric values are errors.
fn index(v: &Value, key: &str) -> Result<Option<usize>, String> {
    v.get(key).map(|x| whole(x, key)).transpose()
}

fn whole(x: &Value, key: &str) -> Result<usize, String> {
    let n = x.as_u64().and_then(|n| usize::try_from(n).ok());
    n.ok_or_else(|| format!("'{key}' must be a non-negative integer"))
}

fn list<'a>(v: &'a Value, key: &str) -> Result<&'a [Value], String> {
    match v.get(key) {
        None => Ok(&[]),
        Some(a) => a.as_array().map(Vec::as_slice).ok_or_else(|| format!("'{key}' must be an array")),
    }
}

fn indices(v: &Value, key: &str) -> Result<Vec<usize>, String> {
    list(v, key)?.iter().map(|x| whole(x, key)).collect()
}

fn name(v: &Value) -> Result<Rc<str>, String> {
    let s = v.get("name").and_then(Value::as_str).unwrap_or("");
    if s.len() > MAX_NAME_BYTES {
        return Err(format!("a name is longer than {MAX_NAME_BYTES} bytes"));
    }
    Ok(s.into())
}

/// Checked view of one accessor. Nothing is decoded until elements are asked for.
struct Accessor<'a> {
    bytes: &'a [u8],
    count: usize,
    stride: usize,
    comps: usize,
    width: usize,
    ctype: usize,
    norm: bool,
}

impl Accessor<'_> {
    fn at(&self, element: usize, comp: usize) -> &[u8] {
        &self.bytes[element * self.stride + comp * self.width..]
    }

    /// Unsigned integers, for vertex and joint indices.
    fn uint(&self, element: usize, comp: usize) -> u32 {
        let b = self.at(element, comp);
        match self.width {
            1 => b[0] as u32,
            2 => u16::from_le_bytes([b[0], b[1]]) as u32,
            _ => le_u32(b, 0),
        }
    }

    /// Numbers of the chosen elements, applying `normalized`.
    fn floats(&self, elements: impl Iterator<Item = usize>) -> Result<Vec<f64>, String> {
        let mut out = Vec::with_capacity(elements.size_hint().0 * self.comps);
        for e in elements {
            for c in 0..self.comps {
                let b = self.at(e, c);
                let (v, max) = match self.ctype {
                    5120 => (b[0] as i8 as f64, 127.0),
                    5121 => (b[0] as f64, 255.0),
                    5122 => (i16::from_le_bytes([b[0], b[1]]) as f64, 32767.0),
                    5123 => (u16::from_le_bytes([b[0], b[1]]) as f64, 65535.0),
                    5125 => (le_u32(b, 0) as f64, 1.0),
                    _ => (f32::from_bits(le_u32(b, 0)) as f64, 1.0),
                };
                let v = if self.norm { (v / max).max(-1.0) } else { v };
                if !v.is_finite() {
                    return Err("an accessor holds a non-finite number".into());
                }
                out.push(v);
            }
        }
        Ok(out)
    }
}

struct Doc<'a> {
    json: Value,
    bin: &'a [u8],
}

fn le_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

impl<'a> Doc<'a> {
    fn open(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() > MAX_BYTES {
            return Err(format!("file exceeds {MAX_BYTES} bytes"));
        }
        if bytes.len() < 20 || &bytes[..4] != b"glTF" {
            return Err("not a binary glTF (.glb) file".into());
        }
        if le_u32(bytes, 4) != 2 {
            return Err(format!("unsupported GLB version {} (expected 2)", le_u32(bytes, 4)));
        }
        let (mut json, mut bin): (Option<&[u8]>, &[u8]) = (None, &[]);
        let mut rest = &bytes[12..];
        while rest.len() >= 8 {
            let (len, kind) = (le_u32(rest, 0) as usize, le_u32(rest, 4));
            let chunk = rest[8..].get(..len).ok_or("GLB chunk is truncated")?;
            match kind {
                0x4E4F_534A if json.is_none() => json = Some(chunk),
                0x004E_4942 if bin.is_empty() => bin = chunk,
                _ => {}
            }
            rest = &rest[8 + len..];
        }
        let json = json.ok_or("GLB has no JSON chunk")?;
        if json.len() > MAX_JSON_BYTES {
            return Err(format!("GLB JSON chunk exceeds {MAX_JSON_BYTES} bytes"));
        }
        let json: Value = serde_json::from_slice(json).map_err(|e| format!("GLB JSON: {e}"))?;
        for ext in list(&json, "extensionsRequired")? {
            let ext = ext.as_str().unwrap_or("?");
            if ext != "KHR_mesh_quantization" {
                return Err(format!("GLB requires unsupported glTF extension '{ext}'"));
            }
        }
        Ok(Self { json, bin })
    }

    fn accessor(&self, i: usize, comps: usize) -> Result<Accessor<'a>, String> {
        let acc = list(&self.json, "accessors")?.get(i).ok_or_else(|| format!("accessor {i} does not exist"))?;
        if acc.get("sparse").is_some() {
            return Err(format!("accessor {i} is sparse, which is not supported"));
        }
        let kind = acc.get("type").and_then(Value::as_str).unwrap_or("");
        let have = match kind {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            _ => 0,
        };
        if have != comps {
            return Err(format!("accessor {i} has type '{kind}', expected {comps} components"));
        }
        let ctype = index(acc, "componentType")?.unwrap_or(0);
        let width = match ctype {
            5120 | 5121 => 1usize,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            other => return Err(format!("accessor {i} has unknown componentType {other}")),
        };
        let view = index(acc, "bufferView")?.ok_or_else(|| format!("accessor {i} has no bufferView"))?;
        let view = list(&self.json, "bufferViews")?
            .get(view)
            .ok_or_else(|| format!("accessor {i} names a bufferView that does not exist"))?;
        if index(view, "buffer")?.unwrap_or(0) != 0 {
            return Err(format!("accessor {i} uses an external buffer; only the embedded one is supported"));
        }
        let count = index(acc, "count")?.unwrap_or(0);
        let elem = width * comps;
        let stride = index(view, "byteStride")?.unwrap_or(elem);
        let start = index(view, "byteOffset")?.unwrap_or(0).checked_add(index(acc, "byteOffset")?.unwrap_or(0));
        let end = (count.max(1) - 1).checked_mul(stride).and_then(|n| n.checked_add(elem)).zip(start);
        let end = end.and_then(|(n, s)| n.checked_add(s));
        let (Some(start), true) = (start, count > 0 && stride >= elem && end.is_some_and(|e| e <= self.bin.len()))
        else {
            return Err(format!("accessor {i} is empty or reaches outside the binary chunk"));
        };
        let norm = acc.get("normalized").and_then(Value::as_bool).unwrap_or(false);
        Ok(Accessor { bytes: &self.bin[start..], count, stride, comps, width, ctype, norm })
    }

    /// Accessor of vertex or joint indices.
    fn uint_accessor(&self, i: usize, comps: usize) -> Result<Accessor<'a>, String> {
        let a = self.accessor(i, comps)?;
        match a.ctype {
            5121 | 5123 | 5125 => Ok(a),
            other => Err(format!("accessor {i} holds indices, which must be unsigned integers (componentType {other})")),
        }
    }

    /// World matrix of every node reachable from the active scene, in depth-first order.
    fn world(&self) -> Result<Vec<(usize, Mat4)>, String> {
        let nodes = list(&self.json, "nodes")?;
        let scenes = list(&self.json, "scenes")?;
        let scene = index(&self.json, "scene")?;
        if scene.is_some_and(|i| i >= scenes.len()) {
            return Err("'scene' names a scene that does not exist".into());
        }
        let mut roots = scenes.get(scene.unwrap_or(0)).map_or(Ok(Vec::new()), |s| indices(s, "nodes"))?;
        if roots.is_empty() {
            let mut child = vec![false; nodes.len()];
            for n in nodes {
                for c in indices(n, "children")? {
                    if let Some(f) = child.get_mut(c) {
                        *f = true;
                    }
                }
            }
            roots = (0..nodes.len()).filter(|&i| !child[i]).collect();
        }
        let mut seen = vec![false; nodes.len()];
        let mut stack: Vec<(usize, Mat4)> = roots.into_iter().rev().map(|i| (i, IDENTITY)).collect();
        let mut out = Vec::new();
        while let Some((i, parent)) = stack.pop() {
            let node = nodes.get(i).ok_or_else(|| format!("node {i} does not exist"))?;
            if std::mem::replace(&mut seen[i], true) {
                return Err(format!("node {i} has more than one parent"));
            }
            let m = mul(&parent, &local_matrix(node)?);
            out.push((i, m));
            stack.extend(indices(node, "children")?.into_iter().rev().map(|c| (c, m)));
        }
        Ok(out)
    }

    /// Joint matrices of a skin at the pose stored in the file.
    fn joint_matrices(&self, skin: usize, world: &HashMap<usize, Mat4>) -> Result<Vec<Mat4>, String> {
        let skin = list(&self.json, "skins")?.get(skin).ok_or("mesh node names a skin that does not exist")?;
        let joints = indices(skin, "joints")?;
        let ibm = index(skin, "inverseBindMatrices")?.map(|a| self.accessor(a, 16)).transpose()?;
        if ibm.as_ref().is_some_and(|a| a.count < joints.len()) {
            return Err("skin has too few inverseBindMatrices".into());
        }
        let mut out = Vec::with_capacity(joints.len());
        for (k, j) in joints.iter().enumerate() {
            let w = world.get(j).ok_or("a skin joint is not part of the scene")?;
            out.push(match &ibm {
                None => *w,
                Some(a) => mul(w, &column_major(&a.floats(std::iter::once(k))?)),
            });
        }
        Ok(out)
    }

    /// Skinned position of the vertices `used`. glTF ignores the mesh node's own transform for a
    /// skinned mesh, so the joints alone place it.
    fn skinned(&self, prim: &Value, joints: &[Mat4], used: &[u32], count: usize, pos: &[f64], node_m: &Mat4) -> Result<Vec<[f64; 3]>, String> {
        let attrs = prim.get("attributes").unwrap_or(&Value::Null);
        let mut acc = vec![([0.0f64; 3], 0.0f64); used.len()];
        for set in 0.. {
            let (Some(j), Some(w)) = (index(attrs, &format!("JOINTS_{set}"))?, index(attrs, &format!("WEIGHTS_{set}"))?)
            else {
                if set == 0 {
                    return Err("a skinned mesh has no JOINTS_0 / WEIGHTS_0".into());
                }
                break;
            };
            if set == MAX_JOINT_SETS {
                return Err(format!("more than {MAX_JOINT_SETS} JOINTS / WEIGHTS sets are not supported"));
            }
            let (j, w) = (self.uint_accessor(j, 4)?, self.accessor(w, 4)?);
            if j.count != count || w.count != count {
                return Err("JOINTS / WEIGHTS count differs from POSITION".into());
            }
            let weights = w.floats(used.iter().map(|&v| v as usize))?;
            for (k, &w) in weights.iter().enumerate().filter(|(_, w)| **w > 0.0) {
                let v = k / 4;
                let m = joints.get(j.uint(used[v] as usize, k % 4) as usize).ok_or("JOINTS index is out of range")?;
                let p = apply(m, [pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]]);
                acc[v].0.iter_mut().zip(p).for_each(|(a, p)| *a += p * w);
                acc[v].1 += w;
            }
        }
        // A vertex without any weight has no defined pose; leave it where its node puts it.
        let place = |(v, (p, w)): (usize, ([f64; 3], f64))| match w > 0.0 {
            true => [p[0] / w, p[1] / w, p[2] / w],
            false => apply(node_m, [pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]]),
        };
        Ok(acc.into_iter().enumerate().map(place).collect())
    }
}

/// Number of triangles that `corners` vertices make in a glTF mode (4 list, 5 strip, 6 fan).
fn triangle_count(mode: usize, corners: usize) -> usize {
    if mode == 4 { corners / 3 } else { corners.saturating_sub(2) }
}

fn triangles(mode: usize, idx: &[u32]) -> Vec<[u32; 3]> {
    match mode {
        4 => idx.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
        5 => idx.windows(3).map(|t| [t[0], t[1], t[2]]).collect(),
        _ => idx.windows(2).skip(1).map(|t| [idx[0], t[0], t[1]]).collect(),
    }
}

/// Add to a running total and fail once it passes `max`.
fn grow(total: &mut usize, by: usize, max: usize, what: &str) -> Result<(), String> {
    *total = total.saturating_add(by);
    if *total > max { Err(format!("file expands to more than {max} {what}")) } else { Ok(()) }
}

pub fn read(bytes: &[u8]) -> Result<Model, String> {
    let doc = Doc::open(bytes)?;
    let nodes = list(&doc.json, "nodes")?;
    let meshes = list(&doc.json, "meshes")?;
    let names = |key: &str| list(&doc.json, key)?.iter().map(name).collect::<Result<Vec<_>, _>>();
    let (node_names, mesh_names, material_names) = (names("nodes")?, names("meshes")?, names("materials")?);
    let unnamed: Rc<str> = "".into();

    // Same rule as mmcad_core::import: glTF is Y-up, except for early mmcad exports without the flag.
    let asset = doc.json.get("asset");
    let flag = asset.and_then(|a| a.get("extras")).and_then(|e| e.get("mmcad_yup")).and_then(Value::as_bool);
    let generator = asset.and_then(|a| a.get("generator")).and_then(Value::as_str).unwrap_or("");
    let yup = flag.unwrap_or(!(generator.starts_with("mmcad-core 0.2") || generator.starts_with("mmcad-core 0.4")));
    let place = |p: [f64; 3]| if yup { Vec3::new(p[0], -p[2], p[1]) } else { Vec3::new(p[0], p[1], p[2]) };

    let mut model = Model { parts: Vec::new(), nodes: Vec::new() };
    let placed_nodes = doc.world()?;
    let mut uses: Vec<(Option<usize>, usize, Mat4)> = Vec::new();
    for &(i, m) in &placed_nodes {
        if !node_names[i].is_empty() {
            model.nodes.push((node_names[i].clone(), place([m[0][3], m[1][3], m[2][3]])));
        }
        if let Some(mesh) = index(&nodes[i], "mesh")? {
            uses.push((Some(i), mesh, m));
        }
    }
    if nodes.is_empty() {
        uses = (0..meshes.len()).map(|i| (None, i, IDENTITY)).collect();
    }
    let world: HashMap<usize, Mat4> = placed_nodes.into_iter().collect();

    let mut skins: HashMap<usize, Vec<Mat4>> = HashMap::new();
    let (mut n_parts, mut n_tris, mut n_verts, mut n_joints) = (0, 0, 0, 0);
    for (node_i, mesh_i, m) in uses {
        let node = node_i.map_or(&Value::Null, |i| &nodes[i]);
        let mesh = meshes.get(mesh_i).ok_or_else(|| format!("mesh {mesh_i} does not exist"))?;
        let at = |e: String| format!("mesh '{}': {e}", mesh_names[mesh_i]);
        if node.get("extensions").is_some_and(|e| e.get("EXT_mesh_gpu_instancing").is_some()) {
            return Err(at("EXT_mesh_gpu_instancing is not supported".into()));
        }
        let weights = node.get("weights").or_else(|| mesh.get("weights"));
        if weights.and_then(Value::as_array).is_some_and(|w| w.iter().any(|x| x.as_f64() != Some(0.0))) {
            return Err(at("non-zero default morph weights are not supported yet".into()));
        }
        let skin = index(node, "skin")?;
        if let Some(s) = skin.filter(|s| !skins.contains_key(s)) {
            let mats = doc.joint_matrices(s, &world).map_err(at)?;
            grow(&mut n_joints, mats.len(), MAX_JOINTS, "skin joints")?;
            skins.insert(s, mats);
        }
        for prim in list(mesh, "primitives")? {
            grow(&mut n_parts, 1, MAX_PARTS, "mesh parts")?;
            let mode = index(prim, "mode")?.unwrap_or(4);
            match mode {
                0..=3 => continue, // points and lines have no surface
                4..=6 => {}
                other => return Err(at(format!("unknown primitive mode {other}"))),
            }
            let pos = index(prim.get("attributes").unwrap_or(&Value::Null), "POSITION")?;
            let pos = doc.accessor(pos.ok_or_else(|| at("no POSITION".into()))?, 3).map_err(at)?;
            let idx = index(prim, "indices")?.map(|a| doc.uint_accessor(a, 1)).transpose().map_err(at)?;
            let corners = idx.as_ref().map_or(pos.count, |a| a.count);
            grow(&mut n_tris, triangle_count(mode, corners), MAX_TRIS, "triangles")?;
            let mut tris = match &idx {
                Some(a) => triangles(mode, &(0..corners).map(|i| a.uint(i, 0)).collect::<Vec<_>>()),
                None => triangles(mode, &(0..corners as u32).collect::<Vec<_>>()),
            };
            // Keep the vertices the triangles use, not the whole (possibly shared) accessor.
            let mut used: Vec<u32> = tris.iter().flatten().copied().collect();
            used.sort_unstable();
            used.dedup();
            let Some(&last) = used.last() else { continue };
            if last as usize >= pos.count {
                return Err(at("an index is larger than the vertex count".into()));
            }
            grow(&mut n_verts, used.len(), MAX_VERTS, "vertices")?;
            for i in tris.iter_mut().flatten() {
                *i = used.partition_point(|u| u < i) as u32;
            }
            let count = pos.count;
            let pos = pos.floats(used.iter().map(|&v| v as usize)).map_err(at)?;
            let placed: Vec<[f64; 3]> = match skin.map(|s| &skins[&s]) {
                Some(joints) => doc.skinned(prim, joints, &used, count, &pos, &m).map_err(at)?,
                None => pos.chunks_exact(3).map(|p| apply(&m, [p[0], p[1], p[2]])).collect(),
            };
            let material = match index(prim, "material")? {
                Some(i) => material_names.get(i).ok_or_else(|| at(format!("material {i} does not exist")))?,
                None => &unnamed,
            };
            model.parts.push(Part {
                material: material.clone(),
                mesh: mesh_names[mesh_i].clone(),
                node: node_i.map_or(&unnamed, |i| &node_names[i]).clone(),
                verts: placed.into_iter().map(place).collect(),
                tris,
            });
        }
    }
    if model.parts.is_empty() {
        return Err("file has no triangles".into());
    }
    Ok(model)
}

#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod common;

#[cfg(test)]
mod tests {
    use super::common::{cuboid, glb_with};
    use serde_json::json;

    /// Many nodes share a mesh with many vertices but one triangle.
    #[test]
    fn only_vertices_of_triangles_are_kept() {
        let mut s = cuboid("box", [0.0; 3], [1.0; 3]);
        s.verts = vec![[0.0; 3]; 1000];
        s.verts[7] = [1.0, 0.0, 0.0];
        s.verts[999] = [0.0, 0.0, 1.0];
        s.tris = vec![[999, 0, 7]];
        let file = glb_with(&[s], |doc, _| {
            doc["nodes"] = json!(vec![json!({ "mesh": 0 }); 50]);
            doc["scenes"][0]["nodes"] = json!((0..50).collect::<Vec<_>>());
        });
        let model = super::read(&file).unwrap();
        assert_eq!(model.parts.len(), 50);
        for p in &model.parts {
            assert_eq!((p.verts.len(), p.tris[0]), (3, [2, 0, 1]));
            assert_eq!((p.verts[1].x, p.verts[2].z), (1.0, 1.0));
        }
    }
}

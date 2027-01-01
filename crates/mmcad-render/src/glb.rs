//! Part-preserving `.glb` reader.
//!
//! `mmcad_core::import` merges a file into one mesh and keeps material names only. Region compare
//! needs node, mesh and material names per primitive, so this reader keeps them apart. Coordinates
//! follow the same Y-up to Z-up rule as the core importer.

use mmcad_core::math::Vec3;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

// glTF lets many nodes share one mesh, skin or accessor, so a small file can describe a huge
// scene. These limits are on what the file expands to, and are checked before anything is copied.
const MAX_BYTES: usize = 256 * 1024 * 1024;
const MAX_JSON_BYTES: usize = 32 * 1024 * 1024;
const MAX_TRIS: usize = 2_000_000;
const MAX_VERTS: usize = 4_000_000;
const MAX_PARTS: usize = 100_000;
const MAX_MORPH_VERTS: usize = 16_000_000;
const MAX_JOINTS: usize = 500_000;
const MAX_JOINT_SETS: usize = 4;
const MAX_NAME_BYTES: usize = 4096;

type Mat4 = [[f64; 4]; 4];

const IDENTITY: Mat4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// A morph target (shape key) of one part.
pub struct Morph {
    pub name: Arc<str>,
    /// Weight stored in the file.
    weight: f64,
    /// Vertices that move, and how far at weight 1.
    moves: Vec<(u32, [f32; 3])>,
}

impl Morph {
    /// Number of vertices that move.
    pub fn len(&self) -> usize {
        self.moves.len()
    }
}

/// What a part looks like. Read only for drawing; compare works on positions alone.
#[derive(Default)]
pub struct Surface {
    /// Unit normals in the world, for the pose stored in the file.
    pub normals: Vec<[f32; 3]>,
    /// `COLOR_0`, linear, one per vertex. Empty if the file has none.
    pub colors: Vec<[f32; 4]>,
    /// `TEXCOORD_0`, one per vertex. Empty if the file has none.
    pub uvs: Vec<[f32; 2]>,
    /// Linear base colour of the material.
    pub base: [f32; 3],
    /// Position in `Model::images`.
    pub image: Option<usize>,
}

/// One glTF primitive placed in the world, with the names it can be selected by.
pub struct Part {
    pub material: Arc<str>,
    pub mesh: Arc<str>,
    pub node: Arc<str>,
    /// Only vertices that belong to a triangle, with the morph weights stored in the file.
    pub verts: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
    pub morphs: Vec<Morph>,
    pub surface: Option<Surface>,
}

impl Part {
    /// Vertices with other morph weights. A morph that `weight` does not know keeps its own.
    pub fn posed(&self, weight: impl Fn(&str) -> Option<f64>) -> Cow<'_, [Vec3]> {
        let mut out = Cow::Borrowed(self.verts.as_slice());
        for m in &self.morphs {
            let by = weight(&m.name).map_or(0.0, |w| w - m.weight);
            if by != 0.0 {
                move_by(out.to_mut(), &m.moves, by);
            }
        }
        out
    }
}

fn move_by(verts: &mut [Vec3], moves: &[(u32, [f32; 3])], by: f64) {
    for &(i, [x, y, z]) in moves {
        let v = &mut verts[i as usize];
        *v = *v + Vec3::new(x as f64, y as f64, z as f64) * by;
    }
}

pub struct Model {
    pub parts: Vec<Part>,
    /// Named nodes with their world position (for `measure: {from, to}`).
    pub nodes: Vec<(Arc<str>, Vec3)>,
    /// Encoded pictures that surfaces use, and what they hold ("image/png").
    pub images: Vec<(String, Vec<u8>)>,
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

fn name(v: &Value) -> Result<Arc<str>, String> {
    checked_name(v.get("name").and_then(Value::as_str).unwrap_or(""))
}

/// Exporters keep the names of morph targets in `extras.targetNames`. Without them a target is
/// called by its position: "0", "1", ...
fn target_name(names: &Value, k: usize) -> Result<Arc<str>, String> {
    match names.get(k).and_then(Value::as_str) {
        Some(s) => checked_name(s),
        None => Ok(k.to_string().into()),
    }
}

fn checked_name(s: &str) -> Result<Arc<str>, String> {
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
    sparse: Option<Box<Sparse<'a>>>,
}

/// Elements that replace those of the accessor they belong to.
struct Sparse<'a> {
    at: Accessor<'a>,
    values: Accessor<'a>,
}

impl Sparse<'_> {
    /// Position of `element` in the list of replaced elements, which is sorted.
    fn find(&self, element: usize) -> Option<usize> {
        let (mut lo, mut hi) = (0, self.at.count);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if (self.at.uint(mid, 0) as usize) < element { lo = mid + 1 } else { hi = mid }
        }
        (lo < self.at.count && self.at.uint(lo, 0) as usize == element).then_some(lo)
    }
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
            let (from, e) = match self.sparse.as_deref().and_then(|s| Some((&s.values, s.find(e)?))) {
                Some(replaced) => replaced,
                // Without data of its own, a sparse accessor starts from zeros.
                None if self.bytes.is_empty() => {
                    out.resize(out.len() + self.comps, 0.0);
                    continue;
                }
                None => (self, e),
            };
            for c in 0..self.comps {
                let b = from.at(e, c);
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
        let norm = acc.get("normalized").and_then(Value::as_bool).unwrap_or(false);
        let count = index(acc, "count")?.unwrap_or(0);
        let mut out = match (acc.get("bufferView"), acc.get("sparse")) {
            (None, Some(_)) => Accessor { bytes: &[], count, stride: 0, comps, width: 0, ctype, norm, sparse: None },
            _ => self.elements(acc, count, comps, ctype, norm).map_err(|e| format!("accessor {i} {e}"))?,
        };
        if let Some(sparse) = acc.get("sparse") {
            let at = |e: String| format!("accessor {i}, sparse part, {e}");
            let part = |key: &str| sparse.get(key).unwrap_or(&Value::Null);
            let changed = index(sparse, "count")?.unwrap_or(0);
            let kind = index(part("indices"), "componentType")?.unwrap_or(0);
            let list = self.elements(part("indices"), changed, 1, kind, false).map_err(at)?;
            let values = self.elements(part("values"), changed, comps, ctype, norm).map_err(at)?;
            let sorted = (1..changed).all(|k| list.uint(k - 1, 0) < list.uint(k, 0));
            if !matches!(kind, 5121 | 5123 | 5125) || !sorted || list.uint(changed - 1, 0) as usize >= count {
                return Err(format!("accessor {i}: the sparse indices must be unsigned, rising and inside the accessor"));
            }
            out.sparse = Some(Box::new(Sparse { at: list, values }));
        }
        Ok(out)
    }

    /// `count` elements in the buffer view that `place` names, checked against the binary chunk.
    fn elements(&self, place: &Value, count: usize, comps: usize, ctype: usize, norm: bool) -> Result<Accessor<'a>, String> {
        let width = match ctype {
            5120 | 5121 => 1usize,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            other => return Err(format!("has unknown componentType {other}")),
        };
        let view = index(place, "bufferView")?.ok_or("has no bufferView")?;
        let view = list(&self.json, "bufferViews")?.get(view).ok_or("names a bufferView that does not exist")?;
        if index(view, "buffer")?.unwrap_or(0) != 0 {
            return Err("uses an external buffer; only the embedded one is supported".into());
        }
        let elem = width * comps;
        let stride = index(view, "byteStride")?.unwrap_or(elem);
        let start = index(view, "byteOffset")?.unwrap_or(0).checked_add(index(place, "byteOffset")?.unwrap_or(0));
        let end = (count.max(1) - 1).checked_mul(stride).and_then(|n| n.checked_add(elem)).zip(start);
        let end = end.and_then(|(n, s)| n.checked_add(s));
        let (Some(start), true) = (start, count > 0 && stride >= elem && end.is_some_and(|e| e <= self.bin.len()))
        else {
            return Err("is empty or reaches outside the binary chunk".into());
        };
        Ok(Accessor { bytes: &self.bin[start..], count, stride, comps, width, ctype, norm, sparse: None })
    }

    /// Accessor of vertex or joint indices.
    fn uint_accessor(&self, i: usize, comps: usize) -> Result<Accessor<'a>, String> {
        let a = self.accessor(i, comps)?;
        if a.sparse.is_some() {
            return Err(format!("accessor {i} holds indices and is sparse, which is not supported"));
        }
        match a.ctype {
            5121 | 5123 | 5125 => Ok(a),
            other => Err(format!("accessor {i} holds indices, which must be unsigned integers (componentType {other})")),
        }
    }

    /// Encoded bytes of an embedded picture and their media type.
    fn image(&self, i: usize) -> Result<(String, &'a [u8]), String> {
        let image = list(&self.json, "images")?.get(i).ok_or_else(|| format!("image {i} does not exist"))?;
        let view = index(image, "bufferView")?.ok_or_else(|| format!("image {i} is not embedded in the file"))?;
        let view = list(&self.json, "bufferViews")?.get(view).ok_or("an image names a bufferView that does not exist")?;
        let (start, len) = (index(view, "byteOffset")?.unwrap_or(0), index(view, "byteLength")?.unwrap_or(0));
        let data = start.checked_add(len).and_then(|end| self.bin.get(start..end));
        let kind = image.get("mimeType").and_then(Value::as_str).unwrap_or("").to_string();
        Ok((kind, data.ok_or("an image reaches outside the binary chunk")?))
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
    fn joint_matrices(&self, skin: usize, world: &HashMap<usize, Mat4>, total: &mut usize) -> Result<Vec<Mat4>, String> {
        let skin = list(&self.json, "skins")?.get(skin).ok_or("mesh node names a skin that does not exist")?;
        grow(total, list(skin, "joints")?.len(), MAX_JOINTS, "skin joints")?;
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

/// Area-weighted normals of a triangle mesh, one per vertex and not normalised.
pub fn mesh_normals(verts: &[Vec3], tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut out = vec![Vec3::new(0.0, 0.0, 0.0); verts.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| verts[i as usize]);
        let n = (b - a).cross(c - a);
        t.iter().for_each(|&i| out[i as usize] += n);
    }
    out
}

pub fn unit(v: Vec3) -> [f32; 3] {
    let n = v.dot(v).sqrt();
    if n > 0.0 { [(v.x / n) as f32, (v.y / n) as f32, (v.z / n) as f32] } else { [0.0; 3] }
}

/// A direction across a surface follows the cofactors of the matrix that places the surface.
fn apply_normal(m: &Mat4, n: [f64; 3]) -> [f64; 3] {
    let f = |r: usize| {
        let (p, q) = ((r + 1) % 3, (r + 2) % 3);
        let c = |c: usize| {
            let (s, t) = ((c + 1) % 3, (c + 2) % 3);
            m[p][s] * m[q][t] - m[p][t] * m[q][s]
        };
        c(0) * n[0] + c(1) * n[1] + c(2) * n[2]
    };
    [f(0), f(1), f(2)]
}

pub fn read(bytes: &[u8]) -> Result<Model, String> {
    read_parts(bytes, false)
}

/// The same with normals, vertex colours, texture coordinates and materials.
pub fn read_surfaces(bytes: &[u8]) -> Result<Model, String> {
    read_parts(bytes, true)
}

fn read_parts(bytes: &[u8], surfaces: bool) -> Result<Model, String> {
    let doc = Doc::open(bytes)?;
    let nodes = list(&doc.json, "nodes")?;
    let meshes = list(&doc.json, "meshes")?;
    let names = |key: &str| list(&doc.json, key)?.iter().map(name).collect::<Result<Vec<_>, _>>();
    let (node_names, mesh_names, material_names) = (names("nodes")?, names("meshes")?, names("materials")?);
    let unnamed: Arc<str> = "".into();

    // Same rule as mmcad_core::import: glTF is Y-up, except for early mmcad exports without the flag.
    let asset = doc.json.get("asset");
    let flag = asset.and_then(|a| a.get("extras")).and_then(|e| e.get("mmcad_yup")).and_then(Value::as_bool);
    let generator = asset.and_then(|a| a.get("generator")).and_then(Value::as_str).unwrap_or("");
    let yup = flag.unwrap_or(!(generator.starts_with("mmcad-core 0.2") || generator.starts_with("mmcad-core 0.4")));
    let place = |p: [f64; 3]| if yup { Vec3::new(p[0], -p[2], p[1]) } else { Vec3::new(p[0], p[1], p[2]) };

    let mut model = Model { parts: Vec::new(), nodes: Vec::new(), images: Vec::new() };
    let mut image_at: HashMap<usize, usize> = HashMap::new();
    let (mut image_bytes, mut n_image_bytes) = (Vec::new(), 0);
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
    let (mut n_parts, mut n_tris, mut n_verts, mut n_joints, mut n_morph) = (0, 0, 0, 0, 0);
    for (node_i, mesh_i, m) in uses {
        let node = node_i.map_or(&Value::Null, |i| &nodes[i]);
        let mesh = meshes.get(mesh_i).ok_or_else(|| format!("mesh {mesh_i} does not exist"))?;
        let at = |e: String| format!("mesh '{}': {e}", mesh_names[mesh_i]);
        if node.get("extensions").is_some_and(|e| e.get("EXT_mesh_gpu_instancing").is_some()) {
            return Err(at("EXT_mesh_gpu_instancing is not supported".into()));
        }
        let weights = list(if node.get("weights").is_some() { node } else { mesh }, "weights")?;
        let targets = mesh.get("extras").and_then(|e| e.get("targetNames")).unwrap_or(&Value::Null);
        let skin = index(node, "skin")?;
        if let Some(s) = skin.filter(|s| !skins.contains_key(s)) {
            skins.insert(s, doc.joint_matrices(s, &world, &mut n_joints).map_err(at)?);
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
            let put = |pos: &[f64]| -> Result<Vec<Vec3>, String> {
                let placed: Vec<[f64; 3]> = match skin.map(|s| &skins[&s]) {
                    Some(joints) => doc.skinned(prim, joints, &used, count, pos, &m).map_err(at)?,
                    None => pos.chunks_exact(3).map(|p| apply(&m, [p[0], p[1], p[2]])).collect(),
                };
                Ok(placed.into_iter().map(place).collect())
            };
            let rest = put(&pos)?;
            let mut morphs = Vec::new();
            for (k, target) in list(prim, "targets")?.iter().enumerate() {
                let Some(moved) = index(target, "POSITION")? else { continue };
                grow(&mut n_morph, used.len(), MAX_MORPH_VERTS, "morph target vertices")?;
                let moved = doc.accessor(moved, 3).map_err(at)?;
                if moved.count != count {
                    return Err(at("the count of a morph target differs from POSITION".into()));
                }
                let moved = moved.floats(used.iter().map(|&v| v as usize)).map_err(at)?;
                let sum: Vec<f64> = pos.iter().zip(&moved).map(|(p, d)| p + d).collect();
                let moves = put(&sum)?.into_iter().zip(&rest).zip(moved.chunks_exact(3)).enumerate();
                let moves = moves.filter(|(_, (_, d))| d.iter().any(|&d| d != 0.0)).map(|(v, ((p, &q), _))| {
                    let d = p - q;
                    (v as u32, [d.x as f32, d.y as f32, d.z as f32])
                });
                let weight = weights.get(k).map(|w| w.as_f64().filter(|w| w.is_finite()));
                let weight = weight.unwrap_or(Some(0.0)).ok_or_else(|| at("'weights' must hold numbers".into()))?;
                morphs.push(Morph { name: target_name(targets, k)?, weight, moves: moves.collect() });
            }
            let mut verts = rest;
            for m in morphs.iter().filter(|m| m.weight != 0.0) {
                move_by(&mut verts, &m.moves, m.weight);
            }
            let material = match index(prim, "material")? {
                Some(i) => material_names.get(i).ok_or_else(|| at(format!("material {i} does not exist")))?,
                None => &unnamed,
            };
            let surface = match surfaces {
                false => None,
                true => {
                    let attrs = prim.get("attributes").unwrap_or(&Value::Null);
                    let read = |key: &str, comps: &[usize]| -> Result<Vec<f64>, String> {
                        let Some(a) = index(attrs, key)? else { return Ok(Vec::new()) };
                        let mut last = Err(String::new());
                        for &n in comps {
                            last = doc.accessor(a, n);
                            if last.is_ok() {
                                break;
                            }
                        }
                        let a = last?;
                        if a.count != count {
                            return Err(format!("{key} count differs from POSITION"));
                        }
                        a.floats(used.iter().map(|&v| v as usize))
                    };
                    let (n, c, uv) = (read("NORMAL", &[3]).map_err(at)?, read("COLOR_0", &[4, 3]).map_err(at)?, read("TEXCOORD_0", &[2]).map_err(at)?);
                    // A node that mirrors its mesh turns the winding round, and with it the side that
                    // the cofactors call the front. Joints place a skinned mesh, not its node.
                    let axis = |c: usize| Vec3::new(m[0][c], m[1][c], m[2][c]);
                    let front = if skin.is_none() && axis(0).cross(axis(1)).dot(axis(2)) < 0.0 { -1.0 } else { 1.0 };
                    if front < 0.0 {
                        tris.iter_mut().for_each(|t| t.swap(1, 2));
                    }
                    // A skinned surface turns with its joints, so its normals follow the placed mesh.
                    let normals = match n.is_empty() || skin.is_some() {
                        true => mesh_normals(&verts, &tris).into_iter().map(unit).collect(),
                        false => n.as_chunks::<3>().0.iter().map(|n| unit(place(apply_normal(&m, *n)) * front)).collect(),
                    };
                    let width = c.len() / used.len();
                    let colors = c.chunks_exact(width.max(1)).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, c.get(3).map_or(1.0, |a| *a as f32)]);
                    let mat = index(prim, "material")?.and_then(|i| doc.json["materials"].get(i));
                    let pbr = mat.and_then(|m| m.get("pbrMetallicRoughness")).unwrap_or(&Value::Null);
                    let base = floats(pbr, "baseColorFactor", [1.0; 4]).map_err(|_| at("'baseColorFactor' must hold 4 numbers".into()))?;
                    let texture = pbr.get("baseColorTexture").map_or(Ok(None), |t| index(t, "index"))?;
                    let source = texture.and_then(|t| doc.json["textures"].get(t)).map_or(Ok(None), |t| index(t, "source"))?;
                    let image = match source {
                        Some(i) if !image_at.contains_key(&i) => {
                            let (kind, data) = doc.image(i).map_err(at)?;
                            // Several images may name the same bytes.
                            let bytes = data.as_ptr_range();
                            let k = match image_bytes.iter().position(|b| *b == bytes) {
                                Some(k) => k,
                                None => {
                                    grow(&mut n_image_bytes, data.len(), MAX_BYTES, "bytes of images")?;
                                    model.images.push((kind, data.to_vec()));
                                    image_bytes.push(bytes);
                                    image_bytes.len() - 1
                                }
                            };
                            image_at.insert(i, k);
                            Some(k)
                        }
                        Some(i) => Some(image_at[&i]),
                        None => None,
                    };
                    Some(Surface {
                        normals,
                        colors: colors.collect(),
                        uvs: uv.as_chunks::<2>().0.iter().map(|t| t.map(|v| v as f32)).collect(),
                        base: [base[0] as f32, base[1] as f32, base[2] as f32],
                        image,
                    })
                }
            };
            model.parts.push(Part {
                material: material.clone(),
                mesh: mesh_names[mesh_i].clone(),
                node: node_i.map_or(&unnamed, |i| &node_names[i]).clone(),
                verts,
                tris,
                morphs,
                surface,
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

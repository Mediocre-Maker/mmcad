//! Part-preserving `.glb` reader.
//!
//! `mmcad_core::import` merges a file into one mesh and keeps material names only. Region compare
//! needs node, mesh and material names per primitive, so this reader keeps them apart. Coordinates
//! follow the same Y-up to Z-up rule as the core importer.

use mmcad_core::math::Vec3;
use serde_json::Value;

const MAX_BYTES: usize = 256 * 1024 * 1024;
const MAX_TRIS: usize = 2_000_000;

type Mat4 = [[f64; 4]; 4];

const IDENTITY: Mat4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// One glTF primitive placed in the world, with the names it can be selected by.
pub struct Part {
    pub material: String,
    pub mesh: String,
    pub node: String,
    pub verts: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
}

pub struct Model {
    pub parts: Vec<Part>,
    /// Named nodes with their world position (for `measure: {from, to}`).
    pub nodes: Vec<(String, Vec3)>,
}

impl Model {
    /// Bounds over vertices that belong to a triangle.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut hi = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for p in &self.parts {
            for v in p.tris.iter().flatten().map(|&i| p.verts[i as usize]) {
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

fn index(v: &Value, key: &str) -> Option<usize> {
    v.get(key).and_then(Value::as_u64).map(|x| x as usize)
}

fn list<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v.get(key).and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

fn name(v: Option<&Value>) -> String {
    v.and_then(|v| v.get("name")).and_then(Value::as_str).unwrap_or("").to_string()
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
        let json: Value =
            serde_json::from_slice(json.ok_or("GLB has no JSON chunk")?).map_err(|e| format!("GLB JSON: {e}"))?;
        for ext in list(&json, "extensionsRequired") {
            let ext = ext.as_str().unwrap_or("?");
            if ext != "KHR_mesh_quantization" {
                return Err(format!("GLB requires unsupported glTF extension '{ext}'"));
            }
        }
        Ok(Self { json, bin })
    }

    /// Decode a whole accessor to `f64`, applying `normalized`.
    fn accessor(&self, i: usize, comps: usize) -> Result<Vec<f64>, String> {
        let acc = list(&self.json, "accessors").get(i).ok_or_else(|| format!("accessor {i} does not exist"))?;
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
        let ctype = acc.get("componentType").and_then(Value::as_u64).unwrap_or(0);
        let width = match ctype {
            5120 | 5121 => 1usize,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            other => return Err(format!("accessor {i} has unknown componentType {other}")),
        };
        let view = index(acc, "bufferView")
            .and_then(|v| list(&self.json, "bufferViews").get(v))
            .ok_or_else(|| format!("accessor {i} has no bufferView"))?;
        if index(view, "buffer").unwrap_or(0) != 0 {
            return Err(format!("accessor {i} uses an external buffer; only the embedded one is supported"));
        }
        let count = index(acc, "count").unwrap_or(0);
        let elem = width * comps;
        let stride = index(view, "byteStride").unwrap_or(elem);
        let start = index(view, "byteOffset").unwrap_or(0).checked_add(index(acc, "byteOffset").unwrap_or(0));
        let end = (count.max(1) - 1).checked_mul(stride).and_then(|n| n.checked_add(elem)).zip(start);
        let end = end.and_then(|(n, s)| n.checked_add(s));
        let (Some(start), true) = (start, count > 0 && stride >= elem && end.is_some_and(|e| e <= self.bin.len()))
        else {
            return Err(format!("accessor {i} is empty or reaches outside the binary chunk"));
        };
        let norm = acc.get("normalized").and_then(Value::as_bool).unwrap_or(false);
        let mut out = Vec::with_capacity(count * comps);
        for e in 0..count {
            for c in 0..comps {
                let b = &self.bin[start + e * stride + c * width..];
                let (v, max) = match ctype {
                    5120 => (b[0] as i8 as f64, 127.0),
                    5121 => (b[0] as f64, 255.0),
                    5122 => (i16::from_le_bytes([b[0], b[1]]) as f64, 32767.0),
                    5123 => (u16::from_le_bytes([b[0], b[1]]) as f64, 65535.0),
                    5125 => (le_u32(b, 0) as f64, 1.0),
                    _ => (f32::from_bits(le_u32(b, 0)) as f64, 1.0),
                };
                let v = if norm { (v / max).max(-1.0) } else { v };
                if !v.is_finite() {
                    return Err(format!("accessor {i} holds a non-finite number"));
                }
                out.push(v);
            }
        }
        Ok(out)
    }

    /// World matrix of every node reachable from the active scene, in depth-first order.
    fn world(&self) -> Result<Vec<(usize, Mat4)>, String> {
        let nodes = list(&self.json, "nodes");
        let scenes = list(&self.json, "scenes");
        let scene = scenes.get(index(&self.json, "scene").unwrap_or(0)).or_else(|| scenes.first());
        let mut roots: Vec<usize> =
            scene.map_or(&[][..], |s| list(s, "nodes")).iter().filter_map(Value::as_u64).map(|x| x as usize).collect();
        if roots.is_empty() {
            let mut child = vec![false; nodes.len()];
            for c in nodes.iter().flat_map(|n| list(n, "children")).filter_map(Value::as_u64) {
                if let Some(f) = child.get_mut(c as usize) {
                    *f = true;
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
            for c in list(node, "children").iter().rev().filter_map(Value::as_u64) {
                stack.push((c as usize, m));
            }
        }
        Ok(out)
    }

    /// Skinned position of every vertex at the pose stored in the file. glTF ignores the mesh
    /// node's own transform for a skinned mesh, so the joints alone place it.
    fn skinned(&self, prim: &Value, skin: usize, world: &[(usize, Mat4)], pos: &[f64], node_m: &Mat4) -> Result<Vec<[f64; 3]>, String> {
        let skin = list(&self.json, "skins").get(skin).ok_or("mesh node names a skin that does not exist")?;
        let joints = list(skin, "joints");
        let ibm = index(skin, "inverseBindMatrices").map(|a| self.accessor(a, 16)).transpose()?;
        let mut mats = Vec::with_capacity(joints.len());
        for (k, j) in joints.iter().enumerate() {
            let j = j.as_u64().unwrap_or(u64::MAX) as usize;
            let w = world.iter().find(|(i, _)| *i == j).ok_or("a skin joint is not part of the scene")?.1;
            mats.push(match &ibm {
                None => w,
                Some(a) => mul(&w, &column_major(a.get(k * 16..k * 16 + 16).ok_or("skin has too few inverseBindMatrices")?)),
            });
        }
        let n = pos.len() / 3;
        let mut acc = vec![([0.0f64; 3], 0.0f64); n];
        for set in 0.. {
            let attr = |k: &str| prim.get("attributes").and_then(|a| index(a, &format!("{k}_{set}")));
            let (Some(j), Some(w)) = (attr("JOINTS"), attr("WEIGHTS")) else {
                if set == 0 {
                    return Err("a skinned mesh has no JOINTS_0 / WEIGHTS_0".into());
                }
                break;
            };
            let (j, w) = (self.accessor(j, 4)?, self.accessor(w, 4)?);
            if j.len() != n * 4 || w.len() != n * 4 {
                return Err("JOINTS / WEIGHTS count differs from POSITION".into());
            }
            for (k, (&j, &w)) in j.iter().zip(&w).enumerate() {
                if w > 0.0 {
                    let v = k / 4;
                    let m = mats.get(j as usize).ok_or("JOINTS index is out of range")?;
                    let p = apply(m, [pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]]);
                    for a in 0..3 {
                        acc[v].0[a] += p[a] * w;
                    }
                    acc[v].1 += w;
                }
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

/// Triangle corners of a primitive (`TRIANGLES`, strips and fans). `None` for points and lines.
fn triangles(mode: u64, idx: &[u32]) -> Option<Vec<[u32; 3]>> {
    Some(match mode {
        4 => idx.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
        5 => idx.windows(3).map(|t| [t[0], t[1], t[2]]).collect(),
        6 => idx.windows(2).skip(1).map(|t| [idx[0], t[0], t[1]]).collect(),
        _ => return None,
    })
}

pub fn read(bytes: &[u8]) -> Result<Model, String> {
    let doc = Doc::open(bytes)?;
    let nodes = list(&doc.json, "nodes");
    let meshes = list(&doc.json, "meshes");
    let materials = list(&doc.json, "materials");

    // Same rule as mmcad_core::import: glTF is Y-up, except for early mmcad exports without the flag.
    let asset = doc.json.get("asset");
    let flag = asset.and_then(|a| a.get("extras")).and_then(|e| e.get("mmcad_yup")).and_then(Value::as_bool);
    let generator = asset.and_then(|a| a.get("generator")).and_then(Value::as_str).unwrap_or("");
    let yup = flag.unwrap_or(!(generator.starts_with("mmcad-core 0.2") || generator.starts_with("mmcad-core 0.4")));
    let place = |p: [f64; 3]| if yup { Vec3::new(p[0], -p[2], p[1]) } else { Vec3::new(p[0], p[1], p[2]) };

    let world = doc.world()?;
    let mut uses: Vec<(Option<usize>, usize, Mat4)> =
        world.iter().filter_map(|&(i, m)| index(&nodes[i], "mesh").map(|mesh| (Some(i), mesh, m))).collect();
    if nodes.is_empty() {
        uses = (0..meshes.len()).map(|i| (None, i, IDENTITY)).collect();
    }

    let mut model = Model { parts: Vec::new(), nodes: Vec::new() };
    for (i, m) in &world {
        let n = name(nodes.get(*i));
        if !n.is_empty() {
            model.nodes.push((n, place([m[0][3], m[1][3], m[2][3]])));
        }
    }
    let mut total = 0usize;
    for (node_i, mesh_i, m) in uses {
        let node = node_i.map(|i| &nodes[i]);
        let mesh = meshes.get(mesh_i).ok_or_else(|| format!("mesh {mesh_i} does not exist"))?;
        let label = format!("mesh '{}'", name(Some(mesh)));
        if node.and_then(|n| n.get("extensions")).is_some_and(|e| e.get("EXT_mesh_gpu_instancing").is_some()) {
            return Err(format!("{label} uses EXT_mesh_gpu_instancing, which is not supported"));
        }
        let weights = node.and_then(|n| n.get("weights")).or_else(|| mesh.get("weights"));
        if weights.and_then(Value::as_array).is_some_and(|w| w.iter().any(|x| x.as_f64() != Some(0.0))) {
            return Err(format!("{label} has non-zero default morph weights, which compare does not support yet"));
        }
        for prim in list(mesh, "primitives") {
            let at = |e: String| format!("{label}: {e}");
            let mode = prim.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if !(4..=6).contains(&mode) {
                continue; // points and lines have no surface
            }
            let pos = prim.get("attributes").and_then(|a| index(a, "POSITION")).ok_or_else(|| at("no POSITION".into()))?;
            let pos = doc.accessor(pos, 3).map_err(at)?;
            let n = pos.len() / 3;
            let idx: Vec<u32> = match index(prim, "indices") {
                Some(a) => doc.accessor(a, 1).map_err(at)?.into_iter().map(|x| x as u32).collect(),
                None => (0..n as u32).collect(),
            };
            if idx.iter().any(|&i| i as usize >= n) {
                return Err(at("an index is larger than the vertex count".into()));
            }
            let placed: Vec<[f64; 3]> = match node.and_then(|n| index(n, "skin")) {
                Some(s) => doc.skinned(prim, s, &world, &pos, &m).map_err(at)?,
                None => pos.chunks_exact(3).map(|p| apply(&m, [p[0], p[1], p[2]])).collect(),
            };
            let tris = triangles(mode, &idx).unwrap_or_default();
            total += tris.len();
            if total > MAX_TRIS {
                return Err(format!("file exceeds {MAX_TRIS} triangles"));
            }
            model.parts.push(Part {
                material: name(index(prim, "material").and_then(|i| materials.get(i))),
                mesh: name(Some(mesh)),
                node: name(node),
                verts: placed.into_iter().map(place).collect(),
                tris,
            });
        }
    }
    if total == 0 {
        return Err("file has no triangles".into());
    }
    Ok(model)
}

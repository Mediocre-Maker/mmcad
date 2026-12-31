//! Pure-Rust, zero-external-crate 3D asset importers (`.glb`, `.3mf`, `.obj`, `.stl`).
//! Designed for fast, deterministic headless server item processing & CAD round-tripping.

use crate::export::LengthUnit;
use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use serde_json::Value;
use smallvec::SmallVec;
use std::collections::HashMap;
use std::path::Path;

pub const MAX_IMPORT_BYTES: usize = 32 * 1024 * 1024;
const MAX_IMPORT_FACES: usize = 200_000;

/// Read bytes from `reader` with a hard byte ceiling (`Read::take(max_bytes + 1)`).
#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
pub fn read_reader_bounded<R: std::io::Read>(
    reader: R,
    max_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut buf = Vec::new();
    let limit = (max_bytes as u64).saturating_add(1);
    reader
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(|e| format!("{label} read failed: {e}"))?;
    if buf.len() > max_bytes {
        return Err(format!("{label} exceeds max size ({max_bytes} bytes)"));
    }
    Ok(buf)
}

/// Read a file with metadata pre-check and streaming `Read::take(max_bytes + 1)` cap.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
pub fn read_file_bounded(path: &Path, max_bytes: usize, label: &str) -> Result<Vec<u8>, String> {
    let file =
        std::fs::File::open(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if let Ok(meta) = file.metadata() {
        if meta.is_file() && meta.len() > max_bytes as u64 {
            return Err(format!(
                "{label} '{}' exceeds max size ({max_bytes} bytes)",
                path.display()
            ));
        }
    }
    read_reader_bounded(file, max_bytes, label)
}

fn ensure_outward_winding_if_closed(mesh: &mut PolyMesh) {
    let inv = crate::invariants::MeshInvariants::compute(mesh);
    if inv.boundary_edges == 0 && inv.signed_volume < 0.0 {
        mesh.flip_winding();
    }
}

fn weld_key(v: Vec3) -> (i64, i64, i64) {
    (
        (v.x * 1e5).round() as i64,
        (v.y * 1e5).round() as i64,
        (v.z * 1e5).round() as i64,
    )
}

/// Import a Wavefront `.obj` mesh from bytes (supports `v`, `f`, `v/vt/vn`, negative indices, n-gons).
#[cfg_attr(not(target_arch = "wasm32"), cold)]
pub fn read_obj_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("OBJ exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| format!("OBJ invalid UTF-8: {e}"))?;
    let mut raw_verts: Vec<Vec3> = Vec::new();
    #[cfg(not(target_arch = "wasm32"))]
    let mut raw_uvs: Vec<[f32; 2]> = Vec::new();
    let mut mesh = PolyMesh::new();
    let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::new();

    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let mut parts = l.split_whitespace();
        let Some(tag) = parts.next() else { continue };
        if tag == "v" {
            let x: f64 = parts.next().ok_or("OBJ v missing x")?.parse().map_err(|e| format!("OBJ v x: {e}"))?;
            let y: f64 = parts.next().ok_or("OBJ v missing y")?.parse().map_err(|e| format!("OBJ v y: {e}"))?;
            let z: f64 = parts.next().ok_or("OBJ v missing z")?.parse().map_err(|e| format!("OBJ v z: {e}"))?;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("OBJ contains non-finite vertex coordinate".into());
            }
            raw_verts.push(Vec3::new(x, y, z));
        } else if cfg!(not(target_arch = "wasm32")) && tag == "vt" {
            #[cfg(not(target_arch = "wasm32"))]
            if let (Some(us), Some(vs)) = (parts.next(), parts.next()) {
                if let (Ok(u), Ok(v)) = (us.parse::<f32>(), vs.parse::<f32>()) {
                    raw_uvs.push([u, v]);
                }
            }
        } else if tag == "f" {
            if mesh.faces.len() >= MAX_IMPORT_FACES {
                return Err(format!("OBJ exceeds max face budget ({MAX_IMPORT_FACES})"));
            }
            let mut face_verts: SmallVec<[usize; 4]> = SmallVec::new();
            #[cfg(not(target_arch = "wasm32"))]
            let mut face_uvs: Vec<[f32; 2]> = Vec::new();
            #[cfg(not(target_arch = "wasm32"))]
            let mut uvs_ok = !raw_uvs.is_empty();
            for tok in parts {
                let mut sub = tok.split('/');
                let idx_str = sub.next().unwrap_or("");
                if idx_str.is_empty() {
                    continue;
                }
                let raw_idx: isize = idx_str.parse().map_err(|e| format!("OBJ face index '{tok}': {e}"))?;
                let vi = if raw_idx > 0 {
                    (raw_idx - 1) as usize
                } else if raw_idx < 0 {
                    let abs = (-raw_idx) as usize;
                    if abs > raw_verts.len() {
                        return Err(format!("OBJ negative vertex index {raw_idx} out of range"));
                    }
                    raw_verts.len() - abs
                } else {
                    return Err("OBJ vertex index 0 is invalid".into());
                };
                if vi >= raw_verts.len() {
                    return Err(format!("OBJ vertex index {raw_idx} out of range"));
                }
                let p = raw_verts[vi];
                let mapped = *weld.entry(weld_key(p)).or_insert_with(|| mesh.add_vert(p));
                #[cfg(not(target_arch = "wasm32"))]
                let uv_pt = if uvs_ok {
                    sub.next().and_then(|s| s.parse::<isize>().ok()).and_then(|ui| {
                        let uvi = if ui > 0 {
                            Some((ui - 1) as usize)
                        } else if ui < 0 {
                            raw_uvs.len().checked_sub((-ui) as usize)
                        } else {
                            None
                        }?;
                        raw_uvs.get(uvi).copied()
                    })
                } else {
                    None
                };
                if face_verts.last().copied() != Some(mapped) {
                    face_verts.push(mapped);
                    #[cfg(not(target_arch = "wasm32"))]
                    if let Some(uv) = uv_pt {
                        face_uvs.push(uv);
                    } else {
                        uvs_ok = false;
                    }
                }
            }
            if face_verts.len() >= 3 && face_verts.first() == face_verts.last() {
                face_verts.pop();
                #[cfg(not(target_arch = "wasm32"))]
                if face_uvs.len() > face_verts.len() {
                    face_uvs.pop();
                }
            }
            if face_verts.len() >= 3 {
                let _fi = mesh.add_face(face_verts, 0, Some("imported"));
                #[cfg(not(target_arch = "wasm32"))]
                if uvs_ok && face_uvs.len() == mesh.faces[_fi].verts.len() {
                    mesh.faces[_fi].uvs = face_uvs;
                }
            }
        }
    }
    if mesh.faces.is_empty() {
        return Err("OBJ contained no valid faces".into());
    }
    ensure_outward_winding_if_closed(&mut mesh);
    Ok(mesh)
}

/// Import a binary or ASCII `.stl` mesh from bytes with automatic vertex welding.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
pub fn read_stl_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("STL exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    // Check binary STL exact length match
    if bytes.len() >= 84 {
        let n_tris = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if n_tris > 0 && n_tris <= MAX_IMPORT_FACES && 84 + n_tris * 50 == bytes.len() {
            let mut mesh = PolyMesh::new();
            let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(n_tris);
            for i in 0..n_tris {
                let base = 84 + i * 50 + 12; // skip normal (12 bytes)
                let mut tri = [0usize; 3];
                for k in 0..3 {
                    let off = base + k * 12;
                    let x = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as f64;
                    let y = f32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]) as f64;
                    let z = f32::from_le_bytes([bytes[off + 8], bytes[off + 9], bytes[off + 10], bytes[off + 11]]) as f64;
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return Err("STL contains non-finite vertex".into());
                    }
                    let p = Vec3::new(x, y, z);
                    tri[k] = *weld.entry(weld_key(p)).or_insert_with(|| mesh.add_vert(p));
                }
                if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                    mesh.add_face(SmallVec::from_slice(&tri), 0, Some("imported"));
                }
            }
            if mesh.faces.is_empty() {
                return Err("binary STL contained no valid triangles".into());
            }
            ensure_outward_winding_if_closed(&mut mesh);
            return Ok(mesh);
        }
    }

    // Fallback: ASCII STL
    let text = std::str::from_utf8(bytes).map_err(|_| "STL is neither valid binary nor UTF-8 ASCII".to_string())?;
    let mut mesh = PolyMesh::new();
    let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut cur: Vec<usize> = Vec::with_capacity(3);
    for line in text.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("vertex") {
            let mut nums = rest.split_whitespace();
            let x: f64 = nums.next().ok_or("ASCII STL vertex x")?.parse().map_err(|e| format!("STL x: {e}"))?;
            let y: f64 = nums.next().ok_or("ASCII STL vertex y")?.parse().map_err(|e| format!("STL y: {e}"))?;
            let z: f64 = nums.next().ok_or("ASCII STL vertex z")?.parse().map_err(|e| format!("STL z: {e}"))?;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("ASCII STL contains non-finite vertex".into());
            }
            let p = Vec3::new(x, y, z);
            let vi = *weld.entry(weld_key(p)).or_insert_with(|| mesh.add_vert(p));
            cur.push(vi);
            if cur.len() == 3 {
                if mesh.faces.len() >= MAX_IMPORT_FACES {
                    return Err(format!("STL exceeds max face budget ({MAX_IMPORT_FACES})"));
                }
                if cur[0] != cur[1] && cur[1] != cur[2] && cur[2] != cur[0] {
                    mesh.add_face(SmallVec::from_slice(&cur), 0, Some("imported"));
                }
                cur.clear();
            }
        }
    }
    if mesh.faces.is_empty() {
        return Err("STL contained no valid triangles".into());
    }
    ensure_outward_winding_if_closed(&mut mesh);
    Ok(mesh)
}

fn mat4_identity() -> [[f64; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mat4_mul(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
        }
    }
    out
}

fn mat4_transform_pt(m: &[[f64; 4]; 4], p: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
        m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
        m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
    )
}

fn mat4_det3(m: &[[f64; 4]; 4]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn node_local_matrix(node: &Value) -> [[f64; 4]; 4] {
    if let Some(arr) = node.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() == 16 {
            // glTF column-major matrix
            let mut m = mat4_identity();
            for c in 0..4 {
                for r in 0..4 {
                    m[r][c] = arr[c * 4 + r].as_f64().unwrap_or(if r == c { 1.0 } else { 0.0 });
                }
            }
            return m;
        }
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0), a[2].as_f64().unwrap_or(0.0)])
        .unwrap_or([0.0, 0.0, 0.0]);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| [a[0].as_f64().unwrap_or(1.0), a[1].as_f64().unwrap_or(1.0), a[2].as_f64().unwrap_or(1.0)])
        .unwrap_or([1.0, 1.0, 1.0]);
    let q = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0), a[2].as_f64().unwrap_or(0.0), a[3].as_f64().unwrap_or(1.0)])
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let qlen = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let (qx, qy, qz, qw) = if qlen > 1e-12 {
        (q[0] / qlen, q[1] / qlen, q[2] / qlen, q[3] / qlen)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };
    let r00 = 1.0 - 2.0 * (qy * qy + qz * qz);
    let r01 = 2.0 * (qx * qy - qz * qw);
    let r02 = 2.0 * (qx * qz + qy * qw);
    let r10 = 2.0 * (qx * qy + qz * qw);
    let r11 = 1.0 - 2.0 * (qx * qx + qz * qz);
    let r12 = 2.0 * (qy * qz - qx * qw);
    let r20 = 2.0 * (qx * qz - qy * qw);
    let r21 = 2.0 * (qy * qz + qx * qw);
    let r22 = 1.0 - 2.0 * (qx * qx + qy * qy);
    [
        [r00 * s[0], r01 * s[1], r02 * s[2], t[0]],
        [r10 * s[0], r11 * s[1], r12 * s[2], t[1]],
        [r20 * s[0], r21 * s[1], r22 * s[2], t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Import a glTF 2.0 binary `.glb` mesh from bytes (positions, triangle indices, node transforms, PBR materials).
/// By default (`yup_override = None`), converts glTF 2.0 Y-up coordinates into Mmcad's Z-up convention
/// `(x, y, z) -> (x, -z, y)`, while auto-detecting legacy `mmcad-core 0.2`/`0.4` Z-up exports.
pub fn read_glb_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    read_glb_bytes_with_opts(bytes, None)
}

#[inline(never)]
fn decode_glb_comp(bin: &[u8], o: usize, ctype: u64, norm: bool) -> f64 {
    match ctype {
        5120 => {
            let v = (bin[o] as i8) as f64;
            if norm { (v / 127.0).max(-1.0) } else { v }
        }
        5121 => {
            let v = bin[o] as f64;
            if norm { v / 255.0 } else { v }
        }
        5122 => {
            let v = i16::from_le_bytes([bin[o], bin[o + 1]]) as f64;
            if norm { (v / 32767.0).max(-1.0) } else { v }
        }
        5123 => {
            let v = u16::from_le_bytes([bin[o], bin[o + 1]]) as f64;
            if norm { v / 65535.0 } else { v }
        }
        _ => f32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]) as f64,
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[cold]
#[inline(never)]
fn read_glb_vec_attr(
    attrs: &Value,
    key: &str,
    comps: usize,
    accessors: &[Value],
    buffer_views: &[Value],
    bin: &[u8],
    expected_count: usize,
) -> Option<Vec<f64>> {
    let acc_i = attrs.get(key)?.as_u64()? as usize;
    let acc = accessors.get(acc_i)?;
    let bv_i = acc.get("bufferView")?.as_u64()? as usize;
    let bv = buffer_views.get(bv_i)?;
    let count = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    if count != expected_count || count == 0 {
        return None;
    }
    let ctype = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5126);
    let norm = acc.get("normalized").and_then(|v| v.as_bool()).unwrap_or(false);
    let csz = match ctype {
        5120 | 5121 => 1usize,
        5122 | 5123 => 2usize,
        5126 => 4usize,
        _ => return None,
    };
    let elem_sz = csz * comps;
    let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize
        + acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(elem_sz as u64) as usize;
    if stride < elem_sz || off + (count - 1) * stride + elem_sz > bin.len() {
        return None;
    }
    let mut vals = Vec::with_capacity(count * comps);
    for i in 0..count {
        let p = off + i * stride;
        for c in 0..comps {
            vals.push(decode_glb_comp(bin, p + c * csz, ctype, norm));
        }
    }
    Some(vals)
}

#[cfg(not(target_arch = "wasm32"))]
#[cold]
#[inline(never)]
fn count_glb_split_edges(tri_verts: &[usize], tri_nrms: &[f32], tri_has_nrm: &[u8]) -> u32 {
    let nt = tri_has_nrm.len();
    let mut edge_entries: Vec<(u64, usize)> = Vec::with_capacity(nt * 3);
    for ti in 0..nt {
        let base = ti * 6;
        for k in 0..3 {
            let u = tri_verts[base + k];
            let v = tri_verts[base + (k + 1) % 3];
            let (a, b) = if u < v { (u, v) } else { (v, u) };
            edge_entries.push((((a as u64) << 32) | (b as u64), (ti << 2) | k));
        }
    }
    edge_entries.sort_unstable();
    let mut idx = 0usize;
    let mut split_cnt = 0u32;
    while idx < edge_entries.len() {
        let ek = edge_entries[idx].0;
        let mut end = idx + 1;
        while end < edge_entries.len() && edge_entries[end].0 == ek {
            end += 1;
        }
        if end - idx == 2 {
            let (t0, k0) = (edge_entries[idx].1 >> 2, edge_entries[idx].1 & 3);
            let (t1, k1) = (edge_entries[idx + 1].1 >> 2, edge_entries[idx + 1].1 & 3);
            let (b0, b1) = (t0 * 6, t1 * 6);
            let (k0n, k1n) = ((k0 + 1) % 3, (k1 + 1) % 3);
            let (u0, v0) = (tri_verts[b0 + k0], tri_verts[b0 + k0n]);
            let (u1, v1) = (tri_verts[b1 + k1], tri_verts[b1 + k1n]);
            if u0 == v1 && v0 == u1 {
                let (ra0, rb0) = (tri_verts[b0 + 3 + k0], tri_verts[b0 + 3 + k0n]);
                let (ra1, rb1) = (tri_verts[b1 + 3 + k1], tri_verts[b1 + 3 + k1n]);
                let n_diff = if tri_has_nrm[t0] != 0 && tri_has_nrm[t1] != 0 {
                    let (nb0, nb1) = (t0 * 9, t1 * 9);
                    let d0 = tri_nrms[nb0 + k0 * 3] * tri_nrms[nb1 + k1n * 3]
                        + tri_nrms[nb0 + k0 * 3 + 1] * tri_nrms[nb1 + k1n * 3 + 1]
                        + tri_nrms[nb0 + k0 * 3 + 2] * tri_nrms[nb1 + k1n * 3 + 2];
                    let d1 = tri_nrms[nb0 + k0n * 3] * tri_nrms[nb1 + k1 * 3]
                        + tri_nrms[nb0 + k0n * 3 + 1] * tri_nrms[nb1 + k1 * 3 + 1]
                        + tri_nrms[nb0 + k0n * 3 + 2] * tri_nrms[nb1 + k1 * 3 + 2];
                    d0 < 0.9995 || d1 < 0.9995
                } else {
                    ra0 != rb1 || rb0 != ra1
                };
                if n_diff {
                    split_cnt += 1;
                }
            }
        }
        idx = end;
    }
    split_cnt
}

/// Preserved multi-node scene imported from a glTF 2.0 binary `.glb` asset.
pub struct ImportedGlbScene {
    pub parts: Vec<(String, PolyMesh)>,
    pub sockets: Vec<(String, crate::mesh::SocketAnchor)>,
}

fn json_to_extra_val(v: &Value) -> Option<crate::mesh::ExtraVal> {
    match v {
        Value::Null => Some(crate::mesh::ExtraVal::Null),
        Value::Bool(b) => Some(crate::mesh::ExtraVal::Bool(*b)),
        Value::Number(n) => n
            .as_f64()
            .filter(|f| f.is_finite() && (*f as f32).is_finite())
            .map(|f| crate::mesh::ExtraVal::Num(crate::det_math::canon_f64(f))),
        Value::String(s) => Some(crate::mesh::ExtraVal::Str(s.clone())),
        Value::Array(arr) => Some(crate::mesh::ExtraVal::Arr(
            arr.iter().filter_map(json_to_extra_val).collect(),
        )),
        Value::Object(_) => None,
    }
}

fn json_obj_to_extras_map(v: Option<&Value>, skip_mmcad_socket: bool) -> crate::mesh::ExtrasMap {
    let mut out = crate::mesh::ExtrasMap::new();
    let Some(obj) = v.and_then(|x| x.as_object()) else {
        return out;
    };
    for (k, val) in obj {
        if skip_mmcad_socket && k == "mmcad_socket" {
            continue;
        }
        if let Some(ev) = json_to_extra_val(val) {
            crate::mesh::extras_insert(&mut out, k.clone(), ev);
        }
    }
    out
}

fn sanitize_scene_node_name(raw: &str, fallback_prefix: &str) -> String {
    let mut clean = String::with_capacity(raw.len());
    let mut last_us = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if ch == '_' {
                if !last_us {
                    clean.push('_');
                    last_us = true;
                }
            } else {
                clean.push(ch);
                last_us = false;
            }
        } else if !last_us {
            clean.push('_');
            last_us = true;
        }
    }
    let trimmed = clean.trim_matches('_');
    if trimmed.is_empty() {
        return fallback_prefix.to_string();
    }
    let lower = trimmed.to_ascii_lowercase();
    let starts_digit = trimmed.as_bytes()[0].is_ascii_digit();
    let is_kw = matches!(
        trimmed,
        "def"
            | "assert"
            | "for"
            | "in"
            | "all"
            | "true"
            | "True"
            | "false"
            | "False"
            | "none"
            | "None"
            | "pi"
            | "PI"
    ) || matches!(lower.as_str(), "inf" | "infinity" | "nan");
    if starts_digit || is_kw {
        format!("{fallback_prefix}_{trimmed}")
    } else {
        trimmed.to_string()
    }
}

fn disambiguate_socket_name(base: &str, existing: &crate::mesh::SocketMap) -> String {
    if existing.binary_search_by(|(k, _)| k.as_str().cmp(base)).is_err() {
        return base.to_string();
    }
    let mut n = 2usize;
    loop {
        let cand = format!("{base}_{n}");
        if existing
            .binary_search_by(|(k, _)| k.as_str().cmp(cand.as_str()))
            .is_err()
        {
            return cand;
        }
        n += 1;
    }
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut o = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            o[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    o
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn extract_world_zup_euler_deg(world_m: &[[f64; 4]; 4], convert_yup: bool) -> Vec3 {
    const Z_TO_Y: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];
    const Y_TO_Z: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
    let mut r_raw = [[0.0f64; 3]; 3];
    for c in 0..3 {
        let x = world_m[0][c];
        let y = world_m[1][c];
        let z = world_m[2][c];
        let len = (x * x + y * y + z * z).sqrt();
        if len > 1e-12 {
            r_raw[0][c] = x / len;
            r_raw[1][c] = y / len;
            r_raw[2][c] = z / len;
        } else {
            r_raw[c][c] = 1.0;
        }
    }
    let det = r_raw[0][0] * (r_raw[1][1] * r_raw[2][2] - r_raw[1][2] * r_raw[2][1])
        - r_raw[0][1] * (r_raw[1][0] * r_raw[2][2] - r_raw[1][2] * r_raw[2][0])
        + r_raw[0][2] * (r_raw[1][0] * r_raw[2][1] - r_raw[1][1] * r_raw[2][0]);
    if det < 0.0 {
        for r in &mut r_raw {
            r[0] = -r[0];
        }
    }
    let r_z = if convert_yup {
        mat3_mul(Y_TO_Z, mat3_mul(r_raw, Z_TO_Y))
    } else {
        r_raw
    };
    let sin_y = (-r_z[2][0]).clamp(-1.0, 1.0);
    let ry = crate::det_math::asin(sin_y);
    let cos_y = crate::det_math::hypot(r_z[0][0], r_z[1][0]);
    let (rx, rz) = if cos_y > 1e-6 {
        (
            crate::det_math::atan2(r_z[2][1], r_z[2][2]),
            crate::det_math::atan2(r_z[1][0], r_z[0][0]),
        )
    } else if sin_y >= 0.0 {
        (crate::det_math::atan2(r_z[0][1], r_z[1][1]), 0.0)
    } else {
        (crate::det_math::atan2(-r_z[0][1], r_z[1][1]), 0.0)
    };
    let snap = |rad: f64| {
        let d = crate::det_math::to_degrees(rad);
        if d.abs() < 1e-11 { 0.0 } else { crate::det_math::canon_f64(d) }
    };
    Vec3::new(snap(rx), snap(ry), snap(rz))
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
fn parse_glb_root(bytes: &[u8], yup_override: Option<bool>) -> Result<(Value, Option<&[u8]>, bool), String> {
    if bytes.len() < 20 {
        return Err("GLB too short".into());
    }
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("GLB exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != 0x4654_6C67 {
        return Err("GLB invalid magic header (expected 'glTF')".into());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(format!("unsupported GLB version {version} (expected 2)"));
    }
    let mut off = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: Option<&[u8]> = None;
    while off + 8 <= bytes.len() {
        let clen = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as usize;
        let ctype = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
        off += 8;
        if off + clen > bytes.len() {
            return Err("GLB chunk length out of bounds".into());
        }
        let chunk = &bytes[off..off + clen];
        if ctype == 0x4E4F_534A {
            json_slice = Some(chunk);
        } else if ctype == 0x004E_4942 {
            bin_slice = Some(chunk);
        }
        off += clen;
    }
    let json_bytes = json_slice.ok_or("GLB missing JSON chunk")?;
    let gltf: Value = serde_json::from_slice(json_bytes).map_err(|e| format!("GLB JSON parse: {e}"))?;
    if let Some(req_exts) = gltf.get("extensionsRequired").and_then(|v| v.as_array()) {
        for ext_val in req_exts {
            if let Some(ext_name) = ext_val.as_str() {
                if ext_name == "KHR_meshopt_compression" || ext_name == "EXT_meshopt_compression" {
                    return Err(format!(
                        "GLB uses required extension '{ext_name}' which is not supported; decompress meshopt buffers before importing"
                    ));
                }
                if ext_name != "KHR_mesh_quantization" {
                    return Err(format!(
                        "GLB requires unsupported glTF extension '{ext_name}'"
                    ));
                }
            }
        }
    }

    // Determine whether to convert glTF Y-up -> Mmcad Z-up: (x, y, z) -> (x, -z, y).
    // Standard glTF 2.0 is strictly Y-up; legacy mmcad-core 0.2/0.4 GLBs without `asset.extras.mmcad_yup`
    // were emitted Z-up and are preserved transparently for backwards compatibility.
    let convert_yup = if let Some(explicit) = yup_override {
        explicit
    } else if let Some(flag) = gltf
        .get("asset")
        .and_then(|a| a.get("extras"))
        .and_then(|e| e.get("mmcad_yup"))
        .and_then(|v| v.as_bool())
    {
        flag
    } else {
        let gen = gltf
            .get("asset")
            .and_then(|a| a.get("generator"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        !(gen.starts_with("mmcad-core 0.2") || gen.starts_with("mmcad-core 0.4"))
    };
    Ok((gltf, bin_slice, convert_yup))
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
fn append_glb_mesh_primitives(
    out: &mut PolyMesh,
    mat_map: &mut HashMap<usize, u16>,
    mobj: &Value,
    world_m: &[[f64; 4]; 4],
    convert_yup: bool,
    accessors: &[Value],
    buffer_views: &[Value],
    mats_arr: Option<&Vec<Value>>,
    bin: &[u8],
    #[cfg(not(target_arch = "wasm32"))] is_mmcad_gen: bool,
    #[cfg(not(target_arch = "wasm32"))] has_textures: bool,
    #[cfg(not(target_arch = "wasm32"))] tri_verts: &mut Vec<usize>,
    #[cfg(not(target_arch = "wasm32"))] tri_nrms: &mut Vec<f32>,
    #[cfg(not(target_arch = "wasm32"))] tri_has_nrm: &mut Vec<u8>,
) -> Result<(), String> {
    let Some(prims) = mobj.get("primitives").and_then(|v| v.as_array()) else {
        return Ok(());
    };
    let flip_winding = mat4_det3(world_m) < 0.0;
    // Scope vertex welding per leaf mesh instance so touching components never fuse.
    let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::new();
    for prim in prims {
        // Mode defaults to 4 (TRIANGLES)
        let mode = prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4);
        if mode != 4 {
            continue;
        }
        let Some(pos_acc_i) = prim.get("attributes").and_then(|a| a.get("POSITION")).and_then(|v| v.as_u64()) else {
            continue;
        };
        let pos_acc = accessors.get(pos_acc_i as usize).ok_or("GLB POSITION accessor OOB")?;
        let pos_bv_i = pos_acc.get("bufferView").and_then(|v| v.as_u64()).ok_or("GLB POSITION missing bufferView")? as usize;
        let pos_bv = buffer_views.get(pos_bv_i).ok_or("GLB POSITION bufferView OOB")?;
        let pos_count = pos_acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let pos_ctype = pos_acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5126);
        let pos_norm = pos_acc.get("normalized").and_then(|v| v.as_bool()).unwrap_or(false);
        let pos_elem_sz = match pos_ctype {
            5120 | 5121 => 3usize,
            5122 | 5123 => 6usize,
            5126 => 12usize,
            other => return Err(format!("GLB unsupported POSITION componentType {other}")),
        };
        let pos_off = pos_bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize
            + pos_acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let pos_stride = pos_bv
            .get("byteStride")
            .and_then(|v| v.as_u64())
            .unwrap_or(pos_elem_sz as u64) as usize;
        if pos_stride < pos_elem_sz || pos_count == 0 || pos_off + (pos_count - 1) * pos_stride + pos_elem_sz > bin.len() {
            return Err("GLB POSITION buffer slice out of bounds".into());
        }

        let comp_step = match pos_ctype {
            5120 | 5121 => 1usize,
            5122 | 5123 => 2usize,
            _ => 4usize,
        };

        let mut local_v: Vec<usize> = Vec::with_capacity(pos_count);
        for i in 0..pos_count {
            let p_off = pos_off + i * pos_stride;
            let x = decode_glb_comp(bin, p_off, pos_ctype, pos_norm);
            let y = decode_glb_comp(bin, p_off + comp_step, pos_ctype, pos_norm);
            let z = decode_glb_comp(bin, p_off + 2 * comp_step, pos_ctype, pos_norm);
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("GLB contains non-finite vertex".into());
            }
            let wp_raw = mat4_transform_pt(world_m, Vec3::new(x, y, z));
            let wp = if convert_yup {
                Vec3::new(wp_raw.x, -wp_raw.z, wp_raw.y)
            } else {
                wp_raw
            };
            let vi = *weld.entry(weld_key(wp)).or_insert_with(|| out.add_vert(wp));
            local_v.push(vi);
        }

        // Optional PBR material
        let mat_slot: Option<u16> = prim
            .get("material")
            .and_then(|v| v.as_u64())
            .map(|mi| mi as usize)
            .and_then(|mi| {
                if let Some(&slot) = mat_map.get(&mi) {
                    return Some(slot);
                }
                let mval = mats_arr?.get(mi)?;
                let pbr = mval.get("pbrMetallicRoughness");
                let col = pbr
                    .and_then(|p| p.get("baseColorFactor"))
                    .and_then(|v| v.as_array())
                    .filter(|a| a.len() >= 3)
                    .map(|a| {
                        crate::export::linear_rgba_to_srgb([
                            a[0].as_f64().unwrap_or(0.7) as f32,
                            a[1].as_f64().unwrap_or(0.7) as f32,
                            a[2].as_f64().unwrap_or(0.7) as f32,
                            a.get(3).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
                        ])
                    })
                    .unwrap_or([0.72, 0.75, 0.80, 1.0]);
                let metallic = pbr.and_then(|p| p.get("metallicFactor")).and_then(|v| v.as_f64()).unwrap_or(0.1) as f32;
                let roughness = pbr.and_then(|p| p.get("roughnessFactor")).and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
                let name = mval.get("name").and_then(|v| v.as_str()).unwrap_or("imported_mat").to_string();
                let extras = json_obj_to_extras_map(mval.get("extras"), false);
                let slot = out.materials.len() as u16;
                out.materials.push(Material {
                    name,
                    color: col,
                    metallic,
                    roughness,
                    shader: None,
                    extras,
                });
                mat_map.insert(mi, slot);
                Some(slot)
            });

        #[cfg(not(target_arch = "wasm32"))]
        let attrs = prim.get("attributes").unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        let raw_uvs = read_glb_vec_attr(attrs, "TEXCOORD_0", 2, accessors, buffer_views, bin, pos_count);
        #[cfg(not(target_arch = "wasm32"))]
        let raw_nrms = read_glb_vec_attr(attrs, "NORMAL", 3, accessors, buffer_views, bin, pos_count);
        #[cfg(not(target_arch = "wasm32"))]
        let mut raw_ixs: Vec<usize> = Vec::new();

        #[cfg(not(target_arch = "wasm32"))]
        let keep_uvs = match &raw_uvs {
            None => false,
            Some(_) if !is_mmcad_gen || has_textures => true,
            Some(uvs) => {
                // Reject synthetic fallback triplanar_uv(p, n) on untextured mmcad-core GLBs
                !(0..pos_count).all(|k| {
                    let p = out.verts[local_v[k]];
                    let tol = 5e-4 * p.x.abs().max(p.y.abs()).max(p.z.abs()).max(1.0);
                    let (u, v) = (uvs[k * 2], uvs[k * 2 + 1]);
                    ((u - p.x).abs() < tol && (v - p.y).abs() < tol)
                        || ((u - p.y).abs() < tol && (v - p.z).abs() < tol)
                        || ((u - p.x).abs() < tol && (v - p.z).abs() < tol)
                })
            }
        };

        // Read triangle indices (or non-indexed triples)
        let indices: Vec<usize> = if let Some(idx_acc_i) = prim.get("indices").and_then(|v| v.as_u64()) {
            let idx_acc = accessors.get(idx_acc_i as usize).ok_or("GLB indices accessor OOB")?;
            let idx_bv_i = idx_acc.get("bufferView").and_then(|v| v.as_u64()).ok_or("GLB indices missing bufferView")? as usize;
            let idx_bv = buffer_views.get(idx_bv_i).ok_or("GLB indices bufferView OOB")?;
            let count = idx_acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let ctype = idx_acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5123);
            let ioff = idx_bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize
                + idx_acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let elem_sz = match ctype {
                5121 => 1usize,
                5123 => 2usize,
                5125 => 4usize,
                other => return Err(format!("GLB unsupported index componentType {other}")),
            };
            let istride = idx_bv
                .get("byteStride")
                .and_then(|v| v.as_u64())
                .unwrap_or(elem_sz as u64) as usize;
            if istride < elem_sz || count == 0 || ioff + (count - 1) * istride + elem_sz > bin.len() {
                return Err("GLB indices buffer out of bounds".into());
            }
            let mut v = Vec::with_capacity(count);
            #[cfg(not(target_arch = "wasm32"))]
            raw_ixs.reserve(count);
            for i in 0..count {
                let o = ioff + i * istride;
                let ix = match ctype {
                    5121 => bin[o] as usize,
                    5123 => u16::from_le_bytes([bin[o], bin[o + 1]]) as usize,
                    5125 => u32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]) as usize,
                    _ => 0,
                };
                if ix >= local_v.len() {
                    return Err("GLB index exceeds POSITION count".into());
                }
                v.push(local_v[ix]);
                #[cfg(not(target_arch = "wasm32"))]
                raw_ixs.push(ix);
            }
            v
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            raw_ixs.extend(0..local_v.len());
            local_v
        };

        for (ti, tri) in indices.chunks_exact(3).enumerate() {
            let _ = ti;
            if out.faces.len() >= MAX_IMPORT_FACES {
                return Err(format!("GLB exceeds max face budget ({MAX_IMPORT_FACES})"));
            }
            if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                let ordered = if flip_winding {
                    [tri[0], tri[2], tri[1]]
                } else {
                    [tri[0], tri[1], tri[2]]
                };
                let fi = out.add_face(SmallVec::from_slice(&ordered), 0, Some("imported"));
                if let Some(slot) = mat_slot {
                    out.faces[fi].mat_id = slot;
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let r0 = raw_ixs[ti * 3];
                    let r1 = raw_ixs[ti * 3 + 1];
                    let r2 = raw_ixs[ti * 3 + 2];
                    let r_ord = if flip_winding { [r0, r2, r1] } else { [r0, r1, r2] };
                    if keep_uvs {
                        if let Some(ref uvs) = raw_uvs {
                            for &r in &r_ord {
                                out.faces[fi].uvs.push([uvs[r * 2] as f32, uvs[r * 2 + 1] as f32]);
                            }
                        }
                    }
                    tri_verts.extend_from_slice(&[ordered[0], ordered[1], ordered[2], r_ord[0], r_ord[1], r_ord[2]]);
                    if let Some(ref ns) = raw_nrms {
                        for &r in &r_ord {
                            let v = Vec3::new(ns[r * 3], ns[r * 3 + 1], ns[r * 3 + 2]).normalized();
                            tri_nrms.push(v.x as f32);
                            tri_nrms.push(v.y as f32);
                            tri_nrms.push(v.z as f32);
                        }
                        tri_has_nrm.push(1);
                    } else {
                        tri_nrms.resize(tri_nrms.len() + 9, 0.0);
                        tri_has_nrm.push(0);
                    }
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = indices;
    }
    Ok(())
}

/// Import a glTF 2.0 binary `.glb` mesh from bytes with an optional explicit `yup` axis override.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
pub fn read_glb_bytes_with_opts(bytes: &[u8], yup_override: Option<bool>) -> Result<PolyMesh, String> {
    let (gltf, bin_opt, convert_yup) = parse_glb_root(bytes, yup_override)?;
    let bin = bin_opt.ok_or("GLB missing BIN chunk")?;
    let accessors = gltf.get("accessors").and_then(|v| v.as_array()).ok_or("GLB missing accessors")?;
    let buffer_views = gltf.get("bufferViews").and_then(|v| v.as_array()).ok_or("GLB missing bufferViews")?;
    let meshes_arr = gltf.get("meshes").and_then(|v| v.as_array()).ok_or("GLB missing meshes")?;
    let mats_arr = gltf.get("materials").and_then(|v| v.as_array());

    // Build node world transforms -> (mesh_idx, world_matrix) starting from active scene roots
    let mut mesh_instances: Vec<(usize, [[f64; 4]; 4])> = Vec::new();
    if let Some(nodes) = gltf.get("nodes").and_then(|v| v.as_array()) {
        let mut stack: Vec<(usize, [[f64; 4]; 4], usize)> = Vec::new();
        let active_scene_idx = gltf.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        if let Some(root_nodes) = gltf
            .get("scenes")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.get(active_scene_idx).or_else(|| arr.first()))
            .and_then(|sc| sc.get("nodes"))
            .and_then(|v| v.as_array())
        {
            for rn in root_nodes.iter().rev() {
                if let Some(ri) = rn.as_u64().map(|x| x as usize) {
                    if ri < nodes.len() {
                        stack.push((ri, mat4_identity(), 0));
                    }
                }
            }
        }
        if stack.is_empty() {
            let mut has_parent = vec![false; nodes.len()];
            for n in nodes {
                if let Some(ch) = n.get("children").and_then(|v| v.as_array()) {
                    for c in ch {
                        if let Some(ci) = c.as_u64().map(|x| x as usize) {
                            if ci < has_parent.len() {
                                has_parent[ci] = true;
                            }
                        }
                    }
                }
            }
            for (i, &hp) in has_parent.iter().enumerate() {
                if !hp {
                    stack.push((i, mat4_identity(), 0));
                }
            }
        }
        while let Some((ni, parent_m, depth)) = stack.pop() {
            if depth > 64 || ni >= nodes.len() {
                continue;
            }
            let local = node_local_matrix(&nodes[ni]);
            let world = mat4_mul(&parent_m, &local);
            if let Some(mi) = nodes[ni].get("mesh").and_then(|v| v.as_u64()) {
                mesh_instances.push((mi as usize, world));
            }
            if let Some(ch) = nodes[ni].get("children").and_then(|v| v.as_array()) {
                for c in ch {
                    if let Some(ci) = c.as_u64() {
                        stack.push((ci as usize, world, depth + 1));
                    }
                }
            }
        }
    }
    if mesh_instances.is_empty() {
        for i in 0..meshes_arr.len() {
            mesh_instances.push((i, mat4_identity()));
        }
    }

    let mut out = PolyMesh::new();
    let mut mat_map: HashMap<usize, u16> = HashMap::new();
    #[cfg(not(target_arch = "wasm32"))]
    let is_mmcad_gen = gltf
        .get("asset")
        .and_then(|a| a.get("generator"))
        .and_then(|g| g.as_str())
        .is_some_and(|g| g.starts_with("mmcad-core"));
    #[cfg(not(target_arch = "wasm32"))]
    let has_textures = gltf
        .get("textures")
        .and_then(|t| t.as_array())
        .is_some_and(|a| !a.is_empty());
    #[cfg(not(target_arch = "wasm32"))]
    let mut tri_verts: Vec<usize> = Vec::new();
    #[cfg(not(target_arch = "wasm32"))]
    let mut tri_nrms: Vec<f32> = Vec::new();
    #[cfg(not(target_arch = "wasm32"))]
    let mut tri_has_nrm: Vec<u8> = Vec::new();

    for (mesh_idx, world_m) in mesh_instances {
        let Some(mobj) = meshes_arr.get(mesh_idx) else { continue };
        append_glb_mesh_primitives(
            &mut out,
            &mut mat_map,
            mobj,
            &world_m,
            convert_yup,
            accessors,
            buffer_views,
            mats_arr,
            bin,
            #[cfg(not(target_arch = "wasm32"))]
            is_mmcad_gen,
            #[cfg(not(target_arch = "wasm32"))]
            has_textures,
            #[cfg(not(target_arch = "wasm32"))]
            &mut tri_verts,
            #[cfg(not(target_arch = "wasm32"))]
            &mut tri_nrms,
            #[cfg(not(target_arch = "wasm32"))]
            &mut tri_has_nrm,
        )?;
    }

    if out.faces.is_empty() {
        return Err("GLB contained no triangle meshes".into());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        out.imported_split_edges = count_glb_split_edges(&tri_verts, &tri_nrms, &tri_has_nrm);
    }
    ensure_outward_winding_if_closed(&mut out);
    Ok(out)
}

/// Import a glTF 2.0 binary `.glb` scene preserving per-node mesh boundaries, transforms,
/// sanitized names, PBR materials, `node.extras`, `material.extras`, and empty socket nodes.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
pub fn read_glb_scene_bytes_with_opts(
    bytes: &[u8],
    yup_override: Option<bool>,
) -> Result<ImportedGlbScene, String> {
    let (gltf, bin_opt, convert_yup) = parse_glb_root(bytes, yup_override)?;
    let accessors = gltf.get("accessors").and_then(|v| v.as_array()).map(Vec::as_slice).unwrap_or(&[]);
    let buffer_views = gltf.get("bufferViews").and_then(|v| v.as_array()).map(Vec::as_slice).unwrap_or(&[]);
    let meshes_arr = gltf.get("meshes").and_then(|v| v.as_array()).map(Vec::as_slice).unwrap_or(&[]);
    let mats_arr = gltf.get("materials").and_then(|v| v.as_array());
    #[cfg(not(target_arch = "wasm32"))]
    let is_mmcad_gen = gltf
        .get("asset")
        .and_then(|a| a.get("generator"))
        .and_then(|g| g.as_str())
        .is_some_and(|g| g.starts_with("mmcad-core"));
    #[cfg(not(target_arch = "wasm32"))]
    let has_textures = gltf
        .get("textures")
        .and_then(|t| t.as_array())
        .is_some_and(|a| !a.is_empty());

    let mut parts: Vec<(String, PolyMesh)> = Vec::new();
    let mut sockets: Vec<(String, crate::mesh::SocketAnchor)> = Vec::new();
    let mut total_faces = 0usize;

    if let Some(nodes) = gltf.get("nodes").and_then(|v| v.as_array()).filter(|a| !a.is_empty()) {
        let mut stack: Vec<(usize, [[f64; 4]; 4], usize, Option<usize>)> = Vec::new();
        let active_scene_idx = gltf.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        if let Some(root_nodes) = gltf
            .get("scenes")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.get(active_scene_idx).or_else(|| arr.first()))
            .and_then(|sc| sc.get("nodes"))
            .and_then(|v| v.as_array())
        {
            for rn in root_nodes.iter().rev() {
                if let Some(ri) = rn.as_u64().map(|x| x as usize) {
                    if ri < nodes.len() {
                        stack.push((ri, mat4_identity(), 0, None));
                    }
                }
            }
        }
        if stack.is_empty() {
            let mut has_parent = vec![false; nodes.len()];
            for n in nodes {
                if let Some(ch) = n.get("children").and_then(|v| v.as_array()) {
                    for c in ch {
                        if let Some(ci) = c.as_u64().map(|x| x as usize) {
                            if ci < has_parent.len() {
                                has_parent[ci] = true;
                            }
                        }
                    }
                }
            }
            for (i, &hp) in has_parent.iter().enumerate().rev() {
                if !hp {
                    stack.push((i, mat4_identity(), 0, None));
                }
            }
        }

        let mut visited = vec![false; nodes.len()];
        while let Some((ni, parent_m, depth, parent_part_idx)) = stack.pop() {
            if depth > 64 || ni >= nodes.len() || visited[ni] {
                continue;
            }
            visited[ni] = true;
            let node = &nodes[ni];
            let world_m = mat4_mul(&parent_m, &node_local_matrix(node));
            let next_parent = if let Some(mi) = node.get("mesh").and_then(|v| v.as_u64()).map(|x| x as usize) {
                let bin = bin_opt.ok_or("GLB missing BIN chunk")?;
                let mobj = meshes_arr.get(mi).ok_or("GLB node mesh index out of bounds")?;
                let mut part_mesh = PolyMesh::new();
                let mut mat_map: HashMap<usize, u16> = HashMap::new();
                #[cfg(not(target_arch = "wasm32"))]
                let mut tri_verts: Vec<usize> = Vec::new();
                #[cfg(not(target_arch = "wasm32"))]
                let mut tri_nrms: Vec<f32> = Vec::new();
                #[cfg(not(target_arch = "wasm32"))]
                let mut tri_has_nrm: Vec<u8> = Vec::new();
                append_glb_mesh_primitives(
                    &mut part_mesh,
                    &mut mat_map,
                    mobj,
                    &world_m,
                    convert_yup,
                    accessors,
                    buffer_views,
                    mats_arr,
                    bin,
                    #[cfg(not(target_arch = "wasm32"))]
                    is_mmcad_gen,
                    #[cfg(not(target_arch = "wasm32"))]
                    has_textures,
                    #[cfg(not(target_arch = "wasm32"))]
                    &mut tri_verts,
                    #[cfg(not(target_arch = "wasm32"))]
                    &mut tri_nrms,
                    #[cfg(not(target_arch = "wasm32"))]
                    &mut tri_has_nrm,
                )?;
                total_faces += part_mesh.faces.len();
                if total_faces > MAX_IMPORT_FACES {
                    return Err(format!("GLB exceeds max face budget ({MAX_IMPORT_FACES})"));
                }
                if !part_mesh.faces.is_empty() {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        part_mesh.imported_split_edges =
                            count_glb_split_edges(&tri_verts, &tri_nrms, &tri_has_nrm);
                    }
                    part_mesh.node_extras = json_obj_to_extras_map(node.get("extras"), true);
                    ensure_outward_winding_if_closed(&mut part_mesh);
                    let raw_name = node
                        .get("name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .or_else(|| {
                            mobj.get("name")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.trim().is_empty())
                        })
                        .unwrap_or("part");
                    let clean_name = sanitize_scene_node_name(raw_name, "part");
                    let pidx = parts.len();
                    parts.push((clean_name, part_mesh));
                    Some(pidx)
                } else {
                    None
                }
            } else {
                let has_children = node
                    .get("children")
                    .and_then(|v| v.as_array())
                    .is_some_and(|a| !a.is_empty());
                let is_mmcad_socket = node
                    .get("extras")
                    .and_then(|e| e.get("mmcad_socket"))
                    .and_then(|v| v.as_bool())
                    == Some(true);
                let is_camera = node.get("camera").is_some();
                if !is_camera && (is_mmcad_socket || !has_children) {
                    let wp_raw = mat4_transform_pt(&world_m, Vec3::ZERO);
                    let position = if convert_yup {
                        Vec3::new(wp_raw.x, -wp_raw.z, wp_raw.y)
                    } else {
                        wp_raw
                    };
                    let rotation_deg = extract_world_zup_euler_deg(&world_m, convert_yup);
                    let extras = json_obj_to_extras_map(node.get("extras"), true);
                    let raw_sname = node
                        .get("name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or("socket");
                    let clean_sname = sanitize_scene_node_name(raw_sname, "socket");
                    let anchor = crate::mesh::SocketAnchor {
                        position,
                        rotation_deg,
                        extras,
                    };
                    if let Some(pidx) = parent_part_idx.filter(|_| !has_children) {
                        let sname = disambiguate_socket_name(&clean_sname, &parts[pidx].1.sockets);
                        crate::mesh::sockets_insert(&mut parts[pidx].1.sockets, sname, anchor);
                    } else {
                        sockets.push((clean_sname, anchor));
                    }
                }
                None
            };
            if let Some(ch) = node.get("children").and_then(|v| v.as_array()) {
                for c in ch.iter().rev() {
                    if let Some(ci) = c.as_u64() {
                        stack.push((ci as usize, world_m, depth + 1, next_parent));
                    }
                }
            }
        }
    } else if !meshes_arr.is_empty() {
        let bin = bin_opt.ok_or("GLB missing BIN chunk")?;
        for mobj in meshes_arr {
            let mut part_mesh = PolyMesh::new();
            let mut mat_map: HashMap<usize, u16> = HashMap::new();
            #[cfg(not(target_arch = "wasm32"))]
            let mut tri_verts: Vec<usize> = Vec::new();
            #[cfg(not(target_arch = "wasm32"))]
            let mut tri_nrms: Vec<f32> = Vec::new();
            #[cfg(not(target_arch = "wasm32"))]
            let mut tri_has_nrm: Vec<u8> = Vec::new();
            append_glb_mesh_primitives(
                &mut part_mesh,
                &mut mat_map,
                mobj,
                &mat4_identity(),
                convert_yup,
                accessors,
                buffer_views,
                mats_arr,
                bin,
                #[cfg(not(target_arch = "wasm32"))]
                is_mmcad_gen,
                #[cfg(not(target_arch = "wasm32"))]
                has_textures,
                #[cfg(not(target_arch = "wasm32"))]
                &mut tri_verts,
                #[cfg(not(target_arch = "wasm32"))]
                &mut tri_nrms,
                #[cfg(not(target_arch = "wasm32"))]
                &mut tri_has_nrm,
            )?;
            total_faces += part_mesh.faces.len();
            if total_faces > MAX_IMPORT_FACES {
                return Err(format!("GLB exceeds max face budget ({MAX_IMPORT_FACES})"));
            }
            if !part_mesh.faces.is_empty() {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    part_mesh.imported_split_edges =
                        count_glb_split_edges(&tri_verts, &tri_nrms, &tri_has_nrm);
                }
                ensure_outward_winding_if_closed(&mut part_mesh);
                let raw_name = mobj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("part");
                let clean_name = sanitize_scene_node_name(raw_name, "part");
                parts.push((clean_name, part_mesh));
            }
        }
    }

    if parts.is_empty() && sockets.is_empty() {
        return Err("GLB contained no triangle meshes or transform sockets".into());
    }
    Ok(ImportedGlbScene { parts, sockets })
}

// --- Pure-Rust RFC 1951 DEFLATE + ZIP + 3MF XML importer (0 external crates) ---

struct DeflateBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> DeflateBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, buf: 0, bits: 0 }
    }

    #[inline]
    fn ensure(&mut self, n: u32) -> Result<(), String> {
        while self.bits < n && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
        if self.bits < n {
            return Err("3MF deflate stream truncated".into());
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32, String> {
        self.read_bits(1)
    }

    fn align_byte(&mut self) {
        self.pos -= (self.bits / 8) as usize;
        self.buf = 0;
        self.bits = 0;
    }

    fn read_u16_le(&mut self) -> Result<u16, String> {
        if self.pos + 2 > self.data.len() {
            return Err("3MF deflate stored block header truncated".into());
        }
        let v = u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(len).ok_or("3MF deflate block length overflow")?;
        if end > self.data.len() {
            return Err("3MF deflate stored block truncated".into());
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        const MAX_BITS: usize = 15;
        let mut counts = [0u16; MAX_BITS + 1];
        for &len in lengths {
            if (len as usize) > MAX_BITS {
                return Err("3MF deflate Huffman code length exceeds 15 bits".into());
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut left = 1i32;
        for &c in &counts[1..=MAX_BITS] {
            left <<= 1;
            left -= c as i32;
            if left < 0 {
                return Err("3MF deflate oversubscribed Huffman tree".into());
            }
        }
        let mut offsets = [0u16; MAX_BITS + 1];
        for len in 1..MAX_BITS {
            offsets[len + 1] = offsets[len] + counts[len];
        }
        let total = (offsets[MAX_BITS] + counts[MAX_BITS]) as usize;
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let l = len as usize;
                symbols[offsets[l] as usize] = sym as u16;
                offsets[l] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut DeflateBitReader) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15 {
            code |= br.read_bit()? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("3MF deflate invalid Huffman code".into())
    }
}

fn fixed_huff_tables() -> Result<(HuffTable, HuffTable), String> {
    let mut lit_lens = [0u8; 288];
    lit_lens[..=143].fill(8);
    lit_lens[144..=255].fill(9);
    lit_lens[256..=279].fill(7);
    lit_lens[280..=287].fill(8);
    let dist_lens = [5u8; 32];
    Ok((HuffTable::from_lengths(&lit_lens)?, HuffTable::from_lengths(&dist_lens)?))
}

fn dynamic_huff_tables(br: &mut DeflateBitReader) -> Result<(HuffTable, HuffTable), String> {
    const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 32 {
        return Err("3MF deflate dynamic Huffman header out of range".into());
    }
    let mut cl_lens = [0u8; 19];
    for &idx in CL_ORDER.iter().take(hclen) {
        cl_lens[idx] = br.read_bits(3)? as u8;
    }
    let cl_table = HuffTable::from_lengths(&cl_lens)?;
    let total = hlit + hdist;
    let mut lens = Vec::with_capacity(total);
    while lens.len() < total {
        let sym = cl_table.decode(br)?;
        match sym {
            0..=15 => lens.push(sym as u8),
            16 => {
                let prev = *lens.last().ok_or("3MF deflate invalid repeat code 16")?;
                let rep = br.read_bits(2)? as usize + 3;
                lens.resize(lens.len() + rep, prev);
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                lens.resize(lens.len() + rep, 0);
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                lens.resize(lens.len() + rep, 0);
            }
            _ => return Err("3MF deflate invalid code-length symbol".into()),
        }
        if lens.len() > total {
            return Err("3MF deflate dynamic Huffman lengths overflow".into());
        }
    }
    if lens[256] == 0 {
        return Err("3MF deflate missing end-of-block code".into());
    }
    Ok((
        HuffTable::from_lengths(&lens[..hlit])?,
        HuffTable::from_lengths(&lens[hlit..])?,
    ))
}

fn inflate_raw(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    let mut br = DeflateBitReader::new(data);
    let mut out = Vec::new();
    loop {
        let bfinal = br.read_bit()?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_u16_le()?;
                let nlen = br.read_u16_le()?;
                if len != !nlen {
                    return Err("3MF deflate stored block length mismatch".into());
                }
                if out.len().saturating_add(len as usize) > max_out {
                    return Err(format!("3MF decompressed entry exceeds max size ({max_out} bytes)"));
                }
                out.extend_from_slice(br.read_bytes(len as usize)?);
            }
            1 | 2 => {
                let (lit_table, dist_table) = if btype == 1 {
                    fixed_huff_tables()?
                } else {
                    dynamic_huff_tables(&mut br)?
                };
                loop {
                    let sym = lit_table.decode(&mut br)?;
                    if sym < 256 {
                        if out.len() >= max_out {
                            return Err(format!("3MF decompressed entry exceeds max size ({max_out} bytes)"));
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = (sym - 257) as usize;
                        if li >= LEN_BASE.len() {
                            return Err("3MF deflate invalid length symbol".into());
                        }
                        let len = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
                        let dsym = dist_table.decode(&mut br)? as usize;
                        if dsym >= DIST_BASE.len() {
                            return Err("3MF deflate invalid distance symbol".into());
                        }
                        let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("3MF deflate back-reference out of bounds".into());
                        }
                        if out.len().saturating_add(len) > max_out {
                            return Err(format!("3MF decompressed entry exceeds max size ({max_out} bytes)"));
                        }
                        for _ in 0..len {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err("3MF deflate invalid block type 3".into()),
        }
        if bfinal == 1 {
            break;
        }
    }
    Ok(out)
}

#[inline]
fn le_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn le_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

struct ZipEntry {
    name: String,
    method: u16,
    comp_size: usize,
    local_off: usize,
}

fn normalize_zip_path(raw: &str) -> String {
    raw.replace('\\', "/").trim_start_matches('/').to_string()
}

fn index_zip_entries(bytes: &[u8]) -> Result<Vec<ZipEntry>, String> {
    if bytes.len() < 30 {
        return Err("3MF archive too short".into());
    }
    // Prefer Central Directory via EOCD (handles bit-3 data descriptors cleanly)
    let min_eocd = bytes.len().saturating_sub(65_557);
    let mut eocd_pos: Option<usize> = None;
    for pos in (min_eocd..=bytes.len() - 22).rev() {
        if &bytes[pos..pos + 4] == b"PK\x05\x06" {
            let comment_len = le_u16(bytes, pos + 20) as usize;
            if pos + 22 + comment_len == bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    if let Some(ep) = eocd_pos {
        let total_entries = le_u16(bytes, ep + 10) as usize;
        let cd_size = le_u32(bytes, ep + 12) as usize;
        let cd_off = le_u32(bytes, ep + 16) as usize;
        if cd_off != usize::MAX && cd_off.checked_add(cd_size).is_some_and(|e| e <= ep) {
            let mut entries = Vec::with_capacity(total_entries.min(4096));
            let mut off = cd_off;
            let cd_end = cd_off + cd_size;
            while off + 46 <= cd_end && &bytes[off..off + 4] == b"PK\x01\x02" {
                let method = le_u16(bytes, off + 10);
                let comp_size = le_u32(bytes, off + 20) as usize;
                let fname_len = le_u16(bytes, off + 28) as usize;
                let extra_len = le_u16(bytes, off + 30) as usize;
                let cmt_len = le_u16(bytes, off + 32) as usize;
                let local_off = le_u32(bytes, off + 42) as usize;
                let name_end = off + 46 + fname_len;
                let next_off = name_end + extra_len + cmt_len;
                if next_off > cd_end {
                    return Err("3MF ZIP central directory entry out of bounds".into());
                }
                let name = std::str::from_utf8(&bytes[off + 46..name_end])
                    .map_err(|_| "3MF ZIP entry name is invalid UTF-8".to_string())?;
                entries.push(ZipEntry {
                    name: normalize_zip_path(name),
                    method,
                    comp_size,
                    local_off,
                });
                off = next_off;
            }
            if !entries.is_empty() {
                return Ok(entries);
            }
        }
    }

    // Fallback: sequential Local File Header scan
    let mut entries = Vec::new();
    let mut off = 0usize;
    while off + 30 <= bytes.len() && &bytes[off..off + 4] == b"PK\x03\x04" {
        let method = le_u16(bytes, off + 8);
        let comp_size = le_u32(bytes, off + 18) as usize;
        let fname_len = le_u16(bytes, off + 26) as usize;
        let extra_len = le_u16(bytes, off + 28) as usize;
        let name_start = off + 30;
        let name_end = name_start + fname_len;
        let data_start = name_end + extra_len;
        let data_end = data_start.checked_add(comp_size).ok_or("3MF ZIP entry overflow")?;
        if data_end > bytes.len() {
            return Err("3MF ZIP local entry out of bounds".into());
        }
        let name = std::str::from_utf8(&bytes[name_start..name_end])
            .map_err(|_| "3MF ZIP entry name is invalid UTF-8".to_string())?;
        entries.push(ZipEntry {
            name: normalize_zip_path(name),
            method,
            comp_size,
            local_off: off,
        });
        off = data_end;
    }
    if entries.is_empty() {
        return Err("3MF file is not a valid ZIP archive".into());
    }
    Ok(entries)
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn read_zip_entry(bytes: &[u8], entry: &ZipEntry) -> Result<Vec<u8>, String> {
    let off = entry.local_off;
    if off + 30 > bytes.len() || &bytes[off..off + 4] != b"PK\x03\x04" {
        return Err(format!("3MF ZIP local header invalid for '{}'", entry.name));
    }
    let fname_len = le_u16(bytes, off + 26) as usize;
    let extra_len = le_u16(bytes, off + 28) as usize;
    let data_start = off + 30 + fname_len + extra_len;
    let data_end = data_start.checked_add(entry.comp_size).ok_or("3MF ZIP entry size overflow")?;
    if data_end > bytes.len() {
        return Err(format!("3MF ZIP entry '{}' truncated", entry.name));
    }
    let payload = &bytes[data_start..data_end];
    match entry.method {
        0 => {
            if payload.len() > MAX_IMPORT_BYTES {
                return Err(format!("3MF entry exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
            }
            Ok(payload.to_vec())
        }
        8 => inflate_raw(payload, MAX_IMPORT_BYTES),
        other => Err(format!("3MF unsupported ZIP compression method {other} for '{}'", entry.name)),
    }
}

enum XmlToken<'a> {
    Start { name: &'a str, attrs: Vec<(&'a str, &'a str)>, self_closing: bool },
    End { name: &'a str },
}

fn strip_xml_ns(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn parse_xml_tokens(xml: &str) -> Result<Vec<XmlToken<'_>>, String> {
    let mut tokens = Vec::new();
    let b = xml.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        let Some(lt_rel) = b[i..].iter().position(|&c| c == b'<') else { break };
        i += lt_rel + 1;
        if i >= b.len() {
            return Err("3MF XML unexpected EOF after '<'".into());
        }
        if b[i] == b'?' {
            let Some(end_rel) = xml[i..].find("?>") else {
                return Err("3MF XML unterminated processing instruction".into());
            };
            i += end_rel + 2;
            continue;
        }
        if xml[i..].starts_with("!--") {
            let Some(end_rel) = xml[i..].find("-->") else {
                return Err("3MF XML unterminated comment".into());
            };
            i += end_rel + 3;
            continue;
        }
        if b[i] == b'!' {
            let Some(end_rel) = b[i..].iter().position(|&c| c == b'>') else {
                return Err("3MF XML unterminated declaration".into());
            };
            i += end_rel + 1;
            continue;
        }
        // Scan until '>' outside quotes
        let tag_start = i;
        let mut quote: Option<u8> = None;
        let mut tag_end: Option<usize> = None;
        while i < b.len() {
            let ch = b[i];
            if let Some(q) = quote {
                if ch == q {
                    quote = None;
                }
            } else if ch == b'"' || ch == b'\'' {
                quote = Some(ch);
            } else if ch == b'>' {
                tag_end = Some(i);
                i += 1;
                break;
            }
            i += 1;
        }
        let end = tag_end.ok_or("3MF XML unterminated tag")?;
        let mut inner = xml[tag_start..end].trim();
        if let Some(rest) = inner.strip_prefix('/') {
            let name = strip_xml_ns(rest.trim());
            tokens.push(XmlToken::End { name });
            continue;
        }
        let self_closing = if let Some(stripped) = inner.strip_suffix('/') {
            inner = stripped.trim_end();
            true
        } else {
            false
        };
        let ib = inner.as_bytes();
        let name_end = ib
            .iter()
            .position(|c| c.is_ascii_whitespace())
            .unwrap_or(ib.len());
        let name = strip_xml_ns(&inner[..name_end]);
        let mut attrs = Vec::new();
        let mut p = name_end;
        while p < ib.len() {
            while p < ib.len() && ib[p].is_ascii_whitespace() {
                p += 1;
            }
            if p >= ib.len() {
                break;
            }
            let k_start = p;
            while p < ib.len() && !ib[p].is_ascii_whitespace() && ib[p] != b'=' {
                p += 1;
            }
            let key = strip_xml_ns(&inner[k_start..p]);
            while p < ib.len() && ib[p].is_ascii_whitespace() {
                p += 1;
            }
            if p < ib.len() && ib[p] == b'=' {
                p += 1;
                while p < ib.len() && ib[p].is_ascii_whitespace() {
                    p += 1;
                }
                if p < ib.len() && (ib[p] == b'"' || ib[p] == b'\'') {
                    let q = ib[p];
                    p += 1;
                    let v_start = p;
                    while p < ib.len() && ib[p] != q {
                        p += 1;
                    }
                    let val = &inner[v_start..p];
                    if p < ib.len() {
                        p += 1;
                    }
                    attrs.push((key, val));
                }
            }
        }
        tokens.push(XmlToken::Start { name, attrs, self_closing });
    }
    Ok(tokens)
}

fn xml_attr<'a>(attrs: &[(&'a str, &'a str)], key: &str) -> Option<&'a str> {
    attrs.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)).map(|(_, v)| *v)
}

fn parse_3mf_unit_attr(raw: Option<&str>) -> Result<(LengthUnit, f64), String> {
    match raw.unwrap_or("millimeter").trim().to_ascii_lowercase().as_str() {
        "millimeter" | "millimetre" | "mm" | "" => Ok((LengthUnit::Mm, 1.0)),
        "centimeter" | "centimetre" | "cm" => Ok((LengthUnit::Cm, 1.0)),
        "meter" | "metre" | "m" => Ok((LengthUnit::M, 1.0)),
        "inch" | "in" => Ok((LengthUnit::In, 1.0)),
        "micron" | "micrometer" | "micrometre" => Ok((LengthUnit::Mm, 0.001)),
        "foot" | "feet" | "ft" => Ok((LengthUnit::Mm, 304.8)),
        other => Err(format!("3MF unsupported unit '{other}'")),
    }
}

fn parse_3mf_transform(raw: Option<&str>) -> Result<[[f64; 4]; 4], String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(mat4_identity());
    };
    let nums: Vec<f64> = s
        .split_whitespace()
        .map(|tok| tok.parse::<f64>().map_err(|_| format!("3MF invalid transform value '{tok}'")))
        .collect::<Result<Vec<_>, _>>()?;
    if nums.len() != 12 || nums.iter().any(|v| !v.is_finite()) {
        return Err("3MF transform must contain 12 finite numbers".into());
    }
    // 3MF row-vector affine matrix [m00 m01 m02  m10 m11 m12  m20 m21 m22  m30 m31 m32]
    Ok([
        [nums[0], nums[3], nums[6], nums[9]],
        [nums[1], nums[4], nums[7], nums[10]],
        [nums[2], nums[5], nums[8], nums[11]],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

#[derive(Clone)]
struct ThreeMfComponent {
    object_id: String,
    path: Option<String>,
    transform: [[f64; 4]; 4],
}

#[derive(Default)]
struct ThreeMfObject {
    verts: Vec<Vec3>,
    tris: Vec<[usize; 3]>,
    components: Vec<ThreeMfComponent>,
}

struct ThreeMfModel {
    unit: LengthUnit,
    coord_scale: f64,
    objects: HashMap<String, ThreeMfObject>,
    object_order: Vec<String>,
    build_items: Vec<ThreeMfComponent>,
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn parse_3mf_model(xml: &str) -> Result<ThreeMfModel, String> {
    let tokens = parse_xml_tokens(xml)?;
    let mut unit = LengthUnit::Mm;
    let mut coord_scale = 1.0;
    let mut objects: HashMap<String, ThreeMfObject> = HashMap::new();
    let mut object_order: Vec<String> = Vec::new();
    let mut build_items: Vec<ThreeMfComponent> = Vec::new();
    let mut cur_obj: Option<(String, ThreeMfObject)> = None;

    for tok in tokens {
        match tok {
            XmlToken::Start { name, attrs, self_closing } => {
                if name.eq_ignore_ascii_case("model") {
                    let (u, sc) = parse_3mf_unit_attr(xml_attr(&attrs, "unit"))?;
                    unit = u;
                    coord_scale = sc;
                } else if name.eq_ignore_ascii_case("object") {
                    let id = xml_attr(&attrs, "id")
                        .ok_or("3MF <object> missing id")?
                        .to_string();
                    let obj = ThreeMfObject::default();
                    if self_closing {
                        if !objects.contains_key(&id) {
                            object_order.push(id.clone());
                        }
                        objects.insert(id, obj);
                    } else {
                        cur_obj = Some((id, obj));
                    }
                } else if name.eq_ignore_ascii_case("vertex") {
                    if let Some((_, ref mut obj)) = cur_obj {
                        let x: f64 = xml_attr(&attrs, "x")
                            .ok_or("3MF <vertex> missing x")?
                            .parse()
                            .map_err(|e| format!("3MF vertex x: {e}"))?;
                        let y: f64 = xml_attr(&attrs, "y")
                            .ok_or("3MF <vertex> missing y")?
                            .parse()
                            .map_err(|e| format!("3MF vertex y: {e}"))?;
                        let z: f64 = xml_attr(&attrs, "z")
                            .ok_or("3MF <vertex> missing z")?
                            .parse()
                            .map_err(|e| format!("3MF vertex z: {e}"))?;
                        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                            return Err("3MF contains non-finite vertex coordinate".into());
                        }
                        obj.verts.push(Vec3::new(x, y, z));
                    }
                } else if name.eq_ignore_ascii_case("triangle") {
                    if let Some((_, ref mut obj)) = cur_obj {
                        if obj.tris.len() >= MAX_IMPORT_FACES {
                            return Err(format!("3MF exceeds max face budget ({MAX_IMPORT_FACES})"));
                        }
                        let v1: usize = xml_attr(&attrs, "v1")
                            .ok_or("3MF <triangle> missing v1")?
                            .parse()
                            .map_err(|e| format!("3MF triangle v1: {e}"))?;
                        let v2: usize = xml_attr(&attrs, "v2")
                            .ok_or("3MF <triangle> missing v2")?
                            .parse()
                            .map_err(|e| format!("3MF triangle v2: {e}"))?;
                        let v3: usize = xml_attr(&attrs, "v3")
                            .ok_or("3MF <triangle> missing v3")?
                            .parse()
                            .map_err(|e| format!("3MF triangle v3: {e}"))?;
                        obj.tris.push([v1, v2, v3]);
                    }
                } else if name.eq_ignore_ascii_case("component") {
                    if let Some((_, ref mut obj)) = cur_obj {
                        let oid = xml_attr(&attrs, "objectid")
                            .ok_or("3MF <component> missing objectid")?
                            .to_string();
                        let path = xml_attr(&attrs, "path").map(normalize_zip_path);
                        let transform = parse_3mf_transform(xml_attr(&attrs, "transform"))?;
                        obj.components.push(ThreeMfComponent {
                            object_id: oid,
                            path,
                            transform,
                        });
                    }
                } else if name.eq_ignore_ascii_case("item") {
                    let oid = xml_attr(&attrs, "objectid")
                        .ok_or("3MF <item> missing objectid")?
                        .to_string();
                    let path = xml_attr(&attrs, "path").map(normalize_zip_path);
                    let transform = parse_3mf_transform(xml_attr(&attrs, "transform"))?;
                    build_items.push(ThreeMfComponent {
                        object_id: oid,
                        path,
                        transform,
                    });
                }
            }
            XmlToken::End { name } => {
                if name.eq_ignore_ascii_case("object") {
                    if let Some((id, obj)) = cur_obj.take() {
                        if !objects.contains_key(&id) {
                            object_order.push(id.clone());
                        }
                        objects.insert(id, obj);
                    }
                }
            }
        }
    }

    Ok(ThreeMfModel {
        unit,
        coord_scale,
        objects,
        object_order,
        build_items,
    })
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn find_3mf_root_model_path(entries: &[ZipEntry], zip_bytes: &[u8]) -> Result<String, String> {
    if let Some(rels_entry) = entries.iter().find(|e| e.name.eq_ignore_ascii_case("_rels/.rels")) {
        if let Ok(rels_raw) = read_zip_entry(zip_bytes, rels_entry) {
            if let Ok(rels_xml) = std::str::from_utf8(&rels_raw) {
                if let Ok(tokens) = parse_xml_tokens(rels_xml) {
                    for tok in tokens {
                        if let XmlToken::Start { name, attrs, .. } = tok {
                            if name.eq_ignore_ascii_case("Relationship") {
                                let rel_type = xml_attr(&attrs, "Type").unwrap_or("");
                                if rel_type.ends_with("/3dmodel") {
                                    if let Some(target) = xml_attr(&attrs, "Target") {
                                        let norm = normalize_zip_path(target);
                                        if !norm.is_empty() {
                                            return Ok(norm);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(entry) = entries.iter().find(|e| e.name.eq_ignore_ascii_case("3D/3dmodel.model")) {
        return Ok(entry.name.clone());
    }
    entries
        .iter()
        .find(|e| e.name.to_ascii_lowercase().ends_with(".model"))
        .map(|e| e.name.clone())
        .ok_or_else(|| "3MF archive missing .model entry".to_string())
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn load_3mf_model<'a>(
    path: &str,
    entries: &[ZipEntry],
    zip_bytes: &[u8],
    models: &'a mut HashMap<String, ThreeMfModel>,
) -> Result<&'a ThreeMfModel, String> {
    let key = normalize_zip_path(path).to_ascii_lowercase();
    if !models.contains_key(&key) {
        let entry = entries
            .iter()
            .find(|e| e.name.to_ascii_lowercase() == key)
            .ok_or_else(|| format!("3MF archive missing referenced model '{path}'"))?;
        let raw = read_zip_entry(zip_bytes, entry)?;
        let xml = std::str::from_utf8(&raw).map_err(|e| format!("3MF model invalid UTF-8: {e}"))?;
        let model = parse_3mf_model(xml)?;
        models.insert(key.clone(), model);
    }
    Ok(models.get(&key).unwrap())
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn emit_3mf_object(
    model_key: &str,
    object_id: &str,
    world_m: [[f64; 4]; 4],
    unit_scale: f64,
    depth: usize,
    entries: &[ZipEntry],
    zip_bytes: &[u8],
    models: &mut HashMap<String, ThreeMfModel>,
    out: &mut PolyMesh,
) -> Result<(), String> {
    if depth > 64 {
        return Err("3MF component recursion exceeds depth limit".into());
    }
    let (verts, tris, components) = {
        let model = models
            .get(model_key)
            .ok_or_else(|| format!("3MF model '{model_key}' not loaded"))?;
        let obj = model
            .objects
            .get(object_id)
            .ok_or_else(|| format!("3MF unknown object id '{object_id}'"))?;
        (obj.verts.clone(), obj.tris.clone(), obj.components.clone())
    };

    if !tris.is_empty() {
        let flip_winding = mat4_det3(&world_m) < 0.0;
        // Scope vertex welding per leaf component mesh so touching siblings stay separate shells.
        let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::new();
        let mut local_v = Vec::with_capacity(verts.len());
        for &v in &verts {
            let p = mat4_transform_pt(&world_m, v) * unit_scale;
            let vi = *weld.entry(weld_key(p)).or_insert_with(|| out.add_vert(p));
            local_v.push(vi);
        }
        for [i0, i1, i2] in tris {
            if out.faces.len() >= MAX_IMPORT_FACES {
                return Err(format!("3MF exceeds max face budget ({MAX_IMPORT_FACES})"));
            }
            if i0 >= local_v.len() || i1 >= local_v.len() || i2 >= local_v.len() {
                return Err("3MF triangle vertex index out of bounds".into());
            }
            let a = local_v[i0];
            let b = local_v[i1];
            let c = local_v[i2];
            if a != b && b != c && c != a {
                let ordered = if flip_winding { [a, c, b] } else { [a, b, c] };
                out.add_face(SmallVec::from_slice(&ordered), 0, Some("imported"));
            }
        }
    }

    for comp in components {
        let next_key = if let Some(ref p) = comp.path {
            let _ = load_3mf_model(p, entries, zip_bytes, models)?;
            normalize_zip_path(p).to_ascii_lowercase()
        } else {
            model_key.to_string()
        };
        let next_m = mat4_mul(&world_m, &comp.transform);
        emit_3mf_object(
            &next_key,
            &comp.object_id,
            next_m,
            unit_scale,
            depth + 1,
            entries,
            zip_bytes,
            models,
            out,
        )?;
    }
    Ok(())
}

/// Import a `.3mf` archive from bytes, returning the merged `PolyMesh` and its declared `LengthUnit`.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
pub fn read_3mf_bytes_with_unit(bytes: &[u8]) -> Result<(PolyMesh, LengthUnit), String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("3MF exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let entries = index_zip_entries(bytes)?;
    let root_path = find_3mf_root_model_path(&entries, bytes)?;
    let root_key = normalize_zip_path(&root_path).to_ascii_lowercase();

    let mut models: HashMap<String, ThreeMfModel> = HashMap::new();
    let (unit, coord_scale, build_items, object_order) = {
        let m = load_3mf_model(&root_path, &entries, bytes, &mut models)?;
        (m.unit, m.coord_scale, m.build_items.clone(), m.object_order.clone())
    };

    let mut out = PolyMesh::new();

    if build_items.is_empty() {
        // Only emit unreferenced root objects so nested component-in-component trees are not double-counted.
        let mut referenced: std::collections::HashSet<(String, String)> =
            std::collections::HashSet::new();
        if let Some(root_model) = models.get(&root_key) {
            for obj in root_model.objects.values() {
                for comp in &obj.components {
                    let ck = comp
                        .path
                        .as_deref()
                        .map(|p| normalize_zip_path(p).to_ascii_lowercase())
                        .unwrap_or_else(|| root_key.clone());
                    referenced.insert((ck, comp.object_id.clone()));
                }
            }
        }
        for oid in &object_order {
            if referenced.contains(&(root_key.clone(), oid.clone())) {
                continue;
            }
            emit_3mf_object(
                &root_key,
                oid,
                mat4_identity(),
                coord_scale,
                0,
                &entries,
                bytes,
                &mut models,
                &mut out,
            )?;
        }
    } else {
        for item in build_items {
            let item_key = if let Some(ref p) = item.path {
                let _ = load_3mf_model(p, &entries, bytes, &mut models)?;
                normalize_zip_path(p).to_ascii_lowercase()
            } else {
                root_key.clone()
            };
            emit_3mf_object(
                &item_key,
                &item.object_id,
                item.transform,
                coord_scale,
                0,
                &entries,
                bytes,
                &mut models,
                &mut out,
            )?;
        }
    }

    if out.faces.is_empty() {
        return Err("3MF contained no valid triangle meshes".into());
    }
    ensure_outward_winding_if_closed(&mut out);
    Ok((out, unit))
}

/// Import a `.3mf` archive from bytes.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
pub fn read_3mf_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    read_3mf_bytes_with_unit(bytes).map(|(mesh, _)| mesh)
}

const MAX_STEP_ENTITIES: usize = 500_000;
const MAX_BSPLINE_DEGREE: usize = 16;
const MAX_BSPLINE_CTRL_DIM: usize = 256;
const MAX_BSPLINE_CTRL_PTS: usize = 16_384;
const MAX_BSPLINE_DISTINCT_KNOTS: usize = 512;
const MAX_BSPLINE_KNOT_MULTIPLICITY: usize = 32;
const MAX_BSPLINE_KNOT_VECTOR_LEN: usize = 1_024;

fn step_split_top_level<'a>(s: &'a str, sep: char) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut start = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_str = false;
            }
        } else if b == b'\'' {
            in_str = true;
        } else if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth = depth.saturating_sub(1);
        } else if b == sep as u8 && depth == 0 {
            out.push(s[start..i].trim());
            start = i + 1;
        }
        i += 1;
    }
    let tail = s[start..].trim();
    if !tail.is_empty() || !out.is_empty() {
        out.push(tail);
    }
    out
}

fn step_unwrap_parens(s: &str) -> &str {
    let t = s.trim();
    if t.starts_with('(') && t.ends_with(')') && t.len() >= 2 {
        &t[1..t.len() - 1]
    } else {
        t
    }
}

fn step_parse_ref(s: &str) -> Result<u64, String> {
    let t = s.trim();
    let rest = t
        .strip_prefix('#')
        .ok_or_else(|| format!("STEP expected entity reference, got '{t}'"))?;
    rest.parse::<u64>()
        .map_err(|e| format!("STEP invalid entity reference '{t}': {e}"))
}

fn step_parse_bool(s: &str) -> Option<bool> {
    match s.trim() {
        ".T." | ".t." => Some(true),
        ".F." | ".f." => Some(false),
        _ => None,
    }
}

fn step_parse_knot_multiplicities(raw: &str, deg: usize, axis: char) -> Result<Vec<usize>, String> {
    let inner = raw
        .trim()
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .ok_or_else(|| format!("STEP B_SPLINE_SURFACE_WITH_KNOTS {axis}_multiplicities must be a list"))?;
    let items = step_split_top_level(inner, ',');
    if items.is_empty() || items.len() > MAX_BSPLINE_DISTINCT_KNOTS {
        return Err(format!(
            "STEP B_SPLINE_SURFACE_WITH_KNOTS {axis}_multiplicities count {} exceeds safe upper bound ({MAX_BSPLINE_DISTINCT_KNOTS})",
            items.len()
        ));
    }
    let mut mults = Vec::with_capacity(items.len());
    let mut total = 0usize;
    let deg_limit = deg.saturating_add(1).min(MAX_BSPLINE_KNOT_MULTIPLICITY);
    for it in items {
        let m: i64 = it
            .trim()
            .parse()
            .map_err(|_| format!("STEP B_SPLINE_SURFACE_WITH_KNOTS invalid {axis} knot multiplicity '{it}'"))?;
        if m < 1 || (m as u64) > (deg_limit as u64) {
            return Err(format!(
                "STEP B_SPLINE_SURFACE_WITH_KNOTS {axis} knot multiplicity {m} exceeds safe upper bound ({deg_limit})"
            ));
        }
        let mu = m as usize;
        total = total
            .checked_add(mu)
            .ok_or_else(|| format!("STEP B_SPLINE_SURFACE_WITH_KNOTS {axis} knot multiplicity sum overflow"))?;
        if total > MAX_BSPLINE_KNOT_VECTOR_LEN {
            return Err(format!(
                "STEP B_SPLINE_SURFACE_WITH_KNOTS {axis} expanded knot vector length exceeds safe upper bound ({MAX_BSPLINE_KNOT_VECTOR_LEN})"
            ));
        }
        mults.push(mu);
    }
    Ok(mults)
}

fn step_parse_knots(raw: &str, mults: &[usize], axis: char) -> Result<Vec<f64>, String> {
    let inner = raw
        .trim()
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .ok_or_else(|| format!("STEP B_SPLINE_SURFACE_WITH_KNOTS {axis}_knots must be a list"))?;
    let items = step_split_top_level(inner, ',');
    if items.len() != mults.len() {
        return Err(format!(
            "STEP B_SPLINE_SURFACE_WITH_KNOTS {axis} knot count ({}) != multiplicity count ({})",
            items.len(),
            mults.len()
        ));
    }
    let total_len: usize = mults.iter().sum();
    let mut expanded = Vec::with_capacity(total_len);
    let mut prev = f64::NEG_INFINITY;
    for (it, &m) in items.iter().zip(mults.iter()) {
        let k: f64 = it
            .trim()
            .parse()
            .map_err(|_| format!("STEP B_SPLINE_SURFACE_WITH_KNOTS invalid {axis} knot '{it}'"))?;
        if !k.is_finite() || k < prev {
            return Err(format!(
                "STEP B_SPLINE_SURFACE_WITH_KNOTS {axis} knots must be finite and non-decreasing"
            ));
        }
        prev = k;
        for _ in 0..m {
            expanded.push(k);
        }
    }
    Ok(expanded)
}

fn step_eval_bspline_basis(knots: &[f64], deg: usize, n_ctrl: usize, u: f64) -> Vec<f64> {
    let mut basis = vec![0.0f64; n_ctrl];
    let last_u = knots[n_ctrl];
    if (u - last_u).abs() <= 1e-12 {
        basis[n_ctrl - 1] = 1.0;
        return basis;
    }
    for i in 0..n_ctrl {
        if u >= knots[i] && u < knots[i + 1] {
            basis[i] = 1.0;
            break;
        }
    }
    for d in 1..=deg {
        for i in 0..n_ctrl {
            let d1 = knots[i + d] - knots[i];
            let t1 = if d1.abs() > 1e-15 {
                ((u - knots[i]) / d1) * basis[i]
            } else {
                0.0
            };
            let t2 = if i + 1 < n_ctrl {
                let d2 = knots[i + d + 1] - knots[i + 1];
                if d2.abs() > 1e-15 {
                    ((knots[i + d + 1] - u) / d2) * basis[i + 1]
                } else {
                    0.0
                }
            } else {
                0.0
            };
            basis[i] = t1 + t2;
        }
    }
    basis
}

fn step_strip_comments_and_split(data: &str) -> Result<Vec<(u64, &str)>, String> {
    let mut out = Vec::new();
    let bytes = data.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    let mut stmt_start = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if b == b'\'' {
            in_str = true;
            i += 1;
            continue;
        }
        if b == b';' {
            let stmt = data[stmt_start..i].trim();
            stmt_start = i + 1;
            if let Some(rest) = stmt.strip_prefix('#') {
                if let Some(eq) = rest.find('=') {
                    if let Ok(id) = rest[..eq].trim().parse::<u64>() {
                        if out.len() >= MAX_STEP_ENTITIES {
                            return Err(format!(
                                "STEP exceeds max entity budget ({MAX_STEP_ENTITIES})"
                            ));
                        }
                        out.push((id, rest[eq + 1..].trim()));
                    }
                }
            }
        }
        i += 1;
    }
    Ok(out)
}

fn step_extract_complex_sub<'a>(body: &'a str, name: &str) -> Option<&'a str> {
    let inner = body.trim().strip_prefix('(')?.strip_suffix(')')?;
    let bytes = inner.as_bytes();
    let nb = name.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'\'' {
            in_str = true;
            i += 1;
            continue;
        }
        if depth == 0 && i + nb.len() < bytes.len() && inner[i..i + nb.len()].eq_ignore_ascii_case(name) {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_';
            let mut j = i + nb.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if prev_ok && j < bytes.len() && bytes[j] == b'(' {
                let start = j + 1;
                let mut d = 1usize;
                let mut k = start;
                let mut qs = false;
                while k < bytes.len() && d > 0 {
                    let c = bytes[k];
                    if qs {
                        if c == b'\'' {
                            if k + 1 < bytes.len() && bytes[k + 1] == b'\'' {
                                k += 2;
                                continue;
                            }
                            qs = false;
                        }
                    } else if c == b'\'' {
                        qs = true;
                    } else if c == b'(' {
                        d += 1;
                    } else if c == b')' {
                        d -= 1;
                        if d == 0 {
                            return Some(inner[start..k].trim());
                        }
                    }
                    k += 1;
                }
            }
        }
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth = depth.saturating_sub(1);
        }
        i += 1;
    }
    None
}

fn step_parse_bspline_surface(
    body: &str,
    points: &HashMap<u64, Vec3>,
) -> Result<(Vec<Vec<Vec3>>, Option<Vec<Vec<f64>>>, usize, usize, Vec<f64>, Vec<f64>), String> {
    let (u_deg_s, v_deg_s, grid_s, u_mult_s, v_mult_s, u_knot_s, v_knot_s, weights_s) =
        if body.trim_start().starts_with('(') {
            let bs = step_extract_complex_sub(body, "B_SPLINE_SURFACE")
                .ok_or("STEP complex B_SPLINE_SURFACE_WITH_KNOTS missing B_SPLINE_SURFACE")?;
            let bk = step_extract_complex_sub(body, "B_SPLINE_SURFACE_WITH_KNOTS")
                .ok_or("STEP complex entity missing B_SPLINE_SURFACE_WITH_KNOTS")?;
            let ba = step_split_top_level(bs, ',');
            let ka = step_split_top_level(bk, ',');
            if ba.len() < 3 || ka.len() < 4 {
                return Err("STEP complex B_SPLINE_SURFACE_WITH_KNOTS has too few arguments".into());
            }
            let ws = step_extract_complex_sub(body, "RATIONAL_B_SPLINE_SURFACE");
            (ba[0], ba[1], ba[2], ka[0], ka[1], ka[2], ka[3], ws)
        } else {
            let open = body
                .find('(')
                .ok_or("STEP B_SPLINE_SURFACE_WITH_KNOTS missing '('")?;
            let close = body
                .rfind(')')
                .ok_or("STEP B_SPLINE_SURFACE_WITH_KNOTS missing ')'")?;
            let args = step_split_top_level(&body[open + 1..close], ',');
            if args.len() < 12 {
                return Err("STEP B_SPLINE_SURFACE_WITH_KNOTS has too few arguments".into());
            }
            (args[1], args[2], args[3], args[8], args[9], args[10], args[11], None)
        };

    let u_deg: usize = u_deg_s
        .trim()
        .parse()
        .map_err(|_| format!("STEP B_SPLINE_SURFACE_WITH_KNOTS invalid u_degree '{u_deg_s}'"))?;
    let v_deg: usize = v_deg_s
        .trim()
        .parse()
        .map_err(|_| format!("STEP B_SPLINE_SURFACE_WITH_KNOTS invalid v_degree '{v_deg_s}'"))?;
    if u_deg == 0 || v_deg == 0 || u_deg > MAX_BSPLINE_DEGREE || v_deg > MAX_BSPLINE_DEGREE {
        return Err(format!(
            "STEP B_SPLINE_SURFACE_WITH_KNOTS degree ({u_deg}, {v_deg}) exceeds safe upper bound ({MAX_BSPLINE_DEGREE})"
        ));
    }

    // Validate knot multiplicities before allocating expanded knot vectors or control-point grids.
    let u_mults = step_parse_knot_multiplicities(u_mult_s, u_deg, 'u')?;
    let v_mults = step_parse_knot_multiplicities(v_mult_s, v_deg, 'v')?;
    let u_knots = step_parse_knots(u_knot_s, &u_mults, 'u')?;
    let v_knots = step_parse_knots(v_knot_s, &v_mults, 'v')?;

    let row_strs = step_split_top_level(step_unwrap_parens(grid_s), ',');
    let nu = row_strs.len();
    if nu < u_deg + 1 || nu > MAX_BSPLINE_CTRL_DIM {
        return Err(format!(
            "STEP B_SPLINE_SURFACE_WITH_KNOTS u control-point rows ({nu}) out of bounds ({}..={MAX_BSPLINE_CTRL_DIM})",
            u_deg + 1
        ));
    }
    let mut ctrl = Vec::with_capacity(nu);
    let mut nv = 0usize;
    for (ri, rs) in row_strs.iter().enumerate() {
        let cols = step_split_top_level(step_unwrap_parens(rs), ',');
        if ri == 0 {
            nv = cols.len();
            if nv < v_deg + 1 || nv > MAX_BSPLINE_CTRL_DIM || nu.saturating_mul(nv) > MAX_BSPLINE_CTRL_PTS {
                return Err(format!(
                    "STEP B_SPLINE_SURFACE_WITH_KNOTS control grid {nu}x{nv} exceeds safe upper bound ({MAX_BSPLINE_CTRL_PTS})"
                ));
            }
        } else if cols.len() != nv {
            return Err("STEP B_SPLINE_SURFACE_WITH_KNOTS control grid is not rectangular".into());
        }
        let mut row = Vec::with_capacity(nv);
        for cs in cols {
            let pid = step_parse_ref(cs)?;
            let p = *points
                .get(&pid)
                .ok_or_else(|| format!("STEP B_SPLINE_SURFACE_WITH_KNOTS missing point #{pid}"))?;
            row.push(p);
        }
        ctrl.push(row);
    }

    if u_knots.len() != nu + u_deg + 1 || v_knots.len() != nv + v_deg + 1 {
        return Err(format!(
            "STEP B_SPLINE_SURFACE_WITH_KNOTS knot count mismatch (u: {} vs {}, v: {} vs {})",
            u_knots.len(),
            nu + u_deg + 1,
            v_knots.len(),
            nv + v_deg + 1
        ));
    }

    let weights = if let Some(ws) = weights_s {
        let w_rows = step_split_top_level(step_unwrap_parens(ws), ',');
        if w_rows.len() != nu {
            return Err("STEP RATIONAL_B_SPLINE_SURFACE weight row count mismatch".into());
        }
        let mut wg = Vec::with_capacity(nu);
        for wr in w_rows {
            let w_cols = step_split_top_level(step_unwrap_parens(wr), ',');
            if w_cols.len() != nv {
                return Err("STEP RATIONAL_B_SPLINE_SURFACE weight column count mismatch".into());
            }
            let mut row = Vec::with_capacity(nv);
            for wc in w_cols {
                let w: f64 = wc
                    .trim()
                    .parse()
                    .map_err(|_| format!("STEP invalid B-spline weight '{wc}'"))?;
                if !w.is_finite() || w <= 0.0 {
                    return Err("STEP B-spline weights must be finite and positive".into());
                }
                row.push(w);
            }
            wg.push(row);
        }
        Some(wg)
    } else {
        None
    };

    Ok((ctrl, weights, u_deg, v_deg, u_knots, v_knots))
}

/// Import a faceted ISO 10303-21 STEP file (plus bounded `B_SPLINE_SURFACE_WITH_KNOTS` surfaces)
/// from bytes, enforcing strict knot-multiplicity and control-grid memory guards.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
pub fn read_step_bytes_with_unit(bytes: &[u8]) -> Result<(PolyMesh, LengthUnit), String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("STEP exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| format!("STEP invalid UTF-8: {e}"))?;
    let data_pos = text
        .find("DATA;")
        .ok_or("STEP missing DATA; section")?;
    let after_data = &text[data_pos + 5..];
    let end_pos = after_data
        .find("ENDSEC;")
        .ok_or("STEP missing ENDSEC; in DATA section")?;
    let stmts = step_strip_comments_and_split(&after_data[..end_pos])?;

    let mut unit = LengthUnit::Mm;
    let mut saw_inch = false;
    let mut points: HashMap<u64, Vec3> = HashMap::new();
    let mut vertex_pts: HashMap<u64, u64> = HashMap::new();
    let mut edge_curves: HashMap<u64, (u64, u64)> = HashMap::new();
    let mut oriented_edges: HashMap<u64, (u64, bool)> = HashMap::new();
    let mut edge_loops: HashMap<u64, Vec<u64>> = HashMap::new();
    let mut poly_loops: HashMap<u64, Vec<u64>> = HashMap::new();
    let mut face_bounds: HashMap<u64, (u64, bool)> = HashMap::new();
    let mut faces: Vec<(Vec<u64>, u64, bool)> = Vec::new();
    let mut bspline_ids: HashMap<u64, &str> = HashMap::new();

    for (id, body) in stmts {
        let bt = body.trim();
        if bt.starts_with('(') {
            if bt.contains("CONVERSION_BASED_UNIT") && bt.contains("'INCH'") {
                saw_inch = true;
            } else if !saw_inch && bt.contains("LENGTH_UNIT") && bt.contains("SI_UNIT") {
                if bt.contains(".CENTI.") {
                    unit = LengthUnit::Cm;
                } else if bt.contains("$,.METRE.") {
                    unit = LengthUnit::M;
                } else {
                    unit = LengthUnit::Mm;
                }
            }
            if bt.contains("B_SPLINE_SURFACE_WITH_KNOTS") {
                bspline_ids.insert(id, bt);
            }
            continue;
        }
        let Some(paren) = bt.find('(') else { continue };
        let Some(close) = bt.rfind(')') else { continue };
        let kind = bt[..paren].trim();
        let args_raw = &bt[paren + 1..close];

        if kind.eq_ignore_ascii_case("CARTESIAN_POINT") {
            let args = step_split_top_level(args_raw, ',');
            if args.len() < 2 {
                continue;
            }
            let coords = step_split_top_level(step_unwrap_parens(args[1]), ',');
            if coords.len() >= 3 {
                let x: f64 = coords[0].parse().map_err(|_| format!("STEP point #{id} bad x"))?;
                let y: f64 = coords[1].parse().map_err(|_| format!("STEP point #{id} bad y"))?;
                let z: f64 = coords[2].parse().map_err(|_| format!("STEP point #{id} bad z"))?;
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    return Err(format!("STEP point #{id} contains non-finite coordinate"));
                }
                points.insert(id, Vec3::new(x, y, z));
            }
        } else if kind.eq_ignore_ascii_case("VERTEX_POINT") {
            let args = step_split_top_level(args_raw, ',');
            if args.len() >= 2 {
                vertex_pts.insert(id, step_parse_ref(args[1])?);
            }
        } else if kind.eq_ignore_ascii_case("EDGE_CURVE") {
            let args = step_split_top_level(args_raw, ',');
            if args.len() >= 3 {
                edge_curves.insert(id, (step_parse_ref(args[1])?, step_parse_ref(args[2])?));
            }
        } else if kind.eq_ignore_ascii_case("ORIENTED_EDGE") {
            let args = step_split_top_level(args_raw, ',');
            if args.len() >= 5 {
                let ec = step_parse_ref(args[3])?;
                let ss = step_parse_bool(args[4]).unwrap_or(true);
                oriented_edges.insert(id, (ec, ss));
            }
        } else if kind.eq_ignore_ascii_case("EDGE_LOOP") {
            let args = step_split_top_level(args_raw, ',');
            if args.len() >= 2 {
                let refs = step_split_top_level(step_unwrap_parens(args[1]), ',');
                let mut list = Vec::with_capacity(refs.len());
                for r in refs {
                    if !r.is_empty() {
                        list.push(step_parse_ref(r)?);
                    }
                }
                edge_loops.insert(id, list);
            }
        } else if kind.eq_ignore_ascii_case("POLY_LOOP") {
            let args = step_split_top_level(args_raw, ',');
            if args.len() >= 2 {
                let refs = step_split_top_level(step_unwrap_parens(args[1]), ',');
                let mut list = Vec::with_capacity(refs.len());
                for r in refs {
                    if !r.is_empty() {
                        list.push(step_parse_ref(r)?);
                    }
                }
                poly_loops.insert(id, list);
            }
        } else if kind.eq_ignore_ascii_case("FACE_OUTER_BOUND") || kind.eq_ignore_ascii_case("FACE_BOUND") {
            let args = step_split_top_level(args_raw, ',');
            if args.len() >= 3 {
                let lp = step_parse_ref(args[1])?;
                let ss = step_parse_bool(args[2]).unwrap_or(true);
                face_bounds.insert(id, (lp, ss));
            }
        } else if kind.eq_ignore_ascii_case("ADVANCED_FACE") || kind.eq_ignore_ascii_case("FACE_SURFACE") {
            let args = step_split_top_level(args_raw, ',');
            if args.len() >= 4 {
                let bs = step_split_top_level(step_unwrap_parens(args[1]), ',');
                let mut blist = Vec::with_capacity(bs.len());
                for b in bs {
                    if !b.is_empty() {
                        blist.push(step_parse_ref(b)?);
                    }
                }
                let surf = step_parse_ref(args[2])?;
                let ss = step_parse_bool(args[3]).unwrap_or(true);
                faces.push((blist, surf, ss));
            }
        } else if kind.eq_ignore_ascii_case("B_SPLINE_SURFACE_WITH_KNOTS") {
            bspline_ids.insert(id, bt);
        }
    }
    if saw_inch {
        unit = LengthUnit::In;
    }

    // Validate every B_SPLINE_SURFACE_WITH_KNOTS entity before allocating any surface mesh.
    let mut bspline_ids_sorted: Vec<u64> = bspline_ids.keys().copied().collect();
    bspline_ids_sorted.sort_unstable();
    let mut parsed_bsplines = Vec::with_capacity(bspline_ids_sorted.len());
    for bid in bspline_ids_sorted {
        parsed_bsplines.push(step_parse_bspline_surface(bspline_ids[&bid], &points)?);
    }

    let mut mesh = PolyMesh::new();
    let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let add_pt = |mesh: &mut PolyMesh, weld: &mut HashMap<(i64, i64, i64), usize>, p: Vec3| -> usize {
        *weld.entry(weld_key(p)).or_insert_with(|| mesh.add_vert(p))
    };

    for (blist, surf_id, face_same) in &faces {
        if bspline_ids.contains_key(surf_id) {
            continue;
        }
        let Some(&fb_id) = blist.first() else { continue };
        let Some(&(loop_id, bound_same)) = face_bounds.get(&fb_id) else { continue };
        let mut ring: SmallVec<[usize; 4]> = SmallVec::new();
        if let Some(oes) = edge_loops.get(&loop_id) {
            for &oe_id in oes {
                let Some(&(ec_id, oe_same)) = oriented_edges.get(&oe_id) else { continue };
                let Some(&(v0, v1)) = edge_curves.get(&ec_id) else { continue };
                let start_vp = if oe_same { v0 } else { v1 };
                let Some(&cp_id) = vertex_pts.get(&start_vp) else { continue };
                let Some(&p) = points.get(&cp_id) else { continue };
                let vi = add_pt(&mut mesh, &mut weld, p);
                if ring.last().copied() != Some(vi) {
                    ring.push(vi);
                }
            }
        } else if let Some(cps) = poly_loops.get(&loop_id) {
            for &cp_id in cps {
                let Some(&p) = points.get(&cp_id) else { continue };
                let vi = add_pt(&mut mesh, &mut weld, p);
                if ring.last().copied() != Some(vi) {
                    ring.push(vi);
                }
            }
        }
        while ring.len() >= 2 && ring.first() == ring.last() {
            ring.pop();
        }
        if ring.len() < 3 {
            continue;
        }
        if mesh.faces.len() >= MAX_IMPORT_FACES {
            return Err(format!("STEP exceeds max face budget ({MAX_IMPORT_FACES})"));
        }
        if *face_same != bound_same {
            ring.reverse();
        }
        mesh.add_face(ring, 1, None);
    }

    for (ctrl, weights, u_deg, v_deg, u_knots, v_knots) in parsed_bsplines {
        let nu = ctrl.len();
        let nv = ctrl[0].len();
        let u_steps = ((nu - 1) * 4).clamp(4, 24);
        let v_steps = ((nv - 1) * 4).clamp(4, 24);
        let u0 = u_knots[u_deg];
        let u1 = u_knots[nu];
        let v0 = v_knots[v_deg];
        let v1 = v_knots[nv];
        let mut grid: Vec<Vec<usize>> = Vec::with_capacity(u_steps + 1);
        for iu in 0..=u_steps {
            let u = u0 + (u1 - u0) * (iu as f64) / (u_steps as f64);
            let bu = step_eval_bspline_basis(&u_knots, u_deg, nu, u);
            let mut row = Vec::with_capacity(v_steps + 1);
            for iv in 0..=v_steps {
                let v = v0 + (v1 - v0) * (iv as f64) / (v_steps as f64);
                let bv = step_eval_bspline_basis(&v_knots, v_deg, nv, v);
                let mut num = Vec3::ZERO;
                let mut den = 0.0f64;
                for i in 0..nu {
                    let ni = bu[i];
                    if ni == 0.0 {
                        continue;
                    }
                    for j in 0..nv {
                        let nj = bv[j];
                        if nj == 0.0 {
                            continue;
                        }
                        let w = weights.as_ref().map_or(1.0, |wg| wg[i][j]);
                        let wt = ni * nj * w;
                        num += ctrl[i][j] * wt;
                        den += wt;
                    }
                }
                let p = if den.abs() > 1e-15 { num / den } else { ctrl[0][0] };
                if !p.is_finite() {
                    return Err("STEP B_SPLINE_SURFACE_WITH_KNOTS evaluated to non-finite point".into());
                }
                row.push(add_pt(&mut mesh, &mut weld, p));
            }
            grid.push(row);
        }
        for iu in 0..u_steps {
            for iv in 0..v_steps {
                if mesh.faces.len() >= MAX_IMPORT_FACES {
                    return Err(format!("STEP exceeds max face budget ({MAX_IMPORT_FACES})"));
                }
                let q = SmallVec::from_slice(&[
                    grid[iu][iv],
                    grid[iu + 1][iv],
                    grid[iu + 1][iv + 1],
                    grid[iu][iv + 1],
                ]);
                mesh.add_face(q, 1, None);
            }
        }
    }

    if mesh.faces.is_empty() {
        return Err("STEP contained no valid faces or B-spline surfaces".into());
    }
    ensure_outward_winding_if_closed(&mut mesh);
    Ok((mesh, unit))
}

/// Import a STEP file from bytes.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
pub fn read_step_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    read_step_bytes_with_unit(bytes).map(|(mesh, _)| mesh)
}

/// Import mesh bytes by format extension (`glb`, `3mf`, `obj`, `stl`) with optional `yup` override for `.glb`
/// and optional detected `LengthUnit` metadata (`.3mf` header or `.glb` meter convention).
pub fn import_mesh_bytes_with_meta(
    bytes: &[u8],
    ext: &str,
    yup: Option<bool>,
) -> Result<(PolyMesh, Option<LengthUnit>), String> {
    match ext.trim_start_matches('.').to_lowercase().as_str() {
        "glb" => read_glb_bytes_with_opts(bytes, yup).map(|m| (m, Some(LengthUnit::M))),
        "3mf" => read_3mf_bytes_with_unit(bytes).map(|(m, u)| (m, Some(u))),
        "obj" => read_obj_bytes(bytes).map(|m| (m, None)),
        "stl" => read_stl_bytes(bytes).map(|m| (m, None)),
        other => Err(format!(
            "unsupported import extension '.{other}' (supported: .glb, .3mf, .obj, .stl)"
        )),
    }
}

/// Import mesh bytes by format extension (`glb`, `3mf`, `obj`, `stl`) with optional `yup` override for `.glb`.
pub fn import_mesh_bytes_with_opts(bytes: &[u8], ext: &str, yup: Option<bool>) -> Result<PolyMesh, String> {
    import_mesh_bytes_with_meta(bytes, ext, yup).map(|(mesh, _)| mesh)
}

/// Import mesh bytes by format extension (`glb`, `3mf`, `obj`, `stl`).
pub fn import_mesh_bytes(bytes: &[u8], ext: &str) -> Result<PolyMesh, String> {
    import_mesh_bytes_with_opts(bytes, ext, None)
}

/// Import mesh file from disk by extension (`.glb`, `.3mf`, `.obj`, `.stl`) with optional `yup` override for `.glb`
/// and optional detected `LengthUnit` metadata.
pub fn import_mesh_with_meta(path: &Path, yup: Option<bool>) -> Result<(PolyMesh, Option<LengthUnit>), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let bytes = read_file_bounded(path, MAX_IMPORT_BYTES, "mesh file")?;
    import_mesh_bytes_with_meta(&bytes, ext, yup)
}

/// Import mesh file from disk by extension (`.glb`, `.3mf`, `.obj`, `.stl`) with optional `yup` override for `.glb`.
pub fn import_mesh_with_opts(path: &Path, yup: Option<bool>) -> Result<PolyMesh, String> {
    import_mesh_with_meta(path, yup).map(|(mesh, _)| mesh)
}

/// Import mesh file from disk by extension (`.glb`, `.3mf`, `.obj`, `.stl`).
pub fn import_mesh(path: &Path) -> Result<PolyMesh, String> {
    import_mesh_with_opts(path, None)
}

/// Raw deflate data (RFC 1951) of at most `max_out` bytes, for readers of other formats.
#[cfg(feature = "inflate")]
pub fn inflate(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    inflate_raw(data, max_out)
}

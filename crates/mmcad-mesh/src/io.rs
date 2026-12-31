//! Pure-Rust, zero-external-crate `.glb` (glTF 2.0), `.obj`, and `.stl` (binary & ASCII)
//! importers and exporters over `mmcad_ir` types with bounded reads and coordinate compatibility.

use crate::json::{parse_json, JsonVal};
use crate::math::{canon_f32, canon_f64, det_acos, det_atan2, det_sin_cos, Vec3, PI};
use crate::topology::face_unit_normal;
use mmcad_ir::{
    extras_insert, IrExtraVal, IrExtrasMap, IrFace, IrLengthUnit, IrMaterial, IrMesh, IrNode,
    IrScene, IrSocket, IrTransform,
};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

pub const MAX_MESH_IMPORT_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_MESH_FACES: usize = 500_000;

/// Supported mesh file encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshFormat {
    Glb,
    Obj,
    Stl,
}

impl MeshFormat {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().trim_start_matches('.').to_ascii_lowercase().as_str() {
            "glb" => Ok(Self::Glb),
            "obj" => Ok(Self::Obj),
            "stl" => Ok(Self::Stl),
            other => Err(format!(
                "unsupported mesh extension '{other}' (supported: glb, obj, stl)"
            )),
        }
    }

    pub fn from_path(path: &Path) -> Result<Self, String> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("missing file extension on '{}'", path.display()))?;
        Self::parse(ext)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Glb => "glb",
            Self::Obj => "obj",
            Self::Stl => "stl",
        }
    }

    /// Sniff format from magic bytes when reading from `stdin`.
    pub fn sniff(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() >= 12 && &bytes[0..4] == b"glTF" {
            return Ok(Self::Glb);
        }
        if bytes.len() >= 84 {
            let n_tris = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
            if n_tris > 0 && n_tris <= MAX_MESH_FACES && 84 + n_tris * 50 == bytes.len() {
                if let Ok(head) = std::str::from_utf8(&bytes[..bytes.len().min(256)]) {
                    if !(head.trim_start().starts_with("solid") && head.contains("facet")) {
                        return Ok(Self::Stl);
                    }
                } else {
                    return Ok(Self::Stl);
                }
            }
        }
        if let Ok(txt) = std::str::from_utf8(bytes) {
            let trimmed = txt.trim_start();
            if trimmed.starts_with("solid") && txt.contains("facet") && txt.contains("endsolid") {
                return Ok(Self::Stl);
            }
            if txt
                .lines()
                .any(|l| {
                    let t = l.trim_start();
                    t.starts_with("v ") || t.starts_with("f ")
                })
            {
                return Ok(Self::Obj);
            }
        }
        Err("could not detect stdin mesh encoding; pass --in-format glb|obj|stl".to_string())
    }
}

/// Read at most `max_bytes` from `reader` using `Read::take(max_bytes + 1)`.
pub fn read_reader_bounded<R: Read>(
    reader: R,
    max_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, String> {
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

/// Read a file with metadata pre-check and bounded streaming cap.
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

/// Normalize path keys case-insensitively and reject output path collisions.
pub fn check_output_path_collisions(paths: &[PathBuf]) -> Result<(), String> {
    let mut seen: Vec<(String, String)> = Vec::with_capacity(paths.len());
    for p in paths {
        let raw = p.to_string_lossy().replace('\\', "/");
        let mut segs: Vec<&str> = Vec::new();
        for seg in raw.split('/') {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg == ".." {
                if let Some(prev) = segs.last() {
                    if *prev != ".." {
                        segs.pop();
                        continue;
                    }
                }
            }
            segs.push(seg);
        }
        let prefix = if raw.starts_with('/') { "/" } else { "" };
        let key = format!("{prefix}{}", segs.join("/")).to_lowercase();
        let disp = p.display().to_string();
        if let Some((_, prev)) = seen.iter().find(|(k, _)| k == &key) {
            return Err(format!(
                "case-insensitive output path collision: '{prev}' and '{disp}'"
            ));
        }
        seen.push((key, disp));
    }
    Ok(())
}

// --- IEC 61966-2-1 sRGB <-> linear light conversions ---

fn det_powf(base: f64, exp: f64) -> f64 {
    if base <= 0.0 {
        return 0.0;
    }
    (exp * base.ln()).exp()
}

fn srgb_to_linear(c: f32) -> f32 {
    let x = (c as f64).clamp(0.0, 1.0);
    let lin = if x <= 0.04045 {
        x / 12.92
    } else {
        det_powf((x + 0.055) / 1.055, 2.4)
    };
    canon_f32(lin.clamp(0.0, 1.0) as f32)
}

fn linear_to_srgb(l: f32) -> f32 {
    let x = (l as f64).clamp(0.0, 1.0);
    let srgb = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * det_powf(x, 1.0 / 2.4) - 0.055
    };
    canon_f32(srgb.clamp(0.0, 1.0) as f32)
}

fn pos_bits(p: [f64; 3]) -> (u64, u64, u64) {
    (
        canon_f64(p[0]).to_bits(),
        canon_f64(p[1]).to_bits(),
        canon_f64(p[2]).to_bits(),
    )
}

fn empty_face(verts: Vec<usize>) -> IrFace {
    IrFace {
        verts,
        lineage: 0,
        op_id: 0,
        tags: Vec::new(),
        mat_id: 0,
        crease_encode: 0,
        weighted_flag: 0,
        part_group: 0,
        slot: None,
        uvs: Vec::new(),
        uvs2: Vec::new(),
        normals: Vec::new(),
        colors: Vec::new(),
    }
}

fn json_to_extra(v: &JsonVal) -> Option<IrExtraVal> {
    match v {
        JsonVal::Null => Some(IrExtraVal::Null),
        JsonVal::Bool(b) => Some(IrExtraVal::Bool(*b)),
        JsonVal::Num(n) if n.is_finite() => Some(IrExtraVal::Num(canon_f64(*n))),
        JsonVal::Str(s) => Some(IrExtraVal::Str(s.clone())),
        JsonVal::Arr(items) => Some(IrExtraVal::Arr(items.iter().filter_map(json_to_extra).collect())),
        _ => None,
    }
}

fn extra_to_json(v: &IrExtraVal) -> JsonVal {
    match v {
        IrExtraVal::Null => JsonVal::Null,
        IrExtraVal::Bool(b) => JsonVal::Bool(*b),
        IrExtraVal::Num(n) => JsonVal::num(*n),
        IrExtraVal::Str(s) => JsonVal::Str(s.clone()),
        IrExtraVal::Arr(items) => JsonVal::Arr(items.iter().map(extra_to_json).collect()),
    }
}

fn extras_from_json_obj(v: Option<&JsonVal>) -> IrExtrasMap {
    let mut out = IrExtrasMap::new();
    let Some(entries) = v.and_then(JsonVal::as_object) else {
        return out;
    };
    for (k, val) in entries {
        if let Some(ev) = json_to_extra(val) {
            extras_insert(&mut out, k.clone(), ev);
        }
    }
    out
}

fn extras_to_json_obj(map: &IrExtrasMap) -> Option<JsonVal> {
    if map.is_empty() {
        return None;
    }
    let entries: Vec<(String, JsonVal)> = map
        .iter()
        .map(|(k, v)| (k.clone(), extra_to_json(v)))
        .collect();
    Some(JsonVal::Obj(entries))
}

// --- Transform helpers ---

fn quat_to_zup_euler_deg(q_raw: [f64; 4], convert_yup: bool) -> [f64; 3] {
    let qlen = (q_raw[0] * q_raw[0] + q_raw[1] * q_raw[1] + q_raw[2] * q_raw[2] + q_raw[3] * q_raw[3]).sqrt();
    let (qx, qy, qz, qw) = if qlen > 1e-12 {
        (q_raw[0] / qlen, q_raw[1] / qlen, q_raw[2] / qlen, q_raw[3] / qlen)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };
    let r_raw = [
        [
            1.0 - 2.0 * (qy * qy + qz * qz),
            2.0 * (qx * qy - qz * qw),
            2.0 * (qx * qz + qy * qw),
        ],
        [
            2.0 * (qx * qy + qz * qw),
            1.0 - 2.0 * (qx * qx + qz * qz),
            2.0 * (qy * qz - qx * qw),
        ],
        [
            2.0 * (qx * qz - qy * qw),
            2.0 * (qy * qz + qx * qw),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ],
    ];
    let r_z = if convert_yup {
        const Z_TO_Y: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];
        const Y_TO_Z: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
        mat3_mul(Y_TO_Z, mat3_mul(r_raw, Z_TO_Y))
    } else {
        r_raw
    };
    let sin_y = (-r_z[2][0]).clamp(-1.0, 1.0);
    let ry = det_acos((1.0 - sin_y * sin_y).max(0.0).sqrt());
    let ry = if sin_y < 0.0 { -ry } else { ry };
    let cos_y = (r_z[0][0] * r_z[0][0] + r_z[1][0] * r_z[1][0]).sqrt();
    let (rx, rz) = if cos_y > 1e-6 {
        (det_atan2(r_z[2][1], r_z[2][2]), det_atan2(r_z[1][0], r_z[0][0]))
    } else if sin_y >= 0.0 {
        (det_atan2(r_z[0][1], r_z[1][1]), 0.0)
    } else {
        (det_atan2(-r_z[0][1], r_z[1][1]), 0.0)
    };
    let snap = |rad: f64| {
        let d = rad * (180.0 / PI);
        if d.abs() < 1e-11 { 0.0 } else { canon_f64(d) }
    };
    [snap(rx), snap(ry), snap(rz)]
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

fn euler_xyz_to_glb_quat(rot_deg: [f64; 3], yup: bool) -> [f64; 4] {
    let apply = |v: Vec3| v.rotate_euler_xyz_deg(rot_deg[0], rot_deg[1], rot_deg[2]);
    let cx = apply(Vec3::X);
    let cy = apply(Vec3::Y);
    let cz = apply(Vec3::Z);
    let rz = [
        [cx.x, cy.x, cz.x],
        [cx.y, cy.y, cz.y],
        [cx.z, cy.z, cz.z],
    ];
    let m = if yup {
        const Z_TO_Y: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];
        const Y_TO_Z: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
        mat3_mul(Z_TO_Y, mat3_mul(rz, Y_TO_Z))
    } else {
        rz
    };
    let trace = m[0][0] + m[1][1] + m[2][2];
    let (x, y, z, w) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        ((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s)
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        (0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s)
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        ((m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s)
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        ((m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s)
    };
    let len = (x * x + y * y + z * z + w * w).sqrt().max(1e-15);
    [canon_f64(x / len), canon_f64(y / len), canon_f64(z / len), canon_f64(w / len)]
}

fn mat3_det(r: [[f64; 3]; 3]) -> f64 {
    r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
}

fn mat3_inverse_transpose(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = mat3_det(m);
    if !det.is_finite() || det.abs() <= 1e-18 {
        return m;
    }
    let inv = 1.0 / det;
    // Cofactor matrix divided by det equals (M^-1)^T directly.
    [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) * inv,
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
        ],
        [
            -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * inv,
        ],
        [
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
            -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ]
}

fn decompose_mat4_trs(arr: &[JsonVal], convert_yup: bool) -> IrTransform {
    if arr.len() != 16 {
        return IrTransform::default();
    }
    let m: Vec<f64> = arr.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect();
    let t_raw = [m[12], m[13], m[14]];
    let mut sx = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt().max(1e-12);
    let sy = (m[4] * m[4] + m[5] * m[5] + m[6] * m[6]).sqrt().max(1e-12);
    let sz = (m[8] * m[8] + m[9] * m[9] + m[10] * m[10]).sqrt().max(1e-12);
    let mut r = [
        [m[0] / sx, m[4] / sy, m[8] / sz],
        [m[1] / sx, m[5] / sy, m[9] / sz],
        [m[2] / sx, m[6] / sy, m[10] / sz],
    ];
    if mat3_det(r) < 0.0 {
        sx = -sx;
        for row in &mut r {
            row[0] = -row[0];
        }
    }
    let trace = r[0][0] + r[1][1] + r[2][2];
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [(r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s, 0.25 * s]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        [0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s, (r[2][1] - r[1][2]) / s]
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        [(r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s, (r[0][2] - r[2][0]) / s]
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        [(r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s, (r[1][0] - r[0][1]) / s]
    };
    let translation = if convert_yup {
        [canon_f64(t_raw[0]), canon_f64(-t_raw[2]), canon_f64(t_raw[1])]
    } else {
        [canon_f64(t_raw[0]), canon_f64(t_raw[1]), canon_f64(t_raw[2])]
    };
    let scale = if convert_yup {
        [canon_f64(sx), canon_f64(sz), canon_f64(sy)]
    } else {
        [canon_f64(sx), canon_f64(sy), canon_f64(sz)]
    };
    IrTransform {
        translation,
        rotation_deg: quat_to_zup_euler_deg(q, convert_yup),
        scale,
    }
}

// --- GLB (glTF 2.0) Importer ---

fn decode_comp(bin: &[u8], o: usize, ctype: u64, norm: bool) -> f64 {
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

fn expected_accessor_type(comps: usize) -> Result<&'static str, String> {
    match comps {
        1 => Ok("SCALAR"),
        2 => Ok("VEC2"),
        3 => Ok("VEC3"),
        4 => Ok("VEC4"),
        other => Err(format!("GLB unsupported accessor component count {other}")),
    }
}

fn check_accessor_bounds(
    acc: &JsonVal,
    bv: &JsonVal,
    bin_len: usize,
    count: usize,
    elem_sz: usize,
    label: &str,
) -> Result<(usize, usize), String> {
    let bv_off = bv.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0);
    let bv_len = bv
        .get("byteLength")
        .and_then(JsonVal::as_usize)
        .ok_or_else(|| format!("{label} bufferView missing byteLength"))?;
    let bv_end = bv_off
        .checked_add(bv_len)
        .ok_or_else(|| format!("{label} bufferView range overflow"))?;
    if bv_end > bin_len {
        return Err(format!("{label} bufferView exceeds BIN chunk length"));
    }
    let acc_off = acc.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0);
    if acc_off > bv_len {
        return Err(format!("{label} accessor byteOffset exceeds bufferView.byteLength"));
    }
    let stride = bv
        .get("byteStride")
        .and_then(JsonVal::as_usize)
        .unwrap_or(elem_sz);
    if count > 0 {
        if stride < elem_sz {
            return Err(format!("{label} bufferView byteStride {stride} < element size {elem_sz}"));
        }
        let acc_end = acc_off
            .checked_add((count - 1).saturating_mul(stride))
            .and_then(|s| s.checked_add(elem_sz))
            .ok_or_else(|| format!("{label} accessor range overflow"))?;
        if acc_end > bv_len {
            return Err(format!(
                "{label} accessor range ({acc_end} B) exceeds bufferView.byteLength ({bv_len} B)"
            ));
        }
    }
    let abs_off = bv_off
        .checked_add(acc_off)
        .ok_or_else(|| format!("{label} absolute byte offset overflow"))?;
    Ok((abs_off, stride))
}

fn read_accessor_vec(
    acc_idx: usize,
    comps: usize,
    accessors: &[JsonVal],
    buffer_views: &[JsonVal],
    bin: &[u8],
) -> Result<Vec<f64>, String> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| format!("GLB accessor {acc_idx} out of bounds"))?;
    let expected_type = expected_accessor_type(comps)?;
    let actual_type = acc
        .get("type")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| format!("GLB accessor {acc_idx} missing type"))?;
    if actual_type != expected_type {
        return Err(format!(
            "GLB accessor {acc_idx} type '{actual_type}' != expected '{expected_type}'"
        ));
    }
    let bv_i = acc
        .get("bufferView")
        .and_then(JsonVal::as_usize)
        .ok_or("GLB accessor missing bufferView")?;
    let bv = buffer_views
        .get(bv_i)
        .ok_or_else(|| format!("GLB bufferView {bv_i} out of bounds"))?;
    let count = acc.get("count").and_then(JsonVal::as_usize).unwrap_or(0);
    let ctype = acc.get("componentType").and_then(JsonVal::as_u64).unwrap_or(5126);
    let norm = acc.get("normalized").and_then(JsonVal::as_bool).unwrap_or(false);
    let csz = match ctype {
        5120 | 5121 => 1usize,
        5122 | 5123 => 2usize,
        5126 => 4usize,
        other => return Err(format!("GLB unsupported componentType {other}")),
    };
    let elem_sz = csz * comps;
    let (off, stride) = check_accessor_bounds(acc, bv, bin.len(), count, elem_sz, "GLB")?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut vals = Vec::with_capacity(count * comps);
    for i in 0..count {
        let p = off + i * stride;
        for c in 0..comps {
            let v = decode_comp(bin, p + c * csz, ctype, norm);
            if !v.is_finite() {
                return Err("GLB contains non-finite vertex attribute".to_string());
            }
            vals.push(v);
        }
    }
    Ok(vals)
}

fn read_accessor_indices(
    acc_idx: usize,
    accessors: &[JsonVal],
    buffer_views: &[JsonVal],
    bin: &[u8],
) -> Result<Vec<usize>, String> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| format!("GLB indices accessor {acc_idx} out of bounds"))?;
    let actual_type = acc
        .get("type")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| format!("GLB indices accessor {acc_idx} missing type"))?;
    if actual_type != "SCALAR" {
        return Err(format!(
            "GLB indices accessor {acc_idx} type '{actual_type}' != expected 'SCALAR'"
        ));
    }
    let bv_i = acc
        .get("bufferView")
        .and_then(JsonVal::as_usize)
        .ok_or("GLB indices missing bufferView")?;
    let bv = buffer_views
        .get(bv_i)
        .ok_or_else(|| format!("GLB indices bufferView {bv_i} out of bounds"))?;
    let count = acc.get("count").and_then(JsonVal::as_usize).unwrap_or(0);
    let ctype = acc.get("componentType").and_then(JsonVal::as_u64).unwrap_or(5123);
    let csz = match ctype {
        5121 => 1usize,
        5123 => 2usize,
        5125 => 4usize,
        other => return Err(format!("GLB unsupported index componentType {other}")),
    };
    let (off, stride) = check_accessor_bounds(acc, bv, bin.len(), count, csz, "GLB indices")?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = off + i * stride;
        let idx = match ctype {
            5121 => bin[p] as usize,
            5123 => u16::from_le_bytes([bin[p], bin[p + 1]]) as usize,
            5125 => u32::from_le_bytes([bin[p], bin[p + 1], bin[p + 2], bin[p + 3]]) as usize,
            _ => 0,
        };
        out.push(idx);
    }
    Ok(out)
}

/// Import a glTF 2.0 binary `.glb` into an [`IrScene`] (coordinates in meters, Z-up internally).
/// Preserves multi-node hierarchy, transforms, PBR materials, UVs, normals, colors, sockets, and extras.
pub fn read_glb_scene(bytes: &[u8], yup_override: Option<bool>) -> Result<IrScene, String> {
    if bytes.len() < 20 {
        return Err("GLB too short".to_string());
    }
    if bytes.len() > MAX_MESH_IMPORT_BYTES {
        return Err(format!("GLB exceeds max size ({MAX_MESH_IMPORT_BYTES} bytes)"));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != 0x4654_6C67 {
        return Err("GLB invalid magic header (expected 'glTF')".to_string());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(format!("unsupported GLB version {version} (expected 2)"));
    }
    let mut off = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: Option<&[u8]> = None;
    while off + 8 <= bytes.len() {
        let clen =
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                as usize;
        let ctype =
            u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
        off += 8;
        let end = off
            .checked_add(clen)
            .ok_or("GLB chunk length overflow")?;
        if end > bytes.len() {
            return Err("GLB chunk length out of bounds".to_string());
        }
        if ctype == 0x4E4F_534A {
            json_slice = Some(&bytes[off..end]);
        } else if ctype == 0x004E_4942 {
            bin_slice = Some(&bytes[off..end]);
        }
        off = end;
    }
    let json_bytes = json_slice.ok_or("GLB missing JSON chunk")?;
    let json_str = std::str::from_utf8(json_bytes).map_err(|e| format!("GLB JSON UTF-8: {e}"))?;
    let gltf = parse_json(json_str)?;

    if let Some(req_exts) = gltf.get("extensionsRequired").and_then(JsonVal::as_array) {
        for ext in req_exts {
            if let Some(name) = ext.as_str() {
                if name != "KHR_mesh_quantization" {
                    return Err(format!("GLB requires unsupported extension '{name}'"));
                }
            }
        }
    }

    let convert_yup = if let Some(explicit) = yup_override {
        explicit
    } else if let Some(flag) = gltf
        .get("asset")
        .and_then(|a| a.get("extras"))
        .and_then(|e| e.get("mmcad_yup"))
        .and_then(JsonVal::as_bool)
    {
        flag
    } else {
        let gen = gltf
            .get("asset")
            .and_then(|a| a.get("generator"))
            .and_then(JsonVal::as_str)
            .unwrap_or("");
        !(gen.starts_with("mmcad-core 0.2") || gen.starts_with("mmcad-core 0.4"))
    };

    let bin = bin_slice.unwrap_or(&[]);
    let accessors = gltf
        .get("accessors")
        .and_then(JsonVal::as_array)
        .unwrap_or(&[]);
    let buffer_views = gltf
        .get("bufferViews")
        .and_then(JsonVal::as_array)
        .unwrap_or(&[]);
    let raw_mats = gltf
        .get("materials")
        .and_then(JsonVal::as_array)
        .unwrap_or(&[]);
    let raw_meshes = gltf
        .get("meshes")
        .and_then(JsonVal::as_array)
        .unwrap_or(&[]);

    let conv_pos = |x: f64, y: f64, z: f64| -> [f64; 3] {
        if convert_yup {
            [canon_f64(x), canon_f64(-z), canon_f64(y)]
        } else {
            [canon_f64(x), canon_f64(y), canon_f64(z)]
        }
    };
    let conv_nrm = |x: f64, y: f64, z: f64| -> [f32; 3] {
        let v = if convert_yup {
            Vec3::new(x, -z, y)
        } else {
            Vec3::new(x, y, z)
        }
        .normalized_or_zero();
        v.to_f32_array()
    };

    let mut ir_meshes: Vec<IrMesh> = Vec::with_capacity(raw_meshes.len());
    let mut total_faces = 0usize;

    for (m_idx, mobj) in raw_meshes.iter().enumerate() {
        let mut mesh = IrMesh::default();
        let mut weld_map: BTreeMap<(u64, u64, u64), usize> = BTreeMap::new();
        let mut mat_map: BTreeMap<usize, u16> = BTreeMap::new();

        if let Some(prims) = mobj.get("primitives").and_then(JsonVal::as_array) {
            for prim in prims {
                let mode = prim.get("mode").and_then(JsonVal::as_u64).unwrap_or(4);
                if mode != 4 {
                    continue;
                }
                let Some(attrs) = prim.get("attributes") else { continue };
                let Some(pos_acc) = attrs.get("POSITION").and_then(JsonVal::as_usize) else {
                    continue;
                };
                let pos_vals = read_accessor_vec(pos_acc, 3, accessors, buffer_views, bin)?;
                let pos_count = pos_vals.len() / 3;
                if pos_count == 0 {
                    continue;
                }
                let nrm_vals = match attrs.get("NORMAL").and_then(JsonVal::as_usize) {
                    Some(i) => {
                        let v = read_accessor_vec(i, 3, accessors, buffer_views, bin)?;
                        if v.len() != pos_count * 3 {
                            return Err(format!("GLB mesh {m_idx} NORMAL count != POSITION count"));
                        }
                        Some(v)
                    }
                    None => None,
                };
                let uv_vals = match attrs.get("TEXCOORD_0").and_then(JsonVal::as_usize) {
                    Some(i) => {
                        let v = read_accessor_vec(i, 2, accessors, buffer_views, bin)?;
                        if v.len() != pos_count * 2 {
                            return Err(format!("GLB mesh {m_idx} TEXCOORD_0 count != POSITION count"));
                        }
                        Some(v)
                    }
                    None => None,
                };
                let uv2_vals = match attrs.get("TEXCOORD_1").and_then(JsonVal::as_usize) {
                    Some(i) => {
                        let v = read_accessor_vec(i, 2, accessors, buffer_views, bin)?;
                        if v.len() != pos_count * 2 {
                            return Err(format!("GLB mesh {m_idx} TEXCOORD_1 count != POSITION count"));
                        }
                        Some(v)
                    }
                    None => None,
                };
                let col_vals = match attrs.get("COLOR_0").and_then(JsonVal::as_usize) {
                    Some(i) => {
                        let c_acc = accessors
                            .get(i)
                            .ok_or_else(|| format!("GLB COLOR_0 accessor {i} out of bounds"))?;
                        match c_acc.get("type").and_then(JsonVal::as_str) {
                            Some("VEC3") => {
                                let v3 = read_accessor_vec(i, 3, accessors, buffer_views, bin)?;
                                if v3.len() != pos_count * 3 {
                                    return Err(format!(
                                        "GLB mesh {m_idx} COLOR_0 VEC3 count != POSITION count"
                                    ));
                                }
                                let mut v4 = Vec::with_capacity(pos_count * 4);
                                for k in 0..pos_count {
                                    v4.push(v3[k * 3]);
                                    v4.push(v3[k * 3 + 1]);
                                    v4.push(v3[k * 3 + 2]);
                                    v4.push(1.0);
                                }
                                Some(v4)
                            }
                            Some("VEC4") => {
                                let v4 = read_accessor_vec(i, 4, accessors, buffer_views, bin)?;
                                if v4.len() != pos_count * 4 {
                                    return Err(format!(
                                        "GLB mesh {m_idx} COLOR_0 VEC4 count != POSITION count"
                                    ));
                                }
                                Some(v4)
                            }
                            other => {
                                return Err(format!(
                                    "GLB COLOR_0 accessor must have type VEC3 or VEC4 (got {other:?})"
                                ));
                            }
                        }
                    }
                    None => None,
                };

                let mat_slot: u16 = if let Some(mi) = prim.get("material").and_then(JsonVal::as_usize)
                {
                    if let Some(&slot) = mat_map.get(&mi) {
                        slot
                    } else if let Some(mval) = raw_mats.get(mi) {
                        let pbr = mval.get("pbrMetallicRoughness");
                        let base_color = pbr
                            .and_then(|p| p.get("baseColorFactor"))
                            .and_then(JsonVal::as_array)
                            .filter(|a| a.len() >= 3)
                            .map(|a| {
                                [
                                    linear_to_srgb(a[0].as_f64().unwrap_or(0.8) as f32),
                                    linear_to_srgb(a[1].as_f64().unwrap_or(0.8) as f32),
                                    linear_to_srgb(a[2].as_f64().unwrap_or(0.8) as f32),
                                    a.get(3).and_then(JsonVal::as_f64).unwrap_or(1.0) as f32,
                                ]
                            })
                            .unwrap_or([0.78, 0.80, 0.84, 1.0]);
                        let metallic = pbr
                            .and_then(|p| p.get("metallicFactor"))
                            .and_then(JsonVal::as_f64)
                            .unwrap_or(0.1) as f32;
                        let roughness = pbr
                            .and_then(|p| p.get("roughnessFactor"))
                            .and_then(JsonVal::as_f64)
                            .unwrap_or(0.55) as f32;
                        let name = mval
                            .get("name")
                            .and_then(JsonVal::as_str)
                            .filter(|s| !s.trim().is_empty())
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("mat_{mi}"));
                        let extras = extras_from_json_obj(mval.get("extras"));
                        let slot = mesh.materials.len() as u16;
                        mesh.materials.push(IrMaterial {
                            name,
                            base_color,
                            metallic,
                            roughness,
                            extras,
                        });
                        mat_map.insert(mi, slot);
                        slot
                    } else {
                        0
                    }
                } else {
                    if !mesh.materials.is_empty() {
                        0
                    } else {
                        mesh.materials.push(IrMaterial::default());
                        0
                    }
                };

                let mut local_to_ir: Vec<usize> = Vec::with_capacity(pos_count);
                for i in 0..pos_count {
                    let p = conv_pos(pos_vals[i * 3], pos_vals[i * 3 + 1], pos_vals[i * 3 + 2]);
                    let key = pos_bits(p);
                    let vi = *weld_map.entry(key).or_insert_with(|| {
                        let idx = mesh.verts.len();
                        mesh.verts.push(p);
                        idx
                    });
                    local_to_ir.push(vi);
                }

                let indices = match prim.get("indices").and_then(JsonVal::as_usize) {
                    Some(ia) => read_accessor_indices(ia, accessors, buffer_views, bin)?,
                    None => (0..pos_count).collect(),
                };
                for tri in indices.as_chunks::<3>().0 {
                    if tri[0] >= pos_count || tri[1] >= pos_count || tri[2] >= pos_count {
                        return Err(format!("GLB mesh {m_idx} index out of bounds"));
                    }
                    total_faces += 1;
                    if total_faces > MAX_MESH_FACES {
                        return Err(format!("GLB exceeds max face budget ({MAX_MESH_FACES})"));
                    }
                    let verts = vec![local_to_ir[tri[0]], local_to_ir[tri[1]], local_to_ir[tri[2]]];
                    let mut f = empty_face(verts);
                    f.mat_id = mat_slot;
                    if let Some(ref ns) = nrm_vals {
                        f.normals = tri
                            .iter()
                            .map(|&r| conv_nrm(ns[r * 3], ns[r * 3 + 1], ns[r * 3 + 2]))
                            .collect();
                    }
                    if let Some(ref us) = uv_vals {
                        f.uvs = tri
                            .iter()
                            .map(|&r| [canon_f32(us[r * 2] as f32), canon_f32(us[r * 2 + 1] as f32)])
                            .collect();
                    }
                    if let Some(ref us2) = uv2_vals {
                        f.uvs2 = tri
                            .iter()
                            .map(|&r| [canon_f32(us2[r * 2] as f32), canon_f32(us2[r * 2 + 1] as f32)])
                            .collect();
                    }
                    if let Some(ref cs) = col_vals {
                        f.colors = tri
                            .iter()
                            .map(|&r| {
                                [
                                    canon_f32(cs[r * 4] as f32),
                                    canon_f32(cs[r * 4 + 1] as f32),
                                    canon_f32(cs[r * 4 + 2] as f32),
                                    canon_f32(cs[r * 4 + 3] as f32),
                                ]
                            })
                            .collect();
                    }
                    mesh.faces.push(f);
                }
            }
        }
        if mesh.materials.is_empty() && !mesh.faces.is_empty() {
            mesh.materials.push(IrMaterial::default());
        }
        mesh.node_extras = extras_from_json_obj(mobj.get("extras"));
        ir_meshes.push(mesh);
    }

    let mut ir_nodes: Vec<IrNode> = Vec::new();
    let mut used_names: BTreeMap<String, usize> = BTreeMap::new();
    let unique_name = |raw: String, map: &mut BTreeMap<String, usize>| -> String {
        let base = if raw.trim().is_empty() {
            "node".to_string()
        } else {
            raw
        };
        let count = map.entry(base.clone()).or_insert(0);
        *count += 1;
        if *count == 1 {
            base
        } else {
            format!("{base}_{}", *count)
        }
    };

    if let Some(raw_nodes) = gltf.get("nodes").and_then(JsonVal::as_array) {
        let mut parents: Vec<Option<usize>> = vec![None; raw_nodes.len()];
        for (pi, rn) in raw_nodes.iter().enumerate() {
            if let Some(children) = rn.get("children").and_then(JsonVal::as_array) {
                for ch in children {
                    if let Some(ci) = ch.as_usize() {
                        if ci < parents.len() {
                            parents[ci] = Some(pi);
                        }
                    }
                }
            }
        }
        for (ni, rn) in raw_nodes.iter().enumerate() {
            let name_raw = rn
                .get("name")
                .and_then(JsonVal::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("node_{ni}"));
            let name = unique_name(name_raw, &mut used_names);
            let mesh_index = rn
                .get("mesh")
                .and_then(JsonVal::as_usize)
                .filter(|&mi| mi < ir_meshes.len());
            let transform = if let Some(mat) = rn.get("matrix").and_then(JsonVal::as_array) {
                decompose_mat4_trs(mat, convert_yup)
            } else {
                let t_raw = rn
                    .get("translation")
                    .and_then(JsonVal::as_array)
                    .filter(|a| a.len() == 3)
                    .map(|a| {
                        [
                            a[0].as_f64().unwrap_or(0.0),
                            a[1].as_f64().unwrap_or(0.0),
                            a[2].as_f64().unwrap_or(0.0),
                        ]
                    })
                    .unwrap_or([0.0, 0.0, 0.0]);
                let s_raw = rn
                    .get("scale")
                    .and_then(JsonVal::as_array)
                    .filter(|a| a.len() == 3)
                    .map(|a| {
                        [
                            a[0].as_f64().unwrap_or(1.0),
                            a[1].as_f64().unwrap_or(1.0),
                            a[2].as_f64().unwrap_or(1.0),
                        ]
                    })
                    .unwrap_or([1.0, 1.0, 1.0]);
                let q_raw = rn
                    .get("rotation")
                    .and_then(JsonVal::as_array)
                    .filter(|a| a.len() == 4)
                    .map(|a| {
                        [
                            a[0].as_f64().unwrap_or(0.0),
                            a[1].as_f64().unwrap_or(0.0),
                            a[2].as_f64().unwrap_or(0.0),
                            a[3].as_f64().unwrap_or(1.0),
                        ]
                    })
                    .unwrap_or([0.0, 0.0, 0.0, 1.0]);
                let translation = conv_pos(t_raw[0], t_raw[1], t_raw[2]);
                let scale = if convert_yup {
                    [canon_f64(s_raw[0]), canon_f64(s_raw[2]), canon_f64(s_raw[1])]
                } else {
                    [canon_f64(s_raw[0]), canon_f64(s_raw[1]), canon_f64(s_raw[2])]
                };
                IrTransform {
                    translation,
                    rotation_deg: quat_to_zup_euler_deg(q_raw, convert_yup),
                    scale,
                }
            };
            let extras = extras_from_json_obj(rn.get("extras"));
            ir_nodes.push(IrNode {
                name,
                mesh_index,
                transform,
                parent: parents[ni],
                sockets: Vec::new(),
                extras,
                is_instance: false,
            });
        }
    }

    if ir_nodes.is_empty() && !ir_meshes.is_empty() {
        for mi in 0..ir_meshes.len() {
            ir_nodes.push(IrNode {
                name: format!("mesh_{mi}"),
                mesh_index: Some(mi),
                transform: IrTransform::default(),
                parent: None,
                sockets: Vec::new(),
                extras: Vec::new(),
                is_instance: false,
            });
        }
    }

    // Re-attach child socket nodes marked with mmcad_socket only when parent has a mesh?
    // Keep all nodes verbatim so round-tripping preserves full GLB node hierarchies.
    let _ = IrSocket {
        name: String::new(),
        position: [0.0; 3],
        rotation_deg: [0.0; 3],
        extras: Vec::new(),
    };

    let scene = IrScene {
        unit: IrLengthUnit::M,
        meshes: ir_meshes,
        nodes: ir_nodes,
        intents: Vec::new(),
    };
    scene.validate()?;
    Ok(scene)
}

// --- GLB (glTF 2.0) Exporter ---

struct GlbBuilder {
    bin: Vec<u8>,
    buffer_views: Vec<JsonVal>,
    accessors: Vec<JsonVal>,
    materials: Vec<JsonVal>,
    mat_dedup: BTreeMap<(String, [u32; 6]), usize>,
}

impl GlbBuilder {
    fn new() -> Self {
        Self {
            bin: Vec::new(),
            buffer_views: Vec::new(),
            accessors: Vec::new(),
            materials: Vec::new(),
            mat_dedup: BTreeMap::new(),
        }
    }

    fn align4(&mut self) {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
    }

    fn push_bv(&mut self, off: usize, len: usize, target: u64) -> usize {
        let id = self.buffer_views.len();
        let mut entries = vec![
            ("buffer", JsonVal::usize_val(0)),
            ("byteOffset", JsonVal::usize_val(off)),
            ("byteLength", JsonVal::usize_val(len)),
        ];
        if target != 0 {
            entries.push(("target", JsonVal::Num(target as f64)));
        }
        self.buffer_views.push(JsonVal::obj(entries));
        id
    }

    fn push_acc(
        &mut self,
        bv: usize,
        ctype: u64,
        count: usize,
        kind: &str,
        minmax: Option<(JsonVal, JsonVal)>,
    ) -> usize {
        let id = self.accessors.len();
        let mut entries = vec![
            ("bufferView", JsonVal::usize_val(bv)),
            ("componentType", JsonVal::Num(ctype as f64)),
            ("count", JsonVal::usize_val(count)),
            ("type", JsonVal::Str(kind.to_string())),
        ];
        if let Some((mn, mx)) = minmax {
            entries.push(("min", mn));
            entries.push(("max", mx));
        }
        self.accessors.push(JsonVal::obj(entries));
        id
    }

    fn register_material(&mut self, mat: &IrMaterial) -> usize {
        let lin = [
            srgb_to_linear(mat.base_color[0]),
            srgb_to_linear(mat.base_color[1]),
            srgb_to_linear(mat.base_color[2]),
            canon_f32(mat.base_color[3].clamp(0.0, 1.0)),
        ];
        let metallic = canon_f32(mat.metallic.clamp(0.0, 1.0));
        let roughness = canon_f32(mat.roughness.clamp(0.0, 1.0));
        let key = (
            mat.name.clone(),
            [
                lin[0].to_bits(),
                lin[1].to_bits(),
                lin[2].to_bits(),
                lin[3].to_bits(),
                metallic.to_bits(),
                roughness.to_bits(),
            ],
        );
        if let Some(&idx) = self.mat_dedup.get(&key) {
            return idx;
        }
        let idx = self.materials.len();
        let pbr = JsonVal::obj(vec![
            (
                "baseColorFactor",
                JsonVal::Arr(lin.iter().map(|&c| JsonVal::num_f32(c)).collect()),
            ),
            ("metallicFactor", JsonVal::num_f32(metallic)),
            ("roughnessFactor", JsonVal::num_f32(roughness)),
        ]);
        let mut obj = JsonVal::obj(vec![
            ("name", JsonVal::Str(mat.name.clone())),
            ("pbrMetallicRoughness", pbr),
        ]);
        if lin[3] < 1.0 - 1e-6 {
            obj.obj_push("alphaMode", JsonVal::Str("BLEND".to_string()));
        }
        if let Some(ex) = extras_to_json_obj(&mat.extras) {
            obj.obj_push("extras", ex);
        }
        self.materials.push(obj);
        self.mat_dedup.insert(key, idx);
        idx
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct GlbVertKey {
    vi: u32,
    nrm: [u32; 3],
    uv0: [u32; 2],
    uv1: [u32; 2],
    col: [u32; 4],
}

/// Export an [`IrScene`] to spec-compliant glTF 2.0 binary `.glb` bytes.
pub fn write_glb_scene(scene: &IrScene, yup: bool) -> Result<Vec<u8>, String> {
    scene.validate()?;
    if scene.meshes.is_empty() && scene.nodes.is_empty() {
        return Err("cannot export empty scene to GLB".to_string());
    }
    let scale = scene.unit.to_mm() * 0.001; // exact conversion to meters
    let conv_pos = |p: [f64; 3]| -> [f32; 3] {
        let sp = [p[0] * scale, p[1] * scale, p[2] * scale];
        if yup {
            [
                canon_f32(sp[0] as f32),
                canon_f32(sp[2] as f32),
                canon_f32((-sp[1]) as f32),
            ]
        } else {
            [
                canon_f32(sp[0] as f32),
                canon_f32(sp[1] as f32),
                canon_f32(sp[2] as f32),
            ]
        }
    };
    let conv_dir = |n: [f32; 3]| -> [f32; 3] {
        let v = if yup {
            Vec3::new(n[0] as f64, n[2] as f64, -(n[1] as f64))
        } else {
            Vec3::new(n[0] as f64, n[1] as f64, n[2] as f64)
        }
        .normalized_or_zero();
        if v.len_sq() > 0.5 {
            v.to_f32_array()
        } else {
            [0.0, 1.0, 0.0]
        }
    };

    let mut b = GlbBuilder::new();
    let mut gltf_meshes: Vec<JsonVal> = Vec::with_capacity(scene.meshes.len());
    let mut mesh_remap: Vec<Option<usize>> = vec![None; scene.meshes.len()];

    for (mi, mesh) in scene.meshes.iter().enumerate() {
        let has_mats = !mesh.materials.is_empty();
        let has_uvs = mesh.faces.iter().any(|f| f.uvs.len() == f.verts.len() && !f.uvs.is_empty());
        let has_uvs2 = mesh.faces.iter().any(|f| f.uvs2.len() == f.verts.len() && !f.uvs2.is_empty());
        let has_cols = mesh.faces.iter().any(|f| f.colors.len() == f.verts.len() && !f.colors.is_empty());

        let mut prim_groups: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
        for (fi, f) in mesh.faces.iter().enumerate() {
            if f.verts.len() >= 3 {
                let mid = if has_mats { f.mat_id } else { 0 };
                prim_groups.entry(mid).or_default().push(fi);
            }
        }

        let mut prims: Vec<JsonVal> = Vec::new();
        for (mid, fids) in prim_groups {
            let mut vmap: BTreeMap<GlbVertKey, u32> = BTreeMap::new();
            let mut positions: Vec<[f32; 3]> = Vec::new();
            let mut normals: Vec<[f32; 3]> = Vec::new();
            let mut uvs0: Vec<[f32; 2]> = Vec::new();
            let mut uvs1: Vec<[f32; 2]> = Vec::new();
            let mut colors: Vec<[f32; 4]> = Vec::new();
            let mut indices: Vec<u32> = Vec::new();
            let mut bmin = [f32::INFINITY; 3];
            let mut bmax = [f32::NEG_INFINITY; 3];

            for fi in fids {
                let f = &mesh.faces[fi];
                let fnrm = face_unit_normal(&mesh.verts, &f.verts).to_f32_array();
                let n = f.verts.len();
                for i in 1..(n - 1) {
                    for ci in [0usize, i, i + 1] {
                        let vi = f.verts[ci];
                        let p = conv_pos(mesh.verts[vi]);
                        let raw_n = if f.normals.len() == n { f.normals[ci] } else { fnrm };
                        let dn = conv_dir(raw_n);
                        let uv0 = if f.uvs.len() == n {
                            [canon_f32(f.uvs[ci][0]), canon_f32(f.uvs[ci][1])]
                        } else {
                            [0.0, 0.0]
                        };
                        let uv1 = if f.uvs2.len() == n {
                            [canon_f32(f.uvs2[ci][0]), canon_f32(f.uvs2[ci][1])]
                        } else {
                            [0.0, 0.0]
                        };
                        let col = if f.colors.len() == n {
                            [
                                canon_f32(f.colors[ci][0]),
                                canon_f32(f.colors[ci][1]),
                                canon_f32(f.colors[ci][2]),
                                canon_f32(f.colors[ci][3]),
                            ]
                        } else {
                            [1.0, 1.0, 1.0, 1.0]
                        };
                        let key = GlbVertKey {
                            vi: vi as u32,
                            nrm: [dn[0].to_bits(), dn[1].to_bits(), dn[2].to_bits()],
                            uv0: [uv0[0].to_bits(), uv0[1].to_bits()],
                            uv1: [uv1[0].to_bits(), uv1[1].to_bits()],
                            col: [col[0].to_bits(), col[1].to_bits(), col[2].to_bits(), col[3].to_bits()],
                        };
                        let out_i = *vmap.entry(key).or_insert_with(|| {
                            let idx = positions.len() as u32;
                            for k in 0..3 {
                                bmin[k] = bmin[k].min(p[k]);
                                bmax[k] = bmax[k].max(p[k]);
                            }
                            positions.push(p);
                            normals.push(dn);
                            if has_uvs {
                                uvs0.push(uv0);
                            }
                            if has_uvs2 {
                                uvs1.push(uv1);
                            }
                            if has_cols {
                                colors.push(col);
                            }
                            idx
                        });
                        indices.push(out_i);
                    }
                }
            }

            if indices.is_empty() {
                continue;
            }
            b.align4();
            let pos_off = b.bin.len();
            for p in &positions {
                for &c in p {
                    b.bin.extend_from_slice(&c.to_le_bytes());
                }
            }
            let pos_bv = b.push_bv(pos_off, positions.len() * 12, 34962);
            let pos_acc = b.push_acc(
                pos_bv,
                5126,
                positions.len(),
                "VEC3",
                Some((
                    JsonVal::Arr(bmin.iter().map(|&c| JsonVal::num_f32(c)).collect()),
                    JsonVal::Arr(bmax.iter().map(|&c| JsonVal::num_f32(c)).collect()),
                )),
            );

            let nrm_off = b.bin.len();
            for n in &normals {
                for &c in n {
                    b.bin.extend_from_slice(&c.to_le_bytes());
                }
            }
            let nrm_bv = b.push_bv(nrm_off, normals.len() * 12, 34962);
            let nrm_acc = b.push_acc(nrm_bv, 5126, normals.len(), "VEC3", None);

            let mut attr_entries = vec![
                ("POSITION", JsonVal::usize_val(pos_acc)),
                ("NORMAL", JsonVal::usize_val(nrm_acc)),
            ];
            if has_uvs {
                let off = b.bin.len();
                for uv in &uvs0 {
                    b.bin.extend_from_slice(&uv[0].to_le_bytes());
                    b.bin.extend_from_slice(&uv[1].to_le_bytes());
                }
                let bv = b.push_bv(off, uvs0.len() * 8, 34962);
                let acc = b.push_acc(bv, 5126, uvs0.len(), "VEC2", None);
                attr_entries.push(("TEXCOORD_0", JsonVal::usize_val(acc)));
            }
            if has_uvs2 {
                let off = b.bin.len();
                for uv in &uvs1 {
                    b.bin.extend_from_slice(&uv[0].to_le_bytes());
                    b.bin.extend_from_slice(&uv[1].to_le_bytes());
                }
                let bv = b.push_bv(off, uvs1.len() * 8, 34962);
                let acc = b.push_acc(bv, 5126, uvs1.len(), "VEC2", None);
                attr_entries.push(("TEXCOORD_1", JsonVal::usize_val(acc)));
            }
            if has_cols {
                let off = b.bin.len();
                for col in &colors {
                    for &c in col {
                        b.bin.extend_from_slice(&c.to_le_bytes());
                    }
                }
                let bv = b.push_bv(off, colors.len() * 16, 34962);
                let acc = b.push_acc(bv, 5126, colors.len(), "VEC4", None);
                attr_entries.push(("COLOR_0", JsonVal::usize_val(acc)));
            }

            b.align4();
            let idx_off = b.bin.len();
            let (idx_ctype, idx_bytes) = if positions.len() <= u16::MAX as usize {
                for &ix in &indices {
                    b.bin.extend_from_slice(&(ix as u16).to_le_bytes());
                }
                (5123u64, indices.len() * 2)
            } else {
                for &ix in &indices {
                    b.bin.extend_from_slice(&ix.to_le_bytes());
                }
                (5125u64, indices.len() * 4)
            };
            let idx_bv = b.push_bv(idx_off, idx_bytes, 34963);
            let idx_acc = b.push_acc(idx_bv, idx_ctype, indices.len(), "SCALAR", None);

            let mut prim = JsonVal::obj(vec![
                ("attributes", JsonVal::obj(attr_entries)),
                ("indices", JsonVal::usize_val(idx_acc)),
                ("mode", JsonVal::Num(4.0)),
            ]);
            if has_mats {
                if let Some(m) = mesh.materials.get(mid as usize) {
                    let mat_idx = b.register_material(m);
                    prim.obj_push("material", JsonVal::usize_val(mat_idx));
                }
            }
            prims.push(prim);
        }

        if prims.is_empty() {
            continue;
        }
        let mut mobj = JsonVal::obj(vec![("primitives", JsonVal::Arr(prims))]);
        if let Some(ex) = extras_to_json_obj(&mesh.node_extras) {
            mobj.obj_push("extras", ex);
        }
        mesh_remap[mi] = Some(gltf_meshes.len());
        gltf_meshes.push(mobj);
    }
    if !scene.meshes.is_empty() && gltf_meshes.is_empty() {
        return Err("cannot export empty mesh (0 valid triangles) to GLB".to_string());
    }

    // Build parent -> children lists and root nodes.
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); scene.nodes.len()];
    let mut roots: Vec<usize> = Vec::new();
    for (ni, n) in scene.nodes.iter().enumerate() {
        if let Some(p) = n.parent {
            children[p].push(ni);
        } else {
            roots.push(ni);
        }
    }

    let mut gltf_nodes: Vec<JsonVal> = Vec::with_capacity(scene.nodes.len());
    for (ni, n) in scene.nodes.iter().enumerate() {
        let mut obj = JsonVal::obj(vec![("name", JsonVal::Str(n.name.clone()))]);
        if let Some(mi) = n.mesh_index.and_then(|raw| mesh_remap[raw]) {
            obj.obj_push("mesh", JsonVal::usize_val(mi));
        }
        let t = n.transform.translation;
        if t != [0.0, 0.0, 0.0] {
            let ct = if yup {
                [t[0] * scale, t[2] * scale, -t[1] * scale]
            } else {
                [t[0] * scale, t[1] * scale, t[2] * scale]
            };
            obj.obj_push(
                "translation",
                JsonVal::Arr(ct.iter().map(|&c| JsonVal::num(c)).collect()),
            );
        }
        let r = n.transform.rotation_deg;
        if r != [0.0, 0.0, 0.0] {
            let q = euler_xyz_to_glb_quat(r, yup);
            obj.obj_push(
                "rotation",
                JsonVal::Arr(q.iter().map(|&c| JsonVal::num(c)).collect()),
            );
        }
        let sc = n.transform.scale;
        if sc != [1.0, 1.0, 1.0] {
            let cs = if yup {
                [sc[0], sc[2], sc[1]]
            } else {
                sc
            };
            obj.obj_push(
                "scale",
                JsonVal::Arr(cs.iter().map(|&c| JsonVal::num(c)).collect()),
            );
        }
        if !children[ni].is_empty() {
            obj.obj_push(
                "children",
                JsonVal::Arr(children[ni].iter().map(|&ci| JsonVal::usize_val(ci)).collect()),
            );
        }
        if let Some(ex) = extras_to_json_obj(&n.extras) {
            obj.obj_push("extras", ex);
        }
        gltf_nodes.push(obj);
    }

    b.align4();
    let mut root = JsonVal::obj(vec![
        (
            "asset",
            JsonVal::obj(vec![
                ("version", JsonVal::Str("2.0".to_string())),
                ("generator", JsonVal::Str("mmcad-mesh 0.4".to_string())),
                (
                    "extras",
                    JsonVal::obj(vec![
                        ("mmcad_yup", JsonVal::Bool(yup)),
                        ("mmcad_source_unit", JsonVal::Str(scene.unit.as_str().to_string())),
                    ]),
                ),
            ]),
        ),
        ("scene", JsonVal::usize_val(0)),
        (
            "scenes",
            JsonVal::Arr(vec![JsonVal::obj(vec![(
                "nodes",
                JsonVal::Arr(roots.into_iter().map(JsonVal::usize_val).collect()),
            )])]),
        ),
        ("nodes", JsonVal::Arr(gltf_nodes)),
    ]);
    if !gltf_meshes.is_empty() {
        root.obj_push("meshes", JsonVal::Arr(gltf_meshes));
    }
    if !b.accessors.is_empty() {
        root.obj_push("accessors", JsonVal::Arr(b.accessors));
    }
    if !b.buffer_views.is_empty() {
        root.obj_push("bufferViews", JsonVal::Arr(b.buffer_views));
    }
    if !b.bin.is_empty() {
        root.obj_push(
            "buffers",
            JsonVal::Arr(vec![JsonVal::obj(vec![(
                "byteLength",
                JsonVal::usize_val(b.bin.len()),
            )])]),
        );
    }
    if !b.materials.is_empty() {
        root.obj_push("materials", JsonVal::Arr(b.materials));
    }

    let mut json_bytes = root.to_compact_string().into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let bin_chunk_len = if b.bin.is_empty() { 0 } else { 8 + b.bin.len() };
    let total_len = 12 + 8 + json_bytes.len() + bin_chunk_len;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    if !b.bin.is_empty() {
        out.extend_from_slice(&(b.bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&b.bin);
    }
    Ok(out)
}

// --- Wavefront OBJ I/O (preserves cracks for repair!) ---

/// Import a Wavefront `.obj` mesh without pre-welding distinct `v` vertices.
pub fn read_obj_scene(bytes: &[u8]) -> Result<IrScene, String> {
    if bytes.len() > MAX_MESH_IMPORT_BYTES {
        return Err(format!("OBJ exceeds max size ({MAX_MESH_IMPORT_BYTES} bytes)"));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| format!("OBJ invalid UTF-8: {e}"))?;
    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut norms: Vec<[f32; 3]> = Vec::new();
    let mut mats: Vec<IrMaterial> = Vec::new();
    let mut mat_map: BTreeMap<String, u16> = BTreeMap::new();
    let mut cur_mat: u16 = 0;

    let mut meshes: Vec<IrMesh> = Vec::new();
    let mut nodes: Vec<IrNode> = Vec::new();
    let mut cur_name = "mesh".to_string();
    let mut cur_faces: Vec<IrFace> = Vec::new();
    let mut total_faces = 0usize;

    let flush_group = |name: String,
                       faces: &mut Vec<IrFace>,
                       verts: &[[f64; 3]],
                       mats: &[IrMaterial],
                       meshes: &mut Vec<IrMesh>,
                       nodes: &mut Vec<IrNode>| {
        if faces.is_empty() {
            return;
        }
        let mut local_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut local_verts: Vec<[f64; 3]> = Vec::new();
        let mut taken = std::mem::take(faces);
        for f in &mut taken {
            for vi in &mut f.verts {
                let mapped = *local_map.entry(*vi).or_insert_with(|| {
                    let id = local_verts.len();
                    local_verts.push(verts[*vi]);
                    id
                });
                *vi = mapped;
            }
        }
        let m_mats = if mats.is_empty() {
            vec![IrMaterial::default()]
        } else {
            mats.to_vec()
        };
        let mi = meshes.len();
        meshes.push(IrMesh {
            verts: local_verts,
            faces: taken,
            materials: m_mats,
            ..IrMesh::default()
        });
        let mut n_name = name;
        if nodes.iter().any(|n| n.name == n_name) {
            n_name = format!("{n_name}_{mi}");
        }
        nodes.push(IrNode {
            name: n_name,
            mesh_index: Some(mi),
            transform: IrTransform::default(),
            parent: None,
            sockets: Vec::new(),
            extras: Vec::new(),
            is_instance: false,
        });
    };

    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let mut parts = l.split_whitespace();
        let Some(tag) = parts.next() else { continue };
        match tag {
            "v" => {
                let x: f64 = parts.next().ok_or("OBJ v missing x")?.parse().map_err(|e| format!("OBJ v x: {e}"))?;
                let y: f64 = parts.next().ok_or("OBJ v missing y")?.parse().map_err(|e| format!("OBJ v y: {e}"))?;
                let z: f64 = parts.next().ok_or("OBJ v missing z")?.parse().map_err(|e| format!("OBJ v z: {e}"))?;
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    return Err("OBJ contains non-finite vertex coordinate".to_string());
                }
                verts.push([canon_f64(x), canon_f64(y), canon_f64(z)]);
            }
            "vt" => {
                let u: f32 = parts.next().ok_or("OBJ vt missing u")?.parse().map_err(|e| format!("OBJ vt u: {e}"))?;
                let v: f32 = parts.next().ok_or("OBJ vt missing v")?.parse().map_err(|e| format!("OBJ vt v: {e}"))?;
                if u.is_finite() && v.is_finite() {
                    uvs.push([canon_f32(u), canon_f32(v)]);
                }
            }
            "vn" => {
                let x: f32 = parts.next().ok_or("OBJ vn missing x")?.parse().map_err(|e| format!("OBJ vn x: {e}"))?;
                let y: f32 = parts.next().ok_or("OBJ vn missing y")?.parse().map_err(|e| format!("OBJ vn y: {e}"))?;
                let z: f32 = parts.next().ok_or("OBJ vn missing z")?.parse().map_err(|e| format!("OBJ vn z: {e}"))?;
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    norms.push([canon_f32(x), canon_f32(y), canon_f32(z)]);
                }
            }
            "usemtl" => {
                let mname = parts.next().unwrap_or("default").trim();
                let key = if mname.is_empty() { "default" } else { mname };
                if let Some(&id) = mat_map.get(key) {
                    cur_mat = id;
                } else {
                    let id = mats.len() as u16;
                    mats.push(IrMaterial {
                        name: key.to_string(),
                        ..IrMaterial::default()
                    });
                    mat_map.insert(key.to_string(), id);
                    cur_mat = id;
                }
            }
            "o" | "g" => {
                if !cur_faces.is_empty() {
                    flush_group(cur_name.clone(), &mut cur_faces, &verts, &mats, &mut meshes, &mut nodes);
                }
                if let Some(n) = parts.next() {
                    if !n.trim().is_empty() {
                        cur_name = n.trim().to_string();
                    }
                }
            }
            "f" => {
                total_faces += 1;
                if total_faces > MAX_MESH_FACES {
                    return Err(format!("OBJ exceeds max face budget ({MAX_MESH_FACES})"));
                }
                let mut f_verts = Vec::new();
                let mut f_uvs = Vec::new();
                let mut f_nrms = Vec::new();
                let mut all_uvs = true;
                let mut all_nrms = true;
                for tok in parts {
                    let mut segs = tok.split('/');
                    let vs = segs.next().unwrap_or("");
                    if vs.is_empty() {
                        continue;
                    }
                    let vi_raw: isize = vs.parse().map_err(|e| format!("OBJ face vertex '{tok}': {e}"))?;
                    let vi = resolve_obj_index(vi_raw, verts.len(), "vertex")?;
                    f_verts.push(vi);
                    match segs.next() {
                        Some(ts) if !ts.is_empty() => {
                            let ti_raw: isize = ts.parse().map_err(|e| format!("OBJ face uv '{tok}': {e}"))?;
                            let ti = resolve_obj_index(ti_raw, uvs.len(), "uv")?;
                            f_uvs.push(uvs[ti]);
                        }
                        _ => all_uvs = false,
                    }
                    match segs.next() {
                        Some(ns) if !ns.is_empty() => {
                            let ni_raw: isize = ns.parse().map_err(|e| format!("OBJ face normal '{tok}': {e}"))?;
                            let ni = resolve_obj_index(ni_raw, norms.len(), "normal")?;
                            f_nrms.push(norms[ni]);
                        }
                        _ => all_nrms = false,
                    }
                }
                if f_verts.len() >= 3 {
                    let mut f = empty_face(f_verts);
                    f.mat_id = cur_mat;
                    if all_uvs && f_uvs.len() == f.verts.len() {
                        f.uvs = f_uvs;
                    }
                    if all_nrms && f_nrms.len() == f.verts.len() {
                        f.normals = f_nrms;
                    }
                    cur_faces.push(f);
                }
            }
            _ => {}
        }
    }
    flush_group(cur_name, &mut cur_faces, &verts, &mats, &mut meshes, &mut nodes);
    if meshes.is_empty() {
        return Err("OBJ contained no valid faces".to_string());
    }
    let scene = IrScene {
        unit: IrLengthUnit::Mm,
        meshes,
        nodes,
        intents: Vec::new(),
    };
    scene.validate()?;
    Ok(scene)
}

fn resolve_obj_index(raw: isize, len: usize, kind: &str) -> Result<usize, String> {
    if raw > 0 {
        let idx = (raw - 1) as usize;
        if idx >= len {
            return Err(format!("OBJ {kind} index {raw} out of bounds ({len})"));
        }
        Ok(idx)
    } else if raw < 0 {
        let abs = (-raw) as usize;
        if abs > len {
            return Err(format!("OBJ negative {kind} index {raw} out of bounds ({len})"));
        }
        Ok(len - abs)
    } else {
        Err(format!("OBJ {kind} index 0 is invalid"))
    }
}

/// Export an [`IrScene`] to Wavefront `.obj` bytes with deduplicated `vt`/`vn`, `o`, and `usemtl`.
pub fn write_obj_scene(scene: &IrScene) -> Result<Vec<u8>, String> {
    use std::fmt::Write as _;
    scene.validate()?;
    let mut s = String::from("# Exported by mmcad-mesh 0.4\n");
    let mut v_off = 0usize;
    let mut vt_off = 0usize;
    let mut vn_off = 0usize;
    let mut vt_map: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut vn_map: BTreeMap<(u32, u32, u32), usize> = BTreeMap::new();

    for (ni, node) in scene.nodes.iter().enumerate() {
        let Some(mi) = node.mesh_index else { continue };
        let mesh = &scene.meshes[mi];
        if mesh.faces.is_empty() {
            continue;
        }
        let wm = crate::acd::node_world_matrix(scene, ni);
        let m3 = [
            [wm[0][0], wm[0][1], wm[0][2]],
            [wm[1][0], wm[1][1], wm[1][2]],
            [wm[2][0], wm[2][1], wm[2][2]],
        ];
        let flip = mat3_det(m3) < 0.0;
        let n_mat = mat3_inverse_transpose(m3);
        let xform_pos = |v: [f64; 3]| -> [f64; 3] {
            [
                canon_f64(wm[0][0] * v[0] + wm[0][1] * v[1] + wm[0][2] * v[2] + wm[0][3]),
                canon_f64(wm[1][0] * v[0] + wm[1][1] * v[1] + wm[1][2] * v[2] + wm[1][3]),
                canon_f64(wm[2][0] * v[0] + wm[2][1] * v[1] + wm[2][2] * v[2] + wm[2][3]),
            ]
        };
        let xform_nrm = |n: [f32; 3]| -> [f32; 3] {
            let nx = n_mat[0][0] * n[0] as f64 + n_mat[0][1] * n[1] as f64 + n_mat[0][2] * n[2] as f64;
            let ny = n_mat[1][0] * n[0] as f64 + n_mat[1][1] * n[1] as f64 + n_mat[1][2] * n[2] as f64;
            let nz = n_mat[2][0] * n[0] as f64 + n_mat[2][1] * n[1] as f64 + n_mat[2][2] * n[2] as f64;
            Vec3::new(nx, ny, nz).normalized_or_zero().to_f32_array()
        };

        let _ = writeln!(s, "o {}", node.name);
        for v in &mesh.verts {
            let tv = xform_pos(*v);
            let _ = writeln!(s, "v {:.8} {:.8} {:.8}", tv[0], tv[1], tv[2]);
        }
        // Emit unique UVs and world-transformed normals for this object.
        let mut local_uvs: Vec<[f32; 2]> = Vec::new();
        let mut local_nrms: Vec<[f32; 3]> = Vec::new();
        vt_map.clear();
        vn_map.clear();
        let mut face_world_nrms: Vec<Vec<[f32; 3]>> = Vec::with_capacity(mesh.faces.len());
        for f in &mesh.faces {
            if f.uvs.len() == f.verts.len() {
                for &uv in &f.uvs {
                    let k = (canon_f32(uv[0]).to_bits(), canon_f32(uv[1]).to_bits());
                    vt_map.entry(k).or_insert_with(|| {
                        let id = local_uvs.len();
                        local_uvs.push([canon_f32(uv[0]), canon_f32(uv[1])]);
                        id
                    });
                }
            }
            if f.normals.len() == f.verts.len() {
                let mut row = Vec::with_capacity(f.normals.len());
                for &n in &f.normals {
                    let tn = xform_nrm(n);
                    let k = (tn[0].to_bits(), tn[1].to_bits(), tn[2].to_bits());
                    vn_map.entry(k).or_insert_with(|| {
                        let id = local_nrms.len();
                        local_nrms.push(tn);
                        id
                    });
                    row.push(tn);
                }
                face_world_nrms.push(row);
            } else {
                face_world_nrms.push(Vec::new());
            }
        }
        for uv in &local_uvs {
            let _ = writeln!(s, "vt {:.7} {:.7}", uv[0], uv[1]);
        }
        for n in &local_nrms {
            let _ = writeln!(s, "vn {:.7} {:.7} {:.7}", n[0], n[1], n[2]);
        }
        let mut active_mat: Option<u16> = None;
        for (fi, f) in mesh.faces.iter().enumerate() {
            if !mesh.materials.is_empty() && active_mat != Some(f.mat_id) {
                active_mat = Some(f.mat_id);
                let mname = &mesh.materials[f.mat_id as usize].name;
                let _ = writeln!(s, "usemtl {mname}");
            }
            s.push('f');
            let has_uv = f.uvs.len() == f.verts.len() && !f.uvs.is_empty();
            let has_nrm = f.normals.len() == f.verts.len() && !f.normals.is_empty();
            let corner_order: Vec<usize> = if flip {
                (0..f.verts.len()).rev().collect()
            } else {
                (0..f.verts.len()).collect()
            };
            for ci in corner_order {
                let vi = f.verts[ci];
                let v1 = v_off + vi + 1;
                match (has_uv, has_nrm) {
                    (true, true) => {
                        let uv = f.uvs[ci];
                        let tn = face_world_nrms[fi][ci];
                        let t1 = vt_off + vt_map[&(canon_f32(uv[0]).to_bits(), canon_f32(uv[1]).to_bits())] + 1;
                        let n1 = vn_off + vn_map[&(tn[0].to_bits(), tn[1].to_bits(), tn[2].to_bits())] + 1;
                        let _ = write!(s, " {v1}/{t1}/{n1}");
                    }
                    (true, false) => {
                        let uv = f.uvs[ci];
                        let t1 = vt_off + vt_map[&(canon_f32(uv[0]).to_bits(), canon_f32(uv[1]).to_bits())] + 1;
                        let _ = write!(s, " {v1}/{t1}");
                    }
                    (false, true) => {
                        let tn = face_world_nrms[fi][ci];
                        let n1 = vn_off + vn_map[&(tn[0].to_bits(), tn[1].to_bits(), tn[2].to_bits())] + 1;
                        let _ = write!(s, " {v1}//{n1}");
                    }
                    (false, false) => {
                        let _ = write!(s, " {v1}");
                    }
                }
            }
            s.push('\n');
        }
        v_off += mesh.verts.len();
        vt_off += local_uvs.len();
        vn_off += local_nrms.len();
    }
    Ok(s.into_bytes())
}

// --- Binary & ASCII STL I/O ---

/// Import a binary or ASCII `.stl` mesh into an [`IrMesh`], welding exact bit-matching corners.
pub fn read_stl_mesh(bytes: &[u8]) -> Result<IrMesh, String> {
    if bytes.len() > MAX_MESH_IMPORT_BYTES {
        return Err(format!("STL exceeds max size ({MAX_MESH_IMPORT_BYTES} bytes)"));
    }
    let is_ascii = std::str::from_utf8(bytes)
        .ok()
        .is_some_and(|t| t.trim_start().starts_with("solid") && t.contains("facet") && t.contains("endsolid"));

    let mut mesh = IrMesh {
        materials: vec![IrMaterial::default()],
        ..IrMesh::default()
    };
    let mut weld: BTreeMap<(u64, u64, u64), usize> = BTreeMap::new();

    if !is_ascii && bytes.len() >= 84 {
        let n_tris = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if n_tris > 0 && n_tris <= MAX_MESH_FACES && 84 + n_tris * 50 == bytes.len() {
            for i in 0..n_tris {
                let base = 84 + i * 50 + 12;
                let mut tri = [0usize; 3];
                for (k, slot) in tri.iter_mut().enumerate() {
                    let off = base + k * 12;
                    let x = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as f64;
                    let y = f32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]) as f64;
                    let z = f32::from_le_bytes([bytes[off + 8], bytes[off + 9], bytes[off + 10], bytes[off + 11]]) as f64;
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return Err("binary STL contains non-finite vertex".to_string());
                    }
                    let p = [canon_f64(x), canon_f64(y), canon_f64(z)];
                    *slot = *weld.entry(pos_bits(p)).or_insert_with(|| {
                        let id = mesh.verts.len();
                        mesh.verts.push(p);
                        id
                    });
                }
                if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                    mesh.faces.push(empty_face(tri.to_vec()));
                }
            }
            if mesh.faces.is_empty() {
                return Err("binary STL contained no valid triangles".to_string());
            }
            mesh.validate()?;
            return Ok(mesh);
        }
    }

    let text = std::str::from_utf8(bytes)
        .map_err(|_| "STL is neither valid binary nor UTF-8 ASCII".to_string())?;
    let mut cur: Vec<usize> = Vec::with_capacity(3);
    for line in text.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("vertex") {
            let mut nums = rest.split_whitespace();
            let x: f64 = nums.next().ok_or("ASCII STL vertex missing x")?.parse().map_err(|e| format!("STL x: {e}"))?;
            let y: f64 = nums.next().ok_or("ASCII STL vertex missing y")?.parse().map_err(|e| format!("STL y: {e}"))?;
            let z: f64 = nums.next().ok_or("ASCII STL vertex missing z")?.parse().map_err(|e| format!("STL z: {e}"))?;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("ASCII STL contains non-finite vertex".to_string());
            }
            let p = [canon_f64(x), canon_f64(y), canon_f64(z)];
            let vi = *weld.entry(pos_bits(p)).or_insert_with(|| {
                let id = mesh.verts.len();
                mesh.verts.push(p);
                id
            });
            cur.push(vi);
            if cur.len() == 3 {
                if mesh.faces.len() >= MAX_MESH_FACES {
                    return Err(format!("STL exceeds max face budget ({MAX_MESH_FACES})"));
                }
                if cur[0] != cur[1] && cur[1] != cur[2] && cur[2] != cur[0] {
                    mesh.faces.push(empty_face(cur.clone()));
                }
                cur.clear();
            }
        }
    }
    if mesh.faces.is_empty() {
        return Err("STL contained no valid triangles".to_string());
    }
    mesh.validate()?;
    Ok(mesh)
}

/// Export an [`IrMesh`] as binary little-endian STL bytes.
pub fn write_stl_binary_mesh(mesh: &IrMesh) -> Result<Vec<u8>, String> {
    mesh.validate()?;
    let n_tris = mesh.triangle_count();
    let mut out = Vec::with_capacity(84 + n_tris * 50);
    let mut header = [0u8; 80];
    let msg = b"mmcad-mesh 0.4 binary STL";
    header[..msg.len()].copy_from_slice(msg);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(n_tris as u32).to_le_bytes());
    for f in &mesh.faces {
        if f.verts.len() < 3 {
            continue;
        }
        let n = face_unit_normal(&mesh.verts, &f.verts).to_f32_array();
        for i in 1..(f.verts.len() - 1) {
            let tri = [f.verts[0], f.verts[i], f.verts[i + 1]];
            for &c in &n {
                out.extend_from_slice(&canon_f32(c).to_le_bytes());
            }
            for vi in tri {
                let p = mesh.verts[vi];
                for &c in &p {
                    out.extend_from_slice(&canon_f32(c as f32).to_le_bytes());
                }
            }
            out.extend_from_slice(&0u16.to_le_bytes());
        }
    }
    Ok(out)
}

/// Export an [`IrMesh`] as UTF-8 ASCII STL bytes.
pub fn write_stl_ascii_mesh(mesh: &IrMesh, solid_name: &str) -> Result<Vec<u8>, String> {
    use std::fmt::Write as _;
    mesh.validate()?;
    let name = if solid_name.trim().is_empty() {
        "mmcad_mesh"
    } else {
        solid_name.trim()
    };
    let mut s = format!("solid {name}\n");
    for f in &mesh.faces {
        if f.verts.len() < 3 {
            continue;
        }
        let n = face_unit_normal(&mesh.verts, &f.verts);
        for i in 1..(f.verts.len() - 1) {
            let tri = [f.verts[0], f.verts[i], f.verts[i + 1]];
            let _ = writeln!(
                s,
                "  facet normal {:.7e} {:.7e} {:.7e}",
                canon_f64(n.x),
                canon_f64(n.y),
                canon_f64(n.z)
            );
            s.push_str("    outer loop\n");
            for vi in tri {
                let p = mesh.verts[vi];
                let _ = writeln!(
                    s,
                    "      vertex {:.7e} {:.7e} {:.7e}",
                    canon_f64(p[0]),
                    canon_f64(p[1]),
                    canon_f64(p[2])
                );
            }
            s.push_str("    endloop\n  endfacet\n");
        }
    }
    let _ = writeln!(s, "endsolid {name}");
    Ok(s.into_bytes())
}

// --- High-level Scene/Mesh Dispatch ---

/// Read a mesh or multi-node scene from bytes according to `ext`.
pub fn read_scene_bytes(
    bytes: &[u8],
    fmt: MeshFormat,
    yup_override: Option<bool>,
) -> Result<IrScene, String> {
    match fmt {
        MeshFormat::Glb => read_glb_scene(bytes, yup_override),
        MeshFormat::Obj => read_obj_scene(bytes),
        MeshFormat::Stl => {
            let m = read_stl_mesh(bytes)?;
            Ok(IrScene {
                unit: IrLengthUnit::Mm,
                meshes: vec![m],
                nodes: vec![IrNode {
                    name: "mesh".to_string(),
                    mesh_index: Some(0),
                    transform: IrTransform::default(),
                    parent: None,
                    sockets: Vec::new(),
                    extras: Vec::new(),
                    is_instance: false,
                }],
                intents: Vec::new(),
            })
        }
    }
}

/// Read a mesh or multi-node scene from disk.
pub fn read_scene_file(path: &Path, yup_override: Option<bool>) -> Result<(IrScene, MeshFormat), String> {
    let fmt = MeshFormat::from_path(path)?;
    let bytes = read_file_bounded(path, MAX_MESH_IMPORT_BYTES, "mesh file")?;
    let scene = read_scene_bytes(&bytes, fmt, yup_override)?;
    Ok((scene, fmt))
}

/// Encode an [`IrScene`] into `.glb`, `.obj`, or `.stl` (binary or ASCII) bytes.
pub fn write_scene_bytes(
    scene: &IrScene,
    fmt: MeshFormat,
    yup: bool,
    ascii_stl: bool,
) -> Result<Vec<u8>, String> {
    match fmt {
        MeshFormat::Glb => write_glb_scene(scene, yup),
        MeshFormat::Obj => write_obj_scene(scene),
        MeshFormat::Stl => {
            let merged = crate::acd::flatten_scene_to_mesh(scene);
            if ascii_stl {
                write_stl_ascii_mesh(&merged, "mmcad_mesh")
            } else {
                write_stl_binary_mesh(&merged)
            }
        }
    }
}

/// Write an [`IrScene`] to disk using its file extension.
pub fn write_scene_file(
    scene: &IrScene,
    path: &Path,
    yup: bool,
    ascii_stl: bool,
) -> Result<MeshFormat, String> {
    let fmt = MeshFormat::from_path(path)?;
    let bytes = write_scene_bytes(scene, fmt, yup, ascii_stl)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
    }
    std::fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(fmt)
}

/// Suppress unused warnings when trig helper is only needed on selected paths.
#[allow(dead_code)]
fn _keep_trig() {
    let _ = det_sin_cos(0.0);
}

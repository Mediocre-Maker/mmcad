//! Fast native exporters: Binary glTF 2.0 (.glb), faceted ISO 10303-21 STEP (.step),
//! 3D Manufacturing Format (.3mf), Wavefront (.obj), Binary (.stl), and optional Blender bridge.

use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Convert one sRGB channel in `[0, 1]` to linear light using IEC 61966-2-1.
#[inline]
pub fn srgb_to_linear_f32(c: f32) -> f32 {
    let x = (c as f64).clamp(0.0, 1.0);
    let lin = if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    };
    lin.clamp(0.0, 1.0) as f32
}

/// Convert one linear light channel in `[0, 1]` to sRGB using IEC 61966-2-1.
#[inline]
pub fn linear_to_srgb_f32(l: f32) -> f32 {
    let x = (l as f64).clamp(0.0, 1.0);
    let srgb = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    srgb.clamp(0.0, 1.0) as f32
}

/// Convert an sRGB `[r, g, b, a]` color to glTF 2.0 linear `baseColorFactor` (alpha preserved linearly).
#[inline]
pub fn srgb_rgba_to_linear(rgba: [f32; 4]) -> [f32; 4] {
    [
        srgb_to_linear_f32(rgba[0]),
        srgb_to_linear_f32(rgba[1]),
        srgb_to_linear_f32(rgba[2]),
        rgba[3].clamp(0.0, 1.0),
    ]
}

/// Convert a glTF 2.0 linear `baseColorFactor` `[r, g, b, a]` back to sRGB (alpha preserved linearly).
#[inline]
pub fn linear_rgba_to_srgb(rgba: [f32; 4]) -> [f32; 4] {
    [
        linear_to_srgb_f32(rgba[0]),
        linear_to_srgb_f32(rgba[1]),
        linear_to_srgb_f32(rgba[2]),
        rgba[3].clamp(0.0, 1.0),
    ]
}

#[derive(Default)]
struct GltfMaterialRegistry {
    entries: Vec<(String, [f32; 4], f32, f32)>,
    dedup: BTreeMap<(String, [u32; 6]), usize>,
    used_names: BTreeSet<String>,
    warnings: Vec<String>,
}

impl GltfMaterialRegistry {
    fn register(&mut self, mat: &Material) -> usize {
        let lin = srgb_rgba_to_linear(mat.color);
        let metallic = mat.metallic.clamp(0.0, 1.0);
        let roughness = mat.roughness.clamp(0.0, 1.0);
        let fbits = |v: f32| if v == 0.0 { 0u32 } else { v.to_bits() };
        let key = (
            mat.name.clone(),
            [
                fbits(lin[0]),
                fbits(lin[1]),
                fbits(lin[2]),
                fbits(lin[3]),
                fbits(metallic),
                fbits(roughness),
            ],
        );
        if let Some(&slot) = self.dedup.get(&key) {
            return slot;
        }
        let emit_name = if !self.used_names.contains(&mat.name) {
            mat.name.clone()
        } else {
            let mut k = 2usize;
            let disambiguated = loop {
                let cand = format!("{}_{k}", mat.name);
                if !self.used_names.contains(&cand) {
                    break cand;
                }
                k += 1;
            };
            self.warnings.push(format!(
                "material '{}' reused with different parameters; disambiguated as '{}'",
                mat.name, disambiguated
            ));
            disambiguated
        };
        let slot = self.entries.len();
        self.used_names.insert(emit_name.clone());
        self.entries.push((emit_name, lin, metallic, roughness));
        self.dedup.insert(key, slot);
        slot
    }
}

/// Inspect active referenced materials across an ordered sequence of scene meshes and return any
/// deterministic material-name collision warnings (matching glTF scene export disambiguation).
pub(crate) fn collect_scene_material_warnings<'a>(meshes: impl IntoIterator<Item = &'a PolyMesh>) -> Vec<String> {
    let mut reg = GltfMaterialRegistry::default();
    for mesh in meshes {
        if mesh.materials.is_empty() || mesh.faces.is_empty() {
            continue;
        }
        let n_mats = mesh.materials.len();
        let mut used = vec![false; n_mats];
        for f in &mesh.faces {
            if !f.verts.is_empty() {
                used[(f.mat_id as usize).min(n_mats - 1)] = true;
            }
        }
        for (gid, mat) in mesh.materials.iter().enumerate() {
            if used[gid] {
                reg.register(mat);
            }
        }
    }
    reg.warnings
}

/// Modeling length unit tracked by scenes and emitted explicitly by CAD/print exporters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LengthUnit {
    #[default]
    Mm,
    Cm,
    M,
    In,
}

impl LengthUnit {
    /// Parse a length unit name or alias (case-insensitive).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => Ok(Self::Mm),
            "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => Ok(Self::Cm),
            "m" | "meter" | "meters" | "metre" | "metres" => Ok(Self::M),
            "in" | "inch" | "inches" => Ok(Self::In),
            _ => Err(format!("unknown length unit '{s}' (supported: mm, cm, m, in)")),
        }
    }

    /// Short canonical unit token (`"mm"`, `"cm"`, `"m"`, `"in"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mm => "mm",
            Self::Cm => "cm",
            Self::M => "m",
            Self::In => "in",
        }
    }

    /// 3MF specification `<model unit="...">` attribute value.
    pub const fn threemf_unit(self) -> &'static str {
        match self {
            Self::Mm => "millimeter",
            Self::Cm => "centimeter",
            Self::M => "meter",
            Self::In => "inch",
        }
    }

    /// Scale factor converting one model unit into meters (glTF 2.0 convention).
    pub const fn to_meters(self) -> f64 {
        match self {
            Self::Mm => 0.001,
            Self::Cm => 0.01,
            Self::M => 1.0,
            Self::In => 0.0254,
        }
    }

    /// Scale factor converting one model unit into millimeters (DFM / slicer convention).
    pub const fn to_mm(self) -> f64 {
        match self {
            Self::Mm => 1.0,
            Self::Cm => 10.0,
            Self::M => 1000.0,
            Self::In => 25.4,
        }
    }
}

impl fmt::Display for LengthUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Compute deterministic triplanar box UV coordinates for vertex `p` on a face with normal `n`.
#[inline]
fn triplanar_uv(p: Vec3, n: Vec3) -> [f32; 2] {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if az >= ax && az >= ay {
        [p.x as f32, p.y as f32]
    } else if ax >= ay {
        [p.y as f32, p.z as f32]
    } else {
        [p.x as f32, p.z as f32]
    }
}

/// Serialize a PolyMesh to binary glTF 2.0 (.glb) bytes in memory (zero disk I/O),
/// scaling vertex positions from `unit` into meters per glTF 2.0 specification.
pub fn write_glb_bytes_with_unit(mesh: &PolyMesh, yup: bool, unit: LengthUnit) -> Result<Vec<u8>, String> {
    let scale = unit.to_meters();
    let conv_pos = |p: Vec3| -> [f32; 3] {
        let sp = p * scale;
        if yup {
            [sp.x as f32, sp.z as f32, (-sp.y) as f32]
        } else {
            sp.to_f32_array()
        }
    };
    let conv_dir = |n: Vec3| -> [f32; 3] {
        if yup {
            [n.x as f32, n.z as f32, (-n.y) as f32]
        } else {
            n.to_f32_array()
        }
    };

    let has_mats = !mesh.materials.is_empty();
    let num_groups = if has_mats { mesh.materials.len() } else { 1 };
    let est_tris = mesh.faces.len() * 2;
    let corner_normals = mesh.compute_corner_normals();
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(est_tris * 3);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(est_tris * 3);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(est_tris * 3);
    let mut group_indices: Vec<Vec<u32>> = (0..num_groups).map(|_| Vec::new()).collect();
    if num_groups == 1 {
        group_indices[0].reserve(est_tris * 3);
    }

    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];

    let use_weld = mesh.smooth_angle_deg.is_some() || mesh.faces.iter().any(|f| !f.uvs.is_empty());
    let mut vert_cache: BTreeMap<([i64; 3], [i32; 3], [i32; 2]), u32> = BTreeMap::new();

    for (fi, f) in mesh.faces.iter().enumerate() {
        let raw_n = mesh.face_normal(fi);
        let gid = if has_mats { (f.mat_id as usize).min(num_groups - 1) } else { 0 };
        let idxs = &mut group_indices[gid];
        let has_face_uvs = f.uvs.len() == f.verts.len();
        let cn = &corner_normals[fi];

        for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
            for ci in [ca, cb, cc] {
                let vi = f.verts[ci];
                let v = mesh.verts[vi];
                let p = conv_pos(v);
                let n = conv_dir(cn[ci]);
                let uv = if has_face_uvs { f.uvs[ci] } else { triplanar_uv(v * scale, raw_n) };
                for k in 0..3 {
                    bmin[k] = bmin[k].min(p[k]);
                    bmax[k] = bmax[k].max(p[k]);
                }
                if use_weld {
                    let key = (
                        [(p[0] as f64 * 1e6).round() as i64, (p[1] as f64 * 1e6).round() as i64, (p[2] as f64 * 1e6).round() as i64],
                        [(n[0] * 1e4).round() as i32, (n[1] * 1e4).round() as i32, (n[2] * 1e4).round() as i32],
                        [(uv[0] * 1e5).round() as i32, (uv[1] * 1e5).round() as i32],
                    );
                    let idx = *vert_cache.entry(key).or_insert_with(|| {
                        let id = positions.len() as u32;
                        positions.push(p);
                        normals.push(n);
                        uvs.push(uv);
                        id
                    });
                    idxs.push(idx);
                } else {
                    let id = positions.len() as u32;
                    positions.push(p);
                    normals.push(n);
                    uvs.push(uv);
                    idxs.push(id);
                }
            }
        }
    }

    if positions.is_empty() {
        return Err("cannot export empty mesh to GLB".into());
    }

    // Build BIN chunk: positions | normals | uvs | indices_group_0 | indices_group_1 ...
    let pos_bytes_len = positions.len() * 12;
    let nrm_bytes_len = normals.len() * 12;
    let uv_bytes_len = uvs.len() * 8;
    let total_idx_count: usize = group_indices.iter().map(|g| g.len()).sum();
    let mut bin = Vec::with_capacity(pos_bytes_len + nrm_bytes_len + uv_bytes_len + total_idx_count * 4 + 8);
    for p in &positions {
        bin.extend_from_slice(&p[0].to_le_bytes());
        bin.extend_from_slice(&p[1].to_le_bytes());
        bin.extend_from_slice(&p[2].to_le_bytes());
    }
    let nrm_offset = bin.len();
    for n in &normals {
        bin.extend_from_slice(&n[0].to_le_bytes());
        bin.extend_from_slice(&n[1].to_le_bytes());
        bin.extend_from_slice(&n[2].to_le_bytes());
    }
    let uv_offset = bin.len();
    for uv in &uvs {
        bin.extend_from_slice(&uv[0].to_le_bytes());
        bin.extend_from_slice(&uv[1].to_le_bytes());
    }

    // Emit index slices for each non-empty material group
    let mut idx_views: Vec<(usize, usize, usize, usize)> = Vec::new(); // (gid, byte_offset, byte_len, count)
    for (gid, idxs) in group_indices.iter().enumerate() {
        if idxs.is_empty() {
            continue;
        }
        let off = bin.len();
        for &i in idxs {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        idx_views.push((gid, off, idxs.len() * 4, idxs.len()));
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    // Direct JSON serialization (zero serde_json::Value DOM allocation)
    let mut prims_json = String::new();
    let mut bviews_json = format!(
        r#"{{"buffer":0,"byteOffset":0,"byteLength":{},"target":34962}},{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}},{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#,
        pos_bytes_len, nrm_offset, nrm_bytes_len, uv_offset, uv_bytes_len
    );
    let mut accs_json = format!(
        r#"{{"bufferView":0,"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}},{{"bufferView":1,"componentType":5126,"count":{},"type":"VEC3"}},{{"bufferView":2,"componentType":5126,"count":{},"type":"VEC2"}}"#,
        positions.len(),
        bmin[0], bmin[1], bmin[2],
        bmax[0], bmax[1], bmax[2],
        normals.len(),
        uvs.len(),
    );

    let mut mat_reg = GltfMaterialRegistry::default();
    for (k, &(gid, off, blen, cnt)) in idx_views.iter().enumerate() {
        let bv_idx = 3 + k;
        let acc_idx = 3 + k;
        bviews_json.push_str(&format!(
            r#",{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34963}}"#,
            off, blen
        ));
        accs_json.push_str(&format!(
            r#",{{"bufferView":{},"componentType":5125,"count":{},"type":"SCALAR"}}"#,
            bv_idx, cnt
        ));
        if k > 0 {
            prims_json.push(',');
        }
        if has_mats {
            let mslot = mat_reg.register(&mesh.materials[gid]);
            prims_json.push_str(&format!(
                r#"{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":{},"material":{},"mode":4}}"#,
                acc_idx, mslot
            ));
        } else {
            prims_json.push_str(&format!(
                r#"{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":{},"mode":4}}"#,
                acc_idx
            ));
        }
    }

    let mats_json = if !mat_reg.entries.is_empty() {
        let mut s = String::from(r#","materials":["#);
        for (i, (name, col, metallic, roughness)) in mat_reg.entries.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let escaped_name = serde_json::to_string(name).map_err(|e| e.to_string())?;
            s.push_str(&format!(
                r#"{{"name":{},"pbrMetallicRoughness":{{"baseColorFactor":[{},{},{},{}],"metallicFactor":{},"roughnessFactor":{}}}}}"#,
                escaped_name,
                col[0], col[1], col[2], col[3],
                metallic, roughness
            ));
        }
        s.push(']');
        s
    } else {
        String::new()
    };

    let yup_flag = if yup { "true" } else { "false" };
    let mut json_bytes = format!(
        r#"{{"asset":{{"version":"2.0","generator":"forma-core 0.4","extras":{{"forma_yup":{},"forma_source_unit":"{}"}}}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0,"name":"forma_mesh"}}],"meshes":[{{"name":"forma_mesh","primitives":[{}]}}]{},"buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}]}}"#,
        yup_flag,
        unit.as_str(),
        prims_json,
        mats_json,
        bin.len(),
        bviews_json,
        accs_json,
    )
    .into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    // GLB Header
    out.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes());          // version 2
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON Chunk
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(&json_bytes);
    // BIN Chunk
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Serialize a PolyMesh to binary glTF 2.0 (.glb) bytes in memory (assumes meter model coordinates).
pub fn write_glb_bytes(mesh: &PolyMesh, yup: bool) -> Result<Vec<u8>, String> {
    write_glb_bytes_with_unit(mesh, yup, LengthUnit::M)
}

/// Export a multi-object named scene graph to binary glTF 2.0 (`.glb`) with true mesh instancing,
/// scaling vertex positions and node translations from `unit` into meters per glTF 2.0 convention,
/// and returning any material disambiguation warnings alongside the `.glb` bytes.
pub fn write_scene_glb_bytes_with_warnings(
    nodes: &[(&str, &std::sync::Arc<PolyMesh>, [f64; 3])],
    yup: bool,
    unit: LengthUnit,
) -> Result<(Vec<u8>, Vec<String>), String> {
    if nodes.is_empty() {
        return Err("cannot export empty scene to GLB".into());
    }
    let scale = unit.to_meters();
    let conv_pos = |p: Vec3| -> [f32; 3] {
        let sp = p * scale;
        if yup { [sp.x as f32, sp.z as f32, (-sp.y) as f32] } else { sp.to_f32_array() }
    };
    let conv_dir = |n: Vec3| -> [f32; 3] {
        if yup { [n.x as f32, n.z as f32, (-n.y) as f32] } else { n.to_f32_array() }
    };

    let mut bin: Vec<u8> = Vec::new();
    let mut bviews: Vec<serde_json::Value> = Vec::new();
    let mut accessors: Vec<serde_json::Value> = Vec::new();
    let mut mat_reg = GltfMaterialRegistry::default();
    let mut gltf_meshes: Vec<serde_json::Value> = Vec::new();
    let mut mesh_ptr_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut gltf_nodes: Vec<serde_json::Value> = Vec::new();

    for &(node_name, arc_mesh, trans) in nodes {
        let ptr = std::sync::Arc::as_ptr(arc_mesh) as usize;
        let mesh_idx = if let Some(&existing) = mesh_ptr_map.get(&ptr) {
            existing
        } else {
            let mesh = arc_mesh.as_ref();
            let has_mats = !mesh.materials.is_empty();
            let num_groups = if has_mats { mesh.materials.len() } else { 1 };
            let corner_normals = mesh.compute_corner_normals();
            let mut positions: Vec<[f32; 3]> = Vec::new();
            let mut normals: Vec<[f32; 3]> = Vec::new();
            let mut uvs: Vec<[f32; 2]> = Vec::new();
            let mut group_indices: Vec<Vec<u32>> = (0..num_groups).map(|_| Vec::new()).collect();
            let mut bmin = [f32::INFINITY; 3];
            let mut bmax = [f32::NEG_INFINITY; 3];

            for (fi, f) in mesh.faces.iter().enumerate() {
                let raw_n = mesh.face_normal(fi);
                let gid = if has_mats { (f.mat_id as usize).min(num_groups - 1) } else { 0 };
                let has_uvs = f.uvs.len() == f.verts.len();
                let cn = &corner_normals[fi];
                for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
                    for ci in [ca, cb, cc] {
                        let vi = f.verts[ci];
                        let v = mesh.verts[vi];
                        let p = conv_pos(v);
                        let n = conv_dir(cn[ci]);
                        let uv = if has_uvs { f.uvs[ci] } else { triplanar_uv(v * scale, raw_n) };
                        for k in 0..3 {
                            bmin[k] = bmin[k].min(p[k]);
                            bmax[k] = bmax[k].max(p[k]);
                        }
                        let id = positions.len() as u32;
                        positions.push(p);
                        normals.push(n);
                        uvs.push(uv);
                        group_indices[gid].push(id);
                    }
                }
            }
            if positions.is_empty() {
                continue;
            }

            while bin.len() % 4 != 0 { bin.push(0); }
            let pos_off = bin.len();
            for p in &positions { for c in p { bin.extend_from_slice(&c.to_le_bytes()); } }
            let pos_bv = bviews.len();
            bviews.push(serde_json::json!({"buffer":0,"byteOffset":pos_off,"byteLength":positions.len()*12,"target":34962}));
            let pos_acc = accessors.len();
            accessors.push(serde_json::json!({"bufferView":pos_bv,"componentType":5126,"count":positions.len(),"type":"VEC3","min":bmin,"max":bmax}));

            let nrm_off = bin.len();
            for n in &normals { for c in n { bin.extend_from_slice(&c.to_le_bytes()); } }
            let nrm_bv = bviews.len();
            bviews.push(serde_json::json!({"buffer":0,"byteOffset":nrm_off,"byteLength":normals.len()*12,"target":34962}));
            let nrm_acc = accessors.len();
            accessors.push(serde_json::json!({"bufferView":nrm_bv,"componentType":5126,"count":normals.len(),"type":"VEC3"}));

            let uv_off = bin.len();
            for uv in &uvs { for c in uv { bin.extend_from_slice(&c.to_le_bytes()); } }
            let uv_bv = bviews.len();
            bviews.push(serde_json::json!({"buffer":0,"byteOffset":uv_off,"byteLength":uvs.len()*8,"target":34962}));
            let uv_acc = accessors.len();
            accessors.push(serde_json::json!({"bufferView":uv_bv,"componentType":5126,"count":uvs.len(),"type":"VEC2"}));

            let mut prims: Vec<serde_json::Value> = Vec::new();
            for (gid, idxs) in group_indices.iter().enumerate() {
                if idxs.is_empty() { continue; }
                let ioff = bin.len();
                for &ix in idxs { bin.extend_from_slice(&ix.to_le_bytes()); }
                let ibv = bviews.len();
                bviews.push(serde_json::json!({"buffer":0,"byteOffset":ioff,"byteLength":idxs.len()*4,"target":34963}));
                let iacc = accessors.len();
                accessors.push(serde_json::json!({"bufferView":ibv,"componentType":5125,"count":idxs.len(),"type":"SCALAR"}));

                let mut prim = serde_json::json!({
                    "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc},
                    "indices": iacc
                });
                if has_mats {
                    let mslot = mat_reg.register(&mesh.materials[gid]);
                    prim["material"] = serde_json::json!(mslot);
                }
                prims.push(prim);
            }
            let mid = gltf_meshes.len();
            gltf_meshes.push(serde_json::json!({"name": node_name, "primitives": prims}));
            mesh_ptr_map.insert(ptr, mid);
            mid
        };

        let mut node_obj = serde_json::json!({"name": node_name, "mesh": mesh_idx});
        if trans[0].abs() > 1e-9 || trans[1].abs() > 1e-9 || trans[2].abs() > 1e-9 {
            let tv = conv_pos(Vec3::new(trans[0], trans[1], trans[2]));
            node_obj["translation"] = serde_json::json!(tv);
        }
        gltf_nodes.push(node_obj);
    }

    if gltf_nodes.is_empty() {
        return Err("scene had no non-empty meshes to export".into());
    }
    while bin.len() % 4 != 0 { bin.push(0); }

    let gltf_materials: Vec<serde_json::Value> = mat_reg
        .entries
        .iter()
        .map(|(name, col, metallic, roughness)| {
            serde_json::json!({
                "name": name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": col,
                    "metallicFactor": metallic,
                    "roughnessFactor": roughness
                }
            })
        })
        .collect();

    let node_indices: Vec<usize> = (0..gltf_nodes.len()).collect();
    let mut root = serde_json::json!({
        "asset": {
            "version": "2.0",
            "generator": "forma-core 0.4",
            "extras": {"forma_yup": yup, "forma_source_unit": unit.as_str()}
        },
        "scene": 0,
        "scenes": [{"nodes": node_indices}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "accessors": accessors,
        "bufferViews": bviews,
        "buffers": [{"byteLength": bin.len()}]
    });
    if !gltf_materials.is_empty() {
        root["materials"] = serde_json::json!(gltf_materials);
    }

    let mut json_bytes = root.to_string().into_bytes();
    while json_bytes.len() % 4 != 0 { json_bytes.push(b' '); }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x46546C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    Ok((out, mat_reg.warnings))
}

/// Export a multi-object named scene graph to binary glTF 2.0 (`.glb`) with true mesh instancing,
/// scaling vertex positions and node translations from `unit` into meters per glTF 2.0 convention.
pub fn write_scene_glb_bytes_with_unit(
    nodes: &[(&str, &std::sync::Arc<PolyMesh>, [f64; 3])],
    yup: bool,
    unit: LengthUnit,
) -> Result<Vec<u8>, String> {
    write_scene_glb_bytes_with_warnings(nodes, yup, unit).map(|(bytes, _)| bytes)
}

/// Export a multi-object named scene graph to binary glTF 2.0 (`.glb`) (assumes meter model coordinates).
pub fn write_scene_glb_bytes(
    nodes: &[(&str, &std::sync::Arc<PolyMesh>, [f64; 3])],
    yup: bool,
) -> Result<Vec<u8>, String> {
    write_scene_glb_bytes_with_unit(nodes, yup, LengthUnit::M)
}

/// Export a PolyMesh to binary glTF 2.0 (.glb), scaling vertex positions from `unit` to meters.
pub fn write_glb_with_unit(mesh: &PolyMesh, path: &Path, yup: bool, unit: LengthUnit) -> Result<(), String> {
    let bytes = write_glb_bytes_with_unit(mesh, yup, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Export a PolyMesh to binary glTF 2.0 (.glb) with flat/smooth normals,
/// automatic triplanar or unwrapped `TEXCOORD_0` UVs, and optional per-face PBR `materials`.
/// Note: `yup = true` emits glTF 2.0 spec-compliant Y-up coordinates (`(x,y,z) -> (x,z,-y)`).
pub fn write_glb(mesh: &PolyMesh, path: &Path, yup: bool) -> Result<(), String> {
    write_glb_with_unit(mesh, path, yup, LengthUnit::M)
}

pub fn write_obj_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(mesh.verts.len() * 32 + mesh.faces.len() * 20);
    writeln!(out, "# Exported by forma-core 0.4").map_err(|e| e.to_string())?;
    for v in &mesh.verts {
        writeln!(out, "v {:.6} {:.6} {:.6}", v.x, v.y, v.z).map_err(|e| e.to_string())?;
    }
    for face in &mesh.faces {
        write!(out, "f").map_err(|e| e.to_string())?;
        for &vi in &face.verts {
            write!(out, " {}", vi + 1).map_err(|e| e.to_string())?;
        }
        writeln!(out).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

pub fn write_obj(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let bytes = write_obj_bytes(mesh)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

pub fn write_stl_binary_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    let mut tris: Vec<([f32; 3], [f32; 3], [f32; 3], [f32; 3])> = Vec::new();
    for fi in 0..mesh.faces.len() {
        let n = mesh.face_normal(fi).to_f32_array();
        for [a, b, c] in mesh.triangulate_face(fi) {
            tris.push((
                n,
                mesh.verts[a].to_f32_array(),
                mesh.verts[b].to_f32_array(),
                mesh.verts[c].to_f32_array(),
            ));
        }
    }
    let mut out = Vec::with_capacity(84 + tris.len() * 50);
    let mut header = [0u8; 80];
    let msg = b"forma-core 0.4 binary STL";
    header[..msg.len()].copy_from_slice(msg);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for (n, a, b, c) in tris {
        for v in [n, a, b, c] {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    Ok(out)
}

pub fn write_stl_binary(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let bytes = write_stl_binary_bytes(mesh)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Export a PolyMesh to 3MF bytes (3D Manufacturing Format: pure-Rust OPC ZIP + XML, zero crates)
/// with explicit `<model unit="...">` matching vertex coordinates.
pub fn write_3mf_bytes_with_unit(mesh: &PolyMesh, unit: LengthUnit) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot export empty mesh to 3MF".into());
    }
    let content_types = concat!(
        r#"<?xml version="1.0" encoding="UTF-8"?>"#,
        r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">"#,
        r#"<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>"#,
        r#"<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>"#,
        r#"</Types>"#
    );
    let rels = concat!(
        r#"<?xml version="1.0" encoding="UTF-8"?>"#,
        r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">"#,
        r#"<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>"#,
        r#"</Relationships>"#
    );
    let mut model = String::with_capacity(mesh.verts.len() * 48 + mesh.faces.len() * 40 + 512);
    model.push_str(&format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><model unit="{}" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources><object id="1" type="model"><mesh><vertices>"#,
        unit.threemf_unit()
    ));
    for v in &mesh.verts {
        model.push_str(&format!(r#"<vertex x="{:.6}" y="{:.6}" z="{:.6}"/>"#, v.x, v.y, v.z));
    }
    model.push_str("</vertices><triangles>");
    for fi in 0..mesh.faces.len() {
        for [a, b, c] in mesh.triangulate_face(fi) {
            model.push_str(&format!(r#"<triangle v1="{a}" v2="{b}" v3="{c}"/>"#));
        }
    }
    model.push_str(
        r#"</triangles></mesh></object></resources><build><item objectid="1"/></build></model>"#,
    );

    let files: [(&str, &[u8]); 3] = [
        ("[Content_Types].xml", content_types.as_bytes()),
        ("_rels/.rels", rels.as_bytes()),
        ("3D/3dmodel.model", model.as_bytes()),
    ];

    let mut zip = Vec::with_capacity(model.len() + 1024);
    let mut central = Vec::with_capacity(256);
    for (name, data) in &files {
        let off = zip.len() as u32;
        let crc = zip_crc32(data);
        let len = data.len() as u32;
        let nb = name.as_bytes();
        // Local file header (stored, method=0)
        zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&len.to_le_bytes());
        zip.extend_from_slice(&len.to_le_bytes());
        zip.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(nb);
        zip.extend_from_slice(data);

        // Central directory header
        central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&off.to_le_bytes());
        central.extend_from_slice(nb);
    }
    let cd_off = zip.len() as u32;
    let cd_len = central.len() as u32;
    zip.extend_from_slice(&central);
    // End of central directory
    zip.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
    zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
    zip.extend_from_slice(&cd_len.to_le_bytes());
    zip.extend_from_slice(&cd_off.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    Ok(zip)
}

/// Export a PolyMesh to 3MF bytes defaulting to millimeters.
pub fn write_3mf_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    write_3mf_bytes_with_unit(mesh, LengthUnit::Mm)
}

/// Export a PolyMesh to 3MF (3D Manufacturing Format: pure-Rust OPC ZIP + XML, zero crates)
/// with an explicit length unit.
pub fn write_3mf_with_unit(mesh: &PolyMesh, path: &Path, unit: LengthUnit) -> Result<(), String> {
    let zip = write_3mf_bytes_with_unit(mesh, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&zip).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Export a PolyMesh to 3MF defaulting to millimeters.
pub fn write_3mf(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    write_3mf_with_unit(mesh, path, LengthUnit::Mm)
}

fn zip_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn step_length_unit_section(unit: LengthUnit) -> &'static str {
    match unit {
        LengthUnit::Mm => "#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n",
        LengthUnit::Cm => "#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.CENTI.,.METRE.));\n",
        LengthUnit::M => "#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));\n",
        LengthUnit::In => {
            "#14=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n\
             #15=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#14);\n\
             #16=DIMENSIONAL_EXPONENTS(1.0,0.0,0.0,0.0,0.0,0.0,0.0);\n\
             #9=(CONVERSION_BASED_UNIT('INCH',#15)LENGTH_UNIT()NAMED_UNIT(#16));\n"
        }
    }
}

/// Export a PolyMesh to faceted ISO 10303-21 STEP (AP214) bytes (watertight planar-face solid;
/// no analytic cylindrical/NURBS surfaces) with an explicit STEP length unit matching coordinates.
pub fn write_step_bytes_with_unit(mesh: &PolyMesh, unit: LengthUnit) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot export empty mesh to STEP".into());
    }
    let mut s = String::with_capacity(mesh.verts.len() * 120 + mesh.faces.len() * 480 + 2048);
    s.push_str(
        "ISO-10303-21;\n\
         HEADER;\n\
         FILE_DESCRIPTION(('Forma Pure-Rust Faceted Manifold Solid (Planar Faces)'),'2;1');\n\
         FILE_NAME('forma_part.step','2026-12-03T00:00:00',('forma'),('forma-core 0.4'),'forma-core','forma','');\n\
         FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n\
         ENDSEC;\n\
         DATA;\n\
         #1=APPLICATION_CONTEXT('automotive design');\n\
         #2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);\n\
         #3=PRODUCT_CONTEXT('',#1,'mechanical');\n\
         #4=PRODUCT('forma_part','forma_part','',(#3));\n\
         #5=PRODUCT_DEFINITION_FORMATION('','',#4);\n\
         #6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');\n\
         #7=PRODUCT_DEFINITION('design','',#5,#6);\n\
         #8=PRODUCT_DEFINITION_SHAPE('','',#7);\n",
    );
    s.push_str(step_length_unit_section(unit));
    s.push_str(
        "#10=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));\n\
         #11=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());\n\
         #12=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-06),#9,'distance_accuracy_value','');\n\
         #13=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12))GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11))REPRESENTATION_CONTEXT('Context3D','3D Context'));\n",
    );

    let mut next_id = 20usize;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };

    // 1. Vertices -> CARTESIAN_POINT + VERTEX_POINT
    let mut vp_ids = Vec::with_capacity(mesh.verts.len());
    let mut cp_ids = Vec::with_capacity(mesh.verts.len());
    for v in &mesh.verts {
        let cpid = alloc();
        let vpid = alloc();
        s.push_str(&format!("#{cpid}=CARTESIAN_POINT('',({:.8},{:.8},{:.8}));\n", v.x, v.y, v.z));
        s.push_str(&format!("#{vpid}=VERTEX_POINT('',#{cpid});\n"));
        cp_ids.push(cpid);
        vp_ids.push(vpid);
    }

    // 2. Deduplicated undirected edges -> LINE + EDGE_CURVE (oriented min_v -> max_v)
    let mut edge_map: std::collections::BTreeMap<(usize, usize), usize> = std::collections::BTreeMap::new();
    for f in &mesh.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            if !edge_map.contains_key(&key) {
                let d = (mesh.verts[key.1] - mesh.verts[key.0]).normalized();
                let dir_id = alloc();
                let vec_id = alloc();
                let line_id = alloc();
                let ec_id = alloc();
                s.push_str(&format!("#{dir_id}=DIRECTION('',({:.8},{:.8},{:.8}));\n", d.x, d.y, d.z));
                s.push_str(&format!("#{vec_id}=VECTOR('',#{dir_id},1.0);\n"));
                s.push_str(&format!("#{line_id}=LINE('',#{},#{vec_id});\n", cp_ids[key.0]));
                s.push_str(&format!(
                    "#{ec_id}=EDGE_CURVE('',#{},#{},#{line_id},.T.);\n",
                    vp_ids[key.0], vp_ids[key.1]
                ));
                edge_map.insert(key, ec_id);
            }
        }
    }

    // 3. Faces -> PLANE + EDGE_LOOP + FACE_OUTER_BOUND + ADVANCED_FACE
    let mut face_ids = Vec::with_capacity(mesh.faces.len());
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        if n < 3 {
            continue;
        }
        let fnrm = mesh.face_normal(fi);
        if fnrm.len_sq() < 0.5 {
            continue;
        }
        let ref_dir = (mesh.verts[f.verts[1]] - mesh.verts[f.verts[0]]).normalized();
        let mut oe_ids = Vec::with_capacity(n);
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u == v {
                continue;
            }
            let (key, same_sense) = if u < v { ((u, v), ".T.") } else { ((v, u), ".F.") };
            let ec_id = edge_map[&key];
            let oe_id = alloc();
            s.push_str(&format!("#{oe_id}=ORIENTED_EDGE('',*,*,#{ec_id},{same_sense});\n"));
            oe_ids.push(oe_id);
        }
        if oe_ids.len() < 3 {
            continue;
        }
        let el_id = alloc();
        let oe_list: Vec<String> = oe_ids.iter().map(|id| format!("#{id}")).collect();
        s.push_str(&format!("#{el_id}=EDGE_LOOP('',({}));\n", oe_list.join(",")));
        let fb_id = alloc();
        s.push_str(&format!("#{fb_id}=FACE_OUTER_BOUND('',#{el_id},.T.);\n"));
        let n_dir = alloc();
        let r_dir = alloc();
        let ax_id = alloc();
        let pl_id = alloc();
        let af_id = alloc();
        s.push_str(&format!("#{n_dir}=DIRECTION('',({:.8},{:.8},{:.8}));\n", fnrm.x, fnrm.y, fnrm.z));
        s.push_str(&format!("#{r_dir}=DIRECTION('',({:.8},{:.8},{:.8}));\n", ref_dir.x, ref_dir.y, ref_dir.z));
        s.push_str(&format!("#{ax_id}=AXIS2_PLACEMENT_3D('',#{},#{n_dir},#{r_dir});\n", cp_ids[f.verts[0]]));
        s.push_str(&format!("#{pl_id}=PLANE('',#{ax_id});\n"));
        s.push_str(&format!("#{af_id}=ADVANCED_FACE('',(#{fb_id}),#{pl_id},.T.);\n"));
        face_ids.push(af_id);
    }

    let sh_id = alloc();
    let msb_id = alloc();
    let rep_id = alloc();
    let sdr_id = alloc();
    let f_list: Vec<String> = face_ids.iter().map(|id| format!("#{id}")).collect();
    s.push_str(&format!("#{sh_id}=CLOSED_SHELL('',({}));\n", f_list.join(",")));
    s.push_str(&format!("#{msb_id}=MANIFOLD_SOLID_BREP('forma_solid',#{sh_id});\n"));
    s.push_str(&format!("#{rep_id}=ADVANCED_BREP_SHAPE_REPRESENTATION('forma_part',(#{msb_id}),#13);\n"));
    s.push_str(&format!("#{sdr_id}=SHAPE_DEFINITION_REPRESENTATION(#8,#{rep_id});\n"));
    s.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
    Ok(s.into_bytes())
}

/// Export a PolyMesh to faceted ISO 10303-21 STEP (AP214) bytes defaulting to millimeters.
pub fn write_step_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    write_step_bytes_with_unit(mesh, LengthUnit::Mm)
}

/// Export a PolyMesh to faceted ISO 10303-21 STEP (AP214) planar-face manifold solid (`.step` / `.stp`)
/// with an explicit length unit.
pub fn write_step_with_unit(mesh: &PolyMesh, path: &Path, unit: LengthUnit) -> Result<(), String> {
    let bytes = write_step_bytes_with_unit(mesh, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Export a PolyMesh to faceted ISO 10303-21 STEP (AP214) planar-face manifold solid (`.step` / `.stp`)
/// defaulting to millimeters.
pub fn write_step(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    write_step_with_unit(mesh, path, LengthUnit::Mm)
}

/// Export by extension string (`glb`, `obj`, `stl`, `3mf`, `step`, `stp`) into memory bytes
/// with an explicit model `LengthUnit`.
pub fn export_mesh_bytes_with_unit(mesh: &PolyMesh, ext: &str, unit: LengthUnit) -> Result<Vec<u8>, String> {
    match ext.trim_start_matches('.').to_lowercase().as_str() {
        "glb" => write_glb_bytes_with_unit(mesh, true, unit),
        "obj" => write_obj_bytes(mesh),
        "stl" => write_stl_binary_bytes(mesh),
        "3mf" => write_3mf_bytes_with_unit(mesh, unit),
        "step" | "stp" => write_step_bytes_with_unit(mesh, unit),
        other => Err(format!(
            "unsupported export extension '.{other}' (supported: .glb, .obj, .stl, .3mf, .step)"
        )),
    }
}

/// Export by extension string (`glb`, `obj`, `stl`, `3mf`, `step`, `stp`) into memory bytes.
pub fn export_mesh_bytes(mesh: &PolyMesh, ext: &str) -> Result<Vec<u8>, String> {
    match ext.trim_start_matches('.').to_lowercase().as_str() {
        "glb" => write_glb_bytes(mesh, true),
        "obj" => write_obj_bytes(mesh),
        "stl" => write_stl_binary_bytes(mesh),
        "3mf" => write_3mf_bytes(mesh),
        "step" | "stp" => write_step_bytes(mesh),
        other => Err(format!(
            "unsupported export extension '.{other}' (supported: .glb, .obj, .stl, .3mf, .step)"
        )),
    }
}

/// Export by extension (`.glb`, `.obj`, `.stl`, `.3mf`, `.step`, `.stp`) with an explicit model `LengthUnit`.
pub fn export_mesh_with_unit(mesh: &PolyMesh, path: &Path, unit: LengthUnit) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" => write_glb_with_unit(mesh, path, true, unit),
        "obj" => write_obj(mesh, path),
        "stl" => write_stl_binary(mesh, path),
        "3mf" => write_3mf_with_unit(mesh, path, unit),
        "step" | "stp" => write_step_with_unit(mesh, path, unit),
        _ => Err(format!("unsupported export extension '.{ext}' (supported: .glb, .obj, .stl, .3mf, .step)")),
    }
}

/// Export by extension (.glb, .obj, .stl, .3mf, .step, .stp).
pub fn export_mesh(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" => write_glb(mesh, path, true),
        "obj" => write_obj(mesh, path),
        "stl" => write_stl_binary(mesh, path),
        "3mf" => write_3mf(mesh, path),
        "step" | "stp" => write_step(mesh, path),
        _ => Err(format!("unsupported export extension '.{ext}' (supported: .glb, .obj, .stl, .3mf, .step)")),
    }
}

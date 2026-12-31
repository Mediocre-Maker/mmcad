//! Fast native exporters: Binary glTF 2.0 (.glb), faceted ISO 10303-21 STEP (.step),
//! 3D Manufacturing Format (.3mf), Wavefront (.obj), Binary (.stl), and optional Blender bridge.

use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use serde::{Deserialize, Serialize};
use std::fmt::{self, Write as _};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

#[cold]
#[inline(never)]
fn err_non_finite_f32(label: &str, val: f64) -> String {
    format!("GLB export rejected non-finite f32 {label} ({val})")
}

#[inline]
fn check_f32(val: f64, label: &'static str) -> Result<f32, String> {
    if !val.is_finite() {
        return Err(err_non_finite_f32(label, val));
    }
    let f = crate::det_math::canon_f32(val as f32);
    if !f.is_finite() {
        return Err(err_non_finite_f32(label, val));
    }
    Ok(f)
}

fn write_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_extra_val(v: &crate::mesh::ExtraVal, out: &mut String) -> Result<(), String> {
    match v {
        crate::mesh::ExtraVal::Null => out.push_str("null"),
        crate::mesh::ExtraVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        crate::mesh::ExtraVal::Num(n) => {
            check_f32(*n, "extras")?;
            let c = crate::det_math::canon_f64(*n);
            if c.fract() == 0.0 && c.abs() <= 9_007_199_254_740_992.0 {
                let _ = write!(out, "{}", c as i64);
            } else {
                let _ = write!(out, "{c}");
            }
        }
        crate::mesh::ExtraVal::Str(s) => write_json_str(s, out),
        crate::mesh::ExtraVal::Arr(arr) => {
            out.push('[');
            for (i, it) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_extra_val(it, out)?;
            }
            out.push(']');
        }
    }
    Ok(())
}

fn encode_extras_json(map: &crate::mesh::ExtrasMap) -> Result<String, String> {
    if map.is_empty() {
        return Ok(String::new());
    }
    let mut out = String::with_capacity(map.len() * 24 + 2);
    out.push('{');
    for (i, (k, v)) in map.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_json_str(k, &mut out);
        out.push(':');
        write_extra_val(v, &mut out)?;
    }
    out.push('}');
    Ok(out)
}

/// Convert one sRGB channel in `[0, 1]` to linear light using IEC 61966-2-1.
#[inline]
pub fn srgb_to_linear_f32(c: f32) -> f32 {
    let x = (c as f64).clamp(0.0, 1.0);
    let lin = if x <= 0.04045 {
        x / 12.92
    } else {
        crate::det_math::powf((x + 0.055) / 1.055, 2.4)
    };
    crate::det_math::canon_f32(lin.clamp(0.0, 1.0) as f32)
}

/// Convert one linear light channel in `[0, 1]` to sRGB using IEC 61966-2-1.
#[inline]
pub fn linear_to_srgb_f32(l: f32) -> f32 {
    let x = (l as f64).clamp(0.0, 1.0);
    let srgb = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * crate::det_math::powf(x, 1.0 / 2.4) - 0.055
    };
    crate::det_math::canon_f32(srgb.clamp(0.0, 1.0) as f32)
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

struct GltfMatEntry {
    orig_name: String,
    name: String,
    col: [f32; 4],
    metallic: f32,
    roughness: f32,
    tex_idx: Option<usize>,
    extras_json: String,
    bits: [u32; 6],
}

#[derive(Default)]
struct GltfMaterialRegistry {
    entries: Vec<GltfMatEntry>,
    warnings: Vec<String>,
    images: Vec<(usize, &'static str)>,
    textures: Vec<(usize, usize)>,
}

impl GltfMaterialRegistry {
    fn unique_name(&mut self, base: &str) -> String {
        if !self.entries.iter().any(|e| e.name == base) {
            base.to_string()
        } else {
            let mut k = 2usize;
            let disambiguated = loop {
                let cand = format!("{base}_{k}");
                if !self.entries.iter().any(|e| e.name == cand) {
                    break cand;
                }
                k += 1;
            };
            self.warnings.push(format!(
                "material '{base}' reused with different parameters; disambiguated as '{disambiguated}'"
            ));
            disambiguated
        }
    }

    fn alloc_texture(&mut self, bv_idx: usize) -> usize {
        let img_idx = self.images.len();
        self.images.push((bv_idx, "image/png"));
        let tex_idx = self.textures.len();
        self.textures.push((0, img_idx));
        tex_idx
    }

    fn register_internal(
        &mut self,
        name: &str,
        lin: [f32; 4],
        metallic: f32,
        roughness: f32,
        tex_idx: Option<usize>,
        extras: &crate::mesh::ExtrasMap,
    ) -> Result<usize, String> {
        for &v in &lin {
            check_f32(v as f64, "material.color")?;
        }
        let metallic = check_f32(metallic as f64, "material.metallic")?.clamp(0.0, 1.0);
        let roughness = check_f32(roughness as f64, "material.roughness")?.clamp(0.0, 1.0);
        let extras_json = encode_extras_json(extras)?;
        let fbits = |v: f32| if v == 0.0 { 0u32 } else { crate::det_math::canon_f32(v).to_bits() };
        let bits = [
            fbits(lin[0]),
            fbits(lin[1]),
            fbits(lin[2]),
            fbits(lin[3]),
            fbits(metallic),
            fbits(roughness),
        ];
        if let Some(slot) = self
            .entries
            .iter()
            .position(|e| {
                e.orig_name == name
                    && e.tex_idx == tex_idx
                    && e.bits == bits
                    && e.extras_json == extras_json
            })
        {
            return Ok(slot);
        }
        let emit_name = self.unique_name(name);
        let slot = self.entries.len();
        self.entries.push(GltfMatEntry {
            orig_name: name.to_string(),
            name: emit_name,
            col: lin,
            metallic,
            roughness,
            tex_idx,
            extras_json,
            bits,
        });
        Ok(slot)
    }

    fn register(&mut self, mat: &Material) -> Result<usize, String> {
        for &v in &mat.color {
            check_f32(v as f64, "material.color")?;
        }
        let lin = srgb_rgba_to_linear(mat.color);
        self.register_internal(&mat.name, lin, mat.metallic, mat.roughness, None, &mat.extras)
    }

    fn register_with_texture(&mut self, mat: &Material, tex_idx: usize) -> Result<usize, String> {
        self.register_internal(
            &mat.name,
            [1.0, 1.0, 1.0, 1.0],
            mat.metallic,
            mat.roughness,
            Some(tex_idx),
            &mat.extras,
        )
    }

    fn register_with_texture_params(
        &mut self,
        name: &str,
        metallic: f32,
        roughness: f32,
        tex_idx: usize,
    ) -> Result<usize, String> {
        let empty = Vec::new();
        self.register_internal(name, [1.0, 1.0, 1.0, 1.0], metallic, roughness, Some(tex_idx), &empty)
    }
}

/// Inspect active referenced materials across an ordered sequence of scene meshes and return any
/// deterministic material-name collision warnings (matching glTF scene export disambiguation).
pub(crate) fn collect_scene_material_warnings<'a>(meshes: impl IntoIterator<Item = &'a PolyMesh>) -> Vec<String> {
    let mut reg = GltfMaterialRegistry::default();
    for mesh in meshes {
        if mesh.faces.is_empty() {
            continue;
        }
        let any_slots = mesh.faces.iter().any(|f| f.slot.is_some());
        if any_slots {
            let n_mats = mesh.materials.len();
            let mut slot_mats: std::collections::BTreeMap<(String, usize), Material> =
                std::collections::BTreeMap::new();
            for f in &mesh.faces {
                if f.verts.is_empty() {
                    continue;
                }
                let base_gid = if n_mats > 0 { (f.mat_id as usize).min(n_mats - 1) } else { 0 };
                let base_mat = if n_mats > 0 {
                    mesh.materials[base_gid].clone()
                } else {
                    Material::default()
                };
                let slot_name = f.slot.clone().unwrap_or_else(|| base_mat.name.clone());
                let key = (slot_name.clone(), base_gid);
                slot_mats.entry(key).or_insert_with(|| Material {
                    name: slot_name,
                    ..base_mat
                });
            }
            for mat in slot_mats.values() {
                let _ = reg.register(mat);
            }
            continue;
        }
        if mesh.materials.is_empty() {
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
                let _ = reg.register(mat);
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
        [crate::det_math::canon_f32(p.x as f32), crate::det_math::canon_f32(p.y as f32)]
    } else if ax >= ay {
        [crate::det_math::canon_f32(p.y as f32), crate::det_math::canon_f32(p.z as f32)]
    } else {
        [crate::det_math::canon_f32(p.x as f32), crate::det_math::canon_f32(p.z as f32)]
    }
}

struct GlbTables {
    bviews: String,
    bv_count: usize,
    accessors: String,
    acc_count: usize,
}

impl GlbTables {
    fn new() -> Self {
        Self {
            bviews: String::new(),
            bv_count: 0,
            accessors: String::new(),
            acc_count: 0,
        }
    }
}

#[inline]
fn push_comma(s: &mut String) {
    if !s.is_empty() {
        s.push(',');
    }
}

#[inline]
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    write_json_str(s, &mut out);
    out
}

#[inline(never)]
fn push_bv(t: &mut GlbTables, off: usize, len: usize, stride: usize, target: u32) -> usize {
    let id = t.bv_count;
    t.bv_count += 1;
    push_comma(&mut t.bviews);
    let _ = write!(t.bviews, "{{\"buffer\":0,\"byteOffset\":{off},\"byteLength\":{len}");
    if stride > 0 {
        let _ = write!(t.bviews, ",\"byteStride\":{stride}");
    }
    if target != 0 {
        let _ = write!(t.bviews, ",\"target\":{target}");
    }
    t.bviews.push('}');
    id
}

#[inline(never)]
fn push_acc(
    t: &mut GlbTables,
    bv: usize,
    ctype: u32,
    norm: bool,
    count: usize,
    kind: &str,
    minmax: Option<(&str, &str)>,
) -> usize {
    let id = t.acc_count;
    t.acc_count += 1;
    push_comma(&mut t.accessors);
    let _ = write!(t.accessors, "{{\"bufferView\":{bv},\"componentType\":{ctype}");
    if norm {
        t.accessors.push_str(",\"normalized\":true");
    }
    let _ = write!(t.accessors, ",\"count\":{count},\"type\":\"{kind}\"");
    if let Some((min_s, max_s)) = minmax {
        let _ = write!(t.accessors, ",\"min\":[{min_s}],\"max\":[{max_s}]");
    }
    t.accessors.push('}');
    id
}

struct EncodedGlbMesh {
    prims_json: String,
    bmin: [f64; 3],
    q_scale: f64,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn encode_glb_mesh_data(
    raw_mesh: &PolyMesh,
    yup: bool,
    unit: LengthUnit,
    quantize: bool,
    force_weld: bool,
    bin: &mut Vec<u8>,
    tables: &mut GlbTables,
    mat_reg: &mut GltfMaterialRegistry,
) -> Result<EncodedGlbMesh, String> {
    let baked_owned: Option<PolyMesh>;
    let mesh: &PolyMesh = if raw_mesh.baked_texture.is_some() {
        raw_mesh
    } else if raw_mesh.materials.iter().any(|m| m.shader.is_some()) {
        let mut cloned = raw_mesh.clone();
        crate::bake::bake_mesh_texture(&mut cloned, 512)?;
        baked_owned = Some(cloned);
        baked_owned.as_ref().unwrap()
    } else {
        raw_mesh
    };
    let baked_tex = mesh.baked_texture.as_ref();

    let scale = unit.to_meters();
    let pivot = raw_mesh.pivot.unwrap_or(Vec3::ZERO);
    for &pv in &pivot.to_array() {
        check_f32(pv * scale, "pivot")?;
    }
    let conv_pos_f64 = |p: Vec3| -> [f64; 3] {
        let sp = (p - pivot) * scale;
        if yup {
            [
                crate::det_math::canon_f64(sp.x),
                crate::det_math::canon_f64(sp.z),
                crate::det_math::canon_f64(-sp.y),
            ]
        } else {
            [
                crate::det_math::canon_f64(sp.x),
                crate::det_math::canon_f64(sp.y),
                crate::det_math::canon_f64(sp.z),
            ]
        }
    };
    let conv_dir_f64 = |n: Vec3| -> [f64; 3] {
        if yup {
            [
                crate::det_math::canon_f64(n.x),
                crate::det_math::canon_f64(n.z),
                crate::det_math::canon_f64(-n.y),
            ]
        } else {
            [
                crate::det_math::canon_f64(n.x),
                crate::det_math::canon_f64(n.y),
                crate::det_math::canon_f64(n.z),
            ]
        }
    };

    let has_mats = !mesh.materials.is_empty();
    let has_uvs2 = mesh.has_uvs2();
    let any_slots = mesh.faces.iter().any(|f| f.slot.is_some());
    let has_colors = mesh.has_vertex_colors();
    let custom_list: Vec<(&str, &crate::mesh::CustomAttr)> = mesh
        .custom_attrs
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    let n_custom = custom_list.len();
    let (group_mats, face_group_ids): (Option<Vec<Material>>, Vec<usize>) = if any_slots {
        let mut slot_map: std::collections::BTreeMap<(String, usize), Material> =
            std::collections::BTreeMap::new();
        for f in &mesh.faces {
            let base_gid = if has_mats { (f.mat_id as usize).min(mesh.materials.len() - 1) } else { 0 };
            let base_mat = if has_mats {
                mesh.materials[base_gid].clone()
            } else {
                Material::default()
            };
            let sname = f.slot.clone().unwrap_or_else(|| base_mat.name.clone());
            slot_map
                .entry((sname.clone(), base_gid))
                .or_insert_with(|| Material {
                    name: sname,
                    ..base_mat
                });
        }
        let mut key_to_gid: std::collections::BTreeMap<(String, usize), usize> =
            std::collections::BTreeMap::new();
        let mut gmats = Vec::with_capacity(slot_map.len());
        for (k, m) in slot_map {
            key_to_gid.insert(k, gmats.len());
            gmats.push(m);
        }
        let f_gids = mesh
            .faces
            .iter()
            .map(|f| {
                let base_gid = if has_mats { (f.mat_id as usize).min(mesh.materials.len() - 1) } else { 0 };
                let sname = f.slot.clone().unwrap_or_else(|| {
                    if has_mats {
                        mesh.materials[base_gid].name.clone()
                    } else {
                        "default".to_string()
                    }
                });
                key_to_gid[&(sname, base_gid)]
            })
            .collect();
        (Some(gmats), f_gids)
    } else {
        (None, Vec::new())
    };
    let emit_mats = group_mats.is_some() || has_mats;
    let num_groups = if let Some(ref gm) = group_mats {
        gm.len().max(1)
    } else if has_mats {
        mesh.materials.len()
    } else {
        1
    };
    let est_tris = mesh.faces.len() * 2;
    let corner_normals = mesh.compute_corner_normals();
    let mut positions: Vec<[f64; 3]> = Vec::with_capacity(est_tris * 3);
    let mut normals: Vec<[f64; 3]> = Vec::with_capacity(est_tris * 3);
    let mut uvs: Vec<[f64; 2]> = Vec::with_capacity(est_tris * 3);
    let mut uvs2: Vec<[f64; 2]> = if has_uvs2 {
        Vec::with_capacity(est_tris * 3)
    } else {
        Vec::new()
    };
    let mut colors: Vec<[f32; 4]> = if has_colors {
        Vec::with_capacity(est_tris * 3)
    } else {
        Vec::new()
    };
    let mut custom_bufs: Vec<Vec<[f32; 4]>> = custom_list
        .iter()
        .map(|_| Vec::with_capacity(est_tris * 3))
        .collect();
    let mut group_indices: Vec<Vec<u32>> = (0..num_groups).map(|_| Vec::new()).collect();
    if num_groups == 1 {
        group_indices[0].reserve(est_tris * 3);
    }

    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut uv_min = [f64::INFINITY; 2];
    let mut uv_max = [f64::NEG_INFINITY; 2];
    let mut uv2_min = [f64::INFINITY; 2];
    let mut uv2_max = [f64::NEG_INFINITY; 2];

    let use_weld = force_weld
        || has_uvs2
        || has_colors
        || n_custom > 0
        || mesh.has_custom_normals()
        || mesh.faces.iter().any(|f| !f.uvs.is_empty());
    let (mut vert_table, table_mask): (Vec<([u32; 8], u32)>, usize) = if use_weld {
        let total_corners: usize = mesh
            .faces
            .iter()
            .map(|f| f.verts.len().saturating_sub(2).saturating_mul(3))
            .sum();
        let cap = total_corners.saturating_mul(2).next_power_of_two().max(64);
        (vec![([0u32; 8], u32::MAX); cap], cap - 1)
    } else {
        (Vec::new(), 0)
    };
    let mut tmp_custom: Vec<[f32; 4]> = vec![[0.0; 4]; n_custom];

    for (fi, f) in mesh.faces.iter().enumerate() {
        let raw_n = mesh.face_normal(fi);
        let gid = if any_slots {
            face_group_ids[fi]
        } else if has_mats {
            (f.mat_id as usize).min(num_groups - 1)
        } else {
            0
        };
        let idxs = &mut group_indices[gid];
        let has_face_uvs = f.uvs.len() == f.verts.len();
        let has_face_uvs2 = f.uvs2.len() == f.verts.len();
        let has_face_cols = f.colors.len() == f.verts.len();
        let cn = &corner_normals[fi];

        for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
            for ci in [ca, cb, cc] {
                let vi = f.verts[ci];
                let v = mesh.verts[vi];
                if !v.is_finite() {
                    return Err(format!("GLB export rejected non-finite f32 POSITION at vert {vi}"));
                }
                let p = conv_pos_f64(v);
                for &pk in &p {
                    check_f32(pk, "POSITION")?;
                }
                if !cn[ci].is_finite() {
                    return Err(err_non_finite_f32("NORMAL", f64::NAN));
                }
                let n_raw = conv_dir_f64(cn[ci]);
                let n_len = (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2]).sqrt();
                let n = if n_len > 1e-15 && n_len.is_finite() {
                    [
                        crate::det_math::canon_f64(n_raw[0] / n_len),
                        crate::det_math::canon_f64(n_raw[1] / n_len),
                        crate::det_math::canon_f64(n_raw[2] / n_len),
                    ]
                } else {
                    [0.0, 1.0, 0.0]
                };
                for &nk in &n {
                    check_f32(nk, "NORMAL")?;
                }
                let uv_f32 = if has_face_uvs {
                    [
                        check_f32(f.uvs[ci][0] as f64, "TEXCOORD_0.u")?,
                        check_f32(f.uvs[ci][1] as f64, "TEXCOORD_0.v")?,
                    ]
                } else {
                    let t_uv = triplanar_uv(v * scale, raw_n);
                    [
                        check_f32(t_uv[0] as f64, "TEXCOORD_0.u")?,
                        check_f32(t_uv[1] as f64, "TEXCOORD_0.v")?,
                    ]
                };
                let uv = [uv_f32[0] as f64, uv_f32[1] as f64];
                let uv2_f32 = if has_uvs2 && has_face_uvs2 {
                    [
                        check_f32(f.uvs2[ci][0] as f64, "TEXCOORD_1.u")?,
                        check_f32(f.uvs2[ci][1] as f64, "TEXCOORD_1.v")?,
                    ]
                } else {
                    [0.0, 0.0]
                };
                let uv2 = [uv2_f32[0] as f64, uv2_f32[1] as f64];
                let col_f32 = if has_colors {
                    if has_face_cols {
                        let rc = f.colors[ci];
                        [
                            check_f32(rc[0] as f64, "COLOR_0.r")?,
                            check_f32(rc[1] as f64, "COLOR_0.g")?,
                            check_f32(rc[2] as f64, "COLOR_0.b")?,
                            check_f32(rc[3] as f64, "COLOR_0.a")?,
                        ]
                    } else {
                        [1.0, 1.0, 1.0, 1.0]
                    }
                } else {
                    [1.0, 1.0, 1.0, 1.0]
                };
                for (ai, &(_aname, attr)) in custom_list.iter().enumerate() {
                    let raw_val = if fi < attr.corners.len() && ci < attr.corners[fi].len() {
                        attr.corners[fi][ci]
                    } else if attr.kind == crate::mesh::CustomAttrKind::Normal3 {
                        [0.0, 0.0, 1.0, 0.0]
                    } else {
                        [0.0, 0.0, 0.0, 0.0]
                    };
                    let n_comps = if attr.kind == crate::mesh::CustomAttrKind::Vec4 { 4 } else { 3 };
                    for &rv in &raw_val[..n_comps] {
                        check_f32(rv as f64, "custom_attr")?;
                    }
                    tmp_custom[ai] = if attr.kind == crate::mesh::CustomAttrKind::Normal3 {
                        let d_rot = conv_dir_f64(Vec3::new(
                            raw_val[0] as f64,
                            raw_val[1] as f64,
                            raw_val[2] as f64,
                        ));
                        let dl = (d_rot[0] * d_rot[0] + d_rot[1] * d_rot[1] + d_rot[2] * d_rot[2]).sqrt();
                        if dl > 1e-15 && dl.is_finite() {
                            [
                                check_f32(d_rot[0] / dl, "custom_attr")?,
                                check_f32(d_rot[1] / dl, "custom_attr")?,
                                check_f32(d_rot[2] / dl, "custom_attr")?,
                                0.0,
                            ]
                        } else {
                            [0.0, 1.0, 0.0, 0.0]
                        }
                    } else {
                        crate::mesh::canon_attr4(attr.kind, raw_val)
                    };
                }
                for k in 0..3 {
                    bmin[k] = bmin[k].min(p[k]);
                    bmax[k] = bmax[k].max(p[k]);
                }
                for k in 0..2 {
                    uv_min[k] = uv_min[k].min(uv[k]);
                    uv_max[k] = uv_max[k].max(uv[k]);
                }
                if has_uvs2 {
                    for k in 0..2 {
                        uv2_min[k] = uv2_min[k].min(uv2[k]);
                        uv2_max[k] = uv2_max[k].max(uv2[k]);
                    }
                }
                if use_weld {
                    let pf = [
                        crate::det_math::canon_f32(p[0] as f32),
                        crate::det_math::canon_f32(p[1] as f32),
                        crate::det_math::canon_f32(p[2] as f32),
                    ];
                    let nf = [
                        crate::det_math::canon_f32(n[0] as f32),
                        crate::det_math::canon_f32(n[1] as f32),
                        crate::det_math::canon_f32(n[2] as f32),
                    ];
                    let k8 = [
                        pf[0].to_bits(),
                        pf[1].to_bits(),
                        pf[2].to_bits(),
                        nf[0].to_bits(),
                        nf[1].to_bits(),
                        nf[2].to_bits(),
                        uv_f32[0].to_bits(),
                        uv_f32[1].to_bits(),
                    ];
                    let mut h = 0x9e37_79b9_7f4a_7c15u64;
                    for &w in &k8 {
                        h = (h ^ (w as u64)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    }
                    if has_uvs2 {
                        h = (h ^ (uv2_f32[0].to_bits() as u64)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        h = (h ^ (uv2_f32[1].to_bits() as u64)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    }
                    if has_colors {
                        for &c in &col_f32 {
                            h = (h ^ (c.to_bits() as u64)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        }
                    }
                    for tv in &tmp_custom {
                        for &c in tv {
                            h = (h ^ (c.to_bits() as u64)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        }
                    }
                    h ^= h >> 31;
                    let mut slot = (h as usize) & table_mask;
                    let idx = loop {
                        let cur = vert_table[slot].1;
                        if cur == u32::MAX {
                            let id = positions.len() as u32;
                            positions.push(p);
                            normals.push(n);
                            uvs.push(uv);
                            if has_uvs2 {
                                uvs2.push(uv2);
                            }
                            if has_colors {
                                colors.push(col_f32);
                            }
                            for (ai, tv) in tmp_custom.iter().enumerate() {
                                custom_bufs[ai].push(*tv);
                            }
                            vert_table[slot] = (k8, id);
                            break id;
                        }
                        if vert_table[slot].0 == k8 {
                            let ci_existing = cur as usize;
                            let uv2_ok = !has_uvs2
                                || ((uvs2[ci_existing][0] as f32).to_bits() == uv2_f32[0].to_bits()
                                    && (uvs2[ci_existing][1] as f32).to_bits() == uv2_f32[1].to_bits());
                            let col_ok = uv2_ok
                                && (!has_colors
                                    || (0..4).all(|k| colors[ci_existing][k].to_bits() == col_f32[k].to_bits()));
                            let custom_ok = col_ok
                                && (0..n_custom).all(|ai| {
                                    (0..4).all(|k| {
                                        custom_bufs[ai][ci_existing][k].to_bits() == tmp_custom[ai][k].to_bits()
                                    })
                                });
                            if custom_ok {
                                break cur;
                            }
                        }
                        slot = (slot + 1) & table_mask;
                    };
                    idxs.push(idx);
                } else {
                    let id = positions.len() as u32;
                    positions.push(p);
                    normals.push(n);
                    uvs.push(uv);
                    if has_uvs2 {
                        uvs2.push(uv2);
                    }
                    if has_colors {
                        colors.push(col_f32);
                    }
                    for (ai, tv) in tmp_custom.iter().enumerate() {
                        custom_bufs[ai].push(*tv);
                    }
                    idxs.push(id);
                }
            }
        }
    }

    if positions.is_empty() {
        return Err("cannot export empty mesh to GLB".into());
    }

    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let (pos_acc, nrm_acc, uv_acc, q_scale) = if quantize {
        let max_ext = (bmax[0] - bmin[0])
            .max(bmax[1] - bmin[1])
            .max(bmax[2] - bmin[2]);
        let q_scale = if max_ext > 1e-12 {
            max_ext / 65535.0
        } else {
            1.0
        };
        check_f32(q_scale, "quantized POSITION scale")?;
        for k in 0..3 {
            check_f32(bmin[k], "quantized POSITION bmin")?;
            check_f32(bmax[k], "quantized POSITION bmax")?;
        }
        let mut qmin = [u16::MAX; 3];
        let mut qmax = [0u16; 3];
        let pos_off = bin.len();
        for p in &positions {
            let mut q = [0u16; 3];
            if max_ext > 1e-12 {
                for k in 0..3 {
                    q[k] = ((p[k] - bmin[k]) / q_scale).round().clamp(0.0, 65535.0) as u16;
                }
            }
            for k in 0..3 {
                qmin[k] = qmin[k].min(q[k]);
                qmax[k] = qmax[k].max(q[k]);
                bin.extend_from_slice(&q[k].to_le_bytes());
            }
            bin.extend_from_slice(&0u16.to_le_bytes());
        }
        let pos_bv = push_bv(tables, pos_off, positions.len() * 8, 8, 34962);
        let min_s = format!("{},{},{}", qmin[0], qmin[1], qmin[2]);
        let max_s = format!("{},{},{}", qmax[0], qmax[1], qmax[2]);
        let pos_acc = push_acc(tables, pos_bv, 5123, false, positions.len(), "VEC3", Some((&min_s, &max_s)));

        let nrm_off = bin.len();
        for n in &normals {
            let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let nu = if nl > 1e-15 {
                [n[0] / nl, n[1] / nl, n[2] / nl]
            } else {
                [0.0, 1.0, 0.0]
            };
            for k in 0..3 {
                let qn = (nu[k] * 127.0).round().clamp(-127.0, 127.0) as i8;
                bin.push(qn as u8);
            }
            bin.push(0);
        }
        let nrm_bv = push_bv(tables, nrm_off, normals.len() * 4, 4, 34962);
        let nrm_acc = push_acc(tables, nrm_bv, 5120, true, normals.len(), "VEC3", None);

        let mut uv_shift = [0.0f64; 2];
        let mut uv_scale = [1.0f64; 2];
        for c in 0..2 {
            if uv_min[c] >= 0.0 && uv_max[c] <= 1.0 {
                uv_shift[c] = 0.0;
                uv_scale[c] = 1.0;
            } else if uv_max[c] - uv_min[c] <= 1.0 {
                let fl = uv_min[c].floor();
                uv_shift[c] = if uv_max[c] - fl <= 1.0 { fl } else { uv_min[c] };
                uv_scale[c] = 1.0;
            } else {
                uv_shift[c] = uv_min[c];
                uv_scale[c] = (uv_max[c] - uv_min[c]).max(1e-12);
            }
        }
        let uv_off = bin.len();
        for uv in &uvs {
            for c in 0..2 {
                let u01 = ((uv[c] - uv_shift[c]) / uv_scale[c]).clamp(0.0, 1.0);
                let qu = (u01 * 65535.0).round().clamp(0.0, 65535.0) as u16;
                bin.extend_from_slice(&qu.to_le_bytes());
            }
        }
        let uv_bv = push_bv(tables, uv_off, uvs.len() * 4, 4, 34962);
        let uv_acc = push_acc(tables, uv_bv, 5123, true, uvs.len(), "VEC2", None);
        (pos_acc, nrm_acc, uv_acc, q_scale)
    } else {
        let pos_off = bin.len();
        let mut bmin_f32 = [f32::INFINITY; 3];
        let mut bmax_f32 = [f32::NEG_INFINITY; 3];
        for p in &positions {
            for k in 0..3 {
                let c = crate::det_math::canon_f32(p[k] as f32);
                bmin_f32[k] = bmin_f32[k].min(c);
                bmax_f32[k] = bmax_f32[k].max(c);
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let pos_bv = push_bv(tables, pos_off, positions.len() * 12, 0, 34962);
        let min_s = format!("{},{},{}", bmin_f32[0], bmin_f32[1], bmin_f32[2]);
        let max_s = format!("{},{},{}", bmax_f32[0], bmax_f32[1], bmax_f32[2]);
        let pos_acc = push_acc(tables, pos_bv, 5126, false, positions.len(), "VEC3", Some((&min_s, &max_s)));

        let nrm_off = bin.len();
        for n in &normals {
            for k in 0..3 {
                let c = crate::det_math::canon_f32(n[k] as f32);
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let nrm_bv = push_bv(tables, nrm_off, normals.len() * 12, 0, 34962);
        let nrm_acc = push_acc(tables, nrm_bv, 5126, false, normals.len(), "VEC3", None);

        let uv_off = bin.len();
        for uv in &uvs {
            for k in 0..2 {
                let c = crate::det_math::canon_f32(uv[k] as f32);
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let uv_bv = push_bv(tables, uv_off, uvs.len() * 8, 0, 34962);
        let uv_acc = push_acc(tables, uv_bv, 5126, false, uvs.len(), "VEC2", None);
        (pos_acc, nrm_acc, uv_acc, 1.0)
    };

    // Optional secondary UV set TEXCOORD_1 (FLOAT in raw mode, normalized UNSIGNED_SHORT under --quantize)
    let uv2_acc = if has_uvs2 {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let uv2_off = bin.len();
        if quantize {
            let mut uv2_shift = [0.0f64; 2];
            let mut uv2_scale = [1.0f64; 2];
            for c in 0..2 {
                if uv2_min[c] >= 0.0 && uv2_max[c] <= 1.0 {
                    uv2_shift[c] = 0.0;
                    uv2_scale[c] = 1.0;
                } else if uv2_max[c] - uv2_min[c] <= 1.0 {
                    let fl = uv2_min[c].floor();
                    uv2_shift[c] = if uv2_max[c] - fl <= 1.0 { fl } else { uv2_min[c] };
                    uv2_scale[c] = 1.0;
                } else {
                    uv2_shift[c] = uv2_min[c];
                    uv2_scale[c] = (uv2_max[c] - uv2_min[c]).max(1e-12);
                }
            }
            for uv in &uvs2 {
                for c in 0..2 {
                    let u01 = ((uv[c] - uv2_shift[c]) / uv2_scale[c]).clamp(0.0, 1.0);
                    let qu = (u01 * 65535.0).round().clamp(0.0, 65535.0) as u16;
                    bin.extend_from_slice(&qu.to_le_bytes());
                }
            }
            let uv2_bv = push_bv(tables, uv2_off, uvs2.len() * 4, 4, 34962);
            Some(push_acc(tables, uv2_bv, 5123, true, uvs2.len(), "VEC2", None))
        } else {
            for uv in &uvs2 {
                for k in 0..2 {
                    let c = crate::det_math::canon_f32(uv[k] as f32);
                    bin.extend_from_slice(&c.to_le_bytes());
                }
            }
            let uv2_bv = push_bv(tables, uv2_off, uvs2.len() * 8, 0, 34962);
            Some(push_acc(tables, uv2_bv, 5126, false, uvs2.len(), "VEC2", None))
        }
    } else {
        None
    };

    // Optional linear COLOR_0 (NO sRGB gamma conversion!)
    let col_acc = if has_colors {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let col_off = bin.len();
        if quantize {
            for c in &colors {
                for k in 0..4 {
                    let q = (c[k].clamp(0.0, 1.0) * 65535.0).round().clamp(0.0, 65535.0) as u16;
                    bin.extend_from_slice(&q.to_le_bytes());
                }
            }
            let col_bv = push_bv(tables, col_off, colors.len() * 8, 8, 34962);
            Some(push_acc(tables, col_bv, 5123, true, colors.len(), "VEC4", None))
        } else {
            for c in &colors {
                for k in 0..4 {
                    let v = crate::det_math::canon_f32(c[k]);
                    bin.extend_from_slice(&v.to_le_bytes());
                }
            }
            let col_bv = push_bv(tables, col_off, colors.len() * 16, 0, 34962);
            Some(push_acc(tables, col_bv, 5126, false, colors.len(), "VEC4", None))
        }
    } else {
        None
    };

    // Optional deterministic BTreeMap-ordered custom vertex attributes
    let mut custom_accs: Vec<(&str, usize)> = Vec::with_capacity(n_custom);
    for (ai, &(attr_name, attr)) in custom_list.iter().enumerate() {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let buf = &custom_bufs[ai];
        let off = bin.len();
        let acc = match attr.kind {
            crate::mesh::CustomAttrKind::Normal3 => {
                if quantize {
                    for v in buf {
                        let nl = ((v[0] as f64) * (v[0] as f64)
                            + (v[1] as f64) * (v[1] as f64)
                            + (v[2] as f64) * (v[2] as f64))
                            .sqrt();
                        let nu = if nl > 1e-15 {
                            [v[0] as f64 / nl, v[1] as f64 / nl, v[2] as f64 / nl]
                        } else {
                            [0.0, 1.0, 0.0]
                        };
                        for k in 0..3 {
                            let qn = (nu[k] * 127.0).round().clamp(-127.0, 127.0) as i8;
                            bin.push(qn as u8);
                        }
                        bin.push(0);
                    }
                    let bv = push_bv(tables, off, buf.len() * 4, 4, 34962);
                    push_acc(tables, bv, 5120, true, buf.len(), "VEC3", None)
                } else {
                    for v in buf {
                        for k in 0..3 {
                            bin.extend_from_slice(&crate::det_math::canon_f32(v[k]).to_le_bytes());
                        }
                    }
                    let bv = push_bv(tables, off, buf.len() * 12, 0, 34962);
                    push_acc(tables, bv, 5126, false, buf.len(), "VEC3", None)
                }
            }
            crate::mesh::CustomAttrKind::Vec3 => {
                for v in buf {
                    for k in 0..3 {
                        bin.extend_from_slice(&crate::det_math::canon_f32(v[k]).to_le_bytes());
                    }
                }
                let bv = push_bv(tables, off, buf.len() * 12, 0, 34962);
                push_acc(tables, bv, 5126, false, buf.len(), "VEC3", None)
            }
            crate::mesh::CustomAttrKind::Vec4 => {
                for v in buf {
                    for k in 0..4 {
                        bin.extend_from_slice(&crate::det_math::canon_f32(v[k]).to_le_bytes());
                    }
                }
                let bv = push_bv(tables, off, buf.len() * 16, 0, 34962);
                push_acc(tables, bv, 5126, false, buf.len(), "VEC4", None)
            }
        };
        custom_accs.push((attr_name, acc));
    }

    let shared_tex_info = if let Some(tex) = baked_tex {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let img_off = bin.len();
        bin.extend_from_slice(&tex.png_bytes);
        let img_bv = push_bv(tables, img_off, tex.png_bytes.len(), 0, 0);
        Some((mat_reg.alloc_texture(img_bv), tex.metallic, tex.roughness))
    } else {
        None
    };

    let use_u16_idx = quantize && positions.len() <= 65535;
    let mut prims_json = String::new();
    for (gid, idxs) in group_indices.iter().enumerate() {
        if idxs.is_empty() {
            continue;
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let ioff = bin.len();
        let (comp_type, blen) = if use_u16_idx {
            for &ix in idxs {
                bin.extend_from_slice(&(ix as u16).to_le_bytes());
            }
            (5123u32, idxs.len() * 2)
        } else {
            for &ix in idxs {
                bin.extend_from_slice(&ix.to_le_bytes());
            }
            (5125u32, idxs.len() * 4)
        };
        let ibv = push_bv(tables, ioff, blen, 0, 34963);
        let iacc = push_acc(tables, ibv, comp_type, false, idxs.len(), "SCALAR", None);
        push_comma(&mut prims_json);
        let _ = write!(
            prims_json,
            "{{\"attributes\":{{\"POSITION\":{pos_acc},\"NORMAL\":{nrm_acc},\"TEXCOORD_0\":{uv_acc}"
        );
        if let Some(u2a) = uv2_acc {
            let _ = write!(prims_json, ",\"TEXCOORD_1\":{u2a}");
        }
        if let Some(ca) = col_acc {
            let _ = write!(prims_json, ",\"COLOR_0\":{ca}");
        }
        for &(aname, aacc) in &custom_accs {
            let _ = write!(prims_json, ",{}:{aacc}", json_str(aname));
        }
        let _ = write!(prims_json, "}},\"indices\":{iacc},\"mode\":4");
        if let Some((tex_idx, fallback_m, fallback_r)) = shared_tex_info {
            let mslot = if let Some(ref gm) = group_mats {
                mat_reg.register_with_texture(&gm[gid], tex_idx)?
            } else if has_mats {
                mat_reg.register_with_texture(&mesh.materials[gid], tex_idx)?
            } else {
                mat_reg.register_with_texture_params("baked_pbr", fallback_m, fallback_r, tex_idx)?
            };
            let _ = write!(prims_json, ",\"material\":{mslot}");
        } else if emit_mats {
            let m_ref = if let Some(ref gm) = group_mats {
                &gm[gid]
            } else {
                &mesh.materials[gid]
            };
            let mslot = mat_reg.register(m_ref)?;
            let _ = write!(prims_json, ",\"material\":{mslot}");
        }
        prims_json.push('}');
    }

    Ok(EncodedGlbMesh {
        prims_json,
        bmin,
        q_scale,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn finish_glb_container(
    yup: bool,
    unit: LengthUnit,
    nodes_json: &str,
    root_nodes: &[usize],
    meshes_json: &str,
    tables: GlbTables,
    mut bin: Vec<u8>,
    mat_reg: &GltfMaterialRegistry,
    quantize: bool,
) -> Result<Vec<u8>, String> {
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let mut js = String::with_capacity(1024);
    let _ = write!(
        js,
        "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"mmcad-core 0.4\",\"extras\":{{\"mmcad_yup\":{},\"mmcad_source_unit\":\"{}\"}}}},\"scene\":0,\"scenes\":[{{\"nodes\":[",
        yup,
        unit.as_str()
    );
    for (i, &rn) in root_nodes.iter().enumerate() {
        if i > 0 {
            js.push(',');
        }
        let _ = write!(js, "{rn}");
    }
    let _ = write!(js, "]}}],\"nodes\":[{nodes_json}]");
    if !meshes_json.is_empty() {
        let _ = write!(js, ",\"meshes\":[{meshes_json}]");
    }
    if !tables.accessors.is_empty() {
        let _ = write!(js, ",\"accessors\":[{}]", tables.accessors);
    }
    if !tables.bviews.is_empty() {
        let _ = write!(js, ",\"bufferViews\":[{}]", tables.bviews);
    }
    if !bin.is_empty() {
        let _ = write!(js, ",\"buffers\":[{{\"byteLength\":{}}}]", bin.len());
    }
    if !mat_reg.textures.is_empty() {
        js.push_str(",\"samplers\":[{\"magFilter\":9729,\"minFilter\":9987,\"wrapS\":33071,\"wrapT\":33071}]");
        js.push_str(",\"images\":[");
        for (i, (bv_idx, mime)) in mat_reg.images.iter().enumerate() {
            if i > 0 {
                js.push(',');
            }
            let _ = write!(js, "{{\"bufferView\":{bv_idx},\"mimeType\":\"{mime}\"}}");
        }
        js.push_str("],\"textures\":[");
        for (i, (samp, src)) in mat_reg.textures.iter().enumerate() {
            if i > 0 {
                js.push(',');
            }
            let _ = write!(js, "{{\"sampler\":{samp},\"source\":{src}}}");
        }
        js.push(']');
    }
    if !mat_reg.entries.is_empty() {
        js.push_str(",\"materials\":[");
        for (i, m) in mat_reg.entries.iter().enumerate() {
            if i > 0 {
                js.push(',');
            }
            let _ = write!(
                js,
                "{{\"name\":{},\"pbrMetallicRoughness\":{{\"baseColorFactor\":[{},{},{},{}]",
                json_str(&m.name),
                crate::det_math::canon_f32(m.col[0]),
                crate::det_math::canon_f32(m.col[1]),
                crate::det_math::canon_f32(m.col[2]),
                crate::det_math::canon_f32(m.col[3]),
            );
            if let Some(ti) = m.tex_idx {
                let _ = write!(js, ",\"baseColorTexture\":{{\"index\":{ti}}}");
            }
            let _ = write!(
                js,
                ",\"metallicFactor\":{},\"roughnessFactor\":{}}}",
                crate::det_math::canon_f32(m.metallic),
                crate::det_math::canon_f32(m.roughness),
            );
            if m.col[3] < 1.0 - 1e-6 {
                js.push_str(",\"alphaMode\":\"BLEND\"");
            }
            if !m.extras_json.is_empty() {
                let _ = write!(js, ",\"extras\":{}", m.extras_json);
            }
            js.push('}');
        }
        js.push(']');
    }
    if quantize {
        js.push_str(",\"extensionsUsed\":[\"KHR_mesh_quantization\"],\"extensionsRequired\":[\"KHR_mesh_quantization\"]");
    }
    js.push('}');

    let mut json_bytes = js.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let bin_chunk_len = if bin.is_empty() { 0 } else { 8 + bin.len() };
    let total_len = 12 + 8 + json_bytes.len() + bin_chunk_len;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(&json_bytes);
    if !bin.is_empty() {
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
        out.extend_from_slice(&bin);
    }
    Ok(out)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn push_node_json_full(
    out: &mut String,
    name: &str,
    mesh_idx: Option<usize>,
    trans: Option<[f64; 3]>,
    rot_quat: Option<[f64; 4]>,
    scale: Option<[f64; 3]>,
    children: &[usize],
    extras: &crate::mesh::ExtrasMap,
) -> Result<(), String> {
    if let Some(t) = trans {
        for &v in &t {
            check_f32(v, "node.translation")?;
        }
    }
    if let Some(q) = rot_quat {
        for &v in &q {
            check_f32(v, "node.rotation")?;
        }
    }
    if let Some(sc) = scale {
        for &v in &sc {
            check_f32(v, "node.scale")?;
        }
    }
    let ejs = encode_extras_json(extras)?;
    push_comma(out);
    let _ = write!(out, "{{\"name\":");
    write_json_str(name, out);
    if let Some(mi) = mesh_idx {
        let _ = write!(out, ",\"mesh\":{mi}");
    }
    if let Some(t) = trans {
        let _ = write!(
            out,
            ",\"translation\":[{},{},{}]",
            crate::det_math::canon_f64(t[0]),
            crate::det_math::canon_f64(t[1]),
            crate::det_math::canon_f64(t[2])
        );
    }
    if let Some(q) = rot_quat {
        let _ = write!(
            out,
            ",\"rotation\":[{},{},{},{}]",
            crate::det_math::canon_f64(q[0]),
            crate::det_math::canon_f64(q[1]),
            crate::det_math::canon_f64(q[2]),
            crate::det_math::canon_f64(q[3])
        );
    }
    if let Some(sc) = scale {
        let _ = write!(
            out,
            ",\"scale\":[{},{},{}]",
            crate::det_math::canon_f64(sc[0]),
            crate::det_math::canon_f64(sc[1]),
            crate::det_math::canon_f64(sc[2])
        );
    }
    if !children.is_empty() {
        out.push_str(",\"children\":[");
        for (i, &ch) in children.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{ch}");
        }
        out.push(']');
    }
    if !ejs.is_empty() {
        let _ = write!(out, ",\"extras\":{ejs}");
    }
    out.push('}');
    Ok(())
}

/// Scene graph node input for instanced glTF 2.0 `.glb` export.
pub struct SceneGlbNode<'a> {
    pub name: &'a str,
    pub mesh: &'a PolyMesh,
    pub mesh_id: usize,
    pub translation: [f64; 3],
    pub rotation_deg: [f64; 3],
    pub scale: [f64; 3],
    pub node_extras: Option<&'a crate::mesh::ExtrasMap>,
    pub extra_sockets: Option<&'a crate::mesh::SocketMap>,
}

fn euler_xyz_matrix(rx_deg: f64, ry_deg: f64, rz_deg: f64) -> [[f64; 3]; 3] {
    let apply = |v: Vec3| v.rotate_euler_xyz_deg(rx_deg, ry_deg, rz_deg);
    let cx = apply(Vec3::X);
    let cy = apply(Vec3::Y);
    let cz = apply(Vec3::Z);
    [
        [cx.x, cy.x, cz.x],
        [cx.y, cy.y, cz.y],
        [cx.z, cy.z, cz.z],
    ]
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

fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_to_quat(m: [[f64; 3]; 3]) -> [f64; 4] {
    let trace = m[0][0] + m[1][1] + m[2][2];
    let (x, y, z, w) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        (
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
            0.25 * s,
        )
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        (
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[2][1] - m[1][2]) / s,
        )
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        (
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
            (m[0][2] - m[2][0]) / s,
        )
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        (
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
            (m[1][0] - m[0][1]) / s,
        )
    };
    let len = (x * x + y * y + z * z + w * w).sqrt().max(1e-15);
    [
        crate::det_math::canon_f64(x / len),
        crate::det_math::canon_f64(y / len),
        crate::det_math::canon_f64(z / len),
        crate::det_math::canon_f64(w / len),
    ]
}

#[inline]
fn uniform_positive_scale(s: [f64; 3]) -> Option<f64> {
    if !s[0].is_finite() || !s[1].is_finite() || !s[2].is_finite() {
        return None;
    }
    if s[0] <= 1e-9 || s[1] <= 1e-9 || s[2] <= 1e-9 {
        return None;
    }
    let s_max = s[0].max(s[1]).max(s[2]);
    let s_min = s[0].min(s[1]).min(s[2]);
    if (s_max - s_min) <= 1e-6 * s_max {
        Some(s[0])
    } else {
        None
    }
}

/// Export an instanced multi-object scene graph to binary glTF 2.0 (`.glb`).
/// Uniform positive-scale instances share a single encoded glTF mesh buffer; anisotropic
/// or negative/mirrored instances are baked in scaled space so crease split normals and
/// non-planar quad diagonal triangulation remain accurate.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
pub fn write_scene_instanced_glb_bytes_with_opts(
    nodes: &[SceneGlbNode<'_>],
    yup: bool,
    unit: LengthUnit,
    quantize: bool,
) -> Result<(Vec<u8>, Vec<String>), String> {
    write_scene_instanced_glb_with_sockets(nodes, &[], yup, unit, quantize)
}

/// Export an instanced multi-object scene graph plus optional root-level empty transform sockets
/// to binary glTF 2.0 (`.glb`).
#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
pub fn write_scene_instanced_glb_with_sockets(
    nodes: &[SceneGlbNode<'_>],
    scene_sockets: &[(String, crate::mesh::SocketAnchor)],
    yup: bool,
    unit: LengthUnit,
    quantize: bool,
) -> Result<(Vec<u8>, Vec<String>), String> {
    if nodes.is_empty() && scene_sockets.is_empty() {
        return Err("cannot export empty scene to GLB".into());
    }
    let unit_scale = unit.to_meters();
    let conv_trans = |t: [f64; 3]| -> [f64; 3] {
        if yup {
            [
                crate::det_math::canon_f64(t[0] * unit_scale),
                crate::det_math::canon_f64(t[2] * unit_scale),
                crate::det_math::canon_f64(-t[1] * unit_scale),
            ]
        } else {
            [
                crate::det_math::canon_f64(t[0] * unit_scale),
                crate::det_math::canon_f64(t[1] * unit_scale),
                crate::det_math::canon_f64(t[2] * unit_scale),
            ]
        }
    };
    const Z_TO_Y: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];
    const Y_TO_Z: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];

    let mut bin: Vec<u8> = Vec::new();
    let mut tables = GlbTables::new();
    let mut mat_reg = GltfMaterialRegistry::default();
    let mut meshes_json = String::new();
    let mut mesh_count = 0usize;
    let mut mesh_cache: Vec<(usize, Option<[u64; 3]>, usize, [f64; 3], f64)> = Vec::new();
    let mut nodes_json = String::new();
    let mut node_count = 0usize;
    let mut root_nodes: Vec<usize> = Vec::with_capacity(nodes.len());

    for node in nodes {
        for k in 0..3 {
            check_f32(node.translation[k], "node.translation")?;
            check_f32(node.rotation_deg[k], "node.rotation_deg")?;
            check_f32(node.scale[k], "node.scale")?;
        }
        let proto = node.mesh;
        if proto.faces.is_empty() || proto.verts.is_empty() {
            continue;
        }
        let ptr = node.mesh_id;
        let uni_scale = uniform_positive_scale(node.scale);
        let cache_key = match uni_scale {
            Some(_) => (ptr, None),
            None => (
                ptr,
                Some([
                    crate::det_math::canon_f64(node.scale[0]).to_bits(),
                    crate::det_math::canon_f64(node.scale[1]).to_bits(),
                    crate::det_math::canon_f64(node.scale[2]).to_bits(),
                ]),
            ),
        };
        let baked_pivot = if uni_scale.is_some() {
            proto.pivot.unwrap_or(Vec3::ZERO)
        } else {
            let p0 = proto.pivot.unwrap_or(Vec3::ZERO);
            Vec3::new(p0.x * node.scale[0], p0.y * node.scale[1], p0.z * node.scale[2])
        };
        let (mesh_idx, bmin, q_scale) = if let Some(&(_, _, mid, bm, qs)) =
            mesh_cache.iter().find(|&&(p, s, _, _, _)| p == cache_key.0 && s == cache_key.1)
        {
            (mid, bm, qs)
        } else {
            let baked_owned;
            let encode_target: &PolyMesh = if uni_scale.is_some() {
                proto
            } else {
                let mut stretched = proto.clone();
                stretched.scale(Vec3::from_array(node.scale));
                baked_owned = stretched;
                &baked_owned
            };
            let enc = encode_glb_mesh_data(
                encode_target,
                yup,
                unit,
                quantize,
                false,
                &mut bin,
                &mut tables,
                &mut mat_reg,
            )?;
            let mid = mesh_count;
            mesh_count += 1;
            push_comma(&mut meshes_json);
            let _ = write!(
                meshes_json,
                "{{\"name\":{},\"primitives\":[{}]}}",
                json_str(node.name),
                enc.prims_json
            );
            let info = (mid, enc.bmin, enc.q_scale);
            mesh_cache.push((cache_key.0, cache_key.1, mid, enc.bmin, enc.q_scale));
            info
        };

        let r = node.rotation_deg;
        let has_rot = r[0].abs() > 1e-9 || r[1].abs() > 1e-9 || r[2].abs() > 1e-9;
        let (rot_mat_out, rot_quat) = if has_rot {
            let rm_z = euler_xyz_matrix(r[0], r[1], r[2]);
            let rm_out = if yup {
                mat3_mul(Z_TO_Y, mat3_mul(rm_z, Y_TO_Z))
            } else {
                rm_z
            };
            (Some(rm_out), Some(mat3_to_quat(rm_out)))
        } else {
            (None, None)
        };

        let inst_k = uni_scale.unwrap_or(1.0);
        let has_uni_k = uni_scale.is_some() && (inst_k - 1.0).abs() > 1e-9;
        let t = [
            node.translation[0] + proto.pivot.unwrap_or(Vec3::ZERO).x,
            node.translation[1] + proto.pivot.unwrap_or(Vec3::ZERO).y,
            node.translation[2] + proto.pivot.unwrap_or(Vec3::ZERO).z,
        ];
        let has_trans = t[0].abs() > 1e-9 || t[1].abs() > 1e-9 || t[2].abs() > 1e-9;
        let tv = if has_trans { conv_trans(t) } else { [0.0, 0.0, 0.0] };

        let (out_trans, out_scale) = if quantize {
            let offset = match rot_mat_out {
                Some(rm) => mat3_vec(rm, [bmin[0] * inst_k, bmin[1] * inst_k, bmin[2] * inst_k]),
                None => [bmin[0] * inst_k, bmin[1] * inst_k, bmin[2] * inst_k],
            };
            let sk = q_scale * inst_k;
            (
                Some([tv[0] + offset[0], tv[1] + offset[1], tv[2] + offset[2]]),
                Some([sk, sk, sk]),
            )
        } else {
            let ot = if has_trans {
                Some([
                    check_f32(tv[0], "node.translation")? as f64,
                    check_f32(tv[1], "node.translation")? as f64,
                    check_f32(tv[2], "node.translation")? as f64,
                ])
            } else {
                None
            };
            let os = if has_uni_k {
                Some([inst_k, inst_k, inst_k])
            } else {
                None
            };
            (ot, os)
        };

        let mut merged_extras = proto.node_extras.clone();
        if let Some(ne) = node.node_extras {
            crate::mesh::extras_extend(&mut merged_extras, ne);
        }
        let mut merged_sockets = proto.sockets.clone();
        if let Some(es) = node.extra_sockets {
            for (k, v) in es {
                crate::mesh::sockets_insert(&mut merged_sockets, k.clone(), v.clone());
            }
        }

        let parent_idx = node_count;
        let mut child_indices: Vec<usize> = Vec::with_capacity(merged_sockets.len());
        for i in 0..merged_sockets.len() {
            child_indices.push(parent_idx + 1 + i);
        }
        push_node_json_full(
            &mut nodes_json,
            node.name,
            Some(mesh_idx),
            out_trans,
            rot_quat,
            out_scale,
            &child_indices,
            &merged_extras,
        )?;
        root_nodes.push(parent_idx);
        node_count += 1;

        for (sname, sock) in &merged_sockets {
            for k in 0..3 {
                check_f32(sock.position.to_array()[k], "socket.position")?;
                check_f32(sock.rotation_deg.to_array()[k], "socket.rotation")?;
            }
            let s_pos_local = if uni_scale.is_some() {
                sock.position - baked_pivot
            } else {
                Vec3::new(
                    sock.position.x * node.scale[0] - baked_pivot.x,
                    sock.position.y * node.scale[1] - baked_pivot.y,
                    sock.position.z * node.scale[2] - baked_pivot.z,
                )
            };
            let s_m = conv_trans(s_pos_local.to_array());
            let (s_trans, s_scale) = if quantize {
                let inv_q = 1.0 / q_scale;
                check_f32(inv_q, "socket.scale")?;
                (
                    Some([
                        (s_m[0] - bmin[0]) * inv_q,
                        (s_m[1] - bmin[1]) * inv_q,
                        (s_m[2] - bmin[2]) * inv_q,
                    ]),
                    Some([inv_q, inv_q, inv_q]),
                )
            } else {
                (Some(s_m), None)
            };
            let sr = sock.rotation_deg.to_array();
            let s_has_rot = sr[0].abs() > 1e-9 || sr[1].abs() > 1e-9 || sr[2].abs() > 1e-9;
            let s_quat = if s_has_rot {
                let rm_z = euler_xyz_matrix(sr[0], sr[1], sr[2]);
                let rm_out = if yup {
                    mat3_mul(Z_TO_Y, mat3_mul(rm_z, Y_TO_Z))
                } else {
                    rm_z
                };
                Some(mat3_to_quat(rm_out))
            } else {
                None
            };
            let mut s_extras = sock.extras.clone();
            crate::mesh::extras_insert(
                &mut s_extras,
                "mmcad_socket".into(),
                crate::mesh::ExtraVal::Bool(true),
            );
            push_node_json_full(
                &mut nodes_json,
                sname,
                None,
                s_trans,
                s_quat,
                s_scale,
                &[],
                &s_extras,
            )?;
            node_count += 1;
        }
    }

    for (sname, sock) in scene_sockets {
        let sp = sock.position.to_array();
        let sr = sock.rotation_deg.to_array();
        for k in 0..3 {
            check_f32(sp[k], "socket.position")?;
            check_f32(sr[k], "socket.rotation")?;
        }
        let has_trans = sp[0].abs() > 1e-9 || sp[1].abs() > 1e-9 || sp[2].abs() > 1e-9;
        let s_trans = if has_trans { Some(conv_trans(sp)) } else { None };
        let s_has_rot = sr[0].abs() > 1e-9 || sr[1].abs() > 1e-9 || sr[2].abs() > 1e-9;
        let s_quat = if s_has_rot {
            let rm_z = euler_xyz_matrix(sr[0], sr[1], sr[2]);
            let rm_out = if yup {
                mat3_mul(Z_TO_Y, mat3_mul(rm_z, Y_TO_Z))
            } else {
                rm_z
            };
            Some(mat3_to_quat(rm_out))
        } else {
            None
        };
        let mut s_extras = sock.extras.clone();
        crate::mesh::extras_insert(
            &mut s_extras,
            "mmcad_socket".into(),
            crate::mesh::ExtraVal::Bool(true),
        );
        push_node_json_full(
            &mut nodes_json,
            sname,
            None,
            s_trans,
            s_quat,
            None,
            &[],
            &s_extras,
        )?;
        root_nodes.push(node_count);
        node_count += 1;
    }

    if node_count == 0 {
        return Err("scene had no non-empty meshes to export".into());
    }

    let out = finish_glb_container(
        yup,
        unit,
        &nodes_json,
        &root_nodes,
        &meshes_json,
        tables,
        bin,
        &mat_reg,
        quantize,
    )?;
    Ok((out, mat_reg.warnings))
}

/// Serialize a PolyMesh to binary glTF 2.0 (.glb) bytes with optional `KHR_mesh_quantization`,
/// scaling vertex positions from `unit` into meters per glTF 2.0 specification.
#[inline(never)]
pub fn write_glb_bytes_with_opts(
    mesh: &PolyMesh,
    yup: bool,
    unit: LengthUnit,
    quantize: bool,
) -> Result<Vec<u8>, String> {
    let node = SceneGlbNode {
        name: "mmcad_mesh",
        mesh,
        mesh_id: mesh as *const PolyMesh as usize,
        translation: [0.0, 0.0, 0.0],
        rotation_deg: [0.0, 0.0, 0.0],
        scale: [1.0, 1.0, 1.0],
        node_extras: None,
        extra_sockets: None,
    };
    write_scene_instanced_glb_bytes_with_opts(&[node], yup, unit, quantize).map(|(b, _)| b)
}

/// Serialize a PolyMesh to binary glTF 2.0 (.glb) bytes in memory (zero disk I/O),
/// scaling vertex positions from `unit` into meters per glTF 2.0 specification.
pub fn write_glb_bytes_with_unit(mesh: &PolyMesh, yup: bool, unit: LengthUnit) -> Result<Vec<u8>, String> {
    write_glb_bytes_with_opts(mesh, yup, unit, false)
}

/// Serialize a PolyMesh to binary glTF 2.0 (.glb) bytes in memory (defaults to mm -> glTF 2.0 meters).
pub fn write_glb_bytes(mesh: &PolyMesh, yup: bool) -> Result<Vec<u8>, String> {
    write_glb_bytes_with_unit(mesh, yup, LengthUnit::Mm)
}

/// Export a multi-object named scene graph to binary glTF 2.0 (`.glb`) with true mesh instancing,
/// optional `KHR_mesh_quantization`, and material disambiguation warnings.
#[inline(never)]
pub fn write_scene_glb_bytes_with_opts(
    nodes: &[(&str, &std::sync::Arc<PolyMesh>, [f64; 3])],
    yup: bool,
    unit: LengthUnit,
    quantize: bool,
) -> Result<(Vec<u8>, Vec<String>), String> {
    let mut wrapped: Vec<SceneGlbNode<'_>> = Vec::with_capacity(nodes.len());
    for &(name, mesh, translation) in nodes {
        wrapped.push(SceneGlbNode {
            name,
            mesh: mesh.as_ref(),
            mesh_id: std::sync::Arc::as_ptr(mesh) as usize,
            translation,
            rotation_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            node_extras: None,
            extra_sockets: None,
        });
    }
    write_scene_instanced_glb_bytes_with_opts(&wrapped, yup, unit, quantize)
}

/// Export a multi-object named scene graph to binary glTF 2.0 (`.glb`) with true mesh instancing,
/// scaling vertex positions and node translations from `unit` into meters per glTF 2.0 convention,
/// and returning any material disambiguation warnings alongside the `.glb` bytes.
pub fn write_scene_glb_bytes_with_warnings(
    nodes: &[(&str, &std::sync::Arc<PolyMesh>, [f64; 3])],
    yup: bool,
    unit: LengthUnit,
) -> Result<(Vec<u8>, Vec<String>), String> {
    write_scene_glb_bytes_with_opts(nodes, yup, unit, false)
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

/// Export a multi-object named scene graph to binary glTF 2.0 (`.glb`) (defaults to mm -> glTF 2.0 meters).
pub fn write_scene_glb_bytes(
    nodes: &[(&str, &std::sync::Arc<PolyMesh>, [f64; 3])],
    yup: bool,
) -> Result<Vec<u8>, String> {
    write_scene_glb_bytes_with_unit(nodes, yup, LengthUnit::Mm)
}

/// Export a PolyMesh to binary glTF 2.0 (.glb) with optional `KHR_mesh_quantization`.
pub fn write_glb_with_opts(
    mesh: &PolyMesh,
    path: &Path,
    yup: bool,
    unit: LengthUnit,
    quantize: bool,
) -> Result<(), String> {
    let bytes = write_glb_bytes_with_opts(mesh, yup, unit, quantize)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Export a PolyMesh to binary glTF 2.0 (.glb), scaling vertex positions from `unit` to meters.
pub fn write_glb_with_unit(mesh: &PolyMesh, path: &Path, yup: bool, unit: LengthUnit) -> Result<(), String> {
    write_glb_with_opts(mesh, path, yup, unit, false)
}

/// Export a PolyMesh to binary glTF 2.0 (.glb) with flat/smooth normals,
/// automatic triplanar or unwrapped `TEXCOORD_0` UVs, and optional per-face PBR `materials`.
/// Note: `yup = true` emits glTF 2.0 spec-compliant Y-up coordinates (`(x,y,z) -> (x,z,-y)`).
pub fn write_glb(mesh: &PolyMesh, path: &Path, yup: bool) -> Result<(), String> {
    write_glb_with_unit(mesh, path, yup, LengthUnit::Mm)
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
pub fn write_obj_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(mesh.verts.len() * 32 + mesh.faces.len() * 20);
    writeln!(out, "# Exported by mmcad-core 0.4").map_err(|e| e.to_string())?;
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

#[cfg_attr(not(target_arch = "wasm32"), cold)]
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
    let msg = b"mmcad-core 0.4 binary STL";
    header[..msg.len()].copy_from_slice(msg);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for (n, a, b, c) in tris {
        for v in [n, a, b, c] {
            for x in v {
                out.extend_from_slice(&crate::det_math::canon_f32(x).to_le_bytes());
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
#[cfg_attr(not(target_arch = "wasm32"), cold)]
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
#[cfg_attr(not(target_arch = "wasm32"), cold)]
pub fn write_step_bytes_with_unit(mesh: &PolyMesh, unit: LengthUnit) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot export empty mesh to STEP".into());
    }
    let mut s = String::with_capacity(mesh.verts.len() * 120 + mesh.faces.len() * 480 + 2048);
    s.push_str(
        "ISO-10303-21;\n\
         HEADER;\n\
         FILE_DESCRIPTION(('Mmcad Pure-Rust Faceted Manifold Solid (Planar Faces)'),'2;1');\n\
         FILE_NAME('mmcad_part.step','2026-12-03T00:00:00',('mmcad'),('mmcad-core 0.4'),'mmcad-core','mmcad','');\n\
         FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n\
         ENDSEC;\n\
         DATA;\n\
         #1=APPLICATION_CONTEXT('automotive design');\n\
         #2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);\n\
         #3=PRODUCT_CONTEXT('',#1,'mechanical');\n\
         #4=PRODUCT('mmcad_part','mmcad_part','',(#3));\n\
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
    let mut edge_map = crate::det_math::EdgeUsizeMap::new();
    for f in &mesh.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            if !edge_map.contains_key(key) {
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
            let ec_id = edge_map.get(key).unwrap();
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
    s.push_str(&format!("#{msb_id}=MANIFOLD_SOLID_BREP('mmcad_solid',#{sh_id});\n"));
    s.push_str(&format!("#{rep_id}=ADVANCED_BREP_SHAPE_REPRESENTATION('mmcad_part',(#{msb_id}),#13);\n"));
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
/// with an explicit model `LengthUnit` and optional `.glb` quantization.
pub fn export_mesh_bytes_with_opts(
    mesh: &PolyMesh,
    ext: &str,
    unit: LengthUnit,
    quantize: bool,
) -> Result<Vec<u8>, String> {
    match ext.trim_start_matches('.').to_lowercase().as_str() {
        "glb" => write_glb_bytes_with_opts(mesh, true, unit, quantize),
        "obj" => write_obj_bytes(mesh),
        "stl" => write_stl_binary_bytes(mesh),
        "3mf" => write_3mf_bytes_with_unit(mesh, unit),
        "step" | "stp" => write_step_bytes_with_unit(mesh, unit),
        other => Err(format!(
            "unsupported export extension '.{other}' (supported: .glb, .obj, .stl, .3mf, .step)"
        )),
    }
}

/// Export by extension string (`glb`, `obj`, `stl`, `3mf`, `step`, `stp`) into memory bytes
/// with an explicit model `LengthUnit`.
pub fn export_mesh_bytes_with_unit(mesh: &PolyMesh, ext: &str, unit: LengthUnit) -> Result<Vec<u8>, String> {
    export_mesh_bytes_with_opts(mesh, ext, unit, false)
}

/// Export by extension string (`glb`, `obj`, `stl`, `3mf`, `step`, `stp`) into memory bytes.
pub fn export_mesh_bytes(mesh: &PolyMesh, ext: &str) -> Result<Vec<u8>, String> {
    match ext.trim_start_matches('.').to_lowercase().as_str() {
        "glb" => write_glb_bytes_with_unit(mesh, true, LengthUnit::Mm),
        "obj" => write_obj_bytes(mesh),
        "stl" => write_stl_binary_bytes(mesh),
        "3mf" => write_3mf_bytes(mesh),
        "step" | "stp" => write_step_bytes(mesh),
        other => Err(format!(
            "unsupported export extension '.{other}' (supported: .glb, .obj, .stl, .3mf, .step)"
        )),
    }
}

/// Export by extension (`.glb`, `.obj`, `.stl`, `.3mf`, `.step`, `.stp`) with an explicit model `LengthUnit`
/// and optional `.glb` quantization.
pub fn export_mesh_with_opts(
    mesh: &PolyMesh,
    path: &Path,
    unit: LengthUnit,
    quantize: bool,
) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" => write_glb_with_opts(mesh, path, true, unit, quantize),
        "obj" => write_obj(mesh, path),
        "stl" => write_stl_binary(mesh, path),
        "3mf" => write_3mf_with_unit(mesh, path, unit),
        "step" | "stp" => write_step_with_unit(mesh, path, unit),
        _ => Err(format!("unsupported export extension '.{ext}' (supported: .glb, .obj, .stl, .3mf, .step)")),
    }
}

/// Export by extension (`.glb`, `.obj`, `.stl`, `.3mf`, `.step`, `.stp`) with an explicit model `LengthUnit`.
pub fn export_mesh_with_unit(mesh: &PolyMesh, path: &Path, unit: LengthUnit) -> Result<(), String> {
    export_mesh_with_opts(mesh, path, unit, false)
}

/// Export by extension (.glb, .obj, .stl, .3mf, .step, .stp).
pub fn export_mesh(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" => write_glb_with_unit(mesh, path, true, LengthUnit::Mm),
        "obj" => write_obj(mesh, path),
        "stl" => write_stl_binary(mesh, path),
        "3mf" => write_3mf(mesh, path),
        "step" | "stp" => write_step(mesh, path),
        _ => Err(format!("unsupported export extension '.{ext}' (supported: .glb, .obj, .stl, .3mf, .step)")),
    }
}

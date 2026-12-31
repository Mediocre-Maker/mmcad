//! Polyhedral B-Rep mesh with double-precision vertices, half-edge adjacency queries,
//! persistent topological lineage, and semantic face tags.

use crate::math::{Aabb, Vec3};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::BTreeMap;

pub type LineageId = u64;

/// Lightweight JSON-compatible metadata value stored in sorted flat vectors
/// to avoid `serde_json::Value` and `BTreeMap` monomorphization bloat.
#[derive(Debug, Clone, PartialEq)]
pub enum ExtraVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<ExtraVal>),
}

pub type ExtrasMap = Vec<(String, ExtraVal)>;
pub type SocketMap = Vec<(String, SocketAnchor)>;

#[inline]
pub fn extras_get<'a>(map: &'a ExtrasMap, key: &str) -> Option<&'a ExtraVal> {
    map.binary_search_by(|(k, _)| k.as_str().cmp(key))
        .ok()
        .map(|i| &map[i].1)
}

#[inline]
pub fn extras_insert(map: &mut ExtrasMap, key: String, val: ExtraVal) {
    match map.binary_search_by(|(k, _)| k.as_str().cmp(key.as_str())) {
        Ok(i) => map[i].1 = val,
        Err(i) => map.insert(i, (key, val)),
    }
}

#[inline]
pub fn extras_insert_if_absent(map: &mut ExtrasMap, key: &str, val: &ExtraVal) {
    if let Err(i) = map.binary_search_by(|(k, _)| k.as_str().cmp(key)) {
        map.insert(i, (key.to_string(), val.clone()));
    }
}

#[inline]
pub fn extras_extend(map: &mut ExtrasMap, src: &[(String, ExtraVal)]) {
    for (k, v) in src {
        extras_insert(map, k.clone(), v.clone());
    }
}

#[inline]
pub fn sockets_insert(map: &mut SocketMap, name: String, sock: SocketAnchor) {
    match map.binary_search_by(|(k, _)| k.as_str().cmp(name.as_str())) {
        Ok(i) => map[i].1 = sock,
        Err(i) => map.insert(i, (name, sock)),
    }
}

#[inline]
pub fn sockets_insert_if_absent(map: &mut SocketMap, name: &str, sock: &SocketAnchor) {
    if let Err(i) = map.binary_search_by(|(k, _)| k.as_str().cmp(name)) {
        map.insert(i, (name.to_string(), sock.clone()));
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Material {
    pub name: String,
    pub color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shader: Option<crate::bake::SpatialShader>,
    #[serde(skip)]
    pub extras: ExtrasMap,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "default".into(),
            color: [0.78, 0.80, 0.84, 1.0],
            metallic: 0.1,
            roughness: 0.55,
            shader: None,
            extras: Vec::new(),
        }
    }
}

/// Named local socket / marker anchor carried on a mesh and emitted as a glTF child node.
#[derive(Debug, Clone, PartialEq)]
pub struct SocketAnchor {
    pub position: Vec3,
    pub rotation_deg: Vec3,
    pub extras: ExtrasMap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CustomAttrKind {
    Vec3,
    Normal3,
    Vec4,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomAttr {
    pub kind: CustomAttrKind,
    /// Per-face-corner values (`corners.len() == faces.len()`, `corners[fi].len() == faces[fi].verts.len()`).
    /// For `Vec3`/`Normal3`, `[3]` is `0.0`.
    pub corners: Vec<Vec<[f32; 4]>>,
}

pub(crate) fn empty_custom_attrs_like(
    src: &BTreeMap<String, CustomAttr>,
    cap: usize,
) -> BTreeMap<String, CustomAttr> {
    let mut out = BTreeMap::new();
    for (k, a) in src {
        out.insert(
            k.clone(),
            CustomAttr {
                kind: a.kind,
                corners: Vec::with_capacity(cap),
            },
        );
    }
    out
}

pub(crate) fn empty_custom_attrs_keys(
    keys: &[(String, CustomAttrKind)],
    cap: usize,
) -> BTreeMap<String, CustomAttr> {
    let mut out = BTreeMap::new();
    for (k, kind) in keys {
        out.insert(
            k.clone(),
            CustomAttr {
                kind: *kind,
                corners: Vec::with_capacity(cap),
            },
        );
    }
    out
}

/// Validate a glTF 2.0 custom vertex attribute semantic name (leading `_`, uppercase ASCII / digits / `_`).
pub fn validate_custom_attr_name(name: &str) -> Result<(), String> {
    let bytes = name.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'_' {
        return Err(format!(
            "custom attribute '{name}' must begin with '_' and have at least 1 character after it (e.g. '_OUTLINE_NORMAL')"
        ));
    }
    let mut has_alnum = false;
    for &b in &bytes[1..] {
        if b.is_ascii_uppercase() || b.is_ascii_digit() {
            has_alnum = true;
        } else if b != b'_' {
            return Err(format!(
                "custom attribute '{name}' must contain only uppercase ASCII letters, digits, and '_' (got '{}')",
                b as char
            ));
        }
    }
    if !has_alnum {
        return Err(format!(
            "custom attribute '{name}' must contain at least one uppercase letter or digit after '_'"
        ));
    }
    Ok(())
}

#[inline]
pub(crate) fn canon_rgba4(v: [f32; 4]) -> [f32; 4] {
    [
        crate::det_math::canon_f32(v[0]),
        crate::det_math::canon_f32(v[1]),
        crate::det_math::canon_f32(v[2]),
        crate::det_math::canon_f32(v[3]),
    ]
}

#[inline]
pub(crate) fn canon_attr4(kind: CustomAttrKind, v: [f32; 4]) -> [f32; 4] {
    match kind {
        CustomAttrKind::Vec4 => canon_rgba4(v),
        CustomAttrKind::Vec3 => [
            crate::det_math::canon_f32(v[0]),
            crate::det_math::canon_f32(v[1]),
            crate::det_math::canon_f32(v[2]),
            0.0,
        ],
        CustomAttrKind::Normal3 => {
            let n = Vec3::new(v[0] as f64, v[1] as f64, v[2] as f64);
            let nu = if n.len_sq() > 1e-24 { n.normalized() } else { Vec3::Z };
            [
                crate::det_math::canon_f32(nu.x as f32),
                crate::det_math::canon_f32(nu.y as f32),
                crate::det_math::canon_f32(nu.z as f32),
                0.0,
            ]
        }
    }
}

#[inline]
pub(crate) fn avg_attr4(kind: CustomAttrKind, vals: &[[f32; 4]]) -> [f32; 4] {
    if vals.is_empty() {
        return match kind {
            CustomAttrKind::Normal3 => [0.0, 0.0, 1.0, 0.0],
            _ => [0.0, 0.0, 0.0, 0.0],
        };
    }
    let inv = 1.0 / (vals.len() as f64);
    let mut sum = [0.0f64; 4];
    for v in vals {
        sum[0] += v[0] as f64;
        sum[1] += v[1] as f64;
        sum[2] += v[2] as f64;
        sum[3] += v[3] as f64;
    }
    let avg = [
        (sum[0] * inv) as f32,
        (sum[1] * inv) as f32,
        (sum[2] * inv) as f32,
        (sum[3] * inv) as f32,
    ];
    canon_attr4(kind, avg)
}

#[inline]
pub(crate) fn lerp_attr4(kind: CustomAttrKind, a: [f32; 4], b: [f32; 4], t: f64) -> [f32; 4] {
    let s = 1.0 - t;
    let out = [
        (a[0] as f64 * s + b[0] as f64 * t) as f32,
        (a[1] as f64 * s + b[1] as f64 * t) as f32,
        (a[2] as f64 * s + b[2] as f64 * t) as f32,
        (a[3] as f64 * s + b[3] as f64 * t) as f32,
    ];
    canon_attr4(kind, out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Face {
    pub verts: SmallVec<[usize; 4]>,
    pub lineage: LineageId,
    pub tags: SmallVec<[String; 2]>,
    pub op_id: u32,
    #[serde(default)]
    pub mat_id: u16,
    /// Per-face crease-angle override (0 = inherit `PolyMesh::smooth_angle_deg`,
    /// 1 = explicit flat, >= 2 = `(deg * 100).round() + 2` in `[0..=180]` degrees).
    #[serde(default)]
    pub crease_encode: u16,
    #[serde(default)]
    pub uvs: Vec<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub uvs2: Vec<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub normals: Vec<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub colors: Vec<[f32; 4]>,
    #[serde(default, skip_serializing)]
    pub part_group: u16,
    #[serde(default, skip_serializing)]
    pub weighted_flag: u8,
}

/// Encode an optional crease-angle threshold in degrees for compact per-face storage.
#[inline]
pub fn encode_crease_angle(angle_deg: Option<f64>) -> u16 {
    match angle_deg {
        None => 0,
        Some(deg) if !deg.is_finite() || deg <= 1e-4 => 1,
        Some(deg) => ((deg.clamp(0.0, 180.0) * 100.0).round() as u16).saturating_add(2),
    }
}

/// Decode a compact per-face crease-angle code relative to `mesh_default`.
#[inline]
pub fn decode_crease_angle(code: u16, mesh_default: Option<f64>) -> Option<f64> {
    match code {
        0 => mesh_default.filter(|d| d.is_finite() && *d > 1e-4),
        1 => None,
        c => Some((((c - 2) as f64) * 0.01).clamp(0.0, 180.0)),
    }
}

impl Face {
    pub fn new(verts: impl Into<SmallVec<[usize; 4]>>, lineage: LineageId, op_id: u32) -> Self {
        Self {
            verts: verts.into(),
            lineage,
            tags: SmallVec::new(),
            op_id,
            mat_id: 0,
            crease_encode: 0,
            uvs: Vec::new(),
            uvs2: Vec::new(),
            normals: Vec::new(),
            slot: None,
            colors: Vec::new(),
            part_group: 0,
            weighted_flag: 0,
        }
    }

    #[inline]
    pub fn effective_crease_deg(&self, mesh_default: Option<f64>) -> Option<f64> {
        decode_crease_angle(self.crease_encode, mesh_default)
    }

    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        let t = tag.into();
        if !self.tags.iter().any(|x| x == &t) {
            self.tags.push(t);
        }
        self
    }

    pub fn add_tag(&mut self, tag: impl Into<String>) {
        let t = tag.into();
        if !self.tags.iter().any(|x| x == &t) {
            self.tags.push(t);
        }
    }

    pub fn has_tag(&self, tag: &str) -> bool {
        self.tags.iter().any(|t| t == tag)
    }
}

/// Canonical undirected edge key (min_v, max_v).
#[inline]
pub fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

/// Adjacency index computed on demand for deterministic topological queries.
#[derive(Debug, Clone)]
pub struct EdgeAdjacency {
    /// Undirected edge -> list of incident face indices.
    pub edge_faces: BTreeMap<(usize, usize), SmallVec<[usize; 2]>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolyMesh {
    pub verts: Vec<Vec3>,
    pub faces: Vec<Face>,
    #[serde(default)]
    pub materials: Vec<Material>,
    #[serde(default)]
    pub smooth_angle_deg: Option<f64>,
    #[serde(default)]
    pub weighted_normals: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intents: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tip_frames: Vec<crate::nature::Frame>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baked_texture: Option<crate::bake::BakedTexture>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub custom_attrs: BTreeMap<String, CustomAttr>,
    #[serde(skip)]
    pub pivot: Option<Vec3>,
    #[serde(skip)]
    pub node_extras: ExtrasMap,
    #[serde(skip)]
    pub sockets: SocketMap,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sharp_edges: Vec<(usize, usize)>,
    #[serde(default, skip_serializing)]
    pub inverted_shell: bool,
    #[serde(default, skip_serializing)]
    pub allow_overlap: bool,
    #[cfg(not(target_arch = "wasm32"))]
    #[serde(default, skip_serializing)]
    pub imported_split_edges: u32,
    next_lineage: LineageId,
}

impl Default for PolyMesh {
    fn default() -> Self {
        Self::new()
    }
}

impl PolyMesh {
    pub fn new() -> Self {
        Self {
            verts: Vec::new(),
            faces: Vec::new(),
            materials: Vec::new(),
            smooth_angle_deg: None,
            weighted_normals: false,
            intents: Vec::new(),
            tip_frames: Vec::new(),
            baked_texture: None,
            custom_attrs: BTreeMap::new(),
            pivot: None,
            node_extras: Vec::new(),
            sockets: Vec::new(),
            sharp_edges: Vec::new(),
            inverted_shell: false,
            allow_overlap: false,
            #[cfg(not(target_arch = "wasm32"))]
            imported_split_edges: 0,
            next_lineage: 1,
        }
    }

    /// Record a canonical trimmed design-intent annotation (deduplicated, preserving insertion order).
    pub fn add_intent(&mut self, note: &str) {
        let trimmed = note.trim();
        if !trimmed.is_empty() && !self.intents.iter().any(|s| s == trimmed) {
            self.intents.push(trimmed.to_string());
        }
    }

    pub(crate) fn push_raw_face(&mut self, face: Face) {
        if face.lineage >= self.next_lineage {
            self.next_lineage = face.lineage.saturating_add(1);
        }
        self.faces.push(face);
    }

    /// Return true if any face carries per-corner linear `COLOR_0` RGBA values.
    #[inline]
    pub fn has_vertex_colors(&self) -> bool {
        self.faces
            .iter()
            .any(|f| !f.colors.is_empty() && f.colors.len() == f.verts.len())
    }

    /// Return true if any face carries secondary `TEXCOORD_1` UV coordinates.
    #[inline]
    pub fn has_uvs2(&self) -> bool {
        self.faces
            .iter()
            .any(|f| !f.uvs2.is_empty() && f.uvs2.len() == f.verts.len())
    }

    /// Return true if any face carries explicit per-corner shading normals.
    #[inline]
    pub fn has_explicit_normals(&self) -> bool {
        self.faces
            .iter()
            .any(|f| !f.normals.is_empty() && f.normals.len() == f.verts.len())
    }

    /// Assign an explicit material slot name to all faces or a selected subset without
    /// clobbering existing PBR material properties (`color`, `metallic`, `roughness`, `alpha`).
    pub fn assign_material_slot(
        &mut self,
        slot_name: &str,
        selected_faces: Option<&[usize]>,
    ) -> Result<(), String> {
        let trimmed = slot_name.trim();
        if trimmed.is_empty() {
            return Err("material_slot: slot name must not be empty".into());
        }
        match selected_faces {
            None => {
                for f in &mut self.faces {
                    f.slot = Some(trimmed.to_string());
                }
            }
            Some(sel) => {
                for &fi in sel {
                    if let Some(f) = self.faces.get_mut(fi) {
                        f.slot = Some(trimmed.to_string());
                    }
                }
            }
        }
        Ok(())
    }

    /// Assign linear `[r, g, b, a]` values (NO sRGB gamma conversion) to all faces or a selected subset.
    pub fn assign_vertex_color(&mut self, rgba: [f32; 4], selected_faces: Option<&[usize]>) {
        let c = canon_rgba4(rgba);
        match selected_faces {
            None => {
                for f in &mut self.faces {
                    f.colors = vec![c; f.verts.len()];
                }
            }
            Some(sel) => {
                for f in &mut self.faces {
                    if f.colors.len() != f.verts.len() {
                        f.colors = vec![[1.0, 1.0, 1.0, 1.0]; f.verts.len()];
                    }
                }
                for &fi in sel {
                    if let Some(f) = self.faces.get_mut(fi) {
                        f.colors = vec![c; f.verts.len()];
                    }
                }
            }
        }
    }

    /// Compute position-welded, area- and angle-weighted smooth unit vertex normals across ALL faces
    /// meeting at each spatial vertex (ignoring `crease`, UV, and material splits).
    /// Sums incident weighted normals in a reflection-invariant order so X-mirror pairs are 0-ULP symmetric.
    pub fn compute_welded_smooth_vertex_normals(&self) -> Vec<Vec3> {
        let nv = self.verts.len();
        if nv == 0 {
            return Vec::new();
        }
        let nf = self.faces.len();
        let face_n: Vec<Vec3> = (0..nf).map(|fi| self.face_normal(fi)).collect();
        let face_area: Vec<f64> = (0..nf).map(|fi| self.face_area(fi).max(1e-18)).collect();
        let (welded_pos, v_to_w) = self.welded_position_map(1e-8);
        let nw = welded_pos.len();
        let mut w_terms: Vec<SmallVec<[Vec3; 8]>> = vec![SmallVec::new(); nw];
        let mut w_fallback: Vec<Vec3> = vec![Vec3::ZERO; nw];

        for (fi, f) in self.faces.iter().enumerate() {
            let fnrm = face_n[fi];
            if fnrm.len_sq() < 1e-18 {
                continue;
            }
            let fa = face_area[fi];
            let k = f.verts.len();
            for ci in 0..k {
                let vi = f.verts[ci];
                if vi >= v_to_w.len() {
                    continue;
                }
                let wi = v_to_w[vi];
                if w_fallback[wi].len_sq() < 1e-18 {
                    w_fallback[wi] = fnrm;
                }
                let mut ang = 1.0;
                if k >= 3 {
                    let p = self.verts[vi];
                    let prev = self.verts[f.verts[(ci + k - 1) % k]];
                    let next = self.verts[f.verts[(ci + 1) % k]];
                    let e1 = (prev - p).normalized();
                    let e2 = (next - p).normalized();
                    ang = crate::det_math::acos(e1.dot(e2).clamp(-1.0, 1.0)).max(1e-4);
                }
                w_terms[wi].push(fnrm * (fa * ang));
            }
        }

        let mut w_norm = vec![Vec3::Z; nw];
        for wi in 0..nw {
            let terms = &mut w_terms[wi];
            if terms.is_empty() {
                continue;
            }
            // Reflection-invariant sort key so X-mirrored twin vertices sum in identical IEEE-754 order.
            terms.sort_unstable_by_key(|t| {
                (
                    crate::det_math::f64_total_key(t.y),
                    crate::det_math::f64_total_key(t.z),
                    crate::det_math::f64_total_key(t.x.abs()),
                )
            });
            let mut acc = Vec3::ZERO;
            for &t in terms.iter() {
                acc += t;
            }
            let n = if acc.len_sq() > 1e-24 {
                acc.normalized()
            } else if w_fallback[wi].len_sq() > 1e-18 {
                w_fallback[wi]
            } else {
                Vec3::Z
            };
            w_norm[wi] = Vec3::new(
                crate::det_math::canon_f64(n.x),
                crate::det_math::canon_f64(n.y),
                crate::det_math::canon_f64(n.z),
            );
        }

        (0..nv).map(|vi| w_norm[v_to_w[vi]]).collect()
    }

    /// Store position-welded, area-weighted smooth unit normals into a custom `VEC3` attribute
    /// (default DSL name `"_OUTLINE_NORMAL"`), ignoring hard-edge `crease` splits.
    pub fn compute_smooth_normals_attr(&mut self, attr_name: &str) -> Result<(), String> {
        validate_custom_attr_name(attr_name)?;
        if self.faces.is_empty() {
            return Err("smooth_normals: empty mesh".into());
        }
        let v_norms = self.compute_welded_smooth_vertex_normals();
        let corners: Vec<Vec<[f32; 4]>> = self
            .faces
            .iter()
            .map(|f| {
                f.verts
                    .iter()
                    .map(|&vi| {
                        let n = v_norms[vi];
                        [
                            crate::det_math::canon_f32(n.x as f32),
                            crate::det_math::canon_f32(n.y as f32),
                            crate::det_math::canon_f32(n.z as f32),
                            0.0,
                        ]
                    })
                    .collect()
            })
            .collect();
        self.custom_attrs.insert(
            attr_name.to_string(),
            CustomAttr {
                kind: CustomAttrKind::Normal3,
                corners,
            },
        );
        Ok(())
    }

    /// Store analytic outward unit normals of the proxy ellipsoid `(center, radius)` into a custom
    /// `VEC3` attribute (default DSL name `"_VOLUME_NORMAL"`).
    /// `n = normalize((p - center) / radius^2)` with welded-smooth fallback if `p == center`.
    pub fn compute_volume_normals_attr(
        &mut self,
        center: Vec3,
        radius: Vec3,
        attr_name: &str,
    ) -> Result<(), String> {
        validate_custom_attr_name(attr_name)?;
        if self.faces.is_empty() {
            return Err("volume_normals: empty mesh".into());
        }
        if !center.is_finite() || !radius.is_finite() {
            return Err("volume_normals: center and radius must be finite".into());
        }
        if radius.x <= 1e-9 || radius.y <= 1e-9 || radius.z <= 1e-9 {
            return Err("volume_normals: radius components must be strictly positive".into());
        }
        let rx2 = radius.x * radius.x;
        let ry2 = radius.y * radius.y;
        let rz2 = radius.z * radius.z;
        let mut fallback_smooth: Option<Vec<Vec3>> = None;
        let mut v_out = vec![[0.0f32; 4]; self.verts.len()];
        for (vi, &p) in self.verts.iter().enumerate() {
            let d = p - center;
            let g = Vec3::new(d.x / rx2, d.y / ry2, d.z / rz2);
            let n = if g.len_sq() > 1e-24 {
                g.normalized()
            } else {
                let fb = fallback_smooth.get_or_insert_with(|| self.compute_welded_smooth_vertex_normals());
                fb[vi]
            };
            v_out[vi] = [
                crate::det_math::canon_f32(n.x as f32),
                crate::det_math::canon_f32(n.y as f32),
                crate::det_math::canon_f32(n.z as f32),
                0.0,
            ];
        }
        let corners: Vec<Vec<[f32; 4]>> = self
            .faces
            .iter()
            .map(|f| f.verts.iter().map(|&vi| v_out[vi]).collect())
            .collect();
        self.custom_attrs.insert(
            attr_name.to_string(),
            CustomAttr {
                kind: CustomAttrKind::Normal3,
                corners,
            },
        );
        Ok(())
    }

    /// Assign a constant `Vec3`, `Normal3`, or `Vec4` custom vertex attribute across all or selected faces.
    pub fn assign_custom_attr(
        &mut self,
        attr_name: &str,
        kind: CustomAttrKind,
        val: [f32; 4],
        selected_faces: Option<&[usize]>,
    ) -> Result<(), String> {
        validate_custom_attr_name(attr_name)?;
        if self.faces.is_empty() {
            return Err("vattr: empty mesh".into());
        }
        let cv = canon_attr4(kind, val);
        let default_v = match kind {
            CustomAttrKind::Normal3 => [0.0, 0.0, 1.0, 0.0],
            _ => [0.0, 0.0, 0.0, 0.0],
        };
        let mut corners = if let Some(existing) = self.custom_attrs.get(attr_name) {
            if existing.kind == kind && existing.corners.len() == self.faces.len() {
                existing.corners.clone()
            } else {
                self.faces.iter().map(|f| vec![default_v; f.verts.len()]).collect()
            }
        } else {
            self.faces.iter().map(|f| vec![default_v; f.verts.len()]).collect()
        };
        match selected_faces {
            None => {
                for (fi, f) in self.faces.iter().enumerate() {
                    corners[fi] = vec![cv; f.verts.len()];
                }
            }
            Some(sel) => {
                for &fi in sel {
                    if let Some(f) = self.faces.get(fi) {
                        corners[fi] = vec![cv; f.verts.len()];
                    }
                }
            }
        }
        self.custom_attrs
            .insert(attr_name.to_string(), CustomAttr { kind, corners });
        Ok(())
    }

    /// Transfer blended normals from `proxy` via BVH nearest-triangle barycentric lookup.
    ///
    /// - When `attr` is `None`, writes explicit per-corner shading normals into `Face::normals`.
    /// - When `attr` is `Some(name)`, writes blended `Normal3` vectors into `custom_attrs[name]`.
    /// - `blend` in `0.0..=1.0` mixes `(1 - blend) * current + blend * proxy_normal`, renormalized.
    pub fn transfer_normals_from(
        &mut self,
        proxy: &PolyMesh,
        blend: f64,
        attr: Option<&str>,
        selected_faces: Option<&[usize]>,
    ) -> Result<(), String> {
        if self.faces.is_empty() || self.verts.is_empty() {
            return Err("transfer_normals: target mesh is empty".into());
        }
        if proxy.faces.is_empty() || proxy.verts.is_empty() {
            return Err("transfer_normals: proxy mesh is empty".into());
        }
        if !blend.is_finite() || !(0.0..=1.0).contains(&blend) {
            return Err(format!(
                "transfer_normals: blend must be finite in 0..=1 (got {blend})"
            ));
        }
        if let Some(name) = attr {
            validate_custom_attr_name(name)?;
        }
        let nf = self.faces.len();
        let targets: Vec<usize> = match selected_faces {
            None => (0..nf).collect(),
            Some(sel) => {
                for &fi in sel {
                    if fi >= nf {
                        return Err(format!(
                            "transfer_normals: face index {fi} out of bounds ({nf})"
                        ));
                    }
                }
                let mut sorted = sel.to_vec();
                sorted.sort_unstable();
                sorted.dedup();
                sorted
            }
        };
        if targets.is_empty() {
            return Ok(());
        }

        let Some(query) = crate::boolean::TriNormalQuery::build(proxy) else {
            return Err("transfer_normals: proxy mesh has no triangles".into());
        };
        let proxy_cn: Vec<Vec<Vec3>> = if proxy.has_custom_normals()
            || proxy.faces.iter().any(|f| f.crease_encode == 1)
        {
            proxy.compute_corner_normals()
        } else {
            let vn = proxy.compute_welded_smooth_vertex_normals();
            proxy
                .faces
                .iter()
                .map(|f| f.verts.iter().map(|&vi| vn[vi]).collect())
                .collect()
        };

        let mut cand = Vec::with_capacity(64);
        let sample_proxy = |p: Vec3, prefer_n: Vec3, cand: &mut Vec<u32>| -> Vec3 {
            let hit = query.nearest(p, prefer_n, cand);
            let fnrms = &proxy_cn[hit.fi];
            let na = fnrms[hit.cs[0]];
            let nb = fnrms[hit.cs[1]];
            let nc = fnrms[hit.cs[2]];
            let interp = na * hit.bary[0] + nb * hit.bary[1] + nc * hit.bary[2];
            if interp.len_sq() > 1e-24 {
                interp.normalized()
            } else {
                prefer_n
            }
        };

        match attr {
            None => {
                let base_cn = self.compute_corner_normals();
                for &fi in &targets {
                    let k = self.faces[fi].verts.len();
                    let mut out_n = Vec::with_capacity(k);
                    for ci in 0..k {
                        let vi = self.faces[fi].verts[ci];
                        let p = self.verts[vi];
                        let n0 = base_cn[fi][ci];
                        let np = sample_proxy(p, n0, &mut cand);
                        let mixed = n0 * (1.0 - blend) + np * blend;
                        let u = if mixed.len_sq() > 1e-24 {
                            mixed.normalized()
                        } else {
                            np
                        };
                        out_n.push([
                            crate::det_math::canon_f32(u.x as f32),
                            crate::det_math::canon_f32(u.y as f32),
                            crate::det_math::canon_f32(u.z as f32),
                        ]);
                    }
                    self.faces[fi].normals = out_n;
                }
            }
            Some(name) => {
                let base_ok = self.custom_attrs.get(name).is_some_and(|a| {
                    a.kind == CustomAttrKind::Normal3
                        && a.corners.len() == nf
                        && (0..nf).all(|fi| a.corners[fi].len() == self.faces[fi].verts.len())
                });
                let mut corners: Vec<Vec<[f32; 4]>> = if base_ok {
                    self.custom_attrs.get(name).unwrap().corners.clone()
                } else {
                    let vn = self.compute_welded_smooth_vertex_normals();
                    self.faces
                        .iter()
                        .map(|f| {
                            f.verts
                                .iter()
                                .map(|&vi| {
                                    let n = vn[vi];
                                    [
                                        crate::det_math::canon_f32(n.x as f32),
                                        crate::det_math::canon_f32(n.y as f32),
                                        crate::det_math::canon_f32(n.z as f32),
                                        0.0,
                                    ]
                                })
                                .collect()
                        })
                        .collect()
                };
                for &fi in &targets {
                    let f = &self.faces[fi];
                    for (ci, &vi) in f.verts.iter().enumerate() {
                        let p = self.verts[vi];
                        let cur = corners[fi][ci];
                        let n0_raw = Vec3::new(cur[0] as f64, cur[1] as f64, cur[2] as f64);
                        let n0 = if n0_raw.len_sq() > 1e-24 {
                            n0_raw.normalized()
                        } else {
                            self.face_normal(fi)
                        };
                        let np = sample_proxy(p, n0, &mut cand);
                        let mixed = n0 * (1.0 - blend) + np * blend;
                        let u = if mixed.len_sq() > 1e-24 {
                            mixed.normalized()
                        } else {
                            np
                        };
                        corners[fi][ci] = [
                            crate::det_math::canon_f32(u.x as f32),
                            crate::det_math::canon_f32(u.y as f32),
                            crate::det_math::canon_f32(u.z as f32),
                            0.0,
                        ];
                    }
                }
                self.custom_attrs.insert(
                    name.to_string(),
                    CustomAttr {
                        kind: CustomAttrKind::Normal3,
                        corners,
                    },
                );
            }
        }
        Ok(())
    }

    /// Set crease-angle split-normal threshold in degrees across all faces on this mesh.
    pub fn set_crease_angle(&mut self, angle_deg: Option<f64>, weighted: bool) {
        let clamped = angle_deg.map(|d| d.clamp(0.0, 180.0));
        self.smooth_angle_deg = clamped;
        self.weighted_normals = weighted && clamped.is_some();
        let code = encode_crease_angle(clamped);
        let wflag = if self.weighted_normals { 2 } else { 1 };
        for f in &mut self.faces {
            f.crease_encode = code;
            f.weighted_flag = wflag;
            f.part_group = 0;
        }
    }

    /// Force flat face normals across all faces on this mesh (preserving flatness across merges).
    pub fn set_flat_normals(&mut self) {
        self.smooth_angle_deg = None;
        self.weighted_normals = false;
        for f in &mut self.faces {
            f.crease_encode = 1;
            f.weighted_flag = 1;
            f.normals.clear();
        }
    }

    /// Return true if any face or mesh-level smoothing/crease-split normal setting is active.
    #[inline]
    pub fn has_custom_normals(&self) -> bool {
        self.smooth_angle_deg.is_some()
            || !self.sharp_edges.is_empty()
            || self.faces.iter().any(|f| {
                f.crease_encode >= 2
                    || (!f.normals.is_empty() && f.normals.len() == f.verts.len())
            })
    }

    /// Deterministic O(N log N) X-sorted position welding map (zero HashMaps).
    /// Returns `(unique_welded_positions, remap_from_vert_index)`.
    pub fn welded_position_map(&self, tol: f64) -> (Vec<Vec3>, Vec<usize>) {
        weld_positions_table(&self.verts, tol)
    }

    /// Compute per-face-corner shading normals using position-welded topological vertices
    /// and complete-linkage crease-angle smoothing groups (`dot(n1, n2) >= det_math::cos(crease_angle)`).
    /// Respects explicit `sharp_edges` seam splits and overrides with `Face::normals` when present.
    /// When no crease/smooth/sharp/explicit settings are active, returns exact flat face normals.
    pub fn compute_corner_normals(&self) -> Vec<Vec<Vec3>> {
        let nf = self.faces.len();
        let face_n: Vec<Vec3> = (0..nf)
            .map(|fi| {
                let n = self.face_normal(fi);
                Vec3::new(
                    crate::det_math::canon_f64(n.x),
                    crate::det_math::canon_f64(n.y),
                    crate::det_math::canon_f64(n.z),
                )
            })
            .collect();
        let has_smoothing = self.smooth_angle_deg.is_some()
            || self.faces.iter().any(|f| f.crease_encode >= 2);
        let mut out: Vec<Vec<Vec3>> = (0..nf)
            .map(|fi| vec![face_n[fi]; self.faces[fi].verts.len()])
            .collect();
        if !has_smoothing {
            for (fi, f) in self.faces.iter().enumerate() {
                if f.normals.len() == f.verts.len() {
                    for (ci, fnr) in f.normals.iter().enumerate() {
                        let v = Vec3::new(fnr[0] as f64, fnr[1] as f64, fnr[2] as f64);
                        let u = if v.len_sq() > 1e-24 { v.normalized() } else { face_n[fi] };
                        out[fi][ci] = Vec3::new(
                            crate::det_math::canon_f64(u.x),
                            crate::det_math::canon_f64(u.y),
                            crate::det_math::canon_f64(u.z),
                        );
                    }
                }
            }
            return out;
        }

        let face_cos: Vec<Option<f64>> = self
            .faces
            .iter()
            .map(|f| {
                f.effective_crease_deg(self.smooth_angle_deg).map(|deg| {
                    crate::det_math::cos(crate::det_math::to_radians(deg.clamp(0.0, 180.0)))
                })
            })
            .collect();
        let face_area: Vec<f64> = {
            let need_area = self.weighted_normals || self.faces.iter().any(|f| f.weighted_flag == 2);
            if need_area {
                (0..nf)
                    .map(|fi| {
                        let wf = self.faces[fi].weighted_flag;
                        let is_w = wf == 2 || (wf == 0 && self.weighted_normals);
                        if is_w { self.face_area(fi).max(1e-12) } else { 1.0 }
                    })
                    .collect()
            } else {
                vec![1.0; nf]
            }
        };

        let (welded_pos, v_to_w) = self.welded_position_map(1e-8);
        let nw = welded_pos.len();
        let mut welded_sharp: Vec<(usize, usize)> = Vec::new();
        if !self.sharp_edges.is_empty() {
            welded_sharp.reserve(self.sharp_edges.len());
            for &(u, v) in &self.sharp_edges {
                if u < v_to_w.len() && v < v_to_w.len() {
                    let wu = v_to_w[u];
                    let wv = v_to_w[v];
                    if wu != wv {
                        welded_sharp.push(edge_key(wu, wv));
                    }
                }
            }
            welded_sharp.sort_unstable();
            welded_sharp.dedup();
        }
        let mut w_corners: Vec<SmallVec<[(usize, usize); 8]>> = vec![SmallVec::new(); nw];
        for (fi, f) in self.faces.iter().enumerate() {
            for (ci, &vi) in f.verts.iter().enumerate() {
                if vi < v_to_w.len() {
                    w_corners[v_to_w[vi]].push((fi, ci));
                }
            }
        }

        let face_cent: Vec<Vec3> = (0..nf)
            .map(|fi| {
                let c = self.face_centroid(fi);
                Vec3::new(
                    crate::det_math::canon_f64(c.x),
                    crate::det_math::canon_f64(c.y),
                    crate::det_math::canon_f64(c.z),
                )
            })
            .collect();
        for (wi, corners_raw) in w_corners.iter().enumerate() {
            let m = corners_raw.len();
            if m <= 1 {
                continue;
            }
            // Sort incident corners purely by geometric key so part/face ordering never shifts tie-breaking.
            let mut corners: SmallVec<[(usize, usize); 8]> = corners_raw.clone();
            corners.sort_unstable_by(|&(fa, ca), &(fb, cb)| {
                let na = face_n[fa];
                let nb = face_n[fb];
                let pa = face_cent[fa];
                let pb = face_cent[fb];
                na.x.to_bits()
                    .cmp(&nb.x.to_bits())
                    .then_with(|| na.y.to_bits().cmp(&nb.y.to_bits()))
                    .then_with(|| na.z.to_bits().cmp(&nb.z.to_bits()))
                    .then_with(|| pa.x.to_bits().cmp(&pb.x.to_bits()))
                    .then_with(|| pa.y.to_bits().cmp(&pb.y.to_bits()))
                    .then_with(|| pa.z.to_bits().cmp(&pb.z.to_bits()))
                    .then_with(|| ca.cmp(&cb))
            });
            let mut weights: SmallVec<[f64; 8]> = SmallVec::with_capacity(m);
            for &(fi, ci) in &corners {
                let fv = &self.faces[fi].verts;
                let k = fv.len();
                let mut w = face_area[fi];
                if k >= 3 {
                    let p = self.verts[fv[ci]];
                    let prev = self.verts[fv[(ci + k - 1) % k]];
                    let next = self.verts[fv[(ci + 1) % k]];
                    let e1 = (prev - p).normalized();
                    let e2 = (next - p).normalized();
                    let ang = crate::det_math::acos(e1.dot(e2).clamp(-1.0, 1.0)).max(1e-4);
                    w *= ang;
                }
                weights.push(w);
            }

            // If sharp_edges exist, partition incident corners into fan components cut by sharp edges
            // so smoothing never leaks across explicit longitudinal crease seams.
            let mut fan_comp: SmallVec<[usize; 8]> = SmallVec::with_capacity(m);
            if welded_sharp.is_empty() {
                fan_comp.resize(m, 0);
            } else {
                let mut inc_edges: SmallVec<[(usize, usize); 8]> = SmallVec::with_capacity(m);
                for &(fi, ci) in &corners {
                    let fv = &self.faces[fi].verts;
                    let k = fv.len();
                    let wp = if k >= 2 { v_to_w[fv[(ci + k - 1) % k]] } else { wi };
                    let wn = if k >= 2 { v_to_w[fv[(ci + 1) % k]] } else { wi };
                    inc_edges.push((wp, wn));
                }
                let mut parent: SmallVec<[usize; 8]> = (0..m).collect();
                let find = |par: &mut [usize], mut x: usize| -> usize {
                    while par[x] != x {
                        par[x] = par[par[x]];
                        x = par[x];
                    }
                    x
                };
                for a in 0..m {
                    let ea = [inc_edges[a].0, inc_edges[a].1];
                    for b in (a + 1)..m {
                        let eb = [inc_edges[b].0, inc_edges[b].1];
                        let mut shares_smooth = false;
                        for &wa in &ea {
                            if wa != wi && (wa == eb[0] || wa == eb[1]) {
                                let ek = edge_key(wi, wa);
                                if welded_sharp.binary_search(&ek).is_err() {
                                    shares_smooth = true;
                                    break;
                                }
                            }
                        }
                        if shares_smooth {
                            let ra = find(&mut parent, a);
                            let rb = find(&mut parent, b);
                            if ra != rb {
                                if ra < rb { parent[rb] = ra; } else { parent[ra] = rb; }
                            }
                        }
                    }
                }
                for a in 0..m {
                    let r = find(&mut parent, a);
                    fan_comp.push(r);
                }
            }

            let mut groups: SmallVec<[SmallVec<[usize; 4]>; 4]> = SmallVec::new();
            for idx in 0..m {
                let (fi_a, _) = corners[idx];
                let na = face_n[fi_a];
                let fc_a = fan_comp[idx];
                let pg_a = self.faces[fi_a].part_group;
                let Some(cos_a) = face_cos[fi_a] else {
                    groups.push(SmallVec::from_slice(&[idx]));
                    continue;
                };
                let mut placed = false;
                for grp in &mut groups {
                    let compatible = grp.iter().all(|&b_idx| {
                        if fan_comp[b_idx] != fc_a {
                            return false;
                        }
                        let (fi_b, _) = corners[b_idx];
                        if self.faces[fi_b].part_group != pg_a {
                            return false;
                        }
                        let Some(cos_b) = face_cos[fi_b] else {
                            return false;
                        };
                        let thresh = cos_a.max(cos_b);
                        na.dot(face_n[fi_b]) >= thresh - 1e-6
                    });
                    if compatible {
                        grp.push(idx);
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    groups.push(SmallVec::from_slice(&[idx]));
                }
            }

            let mut terms: SmallVec<[Vec3; 8]> = SmallVec::new();
            for grp in &groups {
                terms.clear();
                for &idx in grp {
                    let (fi, _) = corners[idx];
                    terms.push(face_n[fi] * weights[idx]);
                }
                terms.sort_unstable_by(|a, b| {
                    a.y.to_bits()
                        .cmp(&b.y.to_bits())
                        .then_with(|| a.z.to_bits().cmp(&b.z.to_bits()))
                        .then_with(|| a.x.to_bits().cmp(&b.x.to_bits()))
                });
                let mut acc = Vec3::ZERO;
                for t in &terms {
                    acc += *t;
                }
                let raw_n = if acc.len_sq() > 1e-14 {
                    acc.normalized()
                } else {
                    face_n[corners[grp[0]].0]
                };
                let n = Vec3::new(
                    crate::det_math::canon_f64(raw_n.x),
                    crate::det_math::canon_f64(raw_n.y),
                    crate::det_math::canon_f64(raw_n.z),
                );
                for &idx in grp {
                    let (fi, ci) = corners[idx];
                    out[fi][ci] = n;
                }
            }
        }

        // Apply explicit per-corner shading normals (e.g. from transfer_normals(..., attr=None))
        for (fi, f) in self.faces.iter().enumerate() {
            if f.normals.len() == f.verts.len() {
                for (ci, fnr) in f.normals.iter().enumerate() {
                    let v = Vec3::new(fnr[0] as f64, fnr[1] as f64, fnr[2] as f64);
                    let u = if v.len_sq() > 1e-24 { v.normalized() } else { out[fi][ci] };
                    out[fi][ci] = Vec3::new(
                        crate::det_math::canon_f64(u.x),
                        crate::det_math::canon_f64(u.y),
                        crate::det_math::canon_f64(u.z),
                    );
                }
            }
        }
        out
    }

    /// Triangulate face `fi` returning local corner index triples `[ci0, ci1, ci2]` into `faces[fi].verts`.
    pub fn triangulate_face_corners(&self, fi: usize) -> Vec<[usize; 3]> {
        let f = &self.faces[fi];
        let n = f.verts.len();
        if n < 3 {
            return Vec::new();
        }
        if n == 3 {
            return vec![[0, 1, 2]];
        }
        self.triangulate_face(fi)
            .into_iter()
            .filter_map(|[a, b, c]| {
                Some([
                    f.verts.iter().position(|&vi| vi == a)?,
                    f.verts.iter().position(|&vi| vi == b)?,
                    f.verts.iter().position(|&vi| vi == c)?,
                ])
            })
            .collect()
    }

    /// Register a PBR material on this mesh (deduplicating by name/params) and return its material slot index.
    pub fn add_material(&mut self, mat: Material) -> u16 {
        if let Some(pos) = self.materials.iter().position(|m| m == &mat) {
            return pos as u16;
        }
        let idx = self.materials.len() as u16;
        self.materials.push(mat);
        idx
    }

    /// Assign a PBR material to all faces (or only faces matching `tag_filter` if `Some`).
    pub fn assign_material(&mut self, mat: Material, tag_filter: Option<&str>) {
        // Ensure slot 0 exists if we're assigning a subset of faces so untagged faces keep default
        if tag_filter.is_some() && self.materials.is_empty() {
            self.materials.push(Material::default());
        }
        let id = self.add_material(mat);
        for f in &mut self.faces {
            if tag_filter.map_or(true, |t| f.has_tag(t)) {
                f.mat_id = id;
            }
        }
    }

    pub fn alloc_lineage(&mut self) -> LineageId {
        let id = self.next_lineage;
        self.next_lineage += 1;
        id
    }

    pub fn add_vert(&mut self, p: Vec3) -> usize {
        let idx = self.verts.len();
        self.verts.push(p);
        idx
    }

    pub fn add_face(&mut self, verts: impl Into<SmallVec<[usize; 4]>>, op_id: u32, tag: Option<&str>) -> usize {
        let lid = self.alloc_lineage();
        let mut f = Face::new(verts, lid, op_id);
        if let Some(t) = tag {
            f.add_tag(t);
        }
        let idx = self.faces.len();
        self.faces.push(f);
        idx
    }

    pub fn add_face_with_tags(
        &mut self,
        verts: impl Into<SmallVec<[usize; 4]>>,
        op_id: u32,
        lineage: Option<LineageId>,
        tags: &[String],
    ) -> usize {
        let lid = lineage.unwrap_or_else(|| self.alloc_lineage());
        let mut f = Face::new(verts, lid, op_id);
        for t in tags {
            f.add_tag(t.clone());
        }
        let idx = self.faces.len();
        self.faces.push(f);
        idx
    }

    pub fn tag_all_faces(&mut self, tag: &str) {
        for f in &mut self.faces {
            f.add_tag(tag);
        }
    }

    pub fn aabb(&self) -> Aabb {
        let mut bb = Aabb::empty();
        for &v in &self.verts {
            bb.include(v);
        }
        bb
    }

    /// Newell's method for robust polygon normal (origin-shifted for far-origin invariance).
    pub fn face_normal(&self, fi: usize) -> Vec3 {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        if n < 3 {
            return Vec3::ZERO;
        }
        let p0 = self.verts[fv[0]];
        let mut norm = Vec3::ZERO;
        for i in 0..n {
            let a = self.verts[fv[i]] - p0;
            let b = self.verts[fv[(i + 1) % n]] - p0;
            norm.x += (a.y - b.y) * (a.z + b.z);
            norm.y += (a.z - b.z) * (a.x + b.x);
            norm.z += (a.x - b.x) * (a.y + b.y);
        }
        norm.normalized()
    }

    pub fn face_area(&self, fi: usize) -> f64 {
        let fv = &self.faces[fi].verts;
        if fv.len() < 3 {
            return 0.0;
        }
        let mut area_vec = Vec3::ZERO;
        let v0 = self.verts[fv[0]];
        for i in 1..(fv.len() - 1) {
            let e1 = self.verts[fv[i]] - v0;
            let e2 = self.verts[fv[i + 1]] - v0;
            area_vec = area_vec + e1.cross(e2);
        }
        0.5 * area_vec.len()
    }

    pub fn face_centroid(&self, fi: usize) -> Vec3 {
        let fv = &self.faces[fi].verts;
        if fv.is_empty() {
            return Vec3::ZERO;
        }
        let mut sum = Vec3::ZERO;
        for &vi in fv {
            sum = sum + self.verts[vi];
        }
        sum / (fv.len() as f64)
    }

    pub fn build_adjacency(&self) -> EdgeAdjacency {
        let mut edge_faces: BTreeMap<(usize, usize), SmallVec<[usize; 2]>> = BTreeMap::new();
        for (fi, f) in self.faces.iter().enumerate() {
            let n = f.verts.len();
            for i in 0..n {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % n];
                if u == v {
                    continue;
                }
                edge_faces.entry(edge_key(u, v)).or_default().push(fi);
            }
        }
        EdgeAdjacency { edge_faces }
    }

    /// Dihedral angle (in radians, 0 = coplanar, pi/2 = 90deg corner) between two incident faces.
    pub fn dihedral_angle(&self, f0: usize, f1: usize) -> f64 {
        let n0 = self.face_normal(f0);
        let n1 = self.face_normal(f1);
        let d = n0.dot(n1).clamp(-1.0, 1.0);
        crate::det_math::acos(d)
    }

    /// Triangulate a single face using fan (for convex) or ear-clipping (for concave n-gons).
    pub fn triangulate_face(&self, fi: usize) -> SmallVec<[[usize; 3]; 2]> {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        let mut out = SmallVec::new();
        if n < 3 {
            return out;
        }
        if n == 3 {
            out.push([fv[0], fv[1], fv[2]]);
            return out;
        }
        if n == 4 {
            // Split along shorter diagonal to avoid sliver triangles on quads
            let d02 = (self.verts[fv[0]] - self.verts[fv[2]]).len_sq();
            let d13 = (self.verts[fv[1]] - self.verts[fv[3]]).len_sq();
            if d02 <= d13 {
                out.push([fv[0], fv[1], fv[2]]);
                out.push([fv[0], fv[2], fv[3]]);
            } else {
                out.push([fv[1], fv[2], fv[3]]);
                out.push([fv[1], fv[3], fv[0]]);
            }
            return out;
        }

        // General ear-clipping projected onto face normal plane
        let normal = self.face_normal(fi);
        if normal.len_sq() < 1e-18 {
            return out;
        }
        let u_axis = if normal.x.abs() < 0.9 {
            normal.cross(Vec3::X).normalized()
        } else {
            normal.cross(Vec3::Y).normalized()
        };
        let v_axis = normal.cross(u_axis).normalized();
        let origin = self.verts[fv[0]];

        let proj = |vi: usize| -> (f64, f64) {
            let d = self.verts[vi] - origin;
            (d.dot(u_axis), d.dot(v_axis))
        };

        let mut poly: Vec<usize> = fv.iter().copied().collect();
        let mut guard = poly.len() * poly.len() + 10;
        while poly.len() > 3 && guard > 0 {
            guard -= 1;
            let m = poly.len();
            let mut best_idx: Option<usize> = None;
            let mut best_q = -1.0f64;
            for i in 0..m {
                let prev = poly[(i + m - 1) % m];
                let curr = poly[i];
                let next = poly[(i + 1) % m];
                let a = proj(prev);
                let b = proj(curr);
                let c = proj(next);
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross <= 1e-12 {
                    continue;
                }
                let mut any_inside = false;
                for j in 0..m {
                    let vj = poly[j];
                    if vj == prev || vj == curr || vj == next {
                        continue;
                    }
                    if point_in_tri_2d(proj(vj), a, b, c) {
                        any_inside = true;
                        break;
                    }
                }
                if !any_inside {
                    let perim2 = (b.0 - a.0).powi(2)
                        + (b.1 - a.1).powi(2)
                        + (c.0 - b.0).powi(2)
                        + (c.1 - b.1).powi(2)
                        + (a.0 - c.0).powi(2)
                        + (a.1 - c.1).powi(2);
                    let q = crate::det_math::canon_f64(cross / perim2.max(1e-30));
                    if q > best_q {
                        best_q = q;
                        best_idx = Some(i);
                    }
                }
            }
            if let Some(i) = best_idx {
                let prev = poly[(i + m - 1) % m];
                let curr = poly[i];
                let next = poly[(i + 1) % m];
                out.push([prev, curr, next]);
                poly.remove(i);
            } else {
                // Fallback fan if polygon is slightly non-planar
                for i in 1..(poly.len() - 1) {
                    out.push([poly[0], poly[i], poly[i + 1]]);
                }
                poly.clear();
                break;
            }
        }
        if poly.len() == 3 {
            out.push([poly[0], poly[1], poly[2]]);
        }
        out
    }

    pub fn triangulated(&self) -> PolyMesh {
        let mut out = PolyMesh::new();
        out.verts = self.verts.clone();
        out.materials = self.materials.clone();
        out.smooth_angle_deg = self.smooth_angle_deg;
        out.weighted_normals = self.weighted_normals;
        out.intents = self.intents.clone();
        out.tip_frames = self.tip_frames.clone();
        out.sharp_edges = self.sharp_edges.clone();
        out.inverted_shell = self.inverted_shell;
        out.allow_overlap = self.allow_overlap;
        #[cfg(not(target_arch = "wasm32"))]
        {
            out.imported_split_edges = self.imported_split_edges;
        }
        out.next_lineage = self.next_lineage;
        let mut custom_out = empty_custom_attrs_like(&self.custom_attrs, 0);
        for (fi, f) in self.faces.iter().enumerate() {
            let has_uvs = f.uvs.len() == f.verts.len();
            let has_uvs2 = f.uvs2.len() == f.verts.len();
            let has_nrms = f.normals.len() == f.verts.len();
            let has_cols = f.colors.len() == f.verts.len();
            for tri in self.triangulate_face_corners(fi) {
                let tv: SmallVec<[usize; 4]> =
                    SmallVec::from_slice(&[f.verts[tri[0]], f.verts[tri[1]], f.verts[tri[2]]]);
                let mut nf = Face::new(tv, f.lineage, f.op_id);
                nf.tags = f.tags.clone();
                nf.mat_id = f.mat_id;
                nf.crease_encode = f.crease_encode;
                nf.slot = f.slot.clone();
                if has_uvs {
                    nf.uvs = vec![f.uvs[tri[0]], f.uvs[tri[1]], f.uvs[tri[2]]];
                }
                if has_uvs2 {
                    nf.uvs2 = vec![f.uvs2[tri[0]], f.uvs2[tri[1]], f.uvs2[tri[2]]];
                }
                if has_nrms {
                    nf.normals = vec![f.normals[tri[0]], f.normals[tri[1]], f.normals[tri[2]]];
                }
                if has_cols {
                    nf.colors = vec![f.colors[tri[0]], f.colors[tri[1]], f.colors[tri[2]]];
                }
                for (name, dst) in &mut custom_out {
                    let src = &self.custom_attrs[name];
                    if fi < src.corners.len() && src.corners[fi].len() == f.verts.len() {
                        dst.corners.push(vec![
                            src.corners[fi][tri[0]],
                            src.corners[fi][tri[1]],
                            src.corners[fi][tri[2]],
                        ]);
                    } else {
                        let def_v = if src.kind == CustomAttrKind::Normal3 {
                            [0.0, 0.0, 1.0, 0.0]
                        } else {
                            [0.0, 0.0, 0.0, 0.0]
                        };
                        dst.corners.push(vec![def_v; 3]);
                    }
                }
                out.faces.push(nf);
            }
        }
        out.custom_attrs = custom_out;
        out
    }

    pub fn translate(&mut self, delta: Vec3) {
        for v in &mut self.verts {
            *v = *v + delta;
        }
        for tf in &mut self.tip_frames {
            tf.translate(delta);
        }
        if let Some(ref mut p) = self.pivot {
            *p = *p + delta;
        }
        for (_, sock) in &mut self.sockets {
            sock.position = sock.position + delta;
        }
    }

    pub fn scale(&mut self, s: Vec3) {
        for v in &mut self.verts {
            v.x *= s.x;
            v.y *= s.y;
            v.z *= s.z;
        }
        for tf in &mut self.tip_frames {
            tf.scale_nonuniform(s);
        }
        if let Some(ref mut p) = self.pivot {
            p.x *= s.x;
            p.y *= s.y;
            p.z *= s.z;
        }
        for (_, sock) in &mut self.sockets {
            sock.position.x *= s.x;
            sock.position.y *= s.y;
            sock.position.z *= s.z;
        }
        // Transform stored explicit shading normals and custom normal attributes via inverse-transpose
        let inv_x = if s.x.abs() > 1e-12 { 1.0 / s.x } else { 1.0 };
        let inv_y = if s.y.abs() > 1e-12 { 1.0 / s.y } else { 1.0 };
        let inv_z = if s.z.abs() > 1e-12 { 1.0 / s.z } else { 1.0 };
        for f in &mut self.faces {
            for c in &mut f.normals {
                let n = Vec3::new(
                    (c[0] as f64) * inv_x,
                    (c[1] as f64) * inv_y,
                    (c[2] as f64) * inv_z,
                );
                let nu = if n.len_sq() > 1e-24 { n.normalized() } else { Vec3::Z };
                *c = [
                    crate::det_math::canon_f32(nu.x as f32),
                    crate::det_math::canon_f32(nu.y as f32),
                    crate::det_math::canon_f32(nu.z as f32),
                ];
            }
        }
        for attr in self.custom_attrs.values_mut() {
            if attr.kind == CustomAttrKind::Normal3 {
                for face_vals in &mut attr.corners {
                    for c in face_vals.iter_mut() {
                        let n = Vec3::new(
                            (c[0] as f64) * inv_x,
                            (c[1] as f64) * inv_y,
                            (c[2] as f64) * inv_z,
                        );
                        let nu = if n.len_sq() > 1e-24 { n.normalized() } else { Vec3::Z };
                        *c = [
                            crate::det_math::canon_f32(nu.x as f32),
                            crate::det_math::canon_f32(nu.y as f32),
                            crate::det_math::canon_f32(nu.z as f32),
                            0.0,
                        ];
                    }
                }
            }
        }
        // Flip winding if odd number of negative scale axes
        if s.x * s.y * s.z < 0.0 {
            self.flip_winding();
        }
    }

    pub fn rotate_deg(&mut self, rx: f64, ry: f64, rz: f64) {
        for v in &mut self.verts {
            *v = v.rotate_euler_xyz_deg(rx, ry, rz);
        }
        for tf in &mut self.tip_frames {
            tf.rotate_deg(rx, ry, rz);
        }
        if let Some(ref mut p) = self.pivot {
            *p = p.rotate_euler_xyz_deg(rx, ry, rz);
        }
        for (_, sock) in &mut self.sockets {
            sock.position = sock.position.rotate_euler_xyz_deg(rx, ry, rz);
            sock.rotation_deg = sock.rotation_deg + Vec3::new(rx, ry, rz);
        }
        let rad_x = crate::det_math::to_radians(rx);
        let rad_y = crate::det_math::to_radians(ry);
        let rad_z = crate::det_math::to_radians(rz);
        for f in &mut self.faces {
            for c in &mut f.normals {
                let n = Vec3::new(c[0] as f64, c[1] as f64, c[2] as f64)
                    .rotate_x(rad_x)
                    .rotate_y(rad_y)
                    .rotate_z(rad_z);
                let nu = if n.len_sq() > 1e-24 { n.normalized() } else { Vec3::Z };
                *c = [
                    crate::det_math::canon_f32(nu.x as f32),
                    crate::det_math::canon_f32(nu.y as f32),
                    crate::det_math::canon_f32(nu.z as f32),
                ];
            }
        }
        for attr in self.custom_attrs.values_mut() {
            if attr.kind == CustomAttrKind::Normal3 {
                for face_vals in &mut attr.corners {
                    for c in face_vals.iter_mut() {
                        let n = Vec3::new(c[0] as f64, c[1] as f64, c[2] as f64)
                            .rotate_x(rad_x)
                            .rotate_y(rad_y)
                            .rotate_z(rad_z);
                        let nu = if n.len_sq() > 1e-24 { n.normalized() } else { Vec3::Z };
                        *c = [
                            crate::det_math::canon_f32(nu.x as f32),
                            crate::det_math::canon_f32(nu.y as f32),
                            crate::det_math::canon_f32(nu.z as f32),
                            0.0,
                        ];
                    }
                }
            }
        }
    }

    /// Rotate mesh geometry, normals, pivot, tip frames, and sockets by Euler XYZ degrees around `pivot`.
    /// When `pivot` is the world origin, delegates directly to [`Self::rotate_deg`] for exact parity.
    pub fn rotate_around_deg(&mut self, rx: f64, ry: f64, rz: f64, pivot: Vec3) {
        if pivot.len_sq() > 1e-24 {
            self.translate(-pivot);
            self.rotate_deg(rx, ry, rz);
            self.translate(pivot);
        } else {
            self.rotate_deg(rx, ry, rz);
        }
    }

    pub fn flip_winding(&mut self) {
        for f in &mut self.faces {
            f.verts.reverse();
            if !f.uvs.is_empty() {
                f.uvs.reverse();
            }
            if !f.uvs2.is_empty() {
                f.uvs2.reverse();
            }
            if !f.normals.is_empty() {
                f.normals.reverse();
            }
            if !f.colors.is_empty() {
                f.colors.reverse();
            }
        }
        for attr in self.custom_attrs.values_mut() {
            for face_vals in &mut attr.corners {
                face_vals.reverse();
            }
        }
    }

    pub fn signed_volume(&self) -> f64 {
        let bb = self.aabb();
        let p0 = if bb.is_valid() { bb.center() } else { Vec3::ZERO };
        let mut vol6 = 0.0;
        for fi in 0..self.faces.len() {
            for [a, b, c] in self.triangulate_face(fi) {
                let va = self.verts[a] - p0;
                let vb = self.verts[b] - p0;
                let vc = self.verts[c] - p0;
                vol6 += va.dot(vb.cross(vc));
            }
        }
        vol6 / 6.0
    }

    #[inline]
    pub(crate) fn copy_flags_from(&mut self, src: &PolyMesh) {
        self.inverted_shell |= src.inverted_shell;
        self.allow_overlap |= src.allow_overlap;
    }

    pub fn ensure_outward_winding(&mut self) -> bool {
        if !self.inverted_shell && self.signed_volume() < 0.0 {
            self.flip_winding();
            true
        } else {
            false
        }
    }

    /// Weld duplicate vertices within `tol` using a deterministic O(N log N) X-sorted spatial sweep
    /// (zero HashMaps, zero per-cell heap allocations), drop degenerate faces, and compact vertices.
    pub fn weld_and_clean(&mut self, tol: f64) {
        if self.verts.is_empty() {
            return;
        }
        let (new_verts, remap) = weld_positions_table(&self.verts, tol);
        self.verts = new_verts;
        let orig_attrs = std::mem::take(&mut self.custom_attrs);
        let mut new_attrs = empty_custom_attrs_like(&orig_attrs, self.faces.len());
        let mut clean_faces: Vec<Face> = Vec::with_capacity(self.faces.len());
        for (orig_fi, mut f) in self.faces.drain(..).enumerate() {
            let mut dedup: SmallVec<[usize; 4]> = SmallVec::new();
            let mut kept_ci: SmallVec<[usize; 4]> = SmallVec::new();
            for (ci, &vi) in f.verts.iter().enumerate() {
                let nvi = remap[vi];
                if dedup.last().copied() != Some(nvi) {
                    dedup.push(nvi);
                    kept_ci.push(ci);
                }
            }
            if dedup.len() > 1 && dedup.first() == dedup.last() {
                dedup.pop();
                kept_ci.pop();
            }
            if dedup.len() < 3 {
                continue;
            }
            let orig_len = f.verts.len();
            if f.uvs.len() == orig_len {
                f.uvs = kept_ci.iter().map(|&ci| f.uvs[ci]).collect();
            } else {
                f.uvs.clear();
            }
            if f.uvs2.len() == orig_len {
                f.uvs2 = kept_ci.iter().map(|&ci| f.uvs2[ci]).collect();
            } else {
                f.uvs2.clear();
            }
            if f.normals.len() == orig_len {
                f.normals = kept_ci.iter().map(|&ci| f.normals[ci]).collect();
            } else {
                f.normals.clear();
            }
            if f.colors.len() == orig_len {
                f.colors = kept_ci.iter().map(|&ci| f.colors[ci]).collect();
            } else {
                f.colors.clear();
            }
            f.verts = dedup;
            let v0 = self.verts[f.verts[0]];
            let mut area2 = Vec3::ZERO;
            for k in 1..(f.verts.len() - 1) {
                area2 = area2 + (self.verts[f.verts[k]] - v0).cross(self.verts[f.verts[k + 1]] - v0);
            }
            if area2.len_sq() > 1e-24 {
                for (name, dst) in &mut new_attrs {
                    let src = &orig_attrs[name];
                    if orig_fi < src.corners.len() && src.corners[orig_fi].len() == orig_len {
                        dst.corners.push(kept_ci.iter().map(|&ci| src.corners[orig_fi][ci]).collect());
                    } else {
                        let def_v = if src.kind == CustomAttrKind::Normal3 {
                            [0.0, 0.0, 1.0, 0.0]
                        } else {
                            [0.0, 0.0, 0.0, 0.0]
                        };
                        dst.corners.push(vec![def_v; f.verts.len()]);
                    }
                }
                clean_faces.push(f);
            }
        }
        self.faces = clean_faces;
        self.custom_attrs = new_attrs;
        if !self.sharp_edges.is_empty() {
            let mut se: Vec<(usize, usize)> = self
                .sharp_edges
                .iter()
                .filter_map(|&(u, v)| {
                    if u < remap.len() && v < remap.len() {
                        let ru = remap[u];
                        let rv = remap[v];
                        if ru != rv {
                            return Some(edge_key(ru, rv));
                        }
                    }
                    None
                })
                .collect();
            se.sort_unstable();
            se.dedup();
            self.sharp_edges = se;
        }
        self.compact_unused_verts();
    }

    pub fn compact_unused_verts(&mut self) {
        let mut used = vec![false; self.verts.len()];
        for f in &self.faces {
            for &vi in &f.verts {
                if vi < used.len() {
                    used[vi] = true;
                }
            }
        }
        let mut remap = vec![usize::MAX; self.verts.len()];
        let mut new_verts = Vec::with_capacity(self.verts.len());
        for (i, &u) in used.iter().enumerate() {
            if u {
                remap[i] = new_verts.len();
                new_verts.push(self.verts[i]);
            }
        }
        self.verts = new_verts;
        for f in &mut self.faces {
            for vi in &mut f.verts {
                *vi = remap[*vi];
            }
        }
        if !self.sharp_edges.is_empty() {
            let mut se: Vec<(usize, usize)> = self
                .sharp_edges
                .iter()
                .filter_map(|&(u, v)| {
                    if u < remap.len() && v < remap.len() {
                        let ru = remap[u];
                        let rv = remap[v];
                        if ru != usize::MAX && rv != usize::MAX && ru != rv {
                            return Some(edge_key(ru, rv));
                        }
                    }
                    None
                })
                .collect();
            se.sort_unstable();
            se.dedup();
            self.sharp_edges = se;
        }
    }

    /// Merge another mesh's geometry, materials, and crease settings into self (disjoint append, no boolean).
    pub fn append_mesh(&mut self, other: &PolyMesh) {
        let self_had_faces = !self.faces.is_empty();
        let self_max_pg = self.faces.iter().map(|f| f.part_group).max().unwrap_or(0);
        let pg_offset = if self_had_faces { self_max_pg.saturating_add(1) } else { 0 };
        let self_wflag = if self.weighted_normals { 2u8 } else { 1u8 };
        let other_wflag = if other.weighted_normals { 2u8 } else { 1u8 };
        if self.faces.is_empty() && self.smooth_angle_deg.is_none() && other.smooth_angle_deg.is_some() {
            self.smooth_angle_deg = other.smooth_angle_deg;
            self.weighted_normals = other.weighted_normals;
        } else if self.smooth_angle_deg != other.smooth_angle_deg || self.weighted_normals != other.weighted_normals {
            if let Some(ang) = self.smooth_angle_deg {
                let code = encode_crease_angle(Some(ang));
                for f in &mut self.faces {
                    if f.crease_encode == 0 {
                        f.crease_encode = code;
                    }
                    if f.weighted_flag == 0 {
                        f.weighted_flag = self_wflag;
                    }
                }
            }
        }

        let self_has_col = self.has_vertex_colors();
        let other_has_col = other.has_vertex_colors();
        if self_has_col || other_has_col {
            for f in &mut self.faces {
                if f.colors.len() != f.verts.len() {
                    f.colors = vec![[1.0, 1.0, 1.0, 1.0]; f.verts.len()];
                }
            }
        }
        let self_has_uv2 = self.has_uvs2();
        let other_has_uv2 = other.has_uvs2();
        if self_has_uv2 || other_has_uv2 {
            for f in &mut self.faces {
                if f.uvs2.len() != f.verts.len() {
                    f.uvs2 = vec![[0.0, 0.0]; f.verts.len()];
                }
            }
        }
        let self_has_nrm = self.has_explicit_normals();
        let other_has_nrm = other.has_explicit_normals();
        let merge_nrms = self_has_nrm || other_has_nrm;
        if merge_nrms && self.faces.iter().any(|f| f.normals.len() != f.verts.len()) {
            let cn = self.compute_corner_normals();
            for (fi, f) in self.faces.iter_mut().enumerate() {
                if f.normals.len() != f.verts.len() {
                    f.normals = cn[fi]
                        .iter()
                        .map(|n| {
                            [
                                crate::det_math::canon_f32(n.x as f32),
                                crate::det_math::canon_f32(n.y as f32),
                                crate::det_math::canon_f32(n.z as f32),
                            ]
                        })
                        .collect();
                }
            }
        }
        let other_cn_fallback = if merge_nrms && other.faces.iter().any(|f| f.normals.len() != f.verts.len()) {
            other.compute_corner_normals()
        } else {
            Vec::new()
        };

        // Union custom vertex attributes deterministically via BTreeMap keys.
        let mut all_attr_keys: Vec<(String, CustomAttrKind)> = Vec::new();
        for (k, a) in &self.custom_attrs {
            all_attr_keys.push((k.clone(), a.kind));
        }
        for (k, a) in &other.custom_attrs {
            if !self.custom_attrs.contains_key(k) {
                all_attr_keys.push((k.clone(), a.kind));
            }
        }
        let need_self_smooth = all_attr_keys
            .iter()
            .any(|(k, kind)| !self.custom_attrs.contains_key(k) && *kind == CustomAttrKind::Normal3);
        let need_other_smooth = all_attr_keys
            .iter()
            .any(|(k, kind)| !other.custom_attrs.contains_key(k) && *kind == CustomAttrKind::Normal3);
        let self_smooth = if need_self_smooth {
            self.compute_welded_smooth_vertex_normals()
        } else {
            Vec::new()
        };
        let other_smooth = if need_other_smooth {
            other.compute_welded_smooth_vertex_normals()
        } else {
            Vec::new()
        };
        for (k, kind) in &all_attr_keys {
            if !self.custom_attrs.contains_key(k) {
                let corners: Vec<Vec<[f32; 4]>> = self
                    .faces
                    .iter()
                    .map(|f| {
                        f.verts
                            .iter()
                            .map(|&vi| {
                                if *kind == CustomAttrKind::Normal3 {
                                    let n = self_smooth[vi];
                                    [
                                        crate::det_math::canon_f32(n.x as f32),
                                        crate::det_math::canon_f32(n.y as f32),
                                        crate::det_math::canon_f32(n.z as f32),
                                        0.0,
                                    ]
                                } else {
                                    [0.0, 0.0, 0.0, 0.0]
                                }
                            })
                            .collect()
                    })
                    .collect();
                self.custom_attrs
                    .insert(k.clone(), CustomAttr { kind: *kind, corners });
            }
        }

        let offset = self.verts.len();
        self.verts.extend_from_slice(&other.verts);
        let mat_remap: Vec<u16> = if other.materials.is_empty() {
            if self.materials.is_empty() {
                Vec::new()
            } else {
                vec![self.add_material(Material::default())]
            }
        } else {
            if self.materials.is_empty() && !self.faces.is_empty() {
                self.materials.push(Material::default());
            }
            other.materials.iter().map(|m| self.add_material(m.clone())).collect()
        };
        let other_default_code = if other.smooth_angle_deg != self.smooth_angle_deg {
            if other.smooth_angle_deg.is_some() {
                encode_crease_angle(other.smooth_angle_deg)
            } else {
                1
            }
        } else {
            0
        };
        for (other_fi, f) in other.faces.iter().enumerate() {
            let mut nf = f.clone();
            if (self_has_col || other_has_col) && nf.colors.len() != nf.verts.len() {
                nf.colors = vec![[1.0, 1.0, 1.0, 1.0]; nf.verts.len()];
            }
            if (self_has_uv2 || other_has_uv2) && nf.uvs2.len() != nf.verts.len() {
                nf.uvs2 = vec![[0.0, 0.0]; nf.verts.len()];
            }
            if merge_nrms && nf.normals.len() != nf.verts.len() {
                nf.normals = other_cn_fallback[other_fi]
                    .iter()
                    .map(|n| {
                        [
                            crate::det_math::canon_f32(n.x as f32),
                            crate::det_math::canon_f32(n.y as f32),
                            crate::det_math::canon_f32(n.z as f32),
                        ]
                    })
                    .collect();
            }
            for (k, kind) in &all_attr_keys {
                let dst = self.custom_attrs.get_mut(k).unwrap();
                if let Some(src) = other.custom_attrs.get(k) {
                    if other_fi < src.corners.len() && src.corners[other_fi].len() == f.verts.len() {
                        dst.corners.push(src.corners[other_fi].clone());
                        continue;
                    }
                }
                let fallback: Vec<[f32; 4]> = f
                    .verts
                    .iter()
                    .map(|&vi| {
                        if *kind == CustomAttrKind::Normal3 {
                            let n = other_smooth[vi];
                            [
                                crate::det_math::canon_f32(n.x as f32),
                                crate::det_math::canon_f32(n.y as f32),
                                crate::det_math::canon_f32(n.z as f32),
                                0.0,
                            ]
                        } else {
                            [0.0, 0.0, 0.0, 0.0]
                        }
                    })
                    .collect();
                dst.corners.push(fallback);
            }
            for vi in &mut nf.verts {
                *vi += offset;
            }
            if !mat_remap.is_empty() {
                nf.mat_id = mat_remap.get(nf.mat_id as usize).copied().unwrap_or(0);
            }
            if nf.crease_encode == 0 && other_default_code != 0 {
                nf.crease_encode = other_default_code;
            }
            if nf.weighted_flag == 0 {
                nf.weighted_flag = other_wflag;
            }
            nf.part_group = nf.part_group.saturating_add(pg_offset);
            nf.lineage = self.alloc_lineage();
            self.faces.push(nf);
        }
        if !self_had_faces && self.pivot.is_none() {
            self.pivot = other.pivot;
        }
        for (k, v) in &other.node_extras {
            extras_insert_if_absent(&mut self.node_extras, k, v);
        }
        for (k, v) in &other.sockets {
            sockets_insert_if_absent(&mut self.sockets, k, v);
        }
        self.baked_texture = None;
        self.inverted_shell |= other.inverted_shell;
        self.allow_overlap |= other.allow_overlap;
        for s in &other.intents {
            self.add_intent(s);
        }
        self.tip_frames.extend_from_slice(&other.tip_frames);
        if !other.sharp_edges.is_empty() {
            for &(u, v) in &other.sharp_edges {
                self.sharp_edges.push(edge_key(u + offset, v + offset));
            }
            self.sharp_edges.sort_unstable();
            self.sharp_edges.dedup();
        }
    }

    /// Fast non-boolean mesh join preserving materials, UVs, crease normals, tags, and intent metadata.
    pub fn join_meshes(meshes: &[PolyMesh]) -> Result<PolyMesh, String> {
        let Some((first, rest)) = meshes.split_first() else {
            return Err("join requires at least 1 mesh".into());
        };
        let mut combined = first.clone();
        if !rest.is_empty() {
            for m in rest {
                combined.append_mesh(m);
            }
            combined.allow_overlap = true;
        }
        Ok(combined)
    }

    pub fn tag_histogram(&self) -> BTreeMap<String, usize> {
        let mut map = BTreeMap::new();
        for f in &self.faces {
            for t in &f.tags {
                *map.entry(t.clone()).or_insert(0) += 1;
            }
        }
        map
    }
}

fn weld_positions_table(verts: &[Vec3], tol: f64) -> (Vec<Vec3>, Vec<usize>) {
    let nv = verts.len();
    if nv == 0 {
        return (Vec::new(), Vec::new());
    }
    let tol_sq = tol * tol;
    let mut order: Vec<usize> = (0..nv).collect();
    crate::det_math::sort_vec3_indices(verts, &mut order);

    let mut remap: Vec<usize> = vec![0; nv];
    let mut new_verts: Vec<Vec3> = Vec::with_capacity(nv);
    // `new_verts` is emitted in non-decreasing X order, so scanning backwards stops as soon as `p.x - q.x > tol`.
    for &orig_i in &order {
        let p = verts[orig_i];
        let mut found = None;
        let mut k = new_verts.len();
        while k > 0 {
            k -= 1;
            let q = new_verts[k];
            if p.x - q.x > tol {
                break;
            }
            if (p - q).len_sq() <= tol_sq {
                found = Some(k);
                break;
            }
        }
        if let Some(ni) = found {
            remap[orig_i] = ni;
        } else {
            let ni = new_verts.len();
            new_verts.push(p);
            remap[orig_i] = ni;
        }
    }
    (new_verts, remap)
}

fn point_in_tri_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> bool {
    let s1 = (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0);
    let s2 = (c.0 - b.0) * (p.1 - b.1) - (c.1 - b.1) * (p.0 - b.0);
    let s3 = (a.0 - c.0) * (p.1 - c.1) - (a.1 - c.1) * (p.0 - c.0);
    s1 >= -1e-12 && s2 >= -1e-12 && s3 >= -1e-12
}

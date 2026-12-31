//! Zero-dependency pure-Rust shared intermediate representation (IR) for `mmcad`.
//!
//! Opt-in extension crates (`mmcad-model`, `mmcad-mesh`, `mmcad-rig`, `mmcad-mech`)
//! depend solely on `mmcad-ir` so they can inspect, validate, and transform meshes,
//! PBR materials, sockets, and scene hierarchies without pulling CSG kernels or exporters.

use std::collections::HashSet;

/// Physical modeling length unit carried on an [`IrScene`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IrLengthUnit {
    #[default]
    Mm,
    Cm,
    M,
    In,
}

impl IrLengthUnit {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mm => "mm",
            Self::Cm => "cm",
            Self::M => "m",
            Self::In => "in",
        }
    }

    pub const fn to_mm(self) -> f64 {
        match self {
            Self::Mm => 1.0,
            Self::Cm => 10.0,
            Self::M => 1000.0,
            Self::In => 25.4,
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => Ok(Self::Mm),
            "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => Ok(Self::Cm),
            "m" | "meter" | "meters" | "metre" | "metres" => Ok(Self::M),
            "in" | "inch" | "inches" => Ok(Self::In),
            other => Err(format!(
                "unknown length unit '{other}' (supported: mm, cm, m, in)"
            )),
        }
    }
}

/// Lightweight JSON-compatible metadata value stored in sorted key-value vectors.
#[derive(Debug, Clone, PartialEq)]
pub enum IrExtraVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<IrExtraVal>),
}

/// Deterministic sorted key-value metadata map.
pub type IrExtrasMap = Vec<(String, IrExtraVal)>;

pub fn extras_get<'a>(map: &'a IrExtrasMap, key: &str) -> Option<&'a IrExtraVal> {
    map.binary_search_by(|(k, _)| k.as_str().cmp(key))
        .ok()
        .map(|i| &map[i].1)
}

pub fn extras_insert(map: &mut IrExtrasMap, key: String, val: IrExtraVal) {
    match map.binary_search_by(|(k, _)| k.as_str().cmp(key.as_str())) {
        Ok(i) => map[i].1 = val,
        Err(i) => map.insert(i, (key, val)),
    }
}

fn validate_extra_val(val: &IrExtraVal, ctx: &str) -> Result<(), String> {
    match val {
        IrExtraVal::Num(n) if !n.is_finite() => {
            Err(format!("{ctx}: non-finite metadata number ({n})"))
        }
        IrExtraVal::Arr(items) => {
            for (idx, it) in items.iter().enumerate() {
                validate_extra_val(it, &format!("{ctx}[{idx}]"))?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn validate_extras(map: &IrExtrasMap, ctx: &str) -> Result<(), String> {
    for (i, (k, v)) in map.iter().enumerate() {
        if k.trim().is_empty() {
            return Err(format!("{ctx}: metadata key at index {i} must not be empty"));
        }
        validate_extra_val(v, &format!("{ctx}.{k}"))?;
    }
    Ok(())
}

/// PBR metallic-roughness material description in sRGB base-color space.
#[derive(Debug, Clone, PartialEq)]
pub struct IrMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub extras: IrExtrasMap,
}

impl Default for IrMaterial {
    fn default() -> Self {
        Self {
            name: "default".to_string(),
            base_color: [0.78, 0.80, 0.84, 1.0],
            metallic: 0.1,
            roughness: 0.55,
            extras: Vec::new(),
        }
    }
}

/// Named local attachment anchor / socket carried on a mesh or scene node.
#[derive(Debug, Clone, PartialEq)]
pub struct IrSocket {
    pub name: String,
    pub position: [f64; 3],
    pub rotation_deg: [f64; 3],
    pub extras: IrExtrasMap,
}

/// Semantic kind of a per-corner custom vertex attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrAttrKind {
    Vec3,
    Normal3,
    Vec4,
}

/// Per-face-corner custom vertex attribute payload.
#[derive(Debug, Clone, PartialEq)]
pub struct IrCustomAttr {
    pub name: String,
    pub kind: IrAttrKind,
    pub corners: Vec<Vec<[f32; 4]>>,
}

/// Polyhedral (triangle or n-gon) face with lineage, tags, material slot, and corner attributes.
#[derive(Debug, Clone, PartialEq)]
pub struct IrFace {
    pub verts: Vec<usize>,
    pub lineage: u64,
    pub op_id: u32,
    pub tags: Vec<String>,
    pub mat_id: u16,
    pub crease_encode: u16,
    pub weighted_flag: u8,
    pub part_group: u16,
    pub slot: Option<String>,
    pub uvs: Vec<[f32; 2]>,
    pub uvs2: Vec<[f32; 2]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 4]>,
}

/// Shared pure-Rust polyhedral/triangle mesh container.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IrMesh {
    pub verts: Vec<[f64; 3]>,
    pub faces: Vec<IrFace>,
    pub materials: Vec<IrMaterial>,
    pub smooth_angle_deg: Option<f64>,
    pub weighted_normals: bool,
    pub intents: Vec<String>,
    pub custom_attrs: Vec<IrCustomAttr>,
    pub pivot: Option<[f64; 3]>,
    pub node_extras: IrExtrasMap,
    pub sockets: Vec<IrSocket>,
    pub sharp_edges: Vec<(usize, usize)>,
    pub allow_overlap: bool,
    pub inverted_shell: bool,
}

fn is_finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

fn is_finite3_f32(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

fn is_finite2_f32(v: [f32; 2]) -> bool {
    v[0].is_finite() && v[1].is_finite()
}

fn is_finite4_f32(v: [f32; 4]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite() && v[3].is_finite()
}

fn validate_sockets(sockets: &[IrSocket], ctx: &str) -> Result<(), String> {
    let mut seen: HashSet<&str> = HashSet::with_capacity(sockets.len());
    for (si, sock) in sockets.iter().enumerate() {
        let name = sock.name.trim();
        if name.is_empty() {
            return Err(format!("{ctx}: socket[{si}] name must not be empty"));
        }
        if !seen.insert(name) {
            return Err(format!("{ctx}: duplicate socket name '{name}'"));
        }
        if !is_finite3(sock.position) {
            return Err(format!("{ctx}: socket '{name}' has non-finite position"));
        }
        if !is_finite3(sock.rotation_deg) {
            return Err(format!("{ctx}: socket '{name}' has non-finite rotation_deg"));
        }
        validate_extras(&sock.extras, &format!("{ctx}.socket.{name}"))?;
    }
    Ok(())
}

impl IrMesh {
    /// Validate structural, numerical, and attribute invariants of this mesh.
    pub fn validate(&self) -> Result<(), String> {
        for (vi, &p) in self.verts.iter().enumerate() {
            if !is_finite3(p) {
                return Err(format!("ir_mesh: vertex {vi} has non-finite coordinate"));
            }
        }
        if let Some(piv) = self.pivot {
            if !is_finite3(piv) {
                return Err("ir_mesh: pivot has non-finite coordinate".to_string());
            }
        }
        if let Some(deg) = self.smooth_angle_deg {
            if !deg.is_finite() || !(0.0..=180.0).contains(&deg) {
                return Err(format!(
                    "ir_mesh: smooth_angle_deg must be finite in 0..=180 (got {deg})"
                ));
            }
        }
        for (mi, mat) in self.materials.iter().enumerate() {
            if mat.name.trim().is_empty() {
                return Err(format!("ir_mesh: material[{mi}] name must not be empty"));
            }
            if !is_finite4_f32(mat.base_color) {
                return Err(format!(
                    "ir_mesh: material '{}' has non-finite base_color",
                    mat.name
                ));
            }
            if !mat.metallic.is_finite() || !mat.roughness.is_finite() {
                return Err(format!(
                    "ir_mesh: material '{}' has non-finite metallic/roughness",
                    mat.name
                ));
            }
            validate_extras(&mat.extras, &format!("ir_mesh.material.{}", mat.name))?;
        }
        let nv = self.verts.len();
        let nm = self.materials.len();
        for (fi, f) in self.faces.iter().enumerate() {
            let n = f.verts.len();
            if n < 3 {
                return Err(format!(
                    "ir_mesh: face {fi} has {n} vertices (minimum 3 required)"
                ));
            }
            for &vi in &f.verts {
                if vi >= nv {
                    return Err(format!(
                        "ir_mesh: face {fi} references vertex {vi} out of bounds ({nv})"
                    ));
                }
            }
            if (nm == 0 && f.mat_id != 0) || (nm > 0 && (f.mat_id as usize) >= nm) {
                return Err(format!(
                    "ir_mesh: face {fi} references mat_id {} out of bounds ({nm})",
                    f.mat_id
                ));
            }
            if let Some(ref slot) = f.slot {
                if slot.trim().is_empty() {
                    return Err(format!("ir_mesh: face {fi} has empty slot name"));
                }
            }
            if !f.uvs.is_empty() {
                if f.uvs.len() != n {
                    return Err(format!(
                        "ir_mesh: face {fi} uvs length {} != vertex count {n}",
                        f.uvs.len()
                    ));
                }
                if !f.uvs.iter().all(|&uv| is_finite2_f32(uv)) {
                    return Err(format!("ir_mesh: face {fi} contains non-finite uvs"));
                }
            }
            if !f.uvs2.is_empty() {
                if f.uvs2.len() != n {
                    return Err(format!(
                        "ir_mesh: face {fi} uvs2 length {} != vertex count {n}",
                        f.uvs2.len()
                    ));
                }
                if !f.uvs2.iter().all(|&uv| is_finite2_f32(uv)) {
                    return Err(format!("ir_mesh: face {fi} contains non-finite uvs2"));
                }
            }
            if !f.normals.is_empty() {
                if f.normals.len() != n {
                    return Err(format!(
                        "ir_mesh: face {fi} normals length {} != vertex count {n}",
                        f.normals.len()
                    ));
                }
                if !f.normals.iter().all(|&nrm| is_finite3_f32(nrm)) {
                    return Err(format!("ir_mesh: face {fi} contains non-finite normals"));
                }
            }
            if !f.colors.is_empty() {
                if f.colors.len() != n {
                    return Err(format!(
                        "ir_mesh: face {fi} colors length {} != vertex count {n}",
                        f.colors.len()
                    ));
                }
                if !f.colors.iter().all(|&c| is_finite4_f32(c)) {
                    return Err(format!("ir_mesh: face {fi} contains non-finite colors"));
                }
            }
        }
        let mut seen_attrs: HashSet<&str> = HashSet::with_capacity(self.custom_attrs.len());
        for attr in &self.custom_attrs {
            if attr.name.trim().is_empty() {
                return Err("ir_mesh: custom attribute name must not be empty".to_string());
            }
            if !seen_attrs.insert(attr.name.as_str()) {
                return Err(format!(
                    "ir_mesh: duplicate custom attribute '{}'",
                    attr.name
                ));
            }
            if attr.corners.len() != self.faces.len() {
                return Err(format!(
                    "ir_mesh: custom attribute '{}' face count {} != {}",
                    attr.name,
                    attr.corners.len(),
                    self.faces.len()
                ));
            }
            for (fi, row) in attr.corners.iter().enumerate() {
                if row.len() != self.faces[fi].verts.len() {
                    return Err(format!(
                        "ir_mesh: custom attribute '{}' face {fi} corner count {} != {}",
                        attr.name,
                        row.len(),
                        self.faces[fi].verts.len()
                    ));
                }
                if !row.iter().all(|&c| is_finite4_f32(c)) {
                    return Err(format!(
                        "ir_mesh: custom attribute '{}' face {fi} contains non-finite value",
                        attr.name
                    ));
                }
            }
        }
        for &(a, b) in &self.sharp_edges {
            if a >= nv || b >= nv {
                return Err(format!(
                    "ir_mesh: sharp edge ({a}, {b}) out of bounds ({nv})"
                ));
            }
        }
        validate_extras(&self.node_extras, "ir_mesh.node_extras")?;
        validate_sockets(&self.sockets, "ir_mesh")?;
        Ok(())
    }

    /// Total triangle count obtained by fan-triangulating every polyhedral face.
    pub fn triangle_count(&self) -> usize {
        self.faces
            .iter()
            .map(|f| f.verts.len().saturating_sub(2))
            .sum()
    }

    /// Fan-triangulated vertex index triples across all faces.
    pub fn triangulate_indices(&self) -> Vec<[usize; 3]> {
        let mut tris = Vec::with_capacity(self.triangle_count());
        for f in &self.faces {
            if f.verts.len() < 3 {
                continue;
            }
            let v0 = f.verts[0];
            for i in 1..(f.verts.len() - 1) {
                tris.push([v0, f.verts[i], f.verts[i + 1]]);
            }
        }
        tris
    }

    /// Axis-aligned bounding box `(min, max)`, or `None` when empty.
    pub fn aabb(&self) -> Option<([f64; 3], [f64; 3])> {
        let &first = self.verts.first()?;
        let mut lo = first;
        let mut hi = first;
        for &v in &self.verts[1..] {
            for k in 0..3 {
                if v[k] < lo[k] {
                    lo[k] = v[k];
                }
                if v[k] > hi[k] {
                    hi[k] = v[k];
                }
            }
        }
        Some((lo, hi))
    }
}

/// Rigid + scale transform on an [`IrNode`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IrTransform {
    pub translation: [f64; 3],
    pub rotation_deg: [f64; 3],
    pub scale: [f64; 3],
}

impl Default for IrTransform {
    fn default() -> Self {
        Self {
            translation: [0.0, 0.0, 0.0],
            rotation_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

/// Scene-graph node referencing an optional mesh prototype and optional parent node.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IrNode {
    pub name: String,
    pub mesh_index: Option<usize>,
    pub transform: IrTransform,
    pub parent: Option<usize>,
    pub sockets: Vec<IrSocket>,
    pub extras: IrExtrasMap,
    pub is_instance: bool,
}

/// Multi-node scene representation shared across core and opt-in crates.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IrScene {
    pub unit: IrLengthUnit,
    pub meshes: Vec<IrMesh>,
    pub nodes: Vec<IrNode>,
    pub intents: Vec<String>,
}

impl IrScene {
    /// Validate every mesh, node transform, mesh reference, socket, and parent acyclicity.
    pub fn validate(&self) -> Result<(), String> {
        for (mi, mesh) in self.meshes.iter().enumerate() {
            mesh.validate()
                .map_err(|e| format!("ir_scene.meshes[{mi}]: {e}"))?;
        }
        let n_nodes = self.nodes.len();
        let n_meshes = self.meshes.len();
        let mut seen_names: HashSet<&str> = HashSet::with_capacity(n_nodes);
        for (ni, node) in self.nodes.iter().enumerate() {
            let name = node.name.trim();
            if name.is_empty() {
                return Err(format!("ir_scene: node[{ni}] name must not be empty"));
            }
            if !seen_names.insert(name) {
                return Err(format!("ir_scene: duplicate node name '{name}'"));
            }
            if let Some(mi) = node.mesh_index {
                if mi >= n_meshes {
                    return Err(format!(
                        "ir_scene: node '{name}' references mesh_index {mi} out of bounds ({n_meshes})"
                    ));
                }
            }
            if !is_finite3(node.transform.translation)
                || !is_finite3(node.transform.rotation_deg)
                || !is_finite3(node.transform.scale)
            {
                return Err(format!(
                    "ir_scene: node '{name}' has non-finite transform component"
                ));
            }
            if node.transform.scale.iter().any(|&s| s.abs() <= 1e-12) {
                return Err(format!(
                    "ir_scene: node '{name}' has zero scale component"
                ));
            }
            if let Some(p) = node.parent {
                if p >= n_nodes {
                    return Err(format!(
                        "ir_scene: node '{name}' references parent {p} out of bounds ({n_nodes})"
                    ));
                }
                if p == ni {
                    return Err(format!("ir_scene: node '{name}' cannot parent itself"));
                }
            }
            validate_sockets(&node.sockets, &format!("ir_scene.node.{name}"))?;
            validate_extras(&node.extras, &format!("ir_scene.node.{name}.extras"))?;
        }
        // Cycle detection across parent links.
        for start in 0..n_nodes {
            let mut cur = Some(start);
            let mut steps = 0usize;
            while let Some(idx) = cur {
                if steps > n_nodes {
                    return Err(format!(
                        "ir_scene: parent cycle detected involving node '{}'",
                        self.nodes[start].name
                    ));
                }
                cur = self.nodes[idx].parent;
                steps += 1;
            }
        }
        Ok(())
    }
}

/// Static capability descriptor exposed by each opt-in monorepo extension crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtensionDescriptor {
    pub crate_name: &'static str,
    pub domain: &'static str,
    pub capabilities: &'static [&'static str],
}

/// Composable mesh-level IR pass implemented by opt-in extension crates.
pub trait MeshPass {
    fn pass_name(&self) -> &'static str;
    fn apply_mesh(&self, mesh: &IrMesh) -> Result<IrMesh, String>;
}

/// Composable scene-level IR pass implemented by opt-in extension crates.
pub trait ScenePass {
    fn pass_name(&self) -> &'static str;
    fn apply_scene(&self, scene: &IrScene) -> Result<IrScene, String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_quad_mesh() -> IrMesh {
        IrMesh {
            verts: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            faces: vec![IrFace {
                verts: vec![0, 1, 2, 3],
                lineage: 1,
                op_id: 1,
                tags: vec!["top".to_string()],
                mat_id: 0,
                crease_encode: 0,
                weighted_flag: 0,
                part_group: 0,
                slot: Some("body".to_string()),
                uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                uvs2: Vec::new(),
                normals: Vec::new(),
                colors: Vec::new(),
            }],
            materials: vec![IrMaterial::default()],
            sockets: vec![IrSocket {
                name: "mount".to_string(),
                position: [0.5, 0.5, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                extras: Vec::new(),
            }],
            ..IrMesh::default()
        }
    }

    #[test]
    fn test_mesh_validation_triangulation_and_aabb() {
        let m = unit_quad_mesh();
        assert!(m.validate().is_ok());
        assert_eq!(m.triangle_count(), 2);
        assert_eq!(m.triangulate_indices(), vec![[0, 1, 2], [0, 2, 3]]);
        assert_eq!(m.aabb(), Some(([0.0, 0.0, 0.0], [1.0, 1.0, 0.0])));

        let mut bad_nan = m.clone();
        bad_nan.verts[0][0] = f64::NAN;
        assert!(bad_nan.validate().is_err());

        let mut bad_oob = m.clone();
        bad_oob.faces[0].verts[2] = 99;
        assert!(bad_oob.validate().is_err());

        let mut bad_uv = m.clone();
        bad_uv.faces[0].uvs.pop();
        assert!(bad_uv.validate().is_err());

        let mut bad_mat = m.clone();
        bad_mat.materials.clear();
        bad_mat.faces[0].mat_id = 1;
        assert!(bad_mat.validate().unwrap_err().contains("mat_id"));

        let mut dup_attr = m.clone();
        dup_attr.custom_attrs.push(IrCustomAttr {
            name: "_MASK".to_string(),
            kind: IrAttrKind::Vec3,
            corners: vec![vec![[1.0, 0.0, 0.0, 0.0]; 4]],
        });
        dup_attr.custom_attrs.push(IrCustomAttr {
            name: "_MASK".to_string(),
            kind: IrAttrKind::Vec3,
            corners: vec![vec![[0.0, 1.0, 0.0, 0.0]; 4]],
        });
        assert!(dup_attr
            .validate()
            .unwrap_err()
            .contains("duplicate custom attribute"));
    }

    #[test]
    fn test_scene_cycle_and_scale_validation() {
        let mut s = IrScene {
            unit: IrLengthUnit::Mm,
            meshes: vec![unit_quad_mesh()],
            nodes: vec![
                IrNode {
                    name: "a".to_string(),
                    mesh_index: Some(0),
                    parent: Some(1),
                    ..IrNode::default()
                },
                IrNode {
                    name: "b".to_string(),
                    mesh_index: Some(0),
                    parent: Some(0),
                    ..IrNode::default()
                },
            ],
            intents: Vec::new(),
        };
        assert!(s.validate().unwrap_err().contains("cycle"));

        s.nodes[0].parent = None;
        assert!(s.validate().is_ok());

        s.nodes[1].transform.scale = [1.0, 0.0, 1.0];
        assert!(s.validate().unwrap_err().contains("zero scale"));
    }

    #[test]
    fn test_extras_sorted_lookup_and_unit_parse() {
        let mut map = IrExtrasMap::new();
        extras_insert(&mut map, "role".to_string(), IrExtraVal::Str("gear".to_string()));
        extras_insert(&mut map, "teeth".to_string(), IrExtraVal::Num(20.0));
        extras_insert(&mut map, "alpha".to_string(), IrExtraVal::Bool(true));
        assert_eq!(extras_get(&map, "role"), Some(&IrExtraVal::Str("gear".to_string())));
        assert_eq!(map[0].0, "alpha");
        assert_eq!(IrLengthUnit::parse("inch").unwrap().to_mm(), 25.4);
        assert!(IrLengthUnit::parse("").is_err());
    }
}

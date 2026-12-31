//! Re-export of the zero-dependency `mmcad-ir` crate and conversions between
//! `mmcad-core` (`PolyMesh`, `Scene`) and `mmcad-ir` (`IrMesh`, `IrScene`).
//!
//! Geometry, topology, materials, UVs, normals, colors, custom attributes,
//! pivots, sockets, extras, intents, instancing (`is_instance`), and manifold
//! flags (`allow_overlap`, `inverted_shell`) round-trip losslessly. Transient
//! procedural/bake caches (`Material::shader`, `baked_texture`, `tip_frames`)
//! are intentionally excluded from `mmcad-ir`.

pub use mmcad_ir::*;

use crate::export::LengthUnit;
use crate::math::Vec3;
use crate::mesh::{
    extras_insert as mesh_extras_insert, sockets_insert, CustomAttr, CustomAttrKind, ExtraVal,
    ExtrasMap, Face, Material, PolyMesh, SocketAnchor, SocketMap,
};
use crate::scene::{InstanceSpec, Scene};
use smallvec::SmallVec;
use std::collections::HashMap;
use std::sync::Arc;

fn unit_to_ir(u: LengthUnit) -> IrLengthUnit {
    match u {
        LengthUnit::Mm => IrLengthUnit::Mm,
        LengthUnit::Cm => IrLengthUnit::Cm,
        LengthUnit::M => IrLengthUnit::M,
        LengthUnit::In => IrLengthUnit::In,
    }
}

fn unit_from_ir(u: IrLengthUnit) -> LengthUnit {
    match u {
        IrLengthUnit::Mm => LengthUnit::Mm,
        IrLengthUnit::Cm => LengthUnit::Cm,
        IrLengthUnit::M => LengthUnit::M,
        IrLengthUnit::In => LengthUnit::In,
    }
}

fn extra_val_to_ir(v: &ExtraVal) -> IrExtraVal {
    match v {
        ExtraVal::Null => IrExtraVal::Null,
        ExtraVal::Bool(b) => IrExtraVal::Bool(*b),
        ExtraVal::Num(n) => IrExtraVal::Num(*n),
        ExtraVal::Str(s) => IrExtraVal::Str(s.clone()),
        ExtraVal::Arr(items) => IrExtraVal::Arr(items.iter().map(extra_val_to_ir).collect()),
    }
}

fn extra_val_from_ir(v: &IrExtraVal) -> ExtraVal {
    match v {
        IrExtraVal::Null => ExtraVal::Null,
        IrExtraVal::Bool(b) => ExtraVal::Bool(*b),
        IrExtraVal::Num(n) => ExtraVal::Num(*n),
        IrExtraVal::Str(s) => ExtraVal::Str(s.clone()),
        IrExtraVal::Arr(items) => ExtraVal::Arr(items.iter().map(extra_val_from_ir).collect()),
    }
}

fn extras_to_ir(src: &ExtrasMap) -> IrExtrasMap {
    let mut out = IrExtrasMap::with_capacity(src.len());
    for (k, v) in src {
        mmcad_ir::extras_insert(&mut out, k.clone(), extra_val_to_ir(v));
    }
    out
}

fn extras_from_ir(src: &IrExtrasMap) -> ExtrasMap {
    let mut out = ExtrasMap::with_capacity(src.len());
    for (k, v) in src {
        mesh_extras_insert(&mut out, k.clone(), extra_val_from_ir(v));
    }
    out
}

fn sockets_to_ir(src: &SocketMap) -> Vec<IrSocket> {
    src.iter()
        .map(|(name, sock)| IrSocket {
            name: name.clone(),
            position: sock.position.to_array(),
            rotation_deg: sock.rotation_deg.to_array(),
            extras: extras_to_ir(&sock.extras),
        })
        .collect()
}

fn sockets_from_ir(src: &[IrSocket]) -> SocketMap {
    let mut out = SocketMap::with_capacity(src.len());
    for sock in src {
        sockets_insert(
            &mut out,
            sock.name.clone(),
            SocketAnchor {
                position: Vec3::new(sock.position[0], sock.position[1], sock.position[2]),
                rotation_deg: Vec3::new(
                    sock.rotation_deg[0],
                    sock.rotation_deg[1],
                    sock.rotation_deg[2],
                ),
                extras: extras_from_ir(&sock.extras),
            },
        );
    }
    out
}

fn attr_kind_to_ir(k: CustomAttrKind) -> IrAttrKind {
    match k {
        CustomAttrKind::Vec3 => IrAttrKind::Vec3,
        CustomAttrKind::Normal3 => IrAttrKind::Normal3,
        CustomAttrKind::Vec4 => IrAttrKind::Vec4,
    }
}

fn attr_kind_from_ir(k: IrAttrKind) -> CustomAttrKind {
    match k {
        IrAttrKind::Vec3 => CustomAttrKind::Vec3,
        IrAttrKind::Normal3 => CustomAttrKind::Normal3,
        IrAttrKind::Vec4 => CustomAttrKind::Vec4,
    }
}

impl PolyMesh {
    /// Convert this [`PolyMesh`] into the shared zero-dependency [`IrMesh`],
    /// preserving interchange geometry, metadata, and manifold flags
    /// (omitting transient caches `Material::shader`, `baked_texture`, and `tip_frames`).
    pub fn to_ir(&self) -> IrMesh {
        let verts = self.verts.iter().map(|v| v.to_array()).collect();
        let faces = self
            .faces
            .iter()
            .map(|f| IrFace {
                verts: f.verts.to_vec(),
                lineage: f.lineage,
                op_id: f.op_id,
                tags: f.tags.to_vec(),
                mat_id: f.mat_id,
                crease_encode: f.crease_encode,
                weighted_flag: f.weighted_flag,
                part_group: f.part_group,
                slot: f.slot.clone(),
                uvs: f.uvs.clone(),
                uvs2: f.uvs2.clone(),
                normals: f.normals.clone(),
                colors: f.colors.clone(),
            })
            .collect();
        let materials = self
            .materials
            .iter()
            .map(|m| IrMaterial {
                name: m.name.clone(),
                base_color: m.color,
                metallic: m.metallic,
                roughness: m.roughness,
                extras: extras_to_ir(&m.extras),
            })
            .collect();
        let custom_attrs = self
            .custom_attrs
            .iter()
            .map(|(name, a)| IrCustomAttr {
                name: name.clone(),
                kind: attr_kind_to_ir(a.kind),
                corners: a.corners.clone(),
            })
            .collect();
        IrMesh {
            verts,
            faces,
            materials,
            smooth_angle_deg: self.smooth_angle_deg,
            weighted_normals: self.weighted_normals,
            intents: self.intents.clone(),
            custom_attrs,
            pivot: self.pivot.map(|p| p.to_array()),
            node_extras: extras_to_ir(&self.node_extras),
            sockets: sockets_to_ir(&self.sockets),
            sharp_edges: self.sharp_edges.clone(),
            allow_overlap: self.allow_overlap,
            inverted_shell: self.inverted_shell,
        }
    }

    /// Reconstruct a [`PolyMesh`] from a validated [`IrMesh`].
    pub fn from_ir(ir: &IrMesh) -> Result<Self, String> {
        ir.validate()?;
        let mut mesh = Self::new();
        mesh.verts = ir
            .verts
            .iter()
            .map(|&p| Vec3::new(p[0], p[1], p[2]))
            .collect();
        mesh.materials = ir
            .materials
            .iter()
            .map(|m| Material {
                name: m.name.clone(),
                color: m.base_color,
                metallic: m.metallic,
                roughness: m.roughness,
                shader: None,
                extras: extras_from_ir(&m.extras),
            })
            .collect();
        mesh.faces.reserve(ir.faces.len());
        for f in &ir.faces {
            let mut face = Face::new(SmallVec::from_slice(&f.verts), f.lineage, f.op_id);
            face.tags = f.tags.iter().cloned().collect();
            face.mat_id = f.mat_id;
            face.crease_encode = f.crease_encode;
            face.weighted_flag = f.weighted_flag;
            face.part_group = f.part_group;
            face.slot = f.slot.clone();
            face.uvs = f.uvs.clone();
            face.uvs2 = f.uvs2.clone();
            face.normals = f.normals.clone();
            face.colors = f.colors.clone();
            mesh.push_raw_face(face);
        }
        mesh.smooth_angle_deg = ir.smooth_angle_deg;
        mesh.weighted_normals = ir.weighted_normals;
        mesh.intents = ir.intents.clone();
        for attr in &ir.custom_attrs {
            mesh.custom_attrs.insert(
                attr.name.clone(),
                CustomAttr {
                    kind: attr_kind_from_ir(attr.kind),
                    corners: attr.corners.clone(),
                },
            );
        }
        mesh.pivot = ir.pivot.map(|p| Vec3::new(p[0], p[1], p[2]));
        mesh.node_extras = extras_from_ir(&ir.node_extras);
        mesh.sockets = sockets_from_ir(&ir.sockets);
        mesh.sharp_edges = ir.sharp_edges.clone();
        mesh.allow_overlap = ir.allow_overlap;
        mesh.inverted_shell = ir.inverted_shell;
        Ok(mesh)
    }
}

impl From<&PolyMesh> for IrMesh {
    fn from(mesh: &PolyMesh) -> Self {
        mesh.to_ir()
    }
}

impl TryFrom<&IrMesh> for PolyMesh {
    type Error = String;

    fn try_from(ir: &IrMesh) -> Result<Self, Self::Error> {
        Self::from_ir(ir)
    }
}

impl Scene {
    /// Convert this [`Scene`] into an [`IrScene`], deduplicating shared instance prototypes.
    pub fn to_ir(&self) -> IrScene {
        let mut meshes: Vec<IrMesh> = Vec::new();
        let mut mesh_index_by_ptr: HashMap<usize, usize> = HashMap::new();
        let mut nodes: Vec<IrNode> = Vec::new();

        for name in self.part_names() {
            if let Some(inst) = self.part_instance(&name) {
                let key = Arc::as_ptr(&inst.proto) as usize;
                let mesh_index = *mesh_index_by_ptr.entry(key).or_insert_with(|| {
                    let idx = meshes.len();
                    meshes.push(inst.proto.to_ir());
                    idx
                });
                nodes.push(IrNode {
                    name,
                    mesh_index: Some(mesh_index),
                    transform: IrTransform {
                        translation: inst.translation.to_array(),
                        rotation_deg: inst.rotation_deg.to_array(),
                        scale: inst.scale.to_array(),
                    },
                    parent: None,
                    sockets: sockets_to_ir(&inst.extra_sockets),
                    extras: extras_to_ir(&inst.node_extras),
                    is_instance: true,
                });
            } else if let Ok(part) = self.get_part(&name) {
                let key = Arc::as_ptr(part) as usize;
                let mesh_index = *mesh_index_by_ptr.entry(key).or_insert_with(|| {
                    let idx = meshes.len();
                    meshes.push(part.to_ir());
                    idx
                });
                nodes.push(IrNode {
                    name,
                    mesh_index: Some(mesh_index),
                    transform: IrTransform::default(),
                    parent: None,
                    sockets: Vec::new(),
                    extras: Vec::new(),
                    is_instance: false,
                });
            }
        }

        for (sname, sock) in &self.scene_sockets {
            nodes.push(IrNode {
                name: sname.clone(),
                mesh_index: None,
                transform: IrTransform {
                    translation: sock.position.to_array(),
                    rotation_deg: sock.rotation_deg.to_array(),
                    scale: [1.0, 1.0, 1.0],
                },
                parent: None,
                sockets: Vec::new(),
                extras: extras_to_ir(&sock.extras),
                is_instance: false,
            });
        }

        IrScene {
            unit: unit_to_ir(self.unit),
            meshes,
            nodes,
            intents: self.scene_intents.clone(),
        }
    }

    /// Reconstruct a [`Scene`] from a validated [`IrScene`], preserving shared prototypes.
    pub fn from_ir(ir: &IrScene) -> Result<Self, String> {
        ir.validate()?;
        let mut scene = Self::new();
        scene.unit = unit_from_ir(ir.unit);
        scene.scene_intents = ir.intents.clone();

        let mut prototypes: Vec<Arc<PolyMesh>> = Vec::with_capacity(ir.meshes.len());
        for m in &ir.meshes {
            prototypes.push(Arc::new(PolyMesh::from_ir(m)?));
        }

        let mut ref_counts = vec![0usize; prototypes.len()];
        for node in &ir.nodes {
            if let Some(mi) = node.mesh_index {
                ref_counts[mi] += 1;
            }
        }

        for node in &ir.nodes {
            if node.parent.is_some() {
                return Err(format!(
                    "scene::from_ir: parented node '{}' is not supported in flat Scene",
                    node.name
                ));
            }
            let Some(mi) = node.mesh_index else {
                if !node.sockets.is_empty() {
                    return Err(format!(
                        "scene::from_ir: meshless socket node '{}' must not contain child sockets",
                        node.name
                    ));
                }
                sockets_insert(
                    &mut scene.scene_sockets,
                    node.name.clone(),
                    SocketAnchor {
                        position: Vec3::from_array(node.transform.translation),
                        rotation_deg: Vec3::from_array(node.transform.rotation_deg),
                        extras: extras_from_ir(&node.extras),
                    },
                );
                continue;
            };
            let is_default_tr = node.transform == IrTransform::default();
            if !node.is_instance
                && is_default_tr
                && node.extras.is_empty()
                && node.sockets.is_empty()
                && ref_counts[mi] == 1
            {
                scene
                    .set_part(node.name.clone(), (*prototypes[mi]).clone())
                    .map_err(|e| e.to_string())?;
            } else {
                let spec = InstanceSpec {
                    proto: Arc::clone(&prototypes[mi]),
                    translation: Vec3::new(
                        node.transform.translation[0],
                        node.transform.translation[1],
                        node.transform.translation[2],
                    ),
                    rotation_deg: Vec3::new(
                        node.transform.rotation_deg[0],
                        node.transform.rotation_deg[1],
                        node.transform.rotation_deg[2],
                    ),
                    scale: Vec3::new(
                        node.transform.scale[0],
                        node.transform.scale[1],
                        node.transform.scale[2],
                    ),
                    node_extras: extras_from_ir(&node.extras),
                    extra_sockets: sockets_from_ir(&node.sockets),
                };
                scene
                    .set_instance(&node.name, spec)
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(scene)
    }
}

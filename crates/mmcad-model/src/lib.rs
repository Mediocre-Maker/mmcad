//! Opt-in surface/organic modeling extension boundary for `mmcad`.
//!
//! Strictly excluded from default `mmcad`, `mmcad-mcp`, and `mmcad-wasm` builds.
//! Depends exclusively on the zero-dependency `mmcad-ir` crate.

pub mod hem;
pub mod loft;
pub mod math;
pub mod rings;

pub use hem::{hem_mesh, HemEnd, HemSpec};
pub use loft::{
    build_ring_schedule, build_station_loft, sample_station_schedule, FoldStroke,
    InterpolatedStation, LoftOpen, StationLoftSpec, StationRow,
};
pub use math::{LoftAxis, MonotoneCubic, PathCurve, StationFrame, Vec3};
pub use rings::{ring_of, weld_meshes, RingEnd};

use mmcad_ir::{ExtensionDescriptor, IrMesh, IrScene, MeshPass, ScenePass};

pub const DESCRIPTOR: ExtensionDescriptor = ExtensionDescriptor {
    crate_name: "mmcad-model",
    domain: "surface-modeling",
    capabilities: &[
        "surface-profile",
        "material-slot-audit",
        "uv-presence-audit",
        "station-loft",
        "ring-weld",
        "hem-cuff",
        "fold-strokes",
    ],
};

/// Lightweight surface modeling profile summary derived solely from `IrMesh`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurfaceProfileSummary {
    pub verts: usize,
    pub faces: usize,
    pub triangles: usize,
    pub material_count: usize,
    pub uv_faces: usize,
}

impl SurfaceProfileSummary {
    pub fn from_ir(mesh: &IrMesh) -> Result<Self, String> {
        mesh.validate()?;
        Ok(Self {
            verts: mesh.verts.len(),
            faces: mesh.faces.len(),
            triangles: mesh.triangle_count(),
            material_count: mesh.materials.len(),
            uv_faces: mesh.faces.iter().filter(|f| !f.uvs.is_empty()).count(),
        })
    }
}

/// Non-destructive IR validation pass for opt-in modeling pipelines.
#[derive(Debug, Default, Clone, Copy)]
pub struct ModelAuditPass;

impl MeshPass for ModelAuditPass {
    fn pass_name(&self) -> &'static str {
        "mmcad-model::audit"
    }

    fn apply_mesh(&self, mesh: &IrMesh) -> Result<IrMesh, String> {
        let _ = SurfaceProfileSummary::from_ir(mesh)?;
        Ok(mesh.clone())
    }
}

impl ScenePass for ModelAuditPass {
    fn pass_name(&self) -> &'static str {
        "mmcad-model::scene_audit"
    }

    fn apply_scene(&self, scene: &IrScene) -> Result<IrScene, String> {
        scene.validate()?;
        for mesh in &scene.meshes {
            let _ = SurfaceProfileSummary::from_ir(mesh)?;
        }
        Ok(scene.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mmcad_ir::{IrFace, IrMaterial, IrNode, IrTransform};

    #[test]
    fn test_model_descriptor_and_audit_pass() {
        assert_eq!(DESCRIPTOR.crate_name, "mmcad-model");
        let mesh = IrMesh {
            verts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces: vec![IrFace {
                verts: vec![0, 1, 2],
                lineage: 1,
                op_id: 1,
                tags: vec!["top".to_string()],
                mat_id: 0,
                crease_encode: 0,
                weighted_flag: 0,
                part_group: 0,
                slot: Some("skin".to_string()),
                uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                uvs2: Vec::new(),
                normals: Vec::new(),
                colors: Vec::new(),
            }],
            materials: vec![IrMaterial::default()],
            ..IrMesh::default()
        };
        let summary = SurfaceProfileSummary::from_ir(&mesh).unwrap();
        assert_eq!(summary.triangles, 1);
        assert_eq!(summary.uv_faces, 1);
        let pass = ModelAuditPass;
        assert_eq!(pass.apply_mesh(&mesh).unwrap(), mesh);
        let scene = IrScene {
            meshes: vec![mesh],
            nodes: vec![IrNode {
                name: "tri".to_string(),
                mesh_index: Some(0),
                transform: IrTransform::default(),
                parent: None,
                sockets: Vec::new(),
                extras: Vec::new(),
                is_instance: false,
            }],
            ..IrScene::default()
        };
        assert_eq!(pass.apply_scene(&scene).unwrap(), scene);
    }
}

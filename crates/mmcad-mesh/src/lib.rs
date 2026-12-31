//! Opt-in pure-Rust mesh conditioning extension crate and CLI for `mmcad`.
//!
//! Strictly excluded from default `mmcad`, `mmcad-mcp`, and `mmcad-wasm` builds.
//! Depends exclusively on the zero-dependency `mmcad-ir` crate (`0` external crates).
//!
//! Deferred follow-up scope (explicitly out of scope for this module version):
//! - `#31`: `mmcad-mesh compare` post-conditioning assembly fidelity gate & motion clearance
//! - `#33`: pose-invariant morph targets / skinned step-back LOD bundles
//! - `#38`: pre-unwrap occluded-face culling / `+Y` tangent verification
//! - `#41`: alpha-cutout cards / far-LOD brightness matching / `--merge-atlas` / joint-safe LOD seams

pub mod acd;
pub mod bvh;
pub mod cli;
pub mod decimate;
pub mod hull;
pub mod io;
pub mod json;
pub mod lod;
pub mod math;
pub mod repair;
pub mod smooth;
pub mod topology;

pub use acd::{
    decompose_convex, embed_colliders_in_scene, flatten_scene_to_mesh, hulls_to_scene, AcdConfig,
    AcdReport, HullPiece,
};
pub use bvh::{point_triangle_dist_sq, symmetric_surface_error, TriBvh};
pub use decimate::{decimate_mesh, decimate_scene, DecimateConfig, DecimatePass, DecimateReport};
pub use hull::{convex_hull_points, downsample_convex_hull};
pub use io::{
    check_output_path_collisions, read_glb_scene, read_obj_scene, read_scene_bytes,
    read_scene_file, read_stl_mesh, write_glb_scene, write_obj_scene, write_scene_bytes,
    write_scene_file, write_stl_ascii_mesh, write_stl_binary_mesh, MeshFormat,
    MAX_MESH_FACES, MAX_MESH_IMPORT_BYTES,
};
pub use lod::{generate_lods, generate_scene_lods, LodChainReport, LodConfig, LodLevel, LodTargetSpec};
pub use math::{mesh_content_hash, scene_content_hash, sha256_bytes, sha256_hex, Aabb, SymMat4, Vec3};
pub use repair::{repair_mesh, repair_scene, RepairConfig, RepairPass, RepairReport};
pub use smooth::{auto_smooth_mesh, auto_smooth_scene, AutoSmoothConfig, AutoSmoothPass, AutoSmoothReport};
pub use topology::{
    analyze_manifold, check_convexity, compact_vertices, extract_submesh, split_connected_shells,
    triangulate_ir_mesh, ConvexityReport, ManifoldDiagnostics,
};

use mmcad_ir::{ExtensionDescriptor, IrMesh, IrScene, MeshPass, ScenePass};

pub const DESCRIPTOR: ExtensionDescriptor = ExtensionDescriptor {
    crate_name: "mmcad-mesh",
    domain: "mesh-conditioning",
    capabilities: &[
        "triangle-budget-check",
        "normal-presence-audit",
        "qem-decimate",
        "auto-smooth",
        "half-edge-manifold-repair",
        "deterministic-lod-chain",
        "convex-hull",
        "approximate-convex-decomposition",
    ],
};

/// Budget constraints checked by [`ConditioningAuditPass`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConditioningBudget {
    pub max_triangles: usize,
}

impl Default for ConditioningBudget {
    fn default() -> Self {
        Self {
            max_triangles: 250_000,
        }
    }
}

/// Validates an [`IrMesh`] or [`IrScene`] against a triangle conditioning budget.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConditioningAuditPass {
    pub budget: ConditioningBudget,
}

impl ConditioningAuditPass {
    pub fn with_max_triangles(max_triangles: usize) -> Self {
        Self {
            budget: ConditioningBudget { max_triangles },
        }
    }
}

impl MeshPass for ConditioningAuditPass {
    fn pass_name(&self) -> &'static str {
        "mmcad-mesh::budget_audit"
    }

    fn apply_mesh(&self, mesh: &IrMesh) -> Result<IrMesh, String> {
        mesh.validate()?;
        let tris = mesh.triangle_count();
        if tris > self.budget.max_triangles {
            return Err(format!(
                "mmcad-mesh: triangle count {tris} exceeds budget {}",
                self.budget.max_triangles
            ));
        }
        Ok(mesh.clone())
    }
}

impl ScenePass for ConditioningAuditPass {
    fn pass_name(&self) -> &'static str {
        "mmcad-mesh::scene_budget_audit"
    }

    fn apply_scene(&self, scene: &IrScene) -> Result<IrScene, String> {
        scene.validate()?;
        let mut total_tris = 0usize;
        for node in &scene.nodes {
            if let Some(mi) = node.mesh_index {
                total_tris = total_tris.saturating_add(scene.meshes[mi].triangle_count());
            }
        }
        if total_tris > self.budget.max_triangles {
            return Err(format!(
                "mmcad-mesh: scene triangle count {total_tris} exceeds budget {}",
                self.budget.max_triangles
            ));
        }
        Ok(scene.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mmcad_ir::IrFace;

    #[test]
    fn test_conditioning_budget_pass_and_reject() {
        assert_eq!(DESCRIPTOR.crate_name, "mmcad-mesh");
        let quad = IrMesh {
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
            }],
            ..IrMesh::default()
        };
        assert!(ConditioningAuditPass::with_max_triangles(2).apply_mesh(&quad).is_ok());
        assert!(ConditioningAuditPass::with_max_triangles(1)
            .apply_mesh(&quad)
            .unwrap_err()
            .contains("exceeds budget"));
    }
}

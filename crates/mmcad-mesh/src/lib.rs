//! Opt-in mesh conditioning extension boundary for `mmcad`.
//!
//! Strictly excluded from default `mmcad`, `mmcad-mcp`, and `mmcad-wasm` builds.
//! Depends exclusively on the zero-dependency `mmcad-ir` crate.

use mmcad_ir::{ExtensionDescriptor, IrMesh, IrScene, MeshPass, ScenePass};

pub const DESCRIPTOR: ExtensionDescriptor = ExtensionDescriptor {
    crate_name: "mmcad-mesh",
    domain: "mesh-conditioning",
    capabilities: &["triangle-budget-check", "normal-presence-audit"],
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

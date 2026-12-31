//! Opt-in rigging and socket-hierarchy extension boundary for `mmcad`.
//!
//! Strictly excluded from default `mmcad`, `mmcad-mcp`, and `mmcad-wasm` builds.
//! Depends exclusively on the zero-dependency `mmcad-ir` crate.

use mmcad_ir::{ExtensionDescriptor, IrScene, ScenePass};

pub const DESCRIPTOR: ExtensionDescriptor = ExtensionDescriptor {
    crate_name: "mmcad-rig",
    domain: "rigging",
    capabilities: &["socket-joint-binding", "hierarchy-acyclic-audit"],
};

/// Declarative binding from a joint name to a named socket on a scene node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SocketJointBinding {
    pub joint_name: String,
    pub node_name: String,
    pub socket_name: String,
}

/// Validates node hierarchy acyclicity and verifies configured socket-joint bindings exist.
#[derive(Debug, Clone, Default)]
pub struct RigHierarchyAuditPass {
    pub bindings: Vec<SocketJointBinding>,
}

impl RigHierarchyAuditPass {
    pub fn with_bindings(bindings: Vec<SocketJointBinding>) -> Self {
        Self { bindings }
    }
}

impl ScenePass for RigHierarchyAuditPass {
    fn pass_name(&self) -> &'static str {
        "mmcad-rig::hierarchy_audit"
    }

    fn apply_scene(&self, scene: &IrScene) -> Result<IrScene, String> {
        scene.validate()?;
        for b in &self.bindings {
            if b.joint_name.trim().is_empty() {
                return Err("mmcad-rig: joint_name must not be empty".to_string());
            }
            let Some(node) = scene.nodes.iter().find(|n| n.name == b.node_name) else {
                return Err(format!(
                    "mmcad-rig: binding '{}' references unknown node '{}'",
                    b.joint_name, b.node_name
                ));
            };
            let on_node = node.sockets.iter().any(|s| s.name == b.socket_name);
            let on_mesh = node
                .mesh_index
                .is_some_and(|mi| scene.meshes[mi].sockets.iter().any(|s| s.name == b.socket_name));
            if !on_node && !on_mesh {
                return Err(format!(
                    "mmcad-rig: binding '{}' references missing socket '{}' on node '{}'",
                    b.joint_name, b.socket_name, b.node_name
                ));
            }
        }
        Ok(scene.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mmcad_ir::{IrNode, IrSocket, IrTransform};

    #[test]
    fn test_socket_joint_binding_validation() {
        assert_eq!(DESCRIPTOR.crate_name, "mmcad-rig");
        let scene = IrScene {
            nodes: vec![IrNode {
                name: "torso".to_string(),
                mesh_index: None,
                transform: IrTransform::default(),
                parent: None,
                sockets: vec![IrSocket {
                    name: "neck".to_string(),
                    position: [0.0, 0.0, 1.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    extras: Vec::new(),
                }],
                extras: Vec::new(),
                is_instance: false,
            }],
            ..IrScene::default()
        };
        let ok_pass = RigHierarchyAuditPass::with_bindings(vec![SocketJointBinding {
            joint_name: "head_joint".to_string(),
            node_name: "torso".to_string(),
            socket_name: "neck".to_string(),
        }]);
        assert!(ok_pass.apply_scene(&scene).is_ok());

        let bad_pass = RigHierarchyAuditPass::with_bindings(vec![SocketJointBinding {
            joint_name: "bad_joint".to_string(),
            node_name: "torso".to_string(),
            socket_name: "missing".to_string(),
        }]);
        assert!(bad_pass.apply_scene(&scene).is_err());
    }
}

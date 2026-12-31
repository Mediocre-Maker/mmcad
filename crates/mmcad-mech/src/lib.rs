//! Opt-in mechanical mate and assembly extension boundary for `mmcad`.
//!
//! Strictly excluded from default `mmcad`, `mmcad-mcp`, and `mmcad-wasm` builds.
//! Depends exclusively on the zero-dependency `mmcad-ir` crate.

use mmcad_ir::{ExtensionDescriptor, IrScene, ScenePass};

pub const DESCRIPTOR: ExtensionDescriptor = ExtensionDescriptor {
    crate_name: "mmcad-mech",
    domain: "mechanical-assembly",
    capabilities: &["mate-interface-spec", "socket-mate-audit"],
};

/// Declarative mate contract referencing two named sockets in an [`IrScene`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MateInterfaceSpec {
    pub mate_name: String,
    pub node_a: String,
    pub socket_a: String,
    pub node_b: String,
    pub socket_b: String,
}

/// Validates that declared mechanical mate sockets exist on their referenced scene nodes.
#[derive(Debug, Clone, Default)]
pub struct MechAssemblyAuditPass {
    pub mates: Vec<MateInterfaceSpec>,
}

impl MechAssemblyAuditPass {
    pub fn with_mates(mates: Vec<MateInterfaceSpec>) -> Self {
        Self { mates }
    }
}

fn node_has_socket(scene: &IrScene, node_name: &str, socket_name: &str) -> bool {
    let Some(node) = scene.nodes.iter().find(|n| n.name == node_name) else {
        return false;
    };
    node.sockets.iter().any(|s| s.name == socket_name)
        || node
            .mesh_index
            .is_some_and(|mi| scene.meshes[mi].sockets.iter().any(|s| s.name == socket_name))
}

impl ScenePass for MechAssemblyAuditPass {
    fn pass_name(&self) -> &'static str {
        "mmcad-mech::mate_audit"
    }

    fn apply_scene(&self, scene: &IrScene) -> Result<IrScene, String> {
        scene.validate()?;
        for mate in &self.mates {
            if mate.mate_name.trim().is_empty() {
                return Err("mmcad-mech: mate_name must not be empty".to_string());
            }
            if !node_has_socket(scene, &mate.node_a, &mate.socket_a) {
                return Err(format!(
                    "mmcad-mech: mate '{}' missing socket '{}.{}'",
                    mate.mate_name, mate.node_a, mate.socket_a
                ));
            }
            if !node_has_socket(scene, &mate.node_b, &mate.socket_b) {
                return Err(format!(
                    "mmcad-mech: mate '{}' missing socket '{}.{}'",
                    mate.mate_name, mate.node_b, mate.socket_b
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
    fn test_mate_audit_pass_and_missing_socket_error() {
        assert_eq!(DESCRIPTOR.crate_name, "mmcad-mech");
        let scene = IrScene {
            nodes: vec![
                IrNode {
                    name: "base".to_string(),
                    mesh_index: None,
                    transform: IrTransform::default(),
                    parent: None,
                    sockets: vec![IrSocket {
                        name: "bolt_1".to_string(),
                        position: [0.0, 0.0, 4.0],
                        rotation_deg: [0.0, 0.0, 0.0],
                        extras: Vec::new(),
                    }],
                    extras: Vec::new(),
                    is_instance: false,
                },
                IrNode {
                    name: "lid".to_string(),
                    mesh_index: None,
                    transform: IrTransform::default(),
                    parent: None,
                    sockets: vec![IrSocket {
                        name: "bore_1".to_string(),
                        position: [0.0, 0.0, 0.0],
                        rotation_deg: [0.0, 0.0, 0.0],
                        extras: Vec::new(),
                    }],
                    extras: Vec::new(),
                    is_instance: false,
                },
            ],
            ..IrScene::default()
        };
        let pass = MechAssemblyAuditPass::with_mates(vec![MateInterfaceSpec {
            mate_name: "lid_bolt".to_string(),
            node_a: "base".to_string(),
            socket_a: "bolt_1".to_string(),
            node_b: "lid".to_string(),
            socket_b: "bore_1".to_string(),
        }]);
        assert!(pass.apply_scene(&scene).is_ok());

        let bad = MechAssemblyAuditPass::with_mates(vec![MateInterfaceSpec {
            mate_name: "bad_mate".to_string(),
            node_a: "base".to_string(),
            socket_a: "nope".to_string(),
            node_b: "lid".to_string(),
            socket_b: "bore_1".to_string(),
        }]);
        assert!(bad.apply_scene(&scene).is_err());
    }
}

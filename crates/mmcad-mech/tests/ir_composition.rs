use mmcad_core::ir::ScenePass;
use mmcad_core::math::Vec3;
use mmcad_core::mesh::{sockets_insert, SocketAnchor};
use mmcad_core::primitives::make_box;
use mmcad_core::Scene;
use mmcad_mech::{MateInterfaceSpec, MechAssemblyAuditPass};
use mmcad_mesh::ConditioningAuditPass;
use mmcad_model::ModelAuditPass;
use mmcad_rig::{RigHierarchyAuditPass, SocketJointBinding};

#[test]
fn test_all_opt_in_crates_compose_over_shared_mmcad_ir() {
    let mut base = make_box(20.0, 20.0, 4.0, 1);
    sockets_insert(
        &mut base.sockets,
        "mount".to_string(),
        SocketAnchor {
            position: Vec3::new(0.0, 0.0, 2.0),
            rotation_deg: Vec3::ZERO,
            extras: Vec::new(),
        },
    );
    let mut cap = make_box(16.0, 16.0, 2.0, 2);
    sockets_insert(
        &mut cap.sockets,
        "seat".to_string(),
        SocketAnchor {
            position: Vec3::new(0.0, 0.0, -1.0),
            rotation_deg: Vec3::ZERO,
            extras: Vec::new(),
        },
    );

    let mut scene = Scene::new();
    scene.set_part("base", base).unwrap();
    scene.set_part("cap", cap).unwrap();

    let ir0 = scene.to_ir();
    let ir1 = ModelAuditPass.apply_scene(&ir0).unwrap();
    let ir2 = ConditioningAuditPass::with_max_triangles(100)
        .apply_scene(&ir1)
        .unwrap();
    let ir3 = RigHierarchyAuditPass::with_bindings(vec![SocketJointBinding {
        joint_name: "cap_hinge".to_string(),
        node_name: "base".to_string(),
        socket_name: "mount".to_string(),
    }])
    .apply_scene(&ir2)
    .unwrap();
    let ir4 = MechAssemblyAuditPass::with_mates(vec![MateInterfaceSpec {
        mate_name: "cap_on_base".to_string(),
        node_a: "base".to_string(),
        socket_a: "mount".to_string(),
        node_b: "cap".to_string(),
        socket_b: "seat".to_string(),
    }])
    .apply_scene(&ir3)
    .unwrap();

    let restored = Scene::from_ir(&ir4).unwrap();
    assert_eq!(restored.part_names(), vec!["base".to_string(), "cap".to_string()]);
    assert_eq!(restored.get_part("base").unwrap().sockets.len(), 1);
    assert_eq!(restored.get_part("cap").unwrap().sockets.len(), 1);
}

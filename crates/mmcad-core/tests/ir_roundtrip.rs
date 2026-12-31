use mmcad_core::export::LengthUnit;
use mmcad_core::ir::{IrMesh, IrScene, IrTransform};
use mmcad_core::math::Vec3;
use mmcad_core::mesh::{
    extras_get, extras_insert, sockets_insert, CustomAttrKind, ExtraVal, Material, PolyMesh,
    SocketAnchor,
};
use mmcad_core::primitives::make_box;
use mmcad_core::scene::InstanceSpec;
use mmcad_core::{MeshInvariants, Scene};
use std::sync::Arc;

#[test]
fn test_polymesh_ir_roundtrip_preserves_metadata_and_topology() {
    let mut mesh = make_box(20.0, 10.0, 4.0, 7);
    mesh.pivot = Some(Vec3::new(10.0, 0.0, 2.0));
    mesh.smooth_angle_deg = Some(35.0);
    mesh.weighted_normals = true;
    mesh.allow_overlap = true;
    mesh.inverted_shell = true;
    mesh.add_intent("press-fit");
    mesh.sharp_edges = vec![(0, 1)];
    extras_insert(
        &mut mesh.node_extras,
        "role".to_string(),
        ExtraVal::Str("housing".to_string()),
    );
    sockets_insert(
        &mut mesh.sockets,
        "bolt_a".to_string(),
        SocketAnchor {
            position: Vec3::new(5.0, 0.0, 2.0),
            rotation_deg: Vec3::new(0.0, 0.0, 90.0),
            extras: vec![("thread".to_string(), ExtraVal::Str("M3".to_string()))],
        },
    );
    mesh.assign_material(
        Material {
            name: "alloy".to_string(),
            color: [0.5, 0.6, 0.7, 1.0],
            metallic: 0.9,
            roughness: 0.25,
            shader: None,
            extras: vec![("grade".to_string(), ExtraVal::Str("6061".to_string()))],
        },
        None,
    );
    mesh.assign_material_slot("shell_body", None).unwrap();
    mesh.assign_vertex_color([0.25, 0.5, 0.75, 1.0], None);
    mesh.assign_custom_attr("_MASK", CustomAttrKind::Vec3, [1.0, 0.0, 0.5, 0.0], None)
        .unwrap();
    for f in &mut mesh.faces {
        f.uvs = vec![[0.0, 0.0]; f.verts.len()];
        f.uvs2 = vec![[1.0, 0.5]; f.verts.len()];
        f.normals = vec![[0.0, 0.0, 1.0]; f.verts.len()];
    }

    let ir: IrMesh = (&mesh).into();
    assert!(ir.validate().is_ok());

    let restored = PolyMesh::try_from(&ir).unwrap();
    let inv_before = MeshInvariants::compute(&mesh);
    let inv_after = MeshInvariants::compute(&restored);
    assert_eq!(inv_before.verts, inv_after.verts);
    assert_eq!(inv_before.faces, inv_after.faces);
    assert!((inv_before.volume - inv_after.volume).abs() < 1e-9);
    assert_eq!(restored.pivot, mesh.pivot);
    assert_eq!(restored.smooth_angle_deg, Some(35.0));
    assert!(restored.weighted_normals);
    assert!(restored.allow_overlap);
    assert!(restored.inverted_shell);
    assert_eq!(restored.intents, vec!["press-fit".to_string()]);
    assert_eq!(restored.sharp_edges, vec![(0, 1)]);
    assert_eq!(
        extras_get(&restored.node_extras, "role"),
        Some(&ExtraVal::Str("housing".to_string()))
    );
    assert_eq!(restored.sockets.len(), 1);
    assert_eq!(restored.sockets[0].0, "bolt_a");
    assert_eq!(restored.materials[0].name, "alloy");
    assert_eq!(restored.materials[0].extras, mesh.materials[0].extras);
    assert_eq!(restored.faces[0].slot.as_deref(), Some("shell_body"));
    assert_eq!(restored.faces[0].colors, mesh.faces[0].colors);
    assert_eq!(restored.faces[0].uvs, mesh.faces[0].uvs);
    assert_eq!(restored.faces[0].uvs2, mesh.faces[0].uvs2);
    assert_eq!(restored.faces[0].normals, mesh.faces[0].normals);
    assert_eq!(restored.custom_attrs.len(), 1);
    assert!(restored.custom_attrs.contains_key("_MASK"));
}

#[test]
fn test_scene_ir_roundtrip_deduplicates_shared_instances() {
    let proto = Arc::new(make_box(4.0, 4.0, 2.0, 1));
    let mut scene = Scene::new();
    scene.unit = LengthUnit::Cm;
    scene.add_scene_intent("assembly");
    scene
        .set_instance(
            "left",
            InstanceSpec {
                proto: Arc::clone(&proto),
                translation: Vec3::new(-10.0, 0.0, 0.0),
                rotation_deg: Vec3::ZERO,
                scale: Vec3::splat(1.0),
                node_extras: vec![("side".to_string(), ExtraVal::Str("L".to_string()))],
                extra_sockets: Vec::new(),
            },
        )
        .unwrap();
    scene
        .set_instance(
            "right",
            InstanceSpec {
                proto,
                translation: Vec3::new(10.0, 0.0, 0.0),
                rotation_deg: Vec3::new(0.0, 0.0, 45.0),
                scale: Vec3::new(1.0, 2.0, 1.0),
                node_extras: vec![("side".to_string(), ExtraVal::Str("R".to_string()))],
                extra_sockets: Vec::new(),
            },
        )
        .unwrap();

    let ir: IrScene = scene.to_ir();
    assert!(ir.validate().is_ok());
    assert_eq!(ir.meshes.len(), 1, "shared prototype must be deduplicated");
    assert_eq!(ir.nodes.len(), 2);
    assert_eq!(ir.nodes[0].mesh_index, Some(0));
    assert_eq!(ir.nodes[1].mesh_index, Some(0));
    assert_ne!(ir.nodes[1].transform, IrTransform::default());

    let restored = Scene::from_ir(&ir).unwrap();
    assert_eq!(restored.unit, LengthUnit::Cm);
    assert_eq!(restored.scene_intents, vec!["assembly".to_string()]);
    assert_eq!(restored.part_names(), vec!["left".to_string(), "right".to_string()]);
    let li = restored.part_instance("left").unwrap();
    let ri = restored.part_instance("right").unwrap();
    assert!(Arc::ptr_eq(&li.proto, &ri.proto), "prototype Arc sharing preserved");
}

#[test]
fn test_scene_ir_roundtrip_preserves_single_identity_instance() {
    let proto = Arc::new(make_box(2.0, 2.0, 2.0, 1));
    let mut scene = Scene::new();
    scene
        .set_instance(
            "solo",
            InstanceSpec {
                proto,
                translation: Vec3::ZERO,
                rotation_deg: Vec3::ZERO,
                scale: Vec3::splat(1.0),
                node_extras: Vec::new(),
                extra_sockets: Vec::new(),
            },
        )
        .unwrap();

    let ir = scene.to_ir();
    assert!(ir.nodes[0].is_instance);
    let restored = Scene::from_ir(&ir).unwrap();
    assert!(restored.part_instance("solo").is_some());
}

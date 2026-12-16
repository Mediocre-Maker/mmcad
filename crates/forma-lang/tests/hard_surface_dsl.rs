use forma_core::export::LengthUnit;
use forma_core::Scene;
use forma_lang::{eval_script, spec_topic, Dialect};
use std::path::Path;

#[test]
fn test_dsl_bevel_extrude_crease_and_hardsurface_topic() {
    let topic = spec_topic("hardsurface").unwrap();
    assert!(topic.contains("bevel_extrude"));
    assert!(topic.contains("crease("));
    assert!(topic.contains("steel"));

    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let src = r#"
units(m)
_blade = bevel_extrude([(-0.1, 0.0), (0.1, 0.0), (0.0, 0.6)], z0=-0.04, z1=0.04, mode="diamond", angle=36, crease=30)
  | shade("steel", name="blade_steel", edge_accent=0.8)
_axe = extrude2d([(0.05, -0.2), (0.35, -0.3), (0.45, 0.0), (0.35, 0.3), (0.05, 0.2)], z0=-0.04, z1=0.04, bevel="wedge", angle=35, dir=(1, 0), crease=32)
  | move(0.2, 0, 0)
  | shade("bronze", name="axe_bronze")
_plinth = box(0.4, 0.4, 0.2, z0=-0.2)
  | bevel(top_rim, 0.05, angle=38)
  | crease(32)
  | shade("stone", name="base_stone")
prop = merge([_blade, _axe, _plinth]) | align_z0(0) | bake(256)
"#;
    let obs = eval_script(&mut scene, Dialect::Pipe, src).unwrap();
    assert!(obs.ok);
    let m = scene.get_part("prop").unwrap();
    let glb = forma_core::export::write_glb_bytes_with_unit(m, true, LengthUnit::M).unwrap();
    let jlen = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&glb[20..20 + jlen]).unwrap();
    assert_eq!(gltf["materials"].as_array().unwrap().len(), 3);
    assert_eq!(gltf["meshes"][0]["primitives"].as_array().unwrap().len(), 3);
}

#[test]
fn test_all_benchmark_examples_strict() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("examples");

    for fname in [
        "beveled_halberd.fp",
        "beveled_halberd_flat.fp",
        "bronze_brazier.fp",
        "pine_rock_cluster.fp",
    ] {
        let src = std::fs::read_to_string(root.join(fname)).unwrap();
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        let obs = eval_script(&mut scene, Dialect::Pipe, &src).unwrap_or_else(|e| panic!("{fname}: {e}"));
        assert!(obs.ok, "{fname}: obs.ok=false");
        let name = scene.last_part_name().unwrap().to_string();
        let m = scene.get_part(&name).unwrap();
        let inv = forma_core::MeshInvariants::compute(m);
        assert!(inv.watertight && inv.boundary_edges == 0 && inv.non_manifold_edges == 0, "{fname}: {inv:?}");
        if fname.contains("halberd") {
            assert!((inv.size[2] - 6.30).abs() < 1e-4, "{fname}: size={:?}", inv.size);
            assert!(inv.bbox_min[2].abs() < 1e-6, "{fname}: bbox_min={:?}", inv.bbox_min);
        }
    }
}

use forma_core::{LengthUnit, Scene};
use forma_lang::{eval_script, spec_topic, Dialect};

#[test]
fn test_nature_dsl_pipeline_all_principles_strict() {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let script = r#"
units(m)
_crag = hull(count=24, rx=1.1, ry=0.9, rz=0.95, flat_bottom=true, seed=301)
  | subdivide(0.45)
  | displace(strata(freq=3.4, warp=0.5, seed=301), amp=0.05, fade=(0.08, 0.38), pin_bottom=true)
  | align_z0(0)
  | shade("strata", color=(0.28, 0.27, 0.25), accent=(0.56, 0.52, 0.45), moss=(0.25, 0.44, 0.17), moss_nz=0.58, seed=301)
_tree = branches(length=3.3, d=0.38, levels=2, children=4, attach=(0.45, 0.9), angle=52, min_d=0.115, facets=8, seed=301)
  | move(0.15, 0.0, 0.65)
  | shade("bark", seed=301)
_pad = tufts(shape="pad", lobes=4, w=1.2, h=0.42, detail=1, seed=301) | shade("canopy", seed=301)
_tuft = tufts(shape="cone", blades=5, h=0.38, w=0.11, tip_ratio=0.25, seed=301) | shade("foliage", seed=301)
_canopy = place(_pad, _tree | tips(), offset=-0.04, upright=0.85, z_min=1.8, seed=301)
_ledges = _crag | scatter(count=24, min_dist=0.3, seed=301) | filter(min_normal_z=0.55, min_z=0.2, limit=4) | offset(-0.03)
_grass = place(_tuft, _ledges + phyllotaxis(4, r=0.85, h=0.0, z0=0.0, seed=301), upright=0.8, z_min=0.0, seed=301)
prop = merge([_crag, _tree, _canopy, _grass]) | align_z0(0) | intent("organic_socket_assembly") | bake(128)
"#;
    let obs = eval_script(&mut scene, Dialect::Pipe, script).unwrap();
    assert!(obs.ok, "obs={}", obs.text);
    assert_eq!(scene.unit, LengthUnit::M);
    let inv = &obs.parts["prop"];
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
    assert!((inv.bbox_min[2]).abs() < 1e-6);
    let m = scene.get_part("prop").unwrap();
    assert!(m.baked_texture.is_some());
    assert!(spec_topic("nature").unwrap().contains("min_d="));
    assert!(spec_topic("nature").unwrap().contains("tip_ratio="));
}

#[test]
fn test_benchmark_pine_rock_cluster_two_seeds() {
    let base_src = include_str!("../../../examples/pine_rock_cluster.fp");
    for (seed, script) in [
        (301u64, base_src.to_string()),
        (404u64, base_src.replace("build_pine_rock_cluster(301)", "build_pine_rock_cluster(404)")),
    ] {
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        let obs = eval_script(&mut scene, Dialect::Pipe, &script).unwrap();
        assert!(obs.ok, "seed={seed}: obs={}", obs.text);
        let inv = &obs.parts["pine_rock"];
        assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
        assert!(inv.signed_volume > 0.0 && inv.consistent_winding);
        assert!(inv.bbox_min[2].abs() < 1e-5, "seed={seed} min z={}", inv.bbox_min[2]);
        let h = inv.size[2];
        assert!(
            (4.8..=5.4).contains(&h),
            "seed={seed} expected height in 4.8..=5.4, got {h}"
        );
        assert!(
            (8_500..=12_000).contains(&inv.tris),
            "seed={seed} expected tris in 8.5k..12k, got {}",
            inv.tris
        );
    }
}

use forma_core::Scene;
use forma_lang::{eval_script, spec_topic, Dialect};

#[test]
fn test_organic_char_dsl_all_priorities_and_guards() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let script = r#"
units(m)
def _hp(az, el, out=0.0) = on_hull(az, el, out=out, center=(0, 0, 0.90), radius=(0.20, 0.22, 0.22))
head = sphere(0.20, segs=24, at=(0, 0, 0.90))
  | deform("inflate", at=(0.08, -0.17, 0.92), r=0.10, strength=0.02, falloff="smooth", mirror_x=true)
  | deform("flatten", at=(0.0, -0.20, 0.88), r=0.08, dir=(0, -1, 0), strength=0.4)
  | vcolor(0.2, 0.4, 0.6, 0.8, faces="top")
  | smooth_normals()
  | volume_normals(center=(0, 0, 0.90), radius=(0.20, 0.20, 0.20))

hair = strand([_hp(0, 70, -0.02), _hp(8, 42, 0.03), _hp(12, 10, 0.02)],
              width=[0.08, 0.10, 0.0], thick=[0.04, 0.05, 0.0],
              segs=8, subdiv=2, band_attr="_HAIR_BAND", band_id=3.0)

cloak = revolve([(0.0, 0.0), (0.38, 0.0), (0.28, 0.36), (0.18, 0.68), (0.0, 0.68)],
                segs=48, elliptic=(1.15, 0.9), pleats=12, depth=0.14, phase=0.1)

_d3 = [(0,0,0) for i in range(27)]
lat_box = box(0.2, 0.2, 0.2) | deform("lattice", nx=3, ny=3, nz=3, deltas=_d3)

pauldron = loft3d([
  ((0.0, 0.0, 0.65), (0.0, 0.0, 1.0), [(0.2, -0.15), (0.2, 0.15), (-0.2, 0.15), (-0.2, -0.15)]),
  ((0.15, 0.0, 0.78), (0.5, 0.0, 0.85), [(0.14, -0.11), (0.14, 0.11), (-0.14, 0.11), (-0.14, -0.11)])
], segs=16, closed=false, subdiv=2)

ring = loft3d([
  [(1.2 * cos(2*pi*i/8) + 0.2 * cos(2*pi*j/6) * cos(2*pi*i/8),
    1.2 * sin(2*pi*i/8) + 0.2 * cos(2*pi*j/6) * sin(2*pi*i/8),
    0.2 * sin(2*pi*j/6)) for j in range(6)]
  for i in range(8)
], segs=12, closed=true, subdiv=1)

combined = merge([head, hair, cloak, pauldron]) | align_z0(0)
"#;
    let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap();
    assert!(obs.ok, "obs={}", obs.text);
    for p in ["head", "hair", "cloak", "lat_box", "pauldron", "ring", "combined"] {
        let inv = &obs.parts[p];
        assert!(inv.watertight && inv.non_manifold_edges == 0, "{p}: {inv:?}");
    }
    assert_eq!(obs.parts["ring"].genus, 1);

    // Check glTF JSON contains all expected attributes
    let glb = s.export_scene_glb_bytes(true).unwrap();
    let jlen = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&glb[20..20 + jlen]).unwrap();
    let gltf_str = serde_json::to_string(&gltf).unwrap();
    for tok in ["COLOR_0", "_OUTLINE_NORMAL", "_VOLUME_NORMAL", "_HAIR_BAND", "TEXCOORD_0"] {
        assert!(gltf_str.contains(tok), "missing {tok} in scene GLB JSON");
    }

    // Spec topics updated
    assert!(spec_topic("deform").unwrap().contains("mirror_x=false"));
    assert!(spec_topic("curves").unwrap().contains("loft3d("));
    assert!(spec_topic("uv").unwrap().contains("_OUTLINE_NORMAL"));

    // Revolve segs < 2 * pleats emits warning without error
    let mut s_warn = Scene::new();
    s_warn.strict_manifold = true;
    let w_obs = eval_script(
        &mut s_warn,
        Dialect::Pipe,
        "c = revolve([(0,0),(0.5,0),(0.5,0.5),(0,0.5)], segs=10, pleats=8, depth=0.1)",
    )
    .unwrap();
    assert!(w_obs.ok);
    assert!(
        w_obs.warnings.iter().any(|w| w.contains("2 * pleats")),
        "expected pleat aliasing warning, got {:?}",
        w_obs.warnings
    );

    // Error guards
    for (bad, expect) in [
        ("b = box(1,1,1) | vattr(\"BAD\", (1,2,3))", "must begin with '_'"),
        ("b = box(1,1,1) | smooth_normals(\"_lower\")", "uppercase"),
        ("b = box(1,1,1) | deform(\"pull\", r=0)", "positive"),
        ("b = box(1,1,1) | deform(\"pull\", falloff=\"bogus\")", "falloff"),
        ("b = box(1,1,1) | deform(\"lattice\", nx=9, ny=2, nz=2, deltas=[(0,0,0)])", "2..=8"),
        ("r = revolve([(0,0),(1,0),(0,1)], pleats=4, depth=0.9)", "0.85"),
    ] {
        let mut sc = Scene::new();
        sc.strict_manifold = true;
        let err = eval_script(&mut sc, Dialect::Pipe, bad).unwrap_err();
        assert!(err.contains(expect), "for `{bad}`, expected `{expect}`, got `{err}`");
    }

    // Strict mode rolls back when excessive local deform inverts shell
    let mut s_inv = Scene::new();
    s_inv.strict_manifold = true;
    let inv_err = eval_script(
        &mut s_inv,
        Dialect::Pipe,
        "b = box(1, 1, 1) | deform(\"lattice\", corners=[(1,-1,0),(-1,-1,0),(1,1,0),(-1,1,0),(1,-1,1),(-1,-1,1),(1,1,1),(-1,1,1)])",
    )
    .unwrap_err();
    assert!(inv_err.contains("inverted shell"), "inv_err={inv_err}");
}

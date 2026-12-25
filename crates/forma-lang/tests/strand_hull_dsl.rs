use forma_core::export::{write_glb_bytes_with_opts, LengthUnit};
use forma_core::import::read_glb_bytes_with_opts;
use forma_core::{MeshInvariants, Scene};
use forma_lang::{eval_script, spec_topic, Dialect};

#[test]
fn test_strand_on_hull_dsl_ops_and_glb_roundtrip() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let script = r#"
units(m)
def _hp(az, el, out=0.0) = on_hull(az, el, out=out, center=(0, 0, 0.5), radius=(0.42, 0.44, 0.44), crown_volume=0.04, top_lift=0.06)
def _hn(az, el) = on_hull_normal(az, el, center=(0, 0, 0.5), radius=(0.42, 0.44, 0.44), crown_volume=0.04, top_lift=0.06)

head = sphere(1.0, segs=24) | scale(0.42, 0.44, 0.44) | move(0, 0, 0.5)
  | mat("skin", color=(0.90, 0.75, 0.64), metallic=0.0, roughness=0.65)

bang = strand([_hp(0, 74, -0.04), _hp(6, 48, 0.05), _hp(12, 20, 0.08), _hp(14, 0, 0.04)],
              width=[0.18, 0.24, 0.16, 0.0],
              normal=[_hn(0, 74), _hn(6, 48), _hn(12, 20), _hn(14, 0)],
              twist=12.0, segs=8, blunt=false, subdiv=2)
  | mat("hair", color=(0.14, 0.12, 0.16), metallic=0.05, roughness=0.55)

horn_pair = strand([_hp(40, 40, -0.05), _hp(56, 56, 0.16), _hp(64, 72, 0.34), _hp(50, 84, 0.48)],
                   width=[0.16, 0.12, 0.07, 0.0],
                   thick=[0.16, 0.12, 0.07, 0.0],
                   segs=8, subdiv=2)
  | mirror(x)
  | mat("horn", color=(0.82, 0.76, 0.62), metallic=0.08, roughness=0.42)

merged = union([head, bang, horn_pair]) | smooth(38) | align_z0(0)
subsurfed = bang | subsurf(1, crease=true) | color(0.2, 0.2, 0.3)
lowpoly = merged | decimate(0.6)
blunt_rod = strand([(0, 0, 0), (0, 0, 1.0)], width=0.22, thick=0.14, twist=45, segs=6, blunt=true, subdiv=0) | crease(30)
"#;
    let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap();
    assert!(obs.ok, "obs={}", obs.text);
    for part in ["merged", "subsurfed", "lowpoly", "blunt_rod"] {
        let inv = &obs.parts[part];
        assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0, "{part}: {inv:?}");
        assert!(inv.signed_volume > 0.0, "{part}: non-positive volume");
    }
    assert!(obs.parts["lowpoly"].tris < obs.parts["merged"].tris);

    let merged_mesh = s.get_part("merged").unwrap();
    for quant in [false, true] {
        let glb = write_glb_bytes_with_opts(merged_mesh, true, LengthUnit::M, quant).unwrap();
        let imp = read_glb_bytes_with_opts(&glb, None).unwrap();
        let inv = MeshInvariants::compute(&imp);
        assert!(inv.is_valid_solid(), "quant={quant}: {inv:?}");
    }

    assert!(spec_topic("curves").unwrap().contains("strand("));
    assert!(spec_topic("curves").unwrap().contains("on_hull("));
    assert!(spec_topic("nature").unwrap().contains("on_hull_normal"));
}

#[test]
fn test_strand_on_hull_dsl_error_handling_and_clamp_warnings() {
    for (code, expected) in [
        ("s = strand([(0,0,0)], width=0.2)", "at least 2 path points"),
        ("s = strand([(0,0,0), (0,0,1)], widht=0.2)", "did you mean 'width'"),
        ("s = strand([(0,0,0), (0,0,1)], width=[0.2, 0.1, 0.05])", "width length (3) must match path length (2)"),
        ("s = strand([(0,0,0), (0,0,1)], thick=[0.1, 0.05, 0.01])", "thick length (3) must match path length (2)"),
        ("s = strand([(0,0,0), (0,0,1)], normal=[(0,1,0), (0,1,0), (0,1,0)])", "normal length (3) must match path length (2)"),
        ("s = strand([(0,0,0), (0,0,1)], segs=2)", "segs"),
        ("s = strand([(0,0,0), (0,0,1)], subdiv=-1)", "subdiv"),
        ("p = on_hull(0, 95)", "-90..=90"),
        ("n = on_hull_normal(0, -100)", "-90..=90"),
        ("p = on_hull(0, 0, radius=(0, 0.4, 0.4))", "positive ellipsoid radius"),
        ("p = on_hull(0, 0, crow_volum=0.1)", "did you mean 'crown_volume'"),
    ] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        let err = eval_script(&mut s, Dialect::Pipe, code)
            .expect_err(&format!("expected error for `{code}`"));
        assert!(
            err.to_lowercase().contains(&expected.to_lowercase()),
            "for `{code}`, expected `{expected}`, got `{err}`"
        );
    }

    // Clamp warning for segs > 64 and subdiv > 16
    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs = eval_script(&mut s, Dialect::Pipe, "s = strand([(0,0,0), (0,0,1)], width=0.2, segs=80, subdiv=20)").unwrap();
    assert!(obs.ok);
    assert!(obs.warnings.iter().any(|w| w.contains("strand: segs=80 clamped to 64")));
    assert!(obs.warnings.iter().any(|w| w.contains("strand: subdiv=20 clamped to 16")));
}

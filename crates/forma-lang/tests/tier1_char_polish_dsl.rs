use forma_core::Scene;
use forma_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE};

fn tri_count(s: &Scene, name: &str) -> usize {
    s.get_part(name)
        .unwrap()
        .faces
        .iter()
        .map(|f| f.verts.len().saturating_sub(2))
        .sum()
}

#[test]
fn test_tier1_dsl_all_five_features_and_aliases() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let script = r#"
units(m)
_coarse = box(0.3, 0.3, 0.3)
lat_zero = _coarse | deform("lattice", nx=2, ny=2, nz=2, deltas=[(0,0,0),(0,0,0),(0,0,0),(0,0,0),(0,0,0.02),(0,0,0.02),(0,0,0.02),(0,0,0.02)], subdivs=0)
lat_ad_coarse = _coarse | deform("lattice", nx=2, ny=2, nz=2, deltas=[(0,0,0),(0,0,0),(0,0,0),(0,0,0),(0,0,0.02),(0,0,0.02),(0,0,0.02),(0,0,0.02)], adaptive=true)
_dense = sphere(0.2, segs=18)
lat_ad_dense = _dense | deform("lattice", nx=2, ny=2, nz=2, deltas=[(0,0,0),(0,0,0),(0,0,0),(0,0,0),(0,0,0.02),(0,0,0.02),(0,0,0.02),(0,0,0.02)], adaptive=true)
dense_ref = _dense

blade = loft3d([
  [(0.0, 0.06, 0.0), (0.02, 0.0, 0.0), (0.0, -0.06, 0.0), (-0.02, 0.0, 0.0)],
  [(0.0, 0.04, 0.45), (0.015, 0.0, 0.45), (0.0, -0.04, 0.45), (-0.015, 0.0, 0.45)]
], segs=16, sharp_corners=true, crease_angle=35.0)
  | mat("steel", color=(0.7, 0.75, 0.82, 0.9), metallic=0.9, roughness=0.2)
  | slot("blade_edge")
  | project_uv(mode=planar, axis="x", bounds=None, uv_rect=(0.0, 0.0, 0.5, 1.0), channel=0, faces=None)
  | pack_oct_normals(src="_OUTLINE_NORMAL", range="01")

_proxy = sphere(0.25, segs=16, at=(0.5, 0, 0.25))
shell_part = box(0.28, 0.28, 0.28, at=(0.5, 0, 0.25))
  | bevel(all, 0.02, segs=1)
  | shell(0.03, open_top=true)
  | lod(ratio=0.45, strict=true, preserve_creases=true, preserve_uv=true)
  | transfer_normals(_proxy, blend=0.85, attr=None, faces=None)
  | project_uv(mode=cylindrical, axis="z", channel=0)
  | oct_normals(range=snorm)
  | material_slot("shell_body")
"#;
    let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap();
    assert!(obs.ok, "obs={}", obs.text);

    assert_eq!(tri_count(&s, "lat_zero"), 12);
    assert!(tri_count(&s, "lat_ad_coarse") > 12);
    assert_eq!(tri_count(&s, "lat_ad_dense"), tri_count(&s, "dense_ref"));
    assert!(s.get_part("blade").unwrap().has_uvs2());
    assert!(!s.get_part("blade").unwrap().sharp_edges.is_empty());
    assert!(s.get_part("shell_part").unwrap().has_explicit_normals());
    assert!(s.get_part("shell_part").unwrap().has_uvs2());

    let glb = s.export_scene_glb_bytes(false).unwrap();
    let jlen = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&glb[20..20 + jlen]).unwrap();
    assert!(gltf["materials"].as_array().unwrap().iter().any(|m| m["alphaMode"].as_str() == Some("BLEND")));
}

#[test]
fn test_macro_call_budget_bumped_and_recursion_guarded() {
    // >4,096 non-recursive macro calls must succeed cleanly (old cap was 4,096)
    let mut s = Scene::new();
    s.strict_manifold = true;
    let mut script = String::from("def id(x) = x\n");
    for i in 0..5 {
        script.push_str(&format!("_s{i} = [id(j) for j in range(1000)]\n"));
    }
    script.push_str("b = box(1, 1, 1)\n");
    let obs = eval_script(&mut s, Dialect::Pipe, &script).unwrap();
    assert!(obs.ok, "5000 macro calls should succeed: {}", obs.text);

    // Direct infinite recursion still fails at MAX_MACRO_DEPTH = 48
    let mut s_rec = Scene::new();
    let err = eval_script(&mut s_rec, Dialect::Pipe, "def f(x) = f(x)\nb = box(f(1), 1, 1)")
        .unwrap_err();
    assert!(err.contains("48") && err.contains("depth"), "err={err}");

    // Mutual infinite recursion still fails at MAX_MACRO_DEPTH = 48
    let mut s_mut = Scene::new();
    let err_m = eval_script(
        &mut s_mut,
        Dialect::Pipe,
        "def a(x) = b(x)\ndef b(x) = a(x)\np = box(a(1), 1, 1)",
    )
    .unwrap_err();
    assert!(err_m.contains("48") && err_m.contains("depth"), "err_m={err_m}");
}

#[test]
fn test_spec_topics_document_tier1_formulas() {
    for tok in ["decimate(", "slot(", "transfer_normals(", "project_uv(", "oct_normals(", "sharp_corners="] {
        assert!(SPEC_PIPE.contains(tok), "SPEC_PIPE missing {tok}");
    }
    let uv = spec_topic("uv").unwrap();
    assert!(uv.contains("project_uv(") && uv.contains("oct_normals("));
    assert!(uv.contains("GLSL/WGSL decode") && uv.contains("max(-n.z, 0.0)"));
    assert!(uv.contains("z/+z -> (x,y)") && uv.contains("-x -> (max.y-y,z)"));
    let def = spec_topic("deform").unwrap();
    assert!(def.contains("adaptive=false") && def.contains("subdivs=0"));
    let crv = spec_topic("curves").unwrap();
    assert!(crv.contains("sharp_corners=false") && crv.contains("crease_angle=35.0"));
}

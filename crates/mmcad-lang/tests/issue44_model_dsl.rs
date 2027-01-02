use mmcad_core::invariants::MeshInvariants;
use mmcad_core::{check_printability, LengthUnit, PrintCheckConfig, Scene};
use mmcad_lang::{eval_script, Dialect};

#[test]
fn test_dsl_issue44_example_weld_strict_all_quad_sides() {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let script = r#"
torso = station_loft([(84,15,9,10.5,2.2),(102,13,9,8.5,2.3),(126,16.5,11.5,10.5,2.5),(142,12,6.5,8.5),(146,6.2,5.6,6.6)], open="end")
neck  = station_loft([(146,6.2,5.6,6.6),(152,5.6,5.4,6)], start_ring=ring_of(torso,"end"))
body  = weld([torso, neck])
"#;
    let obs = eval_script(&mut scene, Dialect::Pipe, script).unwrap();
    assert!(obs.ok, "obs={}", obs.text);
    assert_eq!(scene.part_names(), vec!["body".to_string()]);
    let body = scene.get_part("body").unwrap();
    let inv = MeshInvariants::compute(body);
    assert!(inv.watertight, "inv={inv:?}");
    assert_eq!(inv.non_manifold_edges, 0);
    assert_eq!(inv.boundary_edges, 0);
    assert_eq!(inv.components, 1);
    assert_eq!(inv.genus, 0);

    let mut side_quads = 0usize;
    let mut cap_tris = 0usize;
    for f in &body.faces {
        if f.tags.iter().any(|t| t == "side") {
            assert_eq!(f.verts.len(), 4, "side face must be quad, tags={:?}", f.tags);
            side_quads += 1;
        } else {
            assert!(
                f.tags.iter().any(|t| t == "ring_start" || t == "ring_end"),
                "unexpected non-cap non-side face tags={:?}",
                f.tags
            );
            assert_eq!(f.verts.len(), 3);
            cap_tris += 1;
        }
    }
    assert!(side_quads > 0 && cap_tris == 64);
}

#[test]
fn test_dsl_station_loft_mismatch_and_unwelded_strict_fail() {
    let mut s1 = Scene::new();
    s1.strict_manifold = true;
    let err_cnt = eval_script(
        &mut s1,
        Dialect::Pipe,
        r#"
a = station_loft([(0,10,8,8,2),(20,8,6,6,2)], segs=32, open="end")
b = station_loft([(20,8,6,6,2),(30,6,5,5,2)], segs=24, open="start")
c = weld([a, b])
"#,
    )
    .unwrap_err();
    assert!(err_cnt.contains("count mismatch"), "err={err_cnt}");

    let mut s2 = Scene::new();
    s2.strict_manifold = true;
    let err_pos = eval_script(
        &mut s2,
        Dialect::Pipe,
        r#"
a = station_loft([(0,10,8,8,2),(20,8,6,6,2)], segs=32, open="end")
b = station_loft([(20.5,8,6,6,2),(30.5,6,5,5,2)], segs=32, open="start")
c = weld([a, b])
"#,
    )
    .unwrap_err();
    assert!(err_pos.contains("position mismatch"), "err={err_pos}");

    // Unwelded open loft left in public scope MUST fail --strict.
    let mut s3 = Scene::new();
    s3.strict_manifold = true;
    let err_open = eval_script(
        &mut s3,
        Dialect::Pipe,
        r#"open_tube = station_loft([(0,10,8,8,2),(20,8,6,6,2)], open="end")"#,
    )
    .unwrap_err();
    assert!(
        err_open.contains("non-manifold") || err_open.contains("WT=false"),
        "err={err_open}"
    );

    // Same script passes under --no-strict and exposes boundary edges.
    let mut s4 = Scene::new();
    s4.strict_manifold = false;
    let obs = eval_script(
        &mut s4,
        Dialect::Pipe,
        r#"open_tube = station_loft([(0,10,8,8,2),(20,8,6,6,2)], segs=24, open="end")"#,
    )
    .unwrap();
    assert!(!obs.parts["open_tube"].watertight);
    assert_eq!(obs.parts["open_tube"].boundary_edges, 24);
}

#[test]
fn test_dsl_three_part_chain_weld_and_hem_wall_thickness() {
    let mut s_chain = Scene::new();
    s_chain.strict_manifold = true;
    let chain_script = r#"
pelvis = station_loft([station(0,14,10,11,2.2), station(20,15,9,10.5,2.2)], open="end")
torso  = station_loft([station(20,15,9,10.5,2.2), station(50,16.5,11,10,2.4), station(70,6.5,5.6,6.4,2.0)], start_ring=ring_of(pelvis,"end"), open="both")
neck   = station_loft([station(70,6.5,5.6,6.4,2.0), station(78,5.8,5.4,6.0,2.0)], start_ring=ring_of(torso,"end"))
figure = weld([pelvis, torso, neck])
"#;
    let obs = eval_script(&mut s_chain, Dialect::Pipe, chain_script).unwrap();
    assert!(obs.ok);
    let fig = s_chain.get_part("figure").unwrap();
    let inv = MeshInvariants::compute(fig);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0 && inv.components == 1);

    // Hemmed sleeve: --strict AND measured wall thickness equals thickness within 1%.
    let mut s_hem = Scene::new();
    s_hem.strict_manifold = true;
    let t_target = 1.6;
    let hem_script = format!(
        r#"
sleeve = station_loft([(0,9.0,9.0,9.0,2.0),(24,8.0,8.0,8.0,2.0),(48,7.0,7.0,7.0,2.0)], segs=48, rings=25, open="end")
  | hem(end="end", thickness={t_target}, turn=10.0, flare=0.6)
section(sleeve, 43.0)
"#
    );
    let obs = eval_script(&mut s_hem, Dialect::Pipe, &hem_script).unwrap();
    assert!(obs.ok, "obs={}", obs.text);
    let sleeve = s_hem.get_part("sleeve").unwrap();
    let inv = MeshInvariants::compute(sleeve);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0 && inv.components == 1);

    // Measure wall thickness directly across the hemmed zone (z=40.5..=46.5) via inward-normal rays.
    let mut tris = Vec::new();
    for fi in 0..sleeve.faces.len() {
        for [a, b, c] in sleeve.triangulate_face(fi) {
            tris.push((fi, sleeve.verts[a], sleeve.verts[b], sleeve.verts[c]));
        }
    }
    let ray_tri = |orig: mmcad_core::math::Vec3, dir: mmcad_core::math::Vec3, a: mmcad_core::math::Vec3, b: mmcad_core::math::Vec3, c: mmcad_core::math::Vec3| -> Option<f64> {
        let e1 = b - a;
        let e2 = c - a;
        let h = dir.cross(e2);
        let det = e1.dot(h);
        if det.abs() < 1e-12 { return None; }
        let inv = 1.0 / det;
        let s = orig - a;
        let u = inv * s.dot(h);
        if !(0.0..=1.0).contains(&u) { return None; }
        let q = s.cross(e1);
        let v = inv * dir.dot(q);
        if v < 0.0 || u + v > 1.0 { return None; }
        let t = inv * e2.dot(q);
        if t > 1e-5 { Some(t) } else { None }
    };
    let mut measured = Vec::new();
    for (fi, f) in sleeve.faces.iter().enumerate() {
        let c = sleeve.face_centroid(fi);
        if (40.5..=46.5).contains(&c.z) && f.tags.iter().any(|t| t == "side") {
            let n = sleeve.face_normal(fi);
            if n.z.abs() < 0.3 {
                // Only cast from outer wall faces (outward radial dot > 0).
                let r_xy = mmcad_core::math::Vec3::new(c.x, c.y, 0.0);
                if r_xy.dot(n) > 0.0 {
                    let origin = c - n * 1e-4;
                    let mut best = f64::INFINITY;
                    for &(tfi, a, b, cc) in &tris {
                        if tfi == fi { continue; }
                        if let Some(d) = ray_tri(origin, -n, a, b, cc) {
                            if d < best { best = d; }
                        }
                    }
                    if best < 20.0 {
                        measured.push(best + 1e-4);
                    }
                }
            }
        }
    }
    assert!(!measured.is_empty(), "expected wall thickness ray samples in hem zone");
    let mean_wall = measured.iter().sum::<f64>() / (measured.len() as f64);
    let rel_err = (mean_wall - t_target).abs() / t_target;
    assert!(
        rel_err < 0.01,
        "hem wall thickness mean={mean_wall:.6} vs target={t_target:.6} (rel_err={:.4}%)",
        rel_err * 100.0
    );

    let cfg = PrintCheckConfig {
        unit: LengthUnit::Mm,
        min_wall_mm: 1.0,
        max_overhang_deg: 60.0,
        bed_mm: None,
    };
    let report = check_printability(sleeve, &cfg);
    assert!(report.watertight && report.manifold);
    if let Some(mw) = report.min_wall_mm {
        let dfm_rel = (mw - t_target).abs() / t_target;
        assert!(dfm_rel < 0.05, "dfm min_wall={mw:.4} vs target={t_target:.4}");
    }
}

#[test]
fn test_dsl_curved_path_rmf_with_folds_and_hem_strict() {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let script = r#"
_arm_path = bezier([(0,0,0),(12,4,6),(26,2,14),(40,-5,20),(52,-6,24)], segs=24)
sleeve = station_loft(
    [(0,7.2,6.8,6.8,2.0),(22,5.8,5.6,5.6,2.0),(44,4.8,4.6,4.6,2.0)],
    path=_arm_path,
    segs=32,
    rings=29,
    open="end",
    folds=[
        ([(6,-30),(22,12),(38,50)], 4.8, 0.85),
        ([(10,145),(24,175),(39,-160)], 4.4, -0.55)
    ]
) | hem(end="end", thickness=1.1, turn=6.5, flare=0.35)
"#;
    let obs = eval_script(&mut scene, Dialect::Pipe, script).unwrap();
    assert!(obs.ok, "obs={}", obs.text);
    let inv = &obs.parts["sleeve"];
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0 && inv.components == 1);
    assert!(inv.volume > 0.0);
}

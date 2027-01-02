use mmcad_ir::IrMesh;
use mmcad_model::math::{det_sin_cos, MonotoneCubic, PathCurve, Vec3, PI};
use mmcad_model::{
    build_ring_schedule, build_station_loft, hem_mesh, ring_of, sample_station_schedule,
    weld_meshes, FoldStroke, HemEnd, HemSpec, LoftOpen, RingEnd, StationLoftSpec,
    StationRow,
};
use std::collections::BTreeMap;

fn signed_volume(mesh: &IrMesh) -> f64 {
    let mut vol6 = 0.0;
    for tri in mesh.triangulate_indices() {
        let a = Vec3::from_array(mesh.verts[tri[0]]);
        let b = Vec3::from_array(mesh.verts[tri[1]]);
        let c = Vec3::from_array(mesh.verts[tri[2]]);
        vol6 += a.dot(b.cross(c));
    }
    vol6 / 6.0
}

fn edge_stats(mesh: &IrMesh) -> (usize, usize, usize) {
    let mut map: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
    for f in &mesh.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            let key = if u < v { (u, v) } else { (v, u) };
            map.entry(key).or_default().push((u, v));
        }
    }
    let mut boundary = 0usize;
    let mut non_manifold = 0usize;
    let mut bad_winding = 0usize;
    for es in map.values() {
        match es.len() {
            1 => boundary += 1,
            2 => {
                if es[0].0 == es[1].0 && es[0].1 == es[1].1 {
                    bad_winding += 1;
                }
            }
            _ => non_manifold += 1,
        }
    }
    (boundary, non_manifold, bad_winding)
}

#[test]
fn test_constant_rows_reproduce_elliptic_cylinder_volume() {
    let a = 12.0;
    let b = 8.0;
    let h = 40.0;
    for segs in [32usize, 64] {
        let mut spec = StationLoftSpec::new(vec![
            StationRow::simple(0.0, a, b, b, 2.0),
            StationRow::simple(h, a, b, b, 2.0),
        ]);
        spec.segs = Some(segs);
        spec.rings = Some(5);
        let mesh = build_station_loft(&spec).unwrap();
        let (bdry, nm, bw) = edge_stats(&mesh);
        assert_eq!((bdry, nm, bw), (0, 0, 0));

        let vol = signed_volume(&mesh);
        let (sin_step, _) = det_sin_cos(2.0 * PI / (segs as f64));
        let exact_faceted = 0.5 * (segs as f64) * a * b * sin_step * h;
        let analytic = PI * a * b * h;
        let rel_faceted = (vol - exact_faceted).abs() / exact_faceted;
        let rel_analytic = (vol - analytic).abs() / analytic;
        assert!(
            rel_faceted < 1e-9,
            "segs={segs}: vol={vol:.6} vs exact_faceted={exact_faceted:.6} (rel={rel_faceted:.3e})"
        );
        let max_analytic_err = if segs == 32 { 0.007 } else { 0.002 };
        assert!(
            rel_analytic < max_analytic_err,
            "segs={segs}: rel_analytic={rel_analytic:.6} exceeded {max_analytic_err}"
        );
    }

    // Asymmetric front != back elliptic cylinder.
    let (front, back) = (7.0, 11.0);
    let mut asym = StationLoftSpec::new(vec![
        StationRow::simple(0.0, a, front, back, 2.0),
        StationRow::simple(h, a, front, back, 2.0),
    ]);
    asym.segs = Some(64);
    let mesh = build_station_loft(&asym).unwrap();
    let vol = signed_volume(&mesh);
    let analytic_asym = 0.5 * PI * a * (front + back) * h;
    assert!((vol - analytic_asym).abs() / analytic_asym < 0.003);
}

#[test]
fn test_monotone_cubic_exact_knots_and_zero_overshoot() {
    // Includes sharp peak where classic Catmull-Rom / natural cubic overshoots (e.g. 17.5 -> 17.82).
    let rows = vec![
        StationRow::simple(84.0, 15.0, 9.0, 10.5, 2.2),
        StationRow::simple(102.0, 13.0, 9.0, 8.5, 2.3),
        StationRow::simple(126.0, 17.5, 11.5, 10.5, 2.5),
        StationRow::simple(142.0, 12.0, 6.5, 8.5, 2.0),
        StationRow::simple(146.0, 6.2, 5.6, 6.6, 2.0),
    ];
    let samples = sample_station_schedule(&rows, 49).unwrap();
    let sched = build_ring_schedule(&rows, 49).unwrap();
    assert_eq!(sched.len(), 49);

    // Every table knot must appear verbatim and match exact values.
    for row in &rows {
        let hit = samples
            .iter()
            .find(|st| (st.s - row.s).abs() < 1e-12)
            .expect("missing exact knot");
        assert!((hit.half_width - row.half_width).abs() < 1e-12);
        assert!((hit.front - row.front).abs() < 1e-12);
        assert!((hit.back - row.back).abs() < 1e-12);
        assert!((hit.square - row.square).abs() < 1e-12);
    }

    // Zero overshoot across every intermediate station in every span.
    let mut max_overshoot = 0.0f64;
    for st in &samples {
        let wi = rows.windows(2).position(|w| st.s >= w[0].s - 1e-12 && st.s <= w[1].s + 1e-12).unwrap();
        let r0 = rows[wi];
        let r1 = rows[wi + 1];
        for (val, a, b) in [
            (st.half_width, r0.half_width, r1.half_width),
            (st.front, r0.front, r1.front),
            (st.back, r0.back, r1.back),
            (st.square, r0.square, r1.square),
        ] {
            let lo = a.min(b);
            let hi = a.max(b);
            if val < lo {
                max_overshoot = max_overshoot.max(lo - val);
            } else if val > hi {
                max_overshoot = max_overshoot.max(val - hi);
            }
        }
    }
    assert_eq!(max_overshoot, 0.0, "detected overshoot={max_overshoot}");

    // Direct spike/plateau test on MonotoneCubic.
    let sp = MonotoneCubic::new(
        vec![0.0, 1.0, 2.0, 3.0, 4.0],
        vec![0.0, 0.0, 10.0, 10.0, 0.0],
    )
    .unwrap();
    for i in 0..=400 {
        let x = 4.0 * (i as f64) / 400.0;
        let y = sp.eval(x);
        assert!((0.0..=10.0).contains(&y), "overshoot at x={x}: y={y}");
    }
}

#[test]
fn test_shared_ring_weld_and_mismatch_errors() {
    let mut torso_spec = StationLoftSpec::new(vec![
        StationRow::simple(84.0, 15.0, 9.0, 10.5, 2.2),
        StationRow::simple(102.0, 13.0, 9.0, 8.5, 2.3),
        StationRow::simple(126.0, 16.5, 11.5, 10.5, 2.5),
        StationRow::simple(142.0, 12.0, 6.5, 8.5, 2.0),
        StationRow::simple(146.0, 6.2, 5.6, 6.6, 2.0),
    ]);
    torso_spec.open = LoftOpen::End;
    torso_spec.segs = Some(32);
    let torso = build_station_loft(&torso_spec).unwrap();
    let shared = ring_of(&torso, RingEnd::End).unwrap();
    assert_eq!(shared.len(), 32);

    let mut neck_spec = StationLoftSpec::new(vec![
        StationRow::simple(146.0, 6.2, 5.6, 6.6, 2.0),
        StationRow::simple(152.0, 5.6, 5.4, 6.0, 2.0),
    ]);
    neck_spec.start_ring = Some(shared.clone());
    let neck = build_station_loft(&neck_spec).unwrap();

    let body = weld_meshes(&[torso.clone(), neck], 1e-5).unwrap();
    let (bdry, nm, bw) = edge_stats(&body);
    assert_eq!((bdry, nm, bw), (0, 0, 0));
    assert!(signed_volume(&body) > 0.0);
    for f in &body.faces {
        if f.tags.iter().any(|t| t == "side") {
            assert_eq!(f.verts.len(), 4, "all side faces must be quads");
        } else {
            assert!(
                f.tags.iter().any(|t| t == "ring_start" || t == "ring_end"),
                "only end caps may be triangulated"
            );
        }
    }

    // Ring count mismatch (32 vs 24).
    let mut bad_cnt = StationLoftSpec::new(vec![
        StationRow::simple(146.0, 6.2, 5.6, 6.6, 2.0),
        StationRow::simple(152.0, 5.6, 5.4, 6.0, 2.0),
    ]);
    bad_cnt.segs = Some(24);
    bad_cnt.open = LoftOpen::Start;
    let err_cnt = weld_meshes(&[torso.clone(), build_station_loft(&bad_cnt).unwrap()], 1e-5)
        .unwrap_err();
    assert!(err_cnt.contains("count mismatch"), "err={err_cnt}");

    // Ring position mismatch (0.4 mm offset).
    let mut bad_pos = StationLoftSpec::new(vec![
        StationRow::simple(146.4, 6.2, 5.6, 6.6, 2.0),
        StationRow::simple(152.4, 5.6, 5.4, 6.0, 2.0),
    ]);
    bad_pos.segs = Some(32);
    bad_pos.open = LoftOpen::Start;
    let err_pos = weld_meshes(&[torso, build_station_loft(&bad_pos).unwrap()], 1e-5)
        .unwrap_err();
    assert!(err_pos.contains("position mismatch"), "err={err_pos}");
}

#[test]
fn test_hem_watertight_and_rmf_folds() {
    let mut sleeve_spec = StationLoftSpec::new(vec![
        StationRow::simple(0.0, 8.0, 8.0, 8.0, 2.0),
        StationRow::simple(40.0, 7.0, 7.0, 7.0, 2.0),
    ]);
    sleeve_spec.open = LoftOpen::End;
    sleeve_spec.segs = Some(32);
    sleeve_spec.rings = Some(17);
    let open_sleeve = build_station_loft(&sleeve_spec).unwrap();
    let hemmed = hem_mesh(
        &open_sleeve,
        &HemSpec {
            end: HemEnd::End,
            thickness: 1.4,
            turn: Some(8.0),
            flare: 0.4,
        },
    )
    .unwrap();
    let (bdry, nm, bw) = edge_stats(&hemmed);
    assert_eq!((bdry, nm, bw), (0, 0, 0));
    assert!(signed_volume(&hemmed) > 0.0);

    // RMF stays smoothly oriented across an S-curve inflection with fold strokes.
    let s_path = vec![
        [0.0, 0.0, 0.0],
        [10.0, 8.0, 5.0],
        [20.0, 10.0, 12.0],
        [30.0, 2.0, 18.0],
        [40.0, -8.0, 22.0],
        [52.0, -10.0, 24.0],
    ];
    let curve = PathCurve::new(&s_path).unwrap();
    let arcs: Vec<f64> = (0..=20).map(|i| curve.total_len() * (i as f64) / 20.0).collect();
    let frames = curve.rmf_frames(&arcs);
    for w in frames.windows(2) {
        assert!(
            w[0].u.dot(w[1].u) > 0.8,
            "RMF frame flipped across inflection: dot={}",
            w[0].u.dot(w[1].u)
        );
    }

    let mut folded = StationLoftSpec::new(vec![
        StationRow::simple(0.0, 7.5, 7.0, 7.0, 2.0),
        StationRow::simple(26.0, 6.2, 6.0, 6.0, 2.0),
        StationRow::simple(52.0, 5.0, 4.8, 4.8, 2.0),
    ]);
    folded.path = Some(s_path);
    folded.segs = Some(32);
    folded.rings = Some(25);
    folded.folds = vec![FoldStroke {
        points: vec![(8.0, -25.0), (26.0, 15.0), (44.0, 45.0)],
        width: 5.0,
        height: 1.0,
    }];
    let folded_mesh = build_station_loft(&folded).unwrap();
    let (bdry, nm, bw) = edge_stats(&folded_mesh);
    assert_eq!((bdry, nm, bw), (0, 0, 0));
    assert!(signed_volume(&folded_mesh) > 0.0);
    assert!(folded_mesh.aabb().is_some());
}

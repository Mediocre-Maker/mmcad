use mmcad_core::boolean::{has_overlapping_components, has_self_intersections, BoolOp};
use mmcad_core::deform::solidify_mesh;
use mmcad_core::export::LengthUnit;
use mmcad_core::invariants::MeshInvariants;
use mmcad_core::math::Vec3;
use mmcad_core::ops::{bevel_edges, extrude_faces, inset_faces, shell_solid};
use mmcad_core::primitives::{
    make_box, make_cylinder, make_extrude_2d, make_revolve, make_sweep, make_tube,
};
use mmcad_core::selector::{EdgeSelector, FaceSelector};
use mmcad_core::{check_printability, PrintCheckConfig, Scene};
use std::time::Instant;

#[test]
fn test_strict_single_shell_self_intersection_and_path_guards() {
    // 1. Negative extrude plunging back into the solid self-intersects and must fail --strict
    for dist in [-0.5_f64, -2.0, -3.0] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        s.add_box("b", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
        assert!(
            s.extrude("b", &FaceSelector::Top, dist, None).is_err(),
            "negative extrude dist={dist} must fail strict mode"
        );

        let raw = extrude_faces(&make_box(2.0, 2.0, 2.0, 1), &FaceSelector::Top, dist, None, 2).unwrap();
        assert!(has_self_intersections(&raw), "dist={dist} must be flagged self-intersecting");
        let dfm = check_printability(&raw, &PrintCheckConfig::default());
        assert!(!dfm.pass);
        assert!(dfm.errors.iter().any(|e| e.code == "self_intersection"));
    }

    // 2. Plunged inset self-crossing opposite face fails --strict
    let mut si = Scene::new();
    si.strict_manifold = true;
    si.add_box("b", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    assert!(
        si.inset("b", &FaceSelector::Top, 0.3, -2.5).is_err(),
        "plunged inset crossing bottom face must fail strict mode"
    );

    // 3. Self-crossing figure-8 tube fails --strict
    let fig8 = [
        Vec3::new(-2.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(2.0, 2.0, 0.0),
        Vec3::new(2.0, -2.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(-2.0, 1.0, 0.0),
    ];
    let mut st = Scene::new();
    st.strict_manifold = true;
    assert!(
        st.add_tube("t", &fig8, 0.3, 12, false).is_err(),
        "self-crossing figure-8 tube must fail strict mode"
    );

    // 4. Degenerate duplicate, closing, and 180-deg backtrack paths/profiles rejected
    assert!(make_tube(
        &[Vec3::ZERO, Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0)],
        0.1,
        12,
        false,
        1
    )
    .is_err());
    assert!(make_tube(
        &[
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::ZERO,
        ],
        0.1,
        12,
        true,
        2
    )
    .is_err());
    assert!(make_tube(
        &[
            Vec3::ZERO,
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
        ],
        0.1,
        12,
        false,
        3
    )
    .is_err());
    assert!(make_sweep(
        &[(-0.1, -0.1), (0.1, -0.1), (0.0, 0.1)],
        &[Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO],
        false,
        4
    )
    .is_err());
    // Closing duplicate vertex is auto-cleaned (3 distinct points -> valid prism); <3 distinct points rejected.
    assert!(make_extrude_2d(&[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)], 0.0, 1.0, 5).is_ok());
    assert!(make_extrude_2d(&[(0.0, 0.0), (1.0, 0.0), (0.0, 0.0)], 0.0, 1.0, 5).is_err());
    assert!(make_revolve(&[(-0.2, 0.0), (1.0, 1.0)], 16, 6).is_err());
    assert!(make_revolve(&[(f64::NAN, 0.0), (1.0, 1.0)], 16, 7).is_err());
}

#[test]
fn test_scale_invariant_isoperimetric_volume_across_units() {
    // Valid micro-scale solid (1e-5 cube) stays valid across mm, cm, m, in
    let tiny = make_box(1e-5, 1e-5, 1e-5, 1);
    let tinv = MeshInvariants::compute(&tiny);
    assert!(!tinv.has_negligible_volume());
    assert!(tinv.is_valid_solid());
    assert_eq!(tinv.degenerate_faces, 0);

    for unit in [LengthUnit::Mm, LengthUnit::Cm, LengthUnit::M, LengthUnit::In] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        s.unit = unit;
        let inv = s.add_box("micro", 1e-5, 1e-5, 1e-5, Vec3::ZERO).unwrap();
        assert!(inv.is_valid_solid(), "micro cube failed for unit {unit}");
    }

    // Collapsed pancake & sliver needles fail scale-invariant check at both macro and micro scales
    for (sx, sy, sz) in [
        (1000.0, 1000.0, 1e-10),
        (1e-3, 1e-3, 1e-13),
        (1.0, 1e-10, 1e-10),
    ] {
        let m = make_box(sx, sy, sz, 2);
        let inv = MeshInvariants::compute(&m);
        assert!(
            inv.has_negligible_volume(),
            "collapsed solid ({sx}, {sy}, {sz}) must fail has_negligible_volume"
        );
        let mut s = Scene::new();
        s.strict_manifold = true;
        assert!(s.set_part("collapsed", m).is_err());
    }
}

#[test]
fn test_extreme_1e4_scale_ratio_booleans_and_noop_guard() {
    // 1. box(10000, 10000, 10) | cut(cyl(0.5, 20)) -> ratio 1e4
    let mut s1 = Scene::new();
    s1.strict_manifold = true;
    s1.add_box("plate", 10_000.0, 10_000.0, 10.0, Vec3::ZERO).unwrap();
    s1.add_cyl("hole", 0.5, 20.0, 24, Vec3::ZERO, 'z').unwrap();
    let inv1 = s1.boolean_parts("plate", "hole", BoolOp::Difference, false).unwrap();
    assert!(inv1.is_valid_solid() && inv1.genus == 1, "1e4 plate cut failed: {inv1:?}");
    let exp_cut_vol = std::f64::consts::PI * 0.25 * 10.0;
    let actual_cut = 1_000_000_000.0 - inv1.volume;
    assert!((actual_cut - exp_cut_vol).abs() < 0.5, "cut vol={actual_cut} exp={exp_cut_vol}");

    // 2. 10000x10000x10000 cube | cut(cyl(0.5, 10002)) -> ratio 1e4 on all 3 axes
    let mut s2 = Scene::new();
    s2.strict_manifold = true;
    s2.add_box("cube", 10_000.0, 10_000.0, 10_000.0, Vec3::ZERO).unwrap();
    s2.add_cyl("hole", 0.5, 10_002.0, 24, Vec3::ZERO, 'z').unwrap();
    let inv2 = s2.boolean_parts("cube", "hole", BoolOp::Difference, false).unwrap();
    assert!(inv2.is_valid_solid() && inv2.genus == 1, "1e4 cube cut failed: {inv2:?}");

    // 3. box(1000, 1000, 10) | cut(cyl(0.05, 20)) -> ratio 1e4
    let mut s3 = Scene::new();
    s3.strict_manifold = true;
    s3.add_box("plate", 1_000.0, 1_000.0, 10.0, Vec3::ZERO).unwrap();
    s3.add_cyl("hole", 0.05, 20.0, 24, Vec3::ZERO, 'z').unwrap();
    let inv3 = s3.boolean_parts("plate", "hole", BoolOp::Difference, false).unwrap();
    assert!(inv3.is_valid_solid() && inv3.genus == 1, "1000/0.05 cut failed: {inv3:?}");

    // 4. Off-center 1e4 cut near plate edge
    let mut s4 = Scene::new();
    s4.strict_manifold = true;
    s4.add_box("plate", 10_000.0, 10_000.0, 10.0, Vec3::ZERO).unwrap();
    s4.add_cyl("hole", 0.5, 20.0, 24, Vec3::new(4_990.0, 0.0, 0.0), 'z').unwrap();
    let inv4 = s4.boolean_parts("plate", "hole", BoolOp::Difference, false).unwrap();
    assert!(inv4.is_valid_solid() && inv4.genus == 1, "offcenter 1e4 cut failed: {inv4:?}");

    // 5. Extreme unresolvable scale ratio returns Err instead of silent unmodified no-op
    let huge = make_box(1e10, 1e10, 1e10, 1);
    let mut speck = make_cylinder(1e-7, 1e-7, 16, 2);
    speck.translate(Vec3::new(0.0, 0.0, 5e9));
    assert!(
        mmcad_core::boolean::boolean_op(&huge, &speck, BoolOp::Difference, None, 3).is_err(),
        "collapsed extreme-ratio tool must error instead of silent no-op"
    );
}

#[test]
fn test_holed_and_notched_shell_solidify_and_bevel_reliability() {
    // 1. Center through-holed box: open shell, closed shell, solidify, vertical/top/outer bevels
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("base", 40.0, 30.0, 20.0, Vec3::ZERO).unwrap();
    s.add_cyl("bore", 5.0, 30.0, 32, Vec3::ZERO, 'z').unwrap();
    s.boolean_parts("base", "bore", BoolOp::Difference, false).unwrap();
    let holed = (**s.get_part("base").unwrap()).clone();

    let sh_open = shell_solid(&holed, 2.0, true, 10).unwrap();
    let inv_open = MeshInvariants::compute(&sh_open);
    assert!(inv_open.is_valid_solid() && inv_open.genus == 1);
    assert!(!has_self_intersections(&sh_open));
    let sec_floor = mmcad_core::spatial::section_z(&sh_open, -9.0);
    assert_eq!(sec_floor.loops, 2);
    let sec_wall = mmcad_core::spatial::section_z(&sh_open, 0.0);
    assert_eq!(sec_wall.loops, 4);
    let dfm_open = check_printability(&sh_open, &PrintCheckConfig::default());
    assert!(dfm_open.pass, "holed open shell failed DFM: {}", dfm_open.summary_text());
    assert!((dfm_open.min_wall_mm.unwrap() - 2.0).abs() < 0.05);

    let sh_closed = shell_solid(&holed, 2.0, false, 11).unwrap();
    let inv_closed = MeshInvariants::compute(&sh_closed);
    assert!(inv_closed.is_valid_solid() && inv_closed.genus == 2 && inv_closed.components == 2);
    assert!(!has_overlapping_components(&sh_closed));
    assert!(!has_self_intersections(&sh_closed));

    let sol_open = solidify_mesh(&holed, 2.0, -1.0, true, 12).unwrap();
    let inv_sol = MeshInvariants::compute(&sol_open);
    assert!(inv_sol.is_valid_solid() && inv_sol.genus == 1);
    assert!((inv_sol.volume - inv_open.volume).abs() < 1e-3);

    for (sel, segs, label) in [
        (EdgeSelector::Vertical, 3usize, "vert"),
        (EdgeSelector::TopRim, 2, "top_rim"),
        (EdgeSelector::OuterRim, 1, "outer_rim"),
    ] {
        let bev = bevel_edges(&holed, &sel, 2.0, segs, 13).unwrap();
        let binv = MeshInvariants::compute(&bev);
        assert!(binv.is_valid_solid() && binv.genus == 1, "{label} bevel invalid: {binv:?}");
        assert!(!has_self_intersections(&bev), "{label} bevel self-intersects");
    }

    // Excessive shell thickness on holed box must error cleanly instead of corrupting
    assert!(shell_solid(&holed, 11.0, true, 14).is_err());

    // 2. Off-center through-holed box preserves exact hole position and wall thickness
    let mut soff = Scene::new();
    soff.strict_manifold = true;
    soff.add_box("b", 40.0, 30.0, 20.0, Vec3::ZERO).unwrap();
    soff.add_cyl("h", 4.0, 30.0, 24, Vec3::new(10.0, 0.0, 0.0), 'z').unwrap();
    soff.boolean_parts("b", "h", BoolOp::Difference, false).unwrap();
    let inv_off = soff.shell("b", 2.0, true).unwrap();
    assert!(inv_off.is_valid_solid() && inv_off.genus == 1);
    let dfm_off = soff.check_printability(None, &PrintCheckConfig::default()).unwrap();
    assert!(dfm_off.pass && (dfm_off.min_wall_mm.unwrap() - 2.0).abs() < 0.05);

    // 3. Notched box preserves notch across shell & bevel
    let mut sn = Scene::new();
    sn.strict_manifold = true;
    sn.add_box("b", 40.0, 30.0, 20.0, Vec3::new(0.0, 0.0, 10.0)).unwrap();
    sn.add_box("notch", 10.0, 10.0, 30.0, Vec3::new(20.0, 0.0, 10.0)).unwrap();
    sn.boolean_parts("b", "notch", BoolOp::Difference, false).unwrap();
    let notched = (**sn.get_part("b").unwrap()).clone();
    let nsh = shell_solid(&notched, 2.0, true, 20).unwrap();
    assert!(MeshInvariants::compute(&nsh).is_valid_solid());
    assert!(check_printability(&nsh, &PrintCheckConfig::default()).pass);
    let nbv = bevel_edges(&notched, &EdgeSelector::Vertical, 2.0, 2, 21).unwrap();
    assert!(MeshInvariants::compute(&nbv).is_valid_solid());
    assert!(!has_self_intersections(&nbv));
    let nbt = bevel_edges(&notched, &EdgeSelector::TopRim, 2.0, 2, 22).unwrap();
    assert!(MeshInvariants::compute(&nbt).is_valid_solid());
    assert!(!has_self_intersections(&nbt));

    // 4. Concave L-shape uniform 2mm shell + extrude2d with holes
    let l_shape = make_extrude_2d(
        &[(0.0, 0.0), (40.0, 0.0), (40.0, 15.0), (15.0, 15.0), (15.0, 40.0), (0.0, 40.0)],
        0.0,
        20.0,
        30,
    )
    .unwrap();
    let l_sh = shell_solid(&l_shape, 2.0, true, 31).unwrap();
    let l_dfm = check_printability(&l_sh, &PrintCheckConfig::default());
    assert!(l_dfm.pass && (l_dfm.min_wall_mm.unwrap() - 2.0).abs() < 0.05);

    let holed_ext = mmcad_core::curves::make_extrude_2d_with_holes(
        &[(-20.0, -15.0), (20.0, -15.0), (20.0, 15.0), (-20.0, 15.0)],
        &[vec![(-4.0, -4.0), (4.0, -4.0), (4.0, 4.0), (-4.0, 4.0)]],
        0.0,
        20.0,
        32,
    )
    .unwrap();
    let h_bev = bevel_edges(&holed_ext, &EdgeSelector::Vertical, 2.0, 2, 33).unwrap();
    assert!(MeshInvariants::compute(&h_bev).genus == 1 && !has_self_intersections(&h_bev));
    let h_sh = shell_solid(&holed_ext, 2.0, true, 34).unwrap();
    assert!(MeshInvariants::compute(&h_sh).genus == 1 && check_printability(&h_sh, &PrintCheckConfig::default()).pass);
}

/// Time of the fastest of up to 40 runs in milliseconds; stops at the first one below `limit`.
/// A busy machine can only make a run longer, so this tells how long the work itself takes.
fn fastest_ms(limit: f64, mut run: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..40 {
        let t0 = Instant::now();
        run();
        best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
        if best < limit {
            break;
        }
    }
    best
}

#[test]
fn test_bvh_multishell_overlap_accuracy_and_speed() {
    // 1. 256 disjoint grid shells pass quickly
    let tile = make_box(0.5, 0.5, 0.5, 1);
    let mut grid = tile.clone();
    for ix in 0..16 {
        for iy in 0..16 {
            if ix == 0 && iy == 0 {
                continue;
            }
            let mut inst = tile.clone();
            inst.translate(Vec3::new(ix as f64, iy as f64, 0.0));
            grid.append_mesh(&inst);
        }
    }
    let disjoint_ms = fastest_ms(50.0, || assert!(!has_overlapping_components(&grid)));
    assert!(disjoint_ms < 50.0, "256-shell disjoint overlap check took {disjoint_ms:.2}ms");

    // 2. One overlapping shell inside 65 shells is detected accurately
    let mut bad_grid = make_box(0.5, 0.5, 0.5, 2);
    for ix in 0..8 {
        for iy in 0..8 {
            if ix == 0 && iy == 0 {
                continue;
            }
            let mut inst = tile.clone();
            inst.translate(Vec3::new(ix as f64, iy as f64, 0.0));
            bad_grid.append_mesh(&inst);
        }
    }
    let mut intruder = make_box(0.5, 0.5, 0.5, 3);
    intruder.translate(Vec3::new(5.2, 5.2, 0.0));
    bad_grid.append_mesh(&intruder);
    assert!(has_overlapping_components(&bad_grid));
    let mut s = Scene::new();
    s.strict_manifold = true;
    assert!(s.set_part("overlap", bad_grid).is_err());

    // 3. 64 diagonal overlapping-AABB cylinders (non-intersecting in 3D) run fast via BVH
    let mut diag_cyl = make_cylinder(0.2, 20.0, 32, 4);
    diag_cyl.rotate_deg(45.0, 45.0, 0.0);
    let mut diag_mesh = diag_cyl.clone();
    for i in 1..64 {
        let mut inst = diag_cyl.clone();
        inst.translate(Vec3::new(0.6 * (i as f64), 0.0, 0.0));
        diag_mesh.append_mesh(&inst);
    }
    let diag_ms = fastest_ms(100.0, || assert!(!has_overlapping_components(&diag_mesh)));
    assert!(diag_ms < 100.0, "64-shell diagonal BVH overlap check took {diag_ms:.2}ms");

    // 4. Solid-inside-solid containment is caught
    let outer = make_box(4.0, 4.0, 4.0, 5);
    let inner_solid = make_box(1.0, 1.0, 1.0, 6);
    let mut nested = outer.clone();
    nested.append_mesh(&inner_solid);
    assert!(has_overlapping_components(&nested));
}

#[test]
fn test_uniform_inset_edge_offsets_and_fit_errors() {
    // 1. 10 x 2 rectangle inset by 0.4 -> exact 9.2 x 1.2 inner face (uniform 0.4 on every side)
    let rect = make_box(10.0, 2.0, 2.0, 1);
    let ins = inset_faces(&rect, &FaceSelector::Top, 0.4, 0.0, 2).unwrap();
    let inv = MeshInvariants::compute(&ins);
    assert!(inv.is_valid_solid());

    let inner_fi = ins
        .faces
        .iter()
        .position(|f| f.has_tag("inner"))
        .expect("missing inner face");
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &vi in &ins.faces[inner_fi].verts {
        let p = ins.verts[vi];
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    assert!((min_x - (-4.6)).abs() < 1e-6, "min_x={min_x}");
    assert!((max_x - 4.6).abs() < 1e-6, "max_x={max_x}");
    assert!((min_y - (-0.6)).abs() < 1e-6, "min_y={min_y}");
    assert!((max_y - 0.6).abs() < 1e-6, "max_y={max_y}");

    // 2. Concave L-shape inset by 1.0 succeeds uniformly, while oversized amt=8.0 fails cleanly
    let l_shape = make_extrude_2d(
        &[(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0)],
        0.0,
        2.0,
        3,
    )
    .unwrap();
    let l_ins = inset_faces(&l_shape, &FaceSelector::Top, 1.0, -0.5, 4).unwrap();
    let l_inv = MeshInvariants::compute(&l_ins);
    assert!(l_inv.is_valid_solid() && !has_self_intersections(&l_ins));
    let mut l_inner_min_x = f64::INFINITY;
    let mut l_inner_max_x = f64::NEG_INFINITY;
    let mut l_inner_min_y = f64::INFINITY;
    let mut l_inner_max_y = f64::NEG_INFINITY;
    let mut l_inner_cnt = 0usize;
    for f in l_ins.faces.iter().filter(|f| f.has_tag("inner")) {
        l_inner_cnt += 1;
        for &v in &f.verts {
            let p = l_ins.verts[v];
            l_inner_min_x = l_inner_min_x.min(p.x);
            l_inner_max_x = l_inner_max_x.max(p.x);
            l_inner_min_y = l_inner_min_y.min(p.y);
            l_inner_max_y = l_inner_max_y.max(p.y);
        }
    }
    assert!(l_inner_cnt > 0);
    assert!(
        (l_inner_min_x - 1.0).abs() < 1e-6
            && (l_inner_max_x - 9.0).abs() < 1e-6
            && (l_inner_min_y - 1.0).abs() < 1e-6
            && (l_inner_max_y - 9.0).abs() < 1e-6
    );
    assert!(inset_faces(&l_shape, &FaceSelector::Top, 8.0, 0.0, 5).is_err());

    // 3. Invalid/unfit inset amounts return clear errors
    assert!(inset_faces(&rect, &FaceSelector::Top, 1.0, 0.0, 6).is_err());
    assert!(inset_faces(&rect, &FaceSelector::Top, 1.5, 0.0, 7).is_err());
    assert!(inset_faces(&rect, &FaceSelector::Top, 0.0, 0.0, 8).is_err());
    assert!(inset_faces(&rect, &FaceSelector::Top, -0.2, 0.0, 9).is_err());
    assert!(inset_faces(&rect, &FaceSelector::Top, f64::NAN, 0.0, 10).is_err());
}

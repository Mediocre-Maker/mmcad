use mmcad_core::boolean::{
    boolean_batch, boolean_op, has_overlapping_components, has_self_intersections, BoolOp,
};
use mmcad_core::deform::solidify_mesh;
use mmcad_core::dfm::meshes_strictly_interpenetrate;
use mmcad_core::export::{write_step_bytes_with_unit, LengthUnit};
use mmcad_core::import::{import_mesh_bytes_with_meta, read_step_bytes, read_step_bytes_with_unit};
use mmcad_core::math::Vec3;
use mmcad_core::mesh::PolyMesh;
use mmcad_core::ops::{array_linear, array_radial_ex, extrude_faces, inset_faces, shell_solid};
use mmcad_core::primitives::{
    make_box, make_cylinder, make_extrude_2d, make_loft, make_revolve, make_sphere, make_tube,
};
use mmcad_core::selector::FaceSelector;
use mmcad_core::{MeshInvariants, Scene};
use smallvec::smallvec;
use std::f64::consts::PI;

fn assert_valid_solid(m: &PolyMesh, label: &str) -> MeshInvariants {
    let inv = MeshInvariants::compute(m);
    assert!(
        inv.is_valid_solid(),
        "{label}: expected valid solid, got {inv:?}"
    );
    assert!(
        !has_self_intersections(m),
        "{label}: expected no self-intersections"
    );
    inv
}

#[test]
fn test_issue21_1_strict_non_union_patterns_zero_vol_and_self_intersections() {
    let b = make_box(2.0, 2.0, 2.0, 1);

    // 1. Non-union overlapping pattern outputs rejected under strict_manifold
    let arr_lin = array_linear(&b, 2, Vec3::new(1.0, 0.0, 0.0), false, 2).unwrap();
    let arr_rad = array_radial_ex(&b, 3, 0.5, 'z', false, 3).unwrap();
    let mut b2 = b.clone();
    b2.translate(Vec3::new(0.8, 0.0, 0.0));
    let mut joined = b.clone();
    joined.append_mesh(&b2);

    for (name, mesh) in [("arr_lin", arr_lin), ("arr_rad", arr_rad), ("joined", joined)] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        let err = s.set_part(name, mesh).unwrap_err().to_string();
        assert!(
            err.contains("overlap"),
            "{name}: expected overlap rejection under strict, got: {err}"
        );
    }

    // 2. Zero-volume primitives rejected or flagged as negligible volume under strict
    let sq = vec![(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    assert!(make_extrude_2d(&sq, 2.0, 2.0, 4).is_err());
    for (name, mesh) in [
        ("zero_box", make_box(0.0, 1.0, 1.0, 5)),
        ("zero_cyl", make_cylinder(0.0, 2.0, 16, 6)),
        (
            "zero_loft",
            make_loft(&[(0.0, sq.clone()), (0.0, sq.clone())], 16, 7).unwrap(),
        ),
        (
            "flat_revolve",
            make_revolve(&[(1.0, 0.0), (2.0, 0.0)], 16, 8).unwrap(),
        ),
    ] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        assert!(
            s.set_part(name, mesh).is_err(),
            "{name}: expected strict rejection for zero-volume primitive"
        );
    }

    // 3. Single-shell self-intersections: negative extrusions (including past opposite face)
    let top_sel = FaceSelector::parse_simple("top").unwrap();
    for plunge in [-1.5, -3.0] {
        let plunged = extrude_faces(&b, &top_sel, plunge, None, 9).unwrap();
        assert!(
            has_self_intersections(&plunged),
            "expected self-intersection for top extrude plunge={plunge}"
        );
        let mut s = Scene::new();
        s.strict_manifold = true;
        assert!(s.set_part("plunged", plunged).is_err());
    }

    // 4. shared == 1 opposite-edge triangle piercing must be caught by has_self_intersections
    let mut pierce = PolyMesh::new();
    let v0 = pierce.add_vert(Vec3::new(0.0, 0.0, 0.0)); // shared vertex
    let v1 = pierce.add_vert(Vec3::new(2.0, -1.0, 0.0));
    let v2 = pierce.add_vert(Vec3::new(2.0, 1.0, 0.0));
    let v3 = pierce.add_vert(Vec3::new(1.0, 0.0, -1.0));
    let v4 = pierce.add_vert(Vec3::new(1.0, 0.0, 1.0));
    pierce.add_face(smallvec![v0, v1, v2], 10, None);
    pierce.add_face(smallvec![v0, v3, v4], 10, None);
    assert!(
        has_self_intersections(&pierce),
        "expected shared==1 edge-piercing triangle pair to be detected"
    );

    // 5. Tubes with repeated/closing/backtracking points or tight self-crossing bends
    assert!(make_tube(
        &[Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)],
        0.1,
        12,
        false,
        11
    )
    .is_err());
    assert!(make_tube(
        &[Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0), Vec3::ZERO],
        0.1,
        12,
        false,
        12
    )
    .is_err());
    let closing_open = make_tube(
        &[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 2.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
        ],
        0.3,
        12,
        false,
        13,
    )
    .unwrap();
    assert!(has_self_intersections(&closing_open));

    let tight_bend = make_tube(
        &[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.2, 0.3, 0.0),
        ],
        0.45,
        12,
        false,
        14,
    )
    .unwrap();
    assert!(has_self_intersections(&tight_bend));
}

#[test]
fn test_issue21_2_multi_shell_overlap_broadphase_parity_and_scaling() {
    let unit = make_box(1.0, 1.0, 1.0, 1);

    // 1. Disjoint 10x10 grid => false
    let row = array_linear(&unit, 10, Vec3::new(2.0, 0.0, 0.0), false, 2).unwrap();
    let grid = array_linear(&row, 10, Vec3::new(0.0, 2.0, 0.0), false, 3).unwrap();
    assert!(!has_overlapping_components(&grid));

    // 2. Touching coplanar faces => standard overlap true, strict interpenetration false
    let touching = array_linear(&unit, 2, Vec3::new(1.0, 0.0, 0.0), false, 4).unwrap();
    assert!(has_overlapping_components(&touching));
    let mut unit_touch = unit.clone();
    unit_touch.translate(Vec3::new(1.0, 0.0, 0.0));
    assert!(!meshes_strictly_interpenetrate(&unit, &unit_touch, 1e-6));

    // 3. Partially overlapping => true
    let partial = array_linear(&unit, 2, Vec3::new(0.5, 0.0, 0.0), false, 5).unwrap();
    assert!(has_overlapping_components(&partial));
    let mut unit_part = unit.clone();
    unit_part.translate(Vec3::new(0.5, 0.0, 0.0));
    assert!(meshes_strictly_interpenetrate(&unit, &unit_part, 1e-6));

    // 4. Nested positive-in-positive => true
    let mut nested = make_box(4.0, 4.0, 4.0, 6);
    nested.append_mesh(&make_box(1.0, 1.0, 1.0, 7));
    assert!(has_overlapping_components(&nested));

    // 5. Negative cavity inside positive shell => false
    let mut hollow = make_box(4.0, 4.0, 4.0, 8);
    let mut cavity = make_box(2.0, 2.0, 2.0, 9);
    cavity.flip_winding();
    hollow.append_mesh(&cavity);
    assert!(!has_overlapping_components(&hollow));

    // 6. Positive core inside negative cavity inside positive outer shell => false
    let mut cored = hollow.clone();
    cored.append_mesh(&make_box(0.8, 0.8, 0.8, 10));
    assert!(!has_overlapping_components(&cored));

    // 7. Disjoint diagonal rods whose AABBs all overlap on X and Y
    let mut rod = make_box(300.0, 0.4, 0.4, 11);
    rod.rotate_deg(0.0, 0.0, 45.0);
    let rods_row = array_linear(&rod, 20, Vec3::new(1.0, -1.0, 0.0), false, 12).unwrap();
    let rods_200 = array_linear(&rods_row, 10, Vec3::new(20.0, -20.0, 0.0), false, 13).unwrap();
    assert!(!has_overlapping_components(&rods_200));
}

#[test]
fn test_issue21_3_extreme_ratio_1e4_cuts() {
    // 1. 1e4 plate with centered through-hole
    let plate = make_box(10_000.0, 10_000.0, 10.0, 1);
    let hole = make_cylinder(0.5, 20.0, 32, 2);
    let cut_center = boolean_op(&plate, &hole, BoolOp::Difference, Some("hole"), 3).unwrap();
    let inv_c = assert_valid_solid(&cut_center, "1e4_center_hole");
    assert_eq!(inv_c.genus, 1);
    assert!(inv_c.volume < 1e9 - 7.0);

    // 2. 1e4 plate with off-center through-hole
    let mut hole_off = make_cylinder(0.5, 20.0, 32, 4);
    hole_off.translate(Vec3::new(4_900.0, 4_900.0, 0.0));
    let cut_off = boolean_op(&plate, &hole_off, BoolOp::Difference, Some("hole"), 5).unwrap();
    let inv_o = assert_valid_solid(&cut_off, "1e4_offcenter_hole");
    assert_eq!(inv_o.genus, 1);

    // 3. 1e4 batch two-hole cut
    let mut h1 = make_cylinder(0.5, 20.0, 24, 6);
    h1.translate(Vec3::new(-4_000.0, -4_000.0, 0.0));
    let mut h2 = make_cylinder(0.5, 20.0, 24, 7);
    h2.translate(Vec3::new(4_000.0, 4_000.0, 0.0));
    let cut_batch = boolean_batch(&plate, &[h1, h2], BoolOp::Difference, Some("hole"), 8).unwrap();
    let inv_b = assert_valid_solid(&cut_batch, "1e4_batch_two_holes");
    assert_eq!(inv_b.genus, 2);

    // 4. 1e4 cube with blind pocket and internal cavity
    let cube = make_box(10_000.0, 10_000.0, 10_000.0, 9);
    let mut pocket = make_box(1.0, 1.0, 2.0, 10);
    pocket.translate(Vec3::new(0.0, 0.0, 5_000.0));
    let cut_pocket = boolean_op(&cube, &pocket, BoolOp::Difference, Some("pocket"), 11).unwrap();
    let inv_p = assert_valid_solid(&cut_pocket, "1e4_blind_pocket");
    assert!(inv_p.faces > 6);

    let inner = make_box(1.0, 1.0, 1.0, 12);
    let cut_cav = boolean_op(&cube, &inner, BoolOp::Difference, Some("cavity"), 13).unwrap();
    let inv_cav = assert_valid_solid(&cut_cav, "1e4_internal_cavity");
    assert_eq!(inv_cav.components, 2);

    // 5. Sub-tolerance cutter must error rather than silently returning unmodified cube
    let huge = make_box(1e10, 1e10, 1e10, 14);
    let speck = make_cylinder(1e-7, 1e-6, 12, 15);
    assert!(
        boolean_op(&huge, &speck, BoolOp::Difference, None, 16).is_err(),
        "expected extreme sub-tolerance cut to return Err"
    );
}

#[test]
fn test_issue21_5_step_bspline_knot_multiplicity_guard_and_roundtrip() {
    // 1. Malicious knot multiplicities must be rejected immediately before allocation
    let make_malicious_step = |u_deg: usize, u_mults: &str, u_knots: &str, ctrl: &str| {
        format!(
            "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n\
             #1=CARTESIAN_POINT('',(0.0,0.0,0.0));\n\
             #2=CARTESIAN_POINT('',(1.0,0.0,0.0));\n\
             #3=CARTESIAN_POINT('',(2.0,0.0,0.0));\n\
             #4=CARTESIAN_POINT('',(0.0,1.0,0.0));\n\
             #5=CARTESIAN_POINT('',(1.0,1.0,0.5));\n\
             #6=CARTESIAN_POINT('',(2.0,1.0,0.0));\n\
             #7=CARTESIAN_POINT('',(0.0,2.0,0.0));\n\
             #8=CARTESIAN_POINT('',(1.0,2.0,0.0));\n\
             #9=CARTESIAN_POINT('',(2.0,2.0,0.0));\n\
             #10=B_SPLINE_SURFACE_WITH_KNOTS('',{u_deg},2,{ctrl},.UNSPECIFIED.,.F.,.F.,.F.,({u_mults}),(3,3),({u_knots}),(0.0,1.0),.UNSPECIFIED.);\n\
             ENDSEC;\nEND-ISO-10303-21;\n"
        )
    };
    let grid3x3 = "((#1,#2,#3),(#4,#5,#6),(#7,#8,#9))";
    for payload in [
        make_malicious_step(2, "2147483647,2147483647", "0.0,1.0", grid3x3),
        make_malicious_step(2, "100000,100000", "0.0,1.0", grid3x3),
        make_malicious_step(2, "5,5", "0.0,1.0", grid3x3),
        make_malicious_step(2, "2,2", "0.0,1.0", grid3x3),
        make_malicious_step(17, "18,18", "0.0,1.0", grid3x3),
    ] {
        let err = read_step_bytes_with_unit(payload.as_bytes()).unwrap_err();
        assert!(
            err.contains("B_SPLINE_SURFACE_WITH_KNOTS"),
            "unexpected error for malicious STEP: {err}"
        );
    }

    // 2. Complex entity form with huge multiplicity is also rejected
    let complex_bad = "\
        ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n\
        #1=CARTESIAN_POINT('',(0.0,0.0,0.0));\n\
        #2=CARTESIAN_POINT('',(1.0,0.0,0.0));\n\
        #3=CARTESIAN_POINT('',(2.0,0.0,0.0));\n\
        #10=(BOUNDED_SURFACE() B_SPLINE_SURFACE(2,2,((#1,#2,#3),(#1,#2,#3),(#1,#2,#3)),.UNSPECIFIED.,.F.,.F.,.F.) \
        B_SPLINE_SURFACE_WITH_KNOTS((999999999,999999999),(3,3),(0.0,1.0),(0.0,1.0),.UNSPECIFIED.) \
        GEOMETRIC_REPRESENTATION_ITEM() REPRESENTATION_ITEM('') SURFACE());\n\
        ENDSEC;\nEND-ISO-10303-21;\n";
    let cerr = read_step_bytes_with_unit(complex_bad.as_bytes()).unwrap_err();
    assert!(cerr.contains("exceeds safe upper bound"), "cerr={cerr}");

    // 3. Valid bounded quadratic B-spline surface patch imports cleanly
    let valid_bspline = make_malicious_step(2, "3,3", "0.0,1.0", grid3x3);
    let (bs_mesh, bs_unit) = read_step_bytes_with_unit(valid_bspline.as_bytes()).unwrap();
    assert_eq!(bs_unit, LengthUnit::Mm);
    assert_eq!(bs_mesh.faces.len(), 64);

    // 4. Internal STEP export -> read_step_bytes round-trip preserves topology, volume, and unit
    let box_m = make_box(20.0, 10.0, 5.0, 1);
    for unit in [LengthUnit::Mm, LengthUnit::In] {
        let bytes = write_step_bytes_with_unit(&box_m, unit).unwrap();
        let (rt, det_unit) = read_step_bytes_with_unit(&bytes).unwrap();
        assert_eq!(det_unit, unit);
        let inv = assert_valid_solid(&rt, "step_roundtrip");
        assert!((inv.volume - 1000.0).abs() < 1e-4, "vol={}", inv.volume);
        assert!((inv.size[0] - 20.0).abs() < 1e-4);
        assert!((inv.size[1] - 10.0).abs() < 1e-4);
        assert!((inv.size[2] - 5.0).abs() < 1e-4);
        let rt_mesh = read_step_bytes(&bytes).unwrap();
        assert_valid_solid(&rt_mesh, "step_roundtrip_mesh");
    }

    // 5. Public import_mesh_bytes_with_meta stays limited to glb/3mf/stl/obj and rejects .step/.stp
    let step_bytes = write_step_bytes_with_unit(&box_m, LengthUnit::Mm).unwrap();
    for ext in ["step", "stp"] {
        let err = import_mesh_bytes_with_meta(&step_bytes, ext, None).unwrap_err();
        assert!(
            err.contains("unsupported import extension"),
            "ext={ext}, err={err}"
        );
    }
}

#[test]
fn test_issue22_1_shell_holes_notches_and_curved_open_top() {
    // 1. Box with two through-holes and a side notch preserves all inner/outer walls
    let base = make_box(40.0, 20.0, 12.0, 1);
    let mut h1 = make_cylinder(3.0, 20.0, 20, 2);
    h1.translate(Vec3::new(-10.0, 0.0, 0.0));
    let mut h2 = make_cylinder(3.0, 20.0, 20, 3);
    h2.translate(Vec3::new(10.0, 0.0, 0.0));
    let mut notch = make_box(6.0, 6.0, 20.0, 4);
    notch.translate(Vec3::new(0.0, 10.0, 0.0));
    let holed = boolean_batch(&base, &[h1, h2, notch], BoolOp::Difference, None, 5).unwrap();
    let shelled_holed = shell_solid(&holed, 1.2, true, 6).unwrap();
    let inv_h = assert_valid_solid(&shelled_holed, "holed_notched_shell");
    assert_eq!(inv_h.components, 1);
    assert_eq!(inv_h.genus, 2);

    // 2. shell(open_top=true) and solidify_mesh on sphere yield single open hollow shell
    let sph = make_sphere(10.0, 32, 16, 7);
    for (label, m) in [
        ("sphere_shell", shell_solid(&sph, 1.5, true, 8).unwrap()),
        (
            "sphere_solidify",
            solidify_mesh(&sph, 1.5, -1.0, true, 9).unwrap(),
        ),
    ] {
        let inv = assert_valid_solid(&m, label);
        assert_eq!(
            inv.components, 1,
            "{label}: expected 1 open shell, got {}",
            inv.components
        );
        assert_eq!(inv.genus, 0);
        assert!(
            inv.bbox_max[2] < 9.9,
            "{label}: expected top to be opened, bbox_max_z={}",
            inv.bbox_max[2]
        );
    }

    // 3. Horizontal cylinders (axis='x' and axis='y') open into single-component troughs
    for (label, rot) in [
        ("hcyl_x", (0.0, 90.0, 0.0)),
        ("hcyl_y", (90.0, 0.0, 0.0)),
    ] {
        let mut hc = make_cylinder(10.0, 20.0, 32, 10);
        hc.rotate_deg(rot.0, rot.1, rot.2);
        let m = shell_solid(&hc, 1.5, true, 11).unwrap();
        let inv = assert_valid_solid(&m, label);
        assert_eq!(inv.components, 1, "{label}: got {} shells", inv.components);
        assert_eq!(inv.genus, 0);
        assert!(inv.bbox_max[2] < 9.9, "{label}: top not opened");
    }
}

#[test]
fn test_issue22_2_inset_uniform_perpendicular_border_distance() {
    // 1. 10x2 rectangle inset by 0.4 -> exact 9.2 x 1.2 inner top face
    let rect = make_box(10.0, 2.0, 2.0, 1);
    let top_sel = FaceSelector::parse_simple("top").unwrap();
    let ins_rect = inset_faces(&rect, &top_sel, 0.4, 0.0, 2).unwrap();
    assert_valid_solid(&ins_rect, "inset_rect");
    let inner_top = ins_rect
        .faces
        .iter()
        .enumerate()
        .find(|(fi, f)| {
            ins_rect.face_normal(*fi).z > 0.99
                && f.verts.len() == 4
                && f.verts.iter().all(|&vi| ins_rect.verts[vi].x.abs() < 4.99)
        })
        .expect("missing inner top face");
    let xs: Vec<f64> = inner_top.1.verts.iter().map(|&vi| ins_rect.verts[vi].x).collect();
    let ys: Vec<f64> = inner_top.1.verts.iter().map(|&vi| ins_rect.verts[vi].y).collect();
    let w = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - xs.iter().copied().fold(f64::INFINITY, f64::min);
    let h = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - ys.iter().copied().fold(f64::INFINITY, f64::min);
    assert!((w - 9.2).abs() < 1e-6, "expected width 9.2, got {w}");
    assert!((h - 1.2).abs() < 1e-6, "expected height 1.2, got {h}");

    // 2. Non-orthogonal trapezoid inset by 0.5 -> perpendicular distance == 0.5 on every side
    let trap = vec![(-4.0, -2.0), (4.0, -2.0), (2.0, 2.0), (-2.0, 2.0)];
    let prism = make_extrude_2d(&trap, 0.0, 2.0, 3).unwrap();
    let top_t = FaceSelector::parse_simple("top").unwrap();
    let ins_t = inset_faces(&prism, &top_t, 0.5, 0.0, 4).unwrap();
    assert_valid_solid(&ins_t, "inset_trapezoid");
    let mut inner_pts: Vec<(f64, f64)> = Vec::new();
    for (fi, f) in ins_t.faces.iter().enumerate() {
        if ins_t.face_normal(fi).z > 0.99
            && f.verts.len() >= 3
            && f.verts.iter().all(|&vi| {
                let p = ins_t.verts[vi];
                p.x.abs() < 3.9 && p.y.abs() < 1.9
            })
        {
            for &vi in &f.verts {
                let p = (ins_t.verts[vi].x, ins_t.verts[vi].y);
                if !inner_pts.iter().any(|&q| (q.0 - p.0).hypot(q.1 - p.1) < 1e-7) {
                    inner_pts.push(p);
                }
            }
        }
    }
    assert_eq!(inner_pts.len(), 4, "expected 4 inner trapezoid vertices, got {inner_pts:?}");
    for p in inner_pts {
        let mut min_d = f64::INFINITY;
        for i in 0..trap.len() {
            let a = trap[i];
            let b = trap[(i + 1) % trap.len()];
            let ex = b.0 - a.0;
            let ey = b.1 - a.1;
            let el = (ex * ex + ey * ey).sqrt();
            let d = ((p.0 - a.0) * (-ey) + (p.1 - a.1) * ex) / el;
            min_d = min_d.min(d);
        }
        assert!(
            (min_d - 0.5).abs() < 1e-6,
            "trapezoid inset vertex {p:?} perpendicular dist={min_d}, expected 0.5"
        );
    }

    // 3. Unfit inset distance rejected
    assert!(inset_faces(&rect, &top_sel, 1.5, 0.0, 5).is_err());
}

#[test]
fn test_issue22_3_revolve_annular_profiles_keep_bore_open() {
    let mut s = Scene::new();
    s.strict_manifold = true;

    // 1. Unclosed CCW and CW annular rectangles with r > 0 everywhere keep bore open (genus=1)
    let ccw = [(2.0, 0.0), (4.0, 0.0), (4.0, 5.0), (2.0, 5.0)];
    let cw = [(2.0, 0.0), (2.0, 5.0), (4.0, 5.0), (4.0, 0.0)];
    let expected_vol = PI * (16.0 - 4.0) * 5.0;
    for (name, prof) in [("ann_ccw", ccw), ("ann_cw", cw)] {
        let m = make_revolve(&prof, 64, 1).unwrap();
        let inv = s.set_part(name, m).unwrap();
        assert_eq!(inv.components, 1, "{name}");
        assert_eq!(inv.genus, 1, "{name}: expected open central bore (genus=1)");
        assert!(
            (inv.volume - expected_vol).abs() / expected_vol < 0.01,
            "{name}: vol={} expected~{expected_vol}",
            inv.volume
        );
        let sec = s.section_z(name, 2.5).unwrap();
        assert_eq!(sec.loops, 2, "{name}: expected 2 cross-section loops at z=2.5");
    }

    // 2. 3-point annular triangle keeps bore open (genus=1)
    let tri = make_revolve(&[(3.0, 0.0), (5.0, 1.5), (3.0, 3.0)], 48, 2).unwrap();
    let tri_inv = assert_valid_solid(&tri, "annular_tri");
    assert_eq!(tri_inv.genus, 1);

    // 3. Explicit axis-closed solid profile (starts/ends at r=0) remains genus=0
    let solid = make_revolve(&[(0.0, 0.0), (4.0, 0.0), (4.0, 5.0), (0.0, 5.0)], 32, 3).unwrap();
    let solid_inv = assert_valid_solid(&solid, "solid_rev");
    assert_eq!(solid_inv.genus, 0);
}

#[test]
fn test_issue22_4_loft_sharp_corner_preservation() {
    // 1. 20x10 rectangle loft with segs=20 must keep all 8 sharp corners verbatim (vol == 2000)
    let rect_bot = vec![(-10.0, -5.0), (10.0, -5.0), (10.0, 5.0), (-10.0, 5.0)];
    let rect_top = rect_bot.clone();
    let m_rect = make_loft(&[(0.0, rect_bot.clone()), (10.0, rect_top.clone())], 20, 1).unwrap();
    let inv_r = assert_valid_solid(&m_rect, "loft_rect_20x10");
    assert!(
        (inv_r.volume - 2000.0).abs() < 1e-6,
        "loft clipped corners: vol={} expected 2000.0",
        inv_r.volume
    );
    for (z, poly) in [(0.0, &rect_bot), (10.0, &rect_top)] {
        for &(x, y) in poly {
            let target = Vec3::new(x, y, z);
            assert!(
                m_rect.verts.iter().any(|&v| (v - target).len() < 1e-9),
                "missing sharp corner {target:?}"
            );
        }
    }

    // 2. Triangle-to-triangle with segs=16 preserves all 6 corners
    let tri_b = vec![(-5.0, -3.0), (5.0, -3.0), (0.0, 6.0)];
    let tri_t = vec![(-2.5, -1.5), (2.5, -1.5), (0.0, 3.0)];
    let m_tri = make_loft(&[(0.0, tri_b.clone()), (8.0, tri_t.clone())], 16, 2).unwrap();
    assert_valid_solid(&m_tri, "loft_tri_16");
    for (z, poly) in [(0.0, &tri_b), (8.0, &tri_t)] {
        for &(x, y) in poly {
            let target = Vec3::new(x, y, z);
            assert!(
                m_tri.verts.iter().any(|&v| (v - target).len() < 1e-9),
                "missing triangle corner {target:?}"
            );
        }
    }

    // 3. Concave L-shape loft preserves every corner verbatim
    let l_shape = vec![
        (0.0, 0.0),
        (10.0, 0.0),
        (10.0, 3.0),
        (3.0, 3.0),
        (3.0, 10.0),
        (0.0, 10.0),
    ];
    let m_l = make_loft(&[(0.0, l_shape.clone()), (6.0, l_shape.clone())], 24, 3).unwrap();
    let inv_l = assert_valid_solid(&m_l, "loft_l_shape");
    let expected_l_vol = (10.0 * 3.0 + 3.0 * 7.0) * 6.0;
    assert!((inv_l.volume - expected_l_vol).abs() < 1e-5);
    for (z, poly) in [(0.0, &l_shape), (6.0, &l_shape)] {
        for &(x, y) in poly {
            let target = Vec3::new(x, y, z);
            assert!(
                m_l.verts.iter().any(|&v| (v - target).len() < 1e-9),
                "missing L-shape corner {target:?}"
            );
        }
    }
}

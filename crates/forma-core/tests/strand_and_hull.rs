use forma_core::math::Vec3;
use forma_core::primitives::{
    make_strand, on_hull_normal, on_hull_point, HullParams, StrandParams,
};
use forma_core::MeshInvariants;

fn assert_valid_strand(mesh: &forma_core::PolyMesh, label: &str) {
    let inv = MeshInvariants::compute(mesh);
    assert!(
        inv.is_valid_solid(),
        "{label}: invalid solid: WT={} CW={} NM={} B={} NaN={} vol={:.6e} deg={}",
        inv.watertight,
        inv.consistent_winding,
        inv.non_manifold_edges,
        inv.boundary_edges,
        inv.nan_verts,
        inv.signed_volume,
        inv.degenerate_faces
    );
    assert_eq!(inv.degenerate_faces, 0, "{label}: expected 0 degenerate faces");
    assert!(inv.signed_volume > 0.0, "{label}: expected positive signed volume");
    assert_eq!(inv.components, 1, "{label}: expected single connected shell");
    assert!(
        !forma_core::boolean::has_self_intersections(mesh),
        "{label}: detected self-intersections"
    );
}

#[test]
fn test_on_hull_axes_ellipsoid_and_offsets() {
    let hp = HullParams::default();
    // Cardinal axes (Z-up, -Y front, +X right, +Y back)
    let front = on_hull_point(0.0, 0.0, 0.0, &hp).unwrap();
    assert!((front - Vec3::new(0.0, -0.44, 0.5)).len() < 1e-12, "front={front:?}");
    let fnr = on_hull_normal(0.0, 0.0, &hp).unwrap();
    assert!((fnr - Vec3::new(0.0, -1.0, 0.0)).len() < 1e-12, "fnr={fnr:?}");

    let right = on_hull_point(90.0, 0.0, 0.0, &hp).unwrap();
    assert!((right - Vec3::new(0.42, 0.0, 0.5)).len() < 1e-12, "right={right:?}");
    let rnr = on_hull_normal(90.0, 0.0, &hp).unwrap();
    assert!((rnr - Vec3::new(1.0, 0.0, 0.0)).len() < 1e-12, "rnr={rnr:?}");

    let left = on_hull_point(-90.0, 0.0, 0.0, &hp).unwrap();
    assert!((left - Vec3::new(-0.42, 0.0, 0.5)).len() < 1e-12, "left={left:?}");

    let back = on_hull_point(180.0, 0.0, 0.0, &hp).unwrap();
    assert!((back - Vec3::new(0.0, 0.44, 0.5)).len() < 1e-12, "back={back:?}");
    let bnr = on_hull_normal(180.0, 0.0, &hp).unwrap();
    assert!((bnr - Vec3::new(0.0, 1.0, 0.0)).len() < 1e-12, "bnr={bnr:?}");

    let crown = on_hull_point(37.0, 90.0, 0.0, &hp).unwrap();
    assert!((crown - Vec3::new(0.0, 0.0, 0.94)).len() < 1e-12, "crown={crown:?}");
    let cnr = on_hull_normal(37.0, 90.0, &hp).unwrap();
    assert!((cnr - Vec3::new(0.0, 0.0, 1.0)).len() < 1e-12, "cnr={cnr:?}");

    let nadir = on_hull_point(-120.0, -90.0, 0.0, &hp).unwrap();
    assert!((nadir - Vec3::new(0.0, 0.0, 0.06)).len() < 1e-12, "nadir={nadir:?}");
    let nnr = on_hull_normal(-120.0, -90.0, &hp).unwrap();
    assert!((nnr - Vec3::new(0.0, 0.0, -1.0)).len() < 1e-12, "nnr={nnr:?}");

    // Ellipsoid equation + radial offset `out` + X mirror symmetry
    for &(az, el) in &[(25.0, 15.0), (-60.0, 40.0), (140.0, -35.0)] {
        let p0 = on_hull_point(az, el, 0.0, &hp).unwrap();
        let rel = p0 - hp.center;
        let eq = (rel.x / hp.radius.x).powi(2)
            + (rel.y / hp.radius.y).powi(2)
            + (rel.z / hp.radius.z).powi(2);
        assert!((eq - 1.0).abs() < 1e-12, "ellipsoid eq={eq} at ({az},{el})");
        let n0 = on_hull_normal(az, el, &hp).unwrap();
        assert!((n0.len() - 1.0).abs() < 1e-12);
        let p_out = on_hull_point(az, el, 0.075, &hp).unwrap();
        assert!(((p_out - p0) - n0 * 0.075).len() < 1e-12);
        let p_mir = on_hull_point(-az, el, 0.0, &hp).unwrap();
        assert!((p_mir - Vec3::new(-p0.x, p0.y, p0.z)).len() < 1e-12);
    }
}

#[test]
fn test_on_hull_crown_volume_top_lift_and_analytic_normals() {
    let base = HullParams::default();
    let shaped = HullParams {
        crown_volume: 0.08,
        top_lift: 0.12,
        ..base
    };

    // Invariant for el <= 20 deg (preserves face width & eye height)
    for &el in &[-60.0, -10.0, 0.0, 10.0, 20.0] {
        for &az in &[0.0, 45.0, -70.0, 160.0] {
            let p_base = on_hull_point(az, el, 0.0, &base).unwrap();
            let p_sh = on_hull_point(az, el, 0.0, &shaped).unwrap();
            assert!((p_base - p_sh).len() < 1e-12, "shifted below 20 deg at ({az},{el})");
            let n_base = on_hull_normal(az, el, &base).unwrap();
            let n_sh = on_hull_normal(az, el, &shaped).unwrap();
            assert!((n_base - n_sh).len() < 1e-12);
        }
    }

    // Full ramp at el >= 70 deg
    let crown_sh = on_hull_point(0.0, 90.0, 0.0, &shaped).unwrap();
    assert!((crown_sh - Vec3::new(0.0, 0.0, 0.5 + 0.44 + 0.12 + 0.08)).len() < 1e-12);

    // Finite-difference tangent orthogonality check across ramp zone 20..70 deg
    let eps = 1e-5;
    for &(az, el) in &[(15.0, 35.0), (55.0, 45.0), (-130.0, 58.0), (180.0, 68.0)] {
        let n = on_hull_normal(az, el, &shaped).unwrap();
        assert!((n.len() - 1.0).abs() < 1e-12);
        let dp_az = (on_hull_point(az + eps, el, 0.0, &shaped).unwrap()
            - on_hull_point(az - eps, el, 0.0, &shaped).unwrap())
        .normalized();
        let dp_el = (on_hull_point(az, el + eps, 0.0, &shaped).unwrap()
            - on_hull_point(az, el - eps, 0.0, &shaped).unwrap())
        .normalized();
        assert!(n.dot(dp_az).abs() < 1e-6, "dot(n, dp_az)={} at ({az},{el})", n.dot(dp_az));
        assert!(n.dot(dp_el).abs() < 1e-6, "dot(n, dp_el)={} at ({az},{el})", n.dot(dp_el));
        let fd_n = dp_az.cross(dp_el).normalized();
        assert!(n.dot(fd_n) > 0.999999, "analytic normal mismatch at ({az},{el})");
    }

    // Error handling
    assert!(on_hull_point(0.0, 91.0, 0.0, &base).is_err());
    assert!(on_hull_point(0.0, -90.5, 0.0, &base).is_err());
    assert!(on_hull_normal(0.0, 95.0, &base).is_err());
    assert!(on_hull_point(f64::NAN, 0.0, 0.0, &base).is_err());
    assert!(on_hull_point(0.0, 0.0, f64::INFINITY, &base).is_err());
    let bad_r = HullParams { radius: Vec3::new(0.4, 0.0, 0.4), ..base };
    assert!(on_hull_point(0.0, 0.0, 0.0, &bad_r).is_err());
    let neg_r = HullParams { radius: Vec3::new(0.4, -0.2, 0.4), ..base };
    assert!(on_hull_normal(0.0, 0.0, &neg_r).is_err());
}

#[test]
fn test_make_strand_profiles_caps_taper_vertical_and_twist() {
    // 1. Flat ribbon with explicit hull normals and tapered zero-width tip
    let hp = HullParams::default();
    let path = vec![
        on_hull_point(0.0, 72.0, -0.02, &hp).unwrap(),
        on_hull_point(6.0, 48.0, 0.04, &hp).unwrap(),
        on_hull_point(10.0, 22.0, 0.06, &hp).unwrap(),
        on_hull_point(12.0, 2.0, 0.04, &hp).unwrap(),
    ];
    let nrms = vec![
        on_hull_normal(0.0, 72.0, &hp).unwrap(),
        on_hull_normal(6.0, 48.0, &hp).unwrap(),
        on_hull_normal(10.0, 22.0, &hp).unwrap(),
        on_hull_normal(12.0, 2.0, &hp).unwrap(),
    ];
    let m_ribbon = make_strand(
        &StrandParams {
            path: &path,
            width: &[0.18, 0.24, 0.16, 0.0],
            thick: &[0.08, 0.10, 0.06, 0.0],
            normal: Some(&nrms),
            twist_deg: &[0.0, 5.0, 10.0, 15.0],
            segs: 8,
            blunt: false,
            subdiv: 2,
        },
        1,
    )
    .unwrap();
    assert_valid_strand(&m_ribbon, "ribbon_taper_zero");

    // 2. Both-end spindle taper [0, w, 0] with subdiv=2 and steep taper [0.4, 0.35, 0.01, 0.0]
    let p3 = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.1, 0.4, 0.2),
        Vec3::new(0.2, 0.8, 0.0),
    ];
    let m_spindle = make_strand(
        &StrandParams {
            path: &p3,
            width: &[0.0, 0.25, 0.0],
            thick: &[0.0, 0.20, 0.0],
            normal: None,
            twist_deg: &[0.0, 45.0, 90.0],
            segs: 8,
            blunt: false,
            subdiv: 2,
        },
        2,
    )
    .unwrap();
    assert_valid_strand(&m_spindle, "both_end_spindle");

    let p4 = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.35, 0.0),
        Vec3::new(0.0, 0.70, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    ];
    let m_steep = make_strand(
        &StrandParams {
            path: &p4,
            width: &[0.4, 0.35, 0.01, 0.0],
            thick: &[0.3, 0.25, 0.01, 0.0],
            normal: None,
            twist_deg: &[0.0, 0.0, 0.0, 0.0],
            segs: 6,
            blunt: false,
            subdiv: 4,
        },
        3,
    )
    .unwrap();
    assert_valid_strand(&m_steep, "steep_taper_no_overshoot");

    // 3. 2-point cone with subdiv=0, blunt=false vs blunt=true
    let p2 = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0)];
    let m_cone = make_strand(
        &StrandParams {
            path: &p2,
            width: &[0.3, 0.0],
            thick: &[0.3, 0.0],
            normal: None,
            twist_deg: &[0.0, 0.0],
            segs: 8,
            blunt: false,
            subdiv: 0,
        },
        4,
    )
    .unwrap();
    assert_valid_strand(&m_cone, "two_point_vertical_cone");

    let m_blunt = make_strand(
        &StrandParams {
            path: &p2,
            width: &[0.24, 0.16],
            thick: &[0.24, 0.16],
            normal: None,
            twist_deg: &[0.0, 60.0],
            segs: 8,
            blunt: true,
            subdiv: 0,
        },
        5,
    )
    .unwrap();
    assert_valid_strand(&m_blunt, "vertical_blunt_true");
    let m_sharp = make_strand(
        &StrandParams {
            path: &p2,
            width: &[0.24, 0.16],
            thick: &[0.24, 0.16],
            normal: None,
            twist_deg: &[0.0, 60.0],
            segs: 8,
            blunt: false,
            subdiv: 0,
        },
        6,
    )
    .unwrap();
    assert_valid_strand(&m_sharp, "vertical_blunt_false");
    assert!(
        m_sharp.aabb().max.z > m_blunt.aabb().max.z + 0.05,
        "blunt=false should extend a tapered tip cap beyond blunt=true"
    );
    assert_eq!(m_blunt.aabb().max.z, 1.0);

    // 4. Vertical -Z path with parallel reference normal (singularity fallback)
    let p_down = vec![Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, 0.0)];
    let m_down = make_strand(
        &StrandParams {
            path: &p_down,
            width: &[0.2, 0.15],
            thick: &[0.1, 0.08],
            normal: Some(&[Vec3::Z, Vec3::Z]),
            twist_deg: &[0.0, 30.0],
            segs: 3,
            blunt: false,
            subdiv: 2,
        },
        7,
    )
    .unwrap();
    assert_valid_strand(&m_down, "vertical_down_parallel_normal_segs3");

    // 5. Radial segs 3..=16 sweep
    for segs in [3, 6, 8, 12, 16] {
        let m = make_strand(
            &StrandParams {
                path: &p3,
                width: &[0.2, 0.15, 0.1],
                thick: &[0.1, 0.08, 0.05],
                normal: None,
                twist_deg: &[0.0, 15.0, 30.0],
                segs,
                blunt: true,
                subdiv: 1,
            },
            8,
        )
        .unwrap();
        assert_valid_strand(&m, &format!("segs_{segs}"));
    }

    // 6. Tight bend Voronoi-slab guard clamps inner-corner vertices without self-intersection
    let tight = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.25, 0.0, 0.0),
        Vec3::new(0.25, 0.50, 0.0),
        Vec3::new(0.0, 0.50, 0.0),
    ];
    let m_tight = make_strand(
        &StrandParams {
            path: &tight,
            width: &[0.40, 0.40, 0.40, 0.40],
            thick: &[0.18, 0.18, 0.18, 0.18],
            normal: None,
            twist_deg: &[0.0, 0.0, 0.0, 0.0],
            segs: 8,
            blunt: true,
            subdiv: 0,
        },
        9,
    )
    .unwrap();
    assert_valid_strand(&m_tight, "tight_bend_guard");
}

#[test]
fn test_make_strand_error_cases() {
    let p2 = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0)];
    let p3 = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    ];
    let ok_w2 = [0.2, 0.1];
    let ok_tw2 = [0.0, 0.0];

    // < 2 points
    assert!(make_strand(&StrandParams { path: &p2[..1], width: &[0.2], thick: &[0.1], normal: None, twist_deg: &[0.0], segs: 8, blunt: false, subdiv: 0 }, 1).is_err());
    // Duplicate adjacent point
    assert!(make_strand(&StrandParams { path: &[Vec3::ZERO, Vec3::ZERO], width: &ok_w2, thick: &ok_w2, normal: None, twist_deg: &ok_tw2, segs: 8, blunt: false, subdiv: 0 }, 1).is_err());
    // 180-deg reversal
    assert!(make_strand(&StrandParams { path: &[Vec3::ZERO, Vec3::X, Vec3::ZERO], width: &[0.2, 0.2, 0.2], thick: &[0.1, 0.1, 0.1], normal: None, twist_deg: &[0.0; 3], segs: 8, blunt: false, subdiv: 0 }, 1).is_err());
    // Mismatched lengths
    assert!(make_strand(&StrandParams { path: &p2, width: &[0.2], thick: &ok_w2, normal: None, twist_deg: &ok_tw2, segs: 8, blunt: false, subdiv: 0 }, 1).is_err());
    assert!(make_strand(&StrandParams { path: &p2, width: &ok_w2, thick: &[0.1], normal: None, twist_deg: &ok_tw2, segs: 8, blunt: false, subdiv: 0 }, 1).is_err());
    assert!(make_strand(&StrandParams { path: &p2, width: &ok_w2, thick: &ok_w2, normal: None, twist_deg: &[0.0], segs: 8, blunt: false, subdiv: 0 }, 1).is_err());
    assert!(make_strand(&StrandParams { path: &p2, width: &ok_w2, thick: &ok_w2, normal: Some(&[Vec3::X]), twist_deg: &ok_tw2, segs: 8, blunt: false, subdiv: 0 }, 1).is_err());
    // Zero interior point
    assert!(make_strand(&StrandParams { path: &p3, width: &[0.2, 0.0, 0.2], thick: &[0.1, 0.1, 0.1], normal: None, twist_deg: &[0.0; 3], segs: 8, blunt: false, subdiv: 0 }, 1).is_err());
    // Both ends zero on 2-point path
    assert!(make_strand(&StrandParams { path: &p2, width: &[0.0, 0.0], thick: &[0.1, 0.1], normal: None, twist_deg: &ok_tw2, segs: 8, blunt: false, subdiv: 2 }, 1).is_err());
    // Negative width/thick
    assert!(make_strand(&StrandParams { path: &p2, width: &[0.2, -0.1], thick: &ok_w2, normal: None, twist_deg: &ok_tw2, segs: 8, blunt: false, subdiv: 0 }, 1).is_err());
    // Zero normal vector
    assert!(make_strand(&StrandParams { path: &p2, width: &ok_w2, thick: &ok_w2, normal: Some(&[Vec3::ZERO, Vec3::X]), twist_deg: &ok_tw2, segs: 8, blunt: false, subdiv: 0 }, 1).is_err());
    // segs < 3
    assert!(make_strand(&StrandParams { path: &p2, width: &ok_w2, thick: &ok_w2, normal: None, twist_deg: &ok_tw2, segs: 2, blunt: false, subdiv: 0 }, 1).is_err());
}

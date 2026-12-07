use forma_core::primitives::make_gear;
use forma_core::spatial::clearance;
use forma_core::{MeshInvariants, Scene};

#[test]
fn test_gear_strict_manifold_across_tooth_counts_regimes_bore_and_backlash() {
    // Covers both r_f < r_b (z=8, 12, 20, 40 at 20 deg; transition z=41) and r_f >= r_b (z=48 at 20 deg; z=40 at 25 deg)
    let cases = [
        (8usize, 2.0f64, 5.0f64, 20.0f64, 0.0f64, 0.0f64, true),
        (8, 2.0, 5.0, 20.0, 4.0, 0.08, true),
        (12, 1.5, 4.0, 20.0, 0.0, 0.0, true),
        (12, 1.5, 4.0, 20.0, 6.0, 0.06, true),
        (20, 1.0, 3.0, 20.0, 0.0, 0.0, true),
        (20, 1.0, 3.0, 20.0, 8.0, 0.05, true),
        (40, 1.0, 4.0, 20.0, 0.0, 0.0, true),
        (40, 1.0, 4.0, 20.0, 16.0, 0.05, true),
        (41, 1.0, 4.0, 20.0, 10.0, 0.02, true), // r_b barely > r_f transition
        (48, 1.0, 4.0, 20.0, 0.0, 0.0, false),  // r_f >= r_b at 20 deg
        (48, 1.0, 4.0, 20.0, 20.0, 0.05, false),
        (40, 1.0, 4.0, 25.0, 14.0, 0.04, false), // r_f >= r_b at 25 deg
    ];

    for (teeth, module, h, pa_deg, bore, backlash, expect_rf_lt_rb) in cases {
        let r_p = 0.5 * module * (teeth as f64);
        let r_b = r_p * pa_deg.to_radians().cos();
        let r_f = (r_p - 1.25 * module).max(0.05 * module);
        assert_eq!(
            r_f < r_b,
            expect_rf_lt_rb,
            "regime check mismatch for z={teeth} pa={pa_deg}"
        );

        let mesh = make_gear(teeth, module, h, pa_deg, bore, backlash, 1)
            .unwrap_or_else(|e| panic!("make_gear failed for z={teeth}: {e}"));

        // Scene::set_part with strict_manifold=true enforces WT, CW, NM=0, B=0, positive vol,
        // and BVH overlap + single-shell self-intersection checks!
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        let inv = scene
            .set_part("g", mesh)
            .unwrap_or_else(|e| panic!("strict set_part failed for z={teeth}: {e}"));
        assert!(inv.is_valid_solid(), "invalid solid for z={teeth}: {inv:?}");
        assert!(inv.watertight);
        assert!(inv.consistent_winding);
        assert_eq!(inv.non_manifold_edges, 0);
        assert_eq!(inv.boundary_edges, 0);
        assert_eq!(inv.degenerate_faces, 0, "sliver faces on z={teeth}: {inv:?}");
        assert_eq!(inv.nan_verts, 0);
        assert_eq!(inv.components, 1);
        assert_eq!(inv.genus, if bore > 0.0 { 1 } else { 0 });

        let r_a = r_p + module;
        assert!((inv.bbox_max[0] - r_a).abs() < 1e-6, "tip +X mismatch on z={teeth}: {:?}", inv.bbox_max);
        if teeth % 2 == 0 {
            assert!((inv.size[0] - 2.0 * r_a).abs() < 1e-4, "size_x mismatch on z={teeth}: {:?}", inv.size);
        }
        assert!((inv.size[2] - h).abs() < 1e-6, "size_z mismatch on z={teeth}: {:?}", inv.size);
        assert!((inv.bbox_min[2] + 0.5 * h).abs() < 1e-6);
        assert!((inv.bbox_max[2] - 0.5 * h).abs() < 1e-6);
    }

    // Verify backlash > 0 strictly reduces gear volume relative to backlash = 0
    let g_zero = make_gear(20, 2.0, 5.0, 20.0, 6.0, 0.0, 1).unwrap();
    let g_bl = make_gear(20, 2.0, 5.0, 20.0, 6.0, 0.12, 2).unwrap();
    let vol_zero = MeshInvariants::compute(&g_zero).volume;
    let vol_bl = MeshInvariants::compute(&g_bl).volume;
    assert!(vol_bl < vol_zero - 1.0, "expected backlash to thin teeth: {vol_bl} vs {vol_zero}");
}

#[test]
fn test_gear_meshing_pair_positive_clearance() {
    for (z1, z2) in [(12usize, 20usize), (20, 20), (20, 40), (8, 16)] {
        let m = 2.0;
        let bl = 0.12;
        let cd = 0.5 * m * ((z1 + z2) as f64);
        let phase_deg = 180.0 - 180.0 / (z2 as f64);

        let g1 = make_gear(z1, m, 6.0, 20.0, 4.0, bl, 1).unwrap();
        let mut g2 = make_gear(z2, m, 6.0, 20.0, 5.0, bl, 2).unwrap();
        g2.rotate_deg(0.0, 0.0, phase_deg);
        g2.translate(forma_core::math::Vec3::new(cd, 0.0, 0.0));

        let rep = clearance(&g1, &g2);
        assert!(
            !rep.intersecting && rep.min_distance > 0.05,
            "expected positive meshing clearance for {z1}:{z2}, got {rep:?}"
        );
        let expected = bl * 20.0f64.to_radians().cos();
        assert!(
            (rep.min_distance - expected).abs() < 0.03,
            "clearance {:.4} far from expected {:.4} for {z1}:{z2}",
            rep.min_distance,
            expected
        );
    }
}

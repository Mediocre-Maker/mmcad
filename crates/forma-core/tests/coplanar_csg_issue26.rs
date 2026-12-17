use forma_core::boolean::{boolean_batch, boolean_op, BoolOp};
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::mesh::PolyMesh;
use forma_core::primitives::{make_box, make_cylinder, make_gear};
use std::collections::BTreeMap;

fn count_opposing_dup_faces(mesh: &PolyMesh) -> usize {
    let mut tris: BTreeMap<[usize; 3], Vec<i32>> = BTreeMap::new();
    for fi in 0..mesh.faces.len() {
        for [a, b, c] in mesh.triangulate_face(fi) {
            let mut sorted = [a, b, c];
            sorted.sort_unstable();
            let rot = if a <= b && a <= c {
                [a, b, c]
            } else if b <= a && b <= c {
                [b, c, a]
            } else {
                [c, a, b]
            };
            let sign = if rot[1] < rot[2] { 1 } else { -1 };
            tris.entry(sorted).or_default().push(sign);
        }
    }
    tris.values().filter(|signs| signs.len() > 1).count()
}

fn assert_watertight_manifold(name: &str, m: &PolyMesh, expected_comps: Option<usize>) {
    let inv = MeshInvariants::compute(m);
    let op_dups = count_opposing_dup_faces(m);
    let mut deg_info = String::new();
    if inv.degenerate_faces > 0 {
        for (fi, f) in m.faces.iter().enumerate() {
            let a = m.face_area(fi);
            if a < 1e-10 {
                let n = f.verts.len();
                let mut es = Vec::new();
                for k in 0..n {
                    es.push((m.verts[f.verts[k]] - m.verts[f.verts[(k + 1) % n]]).len());
                }
                deg_info.push_str(&format!(" [fi={fi} a={a:.3e} es={es:?}]"));
            }
        }
    }
    assert!(
        inv.watertight
            && inv.consistent_winding
            && inv.non_manifold_edges == 0
            && inv.boundary_edges == 0
            && inv.degenerate_faces == 0
            && op_dups == 0,
        "{name} failed watertight manifold invariants: V={} F={} WT={} wind={} B={} NM={} deg={} comp={} vol={:.6} op_dups={}{}",
        inv.verts, inv.faces, inv.watertight, inv.consistent_winding, inv.boundary_edges, inv.non_manifold_edges, inv.degenerate_faces, inv.components, inv.volume, op_dups, deg_info
    );
    assert!(inv.volume > 0.0, "{name} should have positive volume, got {}", inv.volume);
    if let Some(exp_c) = expected_comps {
        assert_eq!(inv.components, exp_c, "{name} component count mismatch");
    }
}

#[test]
fn test_issue_26_coplanar_flush_union_cut_intersect_and_array() {
    // 1. Flush box boss on baseplate (exact z = 2.0 flush contact)
    let mut plate0 = make_box(20.0, 20.0, 2.0, 1); // z in [-1, 1]
    plate0.translate(Vec3::new(0.0, 0.0, 1.0)); // z in [0, 2]
    let mut boss = make_box(8.0, 8.0, 6.0, 2);
    boss.translate(Vec3::new(0.0, 0.0, 5.0)); // z in [2, 8]
    let r = boolean_op(&plate0, &boss, BoolOp::Union, Some("boss"), 3).unwrap();
    assert_watertight_manifold("box_boss_flush_union", &r, Some(1));
    assert!((MeshInvariants::compute(&r).volume - (800.0 + 384.0)).abs() < 1e-3);

    // 2. Flush boss sharing BOTH z=2 and outer x=10 planar faces
    let mut side_boss = make_box(6.0, 8.0, 5.0, 4);
    side_boss.translate(Vec3::new(7.0, 0.0, 4.5)); // x in [4, 10], z in [2, 7]
    let r_side = boolean_op(&plate0, &side_boss, BoolOp::Union, Some("side_boss"), 5).unwrap();
    assert_watertight_manifold("flush_shared_side_and_top_union", &r_side, Some(1));
    assert!((MeshInvariants::compute(&r_side).volume - (800.0 + 240.0)).abs() < 1e-3);

    // 3. Flush pocket cut touching plate top face z=2 (half-depth blind pocket)
    let mut pocket = make_box(8.0, 8.0, 1.0, 6);
    pocket.translate(Vec3::new(0.0, 0.0, 1.5)); // z in [1, 2], flush at top z=2
    let r_cut = boolean_op(&plate0, &pocket, BoolOp::Difference, Some("pocket"), 7).unwrap();
    assert_watertight_manifold("flush_top_pocket_cut", &r_cut, Some(1));
    assert!((MeshInvariants::compute(&r_cut).volume - (800.0 - 64.0)).abs() < 1e-3);

    // 4. Flush corner step cut touching 3 coplanar boundaries (+x, +y, +z)
    let mut corner = make_box(6.0, 6.0, 1.0, 8);
    corner.translate(Vec3::new(7.0, 7.0, 1.5)); // x in [4,10], y in [4,10], z in [1,2]
    let r_corner = boolean_op(&plate0, &corner, BoolOp::Difference, Some("corner"), 9).unwrap();
    assert_watertight_manifold("flush_corner_3plane_cut", &r_corner, Some(1));
    assert!((MeshInvariants::compute(&r_corner).volume - (800.0 - 36.0)).abs() < 1e-3);

    // 5. Coplanar flush intersect (shared bottom/top/side faces)
    let mut b_isect = make_box(12.0, 10.0, 2.0, 10);
    b_isect.translate(Vec3::new(4.0, 0.0, 1.0)); // z in [0, 2], same bottom z=0 & top z=2 & right x=10
    let r_isect = boolean_op(&plate0, &b_isect, BoolOp::Intersect, Some("isect"), 11).unwrap();
    assert_watertight_manifold("coplanar_flush_intersect", &r_isect, Some(1));
    assert!((MeshInvariants::compute(&r_isect).volume - (12.0 * 10.0 * 2.0)).abs() < 1e-3);

    // 6. Cylinder flush intersect on plate (same top/bottom height)
    let mut cyl_same = make_cylinder(5.0, 2.0, 64, 12);
    cyl_same.translate(Vec3::new(0.0, 0.0, 1.0)); // z in [0, 2]
    let r_cyl_i = boolean_op(&plate0, &cyl_same, BoolOp::Intersect, Some("cyl_i"), 13).unwrap();
    assert_watertight_manifold("cyl_coplanar_caps_intersect", &r_cyl_i, Some(1));

    // 7. Coplanar array union: flush rib array on baseplate + 2x2 touching grid
    let mut ribs = Vec::new();
    for i in -1..=1 {
        let mut rib = make_box(2.0, 16.0, 4.0, 14);
        rib.translate(Vec3::new((i as f64) * 5.0, 0.0, 4.0)); // z in [2, 6]
        ribs.push(rib);
    }
    let r_ribs = boolean_batch(&plate0, &ribs, BoolOp::Union, Some("rib"), 15).unwrap();
    assert_watertight_manifold("flush_rib_array_union", &r_ribs, Some(1));

    let mut q_blocks = Vec::new();
    for (x, y) in [(5.0, -5.0), (-5.0, 5.0), (-5.0, -5.0)] {
        let mut b = make_box(10.0, 10.0, 4.0, 16);
        b.translate(Vec3::new(x, y, 2.0));
        q_blocks.push(b);
    }
    let mut b0 = make_box(10.0, 10.0, 4.0, 17);
    b0.translate(Vec3::new(5.0, 5.0, 2.0));
    let mut cur_grid = b0;
    for (k, blk) in q_blocks.iter().enumerate() {
        cur_grid = boolean_op(&cur_grid, blk, BoolOp::Union, Some("grid"), 18 + k as u32).unwrap();
    }
    assert_watertight_manifold("coplanar_2x2_touching_array_union", &cur_grid, Some(1));

    // 8. Meter-scale small-feature high-seg cylinder boss & pocket (0.02m on 0.30m plate)
    let mut m_plate = make_box(0.30, 0.30, 0.05, 30);
    m_plate.translate(Vec3::new(0.0, 0.0, 0.025)); // z in [0, 0.05]
    let mut m_boss = make_cylinder(0.02, 0.08, 128, 31);
    m_boss.translate(Vec3::new(0.0, 0.0, 0.09)); // z in [0.05, 0.13] flush!
    let r_m_boss = boolean_op(&m_plate, &m_boss, BoolOp::Union, Some("mboss"), 32).unwrap();
    assert_watertight_manifold("meter_002_cyl128_flush_boss_union", &r_m_boss, Some(1));

    let mut m_pocket = make_cylinder(0.02, 0.02, 128, 33);
    m_pocket.translate(Vec3::new(0.0, 0.0, 0.04)); // z in [0.03, 0.05] flush top!
    let r_m_cut = boolean_op(&m_plate, &m_pocket, BoolOp::Difference, Some("mpkt"), 34).unwrap();
    assert_watertight_manifold("meter_002_cyl128_flush_pocket_cut", &r_m_cut, Some(1));

    // 9. Spur gear flush boss on plate at meter scale
    let mut g_boss = make_gear(16, 0.002, 0.02, 20.0, 0.0, 0.0001, 35).unwrap();
    let gz_min = g_boss.aabb().min.z;
    g_boss.translate(Vec3::new(0.0, 0.0, 0.05 - gz_min)); // seat bottom flush at z=0.05!
    let r_g = boolean_op(&m_plate, &g_boss, BoolOp::Union, Some("gboss"), 36).unwrap();
    assert_watertight_manifold("meter_spur_gear_flush_boss", &r_g, Some(1));

    // 10. Sub-tolerance f32 roundtrip flush offset (~5e-7 gap) still welds cleanly into 1 solid
    let mut jitter_boss = make_cylinder(4.0, 5.0, 48, 37);
    jitter_boss.translate(Vec3::new(0.0, 0.0, 4.5 + 5e-7));
    let r_jit = boolean_op(&plate0, &jitter_boss, BoolOp::Union, Some("jboss"), 38).unwrap();
    assert_watertight_manifold("f32_jitter_flush_cyl_boss_union", &r_jit, Some(1));

    // 11. Two mutually tangent cylinders flush on z=2 plate
    let mut c1 = make_cylinder(3.0, 5.0, 32, 39);
    c1.translate(Vec3::new(3.0, 0.0, 4.5));
    let mut c2 = make_cylinder(3.0, 5.0, 32, 40);
    c2.translate(Vec3::new(-3.0, 0.0, 4.5));
    let u1 = boolean_op(&plate0, &c1, BoolOp::Union, Some("c1"), 41).unwrap();
    let u2 = boolean_op(&u1, &c2, BoolOp::Union, Some("c2"), 42).unwrap();
    assert_watertight_manifold("two_tangent_cyls_flush_on_plate", &u2, Some(1));
}

use forma_core::bake::{
    apply_slope_overlay, apply_spatial_shader, bake_mesh_texture, eval_spatial_shader, ShadeMode,
    SpatialShader,
};
use forma_core::export::{write_glb_bytes_with_unit, LengthUnit};
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::nature::{
    convex_hull_points, displace_mesh, filter_frames, jitter_vec3, make_branches, make_seeded_hull,
    make_tufts_cone, make_tufts_cone_with_tip, make_tufts_pad, offset_frames, phyllotaxis,
    place_on_frames, raycast_down_z, scatter_mesh, snap_mesh_to_target, subdivide_max_edge, vary,
    BranchParams, NoiseField, NoiseKind, GOLDEN_ANGLE_DEG,
};
use forma_core::primitives::make_box;
use forma_core::MeshInvariants as Inv;

fn assert_strict_manifold(inv: &Inv, label: &str) {
    assert!(inv.watertight, "{label}: expected watertight: {inv:?}");
    assert_eq!(inv.non_manifold_edges, 0, "{label}: non-manifold edges: {inv:?}");
    assert_eq!(inv.boundary_edges, 0, "{label}: boundary edges: {inv:?}");
    assert!(inv.signed_volume > 0.0, "{label}: expected positive signed volume: {inv:?}");
    assert!(inv.consistent_winding, "{label}: inconsistent winding: {inv:?}");
    assert_eq!(inv.degenerate_faces, 0, "{label}: degenerate faces: {inv:?}");
    assert_eq!(inv.nan_verts, 0, "{label}: non-finite verts");
}

#[test]
fn test_principle1_noise_subdivide_displace_and_hull() {
    // 1A: Deterministic seeded noise modes
    let p = Vec3::new(0.73, -1.14, 0.48);
    for kind in [NoiseKind::Fbm, NoiseKind::Ridged, NoiseKind::Strata, NoiseKind::Waves] {
        let f1 = NoiseField::new(kind, 2.1, 4, 1.3, Vec3::X, 301);
        let f2 = NoiseField::new(kind, 2.1, 4, 1.3, Vec3::X, 301);
        let f3 = NoiseField::new(kind, 2.1, 4, 1.3, Vec3::X, 404);
        assert_eq!(f1.eval(p).to_bits(), f2.eval(p).to_bits());
        assert_ne!(f1.eval(p).to_bits(), f3.eval(p).to_bits());
    }

    // 1B: Seeded convex hull rock crag (watertight, outward normals, flat bottom)
    let hull = make_seeded_hull(30, Vec3::new(1.2, 0.9, 1.0), 0.30, true, 301, 1).unwrap();
    let hull_inv = MeshInvariants::compute(&hull);
    assert_strict_manifold(&hull_inv, "seeded_hull");
    assert!((hull.aabb().min.z).abs() < 1e-6, "flat-bottom hull must rest on z=0");

    let box_pts = make_box(1.0, 1.0, 1.0, 2);
    let box_hull = convex_hull_points(&box_pts.verts, 3).unwrap();
    let bh_inv = MeshInvariants::compute(&box_hull);
    assert_strict_manifold(&bh_inv, "convex_hull_points");
    assert!((bh_inv.volume - 1.0).abs() < 1e-6);

    // 1C: Watertight edge-length subdivision (no T-junctions)
    let sub = subdivide_max_edge(&hull, 0.35, 4).unwrap();
    let sub_inv = MeshInvariants::compute(&sub);
    assert_strict_manifold(&sub_inv, "subdivide_max_edge");
    assert!(sub.faces.len() > hull.faces.len());
    for f in &sub.faces {
        for i in 0..f.verts.len() {
            let a = sub.verts[f.verts[i]];
            let b = sub.verts[f.verts[(i + 1) % f.verts.len()]];
            assert!((a - b).len() <= 0.3501, "edge exceeded max step after subdivide");
        }
    }

    // 1D: Displace with bottom-pinning + smooth fade
    let field = NoiseField::new(NoiseKind::Strata, 3.2, 3, 0.6, Vec3::Z, 301);
    let disp = displace_mesh(&sub, &field, 0.08, None, None, Some((0.08, 0.40)), true, 5).unwrap();
    let disp_inv = MeshInvariants::compute(&disp);
    assert_strict_manifold(&disp_inv, "displace_mesh");
    assert!(
        (disp.aabb().min.z).abs() < 1e-6,
        "pin_bottom=true must keep min z == 0.0 (got {})",
        disp.aabb().min.z
    );
}

#[test]
fn test_principle2_branches_closed_tubes_and_tip_frames() {
    let params = BranchParams {
        length: 3.4,
        diameter: 0.38,
        levels: 2,
        children: 4,
        attach_min: 0.45,
        attach_max: 0.90,
        angle_deg: 50.0,
        azimuth_deg: GOLDEN_ANGLE_DEG,
        length_ratio: 0.55,
        diameter_ratio: 0.55,
        tip_ratio: 0.22,
        min_d: 0.0,
        wander: 0.25,
        droop: 0.05,
        jitter: 0.12,
        radial_segs: 7,
        crown_tip: true,
        union_shells: false,
        seed: 301,
    };
    let tree = make_branches(&params, 10).unwrap();
    let inv = MeshInvariants::compute(&tree);
    assert_strict_manifold(&inv, "branches");
    assert!(
        tree.tip_frames.len() >= 5,
        "expected trunk crown + child tip frames, got {}",
        tree.tip_frames.len()
    );
    for (i, tf) in tree.tip_frames.iter().enumerate() {
        assert!((tf.normal.len() - 1.0).abs() < 1e-5, "tip {i} normal not unit");
        assert!((tf.tangent.len() - 1.0).abs() < 1e-5, "tip {i} tangent not unit");
        assert!(tf.normal.dot(tf.tangent).abs() < 1e-5, "tip {i} axes not orthogonal");
    }
}

#[test]
fn test_principle3_scatter_filter_snap_and_place() {
    let rock = make_seeded_hull(28, Vec3::new(1.2, 1.0, 1.0), 0.25, true, 77, 20).unwrap();
    let rock_sc = scatter_mesh(&rock, 40, 0.22, 77).unwrap();
    assert!(!rock_sc.is_empty());

    let ledges = filter_frames(&rock_sc, Some(0.55), None, Some(0.20), None, Some(8));
    assert!(!ledges.is_empty());
    for f in &ledges {
        assert!(f.normal.z >= 0.5499, "slope filter failed: nz={}", f.normal.z);
        assert!(f.origin.z >= 0.1999, "height filter failed: z={}", f.origin.z);
    }

    let sunk = offset_frames(&ledges, -0.05, None);
    for (a, b) in ledges.iter().zip(sunk.iter()) {
        assert!((a.origin - b.origin - a.normal * 0.05).len() < 1e-6);
    }

    let hit = raycast_down_z(&rock, 0.0, 0.0, Some(10.0)).expect("raycast center should hit flat hull");
    assert!(hit.origin.z > 0.2);

    let prop = make_tufts_cone(5, 0.35, 0.08, 0.08, 22.0, 0.18, 4, 77, 21).unwrap();
    let snapped_prop = snap_mesh_to_target(&prop, &rock, Some((0.0, 0.0)), -0.04, 0.85, Some(0.0)).unwrap();
    assert!(snapped_prop.aabb().min.z >= 0.0);

    let placed = place_on_frames(&prop, &sunk, -0.02, 0.75, 0.2, false, true, Some(0.0), false, 77, 22).unwrap();
    let placed_inv = MeshInvariants::compute(&placed);
    assert_strict_manifold(&placed_inv, "place_on_frames");
}

#[test]
fn test_principle4_and_5_tufts_and_variation() {
    let cone_tuft = make_tufts_cone(7, 0.42, 0.10, 0.10, 26.0, 0.22, 4, 301, 30).unwrap();
    let cone_inv = MeshInvariants::compute(&cone_tuft);
    assert_strict_manifold(&cone_inv, "tufts_cone");

    let pad = make_tufts_pad(5, 1.30, 0.44, 0.13, 2, 301, 31).unwrap();
    let pad_inv = MeshInvariants::compute(&pad);
    assert_strict_manifold(&pad_inv, "tufts_pad");
    assert!(pad.aabb().max.z > pad.aabb().min.z);

    // Deterministic seeded helpers
    assert_eq!(vary(1.0, 0.25, 3, 301).to_bits(), vary(1.0, 0.25, 3, 301).to_bits());
    assert_ne!(vary(1.0, 0.25, 3, 301).to_bits(), vary(1.0, 0.25, 3, 404).to_bits());
    let j1 = jitter_vec3(Vec3::splat(1.0), Vec3::splat(0.2), 1, 301);
    let j2 = jitter_vec3(Vec3::splat(1.0), Vec3::splat(0.2), 1, 301);
    assert_eq!(j1.x.to_bits(), j2.x.to_bits());

    let spiral = phyllotaxis(12, 1.0, 0.5, 0.0, GOLDEN_ANGLE_DEG, 0.2, 301).unwrap();
    assert_eq!(spiral.len(), 12);
}

#[test]
fn test_principle6_spatial_shader_uv_bake_and_untextured_invariance() {
    // 6A: Untextured CAD mesh must export without TEXCOORD_0 or images and be deterministic
    let cad = make_box(2.0, 1.5, 1.0, 40);
    let glb_a = write_glb_bytes_with_unit(&cad, true, LengthUnit::Mm).unwrap();
    let glb_b = write_glb_bytes_with_unit(&cad, true, LengthUnit::Mm).unwrap();
    assert_eq!(glb_a, glb_b);
    let jlen_a = u32::from_le_bytes(glb_a[12..16].try_into().unwrap()) as usize;
    let gltf_cad: serde_json::Value = serde_json::from_slice(&glb_a[20..20 + jlen_a]).unwrap();
    assert!(gltf_cad.get("images").is_none(), "untextured CAD GLB must not emit images");
    assert!(gltf_cad.get("textures").is_none(), "untextured CAD GLB must not emit textures");
    assert!(
        gltf_cad["materials"][0]["pbrMetallicRoughness"].get("baseColorTexture").is_none(),
        "untextured CAD GLB must not emit baseColorTexture"
    );

    // 6B: Spatial shader + UV bake + embedded PNG GLB verification
    let mut rock = make_seeded_hull(24, Vec3::new(1.1, 0.9, 1.0), 0.25, true, 301, 41).unwrap();
    let mut sh = SpatialShader::new(ShadeMode::Strata, [0.26, 0.25, 0.23], [0.58, 0.53, 0.46], 3.5, 0.5, 301);
    sh.overlay_color = Some([0.24, 0.44, 0.17]);
    sh.overlay_min_nz = 0.58;
    let c_top = eval_spatial_shader(&sh, Vec3::new(0.0, 0.0, 1.0), Vec3::Z);
    let c_side = eval_spatial_shader(&sh, Vec3::new(1.0, 0.0, 0.5), Vec3::X);
    assert!(c_top[1] > c_top[0], "upper slope normal must trigger moss green channel: {c_top:?}");
    assert_ne!(c_top, c_side);

    apply_spatial_shader(&mut rock, "mossy_rock", sh, 0.0, 0.88, None);
    apply_slope_overlay(&mut rock, [0.24, 0.44, 0.17], 0.58, 0.18, 0.16, 301);
    let stats = bake_mesh_texture(&mut rock, 256).unwrap();
    assert_eq!(stats.tex_size, 256);
    assert_eq!(stats.inverted_tris, 0);
    assert_eq!(stats.overlapping_charts, 0);
    assert!(stats.charts > 0);

    let tex_glb = write_glb_bytes_with_unit(&rock, true, LengthUnit::M).unwrap();
    let jlen = u32::from_le_bytes(tex_glb[12..16].try_into().unwrap()) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&tex_glb[20..20 + jlen]).unwrap();
    let bin_off = 20 + jlen + 8;
    let bin = &tex_glb[bin_off..];

    let mat = &gltf["materials"][0]["pbrMetallicRoughness"];
    let bcf: Vec<f64> = mat["baseColorFactor"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(bcf, vec![1.0, 1.0, 1.0, 1.0]);
    assert!(mat["baseColorTexture"]["index"].as_u64().is_some());

    // Embedded PNG check
    let img_bv = gltf["images"][0]["bufferView"].as_u64().unwrap() as usize;
    assert_eq!(gltf["images"][0]["mimeType"], "image/png");
    let bv = &gltf["bufferViews"][img_bv];
    let ioff = bv["byteOffset"].as_u64().unwrap() as usize;
    let ilen = bv["byteLength"].as_u64().unwrap() as usize;
    let png = &bin[ioff..ioff + ilen];
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
    let w = u32::from_be_bytes(png[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(png[20..24].try_into().unwrap());
    assert_eq!((w, h), (256, 256));

    // TEXCOORD_0 range & non-flipped winding check
    let prim = &gltf["meshes"][0]["primitives"][0];
    let uv_acc_idx = prim["attributes"]["TEXCOORD_0"].as_u64().unwrap() as usize;
    let idx_acc_idx = prim["indices"].as_u64().unwrap() as usize;
    let uv_acc = &gltf["accessors"][uv_acc_idx];
    let uv_bv = &gltf["bufferViews"][uv_acc["bufferView"].as_u64().unwrap() as usize];
    let uvo = uv_bv["byteOffset"].as_u64().unwrap() as usize;
    let uvc = uv_acc["count"].as_u64().unwrap() as usize;
    let mut uvs = Vec::with_capacity(uvc);
    for k in 0..uvc {
        let p = uvo + k * 8;
        let u = f32::from_le_bytes(bin[p..p + 4].try_into().unwrap());
        let v = f32::from_le_bytes(bin[p + 4..p + 8].try_into().unwrap());
        assert!(u.is_finite() && (0.0..=1.0).contains(&u), "invalid u={u}");
        assert!(v.is_finite() && (0.0..=1.0).contains(&v), "invalid v={v}");
        uvs.push((u as f64, v as f64));
    }

    let idx_acc = &gltf["accessors"][idx_acc_idx];
    let idx_bv = &gltf["bufferViews"][idx_acc["bufferView"].as_u64().unwrap() as usize];
    let io = idx_bv["byteOffset"].as_u64().unwrap() as usize;
    let ic = idx_acc["count"].as_u64().unwrap() as usize;
    let ctype = idx_acc["componentType"].as_u64().unwrap();
    for t in (0..ic).step_by(3) {
        let get_i = |off_i: usize| -> usize {
            if ctype == 5123 {
                u16::from_le_bytes(bin[io + off_i * 2..io + off_i * 2 + 2].try_into().unwrap()) as usize
            } else {
                u32::from_le_bytes(bin[io + off_i * 4..io + off_i * 4 + 4].try_into().unwrap()) as usize
            }
        };
        let (a, b, c) = (uvs[get_i(t)], uvs[get_i(t + 1)], uvs[get_i(t + 2)]);
        let area2 = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
        assert!(area2 > 1e-12, "flipped/degenerate UV tri area2={area2}");
    }
}

#[test]
fn test_branches_min_d_floor_and_tufts_cone_blunt_tip() {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    let radial_segs = 10usize;
    let params_floor = BranchParams {
        length: 2.8,
        diameter: 0.24,
        levels: 3,
        children: 3,
        attach_min: 0.40,
        attach_max: 0.88,
        angle_deg: 48.0,
        azimuth_deg: GOLDEN_ANGLE_DEG,
        length_ratio: 0.50,
        diameter_ratio: 0.40,
        tip_ratio: 0.20,
        min_d: 0.12,
        wander: 0.20,
        droop: 0.06,
        jitter: 0.15,
        radial_segs,
        crown_tip: true,
        union_shells: false,
        seed: 301,
    };
    let tree = make_branches(&params_floor, 90).unwrap();
    let inv = MeshInvariants::compute(&tree);
    assert_strict_manifold(&inv, "branches_min_d");
    assert!(tree.tip_frames.iter().all(|f| f.scale >= 0.06 - 1e-9));

    // Partition face shells via shared vertices and verify every ring diameter across all shells
    let nf = tree.faces.len();
    let mut parent: Vec<usize> = (0..nf).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut v2f: BTreeMap<usize, usize> = BTreeMap::new();
    for (fi, f) in tree.faces.iter().enumerate() {
        for &vi in &f.verts {
            if let Some(&prev) = v2f.get(&vi) {
                let ra = find(&mut parent, fi);
                let rb = find(&mut parent, prev);
                if ra != rb {
                    parent[rb] = ra;
                }
            } else {
                v2f.insert(vi, fi);
            }
        }
    }
    let mut shells: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for fi in 0..nf {
        let r = find(&mut parent, fi);
        shells.entry(r).or_default().push(fi);
    }
    assert!(shells.len() >= 10, "expected >= 10 branch shells, got {}", shells.len());

    let mut checked_rings = 0usize;
    for face_ids in shells.values() {
        let mut adj: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        let mut bark_verts: BTreeSet<usize> = BTreeSet::new();
        for &fi in face_ids {
            let f = &tree.faces[fi];
            if f.tags.iter().any(|t| t == "bark") {
                for &vi in &f.verts {
                    bark_verts.insert(vi);
                }
            }
            let vs = &f.verts;
            for k in 0..vs.len() {
                let a = vs[k];
                let b = vs[(k + 1) % vs.len()];
                adj.entry(a).or_default().insert(b);
                adj.entry(b).or_default().insert(a);
            }
        }
        let apexes: Vec<usize> = adj.iter().filter(|(_, s)| s.len() == radial_segs).map(|(&v, _)| v).collect();
        assert_eq!(apexes.len(), 2, "expected 2 apexes per closed branch shell");
        let start = apexes[0];
        let mut dist: BTreeMap<usize, usize> = BTreeMap::new();
        let mut q = VecDeque::new();
        dist.insert(start, 0);
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            let d = dist[&u];
            for &v in &adj[&u] {
                if !dist.contains_key(&v) {
                    dist.insert(v, d + 1);
                    q.push_back(v);
                }
            }
        }
        let mut layers: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (v, d) in dist {
            layers.entry(d).or_default().push(v);
        }
        for ring in layers.values() {
            if ring.len() != radial_segs || !ring.iter().all(|v| bark_verts.contains(v)) {
                continue;
            }
            let mut center = Vec3::ZERO;
            for &vi in ring {
                center += tree.verts[vi];
            }
            center = center / (radial_segs as f64);
            let r_mean: f64 = ring.iter().map(|&vi| (tree.verts[vi] - center).len()).sum::<f64>()
                / (radial_segs as f64);
            assert!(
                2.0 * r_mean >= 0.12 - 1e-6,
                "ring diameter {} below min_d 0.12",
                2.0 * r_mean
            );
            checked_rings += 1;
        }
    }
    assert!(checked_rings > 40);

    // Backwards-compatible default min_d=0.0 permits slender tips < 0.03 radius
    let mut params_default = params_floor;
    params_default.min_d = 0.0;
    let tree_thin = make_branches(&params_default, 91).unwrap();
    assert!(tree_thin.tip_frames.iter().any(|f| f.scale < 0.03));

    // Blunt-tip cone tufts
    let pointed = make_tufts_cone(6, 0.40, 0.13, 0.08, 20.0, 0.15, 5, 301, 92).unwrap();
    let pointed_zero = make_tufts_cone_with_tip(6, 0.40, 0.13, 0.08, 20.0, 0.15, 5, 0.0, 301, 92).unwrap();
    assert_eq!(pointed.verts.len(), pointed_zero.verts.len());
    assert_eq!(pointed.faces.len(), pointed_zero.faces.len());
    let blunt = make_tufts_cone_with_tip(6, 0.40, 0.13, 0.08, 20.0, 0.15, 5, 0.26, 301, 93).unwrap();
    let blunt_inv = MeshInvariants::compute(&blunt);
    assert_strict_manifold(&blunt_inv, "tufts_cone_blunt");
    assert!(blunt.faces.len() > pointed.faces.len());
}

use mmcad_core::boolean::{boolean_op, has_self_intersections, BoolOp};
use mmcad_core::deform::{deform_lattice, deform_lattice_grid, deform_lattice_grid_ex, LatticeSubdiv};
use mmcad_core::export::{write_glb_bytes_with_opts, LengthUnit};
use mmcad_core::math::Vec3;
use mmcad_core::mesh::{CustomAttrKind, Material, PolyMesh};
use mmcad_core::ops::{
    bevel_edges, decimate_mesh_with_opts, mirror_mesh, shell_solid, subsurf_catmull_clark_creased,
    DecimateOptions,
};
use mmcad_core::primitives::{
    make_box, make_cylinder, make_loft3d, make_loft3d_ex, make_pipe, make_revolve_ex, make_sphere,
    Loft3dSectionInput,
};
use mmcad_core::selector::EdgeSelector;
use mmcad_core::uv::{pack_oct_normals, project_uv, OctNormalRange, ProjectUvMode};
use mmcad_core::{MeshInvariants, Scene};

fn parse_glb_json(glb: &[u8]) -> serde_json::Value {
    assert!(glb.len() >= 20 && &glb[0..4] == b"glTF");
    let jlen = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    serde_json::from_slice(&glb[20..20 + jlen]).unwrap()
}

fn read_accessor_f32_vec(
    glb: &[u8],
    gltf: &serde_json::Value,
    acc_idx: usize,
    comps: usize,
) -> Vec<Vec<f32>> {
    let jlen = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let bin_start = 20 + jlen + 8;
    let acc = &gltf["accessors"][acc_idx];
    let bv = &gltf["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
    let count = acc["count"].as_u64().unwrap() as usize;
    let off = bin_start
        + bv["byteOffset"].as_u64().unwrap_or(0) as usize
        + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let ctype = acc["componentType"].as_u64().unwrap();
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut row = Vec::with_capacity(comps);
        for c in 0..comps {
            if ctype == 5126 {
                let b = off + (i * comps + c) * 4;
                row.push(f32::from_le_bytes([
                    glb[b],
                    glb[b + 1],
                    glb[b + 2],
                    glb[b + 3],
                ]));
            } else if ctype == 5123 {
                let b = off + (i * comps + c) * 2;
                let u = u16::from_le_bytes([glb[b], glb[b + 1]]);
                row.push(u as f32 / 65535.0);
            } else {
                panic!("unexpected componentType {ctype}");
            }
        }
        out.push(row);
    }
    out
}

fn decode_oct_yup(uv: [f32; 2], zero_one: bool) -> [f64; 3] {
    let ex = if zero_one {
        uv[0] as f64 * 2.0 - 1.0
    } else {
        uv[0] as f64
    };
    let ey = if zero_one {
        uv[1] as f64 * 2.0 - 1.0
    } else {
        uv[1] as f64
    };
    let mut nx = ex;
    let mut ny = ey;
    let nz = 1.0 - ex.abs() - ey.abs();
    let t = (-nz).max(0.0);
    nx += if nx >= 0.0 { -t } else { t };
    ny += if ny >= 0.0 { -t } else { t };
    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
    [nx / len, ny / len, nz / len]
}

fn tri_count(m: &PolyMesh) -> usize {
    m.faces.iter().map(|f| f.verts.len().saturating_sub(2)).sum()
}

#[test]
fn test_decimate_strict_thin_shells_rings_cloaks_and_attr_preservation() {
    // 1. Thin beveled open-top shell
    let mut b = make_box(1.0, 0.8, 0.5, 1);
    b = bevel_edges(&b, &EdgeSelector::All, 0.06, 2, 2).unwrap();
    let thin_shell = shell_solid(&b, 0.03, true, 3).unwrap();
    for ratio in [0.35, 0.40, 0.50] {
        let (dec, _) = decimate_mesh_with_opts(
            &thin_shell,
            ratio,
            None,
            DecimateOptions::default(),
            4,
        )
        .unwrap();
        let inv = MeshInvariants::compute(&dec);
        assert!(
            inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0,
            "shell ratio={ratio}: {inv:?}"
        );
        assert!(
            !has_self_intersections(&dec),
            "shell ratio={ratio} self-intersected"
        );
    }

    // 2. Buckled hollow ring
    let ring = make_pipe(0.38, 0.32, 0.10, 32, 5).unwrap();
    let mut deltas = vec![Vec3::ZERO; 8];
    deltas[5] = Vec3::new(0.03, 0.0, 0.04);
    deltas[6] = Vec3::new(-0.02, 0.02, 0.03);
    let buckled_ring =
        deform_lattice_grid_ex(&ring, 2, 2, 2, &deltas, true, LatticeSubdiv::None, 6).unwrap();
    for ratio in [0.35, 0.40, 0.50] {
        let (dec, _) = decimate_mesh_with_opts(
            &buckled_ring,
            ratio,
            None,
            DecimateOptions::default(),
            7,
        )
        .unwrap();
        let inv = MeshInvariants::compute(&dec);
        assert!(
            inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0,
            "ring ratio={ratio}: {inv:?}"
        );
        assert!(
            !has_self_intersections(&dec),
            "ring ratio={ratio} self-intersected"
        );
    }

    // 3. Pleated cloak with TEXCOORD_0, TEXCOORD_1, COLOR_0, and Normal3 custom attr
    let mut cloak = make_revolve_ex(
        &[(0.0, 0.0), (0.36, 0.0), (0.30, 0.30), (0.20, 0.65), (0.0, 0.65)],
        40,
        (1.15, 0.90),
        12,
        0.14,
        0.0,
        8,
    )
    .unwrap();
    project_uv(
        &mut cloak,
        ProjectUvMode::Cylindrical,
        "z",
        None,
        [0.0, 0.0, 1.0, 1.0],
        0,
        None,
    )
    .unwrap();
    pack_oct_normals(&mut cloak, None, OctNormalRange::ZeroOne).unwrap();
    cloak.assign_vertex_color([0.75, 0.25, 0.35, 1.0], None);
    cloak.compute_smooth_normals_attr("_OUTLINE_NORMAL").unwrap();
    for ratio in [0.35, 0.40, 0.50] {
        let (dec, _warn) = decimate_mesh_with_opts(
            &cloak,
            ratio,
            None,
            DecimateOptions::default(),
            9,
        )
        .unwrap();
        let inv = MeshInvariants::compute(&dec);
        assert!(
            inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0,
            "cloak ratio={ratio}: {inv:?}"
        );
        assert!(
            !has_self_intersections(&dec),
            "cloak ratio={ratio} self-intersected"
        );
        assert!(dec.has_uvs2(), "TEXCOORD_1 lost during decimate");
        assert!(dec.has_vertex_colors(), "COLOR_0 lost during decimate");
        let n_attr = dec
            .custom_attrs
            .get("_OUTLINE_NORMAL")
            .expect("_OUTLINE_NORMAL lost");
        assert_eq!(n_attr.kind, CustomAttrKind::Normal3);
        for row in &n_attr.corners {
            for c in row {
                let len = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
                assert!(
                    (len - 1.0).abs() < 1e-3,
                    "non-unit Normal3 after decimate: {c:?}"
                );
            }
        }
        assert!(
            dec.faces.iter().all(|f| f.uvs.len() == f.verts.len()),
            "TEXCOORD_0 mismatch"
        );
    }

    // 4. Aggressive unreachable target triggers strict step-back warning while staying valid
    let (dec_sb, warn_sb) = decimate_mesh_with_opts(
        &thin_shell,
        0.5,
        Some(4),
        DecimateOptions {
            strict: true,
            preserve_creases: true,
            preserve_uv: true,
        },
        10,
    )
    .unwrap();
    let inv_sb = MeshInvariants::compute(&dec_sb);
    assert!(
        inv_sb.watertight
            && inv_sb.non_manifold_edges == 0
            && inv_sb.boundary_edges == 0
            && !has_self_intersections(&dec_sb)
    );
    assert!(
        warn_sb.is_some() || dec_sb.faces.len() <= 6,
        "expected step-back warning when target faces=4 unreachable (got {} faces)",
        dec_sb.faces.len()
    );
}

#[test]
fn test_lattice_non_inflating_adaptive_and_backward_compat() {
    let coarse_box = make_box(1.0, 1.0, 1.0, 1);
    let coarse_tris = tri_count(&coarse_box);
    assert_eq!(coarse_tris, 12);
    let mut deltas = vec![Vec3::ZERO; 8];
    deltas[7] = Vec3::new(0.1, 0.1, 0.2);

    // (a) Explicit subdivs=0 (LatticeSubdiv::None) keeps exact 1.0x triangle count
    let lat_none = deform_lattice_grid_ex(
        &coarse_box,
        2,
        2,
        2,
        &deltas,
        true,
        LatticeSubdiv::None,
        2,
    )
    .unwrap();
    assert_eq!(tri_count(&lat_none), coarse_tris);

    // (b) Adaptive skips subdivision on already-dense mesh
    let dense = make_sphere(0.5, 20, 12, 3);
    let dense_tris = tri_count(&dense);
    let lat_dense = deform_lattice_grid_ex(
        &dense,
        2,
        2,
        2,
        &deltas,
        true,
        LatticeSubdiv::Adaptive,
        4,
    )
    .unwrap();
    assert_eq!(
        tri_count(&lat_dense),
        dense_tris,
        "adaptive lattice inflated dense sphere"
    );

    // (c) Adaptive still subdivides coarse 12-tri box
    let lat_coarse_ad = deform_lattice_grid_ex(
        &coarse_box,
        2,
        2,
        2,
        &deltas,
        true,
        LatticeSubdiv::Adaptive,
        5,
    )
    .unwrap();
    assert!(
        tri_count(&lat_coarse_ad) > coarse_tris,
        "adaptive lattice failed to subdivide coarse box"
    );

    // (d) Legacy 2x2x2 and grid(..., subdivs=0) remain backward compatible (auto-subdivide coarse box)
    let corners = [
        Vec3::new(-0.5, -0.5, -0.5),
        Vec3::new(0.5, -0.5, -0.5),
        Vec3::new(-0.5, 0.5, -0.5),
        Vec3::new(0.5, 0.5, -0.5),
        Vec3::new(-0.5, -0.5, 0.5),
        Vec3::new(0.5, -0.5, 0.5),
        Vec3::new(-0.5, 0.5, 0.5),
        Vec3::new(0.6, 0.6, 0.7),
    ];
    let lat_legacy = deform_lattice(&coarse_box, &corners, 6).unwrap();
    assert!(tri_count(&lat_legacy) > coarse_tris);
    let lat_grid_legacy =
        deform_lattice_grid(&coarse_box, 2, 2, 2, &deltas, true, 0, 7).unwrap();
    assert!(tri_count(&lat_grid_legacy) > coarse_tris);
}

#[test]
fn test_loft3d_sharp_corners_proportional_spans_and_split_normals() {
    let base_loop = vec![
        Vec3::new(0.0, 0.08, 0.0),
        Vec3::new(0.025, 0.0, 0.0),
        Vec3::new(0.0, -0.08, 0.0),
        Vec3::new(-0.025, 0.0, 0.0),
    ];
    let top_loop = vec![
        Vec3::new(0.0, 0.05, 0.6),
        Vec3::new(0.015, 0.0, 0.6),
        Vec3::new(0.0, -0.05, 0.6),
        Vec3::new(-0.015, 0.0, 0.6),
    ];
    let secs = [
        Loft3dSectionInput::Loop3d(base_loop.clone()),
        Loft3dSectionInput::Loop3d(top_loop.clone()),
    ];
    let m = make_loft3d_ex(&secs, 16, false, 0, true, 35.0, 1).unwrap();
    let inv = MeshInvariants::compute(&m);
    assert!(
        inv.watertight && inv.non_manifold_edges == 0 && inv.genus == 0,
        "{inv:?}"
    );
    assert!(!m.sharp_edges.is_empty(), "sharp_edges should be populated");

    // Every corner vertex must appear verbatim in output vertices
    for target in base_loop.iter().chain(top_loop.iter()) {
        assert!(
            m.verts.iter().any(|&v| (v - *target).len() < 1e-6),
            "missing sharp corner {target:?}"
        );
    }

    // Verify sharp longitudinal ridge produces split normals
    let cns = m.compute_corner_normals();
    let mut split_found = false;
    for &(u, _v) in &m.sharp_edges {
        let mut nrms = Vec::new();
        for (fi, f) in m.faces.iter().enumerate() {
            if let Some(ci) = f.verts.iter().position(|&vi| vi == u) {
                nrms.push(cns[fi][ci]);
            }
        }
        for i in 0..nrms.len() {
            for j in (i + 1)..nrms.len() {
                if nrms[i].dot(nrms[j]) < 0.90 {
                    split_found = true;
                }
            }
        }
    }
    assert!(
        split_found,
        "expected split shading normals along ridged blade corner"
    );

    // Proportional span allocation on asymmetric 4x1 rectangle with segs=20
    let rect_bot = vec![
        Vec3::new(-2.0, -0.5, 0.0),
        Vec3::new(2.0, -0.5, 0.0),
        Vec3::new(2.0, 0.5, 0.0),
        Vec3::new(-2.0, 0.5, 0.0),
    ];
    let rect_top = vec![
        Vec3::new(-2.0, -0.5, 1.0),
        Vec3::new(2.0, -0.5, 1.0),
        Vec3::new(2.0, 0.5, 1.0),
        Vec3::new(-2.0, 0.5, 1.0),
    ];
    let m_rect = make_loft3d_ex(
        &[
            Loft3dSectionInput::Loop3d(rect_bot.clone()),
            Loft3dSectionInput::Loop3d(rect_top.clone()),
        ],
        20,
        false,
        0,
        true,
        35.0,
        2,
    )
    .unwrap();
    for corner in rect_bot.iter().chain(rect_top.iter()) {
        assert!(
            m_rect.verts.iter().any(|&v| (v - *corner).len() < 1e-6),
            "missing rect corner {corner:?}"
        );
    }
    let long_edge_pts = m_rect
        .verts
        .iter()
        .filter(|v| v.z.abs() < 1e-6 && (v.y - (-0.5)).abs() < 1e-6 && v.x > -2.0 + 1e-5 && v.x < 2.0 - 1e-5)
        .count();
    let short_edge_pts = m_rect
        .verts
        .iter()
        .filter(|v| v.z.abs() < 1e-6 && (v.x - 2.0).abs() < 1e-6 && v.y > -0.5 + 1e-5 && v.y < 0.5 - 1e-5)
        .count();
    assert!(
        long_edge_pts > short_edge_pts,
        "expected more samples on 4-unit span ({long_edge_pts}) than 1-unit span ({short_edge_pts})"
    );

    // Mixed corner count (diamond k=4 -> circle k=0) succeeds watertight
    let circle: Vec<Vec3> = (0..16)
        .map(|k| {
            let a = (k as f64) * 2.0 * std::f64::consts::PI / 16.0;
            Vec3::new(0.06 * a.cos(), 0.06 * a.sin(), 0.4)
        })
        .collect();
    let m_mix = make_loft3d_ex(
        &[
            Loft3dSectionInput::Loop3d(base_loop.clone()),
            Loft3dSectionInput::Loop3d(circle),
        ],
        16,
        false,
        0,
        true,
        35.0,
        3,
    )
    .unwrap();
    let inv_mix = MeshInvariants::compute(&m_mix);
    assert!(
        inv_mix.watertight && inv_mix.non_manifold_edges == 0,
        "{inv_mix:?}"
    );

    // Backward compat when sharp_corners=false
    let m_old = make_loft3d(&secs, 16, false, 0, 4).unwrap();
    let m_new_off = make_loft3d_ex(&secs, 16, false, 0, false, 35.0, 4).unwrap();
    assert_eq!(m_old.verts.len(), m_new_off.verts.len());
    assert_eq!(m_old.faces.len(), m_new_off.faces.len());
    assert!(m_new_off.sharp_edges.is_empty());
}

#[test]
fn test_project_uv_oct_normals_texcoord1_survival_and_material_slot() {
    // 1. Cylindrical seam unwrap check (no backward wrap-around streaks)
    let mut cyl = make_cylinder(0.4, 1.0, 24, 1);
    project_uv(
        &mut cyl,
        ProjectUvMode::Cylindrical,
        "z",
        None,
        [0.0, 0.0, 1.0, 1.0],
        0,
        None,
    )
    .unwrap();
    for f in &cyl.faces {
        if f.uvs.len() == 4 {
            let umin = f.uvs.iter().map(|uv| uv[0]).fold(f32::INFINITY, f32::min);
            let umax = f
                .uvs
                .iter()
                .map(|uv| uv[0])
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(
                umax - umin < 0.5,
                "cylindrical seam wrap streak on face: {:?}",
                f.uvs
            );
        }
    }

    // 2. Planar + uv_rect + channel=1 + Box
    let mut b = make_box(2.0, 1.0, 0.5, 2);
    project_uv(
        &mut b,
        ProjectUvMode::Planar,
        "z",
        None,
        [0.25, 0.5, 0.75, 1.0],
        1,
        None,
    )
    .unwrap();
    assert!(b.has_uvs2());
    for f in &b.faces {
        for uv in &f.uvs2 {
            assert!(uv[0] >= 0.25 - 1e-6 && uv[0] <= 0.75 + 1e-6);
            assert!(uv[1] >= 0.5 - 1e-6 && uv[1] <= 1.0 + 1e-6);
        }
    }

    // 3. oct_normals round-trip accuracy ("01" raw & quantized, "snorm" raw)
    let mut sp = make_sphere(0.5, 16, 10, 3);
    sp.compute_smooth_normals_attr("_OUTLINE_NORMAL").unwrap();
    for (range, quantize, tol) in [
        (OctNormalRange::ZeroOne, false, 1e-5),
        (OctNormalRange::ZeroOne, true, 3e-4),
        (OctNormalRange::Snorm, false, 1e-5),
    ] {
        let mut s = sp.clone();
        pack_oct_normals(&mut s, Some("_OUTLINE_NORMAL"), range).unwrap();
        let glb = write_glb_bytes_with_opts(&s, true, LengthUnit::M, quantize).unwrap();
        let gltf = parse_glb_json(&glb);
        let attrs = &gltf["meshes"][0]["primitives"][0]["attributes"];
        let uv2_idx = attrs["TEXCOORD_1"].as_u64().expect("missing TEXCOORD_1") as usize;
        let expected_ctype = if quantize { 5123 } else { 5126 };
        assert_eq!(
            gltf["accessors"][uv2_idx]["componentType"].as_u64(),
            Some(expected_ctype)
        );
        let uv2_data = read_accessor_f32_vec(&glb, &gltf, uv2_idx, 2);
        let nrm_idx = attrs["_OUTLINE_NORMAL"].as_u64().expect("missing _OUTLINE_NORMAL") as usize;
        if !quantize {
            let nrm_data = read_accessor_f32_vec(&glb, &gltf, nrm_idx, 3);
            for (uv, nrm) in uv2_data.iter().zip(nrm_data.iter()) {
                let dec = decode_oct_yup([uv[0], uv[1]], matches!(range, OctNormalRange::ZeroOne));
                let dot = dec[0] * nrm[0] as f64 + dec[1] * nrm[1] as f64 + dec[2] * nrm[2] as f64;
                assert!(dot > 1.0 - tol, "oct roundtrip dot={dot}");
            }
        } else {
            let orig_uv2: Vec<[f32; 2]> = s.faces.iter().flat_map(|f| f.uvs2.iter().copied()).collect();
            for row in &uv2_data {
                let dec = decode_oct_yup([row[0], row[1]], true);
                let ok = orig_uv2.iter().any(|&o| {
                    let od = decode_oct_yup(o, true);
                    let err = ((dec[0] - od[0]).powi(2)
                        + (dec[1] - od[1]).powi(2)
                        + (dec[2] - od[2]).powi(2))
                    .sqrt();
                    err < tol
                });
                assert!(ok, "quantized oct normal exceeded tol={tol}");
            }
        }
    }

    // 4. TEXCOORD_1 survival across transforms, mirror, join, merge, subdivide, subsurf, deform, decimate, boolean_op, --scene, --quantize
    let mut base = make_box(1.0, 1.0, 1.0, 10);
    project_uv(
        &mut base,
        ProjectUvMode::Box,
        "z",
        None,
        [0.0, 0.0, 1.0, 1.0],
        1,
        None,
    )
    .unwrap();
    base.translate(Vec3::new(0.1, 0.2, 0.3));
    base.rotate_deg(0.0, 0.0, 15.0);
    base.scale(Vec3::new(1.0, 1.1, 1.0));
    assert!(base.has_uvs2());
    let mir = mirror_mesh(&base, 'x', true, 11).unwrap();
    assert!(mir.has_uvs2(), "TEXCOORD_1 lost in mirror");
    let joined = PolyMesh::join_meshes(&[base.clone(), make_box(0.5, 0.5, 0.5, 12)]).unwrap();
    assert!(joined.has_uvs2(), "TEXCOORD_1 lost in join");
    let mut merged = base.clone();
    merged.append_mesh(&base);
    assert!(merged.has_uvs2(), "TEXCOORD_1 lost in merge/append");
    let sub_e = mmcad_core::nature::subdivide_max_edge(&base, 0.45, 13).unwrap();
    assert!(sub_e.has_uvs2(), "TEXCOORD_1 lost in subdivide");
    let sub_cc = subsurf_catmull_clark_creased(&base, 1, Some(35.0), 14);
    assert!(sub_cc.has_uvs2(), "TEXCOORD_1 lost in subsurf");
    let lat = deform_lattice_grid_ex(
        &base,
        2,
        2,
        2,
        &[Vec3::ZERO; 8],
        true,
        LatticeSubdiv::None,
        15,
    )
    .unwrap();
    assert!(lat.has_uvs2(), "TEXCOORD_1 lost in deform");
    let (dec, _) =
        decimate_mesh_with_opts(&sub_cc, 0.7, None, DecimateOptions::default(), 16).unwrap();
    assert!(dec.has_uvs2(), "TEXCOORD_1 lost in decimate");
    let cut = boolean_op(
        &base,
        &make_cylinder(0.2, 2.0, 12, 17),
        BoolOp::Difference,
        None,
        18,
    )
    .unwrap();
    assert!(cut.has_uvs2(), "TEXCOORD_1 lost in boolean_op");
    let mut sc = Scene::new();
    sc.set_part("p", cut).unwrap();
    let sc_glb = sc.export_scene_glb_bytes(true).unwrap();
    let sc_gltf = parse_glb_json(&sc_glb);
    assert!(sc_gltf["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"].is_u64());

    // 5. material_slot deterministic BTreeMap ordering preserving PBR + alphaMode BLEND
    let mut sm = make_box(1.0, 1.0, 1.0, 20);
    sm.assign_material(
        Material {
            name: "glass_steel".into(),
            color: [0.8, 0.2, 0.1, 0.5],
            metallic: 0.8,
            roughness: 0.3,
            shader: None,
            extras: Vec::new(),
        },
        None,
    );
    let top_faces: Vec<usize> = (0..sm.faces.len())
        .filter(|&fi| sm.face_normal(fi).z > 0.5)
        .collect();
    sm.assign_material_slot("zebra_slot", None).unwrap();
    sm.assign_material_slot("alpha_slot", Some(&top_faces))
        .unwrap();
    let glb_slot = write_glb_bytes_with_opts(&sm, true, LengthUnit::M, false).unwrap();
    let gltf_slot = parse_glb_json(&glb_slot);
    let prims = gltf_slot["meshes"][0]["primitives"].as_array().unwrap();
    let mats = gltf_slot["materials"].as_array().unwrap();
    assert_eq!(prims.len(), 2);
    assert_eq!(mats.len(), 2);
    assert_eq!(mats[0]["name"].as_str(), Some("alpha_slot"));
    assert_eq!(mats[1]["name"].as_str(), Some("zebra_slot"));
    assert_eq!(mats[0]["alphaMode"].as_str(), Some("BLEND"));
    assert!(
        (mats[0]["pbrMetallicRoughness"]["metallicFactor"]
            .as_f64()
            .unwrap()
            - 0.8)
            .abs()
            < 1e-6
    );
    assert!(
        (mats[0]["pbrMetallicRoughness"]["roughnessFactor"]
            .as_f64()
            .unwrap()
            - 0.3)
            .abs()
            < 1e-6
    );
}

#[test]
fn test_transfer_normals_blend_attr_and_faces() {
    let proxy = make_sphere(1.0, 20, 12, 1);
    let mut target = make_box(0.8, 0.8, 0.8, 2);

    // 1. attr=None, blend=1.0 writes explicit shading normals matching sphere radial direction
    let mut t1 = target.clone();
    t1.transfer_normals_from(&proxy, 1.0, None, None).unwrap();
    assert!(t1.has_explicit_normals());
    for f in &t1.faces {
        for (ci, &vi) in f.verts.iter().enumerate() {
            let p = t1.verts[vi].normalized();
            let n = Vec3::new(
                f.normals[ci][0] as f64,
                f.normals[ci][1] as f64,
                f.normals[ci][2] as f64,
            );
            assert!(
                n.dot(p) > 0.98,
                "transferred normal {n:?} misaligned with sphere {p:?}"
            );
        }
    }

    // 2. attr=None, blend=0.5 mixes original flat normal and proxy normal
    let mut t_half = target.clone();
    t_half.transfer_normals_from(&proxy, 0.5, None, None).unwrap();
    for (fi, f) in t_half.faces.iter().enumerate() {
        let fn0 = target.face_normal(fi);
        for (ci, &vi) in f.verts.iter().enumerate() {
            let p = t_half.verts[vi].normalized();
            let n = Vec3::new(
                f.normals[ci][0] as f64,
                f.normals[ci][1] as f64,
                f.normals[ci][2] as f64,
            );
            assert!(
                n.dot(fn0) > 0.7 && n.dot(p) > 0.7,
                "blend=0.5 unexpected: {n:?}"
            );
        }
    }

    // 3. attr=Some("_VOLUME_NORMAL") with face mask updates only selected faces
    let sel = vec![0usize];
    target
        .transfer_normals_from(&proxy, 1.0, Some("_VOLUME_NORMAL"), Some(&sel))
        .unwrap();
    let attr = target
        .custom_attrs
        .get("_VOLUME_NORMAL")
        .expect("missing _VOLUME_NORMAL");
    assert_eq!(attr.kind, CustomAttrKind::Normal3);
    assert!(
        !target.has_explicit_normals(),
        "attr write must not clobber Face::normals"
    );
    for (ci, &vi) in target.faces[0].verts.iter().enumerate() {
        let p = target.verts[vi].normalized();
        let c = attr.corners[0][ci];
        let n = Vec3::new(c[0] as f64, c[1] as f64, c[2] as f64);
        assert!(n.dot(p) > 0.98);
    }
}

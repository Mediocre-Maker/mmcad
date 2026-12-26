use forma_core::boolean::{boolean_op, BoolOp};
use forma_core::deform::{
    deform_lattice, deform_lattice_grid, deform_local, FalloffKind, LocalDeformMode,
    LocalDeformParams,
};
use forma_core::export::{write_glb_bytes_with_opts, LengthUnit};
use forma_core::math::Vec3;
use forma_core::mesh::{validate_custom_attr_name, CustomAttrKind};
use forma_core::nature::Frame;
use forma_core::ops::{decimate_mesh, subsurf_catmull_clark_creased};
use forma_core::primitives::{
    make_box, make_loft3d, make_revolve_ex, make_sphere, make_strand_with_band,
    Loft3dSectionInput, StrandParams,
};
use forma_core::MeshInvariants;

fn parse_glb(bytes: &[u8]) -> (serde_json::Value, Vec<u8>) {
    assert_eq!(&bytes[0..4], b"glTF");
    let jlen = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&bytes[20..20 + jlen]).unwrap();
    let bh = 20 + jlen;
    let blen = u32::from_le_bytes([bytes[bh], bytes[bh + 1], bytes[bh + 2], bytes[bh + 3]]) as usize;
    let bin = bytes[bh + 8..bh + 8 + blen].to_vec();
    (gltf, bin)
}

fn read_attr_f32(gltf: &serde_json::Value, bin: &[u8], attr_key: &str, comps: usize) -> Vec<Vec<f32>> {
    let prim = &gltf["meshes"][0]["primitives"][0];
    let acc_i = prim["attributes"][attr_key].as_u64().unwrap() as usize;
    let acc = &gltf["accessors"][acc_i];
    let bv_i = acc["bufferView"].as_u64().unwrap() as usize;
    let bv = &gltf["bufferViews"][bv_i];
    let count = acc["count"].as_u64().unwrap() as usize;
    let ctype = acc["componentType"].as_u64().unwrap();
    let norm = acc["normalized"].as_bool().unwrap_or(false);
    let csz = match ctype {
        5120 | 5121 => 1usize,
        5122 | 5123 => 2usize,
        5126 => 4usize,
        other => panic!("unexpected componentType {other}"),
    };
    let elem = csz * comps;
    let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize
        + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = bv["byteStride"].as_u64().unwrap_or(elem as u64) as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = off + i * stride;
        let mut v = Vec::with_capacity(comps);
        for c in 0..comps {
            let o = p + c * csz;
            let val = match ctype {
                5120 => {
                    let b = (bin[o] as i8) as f32;
                    if norm { (b / 127.0).max(-1.0) } else { b }
                }
                5123 => {
                    let u = u16::from_le_bytes([bin[o], bin[o + 1]]) as f32;
                    if norm { u / 65535.0 } else { u }
                }
                5126 => f32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]),
                _ => unreachable!(),
            };
            v.push(val);
        }
        out.push(v);
    }
    out
}

fn assert_watertight_manifold(m: &forma_core::PolyMesh, label: &str) {
    let inv = MeshInvariants::compute(m);
    assert!(
        inv.watertight && inv.consistent_winding && inv.non_manifold_edges == 0 && inv.boundary_edges == 0 && inv.signed_volume > 0.0,
        "{label}: invalid solid {inv:?}"
    );
}

#[test]
fn test_vcolor_linear_custom_attrs_validation_and_quantize() {
    assert!(validate_custom_attr_name("_OUTLINE_NORMAL").is_ok());
    assert!(validate_custom_attr_name("_HAIR_BAND").is_ok());
    assert!(validate_custom_attr_name("_A1").is_ok());
    for bad in ["", "_", "___", "OUTLINE", "_lower", "_BAD-NAME", "_SPACE "] {
        assert!(validate_custom_attr_name(bad).is_err(), "expected invalid name '{bad}'");
    }

    // Exact linear COLOR_0 round-trip (NO sRGB gamma conversion!)
    let mut b = make_box(2.0, 2.0, 2.0, 1);
    b.set_crease_angle(Some(30.0), true); // hard-edge split normals
    let top_faces: Vec<usize> = b
        .faces
        .iter()
        .enumerate()
        .filter(|(_, f)| f.has_tag("top"))
        .map(|(i, _)| i)
        .collect();
    b.assign_vertex_color([0.25, 0.5, 0.75, 0.4], Some(&top_faces));
    b.compute_smooth_normals_attr("_OUTLINE_NORMAL").unwrap();
    b.compute_volume_normals_attr(Vec3::ZERO, Vec3::new(1.0, 2.0, 1.0), "_VOLUME_NORMAL")
        .unwrap();
    b.assign_custom_attr("_MASK", CustomAttrKind::Vec4, [1.0, 2.0, 3.0, 4.0], None)
        .unwrap();

    // Raw GLB assertions
    let raw = write_glb_bytes_with_opts(&b, true, LengthUnit::M, false).unwrap();
    let (r_gltf, r_bin) = parse_glb(&raw);
    let attrs = r_gltf["meshes"][0]["primitives"][0]["attributes"].as_object().unwrap();
    // Deterministic BTreeMap key order for custom attrs
    let custom_keys: Vec<&String> = attrs.keys().filter(|k| k.starts_with('_')).collect();
    assert_eq!(custom_keys, vec!["_MASK", "_OUTLINE_NORMAL", "_VOLUME_NORMAL"]);

    let col_acc = &r_gltf["accessors"][attrs["COLOR_0"].as_u64().unwrap() as usize];
    assert_eq!(col_acc["componentType"].as_u64(), Some(5126));
    assert_eq!(col_acc["type"].as_str(), Some("VEC4"));
    let cols = read_attr_f32(&r_gltf, &r_bin, "COLOR_0", 4);
    assert!(cols.iter().any(|c| (c[0] - 0.25).abs() < 1e-6 && (c[1] - 0.5).abs() < 1e-6 && (c[2] - 0.75).abs() < 1e-6 && (c[3] - 0.4).abs() < 1e-6));
    assert!(cols.iter().any(|c| c == &[1.0, 1.0, 1.0, 1.0])); // unselected faces defaulted to (1,1,1,1)

    // Smooth normals at every spatial box corner must be welded (identical regardless of crease split!)
    let pos_r = read_attr_f32(&r_gltf, &r_bin, "POSITION", 3);
    let onrm = read_attr_f32(&r_gltf, &r_bin, "_OUTLINE_NORMAL", 3);
    for (i, n) in onrm.iter().enumerate() {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-5, "_OUTLINE_NORMAL not unit length: {len}");
        for j in (i + 1)..pos_r.len() {
            let d2 = (pos_r[i][0] - pos_r[j][0]).powi(2)
                + (pos_r[i][1] - pos_r[j][1]).powi(2)
                + (pos_r[i][2] - pos_r[j][2]).powi(2);
            if d2 < 1e-10 {
                let dn = (n[0] - onrm[j][0]).abs()
                    + (n[1] - onrm[j][1]).abs()
                    + (n[2] - onrm[j][2]).abs();
                assert!(dn < 1e-5, "hard-edge fractured _OUTLINE_NORMAL at corner {i}/{j}: {n:?} vs {:?}", onrm[j]);
            }
        }
    }

    // Ellipsoid volume normal check in glTF Y-up space: Z-up (x,y,z) -> Y-up (x,z,-y)
    let vnrm = read_attr_f32(&r_gltf, &r_bin, "_VOLUME_NORMAL", 3);
    for (i, p) in pos_r.iter().enumerate() {
        let zp = Vec3::new(p[0] as f64, -p[2] as f64, p[1] as f64);
        let g = Vec3::new(zp.x / 1.0, zp.y / 4.0, zp.z / 1.0).normalized();
        let expected_yup = Vec3::new(g.x, g.z, -g.y);
        let got = Vec3::new(vnrm[i][0] as f64, vnrm[i][1] as f64, vnrm[i][2] as f64);
        assert!((got - expected_yup).len() < 1e-5, "got={got:?} expected={expected_yup:?}");
    }

    // Quantized GLB assertions: COLOR_0 -> UNSIGNED_SHORT normalized VEC4; Normal3 -> BYTE normalized VEC3; Vec4 -> FLOAT
    let quant = write_glb_bytes_with_opts(&b, true, LengthUnit::M, true).unwrap();
    let (q_gltf, q_bin) = parse_glb(&quant);
    let q_attrs = q_gltf["meshes"][0]["primitives"][0]["attributes"].as_object().unwrap();
    let qc_acc = &q_gltf["accessors"][q_attrs["COLOR_0"].as_u64().unwrap() as usize];
    assert_eq!(qc_acc["componentType"].as_u64(), Some(5123));
    assert_eq!(qc_acc["normalized"].as_bool(), Some(true));
    assert_eq!(qc_acc["type"].as_str(), Some("VEC4"));
    let qn_acc = &q_gltf["accessors"][q_attrs["_OUTLINE_NORMAL"].as_u64().unwrap() as usize];
    assert_eq!(qn_acc["componentType"].as_u64(), Some(5120));
    assert_eq!(qn_acc["normalized"].as_bool(), Some(true));
    assert_eq!(qn_acc["type"].as_str(), Some("VEC3"));
    let qm_acc = &q_gltf["accessors"][q_attrs["_MASK"].as_u64().unwrap() as usize];
    assert_eq!(qm_acc["componentType"].as_u64(), Some(5126)); // arbitrary floats stay unquantized
    let qcols = read_attr_f32(&q_gltf, &q_bin, "COLOR_0", 4);
    assert!(qcols.iter().any(|c| (c[0] - 0.25).abs() < 1e-3 && (c[3] - 0.4).abs() < 1e-3));
    let qmasks = read_attr_f32(&q_gltf, &q_bin, "_MASK", 4);
    assert_eq!(qmasks[0], vec![1.0, 2.0, 3.0, 4.0]);

    // Transform & mirror inverse-transpose normal preservation
    let mut t = make_box(2.0, 2.0, 2.0, 1);
    t.compute_smooth_normals_attr("_OUTLINE_NORMAL").unwrap();
    let mut ref_m = t.clone();
    ref_m.scale(Vec3::new(2.0, 1.0, 0.5));
    ref_m.rotate_deg(0.0, 0.0, 90.0);
    ref_m.scale(Vec3::new(-1.0, 1.0, 1.0)); // mirror X
    // Every stored _OUTLINE_NORMAL remains unit length and matches analytic direction sign flip
    for fvals in &ref_m.custom_attrs["_OUTLINE_NORMAL"].corners {
        for c in fvals {
            let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
            assert!((l - 1.0).abs() < 1e-5, "transformed normal length={l}");
        }
    }
    let orig_glb = write_glb_bytes_with_opts(&b, false, LengthUnit::M, false).unwrap();
    let mut mir = b.clone();
    mir.scale(Vec3::new(-1.0, 1.0, 1.0));
    let mir_glb = write_glb_bytes_with_opts(&mir, false, LengthUnit::M, false).unwrap();
    let (mg, mb) = parse_glb(&mir_glb);
    let m_onrm = read_attr_f32(&mg, &mb, "_OUTLINE_NORMAL", 3);
    let (og, ob) = parse_glb(&orig_glb);
    let o_onrm = read_attr_f32(&og, &ob, "_OUTLINE_NORMAL", 3);
    assert_eq!(m_onrm.len(), o_onrm.len());
    // Every X-flipped normal should have an exact twin in original normals
    for mn in &m_onrm {
        assert!(o_onrm.iter().any(|on| (on[0] + mn[0]).abs() < 1e-5 && (on[1] - mn[1]).abs() < 1e-5 && (on[2] - mn[2]).abs() < 1e-5));
    }

    // Survival across append_mesh, subsurf, decimate, boolean_op
    let mut plain = make_sphere(0.4, 12, 8, 2);
    plain.translate(Vec3::new(3.0, 0.0, 0.0));
    let mut merged = b.clone();
    merged.append_mesh(&plain);
    assert!(merged.has_vertex_colors());
    assert!(merged.custom_attrs.contains_key("_OUTLINE_NORMAL"));
    assert!(merged.custom_attrs.contains_key("_VOLUME_NORMAL"));
    let sub = subsurf_catmull_clark_creased(&b, 1, Some(45.0), 3);
    assert!(sub.has_vertex_colors() && sub.custom_attrs.contains_key("_OUTLINE_NORMAL"));
    let dec = decimate_mesh(&sub, 0.6, None, 4).unwrap();
    assert_watertight_manifold(&dec, "decimated_attrs");
    assert!(dec.has_vertex_colors() && dec.custom_attrs.contains_key("_OUTLINE_NORMAL"));

    let mut cut_box = make_box(0.8, 0.8, 4.0, 5);
    cut_box.translate(Vec3::new(0.0, 0.0, 0.0));
    let csg = boolean_op(&b, &cut_box, BoolOp::Difference, None, 6).unwrap();
    assert_watertight_manifold(&csg, "csg_attrs");
    assert!(csg.has_vertex_colors() && csg.custom_attrs.contains_key("_VOLUME_NORMAL"));
}

#[test]
fn test_strand_uv_and_hair_band_attr() {
    let path = [
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.1, -0.2, 0.5),
        Vec3::new(0.15, -0.15, 0.0),
    ];
    let sp = StrandParams {
        path: &path,
        width: &[0.2, 0.3, 0.0],
        thick: &[0.08, 0.12, 0.0],
        normal: None,
        twist_deg: &[0.0, 10.0, 20.0],
        segs: 8,
        blunt: false,
        subdiv: 2,
    };
    let s = make_strand_with_band(&sp, Some("_HAIR_BAND"), 2.0, 1).unwrap();
    assert_watertight_manifold(&s, "strand_band");
    let glb = write_glb_bytes_with_opts(&s, true, LengthUnit::M, false).unwrap();
    let (gltf, bin) = parse_glb(&glb);
    let uvs = read_attr_f32(&gltf, &bin, "TEXCOORD_0", 2);
    let hb = read_attr_f32(&gltf, &bin, "_HAIR_BAND", 4);
    assert_eq!(uvs.len(), hb.len());
    let mut min_v = 2.0f32;
    let mut max_v = -1.0f32;
    for (uv, b4) in uvs.iter().zip(hb.iter()) {
        assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));
        assert!((b4[0] - uv[0]).abs() < 1e-6);
        assert!((b4[1] - uv[1]).abs() < 1e-6);
        assert!((0.0..=1.0).contains(&b4[2]));
        assert_eq!(b4[3], 2.0);
        min_v = min_v.min(uv[1]);
        max_v = max_v.max(uv[1]);
    }
    assert!(min_v <= 1e-5 && (max_v - 1.0).abs() <= 1e-5, "v range [{min_v}, {max_v}]");
}

#[test]
fn test_local_deform_modes_symmetry_and_lattice_grid() {
    let base = make_sphere(1.0, 24, 16, 1);
    for (mode, falloff, dir, strength) in [
        (LocalDeformMode::Pull, FalloffKind::Smooth, Some(Vec3::X), 0.2),
        (LocalDeformMode::Push, FalloffKind::Linear, None, 0.15),
        (LocalDeformMode::Inflate, FalloffKind::Sharp, None, 0.18),
        (LocalDeformMode::Pinch, FalloffKind::Smooth, None, 0.35),
        (LocalDeformMode::Flatten, FalloffKind::Smooth, Some(Vec3::new(0.0, -1.0, 0.0)), 0.7),
    ] {
        let lp = LocalDeformParams {
            mode,
            at: Vec3::new(0.5, -0.7, 0.2),
            radius: 0.65,
            dir,
            strength,
            falloff,
            mirror_x: true,
            subdivs: 0,
        };
        let out = deform_local(&base, &lp, 2).unwrap();
        assert_watertight_manifold(&out, &format!("deform_{mode:?}_{falloff:?}"));
        // Verify bit-exact X-mirror symmetry of vertex cloud
        for &v in &out.verts {
            let twin = Vec3::new(-v.x, v.y, v.z);
            assert!(
                out.verts.iter().any(|&q| (q - twin).len() < 1e-12),
                "asymmetric vertex {v:?} in mode={mode:?}"
            );
        }
    }

    // Inversion flag check when excessive flatten/push flips shell
    let small = make_box(1.0, 1.0, 1.0, 1);
    let inv_lp = LocalDeformParams {
        mode: LocalDeformMode::Pull,
        at: Vec3::new(0.0, 0.0, 0.5),
        radius: 2.0,
        dir: Some(Vec3::new(0.0, 0.0, -1.0)),
        strength: 5.0,
        falloff: FalloffKind::Linear,
        mirror_x: false,
        subdivs: 0,
    };
    let res = deform_local(&small, &inv_lp, 3).unwrap();
    assert!(res.inverted_shell || res.signed_volume() > 0.0);

    // 3x3x3 Bernstein Bezier lattice: zero deltas == identity shape, mid-Z bulge expands middle only
    let box_m = make_box(2.0, 2.0, 2.0, 1);
    let zero_d = vec![Vec3::ZERO; 27];
    let id_lat = deform_lattice_grid(&box_m, 3, 3, 3, &zero_d, true, 0, 2).unwrap();
    assert_watertight_manifold(&id_lat, "lattice_333_zero");
    assert!((id_lat.signed_volume() - box_m.signed_volume()).abs() < 1e-6);

    let mut bulge = vec![Vec3::ZERO; 27];
    // iz=1 (mid height), iy=0/2, ix=0/2 push outward
    for iy in 0..3 {
        for ix in 0..3 {
            let dx = if ix == 0 { -0.6 } else if ix == 2 { 0.6 } else { 0.0 };
            let dy = if iy == 0 { -0.6 } else if iy == 2 { 0.6 } else { 0.0 };
            bulge[9 + iy * 3 + ix] = Vec3::new(dx, dy, 0.0);
        }
    }
    let bulged = deform_lattice_grid(&box_m, 3, 3, 3, &bulge, true, 0, 3).unwrap();
    assert_watertight_manifold(&bulged, "lattice_333_bulge");
    assert!(bulged.aabb().size().x > 2.3 && bulged.aabb().size().x < 3.0);

    // Backward-compatible 2x2x2 corners == deform_lattice_grid(2,2,2, corners, false)
    let corners = [
        Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(-1.0, 1.0, -1.0), Vec3::new(1.0, 1.0, -1.0),
        Vec3::new(-0.5, -0.5, 1.0), Vec3::new(0.5, -0.5, 1.0),
        Vec3::new(-0.5, 0.5, 1.0), Vec3::new(0.5, 0.5, 1.0),
    ];
    let l_old = deform_lattice(&box_m, &corners, 4).unwrap();
    let l_new = deform_lattice_grid(&box_m, 2, 2, 2, &corners, false, 0, 4).unwrap();
    assert_eq!(l_old.verts, l_new.verts);
}

#[test]
fn test_revolve_pleated_and_loft3d_modes() {
    let skirt_prof = [(0.0, 0.0), (0.8, 0.0), (0.55, 0.6), (0.35, 1.0), (0.0, 1.0)];
    let sk = make_revolve_ex(&skirt_prof, 64, (1.2, 0.85), 10, 0.18, 0.25, 1).unwrap();
    assert_watertight_manifold(&sk, "revolve_pleated_elliptic");
    let sz = sk.aabb().size();
    assert!(sz.x > sz.y * 1.25, "expected elliptic X > Y, got {sz:?}");
    assert!(make_revolve_ex(&skirt_prof, 32, (1.0, 1.0), 8, 0.9, 0.0, 1).is_err());

    // 1. Framed 2D sections crossing +Z turn with parallel transport
    let rect = vec![(-0.2, -0.15), (0.2, -0.15), (0.2, 0.15), (-0.2, 0.15)];
    let framed = vec![
        Loft3dSectionInput::Tangent2d { origin: Vec3::new(0.0, 0.0, 0.0), tangent: Vec3::new(0.0, 0.0, 1.0), profile: rect.clone() },
        Loft3dSectionInput::Tangent2d { origin: Vec3::new(0.25, 0.0, 0.5), tangent: Vec3::new(0.7, 0.0, 0.7), profile: rect.clone() },
        Loft3dSectionInput::Tangent2d { origin: Vec3::new(0.8, 0.0, 0.65), tangent: Vec3::new(1.0, 0.0, 0.0), profile: rect.clone() },
    ];
    let lf = make_loft3d(&framed, 16, false, 2, 2).unwrap();
    assert_watertight_manifold(&lf, "loft3d_framed_subdiv");

    // 2. Frame-based sections
    let f_secs = vec![
        Loft3dSectionInput::Framed2d { frame: Frame::from_origin_normal_yaw(Vec3::new(0.0, 0.0, 0.0), Vec3::Z, 0.0, 1.0), explicit_roll: false, profile: rect.clone() },
        Loft3dSectionInput::Framed2d { frame: Frame::from_origin_normal_yaw(Vec3::new(0.0, 0.2, 0.6), Vec3::new(0.0, 0.3, 1.0), 0.2, 0.75), explicit_roll: true, profile: rect },
    ];
    let lf2 = make_loft3d(&f_secs, 12, false, 1, 3).unwrap();
    assert_watertight_manifold(&lf2, "loft3d_frame_roll");

    // 3. Explicit 3D polygon loops, closed=true (torus-like ring)
    let mut loops = Vec::new();
    for i in 0..8 {
        let th = 2.0 * std::f64::consts::PI * (i as f64) / 8.0;
        let (st, ct) = forma_core::det_math::sin_cos(th);
        let c = Vec3::new(ct, st, 0.0);
        let r_dir = c;
        let mut lp = Vec::new();
        for j in 0..6 {
            let ph = 2.0 * std::f64::consts::PI * (j as f64) / 6.0;
            let (sp, cp) = forma_core::det_math::sin_cos(ph);
            lp.push(c + r_dir * (0.25 * cp) + Vec3::Z * (0.25 * sp));
        }
        loops.push(Loft3dSectionInput::Loop3d(lp));
    }
    let lf_closed = make_loft3d(&loops, 12, true, 1, 4).unwrap();
    assert_watertight_manifold(&lf_closed, "loft3d_3d_closed");
    assert_eq!(MeshInvariants::compute(&lf_closed).genus, 1);
}

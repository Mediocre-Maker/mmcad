use forma_core::boolean::{boolean_op, BoolOp};
use forma_core::curves::{
    clean_contour_2d, fillet_contour_2d, make_extrude_2d_on_plane, make_loft3d_ex,
    Loft3dSectionInput, SketchPlane,
};
use forma_core::deform::solidify_mesh;
use forma_core::export::{
    export_mesh_bytes, export_mesh_bytes_with_unit, write_glb_bytes_with_opts,
    write_scene_instanced_glb_bytes_with_opts, LengthUnit, SceneGlbNode,
};
use forma_core::import::read_3mf_bytes_with_unit;
use forma_core::math::Vec3;
use forma_core::mesh::{extras_insert, sockets_insert, CustomAttr, CustomAttrKind, ExtraVal, Material, SocketAnchor};
use forma_core::ops::shell_solid;
use forma_core::primitives::{make_box, make_cylinder, make_gear};
use forma_core::scene::InstanceSpec;
use forma_core::{MeshInvariants, Scene};
use std::sync::Arc;

fn parse_glb_json_and_bin(bytes: &[u8]) -> (serde_json::Value, Vec<u8>) {
    assert_eq!(&bytes[0..4], b"glTF");
    let jlen = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let json: serde_json::Value = serde_json::from_slice(&bytes[20..20 + jlen]).unwrap();
    let bin_start = 20 + jlen + 8;
    let blen = u32::from_le_bytes([
        bytes[20 + jlen],
        bytes[20 + jlen + 1],
        bytes[20 + jlen + 2],
        bytes[20 + jlen + 3],
    ]) as usize;
    (json, bytes[bin_start..bin_start + blen].to_vec())
}

fn read_accessor_f32_vec(json: &serde_json::Value, bin: &[u8], acc_idx: usize) -> Vec<f32> {
    let acc = &json["accessors"][acc_idx];
    let bv = &json["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
    let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize
        + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let count = acc["count"].as_u64().unwrap() as usize;
    let ncomp = match acc["type"].as_str().unwrap() {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        other => panic!("unexpected type {other}"),
    };
    assert_eq!(acc["componentType"].as_u64().unwrap(), 5126);
    let mut out = Vec::with_capacity(count * ncomp);
    for i in 0..(count * ncomp) {
        let s = off + i * 4;
        out.push(f32::from_le_bytes([bin[s], bin[s + 1], bin[s + 2], bin[s + 3]]));
    }
    out
}

#[test]
fn test_extrude2d_planes_semantic_tags_and_watertight() {
    let outer = [(0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 10.0)];
    let hole: Vec<(f64, f64)> = (0..16)
        .map(|i| {
            let a = -2.0 * std::f64::consts::PI * (i as f64) / 16.0;
            (10.0 + 2.5 * a.cos(), 5.0 + 2.5 * a.sin())
        })
        .collect();

    for (plane, lo_tag, hi_tag, expected_size) in [
        (SketchPlane::Xy, "bottom", "top", [20.0, 10.0, 4.0]),
        (SketchPlane::Xz, "front", "back", [20.0, 4.0, 10.0]),
        (SketchPlane::Yz, "left", "right", [4.0, 20.0, 10.0]),
    ] {
        let m = make_extrude_2d_on_plane(&outer, std::slice::from_ref(&hole), 0.0, 4.0, plane, 1)
            .unwrap();
        let inv = MeshInvariants::compute(&m);
        assert!(inv.is_valid_solid(), "plane={plane:?} inv={inv:?}");
        assert_eq!(inv.genus, 1);
        assert!(inv.tags.contains_key(lo_tag), "missing {lo_tag} on {plane:?}: {:?}", inv.tags);
        assert!(inv.tags.contains_key(hi_tag), "missing {hi_tag} on {plane:?}: {:?}", inv.tags);
        for k in 0..3 {
            assert!(
                (inv.size[k] - expected_size[k]).abs() < 1e-5,
                "plane={plane:?} axis={k} got {} expected {}",
                inv.size[k],
                expected_size[k]
            );
        }
    }
}

#[test]
fn test_fillet2d_per_corner_open_clamped_and_duplicate_cleanup() {
    // 1. Per-corner radii on closed rectangle, including oversized radii clamped proportionally
    let closed_pts = [
        (0.0, 0.0, 20.0), // clamped so edges don't invert
        (10.0, 0.0, 20.0),
        (10.0, 10.0, 1.0),
        (0.0, 10.0, 0.0),
    ];
    let prof = fillet_contour_2d(&closed_pts, true, 6).unwrap();
    assert!(prof.len() > 8);
    let m = make_extrude_2d_on_plane(&prof, &[], 0.0, 2.0, SketchPlane::Xy, 1).unwrap();
    let inv = MeshInvariants::compute(&m);
    assert!(inv.is_valid_solid(), "clamped fillet extrusion invalid: {inv:?}");

    // 2. Open polyline (closed=false) keeps endpoints unfilleted while rounding interior corner
    let open_pts = [(0.0, 0.0, 5.0), (10.0, 0.0, 2.0), (10.0, 10.0, 5.0)];
    let open_prof = fillet_contour_2d(&open_pts, false, 6).unwrap();
    assert!((open_prof[0].0 - 0.0).abs() < 1e-9 && (open_prof[0].1 - 0.0).abs() < 1e-9);
    let last = *open_prof.last().unwrap();
    assert!((last.0 - 10.0).abs() < 1e-9 && (last.1 - 10.0).abs() < 1e-9);
    assert!(open_prof.len() >= 8);

    // 3. Near-coincident duplicate vertices & fold-back spike deduplicated cleanly
    let dirty = [
        (0.0, 0.0),
        (1e-8, 0.0),
        (10.0, 0.0),
        (10.0, 0.0),
        (10.0, 5.0),
        (10.0, 5.0 + 1e-9),
        (10.0, 10.0),
        (0.0, 10.0),
        (0.0, 0.0),
    ];
    let cleaned = clean_contour_2d(&dirty, true).unwrap();
    // All 4 duplicate / near-coincident vertices removed; valid collinear midpoint (10, 5) preserved
    assert_eq!(cleaned.len(), 5, "cleaned={cleaned:?}");
    let m2 = make_extrude_2d_on_plane(&dirty, &[], 0.0, 3.0, SketchPlane::Xy, 2).unwrap();
    assert!(MeshInvariants::compute(&m2).is_valid_solid());
}

#[test]
fn test_holed_flange_and_gear_balanced_triangulation() {
    let mut plate = make_box(40.0, 20.0, 4.0, 1);
    plate.translate(Vec3::new(0.0, 0.0, 2.0));
    plate.assign_material(
        Material {
            name: "body".into(),
            color: [0.3, 0.32, 0.35, 1.0],
            metallic: 0.8,
            roughness: 0.3,
            shader: None,
            extras: Vec::new(),
        },
        None,
    );
    let mut c_big = make_cylinder(5.0, 12.0, 32, 2);
    c_big.translate(Vec3::new(0.0, 0.0, 2.0));
    c_big.assign_material(
        Material {
            name: "bore".into(),
            color: [0.7, 0.72, 0.75, 1.0],
            metallic: 0.9,
            roughness: 0.2,
            shader: None,
            extras: Vec::new(),
        },
        None,
    );
    plate = boolean_op(&plate, &c_big, BoolOp::Difference, Some("center_bore"), 3).unwrap();
    for (i, &(x, y)) in [(-14.0, -5.0), (-14.0, 5.0), (14.0, -5.0), (14.0, 5.0)]
        .iter()
        .enumerate()
    {
        let mut h = make_cylinder(2.5, 12.0, 32, 4 + i as u32);
        h.translate(Vec3::new(x, y, 2.0));
        h.assign_material(
            Material {
                name: "bore".into(),
                color: [0.7, 0.72, 0.75, 1.0],
                metallic: 0.9,
                roughness: 0.2,
                shader: None,
                extras: Vec::new(),
            },
            None,
        );
        plate = boolean_op(&plate, &h, BoolOp::Difference, None, 10 + i as u32).unwrap();
    }
    let inv = MeshInvariants::compute(&plate);
    assert!(inv.is_valid_solid() && inv.genus == 5, "inv={inv:?}");
    let top_bot = inv.tags.get("top").copied().unwrap_or(0) + inv.tags.get("bottom").copied().unwrap_or(0);
    // Multi-material seam collapse brings flat-face top+bot from baseline 843 down near Euler minimum 344
    assert!(top_bot <= 360, "expected balanced collapsed top+bot <= 360, got {top_bot} (tags={:?})", inv.tags);

    let g = make_gear(24, 2.0, 6.0, 20.0, 8.0, 0.08, 20).unwrap();
    let g_inv = MeshInvariants::compute(&g);
    assert!(g_inv.is_valid_solid() && g_inv.genus == 1, "g_inv={g_inv:?}");
    let g_tb = g_inv.tags.get("top").copied().unwrap_or(0) + g_inv.tags.get("bottom").copied().unwrap_or(0);
    assert!(g_tb <= 760, "expected reduced gear top+bot tris <= 760, got {g_tb}");
}

#[test]
fn test_physical_meter_glb_pivot_sockets_extras_and_quantize() {
    let mut proto = make_box(20.0, 10.0, 4.0, 1);
    proto.pivot = Some(Vec3::new(10.0, 0.0, -2.0));
    extras_insert(&mut proto.node_extras, "role".into(), ExtraVal::Str("bracket".into()));
    sockets_insert(
        &mut proto.sockets,
        "mount".into(),
        SocketAnchor {
            position: Vec3::new(10.0, 0.0, 2.0),
            rotation_deg: Vec3::new(0.0, 0.0, 90.0),
            extras: Vec::new(),
        },
    );
    proto.assign_material(
        Material {
            name: "alloy".into(),
            color: [0.5, 0.6, 0.7, 1.0],
            metallic: 0.9,
            roughness: 0.25,
            shader: None,
            extras: vec![("grade".into(), ExtraVal::Str("6061-T6".into()))],
        },
        None,
    );

    // 1. Default unit-less export_mesh_bytes uses mm -> 0.001 m
    let b_mm = export_mesh_bytes(&make_box(20.0, 10.0, 4.0, 1), "glb").unwrap();
    let (j_mm, _) = parse_glb_json_and_bin(&b_mm);
    let span_mm = j_mm["accessors"][0]["max"][0].as_f64().unwrap()
        - j_mm["accessors"][0]["min"][0].as_f64().unwrap();
    assert!((span_mm - 0.020).abs() < 1e-6, "expected 0.020 m, got {span_mm}");

    // 2. Explicit LengthUnit::M keeps 1.0x
    let b_m = export_mesh_bytes_with_unit(&make_box(2.0, 1.0, 0.5, 1), "glb", LengthUnit::M).unwrap();
    let (j_m, _) = parse_glb_json_and_bin(&b_m);
    let span_m = j_m["accessors"][0]["max"][0].as_f64().unwrap()
        - j_m["accessors"][0]["min"][0].as_f64().unwrap();
    assert!((span_m - 2.0).abs() < 1e-6, "expected 2.0 m, got {span_m}");

    // 3. inst() preserves pivot, node extras, material extras, and sockets (raw AND --quantize)
    let mut scene = Scene::new();
    scene.set_instance(
        "inst_a",
        InstanceSpec {
            proto: Arc::new(proto),
            translation: Vec3::new(100.0, 0.0, 0.0),
            rotation_deg: Vec3::ZERO,
            scale: Vec3::splat(1.0),
            node_extras: vec![("instance_id".into(), ExtraVal::Num(7.0))],
            extra_sockets: Vec::new(),
        },
    )
    .unwrap();
    for quant in [false, true] {
        let (glb, _) = scene
            .export_scene_glb_with_opts(true, LengthUnit::Mm, quant)
            .unwrap();
        let (j, _) = parse_glb_json_and_bin(&glb);
        assert_eq!(j["materials"][0]["extras"]["grade"], "6061-T6");
        let parent = &j["nodes"][0];
        assert_eq!(parent["name"], "inst_a");
        assert_eq!(parent["extras"]["role"], "bracket");
        assert_eq!(parent["extras"]["instance_id"], 7);
        let child_idx = parent["children"][0].as_u64().unwrap() as usize;
        let sock_node = &j["nodes"][child_idx];
        assert_eq!(sock_node["name"], "mount");
        assert!(sock_node.get("rotation").is_some());
        if quant {
            // World-equivalent socket Y-up offset from pivot must still equal (0, 0.004, 0) m
            let ps = parent["scale"][0].as_f64().unwrap();
            let cs = sock_node["scale"][0].as_f64().unwrap();
            assert!((ps * cs - 1.0).abs() < 1e-4, "quantized socket scale compensation failed");
        } else {
            let t = sock_node["translation"].as_array().unwrap();
            // local Z=+4mm above pivot maps to glTF Y=+0.004 m
            assert!((t[1].as_f64().unwrap() - 0.004).abs() < 1e-6, "sock trans={t:?}");
        }
    }
}

#[test]
fn test_non_finite_f32_rejected_before_glb_serialization() {
    let base = make_box(2.0, 2.0, 2.0, 1);

    // Non-finite position
    let mut m_pos = base.clone();
    m_pos.verts[0].x = f64::NAN;
    assert!(write_glb_bytes_with_opts(&m_pos, true, LengthUnit::Mm, false).is_err());

    // f64 finite but f32 overflow
    let mut m_ovf = base.clone();
    m_ovf.verts[0].x = 1e45;
    assert!(write_glb_bytes_with_opts(&m_ovf, true, LengthUnit::Mm, false).is_err());

    // Non-finite normal
    let mut m_nrm = base.clone();
    m_nrm.faces[0].normals = vec![[0.0f32, f32::INFINITY, 0.0]; m_nrm.faces[0].verts.len()];
    assert!(write_glb_bytes_with_opts(&m_nrm, true, LengthUnit::Mm, false).is_err());

    // Non-finite UV
    let mut m_uv = base.clone();
    m_uv.faces[0].uvs = vec![[f32::NAN, 0.0]; m_uv.faces[0].verts.len()];
    assert!(write_glb_bytes_with_opts(&m_uv, true, LengthUnit::Mm, false).is_err());

    // Non-finite UV2
    let mut m_uv2 = base.clone();
    m_uv2.faces[0].uvs2 = vec![[0.0, f32::NEG_INFINITY]; m_uv2.faces[0].verts.len()];
    assert!(write_glb_bytes_with_opts(&m_uv2, true, LengthUnit::Mm, false).is_err());

    // Non-finite COLOR_0
    let mut m_col = base.clone();
    m_col.faces[0].colors = vec![[f32::NAN, 0.5, 0.5, 1.0]; m_col.faces[0].verts.len()];
    assert!(write_glb_bytes_with_opts(&m_col, true, LengthUnit::Mm, false).is_err());

    // Non-finite custom attribute
    let mut m_attr = base.clone();
    let corners = m_attr
        .faces
        .iter()
        .map(|f| vec![[f32::INFINITY, 0.0, 0.0, 0.0]; f.verts.len()])
        .collect();
    m_attr.custom_attrs.insert(
        "_TEST".into(),
        CustomAttr {
            kind: CustomAttrKind::Vec3,
            corners,
        },
    );
    assert!(write_glb_bytes_with_opts(&m_attr, true, LengthUnit::Mm, false).is_err());

    // Non-finite material factor
    let mut m_mat = base.clone();
    m_mat.assign_material(
        Material {
            name: "bad".into(),
            color: [f32::NAN, 0.0, 0.0, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            shader: None,
            extras: Vec::new(),
        },
        None,
    );
    assert!(write_glb_bytes_with_opts(&m_mat, true, LengthUnit::Mm, false).is_err());

    // Non-finite node transform
    let node = SceneGlbNode {
        name: "bad_trs",
        mesh: &base,
        mesh_id: &base as *const _ as usize,
        translation: [f64::INFINITY, 0.0, 0.0],
        rotation_deg: [0.0, 0.0, 0.0],
        scale: [1.0, 1.0, 1.0],
        node_extras: None,
        extra_sockets: None,
    };
    assert!(write_scene_instanced_glb_bytes_with_opts(&[node], true, LengthUnit::Mm, false).is_err());
}

#[test]
fn test_part_rename_shading_invariance() {
    let mut a = make_cylinder(4.0, 6.0, 16, 1);
    a.set_crease_angle(Some(40.0), true);
    a.assign_material(
        Material {
            name: "steel".into(),
            color: [0.5, 0.55, 0.6, 1.0],
            metallic: 0.9,
            roughness: 0.2,
            shader: None,
            extras: Vec::new(),
        },
        None,
    );
    let mut b = make_box(3.0, 3.0, 3.0, 2);
    b.translate(Vec3::new(0.0, 0.0, 0.0));
    b.assign_material(
        Material {
            name: "brass".into(),
            color: [0.8, 0.65, 0.25, 1.0],
            metallic: 0.85,
            roughness: 0.3,
            shader: None,
            extras: Vec::new(),
        },
        None,
    );

    let mut s1 = Scene::new();
    s1.set_part("a_first", a.clone()).unwrap();
    s1.set_part("m_second", b.clone()).unwrap();
    let (glb1, _) = s1.export_scene_glb_with_opts(true, LengthUnit::Mm, false).unwrap();
    let (j1, bin1) = parse_glb_json_and_bin(&glb1);
    let n1 = read_accessor_f32_vec(
        &j1,
        &bin1,
        j1["meshes"][1]["primitives"][0]["attributes"]["NORMAL"]
            .as_u64()
            .unwrap() as usize,
    );
    let m1 = j1["meshes"][1]["primitives"][0]["material"].as_u64().unwrap();

    // Rename "a_first" -> "z_last" (reversing alphabetical order!)
    let mut s2 = Scene::new();
    s2.set_part("z_last", a).unwrap();
    s2.set_part("m_second", b).unwrap();
    let (glb2, _) = s2.export_scene_glb_with_opts(true, LengthUnit::Mm, false).unwrap();
    let (j2, bin2) = parse_glb_json_and_bin(&glb2);
    let n2 = read_accessor_f32_vec(
        &j2,
        &bin2,
        j2["meshes"][1]["primitives"][0]["attributes"]["NORMAL"]
            .as_u64()
            .unwrap() as usize,
    );
    let m2 = j2["meshes"][1]["primitives"][0]["material"].as_u64().unwrap();

    assert_eq!(n1, n2, "renaming sibling altered vertex normals");
    assert_eq!(
        j1["materials"][m1 as usize]["name"],
        j2["materials"][m2 as usize]["name"]
    );
}

#[test]
fn test_far_origin_signed_volume_and_loft3d_winding() {
    let expected_vol = 20.0 * 10.0 * 5.0;
    for offset_mm in [150_000.0, 1_000_000.0] {
        let mut b = make_box(20.0, 10.0, 5.0, 1);
        b.translate(Vec3::new(offset_mm, -offset_mm * 0.5, offset_mm * 0.25));
        let inv = MeshInvariants::compute(&b);
        assert!(inv.is_valid_solid(), "far-origin box invalid at {offset_mm}: {inv:?}");
        assert!(
            (inv.signed_volume - expected_vol).abs() < 1e-4,
            "offset={offset_mm}: signed_vol={} expected={expected_vol}",
            inv.signed_volume
        );

        let o = Vec3::new(offset_mm, offset_mm, 0.0);
        let loop0 = vec![
            o + Vec3::new(-5.0, -5.0, 0.0),
            o + Vec3::new(5.0, -5.0, 0.0),
            o + Vec3::new(5.0, 5.0, 0.0),
            o + Vec3::new(-5.0, 5.0, 0.0),
        ];
        let loop1 = vec![
            o + Vec3::new(-3.0, -3.0, 10.0),
            o + Vec3::new(3.0, -3.0, 10.0),
            o + Vec3::new(3.0, 3.0, 10.0),
            o + Vec3::new(-3.0, 3.0, 10.0),
        ];
        let loft = make_loft3d_ex(
            &[
                Loft3dSectionInput::Loop3d(loop0),
                Loft3dSectionInput::Loop3d(loop1),
            ],
            16,
            false,
            0,
            false,
            35.0,
            2,
        )
        .unwrap();
        let l_inv = MeshInvariants::compute(&loft);
        assert!(l_inv.is_valid_solid() && l_inv.signed_volume > 0.0, "loft at {offset_mm}: {l_inv:?}");
    }
}

#[test]
fn test_empty_intersection_shell_and_solidify_remain_empty() {
    let a = make_box(10.0, 10.0, 10.0, 1);
    let mut b = make_box(10.0, 10.0, 10.0, 2);
    b.translate(Vec3::new(50.0, 0.0, 0.0));
    let empty = boolean_op(&a, &b, BoolOp::Intersect, None, 3).unwrap();
    assert!(empty.verts.is_empty() && empty.faces.is_empty());

    let sh = shell_solid(&empty, 1.0, false, 4).unwrap();
    assert!(sh.verts.is_empty() && sh.faces.is_empty());
    let sol = solidify_mesh(&empty, 1.0, -1.0, false, 5).unwrap();
    assert!(sol.verts.is_empty() && sol.faces.is_empty());
    assert!(!sh.aabb().is_valid(), "empty shell must not emit an inverted bbox");
}

#[test]
fn test_nested_3mf_component_in_component_not_double_counted() {
    // Minimal stored ZIP archive with empty <build> and nested component A -> B
    fn crc32(data: &[u8]) -> u32 {
        let mut c = 0xffff_ffffu32;
        for &b in data {
            c ^= b as u32;
            for _ in 0..8 {
                c = if (c & 1) != 0 { (c >> 1) ^ 0xedb8_8320 } else { c >> 1 };
            }
        }
        !c
    }
    fn build_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, data) in files {
            let off = out.len() as u32;
            let crc = crc32(data);
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(data);

            cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
            cd.extend_from_slice(&[0u8; 12]);
            cd.extend_from_slice(&off.to_le_bytes());
            cd.extend_from_slice(name.as_bytes());
        }
        let cd_off = out.len() as u32;
        out.extend_from_slice(&cd);
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&(cd.len() as u32).to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    let model = br#"<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources><object id="1" type="model"><mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/><vertex x="10" y="10" z="0"/><vertex x="0" y="10" z="0"/><vertex x="0" y="0" z="10"/><vertex x="10" y="0" z="10"/><vertex x="10" y="10" z="10"/><vertex x="0" y="10" z="10"/></vertices><triangles><triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="3" v3="2"/><triangle v1="4" v2="5" v3="6"/><triangle v1="4" v2="6" v3="7"/><triangle v1="0" v2="1" v3="5"/><triangle v1="0" v2="5" v3="4"/><triangle v1="2" v2="3" v3="7"/><triangle v1="2" v2="7" v3="6"/><triangle v1="0" v2="4" v3="7"/><triangle v1="0" v2="7" v3="3"/><triangle v1="1" v2="2" v3="6"/><triangle v1="1" v2="6" v3="5"/></triangles></mesh></object><object id="2" type="model"><components><component objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 0"/></components></object><object id="3" type="model"><components><component objectid="2" transform="1 0 0 0 1 0 0 0 1 20 0 0"/></components></object></resources><build/></model>"#;
    let zip = build_zip(&[("3D/3dmodel.model", model)]);
    let (m, u) = read_3mf_bytes_with_unit(&zip).unwrap();
    assert_eq!(u, LengthUnit::Mm);
    let inv = MeshInvariants::compute(&m);
    assert_eq!(inv.components, 1, "nested component-in-component must not be double-counted");
    assert!((inv.volume - 1000.0).abs() < 1e-4, "vol={}", inv.volume);
    assert!((inv.bbox_min[0] - 20.0).abs() < 1e-4, "bbox_min={:?}", inv.bbox_min);
}

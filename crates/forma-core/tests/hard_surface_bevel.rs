use forma_core::bake::{
    apply_spatial_shader, bake_mesh_texture, compute_vertex_ridge_cavity, eval_spatial_shader_with_ridge,
    ShadeMode, SpatialShader,
};
use forma_core::det_math;
use forma_core::export::{write_glb_bytes_with_unit, LengthUnit};
use forma_core::math::Vec3;
use forma_core::ops::bevel_edges_with_angle;
use forma_core::primitives::{make_bevel_extrude_2d, make_box, BevelExtrudeMode, BevelExtrudeParams};
use forma_core::{EdgeSelector, Material, MeshInvariants, PolyMesh, RenderOpts, RenderView};
use std::collections::BTreeMap;

fn parse_glb(glb: &[u8]) -> (serde_json::Value, &[u8]) {
    assert_eq!(&glb[0..4], b"glTF");
    let jlen = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&glb[20..20 + jlen]).unwrap();
    let bin = &glb[20 + jlen + 8..];
    (gltf, bin)
}

fn read_vec3_acc(gltf: &serde_json::Value, bin: &[u8], acc_idx: usize) -> Vec<[f32; 3]> {
    let acc = &gltf["accessors"][acc_idx];
    let bv = &gltf["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
    let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize
        + acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let cnt = acc["count"].as_u64().unwrap() as usize;
    (0..cnt)
        .map(|i| {
            let p = off + i * 12;
            [
                f32::from_le_bytes(bin[p..p + 4].try_into().unwrap()),
                f32::from_le_bytes(bin[p + 4..p + 8].try_into().unwrap()),
                f32::from_le_bytes(bin[p + 8..p + 12].try_into().unwrap()),
            ]
        })
        .collect()
}

fn read_vec2_acc(gltf: &serde_json::Value, bin: &[u8], acc_idx: usize) -> Vec<[f32; 2]> {
    let acc = &gltf["accessors"][acc_idx];
    let bv = &gltf["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
    let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize
        + acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let cnt = acc["count"].as_u64().unwrap() as usize;
    (0..cnt)
        .map(|i| {
            let p = off + i * 8;
            [
                f32::from_le_bytes(bin[p..p + 4].try_into().unwrap()),
                f32::from_le_bytes(bin[p + 4..p + 8].try_into().unwrap()),
            ]
        })
        .collect()
}

fn read_idx_acc(gltf: &serde_json::Value, bin: &[u8], acc_idx: usize) -> Vec<usize> {
    let acc = &gltf["accessors"][acc_idx];
    let bv = &gltf["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
    let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize
        + acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let cnt = acc["count"].as_u64().unwrap() as usize;
    let ct = acc["componentType"].as_u64().unwrap();
    (0..cnt)
        .map(|i| {
            if ct == 5123 {
                u16::from_le_bytes(bin[off + i * 2..off + i * 2 + 2].try_into().unwrap()) as usize
            } else {
                u32::from_le_bytes(bin[off + i * 4..off + i * 4 + 4].try_into().unwrap()) as usize
            }
        })
        .collect()
}

#[test]
fn test_bevel_extrude_modes_watertight_and_slopes() {
    let spear = vec![(-0.12, 0.0), (0.12, 0.0), (0.16, 0.3), (0.0, 1.1)];
    let plate = vec![(-0.5, -0.3), (0.5, -0.3), (0.6, 0.0), (0.5, 0.3), (-0.5, 0.3), (-0.6, 0.0)];
    let crescent = vec![
        (0.10, -0.32), (0.35, -0.45), (0.68, -0.58), (0.80, -0.35),
        (0.75, 0.0), (0.80, 0.35), (0.68, 0.58), (0.35, 0.45), (0.10, 0.32),
    ];

    for (label, poly, mode, ang, z0, z1) in [
        ("diamond_spear", &spear, BevelExtrudeMode::Diamond, Some(36.0), -0.05, 0.05),
        ("hex_plate", &plate, BevelExtrudeMode::Hex, Some(38.0), -0.08, 0.08),
        ("wedge_crescent", &crescent, BevelExtrudeMode::Wedge, Some(35.0), -0.06, 0.06),
        ("chisel_crescent", &crescent, BevelExtrudeMode::Chisel, Some(40.0), 0.0, 0.12),
    ] {
        let params = BevelExtrudeParams {
            z0,
            z1,
            mode,
            angle_deg: ang,
            dir: (1.0, 0.0),
            spread_deg: 65.0,
            edge_thickness: 0.0,
        };
        let m = make_bevel_extrude_2d(poly, &params, 1).expect(label);
        let inv = MeshInvariants::compute(&m);
        assert!(inv.watertight, "{label} not watertight: {inv:?}");
        assert_eq!(inv.boundary_edges, 0, "{label} boundary_edges={}", inv.boundary_edges);
        assert_eq!(inv.non_manifold_edges, 0, "{label} non_manifold={}", inv.non_manifold_edges);
        assert_eq!(inv.degenerate_faces, 0, "{label} degenerate_faces={}", inv.degenerate_faces);
        assert!(inv.consistent_winding, "{label} inconsistent winding");
        assert!(inv.signed_volume > 0.0, "{label} signed_volume={}", inv.signed_volume);

        // Verify at least some bevel faces match the requested slope angle within 5 deg
        let target_rad = det_math::to_radians(ang.unwrap());
        let mut bevel_matches = 0usize;
        for (fi, f) in m.faces.iter().enumerate() {
            if f.tags.iter().any(|t| t == "bevel") {
                let nz = m.face_normal(fi).z.abs().clamp(0.0, 1.0);
                let slope_rad = det_math::acos(nz);
                if (slope_rad - target_rad).abs() < det_math::to_radians(6.0) {
                    bevel_matches += 1;
                }
            }
        }
        assert!(bevel_matches > 0, "{label}: expected bevel faces near {} deg", ang.unwrap());
    }
}

#[test]
fn test_chamfer_bevel_with_angle_and_crease_split_normals_in_glb() {
    let bx = make_box(1.2, 0.8, 0.4, 1);
    let mut beveled = bevel_edges_with_angle(&bx, &EdgeSelector::TopRim, 0.10, 1, Some(38.0), 2).unwrap();
    let inv = MeshInvariants::compute(&beveled);
    assert!(inv.watertight && inv.boundary_edges == 0 && inv.non_manifold_edges == 0);

    beveled.set_crease_angle(Some(28.0), true);
    let glb = write_glb_bytes_with_unit(&beveled, true, LengthUnit::M).unwrap();
    let (gltf, bin) = parse_glb(&glb);
    let prim = &gltf["meshes"][0]["primitives"][0];
    let pos = read_vec3_acc(&gltf, bin, prim["attributes"]["POSITION"].as_u64().unwrap() as usize);
    let nrm = read_vec3_acc(&gltf, bin, prim["attributes"]["NORMAL"].as_u64().unwrap() as usize);
    assert_eq!(pos.len(), nrm.len());

    // All exported normals are unit vectors, and ridge/rim positions have distinct split normals
    let mut pos_groups: BTreeMap<[u32; 3], Vec<[f32; 3]>> = BTreeMap::new();
    for (p, n) in pos.iter().zip(nrm.iter()) {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-4, "non-unit exported normal: {n:?} (len={len})");
        pos_groups
            .entry([p[0].to_bits(), p[1].to_bits(), p[2].to_bits()])
            .or_default()
            .push(*n);
    }
    let split_positions = pos_groups
        .values()
        .filter(|ns| {
            ns.len() > 1
                && ns.iter().any(|b| {
                    let dot = ns[0][0] * b[0] + ns[0][1] * b[1] + ns[0][2] * b[2];
                    dot < 0.90
                })
        })
        .count();
    assert!(
        split_positions >= 4,
        "expected split normals at identical chamfered rim positions, got {split_positions}"
    );
}

#[test]
fn test_multi_pbr_shared_baked_texture_atlas_and_zero_uv_overlap() {
    let spear_pts = vec![(-0.14, 0.0), (0.14, 0.0), (0.18, 0.35), (0.0, 0.95)];
    let mut blade = make_bevel_extrude_2d(
        &spear_pts,
        &BevelExtrudeParams {
            z0: -0.05,
            z1: 0.05,
            mode: BevelExtrudeMode::Diamond,
            angle_deg: Some(36.0),
            ..Default::default()
        },
        1,
    )
    .unwrap();
    blade.set_crease_angle(Some(30.0), true);
    let ridge_vals = compute_vertex_ridge_cavity(&blade);
    assert!(
        ridge_vals.iter().any(|&v| v > 0.15),
        "diamond ridge must yield positive dihedral convex-ridge weight"
    );
    let mut sh_steel = SpatialShader::new(ShadeMode::Steel, [0.27, 0.30, 0.35], [0.54, 0.58, 0.65], 3.6, 1.4, 33);
    sh_steel.edge_accent = 0.72;
    let c_flat = eval_spatial_shader_with_ridge(&sh_steel, Vec3::new(0.05, 0.2, 0.04), Vec3::Z, 0.0);
    let c_ridge = eval_spatial_shader_with_ridge(&sh_steel, Vec3::new(0.05, 0.2, 0.04), Vec3::Z, 0.8);
    assert!(
        c_ridge[0] > c_flat[0] && c_ridge[1] > c_flat[1] && c_ridge[2] > c_flat[2],
        "convex ridge weight must brighten bevel ridge highlights"
    );
    assert!(
        c_ridge[0] * 255.0 <= 235.0 && c_ridge[1] * 255.0 <= 235.0 && c_ridge[2] * 255.0 <= 235.0,
        "gunmetal steel ridge highlight must never exceed RGB 235: {c_ridge:?}"
    );
    let mut luma_sum = 0.0f64;
    for ix in 0..32 {
        let p = Vec3::new((ix as f64) * 0.04, (ix as f64) * 0.03, ((ix % 5) as f64) * 0.02);
        let c = eval_spatial_shader_with_ridge(&sh_steel, p, Vec3::Z, if ix % 4 == 0 { 0.35 } else { 0.0 });
        assert!(c[0] * 255.0 <= 235.0 && c[1] * 255.0 <= 235.0 && c[2] * 255.0 <= 235.0);
        luma_sum += (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) as f64 * 255.0;
    }
    let mean_luma = luma_sum / 32.0;
    assert!(
        (100.0..=170.0).contains(&mean_luma),
        "expected dark cool gunmetal steel luminance, got {mean_luma:.2}"
    );
    apply_spatial_shader(&mut blade, "steel_blade", sh_steel, 0.85, 0.22, None);

    let mut collar = make_box(0.32, 0.32, 0.20, 2);
    collar.translate(Vec3::new(0.0, -0.35, 0.0));
    collar.set_crease_angle(Some(35.0), true);
    let sh_bronze = SpatialShader::new(ShadeMode::Bronze, [0.68, 0.50, 0.23], [0.90, 0.72, 0.36], 2.5, 1.0, 9);
    apply_spatial_shader(&mut collar, "bronze_collar", sh_bronze, 0.82, 0.24, None);

    let mut haft = make_box(0.18, 0.18, 0.80, 3);
    haft.translate(Vec3::new(0.0, -1.0, 0.0));
    let sh_wood = SpatialShader::new(ShadeMode::Wood, [0.31, 0.18, 0.09], [0.50, 0.32, 0.17], 3.2, 1.1, 13);
    apply_spatial_shader(&mut haft, "hardwood_haft", sh_wood, 0.0, 0.72, None);

    let mut composite = PolyMesh::new();
    composite.append_mesh(&blade);
    composite.append_mesh(&collar);
    composite.append_mesh(&haft);

    let stats = bake_mesh_texture(&mut composite, 512).unwrap();
    assert_eq!(stats.tex_size, 512);
    assert_eq!(stats.overlapping_charts, 0);
    assert_eq!(stats.inverted_tris, 0);

    let glb = write_glb_bytes_with_unit(&composite, true, LengthUnit::M).unwrap();
    let (gltf, bin) = parse_glb(&glb);

    let mats = gltf["materials"].as_array().unwrap();
    assert_eq!(mats.len(), 3, "must preserve 3 PBR materials with baked texture");
    let prims = gltf["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(prims.len(), 3, "must emit 3 primitives for 3 materials");
    assert_eq!(gltf["textures"].as_array().unwrap().len(), 1, "must share single baked texture");
    assert_eq!(gltf["images"].as_array().unwrap().len(), 1);

    let mut seen_metallic = Vec::new();
    for m in mats {
        let pbr = &m["pbrMetallicRoughness"];
        let bcf: Vec<f64> = pbr["baseColorFactor"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(bcf, vec![1.0, 1.0, 1.0, 1.0]);
        assert_eq!(pbr["baseColorTexture"]["index"].as_u64(), Some(0));
        seen_metallic.push(pbr["metallicFactor"].as_f64().unwrap());
    }
    assert!(seen_metallic.iter().any(|&v| (v - 0.85).abs() < 1e-4));
    assert!(seen_metallic.iter().any(|&v| (v - 0.82).abs() < 1e-4));
    assert!(seen_metallic.iter().any(|&v| v.abs() < 1e-4));

    // Verify zero flipped/degenerate/OOB UVs across all primitives
    let uv0 = read_vec2_acc(&gltf, bin, prims[0]["attributes"]["TEXCOORD_0"].as_u64().unwrap() as usize);
    for uv in &uv0 {
        assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]), "OOB UV: {uv:?}");
    }
    for pr in prims {
        let idxs = read_idx_acc(&gltf, bin, pr["indices"].as_u64().unwrap() as usize);
        for t in idxs.chunks_exact(3) {
            let (a, b, c) = (uv0[t[0]], uv0[t[1]], uv0[t[2]]);
            let area2 = ((b[0] - a[0]) as f64) * ((c[1] - a[1]) as f64)
                - ((c[0] - a[0]) as f64) * ((b[1] - a[1]) as f64);
            assert!(area2 > 0.0, "non-positive UV triangle area2={area2}");
        }
    }

    // Also render close-up using RenderOpts to verify renderer runs cleanly with custom zoom/focus
    let png = forma_core::render::render_view_png_bytes_with_opts(
        &composite,
        256,
        RenderOpts {
            view: RenderView::Front,
            zoom: 2.5,
            focus: Some(Vec3::new(0.0, 0.2, 0.0)),
        },
    )
    .unwrap();
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn test_backward_compat_untextured_default_cad_glb() {
    let mut b = make_box(2.0, 2.0, 2.0, 1);
    b.materials.push(Material {
        name: "cad_mat".into(),
        color: [0.5, 0.6, 0.7, 1.0],
        metallic: 0.2,
        roughness: 0.4,
        shader: None,
        extras: Vec::new(),
    });
    let glb = write_glb_bytes_with_unit(&b, true, LengthUnit::Mm).unwrap();
    let (gltf, _bin) = parse_glb(&glb);
    assert_eq!(gltf["materials"].as_array().unwrap().len(), 1);
    assert!(gltf.get("textures").is_none());
    assert!(gltf.get("images").is_none());
}

#[test]
fn test_broad_axe_wing_50_percent_chord_dual_slope_diamond_ridge() {
    let wing_pts = vec![
        (0.15, -0.33),
        (0.36, -0.48),
        (0.56, -0.59),
        (0.76, -0.65),
        (0.84, -0.44),
        (0.79, -0.14),
        (0.76, 0.10),
        (0.81, 0.36),
        (0.86, 0.56),
        (0.64, 0.52),
        (0.42, 0.40),
        (0.24, 0.27),
        (0.15, 0.20),
    ];
    let mut wing = make_bevel_extrude_2d(
        &wing_pts,
        &BevelExtrudeParams {
            z0: -0.08,
            z1: 0.08,
            mode: BevelExtrudeMode::Diamond,
            angle_deg: Some(38.0),
            ..Default::default()
        },
        1,
    )
    .unwrap();
    wing.set_crease_angle(Some(28.0), true);
    let inv = MeshInvariants::compute(&wing);
    assert!(inv.watertight && inv.boundary_edges == 0 && inv.non_manifold_edges == 0);
    assert!(inv.signed_volume > 0.0);

    let mut inner_area = 0.0;
    let mut outer_area = 0.0;
    let mut flat_area = 0.0;
    let mut inner_slope_w = 0.0;
    let mut outer_slope_w = 0.0;
    for fi in 0..wing.faces.len() {
        let a = wing.face_area(fi);
        let n = wing.face_normal(fi);
        let slope = det_math::to_degrees(det_math::acos(n.z.abs().clamp(0.0, 1.0)));
        if slope < 2.0 {
            flat_area += a;
        } else if n.x < -0.1 {
            inner_area += a;
            inner_slope_w += slope * a;
        } else if n.x > 0.1 {
            outer_area += a;
            outer_slope_w += slope * a;
        }
    }
    let total = inner_area + outer_area + flat_area;
    assert_eq!(flat_area, 0.0, "diamond wing must have zero flat plateau");
    assert!(inner_area / total >= 0.35 && outer_area / total >= 0.35);
    let inner_mean = inner_slope_w / inner_area;
    let outer_mean = outer_slope_w / outer_area;
    assert!((35.0..=42.0).contains(&inner_mean), "inner_mean={inner_mean}");
    assert!((35.0..=42.0).contains(&outer_mean), "outer_mean={outer_mean}");

    let glb = write_glb_bytes_with_unit(&wing, true, LengthUnit::M).unwrap();
    let (gltf, bin) = parse_glb(&glb);
    let prim = &gltf["meshes"][0]["primitives"][0];
    let pos = read_vec3_acc(&gltf, bin, prim["attributes"]["POSITION"].as_u64().unwrap() as usize);
    let nrm = read_vec3_acc(&gltf, bin, prim["attributes"]["NORMAL"].as_u64().unwrap() as usize);
    let mut by_pos: BTreeMap<[u32; 3], Vec<[f32; 3]>> = BTreeMap::new();
    for (p, n) in pos.iter().zip(nrm.iter()) {
        by_pos
            .entry([p[0].to_bits(), p[1].to_bits(), p[2].to_bits()])
            .or_default()
            .push(*n);
    }
    let split_pts = by_pos
        .values()
        .filter(|ns| {
            ns.len() > 1
                && ns.iter().any(|b| ns[0][0] * b[0] + ns[0][1] * b[1] + ns[0][2] * b[2] < 0.80)
        })
        .count();
    assert!(split_pts >= 8, "expected split normals along diamond ridge, got {split_pts}");
}

use mmcad_core::boolean::BoolOp;
use mmcad_core::export::{
    write_3mf_bytes_with_unit, write_glb_bytes_with_unit, write_obj_bytes,
    write_scene_glb_bytes_with_unit, write_step_bytes_with_unit, write_stl_binary_bytes,
    LengthUnit,
};
use mmcad_core::import::{
    import_mesh_bytes_with_meta, read_3mf_bytes, read_3mf_bytes_with_unit,
};
use mmcad_core::math::Vec3;
use mmcad_core::primitives::{
    make_box, make_cone, make_cylinder, make_extrude_2d, make_gear, make_pipe, make_sphere,
};
use mmcad_core::ops::{bevel_edges, shell_solid};
use mmcad_core::selector::EdgeSelector;
use mmcad_core::{
    check_printability, parse_bed_mm, MeshInvariants, PolyMesh, PrintCheckConfig, Scene,
};
use std::sync::Arc;

fn extract_3mf_model_xml(zip_bytes: &[u8]) -> String {
    assert_eq!(&zip_bytes[0..4], b"PK\x03\x04", "3MF must start with ZIP local header");
    let mut off = 0usize;
    while off + 30 <= zip_bytes.len() && &zip_bytes[off..off + 4] == b"PK\x03\x04" {
        let comp_len = u32::from_le_bytes([
            zip_bytes[off + 18],
            zip_bytes[off + 19],
            zip_bytes[off + 20],
            zip_bytes[off + 21],
        ]) as usize;
        let fname_len = u16::from_le_bytes([zip_bytes[off + 26], zip_bytes[off + 27]]) as usize;
        let extra_len = u16::from_le_bytes([zip_bytes[off + 28], zip_bytes[off + 29]]) as usize;
        let name_start = off + 30;
        let name_end = name_start + fname_len;
        let data_start = name_end + extra_len;
        let data_end = data_start + comp_len;
        let name = std::str::from_utf8(&zip_bytes[name_start..name_end]).unwrap();
        if name == "3D/3dmodel.model" {
            return std::str::from_utf8(&zip_bytes[data_start..data_end]).unwrap().to_string();
        }
        off = data_end;
    }
    panic!("3D/3dmodel.model entry not found in 3MF archive");
}

fn parse_attr(tag: &str, attr: &str) -> f64 {
    let needle = format!(r#"{attr}=""#);
    let start = tag.find(&needle).unwrap() + needle.len();
    let end = start + tag[start..].find('"').unwrap();
    tag[start..end].parse::<f64>().unwrap()
}

fn bbox_from_3mf_xml(xml: &str) -> ([f64; 3], [f64; 3]) {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut rest = xml;
    while let Some(idx) = rest.find("<vertex ") {
        let sub = &rest[idx..];
        let end = sub.find("/>").unwrap();
        let tag = &sub[..end];
        let pts = [parse_attr(tag, "x"), parse_attr(tag, "y"), parse_attr(tag, "z")];
        for k in 0..3 {
            bmin[k] = bmin[k].min(pts[k]);
            bmax[k] = bmax[k].max(pts[k]);
        }
        rest = &sub[end + 2..];
    }
    (bmin, bmax)
}

fn bbox_from_step(step: &str) -> ([f64; 3], [f64; 3]) {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut count = 0usize;
    for line in step.lines() {
        if let Some(pos) = line.find("CARTESIAN_POINT('',(") {
            let start = pos + "CARTESIAN_POINT('',(".len();
            let end = start + line[start..].find("))").unwrap();
            let coords: Vec<f64> = line[start..end]
                .split(',')
                .map(|s| s.trim().parse::<f64>().unwrap())
                .collect();
            assert_eq!(coords.len(), 3);
            for k in 0..3 {
                bmin[k] = bmin[k].min(coords[k]);
                bmax[k] = bmax[k].max(coords[k]);
            }
            count += 1;
        }
    }
    assert!(count > 0, "STEP contained no CARTESIAN_POINT entries");
    (bmin, bmax)
}

fn parse_glb(bytes: &[u8]) -> (serde_json::Value, &[u8]) {
    assert_eq!(&bytes[0..4], b"glTF");
    let jlen = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    assert_eq!(&bytes[16..20], b"JSON");
    let json: serde_json::Value = serde_json::from_slice(&bytes[20..20 + jlen]).unwrap();
    let bin_off = 20 + jlen;
    let blen = u32::from_le_bytes([
        bytes[bin_off],
        bytes[bin_off + 1],
        bytes[bin_off + 2],
        bytes[bin_off + 3],
    ]) as usize;
    assert_eq!(&bytes[bin_off + 4..bin_off + 8], b"BIN\0");
    let bin = &bytes[bin_off + 8..bin_off + 8 + blen];
    (json, bin)
}

#[test]
fn test_scene_defaults_to_mm_and_unit_parsing() {
    let scene = Scene::new();
    assert_eq!(scene.unit, LengthUnit::Mm);
    assert_eq!(LengthUnit::parse("MM").unwrap(), LengthUnit::Mm);
    assert_eq!(LengthUnit::parse("millimeters").unwrap(), LengthUnit::Mm);
    assert_eq!(LengthUnit::parse("cm").unwrap(), LengthUnit::Cm);
    assert_eq!(LengthUnit::parse("Meter").unwrap(), LengthUnit::M);
    assert_eq!(LengthUnit::parse("inch").unwrap(), LengthUnit::In);
    assert_eq!(LengthUnit::parse("IN").unwrap(), LengthUnit::In);
    assert!(LengthUnit::parse("furlong").is_err());
    assert!(parse_bed_mm("256x256x256").is_ok());
    assert!(parse_bed_mm("0x256x256").is_err());
    assert!(parse_bed_mm("256x256").is_err());
}

#[test]
fn test_3mf_step_glb_unit_headers_and_physical_dimensions() {
    let cases = [
        (LengthUnit::Mm, "millimeter", "SI_UNIT(.MILLI.,.METRE.)", [20.0, 10.0, 5.0]),
        (LengthUnit::Cm, "centimeter", "SI_UNIT(.CENTI.,.METRE.)", [2.0, 1.0, 0.5]),
        (LengthUnit::M, "meter", "SI_UNIT($,.METRE.)", [0.02, 0.01, 0.005]),
        (LengthUnit::In, "inch", "CONVERSION_BASED_UNIT('INCH',#15)", [2.0, 1.0, 0.5]),
    ];

    for (unit, expected_3mf_unit, expected_step_unit, dims) in cases {
        let mesh = make_box(dims[0], dims[1], dims[2], 1);
        let expected_mm = [
            dims[0] * unit.to_mm(),
            dims[1] * unit.to_mm(),
            dims[2] * unit.to_mm(),
        ];

        // 1. 3MF export: matching <model unit="..."> and exact physical size
        let tmf = write_3mf_bytes_with_unit(&mesh, unit).unwrap();
        let xml = extract_3mf_model_xml(&tmf);
        assert!(
            xml.contains(&format!(r#"<model unit="{expected_3mf_unit}""#)),
            "3MF missing unit={expected_3mf_unit}: {xml}"
        );
        let (mn3, mx3) = bbox_from_3mf_xml(&xml);
        for k in 0..3 {
            let exported_size = mx3[k] - mn3[k];
            assert!(
                (exported_size - dims[k]).abs() < 1e-4,
                "3MF coord size mismatch for {unit} axis {k}: got {exported_size} expected {}",
                dims[k]
            );
            assert!(
                (exported_size * unit.to_mm() - expected_mm[k]).abs() < 1e-3,
                "3MF physical mm mismatch for {unit}"
            );
        }

        // 2. STEP export: matching ISO 10303-21 unit entities and coordinates
        let step_bytes = write_step_bytes_with_unit(&mesh, unit).unwrap();
        let step_txt = String::from_utf8(step_bytes).unwrap();
        assert!(step_txt.starts_with("ISO-10303-21;"));
        assert!(
            step_txt.contains(expected_step_unit),
            "STEP missing '{expected_step_unit}' for {unit}:\n{}",
            &step_txt[..step_txt.len().min(900)]
        );
        if unit == LengthUnit::In {
            assert!(step_txt.contains("LENGTH_MEASURE(25.4)"));
            assert!(step_txt.contains("SI_UNIT(.MILLI.,.METRE.)"));
        }
        let (mns, mxs) = bbox_from_step(&step_txt);
        for k in 0..3 {
            let exported_size = mxs[k] - mns[k];
            assert!(
                (exported_size - dims[k]).abs() < 1e-5,
                "STEP coord size mismatch for {unit} axis {k}: got {exported_size} expected {}",
                dims[k]
            );
        }

        // 3. GLB export: scaled strictly to glTF 2.0 meters (Y-up: X, Z, -Y) and unit-length normals
        let glb = write_glb_bytes_with_unit(&mesh, true, unit).unwrap();
        let (gltf, bin) = parse_glb(&glb);
        assert_eq!(gltf["asset"]["extras"]["mmcad_yup"].as_bool(), Some(true));
        assert_eq!(gltf["asset"]["extras"]["mmcad_source_unit"].as_str(), Some(unit.as_str()));

        let acc0_min = gltf["accessors"][0]["min"].as_array().unwrap();
        let acc0_max = gltf["accessors"][0]["max"].as_array().unwrap();
        let glb_size = [
            acc0_max[0].as_f64().unwrap() - acc0_min[0].as_f64().unwrap(),
            acc0_max[1].as_f64().unwrap() - acc0_min[1].as_f64().unwrap(),
            acc0_max[2].as_f64().unwrap() - acc0_min[2].as_f64().unwrap(),
        ];
        let expected_glb_m = [
            dims[0] * unit.to_meters(),
            dims[2] * unit.to_meters(),
            dims[1] * unit.to_meters(),
        ];
        for k in 0..3 {
            assert!(
                (glb_size[k] - expected_glb_m[k]).abs() < 1e-5,
                "GLB metric size mismatch for {unit} axis {k}: got {} expected {}",
                glb_size[k], expected_glb_m[k]
            );
        }

        // Verify NORMAL buffer vectors remain unit-length (not scaled by unit factor!)
        let nrm_bv = &gltf["bufferViews"][1];
        let nrm_off = nrm_bv["byteOffset"].as_u64().unwrap() as usize;
        let nrm_len = nrm_bv["byteLength"].as_u64().unwrap() as usize;
        for chunk in bin[nrm_off..nrm_off + nrm_len].chunks_exact(12) {
            let nx = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let ny = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let nz = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((len - 1.0).abs() < 1e-4, "GLB normal scaled/corrupted for {unit}: len={len}");
        }
    }

    // Multi-node scene GLB scales node positions and translations from mm -> meters
    let box_a = Arc::new(make_box(20.0, 10.0, 5.0, 1));
    let box_b = Arc::new(make_box(10.0, 10.0, 10.0, 2));
    let scene_glb = write_scene_glb_bytes_with_unit(
        &[("a", &box_a, [0.0, 0.0, 0.0]), ("b", &box_b, [30.0, 0.0, 0.0])],
        true,
        LengthUnit::Mm,
    )
    .unwrap();
    let (sgltf, _) = parse_glb(&scene_glb);
    let tr = sgltf["nodes"][1]["translation"].as_array().unwrap();
    assert!((tr[0].as_f64().unwrap() - 0.03).abs() < 1e-6);
}

#[test]
fn test_dfm_printable_enclosure_and_l_bracket_pass() {
    // 1. Beveled open-top enclosure with 2.0 mm walls in mm
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("enc", 60.0, 40.0, 25.0, Vec3::new(0.0, 0.0, 12.5)).unwrap();
    s.bevel("enc", &EdgeSelector::Vertical, 3.0, 3).unwrap();
    s.shell("enc", 2.0, true).unwrap();

    let rep = s.check_printability(None, &PrintCheckConfig::default()).unwrap();
    assert!(rep.pass, "printable enclosure failed DFM: {}", rep.summary_text());
    assert!(rep.watertight && rep.manifold && rep.consistent_winding && rep.positive_volume);
    assert!(rep.min_wall_ok);
    let mw = rep.min_wall_mm.expect("should measure wall thickness");
    assert!((mw - 2.0).abs() < 0.05, "expected ~2.0 mm wall, got {mw}");
    assert!(!rep.overhang_warning, "unexpected overhang warning: {}", rep.summary_text());
    assert_eq!(rep.floating_shells, 0);
    assert!(!rep.overlapping_shells);
    // A busy machine can only make a check longer, so the fastest of several counts.
    let again = || s.check_printability(None, &PrintCheckConfig::default()).unwrap().elapsed_ms;
    let mut ms = rep.elapsed_ms;
    for _ in 0..40 {
        if ms < 50.0 {
            break;
        }
        ms = ms.min(again());
    }
    assert!(ms < 50.0, "DFM took too long: {ms:.2}ms in the fastest of 40 runs");

    // 2. Printable L-bracket resting at z=0 with 4 mm walls and mounting holes
    let mut b = Scene::new();
    b.strict_manifold = true;
    b.add_box("h", 40.0, 20.0, 4.0, Vec3::new(0.0, 0.0, 2.0)).unwrap();
    b.add_box("v", 4.0, 20.0, 30.0, Vec3::new(-18.0, 0.0, 15.0)).unwrap();
    b.boolean_parts("h", "v", BoolOp::Union, false).unwrap();
    b.add_cyl("c1", 2.5, 10.0, 24, Vec3::new(8.0, 0.0, 2.0), 'z').unwrap();
    b.boolean_parts("h", "c1", BoolOp::Difference, false).unwrap();
    b.add_cyl("c2", 2.5, 10.0, 24, Vec3::new(-18.0, 0.0, 20.0), 'x').unwrap();
    b.boolean_parts("h", "c2", BoolOp::Difference, false).unwrap();

    let brep = b.check_printability(None, &PrintCheckConfig::default()).unwrap();
    assert!(brep.pass, "L-bracket failed DFM: {}", brep.summary_text());
    assert!(brep.min_wall_mm.unwrap_or(0.0) >= 3.9);
}

#[test]
fn test_dfm_thin_wall_detection_and_exact_threshold() {
    // 1. 0.5 mm plate fails against 0.8 mm default
    let thin_plate = make_box(20.0, 20.0, 0.5, 1);
    let rep_plate = check_printability(&thin_plate, &PrintCheckConfig::default());
    assert!(!rep_plate.pass);
    assert!(!rep_plate.min_wall_ok);
    assert!((rep_plate.min_wall_mm.unwrap() - 0.5).abs() < 1e-3);
    assert!(rep_plate.errors.iter().any(|e| e.code == "thin_wall"));

    // 2. Thin 0.5 mm shelled enclosure fails
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("enc", 30.0, 30.0, 20.0, Vec3::new(0.0, 0.0, 10.0)).unwrap();
    s.shell("enc", 0.5, true).unwrap();
    let rep_shell = s.check_printability(None, &PrintCheckConfig::default()).unwrap();
    assert!(!rep_shell.pass);
    assert!(!rep_shell.min_wall_ok);
    assert!((rep_shell.min_wall_mm.unwrap() - 0.5).abs() < 0.05);

    // 3. Coarse 100x100x10 plate with a cylinder hole leaving a 0.4 mm thin rim
    let mut coarse = Scene::new();
    coarse.strict_manifold = true;
    coarse.add_box("plate", 100.0, 100.0, 10.0, Vec3::new(0.0, 0.0, 5.0)).unwrap();
    coarse.add_cyl("hole", 5.0, 20.0, 32, Vec3::new(44.6, 0.0, 5.0), 'z').unwrap();
    coarse.boolean_parts("plate", "hole", BoolOp::Difference, false).unwrap();
    let rep_coarse = coarse.check_printability(None, &PrintCheckConfig::default()).unwrap();
    assert!(!rep_coarse.pass, "expected 0.4 mm hole wall to fail DFM: {}", rep_coarse.summary_text());
    assert!(!rep_coarse.min_wall_ok);
    let mw = rep_coarse.min_wall_mm.unwrap();
    assert!(mw < 0.5, "expected < 0.5 mm thin rim, got {mw}");

    // 4. Exact 0.8 mm plate passes without floating-point boundary false positive
    let exact_plate = make_box(20.0, 20.0, 0.8, 2);
    let rep_exact = check_printability(&exact_plate, &PrintCheckConfig::default());
    assert!(rep_exact.pass, "exact 0.8 mm wall should pass: {}", rep_exact.summary_text());
    assert!(rep_exact.min_wall_ok);
}

#[test]
fn test_dfm_sharp_corners_and_closed_cavity_no_false_positives() {
    // 1. 60-deg equilateral triangular prism must NOT trigger corner false positive
    let tri_prism = make_cylinder(15.0, 20.0, 3, 1);
    let rep_tri = check_printability(&tri_prism, &PrintCheckConfig::default());
    assert!(rep_tri.pass, "60-deg prism falsely failed DFM: {}", rep_tri.summary_text());

    // 2. Chamfered cube must NOT trigger corner false positive
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("cube", 20.0, 20.0, 20.0, Vec3::new(0.0, 0.0, 10.0)).unwrap();
    s.bevel("cube", &EdgeSelector::OuterRim, 1.0, 1).unwrap();
    let rep_chamfer = s.check_printability(None, &PrintCheckConfig::default()).unwrap();
    assert!(rep_chamfer.pass, "chamfered cube failed DFM: {}", rep_chamfer.summary_text());

    // 3. Closed hollow cube (2 shells: outer positive + inner void negative) must NOT flag floating_shell
    let mut hollow = Scene::new();
    hollow.strict_manifold = true;
    hollow.add_box("cube", 20.0, 20.0, 20.0, Vec3::new(0.0, 0.0, 10.0)).unwrap();
    hollow.shell("cube", 2.0, false).unwrap();
    let rep_hollow = hollow.check_printability(None, &PrintCheckConfig::default()).unwrap();
    assert_eq!(rep_hollow.components, 2);
    assert_eq!(rep_hollow.solid_shells, 1);
    assert_eq!(rep_hollow.floating_shells, 0);
    assert!(!rep_hollow.overlapping_shells);
    assert!(rep_hollow.pass, "closed hollow cube failed DFM: {}", rep_hollow.summary_text());
}

#[test]
fn test_dfm_floating_overlapping_and_side_by_side_shells() {
    // 1. Floating shell 15 mm above build plane
    let mut base = make_box(20.0, 20.0, 10.0, 1);
    base.translate(Vec3::new(0.0, 0.0, 5.0)); // z in [0, 10]
    let mut floater = make_box(10.0, 10.0, 10.0, 2);
    floater.translate(Vec3::new(30.0, 0.0, 20.0)); // z in [15, 25]
    base.append_mesh(&floater);

    let rep_float = check_printability(&base, &PrintCheckConfig::default());
    assert!(!rep_float.pass);
    assert_eq!(rep_float.floating_shells, 1);
    assert!((rep_float.max_floating_gap_mm - 15.0).abs() < 0.05);
    assert!(rep_float.errors.iter().any(|e| e.code == "floating_shell"));

    // 2. Side-by-side separate shells both resting on z = 0
    let mut left = make_box(15.0, 15.0, 10.0, 3);
    left.translate(Vec3::new(0.0, 0.0, 5.0));
    let mut right = make_box(15.0, 15.0, 12.0, 4);
    right.translate(Vec3::new(25.0, 0.0, 6.0));
    left.append_mesh(&right);
    let rep_side = check_printability(&left, &PrintCheckConfig::default());
    assert_eq!(rep_side.solid_shells, 2);
    assert_eq!(rep_side.floating_shells, 0);
    assert!(!rep_side.overlapping_shells);
    assert!(rep_side.pass, "side-by-side shells should pass: {}", rep_side.summary_text());

    // 3. Overlapping shells
    let mut a = make_box(20.0, 20.0, 10.0, 5);
    a.translate(Vec3::new(0.0, 0.0, 5.0));
    let mut b = make_box(20.0, 20.0, 10.0, 6);
    b.translate(Vec3::new(10.0, 0.0, 5.0));
    a.append_mesh(&b);
    let rep_ov = check_printability(&a, &PrintCheckConfig::default());
    assert!(!rep_ov.pass);
    assert!(rep_ov.overlapping_shells);
    assert!(rep_ov.errors.iter().any(|e| e.code == "overlapping_shells"));
}

#[test]
fn test_dfm_overhang_warning_and_bed_contact_exclusion() {
    // 1. T-shaped part: 90-deg horizontal ceiling overhangs, bottom z=0 bed face excluded
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("stem", 10.0, 10.0, 20.0, Vec3::new(0.0, 0.0, 10.0)).unwrap();
    s.add_box("top_bar", 30.0, 10.0, 5.0, Vec3::new(0.0, 0.0, 22.3)).unwrap();
    s.boolean_parts("stem", "top_bar", BoolOp::Union, false).unwrap();

    let rep_t = s.check_printability(None, &PrintCheckConfig::default()).unwrap();
    assert!(rep_t.pass, "advisory overhang warning must not fail DFM");
    assert!(rep_t.overhang_warning);
    assert!(rep_t.overhang_faces > 0);
    assert!(rep_t.overhang_area_pct > 0.0);
    assert!((rep_t.max_overhang_deg - 90.0).abs() < 1.0);
    assert!(rep_t.warnings.iter().any(|w| w.code == "overhang"));

    // 2. 60-deg outward-flared cone triggers overhang warning
    let steep_cone = make_cone(10.0, 10.0 + 10.0 * 3.0_f64.sqrt(), 10.0, 32, 1);
    let rep_steep = check_printability(&steep_cone, &PrintCheckConfig::default());
    assert!(rep_steep.pass, "steep cone failed DFM:\n{}", rep_steep.summary_text());
    assert!(rep_steep.overhang_warning);
    assert!((rep_steep.max_overhang_deg - 60.0).abs() < 2.0);

    // 3. 30-deg outward-flared cone stays within default 45-deg limit
    let gentle_cone = make_cone(10.0, 10.0 + 10.0 / 3.0_f64.sqrt(), 10.0, 32, 2);
    let rep_gentle = check_printability(&gentle_cone, &PrintCheckConfig::default());
    assert!(rep_gentle.pass);
    assert!(!rep_gentle.overhang_warning, "30-deg cone should not warn: {}", rep_gentle.summary_text());
}

#[test]
fn test_dfm_invalid_topology_nan_bed_and_non_mm_units() {
    // 1. Open mesh (missing top face)
    let mut open = make_box(20.0, 20.0, 20.0, 1);
    open.faces.pop();
    let rep_open = check_printability(&open, &PrintCheckConfig::default());
    assert!(!rep_open.pass);
    assert!(!rep_open.watertight);
    assert!(rep_open.errors.iter().any(|e| e.code == "open_boundary"));

    // 2. Inverted winding solid
    let mut inverted = make_box(20.0, 20.0, 20.0, 2);
    inverted.flip_winding();
    let rep_inv = check_printability(&inverted, &PrintCheckConfig::default());
    assert!(!rep_inv.pass);
    assert!(!rep_inv.consistent_winding);
    assert!(rep_inv.errors.iter().any(|e| e.code == "invalid_winding"));

    // 3. NaN / Inf vertices fail safely without panicking
    let mut nan_mesh = make_box(20.0, 20.0, 20.0, 3);
    nan_mesh.verts[0].x = f64::NAN;
    let rep_nan = check_printability(&nan_mesh, &PrintCheckConfig::default());
    assert!(!rep_nan.pass);
    assert!(!rep_nan.finite_verts);
    assert!(rep_nan.errors.iter().any(|e| e.code == "non_finite_vertex"));

    let mut inf_mesh = make_box(20.0, 20.0, 20.0, 4);
    inf_mesh.verts[0].z = f64::INFINITY;
    let rep_inf = check_printability(&inf_mesh, &PrintCheckConfig::default());
    assert!(!rep_inf.pass);
    assert!(!rep_inf.finite_verts);

    // 4. Optional build-volume check
    let big = make_box(300.0, 100.0, 50.0, 5);
    let rep_nobed = check_printability(&big, &PrintCheckConfig::default());
    assert!(rep_nobed.pass);
    assert_eq!(rep_nobed.bed_fit, None);

    let bed_cfg = PrintCheckConfig {
        bed_mm: Some([256.0, 256.0, 256.0]),
        ..Default::default()
    };
    let rep_over = check_printability(&big, &bed_cfg);
    assert!(!rep_over.pass);
    assert_eq!(rep_over.bed_fit, Some(false));
    assert!(rep_over.errors.iter().any(|e| e.code == "exceeds_bed"));

    let fits = make_box(200.0, 100.0, 50.0, 6);
    let rep_fits = check_printability(&fits, &bed_cfg);
    assert!(rep_fits.pass);
    assert_eq!(rep_fits.bed_fit, Some(true));

    // 5. Non-mm unit conversion in DFM checks (1.0 x 1.0 x 0.5 in vs 1.0 x 1.0 x 0.02 in)
    let inch_ok = make_box(1.0, 1.0, 0.5, 7);
    let inch_cfg = PrintCheckConfig {
        unit: LengthUnit::In,
        ..Default::default()
    };
    let rep_in_ok = check_printability(&inch_ok, &inch_cfg);
    assert!(rep_in_ok.pass);
    assert!((rep_in_ok.size_mm[0] - 25.4).abs() < 1e-3);
    assert!((rep_in_ok.min_wall_mm.unwrap() - 12.7).abs() < 1e-3);

    let inch_thin = make_box(1.0, 1.0, 0.02, 8); // 0.508 mm < 0.8 mm
    let rep_in_thin = check_printability(&inch_thin, &inch_cfg);
    assert!(!rep_in_thin.pass);
    assert!(rep_in_thin.errors.iter().any(|e| e.code == "thin_wall"));

    // Confirm empty mesh returns cleanly
    let empty = PolyMesh::new();
    assert!(!check_printability(&empty, &PrintCheckConfig::default()).pass);
}

fn build_zip_archive(entries: &[(&str, u16, &[u8], u32, usize)]) -> Vec<u8> {
    let mut zip = Vec::new();
    let mut central = Vec::new();
    for &(name, method, payload, crc, uncomp_len) in entries {
        let off = zip.len() as u32;
        let nb = name.as_bytes();
        let comp_len = payload.len() as u32;
        zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&method.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&comp_len.to_le_bytes());
        zip.extend_from_slice(&(uncomp_len as u32).to_le_bytes());
        zip.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(nb);
        zip.extend_from_slice(payload);

        central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&method.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&comp_len.to_le_bytes());
        central.extend_from_slice(&(uncomp_len as u32).to_le_bytes());
        central.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&off.to_le_bytes());
        central.extend_from_slice(nb);
    }
    let cd_off = zip.len() as u32;
    let cd_len = central.len() as u32;
    zip.extend_from_slice(&central);
    zip.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    zip.extend_from_slice(&cd_len.to_le_bytes());
    zip.extend_from_slice(&cd_off.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip
}

#[test]
fn test_3mf_roundtrip_deflate_components_and_metadata() {
    // 1. Roundtrip all 4 length units through export -> pure-Rust 3MF reader
    for (unit, dims) in [
        (LengthUnit::Mm, [20.0, 10.0, 5.0]),
        (LengthUnit::Cm, [2.0, 1.0, 0.5]),
        (LengthUnit::M, [0.02, 0.01, 0.005]),
        (LengthUnit::In, [1.0, 0.5, 0.25]),
    ] {
        let m = make_box(dims[0], dims[1], dims[2], 1);
        let bytes = write_3mf_bytes_with_unit(&m, unit).unwrap();
        let (imported, parsed_unit) = read_3mf_bytes_with_unit(&bytes).unwrap();
        assert_eq!(parsed_unit, unit);
        let inv = MeshInvariants::compute(&imported);
        assert!(inv.is_valid_solid());
        assert_eq!(inv.verts, 8);
        assert_eq!(inv.tris, 12);
        for k in 0..3 {
            assert!((inv.size[k] - dims[k]).abs() < 1e-4);
        }
    }

    // 2. Deflate BTYPE=00 (stored block inside method 8 ZIP)
    let stored_model = br#"<model unit="millimeter"><resources><object id="1"><mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="4" y="0" z="0"/><vertex x="4" y="3" z="0"/><vertex x="0" y="3" z="0"/><vertex x="0" y="0" z="2"/><vertex x="4" y="0" z="2"/><vertex x="4" y="3" z="2"/><vertex x="0" y="3" z="2"/></vertices><triangles><triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="3" v3="2"/><triangle v1="4" v2="5" v3="6"/><triangle v1="4" v2="6" v3="7"/><triangle v1="0" v2="1" v3="5"/><triangle v1="0" v2="5" v3="4"/><triangle v1="2" v2="3" v3="7"/><triangle v1="2" v2="7" v3="6"/><triangle v1="0" v2="4" v3="7"/><triangle v1="0" v2="7" v3="3"/><triangle v1="1" v2="2" v3="6"/><triangle v1="1" v2="6" v3="5"/></triangles></mesh></object></resources><build><item objectid="1"/></build></model>"#;
    let mut btype0 = Vec::with_capacity(5 + stored_model.len());
    let l = stored_model.len() as u16;
    btype0.push(0x01); // BFINAL=1, BTYPE=00
    btype0.extend_from_slice(&l.to_le_bytes());
    btype0.extend_from_slice(&(!l).to_le_bytes());
    btype0.extend_from_slice(stored_model);
    let zip0 = build_zip_archive(&[("3D/3dmodel.model", 8, &btype0, 0, stored_model.len())]);
    let (m0, u0) = read_3mf_bytes_with_unit(&zip0).unwrap();
    assert_eq!(u0, LengthUnit::Mm);
    let inv0 = MeshInvariants::compute(&m0);
    assert!(inv0.is_valid_solid());
    assert!((inv0.volume - 24.0).abs() < 1e-4);

    // 3. Deflate BTYPE=01 (Fixed Huffman) 3MF archive
    const FIXED_3MF: &[u8] = &[
        179, 201, 205, 79, 73, 205, 81, 40, 205, 203, 44, 177, 85, 202, 205, 204, 201, 201, 204,
        77, 45, 73, 45, 82, 178, 179, 41, 74, 45, 206, 47, 45, 74, 78, 45, 182, 179, 201, 79, 202,
        74, 77, 46, 81, 200, 76, 177, 85, 50, 4, 202, 228, 166, 22, 103, 216, 217, 148, 165, 22,
        149, 100, 130, 165, 65, 172, 212, 10, 133, 10, 91, 37, 3, 37, 133, 74, 48, 89, 5, 34, 245,
        145, 165, 12, 9, 203, 25, 98, 149, 36, 44, 7, 145, 50, 197, 99, 31, 118, 57, 67, 172, 146,
        152, 114, 250, 8, 175, 150, 20, 101, 38, 230, 165, 231, 32, 51, 21, 202, 12, 193, 154,
        202, 140, 108, 149, 140, 128, 148, 49, 40, 144, 244, 177, 203, 27, 67, 228, 141, 48, 228,
        77, 32, 242, 166, 16, 121, 51, 92, 242, 102, 16, 121, 115, 92, 230, 27, 66, 228, 77, 113,
        201, 67, 205, 55, 193, 144, 55, 66, 113, 31, 166, 249, 80, 121, 115, 92, 238, 131, 154,
        111, 66, 192, 125, 80, 253, 198, 24, 242, 134, 40, 225, 135, 105, 190, 33, 138, 255, 33,
        177, 130, 20, 23, 250, 144, 36, 169, 15, 73, 168, 64, 6, 82, 226, 77, 42, 205, 204, 73,
        177, 179, 201, 44, 73, 205, 85, 128, 200, 67, 210, 49, 200, 8, 168, 156, 62, 56, 19, 216,
        1, 0,
    ];
    let zip1 = build_zip_archive(&[("3D/3dmodel.model", 8, FIXED_3MF, 0x061bcc58, 780)]);
    let (m1, u1) = read_3mf_bytes_with_unit(&zip1).unwrap();
    assert_eq!(u1, LengthUnit::Mm);
    let inv1 = MeshInvariants::compute(&m1);
    assert!(inv1.is_valid_solid());
    assert!((inv1.volume - 500.0).abs() < 1e-4);

    // 4. Deflate BTYPE=10 (Dynamic Huffman) 3MF archive with scale transform & centimeter unit
    const DYN_3MF: &[u8] = &[
        141, 147, 81, 110, 131, 48, 12, 134, 175, 18, 249, 189, 132, 64, 161, 211, 68, 232, 219,
        78, 176, 29, 128, 6, 183, 205, 68, 146, 42, 9, 85, 187, 211, 47, 37, 116, 163, 234, 232,
        42, 30, 108, 233, 179, 253, 255, 73, 76, 181, 62, 169, 142, 28, 209, 58, 105, 52, 7, 150,
        164, 64, 80, 11, 211, 74, 189, 227, 240, 241, 254, 182, 120, 129, 117, 93, 41, 211, 98,
        71, 122, 45, 61, 7, 129, 218, 75, 133, 30, 45, 144, 208, 172, 29, 135, 189, 247, 135, 87,
        74, 157, 216, 163, 106, 92, 162, 164, 176, 198, 153, 173, 79, 132, 81, 52, 111, 85, 163,
        251, 109, 35, 124, 111, 195, 84, 42, 140, 69, 154, 165, 172, 160, 105, 6, 117, 101, 209,
        153, 222, 10, 116, 117, 101, 54, 159, 40, 60, 145, 109, 48, 2, 196, 159, 15, 200, 97, 80,
        14, 101, 10, 221, 190, 174, 130, 81, 47, 135, 218, 75, 134, 39, 114, 226, 176, 8, 181, 231,
        16, 210, 164, 0, 242, 197, 33, 5, 58, 197, 207, 208, 25, 184, 120, 134, 254, 76, 102, 15,
        117, 217, 35, 93, 246, 80, 119, 160, 244, 247, 232, 222, 202, 70, 239, 186, 105, 74, 142,
        236, 226, 143, 28, 51, 14, 89, 8, 249, 216, 245, 23, 207, 35, 207, 238, 248, 50, 242, 34,
        242, 114, 142, 151, 145, 175, 230, 230, 179, 200, 139, 57, 62, 206, 95, 222, 241, 236,
        198, 223, 106, 142, 175, 230, 252, 141, 243, 151, 255, 248, 27, 251, 243, 59, 206, 110,
        238, 175, 156, 227, 229, 228, 124, 116, 242, 22, 52, 174, 40, 141, 91, 28, 146, 201, 102,
        111, 122, 217, 181, 117, 37, 61, 42, 18, 249, 117, 201, 109, 163, 221, 214, 88, 21, 116,
        73, 58, 124, 215, 200, 98, 28, 100, 198, 126, 58, 252, 13, 245, 55,
    ];
    let zip2 = build_zip_archive(&[("3D/3dmodel.model", 8, DYN_3MF, 0x09d4ba78, 949)]);
    let (m2, u2) = read_3mf_bytes_with_unit(&zip2).unwrap();
    assert_eq!(u2, LengthUnit::Cm);
    let inv2 = MeshInvariants::compute(&m2);
    assert!(inv2.is_valid_solid());
    assert!((inv2.size[0] - 4.0).abs() < 1e-4);
    assert!((inv2.size[1] - 2.0).abs() < 1e-4);
    assert!((inv2.size[2] - 1.0).abs() < 1e-4);

    // 5. External-part <components p:path="/3D/Objects/box.model"> + reflection matrix flips winding cleanly
    let rels = br#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/root.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>"#;
    let sub_model = br#"<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources><object id="10" type="model"><mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/><vertex x="10" y="10" z="0"/><vertex x="0" y="10" z="0"/><vertex x="0" y="0" z="10"/><vertex x="10" y="0" z="10"/><vertex x="10" y="10" z="10"/><vertex x="0" y="10" z="10"/></vertices><triangles><triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="3" v3="2"/><triangle v1="4" v2="5" v3="6"/><triangle v1="4" v2="6" v3="7"/><triangle v1="0" v2="1" v3="5"/><triangle v1="0" v2="5" v3="4"/><triangle v1="2" v2="3" v3="7"/><triangle v1="2" v2="7" v3="6"/><triangle v1="0" v2="4" v3="7"/><triangle v1="0" v2="7" v3="3"/><triangle v1="1" v2="2" v3="6"/><triangle v1="1" v2="6" v3="5"/></triangles></mesh></object></resources></model>"#;
    let root_model = br#"<model unit="inch" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"><resources><object id="1" type="model"><components><component p:path="/3D/Objects/box.model" objectid="10" transform="-1 0 0 0 1 0 0 0 1 0 0 0"/></components></object></resources><build><item objectid="1" transform="1 0 0 0 1 0 0 0 1 5 0 0"/></build></model>"#;
    let zip_comp = build_zip_archive(&[
        ("_rels/.rels", 0, rels, 0, rels.len()),
        ("3D/Objects/box.model", 0, sub_model, 0, sub_model.len()),
        ("3D/root.model", 0, root_model, 0, root_model.len()),
    ]);
    let (mc, uc) = read_3mf_bytes_with_unit(&zip_comp).unwrap();
    assert_eq!(uc, LengthUnit::In);
    let invc = MeshInvariants::compute(&mc);
    assert!(invc.is_valid_solid());
    assert!(invc.signed_volume > 0.0);
    assert!((invc.bbox_min[0] - (-5.0)).abs() < 1e-4);
    assert!((invc.bbox_max[0] - 5.0).abs() < 1e-4);

    // 6. import_mesh_bytes_with_meta returns expected unit metadata across all 4 formats
    let sample = make_box(20.0, 10.0, 5.0, 1);
    assert_eq!(
        import_mesh_bytes_with_meta(&write_glb_bytes_with_unit(&sample, true, LengthUnit::Mm).unwrap(), "glb", None)
            .unwrap()
            .1,
        Some(LengthUnit::M)
    );
    assert_eq!(
        import_mesh_bytes_with_meta(&write_3mf_bytes_with_unit(&sample, LengthUnit::In).unwrap(), "3mf", None)
            .unwrap()
            .1,
        Some(LengthUnit::In)
    );
    assert_eq!(
        import_mesh_bytes_with_meta(&write_stl_binary_bytes(&sample).unwrap(), "stl", None)
            .unwrap()
            .1,
        None
    );
    assert_eq!(
        import_mesh_bytes_with_meta(&write_obj_bytes(&sample).unwrap(), "obj", None)
            .unwrap()
            .1,
        None
    );

    // 7. Malformed ZIP and truncated deflate fail cleanly with Err (no panics)
    assert!(read_3mf_bytes(b"not a zip file").is_err());
    let bad_deflate = build_zip_archive(&[("3D/3dmodel.model", 8, &[0xFF, 0xFF], 0, 10)]);
    assert!(read_3mf_bytes(&bad_deflate).is_err());
}

#[test]
fn test_dfm_structural_weak_section_and_stress_riser_no_false_positives() {
    // 1. Stepped dumbbell necking -> triggers weak_section_warning AND 90deg shoulder stress_riser
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_cyl("end1", 10.0, 8.0, 32, Vec3::new(0.0, 0.0, 4.0), 'z').unwrap();
    s.add_cyl("neck", 2.0, 14.0, 32, Vec3::new(0.0, 0.0, 14.5), 'z').unwrap();
    s.add_cyl("end2", 10.0, 8.0, 32, Vec3::new(0.0, 0.0, 25.0), 'z').unwrap();
    s.boolean_parts("end1", "neck", BoolOp::Union, false).unwrap();
    s.boolean_parts("end1", "end2", BoolOp::Union, false).unwrap();
    let drep = s.check_printability(None, &PrintCheckConfig::default()).unwrap();
    assert!(drep.weak_section_warning, "expected weak section on necked dumbbell: {}", drep.summary_text());
    assert!(drep.min_area_bottleneck_ratio.unwrap_or(1.0) < 0.35);
    assert!(drep.min_inertia_bottleneck_ratio.unwrap_or(1.0) < 0.12);
    assert!(drep.stress_riser_warning, "expected 90deg neck shoulder stress riser: {}", drep.summary_text());
    assert!(drep.warnings.iter().any(|w| w.code == "weak_section"));
    assert!(drep.warnings.iter().any(|w| w.code == "stress_riser"));

    // 2. Acute (< 55deg) concave V-notch triggers stress_riser_warning; beveling clears it
    let v_notch_poly = [
        (-20.0, 0.0),
        (20.0, 0.0),
        (20.0, 14.0),
        (3.0, 14.0),
        (0.0, 4.0),
        (-3.0, 14.0),
        (-20.0, 14.0),
    ];
    let notched = make_extrude_2d(&v_notch_poly, 0.0, 10.0, 1).unwrap();
    let nrep = check_printability(&notched, &PrintCheckConfig::default());
    assert!(nrep.stress_riser_warning, "acute V-notch should warn stress_riser: {}", nrep.summary_text());
    assert!(nrep.min_concave_angle_deg.unwrap_or(180.0) < 55.0);

    let beveled_notch = bevel_edges(&notched, &EdgeSelector::Vertical, 1.5, 3, 2).unwrap();
    let bnrep = check_printability(&beveled_notch, &PrintCheckConfig::default());
    assert!(!bnrep.stress_riser_warning, "beveled notch should clear stress_riser: {}", bnrep.summary_text());

    // 3. Zero false positives on clean primitives (cone, sphere, gear, L-bracket, open-top shell)
    let mut cone = make_cone(10.0, 3.0, 20.0, 32, 1);
    cone.translate(Vec3::new(0.0, 0.0, 10.0));
    let mut sphere = make_sphere(12.0, 32, 16, 2);
    sphere.translate(Vec3::new(0.0, 0.0, 12.0));
    let mut gear = make_gear(20, 1.5, 6.0, 20.0, 4.0, 0.05, 3).unwrap();
    gear.translate(Vec3::new(0.0, 0.0, 3.0));
    let mut enc_box = make_box(60.0, 40.0, 25.0, 4);
    enc_box.translate(Vec3::new(0.0, 0.0, 12.5));
    let enc = shell_solid(&enc_box, 2.0, true, 5).unwrap();

    for (label, m) in [
        ("cone", &cone),
        ("sphere", &sphere),
        ("gear", &gear),
        ("enclosure", &enc),
    ] {
        let rep = check_printability(m, &PrintCheckConfig::default());
        assert!(!rep.weak_section_warning, "{label} false weak_section: {}", rep.summary_text());
        assert!(!rep.stress_riser_warning, "{label} false stress_riser: {}", rep.summary_text());
    }
}

#[test]
fn test_dfm_bed_contact_area_and_floating_islands() {
    // 1. Bed-resting box & open-top shelled cup floor: positive bed contact, 0 overhang/island warnings
    let mut b = make_box(20.0, 10.0, 5.0, 1);
    b.translate(Vec3::new(0.0, 0.0, 2.5));
    let brep = check_printability(&b, &PrintCheckConfig::default());
    assert!((brep.bed_contact_area_mm2 - 200.0).abs() < 1e-3);
    assert!(!brep.overhang_warning);
    assert_eq!(brep.floating_islands, 0);
    assert!(!brep.floating_island_warning);

    let mut cup_box = make_box(40.0, 30.0, 20.0, 2);
    cup_box.translate(Vec3::new(0.0, 0.0, 10.0));
    let cup = shell_solid(&cup_box, 2.0, true, 3).unwrap();
    let crep = check_printability(&cup, &PrintCheckConfig::default());
    assert_eq!(crep.floating_islands, 0);
    assert!(!crep.floating_island_warning);

    // 2. Cantilever arch with attached downward boss dipping into mid-air (z = 10 mm above z = 0)
    let mut arch = Scene::new();
    arch.strict_manifold = true;
    arch.add_box("pillar", 8.0, 10.0, 22.0, Vec3::new(0.0, 0.0, 11.0)).unwrap();
    arch.add_box("arm", 22.0, 10.0, 4.0, Vec3::new(14.0, 0.0, 20.0)).unwrap();
    arch.add_box("boss", 6.0, 6.0, 9.0, Vec3::new(20.0, 0.0, 14.5)).unwrap();
    arch.boolean_parts("pillar", "arm", BoolOp::Union, false).unwrap();
    arch.boolean_parts("pillar", "boss", BoolOp::Union, false).unwrap();
    let arep = arch.check_printability(None, &PrintCheckConfig::default()).unwrap();
    assert!(arep.floating_islands >= 1, "expected attached floating island: {}", arep.summary_text());
    assert!(arep.floating_island_warning);
    assert!(arep.warnings.iter().any(|w| w.code == "floating_island"));
}

#[test]
fn test_dfm_intent_annotations_suppress_expected_interference() {
    let mut shaft = make_cylinder(5.0, 20.0, 32, 1);
    shaft.translate(Vec3::new(0.0, 0.0, 10.0));
    let mut hub = make_pipe(10.0, 4.85, 10.0, 32, 2).unwrap();
    hub.translate(Vec3::new(0.0, 0.0, 5.0));

    // 1. Without intent: interference fails
    let mut raw = Scene::new();
    raw.set_part("shaft", shaft.clone()).unwrap();
    raw.set_part("hub", hub.clone()).unwrap();
    let fail_rep = raw.check_scene_printability(false, None, &PrintCheckConfig::default()).unwrap();
    assert!(!fail_rep.pass);
    assert!(fail_rep.overlapping_shells);

    // 2. With declared press-fit / snap-fit / modeled thread engagement: passes cleanly with 0 warnings & 0 extra lines
    for note in ["press-fit", "snap-fit", "modeled thread engagement"] {
        let mut ok_scene = Scene::new();
        ok_scene.set_part("shaft", shaft.clone()).unwrap();
        ok_scene.set_part("hub", hub.clone()).unwrap();
        ok_scene.add_part_intent("shaft", &format!("{note} (with hub)")).unwrap();
        let rep = ok_scene.check_scene_printability(false, None, &PrintCheckConfig::default()).unwrap();
        assert!(rep.pass, "intent '{note}' failed: {}", rep.summary_text());
        assert!(!rep.overlapping_shells);
        assert!(rep.warnings.is_empty(), "unexpected warnings for '{note}': {:?}", rep.warnings);
        assert_eq!(rep.suppressed_interferences.len(), 1);
        assert!(!rep.summary_text().contains("WARN") && !rep.summary_text().contains("ERR"));
    }

    // 3. Flush stacked `on(base)` assembly passes without interference or floating warnings
    let mut stacked = Scene::new();
    stacked.add_box("base", 20.0, 20.0, 4.0, Vec3::new(0.0, 0.0, 2.0)).unwrap();
    stacked.add_cyl("post", 4.0, 15.0, 32, Vec3::new(0.0, 0.0, 11.5), 'z').unwrap();
    let srep = stacked.check_scene_printability(false, None, &PrintCheckConfig::default()).unwrap();
    assert!(srep.pass, "stacked flush assembly failed: {}", srep.summary_text());
    assert!(!srep.overlapping_shells);
    assert_eq!(srep.floating_shells, 0);
    assert!(srep.warnings.is_empty());
}

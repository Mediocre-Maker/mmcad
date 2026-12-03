use forma_core::boolean::BoolOp;
use forma_core::export::{
    write_3mf_bytes_with_unit, write_glb_bytes_with_unit, write_scene_glb_bytes_with_unit,
    write_step_bytes_with_unit, LengthUnit,
};
use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_cone, make_cylinder};
use forma_core::selector::EdgeSelector;
use forma_core::{check_printability, parse_bed_mm, PolyMesh, PrintCheckConfig, Scene};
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
        assert_eq!(gltf["asset"]["extras"]["forma_yup"].as_bool(), Some(true));
        assert_eq!(gltf["asset"]["extras"]["forma_source_unit"].as_str(), Some(unit.as_str()));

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
    assert!(rep.elapsed_ms < 50.0, "DFM took too long: {:.2}ms", rep.elapsed_ms);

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

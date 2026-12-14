use forma_core::boolean::{boolean_op, BoolOp};
use forma_core::det_math;
use forma_core::export::{
    write_glb_bytes_with_opts, write_scene_glb_bytes_with_opts, LengthUnit,
};
use forma_core::import::read_glb_bytes_with_opts;
use forma_core::primitives::{make_box, make_cylinder, make_gear, make_torus};
use forma_core::MeshInvariants;
use std::sync::Arc;

fn parse_glb(bytes: &[u8]) -> (serde_json::Value, Vec<u8>) {
    assert_eq!(&bytes[0..4], b"glTF");
    let jlen = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&bytes[20..20 + jlen]).unwrap();
    let bin_hdr = 20 + jlen;
    let blen = u32::from_le_bytes([
        bytes[bin_hdr],
        bytes[bin_hdr + 1],
        bytes[bin_hdr + 2],
        bytes[bin_hdr + 3],
    ]) as usize;
    let bin = bytes[bin_hdr + 8..bin_hdr + 8 + blen].to_vec();
    (gltf, bin)
}

#[test]
fn test_det_math_special_values_identities_and_accuracy() {
    // Special values
    assert!(det_math::sin(f64::NAN).is_nan());
    assert!(det_math::sin(f64::INFINITY).is_nan());
    assert!(det_math::cos(f64::NEG_INFINITY).is_nan());
    assert!(det_math::tan(f64::NAN).is_nan());
    assert!(det_math::asin(1.1).is_nan());
    assert!(det_math::acos(-1.1).is_nan());
    assert!(det_math::atan(f64::NAN).is_nan());
    assert!(det_math::atan2(f64::NAN, 1.0).is_nan());
    assert!(det_math::ln(-0.1).is_nan());
    assert_eq!(det_math::ln(0.0), f64::NEG_INFINITY);
    assert_eq!(det_math::ln(f64::INFINITY), f64::INFINITY);
    assert!(det_math::exp(f64::NAN).is_nan());
    assert_eq!(det_math::exp(f64::NEG_INFINITY), 0.0);
    assert_eq!(det_math::exp(f64::INFINITY), f64::INFINITY);
    assert_eq!(det_math::hypot(f64::INFINITY, 1.0), f64::INFINITY);
    assert!(det_math::hypot(f64::NAN, 1.0).is_nan());

    // Exact boundary identities & signed zeros
    assert_eq!(det_math::sin(0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(det_math::sin(-0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(det_math::cos(0.0), 1.0);
    assert_eq!(det_math::cos(-0.0), 1.0);
    assert_eq!(det_math::asin(0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(det_math::asin(-0.0).to_bits(), (-0.0f64).to_bits());
    assert!((det_math::asin(1.0) - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
    assert!((det_math::asin(-1.0) + std::f64::consts::FRAC_PI_2).abs() < 1e-15);
    assert_eq!(det_math::acos(1.0), 0.0);
    assert!((det_math::acos(-1.0) - det_math::PI).abs() < 1e-15);
    assert_eq!(det_math::atan2(0.0, 1.0), 0.0);
    assert!((det_math::atan2(1.0, 0.0) - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
    assert!((det_math::atan2(-1.0, 0.0) + std::f64::consts::FRAC_PI_2).abs() < 1e-15);
    assert!((det_math::atan2(0.0, -1.0) - det_math::PI).abs() < 1e-15);
    assert!((det_math::atan2(-0.0, -1.0) + det_math::PI).abs() < 1e-15);
    assert_eq!(det_math::atan2(f64::INFINITY, f64::INFINITY), std::f64::consts::FRAC_PI_4);

    // Integer powf & negative bases & extreme hypot
    assert_eq!(det_math::powf(2.0, 10.0), 1024.0);
    assert_eq!(det_math::powf(-3.0, 3.0), -27.0);
    assert_eq!(det_math::powf(5.0, -2.0), 0.04);
    assert_eq!(det_math::powf(9.0, 0.5), 3.0);
    assert!(det_math::powf(-2.0, 0.5).is_nan());
    let h_big = det_math::hypot(3.0e200, 4.0e200);
    assert!((h_big - 5.0e200).abs() / 5.0e200 < 1e-14);
    let h_sub = det_math::hypot(3.0e-310, 4.0e-310);
    assert!((h_sub - 5.0e-310).abs() / 5.0e-310 < 1e-10);

    // -0.0 -> +0.0 byte canonicalization
    assert_eq!(det_math::canon_f32(-0.0f32).to_bits(), 0);
    assert_eq!(det_math::canon_f64(-0.0f64).to_bits(), 0);

    // Trig, Payne-Hanek large angle, and log/exp identity sweep
    for k in -250..=250 {
        let x = (k as f64) * 0.037;
        let (s, c) = det_math::sin_cos(x);
        assert_eq!(s, det_math::sin(x));
        assert_eq!(c, det_math::cos(x));
        assert!((s * s + c * c - 1.0).abs() < 2e-15, "x={x}");
        if c.abs() > 1e-3 {
            assert!((det_math::tan(x) - s / c).abs() < 5e-14, "tan x={x}");
        }
        assert!((det_math::atan(det_math::tan(x * 0.1)) - x * 0.1).abs() < 1e-14);
    }
    for large in [1.0e7, -3.5e9, 1.234_567_89e12] {
        let (s, c) = det_math::sin_cos(large);
        assert!(s.is_finite() && c.is_finite());
        assert!((s * s + c * c - 1.0).abs() < 2e-14, "large={large}");
    }
    for i in 1..100 {
        let v = (i as f64) * 0.37;
        assert!((det_math::exp(det_math::ln(v)) - v).abs() / v < 2e-14);
        assert!((det_math::powf(v, 2.4) - det_math::exp(2.4 * det_math::ln(v))).abs() / det_math::powf(v, 2.4) < 5e-14);
    }
}

#[test]
fn test_khr_mesh_quantization_spec_buffer_reduction_and_error_bound() {
    let gear = make_gear(24, 2.0, 6.0, 20.0, 6.0, 0.05, 1).unwrap();
    let torus = make_torus(20.0, 5.0, 48, 24, 2);
    let csg_part = boolean_op(
        &make_box(30.0, 20.0, 8.0, 3),
        &make_cylinder(5.0, 14.0, 48, 4),
        BoolOp::Difference,
        None,
        5,
    )
    .unwrap();

    for (label, mesh) in [("gear", &gear), ("torus", &torus), ("csg", &csg_part)] {
        let raw_glb = write_glb_bytes_with_opts(mesh, true, LengthUnit::Mm, false).unwrap();
        let q_glb = write_glb_bytes_with_opts(mesh, true, LengthUnit::Mm, true).unwrap();
        let (r_gltf, r_bin) = parse_glb(&raw_glb);
        let (q_gltf, q_bin) = parse_glb(&q_glb);

        // Default leaves extensions absent; quantized requires KHR_mesh_quantization
        assert!(r_gltf.get("extensionsUsed").is_none());
        assert!(r_gltf.get("extensionsRequired").is_none());
        let used = q_gltf["extensionsUsed"].as_array().unwrap();
        let req = q_gltf["extensionsRequired"].as_array().unwrap();
        assert_eq!(used, &[serde_json::json!("KHR_mesh_quantization")]);
        assert_eq!(req, &[serde_json::json!("KHR_mesh_quantization")]);

        // Verify 40-60% binary buffer reduction
        let reduction = 1.0 - (q_bin.len() as f64) / (r_bin.len() as f64);
        assert!(
            (0.40..=0.65).contains(&reduction),
            "{label}: expected 40-65% BIN reduction, got {:.1}% ({} -> {})",
            reduction * 100.0,
            r_bin.len(),
            q_bin.len()
        );

        // Verify quantized accessor & bufferView spec compliance (4-byte stride alignment)
        let prim = &q_gltf["meshes"][0]["primitives"][0];
        let pos_acc = &q_gltf["accessors"][prim["attributes"]["POSITION"].as_u64().unwrap() as usize];
        let nrm_acc = &q_gltf["accessors"][prim["attributes"]["NORMAL"].as_u64().unwrap() as usize];
        let uv_acc = &q_gltf["accessors"][prim["attributes"]["TEXCOORD_0"].as_u64().unwrap() as usize];
        let idx_acc = &q_gltf["accessors"][prim["indices"].as_u64().unwrap() as usize];

        let pos_bv = &q_gltf["bufferViews"][pos_acc["bufferView"].as_u64().unwrap() as usize];
        let nrm_bv = &q_gltf["bufferViews"][nrm_acc["bufferView"].as_u64().unwrap() as usize];
        let uv_bv = &q_gltf["bufferViews"][uv_acc["bufferView"].as_u64().unwrap() as usize];

        assert_eq!(pos_acc["componentType"].as_u64(), Some(5123));
        assert_eq!(pos_bv["byteStride"].as_u64(), Some(8));
        assert_eq!(nrm_acc["componentType"].as_u64(), Some(5120));
        assert_eq!(nrm_acc["normalized"].as_bool(), Some(true));
        assert_eq!(nrm_bv["byteStride"].as_u64(), Some(4));
        assert_eq!(uv_acc["componentType"].as_u64(), Some(5123));
        assert_eq!(uv_acc["normalized"].as_bool(), Some(true));
        assert_eq!(uv_bv["byteStride"].as_u64(), Some(4));
        assert_eq!(idx_acc["componentType"].as_u64(), Some(5123));

        // Verify node translation + strictly positive uniform dequantization scale
        let node = &q_gltf["nodes"][0];
        let trans = node["translation"].as_array().unwrap();
        let scale = node["scale"].as_array().unwrap();
        let t = [
            trans[0].as_f64().unwrap(),
            trans[1].as_f64().unwrap(),
            trans[2].as_f64().unwrap(),
        ];
        let sc = [
            scale[0].as_f64().unwrap(),
            scale[1].as_f64().unwrap(),
            scale[2].as_f64().unwrap(),
        ];
        assert!(sc[0] > 0.0 && (sc[0] - sc[1]).abs() < 1e-12 && (sc[1] - sc[2]).abs() < 1e-12);

        // Verify POSITION min/max exact integer bounds & <= 1 quantization step error
        let count = pos_acc["count"].as_u64().unwrap() as usize;
        let qpos_off = pos_bv["byteOffset"].as_u64().unwrap() as usize;
        let rpos_acc = &r_gltf["accessors"][r_gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize];
        let rpos_bv = &r_gltf["bufferViews"][rpos_acc["bufferView"].as_u64().unwrap() as usize];
        let rpos_off = rpos_bv["byteOffset"].as_u64().unwrap() as usize;

        let mut actual_min = [u16::MAX; 3];
        let mut actual_max = [0u16; 3];
        let mut max_pos_err = 0.0f64;
        for vi in 0..count {
            let qo = qpos_off + vi * 8;
            let ro = rpos_off + vi * 12;
            assert_eq!(u16::from_le_bytes([q_bin[qo + 6], q_bin[qo + 7]]), 0);
            for k in 0..3 {
                let qv = u16::from_le_bytes([q_bin[qo + k * 2], q_bin[qo + k * 2 + 1]]);
                actual_min[k] = actual_min[k].min(qv);
                actual_max[k] = actual_max[k].max(qv);
                let deq = t[k] + (qv as f64) * sc[k];
                let raw = f32::from_le_bytes([
                    r_bin[ro + k * 4],
                    r_bin[ro + k * 4 + 1],
                    r_bin[ro + k * 4 + 2],
                    r_bin[ro + k * 4 + 3],
                ]) as f64;
                max_pos_err = max_pos_err.max((deq - raw).abs());
            }
        }
        for k in 0..3 {
            assert_eq!(pos_acc["min"][k].as_u64(), Some(actual_min[k] as u64));
            assert_eq!(pos_acc["max"][k].as_u64(), Some(actual_max[k] as u64));
        }
        assert!(
            max_pos_err <= sc[0] + 1e-7,
            "{label}: vertex quantization error {max_pos_err} exceeds 1 step {}",
            sc[0]
        );

        // Verify NORMAL clamped [-127, 127], pad=0, bounded angular error
        let nrm_off = nrm_bv["byteOffset"].as_u64().unwrap() as usize;
        let rnrm_acc = &r_gltf["accessors"][r_gltf["meshes"][0]["primitives"][0]["attributes"]["NORMAL"].as_u64().unwrap() as usize];
        let rnrm_bv = &r_gltf["bufferViews"][rnrm_acc["bufferView"].as_u64().unwrap() as usize];
        let rnrm_off = rnrm_bv["byteOffset"].as_u64().unwrap() as usize;
        let mut max_ang_deg = 0.0f64;
        for vi in 0..count {
            let qo = nrm_off + vi * 4;
            let ro = rnrm_off + vi * 12;
            assert_eq!(q_bin[qo + 3], 0);
            let mut dq = [0.0f64; 3];
            let mut rf = [0.0f64; 3];
            for k in 0..3 {
                let sbyte = q_bin[qo + k] as i8;
                assert!((-127..=127).contains(&sbyte), "normal i8 out of [-127, 127]: {sbyte}");
                dq[k] = (sbyte as f64) / 127.0;
                rf[k] = f32::from_le_bytes([
                    r_bin[ro + k * 4],
                    r_bin[ro + k * 4 + 1],
                    r_bin[ro + k * 4 + 2],
                    r_bin[ro + k * 4 + 3],
                ]) as f64;
            }
            let dl = (dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2]).sqrt();
            let rl = (rf[0] * rf[0] + rf[1] * rf[1] + rf[2] * rf[2]).sqrt();
            let dot = ((dq[0] * rf[0] + dq[1] * rf[1] + dq[2] * rf[2]) / (dl * rl)).clamp(-1.0, 1.0);
            max_ang_deg = max_ang_deg.max(det_math::to_degrees(det_math::acos(dot)));
        }
        assert!(max_ang_deg < 1.5, "{label}: normal angular error too large: {max_ang_deg} deg");

        // Round-trip inspect/import of quantized GLB matches dimensions & volume
        let imported = read_glb_bytes_with_opts(&q_glb, None).unwrap();
        let inv_raw = MeshInvariants::compute(mesh);
        let inv_imp = MeshInvariants::compute(&imported);
        assert!(inv_imp.is_valid_solid());
        for k in 0..3 {
            assert!(
                (inv_imp.size[k] * 1000.0 - inv_raw.size[k]).abs() < 0.02,
                "{label} axis {k}: got {}mm vs {}mm",
                inv_imp.size[k] * 1000.0,
                inv_raw.size[k]
            );
        }
    }

    // Degenerate/ultra-thin mesh avoids 0.0 singular scale; scene quantization preserves hierarchy/translations
    let mut thin_flat = make_box(20.0, 10.0, 1.0, 1);
    for v in &mut thin_flat.verts {
        v.z = 0.0;
    }
    let thin_glb = write_glb_bytes_with_opts(&thin_flat, true, LengthUnit::M, true).unwrap();
    let (thin_gltf, _) = parse_glb(&thin_glb);
    let thin_sc = thin_gltf["nodes"][0]["scale"].as_array().unwrap();
    assert!(thin_sc.iter().all(|v| v.as_f64().unwrap() > 0.0));

    let a = Arc::new(make_box(10.0, 10.0, 10.0, 1));
    let b = Arc::new(make_cylinder(4.0, 12.0, 24, 2));
    let (s_glb, _) = write_scene_glb_bytes_with_opts(
        &[("box_a", &a, [0.0, 0.0, 0.0]), ("cyl_b", &b, [25.0, 0.0, 0.0])],
        true,
        LengthUnit::Mm,
        true,
    )
    .unwrap();
    let imp_scene = read_glb_bytes_with_opts(&s_glb, None).unwrap();
    let sinv = MeshInvariants::compute(&imp_scene);
    assert!((sinv.size[0] * 1000.0 - 34.0).abs() < 0.1, "scene size={:?}", sinv.size);
}

#[test]
fn test_khr_meshopt_compression_import_fast_fail_guard() {
    let json_bytes = br#"{"asset":{"version":"2.0"},"extensionsUsed":["KHR_meshopt_compression"],"extensionsRequired":["KHR_meshopt_compression"],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#;
    let mut padded = json_bytes.to_vec();
    while padded.len() % 4 != 0 {
        padded.push(b' ');
    }
    let total_len = 12 + 8 + padded.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(padded.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&padded);

    let err = read_glb_bytes_with_opts(&glb, None).unwrap_err();
    assert!(
        err.contains("KHR_meshopt_compression"),
        "expected fast-fail mentioning KHR_meshopt_compression before BIN read, got: {err}"
    );
}

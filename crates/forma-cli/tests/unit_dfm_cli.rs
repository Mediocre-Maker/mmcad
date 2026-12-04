use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn forma_bin() -> &'static str {
    env!("CARGO_BIN_EXE_forma")
}

fn run_forma(args: &[&str], stdin_src: &str) -> Output {
    let mut child = Command::new(forma_bin())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn forma binary");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(stdin_src.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("forma_cli_test_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn test_cli_unit_exports_across_all_units() {
    let dir = temp_dir("units");
    for (unit_flag, tmf_unit, step_marker, glb_x_m) in [
        ("mm", "millimeter", "SI_UNIT(.MILLI.,.METRE.)", 0.02),
        ("cm", "centimeter", "SI_UNIT(.CENTI.,.METRE.)", 0.2),
        ("m", "meter", "SI_UNIT($,.METRE.)", 20.0),
        ("in", "inch", "CONVERSION_BASED_UNIT('INCH'", 0.508),
    ] {
        let p_3mf = dir.join(format!("box_{unit_flag}.3mf"));
        let p_step = dir.join(format!("box_{unit_flag}.step"));
        let p_glb = dir.join(format!("box_{unit_flag}.glb"));
        let script = "b = box(20, 10, 5, z0=0)";

        let out_3mf = run_forma(&["eval", "--unit", unit_flag, "--out", p_3mf.to_str().unwrap()], script);
        assert!(out_3mf.status.success(), "3mf export failed: {}", String::from_utf8_lossy(&out_3mf.stderr));
        let tmf_bytes = std::fs::read(&p_3mf).unwrap();
        let tmf_txt = String::from_utf8_lossy(&tmf_bytes);
        assert!(tmf_txt.contains(&format!(r#"unit="{tmf_unit}""#)), "3MF missing unit={tmf_unit}");

        let out_step = run_forma(&["eval", "--unit", unit_flag, "--out", p_step.to_str().unwrap()], script);
        assert!(out_step.status.success());
        let step_txt = std::fs::read_to_string(&p_step).unwrap();
        assert!(step_txt.contains(step_marker), "STEP missing {step_marker}");

        let out_glb = run_forma(&["eval", "--unit", unit_flag, "--out", p_glb.to_str().unwrap()], script);
        assert!(out_glb.status.success());
        let glb_bytes = std::fs::read(&p_glb).unwrap();
        let jlen = u32::from_le_bytes([glb_bytes[12], glb_bytes[13], glb_bytes[14], glb_bytes[15]]) as usize;
        let gltf: serde_json::Value = serde_json::from_slice(&glb_bytes[20..20 + jlen]).unwrap();
        let min_x = gltf["accessors"][0]["min"][0].as_f64().unwrap();
        let max_x = gltf["accessors"][0]["max"][0].as_f64().unwrap();
        assert!(((max_x - min_x) - glb_x_m).abs() < 1e-4, "GLB X mismatch for {unit_flag}");
    }

    // Script `units("in")` sets export unit when --unit is omitted
    let p_script_in = dir.join("script_in.3mf");
    let out_script = run_forma(
        &["eval", "--json", "--out", p_script_in.to_str().unwrap()],
        "units(\"in\")\nb = box(2, 1, 0.5, z0=0)",
    );
    assert!(out_script.status.success());
    let j: serde_json::Value = serde_json::from_slice(&out_script.stdout).unwrap();
    assert_eq!(j["unit"].as_str(), Some("in"));
    let tmf_bytes = std::fs::read(&p_script_in).unwrap();
    assert!(String::from_utf8_lossy(&tmf_bytes).contains(r#"unit="inch""#));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_print_check_gates_and_json_output() {
    // 1. Printable enclosure passes (exit 0)
    let enc_script = "enc = box(60, 40, 25, z0=0) | bevel(vertical, 3, segs=3) | shell(2.0, open_top=true)";
    let pass_out = run_forma(&["eval", "--print-check", "--json"], enc_script);
    assert_eq!(pass_out.status.code(), Some(0), "stdout={}", String::from_utf8_lossy(&pass_out.stdout));
    let pj: serde_json::Value = serde_json::from_slice(&pass_out.stdout).unwrap();
    assert_eq!(pj["ok"].as_bool(), Some(true));
    assert_eq!(pj["exit_code"].as_i64(), Some(0));
    assert_eq!(pj["print_check"]["pass"].as_bool(), Some(true));

    // Human-readable output includes DFM [PASS
    let text_out = run_forma(&["eval", "--print-check"], enc_script);
    assert_eq!(text_out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&text_out.stdout).contains("DFM [PASS"));

    // 2. Thin wall (< 0.8 mm) fails with exit 2
    let thin_out = run_forma(&["eval", "--print-check", "--json"], "w = box(20, 20, 0.5, z0=0)");
    assert_eq!(thin_out.status.code(), Some(2));
    let tj: serde_json::Value = serde_json::from_slice(&thin_out.stdout).unwrap();
    assert_eq!(tj["ok"].as_bool(), Some(false));
    assert_eq!(tj["exit_code"].as_i64(), Some(2));
    assert_eq!(tj["print_check"]["pass"].as_bool(), Some(false));
    assert_eq!(tj["print_check"]["min_wall_ok"].as_bool(), Some(false));

    // 3. Floating shell fails with exit 2
    let float_script = "a = box(20, 20, 10, z0=0) | add(box(10, 10, 10, z0=25))";
    let float_out = run_forma(&["eval", "--print-check", "--json"], float_script);
    assert_eq!(float_out.status.code(), Some(2));
    let fj: serde_json::Value = serde_json::from_slice(&float_out.stdout).unwrap();
    assert_eq!(fj["exit_code"].as_i64(), Some(2));
    assert_eq!(fj["print_check"]["floating_shells"].as_u64(), Some(1));

    // 4. Overlapping shells under --no-strict still blocked by --print-check (exit 2)
    let overlap_script = "b = box(10, 10, 10, z0=0) | array(2, (5, 0, 0), union=false)";
    let ov_out = run_forma(&["eval", "--no-strict", "--print-check", "--json"], overlap_script);
    assert_eq!(ov_out.status.code(), Some(2));
    let oj: serde_json::Value = serde_json::from_slice(&ov_out.stdout).unwrap();
    assert_eq!(oj["exit_code"].as_i64(), Some(2));
    assert_eq!(oj["print_check"]["overlapping_shells"].as_bool(), Some(true));

    // 5. Overhang emits warning while keeping exit 0
    let overhang_script = "t = box(10, 10, 20, z0=0) | add(box(30, 10, 5, z0=19.8))";
    let oh_out = run_forma(&["eval", "--print-check", "--json"], overhang_script);
    assert_eq!(oh_out.status.code(), Some(0));
    let ohj: serde_json::Value = serde_json::from_slice(&oh_out.stdout).unwrap();
    assert_eq!(ohj["print_check"]["pass"].as_bool(), Some(true));
    assert_eq!(ohj["print_check"]["overhang_warning"].as_bool(), Some(true));

    // 6. Optional --bed check
    let bed_fail = run_forma(
        &["eval", "--print-check", "--bed", "256x256x256", "--json"],
        "big = box(300, 50, 20, z0=0)",
    );
    assert_eq!(bed_fail.status.code(), Some(2));
    let bfj: serde_json::Value = serde_json::from_slice(&bed_fail.stdout).unwrap();
    assert_eq!(bfj["exit_code"].as_i64(), Some(2));
    assert_eq!(bfj["print_check"]["bed_fit"].as_bool(), Some(false));

    let bed_ok = run_forma(
        &["eval", "--print-check", "--bed", "256x256x256", "--json"],
        "fit = box(200, 50, 20, z0=0)",
    );
    assert_eq!(bed_ok.status.code(), Some(0));
    let boj: serde_json::Value = serde_json::from_slice(&bed_ok.stdout).unwrap();
    assert_eq!(boj["exit_code"].as_i64(), Some(0));
    assert_eq!(boj["print_check"]["bed_fit"].as_bool(), Some(true));
}

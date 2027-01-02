use std::io::Write;
use std::process::{Command, Stdio};

fn mmcad_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mmcad")
}

fn run_cli(args: &[&str], stdin_data: Option<&str>) -> std::process::Output {
    let mut cmd = Command::new(mmcad_bin());
    cmd.args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if stdin_data.is_some() {
        cmd.stdin(Stdio::piped());
    }
    let mut child = cmd.spawn().expect("spawn mmcad");
    if let Some(data) = stdin_data {
        child.stdin.as_mut().unwrap().write_all(data.as_bytes()).unwrap();
    }
    child.wait_with_output().unwrap()
}

#[test]
fn test_issue44_cli_spec_gbnf_and_eval_exit_codes() {
    let spec_out = run_cli(&["spec"], None);
    assert!(spec_out.status.success());
    let spec_txt = String::from_utf8(spec_out.stdout).unwrap();
    assert!(spec_txt.contains("station_loft(") && spec_txt.contains("weld(") && spec_txt.contains("hem("));

    let topic_out = run_cli(&["spec", "--topic", "model"], None);
    assert!(topic_out.status.success());
    let topic_txt = String::from_utf8(topic_out.stdout).unwrap();
    assert!(topic_txt.contains("Fritsch-Carlson") && topic_txt.contains("RMF"));

    let json_spec = run_cli(&["spec", "--json"], None);
    assert!(json_spec.status.success());
    let parsed: serde_json::Value = serde_json::from_slice(&json_spec.stdout).unwrap();
    let topics = parsed["topics"].as_array().unwrap();
    assert!(topics.iter().any(|t| t == "model"));

    let gbnf_out = run_cli(&["spec", "--gbnf"], None);
    assert!(gbnf_out.status.success());
    let gbnf_txt = String::from_utf8(gbnf_out.stdout).unwrap();
    for tok in ["\"station_loft\"", "\"ring_of\"", "\"weld\"", "\"hem\"", "\"folds\""] {
        assert!(gbnf_txt.contains(tok), "GBNF missing {tok}");
    }

    // Valid strict weld exits 0.
    let ok_script = r#"
torso = station_loft([(84,15,9,10.5,2.2),(102,13,9,8.5,2.3),(126,16.5,11.5,10.5,2.5),(142,12,6.5,8.5),(146,6.2,5.6,6.6)], open="end")
neck  = station_loft([(146,6.2,5.6,6.6),(152,5.6,5.4,6)], start_ring=ring_of(torso,"end"))
body  = weld([torso, neck])
"#;
    let ok_out = run_cli(&["eval", "--strict", "--json"], Some(ok_script));
    assert_eq!(ok_out.status.code(), Some(0), "stdout={}", String::from_utf8_lossy(&ok_out.stdout));
    let ok_json: serde_json::Value = serde_json::from_slice(&ok_out.stdout).unwrap();
    assert_eq!(ok_json["ok"], true);
    assert_eq!(ok_json["parts"]["body"]["watertight"], true);
    assert_eq!(ok_json["parts"]["body"]["boundary_edges"], 0);
    assert_eq!(ok_json["parts"]["body"]["non_manifold_edges"], 0);

    // Mismatched ring count exits 1 with clear error.
    let mismatch_script = r#"
a = station_loft([(0,10,8,8,2),(20,8,6,6,2)], segs=32, open="end")
b = station_loft([(20,8,6,6,2),(30,6,5,5,2)], segs=24, open="start")
c = weld([a, b])
"#;
    let bad_out = run_cli(&["eval", "--strict", "--json"], Some(mismatch_script));
    assert_eq!(bad_out.status.code(), Some(1));
    let bad_json: serde_json::Value = serde_json::from_slice(&bad_out.stdout).unwrap();
    assert!(bad_json["error"].as_str().unwrap().contains("count mismatch"));

    // Unwelded open loft under --strict exits 2 (invariant violation).
    let open_script = r#"open_tube = station_loft([(0,10,8,8,2),(20,8,6,6,2)], open="end")"#;
    let open_out = run_cli(&["eval", "--strict", "--json"], Some(open_script));
    assert_eq!(open_out.status.code(), Some(2));
}

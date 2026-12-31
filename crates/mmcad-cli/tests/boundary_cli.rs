use std::fs::File;
use std::io::Write;
use std::process::{Command, Stdio};

fn mmcad_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mmcad")
}

#[test]
fn test_cli_rejects_oversized_stdin_and_mesh_file() {
    // 1. Oversized stdin script (> 4 MiB) exits 1 with valid single-line JSON error
    let mut child = Command::new(mmcad_bin())
        .args(["eval", "--json", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mmcad");
    let payload = vec![b'#'; 4 * 1024 * 1024 + 16];
    let _ = child.stdin.as_mut().unwrap().write_all(&payload);
    drop(child.stdin.take());
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    let txt = String::from_utf8(out.stdout).unwrap();
    let j: serde_json::Value = serde_json::from_str(txt.trim()).unwrap();
    assert_eq!(j["ok"], false);
    assert_eq!(j["exit_code"], 1);
    assert!(j["error"].as_str().unwrap().contains("exceeds max size"));

    // 2. Oversized mesh file (> 32 MiB sparse file) rejected before unbounded read
    let dir = std::env::temp_dir().join(format!("mmcad_bound_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let big_obj = dir.join("huge.obj");
    let f = File::create(&big_obj).unwrap();
    f.set_len(32 * 1024 * 1024 + 64).unwrap();
    drop(f);

    let out2 = Command::new(mmcad_bin())
        .args(["inspect", big_obj.to_str().unwrap(), "--json"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(out2.status.code(), Some(1));
    let txt2 = String::from_utf8(out2.stdout).unwrap();
    let j2: serde_json::Value = serde_json::from_str(txt2.trim()).unwrap();
    assert_eq!(j2["ok"], false);
    assert_eq!(j2["exit_code"], 1);
    assert!(j2["error"].as_str().unwrap().contains("exceeds max size"));

    // 3. Empty output path rejected deterministically
    let out3 = Command::new(mmcad_bin())
        .args(["eval", "-e", "b = box(1,1,1)", "--out", "", "--json"])
        .output()
        .unwrap();
    assert_eq!(out3.status.code(), Some(1));
    let j3: serde_json::Value =
        serde_json::from_str(String::from_utf8(out3.stdout).unwrap().trim()).unwrap();
    assert_eq!(j3["ok"], false);
    assert!(j3["error"].as_str().unwrap().contains("must not be empty"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_help_json_and_no_strict_overflow() {
    let out_help = Command::new(mmcad_bin())
        .args(["eval", "--help", "--json"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(out_help.status.code(), Some(0));
    let help_txt = String::from_utf8(out_help.stdout).unwrap();
    assert_eq!(help_txt.trim().lines().count(), 1);
    let help_json: serde_json::Value = serde_json::from_str(help_txt.trim()).unwrap();
    assert!(help_json.is_object());

    let out_ovf = Command::new(mmcad_bin())
        .args([
            "eval",
            "--no-strict",
            "--json",
            "-e",
            "b = box(1,1,1) | move(1e308,0,0) | move(1e308,0,0)",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(out_ovf.status.code(), Some(1));
    let ovf_txt = String::from_utf8(out_ovf.stdout).unwrap();
    assert_eq!(ovf_txt.trim().lines().count(), 1);
    let ovf_json: serde_json::Value = serde_json::from_str(ovf_txt.trim()).unwrap();
    assert_eq!(ovf_json["ok"], false);
    assert_eq!(ovf_json["exit_code"], 1);
}

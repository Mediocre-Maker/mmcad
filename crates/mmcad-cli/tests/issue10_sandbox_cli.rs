use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn mmcad_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mmcad")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mmcad_i10_cli_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(mmcad_bin())
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("run mmcad")
}

fn parse_single_json(out: &Output) -> Value {
    let txt = String::from_utf8(out.stdout.clone()).unwrap();
    let trimmed = txt.trim();
    assert!(!trimmed.contains('\n'), "expected single JSON line, got:\n{txt}");
    serde_json::from_str(trimmed).unwrap_or_else(|e| panic!("invalid JSON ({e}): {txt}"))
}

#[test]
fn test_issue10_cli_no_fs_and_allow_import_dir_sandbox() {
    let base = temp_dir("sandbox");
    let allow_dir = base.join("a");
    let spoof_dir = base.join("ab");
    std::fs::create_dir_all(&allow_dir).unwrap();
    std::fs::create_dir_all(&spoof_dir).unwrap();

    let ok_glb = allow_dir.join("ok.glb");
    let secret_glb = spoof_dir.join("secret.glb");
    assert_eq!(
        run_cli(&["eval", "-e", "p = box(10, 10, 10, z0=0)", "--out", ok_glb.to_str().unwrap()])
            .status
            .code(),
        Some(0)
    );
    assert_eq!(
        run_cli(&["eval", "-e", "p = box(10, 10, 10, z0=0)", "--out", secret_glb.to_str().unwrap()])
            .status
            .code(),
        Some(0)
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink(&secret_glb, allow_dir.join("link_escape.glb")).unwrap();
        symlink(spoof_dir.join("missing.glb"), allow_dir.join("broken_escape.glb")).unwrap();
    }

    // 1. schema --json and --help advertise --no-fs and --allow-import-dir
    let schema = parse_single_json(&run_cli(&["schema", "--json"]));
    for cmd_name in ["eval", "check", "render", "draw"] {
        let cmd = schema["commands"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == cmd_name)
            .unwrap();
        let flags: Vec<&str> = cmd["flags"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["name"].as_str().unwrap())
            .collect();
        assert!(flags.contains(&"--no-fs"), "{cmd_name} missing --no-fs");
        assert!(flags.contains(&"--allow-import-dir"), "{cmd_name} missing --allow-import-dir");
    }
    let help = String::from_utf8(run_cli(&["--help"]).stdout).unwrap();
    assert!(help.contains("--no-fs") && help.contains("--allow-import-dir"));

    // 2. --no-fs blocks load() and load(..., preserve_scene=true) with exit 1 across subcommands
    let load_expr = format!("p = load(\"{}\")", ok_glb.display());
    let scene_load_expr = format!("load(\"{}\", preserve_scene=true)", ok_glb.display());
    let out_png = base.join("p.png");
    let out_svg = base.join("p.svg");
    for args in [
        vec!["eval", "--no-fs", "-e", &load_expr, "--json"],
        vec!["eval", "--no-fs", "-e", &scene_load_expr, "--json"],
        vec!["eval", "--no-fs", "--variant", "x=1", "-e", &format!("x = 1\n{load_expr}"), "--json"],
        vec!["check", "--no-fs", "-e", &load_expr, "--json"],
        vec!["render", "--no-fs", "-e", &load_expr, "--out", out_png.to_str().unwrap(), "--json"],
        vec!["draw", "--no-fs", "-e", &load_expr, "--out", out_svg.to_str().unwrap(), "--json"],
    ] {
        let r = run_cli(&args);
        assert_eq!(r.status.code(), Some(1), "args={args:?}");
        let j = parse_single_json(&r);
        assert_eq!(j["ok"], false);
        assert_eq!(j["exit_code"], 1);
    }

    // --batch obeys --no-fs
    let manifest = base.join("batch.json");
    std::fs::write(
        &manifest,
        serde_json::json!([{"name": "b1", "code": load_expr}]).to_string(),
    )
    .unwrap();
    let rb = run_cli(&["eval", "--no-fs", "--batch", manifest.to_str().unwrap()]);
    assert_eq!(rb.status.code(), Some(1));
    assert!(parse_single_json(&rb)["error"].as_str().unwrap().contains("--no-fs"));

    // 3. --no-fs strictly overrides --allow-import-dir in BOTH flag orders
    for args in [
        vec!["eval", "--no-fs", "--allow-import-dir", allow_dir.to_str().unwrap(), "-e", &load_expr, "--json"],
        vec!["eval", "--allow-import-dir", allow_dir.to_str().unwrap(), "--no-fs", "-e", &load_expr, "--json"],
    ] {
        let r = run_cli(&args);
        assert_eq!(r.status.code(), Some(1));
        assert!(parse_single_json(&r)["error"].as_str().unwrap().contains("--no-fs"));
    }

    // 4. --allow-import-dir allows in-dir relative and absolute imports
    let ok_abs = run_cli(&[
        "eval",
        "--allow-import-dir",
        allow_dir.to_str().unwrap(),
        "-e",
        &load_expr,
        "--json",
    ]);
    assert_eq!(ok_abs.status.code(), Some(0), "stdout={}", String::from_utf8_lossy(&ok_abs.stdout));
    let ok_rel = run_cli(&[
        "eval",
        "--allow-import-dir",
        allow_dir.to_str().unwrap(),
        "-e",
        "p = load(\"ok.glb\")",
        "--json",
    ]);
    assert_eq!(ok_rel.status.code(), Some(0));

    // 5. --allow-import-dir blocks escapes, prefix spoofing (/tmp/a vs /tmp/ab), symlinks, and missing dir
    for bad_expr in [
        format!("p = load(\"{}\")", secret_glb.display()),
        "p = load(\"../ab/secret.glb\")".to_string(),
        "p = load(\"link_escape.glb\")".to_string(),
        "p = load(\"broken_escape.glb\")".to_string(),
    ] {
        let r = run_cli(&[
            "eval",
            "--allow-import-dir",
            allow_dir.to_str().unwrap(),
            "-e",
            &bad_expr,
            "--json",
        ]);
        assert_eq!(r.status.code(), Some(1), "bad_expr={bad_expr}");
        let j = parse_single_json(&r);
        assert!(j["error"].as_str().unwrap().contains("sandbox violation"), "j={j}");
    }

    // Invalid --allow-import-dir fails closed with exit 1
    for bad_dir in [base.join("missing").to_str().unwrap(), ok_glb.to_str().unwrap(), ""] {
        let r = run_cli(&["eval", "--allow-import-dir", bad_dir, "-e", "p = box(1,1,1)", "--json"]);
        assert_eq!(r.status.code(), Some(1));
        assert_eq!(parse_single_json(&r)["ok"], false);
    }

    // NON-BLOCKING-1: missing plain relative file under --allow-import-dir from outside cwd reports ENOENT, not sandbox violation
    let outside_cwd = base.join("outside_cwd");
    std::fs::create_dir_all(&outside_cwd).unwrap();
    let missing_rel = Command::new(mmcad_bin())
        .current_dir(&outside_cwd)
        .args([
            "eval",
            "--allow-import-dir",
            allow_dir.to_str().unwrap(),
            "-e",
            "p = load(\"does_not_exist.glb\")",
            "--json",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("run mmcad missing rel");
    assert_eq!(missing_rel.status.code(), Some(1));
    let mr_err = parse_single_json(&missing_rel)["error"].as_str().unwrap().to_string();
    assert!(mr_err.contains("No such file or directory"), "mr_err={mr_err}");
    assert!(!mr_err.contains("sandbox violation"), "mr_err={mr_err}");

    let esc_missing = Command::new(mmcad_bin())
        .current_dir(&outside_cwd)
        .args([
            "eval",
            "--allow-import-dir",
            allow_dir.to_str().unwrap(),
            "-e",
            "p = load(\"../outside_missing.glb\")",
            "--json",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("run mmcad esc missing");
    assert_eq!(esc_missing.status.code(), Some(1));
    assert!(parse_single_json(&esc_missing)["error"].as_str().unwrap().contains("sandbox violation"));

    // BLOCKING-1: ancestor-spine bounce symlink read escape fails closed; symlinked --allow-import-dir stays allowed
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let ext_read_link = base.join("ext_read_link");
        symlink(&ok_glb, &ext_read_link).unwrap();
        symlink(&ext_read_link, allow_dir.join("bounce_anc_read.glb")).unwrap();
        let rb = run_cli(&[
            "eval",
            "--allow-import-dir",
            allow_dir.to_str().unwrap(),
            "-e",
            "p = load(\"bounce_anc_read.glb\")",
            "--json",
        ]);
        assert_eq!(rb.status.code(), Some(1));
        assert!(
            parse_single_json(&rb)["error"].as_str().unwrap().contains("sandbox violation"),
            "stdout={}",
            String::from_utf8_lossy(&rb.stdout)
        );

        let sym_root = base.join("sym_allow_root");
        symlink(&allow_dir, &sym_root).unwrap();
        let rs = run_cli(&[
            "eval",
            "--allow-import-dir",
            sym_root.to_str().unwrap(),
            "-e",
            "p = load(\"ok.glb\")",
            "--json",
        ]);
        assert_eq!(rs.status.code(), Some(0), "stdout={}", String::from_utf8_lossy(&rs.stdout));
    }

    let _ = std::fs::remove_dir_all(&base);
}

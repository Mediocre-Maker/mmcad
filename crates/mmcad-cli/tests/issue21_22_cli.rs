use mmcad_core::export::write_step_bytes;
use mmcad_core::math::Vec3;
use mmcad_core::primitives::make_box;
use mmcad_core::Scene;
use serde_json::Value;
use std::io::Read;
use std::process::{Command, Output, Stdio};

fn mmcad_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mmcad")
}

fn run_mmcad(args: &[&str]) -> Output {
    Command::new(mmcad_bin())
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("run mmcad")
}

fn parse_single_json(out: &Output) -> Value {
    let s = String::from_utf8(out.stdout.clone()).expect("utf8 stdout");
    let trimmed = s.trim();
    assert_eq!(trimmed.lines().count(), 1, "expected 1 JSON line, got: {s}");
    serde_json::from_str(trimmed).expect("valid JSON stdout")
}

#[test]
fn test_issue21_4_unknown_kwargs_reserved_names_and_all_assignment() {
    // 1. Unknown keyword arguments rejected across primitives, pipe ops, and assert()
    for expr in [
        "b = box(2, 2, 2, bogus=1)",
        "b = box(2, 2, 2) | bevel(vertical, 0.2, boguss=1)",
        "b = bevel(box(2, 2, 2), vertical, 0.2, bad_kw=3)",
        "assert(1 == 1, bogus=\"nope\")",
    ] {
        let out = run_mmcad(&["eval", "--json", "-e", expr]);
        assert_eq!(out.status.code(), Some(1), "expr={expr}");
        let j = parse_single_json(&out);
        assert_eq!(j["ok"], false);
        assert!(
            j["error"].as_str().unwrap_or("").contains("unknown keyword"),
            "expr={expr}, err={}",
            j["error"]
        );
    }

    // 2. Reserved names and `all` assignment edge cases in Pipe and Compact
    for (dialect, expr) in [
        ("pipe", "pi = box(1, 1, 1)"),
        ("pipe", "all = box(1, 1, 1)"),
        ("pipe", "a = box(1, 1, 1)\nresult = all"),
        ("pipe", "all"),
        ("compact", "box pi 1 1 1"),
        ("compact", "new all box 1 1 1"),
    ] {
        let out = run_mmcad(&["eval", "--dialect", dialect, "--json", "-e", expr]);
        assert_eq!(out.status.code(), Some(1), "dialect={dialect} expr={expr}");
        let j = parse_single_json(&out);
        assert_eq!(j["ok"], false);
    }

    // 3. Valid uses of `pi`, bare selector `all`, and quoted `"all"` continue to work
    for expr in [
        "p = cyl(2 * pi / 4, 3)",
        "p = box(2, 2, 2) | bevel(all, 0.1)",
        "sel = \"all\"\np = box(2, 2, 2) | bevel(sel, 0.1)",
    ] {
        let out = run_mmcad(&["eval", "--strict", "--json", "-e", expr]);
        assert_eq!(out.status.code(), Some(0), "expr={expr}, out={:?}", String::from_utf8_lossy(&out.stdout));
    }
}

#[test]
fn test_issue21_4_strict_exit_code_2_across_commands_and_modes() {
    let dir = std::env::temp_dir().join(format!("mmcad_i21_cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let overlap_script = "p = array(box(2,2,2), count=2, step=(1,0,0), union=false)";
    let trap_script = "p = box(10,10,10) | color(255, 0, 0)";
    let empty_script = "_tmp = box(10,10,10)";

    // eval / check / lint / render / draw in both human and --json modes
    for (idx, script) in [overlap_script, trap_script, empty_script].iter().enumerate() {
        for as_json in [false, true] {
            let png = dir.join(format!("r_{idx}_{as_json}.png"));
            let svg = dir.join(format!("d_{idx}_{as_json}.svg"));
            let cmds: Vec<Vec<String>> = vec![
                vec!["eval".into(), "--strict".into(), "-e".into(), (*script).into()],
                vec!["check".into(), "--strict".into(), "-e".into(), (*script).into()],
                vec!["lint".into(), "--strict".into(), "-e".into(), (*script).into()],
                vec![
                    "render".into(),
                    "--strict".into(),
                    "-e".into(),
                    (*script).into(),
                    "--out".into(),
                    png.to_string_lossy().into_owned(),
                ],
                vec![
                    "draw".into(),
                    "--strict".into(),
                    "-e".into(),
                    (*script).into(),
                    "--out".into(),
                    svg.to_string_lossy().into_owned(),
                ],
            ];
            for mut cmd in cmds {
                if as_json {
                    cmd.push("--json".into());
                }
                let refs: Vec<&str> = cmd.iter().map(String::as_str).collect();
                let out = run_mmcad(&refs);
                assert_eq!(
                    out.status.code(),
                    Some(2),
                    "expected exit 2 for cmd={refs:?}, stdout={}, stderr={}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                if as_json {
                    let j = parse_single_json(&out);
                    assert_eq!(j["ok"], false);
                    assert_eq!(j["exit_code"], 2);
                }
            }
        }
    }

    // inspect --strict catches overlapping two-shell GLB in both human and --json modes
    let mut ov = make_box(2.0, 2.0, 2.0, 1);
    let mut ov2 = make_box(2.0, 2.0, 2.0, 2);
    ov2.translate(Vec3::new(1.0, 0.0, 0.0));
    ov.append_mesh(&ov2);
    let mut scene = Scene::new();
    scene.strict_manifold = false;
    scene.set_part("ov", ov).unwrap();
    let glb_path = dir.join("overlapping.glb");
    scene.export(&glb_path, Some("ov")).unwrap();

    for as_json in [false, true] {
        let mut args = vec!["inspect", glb_path.to_str().unwrap(), "--strict"];
        if as_json {
            args.push("--json");
        }
        let out = run_mmcad(&args);
        assert_eq!(out.status.code(), Some(2), "inspect --strict json={as_json}");
        if as_json {
            let j = parse_single_json(&out);
            assert_eq!(j["ok"], false);
            assert_eq!(j["exit_code"], 2);
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_issue21_4_stdout_broken_pipe_exits_cleanly_without_panic() {
    for args in [
        &["spec"][..],
        &["schema", "--json"][..],
        &["eval", "-e", "b = box(1, 1, 1)"][..],
    ] {
        let mut child = Command::new(mmcad_bin())
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn mmcad");
        // Drop stdout read end immediately (or after 1 byte) to trigger EPIPE.
        if let Some(mut stdout) = child.stdout.take() {
            let mut one = [0u8; 1];
            let _ = stdout.read(&mut one);
        }
        let out = child.wait_with_output().expect("wait mmcad");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("panicked") && !stderr.contains("Broken pipe"),
            "unexpected panic/EPIPE stderr for {args:?}: {stderr}"
        );
        assert_eq!(
            out.status.code(),
            Some(0),
            "expected clean exit 0 on BrokenPipe for {args:?}, stderr={stderr}"
        );
    }
}

#[test]
fn test_issue21_5_cli_schema_import_formats_and_step_rejection() {
    // 1. schema --json exposes exact 4 public import formats (no .step/.stp)
    let schema_out = run_mmcad(&["schema", "--json"]);
    assert_eq!(schema_out.status.code(), Some(0));
    let sj = parse_single_json(&schema_out);
    let fmts: Vec<&str> = sj["import_formats"]
        .as_array()
        .expect("import_formats array")
        .iter()
        .map(|v| v.as_str().expect("string format"))
        .collect();
    assert_eq!(fmts, vec!["glb", "3mf", "stl", "obj"]);

    // 2. inspect cleanly rejects .step inputs (valid and malicious B-spline) with exit code 1
    let dir = std::env::temp_dir().join(format!("mmcad_i21_step_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let good_path = dir.join("box.step");
    let step_bytes = write_step_bytes(&make_box(10.0, 20.0, 5.0, 1)).unwrap();
    std::fs::write(&good_path, step_bytes).unwrap();
    let bad_path = dir.join("evil.step");
    let bad_step = "\
        ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n\
        #1=CARTESIAN_POINT('',(0.0,0.0,0.0));\n\
        #2=B_SPLINE_SURFACE_WITH_KNOTS('',2,2,((#1,#1,#1),(#1,#1,#1),(#1,#1,#1)),.UNSPECIFIED.,.F.,.F.,.F.,(2147483647,2147483647),(3,3),(0.0,1.0),(0.0,1.0),.UNSPECIFIED.);\n\
        ENDSEC;\nEND-ISO-10303-21;\n";
    std::fs::write(&bad_path, bad_step).unwrap();

    for path in [&good_path, &bad_path] {
        let out = run_mmcad(&["inspect", path.to_str().unwrap(), "--json"]);
        assert_eq!(out.status.code(), Some(1), "path={}", path.display());
        let j = parse_single_json(&out);
        assert_eq!(j["ok"], false);
        assert_eq!(j["exit_code"], 1);
        assert!(
            j["error"]
                .as_str()
                .unwrap_or("")
                .contains("unsupported import extension"),
            "err={}",
            j["error"]
        );
    }

    // 3. eval import("part.step") cleanly fails with exit code 1
    let imp_expr = format!("p = import(\"{}\")", good_path.to_string_lossy().replace('\\', "/"));
    let imp_out = run_mmcad(&["eval", "--json", "-e", &imp_expr]);
    assert_eq!(imp_out.status.code(), Some(1));
    let ij = parse_single_json(&imp_out);
    assert_eq!(ij["ok"], false);
    assert_eq!(ij["exit_code"], 1);
    assert!(
        ij["error"]
            .as_str()
            .unwrap_or("")
            .contains("unsupported import extension"),
        "err={}",
        ij["error"]
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_issue22_cli_shell_inset_revolve_loft_strict() {
    let cases = [
        ("sphere_open", "p = sphere(10) | shell(1.5, open_top=true)", 1i64, 0i64),
        ("hcyl_open", "p = cyl(10, 20, axis=\"x\") | shell(1.5, open_top=true)", 1, 0),
        ("rev_annular", "p = revolve([(2,0),(4,0),(4,5),(2,5)], segs=48)", 1, 1),
        (
            "loft_sharp",
            "p = loft([(0,[(-10,-5),(10,-5),(10,5),(-10,5)]),(10,[(-10,-5),(10,-5),(10,5),(-10,5)])], segs=20)",
            1,
            0,
        ),
    ];
    for (name, expr, exp_comp, exp_genus) in cases {
        let out = run_mmcad(&["eval", "--strict", "--json", "-e", expr]);
        assert_eq!(out.status.code(), Some(0), "{name}: {}", String::from_utf8_lossy(&out.stdout));
        let j = parse_single_json(&out);
        assert_eq!(j["parts"]["p"]["components"].as_i64(), Some(exp_comp), "{name}");
        assert_eq!(j["parts"]["p"]["genus"].as_i64(), Some(exp_genus), "{name}");
        if name == "loft_sharp" {
            let vol = j["parts"]["p"]["volume"].as_f64().unwrap();
            assert!((vol - 2000.0).abs() < 1e-4, "loft_sharp vol={vol}");
        }
    }
}

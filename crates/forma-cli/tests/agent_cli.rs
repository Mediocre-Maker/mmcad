use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn mmcad_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mmcad")
}

fn forma_bin() -> &'static str {
    env!("CARGO_BIN_EXE_forma")
}

fn run_bin(bin: &str, args: &[&str]) -> Output {
    Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn CLI binary")
        .wait_with_output()
        .unwrap()
}

fn parse_single_json_stdout(out: &Output) -> serde_json::Value {
    let text = String::from_utf8(out.stdout.clone()).expect("stdout must be UTF-8");
    let trimmed = text.trim();
    assert!(
        !trimmed.contains('\n'),
        "under --json, stdout must be exactly one JSON line, got:\n{text}"
    );
    serde_json::from_str(trimmed).unwrap_or_else(|e| {
        panic!("stdout is not valid JSON ({e}):\n{text}\nstderr={}", String::from_utf8_lossy(&out.stderr))
    })
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mmcad_agent_cli_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn test_mmcad_schema_version_and_spec_json() {
    // 1. mmcad schema --json
    let out = run_bin(mmcad_bin(), &["schema", "--json"]);
    assert_eq!(out.status.code(), Some(0));
    let j = parse_single_json_stdout(&out);
    assert_eq!(j["ok"].as_bool(), Some(true));
    assert_eq!(j["exit_code"].as_i64(), Some(0));
    assert_eq!(j["tool"].as_str(), Some("mmcad"));
    assert_eq!(j["license"].as_str(), Some("MIT"));
    assert_eq!(j["exit_codes"]["0"].is_string(), true);
    assert_eq!(j["exit_codes"]["1"].is_string(), true);
    assert_eq!(j["exit_codes"]["2"].is_string(), true);

    let cmds: Vec<&str> = j["commands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    for expected in ["schema", "eval", "check", "inspect", "render", "draw", "spec", "version"] {
        assert!(cmds.contains(&expected), "schema missing command '{expected}'");
    }
    let imp_fmts: Vec<&str> = j["import_formats"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(imp_fmts.contains(&"3mf") && imp_fmts.contains(&"glb"));

    // 2. mmcad version --json & forma parity
    let ver = run_bin(mmcad_bin(), &["version", "--json"]);
    assert_eq!(ver.status.code(), Some(0));
    let vj = parse_single_json_stdout(&ver);
    assert_eq!(vj["ok"].as_bool(), Some(true));
    assert_eq!(vj["tool"].as_str(), Some("mmcad"));
    assert_eq!(vj["binary"].as_str(), Some("mmcad"));

    let forma_ver = run_bin(forma_bin(), &["version", "--json"]);
    assert_eq!(forma_ver.status.code(), Some(0));
    let fvj = parse_single_json_stdout(&forma_ver);
    assert_eq!(fvj["binary"].as_str(), Some("forma"));

    // 3. mmcad spec --json
    let spec_out = run_bin(mmcad_bin(), &["spec", "--json"]);
    assert_eq!(spec_out.status.code(), Some(0));
    let sj = parse_single_json_stdout(&spec_out);
    assert_eq!(sj["ok"].as_bool(), Some(true));
    assert_eq!(sj["dialect"].as_str(), Some("pipe"));
    assert_eq!(sj["format"].as_str(), Some("text"));
    assert!(sj["spec"].as_str().unwrap().contains("Forma-Pipe"));

    let gbnf_out = run_bin(mmcad_bin(), &["spec", "--gbnf", "--json"]);
    assert_eq!(gbnf_out.status.code(), Some(0));
    let gj = parse_single_json_stdout(&gbnf_out);
    assert_eq!(gj["format"].as_str(), Some("gbnf"));
    let gbnf_txt = gj["spec"].as_str().unwrap();
    assert!(gbnf_txt.contains("root") && gbnf_txt.contains("::="));

    let bad_topic = run_bin(mmcad_bin(), &["spec", "--topic", "nonexistent", "--json"]);
    assert_eq!(bad_topic.status.code(), Some(1));
    let btj = parse_single_json_stdout(&bad_topic);
    assert_eq!(btj["ok"].as_bool(), Some(false));
    assert_eq!(btj["exit_code"].as_i64(), Some(1));
}

#[test]
fn test_mmcad_eval_check_render_draw_and_exit_codes() {
    let dir = temp_dir("eval_check");
    let glb = dir.join("inline.glb");
    let png = dir.join("preview.png");
    let svg = dir.join("blueprint.svg");

    // 1. mmcad eval -e ... --json --out ...
    let ev = run_bin(
        mmcad_bin(),
        &[
            "eval",
            "-e",
            "p = box(20, 20, 10, z0=0) | bevel(vertical, 2, segs=2)",
            "--out",
            glb.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(ev.status.code(), Some(0));
    let ej = parse_single_json_stdout(&ev);
    assert_eq!(ej["ok"].as_bool(), Some(true));
    assert_eq!(ej["exit_code"].as_i64(), Some(0));
    assert!(std::fs::metadata(&glb).unwrap().len() > 200);

    // 2. Combining -e with file path -> exit 1 + valid single JSON stdout
    let conflict = run_bin(
        mmcad_bin(),
        &["eval", "-e", "b = box(1,1,1)", "other.forma", "--json"],
    );
    assert_eq!(conflict.status.code(), Some(1));
    let cj = parse_single_json_stdout(&conflict);
    assert_eq!(cj["ok"].as_bool(), Some(false));
    assert_eq!(cj["exit_code"].as_i64(), Some(1));

    // Unknown subcommand & unknown flag -> exit 1 + valid single JSON stdout
    let unk_cmd = run_bin(mmcad_bin(), &["boguscmd", "--json"]);
    assert_eq!(unk_cmd.status.code(), Some(1));
    assert_eq!(parse_single_json_stdout(&unk_cmd)["exit_code"].as_i64(), Some(1));

    let unk_flag = run_bin(mmcad_bin(), &["eval", "-e", "b = box(1,1,1)", "--bogus", "--json"]);
    assert_eq!(unk_flag.status.code(), Some(1));
    assert_eq!(parse_single_json_stdout(&unk_flag)["exit_code"].as_i64(), Some(1));

    // 3. mmcad check -e ... --json (pass -> 0, thin-wall -> 2, strict overlap -> 2, syntax error -> 1)
    let chk_ok = run_bin(
        mmcad_bin(),
        &[
            "check",
            "-e",
            "enc = box(40, 30, 15, z0=0) | shell(2.0, open_top=true)",
            "--bed",
            "256x256x256",
            "--json",
        ],
    );
    assert_eq!(chk_ok.status.code(), Some(0));
    let ckj = parse_single_json_stdout(&chk_ok);
    assert_eq!(ckj["ok"].as_bool(), Some(true));
    assert_eq!(ckj["exit_code"].as_i64(), Some(0));
    assert_eq!(ckj["dfm"]["pass"].as_bool(), Some(true));

    let chk_thin = run_bin(mmcad_bin(), &["check", "-e", "w = box(20, 20, 0.5, z0=0)", "--json"]);
    assert_eq!(chk_thin.status.code(), Some(2));
    let ctj = parse_single_json_stdout(&chk_thin);
    assert_eq!(ctj["ok"].as_bool(), Some(false));
    assert_eq!(ctj["exit_code"].as_i64(), Some(2));
    assert_eq!(ctj["dfm"]["min_wall_ok"].as_bool(), Some(false));
    assert!(!ctj["violations"].as_array().unwrap().is_empty());

    // --no-print-check skips DFM on thin wall -> exit 0
    let chk_nopc = run_bin(
        mmcad_bin(),
        &["check", "-e", "w = box(20, 20, 0.5, z0=0)", "--no-print-check", "--json"],
    );
    assert_eq!(chk_nopc.status.code(), Some(0));
    assert_eq!(parse_single_json_stdout(&chk_nopc)["exit_code"].as_i64(), Some(0));

    // Strict invariant violation -> exit 2 + single JSON stdout
    let chk_inv = run_bin(
        mmcad_bin(),
        &["check", "-e", "b = box(10, 10, 10) | array(2, (5, 0, 0), union=false)", "--json"],
    );
    assert_eq!(chk_inv.status.code(), Some(2));
    let cij = parse_single_json_stdout(&chk_inv);
    assert_eq!(cij["ok"].as_bool(), Some(false));
    assert_eq!(cij["exit_code"].as_i64(), Some(2));
    assert!(!cij["violations"].as_array().unwrap().is_empty());

    // Syntax error -> exit 1 + single JSON stdout
    let chk_syn = run_bin(mmcad_bin(), &["check", "-e", "b = box(", "--json"]);
    assert_eq!(chk_syn.status.code(), Some(1));
    let csj = parse_single_json_stdout(&chk_syn);
    assert_eq!(csj["ok"].as_bool(), Some(false));
    assert_eq!(csj["exit_code"].as_i64(), Some(1));
    assert!(csj["error"].is_string());

    // 4. mmcad render -e ... & mmcad draw -e ...
    let ren = run_bin(
        mmcad_bin(),
        &[
            "render",
            "-e",
            "b = box(20, 20, 10, z0=0)",
            "--size",
            "128",
            "--out",
            png.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(ren.status.code(), Some(0));
    let rj = parse_single_json_stdout(&ren);
    assert_eq!(rj["ok"].as_bool(), Some(true));
    assert_eq!(rj["command"].as_str(), Some("render"));
    assert!(rj["bytes"].as_u64().unwrap() > 500);
    assert_eq!(&std::fs::read(&png).unwrap()[0..4], b"\x89PNG");

    let drw = run_bin(
        mmcad_bin(),
        &[
            "draw",
            "-e",
            "b = box(20, 20, 10, z0=0)",
            "--out",
            svg.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(drw.status.code(), Some(0));
    let dj = parse_single_json_stdout(&drw);
    assert_eq!(dj["ok"].as_bool(), Some(true));
    assert_eq!(dj["command"].as_str(), Some("draw"));
    assert!(std::fs::read_to_string(&svg).unwrap().contains("<svg"));

    // Missing --out on render -> exit 1 + valid single JSON stdout
    let ren_no_out = run_bin(mmcad_bin(), &["render", "-e", "b = box(2,2,2)", "--json"]);
    assert_eq!(ren_no_out.status.code(), Some(1));
    assert_eq!(parse_single_json_stdout(&ren_no_out)["exit_code"].as_i64(), Some(1));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_mmcad_inspect_across_glb_stl_obj_3mf() {
    let dir = temp_dir("inspect");

    // 1. Export clean 20x20x10 mm printable part to .glb, .stl, .obj, .3mf
    for ext in ["glb", "stl", "obj", "3mf"] {
        let p = dir.join(format!("ok.{ext}"));
        let ex = run_bin(
            mmcad_bin(),
            &["eval", "-e", "b = box(20, 20, 10, z0=0)", "--out", p.to_str().unwrap(), "--json"],
        );
        assert_eq!(ex.status.code(), Some(0));

        let ins = run_bin(
            mmcad_bin(),
            &["inspect", p.to_str().unwrap(), "--print-check", "--json"],
        );
        assert_eq!(ins.status.code(), Some(0), "inspect failed on {ext}");
        let ij = parse_single_json_stdout(&ins);
        assert_eq!(ij["ok"].as_bool(), Some(true));
        assert_eq!(ij["exit_code"].as_i64(), Some(0));
        assert_eq!(ij["format"].as_str(), Some(ext));
        assert_eq!(ij["watertight"].as_bool(), Some(true));
        assert_eq!(ij["manifold"].as_bool(), Some(true));
        assert_eq!(ij["dfm"]["pass"].as_bool(), Some(true));
        let size = ij["size_mm"].as_array().unwrap();
        assert!((size[0].as_f64().unwrap() - 20.0).abs() < 1e-2, "ext={ext}");
        assert!((size[1].as_f64().unwrap() - 20.0).abs() < 1e-2, "ext={ext}");
        assert!((size[2].as_f64().unwrap() - 10.0).abs() < 1e-2, "ext={ext}");
        assert!((ij["volume_mm3"].as_f64().unwrap() - 4000.0).abs() < 1.0, "ext={ext}");
    }

    // 2. Respect 3MF <model unit="inch"> metadata and --unit override
    let in_3mf = dir.join("inch_part.3mf");
    let ex_in = run_bin(
        mmcad_bin(),
        &[
            "eval",
            "-e",
            "units(in)\nb = box(1, 1, 0.5, z0=0)",
            "--out",
            in_3mf.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(ex_in.status.code(), Some(0));

    let ins_in = run_bin(mmcad_bin(), &["inspect", in_3mf.to_str().unwrap(), "--json"]);
    assert_eq!(ins_in.status.code(), Some(0));
    let iin = parse_single_json_stdout(&ins_in);
    assert_eq!(iin["unit"].as_str(), Some("in"));
    assert_eq!(iin["unit_source"].as_str(), Some("3mf_metadata"));
    assert!((iin["size_mm"][0].as_f64().unwrap() - 25.4).abs() < 1e-2);
    assert!((iin["size_mm"][2].as_f64().unwrap() - 12.7).abs() < 1e-2);

    let ins_ovr = run_bin(
        mmcad_bin(),
        &["inspect", in_3mf.to_str().unwrap(), "--unit", "mm", "--json"],
    );
    assert_eq!(ins_ovr.status.code(), Some(0));
    let iov = parse_single_json_stdout(&ins_ovr);
    assert_eq!(iov["unit"].as_str(), Some("mm"));
    assert_eq!(iov["unit_source"].as_str(), Some("cli"));
    assert!((iov["size_mm"][0].as_f64().unwrap() - 1.0).abs() < 1e-2);

    // 3. Thin-wall 0.5 mm fails --print-check across all 4 formats with exit 2 + single JSON stdout
    for ext in ["glb", "stl", "obj", "3mf"] {
        let p = dir.join(format!("thin.{ext}"));
        let ex = run_bin(
            mmcad_bin(),
            &["eval", "-e", "w = box(20, 20, 0.5, z0=0)", "--out", p.to_str().unwrap(), "--json"],
        );
        assert_eq!(ex.status.code(), Some(0));

        let ins = run_bin(
            mmcad_bin(),
            &["inspect", p.to_str().unwrap(), "--print-check", "--json"],
        );
        assert_eq!(ins.status.code(), Some(2), "expected DFM exit 2 for {ext}");
        let ij = parse_single_json_stdout(&ins);
        assert_eq!(ij["ok"].as_bool(), Some(false));
        assert_eq!(ij["exit_code"].as_i64(), Some(2));
        assert_eq!(ij["dfm"]["pass"].as_bool(), Some(false));
        assert_eq!(ij["dfm"]["min_wall_ok"].as_bool(), Some(false));
        assert!(!ij["violations"].as_array().unwrap().is_empty());
    }

    // 4. Missing file -> exit 1 + valid single JSON stdout
    let missing = run_bin(
        mmcad_bin(),
        &["inspect", dir.join("missing.3mf").to_str().unwrap(), "--json"],
    );
    assert_eq!(missing.status.code(), Some(1));
    let mj = parse_single_json_stdout(&missing);
    assert_eq!(mj["ok"].as_bool(), Some(false));
    assert_eq!(mj["exit_code"].as_i64(), Some(1));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_mmcad_parametric_dsl_gear_and_underscore_scene_isolation() {
    let dir = temp_dir("dsl_issue9");
    let gear_3mf = dir.join("spur_gear.3mf");
    let scene_glb = dir.join("assembly_scene.glb");

    let script = "\
def bolt_ring(n, r, z=0) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), z) for i in range(n)]\n\
_hole_pin = cyl(1.6, 20.0)\n\
pinion = gear(12, module=2.0, h=6.0, pressure_angle=20, bore=5.0, backlash=0.08, z0=0)\n\
wheel = gear(24, module=2.0, h=6.0, pressure_angle=20, bore=8.0, backlash=0.08, z0=0) | cut(_hole_pin, at=bolt_ring(6, 14.0, z=3.0)) | rot(0, 0, 180 - 180 / 24) | move(36.0, 0, 0)\n";

    // Export single latest part (wheel) to 3MF and inspect with --strict --print-check
    let ev_3mf = run_bin(
        mmcad_bin(),
        &[
            "eval",
            "-e",
            script,
            "--out",
            gear_3mf.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(ev_3mf.status.code(), Some(0));
    let ej = parse_single_json_stdout(&ev_3mf);
    assert_eq!(ej["ok"].as_bool(), Some(true));
    let parts_obj = ej["parts"].as_object().unwrap();
    assert_eq!(parts_obj.len(), 2);
    assert!(parts_obj.contains_key("pinion") && parts_obj.contains_key("wheel"));
    assert!(!parts_obj.contains_key("_hole_pin"));

    let ins = run_bin(
        mmcad_bin(),
        &[
            "inspect",
            gear_3mf.to_str().unwrap(),
            "--strict",
            "--print-check",
            "--json",
        ],
    );
    assert_eq!(ins.status.code(), Some(0));
    let ij = parse_single_json_stdout(&ins);
    assert_eq!(ij["ok"].as_bool(), Some(true));
    assert_eq!(ij["watertight"].as_bool(), Some(true));
    assert_eq!(ij["manifold"].as_bool(), Some(true));
    assert_eq!(ij["non_manifold_edges"].as_u64(), Some(0));
    assert_eq!(ij["boundary_edges"].as_u64(), Some(0));
    assert_eq!(ij["genus"].as_i64(), Some(7)); // 1 bore + 6 bolt holes

    // Multi-node --scene export excludes `_hole_pin` without needing `del(...)`
    let ev_scene = run_bin(
        mmcad_bin(),
        &[
            "eval",
            "-e",
            script,
            "--scene",
            "--print-check",
            "--out",
            scene_glb.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(ev_scene.status.code(), Some(0));
    let sj = parse_single_json_stdout(&ev_scene);
    assert_eq!(sj["ok"].as_bool(), Some(true));
    assert_eq!(sj["print_check"]["pass"].as_bool(), Some(true));

    let glb_bytes = std::fs::read(&scene_glb).unwrap();
    let jlen = u32::from_le_bytes([glb_bytes[12], glb_bytes[13], glb_bytes[14], glb_bytes[15]]) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&glb_bytes[20..20 + jlen]).unwrap();
    let node_names: Vec<&str> = gltf["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n["name"].as_str().unwrap())
        .collect();
    assert_eq!(node_names, vec!["pinion", "wheel"]);

    let _ = std::fs::remove_dir_all(&dir);
}

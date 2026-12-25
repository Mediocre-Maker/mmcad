use std::io::Write;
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

fn run_bin_stdin(bin: &str, args: &[&str], stdin_src: &str, cwd: Option<&std::path::Path>) -> Output {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(d) = cwd {
        cmd.current_dir(d);
    }
    let mut child = cmd.spawn().expect("failed to spawn binary");
    child.stdin.as_mut().unwrap().write_all(stdin_src.as_bytes()).unwrap();
    child.wait_with_output().unwrap()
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

#[test]
fn test_wave1_cross_process_glb_determinism() {
    let dir = temp_dir("det_glb");

    let cases: [(&str, &str, bool); 5] = [
        (
            "csg_issue19_scene",
            "base = box(1.2, 0.8, 0.3) | move(0.0, 0.0, 0.15)\n\
             hole = cyl(r=0.18, h=0.4) | move(0.0, 0.0, 0.15)\n\
             boss = box(0.3, 0.3, 0.4) | move(0.25, 0.0, 0.25)\n\
             part = base | cut(hole) | add(boss) | mat(\"steel\", color=(0.4, 0.45, 0.5), roughness=0.5, metallic=0.7)\n",
            true,
        ),
        (
            "bevel_all",
            "p = box(2.0, 1.5, 1.0) | bevel(all, 0.1)\n",
            false,
        ),
        (
            "bevel_sharp",
            "p = cyl(1.0, 1.5, segs=8) | bevel(sharp, 0.08)\n",
            false,
        ),
        (
            "shell_cone_open_top",
            "p = cone(1.0, 0.6, 1.5, z0=0) | shell(0.1, open_top=true)\n",
            false,
        ),
        (
            "shell_cyl_unwrap",
            "p = cyl(1.0, 1.5, z0=0) | shell(0.1, open_top=true) | unwrap()\n",
            false,
        ),
    ];

    for (name, script, scene_mode) in cases {
        let mut baseline: Option<Vec<u8>> = None;
        for run_idx in 0..4 {
            let out_glb = dir.join(format!("{name}_run{run_idx}.glb"));
            let mut args = vec!["eval", "--strict", "-e", script];
            if scene_mode {
                args.push("--scene");
            }
            args.push("--out");
            args.push(out_glb.to_str().unwrap());
            let res = run_bin(mmcad_bin(), &args);
            assert_eq!(
                res.status.code(),
                Some(0),
                "case {name} run {run_idx} failed: {}",
                String::from_utf8_lossy(&res.stderr)
            );
            let bytes = std::fs::read(&out_glb).unwrap();
            assert_eq!(&bytes[0..4], b"glTF", "case {name} must produce valid GLB");
            if let Some(ref prev) = baseline {
                assert_eq!(
                    &bytes, prev,
                    "cross-process non-determinism detected in {name} on run {run_idx} (len {} vs {})",
                    bytes.len(),
                    prev.len()
                );
            } else {
                baseline = Some(bytes);
            }
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Pure-Rust decoder for Forma's RGB PNG output (IHDR + BTYPE=01 Fixed Huffman + Filter 0/1).
fn decode_forma_png_rgb(png: &[u8]) -> (usize, usize, Vec<u8>) {
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n", "invalid PNG signature");
    let mut pos = 8usize;
    let mut w = 0usize;
    let mut h = 0usize;
    let mut idat = Vec::new();
    while pos + 8 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let tag = &png[pos + 4..pos + 8];
        let data = &png[pos + 8..pos + 8 + len];
        if tag == b"IHDR" {
            w = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
            h = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
            assert_eq!(data[8], 8);
            assert_eq!(data[9], 2);
        } else if tag == b"IDAT" {
            idat.extend_from_slice(data);
        } else if tag == b"IEND" {
            break;
        }
        pos += 12 + len;
    }
    assert!(w > 0 && h > 0 && idat.len() >= 6);

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
        115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
        1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
        12, 13, 13,
    ];

    let stream = &idat[2..]; // skip 2-byte zlib header
    let mut byte_idx = 0usize;
    let mut bit_idx = 0u8;
    let next_bit = |bi: &mut usize, bt: &mut u8| -> u32 {
        let b = ((stream[*bi] >> *bt) & 1) as u32;
        *bt += 1;
        if *bt == 8 {
            *bt = 0;
            *bi += 1;
        }
        b
    };
    let read_lsb = |n: u8, bi: &mut usize, bt: &mut u8| -> u32 {
        let mut v = 0u32;
        for k in 0..n {
            v |= next_bit(bi, bt) << k;
        }
        v
    };

    let _bfinal = next_bit(&mut byte_idx, &mut bit_idx);
    let btype = read_lsb(2, &mut byte_idx, &mut bit_idx);
    assert_eq!(btype, 1, "expected Fixed Huffman deflate stream");

    let mut raw = Vec::with_capacity(h * (1 + w * 3));
    loop {
        let mut code = 0u32;
        for _ in 0..7 {
            code = (code << 1) | next_bit(&mut byte_idx, &mut bit_idx);
        }
        let sym = if code <= 23 {
            256 + code
        } else {
            code = (code << 1) | next_bit(&mut byte_idx, &mut bit_idx);
            if code <= 0xBF {
                code - 0x30
            } else if code <= 0xC7 {
                280 + (code - 0xC0)
            } else {
                code = (code << 1) | next_bit(&mut byte_idx, &mut bit_idx);
                144 + (code - 0x190)
            }
        };
        if sym < 256 {
            raw.push(sym as u8);
        } else if sym == 256 {
            break;
        } else {
            let li = (sym - 257) as usize;
            let len = LEN_BASE[li] as usize + read_lsb(LEN_EXTRA[li], &mut byte_idx, &mut bit_idx) as usize;
            let mut di = 0u32;
            for _ in 0..5 {
                di = (di << 1) | next_bit(&mut byte_idx, &mut bit_idx);
            }
            let dist = DIST_BASE[di as usize] as usize
                + read_lsb(DIST_EXTRA[di as usize], &mut byte_idx, &mut bit_idx) as usize;
            for _ in 0..len {
                let b = raw[raw.len() - dist];
                raw.push(b);
            }
        }
    }

    let row_len = w * 3;
    let stride = 1 + row_len;
    assert_eq!(raw.len(), h * stride);
    let mut rgb = vec![0u8; h * row_len];
    for y in 0..h {
        let ftype = raw[y * stride];
        let src = &raw[y * stride + 1..(y + 1) * stride];
        let dst = &mut rgb[y * row_len..(y + 1) * row_len];
        match ftype {
            0 => dst.copy_from_slice(src),
            1 => {
                for x in 0..row_len {
                    let left = if x >= 3 { dst[x - 3] } else { 0 };
                    dst[x] = src[x].wrapping_add(left);
                }
            }
            other => panic!("unexpected PNG filter {other}"),
        }
    }
    (w, h, rgb)
}

#[test]
fn test_wave1_scene_render_compositing_and_iso_chirality() {
    let dir = temp_dir("scene_render");

    // 1. Multi-part --scene --render frames all public parts (even when final binding is tiny)
    //    and excludes `_`-prefixed local bindings.
    let scene_png = dir.join("scene.png");
    let single_png = dir.join("single.png");
    let scene_script = "\
_guide = box(6.0, 6.0, 2.0, at=(0, 4.0, 0)) | color(0.85, 0.1, 0.85)\n\
base = box(8.0, 4.0, 1.0, z0=0) | mat(\"red_base\", color=(0.92, 0.15, 0.15))\n\
pillar = cyl(0.7, 3.0, at=(-2.2, 0, 1.0), z0=1.0) | mat(\"green_post\", color=(0.15, 0.88, 0.22))\n\
tiny_cap = cyl(0.32, 0.35, at=(3.4, 1.4, 1.0), z0=1.0) | mat(\"blue_tip\", color=(0.15, 0.35, 0.95))\n";

    let ev_scene = run_bin(
        mmcad_bin(),
        &[
            "eval",
            "--strict",
            "-e",
            scene_script,
            "--scene",
            "--render",
            scene_png.to_str().unwrap(),
            "--size",
            "256",
        ],
    );
    assert_eq!(ev_scene.status.code(), Some(0));

    let ev_single = run_bin(
        mmcad_bin(),
        &[
            "eval",
            "--strict",
            "-e",
            scene_script,
            "--render",
            single_png.to_str().unwrap(),
            "--size",
            "256",
        ],
    );
    assert_eq!(ev_single.status.code(), Some(0));

    let classify = |rgb: &[u8]| -> (usize, usize, usize, usize) {
        let (mut r_cnt, mut g_cnt, mut b_cnt, mut mag_cnt) = (0, 0, 0, 0);
        for px in rgb.chunks_exact(3) {
            let (r, g, b) = (px[0] as i32, px[1] as i32, px[2] as i32);
            if r > 130 && r > g + 45 && r > b + 45 {
                r_cnt += 1;
            }
            if g > 120 && g > r + 40 && g > b + 40 {
                g_cnt += 1;
            }
            if b > 130 && b > r + 45 && g < b - 25 {
                b_cnt += 1;
            }
            if r > 130 && b > 130 && g < 80 {
                mag_cnt += 1;
            }
        }
        (r_cnt, g_cnt, b_cnt, mag_cnt)
    };

    let (sw, sh, srgb) = decode_forma_png_rgb(&std::fs::read(&scene_png).unwrap());
    assert_eq!((sw, sh), (256, 256));
    let (sr, sg, sb, smag) = classify(&srgb);
    assert!(
        sr > 400 && sg > 100 && sb > 5 && smag == 0,
        "scene render must composite red/green/blue parts without _guide: red={sr} green={sg} blue={sb} magenta={smag}"
    );

    let (_, _, single_rgb) = decode_forma_png_rgb(&std::fs::read(&single_png).unwrap());
    let (or, og, ob, omag) = classify(&single_rgb);
    assert!(
        or == 0 && og == 0 && ob > 500 && omag == 0,
        "single-part render should frame only final tiny_cap: red={or} green={og} blue={ob} magenta={omag}"
    );

    // 2. --render --view iso right-handed chirality matching draw SVG ISOMETRIC 3/4
    let iso_png = dir.join("iso.png");
    let bp_svg = dir.join("bp.svg");
    let chiral_script = "\
hub = box(1.0, 1.0, 1.0)\n\
arm_x = box(3.0, 0.8, 0.8, at=(2.0, 0.0, 0.0)) | color(0.95, 0.15, 0.15)\n\
arm_ny = box(0.8, 3.0, 0.8, at=(0.0, -2.0, 0.0)) | color(0.15, 0.90, 0.20)\n\
tower_z = box(0.8, 0.8, 3.0, at=(0.0, 0.0, 2.0)) | color(0.15, 0.35, 0.95)\n";

    let ren_iso = run_bin(
        mmcad_bin(),
        &[
            "render",
            "-e",
            chiral_script,
            "--scene",
            "--view",
            "iso",
            "--size",
            "256",
            "--out",
            iso_png.to_str().unwrap(),
        ],
    );
    assert_eq!(ren_iso.status.code(), Some(0));

    let drw_svg = run_bin(
        mmcad_bin(),
        &[
            "draw",
            "-e",
            chiral_script,
            "--scene",
            "--out",
            bp_svg.to_str().unwrap(),
        ],
    );
    assert_eq!(drw_svg.status.code(), Some(0));
    let svg_txt = std::fs::read_to_string(&bp_svg).unwrap();
    assert!(svg_txt.contains("ISOMETRIC 3/4"));

    let (iw, ih, irgb) = decode_forma_png_rgb(&std::fs::read(&iso_png).unwrap());
    assert_eq!((iw, ih), (256, 256));
    let (mut rx_sum, mut rn) = (0.0f64, 0usize);
    let (mut gx_sum, mut gn) = (0.0f64, 0usize);
    let (mut by_sum, mut bn) = (0.0f64, 0usize);
    for y in 0..ih {
        for x in 0..iw {
            let ci = (y * iw + x) * 3;
            let (r, g, b) = (irgb[ci] as i32, irgb[ci + 1] as i32, irgb[ci + 2] as i32);
            if r > 130 && r > g + 45 && r > b + 45 {
                rx_sum += x as f64;
                rn += 1;
            }
            if g > 120 && g > r + 40 && g > b + 40 {
                gx_sum += x as f64;
                gn += 1;
            }
            if b > 130 && b > r + 45 && g < b - 25 {
                by_sum += y as f64;
                bn += 1;
            }
        }
    }
    assert!(rn > 50 && gn > 50 && bn > 50, "missing chiral axes pixels: r={rn} g={gn} b={bn}");
    let red_mean_x = rx_sum / rn as f64;
    let green_mean_x = gx_sum / gn as f64;
    let blue_mean_y = by_sum / bn as f64;
    assert!(
        red_mean_x > 145.0 && green_mean_x < 110.0 && blue_mean_y < 115.0,
        "unexpected iso chirality centroids: red_x={red_mean_x:.1} green_x={green_mean_x:.1} blue_y={blue_mean_y:.1}"
    );

    // Confirm SVG ISOMETRIC 3/4 orientation for an asymmetric +X-heavy L-solid matches right-handed projection
    let l_svg = dir.join("l_iso.svg");
    let l_res = run_bin(
        mmcad_bin(),
        &[
            "draw",
            "-e",
            "p = box(1, 2, 1, at=(0, -0.5, 0)) | add(box(4, 0.8, 0.8, at=(2, 0, 0)))",
            "--out",
            l_svg.to_str().unwrap(),
        ],
    );
    assert_eq!(l_res.status.code(), Some(0));
    let l_txt = std::fs::read_to_string(&l_svg).unwrap();
    let iso_section = l_txt.split("ISOMETRIC 3/4").nth(1).unwrap();
    let cx = 600.0 + 0.5 * 580.0; // viewport center X in ISOMETRIC 3/4
    let mut min_dx = f64::INFINITY;
    let mut max_dx = f64::NEG_INFINITY;
    for chunk in iso_section.split("x1=\"").skip(1) {
        let x1: f64 = chunk.split('"').next().unwrap().parse().unwrap();
        let x2: f64 = chunk.split("x2=\"").nth(1).unwrap().split('"').next().unwrap().parse().unwrap();
        min_dx = min_dx.min(x1 - cx).min(x2 - cx);
        max_dx = max_dx.max(x1 - cx).max(x2 - cx);
    }
    assert!(
        max_dx > min_dx.abs(),
        "SVG ISOMETRIC 3/4 should extend +X to the right: min_dx={min_dx:.1} max_dx={max_dx:.1}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() + 8) % 64 != 0 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for blk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let next = [a, b, c, d, e, f, g, hh];
        for (dst, add) in h.iter_mut().zip(next) {
            *dst = dst.wrapping_add(add);
        }
    }
    h.iter().map(|v| format!("{v:08x}")).collect()
}

#[test]
fn test_issue_25_native_eq_wasm_glb_sha256_quantize_meshopt_and_lint() {
    let dir = temp_dir("issue25_e2e");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let wasm_cli = root.join("bin").join("forma.mjs");

    // 1. Automated Native == WASM SHA-256 bit-exactness across trig, revolve, gear, CSG + mat, default & --quantize
    let scripts = [
        (
            "trig_extrude",
            "_x = 20 + 4 * sin(0.73) + 2 * cos(1.41) + deg(atan2(3, 4)) * 0.1 + pow(1.5, 2.3)\np = cyl(_x * 0.4, 12, segs=36, z0=0) | cut(cyl(3, 20, at=(4 * cos(0.8), 4 * sin(0.8), 6))) | mat('anodized', color=(0.2, 0.5, 0.8), metallic=0.8, roughness=0.25)",
        ),
        (
            "revolve_lathe",
            "vase = revolve([(0,0), (14,0), (16,5), (10 + 2 * sin(0.9), 12), (13,20), (11,20), (9,3), (0,3)], segs=40)",
        ),
        (
            "spur_gear",
            "def bolt_pts(n, r) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), 0) for i in range(n)]\n_pin = cyl(1.2, 12.0)\ng = gear(20, module=1.8, h=6.0, pressure_angle=20, bore=6.0, backlash=0.06, z0=0) | cut(_pin, at=bolt_pts(5, 11.0))",
        ),
        (
            "csg_bevel_shell_mat",
            "enc = box(40, 30, 16, z0=0) | bevel(vertical, 3, segs=3) | shell(2.0, open_top=true) | cut(cyl(4, 10, at=(0, 0, 0))) | mat('steel', color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)",
        ),
        (
            "strand_on_hull_horns",
            "units(m)\ndef _hp(az, el, out=0.0) = on_hull(az, el, out=out, center=(0,0,0.5), radius=(0.42,0.44,0.44), crown_volume=0.04, top_lift=0.06)\ndef _hn(az, el) = on_hull_normal(az, el, center=(0,0,0.5), radius=(0.42,0.44,0.44), crown_volume=0.04, top_lift=0.06)\n_head = sphere(1.0, segs=24) | scale(0.42, 0.44, 0.44) | move(0, 0, 0.5) | mat('skin', color=(0.90,0.75,0.64), metallic=0.0, roughness=0.65)\n_bang = strand([_hp(0,74,-0.04), _hp(8,48,0.05), _hp(14,20,0.08), _hp(16,2,0.04)], width=[0.18,0.24,0.16,0.0], thick=[0.08,0.10,0.06,0.0], normal=[_hn(0,74), _hn(8,48), _hn(14,20), _hn(16,2)], twist=8.0, segs=8, subdiv=2) | mat('hair', color=(0.14,0.12,0.16), metallic=0.05, roughness=0.55)\n_horn = strand([_hp(40,40,-0.05), _hp(56,56,0.16), _hp(64,72,0.34), _hp(50,84,0.48)], width=[0.16,0.12,0.07,0.0], thick=[0.16,0.12,0.07,0.0], segs=8, subdiv=2) | mirror(x) | mat('horn', color=(0.82,0.76,0.62), metallic=0.08, roughness=0.42)\nbust = union([_head, _bang, _horn]) | smooth(38) | align_z0(0)",
        ),
    ];

    for (name, script) in scripts {
        for quantize in [false, true] {
            let tag = if quantize { "quant" } else { "raw" };
            let nat_glb = dir.join(format!("{name}_{tag}_native.glb"));
            let wasm_glb = dir.join(format!("{name}_{tag}_wasm.glb"));
            let mut n_args = vec!["eval", "--out", nat_glb.to_str().unwrap()];
            let mut w_args = vec![wasm_cli.to_str().unwrap(), "eval", "--out", wasm_glb.to_str().unwrap()];
            if quantize {
                n_args.push("--quantize");
                w_args.push("--quantize");
            }
            let n_out = run_bin_stdin(mmcad_bin(), &n_args, script, None);
            assert!(n_out.status.success(), "native {name} {tag} failed: {}", String::from_utf8_lossy(&n_out.stderr));
            let w_out = run_bin_stdin("node", &w_args, script, Some(&root));
            assert!(w_out.status.success(), "wasm {name} {tag} failed: {}", String::from_utf8_lossy(&w_out.stderr));

            let nb = std::fs::read(&nat_glb).unwrap();
            let wb = std::fs::read(&wasm_glb).unwrap();
            let ns = sha256_hex(&nb);
            let ws = sha256_hex(&wb);
            assert_eq!(ns, ws, "Native != WASM GLB SHA-256 mismatch on {name} ({tag}): native={ns} wasm={ws}");
            assert_eq!(nb, wb, "Native != WASM GLB bytes differ on {name} ({tag})");
        }
    }

    // Scene Native == WASM with --scene --quantize
    let scene_script = "a = box(10, 10, 4, z0=0) | color(0.8, 0.2, 0.2)\nb = cyl(3, 8, z0=4) | mat('brass', color=(0.8, 0.6, 0.2), metallic=0.85, roughness=0.2)";
    let nat_scene = dir.join("scene_q_native.glb");
    let wasm_scene = dir.join("scene_q_wasm.glb");
    assert!(run_bin_stdin(mmcad_bin(), &["eval", "--scene", "--quantize", "--out", nat_scene.to_str().unwrap()], scene_script, None).status.success());
    assert!(run_bin_stdin("node", &[wasm_cli.to_str().unwrap(), "eval", "--scene", "--quantize", "--out", wasm_scene.to_str().unwrap()], scene_script, Some(&root)).status.success());
    assert_eq!(sha256_hex(&std::fs::read(&nat_scene).unwrap()), sha256_hex(&std::fs::read(&wasm_scene).unwrap()));

    // 2. CLI schema exposes --quantize and lint alias
    let sch = run_bin(mmcad_bin(), &["schema", "--json"]);
    let sj = parse_single_json_stdout(&sch);
    let eval_flags: Vec<&str> = sj["commands"][1]["flags"].as_array().unwrap().iter().map(|f| f["name"].as_str().unwrap()).collect();
    assert!(eval_flags.contains(&"--quantize"), "schema eval missing --quantize");
    assert_eq!(sj["commands"][2]["aliases"][0].as_str(), Some("lint"));

    // 3. KHR_meshopt_compression fail-fast in mmcad inspect --json -> exit 1 + valid single JSON
    let json_chunk = br#"{"asset":{"version":"2.0"},"extensionsRequired":["KHR_meshopt_compression"]}"#.to_vec();
    let mut padded = json_chunk;
    while padded.len() % 4 != 0 {
        padded.push(b' ');
    }
    let total = 20 + padded.len();
    let mut m_glb = Vec::with_capacity(total);
    m_glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    m_glb.extend_from_slice(&2u32.to_le_bytes());
    m_glb.extend_from_slice(&(total as u32).to_le_bytes());
    m_glb.extend_from_slice(&(padded.len() as u32).to_le_bytes());
    m_glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    m_glb.extend_from_slice(&padded);
    let meshopt_path = dir.join("meshopt.glb");
    std::fs::write(&meshopt_path, &m_glb).unwrap();

    let ins_bad = run_bin(mmcad_bin(), &["inspect", meshopt_path.to_str().unwrap(), "--json"]);
    assert_eq!(ins_bad.status.code(), Some(1));
    let ibj = parse_single_json_stdout(&ins_bad);
    assert_eq!(ibj["ok"].as_bool(), Some(false));
    assert_eq!(ibj["exit_code"].as_i64(), Some(1));
    assert!(ibj["error"].as_str().unwrap_or("").contains("KHR_meshopt_compression"));

    // 4. mmcad lint CLI: weak-section, floating-island, and intent("press-fit") suppression
    let neck_out = run_bin(mmcad_bin(), &[
        "lint", "-e", "s = cyl(10, 8, z0=0) | add(cyl(2, 14, z0=7.5)) | add(cyl(10, 8, z0=21))", "--json",
    ]);
    assert_eq!(neck_out.status.code(), Some(0));
    let nj = parse_single_json_stdout(&neck_out);
    assert_eq!(nj["dfm"]["weak_section_warning"].as_bool(), Some(true));
    assert_eq!(nj["dfm"]["stress_riser_warning"].as_bool(), Some(true));

    let island_out = run_bin(mmcad_bin(), &[
        "lint", "-e", "a = box(8, 10, 22, z0=0) | add(box(22, 10, 4, at=(14, 0, 18), z0=18)) | add(box(6, 6, 9, at=(20, 0, 10), z0=10))", "--json",
    ]);
    assert_eq!(island_out.status.code(), Some(0));
    let ij = parse_single_json_stdout(&island_out);
    assert_eq!(ij["dfm"]["floating_island_warning"].as_bool(), Some(true));

    let raw_fit = run_bin(mmcad_bin(), &[
        "lint", "-e", "shaft = cyl(5, 20, z0=0)\nhub = pipe(10, 4.85, 10, z0=0)", "--json",
    ]);
    assert_eq!(raw_fit.status.code(), Some(2));
    assert_eq!(parse_single_json_stdout(&raw_fit)["dfm"]["overlapping_shells"].as_bool(), Some(true));

    let ok_fit = run_bin(mmcad_bin(), &[
        "lint", "-e", "shaft = cyl(5, 20, z0=0) | intent('press-fit', with='hub')\nhub = pipe(10, 4.85, 10, z0=0)", "--json",
    ]);
    assert_eq!(ok_fit.status.code(), Some(0));
    let okj = parse_single_json_stdout(&ok_fit);
    assert_eq!(okj["dfm"]["pass"].as_bool(), Some(true));
    assert_eq!(okj["dfm"]["overlapping_shells"].as_bool(), Some(false));
    assert_eq!(okj["dfm"]["warnings"].as_array().unwrap().len(), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

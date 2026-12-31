use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn mmcad_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mmcad")
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mmcad_i20_8_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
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

fn parse_single_json(out: &Output) -> serde_json::Value {
    let text = String::from_utf8(out.stdout.clone()).expect("stdout utf-8");
    let trimmed = text.trim();
    assert!(
        !trimmed.contains('\n'),
        "expected exactly one compact JSON line on stdout, got:\n{text}"
    );
    serde_json::from_str(trimmed).unwrap_or_else(|e| {
        panic!(
            "invalid JSON ({e}): {text}\nstderr={}",
            String::from_utf8_lossy(&out.stderr)
        )
    })
}

fn parse_glb_json(path: &std::path::Path) -> serde_json::Value {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[0..4], b"glTF");
    let jlen = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    serde_json::from_slice(&bytes[20..20 + jlen]).unwrap()
}

#[test]
fn test_issue8_cli_spec_pipe_scene_and_symbol_lookups() {
    let pipe = run_cli(&["spec", "--dialect", "pipe"]);
    assert_eq!(pipe.status.code(), Some(0));
    let pipe_txt = String::from_utf8(pipe.stdout).unwrap();
    assert!(pipe_txt.contains("# comment"), "missing # comment:\n{pipe_txt}");
    assert!(pipe_txt.contains("del(\"name\")"), "missing del(\"name\"):\n{pipe_txt}");
    assert!(pipe_txt.contains("text3d("), "missing text3d(:\n{pipe_txt}");
    assert!(pipe_txt.contains("pivot=") && pipe_txt.contains("rot_local"));

    let scene = run_cli(&["spec", "--topic", "scene"]);
    assert_eq!(scene.status.code(), Some(0));
    let scene_txt = String::from_utf8(scene.stdout).unwrap();
    assert!(scene_txt.contains("del(\"name\")") && scene_txt.contains("quoted string"));
    assert!(scene_txt.contains("socket(\"name\", pos=(...), rot=(...))"));

    for (sym, needle) in [
        ("del", "quoted string"),
        ("text3d", "text3d("),
        ("rot_local", "rot_local("),
    ] {
        let out = run_cli(&["spec", sym, "--json"]);
        assert_eq!(out.status.code(), Some(0));
        let j = parse_single_json(&out);
        assert_eq!(j["ok"], true);
        assert!(j["spec"].as_str().unwrap().contains(needle), "sym={sym} j={j}");
    }
}

#[test]
fn test_issue20_eval_batch_json_toml_pathlist_and_exit_codes() {
    let dir = temp_dir("batch");

    let script_a = dir.join("bracket.fp");
    let script_b = dir.join("cap.fp");
    let script_bad_strict = dir.join("bad_strict.fp");
    let script_bad_syntax = dir.join("bad_syntax.fp");
    std::fs::write(
        &script_a,
        "# bracket with pivot rotation, extras, and standalone socket\n\
         body = box(20, 10, 4, at=(10, 5, 2))\n\
           | rot(0, 0, 90, pivot=\"center\")\n\
           | mat(\"steel\", color=(0.5, 0.6, 0.7), metallic=0.9, roughness=0.25)\n\
           | mat_extras(finish=\"brushed\")\n\
           | extras(surface_tier=2, role=\"actor\")\n\
         _helper = box(2, 2, 2)\n\
         socket(\"mount_top\", pos=(0, 0, 10), rot=(0, 0, 90)) | extras(slot=\"banner\", tier=1)\n",
    )
    .unwrap();
    std::fs::write(
        &script_b,
        "cap = box(10, 6, 4, at=(5, 0, 2)) | rot_local(0, 0, 90)\n",
    )
    .unwrap();
    std::fs::write(
        &script_bad_strict,
        "a = box(10, 10, 4, z0=2)\nassert grounded(a, z=0), \"floating\"\n",
    )
    .unwrap();
    std::fs::write(&script_bad_syntax, "broken = box(\n").unwrap();

    // 1. JSON manifest with scene GLB + PNG + SVG
    let out_a = dir.join("out/bracket.glb");
    let png_a = dir.join("out/bracket.png");
    let svg_a = dir.join("out/bracket.svg");
    let out_b = dir.join("out/cap.glb");
    let json_manifest = dir.join("manifest.json");
    let manifest_payload = serde_json::json!({
        "strict": true,
        "items": [
            {
                "name": "bracket",
                "script": script_a.to_str().unwrap(),
                "scene": true,
                "out": out_a.to_str().unwrap(),
                "render": png_a.to_str().unwrap(),
                "draw": svg_a.to_str().unwrap(),
                "size": 128
            },
            {
                "name": "cap",
                "script": script_b.to_str().unwrap(),
                "out": out_b.to_str().unwrap()
            }
        ]
    });
    std::fs::write(&json_manifest, manifest_payload.to_string()).unwrap();

    let res = run_cli(&["eval", "--batch", json_manifest.to_str().unwrap()]);
    assert_eq!(res.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&res.stderr));
    let j = parse_single_json(&res);
    assert_eq!(j["ok"], true);
    assert_eq!(j["exit_code"], 0);
    assert_eq!(j["total"], 2);
    assert_eq!(j["passed"], 2);
    assert_eq!(j["failed"], 0);
    assert_eq!(j["watertight"], true);
    assert_eq!(j["non_manifold_edges"], 0);
    assert!(j["bytes"].as_u64().unwrap() > 400);
    assert!(j["eval_ms"].as_f64().unwrap() >= 0.0);
    assert_eq!(j["items"].as_array().unwrap().len(), 2);
    assert!(out_a.exists() && png_a.exists() && svg_a.exists() && out_b.exists());

    let gltf_a = parse_glb_json(&out_a);
    assert_eq!(gltf_a["materials"][0]["extras"]["finish"], "brushed");
    let nodes = gltf_a["nodes"].as_array().unwrap();
    let body_node = nodes.iter().find(|n| n["name"] == "body").unwrap();
    assert_eq!(body_node["extras"]["surface_tier"], 2);
    assert_eq!(body_node["extras"]["role"], "actor");
    let sock_node = nodes.iter().find(|n| n["name"] == "mount_top").unwrap();
    assert!(sock_node.get("mesh").is_none());
    assert_eq!(sock_node["extras"]["mmcad_socket"], true);
    assert_eq!(sock_node["extras"]["slot"], "banner");
    assert_eq!(sock_node["extras"]["tier"], 1);
    assert!((sock_node["translation"][1].as_f64().unwrap() - 0.01).abs() < 1e-6);

    // 2. TOML manifest
    let toml_out = dir.join("toml_out");
    let toml_manifest = dir.join("manifest.toml");
    std::fs::write(
        &toml_manifest,
        format!(
            "strict = true\nout_dir = \"{}\"\n\n[[items]]\nname = \"b1\"\nscript = \"{}\"\n\n[[items]]\nname = \"c1\"\nscript = \"{}\"\n",
            toml_out.to_str().unwrap(),
            script_a.to_str().unwrap(),
            script_b.to_str().unwrap(),
        ),
    )
    .unwrap();
    let t_res = run_cli(&["eval", "--batch", toml_manifest.to_str().unwrap()]);
    assert_eq!(t_res.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&t_res.stderr));
    let tj = parse_single_json(&t_res);
    assert_eq!(tj["ok"], true);
    assert_eq!(tj["passed"], 2);
    assert!(toml_out.join("b1.glb").exists() && toml_out.join("c1.glb").exists());

    // 3. Newline-delimited path list manifest with # comment
    let list_out = dir.join("list_out");
    let list_manifest = dir.join("scripts.txt");
    std::fs::write(
        &list_manifest,
        format!(
            "# batch path list\n{}\n\n{}\n",
            script_a.to_str().unwrap(),
            script_b.to_str().unwrap(),
        ),
    )
    .unwrap();
    let l_res = run_cli(&[
        "eval",
        "--batch",
        list_manifest.to_str().unwrap(),
        "--out-dir",
        list_out.to_str().unwrap(),
    ]);
    assert_eq!(l_res.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&l_res.stderr));
    let lj = parse_single_json(&l_res);
    assert_eq!(lj["ok"], true);
    assert_eq!(lj["passed"], 2);
    assert!(list_out.join("bracket.glb").exists() && list_out.join("cap.glb").exists());

    // 4. Exit 2 on assert/strict failure while sibling still runs
    let m2 = dir.join("strict_fail.json");
    std::fs::write(
        &m2,
        serde_json::json!([script_b.to_str().unwrap(), script_bad_strict.to_str().unwrap()]).to_string(),
    )
    .unwrap();
    let r2 = run_cli(&["eval", "--batch", m2.to_str().unwrap()]);
    assert_eq!(r2.status.code(), Some(2));
    let j2 = parse_single_json(&r2);
    assert_eq!(j2["ok"], false);
    assert_eq!(j2["exit_code"], 2);
    assert_eq!(j2["passed"], 1);
    assert_eq!(j2["failed"], 1);
    assert_eq!(j2["items"][1]["code"], "assertion_failed");

    // 5. Exit 1 on syntax error, missing file, collision (0 writes), unknown key, and conflicting CLI flags
    let m_syn = dir.join("syn_fail.json");
    std::fs::write(
        &m_syn,
        serde_json::json!([
            script_bad_syntax.to_str().unwrap(),
            dir.join("missing.fp").to_str().unwrap()
        ])
        .to_string(),
    )
    .unwrap();
    let r_syn = run_cli(&["eval", "--batch", m_syn.to_str().unwrap()]);
    assert_eq!(r_syn.status.code(), Some(1));
    let jsyn = parse_single_json(&r_syn);
    assert_eq!(jsyn["ok"], false);
    assert_eq!(jsyn["exit_code"], 1);
    assert_eq!(jsyn["failed"], 2);

    let col_dir = dir.join("col_never_created");
    let m_col = dir.join("collision.json");
    std::fs::write(
        &m_col,
        serde_json::json!({
            "items": [
                {"name": "a", "code": "b = box(2,2,2)", "out": col_dir.join("Part.glb").to_str().unwrap()},
                {"name": "b", "code": "b = box(2,2,2)", "out": col_dir.join("part.glb").to_str().unwrap()}
            ]
        })
        .to_string(),
    )
    .unwrap();
    let r_col = run_cli(&["eval", "--batch", m_col.to_str().unwrap()]);
    assert_eq!(r_col.status.code(), Some(1));
    assert!(!col_dir.exists(), "collision must abort before creating output dir");
    assert!(parse_single_json(&r_col)["error"].as_str().unwrap().contains("collision"));

    let m_unk = dir.join("unknown_key.json");
    std::fs::write(&m_unk, r#"{"bogus":true,"items":[]}"#).unwrap();
    let r_unk = run_cli(&["eval", "--batch", m_unk.to_str().unwrap()]);
    assert_eq!(r_unk.status.code(), Some(1));
    assert!(parse_single_json(&r_unk)["error"].as_str().unwrap().contains("unknown manifest key"));

    let r_conf = run_cli(&[
        "eval",
        "--batch",
        json_manifest.to_str().unwrap(),
        "-e",
        "b = box(1,1,1)",
    ]);
    assert_eq!(r_conf.status.code(), Some(1));
    assert_eq!(parse_single_json(&r_conf)["exit_code"], 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_issue_6_preserve_scene_roundtrip_strict_overlap_and_errors() {
    let dir = temp_dir("i6_preserve_scene");
    let joint_glb = dir.join("joint_scene.glb");
    let reloaded_glb = dir.join("reloaded.glb");
    let preview_png = dir.join("preview.png");
    let blueprint_svg = dir.join("blueprint.svg");

    let build_src = "\
part_a = box(10, 10, 10)
  | mat(\"steel\", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | mat_extras(finish=\"brushed\")
  | extras(part_id=\"A\")
part_b = box(10, 10, 10, at=(9.985, 0, 0))
  | mat(\"copper\", color=(0.82, 0.45, 0.30), metallic=0.85, roughness=0.35)
  | extras(part_id=\"B\")
socket(\"mount_top\", pos=(5, 0, 10), rot=(0, 0, 90)) | extras(tier=2)
";
    let build_res = run_cli(&[
        "eval",
        "--strict",
        "--scene",
        "-e",
        build_src,
        "--out",
        joint_glb.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(
        build_res.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&build_res.stderr)
    );
    assert_eq!(parse_single_json(&build_res)["ok"], true);

    let reload_expr = format!("load(\"{}\", preserve_scene=true)", joint_glb.to_str().unwrap());
    let reload_res = run_cli(&[
        "eval",
        "--strict",
        "--scene",
        "-e",
        &reload_expr,
        "--out",
        reloaded_glb.to_str().unwrap(),
        "--render",
        preview_png.to_str().unwrap(),
        "--draw",
        blueprint_svg.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(
        reload_res.status.code(),
        Some(0),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&reload_res.stdout),
        String::from_utf8_lossy(&reload_res.stderr)
    );
    let rj = parse_single_json(&reload_res);
    assert_eq!(rj["ok"], true);
    assert_eq!(rj["exit_code"], 0);
    let parts = rj["parts"].as_object().unwrap();
    assert_eq!(parts.len(), 2);
    assert!(parts.contains_key("part_a") && parts.contains_key("part_b"));

    let gltf = parse_glb_json(&reloaded_glb);
    assert_eq!(gltf["materials"].as_array().unwrap().len(), 2);
    let nodes = gltf["nodes"].as_array().unwrap();
    let na = nodes.iter().find(|n| n["name"] == "part_a").unwrap();
    assert_eq!(na["extras"]["part_id"], "A");
    let nb = nodes.iter().find(|n| n["name"] == "part_b").unwrap();
    assert_eq!(nb["extras"]["part_id"], "B");
    let ns = nodes.iter().find(|n| n["name"] == "mount_top").unwrap();
    assert!(ns.get("mesh").is_none());
    assert_eq!(ns["extras"]["mmcad_socket"], true);
    assert_eq!(ns["extras"]["tier"], 2);
    assert_eq!(gltf["materials"][0]["extras"]["finish"], "brushed");

    let png_bytes = std::fs::read(&preview_png).unwrap();
    assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n") && png_bytes.len() > 200);
    let svg_text = std::fs::read_to_string(&blueprint_svg).unwrap();
    assert!(svg_text.contains("<svg") && svg_text.len() > 200);

    // Exit code 1 checks in both human and --json modes
    for bad in [
        format!("x = load(\"{}\", preserve_scene=true)", joint_glb.to_str().unwrap()),
        format!("load(\"{}\", preserve_scene=true) | move(1, 0, 0)", joint_glb.to_str().unwrap()),
        "load(\"missing.stl\", preserve_scene=true)".to_string(),
        format!("load(\"{}\", preserve_scenes=true)", joint_glb.to_str().unwrap()),
    ] {
        let j_out = run_cli(&["eval", "--strict", "-e", &bad, "--json"]);
        assert_eq!(j_out.status.code(), Some(1), "bad={bad}");
        let jj = parse_single_json(&j_out);
        assert_eq!(jj["ok"], false);
        assert_eq!(jj["exit_code"], 1);
        let h_out = run_cli(&["eval", "--strict", "-e", &bad]);
        assert_eq!(h_out.status.code(), Some(1), "human bad={bad}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

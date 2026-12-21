use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn mmcad_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mmcad")
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mmcad_i29_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_cli(args: &[&str], stdin_src: Option<&str>) -> Output {
    let mut cmd = Command::new(mmcad_bin());
    cmd.args(args)
        .stdin(if stdin_src.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn mmcad");
    if let Some(src) = stdin_src {
        child.stdin.as_mut().unwrap().write_all(src.as_bytes()).unwrap();
    }
    child.wait_with_output().unwrap()
}

fn parse_json(out: &Output) -> serde_json::Value {
    let txt = String::from_utf8(out.stdout.clone()).unwrap();
    serde_json::from_str(txt.trim()).unwrap_or_else(|e| panic!("invalid JSON ({e}): {txt}"))
}

#[test]
fn test_variant_sweep_out_dir_schema_and_partial_failure() {
    let dir = temp_dir("variants");
    let script_path = dir.join("gear.fp");
    let src = "\
d = 20
teeth = 12
r_bore = d * 0.2
g = gear(teeth, module=1.0, h=4, bore=r_bore, z0=0)
";
    std::fs::write(&script_path, src).unwrap();

    // schema --json advertises --variant and --out-dir
    let sch_out = run_cli(&["schema", "--json"], None);
    assert_eq!(sch_out.status.code(), Some(0));
    let sch_txt = String::from_utf8(sch_out.stdout).unwrap();
    assert!(sch_txt.contains("--variant") && sch_txt.contains("--out-dir"));

    // Multi-variant sweep exports deterministic files without mutating source script
    let out_dir = dir.join("out");
    let sw = run_cli(
        &[
            "eval",
            script_path.to_str().unwrap(),
            "--strict",
            "--variant",
            "d=10;teeth=16",
            "--variant",
            "d=15;teeth=24",
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(sw.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&sw.stderr));
    let j = parse_json(&sw);
    assert_eq!(j["ok"], true);
    assert_eq!(j["total"], 2);
    assert_eq!(j["passed"], 2);
    assert_eq!(j["failed"], 0);
    let vs = j["variants"].as_array().unwrap();
    assert_eq!(vs.len(), 2);
    assert_eq!(vs[0]["g"], 1);
    assert_eq!(vs[1]["g"], 1);
    assert!(out_dir.join("gear__d-10_teeth-16.glb").exists());
    assert!(out_dir.join("gear__d-15_teeth-24.glb").exists());
    assert_eq!(std::fs::read_to_string(&script_path).unwrap(), src);

    // Malformed --variant exits 1
    let bad = run_cli(&["eval", "-e", "b = box(2, 2, 2)", "--variant", "not_kv", "--json"], None);
    assert_eq!(bad.status.code(), Some(1));
    assert_eq!(parse_json(&bad)["ok"], false);

    // Partial --strict failure continuation exits 2 without aborting remaining passing variants
    let part_dir = dir.join("partial");
    let part_src = "\
flip = 0
b = box(2, 2, 2, z0=0)
  | deform(\"lattice\", corners=[
      (flip, -1, 0), (-flip, -1, 0), (flip, 1, 0), (-flip, 1, 0),
      (flip, -1, 2), (-flip, -1, 2), (flip, 1, 2), (-flip, 1, 2)
    ])
";
    let pf = dir.join("lat.fp");
    std::fs::write(&pf, part_src).unwrap();
    let po = run_cli(
        &[
            "eval",
            pf.to_str().unwrap(),
            "--strict",
            "--variant",
            "flip=-1",
            "--variant",
            "flip=1",
            "--variant",
            "flip=-2",
            "--out-dir",
            part_dir.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(po.status.code(), Some(2), "stdout={}", String::from_utf8_lossy(&po.stdout));
    let pj = parse_json(&po);
    assert_eq!(pj["ok"], false);
    assert_eq!(pj["exit_code"], 2);
    assert_eq!(pj["passed"], 2);
    assert_eq!(pj["failed"], 1);
    let pvs = pj["variants"].as_array().unwrap();
    assert_eq!(pvs[0]["ok"], true);
    assert_eq!(pvs[1]["ok"], false);
    assert_eq!(pvs[1]["exit_code"], 2);
    assert_eq!(pvs[2]["ok"], true);
    assert!(part_dir.join("lat__flip--1.glb").exists());
    assert!(!part_dir.join("lat__flip-1.glb").exists());
    assert!(part_dir.join("lat__flip--2.glb").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_open_at_genus_inspect_intent_and_baseline() {
    let dir = temp_dir("diag");

    // Closed torus reports g=1 in both text and JSON
    let tor_txt = run_cli(&["eval", "-e", "t = torus(10, 2)", "--strict"], None);
    assert_eq!(tor_txt.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&tor_txt.stdout).contains("g=1"));

    let tor_json = run_cli(&["eval", "-e", "t = torus(10, 2)", "--strict", "--json"], None);
    let tj = parse_json(&tor_json);
    assert_eq!(tj["parts"]["t"]["genus"], 1);
    assert!(tj["parts"]["t"].get("open_at").is_none());

    // Open leaky OBJ reports open_at in inspect --json and plain text
    let leaky = dir.join("open.obj");
    std::fs::write(
        &leaky,
        "v 0 0 0\nv 10 0 0\nv 10 10 0\nv 0 10 0\nf 1 2 3 4\n",
    )
    .unwrap();
    let ins_j = run_cli(&["inspect", leaky.to_str().unwrap(), "--strict", "--json"], None);
    assert_eq!(ins_j.status.code(), Some(2));
    let ij = parse_json(&ins_j);
    let oa = ij["open_at"].as_array().expect("inspect JSON open_at");
    assert_eq!(oa.len(), 3);

    let ins_t = run_cli(&["inspect", leaky.to_str().unwrap(), "--strict"], None);
    assert_eq!(ins_t.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&ins_t.stdout).contains("open_at=["));

    // Compatibility with --intent scene, join(), and --save-baseline / --baseline
    let base = dir.join("base.json");
    let scene_src = "a = box(4, 4, 4, z0=0)\nb = sphere(2.5, at=(2, 0, 2))\nc = join(a, b)\n";
    let sv = run_cli(
        &[
            "check",
            "-e",
            scene_src,
            "--intent",
            "scene",
            "--save-baseline",
            base.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(sv.status.code(), Some(0), "stdout={}", String::from_utf8_lossy(&sv.stdout));
    let cmp = run_cli(
        &[
            "check",
            "-e",
            scene_src,
            "--intent",
            "scene",
            "--baseline",
            base.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(cmp.status.code(), Some(0));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_pipe_def_macros_and_crlf_continuations() {
    let script = "def notch(p, w=1.0, h=4.0) = p | cut(box(w, w, h))\r\n\
def lift(p) = p | align(Z, min, 5)\r\n\
out = box(6, \\\r\n  6, \\\r\n  2, z0=0) \\\r\n\
  | notch(w=1.5) \\\r\n\
  | lift\r\n";
    let res = run_cli(&["eval", "--strict", "--json"], Some(script));
    assert_eq!(res.status.code(), Some(0), "stderr={} stdout={}", String::from_utf8_lossy(&res.stderr), String::from_utf8_lossy(&res.stdout));
    let j = parse_json(&res);
    assert_eq!(j["ok"], true);
    assert_eq!(j["parts"]["out"]["genus"], 1);
    assert!((j["parts"]["out"]["bbox_min"][2].as_f64().unwrap() - 5.0).abs() < 1e-6);
}

#[test]
fn test_unknown_variant_key_fails_exit_1() {
    let dir = temp_dir("unknown_var");
    let script_path = dir.join("gear.fp");
    let out_dir = dir.join("out");
    std::fs::write(&script_path, "d = 20\nteeth = 12\nb = box(d, teeth, 2, z0=0)\n").unwrap();
    let res = run_cli(
        &[
            "eval",
            script_path.to_str().unwrap(),
            "--strict",
            "--variant",
            "typo_d=10;teeth=16",
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(res.status.code(), Some(1), "stdout={} stderr={}", String::from_utf8_lossy(&res.stdout), String::from_utf8_lossy(&res.stderr));
    let j = parse_json(&res);
    assert_eq!(j["ok"], false);
    assert_eq!(j["failed"], 1);
    let err = j["variants"][0]["error"].as_str().unwrap();
    assert!(err.contains("unknown --variant parameter 'typo_d'"), "got: {err}");
    let entries = std::fs::read_dir(&out_dir).unwrap().count();
    assert_eq!(entries, 0, "must not export default geometry on unknown variant key");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_inverted_shell_and_allow_overlap_flag_preservation_cli() {
    for op in ["subsurf(1)", "decimate(0.8)"] {
        let src = format!(
            "b = box(2,2,2,z0=0) | deform(\"lattice\", corners=[(1,-1,0),(-1,-1,0),(1,1,0),(-1,1,0),(1,-1,2),(-1,-1,2),(1,1,2),(-1,1,2)]) | {op}\n"
        );
        let res = run_cli(&["eval", "--strict", "--json"], Some(&src));
        assert_eq!(res.status.code(), Some(2), "op={op} stdout={} stderr={}", String::from_utf8_lossy(&res.stdout), String::from_utf8_lossy(&res.stderr));
        let txt = format!("{}{}", String::from_utf8_lossy(&res.stdout), String::from_utf8_lossy(&res.stderr));
        assert!(txt.contains("inverted shell orientation"), "op={op} got: {txt}");
    }
    for op in ["deform(\"twist\", axis=z, angle=20)", "subsurf(1)", "decimate(0.8)"] {
        let src = format!(
            "_a = sphere(1.2, at=(0,0,0))\n_b = sphere(1.2, at=(0.8,0,0))\nc = join(_a, _b) | {op}\n"
        );
        let res = run_cli(&["eval", "--strict", "--json"], Some(&src));
        assert_eq!(res.status.code(), Some(0), "op={op} stdout={} stderr={}", String::from_utf8_lossy(&res.stdout), String::from_utf8_lossy(&res.stderr));
    }
}

#[test]
fn test_variant_sweep_cli_unit_override() {
    let dir = temp_dir("var_unit");
    let script_path = dir.join("u.fp");
    let out_glb = dir.join("u.glb");
    std::fs::write(&script_path, "units(\"mm\")\nx = 2\nb = box(x, 2, 2)\n").unwrap();
    let res = run_cli(
        &[
            "eval",
            script_path.to_str().unwrap(),
            "--strict",
            "--unit",
            "cm",
            "--variant",
            "x=2",
            "--out",
            out_glb.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(res.status.code(), Some(0), "stdout={} stderr={}", String::from_utf8_lossy(&res.stdout), String::from_utf8_lossy(&res.stderr));
    let j = parse_json(&res);
    assert_eq!(j["unit"], "cm");
    let bytes = std::fs::read(&out_glb).unwrap();
    let jlen = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&bytes[20..20 + jlen]).unwrap();
    let min_x = gltf["accessors"][0]["min"][0].as_f64().unwrap();
    let max_x = gltf["accessors"][0]["max"][0].as_f64().unwrap();
    assert!(((max_x - min_x) - 0.02).abs() < 1e-4, "expected 0.02 m span for 2 cm, got {}", max_x - min_x);
    let _ = std::fs::remove_dir_all(&dir);
}

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn mmcad_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mmcad")
}

fn mmcad_mcp_bin() -> PathBuf {
    let mut p = PathBuf::from(mmcad_bin());
    p.pop();
    p.push("mmcad-mcp");
    p
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mmcad_i37_{tag}_{}", std::process::id()));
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

fn run_mcp(lines: &[&str]) -> Vec<serde_json::Value> {
    let mut cmd = Command::new(mmcad_mcp_bin());
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn mmcad-mcp");
    let payload = format!("{}\n", lines.join("\n"));
    child.stdin.as_mut().unwrap().write_all(payload.as_bytes()).unwrap();
    drop(child.stdin.take());
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "mmcad-mcp stderr={}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn parse_json(out: &Output) -> serde_json::Value {
    let txt = String::from_utf8(out.stdout.clone()).unwrap();
    serde_json::from_str(txt.trim()).unwrap_or_else(|e| panic!("invalid JSON ({e}): {txt}"))
}

#[test]
fn test_assert_all_four_predicates_exit2_and_mcp_is_error() {
    // 1. Passing script covering all 4 predicates + component() nesting
    let pass_src = r#"
_plate = box(40, 20, 4, z0=0)
  | cut(cyl(2.0, 12, at=(10, 0, 2)), tag="m3_insert")
_boss = cyl(6, 5, at=(0, 0, 4), z0=4)
  | cut(cyl(2.0, 4, z0=5.5), tag="heat_insert")
flange = _plate
boss = _boss
_sub = component(box(4, 4, 2, z0=0), box(2, 2, 2, at=(6, 0, 0), z0=0))
nested = component(_sub, box(1, 1, 2, at=(10, 0, 0), z0=0))
assert clearance(flange, boss) == 0.0, "flush"
assert connected([flange, boss]), "joined"
assert grounded(flange, z=0.0, tol=0.01), "seated"
assert wall_around_hole(flange, "m3_insert") >= 7.0, "flange wall"
assert wall_around_hole(boss, "heat_insert") >= 3.5, "boss wall"
"#;
    let ok_out = run_cli(&["eval", "--strict", "--scene", "--json"], Some(pass_src));
    assert_eq!(
        ok_out.status.code(),
        Some(0),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&ok_out.stdout),
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let ok_j = parse_json(&ok_out);
    assert_eq!(ok_j["ok"], true);
    // nested volume = 4*4*2 + 2*2*2 + 1*1*2 = 32 + 8 + 2 = 42
    assert!((ok_j["parts"]["nested"]["volume"].as_f64().unwrap() - 42.0).abs() < 1e-4);

    // 2. Each failing predicate exits 2 with assertion_failed + witness coordinates at=[x,y,z]
    for (label, src) in [
        (
            "clearance_gap",
            "a = box(10, 10, 4, z0=0)\nb = box(10, 10, 4, at=(12, 0, 0), z0=0)\nassert clearance(a, b) >= 5.0, \"gap\"\n",
        ),
        (
            "clearance_penetration",
            "a = box(10, 10, 4, z0=0)\nb = box(10, 10, 4, at=(8, 0, 0), z0=0)\nassert clearance(a, b) >= 0.0, \"clash\"\n",
        ),
        (
            "connected_float",
            "a = box(10, 10, 4, z0=0)\nb = box(4, 4, 4, at=(20, 0, 0), z0=0)\nassert connected([a, b]), \"floating\"\n",
        ),
        (
            "grounded_hover",
            "a = box(10, 10, 4, z0=1.5)\nassert grounded(a, z=0.0, tol=0.01), \"hover\"\n",
        ),
        (
            "wall_around_hole_thin",
            "p = box(20, 10, 4, z0=0) | cut(cyl(4.2, 12), tag=\"tight\")\nassert wall_around_hole(p, \"tight\") >= 2.0, \"thin\"\n",
        ),
    ] {
        let out = run_cli(&["eval", "--strict", "--json"], Some(src));
        assert_eq!(
            out.status.code(),
            Some(2),
            "{label}: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let j = parse_json(&out);
        assert_eq!(j["ok"], false, "{label}");
        assert_eq!(j["exit_code"], 2, "{label}");
        assert_eq!(j["violations"][0]["code"], "assertion_failed", "{label}: {j}");
        assert!(j["at"].as_array().is_some_and(|a| a.len() == 3), "{label}: missing at coords {j}");
    }

    // 3. Variant sweep assert failure exits 2 while continuing remaining passing variants
    let var_src = "gap = 1\na = box(10, 10, 4, z0=0)\nb = box(10, 10, 4, at=(10 + gap, 0, 0), z0=0)\nassert clearance(a, b) >= 2.0, \"min gap\"\n";
    let v_out = run_cli(
        &["eval", "--strict", "--variant", "gap=1", "--variant", "gap=3", "--json"],
        Some(var_src),
    );
    assert_eq!(v_out.status.code(), Some(2));
    let vj = parse_json(&v_out);
    assert_eq!(vj["passed"], 1);
    assert_eq!(vj["failed"], 1);
    assert_eq!(vj["variants"][0]["code"], "assertion_failed");
    assert!(vj["variants"][0]["at"].as_array().is_some());

    // 4. Native mmcad-mcp returns isError: true with witness coords
    let mcp_req = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "eval",
            "arguments": {
                "code": "a = box(10, 10, 4, z0=2)\nassert grounded(a, z=0), \"bed\"",
                "strict": true
            }
        }
    })
    .to_string();
    let resps = run_mcp(&[&mcp_req]);
    assert_eq!(resps[0]["result"]["isError"], true);
    let txt = resps[0]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(txt.contains("assertion failed") && txt.contains("at=("), "txt={txt}");
}

#[test]
fn test_single_symbol_spec_lookup_and_reduction() {
    let full = run_cli(&["spec"], None);
    assert_eq!(full.status.code(), Some(0));
    let full_txt = String::from_utf8(full.stdout).unwrap();

    let topic = run_cli(&["spec", "--topic", "bevel"], None);
    assert_eq!(topic.status.code(), Some(0));
    let topic_txt = String::from_utf8(topic.stdout).unwrap();

    for sym in ["gear", "extrude2d", "assert", "bevel"] {
        let out = run_cli(&["spec", sym], None);
        assert_eq!(out.status.code(), Some(0), "sym={sym}");
        let txt = String::from_utf8(out.stdout).unwrap();
        assert!(txt.contains(sym), "sym={sym} got={txt}");
        assert!(
            (txt.len() as f64) <= 0.8 * (full_txt.len() as f64),
            "expected >=20% reduction vs full for {sym}: {} vs {}",
            txt.len(),
            full_txt.len()
        );
    }

    let bevel_sym = String::from_utf8(run_cli(&["spec", "bevel"], None).stdout).unwrap();
    assert!(
        (bevel_sym.len() as f64) <= 0.8 * (topic_txt.len() as f64),
        "expected >=20% reduction vs topic: {} vs {}",
        bevel_sym.len(),
        topic_txt.len()
    );
}

#[test]
fn test_case_insensitive_output_collision_refused_before_writes() {
    let dir = temp_dir("collision");
    let out_a = dir.join("Part.glb");
    let out_b = dir.join("part.glb");
    let res = run_cli(
        &[
            "eval",
            "-e",
            "b = box(10, 10, 10)",
            "--out",
            out_a.to_str().unwrap(),
            "--render",
            out_b.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(res.status.code(), Some(1));
    assert!(!out_a.exists() && !out_b.exists());
    let j = parse_json(&res);
    assert!(j["error"].as_str().unwrap().contains("collision"));

    // Variant sweep case-insensitive collision refuses BEFORE creating out-dir
    let var_dir = dir.join("never_created");
    let vres = run_cli(
        &[
            "eval",
            "-e",
            "mode = \"a\"\nb = box(10, 10, 10)",
            "--variant",
            "mode=\"Top\"",
            "--variant",
            "mode=\"top\"",
            "--out-dir",
            var_dir.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(vres.status.code(), Some(1));
    assert!(!var_dir.exists(), "out-dir must not be created on collision");

    // Native mmcad-mcp variants out_dir collision refusal before dir creation
    let mcp_dir = dir.join("mcp_never_created");
    let mcp_req = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "eval",
            "arguments": {
                "code": "mode = \"a\"\nb = box(10, 10, 10)",
                "variants": ["mode=\"Top\"", "mode=\"top\""],
                "out_dir": mcp_dir.to_str().unwrap()
            }
        }
    })
    .to_string();
    let mcp_resps = run_mcp(&[&mcp_req]);
    assert_eq!(mcp_resps[0]["result"]["isError"], true);
    assert!(!mcp_dir.exists(), "MCP out_dir must not be created on collision");

    let _ = std::fs::remove_dir_all(&dir);
}

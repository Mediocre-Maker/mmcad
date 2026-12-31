use std::io::Write;
use std::process::{Command, Stdio};

fn mmcad_mcp_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mmcad-mcp")
}

#[test]
fn test_mcp_schema_compactness_units_and_print_check() {
    let dir = std::env::temp_dir().join(format!("mmcad_mcp_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let p_3mf = dir.join("part.3mf");
    let p_step = dir.join("part.step");
    let p_glb = dir.join("part.glb");
    let p_scene_png = dir.join("scene.png");
    let p_scene_glb = dir.join("scene.glb");

    let requests = [
        serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        serde_json::json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "code": "units(\"mm\")\nenc = box(40, 30, 15, z0=0) | shell(2.0, open_top=true)",
                    "strict": true
                }
            }
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "inspect",
                "arguments": { "print_check": true, "bed": "256x256x256" }
            }
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "export",
                "arguments": { "path": p_3mf.to_str().unwrap() }
            }
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "export",
                "arguments": { "path": p_step.to_str().unwrap(), "unit": "cm" }
            }
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "export",
                "arguments": { "path": p_glb.to_str().unwrap(), "unit": "mm" }
            }
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": { "code": "thin = box(20, 20, 0.5, z0=0)", "strict": true }
            }
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "inspect",
                "arguments": { "print_check": true }
            }
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "code": "a = box(8, 4, 1, z0=0) | color(0.9, 0.2, 0.2)\nb = cyl(0.4, 2.0, at=(2, 0, 1), z0=1) | color(0.2, 0.4, 0.9)",
                    "strict": true
                }
            }
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "export",
                "arguments": { "path": p_scene_png.to_str().unwrap(), "scene": true, "size": 256 }
            }
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "export",
                "arguments": { "path": p_scene_glb.to_str().unwrap(), "scene": true }
            }
        }),
    ];

    let mut child = Command::new(mmcad_mcp_bin())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn mmcad-mcp");

    {
        let stdin = child.stdin.as_mut().unwrap();
        for r in &requests {
            writeln!(stdin, "{r}").unwrap();
        }
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());

    let lines: Vec<serde_json::Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 12);

    let tools = lines[1]["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 4);
    let schema_json = serde_json::to_string(tools).unwrap();
    assert!(
        schema_json.len() < 2250,
        "MCP tool schema bloated to {} bytes",
        schema_json.len()
    );
    assert!(schema_json.contains("gear(") && schema_json.contains("def "));

    assert_eq!(lines[2]["result"]["isError"].as_bool(), Some(false));
    let dfm_pass_txt = lines[3]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(dfm_pass_txt.contains("DFM [PASS"), "got: {dfm_pass_txt}");
    assert!(dfm_pass_txt.contains("bed: FIT"), "got: {dfm_pass_txt}");

    let tmf_bytes = std::fs::read(&p_3mf).unwrap();
    assert!(String::from_utf8_lossy(&tmf_bytes).contains(r#"unit="millimeter""#));
    let step_txt = std::fs::read_to_string(&p_step).unwrap();
    assert!(step_txt.contains("SI_UNIT(.CENTI.,.METRE.)"));

    let glb_bytes = std::fs::read(&p_glb).unwrap();
    let jlen = u32::from_le_bytes([glb_bytes[12], glb_bytes[13], glb_bytes[14], glb_bytes[15]]) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&glb_bytes[20..20 + jlen]).unwrap();
    let max_x = gltf["accessors"][0]["max"][0].as_f64().unwrap();
    let min_x = gltf["accessors"][0]["min"][0].as_f64().unwrap();
    assert!(((max_x - min_x) - 0.04).abs() < 1e-4);

    let dfm_fail_txt = lines[8]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(dfm_fail_txt.contains("DFM [FAIL"), "got: {dfm_fail_txt}");
    assert!(dfm_fail_txt.contains("thin_wall"), "got: {dfm_fail_txt}");

    assert_eq!(lines[9]["result"]["isError"].as_bool(), Some(false));
    assert_eq!(lines[10]["result"]["isError"].as_bool(), Some(false));
    assert_eq!(lines[11]["result"]["isError"].as_bool(), Some(false));
    let scene_png_bytes = std::fs::read(&p_scene_png).unwrap();
    assert!(scene_png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "MCP export(scene=true) .png must emit PNG, got {:?}", &scene_png_bytes[..8.min(scene_png_bytes.len())]);
    let scene_glb_bytes = std::fs::read(&p_scene_glb).unwrap();
    assert_eq!(&scene_glb_bytes[0..4], b"glTF");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_mcp_eval_variants_and_partial_failure() {
    let dir = std::env::temp_dir().join(format!("mmcad_mcp_var_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let var_dir = dir.join("out");

    let requests = [
        serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "code": "w = 1\nh = 1\nb = box(w, 2, h, z0=0)",
                    "variants": ["w=2;h=1", "w=4;h=2"],
                    "out_dir": var_dir.to_str().unwrap(),
                    "strict": true
                }
            }
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "code": "flip = 1\nb = box(2,2,2,z0=0) | deform(\"lattice\", corners=[(flip,-1,0),(-flip,-1,0),(flip,1,0),(-flip,1,0),(flip,-1,2),(-flip,-1,2),(flip,1,2),(-flip,1,2)])",
                    "variants": ["flip=-1", "flip=1"],
                    "strict": true
                }
            }
        }),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "code": "w = 1\nh = 1\nb = box(w, h, 1, z0=0)",
                    "variants": ["typo_w=2;h=1"],
                    "strict": true
                }
            }
        }),
    ];

    let mut child = Command::new(mmcad_mcp_bin())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn mmcad-mcp");
    {
        let stdin = child.stdin.as_mut().unwrap();
        for r in &requests {
            writeln!(stdin, "{r}").unwrap();
        }
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let lines: Vec<serde_json::Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines[1]["result"]["isError"].as_bool(), Some(false));
    let txt_ok = lines[1]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(txt_ok.contains("passed=2 failed=0"), "got: {txt_ok}");
    assert!(var_dir.join("part__w-2_h-1.glb").exists());
    assert!(var_dir.join("part__w-4_h-2.glb").exists());

    assert_eq!(lines[2]["result"]["isError"].as_bool(), Some(true));
    let txt_pf = lines[2]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(txt_pf.contains("passed=1 failed=1"), "got: {txt_pf}");

    assert_eq!(lines[3]["result"]["isError"].as_bool(), Some(true));
    let txt_unk = lines[3]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(txt_unk.contains("unknown --variant parameter 'typo_w'"), "got: {txt_unk}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_mcp_oversized_frame_and_empty_arg_validation() {
    let mut child = Command::new(mmcad_mcp_bin())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn mmcad-mcp");

    let oversized_comment = "#".repeat(8 * 1024 * 1024 + 128);
    let oversized_req = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"eval","arguments":{{"code":"{oversized_comment}"}}}}}}"#
    );

    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "{oversized_req}").unwrap();
        writeln!(stdin, r#"{{"jsonrpc":"2.0","id":2,"method":"ping"}}"#).unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"tx","arguments":{{"action":""}}}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"tx","arguments":{{"action":"checkpoint","tag":""}}}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{{"name":"export","arguments":{{"path":""}}}}}}"#
        )
        .unwrap();
    }

    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));

    let lines: Vec<serde_json::Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 5, "expected 5 JSON-RPC responses, got {}", lines.len());

    assert_eq!(lines[0]["error"]["code"].as_i64(), Some(-32600));
    let msg0 = lines[0]["error"]["message"].as_str().unwrap_or("");
    assert!(msg0.contains("exceeds maximum size"), "unexpected error message: {msg0}");

    assert_eq!(lines[1]["id"].as_i64(), Some(2));
    assert!(lines[1]["result"].is_object(), "expected ping recovery result: {}", lines[1]);

    for idx in [2, 3, 4] {
        assert_eq!(
            lines[idx]["result"]["isError"].as_bool(),
            Some(true),
            "expected isError=true for response {idx}: {}",
            lines[idx]
        );
    }
}

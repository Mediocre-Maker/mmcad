use serde_json::{json, Value};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn mmcad_mcp_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mmcad-mcp")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mmcad_i10_mcp_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_mcp(args: &[&str], env_vars: &[(&str, Option<&str>)], reqs: &[Value]) -> (std::process::ExitStatus, Vec<Value>, String) {
    let mut cmd = Command::new(mmcad_mcp_bin());
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for &(k, v_opt) in env_vars {
        match v_opt {
            Some(v) => {
                cmd.env(k, v);
            }
            None => {
                cmd.env_remove(k);
            }
        }
    }
    let mut child = cmd.spawn().expect("spawn mmcad-mcp");
    {
        let stdin = child.stdin.as_mut().unwrap();
        for r in reqs {
            writeln!(stdin, "{r}").unwrap();
        }
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8(out.stdout).unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    let lines: Vec<Value> = stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    (out.status, lines, stderr)
}

fn base64_decode(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in s.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("invalid base64 byte 0x{b:02x}"),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    out
}

fn png_dims(bytes: &[u8]) -> (u32, u32) {
    assert!(bytes.len() > 24, "PNG too short");
    assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&bytes[12..16], b"IHDR");
    let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    (w, h)
}

fn assert_draft07_node(node: &Value, path: &str) {
    let obj = node.as_object().unwrap_or_else(|| panic!("{path}: must be object"));
    for banned in [
        "$schema",
        "prefixItems",
        "unevaluatedProperties",
        "unevaluatedItems",
        "dependentSchemas",
        "dependentRequired",
        "minContains",
        "maxContains",
        "$defs",
        "$dynamicRef",
        "$dynamicAnchor",
        "$vocabulary",
        "contentSchema",
    ] {
        assert!(!obj.contains_key(banned), "{path}: banned keyword '{banned}'");
    }
    if let Some(items) = obj.get("items") {
        assert!(!items.is_boolean(), "{path}: boolean items banned");
        assert_eq!(obj.get("type").and_then(Value::as_str), Some("array"), "{path}: items requires type array");
        assert_draft07_node(items, &format!("{path}.items"));
    }
    if let Some(props) = obj.get("properties") {
        assert_eq!(obj.get("type").and_then(Value::as_str), Some("object"), "{path}: properties requires type object");
        for (k, v) in props.as_object().unwrap() {
            assert_draft07_node(v, &format!("{path}.properties.{k}"));
        }
    }
    if let Some(any_of) = obj.get("anyOf") {
        let arr = any_of.as_array().unwrap();
        assert!(!arr.is_empty());
        for (i, sub) in arr.iter().enumerate() {
            assert_draft07_node(sub, &format!("{path}.anyOf[{i}]"));
        }
    }
}

#[test]
fn test_issue10_draft07_schema_and_fused_eval_export() {
    let dir = temp_dir("fused");
    let p_3mf = dir.join("part.3mf");
    let p_glb = dir.join("scene.glb");
    let p_step = dir.join("part.step");
    let p_png = dir.join("preview.png");
    let p_svg = dir.join("blueprint.svg");
    let p_fail = dir.join("must_not_exist.glb");
    let p_col_a = dir.join("Dup.glb");
    let p_col_b = dir.join("dup.glb");

    let reqs = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "code": "base = box(40, 20, 4, z0=0)\nboss = cyl(6, 6, at=(10, 0, 4), z0=4)",
                    "export": [
                        p_3mf.to_str().unwrap(),
                        {"path": p_glb.to_str().unwrap(), "scene": true},
                        {"path": p_step.to_str().unwrap(), "part": "boss", "unit": "cm"},
                        {"path": p_png.to_str().unwrap(), "scene": true, "size": 128},
                        p_svg.to_str().unwrap()
                    ],
                    "inline": true,
                    "strict": true
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "code": "bad = box(",
                    "export": p_fail.to_str().unwrap()
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "code": "x = box(5, 5, 5)",
                    "export": [p_col_a.to_str().unwrap(), p_col_b.to_str().unwrap()]
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "code": "y = box(10, 10, 10)",
                    "export": {"path": p_fail.to_str().unwrap(), "part": "nonexistent_part"}
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "inspect",
                "arguments": {}
            }
        }),
    ];

    let (status, lines, stderr) = run_mcp(&[], &[("MMCAD_MCP_ROOT", None)], &reqs);
    assert!(status.success(), "stderr={stderr}");
    assert_eq!(lines.len(), 6);

    let tools = lines[0]["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 4);
    for t in tools {
        assert_draft07_node(&t["inputSchema"], t["name"].as_str().unwrap());
    }

    assert_eq!(lines[1]["result"]["isError"], false, "{}", lines[1]);
    let content1 = lines[1]["result"]["content"].as_array().unwrap();
    assert_eq!(content1.len(), 2, "expected text + inline image");
    let txt1 = content1[0]["text"].as_str().unwrap();
    assert!(txt1.contains("exported: "), "txt1={txt1}");
    assert_eq!(content1[1]["type"], "image");
    assert_eq!(content1[1]["mimeType"], "image/png");
    let inline_bytes = base64_decode(content1[1]["data"].as_str().unwrap());
    assert_eq!(png_dims(&inline_bytes), (128, 128));
    assert_eq!(inline_bytes, std::fs::read(&p_png).unwrap());

    assert!(String::from_utf8_lossy(&std::fs::read(&p_3mf).unwrap()).contains("millimeter"));
    assert_eq!(&std::fs::read(&p_glb).unwrap()[0..4], b"glTF");
    assert!(std::fs::read_to_string(&p_step).unwrap().contains("SI_UNIT(.CENTI.,.METRE.)"));
    assert!(std::fs::read_to_string(&p_svg).unwrap().contains("<svg"));

    // Failed eval, collision, and missing export part write zero files and roll back cleanly
    assert_eq!(lines[2]["result"]["isError"], true);
    assert_eq!(lines[3]["result"]["isError"], true);
    assert_eq!(lines[4]["result"]["isError"], true);
    assert!(!p_fail.exists());
    assert!(!p_col_a.exists() && !p_col_b.exists());
    // Scene should still have only base & boss (y rolled back)
    let txt5 = lines[5]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(txt5.contains("unchanged: base, boss"), "got: {txt5}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_issue10_delta_observe_and_inline_png_parity() {
    let dir = temp_dir("delta");
    let p_glb = dir.join("out.glb");
    let reqs = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "code": "units(\"mm\")\nbase = box(40, 24, 4, z0=0)\nboss = cyl(8, 6, at=(-10, 0, 4), z0=4)\ncap = cyl(8, 4, at=(10, 0, 4), z0=4)"
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "code": "cap = cap | bevel(top_rim, 0.6) | cut(cyl(3, 20, at=(10, 0, 0)))"
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "inspect", "arguments": {} }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": { "name": "inspect", "arguments": { "full": true, "inline": true, "size": 128 } }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": { "name": "export", "arguments": { "inline": true, "size": 160 } }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": { "name": "export", "arguments": { "path": p_glb.to_str().unwrap(), "scene": true, "inline": true, "size": 192 } }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": { "name": "eval", "arguments": { "code": "broken = box(" } }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": { "name": "inspect", "arguments": {} }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": { "name": "tx", "arguments": { "action": "reset" } }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": { "name": "eval", "arguments": { "code": "only = box(10, 10, 10, z0=0)" } }
        }),
    ];

    let (status, lines, stderr) = run_mcp(&[], &[("MMCAD_MCP_ROOT", None)], &reqs);
    assert!(status.success(), "stderr={stderr}");

    let t1 = lines[0]["result"]["content"][0]["text"].as_str().unwrap();
    let t2 = lines[1]["result"]["content"][0]["text"].as_str().unwrap();
    let t3 = lines[2]["result"]["content"][0]["text"].as_str().unwrap();
    let t4 = lines[3]["result"]["content"][0]["text"].as_str().unwrap();

    assert!(t1.contains("- base:") && t1.contains("- boss:") && t1.contains("- cap:"));
    assert!(t2.contains("(delta: +0 ~1 -0 =2)"), "t2={t2}");
    assert!(t2.contains("- cap:") && !t2.contains("- base:") && !t2.contains("- boss:"));
    assert!(t2.contains("unchanged: base, boss"));
    assert!(t2.len() < t1.len());
    assert!(t3.contains("(unchanged: base, boss, cap)"), "t3={t3}");
    assert!(t3.len() < t4.len() / 3);
    assert!(t4.contains("- base:") && t4.contains("- boss:") && t4.contains("- cap:"));

    let c4 = lines[3]["result"]["content"].as_array().unwrap();
    assert_eq!(png_dims(&base64_decode(c4[1]["data"].as_str().unwrap())), (128, 128));
    let c5 = lines[4]["result"]["content"].as_array().unwrap();
    assert!(c5[0]["text"].as_str().unwrap().contains("inline preview"));
    assert_eq!(png_dims(&base64_decode(c5[1]["data"].as_str().unwrap())), (160, 160));
    let c6 = lines[5]["result"]["content"].as_array().unwrap();
    assert_eq!(png_dims(&base64_decode(c6[1]["data"].as_str().unwrap())), (192, 192));
    assert!(p_glb.exists());

    // Error must not clear last_observed
    assert_eq!(lines[6]["result"]["isError"], true);
    assert!(lines[7]["result"]["content"][0]["text"].as_str().unwrap().contains("(unchanged: base, boss, cap)"));

    // Reset clears last_observed
    assert_eq!(lines[8]["result"]["isError"], false);
    let t10 = lines[9]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(t10.contains("- only:") && !t10.contains("(delta:"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_issue10_mcp_root_and_env_sandbox_guards() {
    let base = temp_dir("sandbox");
    let root = base.join("a");
    let prefix_spoof = base.join("ab");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&prefix_spoof).unwrap();

    // Generate fixture GLBs using mmcad-mcp itself inside root and prefix_spoof
    let ok_glb = root.join("ok.glb");
    let secret_glb = prefix_spoof.join("secret.glb");
    let (st_seed, _, _) = run_mcp(
        &[],
        &[("MMCAD_MCP_ROOT", None)],
        &[
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "p = box(10, 10, 10, z0=0)", "export": [ok_glb.to_str().unwrap(), secret_glb.to_str().unwrap()]}}}),
        ],
    );
    assert!(st_seed.success());

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink(&secret_glb, root.join("link_escape.glb")).unwrap();
        symlink(prefix_spoof.join("broken_target.glb"), root.join("broken_escape.glb")).unwrap();
        symlink(&prefix_spoof, root.join("dir_escape")).unwrap();
        symlink(prefix_spoof.join("../a/ok.glb"), root.join("bounce_escape.glb")).unwrap();
    }

    // Fail-closed startup checks
    for bad_args in [
        vec!["--root", base.join("does_not_exist").to_str().unwrap()],
        vec!["--root", ok_glb.to_str().unwrap()],
        vec!["--root", ""],
    ] {
        let (st, _, err) = run_mcp(&bad_args, &[("MMCAD_MCP_ROOT", None)], &[]);
        assert!(!st.success(), "expected startup failure for {bad_args:?}");
        assert!(err.contains("ERR:"), "err={err}");
    }
    let (st_env_bad, _, _) = run_mcp(&[], &[("MMCAD_MCP_ROOT", Some(""))], &[]);
    assert!(!st_env_bad.success());

    // --root overrides invalid MMCAD_MCP_ROOT
    let reqs = [
        // Allowed relative read + write
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "p = load(\"ok.glb\")", "export": "nested.glb"}}}),
        // Blocked read escapes
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "p = load(\"../ab/secret.glb\")"}}}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": format!("p = load(\"{}\")", secret_glb.display())}}}),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "p = load(\"link_escape.glb\")"}}}),
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "p = load(\"dir_escape/secret.glb\")"}}}),
        // preserve_scene=true read escape
        json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": format!("load(\"{}\", preserve_scene=true)", secret_glb.display())}}}),
        // tx(reset) must keep sandbox active
        json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "tx", "arguments": {"action": "reset"}}}),
        json!({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "p = load(\"../ab/secret.glb\")"}}}),
        // Blocked write escapes (export, fused eval, variants out_dir, broken symlink, nonexistent/../)
        json!({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "p = box(4, 4, 4)"}}}),
        json!({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "export", "arguments": {"path": "../ab/evil.glb"}}}),
        json!({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "export", "arguments": {"path": prefix_spoof.join("evil2.glb").to_str().unwrap()}}}),
        json!({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "export", "arguments": {"path": "broken_escape.glb"}}}),
        json!({"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "export", "arguments": {"path": "dir_escape/evil3.glb"}}}),
        json!({"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "export", "arguments": {"path": "newdir/../../ab/evil4.glb"}}}),
        json!({"jsonrpc": "2.0", "id": 15, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "s = 1\nb = box(s, 2, 2)", "variants": ["s=2"], "out_dir": "../ab/var_escape"}}}),
        json!({"jsonrpc": "2.0", "id": 16, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "p = load(\"bounce_escape.glb\")"}}}),
        json!({"jsonrpc": "2.0", "id": 17, "method": "tools/call", "params": {"name": "export", "arguments": {"path": "bounce_escape.glb"}}}),
    ];

    let (st, lines, stderr) = run_mcp(
        &["--root", root.to_str().unwrap()],
        &[("MMCAD_MCP_ROOT", Some("/definitely/missing/env/root"))],
        &reqs,
    );
    assert!(st.success(), "stderr={stderr}");
    assert_eq!(lines[0]["result"]["isError"], false, "{}", lines[0]);
    assert!(root.join("nested.glb").exists());

    for idx in [1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14, 15, 16] {
        assert_eq!(
            lines[idx]["result"]["isError"], true,
            "expected sandbox error at idx={idx}: {}",
            lines[idx]
        );
        let msg = lines[idx]["result"]["content"][0]["text"].as_str().unwrap();
        assert!(msg.contains("sandbox violation"), "idx={idx} msg={msg}");
    }
    assert!(!prefix_spoof.join("evil.glb").exists());
    assert!(!prefix_spoof.join("evil2.glb").exists());
    assert!(!prefix_spoof.join("evil3.glb").exists());
    assert!(!prefix_spoof.join("evil4.glb").exists());
    assert!(!prefix_spoof.join("broken_target.glb").exists());
    assert!(!prefix_spoof.join("var_escape").exists());

    let _ = std::fs::remove_dir_all(&base);
}

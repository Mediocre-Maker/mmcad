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

    // BLOCKING-1: ancestor-spine bounce symlinks (read & write) fail closed; symlinked --root works
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let ext_read_link = base.join("ext_read_link");
        let ext_write_link = base.join("ext_write_link");
        symlink(&ok_glb, &ext_read_link).unwrap();
        symlink(root.join("written_via_outside_link.glb"), &ext_write_link).unwrap();
        symlink(&ext_read_link, root.join("bounce_anc_read.glb")).unwrap();
        symlink(&ext_write_link, root.join("bounce_anc_write.glb")).unwrap();
        let sym_root = base.join("sym_root");
        symlink(&root, &sym_root).unwrap();

        let bounce_reqs = [
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "p = load(\"bounce_anc_read.glb\")"}}}),
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "p = box(4, 4, 4)", "export": "bounce_anc_write.glb"}}}),
            json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "p = box(4, 4, 4)"}}}),
            json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "export", "arguments": {"path": "bounce_anc_write.glb"}}}),
        ];
        let (st_b, lines_b, _) = run_mcp(&["--root", root.to_str().unwrap()], &[("MMCAD_MCP_ROOT", None)], &bounce_reqs);
        assert!(st_b.success());
        for idx in [0, 1, 3] {
            assert_eq!(lines_b[idx]["result"]["isError"], true, "idx={idx}: {}", lines_b[idx]);
            assert!(
                lines_b[idx]["result"]["content"][0]["text"].as_str().unwrap().contains("sandbox violation"),
                "idx={idx}: {}",
                lines_b[idx]
            );
        }
        assert!(!root.join("written_via_outside_link.glb").exists());

        let sym_reqs = [
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "p = load(\"ok.glb\")", "export": "via_sym_root.glb"}}}),
        ];
        let (st_s, lines_s, _) = run_mcp(&["--root", sym_root.to_str().unwrap()], &[("MMCAD_MCP_ROOT", None)], &sym_reqs);
        assert!(st_s.success());
        assert_eq!(lines_s[0]["result"]["isError"], false, "{}", lines_s[0]);
        assert!(root.join("via_sym_root.glb").exists());
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn test_issue10_atomic_exports_and_tx_undo() {
    let dir = temp_dir("atomic");
    let first = dir.join("first.glb");
    let missing_sub = dir.join("missing_subdir").join("second.glb");
    let existing_dir = dir.join("existing_dir.glb");
    std::fs::create_dir_all(&existing_dir).unwrap();
    let keep = dir.join("keep.glb");
    std::fs::write(&keep, b"ORIGINAL").unwrap();

    let reqs = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "a = box(4, 4, 4)", "export": [first.to_str().unwrap(), missing_sub.to_str().unwrap()]}}}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "inspect", "arguments": {}}}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "b = box(4, 4, 4)", "export": [first.to_str().unwrap(), existing_dir.to_str().unwrap()]}}}),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "c = box(4, 4, 4)", "export": [keep.to_str().unwrap(), missing_sub.to_str().unwrap()]}}}),
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "tx", "arguments": {"action": "undo"}}}),
    ];
    let (st, lines, stderr) = run_mcp(&[], &[("MMCAD_MCP_ROOT", None)], &reqs);
    assert!(st.success(), "stderr={stderr}");
    assert_eq!(lines[0]["result"]["isError"], true);
    assert!(!first.exists(), "mid-array missing subdir leaked first.glb");
    assert!(lines[1]["result"]["content"][0]["text"].as_str().unwrap().contains("parts=0"));
    assert_eq!(lines[2]["result"]["isError"], true);
    assert!(!first.exists(), "mid-array existing_dir leaked first.glb");
    assert_eq!(lines[3]["result"]["isError"], true);
    assert_eq!(std::fs::read(&keep).unwrap(), b"ORIGINAL");
    assert_eq!(lines[4]["result"]["isError"], true, "failed fused eval must not leave undo entry");

    let leftover = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            n.starts_with(".mmcad_tmp_") || n.starts_with(".mmcad_bak_")
        })
        .count();
    assert_eq!(leftover, 0);

    // Unconfined bare relative filename export must succeed (Path::parent("") -> ".")
    let mut cmd = Command::new(mmcad_mcp_bin());
    cmd.current_dir(&dir)
        .env_remove("MMCAD_MCP_ROOT")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "r = box(3, 3, 3)", "export": "bare_rel.glb"}}})
        )
        .unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let resp: Value = serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap();
    assert_eq!(resp["result"]["isError"], false, "{resp}");
    assert!(dir.join("bare_rel.glb").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_issue10_delta_fingerprints_and_parity_fixes() {
    let dir = temp_dir("fp_parity");
    let p_scene_3mf = dir.join("scene.3mf");
    let p_svg = dir.join("only.svg");
    let p_small = dir.join("small.png");

    let probes: &[(&str, &str, &str)] = &[
        ("color", "p = box(10, 10, 10) | color((0.2, 0.4, 0.8))", "p = box(10, 10, 10) | color((0.9, 0.1, 0.1))"),
        ("mat", "p = box(10, 10, 10) | mat(\"steel\", color=(0.5, 0.5, 0.5), metallic=0.9, roughness=0.2)", "p = box(10, 10, 10) | mat(\"copper\", color=(0.8, 0.4, 0.3), metallic=0.3, roughness=0.7)"),
        ("meta", "p = box(10, 10, 10) | pivot(0, 0, 0) | socket(\"s1\", at=(0, 0, 1)) | extras(k=1) | intent(\"fit\")", "p = box(10, 10, 10) | pivot(1, 2, 3) | socket(\"s1\", at=(0, 0, 2)) | extras(k=2) | intent(\"seal\")"),
        ("standalone_socket", "p = box(10, 10, 10)", "socket(\"mount_top\", pos=(0, 0, 10))"),
        ("sub_rounding_move_m", "units(\"m\")\np = box(1, 1, 1, z0=0)", "p = p | move(0.004, 0, 0)"),
        ("mirror_cone_flip_z", "p = cone(5, 0, 10, z0=0)", "p = cone(5, 0, 10, z0=0) | mirror(z, union=false)"),
    ];
    for &(label, code1, code2) in probes {
        let reqs = [
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": code1}}}),
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": code2}}}),
        ];
        let (st, lines, stderr) = run_mcp(&[], &[("MMCAD_MCP_ROOT", None)], &reqs);
        assert!(st.success(), "{label}: stderr={stderr}");
        assert_eq!(lines[0]["result"]["isError"], false, "{label}: {}", lines[0]);
        assert_eq!(lines[1]["result"]["isError"], false, "{label}: {}", lines[1]);
        let t2 = lines[1]["result"]["content"][0]["text"].as_str().unwrap();
        assert!(!t2.contains("(delta: +0 ~0 -0 ="), "{label}: false zero delta: {t2}");
        assert!(!t2.contains("unchanged: p"), "{label}: false unchanged part p: {t2}");
    }

    // NON-BLOCKING-3 parity checks
    let parity_reqs = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "eval", "arguments": {"code": "a = box(10, 10, 10, z0=0)\nb = box(10, 10, 10, at=(20, 0, 0), z0=0)"}}}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "export", "arguments": {"path": p_scene_3mf.to_str().unwrap(), "scene": true}}}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "inspect", "arguments": {"topic": "   "}}}),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "export", "arguments": {"path": p_svg.to_str().unwrap()}}}),
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "export", "arguments": {"inline": true, "size": 96}}}),
        json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "export", "arguments": {"path": p_small.to_str().unwrap(), "inline": true, "size": 96}}}),
    ];
    let (st, lines, stderr) = run_mcp(&[], &[("MMCAD_MCP_ROOT", None)], &parity_reqs);
    assert!(st.success(), "stderr={stderr}");
    let t_3mf = lines[1]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(t_3mf.contains("V=16") && t_3mf.contains("vol=2000.000"), "t_3mf={t_3mf}");
    assert_eq!(lines[2]["result"]["isError"], true);
    #[cfg(not(feature = "mmcad-model"))]
    let expected_topic_err = "ERR: unknown spec topic or symbol '' (valid topics: hardsurface, nature, deform, curves, uv, remesh, scene, print)";
    #[cfg(feature = "mmcad-model")]
    let expected_topic_err = "ERR: unknown spec topic or symbol '' (valid topics: hardsurface, nature, deform, curves, uv, remesh, scene, print, model)";
    assert_eq!(
        lines[2]["result"]["content"][0]["text"],
        expected_topic_err
    );
    assert_eq!(
        lines[3]["result"]["content"][0]["text"],
        format!("OK drew engineering blueprint '{}'", p_svg.display())
    );
    let t_inline = lines[4]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(t_inline.contains("128x128"), "t_inline={t_inline}");
    assert_eq!(png_dims(&base64_decode(lines[4]["result"]["content"][1]["data"].as_str().unwrap())), (128, 128));
    let t_small = lines[5]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(t_small.contains("128x128"), "t_small={t_small}");
    assert_eq!(png_dims(&base64_decode(lines[5]["result"]["content"][1]["data"].as_str().unwrap())), (128, 128));

    let _ = std::fs::remove_dir_all(&dir);
}

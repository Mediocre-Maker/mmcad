//! mmcad-mcp: Thin, minimal-schema, model-agnostic stdio JSON-RPC MCP server.
//!
//! Designed specifically for minimal context-window schema tax (<650 tokens total across
//! all tools!) with 4 composable stateful tools:
//!   1. `eval`     — Execute Mmcad modeling script (transactional; returns compact ~120-tok state + diff)
//!   2. `inspect`  — Return compact spatial/topological summary + face tags without mutating state
//!   3. `tx`       — Instant copy-on-write snapshot/rollback/undo/reset (`checkpoint`, `rollback`, `undo`, `reset`)
//!   4. `export`   — Export scene or single part to `.glb`, `.obj`, `.stl` (or `.blend` via bridge)

use mmcad_core::{parse_bed_mm, LengthUnit, PrintCheckConfig, RenderView, Scene};
use mmcad_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

fn tools_schema() -> Value {
    json!([
        {
            "name": "eval",
            "description": SPEC_PIPE,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": { "type": "string" },
                    "strict": { "type": "boolean" },
                    "variants": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["code"]
            }
        },
        {
            "name": "inspect",
            "description": "State|print_check|topic",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "topic": { "type": "string" },
                    "print_check": { "type": "boolean" }
                }
            }
        },
        {
            "name": "tx",
            "description": "Snapshot tx",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["checkpoint", "rollback", "undo", "reset"] },
                    "tag": { "type": "string" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "export",
            "description": "glb|step|3mf|stl|obj|svg|png",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "part": { "type": "string" },
                    "unit": { "type": "string" },
                    "scene": { "type": "boolean" },
                    "size": { "type": "integer" }
                },
                "required": ["path"]
            }
        }
    ])
}

fn parse_mcp_bed(val: &Value) -> Result<[f64; 3], String> {
    if let Some(s) = val.as_str() {
        return parse_bed_mm(s);
    }
    if let Some(arr) = val.as_array() {
        if arr.len() == 3 {
            let mut dims = [0.0f64; 3];
            for (i, v) in arr.iter().enumerate() {
                let x = v.as_f64().ok_or("bed dimensions must be numbers")?;
                if !x.is_finite() || x <= 0.0 {
                    return Err("bed dimensions must be finite and positive".into());
                }
                dims[i] = x;
            }
            return Ok(dims);
        }
    }
    Err("bed must be 'WxDxH' string or [W, D, H] mm array".into())
}

fn handle_tool_call(scene: &mut Scene, name: &str, args: &Value) -> (bool, String) {
    match name {
        "eval" => {
            let Some(code) = args.get("code").and_then(|v| v.as_str()) else {
                return (true, "ERR: missing 'code' string".into());
            };
            let strict = args.get("strict").and_then(|v| v.as_bool()).unwrap_or(true);
            if let Some(vars_val) = args.get("variants").filter(|v| !v.is_null()) {
                let Some(arr) = vars_val.as_array() else {
                    return (true, "ERR: 'variants' must be an array of 'k=v;...' strings".into());
                };
                if arr.is_empty() {
                    return (true, "ERR: 'variants' must not be empty".into());
                }
                let mut parsed = Vec::with_capacity(arr.len());
                for item in arr {
                    let spec = if let Some(s) = item.as_str() {
                        s.to_string()
                    } else if let Some(obj) = item.as_object() {
                        obj.iter()
                            .map(|(k, v)| format!("{k}={v}"))
                            .collect::<Vec<_>>()
                            .join(";")
                    } else {
                        return (true, "ERR: each variant must be a 'k=v;...' string or object".into());
                    };
                    match mmcad_lang::parse_variant_spec(&spec) {
                        Ok(pv) => parsed.push(pv),
                        Err(e) => return (true, format!("ERR: {e}")),
                    }
                }
                let out_dir = args.get("out_dir").and_then(|v| v.as_str()).map(PathBuf::from);
                if let Some(ref dir) = out_dir {
                    let mut seen: Vec<(String, String)> = Vec::with_capacity(parsed.len());
                    for pv in &parsed {
                        let p = dir.join(format!("part__{}.glb", pv.slug));
                        let key = p.to_string_lossy().replace('\\', "/").to_lowercase();
                        let disp = p.display().to_string();
                        if let Some((_, prev)) = seen.iter().find(|(k, _)| k == &key) {
                            return (
                                true,
                                format!("ERR: case-insensitive output path collision: '{prev}' and '{disp}'"),
                            );
                        }
                        seen.push((key, disp));
                    }
                    if let Err(e) = std::fs::create_dir_all(dir) {
                        return (true, format!("ERR: cannot create out_dir '{}': {e}", dir.display()));
                    }
                }
                let is_scene = args.get("scene").and_then(|v| v.as_bool()).unwrap_or(false);
                let mut lines = Vec::with_capacity(parsed.len() + 1);
                let mut passed = 0usize;
                let mut failed = 0usize;
                let mut last_ok: Option<Scene> = None;
                let t0 = std::time::Instant::now();
                for pv in &parsed {
                    let mut sc = scene.clone();
                    sc.strict_manifold = strict;
                    match mmcad_lang::eval_script_with_variant(&mut sc, Dialect::Pipe, code, pv) {
                        Ok(obs) => {
                            let mut out_note = String::new();
                            if let Some(ref dir) = out_dir {
                                let path = dir.join(format!("part__{}.glb", pv.slug));
                                let exp_res = if is_scene {
                                    sc.export_scene_glb_with_warnings(true, sc.unit)
                                        .and_then(|(b, _)| std::fs::write(&path, b).map_err(|e| mmcad_core::SceneError::OpFailed(e.to_string())))
                                } else {
                                    sc.export_with_unit(&path, None, sc.unit).map(|_| ())
                                };
                                if let Err(e) = exp_res {
                                    failed += 1;
                                    lines.push(format!("- {}: FAIL export: {e}", pv.raw));
                                    continue;
                                }
                                out_note = format!(" out={}", path.display());
                            }
                            passed += 1;
                            if let Some(last_name) = sc.last_part_name() {
                                if let Some(inv) = obs.parts.get(last_name) {
                                    let open_s = inv
                                        .open_at
                                        .map(|p| format!(" open_at=[{:.3},{:.3},{:.3}]", p[0], p[1], p[2]))
                                        .unwrap_or_default();
                                    lines.push(format!(
                                        "- {}: OK V={} F={} WT={} NM={} B={} g={} vol={:.3} size=[{:.2},{:.2},{:.2}]{open_s}{out_note}",
                                        pv.raw,
                                        inv.verts,
                                        inv.faces,
                                        if inv.watertight { "ok" } else { "BAD" },
                                        inv.non_manifold_edges,
                                        inv.boundary_edges,
                                        inv.genus,
                                        inv.volume,
                                        inv.size[0],
                                        inv.size[1],
                                        inv.size[2],
                                    ));
                                }
                            } else {
                                lines.push(format!("- {}: OK parts={}{out_note}", pv.raw, obs.parts.len()));
                            }
                            last_ok = Some(sc);
                        }
                        Err(e) => {
                            failed += 1;
                            lines.push(format!("- {}: FAIL {e}", pv.raw));
                        }
                    }
                }
                if let Some(ok_sc) = last_ok {
                    *scene = ok_sc;
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                lines.insert(
                    0,
                    format!(
                        "VARIANTS [{ms:.2}ms] total={} passed={passed} failed={failed}",
                        parsed.len()
                    ),
                );
                return (failed > 0, lines.join("\n"));
            }
            scene.strict_manifold = strict;
            match eval_script(scene, Dialect::Pipe, code) {
                Ok(obs) => (false, obs.text),
                Err(e) => (true, format!("ERR: {e}")),
            }
        }
        "inspect" => {
            if let Some(topic) = args.get("topic").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                match spec_topic(topic) {
                    Ok(s) => (false, s.to_string()),
                    Err(e) => (true, format!("ERR: {e}")),
                }
            } else if args.get("print_check").and_then(|v| v.as_bool()).unwrap_or(false) {
                let part = args.get("part").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
                let unit = match args.get("unit").and_then(|v| v.as_str()) {
                    Some(u) => match LengthUnit::parse(u) {
                        Ok(parsed) => parsed,
                        Err(e) => return (true, format!("ERR: {e}")),
                    },
                    None => scene.unit,
                };
                let min_wall_mm = args.get("min_wall").and_then(|v| v.as_f64()).unwrap_or(0.8);
                if !min_wall_mm.is_finite() || min_wall_mm <= 0.0 {
                    return (true, "ERR: min_wall must be finite and positive".into());
                }
                let max_overhang_deg = args.get("max_overhang").and_then(|v| v.as_f64()).unwrap_or(45.0);
                if !max_overhang_deg.is_finite() || max_overhang_deg <= 0.0 || max_overhang_deg >= 90.0 {
                    return (true, "ERR: max_overhang must be between 0 and 90 degrees".into());
                }
                let bed_mm = match args.get("bed") {
                    Some(b) if !b.is_null() => match parse_mcp_bed(b) {
                        Ok(dims) => Some(dims),
                        Err(e) => return (true, format!("ERR: {e}")),
                    },
                    _ => None,
                };
                let cfg = PrintCheckConfig {
                    unit,
                    min_wall_mm,
                    max_overhang_deg,
                    bed_mm,
                };
                match scene.check_printability(part, &cfg) {
                    Ok(report) => (false, report.summary_text()),
                    Err(e) => (true, format!("ERR: {e}")),
                }
            } else {
                (false, scene.observe(0.0, None).text)
            }
        }
        "tx" => {
            let action = match args.get("action").and_then(|v| v.as_str()) {
                Some(s) if !s.trim().is_empty() => s,
                _ => return (true, "ERR: missing or empty 'action' string".into()),
            };
            let tag = match args.get("tag") {
                None | Some(Value::Null) => "default",
                Some(v) => match v.as_str() {
                    Some(s) if !s.trim().is_empty() => s,
                    _ => return (true, "ERR: 'tag' must be a non-empty string".into()),
                },
            };
            let res: Result<String, String> = match action {
                "checkpoint" => {
                    scene.checkpoint(tag);
                    Ok(format!("OK checkpoint '{tag}' saved (parts={})", scene.part_names().len()))
                }
                "rollback" => scene
                    .rollback(tag)
                    .map(|_| format!("OK rolled back to '{tag}'\n{}", scene.observe(0.0, None).text))
                    .map_err(|e| e.to_string()),
                "undo" => scene
                    .undo()
                    .map(|_| format!("OK undo\n{}", scene.observe(0.0, None).text))
                    .map_err(|e| e.to_string()),
                "reset" => {
                    *scene = Scene::new();
                    Ok("OK scene reset".into())
                }
                _ => Err(format!("unknown tx action '{action}'")),
            };
            match res {
                Ok(msg) => (false, msg),
                Err(e) => (true, format!("ERR: {e}")),
            }
        }
        "export" => {
            let Some(p) = args.get("path").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) else {
                return (true, "ERR: missing or empty 'path'".into());
            };
            let part = args.get("part").and_then(|v| v.as_str());
            let unit = match args.get("unit").and_then(|v| v.as_str()) {
                Some(u) => match LengthUnit::parse(u) {
                    Ok(parsed) => parsed,
                    Err(e) => return (true, format!("ERR: {e}")),
                },
                None => scene.unit,
            };
            let path = PathBuf::from(p);
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            let is_scene = args.get("scene").and_then(|v| v.as_bool()).unwrap_or(false);
            let view = match args.get("view").and_then(|v| v.as_str()) {
                Some(v) => match RenderView::parse(v) {
                    Ok(parsed) => parsed,
                    Err(e) => return (true, format!("ERR: {e}")),
                },
                None => RenderView::Quad,
            };
            if ext == "png" {
                let sz = args.get("size").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
                let t0 = std::time::Instant::now();
                let res = if is_scene {
                    scene.render_scene_preview(&path, sz, view)
                } else {
                    scene.render_preview_view(&path, part, sz, view)
                };
                match res {
                    Ok(()) => {
                        let scope = if is_scene { "scene" } else { view.as_str() };
                        (
                            false,
                            format!(
                                "OK rendered {sz}x{sz} {scope} preview '{p}' [{:.2}ms]",
                                t0.elapsed().as_secs_f64() * 1000.0
                            ),
                        )
                    }
                    Err(e) => (true, format!("ERR: {e}")),
                }
            } else if ext == "svg" {
                let res = if is_scene {
                    scene.export_scene_blueprint_svg(&path)
                } else {
                    scene.export_blueprint_svg(&path, part)
                };
                match res {
                    Ok(()) => (false, format!("OK drew engineering blueprint '{p}'")),
                    Err(e) => (true, format!("ERR: {e}")),
                }
            } else if is_scene {
                if ext == "glb" || ext.is_empty() {
                    match scene.export_scene_glb_with_warnings(true, unit) {
                        Ok((bytes, warnings)) => match std::fs::write(&path, &bytes) {
                            Ok(()) => {
                                let mut msg = format!(
                                    "OK exported multi-node scene '{p}' unit={unit} ({} bytes, parts={})",
                                    bytes.len(),
                                    scene.part_names().len()
                                );
                                if !warnings.is_empty() {
                                    msg.push_str(&format!("\nWARN: {}", warnings.join(" | ")));
                                }
                                (false, msg)
                            }
                            Err(e) => (true, format!("ERR: {e}")),
                        },
                        Err(e) => (true, format!("ERR: {e}")),
                    }
                } else {
                    let merged = match scene.all_parts_merged() {
                        Ok(m) => m,
                        Err(e) => return (true, format!("ERR: {e}")),
                    };
                    match mmcad_core::export::export_mesh_with_unit(&merged, &path, unit) {
                        Ok(()) => {
                            let inv = mmcad_core::MeshInvariants::compute(&merged);
                            (
                                false,
                                format!(
                                    "OK exported scene '{p}' unit={unit} V={} F={} WT={} NM={} vol={:.3}",
                                    inv.verts, inv.faces, inv.watertight, inv.non_manifold_edges, inv.volume
                                ),
                            )
                        }
                        Err(e) => (true, format!("ERR: {e}")),
                    }
                }
            } else {
                match scene.export_with_unit(&path, part, unit) {
                    Ok(inv) => (
                        false,
                        format!(
                            "OK exported '{p}' unit={unit} V={} F={} WT={} NM={} vol={:.3}",
                            inv.verts, inv.faces, inv.watertight, inv.non_manifold_edges, inv.volume
                        ),
                    ),
                    Err(e) => (true, format!("ERR: {e}")),
                }
            }
        }
        other => (true, format!("ERR: unknown tool '{other}'")),
    }
}

const MAX_MCP_FRAME_BYTES: usize = 8 * 1024 * 1024;

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> io::Result<Option<Result<(), String>>> {
    buf.clear();
    let mut overflow = false;
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            if overflow {
                return Ok(Some(Err(format!(
                    "JSON-RPC frame exceeds maximum size ({max_bytes} bytes)"
                ))));
            }
            return if buf.is_empty() {
                Ok(None)
            } else {
                Ok(Some(Ok(())))
            };
        }
        if let Some(nl) = avail.iter().position(|&b| b == b'\n') {
            if !overflow {
                let take = &avail[..nl];
                if buf.len().saturating_add(take.len()) > max_bytes {
                    overflow = true;
                } else {
                    buf.extend_from_slice(take);
                }
            }
            reader.consume(nl + 1);
            return if overflow {
                Ok(Some(Err(format!(
                    "JSON-RPC frame exceeds maximum size ({max_bytes} bytes)"
                ))))
            } else {
                Ok(Some(Ok(())))
            };
        }
        let chunk_len = avail.len();
        if !overflow {
            if buf.len().saturating_add(chunk_len) > max_bytes {
                overflow = true;
                buf.clear();
            } else {
                buf.extend_from_slice(avail);
            }
        }
        reader.consume(chunk_len);
    }
}

fn main() {
    let stdin = io::stdin();
    let mut reader = io::BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut scene = Scene::new();
    let mut line_buf: Vec<u8> = Vec::new();

    while let Ok(Some(frame_res)) = read_bounded_line(&mut reader, &mut line_buf, MAX_MCP_FRAME_BYTES) {
        if let Err(msg) = frame_res {
            let err = json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32600, "message": msg }
            });
            let _ = writeln!(out, "{err}");
            let _ = out.flush();
            continue;
        }
        let Ok(line) = std::str::from_utf8(&line_buf) else {
            let err = json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32700, "message": "parse error: invalid UTF-8 frame" }
            });
            let _ = writeln!(out, "{err}");
            let _ = out.flush();
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                let _ = writeln!(out, "{err}");
                let _ = out.flush();
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

        // Notifications have no id -> no response
        if id.is_none() {
            continue;
        }
        let id = id.unwrap();

        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "mmcad-mcp", "version": "0.4.1" }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tools_schema() }
            }),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(json!({}));
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or(json!({}));
                let (is_err, text) = handle_tool_call(&mut scene, name, &args);
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": text }],
                        "isError": is_err
                    }
                })
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("method not found: {method}") }
            }),
        };

        let _ = writeln!(out, "{resp}");
        let _ = out.flush();
    }
}

//! mmcad-mcp: Thin, minimal-schema, model-agnostic stdio JSON-RPC MCP server.
//!
//! Fixed 4-tool surface (<800 o200k tokens, JSON Schema Draft-07 compatible):
//!   1. `eval`    — Transactional Mmcad-Pipe eval with optional fused `export`, delta output, and inline PNG
//!   2. `inspect` — Delta-first scene state, DFM `print_check`, topic/symbol lookup, and optional inline PNG
//!   3. `tx`      — Instant copy-on-write `checkpoint`, `rollback`, `undo`, `reset`
//!   4. `export`  — Export `.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.svg`, `.png`, or inline PNG preview

use mmcad_core::sandbox::{canonicalize_existing_dir, resolve_confined_path};
use mmcad_core::{
    parse_bed_mm, LengthUnit, Observation, PrintCheckConfig, RenderOpts, RenderView, Scene,
};
use mmcad_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE_CORE};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const VERSION: &str = "0.4.1";
const MAX_MCP_FRAME_BYTES: usize = 8 * 1024 * 1024;
const MAX_RENDER_SIZE: u64 = 4096;
const MIN_ACTUAL_RENDER_SIZE: usize = 128;
const MAX_ACTUAL_RENDER_SIZE: usize = 2048;
static TEMP_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, PartialEq, Eq)]
struct ObservedState {
    unit: String,
    scene_hash: String,
    warnings: Vec<String>,
    parts: BTreeMap<String, (String, String)>,
}

struct McpState {
    scene: Scene,
    mcp_root: Option<PathBuf>,
    last_observed: Option<ObservedState>,
}

impl McpState {
    fn new(mcp_root: Option<PathBuf>) -> Self {
        let scene = new_mcp_scene(mcp_root.as_deref());
        Self {
            scene,
            mcp_root,
            last_observed: None,
        }
    }

    fn reset_scene(&mut self) {
        self.scene = new_mcp_scene(self.mcp_root.as_deref());
        self.last_observed = None;
    }

    fn resolve_write(&self, raw: &str, reject_root_itself: bool) -> Result<PathBuf, String> {
        if raw.trim().is_empty() {
            return Err("missing or empty 'path'".into());
        }
        if let Some(ref root) = self.mcp_root {
            resolve_confined_path(root, raw, true, false, reject_root_itself)
        } else {
            Ok(PathBuf::from(raw))
        }
    }
}

fn new_mcp_scene(mcp_root: Option<&Path>) -> Scene {
    let mut scene = Scene::new();
    if let Some(root) = mcp_root {
        scene.fs_import_root = Some(root.to_path_buf());
        scene.fs_root_strict_relative = true;
    }
    scene
}

fn tools_schema() -> Value {
    json!([
        {
            "name": "eval",
            "description": SPEC_PIPE_CORE,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": { "type": "string" },
                    "export": {
                        "anyOf": [
                            { "type": "string" },
                            { "type": "object" },
                            {
                                "type": "array",
                                "items": {
                                    "anyOf": [
                                        { "type": "string" },
                                        { "type": "object" }
                                    ]
                                }
                            }
                        ]
                    },
                    "full": { "type": "boolean" },
                    "inline": { "type": "boolean" },
                    "strict": { "type": "boolean" },
                    "variants": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["code"]
            }
        },
        {
            "name": "inspect",
            "description": "State|dfm|topic",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "full": { "type": "boolean" },
                    "inline": { "type": "boolean" },
                    "print_check": { "type": "boolean" },
                    "topic": { "type": "string" }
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
                    "inline": { "type": "boolean" },
                    "part": { "type": "string" },
                    "path": { "type": "string" },
                    "scene": { "type": "boolean" },
                    "size": { "type": "integer" },
                    "unit": { "type": "string" }
                }
            }
        }
    ])
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = &bytes[i..];
    if rem.len() == 1 {
        let n = (rem[0] as u32) << 16;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem.len() == 2 {
        let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push('=');
    }
    out
}

fn text_block(text: String) -> Value {
    json!({ "type": "text", "text": text })
}

fn png_image_block(bytes: &[u8]) -> Value {
    json!({
        "type": "image",
        "data": base64_encode(bytes),
        "mimeType": "image/png"
    })
}

fn err_response(msg: String) -> (bool, Vec<Value>) {
    (true, vec![text_block(msg)])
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

fn parse_render_size(val: Option<&Value>, default: usize) -> Result<usize, String> {
    let Some(v) = val.filter(|v| !v.is_null()) else {
        return Ok(default.clamp(MIN_ACTUAL_RENDER_SIZE, MAX_ACTUAL_RENDER_SIZE));
    };
    let n = v
        .as_u64()
        .ok_or_else(|| format!("'size' must be an integer between 1 and {MAX_RENDER_SIZE}"))?;
    if n == 0 || n > MAX_RENDER_SIZE {
        return Err(format!("'size' must be an integer between 1 and {MAX_RENDER_SIZE}"));
    }
    Ok((n as usize).clamp(MIN_ACTUAL_RENDER_SIZE, MAX_ACTUAL_RENDER_SIZE))
}

fn write_exports_atomic(items: &[(&str, &Path, &[u8])]) -> Result<(), String> {
    if items.is_empty() {
        return Ok(());
    }
    let mut seen_targets: Vec<&Path> = Vec::with_capacity(items.len());
    let mut target_exists: Vec<bool> = Vec::with_capacity(items.len());
    let mut parents: Vec<&Path> = Vec::with_capacity(items.len());
    for &(raw, path, _) in items {
        if path.file_name().is_none() {
            return Err(format!("invalid target path '{raw}'"));
        }
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let pmeta = std::fs::metadata(parent).map_err(|e| format!("{raw}: {e}"))?;
        if !pmeta.is_dir() {
            return Err(format!("{raw}: parent path is not a directory"));
        }
        let exists = match std::fs::symlink_metadata(path) {
            Ok(meta) => {
                if meta.is_dir() {
                    return Err(format!("{raw}: Is a directory"));
                }
                true
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) => return Err(format!("{raw}: {e}")),
        };
        if seen_targets.contains(&path) {
            return Err(format!("duplicate output target '{raw}'"));
        }
        seen_targets.push(path);
        target_exists.push(exists);
        parents.push(parent);
    }

    let pid = std::process::id();
    let seq = TEMP_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut staged: Vec<PathBuf> = Vec::with_capacity(items.len());
    for (i, &(raw, _path, bytes)) in items.iter().enumerate() {
        let tmp_path = parents[i].join(format!(".mmcad_tmp_{pid}_{seq}_{i}"));
        let mut f = match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => file,
            Err(e) => {
                for s in &staged {
                    let _ = std::fs::remove_file(s);
                }
                return Err(format!("{raw}: {e}"));
            }
        };
        if let Err(e) = f.write_all(bytes).and_then(|_| f.flush()) {
            drop(f);
            let _ = std::fs::remove_file(&tmp_path);
            for s in &staged {
                let _ = std::fs::remove_file(s);
            }
            return Err(format!("{raw}: {e}"));
        }
        staged.push(tmp_path);
    }

    let mut backups: Vec<(&Path, PathBuf)> = Vec::new();
    let mut committed_new: Vec<&Path> = Vec::new();
    for (i, &(raw, path, _)) in items.iter().enumerate() {
        if target_exists[i] {
            let bak_path = parents[i].join(format!(".mmcad_bak_{pid}_{seq}_{i}"));
            if let Err(e) = std::fs::rename(path, &bak_path) {
                for s in &staged[i..] {
                    let _ = std::fs::remove_file(s);
                }
                for p in committed_new.iter().rev() {
                    let _ = std::fs::remove_file(p);
                }
                for (orig, bak) in backups.iter().rev() {
                    let _ = std::fs::rename(bak, orig);
                }
                return Err(format!("{raw}: {e}"));
            }
            backups.push((path, bak_path));
        }
        if let Err(e) = std::fs::rename(&staged[i], path) {
            for s in &staged[i..] {
                let _ = std::fs::remove_file(s);
            }
            for p in committed_new.iter().rev() {
                let _ = std::fs::remove_file(p);
            }
            for (orig, bak) in backups.iter().rev() {
                let _ = std::fs::rename(bak, orig);
            }
            return Err(format!("{raw}: {e}"));
        }
        if !target_exists[i] {
            committed_new.push(path);
        }
    }

    for (_, bak) in &backups {
        let _ = std::fs::remove_file(bak);
    }
    Ok(())
}

fn observed_from_scene(scene: &Scene, obs: &Observation) -> ObservedState {
    let (scene_hash, part_hashes) = scene.content_fingerprints();
    let mut parts = BTreeMap::new();
    for (name, inv) in &obs.parts {
        let hash = part_hashes.get(name).cloned().unwrap_or_default();
        parts.insert(name.clone(), (hash, inv.summary_line(name)));
    }
    ObservedState {
        unit: obs.unit.to_string(),
        scene_hash,
        warnings: obs.warnings.clone(),
        parts,
    }
}

fn format_unchanged_line(unchanged: &[&String]) -> String {
    if unchanged.len() <= 8 {
        let names: Vec<&str> = unchanged.iter().map(|s| s.as_str()).collect();
        format!("unchanged: {}", names.join(", "))
    } else {
        format!("unchanged: {} parts", unchanged.len())
    }
}

fn format_delta_observation(
    obs: &Observation,
    prev: Option<&ObservedState>,
    curr: &ObservedState,
    full: bool,
    is_inspect: bool,
) -> String {
    let Some(prev) = prev else {
        return obs.text.clone();
    };
    if full || curr.unit != prev.unit {
        return obs.text.clone();
    }

    let mut added: Vec<&String> = Vec::new();
    let mut modified: Vec<&String> = Vec::new();
    let mut unchanged: Vec<&String> = Vec::new();
    let mut removed: Vec<&String> = Vec::new();

    for (name, (hash, _summary)) in &curr.parts {
        match prev.parts.get(name) {
            None => added.push(name),
            Some((old_hash, _old_summary)) if old_hash != hash => modified.push(name),
            Some(_) => unchanged.push(name),
        }
    }
    for name in prev.parts.keys() {
        if !curr.parts.contains_key(name) {
            removed.push(name);
        }
    }

    let scene_meta_changed = curr.scene_hash != prev.scene_hash || curr.warnings != prev.warnings;
    if scene_meta_changed && added.is_empty() && modified.is_empty() && removed.is_empty() {
        let mut out = obs.text.clone();
        if curr.scene_hash != prev.scene_hash && obs.diff.is_empty() && !is_inspect {
            out.push_str("\ndiff: scene metadata updated");
        }
        return out;
    }

    let query_lines: Vec<&str> = obs
        .text
        .lines()
        .filter(|l| l.starts_with("query: "))
        .collect();

    if is_inspect && added.is_empty() && modified.is_empty() && removed.is_empty() {
        let mut lines = Vec::new();
        if curr.parts.is_empty() {
            lines.push(format!("OK [{:.2}ms] parts=0 unit={} (empty)", obs.elapsed_ms, curr.unit));
        } else if unchanged.len() <= 8 {
            let names: Vec<&str> = unchanged.iter().map(|s| s.as_str()).collect();
            lines.push(format!(
                "OK [{:.2}ms] parts={} unit={} (unchanged: {})",
                obs.elapsed_ms,
                curr.parts.len(),
                curr.unit,
                names.join(", ")
            ));
        } else {
            lines.push(format!(
                "OK [{:.2}ms] parts={} unit={} (unchanged: {} parts)",
                obs.elapsed_ms,
                curr.parts.len(),
                curr.unit,
                unchanged.len()
            ));
        }
        if !obs.warnings.is_empty() {
            lines.push(format!("WARN: {}", obs.warnings.join(" | ")));
        }
        for q in query_lines {
            lines.push(q.to_string());
        }
        return lines.join("\n");
    }

    if unchanged.is_empty() && removed.is_empty() {
        return obs.text.clone();
    }

    let mut lines = Vec::new();
    lines.push(format!(
        "OK [{:.2}ms] parts={} unit={} (delta: +{} ~{} -{} ={})",
        obs.elapsed_ms,
        curr.parts.len(),
        curr.unit,
        added.len(),
        modified.len(),
        removed.len(),
        unchanged.len()
    ));
    for (name, (_hash, summary)) in &curr.parts {
        if added.contains(&name) || modified.contains(&name) {
            lines.push(summary.clone());
        }
    }
    if !unchanged.is_empty() {
        lines.push(format_unchanged_line(&unchanged));
    }
    if !obs.diff.is_empty() {
        lines.push(format!("diff: {}", obs.diff));
    } else if !added.is_empty() || !modified.is_empty() || !removed.is_empty() {
        let mut d = Vec::new();
        for n in &added {
            d.push(format!("+{n}"));
        }
        for n in &modified {
            d.push(format!("{n}: updated"));
        }
        for n in &removed {
            d.push(format!("-{n}"));
        }
        lines.push(format!("diff: {}", d.join("; ")));
    }
    if !obs.warnings.is_empty() {
        lines.push(format!("WARN: {}", obs.warnings.join(" | ")));
    }
    for q in query_lines {
        lines.push(q.to_string());
    }
    lines.join("\n")
}

struct ExportSpec {
    raw_path: String,
    resolved_path: PathBuf,
    ext: String,
    part: Option<String>,
    unit: Option<LengthUnit>,
    is_scene: bool,
    size: usize,
    view: RenderView,
}

fn is_supported_export_ext(ext: &str) -> bool {
    matches!(ext, "glb" | "3mf" | "step" | "stp" | "stl" | "obj" | "png" | "svg")
}

fn parse_single_export_spec(
    state: &McpState,
    item: &Value,
    default_part: Option<&str>,
    default_unit: Option<LengthUnit>,
    default_scene: bool,
    default_size: usize,
    default_view: RenderView,
) -> Result<ExportSpec, String> {
    let (raw_path, part, unit, is_scene, size, view) = if let Some(s) = item.as_str() {
        (
            s.to_string(),
            default_part.map(str::to_string),
            default_unit,
            default_scene,
            default_size,
            default_view,
        )
    } else if let Some(obj) = item.as_object() {
        let raw_path = obj
            .get("path")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .ok_or("export object requires non-empty 'path' string")?
            .to_string();
        let part = match obj.get("part") {
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
            Some(Value::Null) | None => default_part.map(str::to_string),
            _ => return Err("export 'part' must be a non-empty string".into()),
        };
        let unit = match obj.get("unit") {
            Some(Value::String(u)) => Some(LengthUnit::parse(u)?),
            Some(Value::Null) | None => default_unit,
            _ => return Err("export 'unit' must be a string".into()),
        };
        let is_scene = match obj.get("scene") {
            Some(Value::Bool(b)) => *b,
            Some(Value::Null) | None => default_scene,
            _ => return Err("export 'scene' must be a boolean".into()),
        };
        let size = parse_render_size(obj.get("size"), default_size)?;
        let view = match obj.get("view") {
            Some(Value::String(v)) => RenderView::parse(v)?,
            Some(Value::Null) | None => default_view,
            _ => return Err("export 'view' must be a string".into()),
        };
        (raw_path, part, unit, is_scene, size, view)
    } else {
        return Err("each export entry must be a path string or object".into());
    };

    if raw_path.trim().is_empty() {
        return Err("export 'path' must not be empty".into());
    }
    let resolved_path = state.resolve_write(&raw_path, true)?;
    let ext = Path::new(&raw_path)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if !is_supported_export_ext(&ext) {
        return Err(format!(
            "unsupported export format '.{ext}' for '{raw_path}' (expected glb, 3mf, step, stp, stl, obj, png, or svg)"
        ));
    }
    Ok(ExportSpec {
        raw_path,
        resolved_path,
        ext,
        part,
        unit,
        is_scene,
        size,
        view,
    })
}

fn check_collision_ci(specs: &[ExportSpec]) -> Result<(), String> {
    let mut seen: Vec<(String, &str)> = Vec::with_capacity(specs.len());
    for sp in specs {
        let key = sp
            .resolved_path
            .to_string_lossy()
            .replace('\\', "/")
            .to_lowercase();
        if let Some((_, prev)) = seen.iter().find(|(k, _)| k == &key) {
            return Err(format!(
                "case-insensitive output path collision: '{prev}' and '{}'",
                sp.raw_path
            ));
        }
        seen.push((key, sp.raw_path.as_str()));
    }
    Ok(())
}

fn parse_eval_exports(state: &McpState, args: &Value) -> Result<Vec<ExportSpec>, String> {
    let target_val = args
        .get("export")
        .filter(|v| !v.is_null())
        .or_else(|| args.get("out").filter(|v| !v.is_null()));
    let Some(val) = target_val else {
        return Ok(Vec::new());
    };
    let default_part = args
        .get("part")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty());
    let default_unit = match args.get("unit").filter(|v| !v.is_null()) {
        Some(v) => Some(LengthUnit::parse(
            v.as_str().ok_or("'unit' must be a string")?,
        )?),
        None => None,
    };
    let default_scene = args.get("scene").and_then(|v| v.as_bool()).unwrap_or(false);
    let default_size = parse_render_size(args.get("size"), 512)?;
    let default_view = match args.get("view").filter(|v| !v.is_null()) {
        Some(v) => RenderView::parse(v.as_str().ok_or("'view' must be a string")?)?,
        None => RenderView::Quad,
    };

    let specs = if let Some(arr) = val.as_array() {
        if arr.is_empty() {
            return Err("'export' array must not be empty".into());
        }
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(parse_single_export_spec(
                state,
                item,
                default_part,
                default_unit,
                default_scene,
                default_size,
                default_view,
            )?);
        }
        out
    } else {
        vec![parse_single_export_spec(
            state,
            val,
            default_part,
            default_unit,
            default_scene,
            default_size,
            default_view,
        )?]
    };
    check_collision_ci(&specs)?;
    Ok(specs)
}

type SerializedExport = (Vec<u8>, Vec<String>, Option<mmcad_core::MeshInvariants>);

fn serialize_export_bytes(scene: &Scene, spec: &ExportSpec) -> Result<SerializedExport, String> {
    let unit = spec.unit.unwrap_or(scene.unit);
    let opts = RenderOpts {
        view: spec.view,
        zoom: 1.0,
        focus: None,
    };
    if spec.ext == "png" {
        let bytes = if spec.is_scene {
            scene.render_scene_preview_bytes_with_opts(spec.size, opts)
        } else {
            scene.render_preview_bytes_with_opts(spec.part.as_deref(), spec.size, opts)
        }
        .map_err(|e| e.to_string())?;
        return Ok((bytes, Vec::new(), None));
    }
    if spec.ext == "svg" {
        let mesh = if spec.is_scene {
            scene.all_parts_merged()
        } else {
            scene.merged_mesh(spec.part.as_deref())
        }
        .map_err(|e| e.to_string())?;
        let title = if spec.is_scene {
            "mmcad_scene"
        } else {
            spec.part.as_deref().unwrap_or("MMCAD PART")
        };
        let svg = mmcad_core::render::render_blueprint_svg_string(&mesh, title)?;
        return Ok((svg.into_bytes(), Vec::new(), None));
    }
    if spec.is_scene {
        if spec.ext == "glb" {
            let (bytes, warnings) = scene
                .export_scene_glb_with_warnings(true, unit)
                .map_err(|e| e.to_string())?;
            return Ok((bytes, warnings, None));
        }
        let merged = scene.all_parts_merged().map_err(|e| e.to_string())?;
        let inv = mmcad_core::MeshInvariants::compute(&merged);
        let bytes = mmcad_core::export::export_mesh_bytes_with_opts(&merged, &spec.ext, unit, false)?;
        return Ok((bytes, Vec::new(), Some(inv)));
    }
    let (bytes, inv) = scene
        .export_part_bytes_with_opts(&spec.ext, spec.part.as_deref(), unit, false)
        .map_err(|e| e.to_string())?;
    Ok((bytes, Vec::new(), Some(inv)))
}

fn render_inline_png(
    scene: &Scene,
    part: Option<&str>,
    is_scene: bool,
    size: usize,
    view: RenderView,
) -> Result<Vec<u8>, String> {
    let opts = RenderOpts {
        view,
        zoom: 1.0,
        focus: None,
    };
    if is_scene {
        scene.render_scene_preview_bytes_with_opts(size, opts)
    } else {
        scene.render_preview_bytes_with_opts(part, size, opts)
    }
    .map_err(|e| e.to_string())
}

fn handle_tool_call(state: &mut McpState, name: &str, args: &Value) -> (bool, Vec<Value>) {
    match name {
        "eval" => {
            let Some(code) = args.get("code").and_then(|v| v.as_str()) else {
                return err_response("ERR: missing 'code' string".into());
            };
            let strict = args.get("strict").and_then(|v| v.as_bool()).unwrap_or(true);
            let full = args.get("full").and_then(|v| v.as_bool()).unwrap_or(false);
            let inline = args.get("inline").and_then(|v| v.as_bool()).unwrap_or(false);

            if let Some(vars_val) = args.get("variants").filter(|v| !v.is_null()) {
                let Some(arr) = vars_val.as_array() else {
                    return err_response(
                        "ERR: 'variants' must be an array of 'k=v;...' strings".into(),
                    );
                };
                if arr.is_empty() {
                    return err_response("ERR: 'variants' must not be empty".into());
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
                        return err_response(
                            "ERR: each variant must be a 'k=v;...' string or object".into(),
                        );
                    };
                    match mmcad_lang::parse_variant_spec(&spec) {
                        Ok(pv) => parsed.push(pv),
                        Err(e) => return err_response(format!("ERR: {e}")),
                    }
                }
                let out_dir = match args.get("out_dir").and_then(|v| v.as_str()) {
                    Some(raw_dir) => match state.resolve_write(raw_dir, false) {
                        Ok(resolved_dir) => Some((raw_dir.to_string(), resolved_dir)),
                        Err(e) => return err_response(format!("ERR: {e}")),
                    },
                    None => None,
                };
                if let Some((_, ref dir)) = out_dir {
                    let mut seen: Vec<(String, String)> = Vec::with_capacity(parsed.len());
                    for pv in &parsed {
                        let rel_name = format!("part__{}.glb", pv.slug);
                        let p = dir.join(&rel_name);
                        if let Some(ref root) = state.mcp_root {
                            if let Err(e) =
                                resolve_confined_path(root, &p.to_string_lossy(), true, false, true)
                            {
                                return err_response(format!("ERR: {e}"));
                            }
                        }
                        let key = p.to_string_lossy().replace('\\', "/").to_lowercase();
                        let disp = p.display().to_string();
                        if let Some((_, prev)) = seen.iter().find(|(k, _)| k == &key) {
                            return err_response(format!(
                                "ERR: case-insensitive output path collision: '{prev}' and '{disp}'"
                            ));
                        }
                        seen.push((key, disp));
                    }
                    if let Err(e) = std::fs::create_dir_all(dir) {
                        return err_response(format!(
                            "ERR: cannot create out_dir '{}': {e}",
                            dir.display()
                        ));
                    }
                }
                let is_scene = args.get("scene").and_then(|v| v.as_bool()).unwrap_or(false);
                let mut lines = Vec::with_capacity(parsed.len() + 1);
                let mut passed = 0usize;
                let mut failed = 0usize;
                let mut last_ok: Option<Scene> = None;
                let t0 = std::time::Instant::now();
                for pv in &parsed {
                    let mut sc = state.scene.clone();
                    sc.strict_manifold = strict;
                    match mmcad_lang::eval_script_with_variant(&mut sc, Dialect::Pipe, code, pv) {
                        Ok(obs) => {
                            let mut out_note = String::new();
                            if let Some((ref raw_dir, ref dir)) = out_dir {
                                let fname = format!("part__{}.glb", pv.slug);
                                let path = dir.join(&fname);
                                let disp_path = Path::new(raw_dir).join(&fname);
                                let exp_res = if is_scene {
                                    sc.export_scene_glb_with_warnings(true, sc.unit).and_then(
                                        |(b, _)| {
                                            std::fs::write(&path, b).map_err(|e| {
                                                mmcad_core::SceneError::OpFailed(e.to_string())
                                            })
                                        },
                                    )
                                } else {
                                    sc.export_with_unit(&path, None, sc.unit).map(|_| ())
                                };
                                if let Err(e) = exp_res {
                                    failed += 1;
                                    lines.push(format!("- {}: FAIL export: {e}", pv.raw));
                                    continue;
                                }
                                out_note = format!(" out={}", disp_path.display());
                            }
                            passed += 1;
                            if let Some(last_name) = sc.last_part_name() {
                                if let Some(inv) = obs.parts.get(last_name) {
                                    let open_s = inv
                                        .open_at
                                        .map(|p| {
                                            format!(" open_at=[{:.3},{:.3},{:.3}]", p[0], p[1], p[2])
                                        })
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
                                lines.push(format!(
                                    "- {}: OK parts={}{out_note}",
                                    pv.raw,
                                    obs.parts.len()
                                ));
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
                    state.scene = ok_sc;
                    state.last_observed = None;
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                lines.insert(
                    0,
                    format!(
                        "VARIANTS [{ms:.2}ms] total={} passed={passed} failed={failed}",
                        parsed.len()
                    ),
                );
                return (failed > 0, vec![text_block(lines.join("\n"))]);
            }

            let export_specs = match parse_eval_exports(state, args) {
                Ok(specs) => specs,
                Err(e) => return err_response(format!("ERR: {e}")),
            };
            let inline_size = match parse_render_size(args.get("size"), 256) {
                Ok(sz) => sz,
                Err(e) => return err_response(format!("ERR: {e}")),
            };
            let inline_view = match args.get("view").and_then(|v| v.as_str()) {
                Some(v) => match RenderView::parse(v) {
                    Ok(parsed) => parsed,
                    Err(e) => return err_response(format!("ERR: {e}")),
                },
                None => RenderView::Quad,
            };
            let inline_scene = args.get("scene").and_then(|v| v.as_bool()).unwrap_or(false);
            let inline_part = args
                .get("part")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty());

            state.scene.strict_manifold = strict;
            let obs = match eval_script(&mut state.scene, Dialect::Pipe, code) {
                Ok(o) => o,
                Err(e) => return err_response(format!("ERR: {e}")),
            };

            let mut prepared: Vec<(&ExportSpec, Vec<u8>, Vec<String>)> =
                Vec::with_capacity(export_specs.len());
            for sp in &export_specs {
                match serialize_export_bytes(&state.scene, sp) {
                    Ok((bytes, warnings, _)) => prepared.push((sp, bytes, warnings)),
                    Err(e) => {
                        let _ = state.scene.undo();
                        return err_response(format!("ERR: {e}"));
                    }
                }
            }

            let mut inline_png: Option<Vec<u8>> = None;
            if inline {
                if let Some((_, png_bytes, _)) = prepared.iter().find(|(sp, _, _)| sp.ext == "png") {
                    inline_png = Some(png_bytes.clone());
                } else {
                    match render_inline_png(
                        &state.scene,
                        inline_part,
                        inline_scene,
                        inline_size,
                        inline_view,
                    ) {
                        Ok(bytes) => inline_png = Some(bytes),
                        Err(e) => {
                            let _ = state.scene.undo();
                            return err_response(format!("ERR: {e}"));
                        }
                    }
                }
            }

            let write_items: Vec<(&str, &Path, &[u8])> = prepared
                .iter()
                .map(|(sp, bytes, _)| (sp.raw_path.as_str(), sp.resolved_path.as_path(), bytes.as_slice()))
                .collect();
            if let Err(e) = write_exports_atomic(&write_items) {
                let _ = state.scene.undo();
                return err_response(format!("ERR: {e}"));
            }
            let mut exported_notes = Vec::with_capacity(prepared.len());
            let mut export_warnings = Vec::new();
            for (sp, bytes, warns) in &prepared {
                exported_notes.push(format!("{} ({}B)", sp.raw_path, bytes.len()));
                for w in warns {
                    export_warnings.push(w.clone());
                }
            }

            let curr = observed_from_scene(&state.scene, &obs);
            let mut text =
                format_delta_observation(&obs, state.last_observed.as_ref(), &curr, full, false);
            if !exported_notes.is_empty() {
                text.push_str(&format!("\nexported: {}", exported_notes.join(", ")));
            }
            if !export_warnings.is_empty() {
                text.push_str(&format!("\nWARN: {}", export_warnings.join(" | ")));
            }
            state.last_observed = Some(curr);

            let mut content = vec![text_block(text)];
            if let Some(png_bytes) = inline_png {
                content.push(png_image_block(&png_bytes));
            }
            (false, content)
        }
        "inspect" => {
            if let Some(topic) = args
                .get("topic")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                return match spec_topic(topic) {
                    Ok(s) => (false, vec![text_block(s.to_string())]),
                    Err(e) => err_response(format!("ERR: {e}")),
                };
            }
            let inline = args.get("inline").and_then(|v| v.as_bool()).unwrap_or(false);
            let inline_size = match parse_render_size(args.get("size"), 256) {
                Ok(sz) => sz,
                Err(e) => return err_response(format!("ERR: {e}")),
            };
            let inline_view = match args.get("view").and_then(|v| v.as_str()) {
                Some(v) => match RenderView::parse(v) {
                    Ok(parsed) => parsed,
                    Err(e) => return err_response(format!("ERR: {e}")),
                },
                None => RenderView::Quad,
            };
            let is_scene = args.get("scene").and_then(|v| v.as_bool()).unwrap_or(false);
            let part = args
                .get("part")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());

            let text = if args
                .get("print_check")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                let unit = match args.get("unit").and_then(|v| v.as_str()) {
                    Some(u) => match LengthUnit::parse(u) {
                        Ok(parsed) => parsed,
                        Err(e) => return err_response(format!("ERR: {e}")),
                    },
                    None => state.scene.unit,
                };
                let min_wall_mm = args.get("min_wall").and_then(|v| v.as_f64()).unwrap_or(0.8);
                if !min_wall_mm.is_finite() || min_wall_mm <= 0.0 {
                    return err_response("ERR: min_wall must be finite and positive".into());
                }
                let max_overhang_deg = args
                    .get("max_overhang")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(45.0);
                if !max_overhang_deg.is_finite()
                    || max_overhang_deg <= 0.0
                    || max_overhang_deg >= 90.0
                {
                    return err_response(
                        "ERR: max_overhang must be between 0 and 90 degrees".into(),
                    );
                }
                let bed_mm = match args.get("bed") {
                    Some(b) if !b.is_null() => match parse_mcp_bed(b) {
                        Ok(dims) => Some(dims),
                        Err(e) => return err_response(format!("ERR: {e}")),
                    },
                    _ => None,
                };
                let cfg = PrintCheckConfig {
                    unit,
                    min_wall_mm,
                    max_overhang_deg,
                    bed_mm,
                };
                match state.scene.check_printability(part, &cfg) {
                    Ok(report) => report.summary_text(),
                    Err(e) => return err_response(format!("ERR: {e}")),
                }
            } else {
                let full = args.get("full").and_then(|v| v.as_bool()).unwrap_or(false);
                let obs = state.scene.observe(0.0, None);
                let curr = observed_from_scene(&state.scene, &obs);
                let out =
                    format_delta_observation(&obs, state.last_observed.as_ref(), &curr, full, true);
                state.last_observed = Some(curr);
                out
            };

            let mut content = vec![text_block(text)];
            if inline {
                match render_inline_png(&state.scene, part, is_scene, inline_size, inline_view) {
                    Ok(bytes) => content.push(png_image_block(&bytes)),
                    Err(e) => return err_response(format!("ERR: {e}")),
                }
            }
            (false, content)
        }
        "tx" => {
            let action = match args.get("action").and_then(|v| v.as_str()) {
                Some(s) if !s.trim().is_empty() => s,
                _ => return err_response("ERR: missing or empty 'action' string".into()),
            };
            let tag = match args.get("tag") {
                None | Some(Value::Null) => "default",
                Some(v) => match v.as_str() {
                    Some(s) if !s.trim().is_empty() => s,
                    _ => return err_response("ERR: 'tag' must be a non-empty string".into()),
                },
            };
            let res: Result<String, String> = match action {
                "checkpoint" => {
                    state.scene.checkpoint(tag);
                    Ok(format!(
                        "OK checkpoint '{tag}' saved (parts={})",
                        state.scene.part_names().len()
                    ))
                }
                "rollback" => state
                    .scene
                    .rollback(tag)
                    .map(|_| {
                        let obs = state.scene.observe(0.0, None);
                        state.last_observed = Some(observed_from_scene(&state.scene, &obs));
                        format!("OK rolled back to '{tag}'\n{}", obs.text)
                    })
                    .map_err(|e| e.to_string()),
                "undo" => state
                    .scene
                    .undo()
                    .map(|_| {
                        let obs = state.scene.observe(0.0, None);
                        state.last_observed = Some(observed_from_scene(&state.scene, &obs));
                        format!("OK undo\n{}", obs.text)
                    })
                    .map_err(|e| e.to_string()),
                "reset" => {
                    state.reset_scene();
                    Ok("OK scene reset".into())
                }
                _ => Err(format!("unknown tx action '{action}'")),
            };
            match res {
                Ok(msg) => (false, vec![text_block(msg)]),
                Err(e) => err_response(format!("ERR: {e}")),
            }
        }
        "export" => {
            let inline = args.get("inline").and_then(|v| v.as_bool()).unwrap_or(false);
            let raw_path_opt = match args.get("path") {
                None | Some(Value::Null) => None,
                Some(v) => match v.as_str() {
                    Some(s) if !s.trim().is_empty() => Some(s),
                    _ => return err_response("ERR: missing or empty 'path'".into()),
                },
            };
            let part = args
                .get("part")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let unit = match args.get("unit").and_then(|v| v.as_str()) {
                Some(u) => match LengthUnit::parse(u) {
                    Ok(parsed) => parsed,
                    Err(e) => return err_response(format!("ERR: {e}")),
                },
                None => state.scene.unit,
            };
            let is_scene = args.get("scene").and_then(|v| v.as_bool()).unwrap_or(false);
            let view = match args.get("view").and_then(|v| v.as_str()) {
                Some(v) => match RenderView::parse(v) {
                    Ok(parsed) => parsed,
                    Err(e) => return err_response(format!("ERR: {e}")),
                },
                None => RenderView::Quad,
            };

            let Some(p) = raw_path_opt else {
                if !inline {
                    return err_response("ERR: missing or empty 'path'".into());
                }
                let sz = match parse_render_size(args.get("size"), 256) {
                    Ok(n) => n,
                    Err(e) => return err_response(format!("ERR: {e}")),
                };
                let t0 = std::time::Instant::now();
                return match render_inline_png(&state.scene, part, is_scene, sz, view) {
                    Ok(bytes) => {
                        let scope = if is_scene { "scene" } else { view.as_str() };
                        let msg = format!(
                            "OK rendered {sz}x{sz} {scope} inline preview ({} bytes) [{:.2}ms]",
                            bytes.len(),
                            t0.elapsed().as_secs_f64() * 1000.0
                        );
                        (false, vec![text_block(msg), png_image_block(&bytes)])
                    }
                    Err(e) => err_response(format!("ERR: {e}")),
                };
            };

            let path = match state.resolve_write(p, true) {
                Ok(rp) => rp,
                Err(e) => return err_response(format!("ERR: {e}")),
            };
            let ext = Path::new(p)
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();

            if ext == "png" {
                let sz = match parse_render_size(args.get("size"), 512) {
                    Ok(n) => n,
                    Err(e) => return err_response(format!("ERR: {e}")),
                };
                let t0 = std::time::Instant::now();
                let bytes = match render_inline_png(&state.scene, part, is_scene, sz, view) {
                    Ok(b) => b,
                    Err(e) => return err_response(format!("ERR: {e}")),
                };
                if let Err(e) = write_exports_atomic(&[(p, path.as_path(), &bytes)]) {
                    return err_response(format!("ERR: {e}"));
                }
                let scope = if is_scene { "scene" } else { view.as_str() };
                let msg = format!(
                    "OK rendered {sz}x{sz} {scope} preview '{p}' [{:.2}ms]",
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                let mut content = vec![text_block(msg)];
                if inline {
                    content.push(png_image_block(&bytes));
                }
                (false, content)
            } else {
                let spec = ExportSpec {
                    raw_path: p.to_string(),
                    resolved_path: path.clone(),
                    ext: if ext.is_empty() && is_scene {
                        "glb".into()
                    } else {
                        ext.clone()
                    },
                    part: part.map(str::to_string),
                    unit: Some(unit),
                    is_scene,
                    size: 256,
                    view,
                };
                let (bytes, warnings, inv_opt) = match serialize_export_bytes(&state.scene, &spec) {
                    Ok(r) => r,
                    Err(e) => return err_response(format!("ERR: {e}")),
                };
                let inline_png = if inline {
                    let sz = match parse_render_size(args.get("size"), 256) {
                        Ok(n) => n,
                        Err(e) => return err_response(format!("ERR: {e}")),
                    };
                    match render_inline_png(&state.scene, part, is_scene, sz, view) {
                        Ok(b) => Some(b),
                        Err(e) => return err_response(format!("ERR: {e}")),
                    }
                } else {
                    None
                };
                if let Err(e) = write_exports_atomic(&[(p, path.as_path(), &bytes)]) {
                    return err_response(format!("ERR: {e}"));
                }
                let mut msg = if spec.ext == "svg" {
                    format!("OK drew engineering blueprint '{p}'")
                } else if is_scene && spec.ext == "glb" {
                    format!(
                        "OK exported multi-node scene '{p}' unit={unit} ({} bytes, parts={})",
                        bytes.len(),
                        state.scene.part_names().len()
                    )
                } else if let Some(inv) = inv_opt {
                    let scope = if is_scene { "scene " } else { "" };
                    format!(
                        "OK exported {scope}'{p}' unit={unit} V={} F={} WT={} NM={} vol={:.3}",
                        inv.verts, inv.faces, inv.watertight, inv.non_manifold_edges, inv.volume
                    )
                } else {
                    format!("OK exported '{p}' unit={unit} ({} bytes)", bytes.len())
                };
                if !warnings.is_empty() {
                    msg.push_str(&format!("\nWARN: {}", warnings.join(" | ")));
                }
                let mut content = vec![text_block(msg)];
                if let Some(png_bytes) = inline_png {
                    content.push(png_image_block(&png_bytes));
                }
                (false, content)
            }
        }
        other => err_response(format!("ERR: unknown tool '{other}'")),
    }
}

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

fn parse_startup_root() -> Result<Option<PathBuf>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cli_root: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            println!("mmcad-mcp {VERSION} — stdio JSON-RPC 2.0 MCP server (4 tools).\n\nUSAGE:\n  mmcad-mcp [--root DIR]\n\nEnvironment: MMCAD_MCP_ROOT (overridden by --root).");
            std::process::exit(0);
        } else if a == "-V" || a == "--version" {
            println!("mmcad-mcp {VERSION}");
            std::process::exit(0);
        } else if a == "--root" {
            if cli_root.is_some() {
                return Err("duplicate --root flag".into());
            }
            if i + 1 >= args.len() {
                return Err("--root requires an existing directory path".into());
            }
            cli_root = Some(args[i + 1].clone());
            i += 2;
        } else if let Some(val) = a.strip_prefix("--root=") {
            if cli_root.is_some() {
                return Err("duplicate --root flag".into());
            }
            cli_root = Some(val.to_string());
            i += 1;
        } else {
            return Err(format!("unknown argument '{a}'"));
        }
    }

    if let Some(raw) = cli_root {
        return canonicalize_existing_dir(&raw, "--root").map(Some);
    }
    if let Ok(env_raw) = std::env::var("MMCAD_MCP_ROOT") {
        return canonicalize_existing_dir(&env_raw, "MMCAD_MCP_ROOT").map(Some);
    }
    Ok(None)
}

fn main() {
    let mcp_root = match parse_startup_root() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERR: {e}");
            std::process::exit(1);
        }
    };

    let stdin = io::stdin();
    let mut reader = io::BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut state = McpState::new(mcp_root);
    let mut line_buf: Vec<u8> = Vec::new();

    while let Ok(Some(frame_res)) =
        read_bounded_line(&mut reader, &mut line_buf, MAX_MCP_FRAME_BYTES)
    {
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
                    "serverInfo": { "name": "mmcad-mcp", "version": VERSION }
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
                let (is_err, content) = handle_tool_call(&mut state, name, &args);
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": content,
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

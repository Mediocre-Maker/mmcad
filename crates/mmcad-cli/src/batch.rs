//! Single-process batch manifest evaluator for `mmcad eval --batch <manifest>`.
//!
//! Supports JSON manifests (array or object with `items`/`jobs`/`scripts`), minimal TOML
//! manifests (`[[items]]`/`[[jobs]]` + top-level defaults), and newline-delimited script
//! path lists (or `-` for stdin). Always emits exactly one compact JSON object line on
//! stdout (including on exit codes `1` and `2`), sending diagnostics to stderr.

use crate::cli::{
    check_output_path_collisions, export_with_blend_bridge, is_assertion_error,
    is_invariant_error, join_issue_msgs, parse_at_coords_from_msg, parse_open_at_from_msg,
    write_stdout_line, EXIT_ERROR, EXIT_GATE_FAIL, EXIT_OK,
};
use crate::cli::verify::{map_bool, map_str, map_u64, verify_asset_parts, verify_scene_parts, VerifyIntent};
use mmcad_core::import::{read_file_bounded, read_reader_bounded};
use mmcad_core::{
    parse_bed_mm, DfmIssue, LengthUnit, MeshInvariants, PrintCheckConfig, RenderOpts, RenderView,
    Scene,
};
use mmcad_lang::{eval_script, Dialect, MAX_SCRIPT_BYTES};
use serde_json::{Map, Value};
use std::io;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

#[derive(Clone)]
pub(crate) struct BatchDefaults {
    pub dialect: Dialect,
    pub strict: bool,
    pub no_fs: bool,
    pub allow_import_dir: Option<PathBuf>,
    pub cli_unit: Option<LengthUnit>,
    pub export_scene: bool,
    pub quantize: bool,
    pub print_check: bool,
    pub intent: VerifyIntent,
    pub max_tris: Option<usize>,
    pub min_wall_mm: f64,
    pub max_overhang_deg: f64,
    pub bed_mm: Option<[f64; 3]>,
    pub out_dir: Option<PathBuf>,
    pub render_size: usize,
    pub render_view: RenderView,
}

#[derive(Clone)]
struct ItemConfig {
    name: Option<String>,
    script_path: Option<String>,
    code: Option<String>,
    dialect: Dialect,
    strict: bool,
    unit: Option<LengthUnit>,
    export_scene: bool,
    quantize: bool,
    print_check: bool,
    intent: VerifyIntent,
    max_tris: Option<usize>,
    min_wall_mm: f64,
    max_overhang_deg: f64,
    bed_mm: Option<[f64; 3]>,
    out: Option<PathBuf>,
    render: Option<PathBuf>,
    draw: Option<PathBuf>,
    size: usize,
    view: RenderView,
}

impl ItemConfig {
    fn from_defaults(d: &BatchDefaults) -> Self {
        Self {
            name: None,
            script_path: None,
            code: None,
            dialect: d.dialect,
            strict: d.strict,
            unit: d.cli_unit,
            export_scene: d.export_scene,
            quantize: d.quantize,
            print_check: d.print_check,
            intent: d.intent,
            max_tris: d.max_tris,
            min_wall_mm: d.min_wall_mm,
            max_overhang_deg: d.max_overhang_deg,
            bed_mm: d.bed_mm,
            out: None,
            render: None,
            draw: None,
            size: d.render_size,
            view: d.render_view,
        }
    }
}

#[cold]
#[inline(never)]
pub(crate) fn exit_batch_error(exit_code: i32, msg: &str) -> ! {
    eprintln!("ERR: {msg}");
    let mut out = Map::new();
    map_bool(&mut out, &[("ok", false)]);
    out.insert("exit_code".into(), Value::from(exit_code));
    map_str(&mut out, &[("error", msg)]);
    write_stdout_line(&Value::Object(out).to_string());
    process::exit(exit_code);
}

#[cold]
fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

#[cold]
fn sanitize_stem(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut last_us = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '-' || ch == '_' {
            out.push(ch);
            last_us = ch == '_';
        } else if !last_us {
            out.push('_');
            last_us = true;
        }
    }
    let trimmed = out.trim_matches(|c| c == '_' || c == '.');
    if trimmed.is_empty() {
        "item".into()
    } else {
        trimmed.into()
    }
}

#[cold]
fn resolve_manifest_path(base_dir: Option<&Path>, raw: &str, check_cwd_fallback: bool) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        return p;
    }
    if let Some(dir) = base_dir {
        let joined = dir.join(&p);
        if !check_cwd_fallback || joined.exists() || !p.exists() {
            return joined;
        }
    }
    p
}

#[cold]
fn parse_positive_usize(val: &Value, key: &str, ctx: &str) -> Result<usize, String> {
    let Some(u) = val.as_u64() else {
        return Err(format!("{ctx}: '{key}' must be a positive integer"));
    };
    if u == 0 || u > usize::MAX as u64 {
        return Err(format!("{ctx}: '{key}' must be a positive integer"));
    }
    Ok(u as usize)
}

#[cold]
fn parse_positive_f64(val: &Value, key: &str, ctx: &str) -> Result<f64, String> {
    let Some(x) = val.as_f64() else {
        return Err(format!("{ctx}: '{key}' must be a number"));
    };
    if !x.is_finite() || x <= 0.0 {
        return Err(format!("{ctx}: '{key}' must be finite and positive"));
    }
    Ok(x)
}

#[cold]
fn apply_defaults_kv(
    defs: &mut BatchDefaults,
    key: &str,
    val: &Value,
    manifest_dir: Option<&Path>,
    ctx: &str,
) -> Result<(), String> {
    match key {
        "dialect" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'dialect' must be a string"))?;
            defs.dialect = Dialect::parse_name(s).map_err(|e| format!("{ctx}: {e}"))?;
        }
        "strict" => {
            defs.strict = val.as_bool().ok_or_else(|| format!("{ctx}: 'strict' must be a bool"))?;
        }
        "unit" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'unit' must be a string"))?;
            defs.cli_unit = Some(LengthUnit::parse(s).map_err(|e| format!("{ctx}: {e}"))?);
        }
        "scene" => {
            defs.export_scene = val.as_bool().ok_or_else(|| format!("{ctx}: 'scene' must be a bool"))?;
        }
        "quantize" => {
            defs.quantize = val.as_bool().ok_or_else(|| format!("{ctx}: 'quantize' must be a bool"))?;
        }
        "print_check" => {
            defs.print_check = val.as_bool().ok_or_else(|| format!("{ctx}: 'print_check' must be a bool"))?;
        }
        "intent" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'intent' must be a string"))?;
            defs.intent = VerifyIntent::parse(s).map_err(|e| format!("{ctx}: {e}"))?;
        }
        "max_tris" => {
            defs.max_tris = Some(parse_positive_usize(val, "max_tris", ctx)?);
        }
        "min_wall" => {
            defs.min_wall_mm = parse_positive_f64(val, "min_wall", ctx)?;
        }
        "max_overhang" => {
            let x = parse_positive_f64(val, "max_overhang", ctx)?;
            if x >= 90.0 {
                return Err(format!("{ctx}: 'max_overhang' must be between 0 and 90 degrees"));
            }
            defs.max_overhang_deg = x;
        }
        "bed" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'bed' must be a 'WxDxH' string"))?;
            defs.bed_mm = Some(parse_bed_mm(s).map_err(|e| format!("{ctx}: {e}"))?);
        }
        "out_dir" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'out_dir' must be a string"))?;
            if s.trim().is_empty() {
                return Err(format!("{ctx}: 'out_dir' must not be empty"));
            }
            defs.out_dir = Some(resolve_manifest_path(manifest_dir, s, false));
        }
        "size" => {
            defs.render_size = parse_positive_usize(val, "size", ctx)?;
        }
        "view" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'view' must be a string"))?;
            defs.render_view = RenderView::parse(s).map_err(|e| format!("{ctx}: {e}"))?;
        }
        other => return Err(format!("{ctx}: unknown manifest key '{other}'")),
    }
    Ok(())
}

#[cold]
fn apply_item_kv(
    item: &mut ItemConfig,
    key: &str,
    val: &Value,
    manifest_dir: Option<&Path>,
    ctx: &str,
) -> Result<(), String> {
    match key {
        "name" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'name' must be a string"))?;
            if s.trim().is_empty() {
                return Err(format!("{ctx}: 'name' must not be empty"));
            }
            item.name = Some(s.trim().to_string());
        }
        "script" | "file" | "input" => {
            if item.script_path.is_some() {
                return Err(format!("{ctx}: duplicate script/file/input field"));
            }
            let s = val.as_str().ok_or_else(|| format!("{ctx}: '{key}' must be a string"))?;
            if s.trim().is_empty() {
                return Err(format!("{ctx}: '{key}' must not be empty"));
            }
            item.script_path = Some(s.to_string());
        }
        "code" | "expr" => {
            if item.code.is_some() {
                return Err(format!("{ctx}: duplicate code/expr field"));
            }
            let s = val.as_str().ok_or_else(|| format!("{ctx}: '{key}' must be a string"))?;
            item.code = Some(s.to_string());
        }
        "dialect" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'dialect' must be a string"))?;
            item.dialect = Dialect::parse_name(s).map_err(|e| format!("{ctx}: {e}"))?;
        }
        "strict" => {
            item.strict = val.as_bool().ok_or_else(|| format!("{ctx}: 'strict' must be a bool"))?;
        }
        "unit" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'unit' must be a string"))?;
            item.unit = Some(LengthUnit::parse(s).map_err(|e| format!("{ctx}: {e}"))?);
        }
        "scene" => {
            item.export_scene = val.as_bool().ok_or_else(|| format!("{ctx}: 'scene' must be a bool"))?;
        }
        "quantize" => {
            item.quantize = val.as_bool().ok_or_else(|| format!("{ctx}: 'quantize' must be a bool"))?;
        }
        "print_check" => {
            item.print_check = val.as_bool().ok_or_else(|| format!("{ctx}: 'print_check' must be a bool"))?;
        }
        "intent" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'intent' must be a string"))?;
            item.intent = VerifyIntent::parse(s).map_err(|e| format!("{ctx}: {e}"))?;
        }
        "max_tris" => {
            item.max_tris = Some(parse_positive_usize(val, "max_tris", ctx)?);
        }
        "min_wall" => {
            item.min_wall_mm = parse_positive_f64(val, "min_wall", ctx)?;
        }
        "max_overhang" => {
            let x = parse_positive_f64(val, "max_overhang", ctx)?;
            if x >= 90.0 {
                return Err(format!("{ctx}: 'max_overhang' must be between 0 and 90 degrees"));
            }
            item.max_overhang_deg = x;
        }
        "bed" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'bed' must be a 'WxDxH' string"))?;
            item.bed_mm = Some(parse_bed_mm(s).map_err(|e| format!("{ctx}: {e}"))?);
        }
        "out" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'out' must be a string"))?;
            if s.trim().is_empty() {
                return Err(format!("{ctx}: 'out' must not be empty"));
            }
            item.out = Some(resolve_manifest_path(manifest_dir, s, false));
        }
        "render" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'render' must be a string"))?;
            if s.trim().is_empty() {
                return Err(format!("{ctx}: 'render' must not be empty"));
            }
            item.render = Some(resolve_manifest_path(manifest_dir, s, false));
        }
        "draw" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'draw' must be a string"))?;
            if s.trim().is_empty() {
                return Err(format!("{ctx}: 'draw' must not be empty"));
            }
            item.draw = Some(resolve_manifest_path(manifest_dir, s, false));
        }
        "size" => {
            item.size = parse_positive_usize(val, "size", ctx)?;
        }
        "view" => {
            let s = val.as_str().ok_or_else(|| format!("{ctx}: 'view' must be a string"))?;
            item.view = RenderView::parse(s).map_err(|e| format!("{ctx}: {e}"))?;
        }
        other => return Err(format!("{ctx}: unknown item key '{other}'")),
    }
    Ok(())
}

#[cold]
fn finalize_item(
    mut item: ItemConfig,
    idx: usize,
    out_dir: Option<&Path>,
    ctx: &str,
) -> Result<ItemConfig, String> {
    if item.script_path.is_some() && item.code.is_some() {
        return Err(format!("{ctx}: cannot specify both 'script'/'file' and 'code'/'expr'"));
    }
    if item.script_path.is_none() && item.code.is_none() {
        return Err(format!("{ctx}: item requires 'script'/'file' or 'code'/'expr'"));
    }
    let derived_name = item.name.clone().unwrap_or_else(|| {
        if let Some(ref sp) = item.script_path {
            Path::new(sp)
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("item")
                .to_string()
        } else {
            format!("item_{idx}")
        }
    });
    item.name = Some(derived_name.clone());
    if item.out.is_none() {
        if let Some(dir) = out_dir {
            item.out = Some(dir.join(format!("{}.glb", sanitize_stem(&derived_name))));
        }
    }
    Ok(item)
}

#[cold]
fn parse_json_item(
    v: &Value,
    idx: usize,
    defs: &BatchDefaults,
    manifest_dir: Option<&Path>,
) -> Result<ItemConfig, String> {
    let ctx = format!("manifest items[{idx}]");
    let mut item = ItemConfig::from_defaults(defs);
    match v {
        Value::String(s) => {
            if s.trim().is_empty() {
                return Err(format!("{ctx}: script path must not be empty"));
            }
            item.script_path = Some(s.trim().to_string());
        }
        Value::Object(map) => {
            for (k, val) in map {
                apply_item_kv(&mut item, k, val, manifest_dir, &ctx)?;
            }
        }
        _ => return Err(format!("{ctx}: expected string script path or object")),
    }
    finalize_item(item, idx, defs.out_dir.as_deref(), &ctx)
}

#[cold]
fn parse_json_manifest(
    raw: &str,
    defs: &mut BatchDefaults,
    manifest_dir: Option<&Path>,
) -> Result<Vec<ItemConfig>, String> {
    let root: Value = serde_json::from_str(raw).map_err(|e| format!("invalid batch JSON: {e}"))?;
    let arr: Vec<&Value> = match root {
        Value::Array(ref list) => list.iter().collect(),
        Value::Object(ref map) => {
            if let Some(dval) = map.get("defaults") {
                let dobj = dval
                    .as_object()
                    .ok_or("manifest 'defaults' must be a JSON object")?;
                for (k, v) in dobj {
                    apply_defaults_kv(defs, k, v, manifest_dir, "manifest.defaults")?;
                }
            }
            let mut list_opt: Option<&Vec<Value>> = None;
            for (k, v) in map {
                if k == "defaults" {
                    continue;
                }
                if k == "items" || k == "jobs" || k == "scripts" {
                    if list_opt.is_some() {
                        return Err("manifest must specify only one of 'items', 'jobs', or 'scripts'".into());
                    }
                    list_opt = Some(
                        v.as_array()
                            .ok_or_else(|| format!("manifest '{k}' must be an array"))?,
                    );
                } else {
                    apply_defaults_kv(defs, k, v, manifest_dir, "manifest")?;
                }
            }
            list_opt
                .ok_or("manifest object must contain an 'items', 'jobs', or 'scripts' array")?
                .iter()
                .collect()
        }
        _ => return Err("batch JSON manifest must be an array or object".into()),
    };
    let mut items = Vec::with_capacity(arr.len());
    for (idx, v) in arr.iter().enumerate() {
        items.push(parse_json_item(v, idx, defs, manifest_dir)?);
    }
    Ok(items)
}

#[cold]
fn strip_toml_comment(line: &str) -> &str {
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    for (i, b) in line.bytes().enumerate() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
                continue;
            }
            if q == b'"' && b == b'\\' {
                escaped = true;
            } else if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'#' {
            return &line[..i];
        }
    }
    line
}

#[cold]
fn parse_toml_value(raw: &str, ctx: &str) -> Result<Value, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(format!("{ctx}: empty TOML value"));
    }
    if s.starts_with('"') {
        return serde_json::from_str::<String>(s)
            .map(Value::String)
            .map_err(|e| format!("{ctx}: invalid TOML string: {e}"));
    }
    if s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2 {
        let inner = &s[1..s.len() - 1];
        if inner.contains('\'') {
            return Err(format!("{ctx}: invalid TOML literal string"));
        }
        return Ok(Value::String(inner.to_string()));
    }
    if s == "true" {
        return Ok(Value::Bool(true));
    }
    if s == "false" {
        return Ok(Value::Bool(false));
    }
    if let Ok(u) = s.parse::<u64>() {
        return Ok(Value::from(u));
    }
    if let Ok(f) = s.parse::<f64>() {
        if f.is_finite() {
            return Ok(Value::from(f));
        }
    }
    Err(format!("{ctx}: unsupported TOML value '{s}'"))
}

#[cold]
fn parse_toml_manifest(
    raw: &str,
    defs: &mut BatchDefaults,
    manifest_dir: Option<&Path>,
) -> Result<Vec<ItemConfig>, String> {
    let mut raw_items: Vec<Vec<(String, Value)>> = Vec::new();
    let mut in_item = false;
    let mut saw_header = false;
    for (ln, full_line) in raw.lines().enumerate() {
        let line = strip_toml_comment(full_line).trim();
        if line.is_empty() {
            continue;
        }
        let ctx = format!("manifest line {}", ln + 1);
        if line.starts_with('[') {
            if line == "[[items]]" || line == "[[jobs]]" {
                raw_items.push(Vec::new());
                in_item = true;
                saw_header = true;
                continue;
            }
            if line == "[defaults]" && !saw_header {
                in_item = false;
                continue;
            }
            return Err(format!("{ctx}: unsupported TOML table header '{line}'"));
        }
        let Some((k_raw, v_raw)) = line.split_once('=') else {
            return Err(format!("{ctx}: expected 'key = value'"));
        };
        let key = k_raw.trim();
        if key.is_empty() {
            return Err(format!("{ctx}: empty key"));
        }
        let val = parse_toml_value(v_raw, &ctx)?;
        if in_item {
            raw_items.last_mut().unwrap().push((key.to_string(), val));
        } else {
            apply_defaults_kv(defs, key, &val, manifest_dir, &ctx)?;
        }
    }
    let mut items = Vec::with_capacity(raw_items.len());
    for (idx, kvs) in raw_items.into_iter().enumerate() {
        let ctx = format!("manifest items[{idx}]");
        let mut item = ItemConfig::from_defaults(defs);
        for (k, v) in kvs {
            apply_item_kv(&mut item, &k, &v, manifest_dir, &ctx)?;
        }
        items.push(finalize_item(item, idx, defs.out_dir.as_deref(), &ctx)?);
    }
    Ok(items)
}

#[cold]
fn parse_path_list_manifest(raw: &str, defs: &BatchDefaults) -> Result<Vec<ItemConfig>, String> {
    let mut items = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let idx = items.len();
        let mut item = ItemConfig::from_defaults(defs);
        item.script_path = Some(trimmed.to_string());
        items.push(finalize_item(
            item,
            idx,
            defs.out_dir.as_deref(),
            &format!("manifest line {}", idx + 1),
        )?);
    }
    Ok(items)
}

#[cold]
fn write_artifact_parent(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create directory '{}': {e}", parent.display()))?;
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
pub(crate) fn run_batch(manifest_arg: &str, mut defs: BatchDefaults) {
    let t_all = Instant::now();
    let is_stdin = manifest_arg == "-";
    let manifest_bytes = if is_stdin {
        read_reader_bounded(io::stdin().lock(), MAX_SCRIPT_BYTES, "stdin batch manifest")
    } else {
        read_file_bounded(Path::new(manifest_arg), MAX_SCRIPT_BYTES, "batch manifest")
    }
    .unwrap_or_else(|e| exit_batch_error(EXIT_ERROR, &e));
    let manifest_text = String::from_utf8(manifest_bytes)
        .unwrap_or_else(|e| exit_batch_error(EXIT_ERROR, &format!("batch manifest invalid UTF-8: {e}")));
    let manifest_dir = if is_stdin {
        None
    } else {
        Path::new(manifest_arg)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
    };
    let ext = Path::new(manifest_arg)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let trimmed = manifest_text.trim_start();
    let items_res = if trimmed.starts_with('[') && !trimmed.starts_with("[[") && ext != "toml"
        || trimmed.starts_with('{')
    {
        parse_json_manifest(&manifest_text, &mut defs, manifest_dir)
    } else if ext == "toml"
        || manifest_text.contains("[[items]]")
        || manifest_text.contains("[[jobs]]")
    {
        parse_toml_manifest(&manifest_text, &mut defs, manifest_dir)
    } else {
        parse_path_list_manifest(&manifest_text, &defs)
    };
    let items = items_res.unwrap_or_else(|e| exit_batch_error(EXIT_ERROR, &e));
    if items.is_empty() {
        exit_batch_error(EXIT_ERROR, "batch manifest contains 0 items");
    }

    let mut planned: Vec<PathBuf> = Vec::new();
    for it in &items {
        for p in [&it.out, &it.render, &it.draw].into_iter().flatten() {
            planned.push(p.clone());
        }
    }
    if let Err(e) = check_output_path_collisions(&planned) {
        exit_batch_error(EXIT_ERROR, &e);
    }

    let mut rows: Vec<Value> = Vec::with_capacity(items.len());
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut overall_code = EXIT_OK;
    let mut all_wt = true;
    let mut total_nm = 0u64;
    let mut total_bytes = 0u64;
    let mut total_eval_ms = 0.0f64;
    let mut first_err: Option<String> = None;

    for it in &items {
        let name = it.name.as_deref().unwrap_or("item");
        let mut row = Map::new();
        map_str(&mut row, &[("name", name)]);
        if let Some(ref sp) = it.script_path {
            map_str(&mut row, &[("script", sp.as_str())]);
        }

        let src = if let Some(ref c) = it.code {
            if c.len() > MAX_SCRIPT_BYTES {
                let msg = format!("script exceeds max size ({MAX_SCRIPT_BYTES} bytes)");
                eprintln!("ERR [{name}]: {msg}");
                failed += 1;
                all_wt = false;
                overall_code = EXIT_ERROR;
                if first_err.is_none() {
                    first_err = Some(format!("{name}: {msg}"));
                }
                map_bool(&mut row, &[("ok", false), ("watertight", false)]);
                row.insert("exit_code".into(), Value::from(EXIT_ERROR));
                map_u64(&mut row, &[("non_manifold_edges", 0), ("bytes", 0)]);
                row.insert("eval_ms".into(), Value::from(0.0));
                map_str(&mut row, &[("error", &msg)]);
                rows.push(Value::Object(row));
                continue;
            }
            c.clone()
        } else {
            let sp = it.script_path.as_deref().unwrap();
            let resolved = resolve_manifest_path(manifest_dir, sp, true);
            match read_file_bounded(&resolved, MAX_SCRIPT_BYTES, "script file")
                .and_then(|b| String::from_utf8(b).map_err(|e| format!("invalid UTF-8: {e}")))
            {
                Ok(s) => s,
                Err(e) => {
                    let msg = format!("cannot read '{sp}': {e}");
                    eprintln!("ERR [{name}]: {msg}");
                    failed += 1;
                    all_wt = false;
                    overall_code = EXIT_ERROR;
                    if first_err.is_none() {
                        first_err = Some(format!("{name}: {msg}"));
                    }
                    map_bool(&mut row, &[("ok", false), ("watertight", false)]);
                    row.insert("exit_code".into(), Value::from(EXIT_ERROR));
                    map_u64(&mut row, &[("non_manifold_edges", 0), ("bytes", 0)]);
                    row.insert("eval_ms".into(), Value::from(0.0));
                    map_str(&mut row, &[("error", &msg)]);
                    rows.push(Value::Object(row));
                    continue;
                }
            }
        };

        let mut scene = Scene::new();
        scene.strict_manifold = it.strict && it.intent == VerifyIntent::Manufacture;
        scene.defer_trap_errors = true;
        scene.unit = it.unit.unwrap_or(LengthUnit::Mm);
        if defs.no_fs {
            scene.allow_fs_import = false;
            scene.fs_disabled_reason = Some("--no-fs");
        } else if let Some(ref root) = defs.allow_import_dir {
            scene.fs_import_root = Some(root.clone());
        }

        let obs = match eval_script(&mut scene, it.dialect, &src) {
            Ok(o) => o,
            Err(e) => {
                let code = if is_invariant_error(&e) || is_assertion_error(&e) {
                    EXIT_GATE_FAIL
                } else {
                    EXIT_ERROR
                };
                if code == EXIT_ERROR || overall_code == EXIT_OK {
                    overall_code = code;
                }
                failed += 1;
                all_wt = false;
                if first_err.is_none() {
                    first_err = Some(format!("{name}: {e}"));
                }
                eprintln!("ERR [{name}]: {e}");
                map_bool(&mut row, &[("ok", false), ("watertight", false)]);
                row.insert("exit_code".into(), Value::from(code));
                if let Some(pt) = parse_open_at_from_msg(&e) {
                    row.insert("open_at".into(), Value::Array(pt.into_iter().map(Value::from).collect()));
                }
                if let Some(pt) = parse_at_coords_from_msg(&e) {
                    row.insert("at".into(), Value::Array(pt.into_iter().map(Value::from).collect()));
                }
                if is_assertion_error(&e) {
                    map_str(&mut row, &[("code", "assertion_failed")]);
                }
                map_u64(&mut row, &[("non_manifold_edges", 0), ("bytes", 0)]);
                row.insert("eval_ms".into(), Value::from(0.0));
                map_str(&mut row, &[("error", &e)]);
                rows.push(Value::Object(row));
                continue;
            }
        };
        if let Some(u) = it.unit {
            scene.unit = u;
        }
        total_eval_ms += obs.elapsed_ms;

        let traps = scene.take_authoring_traps();
        let active_parts = scene.active_assembly_parts();
        let empty_parts = scene.part_names().is_empty();
        let mut violations: Vec<DfmIssue> = Vec::new();
        for &(code, ref msg) in &traps {
            violations.push(DfmIssue {
                severity: "error".into(),
                code: code.to_string(),
                message: msg.clone(),
            });
        }
        if empty_parts {
            violations.push(DfmIssue {
                severity: "error".into(),
                code: "empty_export".into(),
                message: "evaluation produced 0 exported parts (parts=0)".into(),
            });
        }
        match it.intent {
            VerifyIntent::Manufacture => {
                if it.print_check && !empty_parts {
                    let cfg = PrintCheckConfig {
                        unit: scene.unit,
                        min_wall_mm: it.min_wall_mm,
                        max_overhang_deg: it.max_overhang_deg,
                        bed_mm: it.bed_mm,
                    };
                    match scene.check_scene_printability(it.export_scene, None, &cfg) {
                        Ok(dfm) => {
                            if !dfm.pass {
                                violations.extend(dfm.errors);
                            }
                        }
                        Err(e) => {
                            violations.push(DfmIssue {
                                severity: "error".into(),
                                code: "dfm_error".into(),
                                message: e.to_string(),
                            });
                        }
                    }
                }
                if let Some(limit) = it.max_tris {
                    let tris: usize = active_parts
                        .iter()
                        .map(|&(_, m)| MeshInvariants::compute(m).tris)
                        .sum();
                    if tris > limit {
                        violations.push(DfmIssue {
                            severity: "error".into(),
                            code: "max_tris_exceeded".into(),
                            message: format!("triangle count {tris} exceeds max_tris {limit}"),
                        });
                    }
                }
                if it.strict && !obs.ok && violations.is_empty() {
                    violations.push(DfmIssue {
                        severity: "error".into(),
                        code: "invariant_violation".into(),
                        message: "strict manifold/watertight invariant check failed".into(),
                    });
                }
            }
            VerifyIntent::Asset => {
                let r = verify_asset_parts(&active_parts, &scene.scene_intents, scene.unit, it.max_tris);
                if !r.pass {
                    violations.extend(r.errors);
                }
            }
            VerifyIntent::Scene => {
                let r = verify_scene_parts(&active_parts, &scene.scene_intents, scene.unit, it.max_tris);
                if !r.pass {
                    violations.extend(r.errors);
                }
            }
        }

        let (mut verts, mut faces, mut tris, mut nm, mut bnd) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut wt = !obs.parts.is_empty();
        for inv in obs.parts.values() {
            verts += inv.verts;
            faces += inv.faces;
            tris += inv.tris;
            nm += inv.non_manifold_edges;
            bnd += inv.boundary_edges;
            if !inv.watertight {
                wt = false;
            }
        }
        total_nm += nm as u64;
        if !wt {
            all_wt = false;
        }

        let mut item_code = if violations.is_empty() {
            EXIT_OK
        } else {
            EXIT_GATE_FAIL
        };
        let mut err_msg = if violations.is_empty() {
            None
        } else {
            Some(join_issue_msgs(&violations))
        };

        let mut out_bytes = 0u64;
        let mut render_bytes = 0u64;
        let mut draw_bytes = 0u64;
        if item_code == EXIT_OK {
            let render_opts = RenderOpts {
                view: it.view,
                zoom: 1.0,
                focus: None,
            };
            if let Some(ref out_p) = it.out {
                let res = write_artifact_parent(out_p).and_then(|()| {
                    let oext = out_p
                        .extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.to_ascii_lowercase())
                        .unwrap_or_default();
                    if oext == "png" {
                        if it.export_scene {
                            scene
                                .render_scene_preview_with_opts(out_p, it.size, render_opts)
                                .map_err(|e| e.to_string())
                        } else {
                            scene
                                .render_preview_with_opts(out_p, None, it.size, render_opts)
                                .map_err(|e| e.to_string())
                        }
                    } else if oext == "svg" {
                        if it.export_scene {
                            scene
                                .export_scene_blueprint_svg(out_p)
                                .map_err(|e| e.to_string())
                        } else {
                            scene
                                .export_blueprint_svg(out_p, None)
                                .map_err(|e| e.to_string())
                        }
                    } else {
                        export_with_blend_bridge(&scene, out_p, it.export_scene, it.quantize)
                    }
                });
                match res {
                    Ok(()) => {
                        out_bytes = std::fs::metadata(out_p).map(|m| m.len()).unwrap_or(0);
                        row.insert("out".into(), Value::String(out_p.to_string_lossy().into_owned()));
                    }
                    Err(e) => {
                        item_code = EXIT_ERROR;
                        err_msg = Some(format!("export failed: {e}"));
                    }
                }
            }
            if item_code == EXIT_OK {
                if let Some(ref png_p) = it.render {
                    let res = write_artifact_parent(png_p).and_then(|()| {
                        if it.export_scene {
                            scene
                                .render_scene_preview_with_opts(png_p, it.size, render_opts)
                                .map_err(|e| e.to_string())
                        } else {
                            scene
                                .render_preview_with_opts(png_p, None, it.size, render_opts)
                                .map_err(|e| e.to_string())
                        }
                    });
                    match res {
                        Ok(()) => {
                            render_bytes = std::fs::metadata(png_p).map(|m| m.len()).unwrap_or(0);
                            row.insert("render".into(), Value::String(png_p.to_string_lossy().into_owned()));
                            row.insert("render_bytes".into(), Value::from(render_bytes));
                        }
                        Err(e) => {
                            item_code = EXIT_ERROR;
                            err_msg = Some(format!("render failed: {e}"));
                        }
                    }
                }
            }
            if item_code == EXIT_OK {
                if let Some(ref svg_p) = it.draw {
                    let res = write_artifact_parent(svg_p).and_then(|()| {
                        if it.export_scene {
                            scene
                                .export_scene_blueprint_svg(svg_p)
                                .map_err(|e| e.to_string())
                        } else {
                            scene
                                .export_blueprint_svg(svg_p, None)
                                .map_err(|e| e.to_string())
                        }
                    });
                    match res {
                        Ok(()) => {
                            draw_bytes = std::fs::metadata(svg_p).map(|m| m.len()).unwrap_or(0);
                            row.insert("draw".into(), Value::String(svg_p.to_string_lossy().into_owned()));
                            row.insert("draw_bytes".into(), Value::from(draw_bytes));
                        }
                        Err(e) => {
                            item_code = EXIT_ERROR;
                            err_msg = Some(format!("draw failed: {e}"));
                        }
                    }
                }
            }
        }

        let item_bytes = if it.out.is_some() {
            out_bytes
        } else {
            render_bytes + draw_bytes
        };
        total_bytes += item_bytes;

        let ok = item_code == EXIT_OK;
        if ok {
            passed += 1;
        } else {
            failed += 1;
            if item_code == EXIT_ERROR || overall_code == EXIT_OK {
                overall_code = item_code;
            }
            if let Some(ref em) = err_msg {
                eprintln!("ERR [{name}]: {em}");
                if first_err.is_none() {
                    first_err = Some(format!("{name}: {em}"));
                }
            }
        }
        for w in &obs.warnings {
            eprintln!("WARN [{name}]: {w}");
        }

        map_bool(&mut row, &[("ok", ok), ("watertight", wt)]);
        row.insert("exit_code".into(), Value::from(item_code));
        map_u64(
            &mut row,
            &[
                ("parts", obs.parts.len()),
                ("verts", verts),
                ("faces", faces),
                ("tris", tris),
                ("non_manifold_edges", nm),
                ("boundary_edges", bnd),
            ],
        );
        row.insert("bytes".into(), Value::from(item_bytes));
        row.insert("eval_ms".into(), Value::from(round2(obs.elapsed_ms)));
        if !obs.warnings.is_empty() {
            row.insert(
                "warnings".into(),
                Value::Array(obs.warnings.into_iter().map(Value::String).collect()),
            );
        }
        if let Some(em) = err_msg {
            map_str(&mut row, &[("error", &em)]);
        }
        rows.push(Value::Object(row));
    }

    let elapsed_ms = t_all.elapsed().as_secs_f64() * 1000.0;
    let mut out = Map::new();
    map_bool(
        &mut out,
        &[
            ("ok", overall_code == EXIT_OK),
            ("watertight", overall_code == EXIT_OK && all_wt),
        ],
    );
    out.insert("exit_code".into(), Value::from(overall_code));
    map_u64(&mut out, &[("total", items.len()), ("passed", passed), ("failed", failed)]);
    out.insert("non_manifold_edges".into(), Value::from(total_nm));
    out.insert("bytes".into(), Value::from(total_bytes));
    out.insert("eval_ms".into(), Value::from(round2(total_eval_ms)));
    out.insert("elapsed_ms".into(), Value::from(round2(elapsed_ms)));
    if let Some(err) = first_err {
        map_str(&mut out, &[("error", &err)]);
    }
    out.insert("items".into(), Value::Array(rows));
    write_stdout_line(&Value::Object(out).to_string());
    if overall_code != EXIT_OK {
        process::exit(overall_code);
    }
}

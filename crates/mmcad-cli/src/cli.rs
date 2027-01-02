//! Shared CLI entrypoint for `mmcad`.
//!
//! Deterministic exit codes across all commands:
//! - `0`: success / all checks passed
//! - `1`: usage/CLI argument error, file I/O error, parse/evaluation runtime error
//! - `2`: geometry invariant (`--strict`) or 3D-printing DFM gate failure

#[path = "batch.rs"]
mod batch;
#[cfg(feature = "compare")]
#[path = "compare.rs"]
mod compare;
#[cfg(feature = "shade")]
#[path = "shot.rs"]
mod shot;
#[path = "verify.rs"]
mod verify;

use mmcad_core::dfm::count_solid_shells;
use mmcad_core::import::{import_mesh_with_meta, read_file_bounded, read_reader_bounded};
use mmcad_core::math::Vec3;
use mmcad_core::{
    check_printability, parse_bed_mm, DfmIssue, LengthUnit, MeshInvariants, PrintCheckConfig,
    PrintCheckReport, RenderOpts, RenderView, Scene,
};
use mmcad_lang::{
    eval_script, spec_topic, Dialect, MAX_SCRIPT_BYTES, SPEC_COMPACT, SPEC_PIPE, SPEC_PIPE_GBNF,
};
use serde_json::{json, Map, Value};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::time::Instant;
use verify::{
    build_canonical_baseline, diff_canonical_baseline, map_bool, map_str, map_u64,
    verify_asset_parts, verify_scene_parts, VerifyIntent, VerifyReport,
};

pub(crate) const EXIT_OK: i32 = 0;
pub(crate) const EXIT_ERROR: i32 = 1;
pub(crate) const EXIT_GATE_FAIL: i32 = 2;
const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cold]
pub(crate) fn write_stdout_line(line: &str) {
    use std::io::Write;
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    let res = handle
        .write_all(line.as_bytes())
        .and_then(|_| handle.write_all(b"\n"))
        .and_then(|_| handle.flush());
    if let Err(e) = res {
        if e.kind() == io::ErrorKind::BrokenPipe {
            process::exit(EXIT_OK);
        }
        eprintln!("ERR: stdout write failed: {e}");
        process::exit(EXIT_ERROR);
    }
}

macro_rules! out_println {
    () => {
        $crate::cli::write_stdout_line("")
    };
    ($($arg:tt)*) => {
        $crate::cli::write_stdout_line(&format!($($arg)*))
    };
}
#[cfg(any(feature = "compare", feature = "shade"))]
pub(crate) use out_println;

fn invoked_bin_name() -> &'static str {
    "mmcad"
}

fn flag_takes_value(flag: &str) -> bool {
    #[cfg(feature = "compare")]
    if compare::takes_value(flag) {
        return true;
    }
    #[cfg(feature = "shade")]
    if shot::takes_value(flag) {
        return true;
    }
    matches!(
        flag,
        "-e" | "--expr"
            | "-d"
            | "--dialect"
            | "-u"
            | "--unit"
            | "-o"
            | "--out"
            | "--render"
            | "--draw"
            | "--size"
            | "--view"
            | "--zoom"
            | "--focus"
            | "--min-wall"
            | "--max-overhang"
            | "--bed"
            | "--intent"
            | "--max-tris"
            | "--save-baseline"
            | "--baseline"
            | "--variant"
            | "--batch"
            | "--out-dir"
            | "--allow-import-dir"
            | "-t"
            | "--topic"
    )
}

fn has_json_flag(args: &[String]) -> bool {
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            break;
        }
        if a == "--json" {
            return true;
        }
        if a.starts_with("--") && a.contains('=') {
            i += 1;
        } else if flag_takes_value(a) {
            i += 2;
        } else {
            i += 1;
        }
    }
    false
}

fn split_long_flag(arg: &str) -> (&str, Option<&str>) {
    if arg.starts_with("--") {
        if let Some((k, v)) = arg.split_once('=') {
            return (k, Some(v));
        }
    }
    (arg, None)
}

#[cold]
#[inline(never)]
fn take_val(
    args: &[String],
    i: &mut usize,
    inline: Option<&str>,
    flag: &str,
    expect: &str,
    as_json: bool,
) -> String {
    if let Some(v) = inline {
        *i += 1;
        return v.to_string();
    }
    if *i + 1 < args.len() {
        let v = args[*i + 1].clone();
        *i += 2;
        return v;
    }
    exit_error(as_json, EXIT_ERROR, &format!("{flag} requires {expect}"));
}

#[cold]
#[inline(never)]
fn exit_error(as_json: bool, exit_code: i32, msg: &str) -> ! {
    if as_json {
        let mut out = Map::new();
        map_bool(&mut out, &[("ok", false)]);
        out.insert("exit_code".into(), Value::from(exit_code));
        map_str(&mut out, &[("error", msg)]);
        out_println!("{}", Value::Object(out));
    } else {
        eprintln!("ERR: {msg}");
    }
    process::exit(exit_code);
}

#[cold]
pub(crate) fn parse_open_at_from_msg(msg: &str) -> Option<[f64; 3]> {
    let idx = msg.find("open_at=[")?;
    let rest = &msg[idx + 9..];
    let end = rest.find(']')?;
    let mut parts = rest[..end].split(',');
    let x = parts.next()?.trim().parse::<f64>().ok()?;
    let y = parts.next()?.trim().parse::<f64>().ok()?;
    let z = parts.next()?.trim().parse::<f64>().ok()?;
    if x.is_finite() && y.is_finite() && z.is_finite() {
        Some([x, y, z])
    } else {
        None
    }
}

fn json_f64_3(p: [f64; 3]) -> Value {
    Value::Array(vec![Value::from(p[0]), Value::from(p[1]), Value::from(p[2])])
}

#[cold]
pub(crate) fn parse_at_coords_from_msg(msg: &str) -> Option<[f64; 3]> {
    let idx = msg.find("at=(")?;
    let rest = &msg[idx + 4..];
    let end = rest.find(')')?;
    let mut parts = rest[..end].split(',');
    let x = parts.next()?.trim().parse::<f64>().ok()?;
    let y = parts.next()?.trim().parse::<f64>().ok()?;
    let z = parts.next()?.trim().parse::<f64>().ok()?;
    if x.is_finite() && y.is_finite() && z.is_finite() {
        Some([x, y, z])
    } else {
        None
    }
}

#[cold]
pub(crate) fn is_assertion_error(err: &str) -> bool {
    mmcad_core::dfm::contains_ascii_ci(err, "assertion failed (")
        || err.starts_with("assertion failed")
}

#[cold]
fn normalize_path_key_ci(p: &Path) -> String {
    let raw = p.to_string_lossy().replace('\\', "/");
    let mut segs: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if let Some(prev) = segs.last() {
                if *prev != ".." {
                    segs.pop();
                    continue;
                }
            }
        }
        segs.push(seg);
    }
    let prefix = if raw.starts_with('/') { "/" } else { "" };
    format!("{prefix}{}", segs.join("/")).to_lowercase()
}

#[cold]
pub(crate) fn check_output_path_collisions(paths: &[PathBuf]) -> Result<(), String> {
    let mut seen: Vec<(String, String)> = Vec::with_capacity(paths.len());
    for p in paths {
        let key = normalize_path_key_ci(p);
        let disp = p.display().to_string();
        if let Some((_, prev)) = seen.iter().find(|(k, _)| k == &key) {
            return Err(format!(
                "case-insensitive output path collision: '{prev}' and '{disp}'"
            ));
        }
        seen.push((key, disp));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn exit_invariant_error(as_json: bool, msg: &str) -> ! {
    let is_assert = is_assertion_error(msg);
    if as_json {
        let mut viol = Map::new();
        let code = if is_assert {
            "assertion_failed"
        } else {
            "invariant_violation"
        };
        map_str(&mut viol, &[("severity", "error"), ("code", code), ("message", msg)]);
        if let Some(pt) = parse_open_at_from_msg(msg) {
            viol.insert("open_at".into(), json_f64_3(pt));
        }
        if let Some(pt) = parse_at_coords_from_msg(msg) {
            viol.insert("at".into(), json_f64_3(pt));
        }
        let mut out = Map::new();
        map_bool(&mut out, &[("ok", false)]);
        out.insert("exit_code".into(), Value::from(EXIT_GATE_FAIL));
        map_str(&mut out, &[("error", msg)]);
        if is_assert {
            if let Some(pt) = parse_at_coords_from_msg(msg) {
                out.insert("at".into(), json_f64_3(pt));
            }
        }
        out.insert("violations".into(), Value::Array(vec![Value::Object(viol)]));
        out_println!("{}", Value::Object(out));
    } else {
        eprintln!("ERR: {msg}");
    }
    process::exit(EXIT_GATE_FAIL);
}

#[cold]
pub(crate) fn is_invariant_error(err: &str) -> bool {
    mmcad_core::dfm::contains_ascii_ci(err, "invariant violation on ")
        || mmcad_core::dfm::contains_ascii_ci(err, "authoring trap [")
}

#[cold]
pub(crate) fn join_issue_msgs(issues: &[DfmIssue]) -> String {
    let mut s = String::new();
    for (idx, it) in issues.iter().enumerate() {
        if idx > 0 {
            s.push_str("; ");
        }
        s.push_str(&it.message);
    }
    s
}

#[cold]
fn parse_min_wall(raw: &str, as_json: bool) -> f64 {
    let val = raw.parse::<f64>().unwrap_or(f64::NAN);
    if !val.is_finite() || val <= 0.0 {
        exit_error(
            as_json,
            EXIT_ERROR,
            "--min-wall must be a finite positive number (mm)",
        );
    }
    val
}

#[cold]
fn parse_max_overhang(raw: &str, as_json: bool) -> f64 {
    let val = raw.parse::<f64>().unwrap_or(f64::NAN);
    if !val.is_finite() || val <= 0.0 || val >= 90.0 {
        exit_error(
            as_json,
            EXIT_ERROR,
            "--max-overhang must be between 0 and 90 degrees",
        );
    }
    val
}

#[cold]
fn parse_render_size(raw: &str, as_json: bool) -> usize {
    match raw.parse::<usize>() {
        Ok(n) if n > 0 => n,
        _ => exit_error(as_json, EXIT_ERROR, "--size must be a positive integer"),
    }
}

#[cold]
fn parse_max_tris(raw: &str, as_json: bool) -> usize {
    match raw.parse::<usize>() {
        Ok(n) if n > 0 => n,
        _ => exit_error(as_json, EXIT_ERROR, "--max-tris must be a positive integer"),
    }
}

#[cold]
#[inline(never)]
fn handle_baseline(
    baseline_doc: &Value,
    save_path: Option<&Path>,
    cmp_path: Option<&Path>,
    intent: VerifyIntent,
    as_json: bool,
) -> Option<i32> {
    if let Some(sp) = save_path {
        let s = serde_json::to_string(baseline_doc).unwrap_or_else(|e| {
            exit_error(as_json, EXIT_ERROR, &format!("baseline serialize error: {e}"))
        });
        if let Err(e) = std::fs::write(sp, s) {
            exit_error(
                as_json,
                EXIT_ERROR,
                &format!("cannot write baseline '{}': {e}", sp.display()),
            );
        }
    }
    let bp = cmp_path?;
    let raw_bytes = read_file_bounded(bp, MAX_SCRIPT_BYTES, "baseline JSON")
        .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &format!("cannot read baseline '{}': {e}", bp.display())));
    let raw = std::str::from_utf8(&raw_bytes).unwrap_or_else(|e| {
        exit_error(
            as_json,
            EXIT_ERROR,
            &format!("invalid baseline UTF-8 '{}': {e}", bp.display()),
        )
    });
    let saved: Value = serde_json::from_str(raw).unwrap_or_else(|e| {
        exit_error(
            as_json,
            EXIT_ERROR,
            &format!("invalid baseline JSON '{}': {e}", bp.display()),
        )
    });
    let regressions = diff_canonical_baseline(baseline_doc, &saved)
        .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
    let pass = regressions.is_empty();
    let code = if pass { EXIT_OK } else { EXIT_GATE_FAIL };
    if as_json {
        let mut m = Map::new();
        map_bool(&mut m, &[("ok", pass), ("baseline_pass", pass)]);
        m.insert("exit_code".into(), Value::from(code));
        map_str(&mut m, &[("intent", intent.as_str())]);
        let rval = serde_json::to_value(&regressions).unwrap_or(Value::Null);
        m.insert("regressions".into(), rval.clone());
        if !pass {
            let summary = join_issue_msgs(&regressions);
            map_str(&mut m, &[("error", &summary)]);
            m.insert("violations".into(), rval);
        }
        out_println!("{}", Value::Object(m));
    } else if !pass {
        for r in &regressions {
            out_println!("REGRESSION [{}]: {}", r.code, r.message);
        }
    }
    Some(code)
}

#[cold]
fn parse_focus_vec3(raw: &str, as_json: bool) -> Vec3 {
    let parts: Vec<&str> = raw.split(',').map(|s| s.trim()).collect();
    if parts.len() != 3 {
        exit_error(as_json, EXIT_ERROR, &format!("--focus expects 'x,y,z' (got '{raw}')"));
    }
    let parse_f = |s: &str| -> f64 {
        let v: f64 = s.parse().unwrap_or_else(|_| {
            exit_error(as_json, EXIT_ERROR, &format!("invalid coordinate '{s}' in --focus"))
        });
        if !v.is_finite() {
            exit_error(as_json, EXIT_ERROR, "--focus coordinates must be finite");
        }
        v
    };
    Vec3::new(parse_f(parts[0]), parse_f(parts[1]), parse_f(parts[2]))
}

#[cold]
fn print_help(bin: &str) {
    out_println!(
        "{bin} {VERSION} — lightweight pure-Rust headless 3D polyhedral modeling & DFM engine\n\
         \n\
         USAGE:\n\
           {bin} schema [--json]\n\
           {bin} eval [-e SCRIPT | file | -] [--batch FILE|-] [--dialect pipe|compact] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--unit mm|cm|m|in] [--variant 'k=v;...']... [--out-dir DIR] [--print-check] [--intent manufacture|asset|scene] [--max-tris N] [--save-baseline FILE] [--baseline FILE] [--min-wall MM] [--max-overhang DEG] [--bed WxDxH] [--scene] [--quantize] [--out FILE] [--render PNG] [--draw SVG] [--size N] [--view NAME] [--zoom Z] [--focus X,Y,Z] [--json]\n\
           {bin} check|lint [-e SCRIPT | file | -] [--dialect pipe|compact] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--no-print-check] [--intent manufacture|asset|scene] [--max-tris N] [--save-baseline FILE] [--baseline FILE] [--unit mm|cm|m|in] [--min-wall MM] [--max-overhang DEG] [--bed WxDxH] [--scene] [--json]\n\
           {bin} inspect <file.(glb|3mf|stl|obj)> [--unit mm|cm|m|in] [--print-check] [--strict] [--intent manufacture|asset|scene] [--max-tris N] [--save-baseline FILE] [--baseline FILE] [--min-wall MM] [--max-overhang DEG] [--bed WxDxH] [--yup|--no-yup] [--json]\n\
           {bin} render [-e SCRIPT | file | -] --out preview.png [--size 512] [--view NAME] [--zoom Z] [--focus X,Y,Z] [--scene] [--dialect pipe|compact] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--unit mm|cm|m|in] [--json]\n\
           {bin} draw [-e SCRIPT | file | -] --out blueprint.svg [--scene] [--dialect pipe|compact] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--unit mm|cm|m|in] [--json]\n\
           {bin} spec [<op>] [--dialect pipe|compact] [--gbnf] [--topic NAME] [--json]\n\
           {bin} version [--json]\n\
         \n\
         EXIT CODES:\n\
           0  Success / all requested checks passed\n\
           1  CLI usage, argument, I/O, parse, or evaluation runtime error\n\
           2  Geometry invariant (--strict) or 3D-printing DFM gate failure\n\
         \n\
         Under --json, every command writes exactly one valid JSON object to stdout (including on exit 1 and 2)."
    );
    #[cfg(feature = "compare")]
    out_println!("\nOPT-IN (cargo feature `compare`):\n  {bin} {}", compare::USAGE);
    #[cfg(feature = "shade")]
    out_println!("\nOPT-IN (cargo feature `shade`):\n  {bin} {}", shot::USAGE);
}

const SCHEMA_JSON_TEMPLATE: &str = r#"{"commands":[{"args":[],"examples":["mmcad schema --json"],"flags":[{"default":false,"description":"Emit single-line compact JSON to stdout.","name":"--json","type":"boolean"}],"name":"schema","summary":"Emit machine-readable CLI schema describing commands, flags, formats, units, and exit codes."},{"args":[{"description":"Script file path or '-' for stdin (omit when using -e/--expr).","name":"input","required":false}],"examples":["mmcad eval -e \"b = box(20, 20, 10, z0=0)\" --out box.glb --json","mmcad eval --strict --print-check --bed 256x256x256 --json part.mmcad"],"flags":[{"description":"Inline modeling script expression.","name":"--expr","short":"-e","type":"string"},{"default":"pipe","description":"Script syntax dialect.","name":"--dialect","short":"-d","type":"string","values":["pipe","compact"]},{"default":true,"description":"Enforce strict manifold/watertight topological invariants (exit 2 on failure).","name":"--strict","type":"boolean"},{"default":false,"description":"Disable strict topological rollbacks during evaluation.","name":"--no-strict","type":"boolean"},{"default":"mm","description":"Override modeling length unit.","name":"--unit","short":"-u","type":"string","values":["mm","cm","m","in"]},{"default":false,"description":"Run 3D-printing DFM gate after evaluation (exit 2 on failure).","name":"--print-check","type":"boolean"},{"default":"manufacture","description":"Verification profile intent.","name":"--intent","type":"string","values":["manufacture","asset","scene"]},{"description":"Max triangle budget.","name":"--max-tris","type":"integer"},{"description":"Save baseline JSON.","name":"--save-baseline","type":"path"},{"description":"Compare against baseline JSON.","name":"--baseline","type":"path"},{"default":0.8,"description":"Minimum wall thickness threshold in mm.","name":"--min-wall","type":"number","unit":"mm"},{"default":45.0,"description":"Overhang warning angle from vertical (0..90 deg).","name":"--max-overhang","type":"number","unit":"deg"},{"description":"Optional printer build volume WxDxH in mm (e.g. 256x256x256).","name":"--bed","type":"string"},{"default":false,"description":"Export/render/check all named scene parts together.","name":"--scene","type":"boolean"},{"default":false,"description":"Emit KHR_mesh_quantization compressed .glb vertex attributes.","name":"--quantize","type":"boolean"},{"description":"Inline parametric binding override (repeatable), e.g. 'd=10;teeth=20'.","name":"--variant","type":"string"},{"description":"Batch manifest path (JSON, TOML, or newline-delimited script list, or '-' for stdin).","name":"--batch","type":"path"},{"description":"Output directory for deterministic per-variant exports.","name":"--out-dir","type":"path"},{"description":"Export CAD/mesh output (.glb, .3mf, .step, .stl, .obj, .blend).","name":"--out","short":"-o","type":"path"},{"description":"Render studio preview PNG.","name":"--render","type":"path"},{"description":"Export dimensioned orthographic SVG blueprint.","name":"--draw","type":"path"},{"default":512,"description":"Studio PNG view size in pixels.","name":"--size","type":"integer"},{"default":"quad","description":"Studio PNG camera view.","name":"--view","type":"string","values":["quad","iso","front","right","top","back","left","bottom"]},{"default":1.0,"description":"Studio PNG orthographic zoom factor.","name":"--zoom","type":"number"},{"description":"Studio PNG camera focus point x,y,z in active units.","name":"--focus","type":"string"},{"default":false,"description":"Emit exactly one valid JSON object on stdout.","name":"--json","type":"boolean"}],"name":"eval","summary":"Evaluate a modeling script from -e, file, or stdin with transactional strict checks, optional DFM gate, and exports."},{"aliases":["lint"],"args":[{"description":"Script file path or '-' for stdin (omit when using -e/--expr).","name":"input","required":false}],"examples":["mmcad check -e \"enc = box(40, 30, 15, z0=0) | shell(2.0, open_top=true)\" --json","mmcad check --intent asset --max-tris 5000 --json prop.fp"],"flags":[{"description":"Inline modeling script expression.","name":"--expr","short":"-e","type":"string"},{"default":"pipe","description":"Script syntax dialect.","name":"--dialect","short":"-d","type":"string","values":["pipe","compact"]},{"default":true,"description":"Enforce strict manifold invariants.","name":"--strict","type":"boolean"},{"default":false,"description":"Allow non-manifold geometry past evaluation into DFM report.","name":"--no-strict","type":"boolean"},{"default":false,"description":"Skip 3D-printing DFM checks and run strict manifold check only.","name":"--no-print-check","type":"boolean"},{"default":"manufacture","description":"Verification profile intent.","name":"--intent","type":"string","values":["manufacture","asset","scene"]},{"description":"Max triangle budget.","name":"--max-tris","type":"integer"},{"description":"Save baseline JSON.","name":"--save-baseline","type":"path"},{"description":"Compare against baseline JSON.","name":"--baseline","type":"path"},{"default":"mm","description":"Override modeling length unit.","name":"--unit","short":"-u","type":"string","values":["mm","cm","m","in"]},{"default":0.8,"description":"Minimum wall thickness threshold in mm.","name":"--min-wall","type":"number","unit":"mm"},{"default":45.0,"description":"Overhang warning angle from vertical (0..90 deg).","name":"--max-overhang","type":"number","unit":"deg"},{"description":"Optional printer build volume WxDxH in mm.","name":"--bed","type":"string"},{"default":false,"description":"Check all named scene parts merged together.","name":"--scene","type":"boolean"},{"default":false,"description":"Emit exactly one valid JSON object on stdout.","name":"--json","type":"boolean"}],"name":"check","summary":"Validate script geometry against manufacture, asset, or scene verification profile (alias: lint)."},{"args":[{"description":"Path to external mesh file (.glb, .3mf, .stl, .obj).","name":"file","required":true}],"examples":["mmcad inspect part.3mf --print-check --json","mmcad inspect model.glb --intent asset --json"],"flags":[{"description":"Override mesh unit (defaults to 3MF <model unit>, GLB meters, or mm).","name":"--unit","short":"-u","type":"string","values":["mm","cm","m","in"]},{"default":false,"description":"Run 3D-printing DFM gate on the imported mesh (exit 2 on failure).","name":"--print-check","type":"boolean"},{"default":false,"description":"Exit 2 if the imported mesh is not a valid closed manifold solid.","name":"--strict","type":"boolean"},{"default":"manufacture","description":"Verification profile intent.","name":"--intent","type":"string","values":["manufacture","asset","scene"]},{"description":"Max triangle budget.","name":"--max-tris","type":"integer"},{"description":"Save baseline JSON.","name":"--save-baseline","type":"path"},{"description":"Compare against baseline JSON.","name":"--baseline","type":"path"},{"default":0.8,"description":"Minimum wall thickness threshold in mm for --print-check.","name":"--min-wall","type":"number","unit":"mm"},{"default":45.0,"description":"Overhang warning threshold in degrees for --print-check.","name":"--max-overhang","type":"number","unit":"deg"},{"description":"Optional printer build volume WxDxH in mm for --print-check.","name":"--bed","type":"string"},{"description":"Force Y-up -> Z-up conversion when importing .glb.","name":"--yup","type":"boolean"},{"description":"Disable Y-up -> Z-up conversion when importing .glb.","name":"--no-yup","type":"boolean"},{"default":false,"description":"Emit exactly one valid JSON object on stdout.","name":"--json","type":"boolean"}],"name":"inspect","summary":"Inspect an external .glb, .3mf, .stl, or .obj mesh file for dimensions in mm, topology, volume, and optional DFM checks."},{"args":[{"description":"Script file path or '-' for stdin (omit when using -e/--expr).","name":"input","required":false}],"examples":["mmcad render -e \"b = box(20, 20, 10)\" --out preview.png --json"],"flags":[{"description":"Inline modeling script expression.","name":"--expr","short":"-e","type":"string"},{"description":"Output PNG file path.","name":"--out","required":true,"short":"-o","type":"path"},{"default":512,"description":"Pixel size per image.","name":"--size","type":"integer"},{"default":"quad","description":"Studio PNG camera view.","name":"--view","type":"string","values":["quad","iso","front","right","top","back","left","bottom"]},{"default":1.0,"description":"Studio PNG orthographic zoom factor.","name":"--zoom","type":"number"},{"description":"Studio PNG camera focus point x,y,z in active units.","name":"--focus","type":"string"},{"default":false,"description":"Composite all public scene parts.","name":"--scene","type":"boolean"},{"default":"pipe","description":"Script syntax dialect.","name":"--dialect","short":"-d","type":"string","values":["pipe","compact"]},{"default":true,"description":"Enforce strict manifold invariants.","name":"--strict","type":"boolean"},{"default":false,"description":"Disable strict topological rollbacks.","name":"--no-strict","type":"boolean"},{"default":"mm","description":"Override modeling length unit.","name":"--unit","short":"-u","type":"string","values":["mm","cm","m","in"]},{"default":false,"description":"Emit exactly one valid JSON object on stdout.","name":"--json","type":"boolean"}],"name":"render","summary":"Evaluate a script and render a 4-view studio PNG preview."},{"args":[{"description":"Script file path or '-' for stdin (omit when using -e/--expr).","name":"input","required":false}],"examples":["mmcad draw -e \"b = box(20, 20, 10)\" --out blueprint.svg --json"],"flags":[{"description":"Inline modeling script expression.","name":"--expr","short":"-e","type":"string"},{"description":"Output SVG file path.","name":"--out","required":true,"short":"-o","type":"path"},{"default":false,"description":"Composite all public scene parts.","name":"--scene","type":"boolean"},{"default":"pipe","description":"Script syntax dialect.","name":"--dialect","short":"-d","type":"string","values":["pipe","compact"]},{"default":true,"description":"Enforce strict manifold invariants.","name":"--strict","type":"boolean"},{"default":false,"description":"Disable strict topological rollbacks.","name":"--no-strict","type":"boolean"},{"default":"mm","description":"Override modeling length unit.","name":"--unit","short":"-u","type":"string","values":["mm","cm","m","in"]},{"default":false,"description":"Emit exactly one valid JSON object on stdout.","name":"--json","type":"boolean"}],"name":"draw","summary":"Evaluate a script and export a dimensioned orthographic SVG engineering blueprint."},{"args":[{"description":"Optional operator symbol or topic name (e.g. gear, extrude2d, assert, or hardsurface, nature, deform, curves, uv, remesh, scene, print).","name":"topic","required":false}],"examples":["mmcad spec --json","mmcad spec gear --json","mmcad spec --topic print --json"],"flags":[{"default":"pipe","description":"Language dialect specification.","name":"--dialect","short":"-d","type":"string","values":["pipe","compact"]},{"description":"On-demand domain topic guide.","name":"--topic","short":"-t","type":"string","values":["hardsurface","nature","deform","curves","uv","remesh","scene","print"]},{"default":false,"description":"Emit formal GBNF grammar for constrained decoding.","name":"--gbnf","type":"boolean"},{"default":false,"description":"Emit single JSON envelope containing the spec string.","name":"--json","type":"boolean"}],"name":"spec","summary":"Print Mmcad-Pipe or Mmcad-DSL modeling specification, operator lookup, topic guide, or formal GBNF grammar."},{"args":[],"examples":["mmcad version --json"],"flags":[{"default":false,"description":"Emit JSON version metadata.","name":"--json","type":"boolean"}],"name":"version","summary":"Print CLI version metadata."}],"default_dialect":"pipe","default_unit":"mm","dialects":["pipe","compact"],"exit_code":0,"exit_codes":{"0":"success / all requested checks passed","1":"usage/CLI argument error, file I/O error, or parse/evaluation runtime error","2":"geometry invariant (--strict) or DFM/verification gate failure"},"export_formats":["glb","3mf","step","stp","stl","obj","png","svg","blend"],"import_formats":["glb","3mf","stl","obj"],"license":"MIT","ok":true,"schema_version":"1.0.0","tool":"mmcad","units":["mm","cm","m","in"]}"#;

#[cold]
fn build_schema_json() -> Value {
    let mut v: Value = serde_json::from_str(SCHEMA_JSON_TEMPLATE).expect("valid schema json");
    v["version"] = Value::String(VERSION.to_string());
    if let Some(commands) = v["commands"].as_array_mut() {
        for cmd in commands.iter_mut() {
            let name = cmd["name"].as_str().unwrap_or("");
            if matches!(name, "eval" | "check" | "render" | "draw") {
                if let Some(flags) = cmd["flags"].as_array_mut() {
                    flags.push(json!({
                        "default": false,
                        "description": "Block all script load()/import() filesystem reads (overrides --allow-import-dir).",
                        "name": "--no-fs",
                        "type": "boolean"
                    }));
                    flags.push(json!({
                        "description": "Confine script load()/import() filesystem reads inside this existing directory.",
                        "name": "--allow-import-dir",
                        "type": "path"
                    }));
                }
            }
        }
        #[cfg(feature = "compare")]
        commands.push(compare::schema());
        #[cfg(feature = "shade")]
        commands.push(shot::schema());
    }
    v
}

#[cold]
fn print_help_or_schema(bin: &str, as_json: bool) {
    if as_json {
        let schema = build_schema_json();
        out_println!("{}", serde_json::to_string(&schema).unwrap());
    } else {
        print_help(bin);
    }
}

#[cold]
fn cmd_schema(args: &[String], bin: &str, as_json: bool) {
    for arg in args {
        match arg.as_str() {
            "--json" => {}
            "-h" | "--help" => {
                print_help_or_schema(bin, as_json);
                return;
            }
            other => exit_error(as_json, EXIT_ERROR, &format!("unknown argument '{other}' for schema")),
        }
    }
    let schema = build_schema_json();
    if as_json {
        out_println!("{}", serde_json::to_string(&schema).unwrap());
    } else {
        out_println!("{}", serde_json::to_string_pretty(&schema).unwrap());
    }
}

#[cold]
fn cmd_version(args: &[String], bin: &str, as_json: bool) {
    for arg in args {
        match arg.as_str() {
            "--json" => {}
            "-h" | "--help" => {
                print_help_or_schema(bin, as_json);
                return;
            }
            other => exit_error(as_json, EXIT_ERROR, &format!("unknown argument '{other}' for version")),
        }
    }
    if as_json {
        let mut out = Map::new();
        map_bool(&mut out, &[("ok", true)]);
        out.insert("exit_code".into(), Value::from(EXIT_OK));
        map_str(&mut out, &[("tool", "mmcad"), ("binary", bin), ("version", VERSION), ("license", "MIT")]);
        out_println!("{}", Value::Object(out));
    } else {
        out_println!("{bin} {VERSION}");
    }
}

#[cold]
fn cmd_spec(args: &[String], bin: &str, as_json: bool) {
    let mut dialect = Dialect::Pipe;
    let mut gbnf = false;
    let mut topic: Option<String> = None;
    let mut explicit_topic_flag = false;
    let mut i = 0usize;
    while i < args.len() {
        let raw = &args[i];
        let (flag, inline) = split_long_flag(raw);
        match flag {
            "--dialect" | "-d" => {
                let val = take_val(args, &mut i, inline, flag, "value (pipe|compact)", as_json);
                dialect = Dialect::parse_name(&val)
                    .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
            }
            "--topic" | "-t" => {
                let val = take_val(args, &mut i, inline, flag, "topic name", as_json);
                topic = Some(val);
                explicit_topic_flag = true;
            }
            "--gbnf" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--gbnf does not take a value");
                }
                gbnf = true;
                i += 1;
            }
            "--json" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--json does not take a value");
                }
                i += 1;
            }
            "-h" | "--help" => {
                print_help_or_schema(bin, as_json);
                return;
            }
            other if other.starts_with('-') => {
                exit_error(as_json, EXIT_ERROR, &format!("unknown flag '{other}' for spec"));
            }
            pos => {
                if topic.is_some() {
                    exit_error(as_json, EXIT_ERROR, &format!("unexpected argument '{pos}' for spec"));
                }
                topic = Some(pos.to_string());
                i += 1;
            }
        }
    }

    let (format_name, content): (&str, &str) = if let Some(ref t) = topic {
        if !explicit_topic_flag {
            if let Some(sym) = mmcad_lang::spec_symbol(t) {
                ("text", sym)
            } else {
                match spec_topic(t) {
                    Ok(s) => ("text", s),
                    Err(e) => exit_error(as_json, EXIT_ERROR, &e),
                }
            }
        } else {
            match spec_topic(t) {
                Ok(s) => ("text", s),
                Err(e) => exit_error(as_json, EXIT_ERROR, &e),
            }
        }
    } else if gbnf {
        ("gbnf", SPEC_PIPE_GBNF)
    } else {
        (
            "text",
            match dialect {
                Dialect::Pipe => SPEC_PIPE,
                Dialect::Compact => SPEC_COMPACT,
            },
        )
    };

    if as_json {
        let dialect_str = match dialect {
            Dialect::Pipe => "pipe",
            Dialect::Compact => "compact",
        };
        let mut out = Map::new();
        map_bool(&mut out, &[("ok", true)]);
        out.insert("exit_code".into(), Value::from(EXIT_OK));
        map_str(&mut out, &[("tool", "mmcad"), ("version", VERSION), ("dialect", dialect_str), ("format", format_name), ("spec", content)]);
        out.insert("topic".into(), topic.map(Value::String).unwrap_or(Value::Null));
        out.insert(
            "topics".into(),
            Value::Array(
                {
                    #[cfg(not(feature = "mmcad-model"))]
                    let topics: &[&str] = &["hardsurface", "nature", "deform", "curves", "uv", "remesh", "scene", "print"];
                    #[cfg(feature = "mmcad-model")]
                    let topics: &[&str] = &["hardsurface", "nature", "deform", "curves", "uv", "remesh", "scene", "print", "model"];
                    topics
                }
                    .iter()
                    .map(|&s| Value::String(s.into()))
                    .collect(),
            ),
        );
        out_println!("{}", Value::Object(out));
    } else {
        out_println!("{content}");
    }
}

#[cold]
pub(crate) fn export_with_blend_bridge(
    scene: &Scene,
    out: &Path,
    export_scene: bool,
    quantize: bool,
) -> Result<(), String> {
    let ext = out
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    if ext == "blend" {
        let tmp_glb = out.with_extension("tmp_mmcad.glb");
        if export_scene {
            let (bytes, _) = scene
                .export_scene_glb_with_opts(true, scene.unit, quantize)
                .map_err(|e| e.to_string())?;
            std::fs::write(&tmp_glb, bytes).map_err(|e| e.to_string())?;
        } else {
            scene
                .export_with_opts(&tmp_glb, None, scene.unit, quantize)
                .map_err(|e| e.to_string())?;
        }
        let blender = std::env::var("BLENDER_BIN")
            .unwrap_or_else(|_| "/Applications/Blender.app/Contents/MacOS/Blender".into());
        let py = format!(
            "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); \
             bpy.ops.import_scene.gltf(filepath={:?}); \
             bpy.ops.wm.save_as_mainfile(filepath={:?})",
            tmp_glb.to_string_lossy(),
            out.to_string_lossy()
        );
        let status = Command::new(&blender)
            .args(["--background", "--factory-startup", "--python-expr", &py])
            .output()
            .map_err(|e| format!("failed to invoke blender bridge ({blender}): {e}"))?;
        let _ = std::fs::remove_file(&tmp_glb);
        if !status.status.success() {
            return Err(format!(
                "blender .blend bridge failed: {}",
                String::from_utf8_lossy(&status.stderr)
            ));
        }
        Ok(())
    } else if export_scene {
        if ext == "glb" {
            let (bytes, _) = scene
                .export_scene_glb_with_opts(true, scene.unit, quantize)
                .map_err(|e| e.to_string())?;
            std::fs::write(out, bytes).map_err(|e| e.to_string())
        } else {
            let merged = scene.all_parts_merged().map_err(|e| e.to_string())?;
            mmcad_core::export::export_mesh_with_unit(&merged, out, scene.unit)
        }
    } else {
        scene
            .export_with_opts(out, None, scene.unit, quantize)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
}

#[cold]
fn load_script(expr: Option<String>, in_file: Option<String>, as_json: bool) -> String {
    if expr.is_some() && in_file.is_some() {
        exit_error(
            as_json,
            EXIT_ERROR,
            "cannot combine -e/--expr with a script file or '-'",
        );
    }
    if let Some(code) = expr {
        if code.len() > MAX_SCRIPT_BYTES {
            exit_error(
                as_json,
                EXIT_ERROR,
                &format!("script exceeds max size ({MAX_SCRIPT_BYTES} bytes)"),
            );
        }
        return code;
    }
    let bytes = match in_file.as_deref() {
        None | Some("-") => {
            read_reader_bounded(io::stdin().lock(), MAX_SCRIPT_BYTES, "stdin script")
                .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e))
        }
        Some(path) => {
            if path.trim().is_empty() {
                exit_error(as_json, EXIT_ERROR, "script file path must not be empty");
            }
            read_file_bounded(Path::new(path), MAX_SCRIPT_BYTES, "script file")
                .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &format!("cannot read '{path}': {e}")))
        }
    };
    String::from_utf8(bytes)
        .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &format!("script invalid UTF-8: {e}")))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScriptMode {
    Eval,
    Check,
    Render,
    Draw,
}

impl ScriptMode {
    fn name(self) -> &'static str {
        match self {
            Self::Eval => "eval",
            Self::Check => "check",
            Self::Render => "render",
            Self::Draw => "draw",
        }
    }
}

#[cold]
fn cmd_script(mode: ScriptMode, args: &[String], bin: &str, as_json: bool) {
    let mut dialect = Dialect::Pipe;
    let mut strict = true;
    let mut no_fs = false;
    let mut allow_import_dir: Option<PathBuf> = None;
    let mut export_scene = false;
    let mut quantize = false;
    let mut cli_unit: Option<LengthUnit> = None;
    let mut print_check = mode == ScriptMode::Check;
    let mut intent = VerifyIntent::Manufacture;
    let mut intent_explicit = false;
    let mut max_tris: Option<usize> = None;
    let mut save_baseline: Option<PathBuf> = None;
    let mut baseline_path: Option<PathBuf> = None;
    let mut min_wall_mm: f64 = 0.8;
    let mut max_overhang_deg: f64 = 45.0;
    let mut bed_mm: Option<[f64; 3]> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut render_path: Option<PathBuf> = None;
    let mut draw_path: Option<PathBuf> = None;
    let mut render_size: usize = 512;
    let mut render_view = RenderView::Quad;
    let mut render_zoom: f64 = 1.0;
    let mut render_focus: Option<Vec3> = None;
    let mut expr: Option<String> = None;
    let mut in_file: Option<String> = None;
    let mut variants: Vec<String> = Vec::new();
    let mut batch_path: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let raw = &args[i];
        if raw == "-" {
            if in_file.is_some() {
                exit_error(as_json, EXIT_ERROR, "unexpected duplicate input '-'");
            }
            in_file = Some("-".to_string());
            i += 1;
            continue;
        }
        let (flag, inline) = split_long_flag(raw);
        match flag {
            "-e" | "--expr" => {
                if expr.is_some() {
                    exit_error(as_json, EXIT_ERROR, "duplicate -e/--expr flag");
                }
                expr = Some(take_val(args, &mut i, inline, flag, "script expression", as_json));
            }
            "--dialect" | "-d" => {
                let val = take_val(args, &mut i, inline, flag, "value (pipe|compact)", as_json);
                dialect = Dialect::parse_name(&val)
                    .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
            }
            "--unit" | "-u" => {
                let val = take_val(args, &mut i, inline, flag, "value (mm|cm|m|in)", as_json);
                cli_unit = Some(
                    LengthUnit::parse(&val).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e)),
                );
            }
            "--strict" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--strict does not take a value");
                }
                strict = true;
                i += 1;
            }
            "--no-strict" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--no-strict does not take a value");
                }
                strict = false;
                i += 1;
            }
            "--no-fs" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--no-fs does not take a value");
                }
                no_fs = true;
                i += 1;
            }
            "--allow-import-dir" => {
                if allow_import_dir.is_some() {
                    exit_error(as_json, EXIT_ERROR, "duplicate --allow-import-dir flag");
                }
                let val = take_val(args, &mut i, inline, flag, "existing directory path", as_json);
                let canon = mmcad_core::sandbox::canonicalize_existing_dir(&val, "--allow-import-dir")
                    .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
                allow_import_dir = Some(canon);
            }
            "--json" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--json does not take a value");
                }
                i += 1;
            }
            "--print-check" if matches!(mode, ScriptMode::Eval | ScriptMode::Check) => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--print-check does not take a value");
                }
                print_check = true;
                i += 1;
            }
            "--no-print-check" if matches!(mode, ScriptMode::Eval | ScriptMode::Check) => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--no-print-check does not take a value");
                }
                print_check = false;
                i += 1;
            }
            "--intent" if matches!(mode, ScriptMode::Eval | ScriptMode::Check) => {
                let val = take_val(args, &mut i, inline, flag, "manufacture|asset|scene", as_json);
                intent = VerifyIntent::parse(&val)
                    .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
                intent_explicit = true;
            }
            "--max-tris" if matches!(mode, ScriptMode::Eval | ScriptMode::Check) => {
                let val = take_val(args, &mut i, inline, flag, "positive integer", as_json);
                max_tris = Some(parse_max_tris(&val, as_json));
            }
            "--save-baseline" if matches!(mode, ScriptMode::Eval | ScriptMode::Check) => {
                let val = take_val(args, &mut i, inline, flag, "baseline JSON path", as_json);
                save_baseline = Some(PathBuf::from(val));
            }
            "--baseline" if matches!(mode, ScriptMode::Eval | ScriptMode::Check) => {
                let val = take_val(args, &mut i, inline, flag, "baseline JSON path", as_json);
                baseline_path = Some(PathBuf::from(val));
            }
            "--min-wall" if matches!(mode, ScriptMode::Eval | ScriptMode::Check) => {
                let val = take_val(args, &mut i, inline, flag, "thickness in mm", as_json);
                min_wall_mm = parse_min_wall(&val, as_json);
            }
            "--max-overhang" if matches!(mode, ScriptMode::Eval | ScriptMode::Check) => {
                let val = take_val(args, &mut i, inline, flag, "angle in degrees (0..90)", as_json);
                max_overhang_deg = parse_max_overhang(&val, as_json);
            }
            "--bed" if matches!(mode, ScriptMode::Eval | ScriptMode::Check) => {
                let val = take_val(args, &mut i, inline, flag, "WxDxH in mm", as_json);
                bed_mm = Some(
                    parse_bed_mm(&val).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e)),
                );
            }
            "--scene" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--scene does not take a value");
                }
                export_scene = true;
                i += 1;
            }
            "--quantize" if mode == ScriptMode::Eval => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--quantize does not take a value");
                }
                quantize = true;
                i += 1;
            }
            "--variant" if mode == ScriptMode::Eval => {
                let val = take_val(args, &mut i, inline, flag, "key=value;... override spec", as_json);
                variants.push(val);
            }
            "--batch" if mode == ScriptMode::Eval => {
                if batch_path.is_some() {
                    batch::exit_batch_error(EXIT_ERROR, "duplicate --batch flag");
                }
                let val = take_val(args, &mut i, inline, flag, "manifest path or '-'", true);
                if val.trim().is_empty() {
                    batch::exit_batch_error(EXIT_ERROR, "--batch path must not be empty");
                }
                batch_path = Some(val);
            }
            "--out-dir" if mode == ScriptMode::Eval => {
                let val = take_val(args, &mut i, inline, flag, "output directory path", as_json);
                if val.trim().is_empty() {
                    exit_error(as_json, EXIT_ERROR, "--out-dir path must not be empty");
                }
                out_dir = Some(PathBuf::from(val));
            }
            "--out" | "-o" if mode != ScriptMode::Check => {
                let val = take_val(args, &mut i, inline, flag, "output path", as_json);
                if val.trim().is_empty() {
                    exit_error(as_json, EXIT_ERROR, "--out path must not be empty");
                }
                match mode {
                    ScriptMode::Render => render_path = Some(PathBuf::from(val)),
                    ScriptMode::Draw => draw_path = Some(PathBuf::from(val)),
                    ScriptMode::Eval => out_path = Some(PathBuf::from(val)),
                    ScriptMode::Check => unreachable!(),
                }
            }
            "--render" if mode == ScriptMode::Eval => {
                let val = take_val(args, &mut i, inline, flag, "PNG path", as_json);
                if val.trim().is_empty() {
                    exit_error(as_json, EXIT_ERROR, "--render path must not be empty");
                }
                render_path = Some(PathBuf::from(val));
            }
            "--draw" if mode == ScriptMode::Eval => {
                let val = take_val(args, &mut i, inline, flag, "SVG path", as_json);
                if val.trim().is_empty() {
                    exit_error(as_json, EXIT_ERROR, "--draw path must not be empty");
                }
                draw_path = Some(PathBuf::from(val));
            }
            "--size" if matches!(mode, ScriptMode::Eval | ScriptMode::Render) => {
                let val = take_val(args, &mut i, inline, flag, "pixel integer", as_json);
                render_size = parse_render_size(&val, as_json);
            }
            "--view" if matches!(mode, ScriptMode::Eval | ScriptMode::Render) => {
                let val = take_val(args, &mut i, inline, flag, "view name", as_json);
                render_view = RenderView::parse(&val)
                    .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
            }
            "--zoom" if matches!(mode, ScriptMode::Eval | ScriptMode::Render) => {
                let val = take_val(args, &mut i, inline, flag, "zoom factor", as_json);
                let z: f64 = val.parse().unwrap_or_else(|_| {
                    exit_error(as_json, EXIT_ERROR, &format!("invalid --zoom '{val}'"))
                });
                if !z.is_finite() || z <= 0.0 {
                    exit_error(as_json, EXIT_ERROR, &format!("--zoom must be positive finite (got '{val}')"));
                }
                render_zoom = z;
            }
            "--focus" if matches!(mode, ScriptMode::Eval | ScriptMode::Render) => {
                let val = take_val(args, &mut i, inline, flag, "x,y,z point", as_json);
                render_focus = Some(parse_focus_vec3(&val, as_json));
            }
            "-h" | "--help" => {
                print_help_or_schema(bin, as_json);
                return;
            }
            other if other.starts_with('-') => {
                exit_error(
                    as_json,
                    EXIT_ERROR,
                    &format!("unknown or unsupported flag '{other}' for {}", mode.name()),
                );
            }
            path => {
                if in_file.is_some() {
                    exit_error(
                        as_json,
                        EXIT_ERROR,
                        &format!("unexpected extra argument '{path}'"),
                    );
                }
                in_file = Some(path.to_string());
                i += 1;
            }
        }
    }

    if mode == ScriptMode::Render && render_path.is_none() {
        exit_error(as_json, EXIT_ERROR, "render requires --out <preview.png>");
    }
    if mode == ScriptMode::Draw && draw_path.is_none() {
        exit_error(as_json, EXIT_ERROR, "draw requires --out <blueprint.svg>");
    }
    if let Some(ref bp) = batch_path {
        if expr.is_some()
            || in_file.is_some()
            || !variants.is_empty()
            || out_path.is_some()
            || render_path.is_some()
            || draw_path.is_some()
            || save_baseline.is_some()
            || baseline_path.is_some()
        {
            batch::exit_batch_error(
                EXIT_ERROR,
                "--batch cannot be combined with -e, input file, --variant, --out, --render, --draw, or baseline flags",
            );
        }
        batch::run_batch(
            bp,
            batch::BatchDefaults {
                dialect,
                strict,
                no_fs,
                allow_import_dir,
                cli_unit,
                export_scene,
                quantize,
                print_check,
                intent,
                max_tris,
                min_wall_mm,
                max_overhang_deg,
                bed_mm,
                out_dir,
                render_size,
                render_view,
            },
        );
        return;
    }

    let src = load_script(expr, in_file.clone(), as_json);
    if variants.is_empty() {
        let out_paths: Vec<PathBuf> = [
            out_path.as_ref(),
            render_path.as_ref(),
            draw_path.as_ref(),
            save_baseline.as_ref(),
        ]
        .into_iter()
        .flatten()
        .cloned()
        .collect();
        if let Err(e) = check_output_path_collisions(&out_paths) {
            exit_error(as_json, EXIT_ERROR, &e);
        }
    }
    if !variants.is_empty() {
        run_variant_sweep(
            &src,
            in_file.as_deref(),
            &variants,
            dialect,
            strict,
            no_fs,
            allow_import_dir.as_deref(),
            cli_unit,
            export_scene,
            quantize,
            out_dir.as_deref(),
            out_path.as_deref(),
            print_check,
            intent,
            max_tris,
            min_wall_mm,
            max_overhang_deg,
            bed_mm,
            as_json,
        );
        return;
    }
    let mut scene = Scene::new();
    scene.strict_manifold = strict && intent == VerifyIntent::Manufacture;
    scene.defer_trap_errors = true;
    scene.unit = cli_unit.unwrap_or(LengthUnit::Mm);
    if no_fs {
        scene.allow_fs_import = false;
        scene.fs_disabled_reason = Some("--no-fs");
    } else if let Some(ref root) = allow_import_dir {
        scene.fs_import_root = Some(root.clone());
    }

    let mut obs = match eval_script(&mut scene, dialect, &src) {
        Ok(o) => o,
        Err(e) => {
            if is_invariant_error(&e) || is_assertion_error(&e) {
                exit_invariant_error(as_json, &e);
            }
            exit_error(as_json, EXIT_ERROR, &e);
        }
    };

    if let Some(u) = cli_unit {
        if obs.unit != u {
            let old_tok = format!("unit={}", obs.unit);
            let new_tok = format!("unit={u}");
            if let Some(p) = obs.text.as_bytes().windows(old_tok.len()).position(|w| w == old_tok.as_bytes()) {
                obs.text.replace_range(p..p + old_tok.len(), &new_tok);
            }
            scene.unit = u;
            obs.unit = u;
        }
    }

    let traps = scene.take_authoring_traps();
    let no_parts = scene.part_names().is_empty();
    let out_is_png_or_svg = out_path.as_ref().is_some_and(|p| {
        p.extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("png") || e.eq_ignore_ascii_case("svg"))
    });
    let empty_parts = if matches!(mode, ScriptMode::Render | ScriptMode::Draw) {
        no_parts
    } else {
        no_parts
            && !(mode == ScriptMode::Eval
                && export_scene
                && !scene.scene_sockets.is_empty()
                && render_path.is_none()
                && draw_path.is_none()
                && !out_is_png_or_svg)
    };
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

    if matches!(mode, ScriptMode::Render | ScriptMode::Draw) {
        if (strict && (!traps.is_empty() || !obs.ok)) || empty_parts {
            let summary = if !violations.is_empty() {
                join_issue_msgs(&violations)
            } else {
                "strict evaluation failed".into()
            };
            if as_json {
                let mut m = Map::new();
                map_bool(&mut m, &[("ok", false)]);
                m.insert("exit_code".into(), Value::from(EXIT_GATE_FAIL));
                map_str(&mut m, &[("command", mode.name()), ("error", &summary)]);
                m.insert("violations".into(), serde_json::to_value(&violations).unwrap_or(Value::Null));
                out_println!("{}", Value::Object(m));
            } else {
                for v in &violations {
                    eprintln!("ERR [{}]: {}", v.code, v.message);
                }
                if violations.is_empty() {
                    eprintln!("ERR: {summary}");
                }
            }
            process::exit(EXIT_GATE_FAIL);
        }
    }

    let render_opts = RenderOpts {
        view: render_view,
        zoom: render_zoom,
        focus: render_focus,
    };
    if let Some(ref out) = out_path {
        let ext = out
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if ext == "png" {
            let res = if export_scene {
                scene.render_scene_preview_with_opts(out, render_size, render_opts)
            } else {
                scene.render_preview_with_opts(out, None, render_size, render_opts)
            };
            if let Err(e) = res {
                exit_error(as_json, EXIT_ERROR, &format!("render failed: {e}"));
            }
        } else if ext == "svg" {
            let res = if export_scene {
                scene.export_scene_blueprint_svg(out)
            } else {
                scene.export_blueprint_svg(out, None)
            };
            if let Err(e) = res {
                exit_error(as_json, EXIT_ERROR, &format!("draw failed: {e}"));
            }
        } else if let Err(e) = export_with_blend_bridge(&scene, out, export_scene, quantize) {
            exit_error(as_json, EXIT_ERROR, &format!("export failed: {e}"));
        }
    }
    if let Some(ref png) = render_path {
        let res = if export_scene {
            scene.render_scene_preview_with_opts(png, render_size, render_opts)
        } else {
            scene.render_preview_with_opts(png, None, render_size, render_opts)
        };
        if let Err(e) = res {
            exit_error(as_json, EXIT_ERROR, &format!("render failed: {e}"));
        }
    }
    if let Some(ref svg) = draw_path {
        let res = if export_scene {
            scene.export_scene_blueprint_svg(svg)
        } else {
            scene.export_blueprint_svg(svg, None)
        };
        if let Err(e) = res {
            exit_error(as_json, EXIT_ERROR, &format!("draw failed: {e}"));
        }
    }

    if matches!(mode, ScriptMode::Render | ScriptMode::Draw) {
        let out_file = render_path.as_ref().or(draw_path.as_ref()).unwrap();
        let bytes = std::fs::metadata(out_file).map(|m| m.len()).unwrap_or(0);
        if as_json {
            let mut m = Map::new();
            map_bool(&mut m, &[("ok", true)]);
            m.insert("exit_code".into(), Value::from(EXIT_OK));
            map_str(&mut m, &[("command", mode.name()), ("unit", obs.unit.as_str())]);
            m.insert("out".into(), Value::String(out_file.to_string_lossy().into_owned()));
            m.insert("bytes".into(), Value::from(bytes));
            m.insert("elapsed_ms".into(), Value::from(obs.elapsed_ms));
            m.insert("parts".into(), serde_json::to_value(&obs.parts).unwrap_or(Value::Null));
            m.insert("warnings".into(), serde_json::to_value(&obs.warnings).unwrap_or(Value::Null));
            if mode == ScriptMode::Render {
                m.insert("size".into(), Value::from(render_size as u64));
                m.insert("view".into(), Value::String(render_view.as_str().into()));
            }
            out_println!("{}", Value::Object(m));
        } else {
            out_println!("{}", obs.text);
        }
        return;
    }

    let run_verify = mode == ScriptMode::Check
        || print_check
        || intent_explicit
        || max_tris.is_some()
        || save_baseline.is_some()
        || baseline_path.is_some();

    if run_verify {
        run_script_verification(
            mode,
            &scene,
            &obs,
            strict,
            export_scene,
            print_check,
            intent,
            max_tris,
            save_baseline.as_deref(),
            baseline_path.as_deref(),
            min_wall_mm,
            max_overhang_deg,
            bed_mm,
            as_json,
            violations,
            &traps,
            empty_parts,
        );
        return;
    }

    let trap_fail = strict && (!violations.is_empty() || !obs.ok);
    let exit_code = if trap_fail { EXIT_GATE_FAIL } else { EXIT_OK };
    if as_json {
        let mut val = serde_json::to_value(&obs).unwrap();
        if let Some(obj) = val.as_object_mut() {
            obj.insert("ok".into(), json!(!trap_fail));
            obj.insert("exit_code".into(), json!(exit_code));
            if trap_fail {
                let summary = join_issue_msgs(&violations);
                obj.insert("error".into(), json!(summary));
                obj.insert("violations".into(), serde_json::to_value(&violations).unwrap());
            }
        }
        out_println!("{}", serde_json::to_string(&val).unwrap());
    } else {
        out_println!("{}", obs.text);
        if trap_fail {
            for v in &violations {
                eprintln!("ERR [{}]: {}", v.code, v.message);
            }
        }
    }
    if exit_code != EXIT_OK {
        process::exit(exit_code);
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_variant_sweep(
    src: &str,
    in_file: Option<&str>,
    raw_variants: &[String],
    dialect: Dialect,
    strict: bool,
    no_fs: bool,
    allow_import_dir: Option<&Path>,
    unit: Option<LengthUnit>,
    export_scene: bool,
    quantize: bool,
    out_dir: Option<&Path>,
    out_path: Option<&Path>,
    print_check: bool,
    intent: VerifyIntent,
    max_tris: Option<usize>,
    min_wall_mm: f64,
    max_overhang_deg: f64,
    bed_mm: Option<[f64; 3]>,
    as_json: bool,
) {
    if dialect != Dialect::Pipe {
        exit_error(as_json, EXIT_ERROR, "--variant is only supported for the 'pipe' dialect");
    }
    if out_dir.is_none() && raw_variants.len() > 1 && out_path.is_some() {
        exit_error(
            as_json,
            EXIT_ERROR,
            "multiple --variant flags require --out-dir <dir> instead of single --out <file>",
        );
    }
    let mut parsed = Vec::with_capacity(raw_variants.len());
    for rv in raw_variants {
        match mmcad_lang::parse_variant_spec(rv) {
            Ok(v) => parsed.push(v),
            Err(e) => exit_error(as_json, EXIT_ERROR, &e),
        }
    }
    let stem = in_file
        .filter(|&p| p != "-")
        .and_then(|p| Path::new(p).file_stem().and_then(|s| s.to_str()))
        .filter(|s| !s.is_empty())
        .unwrap_or("part");
    let ext = out_path
        .and_then(|p| p.extension().and_then(|s| s.to_str()))
        .filter(|s| !s.is_empty())
        .unwrap_or("glb");
    if let Some(dir) = out_dir {
        let planned: Vec<PathBuf> = parsed
            .iter()
            .map(|v| dir.join(format!("{stem}__{}.{ext}", v.slug)))
            .collect();
        if let Err(e) = check_output_path_collisions(&planned) {
            exit_error(as_json, EXIT_ERROR, &e);
        }
        if let Err(e) = std::fs::create_dir_all(dir) {
            exit_error(
                as_json,
                EXIT_ERROR,
                &format!("cannot create --out-dir '{}': {e}", dir.display()),
            );
        }
    }

    let t_all = Instant::now();
    let mut rows: Vec<Value> = Vec::with_capacity(parsed.len());
    let mut text_lines: Vec<String> = Vec::new();
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut overall_code = EXIT_OK;
    let mut report_unit = unit.unwrap_or(LengthUnit::Mm);

    for v in &parsed {
        let mut scene = Scene::new();
        scene.strict_manifold = strict && intent == VerifyIntent::Manufacture;
        scene.defer_trap_errors = true;
        scene.unit = unit.unwrap_or(LengthUnit::Mm);
        if no_fs {
            scene.allow_fs_import = false;
            scene.fs_disabled_reason = Some("--no-fs");
        } else if let Some(root) = allow_import_dir {
            scene.fs_import_root = Some(root.to_path_buf());
        }

        let mut row = Map::new();
        row.insert("variant".into(), Value::String(v.raw.clone()));

        let mut obs = match mmcad_lang::eval_script_with_variant(&mut scene, dialect, src, v) {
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
                map_bool(&mut row, &[("ok", false)]);
                row.insert("exit_code".into(), Value::from(code));
                if let Some(pt) = parse_open_at_from_msg(&e) {
                    row.insert("open_at".into(), json_f64_3(pt));
                }
                if let Some(pt) = parse_at_coords_from_msg(&e) {
                    row.insert("at".into(), json_f64_3(pt));
                }
                if is_assertion_error(&e) {
                    row.insert("code".into(), Value::String("assertion_failed".into()));
                }
                row.insert("error".into(), Value::String(e.clone()));
                text_lines.push(format!("- {}: FAIL({}) {e}", v.raw, code));
                rows.push(Value::Object(row));
                continue;
            }
        };
        if let Some(u) = unit {
            scene.unit = u;
            obs.unit = u;
        }
        report_unit = scene.unit;

        let traps = scene.take_authoring_traps();
        let active_parts = scene.active_assembly_parts();
        let empty_parts = scene.part_names().is_empty();
        let mut err_msgs: Vec<String> = Vec::new();
        for &(_, ref msg) in &traps {
            err_msgs.push(msg.clone());
        }
        if empty_parts {
            err_msgs.push("0 exported parts".into());
        }
        match intent {
            VerifyIntent::Manufacture => {
                if print_check && !empty_parts {
                    let cfg = PrintCheckConfig {
                        unit: scene.unit,
                        min_wall_mm,
                        max_overhang_deg,
                        bed_mm,
                    };
                    if let Ok(dfm) = scene.check_scene_printability(export_scene, None, &cfg) {
                        if !dfm.pass {
                            err_msgs.push(join_issue_msgs(&dfm.errors));
                        }
                    }
                }
                if let Some(limit) = max_tris {
                    let t: usize = active_parts.iter().map(|&(_, m)| MeshInvariants::compute(m).tris).sum();
                    if t > limit {
                        err_msgs.push(format!("tris {t} > max_tris {limit}"));
                    }
                }
                if strict && !obs.ok {
                    err_msgs.push("strict invariant failed".into());
                }
            }
            VerifyIntent::Asset => {
                let r = verify_asset_parts(&active_parts, &scene.scene_intents, scene.unit, max_tris);
                if !r.pass {
                    err_msgs.push(join_issue_msgs(&r.errors));
                }
            }
            VerifyIntent::Scene => {
                let r = verify_scene_parts(&active_parts, &scene.scene_intents, scene.unit, max_tris);
                if !r.pass {
                    err_msgs.push(join_issue_msgs(&r.errors));
                }
            }
        }

        let v_ok = err_msgs.is_empty();
        let mut v_code = if v_ok { EXIT_OK } else { EXIT_GATE_FAIL };

        let mut out_file_str: Option<String> = None;
        if v_ok {
            let target = if let Some(dir) = out_dir {
                Some(dir.join(format!("{stem}__{}.{ext}", v.slug)))
            } else {
                out_path.map(Path::to_path_buf)
            };
            if let Some(tp) = target {
                if let Err(e) = export_with_blend_bridge(&scene, &tp, export_scene, quantize) {
                    v_code = EXIT_ERROR;
                    err_msgs.push(format!("export failed: {e}"));
                } else {
                    out_file_str = Some(tp.to_string_lossy().into_owned());
                }
            }
        }

        let final_ok = v_code == EXIT_OK;
        if final_ok {
            passed += 1;
        } else {
            failed += 1;
            if v_code == EXIT_ERROR || overall_code == EXIT_OK {
                overall_code = v_code;
            }
        }

        map_bool(&mut row, &[("ok", final_ok)]);
        row.insert("exit_code".into(), Value::from(v_code));
        if let Some(last_name) = scene.last_part_name() {
            if let Some(inv) = obs.parts.get(last_name) {
                row.insert("v".into(), Value::from(inv.verts as u64));
                row.insert("f".into(), Value::from(inv.faces as u64));
                row.insert("wt".into(), Value::from(inv.watertight));
                row.insert("nm".into(), Value::from(inv.non_manifold_edges as u64));
                row.insert("b".into(), Value::from(inv.boundary_edges as u64));
                row.insert("g".into(), Value::from(inv.genus));
                row.insert("vol".into(), Value::from(mmcad_core::det_math::canon_f64((inv.volume * 1000.0).round() / 1000.0)));
                row.insert("size".into(), json_f64_3([
                    (inv.size[0] * 1000.0).round() / 1000.0,
                    (inv.size[1] * 1000.0).round() / 1000.0,
                    (inv.size[2] * 1000.0).round() / 1000.0,
                ]));
                if let Some(pt) = inv.open_at {
                    row.insert("open_at".into(), json_f64_3(pt));
                }
                let out_tail = out_file_str.as_deref().map(|p| format!(" out={p}")).unwrap_or_default();
                let open_tail = inv.open_at.map(|p| format!(" open_at=[{:.3},{:.3},{:.3}]", p[0], p[1], p[2])).unwrap_or_default();
                let status = if final_ok { "OK" } else { "FAIL" };
                text_lines.push(format!(
                    "- {}: {status} part={last_name} V={} F={} WT={} NM={} B={} g={} vol={:.3} size=[{:.2},{:.2},{:.2}]{open_tail}{out_tail}",
                    v.raw,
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
        }
        if let Some(ref p) = out_file_str {
            row.insert("out".into(), Value::String(p.clone()));
        }
        if !err_msgs.is_empty() {
            row.insert("error".into(), Value::String(err_msgs.join("; ")));
            if scene.last_part_name().is_none() {
                text_lines.push(format!("- {}: FAIL({v_code}) {}", v.raw, err_msgs.join("; ")));
            }
        }
        rows.push(Value::Object(row));
    }

    let elapsed_ms = t_all.elapsed().as_secs_f64() * 1000.0;
    if as_json {
        let mut out = Map::new();
        map_bool(&mut out, &[("ok", overall_code == EXIT_OK)]);
        out.insert("exit_code".into(), Value::from(overall_code));
        map_str(&mut out, &[("unit", report_unit.as_str())]);
        map_u64(&mut out, &[("total", parsed.len()), ("passed", passed), ("failed", failed)]);
        out.insert("elapsed_ms".into(), Value::from((elapsed_ms * 100.0).round() / 100.0));
        out.insert("variants".into(), Value::Array(rows));
        out_println!("{}", Value::Object(out));
    } else {
        out_println!(
            "VARIANTS [{elapsed_ms:.2}ms] total={} passed={passed} failed={failed} unit={report_unit}",
            parsed.len()
        );
        for line in text_lines {
            out_println!("{line}");
        }
    }
    if overall_code != EXIT_OK {
        process::exit(overall_code);
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_script_verification(
    mode: ScriptMode,
    scene: &Scene,
    obs: &mmcad_core::Observation,
    strict: bool,
    export_scene: bool,
    print_check: bool,
    intent: VerifyIntent,
    max_tris: Option<usize>,
    save_baseline: Option<&Path>,
    baseline_path: Option<&Path>,
    min_wall_mm: f64,
    max_overhang_deg: f64,
    bed_mm: Option<[f64; 3]>,
    as_json: bool,
    mut violations: Vec<DfmIssue>,
    traps: &[(&'static str, String)],
    empty_parts: bool,
) {
    let active_parts = scene.active_assembly_parts();
    let mut dfm_report: Option<PrintCheckReport> = None;
    let mut verify_rep: Option<VerifyReport> = None;
    let mut extra_errors: Vec<DfmIssue> = Vec::new();

    match intent {
        VerifyIntent::Manufacture => {
            if print_check && !empty_parts {
                let cfg = PrintCheckConfig {
                    unit: scene.unit,
                    min_wall_mm,
                    max_overhang_deg,
                    bed_mm,
                };
                dfm_report = Some(
                    scene
                        .check_scene_printability(export_scene, None, &cfg)
                        .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e.to_string())),
                );
            }
            if let Some(limit) = max_tris {
                let t: usize = active_parts.iter().map(|&(_, m)| MeshInvariants::compute(m).tris).sum();
                if t > limit {
                    let issue = DfmIssue {
                        severity: "error".into(),
                        code: "max_tris_exceeded".into(),
                        message: format!("triangle count {t} exceeds --max-tris budget {limit}"),
                    };
                    extra_errors.push(issue.clone());
                    violations.push(issue);
                }
            }
        }
        VerifyIntent::Asset => {
            let r = verify_asset_parts(&active_parts, &scene.scene_intents, scene.unit, max_tris);
            violations.extend(r.errors.clone());
            verify_rep = Some(r);
        }
        VerifyIntent::Scene => {
            let r = verify_scene_parts(&active_parts, &scene.scene_intents, scene.unit, max_tris);
            violations.extend(r.errors.clone());
            verify_rep = Some(r);
        }
    }

    if intent == VerifyIntent::Manufacture && strict && !obs.ok {
        let issue = DfmIssue {
            severity: "error".into(),
            code: "invariant_violation".into(),
            message: "strict manifold/watertight invariant check failed".into(),
        };
        extra_errors.push(issue.clone());
        violations.push(issue);
    }
    if let Some(ref dfm) = dfm_report {
        violations.extend(dfm.errors.clone());
    }

    if save_baseline.is_some() || baseline_path.is_some() {
        let base_doc = build_canonical_baseline(
            intent,
            scene.unit,
            &active_parts,
            &scene.scene_intents,
            dfm_report.as_ref(),
            verify_rep.as_ref(),
            traps,
            &extra_errors,
        );
        if let Some(code) = handle_baseline(
            &base_doc,
            save_baseline,
            baseline_path,
            intent,
            as_json,
        ) {
            if code != EXIT_OK {
                process::exit(code);
            }
            return;
        }
    }

    let gate_failed = (intent == VerifyIntent::Manufacture && strict && !obs.ok)
        || dfm_report.as_ref().is_some_and(|d| !d.pass)
        || verify_rep.as_ref().is_some_and(|v| !v.pass)
        || !traps.is_empty()
        || empty_parts
        || !extra_errors.is_empty();
    let exit_code = if gate_failed { EXIT_GATE_FAIL } else { EXIT_OK };

    if as_json {
        let mut obj = if mode == ScriptMode::Check {
            let mut m = Map::new();
            map_bool(&mut m, &[("ok", !gate_failed), ("strict", strict)]);
            m.insert("exit_code".into(), Value::from(exit_code));
            map_str(&mut m, &[("intent", intent.as_str()), ("unit", obs.unit.as_str())]);
            m.insert("elapsed_ms".into(), Value::from(obs.elapsed_ms));
            m.insert("parts".into(), serde_json::to_value(&obs.parts).unwrap_or(Value::Null));
            m.insert("warnings".into(), serde_json::to_value(&obs.warnings).unwrap_or(Value::Null));
            m.insert("violations".into(), serde_json::to_value(&violations).unwrap_or(Value::Null));
            m.insert("dfm".into(), serde_json::to_value(&dfm_report).unwrap_or(Value::Null));
            m
        } else {
            let mut m = serde_json::to_value(obs)
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            map_bool(&mut m, &[("ok", !gate_failed)]);
            m.insert("exit_code".into(), Value::from(exit_code));
            map_str(&mut m, &[("intent", intent.as_str())]);
            if let Some(ref dfm) = dfm_report {
                m.insert("print_check".into(), serde_json::to_value(dfm).unwrap_or(Value::Null));
            }
            m
        };
        if let Some(ref vr) = verify_rep {
            obj.insert("verify".into(), vr.to_json_value());
        }
        if gate_failed {
            let summary = join_issue_msgs(&violations);
            obj.insert("error".into(), Value::from(summary));
            if mode != ScriptMode::Check {
                obj.insert("violations".into(), serde_json::to_value(&violations).unwrap_or(Value::Null));
            }
        }
        out_println!("{}", Value::Object(obj));
    } else {
        out_println!("{}", obs.text);
        if let Some(ref dfm) = dfm_report {
            out_println!("{}", dfm.summary_text());
        }
        if let Some(ref vr) = verify_rep {
            out_println!("{}", vr.summary_text());
        }
        for v in &violations {
            if dfm_report.is_none() && verify_rep.is_none() {
                eprintln!("ERR [{}]: {}", v.code, v.message);
            }
        }
    }

    if exit_code != EXIT_OK {
        process::exit(exit_code);
    }
}

#[cold]
#[inline(never)]
fn cmd_inspect(args: &[String], bin: &str, as_json: bool) {
    let mut file_path: Option<String> = None;
    let mut cli_unit: Option<LengthUnit> = None;
    let mut print_check = false;
    let mut strict = false;
    let mut min_wall_mm: f64 = 0.8;
    let mut max_overhang_deg: f64 = 45.0;
    let mut bed_mm: Option<[f64; 3]> = None;
    let mut yup_override: Option<bool> = None;
    let mut intent = VerifyIntent::Manufacture;
    let mut max_tris: Option<usize> = None;
    let mut save_baseline: Option<PathBuf> = None;
    let mut baseline_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let raw = &args[i];
        let (flag, inline) = split_long_flag(raw);
        match flag {
            "--unit" | "-u" => {
                let val = take_val(args, &mut i, inline, flag, "value (mm|cm|m|in)", as_json);
                cli_unit = Some(
                    LengthUnit::parse(&val).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e)),
                );
            }
            "--print-check" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--print-check does not take a value");
                }
                print_check = true;
                i += 1;
            }
            "--no-print-check" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--no-print-check does not take a value");
                }
                print_check = false;
                i += 1;
            }
            "--strict" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--strict does not take a value");
                }
                strict = true;
                i += 1;
            }
            "--no-strict" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--no-strict does not take a value");
                }
                strict = false;
                i += 1;
            }
            "--min-wall" => {
                let val = take_val(args, &mut i, inline, flag, "thickness in mm", as_json);
                min_wall_mm = parse_min_wall(&val, as_json);
            }
            "--max-overhang" => {
                let val = take_val(args, &mut i, inline, flag, "angle in degrees (0..90)", as_json);
                max_overhang_deg = parse_max_overhang(&val, as_json);
            }
            "--bed" => {
                let val = take_val(args, &mut i, inline, flag, "WxDxH in mm", as_json);
                bed_mm = Some(
                    parse_bed_mm(&val).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e)),
                );
            }
            "--intent" => {
                let val = take_val(args, &mut i, inline, flag, "manufacture|asset|scene", as_json);
                intent = VerifyIntent::parse(&val)
                    .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
            }
            "--max-tris" => {
                let val = take_val(args, &mut i, inline, flag, "positive integer", as_json);
                max_tris = Some(parse_max_tris(&val, as_json));
            }
            "--save-baseline" => {
                let val = take_val(args, &mut i, inline, flag, "baseline JSON path", as_json);
                save_baseline = Some(PathBuf::from(val));
            }
            "--baseline" => {
                let val = take_val(args, &mut i, inline, flag, "baseline JSON path", as_json);
                baseline_path = Some(PathBuf::from(val));
            }
            "--yup" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--yup does not take a value");
                }
                yup_override = Some(true);
                i += 1;
            }
            "--no-yup" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--no-yup does not take a value");
                }
                yup_override = Some(false);
                i += 1;
            }
            "--json" => {
                if inline.is_some() {
                    exit_error(as_json, EXIT_ERROR, "--json does not take a value");
                }
                i += 1;
            }
            "-h" | "--help" => {
                print_help_or_schema(bin, as_json);
                return;
            }
            other if other.starts_with('-') => {
                exit_error(as_json, EXIT_ERROR, &format!("unknown flag '{other}' for inspect"));
            }
            path => {
                if file_path.is_some() {
                    exit_error(
                        as_json,
                        EXIT_ERROR,
                        &format!("unexpected extra argument '{path}' for inspect"),
                    );
                }
                file_path = Some(path.to_string());
                i += 1;
            }
        }
    }

    let Some(path_str) = file_path else {
        exit_error(as_json, EXIT_ERROR, "inspect requires a mesh file path");
    };
    if path_str.trim().is_empty() {
        exit_error(as_json, EXIT_ERROR, "inspect mesh file path must not be empty");
    }
    let path = Path::new(&path_str);
    let format = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let t0 = Instant::now();
    let (mesh, detected_unit) = import_mesh_with_meta(path, yup_override)
        .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));

    let (unit, unit_source) = match (cli_unit, detected_unit, format.as_str()) {
        (Some(u), _, _) => (u, "cli"),
        (None, Some(u), "3mf") => (u, "3mf_metadata"),
        (None, Some(u), "glb") => (u, "gltf_spec"),
        (None, Some(u), _) => (u, "metadata"),
        (None, None, _) => (LengthUnit::Mm, "default"),
    };

    let inv = MeshInvariants::compute(&mesh);
    let solid_shells = count_solid_shells(&mesh);
    let to_mm = unit.to_mm();
    let bbox_min_mm = [
        inv.bbox_min[0] * to_mm,
        inv.bbox_min[1] * to_mm,
        inv.bbox_min[2] * to_mm,
    ];
    let bbox_max_mm = [
        inv.bbox_max[0] * to_mm,
        inv.bbox_max[1] * to_mm,
        inv.bbox_max[2] * to_mm,
    ];
    let size_mm = [
        inv.size[0] * to_mm,
        inv.size[1] * to_mm,
        inv.size[2] * to_mm,
    ];
    let volume_mm3 = inv.volume * to_mm.powi(3);
    let surface_area_mm2 = inv.surface_area * to_mm.powi(2);

    let finite_verts = inv.nan_verts == 0;
    let manifold = inv.non_manifold_edges == 0;
    let consistent_winding = inv.consistent_winding && inv.signed_volume > 0.0;
    let positive_volume = !inv.has_negligible_volume() && inv.signed_volume > 0.0;
    let watertight = inv.watertight && consistent_winding && positive_volume;

    let mut dfm_report: Option<PrintCheckReport> = None;
    let mut verify_rep: Option<VerifyReport> = None;
    let mut violations: Vec<DfmIssue> = Vec::new();
    let mut extra_errors: Vec<DfmIssue> = Vec::new();
    let mut exit_code = EXIT_OK;

    match intent {
        VerifyIntent::Manufacture => {
            if print_check {
                let cfg = PrintCheckConfig {
                    unit,
                    min_wall_mm,
                    max_overhang_deg,
                    bed_mm,
                };
                let dfm = check_printability(&mesh, &cfg);
                if !dfm.pass {
                    violations.extend(dfm.errors.clone());
                    exit_code = EXIT_GATE_FAIL;
                } else if strict && !inv.is_valid_solid() {
                    let issue = DfmIssue {
                        severity: "error".into(),
                        code: "invalid_solid".into(),
                        message: format!(
                            "mesh failed strict solid check (WT={watertight} CW={consistent_winding} NM={} B={} NaN={} vol={:.4e})",
                            inv.non_manifold_edges, inv.boundary_edges, inv.nan_verts, inv.signed_volume
                        ),
                    };
                    extra_errors.push(issue.clone());
                    violations.push(issue);
                    exit_code = EXIT_GATE_FAIL;
                }
                dfm_report = Some(dfm);
            } else if strict {
                if !inv.is_valid_solid() {
                    let issue = DfmIssue {
                        severity: "error".into(),
                        code: "invalid_solid".into(),
                        message: format!(
                            "mesh failed strict solid check (WT={watertight} CW={consistent_winding} NM={} B={} NaN={} vol={:.4e})",
                            inv.non_manifold_edges, inv.boundary_edges, inv.nan_verts, inv.signed_volume
                        ),
                    };
                    extra_errors.push(issue.clone());
                    violations.push(issue);
                    exit_code = EXIT_GATE_FAIL;
                } else {
                    let allow_overlap = mesh
                        .intents
                        .iter()
                        .any(|s| mmcad_core::dfm::intent_allows_interference(s, "mesh", ""));
                    let has_overlap = !allow_overlap
                        && inv.components > 1
                        && mmcad_core::boolean::has_overlapping_components(&mesh);
                    let has_self = mmcad_core::boolean::has_self_intersections(&mesh);
                    if has_overlap {
                        let issue = DfmIssue {
                            severity: "error".into(),
                            code: "overlapping_shells".into(),
                            message: format!(
                                "mesh contains overlapping/self-intersecting shells ({} components)",
                                inv.components
                            ),
                        };
                        extra_errors.push(issue.clone());
                        violations.push(issue);
                        exit_code = EXIT_GATE_FAIL;
                    } else if has_self {
                        let issue = DfmIssue {
                            severity: "error".into(),
                            code: "self_intersection".into(),
                            message: "mesh contains self-intersecting faces".into(),
                        };
                        extra_errors.push(issue.clone());
                        violations.push(issue);
                        exit_code = EXIT_GATE_FAIL;
                    }
                }
            }
            if let Some(limit) = max_tris {
                if inv.tris > limit {
                    let issue = DfmIssue {
                        severity: "error".into(),
                        code: "max_tris_exceeded".into(),
                        message: format!("triangle count {} exceeds --max-tris budget {}", inv.tris, limit),
                    };
                    extra_errors.push(issue.clone());
                    violations.push(issue);
                    exit_code = EXIT_GATE_FAIL;
                }
            }
        }
        VerifyIntent::Asset => {
            let vr = verify_asset_parts(&[("mesh", &mesh)], &[], unit, max_tris);
            if !vr.pass {
                violations.extend(vr.errors.clone());
                exit_code = EXIT_GATE_FAIL;
            }
            verify_rep = Some(vr);
        }
        VerifyIntent::Scene => {
            let vr = verify_scene_parts(&[("mesh", &mesh)], &[], unit, max_tris);
            if !vr.pass {
                violations.extend(vr.errors.clone());
                exit_code = EXIT_GATE_FAIL;
            }
            verify_rep = Some(vr);
        }
    }

    if save_baseline.is_some() || baseline_path.is_some() {
        let base_doc = build_canonical_baseline(
            intent,
            unit,
            &[("mesh", &mesh)],
            &[],
            dfm_report.as_ref(),
            verify_rep.as_ref(),
            &[],
            &extra_errors,
        );
        if let Some(code) = handle_baseline(
            &base_doc,
            save_baseline.as_deref(),
            baseline_path.as_deref(),
            intent,
            as_json,
        ) {
            if code != EXIT_OK {
                process::exit(code);
            }
            return;
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if as_json {
        let mut obj = Map::new();
        map_bool(
            &mut obj,
            &[
                ("ok", exit_code == EXIT_OK),
                ("watertight", watertight),
                ("manifold", manifold),
                ("consistent_winding", consistent_winding),
                ("finite_verts", finite_verts),
                ("positive_volume", positive_volume),
            ],
        );
        obj.insert("exit_code".into(), Value::from(exit_code));
        map_str(
            &mut obj,
            &[
                ("intent", intent.as_str()),
                ("file", path_str.as_str()),
                ("format", format.as_str()),
                ("unit", unit.as_str()),
                ("unit_source", unit_source),
            ],
        );
        map_u64(
            &mut obj,
            &[
                ("verts", inv.verts),
                ("edges", inv.edges),
                ("faces", inv.faces),
                ("tris", inv.tris),
                ("shells", inv.components),
                ("solid_shells", solid_shells),
                ("non_manifold_edges", inv.non_manifold_edges),
                ("boundary_edges", inv.boundary_edges),
                ("degenerate_faces", inv.degenerate_faces),
                ("nan_verts", inv.nan_verts),
            ],
        );
        obj.insert("euler".into(), Value::from(inv.euler));
        obj.insert("genus".into(), Value::from(inv.genus));
        if let Some(pt) = inv.open_at {
            obj.insert("open_at".into(), json_f64_3(pt));
        }
        obj.insert("bbox_min_mm".into(), json_f64_3(bbox_min_mm));
        obj.insert("bbox_max_mm".into(), json_f64_3(bbox_max_mm));
        obj.insert("size_mm".into(), json_f64_3(size_mm));
        obj.insert("volume_mm3".into(), Value::from(volume_mm3));
        obj.insert("surface_area_mm2".into(), Value::from(surface_area_mm2));
        obj.insert("elapsed_ms".into(), Value::from(elapsed_ms));
        obj.insert(
            "violations".into(),
            serde_json::to_value(&violations).unwrap_or(Value::Null),
        );
        if let Some(ref dfm) = dfm_report {
            obj.insert("dfm".into(), serde_json::to_value(dfm).unwrap_or(Value::Null));
        }
        if let Some(ref vr) = verify_rep {
            obj.insert("verify".into(), vr.to_json_value());
        }
        if exit_code != EXIT_OK {
            let summary = join_issue_msgs(&violations);
            obj.insert("error".into(), Value::from(summary));
        }
        out_println!("{}", Value::Object(obj));
    } else {
        let wt = if watertight { "ok" } else { "BAD" };
        let open_tail = inv
            .open_at
            .map(|p| format!(" open_at=[{:.3},{:.3},{:.3}]", p[0], p[1], p[2]))
            .unwrap_or_default();
        out_println!(
            "INSPECT [{elapsed_ms:.2}ms] file={path_str} fmt={format} unit={unit} ({unit_source})\n\
             - mesh: V={} F={} T={} shells={} solid={} WT={wt} NM={} B={} g={} vol={volume_mm3:.2}mm^3 area={surface_area_mm2:.2}mm^2{open_tail}\n\
             - bbox_mm: [{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}] size_mm=[{:.2},{:.2},{:.2}]",
            inv.verts,
            inv.faces,
            inv.tris,
            inv.components,
            solid_shells,
            inv.non_manifold_edges,
            inv.boundary_edges,
            inv.genus,
            bbox_min_mm[0],
            bbox_min_mm[1],
            bbox_min_mm[2],
            bbox_max_mm[0],
            bbox_max_mm[1],
            bbox_max_mm[2],
            size_mm[0],
            size_mm[1],
            size_mm[2],
        );
        if let Some(ref dfm) = dfm_report {
            out_println!("{}", dfm.summary_text());
        }
        if let Some(ref vr) = verify_rep {
            out_println!("{}", vr.summary_text());
        }
    }

    if exit_code != EXIT_OK {
        process::exit(exit_code);
    }
}

#[cold]
pub fn run() {
    let bin = invoked_bin_name();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let as_json = has_json_flag(&args);

    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        if as_json {
            let schema = build_schema_json();
            out_println!("{}", serde_json::to_string(&schema).unwrap());
        } else {
            print_help(bin);
        }
        return;
    }

    match args[0].as_str() {
        "schema" => cmd_schema(&args[1..], bin, as_json),
        "version" | "--version" | "-V" => cmd_version(&args[1..], bin, as_json),
        "spec" => cmd_spec(&args[1..], bin, as_json),
        "eval" => cmd_script(ScriptMode::Eval, &args[1..], bin, as_json),
        "check" | "lint" => cmd_script(ScriptMode::Check, &args[1..], bin, as_json),
        #[cfg(feature = "shade")]
        "render" if shot::wants(&args[1..]) => shot::run(&args[1..], bin, as_json),
        "render" => cmd_script(ScriptMode::Render, &args[1..], bin, as_json),
        "draw" => cmd_script(ScriptMode::Draw, &args[1..], bin, as_json),
        "inspect" => cmd_inspect(&args[1..], bin, as_json),
        #[cfg(feature = "compare")]
        "compare" => compare::run(&args[1..], bin, as_json),
        other => exit_error(
            as_json,
            EXIT_ERROR,
            &format!("unknown subcommand '{other}'. Run `{bin} --help`."),
        ),
    }
}

//! Shared CLI entrypoint for `mmcad` and backward-compatible `forma`.
//!
//! Deterministic exit codes across all commands:
//! - `0`: success / all checks passed
//! - `1`: usage/CLI argument error, file I/O error, parse/evaluation runtime error
//! - `2`: geometry invariant (`--strict`) or 3D-printing DFM gate failure

use forma_core::dfm::count_solid_shells;
use forma_core::import::import_mesh_with_meta;
use forma_core::math::Vec3;
use forma_core::{
    check_printability, parse_bed_mm, DfmIssue, LengthUnit, MeshInvariants, PrintCheckConfig,
    PrintCheckReport, RenderOpts, RenderView, Scene,
};
use forma_lang::{eval_script, spec_topic, Dialect, SPEC_COMPACT, SPEC_PIPE, SPEC_PIPE_GBNF};
use serde_json::{json, Value};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::time::Instant;

const EXIT_OK: i32 = 0;
const EXIT_ERROR: i32 = 1;
const EXIT_GATE_FAIL: i32 = 2;
const VERSION: &str = env!("CARGO_PKG_VERSION");

fn invoked_bin_name() -> &'static str {
    let stem = std::env::args()
        .next()
        .and_then(|p| {
            Path::new(&p)
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
        })
        .unwrap_or_default();
    if stem == "forma" {
        "forma"
    } else {
        "mmcad"
    }
}

fn flag_takes_value(flag: &str) -> bool {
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

fn exit_error(as_json: bool, exit_code: i32, msg: &str) -> ! {
    if as_json {
        println!(
            "{}",
            json!({
                "ok": false,
                "exit_code": exit_code,
                "error": msg,
            })
        );
    } else {
        eprintln!("ERR: {msg}");
    }
    process::exit(exit_code);
}

fn exit_invariant_error(as_json: bool, msg: &str) -> ! {
    if as_json {
        println!(
            "{}",
            json!({
                "ok": false,
                "exit_code": EXIT_GATE_FAIL,
                "error": msg,
                "violations": [{
                    "severity": "error",
                    "code": "invariant_violation",
                    "message": msg,
                }],
            })
        );
    } else {
        eprintln!("ERR: {msg}");
    }
    process::exit(EXIT_GATE_FAIL);
}

fn is_invariant_error(err: &str) -> bool {
    err.contains("invariant violation on ")
}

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

fn parse_render_size(raw: &str, as_json: bool) -> usize {
    match raw.parse::<usize>() {
        Ok(n) if n > 0 => n,
        _ => exit_error(as_json, EXIT_ERROR, "--size must be a positive integer"),
    }
}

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

fn print_help(bin: &str) {
    println!(
        "{bin} {VERSION} — lightweight pure-Rust headless 3D polyhedral modeling & DFM engine\n\
         \n\
         USAGE:\n\
           {bin} schema [--json]\n\
           {bin} eval [-e SCRIPT | file | -] [--dialect pipe|compact] [--strict|--no-strict] [--unit mm|cm|m|in] [--print-check] [--min-wall MM] [--max-overhang DEG] [--bed WxDxH] [--scene] [--quantize] [--out FILE] [--render PNG] [--draw SVG] [--size N] [--view NAME] [--zoom Z] [--focus X,Y,Z] [--json]\n\
           {bin} check|lint [-e SCRIPT | file | -] [--dialect pipe|compact] [--strict|--no-strict] [--no-print-check] [--unit mm|cm|m|in] [--min-wall MM] [--max-overhang DEG] [--bed WxDxH] [--scene] [--json]\n\
           {bin} inspect <file.(glb|3mf|stl|obj)> [--unit mm|cm|m|in] [--print-check] [--strict] [--min-wall MM] [--max-overhang DEG] [--bed WxDxH] [--yup|--no-yup] [--json]\n\
           {bin} render [-e SCRIPT | file | -] --out preview.png [--size 512] [--view NAME] [--zoom Z] [--focus X,Y,Z] [--scene] [--dialect pipe|compact] [--strict|--no-strict] [--unit mm|cm|m|in] [--json]\n\
           {bin} draw [-e SCRIPT | file | -] --out blueprint.svg [--scene] [--dialect pipe|compact] [--strict|--no-strict] [--unit mm|cm|m|in] [--json]\n\
           {bin} spec [--dialect pipe|compact] [--gbnf] [--topic NAME] [--json]\n\
           {bin} version [--json]\n\
         \n\
         EXIT CODES:\n\
           0  Success / all requested checks passed\n\
           1  CLI usage, argument, I/O, parse, or evaluation runtime error\n\
           2  Geometry invariant (--strict) or 3D-printing DFM gate failure\n\
         \n\
         Under --json, every command writes exactly one valid JSON object to stdout (including on exit 1 and 2)."
    );
}

const SCHEMA_JSON_TEMPLATE: &str = r#"{"commands":[{"args":[],"examples":["mmcad schema --json"],"flags":[{"default":false,"description":"Emit single-line compact JSON to stdout.","name":"--json","type":"boolean"}],"name":"schema","summary":"Emit machine-readable CLI schema describing commands, flags, formats, units, and exit codes."},{"args":[{"description":"Script file path or '-' for stdin (omit when using -e/--expr).","name":"input","required":false}],"examples":["mmcad eval -e \"b = box(20, 20, 10, z0=0)\" --out box.glb --json","mmcad eval --strict --print-check --bed 256x256x256 --json part.forma"],"flags":[{"description":"Inline modeling script expression.","name":"--expr","short":"-e","type":"string"},{"default":"pipe","description":"Script syntax dialect.","name":"--dialect","short":"-d","type":"string","values":["pipe","compact"]},{"default":true,"description":"Enforce strict manifold/watertight topological invariants (exit 2 on failure).","name":"--strict","type":"boolean"},{"default":false,"description":"Disable strict topological rollbacks during evaluation.","name":"--no-strict","type":"boolean"},{"default":"mm","description":"Override modeling length unit.","name":"--unit","short":"-u","type":"string","values":["mm","cm","m","in"]},{"default":false,"description":"Run 3D-printing DFM gate after evaluation (exit 2 on failure).","name":"--print-check","type":"boolean"},{"default":0.8,"description":"Minimum wall thickness threshold in mm.","name":"--min-wall","type":"number","unit":"mm"},{"default":45.0,"description":"Overhang warning angle from vertical (0..90 deg).","name":"--max-overhang","type":"number","unit":"deg"},{"description":"Optional printer build volume WxDxH in mm (e.g. 256x256x256).","name":"--bed","type":"string"},{"default":false,"description":"Export/render/check all named scene parts together.","name":"--scene","type":"boolean"},{"default":false,"description":"Emit KHR_mesh_quantization compressed .glb vertex attributes.","name":"--quantize","type":"boolean"},{"description":"Export CAD/mesh output (.glb, .3mf, .step, .stl, .obj, .blend).","name":"--out","short":"-o","type":"path"},{"description":"Render studio preview PNG.","name":"--render","type":"path"},{"description":"Export dimensioned orthographic SVG blueprint.","name":"--draw","type":"path"},{"default":512,"description":"Studio PNG view size in pixels.","name":"--size","type":"integer"},{"default":"quad","description":"Studio PNG camera view.","name":"--view","type":"string","values":["quad","iso","front","right","top","back","left","bottom"]},{"default":1.0,"description":"Studio PNG orthographic zoom factor.","name":"--zoom","type":"number"},{"description":"Studio PNG camera focus point x,y,z in active units.","name":"--focus","type":"string"},{"default":false,"description":"Emit exactly one valid JSON object on stdout.","name":"--json","type":"boolean"}],"name":"eval","summary":"Evaluate a modeling script from -e, file, or stdin with transactional strict checks, optional DFM gate, and exports."},{"aliases":["lint"],"args":[{"description":"Script file path or '-' for stdin (omit when using -e/--expr).","name":"input","required":false}],"examples":["mmcad check -e \"enc = box(40, 30, 15, z0=0) | shell(2.0, open_top=true)\" --json","mmcad check --bed 256x256x256 --min-wall 1.0 --json bracket.forma"],"flags":[{"description":"Inline modeling script expression.","name":"--expr","short":"-e","type":"string"},{"default":"pipe","description":"Script syntax dialect.","name":"--dialect","short":"-d","type":"string","values":["pipe","compact"]},{"default":true,"description":"Enforce strict manifold invariants.","name":"--strict","type":"boolean"},{"default":false,"description":"Allow non-manifold geometry past evaluation into DFM report.","name":"--no-strict","type":"boolean"},{"default":false,"description":"Skip 3D-printing DFM checks and run strict manifold check only.","name":"--no-print-check","type":"boolean"},{"default":"mm","description":"Override modeling length unit.","name":"--unit","short":"-u","type":"string","values":["mm","cm","m","in"]},{"default":0.8,"description":"Minimum wall thickness threshold in mm.","name":"--min-wall","type":"number","unit":"mm"},{"default":45.0,"description":"Overhang warning angle from vertical (0..90 deg).","name":"--max-overhang","type":"number","unit":"deg"},{"description":"Optional printer build volume WxDxH in mm.","name":"--bed","type":"string"},{"default":false,"description":"Check all named scene parts merged together.","name":"--scene","type":"boolean"},{"default":false,"description":"Emit exactly one valid JSON object on stdout.","name":"--json","type":"boolean"}],"name":"check","summary":"Validate script geometry and 3D-printing/structural DFM printability (--strict + --print-check enabled by default; alias: lint)."},{"args":[{"description":"Path to external mesh file (.glb, .3mf, .stl, .obj).","name":"file","required":true}],"examples":["mmcad inspect part.3mf --print-check --json","mmcad inspect model.glb --unit m --json"],"flags":[{"description":"Override mesh unit (defaults to 3MF <model unit>, GLB meters, or mm).","name":"--unit","short":"-u","type":"string","values":["mm","cm","m","in"]},{"default":false,"description":"Run 3D-printing DFM gate on the imported mesh (exit 2 on failure).","name":"--print-check","type":"boolean"},{"default":false,"description":"Exit 2 if the imported mesh is not a valid closed manifold solid.","name":"--strict","type":"boolean"},{"default":0.8,"description":"Minimum wall thickness threshold in mm for --print-check.","name":"--min-wall","type":"number","unit":"mm"},{"default":45.0,"description":"Overhang warning threshold in degrees for --print-check.","name":"--max-overhang","type":"number","unit":"deg"},{"description":"Optional printer build volume WxDxH in mm for --print-check.","name":"--bed","type":"string"},{"description":"Force Y-up -> Z-up conversion when importing .glb.","name":"--yup","type":"boolean"},{"description":"Disable Y-up -> Z-up conversion when importing .glb.","name":"--no-yup","type":"boolean"},{"default":false,"description":"Emit exactly one valid JSON object on stdout.","name":"--json","type":"boolean"}],"name":"inspect","summary":"Inspect an external .glb, .3mf, .stl, or .obj mesh file for dimensions in mm, topology, volume, and optional DFM checks."},{"args":[{"description":"Script file path or '-' for stdin (omit when using -e/--expr).","name":"input","required":false}],"examples":["mmcad render -e \"b = box(20, 20, 10)\" --out preview.png --json"],"flags":[{"description":"Inline modeling script expression.","name":"--expr","short":"-e","type":"string"},{"description":"Output PNG file path.","name":"--out","required":true,"short":"-o","type":"path"},{"default":512,"description":"Pixel size per image.","name":"--size","type":"integer"},{"default":"quad","description":"Studio PNG camera view.","name":"--view","type":"string","values":["quad","iso","front","right","top","back","left","bottom"]},{"default":1.0,"description":"Studio PNG orthographic zoom factor.","name":"--zoom","type":"number"},{"description":"Studio PNG camera focus point x,y,z in active units.","name":"--focus","type":"string"},{"default":false,"description":"Composite all public scene parts.","name":"--scene","type":"boolean"},{"default":"pipe","description":"Script syntax dialect.","name":"--dialect","short":"-d","type":"string","values":["pipe","compact"]},{"default":true,"description":"Enforce strict manifold invariants.","name":"--strict","type":"boolean"},{"default":false,"description":"Disable strict topological rollbacks.","name":"--no-strict","type":"boolean"},{"default":"mm","description":"Override modeling length unit.","name":"--unit","short":"-u","type":"string","values":["mm","cm","m","in"]},{"default":false,"description":"Emit exactly one valid JSON object on stdout.","name":"--json","type":"boolean"}],"name":"render","summary":"Evaluate a script and render a 4-view studio PNG preview."},{"args":[{"description":"Script file path or '-' for stdin (omit when using -e/--expr).","name":"input","required":false}],"examples":["mmcad draw -e \"b = box(20, 20, 10)\" --out blueprint.svg --json"],"flags":[{"description":"Inline modeling script expression.","name":"--expr","short":"-e","type":"string"},{"description":"Output SVG file path.","name":"--out","required":true,"short":"-o","type":"path"},{"default":false,"description":"Composite all public scene parts.","name":"--scene","type":"boolean"},{"default":"pipe","description":"Script syntax dialect.","name":"--dialect","short":"-d","type":"string","values":["pipe","compact"]},{"default":true,"description":"Enforce strict manifold invariants.","name":"--strict","type":"boolean"},{"default":false,"description":"Disable strict topological rollbacks.","name":"--no-strict","type":"boolean"},{"default":"mm","description":"Override modeling length unit.","name":"--unit","short":"-u","type":"string","values":["mm","cm","m","in"]},{"default":false,"description":"Emit exactly one valid JSON object on stdout.","name":"--json","type":"boolean"}],"name":"draw","summary":"Evaluate a script and export a dimensioned orthographic SVG engineering blueprint."},{"args":[{"description":"Optional topic name (hardsurface, nature, deform, curves, uv, remesh, scene, print).","name":"topic","required":false}],"examples":["mmcad spec --json","mmcad spec --topic print --json"],"flags":[{"default":"pipe","description":"Language dialect specification.","name":"--dialect","short":"-d","type":"string","values":["pipe","compact"]},{"description":"On-demand domain topic guide.","name":"--topic","short":"-t","type":"string","values":["hardsurface","nature","deform","curves","uv","remesh","scene","print"]},{"default":false,"description":"Emit formal GBNF grammar for constrained decoding.","name":"--gbnf","type":"boolean"},{"default":false,"description":"Emit single JSON envelope containing the spec string.","name":"--json","type":"boolean"}],"name":"spec","summary":"Print Forma-Pipe or Forma-DSL modeling specification, topic guide, or formal GBNF grammar."},{"args":[],"examples":["mmcad version --json"],"flags":[{"default":false,"description":"Emit JSON version metadata.","name":"--json","type":"boolean"}],"name":"version","summary":"Print CLI version metadata."}],"default_dialect":"pipe","default_unit":"mm","dialects":["pipe","compact"],"exit_code":0,"exit_codes":{"0":"success / all requested checks passed","1":"usage/CLI argument error, file I/O error, or parse/evaluation runtime error","2":"geometry invariant (--strict) or 3D-printing DFM gate failure"},"export_formats":["glb","3mf","step","stp","stl","obj","png","svg","blend"],"import_formats":["glb","3mf","stl","obj"],"license":"MIT","ok":true,"schema_version":"1.0.0","tool":"mmcad","units":["mm","cm","m","in"]}"#;

fn build_schema_json() -> Value {
    let mut v: Value = serde_json::from_str(SCHEMA_JSON_TEMPLATE).expect("valid schema json");
    v["version"] = Value::String(VERSION.to_string());
    v
}

fn cmd_schema(args: &[String], bin: &str, as_json: bool) {
    for arg in args {
        match arg.as_str() {
            "--json" => {}
            "-h" | "--help" if !as_json => {
                print_help(bin);
                return;
            }
            other => exit_error(as_json, EXIT_ERROR, &format!("unknown argument '{other}' for schema")),
        }
    }
    let schema = build_schema_json();
    if as_json {
        println!("{}", serde_json::to_string(&schema).unwrap());
    } else {
        println!("{}", serde_json::to_string_pretty(&schema).unwrap());
    }
}

fn cmd_version(args: &[String], bin: &str, as_json: bool) {
    for arg in args {
        match arg.as_str() {
            "--json" => {}
            other => exit_error(as_json, EXIT_ERROR, &format!("unknown argument '{other}' for version")),
        }
    }
    if as_json {
        println!(
            "{}",
            json!({
                "ok": true,
                "exit_code": EXIT_OK,
                "tool": "mmcad",
                "binary": bin,
                "version": VERSION,
                "license": "MIT",
            })
        );
    } else {
        println!("{bin} {VERSION}");
    }
}

fn cmd_spec(args: &[String], bin: &str, as_json: bool) {
    let mut dialect = Dialect::Pipe;
    let mut gbnf = false;
    let mut topic: Option<String> = None;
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
            "-h" | "--help" if !as_json => {
                print_help(bin);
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
        match spec_topic(t) {
            Ok(s) => ("text", s),
            Err(e) => exit_error(as_json, EXIT_ERROR, &e),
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
        println!(
            "{}",
            json!({
                "ok": true,
                "exit_code": EXIT_OK,
                "tool": "mmcad",
                "version": VERSION,
                "dialect": dialect_str,
                "format": format_name,
                "topic": topic,
                "topics": ["hardsurface", "nature", "deform", "curves", "uv", "remesh", "scene", "print"],
                "spec": content,
            })
        );
    } else {
        println!("{content}");
    }
}

fn export_with_blend_bridge(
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
        let tmp_glb = out.with_extension("tmp_forma.glb");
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
            forma_core::export::export_mesh_with_unit(&merged, out, scene.unit)
        }
    } else {
        scene
            .export_with_opts(out, None, scene.unit, quantize)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
}

fn load_script(expr: Option<String>, in_file: Option<String>, as_json: bool) -> String {
    if expr.is_some() && in_file.is_some() {
        exit_error(
            as_json,
            EXIT_ERROR,
            "cannot combine -e/--expr with a script file or '-'",
        );
    }
    if let Some(code) = expr {
        return code;
    }
    match in_file.as_deref() {
        None | Some("-") => {
            let mut buf = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut buf) {
                exit_error(as_json, EXIT_ERROR, &format!("stdin read failed: {e}"));
            }
            buf
        }
        Some(path) => match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => exit_error(as_json, EXIT_ERROR, &format!("cannot read '{path}': {e}")),
        },
    }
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

fn cmd_script(mode: ScriptMode, args: &[String], bin: &str, as_json: bool) {
    let mut dialect = Dialect::Pipe;
    let mut strict = true;
    let mut export_scene = false;
    let mut quantize = false;
    let mut cli_unit: Option<LengthUnit> = None;
    let mut print_check = mode == ScriptMode::Check;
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
            "--out" | "-o" if mode != ScriptMode::Check => {
                let val = take_val(args, &mut i, inline, flag, "output path", as_json);
                match mode {
                    ScriptMode::Render => render_path = Some(PathBuf::from(val)),
                    ScriptMode::Draw => draw_path = Some(PathBuf::from(val)),
                    ScriptMode::Eval => out_path = Some(PathBuf::from(val)),
                    ScriptMode::Check => unreachable!(),
                }
            }
            "--render" if mode == ScriptMode::Eval => {
                let val = take_val(args, &mut i, inline, flag, "PNG path", as_json);
                render_path = Some(PathBuf::from(val));
            }
            "--draw" if mode == ScriptMode::Eval => {
                let val = take_val(args, &mut i, inline, flag, "SVG path", as_json);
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
            "-h" | "--help" if !as_json => {
                print_help(bin);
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

    let src = load_script(expr, in_file, as_json);
    let mut scene = Scene::new();
    scene.strict_manifold = strict;
    scene.unit = cli_unit.unwrap_or(LengthUnit::Mm);

    let mut obs = match eval_script(&mut scene, dialect, &src) {
        Ok(o) => o,
        Err(e) => {
            if is_invariant_error(&e) {
                exit_invariant_error(as_json, &e);
            }
            exit_error(as_json, EXIT_ERROR, &e);
        }
    };

    if let Some(u) = cli_unit {
        if obs.unit != u {
            let old_tok = format!("unit={}", obs.unit);
            let new_tok = format!("unit={u}");
            obs.text = obs.text.replacen(&old_tok, &new_tok, 1);
            scene.unit = u;
            obs.unit = u;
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
            let mut payload = json!({
                "ok": true,
                "exit_code": EXIT_OK,
                "command": mode.name(),
                "out": out_file.to_string_lossy(),
                "bytes": bytes,
                "unit": obs.unit,
                "elapsed_ms": obs.elapsed_ms,
                "parts": obs.parts,
                "warnings": obs.warnings,
            });
            if mode == ScriptMode::Render {
                payload["size"] = json!(render_size);
                payload["view"] = json!(render_view.as_str());
            }
            println!("{}", serde_json::to_string(&payload).unwrap());
        } else {
            println!("{}", obs.text);
        }
        return;
    }

    let dfm_report: Option<PrintCheckReport> = if print_check {
        let cfg = PrintCheckConfig {
            unit: scene.unit,
            min_wall_mm,
            max_overhang_deg,
            bed_mm,
        };
        Some(
            scene
                .check_scene_printability(export_scene, None, &cfg)
                .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e.to_string())),
        )
    } else {
        None
    };

    let mut violations: Vec<DfmIssue> = Vec::new();
    if strict && !obs.ok {
        violations.push(DfmIssue {
            severity: "error".into(),
            code: "invariant_violation".into(),
            message: "strict manifold/watertight invariant check failed".into(),
        });
    }
    if let Some(ref dfm) = dfm_report {
        violations.extend(dfm.errors.clone());
    }
    let gate_failed = (strict && !obs.ok) || dfm_report.as_ref().is_some_and(|d| !d.pass);
    let exit_code = if gate_failed { EXIT_GATE_FAIL } else { EXIT_OK };

    if as_json {
        if mode == ScriptMode::Check {
            let mut obj = json!({
                "ok": !gate_failed,
                "exit_code": exit_code,
                "unit": obs.unit,
                "elapsed_ms": obs.elapsed_ms,
                "strict": strict,
                "parts": obs.parts,
                "warnings": obs.warnings,
                "violations": violations,
                "dfm": dfm_report,
            });
            if gate_failed {
                let summary = violations
                    .iter()
                    .map(|v| v.message.as_str())
                    .collect::<Vec<_>>()
                    .join("; ");
                obj["error"] = json!(summary);
            }
            println!("{}", serde_json::to_string(&obj).unwrap());
        } else {
            let mut val = serde_json::to_value(&obs).unwrap();
            if let Some(obj) = val.as_object_mut() {
                obj.insert("ok".into(), json!(!gate_failed));
                obj.insert("exit_code".into(), json!(exit_code));
                if let Some(ref dfm) = dfm_report {
                    obj.insert("print_check".into(), serde_json::to_value(dfm).unwrap());
                }
                if gate_failed {
                    let summary = violations
                        .iter()
                        .map(|v| v.message.as_str())
                        .collect::<Vec<_>>()
                        .join("; ");
                    obj.insert("error".into(), json!(summary));
                    obj.insert("violations".into(), serde_json::to_value(&violations).unwrap());
                }
            }
            println!("{}", serde_json::to_string(&val).unwrap());
        }
    } else {
        println!("{}", obs.text);
        if let Some(ref dfm) = dfm_report {
            println!("{}", dfm.summary_text());
        }
    }

    if exit_code != EXIT_OK {
        process::exit(exit_code);
    }
}

fn cmd_inspect(args: &[String], bin: &str, as_json: bool) {
    let mut file_path: Option<String> = None;
    let mut cli_unit: Option<LengthUnit> = None;
    let mut print_check = false;
    let mut strict = false;
    let mut min_wall_mm: f64 = 0.8;
    let mut max_overhang_deg: f64 = 45.0;
    let mut bed_mm: Option<[f64; 3]> = None;
    let mut yup_override: Option<bool> = None;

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
            "-h" | "--help" if !as_json => {
                print_help(bin);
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

    let dfm_report = if print_check {
        let cfg = PrintCheckConfig {
            unit,
            min_wall_mm,
            max_overhang_deg,
            bed_mm,
        };
        Some(check_printability(&mesh, &cfg))
    } else {
        None
    };

    let mut violations: Vec<DfmIssue> = Vec::new();
    let exit_code = if let Some(ref dfm) = dfm_report {
        if !dfm.pass {
            violations = dfm.errors.clone();
            EXIT_GATE_FAIL
        } else {
            EXIT_OK
        }
    } else if strict && !inv.is_valid_solid() {
        violations.push(DfmIssue {
            severity: "error".into(),
            code: "invalid_solid".into(),
            message: format!(
                "mesh failed strict solid check (WT={watertight} CW={consistent_winding} NM={} B={} NaN={} vol={:.4e})",
                inv.non_manifold_edges, inv.boundary_edges, inv.nan_verts, inv.signed_volume
            ),
        });
        EXIT_GATE_FAIL
    } else {
        EXIT_OK
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if as_json {
        let mut obj = json!({
            "ok": exit_code == EXIT_OK,
            "exit_code": exit_code,
            "file": path_str,
            "format": format,
            "unit": unit,
            "unit_source": unit_source,
            "verts": inv.verts,
            "edges": inv.edges,
            "faces": inv.faces,
            "tris": inv.tris,
            "shells": inv.components,
            "solid_shells": solid_shells,
            "euler": inv.euler,
            "genus": inv.genus,
            "watertight": watertight,
            "manifold": manifold,
            "consistent_winding": consistent_winding,
            "finite_verts": finite_verts,
            "positive_volume": positive_volume,
            "non_manifold_edges": inv.non_manifold_edges,
            "boundary_edges": inv.boundary_edges,
            "degenerate_faces": inv.degenerate_faces,
            "nan_verts": inv.nan_verts,
            "bbox_min_mm": bbox_min_mm,
            "bbox_max_mm": bbox_max_mm,
            "size_mm": size_mm,
            "volume_mm3": volume_mm3,
            "surface_area_mm2": surface_area_mm2,
            "elapsed_ms": elapsed_ms,
            "violations": violations,
        });
        if let Some(ref dfm) = dfm_report {
            obj["dfm"] = serde_json::to_value(dfm).unwrap();
        }
        if exit_code != EXIT_OK {
            let summary = violations
                .iter()
                .map(|v| v.message.as_str())
                .collect::<Vec<_>>()
                .join("; ");
            obj["error"] = json!(summary);
        }
        println!("{}", serde_json::to_string(&obj).unwrap());
    } else {
        let wt = if watertight { "ok" } else { "BAD" };
        println!(
            "INSPECT [{elapsed_ms:.2}ms] file={path_str} fmt={format} unit={unit} ({unit_source})\n\
             - mesh: V={} F={} T={} shells={} solid={} WT={wt} NM={} B={} g={} vol={volume_mm3:.2}mm^3 area={surface_area_mm2:.2}mm^2\n\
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
            println!("{}", dfm.summary_text());
        }
    }

    if exit_code != EXIT_OK {
        process::exit(exit_code);
    }
}

pub fn run() {
    let bin = invoked_bin_name();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let as_json = has_json_flag(&args);

    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        if as_json {
            let schema = build_schema_json();
            println!("{}", serde_json::to_string(&schema).unwrap());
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
        "render" => cmd_script(ScriptMode::Render, &args[1..], bin, as_json),
        "draw" => cmd_script(ScriptMode::Draw, &args[1..], bin, as_json),
        "inspect" => cmd_inspect(&args[1..], bin, as_json),
        other => exit_error(
            as_json,
            EXIT_ERROR,
            &format!("unknown subcommand '{other}'. Run `{bin} --help`."),
        ),
    }
}

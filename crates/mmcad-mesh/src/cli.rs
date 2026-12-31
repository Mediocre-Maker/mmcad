//! Agent-first CLI frontend for `mmcad-mesh` adhering to `docs/AGENT_CLI_CONTRACT.md`.
//!
//! Exit codes:
//! - `0`: success / all requested geometry gates passed
//! - `1`: usage/argument error, I/O or read-limit error, malformed input, runtime error
//! - `2`: geometry/manifold/watertight/triangle-budget/`--strict` or convexity gate failure

use crate::acd::{decompose_convex, embed_colliders_in_scene, flatten_scene_to_mesh, hulls_to_scene, AcdConfig};
use crate::decimate::{decimate_scene, DecimateConfig};
use crate::io::{
    check_output_path_collisions, read_reader_bounded, read_scene_bytes, read_scene_file,
    write_scene_file, MeshFormat, MAX_MESH_IMPORT_BYTES,
};
use crate::json::JsonVal;
use crate::lod::{generate_scene_lods, LodConfig, LodTargetSpec};
use crate::math::mesh_content_hash;
use crate::repair::{repair_scene, RepairConfig};
use crate::smooth::{auto_smooth_scene, AutoSmoothConfig};
use crate::topology::{analyze_manifold, ManifoldDiagnostics};
use mmcad_ir::IrScene;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process;

const EXIT_OK: i32 = 0;
const EXIT_ERROR: i32 = 1;
const EXIT_GATE_FAIL: i32 = 2;
const VERSION: &str = env!("CARGO_PKG_VERSION");

fn write_stdout_line(line: &str) {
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

fn exit_error(as_json: bool, code: i32, msg: &str) -> ! {
    if as_json {
        let obj = JsonVal::obj(vec![
            ("ok", JsonVal::Bool(false)),
            ("exit_code", JsonVal::i64_val(code as i64)),
            ("error", JsonVal::Str(msg.to_string())),
        ]);
        write_stdout_line(&obj.to_compact_string());
    } else {
        eprintln!("ERR: {msg}");
    }
    process::exit(code);
}

fn split_long_flag(arg: &str) -> (&str, Option<&str>) {
    if arg.starts_with("--") {
        if let Some((k, v)) = arg.split_once('=') {
            return (k, Some(v));
        }
    }
    (arg, None)
}

fn flag_takes_value(flag: &str) -> bool {
    matches!(
        flag,
        "-o" | "--out"
            | "--out-dir"
            | "--combined-out"
            | "--in-format"
            | "--format"
            | "--ratio"
            | "--target-tris"
            | "--max-error"
            | "--crease-angle"
            | "--max-normal-flip"
            | "--weld-eps"
            | "--min-area"
            | "--ratios"
            | "--targets"
            | "--max-hulls"
            | "--concavity"
            | "--max-vertices-per-hull"
            | "--collider-prefix"
            | "--max-tris"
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
        if v.is_empty() {
            exit_error(as_json, EXIT_ERROR, &format!("{flag} value must not be empty"));
        }
        return v.to_string();
    }
    if *i + 1 < args.len() {
        let v = args[*i + 1].clone();
        *i += 2;
        if v.is_empty() {
            exit_error(as_json, EXIT_ERROR, &format!("{flag} value must not be empty"));
        }
        return v;
    }
    exit_error(as_json, EXIT_ERROR, &format!("{flag} requires {expect}"));
}

fn parse_f64_flag(raw: &str, flag: &str, as_json: bool) -> f64 {
    let v: f64 = raw
        .parse()
        .unwrap_or_else(|_| exit_error(as_json, EXIT_ERROR, &format!("{flag} expects a finite number (got '{raw}')")));
    if !v.is_finite() {
        exit_error(as_json, EXIT_ERROR, &format!("{flag} must be finite"));
    }
    v
}

fn parse_usize_flag(raw: &str, flag: &str, as_json: bool) -> usize {
    raw.parse()
        .unwrap_or_else(|_| exit_error(as_json, EXIT_ERROR, &format!("{flag} expects a non-negative integer (got '{raw}')")))
}

fn load_input_scene(
    input: Option<&str>,
    in_ext: Option<MeshFormat>,
    yup_override: Option<bool>,
    as_json: bool,
) -> (IrScene, String, MeshFormat) {
    let target = input.unwrap_or("-");
    if target == "-" {
        let bytes = read_reader_bounded(io::stdin().lock(), MAX_MESH_IMPORT_BYTES, "stdin mesh")
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
        let fmt = in_ext
            .or_else(|| MeshFormat::sniff(&bytes).ok())
            .unwrap_or_else(|| {
                exit_error(
                    as_json,
                    EXIT_ERROR,
                    "cannot detect stdin mesh encoding; pass --in-format glb|obj|stl",
                )
            });
        let scene = read_scene_bytes(&bytes, fmt, yup_override)
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
        (scene, "-".to_string(), fmt)
    } else {
        if target.trim().is_empty() {
            exit_error(as_json, EXIT_ERROR, "input mesh path must not be empty");
        }
        let path = Path::new(target);
        let (scene, fmt) = match in_ext {
            Some(explicit) => {
                let bytes = crate::io::read_file_bounded(path, MAX_MESH_IMPORT_BYTES, "mesh file")
                    .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
                let sc = read_scene_bytes(&bytes, explicit, yup_override)
                    .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
                (sc, explicit)
            }
            None => read_scene_file(path, yup_override)
                .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e)),
        };
        (scene, target.to_string(), fmt)
    }
}

fn diag_to_json(d: &ManifoldDiagnostics) -> JsonVal {
    JsonVal::obj(vec![
        ("verts", JsonVal::usize_val(d.verts)),
        ("faces", JsonVal::usize_val(d.faces)),
        ("tris", JsonVal::usize_val(d.tris)),
        ("edges", JsonVal::usize_val(d.edges)),
        ("boundary_edges", JsonVal::usize_val(d.boundary_edges)),
        ("non_manifold_edges", JsonVal::usize_val(d.non_manifold_edges)),
        ("non_manifold_verts", JsonVal::usize_val(d.non_manifold_verts)),
        ("degenerate_faces", JsonVal::usize_val(d.degenerate_faces)),
        ("duplicate_faces", JsonVal::usize_val(d.duplicate_faces)),
        ("inconsistent_winding_edges", JsonVal::usize_val(d.inconsistent_winding_edges)),
        ("shells", JsonVal::usize_val(d.shells)),
        ("euler", JsonVal::i64_val(d.euler)),
        ("signed_volume", JsonVal::num(d.signed_volume)),
        ("surface_area", JsonVal::num(d.surface_area)),
        ("watertight", JsonVal::Bool(d.watertight)),
        ("manifold", JsonVal::Bool(d.manifold)),
        ("consistent_winding", JsonVal::Bool(d.consistent_winding)),
        ("outward_oriented", JsonVal::Bool(d.outward_oriented)),
    ])
}

fn is_single_identity_scene(scene: &IrScene) -> bool {
    scene.meshes.len() == 1
        && scene.nodes.len() == 1
        && scene.nodes[0].mesh_index == Some(0)
        && scene.nodes[0].parent.is_none()
        && scene.nodes[0].transform == mmcad_ir::IrTransform::default()
}

fn aggregate_scene_diag(scene: &IrScene) -> ManifoldDiagnostics {
    if is_single_identity_scene(scene) {
        return analyze_manifold(&scene.meshes[0]);
    }
    let merged = flatten_scene_to_mesh(scene);
    analyze_manifold(&merged)
}

fn schema_json() -> JsonVal {
    JsonVal::obj(vec![
        ("schema_version", JsonVal::Str("1.0.0".to_string())),
        ("tool", JsonVal::Str("mmcad-mesh".to_string())),
        ("version", JsonVal::Str(VERSION.to_string())),
        ("license", JsonVal::Str("MIT".to_string())),
        ("ok", JsonVal::Bool(true)),
        (
            "import_formats",
            JsonVal::Arr(vec![
                JsonVal::Str("glb".to_string()),
                JsonVal::Str("obj".to_string()),
                JsonVal::Str("stl".to_string()),
            ]),
        ),
        (
            "export_formats",
            JsonVal::Arr(vec![
                JsonVal::Str("glb".to_string()),
                JsonVal::Str("obj".to_string()),
                JsonVal::Str("stl".to_string()),
            ]),
        ),
        (
            "units",
            JsonVal::Arr(vec![
                JsonVal::Str("m".to_string()),
                JsonVal::Str("mm".to_string()),
                JsonVal::Str("cm".to_string()),
                JsonVal::Str("in".to_string()),
            ]),
        ),
        (
            "exit_codes",
            JsonVal::obj(vec![
                ("0", JsonVal::Str("success / all requested checks passed".to_string())),
                ("1", JsonVal::Str("usage, argument, I/O, read-limit, or parse error".to_string())),
                ("2", JsonVal::Str("geometry, manifold, budget, strict, or convexity gate failure".to_string())),
            ]),
        ),
        (
            "deferred_scope",
            JsonVal::obj(vec![
                ("#31", JsonVal::Str("post-conditioning compare assembly fidelity gate and motion clearance".to_string())),
                ("#33", JsonVal::Str("pose-invariant morph targets and skinned step-back LOD bundles".to_string())),
                ("#38", JsonVal::Str("pre-unwrap occluded-face culling and +Y tangent verification".to_string())),
                ("#41", JsonVal::Str("alpha-cutout cards, far-LOD brightness matching, --merge-atlas, and joint-safe LOD seams".to_string())),
            ]),
        ),
        (
            "commands",
            JsonVal::Arr(vec![
                JsonVal::obj(vec![
                    ("name", JsonVal::Str("schema".to_string())),
                    ("summary", JsonVal::Str("Emit machine-readable CLI schema describing commands, flags, encodings, exit codes, and deferred scope.".to_string())),
                ]),
                JsonVal::obj(vec![
                    ("name", JsonVal::Str("version".to_string())),
                    ("summary", JsonVal::Str("Print mmcad-mesh version metadata.".to_string())),
                ]),
                JsonVal::obj(vec![
                    ("name", JsonVal::Str("inspect".to_string())),
                    ("summary", JsonVal::Str("Inspect manifold topology, winding, volume, and triangle budget of a .glb/.obj/.stl mesh.".to_string())),
                    ("flags", JsonVal::Arr(vec![
                        JsonVal::Str("--in-format".to_string()),
                        JsonVal::Str("--strict".to_string()),
                        JsonVal::Str("--max-tris".to_string()),
                        JsonVal::Str("--yup".to_string()),
                        JsonVal::Str("--no-yup".to_string()),
                        JsonVal::Str("--json".to_string()),
                    ])),
                ]),
                JsonVal::obj(vec![
                    ("name", JsonVal::Str("repair".to_string())),
                    ("summary", JsonVal::Str("Weld cracks, drop degenerate/duplicate faces, repair non-manifold edges/pinch vertices, and orient shells outward.".to_string())),
                    ("flags", JsonVal::Arr(vec![
                        JsonVal::Str("-o".to_string()),
                        JsonVal::Str("--out".to_string()),
                        JsonVal::Str("--in-format".to_string()),
                        JsonVal::Str("--weld-eps".to_string()),
                        JsonVal::Str("--min-area".to_string()),
                        JsonVal::Str("--no-dedup".to_string()),
                        JsonVal::Str("--no-fix-non-manifold".to_string()),
                        JsonVal::Str("--no-fix-winding".to_string()),
                        JsonVal::Str("--ascii-stl".to_string()),
                        JsonVal::Str("--strict".to_string()),
                        JsonVal::Str("--yup".to_string()),
                        JsonVal::Str("--no-yup".to_string()),
                        JsonVal::Str("--json".to_string()),
                    ])),
                ]),
                JsonVal::obj(vec![
                    ("name", JsonVal::Str("auto-smooth".to_string())),
                    ("aliases", JsonVal::Arr(vec![JsonVal::Str("autosmooth".to_string())])),
                    ("summary", JsonVal::Str("Compute angle-weighted split/smooth normals across crease angles, UV seams, and material boundaries.".to_string())),
                    ("flags", JsonVal::Arr(vec![
                        JsonVal::Str("-o".to_string()),
                        JsonVal::Str("--out".to_string()),
                        JsonVal::Str("--in-format".to_string()),
                        JsonVal::Str("--crease-angle".to_string()),
                        JsonVal::Str("--no-uv-seams".to_string()),
                        JsonVal::Str("--no-material-seams".to_string()),
                        JsonVal::Str("--no-sharp-edges".to_string()),
                        JsonVal::Str("--split-verts".to_string()),
                        JsonVal::Str("--ascii-stl".to_string()),
                        JsonVal::Str("--yup".to_string()),
                        JsonVal::Str("--no-yup".to_string()),
                        JsonVal::Str("--json".to_string()),
                    ])),
                ]),
                JsonVal::obj(vec![
                    ("name", JsonVal::Str("decimate".to_string())),
                    ("summary", JsonVal::Str("Topology-preserving Garland-Heckbert QEM edge-collapse decimation with deterministic tie-breaking.".to_string())),
                    ("flags", JsonVal::Arr(vec![
                        JsonVal::Str("-o".to_string()),
                        JsonVal::Str("--out".to_string()),
                        JsonVal::Str("--in-format".to_string()),
                        JsonVal::Str("--target-tris".to_string()),
                        JsonVal::Str("--ratio".to_string()),
                        JsonVal::Str("--max-error".to_string()),
                        JsonVal::Str("--crease-angle".to_string()),
                        JsonVal::Str("--max-normal-flip".to_string()),
                        JsonVal::Str("--no-preserve-boundary".to_string()),
                        JsonVal::Str("--no-preserve-uv-seams".to_string()),
                        JsonVal::Str("--no-preserve-material-seams".to_string()),
                        JsonVal::Str("--no-preserve-sharp-edges".to_string()),
                        JsonVal::Str("--ascii-stl".to_string()),
                        JsonVal::Str("--strict".to_string()),
                        JsonVal::Str("--yup".to_string()),
                        JsonVal::Str("--no-yup".to_string()),
                        JsonVal::Str("--json".to_string()),
                    ])),
                ]),
                JsonVal::obj(vec![
                    ("name", JsonVal::Str("lod".to_string())),
                    ("summary", JsonVal::Str("Generate deterministic multi-level LOD meshes and structured metadata per level.".to_string())),
                    ("flags", JsonVal::Arr(vec![
                        JsonVal::Str("--out-dir".to_string()),
                        JsonVal::Str("--format".to_string()),
                        JsonVal::Str("--in-format".to_string()),
                        JsonVal::Str("--ratios".to_string()),
                        JsonVal::Str("--targets".to_string()),
                        JsonVal::Str("--include-lod0".to_string()),
                        JsonVal::Str("--crease-angle".to_string()),
                        JsonVal::Str("--ascii-stl".to_string()),
                        JsonVal::Str("--strict".to_string()),
                        JsonVal::Str("--yup".to_string()),
                        JsonVal::Str("--no-yup".to_string()),
                        JsonVal::Str("--json".to_string()),
                    ])),
                ]),
                JsonVal::obj(vec![
                    ("name", JsonVal::Str("hulls".to_string())),
                    ("summary", JsonVal::Str("Generate clean-room convex collision hulls / ACD pieces with optional combined visual + collider .glb export.".to_string())),
                    ("flags", JsonVal::Arr(vec![
                        JsonVal::Str("-o".to_string()),
                        JsonVal::Str("--out".to_string()),
                        JsonVal::Str("--combined-out".to_string()),
                        JsonVal::Str("--in-format".to_string()),
                        JsonVal::Str("--max-hulls".to_string()),
                        JsonVal::Str("--concavity".to_string()),
                        JsonVal::Str("--max-vertices-per-hull".to_string()),
                        JsonVal::Str("--collider-prefix".to_string()),
                        JsonVal::Str("--ascii-stl".to_string()),
                        JsonVal::Str("--strict".to_string()),
                        JsonVal::Str("--yup".to_string()),
                        JsonVal::Str("--no-yup".to_string()),
                        JsonVal::Str("--json".to_string()),
                    ])),
                ]),
            ]),
        ),
    ])
}

fn print_help() {
    write_stdout_line(&format!(
        "mmcad-mesh {VERSION} — opt-in pure-Rust mesh conditioning, LOD, and convex collision hull CLI\n\
         \n\
         USAGE:\n\
           mmcad-mesh schema [--json]\n\
           mmcad-mesh version [--json]\n\
           mmcad-mesh inspect [file|-] [--in-format glb|obj|stl] [--strict] [--max-tris N] [--yup|--no-yup] [--json]\n\
           mmcad-mesh repair [file|-] [--out|-o FILE] [--weld-eps E] [--min-area A] [--no-dedup] [--no-fix-non-manifold] [--no-fix-winding] [--ascii-stl] [--strict] [--yup|--no-yup] [--json]\n\
           mmcad-mesh auto-smooth [file|-] [--out|-o FILE] [--crease-angle DEG] [--no-uv-seams] [--no-material-seams] [--no-sharp-edges] [--split-verts] [--ascii-stl] [--yup|--no-yup] [--json]\n\
           mmcad-mesh decimate [file|-] [--out|-o FILE] [--target-tris N | --ratio R] [--max-error E] [--crease-angle DEG] [--max-normal-flip DEG] [--no-preserve-boundary] [--no-preserve-uv-seams] [--no-preserve-material-seams] [--no-preserve-sharp-edges] [--ascii-stl] [--strict] [--yup|--no-yup] [--json]\n\
           mmcad-mesh lod [file|-] --out-dir DIR [--format glb|obj|stl] [--ratios 0.5,0.25,0.125 | --targets N1,N2,...] [--include-lod0] [--crease-angle DEG] [--ascii-stl] [--strict] [--yup|--no-yup] [--json]\n\
           mmcad-mesh hulls [file|-] [--out|-o FILE] [--combined-out FILE.glb] [--max-hulls N] [--concavity C] [--max-vertices-per-hull N] [--collider-prefix P] [--ascii-stl] [--strict] [--yup|--no-yup] [--json]\n\
         \n\
         EXIT CODES:\n\
           0  Success / all requested geometry gates passed\n\
           1  CLI usage, argument, I/O, read-limit, or parse error\n\
           2  Geometry, manifold, strict, triangle-budget, or hull convexity gate failure\n\
         \n\
         Under --json, every command emits exactly one compact valid JSON object line on stdout (including exit 1 and 2)."
    ));
}

fn print_help_or_schema(as_json: bool) {
    if as_json {
        write_stdout_line(&schema_json().to_compact_string());
    } else {
        print_help();
    }
}

fn cmd_inspect(args: &[String], as_json: bool) {
    let mut input: Option<String> = None;
    let mut in_ext: Option<MeshFormat> = None;
    let mut strict = false;
    let mut max_tris: Option<usize> = None;
    let mut yup_override: Option<bool> = None;

    let mut i = 0usize;
    while i < args.len() {
        let (flag, inline) = split_long_flag(&args[i]);
        match flag {
            "--in-format" => {
                let v = take_val(args, &mut i, inline, flag, "glb|obj|stl", as_json);
                in_ext = Some(MeshFormat::parse(&v).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e)));
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--max-tris" => {
                let v = take_val(args, &mut i, inline, flag, "positive integer", as_json);
                let n = parse_usize_flag(&v, flag, as_json);
                if n == 0 {
                    exit_error(as_json, EXIT_ERROR, "--max-tris must be > 0");
                }
                max_tris = Some(n);
            }
            "--yup" => {
                yup_override = Some(true);
                i += 1;
            }
            "--no-yup" => {
                yup_override = Some(false);
                i += 1;
            }
            "--json" => i += 1,
            "-h" | "--help" => {
                print_help_or_schema(as_json);
                return;
            }
            other if other.starts_with('-') && other != "-" => {
                exit_error(as_json, EXIT_ERROR, &format!("unknown flag '{other}' for inspect"));
            }
            pos => {
                if input.is_some() {
                    exit_error(as_json, EXIT_ERROR, &format!("unexpected argument '{pos}' for inspect"));
                }
                input = Some(pos.to_string());
                i += 1;
            }
        }
    }

    let (scene, label, fmt) = load_input_scene(input.as_deref(), in_ext, yup_override, as_json);
    let diag = aggregate_scene_diag(&scene);
    let mut violations: Vec<String> = Vec::new();
    if strict && !(diag.watertight && diag.manifold) {
        violations.push(format!(
            "mesh failed strict manifold check (WT={} MF={} B={} NM={} NMV={} CW={} OUT={})",
            diag.watertight,
            diag.manifold,
            diag.boundary_edges,
            diag.non_manifold_edges,
            diag.non_manifold_verts,
            diag.consistent_winding,
            diag.outward_oriented
        ));
    }
    if let Some(lim) = max_tris {
        if diag.tris > lim {
            violations.push(format!("triangle count {} exceeds --max-tris {}", diag.tris, lim));
        }
    }
    let ok = violations.is_empty();
    let code = if ok { EXIT_OK } else { EXIT_GATE_FAIL };
    let hash = crate::math::scene_content_hash(&scene);

    if as_json {
        let mut obj = JsonVal::obj(vec![
            ("ok", JsonVal::Bool(ok)),
            ("exit_code", JsonVal::i64_val(code as i64)),
            ("command", JsonVal::Str("inspect".to_string())),
            ("file", JsonVal::Str(label)),
            ("encoding", JsonVal::Str(fmt.as_str().to_string())),
            ("unit", JsonVal::Str(scene.unit.as_str().to_string())),
            ("meshes", JsonVal::usize_val(scene.meshes.len())),
            ("nodes", JsonVal::usize_val(scene.nodes.len())),
            ("diagnostics", diag_to_json(&diag)),
            ("content_hash", JsonVal::Str(hash)),
            (
                "violations",
                JsonVal::Arr(violations.iter().map(|s| JsonVal::Str(s.clone())).collect()),
            ),
        ]);
        if !ok {
            obj.obj_push("error", JsonVal::Str(violations.join("; ")));
        }
        write_stdout_line(&obj.to_compact_string());
    } else {
        write_stdout_line(&format!(
            "INSPECT file={label} enc={} V={} F={} T={} shells={} WT={} MF={} B={} NM={} NMV={} deg={} dup={} vol={:.4}",
            fmt.as_str(),
            diag.verts,
            diag.faces,
            diag.tris,
            diag.shells,
            diag.watertight,
            diag.manifold,
            diag.boundary_edges,
            diag.non_manifold_edges,
            diag.non_manifold_verts,
            diag.degenerate_faces,
            diag.duplicate_faces,
            diag.signed_volume
        ));
        for v in &violations {
            eprintln!("ERR: {v}");
        }
    }
    if code != EXIT_OK {
        process::exit(code);
    }
}

fn cmd_repair(args: &[String], as_json: bool) {
    let mut input: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut in_ext: Option<MeshFormat> = None;
    let mut cfg = RepairConfig::default();
    let mut ascii_stl = false;
    let mut strict = false;
    let mut yup_override: Option<bool> = None;

    let mut i = 0usize;
    while i < args.len() {
        let (flag, inline) = split_long_flag(&args[i]);
        match flag {
            "-o" | "--out" => {
                out_path = Some(PathBuf::from(take_val(args, &mut i, inline, flag, "output path", as_json)));
            }
            "--in-format" => {
                let v = take_val(args, &mut i, inline, flag, "glb|obj|stl", as_json);
                in_ext = Some(MeshFormat::parse(&v).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e)));
            }
            "--weld-eps" => {
                cfg.weld_eps = parse_f64_flag(&take_val(args, &mut i, inline, flag, "epsilon", as_json), flag, as_json);
            }
            "--min-area" => {
                cfg.min_area = parse_f64_flag(&take_val(args, &mut i, inline, flag, "area", as_json), flag, as_json);
            }
            "--no-dedup" => {
                cfg.dedup_faces = false;
                i += 1;
            }
            "--no-fix-non-manifold" => {
                cfg.fix_non_manifold = false;
                i += 1;
            }
            "--no-fix-winding" => {
                cfg.fix_winding = false;
                i += 1;
            }
            "--ascii-stl" => {
                ascii_stl = true;
                i += 1;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--yup" => {
                yup_override = Some(true);
                i += 1;
            }
            "--no-yup" => {
                yup_override = Some(false);
                i += 1;
            }
            "--json" => i += 1,
            "-h" | "--help" => {
                print_help_or_schema(as_json);
                return;
            }
            other if other.starts_with('-') && other != "-" => {
                exit_error(as_json, EXIT_ERROR, &format!("unknown flag '{other}' for repair"));
            }
            pos => {
                if input.is_some() {
                    exit_error(as_json, EXIT_ERROR, &format!("unexpected argument '{pos}' for repair"));
                }
                input = Some(pos.to_string());
                i += 1;
            }
        }
    }

    let (scene, label, _) = load_input_scene(input.as_deref(), in_ext, yup_override, as_json);
    let (repaired, reports) =
        repair_scene(&scene, &cfg).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));

    if let Some(ref op) = out_path {
        check_output_path_collisions(std::slice::from_ref(op))
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
        write_scene_file(&repaired, op, true, ascii_stl)
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
    }

    let before = if is_single_identity_scene(&scene) && reports.len() == 1 {
        reports[0].before.clone()
    } else {
        aggregate_scene_diag(&scene)
    };
    let after = if is_single_identity_scene(&repaired) && reports.len() == 1 {
        reports[0].after.clone()
    } else {
        aggregate_scene_diag(&repaired)
    };
    let welded: usize = reports.iter().map(|r| r.welded_vertices).sum();
    let deg_rem: usize = reports.iter().map(|r| r.removed_degenerate_faces).sum();
    let dup_rem: usize = reports.iter().map(|r| r.removed_duplicate_faces).sum();
    let fin_rem: usize = reports.iter().map(|r| r.pruned_fin_faces).sum();
    let split_v: usize = reports.iter().map(|r| r.split_vertices).sum();
    let flipped: usize = reports.iter().map(|r| r.flipped_faces).sum();

    let strict_fail = strict && !(after.watertight && after.manifold);
    let code = if strict_fail { EXIT_GATE_FAIL } else { EXIT_OK };

    if as_json {
        let mut obj = JsonVal::obj(vec![
            ("ok", JsonVal::Bool(!strict_fail)),
            ("exit_code", JsonVal::i64_val(code as i64)),
            ("command", JsonVal::Str("repair".to_string())),
            ("file", JsonVal::Str(label)),
            ("before", diag_to_json(&before)),
            ("after", diag_to_json(&after)),
            ("welded_vertices", JsonVal::usize_val(welded)),
            ("removed_degenerate_faces", JsonVal::usize_val(deg_rem)),
            ("removed_duplicate_faces", JsonVal::usize_val(dup_rem)),
            ("pruned_fin_faces", JsonVal::usize_val(fin_rem)),
            ("split_vertices", JsonVal::usize_val(split_v)),
            ("flipped_faces", JsonVal::usize_val(flipped)),
            ("content_hash", JsonVal::Str(crate::math::scene_content_hash(&repaired))),
        ]);
        if let Some(op) = out_path {
            obj.obj_push("out", JsonVal::Str(op.display().to_string()));
        }
        if strict_fail {
            obj.obj_push(
                "error",
                JsonVal::Str(format!(
                    "repaired mesh failed --strict watertight/manifold check (WT={} MF={} B={} NM={} NMV={})",
                    after.watertight, after.manifold, after.boundary_edges, after.non_manifold_edges, after.non_manifold_verts
                )),
            );
        }
        write_stdout_line(&obj.to_compact_string());
    } else {
        write_stdout_line(&format!(
            "REPAIR file={label} welded={welded} deg_removed={deg_rem} dup_removed={dup_rem} fins_pruned={fin_rem} split_v={split_v} flipped={flipped} WT={}",
            after.watertight
        ));
        if strict_fail {
            eprintln!(
                "ERR: repaired mesh failed --strict check (WT={} MF={} B={} NM={})",
                after.watertight, after.manifold, after.boundary_edges, after.non_manifold_edges
            );
        }
    }
    if code != EXIT_OK {
        process::exit(code);
    }
}

fn cmd_auto_smooth(args: &[String], as_json: bool) {
    let mut input: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut in_ext: Option<MeshFormat> = None;
    let mut cfg = AutoSmoothConfig::default();
    let mut ascii_stl = false;
    let mut yup_override: Option<bool> = None;

    let mut i = 0usize;
    while i < args.len() {
        let (flag, inline) = split_long_flag(&args[i]);
        match flag {
            "-o" | "--out" => {
                out_path = Some(PathBuf::from(take_val(args, &mut i, inline, flag, "output path", as_json)));
            }
            "--in-format" => {
                let v = take_val(args, &mut i, inline, flag, "glb|obj|stl", as_json);
                in_ext = Some(MeshFormat::parse(&v).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e)));
            }
            "--crease-angle" => {
                cfg.crease_angle_deg =
                    parse_f64_flag(&take_val(args, &mut i, inline, flag, "degrees (0..=180)", as_json), flag, as_json);
            }
            "--no-uv-seams" => {
                cfg.split_uv_seams = false;
                i += 1;
            }
            "--no-material-seams" => {
                cfg.split_material_seams = false;
                i += 1;
            }
            "--no-sharp-edges" => {
                cfg.respect_sharp_edges = false;
                i += 1;
            }
            "--split-verts" => {
                cfg.split_verts = true;
                i += 1;
            }
            "--ascii-stl" => {
                ascii_stl = true;
                i += 1;
            }
            "--yup" => {
                yup_override = Some(true);
                i += 1;
            }
            "--no-yup" => {
                yup_override = Some(false);
                i += 1;
            }
            "--json" => i += 1,
            "-h" | "--help" => {
                print_help_or_schema(as_json);
                return;
            }
            other if other.starts_with('-') && other != "-" => {
                exit_error(as_json, EXIT_ERROR, &format!("unknown flag '{other}' for auto-smooth"));
            }
            pos => {
                if input.is_some() {
                    exit_error(as_json, EXIT_ERROR, &format!("unexpected argument '{pos}' for auto-smooth"));
                }
                input = Some(pos.to_string());
                i += 1;
            }
        }
    }

    let (scene, label, _) = load_input_scene(input.as_deref(), in_ext, yup_override, as_json);
    let (smoothed, reports) =
        auto_smooth_scene(&scene, &cfg).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));

    if let Some(ref op) = out_path {
        check_output_path_collisions(std::slice::from_ref(op))
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
        write_scene_file(&smoothed, op, true, ascii_stl)
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
    }

    let shading_verts: usize = reports.iter().map(|r| r.shading_vertices).sum();
    let hard_edges: usize = reports.iter().map(|r| r.hard_edges).sum();
    let soft_edges: usize = reports.iter().map(|r| r.soft_edges).sum();
    let uv_seams: usize = reports.iter().map(|r| r.uv_seam_edges).sum();
    let mat_seams: usize = reports.iter().map(|r| r.material_seam_edges).sum();
    let crease_edges: usize = reports.iter().map(|r| r.crease_edges).sum();

    if as_json {
        let mut obj = JsonVal::obj(vec![
            ("ok", JsonVal::Bool(true)),
            ("exit_code", JsonVal::i64_val(EXIT_OK as i64)),
            ("command", JsonVal::Str("auto-smooth".to_string())),
            ("file", JsonVal::Str(label)),
            ("crease_angle_deg", JsonVal::num(cfg.crease_angle_deg)),
            ("shading_vertices", JsonVal::usize_val(shading_verts)),
            ("hard_edges", JsonVal::usize_val(hard_edges)),
            ("soft_edges", JsonVal::usize_val(soft_edges)),
            ("uv_seam_edges", JsonVal::usize_val(uv_seams)),
            ("material_seam_edges", JsonVal::usize_val(mat_seams)),
            ("crease_edges", JsonVal::usize_val(crease_edges)),
            ("content_hash", JsonVal::Str(crate::math::scene_content_hash(&smoothed))),
        ]);
        if let Some(op) = out_path {
            obj.obj_push("out", JsonVal::Str(op.display().to_string()));
        }
        write_stdout_line(&obj.to_compact_string());
    } else {
        write_stdout_line(&format!(
            "AUTO-SMOOTH file={label} angle={:.1}deg shading_v={shading_verts} hard={hard_edges} soft={soft_edges} uv_seams={uv_seams} mat_seams={mat_seams}",
            cfg.crease_angle_deg
        ));
    }
}

fn cmd_decimate(args: &[String], as_json: bool) {
    let mut input: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut in_ext: Option<MeshFormat> = None;
    let mut cfg = DecimateConfig::default();
    let mut ascii_stl = false;
    let mut strict = false;
    let mut yup_override: Option<bool> = None;

    let mut i = 0usize;
    while i < args.len() {
        let (flag, inline) = split_long_flag(&args[i]);
        match flag {
            "-o" | "--out" => {
                out_path = Some(PathBuf::from(take_val(args, &mut i, inline, flag, "output path", as_json)));
            }
            "--in-format" => {
                let v = take_val(args, &mut i, inline, flag, "glb|obj|stl", as_json);
                in_ext = Some(MeshFormat::parse(&v).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e)));
            }
            "--target-tris" => {
                let n = parse_usize_flag(&take_val(args, &mut i, inline, flag, "positive integer", as_json), flag, as_json);
                if n == 0 {
                    exit_error(as_json, EXIT_ERROR, "--target-tris must be > 0");
                }
                cfg.target_tris = Some(n);
                cfg.ratio = None;
            }
            "--ratio" => {
                let r = parse_f64_flag(&take_val(args, &mut i, inline, flag, "ratio in (0, 1]", as_json), flag, as_json);
                cfg.ratio = Some(r);
                cfg.target_tris = None;
            }
            "--max-error" => {
                cfg.max_error = Some(parse_f64_flag(&take_val(args, &mut i, inline, flag, "distance", as_json), flag, as_json));
            }
            "--crease-angle" => {
                cfg.crease_angle_deg =
                    parse_f64_flag(&take_val(args, &mut i, inline, flag, "degrees (0..=180)", as_json), flag, as_json);
            }
            "--max-normal-flip" => {
                cfg.max_normal_flip_deg =
                    parse_f64_flag(&take_val(args, &mut i, inline, flag, "degrees (0..=180)", as_json), flag, as_json);
            }
            "--no-preserve-boundary" => {
                cfg.preserve_boundary = false;
                i += 1;
            }
            "--no-preserve-uv-seams" => {
                cfg.preserve_uv_seams = false;
                i += 1;
            }
            "--no-preserve-material-seams" => {
                cfg.preserve_material_seams = false;
                i += 1;
            }
            "--no-preserve-sharp-edges" => {
                cfg.preserve_sharp_edges = false;
                i += 1;
            }
            "--ascii-stl" => {
                ascii_stl = true;
                i += 1;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--yup" => {
                yup_override = Some(true);
                i += 1;
            }
            "--no-yup" => {
                yup_override = Some(false);
                i += 1;
            }
            "--json" => i += 1,
            "-h" | "--help" => {
                print_help_or_schema(as_json);
                return;
            }
            other if other.starts_with('-') && other != "-" => {
                exit_error(as_json, EXIT_ERROR, &format!("unknown flag '{other}' for decimate"));
            }
            pos => {
                if input.is_some() {
                    exit_error(as_json, EXIT_ERROR, &format!("unexpected argument '{pos}' for decimate"));
                }
                input = Some(pos.to_string());
                i += 1;
            }
        }
    }

    let (scene, label, _) = load_input_scene(input.as_deref(), in_ext, yup_override, as_json);
    let (decimated, reports) =
        decimate_scene(&scene, &cfg).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));

    if let Some(ref op) = out_path {
        check_output_path_collisions(std::slice::from_ref(op))
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
        write_scene_file(&decimated, op, true, ascii_stl)
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
    }

    let single_id = is_single_identity_scene(&decimated) && reports.len() == 1;
    let in_verts: usize = if single_id {
        reports[0].input_verts
    } else {
        scene
            .nodes
            .iter()
            .filter_map(|n| n.mesh_index.map(|mi| reports[mi].input_verts))
            .sum()
    };
    let in_tris: usize = if single_id {
        reports[0].input_tris
    } else {
        scene
            .nodes
            .iter()
            .filter_map(|n| n.mesh_index.map(|mi| reports[mi].input_tris))
            .sum()
    };
    let out_verts: usize = if single_id {
        reports[0].output_verts
    } else {
        decimated
            .nodes
            .iter()
            .filter_map(|n| n.mesh_index.map(|mi| reports[mi].output_verts))
            .sum()
    };
    let out_tris: usize = if single_id {
        reports[0].output_tris
    } else {
        decimated
            .nodes
            .iter()
            .filter_map(|n| n.mesh_index.map(|mi| reports[mi].output_tris))
            .sum()
    };
    let collapsed: usize = reports.iter().map(|r| r.collapsed_edges).sum();
    let max_q = reports.iter().map(|r| r.max_quadric_error).fold(0.0f64, f64::max);
    let max_s = reports.iter().map(|r| r.max_surface_error).fold(0.0f64, f64::max);
    let rms_s = reports.iter().map(|r| r.rms_surface_error).fold(0.0f64, f64::max);
    let after = if single_id {
        reports[0].after.clone()
    } else {
        aggregate_scene_diag(&decimated)
    };
    let ratio = if in_tris > 0 { out_tris as f64 / in_tris as f64 } else { 0.0 };
    let strict_fail = strict && !(after.watertight && after.manifold);
    let code = if strict_fail { EXIT_GATE_FAIL } else { EXIT_OK };

    if as_json {
        let mut obj = JsonVal::obj(vec![
            ("ok", JsonVal::Bool(!strict_fail)),
            ("exit_code", JsonVal::i64_val(code as i64)),
            ("command", JsonVal::Str("decimate".to_string())),
            ("file", JsonVal::Str(label)),
            ("input_verts", JsonVal::usize_val(in_verts)),
            ("input_tris", JsonVal::usize_val(in_tris)),
            ("output_verts", JsonVal::usize_val(out_verts)),
            ("output_tris", JsonVal::usize_val(out_tris)),
            ("achieved_ratio", JsonVal::num(ratio)),
            ("collapsed_edges", JsonVal::usize_val(collapsed)),
            ("max_quadric_error", JsonVal::num(max_q)),
            ("max_surface_error", JsonVal::num(max_s)),
            ("rms_surface_error", JsonVal::num(rms_s)),
            ("after", diag_to_json(&after)),
            ("content_hash", JsonVal::Str(crate::math::scene_content_hash(&decimated))),
        ]);
        if let Some(op) = out_path {
            obj.obj_push("out", JsonVal::Str(op.display().to_string()));
        }
        if strict_fail {
            obj.obj_push(
                "error",
                JsonVal::Str(format!(
                    "decimated mesh failed --strict check (WT={} MF={} NM={})",
                    after.watertight, after.manifold, after.non_manifold_edges
                )),
            );
        }
        write_stdout_line(&obj.to_compact_string());
    } else {
        write_stdout_line(&format!(
            "DECIMATE file={label} tris={in_tris}->{out_tris} ({ratio:.3}) collapsed={collapsed} max_q={max_q:.6} max_s={max_s:.6} WT={}",
            after.watertight
        ));
        if strict_fail {
            eprintln!("ERR: decimated mesh failed --strict check");
        }
    }
    if code != EXIT_OK {
        process::exit(code);
    }
}

fn cmd_lod(args: &[String], as_json: bool) {
    let mut input: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut out_fmt = MeshFormat::Glb;
    let mut in_ext: Option<MeshFormat> = None;
    let mut ratios: Option<Vec<f64>> = None;
    let mut targets: Option<Vec<usize>> = None;
    let mut include_lod0 = false;
    let mut dec_cfg = DecimateConfig::default();
    let mut ascii_stl = false;
    let mut strict = false;
    let mut yup_override: Option<bool> = None;

    let mut i = 0usize;
    while i < args.len() {
        let (flag, inline) = split_long_flag(&args[i]);
        match flag {
            "--out-dir" => {
                out_dir = Some(PathBuf::from(take_val(args, &mut i, inline, flag, "directory path", as_json)));
            }
            "--format" => {
                let v = take_val(args, &mut i, inline, flag, "glb|obj|stl", as_json);
                out_fmt = MeshFormat::parse(&v).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
            }
            "--in-format" => {
                let v = take_val(args, &mut i, inline, flag, "glb|obj|stl", as_json);
                in_ext = Some(MeshFormat::parse(&v).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e)));
            }
            "--ratios" => {
                let raw = take_val(args, &mut i, inline, flag, "comma-separated ratios", as_json);
                let vals: Vec<f64> = raw
                    .split(',')
                    .map(|p| parse_f64_flag(p.trim(), flag, as_json))
                    .collect();
                ratios = Some(vals);
                targets = None;
            }
            "--targets" => {
                let raw = take_val(args, &mut i, inline, flag, "comma-separated integers", as_json);
                let vals: Vec<usize> = raw
                    .split(',')
                    .map(|p| parse_usize_flag(p.trim(), flag, as_json))
                    .collect();
                targets = Some(vals);
                ratios = None;
            }
            "--include-lod0" => {
                include_lod0 = true;
                i += 1;
            }
            "--crease-angle" => {
                dec_cfg.crease_angle_deg =
                    parse_f64_flag(&take_val(args, &mut i, inline, flag, "degrees", as_json), flag, as_json);
            }
            "--ascii-stl" => {
                ascii_stl = true;
                i += 1;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--yup" => {
                yup_override = Some(true);
                i += 1;
            }
            "--no-yup" => {
                yup_override = Some(false);
                i += 1;
            }
            "--json" => i += 1,
            "-h" | "--help" => {
                print_help_or_schema(as_json);
                return;
            }
            other if other.starts_with('-') && other != "-" => {
                exit_error(as_json, EXIT_ERROR, &format!("unknown flag '{other}' for lod"));
            }
            pos => {
                if input.is_some() {
                    exit_error(as_json, EXIT_ERROR, &format!("unexpected argument '{pos}' for lod"));
                }
                input = Some(pos.to_string());
                i += 1;
            }
        }
    }

    let spec = if let Some(t) = targets {
        LodTargetSpec::Targets(t)
    } else if let Some(r) = ratios {
        LodTargetSpec::Ratios(r)
    } else {
        LodTargetSpec::Ratios(vec![0.5, 0.25, 0.125])
    };
    let lod_cfg = LodConfig {
        levels: spec,
        include_lod0,
        decimate_base: dec_cfg,
    };

    let (scene, label, _) = load_input_scene(input.as_deref(), in_ext, yup_override, as_json);
    let (lod_scenes, report) =
        generate_scene_lods(&scene, &lod_cfg).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));

    let mut written_paths: Vec<Option<PathBuf>> = vec![None; lod_scenes.len()];
    if let Some(ref dir) = out_dir {
        let mut all_paths: Vec<PathBuf> = Vec::with_capacity(lod_scenes.len() + 1);
        for (li, _) in &lod_scenes {
            all_paths.push(dir.join(format!("lod{li}.{}", out_fmt.as_str())));
        }
        let manifest_path = dir.join("lod_manifest.json");
        all_paths.push(manifest_path.clone());
        check_output_path_collisions(&all_paths)
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
        std::fs::create_dir_all(dir)
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &format!("create dir {}: {e}", dir.display())));
        for (idx, (li, sc)) in lod_scenes.iter().enumerate() {
            let p = dir.join(format!("lod{li}.{}", out_fmt.as_str()));
            write_scene_file(sc, &p, true, ascii_stl)
                .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
            written_paths[idx] = Some(p);
        }
    }

    let strict_fail = strict && report.levels.iter().any(|l| !(l.manifold.watertight && l.manifold.manifold));
    let code = if strict_fail { EXIT_GATE_FAIL } else { EXIT_OK };

    let levels_json: Vec<JsonVal> = report
        .levels
        .iter()
        .enumerate()
        .map(|(idx, lv)| {
            let mut m = JsonVal::obj(vec![
                ("level", JsonVal::usize_val(lv.level)),
                ("input_tris", JsonVal::usize_val(lv.input_tris)),
                ("output_tris", JsonVal::usize_val(lv.output_tris)),
                ("output_verts", JsonVal::usize_val(lv.output_verts)),
                ("target_tris", JsonVal::usize_val(lv.target_tris)),
                ("achieved_ratio", JsonVal::num(lv.achieved_ratio)),
                ("max_quadric_error", JsonVal::num(lv.max_quadric_error)),
                ("max_surface_error", JsonVal::num(lv.max_surface_error)),
                ("rms_surface_error", JsonVal::num(lv.rms_surface_error)),
                ("watertight", JsonVal::Bool(lv.manifold.watertight)),
                ("manifold", JsonVal::Bool(lv.manifold.manifold)),
                ("content_hash", JsonVal::Str(lv.content_hash.clone())),
            ]);
            if let Some(ref p) = written_paths[idx] {
                m.obj_push("path", JsonVal::Str(p.display().to_string()));
            }
            m
        })
        .collect();

    let mut payload = JsonVal::obj(vec![
        ("ok", JsonVal::Bool(!strict_fail)),
        ("exit_code", JsonVal::i64_val(code as i64)),
        ("command", JsonVal::Str("lod".to_string())),
        ("file", JsonVal::Str(label.clone())),
        ("source_verts", JsonVal::usize_val(report.source_verts)),
        ("source_tris", JsonVal::usize_val(report.source_tris)),
        ("levels", JsonVal::Arr(levels_json)),
    ]);
    if strict_fail {
        payload.obj_push("error", JsonVal::Str("one or more LOD levels failed --strict watertight/manifold check".to_string()));
    }
    if let Some(ref dir) = out_dir {
        let mp = dir.join("lod_manifest.json");
        std::fs::write(&mp, payload.to_pretty_string())
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &format!("write {}: {e}", mp.display())));
        payload.obj_push("manifest", JsonVal::Str(mp.display().to_string()));
    }

    if as_json {
        write_stdout_line(&payload.to_compact_string());
    } else {
        write_stdout_line(&format!("LOD file={label} src_tris={} levels={}", report.source_tris, report.levels.len()));
        for lv in &report.levels {
            write_stdout_line(&format!(
                "- LOD{}: tris={} ratio={:.3} max_q={:.6} max_s={:.6} WT={} hash={}",
                lv.level, lv.output_tris, lv.achieved_ratio, lv.max_quadric_error, lv.max_surface_error, lv.manifold.watertight, lv.content_hash
            ));
        }
    }
    if code != EXIT_OK {
        process::exit(code);
    }
}

fn cmd_hulls(args: &[String], as_json: bool) {
    let mut input: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut combined_out: Option<PathBuf> = None;
    let mut in_ext: Option<MeshFormat> = None;
    let mut cfg = AcdConfig::default();
    let mut ascii_stl = false;
    let mut strict = false;
    let mut yup_override: Option<bool> = None;

    let mut i = 0usize;
    while i < args.len() {
        let (flag, inline) = split_long_flag(&args[i]);
        match flag {
            "-o" | "--out" => {
                out_path = Some(PathBuf::from(take_val(args, &mut i, inline, flag, "output path", as_json)));
            }
            "--combined-out" => {
                combined_out = Some(PathBuf::from(take_val(args, &mut i, inline, flag, ".glb output path", as_json)));
            }
            "--in-format" => {
                let v = take_val(args, &mut i, inline, flag, "glb|obj|stl", as_json);
                in_ext = Some(MeshFormat::parse(&v).unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e)));
            }
            "--max-hulls" => {
                cfg.max_hulls = parse_usize_flag(&take_val(args, &mut i, inline, flag, "positive integer", as_json), flag, as_json);
            }
            "--concavity" => {
                cfg.concavity = parse_f64_flag(&take_val(args, &mut i, inline, flag, "threshold >= 0", as_json), flag, as_json);
            }
            "--max-vertices-per-hull" => {
                cfg.max_vertices_per_hull = parse_usize_flag(&take_val(args, &mut i, inline, flag, "integer >= 4", as_json), flag, as_json);
            }
            "--collider-prefix" => {
                cfg.collider_prefix = take_val(args, &mut i, inline, flag, "prefix string", as_json);
            }
            "--ascii-stl" => {
                ascii_stl = true;
                i += 1;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--yup" => {
                yup_override = Some(true);
                i += 1;
            }
            "--no-yup" => {
                yup_override = Some(false);
                i += 1;
            }
            "--json" => i += 1,
            "-h" | "--help" => {
                print_help_or_schema(as_json);
                return;
            }
            other if other.starts_with('-') && other != "-" => {
                exit_error(as_json, EXIT_ERROR, &format!("unknown flag '{other}' for hulls"));
            }
            pos => {
                if input.is_some() {
                    exit_error(as_json, EXIT_ERROR, &format!("unexpected argument '{pos}' for hulls"));
                }
                input = Some(pos.to_string());
                i += 1;
            }
        }
    }

    let mut check_paths: Vec<PathBuf> = Vec::new();
    if let Some(ref p) = out_path {
        check_paths.push(p.clone());
    }
    if let Some(ref p) = combined_out {
        check_paths.push(p.clone());
    }
    if !check_paths.is_empty() {
        check_output_path_collisions(&check_paths)
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
    }

    let (scene, label, _) = load_input_scene(input.as_deref(), in_ext, yup_override, as_json);
    let merged = flatten_scene_to_mesh(&scene);
    let report = decompose_convex(&merged, &cfg)
        .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));

    if let Some(ref op) = out_path {
        let hull_scene = hulls_to_scene(&report.hulls, scene.unit);
        write_scene_file(&hull_scene, op, true, ascii_stl)
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
    }
    if let Some(ref cp) = combined_out {
        let fmt = MeshFormat::from_path(cp)
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
        if fmt != MeshFormat::Glb {
            exit_error(as_json, EXIT_ERROR, "--combined-out requires a .glb output path");
        }
        let combined = embed_colliders_in_scene(&scene, &report.hulls);
        write_scene_file(&combined, cp, true, false)
            .unwrap_or_else(|e| exit_error(as_json, EXIT_ERROR, &e));
    }

    let _ = strict; // Convexity validation is always enforced as exit 2 on failure.
    let ok = report.all_convex_valid;
    let code = if ok { EXIT_OK } else { EXIT_GATE_FAIL };

    if as_json {
        let hulls_json: Vec<JsonVal> = report
            .hulls
            .iter()
            .map(|h| {
                JsonVal::obj(vec![
                    ("index", JsonVal::usize_val(h.index)),
                    ("name", JsonVal::Str(h.name.clone())),
                    ("verts", JsonVal::usize_val(h.verts)),
                    ("tris", JsonVal::usize_val(h.tris)),
                    ("volume", JsonVal::num(h.volume)),
                    ("is_convex", JsonVal::Bool(h.convexity.is_convex)),
                    ("watertight", JsonVal::Bool(h.convexity.manifold_diag.watertight)),
                    ("manifold", JsonVal::Bool(h.convexity.manifold_diag.manifold)),
                    ("outward_oriented", JsonVal::Bool(h.convexity.manifold_diag.outward_oriented)),
                    ("max_plane_violation", JsonVal::num(h.convexity.max_plane_violation)),
                    ("content_hash", JsonVal::Str(h.content_hash.clone())),
                ])
            })
            .collect();
        let mut obj = JsonVal::obj(vec![
            ("ok", JsonVal::Bool(ok)),
            ("exit_code", JsonVal::i64_val(code as i64)),
            ("command", JsonVal::Str("hulls".to_string())),
            ("file", JsonVal::Str(label)),
            ("hull_count", JsonVal::usize_val(report.hulls.len())),
            ("source_verts", JsonVal::usize_val(report.source_verts)),
            ("source_tris", JsonVal::usize_val(report.source_tris)),
            ("source_volume", JsonVal::num(report.source_volume)),
            ("convex_hull_volume", JsonVal::num(report.convex_hull_volume)),
            ("total_hull_volume", JsonVal::num(report.total_hull_volume)),
            ("max_final_concavity", JsonVal::num(report.max_final_concavity)),
            ("all_convex_valid", JsonVal::Bool(report.all_convex_valid)),
            ("hulls", JsonVal::Arr(hulls_json)),
        ]);
        if let Some(op) = out_path {
            obj.obj_push("out", JsonVal::Str(op.display().to_string()));
        }
        if let Some(cp) = combined_out {
            obj.obj_push("combined_out", JsonVal::Str(cp.display().to_string()));
        }
        if !ok {
            obj.obj_push("error", JsonVal::Str("one or more convex collision hulls failed convexity/manifold verification".to_string()));
        }
        write_stdout_line(&obj.to_compact_string());
    } else {
        write_stdout_line(&format!(
            "HULLS file={label} count={} src_vol={:.4} hull_vol={:.4} acd_vol={:.4} max_conc={:.4} valid={}",
            report.hulls.len(),
            report.source_volume,
            report.convex_hull_volume,
            report.total_hull_volume,
            report.max_final_concavity,
            report.all_convex_valid
        ));
    }
    if code != EXIT_OK {
        process::exit(code);
    }
}

/// CLI entrypoint invoked by `src/main.rs`.
pub fn run() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let as_json = has_json_flag(&args);
    let _ = mesh_content_hash;

    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_help_or_schema(as_json);
        return;
    }

    match args[0].as_str() {
        "schema" => {
            for a in &args[1..] {
                match a.as_str() {
                    "--json" => {}
                    "-h" | "--help" => {
                        print_help_or_schema(as_json);
                        return;
                    }
                    other => exit_error(as_json, EXIT_ERROR, &format!("unknown argument '{other}' for schema")),
                }
            }
            let s = schema_json();
            if as_json {
                write_stdout_line(&s.to_compact_string());
            } else {
                write_stdout_line(&s.to_pretty_string());
            }
        }
        "version" | "--version" | "-V" => {
            for a in &args[1..] {
                match a.as_str() {
                    "--json" => {}
                    "-h" | "--help" => {
                        print_help_or_schema(as_json);
                        return;
                    }
                    other => exit_error(as_json, EXIT_ERROR, &format!("unknown argument '{other}' for version")),
                }
            }
            if as_json {
                let v = JsonVal::obj(vec![
                    ("ok", JsonVal::Bool(true)),
                    ("exit_code", JsonVal::i64_val(EXIT_OK as i64)),
                    ("tool", JsonVal::Str("mmcad-mesh".to_string())),
                    ("version", JsonVal::Str(VERSION.to_string())),
                    ("license", JsonVal::Str("MIT".to_string())),
                ]);
                write_stdout_line(&v.to_compact_string());
            } else {
                write_stdout_line(&format!("mmcad-mesh {VERSION}"));
            }
        }
        "inspect" => cmd_inspect(&args[1..], as_json),
        "repair" => cmd_repair(&args[1..], as_json),
        "auto-smooth" | "autosmooth" => cmd_auto_smooth(&args[1..], as_json),
        "decimate" => cmd_decimate(&args[1..], as_json),
        "lod" => cmd_lod(&args[1..], as_json),
        "hulls" => cmd_hulls(&args[1..], as_json),
        other => exit_error(
            as_json,
            EXIT_ERROR,
            &format!("unknown subcommand '{other}'. Run `mmcad-mesh --help`."),
        ),
    }
}

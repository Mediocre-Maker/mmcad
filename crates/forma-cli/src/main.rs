//! forma: Unix-composable headless 3D modeling CLI for LLM agents.
//!
//! Usage:
//!   forma eval [--dialect pipe|compact] [--strict] [--json] [--out FILE] [SCRIPT_FILE | -]
//!   forma spec [--dialect pipe|compact]
//!   forma version

use forma_core::{check_printability, parse_bed_mm, LengthUnit, PrintCheckConfig, Scene};
use forma_lang::{eval_script, spec_topic, Dialect, SPEC_COMPACT, SPEC_PIPE, SPEC_PIPE_GBNF};
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::{self, Command};

fn print_help() {
    println!(
        "forma 0.4.1 — ultra-fast, headless, watertight, LLM-native 3D modeling engine\n\
         \n\
         USAGE:\n\
           forma eval [--dialect pipe|compact] [--strict|--no-strict] [--unit mm|cm|m|in] [--print-check] [--min-wall MM] [--max-overhang DEG] [--bed WxDxH] [--json] [--out path.(glb|obj|stl|3mf|step|blend)] [--render preview.png] [--draw blueprint.svg] [file|-]\n\
           forma render [--size 512] --out preview.png [file|-]\n\
           forma draw --out blueprint.svg [file|-]\n\
           forma spec [--dialect pipe|compact] [--gbnf]\n\
           forma --help\n\
         \n\
         Reads modeling commands from file or stdin, runs automatic topological invariant checks,\n\
         optionally enforces 3D-printing DFM checks (--print-check), and exports unit-accurate CAD/meshes."
    );
}

fn export_with_blend_bridge(scene: &Scene, out: &PathBuf) -> Result<(), String> {
    let ext = out
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    if ext == "blend" {
        let tmp_glb = out.with_extension("tmp_forma.glb");
        scene.export(&tmp_glb, None).map_err(|e| e.to_string())?;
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
    } else {
        scene.export(out, None).map(|_| ()).map_err(|e| e.to_string())
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_help();
        return;
    }

    match args[0].as_str() {
        "version" | "--version" | "-V" => {
            println!("forma 0.4.1");
            return;
        }
        "spec" => {
            let mut dialect = Dialect::Pipe;
            let mut gbnf = false;
            let mut topic: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                if (args[i] == "--dialect" || args[i] == "-d") && i + 1 < args.len() {
                    dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    });
                    i += 2;
                } else if (args[i] == "--topic" || args[i] == "-t") && i + 1 < args.len() {
                    topic = Some(args[i + 1].clone());
                    i += 2;
                } else if args[i] == "--gbnf" {
                    gbnf = true;
                    i += 1;
                } else if !args[i].starts_with('-') && topic.is_none() {
                    topic = Some(args[i].clone());
                    i += 1;
                } else {
                    i += 1;
                }
            }
            if let Some(t) = topic {
                match spec_topic(&t) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    }
                }
            } else if gbnf {
                println!("{SPEC_PIPE_GBNF}");
            } else {
                println!(
                    "{}",
                    match dialect {
                        Dialect::Pipe => SPEC_PIPE,
                        Dialect::Compact => SPEC_COMPACT,
                    }
                );
            }
            return;
        }
        "eval" | "render" | "draw" => {}
        other => {
            eprintln!("ERR: unknown subcommand '{other}'. Run `forma --help`.");
            process::exit(2);
        }
    }

    let is_render_cmd = args[0] == "render";
    let is_draw_cmd = args[0] == "draw";
    let mut dialect = Dialect::Pipe;
    let mut strict = true;
    let mut as_json = false;
    let mut export_scene = false;
    let mut cli_unit: Option<LengthUnit> = None;
    let mut print_check = false;
    let mut min_wall_mm: f64 = 0.8;
    let mut max_overhang_deg: f64 = 45.0;
    let mut bed_mm: Option<[f64; 3]> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut render_path: Option<PathBuf> = None;
    let mut draw_path: Option<PathBuf> = None;
    let mut render_size: usize = 512;
    let mut in_file: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dialect" | "-d" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --dialect requires value (pipe|compact)");
                    process::exit(2);
                }
                dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--unit" | "-u" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --unit requires value (mm|cm|m|in)");
                    process::exit(2);
                }
                cli_unit = Some(LengthUnit::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                }));
                i += 2;
            }
            "--print-check" => {
                print_check = true;
                i += 1;
            }
            "--min-wall" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --min-wall requires thickness in mm");
                    process::exit(2);
                }
                min_wall_mm = args[i + 1].parse().unwrap_or(f64::NAN);
                if !min_wall_mm.is_finite() || min_wall_mm <= 0.0 {
                    eprintln!("ERR: --min-wall must be a finite positive number (mm)");
                    process::exit(2);
                }
                i += 2;
            }
            "--max-overhang" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --max-overhang requires angle in degrees (0..90)");
                    process::exit(2);
                }
                max_overhang_deg = args[i + 1].parse().unwrap_or(f64::NAN);
                if !max_overhang_deg.is_finite() || max_overhang_deg <= 0.0 || max_overhang_deg >= 90.0 {
                    eprintln!("ERR: --max-overhang must be between 0 and 90 degrees");
                    process::exit(2);
                }
                i += 2;
            }
            "--bed" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --bed requires WxDxH in mm");
                    process::exit(2);
                }
                bed_mm = Some(parse_bed_mm(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                }));
                i += 2;
            }
            "--out" | "-o" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --out requires path");
                    process::exit(2);
                }
                if is_render_cmd {
                    render_path = Some(PathBuf::from(&args[i + 1]));
                } else if is_draw_cmd {
                    draw_path = Some(PathBuf::from(&args[i + 1]));
                } else {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                }
                i += 2;
            }
            "--render" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --render requires PNG path");
                    process::exit(2);
                }
                render_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--draw" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --draw requires SVG path");
                    process::exit(2);
                }
                draw_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--size" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --size requires pixel integer");
                    process::exit(2);
                }
                render_size = args[i + 1].parse().unwrap_or(512);
                i += 2;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--no-strict" => {
                strict = false;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--scene" => {
                export_scene = true;
                i += 1;
            }
            arg => {
                in_file = Some(arg.to_string());
                i += 1;
            }
        }
    }

    let src = match in_file.as_deref() {
        None | Some("-") => {
            let mut buf = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut buf) {
                eprintln!("ERR: stdin read failed: {e}");
                process::exit(1);
            }
            buf
        }
        Some(path) => match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("ERR: cannot read '{path}': {e}");
                process::exit(1);
            }
        },
    };

    let mut scene = Scene::new();
    scene.strict_manifold = strict;
    scene.unit = cli_unit.unwrap_or(LengthUnit::Mm);

    match eval_script(&mut scene, dialect, &src) {
        Ok(mut obs) => {
            if let Some(u) = cli_unit {
                if obs.unit != u {
                    let old_tok = format!("unit={}", obs.unit);
                    let new_tok = format!("unit={u}");
                    obs.text = obs.text.replacen(&old_tok, &new_tok, 1);
                    scene.unit = u;
                    obs.unit = u;
                }
            }
            if let Some(ref out) = out_path {
                if export_scene {
                    match scene.export_scene_glb_bytes(true) {
                        Ok(bytes) => {
                            if let Err(e) = std::fs::write(out, bytes) {
                                eprintln!("ERR: scene export failed: {e}");
                                process::exit(1);
                            }
                        }
                        Err(e) => {
                            eprintln!("ERR: scene export failed: {e}");
                            process::exit(1);
                        }
                    }
                } else if let Err(e) = export_with_blend_bridge(&scene, out) {
                    eprintln!("ERR: export failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref png) = render_path {
                if let Err(e) = scene.render_preview(png, None, render_size) {
                    eprintln!("ERR: render failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref svg) = draw_path {
                if let Err(e) = scene.export_blueprint_svg(svg, None) {
                    eprintln!("ERR: draw failed: {e}");
                    process::exit(1);
                }
            }

            let dfm_report = if print_check {
                let mesh_res = if export_scene {
                    scene.all_parts_merged()
                } else {
                    scene.merged_mesh(None)
                };
                let mesh = match mesh_res {
                    Ok(m) => m,
                    Err(e) => {
                        if as_json {
                            println!("{}", serde_json::json!({ "ok": false, "error": e.to_string() }));
                        } else {
                            eprintln!("ERR: {e}");
                        }
                        process::exit(1);
                    }
                };
                let cfg = PrintCheckConfig {
                    unit: scene.unit,
                    min_wall_mm,
                    max_overhang_deg,
                    bed_mm,
                };
                Some(check_printability(&mesh, &cfg))
            } else {
                None
            };

            if as_json {
                if let Some(ref dfm) = dfm_report {
                    let mut val = serde_json::to_value(&obs).unwrap();
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert("ok".into(), serde_json::json!(obs.ok && dfm.pass));
                        obj.insert("print_check".into(), serde_json::to_value(dfm).unwrap());
                    }
                    println!("{}", serde_json::to_string(&val).unwrap());
                } else {
                    println!("{}", serde_json::to_string(&obs).unwrap());
                }
            } else {
                println!("{}", obs.text);
                if let Some(ref dfm) = dfm_report {
                    println!("{}", dfm.summary_text());
                }
            }

            if strict && !obs.ok {
                process::exit(3);
            }
            if let Some(ref dfm) = dfm_report {
                if !dfm.pass {
                    process::exit(4);
                }
            }
        }
        Err(e) => {
            if as_json {
                println!("{}", serde_json::json!({ "ok": false, "error": e }));
            } else {
                eprintln!("ERR: {e}");
            }
            process::exit(1);
        }
    }
}

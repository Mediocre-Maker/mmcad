//! `mmcad compare` (cargo feature `compare`, off by default).

use super::{exit_error, split_long_flag, take_val, EXIT_ERROR, EXIT_OK};
use serde_json::{json, Value};
use std::path::Path;
use std::process;

pub const USAGE: &str =
    "compare <model.glb> --ref <ref.glb> --views <views.json> [--limits <limits.json>] [--overlay DIR] [--json]";

pub fn takes_value(flag: &str) -> bool {
    matches!(flag, "--ref" | "--views" | "--limits" | "--overlay")
}

/// Entry for `mmcad schema --json`.
pub fn schema() -> Value {
    json!({
        "name": "compare",
        "summary": "Compare a .glb with a reference .glb as region maps from several orthographic views (opt-in build feature).",
        "args": [{ "name": "file", "description": "Model under test (.glb).", "required": true }],
        "flags": [
            { "name": "--ref", "type": "path", "required": true, "description": "Reference .glb; it also sets the shared frame." },
            { "name": "--views", "type": "path", "required": true, "description": "JSON file with cameras, regions and the measure." },
            { "name": "--limits", "type": "path", "description": "JSON file with limits and waivers (exit 2 on failure)." },
            { "name": "--overlay", "type": "path", "description": "Directory for one overlay PNG per view." },
            { "name": "--json", "type": "boolean", "default": false, "description": "Emit exactly one valid JSON object on stdout." }
        ],
        "examples": ["mmcad compare model.glb --ref ref.glb --views views.json --limits limits.json --overlay out --json"]
    })
}

fn show(v: &Value) -> String {
    match v {
        Value::Null => "-".into(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn print_text(json: &Value, bin: &str) {
    println!("{bin} compare: {}", if json["ok"] == true { "ok" } else { "FAILED" });
    for (name, v) in json["views"].as_object().into_iter().flatten() {
        println!(
            "- {name}: iou={}% outline mean={}% max={}% at {} width={}% at height {}%{}",
            show(&v["iou"]["figure"]),
            show(&v["outline_mean"]),
            show(&v["outline_max"]["value"]),
            show(&v["outline_max"]["px"]),
            show(&v["width_max"]["value"]),
            show(&v["width_max"]["height"]),
            if v["clipped"] == true { " (clipped by the image)" } else { "" },
        );
        for (pair, g) in v["inner"].as_object().into_iter().flatten() {
            println!("    {pair}: mean={}% max={}% at {}", show(&g["mean"]), show(&g["max"]), show(&g["px"]));
        }
    }
    for key in ["violations", "unmeasured", "waived", "unused_waivers", "not_visible"] {
        for e in json[key].as_array().into_iter().flatten() {
            println!("{key}: {e}");
        }
    }
    for side in ["reference", "model"] {
        let names = json["unmapped"][side].as_array().map_or(&[][..], Vec::as_slice);
        if !names.is_empty() {
            println!("unmapped in {side} (region 'other'): {}", names.iter().map(show).collect::<Vec<_>>().join(", "));
        }
    }
}

#[cold]
pub fn run(args: &[String], bin: &str, as_json: bool) {
    let fail = |msg: &str| -> ! { exit_error(as_json, EXIT_ERROR, msg) };
    let mut model: Option<String> = None;
    let [mut reference, mut views, mut limits, mut overlay] = [const { None::<String> }; 4];
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_long_flag(&args[i]);
        let slot = match flag {
            "--ref" => &mut reference,
            "--views" => &mut views,
            "--limits" => &mut limits,
            "--overlay" => &mut overlay,
            "--json" if inline.is_none() => {
                i += 1;
                continue;
            }
            "-h" | "--help" => {
                println!("USAGE:\n  {bin} {USAGE}");
                return;
            }
            f if f.starts_with('-') => fail(&format!("unknown argument '{f}' for compare")),
            _ if model.is_none() => {
                model = Some(args[i].clone());
                i += 1;
                continue;
            }
            extra => fail(&format!("compare takes one model file, unexpected '{extra}'")),
        };
        if slot.is_some() {
            fail(&format!("{flag} was given twice"));
        }
        *slot = Some(take_val(args, &mut i, inline, flag, "a path", as_json));
    }
    let need = |v: Option<String>, what: &str| v.unwrap_or_else(|| fail(&format!("compare needs {what}")));
    let model = need(model, "a model file (.glb)");
    let reference = need(reference, "--ref <ref.glb>");
    let views = need(views, "--views <views.json>");

    let bytes = |p: &str| std::fs::read(p).unwrap_or_else(|e| fail(&format!("cannot read '{p}': {e}")));
    let text = |p: &str| std::fs::read_to_string(p).unwrap_or_else(|e| fail(&format!("cannot read '{p}': {e}")));
    let limits = limits.as_deref().map(text);
    let (model, reference, views) = (bytes(&model), bytes(&reference), text(&views));
    let mut report = mmcad_render::compare(&model, &reference, &views, limits.as_deref(), overlay.is_some())
        .unwrap_or_else(|e| fail(&e));

    if let Some(dir) = overlay {
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| fail(&format!("cannot create '{dir}': {e}")));
        let mut written = Vec::new();
        for (name, png) in &report.overlays {
            let path = Path::new(&dir).join(format!("{name}.png"));
            std::fs::write(&path, png).unwrap_or_else(|e| fail(&format!("cannot write '{}': {e}", path.display())));
            written.push(path.to_string_lossy().into_owned());
        }
        report.json["overlays"] = json!(written);
    }
    if as_json {
        println!("{}", report.json);
    } else {
        print_text(&report.json, bin);
    }
    if report.exit_code != EXIT_OK {
        process::exit(report.exit_code);
    }
}

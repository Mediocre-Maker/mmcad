//! `mmcad compare` (cargo feature `compare`, off by default).

use super::{exit_error, out_println, split_long_flag, take_val, EXIT_ERROR, EXIT_OK};
use serde_json::{json, Value};
use std::path::Path;
use std::process;

pub const USAGE: &str =
    "compare <model.glb> [--ref <ref.glb>] --views <views.json> [--limits <limits.json>] [--overlay DIR] [--labels DIR] [--json]";

pub fn takes_value(flag: &str) -> bool {
    matches!(flag, "--ref" | "--views" | "--limits" | "--overlay" | "--labels")
}

/// Entry for `mmcad schema --json`.
pub fn schema() -> Value {
    json!({
        "name": "compare",
        "summary": "Compare a .glb with a reference .glb or label pictures as region maps from several orthographic views, and find jumps while it turns (opt-in build feature).",
        "args": [{ "name": "file", "description": "Model under test (.glb).", "required": true }],
        "flags": [
            { "name": "--ref", "type": "path", "description": "Reference .glb; it also sets the shared frame. Not needed if every view names a picture, or for a sweep alone." },
            { "name": "--views", "type": "path", "required": true, "description": "JSON file with cameras, regions, the measure, morph weights and the sweep. Pictures are looked up next to it." },
            { "name": "--limits", "type": "path", "description": "JSON file with limits and waivers (exit 2 on failure)." },
            { "name": "--overlay", "type": "path", "description": "Directory for one overlay PNG per view." },
            { "name": "--labels", "type": "path", "description": "Directory for one PNG per view that shows the model in the region colours." },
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

/// Steps without a visible change that the text lists one by one.
const MAX_UNSEEN: usize = 20;

fn print_text(json: &Value, bin: &str) {
    out_println!("{bin} compare: {}", if json["ok"] == true { "ok" } else { "FAILED" });
    for (name, v) in json["views"].as_object().into_iter().flatten() {
        out_println!(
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
            out_println!("    {pair}: mean={}% max={}% at {}", show(&g["mean"]), show(&g["max"]), show(&g["px"]));
        }
    }
    let by = |j: &Value| {
        let names = |key: &str| j[key].as_array().into_iter().flatten().map(show).collect::<Vec<_>>().join(", ");
        let list = [("parts", names("parts")), ("morphs", names("morphs"))];
        list.iter().filter(|(_, n)| !n.is_empty()).map(|(key, n)| format!(", {key}: {n}")).collect::<String>()
    };
    if let Some(jumps) = json["sweep"]["jumps"].as_array() {
        out_println!("- sweep: {} jumps from {} to {} degrees", jumps.len(), json["sweep"]["from"], json["sweep"]["to"]);
        for j in jumps {
            out_println!(
                "    {} -> {}: {}% of a cell at {} (usual {}%), {} cells, {}{}",
                j["from"], j["to"], j["changed"], j["px"], j["usual"], j["cells"], j["materials"], by(j)
            );
        }
        let unseen = json["sweep"]["unseen"].as_array().map_or(&[][..], Vec::as_slice);
        if !unseen.is_empty() {
            out_println!("    not visible in the image, steps in which a part switches or a morph jumps: {}", unseen.len());
        }
        for j in unseen.iter().take(MAX_UNSEEN) {
            out_println!("        {} -> {}{}", j["from"], j["to"], by(j));
        }
        if unseen.len() > MAX_UNSEEN {
            out_println!("        ... (all of them with --json)");
        }
        for range in json["sweep"]["clipped"].as_array().into_iter().flatten() {
            out_println!("    the model leaves the image from {} to {} degrees", range[0], range[1]);
        }
    }
    for key in ["violations", "unmeasured", "waived", "unused_waivers", "not_visible"] {
        for e in json[key].as_array().into_iter().flatten() {
            out_println!("{key}: {e}");
        }
    }
    for side in ["reference", "model"] {
        let names = json["unmapped"][side].as_array().map_or(&[][..], Vec::as_slice);
        if !names.is_empty() {
            out_println!("unmapped in {side} (region 'other'): {}", names.iter().map(show).collect::<Vec<_>>().join(", "));
        }
        let names = json["not_found"][side].as_array().map_or(&[][..], Vec::as_slice);
        if !names.is_empty() {
            out_println!("not found in {side} ('hidden' or 'morphs'): {}", names.iter().map(show).collect::<Vec<_>>().join(", "));
        }
    }
}

#[cold]
pub fn run(args: &[String], bin: &str, as_json: bool) {
    let fail = |msg: &str| -> ! { exit_error(as_json, EXIT_ERROR, msg) };
    let mut model: Option<String> = None;
    let [mut reference, mut views, mut limits, mut overlay, mut labels] = [const { None::<String> }; 5];
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_long_flag(&args[i]);
        let slot = match flag {
            "--ref" => &mut reference,
            "--views" => &mut views,
            "--limits" => &mut limits,
            "--overlay" => &mut overlay,
            "--labels" => &mut labels,
            "--json" if inline.is_none() => {
                i += 1;
                continue;
            }
            "-h" | "--help" => {
                if as_json {
                    out_println!("{}", serde_json::to_string(&schema()).unwrap());
                } else {
                    out_println!("USAGE:\n  {bin} {USAGE}");
                }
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
    let views_path = need(views, "--views <views.json>");

    const MAX_COMPARE_BIN_BYTES: usize = 256 * 1024 * 1024;
    const MAX_COMPARE_JSON_BYTES: usize = 32 * 1024 * 1024;
    let bytes = |p: &str| {
        mmcad_core::import::read_file_bounded(Path::new(p), MAX_COMPARE_BIN_BYTES, "compare input")
            .unwrap_or_else(|e| fail(&format!("cannot read '{p}': {e}")))
    };
    let text = |p: &str| {
        let raw = mmcad_core::import::read_file_bounded(
            Path::new(p),
            MAX_COMPARE_JSON_BYTES,
            "compare JSON",
        )
        .unwrap_or_else(|e| fail(&format!("cannot read '{p}': {e}")));
        String::from_utf8(raw).unwrap_or_else(|e| fail(&format!("invalid UTF-8 in '{p}': {e}")))
    };
    let limits = limits.as_deref().map(text);
    let (model, reference, views) = (bytes(&model), reference.as_deref().map(bytes), text(&views_path));
    let folder = Path::new(&views_path).parent().unwrap_or(Path::new(""));
    let names = mmcad_render::pictures(&views).unwrap_or_else(|e| fail(&e));
    let read = |name: String| {
        let data = bytes(&folder.join(&name).to_string_lossy());
        (name, data)
    };
    let pictures: Vec<_> = names.into_iter().map(read).collect();
    let mut report = mmcad_render::compare(&mmcad_render::Job {
        model: &model,
        reference: reference.as_deref(),
        pictures: &pictures,
        views: &views,
        limits: limits.as_deref(),
        overlays: overlay.is_some(),
        labels: labels.is_some(),
    })
    .unwrap_or_else(|e| fail(&e));

    let save = |dir: String, images: &[(String, Vec<u8>)]| {
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| fail(&format!("cannot create '{dir}': {e}")));
        let write = |(name, png): &(String, Vec<u8>)| {
            let path = Path::new(&dir).join(format!("{name}.png"));
            std::fs::write(&path, png).unwrap_or_else(|e| fail(&format!("cannot write '{}': {e}", path.display())));
            path.to_string_lossy().into_owned()
        };
        json!(images.iter().map(write).collect::<Vec<_>>())
    };
    if let Some(dir) = overlay {
        report.json["overlays"] = save(dir, &report.overlays);
    }
    if let Some(dir) = labels {
        report.json["labels"] = save(dir, &report.labels);
    }
    if as_json {
        out_println!("{}", report.json);
    } else {
        print_text(&report.json, bin);
    }
    if report.exit_code != EXIT_OK {
        process::exit(report.exit_code);
    }
}

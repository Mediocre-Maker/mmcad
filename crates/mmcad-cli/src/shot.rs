//! `mmcad render <model.glb> --camera <camera.json>` (cargo feature `shade`, off by default).

use super::{exit_error, out_println, split_long_flag, take_val, EXIT_ERROR};
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;

pub const USAGE: &str = "render <model.glb> --camera <camera.json> [--shade <shade.json>] [--out FILE.png|DIR] [--aux id,depth,normal,clay,base,paint] [--pick X,Y] [--morph NAME=W] [--only VIEW] [--threads N] [--json]";

/// `render` is also the command for scripts; a camera file tells the two apart.
pub fn wants(args: &[String]) -> bool {
    args.iter().any(|a| split_long_flag(a).0 == "--camera")
}

pub fn takes_value(flag: &str) -> bool {
    matches!(flag, "--camera" | "--shade" | "--out" | "--aux" | "--pick" | "--morph" | "--only" | "--threads")
}

/// Entry for `mmcad schema --json`.
pub fn schema() -> Value {
    json!({
        "name": "render --camera",
        "summary": "Draw a .glb from the cameras of a file with stepped shading and outlines, with matching part ID, depth, normal and clay pictures, or tell which part is at a pixel (opt-in build feature).",
        "args": [{ "name": "file", "description": "Model (.glb).", "required": true }],
        "flags": [
            { "name": "--camera", "type": "path", "required": true, "description": "JSON file with one or more views." },
            { "name": "--shade", "type": "path", "description": "JSON file with light, steps, tints and lines." },
            { "name": "--out", "type": "path", "description": "A .png file for a single picture, otherwise a directory." },
            { "name": "--aux", "type": "string", "description": "More pictures of the same views: id, depth, normal, clay, base, paint." },
            { "name": "--pick", "type": "string", "description": "Pixel X,Y: report every part there from front to back. May be repeated." },
            { "name": "--morph", "type": "string", "description": "NAME=WEIGHT for all views. May be repeated." },
            { "name": "--only", "type": "string", "description": "Draw only views whose name fits this pattern." },
            { "name": "--threads", "type": "integer", "description": "Default: up to 8." },
            { "name": "--json", "type": "boolean", "default": false, "description": "Emit exactly one valid JSON object on stdout." }
        ],
        "examples": ["mmcad render model.glb --camera camera.json --shade shade.json --out pictures", "mmcad render model.glb --camera camera.json --pick 349,609 --json"]
    })
}

#[cold]
pub fn run(args: &[String], bin: &str, as_json: bool) {
    let begin = Instant::now();
    let fail = |msg: &str| -> ! { exit_error(as_json, EXIT_ERROR, msg) };
    let (mut model, mut camera, mut shade, mut out, mut only) = (None::<String>, None::<String>, None::<String>, None::<String>, None::<String>);
    let (mut aux, mut picks, mut morphs, mut threads) = (Vec::new(), Vec::new(), Vec::new(), 0);
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_long_flag(&args[i]);
        if matches!(flag, "-h" | "--help") {
            return if as_json { out_println!("{}", schema()) } else { out_println!("USAGE:\n  {bin} {USAGE}") };
        }
        if flag == "--json" && inline.is_none() {
            i += 1;
            continue;
        }
        if !flag.starts_with('-') {
            if model.is_some() {
                fail(&format!("render takes one model file, unexpected '{flag}'"));
            }
            model = Some(args[i].clone());
            i += 1;
            continue;
        }
        if !takes_value(flag) {
            fail(&format!("unknown argument '{flag}' for render --camera"));
        }
        let v = take_val(args, &mut i, inline, flag, "a value", as_json);
        match flag {
            "--aux" => aux.extend(v.split(',').map(|s| s.trim().to_string())),
            "--pick" => {
                let p = v.split_once(',').and_then(|(x, y)| Some((x.trim().parse().ok()?, y.trim().parse().ok()?)));
                picks.push(p.unwrap_or_else(|| fail("--pick needs two whole numbers, for example 349,609")));
            }
            "--morph" => {
                let m = v.rsplit_once('=').and_then(|(n, w)| Some((n.to_string(), w.parse::<f64>().ok().filter(|w| w.is_finite())?)));
                morphs.push(m.unwrap_or_else(|| fail("--morph needs NAME=WEIGHT")));
            }
            "--threads" => threads = v.parse().unwrap_or_else(|_| fail("--threads needs a whole number")),
            _ => {
                let slot = match flag {
                    "--camera" => &mut camera,
                    "--shade" => &mut shade,
                    "--out" => &mut out,
                    _ => &mut only,
                };
                if slot.replace(v).is_some() {
                    fail(&format!("{flag} was given twice"));
                }
            }
        }
    }
    let model = model.unwrap_or_else(|| fail("render --camera needs a model file (.glb)"));
    let camera_path = camera.unwrap_or_else(|| fail("render needs --camera <camera.json>"));
    if let Some(a) = aux.iter().find(|a| !mmcad_render::AUX.contains(&a.as_str())) {
        fail(&format!("unknown picture kind '{a}' (expected one of: {})", mmcad_render::AUX.join(", ")));
    }
    if out.is_none() && picks.is_empty() {
        fail("nothing to do: give --out, --pick or both");
    }

    const MAX_BIN: usize = 256 * 1024 * 1024;
    const MAX_JSON: usize = 32 * 1024 * 1024;
    let read = |p: &Path, max: usize| {
        mmcad_core::import::read_file_bounded(p, max, "render input").unwrap_or_else(|e| fail(&format!("cannot read '{}': {e}", p.display())))
    };
    let text = |p: &str| String::from_utf8(read(Path::new(p), MAX_JSON)).unwrap_or_else(|e| fail(&format!("invalid UTF-8 in '{p}': {e}")));
    let (camera, shade) = (text(&camera_path), shade.as_deref().map(text));
    let folder = Path::new(&camera_path).parent().unwrap_or(Path::new(""));
    let pictures = mmcad_render::view_pictures(&camera, only.as_deref()).unwrap_or_else(|e| fail(&e));
    let pictures: Vec<(String, Vec<u8>)> = pictures.into_iter().map(|n| (n.clone(), read(&folder.join(n), MAX_BIN))).collect();
    let data = read(Path::new(&model), MAX_BIN);
    let job = mmcad_render::RenderJob {
        model: &data,
        camera: &camera,
        shade: shade.as_deref(),
        pictures: &pictures,
        color: out.is_some(),
        aux: if out.is_some() { &aux } else { &[] },
        picks: &picks,
        only: only.as_deref(),
        morphs: &morphs,
        threads,
    };
    let single = out.as_ref().is_some_and(|o| o.to_ascii_lowercase().ends_with(".png"));
    let mut files: Vec<String> = Vec::new();
    let name = |view: &str, kind: &str| {
        let out = out.as_deref().unwrap_or("");
        if single { Path::new(out).to_path_buf() } else { Path::new(out).join(format!("{view}_{kind}.png")) }
    };
    if let Some(out) = &out {
        let views = mmcad_render::view_names(&camera, only.as_deref()).unwrap_or_else(|e| fail(&e));
        for view in &views {
            files.extend(std::iter::once("color").chain(aux.iter().map(String::as_str)).map(|kind| name(view, kind).to_string_lossy().into_owned()));
        }
        if single && files.len() > 1 {
            fail(&format!("--out names one file, but there are {} pictures; name a directory", files.len()));
        }
        if !single {
            std::fs::create_dir_all(out).unwrap_or_else(|e| fail(&format!("cannot create '{out}': {e}")));
        }
    }
    // Pictures are written as they are finished, so that a long run does not keep them all.
    let write = |view: &str, kind: &str, png: Vec<u8>| {
        let path = name(view, kind);
        std::fs::write(&path, png).map_err(|e| format!("cannot write '{}': {e}", path.display()))
    };
    let mut done = mmcad_render::render_to(&job, &write).unwrap_or_else(|e| fail(&e));

    done["files"] = json!(files);
    done["ms"] = json!(begin.elapsed().as_millis() as u64);
    if as_json {
        return out_println!("{}", done);
    }
    out_println!("{bin} render: {} pictures in {} ms", files.len(), done["ms"]);
    for v in done["views"].as_array().into_iter().flatten() {
        for p in v["picks"].as_array().into_iter().flatten() {
            out_println!("- {} at {}:", v["name"].as_str().unwrap_or(""), p["px"]);
            for h in p["hits"].as_array().into_iter().flatten() {
                out_println!("    {} ({}) point {} behind {}", h["node"].as_str().unwrap_or(""), h["material"].as_str().unwrap_or(""), h["point"], h["behind"]);
            }
            for h in p["hidden"].as_array().into_iter().flatten() {
                out_println!("    hidden in this view: {} ({})", h["node"].as_str().unwrap_or(""), h["material"].as_str().unwrap_or(""));
            }
        }
    }
    for (key, what) in [("unknown_parts", "no part has this name"), ("unknown_morphs", "no morph has this name")] {
        if let Some(list) = done[key].as_array() {
            out_println!("{what}: {}", list.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", "));
        }
    }
}

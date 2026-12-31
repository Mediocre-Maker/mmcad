//! `mmcad compare` through the binary. Run with `cargo test -p mmcad-cli --features compare --test compare_cli`.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

fn mmcad(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_mmcad")).args(args).output().unwrap();
    (out.status.code().unwrap(), String::from_utf8(out.stdout).unwrap())
}

fn json_of(args: &[&str]) -> (i32, Value) {
    let (code, text) = mmcad(args);
    (code, serde_json::from_str(text.trim()).unwrap_or_else(|e| panic!("not one JSON object ({e}): {text}")))
}

struct Case(PathBuf);

impl Case {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mmcad_compare_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let case = Self(dir);
        for (name, x) in [("ref", 0.0), ("model", 2.0)] {
            let script = format!("b = box(20, 10, 40, z0=0) | move({x}, 0, 0) | mat(\"body\", color=(0.5, 0.5, 0.5))");
            assert_eq!(mmcad(&["eval", "-e", &script, "--out", &case.path(&format!("{name}.glb"))]).0, 0);
        }
        case.write("views.json", json!({ "size": 256, "regions": { "body": ["body"] }, "views": [{ "name": "front" }, { "name": "side", "yaw": 90 }] }));
        case
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }

    fn write(&self, name: &str, v: Value) {
        std::fs::write(self.0.join(name), v.to_string()).unwrap();
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn exit_codes_json_and_overlays() {
    let c = Case::new("codes");
    let (model, reference, views, limits) = (c.path("model.glb"), c.path("ref.glb"), c.path("views.json"), c.path("limits.json"));
    c.write("limits.json", json!({ "limits": [{ "view": "*", "metric": "outline_max", "max": 1 }] }));

    let (code, r) = json_of(&["compare", &reference, "--ref", &reference, "--views", &views, "--limits", &limits, "--json"]);
    assert_eq!((code, &r["ok"], &r["exit_code"]), (0, &json!(true), &json!(0)), "{r}");

    let out = c.path("deep/out");
    let overlay = format!("--overlay={out}");
    let (code, r) = json_of(&["compare", "--json", &model, "--ref", &reference, "--views", &views, "--limits", &limits, &overlay]);
    assert_eq!((code, &r["ok"], &r["exit_code"]), (2, &json!(false), &json!(2)));
    // Moved by 2 of a height of 40.
    let v = r["violations"][0]["value"].as_f64().unwrap();
    assert!((v - 5.0).abs() < 0.6, "{r}");
    assert_eq!(r["violations"].as_array().unwrap().len(), 1, "the side view does not see the shift");
    for (path, name) in r["overlays"].as_array().unwrap().iter().zip(["front.png", "side.png"]) {
        assert!(path.as_str().unwrap().ends_with(name));
        assert!(std::fs::read(Path::new(&out).join(name)).unwrap().starts_with(b"\x89PNG"));
    }

    let (code, text) = mmcad(&["compare", &model, "--ref", &reference, "--views", &views]);
    assert!(code == 0 && text.contains("- front: iou="), "{text}");
}

#[test]
fn text_output_shows_what_was_not_compared() {
    let c = Case::new("text");
    let (model, reference) = (c.path("model.glb"), c.path("ref.glb"));
    // The pattern fits the reference only.
    let renamed = c.path("renamed.glb");
    let script = "b = box(20, 10, 40, z0=0) | mat(\"Body\", color=(0.5, 0.5, 0.5))";
    assert_eq!(mmcad(&["eval", "-e", script, "--out", &renamed]).0, 0);
    let (code, text) = mmcad(&["compare", &renamed, "--ref", &reference, "--views", &c.path("views.json")]);
    assert!(code == 0 && text.contains("unmapped in model (region 'other'): Body"), "{text}");
    assert!(!text.contains("unmapped in reference") && !text.contains("clipped"), "{text}");

    // 'other' is empty on both sides from the front; the crop cuts both boxes.
    c.write("crop.json", json!({ "size": 64, "frame": { "center": [0, 0, 0.02], "height": 0.01 },
        "regions": { "body": ["body"] }, "views": [{ "name": "front" }, { "name": "side", "yaw": 90 }] }));
    c.write("other.json", json!({ "limits": [{ "view": "*", "metric": "area:other", "max": 1 }] }));
    let (code, text) = mmcad(&["compare", &model, "--ref", &reference, "--views", &c.path("crop.json"), "--limits", &c.path("other.json")]);
    assert!(code == 2 && text.contains("(clipped by the image)") && text.contains("unmeasured: "), "{text}");

    // Hair in front of a face: the limit is measured from the front and hidden from behind.
    let head = c.path("head.glb");
    let script = "a = box(20, 10, 40, z0=0) | mat(\"skin\", color=(0.5, 0.5, 0.5))\nb = box(20, 5, 10, z0=30) | move(0, -7.5, 0) | mat(\"hair\", color=(0.2, 0.2, 0.2))";
    assert_eq!(mmcad(&["eval", "-e", script, "--scene", "--out", &head]).0, 0);
    c.write("head.json", json!({ "size": 64, "regions": { "hair": ["hair"], "skin": ["skin"] }, "views": [{ "name": "front" }, { "name": "back", "yaw": 180 }] }));
    c.write("inner.json", json!({ "limits": [{ "view": "*", "metric": "inner_max:hair|skin", "max": 1 }] }));
    let (code, text) = mmcad(&["compare", &head, "--ref", &head, "--views", &c.path("head.json"), "--limits", &c.path("inner.json")]);
    assert!(code == 0 && text.contains("not_visible: ") && text.contains("\"back\""), "{text}");
}

#[test]
fn usage_errors_are_exit_1_with_one_json_object() {
    let c = Case::new("usage");
    let (model, views) = (c.path("model.glb"), c.path("views.json"));
    c.write("no_reason.json", json!({ "limits": [{ "view": "*", "metric": "outline_max", "max": 1 }],
        "waivers": [{ "view": "front", "metric": "outline_max", "max": 9 }] }));
    c.write("ref.json", json!({ "views": [{ "name": "front", "ref": "front.png" }] }));
    c.write("morphs.json", json!({ "views": [{ "name": "front", "morphs": { "turn": 1 } }] }));
    let (no_reason, with_ref, morphs) = (c.path("no_reason.json"), c.path("ref.json"), c.path("morphs.json"));
    let base = ["compare", &model, "--ref", &model, "--json"];
    for (extra, want) in [
        (vec![], "--views"),
        (vec!["--views"], "--views requires a path"),
        (vec!["--views", "missing.json"], "cannot read"),
        (vec!["--views", &model], "UTF-8"),
        (vec!["--views", &views, "--limits", &no_reason], "reason"),
        (vec!["--views", &with_ref], "needs 'colors'"),
        (vec!["--views", &morphs], "morph target named 'turn'"),
        (vec!["--views", &views, "--views", &views], "given twice"),
        (vec!["--views", &views, "--limit", &no_reason], "unknown argument"),
        (vec!["--views", &views, "second.glb"], "one model file"),
    ] {
        let args: Vec<&str> = base.iter().copied().chain(extra.iter().copied()).collect();
        let (code, r) = json_of(&args);
        assert_eq!((code, &r["ok"], &r["exit_code"]), (1, &json!(false), &json!(1)), "{extra:?}");
        assert!(r["error"].as_str().unwrap().contains(want), "{extra:?}: {r}");
    }
}

#[test]
fn schema_lists_the_command() {
    let (code, r) = json_of(&["schema", "--json"]);
    let names: Vec<&str> = r["commands"].as_array().unwrap().iter().filter_map(|c| c["name"].as_str()).collect();
    assert!(code == 0 && names.contains(&"compare"), "{names:?}");
}

#[test]
fn label_pictures_replace_the_reference_and_a_sweep_needs_none() {
    let c = Case::new("pictures");
    let (model, reference, views) = (c.path("model.glb"), c.path("ref.glb"), c.path("views.json"));
    let mut v = json!({
        "size": 200, "measure": 0.04, "frame": { "center": [0, 0, 0.02], "height": 0.06 },
        "regions": { "body": ["body"] }, "colors": { "empty": ["#ffffff"], "body": ["#336699"], "other": ["#000000"] },
        "views": [{ "name": "front" }, { "name": "side", "yaw": 90 }]
    });
    c.write("views.json", v.clone());
    let shown = c.path("shown");
    let (code, direct) = json_of(&["compare", &model, "--ref", &reference, "--views", &views, "--json"]);
    assert_eq!(code, 0, "{direct}");
    let (code, r) = json_of(&["compare", &reference, "--ref", &reference, "--views", &views, "--labels", &shown, "--json"]);
    assert_eq!((code, r["labels"].as_array().unwrap().len()), (0, 2), "{r}");

    // Pictures are looked up next to the views file, not in the working directory.
    v["views"] = json!([{ "name": "front", "ref": "shown/front.png" }, { "name": "side", "yaw": 90, "ref": "shown/side.png" }]);
    c.write("views.json", v.clone());
    let (code, through) = json_of(&["compare", &model, "--views", &views, "--json"]);
    assert_eq!(code, 0, "{through}");
    assert_eq!(direct["views"], through["views"]);
    std::fs::remove_file(Path::new(&shown).join("side.png")).unwrap();
    let (code, r) = json_of(&["compare", &model, "--views", &views, "--json"]);
    assert!(code == 1 && r["error"].as_str().unwrap().contains("side.png"), "{r}");

    c.write("views.json", json!({ "sweep": { "size": 128 }, "hidden": [{ "parts": ["*"], "from": 20, "to": 90 }] }));
    c.write("limits.json", json!({ "max_jumps": 1 }));
    let (code, text) = mmcad(&["compare", &model, "--views", &views, "--limits", &c.path("limits.json")]);
    assert_eq!(code, 2, "{text}");
    assert!(text.contains("sweep: 2 jumps") && text.contains("19.0 -> 20.0") && text.contains("compare_jumps"), "{text}");
    assert!(text.contains(", parts: ") && !text.contains("not visible"), "{text}");
    // No jump, but not without a word: what switches is too small for this limit.
    c.write("views.json", json!({ "sweep": { "size": 128, "min_px": 100_000 }, "hidden": [{ "parts": ["*"], "from": 20, "to": 90 }] }));
    let (_, text) = mmcad(&["compare", &model, "--views", &views]);
    assert!(text.contains("morph jumps: 2") && text.contains("        19.0 -> 20.0, parts: "), "{text}");
    let (code, r) = json_of(&["compare", &model, "--json"]);
    assert!(code == 1 && r["error"].as_str().unwrap().contains("--views"), "{r}");
}

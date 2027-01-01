//! `mmcad render --camera` through the binary. Run with `cargo test -p mmcad-cli --features shade --test shade_cli`.

use serde_json::{json, Value};
use std::path::Path;
use std::process::Command;

fn mmcad(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_mmcad")).args(args).output().unwrap();
    (out.status.code().unwrap(), String::from_utf8(out.stdout).unwrap())
}

#[test]
fn pictures_picks_and_the_script_command() {
    let dir = std::env::temp_dir().join(format!("mmcad_shade_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = |n: &str| dir.join(n).to_string_lossy().into_owned();
    let script = "b = box(20, 10, 40, z0=0) | mat(\"body\", color=(0.5, 0.5, 0.5))";
    assert_eq!(mmcad(&["eval", "-e", script, "--out", &path("model.glb")]).0, 0);
    std::fs::write(path("camera.json"), json!({ "size": 128, "views": [{ "name": "front" }, { "name": "side", "yaw": 90 }] }).to_string()).unwrap();
    std::fs::write(path("shade.json"), json!({ "light": {}, "lines": {} }).to_string()).unwrap();
    let (model, camera, shade) = (path("model.glb"), path("camera.json"), path("shade.json"));

    let (code, text) = mmcad(&["render", &model, "--camera", &camera, "--shade", &shade, "--out", &path("out"), "--aux", "id,normal", "--pick", "64,64", "--json"]);
    let v: Value = serde_json::from_str(text.trim()).unwrap();
    assert_eq!((code, v["files"].as_array().unwrap().len()), (0, 6));
    assert!(v["files"].as_array().unwrap().iter().all(|f| Path::new(f.as_str().unwrap()).is_file()));
    assert_eq!(v["views"][0]["picks"][0]["hits"][0]["material"], "body");

    let files: Vec<&str> = v["files"].as_array().unwrap().iter().map(|f| Path::new(f.as_str().unwrap()).file_name().unwrap().to_str().unwrap()).collect();
    assert_eq!(files, ["front_color.png", "front_id.png", "front_normal.png", "side_color.png", "side_id.png", "side_normal.png"]);

    // One view can go to one file; two cannot.
    assert_eq!(mmcad(&["render", &model, "--camera", &camera, "--only", "side", "--out", &path("one.png")]).0, 0);
    assert!(Path::new(&path("one.png")).is_file());
    assert_eq!(mmcad(&["render", &model, "--camera", &camera, "--out", &path("two.png")]).0, 1);
    for bad in [&["render", &model, "--camera", &camera][..], &["render", &model, "--camera", &camera, "--pick", "1;2"], &["render", &model, "--camera", &camera, "--out", "x", "--nope", "1"], &["render", &model, "--camera", &camera, "--pick", "1,2", "--aux", "idd"]] {
        assert_eq!(mmcad(bad).0, 1, "{bad:?}");
    }

    // Without a camera file `render` still draws scripts.
    assert_eq!(mmcad(&["render", "-e", script, "--out", &path("script.png")]).0, 0);
    assert!(Path::new(&path("script.png")).is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

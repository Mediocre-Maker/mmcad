//! Known-answer tests for `mmcad_render::compare`.

mod common;

use common::*;
use mmcad_render::{Job, Report};
use serde_json::{json, Value};

/// Compare with a reference model, without pictures.
fn compare(model: &[u8], reference: &[u8], views: &str, limits: Option<&str>, overlays: bool) -> Result<Report, String> {
    mmcad_render::compare(&Job { model, reference: Some(reference), views, limits, overlays, ..Job::default() })
}

fn front() -> Value {
    json!({ "size": 512, "views": [{ "name": "front" }] })
}

fn run(model: &[u8], reference: &[u8], views: &Value, limits: Option<Value>) -> Report {
    let limits = limits.map(|l| l.to_string());
    compare(model, reference, &views.to_string(), limits.as_deref(), false).unwrap()
}

fn error(model: &[u8], reference: &[u8], views: &Value, limits: Option<Value>) -> String {
    let limits = limits.map(|l| l.to_string());
    match compare(model, reference, &views.to_string(), limits.as_deref(), false) {
        Ok(r) => panic!("expected an error, got {}", r.json),
        Err(e) => e,
    }
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

/// Percent of the measure that one pixel stands for, for a reference with these bounds.
fn pixel(size: f64, dims: P3, measure: f64) -> f64 {
    let diagonal = (dims[0] * dims[0] + dims[1] * dims[1] + dims[2] * dims[2]).sqrt();
    100.0 * diagonal / (0.9 * size * measure)
}

#[track_caller]
fn near(got: &Value, want: f64, tol: f64) {
    // Reported values are rounded to four decimals.
    assert!((num(got) - want).abs() <= tol + 1e-4, "got {got}, want {want} +- {tol}");
}

fn head_views() -> Value {
    json!({
        "size": 512,
        "regions": { "hair": ["hair*"], "skin": ["skin"] },
        "views": [
            { "name": "front" }, { "name": "quarter", "yaw": 35, "pitch": 4 }, { "name": "side", "yaw": 90 },
            { "name": "back", "yaw": 180 }, { "name": "tilted", "yaw": -50, "pitch": 30, "roll": 20 }
        ]
    })
}

#[test]
fn a_model_compared_with_itself_is_perfect() {
    let head = head_glb(0.0);
    let limits = json!({ "limits": [
        { "view": "*", "metric": "outline_max", "max": 0 }, { "view": "*", "metric": "inner_max:hair|skin", "max": 0 },
        { "view": "*", "metric": "width_max", "max": 0 }, { "view": "*", "metric": "iou:figure", "min": 100 },
        { "view": "*", "metric": "area:hair", "min": 100, "max": 100 }
    ] });
    let r = run(&head, &head, &head_views(), Some(limits));
    assert_eq!(r.exit_code, 0, "{}", r.json);
    assert_eq!(r.json["ok"], true);
    for (name, v) in r.json["views"].as_object().unwrap() {
        for (region, iou) in v["iou"].as_object().unwrap() {
            assert_eq!(num(iou), 100.0, "{name} {region}");
        }
        for d in [&v["outline_mean"], &v["outline_max"]["value"], &v["width_max"]["value"]] {
            assert_eq!(num(d), 0.0, "{name}");
        }
        for (pair, g) in v["inner"].as_object().unwrap() {
            assert_eq!((num(&g["mean"]), num(&g["max"])), (0.0, 0.0), "{name} {pair}");
        }
        assert_eq!(v["clipped"], false);
    }
    assert!(r.json["views"]["front"]["inner"].get("hair|skin").is_some());
}

#[test]
fn a_shifted_sphere_gives_the_shift() {
    let reference = glb(&[sphere("ball", [0.0; 3], 1.0)]);
    let views = json!({ "size": 512, "views": [{ "name": "front" }, { "name": "side", "yaw": 90 }, { "name": "top", "pitch": 90 }] });
    let px = pixel(512.0, [2.0; 3], 2.0);
    // Shift along +X: visible from the front (to the right) and from the top, not from the side.
    let r = run(&glb(&[sphere("ball", [0.2, 0.0, 0.0], 1.0)]), &reference, &views, None).json;
    for v in ["front", "top"] {
        near(&r["views"][v]["outline_max"]["value"], 10.0, px);
        near(&r["views"][v]["width_max"]["value"], 0.0, px);
        near(&r["views"][v]["area"]["figure"], 100.0, 0.5);
    }
    near(&r["views"]["side"]["outline_max"]["value"], 0.0, 0.0);
    // The mean over a circle of |shift . normal| is 2/pi of the shift.
    near(&r["views"]["front"]["outline_mean"], 10.0 * 2.0 / std::f64::consts::PI, px);
    // Overlap of two unit circles whose centres are d apart.
    let d: f64 = 0.2;
    let lens = 2.0 * (d / 2.0).acos() - d / 2.0 * (4.0 - d * d).sqrt();
    near(&r["views"]["front"]["iou"]["figure"], 100.0 * lens / (2.0 * std::f64::consts::PI - lens), 0.5);
    // Shift up.
    let r = run(&glb(&[sphere("ball", [0.0, 0.0, 0.1], 1.0)]), &reference, &views, None).json;
    near(&r["views"]["side"]["outline_max"]["value"], 5.0, px);
    near(&r["views"]["top"]["outline_max"]["value"], 0.0, 0.0);
}

#[test]
fn a_widened_box_gives_the_width() {
    let reference = glb(&[cuboid("box", [-1.0, -0.5, 0.0], [1.0, 0.5, 4.0])]);
    // 0.3 wider on the right, only between z = 1 and z = 2.
    let model = glb(&[cuboid("box", [-1.0, -0.5, 0.0], [1.0, 0.5, 4.0]), cuboid("bump", [1.0, -0.5, 1.0], [1.3, 0.5, 2.0])]);
    let v = &run(&model, &reference, &front(), None).json["views"]["front"];
    let px = pixel(512.0, [2.0, 1.0, 4.0], 4.0);
    near(&v["width_max"]["value"], 7.5, px);
    near(&v["outline_max"]["value"], 7.5, px);
    let height = num(&v["width_max"]["height"]);
    assert!((25.0..=50.0).contains(&height), "worst band at {height} %");
    near(&v["area"]["figure"], 100.0 * 8.3 / 8.0, 0.5);
    near(&v["iou"]["figure"], 100.0 * 8.0 / 8.3, 0.5);
    // Narrower counts as well.
    let v = &run(&reference, &model, &front(), None).json["views"]["front"];
    near(&v["width_max"]["value"], 7.5, px);
}

#[test]
fn moved_fringe_tips_hide_from_the_outline_but_not_from_the_inner_boundary() {
    let (reference, model) = (head_glb(0.0), head_glb(14.0));
    let limit = |metric: &str, max: f64| json!({ "limits": [{ "view": "front", "metric": metric, "max": max }] });
    let r = run(&model, &reference, &head_views(), Some(limit("inner_mean:hair|skin", 1.0)));
    let v = &r.json["views"]["front"];
    assert!(num(&v["iou"]["figure"]) > 99.8, "{v}");
    assert!(num(&v["outline_mean"]) < 0.1, "{v}");
    assert!(num(&v["inner"]["hair|skin"]["max"]) > 10.0, "{v}");
    assert_eq!(r.exit_code, 2);
    let hit = &r.json["violations"][0];
    assert_eq!((&hit["code"], &hit["view"], &hit["metric"]), (&json!("compare_limit"), &json!("front"), &json!("inner_mean:hair|skin")));
    assert_eq!(hit["value"], v["inner"]["hair|skin"]["mean"]);
    // The same model passes when only the outline is limited; the pair may be written either way.
    assert_eq!(run(&model, &reference, &head_views(), Some(limit("outline_mean", 0.1))).exit_code, 0);
    assert_eq!(run(&model, &reference, &head_views(), Some(limit("inner_mean:skin|hair", 1.0))).exit_code, 2);
}

#[test]
fn the_model_never_changes_the_frame_of_the_reference() {
    let base = cuboid("box", [-1.0, -1.0, 0.0], [1.0, 1.0, 2.0]);
    let reference = glb(&[base.clone()]);
    let scale = 0.9 * 512.0 / 12f64.sqrt();
    for grow in [0.1, 0.2, 0.3] {
        let model = glb(&[base.clone(), cuboid("extra", [0.9, -0.1, 0.9], [1.0 + grow, 0.1, 1.1])]);
        let r = run(&model, &reference, &front(), None).json;
        assert_eq!(num(&r["measure"]), 2.0);
        let worst = &r["views"]["front"]["outline_max"];
        near(&worst["value"], grow * 50.0, pixel(512.0, [2.0; 3], 2.0));
        // The far end of the extra piece sits where the frame of the reference puts it.
        near(&worst["px"][0], 256.0 + (1.0 + grow) * scale, 1.5);
        near(&worst["px"][1], 256.0, 0.1 * scale + 1.0);
    }
}

#[test]
fn cameras_look_where_the_docs_say() {
    // A cube with one marker on each side that is moved outwards in the model. The worst pixel
    // then tells on which side of the picture that direction lies.
    let cube = cuboid("cube", [-1.0; 3], [1.0; 3]);
    let marker = |dir: P3, reach: f64| {
        let end = |s: f64| [0, 1, 2].map(|a| if dir[a] == 0.0 { 0.1 * s } else { dir[a] * if s > 0.0 { reach } else { 0.5 } });
        let (a, b) = (end(-1.0), end(1.0));
        cuboid("marker", [0, 1, 2].map(|i| a[i].min(b[i])), [0, 1, 2].map(|i| a[i].max(b[i])))
    };
    let (right, front, up) = ([1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]);
    let (e, w, n, s) = ((1, 0), (-1, 0), (0, -1), (0, 1));
    for (view, dir, side) in [
        (json!({ "name": "v" }), right, e),
        (json!({ "name": "v" }), up, n),
        (json!({ "name": "v", "yaw": 90 }), front, w),
        (json!({ "name": "v", "yaw": 180 }), right, w),
        (json!({ "name": "v", "yaw": -90 }), front, e),
        (json!({ "name": "v", "pitch": 90 }), front, s),
        (json!({ "name": "v", "pitch": 90 }), right, e),
        (json!({ "name": "v", "pitch": -90 }), front, n),
        (json!({ "name": "v", "roll": 90 }), up, e),
        (json!({ "name": "v", "roll": 90 }), right, s),
    ] {
        let model = glb(&[cube.clone(), marker(dir, 1.3)]);
        let r = run(&model, &glb(&[cube.clone()]), &json!({ "size": 256, "views": [view] }), None).json;
        let px = &r["views"]["v"]["outline_max"]["px"];
        let sign = |v: &Value| match num(v) - 128.0 {
            d if d > 40.0 => 1,
            d if d < -40.0 => -1,
            _ => 0,
        };
        assert_eq!((sign(&px[0]), sign(&px[1])), side, "{view} {dir:?} -> {px}");
    }
    // Seen from 30 degrees above, the back edge of the top is at cos 30 + sin 30, and a bar of
    // height 2.7 on the front face ends at 2.7 cos 30 - sin 30.
    let views = json!({ "size": 512, "views": [{ "name": "v", "pitch": 30 }] });
    let model = glb(&[cube.clone(), cuboid("bar", [-0.2, -1.0, -1.0], [0.2, -0.99, 2.7])]);
    let r = run(&model, &glb(&[cube]), &views, None).json;
    let (sin, cos) = (0.5, 0.75f64.sqrt());
    near(&r["views"]["v"]["outline_max"]["value"], 50.0 * (1.7 * cos - 2.0 * sin), pixel(512.0, [2.0; 3], 2.0));
}

#[test]
fn the_nearer_region_hides_the_farther_one() {
    let shapes = [cuboid("near", [-1.0, -1.0, -1.0], [1.0, -0.5, 1.0]), cuboid("far", [-1.0, 0.5, -1.0], [1.0, 1.0, 1.0])];
    let views = json!({ "size": 128, "regions": { "near": ["near"], "far": ["far"] },
        "views": [{ "name": "front" }, { "name": "back", "yaw": 180 }] });
    let r = run(&glb(&shapes), &glb(&shapes), &views, None).json;
    let seen = |v: &str| r["views"][v]["iou"].as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    assert_eq!(seen("front"), ["figure", "near"]);
    assert_eq!(seen("back"), ["far", "figure"]);
}

#[test]
fn a_region_missing_from_the_model_is_unmeasured_and_fails() {
    let skin = cuboid("skin", [-1.0, 0.0, 0.0], [1.0, 1.0, 4.0]);
    let hair = cuboid("hair", [-1.0, -0.5, 3.0], [1.0, 0.0, 4.0]);
    let (reference, model) = (glb(&[skin.clone(), hair]), glb(&[skin]));
    let views = json!({ "size": 128, "regions": { "hair": ["hair"], "skin": ["skin"] },
        "views": [{ "name": "front" }, { "name": "back", "yaw": 180 }] });
    let limits = json!({ "limits": [{ "view": "*", "metric": "inner_max:hair|skin", "max": 50 }] });
    let r = run(&model, &reference, &views, Some(limits.clone()));
    assert_eq!((r.exit_code, &r.json["ok"]), (2, &json!(false)));
    assert_eq!(r.json["violations"], json!([]));
    assert_eq!(r.json["unmeasured"].as_array().unwrap().len(), 1);
    assert_eq!((&r.json["unmeasured"][0]["view"], &r.json["unmeasured"][0]["metric"]), (&json!("front"), &json!("inner_max:hair|skin")));
    assert_eq!(num(&r.json["views"]["front"]["iou"]["hair"]), 0.0);
    assert_eq!(r.json["views"]["front"]["inner"]["hair|skin"], json!({ "mean": null, "max": null, "px": null }));
    // Behind the box nobody sees hair: that view is listed, but does not fail by itself ...
    assert_eq!(r.json["not_visible"][0]["view"], "back");
    assert_eq!(run(&reference, &reference, &views, Some(limits)).exit_code, 0);
    // ... unless no view measured the limit at all.
    let only_back = json!({ "limits": [{ "view": "back", "metric": "inner_max:hair|skin", "max": 50 }] });
    let r = run(&reference, &reference, &views, Some(only_back));
    assert_eq!((r.exit_code, r.json["unmeasured"].as_array().unwrap().len()), (2, 1));
}

#[test]
fn a_missing_region_cannot_pass_an_upper_limit() {
    let skin = cuboid("skin", [-1.0, 0.0, 0.0], [1.0, 1.0, 4.0]);
    let hair = cuboid("hair", [-1.0, -0.5, 3.0], [1.0, 0.0, 4.0]);
    let (with, without) = (glb(&[skin.clone(), hair]), glb(&[skin]));
    let views = json!({ "size": 128, "regions": { "skin": ["skin"] }, "views": [{ "name": "front" }] });
    let both = json!({ "size": 128, "regions": { "hair": ["hair"], "skin": ["skin"] }, "views": [{ "name": "front" }] });
    for limit in [
        json!({ "view": "*", "metric": "area:hair", "max": 105 }),
        json!({ "view": "*", "metric": "iou:hair", "max": 100 }),
        json!({ "view": "*", "metric": "iou:hair", "min": 0 }),
    ] {
        let r = run(&without, &with, &both, Some(json!({ "limits": [limit] })));
        assert_eq!((r.exit_code, r.json["unmeasured"].as_array().unwrap().len()), (2, 1), "{limit}");
        assert_eq!(r.json["unmeasured"][0]["reason"], "only the reference shows it");
        // The report itself still says how much is left.
        assert_eq!(num(&r.json["views"]["front"]["area"]["hair"]), 0.0);
    }
    // The other way round: the extra region of the model is 'other' here.
    let limit = json!({ "limits": [{ "view": "*", "metric": "iou:other", "max": 100 }] });
    assert_eq!(run(&with, &without, &views, Some(limit)).exit_code, 2);
}

#[test]
fn waivers_need_a_reason_and_have_their_own_bound() {
    let reference = glb(&[sphere("ball", [0.0; 3], 1.0)]);
    let model = glb(&[sphere("ball", [0.2, 0.0, 0.0], 1.0)]); // outline_max = 10 %
    let views = json!({ "size": 512, "views": [{ "name": "front" }, { "name": "side", "yaw": 90 }] });
    let with = |w: Value| Some(json!({ "limits": [{ "view": "*", "metric": "outline_max", "max": 2 }], "waivers": [w] }));
    let waiver = |max: f64, view: &str| json!({ "view": view, "metric": "outline_max", "max": max, "reason": "drawings disagree" });

    let r = run(&model, &reference, &views, with(waiver(11.0, "front")));
    assert_eq!((r.exit_code, r.json["waived"].as_array().unwrap().len()), (0, 1), "{}", r.json);
    assert_eq!(r.json["waived"][0]["waiver"], json!({ "max": 11.0, "reason": "drawings disagree" }));
    assert_eq!(r.json["unused_waivers"], json!([]));

    let r = run(&model, &reference, &views, with(waiver(5.0, "front")));
    assert_eq!((r.exit_code, r.json["violations"].as_array().unwrap().len()), (2, 1));

    let r = run(&model, &reference, &views, with(waiver(11.0, "side")));
    assert_eq!((r.exit_code, r.json["unused_waivers"].as_array().unwrap().len()), (2, 1));
    let r = run(&reference, &reference, &views, with(waiver(11.0, "front")));
    assert_eq!((r.exit_code, r.json["unused_waivers"].as_array().unwrap().len()), (0, 1));

    for bad in [json!({ "view": "front", "metric": "outline_max", "max": 11 }), json!({ "view": "front", "metric": "outline_max", "max": 11, "reason": "  " })] {
        assert!(error(&model, &reference, &views, with(bad)).contains("reason"));
    }
    assert!(error(&model, &reference, &views, with(json!({ "view": "front", "metric": "outline_max", "reason": "x" }))).contains("'max' or 'min'"));
}

#[test]
fn minimum_limits_work() {
    let reference = glb(&[sphere("ball", [0.0; 3], 1.0)]);
    let model = glb(&[sphere("ball", [0.2, 0.0, 0.0], 1.0)]);
    let limit = |min: f64| Some(json!({ "limits": [{ "view": "front", "metric": "iou:figure", "min": min }] }));
    assert_eq!(run(&model, &reference, &front(), limit(75.0)).exit_code, 0);
    let r = run(&model, &reference, &front(), limit(80.0));
    assert_eq!((r.exit_code, num(&r.json["violations"][0]["min"])), (2, 80.0));
}

#[test]
fn misspelt_or_impossible_values_are_errors() {
    let m = glb(&[cuboid("box", [-1.0; 3], [1.0; 3])]);
    let view = |extra: Value| {
        let mut v = json!({ "name": "front" });
        extra.as_object().unwrap().iter().for_each(|(k, x)| v[k] = x.clone());
        json!({ "views": [v] })
    };
    for (views, want) in [
        (view(json!({ "ref": "front.png" })), "needs 'colors'"),
        (view(json!({ "ref": null })), "'ref'"),
        (view(json!({ "morphs": { "turn": 1.0 } })), "no file has a morph target named 'turn'"),
        (view(json!({ "morphs": { "turn": "1" } })), "must be a number"),
        (view(json!({ "morphs": [] })), "'morphs' must be an object"),
        (view(json!({ "camera": { "origin": [0, 0, 0] } })), "positive 'scale'"),
        (view(json!({ "camera": { "scale": 9, "origin": [0, 0] } })), "'origin'"),
        (view(json!({ "camera": { "scale": 9, "at": [0, "1"] } })), "'at'"),
        (view(json!({ "clip": [0, 0, 1025, 9] })), "'clip'"),
        (view(json!({ "clip": [9, 0, 9, 9] })), "'clip'"),
        (view(json!({ "clip": [0, 0, 9.5, 9] })), "'clip'"),
        (json!({ "colors": { "a": ["#000000"] }, "views": [{ "name": "a" }] }), "not a region"),
        (json!({ "colors": { "empty": ["#00000"] }, "views": [{ "name": "a" }] }), "not a colour"),
        (json!({ "colors": { "empty": ["#+00000"] }, "views": [{ "name": "a" }] }), "not a colour"),
        (json!({ "colors": { "empty": ["#00aa00"], "other": ["#00AA00"] }, "views": [{ "name": "a" }] }), "given twice"),
        (json!({ "colors": { "empty": [] }, "views": [{ "name": "a" }] }), "array of colours"),
        (json!({ "regions": { "empty": ["box"] }, "views": [{ "name": "a" }] }), "not allowed"),
        (json!({ "morphs": [{ "name": "m", "at": [] }], "views": [{ "name": "a" }] }), "rising yaw"),
        (json!({ "morphs": [{ "name": "m", "at": [[9, 0], [8, 0]] }], "views": [{ "name": "a" }] }), "rising yaw"),
        (json!({ "morphs": [{ "name": "m", "at": [[-1, 0]] }], "views": [{ "name": "a" }] }), "rising yaw"),
        (json!({ "morphs": [{ "name": "m", "at": [[1, 0, 0]] }], "views": [{ "name": "a" }] }), "rising yaw"),
        (json!({ "morphs": [{ "name": "m", "at": [[0, 0]] }, { "name": "m", "at": [[0, 0]] }], "views": [{ "name": "a" }] }), "two tables"),
        (json!({ "morphs": [{ "name": "m", "at": [[0, 0]] }], "views": [{ "name": "a" }] }), "no file has a morph target"),
        (json!({ "hidden": [{ "parts": ["bx*"] }], "views": [{ "name": "a" }] }), "'bx*' matches no node"),
        (json!({ "hidden": [{ "parts": ["box*"], "from": 90, "to": 90 }], "views": [{ "name": "a" }] }), "larger than 'from'"),
        (json!({ "hidden": [{ "from": 0, "to": 90 }], "views": [{ "name": "a" }] }), "'parts'"),
        (json!({ "sweep": { "step": 0 } }), "whole steps"),
        (json!({ "sweep": { "step": 7 } }), "whole steps"),
        (json!({ "sweep": { "from": 0, "to": 3 } }), "whole steps"),
        (json!({ "sweep": { "step": 0.01 } }), "whole steps"),
        (json!({ "sweep": { "size": 8 } }), "'size'"),
        (json!({ "sweep": { "min": 0 } }), "'min'"),
        (view(json!({ "yav": 90 })), "unknown key 'yav'"),
        (view(json!({ "yaw": "90" })), "'yaw' must be a number"),
        (view(json!({ "name": "../x" })), "view name"),
        (json!({ "views": [] }), "at least one"),
        (json!({ "views": [{ "name": "a" }, { "name": "A" }] }), "used twice"),
        (json!({ "size": 8, "views": [{ "name": "a" }] }), "'size'"),
        (json!({ "measure": "width", "views": [{ "name": "a" }] }), "'measure'"),
        (json!({ "measure": { "from": "a", "to": "b" }, "views": [{ "name": "a" }] }), "no node named"),
        (json!({ "regions": { "hair": ["hair*"] }, "views": [{ "name": "a" }] }), "matches nothing in the reference"),
        (json!({ "regions": { "a": ["box"], "b": ["b*"] }, "views": [{ "name": "a" }] }), "matches both"),
        (json!({ "regions": { "a|b": ["box"] }, "views": [{ "name": "a" }] }), "not allowed"),
        (json!({ "regions": { "a": "box" }, "views": [{ "name": "a" }] }), "array of name patterns"),
    ] {
        let e = error(&m, &m, &views, None);
        assert!(e.contains(want), "{views}: {e}");
    }
    for (limit, want) in [
        (json!({ "view": "front", "metric": "outline", "max": 1 }), "unknown metric"),
        (json!({ "view": "front", "metric": "iou:hair", "min": 1 }), "unknown metric"),
        (json!({ "view": "side", "metric": "outline_max", "max": 1 }), "matches no view"),
        (json!({ "view": "front", "metric": "outline_max" }), "'max' or 'min'"),
        (json!({ "view": "front", "metric": "outline_max", "maximum": 1 }), "unknown key"),
        (json!({ "view": "front", "metric": "top:figure", "max": 1 }), "unknown metric"),
        (json!({ "view": "front", "metric": "outline_max", "max": 1, "min_px": 5 }), "'min_px' is for"),
        (json!({ "view": "front", "metric": "iou:figure", "min": 1, "min_px": 5 }), "'min_px' is for"),
        (json!({ "view": "front", "metric": "iou:other", "min": 1, "min_px": -5 }), "non-negative"),
    ] {
        let e = error(&m, &m, &front(), Some(json!({ "limits": [limit] })));
        assert!(e.contains(want), "{limit}: {e}");
    }
    assert!(error(&m, &m, &front(), Some(json!({ "limits": [] }))).contains("at least one"));
    assert!(error(&m, &m, &front(), Some(json!({ "max_jumps": 0 }))).contains("needs a 'sweep'"));
    let crossed = json!({ "limits": [{ "view": "front", "metric": "iou:figure", "min": 90, "max": 10 }] });
    assert!(error(&m, &m, &front(), Some(crossed)).contains("larger than"));
}

#[test]
fn a_key_given_twice_is_an_error() {
    let m = glb(&[cuboid("box", [-1.0; 3], [1.0; 3])]);
    let views = r#"{ "views": [{ "name": "front" }] }"#;
    let strict = r#"[{ "view": "*", "metric": "outline_max", "max": 1 }]"#;
    for (views, limits) in [
        (views, format!(r#"{{ "limits": {strict}, "limits": {strict} }}"#)),
        (views, r#"{ "limits": [{ "view": "*", "metric": "outline_max", "max": 1, "max": 99 }] }"#.to_string()),
        (r#"{ "regions": { "a": ["box"], "a": ["b*"] }, "views": [{ "name": "front" }] }"#, format!(r#"{{ "limits": {strict} }}"#)),
        // The same key written with an escape.
        (r#"{ "views": [{ "name": "front", "yaw": 0, "y\u0061w": 90 }] }"#, format!(r#"{{ "limits": {strict} }}"#)),
    ] {
        match compare(&m, &m, views, Some(&limits), false) {
            Ok(_) => panic!("accepted {views} {limits}"),
            Err(e) => assert!(e.contains("given twice"), "{e}"),
        }
    }
}

#[test]
fn regions_come_from_material_then_mesh_then_node() {
    let named = |m: &str, mesh: &str, node: &str| {
        let mut s = cuboid("x", [-1.0; 3], [1.0; 3]);
        s.name = [m.into(), mesh.into(), node.into()];
        glb(&[s])
    };
    let views = |region: &str, glob: &str| json!({ "size": 64, "regions": { region: [glob] }, "views": [{ "name": "v" }] });
    let m = named("mat", "mesh", "node");
    for glob in ["mat", "mesh", "node", "n*"] {
        assert!(run(&m, &m, &views("r", glob), None).json["views"]["v"]["iou"].get("r").is_some(), "{glob}");
    }
    // The material decides although the mesh name fits another region.
    let two = json!({ "size": 64, "regions": { "a": ["mat"], "b": ["mesh", "other_mat"] }, "views": [{ "name": "v" }] });
    let r = run(&m, &named("other_mat", "mesh", "node"), &json!({ "size": 64, "views": [{ "name": "v" }] }), None).json;
    assert_eq!(r["unmapped"], json!({ "model": ["mat"], "reference": ["other_mat"] }));
    assert!(error(&m, &m, &two, None).contains("region 'b' matches nothing"));
}

#[test]
fn node_transforms_quantized_positions_and_strips_are_read() {
    let want = glb(&[cuboid("box", [1.0, -2.0, 0.0], [3.0, 2.0, 1.0])]);
    let unit = || cuboid("box", [0.0; 3], [1.0; 3]);
    let same = |got: Vec<u8>, what: &str| {
        let views = json!({ "size": 256, "views": [{ "name": "a" }, { "name": "b", "yaw": 90 }, { "name": "c", "pitch": 90 }] });
        let r = run(&got, &want, &views, None).json;
        for v in ["a", "b", "c"] {
            assert_eq!(num(&r["views"][v]["iou"]["figure"]), 100.0, "{what} view {v}");
        }
    };
    // glTF axes: x, up, -depth. Scale and move.
    let mut s = unit();
    s.node = json!({ "scale": [2, 1, 4], "translation": [1, 0, 2] });
    same(glb(&[s.clone()]), "scale and translation");
    s.node = json!({ "matrix": [2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 4, 0, 1, 0, 2, 1] });
    same(glb(&[s.clone()]), "matrix");
    // A quarter turn about the up axis swaps width and depth.
    let h = 0.5f64.sqrt();
    s.node = json!({ "scale": [4, 1, 2], "rotation": [0, h, 0, h], "translation": [3, 0, 2] });
    same(glb(&[s.clone()]), "rotation");
    // Parent and child.
    s.node = json!({ "translation": [0.5, 0, 0.5] });
    let nested = glb_with(&[s.clone()], |doc, _| {
        let nodes = doc["nodes"].as_array_mut().unwrap();
        nodes.push(json!({ "scale": [2, 1, 4], "children": [0] }));
        doc["scenes"][0]["nodes"] = json!([1]);
    });
    same(nested, "nested nodes");
    // Normalized 16-bit positions, as KHR_mesh_quantization stores them.
    s.node = json!({ "scale": [2, 1, 4], "translation": [1, 0, 6] });
    let quantized = glb_with(&[s], |doc, bin| {
        let start = bin.len();
        for i in 0..8u32 {
            let c = |bit: u32| if i & bit == 0 { 0i16 } else { 32767 };
            for v in [c(1), c(4), -c(2), 0] {
                bin.extend(v.to_le_bytes());
            }
        }
        doc["extensionsRequired"] = json!(["KHR_mesh_quantization"]);
        doc["bufferViews"][0] = json!({ "buffer": 0, "byteOffset": start, "byteLength": 64, "byteStride": 8 });
        doc["accessors"][0] = json!({ "bufferView": 0, "componentType": 5122, "normalized": true, "count": 8, "type": "VEC3" });
        doc["nodes"][0]["translation"] = json!([1, 0, 2]);
    });
    same(quantized, "quantized");
    // One flat square as a triangle strip and as a fan.
    let quad = |mode: u32, order: [u32; 4]| {
        let mut s = cuboid("q", [0.0; 3], [1.0; 3]);
        s.verts = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
        s.tris = vec![[0, 1, 2], [0, 2, 3]];
        glb_with(&[s], |doc, bin| {
            if mode != 4 {
                let start = bin.len();
                order.iter().for_each(|i| bin.extend(i.to_le_bytes()));
                doc["bufferViews"][1] = json!({ "buffer": 0, "byteOffset": start, "byteLength": 16 });
                doc["accessors"][1]["count"] = json!(4);
                doc["meshes"][0]["primitives"][0]["mode"] = json!(mode);
            }
        })
    };
    for (mode, order) in [(5, [0, 1, 3, 2]), (6, [0, 1, 2, 3])] {
        let r = run(&quad(mode, order), &quad(4, [0; 4]), &front(), None).json;
        assert_eq!(num(&r["views"]["front"]["iou"]["figure"]), 100.0, "mode {mode}");
    }
}

#[test]
fn a_skinned_mesh_is_measured_where_its_joints_put_it() {
    // One joint holds the box. The mesh node's own transform must be ignored (glTF 2.0, skins).
    let skinned = |joint_shift: f64| {
        let mut s = cuboid("box", [-1.0; 3], [1.0; 3]);
        s.node = json!({ "skin": 0, "translation": [50, 0, 0], "scale": [9, 9, 9] });
        glb_with(&[s], |doc, bin| {
            let start = bin.len();
            (0..8).for_each(|_| bin.extend([0u8, 0, 0, 0]));
            (0..8).for_each(|_| bin.extend([255u8, 0, 0, 0]));
            let ibm = [1f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., -5., 0., 0., 1.];
            ibm.iter().for_each(|v| bin.extend(v.to_le_bytes()));
            let views = doc["bufferViews"].as_array_mut().unwrap();
            views.push(json!({ "buffer": 0, "byteOffset": start, "byteLength": 32 }));
            views.push(json!({ "buffer": 0, "byteOffset": start + 32, "byteLength": 32 }));
            views.push(json!({ "buffer": 0, "byteOffset": start + 64, "byteLength": 64 }));
            let accs = doc["accessors"].as_array_mut().unwrap();
            accs.push(json!({ "bufferView": 2, "componentType": 5121, "count": 8, "type": "VEC4" }));
            accs.push(json!({ "bufferView": 3, "componentType": 5121, "normalized": true, "count": 8, "type": "VEC4" }));
            accs.push(json!({ "bufferView": 4, "componentType": 5126, "count": 1, "type": "MAT4" }));
            doc["skins"] = json!([{ "joints": [1], "inverseBindMatrices": 4 }]);
            doc["nodes"].as_array_mut().unwrap().push(json!({ "name": "joint", "translation": [5.0 + joint_shift, 0, 0] }));
            doc["scenes"][0]["nodes"] = json!([0, 1]);
            doc["meshes"][0]["primitives"][0]["attributes"]["JOINTS_0"] = json!(2);
            doc["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"] = json!(3);
        })
    };
    let plain = glb(&[cuboid("box", [-1.0; 3], [1.0; 3])]);
    let r = run(&skinned(0.0), &plain, &front(), None).json;
    assert_eq!(num(&r["views"]["front"]["iou"]["figure"]), 100.0);
    let r = run(&skinned(0.2), &plain, &front(), None).json;
    near(&r["views"]["front"]["outline_max"]["value"], 10.0, pixel(512.0, [2.0; 3], 2.0));
}

#[test]
fn a_model_that_leaves_the_frame_fails_unless_the_frame_was_chosen() {
    let reference = glb(&[cuboid("box", [-1.0; 3], [1.0; 3])]);
    let model = glb(&[cuboid("box", [-5.0; 3], [5.0; 3])]);
    let r = run(&model, &reference, &front(), None);
    assert_eq!((r.exit_code, &r.json["violations"][0]["code"]), (2, &json!("compare_clipped")));
    assert_eq!(r.json["views"]["front"]["clipped"], true);
    // A close-up cuts both on purpose. The image border is not a contour, so equal crops agree.
    let close = json!({ "size": 256, "frame": { "center": [1, 0, 0], "height": 1 }, "views": [{ "name": "v" }] });
    assert_eq!(run(&reference, &reference, &close, None).exit_code, 0);
    let wider = glb(&[cuboid("box", [-1.0, -1.0, -1.0], [1.1, 1.0, 1.0])]);
    let r = run(&wider, &reference, &close, None);
    assert_eq!(r.exit_code, 0);
    // Everything moved by 0.1 of a height of 2; mean and maximum agree because only one edge is visible.
    near(&r.json["views"]["v"]["outline_max"]["value"], 5.0, 100.0 / 512.0);
    near(&r.json["views"]["v"]["outline_mean"], 5.0, 100.0 / 512.0);
    // With a chosen frame, leaving it where the reference does not is still a failure.
    let whole = json!({ "size": 256, "frame": { "center": [0, 0, 0], "height": 4 }, "views": [{ "name": "v" }] });
    let wide = glb(&[cuboid("box", [-6.0, -1.0, -1.0], [1.0, 1.0, 1.0])]);
    let limits = json!({ "limits": [{ "view": "v", "metric": "iou:figure", "min": 50 }] });
    let r = run(&wide, &reference, &whole, Some(limits));
    assert!(num(&r.json["views"]["v"]["iou"]["figure"]) > 50.0);
    assert_eq!((r.exit_code, &r.json["violations"][0]["code"]), (2, &json!("compare_clipped")));
    assert_eq!(run(&reference, &wide, &whole, None).exit_code, 0);
    // Touching the border is not leaving it: a model that ends where the image ends is measured whole.
    let filled = glb(&[cuboid("box", [-2.0; 3], [2.0; 3])]);
    let r = run(&filled, &reference, &whole, None);
    assert_eq!((r.exit_code, &r.json["violations"]), (0, &json!([])));
    for (lo, hi) in [([-2.1, -1.0, -1.0], [1.0; 3]), ([-1.0; 3], [2.1, 1.0, 1.0]), ([-1.0; 3], [1.0, 1.0, 2.1]), ([-1.0, -1.0, -2.1], [1.0; 3])] {
        let r = run(&glb(&[cuboid("box", lo, hi)]), &reference, &whole, None);
        assert_eq!((r.exit_code, &r.json["violations"][0]["code"]), (2, &json!("compare_clipped")), "{lo:?} {hi:?}");
    }
    // The reference leaves on the left; that does not excuse the model on the right.
    let right = glb(&[cuboid("box", [-1.0; 3], [2.1, 1.0, 1.0])]);
    assert_eq!(run(&right, &wide, &whole, None).json["violations"][0]["code"], "compare_clipped");
    // Metres against millimetres.
    let huge = glb(&[cuboid("box", [-1e9; 3], [1e9; 3])]);
    assert!(error(&huge, &reference, &front(), None).contains("units"));
}

#[test]
fn the_measure_can_be_the_distance_between_two_named_nodes() {
    let ball = |x: f64| {
        glb_with(&[sphere("ball", [x, 0.0, 0.0], 1.0)], |doc, _| {
            let nodes = doc["nodes"].as_array_mut().unwrap();
            nodes.push(json!({ "name": "low", "translation": [0, -0.25, 0] }));
            nodes.push(json!({ "name": "high", "translation": [0, 0.25, 0] }));
            doc["scenes"][0]["nodes"] = json!([0, 1, 2]);
        })
    };
    let views = json!({ "size": 512, "measure": { "from": "low", "to": "high" }, "views": [{ "name": "v" }] });
    let r = run(&ball(0.2), &ball(0.0), &views, None).json;
    assert_eq!(num(&r["measure"]), 0.5);
    near(&r["views"]["v"]["outline_max"]["value"], 40.0, pixel(512.0, [2.0; 3], 0.5));
}

#[test]
fn damaged_files_give_errors_and_never_panic() {
    let good = glb(&[cuboid("box", [-1.0; 3], [1.0; 3])]);
    let views = json!({ "size": 16, "views": [{ "name": "v" }] }).to_string();
    for n in 0..good.len() {
        assert!(compare(&good[..n], &good, &views, None, false).is_err(), "cut at {n}");
    }
    let mut s = 1u64;
    for i in 0..4000 {
        let mut bad = good.clone();
        for _ in 0..1 + i % 3 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let at = s as usize % bad.len();
            bad[at] = (s >> 32) as u8;
        }
        let _ = compare(&bad, &good, &views, None, false);
    }
    let edits: [(&str, fn(&mut Value)); 6] = [
        ("huge count", |d| d["accessors"][0]["count"] = json!(u64::MAX)),
        ("huge offset", |d| d["bufferViews"][0]["byteOffset"] = json!(u64::MAX)),
        ("node cycle", |d| d["nodes"][0]["children"] = json!([0])),
        ("sparse", |d| d["accessors"][0]["sparse"] = json!({})),
        ("extension", |d| d["extensionsRequired"] = json!(["KHR_draco_mesh_compression"])),
        ("no triangles", |d| d["meshes"][0]["primitives"][0]["mode"] = json!(1)),
    ];
    for (what, edit) in edits {
        let bad = glb_with(&[cuboid("box", [-1.0; 3], [1.0; 3])], |doc, _| edit(doc));
        assert!(compare(&bad, &good, &views, None, false).is_err(), "{what}");
    }
}

#[test]
fn negative_and_fractional_indices_are_errors() {
    let good = glb(&[cuboid("box", [-1.0; 3], [1.0; 3])]);
    let edits: [(&str, fn(&mut Value)); 9] = [
        ("mesh", |d| d["nodes"].as_array_mut().unwrap().push(json!({ "mesh": -1 }))),
        ("mesh", |d| d["nodes"].as_array_mut().unwrap().push(json!({ "mesh": 0.5 }))),
        ("children", |d| d["nodes"][0]["children"] = json!([-1])),
        ("children", |d| d["nodes"][0]["children"] = json!([1.5])),
        ("nodes", |d| d["scenes"][0]["nodes"] = json!([0, -1])),
        ("material", |d| d["meshes"][0]["primitives"][0]["material"] = json!(-1)),
        ("mode", |d| d["meshes"][0]["primitives"][0]["mode"] = json!(4.5)),
        ("byteOffset", |d| d["accessors"][0]["byteOffset"] = json!(-4)),
        ("unsigned", |d| d["accessors"][1]["componentType"] = json!(5126)),
    ];
    for (what, edit) in edits {
        let bad = glb_with(&[cuboid("box", [-1.0; 3], [1.0; 3])], |doc, _| {
            edit(doc);
            let n = doc["nodes"].as_array().unwrap().len();
            if n > 1 {
                doc["scenes"][0]["nodes"] = json!((0..n).collect::<Vec<_>>());
            }
        });
        let e = error(&bad, &good, &front(), None);
        assert!(e.contains(what), "{what}: {e}");
    }
}

/// One mesh shared by many nodes, so that a small file expands to a lot.
fn shared(shape: Shape, nodes: usize) -> Vec<u8> {
    glb_with(&[shape], |doc, _| {
        doc["nodes"] = json!(vec![json!({ "mesh": 0 }); nodes]);
        doc["scenes"][0]["nodes"] = json!((0..nodes).collect::<Vec<_>>());
    })
}

#[test]
fn small_files_cannot_expand_without_limit() {
    let good = glb(&[cuboid("box", [-1.0; 3], [1.0; 3])]);
    let small = json!({ "size": 64, "views": [{ "name": "v" }] });
    // 20,000 loose triangles have 60,000 vertices; 70 copies stay below the triangle limit.
    let mut loose = cuboid("box", [-1.0; 3], [1.0; 3]);
    loose.verts = (0..60_000).map(|i| [(i % 3) as f64 * 1e-3, 0.0, (i % 2) as f64 * 1e-3]).collect();
    loose.tris = (0..20_000).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]).collect();
    assert!(error(&shared(loose.clone(), 70), &good, &small, None).contains("vertices"));
    assert!(error(&shared(loose, 101), &good, &small, None).contains("vertices"));
    assert!(error(&shared(cuboid("box", [-1.0; 3], [1.0; 3]), 100_001), &good, &small, None).contains("parts"));
    // Every morph target is decoded for every use of the mesh.
    let morphs = glb_with(&[cuboid("box", [-1.0; 3], [1.0; 3])], |doc, _| {
        doc["meshes"][0]["primitives"][0]["targets"] = json!(vec![json!({ "POSITION": 0 }); 30_000]);
        doc["nodes"] = json!(vec![json!({ "mesh": 0 }); 70]);
        doc["scenes"][0]["nodes"] = json!((0..70).collect::<Vec<_>>());
    });
    assert!(error(&morphs, &good, &small, None).contains("morph target vertices"));
    // The joint list is counted before it is read: its entries are not even numbers.
    let joints = glb_with(&[cuboid("box", [-1.0; 3], [1.0; 3])], |doc, _| {
        doc["nodes"][0]["skin"] = json!(0);
        doc["skins"] = json!([{ "joints": vec!["x"; 500_001] }]);
    });
    assert!(error(&joints, &good, &small, None).contains("skin joints"));
}

#[test]
fn large_skins_are_read_quickly() {
    // 100,000 joints used by 50 primitives. Searching the node list for every joint would take
    // minutes; the limit below leaves a slow machine a hundred times what a common one needs.
    let joints = 100_000;
    let mut s = cuboid("box", [-1.0; 3], [1.0; 3]);
    s.node = json!({ "skin": 0 });
    let file = glb_with(&[s], |doc, bin| {
        let start = bin.len();
        (0..8).for_each(|_| bin.extend([0u8, 0, 0, 0, 255, 0, 0, 0]));
        let view = json!({ "buffer": 0, "byteOffset": start, "byteLength": 64, "byteStride": 8 });
        doc["bufferViews"].as_array_mut().unwrap().push(view);
        let accs = doc["accessors"].as_array_mut().unwrap();
        accs.push(json!({ "bufferView": 2, "componentType": 5121, "count": 8, "type": "VEC4" }));
        accs.push(json!({ "bufferView": 2, "byteOffset": 4, "componentType": 5121, "normalized": true, "count": 8, "type": "VEC4" }));
        let mut prim = doc["meshes"][0]["primitives"][0].clone();
        prim["attributes"]["JOINTS_0"] = json!(2);
        prim["attributes"]["WEIGHTS_0"] = json!(3);
        doc["meshes"][0]["primitives"] = json!(vec![prim; 50]);
        doc["nodes"].as_array_mut().unwrap().extend((0..joints).map(|_| json!({})));
        doc["scenes"][0]["nodes"] = json!((0..=joints).collect::<Vec<_>>());
        doc["skins"] = json!([{ "joints": (1..=joints).collect::<Vec<_>>() }]);
    });
    let start = std::time::Instant::now();
    let good = glb(&[cuboid("box", [-1.0; 3], [1.0; 3])]);
    let r = run(&file, &good, &json!({ "size": 64, "views": [{ "name": "v" }] }), None).json;
    assert_eq!(num(&r["views"]["v"]["iou"]["figure"]), 100.0);
    assert!(start.elapsed().as_secs_f64() < 60.0, "took {:?}", start.elapsed());
}

#[test]
fn drawing_work_and_view_count_have_a_limit() {
    let good = glb(&[cuboid("box", [-1.0; 3], [1.0; 3])]);
    let views = |n: usize| json!({ "size": 16, "views": (0..n).map(|i| json!({ "name": format!("v{i}"), "yaw": i })).collect::<Vec<_>>() });
    assert_eq!(run(&good, &good, &views(512), None).exit_code, 0);
    assert!(error(&good, &good, &views(513), None).contains("at most 512 views"));
    // Many triangles that each cover most of a large image, but only in the last view. The error
    // comes before anything is drawn: the first view would already fail for its missing picture.
    let stacked = shared(cuboid("box", [-1.0; 3], [1.0; 3]), 10_000);
    let frame = json!({ "center": [0, 0, 0], "height": 2 });
    let mut views = json!({ "size": 4096, "frame": frame, "colors": { "empty": ["#000000"] },
        "views": [{ "name": "a", "ref": "none.png", "camera": { "scale": 1 } }, { "name": "b" }] });
    let e = error(&stacked, &good, &views, None);
    assert!(e.contains("pixel visits"), "{e}");
    views["views"][1]["camera"] = json!({ "scale": 1 });
    assert!(error(&stacked, &good, &views, None).contains("none.png"));
    // The same for a sweep.
    let e = error(&stacked, &good, &json!({ "frame": frame, "sweep": { "size": 4096 } }), None);
    assert!(e.contains("pixel visits"), "{e}");
}

#[test]
fn many_touching_regions_do_not_exhaust_a_run() {
    // 24 regions side by side in 72 views, which used to be refused after most of the work.
    let bars: Vec<Shape> = (0..24).map(|i| cuboid(&format!("r{i:02}"), [i as f64, 0.0, 0.0], [i as f64 + 1.0, 9.0, 24.0])).collect();
    let file = glb(&bars);
    let regions: serde_json::Map<_, _> = (0..24).map(|i| (format!("r{i:02}"), json!([format!("r{i:02}")]))).collect();
    let views: Vec<Value> = (0..72).map(|i| json!({ "name": format!("v{i}"), "yaw": 5 * i })).collect();
    let limits = json!({ "limits": [{ "view": "*", "metric": "inner_max:r00|r01", "max": 0 }] });
    assert_eq!(run(&file, &file, &json!({ "size": 1024, "regions": regions, "views": views }), Some(limits)).exit_code, 0);
}

#[test]
fn overlays_are_one_deterministic_png_per_view() {
    let (reference, model) = (head_glb(0.0), head_glb(14.0));
    let views = head_views().to_string();
    let draw = || compare(&model, &reference, &views, None, true).unwrap();
    let (a, b) = (draw(), draw());
    assert_eq!(a.overlays.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["front", "quarter", "side", "back", "tilted"]);
    for (name, png) in &a.overlays {
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "{name}");
        assert_eq!(&png[16..24], &[0, 0, 2, 0, 0, 0, 2, 0], "{name}");
    }
    assert!(a.json == b.json && a.overlays == b.overlays);
}

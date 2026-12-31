//! Morph weights and visibility by yaw, and the sweep of `mmcad_render::compare`.

mod common;

use common::*;
use mmcad_render::{compare, Job, Report};
use serde_json::{json, Value};

fn run(model: &[u8], reference: Option<&[u8]>, views: &Value, limits: Option<Value>) -> Result<Report, String> {
    let limits = limits.map(|l| l.to_string());
    compare(&Job { model, reference, views: &views.to_string(), limits: limits.as_deref(), ..Job::default() })
}

fn iou(model: &[u8], reference: &[u8], views: &Value, view: &str) -> f64 {
    run(model, Some(reference), views, None).unwrap().json["views"][view]["iou"]["figure"].as_f64().unwrap()
}

/// Add morph targets to the first shape. Each target moves the listed vertices (Z up).
fn morphed(shapes: &[Shape], targets: &[(&str, &[(usize, P3)])], edit: impl FnOnce(&mut Value)) -> Vec<u8> {
    glb_with(shapes, |doc, bin| {
        let count = shapes[0].verts.len();
        let mut list = vec![];
        for (_, moves) in targets {
            let start = bin.len();
            for v in 0..count {
                let d = moves.iter().find(|m| m.0 == v).map_or([0.0; 3], |m| m.1);
                [d[0], d[2], -d[1]].iter().for_each(|&c| bin.extend((c as f32).to_le_bytes()));
            }
            let view = doc["bufferViews"].as_array().unwrap().len();
            doc["bufferViews"].as_array_mut().unwrap().push(json!({ "buffer": 0, "byteOffset": start, "byteLength": 12 * count }));
            let acc = doc["accessors"].as_array().unwrap().len();
            doc["accessors"].as_array_mut().unwrap().push(json!({ "bufferView": view, "componentType": 5126, "count": count, "type": "VEC3" }));
            list.push(json!({ "POSITION": acc }));
        }
        doc["meshes"][0]["primitives"][0]["targets"] = json!(list);
        doc["meshes"][0]["extras"] = json!({ "targetNames": targets.iter().map(|t| t.0).collect::<Vec<_>>() });
        edit(doc);
    })
}

const TOP: [usize; 4] = [4, 5, 6, 7];

fn all(by: P3, of: &[usize]) -> Vec<(usize, P3)> {
    of.iter().map(|&v| (v, by)).collect()
}

fn bar(height: f64) -> Shape {
    cuboid("bar", [-1.0, -1.0, 0.0], [1.0, 1.0, height])
}

/// A fixed frame, so that the reference may be any of the bars.
fn views(list: Value) -> Value {
    json!({ "size": 200, "frame": { "center": [0, 0, 2], "height": 6 }, "views": list })
}

#[test]
fn morph_weights_come_from_the_file_the_table_and_the_view() {
    let up = all([0.0, 0.0, 2.0], &TOP);
    let model = morphed(&[bar(2.0)], &[("up", &up)], |_| {});
    let height = |views: &Value, view: &str| {
        let hits: Vec<f64> = [2.0, 2.5, 3.0, 3.5, 4.0].into_iter().filter(|&h| iou(&model, &glb(&[bar(h)]), views, view) == 100.0).collect();
        assert_eq!(hits.len(), 1, "{views}");
        hits[0]
    };
    let mut v = views(json!([{ "name": "a" }, { "name": "b", "yaw": 90 }, { "name": "c", "yaw": -90 }, { "name": "own", "yaw": 90, "morphs": { "up": 0.25 } }]));
    assert_eq!(["a", "b", "c", "own"].map(|n| height(&v, n)), [2.0, 2.0, 2.0, 2.5]);
    // Linear between the points, for any yaw, also through 0 and below it.
    v["morphs"] = json!([{ "name": "up", "at": [[60, 0.75], [120, 1.25], [300, 0.5], [340, 0.5]] }]);
    assert_eq!(["b", "own"].map(|n| height(&v, n)), [4.0, 2.5]);
    let c = json!([{ "name": "up", "at": [[180, 0], [360, 1]] }]);
    v["morphs"] = c;
    assert_eq!(height(&v, "c"), 3.0);

    // Weights stored in the file hold until something else is given; the node goes before the mesh.
    let plain = views(json!([{ "name": "a" }]));
    let stored = |node: Option<f64>, mesh: f64| {
        morphed(&[bar(2.0)], &[("up", &up)], |doc| {
            doc["meshes"][0]["weights"] = json!([mesh]);
            node.iter().for_each(|w| doc["nodes"][0]["weights"] = json!([w]));
        })
    };
    assert_eq!(iou(&stored(None, 0.5), &glb(&[bar(3.0)]), &plain, "a"), 100.0);
    assert_eq!(iou(&stored(Some(1.0), 0.5), &glb(&[bar(4.0)]), &plain, "a"), 100.0);
    let zero = views(json!([{ "name": "a", "morphs": { "up": 0 } }]));
    assert_eq!(iou(&stored(Some(1.0), 0.5), &glb(&[bar(2.0)]), &zero, "a"), 100.0);
    // A target without a name is called by its number.
    let unnamed = morphed(&[bar(2.0)], &[("up", &up)], |doc| doc["meshes"][0]["extras"] = json!({}));
    let one = views(json!([{ "name": "a", "morphs": { "0": 1 } }]));
    assert_eq!(iou(&unnamed, &glb(&[bar(4.0)]), &one, "a"), 100.0);
}

#[test]
fn several_morphs_add_up_under_node_transforms_and_skins() {
    let up = all([0.0, 0.0, 2.0], &TOP);
    let right = all([1.0, 0.0, 0.0], &[0, 1, 2, 3, 4, 5, 6, 7]);
    let targets: [(&str, &[(usize, P3)]); 2] = [("up", &up), ("right", &right)];
    let v = views(json!([{ "name": "a", "morphs": { "up": 0.5, "right": -0.5 } }, { "name": "b", "yaw": 40, "pitch": 20, "morphs": { "up": 0.5, "right": -0.5 } }]));
    let want = glb(&[cuboid("bar", [-1.5, -1.0, 0.0], [0.5, 1.0, 3.0])]);
    let same = |model: &[u8], what: &str| ["a", "b"].iter().for_each(|n| assert_eq!(iou(model, &want, &v, n), 100.0, "{what} {n}"));
    same(&morphed(&[bar(2.0)], &targets, |_| {}), "plain");
    // Half as large, turned by 180 degrees about the up axis and doubled again by its node.
    let mut small = bar(2.0);
    small.verts.iter_mut().for_each(|p| *p = [-p[0] / 2.0, -p[1] / 2.0, p[2] / 2.0]);
    let flip = |m: &[(usize, P3)]| m.iter().map(|(v, d)| (*v, [-d[0] / 2.0, -d[1] / 2.0, d[2] / 2.0])).collect::<Vec<_>>();
    let (u, r) = (flip(&up), flip(&right));
    small.node = json!({ "scale": [2, 2, 2], "rotation": [0, 1, 0, 0] });
    same(&morphed(&[small.clone()], &[("up", &u), ("right", &r)], |_| {}), "node");
    // The same transform as a joint: morphs come before the skin.
    small.node = json!({ "skin": 0 });
    let skinned = glb_with(&[small], |doc, bin| {
        let start = bin.len();
        (0..8).for_each(|_| bin.extend([0u8, 0, 0, 0, 255, 0, 0, 0]));
        for moves in [&u, &r] {
            for vert in 0..8 {
                let d = moves.iter().find(|m| m.0 == vert).map_or([0.0; 3], |m| m.1);
                [d[0], d[2], -d[1]].iter().for_each(|&c| bin.extend((c as f32).to_le_bytes()));
            }
        }
        let list = doc["bufferViews"].as_array_mut().unwrap();
        list.push(json!({ "buffer": 0, "byteOffset": start, "byteLength": 64, "byteStride": 8 }));
        list.push(json!({ "buffer": 0, "byteOffset": start + 64, "byteLength": 192 }));
        let accs = doc["accessors"].as_array_mut().unwrap();
        accs.push(json!({ "bufferView": 2, "componentType": 5121, "count": 8, "type": "VEC4" }));
        accs.push(json!({ "bufferView": 2, "byteOffset": 4, "componentType": 5121, "normalized": true, "count": 8, "type": "VEC4" }));
        accs.push(json!({ "bufferView": 3, "componentType": 5126, "count": 8, "type": "VEC3" }));
        accs.push(json!({ "bufferView": 3, "byteOffset": 96, "componentType": 5126, "count": 8, "type": "VEC3" }));
        let prim = &mut doc["meshes"][0]["primitives"][0];
        prim["attributes"]["JOINTS_0"] = json!(2);
        prim["attributes"]["WEIGHTS_0"] = json!(3);
        prim["targets"] = json!([{ "POSITION": 4 }, { "POSITION": 5 }]);
        doc["meshes"][0]["extras"] = json!({ "targetNames": ["up", "right"] });
        doc["nodes"].as_array_mut().unwrap().push(json!({ "scale": [2, 2, 2], "rotation": [0, 1, 0, 0] }));
        doc["scenes"][0]["nodes"] = json!([0, 1]);
        doc["skins"] = json!([{ "joints": [1] }]);
    });
    same(&skinned, "skin");
}

/// A morph target stored as a sparse accessor, with or without data of its own.
fn sparse(with_base: bool, edit: impl FnOnce(&mut Value)) -> Vec<u8> {
    glb_with(&[bar(2.0)], |doc, bin| {
        let start = bin.len();
        TOP.iter().for_each(|&i| bin.extend((i as u16).to_le_bytes()));
        for _ in TOP {
            [0f32, 2.0, 0.0].iter().for_each(|c| bin.extend(c.to_le_bytes()));
        }
        // Data that has to be replaced: nothing may be left of it at the listed vertices.
        for v in 0..8 {
            [0f32, if v < 4 { 0.0 } else { 77.0 }, 0.0].iter().for_each(|c| bin.extend(c.to_le_bytes()));
        }
        let list = doc["bufferViews"].as_array_mut().unwrap();
        list.push(json!({ "buffer": 0, "byteOffset": start, "byteLength": 8 }));
        list.push(json!({ "buffer": 0, "byteOffset": start + 8, "byteLength": 48 }));
        list.push(json!({ "buffer": 0, "byteOffset": start + 56, "byteLength": 96 }));
        let mut acc = json!({ "componentType": 5126, "count": 8, "type": "VEC3", "sparse": { "count": 4,
            "indices": { "bufferView": 2, "componentType": 5123 }, "values": { "bufferView": 3 } } });
        if with_base {
            acc["bufferView"] = json!(4);
        }
        edit(&mut acc);
        doc["accessors"].as_array_mut().unwrap().push(acc);
        doc["meshes"][0]["primitives"][0]["targets"] = json!([{ "POSITION": 2 }]);
        doc["meshes"][0]["extras"] = json!({ "targetNames": ["up"] });
    })
}

#[test]
fn sparse_accessors_are_read() {
    let v = views(json!([{ "name": "a", "morphs": { "up": 0.5 } }]));
    let want = glb(&[bar(3.0)]);
    for with_base in [false, true] {
        assert_eq!(iou(&sparse(with_base, |_| {}), &want, &v, "a"), 100.0, "base {with_base}");
    }
    let edits: [(&str, fn(&mut Value)); 6] = [
        ("outside", |a| a["sparse"]["count"] = json!(4000)),
        // Read as indices, the values do not rise.
        ("rising", |a| a["sparse"]["indices"]["bufferView"] = json!(3)),
        ("empty", |a| a["sparse"]["count"] = json!(0)),
        ("unsigned", |a| a["sparse"]["indices"]["componentType"] = json!(5122)),
        ("no bufferView", |a| a["sparse"]["values"] = json!({})),
        ("differs from POSITION", |a| a["count"] = json!(9)),
    ];
    for (want_text, edit) in edits {
        let e = run(&sparse(false, edit), Some(&want), &v, None).err().unwrap();
        assert!(e.contains(want_text), "{want_text}: {e}");
    }
}

#[test]
fn hidden_parts_are_left_out_at_their_yaw() {
    let top = cuboid("top", [-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]);
    let (model, long, short) = (glb(&[bar(2.0), top]), glb(&[bar(4.0)]), glb(&[bar(2.0)]));
    let mut v = views(json!([{ "name": "a" }, { "name": "b", "yaw": 90 }, { "name": "c", "yaw": -90 }, { "name": "d", "yaw": 270.5 }]));
    let hidden = |v: &Value| ["a", "b", "c", "d"].map(|n| (iou(&model, &long, v, n) == 100.0, iou(&model, &short, v, n) == 100.0)).map(|(l, s)| (l != s).then_some(s).unwrap());
    assert_eq!(hidden(&v), [false; 4]);
    for (parts, from, to, want) in [
        ("top_node", 90.0, 270.5, [false, true, true, false]),
        ("top_m*", -100.0, 1.0, [true, false, true, true]),
        ("top_node", 0.0, 360.0, [true; 4]),
    ] {
        v["hidden"] = json!([{ "parts": [parts], "from": from, "to": to }]);
        assert_eq!(hidden(&v), want, "{parts} {from} {to}");
    }
    // Without a range the part is never drawn. A material name does not hide anything.
    v["hidden"] = json!([{ "parts": ["top_node"] }]);
    assert_eq!(hidden(&v), [true; 4]);
    v["hidden"] = json!([{ "parts": ["top"] }]);
    assert!(run(&model, Some(&long), &v, None).err().unwrap().contains("matches no node"));
}

fn jumps(model: &[u8], views: &Value) -> Vec<Value> {
    run(model, None, views, None).unwrap().json["sweep"]["jumps"].as_array().unwrap().clone()
}

fn steps(jumps: &[Value]) -> Vec<(f64, f64)> {
    jumps.iter().map(|j| (j["from"].as_f64().unwrap(), j["to"].as_f64().unwrap())).collect()
}

#[test]
fn a_sweep_finds_the_step_and_the_place_where_something_switches() {
    let patch = cuboid("patch", [-0.3, -1.1, 3.0], [0.3, 1.1, 3.4]);
    let model = glb(&[bar(4.0), patch]);
    // Turning alone is no jump.
    assert_eq!(jumps(&model, &json!({ "sweep": {} })), Vec::<Value>::new());
    let views = json!({ "sweep": {}, "hidden": [{ "parts": ["patch*"], "from": 20, "to": 171 }] });
    let found = jumps(&model, &views);
    assert_eq!(steps(&found), [(19.0, 20.0), (170.0, 171.0)]);
    assert_eq!(found[0]["materials"][0], json!(["patch", "bar"]));
    assert_eq!(found[1]["materials"][0], json!(["bar", "patch"]));
    // The bar is 4 of a diagonal of 4.9 high, which fills 0.9 of 512 pixels; the patch is at 3.2.
    let px = |i: usize| found[0]["px"][i].as_f64().unwrap();
    assert!((px(1) - (256.0 - 1.2 * 0.9 * 512.0 / 4.9)).abs() < 24.0 && (px(0) - 256.0).abs() < 60.0, "{found:?}");
    assert!(found[0]["changed"].as_f64().unwrap() > 60.0 && found[0]["usual"].as_f64().unwrap() < 30.0);
    // A switch between the last and the first step of the circle, and one inside a part of it.
    let at = |from: f64, to: f64, sweep: Value| steps(&jumps(&model, &json!({ "sweep": sweep, "hidden": [{ "parts": ["patch*"], "from": from, "to": to }] })));
    assert_eq!(at(0.0, 165.0, json!({})), [(164.0, 165.0), (359.0, 360.0)]);
    assert_eq!(at(20.0, 165.0, json!({ "from": -10, "to": 30, "step": 0.5 })), [(19.5, 20.0)]);
    assert_eq!(at(20.0, 165.0, json!({ "from": 30, "to": 90 })), []);
}

/// Two balls that go around each other change many cells by more than `min` in every step.
#[test]
fn steady_movement_is_no_jump_even_above_the_least_change() {
    let balls = glb(&[sphere("a", [1.0, 0.0, 0.0], 1.0), sphere("b", [-1.0, 0.0, 0.0], 1.0)]);
    assert_eq!(jumps(&balls, &json!({ "sweep": { "min": 4 } })), Vec::<Value>::new());
}

/// The last step of a full circle is followed by the first one.
#[test]
fn where_a_full_circle_starts_does_not_matter() {
    let model = glb(&[bar(4.0)]);
    let from = |start: i32| {
        let found = steps(&jumps(&model, &json!({ "sweep": { "from": start, "to": start + 360, "min": 5 } })));
        let mut at: Vec<i32> = found.iter().map(|s| (s.0 as i32).rem_euclid(360)).collect();
        at.sort_unstable();
        at
    };
    let want = from(0);
    for start in [1, 2, 3, 44, 88, 90, 137] {
        assert_eq!(from(start), want, "from {start}");
    }
}

#[test]
fn a_sweep_sees_morphs_that_jump_but_not_those_that_glide() {
    let up = all([0.0, 0.0, 1.0], &TOP);
    let model = morphed(&[bar(3.0)], &[("up", &up)], |_| {});
    let with = |at: Value| steps(&jumps(&model, &json!({ "sweep": {}, "morphs": [{ "name": "up", "at": at }] })));
    assert_eq!(with(json!([[0, 0], [100, 0], [100, 1], [200, 1], [360, 0]])), [(99.0, 100.0)]);
    assert_eq!(with(json!([[0, 0], [180, 1], [360, 0]])), []);
}

#[test]
fn jumps_can_be_limited_and_need_no_reference() {
    let patch = cuboid("patch", [-0.3, -1.1, 3.0], [0.3, 1.1, 3.4]);
    let model = glb(&[bar(4.0), patch]);
    let v = json!({ "sweep": { "size": 256 }, "hidden": [{ "parts": ["patch*"], "from": 20, "to": 171 }] });
    let with = |max: usize| run(&model, None, &v, Some(json!({ "max_jumps": max }))).unwrap();
    assert_eq!(with(2).exit_code, 0);
    let r = with(1);
    assert_eq!((r.exit_code, &r.json["violations"]), (2, &json!([{ "code": "compare_jumps", "severity": "error", "value": 2, "max": 1 }])));
    // Views and a sweep can share a run; the views still need their reference.
    let mut both = v.clone();
    both["views"] = json!([{ "name": "a" }]);
    assert!(run(&model, None, &both, None).err().unwrap().contains("a reference .glb is needed"));
    let r = run(&model, Some(&model), &both, None).unwrap().json;
    assert_eq!((r["views"]["a"]["iou"]["figure"].as_f64(), r["sweep"]["jumps"].as_array().unwrap().len()), (Some(100.0), 2));
}

/// Every step of a flicker is a jump. There is no quiet step next to it to compare with.
#[test]
fn jumps_in_every_step_are_found() {
    let patch = cuboid("patch", [-0.3, -1.1, 3.0], [0.3, 1.1, 3.4]);
    let model = glb(&[bar(4.0), patch]);
    let flicker = |at: &[f64], sweep: Value| {
        let hidden: Vec<Value> = at.iter().map(|y| json!({ "parts": ["patch*"], "from": y, "to": y + 1.0 })).collect();
        jumps(&model, &json!({ "sweep": sweep, "hidden": hidden }))
    };
    let found = flicker(&[20.0, 22.0], json!({}));
    assert_eq!(steps(&found), [(19.0, 20.0), (20.0, 21.0), (21.0, 22.0), (22.0, 23.0)]);
    assert_eq!((&found[0]["parts"], &found[0]["morphs"]), (&json!(["patch_node"]), &json!([])));
    // From the side the patch shows only its edges, but it does so in every step of the circle.
    let every: Vec<f64> = (0..180).map(|i| 2.0 * i as f64).collect();
    assert_eq!(flicker(&every, json!({})).len(), 360);
    // At the ends of a sweep there are fewer neighbours.
    assert_eq!(flicker(&every, json!({ "from": 10, "to": 14 })).len(), 4);
    let limit = Some(json!({ "max_jumps": 0 }));
    let v = json!({ "sweep": {}, "hidden": [{ "parts": ["patch*"], "from": 20, "to": 21 }, { "parts": ["patch*"], "from": 22, "to": 23 }] });
    assert_eq!(run(&model, None, &v, limit).unwrap().exit_code, 2);

    let up = all([0.0, 0.0, 0.6], &TOP);
    let model = morphed(&[bar(3.0)], &[("up", &up)], |_| {});
    let saw = |from: usize, to: usize| {
        let points: Vec<Value> = (from..to).flat_map(|i| [json!([i, i % 2]), json!([i, 1 - i % 2])]).collect();
        jumps(&model, &json!({ "sweep": {}, "morphs": [{ "name": "up", "at": points }] }))
    };
    let found = saw(20, 30);
    assert_eq!(steps(&found), (19..29).map(|i| (i as f64, i as f64 + 1.0)).collect::<Vec<_>>());
    assert_eq!((&found[0]["parts"], &found[0]["morphs"]), (&json!([]), &json!(["up"])));
    assert_eq!(saw(0, 360).len(), 360);
}

/// A part that shrinks to nothing in the step in which it is hidden: each of the two hides the other.
#[test]
fn a_switch_and_a_morph_in_the_same_step_are_seen() {
    let flat = all([0.0, 0.0, -2.0], &TOP);
    let model = morphed(&[bar(2.0), cuboid("base", [-1.0, -1.0, -1.0], [1.0, 1.0, 0.0])], &[("flat", &flat)], |_| {});
    let both = json!({ "sweep": {}, "hidden": [{ "parts": ["bar*"], "from": 50, "to": 300 }],
        "morphs": [{ "name": "flat", "at": [[50, 0], [50, 1], [300, 1], [300, 0]] }] });
    let found = jumps(&model, &both);
    assert_eq!(steps(&found), [(49.0, 50.0), (299.0, 300.0)]);
    assert_eq!((&found[0]["parts"], &found[0]["morphs"]), (&json!(["bar_node"]), &json!(["flat"])));
}

/// Eyebrows and lines are thinner than a cell and may lie on the border between two of them.
#[test]
fn thin_parts_that_switch_are_found() {
    let per_px = 24f64.sqrt() / (0.9 * 512.0);
    let hidden = json!([{ "parts": ["line*"], "from": 20, "to": 340 }]);
    for px in [1.0, 2.0, 4.0, 6.0, 8.0] {
        for tilt in [0.0, 0.7] {
            let w = px * per_px / 2.0;
            let mut line = cuboid("line", [-w, -1.02, 2.0], [w, -1.0, 3.0]);
            line.verts.iter_mut().for_each(|v| v[0] += (v[2] - 2.5) * tilt);
            let model = glb(&[bar(4.0), line]);
            let found = jumps(&model, &json!({ "sweep": {}, "hidden": hidden }));
            assert_eq!(steps(&found), [(19.0, 20.0), (339.0, 340.0)], "{px} px, tilt {tilt}");
        }
    }
    // What nobody can see is no jump, and `min_px` says how much that is.
    let inside = glb(&[bar(4.0), cuboid("line", [-0.5, -0.5, 1.0], [0.5, 0.5, 2.0])]);
    assert_eq!(jumps(&inside, &json!({ "sweep": { "min_px": 1 }, "hidden": hidden })), Vec::<Value>::new());
    let model = glb(&[bar(4.0), cuboid("line", [-0.02, -1.02, 2.0], [0.02, -1.0, 3.0])]);
    assert_eq!(jumps(&model, &json!({ "sweep": { "min_px": 2000 }, "hidden": hidden })), Vec::<Value>::new());
    assert!(run(&model, None, &json!({ "sweep": { "min_px": 0 } }), None).err().unwrap().contains("at least 1"));
}

/// The same lines, folded away by a morph instead of being left out.
#[test]
fn thin_parts_that_a_morph_changes_are_found() {
    let per_px = 24f64.sqrt() / (0.9 * 512.0);
    let model = |px: f64, long: f64, by: P3| {
        let (w, long) = (px * per_px / 2.0, long * per_px);
        let line = cuboid("line", [-w, -1.02, 2.0], [w, -1.0, 2.0 + long]);
        let moves = if by == [0.0; 3] { all([0.0, 0.0, -long], &TOP) } else { all(by, &[0, 1, 2, 3, 4, 5, 6, 7]) };
        morphed(&[line, bar(4.0)], &[("fold", &moves)], |_| {})
    };
    let with = |model: &[u8], at: &Value| {
        let found = jumps(model, &json!({ "sweep": {}, "morphs": [{ "name": "fold", "at": at }] }));
        assert!(found.iter().all(|j| j["morphs"] == json!(["fold"])), "{found:?}");
        steps(&found)
    };
    let once = json!([[20, 0], [20, 1], [340, 1], [340, 0]]);
    for (px, long) in [(1.0, 94.0), (2.0, 94.0), (4.0, 94.0), (6.0, 94.0), (6.0, 180.0)] {
        assert_eq!(with(&model(px, long, [0.0; 3]), &once), [(19.0, 20.0), (339.0, 340.0)], "{px} x {long} folds");
        // It jumps to the side by 30 pixels.
        assert_eq!(with(&model(px, long, [30.0 * per_px, 0.0, 0.0]), &once), [(19.0, 20.0), (339.0, 340.0)], "{px} x {long} moves");
    }
    // A glide that goes on after the jump, or leads to it, does not hide it. One or two steps are no
    // glide yet, so they may be listed as well.
    let morph_jumps = |model: &[u8], at: Vec<Value>| {
        let mut found = jumps(model, &json!({ "sweep": {}, "morphs": [{ "name": "fold", "at": at }] }));
        found.retain(|j| j["morphs"] == json!(["fold"]));
        steps(&found)
    };
    for (px, long, far) in [(4.0, 94.0, 30.0), (1.0, 94.0, 100.0), (2.0, 180.0, 60.0)] {
        let model = model(px, long, [far * per_px, 0.0, 0.0]);
        for (jump, glide) in [(0.8, 1), (0.6, 2), (0.5, 2), (0.5, 3), (0.4, 4), (0.3, 7), (0.5, 10), (0.7, 20)] {
            let slow = |i: usize| (1.0 - jump) * i as f64 / glide as f64;
            let end = 20 + glide;
            let mut after = vec![json!([20, 0])];
            after.extend((0..=glide).map(|i| json!([20 + i, jump + slow(i)])));
            let mut before: Vec<Value> = (0..=glide).map(|i| json!([20 + i, slow(i)])).collect();
            before.push(json!([end + 1, 1]));
            for (mut at, from) in [(after, 19.0), (before, end as f64)] {
                at.extend([json!([200, 1]), json!([260, 0])]);
                let mut found = morph_jumps(&model, at);
                if glide < 3 {
                    found.retain(|j| j.0 == from);
                }
                assert_eq!(found, [(from, from + 1.0)], "{px} x {long}, {far} px: {jump}, {glide} steps");
            }
        }
        // It stops on the way.
        let at = [[20.0, 0.0], [21.0, 0.3], [22.0, 0.3], [23.0, 0.5], [24.0, 0.8], [25.0, 1.0], [200.0, 1.0], [260.0, 0.0]];
        assert!(morph_jumps(&model, at.iter().map(|p| json!(p)).collect()).contains(&(20.0, 21.0)), "{px} x {long}");
    }
    // In every step, and seen from the front all the time.
    let saw: Vec<Value> = (0..=40).map(|i| json!([i, i % 2])).collect();
    let v = json!({ "sweep": { "from": 0, "to": 40 }, "morphs": [{ "name": "fold", "at": saw }] });
    assert_eq!(jumps(&model(1.0, 94.0, [0.0; 3]), &v).len(), 40);
}

/// A morph that glides makes no jump: not where it starts, ends or turns back, and not with an
/// outline so long that a fraction of a pixel changes many of them.
#[test]
fn gliding_morphs_are_no_jumps() {
    let whole: Vec<usize> = (0..8).collect();
    let tables = [
        json!([[0, 0], [30, 0], [42, 1], [80, 1], [110, 0], [140, 1], [150, 0.2], [330, 0.2], [345, 0]]),
        json!((0..360).map(|d| json!([d, 0.5 - 0.5 * (3.0 * d as f64).to_radians().cos()])).collect::<Vec<_>>()),
        // The same in the steps that a table with few digits has.
        json!((0..360).map(|d| json!([d, (50.0 - 50.0 * (5.0 * d as f64).to_radians().cos()).round() / 100.0])).collect::<Vec<_>>()),
    ];
    let line = cuboid("line", [-0.01, -1.02, 2.0], [0.01, -1.0, 3.0]);
    let brow = cuboid("brow", [-0.5, -1.02, 3.2], [0.5, -1.0, 3.25]);
    for shapes in [[line, bar(4.0)], [brow, bar(4.0)], [bar(3.0), cuboid("base", [-1.0, -1.0, -1.0], [1.0, 1.0, 0.0])]] {
        for by in [[0.4, 0.0, 0.0], [0.0, 0.0, 0.5]] {
            let moves = all(by, if shapes[0].verts[4][2] == 3.0 && by[2] > 0.0 { &TOP } else { &whole });
            let model = morphed(&shapes, &[("glide", &moves)], |_| {});
            for at in &tables {
                let v = json!({ "sweep": {}, "morphs": [{ "name": "glide", "at": at }] });
                let r = run(&model, None, &v, None).unwrap().json["sweep"].clone();
                assert_eq!((&r["jumps"], &r["unseen"]), (&json!([]), &json!([])), "{by:?} {at}");
            }
        }
    }
}

/// A sweep over a part of the circle knows what the morph does before and after it.
#[test]
fn a_sweep_may_start_and_end_in_a_glide() {
    let whole = all([0.4, 0.0, 0.0], &[0, 1, 2, 3, 4, 5, 6, 7]);
    let line = cuboid("line", [-0.01, -1.02, 2.0], [0.01, -1.0, 3.0]);
    let model = morphed(&[line, bar(4.0)], &[("glide", &whole)], |_| {});
    let at = json!([[0, 1], [22, 0], [22, 1], [42, 1], [42, 0], [64, 1]]);
    for (from, to, expected) in [(20, 44, vec![(21.0, 22.0), (41.0, 42.0)]), (22, 41, vec![]), (5, 21, vec![]), (18, 22, vec![(21.0, 22.0)])] {
        let v = json!({ "sweep": { "from": from, "to": to }, "morphs": [{ "name": "glide", "at": at }] });
        let r = run(&model, None, &v, None).unwrap().json["sweep"].clone();
        assert_eq!((steps(r["jumps"].as_array().unwrap()), &r["unseen"]), (expected, &json!([])), "{from} to {to}");
    }
}

/// What switches exactly at the angle of an image belongs to one step, also if that angle has no
/// exact floating point number or is the seam of a full circle.
#[test]
fn a_switch_at_the_angle_of_an_image_counts_once() {
    let whole = all([0.3, 0.0, 0.0], &[0, 1, 2, 3, 4, 5, 6, 7]);
    let line = cuboid("line", [-0.02, -1.02, 2.0], [0.02, -1.0, 3.0]);
    let patch = cuboid("patch", [-0.7, -1.1, 0.5], [-0.3, -1.0, 1.0]);
    let model = morphed(&[line, bar(4.0), patch], &[("move", &whole)], |_| {});
    let round = |yaw: f64| (yaw.rem_euclid(360.0) * 1e6).round() / 1e6 % 360.0;
    // The steps in which the morph or the part switches, whether that shows or not.
    let check = |step: f64, from: f64, count: usize, k: usize| {
        let yaw = round(from + step * k as f64);
        let back = round(yaw + 90.0);
        let mut at = vec![(yaw, 0), (yaw, 1), (back, 1), (round(yaw + 120.0), 0)];
        at.sort_by(|a, b| a.0.total_cmp(&b.0));
        let v = json!({
            "sweep": { "from": from, "to": from + step * count as f64, "step": step, "size": 128 },
            "morphs": [{ "name": "move", "at": at }],
            "hidden": [{ "parts": ["patch*"], "from": yaw, "to": yaw + 90.0 }],
        });
        let r = run(&model, None, &v, None).unwrap().json["sweep"].clone();
        for (kind, name, times) in [("morphs", "move", 1), ("parts", "patch_node", if count < 60 { 1 } else { 2 })] {
            let lists = [&r["jumps"], &r["unseen"]].map(|l| l.as_array().unwrap());
            let found = lists.into_iter().flatten().filter(|j| j[kind].as_array().unwrap().contains(&json!(name)));
            let found: Vec<f64> = found.map(|j| j["from"].as_f64().unwrap()).collect();
            // Before or after the image at this angle.
            let near = |f: &&f64| ((*f - from) / step - k as f64 + 1.5).rem_euclid(360.0 / step) < 2.0;
            let what = format!("step {step} from {from}, {name} at {yaw}: {found:?}");
            assert_eq!((found.len(), found.iter().filter(near).count()), (times, 1), "{what}");
        }
    };
    for step in [0.1, 0.3, 0.6, 0.7, 1.2] {
        for from in [0.0, 10.0, -2.1, -7.2, 355.8] {
            (1..24).for_each(|k| check(step, from, 24, k));
        }
    }
    for step in [0.3, 0.6, 1.2] {
        let count = (360.0 / step as f64).round() as usize;
        for from in [0.0, 0.2, 4.2, -2.1, -7.2, 33.3] {
            [0, 1, count - 1].iter().for_each(|&k| check(step, from, count, k));
        }
    }
}

/// "0 jumps" must not hide that something has switched where the image cannot show it.
#[test]
fn switches_that_do_not_show_are_listed() {
    let unseen = |r: &Value| r["sweep"]["unseen"].clone();
    let one = |from: f64, parts: Value, morphs: Value| json!({ "from": from, "to": from + 1.0, "parts": parts, "morphs": morphs });
    // The same material in front of itself.
    let mut nose = cuboid("nose", [-0.3, -1.1, 3.0], [0.3, -1.0, 3.4]);
    nose.name[0] = "bar".into();
    let v = json!({ "sweep": { "from": -30, "to": 30 }, "hidden": [{ "parts": ["nose*"], "from": 5, "to": 100 }] });
    let r = run(&glb(&[bar(4.0), nose]), None, &v, None).unwrap().json;
    assert_eq!((&r["sweep"]["jumps"], unseen(&r)), (&json!([]), json!([one(4.0, json!(["nose_node"]), json!([]))])));
    let inside = cuboid("core", [-0.5, -0.5, 1.0], [0.5, 0.5, 2.0]);
    let v = json!({ "sweep": {}, "hidden": [{ "parts": ["core*"], "from": 20, "to": 340 }] });
    let r = run(&glb(&[bar(4.0), inside.clone()]), None, &v, Some(json!({ "max_jumps": 0 }))).unwrap();
    assert_eq!((r.exit_code, &r.json["sweep"]["jumps"]), (0, &json!([])));
    assert_eq!(unseen(&r.json), json!([one(19.0, json!(["core_node"]), json!([])), one(339.0, json!(["core_node"]), json!([]))]));
    // A morph that jumps where nobody sees it, together with a part that shows.
    let up = all([0.0, 0.0, 0.5], &TOP);
    let patch = cuboid("patch", [-0.3, -1.1, 3.0], [0.3, 1.1, 3.4]);
    let model = morphed(&[inside, bar(4.0), patch], &[("up", &up)], |_| {});
    let v = json!({ "sweep": {}, "hidden": [{ "parts": ["patch*"], "from": 50, "to": 200 }],
        "morphs": [{ "name": "up", "at": [[50, 0], [50, 1], [300, 1], [330, 0]] }] });
    let r = run(&model, None, &v, None).unwrap().json;
    assert_eq!(steps(r["sweep"]["jumps"].as_array().unwrap()), [(49.0, 50.0), (199.0, 200.0)]);
    assert_eq!(r["sweep"]["jumps"][0]["morphs"], json!([]));
    assert_eq!(unseen(&r), json!([one(49.0, json!([]), json!(["up"]))]));
}

/// Parts without a material are told apart by their mesh.
#[test]
fn a_switch_of_unnamed_materials_is_seen() {
    let model = glb_with(&[bar(4.0), cuboid("patch", [-0.3, -1.1, 3.0], [0.3, 1.1, 3.4])], |doc, _| {
        doc["materials"].as_array_mut().unwrap().iter_mut().for_each(|m| *m = json!({}));
    });
    let v = json!({ "sweep": {}, "hidden": [{ "parts": ["patch*"], "from": 20, "to": 171 }] });
    assert_eq!(steps(&jumps(&model, &v)), [(19.0, 20.0), (170.0, 171.0)]);
}

#[test]
fn leaving_the_image_during_a_sweep_is_reported() {
    let up = all([0.0, 0.0, 3.0], &TOP);
    let model = morphed(&[bar(3.0)], &[("up", &up)], |_| {});
    let mut v = json!({ "sweep": {}, "morphs": [{ "name": "up", "at": [[0, 0], [100, 1], [120, 1], [120, 1.6], [200, 1.6], [360, 0]] }] });
    let r = run(&model, None, &v, Some(json!({ "max_jumps": 0 }))).unwrap();
    assert_eq!((r.exit_code, &r.json["violations"][0]["code"]), (2, &json!("compare_clipped")));
    let ranges = r.json["sweep"]["clipped"].as_array().unwrap();
    assert!(ranges.len() == 1 && ranges[0][0].as_f64().unwrap() < 60.0 && ranges[0][1].as_f64().unwrap() > 300.0, "{ranges:?}");
    // A frame may cut the model on purpose, so then it is only said.
    v["frame"] = json!({ "center": [0, 0, 2], "height": 4 });
    let r = run(&model, None, &v, None).unwrap();
    assert_eq!((r.exit_code, r.json["sweep"]["clipped"].as_array().unwrap().is_empty()), (0, false));
    v["frame"]["height"] = json!(40);
    assert_eq!(run(&model, None, &v, None).unwrap().json["sweep"]["clipped"], json!([]));
}

/// A name that only the reference has is not an error, but it must not go unsaid.
#[test]
fn names_that_one_side_lacks_are_listed() {
    let up = all([0.0, 0.0, 2.0], &TOP);
    let full = morphed(&[bar(2.0), cuboid("ear", [1.0, -0.2, 0.5], [1.4, 0.2, 1.0])], &[("up", &up)], |_| {});
    let bare = glb(&[bar(2.0)]);
    let mut v = views(json!([{ "name": "a", "morphs": { "up": 0.5 } }]));
    v["hidden"] = json!([{ "parts": ["ear*", "bar_m*"], "from": 90, "to": 180 }]);
    let of = |model: &[u8], reference: &[u8]| run(model, Some(reference), &v, None).unwrap().json["not_found"].clone();
    assert_eq!(of(&bare, &full), json!({ "reference": [], "model": ["ear*", "up"] }));
    assert_eq!(of(&full, &bare), json!({ "reference": ["ear*", "up"], "model": [] }));
    assert_eq!(of(&full, &full), json!({ "reference": [], "model": [] }));
    assert!(run(&bare, Some(&bare), &v, None).is_err());
}

/// Long names and long patterns are work too.
#[test]
fn name_patterns_count_by_their_length() {
    let shapes: Vec<Shape> = (0..40).map(|i| cuboid(&format!("{}{i}", "a".repeat(4000)), [0.0; 3], [1.0; 3])).collect();
    let model = glb(&shapes);
    let of = |letters: usize, count: usize| {
        let pattern = format!("{}*", "*a".repeat(letters / 2));
        let v = json!({ "size": 16, "sweep": { "size": 16 }, "hidden": [{ "parts": vec![pattern; count] }] });
        run(&model, None, &v, None)
    };
    assert!(of(2000, 200).err().unwrap().contains("40 billion pixel visits"));
    of(10, 20).unwrap();
    let many: Vec<Value> = (0..1025).map(|_| json!({ "parts": ["a*"] })).collect();
    assert!(run(&model, None, &json!({ "sweep": {}, "hidden": many }), None).err().unwrap().contains("at most 1024"));
}

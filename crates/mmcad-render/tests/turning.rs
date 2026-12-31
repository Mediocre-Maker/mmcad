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

/// Picking and placing the parts is work too, even if they are small in the image.
#[test]
fn many_name_patterns_count_as_work() {
    let model = glb(&[bar(2.0), cuboid("arm", [2.0, 0.0, 0.0], [2.1, 0.1, 0.1])]);
    let hidden = |n: usize| json!([{ "parts": vec!["ar*"; n], "from": 0, "to": 10 }]);
    let mut v = json!({ "hidden": hidden(100_000), "sweep": { "step": 0.1, "size": 16 } });
    assert!(run(&model, None, &v, None).err().unwrap().contains("40 billion pixel visits"));
    v["hidden"] = hidden(100);
    run(&model, None, &v, None).unwrap();
}

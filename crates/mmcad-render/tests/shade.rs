//! `render`: stepped shading, lines, part IDs and picks on generated shapes.

mod common;

use common::{cuboid, glb, glb_with, rgb_png, sphere, Shape};
use mmcad_render::{render, view_pictures, RenderJob, Rendered};
use serde_json::{json, Value};

const SIZE: usize = 128;

/// Pixels of a picture written by mmcad: RGB with row filter 1.
fn pixels(png: &[u8]) -> Vec<[u8; 3]> {
    let (mut data, mut at) = (Vec::new(), 8);
    while at < png.len() {
        let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
        if &png[at + 4..at + 8] == b"IDAT" {
            data.extend_from_slice(&png[at + 8..at + 8 + len]);
        }
        at += 12 + len;
    }
    let raw = mmcad_core::import::inflate(&data[2..data.len() - 4], SIZE * (SIZE * 3 + 1)).unwrap();
    let mut out = Vec::new();
    for row in raw.as_chunks::<{ SIZE * 3 + 1 }>().0 {
        let mut left = [0u8; 3];
        for c in row[1..].as_chunks::<3>().0 {
            left = [0, 1, 2].map(|i| left[i].wrapping_add(c[i]));
            out.push(left);
        }
    }
    out
}

fn front() -> Value {
    json!({ "size": SIZE, "center": [0, 0, 0], "height": 4, "views": [{ "name": "front" }] })
}

fn draw(model: &[u8], camera: &Value, shade: &Value, aux: &[&str]) -> Rendered {
    let (camera, shade) = (camera.to_string(), shade.to_string());
    let aux: Vec<String> = aux.iter().map(|s| s.to_string()).collect();
    render(&RenderJob { model, camera: &camera, shade: Some(&shade), color: true, aux: &aux, ..Default::default() }).unwrap()
}

fn color(model: &[u8], camera: &Value, shade: &Value) -> Vec<[u8; 3]> {
    pixels(&draw(model, camera, shade, &[]).pictures[0].2)
}

fn at(p: &[[u8; 3]], x: usize, y: usize) -> [u8; 3] {
    p[y * SIZE + x]
}

fn error(camera: &Value, shade: &Value) -> String {
    let model = glb(&[cuboid("box", [-1.0; 3], [1.0; 3])]);
    let (camera, shade) = (camera.to_string(), shade.to_string());
    match render(&RenderJob { model: &model, camera: &camera, shade: Some(&shade), color: true, ..Default::default() }) {
        Ok(_) => panic!("accepted: {camera} {shade}"),
        Err(e) => e,
    }
}

/// Names of the parts that a pick lists.
fn nodes(hits: &Value) -> Vec<&str> {
    hits.as_array().unwrap().iter().map(|h| h["node"].as_str().unwrap()).collect()
}

/// Two-sided plate facing the front at depth `y`.
fn plate(name: &str, y: f64, [x0, z0, x1, z1]: [f64; 4]) -> Shape {
    cuboid(name, [x0, y, z0], [x1, y + 0.01, z1])
}

/// Give every vertex of shape `i` the same linear vertex colour.
fn painted(shapes: &[Shape], i: usize, rgba: [f32; 4]) -> Vec<u8> {
    glb_with(shapes, |doc, bin| {
        let (start, n) = (bin.len(), shapes[i].verts.len());
        (0..n).for_each(|_| rgba.iter().for_each(|v| bin.extend(v.to_le_bytes())));
        let (views, accs) = (doc["bufferViews"].as_array().unwrap().len(), doc["accessors"].as_array().unwrap().len());
        doc["bufferViews"].as_array_mut().unwrap().push(json!({ "buffer": 0, "byteOffset": start, "byteLength": n * 16 }));
        doc["accessors"].as_array_mut().unwrap().push(json!({ "bufferView": views, "componentType": 5126, "count": n, "type": "VEC4" }));
        doc["meshes"][i]["primitives"][0]["attributes"]["COLOR_0"] = json!(accs);
    })
}

#[test]
fn light_has_two_steps_and_comes_from_its_side() {
    let model = glb(&[sphere("ball", [0.0; 3], 1.5)]);
    let shade = json!({ "shade": [0.5, 0.5, 0.5], "light": { "direction": [1, 0, 0.2], "step": [0.1, 0.11], "shadows": false } });
    let p = color(&model, &front(), &shade);
    assert_eq!(at(&p, 64 + 30, 64), [255; 3], "the side of the light");
    assert_eq!(at(&p, 64 - 30, 64), [128; 3], "the other side");
    assert_eq!(at(&p, 2, 2), [205, 208, 210], "background");
    let between = p.iter().filter(|c| c[0] == c[1] && c[1] == c[2] && (130..250).contains(&c[0])).count();
    assert!(between < 200, "the step is sharp, but {between} pixels are in between");
}

#[test]
fn a_part_casts_a_shadow_unless_told_not_to() {
    let model = glb(&[plate("wall", 1.0, [-1.9, -1.9, 1.9, 1.9]), cuboid("block", [-0.3, -1.0, -0.3], [0.3, -0.6, 0.3])]);
    let shade = |none: Value| json!({ "shade": [0.5, 0.5, 0.5], "light": { "direction": [1, 0, 1], "step": [0.1, 0.2], "no_shadow": none } });
    // The light comes from the right, 45 degrees, and the block is 1.8 in front of the wall.
    let shadow = (64.0 - 1.8 * 32.0) as usize + 4;
    assert_eq!(at(&color(&model, &front(), &shade(json!([]))), shadow, 64), [128; 3]);
    assert_eq!(at(&color(&model, &front(), &shade(json!(["block*"]))), shadow, 64), [255; 3]);
}

#[test]
fn paint_decides_the_shade_and_masks_lines() {
    let shapes = [plate("sheet", 0.0, [-1.5, -1.5, 1.5, 1.5])];
    let shade = json!({ "shade": [0.5, 0.5, 0.5], "paint_shade": [0.4, 0.5] });
    for (red, want) in [(0.3, 255), (0.6, 128)] {
        let p = color(&painted(&shapes, 0, [red, 0.0, 0.0, 1.0]), &front(), &shade);
        assert_eq!(at(&p, 64, 64), [want; 3], "paint {red}");
    }
    // A view may read another channel.
    let mut camera = front();
    camera["views"][0]["paint"] = json!([{ "parts": ["sheet*"], "shade": [0, 2, 0, 0, 0] }]);
    let p = color(&painted(&shapes, 0, [0.0, 0.3, 0.0, 1.0]), &camera, &shade);
    assert_eq!(at(&p, 64, 64), [128; 3]);

    // Two parts of different depth and colour touch at x = 0; the mask removes only that line.
    let mut two = [plate("left", 0.0, [-1.5, -1.5, 0.0, 1.5]), plate("right", 0.0, [0.0, -1.5, 1.5, 1.5])];
    two[1].name[0] = "dark".into();
    let model = |blue: f32| {
        let bytes = painted(&two, 0, [0.0, 0.0, blue, 1.0]);
        let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let mut doc: Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
        doc["materials"][1]["pbrMetallicRoughness"] = json!({ "baseColorFactor": [0.1, 0.1, 0.1, 1.0] });
        common::pack(&doc, &bytes[28 + len..])
    };
    let shade = json!({ "lines": { "color": "#ff0000", "opacity": 1, "width": 1, "blur": 0, "mask_from": 0.5 } });
    camera["views"][0]["paint"] = json!([{ "parts": ["left*"], "no_line": [[0, 0, 1, 0, 0]] }]);
    let red = |blue: f32, x: std::ops::Range<usize>| {
        let p = color(&model(blue), &camera, &shade);
        x.map(|x| at(&p, x, 64)).filter(|c| c[0] as i32 > c[1] as i32 + 60).count()
    };
    assert!(red(0.0, 60..68) > 0, "a line between two colours");
    assert_eq!(red(1.0, 60..68), 0, "masked");
    assert!(red(1.0, 10..22) > 0, "the outer contour stays");
}

#[test]
fn overlays_hide_lines_and_decals_do_not() {
    let model = glb(&[plate("sheet", 0.0, [-1.5, -1.5, 1.5, 1.5]), plate("patch", -0.1, [1.0, -0.5, 1.9, 0.5])]);
    let edge = 64 + 48;
    let lines = json!({ "color": "#ff0000", "opacity": 1, "width": 2, "blur": 0 });
    let red = |key: &str| {
        let p = color(&model, &front(), &json!({ "lines": lines, key: ["patch*"] }));
        (edge - 2..edge + 2).filter(|&x| at(&p, x, 64) == [255, 0, 0]).count()
    };
    assert_eq!(red("overlay"), 0);
    assert!(red("decal") > 0);
}

#[test]
fn quiet_parts_have_no_lines_but_keep_the_contour() {
    let model = glb(&[plate("sheet", 0.0, [-1.5, -1.5, 1.5, 1.5]), sphere("ball", [0.0, -1.0, 0.0], 0.5)]);
    let red = |quiet: Value| {
        let p = color(&model, &front(), &json!({ "lines": { "color": "#ff0000", "opacity": 1, "crease": 30, "quiet": quiet } }));
        let count = |x: std::ops::Range<usize>| x.filter(|&x| at(&p, x, 64)[1] < 100).count();
        (count(40..90), count(10..22))
    };
    let (ball, outside) = red(json!([]));
    assert!(ball > 0 && outside > 0);
    assert_eq!(red(json!(["ball*"])), (0, outside));
}

#[test]
fn picks_name_what_is_on_top_first() {
    let model = glb(&[plate("sheet", 0.0, [-1.5, -1.5, 1.5, 1.5]), plate("patch", -0.1, [-0.5, -0.5, 0.5, 0.5])]);
    let camera = json!({ "size": SIZE, "center": [0, 0, 0], "height": 4, "views": [{ "name": "front", "overlay": ["patch*"] }] }).to_string();
    let job = RenderJob { model: &model, camera: &camera, shade: Some(r#"{ "samples": 1 }"#), picks: &[(64, 64), (100, 64), (0, 0)], ..Default::default() };
    let r = render(&job).unwrap();
    assert!(r.pictures.is_empty());
    let picks = &r.json["views"][0]["picks"];
    assert_eq!(nodes(&picks[0]["hits"]), ["patch_node", "sheet_node"]);
    assert_eq!(nodes(&picks[1]["hits"]), ["sheet_node"]);
    assert!(nodes(&picks[2]["hits"]).is_empty());
    // The middle of pixel 64 is half a pixel (1/64) right of and below the centre.
    assert_eq!(picks[0]["hits"][0]["point"], json!([0.015625, -0.1, -0.015625]));
    assert!(render(&RenderJob { picks: &[(SIZE, 0)], ..job }).is_err());
}

/// Every part below the pixel is listed once, with its distance, and so are parts that the view hides.
#[test]
fn picks_reach_through_the_model_and_list_hidden_parts() {
    let model = glb(&[
        cuboid("back", [-1.0, 2.0, -1.0], [1.0, 2.5, 1.0]),
        cuboid("front", [-1.0, -1.0, -1.0], [1.0, -0.5, 1.0]),
        cuboid("middle", [-1.0, 0.0, -1.0], [1.0, 0.5, 1.0]),
        cuboid("aside", [1.2, 0.0, -1.0], [1.9, 0.5, 1.0]),
    ]);
    let pick = |fov: Option<f64>, at: (usize, usize)| {
        let mut camera = front();
        camera["views"][0]["hide"] = json!(["middle*"]);
        if let Some(f) = fov {
            camera["fov"] = json!(f);
        }
        let camera = camera.to_string();
        render(&RenderJob { model: &model, camera: &camera, picks: &[at], ..Default::default() }).unwrap().json["views"][0]["picks"][0].clone()
    };
    for fov in [None, Some(30.0)] {
        let p = pick(fov, (64, 64));
        assert_eq!((nodes(&p["hits"]), nodes(&p["hidden"])), (vec!["front_node", "back_node"], vec!["middle_node"]));
        let behind = |list: &str, i: usize| p[list][i]["behind"].as_f64().unwrap();
        assert_eq!((behind("hits", 0), behind("hits", 1), behind("hidden", 0)), (0.0, 3.0, 1.0), "{fov:?}");
    }
    // Outside the drawn figure a hidden part is still found.
    let mut camera = front();
    camera["views"][0]["hide"] = json!(["aside*"]);
    let camera = camera.to_string();
    let r = render(&RenderJob { model: &model, camera: &camera, picks: &[(64 + 58, 64)], ..Default::default() }).unwrap();
    let p = &r.json["views"][0]["picks"][0];
    assert_eq!((nodes(&p["hits"]).len(), nodes(&p["hidden"])), (0, vec!["aside_node"]));
}

#[test]
fn perspective_keeps_the_size_at_the_center_and_enlarges_what_is_near() {
    let wide = |y: f64, fov: Option<f64>| {
        let mut camera = front();
        if let Some(f) = fov {
            camera["fov"] = json!(f);
        }
        let r = draw(&glb(&[plate("sheet", y, [-1.0, -1.0, 1.0, 1.0])]), &camera, &json!({}), &["id"]);
        pixels(&r.pictures[1].2)[64 * SIZE..65 * SIZE].iter().filter(|c| **c != [0; 3]).count()
    };
    assert_eq!((wide(0.0, None), wide(-1.5, None)), (64, 64));
    assert_eq!(wide(0.0, Some(40.0)), 64);
    // The camera is 2 / tan(20 deg) = 5.495 away, so 1.5 nearer is 5.495 / 3.995 times as wide.
    assert!((87..=89).contains(&wide(-1.5, Some(40.0))));
    let mut inside = front();
    inside["fov"] = json!(120.0);
    let model = glb(&[plate("sheet", -3.0, [-1.0, -1.0, 1.0, 1.0])]);
    let camera = inside.to_string();
    let e = render(&RenderJob { model: &model, camera: &camera, color: true, ..Default::default() }).err().unwrap();
    assert!(e.contains("behind the camera"), "{e}");
}

#[test]
fn morphs_move_points_and_normals() {
    // The morph turns a plate that faces the front into one that faces right.
    let sheet = plate("sheet", 0.0, [-1.0, -1.0, 1.0, 1.0]);
    let n = sheet.verts.len();
    let moved: Vec<[f64; 3]> = sheet.verts.iter().map(|v| [-v[1] - v[0], v[0] - v[1], 0.0]).collect();
    let model = glb_with(&[sheet], |doc, bin| {
        let start = bin.len();
        moved.iter().flat_map(|d| [d[0], d[2], -d[1]]).for_each(|c| bin.extend((c as f32).to_le_bytes()));
        doc["bufferViews"].as_array_mut().unwrap().push(json!({ "buffer": 0, "byteOffset": start, "byteLength": n * 12 }));
        doc["accessors"].as_array_mut().unwrap().push(json!({ "bufferView": 2, "componentType": 5126, "count": n, "type": "VEC3" }));
        doc["meshes"][0]["primitives"][0]["targets"] = json!([{ "POSITION": 2 }]);
        doc["meshes"][0]["extras"] = json!({ "targetNames": ["turn"] });
    });
    let normal = |yaw: f64, weight: f64| {
        let camera = json!({ "size": SIZE, "center": [0, 0, 0], "height": 4, "views": [{ "name": "v", "yaw": yaw, "morphs": { "turn": weight } }] }).to_string();
        let r = render(&RenderJob { model: &model, camera: &camera, picks: &[(70, 50)], ..Default::default() }).unwrap();
        r.json["views"][0]["picks"][0]["hits"][0]["normal"].as_array().map(|n| n.iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>())
    };
    assert!(normal(0.0, 0.0).unwrap()[1] < -0.5);
    assert_eq!(normal(0.0, 1.0), None, "seen from its edge");
    assert!(normal(90.0, 1.0).unwrap()[0] > 0.5);
}

#[test]
fn a_view_can_replace_the_texture() {
    let sheet = plate("sheet", 0.0, [-1.0, -1.0, 1.0, 1.0]);
    let uvs: Vec<f32> = sheet.verts.iter().flat_map(|v| [(v[0] as f32 + 1.0) / 2.0, (1.0 - v[2] as f32) / 2.0]).collect();
    let inside = rgb_png(2, 2, |_, _| [10, 200, 30]);
    let model = glb_with(&[sheet], |doc, bin| {
        for data in [uvs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), inside] {
            doc["bufferViews"].as_array_mut().unwrap().push(json!({ "buffer": 0, "byteOffset": bin.len(), "byteLength": data.len() }));
            bin.extend(&data);
            bin.resize(bin.len().next_multiple_of(4), 0);
        }
        doc["accessors"].as_array_mut().unwrap().push(json!({ "bufferView": 2, "componentType": 5126, "count": uvs.len() / 2, "type": "VEC2" }));
        doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = json!(2);
        doc["images"] = json!([{ "bufferView": 3, "mimeType": "image/png" }]);
        doc["textures"] = json!([{ "source": 0 }]);
        doc["materials"][0]["pbrMetallicRoughness"] = json!({ "baseColorTexture": { "index": 0 } });
    });
    assert_eq!(at(&color(&model, &front(), &json!({})), 64, 64), [10, 200, 30]);
    let mut camera = front();
    camera["views"][0]["textures"] = json!({ "sheet": "other.png" });
    let camera = camera.to_string();
    assert_eq!(view_pictures(&camera, None).unwrap(), ["other.png"]);
    let left_right = rgb_png(64, 64, |x, _| if x < 32 { [200, 0, 0] } else { [0, 0, 200] });
    let pictures = [("other.png".to_string(), left_right)];
    let r = render(&RenderJob { model: &model, camera: &camera, pictures: &pictures, color: true, ..Default::default() }).unwrap();
    let p = pixels(&r.pictures[0].2);
    assert_eq!((at(&p, 50, 64), at(&p, 80, 64)), ([200, 0, 0], [0, 0, 200]));
}

/// The number of threads changes the time and nothing else.
#[test]
fn threads_do_not_change_pictures() {
    let model = glb(&[sphere("ball", [0.0; 3], 1.2), cuboid("box", [0.3, -1.6, -0.9], [1.6, 0.5, 0.2])]);
    let camera = json!({ "size": 256, "views": [{ "name": "a" }, { "name": "b", "yaw": 35, "pitch": 10, "fov": 30 }] }).to_string();
    let shade = json!({ "light": {}, "lines": { "depth_step": 4, "quiet": ["box*"] } }).to_string();
    let aux = mmcad_render::AUX.map(String::from);
    let run = |threads: usize| {
        let r = render(&RenderJob { model: &model, camera: &camera, shade: Some(&shade), color: true, aux: &aux, picks: &[(128, 128)], threads, ..Default::default() }).unwrap();
        (r.json, r.pictures)
    };
    let one = run(1);
    assert_eq!(one.1.len(), 14);
    assert!(one == run(2) && one == run(8));
}

#[test]
fn mistakes_in_the_files_are_refused() {
    let one = |view: Value| json!({ "views": [view] });
    for (camera, shade, want) in [
        (one(json!({ "name": "a", "yaaw": 3 })), json!({}), "unknown key 'yaaw'"),
        (one(json!({ "name": "../a" })), json!({}), "file name"),
        (json!({ "views": [{ "name": "a" }, { "name": "a" }] }), json!({}), "used twice"),
        (json!({ "views": [] }), json!({}), "'views'"),
        (one(json!({ "name": "a", "textures": { "box": "x.png" } })), json!({}), "was not given"),
        (front(), json!({ "samples": 9 }), "'samples'"),
        (front(), json!({ "paint_shade": [0.5, 0.5] }), "must rise"),
        (front(), json!({ "lines": { "color": "red" } }), "colour"),
        (json!({ "height": 1e-9, "views": [{ "name": "a" }] }), json!({}), "far outside"),
    ] {
        let e = error(&camera, &shade);
        assert!(e.contains(want), "{e:?} should contain {want:?}");
    }
}

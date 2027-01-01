//! `render`: stepped shading, lines, part IDs and picks on generated shapes.

mod common;

use common::{cuboid, glb, glb_with, rgb_png, sphere, Shape};
use mmcad_render::{render, view_pictures, RenderJob, Rendered};
use serde_json::{json, Value};

const SIZE: usize = 128;

fn pixels(png: &[u8]) -> Vec<[u8; 3]> {
    picture(png, SIZE)
}

/// Pixels of a square picture written by mmcad: RGB with row filter 1.
fn picture(png: &[u8], size: usize) -> Vec<[u8; 3]> {
    let (mut data, mut at) = (Vec::new(), 8);
    while at < png.len() {
        let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
        if &png[at + 4..at + 8] == b"IDAT" {
            data.extend_from_slice(&png[at + 8..at + 8 + len]);
        }
        at += 12 + len;
    }
    let raw = mmcad_core::import::inflate(&data[2..data.len() - 4], size * (size * 3 + 1)).unwrap();
    let mut out = Vec::new();
    for row in raw.chunks_exact(size * 3 + 1) {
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
    let above = json!({ "shade": [0.5, 0.5, 0.5], "light": { "direction": [0, 1, 0.2], "step": [0.1, 0.11], "shadows": false } });
    let p = color(&model, &front(), &above);
    assert_eq!((at(&p, 64, 64 - 30), at(&p, 64, 64 + 30)), ([255; 3], [128; 3]), "the light comes from above");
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

/// Pixels where a line of the colour #ff0000 is drawn.
fn red(p: &[[u8; 3]], x: std::ops::Range<usize>, y: std::ops::Range<usize>) -> usize {
    y.flat_map(|y| x.clone().map(move |x| (x, y))).filter(|&(x, y)| at(p, x, y)[0] > 200 && at(p, x, y)[1] < 60).count()
}

/// Flat faces: every triangle has its own corners, and normals are not shared.
fn flat(name: &str, corners: [[f64; 3]; 4]) -> Shape {
    let mut s = cuboid(name, [0.0; 3], [1.0; 3]);
    s.verts = corners.to_vec();
    s.tris = vec![[0, 1, 2], [0, 2, 3]];
    s
}

/// A jump is measured in pixels, whatever the unit of the file and the kind of camera.
#[test]
fn depth_lines_follow_pixels_in_every_scale_and_camera() {
    for scale in [0.01, 1.0, 100.0] {
        let lines = |jump: f64, fov: Option<f64>| {
            let (s, j) = (scale, jump * 4.0 * scale / SIZE as f64);
            let model = glb(&[cuboid("back", [-1.2 * s, 0.0, -1.2 * s], [1.2 * s, 0.1 * s, 1.2 * s]), cuboid("front", [-0.6 * s, -j, -0.6 * s], [0.6 * s, -j / 2.0, 0.6 * s])]);
            let mut camera = json!({ "size": SIZE, "center": [0, 0, 0], "height": 4.0 * s, "views": [{ "name": "v" }] });
            if let Some(f) = fov {
                camera["fov"] = json!(f);
            }
            let rule = json!({ "color": "#ff0000", "opacity": 1, "width": 1, "blur": 0, "color_step": null, "crease": null, "depth_step": 4 });
            red(&color(&model, &camera, &json!({ "samples": 1, "lines": rule })), 35..93, 35..93)
        };
        for fov in [None, Some(30.0)] {
            assert_eq!(lines(2.0, fov), 0, "a small jump, scale {scale}, {fov:?}");
            assert!(lines(8.0, fov) > 100, "a large jump, scale {scale}, {fov:?}");
        }
    }
}

/// The ID picture, `parts` and the first hit of a pick name the same part at every pixel.
#[test]
fn picks_agree_with_the_id_picture_at_every_pixel() {
    let px = 4.0 / 64.0;
    let plane = |name: &str, x0: f64, x1: f64, z0: f64, z1: f64, slope: f64| flat(name, [[x0, x0 * slope, z0], [x1, x1 * slope, z0], [x1, x1 * slope, z1], [x0, x0 * slope, z1]]);
    let scenes = [
        // Borders that run exactly through sample points.
        vec![cuboid("left", [-10.5 * px, 0.0, -10.5 * px], [0.5 * px, 0.1, 10.5 * px]), cuboid("right", [0.5 * px, 0.0, -10.5 * px], [10.5 * px, 0.1, 10.5 * px])],
        // Two parts in one plane, in both orders and sloped.
        vec![plane("patch", -0.7, 0.8, -0.6, 0.9, 0.0), plane("skin", -1.5, 1.5, -1.5, 1.5, 0.0)],
        vec![plane("skin", -1.5, 1.5, -1.5, 1.5, 0.37), plane("patch", -0.7, 0.8, -0.6, 0.9, 0.37)],
        vec![cuboid("core", [-1.1, -0.8, -1.2], [0.9, 0.7, 1.0]), cuboid("box", [0.3, -1.6, -0.9], [1.6, 0.5, 0.2]), plane("patch", -1.5, 1.5, 0.2, 0.9, 0.2)],
    ];
    let every: Vec<(usize, usize)> = (0..64 * 64).map(|i| (i % 64, i / 64)).collect();
    for (i, scene) in scenes.iter().enumerate() {
        let model = glb(scene);
        for (key, fov, samples) in [("quiet", None, 1), ("overlay", None, 2), ("decal", Some(40.0), 1), ("overlay", Some(40.0), 3)] {
            let mut camera = json!({ "size": 64, "center": [0, 0, 0], "height": 4, "views": [{ "name": "v" }] });
            if let Some(f) = fov {
                camera["fov"] = json!(f);
            }
            let mut shade = json!({ "samples": samples });
            if key != "quiet" {
                shade[key] = json!(["patch*"]);
            }
            let (camera, shade) = (camera.to_string(), shade.to_string());
            let r = render(&RenderJob { model: &model, camera: &camera, shade: Some(&shade), aux: &["id".to_string()], picks: &every, ..Default::default() }).unwrap();
            let ids = picture(&r.pictures[0].2, 64);
            let node = |c: [u8; 3]| {
                let hex = format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]);
                r.json["parts"].as_array().unwrap().iter().find(|p| p["color"] == *hex).map(|p| p["node"].as_str().unwrap())
            };
            let mut seen = 0;
            for (&(x, y), pick) in every.iter().zip(r.json["views"][0]["picks"].as_array().unwrap()) {
                let (shown, first) = (node(ids[y * 64 + x]), nodes(&pick["hits"]).first().copied());
                assert_eq!(shown, first, "scene {i}, {key}, {fov:?}, pixel {x},{y}");
                seen += usize::from(shown.is_some());
                let behind: Vec<f64> = pick["hits"].as_array().unwrap().iter().map(|h| h["behind"].as_f64().unwrap()).collect();
                assert!(behind.iter().all(|b| *b >= 0.0) && behind.is_sorted(), "{behind:?}");
            }
            assert!(seen > 400, "scene {i} shows {seen} pixels");
        }
    }
}

/// Parts are numbered as they stand in the file, and of two parts in one plane the first one shows.
#[test]
fn the_id_picture_and_the_list_of_parts_name_the_right_part() {
    let model = glb(&[plate("low", 0.0, [-1.5, -1.5, 1.5, 0.0]), plate("high", 0.0, [-1.5, 0.0, 1.5, 1.5]), plate("same", 0.0, [-1.5, 0.0, 1.5, 1.5])]);
    let r = draw(&model, &front(), &json!({}), &["id"]);
    let p = pixels(&r.pictures[1].2);
    let parts = r.json["parts"].as_array().unwrap();
    assert_eq!(parts.iter().map(|p| (p["id"].as_u64().unwrap(), p["node"].as_str().unwrap())).collect::<Vec<_>>(), [(0, "low_node"), (1, "high_node"), (2, "same_node")]);
    for (y, part) in [(90, 0), (40, 1)] {
        let c = at(&p, 64, y);
        assert_eq!(json!(format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])), parts[part]["color"], "pixel 64,{y}");
    }
}

/// A part that the view hides may be anywhere, also behind the camera.
#[test]
fn hidden_parts_behind_the_camera_do_not_stop_a_pick() {
    let model = glb(&[sphere("ball", [0.0; 3], 1.0), cuboid("lamp", [0.0, -9.0, 0.0], [0.5, -8.5, 0.5]), cuboid("aside", [0.0, 1.5, 0.0], [0.5, 1.6, 0.5])]);
    let camera = |hide: Value| json!({ "size": SIZE, "center": [0, 0, 0], "height": 4, "fov": 40, "views": [{ "name": "v", "hide": hide }] }).to_string();
    let (some, none) = (camera(json!(["lamp*", "aside*"])), camera(json!([])));
    let job = RenderJob { model: &model, camera: &some, picks: &[(70, 60)], ..Default::default() };
    let pick = render(&job).unwrap().json["views"][0]["picks"][0].clone();
    assert_eq!((nodes(&pick["hits"]), nodes(&pick["hidden"])), (vec!["ball_node"], vec!["aside_node"]));
    assert!(render(&RenderJob { camera: &none, ..job }).err().unwrap().contains("behind the camera"));
}

/// The rule of either part is enough for a line between them, on both sides of it.
#[test]
fn rules_of_a_part_work_on_both_of_its_sides() {
    let model = glb(&[
        flat("hair", [[-0.5, 0.0, -1.0], [0.5, 0.0, -1.0], [0.5, 0.0, 1.0], [-0.5, 0.0, 1.0]]),
        flat("skin_left", [[-1.5, 1.0, -1.0], [-0.5, 0.0, -1.0], [-0.5, 0.0, 1.0], [-1.5, 1.0, 1.0]]),
        flat("skin_right", [[0.5, 0.0, -1.0], [1.5, 1.0, -1.0], [1.5, 1.0, 1.0], [0.5, 0.0, 1.0]]),
    ]);
    let sides = |all: Value, rule: Value| {
        let lines = json!({ "color": "#ff0000", "opacity": 1, "width": 1, "blur": 0, "color_step": null, "crease": all, "rules": [{ "parts": ["hair*"], "crease": rule }] });
        let p = color(&model, &front(), &json!({ "samples": 1, "lines": lines }));
        (red(&p, 44..52, 40..88), red(&p, 76..84, 40..88))
    };
    assert_eq!(sides(json!(30), json!(null)), (48, 48));
    assert_eq!(sides(json!(null), json!(30)), (48, 48));
    assert_eq!(sides(json!(null), json!(null)), (0, 0));
    assert_eq!(sides(json!(60), json!(60)), (0, 0), "the faces meet at 45 degrees");
}

/// In perspective a point, its depth and its texture stay on the line of sight.
#[test]
fn perspective_interpolates_points_along_the_line_of_sight() {
    let model = glb(&[flat("slope", [[-1.0, -2.0, -1.0], [1.0, 2.0, -1.0], [1.0, 2.0, 1.0], [-1.0, -2.0, 1.0]])]);
    let camera = json!({ "size": SIZE, "center": [0, 0, 0], "height": 4, "fov": 40, "views": [{ "name": "v" }] }).to_string();
    let picks = [(40, 64), (64, 50), (75, 70)];
    let r = render(&RenderJob { model: &model, camera: &camera, shade: Some(r#"{ "samples": 1 }"#), picks: &picks, ..Default::default() }).unwrap();
    let dist = 2.0 / 20f64.to_radians().tan();
    for (k, (x, y)) in picks.iter().enumerate() {
        let p: Vec<f64> = r.json["views"][0]["picks"][k]["hits"][0]["point"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let q = dist / (dist + p[1]) * 32.0;
        let seen = (64.0 + p[0] * q, 64.0 - p[2] * q);
        assert!((seen.0 - *x as f64 - 0.5).abs() < 0.01 && (seen.1 - *y as f64 - 0.5).abs() < 0.01, "{seen:?} instead of {x},{y}");
        assert!((p[1] - 2.0 * p[0]).abs() < 1e-5);
    }
}

#[test]
fn depth_normal_and_base_pictures_point_the_right_way() {
    let mut model_parts = vec![sphere("ball", [0.0; 3], 1.0), plate("wall", 1.5, [-1.9, -1.9, 1.9, 1.9])];
    model_parts[1].name[0] = "paint".into();
    let model = glb_with(&model_parts, |doc, _| doc["materials"][1]["pbrMetallicRoughness"] = json!({ "baseColorFactor": [0.2158605, 0, 1, 1] }));
    let r = draw(&model, &front(), &json!({ "samples": 1 }), &["depth", "normal", "base"]);
    let [_, depth, normal, base] = [0, 1, 2, 3].map(|i| pixels(&r.pictures[i].2));
    assert!(at(&depth, 64, 64)[0] >= 254, "nearest");
    assert_eq!(at(&depth, 10, 10), [40; 3], "farthest");
    assert_eq!(at(&depth, 1, 1), [0; 3], "nothing");
    let n = |x: usize, y: usize| at(&normal, x, y).map(|v| v as i32 - 128);
    let (up, right, middle) = (n(64, 40), n(88, 64), n(64, 64));
    assert!(up[1] > 80 && up[0].abs() < 8 && right[0] > 80 && right[1].abs() < 8 && middle[2] > 120, "{up:?} {right:?} {middle:?}");
    // Linear 0.216 is 128 in sRGB.
    assert_eq!(at(&base, 10, 10), [128, 0, 255]);
}

/// A surface seen from behind is lit as if it faced the camera, and normals of the file are used.
#[test]
fn normals_come_from_the_file_and_turn_towards_the_camera() {
    let sheet = flat("sheet", [[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]);
    let normal = |yaw: f64, own: bool| {
        let model = glb_with(std::slice::from_ref(&sheet), |doc, bin| {
            if own {
                // 0.6 right, 0.8 to the front.
                let start = bin.len();
                (0..4).flat_map(|_| [0.6f32, 0.0, 0.8]).for_each(|v| bin.extend(v.to_le_bytes()));
                doc["bufferViews"].as_array_mut().unwrap().push(json!({ "buffer": 0, "byteOffset": start, "byteLength": 48 }));
                doc["accessors"].as_array_mut().unwrap().push(json!({ "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC3" }));
                doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = json!(2);
            }
        });
        let camera = json!({ "size": SIZE, "center": [0, 0, 0], "height": 4, "views": [{ "name": "v", "yaw": yaw }] }).to_string();
        let r = render(&RenderJob { model: &model, camera: &camera, picks: &[(70, 60)], ..Default::default() }).unwrap();
        r.json["views"][0]["picks"][0]["hits"][0]["normal"].clone()
    };
    assert_eq!((normal(0.0, false), normal(180.0, false)), (json!([0.0, -1.0, 0.0]), json!([0.0, 1.0, 0.0])));
    assert_eq!((normal(0.0, true), normal(180.0, true)), (json!([0.6, -0.8, 0.0]), json!([-0.6, 0.8, 0.0])));
}

/// A stretched surface keeps normals that stand upright on it.
#[test]
fn normals_follow_a_stretched_node() {
    let mut sheet = flat("sheet", [[-1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [-1.0, -1.0, 1.0]]);
    sheet.node = json!({ "scale": [2, 1, 1] });
    let model = glb_with(&[sheet], |doc, bin| {
        let start = bin.len();
        (0..4).flat_map(|_| [0.5f32.sqrt(), 0.0, 0.5f32.sqrt()]).for_each(|v| bin.extend(v.to_le_bytes()));
        doc["bufferViews"].as_array_mut().unwrap().push(json!({ "buffer": 0, "byteOffset": start, "byteLength": 48 }));
        doc["accessors"].as_array_mut().unwrap().push(json!({ "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC3" }));
        doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = json!(2);
    });
    let camera = front().to_string();
    let r = render(&RenderJob { model: &model, camera: &camera, picks: &[(70, 60)], ..Default::default() }).unwrap();
    // The plane is y = x / 2, so its normal is (1, -2, 0) / sqrt(5).
    assert_eq!(r.json["views"][0]["picks"][0]["hits"][0]["normal"], json!([0.447214, -0.894427, 0.0]));
}

/// Tints, lit paint, unlit parts, the light of a view and overlays beyond the figure.
#[test]
fn every_rule_of_the_shade_file_reaches_its_part() {
    let model = glb(&[plate("first", 0.0, [-1.5, -1.5, -0.5, 1.5]), plate("second", 0.0, [-0.5, -1.5, 0.5, 1.5]), plate("third", 0.0, [0.5, -1.5, 1.5, 1.5]), plate("edge", -0.1, [1.2, -0.2, 1.9, 0.2])]);
    let shade = json!({
        "shade": [0.5, 0.5, 0.5], "materials": [{ "names": ["first"], "shade": [1, 0, 0] }, { "names": ["second"], "shade": [0, 1, 0] }],
        "light": { "direction": [0, 0, -1], "shadows": false }, "unlit": ["third*"], "overlay": ["edge*"], "overlay_outside": 0.6
    });
    let p = color(&model, &front(), &shade);
    assert_eq!((at(&p, 32, 64), at(&p, 64, 64), at(&p, 90, 90)), ([255, 0, 0], [0, 255, 0], [255; 3]));
    assert_eq!((at(&p, 106, 64), at(&p, 120, 64)), ([128; 3], [153; 3]), "the overlay on the figure and beyond it");
    let mut camera = front();
    camera["views"][0]["light"] = json!([0, 0, 1]);
    assert_eq!(at(&color(&model, &camera, &shade), 32, 64), [255; 3], "the light of the view");
    // Paint below the range is lit although the light comes from behind.
    let sheet = [plate("sheet", 0.0, [-1.5, -1.5, 1.5, 1.5])];
    for (red, want) in [(0.1, 255), (0.6, 128)] {
        let shade = json!({ "shade": [0.5, 0.5, 0.5], "light": { "direction": [0, 0, -1] }, "paint_lit": [0.2, 0.3] });
        assert_eq!(at(&color(&painted(&sheet, 0, [red, 0.0, 0.0, 1.0]), &front(), &shade), 64, 64), [want; 3], "paint {red}");
    }
}

#[test]
fn an_overlay_behind_the_figure_is_not_drawn_and_at_moves_the_picture() {
    let mut parts = [plate("sheet", 0.0, [-1.0, -1.0, 1.0, 1.0]), plate("patch", 0.5, [-0.5, -0.5, 0.5, 0.5])];
    parts[1].name[0] = "dark".into();
    let model = glb_with(&parts, |doc, _| doc["materials"][1]["pbrMetallicRoughness"] = json!({ "baseColorFactor": [0, 0, 0, 1] }));
    let mut camera = front();
    assert_eq!(at(&color(&model, &camera, &json!({ "overlay": ["patch*"] })), 64, 64), [255; 3]);
    camera["at"] = json!([32, 96]);
    let p = color(&model, &camera, &json!({}));
    assert_eq!((at(&p, 32, 96), at(&p, 60, 70), at(&p, 66, 60)), ([255; 3], [255; 3], [205, 208, 210]));
}

#[test]
fn line_rules_and_masks_reach_their_parts() {
    let mut parts = [plate("one", 0.0, [-1.5, -1.5, -0.5, 1.5]), plate("two", 0.0, [-0.5, -1.5, 0.5, 1.5]), plate("three", 0.0, [0.5, -1.5, 1.5, 1.5])];
    (parts[1].name[0], parts[2].name[0]) = ("grey".into(), "dark".into());
    let model = glb_with(&parts, |doc, _| {
        for (i, v) in [(1, 0.5), (2, 0.1)] {
            doc["materials"][i]["pbrMetallicRoughness"] = json!({ "baseColorFactor": [v, v, v, 1.0] });
        }
    });
    let borders = |rules: Value| {
        let lines = json!({ "color": "#ff0000", "opacity": 1, "width": 1, "blur": 0, "rules": rules });
        let p = color(&model, &front(), &json!({ "samples": 1, "lines": lines }));
        (red(&p, 44..52, 60..61), red(&p, 76..84, 60..61))
    };
    assert_eq!(borders(json!([])), (1, 1));
    assert_eq!(borders(json!([{ "parts": ["one*", "two*"], "color_step": null }])), (0, 1), "the rule of 'three' is enough");
    assert_eq!(borders(json!([{ "parts": ["*"], "color_step": null }, { "parts": ["one*"], "color_step": 20 }])), (1, 0), "the last rule holds");
}

/// No lines near a quiet part, except those of the parts that `quiet_except` names.
#[test]
fn quiet_parts_silence_their_surroundings() {
    let mut parts = [plate("eye", 0.0, [-1.5, -1.5, 0.0, 1.5]), plate("lock", 0.0, [0.0, -1.5, 0.125, 1.5]), plate("face", 0.0, [0.125, -1.5, 1.5, 1.5])];
    (parts[1].name[0], parts[2].name[0]) = ("dark".into(), "pale".into());
    let model = glb_with(&parts, |doc, _| doc["materials"][1]["pbrMetallicRoughness"] = json!({ "baseColorFactor": [0.1, 0.1, 0.1, 1.0] }));
    let border = |reach: f64, except: Value| {
        let lines = json!({ "color": "#ff0000", "opacity": 1, "width": 1, "blur": 0, "quiet": ["eye*"], "quiet_reach": reach, "quiet_except": except });
        red(&color(&model, &front(), &json!({ "samples": 1, "lines": lines })), 66..70, 64..65)
    };
    assert_eq!((border(1.0, json!([])), border(6.0, json!([])), border(6.0, json!(["lock*"]))), (1, 0, 1));
}

/// A painted mask removes lines next to it as far as `mask_grow` says.
#[test]
fn a_line_mask_grows() {
    let mut parts = [plate("left", 0.0, [-1.5, -1.5, -0.25, 1.5]), plate("middle", 0.0, [-0.25, -1.5, 0.0, 1.5]), plate("right", 0.0, [0.0, -1.5, 1.5, 1.5])];
    parts[2].name[0] = "dark".into();
    let bytes = painted(&parts, 0, [0.0, 0.0, 1.0, 1.0]);
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let mut doc: Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
    doc["materials"][2]["pbrMetallicRoughness"] = json!({ "baseColorFactor": [0.1, 0.1, 0.1, 1.0] });
    let model = common::pack(&doc, &bytes[28 + len..]);
    let mut camera = front();
    camera["views"][0]["paint"] = json!([{ "parts": ["left*"], "no_line": [[0, 0, 1, 0, 0]] }]);
    // The border of colours is 8 pixels away from the mask.
    let line = |grow: f64| {
        let lines = json!({ "color": "#ff0000", "opacity": 1, "width": 1, "blur": 0, "mask_grow": grow });
        red(&color(&model, &camera, &json!({ "samples": 1, "lines": lines })), 60..68, 64..65)
    };
    assert_eq!((line(0.0), line(6.0), line(9.0)), (1, 1, 0));
}

#[test]
fn names_that_fit_no_part_are_listed_and_change_nothing() {
    let model = glb(&[cuboid("box", [-1.0; 3], [1.0; 3])]);
    let mut camera = front();
    camera["views"][0]["hide"] = json!(["boks*", "other"]);
    let shade = json!({ "unlit": ["box*", "eye*"], "materials": [{ "names": ["metal"], "shade": [1, 1, 1] }], "lines": { "quiet": ["eye*"], "rules": [{ "parts": ["hair*"], "crease": null }] } });
    let r = draw(&model, &camera, &shade, &[]);
    assert_eq!(r.json["unknown_parts"], json!(["boks*", "eye*", "hair*", "metal", "other"]));
    assert!(draw(&model, &front(), &json!({ "unlit": ["box*"] }), &[]).json.get("unknown_parts").is_none());
}

/// Images that name the same bytes are read once, and all of them together have a limit.
#[test]
fn one_picture_behind_many_images_is_decoded_once() {
    let sheet = plate("sheet", 0.0, [-1.0, -1.0, 1.0, 1.0]);
    let corners = sheet.verts.len();
    let model = |images: usize, copies: bool| {
        // 4096 x 4096 pixels of one colour: more than 16 of them are over the limit.
        let size = if copies { 4096 } else { 64 };
        let data = mmcad_core::render::encode_png_rgb(size, size, &[10, 200, 30].repeat((size * size) as usize));
        glb_with(std::slice::from_ref(&sheet), |doc, bin| {
            let views = doc["bufferViews"].as_array_mut().unwrap();
            views.push(json!({ "buffer": 0, "byteOffset": bin.len(), "byteLength": corners * 8 }));
            bin.resize(bin.len() + corners * 8, 0);
            for _ in 0..if copies { images } else { 1 } {
                views.push(json!({ "buffer": 0, "byteOffset": bin.len(), "byteLength": data.len() }));
                bin.extend(&data);
                bin.resize(bin.len().next_multiple_of(4), 0);
            }
            doc["accessors"].as_array_mut().unwrap().push(json!({ "bufferView": 2, "componentType": 5126, "count": corners, "type": "VEC2" }));
            doc["images"] = (0..images).map(|i| json!({ "bufferView": if copies { 3 + i } else { 3 }, "mimeType": "image/png" })).collect();
            doc["textures"] = (0..images).map(|i| json!({ "source": i })).collect();
            doc["materials"] = (0..images).map(|i| json!({ "name": format!("m{i}"), "pbrMetallicRoughness": { "baseColorTexture": { "index": i } } })).collect();
            let mut prim = doc["meshes"][0]["primitives"][0].clone();
            prim["attributes"]["TEXCOORD_0"] = json!(2);
            doc["meshes"][0]["primitives"] = (0..images).map(|i| { prim["material"] = json!(i); prim.clone() }).collect();
        })
    };
    assert_eq!(at(&color(&model(5000, false), &front(), &json!({ "samples": 1 })), 64, 64), [10, 200, 30]);
    let camera = front().to_string();
    let e = render(&RenderJob { model: &model(17, true), camera: &camera, color: true, ..Default::default() }).err().unwrap();
    assert!(e.contains("pixels together"), "{e}");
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
        (json!({ "size": 4096, "views": [{ "name": "a" }] }), json!({ "samples": 4 }), "at most 8192"),
        (front(), json!({ "light": { "direction": [0, 0, 0] } }), "point somewhere"),
        (front(), json!({ "light": { "shadows": "no" } }), "true or false"),
        (front(), json!({ "materials": vec![json!({ "names": ["a"], "shade": [1, 1, 1] }); 256] }), "at most 255"),
        (json!({ "height": 1e-9, "views": [{ "name": "a" }] }), json!({}), "far outside"),
    ] {
        let e = error(&camera, &shade);
        assert!(e.contains(want), "{e:?} should contain {want:?}");
    }
}

/// The example files of the README run as they are, and every key they use is known.
#[test]
fn the_examples_of_the_readme_run() {
    let readme = include_str!("../README.md");
    let example = |title: &str| {
        let from = readme.split(title).nth(1).unwrap().split("```json\n").nth(1).unwrap();
        serde_json::from_str::<Value>(from.split("```").next().unwrap()).unwrap()
    };
    let (camera, shade) = (example("### `camera.json`"), example("### `shade.json`"));
    let r = draw(&glb(&[sphere("ball", [0.0, 0.0, 1.6], 0.3)]), &camera, &shade, &[]);
    assert_eq!(r.pictures.len(), 3);
    assert!(r.json["views"].as_array().unwrap().iter().all(|v| v["covered"].as_u64().unwrap() > 1000));
}

/// A border that runs through sample points belongs to one side only, and with an even number of
/// samples the one right below the middle stands for the pixel.
#[test]
fn borders_and_pixels_take_one_sample() {
    let px = 4.0 / SIZE as f64;
    let covered = |lo: f64, hi: f64, samples: usize| {
        let r = draw(&glb(&[cuboid("box", [lo * px, 0.0, -hi * px], [hi * px, 0.1, -lo * px])]), &front(), &json!({ "samples": samples }), &["id"]);
        let p = pixels(&r.pictures[1].2);
        (r.json["views"][0]["covered"].as_u64().unwrap(), at(&p, 64, 64) != [0; 3], at(&p, 65, 65) != [0; 3])
    };
    assert_eq!(covered(-10.5, 10.5, 1).0, 21 * 21);
    // The sample at 0.75 of pixel 64 is inside, the one at 0.25 is not.
    assert_eq!(covered(0.6, 8.0, 2), (56, true, true));
    assert_eq!(covered(0.8, 8.0, 2), (49, false, true));
}

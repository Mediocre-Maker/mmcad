//! `render`: stepped shading, lines, part IDs and picks on generated shapes.

mod common;

use common::{cuboid, glb, glb_with, rgb_png, sphere, Shape};
use mmcad_render::{render, view_pictures, RenderJob, Rendered};
use serde_json::{json, Value};

const SIZE: usize = 128;

fn pixels(png: &[u8]) -> Vec<[u8; 3]> {
    picture(png, SIZE)
}

fn picture(png: &[u8], size: usize) -> Vec<[u8; 3]> {
    grid(png, size, size)
}

/// Pixels of a picture written by mmcad: RGB with row filter 1.
fn grid(png: &[u8], width: usize, height: usize) -> Vec<[u8; 3]> {
    let (mut data, mut at) = (Vec::new(), 8);
    while at < png.len() {
        let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
        if &png[at + 4..at + 8] == b"IDAT" {
            data.extend_from_slice(&png[at + 8..at + 8 + len]);
        }
        at += 12 + len;
    }
    let raw = mmcad_core::import::inflate(&data[2..data.len() - 4], height * (width * 3 + 1)).unwrap();
    let mut out = Vec::new();
    assert_eq!(raw.len(), height * (width * 3 + 1));
    for row in raw.chunks_exact(width * 3 + 1) {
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
        // More than 16 pictures of 4096 x 4096 pixels, or 1024 of 512 x 512, are over the limit.
        let size = if copies { 4096 } else { 512 };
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
    assert_eq!(at(&color(&model(1100, false), &front(), &json!({ "samples": 1 })), 64, 64), [10, 200, 30]);
    let camera = front().to_string();
    let e = render(&RenderJob { model: &model(17, true), camera: &camera, color: true, ..Default::default() }).err().unwrap();
    assert!(e.contains("pixels together") && e.contains("--only"), "{e}");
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
        (json!({ "size": [64, 9000], "views": [{ "name": "a" }] }), json!({}), "'size'"),
        (json!({ "size": [64], "views": [{ "name": "a" }] }), json!({}), "[width, height]"),
        (json!({ "size": 9000, "views": [{ "name": "a" }] }), json!({}), "[width, height]"),
        (front(), json!({ "materials": [{ "names": ["a"] }, { "cull": true }] }), "materials[1] needs 'names'"),
        (front(), json!({ "lines": { "rules": [{ "crease": 20 }] } }), "lines.rules[0] needs 'parts'"),
        (one(json!({ "name": "a", "paint": [{ "shade": [1, 0, 0, 0, 0] }] })), json!({}), "paint[0] needs 'parts'"),
        (json!({ "size": [64, 4096], "views": [{ "name": "a" }] }), json!({ "samples": 4 }), "at most 8192"),
        (front(), json!({ "materials": [{ "names": ["a"], "cull": 1 }] }), "true or false"),
        (front(), json!({ "lines": { "outer": { "colour": "#000000" } } }), "unknown key 'colour'"),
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

/// The reader of JSON files keeps the last of two equal keys without a word.
#[test]
fn a_key_that_is_used_twice_is_refused() {
    let model = glb(&[cuboid("box", [-1.0; 3], [1.0; 3])]);
    let run = |camera: &str, shade: &str| render(&RenderJob { model: &model, camera, shade: Some(shade), color: true, ..Default::default() }).map(|_| ());
    let plain = r##"{ "views": [{ "name": "a" }, { "name": "b" }] }"##;
    let fine = r##"{ "background": "#ffffff", "lines": { "color": "#000000", "rules": [{ "parts": ["a \"b\": {"], "crease": 1 }, { "parts": ["b"], "crease": 1 }] } }"##;
    assert_eq!(run(plain, fine), Ok(()), "the same key in different objects");
    for (camera, shade, key) in [
        (r##"{ "size": 64, "views": [{ "name": "a" }], "size": 128 }"##, "{}", "size"),
        (r##"{ "views": [{ "name": "a", "yaw": 1, "hide": ["x"], "yaw": 2 }] }"##, "{}", "yaw"),
        (plain, r##"{ "lines": { "color": "#000000", "rules": [], "color": "#ffffff" } }"##, "color"),
        (plain, r##"{ "samples": 1, "s\u0061mples": 2 }"##, "mples"),
    ] {
        let e = run(camera, shade).unwrap_err();
        assert!(e.contains("twice") && e.contains(key), "{e}");
    }
}

/// Pictures need not be square; `height` is the height of the picture.
#[test]
fn a_picture_may_be_wide_or_tall() {
    let model = glb(&[cuboid("box", [-1.0, -0.1, -0.5], [1.0, 0.1, 0.5])]);
    for (w, h) in [(160usize, 64usize), (64, 160)] {
        let camera = json!({ "size": [w, h], "center": [0, 0, 0], "height": 64.0 / 20.0 * h as f64 / 64.0, "views": [{ "name": "v" }] });
        let out = draw(&model, &camera, &json!({ "samples": 1 }), &["id"]);
        assert_eq!(out.json["size"], json!([w, h]));
        for p in &out.pictures {
            let px = grid(&p.2, w, h);
            let back = px[0];
            let at = |x: usize, y: usize| px[y * w + x] != back;
            // 20 pixels per unit: 40 by 20 pixels around the middle.
            let (cols, rows) = ((0..w).filter(|&x| at(x, h / 2)).count(), (0..h).filter(|&y| at(w / 2, y)).count());
            assert_eq!((cols, rows), (40, 20), "{} of {w}x{h}", p.1);
        }
    }
}

/// Faces seen from behind may have a colour of their own, or not be drawn at all.
#[test]
fn the_back_of_a_face_can_differ() {
    let towards = [[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]];
    let mut away = towards;
    away.reverse();
    let middle = |corners, material: Value| at(&color(&glb(&[flat("sheet", corners)]), &front(), &json!({ "background": "#000000", "materials": [material] })), 64, 64);
    let inside = json!({ "names": ["sheet*"], "inside": "#204060" });
    assert_eq!((middle(towards, inside.clone()), middle(away, inside)), ([255; 3], [0x20, 0x40, 0x60]));
    let cull = json!({ "names": ["sheet*"], "cull": true });
    assert_eq!((middle(towards, cull.clone()), middle(away, cull)), ([255; 3], [0; 3]));

    // A pick sees what the pictures show; the shadow of a culled face stays.
    let model = glb(&[flat("sheet", away), plate("wall", 1.0, [-1.9, -1.9, 1.9, 1.9])]);
    let shade = json!({ "shade": [0.5, 0.5, 0.5], "light": { "direction": [0, 0, 1], "no_shadow": ["wall*"] }, "materials": [{ "names": ["sheet*"], "cull": true }] });
    let (camera, shade) = (front().to_string(), shade.to_string());
    let r = render(&RenderJob { model: &model, camera: &camera, shade: Some(&shade), color: true, picks: &[(64, 64)], ..Default::default() }).unwrap();
    assert_eq!(nodes(&r.json["views"][0]["picks"][0]["hits"]), ["wall_node"]);
    assert_eq!((at(&pixels(&r.pictures[0].2), 64, 64), at(&pixels(&r.pictures[0].2), 110, 64)), ([128; 3], [255; 3]));
}

/// Steps and light per material. An entry that says nothing about a property leaves it to the others.
#[test]
fn materials_have_their_own_steps_and_light() {
    let sheet = [plate("sheet", 0.0, [-1.5, -1.5, 1.5, 1.5])];
    let model = painted(&sheet, 0, [0.5, 0.0, 0.0, 1.0]);
    let middle = |materials: Value, light: Value| {
        let mut shade = json!({ "shade": [0.5, 0.5, 0.5], "paint_shade": [0.6, 0.7], "materials": materials });
        if !light.is_null() {
            shade["light"] = light;
        }
        at(&color(&model, &front(), &shade), 64, 64)[0]
    };
    assert_eq!(middle(json!([]), Value::Null), 255, "paint 0.5 is below the range of the file");
    assert_eq!(middle(json!([{ "names": ["sheet*"], "paint_shade": [0.3, 0.4] }]), Value::Null), 128);
    assert_eq!(middle(json!([{ "names": ["sheet*"], "paint_shade": [0.3, 0.4], "shade": [0.2, 0.2, 0.2] }, { "names": ["sheet*"], "cull": true }]), Value::Null), 51, "the last entry only speaks about culling");
    assert_eq!(middle(json!([{ "names": ["other*"], "paint_shade": [0.3, 0.4] }]), Value::Null), 255);
    let twice = json!([{ "names": ["sheet*"], "paint_shade": [0.3, 0.4], "shade": [0, 0, 0] }, { "names": ["she*"], "shade": [0.2, 0.2, 0.2] }]);
    assert_eq!(middle(twice, Value::Null), 51, "of two entries the last one holds");
    let behind = json!({ "direction": [0, 0, -1], "shadows": false });
    assert_eq!(middle(json!([]), behind.clone()), 128, "the light comes from behind");
    assert_eq!(middle(json!([{ "names": ["sheet*"], "light": false }]), behind.clone()), 255, "this part does not look at the light");
    assert_eq!(middle(json!([{ "names": ["sheet*"], "paint_lit": [0.6, 0.7] }]), behind), 255);
}

/// With `cast`, only the named parts throw a shadow.
#[test]
fn a_shadow_can_be_left_to_some_parts() {
    let model = glb(&[plate("wall", 1.0, [-1.9, -1.9, 1.9, 1.9]), cuboid("block", [-0.3, -1.0, -0.3], [0.3, -0.6, 0.3])]);
    let shadow = (64.0 - 1.8 * 32.0) as usize + 4;
    let lit = |light: Value| at(&color(&model, &front(), &json!({ "shade": [0.5, 0.5, 0.5], "light": light })), shadow, 64)[0];
    let with = |cast: Value, none: Value| lit(json!({ "direction": [1, 0, 1], "step": [0.1, 0.2], "cast": cast, "no_shadow": none }));
    assert_eq!(with(json!([]), json!([])), 128, "all parts cast");
    assert_eq!(with(json!(["block*"]), json!([])), 128);
    assert_eq!(with(json!(["wall*"]), json!([])), 255);
    assert_eq!(with(json!(["block*"]), json!(["block*"])), 255, "no_shadow wins");
}

/// A sheet in front of a larger one: a contour around both, and a jump of 16 pixels between them.
fn two_sheets() -> Vec<u8> {
    glb(&[plate("back", 0.0, [-1.5, -1.5, 1.5, 1.5]), plate("front", -0.5, [-0.5, -0.5, 0.5, 0.5])])
}

fn red_lines(extra: Value) -> Value {
    let mut lines = json!({ "color": "#ff0000", "opacity": 1, "width": 1, "blur": 0, "color_step": null, "crease": null, "depth_step": 4 });
    lines.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    json!({ "samples": 1, "lines": lines })
}

/// Lines in a row of pixels: how many pixels of the contour on the left, and of the jump.
fn strokes(extra: Value) -> (usize, usize) {
    let p = color(&two_sheets(), &front(), &red_lines(extra));
    (red(&p, 8..28, 64..65), red(&p, 38..58, 64..65))
}

#[test]
fn outlines_have_their_own_stroke() {
    let (contour, jump) = strokes(json!({}));
    assert!((1..=2).contains(&contour) && (1..=2).contains(&jump), "{contour} {jump}");
    let (wide, same) = strokes(json!({ "outer": { "width": 5 } }));
    assert!(wide >= contour + 3 && same == jump, "{wide} {same}");
    assert_eq!(strokes(json!({ "outer": { "opacity": 0 } })), (0, jump), "only the contour goes");
    // An even width is drawn as written.
    for width in [2, 3, 4] {
        assert_eq!(strokes(json!({ "width": width })).0, width);
    }
    // Without `width` of its own, the outline follows the other lines.
    assert_eq!(strokes(json!({ "width": 4, "outer": { "opacity": 1 } })), strokes(json!({ "width": 4 })));
    // A jump above `outer_step` is an outline as well.
    assert_eq!(strokes(json!({ "outer": { "opacity": 0 }, "outer_step": 10 })), (0, 0));
    assert_eq!(strokes(json!({ "outer": { "opacity": 0 }, "outer_step": 30 })), (0, jump));
    assert_eq!(strokes(json!({ "outer": { "opacity": 0 }, "outer_step": 10, "rules": [{ "parts": ["*"], "outer_step": null }] })), (0, jump));
}

#[test]
fn lines_can_be_weaker_on_a_part() {
    let row = |rules: Value| {
        let p = color(&two_sheets(), &front(), &red_lines(json!({ "rules": rules })));
        (38..58).map(|x| at(&p, x, 64)[1]).min().unwrap()
    };
    assert_eq!(row(json!([])), 0);
    assert_eq!(row(json!([{ "parts": ["*"], "strength": 0.4 }])), 153);
    assert_eq!(row(json!([{ "parts": ["*"], "strength": 0 }])), 255);
}

/// A node that mirrors its mesh turns the winding round, which is not a change of the front.
#[test]
fn a_mirrored_node_keeps_its_front() {
    // A sheet that faces the camera and one that does not, left of the middle, each with normals
    // that the file gives or leaves out.
    let towards = [[-1.5, 0.0, -1.0], [-0.5, 0.0, -1.0], [-0.5, 0.0, 1.0], [-1.5, 0.0, 1.0]];
    let mut away = towards;
    away.reverse();
    let model = |corners: [[f64; 3]; 4], scale: Value, normal: Option<f32>| {
        let mut sheet = flat("sheet", corners);
        sheet.node = json!({ "scale": scale });
        glb_with(&[sheet], |doc, bin| {
            let Some(z) = normal else { return };
            doc["bufferViews"].as_array_mut().unwrap().push(json!({ "buffer": 0, "byteOffset": bin.len(), "byteLength": 48 }));
            (0..4).for_each(|_| [0.0, 0.0, z].iter().for_each(|v: &f32| bin.extend(v.to_le_bytes())));
            doc["accessors"].as_array_mut().unwrap().push(json!({ "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC3" }));
            doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = json!(2);
        })
    };
    let side = |material: Value| json!({ "background": "#000000", "materials": [material] });
    let (cull, inside) = (side(json!({ "names": ["sheet*"], "cull": true })), side(json!({ "names": ["sheet*"], "inside": "#204060" })));
    for (scale, x) in [(json!([1, 1, 1]), 32), (json!([-1, 1, 1]), 96), (json!([-1, -1, 1]), 96), (json!([1, -1, 1]), 32)] {
        for (corners, z, culled, lining) in [(towards, 1.0, [255; 3], [255; 3]), (away, -1.0, [0; 3], [0x20, 0x40, 0x60])] {
            for normal in [None, Some(z)] {
                let model = model(corners, scale.clone(), normal);
                let seen = |shade: &Value| at(&color(&model, &front(), shade), x, 64);
                assert_eq!((seen(&cull), seen(&inside)), (culled, lining), "{scale} {normal:?}");
                // A pick reports the normal as the camera meets it.
                let normal = at(&pixels(&draw(&model, &front(), &json!({}), &["normal"]).pictures[1].2), x, 64);
                assert!(normal[2] > 250, "{scale} {normal:?}");
            }
        }
    }
}

/// Joints place a skinned mesh. The node of the mesh has no say in it, and none in what is its front.
#[test]
fn a_mirrored_node_of_a_skin_changes_nothing() {
    let mut sheet = flat("sheet", [[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]);
    sheet.node = json!({ "skin": 0, "scale": [-1, 1, 1] });
    let model = glb_with(&[sheet], |doc, bin| {
        doc["bufferViews"].as_array_mut().unwrap().push(json!({ "buffer": 0, "byteOffset": bin.len(), "byteLength": 32, "byteStride": 8 }));
        (0..4).for_each(|_| bin.extend([0u8, 0, 0, 0, 255, 0, 0, 0]));
        let accs = doc["accessors"].as_array_mut().unwrap();
        accs.push(json!({ "bufferView": 2, "componentType": 5121, "count": 4, "type": "VEC4" }));
        accs.push(json!({ "bufferView": 2, "byteOffset": 4, "componentType": 5121, "normalized": true, "count": 4, "type": "VEC4" }));
        doc["skins"] = json!([{ "joints": [1] }]);
        doc["nodes"].as_array_mut().unwrap().push(json!({ "name": "joint" }));
        doc["scenes"][0]["nodes"] = json!([0, 1]);
        doc["meshes"][0]["primitives"][0]["attributes"]["JOINTS_0"] = json!(2);
        doc["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"] = json!(3);
    });
    let shade = json!({ "background": "#000000", "materials": [{ "names": ["sheet*"], "cull": true }] });
    assert_eq!(at(&color(&model, &front(), &shade), 64, 64), [255; 3]);
}

/// Later entries of `materials` win, also when they switch something back.
#[test]
fn the_last_entry_can_switch_back() {
    let away = [[-1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 0.0, -1.0]];
    let middle = |materials: Value| {
        let shade = json!({ "background": "#000000", "shade": [0.5, 0.5, 0.5], "light": { "direction": [0, 0, -1] }, "materials": materials });
        at(&color(&glb(&[flat("sheet", away)]), &front(), &shade), 64, 64)
    };
    let (shaded, lit, gone) = ([128; 3], [255; 3], [0; 3]);
    for (key, off, changed) in [("cull", true, gone), ("light", false, lit)] {
        let entry = |names: &str, v: bool| json!({ "names": [names], key: v });
        assert_eq!(middle(json!([entry("*", off)])), changed, "{key}");
        assert_eq!(middle(json!([entry("*", off), entry("sheet*", !off)])), shaded, "{key}");
        assert_eq!(middle(json!([entry("sheet*", !off), entry("*", off)])), changed, "{key}");
        assert_eq!(middle(json!([entry("*", off), { "names": ["sheet*"], "shade": [0.5, 0.5, 0.5] }])), changed, "{key}");
    }
}

/// Parts of the same colour in the same plane have a line between them only when both are listed.
#[test]
fn a_line_between_parts_that_touch() {
    let model = glb(&[plate("left", 0.0, [-1.5, -1.5, 0.0, 1.5]), plate("right", 0.0, [0.0, -1.5, 1.5, 1.5])]);
    let seam = |between: Value| red(&color(&model, &front(), &red_lines(json!({ "between": between }))), 58..70, 64..65);
    assert_eq!((seam(json!([])), seam(json!(["left*"]))), (0, 0));
    assert!(seam(json!(["left*", "right*"])) > 0);
}

/// `depth_reach` compares points further apart: the line gets wider, and a jump that is spread over
/// several pixels is found.
#[test]
fn depth_reach_looks_further() {
    let (_, near) = strokes(json!({ "depth_reach": 1 }));
    let (_, far) = strokes(json!({ "depth_reach": 4 }));
    assert!(far >= near + 4, "{near} {far}");
    // A flat slope of 45 degrees between two flat sheets, 4 pixels wide.
    let d = 4.0 * 4.0 / SIZE as f64;
    let model = glb(&[
        flat("low", [[-1.5, 0.0, -1.5], [0.0, 0.0, -1.5], [0.0, 0.0, 1.5], [-1.5, 0.0, 1.5]]),
        flat("slope", [[0.0, 0.0, -1.5], [d, -d, -1.5], [d, -d, 1.5], [0.0, 0.0, 1.5]]),
        flat("high", [[d, -d, -1.5], [1.5, -d, -1.5], [1.5, -d, 1.5], [d, -d, 1.5]]),
    ]);
    let found = |reach: f64| red(&color(&model, &front(), &red_lines(json!({ "depth_step": 2.5, "depth_reach": reach }))), 54..78, 64..65);
    assert_eq!(found(1.0), 0, "one pixel apart, the depth bends by one pixel at most");
    assert!(found(4.0) > 0);
}

/// A part thinner than `depth_reach` has one line, not one at each end of the distance.
#[test]
fn thin_parts_have_one_line() {
    let px = 4.0 / SIZE as f64;
    for fov in [None, Some(30)] {
        for width in [1.0, 2.0, 5.0] {
            let strand = plate("strand", -0.5, [0.0, -1.0, width * px, 1.0]);
            // In front of the background, and in front of a body.
            for shapes in [vec![strand.clone()], vec![strand.clone(), plate("body", 0.0, [-1.5, -1.5, 1.5, 1.5])]] {
                let mut camera = front();
                fov.into_iter().for_each(|f: u32| camera["fov"] = json!(f));
                let p = color(&glb(&shapes), &camera, &red_lines(json!({ "outer": { "width": 1 }, "outer_step": 4, "depth_reach": 4 })));
                let row: Vec<bool> = (48..88).map(|x| at(&p, x, 64) == [255, 0, 0]).collect();
                let runs = row.windows(2).filter(|w| !w[0] && w[1]).count();
                let all = row.iter().filter(|r| **r).count();
                assert_eq!(runs, 1, "{fov:?} {width} {row:?}");
                assert!((all as f64 - (width + 8.0)).abs() <= 2.0, "{fov:?} {width} {all}");
            }
        }
    }
}

/// Without `height`, the whole model is in the picture, whatever its shape.
#[test]
fn a_tall_picture_shows_the_whole_width() {
    let model = glb(&[cuboid("box", [-1.5, -0.1, -0.5], [1.5, 0.1, 0.5])]);
    let covered = |w: usize, h: usize| {
        let camera = json!({ "size": [w, h], "views": [{ "name": "v" }] });
        let p = grid(&draw(&model, &camera, &json!({ "samples": 1 }), &[]).pictures[0].2, w, h);
        let cols: Vec<usize> = (0..w).filter(|&x| p[h / 2 * w + x] != p[0]).collect();
        (cols[0], cols[cols.len() - 1])
    };
    let (lo, hi) = covered(128, 128);
    assert!(lo > 0 && hi < 127);
    assert_eq!(covered(128, 256), (lo, hi), "the width decides");
    assert_eq!(covered(256, 128), (lo + 64, hi + 64), "the height decides");
}

/// Lines are not cut off at some distance from the figure.
#[test]
fn wide_lines_are_whole() {
    let model = glb(&[plate("sheet", 0.0, [-0.25, -0.25, 0.25, 0.25])]);
    let left = |extra: Value| {
        let p = color(&model, &front(), &red_lines(extra));
        (0..SIZE).find(|&x| at(&p, x, 64) != p[0]).unwrap()
    };
    // The sheet begins at pixel 56.
    for width in [8, 20, 40, 64] {
        for extra in [json!({ "width": width }), json!({ "outer": { "width": width } })] {
            let x = left(extra);
            assert!(x.abs_diff(56 - width / 2) <= 1, "{width} {x}");
        }
    }
    let reach = left(json!({ "width": 20, "outer_step": 4, "depth_reach": 16 }));
    assert!(reach.abs_diff(56 - 10 - 16) <= 1, "{reach}");
    let (plain, soft) = (left(json!({ "width": 20 })), left(json!({ "width": 20, "blur": 8 })));
    assert!(plain - soft >= 8, "{plain} {soft}");
}

/// Names of the newer lists are reported like the others.
#[test]
fn every_list_of_names_is_checked() {
    let shade = json!({ "light": { "cast": ["sun*", "box*"] }, "materials": [{ "names": ["metal*"], "cull": true }], "lines": { "between": ["finger*"] } });
    let r = draw(&glb(&[cuboid("box", [-1.0; 3], [1.0; 3])]), &front(), &shade, &[]);
    assert_eq!(r.json["unknown_parts"], json!(["finger*", "metal*", "sun*"]));
}

/// Where parts lie in the same plane, rounding may put the first hit a little behind another one.
#[test]
fn nothing_in_front_of_the_first_hit() {
    let square = |w: f64| [[-w, 0.0, -w], [w, 0.0, -w], [w, 0.0, w], [-w, 0.0, w]];
    let model = glb(&[flat("a", square(1000.0)), flat("b", square(1300.0)), flat("c", square(1700.0))]);
    let camera = json!({ "size": SIZE, "center": [0, 0, 0], "height": 4000, "views": [
        { "name": "flat", "yaw": 33, "pitch": 21, "roll": 7 }, { "name": "deep", "yaw": 33, "pitch": 21, "roll": 7, "fov": 20 },
    ] });
    let camera = camera.to_string();
    let picks: Vec<(usize, usize)> = (48..80).flat_map(|y| (48..80).map(move |x| (x, y))).collect();
    let r = render(&RenderJob { model: &model, camera: &camera, picks: &picks, ..Default::default() }).unwrap();
    for p in r.json["views"].as_array().unwrap().iter().flat_map(|v| v["picks"].as_array().unwrap()) {
        let behind: Vec<f64> = p["hits"].as_array().unwrap().iter().map(|h| h["behind"].as_f64().unwrap()).collect();
        assert_eq!(behind.len(), 3);
        assert!(behind[0] == 0.0 && behind.iter().all(|b| *b >= 0.0), "{p}");
    }
}

/// Every view gets the texture that belongs to it, whether one view or several use it, and pictures
/// are handed over one by one.
#[test]
fn views_keep_their_textures_apart() {
    let sheet = plate("sheet", 0.0, [-1.0, -1.0, 1.0, 1.0]);
    let corners = sheet.verts.len();
    let model = glb_with(&[sheet], |doc, bin| {
        doc["bufferViews"].as_array_mut().unwrap().push(json!({ "buffer": 0, "byteOffset": bin.len(), "byteLength": corners * 8 }));
        bin.resize(bin.len() + corners * 8, 0);
        doc["accessors"].as_array_mut().unwrap().push(json!({ "bufferView": 2, "componentType": 5126, "count": corners, "type": "VEC2" }));
        doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = json!(2);
    });
    // Views 0 to 9 have a picture each; views 10 to 19 share two.
    let file = |v: usize| if v < 10 { v } else { 10 + v % 2 };
    let shade_of = |f: usize| [20 * f as u8, 5, 9];
    let views: Vec<Value> = (0..20).map(|v| json!({ "name": format!("v{v}"), "textures": { "sheet": format!("{}.png", file(v)) } })).collect();
    let camera = json!({ "size": SIZE, "center": [0, 0, 0], "height": 4, "views": views }).to_string();
    let pictures: Vec<(String, Vec<u8>)> = (0..12).map(|f| (format!("{f}.png"), rgb_png(8, 8, |_, _| shade_of(f)))).collect();
    let job = RenderJob { model: &model, camera: &camera, pictures: &pictures, color: true, aux: &["base".to_string()], threads: 4, ..Default::default() };
    let r = render(&job).unwrap();
    let names: Vec<(&str, &str)> = r.pictures.iter().map(|p| (&*p.0, &*p.1)).collect();
    let want: Vec<(String, &str)> = (0..20).flat_map(|v| ["color", "base"].map(|k| (format!("v{v}"), k))).collect();
    assert!(names.iter().zip(&want).all(|(a, b)| a.0 == b.0 && a.1 == b.1) && names.len() == want.len(), "{names:?}");
    for (i, p) in r.pictures.iter().enumerate() {
        assert_eq!(at(&pixels(&p.2), 64, 64), shade_of(file(i / 2)), "{} {}", p.0, p.1);
    }
    // A picture that cannot be stored ends the run.
    let e = mmcad_render::render_to(&job, &|view, _, _| if view == "v7" { Err("disk full".into()) } else { Ok(()) }).unwrap_err();
    assert!(e.contains("v7") && e.contains("disk full"), "{e}");
    // A damaged picture names its file.
    let mut broken = pictures.clone();
    broken[3].1.truncate(60);
    let e = render(&RenderJob { pictures: &broken, ..job }).err().unwrap();
    assert!(e.contains("3.png"), "{e}");
}

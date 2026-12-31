//! Label pictures, cameras and clip windows of `mmcad_render::compare`.

mod common;

use common::*;
use mmcad_render::{compare, pictures, Job, Report};
use serde_json::{json, Value};

type Files = Vec<(String, Vec<u8>)>;

fn job(model: &[u8], reference: Option<&[u8]>, files: &Files, views: &Value, limits: Option<Value>) -> Result<Report, String> {
    let limits = limits.map(|l| l.to_string());
    let views = views.to_string();
    compare(&Job { model, reference, pictures: files, views: &views, limits: limits.as_deref(), labels: true, ..Job::default() })
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

const EMPTY: [u8; 3] = [0, 0, 0];
const RED: [u8; 3] = [200, 0, 0];
const BLUE: [u8; 3] = [0, 0, 200];

/// A box 2 wide, 1 deep and 4 high whose upper quarter is a second region.
fn figure(cap: f64) -> Vec<u8> {
    glb(&[cuboid("body", [-1.0, 0.0, 0.0], [1.0, 1.0, cap]), cuboid("hat", [-1.0, 0.0, cap], [1.0, 1.0, 4.0])])
}

/// The front of `figure(3.0)` at 20 pixels per unit with its lowest middle point at (50, 90).
fn drawn(x: usize, y: usize) -> [u8; 3] {
    match (x, y) {
        (30..=69, 10..=29) => BLUE,
        (30..=69, 30..=89) => RED,
        _ => EMPTY,
    }
}

fn drawn_views() -> Value {
    json!({
        "size": 100, "measure": 4, "regions": { "body": ["body"], "hat": ["hat"] },
        "colors": { "empty": ["#000000"], "body": ["#c80000"], "hat": ["#0000C8"] },
        "views": [{ "name": "front", "ref": "front.png", "camera": { "scale": 20, "at": [50, 90] } }]
    })
}

fn file(data: Vec<u8>) -> Files {
    vec![("front.png".into(), data)]
}

#[test]
fn a_picture_is_measured_like_the_model_it_shows() {
    let png = file(rgb_png(100, 100, drawn));
    let limits = json!({ "limits": [{ "view": "*", "metric": "outline_max", "max": 0 }, { "view": "*", "metric": "inner_max:body|hat", "max": 0 }] });
    let r = job(&figure(3.0), None, &png, &drawn_views(), Some(limits)).unwrap();
    assert_eq!(r.exit_code, 0, "{}", r.json);
    let v = &r.json["views"]["front"];
    assert_eq!(v["iou"], json!({ "body": 100.0, "figure": 100.0, "hat": 100.0 }));
    // The seam 0.2 higher: 4 pixels, 5 % of the height of 4.
    let r = job(&figure(3.2), None, &png, &drawn_views(), None).unwrap().json;
    let v = &r["views"]["front"];
    assert_eq!((num(&v["iou"]["figure"]), num(&v["inner"]["body|hat"]["mean"])), (100.0, 5.0));
    assert_eq!(v["moved"]["hat"], json!({ "left": 0.0, "right": 0.0, "top": 0.0, "bottom": -5.0 }));
    assert_eq!(v["moved"]["body"], json!({ "left": 0.0, "right": 0.0, "top": -5.0, "bottom": 0.0 }));
}

#[test]
fn a_picture_of_the_reference_gives_the_same_report_as_the_reference() {
    let (reference, model) = (head_glb(0.0), head_glb(14.0));
    let mut views = json!({
        "size": 300, "frame": { "center": [0, 0, 0.12], "height": 0.3 }, "measure": 0.2,
        "regions": { "hair": ["hair"], "back": ["hair_back"], "skin": ["skin"] },
        "colors": { "empty": ["#ffffff"], "hair": ["#102030"], "back": ["#405060"], "skin": ["#708090"], "other": ["#010101"] },
        "views": [{ "name": "a" }, { "name": "b", "yaw": 35, "pitch": 14, "roll": 9 }, { "name": "c", "yaw": 180 }]
    });
    let direct = job(&model, Some(&reference), &vec![], &views, None).unwrap();
    let shown = job(&reference, Some(&reference), &vec![], &views, None).unwrap().labels;
    let files: Files = shown.into_iter().map(|(name, png)| (format!("{name}.png"), png)).collect();
    for v in views["views"].as_array_mut().unwrap() {
        v["ref"] = json!(format!("{}.png", v["name"].as_str().unwrap()));
    }
    assert_eq!(pictures(&views.to_string()).unwrap(), ["a.png", "b.png", "c.png"]);
    let through = job(&model, None, &files, &views, None).unwrap();
    assert_eq!(direct.json["views"], through.json["views"]);
    assert!(num(&direct.json["views"]["a"]["inner"]["hair|skin"]["mean"]) > 0.1);
}

#[test]
fn camera_scale_origin_and_position_place_the_model() {
    let png = file(rgb_png(100, 100, drawn));
    let mut views = drawn_views();
    let mut moved = |camera: Value| {
        views["views"][0]["camera"] = camera;
        job(&figure(3.0), None, &png, &views, None).unwrap().json["views"]["front"]["moved"]["hat"].clone()
    };
    let at = |l: f64, r: f64, t: f64, b: f64| json!({ "left": l, "right": r, "top": t, "bottom": b });
    assert_eq!(moved(json!({ "scale": 20, "at": [50, 90] })), at(0.0, 0.0, 0.0, 0.0));
    // Four pixels are 5 % at 20 pixels per unit.
    assert_eq!(moved(json!({ "scale": 20, "at": [54, 86] })), at(5.0, 5.0, -5.0, -5.0));
    // The origin is the point of the model that is seen at that position.
    assert_eq!(moved(json!({ "scale": 20, "at": [50, 10], "origin": [0, 0, 4] })), at(0.0, 0.0, 0.0, 0.0));
    // Without a position it is the middle of the image.
    assert_eq!(moved(json!({ "scale": 20, "origin": [0, 0, 2] })), at(0.0, 0.0, 0.0, 0.0));
}

#[test]
fn a_clip_window_leaves_out_the_rest_and_is_not_a_contour() {
    // The picture has a third thing below the hat that the model lacks.
    let png = file(rgb_png(100, 100, |x, y| if y >= 60 && x < 95 { [9, 9, 9] } else { drawn(x, y) }));
    let mut views = drawn_views();
    views["colors"]["other"] = json!(["#090909"]);
    let limits = json!({ "limits": [{ "view": "*", "metric": "outline_max", "max": 0 }, { "view": "*", "metric": "iou:body", "min": 100 }] });
    assert_eq!(job(&figure(3.0), None, &png, &views, Some(limits.clone())).unwrap().exit_code, 2);
    views["views"][0]["clip"] = json!([0, 0, 100, 60]);
    let r = job(&figure(3.0), None, &png, &views, Some(limits)).unwrap();
    assert_eq!(r.exit_code, 0, "{}", r.json);
    assert_eq!(r.json["views"]["front"]["iou"], json!({ "body": 100.0, "figure": 100.0, "hat": 100.0 }));
    // Label pictures show the whole model, whatever is compared.
    let whole = job(&figure(3.0), None, &file(rgb_png(100, 100, drawn)), &drawn_views(), None).unwrap().labels;
    assert!(r.labels == whole);
    // They use the first colour of each region.
    let mut two = drawn_views();
    two["colors"]["body"] = json!(["#c80000", "#0a0a0a"]);
    assert!(job(&figure(3.0), None, &file(rgb_png(100, 100, drawn)), &two, None).unwrap().labels == whole);
    // Two uprights 0.1 apart, cut above and below: only the sides are contours, 2 pixels apart.
    // Pixels along the cuts would pull the mean below the maximum.
    views["views"][0]["clip"] = json!([0, 40, 100, 60]);
    let shifted = glb(&[cuboid("body", [-0.9, 0.0, 0.0], [1.1, 1.0, 3.0]), cuboid("hat", [-0.9, 0.0, 3.0], [1.1, 1.0, 4.0])]);
    let v = &job(&shifted, None, &png, &views, None).unwrap().json["views"]["front"];
    assert_eq!((num(&v["outline_mean"]), num(&v["outline_max"]["value"])), (2.5, 2.5));
}

#[test]
fn a_model_that_leaves_the_picture_fails() {
    let views = drawn_views();
    let png = file(rgb_png(100, 100, drawn));
    let wide = |x: f64| glb(&[cuboid("body", [-1.0, 0.0, 0.0], [x, 1.0, 3.0]), cuboid("hat", [-1.0, 0.0, 3.0], [1.0, 1.0, 4.0])]);
    assert_eq!(job(&wide(2.5), None, &png, &views, None).unwrap().exit_code, 0); // ends with the image
    let r = job(&wide(2.6), None, &png, &views, None).unwrap();
    assert_eq!((r.exit_code, &r.json["violations"][0]["code"]), (2, &json!("compare_clipped")));
    // A drawing that touches a border may go on behind it, so there, and only there, the model may leave.
    let boxes = [([-9.0, 1.0], [0.0, 2.0]), ([0.0, 1.0], [9.0, 2.0]), ([0.0, 1.0], [1.0, 9.0]), ([0.0, -9.0], [1.0, 1.0])];
    let touching = |side: usize| move |x: usize, y: usize| if [x == 0, x == 99, y == 0, y == 99][side] && (x, y) != (y, x) && x + y != 99 { RED } else { drawn(x, y) };
    for (i, (lo, hi)) in boxes.into_iter().enumerate() {
        let model = glb(&[cuboid("body", [lo[0], 0.0, lo[1]], [hi[0], 1.0, hi[1]]), cuboid("hat", [0.0, 0.0, 1.0], [1.0, 1.0, 2.0])]);
        for side in 0..4 {
            let r = job(&model, None, &file(rgb_png(100, 100, touching(side))), &views, None).unwrap();
            assert_eq!(r.exit_code, if side == i { 0 } else { 2 }, "model leaves at {i}, drawing touches {side}");
        }
    }
    // Only the part of a border that lies in the clip window counts, for the model and for the drawing.
    // The arm leaves on the right between 1 and 2 above the feet, which is row 50 to 69.
    let arm = glb(&[cuboid("body", [-1.0, 0.0, 0.0], [1.0, 1.0, 3.0]), cuboid("hat", [-1.0, 0.0, 3.0], [1.0, 1.0, 4.0]), cuboid("body", [0.0, 0.0, 1.0], [9.0, 1.0, 2.0])]);
    let at_the_border = |rows: std::ops::Range<usize>| file(rgb_png(100, 100, move |x, y| if x > 95 && rows.contains(&y) { RED } else { drawn(x, y) }));
    for (clip, rows, code) in [
        ([0, 0, 100, 45], 0..0, 0),   // the arm is outside of the window
        ([0, 0, 100, 60], 0..0, 2),   // it is inside
        ([0, 0, 100, 80], 85..95, 2), // the drawing touches the same border, but outside of the window
        ([0, 0, 100, 80], 55..60, 0),
        ([0, 0, 90, 80], 0..0, 0), // the window does not reach the border
    ] {
        let mut views = drawn_views();
        views["views"][0]["clip"] = json!(clip);
        let r = job(&arm, None, &at_the_border(rows.clone()), &views, None).unwrap();
        assert_eq!(r.exit_code, code, "{clip:?} {rows:?}");
    }
}

#[test]
fn problems_with_pictures_are_errors() {
    let model = figure(3.0);
    let good = rgb_png(100, 100, drawn);
    let error = |png: Vec<u8>, views: &Value| match job(&model, None, &file(png), views, None) {
        Ok(r) => panic!("expected an error, got {}", r.json),
        Err(e) => e,
    };
    let e = error(rgb_png(100, 100, |x, y| if (x, y) == (31, 12) { [1, 2, 3] } else { drawn(x, y) }), &drawn_views());
    assert!(e.contains("'#010203' at [31, 12]"), "{e}");
    assert!(error(rgb_png(100, 99, drawn), &drawn_views()).contains("100x99"));
    assert!(error(rgb_png(50, 200, drawn), &drawn_views()).contains("50x200"));
    assert!(error(vec![], &drawn_views()).contains("not a PNG"));
    let e = job(&model, None, &vec![], &drawn_views(), None).err().unwrap();
    assert!(e.contains("'front.png' was not given"), "{e}");
    for (change, want) in [
        (("measure", json!("height")), "'measure' must be a length"),
        (("measure", json!({ "from": "a", "to": "b" })), "'measure' must be a length"),
        (("colors", json!({ "empty": ["#000000"], "body": ["#c80000"] })), "region 'hat' has no colour"),
        (("views", json!([{ "name": "x" }])), "a reference .glb is needed"),
    ] {
        let mut views = drawn_views();
        views[change.0] = change.1;
        let e = error(good.clone(), &views);
        assert!(e.contains(want), "{want}: {e}");
    }
    let e = job(&model, Some(&model), &vec![], &json!({ "views": [{ "name": "a" }] }), None).err().unwrap();
    assert!(e.contains("label pictures need a colour for 'empty'"), "{e}");
}

/// Every way to store the same picture gives the same numbers.
#[test]
fn png_kinds_and_filters_are_read() {
    let want = job(&figure(3.2), None, &file(rgb_png(100, 100, drawn)), &drawn_views(), None).unwrap().json;
    let same = |png: Vec<u8>, what: &str| {
        let got = job(&figure(3.2), None, &file(png), &drawn_views(), None).unwrap_or_else(|e| panic!("{what}: {e}")).json;
        assert_eq!(got, want, "{what}");
    };
    let index = |x: usize, y: usize| match drawn(x, y) {
        EMPTY => 0u8,
        RED => 1,
        _ => 2,
    };
    let palette = [EMPTY, RED, BLUE].concat();
    for filter in 0..5 {
        same(png(2, 8, 100, 100, &[], filter, |x, y| drawn(x, y).to_vec()), &format!("rgb, filter {filter}"));
        let clear = |x: usize, y: usize| if drawn(x, y) == EMPTY { vec![7, x as u8, 7, 0] } else { [&drawn(x, y)[..], &[255]].concat() };
        same(png(6, 8, 100, 100, &[], filter, clear), &format!("rgba, filter {filter}"));
        same(png(3, 8, 100, 100, &[(b"PLTE", &palette)], filter, |x, y| vec![index(x, y)]), &format!("palette, filter {filter}"));
        for depth in [2, 4] {
            same(png(3, depth, 100, 100, &[(b"PLTE", &palette)], filter, |x, y| vec![index(x, y)]), &format!("{depth}-bit palette, filter {filter}"));
        }
        // A colour that is transparent in the palette is empty, whatever it looks like.
        let odd = [[5, 5, 5], RED, BLUE].concat();
        same(png(3, 8, 100, 100, &[(b"PLTE", &odd), (b"tRNS", &[0])], filter, |x, y| vec![index(x, y)]), "transparent palette entry");
    }
    let mut views = drawn_views();
    views["colors"] = json!({ "empty": ["#000000"], "body": ["#555555"], "hat": ["#aaaaaa"] });
    for (kind, depth, unit) in [(0, 2, 1u8), (0, 8, 85), (4, 8, 85)] {
        let grey = |x: usize, y: usize| if kind == 4 { vec![unit * index(x, y), 255] } else { vec![unit * index(x, y)] };
        let got = job(&figure(3.2), None, &file(png(kind, depth, 100, 100, &[], 1, grey)), &views, None).unwrap().json;
        assert_eq!(got["views"], want["views"], "grey {depth}");
    }
}

#[test]
fn damaged_pictures_give_errors_and_never_panic() {
    let model = figure(3.0);
    let views = drawn_views().to_string();
    let read = |png: &[u8]| compare(&Job { model: &model, pictures: &file(png.to_vec()), views: &views, ..Job::default() });
    let good = png(3, 4, 100, 100, &[(b"PLTE", &[EMPTY, RED, BLUE].concat())], 4, |x, y| vec![if drawn(x, y) == EMPTY { 0 } else { 1 }]);
    assert!(read(&good).is_ok());
    for n in 0..good.len() - 12 {
        assert!(read(&good[..n]).is_err(), "cut at {n}");
    }
    let mut s = 1u64;
    for i in 0..1500 {
        let mut bad = good.clone();
        for _ in 0..1 + i % 3 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let at = s as usize % bad.len().min(400);
            bad[at] = (s >> 32) as u8;
        }
        assert!(bad == good || read(&bad).is_err());
        let _ = read(&sealed(bad));
    }
    // A changed pixel that is still a valid colour shows in the checksum only.
    let plain = rgb_png(100, 100, drawn);
    let at = plain.windows(3).position(|w| w == RED).unwrap();
    let mut bad = plain.clone();
    bad[at..at + 3].copy_from_slice(&BLUE);
    assert!(read(&plain).is_ok() && read(&bad).err().unwrap().contains("checksum of a chunk"));
    assert!(read(&sealed(bad)).err().unwrap().contains("pixel data is damaged"));
    // Two colours of a palette that have changed places.
    let red = good.windows(3).position(|w| w == RED).unwrap();
    let mut swapped = good.clone();
    swapped[red..red + 6].copy_from_slice(&[BLUE, RED].concat());
    assert!(read(&swapped).err().unwrap().contains("checksum of a chunk"));
    let head = |at: usize, value: u8| {
        let mut bad = good.clone();
        bad[16 + at] = value;
        read(&sealed(bad)).err().unwrap()
    };
    assert!(head(0, 1).contains("pixels; 1 to 4096"));
    assert!(head(3, 0).contains("pixels; 1 to 4096"));
    assert!(head(8, 16).contains("16-bit"));
    assert!(head(9, 5).contains("colour type 5"));
    assert!(head(12, 1).contains("interlaced"));
    let half = png(6, 8, 100, 100, &[], 0, |x, _| vec![0, 0, 0, if x == 3 { 128 } else { 255 }]);
    assert!(read(&half).err().unwrap().contains("[3, 0] is half transparent"));
    let outside = png(3, 8, 100, 100, &[(b"PLTE", &EMPTY)], 0, |_, _| vec![1]);
    assert!(read(&outside).err().unwrap().contains("outside the palette"));
}

#[test]
fn small_regions_can_be_left_out_without_hiding_a_loss() {
    let skin = cuboid("skin", [-1.0, 0.0, 0.0], [1.0, 1.0, 4.0]);
    // From the front the ear shows only 0.05 of its width, from the side all of it.
    let ear = cuboid("ear", [1.0, 0.0, 2.0], [1.05, 1.0, 3.0]);
    let (with, without) = (glb(&[skin.clone(), ear]), glb(&[skin]));
    let views = |names: &[(&str, i32)]| json!({ "size": 200, "regions": { "ear": ["ear"], "skin": ["skin"] },
        "views": names.iter().map(|(n, yaw)| json!({ "name": n, "yaw": yaw })).collect::<Vec<_>>() });
    let limit = |min_px: usize| Some(json!({ "limits": [{ "view": "*", "metric": "iou:ear", "min": 80, "min_px": min_px }] }));
    let count = |r: &Report, key: &str| r.json[key].as_array().unwrap().len();

    // A sliver that only the reference shows: a failure, or not looked at below 200 pixels.
    let front = views(&[("front", 0), ("side", 90)]);
    let half = glb(&[cuboid("skin", [-1.0, 0.0, 0.0], [1.0, 1.0, 4.0]), cuboid("ear", [1.0, 0.05, 2.0], [1.001, 1.0, 3.0])]);
    let run = |m: &[u8], v: &Value, l: String| compare(&Job { model: m, reference: Some(&with), views: &v.to_string(), limits: Some(&l), ..Job::default() }).unwrap();
    let text = |n| limit(n).unwrap().to_string();
    let r = run(&half, &front, text(0));
    assert_eq!((r.exit_code, &r.json["unmeasured"][0]["view"]), (2, &json!("front")), "{}", r.json);
    let r = run(&half, &front, text(200));
    assert_eq!((r.exit_code, count(&r, "not_visible")), (0, 1), "{}", r.json);
    assert_eq!(r.json["not_visible"][0]["reason"], "fewer than 200 pixels in both pictures");
    // The ear is gone: the side view still fails.
    let r = run(&without, &front, text(200));
    assert_eq!((r.exit_code, &r.json["unmeasured"][0]["view"]), (2, &json!("side")));
    // A view in which nothing is large enough has checked nothing.
    let r = run(&with, &views(&[("front", 0)]), text(200));
    assert_eq!((r.exit_code, count(&r, "unmeasured")), (2, 1));
    // The larger side counts, so a region that is much too large in the model is not left out.
    let large = glb(&[cuboid("skin", [-1.0, 0.0, 0.0], [1.0, 1.0, 4.0]), cuboid("ear", [1.0, 0.0, 1.0], [1.8, 1.0, 3.5])]);
    assert!(count(&run(&large, &views(&[("front", 0)]), text(200)), "violations") > 0);
    // `min_px` itself is enough: the drawn hat has 40 x 20 pixels.
    for (min_px, code) in [(800, 0), (801, 2)] {
        let hat = json!({ "limits": [{ "view": "*", "metric": "iou:hat", "min": 100, "min_px": min_px }] });
        assert_eq!(job(&figure(3.0), None, &file(rgb_png(100, 100, drawn)), &drawn_views(), Some(hat)).unwrap().exit_code, code);
    }
    // The larger side counts for a boundary too: about 40 pixels in the reference and 100 in the model.
    let seam = json!({ "limits": [{ "view": "*", "metric": "inner_max:ear|skin", "max": 0, "min_px": 70 }] });
    assert_eq!(count(&run(&large, &views(&[("front", 0)]), seam.to_string()), "violations"), 1);
}

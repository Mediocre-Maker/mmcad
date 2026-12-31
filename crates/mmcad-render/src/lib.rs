//! Opt-in multi-view region compare for `.glb` models (`mmcad compare`).
//!
//! Both models are drawn as region-ID maps with the same orthographic cameras. The frame (centre
//! and scale) comes from the reference or from the views file, never from the model under test.
//! Numbers and overlay images are identical on native and WASM builds.
//!
//! See `README.md` of this crate for the file formats and the exact meaning of each metric.

mod config;
mod glb;
mod metrics;
mod raster;

use config::{Bounds, Limits, Measure, Views, FIGURE, OTHER};
use glb::Model;
use mmcad_core::render::encode_png_rgb;
use raster::{Budget, Camera, Canvas};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

pub struct Report {
    /// The result object without anything that depends on the machine or the file paths.
    pub json: Value,
    /// 0 when everything passed, 2 when a limit failed or could not be measured.
    pub exit_code: i32,
    /// `(view name, PNG bytes)`, filled only when overlays were asked for.
    pub overlays: Vec<(String, Vec<u8>)>,
}

/// Part of the image that the bounding sphere of the reference fills.
const FILL: f64 = 0.9;

/// Value of a metric in one view. A metric without an entry is not visible in either picture.
enum Reading {
    Value(f64),
    /// One side has it and the other does not, so there is no distance to give.
    Missing(&'static str),
}

const ONLY_MODEL: &str = "only the model shows it";
const ONLY_REFERENCE: &str = "only the reference shows it";

type Readings = BTreeMap<String, Reading>;

fn round4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

/// Label of each part: 1.. for regions, `regions.len() + 1` for everything else.
/// The material name decides first, then the mesh name, then the node name.
fn label_parts(model: &Model, views: &Views, who: &str) -> Result<(Vec<u8>, BTreeSet<String>), String> {
    let mut unmapped = BTreeSet::new();
    let mut labels = Vec::with_capacity(model.parts.len());
    for p in &model.parts {
        let mut label = None;
        for name in [&p.material, &p.mesh, &p.node] {
            let mut hits = (0..views.regions.len())
                .filter(|&i| !name.is_empty() && views.regions[i].1.iter().any(|g| config::glob(g, name)));
            label = hits.next();
            if let (Some(a), Some(b)) = (label, hits.next()) {
                return Err(format!(
                    "{who}: '{name}' matches both region '{}' and region '{}'",
                    views.regions[a].0, views.regions[b].0
                ));
            }
            if label.is_some() {
                break;
            }
        }
        if label.is_none() {
            let shown = [&p.material, &p.mesh, &p.node].into_iter().find(|n| !n.is_empty());
            unmapped.insert(shown.map_or("(unnamed)", |n| &**n).to_string());
        }
        labels.push(label.unwrap_or(views.regions.len()) as u8 + 1);
    }
    Ok((labels, unmapped))
}

fn draw(model: &Model, labels: &[u8], cam: &Camera, budget: &mut Budget) -> Result<Canvas, String> {
    let mut canvas = Canvas::new(cam.size);
    // The whole model is charged before the first pixel, so a scene that is too large fails at once.
    for p in &model.parts {
        budget.spend(canvas.visits(cam, &p.verts, &p.tris)?)?;
    }
    for (p, &label) in model.parts.iter().zip(labels) {
        canvas.draw(cam, &p.verts, &p.tris, label)?;
    }
    Ok(canvas)
}

fn measure_length(reference: &Model, views: &Views) -> Result<f64, String> {
    let length = match &views.measure {
        Measure::Height => {
            let (lo, hi) = reference.bounds();
            hi.z - lo.z
        }
        Measure::Between(from, to) => {
            let find = |want: &str| {
                let mut hits = reference.nodes.iter().filter(|(n, _)| **n == *want);
                match (hits.next(), hits.next()) {
                    (Some((_, p)), None) => Ok(*p),
                    (None, _) => Err(format!("reference has no node named '{want}' for 'measure'")),
                    _ => Err(format!("reference has more than one node named '{want}' for 'measure'")),
                }
            };
            let d = find(to)? - find(from)?;
            d.dot(d).sqrt()
        }
    };
    if length > 0.0 && length.is_finite() {
        Ok(length)
    } else {
        Err("the reference length ('measure') is zero".into())
    }
}

struct Compared {
    json: Value,
    readings: Readings,
}

/// All metrics of one view. `pct` turns pixels into percent of the measure.
fn compare_view(r: &Canvas, m: &Canvas, views: &Views, pct: f64, budget: &mut Budget) -> Result<Compared, String> {
    let n = r.size;
    let pixels = (n * n) as u64;
    let px = |i: usize| json!([i % n, i / n]);
    let window = views.frame.is_some();
    let mut readings = Readings::new();
    let mut names: Vec<&str> = views.regions.iter().map(|(name, _)| name.as_str()).collect();
    names.push(OTHER);
    // One pass per region and a handful for the contours and widths.
    budget.spend(pixels * (names.len() as u64 + 8))?;

    let (mut iou, mut area) = (Map::new(), Map::new());
    let labels = std::iter::once((FIGURE, None)).chain(names.iter().enumerate().map(|(i, s)| (*s, Some(i as u8 + 1))));
    for (name, label) in labels {
        let (v, nr, nm) = metrics::overlap(&r.labels, &m.labels, |l| label.map_or(l != 0, |want| l == want));
        let Some(v) = v else { continue };
        let v = round4(v * 100.0);
        iou.insert(name.into(), json!(v));
        let ratio = (nr > 0).then(|| round4(nm as f64 / nr as f64 * 100.0));
        area.insert(name.into(), json!(ratio));
        // The report shows 0, but a region that one side lacks has not been measured: "at most
        // 105 % of the reference" must not pass because the region is gone.
        let reading = |v: Option<f64>| match (nr, nm, v) {
            (0, _, _) => Reading::Missing(ONLY_MODEL),
            (_, 0, _) | (_, _, None) => Reading::Missing(ONLY_REFERENCE),
            (_, _, Some(v)) => Reading::Value(v),
        };
        readings.insert(format!("iou:{name}"), reading(Some(v)));
        readings.insert(format!("area:{name}"), reading(ratio));
    }

    // Shared by the outer contour and every inner boundary.
    let mut distance = |a: &metrics::Contour, b: &metrics::Contour, mean_key: String, max_key: String| {
        let why = if a.is_empty() { ONLY_MODEL } else { ONLY_REFERENCE };
        // Two distance transforms of two passes each.
        budget.spend(4 * pixels)?;
        let g = metrics::gap(a, b, n).map(|g| (round4(g.mean * pct), round4(g.max * pct), g.at));
        let reading = |v: Option<f64>| v.map_or(Reading::Missing(why), Reading::Value);
        readings.insert(mean_key, reading(g.map(|g| g.0)));
        readings.insert(max_key, reading(g.map(|g| g.1)));
        Ok::<_, String>(g)
    };

    let (a, b) = (metrics::outline(&r.labels, n, window), metrics::outline(&m.labels, n, window));
    let outer = match a.is_empty() && b.is_empty() {
        true => None,
        false => distance(&a, &b, "outline_mean".into(), "outline_max".into())?,
    };

    let mut inner = Map::new();
    let (in_ref, in_model) = (metrics::boundaries(&r.labels, n), metrics::boundaries(&m.labels, n));
    let none = metrics::Contour::new();
    for labels in in_ref.keys().chain(in_model.keys()).collect::<BTreeSet<_>>() {
        let key = config::pair(names[labels.0 as usize - 1], names[labels.1 as usize - 1]);
        let (a, b) = (in_ref.get(labels).unwrap_or(&none), in_model.get(labels).unwrap_or(&none));
        let g = distance(a, b, format!("inner_mean:{key}"), format!("inner_max:{key}"))?;
        inner.insert(key, json!({ "mean": g.map(|g| g.0), "max": g.map(|g| g.1), "px": g.map(|g| px(g.2)) }));
    }

    let band = ((views.band / pct).round() as usize).max(1);
    let width = metrics::width(&r.labels, &m.labels, n, band);
    let value = width.as_ref().map(|w| round4(w.max * pct));
    readings.insert(
        "width_max".into(),
        value.map_or(Reading::Missing("no band is filled by both figures"), Reading::Value),
    );

    let json = json!({
        "iou": iou,
        "area": area,
        "outline_mean": outer.map(|g| g.0),
        "outline_max": { "value": outer.map(|g| g.1), "px": outer.map(|g| px(g.2)) },
        "inner": inner,
        "width_max": {
            "value": value,
            "px": width.as_ref().map(|w| json!([w.at.0, w.at.1])),
            "height": width.as_ref().map(|w| round4(w.height * 100.0)),
        },
    });
    Ok(Compared { json, readings })
}

#[derive(Default)]
struct Verdict {
    violations: Vec<Value>,
    waived: Vec<Value>,
    unused_waivers: Vec<Value>,
    unmeasured: Vec<Value>,
    not_visible: Vec<Value>,
}

/// The bound that `v` breaks, as `(key, bound)`.
fn broken(v: f64, b: Bounds) -> Option<(&'static str, f64)> {
    match b {
        Bounds { max: Some(max), .. } if v > max => Some(("max", max)),
        Bounds { min: Some(min), .. } if v < min => Some(("min", min)),
        _ => None,
    }
}

fn judge(limits: &Limits, results: &[(&str, Readings)]) -> Verdict {
    let mut out = Verdict::default();
    let mut used = vec![false; limits.waivers.len()];
    for l in &limits.limits {
        let mut hidden = Vec::new();
        let mut seen = false;
        for (view, readings) in results.iter().filter(|(v, _)| config::glob(&l.view, v)) {
            let v = match readings.get(&l.metric) {
                Some(Reading::Value(v)) => *v,
                Some(Reading::Missing(why)) => {
                    seen = true;
                    out.unmeasured.push(json!({ "view": view, "metric": l.metric, "reason": why }));
                    continue;
                }
                None => {
                    hidden.push(json!({ "view": view, "metric": l.metric, "reason": "neither picture shows it" }));
                    continue;
                }
            };
            seen = true;
            let Some((side, bound)) = broken(v, l.bounds) else { continue };
            // A waiver replaces only the side it names; the other side of the limit stays.
            let waiver = limits.waivers.iter().enumerate().find(|(_, w)| {
                let own = if side == "max" { w.limit.bounds.max } else { w.limit.bounds.min };
                own.is_some() && w.limit.metric == l.metric && config::glob(&w.limit.view, view)
            });
            let mut entry = json!({ "view": view, "metric": l.metric, "value": v, side: bound });
            if let Some((i, w)) = waiver {
                used[i] = true;
                let own = if side == "max" { w.limit.bounds.max } else { w.limit.bounds.min };
                entry["waiver"] = json!({ side: own, "reason": w.reason });
                if broken(v, w.limit.bounds).map_or(true, |(s, _)| s != side) {
                    out.waived.push(entry);
                    continue;
                }
            }
            entry["code"] = json!("compare_limit");
            entry["severity"] = json!("error");
            out.violations.push(entry);
        }
        // Nothing to compare in one view is fine (hair hides the face from behind). If no view at
        // all could be measured, the limit has checked nothing and must not pass.
        if seen { &mut out.not_visible } else { &mut out.unmeasured }.append(&mut hidden);
    }
    for (w, _) in limits.waivers.iter().zip(used).filter(|(_, used)| !used) {
        out.unused_waivers.push(json!({ "view": w.limit.view, "metric": w.limit.metric, "reason": w.reason }));
    }
    out
}

/// Reference and model laid over each other. Grey: same region. Blue: reference only.
/// Orange: model only. Magenta: both, but different regions.
fn overlay(r: &Canvas, m: &Canvas) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(r.labels.len() * 3);
    for (&a, &b) in r.labels.iter().zip(&m.labels) {
        rgb.extend(match (a, b) {
            (0, 0) => [255; 3],
            (_, 0) => [0, 114, 178],
            (0, _) => [230, 120, 0],
            _ if a != b => [204, 40, 160],
            _ => [[214u8, 176, 138, 100][(a as usize - 1) % 4]; 3],
        });
    }
    encode_png_rgb(r.size as u32, r.size as u32, &rgb)
}

/// Compare `model` with `reference` (both `.glb` bytes). `views` and `limits` are JSON texts.
/// `Err` is a usage or file error (exit code 1).
pub fn compare(
    model: &[u8],
    reference: &[u8],
    views: &str,
    limits: Option<&str>,
    overlays: bool,
) -> Result<Report, String> {
    let views = config::views(views)?;
    let limits = limits.map(|l| config::limits(l, &views)).transpose()?.unwrap_or_default();
    let reference = glb::read(reference).map_err(|e| format!("reference: {e}"))?;
    let model = glb::read(model).map_err(|e| format!("model: {e}"))?;
    let (ref_labels, ref_unmapped) = label_parts(&reference, &views, "reference")?;
    let (model_labels, model_unmapped) = label_parts(&model, &views, "model")?;
    for (i, (name, _)) in views.regions.iter().enumerate() {
        // A pattern that matches nothing in the reference is a typing error, not a result.
        if !ref_labels.contains(&(i as u8 + 1)) {
            return Err(format!("region '{name}' matches nothing in the reference"));
        }
    }

    let length = measure_length(&reference, &views)?;
    let (center, scale) = match views.frame {
        Some((c, h)) => (c, views.size as f64 / h),
        None => {
            let (lo, hi) = reference.bounds();
            let d = hi - lo;
            ((lo + hi) * 0.5, FILL * views.size as f64 / d.dot(d).sqrt())
        }
    };
    let pct = 100.0 / (length * scale);

    let mut shown = Map::new();
    let mut results = Vec::new();
    let mut images = Vec::new();
    let mut outside = Vec::new();
    let mut budget = Budget::new();
    for v in &views.views {
        let cam = Camera::new(v.yaw, v.pitch, v.roll, center, scale, views.size);
        let r = draw(&reference, &ref_labels, &cam, &mut budget).map_err(|e| format!("reference: {e}"))?;
        let m = draw(&model, &model_labels, &cam, &mut budget).map_err(|e| format!("model: {e}"))?;
        let mut got = compare_view(&r, &m, &views, pct, &mut budget)?;
        got.json["clipped"] = json!(r.clipped || m.clipped);
        // What lies outside the image is not measured, so leaving it must not pass. An explicit
        // frame may cut the figure on purpose, but then it cuts the reference on the same side.
        let left = match views.frame {
            None => m.clipped,
            Some(_) => r.borders().iter().zip(m.borders()).any(|(r, m)| m && !r),
        };
        if left {
            outside.push(json!({
                "code": "compare_clipped", "view": v.name, "severity": "error",
                "message": "the model leaves the image where the reference does not, so it is measured too small",
            }));
        }
        shown.insert(v.name.clone(), got.json);
        results.push((v.name.as_str(), got.readings));
        if overlays {
            images.push((v.name.clone(), overlay(&r, &m)));
        }
    }

    let mut verdict = judge(&limits, &results);
    verdict.violations.splice(0..0, outside);
    let ok = verdict.violations.is_empty() && verdict.unmeasured.is_empty();
    let exit_code = if ok { 0 } else { 2 };
    let json = json!({
        "ok": ok,
        "exit_code": exit_code,
        "size": views.size,
        "measure": round4(length),
        "views": shown,
        "violations": verdict.violations,
        "waived": verdict.waived,
        "unused_waivers": verdict.unused_waivers,
        "unmeasured": verdict.unmeasured,
        "not_visible": verdict.not_visible,
        "unmapped": { "reference": ref_unmapped, "model": model_unmapped },
    });
    Ok(Report { json, exit_code, overlays: images })
}

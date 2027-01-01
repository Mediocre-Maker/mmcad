//! Opt-in multi-view region compare for `.glb` models (`mmcad compare`).
//!
//! Both models are drawn as region-ID maps with the same orthographic cameras. A label picture can
//! take the place of the reference model. The frame (centre and scale) comes from the reference or
//! from the views file, never from the model under test. Numbers and overlay images are identical on native and WASM builds.
//!
//! See `README.md` of this crate for the file formats and the exact meaning of each metric.

mod config;
mod draw;
mod look;
mod glb;
mod metrics;
mod png;
mod raster;
mod sweep;

pub use draw::{render, render_to, view_names, view_pictures, RenderJob, Rendered, AUX};

use config::{Bounds, Limits, Measure, View, Views, FIGURE, OTHER};
use glb::Model;
use metrics::Window;
use mmcad_core::{math::Vec3, render::encode_png_rgb};
use raster::{Budget, Camera, Canvas, Label};
use serde_json::{json, Map, Value};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

/// What one run reads. Files are given as bytes, JSON as text.
#[derive(Clone, Copy, Default)]
pub struct Job<'a> {
    /// The `.glb` under test.
    pub model: &'a [u8],
    /// The reference `.glb`. Not needed if every view has a picture, or for a sweep alone.
    pub reference: Option<&'a [u8]>,
    /// PNG files under the names that `pictures` returns.
    pub pictures: &'a [(String, Vec<u8>)],
    pub views: &'a str,
    pub limits: Option<&'a str>,
    pub overlays: bool,
    /// Also return the model as label pictures, in the first colour of each region.
    pub labels: bool,
}

pub struct Report {
    /// The result object without anything that depends on the machine or the file paths.
    pub json: Value,
    /// 0 when everything passed, 2 when a limit failed or could not be measured.
    pub exit_code: i32,
    /// `(view name, PNG bytes)`, filled only when overlays were asked for.
    pub overlays: Vec<(String, Vec<u8>)>,
    /// The same for the label pictures of the model.
    pub labels: Vec<(String, Vec<u8>)>,
}

/// Part of the image that the bounding sphere of the reference fills.
const FILL: f64 = 0.9;

/// Drawing and counting, known before the first pixel is drawn. About 1 to 3 ns each.
const MAX_VISITS: u64 = 40_000_000_000;
const TOO_MUCH_DRAWING: &str = "the run needs more than 40 billion pixel visits; use fewer views or \
     sweep steps, a smaller 'size' or a simpler model";
/// Distances along boundaries. How many regions touch shows only in the finished pictures.
const MAX_BOUNDARY_VISITS: u64 = 40_000_000_000;
const TOO_MANY_BOUNDARIES: &str = "too many regions touch each other in too many views; use fewer \
     regions or views, or a smaller 'size'";

/// Value of a metric in one view. A metric without an entry is not visible in either picture.
enum Reading {
    Value(f64),
    /// One side has it and the other does not, so there is no distance to give.
    Missing(&'static str),
}

const ONLY_MODEL: &str = "only the model shows it";
const ONLY_REFERENCE: &str = "only the reference shows it";

/// Each reading with the number of pixels that the region or boundary has on its larger side.
type Readings = BTreeMap<String, (Reading, usize)>;

fn round4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

/// Label of each part: 1.. for regions, `regions.len() + 1` for everything else.
/// The material name decides first, then the mesh name, then the node name.
fn label_parts(
    model: &Model,
    views: &Views,
    who: &str,
    budget: &mut Budget,
) -> Result<(Vec<Label>, BTreeSet<String>), String> {
    let names = |p: &glb::Part| p.material.len() + p.mesh.len() + p.node.len();
    budget.spend(glob_visits(model, names, views.regions.iter().flat_map(|r| &r.1)))?;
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
        labels.push(label.unwrap_or(views.regions.len()) as Label + 1);
    }
    Ok((labels, unmapped))
}

/// What it takes to try every pattern on the names of every part, whose joint length `names` gives.
/// A pattern with many `*` looks at every letter of a name for every letter of its own.
fn glob_visits<'a>(model: &Model, names: impl Fn(&glb::Part) -> usize, patterns: impl Iterator<Item = &'a String>) -> u64 {
    let letters: u64 = model.parts.iter().map(|p| names(p) as u64 + 50).sum();
    letters.saturating_mul(patterns.map(|g| g.len() as u64 + 1).sum())
}

/// The names in the views file that a model does not have.
#[derive(Default)]
struct Unknown {
    morphs: BTreeSet<String>,
    parts: BTreeSet<String>,
}

impl Unknown {
    fn all(mut self) -> BTreeSet<String> {
        self.morphs.append(&mut self.parts);
        self.morphs
    }
}

/// For each entry of `hidden` the parts it is about. The names are matched only once per run.
struct Hides(Vec<Vec<bool>>);

impl Hides {
    fn new(model: &Model, views: &Views, budget: &mut Budget) -> Result<(Self, Unknown), String> {
        let patterns = views.hidden.iter().flat_map(|h| &h.parts);
        budget.spend(glob_visits(model, |p| p.mesh.len() + p.node.len(), patterns))?;
        let mut unknown = Unknown::default();
        let entry = |h: &config::Hidden| {
            let mut found = vec![false; model.parts.len()];
            for g in &h.parts {
                let mut any = false;
                for (p, found) in model.parts.iter().zip(&mut found) {
                    let hit = config::glob(g, &p.node) || config::glob(g, &p.mesh);
                    (*found, any) = (*found | hit, any | hit);
                }
                if !any {
                    unknown.parts.insert(g.clone());
                }
            }
            found
        };
        let hides = Self(views.hidden.iter().map(entry).collect());
        let known: BTreeSet<&str> = model.parts.iter().flat_map(|p| &p.morphs).map(|m| &*m.name).collect();
        let own = views.views.iter().flat_map(|v| &v.morphs).map(|(name, _)| name);
        let named = views.morphs.iter().map(|(name, _)| name).chain(own);
        unknown.morphs = named.filter(|n| !known.contains(n.as_str())).cloned().collect();
        Ok((hides, unknown))
    }

    /// Whether each part is hidden at this yaw.
    fn at(&self, model: &Model, views: &Views, yaw: f64) -> Vec<bool> {
        let mut out = vec![false; model.parts.len()];
        for (_, parts) in views.hidden.iter().zip(&self.0).filter(|(h, _)| h.at(yaw)) {
            out.iter_mut().zip(parts).for_each(|(o, p)| *o |= p);
        }
        out
    }
}

type Weights<'a> = BTreeMap<&'a str, f64>;

/// The morph weights at this yaw. `own` goes before the tables.
fn weights<'a>(views: &'a Views, yaw: f64, own: &'a [(String, f64)]) -> Weights<'a> {
    let table = views.morphs.iter().map(|(name, curve)| (name.as_str(), curve.at(yaw)));
    table.chain(own.iter().map(|(name, w)| (name.as_str(), *w))).collect()
}

/// One part as it is drawn at a yaw.
struct Fragment<'a> {
    verts: Cow<'a, [Vec3]>,
    tris: &'a [[u32; 3]],
    label: Label,
}

/// The parts that are not hidden, with these morph weights.
fn pose<'a>(model: &'a Model, labels: &[Label], hidden: &[bool], weights: &Weights) -> Vec<Fragment<'a>> {
    let parts = model.parts.iter().zip(labels).zip(hidden).filter(|(_, hidden)| !**hidden);
    let fragment = |((p, &label), _): ((&'a glb::Part, &Label), &bool)| {
        Fragment { verts: p.posed(|name| weights.get(name).copied()), tris: &p.tris, label }
    };
    parts.map(fragment).collect()
}

/// A morph or part that no file has is a typing error, not a result.
fn check_names(model: &Unknown, reference: Option<&Unknown>) -> Result<(), String> {
    let nowhere = |own: &BTreeSet<String>, other: Option<&BTreeSet<String>>| {
        own.iter().find(|n| other.map_or(true, |o| o.contains(*n))).cloned()
    };
    if let Some(name) = nowhere(&model.morphs, reference.map(|r| &r.morphs)) {
        return Err(format!("no file has a morph target named '{name}'"));
    }
    match nowhere(&model.parts, reference.map(|r| &r.parts)) {
        Some(g) => Err(format!("'hidden': '{g}' matches no node or mesh name")),
        None => Ok(()),
    }
}

/// Centre and pixels per unit for a square image of `size` pixels.
fn fit(model: &Model, views: &Views, size: usize) -> (Vec3, f64) {
    match views.frame {
        Some((c, h)) => (c, size as f64 / h),
        None => {
            let (lo, hi) = model.bounds();
            let d = hi - lo;
            ((lo + hi) * 0.5, FILL * size as f64 / d.dot(d).sqrt())
        }
    }
}

/// What `pose` takes, in pixel visits: the vertices, the morphs, and the entries of `hidden`.
fn pose_visits(model: &Model, views: &Views) -> u64 {
    let moved = |p: &glb::Part| p.verts.len() + p.morphs.iter().map(glb::Morph::len).sum::<usize>();
    (model.parts.iter().map(moved).sum::<usize>() + model.parts.len() * (views.hidden.len() + 1)) as u64
}

fn visits(fragments: &[Fragment], cam: &Camera) -> Result<u64, String> {
    fragments.iter().map(|f| cam.visits(&f.verts, f.tris)).sum()
}

fn draw(fragments: &[Fragment], cam: &Camera) -> Result<Canvas, String> {
    let mut canvas = Canvas::new(cam.size);
    for f in fragments {
        canvas.draw(cam, &f.verts, f.tris, f.label)?;
    }
    Ok(canvas)
}

/// The label image that a picture shows.
fn picture(bytes: &[u8], views: &Views) -> Result<Canvas, String> {
    let png = png::read(bytes)?;
    let n = views.size;
    if (png.width, png.height) != (n, n) {
        return Err(format!("the picture has {}x{} pixels, but 'size' is {n}", png.width, png.height));
    }
    let label = |&(colour, at): &(png::Colour, usize)| {
        let known = views.colours.iter().find(|(c, _)| *c == colour);
        known.map(|(_, l)| *l).ok_or_else(|| {
            let [r, g, b] = colour.unwrap_or_default();
            format!(
                "colour '#{r:02x}{g:02x}{b:02x}' at [{}, {}] is not in 'colors' (a label picture needs flat colours \
                 without smoothed edges)",
                at % n,
                at / n
            )
        })
    };
    let labels = png.colours.iter().map(label).collect::<Result<Vec<_>, _>>()?;
    Ok(Canvas::from_labels(n, png.pixels.iter().map(|&i| labels[i as usize]).collect()))
}

fn measure_length(reference: Option<&Model>, views: &Views) -> Result<f64, String> {
    let model = || reference.ok_or("without a reference .glb, 'measure' must be a length in the unit of the model");
    let length = match &views.measure {
        Measure::Length(n) => *n,
        Measure::Height => {
            let (lo, hi) = model()?.bounds();
            hi.z - lo.z
        }
        Measure::Between(from, to) => {
            let reference = model()?;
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

/// All metrics of one view. `pct` turns pixels into percent of the measure. A `window` cuts the
/// figure on purpose.
fn compare_view(
    r: &Canvas,
    m: &Canvas,
    views: &Views,
    pct: f64,
    window: Option<&Window>,
    budget: &mut Budget,
) -> Result<Compared, String> {
    let n = r.size;
    let px = |i: usize| json!([i % n, i / n]);
    let mut readings = Readings::new();
    let mut names: Vec<&str> = views.regions.iter().map(|(name, _)| name.as_str()).collect();
    names.push(OTHER);

    let (mut iou, mut area, mut extent) = (Map::new(), Map::new(), Map::new());
    let overlaps = metrics::overlaps(&r.labels, &m.labels, names.len() + 1);
    let ends = [r, m].map(|c| metrics::extents(&c.labels, n, names.len() + 1));
    for (label, name) in std::iter::once(&FIGURE).chain(&names).enumerate() {
        let metrics::Overlap { both, r: nr, m: nm } = overlaps[label];
        let union = nr + nm - both;
        if union == 0 {
            continue;
        }
        let v = both as f64 / union as f64;
        let v = round4(v * 100.0);
        iou.insert(name.to_string(), json!(v));
        let ratio = (nr > 0).then(|| round4(nm as f64 / nr as f64 * 100.0));
        area.insert(name.to_string(), json!(ratio));
        // The report shows 0, but a region that one side lacks has not been measured: "at most
        // 105 % of the reference" must not pass because the region is gone.
        let reading = |v: Option<f64>| match (nr, nm, v) {
            (0, _, _) => Reading::Missing(ONLY_MODEL),
            (_, 0, _) | (_, _, None) => Reading::Missing(ONLY_REFERENCE),
            (_, _, Some(v)) => Reading::Value(v),
        };
        let size = nr.max(nm);
        readings.insert(format!("iou:{name}"), (reading(Some(v)), size));
        readings.insert(format!("area:{name}"), (reading(ratio), size));

        if label == 0 {
            continue; // the outline says more about the whole figure
        }
        let (a, b) = (ends[0][label], ends[1][label]);
        let mut moved = Map::new();
        for (i, side) in ["left", "right", "top", "bottom"].into_iter().enumerate() {
            let shift = a.zip(b).map(|(a, b)| round4((b[i] as f64 - a[i] as f64) * pct));
            moved.insert(side.into(), json!(shift));
            readings.insert(format!("{side}:{name}"), (reading(shift.map(f64::abs)), size));
        }
        extent.insert(name.to_string(), moved.into());
    }

    // Shared by the outer contour and every inner boundary.
    let mut distance = |a: &metrics::Contour, b: &metrics::Contour, mean_key: String, max_key: String| {
        let why = if a.is_empty() { ONLY_MODEL } else { ONLY_REFERENCE };
        // Two distance transforms of two passes each.
        let [x0, y0, x1, y1] = metrics::span(a, b, n);
        budget.spend(4 * (x1.saturating_sub(x0) * y1.saturating_sub(y0)) as u64)?;
        let size = a.len().max(b.len());
        let g = metrics::gap(a, b, n).map(|g| (round4(g.mean * pct), round4(g.max * pct), g.at));
        let reading = |v: Option<f64>| v.map_or(Reading::Missing(why), Reading::Value);
        readings.insert(mean_key, (reading(g.map(|g| g.0)), size));
        readings.insert(max_key, (reading(g.map(|g| g.1)), size));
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
    let reading = value.map_or(Reading::Missing("no band is filled by both figures"), Reading::Value);
    readings.insert("width_max".into(), (reading, usize::MAX));

    let json = json!({
        "iou": iou,
        "area": area,
        "moved": extent,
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
                Some((_, size)) if *size < l.min_px => {
                    let reason = format!("fewer than {} pixels in both pictures", l.min_px);
                    hidden.push(json!({ "view": view, "metric": l.metric, "reason": reason }));
                    continue;
                }
                Some((Reading::Value(v), _)) => *v,
                Some((Reading::Missing(why), _)) => {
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

/// The model as a picture that can serve as `ref`.
fn label_picture(m: &Canvas, views: &Views) -> Result<Vec<u8>, String> {
    let names = std::iter::once("empty").chain(views.regions.iter().map(|(n, _)| n.as_str())).chain([OTHER]);
    let colours = names.enumerate().map(|(label, name)| {
        let first = views.colours.iter().find_map(|(c, l)| c.filter(|_| *l as usize == label));
        first.ok_or(name)
    });
    let colours: Vec<_> = colours.collect();
    let mut rgb = Vec::with_capacity(m.labels.len() * 3);
    for &l in &m.labels {
        let colour = colours[l as usize];
        rgb.extend(colour.map_err(|name| format!("label pictures need a colour for '{name}' in 'colors'"))?);
    }
    Ok(encode_png_rgb(m.size as u32, m.size as u32, &rgb))
}

/// Camera of a view, and the window in which the figure may be cut (none if it has to fit).
fn camera(v: &View, views: &Views, reference: Option<&Model>) -> (Camera, Option<Window>) {
    let n = views.size;
    let (center, scale) = match (&v.camera, reference) {
        (Some(c), _) => (c.origin, c.scale),
        (None, Some(reference)) => fit(reference, views, n),
        // Checked by the parser: without a reference model there is a frame.
        (None, None) => views.frame.map_or((Vec3::new(0.0, 0.0, 0.0), 1.0), |(c, h)| (c, n as f64 / h)),
    };
    let mut cam = Camera::new(v.yaw, v.pitch, v.roll, center, scale, n);
    if let Some(at) = v.camera.as_ref().and_then(|c| c.at) {
        cam.at = at;
    }
    let cut = v.camera.is_some() || views.frame.is_some();
    (cam, v.clip.or(cut.then_some([0, 0, n, n])))
}

/// Names of the pictures that the views file asks for, in order and without repeats.
pub fn pictures(views: &str) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for name in config::views(views)?.views.into_iter().filter_map(|v| v.picture) {
        if !out.contains(&name) {
            out.push(name);
        }
    }
    Ok(out)
}

/// Compare a model with its reference. `Err` is a usage or file error (exit code 1).
pub fn compare(job: &Job) -> Result<Report, String> {
    let views = config::views(job.views)?;
    let limits = job.limits.map(|l| config::limits(l, &views)).transpose()?.unwrap_or_default();
    let reference = job.reference.map(|b| glb::read(b).map_err(|e| format!("reference: {e}"))).transpose()?;
    let reference = reference.as_ref();
    let model = glb::read(job.model).map_err(|e| format!("model: {e}"))?;
    let mut budget = Budget::new(MAX_VISITS, TOO_MUCH_DRAWING);
    let of_reference = reference.map(|r| label_parts(r, &views, "reference", &mut budget)).transpose()?;
    let (ref_labels, ref_unmapped) = of_reference.unwrap_or_default();
    let (model_labels, model_unmapped) = label_parts(&model, &views, "model", &mut budget)?;
    let (model_hides, model_unknown) = Hides::new(&model, &views, &mut budget)?;
    let of_reference = reference.map(|r| Hides::new(r, &views, &mut budget)).transpose()?;
    let (ref_hides, ref_unknown) = of_reference.unzip();
    check_names(&model_unknown, ref_unknown.as_ref())?;
    for (i, (name, _)) in views.regions.iter().enumerate() {
        // A pattern that matches nothing in the reference is a typing error, not a result.
        let label = i as Label + 1;
        if reference.is_some() && !ref_labels.contains(&label) {
            return Err(format!("region '{name}' matches nothing in the reference"));
        }
        if views.views.iter().any(|v| v.picture.is_some()) && !views.colours.iter().any(|(_, l)| *l == label) {
            return Err(format!("region '{name}' has no colour in 'colors'"));
        }
    }
    if let Some(v) = views.views.iter().find(|v| v.picture.is_none() && reference.is_none()) {
        return Err(format!("view '{}' has no picture ('ref'), so a reference .glb is needed", v.name));
    }

    let length = match views.views.is_empty() {
        true => None,
        false => Some(measure_length(reference, &views)?),
    };
    // Placing the models, and passes over the finished images for counts, contours and widths.
    let mut passes = (views.size * views.size * 16) as u64;
    passes += [&model].into_iter().chain(reference).map(|m| pose_visits(m, &views)).sum::<u64>();
    let posed = |model, labels, hides: &Hides, v: &View| {
        pose(model, labels, &hides.at(model, &views, v.yaw), &weights(&views, v.yaw, &v.morphs))
    };
    let on_reference = |v: &View| reference.zip(ref_hides.as_ref()).map(|(r, hides)| posed(r, &ref_labels, hides, v));
    let on_model = |v: &View| posed(&model, &model_labels, &model_hides, v);
    budget.spend(passes.saturating_mul(views.views.len() as u64))?;
    for v in &views.views {
        let (cam, _) = camera(v, &views, reference);
        budget.spend(visits(&on_model(v), &cam).map_err(|e| format!("model: {e}"))?)?;
        if let (None, Some(parts)) = (&v.picture, on_reference(v)) {
            budget.spend(visits(&parts, &cam).map_err(|e| format!("reference: {e}"))?)?;
        }
    }
    let swept = views.sweep.as_ref().map(|s| sweep::run(&model, &model_hides, &views, s, &mut budget)).transpose()?;

    let mut shown = Map::new();
    let mut results = Vec::new();
    let (mut images, mut labels) = (Vec::new(), Vec::new());
    let mut failed = Vec::new();
    let mut boundaries = Budget::new(MAX_BOUNDARY_VISITS, TOO_MANY_BOUNDARIES);
    for v in &views.views {
        let (cam, window) = camera(v, &views, reference);
        let mut m = draw(&on_model(v), &cam).map_err(|e| format!("model: {e}"))?;
        let mut r = match &v.picture {
            Some(name) => {
                let file = job.pictures.iter().find(|(n, _)| n == name);
                let (_, bytes) = file.ok_or_else(|| format!("picture '{name}' was not given"))?;
                picture(bytes, &views).map_err(|e| format!("picture '{name}': {e}"))?
            }
            None => draw(&on_reference(v).unwrap_or_default(), &cam).map_err(|e| format!("reference: {e}"))?,
        };
        if job.labels {
            labels.push((v.name.clone(), label_picture(&m, &views)?));
        }
        if let Some(clip) = &v.clip {
            for (i, (a, b)) in r.labels.iter_mut().zip(&mut m.labels).enumerate() {
                if !metrics::within(clip, i, views.size) {
                    (*a, *b) = (0, 0);
                }
            }
        }
        let pct = 100.0 / (length.unwrap_or(1.0) * cam.scale);
        let mut got = compare_view(&r, &m, &views, pct, window.as_ref(), &mut boundaries)?;
        got.json["clipped"] = json!(r.clipped || m.clipped);
        // What lies outside the image is not measured, so leaving it must not pass. An explicit
        // frame may cut the figure on purpose, but then it cuts the reference on the same side.
        // Nothing outside of the clip window is looked at.
        let left = match &window {
            None => m.clipped,
            Some(window) => m.crossed(*window).iter().zip(r.crossed(*window)).any(|(m, r)| *m && !r),
        };
        if left {
            failed.push(json!({
                "code": "compare_clipped", "view": v.name, "severity": "error",
                "message": "the model leaves the image where the reference does not, so it is measured too small",
            }));
        }
        shown.insert(v.name.clone(), got.json);
        results.push((v.name.as_str(), got.readings));
        if job.overlays {
            images.push((v.name.clone(), overlay(&r, &m)));
        }
    }
    if let Some(swept) = &swept {
        if let (Some([yaw, _]), None) = (swept.clipped.first(), views.frame) {
            failed.push(json!({
                "code": "compare_clipped", "sweep": yaw, "severity": "error",
                "message": "the model leaves the image during the sweep, so jumps there are not seen; set a 'frame'",
            }));
        }
        let found = swept.jumps.len();
        if let Some(max) = limits.max_jumps.filter(|max| found > *max) {
            failed.push(json!({ "code": "compare_jumps", "severity": "error", "value": found, "max": max }));
        }
    }

    let mut verdict = judge(&limits, &results);
    verdict.violations.splice(0..0, failed);
    let ok = verdict.violations.is_empty() && verdict.unmeasured.is_empty();
    let exit_code = if ok { 0 } else { 2 };
    let mut json = json!({
        "ok": ok,
        "exit_code": exit_code,
        "size": views.size,
        "measure": length.map(round4),
        "views": shown,
        "violations": verdict.violations,
        "waived": verdict.waived,
        "unused_waivers": verdict.unused_waivers,
        "unmeasured": verdict.unmeasured,
        "not_visible": verdict.not_visible,
        "unmapped": { "reference": ref_unmapped, "model": model_unmapped },
        "not_found": { "reference": ref_unknown.map(Unknown::all).unwrap_or_default(), "model": model_unknown.all() },
    });
    if let (Some(s), Some(swept)) = (&views.sweep, swept) {
        let to = round4(s.from + s.step * s.steps as f64);
        json["sweep"] = json!({
            "from": s.from, "to": to, "step": s.step, "size": s.size,
            "jumps": swept.jumps, "clipped": swept.clipped, "unseen": swept.unseen,
        });
    }
    Ok(Report { json, exit_code, overlays: images, labels })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_are_paid_for_before_they_are_measured() {
        let views = json!({ "size": 16, "regions": { "a": ["a"], "b": ["b"] }, "views": [{ "name": "v" }] });
        let views = config::views(&views.to_string()).unwrap();
        let halves = Canvas::from_labels(16, (0..256).map(|i| if i % 16 < 8 { 1 } else { 2 }).collect());
        // Four passes over the whole image for the outline and over one column for the seam.
        let need = 4 * (16 * 16 + 16);
        let run = |visits: u64| compare_view(&halves, &halves, &views, 1.0, None, &mut Budget::new(visits, "too much"));
        assert!(run(need).is_ok());
        assert_eq!(run(need - 1).err().unwrap(), "too much");
    }
}

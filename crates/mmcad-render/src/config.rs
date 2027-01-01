//! `views.json` and `limits.json`. Unknown keys are errors: a misspelt key must never be ignored.

use crate::metrics::Window;
use crate::png::Colour;
use crate::raster::Label;
use mmcad_core::math::Vec3;
use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

pub const OTHER: &str = "other";
pub const FIGURE: &str = "figure";
const EMPTY: &str = "empty";
const MAX_VIEWS: usize = 512;
const MAX_STEPS: f64 = 3600.0;
const MAX_HIDDEN: usize = 1024;

pub enum Measure {
    Height,
    /// Distance between two named nodes of the reference.
    Between(String, String),
    /// Given in the length unit of the files.
    Length(f64),
}

/// Where a view puts the model, for pictures that come with their own camera.
pub struct Placement {
    /// Pixels per length unit.
    pub scale: f64,
    /// Point of the model that is seen at the pixel position `at`.
    pub origin: Vec3,
    pub at: Option<(f64, f64)>,
}

pub struct View {
    pub name: String,
    pub yaw: f64,
    pub pitch: f64,
    pub roll: f64,
    /// Name of the label picture that takes the place of the reference model.
    pub picture: Option<String>,
    pub camera: Option<Placement>,
    /// Only this part of the image is compared.
    pub clip: Option<Window>,
    /// Morph weights of this view only.
    pub morphs: Vec<(String, f64)>,
}

/// A value for every yaw: linear between the points, and closed over the full circle.
pub struct Curve(Vec<(f64, f64)>);

impl Curve {
    pub fn at(&self, yaw: f64) -> f64 {
        let points = &self.0;
        let y = yaw.rem_euclid(360.0);
        // Of two points at the same yaw the second one holds from there on.
        let next = points.partition_point(|p| p.0 <= y);
        let (last, first) = (points[points.len() - 1], points[0]);
        let a = if next > 0 { points[next - 1] } else { (last.0 - 360.0, last.1) };
        let b = points.get(next).copied().unwrap_or((first.0 + 360.0, first.1));
        if a.0 == y || b.0 <= a.0 { a.1 } else { a.1 + (b.1 - a.1) * ((y - a.0) / (b.0 - a.0)) }
    }
}

/// Parts that are not drawn from `from` up to, but not including, `to`.
pub struct Hidden {
    pub parts: Vec<String>,
    from: f64,
    to: f64,
}

impl Hidden {
    pub fn at(&self, yaw: f64) -> bool {
        // The range may run through 0.
        (yaw - self.from).rem_euclid(360.0) < self.to - self.from
    }
}

/// Look for sudden changes of the model while it turns.
pub struct Sweep {
    pub from: f64,
    pub step: f64,
    pub steps: usize,
    pub pitch: f64,
    pub size: usize,
    /// Smallest change that counts, in percent of a cell.
    pub min: f64,
    /// Smallest change that counts when parts switch on or off, in pixels.
    pub min_px: usize,
}

pub struct Views {
    pub size: usize,
    pub measure: Measure,
    /// Height of a `width_max` band in percent of the measure.
    pub band: f64,
    /// Centre and visible height; taken from the reference when absent.
    pub frame: Option<(Vec3, f64)>,
    /// Region name and its name patterns, sorted by region name.
    pub regions: Vec<(String, Vec<String>)>,
    /// Label of each colour in the reference pictures.
    pub colours: Vec<(Colour, Label)>,
    pub morphs: Vec<(String, Curve)>,
    pub hidden: Vec<Hidden>,
    pub views: Vec<View>,
    pub sweep: Option<Sweep>,
}

#[derive(Clone, Copy, Default)]
pub struct Bounds {
    pub min: Option<f64>,
    pub max: Option<f64>,
}

pub struct Limit {
    pub view: String,
    pub metric: String,
    pub bounds: Bounds,
    /// A region that covers fewer pixels than this on both sides counts as not visible.
    pub min_px: usize,
}

pub struct Waiver {
    pub limit: Limit,
    pub reason: String,
}

#[derive(Default)]
pub struct Limits {
    pub limits: Vec<Limit>,
    pub waivers: Vec<Waiver>,
    pub max_jumps: Option<usize>,
}

/// `*` matches any run of characters and `?` exactly one.
pub fn glob(pattern: &str, text: &str) -> bool {
    let (p, t): (Vec<char>, Vec<char>) = (pattern.chars().collect(), text.chars().collect());
    let (mut i, mut j, mut star) = (0, 0, None);
    while j < t.len() {
        if i < p.len() && p[i] == '*' {
            star = Some((i, j));
            i += 1;
        } else if i < p.len() && (p[i] == '?' || p[i] == t[j]) {
            i += 1;
            j += 1;
        } else if let Some((si, sj)) = star {
            star = Some((si, sj + 1));
            i = si + 1;
            j = sj + 1;
        } else {
            return false;
        }
    }
    p[i..].iter().all(|&c| c == '*')
}

pub(crate) type Obj = Map<String, Value>;

pub(crate) fn object<'a>(v: &'a Value, at: &str, keys: &[&str]) -> Result<&'a Obj, String> {
    let o = v.as_object().ok_or_else(|| format!("{at} must be an object"))?;
    match o.keys().find(|k| !keys.contains(&k.as_str())) {
        Some(k) => Err(format!("{at} has unknown key '{k}' (expected one of: {})", keys.join(", "))),
        None => Ok(o),
    }
}

pub(crate) fn array<'a>(o: &'a Obj, key: &str, at: &str) -> Result<&'a [Value], String> {
    match o.get(key) {
        None => Ok(&[]),
        Some(v) => v.as_array().map(Vec::as_slice).ok_or_else(|| format!("{at}: '{key}' must be an array")),
    }
}

pub(crate) fn number(o: &Obj, key: &str, at: &str) -> Result<Option<f64>, String> {
    o.get(key).map(|v| v.as_f64().ok_or_else(|| format!("{at}: '{key}' must be a number"))).transpose()
}

pub(crate) fn whole(o: &Obj, key: &str, at: &str) -> Result<Option<usize>, String> {
    let n = |v: &Value| v.as_u64().and_then(|n| usize::try_from(n).ok());
    o.get(key).map(|v| n(v).ok_or_else(|| format!("{at}: '{key}' must be a non-negative integer"))).transpose()
}

/// An array of exactly `N` finite numbers.
pub(crate) fn numbers<const N: usize>(v: &Value) -> Option<[f64; N]> {
    let list = v.as_array().filter(|a| a.len() == N)?;
    let mut out = [0.0; N];
    for (o, x) in out.iter_mut().zip(list) {
        *o = x.as_f64()?;
    }
    Some(out)
}

/// A non-empty array of strings.
pub(crate) fn patterns(v: Option<&Value>) -> Option<Vec<String>> {
    let list = v?.as_array().filter(|a| !a.is_empty())?;
    list.iter().map(|x| x.as_str().map(str::to_string)).collect()
}

pub(crate) fn image_size(o: &Obj, default: usize, at: &str) -> Result<usize, String> {
    let n = whole(o, "size", at)?.unwrap_or(default);
    if (16..=4096).contains(&n) { Ok(n) } else { Err(format!("{at}: 'size' must be an integer from 16 to 4096")) }
}

pub(crate) fn text(o: &Obj, key: &str, at: &str) -> Result<String, String> {
    match o.get(key).and_then(Value::as_str).map(str::trim) {
        Some(s) if !s.is_empty() => Ok(s.to_string()),
        _ => Err(format!("{at} needs a non-empty string '{key}'")),
    }
}

/// JSON value in which every object key occurs once. `serde_json` alone keeps the last of two equal
/// keys, which would drop a limit without a word.
struct Unique(Value);

impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(UniqueVisitor).map(Unique)
    }
}

struct UniqueVisitor;

impl<'de> Visitor<'de> for UniqueVisitor {
    type Value = Value;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut out = Vec::new();
        while let Some(Unique(v)) = seq.next_element()? {
            out.push(v);
        }
        Ok(out.into())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut out = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if out.contains_key(&key) {
                return Err(A::Error::custom(format!("key '{key}' is given twice")));
            }
            let Unique(v) = map.next_value()?;
            out.insert(key, v);
        }
        Ok(out.into())
    }
}

fn parse(src: &str, file: &str) -> Result<Value, String> {
    serde_json::from_str(src).map(|Unique(v)| v).map_err(|e| format!("{file}: {e}"))
}

pub fn views(src: &str) -> Result<Views, String> {
    let file = "views file";
    let root = parse(src, file)?;
    let o = object(&root, file, &["size", "measure", "band", "frame", "regions", "colors", "morphs", "hidden", "views", "sweep"])?;

    let size = image_size(o, 1024, file)?;
    let measure = match o.get("measure") {
        None => Measure::Height,
        Some(Value::String(s)) if s == "height" => Measure::Height,
        Some(v @ Value::Object(_)) => {
            let at = "views file 'measure'";
            let m = object(v, at, &["from", "to"])?;
            Measure::Between(text(m, "from", at)?, text(m, "to", at)?)
        }
        Some(v) => match v.as_f64().filter(|n| *n > 0.0) {
            Some(n) => Measure::Length(n),
            None => return Err(format!("{file}: 'measure' must be \"height\", {{\"from\": node, \"to\": node}} or a positive length")),
        },
    };
    let band = number(o, "band", file)?.unwrap_or(2.0);
    if !(band > 0.0 && band <= 100.0) {
        return Err(format!("{file}: 'band' must be above 0 and at most 100 (percent)"));
    }
    let frame = match o.get("frame") {
        None => None,
        Some(v) => {
            let at = "views file 'frame'";
            let f = object(v, at, &["center", "height"])?;
            let h = number(f, "height", at)?.filter(|h| *h > 0.0);
            match (f.get("center").and_then(numbers), h) {
                (Some([x, y, z]), Some(h)) => Some((Vec3::new(x, y, z), h)),
                _ => return Err(format!("{at} needs 'center' [x, y, z] and a positive 'height'")),
            }
        }
    };

    let mut regions = BTreeMap::new();
    if let Some(v) = o.get("regions") {
        let r = v.as_object().ok_or_else(|| format!("{file}: 'regions' must be an object"))?;
        for (name, globs) in r {
            if name.is_empty() || name.contains(['|', ':']) || [OTHER, FIGURE, EMPTY].contains(&name.as_str()) {
                return Err(format!(
                    "{file}: region name '{name}' is not allowed (empty, reserved '{FIGURE}' / '{OTHER}' / '{EMPTY}', or has '|' or ':')"
                ));
            }
            let list = patterns(Some(globs));
            let list = list.ok_or_else(|| format!("{file}: region '{name}' needs a non-empty array of name patterns"))?;
            regions.insert(name.clone(), list);
        }
    }
    if regions.len() > 64 {
        return Err(format!("{file}: at most 64 regions are supported"));
    }
    let regions: Vec<(String, Vec<String>)> = regions.into_iter().collect();
    let colours = o.get("colors").map_or(Ok(Vec::new()), |v| colours(v, &regions))?;

    let mut morphs = Vec::new();
    for (i, v) in array(o, "morphs", file)?.iter().enumerate() {
        let at = format!("morphs[{i}]");
        let m = object(v, &at, &["name", "at"])?;
        let points: Option<Vec<(f64, f64)>> =
            array(m, "at", &at)?.iter().map(|p| numbers(p).map(|[yaw, weight]| (yaw, weight))).collect();
        let rising = |p: &Vec<(f64, f64)>| p.windows(2).all(|w| w[0].0 <= w[1].0);
        let inside = |p: &Vec<(f64, f64)>| !p.is_empty() && p.iter().all(|p| (0.0..=360.0).contains(&p.0));
        let points = points.filter(|p| inside(p) && rising(p));
        let points = points.ok_or_else(|| format!("{at}: 'at' must be a list of [yaw, weight] with rising yaw from 0 to 360"))?;
        let name = text(m, "name", &at)?;
        if morphs.iter().any(|(n, _)| *n == name) {
            return Err(format!("{at}: morph '{name}' has two tables"));
        }
        morphs.push((name, Curve(points)));
    }
    let mut hidden = Vec::new();
    if array(o, "hidden", file)?.len() > MAX_HIDDEN {
        return Err(format!("{file}: at most {MAX_HIDDEN} entries in 'hidden' are supported"));
    }
    for (i, v) in array(o, "hidden", file)?.iter().enumerate() {
        let at = format!("hidden[{i}]");
        let h = object(v, &at, &["parts", "from", "to"])?;
        let parts = patterns(h.get("parts")).ok_or_else(|| format!("{at} needs a non-empty array of name patterns 'parts'"))?;
        let (from, to) = (number(h, "from", &at)?.unwrap_or(0.0), number(h, "to", &at)?.unwrap_or(360.0));
        if !(from < to && to - from <= 360.0) {
            return Err(format!("{at}: 'to' must be larger than 'from', by at most 360"));
        }
        hidden.push(Hidden { parts, from, to });
    }
    let sweep = match o.get("sweep") {
        None => None,
        Some(v) => {
            let at = "views file 'sweep'";
            let s = object(v, at, &["from", "to", "step", "pitch", "size", "min", "min_px"])?;
            let get = |key: &str, default: f64| number(s, key, at).map(|n| n.unwrap_or(default));
            let (from, to, step) = (get("from", 0.0)?, get("to", 360.0)?, get("step", 1.0)?);
            // Turning by one degree moves an edge of a model that fills the image by up to a quarter
            // of a cell. A thin face seen edge-on can do so in a single step.
            let min = get("min", (25.0 * step).clamp(10.0, 60.0))?;
            let steps = ((to - from) / step).round();
            if !(step > 0.0 && steps >= 4.0 && steps <= MAX_STEPS && (from + steps * step - to).abs() < 1e-6) {
                return Err(format!("{at}: 'from' to 'to' must be 4 to {MAX_STEPS} whole steps of 'step' degrees"));
            }
            if !(min > 0.0 && min <= 100.0) {
                return Err(format!("{at}: 'min' must be above 0 and at most 100 (percent of a cell)"));
            }
            let size = image_size(s, 512, at)?;
            let min_px = whole(s, "min_px", at)?.unwrap_or(size / 16);
            if min_px == 0 {
                return Err(format!("{at}: 'min_px' must be at least 1"));
            }
            Some(Sweep { from, step, steps: steps as usize, pitch: get("pitch", 0.0)?, size, min, min_px })
        }
    };

    let list = array(o, "views", file)?;
    if list.len() > MAX_VIEWS {
        return Err(format!("{file}: at most {MAX_VIEWS} views are supported"));
    }
    let mut views: Vec<View> = Vec::new();
    for (i, v) in list.iter().enumerate() {
        let at = format!("views[{i}]");
        let e = object(v, &at, &["name", "yaw", "pitch", "roll", "ref", "camera", "clip", "morphs"])?;
        let name = text(e, "name", &at)?;
        let picture = e.get("ref").map(|_| text(e, "ref", &at)).transpose()?;
        let camera = e.get("camera").map(|v| placement(v, &at)).transpose()?;
        if picture.is_some() && (camera.is_none() && frame.is_none() || colours.is_empty()) {
            return Err(format!("{at}: a picture as 'ref' needs 'colors' and a 'camera' (or a 'frame' for all views)"));
        }
        let clip = match e.get("clip") {
            None => None,
            Some(v) => {
                let whole = |x: f64| (x.fract() == 0.0 && (0.0..=size as f64).contains(&x)).then_some(x as usize);
                let w = numbers(v).and_then(|[l, t, r, b]| Some([whole(l)?, whole(t)?, whole(r)?, whole(b)?]));
                let w = w.filter(|w| w[0] < w[2] && w[1] < w[3]);
                Some(w.ok_or_else(|| format!("{at}: 'clip' must be [left, top, right, bottom] in whole pixels of the image"))?)
            }
        };
        let mut weights = Vec::new();
        if let Some(v) = e.get("morphs") {
            for (name, w) in v.as_object().ok_or_else(|| format!("{at}: 'morphs' must be an object"))? {
                let w = w.as_f64().ok_or_else(|| format!("{at}: the weight of morph '{name}' must be a number"))?;
                weights.push((name.clone(), w));
            }
        }
        // The name becomes the overlay file name.
        if !name.chars().all(|c| c.is_ascii_alphanumeric() || "_-.".contains(c)) || name.starts_with('.') {
            return Err(format!("view name '{name}' may only use letters, digits, '_', '-' and '.', and not start with '.'"));
        }
        if views.iter().any(|w| w.name.eq_ignore_ascii_case(&name)) {
            return Err(format!("view name '{name}' is used twice"));
        }
        let angle = |k: &str| number(e, k, &at).map(|a| a.unwrap_or(0.0));
        let (yaw, pitch, roll) = (angle("yaw")?, angle("pitch")?, angle("roll")?);
        views.push(View { name, yaw, pitch, roll, picture, camera, clip, morphs: weights });
    }
    if views.is_empty() && sweep.is_none() {
        return Err(format!("{file} needs at least one entry in 'views', or a 'sweep'"));
    }
    Ok(Views { size, measure, band, frame, regions, colours, morphs, hidden, views, sweep })
}

fn placement(v: &Value, view: &str) -> Result<Placement, String> {
    let at = format!("{view} 'camera'");
    let c = object(v, &at, &["scale", "origin", "at"])?;
    let scale = number(c, "scale", &at)?.filter(|s| *s > 0.0);
    let scale = scale.ok_or_else(|| format!("{at} needs a positive 'scale' (pixels per length unit)"))?;
    let origin = c.get("origin").map_or(Some([0.0; 3]), numbers);
    let [x, y, z] = origin.ok_or_else(|| format!("{at}: 'origin' must be [x, y, z]"))?;
    let px = c.get("at").map(|v| numbers(v).ok_or_else(|| format!("{at}: 'at' must be [x, y] in pixels"))).transpose()?;
    Ok(Placement { scale, origin: Vec3::new(x, y, z), at: px.map(|[x, y]| (x, y)) })
}

/// `{"empty": ["#rrggbb"], "hair": [...]}`: the colours of each region in the pictures.
fn colours(v: &Value, regions: &[(String, Vec<String>)]) -> Result<Vec<(Colour, Label)>, String> {
    let at = "views file 'colors'";
    let o = v.as_object().ok_or_else(|| format!("{at} must be an object"))?;
    // Transparent pixels are always empty.
    let mut out: Vec<(Colour, Label)> = vec![(None, 0)];
    for (name, list) in o {
        let label = match name.as_str() {
            EMPTY => 0,
            OTHER => regions.len() + 1,
            _ => 1 + regions.iter().position(|(r, _)| r == name).ok_or_else(|| {
                format!("{at}: '{name}' is not a region (use '{EMPTY}' for the background and '{OTHER}' for the rest)")
            })?,
        };
        let list = patterns(Some(list)).ok_or_else(|| format!("{at}: '{name}' needs a non-empty array of colours"))?;
        for text in list {
            let hex = text.strip_prefix('#').filter(|h| h.len() == 6 && h.bytes().all(|b| b.is_ascii_hexdigit()));
            let rgb = hex.and_then(|h| u32::from_str_radix(h, 16).ok());
            let [_, r, g, b] = rgb.ok_or_else(|| format!("{at}: '{text}' is not a colour like '#c08040'"))?.to_be_bytes();
            if out.iter().any(|(c, _)| *c == Some([r, g, b])) {
                return Err(format!("{at}: colour '{text}' is given twice"));
            }
            out.push((Some([r, g, b]), label as Label));
        }
    }
    Ok(out)
}

/// Name of the boundary between two regions; the order in which they are given does not matter.
pub fn pair(a: &str, b: &str) -> String {
    if a <= b { format!("{a}|{b}") } else { format!("{b}|{a}") }
}

/// Check a metric name against the known regions and bring `inner_*` pairs into canonical order.
fn metric(raw: &str, views: &Views, at: &str) -> Result<String, String> {
    let known = |r: &str| r == OTHER || views.regions.iter().any(|(n, _)| n == r);
    let (kind, arg) = raw.split_once(':').map_or((raw, None), |(k, a)| (k, Some(a)));
    match (kind, arg) {
        ("outline_mean" | "outline_max" | "width_max", None) => return Ok(raw.to_string()),
        ("iou" | "area", Some(r)) if r == FIGURE || known(r) => return Ok(raw.to_string()),
        ("left" | "right" | "top" | "bottom", Some(r)) if known(r) => return Ok(raw.to_string()),
        ("inner_mean" | "inner_max", Some(p)) => {
            if let Some((a, b)) = p.split_once('|').filter(|(a, b)| a != b && known(a) && known(b)) {
                return Ok(format!("{kind}:{}", pair(a, b)));
            }
        }
        _ => {}
    }
    Err(format!(
        "{at}: unknown metric '{raw}' (outline_mean, outline_max, width_max, iou:REGION, area:REGION, \
         left:REGION, right:REGION, top:REGION, bottom:REGION, inner_mean:A|B, inner_max:A|B; REGION is a region \
         of the views file or '{OTHER}', and for iou and area also '{FIGURE}')"
    ))
}

fn limit(o: &Obj, views: &Views, at: &str) -> Result<Limit, String> {
    let bounds = Bounds { min: number(o, "min", at)?, max: number(o, "max", at)? };
    if bounds.min.is_none() && bounds.max.is_none() {
        return Err(format!("{at} needs 'max' or 'min'"));
    }
    if bounds.min.zip(bounds.max).is_some_and(|(min, max)| min > max) {
        return Err(format!("{at}: 'min' is larger than 'max'"));
    }
    let metric = metric(&text(o, "metric", at)?, views, at)?;
    let min_px = whole(o, "min_px", at)?.unwrap_or(0);
    if min_px > 0 && (!metric.contains(':') || metric.ends_with(FIGURE)) {
        return Err(format!("{at}: 'min_px' is for metrics of a region or of a boundary between two regions"));
    }
    Ok(Limit { view: text(o, "view", at)?, metric, bounds, min_px })
}

pub fn limits(src: &str, views: &Views) -> Result<Limits, String> {
    let file = "limits file";
    let root = parse(src, file)?;
    let o = object(&root, file, &["limits", "waivers", "max_jumps"])?;
    let mut out = Limits { max_jumps: whole(o, "max_jumps", file)?, ..Limits::default() };
    if out.max_jumps.is_some() && views.sweep.is_none() {
        return Err(format!("{file}: 'max_jumps' needs a 'sweep' in the views file"));
    }
    for (i, v) in array(o, "limits", file)?.iter().enumerate() {
        let at = format!("limits[{i}]");
        let l = limit(object(v, &at, &["view", "metric", "min", "max", "min_px"])?, views, &at)?;
        if !views.views.iter().any(|w| glob(&l.view, &w.name)) {
            return Err(format!("{at}: view '{}' matches no view", l.view));
        }
        out.limits.push(l);
    }
    if out.limits.is_empty() && out.max_jumps.is_none() {
        return Err(format!("{file} needs at least one entry in 'limits', or 'max_jumps'"));
    }
    for (i, v) in array(o, "waivers", file)?.iter().enumerate() {
        let at = format!("waivers[{i}]");
        let w = object(v, &at, &["view", "metric", "min", "max", "reason"])?;
        out.waivers.push(Waiver { reason: text(w, "reason", &at)?, limit: limit(w, views, &at)? });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{glob, Curve, Hidden};

    #[test]
    fn curves_close_over_the_full_circle() {
        let c = Curve(vec![(10.0, 1.0), (20.0, 3.0), (20.0, 5.0), (350.0, 7.0)]);
        for (yaw, want) in [(10.0, 1.0), (15.0, 2.0), (20.0, 5.0), (350.0, 7.0), (0.0, 4.0), (360.0, 4.0), (-5.0, 5.5), (375.0, 2.0)] {
            assert!((c.at(yaw) - want).abs() < 1e-12, "{yaw}: {}", c.at(yaw));
        }
        assert_eq!(Curve(vec![(40.0, 0.5)]).at(300.0), 0.5);
        let ends = Curve(vec![(0.0, 1.0), (360.0, 2.0)]);
        assert_eq!((ends.at(0.0), ends.at(180.0), ends.at(360.0)), (1.0, 1.5, 1.0));
    }

    #[test]
    fn hidden_ranges_may_run_through_zero() {
        let h = Hidden { parts: vec![], from: 350.0, to: 370.0 };
        assert_eq!([349.9, 350.0, 0.0, 9.9, 10.0].map(|y| h.at(y)), [false, true, true, true, false]);
        assert!(Hidden { parts: vec![], from: 0.0, to: 360.0 }.at(-0.5));
    }

    #[test]
    fn glob_patterns() {
        for (p, t, want) in [
            ("hair*", "hair_top", true),
            ("hair*", "hair", true),
            ("hair", "hair_top", false),
            ("*top", "hair_top", true),
            ("h*r?t*p", "hair_top", true),
            ("?", "", false),
            ("*", "", true),
            ("a*b*c", "aXbYbZc", true),
            ("a*b*c", "aXbYbZ", false),
        ] {
            assert_eq!(glob(p, t), want, "{p} ~ {t}");
        }
    }
}

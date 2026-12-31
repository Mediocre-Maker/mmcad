//! `views.json` and `limits.json`. Unknown keys are errors: a misspelt key must never be ignored.

use mmcad_core::math::Vec3;
use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

pub const OTHER: &str = "other";
pub const FIGURE: &str = "figure";
const MAX_VIEWS: usize = 512;

pub enum Measure {
    Height,
    /// Distance between two named nodes of the reference.
    Between(String, String),
}

pub struct View {
    pub name: String,
    pub yaw: f64,
    pub pitch: f64,
    pub roll: f64,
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
    pub views: Vec<View>,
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
}

pub struct Waiver {
    pub limit: Limit,
    pub reason: String,
}

#[derive(Default)]
pub struct Limits {
    pub limits: Vec<Limit>,
    pub waivers: Vec<Waiver>,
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

type Obj = Map<String, Value>;

fn object<'a>(v: &'a Value, at: &str, keys: &[&str]) -> Result<&'a Obj, String> {
    let o = v.as_object().ok_or_else(|| format!("{at} must be an object"))?;
    match o.keys().find(|k| !keys.contains(&k.as_str())) {
        Some(k) => Err(format!("{at} has unknown key '{k}' (expected one of: {})", keys.join(", "))),
        None => Ok(o),
    }
}

fn array<'a>(o: &'a Obj, key: &str, at: &str) -> Result<&'a [Value], String> {
    match o.get(key) {
        None => Ok(&[]),
        Some(v) => v.as_array().map(Vec::as_slice).ok_or_else(|| format!("{at}: '{key}' must be an array")),
    }
}

fn number(o: &Obj, key: &str, at: &str) -> Result<Option<f64>, String> {
    o.get(key).map(|v| v.as_f64().ok_or_else(|| format!("{at}: '{key}' must be a number"))).transpose()
}

fn text(o: &Obj, key: &str, at: &str) -> Result<String, String> {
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
    let o = object(&root, file, &["size", "measure", "band", "frame", "regions", "views"])?;

    let size = match o.get("size") {
        None => 1024,
        Some(v) => v
            .as_u64()
            .filter(|n| (16..=4096).contains(n))
            .ok_or_else(|| format!("{file}: 'size' must be an integer from 16 to 4096"))? as usize,
    };
    let measure = match o.get("measure") {
        None => Measure::Height,
        Some(Value::String(s)) if s == "height" => Measure::Height,
        Some(v @ Value::Object(_)) => {
            let at = "views file 'measure'";
            let m = object(v, at, &["from", "to"])?;
            Measure::Between(text(m, "from", at)?, text(m, "to", at)?)
        }
        Some(_) => return Err(format!("{file}: 'measure' must be \"height\" or {{\"from\": node, \"to\": node}}")),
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
            let c: Vec<f64> = array(f, "center", at)?.iter().filter_map(Value::as_f64).collect();
            let h = number(f, "height", at)?.filter(|h| *h > 0.0);
            match (c.as_slice(), h) {
                (&[x, y, z], Some(h)) => Some((Vec3::new(x, y, z), h)),
                _ => return Err(format!("{at} needs 'center' [x, y, z] and a positive 'height'")),
            }
        }
    };

    let mut regions = BTreeMap::new();
    if let Some(v) = o.get("regions") {
        let r = v.as_object().ok_or_else(|| format!("{file}: 'regions' must be an object"))?;
        for (name, globs) in r {
            if name.is_empty() || name.contains(['|', ':']) || name == OTHER || name == FIGURE {
                return Err(format!(
                    "{file}: region name '{name}' is not allowed (empty, reserved '{FIGURE}' / '{OTHER}', or has '|' or ':')"
                ));
            }
            let list: Vec<String> =
                globs.as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_string).collect();
            if list.is_empty() || Some(list.len()) != globs.as_array().map(Vec::len) {
                return Err(format!("{file}: region '{name}' needs a non-empty array of name patterns"));
            }
            regions.insert(name.clone(), list);
        }
    }
    if regions.len() > 64 {
        return Err(format!("{file}: at most 64 regions are supported"));
    }

    let list = array(o, "views", file)?;
    if list.len() > MAX_VIEWS {
        return Err(format!("{file}: at most {MAX_VIEWS} views are supported"));
    }
    let mut views: Vec<View> = Vec::new();
    for (i, v) in list.iter().enumerate() {
        let at = format!("views[{i}]");
        let e = object(v, &at, &["name", "yaw", "pitch", "roll", "ref", "morphs"])?;
        let name = text(e, "name", &at)?;
        for (key, what) in [("ref", "a label PNG as reference"), ("morphs", "morph weights per view")] {
            if e.contains_key(key) {
                return Err(format!("view '{name}': '{key}' ({what}) is reserved but not supported yet; remove it"));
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
        views.push(View { yaw: angle("yaw")?, pitch: angle("pitch")?, roll: angle("roll")?, name });
    }
    if views.is_empty() {
        return Err(format!("{file} needs at least one entry in 'views'"));
    }
    Ok(Views { size, measure, band, frame, regions: regions.into_iter().collect(), views })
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
        ("inner_mean" | "inner_max", Some(p)) => {
            if let Some((a, b)) = p.split_once('|').filter(|(a, b)| a != b && known(a) && known(b)) {
                return Ok(format!("{kind}:{}", pair(a, b)));
            }
        }
        _ => {}
    }
    Err(format!(
        "{at}: unknown metric '{raw}' (outline_mean, outline_max, width_max, iou:REGION, area:REGION, \
         inner_mean:A|B, inner_max:A|B; REGION is '{FIGURE}', '{OTHER}' or a region of the views file)"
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
    Ok(Limit { view: text(o, "view", at)?, metric: metric(&text(o, "metric", at)?, views, at)?, bounds })
}

pub fn limits(src: &str, views: &Views) -> Result<Limits, String> {
    let file = "limits file";
    let root = parse(src, file)?;
    let o = object(&root, file, &["limits", "waivers"])?;
    let mut out = Limits::default();
    for (i, v) in array(o, "limits", file)?.iter().enumerate() {
        let at = format!("limits[{i}]");
        let l = limit(object(v, &at, &["view", "metric", "min", "max"])?, views, &at)?;
        if !views.views.iter().any(|w| glob(&l.view, &w.name)) {
            return Err(format!("{at}: view '{}' matches no view", l.view));
        }
        out.limits.push(l);
    }
    if out.limits.is_empty() {
        return Err(format!("{file} needs at least one entry in 'limits'"));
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
    use super::glob;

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

//! `camera.json` (where to draw from) and `shade.json` (what it looks like) for `mmcad render`.
//! Unknown keys are errors.

use crate::config::{array, glob, image_size, number, numbers, object, patterns, text, Obj};
use mmcad_core::{det_math, math::Vec3};
use serde_json::Value;

const MAX_VIEWS: usize = 512;

/// Linear step: 0 up to the first number, 1 from the second one on.
pub type Step = [f32; 2];

pub struct Cameras {
    pub size: usize,
    pub views: Vec<Shot>,
}

/// One picture: the camera, and the state of the model that belongs to it.
pub struct Shot {
    pub name: String,
    pub yaw: f64,
    pub pitch: f64,
    pub roll: f64,
    pub center: Option<Vec3>,
    /// Pixel position that shows `center`.
    pub at: Option<(f64, f64)>,
    /// Length that the picture height shows at the distance of `center`.
    pub height: Option<f64>,
    /// Vertical field of view in degrees; orthographic without it.
    pub fov: Option<f64>,
    pub hide: Vec<String>,
    pub overlay: Vec<String>,
    pub decal: Vec<String>,
    pub morphs: Vec<(String, f64)>,
    pub paint: Vec<Paint>,
    /// Material name and the PNG file that takes the place of its texture.
    pub textures: Vec<(String, String)>,
    pub light: Option<[f64; 3]>,
}

/// How vertex colours (linear r, g, b, a, and a constant) become shade and line masks.
pub struct Paint {
    pub parts: Vec<String>,
    pub shade: [f32; 5],
    pub no_line: Vec<[f32; 5]>,
}

pub struct Shade {
    /// Samples per pixel and axis.
    pub samples: usize,
    pub background: [u8; 3],
    /// Multiplier of colours in shade.
    pub tint: [f32; 3],
    pub materials: Vec<(Vec<String>, [f32; 3])>,
    pub light: Option<Light>,
    /// Vertex paint above this range is in shade whatever the light says.
    pub paint_shade: Option<Step>,
    /// Vertex paint below this range is lit whatever the light says.
    pub paint_lit: Option<Step>,
    pub unlit: Vec<String>,
    /// Thin parts that lie on the others and get no lines of their own.
    pub overlay: Vec<String>,
    /// Parts that lie on the others as well, but under the lines.
    pub decal: Vec<String>,
    /// Multiplier of overlays where nothing is behind them.
    pub overlay_outside: f32,
    pub lines: Option<Lines>,
}

pub struct Light {
    /// Towards the light: right, up, and towards the camera.
    pub direction: [f64; 3],
    pub step: Step,
    pub shadows: bool,
    /// Parts that cast no shadow.
    pub no_shadow: Vec<String>,
}

pub struct Lines {
    pub color: [u8; 3],
    pub opacity: f32,
    /// Pixels.
    pub width: f64,
    pub blur: f64,
    pub rule: LineRule,
    pub rules: Vec<(Vec<String>, LineRule)>,
    /// No lines on and around these parts, this many pixels wide, except along `except`.
    pub quiet: Vec<String>,
    pub quiet_reach: f64,
    pub quiet_except: Vec<String>,
    /// A painted line mask is active from this value, and grows by this many pixels.
    pub mask_from: f32,
    pub mask_grow: f64,
}

/// What draws a line inside the figure. `None` switches a cause off.
#[derive(Clone, Copy)]
pub struct LineRule {
    /// Difference of the base colours, 0 to 255.
    pub color: Option<f64>,
    /// Angle between neighbouring normals in degrees.
    pub crease: Option<f64>,
    /// Jump in depth, in pixels.
    pub depth: Option<f64>,
}

fn finite(o: &Obj, key: &str, at: &str, lo: f64, hi: f64) -> Result<Option<f64>, String> {
    match number(o, key, at)? {
        Some(v) if !(lo..=hi).contains(&v) => Err(format!("{at}: '{key}' must be from {lo} to {hi}")),
        v => Ok(v),
    }
}

fn list_of<const N: usize>(o: &Obj, key: &str, at: &str) -> Result<Option<[f64; N]>, String> {
    o.get(key).map(|v| numbers::<N>(v).ok_or_else(|| format!("{at}: '{key}' must hold {N} numbers"))).transpose()
}

fn direction(o: &Obj, key: &str, at: &str) -> Result<Option<[f64; 3]>, String> {
    match list_of::<3>(o, key, at)? {
        Some(v) if v.iter().map(|x| x * x).sum::<f64>() < 1e-12 => Err(format!("{at}: '{key}' must point somewhere")),
        v => Ok(v),
    }
}

fn names(o: &Obj, key: &str, at: &str) -> Result<Vec<String>, String> {
    match o.get(key) {
        None => Ok(Vec::new()),
        Some(v) if v.as_array().is_some_and(Vec::is_empty) => Ok(Vec::new()),
        v => patterns(v).ok_or_else(|| format!("{at}: '{key}' must be a list of name patterns")),
    }
}

fn color(o: &Obj, key: &str, at: &str) -> Result<Option<[u8; 3]>, String> {
    let Some(v) = o.get(key) else { return Ok(None) };
    let hex = v.as_str().and_then(|s| s.strip_prefix('#')).filter(|s| s.len() == 6);
    let n = hex.and_then(|s| u32::from_str_radix(s, 16).ok());
    let n = n.ok_or_else(|| format!("{at}: '{key}' must be a colour such as \"#336699\""))?;
    Ok(Some([(n >> 16) as u8, (n >> 8) as u8, n as u8]))
}

fn step(o: &Obj, key: &str, at: &str) -> Result<Option<Step>, String> {
    match list_of::<2>(o, key, at)? {
        Some([a, b]) if a >= b => Err(format!("{at}: '{key}' must rise")),
        v => Ok(v.map(|v| v.map(|x| x as f32))),
    }
}

fn parse(text: &str, what: &str) -> Result<Value, String> {
    serde_json::from_str(text).map_err(|e| format!("{what}: {e}"))
}

impl Cameras {
    pub fn read(json: &str) -> Result<Self, String> {
        let v = parse(json, "camera file")?;
        let o = object(&v, "camera file", &["size", "center", "at", "height", "fov", "views"])?;
        let size = image_size(o, 1024, "camera file")?;
        let list = array(o, "views", "camera file")?;
        if list.is_empty() || list.len() > MAX_VIEWS {
            return Err(format!("camera file needs 1 to {MAX_VIEWS} 'views'"));
        }
        let mut views: Vec<Shot> = Vec::new();
        for (i, v) in list.iter().enumerate() {
            let at = format!("views[{i}]");
            let keys = [
                "name", "yaw", "pitch", "roll", "center", "at", "height", "fov", "hide", "overlay", "decal", "morphs",
                "paint", "textures", "light",
            ];
            let s = object(v, &at, &keys)?;
            // A view overrides the frame of the whole file.
            let from = |key: &str| if s.contains_key(key) { s } else { o };
            let angle = |key: &str| Ok::<_, String>(finite(s, key, &at, -1e6, 1e6)?.unwrap_or(0.0));
            let name = text(s, "name", &at)?;
            if name.contains(['/', '\\', '\0']) || name.starts_with('.') || name.len() > 100 {
                return Err(format!("{at}: 'name' becomes a file name, so it must be short and without '/'"));
            }
            if views.iter().any(|v| v.name == name) {
                return Err(format!("{at}: the name '{name}' is used twice"));
            }
            let pairs = |key: &str| match s.get(key) {
                None => Ok(Vec::new()),
                Some(v) => v.as_object().map(|m| m.iter().collect::<Vec<_>>()).ok_or_else(|| format!("{at}: '{key}' must be an object")),
            };
            let mut shot = Shot {
                name,
                yaw: angle("yaw")?,
                pitch: angle("pitch")?,
                roll: angle("roll")?,
                center: list_of::<3>(from("center"), "center", &at)?.map(|[x, y, z]| Vec3::new(x, y, z)),
                at: list_of::<2>(from("at"), "at", &at)?.map(|[x, y]| (x, y)),
                height: finite(from("height"), "height", &at, 1e-9, 1e9)?,
                fov: finite(from("fov"), "fov", &at, 1.0, 150.0)?,
                hide: names(s, "hide", &at)?,
                overlay: names(s, "overlay", &at)?,
                decal: names(s, "decal", &at)?,
                morphs: Vec::new(),
                paint: Vec::new(),
                textures: Vec::new(),
                light: direction(s, "light", &at)?,
            };
            for (k, w) in pairs("morphs")? {
                let w = w.as_f64().filter(|w| w.abs() <= 1e6).ok_or_else(|| format!("{at}: weight of morph '{k}' must be a number"))?;
                shot.morphs.push((k.clone(), w));
            }
            for (k, file) in pairs("textures")? {
                let file = file.as_str().ok_or_else(|| format!("{at}: texture of '{k}' must be a file name"))?;
                shot.textures.push((k.clone(), file.into()));
            }
            for (k, v) in array(s, "paint", &at)?.iter().enumerate() {
                let at = format!("{at}.paint[{k}]");
                let p = object(v, &at, &["parts", "shade", "no_line"])?;
                let five = |v: &Value| numbers::<5>(v).map(|a| a.map(|x| x as f32)).ok_or_else(|| format!("{at} needs lists of 5 numbers (r, g, b, a, constant)"));
                shot.paint.push(Paint {
                    parts: names(p, "parts", &at)?,
                    shade: p.get("shade").map_or(Ok([1.0, 0.0, 0.0, 0.0, 0.0]), five)?,
                    no_line: array(p, "no_line", &at)?.iter().map(five).collect::<Result<_, _>>()?,
                });
            }
            views.push(shot);
        }
        Ok(Self { size, views })
    }
}

impl LineRule {
    fn read(o: &Obj, base: LineRule, at: &str) -> Result<Self, String> {
        let get = |key: &str, old: Option<f64>, hi: f64| match o.get(key) {
            None => Ok(old),
            Some(Value::Null) => Ok(None),
            Some(_) => finite(o, key, at, 0.0, hi),
        };
        Ok(Self { color: get("color_step", base.color, 255.0)?, crease: get("crease", base.crease, 180.0)?, depth: get("depth_step", base.depth, 1e9)? })
    }
}

impl Shade {
    pub fn read(json: &str) -> Result<Self, String> {
        let v = parse(json, "shade file")?;
        let at = "shade file";
        let keys = [
            "samples", "background", "shade", "materials", "light", "paint_shade", "paint_lit", "unlit", "overlay", "decal",
            "overlay_outside", "lines",
        ];
        let o = object(&v, at, &keys)?;
        let tint = |o: &Obj, at: &str| match list_of::<3>(o, "shade", at)? {
            Some(t) if t.iter().any(|x| !(0.0..=4.0).contains(x)) => Err(format!("{at}: 'shade' must be from 0 to 4")),
            t => Ok(t.map(|t| t.map(|x| x as f32))),
        };
        let mut materials = Vec::new();
        if array(o, "materials", at)?.len() > 255 {
            return Err(format!("{at}: at most 255 entries in 'materials' are supported"));
        }
        for (i, m) in array(o, "materials", at)?.iter().enumerate() {
            let at = format!("materials[{i}]");
            let m = object(m, &at, &["names", "shade"])?;
            materials.push((names(m, "names", &at)?, tint(m, &at)?.ok_or_else(|| format!("{at} needs 'shade'"))?));
        }
        let light = o.get("light").map(|v| {
            let at = "light";
            let l = object(v, at, &["direction", "step", "shadows", "no_shadow"])?;
            Ok::<_, String>(Light {
                direction: direction(l, "direction", at)?.unwrap_or([0.75, 1.0, 1.0]),
                step: step(l, "step", at)?.unwrap_or([0.12, 0.2]),
                shadows: match l.get("shadows") {
                    None => true,
                    Some(v) => v.as_bool().ok_or_else(|| format!("{at}: 'shadows' must be true or false"))?,
                },
                no_shadow: names(l, "no_shadow", at)?,
            })
        });
        let lines = o.get("lines").filter(|v| !v.is_null()).map(|v| {
            let at = "lines";
            let keys = [
                "color", "opacity", "width", "blur", "color_step", "crease", "depth_step", "rules", "quiet", "quiet_reach", "quiet_except",
                "mask_from", "mask_grow",
            ];
            let l = object(v, at, &keys)?;
            let rule = LineRule::read(l, LineRule { color: Some(30.0), crease: Some(45.0), depth: None }, at)?;
            let mut rules = Vec::new();
            for (i, r) in array(l, "rules", at)?.iter().enumerate() {
                let at = format!("lines.rules[{i}]");
                let r = object(r, &at, &["parts", "color_step", "crease", "depth_step"])?;
                rules.push((names(r, "parts", &at)?, LineRule::read(r, rule, &at)?));
            }
            Ok::<_, String>(Lines {
                color: color(l, "color", at)?.unwrap_or([28, 18, 16]),
                opacity: finite(l, "opacity", at, 0.0, 1.0)?.unwrap_or(0.9) as f32,
                width: finite(l, "width", at, 0.0, 64.0)?.unwrap_or(2.5),
                blur: finite(l, "blur", at, 0.0, 16.0)?.unwrap_or(0.5),
                rule,
                rules,
                quiet: names(l, "quiet", at)?,
                quiet_reach: finite(l, "quiet_reach", at, 0.0, 64.0)?.unwrap_or(1.5),
                quiet_except: names(l, "quiet_except", at)?,
                mask_from: finite(l, "mask_from", at, 0.0, 1.0)?.unwrap_or(0.5) as f32,
                mask_grow: finite(l, "mask_grow", at, 0.0, 64.0)?.unwrap_or(0.0),
            })
        });
        let samples = finite(o, "samples", at, 1.0, 4.0)?.unwrap_or(2.0);
        if samples.fract() != 0.0 {
            return Err("shade file: 'samples' must be 1, 2, 3 or 4".into());
        }
        Ok(Self {
            samples: samples as usize,
            background: color(o, "background", at)?.unwrap_or([205, 208, 210]),
            tint: tint(o, at)?.unwrap_or([0.72, 0.62, 0.6]),
            materials,
            light: light.transpose()?,
            paint_shade: step(o, "paint_shade", at)?,
            paint_lit: step(o, "paint_lit", at)?,
            unlit: names(o, "unlit", at)?,
            overlay: names(o, "overlay", at)?,
            decal: names(o, "decal", at)?,
            overlay_outside: finite(o, "overlay_outside", at, 0.0, 4.0)?.unwrap_or(1.0) as f32,
            lines: lines.transpose()?,
        })
    }
}

/// Whether one of the patterns names the part, by node, mesh or material.
pub fn hit(patterns: &[String], names: [&str; 3]) -> bool {
    patterns.iter().any(|p| names.iter().any(|n| glob(p, n)))
}

pub fn ramp([a, b]: Step, v: f32) -> f32 {
    ((v - a) / (b - a)).clamp(0.0, 1.0)
}

pub fn to_srgb(v: f32) -> u8 {
    let v = (v as f64).clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * det_math::powf(v, 1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u8
}

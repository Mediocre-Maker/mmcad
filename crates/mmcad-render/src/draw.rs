//! Preview pictures with stepped shading and outlines, and what belongs to them: part IDs, depth,
//! normals, a clay picture, and the answer to "which part is at this pixel".
//!
//! Every picture of a view comes from the same visibility buffer, so they agree pixel by pixel.
//! Work is split by rows or by views; the result does not depend on the number of threads.

use crate::glb::{self, Model, Part};
use crate::look::{hit, ramp, to_srgb, Cameras, Paint, Shade, Shot, Step, Stroke, Surface};
use crate::png::{self, Image};
use mmcad_core::{det_math, math::Vec3, render::encode_png_rgb};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// Names of the auxiliary pictures.
pub const AUX: [&str; 6] = ["id", "depth", "normal", "clay", "base", "paint"];

#[derive(Clone, Copy, Default)]
pub struct RenderJob<'a> {
    pub model: &'a [u8],
    pub camera: &'a str,
    pub shade: Option<&'a str>,
    /// PNG files under the names that `view_pictures` returns.
    pub pictures: &'a [(String, Vec<u8>)],
    /// Draw the shaded picture. Off when only auxiliary pictures or picks are wanted.
    pub color: bool,
    /// Names from `AUX`.
    pub aux: &'a [String],
    /// Pixels to ask about, in every view. The answer lists parts from front to back, hidden ones apart.
    pub picks: &'a [(usize, usize)],
    /// Only views whose name fits this pattern.
    pub only: Option<&'a str>,
    /// Morph weights for every view.
    pub morphs: &'a [(String, f64)],
    /// 0 picks a number that fits the machine.
    pub threads: usize,
}

pub struct Rendered {
    pub json: Value,
    /// View name, kind (`color` or a name from `AUX`) and PNG bytes.
    pub pictures: Vec<(String, String, Vec<u8>)>,
}

/// Names of the files that the views use as textures, looked up next to the camera file.
pub fn view_pictures(camera: &str, only: Option<&str>) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for v in Cameras::read(camera)?.views.iter().filter(|v| wanted(v, only)) {
        out.extend(v.textures.iter().map(|t| t.1.clone()));
    }
    out.sort();
    out.dedup();
    Ok(out)
}

/// Names of the views that a run draws.
pub fn view_names(camera: &str, only: Option<&str>) -> Result<Vec<String>, String> {
    Ok(Cameras::read(camera)?.views.into_iter().filter(|v| wanted(v, only)).map(|v| v.name).collect())
}

fn wanted(shot: &Shot, only: Option<&str>) -> bool {
    only.is_none_or(|p| crate::config::glob(p, &shot.name))
}

const SUB: i64 = 256;
const FAR: f64 = (1i64 << 28) as f64;
/// Memory that the views drawn at the same time may take, and what one sample of a view takes.
const MAX_WORK: usize = 2 << 30;
const SAMPLE_BYTES: usize = 40;
/// Samples along one side of a picture.
const MAX_SIDE: usize = 8192;
/// Pixels of all textures of a run together.
const MAX_TEXELS: usize = 1 << 28;
/// Side of the shadow map.
const SHADOW: usize = 2048;

/// A corner on the sample grid. `q` is 1 for orthographic cameras and grows towards the camera
/// for perspective ones; attributes are interpolated with it.
#[derive(Clone, Copy)]
struct Corner {
    x: i32,
    y: i32,
    z: f32,
    q: f32,
}

struct Eye {
    right: Vec3,
    up: Vec3,
    fwd: Vec3,
    center: Vec3,
    at: (f64, f64),
    scale: f64,
    /// Distance from the camera to `center`; none for orthographic cameras.
    dist: Option<f64>,
}

impl Eye {
    fn new(yaw: f64, pitch: f64, roll: f64) -> Self {
        let c = crate::raster::Camera::new(yaw, pitch, roll, Vec3::new(0.0, 0.0, 0.0), 1.0, 0);
        Self { right: c.right, up: c.up, fwd: c.fwd, center: c.center, at: (0.0, 0.0), scale: 1.0, dist: None }
    }

    fn corner(&self, p: Vec3) -> Result<Corner, String> {
        let d = p - self.center;
        let z = d.dot(self.fwd);
        let q = match self.dist {
            None => 1.0,
            Some(dist) if dist + z > dist * 0.01 => dist / (dist + z),
            Some(_) => return Err("the model reaches behind the camera; use a smaller 'fov' or a larger 'height'".into()),
        };
        let x = ((self.at.0 + d.dot(self.right) * self.scale * q) * SUB as f64).round();
        let y = ((self.at.1 - d.dot(self.up) * self.scale * q) * SUB as f64).round();
        if !(x.abs() <= FAR && y.abs() <= FAR && z.is_finite()) {
            return Err("geometry lies far outside the picture; check 'height' and the units of the file".into());
        }
        Ok(Corner { x: x as i32, y: y as i32, z: if self.dist.is_some() { -q as f32 } else { z as f32 }, q: q as f32 })
    }
}

#[derive(Clone, Copy)]
struct Tri {
    part: u32,
    v: [u32; 3],
}

/// A point that the line of sight meets: triangle, weights, seen from behind, distance from `center`.
type Through = (u32, [f32; 3], bool, f64);

/// Nearest triangle of a sample: 0 is none, otherwise its position in the list plus 1.
#[derive(Clone, Copy)]
struct Near {
    z: f32,
    id: u32,
}

const NOTHING: Near = Near { z: f32::INFINITY, id: 0 };

fn edge(a: Corner, b: Corner, x: i64, y: i64) -> i64 {
    (b.x as i64 - a.x as i64) * (y - a.y as i64) - (b.y as i64 - a.y as i64) * (x - a.x as i64)
}

fn owns_edge(a: Corner, b: Corner) -> bool {
    b.y < a.y || (b.y == a.y && b.x > a.x)
}

/// Run `f` on horizontal bands of a buffer. `f` gets the first row and the band.
fn bands<T: Send>(buf: &mut [T], width: usize, threads: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let rows = buf.len() / width.max(1);
    if threads <= 1 || rows < 64 {
        return f(0, buf);
    }
    // More bands than threads, because the figure is not spread evenly over the rows.
    let step = rows.div_ceil(threads * 4).max(8);
    let queue = std::sync::Mutex::new(buf.chunks_mut(step * width).enumerate());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let next = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                let Some((i, band)) = next else { break };
                f(i * step, band);
            });
        }
    });
}

/// Draw triangles into rows `y0..` of a picture `width` samples wide.
#[allow(clippy::too_many_arguments)]
fn raster(buf: &mut [Near], width: usize, y0: usize, pts: &[Corner], tris: &[Tri], first: u32, only: &[bool], cull: &[bool]) {
    let (lo, hi) = (y0 as i64, (y0 + buf.len() / width) as i64);
    for (k, t) in tris.iter().enumerate() {
        if !only[t.part as usize] {
            continue;
        }
        let [a, mut b, mut c] = t.v.map(|i| pts[i as usize]);
        let (top, bottom) = (a.y.min(b.y).min(c.y) as i64, a.y.max(b.y).max(c.y) as i64);
        let first_px = |v: i64| (v - SUB / 2 + SUB - 1).div_euclid(SUB);
        let last_px = |v: i64| (v - SUB / 2).div_euclid(SUB);
        let (r0, r1) = (first_px(top).max(lo), last_px(bottom).min(hi - 1));
        if r0 > r1 {
            continue;
        }
        let c0 = first_px(a.x.min(b.x).min(c.x) as i64).max(0);
        let c1 = last_px(a.x.max(b.x).max(c.x) as i64).min(width as i64 - 1);
        let mut area = edge(a, b, c.x as i64, c.y as i64);
        if area == 0 || c0 > c1 || (area > 0 && cull.get(t.part as usize) == Some(&true)) {
            continue;
        }
        if area < 0 {
            std::mem::swap(&mut b, &mut c);
            area = -area;
        }
        let sides = [(b, c), (c, a), (a, b)];
        let least = sides.map(|(p, q)| i64::from(!owns_edge(p, q)));
        let step = sides.map(|(p, q)| (p.y as i64 - q.y as i64) * SUB);
        let inv = 1.0 / area as f64;
        for y in r0..=r1 {
            let w = sides.map(|(p, q)| edge(p, q, SUB / 2, y * SUB + SUB / 2));
            let (mut from, mut to) = (c0, c1);
            for i in 0..3 {
                match step[i] {
                    0 if w[i] < least[i] => to = -2,
                    0 => {}
                    1.. => from = from.max(-(w[i] - least[i]).div_euclid(step[i])),
                    _ => to = to.min((w[i] - least[i]).div_euclid(-step[i])),
                }
            }
            if from > to {
                continue;
            }
            let row = (y - lo) as usize * width;
            let z_at = |x: i64| {
                let w = [w[0] + step[0] * x, w[1] + step[1] * x, w[2] + step[2] * x];
                (w[0] as f64 * a.z as f64 + w[1] as f64 * b.z as f64 + w[2] as f64 * c.z as f64) * inv
            };
            for x in from..=to {
                let z = z_at(x) as f32;
                let at = &mut buf[row + x as usize];
                // Of equal depths the first one in the file stays.
                if z < at.z {
                    *at = Near { z, id: first + k as u32 };
                }
            }
        }
    }
}

const SOLID: u8 = 1;
const UNLIT: u8 = 2;
const MASKED: u8 = 4;
const OVER: u8 = 8;
/// The overlay lies under the lines.
const UNDER: u8 = 16;

/// What one sample shows. `top` is the finished colour of an overlay.
#[derive(Clone, Copy, Default)]
struct Look {
    base: [u8; 3],
    flags: u8,
    normal: [i8; 3],
    lit: u8,
    top: [u8; 3],
    tint: u8,
    part: u16,
}

struct Shadow {
    eye: Eye,
    map: Vec<Near>,
    texel: f32,
}

/// Rules of the files, looked up once per part and view.
struct Traits<'a> {
    image: Option<&'a Image>,
    base: [u8; 3],
    paint: Option<&'a Paint>,
    tint: u8,
    inside: Option<[u8; 3]>,
    cull: bool,
    light: bool,
    paint_shade: Option<Step>,
    paint_lit: Option<Step>,
    unlit: bool,
    overlay: bool,
    decal: bool,
    quiet: bool,
    quiet_except: bool,
    color_step: i32,
    /// Squared distance of two normals with length 127.
    crease: i32,
    depth_step: f32,
    outer_step: f32,
    between: bool,
    strength: f32,
}

/// One view, ready to be drawn. Positions are in samples of the window around the figure.
struct Stage<'a> {
    parts: &'a [Part],
    traits: Vec<Traits<'a>>,
    posed: Vec<Cow<'a, [Vec3]>>,
    normals: Vec<Cow<'a, [[f32; 3]]>>,
    /// Place of the first vertex of each part in `pts`.
    first: Vec<u32>,
    pts: Vec<Corner>,
    tris: Vec<Tri>,
    /// Triangles of hidden parts, kept only to answer picks.
    hidden: Vec<Tri>,
    eye: Eye,
    /// Towards the light, in the world.
    light: Option<Vec3>,
    shadow: Option<Shadow>,
    /// Window in samples: left, top, width, height.
    window: [usize; 4],
}

impl Stage<'_> {
    /// Weights of the corners at a sample of the window.
    fn weights(&self, t: &Tri, x: usize, y: usize) -> ([f32; 3], bool) {
        self.weigh(t, self.edges(t, x as i64, y as i64))
    }

    fn edges(&self, t: &Tri, x: i64, y: i64) -> [i64; 3] {
        let [a, b, c] = t.v.map(|i| self.pts[i as usize]);
        let (px, py) = (x * SUB + SUB / 2, y * SUB + SUB / 2);
        [edge(b, c, px, py), edge(c, a, px, py), edge(a, b, px, py)]
    }

    /// Whether a sample belongs to a triangle, by the rule that `raster` uses for its edges.
    fn covers(&self, t: &Tri, w: [i64; 3]) -> bool {
        let [a, b, c] = t.v.map(|i| self.pts[i as usize]);
        let area: i64 = w.iter().sum();
        let sides = [(b, c), (c, a), (a, b)];
        area != 0
            && w.iter().zip(sides).all(|(&w, (p, q))| {
                let (w, owned) = if area > 0 { (w, owns_edge(p, q)) } else { (-w, owns_edge(q, p)) };
                w > 0 || (w == 0 && owned)
            })
    }

    /// The nearest point of every part at a sample, which may lie outside the window. `shown` is the
    /// triangle that the pictures show there; it comes first, also where depths are equal.
    fn through(&self, tris: &[Tri], x: i64, y: i64, shown: Option<u32>) -> Vec<Through> {
        let mut out: Vec<Through> = Vec::new();
        for (k, t) in tris.iter().enumerate() {
            let w = self.edges(t, x, y);
            if !self.covers(t, w) {
                continue;
            }
            let (wt, back) = self.weigh(t, w);
            if back && self.traits[t.part as usize].cull {
                continue;
            }
            let depth = (self.point(t, wt) - self.eye.center).dot(self.eye.fwd);
            match out.iter_mut().find(|o| tris[o.0 as usize].part == t.part) {
                Some(o) if depth < o.3 => *o = (k as u32, wt, back, depth),
                Some(_) => {}
                None => out.push((k as u32, wt, back, depth)),
            }
        }
        out.sort_by(|a, b| a.3.total_cmp(&b.3));
        if let Some(k) = shown {
            let t = &tris[k as usize];
            let (wt, back) = self.weights(t, x as usize, y as usize);
            out.retain(|o| tris[o.0 as usize].part != t.part);
            out.insert(0, (k, wt, back, (self.point(t, wt) - self.eye.center).dot(self.eye.fwd)));
        }
        out
    }

    fn weigh(&self, t: &Tri, w: [i64; 3]) -> ([f32; 3], bool) {
        let [a, b, c] = t.v.map(|i| self.pts[i as usize]);
        let [wa, wb, wc] = w.map(|w| w as f64);
        let back = wa + wb + wc > 0.0;
        let (wa, wb, wc) = (wa * a.q as f64, wb * b.q as f64, wc * c.q as f64);
        let sum = wa + wb + wc;
        ([(wa / sum) as f32, (wb / sum) as f32, (wc / sum) as f32], back)
    }

    fn local(&self, t: &Tri) -> [usize; 3] {
        t.v.map(|i| (i - self.first[t.part as usize]) as usize)
    }

    fn normal(&self, t: &Tri, w: [f32; 3], back: bool) -> [f32; 3] {
        let n = &self.normals[t.part as usize];
        let n = mix(self.local(t).map(|i| n[i]), w);
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12) * if back { -1.0 } else { 1.0 };
        n.map(|v| v / len)
    }

    fn point(&self, t: &Tri, w: [f32; 3]) -> Vec3 {
        let p = &self.posed[t.part as usize];
        let [a, b, c] = self.local(t).map(|i| p[i]);
        a * w[0] as f64 + b * w[1] as f64 + c * w[2] as f64
    }

    fn color(&self, t: &Tri, w: [f32; 3]) -> Option<[f32; 4]> {
        let c = &self.parts[t.part as usize].surface.as_ref()?.colors;
        (!c.is_empty()).then(|| mix(self.local(t).map(|i| c[i]), w))
    }

    fn uv(&self, t: &Tri, w: [f32; 3]) -> Option<[f32; 2]> {
        let c = &self.parts[t.part as usize].surface.as_ref()?.uvs;
        (!c.is_empty()).then(|| mix(self.local(t).map(|i| c[i]), w))
    }

    fn base(&self, t: &Tri, w: [f32; 3], back: bool) -> [u8; 3] {
        let tr = &self.traits[t.part as usize];
        if let (Some(c), true) = (tr.inside, back) {
            return c;
        }
        match (tr.image, self.uv(t, w)) {
            (Some(image), Some(uv)) => texel(image, uv),
            _ => tr.base,
        }
    }

    /// How much light a sample gets (0 to 1) and whether its paint forbids lines.
    fn lit(&self, shade: &Shade, t: &Tri, w: [f32; 3], back: bool) -> (f32, bool) {
        let mut lit = 1.0;
        let tr = &self.traits[t.part as usize];
        if let (Some(l), Some(rule), true) = (self.light, &shade.light, tr.light) {
            let n = self.normal(t, w, back);
            let facing = n[0] * l.x as f32 + n[1] * l.y as f32 + n[2] * l.z as f32;
            lit = ramp(rule.step, facing);
            if let (Some(s), true) = (&self.shadow, lit > 0.0) {
                let slope = ((1.0 - facing * facing).max(0.0).sqrt() / facing.max(0.05)).min(8.0);
                lit *= s.seen(self.point(t, w), s.texel * (1.0 + 1.5 * slope));
            }
        }
        let Some(c) = self.color(t, w) else { return (lit, false) };
        let paint = tr.paint;
        let value = |k: &[f32; 5]| k[0] * c[0] + k[1] * c[1] + k[2] * c[2] + k[3] * c[3] + k[4];
        let v = paint.map_or(c[0], |p| value(&p.shade));
        if let Some(s) = tr.paint_lit {
            lit = lit.max(1.0 - ramp(s, v));
        }
        if let Some(s) = tr.paint_shade {
            lit *= 1.0 - ramp(s, v);
        }
        let from = shade.lines.as_ref().map_or(f32::INFINITY, |l| l.mask_from);
        (lit, paint.is_some_and(|p| p.no_line.iter().any(|k| value(k) > from)))
    }
}

impl Shadow {
    /// Part of four neighbouring texels that the light reaches.
    fn seen(&self, p: Vec3, bias: f32) -> f32 {
        let d = p - self.eye.center;
        let x = self.eye.at.0 + d.dot(self.eye.right) * self.eye.scale - 0.5;
        let y = self.eye.at.1 - d.dot(self.eye.up) * self.eye.scale - 0.5;
        let z = d.dot(self.eye.fwd) as f32 - bias;
        let (fx, fy) = ((x - x.floor()) as f32, (y - y.floor()) as f32);
        let open = |x: f64, y: f64| {
            let inside = (0.0..SHADOW as f64).contains(&x) && (0.0..SHADOW as f64).contains(&y);
            f32::from(!inside || self.map[y as usize * SHADOW + x as usize].z >= z)
        };
        let (x, y) = (x.floor(), y.floor());
        let row = |y: f64| open(x, y) * (1.0 - fx) + open(x + 1.0, y) * fx;
        row(y) * (1.0 - fy) + row(y + 1.0) * fy
    }
}

fn mix<const N: usize>([a, b, c]: [[f32; N]; 3], w: [f32; 3]) -> [f32; N] {
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = a[i] * w[0] + b[i] * w[1] + c[i] * w[2];
    }
    out
}

/// Bilinear sample; the picture repeats.
fn texel(image: &Image, uv: [f32; 2]) -> [u8; 3] {
    let (w, h) = (image.width as i64, image.height as i64);
    let (x, y) = (uv[0] * w as f32 - 0.5, uv[1] * h as f32 - 0.5);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (((x - x0) * 256.0) as u32, ((y - y0) * 256.0) as u32);
    let at = |dx: i64, dy: i64| image.rgb[((y0 as i64 + dy).rem_euclid(h) * w + (x0 as i64 + dx).rem_euclid(w)) as usize];
    let (a, b, c, d) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
    std::array::from_fn(|i| {
        let top = a[i] as u32 * (256 - fx) + b[i] as u32 * fx;
        let low = c[i] as u32 * (256 - fx) + d[i] as u32 * fx;
        ((top * (256 - fy) + low * fy + (1 << 15)) >> 16) as u8
    })
}

fn names(p: &Part) -> [&str; 3] {
    [&p.node, &p.mesh, &p.material]
}

/// Widen a mask by `r` samples in every direction (a square).
fn widen(mask: &mut [u8], width: usize, r: usize, threads: usize) {
    spread_out(mask, width, r, r, threads);
}

/// Widen a mask by `less` samples to the left and up, and by `more` to the right and down.
fn spread_out(mask: &mut [u8], width: usize, less: usize, more: usize, threads: usize) {
    if less + more == 0 || width == 0 {
        return;
    }
    bands(mask, width, threads, |_, band| {
        for row in band.chunks_mut(width) {
            let mut last = None;
            let old: Vec<u8> = row.to_vec();
            if old.iter().all(|&v| v == 0) {
                continue;
            }
            for x in 0..width + less {
                if x < width && old[x] != 0 {
                    last = Some(x);
                }
                if x >= less && last.is_some_and(|l| l + less + more >= x) {
                    row[x - less] = 255;
                }
            }
        }
    });
    let wide = mask.to_vec();
    let rows = wide.len() / width;
    bands(mask, width, threads, |y0, band| {
        for (k, row) in band.chunks_mut(width).enumerate() {
            let y = y0 + k;
            for near in y.saturating_sub(more)..(y + less + 1).min(rows) {
                let from = &wide[near * width..(near + 1) * width];
                row.iter_mut().zip(from).for_each(|(a, b)| *a |= b);
            }
        }
    });
}

/// Gaussian blur of a mask.
fn blur(mask: &mut [u8], width: usize, sigma: f64, threads: usize) {
    if sigma <= 0.05 || width == 0 {
        return;
    }
    let r = (sigma * 2.5).ceil() as usize;
    let k: Vec<f64> = (0..=r).map(|i| det_math::exp(-((i * i) as f64) / (2.0 * sigma * sigma))).collect();
    let sum = k[0] + 2.0 * k[1..].iter().sum::<f64>();
    let k: Vec<u32> = k.iter().map(|v| (v / sum * 65536.0).round() as u32).collect();
    let rows = mask.len() / width;
    bands(mask, width, threads, |_, band| {
        for row in band.chunks_mut(width) {
            if row.iter().all(|&v| v == 0) {
                continue;
            }
            let old = row.to_vec();
            for x in 0..width {
                let mut s = old[x] as u32 * k[0];
                for (i, k) in k.iter().enumerate().skip(1) {
                    s += (if x >= i { old[x - i] as u32 } else { 0 } + if x + i < width { old[x + i] as u32 } else { 0 }) * k;
                }
                row[x] = ((s + 32768) >> 16).min(255) as u8;
            }
        }
    });
    let old = mask.to_vec();
    bands(mask, width, threads, |y0, band| {
        let mut acc = vec![0u32; width];
        for (j, row) in band.chunks_mut(width).enumerate() {
            let y = y0 + j;
            acc.fill(32768);
            let mut add = |y: usize, k: u32| acc.iter_mut().zip(&old[y * width..(y + 1) * width]).for_each(|(a, v)| *a += *v as u32 * k);
            add(y, k[0]);
            for (i, k) in k.iter().enumerate().skip(1) {
                if y >= i {
                    add(y - i, *k);
                }
                if y + i < rows {
                    add(y + i, *k);
                }
            }
            row.iter_mut().zip(&acc).for_each(|(o, a)| *o = (a >> 16).min(255) as u8);
        }
    });
}

fn spread(a: [u8; 3], b: [u8; 3]) -> i32 {
    (0..3).map(|i| (a[i] as i32 - b[i] as i32).abs()).max().unwrap_or(0)
}

/// A colour for an ID picture: far apart for neighbouring numbers, never black.
fn id_color(part: usize) -> [u8; 3] {
    let n = (part as u32 + 1).wrapping_mul(0x9E37_79B1);
    [64 + (n >> 8) as u8 % 192, 64 + (n >> 16) as u8 % 192, 64 + (n >> 24) as u8 % 192]
}

/// Draw everything and keep the pictures in memory.
pub fn render(job: &RenderJob) -> Result<Rendered, String> {
    let list = std::sync::Mutex::new(Vec::new());
    let json = render_to(job, &|view, kind, png| {
        list.lock().unwrap_or_else(|e| e.into_inner()).push((view.to_string(), kind.to_string(), png));
        Ok(())
    })?;
    // Views are finished in any order; the pictures of one view keep theirs.
    let mut pictures = list.into_inner().unwrap_or_else(|e| e.into_inner());
    let place = |view: &str| json["views"].as_array().and_then(|v| v.iter().position(|v| v["name"] == view));
    pictures.sort_by_key(|p: &(String, String, Vec<u8>)| place(&p.0));
    Ok(Rendered { json, pictures })
}

/// Takes a finished picture: view name, kind (`color` or a name from `AUX`) and PNG bytes.
pub type Put<'a> = dyn Fn(&str, &str, Vec<u8>) -> Result<(), String> + Sync + 'a;

/// Draw everything and hand over each picture as soon as it is finished, from several threads and in
/// any order of the views. Returns the same JSON object as `render`.
pub fn render_to(job: &RenderJob, put: &Put) -> Result<Value, String> {
    let cameras = Cameras::read(job.camera)?;
    let shade = Shade::read(job.shade.unwrap_or("{}"))?;
    if let Some(a) = job.aux.iter().find(|a| !AUX.contains(&a.as_str())) {
        return Err(format!("unknown picture kind '{a}' (expected one of: {})", AUX.join(", ")));
    }
    if let Some(p) = job.picks.iter().find(|p| p.0 >= cameras.size[0] || p.1 >= cameras.size[1]) {
        return Err(format!("pixel {},{} lies outside the picture", p.0, p.1));
    }
    if cameras.size.iter().any(|s| s * shade.samples > MAX_SIDE) {
        return Err(format!("'size' times 'samples' must be at most {MAX_SIDE}"));
    }
    let shots: Vec<&Shot> = cameras.views.iter().filter(|v| wanted(v, job.only)).collect();
    if shots.is_empty() {
        return Err("no view fits the pattern".into());
    }
    let machine = if cfg!(target_arch = "wasm32") { 1 } else { std::thread::available_parallelism().map_or(1, |n| n.get()) };
    let threads = if job.threads == 0 { machine.min(8) } else { job.threads.min(machine.max(1)) };
    let model = glb::read_surfaces(job.model)?;
    if model.parts.len() > u16::MAX as usize {
        return Err("more than 65535 parts are not supported".into());
    }

    // Pictures of the file and of the views. What several views show is decoded first and kept;
    // what a single view shows is decoded by that view and dropped with it.
    let sources: Vec<(&str, &[u8])> = (model.images.iter().map(|(_, b)| ("the texture in the file", b.as_slice())))
        .chain(job.pictures.iter().map(|(n, b)| (n.as_str(), b.as_slice())))
        .collect();
    let needs: Vec<Vec<usize>> = shots.iter().map(|shot| needed(&model, job, shot)).collect::<Result<_, _>>()?;
    let users = users(&needs, sources.len());
    let mut texels = vec![0usize; sources.len()];
    for i in (0..sources.len()).filter(|&i| users[i] > 0) {
        let (w, h) = png::size(sources[i].1).map_err(|e| format!("{}: {e}", sources[i].0))?;
        texels[i] = w.saturating_mul(h);
    }
    let decode = |i: usize| png::read_rgb(sources[i].1).map_err(|e| format!("{}: {e}", sources[i].0));
    let kept = (0..sources.len()).filter(|&i| users[i] > 1).fold(0usize, |n, i| n.saturating_add(texels[i]));
    let own: Vec<usize> = needs.iter().map(|n| n.iter().filter(|&&i| users[i] == 1).fold(0usize, |n, &i| n.saturating_add(texels[i]))).collect();

    // Many views: one thread each. Few views, or large ones: split the rows.
    let samples = cameras.size[0] * cameras.size[1] * shade.samples * shade.samples;
    let together = at_once(samples, threads, kept, &own)?;
    let images = side_by_side(sources.len(), threads, |i| if users[i] > 1 { decode(i).map(Some) } else { Ok(None) });
    let images = images.into_iter().collect::<Result<Vec<_>, String>>()?;
    let inner = (threads / together).max(1);
    let done = side_by_side(shots.len(), together, |k| {
        let mine: Vec<(usize, Image)> = needs[k].iter().filter(|&&i| images[i].is_none()).map(|&i| Ok((i, decode(i)?))).collect::<Result<_, String>>()?;
        let find = |i: usize| images[i].as_ref().or_else(|| mine.iter().find(|m| m.0 == i).map(|m| &m.1));
        draw(job, &model, &find, &shade, shots[k], cameras.size, inner, put)
    });
    let (mut views, mut unknown) = (Vec::new(), BTreeMap::new());
    for (shot, r) in shots.iter().zip(done) {
        views.push(r.map_err(|e| format!("view '{}': {e}", shot.name))?);
        for (name, _) in shot.morphs.iter().chain(job.morphs) {
            if !model.parts.iter().any(|p| p.morphs.iter().any(|m| *m.name == **name)) {
                unknown.insert(name.clone(), ());
            }
        }
    }
    let parts = |(i, p): (usize, &Part)| {
        let [r, g, b] = id_color(i);
        json!({ "id": i, "node": &*p.node, "material": &*p.material, "color": format!("#{r:02x}{g:02x}{b:02x}") })
    };
    let [w, h] = cameras.size;
    let mut json = json!({ "ok": true, "size": if w == h { json!(w) } else { json!([w, h]) }, "views": views });
    if job.aux.iter().any(|a| a == "id") {
        json["parts"] = json!(model.parts.iter().enumerate().map(parts).collect::<Vec<_>>());
    }
    let strange = strange_names(&shots, &shade, &model);
    if !strange.is_empty() {
        json["unknown_parts"] = json!(strange);
    }
    if !unknown.is_empty() {
        json["unknown_morphs"] = json!(unknown.keys().collect::<Vec<_>>());
    }
    Ok(json)
}

/// Positions of the pictures that a view shows, first those of the file, then those of the job.
fn needed(model: &Model, job: &RenderJob, shot: &Shot) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for p in &model.parts {
        out.extend(image_of(model, job, shot, p)?);
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// How many views show each picture.
fn users(needs: &[Vec<usize>], pictures: usize) -> Vec<usize> {
    let mut n = vec![0; pictures];
    needs.iter().flatten().for_each(|&i| n[i] += 1);
    n
}

fn image_of(model: &Model, job: &RenderJob, shot: &Shot, p: &Part) -> Result<Option<usize>, String> {
    match shot.textures.iter().find(|t| *t.0 == *p.material) {
        Some((_, file)) => match job.pictures.iter().position(|(n, _)| n == file) {
            Some(k) => Ok(Some(model.images.len() + k)),
            None => Err(format!("view '{}': picture '{file}' was not given", shot.name)),
        },
        None => Ok(p.surface.as_ref().and_then(|s| s.image)),
    }
}

/// How many views may be drawn at the same time: as many as there are threads, as long as their
/// samples fit into `MAX_WORK` and their textures into `MAX_TEXELS`. `kept` texels are there all the
/// time, `own` are those that only one view needs.
fn at_once(samples: usize, threads: usize, kept: usize, own: &[usize]) -> Result<usize, String> {
    let most = (MAX_WORK / (samples * SAMPLE_BYTES + 8 * SHADOW * SHADOW)).clamp(1, threads.clamp(1, own.len().max(1)));
    // Any views may meet, so the largest ones count.
    let mut own = own.to_vec();
    own.sort_unstable_by(|a, b| b.cmp(a));
    let fits = |n: &usize| own.iter().take(*n).fold(kept, |sum, t| sum.saturating_add(*t)) <= MAX_TEXELS;
    (1..=most).rev().find(fits).ok_or_else(|| {
        let least = own.first().map_or(kept, |t| kept.saturating_add(*t));
        format!("the textures of a view and those that several views share have {least} pixels together; {MAX_TEXELS} are supported. Use smaller pictures, or draw the views in several runs with --only")
    })
}

/// Name patterns of the files that fit no part of the model. They may be meant for another model,
/// so they are reported and nothing more.
fn strange_names(shots: &[&Shot], shade: &Shade, model: &Model) -> Vec<String> {
    let mut all: Vec<&String> = Vec::new();
    for s in shots {
        all.extend(s.hide.iter().chain(&s.overlay).chain(&s.decal).chain(s.paint.iter().flat_map(|p| &p.parts)));
    }
    all.extend(shade.unlit.iter().chain(&shade.overlay).chain(&shade.decal).chain(shade.materials.iter().flat_map(|m| &m.names)));
    all.extend(shade.light.iter().flat_map(|l| l.no_shadow.iter().chain(&l.cast)));
    if let Some(l) = &shade.lines {
        all.extend(l.quiet.iter().chain(&l.quiet_except).chain(&l.between).chain(l.rules.iter().flat_map(|r| &r.0)));
    }
    let mut out: Vec<String> = all.into_iter().filter(|p| !model.parts.iter().any(|q| hit(std::slice::from_ref(p), names(q)))).cloned().collect();
    let textures = shots.iter().flat_map(|s| &s.textures).map(|t| &t.0);
    out.extend(textures.filter(|n| !model.parts.iter().any(|p| *p.material == ***n)).cloned());
    out.sort();
    out.dedup();
    out
}

/// `f(0)`, `f(1)`, ... in order, computed by several threads.
fn side_by_side<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if threads <= 1 || n <= 1 {
        return (0..n).map(f).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out = std::sync::Mutex::new((0..n).map(|_| None).collect::<Vec<Option<T>>>());
    std::thread::scope(|s| {
        for _ in 0..threads.min(n) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let r = f(i);
                out.lock().unwrap_or_else(|e| e.into_inner())[i] = Some(r);
            });
        }
    });
    out.into_inner().unwrap_or_else(|e| e.into_inner()).into_iter().flatten().collect()
}

/// Finds a decoded picture by its position.
type Images<'a> = dyn Fn(usize) -> Option<&'a Image> + 'a;

fn stage<'a>(
    job: &RenderJob, model: &'a Model, images: &Images<'a>, shade: &'a Shade, shot: &'a Shot, size: [usize; 2], threads: usize,
) -> Result<Stage<'a>, String> {
    let ss = shade.samples;
    let mut eye = Eye::new(shot.yaw, shot.pitch, shot.roll);
    let (lo, hi) = model.bounds();
    let radius = (hi - lo).dot(hi - lo).sqrt().max(1e-9);
    eye.center = shot.center.unwrap_or((lo + hi) * 0.5);
    let height = shot.height.unwrap_or(radius / 0.9 * (size[1] as f64 / size[0] as f64).max(1.0));
    eye.scale = (size[1] * ss) as f64 / height;
    eye.dist = shot.fov.map(|f| {
        let (s, c) = det_math::sin_cos(det_math::to_radians(f * 0.5));
        height * 0.5 * c / s
    });
    let at = shot.at.unwrap_or((size[0] as f64 * 0.5, size[1] as f64 * 0.5));
    eye.at = (at.0 * ss as f64, at.1 * ss as f64);

    let weight = |name: &str| {
        let find = |list: &[(String, f64)]| list.iter().find(|m| m.0 == name).map(|m| m.1);
        find(job.morphs).or_else(|| find(&shot.morphs))
    };
    let n = model.parts.len();
    let (mut traits, mut posed, mut normals, mut first) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut pts, mut tris, mut hidden) = (Vec::new(), Vec::new(), Vec::new());
    // Corners of the drawn parts: least and greatest x, then y.
    let mut span = [i32::MAX, i32::MIN, i32::MAX, i32::MIN];
    for (i, p) in model.parts.iter().enumerate() {
        let s = p.surface.as_ref().ok_or("the file was read without surfaces")?;
        let verts = p.posed(weight);
        let moved = matches!(verts, Cow::Owned(_));
        first.push(pts.len() as u32);
        let drawn = !hit(&shot.hide, names(p));
        if drawn || !job.picks.is_empty() {
            for &v in verts.iter() {
                // A hidden part is only needed for picks, which cannot meet what lies behind the camera.
                let c = match eye.corner(v) {
                    Err(_) if !drawn => Corner { x: 0, y: 0, z: 0.0, q: 0.0 },
                    c => c?,
                };
                if drawn {
                    span = [span[0].min(c.x), span[1].max(c.x), span[2].min(c.y), span[3].max(c.y)];
                }
                pts.push(c);
            }
            let base = pts.len() as u32 - verts.len() as u32;
            let list = if drawn { &mut tris } else { &mut hidden };
            let placed = p.tris.iter().map(|t| Tri { part: i as u32, v: t.map(|i| i + base) });
            list.extend(placed.filter(|t| drawn || t.v.iter().all(|&i| pts[i as usize].q > 0.0)));
        }
        // A morph moves the normals by as much as the normals of the plain mesh change.
        normals.push(if moved && drawn {
            let (was, now) = (glb::mesh_normals(&p.verts, &p.tris), glb::mesh_normals(&verts, &p.tris));
            let turned = |((n, was), now): ((&[f32; 3], Vec3), Vec3)| {
                let (a, b) = (glb::unit(was), glb::unit(now));
                let n = [0, 1, 2].map(|i| (n[i] + b[i] - a[i]) as f64);
                glb::unit(Vec3::new(n[0], n[1], n[2]))
            };
            Cow::Owned(s.normals.iter().zip(was).zip(now).map(turned).collect())
        } else {
            Cow::Borrowed(s.normals.as_slice())
        });
        posed.push(verts);
        let image = image_of(model, job, shot, p)?.and_then(images);
        let rule = shade.lines.as_ref().map(|l| l.rules.iter().rev().find(|(list, _)| hit(list, names(p))).map_or(l.rule, |r| r.1));
        let crease = rule.and_then(|r| r.crease).map(|deg| {
            let half = det_math::sin(det_math::to_radians(deg * 0.5));
            (254.0 * half * 254.0 * half) as i32
        });
        let list = |f: fn(&crate::look::Lines) -> &Vec<String>| shade.lines.as_ref().is_some_and(|l| hit(f(l), names(p)));
        // The last entry that names the part and says something about a property decides it.
        let own = |has: &dyn Fn(&Surface) -> bool| shade.materials.iter().rposition(|m| has(m) && hit(&m.names, names(p)));
        let steps = |get: fn(&Surface) -> Option<Step>, all: Option<Step>| own(&|m| get(m).is_some()).map_or(all, |i| get(&shade.materials[i]));
        let depth = |v: Option<f64>| v.map_or(f32::INFINITY, |d| (d / (eye.scale / ss as f64)) as f32);
        traits.push(Traits {
            image,
            base: s.base.map(to_srgb),
            paint: shot.paint.iter().find(|q| hit(&q.parts, names(p))),
            tint: own(&|m| m.tint.is_some()).map_or(0, |i| i as u8 + 1),
            inside: own(&|m| m.inside.is_some()).and_then(|i| shade.materials[i].inside),
            cull: own(&|m| m.cull.is_some()).and_then(|i| shade.materials[i].cull) == Some(true),
            light: own(&|m| m.light.is_some()).and_then(|i| shade.materials[i].light) != Some(false),
            paint_shade: steps(|m| m.paint_shade, shade.paint_shade),
            paint_lit: steps(|m| m.paint_lit, shade.paint_lit),
            unlit: hit(&shade.unlit, names(p)),
            overlay: hit(&shade.overlay, names(p)) || hit(&shot.overlay, names(p)),
            decal: hit(&shade.decal, names(p)) || hit(&shot.decal, names(p)),
            quiet: list(|l| &l.quiet),
            quiet_except: list(|l| &l.quiet_except),
            color_step: rule.and_then(|r| r.color).map_or(i32::MAX, |v| v as i32),
            crease: crease.unwrap_or(i32::MAX),
            depth_step: depth(rule.and_then(|r| r.depth)),
            outer_step: depth(rule.and_then(|r| r.outer)),
            between: list(|l| &l.between),
            strength: rule.map_or(1.0, |r| r.strength as f32),
        });
    }

    // Work only in the window around the figure, aligned to whole pixels.
    let full = size.map(|s| (s * ss) as i64);
    // Lines stand out by half their width, their blur, and the distance over which they are found.
    let out = |s: Stroke| s.width * 0.5 + s.blur * 2.5 + 2.0;
    let pad = shade.lines.as_ref().map_or(0.0, |l| out(l.inner).max(out(l.outer.unwrap_or(l.inner))) + l.depth_reach.unwrap_or(0.0));
    let pad = (pad.max(8.0) * ss as f64).ceil() as i64;
    if tris.is_empty() {
        span = [0; 4];
    }
    let range = |lo: i32, hi: i32, full: i64| {
        let lo = lo as i64 / SUB - pad;
        let hi = hi as i64 / SUB + pad;
        let lo = lo.clamp(0, full) as usize / ss * ss;
        (lo, (hi.clamp(0, full) as usize).next_multiple_of(ss).max(lo + ss).min(full as usize))
    };
    let ((x0, x1), (y0, y1)) = (range(span[0], span[1], full[0]), range(span[2], span[3], full[1]));
    let (x0, y0) = (x0.min(x1 - ss), y0.min(y1 - ss));
    for c in &mut pts {
        c.x -= (x0 as i64 * SUB) as i32;
        c.y -= (y0 as i64 * SUB) as i32;
    }

    let dir = shade.light.as_ref().map(|l| {
        let d = shot.light.unwrap_or(l.direction);
        let v = eye.right * d[0] + eye.up * d[1] - eye.fwd * d[2];
        v * (1.0 / v.dot(v).sqrt().max(1e-12))
    });
    let shadow = match (dir, &shade.light) {
        (Some(d), Some(l)) if l.shadows => {
            let up = if d.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(0.0, 1.0, 0.0) };
            let right = up.cross(d);
            let right = right * (1.0 / right.dot(right).sqrt());
            let half = SHADOW as f64 * 0.5;
            let scale = SHADOW as f64 / (radius * 1.02);
            let sun = Eye { right, up: d.cross(right), fwd: d * -1.0, center: (lo + hi) * 0.5, at: (half, half), scale, dist: None };
            let casts = |p: &Part| !hit(&l.no_shadow, names(p)) && (l.cast.is_empty() || hit(&l.cast, names(p)));
            let casts: Vec<bool> = model.parts.iter().map(casts).collect();
            let mut corners = vec![Corner { x: 0, y: 0, z: 0.0, q: 1.0 }; pts.len()];
            for (i, p) in posed.iter().enumerate() {
                let end = first.get(i + 1).copied().unwrap_or(pts.len() as u32);
                if casts[i] && end > first[i] {
                    for (c, v) in corners[first[i] as usize..end as usize].iter_mut().zip(p.iter()) {
                        *c = sun.corner(*v)?;
                    }
                }
            }
            let mut map = vec![NOTHING; SHADOW * SHADOW];
            bands(&mut map, SHADOW, threads, |y0, band| raster(band, SHADOW, y0, &corners, &tris, 1, &casts, &[]));
            Some(Shadow { eye: sun, map, texel: (1.0 / scale) as f32 })
        }
        _ => None,
    };
    Ok(Stage { parts: &model.parts, traits, posed, normals, first, pts, tris, hidden, eye, light: dir, shadow, window: [x0, y0, x1 - x0, y1 - y0] })
}

#[allow(clippy::too_many_arguments)]
fn draw<'a>(
    job: &RenderJob, model: &'a Model, images: &Images<'a>, shade: &'a Shade, shot: &'a Shot, size: [usize; 2], threads: usize, put: &Put,
) -> Result<Value, String> {
    let ss = shade.samples;
    let st = stage(job, model, images, shade, shot, size, threads)?;
    let [x0, y0, w, h] = st.window;

    // 1. Which triangle is in front: once without the overlays, once for what lies on top.
    let solid: Vec<bool> = st.traits.iter().map(|t| !t.overlay && !t.decal).collect();
    let over: Vec<bool> = solid.iter().map(|s| !s).collect();
    let cull: Vec<bool> = st.traits.iter().map(|t| t.cull).collect();
    let mut near = vec![[NOTHING; 2]; w * h];
    bands(&mut near, w, threads, |y, band| {
        // Overlays are tested against the depth of the solid parts.
        let mut row = vec![NOTHING; band.len()];
        raster(&mut row, w, y, &st.pts, &st.tris, 1, &solid, &cull);
        band.iter_mut().zip(&row).for_each(|(n, r)| n[0] = *r);
        row.iter_mut().for_each(|r| r.id = 0);
        if over.contains(&true) {
            raster(&mut row, w, y, &st.pts, &st.tris, 1, &over, &cull);
        }
        band.iter_mut().zip(&row).for_each(|(n, r)| n[1] = *r);
    });
    let front = |i: usize| if near[i][1].id != 0 { near[i][1] } else { near[i][0] };
    let tri = |id: u32| &st.tris[id as usize - 1];

    // 2. Colour, normal and light of every sample.
    let tints: Vec<[f32; 3]> = std::iter::once(shade.tint).chain(shade.materials.iter().map(|m| m.tint.unwrap_or(shade.tint))).collect();
    let toned = |c: [u8; 3], tint: u8, lit: f32| -> [f32; 3] {
        let t = tints[tint as usize];
        std::array::from_fn(|i| c[i] as f32 * (lit + t[i] * (1.0 - lit)))
    };
    let only_color = job.color;
    let mut looks = vec![Look::default(); if only_color { w * h } else { 0 }];
    bands(&mut looks, w, threads, |y0, band| {
        for (k, out) in band.iter_mut().enumerate() {
            let (x, y) = (k % w, y0 + k / w);
            let [n, o] = near[y * w + x];
            if n.id != 0 {
                let t = tri(n.id);
                let tr = &st.traits[t.part as usize];
                let (wt, back) = st.weights(t, x, y);
                let (lit, masked) = st.lit(shade, t, wt, back);
                out.base = st.base(t, wt, back);
                out.normal = st.normal(t, wt, back).map(|v| (v * 127.0).round() as i8);
                out.lit = (lit * 255.0).round() as u8;
                out.tint = tr.tint;
                out.part = t.part as u16;
                out.flags = SOLID | if tr.unlit { UNLIT } else { 0 } | if masked { MASKED } else { 0 };
            }
            if o.id != 0 {
                let t = tri(o.id);
                let tr = &st.traits[t.part as usize];
                let (wt, back) = st.weights(t, x, y);
                let c = st.base(t, wt, back);
                let c = match (n.id, tr.unlit) {
                    (0, _) => c.map(|v| v as f32 * shade.overlay_outside),
                    (_, true) => c.map(f32::from),
                    _ => toned(c, tr.tint, st.lit(shade, t, wt, back).0),
                };
                out.top = c.map(|v| v.round().clamp(0.0, 255.0) as u8);
                out.flags |= OVER | if tr.decal { UNDER } else { 0 };
            }
        }
    });

    // 3. Lines.
    const OUTER: u8 = 1;
    let mut ink = vec![0u8; if only_color { w * h } else { 0 }];
    let mut outline = Vec::new();
    if let (Some(l), true) = (&shade.lines, only_color) {
        let reach = |px: f64| (px * ss as f64).round() as usize;
        let mask = |f: &(dyn Fn(&Look) -> bool + Sync)| {
            let mut m = vec![0u8; w * h];
            bands(&mut m, w, threads, |y0, band| band.iter_mut().zip(&looks[y0 * w..]).for_each(|(m, v)| *m = if f(v) { 255 } else { 0 }));
            m
        };
        let of = |v: &Look| &st.traits[v.part as usize];
        let quiet = (!l.quiet.is_empty()).then(|| {
            let mut near_quiet = mask(&|v| v.flags & SOLID != 0 && of(v).quiet);
            let mut core = near_quiet.clone();
            widen(&mut near_quiet, w, reach(l.quiet_reach), threads);
            if !l.quiet_except.is_empty() {
                widen(&mut core, w, 1, threads);
                let mut keep = mask(&|v| v.flags & SOLID != 0 && of(v).quiet_except);
                keep.iter_mut().zip(&core).for_each(|(k, c)| *k &= !c);
                widen(&mut keep, w, 1, threads);
                near_quiet.iter_mut().zip(&keep).for_each(|(n, k)| *n &= !k);
            }
            near_quiet
        });
        let apart = l.depth_reach.map(|v| reach(v).max(1));
        let mut masked = mask(&|v| v.flags & MASKED != 0);
        widen(&mut masked, w, reach(l.mask_grow), threads);
        // Perspective cameras store -q, which is even on a flat surface. This is the length per unit of it.
        let length = |z: f32| st.eye.dist.map_or(1.0, |dist| dist as f32 / (z * z));
        bands(&mut ink, w, threads, |y0, band| {
            for (k, out) in band.iter_mut().enumerate() {
                let (x, y) = (k % w, y0 + k / w);
                let i = y * w + x;
                let (a, za) = (&looks[i], near[i][0].z);
                let solid = a.flags & SOLID;
                let right = (x + 1 < w).then(|| i + 1);
                let down = (y + 1 < h).then(|| i + w);
                let others = || right.into_iter().chain(down);
                if others().any(|j| looks[j].flags & SOLID != solid) {
                    *out = OUTER;
                    continue;
                }
                let far = apart.unwrap_or(1);
                // Every distance up to `far` counts: a thin part may lie between here and there.
                let to = |n: usize| [(x >= n).then(|| i - n), (x + n < w).then(|| i + n), (y >= n).then(|| i - n * w), (y + n < h).then(|| i + n * w)];
                let around = || (1..=far).flat_map(to).flatten();
                if solid == 0 && apart.is_some() && around().any(|j| looks[j].flags & SOLID != 0 && of(&looks[j]).outer_step.is_finite()) {
                    *out = OUTER;
                }
                if solid == 0 || masked[i] != 0 || quiet.as_ref().is_some_and(|q| q[i] != 0) {
                    continue;
                }
                let ra = of(a);
                let mut line = others().any(|j| {
                    let b = &looks[j];
                    let rb = of(b);
                    let d: i32 = (0..3).map(|c| (a.normal[c] as i32 - b.normal[c] as i32).pow(2)).sum();
                    spread(a.base, b.base) > ra.color_step.min(rb.color_step) || d > ra.crease.min(rb.crease) || (ra.between && rb.between && a.part != b.part)
                });
                // The depth of a flat surface changes evenly, whatever its slope.
                if ra.outer_step.is_finite() || (!line && ra.depth_step.is_finite()) {
                    let bend = |p: Option<usize>, n: Option<usize>| match (p, n) {
                        (Some(p), Some(n)) if looks[p].flags & looks[n].flags & SOLID != 0 => (near[p][0].z + near[n][0].z - 2.0 * za).abs() * length(za),
                        _ => 0.0,
                    };
                    let bend = if apart.is_some() && around().any(|j| looks[j].flags & SOLID == 0) {
                        f32::INFINITY
                    } else {
                        (1..=far).map(to).map(|[left, right, above, below]| bend(left, right).max(bend(above, below))).fold(0.0, f32::max)
                    };
                    if bend > ra.outer_step {
                        *out = OUTER;
                        continue;
                    }
                    line |= bend > ra.depth_step;
                }
                if line {
                    *out = 255;
                }
            }
        });
        if l.outer.is_some() {
            outline = ink.iter().map(|&v| if v == OUTER { 255 } else { 0 }).collect();
            ink.iter_mut().filter(|v| **v == OUTER).for_each(|v| *v = 0);
        } else {
            ink.iter_mut().filter(|v| **v == OUTER).for_each(|v| *v = 255);
        }
        // A line starts one sample wide, on the left or upper side of an edge.
        let draw = |mask: &mut [u8], s: Stroke| {
            let more = ((s.width * ss as f64).round() as usize).max(1) - 1;
            spread_out(mask, w, more / 2, more - more / 2, threads);
            blur(mask, w, s.blur * ss as f64, threads);
        };
        draw(&mut ink, l.inner);
        draw(&mut outline, l.outer.unwrap_or(l.inner));
    }

    // 4. Pictures: the window is scaled down and put on the background.
    let (px, py, pw) = (x0 / ss, y0 / ss, w / ss);
    let compose = |bg: [u8; 3], f: &(dyn Fn(usize, usize) -> [u8; 3] + Sync)| {
        let mut small = vec![[0u8; 3]; pw * (h / ss)];
        bands(&mut small, pw, threads, |y0, band| {
            for (k, out) in band.iter_mut().enumerate() {
                *out = f(k % pw, y0 + k / pw);
            }
        });
        let mut rgb: Vec<u8> = bg.iter().copied().cycle().take(size[0] * size[1] * 3).collect();
        for (y, row) in small.chunks(pw).enumerate() {
            let at = ((py + y) * size[0] + px) * 3;
            rgb[at..at + pw * 3].copy_from_slice(row.as_flattened());
        }
        encode_png_rgb(size[0] as u32, size[1] as u32, &rgb)
    };
    let mean = |x: usize, y: usize, f: &dyn Fn(usize) -> [f32; 3]| -> [u8; 3] {
        let mut sum = [0.0f32; 3];
        for sy in 0..ss {
            for sx in 0..ss {
                let c = f((y * ss + sy) * w + x * ss + sx);
                (0..3).for_each(|i| sum[i] += c[i]);
            }
        }
        sum.map(|v| (v / (ss * ss) as f32).round().clamp(0.0, 255.0) as u8)
    };
    if job.color {
        let (bg, line) = (shade.background.map(f32::from), shade.lines.as_ref().map_or(([0.0; 3], 0.0, 0.0), |l| (l.color.map(f32::from), l.inner.opacity, l.outer.unwrap_or(l.inner).opacity)));
        let sample = |i: usize| {
            let v = &looks[i];
            let c = match v.flags & (SOLID | UNLIT | OVER) {
                f if f & OVER != 0 => v.top.map(f32::from),
                0 => bg,
                SOLID => toned(v.base, v.tint, v.lit as f32 / 255.0),
                _ => v.base.map(f32::from),
            };
            if v.flags & (OVER | UNDER) == OVER {
                return c;
            }
            let strength = if v.flags & SOLID != 0 { st.traits[v.part as usize].strength } else { 1.0 };
            let outer = outline.get(i).map_or(0.0, |&v| v as f32 / 255.0 * line.2);
            let e = outer.max(ink[i] as f32 / 255.0 * line.1) * strength;
            std::array::from_fn(|k| c[k] * (1.0 - e) + line.0[k] * e)
        };
        put(&shot.name, "color", compose(shade.background, &|x, y| mean(x, y, &sample)))?;
    }
    // The sample that stands for a whole pixel.
    let middle = |x: usize, y: usize| (x * ss + ss / 2, y * ss + ss / 2);
    let view_normal = |n: [f32; 3]| {
        let n = Vec3::new(n[0] as f64, n[1] as f64, n[2] as f64);
        [n.dot(st.eye.right) as f32, n.dot(st.eye.up) as f32, -n.dot(st.eye.fwd) as f32]
    };
    for kind in job.aux {
        let png = match kind.as_str() {
            "id" => compose([0; 3], &|x, y| {
                let (x, y) = middle(x, y);
                let n = front(y * w + x);
                if n.id == 0 { [0; 3] } else { id_color(tri(n.id).part as usize) }
            }),
            "depth" => {
                let z = (0..w * h).map(front).filter(|n| n.id != 0).fold((f32::INFINITY, f32::NEG_INFINITY), |a, n| (a.0.min(n.z), a.1.max(n.z)));
                let span = (z.1 - z.0).max(1e-12);
                compose([0; 3], &|x, y| {
                    let (x, y) = middle(x, y);
                    let n = front(y * w + x);
                    if n.id == 0 { [0; 3] } else { [(255.0 - 215.0 * (n.z - z.0) / span).round() as u8; 3] }
                })
            }
            _ => compose(if kind == "normal" { [128; 3] } else { shade.background }, &|x, y| {
                mean(x, y, &|i| {
                    let n = front(i);
                    if n.id == 0 {
                        return if kind == "normal" { [128.0; 3] } else { shade.background.map(f32::from) };
                    }
                    let t = tri(n.id);
                    let (wt, back) = st.weights(t, i % w, i / w);
                    match kind.as_str() {
                        "base" => st.base(t, wt, back).map(f32::from),
                        "paint" => st.color(t, wt).map_or([0.0; 3], |c| [c[0], c[1], c[2]].map(|v| v.clamp(0.0, 1.0) * 255.0)),
                        "normal" => view_normal(st.normal(t, wt, back)).map(|v| (v * 0.5 + 0.5) * 255.0),
                        _ => {
                            // A key light from the upper left and a weak fill from the right.
                            let n = view_normal(st.normal(t, wt, back));
                            let key = (-0.45 * n[0] + 0.55 * n[1] + 0.70 * n[2]).max(0.0);
                            let fill = (0.80 * n[0] + 0.10 * n[1] + 0.59 * n[2]).max(0.0);
                            let v = 50.0 + 150.0 * key + 30.0 * fill;
                            [v, v * 0.985, v * 0.96]
                        }
                    }
                })
            }),
        };
        put(&shot.name, kind, png)?;
    }

    let covered = (0..w * h).filter(|&i| front(i).id != 0).count();
    let mut json = json!({ "name": shot.name, "covered": covered / (ss * ss) });
    if !job.picks.is_empty() {
        let round = |v: f64| (v * 1e6).round() / 1e6;
        let about = |t: &Tri, wt: [f32; 3], back: bool, behind: f64| {
            let p = &st.parts[t.part as usize];
            let at = st.point(t, wt);
            let [a, b, c] = st.local(t).map(|i| p.verts[i]);
            let rest = a * wt[0] as f64 + b * wt[1] as f64 + c * wt[2] as f64;
            let [r, g, b] = st.base(t, wt, back);
            let mut o = json!({
                "part": t.part, "node": &*p.node, "material": &*p.material, "behind": round(behind),
                "point": [round(at.x), round(at.y), round(at.z)], "rest": [round(rest.x), round(rest.y), round(rest.z)],
                "normal": st.normal(t, wt, back).map(|v| round(v as f64)), "color": format!("#{r:02x}{g:02x}{b:02x}"),
            });
            if let Some(c) = st.color(t, wt) {
                o["paint"] = json!(c.map(|v| round(v as f64)));
            }
            if let Some(uv) = st.uv(t, wt) {
                o["uv"] = json!(uv.map(|v| round(v as f64)));
            }
            o
        };
        let picks = job.picks.iter().map(|&(x, y)| {
            let (sx, sy) = middle(x, y);
            let (sx, sy) = (sx as i64 - x0 as i64, sy as i64 - y0 as i64);
            let inside = (0..w as i64).contains(&sx) && (0..h as i64).contains(&sy);
            let shown = inside.then(|| front(sy as usize * w + sx as usize).id).filter(|id| *id != 0).map(|id| id - 1);
            let (hits, hidden) = (st.through(&st.tris, sx, sy, shown), st.through(&st.hidden, sx, sy, None));
            let nearest = hits.first().or(hidden.first()).map_or(0.0, |h| h.3);
            let list = |tris: &[Tri], hits: &[Through], least: f64| {
                hits.iter().map(|h| about(&tris[h.0 as usize], h.1, h.2, (h.3 - nearest).max(least))).collect::<Vec<_>>()
            };
            json!({ "px": [x, y], "hits": list(&st.tris, &hits, 0.0), "hidden": list(&st.hidden, &hidden, f64::MIN) })
        });
        json["picks"] = json!(picks.collect::<Vec<_>>());
    }
    Ok(json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_know_how_many_views_show_them() {
        assert_eq!(users(&[vec![0, 2], vec![2], vec![], vec![2, 3]], 5), [1, 0, 3, 1, 0]);
    }

    /// Views share the memory for samples and for textures, whatever the number of threads.
    #[test]
    fn views_wait_when_memory_is_short() {
        let k = 1024usize;
        let small = vec![0; 24];
        assert_eq!(at_once(4 * k * k, 8, 0, &small), Ok(8), "ordinary pictures use every thread");
        assert_eq!(at_once(4 * k * k, 8, 0, &small[..3]), Ok(3));
        // 64 million samples of 40 bytes, and shadow maps of 32 MiB each.
        assert_eq!(at_once(16 * k * k, 8, 0, &small), Ok(3));
        assert_eq!(at_once(64 * k * k, 8, 0, &small), Ok(1), "one view is always drawn");
        // Sixteen textures of 4096 x 4096 fit at the same time.
        let big = 16 * k * k;
        assert_eq!(at_once(k * k, 20, 0, &[big; 24]), Ok(16));
        assert_eq!(at_once(k * k, 20, 12 * big, &[big; 24]), Ok(4));
        assert_eq!(at_once(k * k, 20, 0, &[big, big, big, 15 * big]), Ok(2), "the largest ones may meet");
        assert_eq!(at_once(k * k, 20, 16 * big, &small), Ok(20));
        for (kept, own) in [(16 * big, big), (17 * big, 0), (0, 17 * big), (usize::MAX, usize::MAX)] {
            let e = at_once(k * k, 20, kept, &[own; 2]).unwrap_err();
            assert!(e.contains("--only") && e.contains("smaller"), "{e}");
        }
    }
}

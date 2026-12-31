//! Orthographic region-ID raster: no lighting, no anti-aliasing, pixel centres, top-left fill rule.
//!
//! Screen coordinates are snapped to 1/256 pixel and edge functions are evaluated in integers, so
//! triangles that share an edge never overlap or leave a gap, and every platform gets the same pixels.

use mmcad_core::{det_math, math::Vec3};
use std::ops::RangeInclusive;

const MAX_VISITS: u64 = 8_000_000_000;
/// Fixed cost of a triangle in pixel visits.
const TRIANGLE_VISITS: u64 = 8;

const SUB: i64 = 256;
/// Largest snapped coordinate; keeps every edge function inside `i64`.
const FAR: f64 = (1i64 << 30) as f64;

pub struct Camera {
    pub right: Vec3,
    pub up: Vec3,
    pub fwd: Vec3,
    pub center: Vec3,
    /// Pixels per model unit.
    pub scale: f64,
    /// Image width and height in pixels.
    pub size: usize,
}

impl Camera {
    /// `yaw = 0` looks at the front (camera at -Y) and `yaw = 90` at the right side (camera at +X).
    /// Positive `pitch` raises the camera; positive `roll` turns the picture clockwise.
    pub fn new(yaw: f64, pitch: f64, roll: f64, center: Vec3, scale: f64, size: usize) -> Self {
        let (sy, cy) = det_math::sin_cos(det_math::to_radians(yaw));
        let (sp, cp) = det_math::sin_cos(det_math::to_radians(pitch));
        let (sr, cr) = det_math::sin_cos(det_math::to_radians(roll));
        let fwd = Vec3::new(-sy * cp, cy * cp, -sp);
        let right = Vec3::new(cy, sy, 0.0);
        let up = Vec3::new(-sy * sp, cy * sp, cp);
        Self { right: right * cr + up * sr, up: up * cr - right * sr, fwd, center, scale, size }
    }

    /// Pixel position (x right, y down) and depth (smaller is nearer).
    fn project(&self, p: Vec3) -> (f64, f64, f64) {
        let d = p - self.center;
        let half = self.size as f64 * 0.5;
        (half + d.dot(self.right) * self.scale, half - d.dot(self.up) * self.scale, d.dot(self.fwd))
    }
}

/// Upper bound for the work of one run, counted in pixel visits, so that no input can keep the
/// tool busy without end.
pub struct Budget {
    left: u64,
}

impl Budget {
    pub fn new() -> Self {
        Self { left: MAX_VISITS }
    }

    pub fn spend(&mut self, visits: u64) -> Result<(), String> {
        self.left = self.left.checked_sub(visits).ok_or_else(|| {
            format!("the run needs more than {MAX_VISITS} pixel visits; use fewer views, a smaller 'size' or a simpler model")
        })?;
        Ok(())
    }
}

/// Label image: 0 is empty, other values are region labels.
pub struct Canvas {
    pub size: usize,
    pub labels: Vec<u8>,
    /// Part of the model lies outside the image.
    pub clipped: bool,
    depth: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Corner {
    x: i64,
    y: i64,
    z: f64,
}

/// Twice the signed area of `a b p`; positive when `p` is on the inner side of a positive triangle.
fn edge(a: Corner, b: Corner, x: i64, y: i64) -> i64 {
    (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x)
}

/// A pixel centre exactly on an edge belongs to the triangle only for top and left edges.
fn owns_edge(a: Corner, b: Corner) -> bool {
    b.y < a.y || (b.y == a.y && b.x > a.x)
}

impl Canvas {
    pub fn new(size: usize) -> Self {
        Self { size, labels: vec![0; size * size], clipped: false, depth: vec![f64::INFINITY; size * size] }
    }

    /// Snapped corners, and whether each lies outside the image.
    fn project(&self, cam: &Camera, verts: &[Vec3]) -> Result<Vec<(Corner, bool)>, String> {
        let max = (self.size as i64 * SUB) as f64;
        let corner = |&v: &Vec3| {
            let (x, y, z) = cam.project(v);
            let (x, y) = ((x * SUB as f64).round(), (y * SUB as f64).round());
            // Written so that NaN is rejected as well.
            if !(x.abs() <= FAR && y.abs() <= FAR && z.is_finite()) {
                return Err("geometry lies far outside the reference frame; check the units of both files".into());
            }
            Ok((Corner { x: x as i64, y: y as i64, z }, x < 0.0 || y < 0.0 || x > max || y > max))
        };
        verts.iter().map(corner).collect()
    }

    /// Pixel visits that drawing these triangles takes.
    pub fn visits(&self, cam: &Camera, verts: &[Vec3], tris: &[[u32; 3]]) -> Result<u64, String> {
        let pts = self.project(cam, verts)?;
        let cost = |t: &[u32; 3]| {
            let [a, b, c] = t.map(|i| pts[i as usize].0);
            let (x, y) = self.pixels(a, b, c);
            TRIANGLE_VISITS + x.count() as u64 * y.count() as u64
        };
        Ok(tris.iter().map(cost).sum())
    }

    pub fn draw(&mut self, cam: &Camera, verts: &[Vec3], tris: &[[u32; 3]], label: u8) -> Result<(), String> {
        let pts = self.project(cam, verts)?;
        for t in tris {
            let [a, b, c] = t.map(|i| pts[i as usize]);
            self.clipped |= a.1 || b.1 || c.1;
            self.triangle(a.0, b.0, c.0, label);
        }
        Ok(())
    }

    /// Columns and rows of the image whose pixel centres can lie inside the triangle.
    fn pixels(&self, a: Corner, b: Corner, c: Corner) -> (RangeInclusive<i64>, RangeInclusive<i64>) {
        let last = self.size as i64 - 1;
        let first_px = |lo: i64| (lo - SUB / 2 + SUB - 1).div_euclid(SUB).max(0);
        let last_px = |hi: i64| (hi - SUB / 2).div_euclid(SUB).min(last);
        let range = |a: i64, b: i64, c: i64| first_px(a.min(b).min(c))..=last_px(a.max(b).max(c));
        (range(a.x, b.x, c.x), range(a.y, b.y, c.y))
    }

    /// Image borders that the figure touches: left, right, top, bottom.
    pub fn borders(&self) -> [bool; 4] {
        let n = self.size;
        let any = |at: &dyn Fn(usize) -> usize| (0..n).any(|i| self.labels[at(i)] != 0);
        [any(&|i| i * n), any(&|i| i * n + n - 1), any(&|i| i), any(&|i| (n - 1) * n + i)]
    }

    fn triangle(&mut self, a: Corner, mut b: Corner, mut c: Corner, label: u8) {
        let mut area = edge(a, b, c.x, c.y);
        if area == 0 {
            return;
        }
        if area < 0 {
            std::mem::swap(&mut b, &mut c);
            area = -area;
        }
        let (cols, rows) = self.pixels(a, b, c);
        let min = |p: Corner, q: Corner| if owns_edge(p, q) { 0 } else { 1 };
        let (ma, mb, mc) = (min(b, c), min(c, a), min(a, b));
        for py in rows {
            for px in cols.clone() {
                let (x, y) = (px * SUB + SUB / 2, py * SUB + SUB / 2);
                let (wa, wb, wc) = (edge(b, c, x, y), edge(c, a, x, y), edge(a, b, x, y));
                if wa < ma || wb < mb || wc < mc {
                    continue;
                }
                let z = (wa as f64 * a.z + wb as f64 * b.z + wc as f64 * c.z) / area as f64;
                let i = py as usize * self.size + px as usize;
                // Equal depth goes to the lower label, so triangle order never matters.
                if z < self.depth[i] || (z == self.depth[i] && label < self.labels[i]) {
                    self.depth[i] = z;
                    self.labels[i] = label;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn front(size: usize) -> Camera {
        Camera::new(0.0, 0.0, 0.0, Vec3::new(0.0, 0.0, 0.0), 1.0, size)
    }

    /// Triangles around a shared vertex, with edges through pixel centres: every pixel of the
    /// square is drawn exactly once, whatever the winding.
    #[test]
    fn shared_edges_are_drawn_exactly_once() {
        let n = 32;
        let at = |x: f64, z: f64| Vec3::new(x, 0.0, z);
        for hub in [at(0.0, 0.0), at(0.5, 0.5), at(-3.5, 2.5), at(4.3, -5.7)] {
            let ring = [at(-8.5, -8.5), at(0.5, -8.5), at(8.5, -8.5), at(8.5, 8.5), at(-2.5, 8.5), at(-8.5, 8.5)];
            let mut count = vec![0; n * n];
            for k in 0..ring.len() {
                let mut c = Canvas::new(n);
                let tri = if k % 2 == 0 { [0, 1, 2] } else { [0, 2, 1] };
                c.draw(&front(n), &[hub, ring[k], ring[(k + 1) % ring.len()]], &[tri], 1).unwrap();
                count.iter_mut().zip(&c.labels).for_each(|(n, &l)| *n += l as usize);
            }
            assert!(count.iter().all(|&c| c <= 1), "a pixel was drawn twice (hub {hub:?})");
            assert_eq!(count.iter().sum::<usize>(), 17 * 17, "hub {hub:?}");
        }
    }

    #[test]
    fn equal_depth_does_not_depend_on_order() {
        let quad = [Vec3::new(-5.0, 0.0, -5.0), Vec3::new(5.0, 0.0, -5.0), Vec3::new(5.0, 0.0, 5.0)];
        let draw = |order: [u8; 2]| {
            let mut c = Canvas::new(16);
            for l in order {
                c.draw(&front(16), &quad, &[[0, 1, 2]], l).unwrap();
            }
            c.labels
        };
        assert_eq!(draw([1, 2]), draw([2, 1]));
    }
}

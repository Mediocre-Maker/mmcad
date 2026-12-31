//! Orthographic region-ID raster: no lighting, no anti-aliasing, pixel centres, top-left fill rule.
//!
//! Screen coordinates are snapped to 1/256 pixel and edge functions are evaluated in integers, so
//! triangles that share an edge never overlap or leave a gap, and every platform gets the same pixels.

use mmcad_core::{det_math, math::Vec3};
use std::ops::RangeInclusive;

/// 0 is empty, other values name a region or a material.
pub type Label = u16;

/// Fixed cost of a triangle, and of each image row it reaches, in pixel visits.
const TRIANGLE_VISITS: u64 = 8;
const ROW_VISITS: u64 = 4;

const SUB: i64 = 256;
/// Largest snapped coordinate; keeps every edge function inside `i64`.
const FAR: f64 = (1i64 << 30) as f64;

pub struct Camera {
    pub right: Vec3,
    pub up: Vec3,
    pub fwd: Vec3,
    /// Point of the model that is shown at the pixel position `at`.
    pub center: Vec3,
    pub at: (f64, f64),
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
        let half = size as f64 * 0.5;
        Self { right: right * cr + up * sr, up: up * cr - right * sr, fwd, center, at: (half, half), scale, size }
    }

    /// Pixel position (x right, y down) and depth (smaller is nearer).
    fn project(&self, p: Vec3) -> (f64, f64, f64) {
        let d = p - self.center;
        (self.at.0 + d.dot(self.right) * self.scale, self.at.1 - d.dot(self.up) * self.scale, d.dot(self.fwd))
    }

    /// Snapped corners, and whether each lies outside the image.
    fn corners(&self, verts: &[Vec3]) -> Result<Vec<(Corner, bool)>, String> {
        let max = (self.size as i64 * SUB) as f64;
        let corner = |&v: &Vec3| {
            let (x, y, z) = self.project(v);
            let (x, y) = ((x * SUB as f64).round(), (y * SUB as f64).round());
            // Written so that NaN is rejected as well.
            if !(x.abs() <= FAR && y.abs() <= FAR && z.is_finite()) {
                return Err("geometry lies far outside the reference frame; check the units of both files".into());
            }
            Ok((Corner { x: x as i64, y: y as i64, z }, x < 0.0 || y < 0.0 || x > max || y > max))
        };
        verts.iter().map(corner).collect()
    }

    /// Pixel visits that drawing these triangles takes: every row they reach and the pixels they cover.
    pub fn visits(&self, verts: &[Vec3], tris: &[[u32; 3]]) -> Result<u64, String> {
        let pts = self.corners(verts)?;
        let cost = |t: &[u32; 3]| {
            let [a, b, c] = t.map(|i| pts[i as usize].0);
            let (cols, rows) = self.pixels(a, b, c);
            let (w, h) = (cols.count() as u64, rows.count() as u64);
            let covered = edge(a, b, c.x, c.y).unsigned_abs() / (2 * SUB * SUB) as u64;
            TRIANGLE_VISITS + h * ROW_VISITS + (covered + h).min(w * h)
        };
        Ok(tris.iter().map(cost).sum())
    }

    /// Columns and rows whose pixel centres can lie inside the triangle, in the image and in the
    /// ring of one pixel around it (-1 and `size`).
    fn pixels(&self, a: Corner, b: Corner, c: Corner) -> (RangeInclusive<i64>, RangeInclusive<i64>) {
        let ring = self.size as i64;
        let first_px = |lo: i64| (lo - SUB / 2 + SUB - 1).div_euclid(SUB).max(-1);
        let last_px = |hi: i64| (hi - SUB / 2).div_euclid(SUB).min(ring);
        let range = |a: i64, b: i64, c: i64| first_px(a.min(b).min(c))..=last_px(a.max(b).max(c));
        (range(a.x, b.x, c.x), range(a.y, b.y, c.y))
    }
}

/// Upper bound for the work of one run, counted in pixel visits, so that no input can keep the
/// tool busy without end.
pub struct Budget {
    left: u64,
    refusal: &'static str,
}

impl Budget {
    pub fn new(visits: u64, refusal: &'static str) -> Self {
        Self { left: visits, refusal }
    }

    pub fn spend(&mut self, visits: u64) -> Result<(), String> {
        self.left = self.left.checked_sub(visits).ok_or(self.refusal)?;
        Ok(())
    }
}

/// Label image with the depth of each pixel.
pub struct Canvas {
    pub size: usize,
    pub labels: Vec<Label>,
    /// Part of the model lies outside the image.
    pub clipped: bool,
    /// Where the figure crosses the borders left, right, top and bottom: one entry per row or column.
    /// It does so when it covers a pixel of the ring around the image; touching the border from
    /// inside is not enough.
    crosses: [Vec<bool>; 4],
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
        let depth = vec![f64::INFINITY; size * size];
        Self { size, labels: vec![0; size * size], clipped: false, crosses: [0; 4].map(|_| vec![false; size]), depth }
    }

    /// A finished label image. A picture says nothing about what lies outside of it, so a figure
    /// that touches a border counts as crossing it.
    pub fn from_labels(size: usize, labels: Vec<Label>) -> Self {
        let along = |at: &dyn Fn(usize) -> usize| (0..size).map(|i| labels[at(i)] != 0).collect::<Vec<_>>();
        let last = size - 1;
        let crosses = [along(&|i| i * size), along(&|i| i * size + last), along(&|i| i), along(&|i| last * size + i)];
        Self { size, clipped: crosses.iter().flatten().any(|c| *c), labels, crosses, depth: Vec::new() }
    }

    /// Without the depth, which only drawing needs and which takes most of the memory.
    pub fn finished(self) -> Self {
        Self { depth: Vec::new(), ..self }
    }

    /// Borders of the image that the figure crosses within this window: left, right, top, bottom.
    pub fn crossed(&self, [x0, y0, x1, y1]: [usize; 4]) -> [bool; 4] {
        let seen = [(x0 == 0, y0..y1), (x1 == self.size, y0..y1), (y0 == 0, x0..x1), (y1 == self.size, x0..x1)];
        let mut sides = seen.into_iter().zip(&self.crosses);
        [0; 4].map(|_| sides.next().is_some_and(|((at_border, part), crosses)| at_border && crosses[part].contains(&true)))
    }

    pub fn draw(&mut self, cam: &Camera, verts: &[Vec3], tris: &[[u32; 3]], label: Label) -> Result<(), String> {
        let pts = cam.corners(verts)?;
        for t in tris {
            let [a, b, c] = t.map(|i| pts[i as usize]);
            self.clipped |= a.1 || b.1 || c.1;
            self.triangle(cam, a.0, b.0, c.0, label);
        }
        Ok(())
    }

    fn triangle(&mut self, cam: &Camera, a: Corner, mut b: Corner, mut c: Corner, label: Label) {
        let mut area = edge(a, b, c.x, c.y);
        if area == 0 {
            return;
        }
        if area < 0 {
            std::mem::swap(&mut b, &mut c);
            area = -area;
        }
        let (cols, rows) = cam.pixels(a, b, c);
        // Edge function, its change from one pixel to the next, and the least value that is inside.
        let edges = [(b, c), (c, a), (a, b)].map(|(p, q)| (p, q, (p.y - q.y) * SUB, i64::from(!owns_edge(p, q))));
        let ring = self.size as i64;
        for py in rows {
            let y = py * SUB + SUB / 2;
            let (mut from, mut to) = (*cols.start(), *cols.end());
            let mut w = edges.map(|(p, q, ..)| edge(p, q, SUB / 2, y));
            for (&(_, _, step, least), &at0) in edges.iter().zip(&w) {
                match step {
                    0 if at0 < least => to = -2,
                    0 => {}
                    1.. => from = from.max(-(at0 - least).div_euclid(step)),
                    _ => to = to.min((at0 - least).div_euclid(-step)),
                }
            }
            if from > to {
                continue;
            }
            if py < 0 || py == ring {
                if from < ring && to >= 0 {
                    let part = from.max(0) as usize..=to.min(ring - 1) as usize;
                    self.crosses[2 + usize::from(py == ring)][part].fill(true);
                }
                continue;
            }
            self.crosses[0][py as usize] |= from < 0;
            self.crosses[1][py as usize] |= to == ring;
            let (from, to) = (from.max(0), to.min(ring - 1));
            for (w, (_, _, step, _)) in w.iter_mut().zip(&edges) {
                *w += step * from;
            }
            for px in from..=to {
                let z = (w[0] as f64 * a.z + w[1] as f64 * b.z + w[2] as f64 * c.z) / area as f64;
                let i = py as usize * self.size + px as usize;
                // Equal depth goes to the lower label, so triangle order never matters.
                if z < self.depth[i] || (z == self.depth[i] && label < self.labels[i]) {
                    self.depth[i] = z;
                    self.labels[i] = label;
                }
                for (w, (_, _, step, _)) in w.iter_mut().zip(&edges) {
                    *w += step;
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
        let draw = |order: [Label; 2]| {
            let mut c = Canvas::new(16);
            for l in order {
                c.draw(&front(16), &quad, &[[0, 1, 2]], l).unwrap();
            }
            c.labels
        };
        assert_eq!(draw([1, 2]), draw([2, 1]));
    }
}

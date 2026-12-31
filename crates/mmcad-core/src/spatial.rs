//! Spatial constraint & geometric inspection queries for LLM agents:
//! - `clearance(a, b)`: exact 3D minimum surface distance + collision/overlap detection
//! - `section_z(mesh, z)`: exact 2D horizontal cross-section area, perimeter, loop count, and bounds
//! - `align_mesh` & `place_on_mesh`: relational placement eliminating manual offset arithmetic.

use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
pub(crate) struct BvhNode {
    pub(crate) aabb: Aabb,
    pub(crate) left: u32,  // leaf: start in indices; internal: left child node idx
    pub(crate) right: u32, // internal: right child node idx
    pub(crate) count: u32, // > 0 => leaf
}

/// Non-generic flat binary AABB-BVH shared across boolean, invariant, and DFM queries.
pub(crate) struct AabbBvh {
    pub(crate) nodes: Vec<BvhNode>,
    pub(crate) indices: Vec<u32>,
    pub(crate) root_aabb: Aabb,
}

impl AabbBvh {
    pub(crate) fn build(aabbs: &[Aabb]) -> Self {
        let n = aabbs.len();
        if n == 0 {
            return Self {
                nodes: Vec::new(),
                indices: Vec::new(),
                root_aabb: Aabb::empty(),
            };
        }
        let mut indices: Vec<u32> = (0..n as u32).collect();
        let mut nodes = Vec::with_capacity(n + 4);
        Self::build_rec(aabbs, &mut indices, &mut nodes, 0, n);
        let root_aabb = nodes[0].aabb;
        Self {
            nodes,
            indices,
            root_aabb,
        }
    }

    fn build_rec(
        aabbs: &[Aabb],
        indices: &mut [u32],
        nodes: &mut Vec<BvhNode>,
        start: usize,
        end: usize,
    ) -> u32 {
        let mut aabb = Aabb::empty();
        let mut cmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut cmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &idx in &indices[start..end] {
            let bb = aabbs[idx as usize];
            aabb.min = aabb.min.min(bb.min);
            aabb.max = aabb.max.max(bb.max);
            let c = bb.center();
            cmin = cmin.min(c);
            cmax = cmax.max(c);
        }
        let count = end - start;
        let node_idx = nodes.len() as u32;
        nodes.push(BvhNode {
            aabb,
            left: start as u32,
            right: 0,
            count: count as u32,
        });
        if count <= 4 {
            return node_idx;
        }
        let ext = cmax - cmin;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let split_val = match axis {
            0 => 0.5 * (cmin.x + cmax.x),
            1 => 0.5 * (cmin.y + cmax.y),
            _ => 0.5 * (cmin.z + cmax.z),
        };
        let mut mid = start;
        for i in start..end {
            let c = aabbs[indices[i] as usize].center();
            let cv = match axis {
                0 => c.x,
                1 => c.y,
                _ => c.z,
            };
            if cv < split_val {
                indices.swap(i, mid);
                mid += 1;
            }
        }
        if mid == start || mid == end {
            mid = start + count / 2;
        }
        let left = Self::build_rec(aabbs, indices, nodes, start, mid);
        let right = Self::build_rec(aabbs, indices, nodes, mid, end);
        nodes[node_idx as usize].left = left;
        nodes[node_idx as usize].right = right;
        nodes[node_idx as usize].count = 0;
        node_idx
    }

    pub(crate) fn query_aabb(&self, query: &Aabb, eps: f64, max_hits: usize, out: &mut Vec<u32>) {
        out.clear();
        if self.nodes.is_empty() || max_hits == 0 || !self.root_aabb.overlaps(query, eps) {
            return;
        }
        let mut stack: SmallVec<[u32; 64]> = SmallVec::new();
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if !node.aabb.overlaps(query, eps) {
                continue;
            }
            if node.count > 0 {
                let s = node.left as usize;
                let e = s + node.count as usize;
                let take = (e - s).min(max_hits - out.len());
                out.extend_from_slice(&self.indices[s..s + take]);
                if out.len() >= max_hits {
                    return;
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
    }

    pub(crate) fn has_overlapping_other(&self, aabbs: &[Aabb], self_idx: usize, eps: f64) -> bool {
        if self.nodes.is_empty() || self_idx >= aabbs.len() {
            return false;
        }
        let query = &aabbs[self_idx];
        if !self.root_aabb.overlaps(query, eps) {
            return false;
        }
        let mut stack: SmallVec<[u32; 64]> = SmallVec::new();
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if !node.aabb.overlaps(query, eps) {
                continue;
            }
            if node.count > 0 {
                let s = node.left as usize;
                let e = s + node.count as usize;
                for &idx_u32 in &self.indices[s..e] {
                    let idx = idx_u32 as usize;
                    if idx != self_idx && aabbs[idx].overlaps(query, eps) {
                        return true;
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        false
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearanceReport {
    pub min_distance: f64,
    pub intersecting: bool,
    pub closest_a: [f64; 3],
    pub closest_b: [f64; 3],
    pub aabb_gap: [f64; 3],
}

impl ClearanceReport {
    pub fn summary(&self, a_name: &str, b_name: &str) -> String {
        if self.intersecting {
            format!(
                "clearance({a_name}, {b_name}): INTERSECTING (min_dist=0.0000, aabb_gap=[{:.3},{:.3},{:.3}])",
                self.aabb_gap[0], self.aabb_gap[1], self.aabb_gap[2]
            )
        } else {
            format!(
                "clearance({a_name}, {b_name}): CLEAR min_dist={:.4} closest_a=[{:.3},{:.3},{:.3}] closest_b=[{:.3},{:.3},{:.3}]",
                self.min_distance,
                self.closest_a[0], self.closest_a[1], self.closest_a[2],
                self.closest_b[0], self.closest_b[1], self.closest_b[2],
            )
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionReport {
    pub z: f64,
    pub area: f64,
    pub perimeter: f64,
    pub loops: usize,
    pub bbox_min: [f64; 2],
    pub bbox_max: [f64; 2],
    pub size: [f64; 2],
}

impl SectionReport {
    pub fn summary(&self, name: &str) -> String {
        format!(
            "section({name}, z={:.3}): loops={} area={:.4} perim={:.4} xy=[{:.3},{:.3}]..[{:.3},{:.3}] size=[{:.3},{:.3}]",
            self.z,
            self.loops,
            self.area,
            self.perimeter,
            self.bbox_min[0], self.bbox_min[1],
            self.bbox_max[0], self.bbox_max[1],
            self.size[0], self.size[1],
        )
    }
}

struct FastTri {
    v: [Vec3; 3],
    aabb: Aabb,
}

fn mesh_tris(m: &PolyMesh) -> Vec<FastTri> {
    let mut out = Vec::with_capacity(m.faces.len() * 2);
    for fi in 0..m.faces.len() {
        for [a, b, c] in m.triangulate_face(fi) {
            let va = m.verts[a];
            let vb = m.verts[b];
            let vc = m.verts[c];
            out.push(FastTri {
                v: [va, vb, vc],
                aabb: Aabb {
                    min: va.min(vb).min(vc),
                    max: va.max(vb).max(vc),
                },
            });
        }
    }
    out
}

#[inline]
fn aabb_dist_sq(a: &Aabb, b: &Aabb) -> f64 {
    let dx = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
    let dy = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
    let dz = (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

/// Closest point on triangle `(a, b, c)` to point `p` (Ericson, Real-Time Collision Detection).
#[inline]
fn closest_pt_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Closest pair of points between segments `(p1, q1)` and `(p2, q2)`.
#[inline]
fn closest_pts_seg_seg(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.len_sq();
    let e = d2.len_sq();
    let f = d2.dot(r);
    let (s, t) = if a <= 1e-14 && e <= 1e-14 {
        (0.0, 0.0)
    } else if a <= 1e-14 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-14 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-14 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

/// A transverse segment can pierce the interior of a face with every vertex
/// and edge pair still a positive distance apart. Coplanar contact is already
/// covered by the vertex/face and edge/edge distance tests below.
fn piercing_point(edges: &[Vec3; 3], face: &[Vec3; 3]) -> Option<Vec3> {
    let normal = (face[1] - face[0]).cross(face[2] - face[0]);
    let heights = edges.map(|p| (p - face[0]).dot(normal));
    for i in 0..3 {
        let j = (i + 1) % 3;
        let (a, b) = (heights[i], heights[j]);
        if a == b || a.min(b) > 0.0 || a.max(b) < 0.0 {
            continue;
        }
        let p = edges[i].lerp(edges[j], a / (a - b));
        let inside = (0..3).all(|k| {
            let edge = face[(k + 1) % 3] - face[k];
            edge.cross(p - face[k]).dot(normal) >= 0.0
        });
        if inside {
            return Some(p);
        }
    }
    None
}

#[inline]
fn tri_tri_closest(t1: &[Vec3; 3], t2: &[Vec3; 3]) -> (f64, Vec3, Vec3) {
    let mut best_d2 = f64::INFINITY;
    let mut best_a = t1[0];
    let mut best_b = t2[0];

    // Vertex-to-triangle checks (6)
    for &p in t1 {
        let q = closest_pt_on_tri(p, t2[0], t2[1], t2[2]);
        let d2 = (p - q).len_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = p;
            best_b = q;
        }
    }
    for &q in t2 {
        let p = closest_pt_on_tri(q, t1[0], t1[1], t1[2]);
        let d2 = (p - q).len_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = p;
            best_b = q;
        }
    }
    // Edge-to-edge checks (9)
    for i in 0..3 {
        let a0 = t1[i];
        let a1 = t1[(i + 1) % 3];
        for j in 0..3 {
            let b0 = t2[j];
            let b1 = t2[(j + 1) % 3];
            let (p, q) = closest_pts_seg_seg(a0, a1, b0, b1);
            let d2 = (p - q).len_sq();
            if d2 < best_d2 {
                best_d2 = d2;
                best_a = p;
                best_b = q;
            }
        }
    }
    (best_d2, best_a, best_b)
}

fn point_inside_tris(tris: &[FastTri], p: Vec3) -> bool {
    let mut sum = 0.0;
    for t in tris {
        let a = t.v[0] - p;
        let b = t.v[1] - p;
        let c = t.v[2] - p;
        let la = a.len();
        let lb = b.len();
        let lc = c.len();
        let det = a.dot(b.cross(c));
        let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
        sum += 2.0 * crate::det_math::atan2(det, denom);
    }
    (sum / (4.0 * PI)).abs() > 0.5
}

fn closest_surfaces(a: &[FastTri], b: &[FastTri], bounds_b: &Aabb) -> (f64, Vec3, Vec3) {
    let mut best = (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
    for ta in a {
        if aabb_dist_sq(&ta.aabb, bounds_b) >= best.0 {
            continue;
        }
        for tb in b {
            let lower_bound = aabb_dist_sq(&ta.aabb, &tb.aabb);
            if lower_bound >= best.0 {
                continue;
            }
            if lower_bound == 0.0 {
                if let Some(p) = piercing_point(&ta.v, &tb.v).or_else(|| piercing_point(&tb.v, &ta.v)) {
                    return (0.0, p, p);
                }
            }
            let candidate = tri_tri_closest(&ta.v, &tb.v);
            if candidate.0 < best.0 {
                best = candidate;
                if best.0 == 0.0 {
                    return best;
                }
            }
        }
    }
    best
}

/// With disjoint surfaces, containment is constant on each connected component.
/// Sample each used component once, including smaller islands after the first.
fn has_contained_component(mesh: &PolyMesh, other: &[FastTri], bounds: &Aabb) -> bool {
    use crate::invariants::{dsu_find, dsu_union};
    let mut parents: Vec<u32> = (0..mesh.verts.len() as u32).collect();
    for face in &mesh.faces {
        for pair in face.verts.windows(2) {
            dsu_union(&mut parents, pair[0] as u32, pair[1] as u32);
        }
    }
    let mut checked = vec![false; parents.len()];
    for face in &mesh.faces {
        let Some(&vertex) = face.verts.first() else { continue };
        let id = dsu_find(&mut parents, vertex as u32) as usize;
        if !std::mem::replace(&mut checked[id], true) {
            let p = mesh.verts[vertex];
            if bounds.overlaps(&Aabb { min: p, max: p }, 0.0) && point_inside_tris(other, p) {
                return true;
            }
        }
    }
    false
}

/// Minimum surface distance with contact and solid containment detection.
pub fn clearance(a: &PolyMesh, b: &PolyMesh) -> ClearanceReport {
    let bba = a.aabb();
    let bbb = b.aabb();
    let gap = [
        (bba.min.x - bbb.max.x).max(bbb.min.x - bba.max.x),
        (bba.min.y - bbb.max.y).max(bbb.min.y - bba.max.y),
        (bba.min.z - bbb.max.z).max(bbb.min.z - bba.max.z),
    ];
    let tris_a = mesh_tris(a);
    let tris_b = mesh_tris(b);
    let (d2, pa, pb) = closest_surfaces(&tris_a, &tris_b, &bbb);
    let intersecting = d2 < 1e-10 || (d2.is_finite() && bba.overlaps(&bbb, 0.0)
        && (has_contained_component(a, &tris_b, &bbb) || has_contained_component(b, &tris_a, &bba)));
    ClearanceReport {
        min_distance: if intersecting { 0.0 } else { d2.sqrt() },
        intersecting,
        closest_a: pa.to_array(),
        closest_b: pb.to_array(),
        aabb_gap: gap,
    }
}

/// Exact 2D horizontal cross-section query at elevation `Z = z`.
pub fn section_z(mesh: &PolyMesh, z: f64) -> SectionReport {
    // Slightly nudge z by 1e-7 if needed? No — use exact half-open [z, +inf) classification
    // so horizontal triangles at exact z don't double-count edges!
    let mut segs: Vec<((f64, f64), (f64, f64))> = Vec::new();
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for fi in 0..mesh.faces.len() {
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let v = [mesh.verts[ia], mesh.verts[ib], mesh.verts[ic]];
            let d = [v[0].z - z, v[1].z - z, v[2].z - z];
            // Strictly above (>= 0) vs strictly below (< 0)
            let above = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
            let cnt = above.iter().filter(|&&b| b).count();
            if cnt == 0 || cnt == 3 {
                continue;
            }
            let mut pts: [(f64, f64); 2] = [(0.0, 0.0); 2];
            let mut k = 0;
            for i in 0..3 {
                let j = (i + 1) % 3;
                if above[i] != above[j] {
                    let t = d[i] / (d[i] - d[j]);
                    let p = v[i].lerp(v[j], t);
                    if k < 2 {
                        pts[k] = (p.x, p.y);
                        k += 1;
                    }
                }
            }
            if k == 2 {
                let len = crate::det_math::hypot(pts[1].0 - pts[0].0, pts[1].1 - pts[0].1);
                if len > 1e-9 {
                    // Orient segment so interior of solid is to the LEFT (CCW outer, CW hole)
                    let n = (v[1] - v[0]).cross(v[2] - v[0]);
                    let seg_dx = pts[1].0 - pts[0].0;
                    let seg_dy = pts[1].1 - pts[0].1;
                    // Outward 2D normal of CCW segment (dx, dy) is (dy, -dx)
                    let oriented = if seg_dy * n.x - seg_dx * n.y >= 0.0 {
                        (pts[0], pts[1])
                    } else {
                        (pts[1], pts[0])
                    };
                    for &(x, y) in &[oriented.0, oriented.1] {
                        min_x = min_x.min(x);
                        min_y = min_y.min(y);
                        max_x = max_x.max(x);
                        max_y = max_y.max(y);
                    }
                    segs.push(oriented);
                }
            }
        }
    }

    if segs.is_empty() {
        return SectionReport {
            z,
            area: 0.0,
            perimeter: 0.0,
            loops: 0,
            bbox_min: [0.0, 0.0],
            bbox_max: [0.0, 0.0],
            size: [0.0, 0.0],
        };
    }

    let mut area2 = 0.0f64;
    let mut perimeter = 0.0f64;
    for &(a, b) in &segs {
        area2 += a.0 * b.1 - b.0 * a.1;
        perimeter += crate::det_math::hypot(b.0 - a.0, b.1 - a.1);
    }

    // Count connected closed loops via endpoint adjacency
    let mut used = vec![false; segs.len()];
    let mut loops = 0usize;
    let tol2 = 1e-8;
    for start in 0..segs.len() {
        if used[start] {
            continue;
        }
        loops += 1;
        used[start] = true;
        let mut cur = segs[start].1;
        let origin = segs[start].0;
        for _ in 0..segs.len() {
            if (cur.0 - origin.0).powi(2) + (cur.1 - origin.1).powi(2) < tol2 {
                break;
            }
            let mut next_idx = None;
            let mut best_d2 = 1e-4;
            for j in 0..segs.len() {
                if used[j] {
                    continue;
                }
                let d2 = (segs[j].0 .0 - cur.0).powi(2) + (segs[j].0 .1 - cur.1).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    next_idx = Some(j);
                }
            }
            if let Some(ni) = next_idx {
                used[ni] = true;
                cur = segs[ni].1;
            } else {
                break;
            }
        }
    }

    SectionReport {
        z,
        area: 0.5 * area2.abs(),
        perimeter,
        loops,
        bbox_min: [min_x, min_y],
        bbox_max: [max_x, max_y],
        size: [max_x - min_x, max_y - min_y],
    }
}

/// Align `mesh`'s `min`, `center`, or `max` coordinate along `axis` ('x'|'y'|'z') to `target`.
pub fn align_mesh(mesh: &mut PolyMesh, axis: char, mode: &str, target: f64) -> Result<(), String> {
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return Ok(());
    }
    let (mn, mx) = match axis.to_ascii_lowercase() {
        'x' => (bb.min.x, bb.max.x),
        'y' => (bb.min.y, bb.max.y),
        'z' => (bb.min.z, bb.max.z),
        _ => return Err(format!("invalid align axis '{axis}' (use x, y, z)")),
    };
    let cur = match mode.to_lowercase().as_str() {
        "min" | "bottom" | "left" | "front" | "lo" => mn,
        "max" | "top" | "right" | "back" | "hi" => mx,
        "center" | "mid" | "middle" => 0.5 * (mn + mx),
        _ => return Err(format!("invalid align mode '{mode}' (use min, center, max)")),
    };
    let delta = target - cur;
    match axis.to_ascii_lowercase() {
        'x' => mesh.translate(Vec3::new(delta, 0.0, 0.0)),
        'y' => mesh.translate(Vec3::new(0.0, delta, 0.0)),
        _ => mesh.translate(Vec3::new(0.0, 0.0, delta)),
    }
    Ok(())
}

/// Place `mesh` directly on top of `base` (`mesh.min.z = base.max.z + gap`).
pub fn place_on_mesh(mesh: &mut PolyMesh, base: &PolyMesh, gap: f64) {
    let bb_base = base.aabb();
    let bb_m = mesh.aabb();
    if bb_base.is_valid() && bb_m.is_valid() {
        mesh.translate(Vec3::new(0.0, 0.0, (bb_base.max.z + gap) - bb_m.min.z));
    }
}

#[derive(Debug, Clone)]
pub struct SignedClearanceReport {
    pub signed_distance: f64,
    pub intersecting: bool,
    pub penetrating: bool,
    pub witness: [f64; 3],
    pub closest_a: [f64; 3],
    pub closest_b: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct ConnectedReport {
    pub connected: bool,
    pub components: usize,
    pub min_gap: f64,
    pub witness: [f64; 3],
    pub closest_a: [f64; 3],
    pub closest_b: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct GroundedReport {
    pub grounded: bool,
    pub z_plane: f64,
    pub min_z: f64,
    pub delta_z: f64,
    pub witness: [f64; 3],
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct HoleWallReport {
    pub min_wall: f64,
    pub holes_checked: usize,
    pub witness: [f64; 3],
    pub outer_hit: [f64; 3],
}

#[inline]
fn point_to_tris_min_dist(bvh: &AabbBvh, tris: &[FastTri], p: Vec3) -> f64 {
    let mut best_d2 = f64::INFINITY;
    let mut stack: Vec<u32> = Vec::with_capacity(64);
    if bvh.nodes.is_empty() {
        return f64::INFINITY;
    }
    stack.push(0);
    while let Some(ni) = stack.pop() {
        let node = &bvh.nodes[ni as usize];
        let pt_bb = Aabb { min: p, max: p };
        if aabb_dist_sq(&node.aabb, &pt_bb) >= best_d2 {
            continue;
        }
        if node.count > 0 {
            let start = node.left as usize;
            let end = start + node.count as usize;
            for idx in start..end {
                let ti = bvh.indices[idx] as usize;
                let t = &tris[ti];
                let q = closest_pt_on_tri(p, t.v[0], t.v[1], t.v[2]);
                let d2 = (p - q).len_sq();
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
        } else {
            let dl = aabb_dist_sq(&bvh.nodes[node.left as usize].aabb, &pt_bb);
            let dr = aabb_dist_sq(&bvh.nodes[node.right as usize].aabb, &pt_bb);
            if dl < dr {
                if dr < best_d2 {
                    stack.push(node.right);
                }
                if dl < best_d2 {
                    stack.push(node.left);
                }
            } else {
                if dl < best_d2 {
                    stack.push(node.left);
                }
                if dr < best_d2 {
                    stack.push(node.right);
                }
            }
        }
    }
    best_d2.sqrt()
}

fn build_fast_tri_bvh(tris: &[FastTri]) -> AabbBvh {
    let aabbs: Vec<Aabb> = tris.iter().map(|t| t.aabb).collect();
    AabbBvh::build(&aabbs)
}

fn ray_tri_hit(origin: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<(f64, Vec3)> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - v0;
    let u = f * s.dot(h);
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return None;
    }
    let t = f * e2.dot(q);
    if t <= 1e-7 {
        return None;
    }
    let n = e1.cross(e2).normalized();
    Some((t, n))
}

fn ray_cast_bvh(
    bvh: &AabbBvh,
    tris: &[FastTri],
    origin: Vec3,
    dir: Vec3,
    max_t: f64,
    min_dot: f64,
    skip_face: &[bool],
    tri_face: &[usize],
) -> Option<(f64, Vec3)> {
    if bvh.nodes.is_empty() {
        return None;
    }
    let inv_d = Vec3::new(
        if dir.x.abs() > 1e-15 { 1.0 / dir.x } else { f64::INFINITY },
        if dir.y.abs() > 1e-15 { 1.0 / dir.y } else { f64::INFINITY },
        if dir.z.abs() > 1e-15 { 1.0 / dir.z } else { f64::INFINITY },
    );
    let mut best_t = max_t;
    let mut hit_pt = Vec3::ZERO;
    let mut found = false;
    let mut stack: Vec<u32> = Vec::with_capacity(64);
    stack.push(0);
    while let Some(ni) = stack.pop() {
        let node = &bvh.nodes[ni as usize];
        let bb = &node.aabb;
        let mut tmin = 0.0f64;
        let mut tmax = best_t;
        for ax in 0..3 {
            let (o, d, inv, mn, mx) = match ax {
                0 => (origin.x, dir.x, inv_d.x, bb.min.x, bb.max.x),
                1 => (origin.y, dir.y, inv_d.y, bb.min.y, bb.max.y),
                _ => (origin.z, dir.z, inv_d.z, bb.min.z, bb.max.z),
            };
            if d.abs() <= 1e-15 {
                if o < mn - 1e-9 || o > mx + 1e-9 {
                    tmin = f64::INFINITY;
                    break;
                }
            } else {
                let t1 = (mn - o) * inv;
                let t2 = (mx - o) * inv;
                let (lo, hi) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
                tmin = tmin.max(lo);
                tmax = tmax.min(hi);
                if tmin > tmax + 1e-9 {
                    tmin = f64::INFINITY;
                    break;
                }
            }
        }
        if !tmin.is_finite() {
            continue;
        }
        if node.count > 0 {
            let start = node.left as usize;
            let end = start + node.count as usize;
            for idx in start..end {
                let ti = bvh.indices[idx] as usize;
                let fi = tri_face[ti];
                if skip_face.get(fi).copied().unwrap_or(false) {
                    continue;
                }
                let t = &tris[ti];
                if let Some((dist, n)) = ray_tri_hit(origin, dir, t.v[0], t.v[1], t.v[2]) {
                    if dist < best_t && n.dot(dir) > min_dot {
                        best_t = dist;
                        hit_pt = origin + dir * dist;
                        found = true;
                    }
                }
            }
        } else {
            stack.push(node.right);
            stack.push(node.left);
        }
    }
    if found { Some((best_t, hit_pt)) } else { None }
}

/// Signed clearance returning positive surface gap, `0.0` for flush contact, and negative
/// maximum penetration depth when two solids strictly interpenetrate.
pub fn signed_clearance(a: &PolyMesh, b: &PolyMesh) -> SignedClearanceReport {
    let base = clearance(a, b);
    if !base.intersecting {
        let pa = Vec3::from_array(base.closest_a);
        let pb = Vec3::from_array(base.closest_b);
        return SignedClearanceReport {
            signed_distance: base.min_distance,
            intersecting: false,
            penetrating: false,
            witness: ((pa + pb) * 0.5).to_array(),
            closest_a: base.closest_a,
            closest_b: base.closest_b,
        };
    }
    let bba = a.aabb();
    let bbb = b.aabb();
    let scale = bba.size().max(bbb.size()).len().max(1e-6);
    let pen_tol = (1e-6 * scale).max(1e-8);
    if !crate::dfm::meshes_strictly_interpenetrate(a, b, pen_tol) {
        return SignedClearanceReport {
            signed_distance: 0.0,
            intersecting: true,
            penetrating: false,
            witness: base.closest_a,
            closest_a: base.closest_a,
            closest_b: base.closest_b,
        };
    }

    let tris_a = mesh_tris(a);
    let tris_b = mesh_tris(b);
    let bvh_a = build_fast_tri_bvh(&tris_a);
    let bvh_b = build_fast_tri_bvh(&tris_b);
    let mut best_depth = 0.0f64;
    let mut witness = Vec3::from_array(base.closest_a);

    let mut check_samples = |src: &PolyMesh, other_tris: &[FastTri], other_bvh: &AabbBvh, other_bb: &Aabb| {
        let mut try_pt = |p: Vec3| {
            if other_bb.overlaps(&Aabb { min: p, max: p }, 0.0) && point_inside_tris(other_tris, p) {
                let d = point_to_tris_min_dist(other_bvh, other_tris, p);
                if d.is_finite() && d > best_depth {
                    best_depth = d;
                    witness = p;
                }
            }
        };
        for &v in &src.verts {
            try_pt(v);
        }
        for fi in 0..src.faces.len() {
            let fv = &src.faces[fi].verts;
            if fv.len() >= 3 {
                try_pt(src.face_centroid(fi));
                for k in 0..fv.len() {
                    let p0 = src.verts[fv[k]];
                    let p1 = src.verts[fv[(k + 1) % fv.len()]];
                    try_pt((p0 + p1) * 0.5);
                }
            }
        }
    };
    check_samples(a, &tris_b, &bvh_b, &bbb);
    check_samples(b, &tris_a, &bvh_a, &bba);

    // Fallback: overlap-region center if purely thin-edge crossing left no vertex inside.
    if best_depth <= 1e-12 {
        let omin = bba.min.max(bbb.min);
        let omax = bba.max.min(bbb.max);
        let ext = (omax - omin).max(Vec3::ZERO);
        best_depth = ext.x.min(ext.y).min(ext.z).max(pen_tol);
        witness = (omin + omax) * 0.5;
    }

    SignedClearanceReport {
        signed_distance: -best_depth,
        intersecting: true,
        penetrating: true,
        witness: witness.to_array(),
        closest_a: base.closest_a,
        closest_b: base.closest_b,
    }
}

/// Extract physical solid/open shells from a slice of meshes, skipping closed enclosed void cavities.
fn extract_physical_shells(meshes: &[PolyMesh]) -> Vec<(PolyMesh, Aabb, Vec3)> {
    let mut out = Vec::new();
    for mesh in meshes {
        if mesh.faces.is_empty() || mesh.verts.is_empty() {
            continue;
        }
        let (nc, face_comp) = crate::invariants::face_components(mesh);
        if nc <= 1 {
            let bb = mesh.aabb();
            if bb.is_valid() {
                out.push((mesh.clone(), bb, bb.center()));
            }
            continue;
        }
        let mut comp_faces: Vec<Vec<usize>> = vec![Vec::new(); nc];
        let mut comp_bbs = vec![Aabb::empty(); nc];
        let mut comp_vol6 = vec![0.0f64; nc];
        let mut comp_anchor: Vec<Option<Vec3>> = vec![None; nc];
        for fi in 0..mesh.faces.len() {
            let cid = face_comp[fi] as usize;
            comp_faces[cid].push(fi);
            for &vi in &mesh.faces[fi].verts {
                comp_bbs[cid].include(mesh.verts[vi]);
            }
            if let Some(&v0_idx) = mesh.faces[fi].verts.first() {
                let c_ref = *comp_anchor[cid].get_or_insert(mesh.verts[v0_idx]);
                for [a, b, c] in mesh.triangulate_face(fi) {
                    comp_vol6[cid] += (mesh.verts[a] - c_ref)
                        .dot((mesh.verts[b] - c_ref).cross(mesh.verts[c] - c_ref));
                }
            }
        }
        for cid in 0..nc {
            let bb = comp_bbs[cid];
            if !bb.is_valid() || comp_faces[cid].is_empty() {
                continue;
            }
            // Skip enclosed negative-volume void cavities inside a positive-volume outer shell.
            if comp_vol6[cid] < 0.0 {
                let enclosed = (0..nc).any(|o| {
                    o != cid
                        && comp_vol6[o] > -comp_vol6[cid]
                        && comp_bbs[o].min.x <= bb.min.x + 1e-6
                        && comp_bbs[o].max.x >= bb.max.x - 1e-6
                        && comp_bbs[o].min.y <= bb.min.y + 1e-6
                        && comp_bbs[o].max.y >= bb.max.y - 1e-6
                        && comp_bbs[o].min.z <= bb.min.z + 1e-6
                        && comp_bbs[o].max.z >= bb.max.z - 1e-6
                });
                if enclosed {
                    continue;
                }
            }
            let mut sub = PolyMesh::new();
            let mut vmap = vec![usize::MAX; mesh.verts.len()];
            let mut cent_sum = Vec3::ZERO;
            let mut cent_cnt = 0usize;
            for &fi in &comp_faces[cid] {
                let f = &mesh.faces[fi];
                let mut fvs = smallvec::SmallVec::<[usize; 4]>::with_capacity(f.verts.len());
                for &vi in &f.verts {
                    if vmap[vi] == usize::MAX {
                        let p = mesh.verts[vi];
                        vmap[vi] = sub.add_vert(p);
                        cent_sum += p;
                        cent_cnt += 1;
                    }
                    fvs.push(vmap[vi]);
                }
                sub.add_face_with_tags(fvs, f.op_id, Some(f.lineage), &f.tags);
            }
            let cent = if cent_cnt > 0 { cent_sum / (cent_cnt as f64) } else { bb.center() };
            out.push((sub, bb, cent));
        }
    }
    out
}

/// Verify that all physical shells across `meshes` form a single connected contact/overlap graph.
pub fn check_connected(meshes: &[PolyMesh], tol: f64) -> Result<ConnectedReport, String> {
    if !tol.is_finite() || tol < 0.0 {
        return Err("connected: tol must be finite and >= 0".into());
    }
    let shells = extract_physical_shells(meshes);
    let m = shells.len();
    if m == 0 {
        return Err("connected: target has no geometry".into());
    }
    if m == 1 {
        return Ok(ConnectedReport {
            connected: true,
            components: 1,
            min_gap: 0.0,
            witness: shells[0].2.to_array(),
            closest_a: shells[0].2.to_array(),
            closest_b: shells[0].2.to_array(),
        });
    }

    let mut parent: Vec<u32> = (0..m as u32).collect();
    for i in 0..m {
        for j in (i + 1)..m {
            if !shells[i].1.overlaps(&shells[j].1, tol) {
                continue;
            }
            if clearance(&shells[i].0, &shells[j].0).min_distance <= tol {
                crate::invariants::dsu_union(&mut parent, i as u32, j as u32);
            }
        }
    }

    let mut roots: Vec<u32> = (0..m).map(|i| crate::invariants::dsu_find(&mut parent, i as u32)).collect();
    let mut uniq_roots = roots.clone();
    uniq_roots.sort_unstable();
    uniq_roots.dedup();
    let n_comp = uniq_roots.len();
    if n_comp <= 1 {
        return Ok(ConnectedReport {
            connected: true,
            components: 1,
            min_gap: 0.0,
            witness: shells[0].2.to_array(),
            closest_a: shells[0].2.to_array(),
            closest_b: shells[0].2.to_array(),
        });
    }

    // Find closest gap between distinct clusters and report witness point on the detached cluster.
    let mut best_gap = f64::INFINITY;
    let mut best_a = shells[0].2.to_array();
    let mut best_b = shells[1].2.to_array();
    let mut witness = shells[1].2.to_array();
    let first_root = roots[0];
    for i in 0..m {
        for j in (i + 1)..m {
            if roots[i] != roots[j] {
                let rep = clearance(&shells[i].0, &shells[j].0);
                if rep.min_distance < best_gap {
                    best_gap = rep.min_distance;
                    best_a = rep.closest_a;
                    best_b = rep.closest_b;
                    let detached = if roots[i] != first_root { i } else { j };
                    witness = shells[detached].2.to_array();
                }
            }
        }
    }
    let _ = &mut roots;
    Ok(ConnectedReport {
        connected: false,
        components: n_comp,
        min_gap: best_gap,
        witness,
        closest_a: best_a,
        closest_b: best_b,
    })
}

/// Verify that `meshes` sit flush on `Z = z_plane` within `tol` with no sinking or floating parts.
pub fn check_grounded(meshes: &[PolyMesh], z_plane: f64, tol: f64) -> Result<GroundedReport, String> {
    if !z_plane.is_finite() || !tol.is_finite() || tol < 0.0 {
        return Err("grounded: z and tol must be finite with tol >= 0".into());
    }
    let shells = extract_physical_shells(meshes);
    if shells.is_empty() {
        return Err("grounded: target has no geometry".into());
    }

    let lowest_pt = |mesh: &PolyMesh| -> Vec3 {
        let mut best = mesh.verts[0];
        for &v in &mesh.verts {
            if v.z < best.z
                || (v.z == best.z && (v.x < best.x || (v.x == best.x && v.y < best.y)))
            {
                best = v;
            }
        }
        best
    };

    let m = shells.len();
    let mut global_min_z = f64::INFINITY;
    let mut global_low = Vec3::ZERO;
    let mut sunk_idx: Option<(usize, f64, Vec3)> = None;
    let mut seated = vec![false; m];

    for (i, (sh, bb, _)) in shells.iter().enumerate() {
        let lp = lowest_pt(sh);
        if bb.min.z < global_min_z {
            global_min_z = bb.min.z;
            global_low = lp;
        }
        if bb.min.z < z_plane - tol {
            let dz = bb.min.z - z_plane;
            if sunk_idx.as_ref().map_or(true, |x| dz < x.1) {
                sunk_idx = Some((i, dz, lp));
            }
        } else if (bb.min.z - z_plane).abs() <= tol {
            seated[i] = true;
        }
    }

    if let Some((_, dz, lp)) = sunk_idx {
        return Ok(GroundedReport {
            grounded: false,
            z_plane,
            min_z: global_min_z,
            delta_z: dz,
            witness: lp.to_array(),
            reason: format!("sunk below z={z_plane:.3} by {:.4}", -dz),
        });
    }

    if !seated.iter().any(|&s| s) {
        return Ok(GroundedReport {
            grounded: false,
            z_plane,
            min_z: global_min_z,
            delta_z: global_min_z - z_plane,
            witness: global_low.to_array(),
            reason: format!("floats above z={z_plane:.3} by {:.4}", global_min_z - z_plane),
        });
    }

    // Transitively propagate seating through 3D contact/overlap.
    let contact_tol = tol.max(1e-5);
    loop {
        let mut changed = false;
        for i in 0..m {
            if seated[i] {
                continue;
            }
            for j in 0..m {
                if !seated[j] || !shells[i].1.overlaps(&shells[j].1, contact_tol) {
                    continue;
                }
                if clearance(&shells[i].0, &shells[j].0).min_distance <= contact_tol {
                    seated[i] = true;
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut worst_float: Option<(f64, Vec3)> = None;
    for (i, (sh, bb, _)) in shells.iter().enumerate() {
        if !seated[i] {
            let dz = bb.min.z - z_plane;
            let lp = lowest_pt(sh);
            if worst_float.as_ref().map_or(true, |x| dz > x.0) {
                worst_float = Some((dz, lp));
            }
        }
    }
    if let Some((dz, lp)) = worst_float {
        return Ok(GroundedReport {
            grounded: false,
            z_plane,
            min_z: global_min_z,
            delta_z: dz,
            witness: lp.to_array(),
            reason: format!("unsupported shell floats above z={z_plane:.3} by {:.4}", dz),
        });
    }

    Ok(GroundedReport {
        grounded: true,
        z_plane,
        min_z: global_min_z,
        delta_z: global_min_z - z_plane,
        witness: global_low.to_array(),
        reason: "ok".into(),
    })
}

/// Smallest-eigenvalue unit eigenvector of a symmetric 3x3 matrix via cyclic Jacobi rotations.
fn smallest_eigenvector_3x3(mut a: [[f64; 3]; 3]) -> Vec3 {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            p = 0;
            q = 2;
            max_off = a[0][2].abs();
        }
        if a[1][2].abs() > max_off {
            p = 1;
            q = 2;
            max_off = a[1][2].abs();
        }
        if max_off < 1e-15 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let mut best = 0usize;
    if a[1][1] < a[best][best] {
        best = 1;
    }
    if a[2][2] < a[best][best] {
        best = 2;
    }
    Vec3::new(v[0][best], v[1][best], v[2][best]).normalized()
}

/// Measure minimum radial wall thickness around cylindrical bores / heat-set insert holes.
pub fn wall_around_hole(
    mesh: &PolyMesh,
    selector: Option<&str>,
    near_pt: Option<Vec3>,
) -> Result<HoleWallReport, String> {
    let nf = mesh.faces.len();
    if nf == 0 || mesh.verts.is_empty() {
        return Err("wall_around_hole: part has no geometry".into());
    }
    let bb = mesh.aabb();
    let scale = bb.size().len().max(1e-6);
    let weld_tol = (1e-6 * scale).max(1e-9);
    let (_, v_to_w) = mesh.welded_position_map(weld_tol);

    let f_norm: Vec<Vec3> = (0..nf).map(|fi| mesh.face_normal(fi)).collect();
    let f_cent: Vec<Vec3> = (0..nf).map(|fi| mesh.face_centroid(fi)).collect();
    let f_area: Vec<f64> = (0..nf).map(|fi| mesh.face_area(fi)).collect();

    // Build welded undirected edge -> incident face list to detect concave dihedral edges.
    let mut he: Vec<(u64, usize)> = Vec::with_capacity(nf * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let k = f.verts.len();
        for i in 0..k {
            let wu = v_to_w[f.verts[i]];
            let wv = v_to_w[f.verts[(i + 1) % k]];
            if wu == wv {
                continue;
            }
            let ek = if wu < wv {
                ((wu as u64) << 32) | (wv as u64)
            } else {
                ((wv as u64) << 32) | (wu as u64)
            };
            he.push((ek, fi));
        }
    }
    crate::det_math::sort_u64_usize(&mut he);

    let mut is_concave_face = vec![false; nf];
    let mut concave_adj: Vec<Vec<usize>> = vec![Vec::new(); nf];
    let mut coplanar_adj: Vec<Vec<usize>> = vec![Vec::new(); nf];
    let mut idx = 0usize;
    while idx < he.len() {
        let ek = he[idx].0;
        let mut end = idx + 1;
        while end < he.len() && he[end].0 == ek {
            end += 1;
        }
        if end - idx == 2 {
            let f0 = he[idx].1;
            let f1 = he[idx + 1].1;
            let p0 = mesh.verts[mesh.faces[f0].verts[0]];
            let ndot = f_norm[f0].dot(f_norm[f1]);
            let dot_c = (f_cent[f1] - p0).dot(f_norm[f0]);
            if dot_c > 1e-5 * scale && ndot < 0.9999 {
                is_concave_face[f0] = true;
                is_concave_face[f1] = true;
                concave_adj[f0].push(f1);
                concave_adj[f1].push(f0);
            } else if ndot >= 0.9999 {
                coplanar_adj[f0].push(f1);
                coplanar_adj[f1].push(f0);
            }
        }
        idx = end;
    }

    let sel_norm = selector
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let is_auto = sel_norm.is_empty()
        || matches!(sel_norm.as_str(), "all" | "*" | "hole" | "holes" | "bore" | "bores" | "inner");
    let mut cand_face = vec![false; nf];
    if is_auto {
        for fi in 0..nf {
            if is_concave_face[fi] {
                let has_tag = mesh.faces[fi]
                    .tags
                    .iter()
                    .any(|t| t == "hole" || t == "bore");
                if has_tag || sel_norm.is_empty() || sel_norm == "all" || sel_norm == "*" {
                    cand_face[fi] = true;
                }
            }
        }
        // If explicit hole/bore tags weren't present, fall back to concave lateral faces.
        if !cand_face.iter().any(|&b| b) {
            for fi in 0..nf {
                if is_concave_face[fi] {
                    cand_face[fi] = true;
                }
            }
        }
    } else {
        let parsed = crate::selector::FaceSelector::parse_simple(selector.unwrap_or(""))?;
        for fi in parsed.select(mesh) {
            if fi < nf {
                cand_face[fi] = true;
            }
        }
    }

    // Group candidate faces into connected hole components (crossing both concave dihedral
    // seams and coplanar diagonals inside triangulated cylinder quads).
    let mut visited = vec![false; nf];
    let mut hole_groups: Vec<Vec<usize>> = Vec::new();
    for start in 0..nf {
        if !cand_face[start] || visited[start] {
            continue;
        }
        let mut stack = vec![start];
        let mut grp = Vec::new();
        visited[start] = true;
        while let Some(cur) = stack.pop() {
            grp.push(cur);
            for &nb in concave_adj[cur].iter().chain(coplanar_adj[cur].iter()) {
                if cand_face[nb] && !visited[nb] {
                    visited[nb] = true;
                    stack.push(nb);
                }
            }
        }
        if grp.len() >= 3 {
            hole_groups.push(grp);
        }
    }

    if hole_groups.is_empty() {
        let label = selector.unwrap_or("hole");
        return Err(format!("wall_around_hole: no hole/bore faces matched selector '{label}'"));
    }

    // Fit bore axis per group and filter flat blind-hole caps (|n . axis| > 0.5).
    struct BoreInfo {
        faces: Vec<usize>,
        axis: Vec3,
        center: Vec3,
        t_min: f64,
        t_max: f64,
    }
    let fit_axis = |faces: &[usize]| -> (Vec3, Vec3, f64) {
        let mut cov = [[0.0f64; 3]; 3];
        let mut cent_sum = Vec3::ZERO;
        let mut w_sum = 0.0f64;
        for &fi in faces {
            let n = f_norm[fi];
            let w = f_area[fi].max(1e-12);
            let na = [n.x, n.y, n.z];
            for r in 0..3 {
                for c in 0..3 {
                    cov[r][c] += w * na[r] * na[c];
                }
            }
            cent_sum += f_cent[fi] * w;
            w_sum += w;
        }
        (smallest_eigenvector_3x3(cov), cent_sum, w_sum)
    };
    let mut bores: Vec<BoreInfo> = Vec::new();
    for raw_faces in &hole_groups {
        let (axis, _, _) = fit_axis(raw_faces);
        let mut lat = Vec::new();
        for &fi in raw_faces {
            if f_norm[fi].dot(axis).abs() < 0.5 {
                lat.push(fi);
            }
        }
        if lat.len() < 3 {
            continue;
        }
        // Re-fit axis on lateral faces only (eliminating blind-pocket floor bias).
        let (axis2, cent_sum, w_sum) = fit_axis(&lat);
        let mut c0 = if w_sum > 1e-15 { cent_sum / w_sum } else { f_cent[lat[0]] };
        // Fit 2D circle center in the plane perpendicular to axis2 via Kasa least squares.
        let u_ax = if axis2.x.abs() < 0.9 {
            axis2.cross(Vec3::X).normalized()
        } else {
            axis2.cross(Vec3::Y).normalized()
        };
        let v_ax = axis2.cross(u_ax).normalized();
        let mut suu = 0.0;
        let mut suv = 0.0;
        let mut svv = 0.0;
        let mut sbu = 0.0;
        let mut sbv = 0.0;
        let mut pts_2d = Vec::new();
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for &fi in &lat {
            for &vi in &mesh.faces[fi].verts {
                let d = mesh.verts[vi] - c0;
                let t = d.dot(axis2);
                t_min = t_min.min(t);
                t_max = t_max.max(t);
                pts_2d.push((d.dot(u_ax), d.dot(v_ax)));
            }
        }
        if !pts_2d.is_empty() {
            let mut mean_u = 0.0;
            let mut mean_v = 0.0;
            for &(u, v) in &pts_2d {
                mean_u += u;
                mean_v += v;
            }
            mean_u /= pts_2d.len() as f64;
            mean_v /= pts_2d.len() as f64;
            for &(u0, v0) in &pts_2d {
                let u = u0 - mean_u;
                let v = v0 - mean_v;
                let b = 0.5 * (u * u + v * v);
                suu += u * u;
                suv += u * v;
                svv += v * v;
                sbu += b * u;
                sbv += b * v;
            }
            let det = suu * svv - suv * suv;
            if det.abs() > 1e-12 {
                let cu = (sbu * svv - sbv * suv) / det + mean_u;
                let cv = (suu * sbv - suv * sbu) / det + mean_v;
                c0 = c0 + u_ax * cu + v_ax * cv;
            }
        }
        bores.push(BoreInfo {
            faces: lat,
            axis: axis2,
            center: c0,
            t_min,
            t_max,
        });
    }
    if bores.is_empty() {
        return Err("wall_around_hole: matched faces did not form a cylindrical bore".into());
    }
    if let Some(target_p) = near_pt {
        let mut best_i = 0usize;
        let mut best_d = f64::INFINITY;
        for (bi, b) in bores.iter().enumerate() {
            let d = (b.center - target_p).len_sq();
            if d < best_d {
                best_d = d;
                best_i = bi;
            }
        }
        let chosen = bores.swap_remove(best_i);
        bores = vec![chosen];
    }

    // Build triangle BVH once across the entire part.
    let mut tris: Vec<FastTri> = Vec::with_capacity(nf * 2);
    let mut tri_face: Vec<usize> = Vec::with_capacity(nf * 2);
    for fi in 0..nf {
        for [a, b, c] in mesh.triangulate_face(fi) {
            let va = mesh.verts[a];
            let vb = mesh.verts[b];
            let vc = mesh.verts[c];
            tris.push(FastTri {
                v: [va, vb, vc],
                aabb: Aabb {
                    min: va.min(vb).min(vc),
                    max: va.max(vb).max(vc),
                },
            });
            tri_face.push(fi);
        }
    }
    let bvh = build_fast_tri_bvh(&tris);
    let max_t = scale * 2.0;

    let mut best_wall = f64::INFINITY;
    let mut best_witness = Vec3::ZERO;
    let mut best_hit = Vec3::ZERO;
    let mut checked = 0usize;

    for bore in &bores {
        let mut skip_face = vec![false; nf];
        for &fi in &bore.faces {
            skip_face[fi] = true;
        }
        let span = (bore.t_max - bore.t_min).max(0.0);
        let inset = (1e-3 * span).min(1e-2 * scale);
        let t_mid = 0.5 * (bore.t_min + bore.t_max);
        let mut sample_pts: Vec<(Vec3, Vec3)> = Vec::new();
        for &fi in &bore.faces {
            let fc = f_cent[fi];
            let rel_c = fc - bore.center;
            let rad_c = rel_c - bore.axis * rel_c.dot(bore.axis);
            if rad_c.len_sq() > 1e-16 {
                sample_pts.push((fc, rad_c.normalized()));
            }
            for &vi in &mesh.faces[fi].verts {
                let p = mesh.verts[vi];
                let rel = p - bore.center;
                let t_ax = rel.dot(bore.axis);
                // Clamp axial coordinate slightly inside the bore so rays never graze top/bottom caps.
                let t_clamped = if span > 2.0 * inset {
                    t_ax.clamp(bore.t_min + inset, bore.t_max - inset)
                } else {
                    t_mid
                };
                let p_in = p + bore.axis * (t_clamped - t_ax);
                let rad = rel - bore.axis * t_ax;
                if rad.len_sq() > 1e-16 {
                    sample_pts.push((p_in, rad.normalized()));
                }
            }
        }
        let mut bore_best = f64::INFINITY;
        for (orig, dir) in sample_pts {
            if let Some((dist, hit_p)) = ray_cast_bvh(&bvh, &tris, orig, dir, max_t, 1e-3, &skip_face, &tri_face) {
                if dist < bore_best {
                    bore_best = dist;
                }
                if dist < best_wall {
                    best_wall = dist;
                    best_witness = orig;
                    best_hit = hit_p;
                }
            }
        }
        if bore_best.is_finite() {
            checked += 1;
        }
    }

    if !best_wall.is_finite() {
        return Err("wall_around_hole: could not measure radial wall from bore to outer surface".into());
    }
    Ok(HoleWallReport {
        min_wall: best_wall,
        holes_checked: checked,
        witness: best_witness.to_array(),
        outer_hit: best_hit.to_array(),
    })
}

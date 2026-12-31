//! Clean-room flat triangle AABB BVH with exact Voronoi closest-point-on-triangle
//! queries for deterministic symmetric surface error measurement.

use crate::math::{Aabb, Vec3};
use mmcad_ir::IrMesh;

#[derive(Debug, Clone)]
struct BvhNode {
    aabb: Aabb,
    left: u32,
    right: u32,
    start: u32,
    count: u32,
}

/// Immutable median-split triangle bounding volume hierarchy.
pub struct TriBvh {
    tris: Vec<[Vec3; 3]>,
    order: Vec<usize>,
    nodes: Vec<BvhNode>,
}

/// Exact squared distance from point `p` to segment `(u, v)`.
#[inline]
fn point_segment_dist_sq(p: Vec3, u: Vec3, v: Vec3) -> f64 {
    let uv = v - u;
    let len_sq = uv.len_sq();
    if len_sq <= 1e-30 || !len_sq.is_finite() {
        return p.dist_sq(u);
    }
    let t = ((p - u).dot(uv) / len_sq).clamp(0.0, 1.0);
    p.dist_sq(u + uv * t)
}

#[inline]
fn degenerate_tri_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    point_segment_dist_sq(p, a, b)
        .min(point_segment_dist_sq(p, b, c))
        .min(point_segment_dist_sq(p, c, a))
}

/// Exact squared distance from point `p` to triangle `(a, b, c)` (standard Voronoi region test).
pub fn point_triangle_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    if ab.cross(ac).len_sq() <= 1e-30 {
        return degenerate_tri_dist_sq(p, a, b, c);
    }
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return p.dist_sq(a);
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return p.dist_sq(b);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom_ab = d1 - d3;
        if denom_ab <= 1e-30 || !denom_ab.is_finite() {
            return degenerate_tri_dist_sq(p, a, b, c);
        }
        let v = d1 / denom_ab;
        return p.dist_sq(a + ab * v);
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return p.dist_sq(c);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom_ac = d2 - d6;
        if denom_ac <= 1e-30 || !denom_ac.is_finite() {
            return degenerate_tri_dist_sq(p, a, b, c);
        }
        let w = d2 / denom_ac;
        return p.dist_sq(a + ac * w);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom_bc = (d4 - d3) + (d5 - d6);
        if denom_bc <= 1e-30 || !denom_bc.is_finite() {
            return degenerate_tri_dist_sq(p, a, b, c);
        }
        let w = (d4 - d3) / denom_bc;
        return p.dist_sq(b + (c - b) * w);
    }

    let denom = va + vb + vc;
    if denom.abs() <= 1e-30 || !denom.is_finite() {
        return degenerate_tri_dist_sq(p, a, b, c);
    }
    let inv = 1.0 / denom;
    let v = vb * inv;
    let w = vc * inv;
    p.dist_sq(a + ab * v + ac * w)
}

impl TriBvh {
    /// Build a BVH from an [`IrMesh`] (fan-triangulating any n-gons).
    pub fn from_mesh(mesh: &IrMesh) -> Self {
        let mut tris = Vec::with_capacity(mesh.triangle_count());
        for f in &mesh.faces {
            if f.verts.len() < 3 {
                continue;
            }
            let p0 = Vec3::from_array(mesh.verts[f.verts[0]]);
            for i in 1..(f.verts.len() - 1) {
                let p1 = Vec3::from_array(mesh.verts[f.verts[i]]);
                let p2 = Vec3::from_array(mesh.verts[f.verts[i + 1]]);
                tris.push([p0, p1, p2]);
            }
        }
        Self::from_tris(tris)
    }

    pub fn from_tris(tris: Vec<[Vec3; 3]>) -> Self {
        let n = tris.len();
        let mut order: Vec<usize> = (0..n).collect();
        let mut nodes = Vec::with_capacity(n.saturating_mul(2).max(1));
        if n > 0 {
            let mut centroids = Vec::with_capacity(n);
            let mut boxes = Vec::with_capacity(n);
            for t in &tris {
                let mut bb = Aabb {
                    min: t[0],
                    max: t[0],
                };
                bb.include(t[1]);
                bb.include(t[2]);
                boxes.push(bb);
                centroids.push((t[0] + t[1] + t[2]) * (1.0 / 3.0));
            }
            Self::build(&mut order, 0, n, &boxes, &centroids, &mut nodes);
        }
        Self { tris, order, nodes }
    }

    fn build(
        order: &mut [usize],
        start: usize,
        end: usize,
        boxes: &[Aabb],
        centroids: &[Vec3],
        nodes: &mut Vec<BvhNode>,
    ) -> u32 {
        let mut bb = boxes[order[start]];
        let mut cbb = Aabb {
            min: centroids[order[start]],
            max: centroids[order[start]],
        };
        for &ti in &order[start + 1..end] {
            bb = bb.union(boxes[ti]);
            cbb.include(centroids[ti]);
        }
        let count = end - start;
        let idx = nodes.len() as u32;
        if count <= 4 {
            nodes.push(BvhNode {
                aabb: bb,
                left: u32::MAX,
                right: u32::MAX,
                start: start as u32,
                count: count as u32,
            });
            return idx;
        }
        let ext = cbb.size();
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let slice = &mut order[start..end];
        slice.sort_by(|&a, &b| {
            centroids[a]
                .component(axis)
                .total_cmp(&centroids[b].component(axis))
                .then_with(|| a.cmp(&b))
        });
        let mid = start + count / 2;
        nodes.push(BvhNode {
            aabb: bb,
            left: u32::MAX,
            right: u32::MAX,
            start: 0,
            count: 0,
        });
        let left = Self::build(order, start, mid, boxes, centroids, nodes);
        let right = Self::build(order, mid, end, boxes, centroids, nodes);
        nodes[idx as usize].left = left;
        nodes[idx as usize].right = right;
        idx
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Exact squared distance from `p` to the nearest triangle in the BVH.
    pub fn nearest_dist_sq(&self, p: Vec3) -> f64 {
        if self.nodes.is_empty() {
            return f64::INFINITY;
        }
        let mut best = f64::INFINITY;
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if node.aabb.dist_sq_to_point(p) >= best {
                continue;
            }
            if node.count > 0 {
                let s = node.start as usize;
                let e = s + node.count as usize;
                for &ti in &self.order[s..e] {
                    let t = self.tris[ti];
                    let d2 = point_triangle_dist_sq(p, t[0], t[1], t[2]);
                    if d2 < best {
                        best = d2;
                    }
                }
            } else {
                let l = node.left;
                let r = node.right;
                let dl = self.nodes[l as usize].aabb.dist_sq_to_point(p);
                let dr = self.nodes[r as usize].aabb.dist_sq_to_point(p);
                if dl < dr {
                    if dr < best {
                        stack.push(r);
                    }
                    if dl < best {
                        stack.push(l);
                    }
                } else {
                    if dl < best {
                        stack.push(l);
                    }
                    if dr < best {
                        stack.push(r);
                    }
                }
            }
        }
        best
    }
}

fn collect_samples(mesh: &IrMesh) -> Vec<Vec3> {
    let mut pts = Vec::with_capacity(mesh.verts.len() + mesh.faces.len());
    for v in &mesh.verts {
        pts.push(Vec3::from_array(*v));
    }
    for f in &mesh.faces {
        if f.verts.len() < 3 {
            continue;
        }
        let p0 = Vec3::from_array(mesh.verts[f.verts[0]]);
        for i in 1..(f.verts.len() - 1) {
            let p1 = Vec3::from_array(mesh.verts[f.verts[i]]);
            let p2 = Vec3::from_array(mesh.verts[f.verts[i + 1]]);
            pts.push((p0 + p1 + p2) * (1.0 / 3.0));
        }
    }
    pts
}

/// Compute symmetric surface deviation `(max_error, rms_error)` between `a` and `b`
/// by querying all vertices and triangle centroids in both directions.
pub fn symmetric_surface_error(a: &IrMesh, b: &IrMesh) -> (f64, f64) {
    if a.faces.is_empty() || b.faces.is_empty() {
        return (0.0, 0.0);
    }
    let bvh_a = TriBvh::from_mesh(a);
    let bvh_b = TriBvh::from_mesh(b);
    let samples_a = collect_samples(a);
    let samples_b = collect_samples(b);
    let mut max_d2 = 0.0f64;
    let mut sum_d2 = 0.0f64;
    let mut count = 0usize;
    for p in samples_a {
        let d2 = bvh_b.nearest_dist_sq(p);
        if d2.is_finite() {
            if d2 > max_d2 {
                max_d2 = d2;
            }
            sum_d2 += d2;
            count += 1;
        }
    }
    for p in samples_b {
        let d2 = bvh_a.nearest_dist_sq(p);
        if d2.is_finite() {
            if d2 > max_d2 {
                max_d2 = d2;
            }
            sum_d2 += d2;
            count += 1;
        }
    }
    if count == 0 {
        (0.0, 0.0)
    } else {
        (max_d2.sqrt(), (sum_d2 / count as f64).sqrt())
    }
}

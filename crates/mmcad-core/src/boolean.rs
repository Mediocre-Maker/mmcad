//! Ultra-fast, zero-HashMap, tolerance-guided BVH-localized CSG boolean engine
//! with deterministic repair pipeline and perturbation retry.
//!
//! Algorithm (inspired by Zhou et al. 2016 "Mesh Arrangements for Solid Geometry"):
//! 1. Normalize operands into a shared unit cube around their combined AABB center so all
//!    floating-point tolerances stay scale-invariant across arbitrary part dimensions.
//! 2. Build lightweight flat binary AABB-BVHs over triangles of A and B (~20-50 us).
//! 3. Partition A into A_hit (triangles whose AABB overlaps at least one triangle of B)
//!    and A_far (guaranteed non-intersecting!). Do the same for B -> B_hit, B_far.
//! 4. Classify A_far against solid B (and B_far against solid A) in O(log N) per triangle
//!    using BVH-accelerated ray-parity / Generalized Winding Number (no splitting ever!).
//! 5. Subdivide ONLY each triangle `ta` in A_hit against ONLY the ~2-8 triangles `tb` of B
//!    that actually overlap `ta`'s AABB (and vice versa for B_hit) using stack-inline
//!    `SmallVec<[Vec3; 8]>` polygons — zero global BSP fragmentation, zero String clones!
//! 6. Classify each tiny subdivided fragment via BVH winding number (with coplanar
//!    normal tie-breaking when a fragment lies on a face of the opposing mesh).
//! 7. Sort-based spatial vertex welding + deterministic opposing-tri cancellation +
//!    spatial-grid T-junction elimination + seam snapping + folded-flap pruning.
//! 8. Deterministic perturbation retry (2 nudged `(shift, scale)` attempts) on grazing curved seams,
//!    un-normalizing the final mesh back to world coordinates.

use crate::invariants::face_components;
use crate::math::{Aabb, Vec3};
use crate::mesh::{edge_key, Face, LineageId, PolyMesh};
use crate::spatial::AabbBvh;
use smallvec::SmallVec;
use std::f64::consts::PI;

const PLANE_EPS: f64 = 1e-7;
const COPLANAR_EPS: f64 = 2e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoolOp {
    Union,
    Difference,
    Intersect,
}

#[derive(Debug, Clone, Copy)]
struct Tri {
    v: [Vec3; 3],
    normal: Vec3,
    w: f64,
    aabb: Aabb,
    centroid: Vec3,
    tag_idx: u32,
    lineage: LineageId,
    mat_id: u16,
    crease_encode: u16,
}

impl Tri {
    #[inline]
    fn from_verts_tol(
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
        tag_idx: u32,
        lineage: LineageId,
        mat_id: u16,
        min_cross: f64,
    ) -> Option<Self> {
        Self::from_verts_tol_crease(v0, v1, v2, tag_idx, lineage, mat_id, 0, min_cross)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn from_verts_tol_crease(
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
        tag_idx: u32,
        lineage: LineageId,
        mat_id: u16,
        crease_encode: u16,
        min_cross: f64,
    ) -> Option<Self> {
        let n = (v1 - v0).cross(v2 - v0);
        let l = n.len();
        if !l.is_finite() || l < min_cross {
            return None;
        }
        let normal = n / l;
        let w = normal.dot(v0);
        let aabb = Aabb {
            min: v0.min(v1).min(v2),
            max: v0.max(v1).max(v2),
        };
        let centroid = (v0 + v1 + v2) * (1.0 / 3.0);
        Some(Self {
            v: [v0, v1, v2],
            normal,
            w,
            aabb,
            centroid,
            tag_idx,
            lineage,
            mat_id,
            crease_encode,
        })
    }
}

/// Wrapper over shared `AabbBvh` providing triangle overlap & ray/winding queries.
struct TriBvh(AabbBvh);

impl TriBvh {
    fn build(tris: &[Tri]) -> Self {
        let aabbs: Vec<Aabb> = tris.iter().map(|t| t.aabb).collect();
        Self(AabbBvh::build(&aabbs))
    }

    /// Collect all triangle indices whose AABB overlaps `query` (within `eps`).
    #[inline]
    fn query_aabb(&self, query: &Aabb, eps: f64, out: &mut Vec<u32>) {
        self.0.query_aabb(query, eps, usize::MAX, out);
    }

    /// Fast O(log N) exact ray-parity inside test along a non-axis-aligned golden-ratio ray.
    /// If ray 1 grazes an edge/vertex, tries a second independent irrational ray in O(log N)
    /// before falling back to exact Generalized Winding Number.
    #[inline]
    fn point_inside(&self, tris: &[Tri], p: Vec3) -> bool {
        bvh_point_inside_filtered(&self.0, &self.0.root_aabb, tris, None, 0, p)
    }
}

fn bvh_point_inside_filtered(
    bvh: &AabbBvh,
    comp_bb: &Aabb,
    tris: &[Tri],
    tri_comp: Option<&[u32]>,
    target_comp: u32,
    p: Vec3,
) -> bool {
    if bvh.nodes.is_empty() || !comp_bb.overlaps(&Aabb { min: p, max: p }, 1e-6) {
        return false;
    }
    const RAYS: [(Vec3, Vec3); 2] = [
        (
            Vec3 { x: 0.7310552815, y: 0.5178911243, z: 0.4442371891 },
            Vec3 { x: 1.0 / 0.7310552815, y: 1.0 / 0.5178911243, z: 1.0 / 0.4442371891 },
        ),
        (
            Vec3 { x: 0.3917284512, y: 0.8129471638, z: 0.4309184726 },
            Vec3 { x: 1.0 / 0.3917284512, y: 1.0 / 0.8129471638, z: 1.0 / 0.4309184726 },
        ),
    ];

    let mut stack: SmallVec<[u32; 64]> = SmallVec::new();
    for &(ray_dir, inv_dir) in &RAYS {
        let mut hits = 0u32;
        let mut grazing = false;
        stack.clear();
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &bvh.nodes[ni as usize];
            if !ray_hits_aabb(p, inv_dir, &node.aabb) {
                continue;
            }
            if node.count > 0 {
                let s = node.left as usize;
                let e = s + node.count as usize;
                for &ti in &bvh.indices[s..e] {
                    if let Some(tc) = tri_comp {
                        if tc[ti as usize] != target_comp {
                            continue;
                        }
                    }
                    let t = &tris[ti as usize];
                    if !ray_hits_aabb_padded(p, inv_dir, &t.aabb, 1e-4) {
                        continue;
                    }
                    match ray_tri_intersect(p, ray_dir, t.v[0], t.v[1], t.v[2]) {
                        RayHit::Hit => hits += 1,
                        RayHit::Graze => {
                            grazing = true;
                            break;
                        }
                        RayHit::Miss => {}
                    }
                }
                if grazing {
                    break;
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        if !grazing {
            return (hits & 1) == 1;
        }
    }
    // Exact Generalized Winding Number fallback (Jacobson et al. 2013)
    let wn = if let Some(tc) = tri_comp {
        let mut sum = 0.0;
        for (idx, t) in tris.iter().enumerate() {
            if tc[idx] != target_comp {
                continue;
            }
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
        sum / (4.0 * PI)
    } else {
        winding_number(tris, p)
    };
    wn.abs() > 0.5
}

#[inline]
fn ray_hits_aabb(p: Vec3, inv_d: Vec3, bb: &Aabb) -> bool {
    // Since inv_d > 0 on all 3 axes, tmin/tmax are branchless!
    let tx0 = (bb.min.x - p.x) * inv_d.x;
    let tx1 = (bb.max.x - p.x) * inv_d.x;
    let ty0 = (bb.min.y - p.y) * inv_d.y;
    let ty1 = (bb.max.y - p.y) * inv_d.y;
    let tz0 = (bb.min.z - p.z) * inv_d.z;
    let tz1 = (bb.max.z - p.z) * inv_d.z;
    let tmin = tx0.max(ty0).max(tz0);
    let tmax = tx1.min(ty1).min(tz1);
    tmax >= tmin.max(0.0) - 1e-9
}

/// Conservative padded slab test (pad >> all ray_tri_intersect tolerances) used as a
/// pure Miss-prefilter: never rejects a triangle that could report Hit or Graze.
#[inline]
fn ray_hits_aabb_padded(p: Vec3, inv_d: Vec3, bb: &Aabb, pad: f64) -> bool {
    let tx0 = (bb.min.x - pad - p.x) * inv_d.x;
    let tx1 = (bb.max.x + pad - p.x) * inv_d.x;
    let ty0 = (bb.min.y - pad - p.y) * inv_d.y;
    let ty1 = (bb.max.y + pad - p.y) * inv_d.y;
    let tz0 = (bb.min.z - pad - p.z) * inv_d.z;
    let tz1 = (bb.max.z + pad - p.z) * inv_d.z;
    let tmin = tx0.max(ty0).max(tz0);
    let tmax = tx1.min(ty1).min(tz1);
    tmax >= tmin.max(0.0)
}

enum RayHit {
    Miss,
    Hit,
    Graze,
}

#[inline]
fn ray_tri_intersect(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> RayHit {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-11 {
        // Ray parallel to triangle plane
        let dist = (orig - v0).dot(e1.cross(e2).normalized()).abs();
        return if dist < 1e-7 { RayHit::Graze } else { RayHit::Miss };
    }
    let f = 1.0 / a;
    let s = orig - v0;
    let u = f * s.dot(h);
    if u < -1e-6 || u > 1.0 + 1e-6 {
        return RayHit::Miss;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return RayHit::Miss;
    }
    let t = f * e2.dot(q);
    if t < -1e-6 {
        return RayHit::Miss;
    }
    if t < 1e-6 || u < 1e-6 || v < 1e-6 || u + v > 1.0 - 1e-6 {
        return RayHit::Graze;
    }
    RayHit::Hit
}

fn winding_number(tris: &[Tri], p: Vec3) -> f64 {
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
    sum / (4.0 * PI)
}

/// Compute the 1D interval `[min, max]` along `dir` where triangle `v` intersects a plane
/// given vertex signed distances `d` to that plane. Returns `None` if all vertices are
/// strictly on one side of the plane.
#[inline]
fn tri_plane_interval(v: &[Vec3; 3], d: [f64; 3], dir: Vec3, eps: f64) -> Option<(f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut any = false;
    for i in 0..3 {
        let di = d[i];
        if di.abs() <= eps {
            let t = dir.dot(v[i]);
            lo = lo.min(t);
            hi = hi.max(t);
            any = true;
        }
        let j = (i + 1) % 3;
        let dj = d[j];
        if (di > eps && dj < -eps) || (di < -eps && dj > eps) {
            let s = (di / (di - dj)).clamp(0.0, 1.0);
            let p = v[i].lerp(v[j], s);
            let t = dir.dot(p);
            lo = lo.min(t);
            hi = hi.max(t);
            any = true;
        }
    }
    if any { Some((lo, hi)) } else { None }
}

/// Fast 2D Separating Axis Test for two coplanar triangles sharing normal `n`.
#[inline]
fn coplanar_tris_overlap(ta: &Tri, tb: &Tri, n: Vec3) -> bool {
    for (p, q) in [(ta, tb), (tb, ta)] {
        for i in 0..3 {
            let a = p.v[i];
            let b = p.v[(i + 1) % 3];
            let c = p.v[(i + 2) % 3];
            // Outward normal in plane
            let mut en = (b - a).cross(n);
            if en.dot(c - a) > 0.0 {
                en = -en;
            }
            let l = en.len();
            if l < 1e-12 {
                continue;
            }
            let en = en / l;
            let w = en.dot(a);
            if en.dot(q.v[0]) - w > COPLANAR_EPS
                && en.dot(q.v[1]) - w > COPLANAR_EPS
                && en.dot(q.v[2]) - w > COPLANAR_EPS
            {
                return false;
            }
        }
    }
    true
}

type PolyVerts = SmallVec<[Vec3; 8]>;

/// Split a convex polygon (moved by value with cached AABB — zero clones when unsplit!) by plane
/// `(n, w)` ONLY IF its AABB overlaps `cut_aabb` AND its cut segment along `line_dir` overlaps
/// `[seg_lo, seg_hi]` (within `1e-5`). Prevents O(k^2) distant shattering!
#[inline]
fn split_poly_by_plane_guarded(
    poly: PolyVerts,
    p_bb: Aabb,
    n: Vec3,
    w: f64,
    line_dir: Vec3,
    seg_lo: f64,
    seg_hi: f64,
    cut_aabb: &Aabb,
    out: &mut Vec<(PolyVerts, Aabb)>,
) {
    if !p_bb.overlaps(cut_aabb, 1e-5) {
        out.push((poly, p_bb));
        return;
    }
    let len = poly.len();
    let mut has_pos = false;
    let mut has_neg = false;
    let mut dists: SmallVec<[f64; 8]> = SmallVec::with_capacity(len);
    for &v in &poly {
        let d = n.dot(v) - w;
        dists.push(d);
        if d > PLANE_EPS {
            has_pos = true;
        } else if d < -PLANE_EPS {
            has_neg = true;
        }
    }
    if !(has_pos && has_neg) {
        out.push((poly, p_bb));
        return;
    }

    // Fast pre-check: compute only the cut interval [p_lo, p_hi] before allocating front/back
    let mut p_lo = f64::INFINITY;
    let mut p_hi = f64::NEG_INFINITY;
    for i in 0..len {
        let di = dists[i];
        if di.abs() <= PLANE_EPS {
            let t = line_dir.dot(poly[i]);
            p_lo = p_lo.min(t);
            p_hi = p_hi.max(t);
        }
        let j = (i + 1) % len;
        let dj = dists[j];
        if (di > PLANE_EPS && dj < -PLANE_EPS) || (di < -PLANE_EPS && dj > PLANE_EPS) {
            let s = (di / (di - dj)).clamp(0.0, 1.0);
            let p = poly[i].lerp(poly[j], s);
            let t = line_dir.dot(p);
            p_lo = p_lo.min(t);
            p_hi = p_hi.max(t);
        }
    }
    if p_hi < seg_lo - 1e-5 || p_lo > seg_hi + 1e-5 {
        out.push((poly, p_bb));
        return;
    }

    let mut front: PolyVerts = SmallVec::with_capacity(len + 1);
    let mut back: PolyVerts = SmallVec::with_capacity(len + 1);
    let mut f_bb = Aabb::empty();
    let mut b_bb = Aabb::empty();
    for i in 0..len {
        let j = (i + 1) % len;
        let di = dists[i];
        let dj = dists[j];
        let vi = poly[i];
        let vj = poly[j];
        if di >= -PLANE_EPS {
            front.push(vi);
            f_bb.include(vi);
        }
        if di <= PLANE_EPS {
            back.push(vi);
            b_bb.include(vi);
        }
        if (di > PLANE_EPS && dj < -PLANE_EPS) || (di < -PLANE_EPS && dj > PLANE_EPS) {
            let s = (di / (di - dj)).clamp(0.0, 1.0);
            let p = vi.lerp(vj, s);
            front.push(p);
            f_bb.include(p);
            back.push(p);
            b_bb.include(p);
        }
    }
    if front.len() >= 3 {
        out.push((front, f_bb));
    }
    if back.len() >= 3 {
        out.push((back, b_bb));
    }
}

struct CutPlane {
    n: Vec3,
    w: f64,
    line_dir: Vec3,
    seg_lo: f64,
    seg_hi: f64,
    aabb: Aabb,
}

/// Clip a single triangle `ta` against ONLY the deduplicated local planes of opposing triangles
/// `other_tris[cand]` that ACTUALLY intersect `ta` in 3D (Möller 1997 interval test + plane merge).
fn subdivide_tri_local(
    ta: &Tri,
    cands: &[u32],
    other_tris: &[Tri],
    scratch_a: &mut Vec<(PolyVerts, Aabb)>,
    scratch_b: &mut Vec<(PolyVerts, Aabb)>,
    cuts: &mut Vec<CutPlane>,
) -> bool {
    scratch_a.clear();
    let mut init: PolyVerts = SmallVec::new();
    init.extend_from_slice(&ta.v);
    scratch_a.push((init, ta.aabb));
    cuts.clear();

    for &ci in cands {
        let tb = &other_tris[ci as usize];
        let d0 = ta.normal.dot(tb.v[0]) - ta.w;
        let d1 = ta.normal.dot(tb.v[1]) - ta.w;
        let d2 = ta.normal.dot(tb.v[2]) - ta.w;
        if (d0 > COPLANAR_EPS && d1 > COPLANAR_EPS && d2 > COPLANAR_EPS)
            || (d0 < -COPLANAR_EPS && d1 < -COPLANAR_EPS && d2 < -COPLANAR_EPS)
        {
            continue;
        }
        let dot_n = ta.normal.dot(tb.normal).abs();
        if dot_n > 1.0 - 1e-5 {
            // Project near-coplanar triangle onto `ta`'s plane so ~1e-6 offset still cuts cleanly
            let tb_proj = Tri {
                v: [
                    tb.v[0] - ta.normal * d0,
                    tb.v[1] - ta.normal * d1,
                    tb.v[2] - ta.normal * d2,
                ],
                ..*tb
            };
            if !coplanar_tris_overlap(ta, &tb_proj, ta.normal) {
                continue;
            }
            for ei in 0..3 {
                let va = tb_proj.v[ei];
                let vb = tb_proj.v[(ei + 1) % 3];
                let edge = vb - va;
                let elen = edge.len();
                if elen < 1e-12 {
                    continue;
                }
                let edge_dir = edge / elen;
                let en = edge.cross(ta.normal).normalized();
                if en.len_sq() < 1e-12 {
                    continue;
                }
                let ew = en.dot(va);
                let s0 = edge_dir.dot(va);
                let s1 = edge_dir.dot(vb);
                let (seg_lo, seg_hi) = if s0 <= s1 { (s0, s1) } else { (s1, s0) };
                let pad = Vec3::splat(COPLANAR_EPS);
                let ebb = Aabb { min: va.min(vb) - pad, max: va.max(vb) + pad };
                push_or_merge_cut(cuts, en, ew, edge_dir, seg_lo, seg_hi, ebb);
            }
        } else {
            let e0 = tb.normal.dot(ta.v[0]) - tb.w;
            let e1 = tb.normal.dot(ta.v[1]) - tb.w;
            let e2 = tb.normal.dot(ta.v[2]) - tb.w;
            if (e0 > COPLANAR_EPS && e1 > COPLANAR_EPS && e2 > COPLANAR_EPS)
                || (e0 < -COPLANAR_EPS && e1 < -COPLANAR_EPS && e2 < -COPLANAR_EPS)
            {
                continue;
            }
            let line_dir = ta.normal.cross(tb.normal);
            let llen = line_dir.len();
            if llen < 1e-12 {
                continue;
            }
            let line_dir = line_dir / llen;
            let Some((tb_lo, tb_hi)) = tri_plane_interval(&tb.v, [d0, d1, d2], line_dir, COPLANAR_EPS) else {
                continue;
            };
            let Some((ta_lo, ta_hi)) = tri_plane_interval(&ta.v, [e0, e1, e2], line_dir, COPLANAR_EPS) else {
                continue;
            };
            if ta_hi < tb_lo - 1e-5 || tb_hi < ta_lo - 1e-5 {
                continue;
            }
            push_or_merge_cut(cuts, tb.normal, tb.w, line_dir, tb_lo, tb_hi, tb.aabb);
        }
    }

    let mut did_split = false;
    for cut in cuts.iter() {
        // Hard OOM guard on pathological/self-intersecting fuzzed meshes
        if scratch_a.len() >= 4096 {
            break;
        }
        let prev_len = scratch_a.len();
        scratch_b.clear();
        for (p, p_bb) in scratch_a.drain(..) {
            split_poly_by_plane_guarded(p, p_bb, cut.n, cut.w, cut.line_dir, cut.seg_lo, cut.seg_hi, &cut.aabb, scratch_b);
        }
        if scratch_b.len() > prev_len {
            did_split = true;
        }
        std::mem::swap(scratch_a, scratch_b);
    }
    did_split
}

#[inline]
fn push_or_merge_cut(
    cuts: &mut Vec<CutPlane>,
    mut n: Vec3,
    mut w: f64,
    mut line_dir: Vec3,
    mut seg_lo: f64,
    mut seg_hi: f64,
    aabb: Aabb,
) {
    // Canonicalize normal sign so coplanar opposing tris merge cleanly
    let flip = if n.x.abs() > 1e-7 {
        n.x < 0.0
    } else if n.y.abs() > 1e-7 {
        n.y < 0.0
    } else {
        n.z < 0.0
    };
    if flip {
        n = -n;
        w = -w;
    }
    for c in cuts.iter_mut() {
        if c.n.dot(n) > 1.0 - 1e-8 && (c.w - w).abs() < 1e-6 {
            // Same plane! Align line_dir sign and merge interval if overlapping/adjacent
            let d = c.line_dir.dot(line_dir);
            if d.abs() > 1.0 - 1e-6 {
                if d < 0.0 {
                    let (lo, hi) = (-seg_hi, -seg_lo);
                    seg_lo = lo;
                    seg_hi = hi;
                    line_dir = -line_dir;
                }
                if seg_hi >= c.seg_lo - 1e-4 && seg_lo <= c.seg_hi + 1e-4 {
                    c.seg_lo = c.seg_lo.min(seg_lo);
                    c.seg_hi = c.seg_hi.max(seg_hi);
                    c.aabb.min = c.aabb.min.min(aabb.min);
                    c.aabb.max = c.aabb.max.max(aabb.max);
                    return;
                }
            }
        }
    }
    cuts.push(CutPlane { n, w, line_dir, seg_lo, seg_hi, aabb });
}

#[inline]
fn point_in_tri_3d(p: Vec3, t: &Tri) -> bool {
    let e0 = t.v[1] - t.v[0];
    let e1 = t.v[2] - t.v[1];
    let e2 = t.v[0] - t.v[2];
    let c0 = e0.cross(p - t.v[0]).dot(t.normal);
    let c1 = e1.cross(p - t.v[1]).dot(t.normal);
    let c2 = e2.cross(p - t.v[2]).dot(t.normal);
    c0 >= -1e-6 * e0.len() && c1 >= -1e-6 * e1.len() && c2 >= -1e-6 * e2.len()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Loc {
    Outside,
    Inside,
    CoplanarSame,
    CoplanarOpp,
}

fn classify_point_vs_mesh(
    p: Vec3,
    n_p: Vec3,
    other_tris: &[Tri],
    other_bvh: &TriBvh,
    local_cands: &[u32],
) -> Loc {
    // Check if `p` lies on a coplanar triangle of `other` (matching subdivide COPLANAR_EPS)
    for &ci in local_cands {
        let tb = &other_tris[ci as usize];
        let dn = n_p.dot(tb.normal);
        let dp = tb.normal.dot(p) - tb.w;
        if dn.abs() > 1.0 - 1e-5 && dp.abs() <= COPLANAR_EPS {
            let p_proj = p - tb.normal * dp;
            if point_in_tri_3d(p_proj, tb) {
                return if dn > 0.0 {
                    Loc::CoplanarSame
                } else {
                    Loc::CoplanarOpp
                };
            }
        }
    }
    if other_bvh.point_inside(other_tris, p) {
        Loc::Inside
    } else {
        Loc::Outside
    }
}

/// Decide whether a fragment from side A (is_a=true) or side B (is_a=false) is kept,
/// and whether its winding should be flipped.
#[inline]
fn keep_decision(op: BoolOp, is_a: bool, loc: Loc) -> Option<bool> {
    match (op, is_a, loc) {
        // Union: keep A outside B (plus coplanar-same on A); keep B strictly outside A
        (BoolOp::Union, true, Loc::Outside | Loc::CoplanarSame) => Some(false),
        (BoolOp::Union, false, Loc::Outside) => Some(false),

        // Difference (A - B): keep A outside B (plus coplanar-opp on A); keep B inside A (flipped!)
        (BoolOp::Difference, true, Loc::Outside | Loc::CoplanarOpp) => Some(false),
        (BoolOp::Difference, false, Loc::Inside) => Some(true),

        // Intersect (A ∩ B): keep A inside B (plus coplanar-same on A); keep B strictly inside A
        (BoolOp::Intersect, true, Loc::Inside | Loc::CoplanarSame) => Some(false),
        (BoolOp::Intersect, false, Loc::Inside) => Some(false),

        _ => None,
    }
}

struct OutTri {
    v: [Vec3; 3],
    tag_idx: u32,
    lineage: LineageId,
    mat_id: u16,
    crease_encode: u16,
    from_b: bool,
}

#[allow(clippy::too_many_arguments)]
fn emit_poly_tris(
    poly: &PolyVerts,
    normal: Vec3,
    flip: bool,
    tag_idx: u32,
    lineage: LineageId,
    mat_id: u16,
    crease_encode: u16,
    from_b: bool,
    out: &mut Vec<OutTri>,
) {
    // Deduplicate & drop strictly collinear boundary points
    let mut pts: PolyVerts = SmallVec::with_capacity(poly.len());
    for &v in poly {
        if pts.last().map_or(true, |&prev| (v - prev).len_sq() > 1e-14) {
            pts.push(v);
        }
    }
    while pts.len() > 1 && (*pts.first().unwrap() - *pts.last().unwrap()).len_sq() <= 1e-14 {
        pts.pop();
    }
    let mut changed = true;
    while changed && pts.len() >= 3 {
        changed = false;
        let n = pts.len();
        for i in 0..n {
            let prev = pts[(i + n - 1) % n];
            let curr = pts[i];
            let next = pts[(i + 1) % n];
            let seg = next - prev;
            let sl = seg.len();
            let h = if sl > 1e-12 {
                (curr - prev).cross(seg).len() / sl
            } else {
                0.0
            };
            if h < 1e-7 {
                pts.remove(i);
                changed = true;
                break;
            }
        }
    }
    if pts.len() < 3 {
        return;
    }
    if pts.len() == 3 {
        let (a, b, c) = if flip { (pts[0], pts[2], pts[1]) } else { (pts[0], pts[1], pts[2]) };
        let area2 = (b - a).cross(c - a).len();
        let max_e = (b - a).len().max((c - b).len()).max((a - c).len()).max(1e-12);
        if area2 / max_e > 1e-8 {
            out.push(OutTri { v: [a, b, c], tag_idx, lineage, mat_id, crease_encode, from_b });
        }
        return;
    }
    // Max-min-height ear triangulation of convex polygon
    while pts.len() > 3 {
        let k = pts.len();
        let mut best_i = 0;
        let mut best_h = -1.0f64;
        for i in 0..k {
            let a = pts[(i + k - 1) % k];
            let b = pts[i];
            let c = pts[(i + 1) % k];
            let cross = (b - a).cross(c - a);
            if cross.dot(normal) <= 0.0 {
                continue;
            }
            let area2 = cross.len();
            let max_e = (b - a).len().max((c - b).len()).max((a - c).len()).max(1e-12);
            let h = area2 / max_e;
            if h > best_h {
                best_h = h;
                best_i = i;
            }
        }
        let a = pts[(best_i + k - 1) % k];
        let b = pts[best_i];
        let c = pts[(best_i + 1) % k];
        if best_h > 1e-8 {
            let v = if flip { [a, c, b] } else { [a, b, c] };
            out.push(OutTri { v, tag_idx, lineage, mat_id, crease_encode, from_b });
        }
        pts.remove(best_i);
    }
    let (a, b, c) = if flip { (pts[0], pts[2], pts[1]) } else { (pts[0], pts[1], pts[2]) };
    let area2 = (b - a).cross(c - a).len();
    let max_e = (b - a).len().max((c - b).len()).max((a - c).len()).max(1e-12);
    if area2 / max_e > 1e-8 {
        out.push(OutTri { v: [a, b, c], tag_idx, lineage, mat_id, crease_encode, from_b });
    }
}

fn intern_tags(
    tags: &SmallVec<[String; 2]>,
    extra_tag: Option<&str>,
    slot: &Option<String>,
    tag_table: &mut Vec<(SmallVec<[String; 2]>, Option<String>)>,
) -> u32 {
    // Fast-path lookup against existing unique (tag_set, slot) pairs (typically only 4-10 per mesh!)
    if extra_tag.is_none() {
        if let Some(pos) = tag_table
            .iter()
            .position(|(existing, es)| existing.as_slice() == tags.as_slice() && es == slot)
        {
            return pos as u32;
        }
        let id = tag_table.len() as u32;
        tag_table.push((tags.clone(), slot.clone()));
        return id;
    }
    let et = extra_tag.unwrap();
    let has_et = tags.iter().any(|x| x == et);
    if has_et {
        if let Some(pos) = tag_table
            .iter()
            .position(|(existing, es)| existing.as_slice() == tags.as_slice() && es == slot)
        {
            return pos as u32;
        }
        let id = tag_table.len() as u32;
        tag_table.push((tags.clone(), slot.clone()));
        return id;
    }
    let mut full = tags.clone();
    full.push(et.to_string());
    if let Some(pos) = tag_table
        .iter()
        .position(|(existing, es)| existing.as_slice() == full.as_slice() && es == slot)
    {
        return pos as u32;
    }
    let id = tag_table.len() as u32;
    tag_table.push((full, slot.clone()));
    id
}

fn extract_tris(
    mesh: &PolyMesh,
    extra_tag: Option<&str>,
    mat_remap: &[u16],
    mixed_crease: bool,
    tag_table: &mut Vec<(SmallVec<[String; 2]>, Option<String>)>,
) -> Vec<Tri> {
    let default_code = if mesh.smooth_angle_deg.is_some() {
        crate::mesh::encode_crease_angle(mesh.smooth_angle_deg)
    } else if mixed_crease {
        1
    } else {
        0
    };
    let mut out = Vec::with_capacity(mesh.faces.len() * 2);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let tid = intern_tags(&f.tags, extra_tag, &f.slot, tag_table);
        let mid = if mat_remap.is_empty() {
            f.mat_id
        } else {
            mat_remap.get(f.mat_id as usize).copied().unwrap_or(0)
        };
        let crease_code = if f.crease_encode != 0 {
            f.crease_encode
        } else {
            default_code
        };
        for [a, b, c] in mesh.triangulate_face(fi) {
            if let Some(tri) = Tri::from_verts_tol_crease(
                mesh.verts[a],
                mesh.verts[b],
                mesh.verts[c],
                tid,
                f.lineage,
                mid,
                crease_code,
                1e-13,
            ) {
                out.push(tri);
            }
        }
    }
    out
}

fn process_csg_side(
    src_tris: &[Tri],
    other_tris: &[Tri],
    other_bvh: &TriBvh,
    op: BoolOp,
    is_a: bool,
) -> Vec<OutTri> {
    let from_b = !is_a;
    let mut out_tris: Vec<OutTri> = Vec::with_capacity(src_tris.len());
    let mut cands: Vec<u32> = Vec::with_capacity(32);
    let mut scratch_a: Vec<(PolyVerts, Aabb)> = Vec::with_capacity(16);
    let mut scratch_b: Vec<(PolyVerts, Aabb)> = Vec::with_capacity(16);
    let mut cuts: Vec<CutPlane> = Vec::with_capacity(16);
    let root_bb = other_bvh.0.root_aabb;

    for t in src_tris {
        // Ultra-fast root-AABB rejection: guaranteed strictly outside opposing solid -> zero BVH/ray work!
        if !t.aabb.overlaps(&root_bb, 1e-5) {
            if let Some(flip) = keep_decision(op, is_a, Loc::Outside) {
                let v = if flip { [t.v[0], t.v[2], t.v[1]] } else { t.v };
                out_tris.push(OutTri {
                    v,
                    tag_idx: t.tag_idx,
                    lineage: t.lineage,
                    mat_id: t.mat_id,
                    crease_encode: t.crease_encode,
                    from_b,
                });
            }
            continue;
        }
        other_bvh.query_aabb(&t.aabb, 1e-5, &mut cands);
        if cands.is_empty() {
            let loc = if other_bvh.point_inside(other_tris, t.centroid) {
                Loc::Inside
            } else {
                Loc::Outside
            };
            if let Some(flip) = keep_decision(op, is_a, loc) {
                let v = if flip { [t.v[0], t.v[2], t.v[1]] } else { t.v };
                out_tris.push(OutTri {
                    v,
                    tag_idx: t.tag_idx,
                    lineage: t.lineage,
                    mat_id: t.mat_id,
                    crease_encode: t.crease_encode,
                    from_b,
                });
            }
            continue;
        }
        subdivide_tri_local(t, &cands, other_tris, &mut scratch_a, &mut scratch_b, &mut cuts);
        for (poly, _) in &scratch_a {
            let mut c = Vec3::ZERO;
            for &v in poly {
                c = c + v;
            }
            c = c / (poly.len() as f64);
            let loc = classify_point_vs_mesh(c, t.normal, other_tris, other_bvh, &cands);
            if let Some(flip) = keep_decision(op, is_a, loc) {
                emit_poly_tris(poly, t.normal, flip, t.tag_idx, t.lineage, t.mat_id, t.crease_encode, from_b, &mut out_tris);
            }
        }
    }
    out_tris
}

fn run_bvh_csg(a: &PolyMesh, b: &PolyMesh, op: BoolOp, b_tag: Option<&str>, op_id: u32) -> (PolyMesh, usize, bool) {
    // Merge material palettes from A and B
    let mut merged_mats = a.materials.clone();
    let mut b_mat_remap: Vec<u16> = Vec::new();
    if !b.materials.is_empty() {
        if merged_mats.is_empty() && !a.faces.is_empty() {
            merged_mats.push(crate::mesh::Material::default());
        }
        for bm in &b.materials {
            if let Some(pos) = merged_mats.iter().position(|m| m == bm) {
                b_mat_remap.push(pos as u16);
            } else {
                let idx = merged_mats.len() as u16;
                merged_mats.push(bm.clone());
                b_mat_remap.push(idx);
            }
        }
    }

    let mixed_crease = a.has_custom_normals() || b.has_custom_normals();
    let mut tag_table: Vec<(SmallVec<[String; 2]>, Option<String>)> = Vec::with_capacity(16);
    let tris_a = extract_tris(a, None, &[], mixed_crease, &mut tag_table);
    let b_diff_tag: Option<String> = if op == BoolOp::Difference {
        if let Some(bt) = b_tag {
            Some(bt.to_string())
        } else {
            Some("hole".to_string())
        }
    } else {
        b_tag.map(|s| s.to_string())
    };
    let tris_b = extract_tris(b, b_diff_tag.as_deref(), &b_mat_remap, mixed_crease, &mut tag_table);
    if op == BoolOp::Difference {
        if let Some(bt) = b_tag {
            if bt != "bool:cavity" {
                let raw_tag = bt.strip_prefix("bool:").unwrap_or(bt);
                for (tags, _) in &mut tag_table {
                    if tags.iter().any(|t| t == bt) {
                        if !tags.iter().any(|t| t == "hole") {
                            tags.push("hole".to_string());
                        }
                        if raw_tag != "hole" && !tags.iter().any(|t| t == raw_tag) {
                            tags.push(raw_tag.to_string());
                        }
                    }
                }
            }
        }
    }
    if tris_a.is_empty() {
        let collapsed = !a.faces.is_empty();
        let m = match op {
            BoolOp::Union => b.clone(),
            BoolOp::Difference | BoolOp::Intersect => PolyMesh::new(),
        };
        let bad = count_bad_or_unoriented_edges(&m);
        return (m, bad, collapsed);
    }
    if tris_b.is_empty() {
        let collapsed = !b.faces.is_empty();
        let m = match op {
            BoolOp::Union | BoolOp::Difference => a.clone(),
            BoolOp::Intersect => PolyMesh::new(),
        };
        let bad = count_bad_or_unoriented_edges(&m);
        return (m, bad, collapsed);
    }

    let bvh_a = TriBvh::build(&tris_a);
    let bvh_b = TriBvh::build(&tris_b);

    // Only spawn an OS thread for very large meshes (>=8,000 tris) on native targets (never wasm32).
    #[cfg(not(target_arch = "wasm32"))]
    let (out_tris, kept_b_before) = if tris_a.len() + tris_b.len() >= 8_000 {
        std::thread::scope(|s| {
            let h_b = s.spawn(|| process_csg_side(&tris_b, &tris_a, &bvh_a, op, false));
            let mut out_a = process_csg_side(&tris_a, &tris_b, &bvh_b, op, true);
            let out_b = h_b.join().unwrap_or_default();
            let kb = out_b.len();
            out_a.extend(out_b);
            (out_a, kb)
        })
    } else {
        let mut out_a = process_csg_side(&tris_a, &tris_b, &bvh_b, op, true);
        let out_b = process_csg_side(&tris_b, &tris_a, &bvh_a, op, false);
        let kb = out_b.len();
        out_a.extend(out_b);
        (out_a, kb)
    };
    #[cfg(target_arch = "wasm32")]
    let (out_tris, kept_b_before) = {
        let mut out_a = process_csg_side(&tris_a, &tris_b, &bvh_b, op, true);
        let out_b = process_csg_side(&tris_b, &tris_a, &bvh_a, op, false);
        let kb = out_b.len();
        out_a.extend(out_b);
        (out_a, kb)
    };

    let (mut m, bad, surviving_b) = assemble_clean_mesh(out_tris, &tag_table, op_id);
    m.materials = merged_mats;
    if a.smooth_angle_deg == b.smooth_angle_deg {
        m.smooth_angle_deg = a.smooth_angle_deg;
    } else if a.smooth_angle_deg.is_some() && !b.has_custom_normals() {
        m.smooth_angle_deg = a.smooth_angle_deg;
    }
    m.weighted_normals = a.weighted_normals || b.weighted_normals;
    let collapsed = kept_b_before > 0 && surviving_b == 0;
    (m, bad, collapsed)
}

fn assemble_clean_mesh(
    out_tris: Vec<OutTri>,
    tag_table: &[(SmallVec<[String; 2]>, Option<String>)],
    op_id: u32,
) -> (PolyMesh, usize, usize) {
    let mut m = PolyMesh::new();
    m.verts.reserve(out_tris.len() * 3);
    m.faces.reserve(out_tris.len());
    for ot in out_tris {
        let base = m.verts.len();
        m.verts.push(ot.v[0]);
        m.verts.push(ot.v[1]);
        m.verts.push(ot.v[2]);
        let marker = if ot.from_b { 1 } else { 0 };
        let mut f = Face::new(SmallVec::from_slice(&[base, base + 1, base + 2]), ot.lineage, marker);
        let (ref tags, ref slot) = tag_table[ot.tag_idx as usize];
        f.tags = tags.clone();
        f.slot = slot.clone();
        f.mat_id = ot.mat_id;
        f.crease_encode = ot.crease_encode;
        m.faces.push(f);
    }

    m.weld_and_clean(2.5e-6);
    cancel_opposing_and_dup_tris(&mut m);
    let mut bad = count_bad_or_unoriented_edges(&m);
    if bad > 0 {
        eliminate_t_junctions(&mut m, 1e-5);
        cancel_opposing_and_dup_tris(&mut m);
        bad = count_bad_or_unoriented_edges(&m);
        if bad > 0 {
            repair_seam_micro_edges(&mut m);
            prune_folded_flaps(&mut m);
            cancel_opposing_and_dup_tris(&mut m);
            m.compact_unused_verts();
            bad = count_bad_or_unoriented_edges(&m);
        }
    }
    let surviving_b = m.faces.iter().filter(|f| f.op_id == 1).count();
    for f in &mut m.faces {
        f.op_id = op_id;
    }
    if bad == 0 {
        repair_collinear_caps(&mut m);
        if m.faces.len() > 24 {
            simplify_coplanar_mesh(&mut m);
            retriangulate_coplanar_patches(&mut m, op_id);
            simplify_coplanar_mesh(&mut m);
        }
    }
    (m, bad, surviving_b)
}

/// Group edge-connected coplanar triangles sharing exact shading/tag/material state into planar
/// patches and replace sliver fan arrangements with balanced constrained-Delaunay triangulations.
fn retriangulate_coplanar_patches(mesh: &mut PolyMesh, op_id: u32) {
    let nf = mesh.faces.len();
    if nf < 12
        || !mesh.custom_attrs.is_empty()
        || mesh.faces.iter().any(|f| {
            f.verts.len() != 3
                || !f.uvs.is_empty()
                || !f.uvs2.is_empty()
                || !f.normals.is_empty()
                || !f.colors.is_empty()
        })
    {
        return;
    }

    let f_norm: Vec<Vec3> = (0..nf).map(|fi| mesh.face_normal(fi)).collect();
    // Build undirected edge -> incident face pair list (zero HashMaps).
    let mut he: Vec<(u64, usize)> = Vec::with_capacity(nf * 3);
    for (fi, f) in mesh.faces.iter().enumerate() {
        for k in 0..3 {
            let a = f.verts[k];
            let b = f.verts[(k + 1) % 3];
            let ek = if a < b {
                ((a as u64) << 32) | (b as u64)
            } else {
                ((b as u64) << 32) | (a as u64)
            };
            he.push((ek, fi));
        }
    }
    crate::det_math::sort_u64_usize(&mut he);

    let mut parent: Vec<u32> = (0..nf as u32).collect();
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
            let n0 = f_norm[f0];
            let n1 = f_norm[f1];
            if n0.len_sq() > 0.5 && n1.len_sq() > 0.5 && n0.dot(n1) > 1.0 - 1e-6 {
                let fa = &mesh.faces[f0];
                let fb = &mesh.faces[f1];
                if fa.mat_id == fb.mat_id
                    && fa.crease_encode == fb.crease_encode
                    && fa.slot == fb.slot
                    && fa.tags.as_slice() == fb.tags.as_slice()
                    && fa.part_group == fb.part_group
                    && fa.weighted_flag == fb.weighted_flag
                {
                    crate::invariants::dsu_union(&mut parent, f0 as u32, f1 as u32);
                }
            }
        }
        idx = end;
    }

    let mut groups: Vec<(u64, usize)> = Vec::with_capacity(nf);
    for fi in 0..nf {
        let r = crate::invariants::dsu_find(&mut parent, fi as u32) as u64;
        groups.push((r, fi));
    }
    crate::det_math::sort_u64_usize(&mut groups);

    let mut remove_face = vec![false; nf];
    let mut new_faces: Vec<Face> = Vec::new();
    let mut patch_faces: Vec<usize> = Vec::new();

    let mut g = 0usize;
    while g < groups.len() {
        let root = groups[g].0;
        patch_faces.clear();
        while g < groups.len() && groups[g].0 == root {
            patch_faces.push(groups[g].1);
            g += 1;
        }
        if patch_faces.len() < 4 {
            continue;
        }
        let n_ref = f_norm[patch_faces[0]];
        if n_ref.len_sq() < 0.5 {
            continue;
        }
        let Some(loops) = crate::curves::extract_face_set_boundary_loops(mesh, &patch_faces) else {
            continue;
        };
        // Reject pinched/figure-8 vertices appearing in multiple cycles or twice in one cycle.
        let mut seen_v: Vec<usize> = Vec::new();
        let mut simple = true;
        for lp in &loops {
            seen_v.extend_from_slice(lp);
        }
        let total_b = seen_v.len();
        seen_v.sort_unstable();
        seen_v.dedup();
        if seen_v.len() != total_b {
            simple = false;
        }
        if !simple {
            continue;
        }

        let u_ax = if n_ref.x.abs() < 0.9 {
            n_ref.cross(Vec3::X).normalized()
        } else {
            n_ref.cross(Vec3::Y).normalized()
        };
        let v_ax = n_ref.cross(u_ax).normalized();
        let origin = mesh.verts[loops[0][0]];
        let mut loops_2d: Vec<Vec<(f64, f64)>> = Vec::with_capacity(loops.len());
        let mut areas: Vec<f64> = Vec::with_capacity(loops.len());
        for lp in &loops {
            let p2: Vec<(f64, f64)> = lp
                .iter()
                .map(|&vi| {
                    let d = mesh.verts[vi] - origin;
                    (d.dot(u_ax), d.dot(v_ax))
                })
                .collect();
            areas.push(crate::curves::poly_area_2d(&p2));
            loops_2d.push(p2);
        }

        let orig_area: f64 = patch_faces.iter().map(|&fi| mesh.face_area(fi)).sum();
        if !orig_area.is_finite() || orig_area <= 1e-12 {
            continue;
        }
        // Separate outer loops (CCW, area > 0) and hole loops (CW, area < 0).
        let mut outers: Vec<usize> = Vec::new();
        let mut holes: Vec<usize> = Vec::new();
        for (li, &a) in areas.iter().enumerate() {
            if a > 1e-12 {
                outers.push(li);
            } else if a < -1e-12 {
                holes.push(li);
            } else {
                outers.clear();
                break;
            }
        }
        if outers.is_empty() {
            continue;
        }

        let mut assigned_holes: Vec<Vec<usize>> = vec![Vec::new(); outers.len()];
        let mut ok_assign = true;
        for &hi in &holes {
            let hp = loops_2d[hi][0];
            let mut best_oi: Option<usize> = None;
            let mut best_area = f64::INFINITY;
            for (oi_pos, &oi) in outers.iter().enumerate() {
                if areas[oi] > -areas[hi]
                    && areas[oi] < best_area
                    && crate::curves::point_in_poly_2d(hp, &loops_2d[oi])
                {
                    best_area = areas[oi];
                    best_oi = Some(oi_pos);
                }
            }
            if let Some(pos) = best_oi {
                assigned_holes[pos].push(hi);
            } else {
                ok_assign = false;
                break;
            }
        }
        if !ok_assign {
            continue;
        }

        let mut patch_tris: Vec<[usize; 3]> = Vec::new();
        for (oi_pos, &oi) in outers.iter().enumerate() {
            let h_pts: Vec<Vec<(f64, f64)>> =
                assigned_holes[oi_pos].iter().map(|&hi| loops_2d[hi].clone()).collect();
            let h_ids: Vec<Vec<usize>> =
                assigned_holes[oi_pos].iter().map(|&hi| loops[hi].clone()).collect();
            let tris = crate::curves::triangulate_planar_loops_with_holes(
                &loops_2d[oi],
                &loops[oi],
                &h_pts,
                &h_ids,
            );
            patch_tris.extend(tris);
        }

        if patch_tris.is_empty() || patch_tris.len() > patch_faces.len() {
            continue;
        }
        let mut new_area = 0.0f64;
        let mut valid_tris = true;
        for &[a, b, c] in &patch_tris {
            let cr = (mesh.verts[b] - mesh.verts[a]).cross(mesh.verts[c] - mesh.verts[a]);
            let cl = cr.len();
            if !cl.is_finite() || cl <= 1e-12 || cr.dot(n_ref) < cl * (1.0 - 1e-4) {
                valid_tris = false;
                break;
            }
            new_area += 0.5 * cl;
        }
        if !valid_tris || (new_area - orig_area).abs() > 1e-4 * orig_area {
            continue;
        }

        let proto = &mesh.faces[patch_faces[0]];
        for &fi in &patch_faces {
            remove_face[fi] = true;
        }
        for [a, b, c] in patch_tris {
            let mut nf_face = Face::new(SmallVec::from_slice(&[a, b, c]), proto.lineage, op_id);
            nf_face.tags = proto.tags.clone();
            nf_face.slot = proto.slot.clone();
            nf_face.mat_id = proto.mat_id;
            nf_face.crease_encode = proto.crease_encode;
            nf_face.part_group = proto.part_group;
            nf_face.weighted_flag = proto.weighted_flag;
            new_faces.push(nf_face);
        }
    }

    if !new_faces.is_empty() {
        let mut i = 0usize;
        mesh.faces.retain(|_| {
            let keep = !remove_face[i];
            i += 1;
            keep
        });
        mesh.faces.extend(new_faces);
        mesh.compact_unused_verts();
    }
}

/// Remove zero-height collinear cap triangles in a closed manifold via zero-alloc diagonal flip `(c,a) -> (d,b)`.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
fn repair_collinear_caps(mesh: &mut PolyMesh) {
    let nf = mesh.faces.len();
    for fi in 0..nf {
        if mesh.faces[fi].verts.len() != 3 {
            continue;
        }
        let a0 = mesh.faces[fi].verts[0];
        let a1 = mesh.faces[fi].verts[1];
        let a2 = mesh.faces[fi].verts[2];
        let p0 = mesh.verts[a0];
        let p1 = mesh.verts[a1];
        let p2 = mesh.verts[a2];
        let cr = (p1 - p0).cross(p2 - p0).len();
        let l0 = (p1 - p0).len();
        let l1 = (p2 - p1).len();
        let l2 = (p0 - p2).len();
        let max_e = l0.max(l1).max(l2).max(1e-12);
        if cr * 0.5 >= 1e-11 && cr / max_e >= 1e-8 {
            continue;
        }
        let (a, c, b) = if l0 >= l1 && l0 >= l2 {
            (a0, a1, a2)
        } else if l1 >= l2 {
            (a1, a2, a0)
        } else {
            (a2, a0, a1)
        };
        let mut found_nbr = None;
        for (ni, f) in mesh.faces.iter().enumerate() {
            if f.verts.len() != 3 || ni == fi {
                continue;
            }
            let (u, v, w) = (f.verts[0], f.verts[1], f.verts[2]);
            if u == c && v == a {
                found_nbr = Some((ni, w));
                break;
            } else if v == c && w == a {
                found_nbr = Some((ni, u));
                break;
            } else if w == c && u == a {
                found_nbr = Some((ni, v));
                break;
            }
        }
        let Some((nbr, d)) = found_nbr else {
            continue;
        };
        if d == b || mesh.faces.iter().any(|f| f.verts.contains(&b) && f.verts.contains(&d)) {
            continue;
        }
        let (pa, pb, pc, pd) = (mesh.verts[a], mesh.verts[b], mesh.verts[c], mesh.verts[d]);
        let a1 = (pd - pa).cross(pb - pa).len() * 0.5;
        let a2 = (pc - pd).cross(pb - pd).len() * 0.5;
        if a1 <= 1e-11 || a2 <= 1e-11 {
            continue;
        }
        mesh.faces[fi].verts[0] = a;
        mesh.faces[fi].verts[1] = d;
        mesh.faces[fi].verts[2] = b;
        mesh.faces[fi].tags = mesh.faces[nbr].tags.clone();
        mesh.faces[fi].mat_id = mesh.faces[nbr].mat_id;
        mesh.faces[fi].crease_encode = mesh.faces[nbr].crease_encode;
        mesh.faces[fi].slot = mesh.faces[nbr].slot.clone();
        mesh.faces[nbr].verts[0] = d;
        mesh.faces[nbr].verts[1] = c;
        mesh.faces[nbr].verts[2] = b;
    }
}

/// Strictly manifold-preserving, zero-error coplanar & collinear-ridge half-edge collapse.
/// Enforces the exact Edelsbrunner Link Condition (`|N(u) ∩ N(v)| == 2`, `shared_faces == 2`)
/// plus positive oriented area preservation so `WT=true, NM=0` and exact volume are invariant.
fn simplify_coplanar_mesh(mesh: &mut PolyMesh) {
    let nv = mesh.verts.len();
    let nf = mesh.faces.len();
    if nf < 12 || nv < 8 {
        return;
    }
    let mut alive = vec![true; nf];
    let mut f_norm: Vec<Vec3> = Vec::with_capacity(nf);
    let mut v_faces: Vec<SmallVec<[u32; 8]>> = vec![SmallVec::new(); nv];

    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() != 3 {
            alive[fi] = false;
            f_norm.push(Vec3::ZERO);
            continue;
        }
        let a = mesh.verts[f.verts[0]];
        let b = mesh.verts[f.verts[1]];
        let c = mesh.verts[f.verts[2]];
        let n = (b - a).cross(c - a).normalized();
        f_norm.push(n);
        for &vi in &f.verts {
            v_faces[vi].push(fi as u32);
        }
    }

    let mut total_collapsed = 0usize;
    let mut nbrs_u: SmallVec<[usize; 16]> = SmallVec::new();
    let mut nbrs_v: SmallVec<[usize; 16]> = SmallVec::new();

    for _pass in 0..16 {
        let mut pass_collapsed = 0usize;
        for u in 0..nv {
            // Prune dead faces from v_faces[u]
            v_faces[u].retain(|fi| alive[*fi as usize]);
            if v_faces[u].len() < 3 {
                continue;
            }
            // Check distinct plane normals & per-plane consistent (mat_id, slot) across incident faces of `u`
            let mut planes: SmallVec<[(Vec3, u16, usize); 3]> = SmallVec::new();
            let mut skip = false;
            for &fi32 in &v_faces[u] {
                let fi = fi32 as usize;
                let n = f_norm[fi];
                if n.len_sq() < 0.5 {
                    skip = true;
                    break;
                }
                let fm = mesh.faces[fi].mat_id;
                let fs = mesh.faces[fi].slot.as_deref();
                if let Some(&(_, pm, pfi)) = planes.iter().find(|&&(p, _, _)| p.dot(n) > 1.0 - 1e-6) {
                    if fm != pm || fs != mesh.faces[pfi].slot.as_deref() {
                        skip = true;
                        break;
                    }
                } else {
                    if planes.len() >= 2 {
                        // Corner with >=3 distinct planes: preserve exact geometry!
                        skip = true;
                        break;
                    }
                    planes.push((n, fm, fi));
                }
            }
            if skip || planes.is_empty() {
                continue;
            }
            let two_plane_mat_seam = planes.len() == 2
                && (planes[0].1 != planes[1].1
                    || mesh.faces[planes[0].2].slot != mesh.faces[planes[1].2].slot);

            // Collect deterministic sorted neighbor vertices of `u`
            nbrs_u.clear();
            for &fi32 in &v_faces[u] {
                for &vi in &mesh.faces[fi32 as usize].verts {
                    if vi != u && !nbrs_u.contains(&vi) {
                        nbrs_u.push(vi);
                    }
                }
            }
            nbrs_u.sort_unstable();

            let pu = mesh.verts[u];
            let mut target_v = None;
            let mut shared_pair = [0usize; 2];

            'try_nbr: for &v in &nbrs_u {
                let dir = mesh.verts[v] - pu;
                let dlen = dir.len();
                if dlen < 1e-10 {
                    continue;
                }
                let udir = dir / dlen;
                // Exact zero-error plane/ridge constraint
                if planes.iter().any(|&(p, _, _)| p.dot(udir).abs() > 1e-5) {
                    continue;
                }
                // Count shared alive faces between u and v (must be exactly 2)
                let mut scnt = 0usize;
                for &fi32 in &v_faces[u] {
                    let fv = &mesh.faces[fi32 as usize].verts;
                    if fv[0] == v || fv[1] == v || fv[2] == v {
                        if scnt < 2 {
                            shared_pair[scnt] = fi32 as usize;
                        }
                        scnt += 1;
                    }
                }
                if scnt != 2 {
                    continue;
                }
                if two_plane_mat_seam
                    && f_norm[shared_pair[0]].dot(f_norm[shared_pair[1]]) >= 1.0 - 1e-6
                {
                    continue;
                }

                // Prune & gather neighbors of `v` for exact Link Condition `|N(u) ∩ N(v)| == 2`
                v_faces[v].retain(|fi| alive[*fi as usize]);
                nbrs_v.clear();
                for &fi32 in &v_faces[v] {
                    for &vi in &mesh.faces[fi32 as usize].verts {
                        if vi != v && !nbrs_v.contains(&vi) {
                            nbrs_v.push(vi);
                        }
                    }
                }
                let common = nbrs_u.iter().filter(|x| nbrs_v.contains(x)).count();
                if common != 2 {
                    continue;
                }

                // Ensure every remaining triangle incident to `u` stays valid & unflipped after `u -> v`
                let pv = mesh.verts[v];
                for &fi32 in &v_faces[u] {
                    let fi = fi32 as usize;
                    if fi == shared_pair[0] || fi == shared_pair[1] {
                        continue;
                    }
                    let fv = &mesh.faces[fi].verts;
                    let a = if fv[0] == u { pv } else { mesh.verts[fv[0]] };
                    let b = if fv[1] == u { pv } else { mesh.verts[fv[1]] };
                    let c = if fv[2] == u { pv } else { mesh.verts[fv[2]] };
                    let cross = (b - a).cross(c - a);
                    let cl = cross.len();
                    if cl < 1e-10 || cross.dot(f_norm[fi]) < cl * (1.0 - 1e-4) {
                        continue 'try_nbr;
                    }
                }

                target_v = Some(v);
                break;
            }

            if let Some(v) = target_v {
                alive[shared_pair[0]] = false;
                alive[shared_pair[1]] = false;
                let moved: SmallVec<[u32; 8]> = std::mem::take(&mut v_faces[u]);
                for fi32 in moved {
                    let fi = fi32 as usize;
                    if !alive[fi] {
                        continue;
                    }
                    for vi in &mut mesh.faces[fi].verts {
                        if *vi == u {
                            *vi = v;
                        }
                    }
                    v_faces[v].push(fi32);
                }
                pass_collapsed += 1;
                total_collapsed += 1;
            }
        }
        if pass_collapsed == 0 {
            break;
        }
    }

    if total_collapsed > 0 {
        let mut idx = 0usize;
        mesh.faces.retain(|_| {
            let keep = alive[idx];
            idx += 1;
            keep
        });
        mesh.compact_unused_verts();
    }
}


/// Sort-based deterministic opposing/duplicate triangle cancellation (zero BTreeMap/HashMap/String clones).
fn cancel_opposing_and_dup_tris(mesh: &mut PolyMesh) {
    let mut old_faces: Vec<Option<Face>> = mesh.faces.drain(..).map(Some).collect();
    let mut entries: Vec<([usize; 3], u32, i32)> = Vec::with_capacity(old_faces.len());
    let mut keyed: Vec<(u64, usize)> = Vec::with_capacity(old_faces.len());
    for (idx, opt_f) in old_faces.iter().enumerate() {
        let f = opt_f.as_ref().unwrap();
        if f.verts.len() != 3 {
            continue;
        }
        let [a, b, c] = [f.verts[0], f.verts[1], f.verts[2]];
        if a == b || b == c || c == a {
            continue;
        }
        let (key, sign) = canonical_tri(a, b, c);
        let ei = entries.len();
        entries.push((key, idx as u32, sign));
        keyed.push((((key[0] as u64) << 32) | (key[1] as u64), ei));
    }
    crate::det_math::sort_u64_usize(&mut keyed);
    let n = keyed.len();
    let mut s = 0usize;
    while s < n {
        let ab = keyed[s].0;
        let mut e = s + 1;
        while e < n && keyed[e].0 == ab {
            e += 1;
        }
        if e - s > 24 {
            for slot in &mut keyed[s..e] {
                let ent = &entries[slot.1];
                slot.0 = ((ent.0[2] as u64) << 32) | (ent.1 as u64);
            }
            crate::det_math::sort_u64_usize(&mut keyed[s..e]);
        } else if e - s > 1 {
            for k in (s + 1)..e {
                let cur = keyed[k];
                let ce = &entries[cur.1];
                let ck = ((ce.0[2] as u64) << 32) | (ce.1 as u64);
                let mut m = k;
                while m > s {
                    let prev = keyed[m - 1];
                    let pe = &entries[prev.1];
                    let pk = ((pe.0[2] as u64) << 32) | (pe.1 as u64);
                    if pk > ck {
                        keyed[m] = prev;
                        m -= 1;
                    } else {
                        break;
                    }
                }
                keyed[m] = cur;
            }
        }
        s = e;
    }

    mesh.faces.reserve(n);
    let mut i = 0;
    while i < n {
        let e0 = &entries[keyed[i].1];
        let key = e0.0;
        let rep_idx = e0.1 as usize;
        let mut cnt = e0.2;
        let mut j = i + 1;
        while j < n && entries[keyed[j].1].0 == key {
            cnt += entries[keyed[j].1].2;
            j += 1;
        }
        if cnt != 0 {
            if let Some(mut f) = old_faces[rep_idx].take() {
                let [a, b, c] = key;
                f.verts = if cnt > 0 {
                    SmallVec::from_slice(&[a, b, c])
                } else {
                    SmallVec::from_slice(&[a, c, b])
                };
                mesh.faces.push(f);
            }
        }
        i = j;
    }
}

#[inline]
fn canonical_tri(a: usize, b: usize, c: usize) -> ([usize; 3], i32) {
    let rot = if a <= b && a <= c {
        [a, b, c]
    } else if b <= a && b <= c {
        [b, c, a]
    } else {
        [c, a, b]
    };
    if rot[1] < rot[2] {
        (rot, 1)
    } else {
        ([rot[0], rot[2], rot[1]], -1)
    }
}

/// Fast sort-based boundary vertex extraction (no HashMap SipHash overhead).
fn collect_bad_verts(mesh: &PolyMesh) -> Vec<usize> {
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(mesh.faces.len() * 3);
    for f in &mesh.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                edges.push(edge_key(u, v));
            }
        }
    }
    edges.sort_unstable();
    let mut bad: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < edges.len() {
        let e = edges[i];
        let mut j = i + 1;
        while j < edges.len() && edges[j] == e {
            j += 1;
        }
        if j - i != 2 {
            bad.push(e.0);
            bad.push(e.1);
        }
        i = j;
    }
    bad.sort_unstable();
    bad.dedup();
    bad
}

/// X-sorted sweep T-junction resolver: splits triangle edges passing through boundary vertices.
fn eliminate_t_junctions(mesh: &mut PolyMesh, seg_tol: f64) {
    let seg_tol_sq = seg_tol * seg_tol;
    let end_tol_sq = (seg_tol * 0.25).max(1e-6).powi(2);
    let pad = seg_tol.max(1e-4);
    let max_faces = (mesh.faces.len() * 4 + 2048).min(250_000);
    for _pass in 0..8 {
        if mesh.faces.len() >= max_faces {
            return;
        }
        let bverts = collect_bad_verts(mesh);
        if bverts.is_empty() {
            return;
        }
        // Sort boundary vertices by X coordinate for binary-search windowing!
        let mut bx: Vec<(f64, usize)> = bverts.iter().map(|&vi| (mesh.verts[vi].x, vi)).collect();
        crate::det_math::sort_f64_usize_slice(&mut bx);

        let mut new_faces: Vec<Face> = Vec::with_capacity(mesh.faces.len() + 64);
        let mut did_split = false;

        for f in mesh.faces.drain(..) {
            if f.verts.len() != 3 || new_faces.len() >= max_faces {
                new_faces.push(f);
                continue;
            }
            let tri = [f.verts[0], f.verts[1], f.verts[2]];
            let p0 = mesh.verts[tri[0]];
            let p1 = mesh.verts[tri[1]];
            let p2 = mesh.verts[tri[2]];
            let min_x = p0.x.min(p1.x).min(p2.x) - pad;
            let max_x = p0.x.max(p1.x).max(p2.x) + pad;
            let min_y = p0.y.min(p1.y).min(p2.y) - pad;
            let max_y = p0.y.max(p1.y).max(p2.y) + pad;
            let min_z = p0.z.min(p1.z).min(p2.z) - pad;
            let max_z = p0.z.max(p1.z).max(p2.z) + pad;

            let lo = bx.partition_point(|&(x, _)| x < min_x);
            let mut hi = lo;
            while hi < bx.len() && bx[hi].0 <= max_x {
                hi += 1;
            }
            if lo == hi {
                new_faces.push(f);
                continue;
            }

            let n_orig = (p1 - p0).cross(p2 - p0);
            let orig_area2_sq = n_orig.len_sq();
            if orig_area2_sq < 1e-24 {
                new_faces.push(f);
                continue;
            }
            let min_dot = 1e-10 * orig_area2_sq;

            let mut best_edge: Option<(usize, SmallVec<[(f64, usize); 4]>)> = None;
            for ei in 0..3 {
                let a = mesh.verts[tri[ei]];
                let b = mesh.verts[tri[(ei + 1) % 3]];
                let c_pt = mesh.verts[tri[(ei + 2) % 3]];
                let ab = b - a;
                let ab_len_sq = ab.len_sq();
                if ab_len_sq < end_tol_sq * 4.0 {
                    continue;
                }
                let mut hits: SmallVec<[(f64, usize); 4]> = SmallVec::new();
                for &(_, bv) in &bx[lo..hi] {
                    if bv == tri[0] || bv == tri[1] || bv == tri[2] {
                        continue;
                    }
                    let q = mesh.verts[bv];
                    if q.y < min_y || q.y > max_y || q.z < min_z || q.z > max_z {
                        continue;
                    }
                    // Reject vertices already within snap distance of edge endpoints (prevents sliver cascades!)
                    if (q - a).len_sq() <= end_tol_sq || (q - b).len_sq() <= end_tol_sq {
                        continue;
                    }
                    let t = (q - a).dot(ab) / ab_len_sq;
                    if t > 0.0 && t < 1.0 {
                        let proj = a + ab * t;
                        if (q - proj).len_sq() < seg_tol_sq {
                            hits.push((t, bv));
                        }
                    }
                }
                if !hits.is_empty() {
                    crate::det_math::sort_f64_usize_slice(&mut hits);
                    // Deduplicate hits that are too close together along the edge
                    let mut filtered: SmallVec<[(f64, usize); 4]> = SmallVec::new();
                    for &(t, bv) in &hits {
                        if filtered.last().map_or(true, |&(_, prev_bv)| {
                            (mesh.verts[bv] - mesh.verts[prev_bv]).len_sq() > end_tol_sq
                        }) {
                            filtered.push((t, bv));
                        }
                    }
                    // Orientation guard: reject any split that would invert or collapse a sub-triangle!
                    if !filtered.is_empty() {
                        let mut valid_orient = true;
                        let mut prev_pt = a;
                        for &(_, bv) in &filtered {
                            let cur_pt = mesh.verts[bv];
                            if (cur_pt - prev_pt).cross(c_pt - prev_pt).dot(n_orig) <= min_dot {
                                valid_orient = false;
                                break;
                            }
                            prev_pt = cur_pt;
                        }
                        if valid_orient && (b - prev_pt).cross(c_pt - prev_pt).dot(n_orig) <= min_dot {
                            valid_orient = false;
                        }
                        if valid_orient {
                            best_edge = Some((ei, filtered));
                            break;
                        }
                    }
                }
            }

            if let Some((ei, hits)) = best_edge {
                did_split = true;
                let a = tri[ei];
                let b = tri[(ei + 1) % 3];
                let c = tri[(ei + 2) % 3];
                let mut prev = a;
                for &(_, bv) in &hits {
                    let mut nf = f.clone();
                    nf.verts = SmallVec::from_slice(&[prev, bv, c]);
                    new_faces.push(nf);
                    prev = bv;
                }
                let mut last_f = f;
                last_f.verts = SmallVec::from_slice(&[prev, b, c]);
                new_faces.push(last_f);
            } else {
                new_faces.push(f);
            }
        }
        mesh.faces = new_faces;
        if !did_split {
            break;
        }
    }
}

fn repair_seam_micro_edges(mesh: &mut PolyMesh) {
    for &snap_tol in &[5e-6_f64, 2e-5_f64, 8e-5_f64, 2e-4_f64] {
        let blist = collect_bad_verts(mesh);
        if blist.is_empty() {
            return;
        }
        let mut remap: Vec<usize> = (0..mesh.verts.len()).collect();
        let tol_sq = snap_tol * snap_tol;
        let mut merged_any = false;
        for i in 0..blist.len() {
            let vi = blist[i];
            if remap[vi] != vi {
                continue;
            }
            let pi = mesh.verts[vi];
            for &vj in &blist[(i + 1)..] {
                if remap[vj] != vj {
                    continue;
                }
                if (mesh.verts[vj] - pi).len_sq() <= tol_sq {
                    remap[vj] = vi;
                    merged_any = true;
                }
            }
        }
        if merged_any {
            for f in &mut mesh.faces {
                for vi in &mut f.verts {
                    *vi = remap[*vi];
                }
            }
            mesh.faces.retain(|f| {
                f.verts.len() == 3
                    && f.verts[0] != f.verts[1]
                    && f.verts[1] != f.verts[2]
                    && f.verts[2] != f.verts[0]
            });
            cancel_opposing_and_dup_tris(mesh);
            eliminate_t_junctions(mesh, snap_tol.clamp(1e-5, 2e-5));
            cancel_opposing_and_dup_tris(mesh);
        } else if snap_tol > 1e-5 && snap_tol <= 2e-5 {
            eliminate_t_junctions(mesh, snap_tol);
            cancel_opposing_and_dup_tris(mesh);
        }
    }
}

fn prune_folded_flaps(mesh: &mut PolyMesh) {
    for _ in 0..8 {
        if count_bad_or_unoriented_edges(mesh) == 0 {
            return;
        }
        // Build edge -> incident faces lookup (zero HashMap via sort)
        let nf = mesh.faces.len();
        let mut edge_inc: Vec<(u64, usize)> = Vec::with_capacity(nf * 3);
        for (fi, f) in mesh.faces.iter().enumerate() {
            let n = f.verts.len();
            for i in 0..n {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % n];
                if u != v {
                    let (a, b) = if u < v { (u, v) } else { (v, u) };
                    edge_inc.push((((a as u64) << 32) | (b as u64), fi));
                }
            }
        }
        crate::det_math::sort_u64_usize(&mut edge_inc);
        let mut counts: Vec<(u64, u32, usize, usize)> = Vec::with_capacity(edge_inc.len() / 2 + 1);
        let mut i = 0;
        while i < edge_inc.len() {
            let k = edge_inc[i].0;
            let mut j = i + 1;
            while j < edge_inc.len() && edge_inc[j].0 == k {
                j += 1;
            }
            counts.push((k, (j - i) as u32, i, j));
            i = j;
        }
        let edge_key_u64 = |u: usize, v: usize| -> u64 {
            let (a, b) = if u < v { (u, v) } else { (v, u) };
            ((a as u64) << 32) | (b as u64)
        };
        let lookup = |k: u64| -> (u32, usize, usize) {
            counts
                .binary_search_by_key(&k, |&(ek, _, _, _)| ek)
                .map_or((0, 0, 0), |idx| (counts[idx].1, counts[idx].2, counts[idx].3))
        };

        let is_sliver = |fi: usize| -> bool {
            let f = &mesh.faces[fi];
            if f.verts.len() != 3 {
                return false;
            }
            let pa = mesh.verts[f.verts[0]];
            let pb = mesh.verts[f.verts[1]];
            let pc = mesh.verts[f.verts[2]];
            let area2 = (pb - pa).cross(pc - pa).len();
            let max_e = (pb - pa).len().max((pc - pb).len()).max((pa - pc).len()).max(1e-12);
            area2 / max_e < 2e-3
        };

        let mut to_remove = vec![false; nf];
        let mut any_remove = false;
        let mut visited = vec![false; nf];
        for seed in 0..nf {
            if visited[seed] || !is_sliver(seed) {
                continue;
            }
            let f = &mesh.faces[seed];
            let es = [
                edge_key_u64(f.verts[0], f.verts[1]),
                edge_key_u64(f.verts[1], f.verts[2]),
                edge_key_u64(f.verts[2], f.verts[0]),
            ];
            let cs = [lookup(es[0]).0, lookup(es[1]).0, lookup(es[2]).0];
            // Seed must touch at least one boundary (1) edge
            if !cs.iter().any(|&c| c == 1) {
                continue;
            }
            // Fast path: classic single-triangle [1, >=3, >=3] flap
            let mut cs_sorted = cs;
            cs_sorted.sort_unstable();
            if cs_sorted[0] == 1 && cs_sorted[1] >= 3 && cs_sorted[2] >= 3 {
                visited[seed] = true;
                to_remove[seed] = true;
                any_remove = true;
                continue;
            }
            // Generalized path: flood-fill small connected sliver-flap component (up to 16 tris)
            // across internal count==2 edges. Valid to remove iff EVERY outer perimeter edge of
            // the component has mesh count == 1 or >= 3 (leaves zero new host boundary edges!).
            let mut comp: SmallVec<[usize; 16]> = SmallVec::new();
            let mut queue: SmallVec<[usize; 16]> = SmallVec::new();
            visited[seed] = true;
            queue.push(seed);
            let mut valid_comp = true;
            while let Some(cur) = queue.pop() {
                comp.push(cur);
                if comp.len() > 16 {
                    valid_comp = false;
                    break;
                }
                let cf = &mesh.faces[cur];
                for e_idx in 0..3 {
                    let ek = edge_key_u64(cf.verts[e_idx], cf.verts[(e_idx + 1) % 3]);
                    let (cnt, s, e) = lookup(ek);
                    if cnt == 2 {
                        let mut found_sliver_nbr = false;
                        for &(_, nbr) in &edge_inc[s..e] {
                            if nbr == cur {
                                continue;
                            }
                            if is_sliver(nbr) {
                                found_sliver_nbr = true;
                                if !visited[nbr] {
                                    visited[nbr] = true;
                                    queue.push(nbr);
                                }
                            }
                        }
                        if !found_sliver_nbr {
                            // Would expose a non-sliver host manifold edge!
                            valid_comp = false;
                            break;
                        }
                    }
                }
                if !valid_comp {
                    break;
                }
            }
            if !valid_comp || comp.is_empty() {
                continue;
            }
            // Verify external boundary of `comp`: must touch at least one count==1 and one count>=3 edge,
            // and ZERO count==2 edges leaving `comp`.
            let mut comp_edges: SmallVec<[u64; 32]> = SmallVec::new();
            for &fi in &comp {
                let cf = &mesh.faces[fi];
                for e_idx in 0..3 {
                    comp_edges.push(edge_key_u64(cf.verts[e_idx], cf.verts[(e_idx + 1) % 3]));
                }
            }
            crate::det_math::sort_u64_slice(&mut comp_edges);
            let mut has_b = false;
            let mut has_nm = false;
            let mut touches_host_2 = false;
            let mut ei = 0;
            while ei < comp_edges.len() {
                let ek = comp_edges[ei];
                let mut ej = ei + 1;
                while ej < comp_edges.len() && comp_edges[ej] == ek {
                    ej += 1;
                }
                if ej - ei == 1 {
                    let cnt = lookup(ek).0;
                    if cnt == 1 {
                        has_b = true;
                    } else if cnt >= 3 {
                        has_nm = true;
                    } else {
                        touches_host_2 = true;
                        break;
                    }
                }
                ei = ej;
            }
            if has_b && has_nm && !touches_host_2 {
                for &fi in &comp {
                    to_remove[fi] = true;
                    any_remove = true;
                }
            }
        }
        if !any_remove {
            break;
        }
        let mut idx = 0usize;
        mesh.faces.retain(|_| {
            let keep = !to_remove[idx];
            idx += 1;
            keep
        });
    }
}

/// Fast manifold + consistent-winding check (returns number of bad undirected/unoriented edges).
fn count_bad_or_unoriented_edges(mesh: &PolyMesh) -> usize {
    if mesh.faces.is_empty() {
        return 1;
    }
    let mut half_edges: Vec<(u64, usize)> = Vec::with_capacity(mesh.faces.len() * 3);
    for f in &mesh.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u == v {
                continue;
            }
            if u < v {
                half_edges.push((((u as u64) << 32) | (v as u64), 1usize));
            } else {
                half_edges.push((((v as u64) << 32) | (u as u64), 0usize));
            }
        }
    }
    crate::det_math::sort_u64_usize(&mut half_edges);
    let mut bad = 0usize;
    let mut i = 0;
    while i < half_edges.len() {
        let k = half_edges[i].0;
        let mut j = i + 1;
        let mut dir_sum = if half_edges[i].1 != 0 { 1i32 } else { -1i32 };
        while j < half_edges.len() && half_edges[j].0 == k {
            dir_sum += if half_edges[j].1 != 0 { 1i32 } else { -1i32 };
            j += 1;
        }
        if (j - i) != 2 || dir_sum != 0 {
            bad += 1;
        }
        i = j;
    }
    bad
}

/// Execute a scale-invariant, tolerance-guided BVH-localized CSG boolean operation
/// between two closed solids, with post-assembly manifold repair and perturbation retries.
pub fn boolean_op(
    a: &PolyMesh,
    b: &PolyMesh,
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let bb_a = a.aabb();
    let bb_b = b.aabb();
    if !bb_a.is_valid() || !bb_b.is_valid() {
        return Ok(match op {
            BoolOp::Union => {
                if bb_a.is_valid() {
                    a.clone()
                } else {
                    b.clone()
                }
            }
            BoolOp::Difference => a.clone(),
            BoolOp::Intersect => PolyMesh::new(),
        });
    }

    let cmin = bb_a.min.min(bb_b.min);
    let cmax = bb_a.max.max(bb_b.max);
    let ext = cmax - cmin;
    let combined_scale = ext.x.max(ext.y).max(ext.z).max(1e-9);

    let min_pos_ext = |bb: &Aabb| -> f64 {
        let s = bb.size();
        let max_s = s.x.max(s.y).max(s.z);
        let floor = 1e-12 * max_s.max(1e-12);
        let mut mn = f64::INFINITY;
        for c in [s.x, s.y, s.z] {
            if c > floor {
                mn = mn.min(c);
            }
        }
        if mn.is_finite() { mn } else { max_s }
    };
    let feature_scale = min_pos_ext(&bb_a).min(min_pos_ext(&bb_b));
    let small_feat = feature_scale < 0.25;
    let high_ratio = feature_scale < combined_scale * 0.05;
    let norm_scale = if small_feat || feature_scale < combined_scale * 0.1 {
        feature_scale.max(combined_scale * 1e-5)
    } else {
        combined_scale
    }
    .max(1e-12);
    let rel_eps = 1e-5 * norm_scale;

    if !bb_a.overlaps(&bb_b, rel_eps) {
        return Ok(match op {
            BoolOp::Union => {
                let mut out = a.clone();
                out.append_mesh(b);
                out
            }
            BoolOp::Difference => a.clone(),
            BoolOp::Intersect => PolyMesh::new(),
        });
    }

    let omin = bb_a.min.max(bb_b.min);
    let omax = bb_a.max.min(bb_b.max);
    let overlap_center = if omin.x <= omax.x && omin.y <= omax.y && omin.z <= omax.z {
        (omin + omax) * 0.5
    } else {
        (cmin + cmax) * 0.5
    };

    // Normalize both operands around their overlap center at feature scale whenever operands
    // have extreme size ratios, non-unit scale, small features, or sit far from the origin.
    let needs_norm = high_ratio || small_feat || combined_scale < 0.25 || combined_scale > 8.0 || overlap_center.len() > 1e3;
    let (an_buf, bn_buf);
    let (a_ref, b_ref): (&PolyMesh, &PolyMesh) = if needs_norm {
        let inv_scale = 1.0 / norm_scale;
        let mut an = a.clone();
        for v in &mut an.verts {
            *v = (*v - overlap_center) * inv_scale;
        }
        let mut bn = b.clone();
        for v in &mut bn.verts {
            *v = (*v - overlap_center) * inv_scale;
        }
        an_buf = an;
        bn_buf = bn;
        (&an_buf, &bn_buf)
    } else {
        (a, b)
    };

    let has_src_attrs = a.has_vertex_colors()
        || b.has_vertex_colors()
        || a.has_uvs2()
        || b.has_uvs2()
        || a.has_explicit_normals()
        || b.has_explicit_normals()
        || !a.custom_attrs.is_empty()
        || !b.custom_attrs.is_empty();

    let finalize_csg = |mut m: PolyMesh| -> PolyMesh {
        if needs_norm {
            for v in &mut m.verts {
                *v = *v * norm_scale + overlap_center;
            }
        }
        if has_src_attrs && !m.faces.is_empty() {
            transfer_vertex_attrs_from_sources(&mut m, a, b);
        }
        m
    };

    let tag_str = b_name.map(|n| format!("bool:{n}"));
    let (res, _, collapsed0) = run_bvh_csg(a_ref, b_ref, op, tag_str.as_deref(), op_id);
    let bad0 = count_bad_or_unoriented_edges(&res) + usize::from(collapsed0);
    if !collapsed0 && bad0 == 0 {
        if !res.faces.is_empty() {
            return Ok(finalize_csg(res));
        }
        if op == BoolOp::Intersect
            && !crate::dfm::meshes_strictly_interpenetrate(a_ref, b_ref, 1e-5)
        {
            return Ok(PolyMesh::new());
        }
        if op == BoolOp::Difference
            && crate::dfm::meshes_strictly_interpenetrate(a_ref, b_ref, 1e-5)
        {
            return Ok(PolyMesh::new());
        }
    }

    // Deterministic perturbation retry on grazing curved/flush seams (only reached when exact pass has bad/unoriented edges)
    let perturbations = [
        (Vec3::new(1.37e-5, -2.11e-5, -1.73e-5), 1.0 + 1.9e-5, (0.0, 0.0, 0.0)),
        (Vec3::new(-2.91e-5, 1.63e-5, 1.49e-5), 1.0 - 2.3e-5, (0.0, 0.0, 0.0)),
        (Vec3::new(-1.79e-5, -1.61e-5, -1.91e-5), 1.0 + 2.7e-5, (0.0, 0.0, 0.0)),
        (Vec3::new(3.13e-5, 2.71e-5, -2.29e-5), 1.0 + 3.7e-5, (0.013, -0.017, 0.011)),
        (Vec3::new(-4.19e-5, -3.53e-5, 2.81e-5), 1.0 - 4.1e-5, (-0.019, 0.014, -0.016)),
    ];
    let base_comps = if op == BoolOp::Union && !collapsed0 && !res.faces.is_empty() {
        face_components(&res).0
    } else {
        0
    };
    let mut best = res;
    let mut best_bad = bad0;
    let mut best_detached_ok: Option<PolyMesh> = None;
    let mut any_valid_b = !collapsed0;

    for (shift, sc, (rx, ry, rz)) in perturbations {
        let mut bp = b_ref.clone();
        let c = bp.aabb().center();
        for v in &mut bp.verts {
            let mut rel = (*v - c) * sc;
            if rx != 0.0 || ry != 0.0 || rz != 0.0 {
                rel = rel.rotate_euler_xyz_deg(rx, ry, rz);
            }
            *v = c + rel + shift;
        }
        let (cand, _, collapsed) = run_bvh_csg(a_ref, &bp, op, tag_str.as_deref(), op_id);
        let bad = count_bad_or_unoriented_edges(&cand) + usize::from(collapsed);
        if !collapsed {
            any_valid_b = true;
        }
        if !collapsed && bad == 0 && !cand.faces.is_empty() {
            if base_comps > 0 && face_components(&cand).0 > base_comps {
                if best_detached_ok.is_none() {
                    best_detached_ok = Some(cand);
                }
                continue;
            }
            return Ok(finalize_csg(cand));
        }
        if bad < best_bad {
            best_bad = bad;
            best = cand;
        }
    }

    if let Some(detached) = best_detached_ok {
        return Ok(finalize_csg(detached));
    }

    if !any_valid_b {
        return Err(
            "boolean failed: tool geometry collapsed below numerical tolerance relative to target scale".into(),
        );
    }

    Ok(finalize_csg(best))
}

#[inline]
fn closest_point_barycentric(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f64, [f64; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ((p - a).len_sq(), [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return ((p - b).len_sq(), [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = a + ab * v;
        return ((p - q).len_sq(), [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return ((p - c).len_sq(), [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = a + ac * w;
        return ((p - q).len_sq(), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let q = b + (c - b) * w;
        return ((p - q).len_sq(), [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    let q = a * u + b * v + c * w;
    ((p - q).len_sq(), [u, v, w])
}

pub(crate) struct NearestTriHit {
    pub(crate) fi: usize,
    pub(crate) cs: [usize; 3],
    pub(crate) bary: [f64; 3],
}

pub(crate) struct TriNormalQuery {
    tris: Vec<([Vec3; 3], Vec3, usize, [usize; 3])>,
    bvh: AabbBvh,
    scale: f64,
}

impl TriNormalQuery {
    pub(crate) fn build(src: &PolyMesh) -> Option<Self> {
        let mut tris = Vec::new();
        let mut aabbs = Vec::new();
        for (fi, f) in src.faces.iter().enumerate() {
            let fnrm = src.face_normal(fi);
            for [ca, cb, cc] in src.triangulate_face_corners(fi) {
                let va = src.verts[f.verts[ca]];
                let vb = src.verts[f.verts[cb]];
                let vc = src.verts[f.verts[cc]];
                aabbs.push(Aabb {
                    min: va.min(vb).min(vc),
                    max: va.max(vb).max(vc),
                });
                tris.push(([va, vb, vc], fnrm, fi, [ca, cb, cc]));
            }
        }
        if tris.is_empty() {
            return None;
        }
        let bvh = AabbBvh::build(&aabbs);
        let scale = src.aabb().size().len().max(1e-6);
        Some(Self { tris, bvh, scale })
    }

    pub(crate) fn nearest(&self, p: Vec3, prefer_n: Vec3, cand: &mut Vec<u32>) -> NearestTriHit {
        let mut pad = 1e-4 * self.scale;
        let mut best_score = f64::INFINITY;
        let mut best_tri = 0usize;
        let mut best_bary = [1.0, 0.0, 0.0];
        let pen = (1e-5 * self.scale) * (1e-5 * self.scale);
        for _attempt in 0..5 {
            let qbb = Aabb {
                min: p - Vec3::splat(pad),
                max: p + Vec3::splat(pad),
            };
            self.bvh.query_aabb(&qbb, 0.0, 256, cand);
            if !cand.is_empty() {
                for &ti_u32 in cand.iter() {
                    let ti = ti_u32 as usize;
                    let (ref v, n, _, _) = self.tris[ti];
                    let (d2, bary) = closest_point_barycentric(p, v[0], v[1], v[2]);
                    let orient_pen = if prefer_n.dot(n) >= 0.0 { 0.0 } else { pen };
                    let score = d2 + orient_pen;
                    if score < best_score || (score == best_score && ti < best_tri) {
                        best_score = score;
                        best_tri = ti;
                        best_bary = bary;
                    }
                }
                if best_score < (0.05 * pad) * (0.05 * pad) {
                    break;
                }
            }
            pad *= 8.0;
        }
        if best_score.is_infinite() {
            for (ti, (v, n, _, _)) in self.tris.iter().enumerate() {
                let (d2, bary) = closest_point_barycentric(p, v[0], v[1], v[2]);
                let orient_pen = if prefer_n.dot(*n) >= 0.0 { 0.0 } else { pen };
                let score = d2 + orient_pen;
                if score < best_score {
                    best_score = score;
                    best_tri = ti;
                    best_bary = bary;
                }
            }
        }
        let (_, _, fi, cs) = self.tris[best_tri];
        NearestTriHit {
            fi,
            cs,
            bary: best_bary,
        }
    }
}

/// Transfer `COLOR_0`, `TEXCOORD_1`, explicit shading normals, and custom vertex attributes from
/// CSG operands onto the result mesh via nearest source triangle barycentric lookup.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
fn transfer_vertex_attrs_from_sources(out: &mut PolyMesh, a: &PolyMesh, b: &PolyMesh) {
    let mut src = a.clone();
    src.append_mesh(b);
    let has_col = src.has_vertex_colors();
    let has_uv2 = src.has_uvs2();
    let has_nrm = src.has_explicit_normals();
    let attr_keys: Vec<(String, crate::mesh::CustomAttrKind)> = src
        .custom_attrs
        .iter()
        .map(|(k, attr)| (k.clone(), attr.kind))
        .collect();
    if !has_col && !has_uv2 && !has_nrm && attr_keys.is_empty() {
        return;
    }

    let Some(query) = TriNormalQuery::build(&src) else {
        return;
    };
    let mut cand = Vec::new();
    let mut out_attrs = crate::mesh::empty_custom_attrs_keys(&attr_keys, out.faces.len());

    for fi in 0..out.faces.len() {
        let out_n = out.face_normal(fi);
        let k = out.faces[fi].verts.len();
        let mut f_cols = if has_col { Vec::with_capacity(k) } else { Vec::new() };
        let mut f_uv2s = if has_uv2 { Vec::with_capacity(k) } else { Vec::new() };
        let mut f_nrms = if has_nrm { Vec::with_capacity(k) } else { Vec::new() };
        let mut f_attrs: Vec<Vec<[f32; 4]>> = attr_keys
            .iter()
            .map(|_| Vec::with_capacity(k))
            .collect();

        for ci in 0..k {
            let p = out.verts[out.faces[fi].verts[ci]];
            let hit = query.nearest(p, out_n, &mut cand);
            let best_bary = hit.bary;
            let interp = |vals: [[f32; 4]; 3], kind: crate::mesh::CustomAttrKind| -> [f32; 4] {
                let mut o = [0.0f32; 4];
                for c in 0..4 {
                    o[c] = (vals[0][c] as f64 * best_bary[0]
                        + vals[1][c] as f64 * best_bary[1]
                        + vals[2][c] as f64 * best_bary[2]) as f32;
                }
                crate::mesh::canon_attr4(kind, o)
            };
            let sf = &src.faces[hit.fi];
            if has_col {
                let cols = if sf.colors.len() == sf.verts.len() {
                    [sf.colors[hit.cs[0]], sf.colors[hit.cs[1]], sf.colors[hit.cs[2]]]
                } else {
                    [[1.0, 1.0, 1.0, 1.0]; 3]
                };
                f_cols.push(interp(cols, crate::mesh::CustomAttrKind::Vec4));
            }
            if has_uv2 {
                let uvs = if sf.uvs2.len() == sf.verts.len() {
                    [sf.uvs2[hit.cs[0]], sf.uvs2[hit.cs[1]], sf.uvs2[hit.cs[2]]]
                } else {
                    [[0.0, 0.0]; 3]
                };
                let u = uvs[0][0] as f64 * best_bary[0]
                    + uvs[1][0] as f64 * best_bary[1]
                    + uvs[2][0] as f64 * best_bary[2];
                let v = uvs[0][1] as f64 * best_bary[0]
                    + uvs[1][1] as f64 * best_bary[1]
                    + uvs[2][1] as f64 * best_bary[2];
                f_uv2s.push([
                    crate::det_math::canon_f32(u as f32),
                    crate::det_math::canon_f32(v as f32),
                ]);
            }
            if has_nrm {
                let ns = if sf.normals.len() == sf.verts.len() {
                    [
                        [sf.normals[hit.cs[0]][0], sf.normals[hit.cs[0]][1], sf.normals[hit.cs[0]][2], 0.0],
                        [sf.normals[hit.cs[1]][0], sf.normals[hit.cs[1]][1], sf.normals[hit.cs[1]][2], 0.0],
                        [sf.normals[hit.cs[2]][0], sf.normals[hit.cs[2]][1], sf.normals[hit.cs[2]][2], 0.0],
                    ]
                } else {
                    let fnr = src.face_normal(hit.fi);
                    [[fnr.x as f32, fnr.y as f32, fnr.z as f32, 0.0]; 3]
                };
                let nu = interp(ns, crate::mesh::CustomAttrKind::Normal3);
                f_nrms.push([nu[0], nu[1], nu[2]]);
            }
            for (ai, (name, kind)) in attr_keys.iter().enumerate() {
                let sa = &src.custom_attrs[name];
                let vals = [
                    sa.corners[hit.fi][hit.cs[0]],
                    sa.corners[hit.fi][hit.cs[1]],
                    sa.corners[hit.fi][hit.cs[2]],
                ];
                f_attrs[ai].push(interp(vals, *kind));
            }
        }
        if has_col {
            out.faces[fi].colors = f_cols;
        }
        if has_uv2 {
            out.faces[fi].uvs2 = f_uv2s;
        }
        if has_nrm {
            out.faces[fi].normals = f_nrms;
        }
        for ((name, _), vals) in attr_keys.iter().zip(f_attrs) {
            out_attrs.get_mut(name).unwrap().corners.push(vals);
        }
    }
    out.custom_attrs = out_attrs;
}

/// Apply a pairwise-disjoint group of tools in one batch, automatically falling back to
/// binary-split sub-batches (down to sequential cuts) if the combined batch yields any bad edges.
fn apply_disjoint_group(
    a: &PolyMesh,
    group: &[&PolyMesh],
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if group.is_empty() {
        return Ok(a.clone());
    }
    if group.len() == 1 {
        return boolean_op(a, group[0], op, b_name, op_id);
    }
    let mut merged = group[0].clone();
    for t in &group[1..] {
        merged.append_mesh(t);
    }
    let cand = boolean_op(a, &merged, op, b_name, op_id)?;
    if count_bad_or_unoriented_edges(&cand) == 0 && !cand.faces.is_empty() {
        return Ok(cand);
    }
    // Automatic binary-split fallback so multi-hole batches never fail when sequential cuts pass!
    let mid = group.len() / 2;
    let left = apply_disjoint_group(a, &group[..mid], op, b_name, op_id)?;
    apply_disjoint_group(&left, &group[mid..], op, b_name, op_id)
}

/// Batch boolean of `a` with multiple tool meshes.
/// Pairwise-disjoint tools are chunked (up to 4 tools / 256 faces per pass) into fast BVH boolean
/// passes with automatic binary-split fallback on any grazing seam, while overlapping tools run sequentially.
pub fn boolean_batch(
    a: &PolyMesh,
    tools: &[PolyMesh],
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if tools.is_empty() {
        return Ok(a.clone());
    }
    if tools.len() == 1 {
        return boolean_op(a, &tools[0], op, b_name, op_id);
    }
    if op == BoolOp::Intersect {
        let mut acc = a.clone();
        for t in tools {
            acc = boolean_op(&acc, t, op, b_name, op_id)?;
        }
        return Ok(acc);
    }
    // Partition tools into bounded pairwise-disjoint batches (keeps 4-hole flanges in 1 pass
    // while preventing 8-20+ hole rows from shattering 2 giant plate triangles with 500+ planes).
    const MAX_BATCH_TOOLS: usize = 4;
    const MAX_BATCH_FACES: usize = 256;
    let bbs: Vec<Aabb> = tools.iter().map(|t| t.aabb()).collect();
    let mut used = vec![false; tools.len()];
    let mut acc = a.clone();
    for i in 0..tools.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut group: Vec<&PolyMesh> = vec![&tools[i]];
        let mut group_faces = tools[i].faces.len();
        let mut batch_bbs = vec![bbs[i]];
        for j in (i + 1)..tools.len() {
            if used[j] || group.len() >= MAX_BATCH_TOOLS {
                continue;
            }
            if group_faces + tools[j].faces.len() > MAX_BATCH_FACES {
                continue;
            }
            if !batch_bbs.iter().any(|bb| bb.overlaps(&bbs[j], 1e-4)) {
                group.push(&tools[j]);
                group_faces += tools[j].faces.len();
                batch_bbs.push(bbs[j]);
                used[j] = true;
            }
        }
        acc = apply_disjoint_group(&acc, &group, op, b_name, op_id)?;
    }
    Ok(acc)
}

#[inline]
fn clip_poly_2d_halfplane(
    poly: &[(f64, f64)],
    a: (f64, f64),
    b: (f64, f64),
) -> SmallVec<[(f64, f64); 8]> {
    let mut out: SmallVec<[(f64, f64); 8]> = SmallVec::new();
    let n = poly.len();
    if n == 0 {
        return out;
    }
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let side = |p: (f64, f64)| -> f64 { dx * (p.1 - a.1) - dy * (p.0 - a.0) };
    let mut prev = poly[n - 1];
    let mut prev_s = side(prev);
    for &curr in poly {
        let curr_s = side(curr);
        let prev_in = prev_s >= 0.0;
        let curr_in = curr_s >= 0.0;
        if curr_in {
            if !prev_in {
                let denom = prev_s - curr_s;
                if denom.abs() > 1e-18 {
                    let t = prev_s / denom;
                    out.push((prev.0 + (curr.0 - prev.0) * t, prev.1 + (curr.1 - prev.1) * t));
                }
            }
            out.push(curr);
        } else if prev_in {
            let denom = prev_s - curr_s;
            if denom.abs() > 1e-18 {
                let t = prev_s / denom;
                out.push((prev.0 + (curr.0 - prev.0) * t, prev.1 + (curr.1 - prev.1) * t));
            }
        }
        prev = curr;
        prev_s = curr_s;
    }
    out
}

fn coplanar_tris_overlap_area(a: &[Vec3; 3], b: &[Vec3; 3], n: Vec3) -> f64 {
    let drop_axis = if n.x.abs() >= n.y.abs() && n.x.abs() >= n.z.abs() {
        0
    } else if n.y.abs() >= n.z.abs() {
        1
    } else {
        2
    };
    let proj = |p: Vec3| -> (f64, f64) {
        match drop_axis {
            0 => (p.y, p.z),
            1 => (p.z, p.x),
            _ => (p.x, p.y),
        }
    };
    let mut pa = [proj(a[0]), proj(a[1]), proj(a[2])];
    let mut pb = [proj(b[0]), proj(b[1]), proj(b[2])];
    let cross2 = |p0: (f64, f64), p1: (f64, f64), p2: (f64, f64)| -> f64 {
        (p1.0 - p0.0) * (p2.1 - p0.1) - (p1.1 - p0.1) * (p2.0 - p0.0)
    };
    if cross2(pa[0], pa[1], pa[2]) < 0.0 {
        pa.swap(1, 2);
    }
    if cross2(pb[0], pb[1], pb[2]) < 0.0 {
        pb.swap(1, 2);
    }
    let mut poly: SmallVec<[(f64, f64); 8]> = SmallVec::from_slice(&pa);
    for i in 0..3 {
        poly = clip_poly_2d_halfplane(&poly, pb[i], pb[(i + 1) % 3]);
        if poly.len() < 3 {
            return 0.0;
        }
    }
    let mut area2 = 0.0;
    for i in 0..poly.len() {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % poly.len()];
        area2 += p0.0 * p1.1 - p1.0 * p0.1;
    }
    0.5 * area2.abs()
}

fn tri_plane_overlap_interval(tri: &[Vec3; 3], dists: [f64; 3], line_dir: Vec3, eps: f64) -> Option<(f64, f64)> {
    let mut tmin = f64::INFINITY;
    let mut tmax = f64::NEG_INFINITY;
    let mut count = 0usize;
    for k in 0..3 {
        if dists[k].abs() <= eps {
            let t = tri[k].dot(line_dir);
            tmin = tmin.min(t);
            tmax = tmax.max(t);
            count += 1;
        }
        let kn = (k + 1) % 3;
        if (dists[k] > eps && dists[kn] < -eps) || (dists[k] < -eps && dists[kn] > eps) {
            let frac = dists[k] / (dists[k] - dists[kn]);
            let p = tri[k] + (tri[kn] - tri[k]) * frac;
            let t = p.dot(line_dir);
            tmin = tmin.min(t);
            tmax = tmax.max(t);
            count += 1;
        }
    }
    if count > 0 {
        Some((tmin, tmax))
    } else {
        None
    }
}

fn tris_overlap_3d(a: &Tri, b: &Tri, scale: f64, allow_opposite_coplanar: bool) -> bool {
    let plane_eps = 1e-7 * scale.max(1e-9);
    let da = [
        b.normal.dot(a.v[0]) - b.w,
        b.normal.dot(a.v[1]) - b.w,
        b.normal.dot(a.v[2]) - b.w,
    ];
    let min_da = da[0].min(da[1]).min(da[2]);
    let max_da = da[0].max(da[1]).max(da[2]);
    if min_da > plane_eps || max_da < -plane_eps {
        return false;
    }
    let db = [
        a.normal.dot(b.v[0]) - a.w,
        a.normal.dot(b.v[1]) - a.w,
        a.normal.dot(b.v[2]) - a.w,
    ];
    let min_db = db[0].min(db[1]).min(db[2]);
    let max_db = db[0].max(db[1]).max(db[2]);
    if min_db > plane_eps || max_db < -plane_eps {
        return false;
    }
    let line_dir = a.normal.cross(b.normal);
    if line_dir.len_sq() < 1e-10 {
        if allow_opposite_coplanar && a.normal.dot(b.normal) <= 0.998 {
            return false;
        }
        let area = coplanar_tris_overlap_area(&a.v, &b.v, a.normal);
        let area_eps = 1e-10 * scale * scale;
        return area > area_eps;
    }
    if allow_opposite_coplanar
        && (max_da <= plane_eps || min_da >= -plane_eps || max_db <= plane_eps || min_db >= -plane_eps)
    {
        return false;
    }
    let d = line_dir.normalized();
    let Some((ta0, ta1)) = tri_plane_overlap_interval(&a.v, da, d, plane_eps) else {
        return false;
    };
    let Some((tb0, tb1)) = tri_plane_overlap_interval(&b.v, db, d, plane_eps) else {
        return false;
    };
    ta0.max(tb0) < ta1.min(tb1) - 1e-7 * scale.max(1e-9)
}

/// Test whether two triangles intersect in a self-intersection sense during half-edge collapse,
/// reusing the kernel's exact `Tri`, `tris_overlap_3d`, and `coplanar_tris_overlap_area` predicates.
pub(crate) fn tri_pair_self_intersects(
    va: [Vec3; 3],
    ia: [usize; 3],
    vb: [Vec3; 3],
    ib: [usize; 3],
    mesh_scale: f64,
) -> bool {
    let mut shared = 0u32;
    let mut shared_a = [false; 3];
    let mut shared_b = [false; 3];
    for p in 0..3 {
        for q in 0..3 {
            if ia[p] == ib[q] {
                shared += 1;
                shared_a[p] = true;
                shared_b[q] = true;
            }
        }
    }
    if shared >= 3 {
        return true;
    }
    let scale = mesh_scale.max(1e-9);
    let min_cross = (1e-13 * scale * scale).max(1e-30);
    let plane_eps = 1e-6 * scale;
    let area_eps = 1e-10 * scale * scale;
    if shared == 2 {
        let ni = (va[1] - va[0]).cross(va[2] - va[0]);
        let nj = (vb[1] - vb[0]).cross(vb[2] - vb[0]);
        if ni.dot(nj) >= -1e-12 {
            return false;
        }
        let (Some(ta), Some(tb)) = (
            Tri::from_verts_tol(va[0], va[1], va[2], 0, 0, 0, min_cross),
            Tri::from_verts_tol(vb[0], vb[1], vb[2], 0, 0, 0, min_cross),
        ) else {
            return false;
        };
        if ta.normal.dot(tb.normal) < -0.999999 {
            let max_off = tb
                .v
                .iter()
                .map(|&v| (ta.normal.dot(v) - ta.w).abs())
                .fold(0.0f64, f64::max);
            return max_off < plane_eps && coplanar_tris_overlap_area(&ta.v, &tb.v, ta.normal) > area_eps;
        }
        return false;
    }
    if shared == 1 {
        let edge_pierces = |edge_t: &[Vec3; 3], edge_s: &[bool; 3], face_t: &[Vec3; 3]| -> bool {
            let mut u_idx = [0usize; 2];
            let mut k = 0usize;
            for i in 0..3 {
                if !edge_s[i] && k < 2 {
                    u_idx[k] = i;
                    k += 1;
                }
            }
            if k < 2 {
                return false;
            }
            let p0 = edge_t[u_idx[0]];
            let p1 = edge_t[u_idx[1]];
            let fnrm = (face_t[1] - face_t[0]).cross(face_t[2] - face_t[0]);
            let flen = fnrm.len();
            if flen < min_cross {
                return false;
            }
            let u_n = fnrm / flen;
            let d0 = (p0 - face_t[0]).dot(u_n);
            let d1 = (p1 - face_t[0]).dot(u_n);
            let margin = 1e-7 * scale;
            if (d0 > margin && d1 > margin) || (d0 < -margin && d1 < -margin) {
                return false;
            }
            let denom = d0 - d1;
            if denom.abs() <= 1e-18 {
                return false;
            }
            let t = d0 / denom;
            if t <= 1e-6 || t >= 1.0 - 1e-6 {
                return false;
            }
            let p = p0 + (p1 - p0) * t;
            let c_eps = 1e-7 * scale * flen;
            (0..3).all(|m| {
                let e = face_t[(m + 1) % 3] - face_t[m];
                e.cross(p - face_t[m]).dot(u_n) > c_eps
            })
        };
        return edge_pierces(&va, &shared_a, &vb) || edge_pierces(&vb, &shared_b, &va);
    }
    let aabb_a = Aabb {
        min: va[0].min(va[1]).min(va[2]),
        max: va[0].max(va[1]).max(va[2]),
    };
    let aabb_b = Aabb {
        min: vb[0].min(vb[1]).min(vb[2]),
        max: vb[0].max(vb[1]).max(vb[2]),
    };
    if !aabb_a.overlaps(&aabb_b, 1e-6 * scale) {
        return false;
    }
    let (Some(ta), Some(tb)) = (
        Tri::from_verts_tol(va[0], va[1], va[2], 0, 0, 0, min_cross),
        Tri::from_verts_tol(vb[0], vb[1], vb[2], 0, 0, 0, min_cross),
    ) else {
        return false;
    };
    tris_overlap_3d(&ta, &tb, scale, false)
}

/// Fast BVH-accelerated inter-shell overlap check for multi-component meshes.
/// Uses a shell-level BVH + single global triangle BVH with bounded work budgets;
/// cleanly permits valid negative-volume inner cavities whose triangles do not intersect the outer shell.
pub fn has_overlapping_components(mesh: &PolyMesh) -> bool {
    check_overlap_and_self_impl(mesh, mesh.faces.len().min(2), true, false, false).0
}

/// Combined overlap and intra-component self-intersection check sharing `face_components`,
/// component AABBs, and scratch buffers so clean multi-shell parts never build redundant BVHs.
pub(crate) fn check_overlap_and_self(mesh: &PolyMesh, components_hint: usize) -> (bool, bool) {
    check_overlap_and_self_impl(mesh, components_hint, true, true, false)
}

/// Check intra-component self-intersections only (permitting intentional socket-embedded multi-shell overlap).
pub(crate) fn has_intra_component_self_intersections(mesh: &PolyMesh) -> bool {
    check_overlap_and_self_impl(mesh, mesh.faces.len().min(2), false, true, false).1
}

pub(crate) fn has_strict_interpenetration(mesh: &PolyMesh) -> bool {
    check_overlap_and_self_impl(mesh, 2, true, false, true).0
}

fn check_overlap_and_self_impl(
    mesh: &PolyMesh,
    components_hint: usize,
    check_overlap: bool,
    check_self: bool,
    allow_opposite_coplanar: bool,
) -> (bool, bool) {
    let n_faces = mesh.faces.len();
    if n_faces < 2 {
        return (false, false);
    }
    if components_hint <= 1 {
        return (false, check_self && has_self_intersections(mesh));
    }

    // 1. Sort-based face-edge Union-Find to partition connected shell components
    let (nc, face_comp) = face_components(mesh);
    if nc <= 1 {
        return (false, check_self && has_self_intersections(mesh));
    }

    // 2. Per-component AABB and signed volume in one O(N) pass (centroid-shifted for far origin)
    let mut comp_bbs: Vec<Aabb> = vec![Aabb::empty(); nc];
    let mut comp_vols: Vec<f64> = vec![0.0; nc];
    let mut comp_anchor: Vec<Option<Vec3>> = vec![None; nc];
    let mut global_bb = Aabb::empty();
    for fi in 0..n_faces {
        let cid = face_comp[fi] as usize;
        for &vi in &mesh.faces[fi].verts {
            let p = mesh.verts[vi];
            comp_bbs[cid].include(p);
            global_bb.include(p);
        }
        let Some(&v0_idx) = mesh.faces[fi].verts.first() else { continue };
        let c_ref = *comp_anchor[cid].get_or_insert(mesh.verts[v0_idx]);
        for [a, b, c] in mesh.triangulate_face(fi) {
            let r0 = mesh.verts[a] - c_ref;
            let r1 = mesh.verts[b] - c_ref;
            let r2 = mesh.verts[c] - c_ref;
            comp_vols[cid] += r0.dot(r1.cross(r2));
        }
    }
    for v in &mut comp_vols {
        *v /= 6.0;
    }

    if !global_bb.is_valid() {
        return (false, false);
    }
    let mesh_scale = global_bb.size().x.max(global_bb.size().y).max(global_bb.size().z).max(1e-9);
    let aabb_eps = 1e-6 * mesh_scale;
    let min_cross = (1e-13 * mesh_scale * mesh_scale).max(1e-30);
    let min_solid_vol = (1e-15 * mesh_scale.powi(3)).max(1e-45);

    // 3. Shell-level BVH query: find components whose AABBs truly overlap another component
    let mut cand: Vec<u32> = Vec::new();
    if check_overlap {
        let shell_bvh = AabbBvh::build(&comp_bbs);
        let mut any_overlap = false;
        let mut active = vec![false; nc];
        for ci in 0..nc {
            if shell_bvh.has_overlapping_other(&comp_bbs, ci, aabb_eps) {
                active[ci] = true;
                any_overlap = true;
            }
        }

        // 4. Inter-component triangle overlap + lazy containment for active shell pairs
        if any_overlap {
            let mut active_faces: Vec<(u64, usize)> = Vec::new();
            for (fi, &cid32) in face_comp.iter().enumerate() {
                if active[cid32 as usize] {
                    active_faces.push((cid32 as u64, fi));
                }
            }
            crate::det_math::sort_u64_usize(&mut active_faces);

            let mut tris: Vec<Tri> = Vec::with_capacity(active_faces.len() * 2);
            let mut tri_aabbs: Vec<Aabb> = Vec::with_capacity(active_faces.len() * 2);
            let mut tri_comp: Vec<u32> = Vec::with_capacity(active_faces.len() * 2);
            let mut comp_range: Vec<(usize, usize)> = vec![(0, 0); nc];
            let mut comp_sample: Vec<Option<Vec3>> = vec![None; nc];
            let mut idx = 0usize;
            while idx < active_faces.len() {
                let cid32 = active_faces[idx].0 as u32;
                let cid = cid32 as usize;
                let tri_start = tris.len();
                while idx < active_faces.len() && active_faces[idx].0 as u32 == cid32 {
                    let fi = active_faces[idx].1;
                    for [a, b, c] in mesh.triangulate_face(fi) {
                        if let Some(t) = Tri::from_verts_tol(mesh.verts[a], mesh.verts[b], mesh.verts[c], 0, 0, 0, min_cross) {
                            if comp_sample[cid].is_none() {
                                comp_sample[cid] = Some(if allow_opposite_coplanar {
                                    t.centroid - t.normal * (1e-5 * mesh_scale)
                                } else {
                                    t.centroid
                                });
                            }
                            tri_aabbs.push(t.aabb);
                            tris.push(t);
                            tri_comp.push(cid32);
                        }
                    }
                    idx += 1;
                }
                comp_range[cid] = (tri_start, tris.len());
            }
            let nt = tris.len();
            if nt >= 2 {
                let tri_bvh = AabbBvh::build(&tri_aabbs);
                let mut tri_budget: usize = 500_000;
                let mut visit_budget: usize = 1_000_000;
                for i in 0..nt {
                    if tri_budget == 0 || visit_budget == 0 {
                        break;
                    }
                    let ci = tri_comp[i];
                    let ti = &tris[i];
                    tri_bvh.query_aabb(&ti.aabb, aabb_eps, visit_budget.min(4096), &mut cand);
                    visit_budget = visit_budget.saturating_sub(cand.len());
                    for &j_u32 in &cand {
                        let j = j_u32 as usize;
                        if j > i && tri_comp[j] != ci && ti.aabb.overlaps(&tri_aabbs[j], aabb_eps) {
                            if tri_budget == 0 {
                                break;
                            }
                            tri_budget -= 1;
                            if tris_overlap_3d(ti, &tris[j], mesh_scale, allow_opposite_coplanar) {
                                return (true, false);
                            }
                        }
                    }
                }

                // Solid-inside-solid full containment using signed enclosing parity (handles outer(+) -> cavity(-) -> core(+))
                let mut comp_bvhs: Vec<Option<AabbBvh>> = (0..nc).map(|_| None).collect();
                for c_in in 0..nc {
                    if !active[c_in] || comp_vols[c_in] <= min_solid_vol {
                        continue;
                    }
                    let Some(p) = comp_sample[c_in] else { continue };
                    let p_bb = Aabb { min: p, max: p };
                    shell_bvh.query_aabb(&p_bb, aabb_eps, nc, &mut cand);
                    let mut depth = 0i32;
                    for &o_u32 in &cand {
                        let o = o_u32 as usize;
                        if o == c_in || comp_vols[o].abs() <= comp_vols[c_in].abs() {
                            continue;
                        }
                        if comp_bbs[o].overlaps(&p_bb, aabb_eps) {
                            let (s, e) = comp_range[o];
                            if e > s {
                                let bvh_o = comp_bvhs[o].get_or_insert_with(|| AabbBvh::build(&tri_aabbs[s..e]));
                                if bvh_point_inside_filtered(bvh_o, &comp_bbs[o], &tris[s..e], None, 0, p) {
                                    depth += if comp_vols[o] > 0.0 { 1 } else { -1 };
                                }
                            }
                        }
                    }
                    if depth > 0 {
                        return (true, false);
                    }
                }
            }
        }
    }

    // 5. No shells overlap: check intra-component self-intersection per component using O(F) flat buckets
    if check_self {
        let mut comp_counts = vec![0usize; nc];
        for &cid in &face_comp {
            comp_counts[cid as usize] += 1;
        }
        let mut comp_offsets = vec![0usize; nc + 1];
        for ci in 0..nc {
            comp_offsets[ci + 1] = comp_offsets[ci] + comp_counts[ci];
        }
        let mut write_pos = comp_offsets[..nc].to_vec();
        let mut comp_faces = vec![0usize; n_faces];
        for (fi, &cid) in face_comp.iter().enumerate() {
            let cid = cid as usize;
            comp_faces[write_pos[cid]] = fi;
            write_pos[cid] += 1;
        }

        let mut self_tri_v: Vec<[u32; 3]> = Vec::new();
        let mut self_budget: usize = 500_000;

        for ci in 0..nc {
            if self_budget == 0 {
                break;
            }
            let s = comp_offsets[ci];
            let e = comp_offsets[ci + 1];
            if e - s < 2 {
                continue;
            }
            let c_bb = comp_bbs[ci];
            if !c_bb.is_valid() {
                continue;
            }
            let c_scale = c_bb.size().x.max(c_bb.size().y).max(c_bb.size().z).max(1e-9);
            let c_aabb_eps = 1e-6 * c_scale;
            let c_min_cross = (1e-13 * c_scale * c_scale).max(1e-30);
            let c_plane_eps = 1e-6 * c_scale;
            let c_area_eps = 1e-10 * c_scale * c_scale;
            if mesh_slice_has_self_intersection(
                mesh,
                Some(&comp_faces[s..e]),
                c_min_cross,
                c_scale,
                c_aabb_eps,
                c_plane_eps,
                c_area_eps,
                &mut self_budget,
                &mut self_tri_v,
            ) {
                return (false, true);
            }
        }
    }

    (false, false)
}

#[allow(clippy::too_many_arguments)]
fn mesh_slice_has_self_intersection(
    mesh: &PolyMesh,
    faces: Option<&[usize]>,
    min_cross: f64,
    mesh_scale: f64,
    aabb_eps: f64,
    plane_eps: f64,
    area_eps: f64,
    budget: &mut usize,
    tri_v: &mut Vec<[u32; 3]>,
) -> bool {
    let min_cross_sq = min_cross * min_cross;
    tri_v.clear();
    let mut push_face = |fi: usize| {
        for [a, b, c] in mesh.triangulate_face(fi) {
            if a == b || b == c || c == a {
                continue;
            }
            let v0 = mesh.verts[a];
            let v1 = mesh.verts[b];
            let v2 = mesh.verts[c];
            let n2 = (v1 - v0).cross(v2 - v0).len_sq();
            if n2.is_finite() && n2 >= min_cross_sq {
                tri_v.push([a as u32, b as u32, c as u32]);
            }
        }
    };
    if let Some(list) = faces {
        for &fi in list {
            push_face(fi);
        }
    } else {
        for fi in 0..mesh.faces.len() {
            push_face(fi);
        }
    }

    let nt = tri_v.len();
    if nt < 2 {
        return false;
    }

    let verts = &mesh.verts;
    let tri_aabb = |vi: [u32; 3]| -> Aabb {
        let v0 = verts[vi[0] as usize];
        let v1 = verts[vi[1] as usize];
        let v2 = verts[vi[2] as usize];
        Aabb {
            min: v0.min(v1).min(v2),
            max: v0.max(v1).max(v2),
        }
    };

    let check_pair = |i: usize, j: usize, budget: &mut usize| -> bool {
        let vi = tri_v[i];
        let vj = tri_v[j];
        let mut shared = 0u32;
        for &a in &vi {
            if a == vj[0] || a == vj[1] || a == vj[2] {
                shared += 1;
            }
        }
        match shared {
            1 => {
                if *budget == 0 {
                    return false;
                }
                let bbi = tri_aabb(vi);
                let bbj = tri_aabb(vj);
                if !bbi.overlaps(&bbj, aabb_eps) {
                    return false;
                }
                *budget -= 1;
                let ia = [vi[0] as usize, vi[1] as usize, vi[2] as usize];
                let ib = [vj[0] as usize, vj[1] as usize, vj[2] as usize];
                tri_pair_self_intersects(
                    [verts[ia[0]], verts[ia[1]], verts[ia[2]]],
                    ia,
                    [verts[ib[0]], verts[ib[1]], verts[ib[2]]],
                    ib,
                    mesh_scale,
                )
            }
            2 => {
                let vi0 = verts[vi[0] as usize];
                let vi1 = verts[vi[1] as usize];
                let vi2 = verts[vi[2] as usize];
                let vj0 = verts[vj[0] as usize];
                let vj1 = verts[vj[1] as usize];
                let vj2 = verts[vj[2] as usize];
                let ni = (vi1 - vi0).cross(vi2 - vi0);
                let nj = (vj1 - vj0).cross(vj2 - vj0);
                if ni.dot(nj) >= -1e-12 {
                    return false;
                }
                let (Some(ti), Some(tj)) = (
                    Tri::from_verts_tol(vi0, vi1, vi2, 0, 0, 0, min_cross),
                    Tri::from_verts_tol(vj0, vj1, vj2, 0, 0, 0, min_cross),
                ) else {
                    return false;
                };
                if ti.normal.dot(tj.normal) < -0.999999 {
                    if *budget == 0 {
                        return false;
                    }
                    *budget -= 1;
                    let max_off = tj
                        .v
                        .iter()
                        .map(|&v| (ti.normal.dot(v) - ti.w).abs())
                        .fold(0.0f64, f64::max);
                    max_off < plane_eps
                        && coplanar_tris_overlap_area(&ti.v, &tj.v, ti.normal) > area_eps
                } else {
                    false
                }
            }
            3 => true,
            _ => {
                let bbi = tri_aabb(vi);
                let bbj = tri_aabb(vj);
                if !bbi.overlaps(&bbj, aabb_eps) {
                    return false;
                }
                let (Some(ti), Some(tj)) = (
                    Tri::from_verts_tol(
                        verts[vi[0] as usize],
                        verts[vi[1] as usize],
                        verts[vi[2] as usize],
                        0,
                        0,
                        0,
                        min_cross,
                    ),
                    Tri::from_verts_tol(
                        verts[vj[0] as usize],
                        verts[vj[1] as usize],
                        verts[vj[2] as usize],
                        0,
                        0,
                        0,
                        min_cross,
                    ),
                ) else {
                    return false;
                };
                if *budget == 0 {
                    return false;
                }
                *budget -= 1;
                tris_overlap_3d(&ti, &tj, mesh_scale, false)
            }
        }
    };

    if nt <= 24 {
        for i in 0..nt {
            for j in (i + 1)..nt {
                if *budget == 0 {
                    return false;
                }
                if check_pair(i, j, budget) {
                    return true;
                }
            }
        }
        return false;
    }

    let mut tri_aabbs: Vec<Aabb> = Vec::with_capacity(nt);
    for &vi in tri_v.iter() {
        tri_aabbs.push(tri_aabb(vi));
    }
    let bvh = AabbBvh::build(&tri_aabbs);
    drop(tri_aabbs);

    let nodes = &bvh.nodes;
    let idxs = &bvh.indices;
    if nodes.is_empty() {
        return false;
    }
    let mut pair_budget: usize = 1_000_000;
    let mut stack: SmallVec<[(u32, u32); 128]> = SmallVec::new();
    stack.push((0, 0));
    while let Some((a, b)) = stack.pop() {
        if *budget == 0 || pair_budget == 0 {
            break;
        }
        if a == b {
            let na = &nodes[a as usize];
            if na.count > 0 {
                let s = na.left as usize;
                let e = s + na.count as usize;
                for p in s..e {
                    let i = idxs[p] as usize;
                    for q in (p + 1)..e {
                        if *budget == 0 || pair_budget == 0 {
                            return false;
                        }
                        pair_budget -= 1;
                        if check_pair(i, idxs[q] as usize, budget) {
                            return true;
                        }
                    }
                }
            } else {
                let l = na.left;
                let r = na.right;
                stack.push((l, r));
                stack.push((r, r));
                stack.push((l, l));
            }
        } else {
            let na = &nodes[a as usize];
            let nb = &nodes[b as usize];
            if !na.aabb.overlaps(&nb.aabb, aabb_eps) {
                continue;
            }
            if na.count > 0 && nb.count > 0 {
                let sa = na.left as usize;
                let ea = sa + na.count as usize;
                let sb = nb.left as usize;
                let eb = sb + nb.count as usize;
                for p in sa..ea {
                    let i = idxs[p] as usize;
                    for q in sb..eb {
                        if *budget == 0 || pair_budget == 0 {
                            return false;
                        }
                        pair_budget -= 1;
                        if check_pair(i, idxs[q] as usize, budget) {
                            return true;
                        }
                    }
                }
            } else if na.count > 0 {
                stack.push((a, nb.right));
                stack.push((a, nb.left));
            } else if nb.count > 0 {
                stack.push((na.right, b));
                stack.push((na.left, b));
            } else {
                let ea = (na.aabb.max.x - na.aabb.min.x)
                    + (na.aabb.max.y - na.aabb.min.y)
                    + (na.aabb.max.z - na.aabb.min.z);
                let eb = (nb.aabb.max.x - nb.aabb.min.x)
                    + (nb.aabb.max.y - nb.aabb.min.y)
                    + (nb.aabb.max.z - nb.aabb.min.z);
                if ea >= eb {
                    stack.push((na.right, b));
                    stack.push((na.left, b));
                } else {
                    stack.push((a, nb.right));
                    stack.push((a, nb.left));
                }
            }
        }
    }
    false
}

/// Fast BVH-accelerated geometric self-intersection detector for a single mesh.
/// Checks both non-adjacent triangle crossings and 180-deg coplanar edge fold-overs.
pub fn has_self_intersections(mesh: &PolyMesh) -> bool {
    if mesh.faces.len() < 2 {
        return false;
    }
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return false;
    }
    let mesh_scale = bb.size().x.max(bb.size().y).max(bb.size().z).max(1e-9);
    let aabb_eps = 1e-6 * mesh_scale;
    let min_cross = (1e-13 * mesh_scale * mesh_scale).max(1e-30);
    let plane_eps = 1e-6 * mesh_scale;
    let area_eps = 1e-10 * mesh_scale * mesh_scale;

    let mut tri_v: Vec<[u32; 3]> = Vec::new();
    let mut budget: usize = 500_000;
    mesh_slice_has_self_intersection(
        mesh,
        None,
        min_cross,
        mesh_scale,
        aabb_eps,
        plane_eps,
        area_eps,
        &mut budget,
        &mut tri_v,
    )
}

//! Tier 1 Curves & 2D Sketch Extrusion with Holes:
//! - Bezier & clamped uniform B-Spline / NURBS 3D curve evaluators (Cox-de Boor)
//! - 2D polygon extrusion with arbitrary inner holes (mutual-visibility bridge + ear-clipping)
//! - Variable-scale & twist 3D rail sweep (`make_sweep_advanced`)

use crate::math::Vec3;
use crate::mesh::{edge_key, PolyMesh};
use smallvec::{smallvec, SmallVec};

/// Evaluate a Bezier curve (De Casteljau) across `segs` segments.
pub fn eval_bezier_3d(ctrl: &[Vec3], segs: usize) -> Result<Vec<Vec3>, String> {
    if ctrl.len() < 2 {
        return Err("bezier requires at least 2 control points".into());
    }
    if ctrl.len() > 64 {
        return Err("bezier exceeds 64 control points".into());
    }
    if ctrl.iter().any(|p| !p.is_finite()) {
        return Err("bezier control points must be finite".into());
    }
    let segs = segs.clamp(4, 128);
    let mut out = Vec::with_capacity(segs + 1);
    let mut work = Vec::with_capacity(ctrl.len());
    for i in 0..=segs {
        let t = (i as f64) / (segs as f64);
        work.clear();
        work.extend_from_slice(ctrl);
        let mut n = work.len();
        while n > 1 {
            for j in 0..(n - 1) {
                work[j] = work[j] * (1.0 - t) + work[j + 1] * t;
            }
            n -= 1;
        }
        out.push(work[0]);
    }
    Ok(out)
}

/// Evaluate a clamped uniform B-Spline / NURBS curve (Cox-de Boor) of `degree` (1..=5).
pub fn eval_nurbs_3d(ctrl: &[Vec3], weights: Option<&[f64]>, degree: usize, segs: usize) -> Result<Vec<Vec3>, String> {
    let n = ctrl.len();
    if n < 2 {
        return Err("nurbs requires at least 2 control points".into());
    }
    if n > 128 {
        return Err("nurbs exceeds 128 control points".into());
    }
    if ctrl.iter().any(|p| !p.is_finite()) {
        return Err("nurbs control points must be finite".into());
    }
    if let Some(ws) = weights {
        if ws.iter().any(|w| !w.is_finite()) {
            return Err("nurbs weights must be finite".into());
        }
    }
    let p = degree.clamp(1, (n - 1).min(5));
    let segs = segs.clamp(4, 128);

    // Clamped uniform knot vector of length n + p + 1
    let m = n + p;
    let mut knots = vec![0.0f64; m + 1];
    let internal = m - 2 * p;
    for i in 0..=m {
        if i <= p {
            knots[i] = 0.0;
        } else if i >= m - p {
            knots[i] = 1.0;
        } else {
            knots[i] = ((i - p) as f64) / (internal.max(1) as f64);
        }
    }

    let mut out = Vec::with_capacity(segs + 1);
    for s in 0..=segs {
        let u = if s == segs { 1.0 - 1e-12 } else { (s as f64) / (segs as f64) };
        // Cox-de Boor basis evaluation
        let mut basis = vec![0.0f64; n];
        for i in 0..n {
            if u >= knots[i] && u < knots[i + 1] {
                basis[i] = 1.0;
            }
        }
        for d in 1..=p {
            let mut next = vec![0.0f64; n];
            for i in 0..n {
                let d1 = knots[i + d] - knots[i];
                let t1 = if d1.abs() > 1e-12 { ((u - knots[i]) / d1) * basis[i] } else { 0.0 };
                let t2 = if i + 1 < n {
                    let d2 = knots[i + d + 1] - knots[i + 1];
                    if d2.abs() > 1e-12 { ((knots[i + d + 1] - u) / d2) * basis[i + 1] } else { 0.0 }
                } else {
                    0.0
                };
                next[i] = t1 + t2;
            }
            basis = next;
        }
        let mut num = Vec3::ZERO;
        let mut den = 0.0f64;
        for i in 0..n {
            let w = weights.and_then(|ws| ws.get(i).copied()).unwrap_or(1.0).max(1e-6);
            let bw = basis[i] * w;
            num += ctrl[i] * bw;
            den += bw;
        }
        out.push(if den.abs() > 1e-12 { num / den } else { ctrl[n - 1] });
    }
    if let Some(last) = out.last_mut() {
        *last = ctrl[n - 1];
    }
    Ok(out)
}

pub(crate) fn poly_area_2d(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len();
    let mut a = 0.0;
    for i in 0..n {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % n];
        a += x0 * y1 - x1 * y0;
    }
    0.5 * a
}

#[inline]
fn cross2d(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

#[inline]
fn point_seg_dist_sq_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-30 {
        return (p.0 - a.0).powi(2) + (p.1 - a.1).powi(2);
    }
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l2).clamp(0.0, 1.0);
    let qx = a.0 + dx * t;
    let qy = a.1 + dy * t;
    (p.0 - qx).powi(2) + (p.1 - qy).powi(2)
}

pub(crate) fn point_in_poly_2d(p: (f64, f64), poly: &[(f64, f64)]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        if ((yi > p.1) != (yj > p.1)) && (p.0 < (xj - xi) * (p.1 - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

pub(crate) fn segs_intersect_2d(
    a: (f64, f64),
    b: (f64, f64),
    c: (f64, f64),
    d: (f64, f64),
    eps: f64,
) -> bool {
    let max_ax = a.0.max(b.0);
    let min_ax = a.0.min(b.0);
    let max_ay = a.1.max(b.1);
    let min_ay = a.1.min(b.1);
    if c.0.max(d.0) + eps < min_ax
        || c.0.min(d.0) - eps > max_ax
        || c.1.max(d.1) + eps < min_ay
        || c.1.min(d.1) - eps > max_ay
    {
        return false;
    }
    let c1 = cross2d(a, b, c);
    let c2 = cross2d(a, b, d);
    let c3 = cross2d(c, d, a);
    let c4 = cross2d(c, d, b);
    if ((c1 > 0.0 && c2 < 0.0) || (c1 < 0.0 && c2 > 0.0))
        && ((c3 > 0.0 && c4 < 0.0) || (c3 < 0.0 && c4 > 0.0))
    {
        return true;
    }
    let eps_sq = eps * eps;
    point_seg_dist_sq_2d(c, a, b) <= eps_sq
        || point_seg_dist_sq_2d(d, a, b) <= eps_sq
        || point_seg_dist_sq_2d(a, c, d) <= eps_sq
        || point_seg_dist_sq_2d(b, c, d) <= eps_sq
}

pub(crate) fn poly_has_self_intersection_2d(poly: &[(f64, f64)], eps: f64) -> bool {
    let n = poly.len();
    if n < 4 {
        return false;
    }
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            if segs_intersect_2d(a, b, poly[j], poly[(j + 1) % n], eps) {
                return true;
            }
        }
    }
    false
}

/// Validate outer contour and optional inner holes prior to 2D triangulation / extrusion.
/// Expects `outer` in CCW order (`area > 0`) and each hole in CW order (`area < 0`).
#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
pub fn validate_extrude2d_contours(outer: &[(f64, f64)], holes: &[Vec<(f64, f64)>]) -> Result<(), String> {
    if outer.len() < 3 || outer.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
        return Err("extrude2d: outer contour requires >= 3 finite points".into());
    }
    let scale = poly_scale_2d(outer);
    let eps = (1e-8 * scale).max(1e-12);
    let min_area = 1e-10 * scale * scale;
    let outer_area = poly_area_2d(outer);
    if !outer_area.is_finite() || outer_area <= min_area {
        return Err("extrude2d: outer contour is degenerate (near-zero area)".into());
    }
    if poly_has_self_intersection_2d(outer, eps) {
        return Err("extrude2d: outer contour self-intersects".into());
    }
    for (hi, h) in holes.iter().enumerate() {
        if h.len() < 3 || h.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
            return Err("extrude2d: hole contour requires >= 3 finite points".into());
        }
        let ha = poly_area_2d(h);
        if !ha.is_finite() || ha >= -min_area {
            return Err("extrude2d: hole contour is degenerate (near-zero area)".into());
        }
        if poly_has_self_intersection_2d(h, eps) {
            return Err("extrude2d: hole contour self-intersects".into());
        }
        for i in 0..h.len() {
            let ha0 = h[i];
            let ha1 = h[(i + 1) % h.len()];
            for j in 0..outer.len() {
                if segs_intersect_2d(ha0, ha1, outer[j], outer[(j + 1) % outer.len()], eps) {
                    return Err("extrude2d: hole crosses or touches outer contour boundary".into());
                }
            }
        }
        if !h.iter().all(|&p| point_in_poly_2d(p, outer)) {
            return Err("extrude2d: hole lies outside outer contour".into());
        }
        for h2 in holes.iter().skip(hi + 1) {
            for i in 0..h.len() {
                let ha0 = h[i];
                let ha1 = h[(i + 1) % h.len()];
                for j in 0..h2.len() {
                    if segs_intersect_2d(ha0, ha1, h2[j], h2[(j + 1) % h2.len()], eps) {
                        return Err("extrude2d: holes intersect or touch".into());
                    }
                }
            }
            if point_in_poly_2d(h[0], h2) || point_in_poly_2d(h2[0], h) {
                return Err("extrude2d: holes overlap or are nested".into());
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_outer_and_holes_2d(outer: &[(f64, f64)], holes: &[Vec<(f64, f64)>]) -> bool {
    validate_extrude2d_contours(outer, holes).is_ok()
}

fn poly_scale_2d(pts: &[(f64, f64)]) -> f64 {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in pts {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    (max_x - min_x).max(max_y - min_y).max(1e-12)
}

fn pt_in_tri_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64), eps_cross: f64) -> bool {
    let c1 = cross2d(a, b, p);
    let c2 = cross2d(b, c, p);
    let c3 = cross2d(c, a, p);
    c1 >= -eps_cross && c2 >= -eps_cross && c3 >= -eps_cross
}

fn segs_properly_intersect(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64), eps_cross: f64) -> bool {
    let d1 = cross2d(a, b, c);
    let d2 = cross2d(a, b, d);
    let d3 = cross2d(c, d, a);
    let d4 = cross2d(c, d, b);
    ((d1 > eps_cross && d2 < -eps_cross) || (d1 < -eps_cross && d2 > eps_cross))
        && ((d3 > eps_cross && d4 < -eps_cross) || (d3 < -eps_cross && d4 > eps_cross))
}

fn ear_clip_2d(poly: &[(f64, f64)], indices: &[usize]) -> Vec<[usize; 3]> {
    let scale = poly_scale_2d(poly);
    let eps_cross = 1e-11 * scale * scale;
    let eps_dup = 1e-10 * scale;
    let mut rem: Vec<usize> = (0..poly.len()).collect();
    let mut tris = Vec::with_capacity(poly.len().saturating_sub(2));
    let mut guard = poly.len() * poly.len() + 16;
    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut clipped = false;
        for i in 0..m {
            let ip = rem[(i + m - 1) % m];
            let ic = rem[i];
            let inx = rem[(i + 1) % m];
            let a = poly[ip];
            let b = poly[ic];
            let c = poly[inx];
            if cross2d(a, b, c) <= eps_cross {
                continue;
            }
            let mut has_inside = false;
            for &k in &rem {
                if k == ip || k == ic || k == inx {
                    continue;
                }
                let pk = poly[k];
                // Ignore bridge duplicate coordinates
                if (pk.0 - a.0).abs() < eps_dup && (pk.1 - a.1).abs() < eps_dup {
                    continue;
                }
                if (pk.0 - b.0).abs() < eps_dup && (pk.1 - b.1).abs() < eps_dup {
                    continue;
                }
                if (pk.0 - c.0).abs() < eps_dup && (pk.1 - c.1).abs() < eps_dup {
                    continue;
                }
                if pt_in_tri_2d(pk, a, b, c, eps_cross) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                if indices[ip] != indices[ic] && indices[ic] != indices[inx] && indices[inx] != indices[ip] {
                    tris.push([indices[ip], indices[ic], indices[inx]]);
                }
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate/collinear fallback: clip best positive-area corner
            let mut best_i = 0usize;
            let mut best_a = -1e30;
            for i in 0..m {
                let a = cross2d(poly[rem[(i + m - 1) % m]], poly[rem[i]], poly[rem[(i + 1) % m]]);
                if a > best_a {
                    best_a = a;
                    best_i = i;
                }
            }
            let ip = rem[(best_i + m - 1) % m];
            let ic = rem[best_i];
            let inx = rem[(best_i + 1) % m];
            if indices[ip] != indices[ic] && indices[ic] != indices[inx] && indices[inx] != indices[ip] {
                tris.push([indices[ip], indices[ic], indices[inx]]);
            }
            rem.remove(best_i);
        }
    }
    if rem.len() == 3 {
        let (a, b, c) = (indices[rem[0]], indices[rem[1]], indices[rem[2]]);
        if a != b && b != c && c != a {
            tris.push([a, b, c]);
        }
    }
    tris
}

/// Extract and chain closed directed boundary loops `(u -> v)` around `face_indices` (zero HashMaps).
pub(crate) fn extract_face_set_boundary_loops(
    mesh: &PolyMesh,
    face_indices: &[usize],
) -> Option<Vec<Vec<usize>>> {
    if face_indices.is_empty() {
        return None;
    }
    let mut half_edges: Vec<(u64, usize)> = Vec::with_capacity(face_indices.len() * 4);
    for &fi in face_indices {
        let fv = &mesh.faces[fi].verts;
        let k = fv.len();
        for i in 0..k {
            let a = fv[i];
            let b = fv[(i + 1) % k];
            if a != b {
                if a < b {
                    half_edges.push((((a as u64) << 32) | (b as u64), 1usize));
                } else {
                    half_edges.push((((b as u64) << 32) | (a as u64), 0usize));
                }
            }
        }
    }
    crate::det_math::sort_u64_usize(&mut half_edges);

    let mut bnd: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < half_edges.len() {
        let (ek, dir) = half_edges[i];
        let mut j = i + 1;
        while j < half_edges.len() && half_edges[j].0 == ek {
            j += 1;
        }
        if j - i == 1 {
            let u = (ek >> 32) as usize;
            let v = (ek & 0xffff_ffff) as usize;
            bnd.push(if dir != 0 { (u, v) } else { (v, u) });
        }
        i = j;
    }
    if bnd.is_empty() {
        return None;
    }
    bnd.sort_unstable();

    let mut used = vec![false; bnd.len()];
    let mut loops = Vec::new();
    for ei in 0..bnd.len() {
        if used[ei] {
            continue;
        }
        let (start_u, first_v) = bnd[ei];
        used[ei] = true;
        let mut loop_vs = vec![start_u];
        let mut cur = first_v;
        while cur != start_u {
            loop_vs.push(cur);
            if loop_vs.len() > bnd.len() + 1 {
                return None;
            }
            let pos = bnd.partition_point(|&(u, _)| u < cur);
            let mut next_idx = None;
            let mut k = pos;
            while k < bnd.len() && bnd[k].0 == cur {
                if !used[k] {
                    next_idx = Some(k);
                    break;
                }
                k += 1;
            }
            let ni = next_idx?;
            used[ni] = true;
            cur = bnd[ni].1;
        }
        if loop_vs.len() < 3 {
            return None;
        }
        loops.push(loop_vs);
    }
    if used.iter().any(|&u| !u) || loops.is_empty() {
        return None;
    }
    Some(loops)
}

/// Bridge inner CW hole loops into a CCW outer loop by mutual visibility and triangulate.
pub(crate) fn triangulate_planar_loops_with_holes(
    outer: &[(f64, f64)],
    outer_ids: &[usize],
    holes: &[Vec<(f64, f64)>],
    hole_ids: &[Vec<usize>],
) -> Vec<[usize; 3]> {
    if holes.is_empty() {
        return ear_clip_2d(outer, outer_ids);
    }
    let scale = poly_scale_2d(outer);
    let eps_cross = 1e-11 * scale * scale;

    // Sort holes descending by rightmost X vertex
    let mut hole_order: Vec<(usize, usize, f64)> = holes
        .iter()
        .enumerate()
        .map(|(hi, h)| {
            let (best_j, best_x) = h
                .iter()
                .enumerate()
                .max_by(|a, b| {
                    a.1 .0
                        .total_cmp(&b.1 .0)
                        .then_with(|| a.1 .1.total_cmp(&b.1 .1))
                        .then_with(|| a.0.cmp(&b.0))
                })
                .map(|(j, p)| (j, p.0))
                .unwrap();
            (hi, best_j, best_x)
        })
        .collect();
    for i in 1..hole_order.len() {
        let mut j = i;
        while j > 0 {
            let a = hole_order[j];
            let b = hole_order[j - 1];
            let ord = b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0));
            if ord.is_lt() {
                hole_order.swap(j, j - 1);
                j -= 1;
            } else {
                break;
            }
        }
    }

    let mut stitched_pts: Vec<(f64, f64)> = outer.to_vec();
    let mut stitched_ids: Vec<usize> = outer_ids.to_vec();

    for (hi, h_start, _) in hole_order {
        let h_pts = &holes[hi];
        let h_ids = &hole_ids[hi];
        let hp = h_pts[h_start];

        let mut best_oi = 0usize;
        let mut best_score = f64::INFINITY;
        let sn = stitched_pts.len();
        for oi in 0..sn {
            let op = stitched_pts[oi];
            let dx = op.0 - hp.0;
            let dy = op.1 - hp.1;
            let dist2 = dx * dx + dy * dy;
            let mut blocked = false;
            for ei in 0..sn {
                let en = (ei + 1) % sn;
                if ei == oi || en == oi {
                    continue;
                }
                if segs_properly_intersect(hp, op, stitched_pts[ei], stitched_pts[en], eps_cross) {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                let hn = h_pts.len();
                for ei in 0..hn {
                    let en = (ei + 1) % hn;
                    if ei == h_start || en == h_start {
                        continue;
                    }
                    if segs_properly_intersect(hp, op, h_pts[ei], h_pts[en], eps_cross) {
                        blocked = true;
                        break;
                    }
                }
            }
            if !blocked {
                let penalty = if dx < -1e-9 * scale { 10.0 } else { 1.0 };
                let score = dist2 * penalty;
                if score < best_score {
                    best_score = score;
                    best_oi = oi;
                }
            }
        }

        let hn = h_pts.len();
        let mut new_pts = Vec::with_capacity(sn + hn + 2);
        let mut new_ids = Vec::with_capacity(sn + hn + 2);
        for i in 0..=best_oi {
            new_pts.push(stitched_pts[i]);
            new_ids.push(stitched_ids[i]);
        }
        for k in 0..=hn {
            let idx = (h_start + k) % hn;
            new_pts.push(h_pts[idx]);
            new_ids.push(h_ids[idx]);
        }
        for i in best_oi..sn {
            new_pts.push(stitched_pts[i]);
            new_ids.push(stitched_ids[i]);
        }
        stitched_pts = new_pts;
        stitched_ids = new_ids;
    }

    ear_clip_2d(&stitched_pts, &stitched_ids)
}

/// Extrude a 2D polygon with arbitrary inner holes along Z in `[z0, z1]` into a 100% watertight solid!
/// Uses mutual-visibility hole bridging (sorted by rightmost hole vertex) + ear-clipping triangulation.
pub fn make_extrude_2d_with_holes(
    outer_in: &[(f64, f64)],
    holes_in: &[Vec<(f64, f64)>],
    z0: f64,
    z1: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if outer_in.len() < 3 {
        return Err("extrude2d requires at least 3 outer polygon points".into());
    }
    if outer_in.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
        return Err("extrude2d outer polygon contains non-finite coordinates".into());
    }
    if holes_in.len() > 32 {
        return Err("extrude2d exceeds maximum of 32 holes".into());
    }
    if !z0.is_finite() || !z1.is_finite() {
        return Err("extrude2d z0 and z1 must be finite".into());
    }
    let (z_lo, z_hi) = if z0 <= z1 { (z0, z1) } else { (z1, z0) };
    if (z_hi - z_lo).abs() <= 1e-9 {
        return Err("extrude2d height must be non-zero".into());
    }

    let check_loop = |pts: &[(f64, f64)], label: &str| -> Result<(), String> {
        let n = pts.len();
        for i in 0..n {
            let (x0, y0) = pts[i];
            let (x1, y1) = pts[(i + 1) % n];
            if crate::det_math::hypot(x1 - x0, y1 - y0) <= 1e-9 {
                return Err(format!(
                    "extrude2d {label} polygon contains duplicate consecutive or closing points"
                ));
            }
        }
        Ok(())
    };
    check_loop(outer_in, "outer")?;

    let mut outer = outer_in.to_vec();
    if poly_area_2d(&outer) < 0.0 {
        outer.reverse(); // CCW
    }

    let mut holes: Vec<Vec<(f64, f64)>> = Vec::with_capacity(holes_in.len());
    for h in holes_in {
        if h.len() < 3 {
            return Err("each hole polygon must have >= 3 points".into());
        }
        if h.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
            return Err("extrude2d hole polygon contains non-finite coordinates".into());
        }
        check_loop(h, "hole")?;
        let mut hv = h.clone();
        if poly_area_2d(&hv) > 0.0 {
            hv.reverse(); // CW for inner holes
        }
        holes.push(hv);
    }

    validate_extrude2d_contours(&outer, &holes)?;

    // Add all bottom and top vertices directly to PolyMesh
    let mut m = PolyMesh::new();
    let mut bot_loops: Vec<Vec<usize>> = Vec::with_capacity(1 + holes.len());
    let mut top_loops: Vec<Vec<usize>> = Vec::with_capacity(1 + holes.len());

    let mut add_loop = |pts: &[(f64, f64)]| -> (Vec<usize>, Vec<usize>) {
        let mut bl = Vec::with_capacity(pts.len());
        let mut tl = Vec::with_capacity(pts.len());
        for &(x, y) in pts {
            bl.push(m.add_vert(Vec3::new(x, y, z_lo)));
            tl.push(m.add_vert(Vec3::new(x, y, z_hi)));
        }
        (bl, tl)
    };
    let (ob, ot) = add_loop(&outer);
    bot_loops.push(ob);
    top_loops.push(ot);
    for h in &holes {
        let (hb, ht) = add_loop(h);
        bot_loops.push(hb);
        top_loops.push(ht);
    }

    // Build side walls: outer (CCW -> outward) and inner holes (CW -> inward toward hole cavity!)
    for (li, (bl, tl)) in bot_loops.iter().zip(top_loops.iter()).enumerate() {
        let k = bl.len();
        let tag = if li == 0 { "side" } else { "hole" };
        for i in 0..k {
            let ni = (i + 1) % k;
            m.add_face(smallvec![bl[i], bl[ni], tl[ni], tl[i]], op_id, Some(tag));
        }
    }

    // Triangulate top cap (CCW -> +Z) and bottom cap (CW -> -Z)
    let top_tris = triangulate_planar_loops_with_holes(&outer, &top_loops[0], &holes, &top_loops[1..]);
    let bot_tris = triangulate_planar_loops_with_holes(&outer, &bot_loops[0], &holes, &bot_loops[1..]);
    for [a, b, c] in top_tris {
        m.add_face(smallvec![a, b, c], op_id, Some("top"));
    }
    for [a, b, c] in bot_tris {
        m.add_face(smallvec![a, c, b], op_id, Some("bottom"));
    }

    m.ensure_outward_winding();
    Ok(m)
}

/// Advanced 3D rail sweep supporting linear taper (`scale_end`) and progressive twist (`twist_deg`).
pub fn make_sweep_advanced(
    profile_2d: &[(f64, f64)],
    path: &[Vec3],
    scale_end: f64,
    twist_deg: f64,
    closed: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if profile_2d.len() < 3 {
        return Err("sweep requires >= 3 profile points".into());
    }
    if profile_2d.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
        return Err("sweep profile contains non-finite coordinates".into());
    }
    if !scale_end.is_finite() || !twist_deg.is_finite() {
        return Err("sweep scale_end and twist must be finite".into());
    }
    crate::primitives::validate_path_3d(path, closed, "sweep")?;
    let mut prof = profile_2d.to_vec();
    if poly_area_2d(&prof) < 0.0 {
        prof.reverse();
    }
    let n = path.len();
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let t = if closed {
            path[(i + 1) % n] - path[(i + n - 1) % n]
        } else if i == 0 {
            path[1] - path[0]
        } else if i == n - 1 {
            path[n - 1] - path[n - 2]
        } else {
            path[i + 1] - path[i - 1]
        };
        let tn = t.normalized();
        if tn.len_sq() < 1e-12 {
            return Err("sweep path contains duplicate adjacent points".into());
        }
        tangents.push(tn);
    }

    let mut normal = if tangents[0].y.abs() < 0.9 {
        tangents[0].cross(Vec3::Y).normalized()
    } else {
        tangents[0].cross(Vec3::X).normalized()
    };
    let mut binormal = tangents[0].cross(normal).normalized();

    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(n);
    let twist_rad = twist_deg.to_radians();
    let sc_end = scale_end.clamp(0.05, 10.0);

    for i in 0..n {
        if i > 0 {
            let ax = tangents[i - 1].cross(tangents[i]);
            let sa = ax.len();
            if sa > 1e-9 {
                let k = ax / sa;
                let ang = crate::det_math::atan2(sa, tangents[i - 1].dot(tangents[i]).clamp(-1.0, 1.0));
                let (s, cs) = crate::det_math::sin_cos(ang);
                normal = (normal * cs + k.cross(normal) * s + k * (k.dot(normal) * (1.0 - cs))).normalized();
                binormal = tangents[i].cross(normal).normalized();
            }
        }
        let u = (i as f64) / ((n - 1).max(1) as f64);
        let sc = 1.0 + (sc_end - 1.0) * u;
        let (st, ct) = crate::det_math::sin_cos(twist_rad * u);
        let mut ring = Vec::with_capacity(prof.len());
        for &(px, py) in &prof {
            let rx = (px * ct - py * st) * sc;
            let ry = (px * st + py * ct) * sc;
            ring.push(m.add_vert(path[i] + normal * rx + binormal * ry));
        }
        rings.push(ring);
    }

    let seg_count = if closed { n } else { n - 1 };
    let np = prof.len();
    for i in 0..seg_count {
        let ni = (i + 1) % n;
        for j in 0..np {
            let nj = (j + 1) % np;
            m.add_face(smallvec![rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]], op_id, Some("sweep"));
        }
    }
    if !closed {
        let start_cap: SmallVec<[usize; 4]> = rings[0].iter().copied().collect();
        m.add_face(start_cap, op_id, Some("cap_start"));
        let end_cap: SmallVec<[usize; 4]> = rings[n - 1].iter().rev().copied().collect();
        m.add_face(end_cap, op_id, Some("cap_end"));
    }
    m.ensure_outward_winding();
    Ok(m)
}

// ---------------------------------------------------------------------------
// Hard-Surface 3D Bevel / Ridge Extrusion (`Diamond`, `Hex`, `Wedge`, `Chisel`)
// ---------------------------------------------------------------------------

/// Cross-sectional bevel profile mode for 3D profile extrusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BevelExtrudeMode {
    /// Double-sided symmetric converging ridge (spearheads, daggers, diamond blades).
    Diamond,
    /// Double-sided symmetric sloped bevels with flat central plateau (plates, shields, hexagonal blades).
    Hex,
    /// Double-sided V-grind cutting bevel tapering from full-thickness spine to sharp edge along `dir`.
    Wedge,
    /// Single-sided flat-bottom (`z0`) bevel tapering from spine (`z1`) to sharp edge along `dir`.
    Chisel,
}

impl BevelExtrudeMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "diamond" | "ridge" | "double_ridge" => Ok(Self::Diamond),
            "hex" | "hexagonal" | "chamfer" | "plateau" => Ok(Self::Hex),
            "wedge" | "axe" | "crescent" | "blade" => Ok(Self::Wedge),
            "chisel" | "single" | "eave" => Ok(Self::Chisel),
            other => Err(format!(
                "unknown bevel extrude mode '{other}' (supported: diamond, hex, wedge, chisel)"
            )),
        }
    }
}

/// Configuration parameters for `make_bevel_extrude_2d`.
#[derive(Debug, Clone, Copy)]
pub struct BevelExtrudeParams {
    pub z0: f64,
    pub z1: f64,
    pub mode: BevelExtrudeMode,
    /// Bevel slope angle in degrees relative to the XY plane (in `5.0..=80.0`).
    /// For `Hex`/`Wedge`/`Chisel`, defaults to `36.0` when `None`; for `Diamond`, `None`
    /// scales ridge height cleanly to exact `z0..z1`.
    pub angle_deg: Option<f64>,
    /// Outward 2D cutting-edge direction for `Wedge`/`Chisel` mode.
    pub dir: (f64, f64),
    /// Angular half-spread in degrees around `dir` selecting sharp cutting-edge segments (`5.0..=175.0`).
    pub spread_deg: f64,
    /// Optional blunt thickness along sharp edges (`>= 0.0`, default `0.0`).
    pub edge_thickness: f64,
}

impl Default for BevelExtrudeParams {
    fn default() -> Self {
        Self {
            z0: -0.05,
            z1: 0.05,
            mode: BevelExtrudeMode::Diamond,
            angle_deg: Some(36.0),
            dir: (1.0, 0.0),
            spread_deg: 75.0,
            edge_thickness: 0.0,
        }
    }
}

#[inline]
fn canon_v3(v: Vec3) -> Vec3 {
    Vec3::new(
        crate::det_math::canon_f64(v.x),
        crate::det_math::canon_f64(v.y),
        crate::det_math::canon_f64(v.z),
    )
}

#[inline]
fn min_dist_to_segs_2d(q: (f64, f64), segs: &[((f64, f64), (f64, f64))]) -> f64 {
    let mut best_sq = f64::INFINITY;
    for &(a, b) in segs {
        best_sq = best_sq.min(point_seg_dist_sq_2d(q, a, b));
    }
    best_sq.sqrt()
}

#[inline]
fn in_circle_2d(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> f64 {
    let ax = a.0 - d.0;
    let ay = a.1 - d.1;
    let bx = b.0 - d.0;
    let by = b.1 - d.1;
    let cx = c.0 - d.0;
    let cy = c.1 - d.1;
    (ax * ax + ay * ay) * (bx * cy - cx * by)
        - (bx * bx + by * by) * (ax * cy - cx * ay)
        + (cx * cx + cy * cy) * (ax * by - bx * ay)
}

/// Fast exact planar-quad builder for `BevelExtrudeMode::Hex` when a uniform inward miter
/// offset by `w_bev` fits cleanly inside `poly` without crossing or collapsing edges.
fn try_hex_miter_bevel_extrude(
    poly: &[(f64, f64)],
    w_bev: f64,
    z_mid: f64,
    z_lo: f64,
    z_hi: f64,
    h_edge: f64,
    scale: f64,
    op_id: u32,
) -> Option<PolyMesh> {
    if w_bev <= 1e-7 * scale {
        return None;
    }
    let n = poly.len();
    let orig_area = poly_area_2d(poly);
    let mut e_dirs = Vec::with_capacity(n);
    let mut e_norms = Vec::with_capacity(n);
    let mut e_lens = Vec::with_capacity(n);
    for i in 0..n {
        let j = (i + 1) % n;
        let dx = poly[j].0 - poly[i].0;
        let dy = poly[j].1 - poly[i].1;
        let len = crate::det_math::hypot(dx, dy);
        if len <= 1e-9 * scale {
            return None;
        }
        let tx = dx / len;
        let ty = dy / len;
        e_dirs.push((tx, ty));
        e_norms.push((-ty, tx));
        e_lens.push(len);
    }

    let mut inner = Vec::with_capacity(n);
    for i in 0..n {
        let n1 = e_norms[(i + n - 1) % n];
        let n2 = e_norms[i];
        let denom = 1.0 + n1.0 * n2.0 + n1.1 * n2.1;
        if denom <= 1e-3 {
            return None;
        }
        let mx = (n1.0 + n2.0) / denom;
        let my = (n1.1 + n2.1) / denom;
        inner.push((poly[i].0 + mx * w_bev, poly[i].1 + my * w_bev));
    }

    for i in 0..n {
        let j = (i + 1) % n;
        let proj = (inner[j].0 - inner[i].0) * e_dirs[i].0
            + (inner[j].1 - inner[i].1) * e_dirs[i].1;
        if proj <= 1e-6 * e_lens[i].max(w_bev) {
            return None;
        }
    }
    let inner_area = poly_area_2d(&inner);
    if !inner_area.is_finite() || inner_area <= 1e-7 * orig_area {
        return None;
    }
    let eps = (1e-8 * scale).max(1e-12);
    if poly_has_self_intersection_2d(&inner, eps) {
        return None;
    }
    for i in 0..n {
        if !point_in_poly_2d(inner[i], poly) {
            return None;
        }
        let a0 = inner[i];
        let a1 = inner[(i + 1) % n];
        for j in 0..n {
            if segs_intersect_2d(a0, a1, poly[j], poly[(j + 1) % n], eps) {
                return None;
            }
        }
    }
    let min_tri2 = 1e-9 * scale * scale;
    for i in 0..n {
        let j = (i + 1) % n;
        if cross2d(poly[i], poly[j], inner[j]) <= min_tri2
            || cross2d(poly[i], inner[j], inner[i]) <= min_tri2
        {
            return None;
        }
    }

    let mut m = PolyMesh::new();
    let mut outer_bot = Vec::with_capacity(n);
    let mut outer_top = Vec::with_capacity(n);
    let mut inner_bot = Vec::with_capacity(n);
    let mut inner_top = Vec::with_capacity(n);

    let has_rim = h_edge > 1e-9 * scale;
    for (&(ox, oy), &(ix, iy)) in poly.iter().zip(inner.iter()) {
        if has_rim {
            outer_bot.push(m.add_vert(canon_v3(Vec3::new(ox, oy, z_mid - h_edge))));
            outer_top.push(m.add_vert(canon_v3(Vec3::new(ox, oy, z_mid + h_edge))));
        } else {
            let v = m.add_vert(canon_v3(Vec3::new(ox, oy, z_mid)));
            outer_bot.push(v);
            outer_top.push(v);
        }
        inner_bot.push(m.add_vert(canon_v3(Vec3::new(ix, iy, z_lo))));
        inner_top.push(m.add_vert(canon_v3(Vec3::new(ix, iy, z_hi))));
    }

    for i in 0..n {
        let j = (i + 1) % n;
        if has_rim {
            m.add_face(
                smallvec![outer_bot[i], outer_bot[j], outer_top[j], outer_top[i]],
                op_id,
                Some("side"),
            );
        }
        m.add_face(
            smallvec![outer_top[i], outer_top[j], inner_top[j], inner_top[i]],
            op_id,
            Some("bevel"),
        );
        m.add_face(
            smallvec![outer_bot[j], outer_bot[i], inner_bot[i], inner_bot[j]],
            op_id,
            Some("bevel"),
        );
    }

    let top_f: SmallVec<[usize; 4]> = inner_top.iter().copied().collect();
    m.add_face(top_f, op_id, Some("top"));
    let bot_f: SmallVec<[usize; 4]> = inner_bot.iter().rev().copied().collect();
    m.add_face(bot_f, op_id, Some("bottom"));
    m.ensure_outward_winding();
    Some(m)
}

/// Subdivide long polygon boundary edges uniformly while preserving exact corner vertices and symmetry.
fn subdivide_boundary_2d(poly: &[(f64, f64)], step: f64) -> Vec<(f64, f64)> {
    let n = poly.len();
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let len = crate::det_math::hypot(b.0 - a.0, b.1 - a.1);
        let k = ((len / step).ceil() as usize).clamp(1, 24);
        out.push(a);
        for s in 1..k {
            let t = (s as f64) / (k as f64);
            out.push((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
        }
    }
    out
}

/// Apply Lawson interior-diagonal edge flipping to `tris` over 2D vertices `pts`
/// so triangles approach constrained Delaunay quality without crossing boundary edges.
fn lawson_flip_2d(pts: &[(f64, f64)], tris: &mut Vec<[usize; 3]>, scale: f64) {
    let nt = tris.len();
    if nt < 2 {
        return;
    }
    let min_cross = 1e-11 * scale * scale;
    let min_circle = 1e-10 * scale * scale * scale * scale;
    let max_iters = (nt * nt).min(4096);

    let mut he: Vec<(u64, usize)> = Vec::with_capacity(nt * 3);
    for _iter in 0..max_iters {
        he.clear();
        for (ti, t) in tris.iter().enumerate() {
            for &(a, b, opp_slot) in &[(t[0], t[1], 2usize), (t[1], t[2], 0usize), (t[2], t[0], 1usize)] {
                if a < b {
                    he.push((((a as u64) << 32) | (b as u64), (ti * 3 + opp_slot) << 1));
                } else if b < a {
                    he.push((((b as u64) << 32) | (a as u64), ((ti * 3 + opp_slot) << 1) | 1));
                }
            }
        }
        crate::det_math::sort_u64_usize(&mut he);

        let mut flipped = false;
        let mut idx = 0usize;
        while idx < he.len() {
            let ek = he[idx].0;
            let mut last0 = usize::MAX;
            let mut last1 = usize::MAX;
            while idx < he.len() && he[idx].0 == ek {
                let p = he[idx].1;
                if (p & 1) == 0 {
                    last0 = p >> 1;
                } else {
                    last1 = p >> 1;
                }
                idx += 1;
            }
            if last0 != usize::MAX && last1 != usize::MAX {
                let u = (ek >> 32) as usize;
                let v = (ek & 0xffff_ffff) as usize;
                let t0 = last0 / 3;
                let opp0 = tris[t0][last0 % 3];
                let t1 = last1 / 3;
                let opp1 = tris[t1][last1 % 3];
                if cross2d(pts[u], pts[opp1], pts[opp0]) > min_cross
                    && cross2d(pts[v], pts[opp0], pts[opp1]) > min_cross
                    && in_circle_2d(pts[u], pts[v], pts[opp0], pts[opp1]) > min_circle
                {
                    tris[t0] = [u, opp1, opp0];
                    tris[t1] = [v, opp0, opp1];
                    flipped = true;
                    break;
                }
            }
        }
        if !flipped {
            break;
        }
    }
}

/// Locate the optimal interior point along chord `(a, b)` maximizing distance to boundary `all_segs`
/// using symmetric grid sampling + 28-step golden-section refinement.
fn best_diagonal_ridge_point(
    a: (f64, f64),
    b: (f64, f64),
    all_segs: &[((f64, f64), (f64, f64))],
    scale: f64,
) -> (f64, f64) {
    let eval_t = |t: f64| -> f64 {
        let q = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
        min_dist_to_segs_2d(q, all_segs)
    };
    let n_grid = 16usize;
    let mut best_k = 8usize;
    let mut best_d = -1.0f64;
    let eps_tie = 1e-11 * scale;
    for k in 0..=n_grid {
        let t = 0.16 + 0.68 * (k as f64) / (n_grid as f64);
        let d = eval_t(t);
        if d > best_d + eps_tie
            || ((d - best_d).abs() <= eps_tie && k.abs_diff(8) < best_k.abs_diff(8))
        {
            best_d = d;
            best_k = k;
        }
    }
    let lo_k = best_k.saturating_sub(1);
    let hi_k = (best_k + 1).min(n_grid);
    let mut lo = 0.16 + 0.68 * (lo_k as f64) / (n_grid as f64);
    let mut hi = 0.16 + 0.68 * (hi_k as f64) / (n_grid as f64);
    let phi = 0.618_033_988_749_894_9_f64;
    let mut x1 = hi - phi * (hi - lo);
    let mut x2 = lo + phi * (hi - lo);
    let mut f1 = eval_t(x1);
    let mut f2 = eval_t(x2);
    for _ in 0..28 {
        if f1 < f2 - eps_tie {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + phi * (hi - lo);
            f2 = eval_t(x2);
        } else if f2 < f1 - eps_tie {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - phi * (hi - lo);
            f1 = eval_t(x1);
        } else {
            break;
        }
    }
    let t_star = 0.5 * (lo + hi);
    (a.0 + (b.0 - a.0) * t_star, a.1 + (b.1 - a.1) * t_star)
}

/// Conforming chordal-axis subdivision ensuring EVERY triangle has at least one vertex strictly
/// inside the polygon (`d_all > 0`), eliminating boundary ear flaps and tracing smooth central ridges.
fn subdivide_chordal_axis(
    pts: &mut Vec<(f64, f64)>,
    tris: &mut Vec<[usize; 3]>,
    all_segs: &[((f64, f64), (f64, f64))],
    scale: f64,
) {
    let mut edge_counts = crate::det_math::EdgeUsizeMap::new();
    for t in tris.iter() {
        for &(u, v) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            edge_counts.inc(edge_key(u, v));
        }
    }
    let mut diag_mid = crate::det_math::EdgeUsizeMap::new();
    let diag_keys: Vec<(usize, usize)> = edge_counts
        .sorted_entries()
        .into_iter()
        .filter_map(|(k, cnt)| (cnt == 2).then_some(k))
        .collect();
    for ek in diag_keys {
        let q = best_diagonal_ridge_point(pts[ek.0], pts[ek.1], all_segs, scale);
        let id = pts.len();
        pts.push(q);
        diag_mid.insert(ek, id);
    }

    let old_tris = std::mem::take(tris);
    tris.reserve(old_tris.len() * 3);
    for t in old_tris {
        let m = [
            diag_mid.get(edge_key(t[0], t[1])),
            diag_mid.get(edge_key(t[1], t[2])),
            diag_mid.get(edge_key(t[2], t[0])),
        ];
        let cnt = m.iter().filter(|x| x.is_some()).count();
        match cnt {
            0 => {
                // Single-triangle polygon: insert 2D incenter strictly inside
                let (p0, p1, p2) = (pts[t[0]], pts[t[1]], pts[t[2]]);
                let l0 = crate::det_math::hypot(p2.0 - p1.0, p2.1 - p1.1);
                let l1 = crate::det_math::hypot(p0.0 - p2.0, p0.1 - p2.1);
                let l2 = crate::det_math::hypot(p1.0 - p0.0, p1.1 - p0.1);
                let perim = (l0 + l1 + l2).max(1e-12);
                let c = (
                    (p0.0 * l0 + p1.0 * l1 + p2.0 * l2) / perim,
                    (p0.1 * l0 + p1.1 * l1 + p2.1 * l2) / perim,
                );
                let cid = pts.len();
                pts.push(c);
                tris.push([t[0], t[1], cid]);
                tris.push([t[1], t[2], cid]);
                tris.push([t[2], t[0], cid]);
            }
            1 => {
                let rot = m.iter().position(|x| x.is_some()).unwrap();
                let a = t[rot];
                let b = t[(rot + 1) % 3];
                let c = t[(rot + 2) % 3];
                let mab = m[rot].unwrap();
                tris.push([a, mab, c]);
                tris.push([mab, b, c]);
            }
            2 => {
                let bnd_e = m.iter().position(|x| x.is_none()).unwrap();
                let a = t[bnd_e];
                let b = t[(bnd_e + 1) % 3];
                let c = t[(bnd_e + 2) % 3];
                let mbc = m[(bnd_e + 1) % 3].unwrap();
                let mca = m[(bnd_e + 2) % 3].unwrap();
                tris.push([mca, mbc, c]);
                let d_a_mbc = crate::det_math::hypot(pts[a].0 - pts[mbc].0, pts[a].1 - pts[mbc].1);
                let d_b_mca = crate::det_math::hypot(pts[b].0 - pts[mca].0, pts[b].1 - pts[mca].1);
                if d_a_mbc <= d_b_mca {
                    tris.push([a, b, mbc]);
                    tris.push([a, mbc, mca]);
                } else {
                    tris.push([a, b, mca]);
                    tris.push([b, mbc, mca]);
                }
            }
            _ => {
                let m01 = m[0].unwrap();
                let m12 = m[1].unwrap();
                let m20 = m[2].unwrap();
                let (pa, pb, pc) = (pts[t[0]], pts[t[1]], pts[t[2]]);
                let mut c = (
                    (pts[m01].0 + pts[m12].0 + pts[m20].0) / 3.0,
                    (pts[m01].1 + pts[m12].1 + pts[m20].1) / 3.0,
                );
                let mut best_d = min_dist_to_segs_2d(c, all_segs);
                let mut best_bias = 1usize;
                let eps_d = 1e-11 * scale;
                for i in 1usize..=10 {
                    for j in 1usize..=(11 - i) {
                        let k = 12 - i - j;
                        let q = (
                            (pa.0 * (i as f64) + pb.0 * (j as f64) + pc.0 * (k as f64)) / 12.0,
                            (pa.1 * (i as f64) + pb.1 * (j as f64) + pc.1 * (k as f64)) / 12.0,
                        );
                        let dq = min_dist_to_segs_2d(q, all_segs);
                        let bias = i.abs_diff(4) + j.abs_diff(4) + k.abs_diff(4);
                        if dq > best_d + eps_d || ((dq - best_d).abs() <= eps_d && bias < best_bias) {
                            best_d = dq;
                            best_bias = bias;
                            c = q;
                        }
                    }
                }
                let cid = pts.len();
                pts.push(c);
                tris.push([t[0], m01, cid]);
                tris.push([m01, t[1], cid]);
                tris.push([t[1], m12, cid]);
                tris.push([m12, t[2], cid]);
                tris.push([t[2], m20, cid]);
                tris.push([m20, t[0], cid]);
            }
        }
    }
}

/// Split 2D triangles cleanly along the exact isoline `d_sharp(q) == w_bev` so bevel shoulders
/// transition crisply onto flat central plateaus or spines without slivery self-intersections.
fn split_triangles_at_bevel_isoline(
    pts: &mut Vec<(f64, f64)>,
    dists: &mut Vec<f64>,
    tris: &mut Vec<[usize; 3]>,
    boundary: &mut Vec<usize>,
    sharp_segs: &[((f64, f64), (f64, f64))],
    w_bev: f64,
    eps_w: f64,
) {
    let side_of = |d: f64| -> i8 {
        if d < w_bev - eps_w {
            -1
        } else if d > w_bev + eps_w {
            1
        } else {
            0
        }
    };
    let mut sides: Vec<i8> = dists.iter().map(|&d| side_of(d)).collect();
    let mut split_edge = crate::det_math::EdgeUsizeMap::new();

    let mut get_split = |u: usize,
                         v: usize,
                         pts: &mut Vec<(f64, f64)>,
                         dists: &mut Vec<f64>,
                         sides: &mut Vec<i8>|
     -> usize {
        let ek = edge_key(u, v);
        if let Some(id) = split_edge.get(ek) {
            return id;
        }
        let pa = pts[ek.0];
        let pb = pts[ek.1];
        let da = dists[ek.0];
        let db = dists[ek.1];
        let mut lo = 0.0f64;
        let mut hi = 1.0f64;
        let asc = db >= da;
        for _ in 0..14 {
            let mid = 0.5 * (lo + hi);
            let q = (pa.0 + (pb.0 - pa.0) * mid, pa.1 + (pb.1 - pa.1) * mid);
            let dm = min_dist_to_segs_2d(q, sharp_segs);
            if (dm < w_bev) == asc {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let t = (0.5 * (lo + hi)).clamp(0.01, 0.99);
        let q = (pa.0 + (pb.0 - pa.0) * t, pa.1 + (pb.1 - pa.1) * t);
        let id = pts.len();
        pts.push(q);
        dists.push(w_bev);
        sides.push(0);
        split_edge.insert(ek, id);
        id
    };

    let old_tris = std::mem::take(tris);
    tris.reserve(old_tris.len() + 32);
    for t in old_tris {
        let sa = sides[t[0]];
        let sb = sides[t[1]];
        let sc = sides[t[2]];
        let cross_ab = sa * sb < 0;
        let cross_bc = sb * sc < 0;
        let cross_ca = sc * sa < 0;
        let n_cross = usize::from(cross_ab) + usize::from(cross_bc) + usize::from(cross_ca);
        match n_cross {
            0 => tris.push(t),
            1 => {
                let rot = if cross_ab { 0 } else if cross_bc { 1 } else { 2 };
                let a = t[rot];
                let b = t[(rot + 1) % 3];
                let c = t[(rot + 2) % 3];
                let mab = get_split(a, b, pts, dists, &mut sides);
                tris.push([a, mab, c]);
                tris.push([mab, b, c]);
            }
            _ => {
                // Two edges cross: rotate so vertex `a` is the lone vertex on its side
                let rot = if !cross_bc {
                    0
                } else if !cross_ca {
                    1
                } else {
                    2
                };
                let a = t[rot];
                let b = t[(rot + 1) % 3];
                let c = t[(rot + 2) % 3];
                let mab = get_split(a, b, pts, dists, &mut sides);
                let mac = get_split(a, c, pts, dists, &mut sides);
                tris.push([a, mab, mac]);
                let d_b_mac = crate::det_math::hypot(pts[b].0 - pts[mac].0, pts[b].1 - pts[mac].1);
                let d_c_mab = crate::det_math::hypot(pts[c].0 - pts[mab].0, pts[c].1 - pts[mab].1);
                if d_b_mac <= d_c_mab {
                    tris.push([mab, b, mac]);
                    tris.push([b, c, mac]);
                } else {
                    tris.push([mab, b, c]);
                    tris.push([mab, c, mac]);
                }
            }
        }
    }

    if !split_edge.is_empty() {
        let mut new_bnd = Vec::with_capacity(boundary.len() + split_edge.len());
        let m = boundary.len();
        for i in 0..m {
            let u = boundary[i];
            let v = boundary[(i + 1) % m];
            new_bnd.push(u);
            if let Some(mid_vi) = split_edge.get(edge_key(u, v)) {
                new_bnd.push(mid_vi);
            }
        }
        *boundary = new_bnd;
    }
}

/// Generate a strictly manifold 3D beveled solid (`Diamond`, `Hex`, `Wedge`, or `Chisel`)
/// from a simple closed 2D polygon `pts_2d`, with zero self-intersections on curved or concave outlines.
pub fn make_bevel_extrude_2d(
    pts_2d: &[(f64, f64)],
    params: &BevelExtrudeParams,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if pts_2d.len() < 3 {
        return Err("bevel_extrude requires at least 3 2D points".into());
    }
    if pts_2d.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
        return Err("bevel_extrude polygon contains non-finite coordinates".into());
    }
    if !params.z0.is_finite() || !params.z1.is_finite() || (params.z1 - params.z0).abs() <= 1e-9 {
        return Err(format!(
            "bevel_extrude requires |z1 - z0| > 0 (got z0={}, z1={})",
            params.z0, params.z1
        ));
    }
    if let Some(ang) = params.angle_deg {
        if !ang.is_finite() || !(5.0..=80.0).contains(&ang) {
            return Err(format!(
                "bevel_extrude angle must be in 5..=80 degrees (got {ang})"
            ));
        }
    }
    if !params.spread_deg.is_finite() || !(5.0..=175.0).contains(&params.spread_deg) {
        return Err(format!(
            "bevel_extrude spread must be in 5..=175 degrees (got {})",
            params.spread_deg
        ));
    }
    let (z_lo, z_hi) = if params.z0 <= params.z1 {
        (params.z0, params.z1)
    } else {
        (params.z1, params.z0)
    };
    let thickness = z_hi - z_lo;
    let z_mid = 0.5 * (z_lo + z_hi);
    let half_t = 0.5 * thickness;
    if !params.edge_thickness.is_finite()
        || params.edge_thickness < 0.0
        || params.edge_thickness >= 0.9 * thickness
    {
        return Err(format!(
            "bevel_extrude edge_thickness must be in [0, 0.9*h) (got {})",
            params.edge_thickness
        ));
    }
    let h_edge = 0.5 * params.edge_thickness;

    let n_in = pts_2d.len();
    let mut area2 = 0.0;
    for i in 0..n_in {
        let (x0, y0) = pts_2d[i];
        let (x1, y1) = pts_2d[(i + 1) % n_in];
        if crate::det_math::hypot(x1 - x0, y1 - y0) <= 1e-9 {
            return Err("bevel_extrude polygon contains duplicate consecutive or closing points".into());
        }
        area2 += x0 * y1 - x1 * y0;
    }
    if !area2.is_finite() || area2.abs() <= 1e-12 {
        return Err("bevel_extrude requires a non-degenerate 2D polygon with positive area".into());
    }
    let orig_poly: Vec<(f64, f64)> = if area2 < 0.0 {
        pts_2d.iter().rev().copied().collect()
    } else {
        pts_2d.to_vec()
    };
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(x, y) in &orig_poly {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let span_x = (max_x - min_x).max(1e-9);
    let span_y = (max_y - min_y).max(1e-9);
    let scale = span_x.max(span_y);
    let eps = (1e-8 * scale).max(1e-12);
    if poly_has_self_intersection_2d(&orig_poly, eps) {
        return Err("bevel_extrude polygon is self-intersecting".into());
    }

    // Fast exact planar-quad path for uniform Hex / chamfered plates
    if params.mode == BevelExtrudeMode::Hex {
        let ang = params.angle_deg.unwrap_or(36.0);
        let tan_a = crate::det_math::tan(crate::det_math::to_radians(ang));
        let w_bev = (half_t - h_edge) / tan_a.max(1e-9);
        if let Some(hex_mesh) = try_hex_miter_bevel_extrude(
            &orig_poly,
            w_bev,
            z_mid,
            z_lo,
            z_hi,
            h_edge,
            scale,
            op_id,
        ) {
            return Ok(hex_mesh);
        }
    }

    // Subdivide boundary edges cleanly while preserving original corners & symmetry
    let mut perim = 0.0f64;
    for i in 0..orig_poly.len() {
        let a = orig_poly[i];
        let b = orig_poly[(i + 1) % orig_poly.len()];
        perim += crate::det_math::hypot(b.0 - a.0, b.1 - a.1);
    }
    let step = (perim / 36.0)
        .min(span_x.min(span_y) * 0.35)
        .max(perim / 96.0);
    let mut pts = subdivide_boundary_2d(&orig_poly, step);
    let nb = pts.len();
    let mut boundary: Vec<usize> = (0..nb).collect();
    let base_ids: Vec<usize> = (0..nb).collect();

    let mut all_segs: Vec<((f64, f64), (f64, f64))> = Vec::with_capacity(nb);
    for i in 0..nb {
        all_segs.push((pts[i], pts[(i + 1) % nb]));
    }

    // Classify sharp bevel-origin boundary edges
    let sharp_segs: Vec<((f64, f64), (f64, f64))> = match params.mode {
        BevelExtrudeMode::Diamond | BevelExtrudeMode::Hex => all_segs.clone(),
        BevelExtrudeMode::Wedge | BevelExtrudeMode::Chisel => {
            let dl = crate::det_math::hypot(params.dir.0, params.dir.1);
            if !dl.is_finite() || dl <= 1e-12 {
                return Err("bevel_extrude wedge/chisel requires non-zero dir=(dx, dy)".into());
            }
            let dir_u = (params.dir.0 / dl, params.dir.1 / dl);
            let cos_sp = crate::det_math::cos(crate::det_math::to_radians(params.spread_deg));
            let mut sel = Vec::new();
            let mut fallback = Vec::new();
            for &(a, b) in &all_segs {
                let ex = b.0 - a.0;
                let ey = b.1 - a.1;
                let el = crate::det_math::hypot(ex, ey).max(1e-12);
                // Outward 2D normal for CCW loop: (ey, -ex) / el
                let nx = ey / el;
                let ny = -ex / el;
                let dot = nx * dir_u.0 + ny * dir_u.1;
                if dot >= cos_sp - 1e-9 {
                    sel.push((a, b));
                } else if dot > 1e-6 {
                    fallback.push((a, b));
                }
            }
            if !sel.is_empty() {
                sel
            } else if !fallback.is_empty() {
                fallback
            } else {
                return Err("bevel_extrude wedge/chisel dir matched 0 cutting edges".into());
            }
        }
    };

    // Triangulate refined 2D polygon -> Lawson Delaunay optimization -> Chordal-Axis medial subdivision
    let mut tris = ear_clip_2d(&pts, &base_ids);
    if tris.is_empty() {
        return Err("bevel_extrude failed to triangulate 2D profile".into());
    }
    lawson_flip_2d(&pts, &mut tris, scale);
    subdivide_chordal_axis(&mut pts, &mut tris, &all_segs, scale);

    // Evaluate distance field to sharp edges
    let mut dists: Vec<f64> = pts
        .iter()
        .map(|&q| min_dist_to_segs_2d(q, &sharp_segs))
        .collect();
    let d_max = dists.iter().copied().fold(0.0f64, f64::max).max(1e-9);

    let (tan_theta, w_bev) = match params.mode {
        BevelExtrudeMode::Diamond => {
            let tan_a = match params.angle_deg {
                Some(ang) => crate::det_math::tan(crate::det_math::to_radians(ang)),
                None => (half_t - h_edge) / d_max,
            };
            (tan_a, f64::INFINITY)
        }
        BevelExtrudeMode::Hex | BevelExtrudeMode::Wedge => {
            let ang = params.angle_deg.unwrap_or(36.0);
            let tan_a = crate::det_math::tan(crate::det_math::to_radians(ang));
            let wb = ((half_t - h_edge) / tan_a.max(1e-9)).max(1e-9 * scale);
            (tan_a, wb)
        }
        BevelExtrudeMode::Chisel => {
            let ang = params.angle_deg.unwrap_or(36.0);
            let tan_a = crate::det_math::tan(crate::det_math::to_radians(ang));
            let wb = ((thickness - params.edge_thickness) / tan_a.max(1e-9)).max(1e-9 * scale);
            (tan_a, wb)
        }
    };

    let eps_w = 1e-6 * scale;
    if w_bev.is_finite() {
        split_triangles_at_bevel_isoline(
            &mut pts,
            &mut dists,
            &mut tris,
            &mut boundary,
            &sharp_segs,
            w_bev,
            eps_w,
        );
    }

    // Lift 2D vertices into 3D manifold top/bottom vertices (sharing a single vertex on sharp edges)
    let mut m = PolyMesh::new();
    let nv2 = pts.len();
    let mut top_ids = vec![0usize; nv2];
    let mut bot_ids = vec![0usize; nv2];
    let share_tol = 1e-9 * scale.max(thickness);

    for i in 0..nv2 {
        let (x, y) = pts[i];
        let d = dists[i];
        let (zb, zt) = match params.mode {
            BevelExtrudeMode::Diamond => {
                let h = h_edge + d * tan_theta;
                (z_mid - h, z_mid + h)
            }
            BevelExtrudeMode::Hex | BevelExtrudeMode::Wedge => {
                let h = if d >= w_bev - eps_w {
                    half_t
                } else {
                    half_t.min(h_edge + d * tan_theta)
                };
                (z_mid - h, z_mid + h)
            }
            BevelExtrudeMode::Chisel => {
                let h = if d >= w_bev - eps_w {
                    thickness
                } else {
                    thickness.min(params.edge_thickness + d * tan_theta)
                };
                (z_lo, z_lo + h)
            }
        };
        if (zt - zb).abs() <= share_tol {
            let v = m.add_vert(canon_v3(Vec3::new(x, y, 0.5 * (zb + zt))));
            top_ids[i] = v;
            bot_ids[i] = v;
        } else {
            bot_ids[i] = m.add_vert(canon_v3(Vec3::new(x, y, zb)));
            top_ids[i] = m.add_vert(canon_v3(Vec3::new(x, y, zt)));
        }
    }

    for [a, b, c] in &tris {
        let (ta, tb, tc) = (top_ids[*a], top_ids[*b], top_ids[*c]);
        if ta != tb && tb != tc && tc != ta {
            let fi = m.add_face(smallvec![ta, tb, tc], op_id, None);
            let nz = m.face_normal(fi).z;
            m.faces[fi].add_tag(if nz > 0.999 { "top" } else { "bevel" });
        }
        let (ba, bb, bc) = (bot_ids[*a], bot_ids[*b], bot_ids[*c]);
        if ba != bb && bb != bc && bc != ba {
            let fi = m.add_face(smallvec![ba, bc, bb], op_id, None);
            let nz = m.face_normal(fi).z;
            m.faces[fi].add_tag(if nz < -0.999 { "bottom" } else { "bevel" });
        }
    }

    // Stitch boundary loop into watertight side walls where top != bottom
    let mb = boundary.len();
    for i in 0..mb {
        let k = boundary[i];
        let j = boundary[(i + 1) % mb];
        let tk = top_ids[k];
        let bk = bot_ids[k];
        let tj = top_ids[j];
        let bj = bot_ids[j];
        match (tk != bk, tj != bj) {
            (false, false) => {}
            (true, true) => {
                m.add_face(smallvec![bk, bj, tj, tk], op_id, Some("side"));
            }
            (false, true) => {
                m.add_face(smallvec![tk, bj, tj], op_id, Some("side"));
            }
            (true, false) => {
                m.add_face(smallvec![bk, tj, tk], op_id, Some("side"));
            }
        }
    }

    m.ensure_outward_winding();
    Ok(m)
}

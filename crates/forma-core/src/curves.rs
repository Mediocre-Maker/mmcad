//! Tier 1 Curves & 2D Sketch Extrusion with Holes:
//! - Bezier & clamped uniform B-Spline / NURBS 3D curve evaluators (Cox-de Boor)
//! - 2D polygon extrusion with arbitrary inner holes (mutual-visibility bridge + ear-clipping)
//! - Variable-scale & twist 3D rail sweep (`make_sweep_advanced`)

use crate::math::Vec3;
use crate::mesh::PolyMesh;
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

pub(crate) fn validate_outer_and_holes_2d(outer: &[(f64, f64)], holes: &[Vec<(f64, f64)>]) -> bool {
    if outer.len() < 3 || outer.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
        return false;
    }
    let scale = poly_scale_2d(outer);
    let eps = (1e-8 * scale).max(1e-12);
    let min_area = 1e-10 * scale * scale;
    let outer_area = poly_area_2d(outer);
    if !outer_area.is_finite() || outer_area <= min_area || poly_has_self_intersection_2d(outer, eps) {
        return false;
    }
    for (hi, h) in holes.iter().enumerate() {
        if h.len() < 3 || h.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
            return false;
        }
        let ha = poly_area_2d(h);
        if !ha.is_finite() || ha >= -min_area || poly_has_self_intersection_2d(h, eps) {
            return false;
        }
        if !h.iter().all(|&p| point_in_poly_2d(p, outer)) {
            return false;
        }
        for i in 0..h.len() {
            let ha0 = h[i];
            let ha1 = h[(i + 1) % h.len()];
            for j in 0..outer.len() {
                if segs_intersect_2d(ha0, ha1, outer[j], outer[(j + 1) % outer.len()], eps) {
                    return false;
                }
            }
        }
        for hj in (hi + 1)..holes.len() {
            let h2 = &holes[hj];
            if point_in_poly_2d(h[0], h2) || point_in_poly_2d(h2[0], h) {
                return false;
            }
            for i in 0..h.len() {
                let ha0 = h[i];
                let ha1 = h[(i + 1) % h.len()];
                for j in 0..h2.len() {
                    if segs_intersect_2d(ha0, ha1, h2[j], h2[(j + 1) % h2.len()], eps) {
                        return false;
                    }
                }
            }
        }
    }
    true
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
    let mut half_edges: Vec<(u32, u32, i8)> = Vec::with_capacity(face_indices.len() * 4);
    for &fi in face_indices {
        let fv = &mesh.faces[fi].verts;
        let k = fv.len();
        for i in 0..k {
            let a = fv[i];
            let b = fv[(i + 1) % k];
            if a != b {
                if a < b {
                    half_edges.push((a as u32, b as u32, 1));
                } else {
                    half_edges.push((b as u32, a as u32, -1));
                }
            }
        }
    }
    half_edges.sort_unstable();

    let mut bnd: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < half_edges.len() {
        let (u, v, dir) = half_edges[i];
        let mut j = i + 1;
        while j < half_edges.len() && half_edges[j].0 == u && half_edges[j].1 == v {
            j += 1;
        }
        if j - i == 1 {
            bnd.push(if dir > 0 { (u as usize, v as usize) } else { (v as usize, u as usize) });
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
    hole_order.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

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

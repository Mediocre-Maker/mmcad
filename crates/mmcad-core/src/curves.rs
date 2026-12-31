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
    if n < 3 {
        return 0.0;
    }
    let (x0_ref, y0_ref) = pts[0];
    let mut a = 0.0;
    for i in 0..n {
        let (x0, y0) = (pts[i].0 - x0_ref, pts[i].1 - y0_ref);
        let (x1, y1) = (pts[(i + 1) % n].0 - x0_ref, pts[(i + 1) % n].1 - y0_ref);
        a += x0 * y1 - x1 * y0;
    }
    0.5 * a
}

/// Remove consecutive near-coincident duplicate points and zero-width fold-back spikes/segments.
pub fn clean_contour_2d(pts: &[(f64, f64)], closed: bool) -> Result<Vec<(f64, f64)>, String> {
    if pts.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
        return Err("2D contour contains non-finite coordinates".into());
    }
    let min_pts = if closed { 3 } else { 2 };
    if pts.len() < min_pts {
        return Err(format!("2D contour requires at least {min_pts} points"));
    }
    let scale = poly_scale_2d(pts);
    let tol = (1e-7 * scale).max(1e-9);
    let dist = |a: (f64, f64), b: (f64, f64)| crate::det_math::hypot(b.0 - a.0, b.1 - a.1);

    let mut out: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for &p in pts {
        if let Some(&last) = out.last() {
            if dist(last, p) <= tol {
                continue;
            }
        }
        // Collapse zero-width backtrack spike A -> B -> A into A
        if out.len() >= 2 && dist(out[out.len() - 2], p) <= tol {
            out.pop();
            continue;
        }
        out.push(p);
    }
    if closed {
        while out.len() >= 2 && dist(*out.last().unwrap(), out[0]) <= tol {
            out.pop();
        }
        // Collapse wrap-around backtrack spikes across the closing seam
        let mut changed = true;
        while changed && out.len() >= 3 {
            changed = false;
            if dist(*out.last().unwrap(), out[1]) <= tol {
                out.remove(0);
                changed = true;
            } else if dist(out[out.len() - 2], out[0]) <= tol {
                out.pop();
                changed = true;
            }
        }
    }
    if out.len() < min_pts {
        return Err(format!(
            "2D contour requires at least {min_pts} distinct points after duplicate cleanup (got {})",
            out.len()
        ));
    }
    Ok(out)
}

/// Apply per-corner circular 2D fillets to a closed polygon or open polyline with
/// proportional adjacent-edge clamping so overlapping radii never invert segments.
pub fn fillet_contour_2d(
    pts_in: &[(f64, f64, f64)],
    closed: bool,
    arc_segs: usize,
) -> Result<Vec<(f64, f64)>, String> {
    if pts_in
        .iter()
        .any(|&(x, y, r)| !x.is_finite() || !y.is_finite() || !r.is_finite() || r < 0.0)
    {
        return Err("fillet2d requires finite (x, y, r) points with r >= 0".into());
    }
    let min_pts = if closed { 3 } else { 2 };
    if pts_in.len() < min_pts {
        return Err(format!("fillet2d requires at least {min_pts} points"));
    }
    let mut xy_raw: Vec<(f64, f64)> = Vec::with_capacity(pts_in.len());
    for &(x, y, _) in pts_in {
        xy_raw.push((x, y));
    }
    let scale = poly_scale_2d(&xy_raw);
    let tol = (1e-7 * scale).max(1e-9);
    let dist = |a: (f64, f64), b: (f64, f64)| crate::det_math::hypot(b.0 - a.0, b.1 - a.1);

    let mut pts: Vec<(f64, f64, f64)> = Vec::with_capacity(pts_in.len());
    for &(x, y, r) in pts_in {
        if let Some(last) = pts.last_mut() {
            if dist((last.0, last.1), (x, y)) <= tol {
                last.2 = last.2.max(r);
                continue;
            }
        }
        if pts.len() >= 2 && dist((pts[pts.len() - 2].0, pts[pts.len() - 2].1), (x, y)) <= tol {
            let r_prev = pts.pop().unwrap().2;
            pts.last_mut().unwrap().2 = pts.last().unwrap().2.max(r.max(r_prev));
            continue;
        }
        pts.push((x, y, r));
    }
    if closed {
        while pts.len() >= 2 && dist((pts.last().unwrap().0, pts.last().unwrap().1), (pts[0].0, pts[0].1)) <= tol {
            let r_tail = pts.pop().unwrap().2;
            pts[0].2 = pts[0].2.max(r_tail);
        }
    }
    let n = pts.len();
    if n < min_pts {
        return Err(format!("fillet2d requires at least {min_pts} distinct points after cleanup"));
    }
    if !closed && n == 2 {
        return Ok(vec![(pts[0].0, pts[0].1), (pts[1].0, pts[1].1)]);
    }

    let n_edges = if closed { n } else { n - 1 };
    let mut edge_len = vec![0.0f64; n_edges];
    for e in 0..n_edges {
        let a = pts[e];
        let b = pts[(e + 1) % n];
        edge_len[e] = dist((a.0, a.1), (b.0, b.1));
    }

    let mut trim = vec![0.0f64; n];
    let mut rad = vec![0.0f64; n];
    let mut u_prev_v = vec![(0.0f64, 0.0f64); n];
    let mut u_next_v = vec![(0.0f64, 0.0f64); n];
    let mut has_arc = vec![false; n];
    let pi = std::f64::consts::PI;

    for i in 0..n {
        if !closed && (i == 0 || i + 1 == n) {
            continue;
        }
        let r = pts[i].2;
        if r <= 1e-12 {
            continue;
        }
        let prev = pts[(i + n - 1) % n];
        let curr = pts[i];
        let next = pts[(i + 1) % n];
        let lp = dist((curr.0, curr.1), (prev.0, prev.1));
        let ln = dist((curr.0, curr.1), (next.0, next.1));
        if lp <= tol || ln <= tol {
            continue;
        }
        let up = ((prev.0 - curr.0) / lp, (prev.1 - curr.1) / lp);
        let un = ((next.0 - curr.0) / ln, (next.1 - curr.1) / ln);
        let theta = crate::det_math::acos((up.0 * un.0 + up.1 * un.1).clamp(-1.0, 1.0));
        if theta <= 1e-5 || (pi - theta) <= 1e-5 {
            continue;
        }
        let tan_half = crate::det_math::tan(0.5 * theta);
        if tan_half <= 1e-12 {
            continue;
        }
        trim[i] = r / tan_half;
        rad[i] = r;
        u_prev_v[i] = up;
        u_next_v[i] = un;
        has_arc[i] = true;
    }

    // Proportional adjacent-edge clamping: each edge scales competing trims so t_a + t_b <= L_e.
    let mut edge_scale = vec![1.0f64; n_edges];
    for e in 0..n_edges {
        let a = e;
        let b = (e + 1) % n;
        let sum_t = trim[a] + trim[b];
        if sum_t > edge_len[e] && sum_t > 1e-15 {
            edge_scale[e] = edge_len[e] / sum_t;
        }
    }

    let segs = arc_segs.clamp(1, 128);
    let dedup_tol = (1e-8 * scale).max(1e-10);
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(n * (segs + 1));
    let push_pt = |out: &mut Vec<(f64, f64)>, p: (f64, f64)| {
        if let Some(&last) = out.last() {
            if dist(last, p) <= dedup_tol {
                return;
            }
        }
        out.push(p);
    };

    for i in 0..n {
        if !has_arc[i] {
            push_pt(&mut out, (pts[i].0, pts[i].1));
            continue;
        }
        let e_in = if i == 0 { n - 1 } else { i - 1 };
        let e_out = i;
        let alpha = 1.0f64.min(edge_scale[e_in]).min(edge_scale[e_out]);
        let ti = trim[i] * alpha;
        let ri = rad[i] * alpha;
        if ti <= dedup_tol || ri <= dedup_tol {
            push_pt(&mut out, (pts[i].0, pts[i].1));
            continue;
        }
        let up = u_prev_v[i];
        let un = u_next_v[i];
        let p = (pts[i].0, pts[i].1);
        let t1 = (p.0 + up.0 * ti, p.1 + up.1 * ti);
        let t2 = (p.0 + un.0 * ti, p.1 + un.1 * ti);
        let bis = (up.0 + un.0, up.1 + un.1);
        let bl = crate::det_math::hypot(bis.0, bis.1);
        if bl <= 1e-12 {
            push_pt(&mut out, p);
            continue;
        }
        let c_dist = crate::det_math::hypot(ri, ti);
        let cx = p.0 + (bis.0 / bl) * c_dist;
        let cy = p.1 + (bis.1 / bl) * c_dist;
        let a0 = crate::det_math::atan2(t1.1 - cy, t1.0 - cx);
        let a1 = crate::det_math::atan2(t2.1 - cy, t2.0 - cx);
        let mut da = a1 - a0;
        while da > pi {
            da -= 2.0 * pi;
        }
        while da < -pi {
            da += 2.0 * pi;
        }
        push_pt(&mut out, t1);
        for s in 1..segs {
            let ang = a0 + da * (s as f64) / (segs as f64);
            let (sa, ca) = crate::det_math::sin_cos(ang);
            push_pt(&mut out, (cx + ri * ca, cy + ri * sa));
        }
        push_pt(&mut out, t2);
    }

    if closed {
        while out.len() >= 2 && dist(*out.last().unwrap(), out[0]) <= dedup_tol {
            out.pop();
        }
    }
    Ok(out)
}

/// Extrusion sketch plane selector (`"xy"`, `"xz"`, `"yz"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SketchPlane {
    #[default]
    Xy,
    Xz,
    Yz,
}

impl SketchPlane {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "xy" | "z" => Ok(Self::Xy),
            "xz" | "y" => Ok(Self::Xz),
            "yz" | "x" => Ok(Self::Yz),
            other => Err(format!("unknown extrude2d plane '{other}' (use 'xy', 'xz', or 'yz')")),
        }
    }

    #[inline]
    pub fn map_3d(self, u: f64, v: f64, w: f64) -> Vec3 {
        match self {
            Self::Xy => Vec3::new(u, v, w),
            Self::Xz => Vec3::new(u, w, v),
            Self::Yz => Vec3::new(w, u, v),
        }
    }

    #[inline]
    pub fn cap_tags(self) -> (&'static str, &'static str) {
        match self {
            Self::Xy => ("bottom", "top"),
            Self::Xz => ("front", "back"),
            Self::Yz => ("left", "right"),
        }
    }
}

/// Remap an XY-authored extruded mesh onto `plane` (`xz` or `yz`) with outward winding and semantic tags.
pub fn remap_mesh_plane(mesh: &mut PolyMesh, plane: SketchPlane) {
    if plane == SketchPlane::Xy {
        return;
    }
    for v in &mut mesh.verts {
        *v = plane.map_3d(v.x, v.y, v.z);
    }
    if plane == SketchPlane::Xz {
        mesh.flip_winding();
    }
    let (lo_tag, hi_tag) = plane.cap_tags();
    for fi in 0..mesh.faces.len() {
        let mut new_tags = SmallVec::<[String; 2]>::new();
        for t in &mesh.faces[fi].tags {
            match t.as_str() {
                "bottom" => new_tags.push(lo_tag.to_string()),
                "top" => new_tags.push(hi_tag.to_string()),
                other => {
                    if !new_tags.iter().any(|x| x == other) {
                        new_tags.push(other.to_string());
                    }
                }
            }
        }
        if new_tags.iter().any(|t| t == "side") {
            if let Some(ct) = cardinal_tag_for_normal(mesh.face_normal(fi)) {
                if !new_tags.iter().any(|x| x == ct) {
                    new_tags.push(ct.to_string());
                }
            }
        }
        mesh.faces[fi].tags = new_tags;
    }
    mesh.ensure_outward_winding();
}

fn cardinal_tag_for_normal(n: Vec3) -> Option<&'static str> {
    if n.z > 0.7 {
        Some("top")
    } else if n.z < -0.7 {
        Some("bottom")
    } else if n.y < -0.7 {
        Some("front")
    } else if n.y > 0.7 {
        Some("back")
    } else if n.x < -0.7 {
        Some("left")
    } else if n.x > 0.7 {
        Some("right")
    } else {
        None
    }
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

pub(crate) fn poly_scale_2d(pts: &[(f64, f64)]) -> f64 {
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
        let mut best_i: Option<usize> = None;
        let mut best_q = -1.0f64;
        for i in 0..m {
            let ip = rem[(i + m - 1) % m];
            let ic = rem[i];
            let inx = rem[(i + 1) % m];
            let a = poly[ip];
            let b = poly[ic];
            let c = poly[inx];
            let cr = cross2d(a, b, c);
            if cr <= eps_cross {
                continue;
            }
            let mut has_inside = false;
            for &k in &rem {
                if k == ip || k == ic || k == inx {
                    continue;
                }
                let pk = poly[k];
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
                let perim2 = (b.0 - a.0).powi(2)
                    + (b.1 - a.1).powi(2)
                    + (c.0 - b.0).powi(2)
                    + (c.1 - b.1).powi(2)
                    + (a.0 - c.0).powi(2)
                    + (a.1 - c.1).powi(2);
                let q = crate::det_math::canon_f64(cr / perim2.max(1e-30));
                if q > best_q {
                    best_q = q;
                    best_i = Some(i);
                }
            }
        }
        if let Some(i) = best_i {
            let ip = rem[(i + m - 1) % m];
            let ic = rem[i];
            let inx = rem[(i + 1) % m];
            if indices[ip] != indices[ic] && indices[ic] != indices[inx] && indices[inx] != indices[ip] {
                tris.push([indices[ip], indices[ic], indices[inx]]);
            }
            rem.remove(i);
        } else {
            // Degenerate/collinear fallback: clip best positive-area corner
            let mut fb_i = 0usize;
            let mut fb_a = -1e30;
            for i in 0..m {
                let a = cross2d(poly[rem[(i + m - 1) % m]], poly[rem[i]], poly[rem[(i + 1) % m]]);
                if a > fb_a {
                    fb_a = a;
                    fb_i = i;
                }
            }
            let ip = rem[(fb_i + m - 1) % m];
            let ic = rem[fb_i];
            let inx = rem[(fb_i + 1) % m];
            if indices[ip] != indices[ic] && indices[ic] != indices[inx] && indices[inx] != indices[ip] {
                tris.push([indices[ip], indices[ic], indices[inx]]);
            }
            rem.remove(fb_i);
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

    let mut hole_order: Vec<(usize, usize, f64)> = Vec::with_capacity(holes.len());
    for (hi, h) in holes.iter().enumerate() {
        let mut best_j = 0usize;
        let mut best_x = f64::NEG_INFINITY;
        let mut best_y = f64::NEG_INFINITY;
        for (j, p) in h.iter().enumerate() {
            let ord = p.0.total_cmp(&best_x).then_with(|| p.1.total_cmp(&best_y));
            if ord.is_gt() || (ord.is_eq() && j > best_j) {
                best_j = j;
                best_x = p.0;
                best_y = p.1;
            }
        }
        hole_order.push((hi, best_j, best_x));
    }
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

    let mut local_tris = ear_clip_2d(&stitched_pts, &(0..stitched_pts.len()).collect::<Vec<_>>());
    // Remap triangles to unique canonical 2D loop vertex IDs so Lawson flipping eliminates bridge slivers.
    let mut uniq_pts: Vec<(f64, f64)> = Vec::with_capacity(outer.len() + holes.iter().map(|h| h.len()).sum::<usize>());
    let mut uniq_ids: Vec<usize> = Vec::with_capacity(uniq_pts.capacity());
    let mut map_id: Vec<usize> = Vec::with_capacity(stitched_ids.len());
    for (pt, &oid) in stitched_pts.iter().zip(stitched_ids.iter()) {
        if let Some(pos) = uniq_ids.iter().position(|&x| x == oid) {
            map_id.push(pos);
        } else {
            let pos = uniq_ids.len();
            uniq_pts.push(*pt);
            uniq_ids.push(oid);
            map_id.push(pos);
        }
    }
    let mut canon_tris: Vec<[usize; 3]> = local_tris
        .drain(..)
        .filter_map(|[a, b, c]| {
            let (ua, ub, uc) = (map_id[a], map_id[b], map_id[c]);
            if ua != ub && ub != uc && uc != ua {
                Some([ua, ub, uc])
            } else {
                None
            }
        })
        .collect();
    lawson_flip_2d(&uniq_pts, &mut canon_tris, scale);
    canon_tris
        .into_iter()
        .map(|[a, b, c]| [uniq_ids[a], uniq_ids[b], uniq_ids[c]])
        .collect()
}

/// Extrude a 2D polygon with optional inner holes along the normal of `plane` (`xy`, `xz`, or `yz`).
pub fn make_extrude_2d_on_plane(
    outer_in: &[(f64, f64)],
    holes_in: &[Vec<(f64, f64)>],
    w0: f64,
    w1: f64,
    plane: SketchPlane,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if holes_in.len() > 32 {
        return Err("extrude2d exceeds maximum of 32 holes".into());
    }
    if !w0.is_finite() || !w1.is_finite() {
        return Err("extrude2d extrusion bounds must be finite".into());
    }
    let (w_lo, w_hi) = if w0 <= w1 { (w0, w1) } else { (w1, w0) };
    if (w_hi - w_lo).abs() <= 1e-9 {
        return Err("extrude2d height must be non-zero".into());
    }

    let mut outer = clean_contour_2d(outer_in, true)
        .map_err(|e| format!("extrude2d outer {e}"))?;
    if poly_area_2d(&outer) < 0.0 {
        outer.reverse(); // CCW
    }

    let mut holes: Vec<Vec<(f64, f64)>> = Vec::with_capacity(holes_in.len());
    for h in holes_in {
        let mut hv = clean_contour_2d(h, true)
            .map_err(|e| format!("extrude2d hole {e}"))?;
        if poly_area_2d(&hv) > 0.0 {
            hv.reverse(); // CW for inner holes
        }
        holes.push(hv);
    }

    validate_extrude2d_contours(&outer, &holes)?;

    let mut m = PolyMesh::new();
    let mut lo_loops: Vec<Vec<usize>> = Vec::with_capacity(1 + holes.len());
    let mut hi_loops: Vec<Vec<usize>> = Vec::with_capacity(1 + holes.len());

    let mut add_loop = |pts: &[(f64, f64)]| -> (Vec<usize>, Vec<usize>) {
        let mut bl = Vec::with_capacity(pts.len());
        let mut tl = Vec::with_capacity(pts.len());
        for &(u, v) in pts {
            bl.push(m.add_vert(plane.map_3d(u, v, w_lo)));
            tl.push(m.add_vert(plane.map_3d(u, v, w_hi)));
        }
        (bl, tl)
    };
    let (ob, ot) = add_loop(&outer);
    lo_loops.push(ob);
    hi_loops.push(ot);
    for h in &holes {
        let (hb, ht) = add_loop(h);
        lo_loops.push(hb);
        hi_loops.push(ht);
    }

    // Build side walls; XZ permutation (u, w, v) has det=-1 so reverse quad winding.
    let flip_xz = plane == SketchPlane::Xz;
    for (li, (bl, tl)) in lo_loops.iter().zip(hi_loops.iter()).enumerate() {
        let k = bl.len();
        for i in 0..k {
            let ni = (i + 1) % k;
            let quad = if flip_xz {
                smallvec![bl[i], tl[i], tl[ni], bl[ni]]
            } else {
                smallvec![bl[i], bl[ni], tl[ni], tl[i]]
            };
            let fi = m.add_face(quad, op_id, Some(if li == 0 { "side" } else { "hole" }));
            if li == 0 && plane != SketchPlane::Xy {
                if let Some(ct) = cardinal_tag_for_normal(m.face_normal(fi)) {
                    m.faces[fi].add_tag(ct);
                }
            }
        }
    }

    // Triangulate low and high caps with semantic plane tags and outward right-handed winding.
    let (lo_tag, hi_tag) = plane.cap_tags();
    let hi_tris = triangulate_planar_loops_with_holes(&outer, &hi_loops[0], &holes, &hi_loops[1..]);
    let lo_tris = triangulate_planar_loops_with_holes(&outer, &lo_loops[0], &holes, &lo_loops[1..]);
    for [a, b, c] in hi_tris {
        let tri = if flip_xz { smallvec![a, c, b] } else { smallvec![a, b, c] };
        m.add_face(tri, op_id, Some(hi_tag));
    }
    for [a, b, c] in lo_tris {
        let tri = if flip_xz { smallvec![a, b, c] } else { smallvec![a, c, b] };
        m.add_face(tri, op_id, Some(lo_tag));
    }

    m.ensure_outward_winding();
    Ok(m)
}

/// Extrude a 2D polygon with arbitrary inner holes along Z in `[z0, z1]` into a 100% watertight solid!
pub fn make_extrude_2d_with_holes(
    outer_in: &[(f64, f64)],
    holes_in: &[Vec<(f64, f64)>],
    z0: f64,
    z1: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    make_extrude_2d_on_plane(outer_in, holes_in, z0, z1, SketchPlane::Xy, op_id)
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

    let cleaned_poly = clean_contour_2d(pts_2d, true)
        .map_err(|e| format!("bevel_extrude {e}"))?;
    let area2 = poly_area_2d(&cleaned_poly) * 2.0;
    if !area2.is_finite() || area2.abs() <= 1e-12 {
        return Err("bevel_extrude requires a non-degenerate 2D polygon with positive area".into());
    }
    let orig_poly: Vec<(f64, f64)> = if area2 < 0.0 {
        cleaned_poly.into_iter().rev().collect()
    } else {
        cleaned_poly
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

/// Ellipsoid hull surface parameters for `on_hull` and `on_hull_normal`.
///
/// Coordinate convention (Mmcad Z-up):
/// - `+Z`: up (`el = +90 deg` crown, `el = -90 deg` bottom)
/// - `-Y`: front (`az = 0 deg, el = 0 deg`)
/// - `+X`: right (`az = +90 deg, el = 0 deg`; `-X` at `az = -90 deg`)
/// - `+Y`: back (`az = +/-180 deg, el = 0 deg`)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullParams {
    pub center: Vec3,
    pub radius: Vec3,
    pub crown_volume: f64,
    pub top_lift: f64,
}

impl Default for HullParams {
    fn default() -> Self {
        Self {
            center: Vec3::new(0.0, 0.0, 0.5),
            radius: Vec3::new(0.42, 0.44, 0.44),
            crown_volume: 0.0,
            top_lift: 0.0,
        }
    }
}

fn eval_hull_state(
    az_deg: f64,
    el_deg: f64,
    params: &HullParams,
) -> Result<(Vec3, Vec3, f64, f64, f64, f64, f64, f64, f64), String> {
    if !az_deg.is_finite()
        || !el_deg.is_finite()
        || !params.center.is_finite()
        || !params.radius.is_finite()
        || !params.crown_volume.is_finite()
        || !params.top_lift.is_finite()
    {
        return Err("on_hull parameters must be finite".into());
    }
    if !(-90.0..=90.0).contains(&el_deg) {
        return Err(format!(
            "on_hull requires elevation el in -90..=90 degrees (got {el_deg})"
        ));
    }
    if params.radius.x <= 1e-9 || params.radius.y <= 1e-9 || params.radius.z <= 1e-9 {
        return Err("on_hull requires positive ellipsoid radius".into());
    }
    let az = crate::det_math::to_radians(az_deg);
    let el = crate::det_math::to_radians(el_deg);
    let (s_az, c_az) = crate::det_math::sin_cos(az);
    let (s_el, c_el) = crate::det_math::sin_cos(el);
    let d = Vec3::new(s_az * c_el, -c_az * c_el, s_el);
    let g = Vec3::new(
        d.x / params.radius.x,
        d.y / params.radius.y,
        d.z / params.radius.z,
    );
    let g_len = g.len();
    let n_ell = g / g_len;
    let (w, dw_del_rad) = if el_deg <= 20.0 {
        (0.0, 0.0)
    } else if el_deg >= 70.0 {
        (1.0, 0.0)
    } else {
        let t = (el_deg - 20.0) / 50.0;
        (
            t * t * (3.0 - 2.0 * t),
            (6.0 * t * (1.0 - t) / 50.0) * (180.0 / crate::det_math::PI),
        )
    };
    Ok((d, n_ell, g_len, s_az, c_az, s_el, c_el, w, dw_del_rad))
}

/// Spherical-to-ellipsoid surface placement with optional radial offset `out`
/// and smooth upper-crown shaping (`crown_volume`, `top_lift` active via smoothstep over `el = 20..70 deg`).
pub fn on_hull_point(
    az_deg: f64,
    el_deg: f64,
    out: f64,
    params: &HullParams,
) -> Result<Vec3, String> {
    if !out.is_finite() {
        return Err("on_hull parameters must be finite".into());
    }
    let (d, n_ell, _, _, _, _, _, w, _) = eval_hull_state(az_deg, el_deg, params)?;
    let base = Vec3::new(
        params.center.x + params.radius.x * d.x,
        params.center.y + params.radius.y * d.y,
        params.center.z + params.radius.z * d.z + params.top_lift * w,
    );
    Ok(crate::nature::canon_vec3(
        base + n_ell * (out + params.crown_volume * w),
    ))
}

/// Unit outward surface normal corresponding to `on_hull_point` at `(az_deg, el_deg)` (`out = 0`).
/// Accounts analytically for `crown_volume` and `top_lift` surface slopes without pole singularities.
pub fn on_hull_normal(
    az_deg: f64,
    el_deg: f64,
    params: &HullParams,
) -> Result<Vec3, String> {
    let (_, n_ell, g_len, s_az, c_az, s_el, c_el, w, dw_del_rad) =
        eval_hull_state(az_deg, el_deg, params)?;
    let rx = params.radius.x;
    let ry = params.radius.y;
    let rz = params.radius.z;
    let u_az = Vec3::new(c_az, s_az, 0.0);
    let u_el = Vec3::new(-s_az * s_el, c_az * s_el, c_el);
    let dg_az = Vec3::new(u_az.x / rx, u_az.y / ry, 0.0);
    let dg_el = Vec3::new(u_el.x / rx, u_el.y / ry, u_el.z / rz);
    let dn_az = (dg_az - n_ell * n_ell.dot(dg_az)) / g_len;
    let dn_el = (dg_el - n_ell * n_ell.dot(dg_el)) / g_len;
    let t_az = Vec3::new(rx * u_az.x, ry * u_az.y, 0.0) + dn_az * (params.crown_volume * w);
    let t_el = Vec3::new(
        rx * u_el.x,
        ry * u_el.y,
        rz * u_el.z + params.top_lift * dw_del_rad,
    ) + n_ell * (params.crown_volume * dw_del_rad)
        + dn_el * (params.crown_volume * w);
    let cr = t_az.cross(t_el);
    let n = if cr.len_sq() > 1e-18 && cr.dot(n_ell) > 0.0 {
        cr.normalized()
    } else {
        n_ell
    };
    Ok(crate::nature::canon_vec3(n))
}

/// Parameters for generating a watertight variable-profile elliptical `strand` solid.
#[derive(Debug, Clone)]
pub struct StrandParams<'a> {
    pub path: &'a [Vec3],
    pub width: &'a [f64],
    pub thick: &'a [f64],
    pub normal: Option<&'a [Vec3]>,
    pub twist_deg: &'a [f64],
    pub segs: usize,
    pub blunt: bool,
    pub subdiv: usize,
}

fn catmull_rom_centripetal_vec3(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: f64) -> Vec3 {
    let dt01 = (p1 - p0).len().sqrt().max(1e-6);
    let dt12 = (p2 - p1).len().sqrt().max(1e-6);
    let dt23 = (p3 - p2).len().sqrt().max(1e-6);
    let t0 = 0.0;
    let t1 = dt01;
    let t2 = t1 + dt12;
    let t3 = t2 + dt23;
    let t = t1 + u * dt12;
    let lerp_v = |a: Vec3, b: Vec3, ta: f64, tb: f64| -> Vec3 {
        let d = tb - ta;
        if d.abs() <= 1e-12 {
            a
        } else {
            a * ((tb - t) / d) + b * ((t - ta) / d)
        }
    };
    let a1 = lerp_v(p0, p1, t0, t1);
    let a2 = lerp_v(p1, p2, t1, t2);
    let a3 = lerp_v(p2, p3, t2, t3);
    let b1 = lerp_v(a1, a2, t0, t2);
    let b2 = lerp_v(a2, a3, t1, t3);
    lerp_v(b1, b2, t1, t2)
}

fn monotone_cubic_slopes(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    if n <= 1 {
        return vec![0.0; n];
    }
    if n == 2 {
        let d = vals[1] - vals[0];
        return vec![d, d];
    }
    let mut sec = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        sec.push(vals[i + 1] - vals[i]);
    }
    let mut m = vec![0.0; n];
    m[0] = sec[0];
    m[n - 1] = sec[n - 2];
    for i in 1..(n - 1) {
        if sec[i - 1] * sec[i] <= 0.0 {
            m[i] = 0.0;
        } else {
            m[i] = 0.5 * (sec[i - 1] + sec[i]);
        }
    }
    for i in 0..(n - 1) {
        let d = sec[i];
        if d.abs() <= 1e-15 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
        } else {
            let a = m[i] / d;
            let b = m[i + 1] / d;
            let h2 = a * a + b * b;
            if h2 > 9.0 {
                let tau = 3.0 / h2.sqrt();
                m[i] = tau * a * d;
                m[i + 1] = tau * b * d;
            }
        }
    }
    m
}

fn eval_monotone_cubic(vals: &[f64], slopes: &[f64], i: usize, u: f64) -> f64 {
    let v0 = vals[i];
    let v1 = vals[i + 1];
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    let y = h00 * v0 + h10 * slopes[i] + h01 * v1 + h11 * slopes[i + 1];
    y.clamp(v0.min(v1), v0.max(v1))
}

fn initial_normal_for_tangent(t0: Vec3) -> Vec3 {
    let hint = if t0.z.abs() < 0.9 { Vec3::Z } else { -Vec3::Y };
    (hint - t0 * t0.dot(hint)).normalized()
}

fn transport_normal(n_prev: Vec3, t_prev: Vec3, t_curr: Vec3) -> Vec3 {
    let ax = t_prev.cross(t_curr);
    let sa = ax.len();
    let transported = if sa > 1e-9 {
        let k = ax / sa;
        let ang = crate::det_math::atan2(sa, t_prev.dot(t_curr).clamp(-1.0, 1.0));
        let (s, c) = crate::det_math::sin_cos(ang);
        n_prev * c + k.cross(n_prev) * s + k * (k.dot(n_prev) * (1.0 - c))
    } else {
        n_prev
    };
    let proj = transported - t_curr * transported.dot(t_curr);
    if proj.len_sq() > 1e-12 {
        proj.normalized()
    } else {
        initial_normal_for_tangent(t_curr)
    }
}

/// Build a watertight, manifold variable-width/thickness elliptical strand solid (stylized hair lock,
/// tapered horn, or curved ribbon) with optional Catmull-Rom path subdivision, monotone cubic profile
/// interpolation, explicit outward reference normals or parallel-transport frames, twist, and blunt/tapered caps.
/// Populates normalized `TEXCOORD_0` `(u_across, v_along)` UVs automatically.
pub fn make_strand(params: &StrandParams<'_>, op_id: u32) -> Result<PolyMesh, String> {
    make_strand_with_band(params, None, 0.0, op_id)
}

/// Build a watertight variable-profile elliptical `strand` solid with normalized `TEXCOORD_0`
/// `(u_across, v_along)` UVs and an optional per-corner `VEC4` custom attribute (`band_attr`,
/// e.g. `"_HAIR_BAND"`) storing `(u_across, v_along, width_ratio, band_id)`.
pub fn make_strand_with_band(
    params: &StrandParams<'_>,
    band_attr: Option<&str>,
    band_id: f32,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if let Some(attr_name) = band_attr {
        crate::mesh::validate_custom_attr_name(attr_name)?;
    }
    if !band_id.is_finite() {
        return Err("strand band_id must be finite".into());
    }
    let band_id_c = crate::det_math::canon_f32(band_id);
    let n = params.path.len();
    if n < 2 {
        return Err("strand requires at least 2 path points".into());
    }
    if n > 256 {
        return Err("strand path exceeds maximum of 256 points".into());
    }
    if params.path.iter().any(|p| !p.is_finite()) {
        return Err("strand path contains non-finite coordinates".into());
    }
    for i in 1..n {
        if (params.path[i] - params.path[i - 1]).len() <= 1e-9 {
            return Err("strand contains duplicate adjacent points".into());
        }
    }
    for i in 1..(n - 1) {
        let d_prev = (params.path[i] - params.path[i - 1]).normalized();
        let d_next = (params.path[i + 1] - params.path[i]).normalized();
        if d_prev.dot(d_next) < -0.9999 {
            return Err("strand path reverses 180 degrees onto itself".into());
        }
    }
    if params.width.len() != n {
        return Err(format!(
            "strand width length ({}) must match path length ({n})",
            params.width.len()
        ));
    }
    if params.thick.len() != n {
        return Err(format!(
            "strand thick length ({}) must match path length ({n})",
            params.thick.len()
        ));
    }
    if params.twist_deg.len() != n {
        return Err(format!(
            "strand twist length ({}) must match path length ({n})",
            params.twist_deg.len()
        ));
    }
    for i in 0..n {
        let w = params.width[i];
        let t = params.thick[i];
        let tw = params.twist_deg[i];
        if !w.is_finite() || !t.is_finite() || !tw.is_finite() {
            return Err("strand width, thick, and twist must be finite".into());
        }
        if w < 0.0 || t < 0.0 {
            return Err("strand width and thick must be non-negative".into());
        }
        if i > 0 && i + 1 < n && (w <= 1e-7 || t <= 1e-7) {
            return Err(format!(
                "strand interior control point {i} must have positive width and thick"
            ));
        }
    }
    if !(0..n).any(|i| params.width[i] > 1e-7 && params.thick[i] > 1e-7) {
        return Err("strand requires at least one point with positive width and thick".into());
    }
    let ctrl_normals: Option<Vec<Vec3>> = if let Some(ns) = params.normal {
        if ns.len() != n {
            return Err(format!(
                "strand normal length ({}) must match path length ({n})",
                ns.len()
            ));
        }
        let mut normd = Vec::with_capacity(n);
        for (i, &nv) in ns.iter().enumerate() {
            if !nv.is_finite() || nv.len() <= 1e-9 {
                return Err(format!(
                    "strand normal[{i}] must be a finite non-zero vector"
                ));
            }
            normd.push(nv.normalized());
        }
        Some(normd)
    } else {
        None
    };
    if params.segs < 3 {
        return Err(format!("strand requires segs >= 3 (got {})", params.segs));
    }
    let segs = params.segs.clamp(3, 64);
    let subdiv = params.subdiv.min(16);

    let (pts, ws, ts, tws, nrms): (Vec<Vec3>, Vec<f64>, Vec<f64>, Vec<f64>, Option<Vec<Vec3>>) =
        if subdiv == 0 {
            (
                params.path.to_vec(),
                params.width.to_vec(),
                params.thick.to_vec(),
                params.twist_deg.to_vec(),
                ctrl_normals,
            )
        } else {
            let steps = subdiv + 1;
            let total = (n - 1) * steps + 1;
            let mut s_pts = Vec::with_capacity(total);
            let mut s_ws = Vec::with_capacity(total);
            let mut s_ts = Vec::with_capacity(total);
            let mut s_tws = Vec::with_capacity(total);
            let mut s_nrms = ctrl_normals.as_ref().map(|_| Vec::with_capacity(total));
            let w_slopes = monotone_cubic_slopes(params.width);
            let t_slopes = monotone_cubic_slopes(params.thick);
            let tw_slopes = monotone_cubic_slopes(params.twist_deg);
            let p_pre = params.path[0] * 2.0 - params.path[1];
            let p_post = params.path[n - 1] * 2.0 - params.path[n - 2];

            for i in 0..(n - 1) {
                let p0 = if i == 0 { p_pre } else { params.path[i - 1] };
                let p1 = params.path[i];
                let p2 = params.path[i + 1];
                let p3 = if i + 2 < n { params.path[i + 2] } else { p_post };
                let last_s = if i + 2 == n { steps } else { steps - 1 };
                for s in 0..=last_s {
                    let u = (s as f64) / (steps as f64);
                    let pt = if s == 0 {
                        p1
                    } else if s == steps {
                        p2
                    } else {
                        catmull_rom_centripetal_vec3(p0, p1, p2, p3, u)
                    };
                    s_pts.push(pt);
                    s_ws.push(if s == 0 {
                        params.width[i]
                    } else if s == steps {
                        params.width[i + 1]
                    } else {
                        eval_monotone_cubic(params.width, &w_slopes, i, u)
                    });
                    s_ts.push(if s == 0 {
                        params.thick[i]
                    } else if s == steps {
                        params.thick[i + 1]
                    } else {
                        eval_monotone_cubic(params.thick, &t_slopes, i, u)
                    });
                    s_tws.push(if s == 0 {
                        params.twist_deg[i]
                    } else if s == steps {
                        params.twist_deg[i + 1]
                    } else {
                        eval_monotone_cubic(params.twist_deg, &tw_slopes, i, u)
                    });
                    if let (Some(ref cns), Some(ref mut out_ns)) = (&ctrl_normals, &mut s_nrms) {
                        let nv = if s == 0 {
                            cns[i]
                        } else if s == steps {
                            cns[i + 1]
                        } else {
                            let n0 = if i == 0 {
                                cns[0] * 2.0 - cns[1]
                            } else {
                                cns[i - 1]
                            };
                            let n3 = if i + 2 < n {
                                cns[i + 2]
                            } else {
                                cns[n - 1] * 2.0 - cns[n - 2]
                            };
                            let interp = catmull_rom_centripetal_vec3(n0, cns[i], cns[i + 1], n3, u);
                            if interp.len_sq() > 1e-12 {
                                interp.normalized()
                            } else {
                                cns[i].lerp(cns[i + 1], u).normalized()
                            }
                        };
                        out_ns.push(nv);
                    }
                }
            }
            (s_pts, s_ws, s_ts, s_tws, s_nrms)
        };

    let m_len = pts.len();
    let mut seg_dir = Vec::with_capacity(m_len - 1);
    let mut seg_len = Vec::with_capacity(m_len - 1);
    for k in 0..(m_len - 1) {
        let d = pts[k + 1] - pts[k];
        let l = d.len();
        if l <= 1e-11 || !l.is_finite() {
            return Err("strand subdivided path collapsed to duplicate adjacent points".into());
        }
        seg_dir.push(d / l);
        seg_len.push(l);
    }

    let mut tangents = Vec::with_capacity(m_len);
    for k in 0..m_len {
        let t = if k == 0 {
            seg_dir[0]
        } else if k + 1 == m_len {
            seg_dir[m_len - 2]
        } else {
            let sum = seg_dir[k - 1] + seg_dir[k];
            if sum.len_sq() > 1e-12 {
                sum.normalized()
            } else {
                seg_dir[k]
            }
        };
        tangents.push(t);
    }

    let mut b_axes = Vec::with_capacity(m_len);
    let mut n_axes = Vec::with_capacity(m_len);
    let mut prev_n = Vec3::Z;
    for k in 0..m_len {
        let tk = tangents[k];
        let nk = if let Some(ref ns) = nrms {
            let proj = ns[k] - tk * ns[k].dot(tk);
            if proj.len_sq() > 1e-12 {
                proj.normalized()
            } else if k == 0 {
                initial_normal_for_tangent(tk)
            } else {
                transport_normal(prev_n, tangents[k - 1], tk)
            }
        } else if k == 0 {
            initial_normal_for_tangent(tk)
        } else {
            transport_normal(prev_n, tangents[k - 1], tk)
        };
        prev_n = nk;
        let b_base = nk.cross(tk).normalized();
        let (sp, cp) = crate::det_math::sin_cos(crate::det_math::to_radians(tws[k]));
        let b_rot = (b_base * cp + nk * sp).normalized();
        let n_rot = (nk * cp - b_base * sp).normalized();
        b_axes.push(b_rot);
        n_axes.push(n_rot);
    }

    let start_collapsed = ws[0] <= 1e-7 || ts[0] <= 1e-7;
    let end_collapsed = ws[m_len - 1] <= 1e-7 || ts[m_len - 1] <= 1e-7;
    let first_ring_idx = usize::from(start_collapsed);
    let last_ring_idx = if end_collapsed { m_len - 2 } else { m_len - 1 };

    if first_ring_idx > last_ring_idx {
        return Err("strand requires at least one ring with positive width and thick".into());
    }

    let mut mesh = PolyMesh::new();
    let mut cos_tab = Vec::with_capacity(segs);
    let mut sin_tab = Vec::with_capacity(segs);
    for j in 0..segs {
        let a = 2.0 * crate::det_math::PI * (j as f64) / (segs as f64);
        let (sa, ca) = crate::det_math::sin_cos(a);
        sin_tab.push(sa);
        cos_tab.push(ca);
    }

    let mut rings = Vec::with_capacity(last_ring_idx - first_ring_idx + 1);
    let mut ring_path_idx = Vec::with_capacity(last_ring_idx - first_ring_idx + 1);
    let mut deltas = Vec::with_capacity(segs);
    for k in first_ring_idx..=last_ring_idx {
        let hw = 0.5 * ws[k];
        let ht = 0.5 * ts[k];
        let bk = b_axes[k];
        let nk = n_axes[k];
        deltas.clear();
        let mut max_ratio = 1.0f64;
        for j in 0..segs {
            let d = bk * (hw * cos_tab[j]) + nk * (ht * sin_tab[j]);
            if k > 0 {
                let lim = 0.46 * seg_len[k - 1];
                let back = -d.dot(seg_dir[k - 1]);
                if back > lim && lim > 1e-12 {
                    max_ratio = max_ratio.max(back / lim);
                }
            }
            if k + 1 < m_len {
                let lim = 0.46 * seg_len[k];
                let fwd = d.dot(seg_dir[k]);
                if fwd > lim && lim > 1e-12 {
                    max_ratio = max_ratio.max(fwd / lim);
                }
            }
            deltas.push(d);
        }
        let sc = 1.0 / max_ratio;
        let mut ring = Vec::with_capacity(segs);
        for &d in &deltas {
            ring.push(mesh.add_vert(crate::nature::canon_vec3(pts[k] + d * sc)));
        }
        rings.push(ring);
        ring_path_idx.push(k);
    }

    // Cumulative arc-length parameterization `v_along` in [0..1] (root -> tip) and normalized `width_ratio`
    let mut cum_len = vec![0.0f64; m_len];
    for k in 0..(m_len - 1) {
        cum_len[k + 1] = cum_len[k] + seg_len[k];
    }
    let tip_cap_ext = if !end_collapsed && !params.blunt {
        let w_end = ws[m_len - 1];
        let t_end = ts[m_len - 1];
        (0.5 * (w_end * t_end).sqrt())
            .max(0.35 * w_end.min(t_end))
            .max(1e-6)
    } else {
        0.0
    };
    let total_len = (cum_len[m_len - 1] + tip_cap_ext).max(1e-12);
    let max_w = ws.iter().copied().fold(0.0f64, f64::max).max(1e-12);
    let v_of_k = |k: usize| -> f32 {
        crate::det_math::canon_f32((cum_len[k] / total_len).clamp(0.0, 1.0) as f32)
    };
    let w_ratio_of_k = |k: usize| -> f32 {
        crate::det_math::canon_f32((ws[k] / max_w).clamp(0.0, 1.0) as f32)
    };
    let u_of_j = |j: usize| -> f32 {
        crate::det_math::canon_f32(((j as f64) / (segs as f64)) as f32)
    };
    let u_mid_of_j = |j: usize| -> f32 {
        crate::det_math::canon_f32((((j as f64) + 0.5) / (segs as f64)) as f32)
    };
    let mut band_corners: Vec<Vec<[f32; 4]>> = Vec::new();
    let push_band = |band: &mut Vec<Vec<[f32; 4]>>, uvs: &[[f32; 2]], wrs: &[f32]| {
        if band_attr.is_some() {
            band.push(
                uvs.iter()
                    .zip(wrs.iter())
                    .map(|(uv, &wr)| [uv[0], uv[1], wr, band_id_c])
                    .collect(),
            );
        }
    };

    for r in 0..(rings.len() - 1) {
        let k0 = ring_path_idx[r];
        let k1 = ring_path_idx[r + 1];
        let v0 = v_of_k(k0);
        let v1 = v_of_k(k1);
        let wr0 = w_ratio_of_k(k0);
        let wr1 = w_ratio_of_k(k1);
        for j in 0..segs {
            let nj = (j + 1) % segs;
            let u0 = u_of_j(j);
            let u1 = u_of_j(j + 1);
            let fi = mesh.add_face(
                smallvec![rings[r][j], rings[r][nj], rings[r + 1][nj], rings[r + 1][j]],
                op_id,
                Some("strand"),
            );
            let uvs = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
            mesh.faces[fi].uvs = uvs.to_vec();
            push_band(&mut band_corners, &uvs, &[wr0, wr0, wr1, wr1]);
        }
    }

    let k_first = ring_path_idx[0];
    let v_first = v_of_k(k_first);
    let wr_first = w_ratio_of_k(k_first);
    if start_collapsed {
        let v_start = mesh.add_vert(crate::nature::canon_vec3(pts[0]));
        for j in 0..segs {
            let nj = (j + 1) % segs;
            let u0 = u_of_j(j);
            let u1 = u_of_j(j + 1);
            let um = u_mid_of_j(j);
            let fi = mesh.add_face(
                smallvec![v_start, rings[0][nj], rings[0][j]],
                op_id,
                Some("cap_start"),
            );
            let uvs = [[um, 0.0], [u1, v_first], [u0, v_first]];
            mesh.faces[fi].uvs = uvs.to_vec();
            push_band(&mut band_corners, &uvs, &[0.0, wr_first, wr_first]);
        }
    } else {
        let start_cap: SmallVec<[usize; 4]> = rings[0].iter().rev().copied().collect();
        let fi = mesh.add_face(start_cap, op_id, Some("cap_start"));
        let mut uvs = Vec::with_capacity(segs);
        let mut wrs = Vec::with_capacity(segs);
        for j in (0..segs).rev() {
            uvs.push([u_of_j(j), 0.0]);
            wrs.push(wr_first);
        }
        mesh.faces[fi].uvs = uvs.clone();
        push_band(&mut band_corners, &uvs, &wrs);
    }

    let r_last = rings.last().unwrap();
    let k_last = *ring_path_idx.last().unwrap();
    let v_last = v_of_k(k_last);
    let wr_last = w_ratio_of_k(k_last);
    if end_collapsed {
        let v_tip = mesh.add_vert(crate::nature::canon_vec3(pts[m_len - 1]));
        for j in 0..segs {
            let nj = (j + 1) % segs;
            let u0 = u_of_j(j);
            let u1 = u_of_j(j + 1);
            let um = u_mid_of_j(j);
            let fi = mesh.add_face(
                smallvec![r_last[j], r_last[nj], v_tip],
                op_id,
                Some("cap_end"),
            );
            let uvs = [[u0, v_last], [u1, v_last], [um, 1.0]];
            mesh.faces[fi].uvs = uvs.to_vec();
            push_band(&mut band_corners, &uvs, &[wr_last, wr_last, 0.0]);
        }
    } else if params.blunt {
        let end_cap: SmallVec<[usize; 4]> = r_last.iter().copied().collect();
        let fi = mesh.add_face(end_cap, op_id, Some("cap_end"));
        let mut uvs = Vec::with_capacity(segs);
        let mut wrs = Vec::with_capacity(segs);
        for j in 0..segs {
            uvs.push([u_of_j(j), 1.0]);
            wrs.push(wr_last);
        }
        mesh.faces[fi].uvs = uvs.clone();
        push_band(&mut band_corners, &uvs, &wrs);
    } else {
        let v_tip = mesh.add_vert(crate::nature::canon_vec3(
            pts[m_len - 1] + tangents[m_len - 1] * tip_cap_ext,
        ));
        for j in 0..segs {
            let nj = (j + 1) % segs;
            let u0 = u_of_j(j);
            let u1 = u_of_j(j + 1);
            let um = u_mid_of_j(j);
            let fi = mesh.add_face(
                smallvec![r_last[j], r_last[nj], v_tip],
                op_id,
                Some("cap_end"),
            );
            let uvs = [[u0, v_last], [u1, v_last], [um, 1.0]];
            mesh.faces[fi].uvs = uvs.to_vec();
            push_band(&mut band_corners, &uvs, &[wr_last, wr_last, 0.0]);
        }
    }

    if let Some(attr_name) = band_attr {
        mesh.custom_attrs.insert(
            attr_name.to_string(),
            crate::mesh::CustomAttr {
                kind: crate::mesh::CustomAttrKind::Vec4,
                corners: band_corners,
            },
        );
    }

    mesh.ensure_outward_winding();
    Ok(mesh)
}

/// Input section variant for `loft3d`.
#[derive(Debug, Clone)]
pub enum Loft3dSectionInput {
    /// Positioned 2D section placed in a `Frame`. When `explicit_roll == false`, parallel-transport
    /// aligns `tangent` across vertical turns to avoid 90-deg flips.
    Framed2d {
        frame: crate::nature::Frame,
        explicit_roll: bool,
        profile: Vec<(f64, f64)>,
    },
    /// Positioned 2D section specified by `(origin, tangent, [(u, v), ...])` using parallel transport.
    Tangent2d {
        origin: Vec3,
        tangent: Vec3,
        profile: Vec<(f64, f64)>,
    },
    /// Explicit closed 3D polygon loop `[(x, y, z), ...]`.
    Loop3d(Vec<Vec3>),
}

fn newell_normal_3d(pts: &[Vec3]) -> Vec3 {
    let n = pts.len();
    if n < 3 {
        return Vec3::ZERO;
    }
    let p0 = pts[0];
    let mut norm = Vec3::ZERO;
    for i in 0..n {
        let a = pts[i] - p0;
        let b = pts[(i + 1) % n] - p0;
        norm.x += (a.y - b.y) * (a.z + b.z);
        norm.y += (a.z - b.z) * (a.x + b.x);
        norm.z += (a.x - b.x) * (a.y + b.y);
    }
    norm.normalized()
}

fn centroid_3d(pts: &[Vec3]) -> Vec3 {
    if pts.is_empty() {
        return Vec3::ZERO;
    }
    let mut sum = Vec3::ZERO;
    for &p in pts {
        sum += p;
    }
    sum / (pts.len() as f64)
}

fn resample_closed_3d(pts: &[Vec3], segs: usize) -> Result<Vec<Vec3>, String> {
    let m = pts.len();
    if m < 3 {
        return Err("loft3d 3D loop requires at least 3 vertices".into());
    }
    let mut cum = Vec::with_capacity(m + 1);
    cum.push(0.0);
    for i in 0..m {
        let seg_l = (pts[(i + 1) % m] - pts[i]).len();
        if !seg_l.is_finite() || seg_l <= 1e-10 {
            return Err("loft3d 3D loop contains duplicate adjacent or closing vertices".into());
        }
        cum.push(cum[i] + seg_l);
    }
    let total = cum[m];
    if total <= 1e-9 {
        return Err("loft3d 3D loop has zero perimeter".into());
    }
    let mut out = Vec::with_capacity(segs);
    let mut seg = 0usize;
    for k in 0..segs {
        let target = total * (k as f64) / (segs as f64);
        while seg + 1 < m && cum[seg + 1] < target {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let t = if s1 - s0 > 1e-12 {
            (target - s0) / (s1 - s0)
        } else {
            0.0
        };
        out.push(pts[seg] * (1.0 - t) + pts[(seg + 1) % m] * t);
    }
    Ok(out)
}

fn validate_and_resample_2d_local(pts_raw: &[(f64, f64)], segs: usize) -> Result<Vec<(f64, f64)>, String> {
    let m = pts_raw.len();
    if m < 3 {
        return Err("loft3d 2D section requires at least 3 points".into());
    }
    if pts_raw.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
        return Err("loft3d 2D section contains non-finite coordinates".into());
    }
    for i in 0..m {
        let (x0, y0) = pts_raw[i];
        let (x1, y1) = pts_raw[(i + 1) % m];
        if crate::det_math::hypot(x1 - x0, y1 - y0) <= 1e-10 {
            return Err("loft3d 2D section contains duplicate adjacent or closing points".into());
        }
    }
    let area = poly_area_2d(pts_raw);
    if !area.is_finite() || area.abs() <= 1e-12 {
        return Err("loft3d 2D section is degenerate (near-zero area)".into());
    }
    let mut pts = pts_raw.to_vec();
    if area < 0.0 {
        pts.reverse();
    }
    let scale = poly_scale_2d(&pts);
    if poly_has_self_intersection_2d(&pts, (1e-8 * scale).max(1e-12)) {
        return Err("loft3d 2D section self-intersects".into());
    }
    let mut cum = Vec::with_capacity(m + 1);
    cum.push(0.0);
    for i in 0..m {
        let a = pts[i];
        let b = pts[(i + 1) % m];
        cum.push(cum[i] + crate::det_math::hypot(b.0 - a.0, b.1 - a.1));
    }
    let total = cum[m];
    let mut out = Vec::with_capacity(segs);
    let mut seg = 0usize;
    for k in 0..segs {
        let target = total * (k as f64) / (segs as f64);
        while seg + 1 < m && cum[seg + 1] < target {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let t = if s1 - s0 > 1e-12 {
            (target - s0) / (s1 - s0)
        } else {
            0.0
        };
        let a = pts[seg];
        let b = pts[(seg + 1) % m];
        out.push((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
    }
    Ok(out)
}

fn best_cyclic_shift_3d(prev: &[Vec3], curr: &[Vec3]) -> usize {
    let n = prev.len();
    let mut best_s = 0usize;
    let mut best_cost = f64::INFINITY;
    for s in 0..n {
        let mut cost = 0.0f64;
        for i in 0..n {
            cost += (prev[i] - curr[(i + s) % n]).len_sq();
        }
        if cost < best_cost {
            best_cost = cost;
            best_s = s;
        }
    }
    best_s
}

fn catmull_rom_ring_subdiv(rings: Vec<Vec<Vec3>>, closed: bool, subdiv: usize) -> Vec<Vec<Vec3>> {
    if subdiv == 0 || rings.len() < 2 {
        return rings;
    }
    let n_rings = rings.len();
    let segs = rings[0].len();
    let steps = subdiv + 1;
    let rms_dist = |a: &[Vec3], b: &[Vec3]| -> f64 {
        let mut s = 0.0f64;
        for j in 0..segs {
            s += (a[j] - b[j]).len_sq();
        }
        (s / (segs as f64)).sqrt()
    };

    let close_shift = if closed {
        best_cyclic_shift_3d(&rings[n_rings - 1], &rings[0])
    } else {
        0
    };
    let get_ring = |idx: isize| -> Vec<Vec3> {
        if closed {
            let wraps = idx.div_euclid(n_rings as isize);
            let ri = idx.rem_euclid(n_rings as isize) as usize;
            let mut r = rings[ri].clone();
            if wraps != 0 && close_shift != 0 {
                let total_shift = (wraps * (close_shift as isize)).rem_euclid(segs as isize) as usize;
                r.rotate_left(total_shift);
            }
            r
        } else if idx < 0 {
            let mut r = Vec::with_capacity(segs);
            for j in 0..segs {
                r.push(rings[0][j] + (rings[0][j] - rings[1][j]));
            }
            r
        } else if idx >= n_rings as isize {
            let mut r = Vec::with_capacity(segs);
            for j in 0..segs {
                r.push(rings[n_rings - 1][j] + (rings[n_rings - 1][j] - rings[n_rings - 2][j]));
            }
            r
        } else {
            rings[idx as usize].clone()
        }
    };

    let n_segs = if closed { n_rings } else { n_rings - 1 };
    let mut out: Vec<Vec<Vec3>> = Vec::with_capacity(n_segs * steps + usize::from(!closed));
    for i in 0..n_segs {
        let r0 = get_ring(i as isize - 1);
        let r1 = get_ring(i as isize);
        let r2 = get_ring(i as isize + 1);
        let r3 = get_ring(i as isize + 2);
        let dt01 = rms_dist(&r0, &r1).sqrt().max(1e-6);
        let dt12 = rms_dist(&r1, &r2).sqrt().max(1e-6);
        let dt23 = rms_dist(&r2, &r3).sqrt().max(1e-6);
        let t0 = 0.0;
        let t1 = dt01;
        let t2 = t1 + dt12;
        let t3 = t2 + dt23;
        let last_s = if !closed && i + 1 == n_segs { steps } else { steps - 1 };
        for s in 0..=last_s {
            if s == 0 {
                out.push(r1.clone());
            } else if s == steps {
                out.push(r2.clone());
            } else {
                let u = (s as f64) / (steps as f64);
                let t = t1 + u * dt12;
                let lerp_v = |a: Vec3, b: Vec3, ta: f64, tb: f64| -> Vec3 {
                    let d = tb - ta;
                    if d.abs() <= 1e-12 {
                        a
                    } else {
                        a + (b - a) * ((t - ta) / d)
                    }
                };
                let mut ring = Vec::with_capacity(segs);
                for j in 0..segs {
                    let a1 = lerp_v(r0[j], r1[j], t0, t1);
                    let a2 = lerp_v(r1[j], r2[j], t1, t2);
                    let a3 = lerp_v(r2[j], r3[j], t2, t3);
                    let b1 = lerp_v(a1, a2, t0, t2);
                    let b2 = lerp_v(a2, a3, t1, t3);
                    ring.push(lerp_v(b1, b2, t1, t2));
                }
                out.push(ring);
            }
        }
    }
    out
}

/// Loft arbitrary framed 2D cross-sections OR explicit 3D closed polygon loops into a watertight,
/// manifold solid (optional cyclic closure `closed=true` and centripetal Catmull-Rom `subdiv`).
pub fn make_loft3d(
    sections: &[Loft3dSectionInput],
    segs: usize,
    closed: bool,
    subdiv: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    make_loft3d_ex(sections, segs, closed, subdiv, false, 35.0, op_id)
}

fn validate_2d_section(pts_raw: &[(f64, f64)]) -> Result<Vec<(f64, f64)>, String> {
    let m = pts_raw.len();
    if m < 3 {
        return Err("loft3d 2D section requires at least 3 points".into());
    }
    if pts_raw.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
        return Err("loft3d 2D section contains non-finite coordinates".into());
    }
    for i in 0..m {
        let (x0, y0) = pts_raw[i];
        let (x1, y1) = pts_raw[(i + 1) % m];
        if crate::det_math::hypot(x1 - x0, y1 - y0) <= 1e-10 {
            return Err("loft3d 2D section contains duplicate adjacent or closing points".into());
        }
    }
    let area = poly_area_2d(pts_raw);
    if !area.is_finite() || area.abs() <= 1e-12 {
        return Err("loft3d 2D section is degenerate (near-zero area)".into());
    }
    let mut pts = pts_raw.to_vec();
    if area < 0.0 {
        pts.reverse();
    }
    let scale = poly_scale_2d(&pts);
    if poly_has_self_intersection_2d(&pts, (1e-8 * scale).max(1e-12)) {
        return Err("loft3d 2D section self-intersects".into());
    }
    Ok(pts)
}

fn detect_sharp_corners_3d(pts: &[Vec3], crease_angle_deg: f64) -> Vec<usize> {
    let m = pts.len();
    let mut out = Vec::new();
    for i in 0..m {
        let e_in = pts[i] - pts[(i + m - 1) % m];
        let e_out = pts[(i + 1) % m] - pts[i];
        let li = e_in.len();
        let lo = e_out.len();
        if li <= 1e-12 || lo <= 1e-12 {
            continue;
        }
        let dot = (e_in.dot(e_out) / (li * lo)).clamp(-1.0, 1.0);
        let turn_deg = crate::det_math::acos(dot).to_degrees();
        if turn_deg >= crease_angle_deg - 1e-6 {
            out.push(i);
        }
    }
    out
}

pub(crate) fn detect_sharp_corners_2d(pts: &[(f64, f64)], crease_angle_deg: f64) -> Vec<usize> {
    let m = pts.len();
    let mut out = Vec::new();
    for i in 0..m {
        let p_prev = pts[(i + m - 1) % m];
        let p = pts[i];
        let p_next = pts[(i + 1) % m];
        let ax = p.0 - p_prev.0;
        let ay = p.1 - p_prev.1;
        let bx = p_next.0 - p.0;
        let by = p_next.1 - p.1;
        let la = crate::det_math::hypot(ax, ay);
        let lb = crate::det_math::hypot(bx, by);
        if la <= 1e-12 || lb <= 1e-12 {
            continue;
        }
        let dot = ((ax * bx + ay * by) / (la * lb)).clamp(-1.0, 1.0);
        let turn_deg = crate::det_math::acos(dot).to_degrees();
        if turn_deg >= crease_angle_deg - 1e-6 {
            out.push(i);
        }
    }
    out
}

fn span_arc_lengths_3d(pts: &[Vec3], corners: &[usize]) -> Result<(Vec<f64>, f64), String> {
    let m = pts.len();
    for i in 0..m {
        let seg_l = (pts[(i + 1) % m] - pts[i]).len();
        if !seg_l.is_finite() || seg_l <= 1e-10 {
            return Err("loft3d 3D loop contains duplicate adjacent or closing vertices".into());
        }
    }
    let k = corners.len();
    let mut lens = Vec::with_capacity(k);
    let mut total = 0.0f64;
    for c in 0..k {
        let start = corners[c];
        let end = corners[(c + 1) % k];
        let mut idx = start;
        let mut span_l = 0.0f64;
        loop {
            let next = (idx + 1) % m;
            span_l += (pts[next] - pts[idx]).len();
            idx = next;
            if idx == end {
                break;
            }
        }
        lens.push(span_l);
        total += span_l;
    }
    if total <= 1e-9 {
        return Err("loft3d 3D loop has zero perimeter".into());
    }
    Ok((lens, total))
}

pub(crate) fn span_arc_lengths_2d(pts: &[(f64, f64)], corners: &[usize]) -> (Vec<f64>, f64) {
    let m = pts.len();
    let k = corners.len();
    let mut lens = Vec::with_capacity(k);
    let mut total = 0.0f64;
    for c in 0..k {
        let start = corners[c];
        let end = corners[(c + 1) % k];
        let mut idx = start;
        let mut span_l = 0.0f64;
        loop {
            let next = (idx + 1) % m;
            span_l += crate::det_math::hypot(pts[next].0 - pts[idx].0, pts[next].1 - pts[idx].1);
            idx = next;
            if idx == end {
                break;
            }
        }
        lens.push(span_l);
        total += span_l;
    }
    (lens, total.max(1e-12))
}

/// Deterministic Largest-Remainder integer allocation across `mean_fracs` with >= 1 per span.
pub(crate) fn allocate_span_segs(mean_fracs: &[f64], total: usize) -> Vec<usize> {
    let k = mean_fracs.len();
    if k == 0 {
        return Vec::new();
    }
    let mut alloc = vec![1usize; k];
    if total <= k {
        return alloc;
    }
    let rem = total - k;
    let sum: f64 = mean_fracs.iter().copied().sum();
    let mut remainders: Vec<(f64, usize)> = Vec::with_capacity(k);
    let mut used = 0usize;
    for c in 0..k {
        let frac = if sum > 1e-12 {
            mean_fracs[c].max(0.0) / sum
        } else {
            1.0 / (k as f64)
        };
        let exact = (rem as f64) * frac;
        let base = exact.floor() as usize;
        alloc[c] += base;
        used += base;
        remainders.push((exact - (base as f64), c));
    }
    let left = rem.saturating_sub(used);
    remainders.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for i in 0..left {
        alloc[remainders[i % k].1] += 1;
    }
    alloc
}

fn resample_spans_3d(pts: &[Vec3], corners: &[usize], span_segs: &[usize]) -> (Vec<Vec3>, Vec<usize>) {
    let m = pts.len();
    let k = corners.len();
    let total_out: usize = span_segs.iter().sum();
    let mut out = Vec::with_capacity(total_out);
    let mut corner_idx = Vec::with_capacity(k);
    for c in 0..k {
        corner_idx.push(out.len());
        let start = corners[c];
        let end = corners[(c + 1) % k];
        let mut chain = Vec::new();
        let mut cum = Vec::new();
        let mut idx = start;
        chain.push(pts[idx]);
        cum.push(0.0f64);
        loop {
            let next = (idx + 1) % m;
            let last_c = *cum.last().unwrap();
            let d = (pts[next] - pts[idx]).len();
            chain.push(pts[next]);
            cum.push(last_c + d);
            idx = next;
            if idx == end {
                break;
            }
        }
        let span_total = *cum.last().unwrap();
        let n_sub = span_segs[c];
        out.push(chain[0]);
        let mut seg = 0usize;
        let n_edges = chain.len() - 1;
        for s in 1..n_sub {
            let target = span_total * (s as f64) / (n_sub as f64);
            while seg + 1 < n_edges && cum[seg + 1] < target {
                seg += 1;
            }
            let s0 = cum[seg];
            let s1 = cum[seg + 1];
            let t = if s1 - s0 > 1e-12 {
                (target - s0) / (s1 - s0)
            } else {
                0.0
            };
            out.push(chain[seg] * (1.0 - t) + chain[seg + 1] * t);
        }
    }
    (out, corner_idx)
}

pub(crate) fn resample_spans_2d(
    pts: &[(f64, f64)],
    corners: &[usize],
    span_segs: &[usize],
) -> (Vec<(f64, f64)>, Vec<usize>) {
    let m = pts.len();
    let k = corners.len();
    let total_out: usize = span_segs.iter().sum();
    let mut out = Vec::with_capacity(total_out);
    let mut corner_idx = Vec::with_capacity(k);
    for c in 0..k {
        corner_idx.push(out.len());
        let start = corners[c];
        let end = corners[(c + 1) % k];
        let mut chain = Vec::new();
        let mut cum = Vec::new();
        let mut idx = start;
        chain.push(pts[idx]);
        cum.push(0.0f64);
        loop {
            let next = (idx + 1) % m;
            let last_c = *cum.last().unwrap();
            let d = crate::det_math::hypot(pts[next].0 - pts[idx].0, pts[next].1 - pts[idx].1);
            chain.push(pts[next]);
            cum.push(last_c + d);
            idx = next;
            if idx == end {
                break;
            }
        }
        let span_total = *cum.last().unwrap();
        let n_sub = span_segs[c];
        out.push(chain[0]);
        let mut seg = 0usize;
        let n_edges = chain.len() - 1;
        for s in 1..n_sub {
            let target = span_total * (s as f64) / (n_sub as f64);
            while seg + 1 < n_edges && cum[seg + 1] < target {
                seg += 1;
            }
            let s0 = cum[seg];
            let s1 = cum[seg + 1];
            let t = if s1 - s0 > 1e-12 {
                (target - s0) / (s1 - s0)
            } else {
                0.0
            };
            let a = chain[seg];
            let b = chain[seg + 1];
            out.push((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
        }
    }
    (out, corner_idx)
}

pub(crate) fn best_cyclic_shift_2d(prev: &[(f64, f64)], curr: &[(f64, f64)]) -> usize {
    let n = prev.len();
    let mut best_s = 0usize;
    let mut best_cost = f64::INFINITY;
    for s in 0..n {
        let mut cost = 0.0f64;
        for j in 0..n {
            let a = prev[j];
            let b = curr[(j + s) % n];
            let dx = a.0 - b.0;
            let dy = a.1 - b.1;
            cost += dx * dx + dy * dy;
        }
        if cost < best_cost {
            best_cost = cost;
            best_s = s;
        }
    }
    best_s
}

/// Loft framed 2D cross-sections or explicit 3D closed loops with optional sharp-corner pinning
/// (`sharp_corners=true` keeps vertices whose exterior turning angle >= `crease_angle` degrees,
/// allocates remaining `segs` proportionally across spans, and tags longitudinal sharp edges).
pub fn make_loft3d_ex(
    sections: &[Loft3dSectionInput],
    segs: usize,
    closed: bool,
    subdiv: usize,
    sharp_corners: bool,
    crease_angle: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let min_secs = if closed { 3 } else { 2 };
    if sections.len() < min_secs {
        return Err(format!(
            "loft3d requires at least {min_secs} sections (got {})",
            sections.len()
        ));
    }
    if segs < 3 {
        return Err(format!("loft3d requires segs >= 3 (got {segs})"));
    }
    if !crease_angle.is_finite() || !(0.0..=180.0).contains(&crease_angle) {
        return Err(format!(
            "loft3d crease_angle must be finite in 0..=180 (got {crease_angle})"
        ));
    }
    let segs_clamped = segs.clamp(3, 128);
    let subdiv = subdiv.min(16);

    // Shift all 3D coordinates by their centroid so far-origin (>100m) lofting keeps full f64 precision.
    let mut loft_sum = Vec3::ZERO;
    let mut loft_cnt = 0usize;
    for sec in sections {
        match sec {
            Loft3dSectionInput::Loop3d(pts) => {
                for &p in pts {
                    if p.is_finite() {
                        loft_sum += p;
                        loft_cnt += 1;
                    }
                }
            }
            Loft3dSectionInput::Framed2d { frame, .. } => {
                if frame.origin.is_finite() {
                    loft_sum += frame.origin;
                    loft_cnt += 1;
                }
            }
            Loft3dSectionInput::Tangent2d { origin, .. } => {
                if origin.is_finite() {
                    loft_sum += *origin;
                    loft_cnt += 1;
                }
            }
        }
    }
    let loft_origin = if loft_cnt > 0 {
        loft_sum / (loft_cnt as f64)
    } else {
        Vec3::ZERO
    };
    let shifted_sections: Vec<Loft3dSectionInput> = sections
        .iter()
        .map(|s| match s {
            Loft3dSectionInput::Loop3d(pts) => {
                Loft3dSectionInput::Loop3d(pts.iter().map(|&p| p - loft_origin).collect())
            }
            Loft3dSectionInput::Framed2d {
                frame,
                explicit_roll,
                profile,
            } => {
                let mut fr = *frame;
                fr.origin = fr.origin - loft_origin;
                Loft3dSectionInput::Framed2d {
                    frame: fr,
                    explicit_roll: *explicit_roll,
                    profile: profile.clone(),
                }
            }
            Loft3dSectionInput::Tangent2d {
                origin,
                tangent,
                profile,
            } => Loft3dSectionInput::Tangent2d {
                origin: *origin - loft_origin,
                tangent: *tangent,
                profile: profile.clone(),
            },
        })
        .collect();
    let sections = shifted_sections.as_slice();

    let is_3d_mode = matches!(sections[0], Loft3dSectionInput::Loop3d(_));
    let mut rings_3d: Vec<Vec<Vec3>> = Vec::with_capacity(sections.len());
    let mut sharp_col_per_src: Vec<Vec<usize>> = Vec::new();
    let mut eff_segs = segs_clamped;

    if is_3d_mode {
        let mut raw_loops: Vec<Vec<Vec3>> = Vec::with_capacity(sections.len());
        let mut centroids: Vec<Vec3> = Vec::with_capacity(sections.len());
        for sec in sections {
            let Loft3dSectionInput::Loop3d(ref pts) = *sec else {
                return Err("loft3d cannot mix 3D polygon loops with framed 2D sections".into());
            };
            if pts.len() < 3 {
                return Err("loft3d 3D loop requires at least 3 vertices".into());
            }
            if pts.iter().any(|p| !p.is_finite()) {
                return Err("loft3d 3D loop contains non-finite coordinates".into());
            }
            let n = newell_normal_3d(pts);
            if n.len_sq() < 1e-12 {
                return Err("loft3d 3D loop is degenerate (zero Newell normal)".into());
            }
            centroids.push(centroid_3d(pts));
            raw_loops.push(pts.clone());
        }
        let n_sec = raw_loops.len();
        let mut prev_n = Vec3::Z;
        for i in 0..n_sec {
            let spine_t = if closed {
                centroids[(i + 1) % n_sec] - centroids[(i + n_sec - 1) % n_sec]
            } else if i == 0 {
                centroids[1] - centroids[0]
            } else if i + 1 == n_sec {
                centroids[n_sec - 1] - centroids[n_sec - 2]
            } else {
                centroids[i + 1] - centroids[i - 1]
            };
            let ref_dir = if spine_t.len_sq() > 1e-12 {
                spine_t.normalized()
            } else if i > 0 {
                prev_n
            } else {
                newell_normal_3d(&raw_loops[i])
            };
            let mut n_loop = newell_normal_3d(&raw_loops[i]);
            if n_loop.dot(ref_dir) < 0.0 {
                raw_loops[i].reverse();
                n_loop = -n_loop;
            }
            prev_n = n_loop;
        }

        if sharp_corners {
            let mut corners_all: Vec<Vec<usize>> = raw_loops
                .iter()
                .map(|pts| detect_sharp_corners_3d(pts, crease_angle))
                .collect();
            let max_k = corners_all.iter().map(|c| c.len()).max().unwrap_or(0);
            eff_segs = segs_clamped.max(max_k);
            let k0 = corners_all[0].len();
            let uniform_k = k0 >= 1 && corners_all.iter().all(|c| c.len() == k0);
            if uniform_k {
                for i in 1..n_sec {
                    let prev_c: Vec<Vec3> = corners_all[i - 1]
                        .iter()
                        .map(|&idx| raw_loops[i - 1][idx])
                        .collect();
                    let curr_c: Vec<Vec3> = corners_all[i]
                        .iter()
                        .map(|&idx| raw_loops[i][idx])
                        .collect();
                    let sh = best_cyclic_shift_3d(&prev_c, &curr_c);
                    corners_all[i].rotate_left(sh);
                }
                let mut mean_fracs = vec![0.0f64; k0];
                for i in 0..n_sec {
                    let (lens, total) = span_arc_lengths_3d(&raw_loops[i], &corners_all[i])?;
                    for c in 0..k0 {
                        mean_fracs[c] += lens[c] / total;
                    }
                }
                let span_segs = allocate_span_segs(&mean_fracs, eff_segs);
                for i in 0..n_sec {
                    let (resampled, cidx) =
                        resample_spans_3d(&raw_loops[i], &corners_all[i], &span_segs);
                    rings_3d.push(resampled);
                    sharp_col_per_src.push(cidx);
                }
            } else {
                for i in 0..n_sec {
                    let (mut resampled, mut cidx) = if corners_all[i].is_empty() {
                        (resample_closed_3d(&raw_loops[i], eff_segs)?, Vec::new())
                    } else {
                        let (lens, total) = span_arc_lengths_3d(&raw_loops[i], &corners_all[i])?;
                        let fracs: Vec<f64> = lens.into_iter().map(|l| l / total).collect();
                        let span_segs = allocate_span_segs(&fracs, eff_segs);
                        resample_spans_3d(&raw_loops[i], &corners_all[i], &span_segs)
                    };
                    if i > 0 {
                        let sh = best_cyclic_shift_3d(&rings_3d[i - 1], &resampled);
                        resampled.rotate_left(sh);
                        for idx in &mut cidx {
                            *idx = (*idx + eff_segs - sh) % eff_segs;
                        }
                        cidx.sort_unstable();
                    }
                    rings_3d.push(resampled);
                    sharp_col_per_src.push(cidx);
                }
            }
        } else {
            for i in 0..n_sec {
                let mut resampled = resample_closed_3d(&raw_loops[i], eff_segs)?;
                if i > 0 {
                    let shift = best_cyclic_shift_3d(&rings_3d[i - 1], &resampled);
                    resampled.rotate_left(shift);
                }
                rings_3d.push(resampled);
            }
        }
    } else {
        struct FramedSec {
            origin: Vec3,
            u_axis: Vec3,
            v_axis: Vec3,
            scale: f64,
            pts: Vec<(f64, f64)>,
        }
        let mut framed: Vec<FramedSec> = Vec::with_capacity(sections.len());
        let mut prev_u = Vec3::X;
        let mut prev_t = Vec3::Z;
        for (i, sec) in sections.iter().enumerate() {
            let (origin, t_axis, u_axis, v_axis, scale, prof) = match sec {
                Loft3dSectionInput::Framed2d {
                    frame,
                    explicit_roll,
                    profile,
                } => {
                    if !frame.origin.is_finite()
                        || !frame.normal.is_finite()
                        || !frame.tangent.is_finite()
                        || !frame.scale.is_finite()
                        || frame.scale <= 1e-9
                    {
                        return Err("loft3d Frame section must be finite with positive scale".into());
                    }
                    let t_ax = frame.normal.normalized();
                    if t_ax.len_sq() < 1e-12 {
                        return Err("loft3d Frame normal must be non-zero".into());
                    }
                    let u_ax = if *explicit_roll || i == 0 {
                        let proj = frame.tangent - t_ax * frame.tangent.dot(t_ax);
                        if proj.len_sq() > 1e-12 {
                            proj.normalized()
                        } else {
                            initial_normal_for_tangent(t_ax)
                        }
                    } else {
                        transport_normal(prev_u, prev_t, t_ax)
                    };
                    let v_ax = t_ax.cross(u_ax).normalized();
                    (frame.origin, t_ax, u_ax, v_ax, frame.scale, profile)
                }
                Loft3dSectionInput::Tangent2d {
                    origin,
                    tangent,
                    profile,
                } => {
                    if !origin.is_finite() || !tangent.is_finite() {
                        return Err("loft3d section origin and tangent must be finite".into());
                    }
                    let t_ax = tangent.normalized();
                    if t_ax.len_sq() < 1e-12 {
                        return Err("loft3d section tangent must be non-zero".into());
                    }
                    let u_ax = if i == 0 {
                        initial_normal_for_tangent(t_ax)
                    } else {
                        transport_normal(prev_u, prev_t, t_ax)
                    };
                    let v_ax = t_ax.cross(u_ax).normalized();
                    (*origin, t_ax, u_ax, v_ax, 1.0, profile)
                }
                Loft3dSectionInput::Loop3d(_) => {
                    return Err("loft3d cannot mix framed 2D sections with 3D polygon loops".into());
                }
            };
            prev_u = u_axis;
            prev_t = t_axis;
            let pts = validate_2d_section(prof)?;
            framed.push(FramedSec {
                origin,
                u_axis,
                v_axis,
                scale,
                pts,
            });
        }

        if sharp_corners {
            let n_sec = framed.len();
            let mut corners_all: Vec<Vec<usize>> = framed
                .iter()
                .map(|s| detect_sharp_corners_2d(&s.pts, crease_angle))
                .collect();
            let max_k = corners_all.iter().map(|c| c.len()).max().unwrap_or(0);
            eff_segs = segs_clamped.max(max_k);
            let k0 = corners_all[0].len();
            let uniform_k = k0 >= 1 && corners_all.iter().all(|c| c.len() == k0);
            if uniform_k {
                // Anchor corner 0 canonically on section 0 using smallest |atan2(y-cy, x-cx)|.
                let pts0 = &framed[0].pts;
                let (mut cx, mut cy) = (0.0, 0.0);
                for &(x, y) in pts0 {
                    cx += x;
                    cy += y;
                }
                cx /= pts0.len() as f64;
                cy /= pts0.len() as f64;
                let mut best_c = 0usize;
                let mut best_ang = f64::INFINITY;
                for (ci, &vi) in corners_all[0].iter().enumerate() {
                    let (x, y) = pts0[vi];
                    let ang = crate::det_math::atan2(y - cy, x - cx).abs();
                    if ang < best_ang {
                        best_ang = ang;
                        best_c = ci;
                    }
                }
                corners_all[0].rotate_left(best_c);
                for i in 1..n_sec {
                    let prev_c: Vec<(f64, f64)> = corners_all[i - 1]
                        .iter()
                        .map(|&idx| framed[i - 1].pts[idx])
                        .collect();
                    let curr_c: Vec<(f64, f64)> = corners_all[i]
                        .iter()
                        .map(|&idx| framed[i].pts[idx])
                        .collect();
                    let sh = best_cyclic_shift_2d(&prev_c, &curr_c);
                    corners_all[i].rotate_left(sh);
                }
                let mut mean_fracs = vec![0.0f64; k0];
                for i in 0..n_sec {
                    let (lens, total) = span_arc_lengths_2d(&framed[i].pts, &corners_all[i]);
                    for c in 0..k0 {
                        mean_fracs[c] += lens[c] / total;
                    }
                }
                let span_segs = allocate_span_segs(&mean_fracs, eff_segs);
                for i in 0..n_sec {
                    let (local, cidx) =
                        resample_spans_2d(&framed[i].pts, &corners_all[i], &span_segs);
                    let s = &framed[i];
                    let ring: Vec<Vec3> = local
                        .iter()
                        .map(|&(u, v)| s.origin + (s.u_axis * u + s.v_axis * v) * s.scale)
                        .collect();
                    rings_3d.push(ring);
                    sharp_col_per_src.push(cidx);
                }
            } else {
                let mut prev_local_2d: Option<Vec<(f64, f64)>> = None;
                for i in 0..n_sec {
                    let (mut local, mut cidx) = if corners_all[i].is_empty() {
                        (
                            validate_and_resample_2d_local(&framed[i].pts, eff_segs)?,
                            Vec::new(),
                        )
                    } else {
                        let (lens, total) = span_arc_lengths_2d(&framed[i].pts, &corners_all[i]);
                        let fracs: Vec<f64> = lens.into_iter().map(|l| l / total).collect();
                        let span_segs = allocate_span_segs(&fracs, eff_segs);
                        resample_spans_2d(&framed[i].pts, &corners_all[i], &span_segs)
                    };
                    if i == 0 {
                        let (mut cx, mut cy) = (0.0, 0.0);
                        for &(x, y) in &local {
                            cx += x;
                            cy += y;
                        }
                        cx /= eff_segs as f64;
                        cy /= eff_segs as f64;
                        let mut best_k = 0usize;
                        let mut best_ang = f64::INFINITY;
                        for (k, &(x, y)) in local.iter().enumerate() {
                            let ang = crate::det_math::atan2(y - cy, x - cx).abs();
                            if ang < best_ang {
                                best_ang = ang;
                                best_k = k;
                            }
                        }
                        local.rotate_left(best_k);
                        for idx in &mut cidx {
                            *idx = (*idx + eff_segs - best_k) % eff_segs;
                        }
                        cidx.sort_unstable();
                    } else if let Some(ref prev_l) = prev_local_2d {
                        let sh = best_cyclic_shift_2d(prev_l, &local);
                        local.rotate_left(sh);
                        for idx in &mut cidx {
                            *idx = (*idx + eff_segs - sh) % eff_segs;
                        }
                        cidx.sort_unstable();
                    }
                    let s = &framed[i];
                    let ring: Vec<Vec3> = local
                        .iter()
                        .map(|&(u, v)| s.origin + (s.u_axis * u + s.v_axis * v) * s.scale)
                        .collect();
                    prev_local_2d = Some(local);
                    rings_3d.push(ring);
                    sharp_col_per_src.push(cidx);
                }
            }
        } else {
            let mut prev_local_2d: Option<Vec<(f64, f64)>> = None;
            for (i, s) in framed.iter().enumerate() {
                let mut local = validate_and_resample_2d_local(&s.pts, eff_segs)?;
                if i == 0 {
                    let (mut cx, mut cy) = (0.0, 0.0);
                    for &(x, y) in &local {
                        cx += x;
                        cy += y;
                    }
                    cx /= eff_segs as f64;
                    cy /= eff_segs as f64;
                    let mut best_k = 0usize;
                    let mut best_ang = f64::INFINITY;
                    for (k, &(x, y)) in local.iter().enumerate() {
                        let ang = crate::det_math::atan2(y - cy, x - cx).abs();
                        if ang < best_ang {
                            best_ang = ang;
                            best_k = k;
                        }
                    }
                    local.rotate_left(best_k);
                } else if let Some(ref prev_l) = prev_local_2d {
                    let sh = best_cyclic_shift_2d(prev_l, &local);
                    local.rotate_left(sh);
                }
                let ring: Vec<Vec3> = local
                    .iter()
                    .map(|&(u, v)| s.origin + (s.u_axis * u + s.v_axis * v) * s.scale)
                    .collect();
                prev_local_2d = Some(local);
                rings_3d.push(ring);
            }
        }
    }

    let final_rings = catmull_rom_ring_subdiv(rings_3d, closed, subdiv);
    let n_r = final_rings.len();
    let close_shift = if closed {
        best_cyclic_shift_3d(&final_rings[n_r - 1], &final_rings[0])
    } else {
        0
    };

    let mut m = PolyMesh::new();
    let mut ring_ids: Vec<Vec<usize>> = Vec::with_capacity(n_r);
    for ring in &final_rings {
        let mut ids = Vec::with_capacity(eff_segs);
        for &p in ring {
            ids.push(m.add_vert(crate::nature::canon_vec3(p)));
        }
        ring_ids.push(ids);
    }

    let n_spans = if closed { n_r } else { n_r - 1 };
    for r in 0..n_spans {
        let is_wrap = closed && r + 1 == n_r;
        let nr = if is_wrap { 0 } else { r + 1 };
        let sh = if is_wrap { close_shift } else { 0 };
        for j in 0..eff_segs {
            let nj = (j + 1) % eff_segs;
            let jn = (j + sh) % eff_segs;
            let njn = (nj + sh) % eff_segs;
            m.add_face(
                smallvec![ring_ids[r][j], ring_ids[r][nj], ring_ids[nr][njn], ring_ids[nr][jn]],
                op_id,
                Some("loft3d"),
            );
        }
    }

    if !closed {
        let cap_ring = |m: &mut PolyMesh, ids: &[usize], reverse: bool, tag: &str| {
            let mut ordered: Vec<usize> = ids.to_vec();
            if reverse {
                ordered.reverse();
            }
            let pts3: Vec<Vec3> = ordered.iter().map(|&vi| m.verts[vi]).collect();
            let n = newell_normal_3d(&pts3);
            if n.len_sq() < 1e-12 {
                let sv: SmallVec<[usize; 4]> = ordered.into_iter().collect();
                m.add_face(sv, op_id, Some(tag));
                return;
            }
            let u_ax = if n.x.abs() < 0.9 {
                n.cross(Vec3::X).normalized()
            } else {
                n.cross(Vec3::Y).normalized()
            };
            let v_ax = n.cross(u_ax).normalized();
            let origin = pts3[0];
            let p2: Vec<(f64, f64)> = pts3
                .iter()
                .map(|&p| {
                    let d = p - origin;
                    (d.dot(u_ax), d.dot(v_ax))
                })
                .collect();
            for tri in ear_clip_2d(&p2, &ordered) {
                m.add_face(SmallVec::from_slice(&tri), op_id, Some(tag));
            }
        };
        cap_ring(&mut m, &ring_ids[0], true, "cap_start");
        cap_ring(&mut m, &ring_ids[n_r - 1], false, "cap_end");
    }

    m.ensure_outward_winding();
    if sharp_corners && sharp_col_per_src.iter().any(|c| !c.is_empty()) {
        m.set_crease_angle(Some(crease_angle), true);
        let step = subdiv + 1;
        let n_src = sharp_col_per_src.len();
        for r in 0..n_spans {
            let is_wrap = closed && r + 1 == n_r;
            let nr = if is_wrap { 0 } else { r + 1 };
            let sh = if is_wrap { close_shift } else { 0 };
            let src_r = (r / step).min(n_src - 1);
            let src_nr = if is_wrap {
                0
            } else {
                ((r / step) + 1).min(n_src - 1)
            };
            let c_r = &sharp_col_per_src[src_r];
            let c_nr = &sharp_col_per_src[src_nr];
            for &cj in c_r {
                if cj < eff_segs {
                    let cjn = (cj + sh) % eff_segs;
                    m.sharp_edges
                        .push(crate::mesh::edge_key(ring_ids[r][cj], ring_ids[nr][cjn]));
                }
            }
            for &cjn in c_nr {
                if cjn < eff_segs {
                    let cj = (cjn + eff_segs - sh) % eff_segs;
                    m.sharp_edges
                        .push(crate::mesh::edge_key(ring_ids[r][cj], ring_ids[nr][cjn]));
                }
            }
        }
        m.sharp_edges.sort_unstable();
        m.sharp_edges.dedup();
    }
    if loft_origin.len_sq() > 0.0 {
        for v in &mut m.verts {
            *v = crate::nature::canon_vec3(*v + loft_origin);
        }
    }
    Ok(m)
}

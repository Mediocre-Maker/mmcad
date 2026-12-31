//! Clean-room concavity-driven plane-splitting Approximate Convex Decomposition (ACD)
//! with watertight cross-section capping (hole bridging + ear clipping) and scene embedding.

use crate::hull::{convex_hull_points, downsample_convex_hull};
use crate::math::{canon_f64, mesh_content_hash, Aabb, Vec3};
use crate::repair::{repair_mesh, RepairConfig};
use crate::topology::{
    analyze_manifold, check_convexity, compact_vertices, edge_key, face_unit_normal,
    split_connected_shells, ConvexityReport,
};
use mmcad_ir::{
    extras_get, extras_insert, IrExtraVal, IrFace, IrMaterial, IrMesh, IrNode, IrScene, IrTransform,
};
use std::collections::{BTreeMap, BTreeSet};

/// Configuration for [`decompose_convex`].
#[derive(Debug, Clone, PartialEq)]
pub struct AcdConfig {
    /// Maximum number of output convex collision hulls (`>= 1`).
    pub max_hulls: usize,
    /// Normalized concavity stopping threshold relative to root bounding diagonal (`>= 0.0`).
    pub concavity: f64,
    /// Maximum vertex count per output convex hull (`>= 4`).
    pub max_vertices_per_hull: usize,
    /// Deterministic node name prefix for generated colliders (e.g. `"collider_"`).
    pub collider_prefix: String,
}

impl Default for AcdConfig {
    fn default() -> Self {
        Self {
            max_hulls: 16,
            concavity: 0.05,
            max_vertices_per_hull: 64,
            collider_prefix: "collider_".to_string(),
        }
    }
}

/// Verified convex collision hull piece produced by [`decompose_convex`].
#[derive(Debug, Clone)]
pub struct HullPiece {
    pub index: usize,
    pub name: String,
    pub mesh: IrMesh,
    pub verts: usize,
    pub tris: usize,
    pub volume: f64,
    pub convexity: ConvexityReport,
    pub content_hash: String,
}

/// Aggregate report returned by [`decompose_convex`].
#[derive(Debug, Clone)]
pub struct AcdReport {
    pub hulls: Vec<HullPiece>,
    pub source_verts: usize,
    pub source_tris: usize,
    pub source_volume: f64,
    pub convex_hull_volume: f64,
    pub total_hull_volume: f64,
    pub max_final_concavity: f64,
    pub all_convex_valid: bool,
}

#[derive(Debug, Clone)]
struct WorkPiece {
    mesh: IrMesh,
    hull: IrMesh,
    hull_vol: f64,
    concavity: f64,
    max_surf_dist: f64,
    deepest_pt: Vec3,
    aabb: Aabb,
}

#[derive(Debug, Clone, Copy)]
struct Plane {
    n: Vec3,
    d: f64,
    is_reflex: bool,
}

fn hull_planes(hull: &IrMesh) -> Vec<(Vec3, f64)> {
    let mut planes = Vec::with_capacity(hull.faces.len());
    for f in &hull.faces {
        let n = face_unit_normal(&hull.verts, &f.verts);
        if n.len_sq() > 0.5 {
            let p0 = Vec3::from_array(hull.verts[f.verts[0]]);
            planes.push((n, -n.dot(p0)));
        }
    }
    planes
}

/// Distance from a point inside (or on) convex hull `planes` to the nearest hull face.
fn point_depth_in_hull(p: Vec3, planes: &[(Vec3, f64)]) -> f64 {
    let mut min_depth = f64::INFINITY;
    for &(n, d) in planes {
        let signed = n.dot(p) + d;
        // Negative signed distance means inside the outward-wound hull.
        let depth = (-signed).max(0.0);
        if depth < min_depth {
            min_depth = depth;
        }
    }
    if min_depth.is_finite() {
        min_depth
    } else {
        0.0
    }
}

fn evaluate_piece(mesh: IrMesh, root_diag: f64) -> Result<WorkPiece, String> {
    let diag_m = analyze_manifold(&mesh);
    let hull = convex_hull_points(&mesh.verts)?;
    let hull_diag = analyze_manifold(&hull);
    let hull_vol = hull_diag.signed_volume.max(0.0);
    let is_closed_solid = diag_m.watertight && diag_m.signed_volume > 1e-12;
    let piece_vol = if is_closed_solid {
        diag_m.signed_volume.max(0.0)
    } else {
        0.0
    };
    let planes = hull_planes(&hull);

    let mut max_surf = 0.0f64;
    let mut deepest_pt = Vec3::from_array(diag_m.bbox_min);
    for &v in &mesh.verts {
        let p = Vec3::from_array(v);
        let depth = point_depth_in_hull(p, &planes);
        if depth > max_surf {
            max_surf = depth;
            deepest_pt = p;
        }
    }
    for f in &mesh.faces {
        if f.verts.len() >= 3 {
            let p0 = Vec3::from_array(mesh.verts[f.verts[0]]);
            let p1 = Vec3::from_array(mesh.verts[f.verts[1]]);
            let p2 = Vec3::from_array(mesh.verts[f.verts[2]]);
            let c = (p0 + p1 + p2) * (1.0 / 3.0);
            let depth = point_depth_in_hull(c, &planes);
            if depth > max_surf {
                max_surf = depth;
                deepest_pt = c;
            }
        }
    }

    let surf_norm = max_surf / root_diag.max(1e-9);
    let concavity = if is_closed_solid {
        let dead_vol = (hull_vol - piece_vol).max(0.0);
        let vol_norm = dead_vol.cbrt() / root_diag.max(1e-9);
        surf_norm.max(vol_norm)
    } else {
        surf_norm
    };

    let aabb = Aabb {
        min: Vec3::from_array(diag_m.bbox_min),
        max: Vec3::from_array(diag_m.bbox_max),
    };
    Ok(WorkPiece {
        mesh,
        hull,
        hull_vol,
        concavity: canon_f64(concavity),
        max_surf_dist: canon_f64(max_surf),
        deepest_pt,
        aabb,
    })
}

fn plane_quant_key(n: Vec3, d: f64, diag: f64) -> (i64, i64, i64, i64) {
    // Canonicalize normal sign so (n, d) and (-n, -d) deduplicate together.
    let (cn, cd) = if n.x < -1e-6
        || (n.x.abs() <= 1e-6 && n.y < -1e-6)
        || (n.x.abs() <= 1e-6 && n.y.abs() <= 1e-6 && n.z < -1e-6)
    {
        (-n, -d)
    } else {
        (n, d)
    };
    let s = 1000.0;
    let ds = 200.0 / diag.max(1e-9);
    (
        (cn.x * s).round() as i64,
        (cn.y * s).round() as i64,
        (cn.z * s).round() as i64,
        (cd * ds).round() as i64,
    )
}

fn collect_candidate_planes(piece: &WorkPiece) -> Vec<Plane> {
    let diag = piece.aabb.diag().max(1e-9);
    let mut seen: BTreeSet<(i64, i64, i64, i64)> = BTreeSet::new();
    let mut planes: Vec<Plane> = Vec::new();

    // 1. Reflex-edge incident face planes ranked by total reflex edge length.
    let mut edge_inc: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
    for (fi, f) in piece.mesh.faces.iter().enumerate() {
        for k in 0..3 {
            let u = f.verts[k];
            let v = f.verts[(k + 1) % 3];
            let opp = f.verts[(k + 2) % 3];
            edge_inc.entry(edge_key(u, v)).or_default().push((fi, opp));
        }
    }
    let f_normals: Vec<Vec3> = piece
        .mesh
        .faces
        .iter()
        .map(|f| face_unit_normal(&piece.mesh.verts, &f.verts))
        .collect();

    type PlaneKey = (i64, i64, i64, i64);
    let mut reflex_accum: BTreeMap<PlaneKey, (f64, Vec3, f64)> = BTreeMap::new();
    let reflex_eps = 1e-6 * diag;
    for (&(u, v), inc) in &edge_inc {
        if inc.len() != 2 {
            continue;
        }
        let (f0, opp0) = inc[0];
        let (f1, opp1) = inc[1];
        let pu = Vec3::from_array(piece.mesh.verts[u]);
        let pv = Vec3::from_array(piece.mesh.verts[v]);
        let p_opp1 = Vec3::from_array(piece.mesh.verts[opp1]);
        let p_opp0 = Vec3::from_array(piece.mesh.verts[opp0]);
        let n0 = f_normals[f0];
        let n1 = f_normals[f1];
        if n0.len_sq() < 0.5 || n1.len_sq() < 0.5 {
            continue;
        }
        // On a convex edge, the opposite vertex lies strictly behind the adjacent face plane.
        // On a reflex (concave) edge, it lies strictly in front (> 0).
        if (p_opp1 - pu).dot(n0) > reflex_eps || (p_opp0 - pu).dot(n1) > reflex_eps {
            let elen = pu.dist(pv);
            for n in [n0, n1] {
                let d = -n.dot(pu);
                let key = plane_quant_key(n, d, diag);
                let entry = reflex_accum.entry(key).or_insert((0.0, n, d));
                entry.0 += elen;
            }
        }
    }
    let mut ranked_reflex: Vec<(PlaneKey, f64, Vec3, f64)> = reflex_accum
        .into_iter()
        .map(|(k, (len, n, d))| (k, len, n, d))
        .collect();
    ranked_reflex.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (key, _, n, d) in ranked_reflex.into_iter().take(24) {
        if seen.insert(key) {
            planes.push(Plane {
                n,
                d,
                is_reflex: true,
            });
        }
    }

    // 2. Axis-aligned planes at 25%, 50%, 75% across the piece AABB.
    let sz = piece.aabb.size();
    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
    for (ax_i, &n) in axes.iter().enumerate() {
        for frac in [0.25, 0.5, 0.75] {
            let coord = piece.aabb.min.component(ax_i) + sz.component(ax_i) * frac;
            let d = -coord;
            let key = plane_quant_key(n, d, diag);
            if seen.insert(key) {
                planes.push(Plane {
                    n,
                    d,
                    is_reflex: false,
                });
            }
        }
    }

    // 3. Three axis-aligned planes through the deepest concavity point.
    if piece.max_surf_dist > 1e-6 * diag {
        for &n in &axes {
            let d = -n.dot(piece.deepest_pt);
            let key = plane_quant_key(n, d, diag);
            if seen.insert(key) {
                planes.push(Plane {
                    n,
                    d,
                    is_reflex: true,
                });
            }
        }
    }

    planes
}

// --- 2D Polygon helpers for watertight plane capping ---

fn poly_area_2d(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

fn cross_2d(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn convex_hull_2d_area(mut pts: Vec<[f64; 2]>) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-11 && (a[1] - b[1]).abs() < 1e-11);
    if pts.len() < 3 {
        return 0.0;
    }
    let mut lower: Vec<[f64; 2]> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross_2d(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0
        {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<[f64; 2]> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross_2d(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0
        {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    poly_area_2d(&lower).abs()
}

fn point_in_poly_2d(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        if ((pi[1] > p[1]) != (pj[1] > p[1]))
            && (p[0] < (pj[0] - pi[0]) * (p[1] - pi[1]) / (pj[1] - pi[1]) + pi[0])
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let c1 = cross_2d(a, b, p);
    let c2 = cross_2d(b, c, p);
    let c3 = cross_2d(c, a, p);
    c1 >= -1e-12 && c2 >= -1e-12 && c3 >= -1e-12
}

/// Clean-room ear-clipping triangulation of a CCW simple 2D polygon.
/// Returns index triples referring into `poly_verts`.
fn ear_clip_ccw(poly_verts: &[usize], coords: &[[f64; 2]], min_cross: f64) -> Vec<[usize; 3]> {
    let mut rem: Vec<usize> = poly_verts.to_vec();
    let mut tris = Vec::new();
    let mut guard = rem.len().saturating_mul(rem.len()).saturating_add(16);
    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let n = rem.len();
        let mut clipped = false;
        for i in 0..n {
            let prev = rem[(i + n - 1) % n];
            let curr = rem[i];
            let next = rem[(i + 1) % n];
            let a = coords[prev];
            let b = coords[curr];
            let c = coords[next];
            if cross_2d(a, b, c) <= min_cross {
                continue;
            }
            let mut blocked = false;
            for (j, &vi) in rem.iter().enumerate() {
                if j == (i + n - 1) % n || j == i || j == (i + 1) % n {
                    continue;
                }
                if vi == prev || vi == curr || vi == next {
                    continue;
                }
                if point_in_tri_2d(coords[vi], a, b, c) {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                tris.push([prev, curr, next]);
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback: strip any near-collinear vertex or accept least-negative ear.
            let mut best_i = 0usize;
            let mut best_c = f64::NEG_INFINITY;
            for i in 0..rem.len() {
                let prev = rem[(i + rem.len() - 1) % rem.len()];
                let curr = rem[i];
                let next = rem[(i + 1) % rem.len()];
                let c = cross_2d(coords[prev], coords[curr], coords[next]);
                if c > best_c {
                    best_c = c;
                    best_i = i;
                }
            }
            let prev = rem[(best_i + rem.len() - 1) % rem.len()];
            let curr = rem[best_i];
            let next = rem[(best_i + 1) % rem.len()];
            if prev != curr && curr != next && next != prev {
                tris.push([prev, curr, next]);
            }
            rem.remove(best_i);
        }
    }
    if rem.len() == 3 && rem[0] != rem[1] && rem[1] != rem[2] && rem[2] != rem[0] {
        tris.push([rem[0], rem[1], rem[2]]);
    }
    tris
}

/// Chain directed cut edges `(a -> b)` into closed vertex index loops.
fn chain_cut_loops(edges: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &(a, b) in edges {
        if a != b {
            adj.entry(a).or_default().push(b);
        }
    }
    let mut loops: Vec<Vec<usize>> = Vec::new();
    let keys: Vec<usize> = adj.keys().copied().collect();
    for start in keys {
        loop {
            let next_opt = adj.get_mut(&start).and_then(|v| {
                if v.is_empty() {
                    None
                } else {
                    Some(v.remove(0))
                }
            });
            let Some(mut cur) = next_opt else { break };
            let mut lp = vec![start];
            let mut guard = edges.len() + 4;
            while cur != start && guard > 0 {
                guard -= 1;
                lp.push(cur);
                let nxt = adj.get_mut(&cur).and_then(|v| {
                    if v.is_empty() {
                        None
                    } else {
                        Some(v.remove(0))
                    }
                });
                match nxt {
                    Some(n) => cur = n,
                    None => break,
                }
            }
            if cur == start && lp.len() >= 3 {
                loops.push(lp);
            }
        }
    }
    loops
}

fn seg_intersect_ray_right(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> Option<f64> {
    if (a[1] <= p[1] && b[1] <= p[1]) || (a[1] > p[1] && b[1] > p[1]) {
        return None;
    }
    let dy = b[1] - a[1];
    if dy.abs() < 1e-18 {
        return None;
    }
    let t = (p[1] - a[1]) / dy;
    let ix = a[0] + t * (b[0] - a[0]);
    if ix >= p[0] - 1e-12 {
        Some(ix)
    } else {
        None
    }
}

/// Bridge one CW hole loop into a CCW outer loop using the rightmost hole vertex.
fn bridge_hole_into_outer(
    outer: &mut Vec<usize>,
    hole: &[usize],
    coords: &[[f64; 2]],
) {
    // Pick rightmost hole vertex (max x, then min y for determinism).
    let mut hi_pos = 0usize;
    let mut max_x = coords[hole[0]][0];
    let mut min_y = coords[hole[0]][1];
    for (idx, &vi) in hole.iter().enumerate().skip(1) {
        let p = coords[vi];
        if p[0] > max_x + 1e-12 || ((p[0] - max_x).abs() <= 1e-12 && p[1] < min_y) {
            max_x = p[0];
            min_y = p[1];
            hi_pos = idx;
        }
    }
    let m = coords[hole[hi_pos]];
    let n = outer.len();

    // Cast +X ray from m to find closest intersection with outer boundary.
    let mut best_x = f64::INFINITY;
    let mut best_edge = 0usize;
    let mut best_end = outer[0];
    for i in 0..n {
        let a_id = outer[i];
        let b_id = outer[(i + 1) % n];
        if let Some(ix) = seg_intersect_ray_right(m, coords[a_id], coords[b_id]) {
            if ix < best_x {
                best_x = ix;
                best_edge = i;
                best_end = if coords[a_id][0] >= coords[b_id][0] {
                    a_id
                } else {
                    b_id
                };
            }
        }
    }
    let p_target = if best_x.is_finite() {
        [best_x, m[1]]
    } else {
        coords[outer[0]]
    };

    // Standard Eberly bridge selection: check if any reflex vertex of outer falls inside triangle (m, p_target, best_end).
    let mut bridge_outer_idx = outer
        .iter()
        .position(|&vi| vi == best_end)
        .unwrap_or(best_edge);
    let mut best_angle = f64::INFINITY;
    for (i, &vi) in outer.iter().enumerate() {
        let p = coords[vi];
        if p[0] < m[0] - 1e-12 {
            continue;
        }
        let tri_ok = if (p_target[0] - coords[best_end][0]).abs() < 1e-12
            && (p_target[1] - coords[best_end][1]).abs() < 1e-12
        {
            false
        } else {
            let area = cross_2d(m, p_target, coords[best_end]);
            if area > 0.0 {
                point_in_tri_2d(p, m, p_target, coords[best_end])
            } else {
                point_in_tri_2d(p, m, coords[best_end], p_target)
            }
        };
        if tri_ok || !best_x.is_finite() {
            let dx = (p[0] - m[0]).max(0.0);
            let dy = (p[1] - m[1]).abs();
            let ratio = dy / (dx + 1e-18);
            if ratio < best_angle {
                best_angle = ratio;
                bridge_outer_idx = i;
            }
        }
    }

    // Splice hole loop into outer loop at bridge_outer_idx <-> hi_pos.
    let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
    for (i, &vi) in outer.iter().enumerate() {
        merged.push(vi);
        if i == bridge_outer_idx {
            for k in 0..hole.len() {
                merged.push(hole[(hi_pos + k) % hole.len()]);
            }
            merged.push(hole[hi_pos]);
            merged.push(vi);
        }
    }
    *outer = merged;
}

/// Triangulate closed cut loops (with nested hole support) into CCW triangles
/// (normal `+plane.n`). Returns `(tris_ccw, cut_2d_area, cut_2d_concavity_area, outer_loop_count)`.
fn triangulate_cut_section(
    cut_edges_ccw: &[(usize, usize)],
    verts: &[[f64; 3]],
    plane: Plane,
    diag: f64,
) -> (Vec<[usize; 3]>, f64, f64, usize) {
    let area_eps = (1e-14 * diag * diag).clamp(1e-30, 1e-14);
    let loops = chain_cut_loops(cut_edges_ccw);
    if loops.is_empty() {
        return (Vec::new(), 0.0, 0.0, 0);
    }
    let (e1, e2) = plane.n.orthonormal_basis();
    let mut used_ids: Vec<usize> = Vec::new();
    for lp in &loops {
        used_ids.extend_from_slice(lp);
    }
    used_ids.sort_unstable();
    used_ids.dedup();
    let mut id_to_local: BTreeMap<usize, usize> = BTreeMap::new();
    let mut coords: Vec<[f64; 2]> = Vec::with_capacity(used_ids.len());
    for (li, &vid) in used_ids.iter().enumerate() {
        let p = Vec3::from_array(verts[vid]);
        id_to_local.insert(vid, li);
        coords.push([p.dot(e1), p.dot(e2)]);
    }

    let mut outers: Vec<(f64, Vec<usize>, Vec<[f64; 2]>)> = Vec::new();
    let mut holes: Vec<(f64, Vec<usize>, Vec<[f64; 2]>)> = Vec::new();
    for lp in loops {
        let local_lp: Vec<usize> = lp.iter().map(|v| id_to_local[v]).collect();
        let poly_2d: Vec<[f64; 2]> = local_lp.iter().map(|&li| coords[li]).collect();
        let area = poly_area_2d(&poly_2d);
        if area.abs() <= area_eps {
            continue;
        }
        if area > 0.0 {
            outers.push((area, local_lp, poly_2d));
        } else {
            holes.push((area, local_lp, poly_2d));
        }
    }

    let outer_loop_count = outers.len();
    let section_area: f64 = outers.iter().map(|o| o.0).sum::<f64>()
        + holes.iter().map(|h| h.0).sum::<f64>();
    let hull2d_area = convex_hull_2d_area(coords.clone());
    let concavity_area = (hull2d_area - section_area.max(0.0)).max(0.0);

    // Sort holes rightmost-first so bridges never intersect earlier bridges.
    holes.sort_by(|a, b| {
        let amx = a.2.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        let bmx = b.2.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        bmx.total_cmp(&amx)
    });
    // Sort outers smallest-area first so holes attach to their immediate enclosing outer loop.
    outers.sort_by(|a, b| a.0.total_cmp(&b.0));

    for (_, hole_lp, hole_2d) in holes {
        let probe = hole_2d[0];
        if let Some((_, outer_lp, _)) = outers
            .iter_mut()
            .find(|(_, _, outer_2d)| point_in_poly_2d(probe, outer_2d))
        {
            bridge_hole_into_outer(outer_lp, &hole_lp, &coords);
        }
    }

    let mut tris_ccw: Vec<[usize; 3]> = Vec::new();
    for (_, outer_lp, _) in outers {
        for [a, b, c] in ear_clip_ccw(&outer_lp, &coords, area_eps) {
            tris_ccw.push([used_ids[a], used_ids[b], used_ids[c]]);
        }
    }
    (tris_ccw, section_area.max(0.0), concavity_area, outer_loop_count)
}

/// Result of slicing a mesh by a plane.
struct SplitResult {
    pos: IrMesh,
    neg: IrMesh,
    cut_area: f64,
    cut_concavity_area: f64,
    outer_loop_count: usize,
}

fn push_tri(faces: &mut Vec<IrFace>, a: usize, b: usize, c: usize, mat_id: u16) {
    if a != b && b != c && c != a {
        faces.push(IrFace {
            verts: vec![a, b, c],
            lineage: 0,
            op_id: 0,
            tags: Vec::new(),
            mat_id,
            crease_encode: 0,
            weighted_flag: 0,
            part_group: 0,
            slot: None,
            uvs: Vec::new(),
            uvs2: Vec::new(),
            normals: Vec::new(),
            colors: Vec::new(),
        });
    }
}

/// Collect reversed boundary half-edges `(b -> a)` on `faces` whose both endpoints lie on `plane`.
fn collect_plane_boundary_edges(
    faces: &[IrFace],
    verts: &[[f64; 3]],
    plane: Plane,
    eps: f64,
) -> Vec<(usize, usize)> {
    let mut directed: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for f in faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                *directed.entry((u, v)).or_insert(0) += 1;
            }
        }
    }
    let mut out = Vec::new();
    for &(u, v) in directed.keys() {
        if directed.contains_key(&(v, u)) {
            continue;
        }
        let du = (plane.n.dot(Vec3::from_array(verts[u])) + plane.d).abs();
        let dv = (plane.n.dot(Vec3::from_array(verts[v])) + plane.d).abs();
        if du <= eps && dv <= eps {
            // Reversed boundary half-edge seals the open cross-section loop with outward winding.
            out.push((v, u));
        }
    }
    out
}

/// Clip a watertight mesh against `plane`, capping both resulting halves independently from their
/// exact on-plane boundary loops (supporting coplanar reflex faces, holes, and multiple cut loops).
fn clip_mesh_by_plane(mesh: &IrMesh, plane: Plane, diag: f64) -> Option<SplitResult> {
    let eps = 1e-8 * diag.max(1e-9);
    let dists: Vec<f64> = mesh
        .verts
        .iter()
        .map(|&v| {
            let d = plane.n.dot(Vec3::from_array(v)) + plane.d;
            if d.abs() <= eps {
                0.0
            } else {
                d
            }
        })
        .collect();
    let has_pos = dists.iter().any(|&d| d > eps);
    let has_neg = dists.iter().any(|&d| d < -eps);
    if !has_pos || !has_neg {
        return None;
    }

    let mut pos_verts = mesh.verts.clone();
    let mut neg_verts = mesh.verts.clone();
    let mut edge_split_pos: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut edge_split_neg: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut pos_faces: Vec<IrFace> = Vec::with_capacity(mesh.faces.len());
    let mut neg_faces: Vec<IrFace> = Vec::with_capacity(mesh.faces.len());

    let mut get_split = |a: usize, b: usize| -> (usize, usize) {
        let ek = edge_key(a, b);
        if let (Some(&sp), Some(&sn)) = (edge_split_pos.get(&ek), edge_split_neg.get(&ek)) {
            return (sp, sn);
        }
        let pa = Vec3::from_array(mesh.verts[ek.0]);
        let pb = Vec3::from_array(mesh.verts[ek.1]);
        let da = dists[ek.0];
        let db = dists[ek.1];
        let t = (da / (da - db)).clamp(0.0, 1.0);
        let p = pa + (pb - pa) * t;
        let arr = p.to_array();
        let sp = pos_verts.len();
        pos_verts.push(arr);
        let sn = neg_verts.len();
        neg_verts.push(arr);
        edge_split_pos.insert(ek, sp);
        edge_split_neg.insert(ek, sn);
        (sp, sn)
    };

    for f in &mesh.faces {
        let [v0, v1, v2] = [f.verts[0], f.verts[1], f.verts[2]];
        let d = [dists[v0], dists[v1], dists[v2]];
        let s = [
            if d[0] > 0.0 { 1i8 } else if d[0] < 0.0 { -1 } else { 0 },
            if d[1] > 0.0 { 1i8 } else if d[1] < 0.0 { -1 } else { 0 },
            if d[2] > 0.0 { 1i8 } else if d[2] < 0.0 { -1 } else { 0 },
        ];
        let n_pos = s.iter().filter(|&&x| x > 0).count();
        let n_neg = s.iter().filter(|&&x| x < 0).count();

        if n_neg == 0 && n_pos > 0 {
            push_tri(&mut pos_faces, v0, v1, v2, f.mat_id);
        } else if n_pos == 0 && n_neg > 0 {
            push_tri(&mut neg_faces, v0, v1, v2, f.mat_id);
        } else if n_pos == 0 && n_neg == 0 {
            // Coplanar face on the cut plane: keep on the side matching its outward normal.
            let fnrm = face_unit_normal(&mesh.verts, &f.verts);
            if fnrm.dot(plane.n) >= 0.0 {
                push_tri(&mut neg_faces, v0, v1, v2, f.mat_id);
            } else {
                push_tri(&mut pos_faces, v0, v1, v2, f.mat_id);
            }
        } else if n_pos == 1 && n_neg == 1 {
            let z_idx = s.iter().position(|&x| x == 0).unwrap();
            let a = f.verts[z_idx];
            let b = f.verts[(z_idx + 1) % 3];
            let c = f.verts[(z_idx + 2) % 3];
            let (sp, sn) = get_split(b, c);
            if s[(z_idx + 1) % 3] > 0 {
                push_tri(&mut pos_faces, a, b, sp, f.mat_id);
                push_tri(&mut neg_faces, a, sn, c, f.mat_id);
            } else {
                push_tri(&mut neg_faces, a, b, sn, f.mat_id);
                push_tri(&mut pos_faces, a, sp, c, f.mat_id);
            }
        } else {
            let solo_sign = if n_pos == 1 { 1i8 } else { -1i8 };
            let solo_idx = s.iter().position(|&x| x == solo_sign).unwrap();
            let a = f.verts[solo_idx];
            let b = f.verts[(solo_idx + 1) % 3];
            let c = f.verts[(solo_idx + 2) % 3];
            let (sp1, sn1) = get_split(a, b);
            let (sp2, sn2) = get_split(a, c);
            if solo_sign > 0 {
                push_tri(&mut pos_faces, a, sp1, sp2, f.mat_id);
                push_tri(&mut neg_faces, sn1, b, c, f.mat_id);
                push_tri(&mut neg_faces, sn1, c, sn2, f.mat_id);
            } else {
                push_tri(&mut neg_faces, a, sn1, sn2, f.mat_id);
                push_tri(&mut pos_faces, sp1, b, c, f.mat_id);
                push_tri(&mut pos_faces, sp1, c, sp2, f.mat_id);
            }
        }
    }

    if pos_faces.is_empty() || neg_faces.is_empty() {
        return None;
    }

    let cap_eps = 1e-6 * diag.max(1e-9);
    // Cap M- (normal +plane.n -> CCW in e1, e2).
    let neg_edges = collect_plane_boundary_edges(&neg_faces, &neg_verts, plane, cap_eps);
    let (neg_cap_tris, neg_area, neg_conc_area, neg_outers) =
        triangulate_cut_section(&neg_edges, &neg_verts, plane, diag);
    for [a, b, c] in neg_cap_tris {
        push_tri(&mut neg_faces, a, b, c, 0);
    }

    // Cap M+ (normal -plane.n -> CCW in inverted plane basis).
    let inv_plane = Plane {
        n: -plane.n,
        d: -plane.d,
        is_reflex: plane.is_reflex,
    };
    let pos_edges = collect_plane_boundary_edges(&pos_faces, &pos_verts, inv_plane, cap_eps);
    let (pos_cap_tris, pos_area, pos_conc_area, pos_outers) =
        triangulate_cut_section(&pos_edges, &pos_verts, inv_plane, diag);
    for [a, b, c] in pos_cap_tris {
        push_tri(&mut pos_faces, a, b, c, 0);
    }

    let mut pos_mesh = IrMesh {
        verts: pos_verts,
        faces: pos_faces,
        ..IrMesh::default()
    };
    let mut neg_mesh = IrMesh {
        verts: neg_verts,
        faces: neg_faces,
        ..IrMesh::default()
    };
    compact_vertices(&mut pos_mesh);
    compact_vertices(&mut neg_mesh);

    if pos_mesh.faces.len() < 4 || neg_mesh.faces.len() < 4 {
        return None;
    }

    // Light repair to weld any tiny numerical seam along the cut plane.
    let rep_cfg = RepairConfig {
        weld_eps: 1e-7 * diag.max(1e-9),
        min_area: (1e-13 * diag * diag).max(1e-30),
        dedup_faces: true,
        fix_non_manifold: true,
        fix_winding: true,
    };
    let pos_ok = repair_mesh(&pos_mesh, &rep_cfg).ok()?.mesh;
    let neg_ok = repair_mesh(&neg_mesh, &rep_cfg).ok()?.mesh;
    if pos_ok.faces.len() < 4 || neg_ok.faces.len() < 4 {
        return None;
    }

    Some(SplitResult {
        pos: pos_ok,
        neg: neg_ok,
        cut_area: neg_area.max(pos_area),
        cut_concavity_area: neg_conc_area.max(pos_conc_area),
        outer_loop_count: neg_outers.max(pos_outers),
    })
}

fn debug_collider_material(idx: usize) -> IrMaterial {
    const PALETTE: &[[f32; 3]] = &[
        [0.18, 0.72, 0.48],
        [0.24, 0.56, 0.88],
        [0.90, 0.56, 0.16],
        [0.74, 0.34, 0.84],
        [0.16, 0.76, 0.80],
        [0.86, 0.32, 0.42],
    ];
    let c = PALETTE[idx % PALETTE.len()];
    IrMaterial {
        name: format!("collider_mat_{idx}"),
        base_color: [c[0], c[1], c[2], 0.35],
        metallic: 0.0,
        roughness: 0.6,
        extras: Vec::new(),
    }
}

/// Perform clean-room concavity-driven Approximate Convex Decomposition on an [`IrMesh`].
/// Every returned [`HullPiece`] is verified watertight, manifold, outward-oriented, and convex.
pub fn decompose_convex(mesh: &IrMesh, cfg: &AcdConfig) -> Result<AcdReport, String> {
    mesh.validate()?;
    if cfg.max_hulls == 0 {
        return Err("mmcad-mesh hulls: max_hulls must be >= 1".to_string());
    }
    if !cfg.concavity.is_finite() || cfg.concavity < 0.0 {
        return Err(format!(
            "mmcad-mesh hulls: concavity must be finite and >= 0 (got {})",
            cfg.concavity
        ));
    }
    if cfg.max_vertices_per_hull < 4 {
        return Err(format!(
            "mmcad-mesh hulls: max_vertices_per_hull must be >= 4 (got {})",
            cfg.max_vertices_per_hull
        ));
    }
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("mmcad-mesh hulls: input mesh is empty".to_string());
    }

    let pts: Vec<Vec3> = mesh.verts.iter().map(|&v| Vec3::from_array(v)).collect();
    let root_diag = Aabb::from_points(&pts).map_or(1.0, |bb| bb.diag().max(1e-9));

    let rep_cfg = RepairConfig {
        weld_eps: 1e-6 * root_diag,
        min_area: 1e-13 * root_diag * root_diag,
        dedup_faces: true,
        fix_non_manifold: true,
        fix_winding: true,
    };
    let repaired = repair_mesh(mesh, &rep_cfg)?.mesh;
    let src_diag = analyze_manifold(&repaired);
    let root_hull = convex_hull_points(&repaired.verts)?;
    let root_hull_vol = analyze_manifold(&root_hull).signed_volume.max(0.0);

    // Seed pieces from initial connected components, strictly enforcing max_hulls.
    let merge_two_meshes = |a: &IrMesh, b: &IrMesh| -> IrMesh {
        let mut verts = a.verts.clone();
        let v_off = verts.len();
        verts.extend_from_slice(&b.verts);
        let mut faces = a.faces.clone();
        for f in &b.faces {
            let mut nf = f.clone();
            nf.verts = f.verts.iter().map(|&vi| vi + v_off).collect();
            faces.push(nf);
        }
        IrMesh {
            verts,
            faces,
            ..IrMesh::default()
        }
    };

    let mut pieces: Vec<WorkPiece> = if cfg.max_hulls == 1 {
        vec![evaluate_piece(repaired, root_diag)?]
    } else {
        let shells = split_connected_shells(&repaired);
        let mut seeded: Vec<WorkPiece> = Vec::new();
        for sh in shells {
            if sh.faces.len() >= 4 {
                if let Ok(wp) = evaluate_piece(sh, root_diag) {
                    seeded.push(wp);
                }
            }
        }
        if seeded.is_empty() {
            seeded.push(evaluate_piece(repaired, root_diag)?);
        }
        // Deterministically merge the pair adding the least convex-hull dead volume
        // until pieces.len() <= cfg.max_hulls.
        while seeded.len() > cfg.max_hulls {
            let mut best_pair = (0usize, 1usize);
            let mut best_key = (u64::MAX, usize::MAX, usize::MAX);
            for i in 0..seeded.len() {
                for j in (i + 1)..seeded.len() {
                    let mut combined_pts = seeded[i].hull.verts.clone();
                    combined_pts.extend_from_slice(&seeded[j].hull.verts);
                    let cost = match convex_hull_points(&combined_pts) {
                        Ok(mh) => {
                            let mv = analyze_manifold(&mh).signed_volume.max(0.0);
                            (mv - seeded[i].hull_vol - seeded[j].hull_vol).max(0.0)
                        }
                        Err(_) => f64::INFINITY,
                    };
                    let key = (canon_f64(cost).to_bits(), i, j);
                    if key < best_key {
                        best_key = key;
                        best_pair = (i, j);
                    }
                }
            }
            let (i, j) = best_pair;
            let rhs = seeded.remove(j);
            let merged = merge_two_meshes(&seeded[i].mesh, &rhs.mesh);
            seeded[i] = evaluate_piece(merged, root_diag)?;
        }
        seeded
    };

    // Iteratively split the highest-concavity piece until budget or concavity threshold met.
    while pieces.len() < cfg.max_hulls {
        let mut best_pi = usize::MAX;
        let mut best_conc = cfg.concavity;
        for (pi, piece) in pieces.iter().enumerate() {
            if piece.concavity > best_conc
                || (piece.concavity > cfg.concavity
                    && (piece.concavity - best_conc).abs() <= 1e-15
                    && pi < best_pi)
            {
                best_conc = piece.concavity;
                best_pi = pi;
            }
        }
        if best_pi == usize::MAX {
            break;
        }

        let target = pieces[best_pi].clone();
        let candidates = collect_candidate_planes(&target);
        let target_diag = target.aabb.diag().max(1e-9);

        let mut best_score = f64::NEG_INFINITY;
        let mut best_children: Option<Vec<WorkPiece>> = None;

        for plane in candidates {
            let Some(split) = clip_mesh_by_plane(&target.mesh, plane, target_diag) else {
                continue;
            };
            // Decompose clipped halves into shells if a cut disconnects arms/legs.
            let mut sub_meshes = Vec::new();
            for half in [split.pos, split.neg] {
                let shs = split_connected_shells(&half);
                if shs.is_empty() {
                    sub_meshes.push(half);
                } else {
                    for s in shs {
                        if s.faces.len() >= 4 {
                            sub_meshes.push(s);
                        }
                    }
                }
            }
            if sub_meshes.len() < 2 {
                continue;
            }
            // Do not blow past max_hulls on one multi-component cut.
            if pieces.len() - 1 + sub_meshes.len() > cfg.max_hulls {
                let half_pos = analyze_manifold(&sub_meshes[0]).signed_volume.max(0.0);
                let _ = half_pos;
                continue;
            }

            let mut children = Vec::with_capacity(sub_meshes.len());
            let mut ok = true;
            for sm in sub_meshes {
                match evaluate_piece(sm, root_diag) {
                    Ok(wp) => children.push(wp),
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || children.len() < 2 {
                continue;
            }

            let child_hull_sum: f64 = children.iter().map(|c| c.hull_vol).sum();
            let dead_vol_reduction = (target.hull_vol - child_hull_sum).max(0.0);
            let breaks_tunnel_or_arms = split.outer_loop_count >= 2;
            // Only reward planes that either reduce 3D dead hull volume or split across an open
            // cavity/tunnel (>= 2 disjoint outer cross-section loops).
            if dead_vol_reduction <= 1e-6 * target.hull_vol && !breaks_tunnel_or_arms {
                continue;
            }
            let tunnel_bonus = if breaks_tunnel_or_arms {
                0.25 * target_diag * split.cut_concavity_area.max(split.cut_area * 0.25)
            } else {
                0.0
            };
            let reflex_bonus = if plane.is_reflex {
                0.05 * target.hull_vol
            } else {
                0.0
            };
            let score = dead_vol_reduction + tunnel_bonus + reflex_bonus
                - 0.02 * target_diag * split.cut_area;

            if score > best_score {
                best_score = score;
                best_children = Some(children);
            }
        }

        if let Some(children) = best_children {
            pieces.remove(best_pi);
            pieces.extend(children);
        } else {
            // Mark piece un-splittable for remaining loop iterations by stopping if no other piece qualifies.
            pieces[best_pi].concavity = 0.0;
        }
    }

    // Build verified convex hulls capped to max_vertices_per_hull.
    let mut hulls = Vec::with_capacity(pieces.len());
    let mut total_hull_volume = 0.0f64;
    let mut max_final_concavity = 0.0f64;
    let mut all_convex_valid = true;

    for (idx, piece) in pieces.into_iter().enumerate() {
        max_final_concavity = max_final_concavity.max(piece.concavity);
        let mut hmesh = downsample_convex_hull(&piece.hull, cfg.max_vertices_per_hull)?;
        let name = format!("{}{}", cfg.collider_prefix, idx);
        hmesh.materials = vec![debug_collider_material(idx)];
        for f in &mut hmesh.faces {
            f.mat_id = 0;
        }
        extras_insert(
            &mut hmesh.node_extras,
            "mmcad_role".to_string(),
            IrExtraVal::Str("collider".to_string()),
        );
        extras_insert(
            &mut hmesh.node_extras,
            "mmcad_collider".to_string(),
            IrExtraVal::Str("convex_hull".to_string()),
        );
        extras_insert(
            &mut hmesh.node_extras,
            "mmcad_hull_index".to_string(),
            IrExtraVal::Num(idx as f64),
        );
        extras_insert(
            &mut hmesh.node_extras,
            "mmcad_visual".to_string(),
            IrExtraVal::Bool(false),
        );

        let convexity = check_convexity(&hmesh, 1e-4);
        if !convexity.is_convex {
            all_convex_valid = false;
        }
        let vol = convexity.manifold_diag.signed_volume.max(0.0);
        total_hull_volume += vol;
        let content_hash = mesh_content_hash(&hmesh);
        hulls.push(HullPiece {
            index: idx,
            name,
            verts: convexity.manifold_diag.verts,
            tris: convexity.manifold_diag.tris,
            volume: canon_f64(vol),
            convexity,
            content_hash,
            mesh: hmesh,
        });
    }

    Ok(AcdReport {
        hulls,
        source_verts: src_diag.verts,
        source_tris: src_diag.tris,
        source_volume: canon_f64(src_diag.signed_volume.max(0.0)),
        convex_hull_volume: canon_f64(root_hull_vol),
        total_hull_volume: canon_f64(total_hull_volume),
        max_final_concavity: canon_f64(max_final_concavity),
        all_convex_valid,
    })
}

/// Build a standalone collider-only [`IrScene`] containing the named convex hull pieces.
pub fn hulls_to_scene(hulls: &[HullPiece], unit: mmcad_ir::IrLengthUnit) -> IrScene {
    let mut meshes = Vec::with_capacity(hulls.len());
    let mut nodes = Vec::with_capacity(hulls.len());
    for (idx, h) in hulls.iter().enumerate() {
        meshes.push(h.mesh.clone());
        nodes.push(IrNode {
            name: h.name.clone(),
            mesh_index: Some(idx),
            transform: IrTransform::default(),
            parent: None,
            sockets: Vec::new(),
            extras: h.mesh.node_extras.clone(),
            is_instance: false,
        });
    }
    IrScene {
        unit,
        meshes,
        nodes,
        intents: Vec::new(),
    }
}

/// Combine visual scene meshes/nodes with named convex collider nodes into one [`IrScene`].
pub fn embed_colliders_in_scene(visual: &IrScene, hulls: &[HullPiece]) -> IrScene {
    let mut out = visual.clone();
    for node in &mut out.nodes {
        if node.mesh_index.is_some() && extras_get(&node.extras, "mmcad_role").is_none() {
            extras_insert(
                &mut node.extras,
                "mmcad_role".to_string(),
                IrExtraVal::Str("visual".to_string()),
            );
        }
    }
    let mut existing_names: BTreeSet<String> = out.nodes.iter().map(|n| n.name.clone()).collect();
    for h in hulls {
        let mesh_index = out.meshes.len();
        out.meshes.push(h.mesh.clone());
        let mut node_name = h.name.clone();
        if existing_names.contains(&node_name) {
            let mut k = 2usize;
            while existing_names.contains(&format!("{}_{}", h.name, k)) {
                k += 1;
            }
            node_name = format!("{}_{}", h.name, k);
        }
        existing_names.insert(node_name.clone());
        out.nodes.push(IrNode {
            name: node_name,
            mesh_index: Some(mesh_index),
            transform: IrTransform::default(),
            parent: None,
            sockets: Vec::new(),
            extras: h.mesh.node_extras.clone(),
            is_instance: false,
        });
    }
    out
}

/// Compute the 4x4 row-major world transform matrix for node `idx` (walking `parent`).
pub fn node_world_matrix(scene: &IrScene, idx: usize) -> [[f64; 4]; 4] {
    let n_nodes = scene.nodes.len();
    let mut chain = Vec::new();
    let mut cur = Some(idx);
    let mut steps = 0usize;
    while let Some(ci) = cur {
        if steps > n_nodes {
            break;
        }
        chain.push(ci);
        cur = scene.nodes[ci].parent;
        steps += 1;
    }
    chain.reverse();
    let mut acc = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for ci in chain {
        let tr = scene.nodes[ci].transform;
        let cx = Vec3::X.rotate_euler_xyz_deg(tr.rotation_deg[0], tr.rotation_deg[1], tr.rotation_deg[2]) * tr.scale[0];
        let cy = Vec3::Y.rotate_euler_xyz_deg(tr.rotation_deg[0], tr.rotation_deg[1], tr.rotation_deg[2]) * tr.scale[1];
        let cz = Vec3::Z.rotate_euler_xyz_deg(tr.rotation_deg[0], tr.rotation_deg[1], tr.rotation_deg[2]) * tr.scale[2];
        let local = [
            [cx.x, cy.x, cz.x, tr.translation[0]],
            [cx.y, cy.y, cz.y, tr.translation[1]],
            [cx.z, cy.z, cz.z, tr.translation[2]],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let mut nxt = [[0.0; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                nxt[r][c] = acc[r][0] * local[0][c]
                    + acc[r][1] * local[1][c]
                    + acc[r][2] * local[2][c]
                    + acc[r][3] * local[3][c];
            }
        }
        acc = nxt;
    }
    acc
}

/// Merge all mesh-bearing nodes of an [`IrScene`] into a single world-space [`IrMesh`]
/// (applying node parent hierarchy transforms) for compound hull decomposition.
pub fn flatten_scene_to_mesh(scene: &IrScene) -> IrMesh {
    let mut out = IrMesh::default();
    for (ni, node) in scene.nodes.iter().enumerate() {
        let Some(mi) = node.mesh_index else { continue };
        let src = &scene.meshes[mi];
        let wm = node_world_matrix(scene, ni);
        let det3 = wm[0][0] * (wm[1][1] * wm[2][2] - wm[1][2] * wm[2][1])
            - wm[0][1] * (wm[1][0] * wm[2][2] - wm[1][2] * wm[2][0])
            + wm[0][2] * (wm[1][0] * wm[2][1] - wm[1][1] * wm[2][0]);
        let flip = det3 < 0.0;
        let v_off = out.verts.len();
        for &v in &src.verts {
            let p = [
                canon_f64(wm[0][0] * v[0] + wm[0][1] * v[1] + wm[0][2] * v[2] + wm[0][3]),
                canon_f64(wm[1][0] * v[0] + wm[1][1] * v[1] + wm[1][2] * v[2] + wm[1][3]),
                canon_f64(wm[2][0] * v[0] + wm[2][1] * v[1] + wm[2][2] * v[2] + wm[2][3]),
            ];
            out.verts.push(p);
        }
        for f in &src.faces {
            let mut fv: Vec<usize> = f.verts.iter().map(|&vi| vi + v_off).collect();
            if flip && fv.len() >= 3 {
                fv.reverse();
            }
            out.faces.push(IrFace {
                verts: fv,
                lineage: f.lineage,
                op_id: f.op_id,
                tags: f.tags.clone(),
                mat_id: 0,
                crease_encode: 0,
                weighted_flag: 0,
                part_group: 0,
                slot: None,
                uvs: Vec::new(),
                uvs2: Vec::new(),
                normals: Vec::new(),
                colors: Vec::new(),
            });
        }
    }
    out
}

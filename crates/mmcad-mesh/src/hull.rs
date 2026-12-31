//! Clean-room pure-Rust 3D Quickhull producing guaranteed outward-oriented,
//! watertight, manifold convex polyhedra over `mmcad_ir::IrMesh`.

use crate::math::{canon_f64, Aabb, Vec3};
use crate::topology::{check_convexity, compact_vertices, edge_key};
use mmcad_ir::{IrFace, IrMesh};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Debug, Clone, Copy)]
struct HullFace {
    verts: [usize; 3],
    normal: Vec3,
    d: f64,
    alive: bool,
}

impl HullFace {
    fn new(pts: &[Vec3], a: usize, b: usize, c: usize) -> Option<Self> {
        let pa = pts[a];
        let pb = pts[b];
        let pc = pts[c];
        let n = (pb - pa).cross(pc - pa).normalized_or_zero();
        if n.len_sq() < 0.5 || !n.is_finite() {
            return None;
        }
        let d = -n.dot(pa);
        Some(Self {
            verts: [a, b, c],
            normal: n,
            d,
            alive: true,
        })
    }

    #[inline]
    fn signed_dist(&self, p: Vec3) -> f64 {
        self.normal.dot(p) + self.d
    }
}

#[inline]
fn quant_grid_coord(val: f64, inv_h: f64) -> i64 {
    let q = (val * inv_h).floor();
    if q <= (i64::MIN as f64) {
        i64::MIN
    } else if q >= (i64::MAX as f64) {
        i64::MAX
    } else {
        q as i64
    }
}

fn dedup_points(points: &[[f64; 3]]) -> (Vec<Vec3>, f64) {
    let mut raw: Vec<Vec3> = Vec::with_capacity(points.len());
    let mut bb = Aabb::empty();
    for &arr in points {
        let p = Vec3::new(canon_f64(arr[0]), canon_f64(arr[1]), canon_f64(arr[2]));
        if p.is_finite() {
            bb.include(p);
            raw.push(p);
        }
    }
    if raw.is_empty() {
        return (Vec::new(), 0.0);
    }
    let diag = bb.diag().max(1e-9);
    let eps = (1e-9 * diag).max(1e-18);
    let eps_sq = eps * eps;
    let inv_h = 1.0 / eps;
    let mut grid: BTreeMap<(i64, i64, i64), Vec<usize>> = BTreeMap::new();
    let mut unique: Vec<Vec3> = Vec::with_capacity(raw.len());
    for p in raw {
        let gx = quant_grid_coord(p.x, inv_h);
        let gy = quant_grid_coord(p.y, inv_h);
        let gz = quant_grid_coord(p.z, inv_h);
        let mut dup = false;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = grid.get(&(
                        gx.saturating_add(dx),
                        gy.saturating_add(dy),
                        gz.saturating_add(dz),
                    )) {
                        if bucket.iter().any(|&idx| unique[idx].dist_sq(p) <= eps_sq) {
                            dup = true;
                            break;
                        }
                    }
                }
                if dup {
                    break;
                }
            }
            if dup {
                break;
            }
        }
        if !dup {
            let idx = unique.len();
            unique.push(p);
            grid.entry((gx, gy, gz)).or_default().push(idx);
        }
    }
    (unique, diag)
}

fn find_initial_tetrahedron(pts: &[Vec3], diag: f64) -> Result<[usize; 4], String> {
    let n = pts.len();
    if n < 4 {
        return Err(format!(
            "convex hull requires at least 4 distinct non-coplanar points (got {n})"
        ));
    }
    let mut min_idx = [0usize; 3];
    let mut max_idx = [0usize; 3];
    for (i, &p) in pts.iter().enumerate().skip(1) {
        for axis in 0..3 {
            if p.component(axis) < pts[min_idx[axis]].component(axis) {
                min_idx[axis] = i;
            }
            if p.component(axis) > pts[max_idx[axis]].component(axis) {
                max_idx[axis] = i;
            }
        }
    }
    let mut i0 = 0usize;
    let mut i1 = 0usize;
    let mut best_d2 = -1.0f64;
    for axis in 0..3 {
        let a = min_idx[axis];
        let b = max_idx[axis];
        let d2 = pts[a].dist_sq(pts[b]);
        if d2 > best_d2 || (d2 == best_d2 && (a, b) < (i0, i1)) {
            best_d2 = d2;
            i0 = a;
            i1 = b;
        }
    }
    let eps = 1e-9 * diag;
    if best_d2 <= eps * eps || i0 == i1 {
        return Err("convex hull points are degenerate (coincident)".to_string());
    }
    let dir = (pts[i1] - pts[i0]).normalized_or_zero();
    let mut i2 = usize::MAX;
    let mut best_line_d2 = -1.0f64;
    for (i, &p) in pts.iter().enumerate() {
        if i == i0 || i == i1 {
            continue;
        }
        let v = p - pts[i0];
        let perp = v - dir * v.dot(dir);
        let d2 = perp.len_sq();
        if d2 > best_line_d2 || (d2 == best_line_d2 && i < i2) {
            best_line_d2 = d2;
            i2 = i;
        }
    }
    if i2 == usize::MAX || best_line_d2 <= eps * eps {
        return Err("convex hull points are collinear".to_string());
    }
    let plane_n = (pts[i1] - pts[i0]).cross(pts[i2] - pts[i0]).normalized_or_zero();
    let mut i3 = usize::MAX;
    let mut best_plane_d = -1.0f64;
    for (i, &p) in pts.iter().enumerate() {
        if i == i0 || i == i1 || i == i2 {
            continue;
        }
        let d = (p - pts[i0]).dot(plane_n).abs();
        if d > best_plane_d || (d == best_plane_d && i < i3) {
            best_plane_d = d;
            i3 = i;
        }
    }
    if i3 == usize::MAX || best_plane_d <= eps {
        return Err("convex hull points are coplanar".to_string());
    }
    Ok([i0, i1, i2, i3])
}

/// Extract a single simple closed directed horizon cycle from the visible face set.
/// Returns `None` if the visible boundary has a pinch vertex or multiple loops.
fn extract_horizon(faces: &[HullFace], visible: &BTreeSet<usize>) -> Option<Vec<(usize, usize)>> {
    let mut directed: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for &fi in visible {
        let fv = faces[fi].verts;
        for k in 0..3 {
            let u = fv[k];
            let v = fv[(k + 1) % 3];
            *directed.entry((u, v)).or_insert(0) += 1;
        }
    }
    let mut horizon: Vec<(usize, usize)> = Vec::new();
    let mut out_deg: BTreeMap<usize, usize> = BTreeMap::new();
    let mut in_deg: BTreeMap<usize, usize> = BTreeMap::new();
    for (&(u, v), &cnt) in &directed {
        if cnt != 1 {
            return None;
        }
        if !directed.contains_key(&(v, u)) {
            horizon.push((u, v));
            *out_deg.entry(u).or_insert(0) += 1;
            *in_deg.entry(v).or_insert(0) += 1;
        }
    }
    if horizon.len() < 3 {
        return None;
    }
    if out_deg.len() != horizon.len() || in_deg.len() != horizon.len() {
        return None;
    }
    if out_deg.values().any(|&c| c != 1) || in_deg.values().any(|&c| c != 1) {
        return None;
    }
    // Verify single connected cycle.
    let next_map: BTreeMap<usize, usize> = horizon.iter().copied().collect();
    let start = horizon[0].0;
    let mut cur = start;
    let mut steps = 0usize;
    loop {
        cur = *next_map.get(&cur)?;
        steps += 1;
        if cur == start {
            break;
        }
        if steps > horizon.len() {
            return None;
        }
    }
    if steps != horizon.len() {
        return None;
    }
    Some(horizon)
}

fn build_hull_mesh(pts: &[Vec3], faces: &[HullFace]) -> IrMesh {
    let mut mesh = IrMesh {
        verts: pts.iter().map(|p| p.to_array()).collect(),
        faces: faces
            .iter()
            .filter(|f| f.alive)
            .map(|f| IrFace {
                verts: f.verts.to_vec(),
                lineage: 0,
                op_id: 0,
                tags: Vec::new(),
                mat_id: 0,
                crease_encode: 0,
                weighted_flag: 0,
                part_group: 0,
                slot: None,
                uvs: Vec::new(),
                uvs2: Vec::new(),
                normals: Vec::new(),
                colors: Vec::new(),
            })
            .collect(),
        ..IrMesh::default()
    };
    compact_vertices(&mut mesh);
    mesh
}

/// Compute a guaranteed outward-oriented, watertight, manifold 3D convex hull
/// from a point slice using deterministic clean-room Quickhull.
pub fn convex_hull_points(points: &[[f64; 3]]) -> Result<IrMesh, String> {
    let (pts, diag) = dedup_points(points);
    let [i0, i1, i2, i3] = find_initial_tetrahedron(&pts, diag)?;
    let centroid = (pts[i0] + pts[i1] + pts[i2] + pts[i3]) * 0.25;

    let mut faces: Vec<HullFace> = Vec::with_capacity(64);
    let init_tris = [[i0, i1, i2], [i0, i2, i3], [i0, i3, i1], [i1, i3, i2]];
    for tri in init_tris {
        let mut f = HullFace::new(&pts, tri[0], tri[1], tri[2])
            .ok_or_else(|| "degenerate initial tetrahedron face".to_string())?;
        if f.signed_dist(centroid) > 0.0 {
            f.verts.swap(1, 2);
            f.normal = -f.normal;
            f.d = -f.d;
        }
        faces.push(f);
    }

    let eps_plane = 1e-7 * diag.max(1e-9);
    let mut on_hull = vec![false; pts.len()];
    for idx in [i0, i1, i2, i3] {
        on_hull[idx] = true;
    }

    // Track current active edge -> incident alive faces for connected visible BFS.
    let mut edge_faces: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (fi, f) in faces.iter().enumerate() {
        for k in 0..3 {
            edge_faces
                .entry(edge_key(f.verts[k], f.verts[(k + 1) % 3]))
                .or_default()
                .push(fi);
        }
    }

    let mut skipped_pts = vec![false; pts.len()];
    let max_iters = pts.len().saturating_mul(4).max(16);

    for _iter in 0..max_iters {
        // Select farthest outside point across all live faces (lowest index tie-break).
        let mut best_pt = usize::MAX;
        let mut best_face = usize::MAX;
        let mut best_dist = eps_plane;
        for (fi, f) in faces.iter().enumerate() {
            if !f.alive {
                continue;
            }
            for (pi, &p) in pts.iter().enumerate() {
                if on_hull[pi] || skipped_pts[pi] {
                    continue;
                }
                let d = f.signed_dist(p);
                if d > best_dist + 1e-15 || (d > eps_plane && (d - best_dist).abs() <= 1e-15 && pi < best_pt) {
                    best_dist = d;
                    best_pt = pi;
                    best_face = fi;
                }
            }
        }
        if best_pt == usize::MAX {
            break;
        }
        let w = best_pt;
        let pw = pts[w];

        // Connected BFS from peak visible face using positive signed-distance threshold.
        let mut visible: BTreeSet<usize> = BTreeSet::new();
        let mut queue: VecDeque<usize> = VecDeque::new();
        visible.insert(best_face);
        queue.push_back(best_face);
        while let Some(fi) = queue.pop_front() {
            let fv = faces[fi].verts;
            for k in 0..3 {
                let ek = edge_key(fv[k], fv[(k + 1) % 3]);
                if let Some(nbrs) = edge_faces.get(&ek) {
                    for &nfi in nbrs {
                        if faces[nfi].alive
                            && !visible.contains(&nfi)
                            && faces[nfi].signed_dist(pw) > eps_plane * 0.25
                        {
                            visible.insert(nfi);
                            queue.push_back(nfi);
                        }
                    }
                }
            }
        }

        // Validate single simple closed directed horizon cycle; if pinched, iteratively
        // fall back to strict > eps_plane visibility or skip grazing point.
        let horizon = match extract_horizon(&faces, &visible) {
            Some(h) => h,
            None => {
                // Retry with stricter visibility threshold so nearly coplanar faces don't pinch.
                let mut strict_vis: BTreeSet<usize> = BTreeSet::new();
                let mut sq: VecDeque<usize> = VecDeque::new();
                strict_vis.insert(best_face);
                sq.push_back(best_face);
                while let Some(fi) = sq.pop_front() {
                    let fv = faces[fi].verts;
                    for k in 0..3 {
                        let ek = edge_key(fv[k], fv[(k + 1) % 3]);
                        if let Some(nbrs) = edge_faces.get(&ek) {
                            for &nfi in nbrs {
                                if faces[nfi].alive
                                    && !strict_vis.contains(&nfi)
                                    && faces[nfi].signed_dist(pw) > eps_plane
                                {
                                    strict_vis.insert(nfi);
                                    sq.push_back(nfi);
                                }
                            }
                        }
                    }
                }
                match extract_horizon(&faces, &strict_vis) {
                    Some(h) => {
                        visible = strict_vis;
                        h
                    }
                    None => {
                        skipped_pts[w] = true;
                        continue;
                    }
                }
            }
        };

        // Construct cone faces first; verify none are degenerate before committing.
        let mut cone_faces: Vec<HullFace> = Vec::with_capacity(horizon.len());
        let mut cone_ok = true;
        for &(u, v) in &horizon {
            match HullFace::new(&pts, u, v, w) {
                Some(mut nf) => {
                    if nf.signed_dist(centroid) > 0.0 {
                        nf.verts.swap(1, 2);
                        nf.normal = -nf.normal;
                        nf.d = -nf.d;
                    }
                    cone_faces.push(nf);
                }
                None => {
                    cone_ok = false;
                    break;
                }
            }
        }
        if !cone_ok {
            skipped_pts[w] = true;
            continue;
        }

        // Remove visible faces and update edge incidence map.
        for &fi in &visible {
            let fv = faces[fi].verts;
            faces[fi].alive = false;
            for k in 0..3 {
                let ek = edge_key(fv[k], fv[(k + 1) % 3]);
                if let Some(list) = edge_faces.get_mut(&ek) {
                    list.retain(|&x| x != fi);
                    if list.is_empty() {
                        edge_faces.remove(&ek);
                    }
                }
            }
        }
        // Insert new cone faces.
        for nf in cone_faces {
            let nfi = faces.len();
            let fv = nf.verts;
            faces.push(nf);
            for k in 0..3 {
                edge_faces
                    .entry(edge_key(fv[k], fv[(k + 1) % 3]))
                    .or_default()
                    .push(nfi);
            }
        }
        on_hull[w] = true;
    }

    let mesh = build_hull_mesh(&pts, &faces);
    let rep = check_convexity(&mesh, 1e-4);
    if !rep.is_convex {
        return Err(format!(
            "convex hull failed verification (WT={} MF={} OUT={} V={} F={} max_viol={:.3e} tol={:.3e})",
            rep.manifold_diag.watertight,
            rep.manifold_diag.manifold,
            rep.manifold_diag.outward_oriented,
            rep.manifold_diag.verts,
            rep.manifold_diag.faces,
            rep.max_plane_violation,
            rep.tolerance,
        ));
    }
    Ok(mesh)
}

/// Deterministically downsample a convex hull mesh to at most `max_verts` vertices
/// by retaining an initial extreme tetrahedron plus farthest-point-sampled hull vertices
/// and recomputing its exact verified convex hull.
pub fn downsample_convex_hull(hull: &IrMesh, max_verts: usize) -> Result<IrMesh, String> {
    if max_verts < 4 {
        return Err(format!(
            "mmcad-mesh hulls: max_vertices_per_hull must be >= 4 (got {max_verts})"
        ));
    }
    if hull.verts.len() <= max_verts {
        return Ok(hull.clone());
    }
    let pts: Vec<Vec3> = hull.verts.iter().map(|&v| Vec3::from_array(v)).collect();
    let diag = Aabb::from_points(&pts).map_or(1.0, |bb| bb.diag().max(1e-9));
    let [i0, i1, i2, i3] = find_initial_tetrahedron(&pts, diag)?;
    let mut chosen: Vec<usize> = vec![i0, i1, i2, i3];
    let mut selected = vec![false; pts.len()];
    for &idx in &chosen {
        selected[idx] = true;
    }
    let mut min_d2: Vec<f64> = pts
        .iter()
        .map(|&p| {
            chosen
                .iter()
                .map(|&ci| p.dist_sq(pts[ci]))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();

    let min_step_d2 = (1e-9 * diag).powi(2).max(1e-30);
    while chosen.len() < max_verts {
        let mut best_i = usize::MAX;
        let mut best_d = -1.0f64;
        for (i, &d2) in min_d2.iter().enumerate() {
            if selected[i] {
                continue;
            }
            if d2 > best_d || (d2 == best_d && i < best_i) {
                best_d = d2;
                best_i = i;
            }
        }
        if best_i == usize::MAX || best_d <= min_step_d2 {
            break;
        }
        selected[best_i] = true;
        chosen.push(best_i);
        let p_new = pts[best_i];
        for (i, d2) in min_d2.iter_mut().enumerate() {
            if !selected[i] {
                let nd2 = pts[i].dist_sq(p_new);
                if nd2 < *d2 {
                    *d2 = nd2;
                }
            }
        }
    }

    let sample: Vec<[f64; 3]> = chosen.into_iter().map(|i| hull.verts[i]).collect();
    convex_hull_points(&sample)
}

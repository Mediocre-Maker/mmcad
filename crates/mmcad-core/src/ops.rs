//! Watertight topological & geometric modeling operations operating via semantic selectors.
//! Includes: extrude, inset, bevel (exact circular/chamfer fillets + general polyhedral bevel),
//! Catmull-Clark subdivision, shell/hollow, mirror, linear/radial/grid arrays, and relational placement.

use crate::boolean::{boolean_op, BoolOp};
use crate::curves::{
    extract_face_set_boundary_loops, make_extrude_2d_with_holes, point_in_poly_2d, poly_area_2d,
    poly_has_self_intersection_2d, segs_intersect_2d, triangulate_planar_loops_with_holes,
    validate_extrude2d_contours, validate_outer_and_holes_2d,
};
use crate::invariants::{dsu_find, dsu_union, MeshInvariants};
use crate::math::Vec3;
use crate::mesh::{edge_key, Face, PolyMesh};
use crate::primitives::make_extrude_2d;
use crate::selector::{EdgeSelector, FaceSelector};
use smallvec::{smallvec, SmallVec};
use std::f64::consts::PI;

/// Extrude selected faces along their average normal (or explicit offset vector),
/// replacing the selected patch with clean side walls and an extruded cap.
pub fn extrude_faces(
    mesh: &PolyMesh,
    sel: &FaceSelector,
    dist: f64,
    dir: Option<Vec3>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let selected = sel.select(mesh);
    if selected.is_empty() {
        return Err("extrude: face selector matched 0 faces".into());
    }
    let avg_normal = if let Some(d) = dir {
        d.normalized()
    } else {
        let mut s = Vec3::ZERO;
        for &fi in &selected {
            s = s + mesh.face_normal(fi);
        }
        s.normalized()
    };
    if avg_normal.len_sq() < 1e-12 {
        return Err("extrude: selected faces have zero average normal".into());
    }
    let offset = avg_normal * dist;

    let mut out = mesh.clone();
    // Collect boundary directed edges and verts of the selected region (zero BTreeSet/BTreeMap).
    let mut is_sel_vert = vec![false; mesh.verts.len()];
    let mut dir_edges: Vec<(u64, usize)> = Vec::with_capacity(selected.len() * 4);
    for &fi in &selected {
        let fv = &mesh.faces[fi].verts;
        let n = fv.len();
        for i in 0..n {
            let u = fv[i];
            let v = fv[(i + 1) % n];
            is_sel_vert[u] = true;
            dir_edges.push((((u as u64) << 32) | (v as u64), fi));
        }
    }
    crate::det_math::sort_u64_usize(&mut dir_edges);

    // Duplicate vertices belonging to the selected patch
    let mut dup_map = vec![usize::MAX; mesh.verts.len()];
    for (v, &used) in is_sel_vert.iter().enumerate() {
        if used {
            dup_map[v] = out.add_vert(mesh.verts[v] + offset);
        }
    }

    // Move selected faces onto duplicated vertices (preserving tags + adding "cap")
    for &fi in &selected {
        for vi in &mut out.faces[fi].verts {
            *vi = dup_map[*vi];
        }
        out.faces[fi].add_tag("cap");
        out.faces[fi].op_id = op_id;
    }

    // Stitch boundary edges of the selected region with quad walls
    let mut ei = 0;
    while ei < dir_edges.len() {
        let (ek, src_fi) = dir_edges[ei];
        let mut ej = ei + 1;
        while ej < dir_edges.len() && dir_edges[ej].0 == ek {
            ej += 1;
        }
        let u = (ek >> 32) as usize;
        let v = (ek & 0xffff_ffff) as usize;
        let rev_key = ((v as u64) << 32) | (u as u64);
        if dir_edges.binary_search_by_key(&rev_key, |&(k, _)| k).is_err() {
            let nu = dup_map[u];
            let nv = dup_map[v];
            let wfi = out.add_face(smallvec![u, v, nv, nu], op_id, Some("wall"));
            let sf = &mesh.faces[dir_edges[ej - 1].1.max(src_fi)];
            out.faces[wfi].mat_id = sf.mat_id;
            out.faces[wfi].crease_encode = sf.crease_encode;
            out.faces[wfi].slot = sf.slot.clone();
        }
        ei = ej;
    }

    out.ensure_outward_winding();
    Ok(out)
}

struct InsetLoopData {
    orig_verts: Vec<usize>,
    orig_2d: Vec<(f64, f64)>,
    inner_corner_2d: Vec<(f64, f64)>,
    inner_2d: Vec<(f64, f64)>,
    corner_positions: Vec<usize>,
    area: f64,
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn prepare_inset_loop(
    raw_verts: Vec<usize>,
    pts_2d: Vec<(f64, f64)>,
    amount: f64,
    scale: f64,
    is_hole: bool,
    simplify_collinear: bool,
    fit_err: &dyn Fn(&str) -> String,
) -> Result<InsetLoopData, String> {
    let m = raw_verts.len();
    if m < 3 {
        return Err("inset: boundary loop is degenerate".into());
    }
    let orig_area = poly_area_2d(&pts_2d);
    if !orig_area.is_finite() || orig_area.abs() <= 1e-12 * scale * scale {
        return Err("inset: selected face or coplanar region is degenerate".into());
    }

    // For multi-face patches, skip intermediate collinear vertices so split straight edges miter as one.
    let corner_positions: Vec<usize> = if simplify_collinear {
        let mut cp: Vec<usize> = Vec::with_capacity(m);
        for i in 0..m {
            let p_prev = pts_2d[(i + m - 1) % m];
            let p_curr = pts_2d[i];
            let p_next = pts_2d[(i + 1) % m];
            let e1 = (p_curr.0 - p_prev.0, p_curr.1 - p_prev.1);
            let e2 = (p_next.0 - p_curr.0, p_next.1 - p_curr.1);
            let l1 = crate::det_math::hypot(e1.0, e1.1);
            let l2 = crate::det_math::hypot(e2.0, e2.1);
            if l1 <= 1e-9 * scale || l2 <= 1e-9 * scale {
                continue;
            }
            let u1 = (e1.0 / l1, e1.1 / l1);
            let u2 = (e2.0 / l2, e2.1 / l2);
            let cross = (u1.0 * u2.1 - u1.1 * u2.0).abs();
            let dot = u1.0 * u2.0 + u1.1 * u2.1;
            if cross > 1e-5 || dot < 0.99999 {
                cp.push(i);
            }
        }
        cp
    } else {
        (0..m).collect()
    };
    let n = corner_positions.len();
    if n < 3 {
        return Err("inset: coplanar contour has fewer than 3 distinct corners".into());
    }
    let corner_2d: Vec<(f64, f64)> = corner_positions.iter().map(|&idx| pts_2d[idx]).collect();

    let mut e_dirs = Vec::with_capacity(n);
    let mut e_norms = Vec::with_capacity(n);
    let mut e_lens = Vec::with_capacity(n);
    for i in 0..n {
        let j = (i + 1) % n;
        let dx = corner_2d[j].0 - corner_2d[i].0;
        let dy = corner_2d[j].1 - corner_2d[i].1;
        let len = crate::det_math::hypot(dx, dy);
        if len <= 1e-9 * scale {
            return Err("inset: coplanar contour has zero-length edge".into());
        }
        let tx = dx / len;
        let ty = dy / len;
        e_dirs.push((tx, ty));
        // Left-hand normal pushes CCW outer contours inward AND CW hole contours outward into the solid.
        e_norms.push((-ty, tx));
        e_lens.push(len);
    }

    let mut inner_corner_2d = Vec::with_capacity(n);
    for i in 0..n {
        let n1 = e_norms[(i + n - 1) % n];
        let n2 = e_norms[i];
        let denom = 1.0 + n1.0 * n2.0 + n1.1 * n2.1;
        if denom <= 1e-6 {
            return Err(fit_err("cannot fit at degenerate sharp corner"));
        }
        let mx = (n1.0 + n2.0) / denom;
        let my = (n1.1 + n2.1) / denom;
        inner_corner_2d.push((corner_2d[i].0 + mx * amount, corner_2d[i].1 + my * amount));
    }

    for i in 0..n {
        let j = (i + 1) % n;
        let proj = (inner_corner_2d[j].0 - inner_corner_2d[i].0) * e_dirs[i].0
            + (inner_corner_2d[j].1 - inner_corner_2d[i].1) * e_dirs[i].1;
        if proj <= 1e-7 * e_lens[i].max(amount) {
            return Err(fit_err("cannot fit within coplanar contour without collapsing edge"));
        }
    }
    let inner_area = poly_area_2d(&inner_corner_2d);
    if !inner_area.is_finite() {
        return Err(fit_err("produced non-finite offset area"));
    }
    if !is_hole && inner_area <= 1e-9 * orig_area {
        return Err(fit_err("cannot fit within selected coplanar region"));
    }
    if is_hole && inner_area >= orig_area {
        return Err(fit_err("inverts hole contour"));
    }
    let eps = (1e-8 * scale).max(1e-12);
    if poly_has_self_intersection_2d(&inner_corner_2d, eps) {
        return Err(fit_err("produces self-intersecting offset loop"));
    }
    for i in 0..n {
        let a0 = inner_corner_2d[i];
        let a1 = inner_corner_2d[(i + 1) % n];
        if !is_hole && !point_in_poly_2d(a0, &corner_2d) {
            return Err(fit_err("escapes coplanar outer boundary"));
        }
        if is_hole && !point_in_poly_2d(corner_2d[i], &inner_corner_2d) {
            return Err(fit_err("collapses hole contour"));
        }
        for j in 0..n {
            if segs_intersect_2d(a0, a1, corner_2d[j], corner_2d[(j + 1) % n], eps) {
                return Err(fit_err("intersects original boundary"));
            }
        }
    }

    // Interpolate any intermediate collinear vertices monotonically along the offset edges (zero T-junctions).
    let mut inner_2d = vec![(0.0, 0.0); m];
    for r in 0..n {
        let r_next = (r + 1) % n;
        let c_start = corner_positions[r];
        let c_end = corner_positions[r_next];
        let o0 = corner_2d[r];
        let o1 = corner_2d[r_next];
        let i0 = inner_corner_2d[r];
        let i1 = inner_corner_2d[r_next];
        inner_2d[c_start] = i0;
        let odx = o1.0 - o0.0;
        let ody = o1.1 - o0.1;
        let len2 = (odx * odx + ody * ody).max(1e-30);
        let mut idx = (c_start + 1) % m;
        while idx != c_end {
            let p = pts_2d[idx];
            let t = (((p.0 - o0.0) * odx + (p.1 - o0.1) * ody) / len2).clamp(0.0, 1.0);
            inner_2d[idx] = (i0.0 + (i1.0 - i0.0) * t, i0.1 + (i1.1 - i0.1) * t);
            idx = (idx + 1) % m;
        }
    }

    let min_tri2 = 1e-10 * scale * scale;
    let cross2 = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| -> f64 {
        (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
    };
    for i in 0..m {
        let j = (i + 1) % m;
        if cross2(pts_2d[i], pts_2d[j], inner_2d[j]) <= min_tri2
            || cross2(pts_2d[i], inner_2d[j], inner_2d[i]) <= min_tri2
        {
            return Err(fit_err("inverts rim quad"));
        }
    }

    Ok(InsetLoopData {
        orig_verts: raw_verts,
        orig_2d: pts_2d,
        inner_corner_2d,
        inner_2d,
        corner_positions,
        area: orig_area,
    })
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
fn inset_coplanar_patch(
    mesh: &PolyMesh,
    patch: &[usize],
    amount: f64,
    depth: f64,
    op_id: u32,
    out: &mut PolyMesh,
    fit_err: &dyn Fn(&str) -> String,
) -> Result<(), String> {
    let is_single = patch.len() == 1;
    let mut nrm_acc = Vec3::ZERO;
    for &fi in patch {
        let n = mesh.face_normal(fi);
        if n.len_sq() < 1e-12 {
            return Err("inset: selected face has zero area".into());
        }
        if is_single {
            nrm_acc = n;
        } else {
            nrm_acc += n * mesh.face_area(fi).max(1e-18);
        }
    }
    let nrm = nrm_acc.normalized();
    if nrm.len_sq() < 1e-12 {
        return Err("inset: coplanar patch has zero average normal".into());
    }
    let loops_raw = if is_single {
        vec![mesh.faces[patch[0]].verts.to_vec()]
    } else {
        extract_face_set_boundary_loops(mesh, patch)
            .ok_or_else(|| "inset: failed to extract closed coplanar boundary loops".to_string())?
    };
    let ref_ax = if nrm.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let u_ax = ref_ax.cross(nrm).normalized();
    let v_ax = nrm.cross(u_ax).normalized();
    let origin = mesh.verts[loops_raw[0][0]];

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut proj_loops: Vec<(Vec<usize>, Vec<(f64, f64)>, f64)> = Vec::with_capacity(loops_raw.len());
    for lp in loops_raw {
        let mut pts = Vec::with_capacity(lp.len());
        for &vi in &lp {
            let d = mesh.verts[vi] - origin;
            let x = d.dot(u_ax);
            let y = d.dot(v_ax);
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            pts.push((x, y));
        }
        let area = poly_area_2d(&pts);
        proj_loops.push((lp, pts, area));
    }
    let scale = (max_x - min_x).max(max_y - min_y).max(1e-12);

    let mut outers: Vec<InsetLoopData> = Vec::new();
    let mut holes: Vec<InsetLoopData> = Vec::new();
    for (lp, pts, area) in proj_loops {
        let is_hole = !is_single && area < 0.0;
        let data = prepare_inset_loop(lp, pts, amount, scale, is_hole, !is_single, fit_err)?;
        if is_hole {
            holes.push(data);
        } else {
            outers.push(data);
        }
    }
    if outers.is_empty() {
        return Err("inset: coplanar patch has no outer boundary loop".into());
    }

    // Representative face properties for the merged patch (`patch[0]` is lowest index).
    let rep_f = &mesh.faces[patch[0]];
    let mut inner_tags = rep_f.tags.clone();
    if !inner_tags.iter().any(|t| t == "inner") {
        inner_tags.push("inner".into());
    }

    if is_single {
        let outer = &outers[0];
        let m = outer.orig_verts.len();
        let mut inner_verts: SmallVec<[usize; 4]> = SmallVec::with_capacity(m);
        for &(qx, qy) in &outer.inner_2d {
            inner_verts.push(out.add_vert(origin + u_ax * qx + v_ax * qy + nrm * depth));
        }
        for i in 0..m {
            let j = (i + 1) % m;
            let rfi = out.add_face(
                smallvec![outer.orig_verts[i], outer.orig_verts[j], inner_verts[j], inner_verts[i]],
                op_id,
                Some("rim"),
            );
            out.faces[rfi].mat_id = rep_f.mat_id;
            out.faces[rfi].crease_encode = rep_f.crease_encode;
            out.faces[rfi].slot = rep_f.slot.clone();
        }
        let ifi = out.add_face_with_tags(inner_verts, op_id, Some(rep_f.lineage), &inner_tags);
        out.faces[ifi].mat_id = rep_f.mat_id;
        out.faces[ifi].crease_encode = rep_f.crease_encode;
        out.faces[ifi].slot = rep_f.slot.clone();
        return Ok(());
    }

    // Assign each hole to its smallest-area enclosing outer contour.
    let mut outer_holes: Vec<Vec<usize>> = vec![Vec::new(); outers.len()];
    for (hi, h) in holes.iter().enumerate() {
        let mut best_oi: Option<(usize, f64)> = None;
        for (oi, o) in outers.iter().enumerate() {
            if point_in_poly_2d(h.orig_2d[0], &o.orig_2d) {
                if best_oi.is_none_or(|(_, a)| o.area < a) {
                    best_oi = Some((oi, o.area));
                }
            }
        }
        let Some((oi, _)) = best_oi else {
            return Err("inset: hole loop lies outside outer coplanar contour".into());
        };
        outer_holes[oi].push(hi);
    }

    // Helper to allocate offset vertices, emit rim quads, and capture collinear edge splits.
    let emit_loop = |ld: &InsetLoopData,
                     out: &mut PolyMesh,
                     edge_splits: &mut Vec<(usize, usize, Vec<usize>)>|
     -> Vec<usize> {
        let m = ld.orig_verts.len();
        let mut inner_ids = Vec::with_capacity(m);
        for &(qx, qy) in &ld.inner_2d {
            let p = origin + u_ax * qx + v_ax * qy + nrm * depth;
            let cp = Vec3::new(
                crate::det_math::canon_f64(p.x),
                crate::det_math::canon_f64(p.y),
                crate::det_math::canon_f64(p.z),
            );
            inner_ids.push(out.add_vert(cp));
        }
        for i in 0..m {
            let j = (i + 1) % m;
            let rfi = out.add_face(
                smallvec![ld.orig_verts[i], ld.orig_verts[j], inner_ids[j], inner_ids[i]],
                op_id,
                Some("rim"),
            );
            out.faces[rfi].mat_id = rep_f.mat_id;
            out.faces[rfi].crease_encode = rep_f.crease_encode;
            out.faces[rfi].slot = rep_f.slot.clone();
        }
        let n = ld.corner_positions.len();
        for r in 0..n {
            let c_start = ld.corner_positions[r];
            let c_end = ld.corner_positions[(r + 1) % n];
            let mut splits = Vec::new();
            let mut idx = (c_start + 1) % m;
            while idx != c_end {
                splits.push(inner_ids[idx]);
                idx = (idx + 1) % m;
            }
            if !splits.is_empty() {
                edge_splits.push((inner_ids[c_start], inner_ids[c_end], splits));
            }
        }
        ld.corner_positions.iter().map(|&idx| inner_ids[idx]).collect()
    };

    for (oi, outer) in outers.iter().enumerate() {
        let h_pts: Vec<Vec<(f64, f64)>> = outer_holes[oi]
            .iter()
            .map(|&hi| holes[hi].inner_corner_2d.clone())
            .collect();
        if let Err(e) = validate_extrude2d_contours(&outer.inner_corner_2d, &h_pts) {
            return Err(fit_err(&format!("invalid merged inset contour ({e})")));
        }

        let mut edge_splits: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        let outer_corner_ids = emit_loop(outer, out, &mut edge_splits);
        let mut h_ids = Vec::with_capacity(outer_holes[oi].len());
        for &hi in &outer_holes[oi] {
            h_ids.push(emit_loop(&holes[hi], out, &mut edge_splits));
        }

        let mut cap_tris = triangulate_planar_loops_with_holes(
            &outer.inner_corner_2d,
            &outer_corner_ids,
            &h_pts,
            &h_ids,
        );

        // Fan-split any cap triangle edge matching collinear rim vertices (1-to-1 watertight edge match).
        for (u, v, splits) in edge_splits {
            let mut found = None;
            for (ti, tri) in cap_tris.iter().enumerate() {
                if tri[0] == u && tri[1] == v {
                    found = Some((ti, tri[2]));
                    break;
                }
                if tri[1] == u && tri[2] == v {
                    found = Some((ti, tri[0]));
                    break;
                }
                if tri[2] == u && tri[0] == v {
                    found = Some((ti, tri[1]));
                    break;
                }
            }
            if let Some((ti, opp)) = found {
                let mut chain = Vec::with_capacity(splits.len() + 2);
                chain.push(u);
                chain.extend_from_slice(&splits);
                chain.push(v);
                cap_tris.swap_remove(ti);
                for k in 0..(chain.len() - 1) {
                    cap_tris.push([chain[k], chain[k + 1], opp]);
                }
            }
        }

        for tri in cap_tris {
            let ifi = out.add_face_with_tags(
                SmallVec::from_slice(&tri),
                op_id,
                Some(rep_f.lineage),
                &inner_tags,
            );
            out.faces[ifi].mat_id = rep_f.mat_id;
            out.faces[ifi].crease_encode = rep_f.crease_encode;
            out.faces[ifi].slot = rep_f.slot.clone();
        }
    }
    Ok(())
}

/// Inset selected faces uniformly inward by physical distance `amount` via exact
/// edge-normal / miter line intersections, merging adjacent coplanar boolean-triangulated
/// faces into unified planar contours (outer loop + hole loops) before offsetting.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
pub fn inset_faces(
    mesh: &PolyMesh,
    sel: &FaceSelector,
    amount: f64,
    depth: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !amount.is_finite() || amount <= 1e-9 {
        return Err(format!("inset amount must be finite and positive (got {amount})"));
    }
    if !depth.is_finite() {
        return Err("inset depth must be finite".into());
    }
    let selected: Vec<usize> = sel.select(mesh);
    if selected.is_empty() {
        return Err("inset: face selector matched 0 faces".into());
    }
    let mut is_sel = vec![false; mesh.faces.len()];
    for &fi in &selected {
        is_sel[fi] = true;
    }

    // Group selected faces into edge-connected coplanar patches (zero HashMaps).
    let ns = selected.len();
    let mut sel_normals = Vec::with_capacity(ns);
    for &fi in &selected {
        sel_normals.push(mesh.face_normal(fi));
    }
    let mut he: Vec<(u64, usize)> = Vec::with_capacity(ns * 4);
    for (li, &fi) in selected.iter().enumerate() {
        let fv = &mesh.faces[fi].verts;
        let k = fv.len();
        for i in 0..k {
            let a = fv[i];
            let b = fv[(i + 1) % k];
            if a != b {
                let (u, v) = if a < b { (a, b) } else { (b, a) };
                he.push((((u as u64) << 32) | (v as u64), li));
            }
        }
    }
    crate::det_math::sort_u64_usize(&mut he);
    let mut parent: Vec<u32> = (0..ns as u32).collect();
    let mut ei = 0;
    while ei < he.len() {
        let ek = he[ei].0;
        let mut ej = ei + 1;
        while ej < he.len() && he[ej].0 == ek {
            ej += 1;
        }
        if ej - ei == 2 {
            let l0 = he[ei].1;
            let l1 = he[ej - 1].1;
            let n0 = sel_normals[l0];
            let n1 = sel_normals[l1];
            if n0.len_sq() > 1e-12 && n1.len_sq() > 1e-12 && n0.dot(n1) >= 1.0 - 1e-5 {
                dsu_union(&mut parent, l0 as u32, l1 as u32);
            }
        }
        ei = ej;
    }

    let mut root_to_pid = vec![usize::MAX; ns];
    let mut patches: Vec<Vec<usize>> = Vec::new();
    for li in 0..ns {
        let r = dsu_find(&mut parent, li as u32) as usize;
        let pid = if root_to_pid[r] == usize::MAX {
            let id = patches.len();
            root_to_pid[r] = id;
            patches.push(Vec::new());
            id
        } else {
            root_to_pid[r]
        };
        patches[pid].push(selected[li]);
    }

    let fit_err = |msg: &str| format!("inset: amount ({amount}) {msg}");
    let mut out = PolyMesh::new();
    out.verts = mesh.verts.clone();
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.copy_flags_from(mesh);

    for (fi, f) in mesh.faces.iter().enumerate() {
        if !is_sel[fi] {
            out.faces.push(f.clone());
        }
    }

    for patch in &patches {
        inset_coplanar_patch(mesh, patch, amount, depth, op_id, &mut out, &fit_err)?;
    }
    out.ensure_outward_winding();
    Ok(out)
}

/// Exact polyhedral edge bevel supporting:
/// - Vertical edges on box/prismatic solids (exact circular corner fillet with `segments`)
/// - Top / bottom / outer rim edges on boxes, prisms, and cylinders (exact chamfer/fillet profile,
///   with optional bevel slope `angle_deg` relative to the horizontal plane)
/// - General sharp-edge bevels on arbitrary convex/manifold polyhedra.
pub fn bevel_edges(
    mesh: &PolyMesh,
    sel: &EdgeSelector,
    width: f64,
    segments: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    bevel_edges_with_angle(mesh, sel, width, segments, None, op_id)
}

/// Polyhedral edge bevel with optional explicit chamfer slope angle (`angle_deg` in `10..=80`).
pub fn bevel_edges_with_angle(
    mesh: &PolyMesh,
    sel: &EdgeSelector,
    width: f64,
    segments: usize,
    angle_deg: Option<f64>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !width.is_finite() || width < 0.0 {
        return Err(format!("bevel width must be finite and non-negative (got {width})"));
    }
    if let Some(ang) = angle_deg {
        if !ang.is_finite() || !(10.0..=80.0).contains(&ang) {
            return Err(format!("bevel angle must be in 10..=80 degrees (got {ang})"));
        }
    }
    if width <= 1e-7 {
        return Ok(mesh.clone());
    }
    let segments = segments.clamp(1, 8);
    let edges = sel.select(mesh);
    if edges.is_empty() {
        return Err("bevel: edge selector matched 0 edges".into());
    }

    // Specialized exact path 1: Vertical edges of a Z-prism/box (including holed & notched prisms)
    if matches!(sel, EdgeSelector::Vertical) {
        if let Some(mut filleted) = try_bevel_vertical_prism(mesh, width, segments, op_id) {
            filleted.copy_flags_from(mesh);
            return Ok(filleted);
        }
    }

    // Specialized exact path 2: TopRim / BottomRim / OuterRim on a Z-prism/box/cylinder
    if matches!(
        sel,
        EdgeSelector::TopRim | EdgeSelector::BottomRim | EdgeSelector::OuterRim
    ) {
        let do_top = matches!(sel, EdgeSelector::TopRim | EdgeSelector::OuterRim);
        let do_bot = matches!(sel, EdgeSelector::BottomRim | EdgeSelector::OuterRim);
        if let Some(mut beveled) = try_bevel_z_rims(mesh, width, segments, angle_deg, do_top, do_bot, op_id) {
            beveled.copy_flags_from(mesh);
            return Ok(beveled);
        }
    }

    // General path: chamfer/bevel arbitrary selected sharp edges via coplanar-patch splitting
    bevel_general_polyhedron(mesh, &edges, width, op_id).map(|mut m| {
        m.copy_flags_from(mesh);
        m
    })
}

fn chain_2d_boundary_loops(
    mesh: &PolyMesh,
    face_indices: &[usize],
    reverse_cw_to_ccw: bool,
    xy_tol: f64,
) -> Option<(Vec<(f64, f64)>, Vec<Vec<(f64, f64)>>)> {
    let loops = extract_face_set_boundary_loops(mesh, face_indices)?;
    let mut outers: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut holes: Vec<Vec<(f64, f64)>> = Vec::new();

    for raw in loops {
        let mut pts: Vec<(f64, f64)> = raw.into_iter().map(|vi| (mesh.verts[vi].x, mesh.verts[vi].y)).collect();
        if reverse_cw_to_ccw {
            pts.reverse();
        }
        // Simplify collinear consecutive vertices along straight runs
        let mut changed = true;
        while changed && pts.len() > 3 {
            changed = false;
            let n = pts.len();
            for i in 0..n {
                let a = pts[(i + n - 1) % n];
                let b = pts[i];
                let c = pts[(i + 1) % n];
                let e1 = (b.0 - a.0, b.1 - a.1);
                let e2 = (c.0 - b.0, c.1 - b.1);
                let l1 = crate::det_math::hypot(e1.0, e1.1);
                let l2 = crate::det_math::hypot(e2.0, e2.1);
                if l1 < xy_tol || l2 < xy_tol {
                    pts.remove(i);
                    changed = true;
                    break;
                }
                let u1 = (e1.0 / l1, e1.1 / l1);
                let u2 = (e2.0 / l2, e2.1 / l2);
                if (u1.0 * u2.1 - u1.1 * u2.0).abs() < 1e-5 && (u1.0 * u2.0 + u1.1 * u2.1) > 0.9999 {
                    pts.remove(i);
                    changed = true;
                    break;
                }
            }
        }
        if pts.len() < 3 {
            return None;
        }
        let area = poly_area_2d(&pts);
        if area > 0.0 {
            outers.push(pts);
        } else if area < 0.0 {
            holes.push(pts);
        } else {
            return None;
        }
    }

    if outers.len() != 1 {
        return None;
    }
    Some((outers.into_iter().next().unwrap(), holes))
}

/// Extract outer CCW loop + 0..N inner CW hole loops of any pure Z-prism (`z0..z1`)
/// with only horizontal top/bottom faces and vertical walls.
fn extract_z_prism_profile(
    mesh: &PolyMesh,
    z_tol: f64,
) -> Option<(f64, f64, Vec<(f64, f64)>, Vec<Vec<(f64, f64)>>)> {
    let bb = mesh.aabb();
    let z0 = bb.min.z;
    let z1 = bb.max.z;
    let h = z1 - z0;
    if h < 1e-9 || mesh.faces.is_empty() {
        return None;
    }
    let xy_tol = (1e-5 * bb.size().x.max(bb.size().y)).max(1e-9);
    let mut top_faces = Vec::new();
    let mut bot_faces = Vec::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = mesh.face_normal(fi);
        if n.len_sq() < 1e-12 {
            return None;
        }
        if n.z > 0.99 && f.verts.iter().all(|&vi| (mesh.verts[vi].z - z1).abs() < z_tol) {
            top_faces.push(fi);
        } else if n.z < -0.99 && f.verts.iter().all(|&vi| (mesh.verts[vi].z - z0).abs() < z_tol) {
            bot_faces.push(fi);
        } else if n.z.abs() < 0.01
            && f.verts
                .iter()
                .all(|&vi| (mesh.verts[vi].z - z0).abs() < z_tol || (mesh.verts[vi].z - z1).abs() < z_tol)
        {
            // vertical side/hole wall
        } else {
            return None;
        }
    }
    if top_faces.is_empty() || bot_faces.is_empty() {
        return None;
    }
    let (top_outer, top_holes) = chain_2d_boundary_loops(mesh, &top_faces, false, xy_tol)?;
    let (bot_outer, bot_holes) = chain_2d_boundary_loops(mesh, &bot_faces, true, xy_tol)?;
    if top_holes.len() != bot_holes.len() {
        return None;
    }
    let top_area = poly_area_2d(&top_outer) + top_holes.iter().map(|hp| poly_area_2d(hp)).sum::<f64>();
    let bot_area = poly_area_2d(&bot_outer) + bot_holes.iter().map(|hp| poly_area_2d(hp)).sum::<f64>();
    if top_area <= 0.0 || (top_area - bot_area).abs() > 1e-4 * poly_area_2d(&top_outer).abs().max(1e-9) {
        return None;
    }
    Some((z0, z1, top_outer, top_holes))
}

fn fillet_loop_2d(poly: &[(f64, f64)], radius: f64, segments: usize, xy_scale: f64) -> Option<Vec<(f64, f64)>> {
    let n = poly.len();
    if n < 3 {
        return None;
    }
    let mut rounded: Vec<(f64, f64)> = Vec::with_capacity(n * (segments + 1));
    let dup_tol = (1e-9 * xy_scale).max(1e-12);
    let push_pt = |out: &mut Vec<(f64, f64)>, pt: (f64, f64)| {
        if out.last().map_or(true, |&prev| crate::det_math::hypot(pt.0 - prev.0, pt.1 - prev.1) > dup_tol) {
            out.push(pt);
        }
    };

    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        let e1 = (prev.0 - curr.0, prev.1 - curr.1);
        let e2 = (next.0 - curr.0, next.1 - curr.1);
        let l1 = crate::det_math::hypot(e1.0, e1.1);
        let l2 = crate::det_math::hypot(e2.0, e2.1);
        if l1 < 1e-6 * xy_scale || l2 < 1e-6 * xy_scale {
            return None;
        }
        let u1 = (e1.0 / l1, e1.1 / l1);
        let u2 = (e2.0 / l2, e2.1 / l2);
        let dot = (u1.0 * u2.0 + u1.1 * u2.1).clamp(-1.0, 1.0);
        // Preserve smooth circular curve vertices (>= 165 deg) without adding micro-segments
        if dot <= -0.965 {
            push_pt(&mut rounded, curr);
            continue;
        }
        let d = radius.min(l1 * 0.45).min(l2 * 0.45);
        let p_start = (curr.0 + u1.0 * d, curr.1 + u1.1 * d);
        let p_end = (curr.0 + u2.0 * d, curr.1 + u2.1 * d);

        if segments == 1 {
            push_pt(&mut rounded, p_start);
            push_pt(&mut rounded, p_end);
        } else {
            let half_angle = crate::det_math::acos(dot.clamp(-0.999, 0.999)) * 0.5;
            let tan_half = crate::det_math::tan(half_angle);
            let arc_r = d * tan_half;
            let bis = (u1.0 + u2.0, u1.1 + u2.1);
            let bl = crate::det_math::hypot(bis.0, bis.1);
            if bl < 1e-6 {
                push_pt(&mut rounded, p_start);
                push_pt(&mut rounded, p_end);
                continue;
            }
            let dist_c = d / crate::det_math::cos(half_angle);
            let center = (curr.0 + (bis.0 / bl) * dist_c, curr.1 + (bis.1 / bl) * dist_c);
            let a0 = crate::det_math::atan2(p_start.1 - center.1, p_start.0 - center.0);
            let mut a1 = crate::det_math::atan2(p_end.1 - center.1, p_end.0 - center.0);
            let mut da = a1 - a0;
            while da > PI {
                da -= 2.0 * PI;
            }
            while da < -PI {
                da += 2.0 * PI;
            }
            a1 = a0 + da;
            for s in 0..=segments {
                let t = (s as f64) / (segments as f64);
                let a = a0 + (a1 - a0) * t;
                let (sa, ca) = crate::det_math::sin_cos(a);
                push_pt(&mut rounded, (center.0 + arc_r * ca, center.1 + arc_r * sa));
            }
        }
    }
    while rounded.len() > 3
        && crate::det_math::hypot(rounded[0].0 - rounded.last().unwrap().0, rounded[0].1 - rounded.last().unwrap().1) <= dup_tol
    {
        rounded.pop();
    }
    if rounded.len() >= 3 { Some(rounded) } else { None }
}

/// Exact 2D corner-fillet + Z-extrusion for vertical edges of an axis-aligned Z-prism/box
/// (supporting single-face, notched, and through-holed prisms).
fn try_bevel_vertical_prism(
    mesh: &PolyMesh,
    radius: f64,
    segments: usize,
    op_id: u32,
) -> Option<PolyMesh> {
    let bb = mesh.aabb();
    let h = bb.size().z;
    if h < 1e-9 {
        return None;
    }
    let z_tol = (1e-4 * h).max(1e-9);
    let xy_scale = bb.size().x.max(bb.size().y).max(1e-9);
    let (z0, z1, outer, holes) = extract_z_prism_profile(mesh, z_tol)?;

    let mut cur_r = radius;
    for _attempt in 0..5 {
        if let Some(outer_r) = fillet_loop_2d(&outer, cur_r, segments, xy_scale) {
            let mut holes_r = Vec::with_capacity(holes.len());
            let mut ok = true;
            for hole in &holes {
                if let Some(hr) = fillet_loop_2d(hole, cur_r, segments, xy_scale) {
                    holes_r.push(hr);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && validate_outer_and_holes_2d(&outer_r, &holes_r) {
                let mut res = if holes_r.is_empty() {
                    make_extrude_2d(&outer_r, z0, z1, op_id).ok()?
                } else {
                    make_extrude_2d_with_holes(&outer_r, &holes_r, z0, z1, op_id).ok()?
                };
                res.materials = mesh.materials.clone();
                res.smooth_angle_deg = mesh.smooth_angle_deg;
                res.weighted_normals = mesh.weighted_normals;
                if let Some(f0) = mesh.faces.first() {
                    let (mid, cc) = (f0.mat_id, f0.crease_encode);
                    for f in &mut res.faces {
                        f.mat_id = mid;
                        f.crease_encode = cc;
                    }
                }
                res.tag_all_faces("bevel");
                return Some(res);
            }
        }
        cur_r *= 0.5;
    }
    None
}

/// Extract ordered horizontal rings `(poly_xy, z)` from bottom face to top face on a Z-prism
/// (including prisms that already have a top or bottom bevel!). Returns `None` if mesh is not a layered Z-prism.
fn extract_z_prism_rings(mesh: &PolyMesh, bot_fi: usize, top_fi: usize, z_tol: f64) -> Option<Vec<(Vec<(f64, f64)>, f64)>> {
    let bot_raw = &mesh.faces[bot_fi].verts;
    let top_raw = &mesh.faces[top_fi].verts;
    let n = bot_raw.len();
    if n < 3 || top_raw.len() != n {
        return None;
    }
    // Bottom face normal points -Z, so reversing gives CCW order looking from +Z
    let mut cur_ring: Vec<usize> = bot_raw.iter().rev().copied().collect();
    let mut visited_faces = vec![false; mesh.faces.len()];
    visited_faces[bot_fi] = true;
    visited_faces[top_fi] = true;

    // Build fast edge -> incident faces lookup
    let adj = mesh.build_adjacency();
    let mut rings: Vec<(Vec<(f64, f64)>, f64)> = Vec::new();
    let ring_to_xy_z = |ring: &[usize]| -> Option<(Vec<(f64, f64)>, f64)> {
        let z = mesh.verts[ring[0]].z;
        let mut pts = Vec::with_capacity(ring.len());
        for &vi in ring {
            let p = mesh.verts[vi];
            if (p.z - z).abs() > z_tol {
                return None;
            }
            pts.push((p.x, p.y));
        }
        Some((pts, z))
    };
    rings.push(ring_to_xy_z(&cur_ring)?);

    let mut top_set = vec![false; mesh.verts.len()];
    for &v in top_raw {
        top_set[v] = true;
    }
    for _step in 0..64 {
        if cur_ring.iter().all(|&v| top_set[v]) {
            break;
        }
        let mut next_ring = vec![usize::MAX; n];
        for j in 0..n {
            let u = cur_ring[j];
            let v = cur_ring[(j + 1) % n];
            let inc = adj.edge_faces.get(&edge_key(u, v))?;
            let quad_fi = *inc.iter().find(|&&fi| !visited_faces[fi])?;
            let qv = &mesh.faces[quad_fi].verts;
            if qv.len() != 4 {
                return None;
            }
            // Find the edge opposite to (u, v) in quad `qv`
            let pos_u = qv.iter().position(|&x| x == u)?;
            let pos_v = qv.iter().position(|&x| x == v)?;
            let (u_up, v_up) = if (pos_u + 1) % 4 == pos_v {
                (qv[(pos_u + 3) % 4], qv[(pos_v + 1) % 4])
            } else if (pos_v + 1) % 4 == pos_u {
                (qv[(pos_u + 1) % 4], qv[(pos_v + 3) % 4])
            } else {
                return None;
            };
            if next_ring[j] != usize::MAX && next_ring[j] != u_up {
                return None;
            }
            next_ring[j] = u_up;
            let nj = (j + 1) % n;
            if next_ring[nj] != usize::MAX && next_ring[nj] != v_up {
                return None;
            }
            next_ring[nj] = v_up;
        }
        if next_ring.iter().any(|&x| x == usize::MAX) {
            return None;
        }
        // Mark strip quads visited
        for j in 0..n {
            let u = cur_ring[j];
            let v = cur_ring[(j + 1) % n];
            if let Some(inc) = adj.edge_faces.get(&edge_key(u, v)) {
                for &fi in inc {
                    visited_faces[fi] = true;
                }
            }
        }
        rings.push(ring_to_xy_z(&next_ring)?);
        cur_ring = next_ring;
    }
    if rings.len() < 2 || !cur_ring.iter().all(|&v| top_set[v]) {
        return None;
    }
    Some(rings)
}

fn inset_ccw_poly(poly: &[(f64, f64)], inset_d: f64) -> Vec<(f64, f64)> {
    if inset_d <= 1e-9 {
        return poly.to_vec();
    }
    let n = poly.len();
    let mut cx = 0.0;
    let mut cy = 0.0;
    for &(x, y) in poly {
        cx += x;
        cy += y;
    }
    cx /= n as f64;
    cy /= n as f64;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        let e1 = (curr.0 - prev.0, curr.1 - prev.1);
        let e2 = (next.0 - curr.0, next.1 - curr.1);
        let l1 = crate::det_math::hypot(e1.0, e1.1).max(1e-9);
        let l2 = crate::det_math::hypot(e2.0, e2.1).max(1e-9);
        // Inward normals for CCW polygon: (-ey, ex)
        let n1 = (-e1.1 / l1, e1.0 / l1);
        let n2 = (-e2.1 / l2, e2.0 / l2);
        let denom = 1.0 + n1.0 * n2.0 + n1.1 * n2.1;
        if denom > 0.1 {
            let mx = (n1.0 + n2.0) / denom;
            let my = (n1.1 + n2.1) / denom;
            out.push((curr.0 + mx * inset_d, curr.1 + my * inset_d));
        } else {
            let dx = cx - curr.0;
            let dy = cy - curr.1;
            let dl = crate::det_math::hypot(dx, dy).max(1e-9);
            out.push((curr.0 + dx / dl * inset_d, curr.1 + dy / dl * inset_d));
        }
    }
    out
}

/// Compute a conservative upper bound on inward 2D polygon inset distance so opposite edges
/// cannot cross and no edge can invert during `try_bevel_z_rims`.
fn max_safe_poly_inset(poly: &[(f64, f64)]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    // Precompute miter directions matching `inset_ccw_poly`
    let mut cx = 0.0;
    let mut cy = 0.0;
    for &(x, y) in poly {
        cx += x;
        cy += y;
    }
    cx /= n as f64;
    cy /= n as f64;

    let mut miters = Vec::with_capacity(n);
    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        let e1 = (curr.0 - prev.0, curr.1 - prev.1);
        let e2 = (next.0 - curr.0, next.1 - curr.1);
        let l1 = crate::det_math::hypot(e1.0, e1.1).max(1e-9);
        let l2 = crate::det_math::hypot(e2.0, e2.1).max(1e-9);
        let n1 = (-e1.1 / l1, e1.0 / l1);
        let n2 = (-e2.1 / l2, e2.0 / l2);
        let denom = 1.0 + n1.0 * n2.0 + n1.1 * n2.1;
        if denom > 0.1 {
            miters.push(((n1.0 + n2.0) / denom, (n1.1 + n2.1) / denom));
        } else {
            let dx = cx - curr.0;
            let dy = cy - curr.1;
            let dl = crate::det_math::hypot(dx, dy).max(1e-9);
            miters.push((dx / dl, dy / dl));
        }
    }

    let mut max_d = f64::INFINITY;
    // 1. Edge-collapse bound: keep every edge >= 10% of its original length
    for i in 0..n {
        let j = (i + 1) % n;
        let ex = poly[j].0 - poly[i].0;
        let ey = poly[j].1 - poly[i].1;
        let elen = crate::det_math::hypot(ex, ey);
        if elen < 1e-12 {
            continue;
        }
        let tx = ex / elen;
        let ty = ey / elen;
        let shrink_rate = (miters[i].0 * tx + miters[i].1 * ty) - (miters[j].0 * tx + miters[j].1 * ty);
        if shrink_rate > 1e-9 {
            max_d = max_d.min(0.9 * elen / shrink_rate);
        }
    }

    // 2. Opposite-edge clearance bound: prevent vertex/edge collisions across thin walls & rods
    let point_seg_dist = |p: (f64, f64), a: (f64, f64), b: (f64, f64)| -> f64 {
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let l2 = dx * dx + dy * dy;
        if l2 < 1e-18 {
            return crate::det_math::hypot(p.0 - a.0, p.1 - a.1);
        }
        let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l2).clamp(0.0, 1.0);
        let qx = a.0 + dx * t;
        let qy = a.1 + dy * t;
        crate::det_math::hypot(p.0 - qx, p.1 - qy)
    };
    if n <= 128 {
        for i in 0..n {
            let p = poly[i];
            let mi = miters[i];
            let prev_edge = (i + n - 1) % n;
            for e in 0..n {
                if e == i || e == prev_edge {
                    continue;
                }
                let a = poly[e];
                let b = poly[(e + 1) % n];
                let ex = b.0 - a.0;
                let ey = b.1 - a.1;
                let el = crate::det_math::hypot(ex, ey);
                if el < 1e-12 {
                    continue;
                }
                // Only check opposing walls (whose inward normal faces opposite to vertex miter)
                let ne = (-ey / el, ex / el);
                if mi.0 * ne.0 + mi.1 * ne.1 >= -0.1 {
                    continue;
                }
                let dist = point_seg_dist(p, a, b);
                // Two opposite walls approach each other at speed ~2*d, so clamp at 0.45 * clearance
                max_d = max_d.min(0.45 * dist);
            }
        }
    } else {
        // O(n) fallback for very dense polygons: distance from centroid to each edge
        for e in 0..n {
            let dist = point_seg_dist((cx, cy), poly[e], poly[(e + 1) % n]);
            max_d = max_d.min(0.9 * dist);
        }
    }

    if max_d.is_finite() {
        max_d.max(0.0)
    } else {
        0.0
    }
}

fn min_loop_distance_2d(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    let pt_seg = |p: (f64, f64), s0: (f64, f64), s1: (f64, f64)| -> f64 {
        let dx = s1.0 - s0.0;
        let dy = s1.1 - s0.1;
        let l2 = dx * dx + dy * dy;
        if l2 < 1e-24 {
            return crate::det_math::hypot(p.0 - s0.0, p.1 - s0.1);
        }
        let t = (((p.0 - s0.0) * dx + (p.1 - s0.1) * dy) / l2).clamp(0.0, 1.0);
        crate::det_math::hypot(p.0 - (s0.0 + dx * t), p.1 - (s0.1 + dy * t))
    };
    let mut best = f64::INFINITY;
    for &p in a {
        for j in 0..b.len() {
            best = best.min(pt_seg(p, b[j], b[(j + 1) % b.len()]));
        }
    }
    for &p in b {
        for i in 0..a.len() {
            best = best.min(pt_seg(p, a[i], a[(i + 1) % a.len()]));
        }
    }
    best
}

fn max_safe_hole_expand(hole: &[(f64, f64)]) -> f64 {
    let n = hole.len();
    if n < 3 {
        return 0.0;
    }
    let mut miters = Vec::with_capacity(n);
    for i in 0..n {
        let prev = hole[(i + n - 1) % n];
        let curr = hole[i];
        let next = hole[(i + 1) % n];
        let e1 = (curr.0 - prev.0, curr.1 - prev.1);
        let e2 = (next.0 - curr.0, next.1 - curr.1);
        let l1 = crate::det_math::hypot(e1.0, e1.1).max(1e-9);
        let l2 = crate::det_math::hypot(e2.0, e2.1).max(1e-9);
        let n1 = (-e1.1 / l1, e1.0 / l1);
        let n2 = (-e2.1 / l2, e2.0 / l2);
        let denom = 1.0 + n1.0 * n2.0 + n1.1 * n2.1;
        if denom > 0.1 {
            miters.push(((n1.0 + n2.0) / denom, (n1.1 + n2.1) / denom));
        } else {
            miters.push(((n1.0 + n2.0) * 0.5, (n1.1 + n2.1) * 0.5));
        }
    }
    let mut max_d = f64::INFINITY;
    for i in 0..n {
        let j = (i + 1) % n;
        let ex = hole[j].0 - hole[i].0;
        let ey = hole[j].1 - hole[i].1;
        let elen = crate::det_math::hypot(ex, ey);
        if elen < 1e-12 {
            continue;
        }
        let tx = ex / elen;
        let ty = ey / elen;
        let shrink_rate = (miters[i].0 * tx + miters[i].1 * ty) - (miters[j].0 * tx + miters[j].1 * ty);
        if shrink_rate > 1e-9 {
            max_d = max_d.min(0.9 * elen / shrink_rate);
        }
    }
    if max_d.is_finite() { max_d.max(0.0) } else { f64::INFINITY }
}

fn push_bevel_end_rings(
    poly: &[(f64, f64)],
    z_end: f64,
    w: f64,
    tan_slope: f64,
    is_top: bool,
    segments: usize,
    out: &mut Vec<(Vec<(f64, f64)>, f64, &'static str)>,
) {
    let dz_total = w * tan_slope;
    for s in 0..=segments {
        let t = (s as f64) / (segments as f64);
        let (ins, dz) = if segments == 1 {
            if is_top {
                (w * t, dz_total * (1.0 - t))
            } else {
                (w * (1.0 - t), dz_total * t)
            }
        } else {
            let a = t * PI * 0.5;
            let (sa, ca) = crate::det_math::sin_cos(a);
            if is_top {
                (w * (1.0 - ca), dz_total * (1.0 - sa))
            } else {
                (w * (1.0 - sa), dz_total * (1.0 - ca))
            }
        };
        let z = if is_top { z_end - dz } else { z_end + dz };
        let tag = if is_top && s == 0 { "side" } else { "bevel" };
        out.push((inset_ccw_poly(poly, ins), z, tag));
    }
}

fn dedup_z_rings<'a>(
    rings: Vec<(Vec<(f64, f64)>, f64, &'a str)>,
    xy_tol: f64,
) -> Vec<(Vec<(f64, f64)>, f64, &'a str)> {
    let mut clean: Vec<(Vec<(f64, f64)>, f64, &'a str)> = Vec::with_capacity(rings.len());
    for r in rings {
        if let Some(prev) = clean.last() {
            if (prev.1 - r.1).abs() < 1e-7
                && prev.0.iter().zip(r.0.iter()).all(|(p, q)| crate::det_math::hypot(p.0 - q.0, p.1 - q.1) < xy_tol)
            {
                continue;
            }
        }
        clean.push(r);
    }
    clean
}

/// Exact top and/or bottom perimeter bevel on a Z-prism (box, hex prism, cylinder, holed/notched prism).
/// Preserves any existing bevel on the opposite rim so chained `bevel(top_rim) | bevel(bottom_rim)`
/// produces exact, non-shrinking geometry identical to `bevel(outer_rim)`.
fn try_bevel_z_rims(
    mesh: &PolyMesh,
    width: f64,
    segments: usize,
    angle_deg: Option<f64>,
    do_top: bool,
    do_bot: bool,
    op_id: u32,
) -> Option<PolyMesh> {
    let bb = mesh.aabb();
    let z0 = bb.min.z;
    let z1 = bb.max.z;
    let h = z1 - z0;
    if h < 1e-9 {
        return None;
    }
    let tan_slope = angle_deg
        .map(|d| crate::det_math::tan(crate::det_math::to_radians(d.clamp(10.0, 80.0))))
        .unwrap_or(1.0);
    let rep_mat = mesh.faces.first().map(|f| f.mat_id).unwrap_or(0);
    let rep_crease = mesh.faces.first().map(|f| f.crease_encode).unwrap_or(0);
    let z_tol = (1e-4 * h).max(1e-9);
    let xy_tol = (1e-5 * bb.size().x.max(bb.size().y)).max(1e-9);
    let top_faces: Vec<usize> = (0..mesh.faces.len())
        .filter(|&fi| mesh.face_normal(fi).z > 0.99 && (mesh.face_centroid(fi).z - z1).abs() < z_tol)
        .collect();
    let bot_faces: Vec<usize> = (0..mesh.faces.len())
        .filter(|&fi| mesh.face_normal(fi).z < -0.99 && (mesh.face_centroid(fi).z - z0).abs() < z_tol)
        .collect();

    if top_faces.len() == 1 && bot_faces.len() == 1 {
        if let Some(existing) = extract_z_prism_rings(mesh, bot_faces[0], top_faces[0], z_tol) {
            let n = existing[0].0.len();
            let k = existing.len();

            // Helper: check if two consecutive rings have identical XY (i.e. a vertical side wall)
            let is_same_xy = |a: &[(f64, f64)], b: &[(f64, f64)]| -> bool {
                a.iter().zip(b.iter()).all(|(p, q)| crate::det_math::hypot(p.0 - q.0, p.1 - q.1) < xy_tol)
            };

            let mut final_rings: Vec<(Vec<(f64, f64)>, f64, &str)> = Vec::new();
            let bot_avail = existing[1].1 - existing[0].1;
            let top_avail = existing[k - 1].1 - existing[k - 2].1;
            let bot_is_vert = is_same_xy(&existing[0].0, &existing[1].0);
            let top_is_vert = is_same_xy(&existing[k - 2].0, &existing[k - 1].0);
            let bot_xy_max = max_safe_poly_inset(&existing[0].0);
            let top_xy_max = max_safe_poly_inset(&existing[k - 1].0);

            let (w_bot, w_top) = if k == 2 && do_top && do_bot {
                let w = width
                    .min((h * 0.45) / tan_slope)
                    .min(bot_xy_max)
                    .min(top_xy_max);
                (w, w)
            } else {
                let wb = width.min((bot_avail * 0.9) / tan_slope).min(bot_xy_max);
                let wt = width.min((top_avail * 0.9) / tan_slope).min(top_xy_max);
                (wb, wt)
            };

            if do_bot && bot_is_vert && w_bot > 1e-7 {
                push_bevel_end_rings(&existing[0].0, z0, w_bot, tan_slope, false, segments, &mut final_rings);
            } else {
                final_rings.push((existing[0].0.clone(), existing[0].1, "side"));
            }

            for idx in 1..(k - 1) {
                let tag = if is_same_xy(&existing[idx - 1].0, &existing[idx].0) {
                    "side"
                } else {
                    "bevel"
                };
                final_rings.push((existing[idx].0.clone(), existing[idx].1, tag));
            }

            if do_top && top_is_vert && w_top > 1e-7 {
                push_bevel_end_rings(&existing[k - 1].0, z1, w_top, tan_slope, true, segments, &mut final_rings);
            } else {
                let tag = if is_same_xy(&existing[k - 2].0, &existing[k - 1].0) {
                    "side"
                } else {
                    "bevel"
                };
                final_rings.push((existing[k - 1].0.clone(), existing[k - 1].1, tag));
            }

            let clean_rings = dedup_z_rings(final_rings, xy_tol);

            let mut m = PolyMesh::new();
            m.materials = mesh.materials.clone();
            m.smooth_angle_deg = mesh.smooth_angle_deg;
            m.weighted_normals = mesh.weighted_normals;
            m.copy_flags_from(mesh);
            let mut rings: Vec<Vec<usize>> = Vec::with_capacity(clean_rings.len());
            for (p2, z, _) in &clean_rings {
                let mut ring = Vec::with_capacity(n);
                for &(x, y) in p2 {
                    ring.push(m.add_vert(Vec3::new(x, y, *z)));
                }
                rings.push(ring);
            }

            let bot_rev: SmallVec<[usize; 4]> = rings[0].iter().rev().copied().collect();
            let bfi = m.add_face(bot_rev, op_id, Some("bottom"));
            m.faces[bfi].mat_id = rep_mat;
            m.faces[bfi].crease_encode = rep_crease;
            for i in 0..(rings.len() - 1) {
                let tag = clean_rings[i + 1].2;
                for j in 0..n {
                    let nj = (j + 1) % n;
                    let sfi = m.add_face(
                        smallvec![rings[i][j], rings[i][nj], rings[i + 1][nj], rings[i + 1][j]],
                        op_id,
                        Some(tag),
                    );
                    m.faces[sfi].mat_id = rep_mat;
                    m.faces[sfi].crease_encode = rep_crease;
                }
            }
            let top_f: SmallVec<[usize; 4]> = rings.last().unwrap().iter().copied().collect();
            let tfi = m.add_face(top_f, op_id, Some("top"));
            m.faces[tfi].mat_id = rep_mat;
            m.faces[tfi].crease_encode = rep_crease;
            m.ensure_outward_winding();
            return Some(m);
        }
    }

    // Holed / notched Z-prism path
    let (z0, z1, outer, holes) = extract_z_prism_profile(mesh, z_tol)?;
    let mut min_clr = f64::INFINITY;
    for (hi, hole) in holes.iter().enumerate() {
        min_clr = min_clr.min(min_loop_distance_2d(&outer, hole));
        for hj in (hi + 1)..holes.len() {
            min_clr = min_clr.min(min_loop_distance_2d(hole, &holes[hj]));
        }
    }
    let clr_cap = if min_clr.is_finite() { 0.45 * min_clr } else { f64::INFINITY };
    let mut hole_cap = f64::INFINITY;
    for hole in &holes {
        hole_cap = hole_cap.min(max_safe_hole_expand(hole));
    }
    let h_cap = if do_top && do_bot {
        (h * 0.45) / tan_slope
    } else {
        (h * 0.9) / tan_slope
    };
    let w_safe = width
        .min(h_cap)
        .min(max_safe_poly_inset(&outer))
        .min(hole_cap)
        .min(clr_cap);
    if w_safe <= 1e-7 {
        return None;
    }

    let build_stack = |loop_2d: &[(f64, f64)]| -> Vec<(Vec<(f64, f64)>, f64, &str)> {
        let mut stack: Vec<(Vec<(f64, f64)>, f64, &str)> = Vec::new();
        if do_bot {
            push_bevel_end_rings(loop_2d, z0, w_safe, tan_slope, false, segments, &mut stack);
        } else {
            stack.push((loop_2d.to_vec(), z0, "side"));
        }
        if do_top {
            push_bevel_end_rings(loop_2d, z1, w_safe, tan_slope, true, segments, &mut stack);
        } else {
            stack.push((loop_2d.to_vec(), z1, "side"));
        }
        dedup_z_rings(stack, xy_tol)
    };

    let outer_stack = build_stack(&outer);
    let hole_stacks: Vec<_> = holes.iter().map(|h| build_stack(h)).collect();

    let bot_holes_2d: Vec<Vec<(f64, f64)>> = hole_stacks.iter().map(|st| st[0].0.clone()).collect();
    let top_holes_2d: Vec<Vec<(f64, f64)>> = hole_stacks.iter().map(|st| st.last().unwrap().0.clone()).collect();
    if !validate_outer_and_holes_2d(&outer_stack[0].0, &bot_holes_2d)
        || !validate_outer_and_holes_2d(&outer_stack.last().unwrap().0, &top_holes_2d)
    {
        return None;
    }

    let mut m = PolyMesh::new();
    m.materials = mesh.materials.clone();
    m.smooth_angle_deg = mesh.smooth_angle_deg;
    m.weighted_normals = mesh.weighted_normals;
    m.copy_flags_from(mesh);
    let add_stack = |m: &mut PolyMesh, stack: &[(Vec<(f64, f64)>, f64, &str)], wall_tag: &str| -> Vec<Vec<usize>> {
        let mut rings = Vec::with_capacity(stack.len());
        for (pts, z, _) in stack {
            let mut ring = Vec::with_capacity(pts.len());
            for &(x, y) in pts {
                ring.push(m.add_vert(Vec3::new(x, y, *z)));
            }
            rings.push(ring);
        }
        let n = rings[0].len();
        for i in 0..(rings.len() - 1) {
            let tag = if stack[i + 1].2 == "bevel" { "bevel" } else { wall_tag };
            for j in 0..n {
                let nj = (j + 1) % n;
                let sfi = m.add_face(
                    smallvec![rings[i][j], rings[i][nj], rings[i + 1][nj], rings[i + 1][j]],
                    op_id,
                    Some(tag),
                );
                m.faces[sfi].mat_id = rep_mat;
                m.faces[sfi].crease_encode = rep_crease;
            }
        }
        rings
    };

    let outer_rings = add_stack(&mut m, &outer_stack, "side");
    let mut bot_hole_ids = Vec::with_capacity(hole_stacks.len());
    let mut top_hole_ids = Vec::with_capacity(hole_stacks.len());
    for h_st in &hole_stacks {
        let hr = add_stack(&mut m, h_st, "hole");
        bot_hole_ids.push(hr[0].clone());
        top_hole_ids.push(hr.last().unwrap().clone());
    }

    let bot_tris = triangulate_planar_loops_with_holes(&outer_stack[0].0, &outer_rings[0], &bot_holes_2d, &bot_hole_ids);
    let top_tris = triangulate_planar_loops_with_holes(
        &outer_stack.last().unwrap().0,
        outer_rings.last().unwrap(),
        &top_holes_2d,
        &top_hole_ids,
    );
    for [a, b, c] in bot_tris {
        let fi = m.add_face(smallvec![a, c, b], op_id, Some("bottom"));
        m.faces[fi].mat_id = rep_mat;
        m.faces[fi].crease_encode = rep_crease;
    }
    for [a, b, c] in top_tris {
        let fi = m.add_face(smallvec![a, b, c], op_id, Some("top"));
        m.faces[fi].mat_id = rep_mat;
        m.faces[fi].crease_encode = rep_crease;
    }

    m.ensure_outward_winding();
    if crate::boolean::has_self_intersections(&m) {
        return None;
    }
    Some(m)
}

/// General polyhedral chamfer for arbitrary selected edges using coplanar-patch vertex offsets.
fn bevel_general_polyhedron(
    mesh: &PolyMesh,
    selected_edges: &[(usize, usize)],
    width: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let adj = mesh.build_adjacency();
    let mut sharp_sel: Vec<(usize, usize)> = Vec::new();
    for &e in selected_edges {
        let ek = edge_key(e.0, e.1);
        if let Some(inc) = adj.edge_faces.get(&ek) {
            if inc.len() == 2 && mesh.dihedral_angle(inc[0], inc[1]) > 1e-2 {
                sharp_sel.push(ek);
            }
        }
    }
    sharp_sel.sort_unstable();
    sharp_sel.dedup();
    if sharp_sel.is_empty() {
        return Ok(mesh.clone());
    }

    let nv = mesh.verts.len();
    let nf = mesh.faces.len();
    let face_normals: Vec<Vec3> = (0..nf).map(|fi| mesh.face_normal(fi)).collect();

    // Group faces into coplanar connected patches so internal triangulation diagonals are never beveled
    let mut parent: Vec<u32> = (0..nf as u32).collect();
    for (&e, inc) in &adj.edge_faces {
        if inc.len() == 2 && sharp_sel.binary_search(&e).is_err() {
            let n0 = face_normals[inc[0]];
            let n1 = face_normals[inc[1]];
            if n0.len_sq() > 1e-12 && n1.len_sq() > 1e-12 && n0.dot(n1) > 1.0 - 1e-4 {
                dsu_union(&mut parent, inc[0] as u32, inc[1] as u32);
            }
        }
    }
    let mut patch_of = vec![0usize; nf];
    for fi in 0..nf {
        patch_of[fi] = dsu_find(&mut parent, fi as u32) as usize;
    }

    let mut affected_verts = vec![false; nv];
    for &(u, v) in &sharp_sel {
        affected_verts[u] = true;
        affected_verts[v] = true;
    }

    // Precompute patch boundary neighbor `(pid, other_v)` list per vertex
    let mut patch_bnd_nbrs: Vec<SmallVec<[(usize, usize); 6]>> = vec![SmallVec::new(); nv];
    for (&(u, v), inc) in &adj.edge_faces {
        if !affected_verts[u] && !affected_verts[v] {
            continue;
        }
        let is_patch_bnd = inc.len() != 2 || patch_of[inc[0]] != patch_of[inc[1]];
        if !is_patch_bnd {
            continue;
        }
        for &fi in inc {
            let pid = patch_of[fi];
            if affected_verts[u] && !patch_bnd_nbrs[u].contains(&(pid, v)) {
                patch_bnd_nbrs[u].push((pid, v));
            }
            if affected_verts[v] && !patch_bnd_nbrs[v].contains(&(pid, u)) {
                patch_bnd_nbrs[v].push((pid, u));
            }
        }
    }

    for scale in [1.0_f64, 0.5_f64] {
        let w = width * scale;
        let mut out = PolyMesh::new();
        out.materials = mesh.materials.clone();
        out.smooth_angle_deg = mesh.smooth_angle_deg;
        out.weighted_normals = mesh.weighted_normals;
        out.copy_flags_from(mesh);
        let mut unaffected_map = vec![usize::MAX; nv];
        for (vi, &p) in mesh.verts.iter().enumerate() {
            if !affected_verts[vi] {
                unaffected_map[vi] = out.add_vert(p);
            }
        }

        let mut v_to_patches: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); nv];
        let mut patch_corner_map: Vec<SmallVec<[(usize, usize); 4]>> = vec![SmallVec::new(); nv];

        for (fi, f) in mesh.faces.iter().enumerate() {
            let pid = patch_of[fi];
            let mut new_fv: SmallVec<[usize; 4]> = SmallVec::with_capacity(f.verts.len());
            for &v in &f.verts {
                if !affected_verts[v] {
                    new_fv.push(unaffected_map[v]);
                    continue;
                }
                if !v_to_patches[v].contains(&pid) {
                    v_to_patches[v].push(pid);
                }
                let nvi = if let Some(&(_, id)) = patch_corner_map[v].iter().find(|&&(p, _)| p == pid) {
                    id
                } else {
                    let p = mesh.verts[v];
                    let mut shift = Vec3::ZERO;
                    for &(nbr_pid, nb) in &patch_bnd_nbrs[v] {
                        if nbr_pid == pid && sharp_sel.binary_search(&edge_key(v, nb)).is_ok() {
                            let d = mesh.verts[nb] - p;
                            let l = d.len();
                            if l > 1e-12 {
                                shift += (d / l) * w.min(l * 0.35);
                            }
                        }
                    }
                    let id = out.add_vert(p + shift);
                    patch_corner_map[v].push((pid, id));
                    id
                };
                new_fv.push(nvi);
            }
            let nfi = out.add_face_with_tags(new_fv, op_id, Some(f.lineage), &f.tags);
            out.faces[nfi].mat_id = f.mat_id;
            out.faces[nfi].crease_encode = f.crease_encode;
        }

        let get_v = |pid: usize, orig_v: usize| -> Option<usize> {
            if !affected_verts[orig_v] {
                let m = unaffected_map[orig_v];
                (m != usize::MAX).then_some(m)
            } else {
                patch_corner_map[orig_v]
                    .iter()
                    .find(|&&(p, _)| p == pid)
                    .map(|&(_, id)| id)
            }
        };

        // Bridge bevel quads across sharp patch boundaries
        for (&(u, v), inc_faces) in &adj.edge_faces {
            if inc_faces.len() != 2 {
                continue;
            }
            let f0 = inc_faces[0];
            let f1 = inc_faces[1];
            let p0 = patch_of[f0];
            let p1 = patch_of[f1];
            if p0 == p1 || (!affected_verts[u] && !affected_verts[v]) {
                continue;
            }
            let fv0 = &mesh.faces[f0].verts;
            let mut forward = false;
            for i in 0..fv0.len() {
                if fv0[i] == u && fv0[(i + 1) % fv0.len()] == v {
                    forward = true;
                    break;
                }
            }
            let (a, b) = if forward { (u, v) } else { (v, u) };
            if let (Some(a0), Some(b0), Some(b1), Some(a1)) =
                (get_v(p0, a), get_v(p0, b), get_v(p1, b), get_v(p1, a))
            {
                let mut quad: SmallVec<[usize; 4]> = SmallVec::new();
                for x in [a0, a1, b1, b0] {
                    if quad.last().copied() != Some(x) {
                        quad.push(x);
                    }
                }
                if quad.len() > 1 && quad.first() == quad.last() {
                    quad.pop();
                }
                if quad.len() >= 3 {
                    let bfi = out.add_face(quad, op_id, Some("bevel"));
                    out.faces[bfi].mat_id = mesh.faces[f0].mat_id;
                    out.faces[bfi].crease_encode = mesh.faces[f0].crease_encode;
                }
            }
        }

        // Fill vertex corner patches for affected vertices touching >= 3 distinct patches
        for (v, pids) in v_to_patches.iter().enumerate() {
            if pids.len() < 3 {
                continue;
            }
            let mut vn = Vec3::ZERO;
            for &pid in pids {
                vn += face_normals[pid];
            }
            let vn = vn.normalized();
            if vn.len_sq() < 1e-12 {
                continue;
            }
            let u_ax = if vn.x.abs() < 0.9 {
                vn.cross(Vec3::X).normalized()
            } else {
                vn.cross(Vec3::Y).normalized()
            };
            let v_ax = vn.cross(u_ax).normalized();
            let center = mesh.verts[v];
            let mut corners: Vec<(f64, usize)> = pids
                .iter()
                .filter_map(|&pid| {
                    let nvi = patch_corner_map[v].iter().find(|&&(p, _)| p == pid)?.1;
                    let d = out.verts[nvi] - center;
                    Some((crate::det_math::atan2(d.dot(v_ax), d.dot(u_ax)), nvi))
                })
                .collect();
            crate::det_math::sort_f64_usize_slice(&mut corners);
            let mut poly: SmallVec<[usize; 4]> = SmallVec::new();
            for (_, vi) in corners {
                if !poly.contains(&vi) {
                    poly.push(vi);
                }
            }
            if poly.len() >= 3 {
                let cfi = out.add_face(poly, op_id, Some("bevel_corner"));
                if let Some(&pid0) = pids.first() {
                    out.faces[cfi].mat_id = mesh.faces[pid0].mat_id;
                    out.faces[cfi].crease_encode = mesh.faces[pid0].crease_encode;
                }
            }
        }

        out.weld_and_clean(1e-6);
        out.ensure_outward_winding();
        let inv = MeshInvariants::compute(&out);
        if inv.watertight
            && inv.consistent_winding
            && inv.non_manifold_edges == 0
            && !inv.has_negligible_volume()
            && !crate::boolean::has_self_intersections(&out)
        {
            return Ok(out);
        }
    }

    Err(format!(
        "bevel: could not cleanly bevel selected edges at width={width} without self-intersection or invalid topology"
    ))
}

/// Exact Catmull-Clark subdivision (`levels` iterations) on closed manifold polyhedral meshes.
pub fn subsurf_catmull_clark(mesh: &PolyMesh, levels: usize, op_id: u32) -> PolyMesh {
    subsurf_catmull_clark_creased(mesh, levels, None, op_id)
}

/// Crease-aware Catmull-Clark subdivision: when `crease_deg` is `Some(deg)` (e.g. `Some(55.0)`),
/// edges with dihedral angle >= `deg` act as sharp Hoppe/DeRose semi-sharp creases (preventing
/// rim/dimension shrinkage on bowls, housings, and mechanical solids).
pub fn subsurf_catmull_clark_creased(
    mesh: &PolyMesh,
    levels: usize,
    crease_deg: Option<f64>,
    op_id: u32,
) -> PolyMesh {
    let cos_thresh = crease_deg.map(|d| crate::det_math::cos(d.to_radians()));
    let mut curr = mesh.clone();
    for _ in 0..levels.min(4) {
        curr = catmull_clark_step(&curr, cos_thresh, op_id);
    }
    curr
}

/// Zero-HashMap, sort-based Catmull-Clark subdivision step (with optional sharp-crease preservation).
fn catmull_clark_step(mesh: &PolyMesh, crease_cos: Option<f64>, op_id: u32) -> PolyMesh {
    let n_verts = mesh.verts.len();
    let n_faces = mesh.faces.len();

    let face_normals: Vec<Vec3> = if crease_cos.is_some() {
        (0..n_faces).map(|fi| mesh.face_normal(fi)).collect()
    } else {
        Vec::new()
    };

    // 1. Face points & vertex-face accumulation in a single pass
    let mut face_pts: Vec<Vec3> = Vec::with_capacity(n_faces);
    let mut v_face_sum = vec![Vec3::ZERO; n_verts];
    let mut v_face_cnt = vec![0u32; n_verts];
    let mut half_edges: Vec<(u64, u32)> = Vec::with_capacity(n_faces * 4);

    for (fi, f) in mesh.faces.iter().enumerate() {
        let k = f.verts.len();
        let mut sum = Vec3::ZERO;
        for &vi in &f.verts {
            sum = sum + mesh.verts[vi];
        }
        let fp = if k > 0 { sum / (k as f64) } else { Vec3::ZERO };
        face_pts.push(fp);
        for i in 0..k {
            let vi = f.verts[i];
            let vj = f.verts[(i + 1) % k];
            v_face_sum[vi] = v_face_sum[vi] + fp;
            v_face_cnt[vi] += 1;
            if vi != vj {
                let (u, v) = if vi < vj { (vi, vj) } else { (vj, vi) };
                half_edges.push((((u as u64) << 32) | (v as u64), fi as u32));
            }
        }
    }

    // 2. Sort half-edges to find unique edges, edge points, and vertex-edge averages (zero HashMaps!)
    half_edges.sort_unstable_by_key(|&(k, _)| k);

    let mut v_edge_sum = vec![Vec3::ZERO; n_verts];
    let mut v_edge_cnt = vec![0u32; n_verts];
    let mut v_bnd_sum = vec![Vec3::ZERO; n_verts];
    let mut v_bnd_cnt = vec![0u32; n_verts];

    let mut edge_keys: Vec<u64> = Vec::with_capacity(half_edges.len() / 2 + 1);
    let mut edge_pts: Vec<Vec3> = Vec::with_capacity(half_edges.len() / 2 + 1);

    let mut i = 0;
    let m = half_edges.len();
    while i < m {
        let key = half_edges[i].0;
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        let mut j = i + 1;
        while j < m && half_edges[j].0 == key {
            j += 1;
        }
        let run = j - i;
        let mid = (mesh.verts[u] + mesh.verts[v]) * 0.5;
        let is_sharp_crease = if run == 2 {
            let explicit_sharp = !mesh.sharp_edges.is_empty()
                && mesh.sharp_edges.binary_search(&edge_key(u, v)).is_ok();
            if explicit_sharp {
                true
            } else if let Some(ct) = crease_cos {
                let f0 = half_edges[i].1 as usize;
                let f1 = half_edges[i + 1].1 as usize;
                face_normals[f0].dot(face_normals[f1]) < ct
            } else {
                false
            }
        } else {
            true
        };
        let ep = if run == 2 && !is_sharp_crease {
            (mesh.verts[u] + mesh.verts[v] + face_pts[half_edges[i].1 as usize] + face_pts[half_edges[i + 1].1 as usize]) * 0.25
        } else {
            mid
        };
        edge_keys.push(key);
        edge_pts.push(ep);

        v_edge_sum[u] = v_edge_sum[u] + mid;
        v_edge_cnt[u] += 1;
        v_edge_sum[v] = v_edge_sum[v] + mid;
        v_edge_cnt[v] += 1;
        if run == 1 || is_sharp_crease {
            v_bnd_sum[u] = v_bnd_sum[u] + mid;
            v_bnd_cnt[u] += 1;
            v_bnd_sum[v] = v_bnd_sum[v] + mid;
            v_bnd_cnt[v] += 1;
        }
        i = j;
    }

    let n_edges = edge_keys.len();
    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.intents = mesh.intents.clone();
    out.tip_frames = mesh.tip_frames.clone();
    out.copy_flags_from(mesh);
    let mut out_attrs = crate::mesh::empty_custom_attrs_like(&mesh.custom_attrs, 0);
    out.verts.reserve(n_verts + n_faces + n_edges);
    out.faces.reserve(n_faces * 4);

    // 3. Updated original vertices at indices 0..n_verts (DeRose crease/corner rules!)
    for vi in 0..n_verts {
        let p = mesh.verts[vi];
        let np = if v_bnd_cnt[vi] >= 3 {
            // Sharp corner (3+ crease edges meet): pin exact vertex position!
            p
        } else if v_bnd_cnt[vi] > 0 {
            // Smooth crease curve: (6*P + v_prev + v_next)/8 = 0.5*P + 0.5*avg(midpoints)
            let r = v_bnd_sum[vi] / (v_bnd_cnt[vi] as f64);
            (r + p) * 0.5
        } else if v_face_cnt[vi] > 0 && v_edge_cnt[vi] == v_face_cnt[vi] {
            let n = v_face_cnt[vi] as f64;
            let f_avg = v_face_sum[vi] / n;
            let r_avg = v_edge_sum[vi] / n;
            (f_avg + r_avg * 2.0 + p * (n - 3.0)) / n
        } else {
            p
        };
        out.verts.push(np);
    }

    // 4. Face points at n_verts..n_verts+n_faces
    let face_pt_base = out.verts.len();
    out.verts.extend_from_slice(&face_pts);

    // 5. Edge points at edge_pt_base..edge_pt_base+n_edges (already sorted by edge_key!)
    let edge_pt_base = out.verts.len();
    out.verts.extend_from_slice(&edge_pts);

    // 6. Emit one quad per face corner using O(log E) binary search in sorted `edge_keys`
    let avg_nrm = |ns: &[[f32; 3]]| -> [f32; 3] {
        let mut s = Vec3::ZERO;
        for nr in ns {
            s += Vec3::new(nr[0] as f64, nr[1] as f64, nr[2] as f64);
        }
        let su = if s.len_sq() > 1e-24 { s.normalized() } else { Vec3::Z };
        [
            crate::det_math::canon_f32(su.x as f32),
            crate::det_math::canon_f32(su.y as f32),
            crate::det_math::canon_f32(su.z as f32),
        ]
    };
    let mid_nrm = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
        let s = Vec3::new(
            (a[0] as f64 + b[0] as f64) * 0.5,
            (a[1] as f64 + b[1] as f64) * 0.5,
            (a[2] as f64 + b[2] as f64) * 0.5,
        );
        let su = if s.len_sq() > 1e-24 { s.normalized() } else { Vec3::Z };
        [
            crate::det_math::canon_f32(su.x as f32),
            crate::det_math::canon_f32(su.y as f32),
            crate::det_math::canon_f32(su.z as f32),
        ]
    };
    for (fi, f) in mesh.faces.iter().enumerate() {
        let fp_idx = face_pt_base + fi;
        let k = f.verts.len();
        let has_uvs = f.uvs.len() == k;
        let has_uvs2 = f.uvs2.len() == k;
        let has_nrms = f.normals.len() == k;
        let has_cols = f.colors.len() == k;
        let uv_avg = if has_uvs {
            let inv_k = 1.0 / (k as f64);
            let su: f64 = f.uvs.iter().map(|u| u[0] as f64).sum();
            let sv: f64 = f.uvs.iter().map(|u| u[1] as f64).sum();
            [
                crate::det_math::canon_f32((su * inv_k) as f32),
                crate::det_math::canon_f32((sv * inv_k) as f32),
            ]
        } else {
            [0.0, 0.0]
        };
        let uv2_avg = if has_uvs2 {
            let inv_k = 1.0 / (k as f64);
            let su: f64 = f.uvs2.iter().map(|u| u[0] as f64).sum();
            let sv: f64 = f.uvs2.iter().map(|u| u[1] as f64).sum();
            [
                crate::det_math::canon_f32((su * inv_k) as f32),
                crate::det_math::canon_f32((sv * inv_k) as f32),
            ]
        } else {
            [0.0, 0.0]
        };
        let nrm_avg = if has_nrms { avg_nrm(&f.normals) } else { [0.0, 0.0, 1.0] };
        let col_avg = if has_cols {
            crate::mesh::avg_attr4(crate::mesh::CustomAttrKind::Vec4, &f.colors)
        } else {
            [1.0, 1.0, 1.0, 1.0]
        };
        for ci in 0..k {
            let ci_next = (ci + 1) % k;
            let ci_prev = (ci + k - 1) % k;
            let v_curr = f.verts[ci];
            let v_next = f.verts[ci_next];
            let v_prev = f.verts[ci_prev];
            let k_next = if v_curr < v_next {
                ((v_curr as u64) << 32) | (v_next as u64)
            } else {
                ((v_next as u64) << 32) | (v_curr as u64)
            };
            let k_prev = if v_prev < v_curr {
                ((v_prev as u64) << 32) | (v_curr as u64)
            } else {
                ((v_curr as u64) << 32) | (v_prev as u64)
            };
            if v_curr == v_next || v_prev == v_curr {
                continue;
            }
            let Ok(idx_next) = edge_keys.binary_search(&k_next) else { continue };
            let Ok(idx_prev) = edge_keys.binary_search(&k_prev) else { continue };
            let e_next = edge_pt_base + idx_next;
            let e_prev = edge_pt_base + idx_prev;
            if !mesh.sharp_edges.is_empty() {
                if mesh.sharp_edges.binary_search(&edge_key(v_curr, v_next)).is_ok() {
                    out.sharp_edges.push(edge_key(v_curr, e_next));
                    out.sharp_edges.push(edge_key(e_next, v_next));
                }
                if mesh.sharp_edges.binary_search(&edge_key(v_prev, v_curr)).is_ok() {
                    out.sharp_edges.push(edge_key(v_prev, e_prev));
                    out.sharp_edges.push(edge_key(e_prev, v_curr));
                }
            }
            let mut nf = Face::new(smallvec![v_curr, e_next, fp_idx, e_prev], f.lineage, op_id);
            nf.tags = f.tags.clone();
            nf.mat_id = f.mat_id;
            nf.crease_encode = f.crease_encode;
            nf.slot = f.slot.clone();
            if has_uvs {
                let u_c = f.uvs[ci];
                let u_n = f.uvs[ci_next];
                let u_p = f.uvs[ci_prev];
                nf.uvs = vec![
                    u_c,
                    [
                        crate::det_math::canon_f32((u_c[0] + u_n[0]) * 0.5),
                        crate::det_math::canon_f32((u_c[1] + u_n[1]) * 0.5),
                    ],
                    uv_avg,
                    [
                        crate::det_math::canon_f32((u_p[0] + u_c[0]) * 0.5),
                        crate::det_math::canon_f32((u_p[1] + u_c[1]) * 0.5),
                    ],
                ];
            }
            if has_uvs2 {
                let u_c = f.uvs2[ci];
                let u_n = f.uvs2[ci_next];
                let u_p = f.uvs2[ci_prev];
                nf.uvs2 = vec![
                    u_c,
                    [
                        crate::det_math::canon_f32((u_c[0] + u_n[0]) * 0.5),
                        crate::det_math::canon_f32((u_c[1] + u_n[1]) * 0.5),
                    ],
                    uv2_avg,
                    [
                        crate::det_math::canon_f32((u_p[0] + u_c[0]) * 0.5),
                        crate::det_math::canon_f32((u_p[1] + u_c[1]) * 0.5),
                    ],
                ];
            }
            if has_nrms {
                let n_c = f.normals[ci];
                let n_n = f.normals[ci_next];
                let n_p = f.normals[ci_prev];
                nf.normals = vec![
                    n_c,
                    mid_nrm(n_c, n_n),
                    nrm_avg,
                    mid_nrm(n_p, n_c),
                ];
            }
            if has_cols {
                let c_c = f.colors[ci];
                let c_n = f.colors[ci_next];
                let c_p = f.colors[ci_prev];
                nf.colors = vec![
                    c_c,
                    crate::mesh::lerp_attr4(crate::mesh::CustomAttrKind::Vec4, c_c, c_n, 0.5),
                    col_avg,
                    crate::mesh::lerp_attr4(crate::mesh::CustomAttrKind::Vec4, c_p, c_c, 0.5),
                ];
            }
            for (name, dst) in &mut out_attrs {
                let src = &mesh.custom_attrs[name];
                if fi < src.corners.len() && src.corners[fi].len() == k {
                    let s = &src.corners[fi];
                    let s_c = s[ci];
                    let s_n = s[ci_next];
                    let s_p = s[ci_prev];
                    let s_avg = crate::mesh::avg_attr4(src.kind, s);
                    dst.corners.push(vec![
                        s_c,
                        crate::mesh::lerp_attr4(src.kind, s_c, s_n, 0.5),
                        s_avg,
                        crate::mesh::lerp_attr4(src.kind, s_p, s_c, 0.5),
                    ]);
                } else {
                    let dv = if src.kind == crate::mesh::CustomAttrKind::Normal3 {
                        [0.0, 0.0, 1.0, 0.0]
                    } else {
                        [0.0, 0.0, 0.0, 0.0]
                    };
                    dst.corners.push(vec![dv; 4]);
                }
            }
            out.faces.push(nf);
        }
    }
    if !out.sharp_edges.is_empty() {
        out.sharp_edges.sort_unstable();
        out.sharp_edges.dedup();
    }
    out.custom_attrs = out_attrs;
    out
}

/// Hollow a solid with uniform wall thickness `t` (using normal-offset solidify first,
/// with star-shaped convex AABB fallback for smooth fillets where `t >= fillet_radius`).
pub fn shell_solid(
    mesh: &PolyMesh,
    thickness: f64,
    open_top: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !thickness.is_finite() || thickness <= 1e-9 {
        return Err("shell thickness must be positive".into());
    }
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Ok(PolyMesh::new());
    }
    let bb = mesh.aabb();
    let sz = bb.size();
    let c = bb.center();
    let sx = (sz.x - 2.0 * thickness) / sz.x.max(1e-9);
    let sy = (sz.y - 2.0 * thickness) / sz.y.max(1e-9);
    if sx <= 0.01 || sy <= 0.01 {
        return Err("shell thickness exceeds part dimensions".into());
    }
    if open_top {
        if thickness >= sz.z * 0.99 {
            return Err("shell thickness exceeds part height".into());
        }
    } else {
        let sz_s = (sz.z - 2.0 * thickness) / sz.z.max(1e-9);
        if sz_s <= 0.01 {
            return Err("shell thickness exceeds part height".into());
        }
    }

    match crate::deform::solidify_mesh(mesh, thickness, -1.0, open_top, op_id) {
        Ok(res) => return Ok(res),
        Err(solidify_err) => {
            let inv = MeshInvariants::compute(mesh);
            let mesh_scale = sz.x.max(sz.y).max(sz.z).max(1e-9);
            let is_star_convex = inv.watertight
                && inv.genus == 0
                && (0..mesh.faces.len()).all(|fi| {
                    let fnrm = mesh.face_normal(fi);
                    fnrm.len_sq() > 1e-12 && (mesh.face_centroid(fi) - c).dot(fnrm) > 1e-6 * mesh_scale
                });
            if !is_star_convex {
                return Err(solidify_err);
            }
            let mut inner = mesh.clone();
            if open_top {
                let z_floor = bb.min.z + thickness;
                let z_top_ext = bb.max.z + thickness.max(0.05 * sz.z.max(1e-6));
                for v in &mut inner.verts {
                    v.x = c.x + (v.x - c.x) * sx;
                    v.y = c.y + (v.y - c.y) * sy;
                    let tz = ((v.z - bb.min.z) / sz.z.max(1e-9)).clamp(0.0, 1.0);
                    v.z = z_floor + tz * (z_top_ext - z_floor);
                }
            } else {
                let sz_s = (sz.z - 2.0 * thickness) / sz.z.max(1e-9);
                for v in &mut inner.verts {
                    v.x = c.x + (v.x - c.x) * sx;
                    v.y = c.y + (v.y - c.y) * sy;
                    v.z = c.z + (v.z - c.z) * sz_s;
                }
            }
            let res = boolean_op(mesh, &inner, BoolOp::Difference, Some("cavity"), op_id)?;
            if crate::boolean::has_self_intersections(&res) {
                return Err(solidify_err);
            }
            if open_top {
                let rinv = MeshInvariants::compute(&res);
                if crate::dfm::count_solid_shells(&res) != rinv.components {
                    return Err("shell(open_top=true) failed to open top surface".into());
                }
            }
            Ok(res)
        }
    }
}

/// Mirror a mesh across the X=0, Y=0, or Z=0 plane, optionally unioning with the original.
pub fn mirror_mesh(mesh: &PolyMesh, axis: char, union_with_orig: bool, op_id: u32) -> Result<PolyMesh, String> {
    let mut m = mesh.clone();
    match axis.to_ascii_lowercase() {
        'x' => m.scale(Vec3::new(-1.0, 1.0, 1.0)),
        'y' => m.scale(Vec3::new(1.0, -1.0, 1.0)),
        'z' => m.scale(Vec3::new(1.0, 1.0, -1.0)),
        _ => return Err(format!("invalid mirror axis '{axis}' (use x, y, z)")),
    }
    if union_with_orig {
        boolean_op(mesh, &m, BoolOp::Union, Some("mirror"), op_id)
    } else {
        Ok(m)
    }
}

/// Repeat a mesh linearly (defaulting to union for overlapping instances; pairwise-disjoint
/// instances use an O(1) AABB fast-path with zero CSG overhead).
/// Allows up to 256 total instances while bounding overlapping CSG unions at 64.
pub fn array_linear(
    mesh: &PolyMesh,
    count: usize,
    step: Vec3,
    union_all: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if count == 0 {
        return Err("array count must be >= 1".into());
    }
    const MAX_TOTAL: usize = 256;
    const MAX_CSG_UNIONS: usize = 64;
    if count > MAX_TOTAL {
        return Err(format!("array count {count} exceeds limit ({MAX_TOTAL})"));
    }
    let mut acc = mesh.clone();
    let mut inst_bbs: Vec<crate::math::Aabb> = Vec::with_capacity(count);
    inst_bbs.push(mesh.aabb());
    let mut csg_unions = 0usize;
    for i in 1..count {
        let mut inst = mesh.clone();
        inst.translate(step * (i as f64));
        let ibb = inst.aabb();
        if union_all && inst_bbs.iter().any(|b| b.overlaps(&ibb, 1e-5)) {
            csg_unions += 1;
            if csg_unions > MAX_CSG_UNIONS {
                return Err(format!(
                    "overlapping array CSG unions exceed limit ({MAX_CSG_UNIONS}); separate instances or reduce count"
                ));
            }
            acc = boolean_op(&acc, &inst, BoolOp::Union, None, op_id)?;
        } else {
            acc.append_mesh(&inst);
        }
        inst_bbs.push(ibb);
    }
    Ok(acc)
}

/// Repeat a mesh radially around the specified axis (`'x'`, `'y'`, or `'z'`), optionally
/// offset radially by `radius` before rotating.
/// Pairwise-disjoint instances use an O(1) AABB fast-path with zero CSG overhead (up to 256
/// total instances; overlapping CSG unions bounded at 64).
pub fn array_radial_ex(
    mesh: &PolyMesh,
    count: usize,
    radius: f64,
    axis: char,
    union_all: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if count == 0 {
        return Err("radial array count must be >= 1".into());
    }
    if !radius.is_finite() {
        return Err("radial array radius must be finite".into());
    }
    let ax = axis.to_ascii_lowercase();
    if !matches!(ax, 'x' | 'y' | 'z') {
        return Err(format!("invalid radial array axis '{axis}' (use x, y, or z)"));
    }
    const MAX_TOTAL: usize = 256;
    const MAX_CSG_UNIONS: usize = 64;
    if count > MAX_TOTAL {
        return Err(format!("radial array count {count} exceeds limit ({MAX_TOTAL})"));
    }
    let mut base = mesh.clone();
    if radius.abs() > 1e-12 {
        let offset = match ax {
            'x' => Vec3::new(0.0, radius, 0.0),
            'y' => Vec3::new(radius, 0.0, 0.0),
            _ => Vec3::new(radius, 0.0, 0.0),
        };
        base.translate(offset);
    }
    let mut acc = base.clone();
    let mut inst_bbs: Vec<crate::math::Aabb> = Vec::with_capacity(count);
    inst_bbs.push(base.aabb());
    let mut csg_unions = 0usize;
    for i in 1..count {
        let mut inst = base.clone();
        let ang = 360.0 * (i as f64) / (count as f64);
        match ax {
            'x' => inst.rotate_deg(ang, 0.0, 0.0),
            'y' => inst.rotate_deg(0.0, ang, 0.0),
            _ => inst.rotate_deg(0.0, 0.0, ang),
        }
        let ibb = inst.aabb();
        if union_all && inst_bbs.iter().any(|b| b.overlaps(&ibb, 1e-5)) {
            csg_unions += 1;
            if csg_unions > MAX_CSG_UNIONS {
                return Err(format!(
                    "overlapping radial array CSG unions exceed limit ({MAX_CSG_UNIONS}); increase r or reduce count"
                ));
            }
            acc = boolean_op(&acc, &inst, BoolOp::Union, None, op_id)?;
        } else {
            acc.append_mesh(&inst);
        }
        inst_bbs.push(ibb);
    }
    Ok(acc)
}

/// Repeat a mesh radially around the Z axis, optionally offset radially by `radius` along +X before rotating.
pub fn array_radial_with_radius(
    mesh: &PolyMesh,
    count: usize,
    radius: f64,
    union_all: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    array_radial_ex(mesh, count, radius, 'z', union_all, op_id)
}

/// Repeat a mesh radially around the Z axis (zero radial offset).
pub fn array_radial(
    mesh: &PolyMesh,
    count: usize,
    union_all: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    array_radial_ex(mesh, count, 0.0, 'z', union_all, op_id)
}

/// Options controlling `--strict`-safe QEM mesh decimation.
#[derive(Debug, Clone, Copy)]
pub struct DecimateOptions {
    /// Reject collapses that introduce local 1-ring self-intersections and step back to the
    /// lowest-face valid snapshot if full target reduction cannot stay manifold/intersection-free.
    pub strict: bool,
    /// Add QEM seam constraint planes/penalties along sharp dihedral creases, explicit `sharp_edges`,
    /// and material/slot boundaries.
    pub preserve_creases: bool,
    /// Add QEM seam constraint planes/penalties along `TEXCOORD_0` / `TEXCOORD_1` seams.
    pub preserve_uv: bool,
}

impl Default for DecimateOptions {
    fn default() -> Self {
        Self {
            strict: true,
            preserve_creases: true,
            preserve_uv: true,
        }
    }
}

/// Topology-preserving Quadric Error Metric (QEM) mesh decimation with Edelsbrunner Link-Condition.
/// Reduces face count toward `target_ratio` (in `(0.05..=1.0]`) or `target_faces` while keeping
/// watertight manifold solids watertight (`NM=0`) and preventing normal flips and self-intersections.
pub fn decimate_mesh(
    mesh: &PolyMesh,
    target_ratio: f64,
    target_faces: Option<usize>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    decimate_mesh_with_opts(mesh, target_ratio, target_faces, DecimateOptions::default(), op_id)
        .map(|(m, _)| m)
}

/// Full `--strict`-safe QEM decimation returning `(result_mesh, optional_warning)`.
pub fn decimate_mesh_with_opts(
    mesh: &PolyMesh,
    target_ratio: f64,
    target_faces: Option<usize>,
    opts: DecimateOptions,
    op_id: u32,
) -> Result<(PolyMesh, Option<String>), String> {
    use crate::math::Aabb;
    use std::cmp::Ordering;
    use std::collections::BinaryHeap;

    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("decimate: empty mesh".into());
    }
    let ratio = target_ratio.clamp(0.05, 1.0);
    let has_any_uvs = mesh.faces.iter().any(|f| f.uvs.len() == f.verts.len() && !f.uvs.is_empty());
    let has_any_uvs2 = mesh.has_uvs2();
    let has_any_nrms = mesh.has_explicit_normals();
    let has_any_cols = mesh.has_vertex_colors();
    let attr_keys: Vec<(String, crate::mesh::CustomAttrKind)> = mesh
        .custom_attrs
        .iter()
        .map(|(k, a)| (k.clone(), a.kind))
        .collect();
    let n_attrs = attr_keys.len();

    #[derive(Clone)]
    struct WorkTri {
        v: [usize; 3],
        mat_id: u16,
        crease_encode: u16,
        slot: Option<String>,
        tags: SmallVec<[String; 2]>,
        uvs: [[f32; 2]; 3],
        uvs2: [[f32; 2]; 3],
        nrms: [[f32; 3]; 3],
        cols: [[f32; 4]; 3],
        attrs: Vec<[[f32; 4]; 3]>,
        orig_n: Vec3,
    }

    let mut verts: Vec<Vec3> = mesh.verts.clone();
    let mut tris: Vec<WorkTri> = Vec::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        let f_has_uv = f.uvs.len() == f.verts.len();
        let f_has_uv2 = f.uvs2.len() == f.verts.len();
        let f_has_nrm = f.normals.len() == f.verts.len();
        let f_has_col = f.colors.len() == f.verts.len();
        let fn_raw = mesh.face_normal(fi);
        for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
            let tri = [f.verts[ca], f.verts[cb], f.verts[cc]];
            if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                let tri_uv = if has_any_uvs && f_has_uv {
                    [f.uvs[ca], f.uvs[cb], f.uvs[cc]]
                } else {
                    [[0.0, 0.0]; 3]
                };
                let tri_uv2 = if has_any_uvs2 && f_has_uv2 {
                    [f.uvs2[ca], f.uvs2[cb], f.uvs2[cc]]
                } else {
                    [[0.0, 0.0]; 3]
                };
                let tri_nrm = if has_any_nrms && f_has_nrm {
                    [f.normals[ca], f.normals[cb], f.normals[cc]]
                } else if has_any_nrms {
                    [[fn_raw.x as f32, fn_raw.y as f32, fn_raw.z as f32]; 3]
                } else {
                    [[0.0, 0.0, 1.0]; 3]
                };
                let tri_col = if has_any_cols && f_has_col {
                    [f.colors[ca], f.colors[cb], f.colors[cc]]
                } else {
                    [[1.0, 1.0, 1.0, 1.0]; 3]
                };
                let mut tri_attrs = Vec::with_capacity(n_attrs);
                for (name, kind) in &attr_keys {
                    let src = &mesh.custom_attrs[name];
                    if fi < src.corners.len() && src.corners[fi].len() == f.verts.len() {
                        tri_attrs.push([src.corners[fi][ca], src.corners[fi][cb], src.corners[fi][cc]]);
                    } else {
                        let dv = if *kind == crate::mesh::CustomAttrKind::Normal3 {
                            [0.0, 0.0, 1.0, 0.0]
                        } else {
                            [0.0, 0.0, 0.0, 0.0]
                        };
                        tri_attrs.push([dv; 3]);
                    }
                }
                let p0 = verts[tri[0]];
                let p1 = verts[tri[1]];
                let p2 = verts[tri[2]];
                let cr = (p1 - p0).cross(p2 - p0);
                let orig_n = if cr.len_sq() > 1e-24 { cr.normalized() } else { fn_raw };
                tris.push(WorkTri {
                    v: tri,
                    mat_id: f.mat_id,
                    crease_encode: f.crease_encode,
                    slot: f.slot.clone(),
                    tags: f.tags.clone(),
                    uvs: tri_uv,
                    uvs2: tri_uv2,
                    nrms: tri_nrm,
                    cols: tri_col,
                    attrs: tri_attrs,
                    orig_n,
                });
            }
        }
    }
    let orig_tris = tris.len();
    let goal = target_faces
        .map(|tf| tf.max(4))
        .unwrap_or_else(|| ((orig_tris as f64) * ratio).round().max(4.0) as usize);
    if orig_tris <= goal {
        return Ok((mesh.clone(), None));
    }

    let global_bb = mesh.aabb();
    let mesh_scale = if global_bb.is_valid() {
        global_bb.size().x.max(global_bb.size().y).max(global_bb.size().z).max(1e-9)
    } else {
        1.0
    };
    let aabb_eps = 1e-6 * mesh_scale;
    let min_area2 = (1e-11 * mesh_scale * mesh_scale).max(1e-28);

    // Helper: materialize current live state into a clean PolyMesh.
    let build_mesh = |verts: &[Vec3], tris: &[WorkTri], alive_tri: &[bool]| -> PolyMesh {
        let mut out = PolyMesh::new();
        out.materials = mesh.materials.clone();
        out.smooth_angle_deg = mesh.smooth_angle_deg;
        out.weighted_normals = mesh.weighted_normals;
        out.copy_flags_from(mesh);
        out.intents = mesh.intents.clone();
        out.tip_frames = mesh.tip_frames.clone();
        let mut out_attrs = crate::mesh::empty_custom_attrs_keys(&attr_keys, 0);
        let mut remap: Vec<Option<usize>> = vec![None; verts.len()];
        for (ti, wt) in tris.iter().enumerate() {
            if !alive_tri[ti] { continue; }
            let mut nv = SmallVec::<[usize; 4]>::new();
            for &vi in &wt.v {
                let mapped = match remap[vi] {
                    Some(id) => id,
                    None => {
                        let id = out.add_vert(verts[vi]);
                        remap[vi] = Some(id);
                        id
                    }
                };
                nv.push(mapped);
            }
            let fi = out.add_face(nv, op_id, None);
            out.faces[fi].mat_id = wt.mat_id;
            out.faces[fi].crease_encode = wt.crease_encode;
            out.faces[fi].slot = wt.slot.clone();
            out.faces[fi].tags = wt.tags.clone();
            if has_any_uvs {
                out.faces[fi].uvs = wt.uvs.to_vec();
            }
            if has_any_uvs2 {
                out.faces[fi].uvs2 = wt.uvs2.to_vec();
            }
            if has_any_nrms {
                out.faces[fi].normals = wt.nrms.to_vec();
            }
            if has_any_cols {
                out.faces[fi].colors = wt.cols.to_vec();
            }
            for (ai, (name, _)) in attr_keys.iter().enumerate() {
                out_attrs.get_mut(name).unwrap().corners.push(wt.attrs[ai].to_vec());
            }
        }
        out.custom_attrs = out_attrs;
        out.ensure_outward_winding();
        out
    };

    let input_inv = if opts.strict {
        Some(MeshInvariants::compute(mesh))
    } else {
        None
    };
    let is_strict_valid = |m: &PolyMesh, orig_inv: &MeshInvariants| -> bool {
        let inv = MeshInvariants::compute(m);
        if orig_inv.watertight && (!inv.watertight || !inv.consistent_winding || inv.non_manifold_edges > 0 || inv.boundary_edges > 0) {
            return false;
        }
        if inv.nan_verts > 0 || inv.has_negligible_volume() {
            return false;
        }
        if m.allow_overlap {
            !crate::boolean::has_intra_component_self_intersections(m)
        } else {
            let (ov, si) = crate::boolean::check_overlap_and_self(m, inv.components);
            !ov && !si
        }
    };

    // Per-vertex 4x4 symmetric Quadric Error Matrix stored as 10 upper-triangular floats
    #[derive(Clone, Copy, Default)]
    struct Quadric([f64; 10]);
    impl Quadric {
        fn add_plane(&mut self, a: f64, b: f64, c: f64, d: f64) {
            self.0[0] += a * a; self.0[1] += a * b; self.0[2] += a * c; self.0[3] += a * d;
            self.0[4] += b * b; self.0[5] += b * c; self.0[6] += b * d;
            self.0[7] += c * c; self.0[8] += c * d;
            self.0[9] += d * d;
        }
        fn add(&self, o: &Quadric) -> Quadric {
            let mut r = Quadric::default();
            for i in 0..10 { r.0[i] = self.0[i] + o.0[i]; }
            r
        }
        fn eval(&self, p: Vec3) -> f64 {
            let (x, y, z) = (p.x, p.y, p.z);
            let q = &self.0;
            (q[0]*x*x + 2.0*q[1]*x*y + 2.0*q[2]*x*z + 2.0*q[3]*x
             + q[4]*y*y + 2.0*q[5]*y*z + 2.0*q[6]*y
             + q[7]*z*z + 2.0*q[8]*z + q[9]).max(0.0)
        }
    }

    let mut quadrics = vec![Quadric::default(); verts.len()];
    let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];
    let mut alive_tri = vec![true; tris.len()];
    let mut alive_vert = vec![true; verts.len()];

    for (ti, wt) in tris.iter().enumerate() {
        let p0 = verts[wt.v[0]];
        let p1 = verts[wt.v[1]];
        let p2 = verts[wt.v[2]];
        let cr = (p1 - p0).cross(p2 - p0);
        let area2 = cr.len();
        if area2 > 1e-12 {
            let n = cr / area2;
            let w_sqrt = (area2 * 0.5).sqrt().max(1e-4);
            let d = -n.dot(p0);
            for &vi in &wt.v {
                quadrics[vi].add_plane(n.x * w_sqrt, n.y * w_sqrt, n.z * w_sqrt, d * w_sqrt);
            }
        }
        for &vi in &wt.v {
            v_tris[vi].push(ti);
        }
    }

    // Build edge-to-triangle incidence list deterministically to inject QEM seam/feature planes.
    let mut edge_inc: Vec<(u64, usize)> = Vec::with_capacity(tris.len() * 3);
    for (ti, wt) in tris.iter().enumerate() {
        for &(a, b) in &[(wt.v[0], wt.v[1]), (wt.v[1], wt.v[2]), (wt.v[2], wt.v[0])] {
            let (u, v) = if a < b { (a, b) } else { (b, a) };
            edge_inc.push((((u as u64) << 32) | (v as u64), ti));
        }
    }
    crate::det_math::sort_u64_usize(&mut edge_inc);

    let mut sharp_edge_list = mesh.sharp_edges.clone();
    if !sharp_edge_list.is_empty() {
        sharp_edge_list.sort_unstable();
        sharp_edge_list.dedup();
    }
    let mut vert_seam_weight = vec![0.0f64; verts.len()];
    let mut vert_protected_cnt = vec![0u16; verts.len()];
    let mut edge_keys: Vec<u64> = Vec::with_capacity(edge_inc.len() / 2 + 1);
    let mut ei = 0usize;
    let default_crease_cos = crate::det_math::cos(crate::det_math::to_radians(
        mesh.smooth_angle_deg.unwrap_or(35.0).clamp(10.0, 170.0),
    ));
    let mut protected_edges: Vec<(u64, f64)> = Vec::new();
    while ei < edge_inc.len() {
        let ek = edge_inc[ei].0;
        let mut ej = ei + 1;
        while ej < edge_inc.len() && edge_inc[ej].0 == ek {
            ej += 1;
        }
        let u = (ek >> 32) as usize;
        let v = (ek & 0xffff_ffff) as usize;
        edge_keys.push(ek);
        let run = ej - ei;
        let mut seam_w = 0.0f64;
        if run != 2 {
            seam_w = seam_w.max(100.0);
        } else {
            let t0 = &tris[edge_inc[ei].1];
            let t1 = &tris[edge_inc[ei + 1].1];
            if opts.preserve_creases {
                let explicit_s = !sharp_edge_list.is_empty()
                    && sharp_edge_list.binary_search(&edge_key(u, v)).is_ok();
                let mat_diff = t0.mat_id != t1.mat_id || t0.slot != t1.slot;
                let sharp_dih = t0.orig_n.dot(t1.orig_n) < default_crease_cos;
                if explicit_s || mat_diff || sharp_dih {
                    seam_w = seam_w.max(if explicit_s || mat_diff { 40.0 } else { 18.0 });
                }
            }
            if opts.preserve_uv && (has_any_uvs || has_any_uvs2) {
                let u0 = t0.v.iter().position(|&x| x == u).unwrap();
                let v0 = t0.v.iter().position(|&x| x == v).unwrap();
                let u1 = t1.v.iter().position(|&x| x == u).unwrap();
                let v1 = t1.v.iter().position(|&x| x == v).unwrap();
                let uv_disc = has_any_uvs
                    && (((t0.uvs[u0][0] - t1.uvs[u1][0]).abs() > 1e-4)
                        || ((t0.uvs[u0][1] - t1.uvs[u1][1]).abs() > 1e-4)
                        || ((t0.uvs[v0][0] - t1.uvs[v1][0]).abs() > 1e-4)
                        || ((t0.uvs[v0][1] - t1.uvs[v1][1]).abs() > 1e-4));
                let uv2_disc = has_any_uvs2
                    && (((t0.uvs2[u0][0] - t1.uvs2[u1][0]).abs() > 1e-4)
                        || ((t0.uvs2[u0][1] - t1.uvs2[u1][1]).abs() > 1e-4)
                        || ((t0.uvs2[v0][0] - t1.uvs2[v1][0]).abs() > 1e-4)
                        || ((t0.uvs2[v0][1] - t1.uvs2[v1][1]).abs() > 1e-4));
                if uv_disc || uv2_disc {
                    seam_w = seam_w.max(25.0);
                }
            }
            if has_any_cols {
                let u0 = t0.v.iter().position(|&x| x == u).unwrap();
                let v0 = t0.v.iter().position(|&x| x == v).unwrap();
                let u1 = t1.v.iter().position(|&x| x == u).unwrap();
                let v1 = t1.v.iter().position(|&x| x == v).unwrap();
                let col_d = |a: [f32; 4], b: [f32; 4]| -> f64 {
                    let mut s = 0.0f64;
                    for c in 0..4 {
                        let d = a[c] as f64 - b[c] as f64;
                        s += d * d;
                    }
                    s
                };
                if col_d(t0.cols[u0], t1.cols[u1]) > 1e-4 || col_d(t0.cols[v0], t1.cols[v1]) > 1e-4 {
                    seam_w = seam_w.max(22.0);
                }
            }
        }
        if seam_w > 0.0 {
            protected_edges.push((ek, seam_w));
            vert_seam_weight[u] = vert_seam_weight[u].max(seam_w);
            vert_seam_weight[v] = vert_seam_weight[v].max(seam_w);
            vert_protected_cnt[u] = vert_protected_cnt[u].saturating_add(1);
            vert_protected_cnt[v] = vert_protected_cnt[v].saturating_add(1);
            let e_dir = verts[v] - verts[u];
            let el = e_dir.len();
            if el > 1e-12 {
                let w_sqrt = (seam_w * el).sqrt();
                for &(_, ti) in &edge_inc[ei..ej] {
                    let p_n = tris[ti].orig_n.cross(e_dir);
                    let pl = p_n.len();
                    if pl > 1e-12 {
                        let nu = p_n / pl;
                        let d = -nu.dot(verts[u]);
                        quadrics[u].add_plane(nu.x * w_sqrt, nu.y * w_sqrt, nu.z * w_sqrt, d * w_sqrt);
                        quadrics[v].add_plane(nu.x * w_sqrt, nu.y * w_sqrt, nu.z * w_sqrt, d * w_sqrt);
                    }
                }
            }
        }
        ei = ej;
    }

    // Flat deterministic 3D spatial grid for fast 1-ring self-intersection broad-phase (zero HashMaps).
    struct SpatialTriGrid {
        min: Vec3,
        inv_cell: Vec3,
        gx: usize,
        gy: usize,
        gz: usize,
        cells: Vec<SmallVec<[u32; 8]>>,
        tri_range: Vec<([usize; 3], [usize; 3])>,
        tri_aabb: Vec<Aabb>,
        stamp: Vec<u32>,
        cur_stamp: u32,
    }
    impl SpatialTriGrid {
        fn new(bb: Aabb, verts: &[Vec3], tris: &[WorkTri]) -> Self {
            let n = tris.len();
            let g = (n as f64).cbrt().round().clamp(8.0, 28.0) as usize;
            let sz = bb.size();
            let pad = Vec3::splat(sz.x.max(sz.y).max(sz.z).max(1e-6) * 0.02);
            let mn = bb.min - pad;
            let mx = bb.max + pad;
            let span = (mx - mn).max(Vec3::splat(1e-6));
            let inv_cell = Vec3::new(g as f64 / span.x, g as f64 / span.y, g as f64 / span.z);
            let mut grid = Self {
                min: mn,
                inv_cell,
                gx: g,
                gy: g,
                gz: g,
                cells: vec![SmallVec::new(); g * g * g],
                tri_range: vec![([0; 3], [0; 3]); n],
                tri_aabb: vec![Aabb::empty(); n],
                stamp: vec![0; n],
                cur_stamp: 1,
            };
            for (ti, wt) in tris.iter().enumerate() {
                let p0 = verts[wt.v[0]];
                let p1 = verts[wt.v[1]];
                let p2 = verts[wt.v[2]];
                let tbb = Aabb {
                    min: p0.min(p1).min(p2),
                    max: p0.max(p1).max(p2),
                };
                grid.insert(ti, tbb);
            }
            grid
        }
        fn cell_coords(&self, p: Vec3) -> [usize; 3] {
            let cx = (((p.x - self.min.x) * self.inv_cell.x).floor() as isize).clamp(0, self.gx as isize - 1) as usize;
            let cy = (((p.y - self.min.y) * self.inv_cell.y).floor() as isize).clamp(0, self.gy as isize - 1) as usize;
            let cz = (((p.z - self.min.z) * self.inv_cell.z).floor() as isize).clamp(0, self.gz as isize - 1) as usize;
            [cx, cy, cz]
        }
        fn flat(&self, x: usize, y: usize, z: usize) -> usize {
            (z * self.gy + y) * self.gx + x
        }
        fn insert(&mut self, ti: usize, bb: Aabb) {
            let lo = self.cell_coords(bb.min);
            let hi = self.cell_coords(bb.max);
            self.tri_aabb[ti] = bb;
            self.tri_range[ti] = (lo, hi);
            let ti32 = ti as u32;
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        let idx = self.flat(x, y, z);
                        self.cells[idx].push(ti32);
                    }
                }
            }
        }
        fn remove(&mut self, ti: usize) {
            let (lo, hi) = self.tri_range[ti];
            let ti32 = ti as u32;
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        let idx = self.flat(x, y, z);
                        let cell = &mut self.cells[idx];
                        if let Some(pos) = cell.iter().position(|&id| id == ti32) {
                            cell.swap_remove(pos);
                        }
                    }
                }
            }
        }
        fn query_aabb(&mut self, bb: &Aabb, eps: f64, out: &mut Vec<usize>) {
            out.clear();
            self.cur_stamp = self.cur_stamp.wrapping_add(1);
            if self.cur_stamp == 0 {
                self.stamp.fill(0);
                self.cur_stamp = 1;
            }
            let st = self.cur_stamp;
            let qmin = bb.min - Vec3::splat(eps);
            let qmax = bb.max + Vec3::splat(eps);
            let lo = self.cell_coords(qmin);
            let hi = self.cell_coords(qmax);
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        let idx = self.flat(x, y, z);
                        for &ti32 in &self.cells[idx] {
                            let ti = ti32 as usize;
                            if self.stamp[ti] != st {
                                self.stamp[ti] = st;
                                if self.tri_aabb[ti].overlaps(bb, eps) {
                                    out.push(ti);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut grid_opt = if opts.strict && global_bb.is_valid() {
        Some(SpatialTriGrid::new(global_bb, &verts, &tris))
    } else {
        None
    };

    #[derive(Clone, Copy)]
    struct EdgeItem {
        cost: f64,
        u: usize,
        v: usize,
        ver_u: u32,
        ver_v: u32,
        best_pt: Vec3,
    }
    impl PartialEq for EdgeItem {
        fn eq(&self, other: &Self) -> bool { self.cost == other.cost && self.u == other.u && self.v == other.v }
    }
    impl Eq for EdgeItem {}
    impl PartialOrd for EdgeItem {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
    }
    impl Ord for EdgeItem {
        fn cmp(&self, other: &Self) -> Ordering {
            other.cost.total_cmp(&self.cost).then_with(|| self.u.cmp(&other.u)).then_with(|| self.v.cmp(&other.v))
        }
    }

    let qem_aabb_pad: f64 = 0.25;
    let qem_det_eps: f64 = 1e-8;
    let eval_edge = |u: usize,
                     v: usize,
                     verts: &[Vec3],
                     quadrics: &[Quadric],
                     vert_protected_cnt: &[u16],
                     vert_seam_weight: &[f64]|
     -> (f64, Vec3) {
        let q = quadrics[u].add(&quadrics[v]);
        let pu = verts[u];
        let pv = verts[v];
        let pm = (pu + pv) * 0.5;
        let mut best = (q.eval(pm), pm);
        let eu = q.eval(pu);
        if eu < best.0 { best = (eu, pu); }
        let ev = q.eval(pv);
        if ev < best.0 { best = (ev, pv); }

        // Exact Garland-Heckbert 3x3 symmetric QEM optimal point: A * x = -b
        let a00 = q.0[0]; let a01 = q.0[1]; let a02 = q.0[2]; let b0 = -q.0[3];
        let a11 = q.0[4]; let a12 = q.0[5]; let b1 = -q.0[6];
        let a22 = q.0[7]; let b2 = -q.0[8];
        let c00 = a11 * a22 - a12 * a12;
        let c01 = a02 * a12 - a01 * a22;
        let c02 = a01 * a12 - a02 * a11;
        let det = a00 * c00 + a01 * c01 + a02 * c02;
        if det.abs() > qem_det_eps {
            let inv_d = 1.0 / det;
            let c11 = a00 * a22 - a02 * a02;
            let c12 = a01 * a02 - a00 * a12;
            let c22 = a00 * a11 - a01 * a01;
            let opt = Vec3::new(
                (c00 * b0 + c01 * b1 + c02 * b2) * inv_d,
                (c01 * b0 + c11 * b1 + c12 * b2) * inv_d,
                (c02 * b0 + c12 * b1 + c22 * b2) * inv_d,
            );
            let elen = (pu - pv).len() * qem_aabb_pad;
            let mn = Vec3::new(pu.x.min(pv.x) - elen, pu.y.min(pv.y) - elen, pu.z.min(pv.z) - elen);
            let mx = Vec3::new(pu.x.max(pv.x) + elen, pu.y.max(pv.y) + elen, pu.z.max(pv.z) + elen);
            if opt.x.is_finite() && opt.y.is_finite() && opt.z.is_finite()
                && opt.x >= mn.x && opt.x <= mx.x
                && opt.y >= mn.y && opt.y <= mx.y
                && opt.z >= mn.z && opt.z <= mx.z
            {
                let eo = q.eval(opt);
                if eo < best.0 {
                    best = (eo, opt);
                }
            }
        }
        // Prefer seam endpoints when collapsing across or along a protected crease/UV/color corner.
        let ek = ((u.min(v) as u64) << 32) | (u.max(v) as u64);
        let on_prot = protected_edges
            .binary_search_by_key(&ek, |&(k, _)| k)
            .ok()
            .map(|idx| protected_edges[idx].1)
            .unwrap_or(0.0);
        let u_prot = vert_protected_cnt[u] > 0;
        let v_prot = vert_protected_cnt[v] > 0;
        if u_prot && !v_prot {
            best = (q.eval(pu), pu);
        } else if v_prot && !u_prot {
            best = (q.eval(pv), pv);
        } else if vert_protected_cnt[u] >= 3 && vert_protected_cnt[v] < 3 {
            best = (q.eval(pu), pu);
        } else if vert_protected_cnt[v] >= 3 && vert_protected_cnt[u] < 3 {
            best = (q.eval(pv), pv);
        }
        let elen2 = (pu - pv).len_sq();
        let seam_cost_pen = if on_prot > 0.0 {
            on_prot * elen2 * 1e-2
        } else if u_prot != v_prot {
            vert_seam_weight[u].max(vert_seam_weight[v]) * elen2 * 5e-3
        } else {
            0.0
        };
        let len_pen = elen2 * 1e-10;
        (best.0 + seam_cost_pen + len_pen, best.1)
    };

    let mut vert_ver = vec![0u32; verts.len()];
    let mut heap: BinaryHeap<EdgeItem> = BinaryHeap::with_capacity(edge_keys.len());
    for ek in edge_keys {
        let u = (ek >> 32) as usize;
        let v = (ek & 0xffff_ffff) as usize;
        let (cost, best_pt) = eval_edge(u, v, &verts, &quadrics, &vert_protected_cnt, &vert_seam_weight);
        heap.push(EdgeItem { cost, u, v, ver_u: 0, ver_v: 0, best_pt });
    }

    // Track up to 6 bounded snapshots along reduction trajectory for strict step-back recovery.
    let mut snapshots: Vec<(usize, Vec<Vec3>, Vec<WorkTri>, Vec<bool>)> = Vec::new();
    let total_drop = orig_tris.saturating_sub(goal).max(1);
    let snap_step = (total_drop / 5).max(1);
    let mut next_snap_at = orig_tris.saturating_sub(snap_step);
    if opts.strict {
        snapshots.push((orig_tris, verts.clone(), tris.clone(), alive_tri.clone()));
    }

    let tri_compactness = |a: Vec3, b: Vec3, c: Vec3| -> f64 {
        let area2 = (b - a).cross(c - a).len();
        let p2 = (b - a).len_sq() + (c - b).len_sq() + (a - c).len_sq();
        if p2 > 1e-24 { 1.732_050_807_568_877_2 * area2 / p2 } else { 0.0 }
    };

    let mut live_count = orig_tris;
    let mut nbrs_u: Vec<usize> = Vec::with_capacity(16);
    let mut nbrs_v: Vec<usize> = Vec::with_capacity(16);
    let mut ring_tris: Vec<usize> = Vec::with_capacity(32);
    let mut grid_cands: Vec<usize> = Vec::with_capacity(64);
    let mut ring_flags = vec![false; tris.len()];
    let mut rejected_strict = 0usize;

    while live_count > goal {
        let Some(item) = heap.pop() else { break };
        let (u, v) = (item.u, item.v);
        if !alive_vert[u] || !alive_vert[v] || vert_ver[u] != item.ver_u || vert_ver[v] != item.ver_v {
            continue;
        }

        // Gather neighbors of u and v across live incident triangles
        nbrs_u.clear();
        nbrs_v.clear();
        let mut shared_tris = 0usize;
        for &ti in &v_tris[u] {
            if !alive_tri[ti] { continue; }
            let t = tris[ti].v;
            if t[0] == v || t[1] == v || t[2] == v {
                shared_tris += 1;
            }
            for &w in &t {
                if w != u && !nbrs_u.contains(&w) { nbrs_u.push(w); }
            }
        }
        if shared_tris != 2 {
            // Skip boundary or non-2-manifold edges to guarantee closed manifold preservation
            continue;
        }
        for &ti in &v_tris[v] {
            if !alive_tri[ti] { continue; }
            for &w in &tris[ti].v {
                if w != v && !nbrs_v.contains(&w) { nbrs_v.push(w); }
            }
        }

        // Edelsbrunner Link-Condition: lk(u) ∩ lk(v) must equal the 2 opposite vertices of shared tris
        let common = nbrs_u.iter().filter(|w| **w != v && nbrs_v.contains(w)).count();
        if common != 2 {
            continue;
        }

        ring_tris.clear();
        for &ti in v_tris[u].iter().chain(v_tris[v].iter()) {
            if !alive_tri[ti] { continue; }
            let t = tris[ti].v;
            if (t[0] == u || t[1] == u || t[2] == u) && (t[0] == v || t[1] == v || t[2] == v) {
                continue;
            }
            if !ring_flags[ti] {
                ring_flags[ti] = true;
                ring_tris.push(ti);
            }
        }

        // Test candidate collapse points: QEM optimal point first, then midpoint, u, v.
        let pu = verts[u];
        let pv = verts[v];
        let pm = (pu + pv) * 0.5;
        let cand_pts = [item.best_pt, pm, pu, pv];
        let mut chosen_pt: Option<Vec3> = None;

        for (ci, &new_p) in cand_pts.iter().enumerate() {
            if ci > 0 && (new_p - cand_pts[0]).len_sq() < 1e-18 {
                continue;
            }
            if !new_p.is_finite() {
                continue;
            }
            // 1. Local normal-flip, drift, and degenerate sliver check
            let mut bad = false;
            for &ti in &ring_tris {
                let wt = &tris[ti];
                let t = wt.v;
                let op0 = verts[t[0]];
                let op1 = verts[t[1]];
                let op2 = verts[t[2]];
                let old_n = (op1 - op0).cross(op2 - op0);
                let old_l = old_n.len();
                let np0 = if t[0] == u || t[0] == v { new_p } else { op0 };
                let np1 = if t[1] == u || t[1] == v { new_p } else { op1 };
                let np2 = if t[2] == u || t[2] == v { new_p } else { op2 };
                let new_n = (np1 - np0).cross(np2 - np0);
                let new_l = new_n.len();
                if new_l < min_area2 {
                    bad = true;
                    break;
                }
                if old_l >= 1e-12 {
                    let dot_prev = old_n.dot(new_n) / (old_l * new_l);
                    let dot_orig = wt.orig_n.dot(new_n / new_l);
                    if dot_prev < 0.35 || dot_orig < 0.20 {
                        bad = true;
                        break;
                    }
                    let old_c = tri_compactness(op0, op1, op2);
                    let new_c = tri_compactness(np0, np1, np2);
                    if new_c < 0.04 && new_c < 0.5 * old_c {
                        bad = true;
                        break;
                    }
                }
            }
            if bad {
                continue;
            }

            // 2. Strict local 1-ring self-intersection check via spatial broad-phase + exact tri-tri test
            if let Some(ref mut grid) = grid_opt {
                let mut self_hit = false;
                'ring_check: for (ri, &ti) in ring_tris.iter().enumerate() {
                    let t = tris[ti].v;
                    let ia = [
                        if t[0] == v { u } else { t[0] },
                        if t[1] == v { u } else { t[1] },
                        if t[2] == v { u } else { t[2] },
                    ];
                    let va = [
                        if ia[0] == u { new_p } else { verts[ia[0]] },
                        if ia[1] == u { new_p } else { verts[ia[1]] },
                        if ia[2] == u { new_p } else { verts[ia[2]] },
                    ];
                    let abb_a = Aabb {
                        min: va[0].min(va[1]).min(va[2]),
                        max: va[0].max(va[1]).max(va[2]),
                    };
                    for &tj in &ring_tris[(ri + 1)..] {
                        let tb = tris[tj].v;
                        let ib = [
                            if tb[0] == v { u } else { tb[0] },
                            if tb[1] == v { u } else { tb[1] },
                            if tb[2] == v { u } else { tb[2] },
                        ];
                        let vb = [
                            if ib[0] == u { new_p } else { verts[ib[0]] },
                            if ib[1] == u { new_p } else { verts[ib[1]] },
                            if ib[2] == u { new_p } else { verts[ib[2]] },
                        ];
                        if crate::boolean::tri_pair_self_intersects(va, ia, vb, ib, mesh_scale) {
                            self_hit = true;
                            break 'ring_check;
                        }
                    }
                    grid.query_aabb(&abb_a, aabb_eps, &mut grid_cands);
                    for &other_ti in &grid_cands {
                        if !alive_tri[other_ti] || ring_flags[other_ti] {
                            continue;
                        }
                        let tb = tris[other_ti].v;
                        if (tb[0] == u || tb[1] == u || tb[2] == u) && (tb[0] == v || tb[1] == v || tb[2] == v) {
                            continue;
                        }
                        let vb = [verts[tb[0]], verts[tb[1]], verts[tb[2]]];
                        if crate::boolean::tri_pair_self_intersects(va, ia, vb, tb, mesh_scale) {
                            self_hit = true;
                            break 'ring_check;
                        }
                    }
                }
                if self_hit {
                    rejected_strict += 1;
                    continue;
                }
            }

            chosen_pt = Some(new_p);
            break;
        }

        for &ti in &ring_tris {
            ring_flags[ti] = false;
        }
        let Some(new_p) = chosen_pt else {
            continue;
        };

        // Per-wedge attribute interpolation across the collapsed edge (u, v) -> new_p
        let edge_vec = verts[v] - verts[u];
        let edge_len2 = edge_vec.len_sq();
        let alpha = if edge_len2 > 1e-24 {
            ((new_p - verts[u]).dot(edge_vec) / edge_len2).clamp(0.0, 1.0)
        } else {
            0.5
        };

        let mut shared_samples: SmallVec<[usize; 2]> = SmallVec::new();
        for &ti in &v_tris[u] {
            if !alive_tri[ti] { continue; }
            let t = tris[ti].v;
            if t[0] == v || t[1] == v || t[2] == v {
                shared_samples.push(ti);
            }
        }
        let interp_uv2 = |a: [f32; 2], b: [f32; 2]| -> [f32; 2] {
            [
                crate::det_math::canon_f32((a[0] as f64 * (1.0 - alpha) + b[0] as f64 * alpha) as f32),
                crate::det_math::canon_f32((a[1] as f64 * (1.0 - alpha) + b[1] as f64 * alpha) as f32),
            ]
        };
        let interp_nrm3 = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
            let n = Vec3::new(
                a[0] as f64 * (1.0 - alpha) + b[0] as f64 * alpha,
                a[1] as f64 * (1.0 - alpha) + b[1] as f64 * alpha,
                a[2] as f64 * (1.0 - alpha) + b[2] as f64 * alpha,
            );
            let nu = if n.len_sq() > 1e-24 { n.normalized() } else { Vec3::Z };
            [
                crate::det_math::canon_f32(nu.x as f32),
                crate::det_math::canon_f32(nu.y as f32),
                crate::det_math::canon_f32(nu.z as f32),
            ]
        };
        #[derive(Clone)]
        struct WedgeSample {
            mat_id: u16,
            slot: Option<String>,
            uv_u: [f32; 2],
            uv_v: [f32; 2],
            uv2_u: [f32; 2],
            uv2_v: [f32; 2],
            nrm_u: [f32; 3],
            nrm_v: [f32; 3],
            col_u: [f32; 4],
            col_v: [f32; 4],
            attr_u: Vec<[f32; 4]>,
            attr_v: Vec<[f32; 4]>,
        }
        let mut wedges: SmallVec<[WedgeSample; 2]> = SmallVec::new();
        for &sti in &shared_samples {
            let wt = &tris[sti];
            if let (Some(iu), Some(iv)) = (
                wt.v.iter().position(|&x| x == u),
                wt.v.iter().position(|&x| x == v),
            ) {
                wedges.push(WedgeSample {
                    mat_id: wt.mat_id,
                    slot: wt.slot.clone(),
                    uv_u: wt.uvs[iu],
                    uv_v: wt.uvs[iv],
                    uv2_u: wt.uvs2[iu],
                    uv2_v: wt.uvs2[iv],
                    nrm_u: wt.nrms[iu],
                    nrm_v: wt.nrms[iv],
                    col_u: wt.cols[iu],
                    col_v: wt.cols[iv],
                    attr_u: wt.attrs.iter().map(|a| a[iu]).collect(),
                    attr_v: wt.attrs.iter().map(|a| a[iv]).collect(),
                });
            }
        }
        let pick_wedge = |wt: &WorkTri, slot_i: usize, is_v: bool| -> Option<&WedgeSample> {
            if wedges.is_empty() {
                return None;
            }
            if wedges.len() == 1 {
                return Some(&wedges[0]);
            }
            let cur_uv = wt.uvs[slot_i];
            let cur_uv2 = wt.uvs2[slot_i];
            let cur_col = wt.cols[slot_i];
            let mut best_w = 0usize;
            let mut best_d = f64::INFINITY;
            for (wi, w) in wedges.iter().enumerate() {
                let mut d = if w.mat_id == wt.mat_id && w.slot == wt.slot { 0.0 } else { 10.0 };
                if has_any_uvs {
                    let ref_uv = if is_v { w.uv_v } else { w.uv_u };
                    d += ((cur_uv[0] - ref_uv[0]).abs() + (cur_uv[1] - ref_uv[1]).abs()) as f64;
                }
                if has_any_uvs2 {
                    let ref_uv2 = if is_v { w.uv2_v } else { w.uv2_u };
                    d += ((cur_uv2[0] - ref_uv2[0]).abs() + (cur_uv2[1] - ref_uv2[1]).abs()) as f64;
                }
                if has_any_cols {
                    let ref_c = if is_v { w.col_v } else { w.col_u };
                    d += ((cur_col[0] - ref_c[0]).abs()
                        + (cur_col[1] - ref_c[1]).abs()
                        + (cur_col[2] - ref_c[2]).abs()) as f64;
                }
                if d < best_d {
                    best_d = d;
                    best_w = wi;
                }
            }
            Some(&wedges[best_w])
        };

        if let Some(ref mut grid) = grid_opt {
            for &ti in &ring_tris {
                grid.remove(ti);
            }
            for &sti in &shared_samples {
                grid.remove(sti);
            }
        }

        // Perform collapse: merge v into u at new_p
        verts[u] = new_p;
        quadrics[u] = quadrics[u].add(&quadrics[v]);
        vert_protected_cnt[u] = vert_protected_cnt[u].max(vert_protected_cnt[v]);
        vert_seam_weight[u] = vert_seam_weight[u].max(vert_seam_weight[v]);
        alive_vert[v] = false;
        vert_ver[u] = vert_ver[u].wrapping_add(1);

        let moved = std::mem::take(&mut v_tris[v]);
        for &ti in &v_tris[u] {
            if !alive_tri[ti] { continue; }
            let wt = &mut tris[ti];
            if wt.v[0] == v || wt.v[1] == v || wt.v[2] == v { continue; }
            if let Some(iu) = wt.v.iter().position(|&x| x == u) {
                if let Some(w) = pick_wedge(wt, iu, false) {
                    if has_any_uvs {
                        wt.uvs[iu] = interp_uv2(w.uv_u, w.uv_v);
                    }
                    if has_any_uvs2 {
                        wt.uvs2[iu] = interp_uv2(w.uv2_u, w.uv2_v);
                    }
                    if has_any_nrms {
                        wt.nrms[iu] = interp_nrm3(w.nrm_u, w.nrm_v);
                    }
                    if has_any_cols {
                        wt.cols[iu] = crate::mesh::lerp_attr4(crate::mesh::CustomAttrKind::Vec4, w.col_u, w.col_v, alpha);
                    }
                    for ai in 0..n_attrs {
                        wt.attrs[ai][iu] = crate::mesh::lerp_attr4(attr_keys[ai].1, w.attr_u[ai], w.attr_v[ai], alpha);
                    }
                }
            }
        }
        for ti in moved {
            if !alive_tri[ti] { continue; }
            let wt = &mut tris[ti];
            if wt.v[0] == u || wt.v[1] == u || wt.v[2] == u {
                alive_tri[ti] = false;
                live_count = live_count.saturating_sub(1);
            } else {
                if let Some(iv) = wt.v.iter().position(|&x| x == v) {
                    if let Some(w) = pick_wedge(wt, iv, true) {
                        if has_any_uvs {
                            wt.uvs[iv] = interp_uv2(w.uv_u, w.uv_v);
                        }
                        if has_any_uvs2 {
                            wt.uvs2[iv] = interp_uv2(w.uv2_u, w.uv2_v);
                        }
                        if has_any_nrms {
                            wt.nrms[iv] = interp_nrm3(w.nrm_u, w.nrm_v);
                        }
                        if has_any_cols {
                            wt.cols[iv] = crate::mesh::lerp_attr4(crate::mesh::CustomAttrKind::Vec4, w.col_u, w.col_v, alpha);
                        }
                        for ai in 0..n_attrs {
                            wt.attrs[ai][iv] = crate::mesh::lerp_attr4(attr_keys[ai].1, w.attr_u[ai], w.attr_v[ai], alpha);
                        }
                    }
                    wt.v[iv] = u;
                }
                v_tris[u].push(ti);
            }
        }
        v_tris[u].retain(|&ti| alive_tri[ti]);

        if let Some(ref mut grid) = grid_opt {
            for &ti in &ring_tris {
                if alive_tri[ti] {
                    let t = tris[ti].v;
                    let p0 = verts[t[0]];
                    let p1 = verts[t[1]];
                    let p2 = verts[t[2]];
                    grid.insert(
                        ti,
                        Aabb {
                            min: p0.min(p1).min(p2),
                            max: p0.max(p1).max(p2),
                        },
                    );
                }
            }
        }

        if opts.strict && live_count <= next_snap_at && snapshots.len() < 6 {
            snapshots.push((live_count, verts.clone(), tris.clone(), alive_tri.clone()));
            next_snap_at = live_count.saturating_sub(snap_step);
        }

        // Re-score incident edges of u
        let mut uniq_n: Vec<usize> = Vec::with_capacity(16);
        for &ti in &v_tris[u] {
            for &w in &tris[ti].v {
                if w != u && alive_vert[w] && !uniq_n.contains(&w) {
                    uniq_n.push(w);
                }
            }
        }
        for w in uniq_n {
            let (a, b) = if u < w { (u, w) } else { (w, u) };
            let (cost, best_pt) = eval_edge(a, b, &verts, &quadrics, &vert_protected_cnt, &vert_seam_weight);
            heap.push(EdgeItem { cost, u: a, v: b, ver_u: vert_ver[a], ver_v: vert_ver[b], best_pt });
        }
    }

    let mut out = build_mesh(&verts, &tris, &alive_tri);
    let mut warn: Option<String> = None;

    if let Some(ref orig_inv) = input_inv {
        if !is_strict_valid(&out, orig_inv) {
            let mut stepped_back = false;
            for (scnt, sv, st, sa) in snapshots.into_iter().rev() {
                let cand = build_mesh(&sv, &st, &sa);
                if is_strict_valid(&cand, orig_inv) {
                    warn = Some(format!(
                        "decimate(strict): stepped back to {scnt} faces (target {goal}) to avoid self-intersection"
                    ));
                    out = cand;
                    stepped_back = true;
                    break;
                }
            }
            if !stepped_back {
                warn = Some(format!(
                    "decimate(strict): kept original {} faces (target {goal}) to avoid self-intersection",
                    mesh.faces.len()
                ));
                out = mesh.clone();
            }
        } else if live_count > goal + 2 {
            if rejected_strict > 0 {
                warn = Some(format!(
                    "decimate(strict): stopped at {} faces (target {goal}, rejected {rejected_strict} self-intersecting collapses)",
                    out.faces.len()
                ));
            } else {
                warn = Some(format!(
                    "decimate(strict): stopped at {} faces (target {goal}; remaining collapses blocked by topology/flip/sliver guards)",
                    out.faces.len()
                ));
            }
        }
    }

    Ok((out, warn))
}

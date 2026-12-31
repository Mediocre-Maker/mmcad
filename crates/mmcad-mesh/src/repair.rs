//! Deterministic half-edge manifold repair: spatial vertex welding, degenerate/sliver
//! triangle removal, duplicate face deduplication, non-manifold edge & pinch-vertex
//! splitting, consistent winding propagation, and outward shell orientation.

use crate::math::{canon_f64, Vec3};
use crate::topology::{
    analyze_manifold, compact_vertices, edge_key, face_unit_normal, tri_area, triangulate_ir_mesh,
    ManifoldDiagnostics,
};
use mmcad_ir::{IrCustomAttr, IrFace, IrMesh, IrScene, MeshPass, ScenePass};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Configuration for [`repair_mesh`] and [`RepairPass`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepairConfig {
    /// Spatial welding radius (`>= 0.0`). Set to `0.0` for exact bit-match welding only.
    pub weld_eps: f64,
    /// Minimum triangle area; triangles with area `<= min_area` are removed.
    pub min_area: f64,
    /// Remove duplicate triangles sharing the same 3 vertex indices.
    pub dedup_faces: bool,
    /// Prune dangling fins and split non-manifold edges and pinch vertices.
    pub fix_non_manifold: bool,
    /// Propagate consistent half-edge winding and orient closed shells outward.
    pub fix_winding: bool,
}

impl Default for RepairConfig {
    fn default() -> Self {
        Self {
            weld_eps: 1e-5,
            min_area: 1e-12,
            dedup_faces: true,
            fix_non_manifold: true,
            fix_winding: true,
        }
    }
}

/// Structured result returned by [`repair_mesh`].
#[derive(Debug, Clone)]
pub struct RepairReport {
    pub mesh: IrMesh,
    pub before: ManifoldDiagnostics,
    pub after: ManifoldDiagnostics,
    pub welded_vertices: usize,
    pub removed_degenerate_faces: usize,
    pub removed_duplicate_faces: usize,
    pub pruned_fin_faces: usize,
    pub split_vertices: usize,
    pub flipped_faces: usize,
}

fn validate_config(cfg: &RepairConfig) -> Result<(), String> {
    if !cfg.weld_eps.is_finite() || cfg.weld_eps < 0.0 {
        return Err(format!(
            "mmcad-mesh repair: weld_eps must be finite and >= 0 (got {})",
            cfg.weld_eps
        ));
    }
    if !cfg.min_area.is_finite() || cfg.min_area < 0.0 {
        return Err(format!(
            "mmcad-mesh repair: min_area must be finite and >= 0 (got {})",
            cfg.min_area
        ));
    }
    Ok(())
}

fn pos_bits(p: [f64; 3]) -> (u64, u64, u64) {
    (
        canon_f64(p[0]).to_bits(),
        canon_f64(p[1]).to_bits(),
        canon_f64(p[2]).to_bits(),
    )
}

fn flip_face_and_attrs(face: &mut IrFace, attrs: &mut [IrCustomAttr], fi: usize) {
    if face.verts.len() == 3 {
        face.verts.swap(1, 2);
        if face.uvs.len() == 3 {
            face.uvs.swap(1, 2);
        }
        if face.uvs2.len() == 3 {
            face.uvs2.swap(1, 2);
        }
        if face.normals.len() == 3 {
            face.normals.swap(1, 2);
            for n in &mut face.normals {
                n[0] = -n[0];
                n[1] = -n[1];
                n[2] = -n[2];
            }
        }
        if face.colors.len() == 3 {
            face.colors.swap(1, 2);
        }
        for attr in attrs {
            if let Some(row) = attr.corners.get_mut(fi) {
                if row.len() == 3 {
                    row.swap(1, 2);
                }
            }
        }
    } else {
        face.verts.reverse();
        face.uvs.reverse();
        face.uvs2.reverse();
        face.normals.reverse();
        for n in &mut face.normals {
            n[0] = -n[0];
            n[1] = -n[1];
            n[2] = -n[2];
        }
        face.colors.reverse();
        for attr in attrs {
            if let Some(row) = attr.corners.get_mut(fi) {
                row.reverse();
            }
        }
    }
}

fn rebuild_edge_map(faces: &[IrFace]) -> BTreeMap<(usize, usize), Vec<(usize, bool)>> {
    let mut map: BTreeMap<(usize, usize), Vec<(usize, bool)>> = BTreeMap::new();
    for (fi, f) in faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                let (a, b, dir) = if u < v { (u, v, true) } else { (v, u, false) };
                map.entry((a, b)).or_default().push((fi, dir));
            }
        }
    }
    map
}

fn keep_face_indices(
    faces: Vec<IrFace>,
    attrs: &mut [IrCustomAttr],
    keep: &[bool],
) -> Vec<IrFace> {
    let mut new_faces = Vec::with_capacity(faces.len());
    let mut new_attr_rows: Vec<Vec<Vec<[f32; 4]>>> =
        vec![Vec::with_capacity(faces.len()); attrs.len()];
    for (fi, f) in faces.into_iter().enumerate() {
        if keep[fi] {
            new_faces.push(f);
            for (ai, attr) in attrs.iter().enumerate() {
                new_attr_rows[ai].push(attr.corners[fi].clone());
            }
        }
    }
    for (ai, attr) in attrs.iter_mut().enumerate() {
        attr.corners = std::mem::take(&mut new_attr_rows[ai]);
    }
    new_faces
}

/// Repair cracks, degenerate/duplicate triangles, non-manifold edges/pinch vertices,
/// and inconsistent winding on an [`IrMesh`].
pub fn repair_mesh(mesh: &IrMesh, cfg: &RepairConfig) -> Result<RepairReport, String> {
    mesh.validate()?;
    validate_config(cfg)?;

    let mut work = triangulate_ir_mesh(mesh);
    let before = analyze_manifold(&work);
    let nv = work.verts.len();

    // 1. Deterministic 27-neighbor spatial vertex welding (lowest-index representative wins).
    let mut remap: Vec<usize> = (0..nv).collect();
    let mut welded_vertices = 0usize;
    if cfg.weld_eps == 0.0 {
        let mut exact: BTreeMap<(u64, u64, u64), usize> = BTreeMap::new();
        for (vi, &p) in work.verts.iter().enumerate() {
            let key = pos_bits(p);
            if let Some(&rep) = exact.get(&key) {
                remap[vi] = rep;
                welded_vertices += 1;
            } else {
                exact.insert(key, vi);
            }
        }
    } else {
        let h = cfg.weld_eps.max(1e-9);
        let inv_h = 1.0 / h;
        let eps_sq = cfg.weld_eps * cfg.weld_eps;
        let mut grid: BTreeMap<(i64, i64, i64), Vec<usize>> = BTreeMap::new();
        let quant_coord = |val: f64| -> i64 {
            let q = (val * inv_h).floor();
            if q <= (i64::MIN as f64) {
                i64::MIN
            } else if q >= (i64::MAX as f64) {
                i64::MAX
            } else {
                q as i64
            }
        };
        for (vi, remap_slot) in remap.iter_mut().enumerate().take(nv) {
            let p = Vec3::from_array(work.verts[vi]);
            let gx = quant_coord(p.x);
            let gy = quant_coord(p.y);
            let gz = quant_coord(p.z);
            let mut best_rep = usize::MAX;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(bucket) = grid.get(&(
                            gx.saturating_add(dx),
                            gy.saturating_add(dy),
                            gz.saturating_add(dz),
                        )) {
                            for &cand in bucket {
                                if cand < best_rep
                                    && p.dist_sq(Vec3::from_array(work.verts[cand])) <= eps_sq
                                {
                                    best_rep = cand;
                                }
                            }
                        }
                    }
                }
            }
            if best_rep != usize::MAX {
                *remap_slot = best_rep;
                welded_vertices += 1;
            } else {
                grid.entry((gx, gy, gz)).or_default().push(vi);
            }
        }
    }

    for f in &mut work.faces {
        for vi in &mut f.verts {
            *vi = remap[*vi];
        }
    }
    let mut remapped_sharp: Vec<(usize, usize)> = Vec::with_capacity(work.sharp_edges.len());
    for &(a, b) in &work.sharp_edges {
        let ra = remap[a];
        let rb = remap[b];
        if ra != rb {
            remapped_sharp.push(edge_key(ra, rb));
        }
    }
    remapped_sharp.sort_unstable();
    remapped_sharp.dedup();
    work.sharp_edges = remapped_sharp;

    // 2. Degenerate / sliver triangle removal.
    let mut removed_degenerate_faces = 0usize;
    let mut keep = vec![true; work.faces.len()];
    for (fi, f) in work.faces.iter().enumerate() {
        if f.verts.len() != 3 {
            keep[fi] = false;
            removed_degenerate_faces += 1;
            continue;
        }
        let [a, b, c] = [f.verts[0], f.verts[1], f.verts[2]];
        if a == b || b == c || c == a {
            keep[fi] = false;
            removed_degenerate_faces += 1;
            continue;
        }
        let area = tri_area(
            Vec3::from_array(work.verts[a]),
            Vec3::from_array(work.verts[b]),
            Vec3::from_array(work.verts[c]),
        );
        if area <= cfg.min_area || !area.is_finite() {
            keep[fi] = false;
            removed_degenerate_faces += 1;
        }
    }
    work.faces = keep_face_indices(work.faces, &mut work.custom_attrs, &keep);

    // 3. Duplicate face deduplication.
    let mut removed_duplicate_faces = 0usize;
    if cfg.dedup_faces {
        let mut seen: BTreeSet<[usize; 3]> = BTreeSet::new();
        let mut keep_dup = vec![true; work.faces.len()];
        for (fi, f) in work.faces.iter().enumerate() {
            let mut key = [f.verts[0], f.verts[1], f.verts[2]];
            key.sort_unstable();
            if !seen.insert(key) {
                keep_dup[fi] = false;
                removed_duplicate_faces += 1;
            }
        }
        if removed_duplicate_faces > 0 {
            work.faces = keep_face_indices(work.faces, &mut work.custom_attrs, &keep_dup);
        }
    }

    // 4. Non-manifold edge & pinch-vertex repair.
    let mut pruned_fin_faces = 0usize;
    let mut split_vertices = 0usize;
    if cfg.fix_non_manifold {
        // 4a. Iteratively prune dangling fin faces touching both a boundary edge (deg 1)
        //     and a non-manifold edge (deg >= 3).
        loop {
            let edge_map = rebuild_edge_map(&work.faces);
            let mut keep_fin = vec![true; work.faces.len()];
            let mut pruned_round = 0usize;
            for (fi, f) in work.faces.iter().enumerate() {
                let mut has_boundary = false;
                let mut has_nm = false;
                for i in 0..3 {
                    let ek = edge_key(f.verts[i], f.verts[(i + 1) % 3]);
                    let deg = edge_map.get(&ek).map_or(0, Vec::len);
                    if deg == 1 {
                        has_boundary = true;
                    } else if deg >= 3 {
                        has_nm = true;
                    }
                }
                if has_boundary && has_nm {
                    keep_fin[fi] = false;
                    pruned_round += 1;
                }
            }
            if pruned_round == 0 {
                break;
            }
            pruned_fin_faces += pruned_round;
            work.faces = keep_face_indices(work.faces, &mut work.custom_attrs, &keep_fin);
        }

        // 4b. Split remaining non-manifold edges (deg >= 3) into manifold pairs while
        //     cloning seam vertices for excess sheets. Prefer pairing faces whose
        //     normals match best and whose half-edges oppose.
        for _iter in 0..16 {
            let edge_map = rebuild_edge_map(&work.faces);
            type EdgeIncEntry = ((usize, usize), Vec<(usize, bool)>);
            let nm_edges: Vec<EdgeIncEntry> = edge_map
                .into_iter()
                .filter(|(_, inc)| inc.len() > 2)
                .collect();
            if nm_edges.is_empty() {
                break;
            }
            let normals: Vec<Vec3> = work
                .faces
                .iter()
                .map(|f| face_unit_normal(&work.verts, &f.verts))
                .collect();
            let mut changed = false;

            for ((u, v), inc) in nm_edges {
                let mut remaining: Vec<(usize, bool)> = inc;
                let mut sheets: Vec<Vec<usize>> = Vec::new();
                while !remaining.is_empty() {
                    let (f0, dir0) = remaining.remove(0);
                    // Prefer opposite half-edge with highest normal dot product.
                    let mut best_idx: Option<usize> = None;
                    let mut best_score = f64::NEG_INFINITY;
                    for (idx, &(f1, dir1)) in remaining.iter().enumerate() {
                        let opp_bonus = if dir1 != dir0 { 2.0 } else { 0.0 };
                        let score = opp_bonus + normals[f0].dot(normals[f1]);
                        if score > best_score
                            || (score == best_score
                                && best_idx.is_some_and(|bi| f1 < remaining[bi].0))
                        {
                            best_score = score;
                            best_idx = Some(idx);
                        }
                    }
                    if let Some(bi) = best_idx {
                        let (f1, _) = remaining.remove(bi);
                        sheets.push(vec![f0, f1]);
                    } else {
                        sheets.push(vec![f0]);
                    }
                }
                if sheets.len() <= 1 {
                    continue;
                }
                // Keep sheet 0 attached to (u, v). For each excess sheet, clone u and v
                // and reassign them on the sheet's faces plus any edge-adjacent faces
                // reaching u/v strictly through the excess sheet's side.
                for sheet in sheets.into_iter().skip(1) {
                    let new_u = work.verts.len();
                    work.verts.push(work.verts[u]);
                    let new_v = work.verts.len();
                    work.verts.push(work.verts[v]);
                    split_vertices += 2;
                    let sheet_set: BTreeSet<usize> = sheet.iter().copied().collect();

                    // Propagate new_u / new_v across faces touching the non-manifold sheet
                    // without crossing back through edge (u, v).
                    let adj_map = rebuild_edge_map(&work.faces);
                    for (endpoint, new_ep) in [(u, new_u), (v, new_v)] {
                        // Collect connected component of endpoint-incident faces starting from sheet
                        // where edges other than (u, v) have degree == 2.
                        let mut comp: BTreeSet<usize> = sheet_set.clone();
                        let mut queue: VecDeque<usize> = sheet.iter().copied().collect();
                        while let Some(fi) = queue.pop_front() {
                            let fv = work.faces[fi].verts.clone();
                            for k in 0..3 {
                                let a = fv[k];
                                let b = fv[(k + 1) % 3];
                                if a != endpoint && b != endpoint {
                                    continue;
                                }
                                let ek = edge_key(a, b);
                                if ek == (u, v) {
                                    continue;
                                }
                                if let Some(nbrs) = adj_map.get(&ek) {
                                    if nbrs.len() == 2 {
                                        for &(nfi, _) in nbrs {
                                            if comp.insert(nfi) {
                                                queue.push_back(nfi);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        for fi in comp {
                            for vert in &mut work.faces[fi].verts {
                                if *vert == endpoint {
                                    *vert = new_ep;
                                }
                            }
                        }
                    }
                    changed = true;
                }
                if changed {
                    break;
                }
            }
            if !changed {
                break;
            }
        }

        // 4c. Split pinch vertices (multiple edge-connected face umbrellas around one vertex).
        loop {
            let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); work.verts.len()];
            for (fi, f) in work.faces.iter().enumerate() {
                for &vi in &f.verts {
                    if vert_faces[vi].last().copied() != Some(fi) {
                        vert_faces[vi].push(fi);
                    }
                }
            }
            let mut did_split = false;
            for (vi, inc) in vert_faces.iter().enumerate() {
                if inc.len() <= 1 {
                    continue;
                }
                let mut adj_by_other: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for (li, &fi) in inc.iter().enumerate() {
                    let fv = &work.faces[fi].verts;
                    for k in 0..3 {
                        if fv[k] == vi {
                            let prev = fv[(k + 2) % 3];
                            let next = fv[(k + 1) % 3];
                            adj_by_other.entry(prev).or_default().push(li);
                            adj_by_other.entry(next).or_default().push(li);
                        }
                    }
                }
                let mut local_adj: Vec<Vec<usize>> = vec![Vec::new(); inc.len()];
                for grp in adj_by_other.values() {
                    if grp.len() >= 2 {
                        for i in 1..grp.len() {
                            local_adj[grp[0]].push(grp[i]);
                            local_adj[grp[i]].push(grp[0]);
                        }
                    }
                }
                let mut visited = vec![false; inc.len()];
                let mut umbrellas: Vec<Vec<usize>> = Vec::new();
                for start in 0..inc.len() {
                    if visited[start] {
                        continue;
                    }
                    let mut q = VecDeque::new();
                    let mut comp = Vec::new();
                    visited[start] = true;
                    q.push_back(start);
                    while let Some(u) = q.pop_front() {
                        comp.push(inc[u]);
                        for &nxt in &local_adj[u] {
                            if !visited[nxt] {
                                visited[nxt] = true;
                                q.push_back(nxt);
                            }
                        }
                    }
                    umbrellas.push(comp);
                }
                if umbrellas.len() > 1 {
                    for comp in umbrellas.into_iter().skip(1) {
                        let new_vi = work.verts.len();
                        work.verts.push(work.verts[vi]);
                        split_vertices += 1;
                        for fi in comp {
                            for vert in &mut work.faces[fi].verts {
                                if *vert == vi {
                                    *vert = new_vi;
                                }
                            }
                        }
                    }
                    did_split = true;
                }
            }
            if !did_split {
                break;
            }
        }
    }

    // 5. Consistent winding propagation & outward shell orientation.
    let mut flipped_faces = 0usize;
    if cfg.fix_winding && !work.faces.is_empty() {
        let nf = work.faces.len();
        let edge_map = rebuild_edge_map(&work.faces);
        let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); nf];
        for inc in edge_map.values() {
            if inc.len() == 2 {
                let (f0, d0) = inc[0];
                let (f1, d1) = inc[1];
                let same_dir = d0 == d1;
                adj[f0].push((f1, same_dir));
                adj[f1].push((f0, same_dir));
            }
        }

        let mut origin = Vec3::from_array(work.verts[0]);
        for v in &work.verts[1..] {
            origin = origin.min(Vec3::from_array(*v));
        }

        let mut visited = vec![false; nf];
        let mut flip_flag = vec![false; nf];
        for start in 0..nf {
            if visited[start] {
                continue;
            }
            let mut shell = Vec::new();
            let mut q = VecDeque::new();
            visited[start] = true;
            q.push_back(start);
            while let Some(fi) = q.pop_front() {
                shell.push(fi);
                for &(nfi, same_dir) in &adj[fi] {
                    if !visited[nfi] {
                        visited[nfi] = true;
                        flip_flag[nfi] = if same_dir {
                            !flip_flag[fi]
                        } else {
                            flip_flag[fi]
                        };
                        q.push_back(nfi);
                    }
                }
            }
            for &fi in &shell {
                if flip_flag[fi] {
                    flip_face_and_attrs(&mut work.faces[fi], &mut work.custom_attrs, fi);
                    flipped_faces += 1;
                }
            }

            // Check whether this shell is closed; if so and signed volume < 0, invert the whole shell.
            let mut is_closed = true;
            for &fi in &shell {
                let fv = &work.faces[fi].verts;
                for i in 0..3 {
                    let ek = edge_key(fv[i], fv[(i + 1) % 3]);
                    if edge_map.get(&ek).map_or(0, Vec::len) != 2 {
                        is_closed = false;
                        break;
                    }
                }
                if !is_closed {
                    break;
                }
            }
            if is_closed && !work.inverted_shell {
                let mut vol = 0.0f64;
                for &fi in &shell {
                    let fv = &work.faces[fi].verts;
                    let p0 = Vec3::from_array(work.verts[fv[0]]) - origin;
                    let p1 = Vec3::from_array(work.verts[fv[1]]) - origin;
                    let p2 = Vec3::from_array(work.verts[fv[2]]) - origin;
                    vol += p0.dot(p1.cross(p2)) / 6.0;
                }
                if vol < 0.0 {
                    for &fi in &shell {
                        flip_face_and_attrs(&mut work.faces[fi], &mut work.custom_attrs, fi);
                        flipped_faces += 1;
                    }
                }
            }
        }
    }

    compact_vertices(&mut work);
    let after = analyze_manifold(&work);

    Ok(RepairReport {
        mesh: work,
        before,
        after,
        welded_vertices,
        removed_degenerate_faces,
        removed_duplicate_faces,
        pruned_fin_faces,
        split_vertices,
        flipped_faces,
    })
}

/// Apply [`repair_mesh`] to every unique mesh in an [`IrScene`].
pub fn repair_scene(scene: &IrScene, cfg: &RepairConfig) -> Result<(IrScene, Vec<RepairReport>), String> {
    scene.validate()?;
    let mut out = scene.clone();
    let mut reports = Vec::with_capacity(out.meshes.len());
    for m in &mut out.meshes {
        let rep = repair_mesh(m, cfg)?;
        *m = rep.mesh.clone();
        reports.push(rep);
    }
    Ok((out, reports))
}

/// Composable `mmcad-ir` pass performing deterministic half-edge manifold repair.
#[derive(Debug, Clone, Default)]
pub struct RepairPass {
    pub config: RepairConfig,
}

impl MeshPass for RepairPass {
    fn pass_name(&self) -> &'static str {
        "mmcad-mesh::repair"
    }

    fn apply_mesh(&self, mesh: &IrMesh) -> Result<IrMesh, String> {
        repair_mesh(mesh, &self.config).map(|r| r.mesh)
    }
}

impl ScenePass for RepairPass {
    fn pass_name(&self) -> &'static str {
        "mmcad-mesh::scene_repair"
    }

    fn apply_scene(&self, scene: &IrScene) -> Result<IrScene, String> {
        repair_scene(scene, &self.config).map(|(s, _)| s)
    }
}

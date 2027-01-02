//! Ordered boundary ring extraction (`ring_of`) and topological manifold welding
//! (`weld_meshes`) for shared-ring `station_loft` assemblies.

use crate::math::Vec3;
use mmcad_ir::{IrMaterial, IrMesh};
use std::collections::{BTreeMap, BTreeSet};

/// Which end of a lofted tube to extract via [`ring_of`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RingEnd {
    Start,
    End,
}

impl RingEnd {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Start => "ring_start",
            Self::End => "ring_end",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "start" | "bottom" | "base" => Ok(Self::Start),
            "end" | "top" => Ok(Self::End),
            other => Err(format!(
                "ring_of: unknown end '{other}' (expected 'start' or 'end')"
            )),
        }
    }
}

/// Directed boundary half-edge cycle extracted from an open `IrMesh`.
#[derive(Debug, Clone)]
pub(crate) struct BoundaryLoop {
    /// Vertex indices following the mesh's directed boundary half-edge order.
    pub verts: Vec<usize>,
    /// Faces immediately incident to the boundary half-edges.
    pub faces: Vec<usize>,
    pub has_start_tag: bool,
    pub has_end_tag: bool,
    pub centroid: Vec3,
}

type EdgeIncidenceMap = BTreeMap<(usize, usize), Vec<(usize, usize, usize)>>;

/// Compute directed edge incidence map `(lo, hi) -> Vec<(face_idx, u, v)>`.
pub(crate) fn build_edge_map(mesh: &IrMesh) -> EdgeIncidenceMap {
    let mut map: EdgeIncidenceMap = BTreeMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            map.entry(key).or_default().push((fi, u, v));
        }
    }
    map
}

/// Extract all simple directed boundary loops from `mesh`, failing if non-manifold edges exist.
pub(crate) fn extract_boundary_loops(mesh: &IrMesh) -> Result<Vec<BoundaryLoop>, String> {
    let edge_map = build_edge_map(mesh);
    let mut next_edge: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    let mut half_edges: Vec<(usize, usize, usize)> = Vec::new();
    for entries in edge_map.values() {
        if entries.len() > 2 {
            return Err(format!(
                "non-manifold edge detected ({} incident faces) during ring extraction",
                entries.len()
            ));
        }
        if entries.len() == 1 {
            let (fi, u, v) = entries[0];
            next_edge.entry(u).or_default().push((v, fi));
            half_edges.push((u, v, fi));
        }
    }
    if half_edges.is_empty() {
        return Ok(Vec::new());
    }
    for (&u, outs) in &next_edge {
        if outs.len() > 1 {
            return Err(format!(
                "non-manifold boundary vertex {u} has {} outgoing boundary edges",
                outs.len()
            ));
        }
    }

    let mut visited: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut loops = Vec::new();
    for &(start_u, start_v, start_fi) in &half_edges {
        if visited.contains(&(start_u, start_v)) {
            continue;
        }
        let mut verts = Vec::new();
        let mut faces = Vec::new();
        let mut u = start_u;
        let mut v = start_v;
        let mut fi = start_fi;
        loop {
            if !visited.insert((u, v)) {
                return Err("boundary loop failed to close cleanly".into());
            }
            verts.push(u);
            faces.push(fi);
            if v == start_u {
                break;
            }
            let Some(outs) = next_edge.get(&v) else {
                return Err("open boundary chain does not form a closed loop".into());
            };
            let (nv, nfi) = outs[0];
            u = v;
            v = nv;
            fi = nfi;
            if verts.len() > half_edges.len() + 1 {
                return Err("boundary loop traversal exceeded edge count".into());
            }
        }
        if verts.len() < 3 {
            return Err(format!(
                "degenerate boundary loop with only {} vertices",
                verts.len()
            ));
        }
        let mut has_start = false;
        let mut has_end = false;
        for &fidx in &faces {
            for t in &mesh.faces[fidx].tags {
                if t == "ring_start" {
                    has_start = true;
                } else if t == "ring_end" {
                    has_end = true;
                }
            }
        }
        let mut c = Vec3::ZERO;
        for &vi in &verts {
            c += Vec3::from_array(mesh.verts[vi]);
        }
        c = c / (verts.len() as f64);
        loops.push(BoundaryLoop {
            verts,
            faces,
            has_start_tag: has_start,
            has_end_tag: has_end,
            centroid: c,
        });
    }
    Ok(loops)
}

/// Find the seam loop between `"side"` faces and a capped end (`"ring_start"` / `"ring_end"`).
fn extract_capped_seam_loop(mesh: &IrMesh, end: RingEnd) -> Option<Vec<usize>> {
    let tag = end.tag();
    let edge_map = build_edge_map(mesh);
    let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for entries in edge_map.values() {
        if entries.len() != 2 {
            continue;
        }
        let f0_cap = mesh.faces[entries[0].0].tags.iter().any(|t| t == tag)
            && !mesh.faces[entries[0].0].tags.iter().any(|t| t == "side");
        let f1_cap = mesh.faces[entries[1].0].tags.iter().any(|t| t == tag)
            && !mesh.faces[entries[1].0].tags.iter().any(|t| t == "side");
        let f0_side = mesh.faces[entries[0].0].tags.iter().any(|t| t == "side");
        let f1_side = mesh.faces[entries[1].0].tags.iter().any(|t| t == "side");
        if (f0_cap && f1_side) || (f1_cap && f0_side) {
            let (_, u, v) = if f0_side { entries[0] } else { entries[1] };
            adj.entry(u).or_default().push(v);
        }
    }
    if adj.is_empty() || adj.values().any(|o| o.len() != 1) {
        return None;
    }
    let start = *adj.keys().next()?;
    let mut cycle = Vec::with_capacity(adj.len());
    let mut cur = start;
    loop {
        cycle.push(cur);
        cur = adj[&cur][0];
        if cur == start {
            break;
        }
        if cycle.len() > adj.len() + 1 {
            return None;
        }
    }
    // On `Start` the side half-edge runs in forward `j`; on `End` it runs in reverse `j`.
    if end == RingEnd::End {
        cycle.reverse();
    }
    Some(rotate_to_u_zero_or_min(mesh, cycle))
}

fn cmp_pos(a: [f64; 3], b: [f64; 3]) -> std::cmp::Ordering {
    a[0].total_cmp(&b[0])
        .then_with(|| a[1].total_cmp(&b[1]))
        .then_with(|| a[2].total_cmp(&b[2]))
}

/// Rotate a ring cycle so index `0` aligns with the side-face UV seam `u == 0.0` (if present),
/// falling back to the lexicographically smallest vertex position for determinism.
fn rotate_to_u_zero_or_min(mesh: &IrMesh, mut cycle: Vec<usize>) -> Vec<usize> {
    if cycle.is_empty() {
        return cycle;
    }
    let in_cycle: BTreeSet<usize> = cycle.iter().copied().collect();
    let mut seam_vert: Option<usize> = None;
    for f in &mesh.faces {
        if !f.tags.iter().any(|t| t == "side") || f.uvs.len() != f.verts.len() {
            continue;
        }
        for (k, &vi) in f.verts.iter().enumerate() {
            if in_cycle.contains(&vi) && f.uvs[k][0].abs() <= 1e-6 {
                seam_vert = Some(vi);
                break;
            }
        }
        if seam_vert.is_some() {
            break;
        }
    }
    let anchor_idx = if let Some(sv) = seam_vert {
        cycle.iter().position(|&v| v == sv).unwrap_or(0)
    } else {
        let mut best = 0usize;
        for i in 1..cycle.len() {
            if cmp_pos(mesh.verts[cycle[i]], mesh.verts[cycle[best]]).is_lt() {
                best = i;
            }
        }
        best
    };
    cycle.rotate_left(anchor_idx);
    cycle
}

/// Extract the ordered boundary vertex loop (`[P_0, ..., P_{S-1}]` in forward `j` order)
/// for `"start"` or `"end"` of a lofted mesh.
pub fn ring_of(mesh: &IrMesh, end: RingEnd) -> Result<Vec<[f64; 3]>, String> {
    mesh.validate()?;
    let loops = extract_boundary_loops(mesh)?;
    if !loops.is_empty() {
        let target = end.tag();
        let chosen = if loops.len() == 1 {
            let lp = &loops[0];
            if (end == RingEnd::Start && lp.has_end_tag && !lp.has_start_tag)
                || (end == RingEnd::End && lp.has_start_tag && !lp.has_end_tag)
            {
                // Requested end is capped while the opposite end is open; try capped seam first.
                if let Some(seam) = extract_capped_seam_loop(mesh, end) {
                    return Ok(seam.into_iter().map(|i| mesh.verts[i]).collect());
                }
                return Err(format!(
                    "ring_of: '{target}' is not open on this mesh (only the opposite end is open)"
                ));
            }
            lp
        } else {
            let tagged: Vec<&BoundaryLoop> = loops
                .iter()
                .filter(|lp| match end {
                    RingEnd::Start => lp.has_start_tag && !lp.has_end_tag,
                    RingEnd::End => lp.has_end_tag && !lp.has_start_tag,
                })
                .collect();
            if tagged.len() == 1 {
                tagged[0]
            } else {
                // Disambiguate untagged multi-loop meshes by principal coordinate axis (Z, then Y, then X).
                let mut best = 0usize;
                for i in 1..loops.len() {
                    let a = loops[i].centroid;
                    let b = loops[best].centroid;
                    let cmp = a
                        .z
                        .total_cmp(&b.z)
                        .then_with(|| a.y.total_cmp(&b.y))
                        .then_with(|| a.x.total_cmp(&b.x));
                    let better = match end {
                        RingEnd::Start => cmp.is_lt(),
                        RingEnd::End => cmp.is_gt(),
                    };
                    if better {
                        best = i;
                    }
                }
                &loops[best]
            }
        };
        let mut cycle = chosen.verts.clone();
        if end == RingEnd::End {
            cycle.reverse();
        }
        let ordered = rotate_to_u_zero_or_min(mesh, cycle);
        return Ok(ordered.into_iter().map(|i| mesh.verts[i]).collect());
    }

    if let Some(seam) = extract_capped_seam_loop(mesh, end) {
        return Ok(seam.into_iter().map(|i| mesh.verts[i]).collect());
    }
    Err(format!(
        "ring_of: mesh has no open boundary loop or '{0}' cap seam",
        end.tag()
    ))
}

struct Dsu {
    parent: Vec<usize>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[self.parent[x]];
            self.parent[x] = p;
            x = p;
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

/// Weld two or more open-ring meshes along coincident opposite-winding boundary loops
/// into a single watertight manifold solid (`WT=ok NM=0 B=0`, 1 component).
pub fn weld_meshes(meshes: &[IrMesh], tol: f64) -> Result<IrMesh, String> {
    if meshes.len() < 2 {
        return Err("weld: requires at least 2 meshes".into());
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(format!("weld: tolerance must be finite and >= 0 (got {tol})"));
    }
    let mut part_loops: Vec<Vec<BoundaryLoop>> = Vec::with_capacity(meshes.len());
    let mut all_loops: Vec<(usize, usize)> = Vec::new();
    for (pi, m) in meshes.iter().enumerate() {
        m.validate()?;
        let loops = extract_boundary_loops(m)
            .map_err(|e| format!("weld: part[{pi}] invalid boundary: {e}"))?;
        if loops.is_empty() {
            return Err(format!(
                "weld: part[{pi}] has no open boundary ring (pass open=\"start\"|\"end\"|\"both\" to station_loft)"
            ));
        }
        for li in 0..loops.len() {
            all_loops.push((pi, li));
        }
        part_loops.push(loops);
    }

    if !all_loops.len().is_multiple_of(2) {
        return Err(format!(
            "weld: odd number of open boundary rings ({}) across {} parts; every open ring must have a matching partner",
            all_loops.len(),
            meshes.len()
        ));
    }

    // Build all cross-part candidate loop pairs ordered deterministically by centroid distance.
    let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
    for a in 0..all_loops.len() {
        for b in (a + 1)..all_loops.len() {
            let (pa, la) = all_loops[a];
            let (pb, lb) = all_loops[b];
            if pa == pb {
                continue;
            }
            let dist = (part_loops[pa][la].centroid - part_loops[pb][lb].centroid).len();
            candidates.push((dist, a, b));
        }
    }
    candidates.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| x.1.cmp(&y.1))
            .then_with(|| x.2.cmp(&y.2))
    });

    // Global vertex offset table.
    let mut vert_offsets = Vec::with_capacity(meshes.len());
    let mut total_verts = 0usize;
    for m in meshes {
        vert_offsets.push(total_verts);
        total_verts += m.verts.len();
    }
    let mut vert_dsu = Dsu::new(total_verts);
    let mut part_dsu = Dsu::new(meshes.len());
    let mut paired = vec![false; all_loops.len()];
    let mut welded_faces: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); meshes.len()];
    let mut pairs_made = 0usize;
    let target_pairs = all_loops.len() / 2;

    for (_, a, b) in candidates {
        if paired[a] || paired[b] {
            continue;
        }
        let (pa, la) = all_loops[a];
        let (pb, lb) = all_loops[b];
        let loop_a = &part_loops[pa][la];
        let loop_b = &part_loops[pb][lb];
        if loop_a.verts.len() != loop_b.verts.len() {
            return Err(format!(
                "weld: boundary ring vertex count mismatch between part[{pa}] ({} vertices) and part[{pb}] ({} vertices)",
                loop_a.verts.len(),
                loop_b.verts.len()
            ));
        }
        let segs = loop_a.verts.len();
        let mut best_opp = (f64::INFINITY, 0usize, [0.0f64; 3]);
        for shift in 0..segs {
            let mut max_gap = 0.0f64;
            let mut worst_pt = [0.0f64; 3];
            for i in 0..segs {
                let va = Vec3::from_array(meshes[pa].verts[loop_a.verts[i]]);
                let vb = Vec3::from_array(meshes[pb].verts[loop_b.verts[(shift + segs - i) % segs]]);
                let g = (va - vb).len();
                if g > max_gap {
                    max_gap = g;
                    worst_pt = va.to_array();
                }
            }
            if max_gap < best_opp.0 {
                best_opp = (max_gap, shift, worst_pt);
            }
        }
        if best_opp.0 > tol {
            // Check whether rings coincide with incompatible (same-direction) winding.
            let mut best_same = f64::INFINITY;
            for shift in 0..segs {
                let mut max_gap = 0.0f64;
                for i in 0..segs {
                    let va = Vec3::from_array(meshes[pa].verts[loop_a.verts[i]]);
                    let vb = Vec3::from_array(meshes[pb].verts[loop_b.verts[(shift + i) % segs]]);
                    max_gap = max_gap.max((va - vb).len());
                }
                if max_gap < best_same {
                    best_same = max_gap;
                }
            }
            if best_same <= tol {
                return Err(format!(
                    "weld: coincident boundary rings between part[{pa}] and part[{pb}] have incompatible face winding"
                ));
            }
            let wp = best_opp.2;
            return Err(format!(
                "weld: boundary ring position mismatch between part[{pa}] and part[{pb}] (max vertex gap {:.6} > tol {:.1e} at ({:.3}, {:.3}, {:.3}))",
                best_opp.0, tol, wp[0], wp[1], wp[2]
            ));
        }

        let shift = best_opp.1;
        for i in 0..segs {
            let ga = vert_offsets[pa] + loop_a.verts[i];
            let gb = vert_offsets[pb] + loop_b.verts[(shift + segs - i) % segs];
            vert_dsu.union(ga, gb);
        }
        for &fi in &loop_a.faces {
            welded_faces[pa].insert(fi);
        }
        for &fi in &loop_b.faces {
            welded_faces[pb].insert(fi);
        }
        part_dsu.union(pa, pb);
        paired[a] = true;
        paired[b] = true;
        pairs_made += 1;
    }

    if pairs_made != target_pairs {
        let unmatched = paired.iter().filter(|&&p| !p).count();
        return Err(format!(
            "weld: {unmatched} open boundary ring(s) could not be matched across parts"
        ));
    }

    let root0 = part_dsu.find(0);
    for pi in 1..meshes.len() {
        if part_dsu.find(pi) != root0 {
            return Err(
                "weld: welded parts form multiple disconnected shells (expected 1 connected solid)"
                    .into(),
            );
        }
    }

    // Build unified compacted vertex table preserving seam vertex exactness.
    let mut root_to_new: Vec<usize> = vec![usize::MAX; total_verts];
    let mut out = IrMesh::default();
    let mut mat_map_per_part: Vec<Vec<u16>> = Vec::with_capacity(meshes.len());
    let mut any_materials = meshes.iter().any(|m| !m.materials.is_empty());
    if any_materials {
        // Ensure untagged parts get the default material when mixed with textured/colored parts.
        for m in meshes {
            if m.materials.is_empty() {
                any_materials = true;
                break;
            }
        }
    }

    for m in meshes {
        let mut local_map = Vec::new();
        if m.materials.is_empty() {
            if any_materials {
                let idx = push_unique_material(&mut out.materials, IrMaterial::default());
                local_map.push(idx);
            } else {
                local_map.push(0);
            }
        } else {
            for mat in &m.materials {
                let idx = push_unique_material(&mut out.materials, mat.clone());
                local_map.push(idx);
            }
        }
        mat_map_per_part.push(local_map);
    }

    let mut vert_remap = vec![0usize; total_verts];
    for (pi, m) in meshes.iter().enumerate() {
        for (vi, &pos) in m.verts.iter().enumerate() {
            let g = vert_offsets[pi] + vi;
            let r = vert_dsu.find(g);
            let nid = if root_to_new[r] == usize::MAX {
                let id = out.verts.len();
                out.verts.push(pos);
                root_to_new[r] = id;
                id
            } else {
                root_to_new[r]
            };
            vert_remap[g] = nid;
        }
    }

    // Copy faces, stripping open-band ring tags from faces whose open ring was just closed.
    let mut op_id_counter = 1u32;
    for (pi, m) in meshes.iter().enumerate() {
        for (fi, f) in m.faces.iter().enumerate() {
            let mut nf = f.clone();
            nf.verts = f
                .verts
                .iter()
                .map(|&vi| vert_remap[vert_offsets[pi] + vi])
                .collect();
            nf.mat_id = mat_map_per_part[pi][f.mat_id as usize];
            nf.op_id = op_id_counter;
            if welded_faces[pi].contains(&fi) {
                nf.tags.retain(|t| t != "ring_start" && t != "ring_end");
                if nf.tags.is_empty() {
                    nf.tags.push("side".to_string());
                }
            }
            out.faces.push(nf);
        }
        op_id_counter = op_id_counter.saturating_add(1);
    }

    // Final watertight & manifold verification.
    let post_edges = build_edge_map(&out);
    let mut boundary = 0usize;
    let mut non_manifold = 0usize;
    let mut bad_winding = 0usize;
    for entries in post_edges.values() {
        match entries.len() {
            1 => boundary += 1,
            2 => {
                if entries[0].1 == entries[1].1 && entries[0].2 == entries[1].2 {
                    bad_winding += 1;
                }
            }
            _ => non_manifold += 1,
        }
    }
    if boundary > 0 || non_manifold > 0 || bad_winding > 0 {
        return Err(format!(
            "weld: result is not a watertight manifold (boundary={boundary}, non_manifold={non_manifold}, inconsistent_winding={bad_winding})"
        ));
    }

    out.validate()?;
    Ok(out)
}

fn push_unique_material(mats: &mut Vec<IrMaterial>, candidate: IrMaterial) -> u16 {
    if let Some(pos) = mats.iter().position(|existing| existing == &candidate) {
        pos as u16
    } else {
        let idx = mats.len() as u16;
        mats.push(candidate);
        idx
    }
}

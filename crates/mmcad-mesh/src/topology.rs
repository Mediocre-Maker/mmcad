//! Triangulation, deterministic half-edge manifold diagnostics, connected shell
//! decomposition, and convexity verification over `mmcad_ir::IrMesh`.

use crate::math::{canon_f64, Aabb, Vec3};
use mmcad_ir::{IrCustomAttr, IrFace, IrMesh};
use std::collections::{BTreeMap, VecDeque};

/// Fan-triangulate an [`IrMesh`] while preserving all per-corner attributes,
/// materials, tags, sockets, sharp edges, and metadata.
pub fn triangulate_ir_mesh(mesh: &IrMesh) -> IrMesh {
    let mut faces = Vec::with_capacity(mesh.triangle_count());
    let mut custom_attrs: Vec<IrCustomAttr> = mesh
        .custom_attrs
        .iter()
        .map(|a| IrCustomAttr {
            name: a.name.clone(),
            kind: a.kind,
            corners: Vec::with_capacity(mesh.triangle_count()),
        })
        .collect();

    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        if n < 3 {
            continue;
        }
        if n == 3 {
            faces.push(f.clone());
            for (ai, attr) in mesh.custom_attrs.iter().enumerate() {
                custom_attrs[ai].corners.push(attr.corners[fi].clone());
            }
            continue;
        }
        for i in 1..(n - 1) {
            let tri = [0usize, i, i + 1];
            let uvs = if f.uvs.len() == n {
                tri.iter().map(|&c| f.uvs[c]).collect()
            } else {
                Vec::new()
            };
            let uvs2 = if f.uvs2.len() == n {
                tri.iter().map(|&c| f.uvs2[c]).collect()
            } else {
                Vec::new()
            };
            let normals = if f.normals.len() == n {
                tri.iter().map(|&c| f.normals[c]).collect()
            } else {
                Vec::new()
            };
            let colors = if f.colors.len() == n {
                tri.iter().map(|&c| f.colors[c]).collect()
            } else {
                Vec::new()
            };
            faces.push(IrFace {
                verts: tri.iter().map(|&c| f.verts[c]).collect(),
                lineage: f.lineage,
                op_id: f.op_id,
                tags: f.tags.clone(),
                mat_id: f.mat_id,
                crease_encode: f.crease_encode,
                weighted_flag: f.weighted_flag,
                part_group: f.part_group,
                slot: f.slot.clone(),
                uvs,
                uvs2,
                normals,
                colors,
            });
            for (ai, attr) in mesh.custom_attrs.iter().enumerate() {
                custom_attrs[ai]
                    .corners
                    .push(tri.iter().map(|&c| attr.corners[fi][c]).collect());
            }
        }
    }

    IrMesh {
        verts: mesh.verts.clone(),
        faces,
        materials: mesh.materials.clone(),
        smooth_angle_deg: mesh.smooth_angle_deg,
        weighted_normals: mesh.weighted_normals,
        intents: mesh.intents.clone(),
        custom_attrs,
        pivot: mesh.pivot,
        node_extras: mesh.node_extras.clone(),
        sockets: mesh.sockets.clone(),
        sharp_edges: mesh.sharp_edges.clone(),
        allow_overlap: mesh.allow_overlap,
        inverted_shell: mesh.inverted_shell,
    }
}

/// Ordered undirected edge key `(min_v, max_v)`.
#[inline]
pub fn edge_key(u: usize, v: usize) -> (usize, usize) {
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}

/// Compute unnormalized face normal (twice triangle area vector for triangles; Newell sum for n-gons).
pub fn face_normal_raw(verts: &[[f64; 3]], f: &[usize]) -> Vec3 {
    if f.len() < 3 {
        return Vec3::ZERO;
    }
    if f.len() == 3 {
        let p0 = Vec3::from_array(verts[f[0]]);
        let p1 = Vec3::from_array(verts[f[1]]);
        let p2 = Vec3::from_array(verts[f[2]]);
        return (p1 - p0).cross(p2 - p0);
    }
    let mut n = Vec3::ZERO;
    for i in 0..f.len() {
        let a = Vec3::from_array(verts[f[i]]);
        let b = Vec3::from_array(verts[f[(i + 1) % f.len()]]);
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    n
}

/// Unit face normal, or `Vec3::ZERO` for degenerate faces.
pub fn face_unit_normal(verts: &[[f64; 3]], f: &[usize]) -> Vec3 {
    face_normal_raw(verts, f).normalized_or_zero()
}

/// Triangle area for `[a, b, c]`.
#[inline]
pub fn tri_area(p0: Vec3, p1: Vec3, p2: Vec3) -> f64 {
    0.5 * (p1 - p0).cross(p2 - p0).len()
}

/// Triangle compactness quality in `[0, 1]` (`1.0` for equilateral, `0.0` for degenerate).
#[inline]
pub fn tri_quality(p0: Vec3, p1: Vec3, p2: Vec3) -> f64 {
    const FOUR_SQRT3: f64 = 6.928_203_230_275_509;
    let area = tri_area(p0, p1, p2);
    let denom = p0.dist_sq(p1) + p1.dist_sq(p2) + p2.dist_sq(p0);
    if denom <= 1e-30 {
        0.0
    } else {
        (FOUR_SQRT3 * area / denom).clamp(0.0, 1.0)
    }
}

/// Deterministic topological and geometric manifold diagnostics for an [`IrMesh`].
#[derive(Debug, Clone, PartialEq)]
pub struct ManifoldDiagnostics {
    pub verts: usize,
    pub faces: usize,
    pub tris: usize,
    pub edges: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub non_manifold_verts: usize,
    pub degenerate_faces: usize,
    pub duplicate_faces: usize,
    pub inconsistent_winding_edges: usize,
    pub shells: usize,
    pub euler: i64,
    pub signed_volume: f64,
    pub surface_area: f64,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub watertight: bool,
    pub manifold: bool,
    pub consistent_winding: bool,
    pub outward_oriented: bool,
}

impl ManifoldDiagnostics {
    pub fn empty() -> Self {
        Self {
            verts: 0,
            faces: 0,
            tris: 0,
            edges: 0,
            boundary_edges: 0,
            non_manifold_edges: 0,
            non_manifold_verts: 0,
            degenerate_faces: 0,
            duplicate_faces: 0,
            inconsistent_winding_edges: 0,
            shells: 0,
            euler: 0,
            signed_volume: 0.0,
            surface_area: 0.0,
            bbox_min: [0.0; 3],
            bbox_max: [0.0; 3],
            watertight: false,
            manifold: false,
            consistent_winding: false,
            outward_oriented: false,
        }
    }
}

/// Compact DSU with deterministic min-root union.
pub struct Dsu {
    parent: Vec<usize>,
}

impl Dsu {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    pub fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let gp = self.parent[self.parent[x]];
            self.parent[x] = gp;
            x = gp;
        }
        x
    }

    pub fn union(&mut self, a: usize, b: usize) {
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

/// Analyze manifold, winding, volume, and shell properties of an [`IrMesh`].
pub fn analyze_manifold(mesh: &IrMesh) -> ManifoldDiagnostics {
    let nv = mesh.verts.len();
    let nf = mesh.faces.len();
    if nv == 0 || nf == 0 {
        return ManifoldDiagnostics::empty();
    }

    let mut bb = Aabb::empty();
    for v in &mesh.verts {
        let p = Vec3::from_array(*v);
        if p.is_finite() {
            bb.include(p);
        }
    }
    let origin = if bb.min.is_finite() {
        bb.min
    } else {
        Vec3::ZERO
    };
    let bbox_min = if bb.min.is_finite() {
        bb.min.to_array()
    } else {
        [0.0; 3]
    };
    let bbox_max = if bb.max.is_finite() {
        bb.max.to_array()
    } else {
        [0.0; 3]
    };
    let diag = if bb.min.is_finite() && bb.max.is_finite() {
        bb.diag().max(1e-9)
    } else {
        1.0
    };
    let area_eps = (1e-12 * diag * diag).clamp(1e-30, 1e-12);

    let mut tris = 0usize;
    let mut degenerate_faces = 0usize;
    let mut surface_area = 0.0f64;
    let mut face_signed_vols = vec![0.0f64; nf];
    let mut ref_vert = vec![false; nv];
    let mut dup_map: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
    let mut edge_inc: BTreeMap<(usize, usize), Vec<(usize, bool)>> = BTreeMap::new();
    let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); nv];

    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        if n < 3 {
            degenerate_faces += 1;
            continue;
        }
        let mut sorted = f.verts.clone();
        sorted.sort_unstable();
        *dup_map.entry(sorted).or_insert(0) += 1;

        let mut has_dup_v = false;
        for i in 0..n {
            for j in (i + 1)..n {
                if f.verts[i] == f.verts[j] {
                    has_dup_v = true;
                    break;
                }
            }
            if has_dup_v {
                break;
            }
        }
        let mut f_area = 0.0f64;
        let mut f_vol = 0.0f64;
        let p0 = Vec3::from_array(mesh.verts[f.verts[0]]) - origin;
        for i in 1..(n - 1) {
            tris += 1;
            let p1 = Vec3::from_array(mesh.verts[f.verts[i]]) - origin;
            let p2 = Vec3::from_array(mesh.verts[f.verts[i + 1]]) - origin;
            f_area += 0.5 * (p1 - p0).cross(p2 - p0).len();
            f_vol += p0.dot(p1.cross(p2)) / 6.0;
        }
        if has_dup_v || f_area <= area_eps || !f_area.is_finite() {
            degenerate_faces += 1;
        }
        surface_area += f_area;
        face_signed_vols[fi] = f_vol;

        for &vi in &f.verts {
            if vi < nv {
                ref_vert[vi] = true;
                if vert_faces[vi].last().copied() != Some(fi) {
                    vert_faces[vi].push(fi);
                }
            }
        }
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v && u < nv && v < nv {
                let (a, b, dir) = if u < v { (u, v, true) } else { (v, u, false) };
                edge_inc.entry((a, b)).or_default().push((fi, dir));
            }
        }
    }

    let duplicate_faces: usize = dup_map.values().map(|&c| c.saturating_sub(1)).sum();
    let edges = edge_inc.len();
    let mut boundary_edges = 0usize;
    let mut non_manifold_edges = 0usize;
    let mut inconsistent_winding_edges = 0usize;
    let mut dsu = Dsu::new(nf);

    for inc in edge_inc.values() {
        match inc.len() {
            1 => boundary_edges += 1,
            2 => {
                if inc[0].1 == inc[1].1 {
                    inconsistent_winding_edges += 1;
                }
                dsu.union(inc[0].0, inc[1].0);
            }
            _ => {
                non_manifold_edges += 1;
                let first = inc[0].0;
                for &(fi, _) in &inc[1..] {
                    dsu.union(first, fi);
                }
            }
        }
    }

    // Pinch-vertex (non-manifold vertex) check: incident faces around each vertex
    // must form a single edge-connected umbrella fan.
    let mut non_manifold_verts = 0usize;
    for (vi, inc_faces) in vert_faces.iter().enumerate() {
        if inc_faces.len() <= 1 {
            continue;
        }
        // Build local adjacency among inc_faces through edges incident to vi.
        let mut adj_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (li, &fi) in inc_faces.iter().enumerate() {
            let fv = &mesh.faces[fi].verts;
            let n = fv.len();
            for k in 0..n {
                if fv[k] == vi {
                    let prev = fv[(k + n - 1) % n];
                    let next = fv[(k + 1) % n];
                    if prev != vi {
                        adj_map.entry(prev).or_default().push(li);
                    }
                    if next != vi && next != prev {
                        adj_map.entry(next).or_default().push(li);
                    }
                }
            }
        }
        let mut local_adj: Vec<Vec<usize>> = vec![Vec::new(); inc_faces.len()];
        for group in adj_map.values() {
            if group.len() == 2 {
                let a = group[0];
                let b = group[1];
                local_adj[a].push(b);
                local_adj[b].push(a);
            } else if group.len() > 2 {
                for i in 1..group.len() {
                    let a = group[0];
                    let b = group[i];
                    local_adj[a].push(b);
                    local_adj[b].push(a);
                }
            }
        }
        let mut visited = vec![false; inc_faces.len()];
        let mut q = VecDeque::new();
        visited[0] = true;
        q.push_back(0usize);
        let mut seen = 1usize;
        while let Some(u) = q.pop_front() {
            for &nxt in &local_adj[u] {
                if !visited[nxt] {
                    visited[nxt] = true;
                    seen += 1;
                    q.push_back(nxt);
                }
            }
        }
        if seen != inc_faces.len() {
            non_manifold_verts += 1;
        }
    }

    let mut shell_vols: BTreeMap<usize, f64> = BTreeMap::new();
    let mut shell_boundary: BTreeMap<usize, usize> = BTreeMap::new();
    for (fi, &f_vol) in face_signed_vols.iter().enumerate().take(nf) {
        if mesh.faces[fi].verts.len() < 3 {
            continue;
        }
        let r = dsu.find(fi);
        *shell_vols.entry(r).or_insert(0.0) += f_vol;
        shell_boundary.entry(r).or_insert(0);
    }
    for inc in edge_inc.values() {
        if inc.len() == 1 {
            let r = dsu.find(inc[0].0);
            *shell_boundary.entry(r).or_insert(0) += 1;
        }
    }
    let shells = shell_vols.len();
    let signed_volume = canon_f64(shell_vols.values().copied().sum());
    let ref_verts = ref_vert.iter().filter(|&&b| b).count();
    let euler = ref_verts as i64 - edges as i64 + nf as i64;
    let manifold = non_manifold_edges == 0 && non_manifold_verts == 0;
    let consistent_winding = inconsistent_winding_edges == 0;
    let vol_eps = (1e-12 * diag.powi(3)).clamp(1e-30, 1e-15);
    let all_closed_shells_outward = shell_vols.iter().all(|(&r, &vol)| {
        let b = shell_boundary.get(&r).copied().unwrap_or(0);
        b > 0 || vol > vol_eps
    });
    let outward_oriented = consistent_winding
        && if boundary_edges == 0 && shells > 0 {
            all_closed_shells_outward && signed_volume > vol_eps
        } else {
            true
        };
    let watertight = manifold
        && boundary_edges == 0
        && consistent_winding
        && outward_oriented
        && shells > 0;

    ManifoldDiagnostics {
        verts: ref_verts,
        faces: nf,
        tris,
        edges,
        boundary_edges,
        non_manifold_edges,
        non_manifold_verts,
        degenerate_faces,
        duplicate_faces,
        inconsistent_winding_edges,
        shells,
        euler,
        signed_volume,
        surface_area: canon_f64(surface_area),
        bbox_min,
        bbox_max,
        watertight,
        manifold,
        consistent_winding,
        outward_oriented,
    }
}

/// Split an [`IrMesh`] into edge-connected shell components in deterministic order.
pub fn split_connected_shells(mesh: &IrMesh) -> Vec<IrMesh> {
    let nf = mesh.faces.len();
    if nf == 0 {
        return Vec::new();
    }
    let mut edge_faces: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                edge_faces.entry(edge_key(u, v)).or_default().push(fi);
            }
        }
    }
    let mut dsu = Dsu::new(nf);
    for inc in edge_faces.values() {
        for &fi in &inc[1..] {
            dsu.union(inc[0], fi);
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for fi in 0..nf {
        groups.entry(dsu.find(fi)).or_default().push(fi);
    }
    let mut out = Vec::with_capacity(groups.len());
    for face_ids in groups.into_values() {
        out.push(extract_submesh(mesh, &face_ids));
    }
    out
}

/// Extract a compacted submesh containing the given face indices (preserving materials & attributes).
pub fn extract_submesh(mesh: &IrMesh, face_ids: &[usize]) -> IrMesh {
    let mut vmap: Vec<usize> = vec![usize::MAX; mesh.verts.len()];
    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut faces: Vec<IrFace> = Vec::with_capacity(face_ids.len());
    for &fi in face_ids {
        let f = &mesh.faces[fi];
        let mut nf_verts = Vec::with_capacity(f.verts.len());
        for &vi in &f.verts {
            let mapped = if vmap[vi] == usize::MAX {
                let idx = verts.len();
                verts.push(mesh.verts[vi]);
                vmap[vi] = idx;
                idx
            } else {
                vmap[vi]
            };
            nf_verts.push(mapped);
        }
        let mut nf = f.clone();
        nf.verts = nf_verts;
        faces.push(nf);
    }
    IrMesh {
        verts,
        faces,
        materials: mesh.materials.clone(),
        smooth_angle_deg: mesh.smooth_angle_deg,
        weighted_normals: mesh.weighted_normals,
        intents: mesh.intents.clone(),
        custom_attrs: Vec::new(),
        pivot: mesh.pivot,
        node_extras: Vec::new(),
        sockets: Vec::new(),
        sharp_edges: Vec::new(),
        allow_overlap: mesh.allow_overlap,
        inverted_shell: mesh.inverted_shell,
    }
}

/// Compact unreferenced vertices in ascending index order, remapping face indices and `sharp_edges`.
pub fn compact_vertices(mesh: &mut IrMesh) {
    let nv = mesh.verts.len();
    let mut used = vec![false; nv];
    for f in &mesh.faces {
        for &vi in &f.verts {
            if vi < nv {
                used[vi] = true;
            }
        }
    }
    let mut remap = vec![usize::MAX; nv];
    let mut new_verts = Vec::with_capacity(nv);
    for (old, &is_used) in used.iter().enumerate() {
        if is_used {
            remap[old] = new_verts.len();
            new_verts.push([
                canon_f64(mesh.verts[old][0]),
                canon_f64(mesh.verts[old][1]),
                canon_f64(mesh.verts[old][2]),
            ]);
        }
    }
    for f in &mut mesh.faces {
        for vi in &mut f.verts {
            *vi = remap[*vi];
        }
    }
    let mut new_sharp = Vec::new();
    for &(a, b) in &mesh.sharp_edges {
        if a < nv && b < nv && remap[a] != usize::MAX && remap[b] != usize::MAX && remap[a] != remap[b] {
            let ek = edge_key(remap[a], remap[b]);
            new_sharp.push(ek);
        }
    }
    new_sharp.sort_unstable();
    new_sharp.dedup();
    mesh.verts = new_verts;
    mesh.sharp_edges = new_sharp;
}

/// Verification report proving a mesh is a watertight, outward-wound, strictly convex polyhedron.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvexityReport {
    pub manifold_diag: ManifoldDiagnostics,
    pub is_convex: bool,
    pub max_plane_violation: f64,
    pub tolerance: f64,
}

/// Verify convexity and manifoldness of a candidate collision hull.
pub fn check_convexity(mesh: &IrMesh, rel_tol: f64) -> ConvexityReport {
    let diag_m = analyze_manifold(mesh);
    let bb = Aabb {
        min: Vec3::from_array(diag_m.bbox_min),
        max: Vec3::from_array(diag_m.bbox_max),
    };
    let scale = bb.diag().max(1e-9);
    let tol = rel_tol.max(0.0) * scale;
    let min_vol = (1e-9 * scale.powi(3)).max(1e-30);
    let mut max_viol = 0.0f64;

    for f in &mesh.faces {
        if f.verts.len() < 3 {
            continue;
        }
        let n = face_unit_normal(&mesh.verts, &f.verts);
        if n.len_sq() < 0.5 {
            continue;
        }
        let p0 = Vec3::from_array(mesh.verts[f.verts[0]]);
        let d = -n.dot(p0);
        for v in &mesh.verts {
            let dist = n.dot(Vec3::from_array(*v)) + d;
            if dist > max_viol {
                max_viol = dist;
            }
        }
    }

    let is_convex = diag_m.faces >= 4
        && diag_m.shells == 1
        && diag_m.watertight
        && diag_m.manifold
        && diag_m.outward_oriented
        && diag_m.degenerate_faces == 0
        && diag_m.signed_volume > min_vol
        && max_viol <= tol;

    ConvexityReport {
        manifold_diag: diag_m,
        is_convex,
        max_plane_violation: canon_f64(max_viol),
        tolerance: canon_f64(tol),
    }
}

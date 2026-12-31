//! Clean-room topology-preserving Garland-Heckbert (1997) QEM edge-collapse
//! decimation with deterministic lexicographic tie-breaking, UV-chart-aware seam
//! interpolation, material/boundary/sharp-edge preservation, and foldover guards.

use crate::bvh::symmetric_surface_error;
use crate::math::{canon_f32, canon_f64, det_cos_deg, mesh_content_hash, Aabb, SymMat4, Vec3};
use crate::smooth::{auto_smooth_mesh, AutoSmoothConfig};
use crate::topology::{
    analyze_manifold, compact_vertices, edge_key, face_unit_normal, tri_area, tri_quality,
    triangulate_ir_mesh, ManifoldDiagnostics,
};
use mmcad_ir::{IrFace, IrMesh, IrScene, MeshPass, ScenePass};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, BTreeMap, BTreeSet};

const UV_CHART_EPS_SQ: f64 = 1e-8;
const BOUNDARY_PENALTY: f64 = 100.0;
const SEAM_PENALTY: f64 = 50.0;
const CREASE_PENALTY: f64 = 25.0;

/// Configuration for [`decimate_mesh`] and [`DecimatePass`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecimateConfig {
    /// Explicit target triangle count (takes precedence over `ratio` if set).
    pub target_tris: Option<usize>,
    /// Target fraction of source triangles in `(0.0, 1.0]`. Defaults to `0.5` when `target_tris` is `None`.
    pub ratio: Option<f64>,
    /// Optional maximum allowable quadric error distance (`sqrt(cost)`).
    pub max_error: Option<f64>,
    /// Crease angle threshold (degrees) identifying sharp edges to preserve.
    pub crease_angle_deg: f64,
    /// Preserve open boundary loops via perpendicular penalty planes and vertex pinning.
    pub preserve_boundary: bool,
    /// Preserve UV seams and interpolate UVs strictly within matching UV charts.
    pub preserve_uv_seams: bool,
    /// Preserve material ID and slot boundaries.
    pub preserve_material_seams: bool,
    /// Preserve explicit `IrMesh::sharp_edges` and crease-angle edges.
    pub preserve_sharp_edges: bool,
    /// Reject any edge collapse rotating an adjacent triangle normal beyond this angle (degrees).
    pub max_normal_flip_deg: f64,
    /// Minimum triangle compactness quality `[0..1]` required after a collapse.
    pub min_triangle_quality: f64,
    /// Recompute shading normals via `auto_smooth` when input carried normals or `smooth_angle_deg`.
    pub recompute_normals: bool,
}

impl Default for DecimateConfig {
    fn default() -> Self {
        Self {
            target_tris: None,
            ratio: Some(0.5),
            max_error: None,
            crease_angle_deg: 30.0,
            preserve_boundary: true,
            preserve_uv_seams: true,
            preserve_material_seams: true,
            preserve_sharp_edges: true,
            max_normal_flip_deg: 60.0,
            min_triangle_quality: 1e-4,
            recompute_normals: true,
        }
    }
}

/// Structured result and quality diagnostics returned by [`decimate_mesh`].
#[derive(Debug, Clone)]
pub struct DecimateReport {
    pub mesh: IrMesh,
    pub input_verts: usize,
    pub input_tris: usize,
    pub output_verts: usize,
    pub output_tris: usize,
    pub target_tris: usize,
    pub achieved_ratio: f64,
    pub collapsed_edges: usize,
    pub max_quadric_error: f64,
    pub max_surface_error: f64,
    pub rms_surface_error: f64,
    pub before: ManifoldDiagnostics,
    pub after: ManifoldDiagnostics,
    pub content_hash: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum VertClass {
    Interior,
    Feature,
    Corner,
}

const FLAG_BOUNDARY: u8 = 1;
const FLAG_UV_SEAM: u8 = 2;
const FLAG_MAT_SEAM: u8 = 4;
const FLAG_SHARP: u8 = 8;

#[derive(Debug, Clone)]
struct WorkTri {
    verts: [usize; 3],
    alive: bool,
    mat_id: u16,
    slot: Option<String>,
    lineage: u64,
    op_id: u32,
    tags: Vec<String>,
    crease_encode: u16,
    weighted_flag: u8,
    part_group: u16,
    uvs: Option<[[f32; 2]; 3]>,
    uvs2: Option<[[f32; 2]; 3]>,
    colors: Option<[[f32; 4]; 3]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CollapseCandidate {
    cost_bits: u64,
    lo: usize,
    hi: usize,
    ver_lo: u32,
    ver_hi: u32,
    target_pos: [u64; 3],
    t_bits: u64,
}

impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.cost_bits
            .cmp(&other.cost_bits)
            .then_with(|| self.lo.cmp(&other.lo))
            .then_with(|| self.hi.cmp(&other.hi))
            .then_with(|| self.ver_lo.cmp(&other.ver_lo))
            .then_with(|| self.ver_hi.cmp(&other.ver_hi))
    }
}

impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn f64_order_bits(v: f64) -> u64 {
    let c = canon_f64(v.max(0.0));
    if c.is_finite() {
        c.to_bits()
    } else {
        f64::MAX.to_bits()
    }
}

fn uv_dist_sq(a: [f32; 2], b: [f32; 2]) -> f64 {
    let du = a[0] as f64 - b[0] as f64;
    let dv = a[1] as f64 - b[1] as f64;
    du * du + dv * dv
}

fn tri_uv_at(tri: &WorkTri, vi: usize) -> Option<[f32; 2]> {
    let uvs = tri.uvs.as_ref()?;
    tri.verts.iter().position(|&x| x == vi).map(|c| uvs[c])
}

#[allow(clippy::too_many_arguments)]
fn edge_constraint_flags(
    tris: &[WorkTri],
    f_list: &[usize],
    u: usize,
    v: usize,
    sharp_set: &BTreeSet<(usize, usize)>,
    cos_crease: f64,
    pos: &[Vec3],
    cfg: &DecimateConfig,
) -> u8 {
    let mut flags = 0u8;
    if cfg.preserve_sharp_edges && sharp_set.contains(&edge_key(u, v)) {
        flags |= FLAG_SHARP;
    }
    if f_list.len() == 1 {
        if cfg.preserve_boundary {
            flags |= FLAG_BOUNDARY;
        }
        return flags;
    }
    if f_list.len() >= 2 {
        let t0 = &tris[f_list[0]];
        let t1 = &tris[f_list[1]];
        if f_list.len() > 2 && cfg.preserve_boundary {
            flags |= FLAG_BOUNDARY;
        }
        if cfg.preserve_material_seams && (t0.mat_id != t1.mat_id || t0.slot != t1.slot) {
            flags |= FLAG_MAT_SEAM;
        }
        if cfg.preserve_uv_seams {
            match (
                tri_uv_at(t0, u),
                tri_uv_at(t1, u),
                tri_uv_at(t0, v),
                tri_uv_at(t1, v),
            ) {
                (None, None, None, None) => {}
                (Some(a0), Some(a1), Some(b0), Some(b1)) => {
                    if uv_dist_sq(a0, a1) > UV_CHART_EPS_SQ || uv_dist_sq(b0, b1) > UV_CHART_EPS_SQ
                    {
                        flags |= FLAG_UV_SEAM;
                    }
                }
                _ => flags |= FLAG_UV_SEAM,
            }
        }
        if cfg.preserve_sharp_edges && cfg.crease_angle_deg < 180.0 {
            let n0 = (pos[t0.verts[1]] - pos[t0.verts[0]])
                .cross(pos[t0.verts[2]] - pos[t0.verts[0]])
                .normalized_or_zero();
            let n1 = (pos[t1.verts[1]] - pos[t1.verts[0]])
                .cross(pos[t1.verts[2]] - pos[t1.verts[0]])
                .normalized_or_zero();
            if n0.len_sq() > 0.5 && n1.len_sq() > 0.5 {
                let d = n0.dot(n1);
                let is_crease = if cfg.crease_angle_deg <= 0.0 {
                    d < 1.0 - 1e-12
                } else {
                    d < cos_crease - 1e-12
                };
                if is_crease {
                    flags |= FLAG_SHARP;
                }
            }
        }
    }
    flags
}

fn validate_config(cfg: &DecimateConfig) -> Result<(), String> {
    if let Some(r) = cfg.ratio {
        if !r.is_finite() || r <= 0.0 || r > 1.0 {
            return Err(format!(
                "mmcad-mesh decimate: ratio must be in (0.0, 1.0] (got {r})"
            ));
        }
    }
    if let Some(err) = cfg.max_error {
        if !err.is_finite() || err < 0.0 {
            return Err(format!(
                "mmcad-mesh decimate: max_error must be finite and >= 0 (got {err})"
            ));
        }
    }
    if !cfg.crease_angle_deg.is_finite() || !(0.0..=180.0).contains(&cfg.crease_angle_deg) {
        return Err(format!(
            "mmcad-mesh decimate: crease_angle_deg must be in 0..=180 (got {})",
            cfg.crease_angle_deg
        ));
    }
    if !cfg.max_normal_flip_deg.is_finite() || !(0.0..=180.0).contains(&cfg.max_normal_flip_deg) {
        return Err(format!(
            "mmcad-mesh decimate: max_normal_flip_deg must be in 0..=180 (got {})",
            cfg.max_normal_flip_deg
        ));
    }
    Ok(())
}

/// Decimate an [`IrMesh`] using topology-preserving Garland-Heckbert QEM edge collapses.
pub fn decimate_mesh(mesh: &IrMesh, cfg: &DecimateConfig) -> Result<DecimateReport, String> {
    mesh.validate()?;
    validate_config(cfg)?;

    let had_normals = mesh.faces.iter().any(|f| !f.normals.is_empty());
    let source = triangulate_ir_mesh(mesh);
    let before = analyze_manifold(&source);
    let input_verts = source.verts.len();
    let input_tris = source.faces.len();

    let target_tris = if let Some(t) = cfg.target_tris {
        t.min(input_tris)
    } else {
        let ratio = cfg.ratio.unwrap_or(0.5);
        ((input_tris as f64) * ratio).round().max(1.0) as usize
    }
    .min(input_tris);

    if input_tris == 0 || target_tris >= input_tris {
        let (max_surface_error, rms_surface_error) = (0.0, 0.0);
        let content_hash = mesh_content_hash(&source);
        return Ok(DecimateReport {
            output_verts: source.verts.len(),
            output_tris: input_tris,
            mesh: source,
            input_verts,
            input_tris,
            target_tris,
            achieved_ratio: if input_tris > 0 { 1.0 } else { 0.0 },
            collapsed_edges: 0,
            max_quadric_error: 0.0,
            max_surface_error,
            rms_surface_error,
            after: before.clone(),
            before,
            content_hash,
        });
    }

    let nv = source.verts.len();
    let mut pos: Vec<Vec3> = source.verts.iter().map(|&v| Vec3::from_array(v)).collect();
    let bb = Aabb::from_points(&pos).unwrap_or_else(Aabb::empty);
    let diag = bb.diag().max(1e-9);
    let mut alive_v = vec![true; nv];
    let mut ver = vec![0u32; nv];
    let mut quadrics = vec![SymMat4::ZERO; nv];

    let mut tris: Vec<WorkTri> = Vec::with_capacity(input_tris);
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut total_area = 0.0f64;

    for (ti, f) in source.faces.iter().enumerate() {
        let [a, b, c] = [f.verts[0], f.verts[1], f.verts[2]];
        let area = tri_area(pos[a], pos[b], pos[c]);
        total_area += area;
        let uvs = if f.uvs.len() == 3 {
            Some([f.uvs[0], f.uvs[1], f.uvs[2]])
        } else {
            None
        };
        let uvs2 = if f.uvs2.len() == 3 {
            Some([f.uvs2[0], f.uvs2[1], f.uvs2[2]])
        } else {
            None
        };
        let colors = if f.colors.len() == 3 {
            Some([f.colors[0], f.colors[1], f.colors[2]])
        } else {
            None
        };
        tris.push(WorkTri {
            verts: [a, b, c],
            alive: true,
            mat_id: f.mat_id,
            slot: f.slot.clone(),
            lineage: f.lineage,
            op_id: f.op_id,
            tags: f.tags.clone(),
            crease_encode: f.crease_encode,
            weighted_flag: f.weighted_flag,
            part_group: f.part_group,
            uvs,
            uvs2,
            colors,
        });
        for v in [a, b, c] {
            vert_tris[v].push(ti);
        }
    }

    let mean_area = (total_area / input_tris.max(1) as f64).max(1e-18);
    let mut edge_tris: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (ti, t) in tris.iter().enumerate() {
        let [a, b, c] = t.verts;
        let n = (pos[b] - pos[a]).cross(pos[c] - pos[a]).normalized_or_zero();
        if n.len_sq() > 0.5 {
            let area = tri_area(pos[a], pos[b], pos[c]);
            let weight = (area / mean_area).clamp(1e-4, 1e4);
            let q = SymMat4::from_point_normal(pos[a], n, weight);
            for v in [a, b, c] {
                quadrics[v] = quadrics[v].add_mat(q);
            }
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            edge_tris.entry(edge_key(u, v)).or_default().push(ti);
        }
    }

    let sharp_set: BTreeSet<(usize, usize)> = source
        .sharp_edges
        .iter()
        .map(|&(a, b)| edge_key(a, b))
        .collect();
    let cos_crease = det_cos_deg(cfg.crease_angle_deg);
    let cos_flip = det_cos_deg(cfg.max_normal_flip_deg);

    // Record constrained edges and add perpendicular penalty planes.
    let mut constrained_edges: BTreeMap<(usize, usize), u8> = BTreeMap::new();
    let mut vert_const_edges: Vec<Vec<(usize, u8)>> = vec![Vec::new(); nv];
    let mut vert_is_boundary = vec![false; nv];

    for (&(u, v), flist) in &edge_tris {
        // Track topological boundary / non-manifold vertices independently of preserve_boundary
        // so pinch and minimum-triangle guards always prevent non-manifold bowties.
        if flist.len() != 2 {
            vert_is_boundary[u] = true;
            vert_is_boundary[v] = true;
        }
        let flags = edge_constraint_flags(&tris, flist, u, v, &sharp_set, cos_crease, &pos, cfg);
        if flags != 0 {
            constrained_edges.insert((u, v), flags);
            vert_const_edges[u].push((v, flags));
            vert_const_edges[v].push((u, flags));
            let edge_vec = (pos[v] - pos[u]).normalized_or_zero();
            if edge_vec.len_sq() > 0.5 {
                let penalty = if (flags & FLAG_BOUNDARY) != 0 {
                    BOUNDARY_PENALTY
                } else if (flags & (FLAG_UV_SEAM | FLAG_MAT_SEAM)) != 0 {
                    SEAM_PENALTY
                } else {
                    CREASE_PENALTY
                };
                for &ti in flist {
                    let tv = tris[ti].verts;
                    let fnrm = (pos[tv[1]] - pos[tv[0]])
                        .cross(pos[tv[2]] - pos[tv[0]])
                        .normalized_or_zero();
                    let perp = edge_vec.cross(fnrm).normalized_or_zero();
                    if perp.len_sq() > 0.5 {
                        let pq = SymMat4::from_point_normal(pos[u], perp, penalty);
                        quadrics[u] = quadrics[u].add_mat(pq);
                        quadrics[v] = quadrics[v].add_mat(pq);
                    }
                }
            }
        }
    }

    // Classify vertices into Interior, Feature, or Corner based on constrained incident edges.
    let classify_vert = |vi: usize,
                         v_edges: &[Vec<(usize, u8)>],
                         positions: &[Vec3]|
     -> VertClass {
        let edges = &v_edges[vi];
        if edges.is_empty() {
            return VertClass::Interior;
        }
        if edges.len() != 2 {
            return VertClass::Corner;
        }
        let (n0, f0) = edges[0];
        let (n1, f1) = edges[1];
        // Mixed seam classes or sharp direction bend pin the corner vertex.
        if f0 != f1 {
            return VertClass::Corner;
        }
        let d0 = (positions[n0] - positions[vi]).normalized_or_zero();
        let d1 = (positions[n1] - positions[vi]).normalized_or_zero();
        if d0.dot(d1) > det_cos_deg(160.0) {
            return VertClass::Corner;
        }
        VertClass::Feature
    };

    let mut vert_class: Vec<VertClass> = (0..nv)
        .map(|vi| classify_vert(vi, &vert_const_edges, &pos))
        .collect();

    // Helper: compute optimal placement & cost for undirected edge (lo, hi) with lo < hi.
    let eval_candidate = |u: usize,
                          v: usize,
                          pos: &[Vec3],
                          quadrics: &[SymMat4],
                          ver: &[u32],
                          vert_class: &[VertClass],
                          const_edges: &BTreeMap<(usize, usize), u8>|
     -> Option<CollapseCandidate> {
        let (lo, hi) = edge_key(u, v);
        if lo == hi {
            return None;
        }
        let cu = vert_class[lo];
        let cv = vert_class[hi];
        let is_const_edge = const_edges.contains_key(&(lo, hi));
        let qsum = quadrics[lo].add_mat(quadrics[hi]);
        let edge_len = pos[lo].dist(pos[hi]).max(1e-9);
        let max_disp = (edge_len * 2.5).max(diag * 1e-4);
        let mid = (pos[lo] + pos[hi]) * 0.5;

        let (best_p, t_val, cost) = match (cu, cv) {
            (VertClass::Interior, VertClass::Interior) => {
                if let Some(opt) = qsum.solve_optimal(1e-9) {
                    if opt.dist(mid) <= max_disp {
                        let c_opt = qsum.evaluate(opt);
                        let (seg_p, seg_t, seg_c) = qsum.minimize_on_segment(pos[lo], pos[hi]);
                        if c_opt <= seg_c + 1e-18 {
                            let d = pos[hi] - pos[lo];
                            let dl = d.len_sq();
                            let t = if dl > 1e-18 {
                                ((opt - pos[lo]).dot(d) / dl).clamp(0.0, 1.0)
                            } else {
                                0.5
                            };
                            (opt, t, c_opt)
                        } else {
                            (seg_p, seg_t, seg_c)
                        }
                    } else {
                        qsum.minimize_on_segment(pos[lo], pos[hi])
                    }
                } else {
                    qsum.minimize_on_segment(pos[lo], pos[hi])
                }
            }
            (VertClass::Feature | VertClass::Corner, VertClass::Interior) => {
                (pos[lo], 0.0, qsum.evaluate(pos[lo]))
            }
            (VertClass::Interior, VertClass::Feature | VertClass::Corner) => {
                (pos[hi], 1.0, qsum.evaluate(pos[hi]))
            }
            (VertClass::Feature, VertClass::Feature) => {
                if !is_const_edge {
                    return None;
                }
                qsum.minimize_on_segment(pos[lo], pos[hi])
            }
            (VertClass::Corner, VertClass::Feature) => {
                if !is_const_edge {
                    return None;
                }
                (pos[lo], 0.0, qsum.evaluate(pos[lo]))
            }
            (VertClass::Feature, VertClass::Corner) => {
                if !is_const_edge {
                    return None;
                }
                (pos[hi], 1.0, qsum.evaluate(pos[hi]))
            }
            (VertClass::Corner, VertClass::Corner) => {
                return None;
            }
        };

        if !best_p.is_finite() || !cost.is_finite() {
            return None;
        }
        Some(CollapseCandidate {
            cost_bits: f64_order_bits(cost),
            lo,
            hi,
            ver_lo: ver[lo],
            ver_hi: ver[hi],
            target_pos: [
                canon_f64(best_p.x).to_bits(),
                canon_f64(best_p.y).to_bits(),
                canon_f64(best_p.z).to_bits(),
            ],
            t_bits: canon_f64(t_val).to_bits(),
        })
    };

    let mut heap: BinaryHeap<Reverse<CollapseCandidate>> = BinaryHeap::with_capacity(edge_tris.len());
    for &(u, v) in edge_tris.keys() {
        if let Some(cand) = eval_candidate(
            u,
            v,
            &pos,
            &quadrics,
            &ver,
            &vert_class,
            &constrained_edges,
        ) {
            heap.push(Reverse(cand));
        }
    }

    let mut alive_tris = input_tris;
    let mut collapsed_edges = 0usize;
    let mut max_quadric_cost = 0.0f64;

    let mut f_uv: Vec<usize> = Vec::with_capacity(4);
    let mut nbrs_lo: BTreeSet<usize> = BTreeSet::new();
    let mut nbrs_hi: BTreeSet<usize> = BTreeSet::new();

    while alive_tris > target_tris {
        let Some(Reverse(cand)) = heap.pop() else {
            break;
        };
        let lo = cand.lo;
        let hi = cand.hi;
        if !alive_v[lo] || !alive_v[hi] || ver[lo] != cand.ver_lo || ver[hi] != cand.ver_hi {
            continue;
        }
        let cost = f64::from_bits(cand.cost_bits);
        if let Some(max_err) = cfg.max_error {
            if cost.sqrt() > max_err {
                break;
            }
        }
        let p_new = Vec3::new(
            f64::from_bits(cand.target_pos[0]),
            f64::from_bits(cand.target_pos[1]),
            f64::from_bits(cand.target_pos[2]),
        );
        let t_val = f64::from_bits(cand.t_bits);

        // Collect active incident triangles containing both lo and hi, plus 1-ring neighbors.
        f_uv.clear();
        nbrs_lo.clear();
        nbrs_hi.clear();
        for &ti in &vert_tris[lo] {
            let t = &tris[ti];
            if !t.alive {
                continue;
            }
            let has_hi = t.verts[0] == hi || t.verts[1] == hi || t.verts[2] == hi;
            if has_hi {
                f_uv.push(ti);
            }
            for &v in &t.verts {
                if v != lo && v != hi {
                    nbrs_lo.insert(v);
                }
            }
        }
        for &ti in &vert_tris[hi] {
            let t = &tris[ti];
            if !t.alive {
                continue;
            }
            for &v in &t.verts {
                if v != lo && v != hi {
                    nbrs_hi.insert(v);
                }
            }
        }
        // Only clean manifold edges (1 boundary triangle or 2 interior triangles).
        if f_uv.is_empty() || f_uv.len() > 2 {
            continue;
        }
        // Boundary-to-boundary interior pinch guard.
        if vert_is_boundary[lo] && vert_is_boundary[hi] && f_uv.len() != 1 {
            continue;
        }
        // Strict link condition: |N(lo) ∩ N(hi)| == |F_uv|.
        let common: Vec<usize> = nbrs_lo.intersection(&nbrs_hi).copied().collect();
        if common.len() != f_uv.len() {
            continue;
        }
        // Closed tetrahedron pillow guard: if |F_uv| == 2 with opposite vertices c0, c1,
        // reject if both (lo, c0, c1) and (hi, c0, c1) already exist.
        if common.len() == 2 {
            let (c0, c1) = (common[0], common[1]);
            let mut has_lo_opp = false;
            let mut has_hi_opp = false;
            for &ti in &vert_tris[lo] {
                let t = &tris[ti];
                if t.alive && t.verts.contains(&c0) && t.verts.contains(&c1) {
                    has_lo_opp = true;
                    break;
                }
            }
            if has_lo_opp {
                for &ti in &vert_tris[hi] {
                    let t = &tris[ti];
                    if t.alive && t.verts.contains(&c0) && t.verts.contains(&c1) {
                        has_hi_opp = true;
                        break;
                    }
                }
            }
            if has_lo_opp && has_hi_opp {
                continue;
            }
        }
        // Never collapse away all remaining triangles on an open mesh or shrink a closed shell below a tetrahedron.
        if alive_tris <= f_uv.len() {
            continue;
        }
        if alive_tris.saturating_sub(f_uv.len()) < 4 && !vert_is_boundary[lo] && !vert_is_boundary[hi]
        {
            continue;
        }

        // Local single-umbrella guard: verify surviving faces around the merged vertex `lo`
        // still form at most one edge-connected fan (preventing non-manifold bowtie vertices).
        let mut fan_others: Vec<[usize; 2]> = Vec::new();
        let mut seen_fan_ti: BTreeSet<usize> = BTreeSet::new();
        for &src_v in &[lo, hi] {
            for &ti in &vert_tris[src_v] {
                let t = &tris[ti];
                if !t.alive || f_uv.contains(&ti) || !seen_fan_ti.insert(ti) {
                    continue;
                }
                let mut others = [usize::MAX; 2];
                let mut oi = 0usize;
                for &v in &t.verts {
                    if v != lo && v != hi && oi < 2 {
                        others[oi] = v;
                        oi += 1;
                    }
                }
                if oi == 2 {
                    fan_others.push(others);
                }
            }
        }
        if fan_others.len() > 1 {
            let mut by_vert: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (fi, &[a, b]) in fan_others.iter().enumerate() {
                by_vert.entry(a).or_default().push(fi);
                by_vert.entry(b).or_default().push(fi);
            }
            let mut vis = vec![false; fan_others.len()];
            let mut stack = vec![0usize];
            vis[0] = true;
            let mut count = 1usize;
            while let Some(cur) = stack.pop() {
                for &nb_v in &fan_others[cur] {
                    if let Some(group) = by_vert.get(&nb_v) {
                        for &nf in group {
                            if !vis[nf] {
                                vis[nf] = true;
                                count += 1;
                                stack.push(nf);
                            }
                        }
                    }
                }
            }
            if count != fan_others.len() {
                continue;
            }
        }

        // Reject if collapsing would flip/fold or create a degenerate sliver triangle.
        let min_tri_area = (1e-15 * diag * diag).clamp(1e-30, 1e-15);
        let mut geom_ok = true;
        for &src_v in &[lo, hi] {
            for &ti in &vert_tris[src_v] {
                let t = &tris[ti];
                if !t.alive || f_uv.contains(&ti) {
                    continue;
                }
                let [a, b, c] = t.verts;
                let op0 = pos[a];
                let op1 = pos[b];
                let op2 = pos[c];
                let old_n = (op1 - op0).cross(op2 - op0).normalized_or_zero();
                let np0 = if a == lo || a == hi { p_new } else { op0 };
                let np1 = if b == lo || b == hi { p_new } else { op1 };
                let np2 = if c == lo || c == hi { p_new } else { op2 };
                let new_area = tri_area(np0, np1, np2);
                if new_area <= min_tri_area || !new_area.is_finite() {
                    geom_ok = false;
                    break;
                }
                let new_n = (np1 - np0).cross(np2 - np0).normalized_or_zero();
                if old_n.len_sq() > 0.5 && new_n.dot(old_n) < cos_flip {
                    geom_ok = false;
                    break;
                }
                if tri_quality(np0, np1, np2) < cfg.min_triangle_quality {
                    geom_ok = false;
                    break;
                }
            }
            if !geom_ok {
                break;
            }
        }
        if !geom_ok {
            continue;
        }

        // Capture UV / UV2 / Color interpolation pairs per collapsed triangle chart.
        let mut uv_charts: Vec<([f32; 2], [f32; 2], [f32; 2])> = Vec::with_capacity(f_uv.len());
        let mut uv2_charts: Vec<([f32; 2], [f32; 2], [f32; 2])> = Vec::with_capacity(f_uv.len());
        let mut col_charts: Vec<([f32; 4], [f32; 4], [f32; 4])> = Vec::with_capacity(f_uv.len());
        let tf = t_val as f32;
        for &ti in &f_uv {
            let t = &tris[ti];
            let clo = t.verts.iter().position(|&x| x == lo);
            let chi = t.verts.iter().position(|&x| x == hi);
            if let (Some(clo), Some(chi)) = (clo, chi) {
                if let Some(ref uvs) = t.uvs {
                    let interp = [
                        canon_f32(uvs[clo][0] + (uvs[chi][0] - uvs[clo][0]) * tf),
                        canon_f32(uvs[clo][1] + (uvs[chi][1] - uvs[clo][1]) * tf),
                    ];
                    uv_charts.push((uvs[clo], uvs[chi], interp));
                }
                if let Some(ref uvs2) = t.uvs2 {
                    let interp = [
                        canon_f32(uvs2[clo][0] + (uvs2[chi][0] - uvs2[clo][0]) * tf),
                        canon_f32(uvs2[clo][1] + (uvs2[chi][1] - uvs2[clo][1]) * tf),
                    ];
                    uv2_charts.push((uvs2[clo], uvs2[chi], interp));
                }
                if let Some(ref cols) = t.colors {
                    let interp = [
                        canon_f32(cols[clo][0] + (cols[chi][0] - cols[clo][0]) * tf),
                        canon_f32(cols[clo][1] + (cols[chi][1] - cols[clo][1]) * tf),
                        canon_f32(cols[clo][2] + (cols[chi][2] - cols[clo][2]) * tf),
                        canon_f32(cols[clo][3] + (cols[chi][3] - cols[clo][3]) * tf),
                    ];
                    col_charts.push((cols[clo], cols[chi], interp));
                }
            }
        }

        // Commit collapse: deactivate collapsed triangles in F_uv.
        for &ti in &f_uv {
            tris[ti].alive = false;
            alive_tris -= 1;
        }
        if cost > max_quadric_cost {
            max_quadric_cost = cost;
        }

        // Update surviving triangles incident to lo or hi.
        let mut surviving_lo: Vec<usize> = Vec::new();
        for &ti in &vert_tris[lo] {
            let t = &mut tris[ti];
            if !t.alive {
                continue;
            }
            if let Some(c) = t.verts.iter().position(|&x| x == lo) {
                if let Some(ref mut uvs) = t.uvs {
                    if let Some(&(_, _, interp)) = uv_charts
                        .iter()
                        .find(|(ulo, _, _)| uv_dist_sq(uvs[c], *ulo) <= UV_CHART_EPS_SQ)
                    {
                        uvs[c] = interp;
                    }
                }
                if let Some(ref mut uvs2) = t.uvs2 {
                    if let Some(&(_, _, interp)) = uv2_charts
                        .iter()
                        .find(|(ulo, _, _)| uv_dist_sq(uvs2[c], *ulo) <= UV_CHART_EPS_SQ)
                    {
                        uvs2[c] = interp;
                    }
                }
                if let Some(ref mut cols) = t.colors {
                    if let Some(&(_, _, interp)) = col_charts.iter().find(|(clo, _, _)| {
                        (cols[c][0] - clo[0]).abs() <= 1e-4
                            && (cols[c][1] - clo[1]).abs() <= 1e-4
                            && (cols[c][2] - clo[2]).abs() <= 1e-4
                    }) {
                        cols[c] = interp;
                    }
                }
            }
            surviving_lo.push(ti);
        }

        let hi_tris = std::mem::take(&mut vert_tris[hi]);
        for ti in hi_tris {
            let t = &mut tris[ti];
            if !t.alive {
                continue;
            }
            if let Some(c) = t.verts.iter().position(|&x| x == hi) {
                t.verts[c] = lo;
                if let Some(ref mut uvs) = t.uvs {
                    if let Some(&(_, _, interp)) = uv_charts
                        .iter()
                        .find(|(_, uhi, _)| uv_dist_sq(uvs[c], *uhi) <= UV_CHART_EPS_SQ)
                    {
                        uvs[c] = interp;
                    }
                }
                if let Some(ref mut uvs2) = t.uvs2 {
                    if let Some(&(_, _, interp)) = uv2_charts
                        .iter()
                        .find(|(_, uhi, _)| uv_dist_sq(uvs2[c], *uhi) <= UV_CHART_EPS_SQ)
                    {
                        uvs2[c] = interp;
                    }
                }
                if let Some(ref mut cols) = t.colors {
                    if let Some(&(_, _, interp)) = col_charts.iter().find(|(_, chi, _)| {
                        (cols[c][0] - chi[0]).abs() <= 1e-4
                            && (cols[c][1] - chi[1]).abs() <= 1e-4
                            && (cols[c][2] - chi[2]).abs() <= 1e-4
                    }) {
                        cols[c] = interp;
                    }
                }
                surviving_lo.push(ti);
            }
        }
        surviving_lo.sort_unstable();
        surviving_lo.dedup();
        vert_tris[lo] = surviving_lo;

        // Clean dead entries from opposite neighbors' triangle lists (keep lists bounded).
        for &cn in &common {
            vert_tris[cn].retain(|&ti| tris[ti].alive);
        }

        // Update vertex state for lo and deactivate hi.
        pos[lo] = p_new;
        quadrics[lo] = quadrics[lo].add_mat(quadrics[hi]);
        alive_v[hi] = false;
        ver[lo] = ver[lo].wrapping_add(1);
        vert_is_boundary[lo] = vert_is_boundary[lo] || vert_is_boundary[hi];

        // Remap constrained edges from hi -> lo and remove collapsed (lo, hi).
        constrained_edges.remove(&(lo, hi));
        let old_hi_edges = std::mem::take(&mut vert_const_edges[hi]);
        for (nbr, flags) in old_hi_edges {
            if nbr == lo || !alive_v[nbr] {
                continue;
            }
            constrained_edges.remove(&edge_key(hi, nbr));
            let new_ek = edge_key(lo, nbr);
            let entry = constrained_edges.entry(new_ek).or_insert(0);
            *entry |= flags;
            let merged = *entry;
            if let Some(e) = vert_const_edges[lo].iter_mut().find(|(n, _)| *n == nbr) {
                e.1 = merged;
            } else {
                vert_const_edges[lo].push((nbr, merged));
            }
            for (n, fl) in &mut vert_const_edges[nbr] {
                if *n == hi {
                    *n = lo;
                    *fl = merged;
                } else if *n == lo {
                    *fl = merged;
                }
            }
            vert_const_edges[nbr].sort_unstable_by_key(|&(n, _)| n);
            vert_const_edges[nbr].dedup_by(|a, b| {
                if a.0 == b.0 {
                    b.1 |= a.1;
                    true
                } else {
                    false
                }
            });
        }
        vert_const_edges[lo].retain(|&(n, _)| n != hi && alive_v[n]);
        vert_const_edges[lo].sort_unstable_by_key(|&(n, _)| n);
        vert_const_edges[lo].dedup_by(|a, b| {
            if a.0 == b.0 {
                b.1 |= a.1;
                true
            } else {
                false
            }
        });

        vert_class[lo] = classify_vert(lo, &vert_const_edges, &pos);
        for &nbr in nbrs_lo.union(&nbrs_hi) {
            if alive_v[nbr] && nbr != lo && nbr != hi {
                let nc = classify_vert(nbr, &vert_const_edges, &pos);
                if nc != vert_class[nbr] {
                    vert_class[nbr] = nc;
                    ver[nbr] = ver[nbr].wrapping_add(1);
                }
            }
        }

        // Push updated candidate collapses for all active 1-ring edges around lo.
        let mut ring: BTreeSet<usize> = BTreeSet::new();
        for &ti in &vert_tris[lo] {
            for &v in &tris[ti].verts {
                if v != lo && alive_v[v] {
                    ring.insert(v);
                }
            }
        }
        for nbr in ring {
            if let Some(c) = eval_candidate(
                lo,
                nbr,
                &pos,
                &quadrics,
                &ver,
                &vert_class,
                &constrained_edges,
            ) {
                heap.push(Reverse(c));
            }
        }

        collapsed_edges += 1;
    }

    // Reconstruct compacted IrMesh.
    let mut out_faces = Vec::with_capacity(alive_tris);
    for t in tris {
        if !t.alive {
            continue;
        }
        out_faces.push(IrFace {
            verts: t.verts.to_vec(),
            lineage: t.lineage,
            op_id: t.op_id,
            tags: t.tags,
            mat_id: t.mat_id,
            crease_encode: t.crease_encode,
            weighted_flag: t.weighted_flag,
            part_group: t.part_group,
            slot: t.slot,
            uvs: t.uvs.map_or_else(Vec::new, |u| u.to_vec()),
            uvs2: t.uvs2.map_or_else(Vec::new, |u| u.to_vec()),
            normals: Vec::new(),
            colors: t.colors.map_or_else(Vec::new, |c| c.to_vec()),
        });
    }

    let preserved_sharp: Vec<(usize, usize)> = constrained_edges
        .iter()
        .filter(|(&(_, _), &fl)| (fl & FLAG_SHARP) != 0)
        .map(|(&(a, b), _)| (a, b))
        .collect();

    let mut out_mesh = IrMesh {
        verts: pos.iter().map(|p| p.to_array()).collect(),
        faces: out_faces,
        materials: source.materials.clone(),
        smooth_angle_deg: source.smooth_angle_deg,
        weighted_normals: source.weighted_normals,
        intents: source.intents.clone(),
        custom_attrs: Vec::new(),
        pivot: source.pivot,
        node_extras: source.node_extras.clone(),
        sockets: source.sockets.clone(),
        sharp_edges: preserved_sharp,
        allow_overlap: source.allow_overlap,
        inverted_shell: source.inverted_shell,
    };
    compact_vertices(&mut out_mesh);

    if cfg.recompute_normals && (had_normals || source.smooth_angle_deg.is_some()) {
        let smooth_cfg = AutoSmoothConfig {
            crease_angle_deg: source.smooth_angle_deg.unwrap_or(cfg.crease_angle_deg),
            split_uv_seams: cfg.preserve_uv_seams,
            split_material_seams: cfg.preserve_material_seams,
            respect_sharp_edges: cfg.preserve_sharp_edges,
            split_verts: false,
        };
        if let Ok(sr) = auto_smooth_mesh(&out_mesh, &smooth_cfg) {
            out_mesh = sr.mesh;
        }
    }

    let after = analyze_manifold(&out_mesh);
    let (max_surface_error, rms_surface_error) = symmetric_surface_error(&source, &out_mesh);
    let output_tris = after.tris;
    let achieved_ratio = if input_tris > 0 {
        output_tris as f64 / input_tris as f64
    } else {
        0.0
    };
    let content_hash = mesh_content_hash(&out_mesh);

    // Reference face_unit_normal suppression if unused
    let _ = face_unit_normal;

    Ok(DecimateReport {
        output_verts: out_mesh.verts.len(),
        output_tris,
        mesh: out_mesh,
        input_verts,
        input_tris,
        target_tris,
        achieved_ratio: canon_f64(achieved_ratio),
        collapsed_edges,
        max_quadric_error: canon_f64(max_quadric_cost.sqrt()),
        max_surface_error: canon_f64(max_surface_error),
        rms_surface_error: canon_f64(rms_surface_error),
        before,
        after,
        content_hash,
    })
}

/// Decimate every unique mesh in an [`IrScene`].
pub fn decimate_scene(
    scene: &IrScene,
    cfg: &DecimateConfig,
) -> Result<(IrScene, Vec<DecimateReport>), String> {
    scene.validate()?;
    let mut out = scene.clone();
    let mut reports = Vec::with_capacity(out.meshes.len());
    for m in &mut out.meshes {
        let rep = decimate_mesh(m, cfg)?;
        *m = rep.mesh.clone();
        reports.push(rep);
    }
    Ok((out, reports))
}

/// Composable `mmcad-ir` pass performing topology-preserving QEM decimation.
#[derive(Debug, Clone, Default)]
pub struct DecimatePass {
    pub config: DecimateConfig,
}

impl MeshPass for DecimatePass {
    fn pass_name(&self) -> &'static str {
        "mmcad-mesh::decimate"
    }

    fn apply_mesh(&self, mesh: &IrMesh) -> Result<IrMesh, String> {
        decimate_mesh(mesh, &self.config).map(|r| r.mesh)
    }
}

impl ScenePass for DecimatePass {
    fn pass_name(&self) -> &'static str {
        "mmcad-mesh::scene_decimate"
    }

    fn apply_scene(&self, scene: &IrScene) -> Result<IrScene, String> {
        decimate_scene(scene, &self.config).map(|(s, _)| s)
    }
}

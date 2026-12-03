//! Pure-Rust, zero-dependency 3D-printing Design-for-Manufacturing (DFM) verification gate.
//!
//! Runs fast pre-slicer printability checks on any `PolyMesh`:
//! 1. Watertight & manifold health (closed shells, 0 non-manifold edges, outward winding, finite verts, positive volume)
//! 2. Physical bounding box in millimeters + optional printer build-volume (`WxDxH` mm) check
//! 3. BVH-accelerated minimum wall / feature thickness estimate along inward face normals
//! 4. Overhang risk summary against a configurable angle from vertical (excluding bed-contact faces)
//! 5. Multi-shell overlap & floating-part detection above the build plane

use crate::export::LengthUnit;
use crate::invariants::{dsu_find, dsu_union, MeshInvariants};
use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

/// Configuration for the 3D-printing DFM gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrintCheckConfig {
    pub unit: LengthUnit,
    pub min_wall_mm: f64,
    pub max_overhang_deg: f64,
    pub bed_mm: Option<[f64; 3]>,
}

impl Default for PrintCheckConfig {
    fn default() -> Self {
        Self {
            unit: LengthUnit::Mm,
            min_wall_mm: 0.8,
            max_overhang_deg: 45.0,
            bed_mm: None,
        }
    }
}

/// Parse a printer build volume specification of the form `"WxDxH"` in millimeters.
pub fn parse_bed_mm(spec: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = spec.trim().split(['x', 'X']).collect();
    if parts.len() != 3 {
        return Err(format!("invalid --bed '{spec}' (expected WxDxH in mm, e.g. 256x256x256)"));
    }
    let mut dims = [0.0f64; 3];
    for (i, p) in parts.iter().enumerate() {
        let v: f64 = p
            .trim()
            .parse()
            .map_err(|_| format!("invalid --bed dimension '{}' in '{spec}'", p.trim()))?;
        if !v.is_finite() || v <= 0.0 {
            return Err(format!("--bed dimensions must be finite and positive (got '{spec}')"));
        }
        dims[i] = v;
    }
    Ok(dims)
}

/// A single blocking error or advisory warning emitted by the DFM gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DfmIssue {
    pub severity: String,
    pub code: String,
    pub message: String,
}

/// Structured 3D-printing DFM verification report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrintCheckReport {
    pub pass: bool,
    pub unit: LengthUnit,
    pub watertight: bool,
    pub manifold: bool,
    pub consistent_winding: bool,
    pub finite_verts: bool,
    pub positive_volume: bool,
    pub non_manifold_edges: usize,
    pub boundary_edges: usize,
    pub nan_verts: usize,
    pub components: usize,
    pub solid_shells: usize,
    pub bbox_min_mm: [f64; 3],
    pub bbox_max_mm: [f64; 3],
    pub size_mm: [f64; 3],
    pub volume_mm3: f64,
    pub surface_area_mm2: f64,
    pub bed_mm: Option<[f64; 3]>,
    pub bed_fit: Option<bool>,
    pub min_wall_threshold_mm: f64,
    pub min_wall_mm: Option<f64>,
    pub min_wall_location_mm: Option<[f64; 3]>,
    pub min_wall_ok: bool,
    pub thin_wall_samples: usize,
    pub wall_samples: usize,
    pub max_overhang_threshold_deg: f64,
    pub max_overhang_deg: f64,
    pub overhang_area_mm2: f64,
    pub overhang_area_pct: f64,
    pub overhang_faces: usize,
    pub overhang_warning: bool,
    pub overlapping_shells: bool,
    pub floating_shells: usize,
    pub max_floating_gap_mm: f64,
    pub elapsed_ms: f64,
    pub errors: Vec<DfmIssue>,
    pub warnings: Vec<DfmIssue>,
}

impl PrintCheckReport {
    /// Format a compact, human-readable English summary of all DFM gate checks.
    pub fn summary_text(&self) -> String {
        let verdict = if self.pass { "PASS" } else { "FAIL" };
        let mut lines = Vec::new();
        lines.push(format!(
            "DFM [{verdict} | {:.2}ms] unit={} size=[{:.2}, {:.2}, {:.2}]mm vol={:.2}mm^3",
            self.elapsed_ms,
            self.unit,
            self.size_mm[0],
            self.size_mm[1],
            self.size_mm[2],
            self.volume_mm3,
        ));
        lines.push(format!(
            "  manifold: WT={} NM={} B={} CW={} finite={} pos_vol={}",
            self.watertight,
            self.non_manifold_edges,
            self.boundary_edges,
            self.consistent_winding,
            self.finite_verts,
            self.positive_volume,
        ));
        if let Some(bed) = self.bed_mm {
            let fit_str = if self.bed_fit.unwrap_or(false) { "FIT" } else { "EXCEEDS" };
            lines.push(format!(
                "  bed: {fit_str} ({:.2}x{:.2}x{:.2}mm vs limit {:.2}x{:.2}x{:.2}mm)",
                self.size_mm[0], self.size_mm[1], self.size_mm[2], bed[0], bed[1], bed[2]
            ));
        }
        match self.min_wall_mm {
            Some(w) => lines.push(format!(
                "  wall: min={w:.3}mm (threshold {:.3}mm, {} thin/{} samples) -> {}",
                self.min_wall_threshold_mm,
                self.thin_wall_samples,
                self.wall_samples,
                if self.min_wall_ok { "OK" } else { "THIN" }
            )),
            None => lines.push(format!(
                "  wall: no opposing surface hits (threshold {:.3}mm, {} samples)",
                self.min_wall_threshold_mm, self.wall_samples
            )),
        }
        lines.push(format!(
            "  overhang: max={:.1}deg (threshold {:.1}deg) area={:.2}mm^2 ({:.1}%, {} faces) -> {}",
            self.max_overhang_deg,
            self.max_overhang_threshold_deg,
            self.overhang_area_mm2,
            self.overhang_area_pct,
            self.overhang_faces,
            if self.overhang_warning { "WARN" } else { "OK" }
        ));
        lines.push(format!(
            "  shells: total={} solid={} overlapping={} floating={} (max_gap={:.2}mm)",
            self.components,
            self.solid_shells,
            self.overlapping_shells,
            self.floating_shells,
            self.max_floating_gap_mm,
        ));
        for err in &self.errors {
            lines.push(format!("  ERR [{}]: {}", err.code, err.message));
        }
        for warn in &self.warnings {
            lines.push(format!("  WARN [{}]: {}", warn.code, warn.message));
        }
        lines.join("\n")
    }
}

struct DfmTri {
    v: [Vec3; 3],
    verts: [usize; 3],
    normal: Vec3,
    area: f64,
    aabb: Aabb,
    centroid: Vec3,
    face_idx: usize,
}

struct DfmBvhNode {
    aabb: Aabb,
    left: u32,
    right: u32,
    count: u32,
}

struct DfmBvh {
    nodes: Vec<DfmBvhNode>,
    indices: Vec<u32>,
}

impl DfmBvh {
    fn build(tris: &[DfmTri]) -> Self {
        if tris.is_empty() {
            return Self {
                nodes: Vec::new(),
                indices: Vec::new(),
            };
        }
        let mut indices: Vec<u32> = (0..tris.len() as u32).collect();
        let mut nodes = Vec::with_capacity(tris.len() * 2);
        Self::build_rec(tris, &mut indices, &mut nodes, 0, tris.len());
        Self { nodes, indices }
    }

    fn build_rec(
        tris: &[DfmTri],
        indices: &mut [u32],
        nodes: &mut Vec<DfmBvhNode>,
        start: usize,
        end: usize,
    ) -> u32 {
        let mut aabb = Aabb::empty();
        let mut cmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut cmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &idx in &indices[start..end] {
            let t = &tris[idx as usize];
            aabb.min = aabb.min.min(t.aabb.min);
            aabb.max = aabb.max.max(t.aabb.max);
            cmin = cmin.min(t.centroid);
            cmax = cmax.max(t.centroid);
        }
        let count = end - start;
        let node_idx = nodes.len() as u32;
        nodes.push(DfmBvhNode {
            aabb,
            left: start as u32,
            right: 0,
            count: count as u32,
        });
        if count <= 4 {
            return node_idx;
        }
        let ext = cmax - cmin;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let split = match axis {
            0 => 0.5 * (cmin.x + cmax.x),
            1 => 0.5 * (cmin.y + cmax.y),
            _ => 0.5 * (cmin.z + cmax.z),
        };
        let mut mid = start;
        for i in start..end {
            let c = tris[indices[i] as usize].centroid;
            let cv = match axis {
                0 => c.x,
                1 => c.y,
                _ => c.z,
            };
            if cv < split {
                indices.swap(i, mid);
                mid += 1;
            }
        }
        if mid == start || mid == end {
            mid = start + count / 2;
        }
        let left = Self::build_rec(tris, indices, nodes, start, mid);
        let right = Self::build_rec(tris, indices, nodes, mid, end);
        nodes[node_idx as usize].left = left;
        nodes[node_idx as usize].right = right;
        nodes[node_idx as usize].count = 0;
        node_idx
    }
}

#[inline]
fn ray_aabb_tmin(orig: Vec3, dir: Vec3, bb: &Aabb, pad: f64, min_t: f64, max_t: f64) -> Option<f64> {
    let mut tmin = min_t;
    let mut tmax = max_t;
    let o = [orig.x, orig.y, orig.z];
    let d = [dir.x, dir.y, dir.z];
    let bmin = [bb.min.x - pad, bb.min.y - pad, bb.min.z - pad];
    let bmax = [bb.max.x + pad, bb.max.y + pad, bb.max.z + pad];

    for k in 0..3 {
        if d[k].abs() <= 1e-15 {
            if o[k] < bmin[k] || o[k] > bmax[k] {
                return None;
            }
        } else {
            let inv = 1.0 / d[k];
            let mut t0 = (bmin[k] - o[k]) * inv;
            let mut t1 = (bmax[k] - o[k]) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    Some(tmin)
}

#[inline]
fn ray_tri_hit(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3, min_t: f64, max_t: f64) -> Option<f64> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = orig - v0;
    let u = f * s.dot(h);
    if !(-1e-7..=1.0 + 1e-7).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -1e-7 || u + v > 1.0 + 1e-7 {
        return None;
    }
    let t = f * e2.dot(q);
    if t >= min_t && t <= max_t {
        Some(t)
    } else {
        None
    }
}

fn push_bary_samples(tri: &DfmTri, total_tris: usize, min_wall_model: f64, out: &mut Vec<Vec3>) {
    out.clear();
    out.push(tri.centroid);
    let e0 = (tri.v[1] - tri.v[0]).len();
    let e1 = (tri.v[2] - tri.v[1]).len();
    let e2 = (tri.v[0] - tri.v[2]).len();
    let max_edge = e0.max(e1).max(e2);

    if total_tris <= 4_000 && max_edge > 2.0 * min_wall_model {
        for &(a, b, c) in &[(0.7, 0.15, 0.15), (0.15, 0.7, 0.15), (0.15, 0.15, 0.7)] {
            out.push(tri.v[0] * a + tri.v[1] * b + tri.v[2] * c);
        }
    }
    if total_tris <= 256 && max_edge > 6.0 * min_wall_model {
        for i in 0..=3 {
            for j in 0..=(3 - i) {
                let k = 3 - i - j;
                if i == 1 && j == 1 && k == 1 {
                    continue; // Already sampled exact centroid
                }
                let u = (i as f64 + 0.5) / 4.5;
                let v = (j as f64 + 0.5) / 4.5;
                let w = (k as f64 + 0.5) / 4.5;
                out.push(tri.v[0] * u + tri.v[1] * v + tri.v[2] * w);
            }
        }
    }
}

struct ShellSummary {
    solid_shells: usize,
    floating_shells: usize,
    max_floating_gap_mm: f64,
}

fn summarize_component_shells(mesh: &PolyMesh, mesh_scale: f64, to_mm: f64) -> ShellSummary {
    let n_faces = mesh.faces.len();
    if n_faces == 0 {
        return ShellSummary {
            solid_shells: 0,
            floating_shells: 0,
            max_floating_gap_mm: 0.0,
        };
    }

    let mut edges: Vec<(u32, u32, u32)> = Vec::with_capacity(n_faces * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        let fi32 = fi as u32;
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                let (a, b) = if u < v { (u as u32, v as u32) } else { (v as u32, u as u32) };
                edges.push((a, b, fi32));
            }
        }
    }
    edges.sort_unstable_by_key(|&(a, b, _)| ((a as u64) << 32) | (b as u64));

    let mut parent: Vec<u32> = (0..n_faces as u32).collect();
    let mut i = 0;
    let m = edges.len();
    while i < m {
        let (u, v, f0) = edges[i];
        let mut j = i + 1;
        while j < m && edges[j].0 == u && edges[j].1 == v {
            dsu_union(&mut parent, f0, edges[j].2);
            j += 1;
        }
        i = j;
    }

    let mut root_to_cid = vec![u32::MAX; n_faces];
    let mut comp_min_z: Vec<f64> = Vec::new();
    let mut comp_vol6: Vec<f64> = Vec::new();
    for fi in 0..n_faces {
        let r = dsu_find(&mut parent, fi as u32) as usize;
        let cid = if root_to_cid[r] == u32::MAX {
            let id = comp_min_z.len();
            root_to_cid[r] = id as u32;
            comp_min_z.push(f64::INFINITY);
            comp_vol6.push(0.0);
            id
        } else {
            root_to_cid[r] as usize
        };
        for &vi in &mesh.faces[fi].verts {
            comp_min_z[cid] = comp_min_z[cid].min(mesh.verts[vi].z);
        }
        for [a, b, c] in mesh.triangulate_face(fi) {
            comp_vol6[cid] += mesh.verts[a].dot(mesh.verts[b].cross(mesh.verts[c]));
        }
    }

    let mut solid_shells = 0usize;
    let mut solid_min_z = f64::INFINITY;
    for (k, &v6) in comp_vol6.iter().enumerate() {
        if v6 > 0.0 && comp_min_z[k].is_finite() {
            solid_shells += 1;
            solid_min_z = solid_min_z.min(comp_min_z[k]);
        }
    }

    let mut floating_shells = 0usize;
    let mut max_floating_gap_mm = 0.0f64;
    if solid_shells > 1 && solid_min_z.is_finite() {
        let float_tol_model = (0.1 / to_mm).max(1e-6 * mesh_scale);
        for (k, &v6) in comp_vol6.iter().enumerate() {
            if v6 > 0.0 && comp_min_z[k].is_finite() && comp_min_z[k] > solid_min_z + float_tol_model {
                floating_shells += 1;
                max_floating_gap_mm = max_floating_gap_mm.max((comp_min_z[k] - solid_min_z) * to_mm);
            }
        }
    }

    ShellSummary {
        solid_shells,
        floating_shells,
        max_floating_gap_mm,
    }
}

/// Inspect a `PolyMesh` against 3D-printing manufacturability rules in pure Rust.
pub fn check_printability(mesh: &PolyMesh, config: &PrintCheckConfig) -> PrintCheckReport {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = std::time::Instant::now();

    let mut errors: Vec<DfmIssue> = Vec::new();
    let mut warnings: Vec<DfmIssue> = Vec::new();

    let inv = MeshInvariants::compute(mesh);
    let finite_verts = inv.nan_verts == 0;
    let manifold = inv.non_manifold_edges == 0;
    let consistent_winding = inv.consistent_winding && inv.signed_volume > 0.0;
    let positive_volume = !inv.has_negligible_volume() && inv.signed_volume > 0.0;
    let watertight = inv.watertight && consistent_winding && positive_volume;

    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        errors.push(DfmIssue {
            severity: "error".into(),
            code: "empty_mesh".into(),
            message: "mesh contains no geometry".into(),
        });
    } else if !finite_verts {
        errors.push(DfmIssue {
            severity: "error".into(),
            code: "non_finite_vertex".into(),
            message: format!("mesh contains {} non-finite (NaN/Inf) vertices", inv.nan_verts),
        });
    } else {
        if inv.boundary_edges > 0 {
            errors.push(DfmIssue {
                severity: "error".into(),
                code: "open_boundary".into(),
                message: format!("mesh is not watertight ({} open boundary edges)", inv.boundary_edges),
            });
        }
        if !manifold {
            errors.push(DfmIssue {
                severity: "error".into(),
                code: "non_manifold".into(),
                message: format!("mesh has {} non-manifold edges", inv.non_manifold_edges),
            });
        }
        if !consistent_winding {
            errors.push(DfmIssue {
                severity: "error".into(),
                code: "invalid_winding".into(),
                message: "mesh has inconsistent or inverted face winding".into(),
            });
        }
        if !positive_volume {
            errors.push(DfmIssue {
                severity: "error".into(),
                code: "non_positive_volume".into(),
                message: format!("mesh has zero, negative, or negligible volume ({:.4e})", inv.signed_volume),
            });
        }
    }

    let to_mm = config.unit.to_mm();
    if mesh.faces.is_empty() || !finite_verts {
        #[cfg(not(target_arch = "wasm32"))]
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        #[cfg(target_arch = "wasm32")]
        let elapsed_ms = 0.0;
        return PrintCheckReport {
            pass: false,
            unit: config.unit,
            watertight,
            manifold,
            consistent_winding,
            finite_verts,
            positive_volume,
            non_manifold_edges: inv.non_manifold_edges,
            boundary_edges: inv.boundary_edges,
            nan_verts: inv.nan_verts,
            components: inv.components,
            solid_shells: 0,
            bbox_min_mm: [0.0; 3],
            bbox_max_mm: [0.0; 3],
            size_mm: [0.0; 3],
            volume_mm3: 0.0,
            surface_area_mm2: 0.0,
            bed_mm: config.bed_mm,
            bed_fit: config.bed_mm.map(|_| false),
            min_wall_threshold_mm: config.min_wall_mm,
            min_wall_mm: None,
            min_wall_location_mm: None,
            min_wall_ok: false,
            thin_wall_samples: 0,
            wall_samples: 0,
            max_overhang_threshold_deg: config.max_overhang_deg,
            max_overhang_deg: 0.0,
            overhang_area_mm2: 0.0,
            overhang_area_pct: 0.0,
            overhang_faces: 0,
            overhang_warning: false,
            overlapping_shells: false,
            floating_shells: 0,
            max_floating_gap_mm: 0.0,
            elapsed_ms,
            errors,
            warnings,
        };
    }

    let bbox_min_mm = [
        inv.bbox_min[0] * to_mm,
        inv.bbox_min[1] * to_mm,
        inv.bbox_min[2] * to_mm,
    ];
    let bbox_max_mm = [
        inv.bbox_max[0] * to_mm,
        inv.bbox_max[1] * to_mm,
        inv.bbox_max[2] * to_mm,
    ];
    let size_mm = [
        inv.size[0] * to_mm,
        inv.size[1] * to_mm,
        inv.size[2] * to_mm,
    ];
    let volume_mm3 = inv.volume * to_mm.powi(3);
    let surface_area_mm2 = inv.surface_area * to_mm.powi(2);

    let bed_fit = config.bed_mm.map(|bed| {
        let fits = size_mm[0] <= bed[0] + 1e-6
            && size_mm[1] <= bed[1] + 1e-6
            && size_mm[2] <= bed[2] + 1e-6;
        if !fits {
            errors.push(DfmIssue {
                severity: "error".into(),
                code: "exceeds_bed".into(),
                message: format!(
                    "model size [{:.2}, {:.2}, {:.2}]mm exceeds build volume [{:.2}, {:.2}, {:.2}]mm",
                    size_mm[0], size_mm[1], size_mm[2], bed[0], bed[1], bed[2]
                ),
            });
        }
        fits
    });

    // Build triangles, vertex-to-face adjacency, and BVH for wall thickness + overhangs.
    let mesh_scale = inv.size[0].max(inv.size[1]).max(inv.size[2]).max(1e-9);
    let min_area_model = 1e-10 * mesh_scale * mesh_scale;
    let mut tris: Vec<DfmTri> = Vec::with_capacity(mesh.faces.len() * 2);
    let mut vert_faces: Vec<SmallVec<[u32; 6]>> = vec![SmallVec::new(); mesh.verts.len()];

    for (fi, f) in mesh.faces.iter().enumerate() {
        let fi32 = fi as u32;
        for &vi in &f.verts {
            if vi < vert_faces.len() && !vert_faces[vi].contains(&fi32) {
                vert_faces[vi].push(fi32);
            }
        }
        for [a, b, c] in mesh.triangulate_face(fi) {
            let va = mesh.verts[a];
            let vb = mesh.verts[b];
            let vc = mesh.verts[c];
            let cross = (vb - va).cross(vc - va);
            let clen = cross.len();
            let area = 0.5 * clen;
            if area < min_area_model || clen <= 1e-15 {
                continue;
            }
            tris.push(DfmTri {
                v: [va, vb, vc],
                verts: [a, b, c],
                normal: cross / clen,
                area,
                aabb: Aabb {
                    min: va.min(vb).min(vc),
                    max: va.max(vb).max(vc),
                },
                centroid: (va + vb + vc) / 3.0,
                face_idx: fi,
            });
        }
    }

    // Check 3: Minimum wall / feature thickness estimate along inward face normals.
    let bvh = DfmBvh::build(&tris);
    let min_wall_model = (config.min_wall_mm / to_mm).max(1e-9);
    let eps = (1e-5 * mesh_scale).min(1e-4 * min_wall_model).max(1e-12);
    let stride = if tris.len() > 20_000 {
        tris.len() / 20_000 + 1
    } else {
        1
    };

    let mut min_wall_mm: Option<f64> = None;
    let mut min_wall_location_mm: Option<[f64; 3]> = None;
    let mut thin_wall_samples = 0usize;
    let mut wall_samples = 0usize;
    let mut samples = Vec::with_capacity(16);
    let mut stack: SmallVec<[u32; 64]> = SmallVec::new();

    for (ti, src) in tris.iter().enumerate().step_by(stride) {
        let ray_dir = -src.normal;
        push_bary_samples(src, tris.len(), min_wall_model, &mut samples);
        for &p in &samples {
            let orig = p + ray_dir * eps;
            let mut best_t = f64::INFINITY;
            let min_t = -eps * 1.01;
            if !bvh.nodes.is_empty() {
                stack.clear();
                if ray_aabb_tmin(orig, ray_dir, &bvh.nodes[0].aabb, 1e-6 * mesh_scale, min_t, best_t).is_some() {
                    stack.push(0);
                }
                while let Some(ni) = stack.pop() {
                    let node = &bvh.nodes[ni as usize];
                    if node.count > 0 {
                        let s = node.left as usize;
                        let e = s + node.count as usize;
                        for &cand_idx in &bvh.indices[s..e] {
                            let hit = &tris[cand_idx as usize];
                            if hit.face_idx == src.face_idx {
                                continue;
                            }
                            let cos_opp = hit.normal.dot(ray_dir);
                            if cos_opp <= 0.25 {
                                continue;
                            }
                            let shares_vertex = hit.verts.iter().any(|&v| {
                                v < vert_faces.len() && vert_faces[v].contains(&(src.face_idx as u32))
                            });
                            if shares_vertex && cos_opp <= 0.98 {
                                continue;
                            }
                            if ray_aabb_tmin(orig, ray_dir, &hit.aabb, 1e-6 * mesh_scale, min_t, best_t).is_none() {
                                continue;
                            }
                            if let Some(t_raw) = ray_tri_hit(orig, ray_dir, hit.v[0], hit.v[1], hit.v[2], min_t, best_t) {
                                if t_raw < best_t {
                                    best_t = t_raw;
                                }
                            }
                        }
                    } else {
                        let l = node.left;
                        let r = node.right;
                        let tl = ray_aabb_tmin(orig, ray_dir, &bvh.nodes[l as usize].aabb, 1e-6 * mesh_scale, min_t, best_t);
                        let tr = ray_aabb_tmin(orig, ray_dir, &bvh.nodes[r as usize].aabb, 1e-6 * mesh_scale, min_t, best_t);
                        match (tl, tr) {
                            (Some(dl), Some(dr)) => {
                                if dl <= dr {
                                    stack.push(r);
                                    stack.push(l);
                                } else {
                                    stack.push(l);
                                    stack.push(r);
                                }
                            }
                            (Some(_), None) => stack.push(l),
                            (None, Some(_)) => stack.push(r),
                            (None, None) => {}
                        }
                    }
                }
            }
            if best_t.is_finite() {
                wall_samples += 1;
                let dist_mm = (best_t + eps).max(0.0) * to_mm;
                if dist_mm + 1e-4 < config.min_wall_mm {
                    thin_wall_samples += 1;
                }
                if min_wall_mm.map_or(true, |cur| dist_mm < cur) {
                    min_wall_mm = Some(dist_mm);
                    min_wall_location_mm = Some([p.x * to_mm, p.y * to_mm, p.z * to_mm]);
                }
            }
        }
        let _ = ti;
    }

    let min_wall_ok = min_wall_mm.map_or(true, |w| w + 1e-4 >= config.min_wall_mm);
    if !min_wall_ok {
        let w = min_wall_mm.unwrap_or(0.0);
        let loc = min_wall_location_mm.unwrap_or([0.0, 0.0, 0.0]);
        errors.push(DfmIssue {
            severity: "error".into(),
            code: "thin_wall".into(),
            message: format!(
                "minimum wall thickness {w:.3}mm is below {:.3}mm threshold near [{:.2}, {:.2}, {:.2}]mm ({thin_wall_samples} thin samples)",
                config.min_wall_mm, loc[0], loc[1], loc[2]
            ),
        });
    }

    // Check 4: Overhang angle summary (advisory warning, excluding bed-contact faces).
    let global_min_z = inv.bbox_min[2];
    let bed_tol_model = (0.05 / to_mm).max(1e-6 * mesh_scale);
    let mut total_area = 0.0f64;
    let mut overhang_area = 0.0f64;
    let mut max_overhang_deg = 0.0f64;
    let mut overhang_face_flags = vec![false; mesh.faces.len()];

    for t in &tris {
        total_area += t.area;
        if t.v.iter().all(|v| v.z <= global_min_z + bed_tol_model) {
            continue;
        }
        if t.normal.z < -1e-9 {
            let angle_deg = (-t.normal.z).clamp(0.0, 1.0).asin().to_degrees();
            if angle_deg > max_overhang_deg {
                max_overhang_deg = angle_deg;
            }
            if angle_deg > config.max_overhang_deg + 1e-4 {
                overhang_area += t.area;
                overhang_face_flags[t.face_idx] = true;
            }
        }
    }

    let overhang_faces = overhang_face_flags.into_iter().filter(|&b| b).count();
    let overhang_area_mm2 = overhang_area * to_mm * to_mm;
    let overhang_area_pct = if total_area > 0.0 {
        100.0 * overhang_area / total_area
    } else {
        0.0
    };
    let overhang_warning = overhang_area_mm2 > 1e-4;
    if overhang_warning {
        warnings.push(DfmIssue {
            severity: "warning".into(),
            code: "overhang".into(),
            message: format!(
                "{overhang_faces} faces ({overhang_area_pct:.1}% area, {overhang_area_mm2:.2}mm^2) exceed {:.1}deg overhang (max {max_overhang_deg:.1}deg)",
                config.max_overhang_deg
            ),
        });
    }

    // Check 5: Multi-shell overlap and floating solid shells above z ≈ min_z.
    let shells = summarize_component_shells(mesh, mesh_scale, to_mm);
    let solid_shells = shells.solid_shells;
    let floating_shells = shells.floating_shells;
    let max_floating_gap_mm = shells.max_floating_gap_mm;

    let overlapping_shells = inv.components > 1 && crate::boolean::has_overlapping_components(mesh);
    if overlapping_shells {
        errors.push(DfmIssue {
            severity: "error".into(),
            code: "overlapping_shells".into(),
            message: format!(
                "mesh contains overlapping/self-intersecting shells ({} components)",
                inv.components
            ),
        });
    }
    if floating_shells > 0 {
        errors.push(DfmIssue {
            severity: "error".into(),
            code: "floating_shell".into(),
            message: format!(
                "{floating_shells} solid shell(s) float above build plane (max gap {max_floating_gap_mm:.2}mm)"
            ),
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    #[cfg(target_arch = "wasm32")]
    let elapsed_ms = 0.0;

    let pass = errors.is_empty();
    PrintCheckReport {
        pass,
        unit: config.unit,
        watertight,
        manifold,
        consistent_winding,
        finite_verts,
        positive_volume,
        non_manifold_edges: inv.non_manifold_edges,
        boundary_edges: inv.boundary_edges,
        nan_verts: inv.nan_verts,
        components: inv.components,
        solid_shells,
        bbox_min_mm,
        bbox_max_mm,
        size_mm,
        volume_mm3,
        surface_area_mm2,
        bed_mm: config.bed_mm,
        bed_fit,
        min_wall_threshold_mm: config.min_wall_mm,
        min_wall_mm,
        min_wall_location_mm,
        min_wall_ok,
        thin_wall_samples,
        wall_samples,
        max_overhang_threshold_deg: config.max_overhang_deg,
        max_overhang_deg,
        overhang_area_mm2,
        overhang_area_pct,
        overhang_faces,
        overhang_warning,
        overlapping_shells,
        floating_shells,
        max_floating_gap_mm,
        elapsed_ms,
        errors,
        warnings,
    }
}

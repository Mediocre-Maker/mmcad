//! Pure-Rust, zero-dependency 3D-printing Design-for-Manufacturing (DFM) verification gate.
//!
//! Runs fast pre-slicer printability checks on any `PolyMesh`:
//! 1. Watertight & manifold health (closed shells, 0 non-manifold edges, outward winding, finite verts, positive volume)
//! 2. Physical bounding box in millimeters + optional printer build-volume (`WxDxH` mm) check
//! 3. BVH-accelerated minimum wall / feature thickness estimate along inward face normals
//! 4. Overhang risk summary against a configurable angle from vertical (excluding bed-contact faces)
//! 5. Multi-shell overlap & floating-part detection above the build plane

use crate::export::LengthUnit;
use crate::invariants::{face_components, MeshInvariants};
use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use crate::spatial::AabbBvh;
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
    #[serde(default)]
    pub bed_contact_area_mm2: f64,
    #[serde(default)]
    pub floating_islands: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub floating_island_locations_mm: Vec<[f64; 3]>,
    #[serde(default)]
    pub floating_island_warning: bool,
    #[serde(default)]
    pub weak_section_warning: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_area_bottleneck_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_inertia_bottleneck_ratio: Option<f64>,
    #[serde(default)]
    pub stress_riser_warning: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_concave_angle_deg: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intents: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suppressed_interferences: Vec<String>,
    pub elapsed_ms: f64,
    pub errors: Vec<DfmIssue>,
    pub warnings: Vec<DfmIssue>,
}

impl PrintCheckReport {
    /// Format a compact, human-readable English summary of all DFM gate checks.
    #[cfg_attr(not(target_arch = "wasm32"), cold)]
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

#[inline]
pub(crate) fn ray_aabb_tmin(orig: Vec3, dir: Vec3, bb: &Aabb, pad: f64, min_t: f64, max_t: f64) -> Option<f64> {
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
pub(crate) fn ray_tri_hit(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3, min_t: f64, max_t: f64) -> Option<f64> {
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
    comp_min_z: Vec<f64>,
    comp_vol6: Vec<f64>,
    face_comp: Vec<u32>,
}

fn summarize_component_shells(
    mesh: &PolyMesh,
    mesh_scale: f64,
    to_mm: f64,
    allow_connected_overlap: bool,
) -> ShellSummary {
    let (nc, face_comp) = face_components(mesh);
    if nc == 0 {
        return ShellSummary {
            solid_shells: 0,
            floating_shells: 0,
            max_floating_gap_mm: 0.0,
            comp_min_z: Vec::new(),
            comp_vol6: Vec::new(),
            face_comp,
        };
    }

    let mut comp_min_z = vec![f64::INFINITY; nc];
    let mut comp_vol6 = vec![0.0; nc];
    let mut comp_bb = vec![Aabb::empty(); nc];
    let mut comp_anchor: Vec<Option<Vec3>> = vec![None; nc];
    for fi in 0..mesh.faces.len() {
        let cid = face_comp[fi] as usize;
        for &vi in &mesh.faces[fi].verts {
            let p = mesh.verts[vi];
            comp_min_z[cid] = comp_min_z[cid].min(p.z);
            comp_bb[cid].include(p);
        }
        let Some(&v0_idx) = mesh.faces[fi].verts.first() else { continue };
        let c_ref = *comp_anchor[cid].get_or_insert(mesh.verts[v0_idx]);
        for [a, b, c] in mesh.triangulate_face(fi) {
            let r0 = mesh.verts[a] - c_ref;
            let r1 = mesh.verts[b] - c_ref;
            let r2 = mesh.verts[c] - c_ref;
            comp_vol6[cid] += r0.dot(r1.cross(r2));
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
        let mut grounded: Vec<bool> = (0..nc)
            .map(|k| {
                comp_vol6[k] > 0.0
                    && comp_min_z[k].is_finite()
                    && comp_min_z[k] <= solid_min_z + float_tol_model
            })
            .collect();
        if allow_connected_overlap {
            for _ in 0..nc {
                let mut changed = false;
                for i in 0..nc {
                    if grounded[i] || comp_vol6[i] <= 0.0 || !comp_bb[i].is_valid() {
                        continue;
                    }
                    for j in 0..nc {
                        if grounded[j] && comp_bb[j].is_valid() && comp_bb[i].overlaps(&comp_bb[j], float_tol_model) {
                            grounded[i] = true;
                            changed = true;
                            break;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        for (k, &v6) in comp_vol6.iter().enumerate() {
            if v6 > 0.0 && comp_min_z[k].is_finite() && !grounded[k] && comp_min_z[k] > solid_min_z + float_tol_model {
                floating_shells += 1;
                max_floating_gap_mm = max_floating_gap_mm.max((comp_min_z[k] - solid_min_z) * to_mm);
            }
        }
    }

    ShellSummary {
        solid_shells,
        floating_shells,
        max_floating_gap_mm,
        comp_min_z,
        comp_vol6,
        face_comp,
    }
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

#[derive(Clone, Copy, Default)]
struct PlatInfo {
    min_z: f64,
    sum_x: f64,
    sum_y: f64,
    cap_nz: f64,
    inc_nz: f64,
    cnt: u32,
    cap_cnt: u32,
    cid: u32,
    has_nbr: bool,
    lower_nbr: bool,
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
fn detect_floating_islands(
    mesh: &PolyMesh,
    shells: &ShellSummary,
    global_min_z: f64,
    mesh_scale: f64,
    to_mm: f64,
) -> (usize, usize, Vec<[f64; 3]>) {
    let nv = mesh.verts.len();
    if nv == 0 || shells.face_comp.len() != mesh.faces.len() {
        return (0, 0, Vec::new());
    }
    let eq_tol = (0.02 / to_mm).max(1e-6 * mesh_scale);
    let island_tol = (0.15 / to_mm).max(1e-5 * mesh_scale);

    let mut parent: Vec<usize> = (0..nv).collect();
    let mut plats = vec![
        PlatInfo {
            min_z: f64::INFINITY,
            ..PlatInfo::default()
        };
        nv
    ];
    let mut vert_solid = vec![false; nv];

    for (fi, f) in mesh.faces.iter().enumerate() {
        let cid = shells.face_comp[fi] as usize;
        if shells.comp_vol6.get(cid).copied().unwrap_or(0.0) <= 0.0 {
            continue;
        }
        let nz_area = mesh.face_normal(fi).z * mesh.face_area(fi);
        let n = f.verts.len();
        for (i, &u) in f.verts.iter().enumerate() {
            vert_solid[u] = true;
            plats[u].cid = cid as u32;
            plats[u].inc_nz += nz_area;
            plats[u].has_nbr = true;
            let v = f.verts[(i + 1) % n];
            plats[v].has_nbr = true;
            let dz = mesh.verts[u].z - mesh.verts[v].z;
            if dz.abs() <= eq_tol {
                let ru = uf_find(&mut parent, u);
                let rv = uf_find(&mut parent, v);
                if ru != rv {
                    parent[rv] = ru;
                }
            } else if dz > eq_tol {
                plats[u].lower_nbr = true;
            } else {
                plats[v].lower_nbr = true;
            }
        }
    }

    for v in 0..nv {
        if !vert_solid[v] {
            continue;
        }
        let r = uf_find(&mut parent, v);
        let p = mesh.verts[v];
        if r == v {
            plats[r].min_z = plats[r].min_z.min(p.z);
            plats[r].sum_x = p.x;
            plats[r].sum_y = p.y;
            plats[r].cnt = 1;
        } else {
            let vp = plats[v];
            let rp = &mut plats[r];
            rp.min_z = rp.min_z.min(p.z);
            rp.has_nbr |= vp.has_nbr;
            rp.lower_nbr |= vp.lower_nbr;
            rp.inc_nz += vp.inc_nz;
            rp.sum_x += p.x;
            rp.sum_y += p.y;
            rp.cnt += 1;
            rp.cid = vp.cid;
        }
    }

    for (fi, f) in mesh.faces.iter().enumerate() {
        let cid = shells.face_comp[fi] as usize;
        if shells.comp_vol6.get(cid).copied().unwrap_or(0.0) <= 0.0 || f.verts.is_empty() {
            continue;
        }
        let r0 = uf_find(&mut parent, f.verts[0]);
        if f.verts.iter().all(|&vi| uf_find(&mut parent, vi) == r0) {
            plats[r0].cap_cnt += 1;
            plats[r0].cap_nz += mesh.face_normal(fi).z * mesh.face_area(fi);
        }
    }

    let mut total_islands = 0usize;
    let mut attached_islands = 0usize;
    let mut locs_mm = Vec::new();
    for (r, pl) in plats.iter().enumerate() {
        if !vert_solid[r] || pl.cnt == 0 || !pl.has_nbr || pl.lower_nbr || pl.min_z <= global_min_z + island_tol {
            continue;
        }
        let downward = if pl.cap_cnt > 0 { pl.cap_nz < -1e-9 } else { pl.inc_nz < -1e-9 };
        if !downward {
            continue;
        }
        total_islands += 1;
        if shells.comp_min_z.get(pl.cid as usize).copied().unwrap_or(global_min_z) <= pl.min_z - eq_tol {
            attached_islands += 1;
        }
        if locs_mm.len() < 16 {
            let k = pl.cnt as f64;
            locs_mm.push([(pl.sum_x / k) * to_mm, (pl.sum_y / k) * to_mm, pl.min_z * to_mm]);
        }
    }
    (total_islands, attached_islands, locs_mm)
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
fn slice_axis_moments(
    tris: &[DfmTri],
    ax: usize,
    s: f64,
    mesh_scale: f64,
) -> (f64, f64, f64) {
    let (ua, va) = match ax {
        0 => (1usize, 2usize),
        1 => (2usize, 0usize),
        _ => (0usize, 1usize),
    };
    let mut sum_c = 0.0f64;
    let mut mu = 0.0f64;
    let mut mv = 0.0f64;
    let mut ivv0 = 0.0f64;
    let mut iuu0 = 0.0f64;
    let mut iuv0 = 0.0f64;
    let mut umin = f64::INFINITY;
    let mut umax = f64::NEG_INFINITY;
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;

    let ax_of = |p: Vec3, a: usize| if a == 0 { p.x } else if a == 1 { p.y } else { p.z };

    for t in tris {
        let d = [
            ax_of(t.v[0], ax) - s,
            ax_of(t.v[1], ax) - s,
            ax_of(t.v[2], ax) - s,
        ];
        let pos = (d[0] >= 0.0) as u8 + (d[1] >= 0.0) as u8 + (d[2] >= 0.0) as u8;
        if pos == 0 || pos == 3 {
            continue;
        }
        let mut pts = [[0.0f64; 2]; 2];
        let mut pc = 0usize;
        for i in 0..3 {
            let j = if i == 2 { 0 } else { i + 1 };
            if (d[i] >= 0.0) != (d[j] >= 0.0) && pc < 2 {
                let frac = d[i] / (d[i] - d[j]);
                let p = t.v[i] + (t.v[j] - t.v[i]) * frac;
                pts[pc] = [ax_of(p, ua), ax_of(p, va)];
                pc += 1;
            }
        }
        if pc < 2 {
            continue;
        }
        let (mut u0, mut v0) = (pts[0][0], pts[0][1]);
        let (mut u1, mut v1) = (pts[1][0], pts[1][1]);
        let du = u1 - u0;
        let dv = v1 - v0;
        if du * du + dv * dv <= 1e-24 * mesh_scale * mesh_scale {
            continue;
        }
        if dv * ax_of(t.normal, ua) - du * ax_of(t.normal, va) < 0.0 {
            core::mem::swap(&mut u0, &mut u1);
            core::mem::swap(&mut v0, &mut v1);
        }
        umin = umin.min(u0).min(u1);
        umax = umax.max(u0).max(u1);
        vmin = vmin.min(v0).min(v1);
        vmax = vmax.max(v0).max(v1);

        let c = u0 * v1 - u1 * v0;
        sum_c += c;
        mu += c * (u0 + u1);
        mv += c * (v0 + v1);
        ivv0 += c * (u0 * u0 + u0 * u1 + u1 * u1);
        iuu0 += c * (v0 * v0 + v0 * v1 + v1 * v1);
        iuv0 += c * (2.0 * u0 * v0 + u0 * v1 + u1 * v0 + 2.0 * u1 * v1);
    }

    let area = 0.5 * sum_c;
    if area <= 1e-18 * mesh_scale * mesh_scale {
        return (0.0, 0.0, 0.0);
    }
    let cu = (mu / 6.0) / area;
    let cv = (mv / 6.0) / area;
    let ivv = (ivv0 / 12.0 - area * cu * cu).max(0.0);
    let iuu = (iuu0 / 12.0 - area * cv * cv).max(0.0);
    let iuv = iuv0 / 24.0 - area * cu * cv;
    let half_diff = 0.5 * (iuu - ivv);
    let imin = (0.5 * (iuu + ivv) - (half_diff * half_diff + iuv * iuv).sqrt()).max(0.0);
    let env = if umax > umin && vmax > vmin { (umax - umin) * (vmax - vmin) } else { 0.0 };
    (area, imin, env)
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
fn audit_structural_sections(
    mesh: &PolyMesh,
    tris: &[DfmTri],
    bbox_min: [f64; 3],
    bbox_max: [f64; 3],
    mesh_scale: f64,
    to_mm: f64,
) -> (bool, Option<f64>, Option<f64>, bool, Option<f64>, Vec<DfmIssue>) {
    let mut warnings = Vec::new();
    let mut weak_warning = false;
    let mut min_area_ratio: Option<f64> = None;
    let mut min_inertia_ratio: Option<f64> = None;
    let mut detected_necks: Vec<(usize, f64, f64)> = Vec::new();

    const N_SLICES: usize = 21;
    for ax in 0..3 {
        let span = bbox_max[ax] - bbox_min[ax];
        if span * to_mm < 4.0 {
            continue;
        }
        let mut areas = [0.0f64; N_SLICES];
        let mut imins = [0.0f64; N_SLICES];
        let mut envs = [0.0f64; N_SLICES];
        let mut coords = [0.0f64; N_SLICES];

        for k in 0..N_SLICES {
            let s = bbox_min[ax] + span * (0.05 + 0.90 * (k as f64) / ((N_SLICES - 1) as f64))
                + 1.3e-7 * mesh_scale;
            coords[k] = s;
            let (a, im, ev) = slice_axis_moments(tris, ax, s, mesh_scale);
            areas[k] = a;
            imins[k] = im;
            envs[k] = ev;
        }

        let mut best_k: Option<(usize, f64, f64)> = None;
        for k in 2..(N_SLICES - 2) {
            if areas[k] <= 0.0 {
                continue;
            }
            let (mut la, mut ra, mut li, mut ri, mut le, mut re) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for j in 0..k {
                la = la.max(areas[j]);
                li = li.max(imins[j]);
                le = le.max(envs[j]);
            }
            for j in (k + 1)..N_SLICES {
                ra = ra.max(areas[j]);
                ri = ri.max(imins[j]);
                re = re.max(envs[j]);
            }
            let a_ref = la.min(ra);
            let i_ref = li.min(ri);
            let e_ref = le.min(re);
            if a_ref <= 1e-18 || i_ref <= 1e-24 || e_ref <= 1e-18 {
                continue;
            }
            let ar = areas[k] / a_ref;
            let ir = imins[k] / i_ref;
            let er = envs[k] / e_ref;
            if ar < 0.95 {
                min_area_ratio = Some(min_area_ratio.map_or(ar, |p| p.min(ar)));
            }
            if ir < 0.95 {
                min_inertia_ratio = Some(min_inertia_ratio.map_or(ir, |p| p.min(ir)));
            }
            if ar < 0.35 && ir < 0.12 && er < 0.70 && best_k.is_none_or(|(_, _, bi)| ir < bi) {
                best_k = Some((k, ar, ir));
            }
        }
        if let Some((k, ar, ir)) = best_k {
            weak_warning = true;
            let thresh = areas[k] * 1.25;
            let mut k0 = k;
            while k0 > 0 && areas[k0 - 1] <= thresh {
                k0 -= 1;
            }
            let mut k1 = k;
            while k1 + 1 < N_SLICES && areas[k1 + 1] <= thresh {
                k1 += 1;
            }
            let margin = 0.15 * span;
            detected_necks.push((ax, coords[k0] - margin, coords[k1] + margin));
            warnings.push(DfmIssue {
                severity: "warning".into(),
                code: "weak_section".into(),
                message: format!(
                    "abrupt structural neck at {}={:.2}mm (area={ar:.2}, I={ir:.3})",
                    ['X', 'Y', 'Z'][ax],
                    coords[k] * to_mm
                ),
            });
        }
    }

    let adj = mesh.build_adjacency();
    let mut min_concave: Option<f64> = None;
    let mut acute_riser: Option<(f64, Vec3)> = None;
    let mut neck_riser: Option<(f64, Vec3)> = None;
    for (&(va, vb), efaces) in &adj.edge_faces {
        if efaces.len() != 2 {
            continue;
        }
        let p0 = mesh.verts[va];
        let p1 = mesh.verts[vb];
        if (p1 - p0).len() < 1e-4 * mesh_scale {
            continue;
        }
        let n0 = mesh.face_normal(efaces[0]);
        let n1 = mesh.face_normal(efaces[1]);
        let dot = n0.dot(n1).clamp(-1.0, 1.0);
        if 1.0 - dot <= 1e-4 || (mesh.face_centroid(efaces[1]) - p0).dot(n0) <= 1e-5 * mesh_scale {
            continue;
        }
        let notch_deg = 180.0 - crate::det_math::to_degrees(crate::det_math::acos(dot));
        min_concave = Some(min_concave.map_or(notch_deg, |m| m.min(notch_deg)));
        let mid = (p0 + p1) * 0.5;
        if notch_deg < 55.0 && acute_riser.is_none_or(|(d, _)| notch_deg < d) {
            acute_riser = Some((notch_deg, mid));
        } else if notch_deg <= 92.0 {
            let near_neck = detected_necks.iter().any(|&(ax, lo, hi)| {
                let m = if ax == 0 { mid.x } else if ax == 1 { mid.y } else { mid.z };
                m >= lo && m <= hi
            });
            if near_neck && neck_riser.is_none_or(|(d, _)| notch_deg < d) {
                neck_riser = Some((notch_deg, mid));
            }
        }
    }

    let chosen_riser = acute_riser.or(neck_riser);
    let stress_riser_warning = chosen_riser.is_some();
    if let Some((deg, mid)) = chosen_riser {
        warnings.push(DfmIssue {
            severity: "warning".into(),
            code: "stress_riser".into(),
            message: format!(
                "concave corner ({deg:.1}deg) at [{:.1},{:.1},{:.1}]mm",
                mid.x * to_mm,
                mid.y * to_mm,
                mid.z * to_mm
            ),
        });
    }

    (
        weak_warning,
        min_area_ratio,
        min_inertia_ratio,
        stress_riser_warning,
        min_concave,
        warnings,
    )
}

#[inline(never)]
#[cfg_attr(not(target_arch = "wasm32"), cold)]
pub fn contains_ascii_ci(hay: &str, needle: &str) -> bool {
    let hb = hay.as_bytes();
    let nb = needle.as_bytes();
    !nb.is_empty() && hb.len() >= nb.len() && hb.windows(nb.len()).any(|w| w.eq_ignore_ascii_case(nb))
}

#[inline(never)]
pub fn intent_allows_interference(note: &str, part_a: &str, part_b: &str) -> bool {
    let trimmed = note.trim();
    if trimmed.is_empty() {
        return false;
    }
    if let Some(pos) = trimmed.as_bytes().windows(6).position(|w| w.eq_ignore_ascii_case(b"(with ")) {
        let rest = &trimmed[pos + 6..];
        if let Some(end) = rest.find(')') {
            let target = rest[..end].trim();
            if !target.is_empty()
                && !target.eq_ignore_ascii_case(part_a)
                && !target.eq_ignore_ascii_case(part_b)
            {
                return false;
            }
        }
    }
    const KEYS: [&str; 14] = [
        "press", "interfer", "snap", "thread", "fit", "knurl", "shrink", "friction", "engage",
        "overlap", "mate", "socket", "organic", "join",
    ];
    KEYS.iter().any(|k| contains_ascii_ci(trimmed, k))
        || (!part_a.is_empty() && contains_ascii_ci(trimmed, part_a))
        || (!part_b.is_empty() && contains_ascii_ci(trimmed, part_b))
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
pub fn meshes_strictly_interpenetrate(a: &PolyMesh, b: &PolyMesh, tol: f64) -> bool {
    let ba = a.aabb();
    let bb = b.aabb();
    if !ba.is_valid() || !bb.is_valid() {
        return false;
    }
    let ox = ba.max.x.min(bb.max.x) - ba.min.x.max(bb.min.x);
    let oy = ba.max.y.min(bb.max.y) - ba.min.y.max(bb.min.y);
    let oz = ba.max.z.min(bb.max.z) - ba.min.z.max(bb.min.z);
    if ox <= tol || oy <= tol || oz <= tol {
        return false;
    }
    let mut comb = a.clone();
    comb.append_mesh(b);
    crate::boolean::has_strict_interpenetration(&comb)
}

#[cfg(not(target_arch = "wasm32"))]
#[cold]
#[inline(never)]
pub fn min_vertical_support_gap(
    upper: &PolyMesh,
    lower: &PolyMesh,
    seat_tol: f64,
    max_dist: f64,
) -> Option<f64> {
    #[cold]
    fn extract_flat_tris(m: &PolyMesh) -> (Vec<Vec3>, Vec<Aabb>, AabbBvh, f64) {
        let mut pts: Vec<Vec3> = Vec::with_capacity(m.faces.len() * 8);
        let mut bbs: Vec<Aabb> = Vec::with_capacity(m.faces.len() * 2);
        let mut min_z = f64::INFINITY;
        for fi in 0..m.faces.len() {
            for [ia, ib, ic] in m.triangulate_face(fi) {
                let (va, vb, vc) = (m.verts[ia], m.verts[ib], m.verts[ic]);
                let cr = (vb - va).cross(vc - va);
                let cl = cr.len();
                if !cl.is_finite() || cl < 1e-15 {
                    continue;
                }
                let n = cr / cl;
                let bb = Aabb {
                    min: va.min(vb).min(vc),
                    max: va.max(vb).max(vc),
                };
                min_z = min_z.min(bb.min.z);
                pts.push(va);
                pts.push(vb);
                pts.push(vc);
                pts.push(n);
                bbs.push(bb);
            }
        }
        let bvh = AabbBvh::build(&bbs);
        (pts, bbs, bvh, min_z)
    }

    #[cold]
    fn cast_z(
        pts: &[Vec3],
        bbs: &[Aabb],
        bvh: &AabbBvh,
        orig: Vec3,
        dir_z: f64,
        req_sign: f64,
        min_t: f64,
        max_t: f64,
        stack: &mut Vec<u32>,
    ) -> Option<f64> {
        let dir = Vec3::new(0.0, 0.0, dir_z);
        let mut best: Option<f64> = None;
        stack.clear();
        if !bvh.nodes.is_empty()
            && ray_aabb_tmin(orig, dir, &bvh.nodes[0].aabb, 1e-5, min_t, max_t).is_some()
        {
            stack.push(0);
        }
        while let Some(ni) = stack.pop() {
            let node = &bvh.nodes[ni as usize];
            if node.count > 0 {
                let s = node.left as usize;
                for &ti_u32 in &bvh.indices[s..s + node.count as usize] {
                    let ti = ti_u32 as usize;
                    let bb = &bbs[ti];
                    let base = ti * 4;
                    if pts[base + 3].z * req_sign <= 0.15
                        || orig.x < bb.min.x - 1e-5
                        || orig.x > bb.max.x + 1e-5
                        || orig.y < bb.min.y - 1e-5
                        || orig.y > bb.max.y + 1e-5
                    {
                        continue;
                    }
                    if let Some(h) =
                        ray_tri_hit(orig, dir, pts[base], pts[base + 1], pts[base + 2], min_t, max_t)
                    {
                        best = Some(best.map_or(h, |p| p.min(h)));
                    }
                }
            } else {
                for c in [node.left, node.right] {
                    if ray_aabb_tmin(orig, dir, &bvh.nodes[c as usize].aabb, 1e-5, min_t, max_t).is_some()
                    {
                        stack.push(c);
                    }
                }
            }
        }
        best
    }

    let (up_pts, up_bbs, up_bvh, up_min_z) = extract_flat_tris(upper);
    let (lo_pts, lo_bbs, lo_bvh, _) = extract_flat_tris(lower);
    if up_bbs.is_empty() || lo_bbs.is_empty() {
        return None;
    }

    let bot_band = up_min_z + 2.0 * seat_tol;
    let min_t = -2.0 * seat_tol;
    let mut best = f64::INFINITY;
    let mut stack: Vec<u32> = Vec::with_capacity(64);

    for (ti, bb) in up_bbs.iter().enumerate() {
        let base = ti * 4;
        if bb.min.z <= bot_band || up_pts[base + 3].z < -0.15 {
            let (v0, v1, v2) = (up_pts[base], up_pts[base + 1], up_pts[base + 2]);
            let cent = (v0 + v1 + v2) * (1.0 / 3.0);
            for p in [cent, v0, v1, v2] {
                if p.z <= bot_band {
                    if let Some(h) = cast_z(&lo_pts, &lo_bbs, &lo_bvh, p, -1.0, 1.0, min_t, max_dist, &mut stack) {
                        best = best.min(h.max(0.0));
                    }
                }
            }
        }
    }
    for (ti, bb) in lo_bbs.iter().enumerate() {
        let base = ti * 4;
        if lo_pts[base + 3].z > 0.15 && bb.max.z <= bot_band {
            let (v0, v1, v2) = (lo_pts[base], lo_pts[base + 1], lo_pts[base + 2]);
            let cent = (v0 + v1 + v2) * (1.0 / 3.0);
            for p in [cent, v0, v1, v2] {
                if let Some(h) = cast_z(&up_pts, &up_bbs, &up_bvh, p, 1.0, -1.0, min_t, max_dist, &mut stack) {
                    best = best.min(h.max(0.0));
                }
            }
        }
    }
    if best.is_finite() { Some(best) } else { None }
}

#[inline(never)]
pub fn meshes_volumetrically_interfere(a: &PolyMesh, b: &PolyMesh) -> bool {
    let ba = a.aabb();
    let bb = b.aabb();
    if !ba.is_valid() || !bb.is_valid() {
        return false;
    }
    let scale = (ba.max - ba.min).len().max((bb.max - bb.min).len()).max(1e-6);
    let tol = 1e-4 * scale;
    let ox = ba.max.x.min(bb.max.x) - ba.min.x.max(bb.min.x);
    let oy = ba.max.y.min(bb.max.y) - ba.min.y.max(bb.min.y);
    let oz = ba.max.z.min(bb.max.z) - ba.min.z.max(bb.min.z);
    if ox <= tol || oy <= tol || oz <= tol {
        return false;
    }
    let mut comb = a.clone();
    comb.append_mesh(b);
    let (ov, _) = crate::boolean::check_overlap_and_self(&comb, 2);
    ov
}

#[inline(never)]
pub(crate) fn apply_mesh_intent_suppression(report: &mut PrintCheckReport, mesh: &PolyMesh, scene_intents: &[String], label: &str) {
    for s in &mesh.intents {
        report.intents.push(format!("{label}: {s}"));
    }
    for s in scene_intents {
        report.intents.push(format!("scene: {s}"));
    }
    if !report.overlapping_shells {
        return;
    }
    let matched = mesh
        .intents
        .iter()
        .chain(scene_intents.iter())
        .find(|s| intent_allows_interference(s, label, ""))
        .cloned();
    if let Some(m) = matched {
        report.overlapping_shells = false;
        report.errors.retain(|e| e.code != "overlapping_shells");
        report.suppressed_interferences.push(format!("{label}: {m}"));
        report.pass = report.errors.is_empty();
    }
}

#[inline]
fn opt_min(dst: &mut Option<f64>, val: Option<f64>) {
    if let Some(v) = val {
        *dst = Some(dst.map_or(v, |p| p.min(v)));
    }
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
pub(crate) fn check_assembly_printability(
    parts: &[(&str, &PolyMesh)],
    scene_intents: &[String],
    config: &PrintCheckConfig,
) -> PrintCheckReport {
    if parts.len() <= 1 {
        let m = parts.first().map(|&(_, m)| m);
        let label = parts.first().map_or("part", |&(n, _)| n);
        let empty = PolyMesh::new();
        let mesh = m.unwrap_or(&empty);
        let mut rep = check_printability(mesh, config);
        apply_mesh_intent_suppression(&mut rep, mesh, scene_intents, label);
        return rep;
    }

    let part_cfg = PrintCheckConfig {
        bed_mm: None,
        ..config.clone()
    };
    let mut preps: Vec<PrintCheckReport> = Vec::with_capacity(parts.len());
    for &(name, m) in parts {
        let mut pr = check_printability(m, &part_cfg);
        apply_mesh_intent_suppression(&mut pr, m, scene_intents, name);
        preps.push(pr);
    }

    let mut rep = preps.remove(0);
    rep.bed_mm = config.bed_mm;
    let mut part_bmin = vec![rep.bbox_min_mm];
    let mut part_bmax = vec![rep.bbox_max_mm];
    let mut bed_candidates = vec![(rep.bbox_min_mm[2], rep.bed_contact_area_mm2)];
    rep.intents.clear();
    for &(name, m) in parts {
        for s in &m.intents {
            rep.intents.push(format!("{name}: {s}"));
        }
    }
    for s in scene_intents {
        rep.intents.push(format!("scene: {s}"));
    }

    for mut pr in preps {
        part_bmin.push(pr.bbox_min_mm);
        part_bmax.push(pr.bbox_max_mm);
        bed_candidates.push((pr.bbox_min_mm[2], pr.bed_contact_area_mm2));
        rep.watertight &= pr.watertight;
        rep.manifold &= pr.manifold;
        rep.consistent_winding &= pr.consistent_winding;
        rep.finite_verts &= pr.finite_verts;
        rep.positive_volume &= pr.positive_volume;
        rep.non_manifold_edges += pr.non_manifold_edges;
        rep.boundary_edges += pr.boundary_edges;
        rep.nan_verts += pr.nan_verts;
        rep.components += pr.components;
        rep.solid_shells += pr.solid_shells;
        for k in 0..3 {
            rep.bbox_min_mm[k] = rep.bbox_min_mm[k].min(pr.bbox_min_mm[k]);
            rep.bbox_max_mm[k] = rep.bbox_max_mm[k].max(pr.bbox_max_mm[k]);
        }
        rep.volume_mm3 += pr.volume_mm3;
        rep.surface_area_mm2 += pr.surface_area_mm2;
        if let Some(mw) = pr.min_wall_mm {
            if rep.min_wall_mm.is_none_or(|cur| mw < cur) {
                rep.min_wall_mm = Some(mw);
                rep.min_wall_location_mm = pr.min_wall_location_mm;
            }
        }
        rep.min_wall_ok &= pr.min_wall_ok;
        rep.thin_wall_samples += pr.thin_wall_samples;
        rep.wall_samples += pr.wall_samples;
        rep.max_overhang_deg = rep.max_overhang_deg.max(pr.max_overhang_deg);
        rep.overhang_area_mm2 += pr.overhang_area_mm2;
        rep.overhang_faces += pr.overhang_faces;
        rep.overhang_warning |= pr.overhang_warning;
        rep.overlapping_shells |= pr.overlapping_shells;
        rep.floating_shells += pr.floating_shells;
        rep.max_floating_gap_mm = rep.max_floating_gap_mm.max(pr.max_floating_gap_mm);
        rep.floating_islands += pr.floating_islands;
        rep.floating_island_locations_mm.append(&mut pr.floating_island_locations_mm);
        rep.floating_island_warning |= pr.floating_island_warning;
        rep.weak_section_warning |= pr.weak_section_warning;
        opt_min(&mut rep.min_area_bottleneck_ratio, pr.min_area_bottleneck_ratio);
        opt_min(&mut rep.min_inertia_bottleneck_ratio, pr.min_inertia_bottleneck_ratio);
        rep.stress_riser_warning |= pr.stress_riser_warning;
        opt_min(&mut rep.min_concave_angle_deg, pr.min_concave_angle_deg);
        rep.suppressed_interferences.append(&mut pr.suppressed_interferences);
        rep.elapsed_ms += pr.elapsed_ms;
        rep.errors.append(&mut pr.errors);
        rep.warnings.append(&mut pr.warnings);
    }

    for k in 0..3 {
        rep.size_mm[k] = (rep.bbox_max_mm[k] - rep.bbox_min_mm[k]).max(0.0);
    }
    rep.overhang_area_pct = if rep.surface_area_mm2 > 0.0 {
        100.0 * rep.overhang_area_mm2 / rep.surface_area_mm2
    } else {
        0.0
    };
    let g_min_z_mm = rep.bbox_min_mm[2];
    let bed_tol_mm = 0.06f64.max(1e-5 * rep.size_mm[0].max(rep.size_mm[1]).max(rep.size_mm[2]));
    rep.bed_contact_area_mm2 = bed_candidates
        .iter()
        .filter(|&&(z, _)| z <= g_min_z_mm + bed_tol_mm)
        .map(|&(_, a)| a)
        .sum();
    rep.bed_fit = config.bed_mm.map(|bed| {
        let fits = rep.size_mm[0] <= bed[0] + 1e-6
            && rep.size_mm[1] <= bed[1] + 1e-6
            && rep.size_mm[2] <= bed[2] + 1e-6;
        if !fits {
            rep.errors.push(DfmIssue {
                severity: "error".into(),
                code: "exceeds_bed".into(),
                message: format!(
                    "model size [{:.2}, {:.2}, {:.2}]mm exceeds build volume [{:.2}, {:.2}, {:.2}]mm",
                    rep.size_mm[0], rep.size_mm[1], rep.size_mm[2], bed[0], bed[1], bed[2]
                ),
            });
        }
        fits
    });

    let n = parts.len();
    let mut allowed_pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            if meshes_volumetrically_interfere(parts[i].1, parts[j].1) {
                if let Some(note) = parts[i].1.intents.iter().chain(parts[j].1.intents.iter()).chain(scene_intents.iter())
                    .find(|s| intent_allows_interference(s, parts[i].0, parts[j].0))
                {
                    allowed_pairs.push((i, j));
                    rep.suppressed_interferences.push(format!("{}<->{}: {note}", parts[i].0, parts[j].0));
                } else {
                    rep.overlapping_shells = true;
                    rep.errors.push(DfmIssue {
                        severity: "error".into(),
                        code: "overlapping_shells".into(),
                        message: format!("parts '{}' and '{}' interfere", parts[i].0, parts[j].0),
                    });
                }
            }
        }
    }

    let float_tol_mm = 0.15f64.max(1e-5 * rep.size_mm[0].max(rep.size_mm[1]).max(rep.size_mm[2]));
    let mut grounded: Vec<bool> = part_bmin.iter().map(|b| b[2] <= g_min_z_mm + float_tol_mm).collect();
    for _ in 0..n {
        let mut changed = false;
        for i in 0..n {
            if grounded[i] {
                continue;
            }
            for j in 0..n {
                if !grounded[j] {
                    continue;
                }
                let xy_ok = part_bmax[i][0] >= part_bmin[j][0] - float_tol_mm
                    && part_bmin[i][0] <= part_bmax[j][0] + float_tol_mm
                    && part_bmax[i][1] >= part_bmin[j][1] - float_tol_mm
                    && part_bmin[i][1] <= part_bmax[j][1] + float_tol_mm;
                if !xy_ok {
                    continue;
                }
                let stacked = (part_bmax[j][2] - part_bmin[i][2]).abs() <= float_tol_mm;
                let mated = allowed_pairs.contains(&(i.min(j), i.max(j)))
                    && part_bmin[j][2] <= part_bmin[i][2] + float_tol_mm
                    && part_bmax[j][2] >= part_bmin[i][2] - float_tol_mm;
                if stacked || mated {
                    grounded[i] = true;
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut ungrounded_shells = 0usize;
    for (i, &g) in grounded.iter().enumerate() {
        if !g && part_bmin[i][2] > g_min_z_mm + float_tol_mm {
            ungrounded_shells += 1;
            rep.max_floating_gap_mm = rep.max_floating_gap_mm.max(part_bmin[i][2] - g_min_z_mm);
            rep.floating_islands += 1;
            rep.floating_island_locations_mm.push([
                0.5 * (part_bmin[i][0] + part_bmax[i][0]),
                0.5 * (part_bmin[i][1] + part_bmax[i][1]),
                part_bmin[i][2],
            ]);
        }
    }
    if ungrounded_shells > 0 {
        rep.floating_shells += ungrounded_shells;
        rep.floating_island_warning = true;
        rep.errors.push(DfmIssue {
            severity: "error".into(),
            code: "floating_shell".into(),
            message: format!(
                "{ungrounded_shells} part(s) float above build plane (max gap {:.2}mm)",
                rep.max_floating_gap_mm
            ),
        });
    }

    rep.pass = rep.errors.is_empty();
    rep
}

/// Count disconnected solid shell components (positive signed volume) in a mesh.
pub fn count_solid_shells(mesh: &PolyMesh) -> usize {
    if mesh.faces.is_empty() || mesh.verts.is_empty() || mesh.verts.iter().any(|v| !v.is_finite()) {
        return 0;
    }
    summarize_component_shells(mesh, 1.0, 1.0, false).solid_shells
}

/// Inspect a `PolyMesh` against 3D-printing manufacturability rules in pure Rust.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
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
            bed_contact_area_mm2: 0.0,
            floating_islands: 0,
            floating_island_locations_mm: Vec::new(),
            floating_island_warning: false,
            weak_section_warning: false,
            min_area_bottleneck_ratio: None,
            min_inertia_bottleneck_ratio: None,
            stress_riser_warning: false,
            min_concave_angle_deg: None,
            intents: Vec::new(),
            suppressed_interferences: Vec::new(),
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
    let allow_socket_overlap = mesh
        .intents
        .iter()
        .any(|s| intent_allows_interference(s, "", ""));
    let shells = summarize_component_shells(mesh, mesh_scale, to_mm, allow_socket_overlap);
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
    let tri_aabbs: Vec<Aabb> = tris.iter().map(|t| t.aabb).collect();
    let bvh = AabbBvh::build(&tri_aabbs);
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
                            if allow_socket_overlap {
                                let hc = shells.face_comp[hit.face_idx];
                                let sc = shells.face_comp[src.face_idx];
                                if hc != sc && shells.comp_vol6.get(hc as usize).copied().unwrap_or(0.0) > 0.0 {
                                    continue;
                                }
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
    let mut bed_contact_area = 0.0f64;
    let mut overhang_area = 0.0f64;
    let mut max_overhang_deg = 0.0f64;
    let mut overhang_face_flags = vec![false; mesh.faces.len()];

    for t in &tris {
        total_area += t.area;
        if t.v.iter().all(|v| v.z <= global_min_z + bed_tol_model) {
            if t.normal.z < -0.5 {
                bed_contact_area += t.area;
            }
            continue;
        }
        if t.normal.z < -1e-9 {
            let angle_deg = crate::det_math::asin((-t.normal.z).clamp(0.0, 1.0)).to_degrees();
            if angle_deg > max_overhang_deg {
                max_overhang_deg = angle_deg;
            }
            if angle_deg > config.max_overhang_deg + 1e-4 {
                overhang_area += t.area;
                overhang_face_flags[t.face_idx] = true;
            }
        }
    }
    let bed_contact_area_mm2 = bed_contact_area * to_mm * to_mm;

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

    // Check 5: Multi-shell overlap, floating shells/islands above z ≈ min_z, and structural slicing.
    let solid_shells = shells.solid_shells;
    let floating_shells = shells.floating_shells;
    let max_floating_gap_mm = shells.max_floating_gap_mm;

    let (floating_islands, attached_islands, floating_island_locations_mm) =
        detect_floating_islands(mesh, &shells, global_min_z, mesh_scale, to_mm);
    let floating_island_warning = !allow_socket_overlap && floating_islands > 0;
        if !allow_socket_overlap && attached_islands > 0 {
            warnings.push(DfmIssue {
                severity: "warning".into(),
                code: "floating_island".into(),
                message: format!(
                    "{attached_islands} attached local-minimum island(s) start in mid-air above build plane"
                ),
            });
        }

    let (raw_overlap, raw_self_isect) = if allow_socket_overlap {
        (false, crate::boolean::has_intra_component_self_intersections(mesh))
    } else {
        crate::boolean::check_overlap_and_self(mesh, inv.components)
    };
    let overlapping_shells = inv.components > 1 && raw_overlap;
    if overlapping_shells {
        errors.push(DfmIssue {
            severity: "error".into(),
            code: "overlapping_shells".into(),
            message: format!(
                "mesh contains overlapping/self-intersecting shells ({} components)",
                inv.components
            ),
        });
    } else if finite_verts && !mesh.faces.is_empty() && raw_self_isect {
        errors.push(DfmIssue {
            severity: "error".into(),
            code: "self_intersection".into(),
            message: "mesh contains self-intersecting faces".into(),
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

    let (
        weak_section_warning,
        min_area_bottleneck_ratio,
        min_inertia_bottleneck_ratio,
        stress_riser_warning,
        min_concave_angle_deg,
        struct_warnings,
    ) = audit_structural_sections(mesh, &tris, inv.bbox_min, inv.bbox_max, mesh_scale, to_mm);
    warnings.extend(struct_warnings);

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
        bed_contact_area_mm2,
        floating_islands,
        floating_island_locations_mm,
        floating_island_warning,
        weak_section_warning,
        min_area_bottleneck_ratio,
        min_inertia_bottleneck_ratio,
        stress_riser_warning,
        min_concave_angle_deg,
        intents: Vec::new(),
        suppressed_interferences: Vec::new(),
        elapsed_ms,
        errors,
        warnings,
    }
}

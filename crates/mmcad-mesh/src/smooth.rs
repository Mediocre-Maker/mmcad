//! Crease-angle `auto_smooth` shading normal computation splitting across sharp
//! dihedral edges, UV seams, material boundaries, explicit sharp edges, open
//! boundaries, non-manifold edges, and inconsistent winding.

use crate::math::{canon_f32, det_acos, det_cos_deg, Vec3};
use crate::topology::{edge_key, face_unit_normal, triangulate_ir_mesh, Dsu};
use mmcad_ir::{IrMesh, IrScene, MeshPass, ScenePass};
use std::collections::{BTreeMap, BTreeSet};

const UV_SEAM_EPS_SQ: f64 = 1e-10;

/// Configuration for [`auto_smooth_mesh`] and [`AutoSmoothPass`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoSmoothConfig {
    /// Crease angle threshold in degrees (`0.0..=180.0`). Edges sharper than this split normals.
    pub crease_angle_deg: f64,
    /// Split shading normals across UV discontinuities.
    pub split_uv_seams: bool,
    /// Split shading normals across material ID or slot boundaries.
    pub split_material_seams: bool,
    /// Split shading normals along explicit `IrMesh::sharp_edges`.
    pub respect_sharp_edges: bool,
    /// Physically duplicate `IrMesh::verts` for each distinct shading fan when true.
    pub split_verts: bool,
}

impl Default for AutoSmoothConfig {
    fn default() -> Self {
        Self {
            crease_angle_deg: 30.0,
            split_uv_seams: true,
            split_material_seams: true,
            respect_sharp_edges: true,
            split_verts: false,
        }
    }
}

/// Structured output returned by [`auto_smooth_mesh`].
#[derive(Debug, Clone)]
pub struct AutoSmoothReport {
    pub mesh: IrMesh,
    pub crease_angle_deg: f64,
    pub shading_vertices: usize,
    pub hard_edges: usize,
    pub soft_edges: usize,
    pub uv_seam_edges: usize,
    pub material_seam_edges: usize,
    pub crease_edges: usize,
}

fn uv_dist_sq(a: [f32; 2], b: [f32; 2]) -> f64 {
    let du = a[0] as f64 - b[0] as f64;
    let dv = a[1] as f64 - b[1] as f64;
    du * du + dv * dv
}

fn corner_uv(mesh: &IrMesh, fi: usize, vi: usize) -> Option<[f32; 2]> {
    let f = &mesh.faces[fi];
    if f.uvs.len() != f.verts.len() {
        return None;
    }
    f.verts
        .iter()
        .position(|&v| v == vi)
        .map(|ci| f.uvs[ci])
}

fn uv_seam_on_edge(mesh: &IrMesh, f0: usize, f1: usize, u: usize, v: usize) -> bool {
    let a0 = corner_uv(mesh, f0, u);
    let a1 = corner_uv(mesh, f1, u);
    let b0 = corner_uv(mesh, f0, v);
    let b1 = corner_uv(mesh, f1, v);
    match (a0, a1, b0, b1) {
        (None, None, None, None) => false,
        (Some(p0), Some(p1), Some(q0), Some(q1)) => {
            uv_dist_sq(p0, p1) > UV_SEAM_EPS_SQ || uv_dist_sq(q0, q1) > UV_SEAM_EPS_SQ
        }
        _ => true,
    }
}

/// Compute corner-angle-weighted smooth/split shading normals on an [`IrMesh`].
pub fn auto_smooth_mesh(mesh: &IrMesh, cfg: &AutoSmoothConfig) -> Result<AutoSmoothReport, String> {
    mesh.validate()?;
    if !cfg.crease_angle_deg.is_finite() || !(0.0..=180.0).contains(&cfg.crease_angle_deg) {
        return Err(format!(
            "mmcad-mesh auto-smooth: crease_angle_deg must be finite in 0..=180 (got {})",
            cfg.crease_angle_deg
        ));
    }

    let mut work = triangulate_ir_mesh(mesh);
    let nf = work.faces.len();
    let nv = work.verts.len();
    if nf == 0 || nv == 0 {
        work.smooth_angle_deg = Some(cfg.crease_angle_deg);
        return Ok(AutoSmoothReport {
            mesh: work,
            crease_angle_deg: cfg.crease_angle_deg,
            shading_vertices: 0,
            hard_edges: 0,
            soft_edges: 0,
            uv_seam_edges: 0,
            material_seam_edges: 0,
            crease_edges: 0,
        });
    }

    let face_normals: Vec<Vec3> = work
        .faces
        .iter()
        .map(|f| face_unit_normal(&work.verts, &f.verts))
        .collect();

    let sharp_set: BTreeSet<(usize, usize)> = if cfg.respect_sharp_edges {
        work.sharp_edges
            .iter()
            .map(|&(a, b)| edge_key(a, b))
            .collect()
    } else {
        BTreeSet::new()
    };

    let cos_thresh = det_cos_deg(cfg.crease_angle_deg);

    // Map undirected edges to incident faces with half-edge direction.
    let mut edge_inc: BTreeMap<(usize, usize), Vec<(usize, bool)>> = BTreeMap::new();
    for (fi, f) in work.faces.iter().enumerate() {
        for i in 0..3 {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % 3];
            if u != v {
                let (a, b, dir) = if u < v { (u, v, true) } else { (v, u, false) };
                edge_inc.entry((a, b)).or_default().push((fi, dir));
            }
        }
    }

    // Flatten corners: cid = fi * 3 + c.
    let mut corner_dsu = Dsu::new(nf * 3);
    let mut hard_edges = 0usize;
    let mut soft_edges = 0usize;
    let mut uv_seam_edges = 0usize;
    let mut material_seam_edges = 0usize;
    let mut crease_edges = 0usize;

    for (&(u, v), inc) in &edge_inc {
        if inc.len() != 2 {
            hard_edges += 1;
            continue;
        }
        let (f0, d0) = inc[0];
        let (f1, d1) = inc[1];
        if d0 == d1 {
            // Inconsistent winding across edge: split normal cleanly.
            hard_edges += 1;
            continue;
        }
        let is_sharp = sharp_set.contains(&(u, v));
        let is_mat_seam = cfg.split_material_seams
            && (work.faces[f0].mat_id != work.faces[f1].mat_id
                || work.faces[f0].slot != work.faces[f1].slot);
        let is_uv_seam = cfg.split_uv_seams && uv_seam_on_edge(&work, f0, f1, u, v);
        let dot = face_normals[f0].dot(face_normals[f1]).clamp(-1.0, 1.0);
        let is_crease = if cfg.crease_angle_deg <= 0.0 {
            dot < 1.0 - 1e-12
        } else if cfg.crease_angle_deg >= 180.0 {
            false
        } else {
            dot < cos_thresh - 1e-12
        };

        if is_uv_seam {
            uv_seam_edges += 1;
        }
        if is_mat_seam {
            material_seam_edges += 1;
        }
        if is_crease {
            crease_edges += 1;
        }
        if is_sharp || is_mat_seam || is_uv_seam || is_crease {
            hard_edges += 1;
            continue;
        }
        soft_edges += 1;
        for ep in [u, v] {
            let c0 = work.faces[f0].verts.iter().position(|&x| x == ep);
            let c1 = work.faces[f1].verts.iter().position(|&x| x == ep);
            if let (Some(c0), Some(c1)) = (c0, c1) {
                corner_dsu.union(f0 * 3 + c0, f1 * 3 + c1);
            }
        }
    }

    // Accumulate corner-angle-weighted face unit normals per shading fan.
    let mut fan_accum: BTreeMap<usize, Vec3> = BTreeMap::new();
    let mut corner_roots = vec![0usize; nf * 3];
    for (fi, &fnrm) in face_normals.iter().enumerate().take(nf) {
        let fv = &work.faces[fi].verts;
        let p = [
            Vec3::from_array(work.verts[fv[0]]),
            Vec3::from_array(work.verts[fv[1]]),
            Vec3::from_array(work.verts[fv[2]]),
        ];
        for c in 0..3 {
            let cid = fi * 3 + c;
            let root = corner_dsu.find(cid);
            corner_roots[cid] = root;
            let e1 = (p[(c + 1) % 3] - p[c]).normalized_or_zero();
            let e2 = (p[(c + 2) % 3] - p[c]).normalized_or_zero();
            let weight = if e1.len_sq() > 0.5 && e2.len_sq() > 0.5 {
                det_acos(e1.dot(e2).clamp(-1.0, 1.0)).max(1e-6)
            } else {
                1e-6
            };
            *fan_accum.entry(root).or_insert(Vec3::ZERO) += fnrm * weight;
        }
    }

    let shading_vertices = fan_accum.len();
    for fi in 0..nf {
        let fnrm = face_normals[fi];
        let mut nrms = Vec::with_capacity(3);
        for c in 0..3 {
            let root = corner_roots[fi * 3 + c];
            let acc = fan_accum.get(&root).copied().unwrap_or(fnrm);
            let n = acc.normalized_or_zero();
            let chosen = if n.len_sq() > 0.5 { n } else { fnrm };
            nrms.push([
                canon_f32(chosen.x as f32),
                canon_f32(chosen.y as f32),
                canon_f32(chosen.z as f32),
            ]);
        }
        work.faces[fi].normals = nrms;
    }

    // Optionally split IrMesh vertices per distinct shading fan.
    if cfg.split_verts {
        let mut root_to_vert: BTreeMap<usize, usize> = BTreeMap::new();
        let mut new_verts: Vec<[f64; 3]> = Vec::with_capacity(shading_vertices);
        for fi in 0..nf {
            for c in 0..3 {
                let root = corner_roots[fi * 3 + c];
                let old_vi = work.faces[fi].verts[c];
                let mapped = *root_to_vert.entry(root).or_insert_with(|| {
                    let idx = new_verts.len();
                    new_verts.push(work.verts[old_vi]);
                    idx
                });
                work.faces[fi].verts[c] = mapped;
            }
        }
        work.verts = new_verts;
        work.sharp_edges.clear();
    }

    work.smooth_angle_deg = Some(cfg.crease_angle_deg);

    Ok(AutoSmoothReport {
        mesh: work,
        crease_angle_deg: cfg.crease_angle_deg,
        shading_vertices,
        hard_edges,
        soft_edges,
        uv_seam_edges,
        material_seam_edges,
        crease_edges,
    })
}

/// Apply [`auto_smooth_mesh`] to every unique mesh in an [`IrScene`].
pub fn auto_smooth_scene(
    scene: &IrScene,
    cfg: &AutoSmoothConfig,
) -> Result<(IrScene, Vec<AutoSmoothReport>), String> {
    scene.validate()?;
    let mut out = scene.clone();
    let mut reports = Vec::with_capacity(out.meshes.len());
    for m in &mut out.meshes {
        let rep = auto_smooth_mesh(m, cfg)?;
        *m = rep.mesh.clone();
        reports.push(rep);
    }
    Ok((out, reports))
}

/// Composable `mmcad-ir` pass computing crease-angle split/smooth normals.
#[derive(Debug, Clone, Default)]
pub struct AutoSmoothPass {
    pub config: AutoSmoothConfig,
}

impl MeshPass for AutoSmoothPass {
    fn pass_name(&self) -> &'static str {
        "mmcad-mesh::auto_smooth"
    }

    fn apply_mesh(&self, mesh: &IrMesh) -> Result<IrMesh, String> {
        auto_smooth_mesh(mesh, &self.config).map(|r| r.mesh)
    }
}

impl ScenePass for AutoSmoothPass {
    fn pass_name(&self) -> &'static str {
        "mmcad-mesh::scene_auto_smooth"
    }

    fn apply_scene(&self, scene: &IrScene) -> Result<IrScene, String> {
        auto_smooth_scene(scene, &self.config).map(|(s, _)| s)
    }
}

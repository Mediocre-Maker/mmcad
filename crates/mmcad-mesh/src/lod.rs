//! Deterministic multi-level LOD chain generation over `mmcad_ir::IrMesh` and `IrScene`.

use crate::bvh::symmetric_surface_error;
use crate::decimate::{decimate_mesh, DecimateConfig};
use crate::math::{canon_f64, mesh_content_hash};
use crate::topology::{analyze_manifold, triangulate_ir_mesh, ManifoldDiagnostics};
use mmcad_ir::{IrMesh, IrScene};

/// Target specification for a single LOD level.
#[derive(Debug, Clone, PartialEq)]
pub enum LodTargetSpec {
    /// Target ratios in `(0.0, 1.0]` relative to source triangle count.
    Ratios(Vec<f64>),
    /// Explicit target triangle counts (`> 0`).
    Targets(Vec<usize>),
}

/// Configuration for [`generate_lods`].
#[derive(Debug, Clone, PartialEq)]
pub struct LodConfig {
    pub levels: LodTargetSpec,
    /// Prepend `LOD0` (exact triangulated source mesh) when true and not already specified.
    pub include_lod0: bool,
    /// Base QEM decimation settings applied to every decimated LOD level.
    pub decimate_base: DecimateConfig,
}

impl Default for LodConfig {
    fn default() -> Self {
        Self {
            levels: LodTargetSpec::Ratios(vec![0.5, 0.25, 0.125]),
            include_lod0: false,
            decimate_base: DecimateConfig::default(),
        }
    }
}

/// Generated LOD level mesh plus deterministic metadata diagnostics.
#[derive(Debug, Clone)]
pub struct LodLevel {
    pub level: usize,
    pub mesh: IrMesh,
    pub input_tris: usize,
    pub output_tris: usize,
    pub output_verts: usize,
    pub target_tris: usize,
    pub achieved_ratio: f64,
    pub max_quadric_error: f64,
    pub max_surface_error: f64,
    pub rms_surface_error: f64,
    pub manifold: ManifoldDiagnostics,
    pub content_hash: String,
}

/// Complete LOD chain result.
#[derive(Debug, Clone)]
pub struct LodChainReport {
    pub source_verts: usize,
    pub source_tris: usize,
    pub levels: Vec<LodLevel>,
}

/// Generate a deterministic multi-level LOD chain from a single source [`IrMesh`].
/// Levels are generated progressively (`prev -> next`) and measured against the source
/// mesh via BVH symmetric surface deviation.
pub fn generate_lods(source: &IrMesh, cfg: &LodConfig) -> Result<LodChainReport, String> {
    source.validate()?;
    let src = triangulate_ir_mesh(source);
    let src_diag = analyze_manifold(&src);
    let source_verts = src.verts.len();
    let source_tris = src_diag.tris;
    if source_tris == 0 {
        return Err("mmcad-mesh lod: source mesh contains no triangles".to_string());
    }

    let mut target_list: Vec<usize> = match &cfg.levels {
        LodTargetSpec::Ratios(ratios) => {
            if ratios.is_empty() {
                return Err("mmcad-mesh lod: at least one ratio is required".to_string());
            }
            let mut sorted = Vec::with_capacity(ratios.len());
            for &r in ratios {
                if !r.is_finite() || r <= 0.0 || r > 1.0 {
                    return Err(format!(
                        "mmcad-mesh lod: ratio must be in (0.0, 1.0] (got {r})"
                    ));
                }
                sorted.push(r);
            }
            sorted.sort_by(|a, b| b.total_cmp(a));
            sorted
                .into_iter()
                .map(|r| ((source_tris as f64) * r).round().max(1.0) as usize)
                .collect()
        }
        LodTargetSpec::Targets(targets) => {
            if targets.is_empty() {
                return Err("mmcad-mesh lod: at least one target triangle count is required".to_string());
            }
            let mut sorted = Vec::with_capacity(targets.len());
            for &t in targets {
                if t == 0 {
                    return Err("mmcad-mesh lod: target triangle count must be > 0".to_string());
                }
                sorted.push(t.min(source_tris));
            }
            sorted.sort_by(|a, b| b.cmp(a));
            sorted
        }
    };
    target_list.dedup();

    let mut levels = Vec::with_capacity(target_list.len() + usize::from(cfg.include_lod0));
    let mut prev_mesh = src.clone();
    let mut cum_quadric_err = 0.0f64;
    let mut next_idx = 0usize;

    let first_is_full = target_list.first().copied() == Some(source_tris);
    if cfg.include_lod0 && !first_is_full {
        let content_hash = mesh_content_hash(&src);
        levels.push(LodLevel {
            level: 0,
            mesh: src.clone(),
            input_tris: source_tris,
            output_tris: source_tris,
            output_verts: src.verts.len(),
            target_tris: source_tris,
            achieved_ratio: 1.0,
            max_quadric_error: 0.0,
            max_surface_error: 0.0,
            rms_surface_error: 0.0,
            manifold: src_diag.clone(),
            content_hash,
        });
        next_idx = 1;
    } else if !first_is_full {
        // Without LOD0, number decimated levels 1..=N matching standard asset conventions.
        next_idx = 1;
    }

    for target in target_list {
        if target >= source_tris && next_idx == 0 {
            let content_hash = mesh_content_hash(&src);
            levels.push(LodLevel {
                level: 0,
                mesh: src.clone(),
                input_tris: source_tris,
                output_tris: source_tris,
                output_verts: src.verts.len(),
                target_tris: source_tris,
                achieved_ratio: 1.0,
                max_quadric_error: 0.0,
                max_surface_error: 0.0,
                rms_surface_error: 0.0,
                manifold: src_diag.clone(),
                content_hash,
            });
            next_idx = 1;
            continue;
        }
        let mut dcfg = cfg.decimate_base.clone();
        dcfg.target_tris = Some(target);
        dcfg.ratio = None;
        let rep = decimate_mesh(&prev_mesh, &dcfg)?;
        cum_quadric_err = cum_quadric_err.max(rep.max_quadric_error);
        let (max_surf, rms_surf) = symmetric_surface_error(&src, &rep.mesh);
        let out_tris = rep.output_tris;
        let out_verts = rep.output_verts;
        let ratio = canon_f64(out_tris as f64 / source_tris as f64);
        levels.push(LodLevel {
            level: next_idx,
            mesh: rep.mesh.clone(),
            input_tris: source_tris,
            output_tris: out_tris,
            output_verts: out_verts,
            target_tris: target,
            achieved_ratio: ratio,
            max_quadric_error: canon_f64(cum_quadric_err),
            max_surface_error: canon_f64(max_surf),
            rms_surface_error: canon_f64(rms_surf),
            manifold: rep.after,
            content_hash: rep.content_hash,
        });
        prev_mesh = rep.mesh;
        next_idx += 1;
    }

    Ok(LodChainReport {
        source_verts,
        source_tris,
        levels,
    })
}

/// Generate a deterministic LOD chain for an [`IrScene`], decimating every unique mesh
/// per LOD level while preserving scene hierarchy, transforms, sockets, and metadata.
pub fn generate_scene_lods(
    scene: &IrScene,
    cfg: &LodConfig,
) -> Result<(Vec<(usize, IrScene)>, LodChainReport), String> {
    scene.validate()?;
    if scene.meshes.is_empty() {
        return Err("mmcad-mesh lod: scene contains no meshes".to_string());
    }
    let mut per_mesh_reports: Vec<LodChainReport> = Vec::with_capacity(scene.meshes.len());
    for m in &scene.meshes {
        per_mesh_reports.push(generate_lods(m, cfg)?);
    }
    let n_levels = per_mesh_reports[0].levels.len();
    let mut out_scenes: Vec<(usize, IrScene)> = Vec::with_capacity(n_levels);
    let mut combined_levels: Vec<LodLevel> = Vec::with_capacity(n_levels);
    let total_src_verts: usize = per_mesh_reports.iter().map(|r| r.source_verts).sum();
    let total_src_tris: usize = per_mesh_reports.iter().map(|r| r.source_tris).sum();

    for li in 0..n_levels {
        let level_idx = per_mesh_reports[0].levels[li].level;
        let mut s = scene.clone();
        let mut sum_out_tris = 0usize;
        let mut sum_out_verts = 0usize;
        let mut sum_target_tris = 0usize;
        let mut max_q = 0.0f64;
        let mut max_s = 0.0f64;
        let mut max_rms = 0.0f64;
        let mut all_wt = true;
        let mut all_mf = true;
        let mut all_cw = true;
        let mut all_out = true;
        let mut sum_b = 0usize;
        let mut sum_nm = 0usize;
        let mut sum_nmv = 0usize;
        let mut sum_deg = 0usize;
        let mut sum_dup = 0usize;
        let mut sum_shells = 0usize;
        let mut sum_vol = 0.0f64;
        let mut sum_area = 0.0f64;

        for (mi, rep) in per_mesh_reports.iter().enumerate() {
            let lv = &rep.levels[li];
            s.meshes[mi] = lv.mesh.clone();
            sum_out_tris += lv.output_tris;
            sum_out_verts += lv.output_verts;
            sum_target_tris += lv.target_tris;
            max_q = max_q.max(lv.max_quadric_error);
            max_s = max_s.max(lv.max_surface_error);
            max_rms = max_rms.max(lv.rms_surface_error);
            all_wt &= lv.manifold.watertight;
            all_mf &= lv.manifold.manifold;
            all_cw &= lv.manifold.consistent_winding;
            all_out &= lv.manifold.outward_oriented;
            sum_b += lv.manifold.boundary_edges;
            sum_nm += lv.manifold.non_manifold_edges;
            sum_nmv += lv.manifold.non_manifold_verts;
            sum_deg += lv.manifold.degenerate_faces;
            sum_dup += lv.manifold.duplicate_faces;
            sum_shells += lv.manifold.shells;
            sum_vol += lv.manifold.signed_volume;
            sum_area += lv.manifold.surface_area;
        }
        let hash = crate::math::scene_content_hash(&s);
        let mut agg = per_mesh_reports[0].levels[li].manifold.clone();
        agg.verts = sum_out_verts;
        agg.faces = sum_out_tris;
        agg.tris = sum_out_tris;
        agg.boundary_edges = sum_b;
        agg.non_manifold_edges = sum_nm;
        agg.non_manifold_verts = sum_nmv;
        agg.degenerate_faces = sum_deg;
        agg.duplicate_faces = sum_dup;
        agg.shells = sum_shells;
        agg.signed_volume = canon_f64(sum_vol);
        agg.surface_area = canon_f64(sum_area);
        agg.watertight = all_wt;
        agg.manifold = all_mf;
        agg.consistent_winding = all_cw;
        agg.outward_oriented = all_out;

        combined_levels.push(LodLevel {
            level: level_idx,
            mesh: s.meshes[0].clone(),
            input_tris: total_src_tris,
            output_tris: sum_out_tris,
            output_verts: sum_out_verts,
            target_tris: sum_target_tris,
            achieved_ratio: canon_f64(sum_out_tris as f64 / total_src_tris.max(1) as f64),
            max_quadric_error: canon_f64(max_q),
            max_surface_error: canon_f64(max_s),
            rms_surface_error: canon_f64(max_rms),
            manifold: agg,
            content_hash: hash,
        });
        out_scenes.push((level_idx, s));
    }

    Ok((
        out_scenes,
        LodChainReport {
            source_verts: total_src_verts,
            source_tris: total_src_tris,
            levels: combined_levels,
        },
    ))
}

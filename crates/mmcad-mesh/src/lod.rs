//! Deterministic multi-level LOD chain generation over `mmcad_ir::IrMesh` and `IrScene`.

use crate::acd::flatten_scene_to_mesh;
use crate::bvh::symmetric_surface_error;
use crate::decimate::{decimate_mesh, DecimateConfig};
use crate::math::{canon_f64, mesh_content_hash, scene_content_hash};
use crate::topology::{analyze_manifold, triangulate_ir_mesh, ManifoldDiagnostics};
use mmcad_ir::{IrMesh, IrScene, IrTransform};

/// Target specification for a single LOD level.
#[derive(Debug, Clone, PartialEq)]
pub enum LodTargetSpec {
    /// Target ratios in `(0.0, 1.0]` relative to source triangle count.
    Ratios(Vec<f64>),
    /// Explicit target triangle counts (`> 0`).
    Targets(Vec<usize>),
}

/// Configuration for [`generate_lods`] and [`generate_scene_lods`].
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

#[derive(Debug, Clone, Copy)]
enum SceneLodStep {
    Full,
    Ratio(f64),
    TargetSceneTris(usize),
}

fn build_lod_schedule(
    total_src_tris: usize,
    cfg: &LodConfig,
) -> Result<Vec<(usize, SceneLodStep)>, String> {
    let mut schedule: Vec<(usize, SceneLodStep)> = Vec::new();
    match &cfg.levels {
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
            sorted.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
            let first_is_full = (sorted[0] - 1.0).abs() <= 1e-12;
            if first_is_full {
                schedule.push((0, SceneLodStep::Full));
                for (k, &r) in sorted[1..].iter().enumerate() {
                    schedule.push((k + 1, SceneLodStep::Ratio(r)));
                }
            } else {
                if cfg.include_lod0 {
                    schedule.push((0, SceneLodStep::Full));
                }
                for (k, r) in sorted.into_iter().enumerate() {
                    schedule.push((k + 1, SceneLodStep::Ratio(r)));
                }
            }
        }
        LodTargetSpec::Targets(targets) => {
            if targets.is_empty() {
                return Err(
                    "mmcad-mesh lod: at least one target triangle count is required".to_string(),
                );
            }
            let mut sorted = Vec::with_capacity(targets.len());
            for &t in targets {
                if t == 0 {
                    return Err("mmcad-mesh lod: target triangle count must be > 0".to_string());
                }
                sorted.push(t.min(total_src_tris));
            }
            sorted.sort_by(|a, b| b.cmp(a));
            sorted.dedup();
            let first_is_full = sorted[0] >= total_src_tris;
            if first_is_full {
                schedule.push((0, SceneLodStep::Full));
                for (k, &t) in sorted[1..].iter().enumerate() {
                    schedule.push((k + 1, SceneLodStep::TargetSceneTris(t)));
                }
            } else {
                if cfg.include_lod0 {
                    schedule.push((0, SceneLodStep::Full));
                }
                for (k, t) in sorted.into_iter().enumerate() {
                    schedule.push((k + 1, SceneLodStep::TargetSceneTris(t)));
                }
            }
        }
    }
    Ok(schedule)
}

fn generate_mesh_lods_aligned(
    source: &IrMesh,
    schedule: &[(usize, usize)],
    decimate_base: &DecimateConfig,
) -> Result<LodChainReport, String> {
    source.validate()?;
    let src = triangulate_ir_mesh(source);
    let src_diag = analyze_manifold(&src);
    let source_verts = src.verts.len();
    let source_tris = src_diag.tris;
    let mut levels = Vec::with_capacity(schedule.len());

    if source_tris == 0 {
        let empty_hash = mesh_content_hash(&src);
        for &(level_idx, target) in schedule {
            levels.push(LodLevel {
                level: level_idx,
                mesh: src.clone(),
                input_tris: 0,
                output_tris: 0,
                output_verts: src.verts.len(),
                target_tris: target,
                achieved_ratio: 0.0,
                max_quadric_error: 0.0,
                max_surface_error: 0.0,
                rms_surface_error: 0.0,
                manifold: src_diag.clone(),
                content_hash: empty_hash.clone(),
            });
        }
        return Ok(LodChainReport {
            source_verts,
            source_tris: 0,
            levels,
        });
    }

    let mut prev_mesh = src.clone();
    let mut prev_tris = source_tris;
    let mut prev_diag = src_diag;
    let mut prev_hash = mesh_content_hash(&src);
    let mut cum_quadric_err = 0.0f64;
    let mut cur_max_surf = 0.0f64;
    let mut cur_rms_surf = 0.0f64;

    for &(level_idx, raw_target) in schedule {
        let target = raw_target.max(1).min(source_tris);
        let effective_target = target.min(prev_tris);
        if effective_target >= prev_tris {
            // Either LOD0 full detail or this mesh already hit its coarsest floor: carry forward.
            levels.push(LodLevel {
                level: level_idx,
                mesh: prev_mesh.clone(),
                input_tris: source_tris,
                output_tris: prev_tris,
                output_verts: prev_mesh.verts.len(),
                target_tris: target,
                achieved_ratio: canon_f64(prev_tris as f64 / source_tris as f64),
                max_quadric_error: canon_f64(cum_quadric_err),
                max_surface_error: canon_f64(cur_max_surf),
                rms_surface_error: canon_f64(cur_rms_surf),
                manifold: prev_diag.clone(),
                content_hash: prev_hash.clone(),
            });
            continue;
        }
        let mut dcfg = decimate_base.clone();
        dcfg.target_tris = Some(effective_target);
        dcfg.ratio = None;
        let rep = decimate_mesh(&prev_mesh, &dcfg)?;
        cum_quadric_err = cum_quadric_err.max(rep.max_quadric_error);
        let (max_surf, rms_surf) = symmetric_surface_error(&src, &rep.mesh);
        cur_max_surf = max_surf;
        cur_rms_surf = rms_surf;
        prev_tris = rep.output_tris;
        prev_diag = rep.after.clone();
        prev_hash = rep.content_hash.clone();
        prev_mesh = rep.mesh.clone();
        levels.push(LodLevel {
            level: level_idx,
            mesh: prev_mesh.clone(),
            input_tris: source_tris,
            output_tris: prev_tris,
            output_verts: rep.output_verts,
            target_tris: target,
            achieved_ratio: canon_f64(prev_tris as f64 / source_tris as f64),
            max_quadric_error: canon_f64(cum_quadric_err),
            max_surface_error: canon_f64(cur_max_surf),
            rms_surface_error: canon_f64(cur_rms_surf),
            manifold: prev_diag.clone(),
            content_hash: prev_hash.clone(),
        });
    }

    Ok(LodChainReport {
        source_verts,
        source_tris,
        levels,
    })
}

/// Generate a deterministic multi-level LOD chain from a single source [`IrMesh`].
/// Levels are generated progressively (`prev -> next`) and measured against the source
/// mesh via BVH symmetric surface deviation.
pub fn generate_lods(source: &IrMesh, cfg: &LodConfig) -> Result<LodChainReport, String> {
    source.validate()?;
    let source_tris = source.triangle_count();
    if source_tris == 0 {
        return Err("mmcad-mesh lod: source mesh contains no triangles".to_string());
    }
    let steps = build_lod_schedule(source_tris, cfg)?;
    let mesh_sched: Vec<(usize, usize)> = steps
        .into_iter()
        .map(|(li, step)| {
            let t = match step {
                SceneLodStep::Full => source_tris,
                SceneLodStep::Ratio(r) => ((source_tris as f64) * r).round().max(1.0) as usize,
                SceneLodStep::TargetSceneTris(t) => t,
            };
            (li, t)
        })
        .collect();
    generate_mesh_lods_aligned(source, &mesh_sched, &cfg.decimate_base)
}

/// Generate a deterministic LOD chain for an [`IrScene`] using a uniform scene-wide level
/// schedule across all meshes so mixed triangle counts never panic or misalign level indices.
pub fn generate_scene_lods(
    scene: &IrScene,
    cfg: &LodConfig,
) -> Result<(Vec<(usize, IrScene)>, LodChainReport), String> {
    scene.validate()?;
    if scene.meshes.is_empty() {
        return Err("mmcad-mesh lod: scene contains no meshes".to_string());
    }
    let mesh_tris: Vec<usize> = scene.meshes.iter().map(IrMesh::triangle_count).collect();
    let total_mesh_tris: usize = mesh_tris.iter().sum();
    if total_mesh_tris == 0 {
        return Err("mmcad-mesh lod: scene contains no triangles".to_string());
    }

    let steps = build_lod_schedule(total_mesh_tris, cfg)?;
    let n_levels = steps.len();
    let mut per_mesh_reports: Vec<LodChainReport> = Vec::with_capacity(scene.meshes.len());
    for (mi, m) in scene.meshes.iter().enumerate() {
        let m_tris = mesh_tris[mi];
        let mesh_sched: Vec<(usize, usize)> = steps
            .iter()
            .map(|&(li, step)| {
                let target = if m_tris == 0 {
                    0
                } else {
                    match step {
                        SceneLodStep::Full => m_tris,
                        SceneLodStep::Ratio(r) => ((m_tris as f64) * r).round().max(1.0) as usize,
                        SceneLodStep::TargetSceneTris(t) => {
                            let frac = m_tris as f64 / total_mesh_tris as f64;
                            ((t as f64) * frac).round().max(1.0) as usize
                        }
                    }
                };
                (li, target)
            })
            .collect();
        per_mesh_reports.push(generate_mesh_lods_aligned(m, &mesh_sched, &cfg.decimate_base)?);
    }

    let is_single_identity = scene.meshes.len() == 1
        && scene.nodes.len() == 1
        && scene.nodes[0].mesh_index == Some(0)
        && scene.nodes[0].parent.is_none()
        && scene.nodes[0].transform == IrTransform::default();

    let total_src_verts: usize = if is_single_identity {
        per_mesh_reports[0].source_verts
    } else {
        scene
            .nodes
            .iter()
            .filter_map(|n| n.mesh_index.map(|mi| per_mesh_reports[mi].source_verts))
            .sum()
    };
    let total_src_tris: usize = if is_single_identity {
        per_mesh_reports[0].source_tris
    } else {
        scene
            .nodes
            .iter()
            .filter_map(|n| n.mesh_index.map(|mi| per_mesh_reports[mi].source_tris))
            .sum()
    };

    let mut out_scenes: Vec<(usize, IrScene)> = Vec::with_capacity(n_levels);
    let mut combined_levels: Vec<LodLevel> = Vec::with_capacity(n_levels);

    for (li, &(level_idx, _)) in steps.iter().enumerate() {
        let mut s = scene.clone();
        let mut max_q = 0.0f64;
        let mut max_s = 0.0f64;
        let mut max_rms = 0.0f64;
        let mut all_wt = true;
        let mut all_mf = true;
        let mut sum_target_tris = 0usize;

        for (mi, rep) in per_mesh_reports.iter().enumerate() {
            let lv = &rep.levels[li];
            s.meshes[mi] = lv.mesh.clone();
            max_q = max_q.max(lv.max_quadric_error);
            max_s = max_s.max(lv.max_surface_error);
            max_rms = max_rms.max(lv.rms_surface_error);
            all_wt &= lv.manifold.watertight;
            all_mf &= lv.manifold.manifold;
        }
        let mut sum_out_tris = 0usize;
        let mut sum_out_verts = 0usize;
        for node in &s.nodes {
            if let Some(mi) = node.mesh_index {
                let lv = &per_mesh_reports[mi].levels[li];
                sum_out_tris += lv.output_tris;
                sum_out_verts += lv.output_verts;
                sum_target_tris += lv.target_tris;
            }
        }
        let mut agg = if is_single_identity {
            per_mesh_reports[0].levels[li].manifold.clone()
        } else {
            analyze_manifold(&flatten_scene_to_mesh(&s))
        };
        agg.watertight &= all_wt;
        agg.manifold &= all_mf;
        let hash = scene_content_hash(&s);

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

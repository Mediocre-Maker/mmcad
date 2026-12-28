//! Spatial procedural shading, guaranteed non-overlapping UV atlas generation,
//! and pure-Rust embedded PNG `baseColorTexture` baking (Principle 6).
//!
//! Strictly deterministic (`Native == WASM`):
//! - Uses `crate::det_math` and `crate::nature` exclusively.
//! - Normalizes `-0.0` via `canon_f32` / `canon_f64`.
//! - Uses deterministic `Vec` / `BTreeMap` / `BTreeSet` ordering.

use crate::det_math::{self, canon_f32, canon_f64, PI};
use crate::math::Vec3;
use crate::mesh::{Face, Material, PolyMesh};
use crate::nature::{canon_vec3, fbm_3d, ridged_3d};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::{BTreeMap, VecDeque};

/// Procedural spatial shading mode evaluated at surface 3D coordinates `(pos, normal)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShadeMode {
    Strata,
    Bark,
    Canopy,
    Foliage,
    Noise,
    Steel,
    Wood,
    Bronze,
    Stone,
}

impl ShadeMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "strata" | "rock" => Ok(Self::Strata),
            "bark" | "trunk" => Ok(Self::Bark),
            "canopy" | "pad" | "leaves" => Ok(Self::Canopy),
            "foliage" | "tufts" | "grass" | "moss" => Ok(Self::Foliage),
            "noise" | "fbm" | "mottle" => Ok(Self::Noise),
            "steel" | "damascus" | "forged_steel" | "brushed_steel" | "iron" | "blade" => {
                Ok(Self::Steel)
            }
            "wood" | "hardwood" | "timber" | "shaft" => Ok(Self::Wood),
            "bronze" | "gold" | "brass" | "gilded" | "copper" => Ok(Self::Bronze),
            "stone" | "carved_stone" | "masonry" | "ashlar" | "granite" => Ok(Self::Stone),
            other => Err(format!(
                "unknown shade mode '{other}' (supported: strata, bark, canopy, foliage, noise, steel, wood, bronze, stone)"
            )),
        }
    }
}

/// Declarative procedural surface shader attached to a `Material`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialShader {
    pub mode: ShadeMode,
    /// Primary sRGB color `[0..1]` (typically dark/shadow/low tone).
    pub base_color: [f32; 3],
    /// Secondary sRGB color `[0..1]` (typically light/sunlit/high tone).
    pub accent_color: [f32; 3],
    pub freq: f64,
    pub warp: f64,
    pub seed: u64,
    pub z_range: [f64; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay_color: Option<[f32; 3]>,
    #[serde(default)]
    pub overlay_min_nz: f64,
    #[serde(default)]
    pub overlay_blend: f64,
    #[serde(default)]
    pub overlay_noise: f64,
    /// Deterministic topological dihedral ridge/crevice accent strength (`0.0..=1.0`).
    #[serde(default)]
    pub edge_accent: f64,
}

impl SpatialShader {
    pub fn new(
        mode: ShadeMode,
        base_color: [f32; 3],
        accent_color: [f32; 3],
        freq: f64,
        warp: f64,
        seed: u64,
    ) -> Self {
        let edge_accent = match mode {
            ShadeMode::Steel | ShadeMode::Bronze => 0.34,
            ShadeMode::Stone => 0.28,
            ShadeMode::Wood => 0.14,
            _ => 0.0,
        };
        Self {
            mode,
            base_color,
            accent_color,
            freq: freq.abs().max(1e-3),
            warp,
            seed,
            z_range: [0.0, 1.0],
            overlay_color: None,
            overlay_min_nz: 0.55,
            overlay_blend: 0.18,
            overlay_noise: 0.16,
            edge_accent,
        }
    }
}

/// Pre-baked RGBA/RGB PNG texture attached to a `PolyMesh` for glTF 2.0 `baseColorTexture` export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BakedTexture {
    pub width: u32,
    pub height: u32,
    pub png_bytes: Vec<u8>,
    pub metallic: f32,
    pub roughness: f32,
}

/// Diagnostic summary returned by `bake_mesh_texture`.
#[derive(Debug, Clone, Serialize)]
pub struct BakeStats {
    pub tex_size: u32,
    pub charts: usize,
    pub tris: usize,
    pub png_bytes: usize,
    pub inverted_tris: usize,
    pub degenerate_tris: usize,
    pub overlapping_charts: usize,
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f64) -> [f32; 3] {
    let f = t.clamp(0.0, 1.0) as f32;
    [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
    ]
}

#[inline]
fn smoothstep_range(edge0: f64, edge1: f64, x: f64) -> f64 {
    let span = (edge1 - edge0).max(1e-6);
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Compute deterministic signed convex-ridge (`> 0`) / concave-crevice (`< 0`) weights in `[-1, 1]`
/// per vertex from topological dihedral angles at position-welded vertices.
pub fn compute_vertex_ridge_cavity(mesh: &PolyMesh) -> Vec<f64> {
    let nv = mesh.verts.len();
    let nf = mesh.faces.len();
    if nv == 0 || nf == 0 {
        return vec![0.0; nv];
    }
    let (welded_pos, v_to_w) = mesh.welded_position_map(1e-8);
    let nw = welded_pos.len();
    let mut edge_faces: BTreeMap<(usize, usize), SmallVec<[usize; 2]>> = BTreeMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        let k = f.verts.len();
        for i in 0..k {
            let wu = v_to_w[f.verts[i]];
            let wv = v_to_w[f.verts[(i + 1) % k]];
            if wu != wv {
                let ek = if wu < wv { (wu, wv) } else { (wv, wu) };
                edge_faces.entry(ek).or_default().push(fi);
            }
        }
    }
    let fnrm: Vec<Vec3> = (0..nf).map(|fi| mesh.face_normal(fi)).collect();
    let fc: Vec<Vec3> = (0..nf).map(|fi| mesh.face_centroid(fi)).collect();

    // Accumulate signed dihedral scores above smooth-barrel threshold (~20 deg = 0.35 rad)
    let mut pos_sum = vec![0.0f64; nw];
    let mut pos_max = vec![0.0f64; nw];
    let mut pos_cnt = vec![0u32; nw];
    let mut neg_sum = vec![0.0f64; nw];
    let mut neg_min = vec![0.0f64; nw];
    let mut neg_cnt = vec![0u32; nw];

    for (&(wu, wv), inc) in &edge_faces {
        if inc.len() != 2 {
            continue;
        }
        let (f0, f1) = (inc[0], inc[1]);
        if fnrm[f0].len_sq() < 0.5 || fnrm[f1].len_sq() < 0.5 {
            continue;
        }
        let dot = fnrm[f0].dot(fnrm[f1]).clamp(-1.0, 1.0);
        let ang = det_math::acos(dot);
        if ang <= 0.35 {
            continue;
        }
        let s = (fnrm[f0] - fnrm[f1]).dot(fc[f0] - fc[f1]);
        if s.abs() <= 1e-12 {
            continue;
        }
        let mag = ((ang - 0.30) / (0.5 * PI - 0.30)).clamp(0.0, 1.15);
        if s > 0.0 {
            for w in [wu, wv] {
                pos_sum[w] += mag;
                pos_max[w] = pos_max[w].max(mag);
                pos_cnt[w] += 1;
            }
        } else {
            let neg = -mag;
            for w in [wu, wv] {
                neg_sum[w] += neg;
                neg_min[w] = neg_min[w].min(neg);
                neg_cnt[w] += 1;
            }
        }
    }

    let mut w_val = vec![0.0f64; nw];
    for w in 0..nw {
        let p = if pos_cnt[w] > 0 {
            0.55 * pos_max[w] + 0.45 * (pos_sum[w] / pos_cnt[w] as f64)
        } else {
            0.0
        };
        let n = if neg_cnt[w] > 0 {
            0.55 * neg_min[w] + 0.45 * (neg_sum[w] / neg_cnt[w] as f64)
        } else {
            0.0
        };
        w_val[w] = canon_f64((p + n).clamp(-1.0, 1.0));
    }

    (0..nv).map(|vi| w_val[v_to_w[vi]]).collect()
}

/// Evaluate a `SpatialShader` at 3D point `p` and outward unit normal `n`, returning sRGB `[0..1]^3`.
pub fn eval_spatial_shader(sh: &SpatialShader, p: Vec3, n: Vec3) -> [f32; 3] {
    eval_spatial_shader_with_ridge(sh, p, n, 0.0)
}

/// Evaluate a `SpatialShader` at 3D point `p`, unit normal `n`, and topological `ridge_cavity` weight
/// in `[-1, 1]` (convex bevel ridges `> 0`, concave crevices `< 0`), returning sRGB `[0..1]^3`.
pub fn eval_spatial_shader_with_ridge(
    sh: &SpatialShader,
    p: Vec3,
    n: Vec3,
    ridge_cavity: f64,
) -> [f32; 3] {
    let mut rgb = match sh.mode {
        ShadeMode::Strata => {
            let w = sh.warp * fbm_3d(p * (sh.freq * 0.42), 3, 2.05, 0.5, sh.seed ^ 0x1A2B);
            let band = 0.5
                + 0.5
                    * det_math::sin(
                        p.z * sh.freq * (2.0 * PI) + w,
                    );
            let fine = 0.5 + 0.5 * fbm_3d(p * (sh.freq * 2.4), 3, 2.05, 0.5, sh.seed ^ 0x3C4D);
            let t = (band * 0.76 + fine * 0.24).clamp(0.0, 1.0);
            lerp_rgb(sh.base_color, sh.accent_color, t)
        }
        ShadeMode::Bark => {
            let p_cyl = Vec3::new(p.x * 2.6, p.y * 2.6, p.z * 0.48);
            let furrow = 0.5 + 0.5 * ridged_3d(p_cyl * sh.freq, 3, 2.1, 0.52, sh.seed ^ 0x5E6F);
            let grain = 0.5 + 0.5 * fbm_3d(p * (sh.freq * 1.4), 2, 2.0, 0.5, sh.seed ^ 0x7A8B);
            let t = (furrow * 0.72 + grain * 0.28).clamp(0.0, 1.0);
            lerp_rgb(sh.base_color, sh.accent_color, t)
        }
        ShadeMode::Canopy => {
            let z_span = (sh.z_range[1] - sh.z_range[0]).max(1e-4);
            let z_norm = ((p.z - sh.z_range[0]) / z_span).clamp(0.0, 1.0);
            let sun = (0.5 + 0.5 * n.z).clamp(0.0, 1.0);
            let mottle = 0.5 + 0.5 * fbm_3d(p * (sh.freq * 1.3), 3, 2.05, 0.5, sh.seed ^ 0x9C0D);
            let t = (sun * 0.52 + z_norm * 0.26 + mottle * 0.22).clamp(0.0, 1.0);
            lerp_rgb(sh.base_color, sh.accent_color, t)
        }
        ShadeMode::Foliage => {
            let z_span = (sh.z_range[1] - sh.z_range[0]).max(1e-4);
            let z_norm = ((p.z - sh.z_range[0]) / z_span).clamp(0.0, 1.0);
            let up = (0.5 + 0.5 * n.z).clamp(0.0, 1.0);
            let mottle = 0.5 + 0.5 * fbm_3d(p * (sh.freq * 1.8), 3, 2.05, 0.5, sh.seed ^ 0xB1C2);
            let t = (z_norm * 0.45 + up * 0.25 + mottle * 0.30).clamp(0.0, 1.0);
            lerp_rgb(sh.base_color, sh.accent_color, t)
        }
        ShadeMode::Noise => {
            let m = 0.5 + 0.5 * fbm_3d(p * sh.freq, 3, 2.05, 0.5, sh.seed ^ 0xD3E4);
            lerp_rgb(sh.base_color, sh.accent_color, m)
        }
        ShadeMode::Steel => {
            let warp_v = sh.warp
                * fbm_3d(
                    Vec3::new(p.x * 1.1, p.y * 1.1, p.z * 0.8) * (sh.freq * 0.45),
                    3,
                    2.05,
                    0.5,
                    sh.seed ^ 0x2468,
                );
            let damascus = 0.5
                + 0.5
                    * det_math::sin(
                        (p.x * 3.1 + p.y * 1.7 + p.z * 2.3) * sh.freq + warp_v * 3.6,
                    );
            let brush_p = Vec3::new(p.x * 6.5, p.y * 6.5, p.z * 0.65);
            let brush = 0.5 + 0.5 * fbm_3d(brush_p * sh.freq, 2, 2.1, 0.5, sh.seed ^ 0x468A);
            let forged_fold = 0.5
                + 0.5
                    * ridged_3d(
                        p * (sh.freq * 0.85) + Vec3::splat(warp_v * 0.45),
                        3,
                        2.05,
                        0.5,
                        sh.seed ^ 0x1357,
                    );
            let raw_t = (damascus * 0.52 + brush * 0.24 + forged_fold * 0.24).clamp(0.0, 1.0);
            let t = (raw_t * raw_t * (3.0 - 2.0 * raw_t)).clamp(0.0, 1.0);
            lerp_rgb(sh.base_color, sh.accent_color, t)
        }
        ShadeMode::Wood => {
            let p_grain = Vec3::new(p.x * 5.2, p.y * 5.2, p.z * 0.32);
            let w = sh.warp * 0.45 * fbm_3d(p_grain * (sh.freq * 0.55), 3, 2.0, 0.5, sh.seed ^ 0x5E6F);
            let r_cyl = det_math::hypot(p.x, p.y);
            let rings =
                0.5 + 0.5 * det_math::sin((r_cyl * 4.5 + p.x * 1.3 + w) * sh.freq * 2.2);
            let fiber = 0.5 + 0.5 * fbm_3d(p_grain * (sh.freq * 1.8), 3, 2.1, 0.5, sh.seed ^ 0x7A8B);
            let t = (rings * 0.54 + fiber * 0.46).clamp(0.0, 1.0);
            lerp_rgb(sh.base_color, sh.accent_color, t)
        }
        ShadeMode::Bronze => {
            let peen = 0.5 + 0.5 * ridged_3d(p * (sh.freq * 1.6), 3, 2.05, 0.52, sh.seed ^ 0x9E37);
            let sheen = 0.5 + 0.5 * fbm_3d(p * (sh.freq * 0.65), 3, 2.0, 0.5, sh.seed ^ 0xB529);
            let dir_grad = (0.5 + 0.3 * n.z + 0.2 * n.x).clamp(0.0, 1.0);
            let t = (peen * 0.36 + sheen * 0.42 + dir_grad * 0.22).clamp(0.0, 1.0);
            lerp_rgb(sh.base_color, sh.accent_color, t)
        }
        ShadeMode::Stone => {
            let warp_s = sh.warp * 0.5 * fbm_3d(p * (sh.freq * 0.6), 2, 2.0, 0.5, sh.seed ^ 0x3A1F);
            let block = 0.5 + 0.5 * det_math::sin(p.z * sh.freq * 1.8 + warp_s);
            let vein = 0.5 + 0.5 * ridged_3d(p * (sh.freq * 1.25), 3, 2.1, 0.5, sh.seed ^ 0x5C3D);
            let speck = 0.5 + 0.5 * fbm_3d(p * (sh.freq * 4.2), 2, 2.0, 0.5, sh.seed ^ 0x7E5B);
            let t = (block * 0.30 + vein * 0.42 + speck * 0.28).clamp(0.0, 1.0);
            lerp_rgb(sh.base_color, sh.accent_color, t)
        }
    };

    if let Some(ov) = sh.overlay_color {
        let n_jit = sh.overlay_noise * fbm_3d(p * (sh.freq.max(0.8) * 1.4), 3, 2.05, 0.5, sh.seed ^ 0x55AA_33CC);
        let half_b = 0.5 * sh.overlay_blend.max(0.02);
        let mask = smoothstep_range(
            sh.overlay_min_nz - half_b,
            sh.overlay_min_nz + half_b,
            n.z + n_jit,
        );
        if mask > 0.0 {
            let moss_mottle = 0.88 + 0.24 * (0.5 + 0.5 * fbm_3d(p * 3.1, 2, 2.0, 0.5, sh.seed ^ 0x7788));
            let ov_var = [
                (ov[0] * moss_mottle as f32).clamp(0.0, 1.0),
                (ov[1] * moss_mottle as f32).clamp(0.0, 1.0),
                (ov[2] * moss_mottle as f32).clamp(0.0, 1.0),
            ];
            rgb = lerp_rgb(rgb, ov_var, mask);
        }
    }

    let edge_sig = (sh.edge_accent * ridge_cavity).clamp(-0.85, 0.85);
    if edge_sig > 0.005 {
        match sh.mode {
            ShadeMode::Steel => {
                let hi = [
                    (rgb[0] + 0.22).min(0.84),
                    (rgb[1] + 0.23).min(0.87),
                    (rgb[2] + 0.25).min(0.90),
                ];
                rgb = lerp_rgb(rgb, hi, edge_sig);
            }
            _ => {
                let hi = match sh.mode {
                    ShadeMode::Bronze => [0.99f32, 0.89, 0.58],
                    ShadeMode::Wood => [0.72, 0.52, 0.32],
                    ShadeMode::Stone => [0.82, 0.81, 0.78],
                    _ => [0.96, 0.97, 0.99],
                };
                rgb = lerp_rgb(rgb, hi, edge_sig);
            }
        }
    } else if edge_sig < -0.005 {
        let cav = (-edge_sig).clamp(0.0, 0.80);
        let lo = match sh.mode {
            ShadeMode::Bronze => [0.16f32, 0.14, 0.09],
            ShadeMode::Steel => [0.12, 0.14, 0.18],
            ShadeMode::Stone => [0.14, 0.14, 0.15],
            _ => [0.12, 0.09, 0.06],
        };
        rgb = lerp_rgb(rgb, lo, cav);
    }

    [
        canon_f32(rgb[0].clamp(0.0, 1.0)),
        canon_f32(rgb[1].clamp(0.0, 1.0)),
        canon_f32(rgb[2].clamp(0.0, 1.0)),
    ]
}

/// Assign a procedural `SpatialShader` across all faces (or matching `tag_filter`), preserving
/// a single clean PBR material slot per shader assignment for multi-material glTF export.
pub fn apply_spatial_shader(
    mesh: &mut PolyMesh,
    name: &str,
    mut shader: SpatialShader,
    metallic: f32,
    roughness: f32,
    tag_filter: Option<&str>,
) {
    let bb = mesh.aabb();
    if bb.is_valid() {
        shader.z_range = [canon_f64(bb.min.z), canon_f64(bb.max.z.max(bb.min.z + 1e-4))];
    }
    mesh.baked_texture = None;
    let m = canon_f32(metallic.clamp(0.0, 1.0));
    let r = canon_f32(roughness.clamp(0.0, 1.0));
    let rep = lerp_rgb(shader.base_color, shader.accent_color, 0.5);
    let mat = Material {
        name: name.to_string(),
        color: [
            canon_f32(rep[0].clamp(0.0, 1.0)),
            canon_f32(rep[1].clamp(0.0, 1.0)),
            canon_f32(rep[2].clamp(0.0, 1.0)),
            1.0,
        ],
        metallic: m,
        roughness: r,
        shader: Some(shader),
        extras: Vec::new(),
    };

    if tag_filter.is_none() {
        mesh.materials = vec![mat];
        for f in &mut mesh.faces {
            f.mat_id = 0;
        }
    } else {
        mesh.assign_material(mat, tag_filter);
    }
}

/// Layer a slope/normal-driven surface overlay (e.g. moss or snow) onto all existing materials.
pub fn apply_slope_overlay(
    mesh: &mut PolyMesh,
    overlay_color: [f32; 3],
    min_nz: f64,
    blend: f64,
    noise: f64,
    seed: u64,
) {
    mesh.baked_texture = None;
    if mesh.materials.is_empty() {
        mesh.materials.push(Material::default());
    }
    let ov = [
        canon_f32(overlay_color[0].clamp(0.0, 1.0)),
        canon_f32(overlay_color[1].clamp(0.0, 1.0)),
        canon_f32(overlay_color[2].clamp(0.0, 1.0)),
    ];
    for mat in &mut mesh.materials {
        let mut sh = mat.shader.take().unwrap_or_else(|| {
            let c = [mat.color[0], mat.color[1], mat.color[2]];
            SpatialShader::new(ShadeMode::Noise, c, c, 1.5, 0.5, seed)
        });
        sh.overlay_color = Some(ov);
        sh.overlay_min_nz = min_nz;
        sh.overlay_blend = blend.max(0.01);
        sh.overlay_noise = noise;
        mat.shader = Some(sh);
    }
}

// ---------------------------------------------------------------------------
// Non-Overlapping UV Atlas + Pure-Rust PNG Texture Baking
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct BakeChart {
    faces: Vec<usize>,
    face_local_verts: Vec<Vec<usize>>,
    uvs: Vec<[f64; 2]>,
    w: f64,
    h: f64,
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn segs_strictly_cross_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2], eps: f64) -> bool {
    let d1 = cross2(a, b, c);
    let d2 = cross2(a, b, d);
    let d3 = cross2(c, d, a);
    let d4 = cross2(c, d, b);
    ((d1 > eps && d2 < -eps) || (d1 < -eps && d2 > eps))
        && ((d3 > eps && d4 < -eps) || (d3 < -eps && d4 > eps))
}

#[inline]
fn pt_strictly_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2], eps: f64) -> bool {
    let c1 = cross2(a, b, p);
    let c2 = cross2(b, c, p);
    let c3 = cross2(c, a, p);
    c1 > eps && c2 > eps && c3 > eps
}

fn tris_2d_overlap(t1: [[f64; 2]; 3], t2: [[f64; 2]; 3], v1: [usize; 3], v2: [usize; 3]) -> bool {
    let min1x = t1[0][0].min(t1[1][0]).min(t1[2][0]);
    let max1x = t1[0][0].max(t1[1][0]).max(t1[2][0]);
    let min1y = t1[0][1].min(t1[1][1]).min(t1[2][1]);
    let max1y = t1[0][1].max(t1[1][1]).max(t1[2][1]);
    let min2x = t2[0][0].min(t2[1][0]).min(t2[2][0]);
    let max2x = t2[0][0].max(t2[1][0]).max(t2[2][0]);
    let min2y = t2[0][1].min(t2[1][1]).min(t2[2][1]);
    let max2y = t2[0][1].max(t2[1][1]).max(t2[2][1]);
    if max1x <= min2x || max2x <= min1x || max1y <= min2y || max2y <= min1y {
        return false;
    }

    let mut shared = 0usize;
    let mut shared_vs = [0usize; 2];
    for &a in &v1 {
        if a == v2[0] || a == v2[1] || a == v2[2] {
            if shared < 2 {
                shared_vs[shared] = a;
            }
            shared += 1;
        }
    }
    let scale = (max1x - min1x).max(max1y - min1y).max(max2x - min2x).max(max2y - min2y).max(1e-9);
    let eps = 1e-9 * scale * scale;

    if shared == 2 {
        // Shared edge (s0, s1): opposite vertices must lie on opposite sides of the edge line
        let s0 = shared_vs[0];
        let s1 = shared_vs[1];
        let p0 = t1[v1.iter().position(|&x| x == s0).unwrap()];
        let p1 = t1[v1.iter().position(|&x| x == s1).unwrap()];
        let o1 = t1[v1.iter().position(|&x| x != s0 && x != s1).unwrap()];
        let o2 = t2[v2.iter().position(|&x| x != s0 && x != s1).unwrap()];
        let c1 = cross2(p0, p1, o1);
        let c2 = cross2(p0, p1, o2);
        return (c1 > eps && c2 > eps) || (c1 < -eps && c2 < -eps);
    }

    for i in 0..3 {
        let a = t1[i];
        let b = t1[(i + 1) % 3];
        for j in 0..3 {
            let c = t2[j];
            let d = t2[(j + 1) % 3];
            if v1[i] == v2[j] || v1[i] == v2[(j + 1) % 3] || v1[(i + 1) % 3] == v2[j] || v1[(i + 1) % 3] == v2[(j + 1) % 3] {
                continue;
            }
            if segs_strictly_cross_2d(a, b, c, d, eps) {
                return true;
            }
        }
    }
    for k in 0..3 {
        if !v2.contains(&v1[k]) && pt_strictly_in_tri_2d(t1[k], t2[0], t2[1], t2[2], eps) {
            return true;
        }
        if !v1.contains(&v2[k]) && pt_strictly_in_tri_2d(t2[k], t1[0], t1[1], t1[2], eps) {
            return true;
        }
    }
    false
}

fn orient_chart_obb(uvs: &mut [[f64; 2]]) -> (f64, f64) {
    let mut pts = uvs.to_vec();
    crate::det_math::sort_pts_2d(&mut pts);
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-11 && (a[1] - b[1]).abs() < 1e-11);

    let mut hull: Vec<[f64; 2]> = Vec::new();
    if pts.len() >= 3 {
        let mut lower = Vec::new();
        for &p in &pts {
            while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
                lower.pop();
            }
            lower.push(p);
        }
        let mut upper = Vec::new();
        for &p in pts.iter().rev() {
            while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
                upper.pop();
            }
            upper.push(p);
        }
        lower.pop();
        upper.pop();
        hull = lower;
        hull.extend(upper);
    }

    let test_pts: &[[f64; 2]] = if hull.len() >= 3 { &hull } else { uvs };
    let mut best_ang = 0.0f64;
    let mut best_area = f64::INFINITY;
    if hull.len() >= 3 {
        for i in 0..hull.len() {
            let a = hull[i];
            let b = hull[(i + 1) % hull.len()];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            if dx * dx + dy * dy < 1e-18 {
                continue;
            }
            let ang = det_math::atan2(-dy, dx);
            let (s, c) = det_math::sin_cos(ang);
            let (mut mu, mut xu) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut mv, mut xv) = (f64::INFINITY, f64::NEG_INFINITY);
            for &[u, v] in test_pts {
                let ru = u * c - v * s;
                let rv = u * s + v * c;
                mu = mu.min(ru);
                xu = xu.max(ru);
                mv = mv.min(rv);
                xv = xv.max(rv);
            }
            let area = (xu - mu) * (xv - mv);
            if area < best_area {
                best_area = area;
                best_ang = ang;
            }
        }
    }

    let (s, c) = det_math::sin_cos(best_ang);
    let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
    for uv in uvs.iter_mut() {
        let ru = uv[0] * c - uv[1] * s;
        let rv = uv[0] * s + uv[1] * c;
        uv[0] = ru;
        uv[1] = rv;
        min_u = min_u.min(ru);
        max_u = max_u.max(ru);
        min_v = min_v.min(rv);
        max_v = max_v.max(rv);
    }
    for uv in uvs.iter_mut() {
        uv[0] -= min_u;
        uv[1] -= min_v;
    }
    ((max_u - min_u).max(1e-7), (max_v - min_v).max(1e-7))
}

fn project_chart_if_valid(mesh: &PolyMesh, faces: &[usize]) -> Option<BakeChart> {
    let mut g2l = vec![usize::MAX; mesh.verts.len()];
    let mut l2g: Vec<usize> = Vec::new();
    let mut face_lv: Vec<Vec<usize>> = Vec::with_capacity(faces.len());
    let mut area_3d = 0.0f64;
    let mut avg_n = Vec3::ZERO;

    for &fi in faces {
        let a = mesh.face_area(fi);
        area_3d += a;
        avg_n += mesh.face_normal(fi) * a;
        let mut lv = Vec::with_capacity(3);
        for &gvi in &mesh.faces[fi].verts {
            if g2l[gvi] == usize::MAX {
                g2l[gvi] = l2g.len();
                l2g.push(gvi);
            }
            lv.push(g2l[gvi]);
        }
        face_lv.push(lv);
    }

    let n_dir = if avg_n.len_sq() > 1e-18 {
        avg_n.normalized()
    } else {
        Vec3::Z
    };
    let up = if n_dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let t1 = up.cross(n_dir).normalized();
    let t2 = n_dir.cross(t1).normalized();

    let mut uvs: Vec<[f64; 2]> = l2g
        .iter()
        .map(|&gvi| {
            let p = mesh.verts[gvi];
            [p.dot(t1), p.dot(t2)]
        })
        .collect();

    // Verify zero flipped / zero degenerate / zero overlapping triangles (including f32-safe altitude)
    let mut tris_uv: Vec<([[f64; 2]; 3], [usize; 3])> = Vec::with_capacity(faces.len());
    let mut uv_area_sum = 0.0;
    for (idx, &fi) in faces.iter().enumerate() {
        let lv = &face_lv[idx];
        let a3 = mesh.face_area(fi).max(1e-12);
        let (p0, p1, p2) = (uvs[lv[0]], uvs[lv[1]], uvs[lv[2]]);
        let sa = 0.5 * cross2(p0, p1, p2);
        if sa <= 1e-6 * a3 || sa <= 1e-13 {
            return None;
        }
        let e0 = det_math::hypot(p1[0] - p0[0], p1[1] - p0[1]);
        let e1 = det_math::hypot(p2[0] - p1[0], p2[1] - p1[1]);
        let e2 = det_math::hypot(p0[0] - p2[0], p0[1] - p2[1]);
        let max_e = e0.max(e1).max(e2).max(1e-12);
        // Reject ultra-thin needle slivers from multi-face planar projection so f32 quantization
        // can never flip winding; they decompose cleanly to single-tri charts.
        if (2.0 * sa) / max_e < max_e * 5e-3 {
            return None;
        }
        uv_area_sum += sa;
        tris_uv.push(([p0, p1, p2], [lv[0], lv[1], lv[2]]));
    }
    if faces.len() > 1 {
        for i in 0..tris_uv.len() {
            for j in (i + 1)..tris_uv.len() {
                if tris_2d_overlap(tris_uv[i].0, tris_uv[j].0, tris_uv[i].1, tris_uv[j].1) {
                    return None;
                }
            }
        }
    }

    let texel_scale = if uv_area_sum > 1e-14 && area_3d > 1e-14 {
        (area_3d / uv_area_sum).sqrt()
    } else {
        1.0
    };
    for uv in &mut uvs {
        uv[0] *= texel_scale;
        uv[1] *= texel_scale;
    }
    let (w, h) = orient_chart_obb(&mut uvs);
    Some(BakeChart {
        faces: faces.to_vec(),
        face_local_verts: face_lv,
        uvs,
        w,
        h,
    })
}

fn build_single_tri_chart(mesh: &PolyMesh, fi: usize) -> BakeChart {
    let f = &mesh.faces[fi];
    let q = [
        mesh.verts[f.verts[0]],
        mesh.verts[f.verts[1]],
        mesh.verts[f.verts[2]],
    ];
    let d = [
        (q[1] - q[0]).len(),
        (q[2] - q[1]).len(),
        (q[0] - q[2]).len(),
    ];
    let mut s = 0usize;
    if d[1] > d[s] {
        s = 1;
    }
    if d[2] > d[s] {
        s = 2;
    }
    let s1 = (s + 1) % 3;
    let s2 = (s + 2) % 3;
    let (a, b, c) = (q[s], q[s1], q[s2]);
    let e1 = b - a;
    let l1 = d[s];
    let l_safe = l1.max(1e-4);
    let min_alt = (l_safe * 5e-3).max(1e-4);
    let (x2, y2) = if l1 > 1e-12 {
        let x_ax = e1 / l1;
        let e2 = c - a;
        let n = e1.cross(e2);
        let nl = n.len();
        if nl > 1e-15 {
            let y_ax = (n / nl).cross(x_ax);
            (
                e2.dot(x_ax).clamp(0.0, l_safe),
                e2.dot(y_ax).abs().max(min_alt),
            )
        } else {
            (0.5 * l_safe, min_alt)
        }
    } else {
        (0.5 * l_safe, min_alt)
    };
    let mut uv_orig = [[0.0, 0.0]; 3];
    uv_orig[s] = [0.0, 0.0];
    uv_orig[s1] = [l_safe, 0.0];
    uv_orig[s2] = [x2, y2];
    let mut uvs = uv_orig.to_vec();
    let (w, h) = orient_chart_obb(&mut uvs);
    BakeChart {
        faces: vec![fi],
        face_local_verts: vec![vec![0, 1, 2]],
        uvs,
        w,
        h,
    }
}

fn segment_non_overlapping_charts(mesh: &PolyMesh) -> Vec<BakeChart> {
    let nf = mesh.faces.len();
    let face_n: Vec<Vec3> = (0..nf).map(|fi| mesh.face_normal(fi)).collect();
    let adj = mesh.build_adjacency();
    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); nf];
    for inc in adj.edge_faces.values() {
        if inc.len() == 2 {
            let (a, b) = (inc[0], inc[1]);
            nbrs[a].push(b);
            nbrs[b].push(a);
        }
    }

    let cos_local = det_math::cos(det_math::to_radians(42.0));
    let mut visited = vec![false; nf];
    let mut raw_groups: Vec<Vec<usize>> = Vec::new();
    let mut q = VecDeque::new();

    for start in 0..nf {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        q.push_back(start);
        let mut grp = Vec::new();
        let seed_n = face_n[start];
        while let Some(fi) = q.pop_front() {
            grp.push(fi);
            if grp.len() >= 32 {
                continue;
            }
            for &nb in &nbrs[fi] {
                if !visited[nb]
                    && mesh.faces[fi].mat_id == mesh.faces[nb].mat_id
                    && face_n[fi].dot(face_n[nb]) >= cos_local
                    && seed_n.dot(face_n[nb]) >= 0.65
                {
                    visited[nb] = true;
                    q.push_back(nb);
                    if grp.len() + q.len() >= 32 {
                        break;
                    }
                }
            }
        }
        raw_groups.push(grp);
    }

    let mut charts = Vec::with_capacity(raw_groups.len() * 2);
    for grp in raw_groups {
        if grp.len() == 1 {
            charts.push(build_single_tri_chart(mesh, grp[0]));
        } else if let Some(ch) = project_chart_if_valid(mesh, &grp) {
            charts.push(ch);
        } else {
            // Split into connected halves or clean isometric single-triangle charts
            let mid = grp.len() / 2;
            let mut ok_pair = Vec::new();
            if mid >= 2 && grp.len() - mid >= 2 {
                if let (Some(c0), Some(c1)) = (
                    project_chart_if_valid(mesh, &grp[..mid]),
                    project_chart_if_valid(mesh, &grp[mid..]),
                ) {
                    ok_pair.push(c0);
                    ok_pair.push(c1);
                }
            }
            if ok_pair.len() == 2 {
                charts.extend(ok_pair);
            } else {
                for &fi in &grp {
                    charts.push(build_single_tri_chart(mesh, fi));
                }
            }
        }
    }
    charts
}

/// Fast deterministic Shelf packer placing all padded chart boxes strictly within `[0, bin]^2`.
fn try_pack_shelves(
    rects: &[(f64, f64, bool)],
    order: &[usize],
    bin: f64,
    pad: f64,
) -> Option<Vec<(f64, f64, bool)>> {
    let mut placed = vec![(0.0, 0.0, false); rects.len()];
    let usable = bin - pad;
    if usable <= 0.0 {
        return None;
    }
    let mut cur_x = pad;
    let mut cur_y = pad;
    let mut shelf_h = 0.0f64;

    for &idx in order {
        let (rw, rh, rot) = rects[idx];
        if rw > bin - 2.0 * pad + 1e-12 || rh > bin - 2.0 * pad + 1e-12 {
            return None;
        }
        if cur_x + rw + pad > bin + 1e-12 {
            cur_y += shelf_h + pad;
            cur_x = pad;
            shelf_h = 0.0;
        }
        if cur_y + rh + pad > bin + 1e-12 {
            return None;
        }
        placed[idx] = (cur_x, cur_y, rot);
        cur_x += rw + pad;
        shelf_h = shelf_h.max(rh);
    }
    Some(placed)
}

fn pack_charts_atlas(charts: &mut [BakeChart], tex_size: u32) -> (Vec<(f64, f64, bool)>, f64) {
    let n = charts.len();
    // Sort charts descending by max side so wide/tall shelves pack tightly
    let mut total_area = 0.0f64;
    let mut max_dim = 0.0f64;
    for c in charts.iter() {
        total_area += c.w * c.h;
        max_dim = max_dim.max(c.w.max(c.h));
    }
    let pad_texels = 4.5f64;
    let min_chart_texels = 2.5f64;

    let try_at_bin = |bin: f64, charts_mut: &mut [BakeChart]| -> Option<Vec<(f64, f64, bool)>> {
        let px_world = bin / (tex_size as f64);
        let pad = pad_texels * px_world;
        let min_world = min_chart_texels * px_world;

        // Compute normalized oriented boxes (wider-first vs taller-first) with tiny-chart boost
        let mut rects_wide = Vec::with_capacity(n);
        let mut eff_sizes = Vec::with_capacity(n);
        for c in charts_mut.iter() {
            let min_side = c.w.min(c.h).max(1e-12);
            let max_side = c.w.max(c.h).max(1e-12);
            let max_safe_boost = ((0.18 * bin) / max_side).max(1.0);
            let boost = if min_side < min_world {
                (min_world / min_side).min(max_safe_boost).min(64.0)
            } else {
                1.0
            };
            let ew = c.w * boost;
            let eh = c.h * boost;
            eff_sizes.push((ew, eh, boost));
            if eh > ew {
                rects_wide.push((eh, ew, true));
            } else {
                rects_wide.push((ew, eh, false));
            }
        }
        let mut keys: Vec<(i64, i64, usize)> = Vec::with_capacity(n);
        for (i, r) in rects_wide.iter().enumerate() {
            keys.push((
                crate::det_math::f64_total_key_desc(r.1),
                crate::det_math::f64_total_key_desc(r.0),
                i,
            ));
        }
        let ord_h = crate::det_math::sort_keys2_usize(&mut keys);
        let packed = try_pack_shelves(&rects_wide, &ord_h, bin, pad)?;
        // Commit boosts to charts when accepted? No, return placements and apply boost only on best bin!
        Some(
            packed
                .into_iter()
                .enumerate()
                .map(|(i, (x, y, rot))| {
                    let _ = eff_sizes[i];
                    (x, y, rot)
                })
                .collect(),
        )
    };

    let mut lo = (total_area.sqrt() * 1.02).max(max_dim * 1.06).max(1e-5);
    let mut hi = lo * 2.4 + 1e-4;
    while try_at_bin(hi, charts).is_none() {
        hi *= 1.5;
    }
    let mut best_bin = hi;
    let mut best_pack = try_at_bin(hi, charts).unwrap();
    for _ in 0..18 {
        let mid = 0.5 * (lo + hi);
        if let Some(p) = try_at_bin(mid, charts) {
            best_bin = mid;
            best_pack = p;
            hi = mid;
        } else {
            lo = mid;
        }
    }

    // Apply exact same micro-chart boost for `best_bin` directly into `charts`
    let px_world = best_bin / (tex_size as f64);
    let min_world = min_chart_texels * px_world;
    for c in charts.iter_mut() {
        let min_side = c.w.min(c.h).max(1e-12);
        let max_side = c.w.max(c.h).max(1e-12);
        let max_safe_boost = ((0.18 * best_bin) / max_side).max(1.0);
        if min_side < min_world {
            let boost = (min_world / min_side).min(max_safe_boost).min(64.0);
            for uv in &mut c.uvs {
                uv[0] *= boost;
                uv[1] *= boost;
            }
            c.w *= boost;
            c.h *= boost;
        }
    }

    (best_pack, best_bin)
}

#[inline]
fn srgb_to_u8(c: f32) -> u8 {
    (c.clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Bake non-overlapping `TEXCOORD_0` UVs and a deterministic `tex_size x tex_size` PNG
/// `baseColorTexture` directly onto `mesh` using its `Material`/`SpatialShader` definitions.
pub fn bake_mesh_texture(mesh: &mut PolyMesh, tex_size: u32) -> Result<BakeStats, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("bake: empty mesh".into());
    }
    let tex_size = tex_size.clamp(64, 2048);

    // 1. Triangulate mesh cleanly while preserving materials, tags, intents, smooth normals, tip_frames
    let orig_mats = if mesh.materials.is_empty() {
        vec![Material::default()]
    } else {
        mesh.materials.clone()
    };
    let mut tri_mesh = PolyMesh::new();
    tri_mesh.verts = mesh.verts.iter().map(|&v| canon_vec3(v)).collect();
    tri_mesh.materials = orig_mats.clone();
    tri_mesh.smooth_angle_deg = mesh.smooth_angle_deg;
    tri_mesh.weighted_normals = mesh.weighted_normals;
    tri_mesh.copy_flags_from(mesh);
    tri_mesh.intents = mesh.intents.clone();
    tri_mesh.tip_frames = mesh.tip_frames.clone();

    let mut total_area = 0.0f64;
    let mut weighted_met = 0.0f64;
    let mut weighted_rough = 0.0f64;

    for (fi, f) in mesh.faces.iter().enumerate() {
        let mid = (f.mat_id as usize).min(orig_mats.len() - 1);
        let mat = &orig_mats[mid];
        for [a, b, c] in mesh.triangulate_face(fi) {
            if a == b || b == c || c == a {
                continue;
            }
            let va = tri_mesh.verts[a];
            let vb = tri_mesh.verts[b];
            let vc = tri_mesh.verts[c];
            let area = 0.5 * (vb - va).cross(vc - va).len();
            if area <= 1e-18 {
                continue;
            }
            total_area += area;
            weighted_met += area * (mat.metallic as f64);
            weighted_rough += area * (mat.roughness as f64);
            let mut nf = Face::new(SmallVec::from_slice(&[a, b, c]), f.lineage, f.op_id);
            nf.mat_id = mid as u16;
            nf.crease_encode = f.crease_encode;
            nf.tags = f.tags.clone();
            tri_mesh.faces.push(nf);
        }
    }
    if tri_mesh.faces.is_empty() {
        return Err("bake: mesh contains no valid triangles".into());
    }
    tri_mesh.ensure_outward_winding();

    let avg_metallic = if total_area > 0.0 {
        canon_f32((weighted_met / total_area).clamp(0.0, 1.0) as f32)
    } else {
        0.0
    };
    let avg_roughness = if total_area > 0.0 {
        canon_f32((weighted_rough / total_area).clamp(0.0, 1.0) as f32)
    } else {
        0.75
    };

    // 2. Segment into guaranteed non-overlapping positive-area UV charts & pack into [0, 1]^2
    let mut charts = segment_non_overlapping_charts(&tri_mesh);
    let (placements, best_bin) = pack_charts_atlas(&mut charts, tex_size);
    let inv_bin = 1.0 / best_bin.max(1e-12);

    let mut chart_boxes: Vec<[f64; 4]> = Vec::with_capacity(charts.len());
    let mut inverted_tris = 0usize;
    let mut degenerate_tris = 0usize;

    for (ci, chart) in charts.iter().enumerate() {
        let (ox, oy, rot) = placements[ci];
        let (cw, ch) = if rot { (chart.h, chart.w) } else { (chart.w, chart.h) };
        chart_boxes.push([
            ox * inv_bin,
            oy * inv_bin,
            (ox + cw) * inv_bin,
            (oy + ch) * inv_bin,
        ]);
        let mut packed_uv = Vec::with_capacity(chart.uvs.len());
        for &[u, v] in &chart.uvs {
            let (ru, rv) = if rot { (v, chart.w - u) } else { (u, v) };
            let pu = canon_f32(((ox + ru) * inv_bin).clamp(0.0, 1.0) as f32);
            let pv = canon_f32(((oy + rv) * inv_bin).clamp(0.0, 1.0) as f32);
            packed_uv.push([pu, pv]);
        }
        for (lfi, &fi) in chart.faces.iter().enumerate() {
            let lv = &chart.face_local_verts[lfi];
            let face_uvs: Vec<[f32; 2]> = lv.iter().map(|&lvi| packed_uv[lvi]).collect();
            let [ua, ub, uc] = [face_uvs[0], face_uvs[1], face_uvs[2]];
            let sa = 0.5
                * ((ub[0] - ua[0]) as f64 * (uc[1] - ua[1]) as f64
                    - (uc[0] - ua[0]) as f64 * (ub[1] - ua[1]) as f64);
            if sa < 0.0 {
                inverted_tris += 1;
            }
            if sa.abs() <= 1e-12 {
                degenerate_tris += 1;
            }
            tri_mesh.faces[fi].uvs = face_uvs;
        }
    }

    let mut overlapping_charts = 0usize;
    for i in 0..chart_boxes.len() {
        let a = chart_boxes[i];
        for b in &chart_boxes[(i + 1)..] {
            if a[2] > b[0] + 1e-7 && b[2] > a[0] + 1e-7 && a[3] > b[1] + 1e-7 && b[3] > a[1] + 1e-7 {
                overlapping_charts += 1;
            }
        }
    }
    if overlapping_charts > 0 || inverted_tris > 0 || degenerate_tris > 0 {
        return Err(format!(
            "bake UV verification failed (overlapping_charts={overlapping_charts}, inverted_tris={inverted_tris}, degenerate_tris={degenerate_tris})"
        ));
    }

    // 3. Rasterize 3D positions & corner normals across UV triangles into tex_size x tex_size RGB buffer
    let w = tex_size as usize;
    let h = tex_size as usize;
    let mut rgb = vec![0u8; w * h * 3];
    let mut filled = vec![false; w * h];
    let corner_normals = tri_mesh.compute_corner_normals();
    let ridge_cav = compute_vertex_ridge_cavity(&tri_mesh);
    let mut sum_rgb = [0u64; 3];
    let mut filled_cnt = 0u64;

    let wf = w as f64;
    let hf = h as f64;
    for (fi, f) in tri_mesh.faces.iter().enumerate() {
        let mat = &tri_mesh.materials[(f.mat_id as usize).min(tri_mesh.materials.len() - 1)];
        let flat_n = tri_mesh.face_normal(fi);
        let cn = &corner_normals[fi];
        let p0 = tri_mesh.verts[f.verts[0]];
        let p1 = tri_mesh.verts[f.verts[1]];
        let p2 = tri_mesh.verts[f.verts[2]];
        let n0 = cn[0];
        let n1 = cn[1];
        let n2 = cn[2];
        let rc0 = ridge_cav[f.verts[0]];
        let rc1 = ridge_cav[f.verts[1]];
        let rc2 = ridge_cav[f.verts[2]];

        let t0 = [f.uvs[0][0] as f64 * wf, f.uvs[0][1] as f64 * hf];
        let t1 = [f.uvs[1][0] as f64 * wf, f.uvs[1][1] as f64 * hf];
        let t2 = [f.uvs[2][0] as f64 * wf, f.uvs[2][1] as f64 * hf];
        let area = (t1[0] - t0[0]) * (t2[1] - t0[1]) - (t2[0] - t0[0]) * (t1[1] - t0[1]);
        if area.abs() < 1e-10 {
            continue;
        }
        let inv_area = 1.0 / area;

        let x0 = (t0[0].min(t1[0]).min(t2[0]).floor() as isize - 1).max(0) as usize;
        let x1 = (t0[0].max(t1[0]).max(t2[0]).ceil() as isize + 1).min(w as isize - 1) as usize;
        let y0 = (t0[1].min(t1[1]).min(t2[1]).floor() as isize - 1).max(0) as usize;
        let y1 = (t0[1].max(t1[1]).max(t2[1]).ceil() as isize + 1).min(h as isize - 1) as usize;

        // Scale-invariant edge slack (~0.65 px conservative edge coverage so seam borders fill cleanly)
        let e0_len = ((t2[0] - t1[0]).powi(2) + (t2[1] - t1[1]).powi(2)).sqrt().max(1e-6);
        let e1_len = ((t0[0] - t2[0]).powi(2) + (t0[1] - t2[1]).powi(2)).sqrt().max(1e-6);
        let e2_len = ((t1[0] - t0[0]).powi(2) + (t1[1] - t0[1]).powi(2)).sqrt().max(1e-6);
        let tol0 = -0.65 * e0_len;
        let tol1 = -0.65 * e1_len;
        let tol2 = -0.65 * e2_len;
        let sgn = if area > 0.0 { 1.0 } else { -1.0 };

        for py in y0..=y1 {
            let cy = py as f64 + 0.5;
            for px in x0..=x1 {
                let cx = px as f64 + 0.5;
                let w0s = ((t1[0] - cx) * (t2[1] - cy) - (t2[0] - cx) * (t1[1] - cy)) * sgn;
                let w1s = ((t2[0] - cx) * (t0[1] - cy) - (t0[0] - cx) * (t2[1] - cy)) * sgn;
                let w2s = ((t0[0] - cx) * (t1[1] - cy) - (t1[0] - cx) * (t0[1] - cy)) * sgn;
                if w0s < tol0 || w1s < tol1 || w2s < tol2 {
                    continue;
                }
                // Only overwrite already-filled texels if inside strict triangle interior
                let pi = py * w + px;
                let strict_in = w0s >= 0.0 && w1s >= 0.0 && w2s >= 0.0;
                if filled[pi] && !strict_in {
                    continue;
                }

                let mut b0 = (w0s * sgn) * inv_area;
                let mut b1 = (w1s * sgn) * inv_area;
                let mut b2 = (w2s * sgn) * inv_area;
                if !strict_in {
                    b0 = b0.max(0.0);
                    b1 = b1.max(0.0);
                    b2 = b2.max(0.0);
                    let bs = (b0 + b1 + b2).max(1e-12);
                    b0 /= bs;
                    b1 /= bs;
                    b2 /= bs;
                }
                let pos = p0 * b0 + p1 * b1 + p2 * b2;
                let n_interp = n0 * b0 + n1 * b1 + n2 * b2;
                let nrm = if n_interp.len_sq() > 1e-14 {
                    n_interp.normalized()
                } else {
                    flat_n
                };
                let rc = rc0 * b0 + rc1 * b1 + rc2 * b2;
                let col_f = if let Some(ref sh) = mat.shader {
                    eval_spatial_shader_with_ridge(sh, pos, nrm, rc)
                } else {
                    [mat.color[0], mat.color[1], mat.color[2]]
                };
                let c8 = [srgb_to_u8(col_f[0]), srgb_to_u8(col_f[1]), srgb_to_u8(col_f[2])];
                let ci = pi * 3;
                rgb[ci] = c8[0];
                rgb[ci + 1] = c8[1];
                rgb[ci + 2] = c8[2];
                if !filled[pi] {
                    filled[pi] = true;
                    sum_rgb[0] += c8[0] as u64;
                    sum_rgb[1] += c8[1] as u64;
                    sum_rgb[2] += c8[2] as u64;
                    filled_cnt += 1;
                }
            }
        }
    }

    // 4. 6-pass 8-neighbor dilation bleed padding into UV gutters
    for _ in 0..6 {
        let prev_rgb = rgb.clone();
        let prev_filled = filled.clone();
        let mut any_new = false;
        for py in 0..h {
            for px in 0..w {
                let pi = py * w + px;
                if prev_filled[pi] {
                    continue;
                }
                let mut r_acc = 0u32;
                let mut g_acc = 0u32;
                let mut b_acc = 0u32;
                let mut cnt = 0u32;
                for dy in -1isize..=1 {
                    let ny = py as isize + dy;
                    if ny < 0 || ny >= h as isize {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = px as isize + dx;
                        if nx < 0 || nx >= w as isize {
                            continue;
                        }
                        let npi = (ny as usize) * w + (nx as usize);
                        if prev_filled[npi] {
                            let nci = npi * 3;
                            r_acc += prev_rgb[nci] as u32;
                            g_acc += prev_rgb[nci + 1] as u32;
                            b_acc += prev_rgb[nci + 2] as u32;
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    let ci = pi * 3;
                    rgb[ci] = (r_acc / cnt) as u8;
                    rgb[ci + 1] = (g_acc / cnt) as u8;
                    rgb[ci + 2] = (b_acc / cnt) as u8;
                    filled[pi] = true;
                    any_new = true;
                }
            }
        }
        if !any_new {
            break;
        }
    }

    let bg = if filled_cnt > 0 {
        [
            (sum_rgb[0] / filled_cnt) as u8,
            (sum_rgb[1] / filled_cnt) as u8,
            (sum_rgb[2] / filled_cnt) as u8,
        ]
    } else {
        [128, 128, 128]
    };
    for pi in 0..(w * h) {
        if !filled[pi] {
            let ci = pi * 3;
            rgb[ci] = bg[0];
            rgb[ci + 1] = bg[1];
            rgb[ci + 2] = bg[2];
        }
    }

    let png_bytes = crate::render::encode_png_rgb(tex_size, tex_size, &rgb);
    let png_len = png_bytes.len();
    tri_mesh.baked_texture = Some(BakedTexture {
        width: tex_size,
        height: tex_size,
        png_bytes,
        metallic: avg_metallic,
        roughness: avg_roughness,
    });

    let stats = BakeStats {
        tex_size,
        charts: charts.len(),
        tris: tri_mesh.faces.len(),
        png_bytes: png_len,
        inverted_tris,
        degenerate_tris,
        overlapping_charts,
    };
    *mesh = tri_mesh;
    Ok(stats)
}

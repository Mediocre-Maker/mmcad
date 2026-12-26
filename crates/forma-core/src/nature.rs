//! Clean-room pure-Rust procedural nature & organic prop geometry module.
//!
//! Strictly deterministic (`Native == WASM`):
//! - Uses `crate::det_math` exclusively (zero host `libm` transcendentals, zero hardware FMA).
//! - Normalizes `-0.0` to `+0.0` via `canon_f64` across vertices and frames.
//! - Uses SplitMix64 integer hashing and ordered containers (`Vec` / `BTreeMap` / `BTreeSet`).

use crate::boolean::{boolean_batch, has_self_intersections, BoolOp};
use crate::det_math::{self, canon_f64, PI};
use crate::math::{Aabb, Vec3};
use crate::mesh::{edge_key, PolyMesh};
use serde::{Deserialize, Serialize};
use smallvec::{smallvec, SmallVec};

/// Golden angle in degrees (`360 * (1 - 1 / phi)`).
pub const GOLDEN_ANGLE_DEG: f64 = 137.507_764_050_037_85;

/// Canonicalize `-0.0` on all 3 components of a `Vec3`.
#[inline]
pub fn canon_vec3(v: Vec3) -> Vec3 {
    Vec3::new(canon_f64(v.x), canon_f64(v.y), canon_f64(v.z))
}

/// Deterministic 64-bit SplitMix64 mixer.
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Convert a numeric DSL seed into a deterministic `u64`.
#[inline]
pub fn seed_u64(seed: f64) -> u64 {
    (seed.round() as i64) as u64
}

/// Map a 64-bit hash uniformly to `[0.0, 1.0)`.
#[inline]
pub fn hash_unit_f64(h: u64) -> f64 {
    ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Map a 64-bit hash uniformly to `[-1.0, 1.0)`.
#[inline]
pub fn hash_signed_f64(h: u64) -> f64 {
    hash_unit_f64(h) * 2.0 - 1.0
}

#[inline]
fn hash_coords_3d(ix: i64, iy: i64, iz: i64, seed: u64) -> u64 {
    let mut h = seed ^ 0x243F_6A88_85A3_08D3;
    h = splitmix64(h ^ (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    h = splitmix64(h ^ (iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    splitmix64(h ^ (iz as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
}

#[inline]
fn smoothstep01(t: f64) -> f64 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[inline]
fn quintic(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn rodrigues(v: Vec3, axis_unit: Vec3, angle_rad: f64) -> Vec3 {
    let (s, c) = det_math::sin_cos(angle_rad);
    v * c + axis_unit.cross(v) * s + axis_unit * (axis_unit.dot(v) * (1.0 - c))
}

// ---------------------------------------------------------------------------
// Principle 5: Seed-Based Parametric Variation Helpers
// ---------------------------------------------------------------------------

/// Deterministic symmetric perturbation around `base` in `[base - spread, base + spread]`.
pub fn vary(base: f64, spread: f64, index: i64, seed: u64) -> f64 {
    if spread == 0.0 {
        return canon_f64(base);
    }
    let h = splitmix64(
        seed ^ (index as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ 0x517C_C1B7_2722_0A95,
    );
    canon_f64(base + hash_signed_f64(h) * spread)
}

/// Deterministic seeded 3D vector perturbation.
pub fn jitter_vec3(p: Vec3, spread: Vec3, index: i64, seed: u64) -> Vec3 {
    let base_h = seed ^ (index as u64).wrapping_mul(0xA076_1D64_78BD_642F);
    let hx = splitmix64(base_h ^ 0x1111_2222_3333_4444);
    let hy = splitmix64(base_h ^ 0x5555_6666_7777_8888);
    let hz = splitmix64(base_h ^ 0x9999_AAAA_BBBB_CCCC);
    canon_vec3(Vec3::new(
        p.x + hash_signed_f64(hx) * spread.x,
        p.y + hash_signed_f64(hy) * spread.y,
        p.z + hash_signed_f64(hz) * spread.z,
    ))
}

// ---------------------------------------------------------------------------
// Principle 2/3: First-Class Orthonormal Placement Frame
// ---------------------------------------------------------------------------

/// Orthonormal 3D placement frame (`origin`, `normal` as local +Z, `tangent` as local +X,
/// `binormal` as local +Y, and `scale` metadata).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub origin: Vec3,
    pub normal: Vec3,
    pub tangent: Vec3,
    pub binormal: Vec3,
    pub scale: f64,
}

impl Frame {
    /// Construct an orthonormal frame from an origin, surface/axis normal, tangent-plane yaw, and scale.
    pub fn from_origin_normal_yaw(origin: Vec3, normal: Vec3, yaw_rad: f64, scale: f64) -> Self {
        let n = if normal.len_sq() > 1e-18 {
            normal.normalized()
        } else {
            Vec3::Z
        };
        let ref_ax = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let t0 = ref_ax.cross(n).normalized();
        let b0 = n.cross(t0).normalized();
        let (sy, cy) = det_math::sin_cos(yaw_rad);
        let t = (t0 * cy + b0 * sy).normalized();
        let b = n.cross(t).normalized();
        Self {
            origin: canon_vec3(origin),
            normal: canon_vec3(n),
            tangent: canon_vec3(t),
            binormal: canon_vec3(b),
            scale: canon_f64(scale.abs().max(1e-6)),
        }
    }

    /// Construct an orthonormal frame from explicit normal and tangent directions.
    pub fn from_axes(origin: Vec3, normal: Vec3, tangent_hint: Vec3, scale: f64) -> Self {
        let n = if normal.len_sq() > 1e-18 {
            normal.normalized()
        } else {
            Vec3::Z
        };
        let proj = tangent_hint - n * tangent_hint.dot(n);
        let t = if proj.len_sq() > 1e-14 {
            proj.normalized()
        } else {
            let ref_ax = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            ref_ax.cross(n).normalized()
        };
        let b = n.cross(t).normalized();
        Self {
            origin: canon_vec3(origin),
            normal: canon_vec3(n),
            tangent: canon_vec3(t),
            binormal: canon_vec3(b),
            scale: canon_f64(scale.abs().max(1e-6)),
        }
    }

    #[inline]
    pub fn translate(&mut self, delta: Vec3) {
        self.origin = canon_vec3(self.origin + delta);
    }

    #[inline]
    pub fn rotate_deg(&mut self, rx: f64, ry: f64, rz: f64) {
        let rot = |v: Vec3| -> Vec3 {
            v.rotate_x(det_math::to_radians(rx))
                .rotate_y(det_math::to_radians(ry))
                .rotate_z(det_math::to_radians(rz))
        };
        self.origin = canon_vec3(rot(self.origin));
        let n = rot(self.normal).normalized();
        let t_raw = rot(self.tangent);
        *self = Self::from_axes(self.origin, n, t_raw, self.scale);
    }

    #[inline]
    pub fn scale_nonuniform(&mut self, s: Vec3) {
        self.origin = canon_vec3(Vec3::new(
            self.origin.x * s.x,
            self.origin.y * s.y,
            self.origin.z * s.z,
        ));
        let avg_s = (s.x.abs() + s.y.abs() + s.z.abs()) / 3.0;
        let inv_s = Vec3::new(
            if s.x.abs() > 1e-12 { 1.0 / s.x } else { 1.0 },
            if s.y.abs() > 1e-12 { 1.0 / s.y } else { 1.0 },
            if s.z.abs() > 1e-12 { 1.0 / s.z } else { 1.0 },
        );
        let n_scaled = Vec3::new(
            self.normal.x * inv_s.x,
            self.normal.y * inv_s.y,
            self.normal.z * inv_s.z,
        );
        let t_scaled = Vec3::new(
            self.tangent.x * s.x,
            self.tangent.y * s.y,
            self.tangent.z * s.z,
        );
        *self = Self::from_axes(self.origin, n_scaled, t_scaled, self.scale * avg_s);
    }
}

/// Generate a golden-angle phyllotaxis spiral of frames (Principle 5).
pub fn phyllotaxis(
    count: usize,
    radius: f64,
    height: f64,
    z0: f64,
    angle_deg: f64,
    dome: f64,
    seed: u64,
) -> Result<Vec<Frame>, String> {
    if count == 0 || count > 2048 {
        return Err(format!("phyllotaxis requires count in 1..=2048 (got {count})"));
    }
    if !radius.is_finite() || radius < 0.0 || !height.is_finite() || !z0.is_finite() || !angle_deg.is_finite() || !dome.is_finite() {
        return Err("phyllotaxis parameters must be finite and radius >= 0".into());
    }
    let mut frames = Vec::with_capacity(count);
    let ang_rad = det_math::to_radians(angle_deg);
    for i in 0..count {
        let frac = ((i as f64) + 0.5) / (count as f64);
        let r = radius * frac.sqrt();
        let jit_a = if seed != 0 {
            vary(0.0, 0.12, i as i64, seed)
        } else {
            0.0
        };
        let theta = (i as f64) * ang_rad + jit_a;
        let (s, c) = det_math::sin_cos(theta);
        let z = z0 + height * frac + dome * (1.0 - frac);
        let origin = Vec3::new(r * c, r * s, z);
        let normal = if dome.abs() > 1e-9 || height.abs() > 1e-9 {
            let radial_tilt = (r / radius.max(1e-6)) * 0.35;
            Vec3::new(c * radial_tilt, s * radial_tilt, 1.0).normalized()
        } else {
            Vec3::Z
        };
        let t_hint = Vec3::new(c, s, 0.0);
        frames.push(Frame::from_axes(origin, normal, t_hint, 1.0));
    }
    Ok(frames)
}

/// Filter frames by surface normal Z bounds and world Z elevation (Principle 3).
pub fn filter_frames(
    frames: &[Frame],
    min_nz: Option<f64>,
    max_nz: Option<f64>,
    min_z: Option<f64>,
    max_z: Option<f64>,
    limit: Option<usize>,
) -> Vec<Frame> {
    let mut out = Vec::with_capacity(frames.len());
    for &f in frames {
        if let Some(lo) = min_nz {
            if f.normal.z < lo {
                continue;
            }
        }
        if let Some(hi) = max_nz {
            if f.normal.z > hi {
                continue;
            }
        }
        if let Some(lo_z) = min_z {
            if f.origin.z < lo_z {
                continue;
            }
        }
        if let Some(hi_z) = max_z {
            if f.origin.z > hi_z {
                continue;
            }
        }
        out.push(f);
        if let Some(lim) = limit {
            if out.len() >= lim {
                break;
            }
        }
    }
    out
}

/// Shift frame origins along each frame's normal (and optional world delta).
pub fn offset_frames(frames: &[Frame], dist: f64, world_delta: Option<Vec3>) -> Vec<Frame> {
    let wd = world_delta.unwrap_or(Vec3::ZERO);
    frames
        .iter()
        .map(|f| {
            let mut nf = *f;
            nf.origin = canon_vec3(f.origin + f.normal * dist + wd);
            nf
        })
        .collect()
}

/// Apply deterministic seeded position, yaw, and scale jitter to a list of frames.
pub fn jitter_frames(
    frames: &[Frame],
    pos_spread: Vec3,
    yaw_spread_deg: f64,
    scale_spread: f64,
    seed: u64,
) -> Vec<Frame> {
    frames
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let idx = i as i64;
            let orig = jitter_vec3(f.origin, pos_spread, idx, seed ^ 0x3141_5926);
            let yaw = det_math::to_radians(vary(0.0, yaw_spread_deg, idx, seed ^ 0x2718_2818));
            let (sy, cy) = det_math::sin_cos(yaw);
            let t = (f.tangent * cy + f.binormal * sy).normalized();
            let sc = (f.scale * vary(1.0, scale_spread, idx, seed ^ 0x1618_0339)).max(1e-5);
            Frame::from_axes(orig, f.normal, t, sc)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Principle 1: Seeded 3D Noise Evaluators
// ---------------------------------------------------------------------------

const GRAD3: [[f64; 3]; 16] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0],
    [0.0, -1.0, -1.0],
];

/// Single-octave 3D Perlin gradient lattice noise in `[-1.0, 1.0]`.
pub fn grad_noise_3d(p: Vec3, seed: u64) -> f64 {
    let fx0 = p.x.floor();
    let fy0 = p.y.floor();
    let fz0 = p.z.floor();
    let ix = fx0 as i64;
    let iy = fy0 as i64;
    let iz = fz0 as i64;
    let tx = p.x - fx0;
    let ty = p.y - fy0;
    let tz = p.z - fz0;
    let u = quintic(tx);
    let v = quintic(ty);
    let w = quintic(tz);

    let gdot = |dx: i64, dy: i64, dz: i64, rx: f64, ry: f64, rz: f64| -> f64 {
        let h = hash_coords_3d(ix.wrapping_add(dx), iy.wrapping_add(dy), iz.wrapping_add(dz), seed);
        let g = GRAD3[(h & 15) as usize];
        g[0] * rx + g[1] * ry + g[2] * rz
    };

    let c000 = gdot(0, 0, 0, tx, ty, tz);
    let c100 = gdot(1, 0, 0, tx - 1.0, ty, tz);
    let c010 = gdot(0, 1, 0, tx, ty - 1.0, tz);
    let c110 = gdot(1, 1, 0, tx - 1.0, ty - 1.0, tz);
    let c001 = gdot(0, 0, 1, tx, ty, tz - 1.0);
    let c101 = gdot(1, 0, 1, tx - 1.0, ty, tz - 1.0);
    let c011 = gdot(0, 1, 1, tx, ty - 1.0, tz - 1.0);
    let c111 = gdot(1, 1, 1, tx - 1.0, ty - 1.0, tz - 1.0);

    let x00 = c000 + (c100 - c000) * u;
    let x10 = c010 + (c110 - c010) * u;
    let x01 = c001 + (c101 - c001) * u;
    let x11 = c011 + (c111 - c011) * u;
    let y0 = x00 + (x10 - x00) * v;
    let y1 = x01 + (x11 - x01) * v;
    ((y0 + (y1 - y0) * w) * 1.15).clamp(-1.0, 1.0)
}

/// Multi-octave 3D fractional Brownian motion in `[-1.0, 1.0]`.
pub fn fbm_3d(p: Vec3, octaves: usize, lacunarity: f64, gain: f64, seed: u64) -> f64 {
    let octs = octaves.clamp(1, 8);
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for o in 0..octs {
        let oct_seed = seed ^ ((o as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        sum += amp * grad_noise_3d(p * freq, oct_seed);
        norm += amp;
        amp *= gain;
        freq *= lacunarity;
    }
    if norm > 1e-12 {
        (sum / norm).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Multi-octave ridged multifractal noise (`1.0 - |n|` crests) mapped to `[-1.0, 1.0]`.
pub fn ridged_3d(p: Vec3, octaves: usize, lacunarity: f64, gain: f64, seed: u64) -> f64 {
    let octs = octaves.clamp(1, 8);
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut weight = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for o in 0..octs {
        let oct_seed = seed ^ ((o as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let mut signal = 1.0 - grad_noise_3d(p * freq, oct_seed).abs();
        signal = signal * signal * weight;
        weight = (signal * 1.8).clamp(0.0, 1.0);
        sum += signal * amp;
        norm += amp;
        amp *= gain;
        freq *= lacunarity;
    }
    let val01 = if norm > 1e-12 { sum / norm } else { 0.0 };
    (val01 * 2.0 - 1.0).clamp(-1.0, 1.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NoiseKind {
    Fbm,
    Ridged,
    Strata,
    Waves,
}

impl NoiseKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fbm" | "noise" | "perlin" => Ok(Self::Fbm),
            "ridged" | "ridge" | "crag" => Ok(Self::Ridged),
            "strata" | "rock" | "sediment" => Ok(Self::Strata),
            "waves" | "wave" | "dune" => Ok(Self::Waves),
            other => Err(format!(
                "unknown noise kind '{other}' (supported: fbm, ridged, strata, waves)"
            )),
        }
    }
}

/// Composable seeded 3D scalar noise field (`fbm`, `ridged`, `strata`, `waves`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseField {
    pub kind: NoiseKind,
    pub freq: f64,
    pub octaves: usize,
    pub lacunarity: f64,
    pub gain: f64,
    pub warp: f64,
    pub dir: Vec3,
    pub seed: u64,
}

impl Default for NoiseField {
    fn default() -> Self {
        Self {
            kind: NoiseKind::Fbm,
            freq: 1.5,
            octaves: 4,
            lacunarity: 2.05,
            gain: 0.5,
            warp: 1.4,
            dir: Vec3::X,
            seed: 1,
        }
    }
}

impl NoiseField {
    pub fn new(kind: NoiseKind, freq: f64, octaves: usize, warp: f64, dir: Vec3, seed: u64) -> Self {
        Self {
            kind,
            freq: freq.abs().max(1e-4),
            octaves: octaves.clamp(1, 8),
            lacunarity: 2.05,
            gain: 0.5,
            warp,
            dir: if dir.len_sq() > 1e-12 { dir.normalized() } else { Vec3::X },
            seed,
        }
    }

    pub fn eval(&self, p: Vec3) -> f64 {
        let v = match self.kind {
            NoiseKind::Fbm => fbm_3d(p * self.freq, self.octaves, self.lacunarity, self.gain, self.seed),
            NoiseKind::Ridged => ridged_3d(p * self.freq, self.octaves, self.lacunarity, self.gain, self.seed),
            NoiseKind::Strata => {
                let w = if self.warp.abs() > 1e-12 {
                    self.warp
                        * fbm_3d(
                            p * (self.freq * 0.38),
                            self.octaves.min(4),
                            self.lacunarity,
                            self.gain,
                            self.seed ^ 0xA5A5_1234_9876_5432,
                        )
                } else {
                    0.0
                };
                let phase = p.z * self.freq * (2.0 * PI) + w;
                let s = det_math::sin(phase) + 0.24 * det_math::sin(2.0 * phase);
                (s / 1.24).clamp(-1.0, 1.0)
            }
            NoiseKind::Waves => {
                let d = if self.dir.len_sq() > 1e-12 {
                    self.dir.normalized()
                } else {
                    Vec3::X
                };
                let w = if self.warp.abs() > 1e-12 {
                    self.warp
                        * fbm_3d(
                            p * (self.freq * 0.4),
                            2,
                            self.lacunarity,
                            self.gain,
                            self.seed ^ 0x5A5A_4321_1234_8765,
                        )
                } else {
                    0.0
                };
                let phase = p.dot(d) * self.freq * (2.0 * PI) + w;
                det_math::sin(phase + 0.35 * det_math::sin(phase)).clamp(-1.0, 1.0)
            }
        };
        canon_f64(v)
    }
}

// ---------------------------------------------------------------------------
// Principle 1: Watertight Adaptive Subdivision, Bottom-Pinned Displacement & Convex Hull
// ---------------------------------------------------------------------------

/// Subdivide edges longer than `step` on a watertight mesh using canonical undirected edge keying
/// (`edge_key(a, b)`), preserving `WT=ok`, `NM=0`, `B=0` with zero T-junctions.
pub fn subdivide_max_edge(mesh: &PolyMesh, step: f64, op_id: u32) -> Result<PolyMesh, String> {
    if !step.is_finite() || step <= 1e-6 {
        return Err(format!("subdivide requires step > 1e-6 (got {step})"));
    }
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("subdivide: empty mesh".into());
    }

    let mut cur = PolyMesh::new();
    cur.verts = mesh.verts.iter().map(|&v| canon_vec3(v)).collect();
    cur.materials = mesh.materials.clone();
    cur.smooth_angle_deg = mesh.smooth_angle_deg;
    cur.weighted_normals = mesh.weighted_normals;
    cur.copy_flags_from(mesh);
    cur.intents = mesh.intents.clone();
    cur.tip_frames = mesh.tip_frames.clone();
    let mut cur_attrs: std::collections::BTreeMap<String, crate::mesh::CustomAttr> = mesh
        .custom_attrs
        .iter()
        .map(|(k, a)| (k.clone(), crate::mesh::CustomAttr { kind: a.kind, corners: Vec::new() }))
        .collect();

    for (fi, f) in mesh.faces.iter().enumerate() {
        let has_uvs = f.uvs.len() == f.verts.len();
        let has_uvs2 = f.uvs2.len() == f.verts.len();
        let has_nrms = f.normals.len() == f.verts.len();
        let has_cols = f.colors.len() == f.verts.len();
        for tri in mesh.triangulate_face_corners(fi) {
            let tv: SmallVec<[usize; 4]> =
                SmallVec::from_slice(&[f.verts[tri[0]], f.verts[tri[1]], f.verts[tri[2]]]);
            let nf = cur.add_face(tv, op_id, None);
            cur.faces[nf].mat_id = f.mat_id;
            cur.faces[nf].crease_encode = f.crease_encode;
            cur.faces[nf].slot = f.slot.clone();
            cur.faces[nf].tags = f.tags.clone();
            if has_uvs {
                cur.faces[nf].uvs = vec![f.uvs[tri[0]], f.uvs[tri[1]], f.uvs[tri[2]]];
            }
            if has_uvs2 {
                cur.faces[nf].uvs2 = vec![f.uvs2[tri[0]], f.uvs2[tri[1]], f.uvs2[tri[2]]];
            }
            if has_nrms {
                cur.faces[nf].normals = vec![f.normals[tri[0]], f.normals[tri[1]], f.normals[tri[2]]];
            }
            if has_cols {
                cur.faces[nf].colors = vec![f.colors[tri[0]], f.colors[tri[1]], f.colors[tri[2]]];
            }
            for (name, dst) in &mut cur_attrs {
                let src = &mesh.custom_attrs[name];
                if fi < src.corners.len() && src.corners[fi].len() == f.verts.len() {
                    dst.corners.push(vec![
                        src.corners[fi][tri[0]],
                        src.corners[fi][tri[1]],
                        src.corners[fi][tri[2]],
                    ]);
                } else {
                    let dv = if src.kind == crate::mesh::CustomAttrKind::Normal3 {
                        [0.0, 0.0, 1.0, 0.0]
                    } else {
                        [0.0, 0.0, 0.0, 0.0]
                    };
                    dst.corners.push(vec![dv; 3]);
                }
            }
        }
    }
    cur.custom_attrs = cur_attrs;

    const MAX_SUBDIV_FACES: usize = 80_000;
    for _pass in 0..6 {
        let mut mid_map = crate::det_math::EdgeUsizeMap::new();
        for f in &cur.faces {
            if f.verts.len() != 3 {
                continue;
            }
            for &(u, v) in &[
                (f.verts[0], f.verts[1]),
                (f.verts[1], f.verts[2]),
                (f.verts[2], f.verts[0]),
            ] {
                let k = edge_key(u, v);
                if !mid_map.contains_key(k) && (cur.verts[u] - cur.verts[v]).len() > step {
                    let mid_idx = cur.verts.len() + mid_map.len();
                    mid_map.insert(k, mid_idx);
                }
            }
        }
        if mid_map.is_empty() || cur.faces.len() + mid_map.len() * 2 > MAX_SUBDIV_FACES {
            break;
        }

        let mut next = PolyMesh::new();
        next.verts = cur.verts.clone();
        next.verts.resize(cur.verts.len() + mid_map.len(), Vec3::ZERO);
        for ((u, v), mid_idx) in mid_map.sorted_entries() {
            next.verts[mid_idx] = canon_vec3((cur.verts[u] + cur.verts[v]) * 0.5);
        }
        next.materials = cur.materials.clone();
        next.smooth_angle_deg = cur.smooth_angle_deg;
        next.weighted_normals = cur.weighted_normals;
        next.copy_flags_from(&cur);
        next.intents = cur.intents.clone();
        next.tip_frames = cur.tip_frames.clone();
        let mut next_attrs: std::collections::BTreeMap<String, crate::mesh::CustomAttr> = cur
            .custom_attrs
            .iter()
            .map(|(k, a)| (k.clone(), crate::mesh::CustomAttr { kind: a.kind, corners: Vec::new() }))
            .collect();

        for (fi, f) in cur.faces.iter().enumerate() {
            if f.verts.len() != 3 {
                continue;
            }
            let v = [f.verts[0], f.verts[1], f.verts[2]];
            let m = [
                mid_map.get(edge_key(v[0], v[1])),
                mid_map.get(edge_key(v[1], v[2])),
                mid_map.get(edge_key(v[2], v[0])),
            ];
            let has_uvs = f.uvs.len() == 3;
            let has_uvs2 = f.uvs2.len() == 3;
            let has_nrms = f.normals.len() == 3;
            let has_cols = f.colors.len() == 3;
            let split_cnt = m.iter().filter(|x| x.is_some()).count();
            // Corner index encoding: 0=v0, 1=v1, 2=v2, 3=mid(0,1), 4=mid(1,2), 5=mid(2,0)
            let mid_uv = |a: [f32; 2], b: [f32; 2]| -> [f32; 2] {
                [
                    det_math::canon_f32((a[0] + b[0]) * 0.5),
                    det_math::canon_f32((a[1] + b[1]) * 0.5),
                ]
            };
            let mid_nrm = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
                let n = Vec3::new(
                    (a[0] as f64 + b[0] as f64) * 0.5,
                    (a[1] as f64 + b[1] as f64) * 0.5,
                    (a[2] as f64 + b[2] as f64) * 0.5,
                );
                let nu = if n.len_sq() > 1e-24 { n.normalized() } else { Vec3::Z };
                [
                    det_math::canon_f32(nu.x as f32),
                    det_math::canon_f32(nu.y as f32),
                    det_math::canon_f32(nu.z as f32),
                ]
            };
            let push_tri_idx = |dst: &mut PolyMesh, dst_attrs: &mut std::collections::BTreeMap<String, crate::mesh::CustomAttr>, c_ids: [usize; 3]| {
                let tri = [
                    if c_ids[0] < 3 { v[c_ids[0]] } else { m[c_ids[0] - 3].unwrap() },
                    if c_ids[1] < 3 { v[c_ids[1]] } else { m[c_ids[1] - 3].unwrap() },
                    if c_ids[2] < 3 { v[c_ids[2]] } else { m[c_ids[2] - 3].unwrap() },
                ];
                let nf = dst.add_face(SmallVec::from_slice(&tri), op_id, None);
                dst.faces[nf].mat_id = f.mat_id;
                dst.faces[nf].crease_encode = f.crease_encode;
                dst.faces[nf].slot = f.slot.clone();
                dst.faces[nf].tags = f.tags.clone();
                if has_uvs {
                    let uv6 = [
                        f.uvs[0],
                        f.uvs[1],
                        f.uvs[2],
                        mid_uv(f.uvs[0], f.uvs[1]),
                        mid_uv(f.uvs[1], f.uvs[2]),
                        mid_uv(f.uvs[2], f.uvs[0]),
                    ];
                    dst.faces[nf].uvs = vec![uv6[c_ids[0]], uv6[c_ids[1]], uv6[c_ids[2]]];
                }
                if has_uvs2 {
                    let uv6 = [
                        f.uvs2[0],
                        f.uvs2[1],
                        f.uvs2[2],
                        mid_uv(f.uvs2[0], f.uvs2[1]),
                        mid_uv(f.uvs2[1], f.uvs2[2]),
                        mid_uv(f.uvs2[2], f.uvs2[0]),
                    ];
                    dst.faces[nf].uvs2 = vec![uv6[c_ids[0]], uv6[c_ids[1]], uv6[c_ids[2]]];
                }
                if has_nrms {
                    let n6 = [
                        f.normals[0],
                        f.normals[1],
                        f.normals[2],
                        mid_nrm(f.normals[0], f.normals[1]),
                        mid_nrm(f.normals[1], f.normals[2]),
                        mid_nrm(f.normals[2], f.normals[0]),
                    ];
                    dst.faces[nf].normals = vec![n6[c_ids[0]], n6[c_ids[1]], n6[c_ids[2]]];
                }
                if has_cols {
                    let col6 = [
                        f.colors[0],
                        f.colors[1],
                        f.colors[2],
                        crate::mesh::lerp_attr4(crate::mesh::CustomAttrKind::Vec4, f.colors[0], f.colors[1], 0.5),
                        crate::mesh::lerp_attr4(crate::mesh::CustomAttrKind::Vec4, f.colors[1], f.colors[2], 0.5),
                        crate::mesh::lerp_attr4(crate::mesh::CustomAttrKind::Vec4, f.colors[2], f.colors[0], 0.5),
                    ];
                    dst.faces[nf].colors = vec![col6[c_ids[0]], col6[c_ids[1]], col6[c_ids[2]]];
                }
                for (name, adst) in dst_attrs.iter_mut() {
                    let src = &cur.custom_attrs[name];
                    if fi < src.corners.len() && src.corners[fi].len() == 3 {
                        let s = &src.corners[fi];
                        let s6 = [
                            s[0],
                            s[1],
                            s[2],
                            crate::mesh::lerp_attr4(src.kind, s[0], s[1], 0.5),
                            crate::mesh::lerp_attr4(src.kind, s[1], s[2], 0.5),
                            crate::mesh::lerp_attr4(src.kind, s[2], s[0], 0.5),
                        ];
                        adst.corners.push(vec![s6[c_ids[0]], s6[c_ids[1]], s6[c_ids[2]]]);
                    } else {
                        let dv = if src.kind == crate::mesh::CustomAttrKind::Normal3 {
                            [0.0, 0.0, 1.0, 0.0]
                        } else {
                            [0.0, 0.0, 0.0, 0.0]
                        };
                        adst.corners.push(vec![dv; 3]);
                    }
                }
            };
            match split_cnt {
                0 => push_tri_idx(&mut next, &mut next_attrs, [0, 1, 2]),
                1 => {
                    let rot = m.iter().position(|x| x.is_some()).unwrap();
                    let a = rot;
                    let b = (rot + 1) % 3;
                    let c = (rot + 2) % 3;
                    let mab = 3 + rot;
                    push_tri_idx(&mut next, &mut next_attrs, [a, mab, c]);
                    push_tri_idx(&mut next, &mut next_attrs, [mab, b, c]);
                }
                2 => {
                    let unsplit = m.iter().position(|x| x.is_none()).unwrap();
                    let r = (unsplit + 1) % 3;
                    let a = r;
                    let b = (r + 1) % 3;
                    let c = (r + 2) % 3;
                    let mab = 3 + r;
                    let mbc = 3 + (r + 1) % 3;
                    let va = v[a];
                    let vc = v[c];
                    let vmab = m[r].unwrap();
                    let vmbc = m[(r + 1) % 3].unwrap();
                    push_tri_idx(&mut next, &mut next_attrs, [mab, b, mbc]);
                    if (next.verts[va] - next.verts[vmbc]).len_sq()
                        <= (next.verts[vmab] - next.verts[vc]).len_sq()
                    {
                        push_tri_idx(&mut next, &mut next_attrs, [a, mab, mbc]);
                        push_tri_idx(&mut next, &mut next_attrs, [a, mbc, c]);
                    } else {
                        push_tri_idx(&mut next, &mut next_attrs, [a, mab, c]);
                        push_tri_idx(&mut next, &mut next_attrs, [mab, mbc, c]);
                    }
                }
                _ => {
                    push_tri_idx(&mut next, &mut next_attrs, [0, 3, 5]);
                    push_tri_idx(&mut next, &mut next_attrs, [3, 1, 4]);
                    push_tri_idx(&mut next, &mut next_attrs, [5, 4, 2]);
                    push_tri_idx(&mut next, &mut next_attrs, [3, 4, 5]);
                }
            }
        }
        next.custom_attrs = next_attrs;
        cur = next;
    }

    cur.ensure_outward_winding();
    Ok(cur)
}

fn compute_welded_vertex_normals(mesh: &PolyMesh) -> Vec<Vec3> {
    let nv = mesh.verts.len();
    let mut acc = vec![Vec3::ZERO; nv];
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = mesh.face_normal(fi);
        if n.len_sq() < 1e-18 {
            continue;
        }
        let k = f.verts.len();
        for ci in 0..k {
            let vi = f.verts[ci];
            let p = mesh.verts[vi];
            let prev = mesh.verts[f.verts[(ci + k - 1) % k]];
            let next = mesh.verts[f.verts[(ci + 1) % k]];
            let e1 = (prev - p).normalized();
            let e2 = (next - p).normalized();
            let ang = det_math::acos(e1.dot(e2).clamp(-1.0, 1.0)).max(1e-4);
            acc[vi] += n * ang;
        }
    }
    for n in &mut acc {
        *n = if n.len_sq() > 1e-18 {
            n.normalized()
        } else {
            Vec3::Z
        };
    }
    acc
}

/// Displace mesh vertices along welded smooth vertex normals (or `dir_opt`) driven by `field`,
/// with mandatory bottom-pinning `fade=(z_min, z_max)` and automatic self-intersection damping.
pub fn displace_mesh(
    mesh: &PolyMesh,
    field: &NoiseField,
    amp: f64,
    step_opt: Option<f64>,
    dir_opt: Option<Vec3>,
    fade_opt: Option<(f64, f64)>,
    pin_bottom: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !amp.is_finite() {
        return Err("displace amplitude must be finite".into());
    }
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("displace: empty mesh".into());
    }
    let base = if let Some(step) = step_opt {
        subdivide_max_edge(mesh, step, op_id)?
    } else {
        mesh.clone()
    };
    let bb = base.aabb();
    let scale = bb.size().x.max(bb.size().y).max(bb.size().z).max(1e-6);
    let (z_min, z_max) = if let Some((z0, z1)) = fade_opt {
        (z0, z1.max(z0 + 1e-6))
    } else {
        (bb.min.z, bb.min.z + 0.22 * bb.size().z.max(1e-6))
    };
    let use_fade = fade_opt.is_some() || pin_bottom;
    let dir_fixed = dir_opt.map(|d| {
        if d.len_sq() > 1e-18 {
            d.normalized()
        } else {
            Vec3::Z
        }
    });
    let v_norms = if dir_fixed.is_none() {
        compute_welded_vertex_normals(&base)
    } else {
        Vec::new()
    };

    let mut offsets = Vec::with_capacity(base.verts.len());
    for (vi, &p) in base.verts.iter().enumerate() {
        if pin_bottom && p.z <= z_min + 1e-7 {
            offsets.push(Vec3::ZERO);
            continue;
        }
        let w = if use_fade {
            smoothstep01((p.z - z_min) / (z_max - z_min))
        } else {
            1.0
        };
        if w <= 0.0 {
            offsets.push(Vec3::ZERO);
            continue;
        }
        let n = dir_fixed.unwrap_or(v_norms[vi]);
        offsets.push(n * (w * field.eval(p)));
    }

    let apply_amp = |cur_amp: f64| -> PolyMesh {
        let mut out = base.clone();
        out.baked_texture = None;
        for (vi, v) in out.verts.iter_mut().enumerate() {
            let orig = base.verts[vi];
            let mut np = orig + offsets[vi] * cur_amp;
            if pin_bottom && orig.z > z_min + 1e-7 {
                let floor_z = z_min + 1e-4 * scale;
                if np.z < floor_z {
                    np.z = floor_z;
                }
            }
            *v = canon_vec3(np);
        }
        out.ensure_outward_winding();
        out
    };

    let mut cur_amp = amp;
    let mut best = apply_amp(cur_amp);
    if best.faces.len() <= 24_000 {
        for _ in 0..5 {
            if !has_self_intersections(&best) {
                break;
            }
            cur_amp *= 0.65;
            best = apply_amp(cur_amp);
        }
    }
    Ok(best)
}

/// Deterministic pure-Rust 3D Convex Hull of an arbitrary point cloud.
pub fn convex_hull_points(points: &[Vec3], op_id: u32) -> Result<PolyMesh, String> {
    if points.len() < 4 {
        return Err("hull requires at least 4 points".into());
    }
    for &p in points {
        if !p.is_finite() {
            return Err("hull input contains non-finite coordinates".into());
        }
    }

    let pts: Vec<Vec3> = points.iter().map(|&p| canon_vec3(p)).collect();
    let mut bb = Aabb::empty();
    for &p in &pts {
        bb.include(p);
    }
    let diag = bb.size().len().max(1e-9);
    let dedup_tol_sq = (1e-7 * diag) * (1e-7 * diag);

    let mut ord: Vec<usize> = (0..pts.len()).collect();
    crate::det_math::sort_vec3_indices(&pts, &mut ord);
    let pts: Vec<Vec3> = ord.into_iter().map(|i| pts[i]).collect();
    let mut uniq: Vec<Vec3> = Vec::with_capacity(pts.len());
    for p in pts {
        if !uniq.iter().rev().take(64).any(|&q| (p - q).len_sq() <= dedup_tol_sq)
            && !uniq.iter().any(|&q| (p - q).len_sq() <= dedup_tol_sq)
        {
            uniq.push(p);
        }
    }
    if uniq.len() < 4 {
        return Err("hull points are degenerate (< 4 unique points)".into());
    }

    // 1. Seed initial non-degenerate tetrahedron from extreme points
    let i0 = 0usize; // minimum X
    let i1 = (1..uniq.len())
        .max_by(|&a, &b| {
            (uniq[a] - uniq[i0])
                .len_sq()
                .total_cmp(&(uniq[b] - uniq[i0]).len_sq())
                .then_with(|| a.cmp(&b))
        })
        .unwrap();
    let d01 = (uniq[i1] - uniq[i0]).normalized();
    let i2 = (0..uniq.len())
        .filter(|&k| k != i0 && k != i1)
        .max_by(|&a, &b| {
            let da = (uniq[a] - uniq[i0]).cross(d01).len_sq();
            let db = (uniq[b] - uniq[i0]).cross(d01).len_sq();
            da.total_cmp(&db).then_with(|| a.cmp(&b))
        })
        .ok_or("hull points are collinear")?;
    let n012 = (uniq[i1] - uniq[i0]).cross(uniq[i2] - uniq[i0]);
    if n012.len() <= 1e-10 * diag * diag {
        return Err("hull points are collinear".into());
    }
    let n012_u = n012.normalized();
    let i3 = (0..uniq.len())
        .filter(|&k| k != i0 && k != i1 && k != i2)
        .max_by(|&a, &b| {
            let da = (uniq[a] - uniq[i0]).dot(n012_u).abs();
            let db = (uniq[b] - uniq[i0]).dot(n012_u).abs();
            da.total_cmp(&db).then_with(|| a.cmp(&b))
        })
        .ok_or("hull points are coplanar")?;
    let signed_h = (uniq[i3] - uniq[i0]).dot(n012_u);
    if signed_h.abs() <= 1e-7 * diag {
        return Err("hull points are coplanar".into());
    }

    let (a, b, c, d) = if signed_h < 0.0 {
        (i0, i1, i2, i3)
    } else {
        (i0, i2, i1, i3)
    };
    let mut tris: Vec<[usize; 3]> = vec![[a, b, c], [a, d, b], [b, d, c], [c, d, a]];

    // Sort remaining points descending by distance from initial centroid
    let cent = (uniq[a] + uniq[b] + uniq[c] + uniq[d]) * 0.25;
    let mut rem_keys: Vec<(i64, i64, usize)> = (0..uniq.len())
        .filter(|&k| k != a && k != b && k != c && k != d)
        .map(|u| (crate::det_math::f64_total_key_desc((uniq[u] - cent).len_sq()), 0, u))
        .collect();
    let rem = crate::det_math::sort_keys2_usize(&mut rem_keys);

    let eps = 1e-8 * diag;
    let min_area2 = 1e-11 * diag * diag;

    for pi in rem {
        let p = uniq[pi];
        let mut vis = vec![false; tris.len()];
        let mut any_vis = false;
        for (ti, &[v0, v1, v2]) in tris.iter().enumerate() {
            let fn_raw = (uniq[v1] - uniq[v0]).cross(uniq[v2] - uniq[v0]);
            let fl = fn_raw.len();
            if fl <= 1e-18 {
                continue;
            }
            let dist = (p - uniq[v0]).dot(fn_raw / fl);
            if dist > eps {
                vis[ti] = true;
                any_vis = true;
            }
        }
        if !any_vis {
            continue;
        }

        // Collect directed horizon edges belonging to visible faces bordering non-visible faces
        let mut horizon: Vec<(usize, usize)> = Vec::new();
        for (ti, &[v0, v1, v2]) in tris.iter().enumerate() {
            if !vis[ti] {
                continue;
            }
            for &(eu, ev) in &[(v0, v1), (v1, v2), (v2, v0)] {
                let adj_vis = tris.iter().enumerate().any(|(oti, &[o0, o1, o2])| {
                    oti != ti
                        && ((o0 == ev && o1 == eu)
                            || (o1 == ev && o2 == eu)
                            || (o2 == ev && o0 == eu))
                        && vis[oti]
                });
                if !adj_vis {
                    horizon.push((eu, ev));
                }
            }
        }

        // Verify simple single closed horizon cycle & non-degenerate cone triangles
        if horizon.len() < 3 {
            continue;
        }
        let mut out_deg = vec![0u32; uniq.len()];
        let mut in_deg = vec![0u32; uniq.len()];
        let mut deg_ok = true;
        for &(eu, ev) in &horizon {
            out_deg[eu] += 1;
            in_deg[ev] += 1;
            let cross2 = (uniq[ev] - uniq[eu]).cross(p - uniq[eu]).len();
            if out_deg[eu] > 1 || in_deg[ev] > 1 || cross2 <= min_area2 {
                deg_ok = false;
                break;
            }
        }
        if !deg_ok || !horizon.iter().all(|&(eu, _)| in_deg[eu] == 1) {
            continue;
        }

        let mut next_tris = Vec::with_capacity(tris.len() + horizon.len());
        for (ti, tri) in tris.into_iter().enumerate() {
            if !vis[ti] {
                next_tris.push(tri);
            }
        }
        for (eu, ev) in horizon {
            next_tris.push([eu, ev, pi]);
        }
        tris = next_tris;
    }

    let mut out = PolyMesh::new();
    out.verts = uniq;
    for [v0, v1, v2] in tris {
        out.add_face(smallvec![v0, v1, v2], op_id, Some("hull"));
    }
    out.compact_unused_verts();
    for v in &mut out.verts {
        *v = canon_vec3(*v);
    }
    out.ensure_outward_winding();
    Ok(out)
}

/// Generate a seeded, flat-bottomed angular convex rock crag hull (`z >= 0.0`).
pub fn make_seeded_hull(
    count: usize,
    radii: Vec3,
    jitter: f64,
    flat_bottom: bool,
    seed: u64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let count = count.clamp(8, 256);
    if !radii.is_finite() || radii.x <= 1e-9 || radii.y <= 1e-9 || radii.z <= 1e-9 {
        return Err("hull radii must be positive and finite".into());
    }
    let jit = jitter.clamp(0.0, 0.72);
    let mut pts = Vec::with_capacity(count + 12);

    if flat_bottom {
        let base_n = (count / 3).clamp(6, 14);
        let ga_rad = det_math::to_radians(GOLDEN_ANGLE_DEG);
        for i in 0..base_n {
            let ang = 2.0 * PI * (i as f64) / (base_n as f64)
                + vary(0.0, 0.14, i as i64, seed ^ 0x101);
            let (s, c) = det_math::sin_cos(ang);
            let r_mod = vary(0.86, jit * 0.25, i as i64, seed ^ 0x202).clamp(0.45, 1.25);
            pts.push(Vec3::new(radii.x * r_mod * c, radii.y * r_mod * s, 0.0));
        }
        let upper_n = count.saturating_sub(base_n).max(4);
        for i in 0..upper_n {
            let t = ((i as f64) + 0.5) / (upper_n as f64);
            // Hemisphere with flat crown tendency near top
            let z01 = det_math::powf(t, 0.82);
            let ring_r = (1.0 - z01 * z01).max(0.02).sqrt();
            let theta = (i as f64) * ga_rad + vary(0.0, 0.18, i as i64, seed ^ 0x303);
            let (s, c) = det_math::sin_cos(theta);
            let r_jit = vary(1.0, jit * 0.42, i as i64, seed ^ 0x404).clamp(0.45, 1.45);
            let z_jit = vary(1.0, jit * 0.24, i as i64, seed ^ 0x505).clamp(0.45, 1.35);
            let pz = (z01 * radii.z * z_jit).max(0.06 * radii.z);
            pts.push(Vec3::new(
                radii.x * ring_r * r_jit * c,
                radii.y * ring_r * r_jit * s,
                pz,
            ));
        }
    } else {
        let ga_rad = det_math::to_radians(GOLDEN_ANGLE_DEG);
        for i in 0..count {
            let y01 = 1.0 - 2.0 * (((i as f64) + 0.5) / (count as f64));
            let ring_r = (1.0 - y01 * y01).max(0.0).sqrt();
            let theta = (i as f64) * ga_rad;
            let (s, c) = det_math::sin_cos(theta);
            let r_jit = vary(1.0, jit * 0.45, i as i64, seed ^ 0x606).clamp(0.45, 1.45);
            pts.push(Vec3::new(
                radii.x * ring_r * r_jit * c,
                radii.y * ring_r * r_jit * s,
                radii.z * y01 * r_jit,
            ));
        }
    }

    let mut hull = convex_hull_points(&pts, op_id)?;
    if flat_bottom {
        let bb = hull.aabb();
        if bb.is_valid() {
            hull.translate(Vec3::new(0.0, 0.0, -bb.min.z));
        }
    }
    Ok(hull)
}

// ---------------------------------------------------------------------------
// Principle 2: Recursive Botanical Branching + Tapered Closed Tube + Tips
// ---------------------------------------------------------------------------

/// Parameters controlling recursive procedural tree/branch generation.
#[derive(Debug, Clone)]
pub struct BranchParams {
    pub length: f64,
    pub diameter: f64,
    pub levels: usize,
    pub children: usize,
    pub attach_min: f64,
    pub attach_max: f64,
    pub angle_deg: f64,
    pub azimuth_deg: f64,
    pub length_ratio: f64,
    pub diameter_ratio: f64,
    pub tip_ratio: f64,
    pub min_d: f64,
    pub wander: f64,
    pub droop: f64,
    pub jitter: f64,
    pub radial_segs: usize,
    pub crown_tip: bool,
    pub union_shells: bool,
    pub seed: u64,
}

impl Default for BranchParams {
    fn default() -> Self {
        Self {
            length: 2.2,
            diameter: 0.36,
            levels: 3,
            children: 3,
            attach_min: 0.42,
            attach_max: 0.92,
            angle_deg: 36.0,
            azimuth_deg: GOLDEN_ANGLE_DEG,
            length_ratio: 0.62,
            diameter_ratio: 0.56,
            tip_ratio: 0.34,
            min_d: 0.0,
            wander: 0.14,
            droop: 0.08,
            jitter: 0.22,
            radial_segs: 8,
            crown_tip: true,
            union_shells: false,
            seed: 42,
        }
    }
}

fn build_tapered_branch_shell(
    pts: &[Vec3],
    radii: &[f64],
    radial_segs: usize,
    flat_base: bool,
    op_id: u32,
) -> (PolyMesh, Frame) {
    let n = pts.len();
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let t = if i == 0 {
            pts[1] - pts[0]
        } else if i == n - 1 {
            pts[n - 1] - pts[n - 2]
        } else {
            pts[i + 1] - pts[i - 1]
        };
        tangents.push(if t.len_sq() > 1e-18 {
            t.normalized()
        } else {
            Vec3::Z
        });
    }

    let t0 = tangents[0];
    let ref_ax = if t0.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let mut normal = ref_ax.cross(t0).normalized();
    let mut binormal = t0.cross(normal).normalized();

    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(n);
    let mut last_t = normal;

    for i in 0..n {
        if i > 0 {
            let tp = tangents[i - 1];
            let tc = tangents[i];
            let ax = tp.cross(tc);
            let sa = ax.len();
            if sa > 1e-10 {
                let k = ax / sa;
                let ang = det_math::atan2(sa, tp.dot(tc).clamp(-1.0, 1.0));
                normal = rodrigues(normal, k, ang).normalized();
                binormal = tc.cross(normal).normalized();
            }
        }
        last_t = normal;
        let r = radii[i];
        let mut ring = Vec::with_capacity(radial_segs);
        for j in 0..radial_segs {
            let a = 2.0 * PI * (j as f64) / (radial_segs as f64);
            let (s, c) = det_math::sin_cos(a);
            let p = canon_vec3(pts[i] + normal * (r * c) + binormal * (r * s));
            ring.push(m.add_vert(p));
        }
        rings.push(ring);
    }

    for i in 0..(n - 1) {
        for j in 0..radial_segs {
            let nj = (j + 1) % radial_segs;
            m.add_face(
                smallvec![rings[i][j], rings[i + 1][j], rings[i + 1][nj], rings[i][nj]],
                op_id,
                Some("bark"),
            );
        }
    }

    // Start cap (flat grounded disk for trunk, rounded embedded dome for child branches)
    if flat_base {
        let base_center = m.add_vert(canon_vec3(pts[0]));
        for j in 0..radial_segs {
            let nj = (j + 1) % radial_segs;
            m.add_face(smallvec![rings[0][j], rings[0][nj], base_center], op_id, Some("bottom"));
        }
    } else {
        let t_start = tangents[0];
        let r0 = radii[0];
        let p_mid = pts[0] - t_start * (0.35 * r0);
        let p_tip = pts[0] - t_start * (0.62 * r0);
        let ref_s = if t_start.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let n0 = ref_s.cross(t_start).normalized();
        let b0 = t_start.cross(n0).normalized();
        let mut mid_ring = Vec::with_capacity(radial_segs);
        for j in 0..radial_segs {
            let a = 2.0 * PI * (j as f64) / (radial_segs as f64);
            let (s, c) = det_math::sin_cos(a);
            mid_ring.push(m.add_vert(canon_vec3(p_mid + n0 * (0.62 * r0 * c) + b0 * (0.62 * r0 * s))));
        }
        let cap_apex = m.add_vert(canon_vec3(p_tip));
        for j in 0..radial_segs {
            let nj = (j + 1) % radial_segs;
            m.add_face(smallvec![rings[0][j], rings[0][nj], mid_ring[nj], mid_ring[j]], op_id, Some("cap_start"));
            m.add_face(smallvec![mid_ring[j], mid_ring[nj], cap_apex], op_id, Some("cap_start"));
        }
    }

    // End cap: smooth rounded 2-stage dome around tip
    let t_end = tangents[n - 1];
    let r_end = radii[n - 1];
    let mid_p = pts[n - 1] + t_end * (0.38 * r_end);
    let apex_p = pts[n - 1] + t_end * (0.68 * r_end);
    let mut mid_end_ring = Vec::with_capacity(radial_segs);
    for j in 0..radial_segs {
        let a = 2.0 * PI * (j as f64) / (radial_segs as f64);
        let (s, c) = det_math::sin_cos(a);
        mid_end_ring.push(m.add_vert(canon_vec3(mid_p + normal * (0.58 * r_end * c) + binormal * (0.58 * r_end * s))));
    }
    let end_apex = m.add_vert(canon_vec3(apex_p));
    for j in 0..radial_segs {
        let nj = (j + 1) % radial_segs;
        m.add_face(
            smallvec![rings[n - 1][nj], rings[n - 1][j], mid_end_ring[j], mid_end_ring[nj]],
            op_id,
            Some("cap_end"),
        );
        m.add_face(
            smallvec![mid_end_ring[nj], mid_end_ring[j], end_apex],
            op_id,
            Some("cap_end"),
        );
    }

    m.ensure_outward_winding();
    let tip_frame = Frame::from_axes(pts[n - 1], t_end, last_t, r_end);
    (m, tip_frame)
}

#[allow(clippy::too_many_arguments)]
fn grow_branch_rec(
    params: &BranchParams,
    level: usize,
    branch_uid: i64,
    start: Vec3,
    dir: Vec3,
    length: f64,
    r_base: f64,
    parent_r_at_attach: f64,
    op_id: u32,
    shells: &mut Vec<PolyMesh>,
    tips: &mut Vec<Frame>,
) {
    let steps = if level == 0 { 8usize } else { 6usize };
    let is_trunk = level == 0;
    let min_r = 0.5 * params.min_d.max(0.0);
    let r_start = r_base.max(min_r);
    let r_end = (r_start * params.tip_ratio)
        .max(0.005 * length.max(0.1))
        .max(min_r);

    // Socket-embed child branches slightly inside parent cross-section
    let dir_u = if dir.len_sq() > 1e-18 {
        dir.normalized()
    } else {
        Vec3::Z
    };
    let embed = if params.min_d > 0.0 {
        (0.28 * parent_r_at_attach).max(0.45 * r_start.min(parent_r_at_attach))
    } else {
        0.28 * parent_r_at_attach
    };
    let origin = if is_trunk {
        Vec3::new(start.x, start.y, 0.0)
    } else {
        start - dir_u * embed
    };
    let total_len = length + if is_trunk { 0.0 } else { embed };

    let mut cur_p = origin;
    let mut cur_d = dir_u;
    let frame_base = Frame::from_origin_normal_yaw(
        origin,
        cur_d,
        vary(0.0, PI, branch_uid, params.seed ^ 0x777),
        r_start,
    );
    let ax_u = frame_base.tangent;
    let ax_v = frame_base.binormal;
    let phase_u = vary(0.0, PI, branch_uid, params.seed ^ 0x888);
    let phase_v = vary(0.0, PI, branch_uid, params.seed ^ 0x999);

    let mut pts = Vec::with_capacity(steps + 1);
    let mut radii = Vec::with_capacity(steps + 1);
    let seg_len = total_len / (steps as f64);

    for s in 0..=steps {
        let u = (s as f64) / (steps as f64);
        let flare = if is_trunk && u < 0.22 {
            let k = 1.0 - u / 0.22;
            1.0 + 0.18 * k * k
        } else {
            1.0
        };
        let r = ((r_start + (r_end - r_start) * det_math::powf(u, 0.85)) * flare)
            .max(0.004)
            .max(min_r);
        pts.push(canon_vec3(cur_p));
        radii.push(r);
        if s == steps {
            break;
        }
        // Organic curvature + gentle droop/phototropism, clamped to avoid inner-bend self-intersection
        let bend_u = params.wander
            * det_math::sin(u * 4.2 + phase_u)
            + vary(0.0, params.wander * 0.45, branch_uid * 17 + s as i64, params.seed);
        let bend_v = params.wander
            * det_math::cos(u * 3.7 + phase_v)
            + vary(0.0, params.wander * 0.45, branch_uid * 31 + s as i64, params.seed);
        let mut next_d = cur_d + ax_u * (bend_u * 0.28) + ax_v * (bend_v * 0.28);
        if !is_trunk {
            next_d.z += params.droop * (0.35 - u) * 0.55;
        }
        next_d = next_d.normalized();
        let cos_a = cur_d.dot(next_d).clamp(-1.0, 1.0);
        let (max_deg, max_cos) = if params.min_d > 0.0 {
            let d = det_math::to_degrees(det_math::atan2(0.75 * seg_len, r_start.max(1e-6)))
                .clamp(6.0, 22.0);
            (d, det_math::cos(det_math::to_radians(d)))
        } else {
            (22.0, 0.927)
        };
        if cos_a < max_cos {
            let ax = cur_d.cross(next_d);
            if ax.len_sq() > 1e-18 {
                next_d = rodrigues(cur_d, ax.normalized(), det_math::to_radians(max_deg)).normalized();
            }
        }
        cur_d = next_d;
        cur_p += cur_d * seg_len;
        if is_trunk && cur_p.z < 0.05 {
            cur_p.z = 0.05;
        }
    }

    let (shell, tip_frame) = build_tapered_branch_shell(&pts, &radii, params.radial_segs, is_trunk, op_id);
    shells.push(shell);

    let is_terminal = level + 1 >= params.levels || params.children == 0;
    if is_terminal || (is_trunk && params.crown_tip) {
        tips.push(tip_frame);
    }
    if level + 1 >= params.levels || params.children == 0 {
        return;
    }

    let n_child = params.children;
    let az_step_rad = det_math::to_radians(params.azimuth_deg);
    let az_base = vary(0.0, PI, branch_uid, params.seed ^ 0x456);
    let (a0, a1) = (params.attach_min.min(params.attach_max), params.attach_min.max(params.attach_max));

    for ci in 0..n_child {
        let c_uid = branch_uid * 131 + (ci as i64) + 1;
        let t_base = if n_child == 1 {
            0.5 * (a0 + a1)
        } else {
            a0 + (a1 - a0) * ((ci as f64) / ((n_child - 1) as f64))
        };
        let t = (t_base + vary(0.0, (a1 - a0) * 0.14 * params.jitter, c_uid, params.seed))
            .clamp(0.15, 0.97);

        let f_idx = t * (steps as f64);
        let i0 = (f_idx.floor() as usize).min(steps - 1);
        let frac = (f_idx - (i0 as f64)).clamp(0.0, 1.0);
        let attach_p = pts[i0].lerp(pts[i0 + 1], frac);
        let parent_t = (pts[i0 + 1] - pts[i0]).normalized();
        let parent_r = radii[i0] * (1.0 - frac) + radii[i0 + 1] * frac;

        let local_frame = Frame::from_origin_normal_yaw(
            attach_p,
            parent_t,
            az_base + (ci as f64) * az_step_rad + vary(0.0, 0.25 * params.jitter, c_uid, params.seed ^ 0x717),
            parent_r,
        );
        let pitch_deg = params.angle_deg
            * (0.85 + 0.30 * (1.0 - t))
            * vary(1.0, 0.18 * params.jitter, c_uid, params.seed ^ 0x818);
        let child_dir = (parent_t * det_math::cos(det_math::to_radians(pitch_deg))
            + local_frame.tangent * det_math::sin(det_math::to_radians(pitch_deg)))
            .normalized();

        let child_len = length
            * params.length_ratio
            * (0.72 + 0.32 * (1.0 - t))
            * vary(1.0, 0.20 * params.jitter, c_uid, params.seed ^ 0x919);
        let child_r = (parent_r * params.diameter_ratio).max(0.008).max(min_r);

        grow_branch_rec(
            params,
            level + 1,
            c_uid,
            attach_p,
            child_dir,
            child_len.max(0.05),
            child_r,
            parent_r,
            op_id,
            shells,
            tips,
        );
    }
}

/// Generate a watertight recursive botanical branch tree with tapered closed manifold tubes
/// and exposed terminal `tip_frames` (Principle 2).
pub fn make_branches(params: &BranchParams, op_id: u32) -> Result<PolyMesh, String> {
    if !params.length.is_finite() || params.length <= 1e-6 {
        return Err(format!("branches requires length > 0 (got {})", params.length));
    }
    if !params.diameter.is_finite() || params.diameter <= 1e-6 {
        return Err(format!("branches requires d > 0 (got {})", params.diameter));
    }
    if !params.min_d.is_finite() || params.min_d < 0.0 {
        return Err(format!("branches requires min_d >= 0 (got {})", params.min_d));
    }
    let levels = params.levels.clamp(1, 5);
    let children = params.children.min(12);
    let radial_segs = params.radial_segs.clamp(5, 24);
    let p = BranchParams {
        levels,
        children,
        radial_segs,
        ..params.clone()
    };

    let mut shells: Vec<PolyMesh> = Vec::new();
    let mut tips: Vec<Frame> = Vec::new();
    let lean_x = vary(0.0, p.wander * 0.35, 1, p.seed ^ 0x1234);
    let lean_y = vary(0.0, p.wander * 0.35, 2, p.seed ^ 0x5678);
    let root_dir = Vec3::new(lean_x, lean_y, 1.0).normalized();
    let root_r = (p.diameter * 0.5).max(0.5 * p.min_d);

    grow_branch_rec(
        &p,
        0,
        1,
        Vec3::ZERO,
        root_dir,
        p.length,
        root_r,
        root_r,
        op_id,
        &mut shells,
        &mut tips,
    );

    if shells.is_empty() {
        return Err("branches generated no geometry".into());
    }

    let mut out = if p.union_shells && shells.len() > 1 {
        let first = shells.remove(0);
        boolean_batch(&first, &shells, BoolOp::Union, None, op_id)?
    } else {
        let mut combined = shells.remove(0);
        for sh in shells {
            combined.append_mesh(&sh);
        }
        if combined.faces.len() > 0 && p.levels > 1 && p.children > 0 {
            combined.add_intent("socket-organic");
        }
        combined
    };

    out.tip_frames = tips;
    out.ensure_outward_winding();
    Ok(out)
}

// ---------------------------------------------------------------------------
// Principle 3: Surface Sampling, Raycast Landing & Embedded Frame Placement
// ---------------------------------------------------------------------------

/// Deterministically scatter `count` area-weighted `Frame`s across `mesh` triangles,
/// respecting an optional `min_dist` spacing constraint.
pub fn scatter_mesh(
    mesh: &PolyMesh,
    count: usize,
    min_dist: f64,
    seed: u64,
) -> Result<Vec<Frame>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("scatter: empty mesh".into());
    }
    if count == 0 || count > 2048 {
        return Err(format!("scatter requires count in 1..=2048 (got {count})"));
    }
    let min_dist_sq = if min_dist > 0.0 { min_dist * min_dist } else { 0.0 };

    let mut tris: Vec<([Vec3; 3], Vec3)> = Vec::with_capacity(mesh.faces.len() * 2);
    let mut cum_area: Vec<f64> = Vec::with_capacity(mesh.faces.len() * 2);
    let mut total_area = 0.0;
    for fi in 0..mesh.faces.len() {
        for [a, b, c] in mesh.triangulate_face(fi) {
            let va = mesh.verts[a];
            let vb = mesh.verts[b];
            let vc = mesh.verts[c];
            let cross = (vb - va).cross(vc - va);
            let l = cross.len();
            if l > 1e-16 {
                total_area += 0.5 * l;
                tris.push(([va, vb, vc], cross / l));
                cum_area.push(total_area);
            }
        }
    }
    if tris.is_empty() || total_area <= 1e-16 {
        return Err("scatter: mesh has zero surface area".into());
    }

    let mut out: Vec<Frame> = Vec::with_capacity(count);
    let max_attempts = count.saturating_mul(24).max(32);
    for attempt in 0..max_attempts {
        if out.len() >= count {
            break;
        }
        let h0 = splitmix64(seed ^ (attempt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let h1 = splitmix64(h0 ^ 0xBF58_476D_1CE4_E5B9);
        let h2 = splitmix64(h1 ^ 0x94D0_49BB_1331_11EB);
        let h3 = splitmix64(h2 ^ 0xD6E8_FEB8_6659_FD93);

        let target_a = hash_unit_f64(h0) * total_area;
        let ti = cum_area
            .partition_point(|&ca| ca < target_a)
            .min(tris.len() - 1);
        let r1 = hash_unit_f64(h1);
        let r2 = hash_unit_f64(h2);
        let sr1 = r1.sqrt();
        let w0 = 1.0 - sr1;
        let w1 = sr1 * (1.0 - r2);
        let w2 = sr1 * r2;

        let ([va, vb, vc], n) = tris[ti];
        let p = va * w0 + vb * w1 + vc * w2;
        if min_dist_sq > 0.0 && out.iter().any(|f| (f.origin - p).len_sq() < min_dist_sq) {
            continue;
        }
        let yaw = hash_unit_f64(h3) * 2.0 * PI;
        out.push(Frame::from_origin_normal_yaw(p, n, yaw, 1.0));
    }
    Ok(out)
}

/// Deterministic Möller–Trumbore downward (`-Z`) raycast onto `mesh` returning the highest hit `Frame`.
pub fn raycast_down_z(mesh: &PolyMesh, x: f64, y: f64, z_from: Option<f64>) -> Option<Frame> {
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return None;
    }
    let start_z = z_from.unwrap_or(bb.max.z + 10.0);
    let orig = Vec3::new(x, y, start_z);
    let dir = Vec3::new(0.0, 0.0, -1.0);

    let mut best_t = f64::INFINITY;
    let mut best_n = Vec3::Z;
    for fi in 0..mesh.faces.len() {
        for [a, b, c] in mesh.triangulate_face(fi) {
            let v0 = mesh.verts[a];
            let v1 = mesh.verts[b];
            let v2 = mesh.verts[c];
            if x < v0.x.min(v1.x).min(v2.x) - 1e-6
                || x > v0.x.max(v1.x).max(v2.x) + 1e-6
                || y < v0.y.min(v1.y).min(v2.y) - 1e-6
                || y > v0.y.max(v1.y).max(v2.y) + 1e-6
            {
                continue;
            }
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let h = dir.cross(e2);
            let det = e1.dot(h);
            if det.abs() < 1e-12 {
                continue;
            }
            let inv_det = 1.0 / det;
            let s = orig - v0;
            let u = inv_det * s.dot(h);
            if !(-1e-6..=1.0 + 1e-6).contains(&u) {
                continue;
            }
            let q = s.cross(e1);
            let v = inv_det * dir.dot(q);
            if v < -1e-6 || u + v > 1.0 + 1e-6 {
                continue;
            }
            let t = inv_det * e2.dot(q);
            if t >= 0.0 && t < best_t {
                best_t = t;
                let n = e1.cross(e2);
                best_n = if n.len_sq() > 1e-18 {
                    n.normalized()
                } else {
                    Vec3::Z
                };
            }
        }
    }

    if best_t.is_finite() {
        let hit_p = Vec3::new(x, y, start_z - best_t);
        Some(Frame::from_origin_normal_yaw(hit_p, best_n, 0.0, 1.0))
    } else {
        None
    }
}

/// Snap 2D/3D points downward onto `target` via Möller–Trumbore `-Z` raycast, applying normal `offset`.
pub fn snap_points_to_mesh(target: &PolyMesh, pts: &[Vec3], offset: f64) -> Vec<Frame> {
    let bb = target.aabb();
    let fallback_z = if bb.is_valid() { bb.min.z } else { 0.0 };
    pts.iter()
        .map(|&p| {
            if let Some(hit) = raycast_down_z(target, p.x, p.y, None) {
                Frame::from_origin_normal_yaw(hit.origin + hit.normal * offset, hit.normal, 0.0, 1.0)
            } else {
                Frame::from_origin_normal_yaw(
                    Vec3::new(p.x, p.y, fallback_z + offset),
                    Vec3::Z,
                    0.0,
                    1.0,
                )
            }
        })
        .collect()
}

fn orient_point_on_frame(
    p_local: Vec3,
    frame: &Frame,
    upright: f64,
    yaw_rad: f64,
    scale_fac: f64,
) -> Vec3 {
    let up_blend = Vec3::Z * upright + frame.normal * (1.0 - upright);
    let eff_n = if up_blend.len_sq() > 1e-14 {
        up_blend.normalized()
    } else {
        Vec3::Z
    };
    let eff_frame = Frame::from_axes(frame.origin, eff_n, frame.tangent, 1.0);
    let (sy, cy) = det_math::sin_cos(yaw_rad);
    let t_rot = eff_frame.tangent * cy + eff_frame.binormal * sy;
    let b_rot = eff_frame.normal.cross(t_rot).normalized();
    canon_vec3(
        eff_frame.origin
            + t_rot * (p_local.x * scale_fac)
            + b_rot * (p_local.y * scale_fac)
            + eff_frame.normal * (p_local.z * scale_fac),
    )
}

/// Anchor a mesh with its XY center at `(0,0)` and its bottom `min.z` at `0.0`.
fn anchor_mesh_bottom_center(mesh: &PolyMesh) -> PolyMesh {
    let mut m = mesh.clone();
    let bb = m.aabb();
    if bb.is_valid() {
        let c = bb.center();
        m.translate(Vec3::new(-c.x, -c.y, -bb.min.z));
    }
    m
}

/// Land a prop mesh onto `target` via `-Z` raycast (anchored by bottom center), applying `offset`,
/// `upright` blend (`0..=1`), and optional `z_min` floor clamp.
pub fn snap_mesh_to_target(
    prop: &PolyMesh,
    target: &PolyMesh,
    xy_opt: Option<(f64, f64)>,
    offset: f64,
    upright: f64,
    z_min: Option<f64>,
) -> Result<PolyMesh, String> {
    if prop.faces.is_empty() || target.faces.is_empty() {
        return Err("snap: empty mesh".into());
    }
    let bb = prop.aabb();
    let c = bb.center();
    let (qx, qy) = xy_opt.unwrap_or((c.x, c.y));
    let hit = raycast_down_z(target, qx, qy, None)
        .unwrap_or_else(|| Frame::from_origin_normal_yaw(Vec3::new(qx, qy, target.aabb().min.z), Vec3::Z, 0.0, 1.0));
    let up = upright.clamp(0.0, 1.0);
    let up_blend = Vec3::Z * up + hit.normal * (1.0 - up);
    let eff_n = if up_blend.len_sq() > 1e-14 {
        up_blend.normalized()
    } else {
        Vec3::Z
    };
    let placed_origin = hit.origin + eff_n * offset;
    let eff_frame = Frame::from_axes(placed_origin, eff_n, hit.tangent, 1.0);

    let mut out = anchor_mesh_bottom_center(prop);
    for v in &mut out.verts {
        *v = orient_point_on_frame(*v, &eff_frame, 0.0, 0.0, 1.0);
    }
    for tf in &mut out.tip_frames {
        let new_orig = orient_point_on_frame(tf.origin, &eff_frame, 0.0, 0.0, 1.0);
        let new_n = (eff_frame.tangent * tf.normal.x
            + eff_frame.binormal * tf.normal.y
            + eff_frame.normal * tf.normal.z)
            .normalized();
        let new_t = (eff_frame.tangent * tf.tangent.x
            + eff_frame.binormal * tf.tangent.y
            + eff_frame.normal * tf.tangent.z)
            .normalized();
        *tf = Frame::from_axes(new_orig, new_n, new_t, tf.scale);
    }
    if let Some(zfloor) = z_min {
        let out_bb = out.aabb();
        if out_bb.is_valid() && out_bb.min.z < zfloor {
            out.translate(Vec3::new(0.0, 0.0, zfloor - out_bb.min.z));
        }
    }
    out.ensure_outward_winding();
    Ok(out)
}

/// Place instances of `prop` onto `frames` with upright blend, seeded yaw/scale variation,
/// normal offset, and optional `z_min` clamping (Principle 3).
#[allow(clippy::too_many_arguments)]
pub fn place_on_frames(
    prop: &PolyMesh,
    frames: &[Frame],
    offset: f64,
    upright: f64,
    scale_var: f64,
    use_frame_scale: bool,
    yaw_jitter: bool,
    z_min: Option<f64>,
    union_all: bool,
    seed: u64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if prop.faces.is_empty() {
        return Err("place: empty prop mesh".into());
    }
    if frames.is_empty() {
        return Err("place: frames list is empty".into());
    }
    let anchored = anchor_mesh_bottom_center(prop);
    let up = upright.clamp(0.0, 1.0);
    let mut instances: Vec<PolyMesh> = Vec::with_capacity(frames.len());

    for (i, frame) in frames.iter().enumerate() {
        let idx = i as i64;
        let base_sc = if use_frame_scale { frame.scale } else { 1.0 };
        let sc = (base_sc * vary(1.0, scale_var.abs(), idx, seed ^ 0x1357_2468)).max(0.05);
        let yaw = if yaw_jitter {
            vary(0.0, PI, idx, seed ^ 0x2468_1357)
        } else {
            0.0
        };
        let mut shifted_frame = *frame;
        let up_blend = Vec3::Z * up + frame.normal * (1.0 - up);
        let eff_n = if up_blend.len_sq() > 1e-14 {
            up_blend.normalized()
        } else {
            Vec3::Z
        };
        shifted_frame.origin = canon_vec3(frame.origin + eff_n * offset);

        let mut inst = anchored.clone();
        for v in &mut inst.verts {
            *v = orient_point_on_frame(*v, &shifted_frame, up, yaw, sc);
        }
        if let Some(zf) = z_min {
            let ibb = inst.aabb();
            if ibb.is_valid() && ibb.min.z < zf {
                inst.translate(Vec3::new(0.0, 0.0, zf - ibb.min.z));
            }
        }
        inst.ensure_outward_winding();
        instances.push(inst);
    }

    let mut out = if union_all && instances.len() > 1 {
        let first = instances.remove(0);
        boolean_batch(&first, &instances, BoolOp::Union, None, op_id)?
    } else {
        let mut combined = instances.remove(0);
        for inst in instances {
            combined.append_mesh(&inst);
        }
        if frames.len() > 1 {
            combined.add_intent("socket-organic");
        }
        combined
    };
    out.ensure_outward_winding();
    Ok(out)
}

// ---------------------------------------------------------------------------
// Principle 4: Closed Manifold Vegetation Clusters (`tufts`)
// ---------------------------------------------------------------------------

/// Build a closed manifold grass/herb blade cluster (`shape = "cone"`).
/// Every blade is a closed tapered polygonal spindle (`WT=ok, NM=0, B=0`).
#[allow(clippy::too_many_arguments)]
pub fn make_tufts_cone(
    blades: usize,
    height: f64,
    width: f64,
    spread: f64,
    lean_deg: f64,
    curl: f64,
    facets: usize,
    seed: u64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    make_tufts_cone_with_tip(blades, height, width, spread, lean_deg, curl, facets, 0.0, seed, op_id)
}

/// Build a closed manifold grass/herb blade cluster (`shape = "cone"`) with optional
/// blunt tip width ratio `tip_ratio` in `0.0..=0.85` (`0.0` produces pointed spindles;
/// `> 0.0` terminates each blade in a closed bevel cap, avoiding hairline spikes).
#[allow(clippy::too_many_arguments)]
pub fn make_tufts_cone_with_tip(
    blades: usize,
    height: f64,
    width: f64,
    spread: f64,
    lean_deg: f64,
    curl: f64,
    facets: usize,
    tip_ratio: f64,
    seed: u64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !height.is_finite() || height <= 1e-6 || !width.is_finite() || width <= 1e-6 {
        return Err("tufts('cone') requires positive height and width".into());
    }
    if !tip_ratio.is_finite() || !(0.0..=0.85).contains(&tip_ratio) {
        return Err(format!("tufts('cone') requires tip_ratio in 0.0..=0.85 (got {tip_ratio})"));
    }
    let blades = blades.clamp(1, 32);
    let facets = facets.clamp(3, 12);
    let ga_rad = det_math::to_radians(GOLDEN_ANGLE_DEG);
    let mut out = PolyMesh::new();

    for bi in 0..blades {
        let b_idx = bi as i64;
        let az = (bi as f64) * ga_rad + vary(0.0, 0.28, b_idx, seed ^ 0x1111);
        let (sa, ca) = det_math::sin_cos(az);
        let rad_dir = Vec3::new(ca, sa, 0.0);
        let lat_dir = Vec3::new(-sa, ca, 0.0);

        let bh = height * vary(1.0, 0.25, b_idx, seed ^ 0x2222).clamp(0.55, 1.35);
        let bw = (width * vary(1.0, 0.20, b_idx, seed ^ 0x3333)).max(0.005);
        let bthick = (bw * 0.56).max(0.004);
        let lean = det_math::to_radians(
            (lean_deg * vary(1.0, 0.30, b_idx, seed ^ 0x4444)).clamp(4.0, 58.0),
        );
        let ring_offset = spread * ((bi as f64) + 0.3) / (blades as f64)
            + bw * 0.22
            + 0.002 * (bi as f64 + 1.0);
        let base_c = rad_dir * ring_offset;

        // Spine with gentle outward lean and tip arch
        let lean_vec = rad_dir * det_math::sin(lean) + Vec3::new(0.0, 0.0, det_math::cos(lean));
        let mut single = PolyMesh::new();
        let v_root = single.add_vert(canon_vec3(base_c));
        let (rings_data, p_tip): (Vec<(Vec3, (f64, f64))>, Vec3) = if tip_ratio > 1e-6 {
            let tr = tip_ratio;
            let p1 = base_c + lean_vec * (bh * 0.30);
            let p2 = base_c + lean_vec * (bh * 0.62) + rad_dir * (curl * bh * 0.20);
            let p3 = base_c + lean_vec * (bh * 0.85) + rad_dir * (curl * bh * 0.42);
            let p4 = base_c + lean_vec * (bh * 0.96) + rad_dir * (curl * bh * 0.54);
            let tip = base_c + lean_vec * bh + rad_dir * (curl * bh * 0.58);
            let data = vec![
                (p1, (bw * 0.48, bthick * 0.48)),
                (p2, (bw * (0.40 + 0.08 * tr), bthick * (0.40 + 0.08 * tr))),
                (p3, (bw * (0.20 + 0.22 * tr), bthick * (0.20 + 0.22 * tr))),
                (p4, (bw * (0.50 * tr), bthick * (0.50 * tr))),
            ];
            (data, tip)
        } else {
            let p1 = base_c + lean_vec * (bh * 0.34);
            let p2 = base_c + lean_vec * (bh * 0.68) + rad_dir * (curl * bh * 0.22);
            let p3 = base_c + lean_vec * (bh * 0.90) + rad_dir * (curl * bh * 0.45);
            let tip = base_c + lean_vec * bh + rad_dir * (curl * bh * 0.58);
            let data = vec![
                (p1, (bw * 0.48, bthick * 0.48)),
                (p2, (bw * 0.42, bthick * 0.42)),
                (p3, (bw * 0.18, bthick * 0.18)),
            ];
            (data, tip)
        };

        let n_rings = rings_data.len();
        let mut rings = Vec::with_capacity(n_rings);
        for (ri, &(cp, (rx, ry))) in rings_data.iter().enumerate() {
            let next_p = if ri + 1 < n_rings { rings_data[ri + 1].0 } else { p_tip };
            let tan_z = (next_p - cp).normalized();
            let b_rad = lat_dir.cross(tan_z).normalized();
            let mut ring = Vec::with_capacity(facets);
            for fi in 0..facets {
                let ang = 2.0 * PI * (fi as f64) / (facets as f64);
                let (sf, cf) = det_math::sin_cos(ang);
                let vp = canon_vec3(cp + lat_dir * (rx * cf) + b_rad * (ry * sf));
                ring.push(single.add_vert(vp));
            }
            rings.push(ring);
        }
        let v_tip = single.add_vert(canon_vec3(p_tip));

        for fi in 0..facets {
            let nf = (fi + 1) % facets;
            single.add_face(smallvec![v_root, rings[0][nf], rings[0][fi]], op_id, Some("foliage"));
            for ri in 0..(n_rings - 1) {
                single.add_face(
                    smallvec![rings[ri][fi], rings[ri][nf], rings[ri + 1][nf], rings[ri + 1][fi]],
                    op_id,
                    Some("foliage"),
                );
            }
            single.add_face(smallvec![rings[n_rings - 1][fi], rings[n_rings - 1][nf], v_tip], op_id, Some("foliage"));
        }
        single.ensure_outward_winding();
        out.append_mesh(&single);
    }

    let bb = out.aabb();
    if bb.is_valid() {
        out.translate(Vec3::new(0.0, 0.0, -bb.min.z));
    }
    if blades > 1 {
        out.add_intent("socket-organic");
    }
    out.ensure_outward_winding();
    Ok(out)
}

/// Build a closed, watertight subdivided icosphere/octahedron puff lobe centered near `(0,0,0)`.
fn make_subdivided_octa_lobe(
    rx: f64,
    ry: f64,
    rz: f64,
    amp: f64,
    detail: usize,
    seed: u64,
    op_id: u32,
) -> PolyMesh {
    let mut verts = vec![
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
    ];
    let mut tris: Vec<[usize; 3]> = vec![
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];

    let passes = detail.clamp(1, 3);
    for _ in 0..passes {
        let mut mid_cache = crate::det_math::EdgeUsizeMap::new();
        let mut get_mid = |u: usize, v: usize, verts: &mut Vec<Vec3>| -> usize {
            let k = edge_key(u, v);
            if let Some(id) = mid_cache.get(k) {
                return id;
            }
            let p = ((verts[u] + verts[v]) * 0.5).normalized();
            let id = verts.len();
            verts.push(p);
            mid_cache.insert(k, id);
            id
        };
        let mut next_tris = Vec::with_capacity(tris.len() * 4);
        for [a, b, c] in tris {
            let ab = get_mid(a, b, &mut verts);
            let bc = get_mid(b, c, &mut verts);
            let ca = get_mid(c, a, &mut verts);
            next_tris.push([a, ab, ca]);
            next_tris.push([ab, b, bc]);
            next_tris.push([ca, bc, c]);
            next_tris.push([ab, bc, ca]);
        }
        tris = next_tris;
    }

    let mut m = PolyMesh::new();
    for p in verts {
        // Flattened bottom, billowy organic upper cloud cushion
        let z_mod = if p.z < 0.0 { p.z * 0.50 } else { p.z };
        let disp = if amp.abs() > 1e-12 {
            1.0 + amp * fbm_3d(p * 1.9, 3, 2.05, 0.5, seed)
        } else {
            1.0
        };
        let r_scale = disp.clamp(0.65, 1.40);
        let q = canon_vec3(Vec3::new(p.x * rx * r_scale, p.y * ry * r_scale, z_mod * rz * r_scale));
        m.add_vert(q);
    }
    for t in tris {
        m.add_face(SmallVec::from_slice(&t), op_id, Some("canopy"));
    }
    m.ensure_outward_winding();
    m
}

/// Build a closed manifold cloud-pad foliage cushion cluster (`shape = "pad"`, Principle 4).
pub fn make_tufts_pad(
    lobes: usize,
    width: f64,
    height: f64,
    amp: f64,
    detail: usize,
    seed: u64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !width.is_finite() || width <= 1e-6 || !height.is_finite() || height <= 1e-6 {
        return Err("tufts('pad') requires positive width and height".into());
    }
    let lobes = lobes.clamp(1, 12);
    let detail = detail.clamp(1, 3);
    let ga_rad = det_math::to_radians(GOLDEN_ANGLE_DEG);
    let mut out = PolyMesh::new();

    // Central core lobe
    let rx0 = width * 0.42;
    let ry0 = width * 0.36;
    let rz0 = height * 0.62;
    let core = make_subdivided_octa_lobe(rx0, ry0, rz0, amp, detail, seed ^ 0x1010, op_id);
    out.append_mesh(&core);

    // Satellite billowy cushion lobes arranged in golden spiral around perimeter
    let sat_count = lobes - 1;
    for si in 0..sat_count {
        let s_idx = si as i64;
        let az = (si as f64) * ga_rad + vary(0.0, 0.32, s_idx, seed ^ 0x2020);
        let (s, c) = det_math::sin_cos(az);
        let radial = width * (0.24 + 0.14 * ((si % 2) as f64)) * vary(1.0, 0.18, s_idx, seed ^ 0x3030);
        let lrx = width * vary(0.29, 0.06, s_idx, seed ^ 0x4040).max(0.05);
        let lry = width * vary(0.25, 0.05, s_idx, seed ^ 0x5050).max(0.05);
        let lrz = height * vary(0.46, 0.10, s_idx, seed ^ 0x6060).max(0.03);
        let dz = height * vary(-0.04, 0.10, s_idx, seed ^ 0x7070);

        let mut lobe = make_subdivided_octa_lobe(
            lrx,
            lry,
            lrz,
            amp * 1.1,
            detail,
            seed ^ ((si as u64 + 2).wrapping_mul(0x9E37_79B9)),
            op_id,
        );
        lobe.rotate_deg(0.0, 0.0, det_math::to_degrees(az));
        lobe.translate(Vec3::new(radial * c, radial * s, dz));
        out.append_mesh(&lobe);
    }

    let bb = out.aabb();
    if bb.is_valid() {
        out.translate(Vec3::new(0.0, 0.0, -bb.min.z));
    }
    if lobes > 1 {
        out.add_intent("socket-organic");
    }
    out.ensure_outward_winding();
    Ok(out)
}

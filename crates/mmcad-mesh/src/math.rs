//! Deterministic pure-Rust double-precision vector math, Garland-Heckbert
//! symmetric 4x4 quadrics, deterministic trigonometry, and SHA-256 hashing.

use mmcad_ir::{IrMesh, IrScene};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

pub const PI: f64 = std::f64::consts::PI;
pub const TAU: f64 = std::f64::consts::TAU;
pub const FRAC_PI_2: f64 = std::f64::consts::FRAC_PI_2;

/// Canonicalize `-0.0` to `+0.0` for bit-exact determinism.
#[inline]
pub fn canon_f64(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

/// Canonicalize `-0.0f32` to `+0.0f32` for bit-exact determinism.
#[inline]
pub fn canon_f32(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

/// Pure-Rust deterministic `sin` and `cos` via Cody-Waite-style reduction + Taylor series.
/// Avoids platform `libm` divergence across native targets.
pub fn det_sin_cos(rad: f64) -> (f64, f64) {
    if !rad.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let q = (rad / FRAC_PI_2).round();
    let r = rad - q * FRAC_PI_2;
    let r2 = r * r;

    // sin(r) Taylor up to r^15 / 15! (err < 1e-16 on |r| <= pi/4)
    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5040.0
                        + r2 * (1.0 / 362_880.0
                            + r2 * (-1.0 / 39_916_800.0
                                + r2 * (1.0 / 6_227_020_800.0
                                    + r2 * (-1.0 / 1_307_674_368_000.0))))))));

    // cos(r) Taylor up to r^14 / 14! (err < 1e-16 on |r| <= pi/4)
    let c = 1.0
        + r2 * (-0.5
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0
                    + r2 * (1.0 / 40_320.0
                        + r2 * (-1.0 / 3_628_800.0
                            + r2 * (1.0 / 479_001_600.0
                                + r2 * (-1.0 / 87_178_291_200.0)))))));

    let quad = (q as i64).rem_euclid(4);
    let (sn, cs) = match quad {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    (canon_f64(sn), canon_f64(cs))
}

/// Deterministic `cos(deg)` handling exact right/straight angles without rounding drift.
pub fn det_cos_deg(deg: f64) -> f64 {
    if !deg.is_finite() {
        return f64::NAN;
    }
    let norm = deg.rem_euclid(360.0);
    if (norm - 0.0).abs() < 1e-15 || (norm - 360.0).abs() < 1e-15 {
        return 1.0;
    }
    if (norm - 90.0).abs() < 1e-15 || (norm - 270.0).abs() < 1e-15 {
        return 0.0;
    }
    if (norm - 180.0).abs() < 1e-15 {
        return -1.0;
    }
    det_sin_cos(norm * (PI / 180.0)).1
}

/// Deterministic `atan(x)` via argument reduction + degree-19 Taylor polynomial on `|t| <= tan(pi/12)`.
fn det_atan_unit(x: f64) -> f64 {
    // Reduce into [0, tan(pi/12)] where tan(pi/6) = 1/sqrt(3)
    const TAN_PI_12: f64 = 0.267_949_192_431_122_7;
    const TAN_PI_6: f64 = 0.577_350_269_189_625_7;
    const PI_6: f64 = PI / 6.0;
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let mut a = x.abs();
    let mut shift = 0.0;
    let mut inv = false;
    if a > 1.0 {
        a = 1.0 / a;
        inv = true;
    }
    if a > TAN_PI_12 {
        a = (a - TAN_PI_6) / (1.0 + a * TAN_PI_6);
        shift = PI_6;
    }
    let a2 = a * a;
    let poly = a
        * (1.0
            + a2 * (-1.0 / 3.0
                + a2 * (1.0 / 5.0
                    + a2 * (-1.0 / 7.0
                        + a2 * (1.0 / 9.0
                            + a2 * (-1.0 / 11.0
                                + a2 * (1.0 / 13.0
                                    + a2 * (-1.0 / 15.0
                                        + a2 * (1.0 / 17.0
                                            + a2 * (-1.0 / 19.0
                                                + a2 * (1.0 / 21.0
                                                    + a2 * (-1.0 / 23.0))))))))))));
    let mut res = poly + shift;
    if inv {
        res = FRAC_PI_2 - res;
    }
    canon_f64(sign * res)
}

/// Deterministic `acos(x)` on `[-1, 1]` using `atan2(sqrt(1 - x^2), x)`.
pub fn det_acos(x: f64) -> f64 {
    let xc = x.clamp(-1.0, 1.0);
    if xc >= 1.0 {
        return 0.0;
    }
    if xc <= -1.0 {
        return PI;
    }
    let s = (1.0 - xc * xc).max(0.0).sqrt();
    if xc > 0.0 {
        det_atan_unit(s / xc)
    } else if xc < 0.0 {
        PI - det_atan_unit(s / (-xc))
    } else {
        FRAC_PI_2
    }
}

/// Deterministic `atan2(y, x)` without host `libm`.
pub fn det_atan2(y: f64, x: f64) -> f64 {
    if x > 0.0 {
        det_atan_unit(y / x)
    } else if x < 0.0 {
        if y >= 0.0 {
            det_atan_unit(y / x) + PI
        } else {
            det_atan_unit(y / x) - PI
        }
    } else if y > 0.0 {
        FRAC_PI_2
    } else if y < 0.0 {
        -FRAC_PI_2
    } else {
        0.0
    }
}

/// Deterministic 3D double-precision vector.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn from_array(a: [f64; 3]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
        }
    }

    #[inline]
    pub fn to_array(self) -> [f64; 3] {
        [canon_f64(self.x), canon_f64(self.y), canon_f64(self.z)]
    }

    #[inline]
    pub fn to_f32_array(self) -> [f32; 3] {
        [
            canon_f32(self.x as f32),
            canon_f32(self.y as f32),
            canon_f32(self.z as f32),
        ]
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    #[inline]
    pub fn len_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn len(self) -> f64 {
        self.len_sq().sqrt()
    }

    #[inline]
    pub fn dist_sq(self, rhs: Self) -> f64 {
        (self - rhs).len_sq()
    }

    #[inline]
    pub fn dist(self, rhs: Self) -> f64 {
        self.dist_sq(rhs).sqrt()
    }

    #[inline]
    pub fn normalized_or_zero(self) -> Self {
        let l = self.len();
        if l > 1e-18 && l.is_finite() {
            Self::new(canon_f64(self.x / l), canon_f64(self.y / l), canon_f64(self.z / l))
        } else {
            Self::ZERO
        }
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    #[inline]
    pub fn min(self, rhs: Self) -> Self {
        Self::new(self.x.min(rhs.x), self.y.min(rhs.y), self.z.min(rhs.z))
    }

    #[inline]
    pub fn max(self, rhs: Self) -> Self {
        Self::new(self.x.max(rhs.x), self.y.max(rhs.y), self.z.max(rhs.z))
    }

    #[inline]
    pub fn component(self, axis: usize) -> f64 {
        match axis {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }

    #[inline]
    pub fn abs(self) -> Self {
        Self::new(self.x.abs(), self.y.abs(), self.z.abs())
    }

    /// Build a deterministic orthonormal tangent basis `(e1, e2)` perpendicular to unit normal `self`.
    pub fn orthonormal_basis(self) -> (Self, Self) {
        let ref_axis = if self.x.abs() < 0.8 { Self::X } else { Self::Y };
        let e1 = self.cross(ref_axis).normalized_or_zero();
        let e2 = self.cross(e1).normalized_or_zero();
        (e1, e2)
    }

    /// Rotate by intrinsic/extrinsic XYZ Euler angles in degrees (matching `mmcad-core`).
    pub fn rotate_euler_xyz_deg(self, rx_deg: f64, ry_deg: f64, rz_deg: f64) -> Self {
        let d2r = PI / 180.0;
        let (sx, cx) = det_sin_cos(rx_deg * d2r);
        let (sy, cy) = det_sin_cos(ry_deg * d2r);
        let (sz, cz) = det_sin_cos(rz_deg * d2r);
        let v1 = Self::new(self.x, self.y * cx - self.z * sx, self.y * sx + self.z * cx);
        let v2 = Self::new(v1.x * cy + v1.z * sy, v1.y, -v1.x * sy + v1.z * cy);
        Self::new(v2.x * cz - v2.y * sz, v2.x * sz + v2.y * cz, v2.z)
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Div<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

/// Axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            max: Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        }
    }

    pub fn from_points(pts: &[Vec3]) -> Option<Self> {
        let &first = pts.first()?;
        let mut bb = Self {
            min: first,
            max: first,
        };
        for &p in &pts[1..] {
            bb.include(p);
        }
        Some(bb)
    }

    #[inline]
    pub fn include(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    pub fn size(self) -> Vec3 {
        self.max - self.min
    }

    #[inline]
    pub fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    #[inline]
    pub fn diag(self) -> f64 {
        self.size().len()
    }

    #[inline]
    pub fn dist_sq_to_point(self, p: Vec3) -> f64 {
        let cx = p.x.clamp(self.min.x, self.max.x);
        let cy = p.y.clamp(self.min.y, self.max.y);
        let cz = p.z.clamp(self.min.z, self.max.z);
        p.dist_sq(Vec3::new(cx, cy, cz))
    }
}

/// Garland-Heckbert symmetric 4x4 fundamental error quadric matrix stored as upper triangle:
/// `[q00, q01, q02, q03, q11, q12, q13, q22, q23, q33]`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SymMat4(pub [f64; 10]);

impl SymMat4 {
    pub const ZERO: Self = Self([0.0; 10]);

    /// Construct weighted plane quadric `weight * p * p^T` for plane `n.x*x + n.y*y + n.z*z + d = 0`.
    #[inline]
    pub fn from_plane(n: Vec3, d: f64, weight: f64) -> Self {
        let a = n.x;
        let b = n.y;
        let c = n.z;
        Self([
            weight * a * a,
            weight * a * b,
            weight * a * c,
            weight * a * d,
            weight * b * b,
            weight * b * c,
            weight * b * d,
            weight * c * c,
            weight * c * d,
            weight * d * d,
        ])
    }

    /// Construct a quadric from a plane through point `pt` with unit normal `n`.
    #[inline]
    pub fn from_point_normal(pt: Vec3, n: Vec3, weight: f64) -> Self {
        let d = -n.dot(pt);
        Self::from_plane(n, d, weight)
    }

    #[inline]
    pub fn add_mat(self, other: Self) -> Self {
        let mut out = [0.0; 10];
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = self.0[i] + other.0[i];
        }
        Self(out)
    }

    /// Evaluate homogeneous quadratic form `[p, 1]^T Q [p, 1]`, clamped to `>= 0`.
    #[inline]
    pub fn evaluate(&self, p: Vec3) -> f64 {
        let q = &self.0;
        let x = p.x;
        let y = p.y;
        let z = p.z;
        let val = q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9];
        if val.is_finite() {
            canon_f64(val.max(0.0))
        } else {
            f64::INFINITY
        }
    }

    /// Solve `A * x = -b` for the upper-left 3x3 symmetric block using partial-pivot elimination.
    pub fn solve_optimal(&self, det_eps: f64) -> Option<Vec3> {
        let q = &self.0;
        let det = q[0] * (q[4] * q[7] - q[5] * q[5])
            - q[1] * (q[1] * q[7] - q[5] * q[2])
            + q[2] * (q[1] * q[5] - q[4] * q[2]);
        let scale = (q[0].abs() + q[4].abs() + q[7].abs()).max(1e-12);
        if !det.is_finite() || det.abs() <= det_eps * scale * scale * scale {
            return None;
        }
        let mut m = [
            [q[0], q[1], q[2], -q[3]],
            [q[1], q[4], q[5], -q[6]],
            [q[2], q[5], q[7], -q[8]],
        ];
        for col in 0..3 {
            let mut pivot = col;
            let mut best = m[col][col].abs();
            for (row, r_vals) in m.iter().enumerate().skip(col + 1) {
                let v = r_vals[col].abs();
                if v > best {
                    best = v;
                    pivot = row;
                }
            }
            if best <= 1e-18 {
                return None;
            }
            if pivot != col {
                m.swap(col, pivot);
            }
            let diag = m[col][col];
            let pivot_row = m[col];
            for row_vals in m.iter_mut().skip(col + 1) {
                let factor = row_vals[col] / diag;
                row_vals[col] = 0.0;
                for (dst, pv) in row_vals.iter_mut().zip(pivot_row.iter()).skip(col + 1) {
                    *dst -= factor * *pv;
                }
            }
        }
        let z = m[2][3] / m[2][2];
        let y = (m[1][3] - m[1][2] * z) / m[1][1];
        let x = (m[0][3] - m[0][1] * y - m[0][2] * z) / m[0][0];
        let p = Vec3::new(canon_f64(x), canon_f64(y), canon_f64(z));
        if p.is_finite() {
            Some(p)
        } else {
            None
        }
    }

    /// Minimize `f(t) = ((1-t)a + t*b)^T Q ((1-t)a + t*b)` over `t in [0, 1]`.
    /// Returns `(best_point, t_clamped, cost)`.
    pub fn minimize_on_segment(&self, a: Vec3, b: Vec3) -> (Vec3, f64, f64) {
        let d = b - a;
        let q = &self.0;
        // A * d
        let adx = q[0] * d.x + q[1] * d.y + q[2] * d.z;
        let ady = q[1] * d.x + q[4] * d.y + q[5] * d.z;
        let adz = q[2] * d.x + q[5] * d.y + q[7] * d.z;
        let d_ad = d.x * adx + d.y * ady + d.z * adz;

        let mut best_t = 0.0;
        let mut best_p = a;
        let mut best_c = self.evaluate(a);

        let cb = self.evaluate(b);
        if cb < best_c {
            best_t = 1.0;
            best_p = b;
            best_c = cb;
        }

        let mid_p = (a + b) * 0.5;
        let cm = self.evaluate(mid_p);
        if cm < best_c {
            best_t = 0.5;
            best_p = mid_p;
            best_c = cm;
        }

        if d_ad > 1e-18 && d_ad.is_finite() {
            let a_ad_plus_bd = a.x * adx + a.y * ady + a.z * adz + q[3] * d.x + q[6] * d.y + q[8] * d.z;
            let t = (-a_ad_plus_bd / d_ad).clamp(0.0, 1.0);
            let p = a + d * t;
            let c = self.evaluate(p);
            if c < best_c {
                best_t = canon_f64(t);
                best_p = p;
                best_c = c;
            }
        }

        (
            Vec3::new(canon_f64(best_p.x), canon_f64(best_p.y), canon_f64(best_p.z)),
            canon_f64(best_t),
            canon_f64(best_c),
        )
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 digest.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
        0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
        0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
        0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
        0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
        0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
        0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
        0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9 + 63) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.as_chunks::<64>().0 {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// SHA-256 digest represented as `"sha256:<64 lowercase hex>"`.
pub fn sha256_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = sha256_bytes(data);
    let mut s = String::with_capacity(7 + 64);
    s.push_str("sha256:");
    for b in digest {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn push_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&canon_f64(v).to_le_bytes());
}

fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&canon_f32(v).to_le_bytes());
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_mesh_hash_bytes(buf: &mut Vec<u8>, mesh: &IrMesh) {
    buf.extend_from_slice(&(mesh.verts.len() as u64).to_le_bytes());
    for v in &mesh.verts {
        for &c in v {
            push_f64(buf, c);
        }
    }
    buf.extend_from_slice(&(mesh.materials.len() as u64).to_le_bytes());
    for m in &mesh.materials {
        push_str(buf, &m.name);
        for &c in &m.base_color {
            push_f32(buf, c);
        }
        push_f32(buf, m.metallic);
        push_f32(buf, m.roughness);
    }
    buf.extend_from_slice(&(mesh.faces.len() as u64).to_le_bytes());
    for f in &mesh.faces {
        buf.extend_from_slice(&(f.verts.len() as u64).to_le_bytes());
        for &vi in &f.verts {
            buf.extend_from_slice(&(vi as u64).to_le_bytes());
        }
        buf.extend_from_slice(&f.mat_id.to_le_bytes());
        match &f.slot {
            Some(s) => {
                buf.push(1);
                push_str(buf, s);
            }
            None => buf.push(0),
        }
        buf.extend_from_slice(&(f.uvs.len() as u64).to_le_bytes());
        for uv in &f.uvs {
            push_f32(buf, uv[0]);
            push_f32(buf, uv[1]);
        }
        buf.extend_from_slice(&(f.normals.len() as u64).to_le_bytes());
        for n in &f.normals {
            push_f32(buf, n[0]);
            push_f32(buf, n[1]);
            push_f32(buf, n[2]);
        }
        buf.extend_from_slice(&(f.colors.len() as u64).to_le_bytes());
        for c in &f.colors {
            for &ch in c {
                push_f32(buf, ch);
            }
        }
    }
}

/// Deterministic SHA-256 content hash over canonicalized mesh geometry, UVs, normals, and materials.
pub fn mesh_content_hash(mesh: &IrMesh) -> String {
    let mut buf = Vec::with_capacity(mesh.verts.len() * 24 + mesh.faces.len() * 48 + 32);
    write_mesh_hash_bytes(&mut buf, mesh);
    sha256_hex(&buf)
}

/// Deterministic SHA-256 content hash over an entire [`IrScene`].
pub fn scene_content_hash(scene: &IrScene) -> String {
    let mut buf = Vec::new();
    push_str(&mut buf, scene.unit.as_str());
    buf.extend_from_slice(&(scene.meshes.len() as u64).to_le_bytes());
    for m in &scene.meshes {
        write_mesh_hash_bytes(&mut buf, m);
    }
    buf.extend_from_slice(&(scene.nodes.len() as u64).to_le_bytes());
    for n in &scene.nodes {
        push_str(&mut buf, &n.name);
        match n.mesh_index {
            Some(mi) => {
                buf.push(1);
                buf.extend_from_slice(&(mi as u64).to_le_bytes());
            }
            None => buf.push(0),
        }
        for &c in &n.transform.translation {
            push_f64(&mut buf, c);
        }
        for &c in &n.transform.rotation_deg {
            push_f64(&mut buf, c);
        }
        for &c in &n.transform.scale {
            push_f64(&mut buf, c);
        }
        match n.parent {
            Some(p) => {
                buf.push(1);
                buf.extend_from_slice(&(p as u64).to_le_bytes());
            }
            None => buf.push(0),
        }
    }
    sha256_hex(&buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_fips_vector_and_trig() {
        assert_eq!(
            sha256_hex(b"abc"),
            "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!((det_cos_deg(0.0) - 1.0).abs() < 1e-15);
        assert!(det_cos_deg(90.0).abs() < 1e-15);
        assert!((det_cos_deg(180.0) + 1.0).abs() < 1e-15);
        assert!((det_cos_deg(60.0) - 0.5).abs() < 1e-14);
        assert!((det_acos(0.5) - PI / 3.0).abs() < 1e-14);
        assert!((det_atan2(1.0, 1.0) - PI / 4.0).abs() < 1e-14);
    }

    #[test]
    fn test_sym_mat4_optimal_corner() {
        let q = SymMat4::from_point_normal(Vec3::new(2.0, 0.0, 0.0), Vec3::X, 1.0)
            .add_mat(SymMat4::from_point_normal(Vec3::new(0.0, 3.0, 0.0), Vec3::Y, 1.0))
            .add_mat(SymMat4::from_point_normal(Vec3::new(0.0, 0.0, 4.0), Vec3::Z, 1.0));
        let opt = q.solve_optimal(1e-12).unwrap();
        assert!(opt.dist(Vec3::new(2.0, 3.0, 4.0)) < 1e-12);
        assert!(q.evaluate(opt) < 1e-24);
    }
}

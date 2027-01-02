//! Clean-room deterministic IEEE-754 math, Fritsch-Carlson monotone cubic Hermite
//! interpolation, and Wang et al. (2008) double-reflection Rotation Minimizing Frames.
//!
//! Uses zero host `libm` transcendental calls and zero hardware FMA so native targets
//! and `wasm32-unknown-unknown` produce bit-identical geometry and `.glb` outputs.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

pub const PI: f64 = f64::from_bits(0x4009_21fb_5444_2d18);
pub const TAU: f64 = f64::from_bits(0x4019_21fb_5444_2d18);
pub const FRAC_PI_2: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_39ef);
const LN2_LO: f64 = f64::from_bits(0x3c7a_bc9e_3b39_803f);
const INV_LN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
const SQRT_2: f64 = f64::from_bits(0x3ff6_a09e_667f_3bcd);
const FRAC_1_SQRT_2: f64 = f64::from_bits(0x3fe6_a09e_667f_3bcd);
const TAN_PI_12: f64 = 0.267_949_192_431_122_7;
const TAN_PI_6: f64 = 0.577_350_269_189_625_7;
const PI_6: f64 = f64::from_bits(0x3fe0_c152_382d_7366);

/// Canonicalize `-0.0` to `+0.0` for bit-exact serialization.
#[inline]
pub fn canon_f64(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

/// Canonicalize `-0.0f32` to `+0.0f32` for bit-exact serialization.
#[inline]
pub fn canon_f32(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[inline]
pub fn deg_to_rad(deg: f64) -> f64 {
    deg * (PI / 180.0)
}

#[inline]
pub fn smoothstep01(t: f64) -> f64 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Wrap an angle in radians to `[-pi, pi]`.
#[inline]
pub fn wrap_angle_pi(rad: f64) -> f64 {
    let mut a = rad - TAU * ((rad + PI) / TAU).floor();
    if a > PI {
        a -= TAU;
    } else if a < -PI {
        a += TAU;
    }
    canon_f64(a)
}

/// Deterministic `sin` and `cos` via quadrant reduction and Taylor series.
pub fn det_sin_cos(rad: f64) -> (f64, f64) {
    if !rad.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let q = (rad / FRAC_PI_2).round();
    let r = rad - q * FRAC_PI_2;
    let r2 = r * r;

    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5_040.0
                        + r2 * (1.0 / 362_880.0
                            + r2 * (-1.0 / 39_916_800.0
                                + r2 * (1.0 / 6_227_020_800.0
                                    + r2 * (-1.0 / 1_307_674_368_000.0))))))));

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

/// Deterministic `sin`/`cos` at exact fraction `j / segs` of a full turn,
/// returning exact axis values at quarter turns when `4 * j % segs == 0`.
pub fn det_sin_cos_turn(j: usize, segs: usize) -> (f64, f64) {
    let jj = j % segs;
    let q4 = jj.checked_mul(4);
    if let Some(num) = q4 {
        if num % segs == 0 {
            return match (num / segs) & 3 {
                0 => (0.0, 1.0),
                1 => (1.0, 0.0),
                2 => (0.0, -1.0),
                _ => (-1.0, 0.0),
            };
        }
    }
    det_sin_cos(TAU * (jj as f64) / (segs as f64))
}

fn det_atan_unit(x: f64) -> f64 {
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

/// Deterministic `atan2(y, x)` without host `libm`.
#[allow(dead_code)]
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

/// Deterministic `acos(x)` on `[-1, 1]`.
#[allow(dead_code)]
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

/// Deterministic natural logarithm for positive finite IEEE-754 doubles.
pub fn det_ln(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x == 1.0 {
        return 0.0;
    }
    let mut bits = x.to_bits();
    let mut exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    // Handle subnormals cleanly by scaling up by 2^54.
    if exp == -1023 {
        let scaled = x * f64::from_bits((1023 + 54u64) << 52);
        bits = scaled.to_bits();
        exp = ((bits >> 52) & 0x7ff) as i32 - 1023 - 54;
    }
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > SQRT_2 {
        m *= 0.5;
        exp += 1;
    } else if m < FRAC_1_SQRT_2 {
        m *= 2.0;
        exp -= 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let series = 1.0
        + u2 * (1.0 / 3.0
            + u2 * (1.0 / 5.0
                + u2 * (1.0 / 7.0
                    + u2 * (1.0 / 9.0
                        + u2 * (1.0 / 11.0
                            + u2 * (1.0 / 13.0
                                + u2 * (1.0 / 15.0
                                    + u2 * (1.0 / 17.0
                                        + u2 * (1.0 / 19.0
                                            + u2 * (1.0 / 21.0
                                                + u2 * (1.0 / 23.0
                                                    + u2 * (1.0 / 25.0))))))))))));
    let kf = exp as f64;
    canon_f64((kf * LN2_HI + 2.0 * u * series) + kf * LN2_LO)
}

#[inline]
fn exp2_int(k: i32) -> f64 {
    if k > 1023 {
        f64::INFINITY
    } else if k >= -1022 {
        f64::from_bits(((k + 1023) as u64) << 52)
    } else if k >= -1074 {
        f64::from_bits(1u64 << ((k + 1074) as u32))
    } else {
        0.0
    }
}

/// Deterministic base-e exponential without host `libm`.
pub fn det_exp(y: f64) -> f64 {
    if y.is_nan() {
        return f64::NAN;
    }
    if y > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if y < -745.133_219_101_941_2 {
        return 0.0;
    }
    if y == 0.0 {
        return 1.0;
    }
    let kf = (y * INV_LN2).round();
    let k = kf as i32;
    let r = (y - kf * LN2_HI) - kf * LN2_LO;
    let poly = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0
                            + r * (1.0 / 720.0
                                + r * (1.0 / 5_040.0
                                    + r * (1.0 / 40_320.0
                                        + r * (1.0 / 362_880.0
                                            + r * (1.0 / 3_628_800.0
                                                + r * (1.0 / 39_916_800.0
                                                    + r * (1.0 / 479_001_600.0
                                                        + r * (1.0 / 6_227_020_800.0)))))))))))));
    if k > 1023 {
        // Scale in two steps so `2^k` never overflows prematurely when `poly < 1`.
        canon_f64((poly * exp2_int(k - 512)) * exp2_int(512))
    } else if k < -1022 {
        canon_f64((poly * exp2_int(k + 512)) * exp2_int(-512))
    } else {
        canon_f64(poly * exp2_int(k))
    }
}

/// Deterministic `base^exp` for non-negative `base` and finite `exp`.
pub fn det_powf(base: f64, exp: f64) -> f64 {
    if exp == 0.0 || base == 1.0 {
        return 1.0;
    }
    if base <= 0.0 {
        if base == 0.0 && exp > 0.0 {
            return 0.0;
        }
        return f64::NAN;
    }
    if exp == 1.0 {
        return base;
    }
    if exp == 2.0 {
        return base * base;
    }
    if exp == 0.5 {
        return base.sqrt();
    }
    if exp == 0.25 {
        return base.sqrt().sqrt();
    }
    det_exp(exp * det_ln(base))
}

/// Lightweight deterministic 3D double-precision vector.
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
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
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
    pub fn normalized(self) -> Self {
        let l = self.len();
        if l > 1e-18 {
            self / l
        } else {
            Self::ZERO
        }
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

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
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

/// Fritsch-Carlson / Fritsch-Butland piecewise monotone cubic Hermite interpolator.
///
/// Guarantees:
/// - Exact knot interpolation at every station `s[k]`.
/// - Zero overshoot: for every `s` in `[s[k], s[k+1]]`, `eval(s)` lies strictly within
///   `[min(y[k], y[k+1]), max(y[k], y[k+1])]`.
#[derive(Debug, Clone)]
pub struct MonotoneCubic {
    s: Vec<f64>,
    y: Vec<f64>,
    d: Vec<f64>,
}

impl MonotoneCubic {
    pub fn new(s: Vec<f64>, y: Vec<f64>) -> Result<Self, String> {
        let n = s.len();
        if n < 2 || n != y.len() {
            return Err("monotone cubic requires >= 2 matching (s, y) samples".into());
        }
        for i in 0..n {
            if !s[i].is_finite() || !y[i].is_finite() {
                return Err("monotone cubic inputs must be finite".into());
            }
            if i > 0 && s[i] <= s[i - 1] + 1e-12 {
                return Err(format!(
                    "monotone cubic stations must be strictly increasing (s[{i}]={} <= s[{}]={})",
                    s[i],
                    i - 1,
                    s[i - 1]
                ));
            }
        }
        let mut d = vec![0.0f64; n];
        if n == 2 {
            let slope = (y[1] - y[0]) / (s[1] - s[0]);
            d[0] = slope;
            d[1] = slope;
            return Ok(Self { s, y, d });
        }

        let mut h = Vec::with_capacity(n - 1);
        let mut delta = Vec::with_capacity(n - 1);
        for k in 0..(n - 1) {
            let hk = s[k + 1] - s[k];
            h.push(hk);
            delta.push((y[k + 1] - y[k]) / hk);
        }

        // Fritsch-Butland weighted harmonic mean for interior tangents.
        for k in 1..(n - 1) {
            let d0 = delta[k - 1];
            let d1 = delta[k];
            if d0 * d1 <= 0.0 {
                d[k] = 0.0;
            } else {
                let w1 = 2.0 * h[k] + h[k - 1];
                let w2 = h[k] + 2.0 * h[k - 1];
                d[k] = (w1 + w2) / (w1 / d0 + w2 / d1);
            }
        }

        // Standard PCHIP non-centered 3-point endpoint slopes clamped for monotonicity.
        d[0] = endpoint_slope(h[0], h[1], delta[0], delta[1]);
        d[n - 1] = endpoint_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);

        // Belt-and-suspenders Fritsch-Carlson alpha^2 + beta^2 <= 9 circle clamp.
        for k in 0..(n - 1) {
            let dk = delta[k];
            if dk == 0.0 {
                d[k] = 0.0;
                d[k + 1] = 0.0;
            } else {
                let mut alpha = d[k] / dk;
                let mut beta = d[k + 1] / dk;
                if alpha < 0.0 {
                    alpha = 0.0;
                    d[k] = 0.0;
                }
                if beta < 0.0 {
                    beta = 0.0;
                    d[k + 1] = 0.0;
                }
                let r2 = alpha * alpha + beta * beta;
                if r2 > 9.0 {
                    let tau = 3.0 / r2.sqrt();
                    d[k] = tau * alpha * dk;
                    d[k + 1] = tau * beta * dk;
                }
            }
        }
        Ok(Self { s, y, d })
    }

    pub fn eval(&self, x: f64) -> f64 {
        let n = self.s.len();
        if x <= self.s[0] || (x - self.s[0]).abs() <= 1e-13 {
            return self.y[0];
        }
        if x >= self.s[n - 1] || (x - self.s[n - 1]).abs() <= 1e-13 {
            return self.y[n - 1];
        }
        // Binary search for span k such that s[k] <= x <= s[k+1].
        let mut lo = 0usize;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.s[mid] <= x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if (x - self.s[lo]).abs() <= 1e-13 {
            return self.y[lo];
        }
        if (x - self.s[hi]).abs() <= 1e-13 {
            return self.y[hi];
        }
        let h = self.s[hi] - self.s[lo];
        let t = (x - self.s[lo]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        let val = h00 * self.y[lo] + h10 * h * self.d[lo] + h01 * self.y[hi] + h11 * h * self.d[hi];
        let y_lo = self.y[lo].min(self.y[hi]);
        let y_hi = self.y[lo].max(self.y[hi]);
        canon_f64(val.clamp(y_lo, y_hi))
    }

    pub fn deriv(&self, x: f64) -> f64 {
        let n = self.s.len();
        if n == 2 {
            return self.d[0];
        }
        let xc = x.clamp(self.s[0], self.s[n - 1]);
        let mut lo = 0usize;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.s[mid] <= xc {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let h = self.s[hi] - self.s[lo];
        let t = ((xc - self.s[lo]) / h).clamp(0.0, 1.0);
        let t2 = t * t;
        let dh00 = 6.0 * t2 - 6.0 * t;
        let dh10 = 3.0 * t2 - 4.0 * t + 1.0;
        let dh01 = -6.0 * t2 + 6.0 * t;
        let dh11 = 3.0 * t2 - 2.0 * t;
        canon_f64(
            (dh00 * self.y[lo] + dh01 * self.y[hi]) / h + dh10 * self.d[lo] + dh11 * self.d[hi],
        )
    }
}

fn endpoint_slope(h0: f64, h1: f64, delta0: f64, delta1: f64) -> f64 {
    if delta0 == 0.0 {
        return 0.0;
    }
    let mut d = ((2.0 * h0 + h1) * delta0 - h0 * delta1) / (h0 + h1);
    if d * delta0 <= 0.0 {
        d = 0.0;
    } else if d.abs() > (3.0 * delta0).abs() {
        d = 3.0 * delta0;
    }
    d
}

/// Orthonormal right-handed cross-section frame `(u, v, t)` centered at `origin`.
/// For `t = +Z`, `u = +X` (right), `-v = -Y` (front), `+v = +Y` (back).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StationFrame {
    pub origin: Vec3,
    pub u: Vec3,
    pub v: Vec3,
    pub t: Vec3,
}

impl StationFrame {
    pub fn initial(origin: Vec3, tangent: Vec3) -> Self {
        let t = tangent.normalized();
        let u = if t.dot(Vec3::Y).abs() <= 0.99 {
            Vec3::Y.cross(t).normalized()
        } else {
            t.cross(Vec3::Z).normalized()
        };
        let v = t.cross(u).normalized();
        Self { origin, u, v, t }
    }
}

/// Axis choice for linear station lofts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoftAxis {
    X,
    Y,
    Z,
}

impl LoftAxis {
    pub fn dir(self) -> Vec3 {
        match self {
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
        }
    }
}

/// Arc-length parameterized 3D path supporting smooth tangent interpolation and
/// Wang et al. (2008) double-reflection Rotation Minimizing Frames (RMF).
#[derive(Debug, Clone)]
pub struct PathCurve {
    pts: Vec<Vec3>,
    tans: Vec<Vec3>,
    cum_len: Vec<f64>,
    total_len: f64,
}

impl PathCurve {
    pub fn new(raw: &[[f64; 3]]) -> Result<Self, String> {
        let mut pts = Vec::with_capacity(raw.len());
        for &p in raw {
            let v = Vec3::from_array(p);
            if !v.is_finite() {
                return Err("station_loft: path contains non-finite coordinates".into());
            }
            if let Some(&prev) = pts.last() {
                if (v - prev).len() <= 1e-9 {
                    continue;
                }
            }
            pts.push(v);
        }
        if pts.len() < 2 {
            return Err("station_loft: path requires at least 2 distinct points".into());
        }
        let n = pts.len();
        let mut cum_len = vec![0.0f64; n];
        for i in 1..n {
            cum_len[i] = cum_len[i - 1] + (pts[i] - pts[i - 1]).len();
        }
        let total_len = cum_len[n - 1];
        if !total_len.is_finite() || total_len <= 1e-9 {
            return Err("station_loft: path has zero length".into());
        }
        let mut tans = Vec::with_capacity(n);
        for i in 0..n {
            let d = if i == 0 {
                pts[1] - pts[0]
            } else if i == n - 1 {
                pts[n - 1] - pts[n - 2]
            } else {
                let d0 = (pts[i] - pts[i - 1]).normalized();
                let d1 = (pts[i + 1] - pts[i]).normalized();
                let sum = d0 + d1;
                if sum.len_sq() > 1e-12 {
                    sum
                } else {
                    d1
                }
            };
            tans.push(d.normalized());
        }
        Ok(Self {
            pts,
            tans,
            cum_len,
            total_len,
        })
    }

    pub fn len_raw(&self) -> usize {
        self.pts.len()
    }

    pub fn total_len(&self) -> f64 {
        self.total_len
    }

    /// Evaluate position and unit tangent at arc-length `a` in `[0, total_len]`.
    pub fn sample_arc(&self, a: f64) -> (Vec3, Vec3) {
        let n = self.pts.len();
        if a <= 0.0 {
            return (self.pts[0], self.tans[0]);
        }
        if a >= self.total_len {
            return (self.pts[n - 1], self.tans[n - 1]);
        }
        let mut lo = 0usize;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.cum_len[mid] <= a {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let seg = self.cum_len[hi] - self.cum_len[lo];
        let u = if seg > 1e-18 {
            ((a - self.cum_len[lo]) / seg).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pos = self.pts[lo] * (1.0 - u) + self.pts[hi] * u;
        let tan_raw = self.tans[lo] * (1.0 - u) + self.tans[hi] * u;
        let tan = if tan_raw.len_sq() > 1e-18 {
            tan_raw.normalized()
        } else {
            (self.pts[hi] - self.pts[lo]).normalized()
        };
        (pos, tan)
    }

    /// Compute Rotation Minimizing Frames using Wang et al. (2008) double reflection.
    pub fn rmf_frames(&self, arc_samples: &[f64]) -> Vec<StationFrame> {
        let mut frames = Vec::with_capacity(arc_samples.len());
        if arc_samples.is_empty() {
            return frames;
        }
        let (p0, t0) = self.sample_arc(arc_samples[0]);
        let mut prev = StationFrame::initial(p0, t0);
        frames.push(prev);

        for &a in &arc_samples[1..] {
            let (pi, ti) = self.sample_arc(a);
            let v1 = pi - prev.origin;
            let c1 = v1.dot(v1);
            let (u_l, t_l) = if c1 > 1e-24 {
                let ru = prev.u - v1 * (2.0 / c1 * v1.dot(prev.u));
                let rt = prev.t - v1 * (2.0 / c1 * v1.dot(prev.t));
                (ru, rt)
            } else {
                (prev.u, prev.t)
            };
            let v2 = ti - t_l;
            let c2 = v2.dot(v2);
            let u_raw = if c2 > 1e-24 {
                u_l - v2 * (2.0 / c2 * v2.dot(u_l))
            } else {
                u_l
            };
            let u_orth = u_raw - ti * u_raw.dot(ti);
            let u_next = if u_orth.len_sq() > 1e-18 {
                u_orth.normalized()
            } else {
                StationFrame::initial(pi, ti).u
            };
            let v_next = ti.cross(u_next).normalized();
            let cur = StationFrame {
                origin: pi,
                u: u_next,
                v: v_next,
                t: ti,
            };
            frames.push(cur);
            prev = cur;
        }
        frames
    }
}

/// Canonical frame for a straight axis at station coordinate `s`.
pub fn axis_frame(axis: LoftAxis, s: f64) -> StationFrame {
    let t = axis.dir();
    let origin = t * s;
    StationFrame::initial(origin, t)
}

/// Interpolate a frame on a precomputed RMF frame list by monotonic arc-length.
pub fn sample_rmf_frame(arc_samples: &[f64], frames: &[StationFrame], a: f64) -> StationFrame {
    let n = frames.len();
    if n == 1 || a <= arc_samples[0] {
        return frames[0];
    }
    if a >= arc_samples[n - 1] {
        return frames[n - 1];
    }
    let mut lo = 0usize;
    let mut hi = n - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if arc_samples[mid] <= a {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let d = arc_samples[hi] - arc_samples[lo];
    let w = if d > 1e-18 {
        ((a - arc_samples[lo]) / d).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let f0 = frames[lo];
    let f1 = frames[hi];
    let origin = f0.origin * (1.0 - w) + f1.origin * w;
    let t_raw = f0.t * (1.0 - w) + f1.t * w;
    let t = if t_raw.len_sq() > 1e-18 {
        t_raw.normalized()
    } else {
        f0.t
    };
    let u_raw = f0.u * (1.0 - w) + f1.u * w;
    let u_orth = u_raw - t * u_raw.dot(t);
    let u = if u_orth.len_sq() > 1e-18 {
        u_orth.normalized()
    } else {
        f0.u
    };
    let v = t.cross(u).normalized();
    StationFrame { origin, u, v, t }
}

/// Signed area / orientation helper for 3D closed-shell audit.
#[allow(dead_code)]
pub fn triangle_normal(a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    (b - a).cross(c - a)
}

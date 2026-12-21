//! Clean-room pure-Rust IEEE-754 deterministic f64 math module.
//!
//! Guarantees bit-exact identical results across native architectures (`x86_64`, `aarch64`)
//! and `wasm32-unknown-unknown` with zero external crates, zero host `libm` calls, and
//! zero hardware FMA (`mul_add`) instructions.

use core::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

pub const PI: f64 = f64::from_bits(0x4009_21fb_5444_2d18);
const PI_LO: f64 = f64::from_bits(0x3ca1_a626_3314_5c07);
const PIO2_HI: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
const PIO2_LO: f64 = f64::from_bits(0x3c91_a626_3314_5c07);
const PIO4_HI: f64 = f64::from_bits(0x3fe9_21fb_5444_2d18);
const PIO4_LO: f64 = f64::from_bits(0x3c81_a626_3314_5c07);
const INV_PIO2: f64 = f64::from_bits(0x3fe4_5f30_6dc9_c883);

const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5400_0000);
const PIO2_2: f64 = f64::from_bits(0x3e11_0b46_1000_0000);
const PIO2_3: f64 = f64::from_bits(0x3c5a_6263_3145_c06e);

const ATAN_0_5_HI: f64 = f64::from_bits(0x3fdd_ac67_0561_bb4f);
const ATAN_0_5_LO: f64 = f64::from_bits(0x3c7a_2b7f_222f_65e2);
const ATAN_1_5_HI: f64 = f64::from_bits(0x3fef_730b_d281_f69b);
const ATAN_1_5_LO: f64 = f64::from_bits(0x3c70_0788_7af0_cbbc);

const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_39ef);
const LN2_LO: f64 = f64::from_bits(0x3c7a_bc9e_3b39_803f);
const INV_LN2_HI: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
const INV_LN2_LO: f64 = f64::from_bits(0x3c77_77d0_ffda_0d24);

/// 1280-bit big-endian fractional binary expansion of `2 / pi` (`sum w[i] * 2^(-64*(i+1))`).
const TWO_OVER_PI: [u64; 20] = [
    0xa2f9_836e_4e44_1529,
    0xfc27_57d1_f534_ddc0,
    0xdb62_9599_3c43_9041,
    0xfe51_63ab_debb_c561,
    0xb724_6e3a_424d_d2e0,
    0x0649_2eea_09d1_921c,
    0xfe1d_eb1c_b129_a73e,
    0xe882_35f5_2ebb_4484,
    0xe99c_7026_b45f_7e41,
    0x3991_d639_8353_39f4,
    0x9c84_5f8b_bdf9_283b,
    0x1ff8_97ff_de05_980f,
    0xef2f_118b_5a0a_6d1f,
    0x6d36_7ecf_27cb_09b7,
    0x4f46_3f66_9e5f_ea2d,
    0x7527_bac7_ebe5_f17b,
    0x3d07_39f7_8a52_92ea,
    0x6bfb_5fb1_1f8d_5d08,
    0x5603_3046_fc7b_6bab,
    0xf0cf_bc20_9af4_361d,
];

/// Canonicalize `-0.0` to `+0.0` before byte serialization.
#[inline]
pub fn canon_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Canonicalize `-0.0f32` to `+0.0f32` before byte serialization.
#[inline]
pub fn canon_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
pub fn to_radians(deg: f64) -> f64 {
    deg * (PI / 180.0)
}

#[inline]
pub fn to_degrees(rad: f64) -> f64 {
    rad * (180.0 / PI)
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

#[inline]
fn split26(a: f64) -> (f64, f64) {
    let c = 134_217_729.0 * a;
    let hi = c - (c - a);
    (hi, a - hi)
}

#[inline(never)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    if !p.is_finite() || p.abs() > 1e290 || a.abs() > 1e290 || b.abs() > 1e290 {
        return (p, 0.0);
    }
    let (ah, al) = split26(a);
    let (bh, bl) = split26(b);
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

#[inline(never)]
fn dd_add(ah: f64, al: f64, bh: f64, bl: f64) -> (f64, f64) {
    let (sh, sl) = two_sum(ah, bh);
    let (th, tl) = two_sum(al, bl);
    let (zh, zl) = two_sum(sh, sl + th);
    two_sum(zh, zl + tl)
}

#[inline(never)]
fn dd_mul(ah: f64, al: f64, bh: f64, bl: f64) -> (f64, f64) {
    let (ph, pl) = two_prod(ah, bh);
    two_sum(ph, pl + ah * bl + al * bh)
}

#[inline]
fn exp2_int(k: i32) -> f64 {
    if k > 1023 {
        f64::INFINITY
    } else if k >= -1022 {
        f64::from_bits(((k + 1023) as u64) << 52)
    } else if k >= -1074 {
        f64::from_bits(1u64 << (k + 1074) as u32)
    } else {
        0.0
    }
}

fn add_u64_at(acc: &mut [u64; 4], idx: usize, val: u64) {
    let mut carry = val as u128;
    let mut i = idx;
    while i < 4 && carry != 0 {
        let sum = (acc[i] as u128) + carry;
        acc[i] = sum as u64;
        carry = sum >> 64;
        i += 1;
    }
}

#[inline(never)]
fn payne_hanek_rem_pio2(ax: f64) -> (i32, f64, f64) {
    let bits = ax.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let m = ((bits & ((1u64 << 52) - 1)) | (1u64 << 52)) as u128;
    let mut acc = [0u64; 4];

    for (i, &w) in TWO_OVER_PI.iter().enumerate() {
        let k = exp + 76 - 64 * (i as i32);
        if k >= 256 {
            continue;
        }
        if k + 117 <= 0 {
            break;
        }
        let prod = m * (w as u128);
        if k >= 0 {
            let widx = (k / 64) as usize;
            let bshift = (k % 64) as u32;
            let p0 = (prod as u64) << bshift;
            let hi = if bshift == 0 {
                prod >> 64
            } else {
                prod >> (64 - bshift)
            };
            add_u64_at(&mut acc, widx, p0);
            if widx + 1 < 4 {
                add_u64_at(&mut acc, widx + 1, hi as u64);
            }
            if widx + 2 < 4 {
                add_u64_at(&mut acc, widx + 2, (hi >> 64) as u64);
            }
        } else {
            let rshift = (-k) as u32;
            if rshift < 128 {
                let s = prod >> rshift;
                add_u64_at(&mut acc, 0, s as u64);
                add_u64_at(&mut acc, 1, (s >> 64) as u64);
            }
        }
    }

    let round_up = (acc[2] >> 63) != 0;
    let q = (if round_up { acc[3].wrapping_add(1) } else { acc[3] } & 3) as i32;
    let (sign, mut f2, mut f1, mut f0) = if round_up {
        let (s0, c0) = (!acc[0]).overflowing_add(1);
        let (s1, c1) = (!acc[1]).overflowing_add(u64::from(c0));
        let s2 = (!acc[2]).wrapping_add(u64::from(c1));
        (-1.0, s2, s1, s0)
    } else {
        (1.0, acc[2], acc[1], acc[0])
    };

    if f2 == 0 && f1 == 0 && f0 == 0 {
        return (q, 0.0, 0.0);
    }

    let mut shift_exp = 0i32;
    while f2 == 0 {
        f2 = f1;
        f1 = f0;
        f0 = 0;
        shift_exp -= 64;
    }
    let lz = f2.leading_zeros();
    if lz > 0 {
        f2 = (f2 << lz) | (f1 >> (64 - lz));
        f1 = (f1 << lz) | (f0 >> (64 - lz));
        shift_exp -= lz as i32;
    }

    let hi53 = ((f2 >> 11) as f64) * exp2_int(-53);
    let lo53 = ((((f2 & 0x7ff) << 42) | (f1 >> 22)) as f64) * exp2_int(-106);
    let scale = sign * exp2_int(shift_exp);
    let f_hi = hi53 * scale;
    let f_lo = lo53 * scale;
    let (yh, yl) = dd_mul(f_hi, f_lo, PIO2_HI, PIO2_LO);
    (q, yh, yl)
}

#[inline(never)]
fn rem_pio2(x: f64) -> (i32, f64, f64) {
    let ax = x.abs();
    if ax <= PIO4_HI {
        return (0, x, 0.0);
    }
    if ax < 524_288.0 {
        let fn_val = (ax * INV_PIO2 + 0.5).floor();
        let n = fn_val as i32;
        let r1 = ax - fn_val * PIO2_1;
        let w = fn_val * PIO2_2;
        if (r1 - w).abs() > 1e-7 {
            let (t, e1) = two_sum(r1, -w);
            let (yh, yl) = two_sum(t, e1 - fn_val * PIO2_3);
            return if x < 0.0 {
                ((-n) & 3, -yh, -yl)
            } else {
                (n & 3, yh, yl)
            };
        }
    }
    let (q, yh, yl) = payne_hanek_rem_pio2(ax);
    if x < 0.0 {
        ((-q) & 3, -yh, -yl)
    } else {
        (q & 3, yh, yl)
    }
}

#[inline(never)]
fn kernel_sin_dd(x: f64, y: f64) -> (f64, f64) {
    const S1: f64 = -1.0 / 6.0;
    const S2: f64 = 1.0 / 120.0;
    const S3: f64 = -1.0 / 5040.0;
    const S4: f64 = 1.0 / 362_880.0;
    const S5: f64 = -1.0 / 39_916_800.0;
    const S6: f64 = 1.0 / 6_227_020_800.0;
    const S7: f64 = -1.0 / 1_307_674_368_000.0;

    let z = x * x;
    let v = z * (S2 + z * (S3 + z * (S4 + z * (S5 + z * (S6 + z * S7)))));
    let (x3h, x3l) = two_prod(x, z);
    let (t1h, t1l) = two_prod(x3h, S1);
    let tail = (y + x3l * S1 + x * z * v) - 0.5 * z * y;
    let (h, l) = two_sum(x, t1h);
    two_sum(h, l + t1l + tail)
}

#[inline(never)]
fn kernel_cos_dd(x: f64, y: f64) -> (f64, f64) {
    const C1: f64 = 1.0 / 24.0;
    const C2: f64 = -1.0 / 720.0;
    const C3: f64 = 1.0 / 40_320.0;
    const C4: f64 = -1.0 / 3_628_800.0;
    const C5: f64 = 1.0 / 479_001_600.0;
    const C6: f64 = -1.0 / 87_178_291_200.0;
    const C7: f64 = 1.0 / 20_922_789_888_000.0;

    let (zh, zl) = two_prod(x, x);
    let hz = 0.5 * zh;
    let (w, err) = two_sum(1.0, -hz);
    let poly = C1 + zh * (C2 + zh * (C3 + zh * (C4 + zh * (C5 + zh * (C6 + zh * C7)))));
    let tail = err + (-0.5 * zl) + zh * zh * poly - x * y;
    two_sum(w, tail)
}

/// Deterministic IEEE-754 `sin(x)` matching across native and WASM.
#[inline(never)]
pub fn sin(x: f64) -> f64 {
    sin_cos(x).0
}

/// Deterministic IEEE-754 `cos(x)` matching across native and WASM.
#[inline(never)]
pub fn cos(x: f64) -> f64 {
    sin_cos(x).1
}

/// Deterministic IEEE-754 `(sin(x), cos(x))` matching across native and WASM.
#[inline(never)]
pub fn sin_cos(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (x, 1.0);
    }
    let (n, yh, yl) = rem_pio2(x);
    let (sh, sl) = kernel_sin_dd(yh, yl);
    let (ch, cl) = kernel_cos_dd(yh, yl);
    let s = sh + sl;
    let c = ch + cl;
    match n & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// Deterministic IEEE-754 `tan(x)` matching across native and WASM.
#[inline(never)]
pub fn tan(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let (n, yh, yl) = rem_pio2(x);
    let (sh, sl) = kernel_sin_dd(yh, yl);
    let (ch, cl) = kernel_cos_dd(yh, yl);
    let (nh, nl, dh, dl) = if (n & 1) == 0 {
        (sh, sl, ch, cl)
    } else {
        (-ch, -cl, sh, sl)
    };
    let q0 = nh / dh;
    let (ph, pl) = two_prod(q0, dh);
    let r = ((nh - ph) - pl + nl) - q0 * dl;
    q0 + r / dh
}

#[inline(never)]
fn atan_core(th: f64, tl: f64, ch: f64, cl: f64) -> (f64, f64) {
    const AT: [f64; 14] = [
        -1.0 / 3.0,
        1.0 / 5.0,
        -1.0 / 7.0,
        1.0 / 9.0,
        -1.0 / 11.0,
        1.0 / 13.0,
        -1.0 / 15.0,
        1.0 / 17.0,
        -1.0 / 19.0,
        1.0 / 21.0,
        -1.0 / 23.0,
        1.0 / 25.0,
        -1.0 / 27.0,
        1.0 / 29.0,
    ];
    let (t2h, t2l) = two_prod(th, th);
    let (t3h, t3l) = two_prod(th, t2h);
    let (s1h, s1l) = two_prod(t3h, AT[0]);
    let mut poly = AT[13];
    for &c in AT[1..13].iter().rev() {
        poly = c + t2h * poly;
    }
    let tail = tl / (1.0 + t2h) + (t3l + th * t2l) * AT[0] + th * t2h * t2h * poly;
    let (ah, al) = dd_add(th, tail, s1h, s1l);
    dd_add(ch, cl, ah, al)
}

#[inline(never)]
fn dd_div(nh: f64, nl: f64, dh: f64, dl: f64) -> (f64, f64) {
    let q0 = nh / dh;
    let (ph, pl) = two_prod(q0, dh);
    let r = ((nh - ph) - pl + nl) - q0 * dl;
    let q1 = r / dh;
    two_sum(q0, q1)
}

#[inline(never)]
fn atan_dd_pos(xh: f64, xl: f64) -> (f64, f64) {
    if xh >= 7.378_697_629_483_821e19 {
        return (PIO2_HI, PIO2_LO);
    }
    if xh < 0.26 {
        return atan_core(xh, xl, 0.0, 0.0);
    }
    let (th, tl, ch, cl) = if xh < 0.6875 {
        let (nh, nl) = two_sum(xh - 0.5, xl);
        let (dh, dl) = two_sum(1.0 + 0.5 * xh, 0.5 * xl);
        let (th, tl) = dd_div(nh, nl, dh, dl);
        (th, tl, ATAN_0_5_HI, ATAN_0_5_LO)
    } else if xh < 1.1875 {
        let (nh, nl) = two_sum(xh - 1.0, xl);
        let (dh, dl) = two_sum(1.0 + xh, xl);
        let (th, tl) = dd_div(nh, nl, dh, dl);
        (th, tl, PIO4_HI, PIO4_LO)
    } else if xh < 3.3125 {
        let (nh, nl) = two_sum(xh - 1.5, xl);
        let (p3h, p3l) = two_prod(1.5, xh);
        let (dh, dl) = dd_add(1.0, 0.0, p3h, p3l + 1.5 * xl);
        let (th, tl) = dd_div(nh, nl, dh, dl);
        (th, tl, ATAN_1_5_HI, ATAN_1_5_LO)
    } else {
        let (th, tl) = dd_div(-1.0, 0.0, xh, xl);
        (th, tl, PIO2_HI, PIO2_LO)
    };
    atan_core(th, tl, ch, cl)
}

/// Deterministic IEEE-754 `atan(x)` matching across native and WASM.
#[inline(never)]
pub fn atan(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let (ah, al) = atan_dd_pos(x.abs(), 0.0);
    (ah + al).copysign(x)
}

/// Deterministic IEEE-754 `atan2(y, x)` matching across native and WASM.
#[inline(never)]
pub fn atan2(y: f64, x: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let x_neg = (x.to_bits() >> 63) != 0;
    if y == 0.0 {
        return if x_neg { (PI + PI_LO).copysign(y) } else { y };
    }
    if x == 0.0 {
        return PIO2_HI.copysign(y);
    }
    if x.is_infinite() {
        if y.is_infinite() {
            let v = if x > 0.0 { PIO4_HI } else { 3.0 * PIO4_HI };
            return v.copysign(y);
        }
        return if x > 0.0 { 0.0f64.copysign(y) } else { (PI + PI_LO).copysign(y) };
    }
    if y.is_infinite() {
        return PIO2_HI.copysign(y);
    }
    let mut ay = y.abs();
    let mut ax = x.abs();
    let ex = ((ax.to_bits() >> 52) & 0x7ff) as i32;
    let ey = ((ay.to_bits() >> 52) & 0x7ff) as i32;
    if ex > 1500 || ey > 1500 {
        let sc = exp2_int(-512);
        ax *= sc;
        ay *= sc;
    } else if ex < 500 && ey < 500 {
        let sc = exp2_int(512);
        ax *= sc;
        ay *= sc;
    }
    if ax >= ay {
        let (rh, rl) = dd_div(ay, 0.0, ax, 0.0);
        let (ah, al) = atan_dd_pos(rh, rl);
        let val = if x > 0.0 {
            ah + al
        } else {
            let (dh, dl) = dd_add(PI, PI_LO, -ah, -al);
            dh + dl
        };
        val.copysign(y)
    } else {
        let (rh, rl) = dd_div(ax, 0.0, ay, 0.0);
        let (ah, al) = atan_dd_pos(rh, rl);
        let (vh, vl) = if x > 0.0 {
            dd_add(PIO2_HI, PIO2_LO, -ah, -al)
        } else {
            dd_add(PIO2_HI, PIO2_LO, ah, al)
        };
        (vh + vl).copysign(y)
    }
}

#[inline(never)]
fn dd_sqrt(ch: f64, cl: f64) -> (f64, f64) {
    if ch <= 0.0 {
        return (0.0, 0.0);
    }
    let s = ch.sqrt();
    let (ph, pl) = two_prod(s, s);
    let r = ((ch - ph) - pl) + cl;
    two_sum(s, r / (2.0 * s))
}

#[inline(never)]
fn asin_pos_dd(ax: f64) -> (f64, f64) {
    let (ch, cl) = if ax < 0.5 {
        let (x2h, x2l) = two_prod(ax, ax);
        dd_add(1.0, 0.0, -x2h, -x2l)
    } else {
        let d = 1.0 - ax;
        two_prod(d, 1.0 + ax)
    };
    let (sh, sl) = dd_sqrt(ch, cl);
    let (rh, rl) = dd_div(ax, 0.0, sh, sl);
    atan_dd_pos(rh, rl)
}

/// Deterministic IEEE-754 `asin(x)` matching across native and WASM.
#[inline(never)]
pub fn asin(x: f64) -> f64 {
    if x.is_nan() || x.abs() > 1.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let ax = x.abs();
    if ax == 1.0 {
        return PIO2_HI.copysign(x);
    }
    let (ah, al) = asin_pos_dd(ax);
    (ah + al).copysign(x)
}

/// Deterministic IEEE-754 `acos(x)` matching across native and WASM.
#[inline(never)]
pub fn acos(x: f64) -> f64 {
    if x.is_nan() || x.abs() > 1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return 0.0;
    }
    if x == -1.0 {
        return PI;
    }
    if x == 0.0 {
        return PIO2_HI;
    }
    let (ah, al) = asin_pos_dd(x.abs());
    let (rh, rl) = if x > 0.0 {
        dd_add(PIO2_HI, PIO2_LO, -ah, -al)
    } else {
        dd_add(PIO2_HI, PIO2_LO, ah, al)
    };
    rh + rl
}

/// Deterministic IEEE-754 `hypot(x, y)` matching across native and WASM.
#[inline(never)]
pub fn hypot(x: f64, y: f64) -> f64 {
    if x.is_infinite() || y.is_infinite() {
        return f64::INFINITY;
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let mut a = x.abs();
    let mut b = y.abs();
    if a < b {
        core::mem::swap(&mut a, &mut b);
    }
    if a == 0.0 {
        return 0.0;
    }
    if b == 0.0 {
        return a;
    }
    if a / b > 9.007_199_254_740_992e15 {
        return a + b;
    }
    let mut a_bits = a.to_bits();
    let mut b_bits = b.to_bits();
    let mut e_off = 0i32;
    if (a_bits >> 52) == 0 {
        a *= exp2_int(54);
        b *= exp2_int(54);
        a_bits = a.to_bits();
        b_bits = b.to_bits();
        e_off = -54;
    }
    let ea = ((a_bits >> 52) & 0x7ff) as i32 - 1023;
    let sc = exp2_int(-ea);
    let _ = b_bits;
    let as_ = a * sc;
    let bs_ = b * sc;
    let (p1h, p1l) = two_prod(as_, as_);
    let (p2h, p2l) = two_prod(bs_, bs_);
    let (sh, sl) = dd_add(p1h, p1l, p2h, p2l);
    let (rh, rl) = dd_sqrt(sh, sl);
    (rh + rl) * exp2_int(ea + e_off)
}

#[inline(never)]
fn log2_dd(x: f64) -> (f64, f64) {
    let mut v = x;
    let mut k = 0i32;
    if v.to_bits() < (1u64 << 52) {
        v *= exp2_int(54);
        k -= 54;
    }
    let bits = v.to_bits();
    k += ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mut m = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
    if m > SQRT_2 {
        m *= 0.5;
        k += 1;
    } else if m < FRAC_1_SQRT_2 {
        m *= 2.0;
        k -= 1;
    }
    let (sh, sl) = dd_div(m - 1.0, 0.0, m + 1.0, 0.0);
    let (wh, wl) = two_prod(sh, sh);
    let mut ser = 1.0 / 19.0;
    for d in [17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0] {
        ser = 1.0 / d + wh * ser;
    }
    let (wsh, _wsl) = dd_mul(sh, sl, wh, wl);
    let tail = (sl + wsh * ser + wsh * (wl / 3.0)) * 2.0;
    let (lnh, lnl) = two_sum(2.0 * sh, tail);
    let (l2h, l2l) = dd_mul(lnh, lnl, INV_LN2_HI, INV_LN2_LO);
    dd_add(k as f64, 0.0, l2h, l2l)
}

#[inline(never)]
fn exp2_dd(hi: f64, lo: f64) -> f64 {
    let x = hi + lo;
    if x >= 1024.0 {
        return f64::INFINITY;
    }
    if x < -1075.0 {
        return 0.0;
    }
    let n = x.round();
    let (rh, rl) = two_sum(hi - n, lo);
    let (th, tl) = dd_mul(rh, rl, LN2_HI, LN2_LO);
    let mut e = 1.0;
    let mut term = 1.0;
    let mut c = 0.0;
    for d in 1..=13 {
        term *= th / (d as f64);
        let (nh, nl) = two_sum(e, term);
        e = nh;
        c += nl;
    }
    let val = e + (c + e * tl);
    let ni = n as i32;
    if ni > 1023 {
        (val * exp2_int(512)) * exp2_int(ni - 512)
    } else if ni >= -1022 {
        val * exp2_int(ni)
    } else {
        (val * exp2_int(ni + 54)) * exp2_int(-54)
    }
}

/// Deterministic IEEE-754 `ln(x)` matching across native and WASM.
#[inline(never)]
pub fn ln(x: f64) -> f64 {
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
    let (lh, ll) = log2_dd(x);
    let (h, l) = dd_mul(lh, ll, LN2_HI, LN2_LO);
    h + l
}

/// Deterministic IEEE-754 `exp(x)` matching across native and WASM.
#[inline(never)]
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if x < -745.133_219_101_941_2 {
        return 0.0;
    }
    let (ph, pl) = two_prod(x, INV_LN2_HI);
    exp2_dd(ph, pl + x * INV_LN2_LO)
}

/// Deterministic IEEE-754 `powf(base, exp)` matching across native and WASM.
#[inline(never)]
pub fn powf(base: f64, exp_val: f64) -> f64 {
    if exp_val == 0.0 || base == 1.0 {
        return 1.0;
    }
    if base.is_nan() || exp_val.is_nan() {
        return f64::NAN;
    }
    if exp_val == 1.0 {
        return base;
    }
    if exp_val == -1.0 {
        return 1.0 / base;
    }
    let is_int = exp_val.is_finite() && exp_val.trunc() == exp_val;
    let is_odd = is_int && (exp_val * 0.5).trunc() != exp_val * 0.5;
    let base_neg_zero = base == 0.0 && (base.to_bits() >> 63) != 0;

    if exp_val.is_infinite() {
        let ab = base.abs();
        if ab == 1.0 {
            return 1.0;
        }
        return if (ab > 1.0) == (exp_val > 0.0) {
            f64::INFINITY
        } else {
            0.0
        };
    }
    if base == 0.0 {
        let mag = if exp_val < 0.0 { f64::INFINITY } else { 0.0 };
        return if is_odd && base_neg_zero { -mag } else { mag };
    }
    if base.is_infinite() {
        let mag = if exp_val > 0.0 { f64::INFINITY } else { 0.0 };
        return if base < 0.0 && is_odd { -mag } else { mag };
    }
    if base < 0.0 && !is_int {
        return f64::NAN;
    }
    if is_int && exp_val.abs() <= 64.0 {
        let mut e = exp_val.abs() as u32;
        let (mut bh, mut bl) = (base, 0.0);
        let (mut ah, mut al) = (1.0, 0.0);
        while e > 0 {
            if (e & 1) != 0 {
                (ah, al) = dd_mul(ah, al, bh, bl);
            }
            e >>= 1;
            if e > 0 {
                (bh, bl) = dd_mul(bh, bl, bh, bl);
            }
        }
        if exp_val < 0.0 {
            let (ih, il) = dd_div(1.0, 0.0, ah, al);
            return ih + il;
        }
        return ah + al;
    }
    let ab = base.abs();
    let mag = if exp_val == 0.5 {
        ab.sqrt()
    } else if exp_val == -0.5 {
        1.0 / ab.sqrt()
    } else {
        let (lh, ll) = log2_dd(ab);
        let (ph, pl) = dd_mul(lh, ll, exp_val, 0.0);
        exp2_dd(ph, pl)
    };
    if base < 0.0 && is_odd { -mag } else { mag }
}

/// Bit-exact IEEE-754 total-order key matching `f64::total_cmp` in ascending `i64` order.
#[inline]
pub fn f64_total_key(x: f64) -> i64 {
    let mut b = x.to_bits() as i64;
    b ^= (((b >> 63) as u64) >> 1) as i64;
    b
}

/// Descending bit-exact IEEE-754 total-order key.
#[inline]
pub fn f64_total_key_desc(x: f64) -> i64 {
    !f64_total_key(x)
}

#[inline(never)]
pub(crate) fn sort_keys2_usize(keys: &mut [(i64, i64, usize)]) -> Vec<usize> {
    keys.sort_unstable();
    let mut out = Vec::with_capacity(keys.len());
    for &(_, _, idx) in keys.iter() {
        out.push(idx);
    }
    out
}

#[inline(never)]
pub(crate) fn sort_f64_usize_slice(slice: &mut [(f64, usize)]) {
    if slice.len() <= 24 {
        for i in 1..slice.len() {
            let mut j = i;
            while j > 0
                && (f64_total_key(slice[j].0), slice[j].1)
                    < (f64_total_key(slice[j - 1].0), slice[j - 1].1)
            {
                slice.swap(j, j - 1);
                j -= 1;
            }
        }
        return;
    }
    let mut keys: Vec<(i64, i64, usize)> = Vec::with_capacity(slice.len());
    for &(x, vi) in slice.iter() {
        keys.push((f64_total_key(x), 0, vi));
    }
    keys.sort_unstable();
    for (dst, &(k, _, vi)) in slice.iter_mut().zip(keys.iter()) {
        let bits = (k ^ ((((k >> 63) as u64) >> 1) as i64)) as u64;
        *dst = (f64::from_bits(bits), vi);
    }
}

#[inline(never)]
pub(crate) fn sort_pts_2d(pts: &mut [[f64; 2]]) {
    if pts.len() <= 1 {
        return;
    }
    let mut keys: Vec<(i64, i64, usize)> = Vec::with_capacity(pts.len());
    for (i, p) in pts.iter().enumerate() {
        keys.push((f64_total_key(p[0]), f64_total_key(p[1]), i));
    }
    let ord = sort_keys2_usize(&mut keys);
    let orig = pts.to_vec();
    for (dst, idx) in pts.iter_mut().zip(ord) {
        *dst = orig[idx];
    }
}

#[inline(never)]
pub(crate) fn sort_u64_usize(s: &mut [(u64, usize)]) {
    s.sort_unstable();
}

#[inline(never)]
pub(crate) fn sort_u64_slice(s: &mut [u64]) {
    s.sort_unstable();
}

/// Deterministic sort of vertex indices by `(x, y, z, idx)` total order.
#[inline(never)]
pub(crate) fn sort_vec3_indices(verts: &[crate::math::Vec3], order: &mut [usize]) {
    let n = order.len();
    if n <= 1 {
        return;
    }
    let ukey = |x: f64| (f64_total_key(x) as u64) ^ (1u64 << 63);
    let mut keyed: Vec<(u64, usize)> = Vec::with_capacity(n);
    for &i in order.iter() {
        keyed.push((ukey(verts[i].x), i));
    }
    sort_u64_usize(&mut keyed);
    let mut s = 0usize;
    while s < n {
        let xk = keyed[s].0;
        let mut e = s + 1;
        while e < n && keyed[e].0 == xk {
            e += 1;
        }
        if e - s > 24 {
            for slot in &mut keyed[s..e] {
                slot.0 = ukey(verts[slot.1].y);
            }
            sort_u64_usize(&mut keyed[s..e]);
            let mut ys = s;
            while ys < e {
                let yk = keyed[ys].0;
                let mut ye = ys + 1;
                while ye < e && keyed[ye].0 == yk {
                    ye += 1;
                }
                if ye - ys > 1 {
                    for slot in &mut keyed[ys..ye] {
                        slot.0 = ukey(verts[slot.1].z);
                    }
                    sort_u64_usize(&mut keyed[ys..ye]);
                }
                ys = ye;
            }
        } else if e - s > 1 {
            for i in (s + 1)..e {
                let cur = keyed[i];
                let vc = verts[cur.1];
                let ck = (ukey(vc.y), ukey(vc.z), cur.1);
                let mut j = i;
                while j > s {
                    let prev = keyed[j - 1];
                    let vp = verts[prev.1];
                    let pk = (ukey(vp.y), ukey(vp.z), prev.1);
                    if pk > ck {
                        keyed[j] = prev;
                        j -= 1;
                    } else {
                        break;
                    }
                }
                keyed[j] = cur;
            }
        }
        s = e;
    }
    for (dst, &(_, idx)) in order.iter_mut().zip(keyed.iter()) {
        *dst = idx;
    }
}

/// Non-generic deterministic open-addressing map from `(usize, usize)` edge keys to `usize`.
/// Uses `u64::MAX` as the empty sentinel and doubles at 50% load factor (zero `BTreeMap` bloat).
pub(crate) struct EdgeUsizeMap {
    table: Vec<(u64, usize)>,
    len: usize,
}

impl EdgeUsizeMap {
    #[inline]
    pub(crate) fn new() -> Self {
        Self { table: Vec::new(), len: 0 }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn pack(k: (usize, usize)) -> u64 {
        ((k.0 as u64) << 32) | (k.1 as u64)
    }

    #[inline]
    fn hash(ek: u64) -> u64 {
        let mut h = ek.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^ (h >> 31)
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    #[inline(never)]
    fn grow(&mut self) {
        let new_cap = (self.table.len() * 2).max(64);
        let mask = new_cap - 1;
        let mut next = vec![(u64::MAX, 0usize); new_cap];
        for &(ek, val) in &self.table {
            if ek != u64::MAX {
                let mut s = (Self::hash(ek) as usize) & mask;
                while next[s].0 != u64::MAX {
                    s = (s + 1) & mask;
                }
                next[s] = (ek, val);
            }
        }
        self.table = next;
    }

    #[inline(never)]
    pub(crate) fn get(&self, k: (usize, usize)) -> Option<usize> {
        if self.table.is_empty() {
            return None;
        }
        let ek = Self::pack(k);
        let mask = self.table.len() - 1;
        let mut s = (Self::hash(ek) as usize) & mask;
        loop {
            let (tk, tv) = self.table[s];
            if tk == ek {
                return Some(tv);
            }
            if tk == u64::MAX {
                return None;
            }
            s = (s + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn contains_key(&self, k: (usize, usize)) -> bool {
        self.get(k).is_some()
    }

    #[inline(never)]
    pub(crate) fn insert(&mut self, k: (usize, usize), val: usize) {
        if self.len * 2 >= self.table.len() {
            self.grow();
        }
        let ek = Self::pack(k);
        let mask = self.table.len() - 1;
        let mut s = (Self::hash(ek) as usize) & mask;
        loop {
            let tk = self.table[s].0;
            if tk == ek {
                self.table[s].1 = val;
                return;
            }
            if tk == u64::MAX {
                self.table[s] = (ek, val);
                self.len += 1;
                return;
            }
            s = (s + 1) & mask;
        }
    }

    #[inline(never)]
    pub(crate) fn inc(&mut self, k: (usize, usize)) {
        if self.len * 2 >= self.table.len() {
            self.grow();
        }
        let ek = Self::pack(k);
        let mask = self.table.len() - 1;
        let mut s = (Self::hash(ek) as usize) & mask;
        loop {
            let tk = self.table[s].0;
            if tk == ek {
                self.table[s].1 += 1;
                return;
            }
            if tk == u64::MAX {
                self.table[s] = (ek, 1);
                self.len += 1;
                return;
            }
            s = (s + 1) & mask;
        }
    }

    #[inline(never)]
    pub(crate) fn sorted_entries(&self) -> Vec<((usize, usize), usize)> {
        let mut raw: Vec<(u64, usize)> = Vec::with_capacity(self.len);
        for &(ek, val) in &self.table {
            if ek != u64::MAX {
                raw.push((ek, val));
            }
        }
        sort_u64_usize(&mut raw);
        raw.into_iter()
            .map(|(ek, val)| (((ek >> 32) as usize, (ek & 0xffff_ffff) as usize), val))
            .collect()
    }
}

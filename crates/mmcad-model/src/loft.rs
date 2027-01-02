//! Station-table superellipse loft (`station_loft`) with Fritsch-Carlson monotone
//! cubic interpolation, Wang et al. (2008) Rotation Minimizing Frames, exact shared
//! boundary rings, and ridge-snapping fold strokes.

use crate::math::{
    axis_frame, canon_f32, deg_to_rad, det_powf, det_sin_cos, det_sin_cos_turn, sample_rmf_frame,
    smoothstep01, wrap_angle_pi, LoftAxis, MonotoneCubic, PathCurve, StationFrame, Vec3, PI, TAU,
};
use mmcad_ir::{IrFace, IrMesh};

/// One measured cross-section station row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StationRow {
    pub s: f64,
    pub half_width: f64,
    pub front: f64,
    pub back: f64,
    pub square: f64,
    pub cx: f64,
    pub cy: f64,
    pub twist_deg: f64,
}

impl StationRow {
    pub fn simple(s: f64, half_width: f64, front: f64, back: f64, square: f64) -> Self {
        Self {
            s,
            half_width,
            front,
            back,
            square,
            cx: 0.0,
            cy: 0.0,
            twist_deg: 0.0,
        }
    }
}

/// Which loft end(s) remain open without end caps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoftOpen {
    #[default]
    Auto,
    None,
    Start,
    End,
    Both,
}

/// Surface fold stroke polyline `(s, angle_deg)` with lateral `width` and ridge `height`.
/// Positive `height` raises a crisp outward crest; negative `height` indents a groove.
#[derive(Debug, Clone, PartialEq)]
pub struct FoldStroke {
    pub points: Vec<(f64, f64)>,
    pub width: f64,
    pub height: f64,
}

/// Full configuration for [`build_station_loft`].
#[derive(Debug, Clone)]
pub struct StationLoftSpec {
    pub rows: Vec<StationRow>,
    pub axis: LoftAxis,
    pub path: Option<Vec<[f64; 3]>>,
    pub segs: Option<usize>,
    pub rings: Option<usize>,
    pub open: LoftOpen,
    pub start_ring: Option<Vec<[f64; 3]>>,
    pub end_ring: Option<Vec<[f64; 3]>>,
    pub folds: Vec<FoldStroke>,
}

impl StationLoftSpec {
    pub fn new(rows: Vec<StationRow>) -> Self {
        Self {
            rows,
            axis: LoftAxis::Z,
            path: None,
            segs: None,
            rings: None,
            open: LoftOpen::Auto,
            start_ring: None,
            end_ring: None,
            folds: Vec::new(),
        }
    }
}

/// Sampled interpolated cross-section table produced directly by monotone splines
/// (exposed for exact zero-overshoot verification tests).
#[derive(Debug, Clone)]
pub struct InterpolatedStation {
    pub s: f64,
    pub half_width: f64,
    pub front: f64,
    pub back: f64,
    pub square: f64,
    pub cx: f64,
    pub cy: f64,
    pub twist_deg: f64,
}

struct StationSplines {
    s_min: f64,
    s_max: f64,
    s_span: f64,
    hw: MonotoneCubic,
    front: MonotoneCubic,
    back: MonotoneCubic,
    square: MonotoneCubic,
    cx: MonotoneCubic,
    cy: MonotoneCubic,
    twist: MonotoneCubic,
}

impl StationSplines {
    fn from_rows(rows: &[StationRow]) -> Result<Self, String> {
        if rows.len() < 2 {
            return Err("station_loft: requires at least 2 station rows".into());
        }
        let mut s = Vec::with_capacity(rows.len());
        let mut hw = Vec::with_capacity(rows.len());
        let mut front = Vec::with_capacity(rows.len());
        let mut back = Vec::with_capacity(rows.len());
        let mut square = Vec::with_capacity(rows.len());
        let mut cx = Vec::with_capacity(rows.len());
        let mut cy = Vec::with_capacity(rows.len());
        let mut twist = Vec::with_capacity(rows.len());

        for (i, r) in rows.iter().enumerate() {
            if !r.s.is_finite()
                || !r.half_width.is_finite()
                || !r.front.is_finite()
                || !r.back.is_finite()
                || !r.square.is_finite()
                || !r.cx.is_finite()
                || !r.cy.is_finite()
                || !r.twist_deg.is_finite()
            {
                return Err(format!("station_loft: row {i} contains non-finite value"));
            }
            if i > 0 && r.s <= rows[i - 1].s + 1e-9 {
                return Err(format!(
                    "station_loft: stations must be strictly increasing (row {i}: s={} <= {})",
                    r.s,
                    rows[i - 1].s
                ));
            }
            if r.half_width <= 1e-6 || r.front <= 1e-6 || r.back <= 1e-6 {
                return Err(format!(
                    "station_loft: row {i} dimensions must be positive (hw={}, front={}, back={})",
                    r.half_width, r.front, r.back
                ));
            }
            if !(0.25..=64.0).contains(&r.square) {
                return Err(format!(
                    "station_loft: row {i} square={} out of supported range [0.25, 64.0]",
                    r.square
                ));
            }
            s.push(r.s);
            hw.push(r.half_width);
            front.push(r.front);
            back.push(r.back);
            square.push(r.square);
            cx.push(r.cx);
            cy.push(r.cy);
            twist.push(r.twist_deg);
        }
        let s_min = s[0];
        let s_max = s[s.len() - 1];
        Ok(Self {
            s_min,
            s_max,
            s_span: s_max - s_min,
            hw: MonotoneCubic::new(s.clone(), hw)?,
            front: MonotoneCubic::new(s.clone(), front)?,
            back: MonotoneCubic::new(s.clone(), back)?,
            square: MonotoneCubic::new(s.clone(), square)?,
            cx: MonotoneCubic::new(s.clone(), cx)?,
            cy: MonotoneCubic::new(s.clone(), cy)?,
            twist: MonotoneCubic::new(s, twist)?,
        })
    }

    fn eval(&self, s: f64) -> InterpolatedStation {
        InterpolatedStation {
            s,
            half_width: self.hw.eval(s),
            front: self.front.eval(s),
            back: self.back.eval(s),
            square: self.square.eval(s),
            cx: self.cx.eval(s),
            cy: self.cy.eval(s),
            twist_deg: self.twist.eval(s),
        }
    }
}

/// Signed-power superellipse profile point in local `(u, v)` coordinates.
/// Negative `sin` corresponds to `-v` (`front`), positive `sin` to `+v` (`back`).
fn eval_superellipse_uv(st: &InterpolatedStation, sin_t: f64, cos_t: f64) -> (f64, f64) {
    let exp = 2.0 / st.square;
    let abs_c = cos_t.abs();
    let abs_s = sin_t.abs();
    let sx = if cos_t < 0.0 {
        -1.0
    } else if cos_t > 0.0 {
        1.0
    } else {
        0.0
    };
    let sy = if sin_t < 0.0 {
        -1.0
    } else if sin_t > 0.0 {
        1.0
    } else {
        0.0
    };
    let depth = if sin_t < 0.0 { st.front } else { st.back };
    let u0 = st.half_width * sx * det_powf(abs_c, exp);
    let v0 = depth * sy * det_powf(abs_s, exp);
    if st.twist_deg.abs() > 1e-12 {
        let (st_tw, ct_tw) = det_sin_cos(deg_to_rad(st.twist_deg));
        let u = u0 * ct_tw - v0 * st_tw + st.cx;
        let v = u0 * st_tw + v0 * ct_tw + st.cy;
        (u, v)
    } else {
        (u0 + st.cx, v0 + st.cy)
    }
}

fn eval_surface_point(
    splines: &StationSplines,
    axis: LoftAxis,
    path_data: Option<(&PathCurve, &[f64], &[StationFrame])>,
    s: f64,
    theta: f64,
) -> (Vec3, InterpolatedStation, StationFrame) {
    let st = splines.eval(s);
    let (sin_t, cos_t) = det_sin_cos(theta);
    let (u, v) = eval_superellipse_uv(&st, sin_t, cos_t);
    let frame = match path_data {
        Some((curve, arc_samples, rmf)) => {
            let a = ((s - splines.s_min) / splines.s_span).clamp(0.0, 1.0) * curve.total_len();
            sample_rmf_frame(arc_samples, rmf, a)
        }
        None => axis_frame(axis, s),
    };
    let p = frame.origin + frame.u * u + frame.v * v;
    (p, st, frame)
}

fn eval_surface_point_exact_turn(
    splines: &StationSplines,
    frame: StationFrame,
    s: f64,
    j: usize,
    segs: usize,
) -> Vec3 {
    let st = splines.eval(s);
    let (sin_t, cos_t) = det_sin_cos_turn(j, segs);
    let (u, v) = eval_superellipse_uv(&st, sin_t, cos_t);
    frame.origin + frame.u * u + frame.v * v
}

/// Deterministic Largest-Remainder station ring schedule preserving every input knot verbatim.
pub fn build_ring_schedule(rows: &[StationRow], target_rings: usize) -> Result<Vec<f64>, String> {
    let k_count = rows.len();
    if k_count < 2 {
        return Err("station_loft: requires at least 2 station rows".into());
    }
    if target_rings < k_count {
        return Err(format!(
            "station_loft: rings={target_rings} is smaller than row count ({k_count})"
        ));
    }
    if target_rings > 2048 {
        return Err(format!(
            "station_loft: rings={target_rings} exceeds safety limit (2048)"
        ));
    }
    let extra = target_rings - k_count;
    let spans = k_count - 1;
    let mut alloc = vec![0usize; spans];
    if extra > 0 {
        let total = rows[k_count - 1].s - rows[0].s;
        let mut remainders: Vec<(f64, usize)> = Vec::with_capacity(spans);
        let mut used = 0usize;
        for i in 0..spans {
            let exact = (extra as f64) * (rows[i + 1].s - rows[i].s) / total;
            let base = exact.floor() as usize;
            alloc[i] = base;
            used += base;
            remainders.push((exact - base as f64, i));
        }
        // Deterministic descending remainder sort with lowest span index tie-break.
        for i in 1..remainders.len() {
            let mut j = i;
            while j > 0 {
                let (ra, ia) = remainders[j];
                let (rb, ib) = remainders[j - 1];
                if ra > rb + 1e-15 || ((ra - rb).abs() <= 1e-15 && ia < ib) {
                    remainders.swap(j, j - 1);
                    j -= 1;
                } else {
                    break;
                }
            }
        }
        let rem = extra - used;
        for &(_, idx) in remainders.iter().take(rem) {
            alloc[idx] += 1;
        }
    }
    let mut out = Vec::with_capacity(target_rings);
    for i in 0..spans {
        let s0 = rows[i].s;
        let s1 = rows[i + 1].s;
        out.push(s0);
        let sub = alloc[i];
        for m in 1..=sub {
            let t = (m as f64) / ((sub + 1) as f64);
            out.push(s0 + t * (s1 - s0));
        }
    }
    out.push(rows[k_count - 1].s);
    Ok(out)
}

/// Evaluate the monotone cubic station schedule directly without building a mesh.
pub fn sample_station_schedule(
    rows: &[StationRow],
    rings: usize,
) -> Result<Vec<InterpolatedStation>, String> {
    let splines = StationSplines::from_rows(rows)?;
    let sched = build_ring_schedule(rows, rings)?;
    Ok(sched.into_iter().map(|s| splines.eval(s)).collect())
}

struct PreparedStroke {
    /// Unwrapped chart points `(arc_a, theta_rad)` and cumulative 2D chart lengths.
    pts: Vec<(f64, f64)>,
    cum_len: Vec<f64>,
    total_len: f64,
    width: f64,
    height: f64,
}

fn mean_radius_at(st: &InterpolatedStation) -> f64 {
    0.5 * (st.half_width + 0.5 * (st.front + st.back))
}

fn prepare_strokes(
    strokes: &[FoldStroke],
    splines: &StationSplines,
    arc_scale: f64,
) -> Result<Vec<PreparedStroke>, String> {
    let mut out = Vec::with_capacity(strokes.len());
    for (si, st) in strokes.iter().enumerate() {
        if st.points.len() < 2 {
            return Err(format!(
                "station_loft: fold[{si}] requires at least 2 (s, angle) points"
            ));
        }
        if !st.width.is_finite() || st.width <= 1e-6 {
            return Err(format!(
                "station_loft: fold[{si}] width must be finite and > 0 (got {})",
                st.width
            ));
        }
        if !st.height.is_finite() {
            return Err(format!(
                "station_loft: fold[{si}] height must be finite (got {})",
                st.height
            ));
        }
        let mut pts = Vec::with_capacity(st.points.len());
        let mut prev_theta = 0.0f64;
        for (pi, &(s_val, ang_deg)) in st.points.iter().enumerate() {
            if !s_val.is_finite() || !ang_deg.is_finite() {
                return Err(format!(
                    "station_loft: fold[{si}] point {pi} contains non-finite value"
                ));
            }
            let a = (s_val - splines.s_min) * arc_scale;
            let raw_theta = deg_to_rad(ang_deg);
            let theta = if pi == 0 {
                wrap_angle_pi(raw_theta)
            } else {
                prev_theta + wrap_angle_pi(raw_theta - prev_theta)
            };
            prev_theta = theta;
            pts.push((a, theta));
        }
        let mut cum_len = vec![0.0f64; pts.len()];
        for i in 1..pts.len() {
            let (a0, t0) = pts[i - 1];
            let (a1, t1) = pts[i];
            let s_mid = (splines.s_min + 0.5 * (a0 + a1) / arc_scale)
                .clamp(splines.s_min, splines.s_max);
            let r_mid = mean_radius_at(&splines.eval(s_mid));
            let da = a1 - a0;
            let dt = (t1 - t0) * r_mid;
            cum_len[i] = cum_len[i - 1] + (da * da + dt * dt).sqrt();
        }
        let total_len = cum_len[cum_len.len() - 1];
        if total_len <= 1e-9 {
            return Err(format!(
                "station_loft: fold[{si}] polyline has zero surface length"
            ));
        }
        out.push(PreparedStroke {
            pts,
            cum_len,
            total_len,
            width: st.width,
            height: st.height,
        });
    }
    Ok(out)
}

/// Closest point on a fold stroke polyline in local physical surface chart `(a, r_bar * theta)`.
/// Returns `(dist_perp, tau_in_01, closest_a, closest_theta_wrapped_near_query)`.
fn closest_on_stroke(
    stroke: &PreparedStroke,
    a_q: f64,
    theta_q: f64,
    r_bar: f64,
) -> (f64, f64, f64, f64) {
    let mut best_d = f64::INFINITY;
    let mut best_tau = 0.0;
    let mut best_a = a_q;
    let mut best_theta = theta_q;

    for i in 0..(stroke.pts.len() - 1) {
        let (a0, t0_base) = stroke.pts[i];
        let (a1, t1_base) = stroke.pts[i + 1];
        let seg_len = stroke.cum_len[i + 1] - stroke.cum_len[i];
        if seg_len <= 1e-12 {
            continue;
        }
        let t_mid = 0.5 * (t0_base + t1_base);
        // Pick periodic branch closest to theta_q.
        let shift = TAU * ((theta_q - t_mid) / TAU).round();
        let t0 = t0_base + shift;
        let t1 = t1_base + shift;

        let pa_x = a0;
        let pa_y = t0 * r_bar;
        let pb_x = a1;
        let pb_y = t1 * r_bar;
        let pq_x = a_q;
        let pq_y = theta_q * r_bar;
        let dx = pb_x - pa_x;
        let dy = pb_y - pa_y;
        let denom = dx * dx + dy * dy;
        let u = if denom > 1e-18 {
            (((pq_x - pa_x) * dx + (pq_y - pa_y) * dy) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cx = pa_x + dx * u;
        let cy = pa_y + dy * u;
        let dist = ((pq_x - cx) * (pq_x - cx) + (pq_y - cy) * (pq_y - cy)).sqrt();
        if dist < best_d {
            best_d = dist;
            best_tau = (stroke.cum_len[i] + u * seg_len) / stroke.total_len;
            best_a = a0 + (a1 - a0) * u;
            best_theta = t0 + (t1 - t0) * u;
        }
    }
    (best_d, best_tau, best_a, best_theta)
}

fn eval_surface_normal(
    splines: &StationSplines,
    axis: LoftAxis,
    path_data: Option<(&PathCurve, &[f64], &[StationFrame])>,
    s: f64,
    theta: f64,
    base_frame: StationFrame,
) -> Vec3 {
    let d_theta = 1e-4;
    let ds = (splines.s_span * 1e-4).max(1e-5);
    let s_lo = (s - ds).max(splines.s_min);
    let s_hi = (s + ds).min(splines.s_max);
    let (p_tm, _, _) = eval_surface_point(splines, axis, path_data, s, theta - d_theta);
    let (p_tp, _, _) = eval_surface_point(splines, axis, path_data, s, theta + d_theta);
    let (p_sm, _, _) = eval_surface_point(splines, axis, path_data, s_lo, theta);
    let (p_sp, _, _) = eval_surface_point(splines, axis, path_data, s_hi, theta);
    let dt = p_tp - p_tm;
    let dss = p_sp - p_sm;
    let n = dt.cross(dss);
    if n.len_sq() > 1e-18 {
        n.normalized()
    } else {
        let (sin_t, cos_t) = det_sin_cos(theta);
        (base_frame.u * cos_t + base_frame.v * sin_t).normalized()
    }
}

/// Build an all-quad-sided `IrMesh` from a station table with optional RMF curve,
/// exact shared boundary rings, and ridge-snapped fold strokes.
pub fn build_station_loft(spec: &StationLoftSpec) -> Result<IrMesh, String> {
    let splines = StationSplines::from_rows(&spec.rows)?;

    if let (Some(sr), Some(er)) = (spec.start_ring.as_ref(), spec.end_ring.as_ref()) {
        if sr.len() != er.len() {
            return Err(format!(
                "station_loft: start_ring ({}) and end_ring ({}) vertex counts differ",
                sr.len(),
                er.len()
            ));
        }
    }
    let ring_len_opt = spec
        .start_ring
        .as_ref()
        .or(spec.end_ring.as_ref())
        .map(Vec::len);
    let segs = match (spec.segs, ring_len_opt) {
        (Some(s), Some(rl)) => {
            if s != rl {
                return Err(format!(
                    "station_loft: segs={s} does not match shared ring vertex count ({rl})"
                ));
            }
            s
        }
        (None, Some(rl)) => rl,
        (Some(s), None) => s,
        (None, None) => 32,
    };
    if !(3..=256).contains(&segs) {
        return Err(format!(
            "station_loft: segs={segs} out of supported range [3, 256]"
        ));
    }

    if let Some(ref sr) = spec.start_ring {
        if sr.iter().any(|&p| !Vec3::from_array(p).is_finite()) {
            return Err("station_loft: start_ring contains non-finite vertex".into());
        }
    }
    if let Some(ref er) = spec.end_ring {
        if er.iter().any(|&p| !Vec3::from_array(p).is_finite()) {
            return Err("station_loft: end_ring contains non-finite vertex".into());
        }
    }

    let path_curve = match spec.path {
        Some(ref pts) => Some(PathCurve::new(pts)?),
        None => None,
    };

    let default_rings = {
        let base = 4 * spec.rows.len() - 3;
        let p_min = path_curve.as_ref().map_or(0, PathCurve::len_raw);
        base.max(p_min).clamp(spec.rows.len(), 512)
    };
    let n_rings = spec.rings.unwrap_or(default_rings);
    let s_sched = build_ring_schedule(&spec.rows, n_rings)?;

    let (open_start, open_end) = match spec.open {
        LoftOpen::Auto => (spec.start_ring.is_some(), spec.end_ring.is_some()),
        LoftOpen::None => (false, false),
        LoftOpen::Start => (true, spec.end_ring.is_some()),
        LoftOpen::End => (spec.start_ring.is_some(), true),
        LoftOpen::Both => (true, true),
    };

    // Precompute arc-length schedule and Rotation Minimizing Frames (when `path=` is set).
    let (arc_scale, total_arc, rmf_data) = match path_curve.as_ref() {
        Some(curve) => {
            let scale = curve.total_len() / splines.s_span;
            let arcs: Vec<f64> = s_sched
                .iter()
                .map(|&s| ((s - splines.s_min) * scale).clamp(0.0, curve.total_len()))
                .collect();
            let frames = curve.rmf_frames(&arcs);
            (scale, curve.total_len(), Some((curve, arcs, frames)))
        }
        None => (1.0, splines.s_span, None),
    };
    let path_ref = rmf_data
        .as_ref()
        .map(|(c, a, f)| (*c, a.as_slice(), f.as_slice()));

    let strokes = prepare_strokes(&spec.folds, &splines, arc_scale)?;

    let mut mesh = IrMesh::default();
    let mut ring_indices: Vec<Vec<usize>> = Vec::with_capacity(n_rings);
    let mut v_coords: Vec<f32> = Vec::with_capacity(n_rings);

    if strokes.is_empty() {
        for (ri, &s) in s_sched.iter().enumerate() {
            let frame = match path_ref {
                Some((_, _, frames)) => frames[ri],
                None => axis_frame(spec.axis, s),
            };
            let v_norm = canon_f32((((s - splines.s_min) * arc_scale) / total_arc).clamp(0.0, 1.0) as f32);
            v_coords.push(v_norm);
            let mut ring = Vec::with_capacity(segs);
            for j in 0..segs {
                let p = if ri == 0 {
                    if let Some(ref sr) = spec.start_ring {
                        Vec3::from_array(sr[j])
                    } else {
                        eval_surface_point_exact_turn(&splines, frame, s, j, segs)
                    }
                } else if ri == n_rings - 1 {
                    if let Some(ref er) = spec.end_ring {
                        Vec3::from_array(er[j])
                    } else {
                        eval_surface_point_exact_turn(&splines, frame, s, j, segs)
                    }
                } else {
                    eval_surface_point_exact_turn(&splines, frame, s, j, segs)
                };
                let vi = mesh.verts.len();
                mesh.verts.push(p.to_array());
                ring.push(vi);
            }
            ring_indices.push(ring);
        }
    } else {
        // Compute snapped (s', theta') surface chart coordinates so ridge crests follow
        // fold polylines cleanly without extra global subdivision or quad inversion.
        let dtheta_step = TAU / (segs as f64);
        let mut grid_s: Vec<Vec<f64>> = Vec::with_capacity(n_rings);
        let mut grid_theta: Vec<Vec<f64>> = Vec::with_capacity(n_rings);
        for (ri, &s) in s_sched.iter().enumerate() {
            let a_base = (s - splines.s_min) * arc_scale;
            let st_base = splines.eval(s);
            let r_bar = mean_radius_at(&st_base);
            let da_prev = if ri > 0 {
                (s - s_sched[ri - 1]) * arc_scale
            } else {
                0.0
            };
            let da_next = if ri + 1 < n_rings {
                (s_sched[ri + 1] - s) * arc_scale
            } else {
                0.0
            };
            let da_local = if ri > 0 && ri + 1 < n_rings {
                da_prev.min(da_next)
            } else {
                0.0
            };
            let cell_diag = (da_local * da_local + (r_bar * dtheta_step) * (r_bar * dtheta_step)).sqrt();
            let pin_ring = (ri == 0 && spec.start_ring.is_some())
                || (ri == n_rings - 1 && spec.end_ring.is_some());
            let lock_a = ri == 0 || ri == n_rings - 1;

            let mut row_s = Vec::with_capacity(segs);
            let mut row_t = Vec::with_capacity(segs);
            for j in 0..segs {
                let theta_base = wrap_angle_pi(TAU * (j as f64) / (segs as f64));
                let mut a_use = a_base;
                let mut t_use = theta_base;
                if !pin_ring {
                    let mut best_d = f64::INFINITY;
                    let mut best_target = None;
                    for stroke in &strokes {
                        let (dist, tau, ca, ct) = closest_on_stroke(stroke, a_base, theta_base, r_bar);
                        let cap_band = (0.5 * stroke.width).min(0.45 * cell_diag.max(r_bar * dtheta_step));
                        if tau > 0.02 && tau < 0.98 && dist <= cap_band && dist < best_d {
                            best_d = dist;
                            best_target = Some((ca, ct));
                        }
                    }
                    if let Some((ca, ct)) = best_target {
                        if !lock_a && da_local > 1e-9 {
                            let max_da = 0.35 * da_local;
                            a_use = a_base + (ca - a_base).clamp(-max_da, max_da);
                        }
                        let max_dt = 0.35 * dtheta_step;
                        t_use = theta_base + wrap_angle_pi(ct - theta_base).clamp(-max_dt, max_dt);
                    }
                }
                let s_use = (splines.s_min + a_use / arc_scale).clamp(splines.s_min, splines.s_max);
                row_s.push(s_use);
                row_t.push(t_use);
            }
            grid_s.push(row_s);
            grid_theta.push(row_t);
        }

        for (ri, &s_nom) in s_sched.iter().enumerate() {
            let v_norm = canon_f32(
                (((s_nom - splines.s_min) * arc_scale) / total_arc).clamp(0.0, 1.0) as f32,
            );
            v_coords.push(v_norm);
            let mut ring = Vec::with_capacity(segs);
            for j in 0..segs {
                let p = if let Some(sr) = spec.start_ring.as_deref().filter(|_| ri == 0) {
                    Vec3::from_array(sr[j])
                } else if let Some(er) = spec.end_ring.as_deref().filter(|_| ri == n_rings - 1) {
                    Vec3::from_array(er[j])
                } else {
                    let s_pt = grid_s[ri][j];
                    let t_pt = grid_theta[ri][j];
                    let a_pt = (s_pt - splines.s_min) * arc_scale;
                    let (p_base, st_pt, frame_pt) =
                        eval_surface_point(&splines, spec.axis, path_ref, s_pt, t_pt);
                    let r_bar = mean_radius_at(&st_pt);
                    let min_r = st_pt.half_width.min(st_pt.front.min(st_pt.back));
                    let mut dn = 0.0f64;
                    for stroke in &strokes {
                        let w_half = 0.5 * stroke.width;
                        let (dist, tau, _, _) = closest_on_stroke(stroke, a_pt, t_pt, r_bar);
                        if dist < w_half {
                            let lat = 1.0 - dist / w_half;
                            let lateral = lat * lat;
                            let end_dist = tau.min(1.0 - tau);
                            let taper = smoothstep01(end_dist / 0.22);
                            dn += stroke.height * taper * lateral;
                        }
                    }
                    if dn < -0.55 * min_r {
                        dn = -0.55 * min_r;
                    }
                    if dn.abs() > 1e-12 {
                        let mut n_surf =
                            eval_surface_normal(&splines, spec.axis, path_ref, s_pt, t_pt, frame_pt);
                        // Keep capped ends strictly planar by projecting normal off the tangent.
                        if (ri == 0 && !open_start) || (ri == n_rings - 1 && !open_end) {
                            let np = n_surf - frame_pt.t * n_surf.dot(frame_pt.t);
                            if np.len_sq() > 1e-12 {
                                n_surf = np.normalized();
                            } else {
                                dn = 0.0;
                            }
                        }
                        p_base + n_surf * dn
                    } else {
                        p_base
                    }
                };
                let vi = mesh.verts.len();
                mesh.verts.push(p.to_array());
                ring.push(vi);
            }
            ring_indices.push(ring);
        }
    }

    // All-quad lateral wall faces with normalized UV (u around, v along) and semantic tags.
    let inv_segs = 1.0 / (segs as f64);
    for ri in 0..(n_rings - 1) {
        let v0 = v_coords[ri];
        let v1 = v_coords[ri + 1];
        let mut tags = Vec::with_capacity(2);
        tags.push("side".to_string());
        if ri == 0 && open_start {
            tags.push("ring_start".to_string());
        }
        if ri + 2 == n_rings && open_end {
            tags.push("ring_end".to_string());
        }
        for j in 0..segs {
            let jn = (j + 1) % segs;
            let u0 = canon_f32((j as f64 * inv_segs) as f32);
            let u1 = canon_f32(((j + 1) as f64 * inv_segs) as f32);
            mesh.faces.push(IrFace {
                verts: vec![
                    ring_indices[ri][j],
                    ring_indices[ri][jn],
                    ring_indices[ri + 1][jn],
                    ring_indices[ri + 1][j],
                ],
                lineage: 1,
                op_id: 1,
                tags: tags.clone(),
                mat_id: 0,
                crease_encode: 0,
                weighted_flag: 0,
                part_group: 0,
                slot: None,
                uvs: vec![[u0, v0], [u1, v0], [u1, v1], [u0, v1]],
                uvs2: Vec::new(),
                normals: Vec::new(),
                colors: Vec::new(),
            });
        }
    }

    // End caps (triangulated fans only when closed).
    if !open_start {
        add_cap_fan(&mut mesh, &ring_indices[0], false, "ring_start", segs);
    }
    if !open_end {
        add_cap_fan(&mut mesh, &ring_indices[n_rings - 1], true, "ring_end", segs);
    }

    mesh.validate()?;
    Ok(mesh)
}

fn add_cap_fan(mesh: &mut IrMesh, ring: &[usize], outward_pos_t: bool, tag: &str, segs: usize) {
    let mut c = Vec3::ZERO;
    for &vi in ring {
        c += Vec3::from_array(mesh.verts[vi]);
    }
    c = c / (segs as f64);
    let ci = mesh.verts.len();
    mesh.verts.push(c.to_array());

    // Compute radial UV projection scale in the cap plane using the first two vertices.
    let p0 = Vec3::from_array(mesh.verts[ring[0]]);
    let d0 = p0 - c;
    let r_ref = d0.len().max(1e-6);
    let u_ax = d0 / r_ref;
    let mut max_r = r_ref;
    let mut cap_n = Vec3::ZERO;
    for j in 0..segs {
        let jn = (j + 1) % segs;
        let a = Vec3::from_array(mesh.verts[ring[j]]) - c;
        let b = Vec3::from_array(mesh.verts[ring[jn]]) - c;
        max_r = max_r.max(a.len());
        cap_n += a.cross(b);
    }
    let n_hat = if cap_n.len_sq() > 1e-18 {
        cap_n.normalized()
    } else {
        Vec3::Z
    };
    let v_ax = n_hat.cross(u_ax).normalized();
    let uv_of = |vi: usize| -> [f32; 2] {
        let d = Vec3::from_array(mesh.verts[vi]) - c;
        [
            canon_f32((0.5 + 0.48 * d.dot(u_ax) / max_r) as f32),
            canon_f32((0.5 + 0.48 * d.dot(v_ax) / max_r) as f32),
        ]
    };

    for j in 0..segs {
        let jn = (j + 1) % segs;
        let verts = if outward_pos_t {
            vec![ci, ring[j], ring[jn]]
        } else {
            vec![ci, ring[jn], ring[j]]
        };
        let uvs = vec![uv_of(verts[0]), uv_of(verts[1]), uv_of(verts[2])];
        mesh.faces.push(IrFace {
            verts,
            lineage: 1,
            op_id: 1,
            tags: vec![tag.to_string()],
            mat_id: 0,
            crease_encode: 0,
            weighted_flag: 0,
            part_group: 0,
            slot: None,
            uvs,
            uvs2: Vec::new(),
            normals: Vec::new(),
            colors: Vec::new(),
        });
    }
}

#[allow(dead_code)]
pub fn superellipse_area_approx(st: &InterpolatedStation, segs: usize) -> f64 {
    let mut area = 0.0;
    let pts: Vec<(f64, f64)> = (0..segs)
        .map(|j| {
            let (s, c) = det_sin_cos_turn(j, segs);
            eval_superellipse_uv(st, s, c)
        })
        .collect();
    for j in 0..segs {
        let jn = (j + 1) % segs;
        area += pts[j].0 * pts[jn].1 - pts[jn].0 * pts[j].1;
    }
    0.5 * area.abs()
}

#[allow(dead_code)]
pub fn station_row_pi() -> f64 {
    PI
}

//! Watertight, manifold, semantically tagged primitive & procedural generators.
//! All primitives follow Z-up right-handed coordinates with exact outward winding.

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use smallvec::smallvec;
use std::f64::consts::PI;

/// Axis-aligned box centered at the origin with dimensions (sx, sy, sz).
pub fn make_box(sx: f64, sy: f64, sz: f64, op_id: u32) -> PolyMesh {
    if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() || sx <= 1e-9 || sy <= 1e-9 || sz <= 1e-9 {
        return PolyMesh::new();
    }
    let hx = sx * 0.5;
    let hy = sy * 0.5;
    let hz = sz * 0.5;
    let mut m = PolyMesh::new();
    let v = [
        m.add_vert(Vec3::new(-hx, -hy, -hz)), // 0
        m.add_vert(Vec3::new(hx, -hy, -hz)),  // 1
        m.add_vert(Vec3::new(hx, hy, -hz)),   // 2
        m.add_vert(Vec3::new(-hx, hy, -hz)),  // 3
        m.add_vert(Vec3::new(-hx, -hy, hz)),  // 4
        m.add_vert(Vec3::new(hx, -hy, hz)),   // 5
        m.add_vert(Vec3::new(hx, hy, hz)),    // 6
        m.add_vert(Vec3::new(-hx, hy, hz)),   // 7
    ];
    m.add_face(smallvec![v[4], v[5], v[6], v[7]], op_id, Some("top"));
    m.add_face(smallvec![v[0], v[3], v[2], v[1]], op_id, Some("bottom"));
    m.add_face(smallvec![v[0], v[1], v[5], v[4]], op_id, Some("front"));
    m.add_face(smallvec![v[2], v[3], v[7], v[6]], op_id, Some("back"));
    m.add_face(smallvec![v[3], v[0], v[4], v[7]], op_id, Some("left"));
    m.add_face(smallvec![v[1], v[2], v[6], v[5]], op_id, Some("right"));
    m
}

/// Regular N-sided prism (or cylinder when segs is large) aligned with Z, centered at origin.
/// Vertices start at angle 0 (+X), so a 6-sided prism has X in [-r, r] and Y in [-0.866r, 0.866r].
pub fn make_cylinder(radius: f64, height: f64, segs: usize, op_id: u32) -> PolyMesh {
    make_cone(radius, radius, height, segs, op_id)
}

/// Cone or frustum aligned with Z, centered at origin (z in [-h/2, +h/2]).
pub fn make_cone(r_bot: f64, r_top: f64, height: f64, segs: usize, op_id: u32) -> PolyMesh {
    let segs = segs.clamp(3, 128);
    let hz = height * 0.5;
    let mut m = PolyMesh::new();

    if !height.is_finite()
        || height <= 1e-9
        || !r_bot.is_finite()
        || !r_top.is_finite()
        || r_bot < 0.0
        || r_top < 0.0
        || (r_top <= 1e-9 && r_bot <= 1e-9)
    {
        return m;
    }

    if r_top <= 1e-9 {
        let apex = m.add_vert(Vec3::new(0.0, 0.0, hz));
        let mut bot_ring = Vec::with_capacity(segs);
        for i in 0..segs {
            let a = 2.0 * PI * (i as f64) / (segs as f64);
            let (s, c) = crate::det_math::sin_cos(a);
            bot_ring.push(m.add_vert(Vec3::new(r_bot * c, r_bot * s, -hz)));
        }
        for i in 0..segs {
            let j = (i + 1) % segs;
            m.add_face(smallvec![bot_ring[i], bot_ring[j], apex], op_id, Some("side"));
        }
        let bot_rev: smallvec::SmallVec<[usize; 4]> = bot_ring.iter().rev().copied().collect();
        m.add_face(bot_rev, op_id, Some("bottom"));
        return m;
    }

    if r_bot <= 1e-9 {
        let apex = m.add_vert(Vec3::new(0.0, 0.0, -hz));
        let mut top_ring = Vec::with_capacity(segs);
        for i in 0..segs {
            let a = 2.0 * PI * (i as f64) / (segs as f64);
            let (s, c) = crate::det_math::sin_cos(a);
            top_ring.push(m.add_vert(Vec3::new(r_top * c, r_top * s, hz)));
        }
        for i in 0..segs {
            let j = (i + 1) % segs;
            m.add_face(smallvec![apex, top_ring[j], top_ring[i]], op_id, Some("side"));
        }
        let top_f: smallvec::SmallVec<[usize; 4]> = top_ring.iter().copied().collect();
        m.add_face(top_f, op_id, Some("top"));
        return m;
    }

    let mut bot_ring = Vec::with_capacity(segs);
    let mut top_ring = Vec::with_capacity(segs);
    for i in 0..segs {
        let a = 2.0 * PI * (i as f64) / (segs as f64);
        let (s, c) = crate::det_math::sin_cos(a);
        bot_ring.push(m.add_vert(Vec3::new(r_bot * c, r_bot * s, -hz)));
        top_ring.push(m.add_vert(Vec3::new(r_top * c, r_top * s, hz)));
    }
    for i in 0..segs {
        let j = (i + 1) % segs;
        m.add_face(
            smallvec![bot_ring[i], bot_ring[j], top_ring[j], top_ring[i]],
            op_id,
            Some("side"),
        );
    }
    let bot_rev: smallvec::SmallVec<[usize; 4]> = bot_ring.iter().rev().copied().collect();
    m.add_face(bot_rev, op_id, Some("bottom"));
    let top_f: smallvec::SmallVec<[usize; 4]> = top_ring.iter().copied().collect();
    m.add_face(top_f, op_id, Some("top"));
    m
}

/// UV sphere centered at origin.
pub fn make_sphere(radius: f64, u_segs: usize, v_segs: usize, op_id: u32) -> PolyMesh {
    if !radius.is_finite() || radius <= 1e-9 {
        return PolyMesh::new();
    }
    let u_segs = u_segs.clamp(4, 96);
    let v_segs = v_segs.clamp(3, 48);
    let mut m = PolyMesh::new();
    let south = m.add_vert(Vec3::new(0.0, 0.0, -radius));
    let north = m.add_vert(Vec3::new(0.0, 0.0, radius));
    let mut rings = Vec::with_capacity(v_segs - 1);
    for iv in 1..v_segs {
        let phi = -PI * 0.5 + PI * (iv as f64) / (v_segs as f64);
        let (sp, cp) = crate::det_math::sin_cos(phi);
        let mut ring = Vec::with_capacity(u_segs);
        for iu in 0..u_segs {
            let th = 2.0 * PI * (iu as f64) / (u_segs as f64);
            let (st, ct) = crate::det_math::sin_cos(th);
            ring.push(m.add_vert(Vec3::new(radius * cp * ct, radius * cp * st, radius * sp)));
        }
        rings.push(ring);
    }
    // South cap
    for iu in 0..u_segs {
        let j = (iu + 1) % u_segs;
        m.add_face(smallvec![south, rings[0][j], rings[0][iu]], op_id, Some("surface"));
    }
    // Middle quads
    for ir in 0..(rings.len() - 1) {
        for iu in 0..u_segs {
            let j = (iu + 1) % u_segs;
            m.add_face(
                smallvec![rings[ir][iu], rings[ir][j], rings[ir + 1][j], rings[ir + 1][iu]],
                op_id,
                Some("surface"),
            );
        }
    }
    // North cap
    let last = rings.len() - 1;
    for iu in 0..u_segs {
        let j = (iu + 1) % u_segs;
        m.add_face(smallvec![north, rings[last][iu], rings[last][j]], op_id, Some("surface"));
    }
    m
}

/// Torus centered at origin lying in the XY plane.
pub fn make_torus(major_r: f64, minor_r: f64, major_segs: usize, minor_segs: usize, op_id: u32) -> PolyMesh {
    if !major_r.is_finite() || !minor_r.is_finite() || major_r <= 1e-9 || minor_r <= 1e-9 {
        return PolyMesh::new();
    }
    let major_segs = major_segs.clamp(6, 96);
    let minor_segs = minor_segs.clamp(4, 48);
    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(major_segs);
    for i in 0..major_segs {
        let u = 2.0 * PI * (i as f64) / (major_segs as f64);
        let (su, cu) = crate::det_math::sin_cos(u);
        let mut ring = Vec::with_capacity(minor_segs);
        for j in 0..minor_segs {
            let v = 2.0 * PI * (j as f64) / (minor_segs as f64);
            let (sv, cv) = crate::det_math::sin_cos(v);
            let r = major_r + minor_r * cv;
            ring.push(m.add_vert(Vec3::new(r * cu, r * su, minor_r * sv)));
        }
        rings.push(ring);
    }
    for i in 0..major_segs {
        let ni = (i + 1) % major_segs;
        for j in 0..minor_segs {
            let nj = (j + 1) % minor_segs;
            m.add_face(
                smallvec![rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]],
                op_id,
                Some("surface"),
            );
        }
    }
    m.ensure_outward_winding();
    m
}

/// Validate a 3D sweep/tube path for finiteness, duplicate points, and 180-degree reversals.
pub(crate) fn validate_path_3d(points: &[Vec3], closed: bool, name: &str) -> Result<(), String> {
    if points.len() < 2 {
        return Err(format!("{name} requires at least 2 path points"));
    }
    if closed && points.len() < 3 {
        return Err(format!("closed {name} requires at least 3 path points"));
    }
    if points.len() > 256 {
        return Err(format!("{name} path exceeds maximum of 256 points"));
    }
    if points.iter().any(|p| !p.is_finite()) {
        return Err(format!("{name} path contains non-finite coordinates"));
    }
    let n = points.len();
    for i in 1..n {
        if (points[i] - points[i - 1]).len() <= 1e-9 {
            return Err(format!("{name} contains duplicate adjacent points"));
        }
    }
    if closed && (points[0] - points[n - 1]).len() <= 1e-9 {
        return Err(format!("closed {name} path must not repeat start point at end"));
    }
    for i in 1..(n - 1) {
        let d_prev = (points[i] - points[i - 1]).normalized();
        let d_next = (points[i + 1] - points[i]).normalized();
        if d_prev.dot(d_next) < -0.9999 {
            return Err(format!("{name} path reverses 180 degrees onto itself"));
        }
    }
    if closed {
        let d_last = (points[0] - points[n - 1]).normalized();
        let d_first = (points[1] - points[0]).normalized();
        if d_last.dot(d_first) < -0.9999 {
            return Err(format!("{name} path reverses 180 degrees onto itself"));
        }
        let d_prev = (points[n - 1] - points[n - 2]).normalized();
        if d_prev.dot(d_last) < -0.9999 {
            return Err(format!("{name} path reverses 180 degrees onto itself"));
        }
    }
    Ok(())
}

/// Revolve a 2D (radius, z) profile around the Z axis to form a watertight solid of revolution.
/// If the first or last point has radius > 0, it is automatically closed to the Z axis at that Z.
pub fn make_revolve(profile: &[(f64, f64)], segs: usize, op_id: u32) -> Result<PolyMesh, String> {
    make_revolve_ex(profile, segs, (1.0, 1.0), 0, 0.0, 0.0, op_id)
}

/// Revolve a 2D (radius, z) profile around the Z axis with optional elliptical X/Y scaling and
/// radial pleating (`r_eff = r * (1 + depth * cos(pleats * theta + phase))`).
/// Preserves exact `r = 0` pole closure (`WT=ok, NM=0`).
pub fn make_revolve_ex(
    profile: &[(f64, f64)],
    segs: usize,
    elliptic: (f64, f64),
    pleats: usize,
    depth: f64,
    phase: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !elliptic.0.is_finite() || !elliptic.1.is_finite() || elliptic.0 <= 1e-9 || elliptic.1 <= 1e-9 {
        return Err(format!(
            "revolve elliptic scales must be finite and positive (got ({}, {}))",
            elliptic.0, elliptic.1
        ));
    }
    if !depth.is_finite() || depth.abs() >= 0.85 {
        return Err(format!(
            "revolve pleat depth must be finite with |depth| < 0.85 (got {depth})"
        ));
    }
    if !phase.is_finite() {
        return Err("revolve phase must be finite".into());
    }
    if profile.len() < 2 {
        return Err("revolve profile requires at least 2 (r, z) points".into());
    }
    for (idx, &(r, z)) in profile.iter().enumerate() {
        if !r.is_finite() || !z.is_finite() {
            return Err(format!(
                "revolve profile point {idx} has non-finite coordinates (r={r}, z={z})"
            ));
        }
        if r < 0.0 {
            return Err(format!(
                "revolve profile radius must be non-negative (got r={r} at point {idx})"
            ));
        }
    }
    let segs = segs.clamp(6, 128);
    // Clean consecutive duplicates and build explicit list starting/ending at r=0 if needed
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for &(r, z) in profile {
        if let Some(&(pr, pz)) = pts.last() {
            if crate::det_math::hypot(pr - r, pz - z) < 1e-9 {
                continue;
            }
        }
        pts.push((r, z));
    }
    if pts.len() < 2 {
        return Err("revolve profile collapsed to fewer than 2 distinct points".into());
    }
    if !pts.iter().any(|&(r, _)| r > 1e-7) {
        return Err("revolve profile requires at least one point with positive radius".into());
    }
    let raw_closed_loop =
        crate::det_math::hypot(pts[0].0 - pts.last().unwrap().0, pts[0].1 - pts.last().unwrap().1)
            < 1e-7;
    let closed_loop = if raw_closed_loop {
        pts.pop();
        true
    } else if pts.len() >= 3 && pts.iter().all(|&(r, _)| r > 1e-7) {
        let scale = crate::curves::poly_scale_2d(&pts);
        let area = crate::curves::poly_area_2d(&pts);
        let valid_annulus = area.abs() > (1e-8 * scale * scale).max(1e-14)
            && !crate::curves::poly_has_self_intersection_2d(&pts, (1e-8 * scale).max(1e-12));
        if !valid_annulus {
            pts.insert(0, (0.0, pts[0].1));
            let lz = pts.last().unwrap().1;
            pts.push((0.0, lz));
        }
        valid_annulus
    } else {
        if pts[0].0 > 1e-7 {
            pts.insert(0, (0.0, pts[0].1));
        }
        if pts.last().unwrap().0 > 1e-7 {
            let lz = pts.last().unwrap().1;
            pts.push((0.0, lz));
        }
        false
    };

    let use_pleats = pleats > 0 && depth.abs() > 0.0;
    let mut m = PolyMesh::new();
    enum Ring {
        Pole(usize),
        Circle(Vec<usize>),
    }
    let mut rings = Vec::with_capacity(pts.len());
    for &(r, z) in &pts {
        if r <= 1e-7 {
            rings.push(Ring::Pole(m.add_vert(Vec3::new(0.0, 0.0, z))));
        } else {
            let mut ring = Vec::with_capacity(segs);
            for j in 0..segs {
                let a = 2.0 * PI * (j as f64) / (segs as f64);
                let (s, c) = crate::det_math::sin_cos(a);
                let r_eff = if use_pleats {
                    r * (1.0 + depth * crate::det_math::cos((pleats as f64) * a + phase))
                } else {
                    r
                };
                let x = crate::det_math::canon_f64(r_eff * elliptic.0 * c);
                let y = crate::det_math::canon_f64(r_eff * elliptic.1 * s);
                ring.push(m.add_vert(Vec3::new(x, y, z)));
            }
            rings.push(Ring::Circle(ring));
        }
    }

    let n = rings.len();
    let seg_count = if closed_loop { n } else { n - 1 };
    for i in 0..seg_count {
        let ni = (i + 1) % n;
        match (&rings[i], &rings[ni]) {
            (Ring::Pole(_), Ring::Pole(_)) => {}
            (Ring::Pole(p), Ring::Circle(c)) => {
                for j in 0..segs {
                    let nj = (j + 1) % segs;
                    m.add_face(smallvec![*p, c[nj], c[j]], op_id, Some("cap"));
                }
            }
            (Ring::Circle(c), Ring::Pole(p)) => {
                for j in 0..segs {
                    let nj = (j + 1) % segs;
                    m.add_face(smallvec![c[j], c[nj], *p], op_id, Some("cap"));
                }
            }
            (Ring::Circle(c0), Ring::Circle(c1)) => {
                for j in 0..segs {
                    let nj = (j + 1) % segs;
                    m.add_face(smallvec![c0[j], c0[nj], c1[nj], c1[j]], op_id, Some("profile"));
                }
            }
        }
    }
    m.ensure_outward_winding();
    Ok(m)
}

/// Sweep a circular tube along a 3D polyline using twist-free parallel transport frames.
pub fn make_tube(points: &[Vec3], radius: f64, ring_segs: usize, closed: bool, op_id: u32) -> Result<PolyMesh, String> {
    if !radius.is_finite() || radius <= 1e-9 {
        return Err(format!("tube requires radius > 0 (got {radius})"));
    }
    validate_path_3d(points, closed, "tube")?;
    let ring_segs = ring_segs.clamp(6, 64);
    let n = points.len();
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let t = if closed {
            points[(i + 1) % n] - points[(i + n - 1) % n]
        } else if i == 0 {
            points[1] - points[0]
        } else if i == n - 1 {
            points[n - 1] - points[n - 2]
        } else {
            points[i + 1] - points[i - 1]
        };
        let tn = t.normalized();
        if tn.len_sq() < 1e-12 {
            return Err("tube contains duplicate adjacent points".into());
        }
        tangents.push(tn);
    }

    // Initial frame
    let mut normal = if tangents[0].y.abs() < 0.9 {
        tangents[0].cross(Vec3::Y).normalized()
    } else {
        tangents[0].cross(Vec3::X).normalized()
    };
    let mut binormal = tangents[0].cross(normal).normalized();

    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(n);

    for i in 0..n {
        if i > 0 {
            let t_prev = tangents[i - 1];
            let t_curr = tangents[i];
            let axis = t_prev.cross(t_curr);
            let sin_a = axis.len();
            if sin_a > 1e-9 {
                let ax = axis / sin_a;
                let cos_a = t_prev.dot(t_curr).clamp(-1.0, 1.0);
                let ang = crate::det_math::atan2(sin_a, cos_a);
                normal = rodrigues(normal, ax, ang).normalized();
                binormal = t_curr.cross(normal).normalized();
            }
        }
        let mut ring = Vec::with_capacity(ring_segs);
        for j in 0..ring_segs {
            let a = 2.0 * PI * (j as f64) / (ring_segs as f64);
            let (s, c) = crate::det_math::sin_cos(a);
            let p = points[i] + normal * (radius * c) + binormal * (radius * s);
            ring.push(m.add_vert(p));
        }
        rings.push(ring);
    }

    let seg_count = if closed { n } else { n - 1 };
    for i in 0..seg_count {
        let ni = (i + 1) % n;
        for j in 0..ring_segs {
            let nj = (j + 1) % ring_segs;
            m.add_face(
                smallvec![rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]],
                op_id,
                Some("tube"),
            );
        }
    }
    if !closed {
        // Wall faces traverse rings[0] in reverse (nj -> j) and rings[n-1] forward (j -> nj),
        // so start_cap must traverse forward (j -> nj) and end_cap reverse (nj -> j) for consistent manifold winding.
        let start_cap: smallvec::SmallVec<[usize; 4]> = rings[0].iter().copied().collect();
        m.add_face(start_cap, op_id, Some("cap_start"));
        let end_cap: smallvec::SmallVec<[usize; 4]> = rings[n - 1].iter().rev().copied().collect();
        m.add_face(end_cap, op_id, Some("cap_end"));
    }
    m.ensure_outward_winding();
    Ok(m)
}

/// Elliptical arc tube in the XZ plane (ideal for handles, arches, hooks).
pub fn make_arc_tube(
    center: Vec3,
    rx: f64,
    rz: f64,
    start_deg: f64,
    end_deg: f64,
    tube_r: f64,
    arc_segs: usize,
    ring_segs: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !center.is_finite() {
        return Err("arc_tube center must have finite coordinates".into());
    }
    if !tube_r.is_finite() || tube_r <= 1e-9 {
        return Err(format!("arc_tube requires r > 0 (got {tube_r})"));
    }
    if !rx.is_finite() || !rz.is_finite() || (rx.abs() <= 1e-9 && rz.abs() <= 1e-9) {
        return Err(format!("arc_tube requires non-zero rx or rz (got rx={rx}, rz={rz})"));
    }
    if !(end_deg - start_deg).is_finite() || (end_deg - start_deg).abs() <= 1e-6 {
        return Err("arc_tube requires non-zero angular span".into());
    }
    let arc_segs = arc_segs.clamp(4, 128);
    let mut pts = Vec::with_capacity(arc_segs + 1);
    for i in 0..=arc_segs {
        let t = (start_deg + (end_deg - start_deg) * (i as f64) / (arc_segs as f64)).to_radians();
        let (st, ct) = crate::det_math::sin_cos(t);
        pts.push(Vec3::new(center.x + rx * ct, center.y, center.z + rz * st));
    }
    make_tube(&pts, tube_r, ring_segs, false, op_id)
}

/// Extrude a 2D simple polygon along Z from z0 to z1 (auto-cleans near-coincident duplicate points).
pub fn make_extrude_2d(pts_2d: &[(f64, f64)], z0: f64, z1: f64, op_id: u32) -> Result<PolyMesh, String> {
    crate::curves::make_extrude_2d_on_plane(
        pts_2d,
        &[],
        z0,
        z1,
        crate::curves::SketchPlane::Xy,
        op_id,
    )
}

/// Hollow cylinder / pipe aligned with Z, centered at origin (`z in [-h/2, +h/2]`).
/// Exact genus=1 manifold topology with zero booleans required.
pub fn make_pipe(r_out: f64, r_in: f64, height: f64, segs: usize, op_id: u32) -> Result<PolyMesh, String> {
    if !r_out.is_finite() || !r_in.is_finite() || r_out <= 1e-6 || r_in <= 1e-6 || r_in >= r_out - 1e-6 {
        return Err(format!("pipe requires 0 < r_in ({r_in}) < r_out ({r_out})"));
    }
    if !height.is_finite() || height <= 1e-6 {
        return Err("pipe height must be positive".into());
    }
    let segs = segs.clamp(6, 128);
    let hz = height * 0.5;
    let mut m = PolyMesh::new();
    let mut ob = Vec::with_capacity(segs);
    let mut ot = Vec::with_capacity(segs);
    let mut ib = Vec::with_capacity(segs);
    let mut it = Vec::with_capacity(segs);
    for i in 0..segs {
        let a = 2.0 * PI * (i as f64) / (segs as f64);
        let (s, c) = crate::det_math::sin_cos(a);
        ob.push(m.add_vert(Vec3::new(r_out * c, r_out * s, -hz)));
        ot.push(m.add_vert(Vec3::new(r_out * c, r_out * s, hz)));
        ib.push(m.add_vert(Vec3::new(r_in * c, r_in * s, -hz)));
        it.push(m.add_vert(Vec3::new(r_in * c, r_in * s, hz)));
    }
    for i in 0..segs {
        let j = (i + 1) % segs;
        // Outer wall (outward normal)
        m.add_face(smallvec![ob[i], ob[j], ot[j], ot[i]], op_id, Some("side"));
        // Inner bore (inward normal toward Z axis)
        m.add_face(smallvec![ib[j], ib[i], it[i], it[j]], op_id, Some("bore"));
        // Top annulus (+Z normal)
        m.add_face(smallvec![ot[i], ot[j], it[j], it[i]], op_id, Some("top"));
        // Bottom annulus (-Z normal)
        m.add_face(smallvec![ob[j], ob[i], ib[i], ib[j]], op_id, Some("bottom"));
    }
    m.ensure_outward_winding();
    Ok(m)
}

/// Resample a closed 2D CCW polygon uniformly by perimeter arc-length to `n` vertices,
/// phase-aligned so vertex 0 sits closest to angle 0 (+X from centroid) to prevent loft twist.
fn resample_closed_2d(pts_raw: &[(f64, f64)], n: usize) -> Result<Vec<(f64, f64)>, String> {
    if pts_raw.len() < 3 {
        return Err("loft profile requires at least 3 2D points".into());
    }
    // Ensure CCW winding
    let mut area2 = 0.0;
    let m = pts_raw.len();
    for i in 0..m {
        let (x0, y0) = pts_raw[i];
        let (x1, y1) = pts_raw[(i + 1) % m];
        area2 += x0 * y1 - x1 * y0;
    }
    let pts: Vec<(f64, f64)> = if area2 < 0.0 {
        pts_raw.iter().rev().copied().collect()
    } else {
        pts_raw.to_vec()
    };
    let mut cum = Vec::with_capacity(m + 1);
    cum.push(0.0);
    for i in 0..m {
        let a = pts[i];
        let b = pts[(i + 1) % m];
        cum.push(cum.last().unwrap() + crate::det_math::hypot(b.0 - a.0, b.1 - a.1));
    }
    let total = *cum.last().unwrap();
    if total < 1e-9 {
        return Err("loft profile has zero perimeter".into());
    }
    let mut sampled = Vec::with_capacity(n);
    let mut seg = 0usize;
    for k in 0..n {
        let target = total * (k as f64) / (n as f64);
        while seg + 1 < m && cum[seg + 1] < target {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let t = if s1 - s0 > 1e-12 { (target - s0) / (s1 - s0) } else { 0.0 };
        let a = pts[seg];
        let b = pts[(seg + 1) % m];
        sampled.push((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
    }
    // Rotate vertex ring so index 0 is closest to angle 0 (+X relative to centroid)
    let (mut cx, mut cy) = (0.0, 0.0);
    for &(x, y) in &sampled {
        cx += x;
        cy += y;
    }
    cx /= n as f64;
    cy /= n as f64;
    let mut best_i = 0usize;
    let mut best_ang = f64::INFINITY;
    for (i, &(x, y)) in sampled.iter().enumerate() {
        let ang = crate::det_math::atan2(y - cy, x - cx).abs();
        if ang < best_ang {
            best_ang = ang;
            best_i = i;
        }
    }
    sampled.rotate_left(best_i);
    Ok(sampled)
}

fn rotate_ring_to_angle_zero(pts: &mut [(f64, f64)]) {
    let n = pts.len();
    if n == 0 {
        return;
    }
    let (mut cx, mut cy) = (0.0, 0.0);
    for &(x, y) in pts.iter() {
        cx += x;
        cy += y;
    }
    cx /= n as f64;
    cy /= n as f64;
    let mut best_i = 0usize;
    let mut best_ang = f64::INFINITY;
    for (i, &(x, y)) in pts.iter().enumerate() {
        let ang = crate::det_math::atan2(y - cy, x - cx).abs();
        if ang < best_ang {
            best_ang = ang;
            best_i = i;
        }
    }
    pts.rotate_left(best_i);
}

fn clean_loft_poly_2d(pts_raw: &[(f64, f64)]) -> Result<Vec<(f64, f64)>, String> {
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(pts_raw.len());
    for &(x, y) in pts_raw {
        if let Some(&(px, py)) = pts.last() {
            if crate::det_math::hypot(x - px, y - py) <= 1e-9 {
                continue;
            }
        }
        pts.push((x, y));
    }
    while pts.len() >= 2 {
        let first = pts[0];
        let last = *pts.last().unwrap();
        if crate::det_math::hypot(last.0 - first.0, last.1 - first.1) <= 1e-9 {
            pts.pop();
        } else {
            break;
        }
    }
    if pts.len() < 3 {
        return Err("loft profile requires at least 3 2D points".into());
    }
    let scale = crate::curves::poly_scale_2d(&pts);
    let area = crate::curves::poly_area_2d(&pts);
    if !area.is_finite() || area.abs() <= (1e-11 * scale * scale).max(1e-15) {
        return Err("loft profile is degenerate (zero area)".into());
    }
    if area < 0.0 {
        pts.reverse();
    }
    if crate::curves::poly_has_self_intersection_2d(&pts, (1e-8 * scale).max(1e-12)) {
        return Err("loft profile self-intersects".into());
    }
    Ok(pts)
}

/// Watertight loft interpolating arbitrary 2D cross-section polygons across elevations `(z, poly_2d)`.
/// Automatically pins sharp profile corners so polygon corners are never rounded off during resampling.
pub fn make_loft(sections: &[(f64, Vec<(f64, f64)>)], segs: usize, op_id: u32) -> Result<PolyMesh, String> {
    if sections.len() < 2 {
        return Err("loft requires at least 2 (z, profile) sections".into());
    }
    for (z, prof) in sections {
        if !z.is_finite() || prof.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
            return Err("loft sections must have finite coordinates".into());
        }
    }
    let mut ordered = sections.to_vec();
    for i in 1..ordered.len() {
        let mut j = i;
        while j > 0
            && crate::det_math::f64_total_key(ordered[j].0)
                < crate::det_math::f64_total_key(ordered[j - 1].0)
        {
            ordered.swap(j, j - 1);
            j -= 1;
        }
    }

    let mut clean_secs: Vec<(f64, Vec<(f64, f64)>)> = Vec::with_capacity(ordered.len());
    let mut corners_per_sec: Vec<Vec<usize>> = Vec::with_capacity(ordered.len());
    for (z, prof) in ordered {
        let pts = clean_loft_poly_2d(&prof)?;
        let corners = crate::curves::detect_sharp_corners_2d(&pts, 25.0);
        clean_secs.push((z, pts));
        corners_per_sec.push(corners);
    }

    let max_k = corners_per_sec.iter().map(Vec::len).max().unwrap_or(0);
    let eff_segs = segs.clamp(8, 128).max(max_k);
    let all_same_sharp = max_k > 0 && corners_per_sec.iter().all(|c| c.len() == max_k);

    let mut sampled_rings: Vec<Vec<(f64, f64)>> = Vec::with_capacity(clean_secs.len());
    if max_k == 0 {
        for (_, pts) in &clean_secs {
            sampled_rings.push(resample_closed_2d(pts, eff_segs)?);
        }
    } else if all_same_sharp {
        let k = max_k;
        {
            let pts0 = &clean_secs[0].1;
            let (mut cx, mut cy) = (0.0, 0.0);
            for &(x, y) in pts0 {
                cx += x;
                cy += y;
            }
            cx /= pts0.len() as f64;
            cy /= pts0.len() as f64;
            let mut best_c = 0usize;
            let mut best_ang = f64::INFINITY;
            for (ci, &vi) in corners_per_sec[0].iter().enumerate() {
                let ang = crate::det_math::atan2(pts0[vi].1 - cy, pts0[vi].0 - cx).abs();
                if ang < best_ang {
                    best_ang = ang;
                    best_c = ci;
                }
            }
            corners_per_sec[0].rotate_left(best_c);
        }
        for s in 1..clean_secs.len() {
            let prev_pts = &clean_secs[s - 1].1;
            let prev_c = &corners_per_sec[s - 1];
            let curr_pts = &clean_secs[s].1;
            let curr_c = &corners_per_sec[s];
            let mut best_shift = 0usize;
            let mut best_cost = f64::INFINITY;
            for shift in 0..k {
                let mut cost = 0.0;
                for c in 0..k {
                    let a = prev_pts[prev_c[c]];
                    let b = curr_pts[curr_c[(c + shift) % k]];
                    let dx = a.0 - b.0;
                    let dy = a.1 - b.1;
                    cost += dx * dx + dy * dy;
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_shift = shift;
                }
            }
            corners_per_sec[s].rotate_left(best_shift);
        }
        let mut mean_fracs = vec![0.0; k];
        for (s, (_, pts)) in clean_secs.iter().enumerate() {
            let (lens, total) = crate::curves::span_arc_lengths_2d(pts, &corners_per_sec[s]);
            for c in 0..k {
                mean_fracs[c] += lens[c] / total;
            }
        }
        let span_segs = crate::curves::allocate_span_segs(&mean_fracs, eff_segs);
        for (s, (_, pts)) in clean_secs.iter().enumerate() {
            let (ring_pts, _) =
                crate::curves::resample_spans_2d(pts, &corners_per_sec[s], &span_segs);
            sampled_rings.push(ring_pts);
        }
    } else {
        for (s, (_, pts)) in clean_secs.iter().enumerate() {
            let mut ring_pts = if corners_per_sec[s].is_empty() {
                resample_closed_2d(pts, eff_segs)?
            } else {
                let (lens, _) = crate::curves::span_arc_lengths_2d(pts, &corners_per_sec[s]);
                let span_segs = crate::curves::allocate_span_segs(&lens, eff_segs);
                crate::curves::resample_spans_2d(pts, &corners_per_sec[s], &span_segs).0
            };
            if s == 0 {
                rotate_ring_to_angle_zero(&mut ring_pts);
            } else {
                let shift = crate::curves::best_cyclic_shift_2d(&sampled_rings[s - 1], &ring_pts);
                ring_pts.rotate_left(shift);
            }
            sampled_rings.push(ring_pts);
        }
    }

    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(clean_secs.len());
    for ((z, _), ring_pts) in clean_secs.iter().zip(sampled_rings.into_iter()) {
        let mut ring = Vec::with_capacity(ring_pts.len());
        for (x, y) in ring_pts {
            ring.push(m.add_vert(Vec3::new(x, y, *z)));
        }
        rings.push(ring);
    }
    let ring_len = rings[0].len();
    for s in 0..(rings.len() - 1) {
        for i in 0..ring_len {
            let j = (i + 1) % ring_len;
            m.add_face(
                smallvec![rings[s][i], rings[s][j], rings[s + 1][j], rings[s + 1][i]],
                op_id,
                Some("loft"),
            );
        }
    }
    let bot_rev: smallvec::SmallVec<[usize; 4]> = rings[0].iter().rev().copied().collect();
    m.add_face(bot_rev, op_id, Some("bottom"));
    let top_f: smallvec::SmallVec<[usize; 4]> = rings.last().unwrap().iter().copied().collect();
    m.add_face(top_f, op_id, Some("top"));
    m.ensure_outward_winding();
    Ok(m)
}

/// Watertight 3D-printable helical screw thread shaft aligned with Z (z in [0, pitch * turns]).
/// Uses smooth trapezoidal V-thread radial displacement with clean entry/exit runout tapers.
pub fn make_thread(
    r_minor: f64,
    r_major: f64,
    pitch: f64,
    turns: f64,
    segs_per_turn: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !r_minor.is_finite() || !r_major.is_finite() || r_minor <= 1e-5 || r_major <= r_minor + 1e-5 {
        return Err("thread requires 0 < r_minor < r_major".into());
    }
    if !pitch.is_finite() || !turns.is_finite() || pitch <= 1e-5 || turns <= 0.25 {
        return Err("thread requires pitch > 0 and turns > 0.25".into());
    }
    let segs = segs_per_turn.clamp(12, 96);
    let height = pitch * turns;
    let rings_per_pitch = 8usize;
    let n_rings = ((turns * rings_per_pitch as f64).ceil() as usize).clamp(8, 128);
    let depth = r_major - r_minor;

    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(n_rings + 1);
    for ir in 0..=n_rings {
        let u = (ir as f64) / (n_rings as f64);
        let z = u * height;
        // Smooth entry/exit thread fade over first & last 0.35 pitch so end caps stay exact circles
        let fade_lo = (z / (0.35 * pitch)).clamp(0.0, 1.0);
        let fade_hi = ((height - z) / (0.35 * pitch)).clamp(0.0, 1.0);
        let fade = fade_lo.min(fade_hi);

        let mut ring = Vec::with_capacity(segs);
        for j in 0..segs {
            let frac = (j as f64) / (segs as f64);
            let a = 2.0 * PI * frac;
            let phase = ((z / pitch) - frac).rem_euclid(1.0);
            // Crisp ISO-style trapezoidal thread profile: root flat -> flank -> crest flat -> flank
            let wave = if phase < 0.12 {
                0.0
            } else if phase < 0.44 {
                (phase - 0.12) / 0.32
            } else if phase < 0.56 {
                1.0
            } else if phase < 0.88 {
                1.0 - (phase - 0.56) / 0.32
            } else {
                0.0
            };
            let r = r_minor + depth * wave * fade;
            let (s, c) = crate::det_math::sin_cos(a);
            ring.push(m.add_vert(Vec3::new(r * c, r * s, z)));
        }
        rings.push(ring);
    }

    for ir in 0..n_rings {
        for j in 0..segs {
            let nj = (j + 1) % segs;
            m.add_face(
                smallvec![rings[ir][j], rings[ir][nj], rings[ir + 1][nj], rings[ir + 1][j]],
                op_id,
                Some("thread"),
            );
        }
    }
    let bot_rev: smallvec::SmallVec<[usize; 4]> = rings[0].iter().rev().copied().collect();
    m.add_face(bot_rev, op_id, Some("bottom"));
    let top_f: smallvec::SmallVec<[usize; 4]> = rings.last().unwrap().iter().copied().collect();
    m.add_face(top_f, op_id, Some("top"));
    m.ensure_outward_winding();
    Ok(m)
}

/// Sweep an arbitrary closed 2D cross-section polygon along a 3D polyline using twist-free
/// parallel transport frames (ideal for I-beams, channels, gaskets, rails, handles).
pub fn make_sweep(
    profile_2d: &[(f64, f64)],
    path: &[Vec3],
    closed: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if profile_2d.len() < 3 {
        return Err("sweep requires a 2D profile with at least 3 points".into());
    }
    if profile_2d.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
        return Err("sweep profile contains non-finite coordinates".into());
    }
    validate_path_3d(path, closed, "sweep")?;
    // Ensure CCW profile in 2D
    let mut area2 = 0.0;
    let np = profile_2d.len();
    for i in 0..np {
        let (x0, y0) = profile_2d[i];
        let (x1, y1) = profile_2d[(i + 1) % np];
        area2 += x0 * y1 - x1 * y0;
    }
    let prof: Vec<(f64, f64)> = if area2 < 0.0 {
        profile_2d.iter().rev().copied().collect()
    } else {
        profile_2d.to_vec()
    };

    let n = path.len();
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let t = if closed {
            path[(i + 1) % n] - path[(i + n - 1) % n]
        } else if i == 0 {
            path[1] - path[0]
        } else if i == n - 1 {
            path[n - 1] - path[n - 2]
        } else {
            path[i + 1] - path[i - 1]
        };
        let tn = t.normalized();
        if tn.len_sq() < 1e-12 {
            return Err("sweep path contains duplicate adjacent points".into());
        }
        tangents.push(tn);
    }

    let mut normal = if tangents[0].z.abs() < 0.9 {
        tangents[0].cross(Vec3::Z).normalized()
    } else {
        tangents[0].cross(Vec3::X).normalized()
    };
    let mut binormal = tangents[0].cross(normal).normalized();

    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(n);
    for i in 0..n {
        if i > 0 {
            let t_prev = tangents[i - 1];
            let t_curr = tangents[i];
            let axis = t_prev.cross(t_curr);
            let sin_a = axis.len();
            if sin_a > 1e-9 {
                let ax = axis / sin_a;
                let cos_a = t_prev.dot(t_curr).clamp(-1.0, 1.0);
                let ang = crate::det_math::atan2(sin_a, cos_a);
                normal = rodrigues(normal, ax, ang).normalized();
                binormal = t_curr.cross(normal).normalized();
            }
        }
        let mut ring = Vec::with_capacity(np);
        for &(px, py) in &prof {
            let p = path[i] + normal * px + binormal * py;
            ring.push(m.add_vert(p));
        }
        rings.push(ring);
    }

    let seg_count = if closed { n } else { n - 1 };
    for i in 0..seg_count {
        let ni = (i + 1) % n;
        for j in 0..np {
            let nj = (j + 1) % np;
            m.add_face(
                smallvec![rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]],
                op_id,
                Some("sweep"),
            );
        }
    }
    if !closed {
        let start_cap: smallvec::SmallVec<[usize; 4]> = rings[0].iter().copied().collect();
        m.add_face(start_cap, op_id, Some("cap_start"));
        let end_cap: smallvec::SmallVec<[usize; 4]> = rings[n - 1].iter().rev().copied().collect();
        m.add_face(end_cap, op_id, Some("cap_end"));
    }
    m.ensure_outward_winding();
    Ok(m)
}

/// Watertight 3D extruded block-stroke typography centered in XY, resting on z in [0, depth].
/// Supports A-Z, 0-9, '-', '.', '_', ':' and spaces for embossed/debossed CAD labels.
pub fn make_text_3d(text: &str, height: f64, depth: f64, op_id: u32) -> Result<PolyMesh, String> {
    if text.trim().is_empty() {
        return Err("text3d requires non-empty text".into());
    }
    if text.chars().count() > 64 {
        return Err("text3d exceeds maximum of 64 characters".into());
    }
    if !height.is_finite() || !depth.is_finite() || height <= 1e-5 || depth <= 1e-5 {
        return Err("text3d height and depth must be positive".into());
    }
    let glyph = |ch: char| -> [u8; 7] {
        match ch.to_ascii_uppercase() {
            'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
            'C' => [0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111],
            'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
            'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
            'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
            'G' => [0b01111, 0b10000, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
            'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            'I' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b11111],
            'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
            'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
            'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
            'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
            'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
            'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
            'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
            'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
            'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
            'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
            'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
            'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
            'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
            'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
            'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
            'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
            'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
            '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
            '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
            '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
            '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
            '4' => [0b10010, 0b10010, 0b10010, 0b11111, 0b00010, 0b00010, 0b00010],
            '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
            '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
            '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
            '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
            '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
            '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
            '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
            '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
            ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
            _ => [0; 7],
        }
    };

    let chars: Vec<char> = text.chars().collect();
    let cell = height / 7.0;
    let pitch_x = cell * 6.0;
    let total_w = (chars.len() as f64) * pitch_x - cell;
    let x_off = -0.5 * total_w;
    let y_off = -0.5 * height;

    // Emit merged horizontal pixel runs as clean, disjoint watertight bars (with tiny 2% gap between rows
    // OR clean manifold voxel boundary mesh so zero non-manifold shared edges ever form!)
    let mut out = PolyMesh::new();
    let gap = cell * 0.04;
    for (ci, &ch) in chars.iter().enumerate() {
        let rows = glyph(ch);
        let gx = x_off + (ci as f64) * pitch_x;
        for (ry, &bits) in rows.iter().enumerate() {
            let mut col = 0usize;
            while col < 5 {
                if (bits >> (4 - col)) & 1 == 0 {
                    col += 1;
                    continue;
                }
                let start = col;
                while col < 5 && ((bits >> (4 - col)) & 1) != 0 {
                    col += 1;
                }
                let run_w = ((col - start) as f64) * cell - gap;
                let bar_h = cell - gap;
                let cx = gx + ((start as f64) + 0.5 * ((col - start) as f64)) * cell;
                let cy = y_off + ((6 - ry) as f64 + 0.5) * cell;
                let mut bar = make_box(run_w, bar_h, depth, op_id);
                bar.translate(Vec3::new(cx, cy, depth * 0.5));
                out.append_mesh(&bar);
            }
        }
    }
    if out.faces.is_empty() {
        return Err("text3d produced no visible glyphs".into());
    }
    out.tag_all_faces("text");
    Ok(out)
}

fn rodrigues(v: Vec3, axis: Vec3, angle: f64) -> Vec3 {
    let (s, c) = crate::det_math::sin_cos(angle);
    v * c + axis.cross(v) * s + axis * (axis.dot(v) * (1.0 - c))
}

/// Watertight closed 2-manifold involute spur gear centered at origin (`z in [-h/2, +h/2]`).
///
/// Standard metric involute geometry:
/// - Pitch radius `r_p = module * teeth / 2`, base radius `r_b = r_p * cos(alpha)`
/// - Addendum `a = module`, dedendum `d = 1.25 * module`, tip `r_a = r_p + a`, root `r_f = max(r_p - d, 0.05 * module)`
/// - Symmetric circumferential tooth thinning `backlash` along pitch circle (`backlash / r_p` radians)
/// - Handles both `r_f < r_b` (radial root flank + involute) and `r_f >= r_b` (pure involute from root)
/// - Optional central bore of diameter `bore` (`0` for solid hub, `g=0`; `bore > 0` for annular hub, `g=1`)
pub fn make_gear(
    teeth: usize,
    module: f64,
    height: f64,
    pressure_angle_deg: f64,
    bore: f64,
    backlash: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !(4..=512).contains(&teeth) {
        return Err(format!("gear requires teeth in 4..=512 (got {teeth})"));
    }
    if !module.is_finite() || module <= 1e-6 {
        return Err(format!("gear requires module > 0 (got {module})"));
    }
    if !height.is_finite() || height <= 1e-6 {
        return Err(format!("gear requires h > 0 (got {height})"));
    }
    if !pressure_angle_deg.is_finite() || !(5.0..=35.0).contains(&pressure_angle_deg) {
        return Err(format!(
            "gear requires pressure_angle in 5..=35 degrees (got {pressure_angle_deg})"
        ));
    }
    if !bore.is_finite() || bore < 0.0 {
        return Err(format!("gear requires bore >= 0 (got {bore})"));
    }
    if !backlash.is_finite() || backlash < 0.0 {
        return Err(format!("gear requires backlash >= 0 (got {backlash})"));
    }

    let z_f = teeth as f64;
    let alpha = pressure_angle_deg.to_radians();
    let r_p = 0.5 * module * z_f;
    let r_b = r_p * crate::det_math::cos(alpha);
    let r_a = r_p + module;
    let r_f = (r_p - 1.25 * module).max(0.05 * module);

    let inv_alpha = crate::det_math::tan(alpha) - alpha;
    let psi_p = PI / (2.0 * z_f) - backlash / (2.0 * r_p);
    if psi_p <= 1e-4 {
        return Err(format!(
            "gear backlash ({backlash}) exceeds tooth thickness ({:.4})",
            0.5 * PI * module
        ));
    }
    let psi_b = psi_p + inv_alpha;
    let has_radial_flank = r_b - r_f > 1e-5 * module;
    let r_start = if has_radial_flank { r_b } else { r_f };
    let phi_start = crate::det_math::acos((r_b / r_start).clamp(0.0, 1.0));
    let phi_a = crate::det_math::acos((r_b / r_a).clamp(0.0, 1.0));
    let psi_start = psi_b - (crate::det_math::tan(phi_start) - phi_start);
    let psi_tip = psi_b - (crate::det_math::tan(phi_a) - phi_a);
    if psi_tip <= 2e-3 {
        return Err(format!(
            "gear tooth tip self-intersects or vanishes (reduce backlash={backlash} or pressure_angle={pressure_angle_deg})"
        ));
    }
    let psi_root = if has_radial_flank { psi_b } else { psi_start };
    let pitch_ang = 2.0 * PI / z_f;
    let theta_gap = pitch_ang - 2.0 * psi_root;
    if theta_gap <= 2e-3 {
        return Err("gear adjacent teeth overlap at root circle".into());
    }

    let has_bore = bore > 0.0;
    let r_bore = 0.5 * bore;
    if has_bore {
        if bore <= 1e-6 * module {
            return Err(format!("gear bore ({bore}) is too small; use bore=0 or > {:.2e}", 1e-6 * module));
        }
        let min_rim = (0.1 * module).max(1e-4 * r_f);
        let max_r_bore = r_f * crate::det_math::cos(psi_root) - min_rim;
        if r_bore >= max_r_bore {
            return Err(format!(
                "gear bore ({bore}) exceeds safe root diameter ({:.4}, 2*r_f={:.4})",
                2.0 * max_r_bore.max(0.0),
                2.0 * r_f
            ));
        }
    }

    // Build symmetric radial levels (r, half_angle) for one tooth from root r_f to tip r_a
    const INV_SEGS: usize = 4;
    let mut levels: Vec<(f64, f64)> = Vec::with_capacity(INV_SEGS + 2);
    if has_radial_flank {
        levels.push((r_f, psi_b));
        for s in 0..=INV_SEGS {
            let phi = phi_start + (phi_a - phi_start) * (s as f64) / (INV_SEGS as f64);
            levels.push((
                r_b / crate::det_math::cos(phi),
                psi_b - (crate::det_math::tan(phi) - phi),
            ));
        }
    } else {
        for s in 0..=INV_SEGS {
            let phi = phi_start + (phi_a - phi_start) * (s as f64) / (INV_SEGS as f64);
            let r = if s == 0 {
                r_f
            } else {
                r_b / crate::det_math::cos(phi)
            };
            levels.push((r, psi_b - (crate::det_math::tan(phi) - phi)));
        }
    }
    let root_segs = if theta_gap <= 0.14 { 1 } else { 2 };
    let hz = 0.5 * height;

    let mut m = PolyMesh::new();
    let pts_per_tooth = 2 * levels.len() + 1 + (root_segs - 1);
    let total_outer = teeth * pts_per_tooth;
    let mut out_bot: Vec<usize> = Vec::with_capacity(total_outer);
    let mut out_top: Vec<usize> = Vec::with_capacity(total_outer);

    let push_pair = |m: &mut PolyMesh, r: f64, ang: f64, ob: &mut Vec<usize>, ot: &mut Vec<usize>| {
        let (s, c) = crate::det_math::sin_cos(ang);
        let x = r * c;
        let y = r * s;
        ob.push(m.add_vert(Vec3::new(x, y, -hz)));
        ot.push(m.add_vert(Vec3::new(x, y, hz)));
    };

    for ti in 0..teeth {
        let th = pitch_ang * (ti as f64);
        for &(r, psi) in &levels {
            push_pair(&mut m, r, th - psi, &mut out_bot, &mut out_top);
        }
        push_pair(&mut m, r_a, th, &mut out_bot, &mut out_top);
        for &(r, psi) in levels.iter().rev() {
            push_pair(&mut m, r, th + psi, &mut out_bot, &mut out_top);
        }
        let a0 = th + psi_root;
        for rs in 1..root_segs {
            let ang = a0 + theta_gap * (rs as f64) / (root_segs as f64);
            push_pair(&mut m, r_f, ang, &mut out_bot, &mut out_top);
        }
    }

    // 1. Outer perimeter side walls
    let n_out = out_bot.len();
    for i in 0..n_out {
        let ni = (i + 1) % n_out;
        m.add_face(
            smallvec![out_bot[i], out_bot[ni], out_top[ni], out_top[i]],
            op_id,
            Some("side"),
        );
    }

    // 2. Full balanced top (+Z) and bottom (-Z) cap triangulation over outer tooth contour + optional bore
    let out_2d: Vec<(f64, f64)> = out_top
        .iter()
        .map(|&vi| (m.verts[vi].x, m.verts[vi].y))
        .collect();
    if has_bore {
        // Use a balanced uniform bore segment count instead of inflating bore quads to n_out.
        let bore_segs = 24usize.min(total_outer.max(12));
        let mut bore_bot = Vec::with_capacity(bore_segs);
        let mut bore_top = Vec::with_capacity(bore_segs);
        let mut bore_2d: Vec<(f64, f64)> = Vec::with_capacity(bore_segs);
        for bi in 0..bore_segs {
            // Clockwise orientation for inner hole loop
            let ang = -2.0 * std::f64::consts::PI * (bi as f64) / (bore_segs as f64);
            let (s, c) = crate::det_math::sin_cos(ang);
            let x = r_bore * c;
            let y = r_bore * s;
            bore_bot.push(m.add_vert(Vec3::new(x, y, -hz)));
            bore_top.push(m.add_vert(Vec3::new(x, y, hz)));
            bore_2d.push((x, y));
        }
        for i in 0..bore_segs {
            let ni = (i + 1) % bore_segs;
            m.add_face(
                smallvec![bore_bot[i], bore_bot[ni], bore_top[ni], bore_top[i]],
                op_id,
                Some("bore"),
            );
        }
        let top_tris = crate::curves::triangulate_planar_loops_with_holes(
            &out_2d,
            &out_top,
            std::slice::from_ref(&bore_2d),
            std::slice::from_ref(&bore_top),
        );
        let bot_tris = crate::curves::triangulate_planar_loops_with_holes(
            &out_2d,
            &out_bot,
            std::slice::from_ref(&bore_2d),
            std::slice::from_ref(&bore_bot),
        );
        for [a, b, c] in top_tris {
            m.add_face(smallvec![a, b, c], op_id, Some("top"));
        }
        for [a, b, c] in bot_tris {
            m.add_face(smallvec![a, c, b], op_id, Some("bottom"));
        }
    } else {
        let top_tris = crate::curves::triangulate_planar_loops_with_holes(&out_2d, &out_top, &[], &[]);
        let bot_tris = crate::curves::triangulate_planar_loops_with_holes(&out_2d, &out_bot, &[], &[]);
        for [a, b, c] in top_tris {
            m.add_face(smallvec![a, b, c], op_id, Some("top"));
        }
        for [a, b, c] in bot_tris {
            m.add_face(smallvec![a, c, b], op_id, Some("bottom"));
        }
    }

    m.ensure_outward_winding();
    Ok(m)
}

pub use crate::curves::{
    clean_contour_2d, fillet_contour_2d, make_bevel_extrude_2d, make_extrude_2d_on_plane,
    make_loft3d, make_loft3d_ex, make_strand, make_strand_with_band, on_hull_normal,
    on_hull_point, BevelExtrudeMode, BevelExtrudeParams, HullParams, Loft3dSectionInput,
    SketchPlane, StrandParams,
};

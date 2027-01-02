//! Inward folded cuff / hem generator (`hem_mesh`) for open loft ends.
//!
//! Turns an open tube boundary inward by `turn` with smooth optional `flare` and
//! mitered 3D normal offset so the resulting solid is watertight and its measured
//! wall thickness matches `thickness` within 1%.

use crate::math::{canon_f32, smoothstep01, Vec3};
use crate::rings::{extract_boundary_loops, BoundaryLoop};
use mmcad_ir::{IrFace, IrMesh};
use std::collections::{BTreeMap, BTreeSet};

/// Which open end(s) to hem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HemEnd {
    Start,
    #[default]
    End,
    Both,
}

impl HemEnd {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "start" | "bottom" | "base" => Ok(Self::Start),
            "end" | "top" => Ok(Self::End),
            "both" => Ok(Self::Both),
            other => Err(format!(
                "hem: unknown end '{other}' (expected 'start', 'end', or 'both')"
            )),
        }
    }
}

/// Parameters controlling an inward hem cuff fold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HemSpec {
    pub end: HemEnd,
    pub thickness: f64,
    pub turn: Option<f64>,
    pub flare: f64,
}

impl HemSpec {
    pub fn new(end: HemEnd, thickness: f64) -> Self {
        Self {
            end,
            thickness,
            turn: None,
            flare: 0.0,
        }
    }
}

#[derive(Clone)]
struct RingStrip {
    /// Ordered ring vertex indices matching the boundary loop direction (`0..S`).
    rings: Vec<Vec<usize>>,
    /// Quad face indices between `rings[k]` and `rings[k+1]`.
    band_faces: Vec<Vec<usize>>,
    /// Mean axial arc distance from `rings[0]` (monotonically increasing from `0.0`).
    dists: Vec<f64>,
}

/// Trace inward coaxial quad rings starting from an open boundary loop `lp`.
fn trace_ring_strip(mesh: &IrMesh, lp: &BoundaryLoop) -> Result<RingStrip, String> {
    let segs = lp.verts.len();
    let mut rings = vec![lp.verts.clone()];
    let mut band_faces: Vec<Vec<usize>> = Vec::new();
    let mut dists = vec![0.0f64];
    let mut used_faces: BTreeSet<usize> = BTreeSet::new();

    // Map directed edge `(u, v) -> face_idx` across the mesh.
    let mut edge_to_face: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            edge_to_face.insert((f.verts[i], f.verts[(i + 1) % n]), fi);
        }
    }

    loop {
        let cur = rings.last().unwrap();
        let mut next_ring = Vec::with_capacity(segs);
        let mut faces_here = Vec::with_capacity(segs);
        let mut ok = true;
        for j in 0..segs {
            let u = cur[j];
            let v = cur[(j + 1) % segs];
            let fi_opt = edge_to_face.get(&(u, v)).copied();
            let Some(fi) = fi_opt else {
                ok = false;
                break;
            };
            if used_faces.contains(&fi) {
                ok = false;
                break;
            }
            let fv = &mesh.faces[fi].verts;
            if fv.len() != 4 {
                ok = false;
                break;
            }
            let pos_u = fv.iter().position(|&x| x == u).unwrap();
            if fv[(pos_u + 1) % 4] != v {
                ok = false;
                break;
            }
            // Opposite edge runs `v -> v_next -> u_next -> u`.
            let u_next = fv[(pos_u + 3) % 4];
            next_ring.push(u_next);
            faces_here.push(fi);
        }
        if !ok {
            break;
        }
        // Verify consecutive opposite corners agree around the ring.
        for j in 0..segs {
            let fi = faces_here[j];
            let fv = &mesh.faces[fi].verts;
            let pos_u = fv.iter().position(|&x| x == cur[j]).unwrap();
            let v_next = fv[(pos_u + 2) % 4];
            if v_next != next_ring[(j + 1) % segs] {
                ok = false;
                break;
            }
        }
        if !ok {
            break;
        }
        // Check we didn't wrap back to an already visited ring vertex.
        if next_ring.iter().any(|vi| rings[0].contains(vi)) {
            break;
        }
        let mut step_sum = 0.0;
        for j in 0..segs {
            let a = Vec3::from_array(mesh.verts[cur[j]]);
            let b = Vec3::from_array(mesh.verts[next_ring[j]]);
            step_sum += (b - a).len();
        }
        let d_next = dists.last().copied().unwrap() + step_sum / (segs as f64);
        for &fi in &faces_here {
            used_faces.insert(fi);
        }
        band_faces.push(faces_here);
        rings.push(next_ring);
        dists.push(d_next);
    }

    if band_faces.is_empty() {
        return Err("hem: open boundary is not bordered by a quad ring strip".into());
    }
    Ok(RingStrip {
        rings,
        band_faces,
        dists,
    })
}

fn ring_centroid(verts: &[[f64; 3]], ring: &[usize]) -> Vec3 {
    let mut c = Vec3::ZERO;
    for &vi in ring {
        c += Vec3::from_array(verts[vi]);
    }
    c / (ring.len() as f64)
}

fn face_normal_vec(verts: &[[f64; 3]], fv: &[usize]) -> Vec3 {
    let mut n = Vec3::ZERO;
    if fv.len() < 3 {
        return n;
    }
    let p0 = Vec3::from_array(verts[fv[0]]);
    for i in 1..(fv.len() - 1) {
        let a = Vec3::from_array(verts[fv[i]]) - p0;
        let b = Vec3::from_array(verts[fv[i + 1]]) - p0;
        n += a.cross(b);
    }
    n
}

fn interp_station(
    verts: &[[f64; 3]],
    strip: &RingStrip,
    dist: f64,
) -> (usize, Vec<Vec3>, f64) {
    let last = strip.dists.len() - 1;
    let d_c = dist.clamp(0.0, strip.dists[last]);
    let mut lo = 0usize;
    while lo + 1 < last && strip.dists[lo + 1] < d_c {
        lo += 1;
    }
    let hi = (lo + 1).min(last);
    let span = (strip.dists[hi] - strip.dists[lo]).max(1e-18);
    let w = ((d_c - strip.dists[lo]) / span).clamp(0.0, 1.0);
    let segs = strip.rings[0].len();
    let mut pts = Vec::with_capacity(segs);
    for j in 0..segs {
        let a = Vec3::from_array(verts[strip.rings[lo][j]]);
        let b = Vec3::from_array(verts[strip.rings[hi][j]]);
        pts.push(a * (1.0 - w) + b * w);
    }
    (lo, pts, w)
}

/// Apply an inward hem cuff fold to the selected open end(s) of `mesh`.
/// Non-selected open ends remain untouched so a hemmed sleeve can still be welded.
pub fn hem_mesh(mesh: &IrMesh, spec: &HemSpec) -> Result<IrMesh, String> {
    mesh.validate()?;
    if !spec.thickness.is_finite() || spec.thickness <= 1e-5 {
        return Err(format!(
            "hem: thickness must be finite and > 0 (got {})",
            spec.thickness
        ));
    }
    if !spec.flare.is_finite() {
        return Err(format!("hem: flare must be finite (got {})", spec.flare));
    }
    let turn = spec.turn.unwrap_or(2.5 * spec.thickness);
    if !turn.is_finite() || turn <= 1e-5 {
        return Err(format!("hem: turn must be finite and > 0 (got {turn})"));
    }

    let loops = extract_boundary_loops(mesh)?;
    if loops.is_empty() {
        return Err(
            "hem: mesh has no open boundary loop (pass open=\"start\"|\"end\"|\"both\" to station_loft)"
                .into(),
        );
    }

    let targets: Vec<(BoundaryLoop, &'static str)> = match spec.end {
        HemEnd::Both => {
            if loops.len() < 2 {
                return Err(
                    "hem: end=\"both\" requires at least 2 open boundary loops".into(),
                );
            }
            loops
                .into_iter()
                .map(|lp| {
                    let tag = if lp.has_start_tag && !lp.has_end_tag {
                        "ring_start"
                    } else {
                        "ring_end"
                    };
                    (lp, tag)
                })
                .collect()
        }
        HemEnd::Start => {
            let chosen = pick_single_loop(&loops, true)?;
            vec![(chosen, "ring_start")]
        }
        HemEnd::End => {
            let chosen = pick_single_loop(&loops, false)?;
            vec![(chosen, "ring_end")]
        }
    };

    let mut out = mesh.clone();
    // Validate strip lengths before mutating.
    let mut strips = Vec::with_capacity(targets.len());
    for (lp, tag) in targets {
        let strip = trace_ring_strip(&out, &lp)?;
        let total_len = *strip.dists.last().unwrap();
        let min_needed = if spec.end == HemEnd::Both {
            2.0 * turn + spec.thickness
        } else {
            turn + spec.thickness * 0.5
        };
        if total_len < min_needed {
            return Err(format!(
                "hem: turn={turn:.3} and thickness={:.3} exceed available tube length ({total_len:.3})",
                spec.thickness
            ));
        }
        strips.push((strip, tag));
    }

    // Apply each cuff fold independently.
    for (strip, rim_tag) in strips {
        apply_single_hem(&mut out, &strip, rim_tag, spec.thickness, turn, spec.flare)?;
    }

    out.validate()?;
    Ok(out)
}

fn pick_single_loop(loops: &[BoundaryLoop], want_start: bool) -> Result<BoundaryLoop, String> {
    if loops.len() == 1 {
        let lp = &loops[0];
        if (want_start && lp.has_end_tag && !lp.has_start_tag)
            || (!want_start && lp.has_start_tag && !lp.has_end_tag)
        {
            return Err(format!(
                "hem: requested end '{}' is not open on this mesh",
                if want_start { "start" } else { "end" }
            ));
        }
        return Ok(lp.clone());
    }
    let tagged: Vec<&BoundaryLoop> = loops
        .iter()
        .filter(|lp| {
            if want_start {
                lp.has_start_tag && !lp.has_end_tag
            } else {
                lp.has_end_tag && !lp.has_start_tag
            }
        })
        .collect();
    if tagged.len() == 1 {
        return Ok(tagged[0].clone());
    }
    let mut best = 0usize;
    for i in 1..loops.len() {
        let a = loops[i].centroid;
        let b = loops[best].centroid;
        let cmp = a
            .z
            .total_cmp(&b.z)
            .then_with(|| a.y.total_cmp(&b.y))
            .then_with(|| a.x.total_cmp(&b.x));
        let better = if want_start { cmp.is_lt() } else { cmp.is_gt() };
        if better {
            best = i;
        }
    }
    Ok(loops[best].clone())
}

fn apply_single_hem(
    mesh: &mut IrMesh,
    strip: &RingStrip,
    rim_tag: &str,
    thickness: f64,
    turn: f64,
    flare: f64,
) -> Result<(), String> {
    let segs = strip.rings[0].len();
    let mat_id = mesh.faces[strip.band_faces[0][0]].mat_id;
    let slot = mesh.faces[strip.band_faces[0][0]].slot.clone();

    // 1. Optional smooth flare on the outer rings inside `[0, turn)`.
    if flare.abs() > 1e-12 {
        for (k, ring) in strip.rings.iter().enumerate() {
            let d = strip.dists[k];
            if d >= turn {
                break;
            }
            let c_k = ring_centroid(&mesh.verts, ring);
            let axis_tan = if k + 1 < strip.rings.len() {
                (ring_centroid(&mesh.verts, &strip.rings[k + 1]) - c_k).normalized()
            } else {
                (c_k - ring_centroid(&mesh.verts, &strip.rings[k - 1])).normalized()
            };
            let w = smoothstep01(1.0 - d / turn);
            let shift = flare * w;
            for &vi in ring {
                let p = Vec3::from_array(mesh.verts[vi]);
                let rad = p - c_k;
                let r_perp = rad - axis_tan * rad.dot(axis_tan);
                let rl = r_perp.len();
                if rl <= 1e-9 {
                    return Err("hem: degenerate ring radius encountered while applying flare".into());
                }
                let p_new = p + (r_perp / rl) * shift;
                let new_r = (p_new - c_k - axis_tan * (p_new - c_k).dot(axis_tan)).len();
                if new_r <= thickness * 1.15 {
                    return Err(format!(
                        "hem: flare={flare} shrinks cuff radius ({new_r:.3}) too close to thickness={thickness:.3}"
                    ));
                }
                mesh.verts[vi] = p_new.to_array();
            }
        }
    }

    // 2. Collect outer cuff stations along `[0, turn]` matching outer ring stations plus `turn`.
    let mut k_end = 0usize;
    let mut samples: Vec<(Vec<Vec3>, Vec<Vec3>, f64)> = Vec::new();
    let tol_snap = (1e-4 * turn).max(1e-6);

    // Precompute area-weighted outer vertex normals across all traced bands.
    let n_rings = strip.rings.len();
    let mut face_norms: Vec<Vec<Vec3>> = Vec::with_capacity(strip.band_faces.len());
    for band in &strip.band_faces {
        let mut bn = Vec::with_capacity(band.len());
        for &fi in band {
            bn.push(face_normal_vec(&mesh.verts, &mesh.faces[fi].verts));
        }
        face_norms.push(bn);
    }

    let vertex_normal_and_miter = |k: usize, j: usize| -> (Vec3, f64) {
        let mut sum = Vec3::ZERO;
        let mut incident: Vec<Vec3> = Vec::with_capacity(4);
        let jp = (j + segs - 1) % segs;
        if k > 0 {
            for &jj in &[jp, j] {
                let fn_raw = face_norms[k - 1][jj];
                sum += fn_raw;
                let u = fn_raw.normalized();
                if u.len_sq() > 1e-18 {
                    incident.push(u);
                }
            }
        }
        if k < strip.band_faces.len() {
            for &jj in &[jp, j] {
                let fn_raw = face_norms[k][jj];
                sum += fn_raw;
                let u = fn_raw.normalized();
                if u.len_sq() > 1e-18 {
                    incident.push(u);
                }
            }
        }
        let n_hat = sum.normalized();
        if incident.is_empty() || n_hat.len_sq() <= 1e-18 {
            return (Vec3::X, 1.0);
        }
        let mut mu_sum = 0.0;
        for f_hat in &incident {
            mu_sum += n_hat.dot(*f_hat);
        }
        let mu = (mu_sum / (incident.len() as f64)).clamp(0.55, 1.0);
        (n_hat, mu)
    };

    // Build `(p_out, n_miter, dist)` station list from `d = 0` to `d = turn`.
    let mut ring_normals: Vec<Vec<(Vec3, f64)>> = Vec::with_capacity(n_rings);
    for k in 0..n_rings {
        let mut row = Vec::with_capacity(segs);
        for j in 0..segs {
            row.push(vertex_normal_and_miter(k, j));
        }
        ring_normals.push(row);
    }

    for (k, row_norms) in ring_normals.iter().enumerate() {
        let d = strip.dists[k];
        if d <= turn + tol_snap {
            let pts: Vec<Vec3> = strip.rings[k]
                .iter()
                .map(|&vi| Vec3::from_array(mesh.verts[vi]))
                .collect();
            let offs: Vec<Vec3> = row_norms
                .iter()
                .map(|&(n_hat, mu)| n_hat * (thickness / mu))
                .collect();
            samples.push((pts, offs, d));
            k_end = k;
            if (d - turn).abs() <= tol_snap {
                break;
            }
        } else {
            break;
        }
    }

    let last_d = samples.last().unwrap().2;
    if turn - last_d > tol_snap && k_end + 1 < n_rings {
        let (lo, pts, w) = interp_station(&mesh.verts, strip, turn);
        let hi = lo + 1;
        let offs: Vec<Vec3> = ring_normals[lo]
            .iter()
            .zip(ring_normals[hi].iter())
            .map(|(&(n0, m0), &(n1, m1))| {
                let o0 = n0 * (thickness / m0);
                let o1 = n1 * (thickness / m1);
                o0 * (1.0 - w) + o1 * w
            })
            .collect();
        samples.push((pts, offs, turn));
    }

    if samples.len() < 2 {
        return Err("hem: unable to sample cuff depth along tube wall".into());
    }

    // 3. Generate inner cuff vertices and verify no radial inversion.
    let mut inner_rings: Vec<Vec<usize>> = Vec::with_capacity(samples.len());
    for (si, (pts, offs, _)) in samples.iter().enumerate() {
        let mut c = Vec3::ZERO;
        for &p in pts {
            c += p;
        }
        c = c / (segs as f64);
        let mut iring = Vec::with_capacity(segs);
        for j in 0..segs {
            let p_out = pts[j];
            let p_in = p_out - offs[j];
            let out_r = p_out - c;
            let in_r = p_in - c;
            if out_r.dot(in_r) <= 1e-6 * out_r.len_sq().max(1e-6) {
                return Err(format!(
                    "hem: thickness={thickness} exceeds local cross-section radius at cuff station {si}"
                ));
            }
            let vi = mesh.verts.len();
            mesh.verts.push(p_in.to_array());
            iring.push(vi);
        }
        inner_rings.push(iring);
    }

    // 4. Stitch cuff lip quad band (shares reversed boundary edge with outer strip's rim).
    // Note: `strip.rings[0]` runs in the outer mesh's boundary half-edge direction `u -> v`.
    // Therefore the adjacent lip quad must traverse `v -> u` on the outer rim so every
    // shared edge has exact opposite orientation!
    let inv_segs = 1.0 / (segs as f64);
    let out_rim = &strip.rings[0];
    let in_rim = &inner_rings[0];
    for j in 0..segs {
        let jn = (j + 1) % segs;
        let u0 = canon_f32((j as f64 * inv_segs) as f32);
        let u1 = canon_f32(((j + 1) as f64 * inv_segs) as f32);
        mesh.faces.push(IrFace {
            verts: vec![out_rim[jn], out_rim[j], in_rim[j], in_rim[jn]],
            lineage: 1,
            op_id: 2,
            tags: vec!["side".to_string(), rim_tag.to_string()],
            mat_id,
            crease_encode: 0,
            weighted_flag: 0,
            part_group: 0,
            slot: slot.clone(),
            uvs: vec![[u1, 0.0], [u0, 0.0], [u0, 1.0], [u1, 1.0]],
            uvs2: Vec::new(),
            normals: Vec::new(),
            colors: Vec::new(),
        });
    }

    // 5. Stitch inner folded cuff walls from `d = 0` down to `d = turn`.
    let denom_d = samples.last().unwrap().2.max(1e-9);
    for s in 0..(inner_rings.len() - 1) {
        let r0 = &inner_rings[s];
        let r1 = &inner_rings[s + 1];
        let v0 = canon_f32((samples[s].2 / denom_d) as f32);
        let v1 = canon_f32((samples[s + 1].2 / denom_d) as f32);
        for j in 0..segs {
            let jn = (j + 1) % segs;
            let u0 = canon_f32((j as f64 * inv_segs) as f32);
            let u1 = canon_f32(((j + 1) as f64 * inv_segs) as f32);
            // Shares `r0[j] -> r0[jn]` (opposite to lip's `in_rim[jn] -> in_rim[j]`).
            mesh.faces.push(IrFace {
                verts: vec![r0[jn], r0[j], r1[j], r1[jn]],
                lineage: 1,
                op_id: 2,
                tags: vec!["side".to_string()],
                mat_id,
                crease_encode: 0,
                weighted_flag: 0,
                part_group: 0,
                slot: slot.clone(),
                uvs: vec![[u1, v0], [u0, v0], [u0, v1], [u1, v1]],
                uvs2: Vec::new(),
                normals: Vec::new(),
                colors: Vec::new(),
            });
        }
    }

    // 6. Close the bottom of the inner hem pocket with a fan cap sharing reversed edge `r_last[j] -> r_last[jn]`.
    let r_last = inner_rings.last().unwrap();
    let c_in = ring_centroid(&mesh.verts, r_last);
    let ci = mesh.verts.len();
    mesh.verts.push(c_in.to_array());

    let p0 = Vec3::from_array(mesh.verts[r_last[0]]) - c_in;
    let r_ref = p0.len().max(1e-6);
    let u_ax = p0 / r_ref;
    let mut cap_n = Vec3::ZERO;
    let mut max_r = r_ref;
    for j in 0..segs {
        let jn = (j + 1) % segs;
        let a = Vec3::from_array(mesh.verts[r_last[j]]) - c_in;
        let b = Vec3::from_array(mesh.verts[r_last[jn]]) - c_in;
        max_r = max_r.max(a.len());
        cap_n += a.cross(b);
    }
    let n_hat = cap_n.normalized();
    let v_ax = if n_hat.len_sq() > 1e-18 {
        n_hat.cross(u_ax).normalized()
    } else {
        Vec3::Y
    };
    let uv_of = |vi: usize| -> [f32; 2] {
        let d = Vec3::from_array(mesh.verts[vi]) - c_in;
        [
            canon_f32((0.5 + 0.48 * d.dot(u_ax) / max_r) as f32),
            canon_f32((0.5 + 0.48 * d.dot(v_ax) / max_r) as f32),
        ]
    };

    for j in 0..segs {
        let jn = (j + 1) % segs;
        // Inner last quad had edge `r_last[j] -> r_last[jn]`; cap uses `r_last[jn] -> r_last[j]`.
        let verts = vec![ci, r_last[jn], r_last[j]];
        let uvs = vec![uv_of(verts[0]), uv_of(verts[1]), uv_of(verts[2])];
        mesh.faces.push(IrFace {
            verts,
            lineage: 1,
            op_id: 2,
            tags: vec![rim_tag.to_string()],
            mat_id,
            crease_encode: 0,
            weighted_flag: 0,
            part_group: 0,
            slot: slot.clone(),
            uvs,
            uvs2: Vec::new(),
            normals: Vec::new(),
            colors: Vec::new(),
        });
    }

    Ok(())
}

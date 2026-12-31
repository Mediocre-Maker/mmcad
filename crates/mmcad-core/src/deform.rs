//! Tier 1 Pure-Rust Modifiers:
//! - True normal-offset `solidify_mesh` (angle-weighted vertex pseudonormals + miter clamping)
//! - Non-linear deformers: `deform_simple` (bend, twist, taper), `deform_curve`, `deform_lattice`
//!   with automatic edge pre-subdivision so coarse primitives deform smoothly!

use crate::curves::{
    extract_face_set_boundary_loops, point_in_poly_2d, poly_area_2d,
    triangulate_planar_loops_with_holes, validate_outer_and_holes_2d,
};
use crate::invariants::dsu_union;
use crate::math::Vec3;
use crate::mesh::{edge_key, PolyMesh};
use smallvec::{smallvec, SmallVec};

/// Subdivide edges longer than `max_edge_len` via midpoint triangle splitting (preserving watertightness).
pub fn subdivide_for_deform(mesh: &PolyMesh, axis: char, steps: usize, op_id: u32) -> PolyMesh {
    let steps = steps.clamp(1, 24);
    let bb = mesh.aabb();
    let sz = bb.size();
    let axis_len = match axis {
        'x' | 'X' => sz.x,
        'y' | 'Y' => sz.y,
        _ => sz.z,
    };
    let target_len = (axis_len / (steps as f64)).max(1e-4);

    let src_attrs = &mesh.custom_attrs;
    let mut cur_attrs = crate::mesh::empty_custom_attrs_like(src_attrs, 0);
    // Triangulate first so midpoint splits never create T-junctions across shared edges
    let mut cur = PolyMesh::new();
    cur.verts = mesh.verts.clone();
    cur.materials = mesh.materials.clone();
    cur.smooth_angle_deg = mesh.smooth_angle_deg;
    cur.weighted_normals = mesh.weighted_normals;
    cur.copy_flags_from(mesh);
    cur.intents = mesh.intents.clone();
    cur.tip_frames = mesh.tip_frames.clone();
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
                let src = &src_attrs[name];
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

    // Up to 4 uniform midpoint-refinement passes until longest edge <= target_len (capped at 40k tris)
    for _pass in 0..4 {
        let mut max_e = 0.0f64;
        for f in &cur.faces {
            if f.verts.len() != 3 { continue; }
            for &(a, b) in &[(f.verts[0], f.verts[1]), (f.verts[1], f.verts[2]), (f.verts[2], f.verts[0])] {
                max_e = max_e.max((cur.verts[a] - cur.verts[b]).len());
            }
        }
        if max_e <= target_len * 1.15 || cur.faces.len() * 4 > 40_000 {
            break;
        }
        let mut next = PolyMesh::new();
        next.verts = cur.verts.clone();
        next.materials = cur.materials.clone();
        next.smooth_angle_deg = cur.smooth_angle_deg;
        next.weighted_normals = cur.weighted_normals;
        next.copy_flags_from(&cur);
        next.intents = cur.intents.clone();
        next.tip_frames = cur.tip_frames.clone();
        let mut next_attrs = crate::mesh::empty_custom_attrs_like(&cur.custom_attrs, 0);
        let mut mid_cache = crate::det_math::EdgeUsizeMap::new();
        let mut get_mid = |a: usize, b: usize, verts: &mut Vec<Vec3>| -> usize {
            let k = edge_key(a, b);
            if let Some(id) = mid_cache.get(k) {
                return id;
            }
            let p = (verts[a] + verts[b]) * 0.5;
            let id = verts.len();
            verts.push(p);
            mid_cache.insert(k, id);
            id
        };
        for (fi, f) in cur.faces.iter().enumerate() {
            if f.verts.len() != 3 { continue; }
            let (a, b, c) = (f.verts[0], f.verts[1], f.verts[2]);
            let ab = get_mid(a, b, &mut next.verts);
            let bc = get_mid(b, c, &mut next.verts);
            let ca = get_mid(c, a, &mut next.verts);
            let has_uvs = f.uvs.len() == 3;
            let has_uvs2 = f.uvs2.len() == 3;
            let has_nrms = f.normals.len() == 3;
            let has_cols = f.colors.len() == 3;
            let mid_uv = |u0: [f32; 2], u1: [f32; 2]| -> [f32; 2] {
                [
                    crate::det_math::canon_f32((u0[0] + u1[0]) * 0.5),
                    crate::det_math::canon_f32((u0[1] + u1[1]) * 0.5),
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
                    crate::det_math::canon_f32(nu.x as f32),
                    crate::det_math::canon_f32(nu.y as f32),
                    crate::det_math::canon_f32(nu.z as f32),
                ]
            };
            let mid_col = |c0: [f32; 4], c1: [f32; 4]| -> [f32; 4] {
                crate::mesh::lerp_attr4(crate::mesh::CustomAttrKind::Vec4, c0, c1, 0.5)
            };
            let sub_uvs = if has_uvs {
                let uab = mid_uv(f.uvs[0], f.uvs[1]);
                let ubc = mid_uv(f.uvs[1], f.uvs[2]);
                let uca = mid_uv(f.uvs[2], f.uvs[0]);
                Some([
                    [f.uvs[0], uab, uca],
                    [uab, f.uvs[1], ubc],
                    [uca, ubc, f.uvs[2]],
                    [uab, ubc, uca],
                ])
            } else {
                None
            };
            let sub_uvs2 = if has_uvs2 {
                let uab = mid_uv(f.uvs2[0], f.uvs2[1]);
                let ubc = mid_uv(f.uvs2[1], f.uvs2[2]);
                let uca = mid_uv(f.uvs2[2], f.uvs2[0]);
                Some([
                    [f.uvs2[0], uab, uca],
                    [uab, f.uvs2[1], ubc],
                    [uca, ubc, f.uvs2[2]],
                    [uab, ubc, uca],
                ])
            } else {
                None
            };
            let sub_nrms = if has_nrms {
                let nab = mid_nrm(f.normals[0], f.normals[1]);
                let nbc = mid_nrm(f.normals[1], f.normals[2]);
                let nca = mid_nrm(f.normals[2], f.normals[0]);
                Some([
                    [f.normals[0], nab, nca],
                    [nab, f.normals[1], nbc],
                    [nca, nbc, f.normals[2]],
                    [nab, nbc, nca],
                ])
            } else {
                None
            };
            let sub_cols = if has_cols {
                let cab = mid_col(f.colors[0], f.colors[1]);
                let cbc = mid_col(f.colors[1], f.colors[2]);
                let cca = mid_col(f.colors[2], f.colors[0]);
                Some([
                    [f.colors[0], cab, cca],
                    [cab, f.colors[1], cbc],
                    [cca, cbc, f.colors[2]],
                    [cab, cbc, cca],
                ])
            } else {
                None
            };
            for (ti, t) in [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]].into_iter().enumerate() {
                let nf = next.add_face(SmallVec::from_slice(&t), op_id, None);
                next.faces[nf].mat_id = f.mat_id;
                next.faces[nf].crease_encode = f.crease_encode;
                next.faces[nf].slot = f.slot.clone();
                next.faces[nf].tags = f.tags.clone();
                if let Some(ref su) = sub_uvs {
                    next.faces[nf].uvs = su[ti].to_vec();
                }
                if let Some(ref su2) = sub_uvs2 {
                    next.faces[nf].uvs2 = su2[ti].to_vec();
                }
                if let Some(ref sn) = sub_nrms {
                    next.faces[nf].normals = sn[ti].to_vec();
                }
                if let Some(ref sc) = sub_cols {
                    next.faces[nf].colors = sc[ti].to_vec();
                }
            }
            for (name, dst) in &mut next_attrs {
                let src = &cur.custom_attrs[name];
                if fi < src.corners.len() && src.corners[fi].len() == 3 {
                    let s = &src.corners[fi];
                    let sab = crate::mesh::lerp_attr4(src.kind, s[0], s[1], 0.5);
                    let sbc = crate::mesh::lerp_attr4(src.kind, s[1], s[2], 0.5);
                    let sca = crate::mesh::lerp_attr4(src.kind, s[2], s[0], 0.5);
                    dst.corners.push(vec![s[0], sab, sca]);
                    dst.corners.push(vec![sab, s[1], sbc]);
                    dst.corners.push(vec![sca, sbc, s[2]]);
                    dst.corners.push(vec![sab, sbc, sca]);
                } else {
                    let dv = if src.kind == crate::mesh::CustomAttrKind::Normal3 {
                        [0.0, 0.0, 1.0, 0.0]
                    } else {
                        [0.0, 0.0, 0.0, 0.0]
                    };
                    for _ in 0..4 {
                        dst.corners.push(vec![dv; 3]);
                    }
                }
            }
        }
        next.custom_attrs = next_attrs;
        cur = next;
    }
    cur
}

/// Solve 3x3 symmetric eigenproblem via Jacobi rotations and return the unique-plane
/// vertex offset direction `x` minimizing `sum (u_i · x - 1)^2` (with singular cutoff `0.05`).
fn solve_vertex_offset_dir(raw_normals: &[Vec3], avg_norm: Vec3) -> Vec3 {
    // Cluster nearly parallel incident face normals so triangulated planar patches count as 1 plane.
    let mut planes: SmallVec<[Vec3; 6]> = SmallVec::new();
    let mut counts: SmallVec<[usize; 6]> = SmallVec::new();
    for &n in raw_normals {
        if let Some(idx) = planes.iter().position(|p| p.dot(n) > 1.0 - 1e-4) {
            planes[idx] = (planes[idx] * (counts[idx] as f64) + n).normalized();
            counts[idx] += 1;
        } else {
            planes.push(n);
            counts.push(1);
        }
    }

    let m = planes.len();
    if m == 0 {
        return Vec3::ZERO;
    }
    if m == 1 {
        return planes[0];
    }
    if m == 2 {
        let d = 1.0 + planes[0].dot(planes[1]);
        if d > 0.15 {
            let x = (planes[0] + planes[1]) / d;
            let xl = x.len();
            return if xl > 2.5 { x * (2.5 / xl) } else { x };
        }
    }

    // Build A = (1/m) sum u_i u_i^T and b = (1/m) sum u_i
    let inv_m = 1.0 / (m as f64);
    let mut a = [[0.0f64; 3]; 3];
    let mut b = Vec3::ZERO;
    for &u in &planes {
        b += u;
        let arr = u.to_array();
        for r in 0..3 {
            for c in 0..3 {
                a[r][c] += arr[r] * arr[c] * inv_m;
            }
        }
    }
    b = b * inv_m;

    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..8 {
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() <= 1e-15 {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let app = a[p][p] - t * apq;
            let aqq = a[q][q] + t * apq;
            a[p][p] = app;
            a[q][q] = aqq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];
            for row in 0..3 {
                let vp = v[row][p];
                let vq = v[row][q];
                v[row][p] = c * vp - s * vq;
                v[row][q] = s * vp + c * vq;
            }
        }
    }

    let mut x = Vec3::ZERO;
    for k in 0..3 {
        if a[k][k] >= 0.05 {
            let ek = Vec3::new(v[0][k], v[1][k], v[2][k]);
            x += ek * (b.dot(ek) / a[k][k]);
        }
    }
    if x.len_sq() >= 0.25 {
        let xl = x.len();
        return if xl > 2.5 { x * (2.5 / xl) } else { x };
    }

    let mut min_dot = 1.0f64;
    for &u in &planes {
        let d = avg_norm.dot(u);
        if d > 0.1 {
            min_dot = min_dot.min(d);
        }
    }
    let miter = (1.0 / min_dot.max(0.4)).clamp(1.0, 2.5);
    avg_norm * miter
}

/// Re-triangulate one side (`outer` or `cavity`) of a planar solidify patch with holes/notches.
fn retriangulate_solidify_patch(
    mesh: &PolyMesh,
    patch_k: &[usize],
    keep_faces: &[usize],
    vert_map: &[Option<usize>],
    is_inner: bool,
    pn: Vec3,
    out: &PolyMesh,
) -> Option<Vec<[usize; 3]>> {
    let patch_mesh_faces: Vec<usize> = patch_k.iter().map(|&ki| keep_faces[ki]).collect();
    let loops_orig = extract_face_set_boundary_loops(mesh, &patch_mesh_faces)?;
    let ref_ax = if pn.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let u_ax = ref_ax.cross(pn).normalized();
    let v_ax = pn.cross(u_ax).normalized();
    let origin = out.verts[vert_map[loops_orig[0][0]]?];

    let mut outers: Vec<(Vec<(f64, f64)>, Vec<usize>)> = Vec::new();
    let mut holes: Vec<(Vec<(f64, f64)>, Vec<usize>)> = Vec::new();
    for lp in loops_orig {
        let mut p2 = Vec::with_capacity(lp.len());
        let mut ids = Vec::with_capacity(lp.len());
        for vi in lp {
            let mapped = vert_map[vi]?;
            let d = out.verts[mapped] - origin;
            p2.push((d.dot(u_ax), d.dot(v_ax)));
            ids.push(mapped);
        }
        let area = poly_area_2d(&p2);
        if area > 0.0 {
            outers.push((p2, ids));
        } else if area < 0.0 {
            holes.push((p2, ids));
        } else {
            return None;
        }
    }
    if outers.is_empty() {
        return None;
    }

    let mut tris_out = Vec::new();
    let multi_outer = outers.len() > 1;
    for (o_pts, o_ids) in &outers {
        let mut h_pts = Vec::new();
        let mut h_ids = Vec::new();
        for (hp, hi) in &holes {
            if !multi_outer || point_in_poly_2d(hp[0], o_pts) {
                h_pts.push(hp.clone());
                h_ids.push(hi.clone());
            }
        }
        if !validate_outer_and_holes_2d(o_pts, &h_pts) {
            return None;
        }
        for [a, b, c] in triangulate_planar_loops_with_holes(o_pts, o_ids, &h_pts, &h_ids) {
            tris_out.push(if is_inner { [a, c, b] } else { [a, b, c] });
        }
    }
    Some(tris_out)
}

/// True normal-offset Solidify modifier (unique-plane pseudoinverse offset + coplanar patch
/// re-triangulation for holed/notched solids).
/// When `open_top == true` on a closed solid, removes top faces (`normal.z > 0.85` at `z_max`) first,
/// then offsets the remaining shell along exact vertex offsets and bridges the rim cleanly.
pub fn solidify_mesh(
    mesh: &PolyMesh,
    thickness: f64,
    offset: f64,
    open_top: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !thickness.is_finite() || !offset.is_finite() || thickness.abs() <= 1e-9 {
        return Err("solidify thickness must be finite and non-zero".into());
    }
    let (thickness, offset) = if thickness < 0.0 {
        (-thickness, -offset)
    } else {
        (thickness, offset)
    };
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Ok(PolyMesh::new());
    }

    let bb = mesh.aabb();
    let z_tol = (1e-4 * bb.size().z).max(1e-9);
    let mut keep_faces: Vec<usize> = Vec::with_capacity(mesh.faces.len());
    for (fi, f) in mesh.faces.iter().enumerate() {
        if open_top {
            let n = mesh.face_normal(fi);
            if n.z > 0.85 && f.verts.iter().all(|&vi| (mesh.verts[vi].z - bb.max.z).abs() < z_tol) {
                continue;
            }
        }
        keep_faces.push(fi);
    }
    if keep_faces.is_empty() {
        return Err("solidify: no faces left after removing top".into());
    }
    if open_top && keep_faces.len() == mesh.faces.len() {
        let inv = crate::invariants::MeshInvariants::compute(mesh);
        if inv.boundary_edges == 0 {
            let sz = bb.size();
            let avail = sz.z - thickness;
            let cut_drop = thickness.max(0.08 * sz.z).min(0.45 * avail);
            if !cut_drop.is_finite() || cut_drop <= 1e-9 || avail - cut_drop <= 1e-6 {
                return Err("solidify thickness leaves insufficient height for open_top".into());
            }
            let z_cut = bb.max.z - cut_drop;
            let clipped = crate::remesh::bisect_mesh(mesh, Vec3::Z, z_cut, false, op_id)?;
            let cbb = clipped.aabb();
            let cz_tol = (1e-4 * cbb.size().z).max(1e-9);
            let has_top_cap = clipped.faces.iter().enumerate().any(|(fi, f)| {
                clipped.face_normal(fi).z > 0.85
                    && f.verts
                        .iter()
                        .all(|&vi| (clipped.verts[vi].z - cbb.max.z).abs() < cz_tol)
            });
            if !has_top_cap {
                return Err("solidify failed to open curved top surface".into());
            }
            return solidify_mesh(&clipped, thickness, offset, true, op_id);
        }
    }

    // Compute angle-weighted vertex pseudonormals and unique-plane offset vectors
    let nv = mesh.verts.len();
    let mut v_norm = vec![Vec3::ZERO; nv];
    let mut v_face_normals: Vec<Vec<Vec3>> = vec![Vec::new(); nv];
    let mut keep_normals: Vec<Vec3> = Vec::with_capacity(keep_faces.len());

    for &fi in &keep_faces {
        let f = &mesh.faces[fi];
        let fnrm = mesh.face_normal(fi);
        keep_normals.push(fnrm);
        if fnrm.len_sq() < 1e-12 {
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
            let ang = crate::det_math::acos(e1.dot(e2).clamp(-1.0, 1.0)).max(1e-4);
            v_norm[vi] += fnrm * ang;
            v_face_normals[vi].push(fnrm);
        }
    }

    let mut v_disp = vec![Vec3::ZERO; nv];
    for vi in 0..nv {
        let n = v_norm[vi].normalized();
        if n.len_sq() < 1e-12 {
            continue;
        }
        let x = solve_vertex_offset_dir(&v_face_normals[vi], n);
        v_disp[vi] = x * thickness;
    }

    // offset in [-1.0, +1.0]: -1.0 = inward only, 0.0 = centered, +1.0 = outward only
    let off = offset.clamp(-1.0, 1.0);
    let outer_fac = (off + 1.0) * 0.5;
    let inner_fac = (off - 1.0) * 0.5;

    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.copy_flags_from(mesh);

    let mut outer_map: Vec<Option<usize>> = vec![None; nv];
    let mut inner_map: Vec<Option<usize>> = vec![None; nv];

    for &fi in &keep_faces {
        for &vi in &mesh.faces[fi].verts {
            if outer_map[vi].is_none() {
                let p_out = mesh.verts[vi] + v_disp[vi] * outer_fac;
                let p_in = mesh.verts[vi] + v_disp[vi] * inner_fac;
                outer_map[vi] = Some(out.add_vert(p_out));
                inner_map[vi] = Some(out.add_vert(p_in));
            }
        }
    }

    // Group kept faces into connected coplanar patches and collect naked rim edges in one sorted pass
    let nk = keep_faces.len();
    let mut half_edges: Vec<(u64, usize)> = Vec::with_capacity(nk * 4);
    for (ki, &fi) in keep_faces.iter().enumerate() {
        let f = &mesh.faces[fi];
        let k = f.verts.len();
        for ci in 0..k {
            let a = f.verts[ci];
            let b = f.verts[(ci + 1) % k];
            if a != b {
                if a < b {
                    half_edges.push((((a as u64) << 32) | (b as u64), (ki << 1) | 1));
                } else {
                    half_edges.push((((b as u64) << 32) | (a as u64), ki << 1));
                }
            }
        }
    }
    crate::det_math::sort_u64_usize(&mut half_edges);
    let mut parent: Vec<u32> = (0..nk as u32).collect();
    let mut rim_edges: Vec<(usize, usize)> = Vec::new();
    let mut ei = 0;
    while ei < half_edges.len() {
        let ek = half_edges[ei].0;
        let mut ej = ei + 1;
        while ej < half_edges.len() && half_edges[ej].0 == ek {
            ej += 1;
        }
        if ej - ei == 1 {
            let u = (ek >> 32) as usize;
            let v = (ek & 0xffff_ffff) as usize;
            let dir = half_edges[ei].1 & 1;
            rim_edges.push(if dir != 0 { (u, v) } else { (v, u) });
        } else if ej - ei == 2 {
            let k0 = half_edges[ei].1 >> 1;
            let k1 = half_edges[ei + 1].1 >> 1;
            let n0 = keep_normals[k0];
            let n1 = keep_normals[k1];
            if n0.len_sq() > 1e-12 && n1.len_sq() > 1e-12 && n0.dot(n1) > 1.0 - 1e-4 {
                dsu_union(&mut parent, k0 as u32, k1 as u32);
            }
        }
        ei = ej;
    }

    let mut root_to_pid = vec![usize::MAX; nk];
    let mut patches: Vec<Vec<usize>> = Vec::new();
    for ki in 0..nk {
        let r = crate::invariants::dsu_find(&mut parent, ki as u32) as usize;
        let pid = if root_to_pid[r] == usize::MAX {
            let id = patches.len();
            root_to_pid[r] = id;
            patches.push(Vec::new());
            id
        } else {
            root_to_pid[r]
        };
        patches[pid].push(ki);
    }

    for patch in patches {
        let mut patch_outer_fis = Vec::with_capacity(patch.len());
        let mut patch_inner_fis = Vec::with_capacity(patch.len());
        let mut outer_bad = false;
        let mut inner_bad = false;
        let mut pn = Vec3::ZERO;

        for &ki in &patch {
            let fi = keep_faces[ki];
            let f = &mesh.faces[fi];
            let orig_n = keep_normals[ki];
            pn += orig_n;

            let mut ov: SmallVec<[usize; 4]> = SmallVec::with_capacity(f.verts.len());
            let mut iv: SmallVec<[usize; 4]> = SmallVec::with_capacity(f.verts.len());
            for &vi in &f.verts {
                ov.push(outer_map[vi].unwrap());
                iv.push(inner_map[vi].unwrap());
            }
            let ofi = out.add_face(ov, op_id, Some("outer"));
            out.faces[ofi].mat_id = f.mat_id;
            out.faces[ofi].crease_encode = f.crease_encode;
            out.faces[ofi].slot = f.slot.clone();
            for t in &f.tags {
                out.faces[ofi].add_tag(t.clone());
            }
            patch_outer_fis.push(ofi);

            iv.reverse();
            let ifi = out.add_face(iv, op_id, Some("cavity"));
            out.faces[ifi].mat_id = f.mat_id;
            out.faces[ifi].crease_encode = f.crease_encode;
            out.faces[ifi].slot = f.slot.clone();
            patch_inner_fis.push(ifi);

            if orig_n.len_sq() > 1e-12 {
                if out.face_normal(ofi).dot(orig_n) <= 1e-4 {
                    outer_bad = true;
                }
                if (-out.face_normal(ifi)).dot(orig_n) <= 1e-4 {
                    inner_bad = true;
                }
            }
        }

        if !outer_bad && !inner_bad {
            continue;
        }
        let pn = pn.normalized();
        if patch.len() < 2 || pn.len_sq() < 1e-12 {
            return Err(format!(
                "solidify thickness ({thickness}) inverts offset faces / self-intersects; reduce thickness"
            ));
        }

        let rep0 = &mesh.faces[keep_faces[patch[0]]];
        let rep_mat = rep0.mat_id;
        let rep_crease = rep0.crease_encode;
        let rep_tags = rep0.tags.clone();

        if outer_bad {
            let Some(new_tris) =
                retriangulate_solidify_patch(mesh, &patch, &keep_faces, &outer_map, false, pn, &out)
            else {
                return Err(format!(
                    "solidify thickness ({thickness}) inverts offset faces / self-intersects; reduce thickness"
                ));
            };
            for &ofi in &patch_outer_fis {
                out.faces[ofi].verts.clear();
            }
            for t in new_tris {
                let nfi = out.add_face(SmallVec::from_slice(&t), op_id, Some("outer"));
                out.faces[nfi].mat_id = rep_mat;
                out.faces[nfi].crease_encode = rep_crease;
                for tg in &rep_tags {
                    out.faces[nfi].add_tag(tg.clone());
                }
            }
        }
        if inner_bad {
            let Some(new_tris) =
                retriangulate_solidify_patch(mesh, &patch, &keep_faces, &inner_map, true, pn, &out)
            else {
                return Err(format!(
                    "solidify thickness ({thickness}) inverts offset faces / self-intersects; reduce thickness"
                ));
            };
            for &ifi in &patch_inner_fis {
                out.faces[ifi].verts.clear();
            }
            for t in new_tris {
                let nfi = out.add_face(SmallVec::from_slice(&t), op_id, Some("cavity"));
                out.faces[nfi].mat_id = rep_mat;
                out.faces[nfi].crease_encode = rep_crease;
            }
        }
    }

    out.faces.retain(|f| f.verts.len() >= 3);

    // Bridge every naked boundary half-edge deterministically
    rim_edges.sort_unstable();
    for (a, b) in rim_edges {
        let oa = outer_map[a].unwrap();
        let ob = outer_map[b].unwrap();
        let ib = inner_map[b].unwrap();
        let ia = inner_map[a].unwrap();
        out.add_face(smallvec![ob, oa, ia, ib], op_id, Some("rim"));
    }

    out.compact_unused_verts();
    out.ensure_outward_winding();
    if crate::boolean::has_self_intersections(&out) {
        return Err(format!(
            "solidify thickness ({thickness}) produces a self-intersecting shell; reduce thickness"
        ));
    }
    Ok(out)
}

/// Snapshot per-component signed volume (`vol6`) before a topology-preserving vertex deformation.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
fn component_signed_vols(mesh: &PolyMesh) -> (usize, Vec<u32>, Vec<f64>) {
    let (nc, face_comp) = crate::invariants::face_components(mesh);
    let mut vols = vec![0.0f64; nc];
    let mut anchors: Vec<Option<Vec3>> = vec![None; nc];
    for fi in 0..mesh.faces.len() {
        let cid = face_comp[fi] as usize;
        let Some(&v0_idx) = mesh.faces[fi].verts.first() else { continue };
        let c_ref = *anchors[cid].get_or_insert(mesh.verts[v0_idx]);
        for [a, b, c] in mesh.triangulate_face(fi) {
            let va = mesh.verts[a] - c_ref;
            let vb = mesh.verts[b] - c_ref;
            let vc = mesh.verts[c] - c_ref;
            vols[cid] += va.dot(vb.cross(vc));
        }
    }
    (nc, face_comp, vols)
}

/// Detect whether any closed connected component inverted its orientation (signed-volume flip)
/// during a deformation pass; never masks an inverted component with another positive-volume shell.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
fn flag_deform_inversion(out: &mut PolyMesh, nc: usize, face_comp: &[u32], vol_before: &[f64]) {
    if nc == 0 {
        return;
    }
    let mut vol_after = vec![0.0f64; nc];
    let mut anchors: Vec<Option<Vec3>> = vec![None; nc];
    for fi in 0..out.faces.len() {
        let cid = face_comp[fi] as usize;
        let Some(&v0_idx) = out.faces[fi].verts.first() else { continue };
        let c_ref = *anchors[cid].get_or_insert(out.verts[v0_idx]);
        for [a, b, c] in out.triangulate_face(fi) {
            let va = out.verts[a] - c_ref;
            let vb = out.verts[b] - c_ref;
            let vc = out.verts[c] - c_ref;
            vol_after[cid] += va.dot(vb.cross(vc));
        }
    }
    let mut inverted = false;
    for c in 0..nc {
        let vb = vol_before[c];
        let va = vol_after[c];
        if (vb > 1e-18 && va <= 0.0) || (vb < -1e-18 && va >= 0.0) {
            inverted = true;
            break;
        }
    }
    if inverted {
        out.inverted_shell = true;
    }
}

/// Non-linear Simple Deform modifiers (`bend`, `twist`, `taper`) matching Blender's SimpleDeform math.
pub fn deform_simple(
    mesh: &PolyMesh,
    mode: &str,
    axis: char,
    angle_deg: f64,
    factor: f64,
    subdivs: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if mesh.faces.is_empty() {
        return Err("deform: empty mesh".into());
    }
    let m_low = mode.to_lowercase();
    let auto_steps = if subdivs > 0 {
        subdivs.clamp(2, 24)
    } else if m_low == "taper" {
        8
    } else {
        ((angle_deg.abs() / 12.0).ceil() as usize).clamp(8, 24)
    };

    // Subdivide along longitudinal axis for smooth curvature
    let mut out = subdivide_for_deform(mesh, axis, auto_steps, op_id);
    let (nc, face_comp, vol_before) = component_signed_vols(&out);
    let bb = out.aabb();
    let c = bb.center();
    let sz = bb.size();

    let (min_t, span_t) = match axis {
        'x' | 'X' => (bb.min.x, sz.x.max(1e-6)),
        'y' | 'Y' => (bb.min.y, sz.y.max(1e-6)),
        _ => (bb.min.z, sz.z.max(1e-6)),
    };

    match m_low.as_str() {
        "twist" => {
            let total_rad = angle_deg.to_radians();
            for v in &mut out.verts {
                let rel = *v - c;
                let u = match axis {
                    'x' | 'X' => (v.x - min_t) / span_t - 0.5,
                    'y' | 'Y' => (v.y - min_t) / span_t - 0.5,
                    _ => (v.z - min_t) / span_t - 0.5,
                };
                let (s, cs) = crate::det_math::sin_cos(u * total_rad);
                *v = match axis {
                    'x' | 'X' => Vec3::new(v.x, c.y + rel.y * cs - rel.z * s, c.z + rel.y * s + rel.z * cs),
                    'y' | 'Y' => Vec3::new(c.x + rel.x * cs + rel.z * s, v.y, c.z - rel.x * s + rel.z * cs),
                    _ => Vec3::new(c.x + rel.x * cs - rel.y * s, c.y + rel.x * s + rel.y * cs, v.z),
                };
            }
        }
        "taper" => {
            let k = factor.clamp(-0.95, 4.0);
            for v in &mut out.verts {
                let rel = *v - c;
                let u = match axis {
                    'x' | 'X' => (v.x - min_t) / span_t,
                    'y' | 'Y' => (v.y - min_t) / span_t,
                    _ => (v.z - min_t) / span_t,
                };
                let sc = (1.0 + k * u).max(0.05);
                *v = match axis {
                    'x' | 'X' => Vec3::new(v.x, c.y + rel.y * sc, c.z + rel.z * sc),
                    'y' | 'Y' => Vec3::new(c.x + rel.x * sc, v.y, c.z + rel.z * sc),
                    _ => Vec3::new(c.x + rel.x * sc, c.y + rel.y * sc, v.z),
                };
            }
        }
        "bend" => {
            let total_rad = angle_deg.to_radians();
            if total_rad.abs() > 1e-5 {
                // Arc radius R = L / theta so arc length along neutral center axis is preserved!
                let radius = span_t / total_rad;
                for v in &mut out.verts {
                    let rel = *v - c;
                    match axis {
                        // Bend along X (curving toward +Z)
                        'x' | 'X' => {
                            let theta = rel.x / radius;
                            let r = radius - rel.z;
                            let (s, cs) = crate::det_math::sin_cos(theta);
                            *v = Vec3::new(c.x + r * s, v.y, c.z + radius - r * cs);
                        }
                        // Bend along Y (curving toward +Z)
                        'y' | 'Y' => {
                            let theta = rel.y / radius;
                            let r = radius - rel.z;
                            let (s, cs) = crate::det_math::sin_cos(theta);
                            *v = Vec3::new(v.x, c.y + r * s, c.z + radius - r * cs);
                        }
                        // Bend along Z (curving toward +X)
                        _ => {
                            let theta = rel.z / radius;
                            let r = radius - rel.x;
                            let (s, cs) = crate::det_math::sin_cos(theta);
                            *v = Vec3::new(c.x + radius - r * cs, v.y, c.z + r * s);
                        }
                    }
                }
            }
        }
        other => return Err(format!("deform: unknown mode '{other}' (expected bend|twist|taper)")),
    }

    flag_deform_inversion(&mut out, nc, &face_comp, &vol_before);
    Ok(out)
}

/// Deform a mesh smoothly along a 3D polyline/curve using twist-free parallel transport frames.
pub fn deform_curve(
    mesh: &PolyMesh,
    path: &[Vec3],
    axis: char,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if path.len() < 2 {
        return Err("deform_curve requires at least 2 path points".into());
    }
    if path.len() > 256 {
        return Err("deform_curve exceeds 256 path points".into());
    }
    let mut out = subdivide_for_deform(mesh, axis, path.len().clamp(8, 24), op_id);
    let (nc, face_comp, vol_before) = component_signed_vols(&out);
    let bb = out.aabb();
    let c = bb.center();
    let sz = bb.size();

    // Arc-length parameterization of path
    let mut cum = vec![0.0f64; path.len()];
    for i in 1..path.len() {
        cum[i] = cum[i - 1] + (path[i] - path[i - 1]).len();
    }
    let total_len = *cum.last().unwrap_or(&0.0);
    if total_len < 1e-6 {
        return Err("deform_curve path has zero length".into());
    }

    // Build parallel-transport frames (T, N, B) along path
    let n = path.len();
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let t = if i == 0 {
            path[1] - path[0]
        } else if i == n - 1 {
            path[n - 1] - path[n - 2]
        } else {
            path[i + 1] - path[i - 1]
        };
        tangents.push(t.normalized());
    }
    let mut normals = Vec::with_capacity(n);
    let mut binormals = Vec::with_capacity(n);
    let mut cur_n = if tangents[0].z.abs() < 0.9 {
        tangents[0].cross(Vec3::Z).normalized()
    } else {
        tangents[0].cross(Vec3::Y).normalized()
    };
    let mut cur_b = tangents[0].cross(cur_n).normalized();
    normals.push(cur_n);
    binormals.push(cur_b);
    for i in 1..n {
        let ax = tangents[i - 1].cross(tangents[i]);
        let sa = ax.len();
        if sa > 1e-9 {
            let k = ax / sa;
            let ang = crate::det_math::atan2(sa, tangents[i - 1].dot(tangents[i]).clamp(-1.0, 1.0));
            let (s, cs) = crate::det_math::sin_cos(ang);
            cur_n = (cur_n * cs + k.cross(cur_n) * s + k * (k.dot(cur_n) * (1.0 - cs))).normalized();
            cur_b = tangents[i].cross(cur_n).normalized();
        }
        normals.push(cur_n);
        binormals.push(cur_b);
    }

    let (min_t, span_t) = match axis {
        'x' | 'X' => (bb.min.x, sz.x.max(1e-6)),
        'y' | 'Y' => (bb.min.y, sz.y.max(1e-6)),
        _ => (bb.min.z, sz.z.max(1e-6)),
    };

    for v in &mut out.verts {
        let (u, lx, ly) = match axis {
            'x' | 'X' => ((v.x - min_t) / span_t, v.y - c.y, v.z - c.z),
            'y' | 'Y' => ((v.y - min_t) / span_t, v.x - c.x, v.z - c.z),
            _ => ((v.z - min_t) / span_t, v.x - c.x, v.y - c.y),
        };
        let target_s = u.clamp(0.0, 1.0) * total_len;
        let idx = cum.partition_point(|&s| s < target_s).saturating_sub(1).min(n - 2);
        let seg_l = (cum[idx + 1] - cum[idx]).max(1e-9);
        let frac = ((target_s - cum[idx]) / seg_l).clamp(0.0, 1.0);
        let p = path[idx] * (1.0 - frac) + path[idx + 1] * frac;
        let nn = (normals[idx] * (1.0 - frac) + normals[idx + 1] * frac).normalized();
        let nb = (binormals[idx] * (1.0 - frac) + binormals[idx + 1] * frac).normalized();
        *v = p + nn * lx + nb * ly;
    }

    flag_deform_inversion(&mut out, nc, &face_comp, &vol_before);
    Ok(out)
}

/// Local falloff sculpt/deform mode (topology-preserving).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalDeformMode {
    Pull,
    Push,
    Inflate,
    Pinch,
    Flatten,
}

impl LocalDeformMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pull" => Some(Self::Pull),
            "push" => Some(Self::Push),
            "inflate" => Some(Self::Inflate),
            "pinch" => Some(Self::Pinch),
            "flatten" => Some(Self::Flatten),
            _ => None,
        }
    }
}

/// Radial falloff kernel for `deform_local` over `t = clamp(dist / r, 0, 1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FalloffKind {
    /// `(1 - t^2)^2`
    Smooth,
    /// `1 - t`
    Linear,
    /// `(1 - t)^2`
    Sharp,
}

impl FalloffKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "smooth" => Ok(Self::Smooth),
            "linear" => Ok(Self::Linear),
            "sharp" => Ok(Self::Sharp),
            other => Err(format!(
                "deform: unknown falloff '{other}' (expected smooth|linear|sharp)"
            )),
        }
    }

    #[inline]
    pub fn eval(self, dist: f64, radius: f64) -> f64 {
        if dist >= radius {
            return 0.0;
        }
        let t = (dist / radius).clamp(0.0, 1.0);
        match self {
            Self::Smooth => {
                let u = 1.0 - t * t;
                u * u
            }
            Self::Linear => 1.0 - t,
            Self::Sharp => {
                let u = 1.0 - t;
                u * u
            }
        }
    }
}

/// Parameters for declarative local falloff deformation (`pull`, `push`, `inflate`, `pinch`, `flatten`).
#[derive(Debug, Clone)]
pub struct LocalDeformParams {
    pub mode: LocalDeformMode,
    pub at: Vec3,
    pub radius: f64,
    pub dir: Option<Vec3>,
    pub strength: f64,
    pub falloff: FalloffKind,
    pub mirror_x: bool,
    pub subdivs: usize,
}

/// Diagonal-free symmetric mesh refinement preserving `uvs`, `colors`, and `custom_attrs`.
/// Triangles split 1-to-4 via edge midpoints; quads/n-gons split into `k` quads via edge midpoints
/// and face centroid so X-symmetric meshes stay bit-exact symmetric.
fn subdivide_symmetric_steps(mesh: &PolyMesh, steps: usize, op_id: u32) -> PolyMesh {
    let mut cur = mesh.clone();
    for _ in 0..steps.min(3) {
        if cur.faces.len() * 4 > 60_000 {
            break;
        }
        let nv = cur.verts.len();
        let nf = cur.faces.len();
        let mut mid_cache = crate::det_math::EdgeUsizeMap::new();
        let mut next = PolyMesh::new();
        next.verts = cur.verts.clone();
        next.materials = cur.materials.clone();
        next.smooth_angle_deg = cur.smooth_angle_deg;
        next.weighted_normals = cur.weighted_normals;
        next.intents = cur.intents.clone();
        next.tip_frames = cur.tip_frames.clone();
        next.copy_flags_from(&cur);
        let mut next_attrs = crate::mesh::empty_custom_attrs_like(&cur.custom_attrs, 0);

        let mut get_mid = |a: usize, b: usize, verts: &mut Vec<Vec3>| -> usize {
            let k = edge_key(a, b);
            if let Some(id) = mid_cache.get(k) {
                return id;
            }
            let p = crate::nature::canon_vec3((verts[a] + verts[b]) * 0.5);
            let id = verts.len();
            verts.push(p);
            mid_cache.insert(k, id);
            id
        };
        let mid_uv = |u0: [f32; 2], u1: [f32; 2]| -> [f32; 2] {
            [
                crate::det_math::canon_f32((u0[0] + u1[0]) * 0.5),
                crate::det_math::canon_f32((u0[1] + u1[1]) * 0.5),
            ]
        };

        for fi in 0..nf {
            let f = &cur.faces[fi];
            let k = f.verts.len();
            if k < 3 {
                continue;
            }
            let has_uvs = f.uvs.len() == k;
            let has_uvs2 = f.uvs2.len() == k;
            let has_nrms = f.normals.len() == k;
            let has_cols = f.colors.len() == k;
            let mid_nrm = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
                let n = Vec3::new(
                    (a[0] as f64 + b[0] as f64) * 0.5,
                    (a[1] as f64 + b[1] as f64) * 0.5,
                    (a[2] as f64 + b[2] as f64) * 0.5,
                );
                let nu = if n.len_sq() > 1e-24 { n.normalized() } else { Vec3::Z };
                [
                    crate::det_math::canon_f32(nu.x as f32),
                    crate::det_math::canon_f32(nu.y as f32),
                    crate::det_math::canon_f32(nu.z as f32),
                ]
            };
            let mut mids: SmallVec<[usize; 4]> = SmallVec::with_capacity(k);
            for i in 0..k {
                mids.push(get_mid(f.verts[i], f.verts[(i + 1) % k], &mut next.verts));
            }
            if k == 3 {
                let (a, b, c) = (f.verts[0], f.verts[1], f.verts[2]);
                let (ab, bc, ca) = (mids[0], mids[1], mids[2]);
                let sub_uvs = has_uvs.then(|| {
                    let uab = mid_uv(f.uvs[0], f.uvs[1]);
                    let ubc = mid_uv(f.uvs[1], f.uvs[2]);
                    let uca = mid_uv(f.uvs[2], f.uvs[0]);
                    [
                        [f.uvs[0], uab, uca],
                        [uab, f.uvs[1], ubc],
                        [uca, ubc, f.uvs[2]],
                        [uab, ubc, uca],
                    ]
                });
                let sub_uvs2 = has_uvs2.then(|| {
                    let uab = mid_uv(f.uvs2[0], f.uvs2[1]);
                    let ubc = mid_uv(f.uvs2[1], f.uvs2[2]);
                    let uca = mid_uv(f.uvs2[2], f.uvs2[0]);
                    [
                        [f.uvs2[0], uab, uca],
                        [uab, f.uvs2[1], ubc],
                        [uca, ubc, f.uvs2[2]],
                        [uab, ubc, uca],
                    ]
                });
                let sub_nrms = has_nrms.then(|| {
                    let nab = mid_nrm(f.normals[0], f.normals[1]);
                    let nbc = mid_nrm(f.normals[1], f.normals[2]);
                    let nca = mid_nrm(f.normals[2], f.normals[0]);
                    [
                        [f.normals[0], nab, nca],
                        [nab, f.normals[1], nbc],
                        [nca, nbc, f.normals[2]],
                        [nab, nbc, nca],
                    ]
                });
                let sub_cols = has_cols.then(|| {
                    let cab = crate::mesh::lerp_attr4(crate::mesh::CustomAttrKind::Vec4, f.colors[0], f.colors[1], 0.5);
                    let cbc = crate::mesh::lerp_attr4(crate::mesh::CustomAttrKind::Vec4, f.colors[1], f.colors[2], 0.5);
                    let cca = crate::mesh::lerp_attr4(crate::mesh::CustomAttrKind::Vec4, f.colors[2], f.colors[0], 0.5);
                    [
                        [f.colors[0], cab, cca],
                        [cab, f.colors[1], cbc],
                        [cca, cbc, f.colors[2]],
                        [cab, cbc, cca],
                    ]
                });
                for (ti, t) in [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]].into_iter().enumerate() {
                    let nfi = next.add_face(SmallVec::from_slice(&t), op_id, None);
                    next.faces[nfi].mat_id = f.mat_id;
                    next.faces[nfi].crease_encode = f.crease_encode;
                    next.faces[nfi].slot = f.slot.clone();
                    next.faces[nfi].tags = f.tags.clone();
                    if let Some(ref su) = sub_uvs {
                        next.faces[nfi].uvs = su[ti].to_vec();
                    }
                    if let Some(ref su2) = sub_uvs2 {
                        next.faces[nfi].uvs2 = su2[ti].to_vec();
                    }
                    if let Some(ref sn) = sub_nrms {
                        next.faces[nfi].normals = sn[ti].to_vec();
                    }
                    if let Some(ref sc) = sub_cols {
                        next.faces[nfi].colors = sc[ti].to_vec();
                    }
                }
                for (name, dst) in &mut next_attrs {
                    let src = &cur.custom_attrs[name];
                    if fi < src.corners.len() && src.corners[fi].len() == 3 {
                        let s = &src.corners[fi];
                        let sab = crate::mesh::lerp_attr4(src.kind, s[0], s[1], 0.5);
                        let sbc = crate::mesh::lerp_attr4(src.kind, s[1], s[2], 0.5);
                        let sca = crate::mesh::lerp_attr4(src.kind, s[2], s[0], 0.5);
                        dst.corners.push(vec![s[0], sab, sca]);
                        dst.corners.push(vec![sab, s[1], sbc]);
                        dst.corners.push(vec![sca, sbc, s[2]]);
                        dst.corners.push(vec![sab, sbc, sca]);
                    } else {
                        let dv = if src.kind == crate::mesh::CustomAttrKind::Normal3 {
                            [0.0, 0.0, 1.0, 0.0]
                        } else {
                            [0.0, 0.0, 0.0, 0.0]
                        };
                        for _ in 0..4 {
                            dst.corners.push(vec![dv; 3]);
                        }
                    }
                }
            } else {
                let mut sum = Vec3::ZERO;
                for &vi in &f.verts {
                    sum += cur.verts[vi];
                }
                let fc = next.add_vert(crate::nature::canon_vec3(sum / (k as f64)));
                let uv_avg = if has_uvs {
                    let inv = 1.0 / (k as f64);
                    [
                        crate::det_math::canon_f32((f.uvs.iter().map(|u| u[0] as f64).sum::<f64>() * inv) as f32),
                        crate::det_math::canon_f32((f.uvs.iter().map(|u| u[1] as f64).sum::<f64>() * inv) as f32),
                    ]
                } else {
                    [0.0, 0.0]
                };
                let uv2_avg = if has_uvs2 {
                    let inv = 1.0 / (k as f64);
                    [
                        crate::det_math::canon_f32((f.uvs2.iter().map(|u| u[0] as f64).sum::<f64>() * inv) as f32),
                        crate::det_math::canon_f32((f.uvs2.iter().map(|u| u[1] as f64).sum::<f64>() * inv) as f32),
                    ]
                } else {
                    [0.0, 0.0]
                };
                let nrm_avg = if has_nrms {
                    let mut s = Vec3::ZERO;
                    for nr in &f.normals {
                        s += Vec3::new(nr[0] as f64, nr[1] as f64, nr[2] as f64);
                    }
                    let su = if s.len_sq() > 1e-24 { s.normalized() } else { Vec3::Z };
                    [
                        crate::det_math::canon_f32(su.x as f32),
                        crate::det_math::canon_f32(su.y as f32),
                        crate::det_math::canon_f32(su.z as f32),
                    ]
                } else {
                    [0.0, 0.0, 1.0]
                };
                let col_avg = if has_cols {
                    crate::mesh::avg_attr4(crate::mesh::CustomAttrKind::Vec4, &f.colors)
                } else {
                    [1.0, 1.0, 1.0, 1.0]
                };
                for ci in 0..k {
                    let prev_ci = (ci + k - 1) % k;
                    let next_ci = (ci + 1) % k;
                    let nfi = next.add_face(
                        smallvec![f.verts[ci], mids[ci], fc, mids[prev_ci]],
                        op_id,
                        None,
                    );
                    next.faces[nfi].mat_id = f.mat_id;
                    next.faces[nfi].crease_encode = f.crease_encode;
                    next.faces[nfi].slot = f.slot.clone();
                    next.faces[nfi].tags = f.tags.clone();
                    if has_uvs {
                        next.faces[nfi].uvs = vec![
                            f.uvs[ci],
                            mid_uv(f.uvs[ci], f.uvs[next_ci]),
                            uv_avg,
                            mid_uv(f.uvs[prev_ci], f.uvs[ci]),
                        ];
                    }
                    if has_uvs2 {
                        next.faces[nfi].uvs2 = vec![
                            f.uvs2[ci],
                            mid_uv(f.uvs2[ci], f.uvs2[next_ci]),
                            uv2_avg,
                            mid_uv(f.uvs2[prev_ci], f.uvs2[ci]),
                        ];
                    }
                    if has_nrms {
                        next.faces[nfi].normals = vec![
                            f.normals[ci],
                            mid_nrm(f.normals[ci], f.normals[next_ci]),
                            nrm_avg,
                            mid_nrm(f.normals[prev_ci], f.normals[ci]),
                        ];
                    }
                    if has_cols {
                        next.faces[nfi].colors = vec![
                            f.colors[ci],
                            crate::mesh::lerp_attr4(crate::mesh::CustomAttrKind::Vec4, f.colors[ci], f.colors[next_ci], 0.5),
                            col_avg,
                            crate::mesh::lerp_attr4(crate::mesh::CustomAttrKind::Vec4, f.colors[prev_ci], f.colors[ci], 0.5),
                        ];
                    }
                }
                for (name, dst) in &mut next_attrs {
                    let src = &cur.custom_attrs[name];
                    if fi < src.corners.len() && src.corners[fi].len() == k {
                        let s = &src.corners[fi];
                        let s_avg = crate::mesh::avg_attr4(src.kind, s);
                        for ci in 0..k {
                            let prev_ci = (ci + k - 1) % k;
                            let next_ci = (ci + 1) % k;
                            dst.corners.push(vec![
                                s[ci],
                                crate::mesh::lerp_attr4(src.kind, s[ci], s[next_ci], 0.5),
                                s_avg,
                                crate::mesh::lerp_attr4(src.kind, s[prev_ci], s[ci], 0.5),
                            ]);
                        }
                    } else {
                        let dv = if src.kind == crate::mesh::CustomAttrKind::Normal3 {
                            [0.0, 0.0, 1.0, 0.0]
                        } else {
                            [0.0, 0.0, 0.0, 0.0]
                        };
                        for _ in 0..k {
                            dst.corners.push(vec![dv; 4]);
                        }
                    }
                }
            }
        }
        let _ = nv;
        next.custom_attrs = next_attrs;
        cur = next;
    }
    cur
}

/// Apply a declarative local falloff sculpt/deform operation (`pull`, `push`, `inflate`, `pinch`, `flatten`).
/// Evaluates displacements strictly from original vertex coordinates so `mirror_x=true` is bit-exact symmetric.
pub fn deform_local(
    mesh: &PolyMesh,
    params: &LocalDeformParams,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("deform: empty mesh".into());
    }
    if !params.at.is_finite() || !params.strength.is_finite() {
        return Err("deform: 'at' and 'strength' must be finite".into());
    }
    if !params.radius.is_finite() || params.radius <= 1e-9 {
        return Err(format!("deform: radius must be finite and positive (got {})", params.radius));
    }
    let dir_unit = if let Some(d) = params.dir {
        if !d.is_finite() || d.len() <= 1e-12 {
            return Err("deform: 'dir' must be a finite non-zero vector".into());
        }
        Some(d.normalized())
    } else {
        None
    };

    let mut out = if params.subdivs > 0 {
        subdivide_symmetric_steps(mesh, params.subdivs, op_id)
    } else {
        mesh.clone()
    };
    let (nc, face_comp, vol_before) = component_signed_vols(&out);
    let smooth_normals = if params.mode == LocalDeformMode::Inflate {
        out.compute_welded_smooth_vertex_normals()
    } else {
        Vec::new()
    };
    let orig_verts = out.verts.clone();

    let eval_handle = |p: Vec3, vi: usize, h_at: Vec3, h_dir: Option<Vec3>| -> (f64, Vec3) {
        let dist = (p - h_at).len();
        let w = params.falloff.eval(dist, params.radius);
        if w <= 0.0 {
            return (0.0, Vec3::ZERO);
        }
        let d = match params.mode {
            LocalDeformMode::Pull => {
                if let Some(u) = h_dir {
                    u * (params.strength * w)
                } else {
                    let v = h_at - p;
                    let vl = v.len();
                    if vl > 1e-12 {
                        (v / vl) * (params.strength * w)
                    } else {
                        Vec3::ZERO
                    }
                }
            }
            LocalDeformMode::Push => {
                if let Some(u) = h_dir {
                    -u * (params.strength * w)
                } else {
                    let v = p - h_at;
                    let vl = v.len();
                    if vl > 1e-12 {
                        (v / vl) * (params.strength * w)
                    } else {
                        Vec3::ZERO
                    }
                }
            }
            LocalDeformMode::Inflate => smooth_normals[vi] * (params.strength * w),
            LocalDeformMode::Pinch => {
                let k = params.strength.clamp(-0.95, 0.95);
                let v = h_at - p;
                let to_target = if let Some(u) = h_dir {
                    v - u * v.dot(u)
                } else {
                    v
                };
                to_target * (k * w)
            }
            LocalDeformMode::Flatten => {
                let u = h_dir.unwrap_or(Vec3::Z);
                let k = params.strength.clamp(0.0, 1.0);
                let h = (p - h_at).dot(u);
                -u * (h * k * w)
            }
        };
        (w, d)
    };

    let mir_at = Vec3::new(-params.at.x, params.at.y, params.at.z);
    let mir_dir = dir_unit.map(|u| Vec3::new(-u.x, u.y, u.z));
    for (vi, &p) in orig_verts.iter().enumerate() {
        let (w1, d1) = eval_handle(p, vi, params.at, dir_unit);
        let mut delta = d1;
        if params.mirror_x {
            let (w2, d2) = eval_handle(p, vi, mir_at, mir_dir);
            delta = d1 + d2;
            if matches!(params.mode, LocalDeformMode::Pinch | LocalDeformMode::Flatten)
                && w1 + w2 > 1.0
            {
                delta = delta / (w1 + w2);
            }
        }
        out.verts[vi] = crate::nature::canon_vec3(p + delta);
    }

    flag_deform_inversion(&mut out, nc, &face_comp, &vol_before);
    Ok(out)
}

/// Evaluate 1D Bernstein basis polynomials `B_{i, n}(u)` for `i = 0..=n` via De Casteljau recurrence
/// (pure `+ - *`, zero `powf` calls, deterministic across Native and WASM).
fn bernstein_basis(n: usize, u: f64, out: &mut [f64; 8]) {
    let om = 1.0 - u;
    out[0] = 1.0;
    for k in 1..=n {
        let mut prev = 0.0;
        for j in 0..k {
            let cur = out[j];
            out[j] = prev * u + cur * om;
            prev = cur;
        }
        out[k] = prev * u;
    }
}

/// Subdivision policy for `deform_lattice_grid_ex`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LatticeSubdiv {
    /// Explicit `subdivs=0`: deform vertices directly with zero subdivision (exact `1.0x` triangle count).
    None,
    /// Explicit `subdivs>=1`: refine via `subdivide_for_deform` with fixed step count.
    Fixed(usize),
    /// Backward-compatible default when `subdivs` is omitted and `adaptive=false`.
    Auto,
    /// Skip subdivision when the mesh already has sufficient edge resolution along active lattice axes;
    /// still subdivide coarse low-poly meshes (such as a 12-tri box).
    Adaptive,
}

/// Multi-cell tensor-product Bernstein Bézier 3D Free-Form Deformation (FFD Lattice) with explicit
/// subdivision policy (`None`, `Fixed(n)`, `Auto`, or `Adaptive`).
/// Control points are ordered `iz * (ny * nx) + iy * nx + ix` (`nx, ny, nz` in `2..=8`).
/// At `nx=ny=nz=2` this equals exact trilinear FFD.
#[allow(clippy::too_many_arguments)]
pub fn deform_lattice_grid_ex(
    mesh: &PolyMesh,
    nx: usize,
    ny: usize,
    nz: usize,
    ctrl_or_deltas: &[Vec3],
    is_deltas: bool,
    subdiv_mode: LatticeSubdiv,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if mesh.faces.is_empty() {
        return Err("lattice: empty mesh".into());
    }
    if !(2..=8).contains(&nx) || !(2..=8).contains(&ny) || !(2..=8).contains(&nz) {
        return Err(format!(
            "lattice: nx, ny, nz must each be in 2..=8 (got {nx}x{ny}x{nz})"
        ));
    }
    let expected = nx * ny * nz;
    if ctrl_or_deltas.len() != expected {
        return Err(format!(
            "lattice: expected {expected} control points for {nx}x{ny}x{nz} grid, got {}",
            ctrl_or_deltas.len()
        ));
    }
    if ctrl_or_deltas.iter().any(|p| !p.is_finite()) {
        return Err("lattice: control points must be finite".into());
    }
    let mut out = match subdiv_mode {
        LatticeSubdiv::None => mesh.clone(),
        LatticeSubdiv::Fixed(n) => subdivide_for_deform(mesh, 'z', n.clamp(1, 24), op_id),
        LatticeSubdiv::Auto => {
            let steps = (3 * nx.max(ny).max(nz)).clamp(6, 16);
            subdivide_for_deform(mesh, 'z', steps, op_id)
        }
        LatticeSubdiv::Adaptive => {
            let bb0 = mesh.aabb();
            let sz0 = bb0.size();
            let mut max_dx = 0.0f64;
            let mut max_dy = 0.0f64;
            let mut max_dz = 0.0f64;
            for f in &mesh.faces {
                let k = f.verts.len();
                for i in 0..k {
                    let a = mesh.verts[f.verts[i]];
                    let b = mesh.verts[f.verts[(i + 1) % k]];
                    max_dx = max_dx.max((a.x - b.x).abs());
                    max_dy = max_dy.max((a.y - b.y).abs());
                    max_dz = max_dz.max((a.z - b.z).abs());
                }
            }
            let thresh_x = if sz0.x > 1e-6 {
                (sz0.x / (nx.max(3) as f64)) * 1.15
            } else {
                f64::INFINITY
            };
            let thresh_y = if sz0.y > 1e-6 {
                (sz0.y / (ny.max(3) as f64)) * 1.15
            } else {
                f64::INFINITY
            };
            let thresh_z = if sz0.z > 1e-6 {
                (sz0.z / (nz.max(3) as f64)) * 1.15
            } else {
                f64::INFINITY
            };
            if max_dx <= thresh_x && max_dy <= thresh_y && max_dz <= thresh_z {
                mesh.clone()
            } else {
                let min_thresh = thresh_x.min(thresh_y).min(thresh_z).max(1e-6);
                let (dom_axis, dom_len) = if sz0.x >= sz0.y && sz0.x >= sz0.z {
                    ('x', sz0.x)
                } else if sz0.y >= sz0.z {
                    ('y', sz0.y)
                } else {
                    ('z', sz0.z)
                };
                let steps = ((dom_len / min_thresh).ceil() as usize).clamp(4, 16);
                subdivide_for_deform(mesh, dom_axis, steps, op_id)
            }
        }
    };
    let (nc, face_comp, vol_before) = component_signed_vols(&out);
    let bb = out.aabb();
    let sz = bb.size();
    let sx = sz.x.max(1e-6);
    let sy = sz.y.max(1e-6);
    let sz_l = sz.z.max(1e-6);

    let mut grid = Vec::with_capacity(expected);
    if is_deltas {
        for iz in 0..nz {
            let tz = (iz as f64) / ((nz - 1) as f64);
            for iy in 0..ny {
                let ty = (iy as f64) / ((ny - 1) as f64);
                for ix in 0..nx {
                    let tx = (ix as f64) / ((nx - 1) as f64);
                    let rest = Vec3::new(
                        bb.min.x + sz.x * tx,
                        bb.min.y + sz.y * ty,
                        bb.min.z + sz.z * tz,
                    );
                    let idx = iz * (ny * nx) + iy * nx + ix;
                    grid.push(rest + ctrl_or_deltas[idx]);
                }
            }
        }
    } else {
        grid.extend_from_slice(ctrl_or_deltas);
    }

    let mut bx = [0.0f64; 8];
    let mut by = [0.0f64; 8];
    let mut bz = [0.0f64; 8];
    for v in &mut out.verts {
        let u = ((v.x - bb.min.x) / sx).clamp(0.0, 1.0);
        let w = ((v.y - bb.min.y) / sy).clamp(0.0, 1.0);
        let t = ((v.z - bb.min.z) / sz_l).clamp(0.0, 1.0);
        bernstein_basis(nx - 1, u, &mut bx);
        bernstein_basis(ny - 1, w, &mut by);
        bernstein_basis(nz - 1, t, &mut bz);
        let mut p = Vec3::ZERO;
        for iz in 0..nz {
            let wz = bz[iz];
            let z_off = iz * (ny * nx);
            for iy in 0..ny {
                let wyz = wz * by[iy];
                let yz_off = z_off + iy * nx;
                for ix in 0..nx {
                    p += grid[yz_off + ix] * (wyz * bx[ix]);
                }
            }
        }
        *v = crate::nature::canon_vec3(p);
    }
    flag_deform_inversion(&mut out, nc, &face_comp, &vol_before);
    Ok(out)
}

/// Backward-compatible multi-cell Bernstein Bézier FFD lattice (`subdivs == 0` uses `LatticeSubdiv::Auto`).
#[allow(clippy::too_many_arguments)]
pub fn deform_lattice_grid(
    mesh: &PolyMesh,
    nx: usize,
    ny: usize,
    nz: usize,
    ctrl_or_deltas: &[Vec3],
    is_deltas: bool,
    subdivs: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let mode = if subdivs > 0 {
        LatticeSubdiv::Fixed(subdivs)
    } else {
        LatticeSubdiv::Auto
    };
    deform_lattice_grid_ex(mesh, nx, ny, nz, ctrl_or_deltas, is_deltas, mode, op_id)
}

/// Trilinear 3D Free-Form Deformation (FFD Lattice) mapping the mesh AABB into 8 deformed corner points:
/// order: `[000, 100, 010, 110, 001, 101, 011, 111]` in `(x, y, z)` bit order.
pub fn deform_lattice(mesh: &PolyMesh, corners: &[Vec3; 8], op_id: u32) -> Result<PolyMesh, String> {
    deform_lattice_grid(mesh, 2, 2, 2, corners, false, 0, op_id)
}

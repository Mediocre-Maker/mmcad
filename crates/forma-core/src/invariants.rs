//! Automatic post-operation topological & geometric invariant checker.

use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Upper bound on the single-buffer half-edge validation allocation (strictly `< 2 GiB` and `<= isize::MAX` on `wasm32`).
pub const MAX_HALF_EDGE_BUFFER_BYTES: usize = 0x7fff_0000;
/// Upper bound on mesh vertex, face, or half-edge counts addressable inside packed `u32` DSU/half-edge entries.
pub const MAX_INDEXABLE_ELEMENTS: usize = (i32::MAX as usize) / 2;

/// Checked `u32` length for the single contiguous half-edge buffer `[offsets | parent | he_flat]`.
#[cfg_attr(not(target_arch = "wasm32"), cold)]
pub fn checked_half_edge_buffer_u32_len(
    verts: usize,
    faces: usize,
    half_edges: usize,
) -> Result<usize, String> {
    if verts > MAX_INDEXABLE_ELEMENTS
        || faces > MAX_INDEXABLE_ELEMENTS
        || half_edges > MAX_INDEXABLE_ELEMENTS
    {
        return Err(format!(
            "mesh exceeds half-edge index limit ({MAX_INDEXABLE_ELEMENTS}): V={verts} F={faces} HE={half_edges}"
        ));
    }
    let off_len = verts
        .checked_add(1)
        .ok_or_else(|| "half-edge offset count overflow".to_string())?;
    let he_u32 = half_edges
        .checked_mul(2)
        .ok_or_else(|| "half-edge buffer length overflow".to_string())?;
    let total_u32 = off_len
        .checked_add(faces)
        .and_then(|s| s.checked_add(he_u32))
        .ok_or_else(|| "single-buffer half-edge size overflow".to_string())?;
    let bytes = total_u32
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| "single-buffer half-edge byte size overflow".to_string())?;
    if bytes > MAX_HALF_EDGE_BUFFER_BYTES || bytes > isize::MAX as usize {
        return Err(format!(
            "half-edge validation buffer requires {bytes} bytes, exceeding safety limit ({MAX_HALF_EDGE_BUFFER_BYTES} bytes)"
        ));
    }
    Ok(total_u32)
}

#[inline]
pub(crate) fn dsu_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let gp = parent[parent[x as usize] as usize];
        parent[x as usize] = gp;
        x = gp;
    }
    x
}

#[inline]
pub(crate) fn dsu_union(parent: &mut [u32], a: u32, b: u32) {
    let ra = dsu_find(parent, a);
    let rb = dsu_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb as usize] = ra;
        } else {
            parent[ra as usize] = rb;
        }
    }
}

#[inline]
fn sort_he_bucket(bucket: &mut [u32]) {
    let n = bucket.len() / 2;
    if n <= 1 {
        return;
    }
    if n <= 32 {
        for i in 1..n {
            let kv = bucket[i * 2];
            let kd = bucket[i * 2 + 1];
            let mut j = i;
            while j > 0 {
                let pv = bucket[(j - 1) * 2];
                let pd = bucket[(j - 1) * 2 + 1];
                if pv > kv || (pv == kv && pd > kd) {
                    bucket[j * 2] = pv;
                    bucket[j * 2 + 1] = pd;
                    j -= 1;
                } else {
                    break;
                }
            }
            bucket[j * 2] = kv;
            bucket[j * 2 + 1] = kd;
        }
        return;
    }
    // Deterministic in-place heapsort for high-valence vertices (zero extra heap allocation).
    let less = |b: &[u32], i: usize, j: usize| -> bool {
        let vi = b[i * 2];
        let vj = b[j * 2];
        vi < vj || (vi == vj && b[i * 2 + 1] < b[j * 2 + 1])
    };
    let sift = |b: &mut [u32], mut root: usize, end: usize| {
        loop {
            let child = root * 2 + 1;
            if child >= end {
                break;
            }
            let mut swap_i = root;
            if less(b, swap_i, child) {
                swap_i = child;
            }
            if child + 1 < end && less(b, swap_i, child + 1) {
                swap_i = child + 1;
            }
            if swap_i == root {
                break;
            }
            b.swap(root * 2, swap_i * 2);
            b.swap(root * 2 + 1, swap_i * 2 + 1);
            root = swap_i;
        }
    };
    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift(bucket, start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        bucket.swap(0, end * 2);
        bucket.swap(1, end * 2 + 1);
        sift(bucket, 0, end);
    }
}

/// Build the single flat contiguous half-edge CSR buffer:
/// `[0..verts+1] = bucket offsets`, `[verts+1..verts+1+faces] = DSU parents`,
/// `[verts+1+faces..] = packed (max_v, (face_idx << 1) | dir_bit)` pairs.
fn build_single_buffer_half_edges(mesh: &PolyMesh) -> Result<(Vec<u32>, usize), String> {
    let verts = mesh.verts.len();
    let faces = mesh.faces.len();
    let mut he_count = 0usize;
    for f in &mesh.faces {
        let fv = &f.verts;
        let n = fv.len();
        for i in 0..n {
            let u = fv[i];
            let v = fv[(i + 1) % n];
            if u != v && u < verts && v < verts {
                he_count = he_count
                    .checked_add(1)
                    .ok_or_else(|| "half-edge count overflow".to_string())?;
            }
        }
    }
    let total_u32 = checked_half_edge_buffer_u32_len(verts, faces, he_count)?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(total_u32)
        .map_err(|e| format!("half-edge buffer allocation failed ({total_u32} u32s): {e}"))?;
    buf.resize(total_u32, 0u32);

    let off_end = verts + 1;
    let par_end = off_end + faces;
    for f in &mesh.faces {
        let fv = &f.verts;
        let n = fv.len();
        for i in 0..n {
            let u = fv[i];
            let v = fv[(i + 1) % n];
            if u != v && u < verts && v < verts {
                let lo = u.min(v);
                buf[lo + 1] += 1;
            }
        }
    }
    let mut acc = 0u32;
    for u in 0..verts {
        acc += buf[u + 1];
        buf[u + 1] = acc;
    }
    for fi in 0..faces {
        buf[off_end + fi] = fi as u32;
    }
    for (fi, f) in mesh.faces.iter().enumerate() {
        let fv = &f.verts;
        let n = fv.len();
        let fi_shift = (fi as u32) << 1;
        for i in 0..n {
            let u = fv[i];
            let v = fv[(i + 1) % n];
            if u != v && u < verts && v < verts {
                let (lo, hi, dir) = if u < v { (u, v as u32, 1u32) } else { (v, u as u32, 0u32) };
                let slot = buf[lo] as usize;
                buf[lo] = (slot + 1) as u32;
                let base = par_end + slot * 2;
                buf[base] = hi;
                buf[base + 1] = fi_shift | dir;
            }
        }
    }
    Ok((buf, he_count))
}

/// Partition mesh faces into connected shell components via single-buffer CSR edge Union-Find.
pub(crate) fn face_components(mesh: &PolyMesh) -> (usize, Vec<u32>) {
    let n_faces = mesh.faces.len();
    if n_faces == 0 {
        return (0, Vec::new());
    }
    let verts = mesh.verts.len();
    let Ok((mut buf, _)) = build_single_buffer_half_edges(mesh) else {
        return (n_faces, (0..n_faces as u32).collect());
    };
    let off_end = verts + 1;
    let par_end = off_end + n_faces;
    let (head, he_flat) = buf.split_at_mut(par_end);
    let (offsets, parent) = head.split_at_mut(off_end);

    let mut start = 0usize;
    for u in 0..verts {
        let end = offsets[u] as usize;
        if end > start {
            let bucket = &mut he_flat[start * 2..end * 2];
            sort_he_bucket(bucket);
            let m = end - start;
            let mut i = 0;
            while i < m {
                let v = bucket[i * 2];
                let f0 = bucket[i * 2 + 1] >> 1;
                let mut j = i + 1;
                while j < m && bucket[j * 2] == v {
                    dsu_union(parent, f0, bucket[j * 2 + 1] >> 1);
                    j += 1;
                }
                i = j;
            }
            start = end;
        }
    }

    let mut root_to_cid = vec![u32::MAX; n_faces];
    let mut face_comp = vec![0u32; n_faces];
    let mut nc = 0u32;
    for fi in 0..n_faces {
        let r = dsu_find(parent, fi as u32) as usize;
        let cid = if root_to_cid[r] == u32::MAX {
            let id = nc;
            root_to_cid[r] = id;
            nc += 1;
            id
        } else {
            root_to_cid[r]
        };
        face_comp[fi] = cid;
    }
    (nc as usize, face_comp)
}

#[derive(Clone, Copy)]
struct EdgeKey3D {
    lo: [f64; 3],
    hi: [f64; 3],
    mid: [f64; 3],
}

#[inline]
fn cmp_pt3(a: &[f64; 3], b: &[f64; 3]) -> std::cmp::Ordering {
    a[0].total_cmp(&b[0])
        .then_with(|| a[1].total_cmp(&b[1]))
        .then_with(|| a[2].total_cmp(&b[2]))
}

#[inline(never)]
fn update_best_edge(slot: &mut Option<EdgeKey3D>, pa: Vec3, pb: Vec3) {
    let a = [
        crate::det_math::canon_f64(pa.x),
        crate::det_math::canon_f64(pa.y),
        crate::det_math::canon_f64(pa.z),
    ];
    let b = [
        crate::det_math::canon_f64(pb.x),
        crate::det_math::canon_f64(pb.y),
        crate::det_math::canon_f64(pb.z),
    ];
    let (lo, hi) = if cmp_pt3(&a, &b).is_le() { (a, b) } else { (b, a) };
    let mid = [
        crate::det_math::canon_f64(0.5 * (a[0] + b[0])),
        crate::det_math::canon_f64(0.5 * (a[1] + b[1])),
        crate::det_math::canon_f64(0.5 * (a[2] + b[2])),
    ];
    let replace = match *slot {
        None => true,
        Some(prev) => cmp_pt3(&lo, &prev.lo).then_with(|| cmp_pt3(&hi, &prev.hi)).is_lt(),
    };
    if replace {
        *slot = Some(EdgeKey3D { lo, hi, mid });
    }
}

#[inline]
fn fmt_open_coord(v: f64) -> String {
    let av = v.abs();
    if v == 0.0 || av >= 1e-2 {
        format!("{v:.3}")
    } else {
        format!("{v:.4e}")
    }
}

/// Ray-parity inside test against a single closed component's faces (used only for rare multi-component negative-volume checks).
fn point_inside_component(mesh: &PolyMesh, face_comp: &[u32], target_cid: u32, p: Vec3) -> bool {
    const RAY: Vec3 = Vec3 { x: 0.7310552815, y: 0.5178911243, z: 0.4442371891 };
    let mut hits = 0u32;
    let mut wn = 0.0f64;
    let mut grazing = false;
    for (fi, f) in mesh.faces.iter().enumerate() {
        if face_comp[fi] != target_cid {
            continue;
        }
        let _ = f;
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let v0 = mesh.verts[ia];
            let v1 = mesh.verts[ib];
            let v2 = mesh.verts[ic];
            let a = v0 - p;
            let b = v1 - p;
            let c = v2 - p;
            let la = a.len();
            let lb = b.len();
            let lc = c.len();
            let det = a.dot(b.cross(c));
            let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
            wn += 2.0 * crate::det_math::atan2(det, denom);

            if !grazing {
                let e1 = v1 - v0;
                let e2 = v2 - v0;
                let h = RAY.cross(e2);
                let det_r = e1.dot(h);
                if det_r.abs() < 1e-12 {
                    continue;
                }
                let inv = 1.0 / det_r;
                let s = p - v0;
                let u = inv * s.dot(h);
                if u < -1e-6 || u > 1.0 + 1e-6 {
                    continue;
                }
                let q = s.cross(e1);
                let v = inv * RAY.dot(q);
                if v < -1e-6 || u + v > 1.0 + 1e-6 {
                    continue;
                }
                let t = inv * e2.dot(q);
                if t > 1e-6 && u > 1e-6 && v > 1e-6 && u + v < 1.0 - 1e-6 {
                    hits += 1;
                } else if t > -1e-6 {
                    grazing = true;
                }
            }
        }
    }
    if !grazing {
        (hits & 1) == 1
    } else {
        (wn / (4.0 * std::f64::consts::PI)).abs() > 0.5
    }
}

#[cfg_attr(not(target_arch = "wasm32"), cold)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn has_uncontained_negative_component(
    mesh: &PolyMesh,
    parent: &[u32],
    components: usize,
    comp_leak: &[bool],
    comp_vol6: &[f64],
    comp_bb: &[Aabb],
    comp_sample: &[Option<Vec3>],
    best_seam_edge: &mut Option<EdgeKey3D>,
) -> bool {
    for c in 0..components {
        if comp_leak[c] || comp_vol6[c] > 0.0 {
            continue;
        }
        let enclosed = if comp_vol6[c] < 0.0 {
            if let Some(p) = comp_sample[c] {
                let cbb = comp_bb[c];
                let mut depth = 0i32;
                for o in 0..components {
                    if o == c || comp_leak[o] {
                        continue;
                    }
                    if comp_vol6[o].abs() <= comp_vol6[c].abs() {
                        continue;
                    }
                    if comp_bb[o].min.x <= cbb.min.x + 1e-6
                        && comp_bb[o].max.x >= cbb.max.x - 1e-6
                        && comp_bb[o].min.y <= cbb.min.y + 1e-6
                        && comp_bb[o].max.y >= cbb.max.y - 1e-6
                        && comp_bb[o].min.z <= cbb.min.z + 1e-6
                        && comp_bb[o].max.z >= cbb.max.z - 1e-6
                        && point_inside_component(mesh, parent, o as u32, p)
                    {
                        depth += if comp_vol6[o] > 0.0 { 1 } else { -1 };
                    }
                }
                depth == 1
            } else {
                false
            }
        } else {
            false
        };
        if !enclosed {
            if best_seam_edge.is_none() {
                if let Some(p) = comp_sample[c] {
                    update_best_edge(best_seam_edge, p, p);
                }
            }
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshInvariants {
    pub verts: usize,
    pub edges: usize,
    pub faces: usize,
    pub tris: usize,
    pub euler: i64,
    pub genus: i64,
    pub watertight: bool,
    pub consistent_winding: bool,
    pub non_manifold_edges: usize,
    pub boundary_edges: usize,
    pub degenerate_faces: usize,
    pub nan_verts: usize,
    pub components: usize,
    pub signed_volume: f64,
    pub volume: f64,
    #[serde(default)]
    pub surface_area: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_at: Option<[f64; 3]>,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub size: [f64; 3],
    pub tags: BTreeMap<String, usize>,
}

impl MeshInvariants {
    /// Single-buffer contiguous CSR half-edge invariant computation with Union-Find components,
    /// per-component Euler genus, leak coordinate `open_at`, and closed-shell orientation checks.
    pub fn compute(mesh: &PolyMesh) -> Self {
        let verts = mesh.verts.len();
        let faces = mesh.faces.len();
        let mut nan_verts = 0usize;
        let mut bb = Aabb::empty();
        for &v in &mesh.verts {
            if !v.is_finite() {
                nan_verts += 1;
            }
            bb.include(v);
        }

        let diag_sq = if bb.is_valid() { bb.size().len_sq() } else { 0.0 };
        let area_tol = (1e-14 * diag_sq).min(1e-12).max(1e-30);
        let (bmin, bmax, sz) = if bb.is_valid() {
            (bb.min.to_array(), bb.max.to_array(), bb.size().to_array())
        } else {
            (Vec3::ZERO.to_array(), Vec3::ZERO.to_array(), Vec3::ZERO.to_array())
        };

        let (mut buf, _) = match build_single_buffer_half_edges(mesh) {
            Ok(res) => res,
            Err(_) => {
                let mut tris = 0usize;
                let mut vol6 = 0.0f64;
                let mut surface_area = 0.0f64;
                let mut degenerate_faces = 0usize;
                let fallback_origin = if bb.is_valid() { bb.center() } else { Vec3::ZERO };
                for (fi, f) in mesh.faces.iter().enumerate() {
                    let fv = &f.verts;
                    let n = fv.len();
                    if n >= 3 && fv.iter().all(|&vi| vi < verts) {
                        tris += n - 2;
                        let mut av = Vec3::ZERO;
                        for [a, b, c] in mesh.triangulate_face(fi) {
                            let (v0, v1, v2) = (
                                mesh.verts[a] - fallback_origin,
                                mesh.verts[b] - fallback_origin,
                                mesh.verts[c] - fallback_origin,
                            );
                            av = av + (v1 - v0).cross(v2 - v0);
                            vol6 += v0.dot(v1.cross(v2));
                        }
                        let fa = 0.5 * av.len();
                        surface_area += fa;
                        if fa < area_tol {
                            degenerate_faces += 1;
                        }
                    } else {
                        degenerate_faces += 1;
                    }
                }
                return Self {
                    verts,
                    edges: 0,
                    faces,
                    tris,
                    euler: (verts as i64) - (faces as i64),
                    genus: 0,
                    watertight: false,
                    consistent_winding: false,
                    non_manifold_edges: 0,
                    boundary_edges: 0,
                    degenerate_faces,
                    nan_verts,
                    components: usize::from(faces > 0),
                    signed_volume: vol6 / 6.0,
                    volume: (vol6 / 6.0).abs(),
                    surface_area,
                    open_at: None,
                    bbox_min: bmin,
                    bbox_max: bmax,
                    size: sz,
                    tags: mesh.tag_histogram(),
                };
            }
        };

        let off_end = verts + 1;
        let par_end = off_end + faces;
        let (head, he_flat) = buf.split_at_mut(par_end);
        let (offsets, parent) = head.split_at_mut(off_end);

        let mut edges = 0usize;
        let mut boundary_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        let mut consistent_winding = !mesh.inverted_shell;
        let mut best_open_edge: Option<EdgeKey3D> = None;
        let mut best_seam_edge: Option<EdgeKey3D> = None;

        let mut start = 0usize;
        for u in 0..verts {
            let end = offsets[u] as usize;
            if end > start {
                let bucket = &mut he_flat[start * 2..end * 2];
                sort_he_bucket(bucket);
                let m = end - start;
                let mut i = 0;
                while i < m {
                    let v = bucket[i * 2];
                    let fd0 = bucket[i * 2 + 1];
                    let f0 = fd0 >> 1;
                    let d0 = fd0 & 1;
                    let mut j = i + 1;
                    let mut same_dir = false;
                    while j < m && bucket[j * 2] == v {
                        let fdj = bucket[j * 2 + 1];
                        if (fdj & 1) == d0 {
                            same_dir = true;
                        }
                        dsu_union(parent, f0, fdj >> 1);
                        j += 1;
                    }
                    edges += 1;
                    let run = j - i;
                    if run == 1 {
                        boundary_edges += 1;
                        update_best_edge(&mut best_open_edge, mesh.verts[u], mesh.verts[v as usize]);
                    } else if run == 2 {
                        if same_dir {
                            consistent_winding = false;
                            update_best_edge(&mut best_seam_edge, mesh.verts[u], mesh.verts[v as usize]);
                        }
                    } else {
                        non_manifold_edges += 1;
                        consistent_winding = false;
                        update_best_edge(&mut best_open_edge, mesh.verts[u], mesh.verts[v as usize]);
                    }
                    i = j;
                }
                start = end;
            }
        }

        // Collapse DSU parents in-place to compact component IDs `0..components`.
        let mut components = 0usize;
        let mut comp_id_map: Vec<u32> = Vec::new();
        if faces > 0 {
            comp_id_map.resize(faces, u32::MAX);
            for fi in 0..faces {
                let r = dsu_find(parent, fi as u32);
                parent[fi] = r;
                let ru = r as usize;
                if comp_id_map[ru] == u32::MAX {
                    comp_id_map[ru] = components as u32;
                    components += 1;
                }
            }
            for fi in 0..faces {
                parent[fi] = comp_id_map[parent[fi] as usize];
            }
        }
        drop(comp_id_map);

        let mut comp_verts = vec![0usize; components];
        let mut comp_faces = vec![0usize; components];
        let mut comp_he = vec![0usize; components];
        let mut comp_leak = vec![false; components];
        let mut comp_vol6 = vec![0.0f64; components];
        let mut comp_bb = vec![Aabb::empty(); components];
        let mut comp_sample: Vec<Option<Vec3>> = if components > 1 {
            vec![None; components]
        } else {
            Vec::new()
        };
        let mut shared_verts: Vec<u64> = Vec::new();

        if components > 1 {
            let mut prev_end = 0usize;
            for u in 0..verts {
                let end = offsets[u] as usize;
                if end > prev_end {
                    let bucket = &he_flat[prev_end * 2..end * 2];
                    let m = end - prev_end;
                    let mut i = 0;
                    while i < m {
                        let v = bucket[i * 2];
                        let mut j = i + 1;
                        let mut same_dir = false;
                        let d0 = bucket[i * 2 + 1] & 1;
                        while j < m && bucket[j * 2] == v {
                            if (bucket[j * 2 + 1] & 1) == d0 {
                                same_dir = true;
                            }
                            j += 1;
                        }
                        if (j - i) != 2 || same_dir {
                            for k in i..j {
                                let fi = (bucket[k * 2 + 1] >> 1) as usize;
                                comp_leak[parent[fi] as usize] = true;
                            }
                        }
                        i = j;
                    }
                    prev_end = end;
                }
            }
        } else if components == 1 {
            comp_faces[0] = faces;
            comp_bb[0] = bb;
            comp_leak[0] = boundary_edges > 0 || non_manifold_edges > 0 || !consistent_winding;
        }

        // Single pass over faces for geometry invariants + per-component Euler/volume stats.
        offsets[..verts].fill(u32::MAX);
        let mut degenerate_faces = 0usize;
        let mut tris = 0usize;
        let mut vol6 = 0.0f64;
        let mut surface_area = 0.0f64;
        let mut comp_anchor: Vec<Option<Vec3>> = vec![None; components];
        let global_anchor = if bb.is_valid() { bb.center() } else { Vec3::ZERO };
        for (fi, f) in mesh.faces.iter().enumerate() {
            let fv = &f.verts;
            let n = fv.len();
            let cid = if components > 0 { parent[fi] } else { 0 };
            let c = cid as usize;
            if components > 1 {
                comp_faces[c] += 1;
            }
            if n >= 3 && fv.iter().all(|&vi| vi < verts) {
                tris += n - 2;
                let v0 = mesh.verts[fv[0]];
                let c_ref = if components > 0 {
                    *comp_anchor[c].get_or_insert(v0)
                } else {
                    global_anchor
                };
                let mut area_vec = Vec3::ZERO;
                let mut f_vol6 = 0.0f64;
                if n == 3 {
                    let v1 = mesh.verts[fv[1]];
                    let v2 = mesh.verts[fv[2]];
                    area_vec = (v1 - v0).cross(v2 - v0);
                    let r0 = v0 - c_ref;
                    let r1 = v1 - c_ref;
                    let r2 = v2 - c_ref;
                    f_vol6 = r0.dot(r1.cross(r2));
                    vol6 += (v0 - global_anchor).dot((v1 - global_anchor).cross(v2 - global_anchor));
                } else if n == 4 {
                    let v1 = mesh.verts[fv[1]];
                    let v2 = mesh.verts[fv[2]];
                    let v3 = mesh.verts[fv[3]];
                    area_vec = (v1 - v0).cross(v2 - v0) + (v2 - v0).cross(v3 - v0);
                    let r0 = v0 - c_ref;
                    let r1 = v1 - c_ref;
                    let r2 = v2 - c_ref;
                    let r3 = v3 - c_ref;
                    let g0 = v0 - global_anchor;
                    let g1 = v1 - global_anchor;
                    let g2 = v2 - global_anchor;
                    let g3 = v3 - global_anchor;
                    if (v0 - v2).len_sq() <= (v1 - v3).len_sq() {
                        f_vol6 = r0.dot(r1.cross(r2)) + r0.dot(r2.cross(r3));
                        vol6 += g0.dot(g1.cross(g2)) + g0.dot(g2.cross(g3));
                    } else {
                        f_vol6 = r1.dot(r2.cross(r3)) + r1.dot(r3.cross(r0));
                        vol6 += g1.dot(g2.cross(g3)) + g1.dot(g3.cross(g0));
                    }
                } else {
                    for k in 1..(n - 1) {
                        area_vec = area_vec + (mesh.verts[fv[k]] - v0).cross(mesh.verts[fv[k + 1]] - v0);
                    }
                    for [a, b, cv] in mesh.triangulate_face(fi) {
                        let r0 = mesh.verts[a] - c_ref;
                        let r1 = mesh.verts[b] - c_ref;
                        let r2 = mesh.verts[cv] - c_ref;
                        f_vol6 += r0.dot(r1.cross(r2));
                        vol6 += (mesh.verts[a] - global_anchor)
                            .dot((mesh.verts[b] - global_anchor).cross(mesh.verts[cv] - global_anchor));
                    }
                }
                let f_area = 0.5 * area_vec.len();
                surface_area += f_area;
                if f_area < area_tol {
                    degenerate_faces += 1;
                }
                if components > 1 {
                    comp_vol6[c] += f_vol6;
                    if comp_sample[c].is_none() {
                        comp_sample[c] = Some(v0);
                    }
                    for &vi in fv {
                        comp_bb[c].include(mesh.verts[vi]);
                    }
                } else if components == 1 {
                    comp_vol6[0] += f_vol6;
                }
            } else {
                degenerate_faces += 1;
            }
            if components > 0 {
                for i in 0..n {
                    let u = fv[i];
                    let v = fv[(i + 1) % n];
                    if u < verts {
                        let cur = offsets[u];
                        if cur == u32::MAX {
                            offsets[u] = cid;
                            comp_verts[c] += 1;
                        } else if components > 1 && cur != cid {
                            shared_verts.push(((cid as u64) << 32) | (u as u64));
                        }
                    }
                    if u != v && u < verts && v < verts {
                        comp_he[c] += 1;
                    }
                }
            }
        }
        if components == 1 {
            vol6 = comp_vol6[0];
        } else if components > 1 {
            // Sum per-component centroid-shifted volumes so widely separated components stay exact.
            let mut has_leak = false;
            for c in 0..components {
                if comp_leak[c] {
                    has_leak = true;
                    break;
                }
            }
            if !has_leak {
                vol6 = comp_vol6.iter().sum();
            }
            if !shared_verts.is_empty() {
                crate::det_math::sort_u64_slice(&mut shared_verts);
                shared_verts.dedup();
                for key in shared_verts {
                    comp_verts[(key >> 32) as usize] += 1;
                }
            }
            if boundary_edges == 0
                && non_manifold_edges == 0
                && consistent_winding
                && has_uncontained_negative_component(
                    mesh,
                    parent,
                    components,
                    &comp_leak,
                    &comp_vol6,
                    &comp_bb,
                    &comp_sample,
                    &mut best_seam_edge,
                )
            {
                consistent_winding = false;
            }
        }

        let euler = (verts as i64) - (edges as i64) + (faces as i64);
        let signed_volume = vol6 / 6.0;
        let watertight = faces > 0
            && boundary_edges == 0
            && non_manifold_edges == 0
            && nan_verts == 0
            && consistent_winding;
        let genus = if watertight {
            let mut g_sum = 0i64;
            for c in 0..components {
                if !comp_leak[c] {
                    let e_c = (comp_he[c] / 2) as i64;
                    let chi_c = (comp_verts[c] as i64) - e_c + (comp_faces[c] as i64);
                    g_sum += (1 - chi_c / 2).max(0);
                }
            }
            g_sum
        } else {
            0
        };
        let open_at = if boundary_edges > 0 || non_manifold_edges > 0 {
            best_open_edge.map(|e| e.mid)
        } else if !consistent_winding {
            best_seam_edge.map(|e| e.mid)
        } else {
            None
        };

        Self {
            verts,
            edges,
            faces,
            tris,
            euler,
            genus,
            watertight,
            consistent_winding,
            non_manifold_edges,
            boundary_edges,
            degenerate_faces,
            nan_verts,
            components,
            signed_volume,
            volume: signed_volume.abs(),
            surface_area,
            open_at,
            bbox_min: bmin,
            bbox_max: bmax,
            size: sz,
            tags: mesh.tag_histogram(),
        }
    }

    /// Scale-invariant check for zero or collapsed/sliver volume across arbitrary length units
    /// (`volume / surface_area^1.5 <= 1e-9` or `mean thickness <= 1e-9 * bbox_diag`).
    pub fn has_negligible_volume(&self) -> bool {
        if !(self.signed_volume.is_finite() && self.signed_volume > 0.0) {
            return true;
        }
        let diag = (self.size[0] * self.size[0] + self.size[1] * self.size[1] + self.size[2] * self.size[2]).sqrt();
        if !(diag.is_finite() && diag > 0.0 && self.surface_area.is_finite() && self.surface_area > 0.0) {
            return true;
        }
        let area_1_5 = self.surface_area * self.surface_area.sqrt();
        if !(area_1_5.is_finite() && area_1_5 > 0.0) {
            return true;
        }
        let iso_ratio = self.volume / area_1_5;
        if !iso_ratio.is_finite() || iso_ratio <= 1e-9 {
            return true;
        }
        self.volume <= 1e-9 * self.surface_area * diag
    }

    pub fn is_valid_solid(&self) -> bool {
        self.watertight
            && self.consistent_winding
            && self.non_manifold_edges == 0
            && self.nan_verts == 0
            && !self.has_negligible_volume()
    }

    #[cfg_attr(not(target_arch = "wasm32"), cold)]
    pub fn summary_line(&self, name: &str) -> String {
        let wt = if self.watertight && self.consistent_winding {
            "ok"
        } else {
            "BAD"
        };
        let mut s = format!(
            "- {name}: V={} F={} WT={wt} NM={} B={} g={} vol={:.3} bbox=[{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}] size=[{:.2},{:.2},{:.2}]",
            self.verts,
            self.faces,
            self.non_manifold_edges,
            self.boundary_edges,
            self.genus,
            self.volume,
            self.bbox_min[0],
            self.bbox_min[1],
            self.bbox_min[2],
            self.bbox_max[0],
            self.bbox_max[1],
            self.bbox_max[2],
            self.size[0],
            self.size[1],
            self.size[2],
        );
        if let Some([ox, oy, oz]) = self.open_at {
            s.push_str(&format!(
                " open_at=[{},{},{}]",
                fmt_open_coord(ox),
                fmt_open_coord(oy),
                fmt_open_coord(oz)
            ));
        }
        if !self.tags.is_empty() {
            let tag_str: Vec<String> = self
                .tags
                .iter()
                .take(8)
                .map(|(k, v)| format!("{k}({v})"))
                .collect();
            s.push_str(&format!("\n  tags: {}", tag_str.join(" ")));
        }
        s
    }
}

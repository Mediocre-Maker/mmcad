//! Intent-graded verification profiles (`manufacture | asset | scene`) and
//! deterministic differential baseline canonicalization / regression checking.

use mmcad_core::det_math::canon_f64;
use mmcad_core::dfm::{
    contains_ascii_ci, intent_allows_interference, meshes_strictly_interpenetrate,
    min_vertical_support_gap,
};
use mmcad_core::math::{Aabb, Vec3};
use mmcad_core::{DfmIssue, LengthUnit, MeshInvariants, PolyMesh, PrintCheckReport};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VerifyIntent {
    #[default]
    Manufacture,
    Asset,
    Scene,
}

impl VerifyIntent {
    #[cold]
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "manufacture" | "mfg" | "cad" | "print" => Ok(Self::Manufacture),
            "asset" | "game" | "mesh" => Ok(Self::Asset),
            "scene" | "assembly" | "layout" => Ok(Self::Scene),
            other => Err(format!(
                "unknown verification intent '{other}' (expected: manufacture, asset, scene)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Manufacture => "manufacture",
            Self::Asset => "asset",
            Self::Scene => "scene",
        }
    }
}

#[cold]
pub fn map_u64(m: &mut Map<String, Value>, kv: &[(&str, usize)]) {
    for &(k, v) in kv {
        m.insert(k.to_string(), Value::from(v as u64));
    }
}

#[cold]
pub fn map_f64(m: &mut Map<String, Value>, kv: &[(&str, f64)]) {
    for &(k, v) in kv {
        m.insert(k.to_string(), Value::from(v));
    }
}

#[cold]
pub fn map_bool(m: &mut Map<String, Value>, kv: &[(&str, bool)]) {
    for &(k, v) in kv {
        m.insert(k.to_string(), Value::from(v));
    }
}

#[cold]
pub fn map_str(m: &mut Map<String, Value>, kv: &[(&str, &str)]) {
    for &(k, v) in kv {
        m.insert(k.to_string(), Value::from(v));
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PartMetrics {
    pub tris: usize,
    pub verts: usize,
    pub boundary_edges: usize,
    pub open_crack_edges: usize,
    pub thin_shell_open_edges: usize,
    pub crease_hard_edges: usize,
    pub non_manifold_edges: usize,
    pub non_manifold_vertices: usize,
    pub inconsistent_winding_edges: usize,
    pub degenerate_faces: usize,
    pub nan_verts: usize,
    pub flipped_uv_islands: usize,
    pub mean_uv_stretch: f64,
    pub max_uv_stretch: f64,
    pub texel_density_ratio: f64,
    pub has_uvs: bool,
    pub floating_gap_mm: f64,
}

#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub pass: bool,
    pub intent: VerifyIntent,
    pub unit: LengthUnit,
    pub max_tris: Option<usize>,
    pub total_tris: usize,
    pub total_parts: usize,
    pub crease_hard_edges: usize,
    pub open_crack_edges: usize,
    pub thin_shell_open_edges: usize,
    pub non_manifold_edges: usize,
    pub non_manifold_vertices: usize,
    pub inconsistent_winding_edges: usize,
    pub degenerate_faces: usize,
    pub nan_verts: usize,
    pub has_uvs: bool,
    pub uv_islands: usize,
    pub flipped_uv_islands: usize,
    pub mean_uv_stretch: f64,
    pub max_uv_stretch: f64,
    pub texel_density_ratio: f64,
    pub floating_parts: usize,
    pub max_floating_gap_mm: f64,
    pub interpenetrating_pairs: usize,
    pub suppressed_interferences: Vec<String>,
    pub part_names: Vec<String>,
    pub part_metrics: Vec<PartMetrics>,
    pub part_loops: Vec<Value>,
    pub errors: Vec<DfmIssue>,
    pub warnings: Vec<DfmIssue>,
}

impl VerifyReport {
    #[cold]
    #[inline(never)]
    pub fn to_json_value(&self) -> Value {
        let mut parts_map = Map::new();
        for i in 0..self.part_names.len() {
            let pm = &self.part_metrics[i];
            let mut m = part_u64_map(pm, true);
            map_f64(
                &mut m,
                &[
                    ("mean_uv_stretch", round3(pm.mean_uv_stretch)),
                    ("max_uv_stretch", round3(pm.max_uv_stretch)),
                    ("texel_density_ratio", round3(pm.texel_density_ratio)),
                    ("floating_gap_mm", round3(pm.floating_gap_mm)),
                ],
            );
            parts_map.insert(self.part_names[i].clone(), Value::Object(m));
        }

        let mut uv_m = Map::new();
        map_bool(&mut uv_m, &[("present", self.has_uvs)]);
        map_u64(&mut uv_m, &[("islands", self.uv_islands), ("flipped_islands", self.flipped_uv_islands)]);
        map_f64(
            &mut uv_m,
            &[
                ("mean_stretch", round3(self.mean_uv_stretch)),
                ("max_stretch", round3(self.max_uv_stretch)),
                ("texel_density_ratio", round3(self.texel_density_ratio)),
            ],
        );

        let mut sc_m = Map::new();
        map_u64(
            &mut sc_m,
            &[
                ("floating_parts", self.floating_parts),
                ("interpenetrating_pairs", self.interpenetrating_pairs),
            ],
        );
        map_f64(&mut sc_m, &[("max_floating_gap_mm", round3(self.max_floating_gap_mm))]);
        sc_m.insert(
            "suppressed_interferences".into(),
            serde_json::to_value(&self.suppressed_interferences).unwrap_or(Value::Null),
        );

        let mut root = Map::new();
        map_bool(&mut root, &[("pass", self.pass)]);
        map_str(&mut root, &[("intent", self.intent.as_str()), ("unit", self.unit.as_str())]);
        map_u64(
            &mut root,
            &[
                ("total_parts", self.total_parts),
                ("total_tris", self.total_tris),
                ("crease_hard_edges", self.crease_hard_edges),
                ("open_crack_edges", self.open_crack_edges),
                ("thin_shell_open_edges", self.thin_shell_open_edges),
                ("non_manifold_edges", self.non_manifold_edges),
                ("non_manifold_vertices", self.non_manifold_vertices),
                ("inconsistent_winding_edges", self.inconsistent_winding_edges),
                ("degenerate_faces", self.degenerate_faces),
                ("nan_verts", self.nan_verts),
            ],
        );
        root.insert("max_tris".into(), self.max_tris.map_or(Value::Null, |n| Value::from(n as u64)));
        root.insert("uv".into(), Value::Object(uv_m));
        root.insert("scene".into(), Value::Object(sc_m));
        root.insert("parts".into(), Value::Object(parts_map));
        root.insert("errors".into(), serde_json::to_value(&self.errors).unwrap_or(Value::Null));
        root.insert("warnings".into(), serde_json::to_value(&self.warnings).unwrap_or(Value::Null));
        Value::Object(root)
    }

    #[cold]
    #[inline(never)]
    pub fn summary_text(&self) -> String {
        let verdict = if self.pass { "PASS" } else { "FAIL" };
        let mut lines = Vec::new();
        lines.push(format!(
            "VERIFY [{} | intent={}] parts={} tris={} crease={} cracks={} thin_open={} NM={} NMV={} deg={}",
            verdict,
            self.intent.as_str(),
            self.total_parts,
            self.total_tris,
            self.crease_hard_edges,
            self.open_crack_edges,
            self.thin_shell_open_edges,
            self.non_manifold_edges,
            self.non_manifold_vertices,
            self.degenerate_faces,
        ));
        if self.has_uvs {
            lines.push(format!(
                "  uv: islands={} flipped={} mean_stretch={:.2} max_stretch={:.2} density_ratio={:.2}",
                self.uv_islands,
                self.flipped_uv_islands,
                self.mean_uv_stretch,
                self.max_uv_stretch,
                self.texel_density_ratio,
            ));
        }
        if self.intent == VerifyIntent::Scene {
            lines.push(format!(
                "  scene: floating={} (max_gap={:.2}mm) interpenetrations={}",
                self.floating_parts, self.max_floating_gap_mm, self.interpenetrating_pairs,
            ));
        }
        for e in &self.errors {
            lines.push(format!("  ERR [{}]: {}", e.code, e.message));
        }
        for w in &self.warnings {
            lines.push(format!("  WARN [{}]: {}", w.code, w.message));
        }
        lines.join("\n")
    }
}

#[cold]
fn part_u64_map(pm: &PartMetrics, include_verts: bool) -> Map<String, Value> {
    let mut m = Map::new();
    map_u64(
        &mut m,
        &[
            ("tris", pm.tris),
            ("boundary_edges", pm.boundary_edges),
            ("open_crack_edges", pm.open_crack_edges),
            ("thin_shell_open_edges", pm.thin_shell_open_edges),
            ("crease_hard_edges", pm.crease_hard_edges),
            ("non_manifold_edges", pm.non_manifold_edges),
            ("non_manifold_vertices", pm.non_manifold_vertices),
            ("inconsistent_winding_edges", pm.inconsistent_winding_edges),
            ("degenerate_faces", pm.degenerate_faces),
            ("nan_verts", pm.nan_verts),
            ("flipped_uv_islands", pm.flipped_uv_islands),
        ],
    );
    if include_verts {
        m.insert("verts".into(), Value::from(pm.verts as u64));
    }
    m
}

#[cold]
fn round3(v: f64) -> f64 {
    if v.is_finite() {
        canon_f64((v * 1000.0).round() / 1000.0)
    } else {
        0.0
    }
}

#[cold]
fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

#[cold]
fn dsu_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = dsu_find(parent, a);
    let rb = dsu_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

#[cold]
fn text_has_any(s: &str, keys: &[&str]) -> bool {
    keys.iter().any(|k| contains_ascii_ci(s, k))
}

#[cold]
fn is_thin_shell_text(s: &str) -> bool {
    const K: [&str; 16] = [
        "thin_shell", "thin-shell", "open_shell", "open_surface", "foliage", "leaf", "leaves",
        "sheet", "card", "cloth", "ribbon", "billboard", "petal", "canopy", "grass", "fern",
    ];
    text_has_any(s, &K)
}

#[cold]
fn has_floating_intent_text(s: &str) -> bool {
    const K: [&str; 6] = ["floating", "hover", "suspend", "hanging", "levitat", "mounted"];
    text_has_any(s, &K)
}

#[cold]
fn quant_uv(uv: [f32; 2]) -> (i64, i64) {
    ((uv[0] as f64 * 1e4).round() as i64, (uv[1] as f64 * 1e4).round() as i64)
}

#[cold]
#[inline(never)]
fn analyze_part_topology(
    mesh: &PolyMesh,
    scene_intents: &[String],
    to_mm: f64,
    compute_uv: bool,
) -> (PartMetrics, Vec<Value>, Vec<f64>) {
    let mut pm = PartMetrics {
        verts: mesh.verts.len(),
        ..Default::default()
    };
    let mut bb = Aabb::empty();
    for &v in &mesh.verts {
        if v.is_finite() {
            bb.include(v);
        } else {
            pm.nan_verts += 1;
        }
    }
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return (pm, Vec::new(), Vec::new());
    }

    let diag_sq = if bb.is_valid() { bb.size().len_sq() } else { 0.0 };
    let scale = diag_sq.sqrt().max(1e-6);
    let area_tol = (1e-14 * diag_sq).min(1e-12).max(1e-30);
    let weld_tol = (1e-6 * scale).max(1e-9);
    let (wpos, v_to_w) = mesh.welded_position_map(weld_tol);
    let nw = wpos.len();

    let mut tri_w: Vec<usize> = Vec::with_capacity(mesh.faces.len() * 6);
    let mut tri_f: Vec<usize> = Vec::with_capacity(mesh.faces.len() * 8);
    let mut area_tot = 0.0f64;
    let mut has_any_uv = false;

    for (fi, f) in mesh.faces.iter().enumerate() {
        let corners = mesh.triangulate_face_corners(fi);
        if corners.is_empty() {
            pm.degenerate_faces += 1;
            continue;
        }
        if compute_uv && f.uvs.len() == f.verts.len() {
            has_any_uv = true;
        }
        for [ca, cb, cc] in corners {
            let [ra, rb, rc] = [f.verts[ca], f.verts[cb], f.verts[cc]];
            let wa = v_to_w.get(ra).copied().unwrap_or(ra);
            let wb = v_to_w.get(rb).copied().unwrap_or(rb);
            let wc = v_to_w.get(rc).copied().unwrap_or(rc);
            if wa == wb || wb == wc || wc == wa {
                pm.degenerate_faces += 1;
                continue;
            }
            let (pa, pb, pc) = (wpos[wa], wpos[wb], wpos[wc]);
            let f_area = 0.5 * (pb - pa).cross(pc - pa).len();
            if !f_area.is_finite() || f_area < area_tol {
                pm.degenerate_faces += 1;
                continue;
            }
            area_tot += f_area;
            tri_w.extend_from_slice(&[wa, wb, wc]);
            tri_f.extend_from_slice(&[fi, ca, cb, cc]);
        }
    }

    let nt = tri_w.len() / 3;
    pm.tris = nt;
    if nt == 0 {
        return (pm, Vec::new(), Vec::new());
    }

    let corner_normals = if mesh.has_custom_normals() {
        Some(mesh.compute_corner_normals())
    } else {
        None
    };

    let mut parent: Vec<usize> = (0..nt).collect();
    let mut uv_parent: Vec<usize> = (0..nt).collect();
    let mut he_recs: Vec<(u64, usize)> = Vec::with_capacity(nt * 3);
    let mut v_deg = vec![0usize; nw];

    for ti in 0..nt {
        let base = ti * 3;
        for k in 0..3 {
            let u = tri_w[base + k];
            let v = tri_w[base + (k + 1) % 3];
            v_deg[u] += 1;
            let (a, b, dir_bit) = if u < v { (u, v, 1usize) } else { (v, u, 0usize) };
            he_recs.push((((a as u64) << 32) | (b as u64), (ti << 3) | (k << 1) | dir_bit));
        }
    }
    he_recs.sort_unstable();

    // CSR vertex -> incident triangle list (replaces Vec<Vec<u32>> / SmallVec)
    let mut v_off = vec![0usize; nw + 1];
    for i in 0..nw {
        v_off[i + 1] = v_off[i] + v_deg[i];
    }
    let mut v_fill = v_off.clone();
    let mut v_tris = vec![0u32; nt * 3];
    for ti in 0..nt {
        for k in 0..3 {
            let u = tri_w[ti * 3 + k];
            v_tris[v_fill[u]] = ti as u32;
            v_fill[u] += 1;
        }
    }

    let mut tri_nbrs = vec![u32::MAX; nt * 3];
    let mut b_edges: Vec<usize> = Vec::new();
    let mut tri_boundary_cnt = vec![0usize; nt];

    let mut idx = 0usize;
    while idx < he_recs.len() {
        let ek = he_recs[idx].0;
        let mut end = idx + 1;
        while end < he_recs.len() && he_recs[end].0 == ek {
            end += 1;
        }
        let run = end - idx;
        if run == 1 {
            let val = he_recs[idx].1;
            let (ti, k) = (val >> 3, (val >> 1) & 3);
            b_edges.push(tri_w[ti * 3 + k]);
            b_edges.push(tri_w[ti * 3 + (k + 1) % 3]);
            tri_boundary_cnt[ti] += 1;
            pm.boundary_edges += 1;
        } else if run == 2 {
            let v0 = he_recs[idx].1;
            let v1 = he_recs[idx + 1].1;
            let (t0, k0, d0) = (v0 >> 3, (v0 >> 1) & 3, v0 & 1);
            let (t1, k1, d1) = (v1 >> 3, (v1 >> 1) & 3, v1 & 1);
            if d0 == d1 {
                pm.inconsistent_winding_edges += 1;
            } else {
                dsu_union(&mut parent, t0, t1);
                tri_nbrs[t0 * 3 + k0] = t1 as u32;
                tri_nbrs[t1 * 3 + k1] = t0 as u32;

                let (f0, f1) = (t0 * 4, t1 * 4);
                let (fi0, fi1) = (tri_f[f0], tri_f[f1]);
                let (c0a, c0b) = (tri_f[f0 + 1 + k0], tri_f[f0 + 1 + (k0 + 1) % 3]);
                let (c1a, c1b) = (tri_f[f1 + 1 + k1], tri_f[f1 + 1 + (k1 + 1) % 3]);
                let n_split = if let Some(ref cns) = corner_normals {
                    let da = cns[fi0][c0a].dot(cns[fi1][c1b]);
                    let db = cns[fi0][c0b].dot(cns[fi1][c1a]);
                    da < 0.9995 || db < 0.9995
                } else {
                    let (ra0, rb0) = (mesh.faces[fi0].verts[c0a], mesh.faces[fi0].verts[c0b]);
                    let (ra1, rb1) = (mesh.faces[fi1].verts[c1a], mesh.faces[fi1].verts[c1b]);
                    ra0 != rb1 || rb0 != ra1
                };
                if n_split {
                    pm.crease_hard_edges += 1;
                }

                if has_any_uv {
                    let (uvf0, uvf1) = (&mesh.faces[fi0].uvs, &mesh.faces[fi1].uvs);
                    if uvf0.len() == mesh.faces[fi0].verts.len()
                        && uvf1.len() == mesh.faces[fi1].verts.len()
                    {
                        let same_uv = quant_uv(uvf0[c0a]) == quant_uv(uvf1[c1b])
                            && quant_uv(uvf0[c0b]) == quant_uv(uvf1[c1a]);
                        if same_uv {
                            dsu_union(&mut uv_parent, t0, t1);
                        }
                    }
                }
            }
        } else {
            pm.non_manifold_edges += 1;
        }
        idx = end;
    }
    pm.crease_hard_edges = pm.crease_hard_edges.max(mesh.imported_split_edges as usize);

    let mut seen: Vec<u32> = Vec::with_capacity(16);
    let mut stack: Vec<u32> = Vec::with_capacity(16);
    for wv in 0..nw {
        let fan = &v_tris[v_off[wv]..v_off[wv + 1]];
        if fan.len() <= 1 {
            continue;
        }
        seen.clear();
        stack.clear();
        seen.push(fan[0]);
        stack.push(fan[0]);
        while let Some(cur) = stack.pop() {
            let nb_base = (cur as usize) * 3;
            for k in 0..3 {
                let nb = tri_nbrs[nb_base + k];
                if nb != u32::MAX && fan.contains(&nb) && !seen.contains(&nb) {
                    seen.push(nb);
                    stack.push(nb);
                }
            }
        }
        if seen.len() != fan.len() {
            pm.non_manifold_vertices += 1;
        }
    }

    let mut comp_id_of_root = vec![usize::MAX; nt];
    let mut tri_comp = vec![0usize; nt];
    let mut nc = 0usize;
    for ti in 0..nt {
        let r = dsu_find(&mut parent, ti);
        if comp_id_of_root[r] == usize::MAX {
            comp_id_of_root[r] = nc;
            nc += 1;
        }
        tri_comp[ti] = comp_id_of_root[r];
    }

    let part_thin_marked = scene_intents.iter().any(|s| is_thin_shell_text(s))
        || mesh.intents.iter().any(|s| is_thin_shell_text(s));
    let mut comp_thin = vec![part_thin_marked; nc];
    let mut comp_b_cnt = vec![0usize; nc];
    let mut comp_vol6 = vec![0.0f64; nc];
    let mut comp_anchor: Vec<Option<Vec3>> = vec![None; nc];
    let mut comp_bb = vec![Aabb::empty(); nc];

    for ti in 0..nt {
        let cid = tri_comp[ti];
        let (pa, pb, pc) = (wpos[tri_w[ti * 3]], wpos[tri_w[ti * 3 + 1]], wpos[tri_w[ti * 3 + 2]]);
        let o = *comp_anchor[cid].get_or_insert(pa);
        comp_vol6[cid] += (pa - o).dot((pb - o).cross(pc - o));
        comp_b_cnt[cid] += tri_boundary_cnt[ti];
        comp_bb[cid].include(pa);
        comp_bb[cid].include(pb);
        comp_bb[cid].include(pc);
        if !comp_thin[cid] {
            let f = &mesh.faces[tri_f[ti * 4]];
            if f.tags.iter().any(|t| is_thin_shell_text(t))
                || mesh.materials.get(f.mat_id as usize).is_some_and(|m| is_thin_shell_text(&m.name))
            {
                comp_thin[cid] = true;
            }
        }
    }

    for cid in 0..nc {
        if comp_b_cnt[cid] > 0 {
            if comp_thin[cid] {
                pm.thin_shell_open_edges += comp_b_cnt[cid];
            } else {
                pm.open_crack_edges += comp_b_cnt[cid];
            }
        } else if comp_vol6[cid] < -1e-18 {
            let mut encl_pos = 0i32;
            let mut encl_neg = 0i32;
            for o in 0..nc {
                if o != cid
                    && comp_bb[o].min.x <= comp_bb[cid].min.x + 1e-6
                    && comp_bb[o].max.x >= comp_bb[cid].max.x - 1e-6
                    && comp_bb[o].min.y <= comp_bb[cid].min.y + 1e-6
                    && comp_bb[o].max.y >= comp_bb[cid].max.y - 1e-6
                    && comp_bb[o].min.z <= comp_bb[cid].min.z + 1e-6
                    && comp_bb[o].max.z >= comp_bb[cid].max.z - 1e-6
                {
                    if comp_vol6[o] > 1e-18 {
                        encl_pos += 1;
                    } else if comp_vol6[o] < -1e-18 {
                        encl_neg += 1;
                    }
                }
            }
            if encl_pos - encl_neg != 1 {
                pm.inconsistent_winding_edges += 1;
            }
        }
    }

    let loops = canonical_boundary_loops(&wpos, &b_edges, to_mm);

    let mut uv_islands_flat: Vec<f64> = Vec::new();
    if has_any_uv {
        pm.has_uvs = true;
        let mut isl_roots: Vec<usize> = Vec::new();
        let mut isl_stats: Vec<f64> = Vec::new(); // stride 4: [signed_uv, pos_uv, neg_uv, area3d]
        let mut w_stretch_sum = 0.0f64;
        let mut w_area_sum = 0.0f64;
        let mut max_st = 1.0f64;
        for ti in 0..nt {
            let (fi, ca, cb, cc) = (tri_f[ti * 4], tri_f[ti * 4 + 1], tri_f[ti * 4 + 2], tri_f[ti * 4 + 3]);
            let f = &mesh.faces[fi];
            if f.uvs.len() != f.verts.len() {
                continue;
            }
            let (u0, u1, u2) = (f.uvs[ca], f.uvs[cb], f.uvs[cc]);
            let (p0, p1, p2) = (wpos[tri_w[ti * 3]], wpos[tri_w[ti * 3 + 1]], wpos[tri_w[ti * 3 + 2]]);
            let (e1, e2) = (p1 - p0, p2 - p0);
            let a3 = 0.5 * e1.cross(e2).len();
            if a3 <= area_tol {
                continue;
            }
            let (du1, dv1) = ((u1[0] - u0[0]) as f64, (u1[1] - u0[1]) as f64);
            let (du2, dv2) = ((u2[0] - u0[0]) as f64, (u2[1] - u0[1]) as f64);
            let signed_uv = 0.5 * (du1 * dv2 - du2 * dv1);
            let x1 = e1.len();
            let stretch = if signed_uv.abs() <= 1e-12 {
                1000.0
            } else if x1 > 1e-12 {
                let x_ax = e1 / x1;
                let x2 = e2.dot(x_ax);
                let y2 = (e2 - x_ax * x2).len();
                if y2 > 1e-12 {
                    let (j00, j10) = (du1 / x1, dv1 / x1);
                    let (j01, j11) = ((du2 - j00 * x2) / y2, (dv2 - j10 * x2) / y2);
                    let s = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
                    let d = (j00 * j11 - j01 * j10).abs();
                    let disc = (s * s - 4.0 * d * d).max(0.0).sqrt();
                    let smax = (0.5 * (s + disc)).max(0.0).sqrt();
                    let smin = (0.5 * (s - disc)).max(1e-30).sqrt();
                    (smax / smin).clamp(1.0, 1000.0)
                } else {
                    1.0
                }
            } else {
                1.0
            };
            w_stretch_sum += stretch * a3;
            w_area_sum += a3;
            max_st = max_st.max(stretch);
            let root = dsu_find(&mut uv_parent, ti);
            let (pos_a, neg_a) = if signed_uv > 0.0 { (signed_uv, 0.0) } else { (0.0, -signed_uv) };
            if let Some(pos_idx) = isl_roots.iter().position(|&r| r == root) {
                let b = pos_idx * 4;
                isl_stats[b] += signed_uv;
                isl_stats[b + 1] += pos_a;
                isl_stats[b + 2] += neg_a;
                isl_stats[b + 3] += a3;
            } else {
                isl_roots.push(root);
                isl_stats.extend_from_slice(&[signed_uv, pos_a, neg_a, a3]);
            }
        }
        pm.mean_uv_stretch = if w_area_sum > 0.0 { w_stretch_sum / w_area_sum } else { 1.0 };
        pm.max_uv_stretch = max_st;

        let (mut d_min, mut d_max) = (f64::INFINITY, 0.0f64);
        let min_sig_a3 = (1e-3 * area_tot).max(1e-9);
        for c in isl_stats.chunks_exact(4) {
            let (signed_uv, pos_uv, neg_uv, a3) = (c[0], c[1], c[2], c[3]);
            let abs_uv = pos_uv + neg_uv;
            if signed_uv < -1e-10 || (neg_uv > 0.05 * abs_uv && pos_uv > 0.05 * abs_uv) {
                pm.flipped_uv_islands += 1;
            }
            if a3 >= min_sig_a3 && abs_uv > 1e-12 {
                let d = (abs_uv / a3).sqrt();
                d_min = d_min.min(d);
                d_max = d_max.max(d);
            }
            uv_islands_flat.push(a3);
            uv_islands_flat.push(abs_uv);
        }
        pm.texel_density_ratio = if d_max > 0.0 && d_min.is_finite() && d_min > 1e-12 {
            d_max / d_min
        } else {
            1.0
        };
    }

    (pm, loops, uv_islands_flat)
}

#[cold]
#[inline(never)]
fn canonical_boundary_loops(wpos: &[Vec3], b_edges: &[usize], to_mm: f64) -> Vec<Value> {
    if b_edges.is_empty() {
        return Vec::new();
    }
    let qpt = |wi: usize, out: &mut Vec<i64>| {
        let p = wpos[wi];
        out.push((p.x * to_mm * 1000.0).round() as i64);
        out.push((p.y * to_mm * 1000.0).round() as i64);
        out.push((p.z * to_mm * 1000.0).round() as i64);
    };
    let n_e = b_edges.len() / 2;
    let mut used = vec![false; n_e];
    let mut loops: Vec<String> = Vec::new();
    let mut cyc: Vec<usize> = Vec::new();
    let mut pts: Vec<i64> = Vec::new();
    let mut best_seq: Vec<i64> = Vec::new();

    for start_i in 0..n_e {
        if used[start_i] {
            continue;
        }
        used[start_i] = true;
        let start_u = b_edges[start_i * 2];
        let mut cur_v = b_edges[start_i * 2 + 1];
        cyc.clear();
        cyc.push(start_u);
        let mut closed = false;
        while cur_v != start_u {
            cyc.push(cur_v);
            let mut next_edge: Option<usize> = None;
            let mut best_coord = [i64::MAX; 3];
            for ei in 0..n_e {
                if !used[ei] && b_edges[ei * 2] == cur_v {
                    let p = wpos[b_edges[ei * 2 + 1]];
                    let c = [
                        (p.x * to_mm * 1000.0).round() as i64,
                        (p.y * to_mm * 1000.0).round() as i64,
                        (p.z * to_mm * 1000.0).round() as i64,
                    ];
                    if next_edge.is_none() || c < best_coord {
                        best_coord = c;
                        next_edge = Some(ei);
                    }
                }
            }
            let Some(nei) = next_edge else { break };
            used[nei] = true;
            cur_v = b_edges[nei * 2 + 1];
            if cur_v == start_u {
                closed = true;
                break;
            }
            if cyc.len() > n_e {
                break;
            }
        }
        pts.clear();
        for &w in &cyc {
            qpt(w, &mut pts);
        }
        if pts.is_empty() {
            continue;
        }
        let k = pts.len() / 3;
        best_seq.clear();
        best_seq.extend_from_slice(&pts);
        if closed {
            for rev in [false, true] {
                if rev {
                    for i in 0..(k / 2) {
                        let a = i * 3;
                        let b = (k - 1 - i) * 3;
                        for d in 0..3 {
                            pts.swap(a + d, b + d);
                        }
                    }
                }
                for sh in 0..k {
                    for step in 0..k {
                        let p0 = ((sh + step) % k) * 3;
                        let p1 = step * 3;
                        let a = &pts[p0..p0 + 3];
                        let b = &best_seq[p1..p1 + 3];
                        if a != b {
                            if a < b {
                                for s in 0..k {
                                    let src = ((sh + s) % k) * 3;
                                    best_seq[s * 3..s * 3 + 3].copy_from_slice(&pts[src..src + 3]);
                                }
                            }
                            break;
                        }
                    }
                }
            }
        } else {
            for i in 0..(k / 2) {
                let a = i * 3;
                let b = (k - 1 - i) * 3;
                for d in 0..3 {
                    pts.swap(a + d, b + d);
                }
            }
            if pts < best_seq {
                best_seq.copy_from_slice(&pts);
            }
        }
        let mut h: u64 = 0xcbf29ce484222325;
        for &x in &best_seq {
            for b in x.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        let tag = if closed { "C" } else { "O" };
        loops.push(format!(
            "{tag}{k}:{},{},{}:{h:016x}",
            best_seq[0], best_seq[1], best_seq[2]
        ));
    }

    for i in 1..loops.len() {
        let mut j = i;
        while j > 0 && loops[j] < loops[j - 1] {
            loops.swap(j, j - 1);
            j -= 1;
        }
    }
    let mut out = Vec::with_capacity(loops.len());
    for s in loops {
        out.push(Value::String(s));
    }
    out
}

#[cold]
fn push_err(errs: &mut Vec<DfmIssue>, code: &str, msg: String) {
    errs.push(DfmIssue {
        severity: "error".into(),
        code: code.into(),
        message: msg,
    });
}

#[cold]
#[inline(never)]
fn new_report(intent: VerifyIntent, unit: LengthUnit, max_tris: Option<usize>, total_parts: usize) -> VerifyReport {
    VerifyReport {
        pass: true,
        intent,
        unit,
        max_tris,
        total_tris: 0,
        total_parts,
        crease_hard_edges: 0,
        open_crack_edges: 0,
        thin_shell_open_edges: 0,
        non_manifold_edges: 0,
        non_manifold_vertices: 0,
        inconsistent_winding_edges: 0,
        degenerate_faces: 0,
        nan_verts: 0,
        has_uvs: false,
        uv_islands: 0,
        flipped_uv_islands: 0,
        mean_uv_stretch: 1.0,
        max_uv_stretch: 1.0,
        texel_density_ratio: 1.0,
        floating_parts: 0,
        max_floating_gap_mm: 0.0,
        interpenetrating_pairs: 0,
        suppressed_interferences: Vec::new(),
        part_names: Vec::with_capacity(total_parts),
        part_metrics: Vec::with_capacity(total_parts),
        part_loops: Vec::with_capacity(total_parts),
        errors: Vec::new(),
        warnings: Vec::new(),
    }
}

#[cold]
#[inline(never)]
pub fn verify_asset_parts(
    parts: &[(&str, &PolyMesh)],
    scene_intents: &[String],
    unit: LengthUnit,
    max_tris: Option<usize>,
) -> VerifyReport {
    let to_mm = unit.to_mm();
    let mut rep = new_report(VerifyIntent::Asset, unit, max_tris, parts.len());
    let mut total_a3_uv = 0.0f64;
    let mut weighted_stretch_sum = 0.0f64;
    let mut all_islands: Vec<f64> = Vec::new();

    for &(name, mesh) in parts {
        let (pm, loops, islands) = analyze_part_topology(mesh, scene_intents, to_mm, true);
        rep.total_tris += pm.tris;
        rep.crease_hard_edges += pm.crease_hard_edges;
        rep.open_crack_edges += pm.open_crack_edges;
        rep.thin_shell_open_edges += pm.thin_shell_open_edges;
        rep.non_manifold_edges += pm.non_manifold_edges;
        rep.non_manifold_vertices += pm.non_manifold_vertices;
        rep.inconsistent_winding_edges += pm.inconsistent_winding_edges;
        rep.degenerate_faces += pm.degenerate_faces;
        rep.nan_verts += pm.nan_verts;

        if pm.nan_verts > 0 {
            push_err(&mut rep.errors, "nan_vertices", format!("part '{name}' has {} non-finite vertices", pm.nan_verts));
        }
        if pm.degenerate_faces > 0 {
            push_err(&mut rep.errors, "degenerate_faces", format!("part '{name}' has {} degenerate zero-area triangles", pm.degenerate_faces));
        }
        if pm.non_manifold_edges > 0 {
            push_err(&mut rep.errors, "non_manifold_edges", format!("part '{name}' has {} non-manifold edge(s)", pm.non_manifold_edges));
        }
        if pm.non_manifold_vertices > 0 {
            push_err(&mut rep.errors, "non_manifold_vertices", format!("part '{name}' has {} non-manifold vertex fan(s)", pm.non_manifold_vertices));
        }
        if pm.inconsistent_winding_edges > 0 {
            push_err(&mut rep.errors, "inconsistent_winding", format!("part '{name}' has {} inconsistent-winding edge(s) / inverted shell", pm.inconsistent_winding_edges));
        }
        if pm.open_crack_edges > 0 {
            push_err(&mut rep.errors, "open_boundary_crack", format!("part '{name}' has {} unintended open boundary crack edge(s)", pm.open_crack_edges));
        }

        if pm.has_uvs {
            rep.has_uvs = true;
            rep.flipped_uv_islands += pm.flipped_uv_islands;
            rep.max_uv_stretch = rep.max_uv_stretch.max(pm.max_uv_stretch);
            let mut part_a3 = 0.0f64;
            for c in islands.chunks_exact(2) {
                part_a3 += c[0];
            }
            total_a3_uv += part_a3;
            weighted_stretch_sum += pm.mean_uv_stretch * part_a3;
            rep.uv_islands += islands.len() / 2;
            all_islands.extend_from_slice(&islands);
            if pm.flipped_uv_islands > 0 {
                push_err(&mut rep.errors, "uv_flipped_island", format!("part '{name}' has {} flipped UV winding island(s)", pm.flipped_uv_islands));
            }
            if pm.max_uv_stretch > 15.0 || pm.mean_uv_stretch > 4.0 {
                push_err(
                    &mut rep.errors,
                    "uv_stretch",
                    format!("part '{name}' has excessive UV stretch (mean={:.2}, max={:.2})", pm.mean_uv_stretch, pm.max_uv_stretch),
                );
            }
        }
        rep.part_names.push(name.to_string());
        rep.part_metrics.push(pm);
        rep.part_loops.push(Value::Array(loops));
    }

    if rep.has_uvs {
        rep.mean_uv_stretch = if total_a3_uv > 0.0 { weighted_stretch_sum / total_a3_uv } else { 1.0 };
        let min_sig_a3 = (1e-3 * total_a3_uv).max(1e-9);
        let (mut d_min, mut d_max) = (f64::INFINITY, 0.0f64);
        for c in all_islands.chunks_exact(2) {
            let (a3, abs_uv) = (c[0], c[1]);
            if a3 >= min_sig_a3 && abs_uv > 1e-12 {
                let d = (abs_uv / a3).sqrt();
                d_min = d_min.min(d);
                d_max = d_max.max(d);
            }
        }
        rep.texel_density_ratio = if d_max > 0.0 && d_min.is_finite() && d_min > 1e-12 {
            d_max / d_min
        } else {
            1.0
        };
        if rep.texel_density_ratio > 4.0 {
            push_err(
                &mut rep.errors,
                "uv_texel_density_outlier",
                format!("UV texel density ratio {:.2}x exceeds 4.0x across islands/parts", rep.texel_density_ratio),
            );
        }
    }

    if let Some(limit) = max_tris {
        if rep.total_tris > limit {
            push_err(&mut rep.errors, "max_tris_exceeded", format!("triangle count {} exceeds --max-tris budget {}", rep.total_tris, limit));
        }
    }

    rep.pass = rep.errors.is_empty();
    rep
}

#[cold]
#[inline(never)]
pub fn verify_scene_parts(
    parts: &[(&str, &PolyMesh)],
    scene_intents: &[String],
    unit: LengthUnit,
    max_tris: Option<usize>,
) -> VerifyReport {
    let to_mm = unit.to_mm();
    let n = parts.len();
    let mut rep = new_report(VerifyIntent::Scene, unit, max_tris, n);
    let mut bbs_all = Vec::with_capacity(n);
    let mut overall_bb = Aabb::empty();

    for &(name, mesh) in parts {
        let (pm, loops, _) = analyze_part_topology(mesh, scene_intents, to_mm, false);
        rep.total_tris += pm.tris;
        rep.crease_hard_edges += pm.crease_hard_edges;
        rep.non_manifold_edges += pm.non_manifold_edges;
        rep.non_manifold_vertices += pm.non_manifold_vertices;
        rep.degenerate_faces += pm.degenerate_faces;
        rep.nan_verts += pm.nan_verts;
        if pm.nan_verts > 0 {
            push_err(&mut rep.errors, "nan_vertices", format!("part '{name}' has {} non-finite vertices", pm.nan_verts));
        }
        if pm.non_manifold_edges > 0 {
            push_err(&mut rep.errors, "non_manifold_edges", format!("part '{name}' has {} non-manifold edges", pm.non_manifold_edges));
        }
        let bb = mesh.aabb();
        if bb.is_valid() {
            overall_bb.include(bb.min);
            overall_bb.include(bb.max);
        }
        bbs_all.push(bb);
        rep.part_names.push(name.to_string());
        rep.part_metrics.push(pm);
        rep.part_loops.push(Value::Array(loops));
    }

    if n > 0 && overall_bb.is_valid() {
        let scene_diag = overall_bb.size().len().max(1e-6);
        let pen_tol = (0.02 / to_mm).max(1e-5 * scene_diag);
        let seat_tol = (0.2 / to_mm).max(1e-4 * scene_diag);
        let ground_z = overall_bb.min.z;

        let mut grounded = vec![false; n];
        let mut min_gap_part = vec![0.0f64; n];
        for i in 0..n {
            min_gap_part[i] = (bbs_all[i].min.z - ground_z).max(0.0);
            grounded[i] = !bbs_all[i].is_valid()
                || bbs_all[i].min.z <= ground_z + seat_tol
                || parts[i].1.intents.iter().any(|s| has_floating_intent_text(s))
                || scene_intents.iter().any(|s| has_floating_intent_text(s));
        }
        let mut sup_mat = vec![false; n * n];

        for i in 0..n {
            let ba = &bbs_all[i];
            if !ba.is_valid() {
                continue;
            }
            for j in (i + 1)..n {
                let bb = &bbs_all[j];
                if !bb.is_valid() {
                    continue;
                }
                let xy_ok = ba.max.x >= bb.min.x - seat_tol
                    && ba.min.x <= bb.max.x + seat_tol
                    && ba.max.y >= bb.min.y - seat_tol
                    && ba.min.y <= bb.max.y + seat_tol;
                let oz_pen = ba.max.z.min(bb.max.z) - ba.min.z.max(bb.min.z);
                if !xy_ok && oz_pen <= pen_tol {
                    continue;
                }

                let pen = meshes_strictly_interpenetrate(parts[i].1, parts[j].1, pen_tol);
                let mut allowed = false;
                if pen {
                    if let Some(note) = parts[i]
                        .1
                        .intents
                        .iter()
                        .chain(parts[j].1.intents.iter())
                        .chain(scene_intents.iter())
                        .find(|s| intent_allows_interference(s, parts[i].0, parts[j].0))
                    {
                        allowed = true;
                        rep.suppressed_interferences.push(format!("{}<->{}: {note}", parts[i].0, parts[j].0));
                    } else {
                        rep.interpenetrating_pairs += 1;
                        push_err(
                            &mut rep.errors,
                            "part_interpenetration",
                            format!("parts '{}' and '{}' have unintended volumetric interpenetration", parts[i].0, parts[j].0),
                        );
                    }
                }
                if allowed {
                    if bb.min.z <= ba.min.z + seat_tol && bb.max.z >= ba.min.z - seat_tol {
                        sup_mat[i * n + j] = true;
                        min_gap_part[i] = 0.0;
                    }
                    if ba.min.z <= bb.min.z + seat_tol && ba.max.z >= bb.min.z - seat_tol {
                        sup_mat[j * n + i] = true;
                        min_gap_part[j] = 0.0;
                    }
                } else if xy_ok {
                    if let Some(g) = min_vertical_support_gap(parts[i].1, parts[j].1, seat_tol, scene_diag * 2.0) {
                        min_gap_part[i] = min_gap_part[i].min(g);
                        if g <= seat_tol {
                            sup_mat[i * n + j] = true;
                        }
                    }
                    if let Some(g) = min_vertical_support_gap(parts[j].1, parts[i].1, seat_tol, scene_diag * 2.0) {
                        min_gap_part[j] = min_gap_part[j].min(g);
                        if g <= seat_tol {
                            sup_mat[j * n + i] = true;
                        }
                    }
                }
            }
        }

        for _ in 0..n {
            let mut changed = false;
            for i in 0..n {
                if !grounded[i] && (0..n).any(|j| sup_mat[i * n + j] && grounded[j]) {
                    grounded[i] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        for i in 0..n {
            if !grounded[i] {
                let gap_mm = min_gap_part[i] * to_mm;
                rep.floating_parts += 1;
                rep.max_floating_gap_mm = rep.max_floating_gap_mm.max(gap_mm);
                rep.part_metrics[i].floating_gap_mm = gap_mm;
                push_err(
                    &mut rep.errors,
                    "floating_part",
                    format!("part '{}' floats {:.2}mm above ground/supporting geometry", parts[i].0, gap_mm),
                );
            }
        }
    }

    if let Some(limit) = max_tris {
        if rep.total_tris > limit {
            push_err(&mut rep.errors, "max_tris_exceeded", format!("scene triangle count {} exceeds --max-tris budget {}", rep.total_tris, limit));
        }
    }

    rep.pass = rep.errors.is_empty();
    rep
}

#[cold]
#[inline(never)]
fn part_metrics_json(pm: &PartMetrics, loops_val: &Value) -> Value {
    let mut m = part_u64_map(pm, false);
    map_f64(
        &mut m,
        &[
            ("max_uv_stretch", round3(pm.max_uv_stretch)),
            ("texel_density_ratio", round3(pm.texel_density_ratio)),
            ("floating_gap_mm", round3(pm.floating_gap_mm)),
        ],
    );
    m.insert("boundary_loops".into(), loops_val.clone());
    Value::Object(m)
}

#[cold]
#[inline(never)]
pub fn build_canonical_baseline(
    intent: VerifyIntent,
    unit: LengthUnit,
    parts: &[(&str, &PolyMesh)],
    scene_intents: &[String],
    dfm: Option<&PrintCheckReport>,
    verify_rep: Option<&VerifyReport>,
    traps: &[(&str, String)],
    extra_errors: &[DfmIssue],
) -> Value {
    let to_mm = unit.to_mm();
    let mut parts_map = Map::new();

    if let Some(vr) = verify_rep {
        let mut ord: Vec<usize> = (0..vr.part_names.len()).collect();
        for i in 1..ord.len() {
            let mut j = i;
            while j > 0 && vr.part_names[ord[j]] < vr.part_names[ord[j - 1]] {
                ord.swap(j, j - 1);
                j -= 1;
            }
        }
        for i in ord {
            parts_map.insert(
                vr.part_names[i].clone(),
                part_metrics_json(&vr.part_metrics[i], &vr.part_loops[i]),
            );
        }
    } else {
        let mut ord: Vec<usize> = (0..parts.len()).collect();
        for i in 1..ord.len() {
            let mut j = i;
            while j > 0 && parts[ord[j]].0 < parts[ord[j - 1]].0 {
                ord.swap(j, j - 1);
                j -= 1;
            }
        }
        for i in ord {
            let (name, mesh) = parts[i];
            let (mut pm, loops, _) = analyze_part_topology(mesh, scene_intents, to_mm, false);
            let inv = MeshInvariants::compute(mesh);
            pm.tris = inv.tris;
            pm.boundary_edges = inv.boundary_edges;
            pm.non_manifold_edges = inv.non_manifold_edges;
            pm.degenerate_faces = inv.degenerate_faces;
            pm.nan_verts = inv.nan_verts;
            pm.max_uv_stretch = 1.0;
            pm.texel_density_ratio = 1.0;
            parts_map.insert(name.to_string(), part_metrics_json(&pm, &Value::Array(loops)));
        }
    }

    let mut findings: Vec<DfmIssue> = Vec::new();
    let mut push = |c: &str, s: &str, m: &str| {
        if !findings.iter().any(|x| x.code == c && x.severity == s && x.message == m) {
            findings.push(DfmIssue {
                code: c.to_string(),
                severity: s.to_string(),
                message: m.to_string(),
            });
        }
    };
    if let Some(d) = dfm {
        for e in d.errors.iter().chain(d.warnings.iter()) {
            push(&e.code, &e.severity, &e.message);
        }
    }
    if let Some(vr) = verify_rep {
        for e in vr.errors.iter().chain(vr.warnings.iter()) {
            push(&e.code, &e.severity, &e.message);
        }
    }
    for &(c, ref m) in traps {
        push(c, "error", m);
    }
    for e in extra_errors {
        push(&e.code, &e.severity, &e.message);
    }
    for i in 1..findings.len() {
        let mut j = i;
        while j > 0 {
            let a = &findings[j];
            let b = &findings[j - 1];
            if (&a.code, &a.severity, &a.message) < (&b.code, &b.severity, &b.message) {
                findings.swap(j, j - 1);
                j -= 1;
            } else {
                break;
            }
        }
    }
    let mut findings_json = Vec::with_capacity(findings.len());
    for f in &findings {
        let mut fm = Map::new();
        map_str(&mut fm, &[("code", &f.code), ("severity", &f.severity), ("message", &f.message)]);
        findings_json.push(Value::Object(fm));
    }

    let mut total_tris = 0usize;
    for p in parts_map.values() {
        total_tris += val_u64(p, "tris") as usize;
    }

    let mut metrics = Map::new();
    if let Some(d) = dfm {
        map_u64(
            &mut metrics,
            &[
                ("boundary_edges", d.boundary_edges),
                ("non_manifold_edges", d.non_manifold_edges),
                ("floating_shells", d.floating_shells),
                ("floating_islands", d.floating_islands),
                ("flipped_uv_islands", 0),
            ],
        );
        map_bool(&mut metrics, &[("min_wall_ok", d.min_wall_ok)]);
        map_f64(
            &mut metrics,
            &[
                ("max_floating_gap_mm", round3(d.max_floating_gap_mm)),
                ("max_overhang_deg", round3(d.max_overhang_deg)),
                ("overhang_area_mm2", round3(d.overhang_area_mm2)),
                ("max_uv_stretch", 1.0),
                ("texel_density_ratio", 1.0),
            ],
        );
        metrics.insert("min_wall_mm".into(), d.min_wall_mm.map_or(Value::Null, |w| Value::from(round3(w))));
    } else if let Some(vr) = verify_rep {
        map_u64(
            &mut metrics,
            &[
                ("boundary_edges", vr.open_crack_edges + vr.thin_shell_open_edges),
                ("open_crack_edges", vr.open_crack_edges),
                ("non_manifold_edges", vr.non_manifold_edges),
                ("non_manifold_vertices", vr.non_manifold_vertices),
                ("degenerate_faces", vr.degenerate_faces),
                ("floating_shells", vr.floating_parts),
                ("flipped_uv_islands", vr.flipped_uv_islands),
                ("interpenetrating_pairs", vr.interpenetrating_pairs),
            ],
        );
        map_f64(
            &mut metrics,
            &[
                ("max_floating_gap_mm", round3(vr.max_floating_gap_mm)),
                ("max_uv_stretch", round3(vr.max_uv_stretch)),
                ("texel_density_ratio", round3(vr.texel_density_ratio)),
            ],
        );
    }

    let mut root = Map::new();
    map_str(
        &mut root,
        &[
            ("format", "mmcad-baseline-v1"),
            ("intent", intent.as_str()),
            ("unit", unit.as_str()),
        ],
    );
    map_u64(&mut root, &[("total_tris", total_tris)]);
    root.insert("parts".into(), Value::Object(parts_map));
    root.insert("metrics".into(), Value::Object(metrics));
    root.insert("findings".into(), Value::Array(findings_json));
    Value::Object(root)
}

#[cold]
fn val_u64(v: &Value, key: &str) -> u64 {
    v.get(key).and_then(|x| x.as_u64()).unwrap_or(0)
}

#[cold]
fn val_f64(v: &Value, key: &str) -> Option<f64> {
    v.get(key).and_then(|x| x.as_f64())
}

#[cold]
fn sev_rank(s: &str) -> u8 {
    match s {
        "error" => 2,
        "warning" => 1,
        _ => 0,
    }
}

#[cold]
#[inline(never)]
pub fn diff_canonical_baseline(current: &Value, baseline: &Value) -> Result<Vec<DfmIssue>, String> {
    let Some(obj) = baseline.as_object() else {
        return Err("baseline JSON must be a JSON object".into());
    };
    if obj.get("format").and_then(|v| v.as_str()) != Some("mmcad-baseline-v1") {
        return Err("invalid or unsupported baseline format (expected 'mmcad-baseline-v1')".into());
    }
    let Some(base_parts) = obj.get("parts").and_then(|v| v.as_object()) else {
        return Err("baseline JSON missing 'parts' object".into());
    };
    let Some(base_findings) = obj.get("findings").and_then(|v| v.as_array()) else {
        return Err("baseline JSON missing 'findings' array".into());
    };

    let mut regressions: Vec<DfmIssue> = Vec::new();
    let curr_findings = current.get("findings").and_then(|v| v.as_array()).map(Vec::as_slice).unwrap_or(&[]);

    for cf in curr_findings {
        let code = cf.get("code").and_then(|v| v.as_str()).unwrap_or("unknown");
        let sev = cf.get("severity").and_then(|v| v.as_str()).unwrap_or("error");
        let msg = cf.get("message").and_then(|v| v.as_str()).unwrap_or("");
        let mut best_base_sev: Option<&str> = None;
        for bf in base_findings {
            if bf.get("code").and_then(|v| v.as_str()) == Some(code) {
                let bs = bf.get("severity").and_then(|v| v.as_str()).unwrap_or("warning");
                if best_base_sev.is_none_or(|prev| sev_rank(bs) > sev_rank(prev)) {
                    best_base_sev = Some(bs);
                }
            }
        }
        match best_base_sev {
            None => push_err(&mut regressions, &format!("regression_{code}"), format!("new {sev} [{code}]: {msg}")),
            Some(bs) if sev_rank(sev) > sev_rank(bs) => push_err(&mut regressions, &format!("regression_{code}"), format!("escalated {bs}->{sev} [{code}]: {msg}")),
            _ => {}
        }
    }

    if let Some(curr_parts) = current.get("parts").and_then(|v| v.as_object()) {
        for (name, cp) in curr_parts {
            let Some(bp) = base_parts.get(name) else {
                let open_c = val_u64(cp, "open_crack_edges");
                let nm_c = val_u64(cp, "non_manifold_edges");
                if open_c > 0 || nm_c > 0 {
                    push_err(&mut regressions, "regression_new_part_defect", format!("new part '{name}' has topological defects (open_cracks={open_c}, non_manifold={nm_c})"));
                }
                continue;
            };
            for &(field, label) in &[
                ("open_crack_edges", "open boundary crack edges"),
                ("boundary_edges", "boundary edges"),
                ("non_manifold_edges", "non-manifold edges"),
                ("non_manifold_vertices", "non-manifold vertices"),
                ("inconsistent_winding_edges", "inconsistent-winding edges"),
                ("degenerate_faces", "degenerate faces"),
                ("nan_verts", "non-finite vertices"),
                ("flipped_uv_islands", "flipped UV islands"),
            ] {
                let (cv, bv) = (val_u64(cp, field), val_u64(bp, field));
                if cv > bv {
                    push_err(&mut regressions, &format!("regression_{field}"), format!("part '{name}' {label} increased from {bv} to {cv}"));
                }
            }
            if let (Some(cl), Some(bl)) = (
                cp.get("boundary_loops").and_then(|v| v.as_array()),
                bp.get("boundary_loops").and_then(|v| v.as_array()),
            ) {
                for loop_val in cl {
                    if let Some(ls) = loop_val.as_str() {
                        if !bl.iter().any(|x| x.as_str() == Some(ls)) {
                            push_err(&mut regressions, "regression_boundary_loop", format!("part '{name}' introduced boundary loop {ls}"));
                        }
                    }
                }
            }
            if let (Some(cf), Some(bf)) = (val_f64(cp, "floating_gap_mm"), val_f64(bp, "floating_gap_mm")) {
                if cf > bf + 0.05 {
                    push_err(&mut regressions, "regression_floating_gap", format!("part '{name}' floating gap worsened from {bf:.2}mm to {cf:.2}mm"));
                }
            }
            if let (Some(cs), Some(bs)) = (val_f64(cp, "max_uv_stretch"), val_f64(bp, "max_uv_stretch")) {
                if cs > bs + 0.25 && cs > 8.0 {
                    push_err(&mut regressions, "regression_uv_stretch", format!("part '{name}' max UV stretch worsened from {bs:.2} to {cs:.2}"));
                }
            }
        }
    }

    if let (Some(cm), Some(bm)) = (current.get("metrics"), baseline.get("metrics")) {
        let cur_wall_ok = cm.get("min_wall_ok").and_then(|v| v.as_bool()).unwrap_or(true);
        let base_wall_ok = bm.get("min_wall_ok").and_then(|v| v.as_bool()).unwrap_or(true);
        if let (Some(cw), Some(bw)) = (val_f64(cm, "min_wall_mm"), val_f64(bm, "min_wall_mm")) {
            if cw + 0.02 < bw && (!cur_wall_ok || !base_wall_ok) {
                push_err(&mut regressions, "regression_thin_wall", format!("minimum wall thickness violation worsened from {bw:.3}mm to {cw:.3}mm"));
            }
        }
        if let (Some(ca), Some(ba)) = (val_f64(cm, "overhang_area_mm2"), val_f64(bm, "overhang_area_mm2")) {
            if ca > ba + 0.1 {
                push_err(&mut regressions, "regression_overhang", format!("overhang area increased from {ba:.2}mm^2 to {ca:.2}mm^2"));
            }
        }
        if let (Some(cd), Some(bd)) = (val_f64(cm, "texel_density_ratio"), val_f64(bm, "texel_density_ratio")) {
            if cd > bd + 0.25 && cd > 2.5 {
                push_err(&mut regressions, "regression_texel_density", format!("texel density ratio worsened from {bd:.2}x to {cd:.2}x"));
            }
        }
    }

    let curr_max_tris = curr_findings.iter().any(|f| f.get("code").and_then(|v| v.as_str()) == Some("max_tris_exceeded"));
    if curr_max_tris {
        let (ct, bt) = (val_u64(current, "total_tris"), val_u64(baseline, "total_tris"));
        if ct > bt && !regressions.iter().any(|r| r.code == "regression_max_tris_exceeded") {
            push_err(&mut regressions, "regression_max_tris_exceeded", format!("triangle count regression from {bt} to {ct} while over --max-tris"));
        }
    }

    Ok(regressions)
}

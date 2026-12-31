use mmcad_ir::{
    extras_get, IrExtraVal, IrFace, IrLengthUnit, IrMaterial, IrMesh, IrNode, IrScene, IrTransform,
    MeshPass,
};
use mmcad_mesh::{
    analyze_manifold, auto_smooth_mesh, check_convexity, convex_hull_points, decimate_mesh,
    decompose_convex, downsample_convex_hull, embed_colliders_in_scene, generate_lods,
    mesh_content_hash, read_glb_scene, repair_mesh, write_glb_scene, AcdConfig, AutoSmoothConfig,
    AutoSmoothPass, DecimateConfig, DecimatePass, LodConfig, LodTargetSpec, RepairConfig,
    RepairPass, Vec3,
};
use std::collections::BTreeMap;
use std::time::Instant;

fn mk_face(verts: Vec<usize>, mat_id: u16, uvs: Vec<[f32; 2]>) -> IrFace {
    IrFace {
        verts,
        lineage: 0,
        op_id: 0,
        tags: Vec::new(),
        mat_id,
        crease_encode: 0,
        weighted_flag: 0,
        part_group: 0,
        slot: None,
        uvs,
        uvs2: Vec::new(),
        normals: Vec::new(),
        colors: Vec::new(),
    }
}

fn mat_named(name: &str, color: [f32; 4]) -> IrMaterial {
    IrMaterial {
        name: name.to_string(),
        base_color: color,
        metallic: 0.1,
        roughness: 0.5,
        extras: Vec::new(),
    }
}

/// Exact watertight box (`[-hx,hx] x [-hy,hy] x [-hz,hz]`) subdivided `n x n` per face,
/// with face-local UVs (creating UV seams on box edges) and optional dual-material split.
fn make_subdivided_box(hx: f64, hy: f64, hz: f64, n: usize, dual_mat: bool) -> IrMesh {
    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut vmap: BTreeMap<(i64, i64, i64), usize> = BTreeMap::new();
    let mut faces: Vec<IrFace> = Vec::new();

    let mut add_v = |p: Vec3| -> usize {
        let key = (
            (p.x * 1e6).round() as i64,
            (p.y * 1e6).round() as i64,
            (p.z * 1e6).round() as i64,
        );
        *vmap.entry(key).or_insert_with(|| {
            let id = verts.len();
            verts.push(p.to_array());
            id
        })
    };

    // 6 faces defined by (origin, u_axis, v_axis) oriented outward (u x v points outward).
    let defs: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::new(-hx, -hy, hz), Vec3::new(2.0 * hx, 0.0, 0.0), Vec3::new(0.0, 2.0 * hy, 0.0)), // +Z
        (Vec3::new(-hx, hy, -hz), Vec3::new(2.0 * hx, 0.0, 0.0), Vec3::new(0.0, -2.0 * hy, 0.0)), // -Z
        (Vec3::new(hx, -hy, -hz), Vec3::new(0.0, 2.0 * hy, 0.0), Vec3::new(0.0, 0.0, 2.0 * hz)), // +X
        (Vec3::new(-hx, hy, -hz), Vec3::new(0.0, -2.0 * hy, 0.0), Vec3::new(0.0, 0.0, 2.0 * hz)), // -X
        (Vec3::new(hx, hy, -hz), Vec3::new(-2.0 * hx, 0.0, 0.0), Vec3::new(0.0, 0.0, 2.0 * hz)), // +Y
        (Vec3::new(-hx, -hy, -hz), Vec3::new(2.0 * hx, 0.0, 0.0), Vec3::new(0.0, 0.0, 2.0 * hz)), // -Y
    ];

    for (fi_side, (orig, ua, va)) in defs.into_iter().enumerate() {
        for j in 0..n {
            for i in 0..n {
                let u0 = i as f64 / n as f64;
                let u1 = (i + 1) as f64 / n as f64;
                let v0 = j as f64 / n as f64;
                let v1 = (j + 1) as f64 / n as f64;
                let v00 = orig + ua * u0 + va * v0;
                let v10 = orig + ua * u1 + va * v0;
                let v11 = orig + ua * u1 + va * v1;
                let v01 = orig + ua * u0 + va * v1;
                let p00 = add_v(v00);
                let p10 = add_v(v10);
                let p11 = add_v(v11);
                let p01 = add_v(v01);
                let mid = (v00 + v11) * 0.5;
                let mat_id = if dual_mat && (fi_side == 0 || mid.z > 0.0) {
                    1
                } else {
                    0
                };
                faces.push(mk_face(
                    vec![p00, p10, p11],
                    mat_id,
                    vec![[u0 as f32, v0 as f32], [u1 as f32, v0 as f32], [u1 as f32, v1 as f32]],
                ));
                faces.push(mk_face(
                    vec![p00, p11, p01],
                    mat_id,
                    vec![[u0 as f32, v0 as f32], [u1 as f32, v1 as f32], [u0 as f32, v1 as f32]],
                ));
            }
        }
    }

    let materials = if dual_mat {
        vec![
            mat_named("base", [0.4, 0.45, 0.55, 1.0]),
            mat_named("cap", [0.85, 0.55, 0.25, 1.0]),
        ]
    } else {
        vec![mat_named("body", [0.7, 0.72, 0.75, 1.0])]
    };

    IrMesh {
        verts,
        faces,
        materials,
        ..IrMesh::default()
    }
}

/// Exact watertight closed cylinder with UV seam at `theta = 0` and cap material boundary.
fn make_cylinder(radius: f64, height: f64, segs: usize) -> IrMesh {
    let mut verts: Vec<[f64; 3]> = Vec::with_capacity(segs * 2 + 2);
    let hz = height * 0.5;
    for i in 0..segs {
        let ang = std::f64::consts::TAU * (i as f64) / (segs as f64);
        verts.push([radius * ang.cos(), radius * ang.sin(), -hz]);
    }
    for i in 0..segs {
        let ang = std::f64::consts::TAU * (i as f64) / (segs as f64);
        verts.push([radius * ang.cos(), radius * ang.sin(), hz]);
    }
    let bot_c = verts.len();
    verts.push([0.0, 0.0, -hz]);
    let top_c = verts.len();
    verts.push([0.0, 0.0, hz]);

    let mut faces = Vec::with_capacity(segs * 4);
    for i in 0..segs {
        let ni = (i + 1) % segs;
        let b0 = i;
        let b1 = ni;
        let t0 = segs + i;
        let t1 = segs + ni;
        let u0 = i as f32 / segs as f32;
        let u1 = (i + 1) as f32 / segs as f32;
        faces.push(mk_face(vec![b0, b1, t1], 0, vec![[u0, 0.0], [u1, 0.0], [u1, 1.0]]));
        faces.push(mk_face(vec![b0, t1, t0], 0, vec![[u0, 0.0], [u1, 1.0], [u0, 1.0]]));
        // Bottom cap (-Z)
        faces.push(mk_face(
            vec![bot_c, b1, b0],
            1,
            vec![
                [0.5, 0.5],
                [0.5 + 0.5 * (ni as f32 / segs as f32), 0.5],
                [0.5 + 0.5 * (i as f32 / segs as f32), 0.5],
            ],
        ));
        // Top cap (+Z)
        faces.push(mk_face(
            vec![top_c, t0, t1],
            1,
            vec![
                [0.5, 0.5],
                [0.5 + 0.5 * (i as f32 / segs as f32), 0.5],
                [0.5 + 0.5 * (ni as f32 / segs as f32), 0.5],
            ],
        ));
    }
    IrMesh {
        verts,
        faces,
        materials: vec![
            mat_named("side", [0.3, 0.6, 0.85, 1.0]),
            mat_named("caps", [0.85, 0.4, 0.3, 1.0]),
        ],
        ..IrMesh::default()
    }
}

/// Subdivided regular icosphere (`1280` tris at `subdiv=3`, `5120` tris at `subdiv=4`).
fn make_icosphere(radius: f64, subdiv: usize) -> IrMesh {
    let phi = (1.0 + 5.0_f64.sqrt()) * 0.5;
    let base = [
        [-1.0, phi, 0.0], [1.0, phi, 0.0], [-1.0, -phi, 0.0], [1.0, -phi, 0.0],
        [0.0, -1.0, phi], [0.0, 1.0, phi], [0.0, -1.0, -phi], [0.0, 1.0, -phi],
        [phi, 0.0, -1.0], [phi, 0.0, 1.0], [-phi, 0.0, -1.0], [-phi, 0.0, 1.0],
    ];
    let mut verts: Vec<[f64; 3]> = base
        .iter()
        .map(|&p| (Vec3::from_array(p).normalized_or_zero() * radius).to_array())
        .collect();
    let mut tris: Vec<[usize; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    for _ in 0..subdiv {
        let mut mid_cache: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut next = Vec::with_capacity(tris.len() * 4);
        let mut get_mid = |a: usize, b: usize, vs: &mut Vec<[f64; 3]>| -> usize {
            let key = if a < b { (a, b) } else { (b, a) };
            *mid_cache.entry(key).or_insert_with(|| {
                let p = (Vec3::from_array(vs[a]) + Vec3::from_array(vs[b])) * 0.5;
                let id = vs.len();
                vs.push((p.normalized_or_zero() * radius).to_array());
                id
            })
        };
        for [a, b, c] in tris {
            let ab = get_mid(a, b, &mut verts);
            let bc = get_mid(b, c, &mut verts);
            let ca = get_mid(c, a, &mut verts);
            next.push([a, ab, ca]);
            next.push([b, bc, ab]);
            next.push([c, ca, bc]);
            next.push([ab, bc, ca]);
        }
        tris = next;
    }
    let faces = tris.into_iter().map(|t| mk_face(t.to_vec(), 0, Vec::new())).collect();
    IrMesh {
        verts,
        faces,
        materials: vec![mat_named("sphere", [0.8, 0.8, 0.85, 1.0])],
        ..IrMesh::default()
    }
}

/// Open boundary grid patch with gentle wave displacement.
fn make_open_patch(size: f64, n: usize) -> IrMesh {
    let mut verts = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        for i in 0..=n {
            let u = i as f64 / n as f64;
            let v = j as f64 / n as f64;
            let x = (u - 0.5) * size;
            let y = (v - 0.5) * size;
            let z = 0.1 * size * (u * std::f64::consts::PI).sin() * (v * std::f64::consts::PI).sin();
            verts.push([x, y, z]);
        }
    }
    let mut faces = Vec::with_capacity(n * n * 2);
    for j in 0..n {
        for i in 0..n {
            let a = j * (n + 1) + i;
            let b = a + 1;
            let c = b + (n + 1);
            let d = a + (n + 1);
            faces.push(mk_face(vec![a, b, c], 0, Vec::new()));
            faces.push(mk_face(vec![a, c, d], 0, Vec::new()));
        }
    }
    IrMesh {
        verts,
        faces,
        materials: vec![mat_named("patch", [0.3, 0.7, 0.4, 1.0])],
        ..IrMesh::default()
    }
}

/// Exact watertight extrusion of a CCW 2D polygon along `z in [-hz, hz]` using an ear-clipped cap
/// (for L-bracket & U-channel with clean known analytical geometry).
fn extrude_ccw_poly_prism(poly: &[[f64; 2]], hz: f64, cap_tris: &[[usize; 3]]) -> IrMesh {
    let n = poly.len();
    let mut verts = Vec::with_capacity(n * 2);
    for &[x, y] in poly {
        verts.push([x, y, -hz]);
    }
    for &[x, y] in poly {
        verts.push([x, y, hz]);
    }
    let mut faces = Vec::new();
    for i in 0..n {
        let ni = (i + 1) % n;
        faces.push(mk_face(vec![i, ni, n + ni], 0, Vec::new()));
        faces.push(mk_face(vec![i, n + ni, n + i], 0, Vec::new()));
    }
    for &[a, b, c] in cap_tris {
        faces.push(mk_face(vec![n + a, n + b, n + c], 0, Vec::new())); // top +Z
        faces.push(mk_face(vec![a, c, b], 0, Vec::new())); // bottom -Z
    }
    IrMesh {
        verts,
        faces,
        materials: vec![mat_named("solid", [0.65, 0.7, 0.75, 1.0])],
        ..IrMesh::default()
    }
}

fn make_l_bracket() -> IrMesh {
    // 6-vertex L shape in XY: bottom bar [0..2]x[0..0.5], vertical arm [0..0.5]x[0.5..2]
    let poly = [
        [0.0, 0.0], [2.0, 0.0], [2.0, 0.5], [0.5, 0.5], [0.5, 2.0], [0.0, 2.0],
    ];
    let caps = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]];
    extrude_ccw_poly_prism(&poly, 0.3, &caps)
}

fn make_u_channel() -> IrMesh {
    // 8-vertex U shape: bottom [0..3]x[0..0.5], left [0..0.5]x[0.5..2], right [2.5..3]x[0.5..2]
    let poly = [
        [0.0, 0.0], [3.0, 0.0], [3.0, 2.0], [2.5, 2.0],
        [2.5, 0.5], [0.5, 0.5], [0.5, 2.0], [0.0, 2.0],
    ];
    let caps = [
        [0, 1, 4], [0, 4, 5], [1, 2, 3], [1, 3, 4], [0, 5, 6], [0, 6, 7],
    ];
    extrude_ccw_poly_prism(&poly, 0.4, &caps)
}

/// Exact watertight genus-1 hollow square frame (`outer=2.0`, `inner=1.0`, `z in [-0.4, 0.4]`).
fn make_hollow_frame() -> IrMesh {
    let o = 2.0;
    let i = 1.0;
    let hz = 0.4;
    let ring = [
        [-o, -o], [o, -o], [o, o], [-o, o], // 0..4 outer CCW
        [-i, -i], [i, -i], [i, i], [-i, i], // 4..8 inner
    ];
    let mut verts = Vec::with_capacity(16);
    for &[x, y] in &ring {
        verts.push([x, y, -hz]);
    }
    for &[x, y] in &ring {
        verts.push([x, y, hz]);
    }
    let mut faces = Vec::new();
    for k in 0..4 {
        let nk = (k + 1) % 4;
        // Outer side wall (normal outward)
        faces.push(mk_face(vec![k, nk, 8 + nk], 0, Vec::new()));
        faces.push(mk_face(vec![k, 8 + nk, 8 + k], 0, Vec::new()));
        // Inner hole wall (normal pointing inward toward origin)
        let ik = 4 + k;
        let ink = 4 + nk;
        faces.push(mk_face(vec![ink, ik, 8 + ik], 0, Vec::new()));
        faces.push(mk_face(vec![ink, 8 + ik, 8 + ink], 0, Vec::new()));
        // Top cap (+Z)
        faces.push(mk_face(vec![8 + k, 8 + nk, 8 + ink], 0, Vec::new()));
        faces.push(mk_face(vec![8 + k, 8 + ink, 8 + ik], 0, Vec::new()));
        // Bottom cap (-Z)
        faces.push(mk_face(vec![nk, k, ik], 0, Vec::new()));
        faces.push(mk_face(vec![nk, ik, ink], 0, Vec::new()));
    }
    IrMesh {
        verts,
        faces,
        materials: vec![mat_named("frame", [0.7, 0.55, 0.35, 1.0])],
        ..IrMesh::default()
    }
}

fn point_inside_convex_hull(p: Vec3, hull: &IrMesh) -> bool {
    for f in &hull.faces {
        let p0 = Vec3::from_array(hull.verts[f.verts[0]]);
        let p1 = Vec3::from_array(hull.verts[f.verts[1]]);
        let p2 = Vec3::from_array(hull.verts[f.verts[2]]);
        let n = (p1 - p0).cross(p2 - p0).normalized_or_zero();
        if n.len_sq() > 0.5 && n.dot(p - p0) > -1e-4 {
            return false;
        }
    }
    true
}

#[test]
fn test_qem_decimate_preserves_topology_materials_uvs_and_determinism() {
    let box_mesh = make_subdivided_box(1.0, 1.0, 1.0, 6, true);
    let src_diag = analyze_manifold(&box_mesh);
    assert!(src_diag.watertight && src_diag.manifold);
    let orig_mat1_area: f64 = box_mesh
        .faces
        .iter()
        .filter(|f| f.mat_id == 1)
        .map(|f| {
            let p0 = Vec3::from_array(box_mesh.verts[f.verts[0]]);
            let p1 = Vec3::from_array(box_mesh.verts[f.verts[1]]);
            let p2 = Vec3::from_array(box_mesh.verts[f.verts[2]]);
            0.5 * (p1 - p0).cross(p2 - p0).len()
        })
        .sum();

    let cfg = DecimateConfig {
        ratio: Some(0.25),
        ..DecimateConfig::default()
    };
    let r1 = decimate_mesh(&box_mesh, &cfg).unwrap();
    let r2 = decimate_mesh(&box_mesh, &cfg).unwrap();
    assert_eq!(r1.content_hash, r2.content_hash);
    assert!(r1.output_tris <= r1.input_tris / 2);
    assert!(r1.after.watertight, "decimated box must stay watertight: {:?}", r1.after);
    assert!(r1.after.manifold, "decimated box must stay manifold: {:?}", r1.after);
    assert_eq!(r1.after.boundary_edges, 0);
    assert_eq!(r1.after.non_manifold_edges, 0);

    // Material partition area preserved (no bleeding across material seam).
    let out_mat1_area: f64 = r1
        .mesh
        .faces
        .iter()
        .filter(|f| f.mat_id == 1)
        .map(|f| {
            let p0 = Vec3::from_array(r1.mesh.verts[f.verts[0]]);
            let p1 = Vec3::from_array(r1.mesh.verts[f.verts[1]]);
            let p2 = Vec3::from_array(r1.mesh.verts[f.verts[2]]);
            0.5 * (p1 - p0).cross(p2 - p0).len()
        })
        .sum();
    assert!(
        (out_mat1_area - orig_mat1_area).abs() < 1e-4,
        "material seam drifted: orig={orig_mat1_area} out={out_mat1_area}"
    );
    // Box volume stays exact under QEM.
    assert!((r1.after.signed_volume - 8.0).abs() < 1e-3);
    assert!(r1.mesh.faces.iter().all(|f| f.uvs.len() == 3));

    // Byte-identical determinism across equal-cost symmetric icosphere decimation + GLB export.
    let sphere = make_icosphere(1.0, 2);
    let scfg = DecimateConfig {
        target_tris: Some(80),
        ..DecimateConfig::default()
    };
    let s1 = DecimatePass { config: scfg.clone() }.apply_mesh(&sphere).unwrap();
    let s2 = DecimatePass { config: scfg }.apply_mesh(&sphere).unwrap();
    let g1 = write_glb_scene(
        &IrScene {
            unit: IrLengthUnit::M,
            meshes: vec![s1.clone()],
            nodes: vec![IrNode { name: "s".into(), mesh_index: Some(0), ..IrNode::default() }],
            intents: Vec::new(),
        },
        true,
    )
    .unwrap();
    let g2 = write_glb_scene(
        &IrScene {
            unit: IrLengthUnit::M,
            meshes: vec![s2],
            nodes: vec![IrNode { name: "s".into(), mesh_index: Some(0), ..IrNode::default() }],
            intents: Vec::new(),
        },
        true,
    )
    .unwrap();
    assert_eq!(g1, g2, "GLB bytes after QEM on symmetric icosphere must be byte-identical");
    let sdiag = analyze_manifold(&s1);
    assert!(sdiag.watertight && sdiag.manifold && sdiag.tris <= 80);

    // Open-boundary patch stays single manifold sheet with preserved perimeter bounds.
    let patch = make_open_patch(4.0, 8);
    let pr = decimate_mesh(
        &patch,
        &DecimateConfig {
            ratio: Some(0.4),
            preserve_boundary: true,
            ..DecimateConfig::default()
        },
    )
    .unwrap();
    assert!(pr.after.manifold);
    assert!(pr.after.boundary_edges > 0);
    assert!((pr.after.bbox_min[0] - (-2.0)).abs() < 1e-6);
    assert!((pr.after.bbox_max[0] - 2.0).abs() < 1e-6);
}

#[test]
fn test_auto_smooth_creases_uv_and_material_seams() {
    let cube = make_subdivided_box(1.0, 1.0, 1.0, 1, false);
    let hard = auto_smooth_mesh(
        &cube,
        &AutoSmoothConfig {
            crease_angle_deg: 30.0,
            split_uv_seams: true,
            split_material_seams: true,
            respect_sharp_edges: true,
            split_verts: false,
        },
    )
    .unwrap();
    assert_eq!(hard.shading_vertices, 24, "90deg cube edges split into 24 shading verts");

    let smooth = AutoSmoothPass {
        config: AutoSmoothConfig {
            crease_angle_deg: 180.0,
            split_uv_seams: false,
            split_material_seams: false,
            respect_sharp_edges: false,
            split_verts: false,
        },
    }
    .apply_mesh(&cube)
    .unwrap();
    let s_rep = auto_smooth_mesh(
        &smooth,
        &AutoSmoothConfig {
            crease_angle_deg: 180.0,
            split_uv_seams: false,
            split_material_seams: false,
            respect_sharp_edges: false,
            split_verts: true,
        },
    )
    .unwrap();
    assert_eq!(s_rep.shading_vertices, 8, "180deg without seams yields 8 smooth verts");
    assert_eq!(s_rep.mesh.verts.len(), 8);

    // Cylinder: smooth side walls except UV seam, crisp 90deg cap rims split by both angle and material.
    let cyl = make_cylinder(1.0, 2.0, 16);
    let cyl_rep = auto_smooth_mesh(&cyl, &AutoSmoothConfig::default()).unwrap();
    assert!(cyl_rep.uv_seam_edges > 0);
    assert!(cyl_rep.material_seam_edges >= 32);
    assert!(cyl_rep.soft_edges >= 14);
}

#[test]
fn test_half_edge_manifold_repair_fixes_all_defect_classes() {
    // Start from a clean unit box, then inject:
    // 1. A cracked vertex (offset by 2e-4)
    // 2. Degenerate zero-area triangle
    // 3. Duplicate triangle
    // 4. Inverted winding across entire shell + flipped single triangle
    // 5. Dangling non-manifold fin triangle attached to a cube edge
    let mut dirty = make_subdivided_box(1.0, 1.0, 1.0, 1, false);
    // Flip winding of whole cube inward.
    for f in &mut dirty.faces {
        f.verts.swap(1, 2);
    }
    // Flip one face back so winding is inconsistent too.
    dirty.faces[0].verts.swap(1, 2);
    // Crack one corner of face 1.
    let orig_v = dirty.faces[1].verts[0];
    let cracked_p = [
        dirty.verts[orig_v][0] + 2e-4,
        dirty.verts[orig_v][1],
        dirty.verts[orig_v][2],
    ];
    let cracked_id = dirty.verts.len();
    dirty.verts.push(cracked_p);
    dirty.faces[1].verts[0] = cracked_id;
    // Duplicate face 2.
    let dup = dirty.faces[2].clone();
    dirty.faces.push(dup);
    // Zero-area sliver triangle.
    let s0 = dirty.verts.len();
    dirty.verts.push([0.0, 0.0, 0.0]);
    dirty.verts.push([1.0, 0.0, 0.0]);
    dirty.verts.push([0.5, 0.0, 0.0]);
    dirty.faces.push(mk_face(vec![s0, s0 + 1, s0 + 2], 0, Vec::new()));
    // Non-manifold dangling fin attached to edge of face 3.
    let ea = dirty.faces[3].verts[0];
    let eb = dirty.faces[3].verts[1];
    let fin_tip = dirty.verts.len();
    dirty.verts.push([5.0, 5.0, 5.0]);
    dirty.faces.push(mk_face(vec![ea, eb, fin_tip], 0, Vec::new()));

    let cfg = RepairConfig {
        weld_eps: 1e-3,
        min_area: 1e-9,
        dedup_faces: true,
        fix_non_manifold: true,
        fix_winding: true,
    };
    let rep = repair_mesh(&dirty, &cfg).unwrap();
    assert!(!rep.before.watertight);
    assert!(rep.before.degenerate_faces >= 1);
    assert!(rep.before.duplicate_faces >= 1);
    assert!(rep.before.non_manifold_edges >= 1);
    assert!(rep.welded_vertices >= 1);
    assert!(rep.removed_degenerate_faces >= 1);
    assert!(rep.removed_duplicate_faces >= 1);
    assert!(rep.pruned_fin_faces >= 1);
    assert!(rep.flipped_faces >= 1);
    assert!(rep.after.watertight, "repaired mesh must be watertight: {:?}", rep.after);
    assert!(rep.after.manifold, "repaired mesh must be manifold: {:?}", rep.after);
    assert_eq!(rep.after.boundary_edges, 0);
    assert_eq!(rep.after.non_manifold_edges, 0);
    assert_eq!(rep.after.non_manifold_verts, 0);
    assert_eq!(rep.after.degenerate_faces, 0);
    assert_eq!(rep.after.duplicate_faces, 0);
    assert!(rep.after.outward_oriented);
    assert!((rep.after.signed_volume - 8.0).abs() < 1e-2);

    // Also verify RepairPass works through the mmcad-ir trait.
    let passed = RepairPass { config: cfg }.apply_mesh(&dirty).unwrap();
    assert_eq!(mesh_content_hash(&passed), mesh_content_hash(&rep.mesh));
}

#[test]
fn test_deterministic_lod_chain_monotonic_and_reproducible() {
    let sphere = make_icosphere(1.5, 3); // 1280 tris
    let cfg = LodConfig {
        levels: LodTargetSpec::Ratios(vec![0.5, 0.25, 0.125]),
        include_lod0: true,
        decimate_base: DecimateConfig::default(),
    };
    let r1 = generate_lods(&sphere, &cfg).unwrap();
    let r2 = generate_lods(&sphere, &cfg).unwrap();
    assert_eq!(r1.levels.len(), 4);
    for (a, b) in r1.levels.iter().zip(r2.levels.iter()) {
        assert_eq!(a.level, b.level);
        assert_eq!(a.output_tris, b.output_tris);
        assert_eq!(a.output_verts, b.output_verts);
        assert_eq!(a.content_hash, b.content_hash);
        assert!(a.manifold.watertight && a.manifold.manifold);
    }
    for w in r1.levels.windows(2) {
        assert!(w[1].output_tris <= w[0].output_tris);
        assert!(w[1].output_verts <= w[0].output_verts);
        assert!(w[1].max_quadric_error >= w[0].max_quadric_error);
    }
}

#[test]
fn test_convex_hull_and_acd_on_concave_shapes() {
    // 1. Direct Quickhull + vertex budget downsampling on icosphere.
    let sphere = make_icosphere(1.0, 2);
    let hull = convex_hull_points(&sphere.verts).unwrap();
    let hchk = check_convexity(&hull, 1e-4);
    assert!(hchk.is_convex && hchk.manifold_diag.watertight && hchk.manifold_diag.outward_oriented);
    let ds = downsample_convex_hull(&hull, 16).unwrap();
    assert!(ds.verts.len() <= 16);
    assert!(check_convexity(&ds, 1e-4).is_convex);

    // 2. L-bracket ACD: splits into >= 2 convex pieces matching exact solid volume closely.
    let l_mesh = make_l_bracket();
    let l_rep = decompose_convex(
        &l_mesh,
        &AcdConfig {
            max_hulls: 8,
            concavity: 0.02,
            max_vertices_per_hull: 32,
            collider_prefix: "collider_".to_string(),
        },
    )
    .unwrap();
    assert!(l_rep.all_convex_valid);
    assert!(l_rep.hulls.len() >= 2, "L-bracket must split into >=2 hulls, got {}", l_rep.hulls.len());
    assert!(
        l_rep.total_hull_volume < l_rep.convex_hull_volume * 0.9,
        "L-bracket ACD volume {:.4} must beat convex hull {:.4}",
        l_rep.total_hull_volume,
        l_rep.convex_hull_volume
    );
    assert!(
        !l_rep
            .hulls
            .iter()
            .any(|h| point_inside_convex_hull(Vec3::new(1.5, 1.5, 0.0), &h.mesh)),
        "L-bracket concave corner void must stay empty"
    );
    for h in &l_rep.hulls {
        assert!(h.convexity.is_convex && h.convexity.manifold_diag.watertight && h.convexity.manifold_diag.outward_oriented);
        assert!(h.verts <= 32);
    }

    // 3. U-channel ACD: keeps channel trough empty.
    let u_mesh = make_u_channel();
    let u_rep = decompose_convex(
        &u_mesh,
        &AcdConfig {
            max_hulls: 8,
            concavity: 0.02,
            max_vertices_per_hull: 32,
            collider_prefix: "col_".to_string(),
        },
    )
    .unwrap();
    assert!(u_rep.all_convex_valid);
    assert!(u_rep.hulls.len() >= 3, "U-channel must split into >=3 hulls, got {}", u_rep.hulls.len());
    assert!(
        !u_rep
            .hulls
            .iter()
            .any(|h| point_inside_convex_hull(Vec3::new(1.5, 1.25, 0.0), &h.mesh)),
        "U-channel interior trough must stay outside all convex hulls"
    );

    // 4. Hollow square frame (genus-1 through-hole): keeps center hole empty!
    let frame = make_hollow_frame();
    let f_rep = decompose_convex(
        &frame,
        &AcdConfig {
            max_hulls: 12,
            concavity: 0.02,
            max_vertices_per_hull: 32,
            collider_prefix: "collider_".to_string(),
        },
    )
    .unwrap();
    assert!(f_rep.all_convex_valid);
    assert!(f_rep.hulls.len() >= 4, "hollow frame must split into >=4 hulls, got {}", f_rep.hulls.len());
    assert!(
        !f_rep
            .hulls
            .iter()
            .any(|h| point_inside_convex_hull(Vec3::new(0.0, 0.0, 0.0), &h.mesh)),
        "hollow frame central bore must stay outside all convex hulls"
    );

    // 5. Combined visual + collider GLB scene round-trip.
    let vis_scene = IrScene {
        unit: IrLengthUnit::M,
        meshes: vec![l_mesh],
        nodes: vec![IrNode {
            name: "l_bracket".to_string(),
            mesh_index: Some(0),
            transform: IrTransform::default(),
            parent: None,
            sockets: Vec::new(),
            extras: Vec::new(),
            is_instance: false,
        }],
        intents: Vec::new(),
    };
    let combined = embed_colliders_in_scene(&vis_scene, &l_rep.hulls);
    let glb = write_glb_scene(&combined, true).unwrap();
    let rt = read_glb_scene(&glb, None).unwrap();
    assert_eq!(rt.nodes.len(), 1 + l_rep.hulls.len());
    assert_eq!(
        extras_get(&rt.nodes[0].extras, "mmcad_role"),
        Some(&IrExtraVal::Str("visual".to_string()))
    );
    assert_eq!(
        extras_get(&rt.nodes[1].extras, "mmcad_role"),
        Some(&IrExtraVal::Str("collider".to_string()))
    );
}

#[test]
fn bench_conditioning_release_metrics() {
    let sphere_hi = make_icosphere(1.0, 4); // 5120 tris
    let t0 = Instant::now();
    let dec = decimate_mesh(
        &sphere_hi,
        &DecimateConfig {
            target_tris: Some(1024),
            ..DecimateConfig::default()
        },
    )
    .unwrap();
    let dec_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let rep = repair_mesh(&sphere_hi, &RepairConfig::default()).unwrap();
    let sm = auto_smooth_mesh(&rep.mesh, &AutoSmoothConfig::default()).unwrap();
    let rep_sm_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let lods = generate_lods(
        &sphere_hi,
        &LodConfig {
            levels: LodTargetSpec::Ratios(vec![0.5, 0.25, 0.125]),
            include_lod0: true,
            decimate_base: DecimateConfig::default(),
        },
    )
    .unwrap();
    let lod_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let l_br = make_l_bracket();
    let u_ch = make_u_channel();
    let frame = make_hollow_frame();
    let acd_cfg = AcdConfig {
        max_hulls: 12,
        concavity: 0.02,
        max_vertices_per_hull: 32,
        collider_prefix: "collider_".to_string(),
    };
    let t3 = Instant::now();
    let l_acd = decompose_convex(&l_br, &acd_cfg).unwrap();
    let l_ms = t3.elapsed().as_secs_f64() * 1000.0;
    let t4 = Instant::now();
    let u_acd = decompose_convex(&u_ch, &acd_cfg).unwrap();
    let u_ms = t4.elapsed().as_secs_f64() * 1000.0;
    let t5 = Instant::now();
    let f_acd = decompose_convex(&frame, &acd_cfg).unwrap();
    let f_ms = t5.elapsed().as_secs_f64() * 1000.0;

    println!(
        "BENCH decimate: {}->{} tris in {:.2}ms (WT={} max_q={:.6} max_s={:.6} rms_s={:.6})",
        dec.input_tris, dec.output_tris, dec_ms, dec.after.watertight, dec.max_quadric_error, dec.max_surface_error, dec.rms_surface_error
    );
    println!(
        "BENCH repair+auto_smooth: {} tris, shading_v={} in {:.2}ms (WT={})",
        rep.after.tris, sm.shading_vertices, rep_sm_ms, rep.after.watertight
    );
    println!(
        "BENCH lod_chain (4 levels from {} tris): {:?} in {:.2}ms",
        lods.source_tris,
        lods.levels.iter().map(|l| l.output_tris).collect::<Vec<_>>(),
        lod_ms
    );
    println!(
        "BENCH acd L-bracket: {} hulls (vol {:.3}/{:.3} vs hull {:.3}) in {:.2}ms",
        l_acd.hulls.len(), l_acd.total_hull_volume, l_acd.source_volume, l_acd.convex_hull_volume, l_ms
    );
    println!(
        "BENCH acd U-channel: {} hulls (vol {:.3}/{:.3} vs hull {:.3}) in {:.2}ms",
        u_acd.hulls.len(), u_acd.total_hull_volume, u_acd.source_volume, u_acd.convex_hull_volume, u_ms
    );
    println!(
        "BENCH acd hollow-frame: {} hulls (vol {:.3}/{:.3} vs hull {:.3}) in {:.2}ms",
        f_acd.hulls.len(), f_acd.total_hull_volume, f_acd.source_volume, f_acd.convex_hull_volume, f_ms
    );
}

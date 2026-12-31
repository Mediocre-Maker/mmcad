//! Regression tests covering all 7 blocking defects and 6 polish items
//! identified in the independent blind audit of `mmcad-mesh`.

use mmcad_ir::{IrFace, IrLengthUnit, IrMaterial, IrMesh, IrNode, IrScene, IrTransform};
use mmcad_mesh::acd::{decompose_convex, embed_colliders_in_scene, AcdConfig, HullPiece};
use mmcad_mesh::bvh::point_triangle_dist_sq;
use mmcad_mesh::decimate::{decimate_mesh, DecimateConfig};
use mmcad_mesh::hull::convex_hull_points;
use mmcad_mesh::io::{read_glb_scene, read_obj_scene, write_glb_scene, write_obj_scene, write_scene_file};
use mmcad_mesh::json::{parse_json, JsonVal};
use mmcad_mesh::lod::{generate_scene_lods, LodConfig, LodTargetSpec};
use mmcad_mesh::math::Vec3;
use mmcad_mesh::topology::{analyze_manifold, check_convexity};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_mmcad-mesh")
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mmcad_mesh_audit_reg_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mk_face(verts: Vec<usize>) -> IrFace {
    IrFace {
        verts,
        lineage: 0,
        op_id: 0,
        tags: Vec::new(),
        mat_id: 0,
        crease_encode: 0,
        weighted_flag: 0,
        part_group: 0,
        slot: None,
        uvs: Vec::new(),
        uvs2: Vec::new(),
        normals: Vec::new(),
        colors: Vec::new(),
    }
}

fn make_box_mesh(hx: f64, hy: f64, hz: f64) -> IrMesh {
    let verts = vec![
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ];
    let tris = [
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5],
        [3, 0, 4], [3, 4, 7],
    ];
    IrMesh {
        verts,
        faces: tris.into_iter().map(|t| mk_face(t.to_vec())).collect(),
        materials: vec![IrMaterial::default()],
        ..IrMesh::default()
    }
}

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
        let mut cache: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut next = Vec::with_capacity(tris.len() * 4);
        let mut mid = |a: usize, b: usize, vs: &mut Vec<[f64; 3]>| -> usize {
            let key = if a < b { (a, b) } else { (b, a) };
            *cache.entry(key).or_insert_with(|| {
                let p = (Vec3::from_array(vs[a]) + Vec3::from_array(vs[b])) * 0.5;
                let id = vs.len();
                vs.push((p.normalized_or_zero() * radius).to_array());
                id
            })
        };
        for [a, b, c] in tris {
            let ab = mid(a, b, &mut verts);
            let bc = mid(b, c, &mut verts);
            let ca = mid(c, a, &mut verts);
            next.push([a, ab, ca]);
            next.push([b, bc, ab]);
            next.push([c, ca, bc]);
            next.push([ab, bc, ca]);
        }
        tris = next;
    }
    IrMesh {
        verts,
        faces: tris.into_iter().map(|t| mk_face(t.to_vec())).collect(),
        materials: vec![IrMaterial::default()],
        ..IrMesh::default()
    }
}

fn make_quad_panel() -> IrMesh {
    IrMesh {
        verts: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        faces: vec![mk_face(vec![0, 1, 2]), mk_face(vec![0, 2, 3])],
        materials: vec![IrMaterial::default()],
        ..IrMesh::default()
    }
}

fn assert_single_json_line(stdout: &[u8]) -> JsonVal {
    let txt = String::from_utf8(stdout.to_vec()).unwrap();
    let trimmed = txt.trim();
    assert_eq!(trimmed.lines().count(), 1, "expected 1 JSON line, got:\n{txt}");
    parse_json(trimmed).expect("stdout must be valid JSON")
}

fn build_glb(json_obj: &JsonVal, bin: &[u8]) -> Vec<u8> {
    let mut jb = json_obj.to_compact_string().into_bytes();
    while !jb.len().is_multiple_of(4) {
        jb.push(b' ');
    }
    let mut bb = bin.to_vec();
    while !bb.len().is_multiple_of(4) {
        bb.push(0);
    }
    let total = 12 + 8 + jb.len() + 8 + bb.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&jb);
    out.extend_from_slice(&(bb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bb);
    out
}

#[test]
fn test_blocking1_multimesh_lod_no_panic() {
    let dir = temp_dir("b1");
    let sphere = make_icosphere(1.0, 2); // 320 tris
    let bx = make_box_mesh(0.5, 0.5, 0.5); // 12 tris
    let quad = make_quad_panel(); // 2 tris

    // Case A: sphere + 12-tri box under --targets 50,20,10 (CLI + lib)
    let scene_a = IrScene {
        unit: IrLengthUnit::M,
        meshes: vec![sphere.clone(), bx],
        nodes: vec![
            IrNode { name: "sphere".into(), mesh_index: Some(0), ..IrNode::default() },
            IrNode {
                name: "box".into(),
                mesh_index: Some(1),
                transform: IrTransform { translation: [3.0, 0.0, 0.0], rotation_deg: [0.0; 3], scale: [1.0; 3] },
                ..IrNode::default()
            },
        ],
        intents: Vec::new(),
    };
    let glb_a = dir.join("multi_a.glb");
    write_scene_file(&scene_a, &glb_a, true, false).unwrap();
    let out_a = Command::new(bin())
        .args(["lod", glb_a.to_str().unwrap(), "--targets", "50,20,10", "--json"])
        .output()
        .unwrap();
    assert_eq!(out_a.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out_a.stderr));
    let ja = assert_single_json_line(&out_a.stdout);
    assert_eq!(ja.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(ja.get("levels").and_then(JsonVal::as_array).unwrap().len(), 3);

    // Case B: sphere + 2-tri quad under default --ratios 0.5,0.25,0.125
    let scene_b = IrScene {
        unit: IrLengthUnit::M,
        meshes: vec![sphere.clone(), quad.clone()],
        nodes: vec![
            IrNode { name: "sphere".into(), mesh_index: Some(0), ..IrNode::default() },
            IrNode { name: "panel".into(), mesh_index: Some(1), ..IrNode::default() },
        ],
        intents: Vec::new(),
    };
    let (lod_scenes_b, rep_b) = generate_scene_lods(&scene_b, &LodConfig::default()).unwrap();
    assert_eq!(lod_scenes_b.len(), 3);
    assert_eq!(rep_b.levels.len(), 3);

    // Case C: reversed mesh order (2-tri quad first, sphere second) still yields all 3 levels!
    let scene_c = IrScene {
        unit: IrLengthUnit::M,
        meshes: vec![quad, sphere],
        nodes: vec![
            IrNode { name: "panel".into(), mesh_index: Some(0), ..IrNode::default() },
            IrNode { name: "sphere".into(), mesh_index: Some(1), ..IrNode::default() },
        ],
        intents: Vec::new(),
    };
    let (lod_scenes_c, rep_c) = generate_scene_lods(&scene_c, &LodConfig {
        levels: LodTargetSpec::Ratios(vec![0.5, 0.25, 0.125]),
        include_lod0: true,
        decimate_base: DecimateConfig::default(),
    })
    .unwrap();
    assert_eq!(lod_scenes_c.len(), 4);
    assert_eq!(rep_c.levels.len(), 4);
    for (li, (idx, _)) in lod_scenes_c.iter().enumerate() {
        assert_eq!(*idx, li);
        assert_eq!(rep_c.levels[li].level, li);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_blocking2_and_polish1_max_hulls_and_dup_names() {
    let dir = temp_dir("b2");
    let b0 = make_box_mesh(0.5, 0.5, 0.5);
    let scene = IrScene {
        unit: IrLengthUnit::M,
        meshes: vec![b0],
        nodes: vec![
            IrNode { name: "part_a".into(), mesh_index: Some(0), ..IrNode::default() },
            IrNode {
                name: "part_b".into(),
                mesh_index: Some(0),
                transform: IrTransform { translation: [3.0, 0.0, 0.0], rotation_deg: [0.0; 3], scale: [1.0; 3] },
                ..IrNode::default()
            },
            IrNode {
                name: "part_c".into(),
                mesh_index: Some(0),
                transform: IrTransform { translation: [6.0, 0.0, 0.0], rotation_deg: [0.0; 3], scale: [1.0; 3] },
                ..IrNode::default()
            },
        ],
        intents: Vec::new(),
    };
    let glb = dir.join("three.glb");
    write_scene_file(&scene, &glb, true, false).unwrap();

    for cap in [1usize, 2usize] {
        let out = Command::new(bin())
            .args(["hulls", glb.to_str().unwrap(), "--max-hulls", &cap.to_string(), "--json"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(0));
        let j = assert_single_json_line(&out.stdout);
        assert_eq!(j.get("hull_count").and_then(JsonVal::as_usize), Some(cap));
        assert_eq!(j.get("all_convex_valid").and_then(JsonVal::as_bool), Some(true));
    }

    // Polish #1: duplicate HullPiece::name values produce unique IrNode names.
    let rep = decompose_convex(&make_box_mesh(0.5, 0.5, 0.5), &AcdConfig { max_hulls: 1, ..AcdConfig::default() }).unwrap();
    let h0 = rep.hulls[0].clone();
    let h1 = HullPiece { index: 1, ..h0.clone() };
    let h2 = HullPiece { index: 2, ..h0.clone() };
    let embedded = embed_colliders_in_scene(
        &IrScene {
            unit: IrLengthUnit::M,
            meshes: vec![make_box_mesh(0.5, 0.5, 0.5)],
            nodes: vec![IrNode { name: "collider_0".into(), mesh_index: Some(0), ..IrNode::default() }],
            intents: Vec::new(),
        },
        &[h0, h1, h2],
    );
    assert!(embedded.validate().is_ok(), "embedded duplicate collider names must stay valid");
    assert_eq!(embedded.nodes.len(), 4);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_blocking3_and_polish4_instancing_quantize_and_obj_transforms() {
    let dir = temp_dir("b3");
    // 1. 3-instance scene sharing 1 prototype box (36 total tris, 3 shells, x in [-2.5, 2.5]).
    let inst_scene = IrScene {
        unit: IrLengthUnit::M,
        meshes: vec![make_box_mesh(0.5, 0.5, 0.5)],
        nodes: vec![
            IrNode {
                name: "a".into(),
                mesh_index: Some(0),
                transform: IrTransform { translation: [-2.0, 0.0, 0.0], rotation_deg: [0.0; 3], scale: [1.0; 3] },
                ..IrNode::default()
            },
            IrNode {
                name: "b".into(),
                mesh_index: Some(0),
                transform: IrTransform { translation: [2.0, 0.0, 0.0], rotation_deg: [0.0; 3], scale: [1.0; 3] },
                ..IrNode::default()
            },
            IrNode {
                name: "c".into(),
                mesh_index: Some(0),
                transform: IrTransform { translation: [0.0, 2.0, 0.0], rotation_deg: [0.0; 3], scale: [1.0; 3] },
                ..IrNode::default()
            },
        ],
        intents: Vec::new(),
    };
    let inst_glb = dir.join("inst.glb");
    write_scene_file(&inst_scene, &inst_glb, true, false).unwrap();

    let insp = Command::new(bin())
        .args(["inspect", inst_glb.to_str().unwrap(), "--max-tris", "20", "--json"])
        .output()
        .unwrap();
    assert_eq!(insp.status.code(), Some(2), "instanced 36-tri scene must fail --max-tris 20");
    let ij = assert_single_json_line(&insp.stdout);
    let diag = ij.get("diagnostics").unwrap();
    assert_eq!(diag.get("tris").and_then(JsonVal::as_usize), Some(36));
    assert_eq!(diag.get("shells").and_then(JsonVal::as_usize), Some(3));

    // OBJ export applies world transforms.
    let obj_out = dir.join("inst.obj");
    let rep_out = Command::new(bin())
        .args(["repair", inst_glb.to_str().unwrap(), "--out", obj_out.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(rep_out.status.code(), Some(0));
    let rt_obj = read_obj_scene(&fs::read(&obj_out).unwrap()).unwrap();
    let max_x = rt_obj.meshes.iter().flat_map(|m| m.verts.iter()).map(|v| v[0]).fold(f64::NEG_INFINITY, f64::max);
    let min_x = rt_obj.meshes.iter().flat_map(|m| m.verts.iter()).map(|v| v[0]).fold(f64::INFINITY, f64::min);
    assert!(min_x < -2.4 && max_x > 2.4, "OBJ bounds must span translated instances: [{min_x}, {max_x}]");

    // 2. Quantized node scale yields accurate world-space volume (~1.0, not 65535^3).
    let q_unit = 1.0 / 65535.0;
    let q_scene = IrScene {
        unit: IrLengthUnit::M,
        meshes: vec![make_box_mesh(32767.5, 32767.5, 32767.5)],
        nodes: vec![IrNode {
            name: "quant_box".into(),
            mesh_index: Some(0),
            transform: IrTransform { translation: [0.0; 3], rotation_deg: [0.0; 3], scale: [q_unit; 3] },
            ..IrNode::default()
        }],
        intents: Vec::new(),
    };
    let q_glb = dir.join("quant.glb");
    write_scene_file(&q_scene, &q_glb, true, false).unwrap();
    let q_insp = Command::new(bin())
        .args(["inspect", q_glb.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(q_insp.status.code(), Some(0));
    let qj = assert_single_json_line(&q_insp.stdout);
    let vol = qj.get("diagnostics").unwrap().get("signed_volume").and_then(JsonVal::as_f64).unwrap();
    assert!((vol - 1.0).abs() < 1e-4, "expected scaled unit volume ~1.0, got {vol}");

    // 3. Polish #4 + BLOCKING-3b: negative-determinant matrix node preserves mirror & outward winding in OBJ.
    let raw_box = make_box_mesh(0.5, 0.5, 0.5);
    let mut bin_buf = Vec::new();
    for v in &raw_box.verts {
        for &c in v {
            bin_buf.extend_from_slice(&(c as f32).to_le_bytes());
        }
    }
    let idx_off = bin_buf.len();
    for f in &raw_box.faces {
        for &vi in &f.verts {
            bin_buf.extend_from_slice(&(vi as u16).to_le_bytes());
        }
    }
    let gltf = JsonVal::obj(vec![
        ("asset", JsonVal::obj(vec![("version", JsonVal::Str("2.0".into()))])),
        ("scene", JsonVal::usize_val(0)),
        ("scenes", JsonVal::Arr(vec![JsonVal::obj(vec![("nodes", JsonVal::Arr(vec![JsonVal::usize_val(0)]))])])),
        ("nodes", JsonVal::Arr(vec![JsonVal::obj(vec![
            ("name", JsonVal::Str("mirrored".into())),
            ("mesh", JsonVal::usize_val(0)),
            ("matrix", JsonVal::Arr(vec![
                JsonVal::num(-2.0), JsonVal::num(0.0), JsonVal::num(0.0), JsonVal::num(0.0),
                JsonVal::num(0.0), JsonVal::num(1.0), JsonVal::num(0.0), JsonVal::num(0.0),
                JsonVal::num(0.0), JsonVal::num(0.0), JsonVal::num(1.0), JsonVal::num(0.0),
                JsonVal::num(3.0), JsonVal::num(0.0), JsonVal::num(0.0), JsonVal::num(1.0),
            ])),
        ])])),
        ("meshes", JsonVal::Arr(vec![JsonVal::obj(vec![("primitives", JsonVal::Arr(vec![JsonVal::obj(vec![
            ("attributes", JsonVal::obj(vec![("POSITION", JsonVal::usize_val(0))])),
            ("indices", JsonVal::usize_val(1)),
        ])]))])])),
        ("accessors", JsonVal::Arr(vec![
            JsonVal::obj(vec![("bufferView", JsonVal::usize_val(0)), ("componentType", JsonVal::Num(5126.0)), ("count", JsonVal::usize_val(8)), ("type", JsonVal::Str("VEC3".into()))]),
            JsonVal::obj(vec![("bufferView", JsonVal::usize_val(1)), ("componentType", JsonVal::Num(5123.0)), ("count", JsonVal::usize_val(36)), ("type", JsonVal::Str("SCALAR".into()))]),
        ])),
        ("bufferViews", JsonVal::Arr(vec![
            JsonVal::obj(vec![("buffer", JsonVal::usize_val(0)), ("byteOffset", JsonVal::usize_val(0)), ("byteLength", JsonVal::usize_val(idx_off))]),
            JsonVal::obj(vec![("buffer", JsonVal::usize_val(0)), ("byteOffset", JsonVal::usize_val(idx_off)), ("byteLength", JsonVal::usize_val(bin_buf.len() - idx_off))]),
        ])),
        ("buffers", JsonVal::Arr(vec![JsonVal::obj(vec![("byteLength", JsonVal::usize_val(bin_buf.len()))])])),
    ]);
    let mir_glb = build_glb(&gltf, &bin_buf);
    let mir_scene = read_glb_scene(&mir_glb, Some(false)).unwrap();
    assert!(mir_scene.nodes[0].transform.scale[0] < 0.0, "negative determinant scale must be preserved");
    let mir_obj = write_obj_scene(&mir_scene).unwrap();
    let mir_rt = read_obj_scene(&mir_obj).unwrap();
    let mdiag = analyze_manifold(&mir_rt.meshes[0]);
    assert!(mdiag.outward_oriented && mdiag.signed_volume > 1.9, "mirrored OBJ must stay outward-wound with vol ~2.0, got {:?}", mdiag);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_blocking4_decimate_no_preserve_boundary_prevents_bowtie() {
    let ribbon_obj = "\
v 1 0 0
v 2 1 0
v 2 -0.3 0
v 3 0.4 0
v 0 0.2 0
v 1 1.2 0
v 0 1.1 0
v 3 1.3 0
f 1 2 6
f 1 3 2
f 5 1 6
f 5 6 7
f 3 4 2
f 4 8 2
";
    // Without --strict: exit 0, cleanly decimated 1-shell open manifold ribbon (no bowtie).
    let mut child = Command::new(bin())
        .args(["decimate", "-", "--no-preserve-boundary", "--target-tris", "4", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(ribbon_obj.as_bytes()).unwrap();
    drop(child.stdin.take());
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(0), "stdout={} stderr={}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let j = assert_single_json_line(&out.stdout);
    let after = j.get("after").unwrap();
    assert_eq!(after.get("manifold").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(after.get("non_manifold_verts").and_then(JsonVal::as_usize), Some(0));
    assert_eq!(after.get("non_manifold_edges").and_then(JsonVal::as_usize), Some(0));
    assert_eq!(after.get("shells").and_then(JsonVal::as_usize), Some(1));

    // With --strict: exit 2 because the open ribbon is not watertight, while still manifold (NMV=0).
    let mut child_s = Command::new(bin())
        .args(["decimate", "-", "--no-preserve-boundary", "--target-tris", "4", "--strict", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child_s.stdin.as_mut().unwrap().write_all(ribbon_obj.as_bytes()).unwrap();
    drop(child_s.stdin.take());
    let out_s = child_s.wait_with_output().unwrap();
    assert_eq!(out_s.status.code(), Some(2));
    let js = assert_single_json_line(&out_s.stdout);
    let after_s = js.get("after").unwrap();
    assert_eq!(after_s.get("manifold").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(after_s.get("non_manifold_verts").and_then(JsonVal::as_usize), Some(0));
    assert_eq!(after_s.get("non_manifold_edges").and_then(JsonVal::as_usize), Some(0));
    assert_eq!(after_s.get("watertight").and_then(JsonVal::as_bool), Some(false));
}

#[test]
fn test_blocking5_glb_vec3_color_and_bufferview_bounds() {
    let dir = temp_dir("b5");
    // 4-vert tetrahedron with VEC3 COLOR_0 immediately followed by NORMAL.
    let pos: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let col: [[f32; 3]; 4] = [[0.25, 0.5, 0.75]; 4];
    let nrm: [[f32; 3]; 4] = [[0.0, 0.0, 1.0]; 4];
    let idx: [u16; 12] = [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3];

    let mut bin_buf = Vec::new();
    let p_off = bin_buf.len();
    for v in &pos { for &c in v { bin_buf.extend_from_slice(&c.to_le_bytes()); } }
    let p_len = bin_buf.len() - p_off;
    let c_off = bin_buf.len();
    for v in &col { for &c in v { bin_buf.extend_from_slice(&c.to_le_bytes()); } }
    let c_len = bin_buf.len() - c_off;
    let n_off = bin_buf.len();
    for v in &nrm { for &c in v { bin_buf.extend_from_slice(&c.to_le_bytes()); } }
    let n_len = bin_buf.len() - n_off;
    let i_off = bin_buf.len();
    for &x in &idx { bin_buf.extend_from_slice(&x.to_le_bytes()); }
    let i_len = bin_buf.len() - i_off;

    let gltf = JsonVal::obj(vec![
        ("asset", JsonVal::obj(vec![("version", JsonVal::Str("2.0".into()))])),
        ("scene", JsonVal::usize_val(0)),
        ("scenes", JsonVal::Arr(vec![JsonVal::obj(vec![("nodes", JsonVal::Arr(vec![JsonVal::usize_val(0)]))])])),
        ("nodes", JsonVal::Arr(vec![JsonVal::obj(vec![("name", JsonVal::Str("tet".into())), ("mesh", JsonVal::usize_val(0))])])),
        ("meshes", JsonVal::Arr(vec![JsonVal::obj(vec![("primitives", JsonVal::Arr(vec![JsonVal::obj(vec![
            ("attributes", JsonVal::obj(vec![
                ("POSITION", JsonVal::usize_val(0)),
                ("COLOR_0", JsonVal::usize_val(1)),
                ("NORMAL", JsonVal::usize_val(2)),
            ])),
            ("indices", JsonVal::usize_val(3)),
        ])]))])])),
        ("accessors", JsonVal::Arr(vec![
            JsonVal::obj(vec![("bufferView", JsonVal::usize_val(0)), ("componentType", JsonVal::Num(5126.0)), ("count", JsonVal::usize_val(4)), ("type", JsonVal::Str("VEC3".into()))]),
            JsonVal::obj(vec![("bufferView", JsonVal::usize_val(1)), ("componentType", JsonVal::Num(5126.0)), ("count", JsonVal::usize_val(4)), ("type", JsonVal::Str("VEC3".into()))]),
            JsonVal::obj(vec![("bufferView", JsonVal::usize_val(2)), ("componentType", JsonVal::Num(5126.0)), ("count", JsonVal::usize_val(4)), ("type", JsonVal::Str("VEC3".into()))]),
            JsonVal::obj(vec![("bufferView", JsonVal::usize_val(3)), ("componentType", JsonVal::Num(5123.0)), ("count", JsonVal::usize_val(12)), ("type", JsonVal::Str("SCALAR".into()))]),
        ])),
        ("bufferViews", JsonVal::Arr(vec![
            JsonVal::obj(vec![("buffer", JsonVal::usize_val(0)), ("byteOffset", JsonVal::usize_val(p_off)), ("byteLength", JsonVal::usize_val(p_len))]),
            JsonVal::obj(vec![("buffer", JsonVal::usize_val(0)), ("byteOffset", JsonVal::usize_val(c_off)), ("byteLength", JsonVal::usize_val(c_len))]),
            JsonVal::obj(vec![("buffer", JsonVal::usize_val(0)), ("byteOffset", JsonVal::usize_val(n_off)), ("byteLength", JsonVal::usize_val(n_len))]),
            JsonVal::obj(vec![("buffer", JsonVal::usize_val(0)), ("byteOffset", JsonVal::usize_val(i_off)), ("byteLength", JsonVal::usize_val(i_len))]),
        ])),
        ("buffers", JsonVal::Arr(vec![JsonVal::obj(vec![("byteLength", JsonVal::usize_val(bin_buf.len()))])])),
    ]);
    let glb_bytes = build_glb(&gltf, &bin_buf);
    let in_p = dir.join("vec3_col.glb");
    let out_p = dir.join("vec3_col_out.glb");
    fs::write(&in_p, &glb_bytes).unwrap();
    let res = Command::new(bin())
        .args(["repair", in_p.to_str().unwrap(), "--out", out_p.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(res.status.code(), Some(0));
    let rt = read_glb_scene(&fs::read(&out_p).unwrap(), None).unwrap();
    for f in &rt.meshes[0].faces {
        assert_eq!(f.colors.len(), 3);
        for c in &f.colors {
            assert_eq!(*c, [0.25, 0.5, 0.75, 1.0], "VEC3 COLOR_0 corrupted during round-trip");
        }
    }

    // Overread guard: bufferView.byteLength smaller than accessor count * elem_sz (while < bin.len()).
    let mut bad_gltf = gltf.clone();
    if let JsonVal::Obj(ref mut root) = bad_gltf {
        if let Some((_, JsonVal::Arr(bvs))) = root.iter_mut().find(|(k, _)| k == "bufferViews") {
            bvs[1].obj_push("byteLength", JsonVal::usize_val(12)); // only 1 VEC3 fits, not 4
        }
    }
    let bad_glb = build_glb(&bad_gltf, &bin_buf);
    let err = read_glb_scene(&bad_glb, None).unwrap_err();
    assert!(err.contains("bufferView.byteLength"), "expected byteLength error, got: {err}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_blocking6_sub_millimeter_hulls_and_convexity() {
    let dir = temp_dir("b6");
    // 0.1 mm cube expressed in glTF meters (side = 1e-4 m, vol = 1e-12 m^3).
    let tiny = make_box_mesh(5e-5, 5e-5, 5e-5);
    let hull = convex_hull_points(&tiny.verts).unwrap();
    assert!(check_convexity(&hull, 1e-4).is_convex);

    let tiny_glb = dir.join("tiny.glb");
    write_scene_file(
        &IrScene {
            unit: IrLengthUnit::M,
            meshes: vec![tiny],
            nodes: vec![IrNode { name: "tiny".into(), mesh_index: Some(0), ..IrNode::default() }],
            intents: Vec::new(),
        },
        &tiny_glb,
        true,
        false,
    )
    .unwrap();
    let out = Command::new(bin())
        .args(["hulls", tiny_glb.to_str().unwrap(), "--strict", "--json"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "stdout={} stderr={}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let j = assert_single_json_line(&out.stdout);
    assert_eq!(j.get("all_convex_valid").and_then(JsonVal::as_bool), Some(true));

    // Also test a 1e-4 m L-bracket through ACD.
    let s = 1e-4;
    let poly = [[0.0, 0.0], [2.0 * s, 0.0], [2.0 * s, 0.5 * s], [0.5 * s, 0.5 * s], [0.5 * s, 2.0 * s], [0.0, 2.0 * s]];
    let mut verts = Vec::new();
    for &[x, y] in &poly { verts.push([x, y, -0.3 * s]); }
    for &[x, y] in &poly { verts.push([x, y, 0.3 * s]); }
    let mut faces = Vec::new();
    for i in 0..6 {
        let ni = (i + 1) % 6;
        faces.push(mk_face(vec![i, ni, 6 + ni]));
        faces.push(mk_face(vec![i, 6 + ni, 6 + i]));
    }
    for &[a, b, c] in &[[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]] {
        faces.push(mk_face(vec![6 + a, 6 + b, 6 + c]));
        faces.push(mk_face(vec![a, c, b]));
    }
    let tiny_l = IrMesh { verts, faces, materials: vec![IrMaterial::default()], ..IrMesh::default() };
    let acd = decompose_convex(&tiny_l, &AcdConfig { max_hulls: 4, concavity: 0.05, max_vertices_per_hull: 32, collider_prefix: "c_".into() }).unwrap();
    assert!(acd.all_convex_valid && acd.hulls.len() >= 2);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_blocking7_and_polish3_5_6_degenerate_bvh_and_schema() {
    let p = Vec3::new(0.0, 0.5, 1.0);
    let a = Vec3::new(0.0, 0.0, 0.0);
    let b = Vec3::new(0.0, 1.0, 0.0);
    for tri in [(a, a, b), (a, b, a), (b, a, a), (a, a, a)] {
        let d2 = point_triangle_dist_sq(p, tri.0, tri.1, tri.2);
        assert!(d2.is_finite(), "point_triangle_dist_sq returned non-finite {d2}");
    }

    let deg_obj = "v 0 0 0\nv 0 1 0\nv 0 2 0\nf 1 1 2\nf 2 2 3\n";
    let mut child = Command::new(bin())
        .args(["decimate", "-", "--target-tris", "1", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(deg_obj.as_bytes()).unwrap();
    drop(child.stdin.take());
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    let j = assert_single_json_line(&out.stdout);
    assert!(j.get("max_surface_error").and_then(JsonVal::as_f64).is_some(), "max_surface_error must be numeric, not null");
    assert!(j.get("rms_surface_error").and_then(JsonVal::as_f64).is_some(), "rms_surface_error must be numeric, not null");

    // Polish #3: quad mesh decimate fast-path returns matching triangulated after == before.
    let quad = IrMesh {
        verts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        faces: vec![mk_face(vec![0, 1, 2, 3])],
        materials: vec![IrMaterial::default()],
        ..IrMesh::default()
    };
    let drep = decimate_mesh(&quad, &DecimateConfig { ratio: Some(1.0), ..DecimateConfig::default() }).unwrap();
    assert_eq!(drep.after, drep.before);
    assert_eq!(drep.after.faces, 2);

    // Polish #5: write_glb_scene refuses empty-face meshes instead of emitting `"primitives": []`.
    let empty_scene = IrScene {
        unit: IrLengthUnit::M,
        meshes: vec![IrMesh { verts: vec![[0.0; 3]], faces: Vec::new(), ..IrMesh::default() }],
        nodes: vec![IrNode { name: "empty".into(), mesh_index: Some(0), ..IrNode::default() }],
        intents: Vec::new(),
    };
    assert!(write_glb_scene(&empty_scene, true).is_err());

    // Polish #6: schema --json lists -o, --yup, and --no-yup consistently.
    let s_out = Command::new(bin()).args(["schema", "--json"]).output().unwrap();
    let sj = assert_single_json_line(&s_out.stdout);
    let cmds = sj.get("commands").and_then(JsonVal::as_array).unwrap();
    for cname in ["repair", "auto-smooth", "decimate", "hulls"] {
        let flags: Vec<&str> = cmds
            .iter()
            .find(|c| c.get("name").and_then(JsonVal::as_str) == Some(cname))
            .unwrap()
            .get("flags")
            .and_then(JsonVal::as_array)
            .unwrap()
            .iter()
            .filter_map(JsonVal::as_str)
            .collect();
        for req in ["-o", "--yup", "--no-yup"] {
            assert!(flags.contains(&req), "schema for {cname} missing {req}");
        }
    }
    let lod_flags: Vec<&str> = cmds
        .iter()
        .find(|c| c.get("name").and_then(JsonVal::as_str) == Some("lod"))
        .unwrap()
        .get("flags")
        .and_then(JsonVal::as_array)
        .unwrap()
        .iter()
        .filter_map(JsonVal::as_str)
        .collect();
    assert!(lod_flags.contains(&"--yup") && lod_flags.contains(&"--no-yup"));
}

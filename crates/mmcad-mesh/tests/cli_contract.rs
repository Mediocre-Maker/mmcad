use mmcad_ir::{IrFace, IrLengthUnit, IrMaterial, IrMesh, IrNode, IrScene, IrTransform};
use mmcad_mesh::io::write_scene_file;
use mmcad_mesh::json::parse_json;
use std::fs::{self, File};
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_mmcad-mesh")
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mmcad_mesh_cli_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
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
        faces: tris
            .into_iter()
            .map(|t| IrFace {
                verts: t.to_vec(),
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
            })
            .collect(),
        materials: vec![IrMaterial::default()],
        ..IrMesh::default()
    }
}

fn assert_single_json_line(stdout: &[u8]) -> mmcad_mesh::json::JsonVal {
    let text = String::from_utf8(stdout.to_vec()).unwrap();
    let trimmed = text.trim();
    assert_eq!(trimmed.lines().count(), 1, "expected 1 JSON line, got:\n{text}");
    parse_json(trimmed).expect("stdout must be valid JSON")
}

#[test]
fn test_cli_discovery_help_schema_and_version() {
    for args in [
        vec!["--help"],
        vec!["--help", "--json"],
        vec!["decimate", "--help", "--json"],
        vec!["schema", "--json"],
        vec!["--version"],
        vec!["version", "--json"],
    ] {
        let out = Command::new(bin()).args(&args).output().unwrap();
        assert_eq!(out.status.code(), Some(0), "args={args:?} stderr={}", String::from_utf8_lossy(&out.stderr));
        if args.contains(&"--json") {
            let j = assert_single_json_line(&out.stdout);
            assert_eq!(j.get("ok").and_then(|v| v.as_bool()), Some(true));
        }
    }
    let schema = Command::new(bin()).args(["schema", "--json"]).output().unwrap();
    let sj = assert_single_json_line(&schema.stdout);
    assert_eq!(sj.get("tool").and_then(|v| v.as_str()), Some("mmcad-mesh"));
    assert!(sj.get("deferred_scope").and_then(|v| v.get("#31")).is_some());
    assert!(sj.get("deferred_scope").and_then(|v| v.get("#33")).is_some());
    assert!(sj.get("deferred_scope").and_then(|v| v.get("#38")).is_some());
    assert!(sj.get("deferred_scope").and_then(|v| v.get("#41")).is_some());
}

#[test]
fn test_cli_roundtrips_glb_obj_stl_and_stdin() {
    let dir = temp_dir("rt");
    let multi = IrScene {
        unit: IrLengthUnit::M,
        meshes: vec![make_box_mesh(0.5, 0.5, 0.5), make_box_mesh(0.25, 0.25, 0.25)],
        nodes: vec![
            IrNode {
                name: "body".into(),
                mesh_index: Some(0),
                transform: IrTransform::default(),
                parent: None,
                sockets: Vec::new(),
                extras: Vec::new(),
                is_instance: false,
            },
            IrNode {
                name: "cap".into(),
                mesh_index: Some(1),
                transform: IrTransform {
                    translation: [0.0, 0.0, 0.75],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                },
                parent: Some(0),
                sockets: Vec::new(),
                extras: Vec::new(),
                is_instance: false,
            },
        ],
        intents: Vec::new(),
    };
    let in_glb = dir.join("multi.glb");
    write_scene_file(&multi, &in_glb, true, false).unwrap();

    // Multi-node GLB preserved through auto-smooth + inspect.
    let sm_glb = dir.join("multi_smooth.glb");
    let sm_out = Command::new(bin())
        .args(["auto-smooth", in_glb.to_str().unwrap(), "--out", sm_glb.to_str().unwrap(), "--crease-angle", "30", "--json"])
        .output()
        .unwrap();
    assert_eq!(sm_out.status.code(), Some(0));
    let sm_j = assert_single_json_line(&sm_out.stdout);
    assert_eq!(sm_j.get("ok").and_then(|v| v.as_bool()), Some(true));

    let insp = Command::new(bin())
        .args(["inspect", sm_glb.to_str().unwrap(), "--strict", "--json"])
        .output()
        .unwrap();
    assert_eq!(insp.status.code(), Some(0));
    let ij = assert_single_json_line(&insp.stdout);
    assert_eq!(ij.get("nodes").and_then(|v| v.as_u64()), Some(2));
    assert_eq!(ij.get("diagnostics").and_then(|d| d.get("watertight")).and_then(|v| v.as_bool()), Some(true));

    // OBJ + binary STL + ASCII STL round-trips.
    let obj_p = dir.join("box.obj");
    let stl_bin_p = dir.join("box_bin.stl");
    let stl_asc_p = dir.join("box_asc.stl");
    let single = IrScene {
        unit: IrLengthUnit::M,
        meshes: vec![make_box_mesh(1.0, 1.0, 1.0)],
        nodes: vec![IrNode { name: "box".into(), mesh_index: Some(0), ..IrNode::default() }],
        intents: Vec::new(),
    };
    write_scene_file(&single, &obj_p, true, false).unwrap();
    let r_bin = Command::new(bin())
        .args(["repair", obj_p.to_str().unwrap(), "--out", stl_bin_p.to_str().unwrap(), "--strict", "--json"])
        .output()
        .unwrap();
    assert_eq!(r_bin.status.code(), Some(0));
    let r_asc = Command::new(bin())
        .args(["repair", stl_bin_p.to_str().unwrap(), "--out", stl_asc_p.to_str().unwrap(), "--ascii-stl", "--strict", "--json"])
        .output()
        .unwrap();
    assert_eq!(r_asc.status.code(), Some(0));
    assert!(fs::read_to_string(&stl_asc_p).unwrap().starts_with("solid "));

    // Pipe ASCII STL via stdin (`-`) into `inspect --strict --json`.
    let stl_bytes = fs::read(&stl_asc_p).unwrap();
    let mut child = Command::new(bin())
        .args(["inspect", "-", "--strict", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    child.stdin.as_mut().unwrap().write_all(&stl_bytes).unwrap();
    drop(child.stdin.take());
    let wait = child.wait_with_output().unwrap();
    assert_eq!(wait.status.code(), Some(0));
    let sj = assert_single_json_line(&wait.stdout);
    assert_eq!(sj.get("encoding").and_then(|v| v.as_str()), Some("stl"));
    assert_eq!(sj.get("diagnostics").and_then(|d| d.get("watertight")).and_then(|v| v.as_bool()), Some(true));

    // LOD + hulls CLI end-to-end with --combined-out.
    let lod_dir = dir.join("lods");
    let lod_out = Command::new(bin())
        .args(["lod", obj_p.to_str().unwrap(), "--out-dir", lod_dir.to_str().unwrap(), "--ratios", "1.0,0.5", "--strict", "--json"])
        .output()
        .unwrap();
    assert_eq!(lod_out.status.code(), Some(0));
    let lj = assert_single_json_line(&lod_out.stdout);
    assert_eq!(lj.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert!(lod_dir.join("lod_manifest.json").exists());

    let hulls_glb = dir.join("hulls.glb");
    let comb_glb = dir.join("combined.glb");
    let h_out = Command::new(bin())
        .args([
            "hulls",
            obj_p.to_str().unwrap(),
            "--out",
            hulls_glb.to_str().unwrap(),
            "--combined-out",
            comb_glb.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(h_out.status.code(), Some(0));
    let hj = assert_single_json_line(&h_out.stdout);
    assert_eq!(hj.get("all_convex_valid").and_then(|v| v.as_bool()), Some(true));
    assert!(hulls_glb.exists() && comb_glb.exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_exit_codes_1_and_2() {
    let dir = temp_dir("codes");
    // Exit 1: unknown flag.
    let u = Command::new(bin()).args(["inspect", "--bogus", "--json"]).output().unwrap();
    assert_eq!(u.status.code(), Some(1));
    let uj = assert_single_json_line(&u.stdout);
    assert_eq!(uj.get("exit_code").and_then(|v| v.as_u64()), Some(1));

    // Exit 1: missing file.
    let missing = Command::new(bin()).args(["inspect", dir.join("nope.glb").to_str().unwrap(), "--json"]).output().unwrap();
    assert_eq!(missing.status.code(), Some(1));
    assert_eq!(assert_single_json_line(&missing.stdout).get("exit_code").and_then(|v| v.as_u64()), Some(1));

    // Exit 1: oversized > 32 MiB sparse file.
    let big = dir.join("big.obj");
    let f = File::create(&big).unwrap();
    f.set_len(32 * 1024 * 1024 + 128).unwrap();
    drop(f);
    let bo = Command::new(bin()).args(["inspect", big.to_str().unwrap(), "--json"]).output().unwrap();
    assert_eq!(bo.status.code(), Some(1));
    let bj = assert_single_json_line(&bo.stdout);
    assert_eq!(bj.get("exit_code").and_then(|v| v.as_u64()), Some(1));
    assert!(bj.get("error").and_then(|v| v.as_str()).unwrap().contains("exceeds max size"));

    // Exit 1: empty --out "".
    let box_obj = dir.join("box.obj");
    let box_sc = IrScene {
        unit: IrLengthUnit::M,
        meshes: vec![make_box_mesh(1.0, 1.0, 1.0)],
        nodes: vec![IrNode { name: "b".into(), mesh_index: Some(0), ..IrNode::default() }],
        intents: Vec::new(),
    };
    write_scene_file(&box_sc, &box_obj, true, false).unwrap();
    let eo = Command::new(bin()).args(["repair", box_obj.to_str().unwrap(), "--out", "", "--json"]).output().unwrap();
    assert_eq!(eo.status.code(), Some(1));
    assert_eq!(assert_single_json_line(&eo.stdout).get("exit_code").and_then(|v| v.as_u64()), Some(1));

    // Exit 1: case-insensitive output path collision on hulls.
    let col = Command::new(bin())
        .args([
            "hulls",
            box_obj.to_str().unwrap(),
            "--out",
            dir.join("Out.glb").to_str().unwrap(),
            "--combined-out",
            dir.join("out.glb").to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(col.status.code(), Some(1));
    assert_eq!(assert_single_json_line(&col.stdout).get("exit_code").and_then(|v| v.as_u64()), Some(1));

    // Exit 2: inspect --max-tris exceeded.
    let mt = Command::new(bin()).args(["inspect", box_obj.to_str().unwrap(), "--max-tris", "4", "--json"]).output().unwrap();
    assert_eq!(mt.status.code(), Some(2));
    assert_eq!(assert_single_json_line(&mt.stdout).get("exit_code").and_then(|v| v.as_u64()), Some(2));

    // Exit 2: open triangle fails inspect --strict and repair --strict.
    let open_obj = dir.join("open.obj");
    fs::write(&open_obj, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    let oi = Command::new(bin()).args(["inspect", open_obj.to_str().unwrap(), "--strict", "--json"]).output().unwrap();
    assert_eq!(oi.status.code(), Some(2));
    assert_eq!(assert_single_json_line(&oi.stdout).get("exit_code").and_then(|v| v.as_u64()), Some(2));

    let or = Command::new(bin()).args(["repair", open_obj.to_str().unwrap(), "--strict", "--json"]).output().unwrap();
    assert_eq!(or.status.code(), Some(2));
    assert_eq!(assert_single_json_line(&or.stdout).get("exit_code").and_then(|v| v.as_u64()), Some(2));

    let _ = fs::remove_dir_all(&dir);
}

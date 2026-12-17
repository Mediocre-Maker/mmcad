use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn mmcad_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mmcad")
}

fn forma_bin() -> &'static str {
    env!("CARGO_BIN_EXE_forma")
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn run_bin(bin: &str, args: &[&str]) -> Output {
    Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn CLI")
        .wait_with_output()
        .unwrap()
}

fn run_bin_stdin(
    bin: &str,
    args: &[&str],
    stdin_src: &str,
    cwd: Option<&std::path::Path>,
) -> Output {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(d) = cwd {
        cmd.current_dir(d);
    }
    let mut child = cmd.spawn().expect("failed to spawn binary");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(stdin_src.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn parse_single_json_stdout(out: &Output) -> serde_json::Value {
    let text = String::from_utf8(out.stdout.clone()).expect("stdout UTF-8");
    let trimmed = text.trim();
    assert!(
        !trimmed.contains('\n'),
        "under --json, stdout must be exactly one JSON line:\n{text}"
    );
    serde_json::from_str(trimmed).unwrap_or_else(|e| {
        panic!(
            "stdout invalid JSON ({e}):\n{text}\nstderr={}",
            String::from_utf8_lossy(&out.stderr)
        )
    })
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mmcad_issue26_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() + 8) % 64 != 0 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for blk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let next = [a, b, c, d, e, f, g, hh];
        for (dst, add) in h.iter_mut().zip(next) {
            *dst = dst.wrapping_add(add);
        }
    }
    h.iter().map(|v| format!("{v:08x}")).collect()
}

fn has_violation(v: &serde_json::Value, code: &str) -> bool {
    v["violations"]
        .as_array()
        .is_some_and(|arr| arr.iter().any(|it| it["code"].as_str() == Some(code)))
}

#[test]
fn test_issue26_pillar1_intent_manufacture_asset_and_uv() {
    let dir = temp_dir("p1_asset");

    // 1. Schema exposes all new #26 flags across eval, check, and inspect
    let sch = run_bin(mmcad_bin(), &["schema", "--json"]);
    assert_eq!(sch.status.code(), Some(0));
    let sj = parse_single_json_stdout(&sch);
    for cmd_name in ["eval", "check", "inspect"] {
        let cmd_obj = sj["commands"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"].as_str() == Some(cmd_name))
            .unwrap();
        let flags: Vec<&str> = cmd_obj["flags"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["name"].as_str().unwrap())
            .collect();
        for req in ["--intent", "--max-tris", "--save-baseline", "--baseline"] {
            assert!(flags.contains(&req), "{cmd_name} schema missing {req}");
        }
    }

    // 2. manufacture (default) still enforces CAD DFM thin-wall gate
    let mfg_thin = run_bin(
        mmcad_bin(),
        &["check", "-e", "sheet = box(20, 20, 0.4, z0=0)", "--json"],
    );
    assert_eq!(mfg_thin.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&mfg_thin), "thin_wall"));

    // 3. asset profile permits thin sheets / multi-component assemblies and enforces --max-tris
    let asset_thin = run_bin(
        mmcad_bin(),
        &[
            "check",
            "-e",
            "plate = box(20, 20, 0.4, z0=0)\nflange = box(10, 10, 2, at=(25, 0, 5), z0=4)",
            "--intent",
            "asset",
            "--max-tris",
            "24",
            "--json",
        ],
    );
    assert_eq!(asset_thin.status.code(), Some(0));
    let atj = parse_single_json_stdout(&asset_thin);
    assert_eq!(atj["ok"].as_bool(), Some(true));
    assert_eq!(atj["verify"]["total_tris"].as_u64(), Some(24));

    let over_budget = run_bin(
        mmcad_bin(),
        &[
            "check",
            "-e",
            "b = box(20, 20, 10, z0=0)",
            "--intent",
            "asset",
            "--max-tris",
            "10",
            "--json",
        ],
    );
    assert_eq!(over_budget.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&over_budget), "max_tris_exceeded"));

    // 4. Open sheet: untagged open crack fails vs intent('foliage') open thin_shell passes
    let open_obj = dir.join("open_leaf.obj");
    std::fs::write(
        &open_obj,
        "v 0 0 0\nv 10 0 0\nv 10 10 0\nv 0 10 0\nf 1 2 3 4\n",
    )
    .unwrap();
    let crack_ins = run_bin(
        mmcad_bin(),
        &["inspect", open_obj.to_str().unwrap(), "--intent", "asset", "--json"],
    );
    assert_eq!(crack_ins.status.code(), Some(2));
    let cj = parse_single_json_stdout(&crack_ins);
    assert!(has_violation(&cj, "open_boundary_crack"));
    assert_eq!(cj["verify"]["open_crack_edges"].as_u64(), Some(4));

    let foliage_ok = run_bin_stdin(
        mmcad_bin(),
        &["check", "--intent", "asset", "--json"],
        &format!("leaf = load(\"{}\") | intent(\"foliage thin_shell\")", open_obj.to_str().unwrap().replace('\\', "/")),
        None,
    );
    assert_eq!(foliage_ok.status.code(), Some(0));
    let fj = parse_single_json_stdout(&foliage_ok);
    assert_eq!(fj["verify"]["open_crack_edges"].as_u64(), Some(0));
    assert_eq!(fj["verify"]["thin_shell_open_edges"].as_u64(), Some(4));

    // 5. Intentional crease split normals vs open cracks (script & exported GLB)
    let crease_glb = dir.join("creased.glb");
    let crease_script = "p = box(20, 20, 10, z0=0) | bevel(vertical, 2) | crease(30)";
    let ev_creased = run_bin(
        mmcad_bin(),
        &["eval", "-e", crease_script, "--out", crease_glb.to_str().unwrap()],
    );
    assert!(ev_creased.status.success());

    let chk_creased = run_bin(
        mmcad_bin(),
        &["check", "-e", crease_script, "--intent", "asset", "--json"],
    );
    assert_eq!(chk_creased.status.code(), Some(0));
    let ckj = parse_single_json_stdout(&chk_creased);
    assert!(ckj["verify"]["crease_hard_edges"].as_u64().unwrap() > 0);
    assert_eq!(ckj["verify"]["open_crack_edges"].as_u64(), Some(0));

    let ins_creased = run_bin(
        mmcad_bin(),
        &["inspect", crease_glb.to_str().unwrap(), "--intent", "asset", "--json"],
    );
    assert_eq!(ins_creased.status.code(), Some(0));
    let ikj = parse_single_json_stdout(&ins_creased);
    assert!(ikj["verify"]["crease_hard_edges"].as_u64().unwrap() > 0);
    assert_eq!(ikj["verify"]["open_crack_edges"].as_u64(), Some(0));
    assert_eq!(ikj["verify"]["uv"]["present"].as_bool(), Some(false));

    let unwrapped_glb = dir.join("unwrapped.glb");
    let ev_unwrap = run_bin(
        mmcad_bin(),
        &["eval", "-e", "p = box(20, 20, 10, z0=0) | unwrap()", "--out", unwrapped_glb.to_str().unwrap()],
    );
    assert!(ev_unwrap.status.success());
    let ins_unwrap = run_bin(
        mmcad_bin(),
        &["inspect", unwrapped_glb.to_str().unwrap(), "--intent", "asset", "--json"],
    );
    assert_eq!(ins_unwrap.status.code(), Some(0));
    let iuj = parse_single_json_stdout(&ins_unwrap);
    assert_eq!(iuj["verify"]["uv"]["present"].as_bool(), Some(true));
    assert_eq!(iuj["verify"]["uv"]["flipped_islands"].as_u64(), Some(0));

    // 6. Benchmark examples pass check --intent asset
    let root = repo_root();
    for ex in ["examples/beveled_halberd.fp", "examples/bronze_brazier.fp", "examples/pine_rock_cluster.fp"] {
        let out = run_bin(mmcad_bin(), &["check", root.join(ex).to_str().unwrap(), "--intent", "asset", "--json"]);
        assert_eq!(out.status.code(), Some(0), "benchmark {ex} failed asset check");
        let ej = parse_single_json_stdout(&out);
        assert_eq!(ej["ok"].as_bool(), Some(true));
    }

    // 7. Mesh hygiene rejections in asset profile (non-manifold edge, non-manifold vertex umbrella, degenerate, bad winding)
    let nm_edge_obj = dir.join("nm_edge.obj");
    std::fs::write(
        &nm_edge_obj,
        "v 0 0 0\nv 10 0 0\nv 5 10 0\nv 5 -10 0\nv 5 0 10\nf 1 2 3\nf 2 1 4\nf 1 2 5\n",
    )
    .unwrap();
    let nm_out = run_bin(mmcad_bin(), &["inspect", nm_edge_obj.to_str().unwrap(), "--intent", "asset", "--json"]);
    assert_eq!(nm_out.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&nm_out), "non_manifold_edges"));

    // Two closed tetrahedra touching at single shared vertex v1 (pinched non-manifold vertex!)
    let nm_vert_obj = dir.join("nm_vert.obj");
    std::fs::write(
        &nm_vert_obj,
        "v 0 0 0\n\
         v 5 0 -5\nv -5 -4 -5\nv -5 4 -5\n\
         v -5 0 5\nv 5 -4 5\nv 5 4 5\n\
         f 1 3 2\nf 1 4 3\nf 1 2 4\nf 2 3 4\n\
         f 1 5 6\nf 1 6 7\nf 1 7 5\nf 5 7 6\n",
    )
    .unwrap();
    let nmv_out = run_bin(mmcad_bin(), &["inspect", nm_vert_obj.to_str().unwrap(), "--intent", "asset", "--json"]);
    assert_eq!(nmv_out.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&nmv_out), "non_manifold_vertices"));

    // Collinear zero-area degenerate triangle alongside a closed box
    let deg_obj = dir.join("deg.obj");
    std::fs::write(
        &deg_obj,
        "v 0 0 0\nv 10 0 0\nv 5 0 0\nv 1 1 1\nf 1 2 3\n",
    )
    .unwrap();
    let deg_out = run_bin(mmcad_bin(), &["inspect", deg_obj.to_str().unwrap(), "--intent", "asset", "--json"]);
    assert_eq!(deg_out.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&deg_out), "degenerate_faces"));

    // Inconsistent winding on two adjacent triangles sharing edge 1-2 in the SAME direction
    let wind_obj = dir.join("wind.obj");
    std::fs::write(
        &wind_obj,
        "v 0 0 0\nv 10 0 0\nv 5 10 0\nv 5 -10 0\nf 1 2 3\nf 1 2 4\n",
    )
    .unwrap();
    let wind_out = run_bin(mmcad_bin(), &["inspect", wind_obj.to_str().unwrap(), "--intent", "asset", "--json"]);
    assert_eq!(wind_out.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&wind_out), "inconsistent_winding"));

    // 8. UV diagnostics on OBJ vt (clean, stretch, texel-density outlier, flipped island)
    let uv_clean = dir.join("uv_clean.obj");
    std::fs::write(
        &uv_clean,
        "v 0 0 0\nv 10 0 0\nv 10 10 0\nv 0 10 0\n\
         vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n\
         f 1/1 2/2 3/3 4/4\n",
    )
    .unwrap();
    let uvc_out = run_bin_stdin(
        mmcad_bin(),
        &["check", "--intent", "asset", "--json"],
        &format!("p = load(\"{}\") | intent(\"thin_shell\")", uv_clean.to_str().unwrap().replace('\\', "/")),
        None,
    );
    assert_eq!(uvc_out.status.code(), Some(0));
    let uvcj = parse_single_json_stdout(&uvc_out);
    assert_eq!(uvcj["verify"]["uv"]["present"].as_bool(), Some(true));
    assert_eq!(uvcj["verify"]["uv"]["flipped_islands"].as_u64(), Some(0));

    // Excessive anisotropic UV stretch (10x10 3D quad mapped to 1.0 x 0.01 UV)
    let uv_stretch = dir.join("uv_stretch.obj");
    std::fs::write(
        &uv_stretch,
        "v 0 0 0\nv 10 0 0\nv 10 10 0\nv 0 10 0\n\
         vt 0 0\nvt 1 0\nvt 1 0.01\nvt 0 0.01\n\
         f 1/1 2/2 3/3 4/4\n",
    )
    .unwrap();
    let uvs_out = run_bin_stdin(
        mmcad_bin(),
        &["check", "--intent", "asset", "--json"],
        &format!("p = load(\"{}\") | intent(\"thin_shell\")", uv_stretch.to_str().unwrap().replace('\\', "/")),
        None,
    );
    assert_eq!(uvs_out.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&uvs_out), "uv_stretch"));

    // Multi-island texel density outlier (two identical 10x10 quads: 0.5x0.5 UV vs 0.05x0.05 UV -> 10x ratio)
    let uv_dens = dir.join("uv_dens.obj");
    std::fs::write(
        &uv_dens,
        "v 0 0 0\nv 10 0 0\nv 10 10 0\nv 0 10 0\n\
         v 20 0 0\nv 30 0 0\nv 30 10 0\nv 20 10 0\n\
         vt 0 0\nvt 0.5 0\nvt 0.5 0.5\nvt 0 0.5\n\
         vt 0.6 0\nvt 0.65 0\nvt 0.65 0.05\nvt 0.6 0.05\n\
         f 1/1 2/2 3/3 4/4\nf 5/5 6/6 7/7 8/8\n",
    )
    .unwrap();
    let uvd_out = run_bin_stdin(
        mmcad_bin(),
        &["check", "--intent", "asset", "--json"],
        &format!("p = load(\"{}\") | intent(\"thin_shell\")", uv_dens.to_str().unwrap().replace('\\', "/")),
        None,
    );
    assert_eq!(uvd_out.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&uvd_out), "uv_texel_density_outlier"));

    // Flipped UV winding island
    let uv_flip = dir.join("uv_flip.obj");
    std::fs::write(
        &uv_flip,
        "v 0 0 0\nv 10 0 0\nv 10 10 0\nv 0 10 0\n\
         vt 0 1\nvt 1 1\nvt 1 0\nvt 0 0\n\
         f 1/1 2/2 3/3 4/4\n",
    )
    .unwrap();
    let uvf_out = run_bin_stdin(
        mmcad_bin(),
        &["check", "--intent", "asset", "--json"],
        &format!("p = load(\"{}\") | intent(\"thin_shell\")", uv_flip.to_str().unwrap().replace('\\', "/")),
        None,
    );
    assert_eq!(uvf_out.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&uvf_out), "uv_flipped_island"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_issue26_pillar1_intent_scene_bvh_seating_and_interference() {
    // 1. Seated scene: ground plinth + stacked pillar + crate sitting flush on concave L-shelf ledge (touching both floor z=5 and wall x=0)
    let seated_script = "\
        shelf = box(20, 20, 5, z0=0) | add(box(6, 20, 15, at=(-7, 0, 12.5)))\n\
        crate = box(6, 6, 6, at=(-1, 0, 8), z0=5)\n\
        top_box = box(4, 4, 4, at=(-1, 0, 13), z0=11)\n\
        plinth = box(10, 10, 4, at=(30, 0, 2), z0=0)\n\
    ";
    let ok_out = run_bin(mmcad_bin(), &["check", "--scene", "--intent", "scene", "-e", seated_script, "--json"]);
    assert_eq!(ok_out.status.code(), Some(0), "seated scene should pass: {}", String::from_utf8_lossy(&ok_out.stdout));
    let okj = parse_single_json_stdout(&ok_out);
    assert_eq!(okj["ok"].as_bool(), Some(true));
    assert_eq!(okj["verify"]["scene"]["floating_parts"].as_u64(), Some(0));
    assert_eq!(okj["verify"]["scene"]["interpenetrating_pairs"].as_u64(), Some(0));

    // 2. Floating part in mid-air above L-shelf ledge fails floating_part (exit 2)
    let float_script = "\
        shelf = box(20, 20, 5, z0=0) | add(box(6, 20, 15, at=(-7, 0, 12.5)))\n\
        floater = box(5, 5, 5, at=(3, 0, 14), z0=11.5)\n\
    ";
    let fl_out = run_bin(mmcad_bin(), &["check", "--scene", "--intent", "scene", "-e", float_script, "--json"]);
    assert_eq!(fl_out.status.code(), Some(2));
    let flj = parse_single_json_stdout(&fl_out);
    assert!(has_violation(&flj, "floating_part"));
    assert!(flj["verify"]["scene"]["max_floating_gap_mm"].as_f64().unwrap() > 6.0);

    // 3. Part touching/beside vertical wall only in air must NOT be considered supported by vertical wall
    let beside_wall = "\
        wall = box(4, 20, 20, at=(-10, 0, 10), z0=0)\n\
        floater = box(6, 6, 6, at=(-4.8, 0, 10), z0=7)\n\
    ";
    let bw_out = run_bin(mmcad_bin(), &["check", "--scene", "--intent", "scene", "-e", beside_wall, "--json"]);
    assert_eq!(bw_out.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&bw_out), "floating_part"));

    // 4. intent("floating") suppresses floating_part
    let float_sup = "\
        base = box(20, 20, 5, z0=0)\n\
        drone = box(6, 6, 4, at=(0, 0, 15), z0=13) | intent('floating drone')\n\
    ";
    let fs_out = run_bin(mmcad_bin(), &["check", "--scene", "--intent", "scene", "-e", float_sup, "--json"]);
    assert_eq!(fs_out.status.code(), Some(0));

    // 5. Part-to-part volumetric interpenetration fails, and intent("press-fit", with=...) suppresses
    let pen_script = "base = box(20, 20, 10, z0=0)\npeg = cyl(4, 14, at=(0, 0, 7), z0=0)";
    let pen_out = run_bin(mmcad_bin(), &["check", "--scene", "--intent", "scene", "-e", pen_script, "--json"]);
    assert_eq!(pen_out.status.code(), Some(2));
    let pj = parse_single_json_stdout(&pen_out);
    assert!(has_violation(&pj, "part_interpenetration"));
    assert_eq!(pj["verify"]["scene"]["interpenetrating_pairs"].as_u64(), Some(1));

    let sup_script = "base = box(20, 20, 10, z0=0)\npeg = cyl(4, 14, at=(0, 0, 7), z0=0) | intent('press-fit', with='base')";
    let sp_out = run_bin(mmcad_bin(), &["check", "--scene", "--intent", "scene", "-e", sup_script, "--json"]);
    assert_eq!(sp_out.status.code(), Some(0));
    let spj = parse_single_json_stdout(&sp_out);
    assert_eq!(spj["verify"]["scene"]["interpenetrating_pairs"].as_u64(), Some(0));
    assert_eq!(spj["verify"]["scene"]["suppressed_interferences"].as_array().unwrap().len(), 1);
}

#[test]
fn test_issue26_pillar2_baseline_invariance_quiet_pass_and_regression() {
    let dir = temp_dir("p2_base");

    // 1. Part declaration/export order invariance -> byte-identical saved canonical baseline JSON
    let b_ord1 = dir.join("ord1.json");
    let b_ord2 = dir.join("ord2.json");
    let s_ord1 = "alpha = box(10, 10, 6, z0=0)\nbeta = cyl(4, 10, at=(20, 0, 5), z0=0)";
    let s_ord2 = "beta = cyl(4, 10, at=(20, 0, 5), z0=0)\nalpha = box(10, 10, 6, z0=0)";
    assert_eq!(
        run_bin(mmcad_bin(), &["check", "--intent", "asset", "-e", s_ord1, "--save-baseline", b_ord1.to_str().unwrap()]).status.code(),
        Some(0)
    );
    assert_eq!(
        run_bin(mmcad_bin(), &["check", "--intent", "asset", "-e", s_ord2, "--save-baseline", b_ord2.to_str().unwrap()]).status.code(),
        Some(0)
    );
    assert_eq!(
        std::fs::read(&b_ord1).unwrap(),
        std::fs::read(&b_ord2).unwrap(),
        "saved baseline JSON must be invariant to part evaluation order"
    );

    // 2. Boundary-loop cyclic vertex rotation & orientation invariance
    let obj_rot1 = dir.join("loop_rot1.obj");
    let obj_rot2 = dir.join("loop_rot2.obj");
    let obj_rev = dir.join("loop_rev.obj");
    std::fs::write(&obj_rot1, "v 0 0 0\nv 12 0 0\nv 12 8 0\nv 0 8 0\nf 1 2 3 4\n").unwrap();
    std::fs::write(&obj_rot2, "v 0 0 0\nv 12 0 0\nv 12 8 0\nv 0 8 0\nf 3 4 1 2\n").unwrap();
    std::fs::write(&obj_rev,  "v 0 0 0\nv 12 0 0\nv 12 8 0\nv 0 8 0\nf 1 4 3 2\n").unwrap();

    let b_l1 = dir.join("bl1.json");
    let b_l2 = dir.join("bl2.json");
    let b_l3 = dir.join("bl3.json");
    assert_eq!(run_bin(mmcad_bin(), &["inspect", obj_rot1.to_str().unwrap(), "--intent", "asset", "--save-baseline", b_l1.to_str().unwrap()]).status.code(), Some(2));
    assert_eq!(run_bin(mmcad_bin(), &["inspect", obj_rot2.to_str().unwrap(), "--intent", "asset", "--save-baseline", b_l2.to_str().unwrap()]).status.code(), Some(2));
    assert_eq!(run_bin(mmcad_bin(), &["inspect", obj_rev.to_str().unwrap(),  "--intent", "asset", "--save-baseline", b_l3.to_str().unwrap()]).status.code(), Some(2));
    assert_eq!(std::fs::read(&b_l1).unwrap(), std::fs::read(&b_l2).unwrap(), "cyclic boundary-loop rotation must yield identical baseline");
    assert_eq!(std::fs::read(&b_l1).unwrap(), std::fs::read(&b_l3).unwrap(), "reversed boundary-loop winding must yield identical baseline");

    // 3. Quiet 0-token plain-text pass when existing warnings/defects are unchanged vs failure on regressions
    let overhang_script = "t = box(8, 8, 12, z0=0) | add(box(24, 8, 4, z0=10))";
    let b_ov = dir.join("overhang.json");
    assert_eq!(
        run_bin(mmcad_bin(), &["check", "-e", overhang_script, "--save-baseline", b_ov.to_str().unwrap()]).status.code(),
        Some(0)
    );
    let quiet_plain = run_bin(mmcad_bin(), &["check", "-e", overhang_script, "--baseline", b_ov.to_str().unwrap()]);
    assert_eq!(quiet_plain.status.code(), Some(0));
    assert!(
        quiet_plain.stdout.is_empty() && quiet_plain.stderr.is_empty(),
        "clean/non-regressing --baseline plain-text run must emit 0 bytes, got stdout='{}' stderr='{}'",
        String::from_utf8_lossy(&quiet_plain.stdout),
        String::from_utf8_lossy(&quiet_plain.stderr)
    );

    let quiet_json = run_bin(mmcad_bin(), &["check", "-e", overhang_script, "--baseline", b_ov.to_str().unwrap(), "--json"]);
    assert_eq!(quiet_json.status.code(), Some(0));
    let qj = parse_single_json_stdout(&quiet_json);
    assert_eq!(qj["ok"].as_bool(), Some(true));
    assert_eq!(qj["baseline_pass"].as_bool(), Some(true));
    assert_eq!(qj["regressions"].as_array().unwrap().len(), 0);

    // Same pre-existing open crack defect also quiet-passes against its own baseline!
    let crack_quiet = run_bin(mmcad_bin(), &["inspect", obj_rot2.to_str().unwrap(), "--intent", "asset", "--baseline", b_l1.to_str().unwrap()]);
    assert_eq!(crack_quiet.status.code(), Some(0));
    assert!(crack_quiet.stdout.is_empty() && crack_quiet.stderr.is_empty());

    // Worsened overhang fails (exit 2) against baseline
    let worse_overhang = "t = box(8, 8, 12, z0=0) | add(box(36, 14, 4, z0=10))";
    let reg_plain = run_bin(mmcad_bin(), &["check", "-e", worse_overhang, "--baseline", b_ov.to_str().unwrap()]);
    assert_eq!(reg_plain.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&reg_plain.stdout).contains("REGRESSION [regression_overhang]"));

    // Newly introduced authoring trap fails (exit 2) under --json
    let reg_trap = run_bin(
        mmcad_bin(),
        &[
            "check",
            "-e",
            "t = box(8, 8, 12, z0=0) | add(box(24, 8, 4, z0=10)) | color(255, 0, 0)",
            "--baseline",
            b_ov.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(reg_trap.status.code(), Some(2));
    let rtj = parse_single_json_stdout(&reg_trap);
    assert_eq!(rtj["ok"].as_bool(), Some(false));
    assert_eq!(rtj["exit_code"].as_i64(), Some(2));
    assert_eq!(rtj["baseline_pass"].as_bool(), Some(false));
    assert!(has_violation(&rtj, "regression_rgb_out_of_range"));

    // Shifted open boundary loop with same open edge count fails regression_boundary_loop
    let obj_shifted = dir.join("loop_shifted.obj");
    std::fs::write(&obj_shifted, "v 1 0 0\nv 13 0 0\nv 13 8 0\nv 1 8 0\nf 1 2 3 4\n").unwrap();
    let reg_loop = run_bin(mmcad_bin(), &["inspect", obj_shifted.to_str().unwrap(), "--intent", "asset", "--baseline", b_l1.to_str().unwrap(), "--json"]);
    assert_eq!(reg_loop.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&reg_loop), "regression_boundary_loop"));

    // 4. Missing or malformed baseline file exits 1 cleanly
    let miss = run_bin(mmcad_bin(), &["check", "-e", overhang_script, "--baseline", dir.join("missing.json").to_str().unwrap(), "--json"]);
    assert_eq!(miss.status.code(), Some(1));
    assert_eq!(parse_single_json_stdout(&miss)["exit_code"].as_i64(), Some(1));

    let bad_base = dir.join("bad_base.json");
    std::fs::write(&bad_base, "{not json").unwrap();
    let bad = run_bin(mmcad_bin(), &["check", "-e", overhang_script, "--baseline", bad_base.to_str().unwrap(), "--json"]);
    assert_eq!(bad.status.code(), Some(1));
    assert_eq!(parse_single_json_stdout(&bad)["exit_code"].as_i64(), Some(1));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_issue26_pillar3_coplanar_csg_and_native_eq_wasm_sha256() {
    let dir = temp_dir("p3_csg");
    let root = repo_root();
    let wasm_cli = root.join("bin").join("forma.mjs");

    let coplanar_cases = [
        ("flush_boss_union", "b = box(20, 20, 4, z0=0) | add(cyl(4, 6, z0=4))"),
        ("flush_pocket_cut", "b = box(20, 20, 6, z0=0) | cut(box(8, 8, 3, at=(6, 0, 4.5)))"),
        ("flush_intersect", "b = box(20, 20, 10, z0=0) | intersect(box(12, 20, 6, at=(4, 0, 3)))"),
        ("coplanar_rib_array", "b = box(30, 10, 3, z0=0) | add(box(2, 10, 5, z0=3), at=[(-10,0,5.5),(0,0,5.5),(10,0,5.5)])"),
    ];

    for (name, script) in coplanar_cases {
        // Native & forma strict eval + inspect must show 0 open edges, 0 NM, watertight
        let chk = run_bin(mmcad_bin(), &["eval", "--strict", "-e", script, "--json"]);
        assert_eq!(chk.status.code(), Some(0), "coplanar case {name} failed --strict");
        let cj = parse_single_json_stdout(&chk);
        assert_eq!(cj["ok"].as_bool(), Some(true));
        let p = &cj["parts"]["b"];
        assert_eq!(p["watertight"].as_bool(), Some(true), "{name} not watertight");
        assert_eq!(p["boundary_edges"].as_u64(), Some(0), "{name} has open edges");
        assert_eq!(p["non_manifold_edges"].as_u64(), Some(0), "{name} has NM edges");

        let nat_glb = dir.join(format!("{name}_nat.glb"));
        let wasm_glb = dir.join(format!("{name}_wasm.glb"));
        let no = run_bin_stdin(mmcad_bin(), &["eval", "--strict", "--out", nat_glb.to_str().unwrap()], script, None);
        assert!(no.status.success());
        let wo = run_bin_stdin("node", &[wasm_cli.to_str().unwrap(), "eval", "--strict", "--out", wasm_glb.to_str().unwrap()], script, Some(&root));
        assert!(wo.status.success());
        assert_eq!(
            sha256_hex(&std::fs::read(&nat_glb).unwrap()),
            sha256_hex(&std::fs::read(&wasm_glb).unwrap()),
            "Native != WASM GLB SHA-256 mismatch on coplanar fixture {name}"
        );
    }

    // Native == WASM SHA-256 on benchmark assets too
    for (tag, rel) in [
        ("halberd", "examples/beveled_halberd.fp"),
        ("brazier", "examples/bronze_brazier.fp"),
        ("pine", "examples/pine_rock_cluster.fp"),
    ] {
        let p = root.join(rel);
        let nat_glb = dir.join(format!("{tag}_nat.glb"));
        let wasm_glb = dir.join(format!("{tag}_wasm.glb"));
        let no = run_bin(mmcad_bin(), &["eval", "--strict", "--out", nat_glb.to_str().unwrap(), p.to_str().unwrap()]);
        assert!(no.status.success());
        let wo = run_bin("node", &[wasm_cli.to_str().unwrap(), "eval", "--strict", "--out", wasm_glb.to_str().unwrap(), p.to_str().unwrap()]);
        assert!(wo.status.success());
        assert_eq!(
            sha256_hex(&std::fs::read(&nat_glb).unwrap()),
            sha256_hex(&std::fs::read(&wasm_glb).unwrap()),
            "Native != WASM GLB SHA-256 mismatch on {rel}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_issue26_pillar4_authoring_traps_and_extrude2d_holes() {
    // 1. 0..255 RGB guard on color(...) and mat(...) across eval --strict, check, and lint
    for script in [
        "b = box(10, 10, 10, z0=0) | color(255, 128, 0)",
        "b = box(10, 10, 10, z0=0) | mat('orange', color=(255, 128, 0))",
    ] {
        for subcmd in ["eval", "check", "lint"] {
            let out = run_bin(mmcad_bin(), &[subcmd, "-e", script, "--json"]);
            assert_eq!(out.status.code(), Some(2), "{subcmd} on {script} must exit 2");
            let j = parse_single_json_stdout(&out);
            assert_eq!(j["ok"].as_bool(), Some(false));
            assert!(has_violation(&j, "rgb_out_of_range"));
            assert!(j["error"].as_str().unwrap_or("").contains("0.0..1.0"));
        }
    }

    // Also test forma binary parity
    let f_out = run_bin(forma_bin(), &["eval", "--strict", "-e", "b = box(10,10,10) | color(255,0,0)", "--json"]);
    assert_eq!(f_out.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&f_out), "rgb_out_of_range"));

    // 2. Empty export (parts=0) and dropped mesh-list bindings
    let emp = run_bin(mmcad_bin(), &["check", "-e", "_tmp = box(10, 10, 10, z0=0)", "--json"]);
    assert_eq!(emp.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&emp), "empty_export"));

    let dropped_list = run_bin(
        mmcad_bin(),
        &[
            "check",
            "-e",
            "bars = [box(2, 2, 10, at=(i * 5, 0, 0), z0=0) for i in range(3)]\nbase = box(20, 10, 2, z0=0)",
            "--json",
        ],
    );
    assert_eq!(dropped_list.status.code(), Some(2));
    assert!(has_violation(&parse_single_json_stdout(&dropped_list), "dropped_mesh_list"));

    let used_list_ok = run_bin(
        mmcad_bin(),
        &[
            "check",
            "-e",
            "_bars = [box(2, 2, 10, at=(i * 5, 0, 0), z0=0) for i in range(3)]\nbase = box(20, 10, 2, z0=0) | union(_bars)",
            "--json",
        ],
    );
    assert_eq!(used_list_ok.status.code(), Some(0));

    // 3. extrude2d invalid hole contour validation + valid multi-hole success
    let outer = "[(-10,-10), (10,-10), (10,10), (-10,10)]";
    let invalid_holes = [
        ("outside_outer", format!("p = extrude2d({outer}, 0, 5, holes=[[(20,0),(25,0),(25,5),(20,5)]])")),
        ("crossing_outer", format!("p = extrude2d({outer}, 0, 5, holes=[[(5,-2),(15,-2),(15,2),(5,2)]])")),
        ("overlapping_holes", format!("p = extrude2d({outer}, 0, 5, holes=[[(-4,-4),(2,-4),(2,4),(-4,4)], [(-2,-4),(4,-4),(4,4),(-2,4)]])")),
        ("nested_holes", format!("p = extrude2d({outer}, 0, 5, holes=[[(-6,-6),(6,-6),(6,6),(-6,6)], [(-2,-2),(2,-2),(2,2),(-2,2)]])")),
        ("self_intersecting_hole", format!("p = extrude2d({outer}, 0, 5, holes=[[(-3,-3),(3,3),(3,-3),(-3,3)]])")),
    ];
    for (tag, script) in invalid_holes {
        let out = run_bin(mmcad_bin(), &["eval", "--strict", "-e", &script, "--json"]);
        assert_eq!(out.status.code(), Some(1), "extrude2d invalid hole ({tag}) should fail cleanly");
        let j = parse_single_json_stdout(&out);
        assert_eq!(j["ok"].as_bool(), Some(false));
        assert!(j["error"].as_str().unwrap_or("").contains("extrude2d"), "unexpected error for {tag}: {j}");
    }

    let valid_two_holes = format!(
        "p = extrude2d({outer}, 0, 5, holes=[[(-6,-3),(-2,-3),(-2,3),(-6,3)], [(2,-3),(6,-3),(6,3),(2,3)]])"
    );
    let vok = run_bin(mmcad_bin(), &["eval", "--strict", "-e", &valid_two_holes, "--json"]);
    assert_eq!(vok.status.code(), Some(0));
    let vj = parse_single_json_stdout(&vok);
    assert_eq!(vj["ok"].as_bool(), Some(true));
    assert_eq!(vj["parts"]["p"]["genus"].as_i64(), Some(2));
}

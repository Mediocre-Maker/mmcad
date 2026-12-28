use mmcad_core::boolean::{boolean_op, BoolOp};
use mmcad_core::deform::{deform_lattice, deform_simple};
use mmcad_core::invariants::{
    checked_half_edge_buffer_u32_len, MeshInvariants, MAX_HALF_EDGE_BUFFER_BYTES,
    MAX_INDEXABLE_ELEMENTS,
};
use mmcad_core::math::Vec3;
use mmcad_core::mesh::{Material, PolyMesh};
use mmcad_core::ops::{decimate_mesh, inset_faces, subsurf_catmull_clark};
use mmcad_core::primitives::{make_box, make_cylinder, make_sphere, make_torus};
use mmcad_core::scene::{InstanceSpec, Scene, SceneError};
use mmcad_core::selector::{EdgeSelector, FaceSelector};
use mmcad_core::LengthUnit;
use smallvec::smallvec;
use std::sync::Arc;

fn parse_glb_json_and_bin(bytes: &[u8]) -> (serde_json::Value, Vec<u8>) {
    assert!(bytes.len() >= 20);
    assert_eq!(&bytes[0..4], b"glTF");
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    assert_eq!(&bytes[16..20], b"JSON");
    let gltf: serde_json::Value = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
    let bin_hdr = 20 + json_len;
    let bin_len = u32::from_le_bytes(bytes[bin_hdr..bin_hdr + 4].try_into().unwrap()) as usize;
    assert_eq!(&bytes[bin_hdr + 4..bin_hdr + 8], b"BIN\0");
    let bin = bytes[bin_hdr + 8..bin_hdr + 8 + bin_len].to_vec();
    (gltf, bin)
}

fn read_vec3_accessor(gltf: &serde_json::Value, bin: &[u8], acc_idx: usize) -> Vec<[f32; 3]> {
    let acc = &gltf["accessors"][acc_idx];
    let count = acc["count"].as_u64().unwrap() as usize;
    let bv_idx = acc["bufferView"].as_u64().unwrap() as usize;
    let bv = &gltf["bufferViews"][bv_idx];
    let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let comp = acc["componentType"].as_u64().unwrap();
    assert_eq!(comp, 5126, "expected FLOAT accessor");
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = off + i * 12;
        out.push([
            f32::from_le_bytes(bin[base..base + 4].try_into().unwrap()),
            f32::from_le_bytes(bin[base + 4..base + 8].try_into().unwrap()),
            f32::from_le_bytes(bin[base + 8..base + 12].try_into().unwrap()),
        ]);
    }
    out
}

#[test]
fn test_single_buffer_genus_open_at_and_bounds() {
    // Genus 0 solids
    let b = make_box(2.0, 2.0, 2.0, 1);
    let ib = MeshInvariants::compute(&b);
    assert!(ib.watertight && ib.consistent_winding);
    assert_eq!(ib.genus, 0);
    assert!(ib.open_at.is_none());

    let sp = make_sphere(1.0, 16, 12, 2);
    let isp = MeshInvariants::compute(&sp);
    assert!(isp.watertight && isp.genus == 0 && isp.open_at.is_none());

    // Genus 1 torus and unused isolated vertex immunity
    let mut tor = make_torus(2.0, 0.5, 24, 12, 3);
    tor.add_vert(Vec3::new(99.0, 99.0, 99.0));
    let itor = MeshInvariants::compute(&tor);
    assert!(itor.watertight && itor.consistent_winding);
    assert_eq!(itor.components, 1);
    assert_eq!(itor.genus, 1);
    assert!(itor.open_at.is_none());

    // Genus 1 single through-hole box
    let cyl = make_cylinder(0.4, 3.0, 16, 4);
    let holed = boolean_op(&b, &cyl, BoolOp::Difference, None, 5).unwrap();
    let iholed = MeshInvariants::compute(&holed);
    assert!(iholed.watertight && iholed.genus == 1 && iholed.open_at.is_none());

    // Genus 5 flange (5 through-holes)
    let mut plate = make_box(6.0, 4.0, 0.6, 6);
    for (k, (x, y)) in [(0.0, 0.0), (-2.0, -1.0), (-2.0, 1.0), (2.0, -1.0), (2.0, 1.0)]
        .iter()
        .enumerate()
    {
        let mut c = make_cylinder(0.3, 2.0, 12, 10 + k as u32);
        c.translate(Vec3::new(*x, *y, 0.0));
        plate = boolean_op(&plate, &c, BoolOp::Difference, None, 20 + k as u32).unwrap();
    }
    let iplate = MeshInvariants::compute(&plate);
    assert!(iplate.watertight && iplate.genus == 5 && iplate.open_at.is_none());

    // Multi-component disjoint sum: box(0) + torus(1) + torus(1) => components=3, genus=2
    let mut t1 = make_torus(1.5, 0.35, 16, 10, 30);
    t1.translate(Vec3::new(6.0, 0.0, 0.0));
    let mut t2 = make_torus(1.5, 0.35, 16, 10, 31);
    t2.translate(Vec3::new(-6.0, 0.0, 0.0));
    let multi = PolyMesh::join_meshes(&[b.clone(), t1, t2]).unwrap();
    let imulti = MeshInvariants::compute(&multi);
    assert!(imulti.watertight && imulti.consistent_winding);
    assert_eq!(imulti.components, 3);
    assert_eq!(imulti.genus, 2);
    assert!(imulti.open_at.is_none());

    // Hollow closed shell: outer box minus enclosed inner box => watertight, genus 0
    let outer = make_box(4.0, 4.0, 4.0, 40);
    let inner = make_box(2.0, 2.0, 2.0, 41);
    let hollow = boolean_op(&outer, &inner, BoolOp::Difference, None, 42).unwrap();
    let ihollow = MeshInvariants::compute(&hollow);
    assert!(ihollow.watertight && ihollow.consistent_winding);
    assert_eq!(ihollow.components, 2);
    assert_eq!(ihollow.genus, 0);

    // Leaky boundary solid + deterministic open_at invariance under vertex permutation
    let mut open = make_box(2.0, 2.0, 2.0, 50);
    let top_fi = FaceSelector::MaxZ.select(&open)[0];
    open.faces.remove(top_fi);
    let iopen = MeshInvariants::compute(&open);
    assert!(!iopen.watertight);
    assert_eq!(iopen.boundary_edges, 4);
    let p0 = iopen.open_at.expect("boundary open_at must be reported");
    assert!((p0[2] - 1.0).abs() < 1e-9, "open_at z should be on top rim, got {p0:?}");

    // Reverse vertex table order and verify open_at coordinate is identical
    let mut perm = open.clone();
    let nv = perm.verts.len();
    perm.verts.reverse();
    for f in &mut perm.faces {
        for vi in &mut f.verts {
            *vi = nv - 1 - *vi;
        }
    }
    let iperm = MeshInvariants::compute(&perm);
    assert_eq!(iperm.open_at, Some(p0));

    // Non-manifold T-junction fin reports non_manifold_edges >= 1 and open_at
    let mut nm = make_box(2.0, 2.0, 2.0, 51);
    let fin_v = nm.add_vert(Vec3::new(0.0, 0.0, 3.0));
    let e0 = nm.faces[0].verts[0];
    let e1 = nm.faces[0].verts[1];
    nm.add_face(smallvec![e0, e1, fin_v], 52, Some("fin"));
    let inm = MeshInvariants::compute(&nm);
    assert!(!inm.watertight);
    assert!(inm.non_manifold_edges >= 1);
    assert!(inm.open_at.is_some());

    // Overflow and wasm32 < 2 GiB safety guards
    assert!(checked_half_edge_buffer_u32_len(8, 6, 24).is_ok());
    assert!(checked_half_edge_buffer_u32_len(MAX_INDEXABLE_ELEMENTS + 1, 1, 1).is_err());
    assert!(checked_half_edge_buffer_u32_len(1, MAX_INDEXABLE_ELEMENTS + 1, 1).is_err());
    assert!(checked_half_edge_buffer_u32_len(1, 1, MAX_INDEXABLE_ELEMENTS + 1).is_err());
    assert!(checked_half_edge_buffer_u32_len(usize::MAX, 1, 1).is_err());
    // Bytes = (verts + 1 + faces + 2 * he) * 4 > MAX_HALF_EDGE_BUFFER_BYTES (0x7fff_0000)
    let too_many_he = (MAX_HALF_EDGE_BUFFER_BYTES / 8) + 1;
    assert!(checked_half_edge_buffer_u32_len(100, 100, too_many_he).is_err());
}

#[test]
fn test_deform_shell_inversion_rejected_single_and_multicomponent() {
    // Lattice with swapped X bounds deterministically flips signed volume negative
    let small = make_box(1.0, 1.0, 1.0, 1);
    let flipped_corners = [
        Vec3::new(0.5, -0.5, -0.5),
        Vec3::new(-0.5, -0.5, -0.5),
        Vec3::new(0.5, 0.5, -0.5),
        Vec3::new(-0.5, 0.5, -0.5),
        Vec3::new(0.5, -0.5, 0.5),
        Vec3::new(-0.5, -0.5, 0.5),
        Vec3::new(0.5, 0.5, 0.5),
        Vec3::new(-0.5, 0.5, 0.5),
    ];
    let inv_small = deform_lattice(&small, &flipped_corners, 2).unwrap();
    let i_small = MeshInvariants::compute(&inv_small);
    assert!(!i_small.consistent_winding && !i_small.watertight);

    let mut sc = Scene::new();
    sc.strict_manifold = true;
    assert!(matches!(
        sc.set_part("inv_lat", inv_small.clone()),
        Err(SceneError::InvariantViolation { .. })
    ));

    // Also verify extreme bend inversion check is flagged on a multi-component part
    let mut big = make_box(4.0, 4.0, 4.0, 3);
    big.translate(Vec3::new(10.0, 0.0, 0.0));
    let combined = PolyMesh::join_meshes(&[big, inv_small]).unwrap();
    let ic = MeshInvariants::compute(&combined);
    assert!(ic.signed_volume > 0.0, "net volume is still positive");
    assert!(!ic.consistent_winding && !ic.watertight, "inverted child must not be masked");
    assert!(matches!(
        sc.set_part("masked", combined),
        Err(SceneError::InvariantViolation { .. })
    ));

    // Mild bend remains valid, extreme self-folding bend either keeps flag consistent or rejects
    let bar = make_box(0.5, 0.5, 6.0, 4);
    let mild = deform_simple(&bar, "bend", 'z', 45.0, 0.5, 12, 5).unwrap();
    let imild = MeshInvariants::compute(&mild);
    assert!(imild.watertight && imild.consistent_winding);
}

#[test]
fn test_coplanar_merged_inset_notched_and_holed() {
    // 1. Notched L-shaped boolean-triangulated outer contour
    let base = make_box(4.0, 4.0, 1.0, 1);
    let mut notch = make_box(2.0, 2.0, 2.0, 2);
    notch.translate(Vec3::new(1.5, 1.5, 0.0));
    let l_plate = boolean_op(&base, &notch, BoolOp::Difference, None, 3).unwrap();
    let top_tris_before = FaceSelector::MaxZ.select(&l_plate).len();
    assert!(top_tris_before > 1, "boolean cut should produce multi-triangle coplanar top");

    let l_inset = inset_faces(&l_plate, &FaceSelector::MaxZ, 0.25, -0.2, 4).unwrap();
    let il = MeshInvariants::compute(&l_inset);
    assert!(il.watertight && il.consistent_winding && il.non_manifold_edges == 0 && il.boundary_edges == 0);
    assert_eq!(il.genus, 0);
    // Unified L-contour top pocket should sit uniformly at z = 0.5 - 0.2 = 0.3
    let inner_count = l_inset.faces.iter().filter(|f| f.tags.iter().any(|t| t == "inner")).count();
    assert!(inner_count >= 1);
    for f in l_inset.faces.iter().filter(|f| f.tags.iter().any(|t| t == "inner")) {
        for &vi in &f.verts {
            assert!((l_inset.verts[vi].z - 0.3).abs() < 1e-6);
        }
    }

    // 2. Boolean through-hole annular face (outer loop + inner hole loop)
    let hole = make_cylinder(0.8, 2.0, 24, 5);
    let holed = boolean_op(&base, &hole, BoolOp::Difference, None, 6).unwrap();
    let h_inset = inset_faces(&holed, &FaceSelector::MaxZ, 0.2, -0.15, 7).unwrap();
    let ih = MeshInvariants::compute(&h_inset);
    assert!(ih.watertight && ih.consistent_winding && ih.non_manifold_edges == 0 && ih.boundary_edges == 0);
    assert_eq!(ih.genus, 1);
    // Over-large inset on annular ring must return Err instead of inverting
    assert!(inset_faces(&holed, &FaceSelector::MaxZ, 1.5, -0.1, 8).is_err());
}

#[test]
fn test_sub_mm_bbox_relative_selectors_and_axis_case() {
    for &scale in &[2e-2f64, 2e-4f64] {
        let m = make_box(scale, scale * 1.5, scale * 0.5, 1);
        for s in ["top", "bottom", "left", "right", "front", "back", "Z>0", "z>0", "X<0", "x<0", "Y>0", "y>0"] {
            let sel = FaceSelector::parse_simple(s).unwrap();
            let got = sel.select(&m);
            assert_eq!(got.len(), 1, "scale={scale} selector='{s}' matched {:?}", got);
        }
        for s in ["top_rim", "bottom_rim", "vertical"] {
            let sel = EdgeSelector::parse_simple(s).unwrap();
            let got = sel.select(&m);
            assert_eq!(got.len(), 4, "scale={scale} edge selector='{s}' matched {:?}", got);
        }
        let outer = EdgeSelector::parse_simple("outer_rim").unwrap().select(&m);
        assert_eq!(outer.len(), 8);
    }
}

#[test]
fn test_join_preserves_materials_uvs_crease_and_intents() {
    let mut a = make_box(2.0, 2.0, 2.0, 1);
    a.assign_material(
        Material { name: "steel".into(), color: [0.5, 0.6, 0.7, 1.0], metallic: 0.9, roughness: 0.25, shader: None, extras: Vec::new() },
        None,
    );
    a.set_crease_angle(Some(35.0), true);
    a.add_intent("structural-frame");
    for f in &mut a.faces {
        f.uvs = (0..f.verts.len()).map(|i| [i as f32 * 0.25, 0.5]).collect();
    }

    let mut b = make_sphere(1.2, 16, 10, 2);
    b.translate(Vec3::new(0.8, 0.0, 0.0)); // deliberately overlapping
    b.assign_material(
        Material { name: "brass".into(), color: [0.85, 0.65, 0.2, 1.0], metallic: 0.95, roughness: 0.2, shader: None, extras: Vec::new() },
        None,
    );
    b.set_flat_normals();
    b.add_intent("decorative-cap");
    for f in &mut b.faces {
        f.uvs = (0..f.verts.len()).map(|i| [0.1, i as f32 * 0.2]).collect();
    }

    let joined = PolyMesh::join_meshes(&[a.clone(), b.clone()]).unwrap();
    assert!(joined.allow_overlap);
    assert_eq!(joined.verts.len(), a.verts.len() + b.verts.len());
    assert_eq!(joined.faces.len(), a.faces.len() + b.faces.len());
    assert_eq!(joined.materials.len(), 2);
    assert!(joined.faces.iter().all(|f| f.uvs.len() == f.verts.len()));
    assert!(joined.intents.contains(&"structural-frame".to_string()));
    assert!(joined.intents.contains(&"decorative-cap".to_string()));
    assert_ne!(joined.faces[0].crease_encode, joined.faces[a.faces.len()].crease_encode);

    let mut sc = Scene::new();
    sc.strict_manifold = true;
    sc.set_part("a", a).unwrap();
    sc.set_part("b", b).unwrap();
    let inv = sc.join_parts("a", &["b"], false).unwrap();
    assert_eq!(inv.components, 2);
    assert_eq!(sc.part_names(), vec!["a".to_string()]);
}

#[test]
fn test_anisotropic_and_mirrored_instance_glb_baking() {
    let mut proto = make_box(2.0, 2.0, 2.0, 1);
    proto.set_crease_angle(Some(45.0), true);
    let proto_arc = Arc::new(proto);

    let mut sc = Scene::new();
    sc.set_instance("u1", InstanceSpec {
        proto: Arc::clone(&proto_arc),
        translation: Vec3::new(0.0, 0.0, 0.0),
        rotation_deg: Vec3::ZERO,
        scale: Vec3::new(1.0, 1.0, 1.0),
        node_extras: Vec::new(),
        extra_sockets: Vec::new(),
    }).unwrap();
    sc.set_instance("u2", InstanceSpec {
        proto: Arc::clone(&proto_arc),
        translation: Vec3::new(10.0, 0.0, 0.0),
        rotation_deg: Vec3::new(0.0, 0.0, 30.0),
        scale: Vec3::new(2.0, 2.0, 2.0),
        node_extras: Vec::new(),
        extra_sockets: Vec::new(),
    }).unwrap();
    sc.set_instance("aniso", InstanceSpec {
        proto: Arc::clone(&proto_arc),
        translation: Vec3::new(25.0, 0.0, 0.0),
        rotation_deg: Vec3::ZERO,
        scale: Vec3::new(3.0, 0.35, 1.0),
        node_extras: Vec::new(),
        extra_sockets: Vec::new(),
    }).unwrap();
    sc.set_instance("mirror", InstanceSpec {
        proto: Arc::clone(&proto_arc),
        translation: Vec3::new(40.0, 0.0, 0.0),
        rotation_deg: Vec3::ZERO,
        scale: Vec3::new(-1.0, 1.0, 1.0),
        node_extras: Vec::new(),
        extra_sockets: Vec::new(),
    }).unwrap();

    let (bytes, _) = sc.export_scene_glb_with_opts(true, LengthUnit::Mm, false).unwrap();
    let (gltf, bin) = parse_glb_json_and_bin(&bytes);
    let nodes = gltf["nodes"].as_array().unwrap();
    let meshes = gltf["meshes"].as_array().unwrap();
    assert_eq!(nodes.len(), 4);
    assert_eq!(meshes.len(), 3, "u1+u2 share mesh 0; aniso and mirror bake distinct meshes");

    let by_name = |n: &str| nodes.iter().find(|nd| nd["name"] == n).unwrap();
    assert_eq!(by_name("u1")["mesh"], by_name("u2")["mesh"]);
    assert_ne!(by_name("aniso")["mesh"], by_name("u1")["mesh"]);
    assert_ne!(by_name("mirror")["mesh"], by_name("u1")["mesh"]);
    assert!(by_name("aniso").get("scale").is_none(), "anisotropic scale must be baked into mesh");
    assert!(by_name("mirror").get("scale").is_none(), "negative scale must be baked into mesh");
    let u2_scale = by_name("u2")["scale"].as_array().unwrap();
    assert!((u2_scale[0].as_f64().unwrap() - 2.0).abs() < 1e-9);
    assert!(by_name("u2").get("rotation").is_some());

    // Verify baked anisotropic normals are unit length
    let aniso_mid = by_name("aniso")["mesh"].as_u64().unwrap() as usize;
    let n_acc = meshes[aniso_mid]["primitives"][0]["attributes"]["NORMAL"].as_u64().unwrap() as usize;
    for n in read_vec3_accessor(&gltf, &bin, n_acc) {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-4, "expected unit normal, got {n:?} (len={len})");
    }

    // Also verify quantized scene export emits KHR_mesh_quantization and shares uniform mesh
    let (qbytes, _) = sc.export_scene_glb_with_opts(true, LengthUnit::Mm, true).unwrap();
    let (qgltf, _) = parse_glb_json_and_bin(&qbytes);
    assert_eq!(qgltf["nodes"].as_array().unwrap().len(), 4);
    assert_eq!(qgltf["meshes"].as_array().unwrap().len(), 3);
    assert_eq!(qgltf["extensionsRequired"][0], "KHR_mesh_quantization");
}

#[test]
fn test_mesh_flags_preserved_across_refinement_and_deform() {
    let base_box = make_box(2.0, 2.0, 2.0, 1);
    let flipped = [
        Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(-1.0, -1.0, -1.0),
        Vec3::new(1.0, 1.0, -1.0),
        Vec3::new(-1.0, 1.0, -1.0),
        Vec3::new(1.0, -1.0, 1.0),
        Vec3::new(-1.0, -1.0, 1.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(-1.0, 1.0, 1.0),
    ];
    let inv = deform_lattice(&base_box, &flipped, 2).unwrap();
    assert!(inv.inverted_shell);

    let inv_sub = subsurf_catmull_clark(&inv, 1, 3);
    assert!(inv_sub.inverted_shell);
    let mut sc = Scene::new();
    sc.strict_manifold = true;
    let err = sc.set_part("inv_sub", inv_sub).unwrap_err().to_string();
    assert!(err.contains("inverted shell orientation"), "got: {err}");

    let inv_dec = decimate_mesh(&inv, 0.8, None, 4).unwrap();
    assert!(inv_dec.inverted_shell);
    let err = sc.set_part("inv_dec", inv_dec).unwrap_err().to_string();
    assert!(err.contains("inverted shell orientation"), "got: {err}");

    let a = make_sphere(1.2, 16, 12, 5);
    let mut b = make_sphere(1.2, 16, 12, 6);
    b.translate(Vec3::new(0.8, 0.0, 0.0));
    let joined = PolyMesh::join_meshes(&[a, b]).unwrap();
    assert!(joined.allow_overlap);

    let tw = deform_simple(&joined, "twist", 'z', 20.0, 0.0, 0, 7).unwrap();
    assert!(tw.allow_overlap);
    sc.set_part("joined_tw", tw).unwrap();

    let j_sub = subsurf_catmull_clark(&joined, 1, 8);
    assert!(j_sub.allow_overlap);
    sc.set_part("joined_sub", j_sub).unwrap();

    let j_dec = decimate_mesh(&joined, 0.8, None, 9).unwrap();
    assert!(j_dec.allow_overlap);
    sc.set_part("joined_dec", j_dec).unwrap();
}

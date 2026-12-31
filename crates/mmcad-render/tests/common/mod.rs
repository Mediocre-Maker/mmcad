//! Generated test shapes. Coordinates are mmcad's: Z up, front at -Y, right at +X.
#![allow(dead_code)]

use serde_json::{json, Value};

pub type P3 = [f64; 3];

#[derive(Clone)]
pub struct Shape {
    pub name: [String; 3], // material, mesh, node
    pub verts: Vec<P3>,
    pub tris: Vec<[u32; 3]>,
    /// Extra keys for the glTF node and for the glTF mesh.
    pub node: Value,
    pub mesh: Value,
}

impl Shape {
    fn new(name: &str, verts: Vec<P3>, tris: Vec<[u32; 3]>) -> Self {
        let name = [name.into(), format!("{name}_mesh"), format!("{name}_node")];
        Self { name, verts, tris, node: json!({}), mesh: json!({}) }
    }
}

pub fn cuboid(name: &str, lo: P3, hi: P3) -> Shape {
    let verts = (0..8)
        .map(|i| [if i & 1 == 0 { lo[0] } else { hi[0] }, if i & 2 == 0 { lo[1] } else { hi[1] }, if i & 4 == 0 { lo[2] } else { hi[2] }])
        .collect();
    let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
    let tris = quads.iter().flat_map(|q: &[u32; 4]| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect();
    Shape::new(name, verts, tris)
}

pub fn sphere(name: &str, c: P3, r: f64) -> Shape {
    let (rings, segs) = (96u32, 192u32);
    let mut verts = Vec::new();
    for i in 0..=rings {
        let t = std::f64::consts::PI * i as f64 / rings as f64;
        for j in 0..segs {
            let a = 2.0 * std::f64::consts::PI * j as f64 / segs as f64;
            verts.push([c[0] + r * t.sin() * a.cos(), c[1] + r * t.sin() * a.sin(), c[2] + r * t.cos()]);
        }
    }
    let mut tris = Vec::new();
    for i in 0..rings {
        for j in 0..segs {
            let (a, b) = (i * segs + j, i * segs + (j + 1) % segs);
            tris.extend([[a, a + segs, b], [b, a + segs, b + segs]]);
        }
    }
    Shape::new(name, verts, tris)
}

/// Write shapes as a glTF 2.0 binary (Y up), one node and one mesh per shape. `edit` may change
/// the document and append to the binary chunk before it is packed.
pub fn glb_with(shapes: &[Shape], edit: impl FnOnce(&mut Value, &mut Vec<u8>)) -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::new();
    let (mut nodes, mut meshes, mut mats) = (vec![], vec![], vec![]);
    let (mut views, mut accs) = (vec![], vec![]);
    for (i, s) in shapes.iter().enumerate() {
        let start = bin.len();
        for p in &s.verts {
            for c in [p[0], p[2], -p[1]] {
                bin.extend((c as f32).to_le_bytes());
            }
        }
        let mid = bin.len();
        s.tris.iter().flatten().for_each(|i| bin.extend(i.to_le_bytes()));
        views.push(json!({ "buffer": 0, "byteOffset": start, "byteLength": mid - start }));
        views.push(json!({ "buffer": 0, "byteOffset": mid, "byteLength": bin.len() - mid }));
        accs.push(json!({ "bufferView": 2 * i, "componentType": 5126, "count": s.verts.len(), "type": "VEC3" }));
        accs.push(json!({ "bufferView": 2 * i + 1, "componentType": 5125, "count": s.tris.len() * 3, "type": "SCALAR" }));
        let mut mesh = json!({ "name": s.name[1], "primitives": [{ "attributes": { "POSITION": 2 * i }, "indices": 2 * i + 1, "material": i }] });
        let mut node = json!({ "name": s.name[2], "mesh": i });
        for (to, from) in [(&mut mesh, &s.mesh), (&mut node, &s.node)] {
            from.as_object().unwrap().iter().for_each(|(k, v)| to[k] = v.clone());
        }
        mats.push(json!({ "name": s.name[0] }));
        meshes.push(mesh);
        nodes.push(node);
    }
    let roots: Vec<usize> = (0..nodes.len()).collect();
    let mut doc = json!({
        "asset": { "version": "2.0", "generator": "mmcad-render tests" }, "scene": 0, "scenes": [{ "nodes": roots }],
        "nodes": nodes, "meshes": meshes, "materials": mats, "bufferViews": views, "accessors": accs,
    });
    edit(&mut doc, &mut bin);
    doc["buffers"] = json!([{ "byteLength": bin.len() }]);
    pack(&doc, &bin)
}

pub fn glb(shapes: &[Shape]) -> Vec<u8> {
    glb_with(shapes, |_, _| {})
}

pub fn pack(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut json = doc.to_string().into_bytes();
    json.resize(json.len().div_ceil(4) * 4, b' ');
    let mut bin = bin.to_vec();
    bin.resize(bin.len().div_ceil(4) * 4, 0);
    let mut out = b"glTF".to_vec();
    out.extend(2u32.to_le_bytes());
    out.extend(((12 + 8 + json.len() + 8 + bin.len()) as u32).to_le_bytes());
    for (kind, chunk) in [(0x4E4F_534Au32, &json), (0x004E_4942, &bin)] {
        out.extend((chunk.len() as u32).to_le_bytes());
        out.extend(kind.to_le_bytes());
        out.extend(chunk);
    }
    out
}

/// A ball with a cap and seven front locks; `lift` moves only the lock tips up (degrees).
pub fn head(lift: f64) -> String {
    format!(
        r#"units(cm)
_c=(0,0,12)
_r=(8.2,9.4,10.5)
ball=sphere(1)|scale(8,9.2,10.2)|move(0,0,12)|mat("skin",color=(0.85,0.72,0.62))
def lock(a0,a1,e1,w)=strand([on_hull(a0+(a1-a0)*t/6, 86+(e1-86)*t/6, out=0.5, center=_c, radius=_r) for t in range(7)], width=[w*0.25,w*0.7,w,w,w*0.8,w*0.45,0], thick=[0.3,0.7,0.9,0.9,0.7,0.4,0], normal=[on_hull_normal(a0+(a1-a0)*t/6, 86+(e1-86)*t/6, center=_c, radius=_r) for t in range(7)], segs=8, subdiv=3)
back=merge([lock(i*30, i*30+12, -28, 6.0) for i in range(4,9)])|mat("hair_back",color=(0.22,0.16,0.14))
side=merge([lock(i*24+60, i*24+75, vary(-12,10,i,seed=3), vary(5,1.2,i,seed=4)) for i in range(11)])|mat("hair",color=(0.42,0.29,0.22))
fringe=merge([lock(i*20-60, i*20-52, vary(20,10,i,seed=9)+{lift}, vary(4.4,1.2,i,seed=8)) for i in range(7)])|mat("hair",color=(0.45,0.32,0.24))
"#
    )
}

pub fn head_glb(lift: f64) -> Vec<u8> {
    let mut scene = mmcad_core::Scene::new();
    mmcad_lang::eval_script(&mut scene, mmcad_lang::Dialect::Pipe, &head(lift)).unwrap();
    scene.export_scene_glb_with_opts(true, scene.unit, false).unwrap().0
}

/// A PNG written by hand: `pixel` gives the samples of one pixel, and every row uses `filter`.
/// Below 8 bits there is one sample per pixel.
pub fn png(kind: u8, depth: usize, w: usize, h: usize, chunks: &[(&[u8; 4], &[u8])], filter: u8, pixel: impl Fn(usize, usize) -> Vec<u8>) -> Vec<u8> {
    let bpp = (pixel(0, 0).len() * depth).div_ceil(8);
    let (mut raw, mut above) = (Vec::new(), Vec::new());
    for y in 0..h {
        let samples: Vec<u8> = (0..w).flat_map(|x| pixel(x, y)).collect();
        let row: Vec<u8> = match depth {
            8 => samples,
            _ => samples.chunks(8 / depth).map(|c| (0..8 / depth).fold(0, |b, i| b << depth | c.get(i).unwrap_or(&0))).collect(),
        };
        above.resize(row.len(), 0);
        raw.push(filter);
        for (i, &v) in row.iter().enumerate() {
            let before = |r: &[u8]| if i < bpp { 0 } else { r[i - bpp] as i32 };
            let (a, b, c) = (before(&row), above[i] as i32, before(&above));
            let nearest = [a, b, c].into_iter().min_by_key(|n| (a + b - c - n).abs()).unwrap();
            raw.push(v.wrapping_sub([0, a, b, (a + b) / 2, nearest][filter as usize] as u8));
        }
        above = row;
    }
    // zlib with stored blocks.
    let mut zlib = vec![0x78, 0x01];
    let blocks = raw.chunks(60_000).count();
    for (i, block) in raw.chunks(60_000).enumerate() {
        zlib.push(u8::from(i + 1 == blocks));
        zlib.extend((block.len() as u16).to_le_bytes());
        zlib.extend((!(block.len() as u16)).to_le_bytes());
        zlib.extend(block);
    }
    let (a, b) = raw.iter().fold((1u32, 0u32), |(a, b), &v| ((a + v as u32) % 65521, (b + (a + v as u32) % 65521) % 65521));
    zlib.extend((b << 16 | a).to_be_bytes());
    let head = [&(w as u32).to_be_bytes()[..], &(h as u32).to_be_bytes(), &[depth as u8, kind, 0, 0, 0]].concat();
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let all = [(b"IHDR", &head[..])].into_iter().chain(chunks.iter().copied()).chain([(b"IDAT", &zlib[..]), (b"IEND", &[])]);
    for (name, body) in all {
        out.extend((body.len() as u32).to_be_bytes());
        out.extend(name);
        out.extend(body);
        out.extend([0; 4]);
    }
    sealed(out)
}

/// Write the right checksum behind every chunk.
#[allow(dead_code)]
pub fn sealed(mut png: Vec<u8>) -> Vec<u8> {
    let mut at = 8;
    while let Some(len) = png.get(at..at + 4) {
        let end = at + 8 + u32::from_be_bytes(len.try_into().unwrap()) as usize;
        if end + 4 > png.len() {
            break;
        }
        let crc = !png[at + 4..end].iter().fold(!0u32, |c, &v| {
            (0..8).fold(c ^ v as u32, |c, _| if c & 1 == 1 { c >> 1 ^ 0xedb8_8320 } else { c >> 1 })
        });
        png[end..end + 4].copy_from_slice(&crc.to_be_bytes());
        at = end + 4;
    }
    png
}

pub fn rgb_png(w: usize, h: usize, colour: impl Fn(usize, usize) -> [u8; 3]) -> Vec<u8> {
    png(2, 8, w, h, &[], 0, |x, y| colour(x, y).to_vec())
}

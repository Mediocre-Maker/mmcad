//! mmcad-lang: Dual notation parsers/evaluators for empirical LLM ablation.
//!
//! - Candidate A (`pipeline` / Mmcad-Pipe): In-distribution declarative/pipeline dialect
//!   (`name = prim(...) | op(...)`) with named keyword arguments and semantic selectors.
//! - Candidate B (`compact` / Mmcad-DSL): Compact EBNF-specified positional line-oriented DSL
//!   (`box f 4 2 .4` / `sub f cyl .5 1 @ ...`).

pub mod compact;
pub mod pipeline;

pub use pipeline::{parse_variant_spec, ParsedVariant};

use mmcad_core::{Observation, Scene};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    Pipe,
    Compact,
}

/// Validate a discrete integer count argument (`>= min_val`, finite, whole number).
pub(crate) fn parse_count(val: f64, param: &str, min_val: usize, ctx: &str) -> Result<usize, String> {
    if !val.is_finite() {
        return Err(format!(
            "{ctx}: '{param}' must be a finite whole number >= {min_val} (got {val})"
        ));
    }
    if val < 0.0 || (val - val.round()).abs() > 1e-9 {
        return Err(format!(
            "{ctx}: '{param}' must be a whole number >= {min_val} (got {val})"
        ));
    }
    if val > 1_000_000.0 {
        return Err(format!("{ctx}: '{param}' is out of range (got {val})"));
    }
    let n = val.round() as usize;
    if n < min_val {
        return Err(format!(
            "{ctx}: '{param}' must be a whole number >= {min_val} (got {n})"
        ));
    }
    Ok(n)
}

impl Dialect {
    pub fn parse_name(s: &str) -> Result<Self, String> {
        match s.to_lowercase().as_str() {
            "pipe" | "mmcad-pipe" | "a" | "default" => Ok(Self::Pipe),
            "compact" | "dsl" | "mmcad-dsl" | "b" => Ok(Self::Compact),
            _ => Err(format!("unknown dialect '{s}' (use 'pipe' or 'compact')")),
        }
    }
}

/// Maximum script or inline variant payload size accepted by `mmcad-lang` (4 MiB).
pub const MAX_SCRIPT_BYTES: usize = 4 * 1024 * 1024;

fn eval_script_inner(
    scene: &mut Scene,
    dialect: Dialect,
    src: &str,
    variant: Option<&ParsedVariant>,
) -> Result<Observation, String> {
    if src.len() > MAX_SCRIPT_BYTES {
        return Err(format!(
            "script exceeds maximum size ({MAX_SCRIPT_BYTES} bytes, got {})",
            src.len()
        ));
    }
    if variant.is_some() && dialect != Dialect::Pipe {
        return Err("--variant overrides are only supported for the 'pipe' dialect".into());
    }
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = Instant::now();
    let prev = scene.current_invariants();
    scene.take_notes();
    scene.take_warnings();
    scene.take_authoring_traps();
    scene.push_undo();
    let res = match (dialect, variant) {
        (Dialect::Pipe, Some(v)) => pipeline::eval_pipe_with_variant(scene, src, v),
        (Dialect::Pipe, None) => pipeline::eval_pipe(scene, src),
        (Dialect::Compact, _) => compact::eval_compact(scene, src),
    };
    match res {
        Ok(()) => {
            #[cfg(not(target_arch = "wasm32"))]
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            #[cfg(target_arch = "wasm32")]
            let ms = 0.0;
            Ok(scene.observe(ms, Some(&prev)))
        }
        Err(err) => {
            let _ = scene.undo();
            Err(err)
        }
    }
}

/// Evaluate a script in the chosen dialect against a Scene, returning a compact Observation.
/// On any error, the Scene is automatically rolled back to its pre-eval state (transactional!).
pub fn eval_script(scene: &mut Scene, dialect: Dialect, src: &str) -> Result<Observation, String> {
    eval_script_inner(scene, dialect, src, None)
}

/// Evaluate a script in the chosen dialect with inline top-level binding overrides (`--variant`).
pub fn eval_script_with_variant(
    scene: &mut Scene,
    dialect: Dialect,
    src: &str,
    variant: &ParsedVariant,
) -> Result<Observation, String> {
    eval_script_inner(scene, dialect, src, Some(variant))
}

/// Formal GBNF grammar for zero-syntax-error constrained decoding (llama.cpp / XGrammar / vLLM).
#[cfg(not(feature = "mmcad-model"))]
pub const SPEC_PIPE_GBNF: &str = include_str!("../../../grammar/mmcad_pipe.gbnf");
/// Formal GBNF grammar including opt-in `mmcad-model` station-loft, ring-weld, hem, and fold tokens.
#[cfg(feature = "mmcad-model")]
pub const SPEC_PIPE_GBNF: &str = include_str!("../../../grammar/mmcad_pipe_model.gbnf");

/// Core system prompt spec for Candidate A (Mmcad-Pipe) — kept constant for MCP `tools/list` parity.
pub const SPEC_PIPE_CORE: &str = r#"Mmcad-Pipe (Z-up mm; units(mm|cm|m|in); # comment; _tmp):
name=expr|op; def f(a,b=1)=expr; [e for i in range(n|a,b,s)]; assert c,"m"; del("name")
Math: + - * / % == != < <= > >= pi sqrt abs min max clamp pow floor ceil round sin cos tan asin acos atan atan2 deg rad vary
Prims(at=,z0=): box(x,y,z) cyl(r,h) cone(r0,r1,h) sphere(r) torus(R,r) pipe(ro,ri,h) thread gear(z,m=,h=,bore=) fillet2d extrude2d(p) bevel_extrude revolve loft loft3d(s,sharp_corners=) arc_tube tube strand(p,w=) text3d(s,h=,d=)
Ops: add(b,at=) cut(b,at=,tag=) intersect join inst(p,at=) pivot socket extras mirror(x|y|z) array(n,d) radial shell(t) subsurf(1,crease=) bevel(e,w) crease extrude(f,d) inset deform decimate(r=) move rot(x,y,z,pivot=) rot_local scale align on(b) align_z0 mat(n,color=) slot(n) color vcolor smooth_normals volume_normals transfer_normals(p) project_uv(m) oct_normals(s) intent(s) clearance connected grounded wall_around_hole section
Nature: hull branches tips tufts subdivide displace scatter filter snap place merge phyllotaxis shade moss bake on_hull(az,el) on_hull_normal(az,el)
Topics: hardsurface nature deform curves uv remesh scene print <op>"#;

/// Concise system prompt spec for Candidate A (Mmcad-Pipe).
/// Keeps core MCP `tools/list` schema strictly <800 o200k tokens; advanced domains load on-demand via `spec_topic`.
#[cfg(not(feature = "mmcad-model"))]
pub const SPEC_PIPE: &str = SPEC_PIPE_CORE;

/// System prompt spec for Candidate A (Mmcad-Pipe) with opt-in `mmcad-model` station-loft commands.
#[cfg(feature = "mmcad-model")]
pub const SPEC_PIPE: &str = r#"Mmcad-Pipe (Z-up mm; units(mm|cm|m|in); # comment; _tmp):
name=expr|op; def f(a,b=1)=expr; [e for i in range(n|a,b,s)]; assert c,"m"; del("name")
Math: + - * / % == != < <= > >= pi sqrt abs min max clamp pow floor ceil round sin cos tan asin acos atan atan2 deg rad vary
Prims(at=,z0=): box(x,y,z) cyl(r,h) cone(r0,r1,h) sphere(r) torus(R,r) pipe(ro,ri,h) thread gear(z,m=,h=,bore=) fillet2d extrude2d(p) bevel_extrude revolve loft loft3d(s,sharp_corners=) station_loft(rows,axis=|path=,segs=,rings=,open=,start_ring=,end_ring=,folds=) station(s,hw,f,b,square=2,cx=0,cy=0,twist=0) arc_tube tube strand(p,w=) text3d(s,h=,d=)
Ops: add(b,at=) cut(b,at=,tag=) intersect join ring_of(p,end) weld([a,b],tol=) hem(end=,thickness=,turn=,flare=) inst(p,at=) pivot socket extras mirror(x|y|z) array(n,d) radial shell(t) subsurf(1,crease=) bevel(e,w) crease extrude(f,d) inset deform decimate(r=) move rot(x,y,z,pivot=) rot_local scale align on(b) align_z0 mat(n,color=) slot(n) color vcolor smooth_normals volume_normals transfer_normals(p) project_uv(m) oct_normals(s) intent(s) clearance connected grounded wall_around_hole section
Nature: hull branches tips tufts subdivide displace scatter filter snap place merge phyllotaxis shade moss bake on_hull(az,el) on_hull_normal(az,el)
Topics: hardsurface nature deform curves uv remesh scene print model <op>"#;

/// Compact single-symbol reference table (`"a|b"` aliases share one entry to keep `.rodata` small).
const SYMBOL_SPECS: &[(&str, &str)] = &[
    ("assert", "assert <expr> [, \"label\"] — exits 2 (CLI) / isError (MCP) with witness coords on failure. Ops: == != < <= > >=. Ex: assert clearance(a,b) >= 0.5, \"fit\""),
    ("box", "box(sx, sy=sx, sz=sy, at=, z0=, rot=) — centered Z-up rectangular solid."),
    ("cyl|cylinder|prism", "cyl(r, h, segs=32, axis=z, at=, z0=, rot=) — cylinder or regular prism (segs=6 hex)."),
    ("cone|frustum", "cone(r0, r1, h, segs=32, axis=z, at=, z0=) — cone (r1=0) or frustum."),
    ("sphere", "sphere(r, segs=24, at=, z0=) — closed UV sphere."),
    ("torus", "torus(R, r, segs=32, at=, z0=) — torus around Z axis."),
    ("pipe|hollow_cyl", "pipe(r_out, r_in, h, segs=32, axis=z, at=, z0=) — hollow tube."),
    ("thread|helix", "thread(r_minor, r_major, pitch, turns=4, segs=28, at=, z0=) — solid helical thread."),
    ("gear", "gear(teeth, module=1, h=1, pressure_angle=20, bore=0, backlash=0, at=, z0=) — involute spur gear with balanced cap triangulation."),
    ("fillet2d|fillet_2d", "fillet2d([(x,y)|(x,y,r), ...], r=0, closed=true, segs=8) — per-corner 2D contour fillets with proportional edge clamping and duplicate cleanup."),
    ("extrude2d", "extrude2d(pts2, z0=0, z1=1, holes=[], plane=\"xy\"|\"xz\"|\"yz\", h=, center=false, bevel=) — watertight extrusion with semantic cap tags (top/bottom, front/back, left/right)."),
    ("bevel_extrude|ridge_extrude", "bevel_extrude(pts2, z0=-0.05, z1=0.05, mode=\"diamond\"|\"hex\"|\"wedge\"|\"chisel\", angle=, dir=, spread=75, edge=0, crease=28)"),
    ("revolve", "revolve([(r,z),...], segs=32, elliptic=(1,1), pleats=0, depth=0, phase=0) — lathe solid around Z."),
    ("loft", "loft([(z, pts2), ...], segs=24) — Z-stacked multi-section loft."),
    ("loft3d", "loft3d(sections, segs=24, closed=false, subdiv=0, sharp_corners=false, crease_angle=35) — centroid-stabilized 3D rail/frame loft."),
    ("arc_tube", "arc_tube(center, rx, rz, a0, a1, r=, segs=24) — XZ elliptical arc tube."),
    ("tube", "tube(pts3, r=0.08, segs=12, closed=false) — closed-end swept polyline tube."),
    ("strand", "strand(path, width=0.2, thick=0.4*w, normal=, twist=0, segs=8, blunt=false, subdiv=2, band_attr=, band_id=0) — ribbon/lock sweep."),
    ("sweep", "sweep(profile2d, path3d, scale_end=1, twist=0, closed=false) — rail sweep along 3D path."),
    ("bezier", "bezier(pts3, segs=24) — Bezier curve point list."),
    ("nurbs|bspline", "nurbs(pts3, degree=3, segs=32, weights=) — clamped B-spline/NURBS path."),
    ("add|union", "a | add(b, at=) | union([m1, m2, ...]) — exact manifold CSG union."),
    ("cut|sub|diff", "a | cut(b, at=, tag=) — exact CSG subtraction; tags cut faces 'hole' plus optional custom tag for wall_around_hole()."),
    ("intersect", "a | intersect(b) — exact CSG intersection (empty when disjoint)."),
    ("join", "join(a, b, ...) | a | join(b, at=) — multi-shell composite preserving materials/UVs/intents."),
    ("component|group", "component(a, b, ...) — recursively flattens nested component-in-component geometry while keeping distinct part shading groups."),
    ("inst", "inst(proto, at=, rot=, scale=, z0=) — shared-mesh glTF node instance preserving proto pivot, sockets, and node/material extras."),
    ("pivot", "part | pivot(x, y, z) — sets authored local pivot preserved across inst() and .glb export."),
    ("socket|marker", "part | socket(name, at=(0,0,0), rot=(0,0,0)) | socket(name, pos=(0,0,0), rot=(0,0,0)) — child or standalone empty glTF transform node."),
    ("extras|node_extras", "part | extras(k=v, ...) — attaches custom glTF node.extras JSON metadata."),
    ("mat_extras", "part | mat_extras(k=v, ...) — attaches custom glTF material.extras JSON metadata."),
    ("del|remove", "del(\"name\") — remove live public part or socket from scene (quoted string required)."),
    ("text3d|text", "text3d(\"TEXT\", size=0.5, depth=0.1, at=, z0=, rot=) — watertight 3D extruded vector text."),
    ("mirror", "part | mirror(x|y|z, union=true) — mirrors solid across axis plane."),
    ("array|pattern_linear", "part | array(count, step, union=true) — linear pattern."),
    ("radial|pattern_radial", "part | radial(count, r=0, axis=z, union=true) — polar pattern."),
    ("shell", "part | shell(t, open_top=false) — hollowed solid shell (empty input stays empty)."),
    ("solidify", "part | solidify(t, offset=-1, open_top=false) — vertex-normal offset shell."),
    ("subsurf|subdiv", "part | subsurf(levels=1, crease=false) — Catmull-Clark subdivision."),
    ("bevel", "part | bevel(edges, w, segs=1, angle=) — edge chamfer/fillet (vertical|top_rim|bottom_rim|outer_rim|sharp|all)."),
    ("crease|smooth", "part | crease(angle=35, weighted=true) — dihedral split-normal smoothing groups."),
    ("flat", "part | flat() — flat per-face normals."),
    ("extrude", "part | extrude(faces, dist) — face normal extrusion."),
    ("inset", "part | inset(faces, amt, depth=0) — coplanar face inset."),
    ("deform", "part | deform(\"bend\"|\"twist\"|\"taper\"|\"curve\"|\"pull\"|\"push\"|\"inflate\"|\"pinch\"|\"flatten\"|\"lattice\", ...) — run `mmcad spec --topic deform` for full args."),
    ("decimate|lod", "part | decimate(ratio=0.5, strict=true, preserve_creases=true, preserve_uv=true) — QEM LOD."),
    ("remesh", "part | remesh(voxel_size=0.08) — Surface Nets manifold remesh."),
    ("bisect", "part | bisect(normal=(0,0,1), offset=0, clear_inner=false) — exact plane cut + cap."),
    ("load|import", "load(\"path.glb|3mf|obj|stl\", yup=, preserve_scene=false) — import external mesh scaled into scene unit. Top-level statement `load(\"multi_part.glb\", preserve_scene=true)` preserves node boundaries, transforms, sanitized names, PBR materials, node/material extras, and empty socket nodes into Scene::parts and Scene::scene_sockets."),
    ("move|translate", "part | move(x, y, z) — translate by vector."),
    ("rot|rotate", "part | rot(rx, ry, rz, pivot=\"center\"|(px,py,pz)) — rotate by Euler degrees (default world origin (0,0,0))."),
    ("rot_local", "part | rot_local(rx, ry, rz) — rotate by Euler degrees around part authored pivot or bbox center."),
    ("scale", "part | scale(sx, sy=sx, sz=sy) — scale axes."),
    ("align", "part | align(axis, min|center|max, val) — align bbox face/center."),
    ("on|place_on", "part | on(base, gap=0) — stack part flush on base top."),
    ("align_z0", "part | align_z0(z=0) — move bbox min Z to z."),
    ("mat|material", "part | mat(name, color=(r,g,b[,a]), metallic=0.1, roughness=0.5, alpha=, faces=) — sRGB PBR material."),
    ("slot|material_slot", "part | slot(name, faces=) — deterministic glTF primitive/material slot split."),
    ("color", "part | color(r, g, b) — quick sRGB base color."),
    ("vcolor", "part | vcolor(r, g, b, a=1, faces=) — linear COLOR_0 vertex attribute."),
    ("vattr", "part | vattr(\"_NAME\", val, kind=vec3|vec4|normal, faces=) — custom glTF vertex attribute."),
    ("smooth_normals", "part | smooth_normals(attr=\"_OUTLINE_NORMAL\") — welded smooth normal attr."),
    ("volume_normals", "part | volume_normals(center=, radius=, attr=\"_VOLUME_NORMAL\") — ellipsoid proxy normal attr."),
    ("transfer_normals", "part | transfer_normals(proxy, blend=1, attr=, faces=) — BVH normal transfer."),
    ("project_uv", "part | project_uv(mode=\"planar\"|\"cylindrical\"|\"box\", axis=\"z\", bounds=, uv_rect=, channel=0, faces=)"),
    ("oct_normals|pack_oct_normals", "part | oct_normals(src=\"_OUTLINE_NORMAL\", range=\"01\"|\"snorm\") — octahedral TEXCOORD_1 pack."),
    ("unwrap|uv", "part | unwrap(angle=45, margin=0.01) — LSCM conformal UV unwrap."),
    ("bake|bake_texture", "part | bake(size=512) — shared PNG PBR baseColorTexture atlas bake."),
    ("shade|paint", "part | shade(mode, color=, accent=, freq=2.2, warp=1.3, edge_accent=, moss=, metallic=, roughness=)"),
    ("moss", "part | moss(color=, min_normal_z=0.55, blend=0.18, noise=0.16, seed=1)"),
    ("hull", "hull(pts|mesh|count=, r=, jitter=0.28, flat_bottom=true, seed=1) — convex hull."),
    ("on_hull", "on_hull(az, el, out=0, center=, radius=, crown_volume=0, top_lift=0) — ellipsoid anchor point."),
    ("on_hull_normal", "on_hull_normal(az, el, center=, radius=, crown_volume=0, top_lift=0) — analytic unit normal."),
    ("branches", "branches(length=, d=, levels=, children=, min_d=, seed=) — closed tapered branch tree."),
    ("tips", "tips(tree) — terminal branch Frames."),
    ("tufts", "tufts(shape=\"cone\"|\"pad\", blades=, lobes=, h=, w=, seed=) — grass/foliage tufts."),
    ("subdivide", "part | subdivide(step) — midpoint max-edge subdivision."),
    ("displace", "part | displace(field, amp=0.1, step=, fade=, pin_bottom=true) — noise displacement."),
    ("scatter", "target | scatter(count=24, min_dist=0, seed=1) — Poisson-ish surface Frames."),
    ("filter", "frames | filter(min_normal_z=, max_normal_z=, min_z=, max_z=, limit=) — filter Frames."),
    ("snap", "prop | snap(target, at=, offset=0, upright=1, z_min=) — snap prop or points onto surface."),
    ("place", "prop | place(frames, offset=0, upright=0, scale_var=0, union=false, seed=1) — instance/place on Frames."),
    ("merge", "merge([parts...], union=false) — combine parts (union=false sets socket-organic intent)."),
    ("phyllotaxis", "phyllotaxis(count, r=, h=, z0=0, dome=, seed=1) — golden-angle spiral Frames."),
    ("vary", "vary(base, spread, index, seed=1) — deterministic per-index scalar variation."),
    ("units|unit", "units(mm|cm|m|in) — sets scene modeling unit (default mm; .glb always exports meters)."),
    ("intent", "intent(\"press-fit\"|\"snap-fit\"|\"thread\", with=part) — suppresses expected fit interference."),
    ("clearance", "clearance(a, b) — signed minimum distance (>0 gap, 0 flush, <0 penetration) with witness coords."),
    ("connected", "connected(target=\"scene\", tol=1e-3) — true if target forms one connected contact/topology graph."),
    ("grounded", "grounded(target=\"scene\", z=0, tol=1e-3) — true if target rests flush on z plane without floating/sinking."),
    ("wall_around_hole", "wall_around_hole(part, selector=\"\", at=) — min radial wall thickness around cylindrical bores/insert tags."),
    ("section", "section(part, z=0) — planar Z cross-section loop count, area, and perimeter."),
    ("def", "def name(a, b=default) = expr — lexical macro definition."),
    ("range", "range(stop) | range(start, stop, step=1) — integer sequence for list comprehensions."),
    #[cfg(feature = "mmcad-model")]
    ("station_loft", "station_loft(rows, axis=z|path=, segs=32, rings=, open=none|start|end|both, start_ring=, end_ring=, folds=) — monotone cubic superellipse loft with optional RMF curve, shared rings, and ridge-snapped folds. Row: (s, half_width, front, back, square=2, cx=0, cy=0, twist=0) or station(...)."),
    #[cfg(feature = "mmcad-model")]
    ("station|row", "station(s, half_width, front, back, square=2, cx=0, cy=0, twist=0) — named station row helper for station_loft()."),
    #[cfg(feature = "mmcad-model")]
    ("ring_of", "ring_of(part, \"start\"|\"end\") — ordered boundary vertex loop for shared-ring station_loft() and weld()."),
    #[cfg(feature = "mmcad-model")]
    ("weld", "weld([a, b, ...], tol=1e-5) | a | weld(b, tol=1e-5) — topologically welds coincident open rings into one watertight manifold solid; errors on count, winding, or position mismatch."),
    #[cfg(feature = "mmcad-model")]
    ("hem", "part | hem(end=\"end\"|\"start\"|\"both\", thickness=, turn=, flare=0) — folds open end(s) inward with mitered wall thickness and optional flare into a watertight cuff."),
];

/// Compact single-symbol documentation lookup (lower token cost than full/topic specs).
pub fn spec_symbol(op: &str) -> Option<&'static str> {
    let key = op.trim().trim_end_matches("()").to_ascii_lowercase();
    if key.is_empty() {
        return None;
    }
    for &(aliases, doc) in SYMBOL_SPECS {
        if aliases.split('|').any(|a| a == key) {
            return Some(doc);
        }
    }
    None
}

/// Progressive on-demand Tier-1 domain specs (paid 0 tokens unless requested!).
pub fn spec_topic(topic: &str) -> Result<&'static str, String> {
    match topic.trim().to_lowercase().as_str() {
        "hardsurface" | "bevel" => Ok(
            "Mmcad-Pipe // Hard-Surface Bevel Extrusion, Crease Normals & PBR Baking:\n\
             - `bevel_extrude(pts2, z0=-0.05, z1=0.05, mode='diamond'|'hex'|'wedge'|'chisel', angle=36, dir=(1,0), spread=75, edge=0, crease=28)` (or `extrude2d(..., bevel=...)`) — strictly manifold 3D beveled blades, spearheads, shields, and chamfered plates\n\
             - `bevel(edges, w, segs=1, angle=36)` — edge bevel with optional explicit chamfer slope angle (10..=80 deg)\n\
             - `crease(angle=35, weighted=true)` / `smooth(...)` / `flat()` — dihedral smoothing groups & split glTF vertex normals\n\
             - `shade(mode='steel'|'wood'|'bronze'|'stone'|..., metallic=, roughness=, edge_accent=0.75)` + `merge` + `bake(size=512)` -> multi-PBR glTF materials sharing a non-overlapping 512x512 baked PNG atlas"
        ),
        "deform" => Ok(
            "Mmcad-Pipe // Deform, Local Falloff Sculpt, Multi-Cell Lattice & Solidify:\n\
             - `solidify(t, offset=-1.0, open_top=false)` — true vertex-normal offset shell (safe on concave/curved shapes)\n\
             - `deform(\"bend\"|\"twist\"|\"taper\", axis=x|y|z, angle=45, factor=0.5, subdivs=0)` — auto-subdivides & deforms\n\
             - `deform(\"curve\", path=[(x,y,z),...], axis=x|y|z)` — parallel-transport curve warp (accepts `bezier()`/`nurbs()`)\n\
             - `deform(\"pull\"|\"push\"|\"inflate\"|\"pinch\"|\"flatten\", at=(x,y,z), r=0.2, dir=(0,0,1), strength=0.05, falloff=\"smooth\"|\"linear\"|\"sharp\", mirror_x=false, subdivs=0)` — aliases `center`/`radius`/`factor`/`amount`. Falloff for `t=clamp(dist/r,0,1)`: `smooth=(1-t^2)^2`, `linear=1-t`, `sharp=(1-t)^2`. `mirror_x=true` evaluates primary `(at,dir)` and mirrored `((-at.x,at.y,at.z),(-dir.x,dir.y,dir.z))` symmetrically from original positions.\n\
             - `deform(\"lattice\", corners=[8 Vec3])` — backward-compatible 2x2x2 trilinear FFD cage\n\
             - `deform(\"lattice\", nx=2, ny=2, nz=2, points=[nx*ny*nz Vec3] | deltas=[nx*ny*nz Vec3], subdivs=, adaptive=false)` — tensor-product Bernstein Bezier FFD (`nx,ny,nz` in `2..=8`; index order `iz*(ny*nx)+iy*nx+ix`; `offsets=` aliases `deltas=`). Explicit `subdivs=0` skips subdivision (exact 1.0x triangle count); `adaptive=true` skips subdivision when the mesh already has sufficient edge/vertex resolution along the lattice axes while still subdividing coarse low-poly inputs; omitted `subdivs` with `adaptive=false` preserves automatic subdivision."
        ),
        "curves" => Ok(
            "Mmcad-Pipe // Curves, Sketch Holes, Pleated Revolve & 3D Loft:\n\
             - `bezier([(x,y,z),...], segs=24)` -> returns 3D path list for `tube()`, `sweep()`, `deform(\"curve\")`\n\
             - `nurbs([(x,y,z),...], degree=3, segs=32, weights=)` -> clamped Cox-de Boor NURBS 3D path\n\
             - `fillet2d([(x,y)|(x,y,r),...], r=0.0, closed=true, segs=8)` -> per-corner 2D fillets (closed or open polylines) with proportional edge clamping & duplicate-contour cleanup\n\
             - `extrude2d(outer, z0, z1, holes=[[(x,y),...], ...], plane=\"xy\"|\"xz\"|\"yz\")` -> watertight extrusion with inner holes, semantic cap/side tag remapping (`top`/`bottom`, `front`/`back`, `left`/`right`), and balanced ear-clipped caps\n\
             - `revolve([(r,z),...], segs=32, elliptic=(1.0,1.0), pleats=0, depth=0.0, phase=0.0)` -> `x=r_eff*ex*cos(t)`, `y=r_eff*ey*sin(t)`, `r_eff=r*(1+depth*cos(pleats*t+phase))` (`|depth|<0.85`, pole closure at `r=0`, warns if `segs<2*pleats`)\n\
             - `loft3d(sections, segs=24, closed=false, subdiv=0, sharp_corners=false, crease_angle=35.0)` -> accepts framed 2D sections `[(Frame, [(u,v),...]), ...]` or `[((ox,oy,oz), (tx,ty,tz), [(u,v),...]), ...]` (parallel-transport aligned) OR explicit 3D closed polygon loops `[[(x,y,z),...], ...]` (minimum-twist cyclic resampling, Catmull-Rom ring subdivision when `subdiv>0`, watertight ear-clipped caps or closed loop). When `sharp_corners=true`, vertices whose exterior turning angle >= `crease_angle` deg are pinned, remaining `segs` are allocated proportionally across spans (Largest-Remainder), corners align deterministically across sections, and longitudinal sharp edges receive split normals.\n\
             - `sweep(profile2d, path3d, scale_end=1.0, twist=0.0, closed=false)` -> tapered/twisted 3D rail sweep\n\
             - `strand(path, width=0.20, thick=0.4*width, normal=None, twist=0.0, segs=8, blunt=false, subdiv=2, band_attr=None, band_id=0.0)` -> watertight elliptical ribbon/lock/horn sweep with normalized `TEXCOORD_0` `(u_across, v_along)` in `[0..1]`; optional `band_attr=\"_HAIR_BAND\"` (alias `attr=`) emits `VEC4` `(u_across, v_along, width_ratio, band_id)`\n\
             - `on_hull(az, el, out=0.0, center=(0,0,0.5), radius=(0.42,0.44,0.44), crown_volume=0.0, top_lift=0.0)` / `on_hull_normal(az, el, center=..., radius=..., crown_volume=0.0, top_lift=0.0)` -> ellipsoid placement & analytic unit outward normal (Z-up: `+Z` crown `el=+90`, `-Y` front `az=0`, `+X` right `az=+90`, `+Y` back `az=+-180`; `el` in `-90..90`; `crown_volume`/`top_lift` ramp smoothly via cubic smoothstep over `el=20..70` deg)"
        ),
        "uv" | "normals" => Ok(
            "Mmcad-Pipe // Split/Smooth Normals, Linear Vertex Attributes, LSCM UVs & Multi-PBR Baking:\n\
             - `vcolor(r, g, b, a=1.0, faces=)` — assigns exact linear `COLOR_0` RGBA values WITHOUT sRGB gamma conversion (for 4-channel shader control masks; raw GLB emits `VEC4 FLOAT`, `--quantize` emits normalized `UNSIGNED_SHORT`)\n\
             - `vattr(\"_NAME\", (x,y,z)|(x,y,z,w), kind=vec3|vec4|normal, faces=)` — assigns custom glTF 2.0 vertex attribute (name must start with `_`, uppercase ASCII/digits/`_`)\n\
             - `smooth_normals(attr=\"_OUTLINE_NORMAL\")` — position-welded area-weighted unit smooth normals ignoring `crease` splits (transformed & renormalized by `rot`/`scale`/`mirror`)\n\
             - `volume_normals(center=(0,0,0), radius=(1,1,1), attr=\"_VOLUME_NORMAL\")` — analytic outward ellipsoid proxy normals `normalize((p-center)/radius^2)`\n\
             - `transfer_normals(proxy, blend=1.0, attr=None, faces=None)` — BVH nearest-triangle barycentric normal transfer mixed by `blend` in `[0..1]`; `attr=None` writes explicit shading `NORMAL`, `attr=\"_NAME\"` writes `Normal3` custom attr (max macro call budget bumped to 32,768 with depth guard 48)\n\
             - `project_uv(mode=\"planar\"|\"cylindrical\"|\"box\", axis=\"z\", bounds=None, uv_rect=(0,0,1,1), channel=0, faces=None)` — deterministic analytical projection into `TEXCOORD_0` (`channel=0`) or `TEXCOORD_1` (`channel=1`). Z-up planar axis->(u,v): `z/+z -> (x,y)`, `-z -> (max.x-x,y)`, `y/-y -> (x,z)`, `+y -> (max.x-x,z)`, `x/+x -> (y,z)`, `-x -> (max.y-y,z)`. Cylindrical uses `atan2(rx,ry)/(2*pi)+0.5` around bounds center (`z`: `rx=x-cx, ry=-(y-cy)`; `y`: `rx=x-cx, ry=z-cz`; `x`: `rx=y-cy, ry=z-cz`) with seam-unwrap and pole averaging. Box picks dominant face normal axis (`X>=Y>=Z`).\n\
             - `oct_normals(src=\"_OUTLINE_NORMAL\", range=\"01\"|\"snorm\")` (alias `pack_oct_normals`) — packs glTF Y-up `(nx,nz,-ny)` octahedral normals into `TEXCOORD_1` (falls back to welded smooth normals if `_OUTLINE_NORMAL` is absent; prefer `range=\"01\"` with `--quantize`). GLSL/WGSL decode: `e = (range==\"01\") ? uv*2.0-1.0 : uv; n = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y)); t = max(-n.z, 0.0); n.x += (n.x >= 0.0) ? -t : t; n.y += (n.y >= 0.0) ? -t : t; return normalize(n);`\n\
             - `material_slot(name, faces=None)` (alias `slot`) — splits exported glTF `primitives[]`/`materials[]` deterministically (`BTreeMap` order) without clobbering PBR `color`/`alpha`/`metallic`/`roughness`\n\
             - `crease(angle=35, weighted=true)` / `smooth(angle=35, weighted=true)` / `flat()` — dihedral smoothing groups & hard-edge split `NORMAL`s in GLB\n\
             - `unwrap(angle=45, margin=0.01)` — pure-Rust LSCM conformal UV unwrap + MaxRects atlas pack into [0,1]^2\n\
             - `bake(size=512)` — bakes procedural shaders (`steel|wood|bronze|stone|strata|bark|...`) + bevel ridge/cavity accents into one shared non-overlapping PNG `baseColorTexture` while preserving distinct per-part `metallicFactor`/`roughnessFactor` glTF materials\n\
             - `decimate(ratio=0.5, faces=None, strict=true, preserve_creases=true, preserve_uv=true)` — strict-safe QEM LOD with spatial 1-ring self-intersection rejection, normal-flip/sliver rejection, seam/UV/COLOR_0 penalties, attribute interpolation (`TEXCOORD_0/1`, `COLOR_0`, `Normal3`), and bounded step-back snapshot recovery with WARN"
        ),
        "remesh" => Ok(
            "Mmcad-Pipe // Remesh, Bisect & Import:\n\
             - `remesh(voxel_size=0.08)` — pure-Rust Surface Nets voxel remesh (heals dirty/multi-shell meshes to watertight)\n\
             - `bisect(normal=(0,0,1), offset=0.0, clear_inner=false)` — exact watertight half-space plane cut + planar cap\n\
             - `load(\"path.glb|obj|stl\")` — import external 3D asset (or in-memory asset key); top-level statement `load(\"multi_part.glb\", preserve_scene=true)` preserves per-node scene parts, PBR materials, extras, and empty socket nodes"
        ),
        "scene" => Ok(
            "Mmcad-Pipe // Multi-Object glTF Scene Graph, Rendering & Materials:\n\
             - `--scene` / MCP `export(..., scene=true)` exports all public parts (excluding `_`-locals) as separate glTF 2.0 nodes in physical meters (`1 mm = 0.001 m`, `units(m)` = `1.0x`), rejecting non-finite `f32` values prior to serialization. Use `_`-prefixed locals or `del(\"name\")` (quoted string required) to exclude intermediate helpers; standalone `socket(\"name\", pos=(...), rot=(...))` emits root empty glTF transform nodes. `pivot(x,y,z)`, `socket(name, at=, rot=)`, `extras(k=v,...)`, and `mat_extras(k=v,...)` are preserved across `inst()` and `--quantize`; `component(...)` nests sub-assemblies accurately. Top-level statement `load(\"multi_part.glb\", preserve_scene=true)` reloads node boundaries, transforms, sanitized/disambiguated names, PBR materials (`sRGB<->linear`, `material.extras`), `node.extras`, and empty socket nodes into `Scene::parts` and `Scene::scene_sockets` (expression/pipe use fails with exit `1`).\n\
             - `--view <quad|iso|front|right|top|back|left|bottom>` selects single-view or 2x2 studio PNG framing (isometric PNG matches SVG `ISOMETRIC 3/4` orientation).\n\
             - `mat(name, color=(r,g,b)|(r,g,b,a), alpha=, faces=, ...)` and `color(r,g,b)` expect sRGB `[0..1]` values; `.glb` export converts RGB to linear glTF 2.0 `baseColorFactor` (IEC 61966-2-1), emits `alphaMode: BLEND` when `alpha < 1`, deduplicates identical materials across scene parts, and warns + deterministically disambiguates (`name_2`, ...) on conflicting same-name parameters. `material_slot(name, faces=)` (alias `slot`) splits glTF `primitives[]` deterministically in `BTreeMap` order without clobbering PBR values."
        ),
        "print" | "dfm" => Ok(
            "Mmcad-Pipe // Units & 3D-Printing DFM Gate:\n\
             - `units(mm|cm|m|in)` — set scene length unit (default `mm`). `.3mf` and `.step` emit matching units; `.glb` scales to glTF 2.0 meters.\n\
             - `assert <expr> [, \"label\"]` checks `clearance(a,b)` (signed gap/penetration), `connected(target=\"scene\")`, `grounded(target=\"scene\", z=0, tol=1e-3)`, and `wall_around_hole(part, selector=\"\", at=)` (exit `2` CLI / `isError: true` MCP with witness coords).\n\
             - `intent(\"press-fit\"|\"snap-fit\"|\"thread\", with=part)` — declare fit/engagement intent on a part or scene so `check`/`lint` suppresses expected pairwise interference.\n\
             - CLI: `mmcad check|lint` or `mmcad eval --print-check [--unit mm|cm|m|in] [--min-wall 0.8] [--max-overhang 45] [--bed WxDxH]` checks wall thickness, bed-contact/overhangs, floating islands, axial weak-section bottlenecks, and concave stress risers.\n\
             - MCP: `inspect(print_check=true)` runs DFM checks; `export(path, unit=...)` overrides export unit."
        ),
        "nature" | "organic" => Ok(
            "Mmcad-Pipe // Procedural Nature & Hard-Surface Props:\n\
             - Fields & Hull: `noise|fbm|ridged|strata|waves(freq=, octaves=, warp=, seed=)` ; `subdivide(step)` ; `displace(field, amp=, step=, fade=(z0,z1), pin_bottom=true)` ; `hull(pts|count=, r=(rx,ry,rz), jitter=, flat_bottom=true, seed=)`\n\
             - Branching & Tips: `branches(length=, d=, levels=, children=, attach=(t0,t1), angle=, azimuth=, length_ratio=, diameter_ratio=, tip_ratio=, min_d=, wander=, droop=, jitter=, facets=, segs=, seed=)` -> tapered closed tubes (optional `min_d` floor); `tips(tree)` -> terminal branch Frames\n\
             - Placement & Sampling: `scatter(target, count=, min_dist=, seed=)` -> Frames; `filter(min_normal_z=, max_normal_z=, min_z=, max_z=, limit=)` ; `offset(dist)` ; `snap(prop|pts, target, at=, offset=, upright=, z_min=)` ; `place(prop, frames, offset=, upright=, scale_var=, scale_by_frame=, yaw_jitter=, z_min=, seed=)` ; `merge([parts...], union=false)`\n\
             - Vegetation & Variation: `tufts(shape='cone'|'pad', blades=, lobes=, h=, w=, spread=, lean=, curl=, amp=, tip_ratio=, detail=, seed=)` ; `vary(base, spread, index, seed=)` ; `jitter(...)` ; `phyllotaxis(count, r=, h=, z0=, dome=, seed=)`\n\
             - `strand` & `on_hull`: `strand(path, width=0.20, thick=0.4*width, normal=, twist=0.0, segs=8, blunt=false, subdiv=2)` builds watertight ribbons, hair locks, and tapered horns; `on_hull(az, el, out=0.0, center=(0,0,0.5), radius=(0.42,0.44,0.44), crown_volume=0.0, top_lift=0.0)` and `on_hull_normal(...)` place & orient strands flush on an ellipsoid (Z-up, `-Y` front `az=0`, `+X` right `az=+90`, `+Z` crown `el=+90`; smoothstep over `el=20..70` deg)\n\
             - Spatial Shading & GLB Texture Bake: `shade(mode='steel'|'wood'|'bronze'|'stone'|'strata'|'bark'|'canopy'|'foliage'|'noise', color=, accent=, freq=, warp=, edge_accent=, moss=, moss_nz=, metallic=, roughness=, seed=)` ; `moss(color=, min_normal_z=, blend=, noise=, seed=)` ; `bake(size=512)` -> packs non-overlapping UVs + shared PNG baseColorTexture preserving per-material PBR."
        ),
        #[cfg(feature = "mmcad-model")]
        "model" | "garment" | "station_loft" => Ok(
            "Mmcad-Pipe // Opt-In Station Lofts, Shared Rings, Hems & Fold Strokes (`mmcad-model`):\n\
             - `station_loft(rows, axis=z|path=, segs=32, rings=, open=none|start|end|both, start_ring=, end_ring=, folds=)` — signed-power superellipse cross-sections (`(s, half_width, front, back, square=2)` or `station(..., cx=, cy=, twist=)`), Fritsch-Carlson monotone cubic interpolation per column (exact knots, zero overshoot), Wang et al. (2008) double-reflection RMF along `path=`, all-quad sides with normalized `(u, v)` and tags `side`, `ring_start`, `ring_end`.\n\
             - `ring_of(part, \"start\"|\"end\")` — returns ordered boundary loop points `[P_0, ..., P_{S-1}]` for exact `start_ring=` / `end_ring=` sharing with zero drift.\n\
             - `weld([a, b, ...], tol=1e-5)` (or `a | weld(b)`) — merges coincident opposite-winding open rings into one watertight manifold solid (`WT=ok NM=0 B=0`, 1 component, all-quad sides); fails clearly on ring count, winding, or position mismatch.\n\
             - `hem(end=\"end\"|\"start\"|\"both\", thickness=, turn=, flare=0)` — folds an open end back inside with mitered 3D normal offset (wall thickness within 1%) and optional smooth flare into a `--strict` watertight cuff.\n\
             - `folds=[([(s, angle_deg), ...], width, height), ...]` — snaps interior grid vertices onto each `(s, angle)` polyline and raises (or indents) a tapered crisp ridge without extra global subdivision."
        ),
        other => {
            if let Some(sym) = spec_symbol(other) {
                Ok(sym)
            } else {
                #[cfg(not(feature = "mmcad-model"))]
                return Err(format!("unknown spec topic or symbol '{other}' (valid topics: hardsurface, nature, deform, curves, uv, remesh, scene, print)"));
                #[cfg(feature = "mmcad-model")]
                return Err(format!("unknown spec topic or symbol '{other}' (valid topics: hardsurface, nature, deform, curves, uv, remesh, scene, print, model)"));
            }
        }
    }
}

/// Concise system prompt spec + EBNF for Candidate B (Mmcad-DSL), ~330 o200k tokens.
pub const SPEC_COMPACT: &str = r#"Mmcad-DSL (Z-up mm, watertight 3D line DSL; last modified part exports):
EBNF:
  stmt := 'new' ID prim | ('add'|'sub'|'int') ID (ID|prim) ['@' x y z (',' x y z)*] | mod | tx | 'unit' ('mm'|'cm'|'m'|'in')
  prim := 'box' sx sy sz [opts] | 'cyl' r h [segs] [ax] [opts] | 'cone' r0 r1 h [segs] [ax] [opts]
        | 'sph' r [opts] | 'tor' R r [opts] | 'rev' segs r0,z0 r1,z1 ...
        | 'arc' cx cy cz rx rz a0 a1 r [segs] | 'tube' r x0,y0,z0 ... | 'ext2' z0 z1 x0,y0 ...
  opts := ('@' x y z | 'z0' z | 'ax' x|y|z | 'rot' rx ry rz)*
  mod  := 'bev' ID vertical|top_rim|bottom_rim|outer_rim|sharp|all w [segs]
        | 'shl' ID t [open|closed] | 'ext' ID top|bottom|sides d | 'ins' ID top|bottom a [d]
        | 'subdiv' ID n | 'mov'|'rot'|'scl' ID a b c | 'z0' ID z | 'mir' ID x|y|z
  tx   := 'ckpt' ID | 'rb' ID | 'undo'
Notes: centered unless `@ x y z` or `z0 z`. `cyl` 6 segs vertices at k*60deg. `rev` auto-closes to r=0. `arc` is XZ ellipse (deg)."#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_issue_2_unknown_kwargs_and_clamp_warnings() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        // Unknown kwarg rejected
        let err = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1, foo=3)").unwrap_err();
        assert!(err.contains("unknown keyword argument 'foo'"), "err={err}");

        // Typo triggers "did you mean" suggestion
        let err2 = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1, widht=2)").unwrap_err();
        assert!(err2.contains("did you mean 'width'"), "err2={err2}");

        let err3 = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1) | bevel(vertical, 0.1, wdth=0.2)").unwrap_err();
        assert!(err3.contains("did you mean 'width'"), "err3={err3}");

        // Clamped segs emits WARN without failing valid geometry
        let obs = eval_script(
            &mut s,
            Dialect::Pipe,
            "p = loft([(0, [(-1,-1),(1,-1),(1,1),(-1,1)]), (2, [(-0.5,-0.5),(0.5,-0.5),(0.5,0.5),(-0.5,0.5)])], segs=200)",
        )
        .unwrap();
        assert!(obs.ok);
        assert!(
            obs.warnings.iter().any(|w| w.contains("loft: segs=200 clamped to 128")),
            "expected clamp warning, got {:?}",
            obs.warnings
        );
        assert!(obs.text.contains("WARN:"));
    }

    #[test]
    fn test_units_command_in_pipe_and_compact_and_print_spec_topic() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        assert_eq!(s.unit, mmcad_core::LengthUnit::Mm);

        let obs = eval_script(&mut s, Dialect::Pipe, "units(in)\nb = box(2, 1, 0.5)").unwrap();
        assert!(obs.ok);
        assert_eq!(obs.unit, mmcad_core::LengthUnit::In);
        assert!(obs.text.contains("unit=in"), "text={}", obs.text);

        let obs2 = eval_script(&mut s, Dialect::Compact, "unit cm\nbox c 4 2 1").unwrap();
        assert!(obs2.ok);
        assert_eq!(obs2.unit, mmcad_core::LengthUnit::Cm);
        assert!(obs2.text.contains("unit=cm"), "text={}", obs2.text);

        let topic = spec_topic("print").unwrap();
        assert!(topic.contains("--print-check") && topic.contains("units("));
    }

    #[test]
    fn test_parse_non_finite_revolve_negative_and_count_guards() {
        // 1. Pipe dialect: reject non-finite literals, arithmetic overflow, division by zero
        for bad_pipe in [
            "b = box(1e999, 1, 1)",
            "b = box(inf, 1, 1)",
            "b = box(-inf, 1, 1)",
            "b = box(nan, 1, 1)",
            "b = box(1/0, 1, 1)",
            "b = box(0/0, 1, 1)",
            "b = box(1e308 * 10, 1, 1)",
            "b = box(1e308 + 1e308, 1, 1)",
            "b = box(sqrt(-1), 1, 1)",
            "b = box(asin(2), 1, 1)",
        ] {
            let mut s = Scene::new();
            s.strict_manifold = true;
            assert!(
                eval_script(&mut s, Dialect::Pipe, bad_pipe).is_err(),
                "expected Pipe parse/eval error for: {bad_pipe}"
            );
        }

        // 2. Compact dialect: reject non-finite literals, overflow, division by zero
        for bad_compact in [
            "box b 1e999 1 1",
            "box b inf 1 1",
            "box b -inf 1 1",
            "box b nan 1 1",
            "box b 1/0 1 1",
            "box b 1e308*10 1 1",
        ] {
            let mut s = Scene::new();
            s.strict_manifold = true;
            assert!(
                eval_script(&mut s, Dialect::Compact, bad_compact).is_err(),
                "expected Compact parse/eval error for: {bad_compact}"
            );
        }

        // 3. Revolve rejects negative and non-finite radii in both dialects
        for bad_rev_pipe in [
            "r = revolve([(-0.5, 0.0), (1.0, 1.0)], segs=16)",
            "r = revolve([(0.5, 0.0), (-0.1, 1.0)], segs=16)",
        ] {
            let mut s = Scene::new();
            let err = eval_script(&mut s, Dialect::Pipe, bad_rev_pipe).unwrap_err();
            assert!(err.contains("non-negative") || err.contains("radius"), "err={err}");
        }
        {
            let mut s = Scene::new();
            let err = eval_script(&mut s, Dialect::Compact, "rev r 16 -0.5,0 1,1").unwrap_err();
            assert!(err.contains("non-negative") || err.contains("radius"), "err={err}");
        }

        // 4. Discrete count arguments reject negative, fractional, and below-min values
        for bad_cnt_pipe in [
            "c = cyl(1, 2, segs=-4)",
            "c = cyl(1, 2, segs=2)",
            "c = cyl(1, 2, segs=6.5)",
            "s = sphere(1, segs=3)",
            "s = sphere(1, segs=8.2)",
            "b = box(2, 2, 2) | bevel(vertical, 0.2, segs=0)",
            "b = box(2, 2, 2) | bevel(vertical, 0.2, segs=-1)",
            "b = box(2, 2, 2) | bevel(vertical, 0.2, segs=1.5)",
            "b = box(2, 2, 2) | subsurf(levels=-1)",
            "b = box(2, 2, 2) | subsurf(levels=1.5)",
            "b = box(1, 1, 1) | array(0, (2, 0, 0))",
            "b = box(1, 1, 1) | array(-2, (2, 0, 0))",
            "b = box(1, 1, 1) | array(2.5, (2, 0, 0))",
            "b = box(1, 1, 1) | radial(0, r=2)",
            "c = nurbs([(0,0,0), (1,1,0), (2,0,0)], degree=0)",
            "c = nurbs([(0,0,0), (1,1,0), (2,0,0)], degree=2.5)",
            "c = bezier([(0,0,0), (1,1,0)], segs=0)",
        ] {
            let mut s = Scene::new();
            assert!(
                eval_script(&mut s, Dialect::Pipe, bad_cnt_pipe).is_err(),
                "expected Pipe count error for: {bad_cnt_pipe}"
            );
        }

        for bad_cnt_compact in [
            "cyl c 1 2 -4",
            "cyl c 1 2 2",
            "cyl c 1 2 6.5",
            "sph s 1 3",
            "rev r 2 0.5,0 0.5,1",
            "box b 2 2 2\nbev b vertical 0.2 0",
            "box b 2 2 2\nsubdiv b -1",
            "box b 2 2 2\nsubdiv b 1.5",
        ] {
            let mut s = Scene::new();
            assert!(
                eval_script(&mut s, Dialect::Compact, bad_cnt_compact).is_err(),
                "expected Compact count error for: {bad_cnt_compact}"
            );
        }

        // Valid whole-number edge cases work cleanly (levels=0, fractional turns, exact division)
        let mut s = Scene::new();
        s.strict_manifold = true;
        let obs = eval_script(
            &mut s,
            Dialect::Pipe,
            "b = box(2, 2, 2) | subsurf(levels=0)\nt = thread(0.4, 0.5, 0.2, turns=2.5, segs=6/2*4)",
        )
        .unwrap();
        assert!(obs.ok);
    }

    #[test]
    fn test_def_macros_lexical_scope_kwargs_pipelines_and_guards() {
        let mut s = Scene::new();
        s.strict_manifold = true;

        // Positional, keyword, dependent default args, multi-line `|`, nested macros, pipe-into-macro,
        // and true lexical scoping (caller's `thickness` parameter must NOT shadow module `thickness` in `washer`)
        let script = r#"
thickness = 4.0
def washer(ro, ri=ro * 0.5, h=thickness) =
  pipe(ro, ri, h, z0=0)
  | bevel(top_rim, 0.3)

def drill_center(part, bore_r=1.5) = part | cut(cyl(bore_r, 40))

def outer_assembly(thickness, span=24) =
  washer(8)
  | add(box(span, 6, thickness, z0=0) | drill_center(bore_r=1.2))

part_a = outer_assembly(2.0)
part_b = washer(10, ri=3, h=5)
"#;
        let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap();
        assert!(obs.ok, "obs={}", obs.text);
        // Only part_a and part_b exist in scene.parts (zero macro parameter/local leaks)
        assert_eq!(s.part_names(), vec!["part_a".to_string(), "part_b".to_string()]);
        // In outer_assembly(2.0), washer(8) used module `thickness=4.0` (top Z = 4.0), NOT caller's `thickness=2.0`!
        let pa_inv = &obs.parts["part_a"];
        assert!((pa_inv.size[2] - 4.0).abs() < 1e-3, "lexical scope failed: {:?}", pa_inv.size);

        // Macro parameters do not leak into caller scope
        let leak_err = eval_script(&mut s, Dialect::Pipe, "def m(secret_p) = box(secret_p, 2, 2)\nx = m(4)\ny = box(secret_p, 2, 2)").unwrap_err();
        assert!(leak_err.contains("unknown identifier 'secret_p'"), "err={leak_err}");

        // Deterministic argument validation errors
        for (bad_code, expected_msg) in [
            ("def f(a, b=2) = box(a, b, 1)\np = f()", "missing required argument 'a'"),
            ("def f(a, b=2) = box(a, b, 1)\np = f(3, bogus=4)", "unknown keyword argument 'bogus'"),
            ("def f(a, bore=2) = box(a, bore, 1)\np = f(3, boer=4)", "did you mean 'bore'"),
            ("def f(a, b=2) = box(a, b, 1)\np = f(3, a=4)", "duplicate argument for 'a'"),
            ("def f(a, b=2) = box(a, b, 1)\np = f(a=3, a=4)", "duplicate keyword argument 'a'"),
            ("def f(a, b=2) = box(a, b, 1)\np = f(a=3, 4)", "positional argument cannot follow keyword argument"),
            ("def f(a, b=2) = box(a, b, 1)\np = f(1, 2, 3)", "expected at most 2 arguments, got 3"),
            ("def f(a, a=1) = box(a, 1, 1)", "duplicate parameter 'a'"),
            ("def box(a) = cyl(a, 1)", "cannot redefine"),
            ("def rec(x) = rec(x + 1)\np = rec(1)", "maximum macro call depth"),
            ("def a(x) = b(x)\ndef b(x) = a(x)\np = a(1)", "maximum macro call depth"),
        ] {
            let mut sc = Scene::new();
            sc.strict_manifold = true;
            let err = eval_script(&mut sc, Dialect::Pipe, bad_code).unwrap_err();
            assert!(
                err.contains(expected_msg),
                "for `{bad_code}`, expected `{expected_msg}`, got `{err}`"
            );
        }
    }

    #[test]
    fn test_list_comprehensions_range_isolation_and_solid_arrays() {
        let mut s = Scene::new();
        s.strict_manifold = true;

        // 1-, 2-, and 3-arg range(), loop-var lexical isolation (outer `i` preserved), bolt circle, and union([...])
        let script = r#"
i = 10
bolt_flange = cyl(20, 4, z0=0)
  | cut(cyl(4, 12))
  | cut(cyl(2, 12), at=[(13 * cos(2 * pi * i / 6), 13 * sin(2 * pi * i / 6), 2) for i in range(6)])

bars = union([box(3, 12, 3, at=(k * 2.5, 0, 0)) for k in range(1, 5)])
stepped = box(30, 10, 4, z0=0)
  | cut([cyl(1.5, 12, at=(x, 0, 2)) for x in range(-10, 11, 5)])
check_outer_i = box(i, 4, 2)
"#;
        let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap();
        assert!(obs.ok, "obs={}", obs.text);
        assert_eq!(obs.parts["bolt_flange"].genus, 7); // 1 center bore + 6 bolt circle holes
        assert_eq!(obs.parts["stepped"].genus, 5); // -10, -5, 0, 5, 10 -> 5 holes
        assert!((obs.parts["check_outer_i"].size[0] - 10.0).abs() < 1e-6);
        assert!(!obs.parts.contains_key("k") && !obs.parts.contains_key("x"));

        // Loop variable never leaks into outer scope when previously undefined
        let mut s2 = Scene::new();
        let err = eval_script(
            &mut s2,
            Dialect::Pipe,
            "_pts = [(idx, 0, 0) for idx in range(4)]\np = box(idx, 1, 1)",
        )
        .unwrap_err();
        assert!(err.contains("unknown identifier 'idx'"), "err={err}");

        // Negative step and empty range
        let mut s3 = Scene::new();
        s3.strict_manifold = true;
        let obs3 = eval_script(
            &mut s3,
            Dialect::Pipe,
            "_rev = [k for k in range(6, 0, -2)]\n_empty = [k for k in range(0)]\np = box(max(_rev), min(_rev), 2)",
        )
        .unwrap();
        assert!(obs3.ok);
        assert!((obs3.parts["p"].size[0] - 6.0).abs() < 1e-6);
        assert!((obs3.parts["p"].size[1] - 2.0).abs() < 1e-6);

        // Guards: step == 0, non-integer range, iteration cap
        for (bad_code, expected) in [
            ("_x = [i for i in range(0, 10, 0)]", "step must not be zero"),
            ("_x = [i for i in range(5, 5, 0)]", "step must not be zero"),
            ("_x = [i for i in range(2.5)]", "integer"),
            ("_x = [i for i in range(10000)]", "exceeds maximum iteration limit"),
            ("_x = [(i, j) for i in range(100) for j in range(100)]", "exceeds maximum iteration limit"),
        ] {
            let mut sc = Scene::new();
            let err = eval_script(&mut sc, Dialect::Pipe, bad_code).unwrap_err();
            assert!(err.contains(expected), "for `{bad_code}`, got `{err}`");
        }
    }

    #[test]
    fn test_local_underscore_bindings_and_edge_cases() {
        // 1. `_` bindings stay in scope for booleans/queries, excluded from scene.parts & --scene GLB
        let mut s = Scene::new();
        s.strict_manifold = true;
        let obs = eval_script(
            &mut s,
            Dialect::Pipe,
            "_bore = cyl(3, 20)\n_pin = cyl(1.5, 20)\nbracket = box(24, 14, 4, z0=0) | cut(_bore) | cut(_pin, at=[(-8, 0, 0), (8, 0, 0)])\n_after = box(5, 5, 5, at=(50, 0, 0))\nclearance(bracket, _after)",
        )
        .unwrap();
        assert!(obs.ok, "obs={}", obs.text);
        assert_eq!(s.part_names(), vec!["bracket".to_string()]);
        assert_eq!(s.last_part_name(), Some("bracket"));
        assert_eq!(obs.parts.len(), 1);
        assert_eq!(obs.parts["bracket"].genus, 3);
        let scene_glb = s.export_scene_glb_bytes(true).unwrap();
        let jlen = u32::from_le_bytes([scene_glb[12], scene_glb[13], scene_glb[14], scene_glb[15]]) as usize;
        let gltf: serde_json::Value = serde_json::from_slice(&scene_glb[20..20 + jlen]).unwrap();
        let nodes = gltf["nodes"].as_array().unwrap();
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0]["name"].as_str(), Some("bracket"));

        // 2. Trailing bare solid expression after `_` bindings becomes "result"
        let mut s_bare = Scene::new();
        s_bare.strict_manifold = true;
        let obs_bare = eval_script(
            &mut s_bare,
            Dialect::Pipe,
            "_cut = cyl(2, 10)\nbox(12, 12, 4) | cut(_cut)",
        )
        .unwrap();
        assert!(obs_bare.ok);
        assert_eq!(s_bare.part_names(), vec!["result".to_string()]);

        // 3. Script with ONLY `_` bindings keeps scene.parts empty and fails export cleanly
        let mut s_only = Scene::new();
        s_only.strict_manifold = true;
        let obs_only = eval_script(&mut s_only, Dialect::Pipe, "_tmp = box(10, 10, 10)").unwrap();
        assert!(obs_only.ok);
        assert!(s_only.part_names().is_empty());
        assert!(s_only.merged_mesh(None).is_err());
        assert!(s_only.export_scene_glb_bytes(true).is_err());
    }

    #[test]
    fn test_math_trig_helpers_and_modulo_operator() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        let script = r#"
_sx = 10 + 7 % 4 * 2                  # 10 + 3 * 2 = 16 (% matches * / precedence)
_sy = round(tan(pi / 4) * 10)         # 10
_a1 = deg(atan(1.0))                  # 45
_a2 = deg(atan2(1.0, -1.0))           # 135
_sz = clamp(_a2 / _a1 + floor(2.9) + ceil(1.1), 1, 8)  # clamp(3 + 2 + 2, 1, 8) = 7
_m1 = min(9, 4, 12, 3)                # 3
_m2 = max(2, 5, pow(2, 3), 6)         # 8
b = box(_sx, _sy + _m1, _sz + _m2 % 5)  # box(16, 13, 10)
"#;
        let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap();
        assert!(obs.ok);
        let sz = obs.parts["b"].size;
        assert!((sz[0] - 16.0).abs() < 1e-6, "sz={sz:?}");
        assert!((sz[1] - 13.0).abs() < 1e-6, "sz={sz:?}");
        assert!((sz[2] - 10.0).abs() < 1e-6, "sz={sz:?}");

        for (bad_expr, expected) in [
            ("b = box(10 % 0, 2, 2)", "modulo by zero"),
            ("b = box(10 / 0, 2, 2)", "division by zero"),
            ("b = box(clamp(5, 10, 2), 2, 2)", "lo <= hi"),
            ("b = box(pow(-1, 0.5), 2, 2)", "non-finite"),
            ("b = box(min(5), 2, 2)", "at least 2"),
            ("b = box(max([]), 2, 2)", "must not be empty"),
        ] {
            let mut sc = Scene::new();
            let err = eval_script(&mut sc, Dialect::Pipe, bad_expr).unwrap_err();
            assert!(err.contains(expected), "for `{bad_expr}`, got `{err}`");
        }
    }

    #[test]
    fn test_spec_pipe_and_gbnf_grammar_validation() {
        for required in [
            "def ", "for ", "range(", "_tmp", "%", "tan", "atan", "atan2",
            "floor", "ceil", "round", "min", "max", "clamp", "pow", "gear(", "intent(",
            "strand(", "on_hull(", "on_hull_normal(",
            "# comment", "del(\"name\")", "text3d(", "pivot=", "rot_local",
        ] {
            assert!(
                SPEC_PIPE.contains(required),
                "SPEC_PIPE missing '{required}':\n{SPEC_PIPE}"
            );
        }
        assert!(SPEC_PIPE_GBNF.contains("\"intent\""), "GBNF missing intent");
        assert!(SPEC_PIPE_GBNF.contains("\"rot_local\""), "GBNF missing rot_local");
        assert!(SPEC_PIPE_GBNF.contains("\"pivot\""), "GBNF missing pivot");
        let scene_topic = spec_topic("scene").unwrap();
        assert!(scene_topic.contains("del(\"name\")") && scene_topic.contains("socket("));
        assert!(spec_symbol("del").unwrap().contains("quoted string"));
        assert!(spec_symbol("text3d").unwrap().contains("text3d("));
        assert!(spec_symbol("rot_local").unwrap().contains("rot_local("));

        // Validate formal GBNF grammar structure: balanced delimiters, defined rules, zero dangling refs
        let mut defined = std::collections::HashSet::new();
        let mut rhses = Vec::new();
        for (ln_idx, raw_line) in SPEC_PIPE_GBNF.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((lhs, rhs)) = line.split_once("::=") {
                let rule = lhs.trim();
                assert!(!rule.is_empty(), "empty rule on line {}", ln_idx + 1);
                defined.insert(rule.to_string());
                rhses.push((ln_idx + 1, rhs.to_string()));
            } else if let Some(last) = rhses.last_mut() {
                last.1.push(' ');
                last.1.push_str(line);
            } else {
                panic!("GBNF orphan line {}: {line}", ln_idx + 1);
            }
        }
        assert!(defined.contains("root"), "GBNF must define 'root'");
        assert!(defined.contains("def-stmt"), "GBNF must define 'def-stmt'");
        assert!(defined.contains("list-comp"), "GBNF must define 'list-comp'");

        for (ln, rhs) in &rhses {
            // Strip string literals and character classes while verifying balanced delimiters
            let chars: Vec<char> = rhs.chars().collect();
            let mut i = 0usize;
            let mut paren = 0i32;
            let mut stripped = String::new();
            while i < chars.len() {
                match chars[i] {
                    '"' => {
                        i += 1;
                        while i < chars.len() && chars[i] != '"' {
                            if chars[i] == '\\' {
                                i += 1;
                            }
                            i += 1;
                        }
                        assert!(i < chars.len(), "unclosed quote in GBNF near line {ln}");
                        stripped.push(' ');
                    }
                    '[' => {
                        i += 1;
                        while i < chars.len() && chars[i] != ']' {
                            if chars[i] == '\\' {
                                i += 1;
                            }
                            i += 1;
                        }
                        assert!(i < chars.len(), "unclosed '[' in GBNF near line {ln}");
                        stripped.push(' ');
                    }
                    '(' => {
                        paren += 1;
                        stripped.push(' ');
                    }
                    ')' => {
                        paren -= 1;
                        assert!(paren >= 0, "unmatched ')' in GBNF near line {ln}");
                        stripped.push(' ');
                    }
                    '|' | '*' | '+' | '?' => stripped.push(' '),
                    c => stripped.push(c),
                }
                i += 1;
            }
            assert_eq!(paren, 0, "unclosed '(' in GBNF near line {ln}");
            for tok in stripped.split_whitespace() {
                assert!(
                    defined.contains(tok),
                    "GBNF references undefined non-terminal '{tok}' near line {ln}"
                );
            }
        }

        for kw in [
            "\"def\"", "\"for\"", "\"in\"", "\"range\"", "\"%\"", "\"gear\"",
            "\"tan\"", "\"atan\"", "\"atan2\"", "\"floor\"", "\"ceil\"",
            "\"round\"", "\"min\"", "\"max\"", "\"clamp\"", "\"pow\"", "\"backlash\"",
            "\"strand\"", "\"on_hull\"", "\"on_hull_normal\"",
            "\"loft3d\"", "\"vcolor\"", "\"vattr\"", "\"smooth_normals\"", "\"volume_normals\"",
            "\"sharp_corners\"", "\"crease_angle\"", "\"adaptive\"", "\"strict\"",
            "\"preserve_creases\"", "\"preserve_uv\"", "\"project_uv\"", "\"oct_normals\"",
            "\"pack_oct_normals\"", "\"material_slot\"", "\"slot\"", "\"transfer_normals\"",
            "\"uv_rect\"", "\"channel\"", "\"range\"", "\"proxy\"", "\"planar\"",
            "\"cylindrical\"", "\"snorm\"",
            "\"band_attr\"", "\"band_id\"", "\"elliptic\"", "\"pleats\"", "\"falloff\"", "\"mirror_x\"",
        ] {
            assert!(SPEC_PIPE_GBNF.contains(kw), "GBNF missing terminal {kw}");
        }
        #[cfg(feature = "mmcad-model")]
        {
            for kw in [
                "\"station_loft\"", "\"station\"", "\"row\"", "\"ring_of\"", "\"weld\"", "\"hem\"",
                "\"start\"", "\"end\"", "\"both\"", "\"rows\"", "\"stations\"", "\"rings\"",
                "\"open\"", "\"start_ring\"", "\"end_ring\"", "\"folds\"", "\"half_width\"",
                "\"square\"", "\"cx\"", "\"cy\"", "\"turn\"", "\"flare\"", "\"which\"",
            ] {
                assert!(SPEC_PIPE_GBNF.contains(kw), "model GBNF missing terminal {kw}");
            }
            assert!(SPEC_PIPE.contains("station_loft("));
            assert!(spec_topic("model").unwrap().contains("Fritsch-Carlson"));
            assert!(spec_symbol("station_loft").unwrap().contains("folds="));
            assert!(spec_symbol("ring_of").unwrap().contains("start"));
            assert!(spec_symbol("weld").unwrap().contains("mismatch"));
            assert!(spec_symbol("hem").unwrap().contains("flare="));
        }
    }

    #[test]
    fn test_gear_pipe_dsl_meshing_and_invalid_params() {
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        let script = r#"
g1 = gear(12, module=2.0, h=6, pressure_angle=20, bore=4, backlash=0.12, z0=0)
g2 = gear(20, module=2.0, h=6, pressure_angle=20, bore=5, backlash=0.12, z0=0)
  | rot(0, 0, 180 - 180 / 20)
  | move(2.0 * (12 + 20) / 2, 0, 0)
_gap = clearance(g1, g2)
"#;
        let obs = eval_script(&mut scene, Dialect::Pipe, script).unwrap();
        assert!(obs.ok, "obs={}", obs.text);
        assert_eq!(obs.parts["g1"].genus, 1);
        assert_eq!(obs.parts["g2"].genus, 1);
        let rep = scene.clearance("g1", "g2").unwrap();
        assert!(!rep.intersecting && rep.min_distance > 0.08, "rep={rep:?}");

        let bad_scripts = [
            ("g = gear(3)", "teeth"),
            ("g = gear(0)", "teeth"),
            ("g = gear(-8)", "teeth"),
            ("g = gear(12.5)", "teeth"),
            ("g = gear(600)", "teeth"),
            ("g = gear(12, module=0)", "module"),
            ("g = gear(12, module=-1.5)", "module"),
            ("g = gear(12, h=0)", "h > 0"),
            ("g = gear(12, h=-2)", "h > 0"),
            ("g = gear(12, pressure_angle=0)", "pressure_angle"),
            ("g = gear(12, pressure_angle=45)", "pressure_angle"),
            ("g = gear(12, pressure_angle=-20)", "pressure_angle"),
            ("g = gear(12, bore=-1)", "bore"),
            ("g = gear(12, module=1, bore=9.5)", "bore"),
            ("g = gear(12, module=1, bore=9.45)", "bore"),
            ("g = gear(12, backlash=-0.05)", "backlash"),
            ("g = gear(12, module=1, backlash=2.0)", "backlash"),
            ("g = gear(8, module=1, pressure_angle=32, backlash=0.8)", "tip"),
        ];
        for (code, expected_sub) in bad_scripts {
            let mut s = Scene::new();
            s.strict_manifold = true;
            let err = eval_script(&mut s, Dialect::Pipe, code)
                .expect_err(&format!("expected error for `{code}`"));
            assert!(
                err.to_lowercase().contains(&expected_sub.to_lowercase()),
                "for `{code}`, expected `{expected_sub}`, got `{err}`"
            );
        }
    }

    #[test]
    fn test_wave1_lang_material_srgb_dedup_disambiguation_and_underscore_isolation() {
        // Palette def macro reuses material name with different colors; `_tmp` stays excluded
        let mut s = Scene::new();
        s.strict_manifold = true;
        let script = r#"
def coat(part, r, g, b) = part | mat("coat", color=(r, g, b), roughness=0.4)
_tmp = box(1, 1, 1) | coat(0.1, 0.9, 0.1)
part_a = box(2, 2, 2, z0=0) | coat(0.8, 0.2, 0.2)
part_b = box(2, 2, 2, at=(4, 0, 0), z0=0) | coat(0.2, 0.4, 0.9)
"#;
        let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap();
        assert!(obs.ok, "obs={}", obs.text);
        assert_eq!(s.part_names(), vec!["part_a".to_string(), "part_b".to_string()]);
        assert!(!obs.warnings.is_empty(), "expected disambiguation warning");
        assert!(obs.text.contains("WARN:"), "obs={}", obs.text);
        assert!(
            obs.warnings[0].contains("coat") && obs.warnings[0].contains("coat_2"),
            "warnings={:?}",
            obs.warnings
        );

        let glb = s.export_scene_glb_bytes(true).unwrap();
        let jlen = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
        let gltf: serde_json::Value = serde_json::from_slice(&glb[20..20 + jlen]).unwrap();
        let node_names: Vec<&str> = gltf["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n["name"].as_str().unwrap())
            .collect();
        assert_eq!(node_names, vec!["part_a", "part_b"]);
        let mat_names: Vec<&str> = gltf["materials"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["name"].as_str().unwrap())
            .collect();
        assert_eq!(mat_names, vec!["coat", "coat_2"]);
        let bcf0 = gltf["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
            .as_array()
            .unwrap();
        let bcf1 = gltf["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"]
            .as_array()
            .unwrap();
        assert!((bcf0[0].as_f64().unwrap() - mmcad_core::export::srgb_to_linear_f32(0.8) as f64).abs() < 1e-5);
        assert!((bcf1[2].as_f64().unwrap() - mmcad_core::export::srgb_to_linear_f32(0.9) as f64).abs() < 1e-5);
    }

    #[test]
    fn test_issue20_local_pivot_rot_and_standalone_sockets() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        let script = r#"
# world-origin default rot stays 100% backward compatible
world_rot = box(4, 2, 1, at=(10, 5, 2)) | rot(0, 0, 90)
# local bbox-center rotation via pivot="center", unquoted pivot=center, and rot_local()
ctr_q = box(4, 2, 1, at=(10, 5, 2)) | rot(0, 0, 90, pivot="center")
ctr_u = box(4, 2, 1, at=(10, 5, 2)) | rot(0, 0, 90, pivot=center)
loc = box(4, 2, 1, at=(10, 5, 2)) | rot_local(0, 0, 90)
# explicit tuple pivot and authored pivot() honored by rot_local()
exp_piv = box(4, 2, 1, at=(10, 5, 2)) | rot(0, 0, 90, pivot=(8, 5, 2))
auth_piv = box(4, 2, 1, at=(10, 5, 2)) | pivot(8, 5, 2) | rot_local(0, 0, 90)
# standalone sockets with extras, local _ exclusion, and del("name")
socket("mount_top", pos=(0, 0, 10), rot=(0, 0, 90)) | extras(slot="banner", tier=2)
socket("removed_sock", pos=(5, 5, 5))
_hidden = socket("skip_me", pos=(1, 2, 3))
del("removed_sock")
"#;
        let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap();
        assert!(obs.ok, "obs={}", obs.text);

        let w_bb = s.get_part("world_rot").unwrap().aabb();
        assert!((w_bb.center().x - (-5.0)).abs() < 1e-6 && (w_bb.center().y - 10.0).abs() < 1e-6);

        for name in ["ctr_q", "ctr_u", "loc"] {
            let bb = s.get_part(name).unwrap().aabb();
            let c = bb.center();
            let sz = bb.size();
            assert!((c.x - 10.0).abs() < 1e-6 && (c.y - 5.0).abs() < 1e-6 && (c.z - 2.0).abs() < 1e-6, "{name} c={c:?}");
            assert!((sz.x - 2.0).abs() < 1e-6 && (sz.y - 4.0).abs() < 1e-6 && (sz.z - 1.0).abs() < 1e-6, "{name} sz={sz:?}");
        }

        for name in ["exp_piv", "auth_piv"] {
            let bb = s.get_part(name).unwrap().aabb();
            let c = bb.center();
            // (10, 5, 2) rotated +90 deg around Z at (8, 5, 2) -> (8, 7, 2)
            assert!((c.x - 8.0).abs() < 1e-6 && (c.y - 7.0).abs() < 1e-6 && (c.z - 2.0).abs() < 1e-6, "{name} c={c:?}");
        }

        // Verify Scene -> IR -> Scene round-trip preserves standalone socket
        let ir = s.to_ir();
        assert!(ir.validate().is_ok());
        let restored = Scene::from_ir(&ir).unwrap();
        assert_eq!(restored.scene_sockets.len(), 1);
        assert_eq!(restored.scene_sockets[0].0, "mount_top");

        // Verify raw and --quantize GLB export root empty socket node without mesh
        for quant in [false, true] {
            let (glb, _) = s
                .export_scene_glb_with_opts(true, mmcad_core::LengthUnit::Mm, quant)
                .unwrap();
            let jlen = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
            let gltf: serde_json::Value = serde_json::from_slice(&glb[20..20 + jlen]).unwrap();
            let nodes = gltf["nodes"].as_array().unwrap();
            assert!(nodes.iter().all(|n| n["name"] != "skip_me" && n["name"] != "removed_sock"));
            let sock = nodes.iter().find(|n| n["name"] == "mount_top").expect("missing mount_top socket node");
            assert!(sock.get("mesh").is_none(), "socket node must have no mesh: {sock}");
            assert_eq!(sock["extras"]["mmcad_socket"], true);
            assert_eq!(sock["extras"]["slot"], "banner");
            assert_eq!(sock["extras"]["tier"], 2);
            let t = sock["translation"].as_array().unwrap();
            assert!((t[1].as_f64().unwrap() - 0.01).abs() < 1e-6, "Y-up 10mm -> 0.01m, got {t:?}");
            assert!(sock.get("rotation").is_some(), "socket rotation missing: {sock}");
        }

        // Verify socket-only GLB omits empty meshes/accessors/bufferViews/buffers & BIN chunk
        let mut s_only = Scene::new();
        eval_script(&mut s_only, Dialect::Pipe, "socket(\"anchor\", pos=(1, 2, 3)) | extras(role=\"origin\")").unwrap();
        let (glb_only, _) = s_only.export_scene_glb_with_opts(true, mmcad_core::LengthUnit::Mm, false).unwrap();
        let jlen = u32::from_le_bytes([glb_only[12], glb_only[13], glb_only[14], glb_only[15]]) as usize;
        assert_eq!(glb_only.len(), 20 + jlen, "socket-only GLB must omit empty BIN chunk");
        let gltf_only: serde_json::Value = serde_json::from_slice(&glb_only[20..20 + jlen]).unwrap();
        assert!(gltf_only.get("meshes").is_none() && gltf_only.get("buffers").is_none());
        assert_eq!(gltf_only["nodes"][0]["name"], "anchor");
    }

    fn make_raw_glb(gltf: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = serde_json::to_vec(gltf).unwrap();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }
        let mut bin_padded = bin.to_vec();
        while bin_padded.len() % 4 != 0 {
            bin_padded.push(0);
        }
        let total = 12 + 8 + json_bytes.len() + if bin_padded.is_empty() { 0 } else { 8 + bin_padded.len() };
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        if !bin_padded.is_empty() {
            out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
            out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
            out.extend_from_slice(&bin_padded);
        }
        out
    }

    #[test]
    fn test_issue_6_load_preserve_scene_roundtrip() {
        let src = r#"
housing = box(20, 12, 6, at=(10, -4, 3))
  | rot(0, 0, 30, pivot="center")
  | mat("steel", color=(0.55, 0.68, 0.85), metallic=0.88, roughness=0.24)
  | mat_extras(finish="brushed", tier=1)
  | extras(part_no="H-100", tags=["cnc", 2])
  | socket("bolt_a", at=(4, 2, 1), rot=(0, 0, 45))
lid = box(18, 10, 2, at=(10, -4, 7))
  | mat("seal", color=(0.82, 0.22, 0.18), metallic=0.05, roughness=0.65)
  | mat_extras(finish="matte")
  | extras(part_no="L-200")
socket("mount_top", pos=(5, -3, 12), rot=(15, 25, 35)) | extras(tier=2, role="anchor")
"#;
        let mut orig = Scene::new();
        orig.strict_manifold = true;
        let obs_orig = eval_script(&mut orig, Dialect::Pipe, src).unwrap();
        assert!(obs_orig.ok, "orig={}", obs_orig.text);

        for quant in [false, true] {
            let (glb, _) = orig
                .export_scene_glb_with_opts(true, mmcad_core::LengthUnit::Mm, quant)
                .unwrap();

            let mut reloaded = Scene::new();
            reloaded.strict_manifold = true;
            reloaded.insert_asset("multi_part.glb", glb);
            let obs = eval_script(
                &mut reloaded,
                Dialect::Pipe,
                "load(\"multi_part.glb\", preserve_scene=true)",
            )
            .unwrap();
            assert!(obs.ok, "quant={quant} obs={}", obs.text);
            assert_eq!(reloaded.part_names(), vec!["housing", "lid"]);

            let h_orig = orig.get_part("housing").unwrap();
            let h_rel = reloaded.get_part("housing").unwrap();
            let vol_orig = h_orig.signed_volume();
            let vol_rel = h_rel.signed_volume();
            let vol_tol = if quant { 0.2 } else { 1e-2 };
            assert!(
                (vol_orig - vol_rel).abs() < vol_tol,
                "quant={quant} orig={vol_orig} rel={vol_rel}"
            );
            let h_c0 = h_orig.aabb().center();
            let h_c1 = h_rel.aabb().center();
            assert!((h_c0 - h_c1).len() < 1e-3, "quant={quant} orig={h_c0:?} rel={h_c1:?}");

            assert_eq!(h_rel.materials.len(), 1);
            let h_mat = &h_rel.materials[0];
            assert_eq!(h_mat.name, "steel");
            assert!((h_mat.color[0] - 0.55).abs() < 2e-3, "h_mat={h_mat:?}");
            assert!((h_mat.color[1] - 0.68).abs() < 2e-3, "h_mat={h_mat:?}");
            assert!((h_mat.color[2] - 0.85).abs() < 2e-3, "h_mat={h_mat:?}");
            assert!((h_mat.metallic - 0.88).abs() < 1e-3);
            assert!((h_mat.roughness - 0.24).abs() < 1e-3);
            assert_eq!(
                mmcad_core::mesh::extras_get(&h_mat.extras, "finish"),
                Some(&mmcad_core::mesh::ExtraVal::Str("brushed".into()))
            );
            assert_eq!(
                mmcad_core::mesh::extras_get(&h_rel.node_extras, "part_no"),
                Some(&mmcad_core::mesh::ExtraVal::Str("H-100".into()))
            );
            assert_eq!(
                mmcad_core::mesh::extras_get(&h_rel.node_extras, "tags"),
                Some(&mmcad_core::mesh::ExtraVal::Arr(vec![
                    mmcad_core::mesh::ExtraVal::Str("cnc".into()),
                    mmcad_core::mesh::ExtraVal::Num(2.0),
                ]))
            );
            assert_eq!(h_rel.sockets.len(), 1);
            assert_eq!(h_rel.sockets[0].0, "bolt_a");
            let bolt_orig = &h_orig.sockets[0].1;
            let bolt_rel = &h_rel.sockets[0].1;
            assert!(
                (bolt_rel.position - bolt_orig.position).len() < 1e-3,
                "quant={quant} orig={:?} rel={:?}",
                bolt_orig.position,
                bolt_rel.position
            );
            assert!(
                (bolt_rel.rotation_deg - bolt_orig.rotation_deg).len() < 1e-2,
                "quant={quant} orig={:?} rel={:?}",
                bolt_orig.rotation_deg,
                bolt_rel.rotation_deg
            );

            let l_rel = reloaded.get_part("lid").unwrap();
            assert_eq!(l_rel.materials[0].name, "seal");
            assert!((l_rel.materials[0].color[0] - 0.82).abs() < 2e-3);
            assert_eq!(
                mmcad_core::mesh::extras_get(&l_rel.materials[0].extras, "finish"),
                Some(&mmcad_core::mesh::ExtraVal::Str("matte".into()))
            );
            assert_eq!(
                mmcad_core::mesh::extras_get(&l_rel.node_extras, "part_no"),
                Some(&mmcad_core::mesh::ExtraVal::Str("L-200".into()))
            );

            assert_eq!(reloaded.scene_sockets.len(), 1);
            let (ref sname, ref sock) = reloaded.scene_sockets[0];
            assert_eq!(sname, "mount_top");
            assert!((sock.position - mmcad_core::math::Vec3::new(5.0, -3.0, 12.0)).len() < 1e-3);
            assert!(
                (sock.rotation_deg - mmcad_core::math::Vec3::new(15.0, 25.0, 35.0)).len() < 1e-2,
                "quant={quant} got={:?}",
                sock.rotation_deg
            );
            assert_eq!(
                mmcad_core::mesh::extras_get(&sock.extras, "mmcad_socket"),
                None,
                "internal mmcad_socket marker should be stripped on reload"
            );
            assert_eq!(
                mmcad_core::mesh::extras_get(&sock.extras, "tier"),
                Some(&mmcad_core::mesh::ExtraVal::Num(2.0))
            );
            assert_eq!(
                mmcad_core::mesh::extras_get(&sock.extras, "role"),
                Some(&mmcad_core::mesh::ExtraVal::Str("anchor".into()))
            );

            // Re-export --scene GLB and render composited PNG preview
            let (re_glb, _) = reloaded
                .export_scene_glb_with_opts(true, mmcad_core::LengthUnit::Mm, quant)
                .unwrap();
            let jlen = u32::from_le_bytes([re_glb[12], re_glb[13], re_glb[14], re_glb[15]]) as usize;
            let gltf: serde_json::Value = serde_json::from_slice(&re_glb[20..20 + jlen]).unwrap();
            assert_eq!(gltf["materials"].as_array().unwrap().len(), 2);
            assert_eq!(gltf["nodes"].as_array().unwrap().len(), 4); // housing, bolt_a, lid, mount_top
            let png = reloaded
                .render_scene_preview_bytes(128, mmcad_core::RenderView::Iso)
                .unwrap();
            assert!(png.starts_with(b"\x89PNG\r\n\x1a\n") && png.len() > 200);
        }

        // Verify node-name sanitization (_-prefix, punctuation) & duplicate disambiguation
        let (base_glb, _) = orig
            .export_scene_glb_with_opts(true, mmcad_core::LengthUnit::Mm, false)
            .unwrap();
        let jlen = u32::from_le_bytes([base_glb[12], base_glb[13], base_glb[14], base_glb[15]]) as usize;
        let mut gltf: serde_json::Value = serde_json::from_slice(&base_glb[20..20 + jlen]).unwrap();
        let bin = &base_glb[20 + jlen + 8..];
        gltf["nodes"][0]["name"] = serde_json::json!("_hidden_node");
        gltf["nodes"][2]["name"] = serde_json::json!("Housing-Top.001");
        let n_dup = serde_json::json!({"name": "Housing-Top.001", "mesh": 1, "translation": [0.02, 0.0, 0.0]});
        let dup_idx = gltf["nodes"].as_array().unwrap().len();
        gltf["nodes"].as_array_mut().unwrap().push(n_dup);
        gltf["scenes"][0]["nodes"].as_array_mut().unwrap().push(serde_json::json!(dup_idx));
        let mutated_glb = make_raw_glb(&gltf, bin);
        let mut s_mut = Scene::new();
        s_mut.strict_manifold = true;
        s_mut.insert_asset("names.glb", mutated_glb);
        eval_script(&mut s_mut, Dialect::Pipe, "load(\"names.glb\", preserve_scene=true)").unwrap();
        assert_eq!(s_mut.part_names(), vec!["hidden_node", "Housing_Top_001", "Housing_Top_001_2"]);
    }

    #[test]
    fn test_issue_6_load_preserve_scene_strict_joint_overlap() {
        let mut orig = Scene::new();
        orig.strict_manifold = true;
        eval_script(
            &mut orig,
            Dialect::Pipe,
            "part_a = box(10, 10, 10)\npart_b = box(10, 10, 10, at=(9.985, 0, 0))\n",
        )
        .unwrap();
        let (glb, _) = orig
            .export_scene_glb_with_opts(true, mmcad_core::LengthUnit::Mm, false)
            .unwrap();

        // Flat single-solid load under --strict still catches overlapping multi-shell mesh
        let mut s_flat = Scene::new();
        s_flat.strict_manifold = true;
        s_flat.insert_asset("joint.glb", glb.clone());
        let flat_err = eval_script(&mut s_flat, Dialect::Pipe, "x = load(\"joint.glb\")").unwrap_err();
        assert!(flat_err.contains("overlap"), "flat_err={flat_err}");

        // Preserved multi-part scene load passes --strict cleanly and exposes both parts to queries
        let mut s_pres = Scene::new();
        s_pres.strict_manifold = true;
        s_pres.insert_asset("joint.glb", glb);
        let obs = eval_script(
            &mut s_pres,
            Dialect::Pipe,
            "load(\"joint.glb\", preserve_scene=true)\nassert clearance(part_a, part_b) < 0\n",
        )
        .unwrap();
        assert!(obs.ok, "obs={}", obs.text);
        assert_eq!(s_pres.part_names(), vec!["part_a", "part_b"]);
    }

    #[test]
    fn test_issue_6_load_preserve_scene_errors_and_backcompat() {
        let mut orig = Scene::new();
        eval_script(&mut orig, Dialect::Pipe, "a = box(4, 4, 4)\nb = box(4, 4, 4, at=(10, 0, 0))\n").unwrap();
        let (glb, _) = orig
            .export_scene_glb_with_opts(true, mmcad_core::LengthUnit::Mm, false)
            .unwrap();

        // Backward-compatible flat Val::Mesh load (omitted and explicit preserve_scene=false)
        let mut s_ok = Scene::new();
        s_ok.strict_manifold = true;
        s_ok.insert_asset("pair.glb", glb.clone());
        let obs = eval_script(
            &mut s_ok,
            Dialect::Pipe,
            "m1 = load(\"pair.glb\")\nm2 = load(\"pair.glb\", preserve_scene=false) | move(0, 0, 20)\n",
        )
        .unwrap();
        assert!(obs.ok, "obs={}", obs.text);
        assert_eq!(s_ok.part_names(), vec!["m1", "m2"]);

        for (label, bad_script, needle) in [
            ("assign", "x = load(\"pair.glb\", preserve_scene=true)", "top-level scene statement"),
            ("private_assign", "_x = load(\"pair.glb\", preserve_scene=true)", "top-level scene statement"),
            ("pipe", "load(\"pair.glb\", preserve_scene=true) | move(1, 0, 0)", "top-level scene statement"),
            ("multiline_pipe", "load(\"pair.glb\", preserve_scene=true)\n  | move(1, 0, 0)", "top-level scene statement"),
            ("list_expr", "[load(\"pair.glb\", preserve_scene=true)]", "top-level scene statement"),
            ("macro_body", "def bad() = load(\"pair.glb\", preserve_scene=true)\nbad()", "top-level scene statement"),
            ("non_glb", "load(\"part.stl\", preserve_scene=true)", "requires a .glb"),
            ("unknown_kw", "load(\"pair.glb\", preserve_scenes=true)", "did you mean 'preserve_scene'"),
        ] {
            let mut s = Scene::new();
            s.strict_manifold = true;
            s.insert_asset("pair.glb", glb.clone());
            eval_script(&mut s, Dialect::Pipe, "keep = box(2, 2, 2)").unwrap();
            let err = eval_script(&mut s, Dialect::Pipe, bad_script)
                .expect_err(&format!("{label} should fail"));
            assert!(err.contains(needle), "{label}: expected '{needle}' in '{err}'");
            assert_eq!(s.part_names(), vec!["keep"], "{label}: failed eval must roll back scene");
        }
    }
}

---
name: mmcad
description: Create, modify, inspect, render, and export watertight 3D polyhedral models in milliseconds using Mmcad (a ~1.7 MB native / ~0.8 MB WASM pure-Rust headless 3D modeling engine). Use whenever a task involves 3D mesh/CAD generation, mechanical parts, enclosures, brackets, threads, lofts, pipes, booleans, .glb/faceted .step/.3mf/.stl/.obj/.blend export, 4-view .png studio previews, or dimensioned .svg engineering blueprints.
---

# Mmcad — Headless 3D Modeling Skill

Mmcad is a lightweight pure-Rust headless 3D modeling engine (~1.7 MB native / ~0.8 MB WASM) built for AI agents. It evaluates a compact declarative pipe language (`Mmcad-Pipe`) into strict, watertight polyhedral solid geometry in ~5–17 ms with zero GPU required.

## 1. Choose Your Interface

### Option A — MCP Server (preferred for iterative modeling)
Connect `mmcad-mcp` (native binary) or `npx -y -p mmcad mmcad-mcp` (zero-install WASM via npm):
```json
{
  "mcpServers": {
    "mmcad": {
      "command": "npx",
      "args": ["-y", "-p", "mmcad", "mmcad-mcp"]
    }
  }
}
```
Exposed tools (4 tools, 789 `o200k` tokens total):
- `eval` — Run transactional `Mmcad-Pipe` code (`strict: true` auto-rolls back any non-manifold result) and return a ~100-token spatial diff (`WT`, `NM`, `g`, `vol`, `bbox`, `size`, tags).
- `inspect` — Read current scene invariants and bounding boxes without mutating state.
- `tx` — Instant copy-on-write state control: `checkpoint`, `rollback`, `undo`, `reset`.
- `export` — Export to `.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.svg`, `.png` (4-view studio or `--view iso`, with `scene: true` compositing all public parts), or `.blend` (via optional Blender bridge).

### Option B — CLI (single-shot Unix pipes)
Use either the compiled native binary (`mmcad`) or the cross-platform npm CLI (`npx -y mmcad`):
```bash
mmcad spec                                       # Print concise language reference
mmcad spec gear                                  # Single-symbol compact operator lookup
mmcad spec --gbnf                                # Print GBNF grammar for constrained decoding
mmcad eval --strict \
  --out part.glb \
  --render preview.png \
  --draw blueprint.svg <<'EOF'
...Mmcad-Pipe script...
EOF
```

---

## 2. Standard 5-Step Modeling Workflow

1. **Plan coordinates (Z-up, meters).** Primitives are centered at `(0, 0, 0)` unless placed with `at=(x,y,z)` or `z0=Z` (sets bottom Z; if both `at=` and `z0=` are given, `z0=` overrides the Z coordinate after `at=` positions X/Y).
2. **Checkpoint before risky ops (MCP).** Call `tx(action="checkpoint", tag="base")` before complex cuts/bevels so you can roll back in O(1).
3. **Write declarative `Mmcad-Pipe`.** Chain operations with `|`. Intermediate named parts still appear in the spatial diff (`parts=N`), while the **last assigned variable** is exported by default (or pass `part` in MCP `export` to pick a specific part).
4. **Always evaluate with `--strict` / `strict: true`.** Verify the returned spatial diff reports `WT=ok` and `NM=0`, plus exact `bbox` / `size` / `section` / `clearance`.
5. **Visually inspect & export.** Render a 4-view `.png` (`--render preview.png`, or add `--scene` for multi-part assemblies and `--view iso` for single isometric framing) to confirm proportions visually, then export `.glb` (linear PBR `baseColorFactor` converted from sRGB + triplanar UVs), `.step`, `.3mf`, `.stl`, `.obj`, `.blend` (native CLI with Blender installed), or `.svg` blueprint (`--draw blueprint.svg`).

---

## 3. Mmcad-Pipe Language Reference

- **Syntax:** `name = expr | op | op` (multi-line `|` supported; `#` starts a line comment; `_`-prefixed bindings like `_tmp = ...` stay local to evaluation and are excluded from `scene.parts` and `--scene` exports; `del("name")` removes a public part or socket using a required quoted string; if a script contains only `_` bindings and no public part or trailing bare solid expression, `scene.parts` remains empty).
- **Parametric Macros & Comprehensions:**
  - `def name(p1, p2=default) = expr` — lexically scoped reusable macros supporting positional/keyword/default arguments, multi-line `|` pipelines, `part | my_macro(...)` piping, and bounded recursion guards.
  - `[expr for i in range(n | start, stop | start, stop, step)]` — lexically scoped list comprehensions for bolt circles, grids, profiles, and solid arrays (`union([...])`, `| cut([...])`).
- **Math & Trig (radians for trig):** `+ - * / %`, `pi`, `sqrt`, `abs`, `min(a, b, ...)`, `max(a, b, ...)`, `clamp(x, lo, hi)`, `pow(base, exp)`, `floor`, `ceil`, `round`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2(y, x)`, `deg`, `rad`.
- **Common primitive kwargs:** `at=(x,y,z)` or `at=[(x,y,z), ...]` (batch), `z0=Z`, `rot=(rx,ry,rz)`.

### Primitives
| Primitive | Notes |
|---|---|
| `box(sx, sy, sz, at=, z0=)` | Axis-aligned box |
| `cyl(r, h, segs=32, axis=x\|y\|z, at=, z0=)` | Cylinder (`axis=x`, `y`, or `z` unquoted, default `z`; `segs=6` gives hex vertices at `k*60°`) |
| `cone(r0, r1, h)` | Frustum / cone |
| `sphere(r)` | UV sphere |
| `torus(R, r)` | Major radius `R`, tube radius `r` |
| `pipe(ro, ri, h)` | Hollow cylindrical tube |
| `gear(teeth, module=1.0, h=1.0, pressure_angle=20, bore=0, backlash=0.0)` | Watertight involute spur gear (`bore` diameter, pitch-circle `backlash` thinning, centered in Z) |
| `extrude2d([(x,y), ...], z0, z1, holes=, plane="xy"\|"xz"\|"yz", bevel=)` | Extrude 2D polygon with holes, semantic cap tags (`top`/`bottom`, `front`/`back`, `left`/`right`), and balanced triangulation (optional `bevel='diamond'\|'hex'\|'wedge'\|'chisel'`) |
| `fillet2d([(x,y)\|(x,y,r), ...], r=0, closed=true, segs=8)` | Per-corner 2D fillets (closed or open polylines) with proportional edge clamping & duplicate-contour cleanup |
| `bevel_extrude(pts, z0, z1, mode='diamond', angle=36)` | Watertight 3D ridge/hex/wedge/chisel bevel extrusion (`dir=` for cutting edge) |
| `revolve([(r,z), ...], segs=32, elliptic=(1,1), pleats=0, depth=0, phase=0)` | Lathe profile around Z with optional X/Y ellipse scaling & radial pleats (`|depth|<0.85`, auto-closes at `r=0`, warns if `segs<2*pleats`) |
| `loft([(z, [(x,y), ...]), ...], segs=24)` | Multi-section smooth loft (`segs` 8..128; warns if clamped) |
| `loft3d(sections, segs=24, closed=false, subdiv=0, sharp_corners=false, crease_angle=35.0)` | 3D loft from framed 2D sections or 3D loops; `sharp_corners=true` pins turning angles >= `crease_angle` deg, allocates `segs` proportionally across spans, and tags split-normal longitudinal ridges |
| `thread(r0, r1, pitch, turns)` | Watertight helical screw thread |
| `arc_tube(center=(x,y,z), rx=, rz=, start=-90, end=90, r=0.08)` | Curved handle / arc sweep |
| `tube([(x,y,z), ...], r=0.08)` | Polyline pipe sweep |
| `strand(path, width=0.20, thick=, normal=, twist=0.0, segs=8, blunt=false, subdiv=2, band_attr=, band_id=0.0)` | Watertight elliptical ribbon, hair lock, or tapered horn sweep with normalized `TEXCOORD_0` `(u_across, v_along)` in `[0..1]`; optional `band_attr="_HAIR_BAND"` emits `VEC4` `(u_across, v_along, width_ratio, band_id)` |
| `on_hull(az, el, out=0.0, center=(0,0,0.5), radius=(0.42,0.44,0.44), crown_volume=0.0, top_lift=0.0)` | Spherical-to-ellipsoid surface point helper (`Z`-up, `-Y` front at `az=0°`, `+X` right at `az=+90°`, `+Y` back at `az=±180°`, `+Z` crown at `el=+90°`, `el` in `-90..90°`; `crown_volume`/`top_lift` ramp smoothly via cubic smoothstep over `el=20..70°`) |
| `on_hull_normal(az, el, center=(0,0,0.5), radius=(0.42,0.44,0.44), crown_volume=0.0, top_lift=0.0)` | Analytic unit outward normal matching `on_hull` (accounts for `crown_volume` and `top_lift` slopes) |
| `text3d("TEXT", height=0.3, depth=0.08)` | Watertight 3D extruded vector text |
| `load("path.glb\|obj\|stl", yup=, preserve_scene=false)` | Import existing `.glb`, `.obj`, or `.stl` mesh (or uploaded asset key). Top-level statement `load("multi_part.glb", preserve_scene=true)` preserves glTF node boundaries, transforms, sanitized names, PBR materials, node/material extras, and empty socket nodes into `Scene::parts` and `Scene::scene_sockets` |

### Operations & Selectors
- **Booleans:** `add(b, at=)`, `cut(b, at=, tag=)` (tags removed surfaces `"hole"` + custom tag), `intersect(b)` — `at=[...]` runs fast batch CSG.
- **Assertions & Scene Graph:**
  - `assert <expr> [, "label"]` — native parametric checks with operators `== != < <= > >=` (exit code `2` CLI / `isError: true` MCP with witness coords `(x, y, z)`)
  - `clearance(a, b)` (signed gap/flush/penetration), `connected(target="scene")`, `grounded(target="scene", z=0, tol=1e-3)`, `wall_around_hole(part, selector="", at=)`
  - `pivot(x, y, z)`, `socket(name, at=, rot=)` / `marker(...)`, standalone `socket("name", pos=, rot=)` (root empty glTF transform node), `extras(k=v, ...)`, `mat_extras(k=v, ...)` preserved across `inst()` and `--quantize` `.glb` (always physical meters: `1 mm = 0.001 m`, `units(m)` = `1.0x`); `component(...)` nests sub-assemblies accurately; top-level `load("multi_part.glb", preserve_scene=true)` round-trips multi-part assemblies and sockets without flattening (expression/pipe use exits `1`)
- **Features:**
  - `bevel(edges, w, segs=1, angle=)` — semantic selectors: `vertical`, `top_rim`, `bottom_rim`, `outer_rim`, `sharp`, `all` (`angle` in `10..=80` deg).
  - `crease(angle=35, weighted=true)` | `smooth(angle=35)` | `flat()` — dihedral smoothing groups & hard-edge split `NORMAL`s in GLB.
  - `shell(t, open_top=true)` — hollow solid with wall thickness `t`.
  - `subsurf(levels=1, crease=false)` — Catmull-Clark subdivision (`crease=true` preserves sharp rims).
  - `extrude(faces, d)` | `inset(faces, amt, depth=0)` — face selectors: `top`, `bottom`, `sides`, `all`.
  - `mirror(x|y|z)` | `pattern_linear(n, step=(dx,dy,dz))` / `array(n, step=)` | `pattern_radial(n, r=, axis=z)` / `radial(n, r=, axis=z)` | `decimate(ratio=0.5, faces=None, strict=true, preserve_creases=true, preserve_uv=true)` (strict-safe QEM LOD with spatial 1-ring self-intersection rejection, seam/UV/COLOR_0 penalties, attribute interpolation, and step-back recovery)
- **Transforms & Relational Placement:**
  - `move(x, y, z)` | `rot(rx, ry, rz, pivot=)` (degrees; default world origin `(0,0,0)`, or `pivot="center"|(px,py,pz)`) | `rot_local(rx, ry, rz)` (authored pivot or bbox center) | `scale(sx, sy, sz)`
  - `on(base)` (rests cleanly on top of `base`) | `align(x|y|z, min|center|max, val)` | `align_z0(z)`
- **Materials & Engineering Annotations:**
  - `mat("name", color=(r,g,b)|(r,g,b,a), alpha=, metallic=0.1, roughness=0.5, faces=)` | `color(r,g,b)` (sRGB `[0..1]` -> IEC 61966-2-1 linear glTF `baseColorFactor`; `alpha < 1` emits `alphaMode: BLEND`)
  - `material_slot("slot_name", faces=None)` (alias `slot`) — splits exported glTF `primitives[]`/`materials[]` deterministically (`BTreeMap` order) without clobbering PBR values
  - `project_uv(mode="planar"|"cylindrical"|"box", axis="z", bounds=None, uv_rect=(0,0,1,1), channel=0, faces=None)` — deterministic analytical projection into `TEXCOORD_0` or `TEXCOORD_1` (Z-up planar: `z/+z -> (x,y)`, `-z -> (max.x-x,y)`, `y/-y -> (x,z)`, `+y -> (max.x-x,z)`, `x/+x -> (y,z)`, `-x -> (max.y-y,z)`; cylindrical unwraps seam faces without wrap streaks)
  - `oct_normals(src="_OUTLINE_NORMAL", range="01"|"snorm")` (alias `pack_oct_normals`) — packs glTF Y-up `(nx, nz, -ny)` octahedral normals into `TEXCOORD_1` (falls back to welded smooth normals if `_OUTLINE_NORMAL` is absent; prefer `range="01"` for `--quantize`). GLSL/WGSL decode: `e = (range=="01") ? uv*2.0-1.0 : uv; n = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y)); t = max(-n.z, 0.0); n.x += (n.x >= 0.0) ? -t : t; n.y += (n.y >= 0.0) ? -t : t; return normalize(n);`
  - `transfer_normals(proxy, blend=1.0, attr=None, faces=None)` — BVH nearest-triangle barycentric normal transfer (`attr=None` writes shading `NORMAL`; `attr="_NAME"` writes `Normal3` custom attr)
  - `vcolor(r, g, b, a=1.0, faces=)` — exact linear `COLOR_0` RGBA without sRGB gamma conversion (shader control masks; `VEC4 FLOAT` raw, normalized `UNSIGNED_SHORT` with `--quantize`)
  - `vattr("_NAME", val, kind=vec3|vec4|normal, faces=)` — custom glTF 2.0 vertex attribute (leading `_`, uppercase ASCII/digits/`_`)
  - `smooth_normals(attr="_OUTLINE_NORMAL")` | `volume_normals(center=(0,0,0), radius=(1,1,1), attr="_VOLUME_NORMAL")` — welded smooth normals ignoring `crease` splits & analytic ellipsoid proxy normals (transformed/renormalized across `rot`/`scale`/`mirror`)
  - `deform("pull"|"push"|"inflate"|"pinch"|"flatten", at=, r=0.2, dir=, strength=0.05, falloff="smooth"|"linear"|"sharp", mirror_x=false)` — symmetric local falloff sculpting (`smooth=(1-t^2)^2`, `linear=1-t`, `sharp=(1-t)^2`)
  - `deform("lattice", nx=2, ny=2, nz=2, points=|deltas=|corners=, subdivs=, adaptive=false)` — multi-cell Bernstein Bézier FFD (`2..=8` per axis, index order `iz*(ny*nx)+iy*nx+ix`; explicit `subdivs=0` keeps exact 1.0x triangle count; `adaptive=true` avoids inflating already-dense meshes while subdividing coarse boxes)
  - `intent("press-fit"|"snap-fit"|"thread", with=part)` — declare intended assembly interference so `check`/`lint`/`--print-check` suppresses expected pairwise overlap while catching unintended collisions
  - `--quantize` (`eval` CLI / `exportMesh`) — opt-in `KHR_mesh_quantization` `.glb` output (`u16` positions, `i8` normals, `u16` UVs); `Native == WASM` deterministic math produces bit-identical `.glb` bytes across native and WASM
  - `section(part, z)` — returns 2D cross-section loop count & area at plane `Z`.
  - `clearance(a, b)` — returns exact minimum 3D distance between parts `a` and `b`.

---

## 4. Verified Recipes

### Brushed-Steel 5-Hole Mounting Flange
```mmcad
flange = box(4, 2, 0.4)
  | mat("brushed_steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | cut(cyl(0.5, 1.0))
  | cut(cyl(0.25, 1.0), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
section(flange, 0.0)
```

### Beveled Hollow Enclosure
```mmcad
enclosure = box(3.0, 2.0, 1.0, z0=0)
  | bevel(vertical, 0.2, segs=3)
  | shell(0.15, open_top=true)
  | mat("anodized_teal", color=(0.18, 0.56, 0.60), metallic=0.7, roughness=0.35)
```

### Helical Threaded Hex Bolt
```mmcad
head = cyl(0.7, 0.4, segs=6, z0=0)
shank = thread(0.32, 0.42, 0.16, 6) | align_z0(0.38)
bolt = head | add(shank)
  | mat("titanium", color=(0.74, 0.78, 0.84), metallic=0.92, roughness=0.22)
```

### Ceramic Mug (Shell + Arc Handle)
```mmcad
body = cyl(0.5, 1.0, segs=32, z0=0) | shell(0.08, open_top=true)
handle = arc_tube(center=(0.48, 0, 0.5), rx=0.26, rz=0.28, start=-85, end=85, r=0.065)
mug = body | add(handle)
  | mat("terracotta", color=(0.72, 0.36, 0.24), metallic=0.0, roughness=0.72)
```

### Parametric Involute Spur Gear with Bolt-Circle Lightening Holes
```mmcad
def bolt_circle(n, r, z=0) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), z) for i in range(n)]
_pin = cyl(2.0, 12.0)
drive_gear = gear(24, module=2.0, h=6.0, pressure_angle=20, bore=8.0, backlash=0.08, z0=0)
  | cut(_pin, at=bolt_circle(6, 13.0, z=3.0))
```

### Stratified Rock & Canopy Prop (Seeded Organic Nature)
```mmcad
units(m)
_rock = hull(count=20, r=(0.9, 0.7, 0.6), flat_bottom=true, seed=42)
  | subdivide(0.28)
  | displace(strata(freq=3.5, warp=0.4, seed=42), amp=0.05, fade=(0.08, 0.35), pin_bottom=true)
  | align_z0(0)
  | shade("strata", color=(0.30, 0.29, 0.27), accent=(0.55, 0.52, 0.47), moss=(0.28, 0.44, 0.20), moss_nz=0.58, seed=42)
_tree = branches(length=1.4, d=0.18, levels=2, children=3, attach=(0.45, 0.92), angle=42, min_d=0.05, wander=0.14, facets=6, segs=6, seed=42)
  | shade("bark", color=(0.24, 0.16, 0.11), accent=(0.43, 0.30, 0.21), seed=42)
  | move(0, 0, 0.75)
_pad = tufts(shape="pad", lobes=4, w=0.65, h=0.22, detail=1, seed=42)
  | shade("canopy", color=(0.12, 0.29, 0.14), accent=(0.30, 0.50, 0.24), seed=42)
_canopy = place(_pad, tips(_tree), offset=-0.04, upright=0.85, seed=42)
crag = merge([_rock, _tree, _canopy]) | align_z0(0) | intent("organic_socket_assembly") | bake(128)
```

### Multi-PBR Beveled Hard-Surface Prop (`bevel_extrude` + Split Normals + 512 PNG Atlas)
```mmcad
units(m)
_blade = bevel_extrude([(-0.08, 0.0), (0.08, 0.0), (0.0, 0.45)], z0=-0.03, z1=0.03, mode="diamond", angle=36)
  | rot(90, 0, 0) | move(0, 0, 1.35)
  | crease(32)
  | shade("steel", name="forged_steel", metallic=0.85, roughness=0.22, edge_accent=0.75)
_collar = cyl(0.09, 0.14, segs=16, z0=0.92)
  | bevel(top_rim, 0.02, angle=38)
  | crease(32)
  | shade("bronze", name="cast_bronze", metallic=0.84, roughness=0.24)
_shaft = cyl(0.055, 0.90, segs=16, z0=0.0)
  | crease(45)
  | shade("wood", name="hardwood", metallic=0.0, roughness=0.72)
spear = merge([_shaft, _collar, _blade]) | align_z0(0) | bake(128)
```

### Stylized Horned Head (`on_hull` + `strand` + `mirror`)
```mmcad
units(m)
def _hpt(az, el, out=0.0) = on_hull(az, el, out=out, center=(0, 0, 0.5), radius=(0.42, 0.44, 0.44), crown_volume=0.04, top_lift=0.06)
def _hnr(az, el) = on_hull_normal(az, el, center=(0, 0, 0.5), radius=(0.42, 0.44, 0.44), crown_volume=0.04, top_lift=0.06)
_head = sphere(1.0, segs=24) | scale(0.42, 0.44, 0.44) | move(0, 0, 0.5)
_bang = strand([_hpt(0, 72, -0.04), _hpt(4, 48, 0.05), _hpt(8, 22, 0.08), _hpt(10, 4, 0.05)], width=[0.18, 0.24, 0.16, 0.0], thick=[0.08, 0.11, 0.07, 0.0], normal=[_hnr(0, 72), _hnr(4, 48), _hnr(8, 22), _hnr(10, 4)], segs=8, subdiv=2)
_horn = strand([_hpt(42, 42, -0.05), _hpt(56, 56, 0.16), _hpt(62, 72, 0.34), _hpt(52, 82, 0.46)], width=[0.16, 0.12, 0.07, 0.0], thick=[0.16, 0.12, 0.07, 0.0], segs=8, subdiv=2) | mirror(x)
bust = union([_head, _bang, _horn]) | smooth(38) | align_z0(0)
```

### Sculpted Organic Bust & Pleated Cloak (Priorities 1–3)
```mmcad
units(m)
_sculpt = sphere(0.20, segs=20, at=(0, 0, 0.90))
  | deform("inflate", at=(0.08, -0.17, 0.92), r=0.09, strength=0.025, falloff="smooth", mirror_x=true)
  | vcolor(0.85, 0.65, 0.52, 1.0)
  | smooth_normals("_OUTLINE_NORMAL")
  | volume_normals(center=(0, 0, 0.90), radius=(0.20, 0.20, 0.20), attr="_VOLUME_NORMAL")
_lock = strand([(0.0, -0.16, 1.08), (0.04, -0.21, 0.94), (0.05, -0.20, 0.80)], width=[0.06, 0.07, 0.0], thick=[0.03, 0.035, 0.0], segs=8, subdiv=2, band_attr="_HAIR_BAND", band_id=1.0)
_cloak = revolve([(0.0, 0.0), (0.36, 0.0), (0.28, 0.35), (0.18, 0.68), (0.0, 0.68)], segs=48, elliptic=(1.15, 0.90), pleats=12, depth=0.14)
_collar = loft3d([(frame((0, 0, 0.66), (0, 0, 1)), [(0.20, 0), (0, 0.17), (-0.20, 0), (0, -0.17)]), (frame((0, 0, 0.74), (0, 0, 1)), [(0.14, 0), (0, 0.13), (-0.14, 0), (0, -0.13)])], segs=16)
bust_cloak = merge([_sculpt, _lock, _cloak, _collar]) | align_z0(0)
```

### Tier 1 Polish (Sharp Loft, Adaptive Lattice, Strict Decimate, UV/Oct Normals & Normal Transfer)
```mmcad
units(m)
_blade = loft3d([[(0.0, 0.06, 0.0), (0.02, 0.0, 0.0), (0.0, -0.06, 0.0), (-0.02, 0.0, 0.0)], [(0.0, 0.04, 0.45), (0.015, 0.0, 0.45), (0.0, -0.04, 0.45), (-0.015, 0.0, 0.45)]], segs=16, sharp_corners=true, crease_angle=35.0)
  | mat("steel", color=(0.72, 0.76, 0.82), metallic=0.9, roughness=0.22)
  | slot("blade_edge")
  | project_uv(mode="planar", axis="x", uv_rect=(0.0, 0.0, 0.5, 1.0))
  | oct_normals(range="01")
_proxy = sphere(0.18, segs=16, at=(0, 0, 0.22))
_shell = box(0.28, 0.28, 0.28, at=(0.45, 0, 0.22))
  | bevel(all, 0.02, segs=1)
  | deform("lattice", nx=2, ny=2, nz=2, deltas=[(0,0,0),(0,0,0),(0,0,0),(0,0,0),(0,0,0.02),(0,0,0.02),(0,0,0.02),(0,0,0.02)], adaptive=true)
  | decimate(ratio=0.50, strict=true)
  | transfer_normals(_proxy, blend=0.8)
  | project_uv(mode="box")
  | oct_normals(range="01")
  | slot("shell_body")
tier1_demo = merge([_blade, _shell]) | align_z0(0)
```

---

## 5. Opt-In `mmcad-model` Station Lofts, Shared Rings, Hems & Fold Strokes

Excluded from default core builds (`+0` bytes, `+0` MCP tools). Enable with `--features mmcad-model` on `mmcad-cli`, `mmcad-lang`, `mmcad-wasm`, or `mmcad-mcp` (query `mmcad spec --topic model` and `mmcad spec --gbnf` when enabled; full grammar lives in `grammar/mmcad_pipe_model.gbnf`):

- `station_loft(rows, axis=z|path=, segs=32, rings=, open=none|start|end|both, start_ring=, end_ring=, folds=)` — signed-power superellipse loft with `(s, half_width, front, back, square=2)` or `station(s, half_width, front, back, square=2, cx=0, cy=0, twist=0)`, Fritsch-Carlson monotone cubic interpolation (exact knots, zero overshoot), Wang et al. (2008) double-reflection RMF along `path=`, all-quad sides, UVs, and tags `side`, `ring_start`, `ring_end`.
- `ring_of(part, "start"|"end")` — ordered boundary loop vertices for exact `start_ring=` / `end_ring=` sharing.
- `weld([a, b, ...], tol=1e-5)` (or `a | weld(b)`) — merges coincident opposite-winding open rings into one watertight manifold solid; errors clearly on count, winding, or position mismatch.
- `hem(end="end"|"start"|"both", thickness=, turn=, flare=0)` — folds an open end inward with mitered wall thickness (within 1%) and optional smooth flare into a `--strict` watertight cuff.
- `folds=[([(s, angle_deg), ...], width, height), ...]` — snaps grid vertices onto each `(s, angle)` polyline and raises or indents a tapered ridge without extra global subdivision.

```sh
cargo run --release -p mmcad-cli --features mmcad-model -- eval --strict --out body.glb <<'EOF'
torso = station_loft([(84,15,9,10.5,2.2),(102,13,9,8.5,2.3),(126,16.5,11.5,10.5,2.5),(142,12,6.5,8.5),(146,6.2,5.6,6.6)], open="end")
neck  = station_loft([(146,6.2,5.6,6.6),(152,5.6,5.4,6)], start_ring=ring_of(torso,"end"))
body  = weld([torso, neck])
EOF
```

---

## 6. Troubleshooting & Best Practices

- **Through-cuts:** Always make cutting cylinders/boxes taller than the target solid (e.g., cut a `0.4`-thick plate with a `1.0`-tall cylinder) to avoid grazing coplanar ambiguity.
- **Overlapping joins:** When joining two solids with `add()` (like a bolt head + thread or mug body + handle), overlap them slightly (`0.02` units) rather than kissing at an exact zero-thickness plane.
- **Bevel order:** Apply `bevel(vertical, w)` *before* `shell(t)` when hollowing an enclosure so inner and outer walls stay clean and uniform.
- **Batch multi-hole cuts:** Pass a coordinate list `cut(cyl(r, h), at=[(x1,y1,0), ...])` instead of chaining separate `cut()` calls — it is faster and produces cleaner topology.
- **Strict verification:** Never deliver a mesh that fails `--strict` (`WT=ok NM=0`). If a boolean fails, adjust cutter clearance/overlap or roll back with `tx(action="undo")`.

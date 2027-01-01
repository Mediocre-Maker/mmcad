# mmcad

> **Language:** **English** · [한국어 (Korean)](README.ko.md)

**Mediocre Maker's ~2.1 MB native / ~0.8 MB WASM pure-Rust headless 3D polyhedral modeling engine for AI agents, parametric CAD workflows, and 3D-printable asset generation — CLI, WASM, and MCP server.**

<p align="center">
  <img src="assets/readme_hero.png" alt="mmcad — Pure-Rust Headless 3D Polyhedral Modeling Engine for AI Agents" width="100%" />
</p>

`Mediocre-Maker/mmcad` replaces headless Blender's 3D mesh modeling, boolean, and studio-preview workflow for AI agents and automated CAD pipelines with a single pure-Rust binary—trading a 953 MB desktop stack and brittle `bpy` scripting for a compact declarative pipe language (`Mmcad-Pipe`), semantic edge/face selectors, strict-by-default manifold CSG booleans, transactional snapshots, and a built-in zero-GPU studio renderer.

> **Pure `mmcad` Branding:** All workspace crates (`crates/mmcad-*`), binaries (`mmcad`, `mmcad-mcp`, `mmcad-server`), WASM exports (`mmcad_*`, `wasm/mmcad.wasm`), GBNF grammar (`grammar/mmcad_pipe.gbnf`), and DSL (`Mmcad-Pipe`) use `mmcad` naming consistently.

### Core Pillars

1. **True Permissive Open Source:** Strictly **MIT clean-room** codebase derived from Mmcad `v0.4.1` (`53bfeb4e4d`), using permissive dependencies only (**14 external crates** in `Cargo.lock`, zero GPL or source-available taint).
2. **Extreme Lightweightness:** Pure Rust, **~2.1 MB** native binary / **~0.8 MB** WASM bundle, **sub-millisecond** evaluation and 3D-printing DFM checks, and a compact MCP tool schema (**~2.26 KB** JSON across 4 tools).

| Metric | Stock Headless Blender 5.3 (`bpy`) | **mmcad (`Mmcad-Pipe` v0.4.1 baseline)** | Improvement |
|---|---:|---:|---:|
| **Cold-Start Eval + GLB Export** | 1,306.8 ms | **16.9 ms** (`5.4 ms` batch flange) | **~77×–89× faster** |
| **Completion Tokens (12-model avg)** | 294,661 total | **84,551 total** | **3.49× fewer** (up to **15.5×**) |
| **Pass Rate (12 models / 10 labs)** | 79.1% (`bpy`) | **95.5% – 100%** | **+16.4 pp** |
| **Binary / Install Footprint** | 953 MB | **~2.1 MB** native (**~0.8 MB** WASM) | **~450× smaller** |
| **Peak Memory RSS** | 223 MB | **~6–14 MB** (`6.1 MB` macOS / `13.5 MB` Linux) | **~16×–36× less RAM** |
| **MCP Tool Schema Budget** | — | **~2.26 KB JSON** (4 tools) | Compact `< 2.5 KB` |

---

## Mediocre Maker Ecosystem

`mmcad` serves as the parametric 3D geometry kernel and mesh/CAD verification engine across Mediocre Maker's open-source projects:

- **[`Mediocre-Maker/mmgadget`](https://github.com/Mediocre-Maker/mmgadget)** — Physical gadgets, parametric CAD, tolerance/assembly verification, and 3D printing workflows exported as `.3mf`, `.stl`, and `.step`.
- **[`Mediocre-Maker/mmsim`](https://github.com/Mediocre-Maker/mmsim)** — Physics/system simulation and digital twin verification consuming `.glb` 3D assets generated from CAD models.
- **[mediocremaker.org](https://mediocremaker.org) & Mediocre Maker YouTube** — Interactive browser demos, design/simulation walkthroughs, and real-world fabrication content.

---

## Features & Honest Kernel Specification

- **Double-Precision Watertight Polyhedral Mesh Kernel:** Built on a pure-Rust double-precision polyhedral mesh kernel (watertight manifold polygons/triangles) with BVH-localized booleans, automatic batch chunking & fallback for multi-hole patterns, Link-Condition coplanar mesh simplification, ring-preserving bevels, shell/solidify, crease-aware Catmull-Clark subsurf, `pipe`, `loft` (`segs` 8..128), helical `thread`, `sweep`, `text3d`, and `pattern_linear`/`pattern_radial`.
- **Honest CAD / STEP Specification:** Pure-Rust `.glb` (glTF 2.0 Y-up, PBR + LSCM/triplanar UVs, plus opt-in `--quantize` `KHR_mesh_quantization` compression and `KHR_meshopt_compression` import guard), `.3mf`, `.stl`, `.obj`, `.svg`, `.png`, and `.blend` (via optional Blender bridge) exporters, plus `.glb`/`.obj`/`.stl` importers (`load("item.glb")`) and QEM mesh decimation (`| decimate(0.5)`). The `.step` exporter writes **faceted ISO 10303-21 planar-face solids** (watertight planar-face B-rep representation of the polyhedral mesh, **not** analytic cylinders or NURBS B-rep).
- **Cross-Platform `Native == WASM` Math Determinism:** Pure-Rust IEEE-754 transcendental & `hypot` math (no host `libm`, no FMA) with `-0.0` float canonicalization ensures bit-exact `.glb` determinism between native executables and `wasm32`.
- **Unit-Accurate CAD/Print Export & 3D-Printing/Structural DFM Gate:** Tracks explicit modeling length units (`mm` default, plus `cm`, `m`, `in`) across `.3mf`, `.step`, and `.glb` exports, and runs a lazy pure-Rust pre-slicer & structural printability gate (`check`, `lint`, `--print-check`) across native CLI, WASM CLI, Node ESM, and MCP (`0 ms` overhead on normal `eval`).
- **Declarative `Mmcad-Pipe` Language:** Chain primitives and ops cleanly (`box | bevel | shell | cut`) with semantic selectors (`vertical`, `top_rim`, `bottom_rim`, `outer_rim`, `top`, `sides`), lexically scoped `def name(p1, p2=default) = expr` parametric macros, `[expr for i in range(...)]` list comprehensions, `_`-prefixed local bindings (`_tmp = ...` excluded from `scene.parts` and `--scene` exports), math/trig helpers (`%`, `tan`, `atan`, `atan2`, `floor`, `ceil`, `round`, `min`, `max`, `clamp`, `pow`), and a watertight involute spur `gear(teeth, module=1.0, h=1.0, pressure_angle=20, bore=0, backlash=0.0)` primitive.
- **Spatial Constraints & Queries:** Relational placement (`| on(base)`, `| align(axis, min|center|max, val)`), exact 3D `clearance(a, b)`, 2D `section(part, z)` loop/area queries, and Euler genus (`g`) diagnostics.
- **Zero-GPU Rendering & Blueprints:** Built-in 4-view (`Front / Right / Top / Iso`) and single-view (`--view iso|front|right|top|back|left|bottom`) studio PNG renderer with SSAO-lite + depth silhouettes + pure-Rust Deflate compression (`~20–75 KB` PNG in ~4 ms), multi-part `--scene --render` assembly compositing, and dimensioned 1200×900 vector SVG technical blueprints (`mmcad draw`).
- **sRGB-to-Linear PBR & Material Deduplication:** `mat(name, color=(r,g,b), ...)` and `color(r,g,b)` author sRGB `[0..1]` colors matching PNG previews while converting to IEC 61966-2-1 linear `baseColorFactor` in glTF `.glb` export; `--scene` exports deduplicate identical materials and deterministically disambiguate conflicting material names with a warning.
- **Optional Headless Server (`mmcad-server`):** Separate opt-in HTTP/1.1 worker crate (`cargo build --release -p mmcad-server`, compact static binary, `< 5 MB` scratch `Dockerfile`) with zero impact on the core `mmcad` CLI, `mmcad-mcp`, or local Node/WASM bundle.

---

## Length Units & 3D-Printing DFM Gate

### Length Units (`mm` / `cm` / `m` / `in`, default `mm`)

`mmcad` tracks an explicit scene length unit (defaulting to millimeters) so exported CAD and slicer files preserve exact physical scale with zero 1000× import surprises:

- **`Mmcad-Pipe` / `Mmcad-DSL`:** Set the scene unit with `units(mm)` or `unit("cm")` in `Mmcad-Pipe` (accepts bare tokens `mm`, `cm`, `m`, `in` or quoted names/aliases such as `"millimeter"` or `"inch"`), or `unit mm|cm|m|in` in compact `Mmcad-DSL`.
- **Native & WASM CLI (`mmcad` / `node bin/mmcad.mjs`):** Pass `--unit mm|cm|m|in` (or `-u`) to override the script/default scene unit.
- **MCP (`mmcad-mcp` / `node bin/mmcad-mcp.mjs`):** Preserves `units(...)` set in `eval`; both `export(path, unit=...)` and `inspect(print_check=true, unit=...)` accept an optional per-call `unit` override.
- **WASM / Node ESM (`lib/index.mjs` / `mmcad-wasm`):** Call `session.setUnit("mm" | "cm" | "m" | "in")` (`mmcad_session_set_unit`) or pass `{ unit }` to `evalPipe`, `exportMesh`, and `printCheck`.

Physical-scale guarantees by format:
- **`.3mf`:** Writes explicit `<model unit="millimeter|centimeter|meter|inch">` matching vertex coordinates.
- **`.step` / `.stp`:** Writes ISO 10303-21 `SI_UNIT(.MILLI.,.METRE.)` (`mm`), `SI_UNIT(.CENTI.,.METRE.)` (`cm`), `SI_UNIT($,.METRE.)` (`m`), or `CONVERSION_BASED_UNIT('INCH', ...)` (`in`, `25.4 mm`) on faceted planar-face solids.
- **`.glb` (glTF 2.0 Y-up):** Scales coordinates into metric meters per the glTF 2.0 specification (`×0.001` for `mm`, `×0.01` for `cm`, `×1.0` for `m`, `×0.0254` for `in`) for both single-part and multi-node `--scene` exports. Pass `--quantize` to emit spec-aligned `KHR_mesh_quantization` vertex buffers (`u16` positions, normalized `i8` normals, normalized `u16` UVs) for 40–60% smaller geometry payloads; importing `.glb` files requiring `KHR_meshopt_compression` fails fast with a clear diagnostic.

### Pure-Rust 3D-Printing & Structural DFM Gate

The built-in pre-slicer & structural DFM gate executes lazily (`0 ms` on normal `eval`) purely in Rust and checks: (1) watertight/manifold health (`WT`, `NM=0`, `B=0`, outward winding, finite vertices, positive volume), (2) physical bounding box in mm plus optional build-volume fit, (3) BVH-accelerated inward-normal minimum wall thickness, (4) overhang angle risk against vertical (excluding bed-contact faces `z ≈ z_min`) plus 1-ring equal-Z plateau floating-island detection above the build plate, (5) axial Green's-theorem cross-section slicing for abrupt weak-section necks and concave stress risers, and (6) multi-shell / pairwise interference checks honoring declared `intent("press-fit" | "snap-fit" | "thread", with=...)` annotations.

- **CLI flags (`mmcad eval`, `mmcad check`, `mmcad lint`, & `node bin/mmcad.mjs`):**
  - `--print-check`: run the DFM gate (enabled by default in `check` / `lint`; exits `2` on DFM or `--strict` failure; `1` on usage, I/O, or parse/runtime error; `0` on pass)
  - `--quantize`: opt-in `KHR_mesh_quantization` `.glb` export on `eval` (`40–60%` smaller geometry buffers)
  - `--min-wall MM`: minimum wall thickness threshold in mm (default `0.8`)
  - `--max-overhang DEG`: overhang angle warning threshold from vertical in degrees, `0 < deg < 90` (default `45`)
  - `--bed WxDxH`: optional printer build volume in mm (e.g., `256x256x256`)
  - `--json`: output combined JSON (`ok = obs.ok && print_check.pass`) with the structured `print_check` report
- **MCP & WASM parity:**
  - **MCP (`mmcad-mcp` / `node bin/mmcad-mcp.mjs`):** Call `inspect` with `{ "print_check": true }` plus optional `part`, `unit`, `min_wall`, `max_overhang`, and `bed` (`"WxDxH"` string or `[W, D, H]` mm array); use `inspect(topic="print")` for the on-demand spec.
  - **WASM / Node ESM (`lib/index.mjs` / `mmcad-wasm`):** Call `session.printCheck({ part, minWall, maxOverhang, bed })` (`mmcad_session_print_check`) or the one-shot `printCheck(code, { unit, minWall, maxOverhang, bed, strict })`.

Example CLI run:

```bash
./target/release/mmcad eval --strict --unit mm --print-check --min-wall 0.8 --max-overhang 45 --bed 256x256x256 <<'EOF'
units(mm)
enclosure = box(40, 30, 15, z0=0) | shell(2.0, open_top=true)
EOF
```

Verified output:

```text
OK [0.14ms] parts=1 unit=mm
- enclosure: V=16 F=28 WT=ok NM=0 B=0 g=0 vol=5832.000 bbox=[-20.00,-15.00,0.00]..[20.00,15.00,15.00] size=[40.00,30.00,15.00]
  tags: back(4) bool:cavity(10) bottom(4) front(4) left(4) right(4) top(8)
diff: +enclosure (vol=5832.000)
DFM [PASS | 0.06ms] unit=mm size=[40.00, 30.00, 15.00]mm vol=5832.00mm^3
  manifold: WT=true NM=0 B=0 CW=true finite=true pos_vol=true
  bed: FIT (40.00x30.00x15.00mm vs limit 256.00x256.00x256.00mm)
  wall: min=2.000mm (threshold 0.800mm, 0 thin/364 samples) -> OK
  overhang: max=0.0deg (threshold 45.0deg) area=0.00mm^2 (0.0%, 0 faces) -> OK
  shells: total=1 solid=1 overlapping=false floating=0 (max_gap=0.00mm)
```

---

## Quickstart

### Option 1 — Build & Test Native Rust Binaries (~2.1 MB)

```bash
git clone https://github.com/Mediocre-Maker/mmcad.git
cd mmcad

# Run the Rust test suite
cargo test

# Build release native CLI (`mmcad`) and MCP server (`mmcad-mcp`)
cargo build --release

# Evaluate a script, check watertightness, and export GLB + 4-view PNG + SVG blueprint
./target/release/mmcad eval --strict --out flange.glb --render flange.png --draw flange.svg <<'EOF'
flange = box(4, 2, 0.4)
  | mat("brushed_steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | cut(cyl(0.5, 1))
  | cut(cyl(0.25, 1), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
section(flange, 0.0)
EOF
```

### Option 2 — Local Node.js / WASM Engine & Smoke Tests

`mmcad` includes a prebuilt zero-dependency WebAssembly core (`wasm/mmcad.wasm`), Node.js ESM wrapper (`lib/index.mjs`), CLI (`bin/mmcad.mjs`), and stdio MCP server (`bin/mmcad-mcp.mjs`):

```bash
# Run the 4-part Node/WASM/CLI/MCP smoke test suite
npm test

# Run the local WASM CLI directly
node bin/mmcad.mjs eval --strict --out part.glb script.mmcad

# Run the local WASM stdio MCP server
node bin/mmcad-mcp.mjs

# Rebuild wasm/mmcad.wasm from Rust source (requires wasm32-unknown-unknown target)
npm run build:wasm
```

```js
import { evalPipe, exportMesh, printCheck, renderPng } from "./lib/index.mjs";

const obs = await evalPipe(`enclosure = box(40, 30, 15, z0=0) | shell(2.0, open_top=true)`, { strict: true, unit: "mm" });
const dfm = await printCheck(`enclosure = box(40, 30, 15, z0=0) | shell(2.0, open_top=true)`, { bed: "256x256x256" });
const glb = await exportMesh(`flange = box(4, 2, 0.4) | cut(cyl(0.5, 1))`, "glb");
const png = await renderPng(`flange = box(4, 2, 0.4) | cut(cyl(0.5, 1))`, 512);
```

<p align="center">
  <img src="assets/readme_quad_views.png" alt="Built-In Pure-Rust 4-View Studio Renders" width="100%" />
</p>

---

## For AI Agents

`mmcad` is designed for drop-in agent use via **MCP**, **CLI**, **Agent Skills**, or **GBNF constrained decoding**:

- **LLM Agent Skill:** [`SKILL.md`](SKILL.md)
- **Machine-readable index:** [`llms.txt`](llms.txt)
- **Full agent integration guide:** [`AGENTS.md`](AGENTS.md)
- **Monorepo crate boundaries & CLI/JSON contract:** [`docs/AGENT_CLI_CONTRACT.md`](docs/AGENT_CLI_CONTRACT.md)
- **Constrained-decoding grammar:** [`grammar/mmcad_pipe.gbnf`](grammar/mmcad_pipe.gbnf) (`mmcad spec --gbnf`)

### Agent-First CLI (`mmcad`)

Build both `mmcad` and `mmcad` binaries cleanly (`cargo build --release --bin mmcad --bin mmcad --bin mmcad-mcp`). Every subcommand enforces deterministic exit codes and a strict single-JSON-object `stdout` contract under `--json`:

| Exit Code | Meaning |
|---:|---|
| **`0`** | Success / all requested geometry and DFM checks passed |
| **`1`** | Usage/CLI argument error, file I/O error, or parse/evaluation runtime error |
| **`2`** | Geometry invariant (`--strict`) or 3D-printing DFM gate (`--print-check` / `check` / `inspect --print-check`) failure |

```bash
mmcad schema --json                                                          # self-describing commands, flags, units, exit codes
mmcad eval -e "b = box(20, 20, 10, z0=0)" --out part.3mf --json              # inline eval + export
mmcad check -e "enc = box(40, 30, 15, z0=0) | shell(2.0)" --bed 256x256x256 --json  # strict + DFM gate
mmcad inspect part.3mf --print-check --json                                  # inspect .glb/.3mf/.stl/.obj in mm (+ optional DFM)
mmcad render -e "b = box(20, 20, 10)" --out preview.png --json               # 4-view studio PNG (~4 ms, zero GPU; add --scene / --view iso)
mmcad draw -e "b = box(20, 20, 10)" --out blueprint.svg --json               # dimensioned vector SVG blueprint
mmcad spec --json && mmcad version --json                                    # language spec & version metadata
```

Under `--json`, `mmcad` always emits **exactly one valid JSON object to `stdout`**—including on exit codes `1` and `2` (with `"ok": false`, `"exit_code": 1|2`, `"error"`, and structured `"violations"` / `"dfm"` fields). All existing `mmcad` commands remain supported on the shared binary.

#### Opt-in: `mmcad compare`

Compares a `.glb` with a reference `.glb`, or with colour-coded label pictures, as region maps from several orthographic cameras, and reports outline, region-boundary, position and width errors per view, with limits and waivers (exit `2` on failure). Morph weights and visibility may depend on the view angle, and a sweep over a full turn finds the steps at which a part switches or a shape jumps, and names them. It is a cargo feature that is off by default, so default binaries and the npm package do not contain it:

```bash
cargo build --release -p mmcad-cli --features compare
mmcad compare model.glb --ref ref.glb --views views.json --limits limits.json --overlay out --json
```

File formats and metrics: [`crates/mmcad-render/README.md`](crates/mmcad-render/README.md).

#### Opt-in: `mmcad render --camera`

Draws a `.glb` from the cameras of a JSON file, with stepped shading and outlines, matching part ID, depth, normal and clay pictures, and the answer to which part is at a pixel. CPU only.

```sh
cargo build --release -p mmcad-cli --features shade
mmcad render model.glb --camera camera.json --shade shade.json --out pictures --aux id,depth,normal,clay
```

File formats and limits: [`crates/mmcad-render/README.md`](crates/mmcad-render/README.md#shaded-previews-mmcad-render---camera).

### MCP Server Setup (`mmcad-mcp`)

Add the compiled native `mmcad-mcp` binary (4 tools: `eval`, `inspect`, `tx`, `export` — **~2.26 KB** JSON tool schema) to any MCP client:

```json
{
  "mcpServers": {
    "mmcad": {
      "command": "./target/release/mmcad-mcp"
    }
  }
}
```

Or run the bundled WASM MCP server via Node.js (`node bin/mmcad-mcp.mjs`), or invoke `mmcad` / `mmcad` directly from any shell-capable agent.

---

## Benchmarks (`v0.4.1` Baseline)

All models were evaluated head-to-head on stock headless **Blender 5.3.0 (`bpy`)** vs **`Mmcad-Pipe`** across 6 cross-category exact-dimension tasks (`flange_plate`, `pipe_tee`, `beveled_enclosure`, `hex_nut`, `subdiv_mug`, `pedestal_bowl`), verified independently with `trimesh` + `scipy` (Chamfer distance, Hausdorff-99, Generalized Winding Number Volumetric IoU, watertight/0-non-manifold checks, and 16-layer planar sliceability).

<p align="center">
  <img src="assets/readme_benchmarks.png" alt="12-Model Benchmark Results: Mmcad-Pipe vs Stock Blender 5.3" width="100%" />
</p>

### 1. Cross-Lab Results — 12 Models Across 10 Labs (`low` reasoning)

| Model | `bpy` Pass (P@1 / P@3) | **Mmcad Pass (P@1 / P@3)** | `bpy` Tokens (API / Comp) | **Mmcad Tokens (API / Comp)** | `bpy` Mean IoU | **Mmcad Mean IoU** | Comp Token Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| `anthropic/claude-opus-5.5` | 4/6 · 6/6 | **6/6 · 6/6** | 15,139 / 9,333 | **6,140 / 731** | 0.973 | **0.980** | **12.77×** |
| `anthropic/claude-haiku-5.5` | 4/6 · 5/6 | **3/6 · 6/6**\* | 36,296 / 25,815 | **18,159 / 8,474** | 0.807 | **0.978** | **3.05×** |
| `google/gemini-4-neon` | 4/6 · 6/6 | **5/6 · 6/6** | 28,447 / 20,867 | **12,938 / 7,388** | 0.970 | **0.974** | **2.82×** |
| `google/gemini-4-hydrogen` | 3/6 · 5/6 | **5/6 · 6/6** | 27,794 / 18,297 | **10,157 / 5,020** | 0.818 | **0.989** | **3.64×** |
| `openai/gpt-6.2-astra` | 4/6 · 6/6 | **4/6 · 6/6** | 9,914 / 5,787 | **6,798 / 950** | 0.970 | **0.978** | **6.09×** |
| `openai/gpt-6.2-sol` | 4/6 · 6/6 | **4/6 · 6/6** | 10,333 / 6,239 | **7,126 / 1,243** | 0.968 | **0.972** | **5.02×** |
| `qwen/qwen4-max` | 2/6 · 4/6 | **4/6 · 6/6** | 43,265 / 36,827 | **19,161 / 12,133** | 0.651 | **0.965** | **3.04×** |
| `z-ai/glm-5.4` | 5/6 · 6/6 | **3/6 · 6/6** | 9,380 / 6,151 | **11,632 / 2,696** | 0.960 | **0.985** | **2.28×** |
| `x-ai/grok-4.7` | 5/6 · 6/6 | **4/6 · 6/6** | 88,001 / 76,397 | **30,024 / 14,558** | 0.966 | **0.972** | **5.25×** |
| `deepseek/deepseek-v4.1-flash` | 1/6 · 1/6 | **3/6 · 4/6** | 61,812 / 56,599 | **37,825 / 29,120** | 0.167 | **0.661** | **1.94×** |
| `tencent/hy4-flash` (`none`) | 1/6 · 1/6 | **3/6 · 5/6** | 52,799 / 22,079 | **10,497 / 1,574** | 0.159 | **0.924** | **14.03×** |
| `mistralai/mistral-large-4-0`† | 0/1 · 1/1 | **1/1 · 1/1** | 12,666 / 10,270 | **1,331 / 664** | 1.000 | **1.000** | **15.47×** |
| **Aggregate (67 paired trials)** | **55.2% · 79.1%** | **67.2% · 95.5%** | **395,846 / 294,661** | **171,788 / 84,551** | **0.768** | **0.944** | **3.49×** |

*\*On subsequent v0.2+ ring-preserving bevel fixes, `claude-haiku-5.5` improved to **6/6 (100%) Pass@1** (10,920 API tokens) and all 4 re-tested models hit **24/24 (100%) Pass@2** (`0.980` Mean IoU).*  
*†Completed 1 paired task (`flange_plate`: 1-shot Mmcad vs 3-turn `bpy`) before upstream provider returned HTTP 400.*

### 2. Reasoning-Effort Scaling (`claude-haiku-5.5`, `gpt-6.2-sol`, `gemini-4-hydrogen`, `qwen4-max`)

| Reasoning Level | Paired Tasks | `bpy` Pass@3 | **Mmcad Pass@3** | `bpy` API / Cost | **Mmcad API / Cost** | `bpy` IoU | **Mmcad IoU** | Cost Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`none`** | 12 | 83.3% | **91.7%** | 53,812 / \$0.100 | **22,453 / \$0.012** | 0.792 | **0.925** | **8.57×** |
| **`low`** | 24 | 83.3% | **100.0%** | 117,688 / \$0.402 | **54,603 / \$0.132** | 0.811 | **0.976** | **3.05×** |
| **`medium`** | 24 | 83.3% | **100.0%** | 178,275 / \$0.693 | **56,488 / \$0.202** | 0.834 | **0.975** | **3.44×** |
| **`high`** | 24 | 83.3% | **95.8%** | 269,423 / \$1.285 | **80,107 / \$0.326** | 0.864 | **0.941** | **3.95×** |

### 3. Full 12-Task Suite Summary (4 Model Families, 144 Trials)

| Metric | Stock Blender 5.3 (`bpy`) | **Mmcad (`Mmcad-Pipe`)** | Gain |
|---|---:|---:|---:|
| **Pass@1 / Pass@3** | 68.8% / 85.4% | **81.2% / 97.9%** | **+12.5 pp** |
| **Median Code Tokens (`o200k`)** | 644 | **115** | **5.60× shorter** |
| **Mean Volumetric IoU** | 0.8421 | **0.9814** | **+0.1393** |
| **All 12 Canonical Meshes (build + `.glb`)** | ~15,600 ms | **61.2 ms total (`5.1 ms/mesh`)** | **12/12 `WT=ok NM=0`** |
| **Fuzz & Determinism** | — | **11,000 ops in `2.46 s` (`0.22 ms/op`)** | **0 panics · 0 NaNs · byte-identical `.glb`** |

Full logs and methodology: [`docs/EXTENDED_BENCHMARK_REPORT.md`](docs/EXTENDED_BENCHMARK_REPORT.md) · [`docs/VERIFICATION_REPORT.md`](docs/VERIFICATION_REPORT.md).

---

## Upstream Attribution & License Boundary

`Mediocre-Maker/mmcad` is an independent repository forked from **`Mediocre-Maker/mmcad`** at **`v0.4.1` (`53bfeb4e4dca6708ec0ca78be89b53878d0b1d85`)**—the final commit released under the **MIT License**.

All upstream changes from **`v0.4.2` (`2d6fa78ad0`, `GPL-3.0-or-later`)** onward are intentionally excluded. New development in `mmcad` is performed independently under a strict MIT clean-room policy (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).

---

## Contributing

Bug reports, feature requests, and feedback are welcome via **GitHub Issues**.
To preserve repository focus and license cleanliness, **external Pull Requests are not accepted**. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for details.

---

## License

MIT License — see [`LICENSE`](LICENSE).

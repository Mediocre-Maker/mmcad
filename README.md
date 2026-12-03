# mmcad

**Mediocre Maker's ~1.7 MB native / ~0.8 MB WASM pure-Rust headless 3D polyhedral modeling engine for AI agents, parametric CAD workflows, and 3D asset generation — CLI, WASM, and MCP server.**

<p align="center">
  <img src="assets/readme_hero.png" alt="mmcad — Pure-Rust Headless 3D Polyhedral Modeling Engine for AI Agents" width="100%" />
</p>

`Mediocre-Maker/mmcad` is derived from `wrong-nebula/forma` `v0.4.1` (MIT) and replaces headless Blender's 3D mesh modeling, boolean, and studio-preview workflow for AI agents and automated CAD pipelines with a single pure-Rust binary—trading a 953 MB desktop stack and brittle `bpy` scripting for a compact declarative pipe language (`Forma-Pipe`), semantic edge/face selectors, strict-by-default manifold CSG booleans, transactional snapshots, and a built-in zero-GPU studio renderer.

> **Phase 1 Naming & Compatibility Note:** To preserve full stability and drop-in compatibility with existing `v0.4.1` scripts, WASM builds, and MCP integrations, Phase 1 intentionally keeps the internal Rust crate names (`crates/forma-*`), CLI/MCP binary names (`forma`, `forma-mcp`), and declarative DSL name (`Forma-Pipe`) unchanged.

| Metric | Stock Headless Blender 5.3 (`bpy`) | **mmcad (`Forma-Pipe` v0.4.1 baseline)** | Improvement |
|---|---:|---:|---:|
| **Cold-Start Eval + GLB Export** | 1,306.8 ms | **16.9 ms** (`5.4 ms` batch flange) | **~77×–89× faster** |
| **Completion Tokens (12-model avg)** | 294,661 total | **84,551 total** | **3.49× fewer** (up to **15.5×**) |
| **Pass Rate (12 models / 10 labs)** | 79.1% (`bpy`) | **95.5% – 100%** | **+16.4 pp** |
| **Binary / Install Footprint** | 953 MB | **~1.7–1.8 MB** native (**~0.8 MB** WASM) | **~530× smaller** |
| **Peak Memory RSS** | 223 MB | **~6–14 MB** (`6.1 MB` macOS / `13.5 MB` Linux) | **~16×–36× less RAM** |
| **MCP Tool Schema Budget** | — | **789 `o200k` tokens** (4 tools) | Strictly `< 800` |

---

## Mediocre Maker Ecosystem

`mmcad` serves as the parametric 3D geometry kernel and mesh/CAD verification engine across Mediocre Maker's open-source projects:

- **[`Mediocre-Maker/mmgadget`](https://github.com/Mediocre-Maker/mmgadget)** — Physical gadgets, parametric CAD, tolerance/assembly verification, and 3D printing workflows exported as `.3mf`, `.stl`, and `.step`.
- **[`Mediocre-Maker/mmsim`](https://github.com/Mediocre-Maker/mmsim)** — Physics/system simulation and digital twin verification consuming `.glb` 3D assets generated from CAD models.
- **[mediocremaker.org](https://mediocremaker.org) & Mediocre Maker YouTube** — Interactive browser demos, design/simulation walkthroughs, and real-world fabrication content.

---

## Features & Honest Kernel Specification

- **Double-Precision Watertight Polyhedral Mesh Kernel:** Built on a pure-Rust double-precision polyhedral mesh kernel (watertight manifold polygons/triangles) with BVH-localized booleans, automatic batch chunking & fallback for multi-hole patterns, Link-Condition coplanar mesh simplification, ring-preserving bevels, shell/solidify, crease-aware Catmull-Clark subsurf, `pipe`, `loft` (`segs` 8..128), helical `thread`, `sweep`, `text3d`, and `pattern_linear`/`pattern_radial`.
- **Honest CAD / STEP Specification:** Pure-Rust `.glb` (glTF 2.0 Y-up, PBR + LSCM/triplanar UVs), `.3mf`, `.stl`, `.obj`, `.svg`, `.png`, and `.blend` (via optional Blender bridge) exporters, plus `.glb`/`.obj`/`.stl` importers (`load("item.glb")`) and QEM mesh decimation (`| decimate(0.5)`). The `.step` exporter writes **faceted ISO 10303-21 planar-face solids** (watertight planar-face B-rep representation of the polyhedral mesh, **not** analytic cylinders or NURBS B-rep).
- **Declarative `Forma-Pipe` Language:** Chain primitives and ops cleanly (`box | bevel | shell | cut`) with semantic selectors (`vertical`, `top_rim`, `bottom_rim`, `outer_rim`, `top`, `sides`)—zero fragile integer vertex indices.
- **Spatial Constraints & Queries:** Relational placement (`| on(base)`, `| align(axis, min|center|max, val)`), exact 3D `clearance(a, b)`, 2D `section(part, z)` loop/area queries, and Euler genus (`g`) diagnostics.
- **Zero-GPU Rendering & Blueprints:** Built-in 4-view (`Front / Right / Top / Iso`) studio PNG renderer with SSAO-lite + depth silhouettes + pure-Rust Deflate compression (`~20–75 KB` PNG in ~4 ms), plus dimensioned 1200×900 vector SVG technical blueprints (`forma draw`).
- **Optional Headless Server (`forma-server`):** Separate opt-in HTTP/1.1 worker crate (`cargo build --release -p forma-server`, compact static binary, `< 5 MB` scratch `Dockerfile`) with zero impact on the core `forma` CLI, `forma-mcp`, or local Node/WASM bundle.

---

## Quickstart

### Option 1 — Build & Test Native Rust Binaries (~1.7–1.8 MB)

```bash
git clone https://github.com/Mediocre-Maker/mmcad.git
cd mmcad

# Run the Rust test suite
cargo test

# Build release native CLI (`forma`) and MCP server (`forma-mcp`)
cargo build --release

# Evaluate a script, check watertightness, and export GLB + 4-view PNG + SVG blueprint
./target/release/forma eval --strict --out flange.glb --render flange.png --draw flange.svg <<'EOF'
flange = box(4, 2, 0.4)
  | mat("brushed_steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | cut(cyl(0.5, 1))
  | cut(cyl(0.25, 1), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
section(flange, 0.0)
EOF
```

### Option 2 — Local Node.js / WASM Engine & Smoke Tests

`mmcad` includes a prebuilt zero-dependency WebAssembly core (`wasm/forma.wasm`), Node.js ESM wrapper (`lib/index.mjs`), CLI (`bin/forma.mjs`), and stdio MCP server (`bin/forma-mcp.mjs`):

```bash
# Run the 4-part Node/WASM/CLI/MCP smoke test suite
npm test

# Run the local WASM CLI directly
node bin/forma.mjs eval --strict --out part.glb script.forma

# Run the local WASM stdio MCP server
node bin/forma-mcp.mjs

# Rebuild wasm/forma.wasm from Rust source (requires wasm32-unknown-unknown target)
npm run build:wasm
```

```js
import { evalPipe, exportMesh, renderPng } from "./lib/index.mjs";

const obs = await evalPipe(`flange = box(4, 2, 0.4) | cut(cyl(0.5, 1))`, { strict: true });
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
- **Constrained-decoding grammar:** [`grammar/forma_pipe.gbnf`](grammar/forma_pipe.gbnf) (`forma spec --gbnf`)

### MCP Server Setup (`forma-mcp`)

Add the compiled native `forma-mcp` binary (4 tools: `eval`, `inspect`, `tx`, `export` — **789 `o200k` tokens** total) to any MCP client:

```json
{
  "mcpServers": {
    "mmcad": {
      "command": "./target/release/forma-mcp"
    }
  }
}
```

Or run the bundled WASM MCP server via Node.js (`node bin/forma-mcp.mjs`), or invoke the CLI directly from any shell-capable agent:

```bash
forma spec                                       # ~355-token language reference
forma eval --strict --out out.glb script.forma   # transactional eval + ~100-tok spatial diff
forma render --out preview.png script.forma      # 4-view studio PNG (~4 ms, zero GPU)
forma draw --out blueprint.svg script.forma      # dimensioned vector engineering blueprint
```

---

## Benchmarks (`v0.4.1` Baseline)

All models were evaluated head-to-head on stock headless **Blender 5.3.0 (`bpy`)** vs **`Forma-Pipe`** across 6 cross-category exact-dimension tasks (`flange_plate`, `pipe_tee`, `beveled_enclosure`, `hex_nut`, `subdiv_mug`, `pedestal_bowl`), verified independently with `trimesh` + `scipy` (Chamfer distance, Hausdorff-99, Generalized Winding Number Volumetric IoU, watertight/0-non-manifold checks, and 16-layer planar sliceability).

<p align="center">
  <img src="assets/readme_benchmarks.png" alt="12-Model Benchmark Results: Forma-Pipe vs Stock Blender 5.3" width="100%" />
</p>

### 1. Cross-Lab Results — 12 Models Across 10 Labs (`low` reasoning)

| Model | `bpy` Pass (P@1 / P@3) | **Forma Pass (P@1 / P@3)** | `bpy` Tokens (API / Comp) | **Forma Tokens (API / Comp)** | `bpy` Mean IoU | **Forma Mean IoU** | Comp Token Reduction |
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
*†Completed 1 paired task (`flange_plate`: 1-shot Forma vs 3-turn `bpy`) before upstream provider returned HTTP 400.*

### 2. Reasoning-Effort Scaling (`claude-haiku-5.5`, `gpt-6.2-sol`, `gemini-4-hydrogen`, `qwen4-max`)

| Reasoning Level | Paired Tasks | `bpy` Pass@3 | **Forma Pass@3** | `bpy` API / Cost | **Forma API / Cost** | `bpy` IoU | **Forma IoU** | Cost Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`none`** | 12 | 83.3% | **91.7%** | 53,812 / \$0.100 | **22,453 / \$0.012** | 0.792 | **0.925** | **8.57×** |
| **`low`** | 24 | 83.3% | **100.0%** | 117,688 / \$0.402 | **54,603 / \$0.132** | 0.811 | **0.976** | **3.05×** |
| **`medium`** | 24 | 83.3% | **100.0%** | 178,275 / \$0.693 | **56,488 / \$0.202** | 0.834 | **0.975** | **3.44×** |
| **`high`** | 24 | 83.3% | **95.8%** | 269,423 / \$1.285 | **80,107 / \$0.326** | 0.864 | **0.941** | **3.95×** |

### 3. Full 12-Task Suite Summary (4 Model Families, 144 Trials)

| Metric | Stock Blender 5.3 (`bpy`) | **Forma (`Forma-Pipe`)** | Gain |
|---|---:|---:|---:|
| **Pass@1 / Pass@3** | 68.8% / 85.4% | **81.2% / 97.9%** | **+12.5 pp** |
| **Median Code Tokens (`o200k`)** | 644 | **115** | **5.60× shorter** |
| **Mean Volumetric IoU** | 0.8421 | **0.9814** | **+0.1393** |
| **All 12 Canonical Meshes (build + `.glb`)** | ~15,600 ms | **61.2 ms total (`5.1 ms/mesh`)** | **12/12 `WT=ok NM=0`** |
| **Fuzz & Determinism** | — | **11,000 ops in `2.46 s` (`0.22 ms/op`)** | **0 panics · 0 NaNs · byte-identical `.glb`** |

Full logs and methodology: [`docs/EXTENDED_BENCHMARK_REPORT.md`](docs/EXTENDED_BENCHMARK_REPORT.md) · [`docs/VERIFICATION_REPORT.md`](docs/VERIFICATION_REPORT.md).

---

## Upstream Attribution & License Boundary

`Mediocre-Maker/mmcad` is an independent repository forked from **`wrong-nebula/forma`** at **`v0.4.1` (`53bfeb4e4dca6708ec0ca78be89b53878d0b1d85`)**—the final commit released under the **MIT License**.

All upstream changes from **`v0.4.2` (`2d6fa78ad0`, `GPL-3.0-or-later`)** onward are intentionally excluded. New development in `mmcad` is performed independently under a strict MIT clean-room policy (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).

---

## Contributing

Bug reports, feature requests, and feedback are welcome via **GitHub Issues**.
To preserve repository focus and license cleanliness, **external Pull Requests are not accepted**. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for details.

---

## License

MIT License — see [`LICENSE`](LICENSE).

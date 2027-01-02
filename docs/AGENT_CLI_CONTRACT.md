# Agent CLI/JSON Contract & Monorepo Crate Architecture

This document defines the modular Cargo workspace boundaries and the shared agent-friendly CLI/JSON contract for `Mediocre-Maker/mmcad` and companion tools (`mmgadget`, `mmsim`).

## 1. Monorepo Crate Architecture

All crates live in one versioned Cargo workspace under a strict MIT clean-room policy (zero copyleft or source-available dependencies).

### Default Core Crates (`default-members`)

| Crate | Purpose | External Runtime Deps |
|---|---|---|
| `mmcad-ir` | Zero-dependency pure-Rust shared IR (`IrMesh`, `IrMaterial`, `IrSocket`, `IrNode`, `IrScene`, `ExtensionDescriptor`, `MeshPass`, `ScenePass`). | **0** |
| `mmcad-core` | Double-precision polyhedral mesh kernel, CSG booleans, spatial queries, DFM checks, exporters/importers, zero-GPU renderer, and `mmcad_core::ir` conversions (`PolyMesh`/`Scene` <-> `IrMesh`/`IrScene`, lossless for interchange geometry, metadata, instancing, and manifold flags; omits transient caches `Material::shader`, `baked_texture`, `tip_frames`). | `serde`, `serde_json`, `smallvec`, `thiserror` |
| `mmcad-lang` | Dual-dialect modeling language parsers (`Mmcad-Pipe` and compact `Mmcad-DSL`), progressive spec topics, and GBNF grammar. | `serde`, `serde_json` |
| `mmcad-cli` | Native `mmcad` CLI binary (default build excludes `mmcad-render` and `compare`). | `serde_json` |
| `mmcad-mcp` | Minimal stdio JSON-RPC 2.0 MCP server (4 tools: `eval`, `inspect`, `tx`, `export`; JSON Schema Draft-07 `inputSchema`, fused `eval`+`export`, delta-first `observe`, inline PNG `image` blocks, opt-in `--root`/`MMCAD_MCP_ROOT` sandbox). | `serde`, `serde_json` |
| `mmcad-wasm` | Zero-dependency `wasm32-unknown-unknown` library backing Node/ESM/browser usage. | `serde_json` |

### Opt-In Extension Crates (Excluded from `default-members`)

Opt-in crates MUST have **0** reverse dependency edges from any default core crate, adding **+0 bytes** to default stripped native/WASM artifacts and **+0 tokens** to the default MCP `tools/list` schema.

| Crate | Domain | Dependencies |
|---|---|---|
| `mmcad-model` | Opt-in surface modeling (`station_loft`, `ring_of`/`weld`, `hem`, `folds=`) and scene-graph helper passes (feature `mmcad-model`). | `mmcad-ir` only |
| `mmcad-mesh` | Opt-in mesh conditioning and budget audit passes. | `mmcad-ir` only |
| `mmcad-rig` | Opt-in rigging and socket-hierarchy validation passes. | `mmcad-ir` only |
| `mmcad-mech` | Opt-in mechanical mate/assembly validation passes. | `mmcad-ir` only |
| `mmcad-render` | Opt-in region-ID rasterizer and multi-view `.glb` compare engine (feature `compare`). | `mmcad-core` (`inflate`), `serde`, `serde_json` |
| `mmcad-server` | Opt-in multi-threaded HTTP/1.1 headless worker microservice. | `mmcad-core`, `mmcad-lang`, `serde_json` |

Verify isolation locally with `python3 scripts/check_opt_in_isolation.py` or `./scripts/run_ci_gates.sh`.

---

## 2. Shared Agent CLI/JSON Contract

1. **Discovery**:
   - Human-readable usage: `<cmd> --help` / `-h` (works across all subcommands).
   - Machine-readable contract: `mmcad schema --json` emits commands, flags, defaults, accepted values, import/export formats, units, and exit codes.
2. **Input / Output Composability**:
   - Script commands accept inline `-e`/`--expr SCRIPT`, a file path, or `-` for `stdin` (omitting both defaults to `stdin`).
   - File and `stdin` reads are size-bounded before unbounded allocation (`4 MiB` scripts/stdin/baselines, `32 MiB` mesh imports, `256 MiB` binary / `32 MiB` JSON `compare` inputs, `8 MiB` MCP JSON-RPC frames, `64 KiB` opt-in `mmcad-server` HTTP request/header lines).
   - Outputs use explicit `--out`, `--out-dir`, `--render`, or `--draw` paths with pre-write case-insensitive collision rejection.
   - Optional filesystem sandbox guards (deny-wins precedence):
     - CLI `eval`/`check`/`render`/`draw`: `--no-fs` blocks all script `load()`/`import()` file reads (strictly overrides `--allow-import-dir`); `--allow-import-dir <dir>` confines script reads to an existing canonical directory (component-level containment rejecting `..`, symlink escapes including broken symlinks, and prefix spoofing).
     - MCP (`mmcad-mcp` and `bin/mmcad-mcp.mjs`): opt-in `--root <dir>` / `MMCAD_MCP_ROOT` (`--root` overrides env; fails closed if missing/non-directory/unresolvable) confines both reads (`load()`/`import()`, preserved across `tx(reset)`) and writes (`export`, fused `eval` `export`, `variants` `out_dir`).
   - MCP protocol ergonomics (4 tools fixed, Draft-07 `inputSchema` compatible with plain Ajv draft-07, exact Rust == JS `tools/list` parity, `< 800` `o200k_base` tokens): `eval` supports fused `export` (`string | object | array`) and `inline: true` PNG `image` content blocks; `eval`/`inspect` emit delta-first summaries after the initial observation (`full: true` forces a full refresh); `export` supports `inline: true` (including pathless in-memory PNG preview).
3. **JSON Output Stream Contract (`--json`)**:
   - Under `--json`, `stdout` emits **exactly one compact valid JSON object line**, including on exit codes `1` and `2` (`{"ok": false, "exit_code": 1|2, "error": "..."}`).
   - Human diagnostics and progress messages go to `stderr` when `--json` is omitted.
4. **Deterministic Exit Codes**:

| Exit Code | Meaning |
|---:|---|
| `0` | Success; all requested evaluation, invariant, DFM, baseline, or comparison checks passed. |
| `1` | Usage/argument error, file I/O or read-limit error, parse/lex error, or evaluation runtime error. |
| `2` | Geometry invariant (`--strict`), `assert`, 3D-printing DFM, `--intent` verification, baseline regression, or comparison limit failure. |

---

## 3. Subcommand Consistency Audit

Existing subcommands are preserved without breaking public CLI compatibility. The following differences are documented explicitly:

| Surface | Subcommands | `--help` | `schema --json` | `--json` Single Line | Exit Codes | Notes |
|---|---|---|---|---|---|---|
| Native `mmcad` (default) | `schema`, `eval`, `check`/`lint`, `inspect`, `render`, `draw`, `spec`, `version` | Yes (all 8, incl. `--help --json`) | Yes | Yes (all 8, incl. exit `1`/`2`) | `0` / `1` / `2` | Fully aligned with contract. |
| Native `mmcad` (`--features compare`) | `compare` | Yes (incl. `--help --json`) | Included when enabled | Yes | `0` / `1` / `2` | On exit `0`/`2`, `report.json` omits top-level `"exit_code"` to remain machine-independent; exit `1` includes `"exit_code": 1`. |
| Opt-in `mmcad-mesh` (`-p mmcad-mesh`) | `schema`, `version`, `inspect`, `repair`, `auto-smooth`/`autosmooth`, `decimate`, `lod`, `hulls` | Yes (incl. `--help --json`) | Yes | Yes (all 8, incl. exit `1`/`2`) | `0` / `1` / `2` | Depends exclusively on `mmcad-ir` (`0` external crates); pure-Rust `.glb`/`.obj`/`.stl` I/O. Deferred follow-up scope: `#31` (`compare` fidelity gate & motion clearance), `#33` (morph/skinned step-back LODs), `#38` (occluded-face culling & `+Y` tangents), `#41` (alpha cards, far-LOD brightness matching, `--merge-atlas`, joint-safe LOD seams). |
| Node WASM wrapper (`bin/mmcad.mjs`) | `eval`, `render`, `draw`, `spec`, `mcp`, `--version`, `--help` | Yes (all subcommands, incl. `--help --json`) | Missing `schema`, `check`, `inspect` | Yes (single-line JSON on all errors; no `-e` flag) | `0` / `1` / `2` | Unified `0` / `1` / `2` exit codes matching native `mmcad` (`1` on usage/flag/I/O/parse/runtime errors; `2` on `--strict`, authoring-trap, empty-export, `assert`, or `--print-check` DFM failures). Reads scripts from file or `stdin` (no `-e` flag). |

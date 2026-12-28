# mmcad

Mediocre Maker's pure-Rust headless 3D polyhedral mesh modeling engine (`Mediocre-Maker/mmcad`), derived independently from `Mediocre-Maker/mmcad` `v0.4.1` (`53bfeb4e4dca6708ec0ca78be89b53878d0b1d85`), its final MIT-licensed commit.

To preserve drop-in compatibility and stability during Phase 1, internal Rust crate names (`crates/mmcad-*`), CLI/MCP binary names (`mmcad`, `mmcad-mcp`), and the declarative DSL name (`Mmcad-Pipe`) remain unchanged.

## Core Pillars

1. **True Permissive Open Source** — Strictly MIT clean-room codebase derived from `v0.4.1` (`53bfeb4e4d`), using permissive dependencies only (**14 external crates** in `Cargo.lock`, zero copyleft or source-available taint).
2. **Extreme Lightweightness** — Pure Rust with a **~2.1 MB** native binary and **~0.8 MB** WASM bundle, millisecond-scale evaluation and DFM checks, and a compact MCP tool schema (**~2.26 KB** JSON across 4 tools: `eval`, `inspect`, `tx`, `export`).

## Kernel Identity & Honest Specification

- **Polyhedral Mesh Kernel:** Double-precision watertight polyhedral mesh modeling, CSG boolean, and spatial verification engine (`WT=ok NM=0 B=0`, `clearance`, `section`, Euler genus `g`).
- **Honest Faceted `.step` Export:** `.step` / `.stp` export emits **faceted ISO 10303-21 planar-face solids** derived from the polyhedral mesh — never claim analytic cylinders or a NURBS B-rep kernel in documentation or diagnostics.
- **Unit-Accurate Export & 3D-Printing DFM Gate:** Explicit scene length units (`mm` default, plus `cm`, `m`, `in`) are preserved across `.3mf` (`<model unit=...>`), `.step` (ISO 10303-21 SI/inch unit entities), and `.glb` (metric meter scaling per glTF 2.0), paired with a pure-Rust BVH-accelerated pre-slicer printability gate (`--print-check`) across native CLI, WASM CLI, Node ESM, and MCP.
- **Manifold & Geometry Hardening:** Enforces `--strict` manifold invariants with transactional rollback, holed `shell`/`bevel` robustness, uniform `inset`, and BVH-accelerated overlap detection.

## Mediocre Maker Public Ecosystem

- **`mmcad` (`Mediocre-Maker/mmcad`):** Parametric 3D geometry kernel, watertight/non-manifold verification, 3D-printing DFM gate, and `.3mf` / `.stl` / `.step` / `.glb` / `.svg` / `.png` output.
- **[`Mediocre-Maker/mmgadget`](https://github.com/Mediocre-Maker/mmgadget):** Physical gadgets, parametric CAD, tolerance/assembly verification, and 3D-printing workflows consuming `.3mf`, `.stl`, and `.step` artifacts.
- **[`Mediocre-Maker/mmsim`](https://github.com/Mediocre-Maker/mmsim):** Physics/system simulation and digital-twin workflows consuming `.glb` 3D assets.
- **Public Channels:** Interactive browser demos on `mediocremaker.org` and build/simulation walkthroughs on the Mediocre Maker YouTube channel.

## MIT / GPL Clean-Room Rules (Mandatory for AI Agents)

1. **Zero Upstream GPL Ingestion:** Never `fetch`, `cherry-pick`, copy, translate, port, or consult code, commits, or PRs from `Mediocre-Maker/mmcad` `v0.4.2` (`2d6fa78ad0`, `GPL-3.0-or-later`) or any subsequent upstream revision.
2. **Independent Implementation:** All bug fixes, performance work, and new features must be designed and implemented independently on top of the `v0.4.1` MIT codebase.
3. **Permissive Dependencies Only:** Any new Rust or Node dependency must use a permissive license (`MIT`, `Apache-2.0`, `BSD`, `ISC`, `Zlib`, `Unlicense`, etc.). Copyleft dependencies are strictly forbidden.
4. **Preserve MIT Provenance History:** Never squash or rewrite the `2ea700bd13..53bfeb4e4d` baseline commit history that establishes MIT provenance.

## Documentation, Contribution & Public Hygiene Policy

- **Documentation Language Policy:** **English primary** across all public docs, with supplementary Korean (`README.ko.md`, English-first bilingual `CONTRIBUTING.md`) where helpful.
- **Contribution Policy:** Public MIT repository welcoming **GitHub Issues** (bug reports, ideas, feedback); **external Pull Requests are not accepted** (see `CONTRIBUTING.md`).
- **Public Repository Hygiene:** Never include private repository names, local absolute paths, machine hostnames, personal real names/emails, or account/token/authentication operational details in code, documentation, or commit messages.
- **Commit Hygiene:** Do not add `Co-Authored-By` trailers or internal session identifiers to commit messages, and never commit build artifacts such as `target/`.

## Build & Verification Commands

```sh
cargo test --release --locked
npm test
```

- Release native binaries (`mmcad`, `mmcad-mcp`): `cargo build --release`
- Optional HTTP worker binary: `cargo build --release -p mmcad-server`
- Rebuild WASM bundle (requires `wasm32-unknown-unknown` target): `npm run build:wasm`

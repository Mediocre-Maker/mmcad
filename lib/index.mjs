/**
 * mmcad — Zero-dependency pure-WASM JavaScript/Node.js API for Mmcad
 * (a lightweight pure-Rust headless 3D engine built for AI agents).
 */

import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const DEFAULT_WASM_PATH = join(__dirname, "..", "wasm", "mmcad.wasm");

const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8");

let cachedEnginePromise = null;

class MmcadEngine {
  constructor(instance) {
    this.exports = instance.exports;
    this.memory = instance.exports.memory;
  }

  _withUtf8(str, fn) {
    const bytes = encoder.encode(str ?? "");
    const ptr = this.exports.mmcad_alloc(bytes.length);
    try {
      if (bytes.length > 0) {
        new Uint8Array(this.memory.buffer, ptr, bytes.length).set(bytes);
      }
      return fn(ptr, bytes.length);
    } finally {
      this.exports.mmcad_dealloc(ptr, bytes.length);
    }
  }

  _withBytes(data, fn) {
    const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
    const ptr = this.exports.mmcad_alloc(bytes.length);
    try {
      if (bytes.length > 0) {
        new Uint8Array(this.memory.buffer, ptr, bytes.length).set(bytes);
      }
      return fn(ptr, bytes.length);
    } finally {
      this.exports.mmcad_dealloc(ptr, bytes.length);
    }
  }

  _readResultBytes() {
    const ptr = this.exports.mmcad_result_ptr();
    const len = this.exports.mmcad_result_len();
    const isErr = this.exports.mmcad_result_is_err() !== 0;
    const copy = new Uint8Array(this.memory.buffer, ptr, len).slice();
    if (isErr) {
      throw new Error(decoder.decode(copy));
    }
    return copy;
  }

  _readResultString() {
    return decoder.decode(this._readResultBytes());
  }

  /** Return the compact language reference, single-symbol/topic lookup, or formal GBNF grammar. */
  spec({ dialect = "pipe", gbnf = false, topic = null, symbol = null } = {}) {
    if (typeof symbol === "string" && symbol.trim() && typeof this.exports.mmcad_spec_lookup === "function") {
      this._withUtf8(symbol.trim(), (ptr, len) => {
        this.exports.mmcad_spec_lookup(ptr, len, 1);
      });
      return this._readResultString();
    }
    if (typeof topic === "string" && topic.trim() && typeof this.exports.mmcad_spec_lookup === "function") {
      this._withUtf8(topic.trim(), (ptr, len) => {
        this.exports.mmcad_spec_lookup(ptr, len, 0);
      });
      return this._readResultString();
    }
    const d = dialect === "compact" ? 1 : 0;
    this.exports.mmcad_spec(d, gbnf ? 1 : 0);
    return this._readResultString();
  }

  /** Create a stateful transactional 3D modeling session. */
  createSession() {
    const id = this.exports.mmcad_session_new();
    return new MmcadSession(this, id);
  }
}

export class MmcadSession {
  constructor(engine, id) {
    this._engine = engine;
    this._id = id;
    this._freed = false;
  }

  _checkOpen() {
    if (this._freed) {
      throw new Error("MmcadSession has been freed");
    }
  }

  /** Evaluate Mmcad-Pipe (or compact) code transactionally; returns parsed Observation. */
  eval(code, { dialect = "pipe", strict = true } = {}) {
    this._checkOpen();
    const d = dialect === "compact" ? 1 : 0;
    this._engine._withUtf8(code, (ptr, len) => {
      this._engine.exports.mmcad_session_eval(this._id, ptr, len, d, strict ? 1 : 0);
    });
    return JSON.parse(this._engine._readResultString());
  }

  /** Evaluate Mmcad-Pipe code with inline `--variant 'k=v;...'` binding overrides. */
  evalVariant(code, variantSpec, { strict = true } = {}) {
    this._checkOpen();
    this._engine._withUtf8(code, (cp, cl) =>
      this._engine._withUtf8(variantSpec, (vp, vl) => {
        this._engine.exports.mmcad_session_eval_variant(
          this._id,
          cp,
          cl,
          vp,
          vl,
          strict ? 1 : 0
        );
      })
    );
    return JSON.parse(this._engine._readResultString());
  }

  /** Inspect current scene state without mutating it. */
  inspect() {
    this._checkOpen();
    this._engine.exports.mmcad_session_inspect(this._id);
    return JSON.parse(this._engine._readResultString());
  }

  /** Copy-on-write state control: checkpoint | rollback | undo | reset. */
  tx(action, tag = "default") {
    this._checkOpen();
    return this._engine._withUtf8(action, (ap, al) =>
      this._engine._withUtf8(tag, (tp, tl) => {
        this._engine.exports.mmcad_session_tx(this._id, ap, al, tp, tl);
        return this._engine._readResultString();
      })
    );
  }

  /** Attach an in-memory binary asset for `load("name")` / `load("name", preserve_scene=true)`. */
  insertAsset(name, bytes) {
    this._checkOpen();
    if (typeof this._engine.exports.mmcad_session_insert_asset !== "function") {
      throw new Error("loaded WASM module does not export mmcad_session_insert_asset");
    }
    return this._engine._withUtf8(name, (np, nl) =>
      this._engine._withBytes(bytes, (dp, dl) => {
        this._engine.exports.mmcad_session_insert_asset(this._id, np, nl, dp, dl);
        return this._engine._readResultString();
      })
    );
  }

  /** Set the scene length unit (`mm`, `cm`, `m`, `in`). */
  setUnit(unit) {
    this._checkOpen();
    return this._engine._withUtf8(unit, (up, ul) => {
      this._engine.exports.mmcad_session_set_unit(this._id, up, ul);
      return this._engine._readResultString();
    });
  }

  /** Export bytes for .glb, .step, .3mf, .stl, .obj, .svg, or studio .png. */
  exportBytes(format, { part = "", size = 512, scene = false, view = "quad", quantize = false } = {}) {
    this._checkOpen();
    const flags = (scene ? 1 : 0) | (quantize ? 2 : 0);
    return this._engine._withUtf8(format, (ep, el) =>
      this._engine._withUtf8(part || "", (pp, pl) =>
        this._engine._withUtf8(view || "quad", (vp, vl) => {
          if (typeof this._engine.exports.mmcad_session_export_opts === "function") {
            this._engine.exports.mmcad_session_export_opts(
              this._id,
              ep,
              el,
              pp,
              pl,
              size >>> 0,
              flags,
              vp,
              vl
            );
          } else {
            this._engine.exports.mmcad_session_export(this._id, ep, el, pp, pl, size >>> 0);
          }
          return this._engine._readResultBytes();
        })
      )
    );
  }

  /** Run 3D-printing DFM checks on the current or named part. */
  printCheck({ part = "", minWall = 0.8, maxOverhang = 45.0, bed = null } = {}) {
    this._checkOpen();
    let bedDims = [0, 0, 0];
    if (bed != null) {
      if (typeof bed === "string") {
        const parts = bed.trim().split(/x/i).map((x) => Number(x.trim()));
        if (parts.length !== 3 || parts.some((x) => !Number.isFinite(x) || x <= 0)) {
          throw new Error(`invalid bed '${bed}' (expected WxDxH in mm)`);
        }
        bedDims = parts;
      } else if (Array.isArray(bed) && bed.length === 3) {
        if (bed.some((x) => !Number.isFinite(x) || x <= 0)) {
          throw new Error("bed dimensions must be positive finite numbers");
        }
        bedDims = bed;
      } else {
        throw new Error("bed must be 'WxDxH' string or [W, D, H] mm array");
      }
    }
    return this._engine._withUtf8(part || "", (pp, pl) => {
      this._engine.exports.mmcad_session_print_check(
        this._id,
        pp,
        pl,
        minWall,
        maxOverhang,
        bedDims[0],
        bedDims[1],
        bedDims[2]
      );
      return JSON.parse(this._engine._readResultString());
    });
  }

  /** Clear all attached in-memory assets on this session. */
  clearAssets() {
    this._checkOpen();
    if (typeof this._engine.exports.mmcad_session_clear_assets === "function") {
      this._engine.exports.mmcad_session_clear_assets(this._id);
      this._engine._readResultString();
    }
  }

  /** Enable or disable `--no-fs` behavior for `load()` inside the WASM session. */
  setNoFs(noFs) {
    this._checkOpen();
    if (typeof this._engine.exports.mmcad_session_set_no_fs === "function") {
      this._engine.exports.mmcad_session_set_no_fs(this._id, noFs ? 1 : 0);
      this._engine._readResultString();
    }
  }

  /** Return deterministic 64-bit FNV-1a hex fingerprints for scene metadata and each part. */
  fingerprints() {
    this._checkOpen();
    if (typeof this._engine.exports.mmcad_session_fingerprints !== "function") {
      return { scene: "", parts: {} };
    }
    this._engine.exports.mmcad_session_fingerprints(this._id);
    return JSON.parse(this._engine._readResultString());
  }

  /** Compute MeshInvariants JSON for the current, named, or merged scene mesh. */
  invariants(part = "", { scene = false } = {}) {
    this._checkOpen();
    this._engine._withUtf8(part || "", (pp, pl) => {
      if (typeof this._engine.exports.mmcad_session_invariants_opts === "function") {
        this._engine.exports.mmcad_session_invariants_opts(this._id, pp, pl, scene ? 1 : 0);
      } else {
        this._engine.exports.mmcad_session_invariants(this._id, pp, pl);
      }
    });
    return JSON.parse(this._engine._readResultString());
  }

  /** Free session memory in the WASM heap. */
  free() {
    if (!this._freed) {
      this._freed = true;
      this._engine.exports.mmcad_session_free(this._id);
    }
  }
}

/** Load and instantiate the Mmcad WASM engine (cached after first call). */
export async function loadMmcad(wasmSource = DEFAULT_WASM_PATH) {
  if (wasmSource === DEFAULT_WASM_PATH && cachedEnginePromise) {
    return cachedEnginePromise;
  }
  const loader = (async () => {
    const bytes =
      wasmSource instanceof Uint8Array || wasmSource instanceof ArrayBuffer
        ? wasmSource
        : await readFile(wasmSource);
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return new MmcadEngine(instance);
  })();
  if (wasmSource === DEFAULT_WASM_PATH) {
    cachedEnginePromise = loader;
  }
  return loader;
}

function applySessionAssets(session, assets) {
  if (!assets) return;
  const entries = assets instanceof Map ? assets.entries() : Object.entries(assets);
  for (const [name, data] of entries) {
    session.insertAsset(name, data);
  }
}

/** One-shot helper: evaluate Mmcad-Pipe script and return Observation. */
export async function evalPipe(code, opts = {}) {
  const engine = await loadMmcad();
  const s = engine.createSession();
  try {
    applySessionAssets(s, opts.assets);
    const obs = s.eval(code, opts);
    if (opts.unit) {
      const u = s.setUnit(opts.unit);
      obs.unit = u;
    }
    return obs;
  } finally {
    s.free();
  }
}

/** One-shot helper: evaluate script and export binary bytes (.glb/.step/.3mf/.stl/.obj/.svg/.png). */
export async function exportMesh(code, format = "glb", opts = {}) {
  const engine = await loadMmcad();
  const s = engine.createSession();
  try {
    applySessionAssets(s, opts.assets);
    s.eval(code, opts);
    if (opts.unit) {
      s.setUnit(opts.unit);
    }
    return s.exportBytes(format, opts);
  } finally {
    s.free();
  }
}

/** One-shot helper: evaluate script and run 3D-printing DFM verification gate. */
export async function printCheck(code, opts = {}) {
  const engine = await loadMmcad();
  const s = engine.createSession();
  try {
    applySessionAssets(s, opts.assets);
    s.eval(code, opts);
    if (opts.unit) {
      s.setUnit(opts.unit);
    }
    return s.printCheck(opts);
  } finally {
    s.free();
  }
}

/** One-shot helper: evaluate script and render a 4-view studio PNG (Uint8Array). */
export async function renderPng(code, size = 512, opts = {}) {
  return exportMesh(code, "png", { ...opts, size });
}

/** One-shot helper: evaluate script and render a 1200x900 engineering SVG blueprint string. */
export async function drawSvg(code, opts = {}) {
  const bytes = await exportMesh(code, "svg", opts);
  return decoder.decode(bytes);
}

/** Return the compact language reference or formal GBNF grammar. */
export async function getSpec(opts = {}) {
  const engine = await loadMmcad();
  return engine.spec(opts);
}

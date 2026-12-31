#!/usr/bin/env node
/**
 * mmcad-mcp — Thin, minimal-schema stdio JSON-RPC 2.0 MCP server (4 tools, <800 o200k tokens).
 * Powered by Mmcad's bundled pure-Rust WebAssembly engine (zero external dependencies).
 */

import { lstat, mkdir, open, rename, stat, unlink } from "node:fs/promises";
import { dirname, extname, join } from "node:path";
import { performance } from "node:perf_hooks";
import { loadMmcad } from "../lib/index.mjs";
import { canonicalizeExistingDir, evalWithDemandLoads, resolveConfinedPath } from "../lib/sandbox.mjs";

const VERSION = "0.4.1";
const MAX_MCP_FRAME_BYTES = 8 * 1024 * 1024;
const MAX_RENDER_SIZE = 4096;
const MIN_ACTUAL_RENDER_SIZE = 128;
const MAX_ACTUAL_RENDER_SIZE = 2048;
let tempWriteSeq = 0;
const SUPPORTED_EXPORT_EXTS = new Set(["glb", "3mf", "step", "stp", "stl", "obj", "png", "svg"]);
const SUPPORTED_UNITS = new Set(["mm", "cm", "m", "in"]);
const SUPPORTED_VIEWS = new Set(["quad", "iso", "front", "right", "top", "back", "left", "bottom"]);

function buildToolsSchema(specPipe) {
  return [
    {
      description: specPipe,
      inputSchema: {
        properties: {
          code: { type: "string" },
          export: {
            anyOf: [
              { type: "string" },
              { type: "object" },
              {
                items: {
                  anyOf: [{ type: "string" }, { type: "object" }],
                },
                type: "array",
              },
            ],
          },
          full: { type: "boolean" },
          inline: { type: "boolean" },
          strict: { type: "boolean" },
          variants: { items: { type: "string" }, type: "array" },
        },
        required: ["code"],
        type: "object",
      },
      name: "eval",
    },
    {
      description: "State|dfm|topic",
      inputSchema: {
        properties: {
          full: { type: "boolean" },
          inline: { type: "boolean" },
          print_check: { type: "boolean" },
          topic: { type: "string" },
        },
        type: "object",
      },
      name: "inspect",
    },
    {
      description: "Snapshot tx",
      inputSchema: {
        properties: {
          action: { enum: ["checkpoint", "rollback", "undo", "reset"], type: "string" },
          tag: { type: "string" },
        },
        required: ["action"],
        type: "object",
      },
      name: "tx",
    },
    {
      description: "glb|step|3mf|stl|obj|svg|png",
      inputSchema: {
        properties: {
          inline: { type: "boolean" },
          part: { type: "string" },
          path: { type: "string" },
          scene: { type: "boolean" },
          size: { type: "integer" },
          unit: { type: "string" },
        },
        type: "object",
      },
      name: "export",
    },
  ];
}

function textBlock(text) {
  return { type: "text", text };
}

function pngImageBlock(bytes) {
  return {
    type: "image",
    data: Buffer.from(bytes).toString("base64"),
    mimeType: "image/png",
  };
}

function errResponse(msg) {
  return [true, [textBlock(msg)]];
}

function parseStartupRoot() {
  let args = process.argv.slice(2);
  if (args[0] === "mcp") {
    args = args.slice(1);
  }
  let cliRoot = null;
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === "-h" || a === "--help") {
      process.stdout.write(
        `mmcad-mcp ${VERSION} — stdio JSON-RPC 2.0 MCP server (4 tools).\n\nUSAGE:\n  mmcad-mcp [--root DIR]\n\nEnvironment: MMCAD_MCP_ROOT (overridden by --root).\n`
      );
      process.exit(0);
    } else if (a === "-V" || a === "--version") {
      process.stdout.write(`mmcad-mcp ${VERSION}\n`);
      process.exit(0);
    } else if (a === "--root") {
      if (cliRoot !== null) {
        throw new Error("duplicate --root flag");
      }
      if (i + 1 >= args.length) {
        throw new Error("--root requires an existing directory path");
      }
      cliRoot = args[++i];
    } else if (a.startsWith("--root=")) {
      if (cliRoot !== null) {
        throw new Error("duplicate --root flag");
      }
      cliRoot = a.slice("--root=".length);
    } else {
      throw new Error(`unknown argument '${a}'`);
    }
  }
  if (cliRoot !== null) {
    return canonicalizeExistingDir(cliRoot, "--root");
  }
  if (Object.prototype.hasOwnProperty.call(process.env, "MMCAD_MCP_ROOT")) {
    return canonicalizeExistingDir(process.env.MMCAD_MCP_ROOT, "MMCAD_MCP_ROOT");
  }
  return null;
}

function resolveWritePath(mcpRoot, rawPath, rejectRootItself = true) {
  if (typeof rawPath !== "string" || !rawPath.trim()) {
    throw new Error("missing or empty 'path'");
  }
  if (mcpRoot) {
    return resolveConfinedPath(mcpRoot, rawPath, {
      allowNonexistent: true,
      allowCwdRelative: false,
      rejectRootItself,
    });
  }
  return rawPath;
}

async function writeExportsAtomic(items) {
  if (items.length === 0) return;
  const seenTargets = new Set();
  const targetExists = [];
  for (const { rawPath, resolvedPath } of items) {
    const parent = dirname(resolvedPath);
    let pmeta;
    try {
      pmeta = await stat(parent);
    } catch (err) {
      throw new Error(`${rawPath}: ${err instanceof Error ? err.message : String(err)}`);
    }
    if (!pmeta.isDirectory()) {
      throw new Error(`${rawPath}: parent path is not a directory`);
    }
    let exists = false;
    try {
      const tmeta = await lstat(resolvedPath);
      if (tmeta.isDirectory()) {
        throw new Error(`${rawPath}: Is a directory`);
      }
      exists = true;
    } catch (err) {
      if (err && err.code === "ENOENT") {
        exists = false;
      } else {
        throw err instanceof Error ? err : new Error(`${rawPath}: ${String(err)}`);
      }
    }
    if (seenTargets.has(resolvedPath)) {
      throw new Error(`duplicate output target '${rawPath}'`);
    }
    seenTargets.add(resolvedPath);
    targetExists.push(exists);
  }

  const pid = process.pid;
  const seq = tempWriteSeq++;
  const staged = [];
  for (let i = 0; i < items.length; i++) {
    const { rawPath, resolvedPath, bytes } = items[i];
    const tmpPath = join(dirname(resolvedPath), `.mmcad_tmp_${pid}_${seq}_${i}`);
    let fh = null;
    try {
      fh = await open(tmpPath, "wx");
      await fh.writeFile(bytes);
      await fh.close();
      fh = null;
      staged.push(tmpPath);
    } catch (err) {
      if (fh) {
        try {
          await fh.close();
        } catch {}
        try {
          await unlink(tmpPath);
        } catch {}
      }
      for (const s of staged) {
        try {
          await unlink(s);
        } catch {}
      }
      throw new Error(`${rawPath}: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  const backups = [];
  const committedNew = [];
  for (let i = 0; i < items.length; i++) {
    const { rawPath, resolvedPath } = items[i];
    try {
      if (targetExists[i]) {
        const bakPath = join(dirname(resolvedPath), `.mmcad_bak_${pid}_${seq}_${i}`);
        await rename(resolvedPath, bakPath);
        backups.push({ orig: resolvedPath, bak: bakPath });
      }
      await rename(staged[i], resolvedPath);
      if (!targetExists[i]) {
        committedNew.push(resolvedPath);
      }
    } catch (err) {
      for (let j = i; j < staged.length; j++) {
        try {
          await unlink(staged[j]);
        } catch {}
      }
      for (let j = committedNew.length - 1; j >= 0; j--) {
        try {
          await unlink(committedNew[j]);
        } catch {}
      }
      for (let j = backups.length - 1; j >= 0; j--) {
        try {
          await rename(backups[j].bak, backups[j].orig);
        } catch {}
      }
      throw new Error(`${rawPath}: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  for (const { bak } of backups) {
    try {
      await unlink(bak);
    } catch {}
  }
}

function parseRenderSize(val, fallback) {
  if (val === undefined || val === null) {
    return Math.min(MAX_ACTUAL_RENDER_SIZE, Math.max(MIN_ACTUAL_RENDER_SIZE, fallback));
  }
  if (!Number.isInteger(val) || val <= 0 || val > MAX_RENDER_SIZE) {
    throw new Error(`'size' must be an integer between 1 and ${MAX_RENDER_SIZE}`);
  }
  return Math.min(MAX_ACTUAL_RENDER_SIZE, Math.max(MIN_ACTUAL_RENDER_SIZE, val));
}

function parseUnit(val, fallback) {
  if (val === undefined || val === null) return fallback;
  if (typeof val !== "string") throw new Error("'unit' must be a string");
  const u = val.trim().toLowerCase();
  const norm = u === "millimeter" || u === "millimeters" ? "mm" : u === "centimeter" || u === "centimeters" ? "cm" : u === "meter" || u === "meters" ? "m" : u === "inch" || u === "inches" ? "in" : u;
  if (!SUPPORTED_UNITS.has(norm)) {
    throw new Error(`unknown unit '${val}' (expected mm, cm, m, or in)`);
  }
  return norm;
}

function parseView(val, fallback) {
  if (val === undefined || val === null) return fallback;
  if (typeof val !== "string") throw new Error("'view' must be a string");
  const v = val.trim().toLowerCase();
  if (!SUPPORTED_VIEWS.has(v)) {
    throw new Error(`unknown view '${val}' (expected quad, iso, front, right, top, back, left, or bottom)`);
  }
  return v;
}

function parseObservedFromSession(session, obs) {
  const fp = session.fingerprints();
  const partHashes = fp && fp.parts ? fp.parts : {};
  const parts = new Map();
  const lines = String(obs.text || "").split("\n");
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    if (line.startsWith("- ")) {
      const colon = line.indexOf(": ");
      if (colon > 2) {
        const name = line.slice(2, colon);
        let summary = line;
        if (i + 1 < lines.length && lines[i + 1].startsWith("  tags: ")) {
          summary += "\n" + lines[i + 1];
          i++;
        }
        parts.set(name, { hash: partHashes[name] || "", summary });
      }
    }
  }
  return {
    unit: obs.unit || "mm",
    sceneHash: (fp && fp.scene) || "",
    warningsKey: JSON.stringify(obs.warnings || []),
    parts,
  };
}

function formatUnchangedLine(unchanged) {
  if (unchanged.length <= 8) {
    return `unchanged: ${unchanged.join(", ")}`;
  }
  return `unchanged: ${unchanged.length} parts`;
}

function formatDeltaObservation(obs, prev, curr, full, isInspect, elapsedMs) {
  if (!prev || full || curr.unit !== prev.unit) {
    return obs.text.replace("[0.00ms]", `[${elapsedMs.toFixed(2)}ms]`);
  }
  const added = [];
  const modified = [];
  const unchanged = [];
  const removed = [];
  for (const [name, entry] of curr.parts.entries()) {
    if (!prev.parts.has(name)) {
      added.push(name);
    } else if (prev.parts.get(name).hash !== entry.hash) {
      modified.push(name);
    } else {
      unchanged.push(name);
    }
  }
  for (const name of prev.parts.keys()) {
    if (!curr.parts.has(name)) {
      removed.push(name);
    }
  }

  const sceneMetaChanged = curr.sceneHash !== prev.sceneHash || curr.warningsKey !== prev.warningsKey;
  if (sceneMetaChanged && added.length === 0 && modified.length === 0 && removed.length === 0) {
    let out = obs.text.replace("[0.00ms]", `[${elapsedMs.toFixed(2)}ms]`);
    if (curr.sceneHash !== prev.sceneHash && !obs.diff && !isInspect) {
      out += "\ndiff: scene metadata updated";
    }
    return out;
  }

  const queryLines = String(obs.text || "")
    .split("\n")
    .filter((l) => l.startsWith("query: "));

  if (isInspect && added.length === 0 && modified.length === 0 && removed.length === 0) {
    const lines = [];
    if (curr.parts.size === 0) {
      lines.push(`OK [${elapsedMs.toFixed(2)}ms] parts=0 unit=${curr.unit} (empty)`);
    } else if (unchanged.length <= 8) {
      lines.push(`OK [${elapsedMs.toFixed(2)}ms] parts=${curr.parts.size} unit=${curr.unit} (unchanged: ${unchanged.join(", ")})`);
    } else {
      lines.push(`OK [${elapsedMs.toFixed(2)}ms] parts=${curr.parts.size} unit=${curr.unit} (unchanged: ${unchanged.length} parts)`);
    }
    if (Array.isArray(obs.warnings) && obs.warnings.length > 0) {
      lines.push(`WARN: ${obs.warnings.join(" | ")}`);
    }
    for (const q of queryLines) lines.push(q);
    return lines.join("\n");
  }

  if (unchanged.length === 0 && removed.length === 0) {
    return obs.text.replace("[0.00ms]", `[${elapsedMs.toFixed(2)}ms]`);
  }

  const lines = [
    `OK [${elapsedMs.toFixed(2)}ms] parts=${curr.parts.size} unit=${curr.unit} (delta: +${added.length} ~${modified.length} -${removed.length} =${unchanged.length})`,
  ];
  for (const [name, entry] of curr.parts.entries()) {
    if (added.includes(name) || modified.includes(name)) {
      lines.push(entry.summary);
    }
  }
  if (unchanged.length > 0) {
    lines.push(formatUnchangedLine(unchanged));
  }
  if (obs.diff) {
    lines.push(`diff: ${obs.diff}`);
  } else if (added.length > 0 || modified.length > 0 || removed.length > 0) {
    const d = [];
    for (const n of added) d.push(`+${n}`);
    for (const n of modified) d.push(`${n}: updated`);
    for (const n of removed) d.push(`-${n}`);
    lines.push(`diff: ${d.join("; ")}`);
  }
  if (Array.isArray(obs.warnings) && obs.warnings.length > 0) {
    lines.push(`WARN: ${obs.warnings.join(" | ")}`);
  }
  for (const q of queryLines) lines.push(q);
  return lines.join("\n");
}

function parseSingleExportSpec(mcpRoot, item, defaults) {
  let rawPath;
  let part = defaults.part;
  let unit = defaults.unit;
  let scene = defaults.scene;
  let size = defaults.size;
  let view = defaults.view;

  if (typeof item === "string") {
    rawPath = item;
  } else if (item && typeof item === "object" && !Array.isArray(item)) {
    if (typeof item.path !== "string" || !item.path.trim()) {
      throw new Error("export object requires non-empty 'path' string");
    }
    rawPath = item.path;
    if (item.part !== undefined && item.part !== null) {
      if (typeof item.part !== "string" || !item.part.trim()) {
        throw new Error("export 'part' must be a non-empty string");
      }
      part = item.part;
    }
    unit = parseUnit(item.unit, defaults.unit);
    if (item.scene !== undefined && item.scene !== null) {
      if (typeof item.scene !== "boolean") throw new Error("export 'scene' must be a boolean");
      scene = item.scene;
    }
    size = parseRenderSize(item.size, defaults.size);
    view = parseView(item.view, defaults.view);
  } else {
    throw new Error("each export entry must be a path string or object");
  }

  if (!rawPath.trim()) {
    throw new Error("export 'path' must not be empty");
  }
  const resolvedPath = resolveWritePath(mcpRoot, rawPath, true);
  const ext = extname(rawPath).replace(/^\./, "").toLowerCase();
  if (!SUPPORTED_EXPORT_EXTS.has(ext)) {
    throw new Error(
      `unsupported export format '.${ext}' for '${rawPath}' (expected glb, 3mf, step, stp, stl, obj, png, or svg)`
    );
  }
  return { rawPath, resolvedPath, ext, part, unit, scene, size, view };
}

function parseEvalExports(mcpRoot, args) {
  const targetVal =
    args?.export !== undefined && args?.export !== null
      ? args.export
      : args?.out !== undefined && args?.out !== null
        ? args.out
        : null;
  if (targetVal === null) return [];

  const defaults = {
    part: typeof args.part === "string" && args.part.trim() ? args.part : "",
    unit: parseUnit(args.unit, null),
    scene: Boolean(args.scene),
    size: parseRenderSize(args.size, 512),
    view: parseView(args.view, "quad"),
  };

  let specs;
  if (Array.isArray(targetVal)) {
    if (targetVal.length === 0) throw new Error("'export' array must not be empty");
    specs = targetVal.map((item) => parseSingleExportSpec(mcpRoot, item, defaults));
  } else {
    specs = [parseSingleExportSpec(mcpRoot, targetVal, defaults)];
  }

  const seen = new Map();
  for (const sp of specs) {
    const key = sp.resolvedPath.replace(/\\/g, "/").toLowerCase();
    if (seen.has(key)) {
      throw new Error(`case-insensitive output path collision: '${seen.get(key)}' and '${sp.rawPath}'`);
    }
    seen.set(key, sp.rawPath);
  }
  return specs;
}

function exportBytesWithUnit(session, ext, { part = "", unit = null, size = 512, scene = false, view = "quad" }) {
  let prevUnit = null;
  let activeUnit = session.inspect().unit || "mm";
  if (unit) {
    prevUnit = activeUnit;
    activeUnit = session.setUnit(unit);
  }
  try {
    const bytes = session.exportBytes(ext, { part, size, scene, view });
    return { bytes, activeUnit };
  } finally {
    if (prevUnit) session.setUnit(prevUnit);
  }
}

function previewVariantSlug(spec) {
  const trimmed = String(spec).trim();
  const entries = [];
  let start = 0;
  let depth = 0;
  let quote = null;
  for (let i = 0; i <= trimmed.length; i++) {
    const ch = i < trimmed.length ? trimmed[i] : ";";
    if (quote) {
      if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'") quote = ch;
    else if (ch === "(" || ch === "[") depth++;
    else if (ch === ")" || ch === "]") depth--;
    else if (ch === ";" && depth === 0) {
      const part = trimmed.slice(start, i).trim();
      start = i + 1;
      if (!part) continue;
      const eq = part.indexOf("=");
      if (eq < 0) return null;
      const k = part.slice(0, eq).trim();
      const v = part.slice(eq + 1).trim();
      if (!k || !v) return null;
      let s = `${k}-`;
      let lastUs = false;
      for (const c of v) {
        if (/[a-zA-Z0-9.\-_]/.test(c)) {
          s += c;
          lastUs = c === "_";
        } else if (!lastUs) {
          s += "_";
          lastUs = true;
        }
      }
      while (s.endsWith("_")) s = s.slice(0, -1);
      entries.push(s);
    }
  }
  return entries.length > 0 ? entries.join("_") : null;
}

async function handleToolCall(engine, state, name, args) {
  const { session, mcpRoot } = state;
  try {
    if (name === "eval") {
      if (typeof args?.code !== "string") {
        return errResponse("ERR: missing 'code' string");
      }
      const strict = args.strict === undefined ? true : Boolean(args.strict);
      const full = Boolean(args.full);
      const inline = Boolean(args.inline);

      if (args.variants !== undefined && args.variants !== null) {
        if (!Array.isArray(args.variants) || args.variants.length === 0) {
          return errResponse("ERR: 'variants' must be a non-empty array of 'k=v;...' strings");
        }
        const vspecs = [];
        for (const item of args.variants) {
          const vspec =
            typeof item === "string"
              ? item
              : item && typeof item === "object"
                ? Object.entries(item)
                    .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
                    .join(";")
                : null;
          if (!vspec) {
            return errResponse("ERR: each variant must be a 'k=v;...' string or object");
          }
          vspecs.push(vspec);
        }
        const rawOutDir = typeof args.out_dir === "string" ? args.out_dir : null;
        let resolvedOutDir = null;
        if (rawOutDir !== null) {
          resolvedOutDir = resolveWritePath(mcpRoot, rawOutDir, false);
          const seen = new Map();
          for (const vspec of vspecs) {
            const slug = previewVariantSlug(vspec);
            if (!slug) continue;
            const p = join(resolvedOutDir, `part__${slug}.glb`);
            if (mcpRoot) {
              resolveConfinedPath(mcpRoot, p, {
                allowNonexistent: true,
                allowCwdRelative: false,
                rejectRootItself: true,
              });
            }
            const key = p.replace(/\\/g, "/").toLowerCase();
            if (seen.has(key)) {
              return errResponse(`ERR: case-insensitive output path collision: '${seen.get(key)}' and '${p}'`);
            }
            seen.set(key, p);
          }
          await mkdir(resolvedOutDir, { recursive: true });
        }
        const isScene = Boolean(args.scene);
        const lines = [];
        let passed = 0;
        let failed = 0;
        let hasOk = false;
        const t0 = performance.now();
        session.tx("checkpoint", "__mcp_var_orig");
        try {
          for (const vspec of vspecs) {
            session.tx("rollback", "__mcp_var_orig");
            try {
              const obs = await evalWithDemandLoads(
                session,
                () => session.evalVariant(args.code, vspec, { strict }),
                { noFs: false, canonRoot: mcpRoot, allowCwdRelative: false }
              );
              let outNote = "";
              if (resolvedOutDir) {
                const slug = obs.slug || vspec.replace(/[^a-zA-Z0-9._-]+/g, "_");
                const fname = `part__${slug}.glb`;
                const p = join(resolvedOutDir, fname);
                const dispPath = join(rawOutDir, fname);
                const bytes = session.exportBytes("glb", { scene: isScene });
                await writeExportsAtomic([{ rawPath: dispPath, resolvedPath: p, bytes }]);
                outNote = ` out=${dispPath}`;
              }
              const names = Object.keys(obs.parts || {});
              const lastName = obs.last_part || (names.length > 0 ? names[names.length - 1] : null);
              const inv = lastName ? obs.parts[lastName] : null;
              passed++;
              if (inv) {
                const openS = Array.isArray(inv.open_at)
                  ? ` open_at=[${inv.open_at.map((x) => x.toFixed(3)).join(",")}]`
                  : "";
                lines.push(
                  `- ${vspec}: OK V=${inv.verts} F=${inv.faces} WT=${inv.watertight ? "ok" : "BAD"} NM=${inv.non_manifold_edges} B=${inv.boundary_edges} g=${inv.genus} vol=${inv.volume.toFixed(3)} size=[${inv.size.map((x) => x.toFixed(2)).join(",")}]${openS}${outNote}`
                );
              } else {
                lines.push(`- ${vspec}: OK parts=${names.length}${outNote}`);
              }
              session.tx("checkpoint", "__mcp_var_last_ok");
              hasOk = true;
            } catch (err) {
              failed++;
              const msg = err instanceof Error ? err.message : String(err);
              lines.push(`- ${vspec}: FAIL ${msg}`);
            }
          }
        } finally {
          session.tx("rollback", hasOk ? "__mcp_var_last_ok" : "__mcp_var_orig");
        }
        if (hasOk) {
          state.lastObserved = null;
        }
        const ms = performance.now() - t0;
        lines.unshift(`VARIANTS [${ms.toFixed(2)}ms] total=${vspecs.length} passed=${passed} failed=${failed}`);
        return [failed > 0, [textBlock(lines.join("\n"))]];
      }

      const exportSpecs = parseEvalExports(mcpRoot, args);
      const inlineSize = parseRenderSize(args.size, 256);
      const inlineView = parseView(args.view, "quad");
      const inlineScene = Boolean(args.scene);
      const inlinePart = typeof args.part === "string" && args.part.trim() ? args.part : "";

      const t0 = performance.now();
      let obs;
      try {
        obs = await evalWithDemandLoads(
          session,
          () => session.eval(args.code, { strict }),
          { noFs: false, canonRoot: mcpRoot, allowCwdRelative: false }
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        return errResponse(`ERR: ${msg}`);
      }

      const prepared = [];
      try {
        for (const sp of exportSpecs) {
          const { bytes } = exportBytesWithUnit(session, sp.ext, {
            part: sp.part,
            unit: sp.unit,
            size: sp.size,
            scene: sp.scene,
            view: sp.view,
          });
          prepared.push({ sp, bytes });
        }

        let inlinePng = null;
        if (inline) {
          const existingPng = prepared.find((p) => p.sp.ext === "png");
          if (existingPng) {
            inlinePng = existingPng.bytes;
          } else {
            inlinePng = session.exportBytes("png", {
              part: inlinePart,
              size: inlineSize,
              scene: inlineScene,
              view: inlineView,
            });
          }
        }

        await writeExportsAtomic(
          prepared.map(({ sp, bytes }) => ({
            rawPath: sp.rawPath,
            resolvedPath: sp.resolvedPath,
            bytes,
          }))
        );
        const exportedNotes = prepared.map(({ sp, bytes }) => `${sp.rawPath} (${bytes.length}B)`);

        const ms = performance.now() - t0;
        const curr = parseObservedFromSession(session, obs);
        let text = formatDeltaObservation(obs, state.lastObserved, curr, full, false, ms);
        if (exportedNotes.length > 0) {
          text += `\nexported: ${exportedNotes.join(", ")}`;
        }
        state.lastObserved = curr;

        const content = [textBlock(text)];
        if (inlinePng) content.push(pngImageBlock(inlinePng));
        return [false, content];
      } catch (err) {
        try {
          session.tx("undo");
        } catch {}
        return errResponse(`ERR: ${err instanceof Error ? err.message : String(err)}`);
      }
    }
    if (name === "inspect") {
      if (typeof args?.topic === "string" && args.topic.length > 0) {
        const trimmedTopic = args.topic.trim();
        try {
          if (typeof engine.exports.mmcad_spec_lookup === "function") {
            engine._withUtf8(trimmedTopic, (ptr, len) => {
              engine.exports.mmcad_spec_lookup(ptr, len, 0);
            });
            return [false, [textBlock(engine._readResultString())]];
          }
          return [false, [textBlock(engine.spec({ topic: trimmedTopic }))]];
        } catch (err) {
          return errResponse(`ERR: ${err instanceof Error ? err.message : String(err)}`);
        }
      }
      const inline = Boolean(args?.inline);
      const inlineSize = parseRenderSize(args?.size, 256);
      const inlineView = parseView(args?.view, "quad");
      const isScene = Boolean(args?.scene);
      const part = typeof args?.part === "string" ? args.part : "";

      let text;
      if (args?.print_check) {
        const minWall = typeof args.min_wall === "number" ? args.min_wall : 0.8;
        const maxOverhang = typeof args.max_overhang === "number" ? args.max_overhang : 45.0;
        const bed = args.bed ?? null;
        let prevUnit = null;
        if (typeof args.unit === "string") {
          prevUnit = session.inspect().unit || "mm";
          session.setUnit(args.unit);
        }
        try {
          const rep = session.printCheck({ part, minWall, maxOverhang, bed });
          text = rep.summary || JSON.stringify(rep);
        } finally {
          if (prevUnit) session.setUnit(prevUnit);
        }
      } else {
        const full = Boolean(args?.full);
        const obs = session.inspect();
        const curr = parseObservedFromSession(session, obs);
        text = formatDeltaObservation(obs, state.lastObserved, curr, full, true, 0.0);
        state.lastObserved = curr;
      }

      const content = [textBlock(text)];
      if (inline) {
        const bytes = session.exportBytes("png", {
          part,
          size: inlineSize,
          scene: isScene,
          view: inlineView,
        });
        content.push(pngImageBlock(bytes));
      }
      return [false, content];
    }
    if (name === "tx") {
      if (typeof args?.action !== "string" || !args.action.trim()) {
        return errResponse("ERR: missing or empty 'action' string");
      }
      let tag = "default";
      if (args.tag !== undefined && args.tag !== null) {
        if (typeof args.tag !== "string" || !args.tag.trim()) {
          return errResponse("ERR: 'tag' must be a non-empty string");
        }
        tag = args.tag;
      }
      const msg = session.tx(args.action, tag);
      if (args.action === "reset") {
        state.lastObserved = null;
      } else if (args.action === "rollback" || args.action === "undo") {
        state.lastObserved = parseObservedFromSession(session, session.inspect());
      }
      return [false, [textBlock(msg)]];
    }
    if (name === "export") {
      const inline = Boolean(args?.inline);
      let rawPath = null;
      if (args?.path !== undefined && args?.path !== null) {
        if (typeof args.path !== "string" || !args.path.trim()) {
          return errResponse("ERR: missing or empty 'path'");
        }
        rawPath = args.path;
      }
      const part = typeof args?.part === "string" ? args.part : "";
      const isScene = Boolean(args?.scene);
      const view = parseView(args?.view, "quad");
      const unit = parseUnit(args?.unit, null);

      if (rawPath === null) {
        if (!inline) {
          return errResponse("ERR: missing or empty 'path'");
        }
        const sz = parseRenderSize(args?.size, 256);
        const t0 = performance.now();
        const bytes = session.exportBytes("png", { part, size: sz, scene: isScene, view });
        const ms = performance.now() - t0;
        const scope = isScene ? "scene" : view;
        return [
          false,
          [
            textBlock(`OK rendered ${sz}x${sz} ${scope} inline preview (${bytes.length} bytes) [${ms.toFixed(2)}ms]`),
            pngImageBlock(bytes),
          ],
        ];
      }

      const resolvedPath = resolveWritePath(mcpRoot, rawPath, true);
      const ext = extname(rawPath).replace(/^\./, "").toLowerCase();
      const t0 = performance.now();

      if (ext === "png") {
        const sz = parseRenderSize(args?.size, 512);
        const bytes = session.exportBytes("png", { part, size: sz, scene: isScene, view });
        await writeExportsAtomic([{ rawPath, resolvedPath, bytes }]);
        const ms = performance.now() - t0;
        const scope = isScene ? "scene" : view;
        const content = [textBlock(`OK rendered ${sz}x${sz} ${scope} preview '${rawPath}' [${ms.toFixed(2)}ms]`)];
        if (inline) content.push(pngImageBlock(bytes));
        return [false, content];
      }

      const targetExt = !ext && isScene ? "glb" : ext;
      const { bytes, activeUnit } = exportBytesWithUnit(session, targetExt, {
        part,
        unit,
        size: 256,
        scene: isScene,
        view,
      });
      let inlinePng = null;
      if (inline) {
        const sz = parseRenderSize(args?.size, 256);
        inlinePng = session.exportBytes("png", { part, size: sz, scene: isScene, view });
      }
      await writeExportsAtomic([{ rawPath, resolvedPath, bytes }]);

      let msg;
      if (targetExt === "svg") {
        msg = `OK drew engineering blueprint '${rawPath}'`;
      } else if (isScene && targetExt === "glb") {
        const obs = session.inspect();
        const partCount = Object.keys(obs.parts || {}).length;
        msg = `OK exported multi-node scene '${rawPath}' unit=${activeUnit} (${bytes.length} bytes, parts=${partCount})`;
      } else {
        const inv = session.invariants(isScene ? "" : part, { scene: isScene });
        const scope = isScene ? "scene " : "";
        msg = `OK exported ${scope}'${rawPath}' unit=${activeUnit} V=${inv.verts} F=${inv.faces} WT=${inv.watertight} NM=${inv.non_manifold_edges} vol=${Number(inv.volume).toFixed(3)}`;
      }
      const content = [textBlock(msg)];
      if (inlinePng) content.push(pngImageBlock(inlinePng));
      return [false, content];
    }
    return errResponse(`ERR: unknown tool '${name}'`);
  } catch (err) {
    return errResponse(`ERR: ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function runServer() {
  const mcpRoot = parseStartupRoot();
  const engine = await loadMmcad();
  const specPipe = engine.spec({ dialect: "pipe", gbnf: false });
  const tools = buildToolsSchema(specPipe);
  const state = {
    session: engine.createSession(),
    mcpRoot,
    lastObserved: null,
  };

  const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\n");
  const handleLine = async (rawBuf) => {
    const trimmed = rawBuf.toString("utf-8").trim();
    if (!trimmed) return;

    let req;
    try {
      req = JSON.parse(trimmed);
    } catch (err) {
      send({
        jsonrpc: "2.0",
        id: null,
        error: { code: -32700, message: `parse error: ${err.message}` },
      });
      return;
    }

    if (req.id === undefined) return;
    const { id, method } = req;

    if (method === "initialize") {
      send({
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion: "2024-11-05",
          capabilities: { tools: {} },
          serverInfo: { name: "mmcad-mcp", version: VERSION },
        },
      });
    } else if (method === "ping") {
      send({ jsonrpc: "2.0", id, result: {} });
    } else if (method === "tools/list") {
      send({ id, jsonrpc: "2.0", result: { tools } });
    } else if (method === "tools/call") {
      const name = req.params?.name ?? "";
      const args = req.params?.arguments ?? {};
      const [isError, content] = await handleToolCall(engine, state, name, args);
      send({
        jsonrpc: "2.0",
        id,
        result: {
          content,
          isError,
        },
      });
    } else {
      send({
        jsonrpc: "2.0",
        id,
        error: { code: -32601, message: `method not found: ${method}` },
      });
    }
  };

  let chunks = [];
  let frameBytes = 0;
  let overflow = false;
  for await (const chunk of process.stdin) {
    let buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    let start = 0;
    while (start < buf.length) {
      const nl = buf.indexOf(0x0a, start);
      const end = nl >= 0 ? nl : buf.length;
      const part = buf.subarray(start, end);
      if (!overflow) {
        if (frameBytes + part.length > MAX_MCP_FRAME_BYTES) {
          overflow = true;
          chunks = [];
          frameBytes = 0;
        } else if (part.length > 0) {
          chunks.push(part);
          frameBytes += part.length;
        }
      }
      if (nl >= 0) {
        if (overflow) {
          send({
            jsonrpc: "2.0",
            id: null,
            error: {
              code: -32600,
              message: `JSON-RPC frame exceeds maximum size (${MAX_MCP_FRAME_BYTES} bytes)`,
            },
          });
        } else {
          await handleLine(chunks.length === 1 ? chunks[0] : Buffer.concat(chunks, frameBytes));
        }
        chunks = [];
        frameBytes = 0;
        overflow = false;
        start = nl + 1;
      } else {
        start = buf.length;
      }
    }
  }
  if (overflow) {
    send({
      jsonrpc: "2.0",
      id: null,
      error: {
        code: -32600,
        message: `JSON-RPC frame exceeds maximum size (${MAX_MCP_FRAME_BYTES} bytes)`,
      },
    });
  } else if (frameBytes > 0) {
    await handleLine(chunks.length === 1 ? chunks[0] : Buffer.concat(chunks, frameBytes));
  }
  state.session.free();
}

runServer().catch((err) => {
  process.stderr.write(`ERR: ${err instanceof Error ? err.message : String(err)}\n`);
  process.exit(1);
});

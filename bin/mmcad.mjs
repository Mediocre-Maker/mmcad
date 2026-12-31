#!/usr/bin/env node
/**
 * mmcad CLI — cross-platform pure-WASM headless 3D polyhedral modeling engine.
 * Supports: eval, render, draw, spec, mcp, version, --help
 */

import { mkdir, readFile, stat, writeFile } from "node:fs/promises";
import { basename, extname, join } from "node:path";
import { performance } from "node:perf_hooks";
import { loadMmcad } from "../lib/index.mjs";

const VERSION = "0.4.1";
const MAX_SCRIPT_BYTES = 4 * 1024 * 1024;

function printHelp() {
  process.stdout.write(
    `mmcad ${VERSION} (WASM) — pure-Rust headless 3D polyhedral modeling engine for AI agents\n\n` +
      `USAGE:\n` +
      `  mmcad eval [--dialect pipe|compact] [--strict|--no-strict] [--unit mm|cm|m|in] [--variant 'k=v;...']... [--out-dir DIR] [--print-check] [--min-wall MM] [--max-overhang DEG] [--bed WxDxH] [--scene] [--quantize] [--json] [--out path.(glb|obj|stl|3mf|step)] [--render preview.png] [--draw blueprint.svg] [--view quad|iso|front|right|top|back|left|bottom] [file|-]\n` +
      `  mmcad render [--size 512] [--view NAME] [--scene] --out preview.png [file|-]\n` +
      `  mmcad draw [--scene] --out blueprint.svg [file|-]\n` +
      `  mmcad spec [<op>] [--topic NAME] [--dialect pipe|compact] [--gbnf]\n` +
      `  mmcad mcp\n` +
      `  mmcad --version\n`
  );
}

async function readStdin() {
  const chunks = [];
  let total = 0;
  for await (const chunk of process.stdin) {
    const buf = typeof chunk === "string" ? Buffer.from(chunk) : chunk;
    total += buf.length;
    if (total > MAX_SCRIPT_BYTES) {
      throw new Error(`stdin script exceeds max size (${MAX_SCRIPT_BYTES} bytes)`);
    }
    chunks.push(buf);
  }
  return Buffer.concat(chunks).toString("utf-8");
}

async function readScriptFile(path) {
  if (!path.trim()) {
    throw new Error("script file path must not be empty");
  }
  const st = await stat(path);
  if (st.isFile() && st.size > MAX_SCRIPT_BYTES) {
    throw new Error(`script file '${path}' exceeds max size (${MAX_SCRIPT_BYTES} bytes)`);
  }
  return readFile(path, "utf-8");
}

function normPathCi(p) {
  const raw = String(p).replace(/\\/g, "/");
  const segs = [];
  for (const seg of raw.split("/")) {
    if (!seg || seg === ".") continue;
    if (seg === "..") {
      if (segs.length > 0 && segs[segs.length - 1] !== "..") {
        segs.pop();
        continue;
      }
    }
    segs.push(seg);
  }
  const prefix = raw.startsWith("/") ? "/" : "";
  return (prefix + segs.join("/")).toLowerCase();
}

function checkPathCollisionsCi(paths) {
  const seen = new Map();
  for (const p of paths) {
    const key = normPathCi(p);
    if (seen.has(key)) {
      return `case-insensitive output path collision: '${seen.get(key)}' and '${p}'`;
    }
    seen.set(key, p);
  }
  return null;
}

function parseAtCoords(msg) {
  const m = /at=\(([^,\)]+),([^,\)]+),([^\)]+)\)/.exec(msg);
  if (!m) return null;
  const pts = [Number(m[1]), Number(m[2]), Number(m[3])];
  return pts.every(Number.isFinite) ? pts : null;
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

async function main() {
  const args = process.argv.slice(2);
  if (args.length === 0 || args[0] === "-h" || args[0] === "--help" || args[0] === "help") {
    printHelp();
    return;
  }

  const cmd = args[0];
  if (cmd === "version" || cmd === "--version" || cmd === "-V") {
    process.stdout.write(`mmcad ${VERSION}\n`);
    return;
  }

  if (cmd === "mcp") {
    await import("./mmcad-mcp.mjs");
    return;
  }

  const engine = await loadMmcad();

  if (cmd === "spec") {
    let dialect = "pipe";
    let gbnf = false;
    let topic = null;
    let symbol = null;
    for (let i = 1; i < args.length; i++) {
      if ((args[i] === "--dialect" || args[i] === "-d") && i + 1 < args.length) {
        dialect = args[++i];
      } else if ((args[i] === "--topic" || args[i] === "-t") && i + 1 < args.length) {
        topic = args[++i];
      } else if (args[i] === "--gbnf") {
        gbnf = true;
      } else if (!args[i].startsWith("-") && !symbol && !topic) {
        symbol = args[i];
      }
    }
    try {
      process.stdout.write(engine.spec({ dialect, gbnf, topic, symbol }) + "\n");
    } catch (err) {
      process.stderr.write(`ERR: ${err instanceof Error ? err.message : String(err)}\n`);
      process.exit(1);
    }
    return;
  }

  if (cmd !== "eval" && cmd !== "render" && cmd !== "draw") {
    process.stderr.write(`ERR: unknown subcommand '${cmd}'. Run 'mmcad --help'.\n`);
    process.exit(2);
  }

  let dialect = "pipe";
  let strict = true;
  let asJson = false;
  let cliUnit = null;
  let printCheckFlag = false;
  let minWall = 0.8;
  let maxOverhang = 45.0;
  let bedSpec = null;
  let outPath = null;
  let renderPath = null;
  let drawPath = null;
  let renderSize = 512;
  let renderView = "quad";
  let exportScene = false;
  let quantize = false;
  let inFile = null;
  const variants = [];
  let outDir = null;

  for (let i = 1; i < args.length; i++) {
    const a = args[i];
    if (a === "--dialect" || a === "-d") {
      dialect = args[++i];
    } else if (a === "--unit" || a === "-u") {
      cliUnit = args[++i];
      if (!cliUnit) {
        process.stderr.write("ERR: --unit requires value (mm|cm|m|in)\n");
        process.exit(2);
      }
    } else if (a === "--print-check") {
      printCheckFlag = true;
    } else if (a === "--min-wall") {
      minWall = Number(args[++i]);
      if (!Number.isFinite(minWall) || minWall <= 0) {
        process.stderr.write("ERR: --min-wall must be a finite positive number (mm)\n");
        process.exit(2);
      }
    } else if (a === "--max-overhang") {
      maxOverhang = Number(args[++i]);
      if (!Number.isFinite(maxOverhang) || maxOverhang <= 0 || maxOverhang >= 90) {
        process.stderr.write("ERR: --max-overhang must be between 0 and 90 degrees\n");
        process.exit(2);
      }
    } else if (a === "--bed") {
      bedSpec = args[++i];
      if (!bedSpec) {
        process.stderr.write("ERR: --bed requires WxDxH in mm\n");
        process.exit(2);
      }
    } else if (a === "--out" || a === "-o") {
      const p = args[++i];
      if (!p || !p.trim()) {
        process.stderr.write("ERR: --out path must not be empty\n");
        process.exit(1);
      }
      if (cmd === "render") renderPath = p;
      else if (cmd === "draw") drawPath = p;
      else outPath = p;
    } else if (a === "--render") {
      renderPath = args[++i];
      if (!renderPath || !renderPath.trim()) {
        process.stderr.write("ERR: --render path must not be empty\n");
        process.exit(1);
      }
    } else if (a === "--draw") {
      drawPath = args[++i];
      if (!drawPath || !drawPath.trim()) {
        process.stderr.write("ERR: --draw path must not be empty\n");
        process.exit(1);
      }
    } else if (a === "--size") {
      renderSize = Number.parseInt(args[++i], 10) || 512;
    } else if (a === "--view") {
      renderView = args[++i];
    } else if (a === "--scene") {
      exportScene = true;
    } else if (a === "--quantize") {
      quantize = true;
    } else if (a === "--variant") {
      const v = args[++i];
      if (!v) {
        process.stderr.write("ERR: --variant requires 'k=v;...'\n");
        process.exit(1);
      }
      variants.push(v);
    } else if (a === "--out-dir") {
      outDir = args[++i];
      if (!outDir || !outDir.trim()) {
        process.stderr.write("ERR: --out-dir requires directory path\n");
        process.exit(1);
      }
    } else if (a === "--strict") {
      strict = true;
    } else if (a === "--no-strict") {
      strict = false;
    } else if (a === "--json") {
      asJson = true;
    } else {
      inFile = a;
    }
  }

  const src = !inFile || inFile === "-" ? await readStdin() : await readScriptFile(inFile);
  if (variants.length === 0) {
    const colErr = checkPathCollisionsCi([outPath, renderPath, drawPath].filter(Boolean));
    if (colErr) {
      if (asJson) {
        process.stdout.write(JSON.stringify({ ok: false, exit_code: 1, error: colErr }) + "\n");
      } else {
        process.stderr.write(`ERR: ${colErr}\n`);
      }
      process.exit(1);
    }
  }
  if (variants.length > 0) {
    if (dialect !== "pipe") {
      process.stderr.write("ERR: --variant is only supported for the 'pipe' dialect\n");
      process.exit(1);
    }
    if (!outDir && variants.length > 1 && outPath) {
      process.stderr.write("ERR: multiple --variant flags require --out-dir <dir> instead of single --out <file>\n");
      process.exit(1);
    }
    const stem = inFile && inFile !== "-" ? basename(inFile, extname(inFile)) : "part";
    const ext = outPath ? extname(outPath).replace(/^\./, "").toLowerCase() || "glb" : "glb";
    if (outDir) {
      const planned = [];
      for (const vspec of variants) {
        const slug = previewVariantSlug(vspec);
        if (slug) planned.push(join(outDir, `${stem}__${slug}.${ext}`));
      }
      const colErr = checkPathCollisionsCi(planned);
      if (colErr) {
        if (asJson) {
          process.stdout.write(JSON.stringify({ ok: false, exit_code: 1, error: colErr }) + "\n");
        } else {
          process.stderr.write(`ERR: ${colErr}\n`);
        }
        process.exit(1);
      }
    }
    if (outDir) await mkdir(outDir, { recursive: true });
    const parseOpenAt = (msg) => {
      const m = /open_at=\[([^,\]]+),([^,\]]+),([^\]]+)\]/.exec(msg);
      if (!m) return null;
      const pts = [Number(m[1]), Number(m[2]), Number(m[3])];
      return pts.every(Number.isFinite) ? pts : null;
    };
    const rows = [];
    const lines = [];
    let passed = 0;
    let failed = 0;
    let overallCode = 0;
    let reportUnit = cliUnit || "mm";
    const t0 = performance.now();
    for (const vspec of variants) {
      const s = engine.createSession();
      try {
        if (cliUnit) s.setUnit(cliUnit);
        const obs = s.evalVariant(src, vspec, { strict });
        if (cliUnit) {
          const normalized = s.setUnit(cliUnit);
          obs.unit = normalized;
          reportUnit = normalized;
        } else if (obs.unit) {
          reportUnit = obs.unit;
        }
        const names = Object.keys(obs.parts || {});
        if (names.length === 0) {
          if (overallCode === 0) overallCode = 2;
          failed++;
          rows.push({ variant: vspec, ok: false, exit_code: 2, error: "0 exported parts" });
          lines.push(`- ${vspec}: FAIL(2) 0 exported parts`);
          continue;
        }
        const slug = obs.slug || vspec.replace(/[^a-zA-Z0-9._-]+/g, "_");
        let outFile = null;
        if (outDir) {
          outFile = join(outDir, `${stem}__${slug}.${ext}`);
        } else if (outPath) {
          outFile = outPath;
        }
        if (outFile) {
          const bytes = s.exportBytes(ext, { size: renderSize, scene: exportScene, view: renderView, quantize });
          await writeFile(outFile, bytes);
        }
        const lastName = obs.last_part || names[names.length - 1];
        const inv = obs.parts[lastName];
        passed++;
        const openAt = inv && Array.isArray(inv.open_at) ? inv.open_at : null;
        rows.push({
          variant: vspec,
          ok: true,
          exit_code: 0,
          ...(inv ? { v: inv.verts, f: inv.faces, wt: inv.watertight, nm: inv.non_manifold_edges, b: inv.boundary_edges, g: inv.genus, vol: Number(inv.volume.toFixed(3)), size: inv.size.map((x) => Number(x.toFixed(3))), ...(openAt ? { open_at: openAt } : {}) } : {}),
          ...(outFile ? { out: outFile } : {}),
        });
        const openTail = openAt ? ` open_at=[${openAt.map((x) => x.toFixed(3)).join(",")}]` : "";
        const sizeTail = inv ? ` size=[${inv.size.map((x) => x.toFixed(2)).join(",")}]` : "";
        lines.push(`- ${vspec}: OK${inv ? ` part=${lastName} V=${inv.verts} F=${inv.faces} WT=${inv.watertight ? "ok" : "BAD"} NM=${inv.non_manifold_edges} B=${inv.boundary_edges} g=${inv.genus} vol=${inv.volume.toFixed(3)}${sizeTail}${openTail}` : ""}${outFile ? ` out=${outFile}` : ""}`);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        const lower = msg.toLowerCase();
        const isAssert = lower.includes("assertion failed");
        const isInv = isAssert || lower.includes("invariant violation on ") || lower.includes("authoring trap [");
        const code = isInv ? 2 : 1;
        if (code === 1 || overallCode === 0) overallCode = code;
        failed++;
        const openAt = parseOpenAt(msg);
        const at = isAssert ? parseAtCoords(msg) : null;
        rows.push({
          variant: vspec,
          ok: false,
          exit_code: code,
          ...(isAssert ? { code: "assertion_failed" } : {}),
          ...(openAt ? { open_at: openAt } : {}),
          ...(at ? { at } : {}),
          error: msg,
        });
        lines.push(`- ${vspec}: FAIL(${code}) ${msg}`);
      } finally {
        s.free();
      }
    }
    const ms = Number((performance.now() - t0).toFixed(2));
    if (asJson) {
      process.stdout.write(JSON.stringify({ ok: overallCode === 0, exit_code: overallCode, unit: reportUnit, total: variants.length, passed, failed, elapsed_ms: ms, variants: rows }) + "\n");
    } else {
      process.stdout.write(`VARIANTS [${ms.toFixed(2)}ms] total=${variants.length} passed=${passed} failed=${failed} unit=${reportUnit}\n${lines.join("\n")}\n`);
    }
    if (overallCode !== 0) process.exit(overallCode);
    return;
  }
  const session = engine.createSession();
  const t0 = performance.now();
  try {
    if (cliUnit) {
      session.setUnit(cliUnit);
    }
    const obs = session.eval(src, { dialect, strict });
    if (cliUnit) {
      const normalized = session.setUnit(cliUnit);
      if (obs.unit && obs.unit !== normalized) {
        obs.text = obs.text.replace(`unit=${obs.unit}`, `unit=${normalized}`);
        obs.unit = normalized;
      }
    }
    const ms = performance.now() - t0;
    obs.elapsed_ms = Number(ms.toFixed(2));
    obs.text = obs.text.replace("[0.00ms]", `[${ms.toFixed(2)}ms]`);

    if (outPath) {
      const ext = extname(outPath).replace(/^\./, "").toLowerCase();
      const bytes = session.exportBytes(ext, { size: renderSize, scene: exportScene, view: renderView, quantize });
      await writeFile(outPath, bytes);
    }
    if (renderPath) {
      const bytes = session.exportBytes("png", { size: renderSize, scene: exportScene, view: renderView });
      await writeFile(renderPath, bytes);
    }
    if (drawPath) {
      const bytes = session.exportBytes("svg", { scene: exportScene });
      await writeFile(drawPath, bytes);
    }

    let dfmReport = null;
    let dfmSummary = null;
    if (printCheckFlag) {
      const rawDfm = session.printCheck({ minWall, maxOverhang, bed: bedSpec });
      const { summary, ...rest } = rawDfm;
      dfmReport = rest;
      dfmSummary = summary;
    }

    if (asJson) {
      if (dfmReport) {
        process.stdout.write(
          JSON.stringify({ ...obs, ok: obs.ok && dfmReport.pass, print_check: dfmReport }) + "\n"
        );
      } else {
        process.stdout.write(JSON.stringify(obs) + "\n");
      }
    } else {
      process.stdout.write(obs.text + "\n");
      if (dfmSummary) {
        process.stdout.write(dfmSummary + "\n");
      }
    }
    if (strict && !obs.ok) {
      process.exit(3);
    }
    if (dfmReport && !dfmReport.pass) {
      process.exit(4);
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const lower = msg.toLowerCase();
    const isAssert = lower.includes("assertion failed");
    const isInv = isAssert || lower.includes("invariant violation on ");
    const code = isInv ? 2 : 1;
    const at = isAssert ? parseAtCoords(msg) : null;
    if (asJson) {
      process.stdout.write(
        JSON.stringify({
          ok: false,
          exit_code: code,
          ...(isAssert ? { code: "assertion_failed" } : {}),
          ...(at ? { at } : {}),
          error: msg,
        }) + "\n"
      );
    } else {
      process.stderr.write(`ERR: ${msg}\n`);
    }
    process.exit(code);
  } finally {
    session.free();
  }
}

main().catch((err) => {
  process.stderr.write(`ERR: ${err instanceof Error ? err.message : String(err)}\n`);
  process.exit(1);
});

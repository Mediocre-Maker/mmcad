#!/usr/bin/env node
/**
 * mmcad CLI — cross-platform pure-WASM headless 3D polyhedral modeling engine.
 * Supports: eval, render, draw, spec, mcp, version, --help
 */

import { createReadStream } from "node:fs";
import { mkdir, readFile, stat, writeFile } from "node:fs/promises";
import { basename, extname, join, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { loadMmcad } from "../lib/index.mjs";
import { canonicalizeExistingDir, extractScriptLoadPaths, resolveConfinedPath } from "../lib/sandbox.mjs";

const VERSION = "0.4.1";
const MAX_SCRIPT_BYTES = 4 * 1024 * 1024;
const MAX_ASSET_BYTES = 32 * 1024 * 1024;
const CLI_COMMANDS = ["eval", "render", "draw", "spec", "mcp", "version"];

async function preloadReferencedAssets(session, src, { noFs = false, allowImportDir = null } = {}) {
  const blocked = new Map();
  if (noFs) {
    return blocked;
  }
  const refs = extractScriptLoadPaths(src);
  for (const rawPath of refs) {
    let full;
    if (allowImportDir) {
      try {
        full = resolveConfinedPath(allowImportDir, rawPath, {
          allowNonexistent: false,
          allowCwdRelative: true,
          rejectRootItself: true,
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (!err || err.code !== "ENOENT") {
          blocked.set(rawPath, msg);
        }
        continue;
      }
    } else {
      full = resolve(process.cwd(), rawPath);
    }
    try {
      const st = await stat(full);
      if (!st.isFile() || st.size > MAX_ASSET_BYTES) continue;
      const bytes = await readFile(full);
      session.insertAsset(rawPath, bytes);
    } catch {
      // Leave missing/unreadable assets for Rust to emit canonical error & exit code 1.
    }
  }
  return blocked;
}

function rewriteSandboxLoadError(msg, src, { noFs = false, blocked = null } = {}) {
  if (noFs) {
    const m = /filesystem import disabled in sandboxed mode; upload '([^']+)'/.exec(msg);
    if (m) {
      return `filesystem access disabled by --no-fs: cannot load '${m[1]}'`;
    }
    for (const rawPath of extractScriptLoadPaths(src)) {
      if (msg.includes(rawPath)) {
        return `filesystem access disabled by --no-fs: cannot load '${rawPath}'`;
      }
    }
  }
  if (blocked && blocked.size > 0) {
    for (const [rawPath, reason] of blocked.entries()) {
      if (msg.includes(rawPath)) {
        return reason;
      }
    }
  }
  return msg;
}

process.stdout.on("error", (err) => {
  if (err && err.code === "EPIPE") process.exit(0);
});

function exitCliError(code, msg, asJson) {
  process.stderr.write(`ERR: ${msg}\n`);
  if (asJson) {
    process.stdout.write(JSON.stringify({ ok: false, exit_code: code, error: msg }) + "\n");
  }
  process.exit(code);
}

function printHelp(asJson = false) {
  if (asJson) {
    process.stdout.write(
      JSON.stringify({
        ok: true,
        exit_code: 0,
        tool: "mmcad",
        version: VERSION,
        runtime: "wasm",
        commands: CLI_COMMANDS,
      }) + "\n"
    );
    return;
  }
  process.stdout.write(
    `mmcad ${VERSION} (WASM) — pure-Rust headless 3D polyhedral modeling engine for AI agents\n\n` +
      `USAGE:\n` +
      `  mmcad eval [--dialect pipe|compact] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--unit mm|cm|m|in] [--variant 'k=v;...']... [--out-dir DIR] [--print-check] [--min-wall MM] [--max-overhang DEG] [--bed WxDxH] [--scene] [--quantize] [--json] [--out path.(glb|obj|stl|3mf|step)] [--render preview.png] [--draw blueprint.svg] [--view quad|iso|front|right|top|back|left|bottom] [file|-]\n` +
      `  mmcad render [--no-fs] [--allow-import-dir DIR] [--size 512] [--view NAME] [--scene] --out preview.png [file|-]\n` +
      `  mmcad draw [--no-fs] [--allow-import-dir DIR] [--scene] --out blueprint.svg [file|-]\n` +
      `  mmcad spec [<op>] [--topic NAME] [--dialect pipe|compact] [--gbnf]\n` +
      `  mmcad mcp [--root DIR]\n` +
      `  mmcad --version\n`
  );
}

async function readBoundedStream(stream, label) {
  const chunks = [];
  let total = 0;
  try {
    for await (const chunk of stream) {
      const buf = typeof chunk === "string" ? Buffer.from(chunk) : chunk;
      total += buf.length;
      if (total > MAX_SCRIPT_BYTES) {
        if (typeof stream.destroy === "function") stream.destroy();
        throw new Error(`${label} exceeds max size (${MAX_SCRIPT_BYTES} bytes)`);
      }
      chunks.push(buf);
    }
  } catch (err) {
    if (typeof stream.destroy === "function" && !stream.destroyed) stream.destroy();
    throw err;
  }
  return Buffer.concat(chunks).toString("utf-8");
}

async function readStdin() {
  return readBoundedStream(process.stdin, "stdin script");
}

async function readScriptFile(path) {
  if (!path.trim()) {
    throw new Error("script file path must not be empty");
  }
  const stream = createReadStream(path);
  return readBoundedStream(stream, `script file '${path}'`);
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

const TOP_ARGS = process.argv.slice(2);
const TOP_AS_JSON = TOP_ARGS.includes("--json");

async function main() {
  const args = TOP_ARGS;
  let asJson = TOP_AS_JSON;
  if (args.length === 0 || args[0] === "-h" || args[0] === "--help" || args[0] === "help") {
    printHelp(asJson);
    return;
  }

  const cmd = args[0];
  if (cmd === "mcp") {
    await import("./mmcad-mcp.mjs");
    return;
  }

  if (args.slice(1).some((a) => a === "-h" || a === "--help")) {
    printHelp(asJson);
    return;
  }

  if (cmd === "version" || cmd === "--version" || cmd === "-V") {
    process.stdout.write(
      asJson
        ? JSON.stringify({ ok: true, exit_code: 0, tool: "mmcad", version: VERSION, license: "MIT" }) + "\n"
        : `mmcad ${VERSION}\n`
    );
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
      } else if (args[i] === "--json") {
        asJson = true;
      } else if (!args[i].startsWith("-") && !symbol && !topic) {
        symbol = args[i];
      }
    }
    try {
      const text = engine.spec({ dialect, gbnf, topic, symbol });
      process.stdout.write(
        asJson
          ? JSON.stringify({ ok: true, exit_code: 0, dialect, gbnf, spec: text }) + "\n"
          : text + "\n"
      );
    } catch (err) {
      exitCliError(1, err instanceof Error ? err.message : String(err), asJson);
    }
    return;
  }

  if (cmd !== "eval" && cmd !== "render" && cmd !== "draw") {
    exitCliError(1, `unknown subcommand '${cmd}'. Run 'mmcad --help'.`, asJson);
  }

  let dialect = "pipe";
  let strict = true;
  let noFs = false;
  let allowImportDir = null;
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
      if (!cliUnit || cliUnit.startsWith("-")) {
        exitCliError(1, "--unit requires value (mm|cm|m|in)", asJson);
      }
    } else if (a === "--print-check") {
      printCheckFlag = true;
    } else if (a === "--min-wall") {
      minWall = Number(args[++i]);
      if (!Number.isFinite(minWall) || minWall <= 0) {
        exitCliError(1, "--min-wall must be a finite positive number (mm)", asJson);
      }
    } else if (a === "--max-overhang") {
      maxOverhang = Number(args[++i]);
      if (!Number.isFinite(maxOverhang) || maxOverhang <= 0 || maxOverhang >= 90) {
        exitCliError(1, "--max-overhang must be between 0 and 90 degrees", asJson);
      }
    } else if (a === "--bed") {
      bedSpec = args[++i];
      if (!bedSpec || bedSpec.startsWith("-")) {
        exitCliError(1, "--bed requires WxDxH in mm", asJson);
      }
    } else if (a === "--out" || a === "-o") {
      const p = args[++i];
      if (!p || !p.trim()) {
        exitCliError(1, "--out path must not be empty", asJson);
      }
      if (cmd === "render") renderPath = p;
      else if (cmd === "draw") drawPath = p;
      else outPath = p;
    } else if (a === "--render") {
      renderPath = args[++i];
      if (!renderPath || !renderPath.trim()) {
        exitCliError(1, "--render path must not be empty", asJson);
      }
    } else if (a === "--draw") {
      drawPath = args[++i];
      if (!drawPath || !drawPath.trim()) {
        exitCliError(1, "--draw path must not be empty", asJson);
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
        exitCliError(1, "--variant requires 'k=v;...'", asJson);
      }
      variants.push(v);
    } else if (a === "--out-dir") {
      outDir = args[++i];
      if (!outDir || !outDir.trim()) {
        exitCliError(1, "--out-dir requires directory path", asJson);
      }
    } else if (a === "--strict") {
      strict = true;
    } else if (a === "--no-strict") {
      strict = false;
    } else if (a === "--no-fs") {
      noFs = true;
    } else if (a.startsWith("--no-fs=")) {
      exitCliError(1, "--no-fs does not take a value", asJson);
    } else if (a === "--allow-import-dir" || a.startsWith("--allow-import-dir=")) {
      if (allowImportDir !== null) {
        exitCliError(1, "duplicate --allow-import-dir flag", asJson);
      }
      const rawDir = a.startsWith("--allow-import-dir=") ? a.slice("--allow-import-dir=".length) : args[++i];
      if (!rawDir || !rawDir.trim()) {
        exitCliError(1, "--allow-import-dir requires existing directory path", asJson);
      }
      try {
        allowImportDir = canonicalizeExistingDir(rawDir, "--allow-import-dir");
      } catch (err) {
        exitCliError(1, err instanceof Error ? err.message : String(err), asJson);
      }
    } else if (a === "--json") {
      asJson = true;
    } else {
      inFile = a;
    }
  }

  if (cmd === "render" && !renderPath) {
    exitCliError(1, "render requires --out <preview.png>", asJson);
  }
  if (cmd === "draw" && !drawPath) {
    exitCliError(1, "draw requires --out <blueprint.svg>", asJson);
  }

  let src;
  try {
    src = !inFile || inFile === "-" ? await readStdin() : await readScriptFile(inFile);
  } catch (err) {
    exitCliError(1, err instanceof Error ? err.message : String(err), asJson);
  }
  if (variants.length === 0) {
    const colErr = checkPathCollisionsCi([outPath, renderPath, drawPath].filter(Boolean));
    if (colErr) {
      exitCliError(1, colErr, asJson);
    }
  }
  if (variants.length > 0) {
    if (dialect !== "pipe") {
      exitCliError(1, "--variant is only supported for the 'pipe' dialect", asJson);
    }
    if (!outDir && variants.length > 1 && outPath) {
      exitCliError(1, "multiple --variant flags require --out-dir <dir> instead of single --out <file>", asJson);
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
        exitCliError(1, colErr, asJson);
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
      let blocked = null;
      try {
        blocked = await preloadReferencedAssets(s, src, { noFs, allowImportDir });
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
        const rawMsg = err instanceof Error ? err.message : String(err);
        const msg = rewriteSandboxLoadError(rawMsg, src, { noFs, blocked });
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
  let blocked = null;
  try {
    blocked = await preloadReferencedAssets(session, src, { noFs, allowImportDir });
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

    const partNames = Object.keys(obs.parts || {});
    if ((strict || cmd === "render" || cmd === "draw") && partNames.length === 0) {
      const msg = "evaluation produced 0 exported parts (parts=0)";
      if (asJson) {
        process.stdout.write(
          JSON.stringify({
            ...obs,
            ok: false,
            exit_code: 2,
            error: msg,
            violations: [{ severity: "error", code: "empty_export", message: msg }],
          }) + "\n"
        );
      } else {
        process.stdout.write(obs.text + "\n");
        process.stderr.write(`ERR [empty_export]: ${msg}\n`);
      }
      process.exit(2);
    }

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

    const strictFail = strict && !obs.ok;
    const dfmFail = Boolean(dfmReport && !dfmReport.pass);
    const gateFail = strictFail || dfmFail;
    const exitCode = gateFail ? 2 : 0;
    if (asJson) {
      if (dfmReport) {
        const errMsg = dfmFail
          ? (dfmReport.errors || []).map((e) => e.message).join("; ") || "DFM gate failed"
          : strictFail
          ? "strict evaluation failed"
          : undefined;
        process.stdout.write(
          JSON.stringify({
            ...obs,
            ok: !gateFail,
            exit_code: exitCode,
            ...(errMsg ? { error: errMsg } : {}),
            print_check: dfmReport,
          }) + "\n"
        );
      } else {
        process.stdout.write(
          JSON.stringify({
            ...obs,
            ok: !gateFail,
            exit_code: exitCode,
            ...(gateFail ? { error: "strict evaluation failed" } : {}),
          }) + "\n"
        );
      }
    } else {
      process.stdout.write(obs.text + "\n");
      if (dfmSummary) {
        process.stdout.write(dfmSummary + "\n");
      }
    }
    if (exitCode !== 0) {
      process.exit(exitCode);
    }
  } catch (err) {
    const rawMsg = err instanceof Error ? err.message : String(err);
    const msg = rewriteSandboxLoadError(rawMsg, src, { noFs, blocked });
    const lower = msg.toLowerCase();
    const isAssert = lower.includes("assertion failed");
    const isInv = isAssert || lower.includes("invariant violation on ") || lower.includes("authoring trap [");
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
  exitCliError(1, err instanceof Error ? err.message : String(err), TOP_AS_JSON);
});

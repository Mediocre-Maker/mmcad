#!/usr/bin/env node
/**
 * forma-3d CLI — cross-platform pure-WASM headless 3D polyhedral modeling engine.
 * Supports: eval, render, draw, spec, mcp, version, --help
 */

import { readFile, writeFile } from "node:fs/promises";
import { extname } from "node:path";
import { performance } from "node:perf_hooks";
import { loadForma } from "../lib/index.mjs";

const VERSION = "0.4.1";

function printHelp() {
  process.stdout.write(
    `forma ${VERSION} (WASM) — pure-Rust headless 3D polyhedral modeling engine for AI agents\n\n` +
      `USAGE:\n` +
      `  forma-3d eval [--dialect pipe|compact] [--strict|--no-strict] [--unit mm|cm|m|in] [--print-check] [--min-wall MM] [--max-overhang DEG] [--bed WxDxH] [--scene] [--quantize] [--json] [--out path.(glb|obj|stl|3mf|step)] [--render preview.png] [--draw blueprint.svg] [--view quad|iso|front|right|top|back|left|bottom] [file|-]\n` +
      `  forma-3d render [--size 512] [--view NAME] [--scene] --out preview.png [file|-]\n` +
      `  forma-3d draw [--scene] --out blueprint.svg [file|-]\n` +
      `  forma-3d spec [--dialect pipe|compact] [--gbnf]\n` +
      `  forma-3d mcp\n` +
      `  forma-3d --version\n`
  );
}

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
  }
  return Buffer.concat(chunks).toString("utf-8");
}

async function main() {
  const args = process.argv.slice(2);
  if (args.length === 0 || args[0] === "-h" || args[0] === "--help" || args[0] === "help") {
    printHelp();
    return;
  }

  const cmd = args[0];
  if (cmd === "version" || cmd === "--version" || cmd === "-V") {
    process.stdout.write(`forma ${VERSION}\n`);
    return;
  }

  if (cmd === "mcp") {
    await import("./forma-mcp.mjs");
    return;
  }

  const engine = await loadForma();

  if (cmd === "spec") {
    let dialect = "pipe";
    let gbnf = false;
    for (let i = 1; i < args.length; i++) {
      if ((args[i] === "--dialect" || args[i] === "-d") && i + 1 < args.length) {
        dialect = args[++i];
      } else if (args[i] === "--gbnf") {
        gbnf = true;
      }
    }
    process.stdout.write(engine.spec({ dialect, gbnf }) + "\n");
    return;
  }

  if (cmd !== "eval" && cmd !== "render" && cmd !== "draw") {
    process.stderr.write(`ERR: unknown subcommand '${cmd}'. Run 'forma-3d --help'.\n`);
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
      if (cmd === "render") renderPath = p;
      else if (cmd === "draw") drawPath = p;
      else outPath = p;
    } else if (a === "--render") {
      renderPath = args[++i];
    } else if (a === "--draw") {
      drawPath = args[++i];
    } else if (a === "--size") {
      renderSize = Number.parseInt(args[++i], 10) || 512;
    } else if (a === "--view") {
      renderView = args[++i];
    } else if (a === "--scene") {
      exportScene = true;
    } else if (a === "--quantize") {
      quantize = true;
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

  const src = !inFile || inFile === "-" ? await readStdin() : await readFile(inFile, "utf-8");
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
    if (asJson) {
      process.stdout.write(JSON.stringify({ ok: false, error: msg }) + "\n");
    } else {
      process.stderr.write(`ERR: ${msg}\n`);
    }
    process.exit(1);
  } finally {
    session.free();
  }
}

main().catch((err) => {
  process.stderr.write(`ERR: ${err instanceof Error ? err.message : String(err)}\n`);
  process.exit(1);
});

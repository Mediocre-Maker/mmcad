#!/usr/bin/env node
/**
 * forma-3d-mcp — Thin, minimal-schema stdio JSON-RPC 2.0 MCP server (4 tools, 789 o200k tokens).
 * Powered by Forma's bundled pure-Rust WebAssembly engine (zero external dependencies).
 */

import { createInterface } from "node:readline";
import { mkdir, writeFile } from "node:fs/promises";
import { extname, join } from "node:path";
import { performance } from "node:perf_hooks";
import { loadForma } from "../lib/index.mjs";

const VERSION = "0.4.1";

function buildToolsSchema(specPipe) {
  return [
    {
      description: specPipe,
      inputSchema: {
        properties: {
          code: { type: "string" },
          strict: { type: "boolean" },
          variants: { items: { type: "string" }, type: "array" },
        },
        required: ["code"],
        type: "object",
      },
      name: "eval",
    },
    {
      description: "Invariants/print_check/topic",
      inputSchema: {
        properties: {
          print_check: { type: "boolean" },
          topic: { type: "string" },
        },
        type: "object",
      },
      name: "inspect",
    },
    {
      description: "checkpoint|rollback|undo|reset",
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
      description: "Export glb|step|3mf|stl|obj|svg|png",
      inputSchema: {
        properties: {
          part: { type: "string" },
          path: { type: "string" },
          scene: { type: "boolean" },
          size: { type: "integer" },
          unit: { type: "string" },
        },
        required: ["path"],
        type: "object",
      },
      name: "export",
    },
  ];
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

async function handleToolCall(engine, session, name, args) {
  try {
    if (name === "eval") {
      if (typeof args?.code !== "string") {
        return [true, "ERR: missing 'code' string"];
      }
      const t0 = performance.now();
      const strict = args.strict === undefined ? true : Boolean(args.strict);
      if (args.variants !== undefined && args.variants !== null) {
        if (!Array.isArray(args.variants) || args.variants.length === 0) {
          return [true, "ERR: 'variants' must be a non-empty array of 'k=v;...' strings"];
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
            return [true, "ERR: each variant must be a 'k=v;...' string or object"];
          }
          vspecs.push(vspec);
        }
        const outDir = typeof args.out_dir === "string" ? args.out_dir : null;
        if (outDir) {
          const seen = new Map();
          for (const vspec of vspecs) {
            const slug = previewVariantSlug(vspec);
            if (!slug) continue;
            const p = join(outDir, `part__${slug}.glb`);
            const key = p.replace(/\\/g, "/").toLowerCase();
            if (seen.has(key)) {
              return [true, `ERR: case-insensitive output path collision: '${seen.get(key)}' and '${p}'`];
            }
            seen.set(key, p);
          }
          await mkdir(outDir, { recursive: true });
        }
        const isScene = Boolean(args.scene);
        const lines = [];
        let passed = 0;
        let failed = 0;
        let hasOk = false;
        session.tx("checkpoint", "__mcp_var_orig");
        try {
          for (const vspec of vspecs) {
            session.tx("rollback", "__mcp_var_orig");
            try {
              const obs = session.evalVariant(args.code, vspec, { strict });
              let outNote = "";
              if (outDir) {
                const slug = obs.slug || vspec.replace(/[^a-zA-Z0-9._-]+/g, "_");
                const p = join(outDir, `part__${slug}.glb`);
                const bytes = session.exportBytes("glb", { scene: isScene });
                await writeFile(p, bytes);
                outNote = ` out=${p}`;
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
              lines.push(`- ${vspec}: FAIL ${err instanceof Error ? err.message : String(err)}`);
            }
          }
        } finally {
          session.tx("rollback", hasOk ? "__mcp_var_last_ok" : "__mcp_var_orig");
        }
        const ms = performance.now() - t0;
        lines.unshift(`VARIANTS [${ms.toFixed(2)}ms] total=${vspecs.length} passed=${passed} failed=${failed}`);
        return [failed > 0, lines.join("\n")];
      }
      const obs = session.eval(args.code, { strict });
      const ms = performance.now() - t0;
      const text = obs.text.replace("[0.00ms]", `[${ms.toFixed(2)}ms]`);
      return [false, text];
    }
    if (name === "inspect") {
      if (typeof args?.topic === "string" && args.topic.trim()) {
        return [false, engine.spec({ topic: args.topic.trim() })];
      }
      if (args?.print_check) {
        const part = typeof args.part === "string" ? args.part : "";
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
          return [false, rep.summary || JSON.stringify(rep)];
        } finally {
          if (prevUnit) session.setUnit(prevUnit);
        }
      }
      const obs = session.inspect();
      return [false, obs.text];
    }
    if (name === "tx") {
      const action = typeof args?.action === "string" ? args.action : "";
      const tag = typeof args?.tag === "string" ? args.tag : "default";
      const msg = session.tx(action, tag);
      return [false, msg];
    }
    if (name === "export") {
      if (typeof args?.path !== "string") {
        return [true, "ERR: missing 'path'"];
      }
      const p = args.path;
      const part = typeof args.part === "string" ? args.part : "";
      const ext = extname(p).replace(/^\./, "").toLowerCase();
      const size = Number.isInteger(args.size) ? args.size : 512;
      const scene = Boolean(args.scene);
      const view = typeof args.view === "string" ? args.view : "quad";
      const t0 = performance.now();
      let prevUnit = null;
      let activeUnit = session.inspect().unit || "mm";
      if (typeof args.unit === "string") {
        prevUnit = activeUnit;
        activeUnit = session.setUnit(args.unit);
      }
      let bytes;
      try {
        bytes = session.exportBytes(ext, { part, size, scene, view });
      } finally {
        if (prevUnit) session.setUnit(prevUnit);
      }
      await writeFile(p, bytes);
      const ms = performance.now() - t0;
      if (ext === "png") {
        const scope = scene ? "scene" : view;
        return [false, `OK rendered ${size}x${size} ${scope} preview '${p}' [${ms.toFixed(2)}ms]`];
      }
      if (ext === "svg") {
        return [false, `OK drew engineering blueprint '${p}' [${ms.toFixed(2)}ms]`];
      }
      if (scene) {
        const obs = session.inspect();
        const partCount = Object.keys(obs.parts || {}).length;
        return [
          false,
          `OK exported multi-node scene '${p}' unit=${activeUnit} (${bytes.length} bytes, parts=${partCount})`,
        ];
      }
      const inv = session.invariants(part);
      return [
        false,
        `OK exported '${p}' unit=${activeUnit} V=${inv.verts} F=${inv.faces} WT=${inv.watertight} NM=${inv.non_manifold_edges} vol=${Number(inv.volume).toFixed(3)}`,
      ];
    }
    return [true, `ERR: unknown tool '${name}'`];
  } catch (err) {
    return [true, `ERR: ${err instanceof Error ? err.message : String(err)}`];
  }
}

async function runServer() {
  const engine = await loadForma();
  const specPipe = engine.spec({ dialect: "pipe", gbnf: false });
  const tools = buildToolsSchema(specPipe);
  const session = engine.createSession();

  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\n");

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;

    let req;
    try {
      req = JSON.parse(trimmed);
    } catch (err) {
      send({
        jsonrpc: "2.0",
        id: null,
        error: { code: -32700, message: `parse error: ${err.message}` },
      });
      continue;
    }

    if (req.id === undefined) continue;
    const { id, method } = req;

    if (method === "initialize") {
      send({
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion: "2024-11-05",
          capabilities: { tools: {} },
          serverInfo: { name: "forma-mcp", version: VERSION },
        },
      });
    } else if (method === "ping") {
      send({ jsonrpc: "2.0", id, result: {} });
    } else if (method === "tools/list") {
      send({ id, jsonrpc: "2.0", result: { tools } });
    } else if (method === "tools/call") {
      const name = req.params?.name ?? "";
      const args = req.params?.arguments ?? {};
      const [isError, text] = await handleToolCall(engine, session, name, args);
      send({
        jsonrpc: "2.0",
        id,
        result: {
          content: [{ type: "text", text }],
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
  }
  session.free();
}

runServer().catch((err) => {
  process.stderr.write(`ERR: ${err instanceof Error ? err.message : String(err)}\n`);
  process.exit(1);
});

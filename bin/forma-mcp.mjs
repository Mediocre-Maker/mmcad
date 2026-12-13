#!/usr/bin/env node
/**
 * forma-3d-mcp — Thin, minimal-schema stdio JSON-RPC 2.0 MCP server (4 tools, 789 o200k tokens).
 * Powered by Forma's bundled pure-Rust WebAssembly engine (zero external dependencies).
 */

import { createInterface } from "node:readline";
import { writeFile } from "node:fs/promises";
import { extname } from "node:path";
import { performance } from "node:perf_hooks";
import { loadForma } from "../lib/index.mjs";

const VERSION = "0.4.1";

function buildToolsSchema(specPipe) {
  return [
    {
      description: `Eval Forma-Pipe; returns bbox/vol/WT diff.\n${specPipe}`,
      inputSchema: {
        properties: {
          code: { type: "string" },
          strict: { type: "boolean" },
        },
        required: ["code"],
        type: "object",
      },
      name: "eval",
    },
    {
      description: "Scene invariants, DFM print_check, or spec topic.",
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
      description: "Snapshot: checkpoint|rollback|undo|reset.",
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
      description: "Export .glb/.step/.3mf/.stl/.obj/.svg/.png.",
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

async function handleToolCall(session, name, args) {
  try {
    if (name === "eval") {
      if (typeof args?.code !== "string") {
        return [true, "ERR: missing 'code' string"];
      }
      const t0 = performance.now();
      const strict = args.strict === undefined ? true : Boolean(args.strict);
      const obs = session.eval(args.code, { strict });
      const ms = performance.now() - t0;
      const text = obs.text.replace("[0.00ms]", `[${ms.toFixed(2)}ms]`);
      return [false, text];
    }
    if (name === "inspect") {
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
      const [isError, text] = await handleToolCall(session, name, args);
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

import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { mkdtempSync, readFileSync, statSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { loadMmcad, evalPipe, exportMesh, printCheck, renderPng, drawSvg, getSpec } from "../lib/index.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, "..");
const tmp = mkdtempSync(join(tmpdir(), "mmcad-npm-test-"));

try {
  // 1. JS / WASM ESM Library API
  const specPipe = await getSpec();
  assert.ok(specPipe.includes("Mmcad-Pipe") && specPipe.includes("gear(") && specPipe.includes("def "), "specPipe contains Mmcad-Pipe, def, and gear");
  const gbnf = await getSpec({ gbnf: true });
  assert.ok(/root\s+::=/.test(gbnf) && gbnf.includes('"gear"') && gbnf.includes("def-stmt"), "gbnf contains root, def-stmt, and gear");

  const gearDslCode = `
def bolt_pts(n, r) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), 0) for i in range(n)]
_cut = cyl(1.2, 12.0)
g = gear(16, module=1.5, h=clamp(7 % 5 + 2, 1, 6), pressure_angle=20, bore=4.0, backlash=0.06, z0=0)
  | cut(_cut, at=bolt_pts(4, 7.5))
`;
  const gearObs = await evalPipe(gearDslCode, { strict: true });
  assert.equal(gearObs.ok, true);
  assert.deepEqual(Object.keys(gearObs.parts), ["g"]);
  assert.equal(gearObs.parts.g.genus, 5);

  const flangeCode = `
flange = box(4, 2, 0.4)
  | mat("brushed_steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | cut(cyl(0.5, 1.0))
  | cut(cyl(0.25, 1.0), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
section(flange, 0.0)
`;
  const obs = await evalPipe(flangeCode, { strict: true });
  assert.equal(obs.ok, true);
  assert.ok(obs.text.includes("WT=ok") && obs.text.includes("NM=0"), obs.text);

  for (const fmt of ["glb", "step", "3mf", "stl", "obj"]) {
    const bytes = await exportMesh(flangeCode, fmt, { strict: true });
    assert.ok(bytes instanceof Uint8Array && bytes.length > 100, `export ${fmt} non-empty`);
  }
  const tmfMm = Buffer.from(await exportMesh("b = box(20, 10, 5)", "3mf")).toString("utf8");
  assert.ok(tmfMm.includes('unit="millimeter"'), "WASM 3MF defaults to millimeter");
  const stepMm = Buffer.from(await exportMesh("b = box(20, 10, 5)", "step")).toString("utf8");
  assert.ok(stepMm.includes("SI_UNIT(.MILLI.,.METRE.)"), "WASM STEP defaults to millimeter");
  const tmfIn = Buffer.from(await exportMesh("b = box(2, 1, 0.5)", "3mf", { unit: "in" })).toString("utf8");
  assert.ok(tmfIn.includes('unit="inch"'), "WASM 3MF unit override inch");
  const stepIn = Buffer.from(await exportMesh("b = box(2, 1, 0.5)", "step", { unit: "in" })).toString("utf8");
  assert.ok(stepIn.includes("CONVERSION_BASED_UNIT('INCH'"), "WASM STEP unit override inch");

  const dfmOk = await printCheck("b = box(20, 20, 10, z0=0)", { bed: "256x256x256" });
  assert.equal(dfmOk.pass, true);
  assert.equal(dfmOk.bed_fit, true);
  const dfmThin = await printCheck("b = box(20, 20, 0.5, z0=0)");
  assert.equal(dfmThin.pass, false);
  assert.equal(dfmThin.min_wall_ok, false);
  const png = await renderPng(flangeCode, 256, { strict: true });
  assert.equal(png[0], 0x89);
  assert.equal(png[1], 0x50); // PNG signature
  const svg = await drawSvg(flangeCode, { strict: true });
  assert.ok(svg.includes("<svg") && svg.includes("MMCAD"), "valid SVG blueprint");

  // Stateful session + tx checkpoint/rollback
  const engine = await loadMmcad();
  const s = engine.createSession();
  s.eval("a = box(2, 2, 2)", { strict: true });
  assert.ok(s.tx("checkpoint", "v1").includes("OK checkpoint"));
  s.eval("b = cyl(0.5, 4)", { strict: true });
  assert.ok(s.inspect().text.includes("parts=2"));
  assert.ok(s.tx("rollback", "v1").includes("parts=1"));
  s.free();
  console.log("PASS 1/4: JS/WASM ESM API (GLB/STEP/3MF/STL/OBJ/PNG/SVG + stateful tx)");

  // 2. CLI bin/mmcad.mjs
  const cli = join(ROOT, "bin", "mmcad.mjs");
  const ver = execFileSync(process.execPath, [cli, "--version"], { encoding: "utf-8" }).trim();
  assert.ok(ver.startsWith("mmcad 0.4"), ver);

  const cliGlb = join(tmp, "cli.glb");
  const cliPng = join(tmp, "cli.png");
  const cliSvg = join(tmp, "cli.svg");
  const cliOut = execFileSync(
    process.execPath,
    [cli, "eval", "--strict", "--out", cliGlb, "--render", cliPng, "--draw", cliSvg],
    { input: flangeCode, encoding: "utf-8" }
  );
  assert.ok(cliOut.includes("WT=ok") && cliOut.includes("NM=0"), cliOut);
  assert.ok(statSync(cliGlb).size > 500 && statSync(cliPng).size > 1000 && statSync(cliSvg).size > 500);

  const rawGlb = await exportMesh(flangeCode, "glb", { strict: true });
  const quantGlb = await exportMesh(flangeCode, "glb", { strict: true, quantize: true });
  assert.ok(quantGlb.length < rawGlb.length, "quantized GLB smaller via exportMesh");

  const cliQuantGlb = join(tmp, "cli_quant.glb");
  execFileSync(process.execPath, [cli, "eval", "--strict", "--quantize", "--out", cliQuantGlb], {
    input: "g = gear(16, module=1.5, h=5, bore=4, z0=0)",
    encoding: "utf-8",
  });
  const qBuf = readFileSync(cliQuantGlb);
  const qJlen = qBuf.readUInt32LE(12);
  const qMeta = JSON.parse(qBuf.subarray(20, 20 + qJlen).toString("utf8"));
  assert.deepEqual(qMeta.extensionsRequired, ["KHR_mesh_quantization"]);

  const cliDfmOut = execFileSync(
    process.execPath,
    [cli, "eval", "--strict", "--print-check", "--bed", "256x256x256", "--json"],
    { input: "enc = box(40, 30, 15, z0=0) | shell(2.0, open_top=true)", encoding: "utf-8" }
  );
  const cliDfmJson = JSON.parse(cliDfmOut);
  assert.equal(cliDfmJson.ok, true);
  assert.equal(cliDfmJson.print_check.pass, true);
  assert.equal(cliDfmJson.print_check.bed_fit, true);
  console.log("PASS 2/4: CLI bin/mmcad.mjs (eval --strict --print-check + .glb/.png/.svg)");

  // 3. Test every recipe inside SKILL.md via npm WASM CLI
  const skillMd = readFileSync(join(ROOT, "SKILL.md"), "utf-8");
  const recipes = [...skillMd.matchAll(/```mmcad\n([\s\S]*?)\n```/g)].map((m) => m[1]);
  assert.ok(recipes.length >= 4, "SKILL.md has >=4 recipes");
  for (let i = 0; i < recipes.length; i++) {
    const out = execFileSync(process.execPath, [cli, "eval", "--strict"], {
      input: recipes[i],
      encoding: "utf-8",
    });
    assert.ok(out.includes("WT=ok") && out.includes("NM=0"), `SKILL.md recipe ${i + 1} failed: ${out}`);
  }
  console.log(`PASS 3/4: SKILL.md (${recipes.length}/${recipes.length} recipes verified on WASM CLI)`);

  // 4. MCP stdio server bin/mmcad-mcp.mjs
  const mcpGlb = join(tmp, "mcp.glb");
  const mcpPng = join(tmp, "mcp.png");
  const mcpScenePng = join(tmp, "mcp_scene.png");
  const mcpSceneGlb = join(tmp, "mcp_scene.glb");
  const mcpStep = join(tmp, "mcp.step");
  const requests = [
    { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
    { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} },
    { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "eval", arguments: { code: "p = box(20,20,10, z0=0) | bevel(vertical, 2)", strict: true } } },
    { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "inspect", arguments: { print_check: true } } },
    { jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "tx", arguments: { action: "checkpoint", tag: "base" } } },
    { jsonrpc: "2.0", id: 6, method: "tools/call", params: { name: "export", arguments: { path: mcpGlb } } },
    { jsonrpc: "2.0", id: 7, method: "tools/call", params: { name: "export", arguments: { path: mcpStep, unit: "cm" } } },
    { jsonrpc: "2.0", id: 8, method: "tools/call", params: { name: "export", arguments: { path: mcpPng, size: 256 } } },
    { jsonrpc: "2.0", id: 9, method: "tools/call", params: { name: "eval", arguments: { code: "a = box(10, 6, 2, z0=0) | color(0.9, 0.2, 0.2)\nb = cyl(0.5, 4, at=(3, 0, 2), z0=2) | color(0.2, 0.4, 0.9)", strict: true } } },
    { jsonrpc: "2.0", id: 10, method: "tools/call", params: { name: "export", arguments: { path: mcpScenePng, scene: true, size: 256 } } },
    { jsonrpc: "2.0", id: 11, method: "tools/call", params: { name: "export", arguments: { path: mcpSceneGlb, scene: true } } },
  ];
  const mcpResponses = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [join(ROOT, "bin", "mmcad-mcp.mjs")], {
      stdio: ["pipe", "pipe", "pipe"],
    });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d.toString()));
    child.stderr.on("data", (d) => (err += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0) return reject(new Error(`MCP exited ${code}: ${err}`));
      resolve(out.trim().split("\n").map((l) => JSON.parse(l)));
    });
    child.stdin.write(requests.map((r) => JSON.stringify(r)).join("\n") + "\n");
    child.stdin.end();
  });

  assert.equal(mcpResponses.length, 11);
  assert.equal(mcpResponses[1].result.tools.length, 4);
  assert.equal(mcpResponses[2].result.isError, false);
  assert.ok(mcpResponses[2].result.content[0].text.includes("WT=ok"));
  assert.ok(mcpResponses[3].result.content[0].text.includes("DFM [PASS"));
  assert.ok(readFileSync(mcpStep, "utf-8").includes("SI_UNIT(.CENTI.,.METRE.)"));
  assert.ok(statSync(mcpGlb).size > 200 && statSync(mcpPng).size > 1000);
  assert.equal(mcpResponses[9].result.isError, false);
  assert.equal(mcpResponses[10].result.isError, false);
  const scenePngHeader = readFileSync(mcpScenePng).subarray(0, 8);
  assert.deepEqual([...scenePngHeader], [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  assert.equal(readFileSync(mcpSceneGlb).subarray(0, 4).toString("utf8"), "glTF");
  console.log("PASS 4/4: MCP stdio server bin/mmcad-mcp.mjs (4 tools + DFM + .glb/.step/.png + scene)");

  // 5. Issue #29 WASM / CLI / MCP regression checks
  const eng2 = await loadMmcad();
  const sv = eng2.createSession();
  const vRes = sv.evalVariant("w = 1\nd = 1\nb = box(w, 2, d, z0=0)", "w=3;d=2", { strict: true });
  assert.equal(vRes.ok, true);
  assert.equal(vRes.variant, "w=3;d=2");
  assert.equal(vRes.parts.b.volume, 12);
  sv.free();

  // Pipe def macro + CRLF line continuation + join + coplanar inset + anisotropic inst
  const i29Code = "def punch(p, r=0.5) = p | cut(cyl(r, 4.0))\r\n" +
    "plate = box(4, \\\r\n  4, \\\r\n  1, z0=0) \\\r\n  | punch(r=0.8) \\\r\n  | inset(\"top\", 0.2, -0.15)\r\n" +
    "cl = join(plate, sphere(0.5, at=(3, 0, 0.5)))\r\n";
  const i29Obs = await evalPipe(i29Code, { strict: true });
  assert.equal(i29Obs.ok, true);
  assert.equal(i29Obs.parts.plate.genus, 1);
  assert.equal(i29Obs.parts.cl.components, 2);
  assert.equal(i29Obs.parts.cl.genus, 1);

  const vOutDir = join(tmp, "v_out");
  const vScript = join(tmp, "var.fp");
  const fsMod = await import("node:fs");
  fsMod.writeFileSync(vScript, "flip = 1\nb = box(2,2,2,z0=0) | deform(\"lattice\", corners=[(flip,-1,0),(-flip,-1,0),(flip,1,0),(-flip,1,0),(flip,-1,2),(-flip,-1,2),(flip,1,2),(-flip,1,2)])\n");
  let pfCode = 0;
  let pfOut = "";
  try {
    execFileSync(process.execPath, [cli, "eval", vScript, "--strict", "--variant", "flip=-1", "--variant", "flip=1", "--out-dir", vOutDir, "--json"], { encoding: "utf-8" });
  } catch (e) {
    pfCode = e.status;
    pfOut = e.stdout;
  }
  assert.equal(pfCode, 2, `expected exit 2, got ${pfCode}: ${pfOut}`);
  const pfJson = JSON.parse(pfOut);
  assert.equal(pfJson.passed, 1);
  assert.equal(pfJson.failed, 1);
  assert.ok(statSync(join(vOutDir, "var__flip--1.glb")).size > 200);

  // WASM MCP variants call
  const mcpVarOut = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [join(ROOT, "bin", "mmcad-mcp.mjs")], {
      stdio: ["pipe", "pipe", "pipe"],
    });
    let out = "";
    child.stdout.on("data", (d) => (out += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0) return reject(new Error(`WASM MCP exited ${code}`));
      resolve(out.trim().split("\n").map((l) => JSON.parse(l)));
    });
    child.stdin.write(JSON.stringify({
      jsonrpc: "2.0",
      id: 1,
      method: "tools/call",
      params: { name: "eval", arguments: { code: "s = 1\nb = box(s, 2, 1, z0=0)", variants: ["s=2", "s=5"], strict: true } },
    }) + "\n");
    child.stdin.write(JSON.stringify({
      jsonrpc: "2.0",
      id: 2,
      method: "tools/call",
      params: { name: "inspect", arguments: {} },
    }) + "\n");
    child.stdin.write(JSON.stringify({
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: { name: "eval", arguments: { code: "w = 1\nh = 1\nb = box(w, h, 1, z0=0)", variants: ["typo_w=2;h=1"], strict: true } },
    }) + "\n");
    child.stdin.end();
  });
  assert.equal(mcpVarOut[0].result.isError, false);
  const mcpVarTxt = mcpVarOut[0].result.content[0].text;
  assert.ok(mcpVarTxt.includes("passed=2 failed=0"), mcpVarTxt);
  assert.ok(mcpVarTxt.includes("size=["), `expected size=[...] in JS MCP variant output: ${mcpVarTxt}`);
  assert.ok(mcpVarOut[1].result.content[0].text.includes("parts=1"), `expected follow-up inspect parts=1: ${mcpVarOut[1].result.content[0].text}`);
  assert.equal(mcpVarOut[2].result.isError, true);
  assert.ok(mcpVarOut[2].result.content[0].text.includes("unknown --variant parameter 'typo_w'"), mcpVarOut[2].result.content[0].text);

  // P1-1: WASM CLI unknown --variant key exits 1 without exporting files
  const unkDir = join(tmp, "unk_out");
  let unkCode = 0;
  let unkOut = "";
  try {
    execFileSync(process.execPath, [cli, "eval", "--strict", "--variant", "typo_d=10;teeth=16", "--out-dir", unkDir, "--json"], {
      input: "d = 20\nteeth = 12\nb = box(d, teeth, 2, z0=0)\n",
      encoding: "utf-8",
    });
  } catch (e) {
    unkCode = e.status;
    unkOut = e.stdout;
  }
  assert.equal(unkCode, 1, `expected exit 1 on unknown variant key, got ${unkCode}: ${unkOut}`);
  assert.ok(JSON.parse(unkOut).variants[0].error.includes("unknown --variant parameter 'typo_d'"));

  // P1-2: inverted_shell & allow_overlap preservation across deform/subsurf/decimate
  for (const op of ["subsurf(1)", "decimate(0.8)"]) {
    let threw = false;
    try {
      await evalPipe(`b = box(2,2,2,z0=0) | deform("lattice", corners=[(1,-1,0),(-1,-1,0),(1,1,0),(-1,1,0),(1,-1,2),(-1,-1,2),(1,1,2),(-1,1,2)]) | ${op}\n`, { strict: true });
    } catch (e) {
      threw = true;
      assert.ok(String(e).includes("inverted shell orientation"), `unexpected error for ${op}: ${e}`);
    }
    assert.ok(threw, `expected inverted shell failure for ${op}`);
  }
  for (const op of ['deform("twist", axis=z, angle=20)', "subsurf(1)", "decimate(0.8)"]) {
    const jObs = await evalPipe(`_a = sphere(1.2, at=(0,0,0))\n_b = sphere(1.2, at=(0.8,0,0))\nc = join(_a, _b) | ${op}\n`, { strict: true });
    assert.equal(jObs.ok, true);
  }

  // P2-1 & P2-2: single --variant + --out + --unit cm override, multi --variant + --out rejection, 0-part exit 2, dropped_mesh_list exit 2
  const singleGlb = join(tmp, "single_var.glb");
  const singleOut = execFileSync(process.execPath, [cli, "eval", "--strict", "--unit", "cm", "--variant", "x=2", "--out", singleGlb, "--json"], {
    input: 'units("mm")\nx = 2\nb = box(x, 2, 2)\n',
    encoding: "utf-8",
  });
  const singleJson = JSON.parse(singleOut);
  assert.equal(singleJson.unit, "cm");
  const sBuf = readFileSync(singleGlb);
  const sJson = JSON.parse(sBuf.subarray(20, 20 + sBuf.readUInt32LE(12)).toString("utf8"));
  const sSpan = sJson.accessors[0].max[0] - sJson.accessors[0].min[0];
  assert.ok(Math.abs(sSpan - 0.02) < 1e-4, `expected 0.02 m span for 2 cm, got ${sSpan}`);

  let multiOutCode = 0;
  try {
    execFileSync(process.execPath, [cli, "eval", "--strict", "--variant", "x=1", "--variant", "x=2", "--out", singleGlb], {
      input: "x = 1\nb = box(x, 2, 2)\n",
      encoding: "utf-8",
    });
  } catch (e) {
    multiOutCode = e.status;
  }
  assert.equal(multiOutCode, 1, "expected exit 1 for multiple --variant with --out");

  let zeroCode = 0;
  try {
    execFileSync(process.execPath, [cli, "eval", "--strict", "--variant", "x=2", "--json"], {
      input: "x = 1\n_tmp = box(x, 2, 2)\n",
      encoding: "utf-8",
    });
  } catch (e) {
    zeroCode = e.status;
  }
  assert.equal(zeroCode, 2, "expected exit 2 for 0 exported parts");

  let trapCode = 0;
  try {
    execFileSync(process.execPath, [cli, "eval", "--strict", "--variant", "x=2", "--json"], {
      input: "x = 1\nxs = [box(x, 1, 1) for i in range(2)]\n",
      encoding: "utf-8",
    });
  } catch (e) {
    trapCode = e.status;
  }
  assert.equal(trapCode, 2, "expected exit 2 for dropped_mesh_list authoring trap");

  // Anisotropic inst --scene GLB baking via WASM CLI
  const instGlb = join(tmp, "inst_scene.glb");
  execFileSync(process.execPath, [cli, "eval", "--strict", "--scene", "--out", instGlb], {
    input: "_proto = box(2, 2, 2) | smooth(45)\na = _proto | inst(at=(0,0,0), scale=1)\nb = _proto | inst(at=(10,0,0), scale=2, rot=(0,0,30))\nc = _proto | inst(at=(20,0,0), scale=(3,0.4,1))\n",
    encoding: "utf-8",
  });
  const iBuf = readFileSync(instGlb);
  const iJson = JSON.parse(iBuf.subarray(20, 20 + iBuf.readUInt32LE(12)).toString("utf8"));
  assert.equal(iJson.nodes.length, 3);
  assert.equal(iJson.meshes.length, 2);
  console.log("PASS 5/5: Issue #29 WASM/CLI/MCP (variants, join, coplanar inset, anisotropic inst, def pipe, CRLF)");

  // 6. strand + on_hull + on_hull_normal WASM smoke check
  const strandObs = await evalPipe(
    `p = on_hull(0, 60, out=0.02, crown_volume=0.04, top_lift=0.06)
n = on_hull_normal(0, 60, crown_volume=0.04, top_lift=0.06)
lock = strand([p, on_hull(10, 30, out=0.05), on_hull(14, 4, out=0.03)], width=[0.18, 0.22, 0.0], normal=[n, on_hull_normal(10, 30), on_hull_normal(14, 4)], segs=8, subdiv=2)`,
    { strict: true }
  );
  assert.equal(strandObs.ok, true);
  assert.equal(strandObs.parts.lock.watertight, true);
  assert.equal(strandObs.parts.lock.non_manifold_edges, 0);
  console.log("PASS 6/6: strand + on_hull + on_hull_normal WASM smoke");

  // 7. MCP schema byte budget (< 2250 B) + Native == WASM SHA-256 determinism (raw & --quantize)
  const crypto = await import("node:crypto");
  const toolsSchema = mcpResponses[1].result.tools;
  const schemaBytes = Buffer.byteLength(JSON.stringify(toolsSchema), "utf8");
  assert.ok(schemaBytes < 2250, `MCP tools/list schema bloated to ${schemaBytes} bytes`);

  const organicDetCode = `
units(m)
def _hp(az, el, out=0.0) = on_hull(az, el, out=out, center=(0, 0, 0.90), radius=(0.20, 0.22, 0.22))
_head = sphere(0.20, segs=20, at=(0, 0, 0.90))
  | deform("inflate", at=(0.08, -0.17, 0.92), r=0.10, strength=0.02, falloff="smooth", mirror_x=true)
  | vcolor(0.25, 0.5, 0.75, 0.9)
  | smooth_normals("_OUTLINE_NORMAL")
  | volume_normals(center=(0, 0, 0.90), radius=(0.20, 0.22, 0.22), attr="_VOLUME_NORMAL")
_hair = strand([_hp(0, 70, -0.02), _hp(8, 42, 0.03), _hp(12, 10, 0.02)], width=[0.08, 0.10, 0.0], thick=[0.04, 0.05, 0.0], segs=8, subdiv=2, band_attr="_HAIR_BAND", band_id=1.0)
_cloak = revolve([(0.0, 0.0), (0.36, 0.0), (0.26, 0.35), (0.16, 0.68), (0.0, 0.68)], segs=48, elliptic=(1.15, 0.90), pleats=12, depth=0.14)
_lat = box(0.2, 0.2, 0.2, at=(0, 0, 0.55)) | deform("lattice", nx=3, ny=3, nz=3, deltas=[(0,0,0) for i in range(27)])
_pauldron = loft3d([((0.0, 0.0, 0.66), (0.0, 0.0, 1.0), [(0.2, -0.15), (0.2, 0.15), (-0.2, 0.15), (-0.2, -0.15)]), ((0.12, 0.0, 0.78), (0.4, 0.0, 0.9), [(0.14, -0.10), (0.14, 0.10), (-0.14, 0.10), (-0.14, -0.10)])], segs=16, subdiv=1)
hero = merge([_head, _hair, _cloak, _lat, _pauldron]) | align_z0(0)
`;
  const nativeBin = join(ROOT, "target", "release", "mmcad");
  const { existsSync } = await import("node:fs");
  if (existsSync(nativeBin)) {
    for (const quant of [false, true]) {
      const wasmGlb = await exportMesh(organicDetCode, "glb", { strict: true, quantize: quant });
      const natGlbPath = join(tmp, quant ? "nat_q.glb" : "nat_raw.glb");
      const natArgs = ["eval", "--strict", "--out", natGlbPath];
      if (quant) natArgs.push("--quantize");
      execFileSync(nativeBin, natArgs, { input: organicDetCode, encoding: "utf-8" });
      const natGlb = readFileSync(natGlbPath);
      const hWasm = crypto.createHash("sha256").update(wasmGlb).digest("hex");
      const hNat = crypto.createHash("sha256").update(natGlb).digest("hex");
      assert.equal(hWasm, hNat, `Native != WASM SHA-256 mismatch (quant=${quant}): ${hNat} vs ${hWasm}`);
      console.log(`PASS 7/7 (quant=${quant}): Native == WASM SHA-256=${hNat} (${wasmGlb.length} bytes)`);
    }
  }
  console.log(`PASS 7/7: MCP schema=${schemaBytes} B (< 2250 B)`);

  // 8. Issue #37 WASM/CLI/MCP checks (assert exit 2, spec symbol lookup, collision guard, physical-meter GLB, pivot/socket/extras parity)
  const symGear = await getSpec({ symbol: "gear" });
  assert.ok(symGear.includes("gear(") && symGear.length < specPipe.length * 0.5, `symGear=${symGear}`);
  const cliSymGear = execFileSync(process.execPath, [cli, "spec", "gear"], { encoding: "utf-8" }).trim();
  assert.equal(cliSymGear, symGear);

  let aCode = 0;
  let aOut = "";
  try {
    execFileSync(process.execPath, [cli, "eval", "--strict", "--json"], {
      input: 'a = box(10, 10, 4, z0=2)\nassert grounded(a, z=0), "bed"\n',
      encoding: "utf-8",
    });
  } catch (e) {
    aCode = e.status;
    aOut = e.stdout;
  }
  assert.equal(aCode, 2, `expected exit 2 on assert failure, got ${aCode}: ${aOut}`);
  const aJson = JSON.parse(aOut);
  assert.equal(aJson.code, "assertion_failed");
  assert.ok(Array.isArray(aJson.at) && aJson.at.length === 3);

  const colOutDir = join(tmp, "col_never_created");
  let colCode = 0;
  try {
    execFileSync(
      process.execPath,
      [cli, "eval", "--variant", 'mode="Top"', "--variant", 'mode="top"', "--out-dir", colOutDir],
      { input: 'mode = "a"\nb = box(4, 4, 4)\n', encoding: "utf-8" }
    );
  } catch (e) {
    colCode = e.status;
  }
  assert.equal(colCode, 1, "expected exit 1 on case-insensitive variant collision");
  assert.equal(existsSync(colOutDir), false, "out-dir must not be created on collision");

  // Physical-meter GLB (1 mm = 0.001 m) + pivot/socket/extras Native == WASM parity
  const i37Code = `
_b = box(20, 10, 4, z0=0)
  | pivot(10, 0, 2)
  | socket("bolt", at=(10, 0, 4), rot=(0, 0, 90))
  | extras(role="mount")
  | mat("alloy", color=(0.5, 0.6, 0.7), metallic=0.9, roughness=0.25)
  | mat_extras(grade="6061")
p = _b | inst(at=(50, 0, 0))
assert wall_around_hole(box(20, 10, 4, z0=0) | cut(cyl(2, 12), tag="h"), "h") >= 2.5
`;
  const mmGlb = await exportMesh(i37Code, "glb", { strict: true });
  const mmJson = JSON.parse(Buffer.from(mmGlb).subarray(20, 20 + Buffer.from(mmGlb).readUInt32LE(12)).toString("utf8"));
  assert.equal(mmJson.materials[0].extras.grade, "6061");
  assert.equal(mmJson.nodes[0].extras.role, "mount");
  if (existsSync(nativeBin)) {
    for (const quant of [false, true]) {
      const wBytes = await exportMesh(i37Code, "glb", { strict: true, quantize: quant });
      const nPath = join(tmp, quant ? "i37_nq.glb" : "i37_nr.glb");
      const nArgs = ["eval", "--strict", "--out", nPath];
      if (quant) nArgs.push("--quantize");
      execFileSync(nativeBin, nArgs, { input: i37Code, encoding: "utf-8" });
      const nBytes = readFileSync(nPath);
      const hw = crypto.createHash("sha256").update(wBytes).digest("hex");
      const hn = crypto.createHash("sha256").update(nBytes).digest("hex");
      assert.equal(hw, hn, `Issue #37 single-part parity mismatch (quant=${quant})`);
    }
  }
  const mcpI37 = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [join(ROOT, "bin", "mmcad-mcp.mjs")], { stdio: ["pipe", "pipe", "pipe"] });
    let out = "";
    child.stdout.on("data", (d) => (out += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => (code !== 0 ? reject(new Error(`MCP exited ${code}`)) : resolve(out.trim().split("\n").map((l) => JSON.parse(l)))));
    child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "eval", arguments: { code: 'a = box(10,10,4,z0=2)\nassert grounded(a, z=0), "bed"' } } }) + "\n");
    child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "inspect", arguments: { topic: "gear" } } }) + "\n");
    child.stdin.end();
  });
  assert.equal(mcpI37[0].result.isError, true);
  assert.ok(mcpI37[0].result.content[0].text.includes("assertion failed"));
  assert.equal(mcpI37[1].result.isError, false);
  assert.ok(mcpI37[1].result.content[0].text.includes("gear("));
  console.log("PASS 8/8: Issue #37 WASM/CLI/MCP (assert exit 2, spec <op>, collision guard, meter GLB, pivot/socket/extras parity)");

  // 9. Issue #12 DSL & MCP boundary hardening checks
  await assert.rejects(() => evalPipe("b = box(1/0, 1, 1)"), /line 1, col \d+.*division by zero/);
  await assert.rejects(() => evalPipe('c = cyl(1, 2, 16, "w")'), /line 1, col \d+.*invalid axis/);
  await assert.rejects(() => evalPipe("b = box(1, 2, 3, sx=1)"), /line 1, col \d+.*duplicate argument 'sx'/);

  const mcpBoundary = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [join(ROOT, "bin", "mmcad-mcp.mjs")], {
      stdio: ["pipe", "pipe", "pipe"],
    });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d.toString()));
    child.stderr.on("data", (d) => (err += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0) return reject(new Error(`WASM MCP exited ${code}: ${err}`));
      resolve(out.trim().split("\n").map((l) => JSON.parse(l)));
    });
    const huge = "#".repeat(8 * 1024 * 1024 + 128);
    child.stdin.write(JSON.stringify({
      jsonrpc: "2.0",
      id: 1,
      method: "tools/call",
      params: { name: "eval", arguments: { code: huge } },
    }) + "\n");
    child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id: 2, method: "ping" }) + "\n");
    child.stdin.write(JSON.stringify({
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: { name: "tx", arguments: { action: "" } },
    }) + "\n");
    child.stdin.write(JSON.stringify({
      jsonrpc: "2.0",
      id: 4,
      method: "tools/call",
      params: { name: "tx", arguments: { action: "checkpoint", tag: "" } },
    }) + "\n");
    child.stdin.write(JSON.stringify({
      jsonrpc: "2.0",
      id: 5,
      method: "tools/call",
      params: { name: "export", arguments: { path: "" } },
    }) + "\n");
    child.stdin.end();
  });
  assert.equal(mcpBoundary.length, 5, `expected 5 MCP boundary responses, got ${mcpBoundary.length}`);
  assert.equal(mcpBoundary[0].error.code, -32600);
  assert.ok(mcpBoundary[0].error.message.includes("exceeds maximum size"), mcpBoundary[0].error.message);
  assert.equal(mcpBoundary[1].id, 2);
  assert.ok(mcpBoundary[1].result && typeof mcpBoundary[1].result === "object");
  for (const idx of [2, 3, 4]) {
    assert.equal(mcpBoundary[idx].result.isError, true, `expected isError=true for response ${idx}`);
  }

  // Subcommand --help (must exit 0 immediately without ENOENT or blocking on stdin)
  for (const sub of ["eval", "render", "draw", "spec", "mcp"]) {
    const hOut = execFileSync(process.execPath, [cli, sub, "--help"], {
      stdio: ["ignore", "pipe", "pipe"],
      encoding: "utf-8",
      timeout: 5000,
    });
    assert.ok(hOut.includes("USAGE:"), `expected USAGE for ${sub} --help, got: ${hOut}`);
  }
  const hJsonRaw = execFileSync(process.execPath, [cli, "eval", "--help", "--json"], {
    stdio: ["ignore", "pipe", "pipe"],
    encoding: "utf-8",
    timeout: 5000,
  });
  assert.equal(hJsonRaw.trim().split("\n").length, 1);
  const hJson = JSON.parse(hJsonRaw.trim());
  assert.equal(hJson.ok, true);
  assert.equal(hJson.exit_code, 0);

  // --json error contract on missing file and oversized stdin
  const runCliAsync = (args, inputBuf = null) =>
    new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [cli, ...args], { stdio: ["pipe", "pipe", "pipe"] });
      let stdout = "";
      let stderr = "";
      child.stdout.on("data", (d) => (stdout += d.toString()));
      child.stderr.on("data", (d) => (stderr += d.toString()));
      child.stdin.on("error", () => {});
      child.on("error", reject);
      child.on("close", (code) => resolve({ code, stdout, stderr }));
      if (inputBuf !== null) child.stdin.end(inputBuf);
      else child.stdin.end();
    });

  const missingRes = await runCliAsync(["eval", join(tmp, "does_not_exist.fp"), "--json"]);
  assert.equal(missingRes.code, 1);
  assert.equal(missingRes.stdout.trim().split("\n").length, 1);
  assert.equal(JSON.parse(missingRes.stdout.trim()).ok, false);
  assert.ok(missingRes.stderr.includes("ERR:"));

  const bigStdinRes = await runCliAsync(["eval", "--json", "-"], Buffer.alloc(4 * 1024 * 1024 + 64, 0x23));
  assert.equal(bigStdinRes.code, 1);
  assert.equal(bigStdinRes.stdout.trim().split("\n").length, 1);
  const bigStdinJson = JSON.parse(bigStdinRes.stdout.trim());
  assert.equal(bigStdinJson.ok, false);
  assert.equal(bigStdinJson.exit_code, 1);
  assert.ok(bigStdinJson.error.includes("exceeds max size"), bigStdinJson.error);
  assert.ok(bigStdinRes.stderr.includes("ERR:"));

  // Bounded streaming FIFO read (Linux/POSIX)
  if (process.platform !== "win32") {
    const fifoPath = join(tmp, "huge_stream.fp");
    execFileSync("mkfifo", [fifoPath]);
    const fifoChild = spawn(process.execPath, [cli, "eval", fifoPath, "--json"], {
      stdio: ["ignore", "pipe", "pipe"],
    });
    let fOut = "";
    let fErr = "";
    fifoChild.stdout.on("data", (d) => (fOut += d.toString()));
    fifoChild.stderr.on("data", (d) => (fErr += d.toString()));
    const fifoDone = new Promise((resolve, reject) => {
      fifoChild.on("error", reject);
      fifoChild.on("close", (code) => resolve({ code, stdout: fOut, stderr: fErr }));
    });
    const writer = fsMod.createWriteStream(fifoPath);
    writer.on("error", () => {});
    const chunk = Buffer.alloc(256 * 1024, 0x23);
    for (let i = 0; i < 24; i++) {
      if (fifoChild.exitCode !== null) break;
      try {
        writer.write(chunk);
      } catch {
        break;
      }
    }
    writer.end();
    const fifoRes = await fifoDone;
    assert.equal(fifoRes.code, 1);
    assert.equal(fifoRes.stdout.trim().split("\n").length, 1);
    const fifoJson = JSON.parse(fifoRes.stdout.trim());
    assert.equal(fifoJson.ok, false);
    assert.equal(fifoJson.exit_code, 1);
    assert.ok(fifoJson.error.includes("exceeds max size"), fifoJson.error);
    assert.ok(fifoRes.stderr.includes("ERR:"));
  }

  // 2B unified 0/1/2 exit-code parity on bin/mmcad.mjs (JSON and human modes)
  for (const badArgs of [
    ["bogus_cmd", "--json"],
    ["eval", "--min-wall", "-1", "--json"],
    ["eval", "--max-overhang", "95", "--json"],
    ["eval", "--unit", "--json"],
    ["eval", "--bed", "--json"],
    ["render", "--json"],
    ["draw", "--json"],
  ]) {
    const r = await runCliAsync(badArgs, "");
    assert.equal(r.code, 1, `expected exit 1 for ${JSON.stringify(badArgs)}, got ${r.code}: ${r.stdout} ${r.stderr}`);
    const j = JSON.parse(r.stdout.trim());
    assert.equal(j.ok, false);
    assert.equal(j.exit_code, 1);
  }
  for (const [label, script, extraArgs] of [
    ["strict_overlap", "p = array(box(2,2,2), count=2, step=(1,0,0), union=false)", []],
    ["authoring_trap", "p = box(10,10,10) | color(255, 0, 0)", []],
    ["empty_export", "_tmp = box(10,10,10)", []],
    ["thin_wall_dfm", "p = box(10, 10, 0.3, z0=0)", ["--print-check"]],
  ]) {
    const rJson = await runCliAsync(["eval", "--strict", ...extraArgs, "--json"], script);
    assert.equal(rJson.code, 2, `expected exit 2 (json) for ${label}, got ${rJson.code}: ${rJson.stdout} ${rJson.stderr}`);
    const jj = JSON.parse(rJson.stdout.trim());
    assert.equal(jj.ok, false, `${label}: expected ok=false`);
    assert.equal(jj.exit_code, 2, `${label}: expected exit_code=2`);
    if (label === "thin_wall_dfm") {
      assert.equal(jj.print_check.pass, false);
    }
    const rHuman = await runCliAsync(["eval", "--strict", ...extraArgs], script);
    assert.equal(rHuman.code, 2, `expected exit 2 (human) for ${label}, got ${rHuman.code}: ${rHuman.stdout} ${rHuman.stderr}`);
  }

  console.log("PASS 9/9: Issue #12 DSL & MCP boundary hardening (non-finite/axis/dup arg, >8 MiB frame recovery, empty args, streaming FIFO, --help, --json errors)");

  // 10. Issues #8 & #20: spec docs, local-pivot rot/rot_local, standalone socket + Native == WASM parity
  for (const tok of ["# comment", 'del("name")', "text3d(", "pivot=", "rot_local"]) {
    assert.ok(specPipe.includes(tok), `WASM SPEC_PIPE missing ${tok}`);
  }
  const i20Code = `
# local-pivot rot, rot_local, extras, and standalone socket
a = box(4, 2, 1, at=(10, 5, 2)) | rot(0, 0, 90, pivot="center") | extras(role="part")
b = box(4, 2, 1, at=(2, 0, 2)) | rot_local(0, 0, 90)
socket("mount_top", pos=(0, 0, 10), rot=(0, 0, 90)) | extras(tier=2)
`;
  const i20WasmObs = await evalPipe(i20Code, { strict: true });
  assert.equal(i20WasmObs.ok, true);
  assert.ok(Math.abs(i20WasmObs.parts.a.size[0] - 2.0) < 1e-5 && Math.abs(i20WasmObs.parts.a.size[1] - 4.0) < 1e-5);
  assert.ok(Math.abs(i20WasmObs.parts.b.size[0] - 2.0) < 1e-5 && Math.abs(i20WasmObs.parts.b.size[1] - 4.0) < 1e-5);
  if (existsSync(nativeBin)) {
    for (const quant of [false, true]) {
      const wBytes = await exportMesh(i20Code, "glb", { strict: true, scene: true, quantize: quant });
      const nPath = join(tmp, quant ? "i20_nq.glb" : "i20_nr.glb");
      const nArgs = ["eval", "--strict", "--scene", "--out", nPath];
      if (quant) nArgs.push("--quantize");
      execFileSync(nativeBin, nArgs, { input: i20Code, encoding: "utf-8" });
      const nBytes = readFileSync(nPath);
      const hw = crypto.createHash("sha256").update(wBytes).digest("hex");
      const hn = crypto.createHash("sha256").update(nBytes).digest("hex");
      assert.equal(hw, hn, `Issue #20 scene parity mismatch (quant=${quant})`);
      const gj = JSON.parse(Buffer.from(wBytes).subarray(20, 20 + Buffer.from(wBytes).readUInt32LE(12)).toString("utf8"));
      const sock = gj.nodes.find((n) => n.name === "mount_top");
      assert.ok(sock && sock.mesh === undefined && sock.extras.mmcad_socket === true && sock.extras.tier === 2);
    }
  }
  console.log("PASS 10/10: Issues #8 & #20 WASM spec, rot_local/pivot, standalone socket & Native == WASM parity");

  // 11. Issue #6 (2A): Statement-level load("multi_part.glb", preserve_scene=true) + Native == WASM parity
  const sceneTopic = await getSpec({ topic: "scene" });
  assert.ok(sceneTopic.includes("preserve_scene=true"), "scene topic must document preserve_scene=true");
  const i6Build = `
part_a = box(10, 10, 10) | mat("steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25) | mat_extras(finish="brushed") | extras(part_id="A")
part_b = box(10, 10, 10, at=(9.985, 0, 0)) | mat("copper", color=(0.82, 0.45, 0.30), metallic=0.85, roughness=0.35) | extras(part_id="B")
socket("mount_top", pos=(5, 0, 10), rot=(0, 0, 90)) | extras(tier=2)
`;
  const i6Glb = await exportMesh(i6Build, "glb", { strict: true, scene: true });
  const i6GlbPath = join(tmp, "joint_scene.glb");
  fsMod.writeFileSync(i6GlbPath, i6Glb);
  const i6ReloadKey = 'load("joint_scene.glb", preserve_scene=true)';
  const i6WasmObs = await evalPipe(i6ReloadKey, { strict: true, assets: { "joint_scene.glb": i6Glb } });
  assert.equal(i6WasmObs.ok, true);
  assert.deepEqual(Object.keys(i6WasmObs.parts).sort(), ["part_a", "part_b"]);

  const i6ReloadDisk = `load("${i6GlbPath}", preserve_scene=true)`;
  const i6CliOut = join(tmp, "i6_cli_reloaded.glb");
  const i6CliRes = await runCliAsync(["eval", "--strict", "--scene", "--out", i6CliOut, "--json"], i6ReloadDisk);
  assert.equal(i6CliRes.code, 0, `stderr=${i6CliRes.stderr} stdout=${i6CliRes.stdout}`);
  const i6CliJson = JSON.parse(i6CliRes.stdout.trim());
  assert.equal(i6CliJson.ok, true);
  assert.deepEqual(Object.keys(i6CliJson.parts).sort(), ["part_a", "part_b"]);

  if (existsSync(nativeBin)) {
    for (const quant of [false, true]) {
      const wBytes = await exportMesh(i6ReloadKey, "glb", {
        strict: true,
        scene: true,
        quantize: quant,
        assets: { "joint_scene.glb": i6Glb },
      });
      const nPath = join(tmp, quant ? "i6_nq.glb" : "i6_nr.glb");
      const nArgs = ["eval", "--strict", "--scene", "--out", nPath];
      if (quant) nArgs.push("--quantize");
      execFileSync(nativeBin, nArgs, { input: i6ReloadDisk, encoding: "utf-8" });
      const nBytes = readFileSync(nPath);
      const hw = crypto.createHash("sha256").update(wBytes).digest("hex");
      const hn = crypto.createHash("sha256").update(nBytes).digest("hex");
      assert.equal(hw, hn, `Issue #6 preserve_scene parity mismatch (quant=${quant})`);
    }
  }
  for (const badExpr of [
    `x = load("${i6GlbPath}", preserve_scene=true)`,
    `load("${i6GlbPath}", preserve_scene=true) | move(1, 0, 0)`,
    `load("${i6GlbPath}", preserve_scenes=true)`,
  ]) {
    const r = await runCliAsync(["eval", "--strict", "--json"], badExpr);
    assert.equal(r.code, 1, `expected exit 1 for ${badExpr}, got ${r.code}: ${r.stdout} ${r.stderr}`);
    const j = JSON.parse(r.stdout.trim());
    assert.equal(j.ok, false);
    assert.equal(j.exit_code, 1);
  }
  console.log("PASS 11/11: Issue #6 preserve_scene=true WASM asset, CLI preload, Native == WASM parity & exit-code 1 guards");

  // 12. Issue #10 JS/WASM MCP & CLI checks (Draft-07 schema, fused eval+export, delta observe, inline PNG, --no-fs/--allow-import-dir/--root)
  const checkDraft07Node = (node, path) => {
    assert.equal(typeof node, "object");
    assert.ok(node && !Array.isArray(node));
    for (const banned of [
      "$schema", "prefixItems", "unevaluatedProperties", "unevaluatedItems",
      "dependentSchemas", "dependentRequired", "minContains", "maxContains",
      "$defs", "$dynamicRef", "$dynamicAnchor", "$vocabulary", "contentSchema",
    ]) {
      assert.equal(banned in node, false, `${path}: banned keyword ${banned}`);
    }
    if ("items" in node) {
      assert.notEqual(typeof node.items, "boolean", `${path}: boolean items banned`);
      assert.equal(node.type, "array", `${path}: items requires type array`);
      checkDraft07Node(node.items, `${path}.items`);
    }
    if ("properties" in node) {
      assert.equal(node.type, "object", `${path}: properties requires type object`);
      for (const [k, v] of Object.entries(node.properties)) {
        checkDraft07Node(v, `${path}.properties.${k}`);
      }
    }
    if ("anyOf" in node) {
      assert.ok(Array.isArray(node.anyOf) && node.anyOf.length > 0);
      node.anyOf.forEach((sub, idx) => checkDraft07Node(sub, `${path}.anyOf[${idx}]`));
    }
  };
  for (const t of mcpResponses[1].result.tools) {
    checkDraft07Node(t.inputSchema, t.name);
  }

  const i10Base = join(tmp, "i10");
  const i10Root = join(i10Base, "a");
  const i10Spoof = join(i10Base, "ab");
  fsMod.mkdirSync(i10Root, { recursive: true });
  fsMod.mkdirSync(i10Spoof, { recursive: true });
  const i10OkGlb = join(i10Root, "ok.glb");
  const i10SecretGlb = join(i10Spoof, "secret.glb");
  const i10BoxGlb = await exportMesh("p = box(10, 10, 10, z0=0)", "glb", { strict: true });
  fsMod.writeFileSync(i10OkGlb, i10BoxGlb);
  fsMod.writeFileSync(i10SecretGlb, i10BoxGlb);
  if (process.platform !== "win32") {
    fsMod.symlinkSync(i10SecretGlb, join(i10Root, "link_escape.glb"));
    fsMod.symlinkSync(join(i10Spoof, "broken_target.glb"), join(i10Root, "broken_escape.glb"));
    fsMod.symlinkSync(i10Spoof, join(i10Root, "dir_escape"));
    fsMod.symlinkSync(`${i10Spoof}/../a/ok.glb`, join(i10Root, "bounce_escape.glb"));
  }

  // CLI --no-fs and --allow-import-dir (and deny-wins precedence)
  const i10NoFs = await runCliAsync(["eval", "--no-fs", "--json"], `p = load("${i10OkGlb}")`);
  assert.equal(i10NoFs.code, 1);
  assert.ok(JSON.parse(i10NoFs.stdout.trim()).error.includes("--no-fs"));

  const i10DenyWins1 = await runCliAsync(["eval", "--no-fs", "--allow-import-dir", i10Root, "--json"], `p = load("${i10OkGlb}")`);
  assert.equal(i10DenyWins1.code, 1);
  assert.ok(JSON.parse(i10DenyWins1.stdout.trim()).error.includes("--no-fs"));

  const i10DenyWins2 = await runCliAsync(["eval", "--allow-import-dir", i10Root, "--no-fs", "--json"], `p = load("${i10OkGlb}")`);
  assert.equal(i10DenyWins2.code, 1);
  assert.ok(JSON.parse(i10DenyWins2.stdout.trim()).error.includes("--no-fs"));

  const i10AllowOk = await runCliAsync(["eval", "--allow-import-dir", i10Root, "--json"], 'p = load("ok.glb")');
  assert.equal(i10AllowOk.code, 0, i10AllowOk.stderr + i10AllowOk.stdout);

  for (const badLoad of [`p = load("${i10SecretGlb}")`, 'p = load("../ab/secret.glb")', 'p = load("link_escape.glb")', 'p = load("broken_escape.glb")']) {
    const r = await runCliAsync(["eval", "--allow-import-dir", i10Root, "--json"], badLoad);
    assert.equal(r.code, 1, `expected exit 1 for ${badLoad}`);
    assert.ok(JSON.parse(r.stdout.trim()).error.includes("sandbox violation"), r.stdout);
  }

  // JS MCP fused eval+export, delta observe, inline PNG, and --root sandbox
  const i10McpReqs = [
    { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "eval", arguments: { code: "base = box(40, 24, 4, z0=0)\nboss = cyl(8, 6, at=(-10, 0, 4), z0=4)\ncap = cyl(8, 4, at=(10, 0, 4), z0=4)", export: ["out.3mf", { path: "scene.glb", scene: true }, { path: "cap.step", part: "cap", unit: "cm" }, { path: "prev.png", scene: true, size: 128 }, "bp.svg"], inline: true } } },
    { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "eval", arguments: { code: "cap = cap | bevel(top_rim, 0.6) | cut(cyl(3, 20, at=(10, 0, 0)))" } } },
    { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "inspect", arguments: {} } },
    { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "export", arguments: { inline: true, size: 160 } } },
    { jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "eval", arguments: { code: 'p = load("../ab/secret.glb")' } } },
    { jsonrpc: "2.0", id: 6, method: "tools/call", params: { name: "export", arguments: { path: "../ab/evil.glb" } } },
    { jsonrpc: "2.0", id: 7, method: "tools/call", params: { name: "export", arguments: { path: "broken_escape.glb" } } },
    { jsonrpc: "2.0", id: 8, method: "tools/call", params: { name: "export", arguments: { path: "newdir/../../ab/evil2.glb" } } },
    { jsonrpc: "2.0", id: 9, method: "tools/call", params: { name: "eval", arguments: { code: "s = 1\nb = box(s, 2, 2)", variants: ["s=2"], out_dir: "../ab/var_escape" } } },
    { jsonrpc: "2.0", id: 10, method: "tools/call", params: { name: "tx", arguments: { action: "reset" } } },
    { jsonrpc: "2.0", id: 11, method: "tools/call", params: { name: "eval", arguments: { code: 'p = load("link_escape.glb")' } } },
    { jsonrpc: "2.0", id: 12, method: "tools/call", params: { name: "eval", arguments: { code: 'p = load(yup=true, path="bounce_escape.glb")' } } },
    { jsonrpc: "2.0", id: 13, method: "tools/call", params: { name: "export", arguments: { path: "bounce_escape.glb" } } },
  ];
  const i10McpResps = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [cli, "mcp", "--root", i10Root], {
      stdio: ["pipe", "pipe", "pipe"],
      env: { ...process.env, MMCAD_MCP_ROOT: "/definitely/missing/env/root" },
    });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d.toString()));
    child.stderr.on("data", (d) => (err += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => (code !== 0 ? reject(new Error(`JS MCP exited ${code}: ${err}`)) : resolve(out.trim().split("\n").map((l) => JSON.parse(l)))));
    child.stdin.write(i10McpReqs.map((r) => JSON.stringify(r)).join("\n") + "\n");
    child.stdin.end();
  });
  assert.equal(i10McpResps[0].result.isError, false, JSON.stringify(i10McpResps[0]));
  assert.equal(i10McpResps[0].result.content.length, 2);
  assert.equal(i10McpResps[0].result.content[1].type, "image");
  assert.equal(i10McpResps[0].result.content[1].mimeType, "image/png");
  const jsInlinePng = Buffer.from(i10McpResps[0].result.content[1].data, "base64");
  assert.deepEqual([...jsInlinePng.subarray(0, 8)], [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  assert.equal(jsInlinePng.readUInt32BE(16), 128);
  assert.equal(jsInlinePng.readUInt32BE(20), 128);
  assert.ok(existsSync(join(i10Root, "out.3mf")) && existsSync(join(i10Root, "scene.glb")) && existsSync(join(i10Root, "cap.step")) && existsSync(join(i10Root, "prev.png")) && existsSync(join(i10Root, "bp.svg")));
  assert.ok(i10McpResps[1].result.content[0].text.includes("(delta: +0 ~1 -0 =2)"));
  assert.ok(i10McpResps[2].result.content[0].text.includes("(unchanged: base, boss, cap)"));
  assert.equal(i10McpResps[3].result.content[1].type, "image");
  const jsPathlessPng = Buffer.from(i10McpResps[3].result.content[1].data, "base64");
  assert.equal(jsPathlessPng.readUInt32BE(16), 160);
  for (const idx of [4, 5, 6, 7, 8, 10, 11, 12]) {
    assert.equal(i10McpResps[idx].result.isError, true, `expected sandbox error idx=${idx}`);
    assert.ok(i10McpResps[idx].result.content[0].text.includes("sandbox violation"), `idx=${idx}: ${i10McpResps[idx].result.content[0].text}`);
  }
  assert.equal(existsSync(join(i10Spoof, "evil.glb")), false);
  assert.equal(existsSync(join(i10Spoof, "evil2.glb")), false);
  assert.equal(existsSync(join(i10Spoof, "var_escape")), false);

  // MMCAD_MCP_ROOT fail-closed on empty env var
  const i10EnvFail = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [join(ROOT, "bin", "mmcad-mcp.mjs")], {
      stdio: ["ignore", "pipe", "pipe"],
      env: { ...process.env, MMCAD_MCP_ROOT: "" },
    });
    child.on("error", reject);
    child.on("close", (code) => resolve(code));
  });
  assert.equal(i10EnvFail, 1);

  // Round-2 remediation regressions: BLOCKING-1,2,3,4 + NON-BLOCKING-1,3
  // NON-BLOCKING-1: missing plain relative file under --allow-import-dir from outside cwd -> ENOENT, not sandbox violation
  const i10OutsideCwd = join(i10Base, "outside_cwd");
  fsMod.mkdirSync(i10OutsideCwd, { recursive: true });
  const i10MissingRel = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [cli, "eval", "--allow-import-dir", i10Root, "--json"], {
      cwd: i10OutsideCwd,
      stdio: ["pipe", "pipe", "pipe"],
    });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d.toString()));
    child.stderr.on("data", (d) => (err += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => resolve({ code, out, err }));
    child.stdin.write('p = load("does_not_exist.glb")\n');
    child.stdin.end();
  });
  assert.equal(i10MissingRel.code, 1);
  const mrErr = JSON.parse(i10MissingRel.out.trim()).error;
  assert.ok(mrErr.includes("No such file or directory"), mrErr);
  assert.equal(mrErr.includes("sandbox violation"), false, mrErr);

  // BLOCKING-1: ancestor-spine bounce symlinks (read & write) + symlinked --root / --allow-import-dir
  if (process.platform !== "win32") {
    const extReadLink = join(i10Base, "ext_read_link");
    const extWriteLink = join(i10Base, "ext_write_link");
    fsMod.symlinkSync(i10OkGlb, extReadLink);
    fsMod.symlinkSync(join(i10Root, "written_via_outside_link.glb"), extWriteLink);
    fsMod.symlinkSync(extReadLink, join(i10Root, "bounce_anc_read.glb"));
    fsMod.symlinkSync(extWriteLink, join(i10Root, "bounce_anc_write.glb"));
    const symRoot = join(i10Base, "sym_root");
    fsMod.symlinkSync(i10Root, symRoot);

    const rBounceCli = await runCliAsync(["eval", "--allow-import-dir", i10Root, "--json"], 'p = load("bounce_anc_read.glb")');
    assert.equal(rBounceCli.code, 1);
    assert.ok(JSON.parse(rBounceCli.stdout.trim()).error.includes("sandbox violation"), rBounceCli.stdout);

    const rSymCli = await runCliAsync(["eval", "--allow-import-dir", symRoot, "--json"], 'p = load("ok.glb")');
    assert.equal(rSymCli.code, 0, rSymCli.stderr + rSymCli.stdout);

    const bounceReqs = [
      { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "eval", arguments: { code: 'p = load("bounce_anc_read.glb")' } } },
      { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "eval", arguments: { code: "p = box(4,4,4)", export: "bounce_anc_write.glb" } } },
      { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "export", arguments: { path: "bounce_anc_write.glb" } } },
    ];
    const bounceResps = await new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [cli, "mcp", "--root", i10Root], { stdio: ["pipe", "pipe", "pipe"] });
      let out = "";
      let err = "";
      child.stdout.on("data", (d) => (out += d.toString()));
      child.stderr.on("data", (d) => (err += d.toString()));
      child.on("error", reject);
      child.on("close", (code) => (code !== 0 ? reject(new Error(err)) : resolve(out.trim().split("\n").map((l) => JSON.parse(l)))));
      child.stdin.write(bounceReqs.map((r) => JSON.stringify(r)).join("\n") + "\n");
      child.stdin.end();
    });
    for (const resp of bounceResps) {
      assert.equal(resp.result.isError, true, JSON.stringify(resp));
      assert.ok(resp.result.content[0].text.includes("sandbox violation"), JSON.stringify(resp));
    }
    assert.equal(existsSync(join(i10Root, "written_via_outside_link.glb")), false);
  }

  // BLOCKING-2: all 6 dynamic/paren load forms + --no-fs dynamic parity + live symlink-swap & deleted ephemeral file
  fsMod.writeFileSync(join(i10Root, "part (1).glb"), i10BoxGlb);
  const validDynForms = [
    'p = "ok.glb"\nm = load(p)',
    'def ld(x) = load(x)\nm = ld("ok.glb")',
    'm = union([load(q) for q in ["ok.glb"]])',
    'm = load(("ok.glb"))',
    'm = load("part (1).glb")',
    'p = "ok.glb"\nload(p, preserve_scene=true)',
  ];
  for (const form of validDynForms) {
    const r = await runCliAsync(["eval", "--allow-import-dir", i10Root, "--json"], form);
    assert.equal(r.code, 0, `form failed: ${form} -> ${r.stdout} ${r.stderr}`);
  }
  const dynNoFs = await runCliAsync(["eval", "--no-fs", "--json"], 'p = "ok.glb"\nm = load(p)');
  assert.equal(dynNoFs.code, 1);
  assert.ok(
    JSON.parse(dynNoFs.stdout.trim()).error.includes("filesystem access disabled by --no-fs: cannot load 'ok.glb'"),
    dynNoFs.stdout
  );

  // Live single-process symlink-swap (var, paren, fn) & deleted ephemeral file
  if (process.platform !== "win32") {
    const swapVar = join(i10Root, "swap_var.glb");
    const swapParen = join(i10Root, "swap_paren.glb");
    const swapFn = join(i10Root, "swap_fn.glb");
    const ephemeral = join(i10Root, "ephemeral.glb");
    for (const f of [swapVar, swapParen, swapFn, ephemeral]) fsMod.writeFileSync(f, i10BoxGlb);

    await new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [cli, "mcp", "--root", i10Root], { stdio: ["pipe", "pipe", "pipe"] });
      let buf = "";
      let err = "";
      const pending = [];
      child.stderr.on("data", (d) => (err += d.toString()));
      child.stdout.on("data", (d) => {
        buf += d.toString();
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (line && pending.length > 0) pending.shift()(JSON.parse(line));
        }
      });
      child.on("error", reject);
      const sendReq = (id, code) =>
        new Promise((res) => {
          pending.push(res);
          child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method: "tools/call", params: { name: "eval", arguments: { code } } }) + "\n");
        });
      (async () => {
        const r1 = await sendReq(1, 'p = "swap_var.glb"\na = load(p)');
        const r2 = await sendReq(2, 'a = load(("swap_paren.glb"))');
        const r3 = await sendReq(3, 'def ld(x) = load(x)\na = ld("swap_fn.glb")');
        const r4 = await sendReq(4, 'a = load("ephemeral.glb")');
        assert.equal(r1.result.isError, false, JSON.stringify(r1));
        assert.equal(r2.result.isError, false, JSON.stringify(r2));
        assert.equal(r3.result.isError, false, JSON.stringify(r3));
        assert.equal(r4.result.isError, false, JSON.stringify(r4));
        for (const f of [swapVar, swapParen, swapFn]) {
          fsMod.unlinkSync(f);
          fsMod.symlinkSync(i10SecretGlb, f);
        }
        fsMod.unlinkSync(ephemeral);
        const s1 = await sendReq(5, 'p = "swap_var.glb"\na = load(p)');
        const s2 = await sendReq(6, 'a = load(("swap_paren.glb"))');
        const s3 = await sendReq(7, 'def ld(x) = load(x)\na = ld("swap_fn.glb")');
        const s4 = await sendReq(8, 'a = load("ephemeral.glb")');
        for (const [tag, resp] of [["var_swap", s1], ["paren_swap", s2], ["fn_swap", s3]]) {
          assert.equal(resp.result.isError, true, `${tag}: ${JSON.stringify(resp)}`);
          assert.ok(resp.result.content[0].text.includes("sandbox violation"), `${tag}: ${JSON.stringify(resp)}`);
        }
        assert.equal(s4.result.isError, true, `ephemeral: ${JSON.stringify(s4)}`);
        assert.ok(s4.result.content[0].text.includes("No such file or directory"), `ephemeral: ${JSON.stringify(s4)}`);
        child.stdin.end();
        child.once("close", (code) => (code === 0 ? resolve() : reject(new Error(err))));
      })().catch((e) => {
        child.kill();
        reject(e);
      });
    });
  }

  // BLOCKING-3: mid-array atomic write failure + tx("undo") after failed fused eval
  const atomDir = join(i10Base, "atomic");
  fsMod.mkdirSync(atomDir, { recursive: true });
  const existingDir = join(atomDir, "existing_dir.glb");
  fsMod.mkdirSync(existingDir, { recursive: true });
  const atomReqs = [
    { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "eval", arguments: { code: "a = box(4,4,4)", export: ["first.glb", "missing_sub/second.glb"] } } },
    { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "inspect", arguments: {} } },
    { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "eval", arguments: { code: "b = box(4,4,4)", export: ["first.glb", "existing_dir.glb"] } } },
    { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "tx", arguments: { action: "undo" } } },
  ];
  const atomResps = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [cli, "mcp", "--root", atomDir], { stdio: ["pipe", "pipe", "pipe"] });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d.toString()));
    child.stderr.on("data", (d) => (err += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => (code !== 0 ? reject(new Error(err)) : resolve(out.trim().split("\n").map((l) => JSON.parse(l)))));
    child.stdin.write(atomReqs.map((r) => JSON.stringify(r)).join("\n") + "\n");
    child.stdin.end();
  });
  assert.equal(atomResps[0].result.isError, true);
  assert.equal(existsSync(join(atomDir, "first.glb")), false);
  assert.ok(atomResps[1].result.content[0].text.includes("parts=0"), atomResps[1].result.content[0].text);
  assert.equal(atomResps[2].result.isError, true);
  assert.equal(existsSync(join(atomDir, "first.glb")), false);
  assert.equal(atomResps[3].result.isError, true, "failed fused eval must not leave undo entry");

  // BLOCKING-4: all 6 content-fingerprint delta probes on JS MCP
  const fpProbes = [
    ["color", "p = box(10,10,10) | color((0.2,0.4,0.8))", "p = box(10,10,10) | color((0.9,0.1,0.1))"],
    ["mat", 'p = box(10,10,10) | mat("steel", color=(0.5,0.5,0.5), metallic=0.9, roughness=0.2)', 'p = box(10,10,10) | mat("copper", color=(0.8,0.4,0.3), metallic=0.3, roughness=0.7)'],
    ["meta", 'p = box(10,10,10) | pivot(0,0,0) | socket("s1", at=(0,0,1)) | extras(k=1) | intent("fit")', 'p = box(10,10,10) | pivot(1,2,3) | socket("s1", at=(0,0,2)) | extras(k=2) | intent("seal")'],
    ["standalone_socket", "p = box(10,10,10)", 'socket("mount_top", pos=(0,0,10))'],
    ["sub_rounding_move_m", 'units("m")\np = box(1,1,1, z0=0)', "p = p | move(0.004, 0, 0)"],
    ["mirror_cone_flip_z", "p = cone(5, 0, 10, z0=0)", "p = cone(5, 0, 10, z0=0) | mirror(z, union=false)"],
  ];
  for (const [label, c1, c2] of fpProbes) {
    const rProbe = await new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [cli, "mcp"], { stdio: ["pipe", "pipe", "pipe"] });
      let out = "";
      let err = "";
      child.stdout.on("data", (d) => (out += d.toString()));
      child.stderr.on("data", (d) => (err += d.toString()));
      child.on("error", reject);
      child.on("close", (code) => (code !== 0 ? reject(new Error(err)) : resolve(out.trim().split("\n").map((l) => JSON.parse(l)))));
      child.stdin.write(
        [
          { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "eval", arguments: { code: c1 } } },
          { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "eval", arguments: { code: c2 } } },
        ]
          .map((r) => JSON.stringify(r))
          .join("\n") + "\n"
      );
      child.stdin.end();
    });
    const t2 = rProbe[1].result.content[0].text;
    assert.equal(t2.includes("(delta: +0 ~0 -0 ="), false, `${label}: ${t2}`);
    assert.equal(t2.includes("unchanged: p"), false, `${label}: ${t2}`);
  }

  // NON-BLOCKING-3: 4 Rust == JS MCP parity fixes
  const parDir = join(i10Base, "parity");
  fsMod.mkdirSync(parDir, { recursive: true });
  const parReqs = [
    { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "eval", arguments: { code: "a = box(10,10,10, z0=0)\nb = box(10,10,10, at=(20,0,0), z0=0)" } } },
    { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "export", arguments: { path: "scene.3mf", scene: true } } },
    { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "inspect", arguments: { topic: "   " } } },
    { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "export", arguments: { path: "only.svg" } } },
    { jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "export", arguments: { inline: true, size: 96 } } },
    { jsonrpc: "2.0", id: 6, method: "tools/call", params: { name: "export", arguments: { path: "small.png", inline: true, size: 96 } } },
  ];
  const parResps = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [cli, "mcp", "--root", parDir], { stdio: ["pipe", "pipe", "pipe"] });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d.toString()));
    child.stderr.on("data", (d) => (err += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => (code !== 0 ? reject(new Error(err)) : resolve(out.trim().split("\n").map((l) => JSON.parse(l)))));
    child.stdin.write(parReqs.map((r) => JSON.stringify(r)).join("\n") + "\n");
    child.stdin.end();
  });
  assert.ok(parResps[1].result.content[0].text.includes("V=16") && parResps[1].result.content[0].text.includes("vol=2000.000"), parResps[1].result.content[0].text);
  assert.equal(parResps[2].result.isError, true);
  assert.equal(
    parResps[2].result.content[0].text,
    "ERR: unknown spec topic or symbol '' (valid topics: hardsurface, nature, deform, curves, uv, remesh, scene, print)"
  );
  assert.equal(parResps[3].result.content[0].text, "OK drew engineering blueprint 'only.svg'");
  assert.ok(parResps[4].result.content[0].text.includes("128x128"), parResps[4].result.content[0].text);
  assert.equal(Buffer.from(parResps[4].result.content[1].data, "base64").readUInt32BE(16), 128);
  assert.ok(parResps[5].result.content[0].text.includes("128x128"), parResps[5].result.content[0].text);
  assert.equal(Buffer.from(parResps[5].result.content[1].data, "base64").readUInt32BE(16), 128);

  console.log("PASS 12/12: Issue #10 Draft-07 schema, fused eval+export, delta observe, inline PNG, --no-fs/--allow-import-dir/--root & Round-2 regressions");
} finally {
  rmSync(tmp, { recursive: true, force: true });
}

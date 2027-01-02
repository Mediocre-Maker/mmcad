// Native == WASM bit-exact .glb check for the opt-in `mmcad-model` feature (not part of `npm test`).
//
//   CARGO_TARGET_DIR=... cargo build --release --locked -p mmcad-cli --features mmcad-model
//   CARGO_TARGET_DIR=... RUSTFLAGS="--remap-path-prefix=$HOME=/home" cargo build --locked --profile wasm-release --target wasm32-unknown-unknown -p mmcad-wasm --features mmcad-model
//   CARGO_TARGET_DIR=... node tests/model_wasm.mjs

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const target = process.env.CARGO_TARGET_DIR ?? fileURLToPath(new URL("../target", import.meta.url));
const native = join(target, "release", process.platform === "win32" ? "mmcad.exe" : "mmcad");
const wasmPath = join(target, "wasm32-unknown-unknown/wasm-release/mmcad_wasm.wasm");

const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath), {});
const w = instance.exports;
const sha256 = (buf) => createHash("sha256").update(buf).digest("hex");

const readResult = () =>
  Buffer.from(new Uint8Array(w.memory.buffer, w.mmcad_result_ptr(), w.mmcad_result_len()).slice());
const putStr = (s) => {
  const bytes = Buffer.from(s, "utf8");
  const ptr = w.mmcad_alloc(bytes.length);
  new Uint8Array(w.memory.buffer, ptr, bytes.length).set(bytes);
  return [ptr, bytes.length];
};

const script = `
units(mm)
torso = station_loft(
  [(84,15,9,10.5,2.2),(102,13,9,8.5,2.3),(126,16.5,11.5,10.5,2.5),(142,12,6.5,8.5,2.1),(146,6.2,5.6,6.6,2.0)],
  segs=32,
  rings=33,
  open="end",
  folds=[
    ([(90,-18),(106,-10),(124,-16)], 6.5, 0.9),
    ([(90,22),(108,14),(126,20)], 6.5, 0.8),
    ([(92,168),(112,180),(130,170)], 7.0, -0.55)
  ]
) | mat("tunic", color=(0.24, 0.36, 0.56), metallic=0.0, roughness=0.78)
neck = station_loft(
  [(146,6.2,5.6,6.6,2.0),(154,5.6,5.4,6.0,2.0)],
  start_ring=ring_of(torso, "end"),
  rings=5
) | mat("skin", color=(0.82, 0.66, 0.56), metallic=0.0, roughness=0.62)
body = weld([torso, neck])

_lp = bezier([(-21.5,0.0,134),(-28.0,-2.5,125),(-32.5,-6.5,112),(-35.0,-11.0,101)], segs=24)
left_sleeve = station_loft(
  [(0,5.8,5.4,5.4,2.0),(18,4.9,4.6,4.6,2.0),(36,4.2,4.0,4.0,2.0)],
  path=_lp,
  segs=32,
  rings=25,
  open="end",
  folds=[
    ([(6,-25),(18,10),(30,38)], 4.8, 0.72),
    ([(9,150),(20,178),(31,-162)], 4.4, -0.45)
  ]
) | hem(end="end", thickness=1.0, turn=5.5, flare=0.65)
  | mat("sleeve_cloth", color=(0.28, 0.41, 0.62), metallic=0.0, roughness=0.80)

_rp = bezier([(21.5,0.0,134),(28.0,-2.5,125),(32.5,-6.5,112),(35.0,-11.0,101)], segs=24)
right_sleeve = station_loft(
  [(0,5.8,5.4,5.4,2.0),(18,4.9,4.6,4.6,2.0),(36,4.2,4.0,4.0,2.0)],
  path=_rp,
  segs=32,
  rings=25,
  open="end",
  folds=[
    ([(6,20),(18,-15),(30,-42)], 4.8, 0.72),
    ([(9,-155),(20,-176),(31,158)], 4.4, -0.45)
  ]
) | hem(end="end", thickness=1.0, turn=5.5, flare=0.65)
  | mat("sleeve_cloth", color=(0.28, 0.41, 0.62), metallic=0.0, roughness=0.80)
assert clearance(body, left_sleeve) > 0.0, "left sleeve clear of torso"
assert clearance(body, right_sleeve) > 0.0, "right sleeve clear of torso"
`;

const dir = mkdtempSync(join(tmpdir(), "mmcad-model-wasm-"));
try {
  for (const [label, quantize] of [["raw", false], ["quantized", true]]) {
    const outPath = join(dir, `${label}.glb`);
    const cliArgs = ["eval", "--strict", "--scene", ...(quantize ? ["--quantize"] : []), "--out", outPath, "--json"];
    const n = spawnSync(native, cliArgs, { input: script, encoding: "utf8", maxBuffer: 1 << 26 });
    assert.equal(n.status, 0, `${label} native failed: ${n.stdout}\n${n.stderr}`);
    const nativeBuf = readFileSync(outPath);

    const sid = w.mmcad_session_new();
    const [sp, sl] = putStr(script);
    w.mmcad_session_eval(sid, sp, sl, 0, 1);
    const evalRes = readResult().toString("utf8");
    assert.equal(w.mmcad_result_is_err(), 0, `${label} wasm eval failed: ${evalRes}`);

    const [ep, el] = putStr("glb");
    const flags = quantize ? 3 : 1; // bit 0: scene, bit 1: quantize
    w.mmcad_session_export_opts(sid, ep, el, 0, 0, 0, flags, 0, 0);
    const wasmBuf = readResult();
    assert.equal(w.mmcad_result_is_err(), 0, `${label} wasm export failed: ${wasmBuf.toString("utf8")}`);
    w.mmcad_session_free(sid);

    const nHash = sha256(nativeBuf);
    const wHash = sha256(wasmBuf);
    assert.equal(nHash, wHash, `${label} GLB SHA-256 mismatch: native=${nHash} (${nativeBuf.length}B) vs wasm=${wHash} (${wasmBuf.length}B)`);
    console.log(`PASS ${label}: Native == WASM bytes=${nativeBuf.length} sha256=${nHash}`);
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}

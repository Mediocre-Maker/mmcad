// Native == WASM check for the opt-in `compare` feature (not part of `npm test`).
//
//   cargo build --release -p mmcad-cli --features compare
//   cargo build --profile wasm-release --target wasm32-unknown-unknown -p mmcad-wasm --features compare
//   node tests/compare_wasm.mjs
//
// Set CARGO_TARGET_DIR if the build output is not in ./target.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const target = process.env.CARGO_TARGET_DIR ?? fileURLToPath(new URL("../target", import.meta.url));
const native = join(target, "release", process.platform === "win32" ? "mmcad.exe" : "mmcad");
const wasmPath = join(target, "wasm32-unknown-unknown/wasm-release/mmcad_wasm.wasm");
const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath), {});
const w = instance.exports;
assert.ok(w.mmcad_compare, "the WASM file was built without --features compare");

const result = () => Buffer.from(new Uint8Array(w.memory.buffer, w.mmcad_result_ptr(), w.mmcad_result_len()).slice());
const put = (data) => {
  const bytes = Buffer.from(data);
  const ptr = w.mmcad_alloc(bytes.length);
  new Uint8Array(w.memory.buffer, ptr, bytes.length).set(bytes);
  return [ptr, bytes.length];
};

const dir = mkdtempSync(join(tmpdir(), "mmcad-compare-"));
const run = (...args) => spawnSync(native, args, { encoding: "utf8", maxBuffer: 1 << 26 });
try {
  const script = (x) => `
ball = sphere(8) | scale(1, 1.15, 1.25) | mat("skin", color=(0.8, 0.7, 0.6))
cap = sphere(8.6) | scale(1, 1.15, 1.25) | cut(box(40, 40, 40, z0=-40) | rot(18, 0, 0) | move(0, 0, ${x})) | mat("hair", color=(0.4, 0.3, 0.2))`;
  for (const [name, x] of [["ref", 2], ["model", 3.3]]) {
    const r = run("eval", "-e", script(x), "--scene", "--out", join(dir, `${name}.glb`), "--json");
    assert.equal(r.status, 0, r.stdout);
  }
  const views = JSON.stringify({
    size: 700,
    regions: { hair: ["hair"], skin: ["skin"] },
    views: [
      { name: "front" },
      { name: "quarter", yaw: 35, pitch: 4 },
      { name: "tilted", yaw: -117.3, pitch: 21.7, roll: 13.1 },
      { name: "back", yaw: 180 },
    ],
  });
  const limits = JSON.stringify({ limits: [{ view: "*", metric: "inner_max:hair|skin", max: 1 }] });
  writeFileSync(join(dir, "views.json"), views);
  writeFileSync(join(dir, "limits.json"), limits);

  const args = ["compare", join(dir, "model.glb"), "--ref", join(dir, "ref.glb"), "--views", join(dir, "views.json"),
    "--limits", join(dir, "limits.json"), "--json"];
  const n = run(...args);
  assert.equal(n.status, 2, n.stdout + n.stderr);
  assert.ok(JSON.parse(n.stdout).violations.length > 0);
  assert.equal(run(...args, "--overlay", dir).status, 2);

  const inputs = [readFileSync(join(dir, "model.glb")), readFileSync(join(dir, "ref.glb")), views, limits].map(put);
  w.mmcad_compare(...inputs.flat());
  const json = result().toString("utf8");
  assert.equal(w.mmcad_result_is_err(), 0, json);
  assert.equal(json, n.stdout.trim());
  for (const [i, name] of ["front", "quarter", "tilted", "back"].entries()) {
    w.mmcad_compare_overlay(i);
    assert.equal(w.mmcad_result_is_err(), 0);
    assert.ok(result().equals(readFileSync(join(dir, `${name}.png`))), `overlay ${name} differs`);
  }

  // Label pictures instead of the reference, a part hidden by yaw, and a sweep.
  const more = JSON.parse(views);
  Object.assign(more, {
    measure: 0.02,
    frame: { center: [0, 0, 0], height: 0.03 },
    colors: { empty: ["#ffffff"], hair: ["#332211"], skin: ["#ddbb99"], other: ["#000000"] },
  });
  writeFileSync(join(dir, "views.json"), JSON.stringify(more));
  const drawn = run("compare", join(dir, "ref.glb"), "--ref", join(dir, "ref.glb"), "--views", join(dir, "views.json"), "--labels", join(dir, "shown"), "--json");
  assert.equal(drawn.status, 0, drawn.stdout);
  more.views.forEach((v) => (v.ref = `shown/${v.name}.png`));
  more.hidden = [{ parts: ["*"], from: 200, to: 230 }];
  more.sweep = { size: 200, step: 2 };
  writeFileSync(join(dir, "views.json"), JSON.stringify(more));
  const pictured = run("compare", join(dir, "model.glb"), "--views", join(dir, "views.json"), "--json");
  assert.equal(pictured.status, 0, pictured.stdout + pictured.stderr);
  assert.equal(JSON.parse(pictured.stdout).sweep.jumps.length, 2);
  for (const v of more.views) {
    w.mmcad_compare_picture(...put(v.ref), ...put(readFileSync(join(dir, v.ref))));
    assert.equal(w.mmcad_result_is_err(), 0);
  }
  const job = [readFileSync(join(dir, "model.glb")), "", JSON.stringify(more), ""].map((x) => (x.length ? put(x) : [0, 0]));
  w.mmcad_compare(...job.flat());
  const again = result().toString("utf8");
  assert.equal(w.mmcad_result_is_err(), 0, again);
  assert.equal(again, pictured.stdout.trim());
  // The pictures were for that call only.
  w.mmcad_compare(...job.flat());
  assert.equal(w.mmcad_result_is_err(), 1);
  assert.match(result().toString("utf8"), /was not given/);

  console.log(`PASS compare: Native == WASM (JSON ${json.length} and ${again.length} bytes, 4 overlays, 4 pictures, a sweep)`);
} finally {
  rmSync(dir, { recursive: true, force: true });
}

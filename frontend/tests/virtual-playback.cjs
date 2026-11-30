const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const ts = require("typescript");

const source = fs.readFileSync(path.resolve(__dirname, "../src/hooksVirtual.ts"), "utf8");
const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } });
function player(ranges, loop = false) {
  const hooks = { useRef: current => ({ current }), useCallback: fn => fn, useEffect: fn => fn() };
  const exports = {};
  let tick;
  new Function("require", "exports", "requestAnimationFrame", "cancelAnimationFrame", compiled.outputText)(
    name => name === "react" ? hooks : {}, exports, fn => { tick = fn; return 1; }, () => {});
  const el = { currentTime: 0, paused: true, ended: false, seeking: false,
    pause() { this.paused = true; }, play() { this.paused = false; this.ended = false; return Promise.resolve(); } };
  const pieces = exports.layout(ranges.map(([b0, b1]) => ({ b0, b1, kind: "main" })));
  return { ...exports.usePiecePlayback({ current: el }, pieces, loop), el, tick: () => tick() };
}

test("cold open, repeated material and caption clock follow edit order", () => {
  const p = player([[10, 12], [4, 8], [10, 12]]);
  p.seek(0);
  assert.equal(p.el.currentTime, 10);
  assert.equal(p.dur, 8);
  p.el.play();
  p.el.currentTime = 11.99;
  p.tick();
  assert.deepEqual(p.clock.current, { base: 4, v: 2, dur: 8 });
  p.seek(6.5);
  assert.deepEqual(p.clock.current, { base: 10.5, v: 6.5, dur: 8 });
  p.el.currentTime = 12;
  p.tick();
  assert.equal(p.el.paused, true);
});

test("native end of source resumes the next piece; virtual loop returns to its start", () => {
  const p = player([[8, 10], [1, 3]], true);
  p.seek(0);
  p.el.currentTime = 10;
  p.el.ended = true;
  p.tick();
  assert.equal(p.el.currentTime, 1);
  assert.equal(p.el.paused, false);
  p.el.currentTime = 3;
  p.tick();
  assert.deepEqual(p.clock.current, { base: 8, v: 0, dur: 4 });
});

test("scrubbing clamps to clip boundaries; empty plans never seek the source", () => {
  const p = player([[5, 9]]);
  p.seek(-5);
  assert.equal(p.el.currentTime, 5);
  p.seek(25);
  assert.ok(Math.abs(p.el.currentTime - 8.99) < 1e-9);
  const empty = player([]);
  empty.seek(200);
  empty.tick();
  assert.equal(empty.el.currentTime, 0);
  assert.equal(empty.dur, 0);
});

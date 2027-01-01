// A workflow from before 'memory_until' and 'match_detail' offers the better join, and only then. node tests/test_better_join.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

let extension, said;
globalThis.app = { registerExtension: e => extension = e };
globalThis.change = (node, ...pairs) => { for (const [w, value] of pairs) w.value = value; };
globalThis.say = text => text;
globalThis.Row = class { say(...words) { said = words; } };
const code = readFileSync(new URL("../web/better_join.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
await import("data:text/javascript," + encodeURIComponent(code));

const load = async (kind, values) => {
  said = null;
  const node = { comfyClass: kind, graph: {}, widgets: [["memory_noise", .08], ["memory_until", .5], ["more", null], ["match_detail", 1]].map(([name, value]) => ({ name, value, ...name === "more" ? { serialize: false } : {} })) };
  node.onConfigure = function () { if (values.length < 3) { this.widgets[1].value = values[1] ?? 1; this.widgets[3].value = 0; } };      // as continued.js does
  extension.nodeCreated(node);
  node.onConfigure({ widgets_values: values });
  await new Promise(r => setTimeout(r, 5));
  return node;
};
for (const kind of ["MAGI2HomeScenes", "MAGI2HomeContinue"]) {
  let node = await load(kind, [.08]);
  assert.equal(said.length, 2);
  said[1][1]();
  assert.deepEqual(node.widgets.map(w => w.value), [.08, .5, null, 1]);
  assert.deepEqual(said, [""]);
  node = await load(kind, [.08, .7]);                                // memory_until was chosen: it stays
  said[1][1]();
  assert.deepEqual(node.widgets.map(w => w.value), [.08, .7, null, 1]);
  await load(kind, [.08, 1, 0]);                                     // saved with a version that knows both: somebody wanted this
  assert.equal(said, null);
}
console.log("all right");

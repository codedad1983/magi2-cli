// Workflows saved before 'together', 'memory_until' and 'match_detail' came make the same clip as then; what was saved with them stays. node tests/test_continued.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

let extension;
const code = readFileSync(new URL("../web/continued.js", import.meta.url), "utf8").replace(/^import .*$/m, "");
vm.runInNewContext(code, { app: { registerExtension(e) { extension = e; } } });
const START = { memory_noise: .08, memory_until: .5, together: 10, match_detail: 1 }, names = Object.keys(START);
const load = (kind, values) => {
  const node = { comfyClass: kind, widgets: names.map(name => ({ name, value: START[name] })), onConfigure(saved) { saved.widgets_values?.forEach((v, i) => { this.widgets[i].value = v; }); } };
  extension.nodeCreated(node);
  if (values) node.onConfigure({ widgets_values: values });
  return node.widgets.map(w => w.value);
};
for (const kind of ["MAGI2HomeScenes", "MAGI2HomeContinue"]) {
  assert.deepEqual(load(kind), [.08, .5, 10, 1]);                    // a new node
  assert.deepEqual(load(kind, [.08]), [.08, 1, 0, 0]);               // saved before all three
  assert.deepEqual(load(kind, [.08, .7, 0, 1]), [.08, .7, 0, 1]);    // saved with 0: every scene by itself, as before
  assert.deepEqual(load(kind, [.08, .7, 9, .5]), [.08, .7, 9, .5]);
}
assert.deepEqual(load("MAGI2HomeKSampler", [.08]), [.08, .5, 10, 1]);
const decode = { comfyClass: "MAGI2HomeDecode", widgets: [["video", "all"], ["drop_last_frames", true], ["treble_db", 0], ["even_loudness", false], ["decoding", "auto"]].map(([name, value]) => ({ name, value })) };
extension.nodeCreated(decode);
decode.onConfigure({ widgets_values: ["all", true, 0, false, "fast"] }); assert.equal(decode.widgets[4].value, "auto");       // saved with it: ComfyUI's own onConfigure sets it, not ours
decode.onConfigure({ widgets_values: ["all", true] }); assert.equal(decode.widgets[4].value, "same as before");
console.log("old workflows make the same clip as before");

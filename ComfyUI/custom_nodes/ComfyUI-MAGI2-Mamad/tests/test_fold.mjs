// What 'More settings' folds away: the advanced values, those that the workflow names in properties.magi2_fold, and never one that was changed. node tests/test_fold.mjs
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { say } from "../web/words.js";

let extension;
globalThis.say = say;
globalThis.LiteGraph = {};
globalThis.app = { registerExtension: e => { extension = e; }, ui: { settings: { getSettingValue: () => false } } };
await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/fold.js", import.meta.url), "utf-8").replace(/^import .*$/gm, "")));

function make(properties, values = {}) {                             // as ComfyUI does it: make the node, then load what is saved
  const w = (name, value, advanced) => ({ name, value, options: advanced ? { advanced } : {} });
  const node = {
    comfyClass: "MAGI2HomeKSamplerAdvanced", size: [500, 300], inputs: [], properties: {},
    widgets: [w("add_noise", "enable", true), w("noise_seed", 42), w("steps", 8), w("cfg", 1), w("bits", "auto")],
    addWidget(type, name, value, callback) { const b = { name, callback, options: {} }; this.widgets.push(b); return b; },
    computeSize() { return [500, 30 + 20 * this.widgets.filter(x => !x.hidden).length]; },
    setSize(size) { this.size = size; }, isInputConnected: () => false, onConfigure() {},
  };
  extension.nodeCreated(node);
  Object.assign(node.properties, properties);
  for (const x of node.widgets) if (x.name in values) x.value = values[x.name];
  node.onConfigure({ properties });
  return node;
}
const seen = node => node.widgets.filter(x => !x.hidden && x.name !== "more_settings").map(x => x.name), press = node => node.widgets.at(-1).callback();
const magi2_fold = { cfg: 1, bits: "2.25*8" };

assert.deepEqual(seen(make({})), ["noise_seed", "steps", "cfg", "bits"]);
const main = make({ magi2_fold }, { bits: "2.25*8" });
assert.deepEqual(seen(main), ["noise_seed", "steps"]);
assert.match(main.widgets.at(-1).label, /\(3\)/);
press(main); assert.deepEqual(seen(main), ["add_noise", "noise_seed", "steps", "cfg", "bits"]);
main.widgets.find(x => x.name === "cfg").value = 3;
press(main); assert.deepEqual(seen(main), ["noise_seed", "steps", "cfg"]);       // changed: stays in sight
assert.deepEqual(seen(make({ magi2_fold }, { bits: "1.58*8" })), ["noise_seed", "steps", "bits"]);
assert.deepEqual(seen(make({ magi2_fold: { gone: 1 } })), ["noise_seed", "steps", "cfg", "bits"]);

// the older Mamad-Attn shows its version, and the saved name stays
const attention = { comfyClass: "MAGI2HomeAttention", size: [400, 0], inputs: [], isInputConnected: () => false, addWidget(type, name) { const w = { type, name, options: {} }; this.widgets.push(w); return w; }, computeSize: () => [300, 100], setSize() {},
  widgets: [{ name: "method", value: "mamad", options: {} }, { name: "first_step", value: 0, options: { advanced: true } }] };
extension.nodeCreated(attention);
assert.deepEqual(["mamad", "mamad 0.7", "sol", null].map(attention.widgets[0].options.getOptionLabel), ["mamad 0.5", "mamad 0.7", "sol", ""]); assert.equal(attention.widgets[0].value, "mamad");

// a copied node with a text box keeps its height, also when a folded setting was changed and so is shown in the copy
function text() {
  const node = {
    comfyClass: "MAGI2HomeScenes", size: [400, 0], inputs: [], isInputConnected: () => false,
    widgets: [{ name: "scenes", type: "customtext", value: "", options: {} }, ...["a", "b", "c"].map(name => ({ name, type: "number", value: 1, options: { advanced: true } }))],
    addWidget(type, name) { const w = { type, name, options: {} }; this.widgets.push(w); return w; },
    computeSize() { return [300, 100 + 20 * this.widgets.filter(w => !w.hidden).length]; }, setSize(size) { this.size = [...size]; },
    configure(saved) {                                               // as ComfyUI does it: size and values, a word about every input, and the end
      this.size = [...saved.size];
      this.widgets.slice(0, 4).forEach((w, i) => { w.value = saved.values[i]; });
      this.showAdvanced = saved.showAdvanced;
      this.onConnectionsChange?.();
      this.onConfigure?.(saved);
    },
  };
  extension.nodeCreated(node);
  return node;
}
const first = text(); assert.equal(first.size[1], 140);               // the text and the button
const saved = { size: [400, 300], values: ["A keeper.", 2, 3, 1], showAdvanced: false };
let copy = text(); copy.configure(saved); assert.deepEqual(copy.widgets.filter(w => !w.hidden).map(w => w.name), ["scenes", "a", "b", "more_settings"]);
assert.equal(copy.size[1], 300);
for (let i = 0; i < 3; i++) { const next = text(); next.configure({ ...saved, size: copy.size }); copy = next; } assert.equal(copy.size[1], 300);
const small = text(); small.configure({ ...saved, size: [400, 100] }); assert.equal(small.size[1], 180);      // never less than it needs
app.configuringGraph = true; copy = text(); copy.configure(saved); assert.equal(copy.size[1], 300); app.configuringGraph = false;
copy.widgets[1].value = 1; copy.onConnectionsChange(); assert.equal(copy.size[1], 280);                       // later, a wire: the height goes along with the rows
console.log("ok");

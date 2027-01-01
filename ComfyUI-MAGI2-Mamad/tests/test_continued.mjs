// Workflows saved before 'together', 'memory_until' and 'match_detail' came make the same clip as then; what was saved with them stays. node tests/test_continued.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

let extension;
const code = readFileSync(new URL("../web/continued.js", import.meta.url), "utf8").replace(/^import .*$/gm, "").replace(/^export /gm, "");
const { helper } = await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/split_prompts.js", import.meta.url), "utf8")));
let graph;
vm.runInNewContext(code, { app: { registerExtension(e) { extension = e; } }, helper, root: () => graph, all: g => g.nodes });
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
const small = { comfyClass: "MAGI2HomeSmallSteps", widgets: [["small_steps", 1], ["scale", .5], ["upscaler", "v1"], ["detail", 0], ["light", 1]].map(([name, value]) => ({ name, value })) };
extension.nodeCreated(small);
small.onConfigure({ widgets_values: [1, .5, "v1", 0, 2.4] }); assert.equal(small.widgets[4].value, 1);
small.onConfigure({ widgets_values: [1, .5, "v1", 0] }); assert.equal(small.widgets[4].value, 0);          // saved before `light`: the same clip as then

// 'convert' (2.9.0): off in an old workflow only if it would change its texts, wherever they stand
const text = (kind, values, ...others) => {
  const names = kind === "MAGI2HomeTextEncode" ? ["text_encoder", "prompt", "keep", "convert"] : ["text_encoder", "prompts", "prompts.prompt_1", "prompts.prompt_2", "convert"], node = { comfyClass: kind, widgets: names.map(name => ({ name, value: name === "convert" ? "auto" : "" })), onConfigure(saved) { saved.widgets_values.forEach((v, i) => { this.widgets[i].value = v; }); } };
  extension.nodeCreated(node);
  if (values) node.onConfigure({ widgets_values: values });
  graph = { nodes: [node, ...others.map(value => ({ widgets: [{ name: "value", value }, { name: "n", value: 3 }] }))] };
  extension.afterConfigureGraph();
  return node.widgets.at(-1).value;
};
const ONE = "MAGI2HomeTextEncode", MORE = "MAGI2HomeTextEncodeSeveral";
for (const same of ["A fox.", "@Image1 and ref_2, @Ref_3, [00:01] <b> me@image1.example", "{a|b} fox"]) {
  assert.equal(text(ONE, ["q", same]), "auto", same); assert.equal(text(ONE, ["q", same, true], same), "auto"); assert.equal(text(MORE, ["q", "2", same, same]), "auto");
}
for (const other of ["<image_1> waves", "[Image 1]", "@img2", "@Image 1", "@图片1", "让@Image1走", "让ref_1走", '{"global_layer": {"context": "A fox."}}']) {
  assert.equal(text(ONE, ["q", other]), "off", other); assert.equal(text(ONE, ["q", "", true], other), "off", other); assert.equal(text(MORE, ["q", "2", "A fox.", other]), "off", other);
  assert.equal(text(ONE, ["q", other, true, "auto"], other), "auto"); assert.equal(text(ONE, null, other), "auto");          // saved with it, and a new node
}
console.log("old workflows make the same clip as before");

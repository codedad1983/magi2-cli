// 'Load Model' lists and fetches the missing files of 'Small Steps' too, with one press. node tests/test_download_together.mjs
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

class Element {
  constructor(tag) { this.tag = tag; this.children = []; }
  append(...some) { this.children.push(...some); }
  replaceChildren(...some) { this.children = some; }
  addEventListener() {}
  remove() {}
  get text() { return (this.textContent ?? "") + this.children.map(c => c.text ?? c).join(" "); }
  all(tag) { return [...(this.tag === tag ? [this] : []), ...this.children.flatMap(c => c.all?.(tag) ?? [])]; }
}
globalThis.document = { createElement: tag => new Element(tag) };
globalThis.requestAnimationFrame = () => 0; globalThis.cancelAnimationFrame = () => {};
const file = (name, size) => ({ name, size, begun: 0, does: "is needed", folder: "/models/x" });
const missing = {
  "": { missing: true, need: 135e9, have: [], weights: "ours", choices: [], folders: ["a"], files: [file("weights.safetensors", 135e9)], lora: { size: 1 } },
  upscaler: { missing: true, need: 60e6, choices: [], files: [file("wan2.2_latent_upscaler_v1_mamad8.safetensors", 60e6)] },
};
let asked = [], extension;
globalThis.api = { addEventListener() {}, fetchApi: async (path, how) => {
  const name = path.split("?for=")[1] ?? "";
  asked.push([how.method ?? "GET", path]);
  return { status: 200, json: async () => how.method ? { ...missing[name], job: { state: "stopped", files: [] } } : structuredClone(missing[name]) };
} };
globalThis.app = { registerExtension: e => extension = e, graph: { nodes: [] } };
await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/download.js", import.meta.url), "utf-8").replace(/^import .*$/gm, "")));

function node(comfyClass, widgets = []) {
  const it = { comfyClass, widgets, size: [400, 100], computeSize: () => [400, 100], setSize() {}, setDirtyCanvas() {}, addDOMWidget: (name, type, box) => { it.box = box; const w = { name }; widgets.push(w); return w; } };
  extension.nodeCreated(it);
  return it;
}
const ready = () => new Promise(r => setTimeout(r, 400));
const upscaler = () => ({ name: "upscaler", value: "wan2.2_latent_upscaler_v1_mamad8.safetensors" });
const model = node("MAGI2HomeLoadModel"), steps = [node("MAGI2HomeSmallSteps", [upscaler()]), node("MAGI2HomeSmallSteps", [upscaler()])];
await ready();
assert.match(model.box.text, /2 files/); assert.match(model.box.text, /latent_upscaler/); assert.match(model.box.text, /Download 135 GB/);
for (const s of steps) assert.match(s.box.text, /Download 60 MB/);

asked = [];
model.box.all("button").find(b => /^Download/.test(b.textContent)).onclick();
await ready();
assert.deepEqual(asked.filter(([how]) => how === "POST").map(([, path]) => path).sort(), ["/magi2_home/download", "/magi2_home/download?for=upscaler"]);

missing.upscaler = { ...missing.upscaler, missing: false, need: 0, files: [] };       // it has arrived, or another upscaler was chosen
extension.afterConfigureGraph(); await ready();
assert.match(model.box.text, /1 file/); assert.doesNotMatch(model.box.text, /latent_upscaler/);

// 'Choose Quality' makes small steps with Fast, and then needs the same file
missing.upscaler = { missing: true, need: 60e6, choices: [], files: [file("wan2.2_latent_upscaler_v1_mamad8.safetensors", 60e6)] };
const widget = (name, value) => ({ name, value }), quality = node("MAGI2HomeQuality", [widget("quality", "Fast"), widget("small_steps", -1)]);
await ready();
assert.match(quality.box.text, /Download 60 MB/);
for (const [choice, small, needs] of [["Good", -1, false], ["Good", 3, true], ["Fast", 0, false], ["Best", -1, false]]) {
  quality.widgets[0].value = choice; quality.widgets[1].value = small; quality.widgets[1].callback(); await ready();
  assert.equal(quality.widgets.some(w => w.name.startsWith("magi2_files")), needs, `${choice} ${small}`);
}
console.log("all right");

// Files from another folder: the dialog, what it sends, and the node that takes the new file. node tests/test_anywhere.mjs
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { say } from "../web/words.js";
class Element extends EventTarget {
  constructor(tag) { super(); this.tag = tag; this.children = []; this.value = ""; }
  append(...some) { this.children.push(...some); }
  replaceChildren(...some) { this.children = some; }
  showModal() { this.open = true; }
  close() { this.open = false; this.dispatchEvent(new Event("close")); }
  remove() { this.gone = true; }
  focus() {}
  get text() { return (this.textContent ?? "") + this.children.map(c => c.text ?? c).join(" "); }
  all(tag) { return [...(this.tag === tag ? [this] : []), ...this.children.flatMap(c => c.all?.(tag) ?? [])]; }
}
globalThis.document = { createElement: tag => new Element(tag), body: new Element("body") };
let sent = [], answer, extension, refreshed = 0;
globalThis.say = say;
globalThis.api = { fetchApi: async (path, how) => { sent.push([path, JSON.parse(how.body)]); return { status: 200, json: async () => structuredClone(answer) }; } };
globalThis.app = { registerExtension: e => extension = e, refreshComboInNodes: async () => refreshed++, graph: { nodes: [] } };
const module = text => "data:text/javascript," + encodeURIComponent(text), read = name => readFileSync(new URL("../web/" + name, import.meta.url), "utf-8");
const { addFiles, choose } = await import(module(read("anywhere.js").replace(/^import \{ (app|api|say) \}.*$/gm, "").replace('"./graph.js"', JSON.stringify(module(read("graph.js").replace(/^import .*$/m, ""))))));
const node = (comfyClass, ...widgets) => ({ comfyClass, widgets: widgets.map(([name, value]) => ({ name, value })) });
const wait = () => new Promise(r => setTimeout(r, 5)), path = '"D:\\my files\\x.safetensors"';

const lora = node("MAGI2HomeLoadLoRA", ["lora_name", "old"], ["strength_model", 1]), vae = node("VAELoader", ["vae_name", "x"]);
for (const n of [lora, vae]) extension.nodeCreated(n);
const menu = n => { const options = []; n.getExtraMenuOptions(null, options); return options.map(o => o.content); };
assert.deepEqual(menu(vae), []); app.graph.nodes = [lora, vae]; assert.deepEqual([menu(vae), menu(lora)], [["Files from another folder"], ["Files from another folder"]]);      // ComfyUI's own node only beside ours

answer = { files: [], added: [], errors: [] };
const dialog = addFiles(lora); await wait(); assert.ok(dialog.open); assert.deepEqual(sent, [["/magi2_home/anywhere", {}]]); assert.equal(refreshed, 0);
const [close, add] = dialog.all("button"), [box] = dialog.all("textarea");
answer = { added: [{ kind: "loras", says: "LoRA", name: "x.safetensors", new: true, problem: "" }], errors: [], files: [{ kind: "loras", says: "LoRA", name: "x.safetensors", path: "D:\\my files\\x.safetensors", state: "gone" }] };
box.value = path; add.onclick(); await wait();
assert.deepEqual(sent.at(-1)[1], { add: path }); assert.equal(refreshed, 1); assert.equal(lora.widgets[0].value, "x.safetensors"); assert.equal(box.value, "");
assert.match(dialog.text, /✓ x\.safetensors \(LoRA\)/); assert.match(dialog.text, /Not there now/);
dialog.all("button").at(-1).onclick(); await wait(); assert.deepEqual(sent.at(-1)[1], { remove: { kind: "loras", name: "x.safetensors" } }); assert.equal(refreshed, 2);
answer = { added: [], errors: ["There is no y in D:\\."], files: [] }; box.value = "D:\\y"; add.onclick(); await wait();
assert.match(dialog.text, /There is no y/); assert.equal(box.value, "D:\\y"); assert.equal(refreshed, 2);                                     // the path stays, to be corrected
answer = { error: "Only the page on the PC" }; add.onclick(); await wait(); assert.match(dialog.text, /Only the page/);
close.onclick(); assert.ok(dialog.gone);

const both = [{ kind: "loras", name: "a" }, { kind: "loras", name: "b" }]; choose(lora, both); assert.equal(lora.widgets[0].value, "x.safetensors");         // several: the user chooses
const model = node("MAGI2HomeLoadModel", ["experts", "auto"], ["trunk", "auto"]); choose(model, [...both, { kind: "experts", name: "w" }]); assert.deepEqual(model.widgets.map(w => w.value), ["w", "auto"]);
choose(null, both);
console.log("ok");

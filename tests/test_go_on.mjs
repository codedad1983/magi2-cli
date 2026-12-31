// Run with node tests/test_go_on.mjs. A finished clip offers to be continued, changed or improved: the example opens with the clip in it.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { say } from "../web/words.js";
const read = name => readFileSync(new URL("../" + name, import.meta.url), "utf8"), module = text => "data:text/javascript," + encodeURIComponent(text);
class Element {
  constructor() { this.children = []; this.style = {}; }
  append(...some) { this.children.push(...some); }
  replaceChildren(...some) { this.children = some; }
  addEventListener() {}
  remove() {}
}
globalThis.document = { createElement: () => new Element() };
globalThis.requestAnimationFrame = f => f(); globalThis.cancelAnimationFrame = () => {};
let extension, executed, opened, asked;
const graph = { getNodeById: id => graph.nodes.find(n => n.id === Number(id)) };
globalThis.app = { graph, registerExtension: e => extension = e, loadGraphData: async (...all) => { opened = all; } };
globalThis.api = { addEventListener: (_, f) => executed = f, fetchApi: async path => { asked = path; return { ok: true, json: async () => JSON.parse(read("workflows/" + path.split("/").at(-1))) }; } };
globalThis.say = say;
const { prompts } = await import(module(read("web/go_on.js").replace(/^import \{ (app|api|say) \}.*$/gm, "").replace(/^import \{ readable \}.*$/m, "const readable = () => {};").replace('"./graph.js"', JSON.stringify(module(read("web/graph.js").replace(/^import .*$/m, "")))).replace('"./row.js"', JSON.stringify(module(read("web/row.js").replace(/^import .*$/m, ""))))));
extension.setup();
const node = (id, comfyClass, widgets = []) => ({ id, comfyClass, widgets, graph, size: [500, 400], computeSize: () => [300, 100], setSize() {}, setDirtyCanvas() {}, addDOMWidget(name, type, box) { const w = { name, box }; this.widgets.push(w); return w; } });
const save = node(10, "SaveVideo"), text = node(2, "MAGI2HomeTextEncode", [{ name: "text_encoder", value: "mine.safetensors" }, { name: "prompt", value: "A dog." }]);
graph.links = { 1: { origin_id: 2 } }; save.inputs = [{ name: "video", link: 1 }];
const buttons = () => save.widgets[0]?.box.children[0].children ?? [], run = images => executed({ detail: { node: "10", output: { images } } }), wait = () => new Promise(r => setTimeout(r, 20));

graph.nodes = [save]; run([{ filename: "a.mp4", subfolder: "video", type: "output" }]); assert.equal(buttons().length, 0);          // a workflow without our nodes
graph.nodes = [save, text]; run([{ filename: "a.png", subfolder: "", type: "output" }]); assert.equal(buttons().length, 0);
run([{ filename: "a.mp4", subfolder: "video", type: "output" }]); assert.deepEqual(buttons().map(b => b.textContent), ["What next?", "Continue it", "Change some seconds", "Improve it", "×"]);
const of = type => opened[0].nodes.find(n => n.type === type).widgets_values;
buttons()[1].onclick(); await wait(); assert.match(asked, /magi2_home_continue_lora_8_steps\.json$/); assert.equal(of("LoadVideo")[0], "video/a.mp4 [output]"); assert.equal(of("MAGI2HomeTextEncode")[1], ""); assert.equal(opened[3], "Continue a clip");
run([{ filename: "b.mp4", subfolder: "", type: "output" }]);
for (const [i, name] of [[2, "change_seconds"], [3, "improve"]]) { buttons()[i].onclick(); await wait(); assert.ok(asked.endsWith(`magi2_home_${name}.json`)); assert.equal(of("LoadVideo")[0], "b.mp4 [output]"); assert.deepEqual(of("MAGI2HomeTextEncode").slice(0, 2), ["mine.safetensors", "A dog."]); }
buttons()[4].onclick(); assert.equal(save.widgets.length, 0); run([{ filename: "c.mp4", subfolder: "", type: "output" }]); assert.equal(save.widgets.length, 0);       // closed stays closed

// several clips of one run: each with its own prompt
const several = node(11, "SaveVideo"); several.inputs = save.inputs; graph.nodes = [several, text];
executed({ detail: { node: "11", output: { images: ["1", "2"].map(n => ({ filename: n + ".mp4", subfolder: "", type: "output" })) } } });
const row = () => several.widgets[0].box.children[0].children;
assert.equal(row()[0].textContent, "What next with clip 1 of 2?"); row()[4].onclick(); assert.equal(row()[0].textContent, "What next with clip 2 of 2?"); row()[3].onclick(); await wait(); assert.equal(of("LoadVideo")[0], "2.mp4 [output]");
const again = node(11, "SaveVideo"); graph.nodes = [again, text]; extension.afterConfigureGraph(); assert.match(again.widgets[0].box.children[0].children[0].textContent, /clip 1 of 2/); graph.nodes = [several, text];      // back in this tab
graph.id = "a"; executed({ detail: { node: "11", workflow_id: "b", output: { images: [{ filename: "x.mp4", subfolder: "", type: "output" }] } } }); assert.match(row()[0].textContent, /clip 2/);      // a run of another tab

// a block of ours: the clip saved behind it, and the clip saved inside it
const inside = node(12, "SaveVideo"), block = node(5, "a-block", [{ name: "prompt", value: "A block." }]), behind = node(13, "SaveVideo");
block.subgraph = { nodes: [inside, node(14, "MAGI2HomeKSampler")] }; behind.inputs = [{ name: "video", link: 5 }]; graph.links[5] = { origin_id: 5 }; graph.nodes = [block, behind];
for (const [id, at] of [["13", behind], ["5:12", block]]) {
  executed({ detail: { node: id, output: { images: [{ filename: id.at(-1) + ".mp4", subfolder: "", type: "output" }] } } });
  at.widgets.at(-1).box.children[0].children[3].onclick(); await wait(); assert.equal(of("LoadVideo")[0], id.at(-1) + ".mp4 [output]"); assert.equal(of("MAGI2HomeTextEncode")[1], "A block.");
}

// every example of ours: the prompt that made the clip is found
const NAMES = { MAGI2HomeTextEncode: ["text_encoder", "prompt"], CLIPTextEncode: ["text"], MAGI2HomeTextEncodeSeveral: ["text_encoder", "prompts", "prompts.prompt_1", "prompts.prompt_2"], MAGI2HomeCameraMove: ["move", "distance", "seconds", "easing", "prompt"] };
for (const file of readdirSync(new URL("../workflows/", import.meta.url)).filter(f => f.endsWith(".json"))) {
  const w = JSON.parse(read("workflows/" + file)), links = new Map(w.links.map(([id, origin_id]) => [id, { origin_id }])), g = { getLink: id => links.get(id), getNodeById: id => g.nodes.find(n => n.id === id) };
  g.nodes = w.nodes.map(n => ({ ...n, graph: g, comfyClass: n.type, widgets: (NAMES[n.type] ?? []).map((name, i) => ({ name, value: n.widgets_values[i] })) }));
  const saver = g.nodes.find(n => n.type === "SaveVideo"), texts = saver ? prompts(saver) : null;
  if (saver && !/idea|with_magi2|join|last_pass|mix_sound|home_cut/.test(file)) assert.ok(texts.length && texts.every(t => t.length > 20), file);
  if (/several_prompts/.test(file)) assert.equal(texts.length, 2);
}
console.log("ok");

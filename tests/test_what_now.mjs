// Run with node tests/test_what_now.mjs. Under a node that stopped: one sentence and the buttons that do what the message advises. The messages are read from the Python files, so a new wording there fails here.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { say } from "../web/words.js";
const root = new URL("../", import.meta.url), read = name => readFileSync(new URL(name, root), "utf8"), module = text => "data:text/javascript," + encodeURIComponent(text);
class Element {
  constructor() { this.children = []; this.style = {}; }
  append(...some) { this.children.push(...some); }
  replaceChildren(...some) { this.children = some; }
  addEventListener() {}
  remove() {}
}
globalThis.document = { createElement: () => new Element() };
globalThis.requestAnimationFrame = f => f(); globalThis.cancelAnimationFrame = () => {};
globalThis.window = { open: url => opened = url };
let extension, opened, runs = 0, copied, freed, shown, loaded;
Object.defineProperty(globalThis, "navigator", { value: { clipboard: { writeText: t => copied = t } }, configurable: true });
const on = {}, graph = { id: "a", links: {}, nodes: [], getNodeById: id => graph.nodes.find(n => n.id === Number(id)), add: n => { n.graph = graph; graph.nodes.push(n); }, remove: n => graph.nodes.splice(graph.nodes.indexOf(n), 1), serialize: () => ({}) };
let refuse = null;
const notices = new Map();
globalThis.app = { graph, registerExtension: e => e.name === "MAGI2Home.WhatNow" && (extension = e), extensionManager: { toast: { add() {}, dismiss: n => notices.delete(n), error: (_, what) => { const n = Math.random(); notices.set(n, what); return n; } } }, queuePrompt: () => runs++, canvas: { centerOnNode: n => shown = n, selectNode() {} }, loadGraphData: async (...all) => loaded = all };
globalThis.api = { addEventListener: (name, f) => on[name] = f, queuePrompt: async () => { if (refuse) throw refuse; }, fetchApi: async (path, how) => freed = [path, JSON.parse(how.body)] };
globalThis.LiteGraph = { createNode: type => node(99, type, type === "VAELoader" ? { vae_name: "" } : { file: "" }) };
globalThis.say = say;
const shared = module(read("web/graph.js").replace(/^import .*$/m, "")), row = module(read("web/row.js").replace(/^import .*$/m, ""));
const { advice, refused, unchosen, settle, CASES } = await import(module(read("web/what_now.js").replace(/^import \{ (app|api|say) \}.*$/gm, "").replace('"./graph.js"', JSON.stringify(shared)).replace('"./row.js"', JSON.stringify(row)).replace('"./messages.js"', JSON.stringify(module(read("web/messages.js").replace(/^import .*$/gm, ""))))));
extension.setup();

function node(id, type, values = {}, inputs = []) {
  return { id, type, comfyClass: type, graph, mode: 0, pos: [0, 0], size: [300, 200], widgets: Object.entries(values).map(([name, value]) => ({ name, value, options: {} })), inputs: inputs.map(([name, link = null]) => ({ name, link })),
    computeSize: () => [300, 100], setSize() {}, setDirtyCanvas() {}, addDOMWidget(name, kind, box) { const w = { name, box }; this.widgets.push(w); return w; },
    connect(from, to, slot) { to.inputs[slot].link = 1000 + this.id; graph.links[1000 + this.id] = { origin_id: this.id, target_id: to.id }; } };
}
const sampler = node(1, "MAGI2HomeKSampler", {}, [["latent_image", 1]]), latent = node(2, "MAGI2HomeEmptyLatent", { width: 896, height: 512, seconds: 5 }, [["first_frame", 2], ["last_frame"], ["vae"]]), picture = node(3, "LoadImage"), model = node(4, "MAGI2HomeLoadModel"), decode = node(5, "MAGI2HomeDecode", {}, [["samples", 3], ["vae"]]);
graph.nodes = [sampler, latent, picture, model, decode]; graph.links = { 1: { origin_id: 2 }, 2: { origin_id: 3 }, 3: { origin_id: 1 } };
const value = name => latent.widgets.find(w => w.name === name).value, names = found => found.slice(1).map(b => b[0]), press = (found, name) => found.find(b => b[0] === name)[1]();

// every case has a message in the code. {…} becomes a number or a name
const code = [...readdirSync(root), ...readdirSync(new URL("engine/", root)).map(f => "engine/" + f)].filter(f => f.endsWith(".py")).map(read).join("\n");
const lines = code.split("\n").map(l => l.replace(/\{size\}/g, "1024 x 576").replace(/\{[^{}]*\}/g, "7"));
for (const [what] of CASES) assert.ok(lines.some(l => what.test(l)) || what.test(code), `no message like ${what}`);

let a = advice(sampler, "The card ran out of memory in step 3. Choose a smaller or shorter clip, or close other programs that use the card. At 896 x 512, up to 4 s should fit. At 5 s, up to 832 x 480 should fit.");
assert.equal(a[0], "The card ran out of memory in step 3."); assert.deepEqual(names(a), ["Set 4 s", "Set 832×480", "Run again"]);
press(a, "Set 4 s"); assert.equal(value("seconds"), 4); press(a, "Set 832×480"); assert.deepEqual([value("width"), value("height")], [832, 480]); press(a, "Run again"); assert.equal(runs, 1);
assert.deepEqual(names(advice(sampler, "The card ran out of memory in step 1. Choose a smaller or shorter clip.")), ["Set 752×432", "Run again"]);
{
  const load = node(30, "MAGI2HomeLoadModel", { ram_gb: 0 }), before = graph.nodes; graph.nodes = [sampler, load];
  for (const [had, now, refused] of [[0, 16, 30.2], [40, 20, 30.2], [0, 5, 10.5]]) { load.widgets[0].value = had; a = advice(sampler, `Windows did not give ${refused} GB of RAM. Lower 'ram_gb' in 'Load Model', close other programs, or make the page file larger.`); press(a, `Set ram_gb ${now}`); assert.equal(load.widgets[0].value, now); }
  graph.nodes = before;
}
a = advice(sampler, "Width and height must be multiples of 16, not 900 x 500."); assert.deepEqual(names(a), ["Set 896×496"]); press(a, "Set 896×496"); assert.equal(value("height"), 496);
a = advice(sampler, "The first_frame is 1024 x 576, but the clip is 896 x 496. Both must have the same size: set width and height to that of the picture, or encode it again."); press(a, "Set 1024×576"); assert.equal(value("width"), 1024);
a = advice(latent, "A picture in first_frame or last_frame needs a VAE: add 'Load VAE', choose wan2.2_vae.safetensors and connect it to vae."); press(a, "Connect Load VAE");
const vae = graph.nodes.at(-1); assert.equal(vae.type, "VAELoader"); assert.equal(vae.widgets[0].value, "wan2.2_vae.safetensors"); assert.equal(latent.inputs[2].link, 1099);
graph.nodes = [sampler, latent, picture, model, decode, Object.assign(node(6, "SaveVideo", {}, [["video", 4]]), { comfyClass: "SaveVideo" }), node(7, "VAELoader", { vae_name: "x" }), node(8, "PreviewAny", {}, [["source", 5]])];
decode.inputs[1].link = 6; graph.links[4] = { origin_id: 5, target_id: 6 }; graph.links[5] = { origin_id: 1, target_id: 8 }; graph.links[6] = { origin_id: 7, target_id: 5 }; decode.outputs = [{ links: [4] }];
a = advice(decode, "Decoding failed: no memory\nThe clip is not lost. It was saved as /x/output/latents/MAGI-2_00007_.latent. To decode it later, connect 'MAGI-2 Home Load Latent' to 'MAGI-2 Home Decode'.");
assert.deepEqual(names(a), ["Decode it again"]); await a[1][1](); assert.equal(loaded[3], "Decode again"); assert.equal(graph.nodes.at(-1).widgets[0].value, "MAGI-2_00007_.latent"); assert.equal(decode.inputs[0].link, 1099);
assert.deepEqual(graph.nodes.map(n => n.type), ["MAGI2HomeDecode", "SaveVideo", "VAELoader", "MAGI2HomeLoadLatent"]);      // nothing that would compute the clip again
graph.nodes = [sampler, latent, picture, model, decode];
a = advice(sampler, "The weights file changed while it was read. Press ComfyUI's 'Unload Models', then Run."); await a[1][1](); assert.deepEqual(freed, ["/free", { unload_models: true, free_memory: true }]); assert.equal(runs, 2);
a = advice(sampler, "x.safetensors was not found. Press Download in 'Load Model'."); press(a, "Go to Load Model"); assert.equal(shown, model);
assert.deepEqual(advice(sampler, "x.safetensors is missing. Press Download in 'MAGI-2 Home Small Steps', or put it in models/x yourself."), ["A file is missing. Press Download in this node."]);      // the button stands there, not in 'Load Model'

// an unknown error: the report can be copied. The line goes with the next run
const buttons = () => (sampler.widgets.at(-1)?.box?.children[0].children ?? []).map(b => b.textContent);
on["magi2home.ask"]({ detail: { text: "ask", block: "the block" } });
on.execution_error({ detail: { node_id: "1", node_type: "MAGI2HomeKSampler", exception_message: "index 7 is out of bounds\n" } });
assert.deepEqual(buttons(), ["index 7 is out of bounds", "Run again", "Copy report", "Help", "×"]); sampler.widgets.at(-1).box.children[0].children[2].onclick(); assert.equal(copied, "the block");
sampler.widgets.at(-1).box.children[0].children[3].onclick(); assert.match(opened, /troubleshooting\.md$/);
let [told] = notices.values(); assert.equal(told.description, "index 7 is out of bounds"); assert.equal(told.action.label, "Show me"); shown = null; told.action.onClick(); assert.equal(shown, sampler);
on.execution_start({}); assert.equal(buttons().length, 5);                    // the next run in the queue leaves the line
await api.queuePrompt(0, {}); assert.deepEqual(buttons(), []); assert.equal(notices.size, 0);
on.execution_error({ detail: { node_id: "1", workflow_id: "b", node_type: "MAGI2HomeKSampler", exception_message: "x" } }); assert.deepEqual(buttons(), []); assert.equal([...notices.values()][0].action, undefined);      // a run of another tab
on.execution_error({ detail: { node_id: "3", node_type: "LoadImage", exception_message: "x" } }); assert.equal(picture.widgets.length, 0);

// refused before the start: the same line, and the error goes on
refuse = Object.assign(new Error("no"), { response: { node_errors: { 1: { class_type: "MAGI2HomeKSampler", errors: [{ type: "custom_validation_failed", details: "width - Width and height must be multiples of 16, not 900 x 500." }] } } } });
await assert.rejects(api.queuePrompt(0, {})); assert.deepEqual(buttons(), ["Width and height must be multiples of 16.", "Set 896×496", "Help", "×"]);
{ // ComfyUI's own message: "X rejected the value for Y." Y is the name that stands in the node, with the reason
  const errors = [{ type: "custom_validation_failed", details: "experts - This sampler needs an NVIDIA card.", extra_info: { input_name: "experts" } }, { type: "custom_validation_failed", details: "x - y", extra_info: {} }, { type: "value_not_in_list", extra_info: { input_name: "trunk" } }], before = refuse;
  graph.nodes[0].widgets.unshift({ name: "experts", label: "model", value: "auto", options: {} });
  refuse = Object.assign(new Error("no"), { response: { node_errors: { 1: { class_type: "MAGI2HomeKSampler", errors } } } }); await assert.rejects(api.queuePrompt(0, {}));
  assert.deepEqual(errors.map(x => x.extra_info.input_name), ["model: ComfyUI finds no NVIDIA card", undefined, "trunk"]); graph.nodes[0].widgets.shift();
  const other = [{ type: "custom_validation_failed", details: "image - Invalid image file: x.png", extra_info: { input_name: "image" } }]; refuse = Object.assign(new Error("no"), { response: { node_errors: { 3: { class_type: "LoadImage", errors: other } } } });
  await assert.rejects(api.queuePrompt(0, {})); assert.equal(other[0].extra_info.input_name, "image"); refuse = before; await assert.rejects(api.queuePrompt(0, {}));        // another pack's node: as ComfyUI says it
}
const said = (n, ...errors) => refused(n, { class_type: n.type, errors }), missing = (name) => ({ type: "required_input_missing", extra_info: { input_name: name } });
assert.deepEqual(said(picture, { type: "custom_validation_failed" }), ["Choose a picture first."]); assert.match(said({ type: "LoadVideo", widgets: [{ name: "file", value: "a.mp4", options: { values: ["a.mp4"] } }] }, { type: "custom_validation_failed" })[0], /copy the file itself/); assert.equal(said(node(9, "SaveVideo"), missing("video")), null);
assert.deepEqual(said(sampler, missing("positive"), missing("model")), ["Connect positive and model."]); assert.deepEqual(names(said(node(9, "VAELoader"), { type: "value_not_in_list", extra_info: { received_value: "a/x.safetensors" } })), ["Go to Load Model"]);
decode.inputs[1].link = null; a = said(decode, missing("vae")); assert.equal(a[0], "Connect vae."); press(a, "Connect Load VAE"); assert.ok(decode.inputs[1].link);
sampler.widgets.at(-1).box.children[0].children[1].onclick(); assert.equal(value("height"), 496); assert.deepEqual(buttons(), ["Done.", "Run", "×"]);      // repaired: Run comes next
assert.deepEqual(names(advice(sampler, "This sampler needs an NVIDIA card. ComfyUI is running without one.")), ["Without a card"]);
assert.deepEqual([...advice(sampler, "The file is broken. Get a new one from there.").slice(0, 1), ...names(advice(sampler, "The file is broken. Get a new one from there."))], ["The file is broken. Get a new one from there.", "Run again"]);      // short: what to do stands there at once
assert.equal(advice(sampler, "The file is broken. " + "word ".repeat(50))[0], "The file is broken.");
{
  const lora = node(20, "MAGI2HomeLoadLoRA", { strength_model: .8 }, []), trunk = node(21, "MAGI2HomeLoadModel", { trunk: "x" }), before = graph.nodes, wires = graph.links;
  graph.nodes = [trunk, lora, node(23, "MAGI2HomeKSampler", {}, [["model", 1]])]; graph.links = { 1: { origin_id: 20 } };
  a = advice(graph.nodes[2], "Step 3 gave values that are not numbers. Lower the strength of the LoRA. Without a LoRA, undo any overclocking."); assert.deepEqual(names(a), ["Set the LoRA's strength to 0.6", "Run again"]); press(a, "Set the LoRA's strength to 0.6"); assert.equal(lora.widgets[0].value, .6);
  assert.deepEqual(names(advice(trunk, "Pass 3 gave values that are not numbers. Lower the strength of the LoRA.")), ["Run again"]);
  assert.match(advice(trunk, "The text encoder gave values that are not numbers. Download its file again.")[0], /Download its file again/);
  a = advice(lora, "The trunk file /x/y is missing. Set trunk to auto in Load Model."); press(a, "Set trunk to auto"); assert.equal(trunk.widgets[0].value, "auto");
  a = advice(lora, "/x/a.safetensors is incomplete: 3.0 of 18.3 GB. Download it again."); press(a, "Go to Load Model"); assert.equal(shown, trunk);
  graph.nodes = before; graph.links = wires;
} a = advice(sampler, "It broke somewhere.\nTry this."); assert.deepEqual(names(a), ["Run again", "Whole message"]);
assert.equal(advice(sampler, "word ".repeat(60))[0].length <= 110, true);
{                                                                     // an empty name would start and fail later
  const sent = { 1: { class_type: "LoadImage", inputs: { image: "" } }, 2: { class_type: "LoadVideo", inputs: { file: "a.mp4" } }, 3: { class_type: "LoadAudio", inputs: { audio: "" } }, 4: { class_type: "MAGI2HomeIdea", inputs: { prompt: "" } } };
  unchosen(sent); assert.deepEqual(Object.values(sent).map(n => Object.values(n.inputs)[0]), ["nothing chosen", "a.mp4", "nothing chosen", ""]);
}
{                                                                     // files of somebody else's workflow
  const wide = (id, type, name, value, values) => { const n = node(id, type, { [name]: value }); n.widgets[0].options = { values }; return n; }, before = graph.nodes;
  graph.nodes = [wide(1, "VAELoader", "vae_name", "wan/wan2.2_vae.safetensors", ["wan2.2_vae.safetensors", "x.safetensors"]), wide(2, "MAGI2HomeLoadModel", "trunk", "t/none.safetensors", ["auto", "y.safetensors"]), wide(3, "VAELoader", "vae_name", "z.safetensors", ["a/z.safetensors", "b/z.safetensors"]), wide(4, "LoadImage", "image", "a/x.png", ["x.png"])];
  const sent = Object.fromEntries(graph.nodes.map(n => [n.id, { class_type: n.type, inputs: { [n.widgets[0].name]: n.widgets[0].value } }]));
  settle(sent); assert.deepEqual(Object.values(sent).map(n => Object.values(n.inputs)[0]), ["wan2.2_vae.safetensors", "auto", "z.safetensors", "a/x.png"]);      // two with this name, or a picture: nobody guesses
  assert.deepEqual(graph.nodes.map(n => n.widgets[0].value), ["wan2.2_vae.safetensors", "auto", "z.safetensors", "a/x.png"]);
  graph.nodes = before;
}
console.log("ok");

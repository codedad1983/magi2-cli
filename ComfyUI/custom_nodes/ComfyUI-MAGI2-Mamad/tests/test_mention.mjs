// Run with node tests/test_mention.mjs. @ in a prompt offers the connected references, and the prompt helper's JSON reaches Python with its braces.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";
const file = name => readFileSync(new URL(`../web/${name}`, import.meta.url), "utf8").replace(/^import .*$/gm, "").replace(/^export /gm, "");
const { helper } = await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/split_prompts.js", import.meta.url), "utf8")));
const listeners = {}, listen = (name, f) => (listeners[name] ??= []).push(f);
const element = tag => ({ tagName: tag.toUpperCase(), style: {}, children: [], isConnected: false, offsetHeight: 90, offsetWidth: 200, setAttribute() {}, contains() { return false; }, append(...x) { this.children.push(...x); }, replaceChildren(...x) { this.children = x; } });
let extension;
const app = { registerExtension(e) { extension = e; } };
const ctx = vm.createContext({ app, helper, say: x => x, api: { apiURL: x => x }, URLSearchParams, Event: class { constructor(type) { this.type = type; } }, innerWidth: 1000, innerHeight: 800, window: { addEventListener: listen },
  document: { createElement: element, body: element("body"), addEventListener: listen } });
vm.runInContext(`${file("graph.js")}\n${file("mention.js").replace("const box =", "const box = globalThis.box =")}`, ctx);
const run = code => vm.runInContext(code, ctx);

// ---- a workflow: links as [from, output, to, input]
function graph(nodes, links) {
  const g = { nodes, links: {}, getNodeById(id) { return nodes.find(n => n.id === Number(id)); } };
  for (const n of nodes) { n.graph = g; n.mode ??= 0; n.inputs = (n.inputs ?? []).map(name => ({ name, link: null })); n.outputs = (n.outputs ?? []).map(type => ({ type, links: [] })); }
  links.forEach(([from, out, to, name], i) => { g.links[i + 1] = { origin_id: from, origin_slot: out, target_id: to }; g.getNodeById(from)?.outputs[out]?.links.push(i + 1); g.getNodeById(to).inputs.find(x => x.name === name).link = i + 1; });
  return g;
}
const media = (id, type, value) => ({ id, comfyClass: type, outputs: ["IMAGE"], widgets: [{ name: "file", value }] });
const refs = ["refs.ref_1", "refs.ref_2", "refs.ref_3", "refs.ref_10", "references"];
const field = { tagName: "TEXTAREA", closest: () => null, focus() {}, getBoundingClientRect: () => ({ left: 10, top: 10, bottom: 60 }), dispatchEvent(e) { this.sent = e.type; for (const f of listeners.input) f({ target: this }); },
  setSelectionRange(a, b) { [this.selectionStart, this.selectionEnd] = [a, b]; }, setRangeText(text, a, b) { this.value = this.value.slice(0, a) + text + this.value.slice(b); this.selectionStart = this.selectionEnd = a + text.length; } };
const nodes = [media(1, "LoadImage", "people/anna b.png"), media(2, "LoadVideo", "dance.mp4 [output]"), media(3, "LoadAudio", "voice.wav"), media(4, "LoadImage", "kitchen.jpg"), { id: 5, comfyClass: "ImageScale", inputs: ["image"], outputs: ["IMAGE"] },
  { id: 6, comfyClass: "MAGI2HomeReferences", inputs: refs, outputs: ["MAGI2_REFERENCES"] }, { id: 7, comfyClass: "MAGI2HomeReference", inputs: ["image", "video", "audio", "references"], outputs: ["MAGI2_REFERENCES"] },
  { id: 8, comfyClass: "MAGI2HomeTextEncode", inputs: ["prompt", "references"], widgets: [{ name: "prompt", element: field }] }, { id: 9, comfyClass: "MAGI2HomePrompt", outputs: ["STRING"] }, media(10, "LoadImage", "off.png")];
nodes[9].mode = 2;
app.graph = graph(nodes, [[1, 0, 6, "refs.ref_1"], [10, 0, 6, "refs.ref_2"], [2, 0, 6, "refs.ref_3"], [4, 0, 5, "image"], [5, 0, 6, "refs.ref_10"], [3, 0, 7, "audio"], [7, 0, 6, "references"], [6, 0, 8, "references"], [9, 0, 8, "prompt"]]);
app.canvas = { graph: app.graph };
const seen = id => run("connected")(app.graph.getNodeById(id)).map(r => [r.n, run("shown")(r.from)].flatMap(x => x.filename ? [x.kind, x.filename] : [x]));
const wanted = [[1, "image", "anna b.png"], [3, "video", "dance.mp4"], [10, "image", "kitchen.jpg"], [11, "audio", "voice.wav"]];          // the muted one has no name, and what comes from the other node counts on
assert.equal(JSON.stringify(seen(8)), JSON.stringify(wanted));
assert.equal(JSON.stringify(seen(9)), JSON.stringify(wanted));       // from the text's way
assert.equal(JSON.stringify(seen(1)), JSON.stringify(wanted));       // the only ones there are
assert.equal(run("shown")(app.graph.getNodeById(1)).url, "/view?filename=anna+b.png&subfolder=people&type=input&preview=webp%3B50");
assert.match(run("shown")(app.graph.getNodeById(2)).url, /type=output$/);
const inside = graph([{ id: 1, comfyClass: "MAGI2HomeTextEncode", inputs: ["prompt", "references"] }], [[-10, 0, 1, "references"]]);           // in a block
const first = app.graph;
app.graph = graph(nodes.map(n => ({ ...n, inputs: n.inputs.map(i => i.name), outputs: n.outputs.map(o => o.type) })).concat({ id: 20, subgraph: inside, inputs: ["references"] }), [[1, 0, 6, "refs.ref_1"], [6, 0, 20, "references"]]);
assert.equal(run("connected")(inside.nodes[0]).length, 1);
app.graph = first;

// ---- where an @ asks
const typed = text => { const found = run("typed")(text, text.length); return found && [...found]; };
assert.deepEqual(typed("The woman from @"), [15, ""]); assert.deepEqual(typed("@Im"), [0, "im"]); assert.deepEqual(typed("让@ref_1"), [1, "ref_1"]);
for (const no of ["me@", "a.b@ima", "@@", "@image1 ", "no", ""]) assert.equal(typed(no), null, no);
const list = [["image", 1, 1, "anna.png"], ["video", 3, 1, "dance.mp4"], ["image", 10, 2, "kitchen.jpg"]].map(([kind, n, of, filename]) => ({ kind, n, of, filename })), hit = what => list.filter(r => run("fits")(r, what)).map(r => r.n);
for (const [what, numbers] of Object.entries({ "": [1, 3, 10], 1: [1, 10], 3: [3], r: [1, 3, 10], ref_1: [1, 10], im: [1, 10], image2: [10], v: [3], kit: [10], figure1: [1], xyz: [] })) assert.deepEqual(hit(what), numbers, what);

// ---- on the page
extension.setup();
const type = text => { field.value = text; field.setSelectionRange(text.length, text.length); for (const f of listeners.input) f({ target: field }); }, box = ctx.box, open = () => box.style.display === "block";
const press = key => { let stopped = false; for (const f of listeners.keydown) f({ key, target: field, preventDefault() { stopped = true; }, stopImmediatePropagation() {} }); return stopped; };
type("From @"); assert.ok(open() && box.children.length === 4 && box.children[0].ariaSelected === "true");
assert.ok(press("ArrowDown")); assert.ok(press("Enter")); assert.equal(field.value, "From ref_3"); assert.equal(field.sent, "input"); assert.ok(!open() && !press("Enter"));
type("@aud"); box.children[0].onpointerdown({ preventDefault() {}, stopPropagation() {} }); assert.equal(field.value, "ref_11");
type("@vi"); assert.equal(box.children.length, 1); assert.ok(press("Escape")); assert.ok(!open());
type("me@"); assert.ok(!open()); type("@nobody"); assert.ok(!open());
type("@"); for (const f of listeners.focusout) f({ target: field }); assert.ok(!open());
app.canvas.graph.getNodeById(8).inputs[1].link = null; app.canvas.graph.getNodeById(6).mode = app.canvas.graph.getNodeById(7).mode = 4; type("@"); assert.ok(!open());           // no references

// ---- the JSON of the prompt helper goes out as it was typed, {a|b} still gives a choice, and an old workflow is left alone
const text = { name: "prompt", dynamicPrompts: true, value: "", serializeValue: () => "chosen" }, convert = { name: "convert", value: "auto" };
extension.nodeCreated({ comfyClass: "MAGI2HomeTextEncode", widgets: [text, convert] });
text.value = "{a|b}"; assert.equal(text.serializeValue(), "chosen");
text.value = '{"global_layer": {"context": "x"}}'; assert.equal(text.serializeValue(), text.value);
convert.value = "off"; assert.equal(text.serializeValue(), "chosen");
console.log("ok");

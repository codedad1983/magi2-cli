// Run with node tests/test_several_prompts.mjs. Boxes, wires and pasted lists of 'Several Prompts', on a simulated page.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import vm from "node:vm";
import { say } from "../web/words.js";
const file = name => readFileSync(new URL(`../web/${name}`, import.meta.url), "utf8").replace(/^import .*$/gm, "").replace(/^export /gm, "");
const element = () => ({ style: {}, children: [], addEventListener() {}, append(...e) { this.children.push(...e); }, replaceChildren(...e) { this.children = e; }, remove() {}, offsetHeight: 24, focus() {} });
const heard = {}, document = { hidden: false, createElement: element, querySelector: () => null, addEventListener(name, f) { heard[name] = f; } };
let extension, later = [], saves = 0;
const app = { registerExtension(e) { extension = e; }, extensionManager: { workflow: { activeWorkflow: { changeTracker: { checkState() { saves++; } } } } } };
const ctx = vm.createContext({ app, say, document, console, CSS: { escape: s => s }, timeAfter: () => null, setInterval() {}, setTimeout: f => later.push(f), requestAnimationFrame: () => 1, cancelAnimationFrame() {} });
vm.runInContext(file("split_prompts.js").replace("function find(", "globalThis.find = function find("), vm.createContext(ctx.parts = { console }));
ctx.find = ctx.parts.find;
vm.runInContext(file("several_prompts.js") + "\nglobalThis.signOf = sign;", ctx);
extension.setup();

const links = {}, sources = {};
let last = 0;
const graph = { links, getNodeById: id => id === node.id ? node : sources[id], setDirtyCanvas() {} };
const node = { id: 1, comfyClass: "MAGI2HomeTextEncodeSeveral", graph, size: [440, 300], widgets: [], inputs: [], computeSize() { return [300, 60 + 50 * (this.widgets.length - 1)]; }, setSize(s) { this.size = s; }, configure() {},
  addDOMWidget(name, type, box) { const w = { name, box }; this.widgets.push(w); return w; }, disconnectInput(i) { delete links[this.inputs[i].link]; this.inputs[i].link = null; } };
for (const id of [7, 8]) sources[id] = { id, connect(slot, to, i) { links[++last] = { origin_id: id, origin_slot: slot, target_id: to.id }; to.inputs[i].link = last; } };
app.canvas = { graph };
let count = "2";
/** As ComfyUI does it: all boxes are new and empty, a wire stays at its number. */
function grow() {
  const old = new Map(node.inputs.map(i => [i.name, i.link])), rest = node.widgets.filter(w => !w.name.startsWith("prompts"));
  const names = Array.from({ length: Number(count) }, (_, i) => `prompts.prompt_${i + 1}`);
  node.widgets = [number, ...names.map(name => ({ name, value: "", element: { tagName: "TEXTAREA", isConnected: true } })), ...rest];
  node.inputs = names.map(name => ({ name, link: old.get(name) ?? null }));
}
const number = Object.defineProperty({ name: "prompts" }, "value", { configurable: true, enumerable: true, get: () => count, set(v) { count = v; grow(); } });
node.widgets.push(number);
grow();
extension.nodeCreated(node);
const boxes = () => node.widgets.filter(w => w.name.startsWith("prompts.")), texts = () => boxes().map(w => w.value), wires = () => node.inputs.map(i => links[i.link]?.origin_id ?? null);
const list = vm.runInContext("[...lists.values()][0]", ctx), note = () => list.note.children, press = text => note().find(b => b.textContent === text).onclick();
const paste = (i, text, before = "") => { const target = boxes()[i].element; Object.assign(target, { value: before, selectionStart: before.length, selectionEnd: before.length }); heard.paste({ target }); boxes()[i].value = before + text; later.splice(0).forEach(f => f()); };

assert.equal(number.hidden, true); assert.equal(node.widgets.at(-1).name, "magi2_prompts"); assert.equal(node.widgets.at(-1).serialize, false);
list.add.onclick(); assert.deepEqual(texts(), ["", "", ""]); assert.equal(count, "3"); assert.equal(saves, 1);
boxes().forEach((w, i) => { w.value = "abc"[i]; });
sources[7].connect(0, node, 1); sources[8].connect(0, node, 2);
list.remove(0); assert.deepEqual(texts(), ["b", "c"]); assert.deepEqual(wires(), [7, 8]);
press("Undo"); assert.deepEqual(texts(), ["a", "b", "c"]); assert.deepEqual(wires(), [null, 7, 8]);
list.arrange([{ text: "" }, { text: "" }]); assert.deepEqual(wires(), [null, null]);

// inside a block, a wire from its edge moves with its box too
graph.inputs = [{}, { connect(input, to) { assert.equal(to, node); links[++last] = { origin_id: -10, origin_slot: 1, target_id: to.id }; input.link = last; } }];
list.arrange([{ text: "a" }, { text: "b" }, { text: "" }]); graph.inputs[1].connect(node.inputs[2], node); assert.deepEqual(wires(), [null, null, -10]);
list.remove(0); assert.deepEqual(wires(), [null, -10]); press("Undo"); assert.deepEqual(wires(), [null, null, -10]);
list.arrange([{ text: "" }, { text: "" }]); assert.deepEqual(wires(), [null, null]);

paste(0, "Prompt 1: A dog.\nPrompt 2: A kite.\nPrompt 3: A child."); assert.deepEqual(texts(), ["A dog.", "A kite.", "A child."]);      // the empty box is used up
press("Back to one"); assert.equal(count, "2"); assert.match(texts()[0], /^Prompt 1/);
paste(0, "1. A dog digs.\n2. A kite falls."); assert.equal(count, "2"); assert.match(texts()[0], /^1\. A dog/);                       // asks
press("Keep as one"); assert.match(texts()[0], /^1\. A dog/); assert.equal(note().length, 0);
paste(0, "1. A dog digs.\n2. A kite falls."); boxes()[1].value = "mine"; list.look(0, true); press("Split into 2"); assert.deepEqual(texts(), ["A dog digs.", "A kite falls.", "mine"]);
paste(2, "\n---\nyours", "mine"); assert.deepEqual(texts(), ["A dog digs.", "A kite falls.", "mine\n---\nyours"]);                    // something stood there: asks
press("Split into 2"); assert.deepEqual(texts(), ["A dog digs.", "A kite falls.", "mine", "yours"]);
paste(0, "SHOT 1: She runs through the rain.\n\nSHOT 2: She stops at the door."); assert.equal(count, "4"); assert.equal(note().length, 0);
paste(0, Array(31).fill("A cat.").join("\n---\n")); assert.equal(count, "4"); assert.match(note()[0].textContent, /^31 prompts found\. One node takes 32/);
await list.take({ text: async () => "\uFEFFPrompt 1: One.\r\nPrompt 2: Two." }, -1); assert.deepEqual(texts().slice(3), ["yours", "One.", "Two."]);

// the example's own prompts give way, those of the person stay
const { nodes } = JSON.parse(readFileSync(new URL("../workflows/magi2_home_several_prompts.json", import.meta.url), "utf8")), example = nodes.find(n => n.type === node.comfyClass), own = example.widgets_values.slice(2);
node.properties = example.properties; list.arrange(own.map(text => ({ text })));
paste(0, "Prompt 1: A dog.\nPrompt 2: A kite."); assert.deepEqual(texts(), ["A dog.", "A kite."]); assert.equal(note()[0].textContent, "2 prompts, one box each.");
press("Back to one"); assert.match(texts()[0], /^Prompt 1/); assert.equal(texts()[1], own[1]);
list.arrange([{ text: own[0] }, { text: own[1] + " At night." }]);
paste(0, "Prompt 1: A dog.\nPrompt 2: A kite."); assert.deepEqual(texts(), ["A dog.", "A kite.", own[1] + " At night."]); assert.equal(note()[0].textContent, "2 new prompts, 1 was already there.");
await list.take({ text: async () => "Just one." }, -1); assert.equal(texts().at(-1), "Just one.");
list.arrange(own.map(text => ({ text }))); await list.take({ text: async () => "Just one." }, -1); assert.deepEqual(texts(), ["Just one.", own[1]]);
list.arrange([..."abcde", "Two."].map(text => ({ text })));
number.value = "2"; number.value = "6"; assert.equal(texts()[5], "Two.");      // by number, as in a saved workflow
const folder = new URL("../workflows/", import.meta.url);
for (const name of readdirSync(folder).filter(n => n.endsWith(".json"))) for (const n of JSON.parse(readFileSync(new URL(name, folder), "utf8")).nodes.filter(n => n.type === node.comfyClass)) {
  node.properties = n.properties;
  for (const text of n.widgets_values.slice(2)) assert.ok(list.free({ text }), `${name}: properties.example_prompts doesn't know this prompt. Its sign: ${ctx.signOf(text)}`);
}
console.log("ok");

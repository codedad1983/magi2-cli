// Run with node tests/test_timeline.mjs. The blocks of the timeline in 'Prompt': its text, where a drag ends, and the strip on a simulated page.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";
import * as T from "../web/timeline_text.js";
import { say } from "../web/words.js";
const file = name => readFileSync(new URL(`../web/${name}`, import.meta.url), "utf8");

// the text: what the page writes, it reads again, and a text by hand is understood
const hand = "10 s\n0-3 action: a woman opens the door\n3 - 6s action: She looks around.\n0-4 speech: The woman (whispering): Who is there?\nThe man: Me.\n6 cut\n5,5-0:12 camera: static";
const t = T.read(hand);
assert.deepEqual(t.blocks.map(b => [b.row, b.start, b.end]), [["action", 0, 3], ["action", 3, 6], ["speech", 0, 4], ["camera", 5.5, 12]]);
assert.deepEqual([t.seconds, t.cuts, t.blocks[2].text], [10, [6], "The woman (whispering): Who is there?\nThe man: Me."]);
assert.equal(T.write(T.read(T.write(t))), T.write(t)); assert.equal(T.write(T.read("")), ""); assert.equal(T.write(T.read("10 s")), ""); assert.match(T.write(T.read("My notes\n3 s\n0-1 action: a")), /^My notes\n3 s/);

// new blocks: behind the last, at the second pressed, and in a full row half of the longest
const clip = (seconds, ...blocks) => ({ seconds, cuts: [], other: [], blocks: blocks.map(([row, start, end, text = ""]) => ({ row, start, end, text })) }), at = b => [b.start, b.end];
let c = clip(10);
assert.deepEqual(at(T.add(c, "action")), [0, 3]); assert.deepEqual(at(T.add(c, "action")), [3, 6]); assert.deepEqual(at(T.add(c, "action")), [6, 9]); assert.deepEqual(at(T.add(c, "action")), [9, 10]);
assert.deepEqual(at(T.add(c, "action")), [1.5, 3]); assert.deepEqual(at(c.blocks[0]), [0, 1.5]); assert.deepEqual(at(T.add(c, "speech", 4.26)), [4.3, 7.3]);
assert.equal(T.add(clip(.4, ["action", 0, .4]), "action"), null);
assert.equal(T.addCut(c), 6); assert.equal(T.addCut(c), 3); assert.equal(T.addCut(clip(.4)), null);

// a drag: in steps of 0.1 s, never onto another block of the row, over it into a free part, and onto near edges
c = clip(10, ["action", 0, 3], ["action", 4, 6], ["speech", 1.27, 2]);
const [a, b, s] = c.blocks;
T.drag(c, a, "end", 9); assert.deepEqual(at(a), [0, 4]); T.drag(c, a, "end", -5); assert.deepEqual(at(a), [0, .3]); T.drag(c, a, "end", 2.04); assert.deepEqual(at(a), [0, 2]);
T.drag(c, b, "start", 1); assert.deepEqual(at(b), [2, 6]); T.drag(c, b, "start", 5); T.drag(c, a, "move", 7.5); assert.deepEqual(at(a), [7.5, 9.5]); T.drag(c, a, "move", 40); assert.deepEqual(at(a), [8, 10]);
T.drag(c, b, "start", 1.3, .1); assert.equal(b.start, 1.27); T.drag(c, s, "move", 5.5, .4); assert.deepEqual(at(s), [5.27, 6]);          // the end snaps too
c.cuts = [5]; T.dragCut(c, 0, 99); assert.equal(c.cuts[0], 9.9); T.dragCut(c, 0, -1); assert.equal(c.cuts[0], .1);

// spoken words
assert.equal(T.words("The woman (in a low voice): It's 10:30, let's go!"), 5); assert.equal(T.words("女人：你好世界"), 2); assert.equal(T.words("Meet me at 10:30\nHe: Yes"), 6);
const long = "The man: " + Array(20).fill("word").join(" ");
assert.equal(T.crowded(clip(10), { row: "action", start: 0, end: 1, text: long }), null);
c = clip(10, ["speech", 6, 8, long]); assert.deepEqual(T.crowded(c, c.blocks[0]), { words: 20, fits: 5, needs: 8, room: [2, 10] });
c = clip(10, ["speech", 4, 6, long], ["speech", 0, 3]); assert.equal(T.crowded(c, c.blocks[0]).room, null);
c = clip(10, ["speech", 0, 4, "The man: one two three four five six seven eight nine ten"]); assert.equal(T.crowded(c, c.blocks[0]), null);

// ---- the strip on a simulated page
class Element extends EventTarget {
  children = []; style = {}; hidden = false; offsetHeight = 40; offsetWidth = 500; value = ""; textContent = ""; className = ""; title = ""; type = ""; min = ""; step = ""; placeholder = ""; tabIndex = 0; onclick = null; onchange = null; oninput = null; onkeydown = null;
  constructor(tag) { super(); this.tagName = tag; }
  setAttribute(k, v) { this[k] = v; }
  append(...c) { for (const one of c) one.parent = this; this.children.push(...c); }
  replaceChildren(...c) { this.children = c; }
  remove() { this.parent.children = this.parent.children.filter(c => c !== this); }
  focus() { document.activeElement = this; this.dispatchEvent(new Event("focus")); }
  setPointerCapture() {}
  getBoundingClientRect() {                                          // the area is 1000 wide, a row 30 high
    const [left, width] = [this.style.left, this.style.width].map(x => 10 * parseFloat(x ?? 0)), row = ["action", "speech", "camera"].findIndex(r => this.className === `track ${r}`);
    return this.className.startsWith("block") ? { left, right: left + width, width } : { left: 0, right: 1000, width: 1000, top: row < 0 ? 0 : 30 + 30 * row, bottom: row < 0 ? 120 : 60 + 30 * row };
  }
}
const document = { hidden: false, activeElement: null, createElement: tag => new Element(tag) };
let extension, tick, undo = 0;
const asked = [], links = {}, graph = { links, nodes: [], getNodeById(id) { return this.nodes.find(n => n.id === id); }, setDirtyCanvas() {} };
const app = { graph, canvas: {}, registerExtension(e) { extension = e; } }, api = { fetchApi: async (path, { body }) => { asked.push(JSON.parse(body)); return { ok: true, json: async () => ({ prompt: "# global_layer" }) }; } };
const context = vm.createContext({ app, api, document, say, ...T, console, AbortSignal, put: (node, w, value) => { w.value = value; }, remember: () => undo++, fields: () => ({ scene: "A house" }),
  root: () => graph, all: g => g.nodes, above: node => [node, ...(node.inputs ?? []).map(i => links[i.link] && graph.getNodeById(links[i.link].origin_id)).filter(Boolean)], requestAnimationFrame: f => { f(); return 1; }, cancelAnimationFrame() {}, setInterval: f => { tick = f; } });
vm.runInContext(`{${file("timeline.js").replace(/^import .*$|^export /gm, "")}\nObject.assign(globalThis, { strips }); }`, context);
const make = (id, comfyClass, values, inputs = []) => { const n = { id, comfyClass, graph, size: [400, 300], properties: {}, widgets: Object.entries(values).map(([name, value]) => ({ name, value, options: {} })), inputs: inputs.map(name => ({ name, link: null })), outputs: [{ links: [] }], computeSize: () => [300, 100], setSize(x) { this.size = x; },
  addDOMWidget(name, type, box, options) { const w = { name, options }; this.widgets.push(w); return w; }, setDirtyCanvas() {} }; graph.nodes.push(n); return n; };
const connect = (from, to, name) => { const id = Object.keys(links).length + 1; links[id] = { origin_id: from.id, target_id: to.id }; from.outputs[0].links.push(id); to.inputs.find(i => i.name === name).link = id; };
const node = make(1, "MAGI2HomePrompt", { layout: "sentences", from_assistant: "", timeline: "" }, ["timeline"]), value = name => node.widgets.find(w => w.name === name).value, set = (name, v) => { node.widgets.find(w => w.name === name).value = v; };
extension.setup(); extension.nodeCreated(node);
const strip = context.strips.get(node), press = (e, name) => e.children.find(c => c.textContent === name).onclick(), later = () => new Promise(r => setImmediate(r));
const pointer = (type, x, y, target, more = {}) => { const e = Object.assign(new Event(type), { clientX: x, clientY: y, button: 0, pointerId: 1, pointerType: "mouse", ...more }); Object.defineProperty(e, "target", { value: target ?? strip.area }); strip.area.dispatchEvent(e); };
const press_ = key => strip.area.dispatchEvent(Object.assign(new Event("keydown"), { key, shiftKey: false }));

// closed and empty: nothing is written, and the text field is out of sight
assert.equal(strip.body.hidden, true); assert.equal(strip.field.hidden, true); assert.equal(strip.known.textContent, "What happens at which second"); assert.equal(node.widgets.at(-1).serialize, false); tick(); assert.equal(value("timeline"), "");
strip.head.onclick(); assert.equal(strip.body.hidden, false); assert.equal(strip.t.seconds, 5); assert.equal(value("timeline"), "");
// the length: of the Empty Latent at the same sampler, not of another one
const text = make(2, "MAGI2HomeTextEncode", {}, ["prompt"]), sampler = make(3, "MAGI2HomeKSampler", {}, ["positive", "latent"]), latent = make(4, "MAGI2HomeEmptyLatent", { seconds: 10, frames: 0, fps: 25 }), other = make(5, "MAGI2HomeEmptyLatent", { seconds: 30, frames: 0, fps: 25 });
connect(node, text, "prompt"); connect(text, sampler, "positive"); tick(); assert.equal(strip.t.seconds, 5);
connect(latent, sampler, "latent"); tick(); assert.equal(strip.t.seconds, 10); assert.equal(strip.length.hidden, true); assert.equal(strip.known.textContent, "10 s");
latent.widgets[1].value = 100; tick(); assert.equal(strip.t.seconds, 4); latent.widgets[1].value = 0; tick(); assert.equal(value("timeline"), "");

// one press adds a block, and one writes at once. The layout becomes the one that MAGI-2 was trained with
strip.adds[0].onclick(); assert.equal(document.activeElement, strip.words); assert.equal(value("layout"), "headings");
strip.words.value = "She runs"; strip.words.oninput(); assert.equal(value("timeline"), "10 s\n0-3 action: She runs");
const block = () => strip.elements.get(strip.t.blocks[0]);
pointer("pointerdown", 150, 40, block()); pointer("pointermove", 352, 40); assert.equal(value("timeline"), "10 s\n0-3 action: She runs"); const steps = undo; pointer("pointerup", 352, 40); assert.equal(value("timeline"), "10 s\n2-5 action: She runs"); assert.equal(undo, steps + 2);
pointer("pointerdown", 497, 40, block()); pointer("pointermove", 597, 40); pointer("pointerup", 597, 40); assert.match(value("timeline"), /2-6 action/);
pointer("pointerdown", 300, 40, block()); pointer("pointermove", 700, 40); pointer("pointercancel", 700, 40); assert.match(value("timeline"), /2-6 action/); assert.equal(strip.t.blocks[0].start, 2);
pointer("pointerdown", 300, 40, block(), { pointerType: "touch" }); pointer("pointerup", 301, 40, undefined, { pointerType: "touch" }); assert.equal(document.activeElement, strip.words);      // a second tap writes
document.activeElement = null; pointer("dblclick", 300, 40); assert.equal(document.activeElement, strip.words); pointer("dblclick", 420, 70); assert.deepEqual(at(strip.t.blocks[1]), [4.2, 7.2]);
// speech: more words than fit, and one press makes room
strip.words.value = "The man: " + Array(15).fill("word").join(" "); strip.words.oninput(); assert.equal(strip.hint.textContent, "15 words. About 7 fit into 3 s."); assert.equal(strip.stretch.textContent, "Stretch to 6 s"); strip.stretch.onclick(); assert.deepEqual(at(strip.t.blocks[1]), [4, 10]); assert.equal(strip.stretch.hidden, true);
// keyboard
for (const [key, wanted] of [["ArrowDown", [4, 9.9]], ["ArrowLeft", [3.9, 9.8]], ["ArrowRight", [4, 9.9]], ["ArrowUp", [4, 10]]]) { press_(key); assert.deepEqual(at(strip.t.blocks[1]), wanted, key); }
press_("Enter"); assert.equal(document.activeElement, strip.words); press_("Delete"); assert.equal(strip.t.blocks.length, 1);
strip.grid.children[0].onclick(); assert.match(value("timeline"), /^10 s\n6 cut\n/); press_("ArrowLeft"); assert.match(value("timeline"), /5.9 cut/);
assert.equal(strip.hint.textContent, "Cut at 5.9 s"); strip.remove.onclick(); assert.doesNotMatch(value("timeline"), /cut/);

// a shorter clip keeps the blocks after its end, and shows them
latent.widgets[0].value = 4; tick(); assert.equal(value("timeline"), "4 s\n2-6 action: She runs"); assert.equal(strip.scale, 6); assert.ok(strip.past);
latent.widgets[0].value = 10; tick(); assert.equal(strip.scale, 10); assert.equal(strip.past, null);
// the finished prompt
strip.seePrompt.onclick(); await later(); assert.equal(strip.result.textContent, "# global_layer"); assert.deepEqual(asked, [{ scene: "A house", timeline: value("timeline"), layout: "headings" }]); tick(); await later(); assert.equal(asked.length, 1);
// as text, and over a wire: ComfyUI's own field is there
strip.asText.onclick(); assert.equal(strip.field.hidden, false); assert.equal(strip.body.hidden, true); set("timeline", "3 s\n1-2 camera: static"); tick(); strip.asText.onclick(); assert.equal(strip.t.blocks[0].row, "camera"); assert.equal(strip.field.hidden, true);
connect(other, node, "timeline"); node.onConnectionsChange(); tick(); assert.equal(strip.field.hidden, false); assert.equal(strip.body.hidden, true); node.inputs[0].link = null; node.onConnectionsChange(); tick(); assert.equal(strip.body.hidden, false);
// empty again: everything as it was
strip.choose(strip.t.blocks[0]); strip.remove.onclick(); assert.equal(value("timeline"), ""); assert.equal(value("layout"), "sentences");
// a layout that somebody chose stays
strip.adds[0].onclick(); set("layout", "sentences"); strip.words.value = "x"; strip.words.oninput(); assert.equal(value("layout"), "sentences"); strip.remove.onclick(); assert.equal(value("layout"), "sentences");
// saved with a timeline: open at once
const saved = make(9, "MAGI2HomePrompt", { layout: "headings", timeline: "" }); extension.nodeCreated(saved); saved.widgets[1].value = "8 s\n0-3 action: She runs"; saved.size = [400, 700]; const its = context.strips.get(saved); its.box.offsetHeight = 230; saved.onConfigure({ size: [400, 500] }); assert.equal(its.open, true); assert.equal(saved.size[1], 700);      // the height is saved without the timeline
const file_ = { size: saved.size }; saved.onSerialize(file_); assert.equal(file_.size[1], 500); its.box.offsetHeight = 30; its.toggle(false); assert.equal(saved.size[1], 500); its.toggle(true); assert.equal(context.strips.get(saved).elements.size, 1);
console.log("ok");

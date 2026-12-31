// 'MAGI-2 Home Idea': a text changed by hand stays when a setting changes. A new idea or the button gives a new one. node tests/test_idea_text.mjs
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

let extension;
globalThis.api = new EventTarget();
const root = { id: "w", nodes: [], getNodeById(id) { return this.nodes.find(n => String(n.id) === String(id)); } };
let sends = [], run = "13";
globalThis.app = { graph: root, registerExtension: e => extension = e, queuePrompt: async (at, n, only) => { assert.deepEqual(only, [run]); sends.push(node.box.serializeValue()); } };
let steps = 0; globalThis.say = text => text; 
const graph = await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/graph.js", import.meta.url), "utf-8").replace(/^import .*$/gm, "")));
let line = null;                                                      // what stands under the button
globalThis.Row = class { say(text, ...choices) { line = text ? [text, ...choices] : null; } };
globalThis.parts = text => text.split("---").filter(p => p.trim());
Object.assign(globalThis, graph, { record: () => steps++ });
await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/idea.js", import.meta.url), "utf-8").replace(/^import .*$/gm, "")));

let before;
function make(saved) {
  before?.onRemoved();
  const names = { idea: "A whale", seconds: 5, seed: 0, prompt: "", temperature: .7, scenes: 1 };
  const node = { comfyClass: "MAGI2HomeIdea", id: 13, graph: root, properties: {}, widgets: Object.entries(names).map(([name, value]) => ({ name, value })),
    addWidget(type, name, value, callback) { const w = { type, name, value, callback }; this.widgets.push(w); return w; },
    configure(data) { Object.assign(this.properties, structuredClone(data.properties)); for (const w of this.widgets) if (w.name in data.values) w.value = data.values[w.name]; } };
  node.box = node.widgets.find(w => w.name === "prompt");
  extension.nodeCreated(node); before = node; root.nodes = [node];
  if (saved) node.configure(saved);
  node.set = (name, value) => { const w = node.widgets.find(w => w.name === name); w.value = value; w.callback?.(value); };
  node.press = () => node.widgets.find(w => w.name === "write").callback();
  node.label = () => node.widgets.find(w => w.name === "write").label;
  node.save = () => structuredClone({ properties: node.properties, values: Object.fromEntries(node.widgets.map(w => [w.name, w.value])) });
  return node;
}
const event = (name, detail) => api.dispatchEvent(Object.assign(new Event(name), { detail })), wrote = (text, key = "k") => event("executed", { node: "13", output: { idea_prompt: [text], idea_key: [key] } });

for (const scenes of [1, 4]) {                                        // one prompt, and a film
  var node = make(); node.set("scenes", scenes);
  assert.equal(node.box.serializeValue(), "");
  wrote("Written."); assert.equal(node.box.value, "Written."); assert.equal(node.box.serializeValue(), "");               // not sent back: the clip isn't made again
  node.set("temperature", .8); assert.equal(node.box.serializeValue(), "");                                               // nobody changed it: the setting takes effect
  node.set("prompt", ""); wrote("Written."); assert.equal(node.box.value, "Written.");                                    // an emptied box gets it back
  node.set("prompt", "Mine."); assert.equal(node.label(), "Write it anew, without your changes");
  for (const [name, value] of [["temperature", .9], ["seed", 7], ["seconds", 8], ["scenes", scenes + 1]]) { node.set(name, value); assert.equal(node.box.serializeValue(), "Mine.", name); }
  node = make(node.save()); assert.equal(node.box.serializeValue(), "Mine."); assert.match(node.label(), /your changes/);    // opened again
  sends = []; await node.press(); assert.deepEqual(sends, [""]); assert.equal(node.box.value, "Mine.");                    // still to be seen until the new one is there
  wrote("New."); assert.equal(node.box.value, "New."); assert.equal(node.box.serializeValue(), ""); assert.equal(node.label(), "Write the prompt");
}

node.set("prompt", "Mine."); await node.press(); assert.equal(node.box.serializeValue(), "Mine.");                         // if it can't be written, the text stays
await node.press(); node.set("prompt", "Mine, better."); wrote("New."); assert.equal(node.box.value, "Mine, better."); assert.equal(node.box.serializeValue(), "Mine, better.");     // changed while it was being written
node = make({ properties: { magi2_idea: { text: "Written.", key: "k", asked: "[old]" } }, values: { prompt: "Mine." } }); assert.equal(node.box.serializeValue(), "Mine.");       // a workflow from before 2.8.6
node = make({ properties: { magi2_idea: { text: "Written.", key: "k", asked: "[old]" } }, values: { prompt: "Written." } }); assert.equal(node.box.serializeValue(), "");
node.set("prompt", "Written, and a fox."); node.set("seed", 9); assert.equal(node.box.serializeValue(), "Written, and a fox.");       // changed for this idea
node.set("idea", "A bear"); assert.equal(node.box.serializeValue(), ""); assert.equal(node.label(), "Write the prompt");             // a new idea: a new prompt
node.set("idea", "A whale"); assert.equal(node.box.serializeValue(), "Written, and a fox.");                                        // and back
node.set("idea", "A bear"); node = make(node.save()); assert.equal(node.box.serializeValue(), "");                                  // opened again
steps = 0; wrote("A bear."); assert.equal(node.box.value, "A bear."); assert.equal(steps, 2);                                       // Ctrl+Z brings the old text back
node.set("idea", "A cat"); node.set("prompt", "A cat, mine."); assert.equal(node.box.serializeValue(), "A cat, mine.");             // the text changed after the idea
node = make({ properties: { magi2_idea: { text: "Written.", key: "k", asked: "[old]" } }, values: { prompt: "Mine." } }); node.set("idea", "A cat"); assert.equal(node.box.serializeValue(), "Mine.");       // saved before 2.8.6: it stays

// in a block, and in a block in a block: ComfyUI knows the node by its whole way there
const block = (id, ...nodes) => { const inside = { ...root, id: undefined, nodes }; for (const n of nodes) n.graph = inside; return { id, subgraph: inside, graph: root }; };
node = make({ properties: {}, values: { prompt: "" } });
root.nodes = [block(5, block(7, node))]; run = "5:7:13"; sends = [];
await node.press(); assert.deepEqual(sends, [""]);
event("executed", { node: "5:8:13", output: { idea_prompt: ["Of another block."], idea_key: ["k"] } }); assert.equal(node.box.value, "");
event("executed", { node: "5:7:13", output: { idea_prompt: ["Inside."], idea_key: ["k"] } }); assert.equal(node.box.value, "Inside.");

// fewer scenes than asked
run = "13"; node = make(); globalThis.say = (text, ...values) => typeof text === "string" ? text : text.reduce((all, part, i) => all + values[i - 1] + part);
const film = (text, scenes) => event("executed", { node: "13", output: { idea_prompt: [text], idea_key: ["k"], idea_scenes: [scenes] } });
film("One.", 1); assert.equal(line, null);
film("One. --- Two.", 4); assert.equal(line[0], "Scenes written: 2 instead of 4."); assert.equal(line[1][0], "Write again");
{ const saved = node.save(); line = null; node = make(saved); assert.equal(line[0], "Scenes written: 2 instead of 4."); }      // opened again
sends = []; await line[1][1](); assert.equal(node.widgets.find(w => w.name === "seed").value, 1); assert.deepEqual(sends, [""]);
node.set("prompt", "One. --- Two. --- Three. --- Four."); assert.equal(line, null);                                          // the missing ones written by hand
film("1 --- 2 --- 3 --- 4", 4); assert.equal(line, null);
console.log("all right");

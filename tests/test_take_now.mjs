// Run with node tests/test_take_now.mjs. The button that ends a clip early, and the one that makes it in full afterwards.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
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
let extension, asked = [], queued, status = 200, history = {}; const on = {};
const graph = { getNodeById: id => graph.nodes.find(n => n.id === Number(id)) };
globalThis.app = { graph, registerExtension: e => extension = e };
const prompt = { 3: { class_type: "MAGI2HomeKSampler", inputs: { seed: 7 } }, 4: { class_type: "MAGI2HomeScenes", inputs: { run: "next scene", scene: 2 } } }, job = [1, "p", prompt, { extra_pnginfo: { workflow: { id: "w" } } }, []];
globalThis.api = { addEventListener: (name, f) => on[name] = f, queuePrompt: async (...all) => queued = all,
  fetchApi: async (path, how) => { asked.push([path, how?.body]); return { ok: status === 200, status, json: async () => path === "/queue" ? { queue_running: [job] } : history }; } };
globalThis.say = say;
const inline = (file, more = {}) => Object.entries(more).reduce((text, [a, b]) => text.replace(`"${a}"`, JSON.stringify(b)), read(file).replace(/^import \{ (app|api|say) \}.*$/gm, ""));
await import(module(inline("web/take_now.js", { "./graph.js": module(inline("web/graph.js")), "./row.js": module(inline("web/row.js")) })));
extension.setup();
const node = { id: 3, graph, widgets: [{ name: "$$canvas-image-preview" }], size: [300, 200], computeSize: () => [300, 100], setSize() {}, setDirtyCanvas() {},
  addDOMWidget(name, type, box) { const w = { name, box }; this.widgets.push(w); return w; } };
graph.nodes = [node];
const send = (state, more) => on.magi2_home_take_now({ detail: { run_id: "r", node_id: "3", prompt_id: "p", step: 2, steps: 8, kept: true, state, ...more } }), row = () => node.widgets.find(w => w.name === "magi2_take_now")?.box.children[0].children ?? [];
const texts = () => row().map(b => b.textContent), wait = () => new Promise(r => setTimeout(r, 5));

send("over"); assert.equal(node.widgets.length, 1);
send("running"); assert.deepEqual(texts(), ["Take it now"]); assert.equal(node.widgets[0].name, "magi2_take_now");                       // above the preview
const same = row()[0]; send("running", { step: 3 }); assert.equal(row()[0], same);
same.onclick(); assert.deepEqual(texts(), ["Ends after this step…"]); assert.ok(row()[0].disabled); same.onclick(); await wait();
assert.deepEqual(asked, [["/magi2_home/take_now", '{"run_id":"r"}']]); send("running"); assert.deepEqual(texts(), ["Ends after this step…"]);
send("taking"); send("taken", { step: 4 }); assert.deepEqual(texts(), ["Ended after step 4 of 8.", "Make the full clip", "×"]);
row()[1].onclick(); await wait(); assert.deepEqual(queued, [0, { output: { 3: { class_type: "MAGI2HomeKSampler", inputs: { seed: 7, make_in_full: "r" } }, 4: { class_type: "MAGI2HomeScenes", inputs: { run: "scene again", scene: 0 } } }, workflow: { id: "w" } }]);
assert.equal(prompt[3].inputs.make_in_full, undefined); assert.equal(node.widgets.length, 1);
history = { p: { prompt: job } }; send("running", { run_id: "s" }); send("taken", { run_id: "s" }); row()[1].onclick(); await wait(); assert.equal(queued[1].output[3].inputs.make_in_full, "s");
status = 404; send("running", { run_id: "t" }); row()[0].onclick(); await wait(); assert.equal(node.widgets.length, 1);                      // it was finished in that moment
send("running", { run_id: "u" }); on.execution_interrupted({}); assert.equal(node.widgets.length, 1);
send("running", { run_id: "v" }); send("taken", { run_id: "v" }); on.execution_error({}); assert.equal(texts().length, 3); row()[2].onclick(); assert.equal(node.widgets.length, 1);
send("taken", { run_id: "w" }); on.execution_start({}); assert.equal(node.widgets.length, 1);
send("running", { node_id: "99", run_id: "x" }); assert.equal(node.widgets.length, 1);                                                     // another workflow is open
console.log("take now: all fine");

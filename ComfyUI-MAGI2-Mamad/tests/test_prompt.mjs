// Run with node tests/test_prompt.mjs. The button Examples on a simulated page.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";
import { say } from "../web/words.js";
const file = name => readFileSync(new URL(`../web/${name}`, import.meta.url), "utf8");
const examples = JSON.parse(file("prompt_examples.json"));
let extension, menu, broken = true;
const app = { canvas: { ds: { scale: 1 } }, registerExtension(e) { extension = e; } };
const ctx = vm.createContext({ app, say, console: { warn() {} }, URL, window: { addEventListener() {} }, LiteGraph: { vueNodesMode: false, ContextMenu: class { constructor(values) { menu = values.filter(Boolean); } } },
  fetch: async () => broken ? { ok: false } : { ok: true, json: async () => examples } });
const run = name => vm.runInContext(`{${file(name).replace(/^import .*$/gm, "").replace(/^export /gm, "").replaceAll("import.meta.url", '"http://x/web/a.js"')}}`, ctx);

// ---- Examples
run("prompt.js");
const names = ["scene", "what_happens", "camera", "speech", "sounds", "music", "style", "from_assistant", "layout", "shot", "camera_moves", "light", "look", "sound"];
const menus = names.slice(9), empty = name => menus.includes(name) ? "as written" : name === "music" ? "none" : name === "layout" ? "sentences" : "";
const node = { comfyClass: "MAGI2HomePrompt", widgets: names.map(name => ({ name, value: empty(name), last_y: 40, type: ["scene", "what_happens", "speech", "sounds", "from_assistant"].includes(name) ? "customtext" : "combo" })), addWidget(type, name, value, press) { this.press = press; const w = { type, name, value }; this.widgets.push(w); return w; } };
extension.setup();
extension.nodeCreated(node);
const value = name => node.widgets.find(w => w.name === name).value, set = (name, v) => { node.widgets.find(w => w.name === name).value = v; };
const pick = title => menu.find(m => m.content.includes(title)).callback();
assert.equal(node.widgets.at(-1).serialize, false);
await node.press(); assert.equal(menu, undefined);                    // not loaded: nothing happens, and the next click asks again
broken = false;
await node.press(); assert.deepEqual([...menu.map(m => m.content)], examples.map(e => e.title));
pick("An animal"); assert.match(value("what_happens"), /right paw/); assert.equal(value("look"), "phone video");
await node.press(); assert.equal(menu.length, 12);                    // an example isn't a text of one's own
set("scene", "My room"); set("from_assistant", "A fox"); set("layout", "headings");
await node.press(); pick("Clay"); assert.equal(value("from_assistant"), ""); assert.equal(value("sound"), "as written"); assert.equal(value("layout"), "headings");
await node.press(); pick("Sport");
await node.press(); assert.equal(menu.length, 13); pick("Back"); assert.equal(value("scene"), "My room"); assert.equal(value("from_assistant"), "A fox"); assert.equal(value("look"), "phone video");
await node.press(); assert.equal(menu.length, 12);

const drawn = () => { const words = []; node.onDrawForeground({ save() {}, restore() {}, fillText(text) { words.push(text); } }); return words; };
assert.deepEqual(drawn(), ["scene", "what_happens", "speech", "sounds", "from_assistant"]);
ctx.LiteGraph.vueNodesMode = true; assert.deepEqual(drawn(), []);     // Nodes 2.0 has names of its own

console.log("ok");

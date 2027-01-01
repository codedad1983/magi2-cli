// Run with node tests/test_try_values.mjs. A simulated ComfyUI page, no server or GPU.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";
import { time } from "../web/panel.js";
import { say as words } from "../web/words.js";

let extension, tick, asked = 0, shown, reply;
const seen = [], sent = [];
class Panel { root = { style: {} }; show(parts) { shown = parts.map(p => [p.textContent, p.className]); } }
const node = { id: 20, comfyClass: "MAGI2HomeTryValues", graph: {}, setDirtyCanvas() {} };
const app = { registerExtension(e) { extension = e; } }, graph = { nodes: [node] };
const api = {
  addEventListener() {}, dispatchCustomEvent(type, detail) { seen.push([type, detail]); },
  async queuePrompt() { throw Object.assign(new Error("no"), { response: { error: "x", node_errors: { "13~1a2b3c4d": { errors: [1] } } } }); },
  async fetchApi(path, o) { asked++; sent.push(JSON.parse(o.body)); return { json: async () => reply }; },
};
const ctx = vm.createContext({ app, say: words, api, Panel, time, el: (tag, p) => p, read: () => ({ graph: { 20: {} } }), workflow: () => graph, document: {}, setInterval(f) { tick = f; }, AbortSignal, console, Date, Object, String });
vm.runInContext(readFileSync(new URL("../web/try_values.js", import.meta.url), "utf8").replace(/^import .*$|^export /gm, ""), ctx);
extension.setup();
extension.nodeCreated(node);
assert.match(shown[0][0], /Connect/);
reply = { tries: [{ name: "strength_model", shown: ["0.4", "0.6"], count: 2, mine: true }, { name: "steps", shown: ["8", "16", "24"], count: 3, mine: false }], clips: 6, seconds: 1440, partly: false, why: null };
await tick();
assert.equal(asked, 0);
await tick();
await tick();
assert.equal(asked, 1);
assert.equal(sent[0].me, "20");
assert.deepEqual(JSON.parse(JSON.stringify(shown.map(s => s[0]))), ["strength_model: 0.4, 0.6", "6 clips, about 24 min"]);
graph.nodes = [];                                                    // the workflow is closed, and the node was in a block: nobody told it
for (let i = 0; i < 3; i++) { ctx.Date = { now: () => 1e15 + i * 3e4 }; await tick(); }
assert.equal(asked, 1);
graph.nodes = [node]; ctx.Date = Date;
const say = a => JSON.parse(JSON.stringify(ctx.lines(a)));
assert.deepEqual(say({ error: "wrong" }), [["wrong", true]]);
assert.deepEqual(say({ ...reply, clips: 0 })[1], ["6 results"]);
assert.deepEqual(say({ ...reply, partly: true, why: "This clip does not fit." }).slice(1), [["6 clips"], ["This clip does not fit.", true]]);

// what the server says about a copy reaches the node itself
api.dispatchCustomEvent("executing", "12:8~1a2b3c4d");
assert.equal(seen[0][1], "12:8");
const untouched = { node: "8", text: "a ~ b" }, picture = new Uint8Array(3);
api.dispatchCustomEvent("progress", untouched);
assert.equal(seen[1][1], untouched);
api.dispatchCustomEvent("b_preview", picture);
assert.equal(seen[2][1], picture);
const copies = { nodes: { "8~aaaaaaaa": { state: "running", value: 3, node_id: "8~aaaaaaaa" }, "8~bbbbbbbb": { state: "pending", value: 0 } } };
api.dispatchCustomEvent("progress_state", copies);
assert.equal(JSON.stringify(seen[3][1]), '{"nodes":{"8":{"state":"running","value":3,"node_id":"8"}}}');
await assert.rejects(api.queuePrompt(), e => { assert.deepEqual(Object.keys(e.response.node_errors), ["13"]); return true; });
console.log("all right");

import assert from "node:assert/strict";
import { installActual } from "../web/actual.js";

const api = new EventTarget();
const send = (type, detail) => api.dispatchEvent(Object.assign(new Event(type), { detail }));
const node = { id: 2, comfyClass: "MAGI2HomeKSampler", size: [310, 260], onDrawForeground() { return 7; } };
const app = { rootGraph: { nodes: [{ id: 1, subgraph: { nodes: [node] } }] } };
const before = JSON.stringify(node);
const seen = [];
const ctx = { save() {}, restore() {}, fillRect() {}, fillText(text) { seen.push(text); } };
const draw = () => assert.equal(node.onDrawForeground(ctx), 7);
const estimate = sampler => send("executed", { output: { magi2_estimate: [{ sampler, steps_s: 60 }] } });
const actual = () => send("magi2_home_actual", { node: "1:2", total_s: 68, steps_s: 59, wait_s: 0.53 });
installActual(app, api);
send("execution_start");
estimate("1:2");
actual();
draw();
assert.deepEqual(seen, ["Total 1m8s · SSD wait 0.5s · Steps 59s vs 1m est."]);
assert.equal(JSON.stringify(node), before);

// No comparison carried over from a previous run or another sampler.
send("execution_start");
estimate("2");
actual();
draw();
assert.deepEqual(seen.slice(1), ["Total 1m8s · SSD wait 0.5s"]);
send("magi2_home_actual", { node: "1:2", total_s: "invalid", wait_s: 1 });
draw();
assert.equal(seen[2], seen[1]);
node.flags = { collapsed: true };
draw();
assert.equal(seen.length, 3);
node.flags.collapsed = false;
estimate("1:2");
app.rootGraph = { ...app.rootGraph };
actual();
draw();
assert.equal(seen[3], seen[1]);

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

// Nodes 2.0 draws nothing on the canvas: the line stands in the node, and goes when the classic look comes back.
class Element { constructor() { this.style = {}; this.offsetWidth = 300; this.offsetHeight = 24; } append(...inside) { this.inside = [...(this.inside ?? []), ...inside]; } replaceChildren(...inside) { this.inside = inside; } addEventListener() {} remove() {} }
Object.assign(globalThis, { document: { createElement: () => new Element() }, requestAnimationFrame: () => 0, cancelAnimationFrame() {}, LiteGraph: { vueNodesMode: true } });
node.widgets = [];
node.addDOMWidget = (name, type, element, options) => { const w = { name, element, options }; node.widgets.push(w); return w; };
const block = { id: 1, subgraph: { nodes: [node] }, widgets: [], size: [300, 100], addDOMWidget: node.addDOMWidget };
app.rootGraph = { nodes: [block], getNodeById: id => id === "1" ? block : null };
send("execution_start");
const drawn = seen.length;
actual();
draw();
assert.equal(seen.length, drawn);
assert.equal(node.widgets.length, 2);                                // the sampler, and the block around it
assert.equal(node.widgets[0].element.inside[0].inside[0].textContent, "Total 1m8s · SSD wait 0.5s");
assert.equal(node.widgets[0].serialize, false);
LiteGraph.vueNodesMode = false;
actual();
draw();
assert.equal(seen.at(-1), "Total 1m8s · SSD wait 0.5s");

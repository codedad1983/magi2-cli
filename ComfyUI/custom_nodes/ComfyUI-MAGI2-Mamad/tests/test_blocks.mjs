// What a block with our nodes inside shows outside: the line about the time, the files, the moving preview. node tests/test_blocks.mjs
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

const code = readFileSync(new URL("../web/blocks.js", import.meta.url), "utf-8").replace(/^import .*$/gm, "");
class Image { style = {}; naturalWidth = 640; naturalHeight = 360; remove() { this.gone = true; } }
let extension, wait;
const lines = [], files = new Set(), api = new EventTarget(), root = { nodes: [], getNodeById(id) { return this.nodes.find(n => String(n.id) === String(id)); } };
const app = { rootGraph: root, registerExtension(e) { extension = e; } }, page = { vueNodesMode: false };
const URLs = { createObjectURL: () => "blob:x", revokeObjectURL() {} };
new Function("app", "api", "onBlock", "offBlock", "installQuick", "QUICK", "document", "URL", "globalThis", "setTimeout", "clearTimeout", code)(app, api, b => files.add(b), b => files.delete(b), b => lines.push(b),
  new Set(["MAGI2HomeKSampler"]), { createElement: () => new Image() }, URLs, { LiteGraph: page }, f => { wait = f; return 1; }, () => { wait = null; });
extension.setup();

function block(id, kinds, shown = []) {
  const inside = { nodes: kinds.map((comfyClass, k) => ({ id: k + 1, comfyClass })), getNodeById(id) { return this.nodes.find(n => String(n.id) === String(id)); } };
  const node = { id, graph: root, subgraph: inside, widgets: [], size: [460, 300], properties: {}, serialize: () => ({ properties: { previewExposures: shown } }),
    _hydratePreviewExposures() { this.repaired = this.properties.previewExposures; }, computeSize() { return [200, 250 + 280 * this.widgets.length]; }, setSize(s) { this.size = s; },
    addDOMWidget(name, type, element) { const w = { name, element }; this.widgets.push(w); return w; }, removeWidget(w) { this.widgets = this.widgets.filter(x => x !== w); } };
  root.nodes.push(node);
  return node;
}
const preview = at => api.dispatchEvent(Object.assign(new Event("b_preview_with_metadata"), { detail: { blob: {}, displayNodeId: at } }));

const whole = block(1, ["MAGI2HomeLoadModel", "MAGI2HomeKSampler"], [{ sourceNodeId: "2" }]), copied = block(2, ["MAGI2HomeKSampler"], [{ sourceNodeId: "77" }]);
const bare = block(3, ["MAGI2HomeKSampler"], []), theirs = block(4, ["KSampler"], []), two = block(5, ["MAGI2HomeKSampler", "MAGI2HomeKSampler"], []);
extension.afterConfigureGraph(); wait();
assert.deepEqual(lines.map(b => b.id), [1, 2, 3]);                   // one sampler: one line. With two it isn't clear which
assert.deepEqual([...files].map(b => b.id), [1, 2, 3, 5]);           // a block without our nodes stays as it is
assert.equal(whole.repaired, undefined);
assert.deepEqual(copied.repaired.map(x => x.sourceNodeId), ["1"]);   // copied: the numbers inside have changed
assert.equal(bare.repaired, undefined);                              // the user took the preview away

preview("1:2");
assert.deepEqual(whole.widgets.map(w => w.name), ["magi2_film"]);
preview("1:2");
assert.equal(whole.widgets.length, 1);
preview("4:1"); preview("1:1"); preview("9:9"); preview("2");
assert.equal(theirs.widgets.length + copied.widgets.length, 0);
api.dispatchEvent(new Event("execution_success"));
assert.deepEqual([whole.widgets.length, whole.size[1]], [0, 300]);
preview("1:2"); api.dispatchEvent(Object.assign(new Event("status"), { detail: { exec_info: { queue_remaining: 1 } } })); assert.equal(whole.widgets.length, 1);
api.dispatchEvent(Object.assign(new Event("status"), { detail: { exec_info: { queue_remaining: 0 } } })); assert.equal(whole.widgets.length, 0);      // ComfyUI ended in the middle of a run and is back
page.vueNodesMode = true;                                            // there ComfyUI shows it
preview("1:2");
assert.equal(whole.widgets.length, 0);

root.nodes.splice(0, 1); whole.onRemoved();
assert(!files.has(whole));
console.log("all right");

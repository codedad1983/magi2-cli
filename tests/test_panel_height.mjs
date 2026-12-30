// Run with node tests/test_panel_height.mjs. A node is as high as its Download box needs, also when ComfyUI gives the box its width late, and a workflow is saved without the box.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { say } from "../web/words.js";
let frames = [], look;
globalThis.requestAnimationFrame = f => frames.push(f); globalThis.cancelAnimationFrame = i => { if (i) frames[i - 1] = null; };
const flush = () => { for (let i = 0; i < 99 && frames.some(Boolean); i++) { const now = frames; frames = []; now.forEach(f => f?.()); } frames = []; };
class Element {
  constructor() { this.style = {}; this.offsetWidth = this.offsetHeight = 0; }
  append() {} replaceChildren() {} addEventListener() {} remove() {}
}
globalThis.document = { createElement: () => new Element() }; globalThis.ResizeObserver = class { constructor(f) { look = f; } observe() {} };
globalThis.say = say; globalThis.app = { registerExtension() {} }; globalThis.api = { addEventListener() {} };
const { Panel } = await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/download.js", import.meta.url), "utf8").replace(/^import .*$/gm, "")));
let others = 100;                                                    // the height of everything else in the node
const node = { size: [300, 100], widgets: [], computeSize() { return [300, this.widgets.reduce((sum, w) => sum + w.getMinHeight(), others)]; }, setSize(size) { this.size = size; }, addDOMWidget(name, kind, box, w) { this.widgets.push(w); return w; } };
const panel = new Panel(node), is = (high, saved) => { const to = { size: [...node.size] }; node.onSerialize(to); assert.deepEqual([node.size[1], to.size[1]], [high, saved]); };
const wide = (high, width = 290) => { Object.assign(panel.root, { offsetHeight: high, offsetWidth: width }); };
wide(700, 60); panel.show([]); flush(); is(808, 100);                // still narrow: its text needs many lines
wide(252); look(); flush(); is(360, 100);
look(); assert.equal(frames.length, 0);                              // it does not call itself again
others = 300; node.size = [300, 560]; wide(232); look(); flush(); is(540, 300);      // 'More settings' was opened in between: counted once
wide(700); look(); flush(); wide(252); panel.show([]); flush(); look(); flush(); is(560, 300);      // drawn again before the page told the new size
panel.show(null); flush(); is(300, 300);
console.log("ok");

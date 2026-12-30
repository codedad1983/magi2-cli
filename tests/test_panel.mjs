// Run with node tests/test_panel.mjs. Exercise the panel without ComfyUI or a browser.
import assert from "node:assert/strict";
import { Panel, spoken } from "../web/panel.js";

class Element extends EventTarget {
  children = [];
  classList = { toggle() {}, remove() {} };
  style = {};
  constructor(tag) { super(); this.tagName = tag.toUpperCase(); }
  get options() { return this.children; }
  setAttribute(key, value) { this[key] = value; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  focus() { document.activeElement = this; }
}
globalThis.document = { createElement: tag => new Element(tag) };
function elements(node) {
  return [node, ...node.children.filter(child => child instanceof Element).flatMap(elements)];
}
let measured = 0;
const p = new Panel({ measure: () => measured++ });
const plan = {
  card_gb: 11, usable_gb: 24, ram_gb: 65, kept_in_ram_gb: 60, tokens: 30000,
  why: "The clip is computed in pieces of 5,000 of its 30,000 tokens. Only 1 GB of the card stays free for other programs.",
  spans: [{ first: 1, last: 16, width: 896, height: 512, bits: [1.58], loras: [], attention: "full" }],
};
const now = { fits: true, per_clip_s: 120, total_s: 120, parts: [], sentence: "The SSD sets the pace.",
  pc: { card: { value: "RTX 5090" }, ssd_gb_s: { from: "guessed" } },
  plan, step: { number: 9, s: 7, read_gb: 20, read_s: 5 } };
const answer = { now, sampler: "2", cards: ["RTX 5090"], test_seconds: 45 };
p.draw(answer);
const order = elements(p.root);
const indices = [p.time, p.fitline, p.files, p.why].map(e => order.indexOf(e));
assert.ok(indices.every((index, i) => index >= 0 && (!i || index > indices[i - 1])));
assert.match(p.fitline.textContent, /fit.*13 GB/);
assert.match(p.warning.textContent, /^Only 1 GB/);
for (const detail of [p.planNote, p.reads, p.steps, p.numbers]) assert.ok(elements(p.more).includes(detail));
assert.match(p.planNote.textContent, /30,000 tokens/);
assert.match(p.reads.textContent, /Step 9, one pass/);
p.more.open = true;
p.more.dispatchEvent(new Event("toggle"));
assert.equal(p.steps.open, true);
for (const control of [p.test, p.button, p.cancel, p.scope, p.result]) assert.ok(elements(p.pc).includes(control));
assert.ok(elements(p.pc).some(e => /10 s.*first time/.test(e.textContent)));
assert.match(p.scope.textContent, /memory.*45 s/);
p.first.onclick();
assert.equal(measured, 1);                                            // one click, without opening 'This PC'
p.draw({ ...answer, now: { ...now, sentence: "The SSD sets the pace. 10 of the 40 layers do not fit in RAM and are read from the SSD again in every step.",
  plan: { ...plan, why: "10 of 40 layers are read from the SSD in every step, because they do not fit in RAM. Only 0.3 GB of the card stays free." } } });
assert.equal(p.warning.textContent, "Only 0.3 GB of the card stays free.");
assert.match(p.planNote.textContent, /^10 of 40 layers/);
assert.equal(spoken({ per_clip_s: 530 }), "about 8 min 50 s");
assert.equal(spoken({ per_clip_s: 530, low_s: 490, high_s: 650, exact: false }), "8 to 11 min");
p.draw({ ...answer, now: { fits: false, why: "Too large" }, test_seconds: null, test_unavailable: "Unsupported GPU" });
assert.equal(p.fitline.textContent, "Too large");
assert.equal(p.sectionMore.hidden, true);
assert.match(p.scope.textContent, /minutes/);
assert.equal(p.reason.textContent, "Unsupported GPU");
assert.equal(p.test.disabled, true);

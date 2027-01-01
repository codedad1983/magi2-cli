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
assert.match(p.scope.textContent, /card.*45 s/);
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

// 'What would help?': every line with its time, what brings nothing, and the button for the best values
const pressed = [], q = new Panel({ change: (...x) => pressed.push(x), best: () => pressed.push("best"), unbest: () => pressed.push("unbest") });
const words = e => [e.textContent ?? "", ...e.children.map(c => c instanceof Element ? words(c) : c)].join(" ").replace(/\s+/g, " ");
q.help.open = true;
q.draw(answer);
assert.match(q.helpon.textContent, /Calculating/);
assert.equal(q.better.hidden, true);
const help = [{ group: "ram", text: "64 GB of RAM", change: { pc: { ram_free_gb: 58 } }, per_clip_s: 60, gain_s: 60, exact: true },
  { group: "weights", text: "Weights: QTIP, 2 bits", change: { clip: { weights: "qtip" } }, per_clip_s: 90, gain_s: 30, exact: false, installed: false },
  { group: "card", text: "Another card", nothing: true, fits: true }];
const best = { set: [{ node: "1", input: "ram_gb", value: 0, old: 8, text: "ram_gb 8 → auto" }], was_s: 120, per_clip_s: 80 };
q.draw({ ...answer, help, best, now: { ...now, faster: [{ text: "x", change: { pc: {} }, per_clip_s: 1 }] } });
assert.equal(q.faster.hidden, true);                                  // the longer list has them too
assert.match(words(q.helps.children[0]), /64 GB of RAM.*1 min.*saves 60 s/);
assert.match(q.helps.children[1].title, /Not installed.*Other precision/);
assert.match(words(q.helps.children[2]), /Another card.*nothing to gain here/);
assert.match(q.besttext.textContent, /ram_gb 8 → auto · 1 min 20 s instead of 2 min/);
q.helps.children[0].onclick(); q.setbest.onclick(); q.unbest.onclick();
assert.deepEqual(pressed, [["pc", null, { ram_free_gb: 58 }], "best", "unbest"]);
q.draw({ ...answer, help, best: { set: [], was_s: 80, per_clip_s: 80 }, did: "ram_gb 8 → auto" });
assert.match(q.besttext.textContent, /^Changed: ram_gb 8 → auto/);
assert.deepEqual([q.setbest.hidden, q.unbest.hidden], [true, false]);
q.draw({ ...answer, help, best: { set: [] } });
assert.match(q.besttext.textContent, /already has the best/);

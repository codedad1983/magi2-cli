// Run with node tests/test_clip_handles.mjs. The clip in 'Change Seconds' and the button of 'Improve Clip' in a simulated ComfyUI page, no server or GPU.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";
import * as source from "../web/clip_source.js";
import * as words from "../web/words.js";

class Element extends EventTarget {
  children = []; style = {}; hidden = false; offsetHeight = 200;
  constructor(tag) { super(); this.tagName = tag.toUpperCase(); if (tag === "video") Object.assign(this, { duration: NaN, currentTime: 0, seeking: false, paused: true, src: "" }); }
  textContent = ""; type = ""; title = ""; className = ""; disabled = false; preload = ""; playsInline = false; onclick = null; onkeydown = null; onkeyup = null;
  setAttribute(k, v) { this[k] = v; }
  removeAttribute(k) { this[k] = ""; }
  append(...c) { this.children.push(...c); }
  focus() {} load() {} setPointerCapture() {}
  play() { this.paused = false; return Promise.resolve(); }
  pause() { this.paused = true; }
  getBoundingClientRect() { return { left: 100, width: 500 }; }
  querySelector() { return null; }
}
const document = { createElement: tag => new Element(tag), querySelector: () => null };
const extensions = {}, toasts = [], questions = [], opened = [], uploads = [];
let steps = 0, say = true, made = 0, nextId = 100;
const graph = () => ({ nodes: [], links: new Map(), getNodeById(id) { return this.nodes.find(n => String(n.id) === String(id)); }, add(n) { n.graph = this; n.id ??= nextId++; this.nodes.push(n); } });
let root = graph();
const app = {
  get rootGraph() { return root; }, nodeOutputs: {}, canvas: { selectNode(n) { this.selected = n; } }, registerExtension(e) { extensions[e.name] = e; },
  extensionManager: {
    toast: { add: t => toasts.push(t.detail) }, dialog: { confirm: async q => { questions.push(q.message); return say; } },
    command: { execute: async c => opened.push([c, app.canvas.selected]) }, workflow: { activeWorkflow: { changeTracker: { captureCanvasState() { steps++; } } } },
  },
};
const api = { apiURL: x => `/api${x}`, fetchApi: async (path, { body }) => { uploads.push(body.name); return { ok: true, json: async () => ({ name: body.name, subfolder: "" }) }; } };
class FormData { append(_, blob, name) { this.name = name; } }
const LiteGraph = { createNode: type => { made++; const n = add(null, type, { image: "example.png" }); n.outputs = [{ type: "IMAGE" }, { type: "MASK" }]; n.imgs = [{ naturalWidth: 8 }]; Object.defineProperty(n, "imgs", { get: () => [{ naturalWidth: 8 }], set() {} }); return n; } };
const ctx = vm.createContext({ app, api, document, ...source, say: words.say, CSS: { escape: x => x }, FormData, window: { LiteGraph, confirm: () => say }, setInterval() {}, setTimeout: f => setImmediate(f), clearTimeout() {}, requestAnimationFrame(f) { ctx.frame = f; }, console, URLSearchParams });
vm.runInContext("{" + readFileSync(new URL("../web/clip_range.js", import.meta.url), "utf8").replace(/^import .*$|^export /gm, "") + "\nObject.assign(globalThis, { part, moved, sentence, Range, FROM, TO, WHOLE }); }", ctx);
vm.runInContext("{" + readFileSync(new URL("../web/clip_area.js", import.meta.url), "utf8").replace(/^import .*$|^export /gm, "").replace(/async function frameOf[\s\S]*?\n}\n/, "async function frameOf(url) { if (globalThis.unplayable) throw new Error(); return url; }\n") + "\nObject.assign(globalThis, { paint, caption }); }", ctx);

function add(g, type, values = {}, inputs = []) {
  const node = {
    comfyClass: type, properties: {}, pos: [0, 0], size: [300, 100], inputs: inputs.map(name => ({ name, link: null })), outputs: [{ type: "*" }],
    widgets: Object.entries(values).map(([name, value]) => ({ name, value })),
    computeSize: () => [300, 100], setSize(s) { this.size = s; },
    connect(slot, to, input) { const id = nextId++; to.graph.links.set(id, { id, origin_id: this.id, origin_slot: slot, target_id: to.id, target_slot: input }); to.inputs[input].link = id; },
  };
  g?.add(node);
  return node;
}
const same = (a, b) => assert.deepEqual(JSON.parse(JSON.stringify(a)), b);

// what the numbers mean, and where a drag ends
same(ctx.part(2, 3.5, 5), [2, 3.5]);
same(ctx.part(2, 0, 5), [2, 5]);
same(ctx.part(9, 0, 5), [5, 5]);
same(ctx.moved(0, 1.234, 2, 3.5, 5), [1.2, 3.5]);
same(ctx.moved(0, 4.9, 2, 3.5, 5), [3.4, 3.5]);                             // never beyond the other handle
same(ctx.moved(1, .3, 2, 3.5, 5), [2, 2.1]);
same(ctx.moved(1, 5, 2, 3.5, 5), [2, 0]);                                   // up to the end
same(ctx.moved(1, 4.2, 2, 0, 5), [2, 4.2]);
same(ctx.moved(2, 1, 2, 3.5, 5), [1, 2.5]);                                 // the whole part keeps its length
same(ctx.moved(2, 4.8, 2, 3.5, 5), [3.5, 0]);
same(ctx.moved(2, -3, 2, 3.5, 5), [0, 1.5]);
assert.equal(ctx.sentence(2, 3.5, 5), "1.5 s new, from 2.0 to 3.5 s · clip 5.0 s");
assert.equal(ctx.sentence(2, 0, 5.04), "3.04 s new, from 2.0 s to the end · clip 5.04 s");

// which file it is
same(source.file("a/b.mp4 [output]"), { filename: "b.mp4", subfolder: "a", type: "output" });
same(source.file("clip.mp4"), { filename: "clip.mp4", subfolder: "", type: "input" });
const clip = add(root, "LoadVideo", { file: "my clip.mp4" }), reroute = add(root, "Reroute", {}, [""]);
clip.connect(0, reroute, 0);
const change = add(root, "MAGI2HomeChangeSeconds", { start: 2, end: 3.5 }, ["video", "start", "end"]);
reroute.connect(0, change, 0);
assert.equal(source.clipAt(change, "video", root).filename, "my clip.mp4");
const decoder = add(root, "VAEDecode"), create = add(root, "CreateVideo", {}, ["images"]), save = add(root, "SaveVideo", {}, ["video"]), second = add(root, "MAGI2HomeChangeSeconds", { start: 0, end: 0 }, ["video"]);
decoder.connect(0, create, 0); create.connect(0, save, 0); decoder.connect(0, second, 0);
assert.equal(source.clipAt(second, "video", root), null);                   // not made yet
assert.equal(source.clipAt(second, "video", root, n => n === save ? { images: [{ filename: "x.mp4", subfolder: "video", type: "output" }] } : null).subfolder, "video");
const inner = graph(), block = add(root, "a-block", {}, ["other", "clip"]), deep = add(inner, "MAGI2HomeChangeSeconds", {}, ["video"]);
block.subgraph = inner; inner.inputs = [{ name: "clip" }]; clip.connect(0, block, 1);
inner.links.set(1, { id: 1, origin_id: -10, origin_slot: 0, target_id: deep.id, target_slot: 0 }); deep.inputs[0].link = 1;
assert.equal(source.clipAt(deep, "video", root).filename, "my clip.mp4");

// dragging, by the bar's pixels: 100 to 600 for a clip of 5 s
const range = new ctx.Range(change);
assert.equal(range.video.src, "/api/view?filename=my+clip.mp4&subfolder=&type=input");
range.video.duration = 5;
range.video.dispatchEvent(new Event("loadedmetadata"));
const send = (type, target, x) => { const e = new Event(type); Object.assign(e, { clientX: x, button: 0, pointerId: 1 }); Object.defineProperty(e, "target", { value: target }); range.bar.dispatchEvent(e); };
const values = () => change.widgets.map(w => w.value);
send("pointerdown", range.handles[0], 300);
for (const x of [290, 260, 230, 200]) send("pointermove", range.bar, x);
assert.equal(steps, 0);
send("pointerup", range.bar, 200);
same(values(), [1, 3.5]);
assert.equal(steps, 1);                                                     // one step for Undo
assert.equal(range.video.currentTime, 1);                                   // that frame is shown
send("pointermove", range.bar, 400);
same(values(), [1, 3.5]);                                                   // let go
send("pointerdown", range.chosen, 300);
send("pointermove", range.bar, 350);
send("pointerup", range.bar, 350);
same(values(), [1.5, 4]);
send("pointerdown", range.chosen, 400);
send("pointerup", range.bar, 400);
same(values(), [1.5, 4]);                                                   // a click only shows the frame
assert.equal(range.video.currentTime, 3);
assert.equal(steps, 2);
const key = (k, which, shiftKey = false) => range.handles[which].onkeydown({ key: k, shiftKey, preventDefault() {}, stopPropagation() {} });
key("ArrowRight", 0); key("ArrowRight", 0); key("End", 1); range.handles[1].onkeyup();
same(values(), [1.7, 0]);
assert.equal(steps, 3);
change.widgets[0].value = 2.5;                                              // typed
range.look();
assert.equal(range.handles[0].style.left, "50%");
change.inputs[1].link = 1; range.look();                                    // connected: the handle stays where it is
key("ArrowLeft", 0);
assert.equal(values()[0], 2.5);
assert.equal(range.handles[0].disabled, true);
change.inputs[1].link = null;
range.toggle();
assert.equal(range.video.paused, false);
range.video.currentTime = 4.995; ctx.frame();
assert.equal(range.video.currentTime, 2.5);                                 // again and again
range.box.offsetParent = {}; range.look(); assert.equal(range.video.paused, false);
range.box.offsetParent = null; range.look();                                // another graph is open: nobody sees the clip, and could stop it
assert.equal(range.video.paused, true);
range.toggle(); range.toggle();
assert.equal(range.video.paused, true);
range.video.dispatchEvent(new Event("error"));
assert.match(range.text.textContent, /can't show this clip/);
assert.equal(range.bar.hidden, true);

// the height: enough for the clip, and no more each time it loads again
let least = 400;
const height = () => { range.grown(); ctx.frame(); return change.size[1]; };
change.computeSize = () => [300, least];
change.size = [300, 503]; range.least = null;
assert.equal(height(), 503);
assert.equal(height(), 503);
least = 600; assert.equal(height(), 600);
least = 300; assert.equal(height(), 300);

// the button of 'Improve Clip'
const improve = add(root, "MAGI2HomeImprove", {}, ["video", "area"]), at = 1.2;
assert.equal(ctx.caption(improve), "Paint the area");
await ctx.paint(improve);
assert.match(toasts.pop(), /Connect 'Load Video'/);
clip.connect(0, improve, 0);
clip.widgets.push({ name: "preview", element: { tagName: "VIDEO", readyState: 4, currentTime: at } });
await ctx.paint(improve);
const picture = source.origin(improve, 1, root).node;
assert.equal(made, 1);
assert.equal(source.origin(improve, 1, root).slot, 1);                      // MASK
assert.equal(picture.widgets[0].value, "my clip 1.20 s.png");
assert.equal(opened.pop()[1], picture);
assert.equal(ctx.caption(improve), "Change the area");
picture.widgets[0].value = "clipspace-painted-masked-1.png";                // what the mask editor saves
assert.equal(ctx.caption(improve), "Change the area, at 1.2 s");
await ctx.paint(improve);                                                   // the same frame: the painting stays
assert.equal(uploads.length, 1);
assert.equal(picture.widgets[0].value, "clipspace-painted-masked-1.png");
clip.widgets.at(-1).element.currentTime = 2.4;
say = true; await ctx.paint(improve);                                       // another frame: it asks. "Change it" goes on with the painting
assert.equal(uploads.length, 1);
assert.match(questions.at(-1), /area at 1\.2 s/);
say = null; const before = opened.length; await ctx.paint(improve);         // closed: nothing happens
assert.equal(opened.length, before);
const asked = questions.length;
clip.widgets.at(-1).element.currentTime = 0; await ctx.paint(improve);      // just opened: straight to the painting
assert.equal(questions.length, asked);
assert.equal(uploads.length, 1);
clip.widgets.at(-1).element.currentTime = 2.4;
say = false; await ctx.paint(improve);                                      // "New one"
assert.equal(picture.widgets[0].value, "my clip 2.40 s.png");
assert.equal(made, 1);                                                      // never a second node
improve.inputs[1].link = null; await ctx.paint(improve);                    // taken off: the same one again
assert.equal(source.origin(improve, 1, root).node, picture);
assert.equal(made, 1);
questions.length = 0;
const foreign = add(root, "SolidMask"); foreign.connect(0, improve, 1);
say = false; await ctx.paint(improve);
assert.equal(source.origin(improve, 1, root).node, foreign);                // a wire of somebody else stays
assert.equal(questions.length, 1);
const chosen = add(root, "LoadImage", { image: "mine.png" }); Object.assign(chosen, { imgs: [{ naturalWidth: 8 }] }); chosen.connect(1, improve, 1);
await ctx.paint(improve);
assert.equal(opened.pop()[1], chosen);
assert.equal(chosen.widgets[0].value, "mine.png");
ctx.unplayable = true;
const other = add(root, "MAGI2HomeImprove", {}, ["video", "area"]); clip.connect(0, other, 0);
await ctx.paint(other);
assert.match(toasts.pop(), /can't show this clip/);
assert.equal(made, 1);
console.log("all right");

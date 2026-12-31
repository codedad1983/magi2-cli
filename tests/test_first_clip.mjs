// Run with node tests/test_first_clip.mjs. 'Empty Latent' notices another length in the prompt, a chosen picture switches the way to 'References' on, and 'Text Encode' puts it into the prompt: on the real main workflow.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { say } from "../web/words.js";
const read = name => readFileSync(new URL("../" + name, import.meta.url), "utf8"), module = text => "data:text/javascript," + encodeURIComponent(text);

class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.style = {}; }
  append(...some) { this.children.push(...some); }
  replaceChildren(...some) { this.children = some; }
  addEventListener() {}
  remove() {}
}
globalThis.document = { hidden: false, createElement: tag => new Element(tag) };
globalThis.requestAnimationFrame = f => f(); globalThis.cancelAnimationFrame = () => {};
let tick, extension, finished, saved = 0;
globalThis.setInterval = f => { tick = f; };
const graph = { setDirtyCanvas() {} }, w = JSON.parse(read("workflows/magi2_home_main.json"));
globalThis.app = { registerExtension: e => extension = e, graph, canvas: { graph }, extensionManager: { workflow: { activeWorkflow: { changeTracker: { checkState: () => saved++ } } } } };
globalThis.api = { addEventListener: (_, f) => finished = f };
const store = {}; globalThis.localStorage = { getItem: k => store[k] ?? null, setItem: (k, v) => store[k] = v };
globalThis.say = say;
const parts = { "./shapes.js": module('export const PICTURE = "as first_frame";'), "./estimate.js": module('export const timeAfter = () => "about 25 min";'), "./shots.js": module(read("web/shots.js")), "./row.js": module(read("web/row.js").replace(/^import .*$/m, "")), "./graph.js": module(read("web/graph.js").replace(/^import .*$/m, "")) };
await import(module(read("web/first_clip.js").replace(/^import \{ (app|api|say) \}.*$/gm, "").replace(/from "(\.\/\w+\.js)"/g, (_, name) => `from ${JSON.stringify(parts[name])}`)));

const names = { MAGI2HomeTextEncode: ["text_encoder", "prompt"], MAGI2HomeEmptyLatent: ["width", "height", "seconds"], LoadImage: ["image"], LoadAudio: ["audio"] };
graph.getNodeById = id => graph.nodes.find(n => n.id === id) ?? null;
graph.links = new Map(w.links.map(([id, origin_id, , target_id]) => [id, { id, origin_id, target_id }]));
graph.getLink = id => graph.links.get(id);
graph.nodes = w.nodes.map(n => ({ ...n, comfyClass: n.type, graph, widgets: (names[n.type] ?? []).map((name, i) => ({ name, value: n.widgets_values[i], options: {} })),
  computeSize: () => [300, 100], setSize(size) { this.size = size; }, addDOMWidget(name, type, box) { const it = { name, box }; this.widgets.push(it); return it; } }));
for (const n of graph.nodes) extension.nodeCreated(n);
extension.setup();
const of = type => graph.nodes.find(n => n.type === type), text = of("MAGI2HomeTextEncode"), latent = of("MAGI2HomeEmptyLatent"), value = (n, name) => n.widgets.find(x => x.name === name);
const line = n => n.widgets.find(x => /^magi2_(length|people)/.test(x.name))?.box.children[0].children, press = (n, name) => line(n).find(b => b.textContent === name).onclick();
const prompt = value(text, "prompt"), seconds = value(latent, "seconds"), whole = prompt.value;

const says = n => line(n)?.map(e => e.textContent);
tick(); assert.deepEqual(says(latent), ["30 s: about 25 min. For a first try:", "Only shot 1 (8 s)", "×"]); assert.equal(line(text), undefined);      // before the first clip
press(latent, "Only shot 1 (8 s)"); tick(); assert.equal(seconds.value, 8); assert.doesNotMatch(prompt.value, /SHOT 2/); assert.deepEqual(says(latent), ["Short version.", "Back to 30 s", "×"]);
latent.properties = JSON.parse(JSON.stringify(latent.properties)); tick(); assert.deepEqual(says(latent), ["Short version.", "Back to 30 s", "×"]);      // the whole prompt is in the saved workflow
const less = prompt.value, kept = latent.properties; latent.properties = { ...kept }; prompt.value = "Another prompt."; tick(); assert.equal(latent.properties.magi2_whole_prompt, undefined); prompt.value = less; latent.properties = kept; tick();
finished({ detail: { output: { images: [{ filename: "a.png" }] } } }); assert.equal(store["MAGI2Home.FirstClip"], undefined);
finished({ detail: { output: { images: [{ filename: "a.mp4" }] } } }); assert.equal(store["MAGI2Home.FirstClip"], "1");
press(latent, "Back to 30 s"); tick(); assert.equal(seconds.value, 30); assert.equal(prompt.value, whole); assert.equal(line(latent), undefined); saved = 0;      // a clip was made: nothing more to say
seconds.value = 5; tick(); assert.deepEqual(line(latent).map(e => e.textContent), ["The prompt describes 30 s.", "Only shot 1 (8 s)", "Set 30 s", "×"]);
press(latent, "Set 30 s"); tick(); assert.equal(seconds.value, 30); assert.equal(line(latent), undefined); assert.equal(prompt.value, whole);
seconds.value = 5; tick(); press(latent, "×"); tick(); assert.equal(line(latent), undefined);
seconds.value = 18; tick(); press(latent, "Only shots 1 and 2 (18 s)"); tick(); assert.doesNotMatch(prompt.value, /SHOT 3/); assert.equal(seconds.value, 18); assert.equal(line(latent), undefined); assert.equal(saved, 4);
seconds.options.max = 10; prompt.value = "Duration: 20 seconds\nA cat."; seconds.value = 5; tick(); assert.deepEqual(line(latent).map(e => e.textContent), ["The prompt describes 20 s.", "×"]);
prompt.value = whole; seconds.value = 5; seconds.options = {}; tick(); assert.ok(line(latent)); latent.widgets.push({ name: "frames", value: 81, options: {} }); tick(); assert.equal(line(latent), undefined);      // frames counts, not seconds
latent.widgets = latent.widgets.filter(x => x.name !== "frames"); seconds.value = 30;
prompt.value = "Duration: 60 seconds\nA cat."; seconds.value = 60; tick(); assert.deepEqual(says(latent), ["Over 30 s in one go, clips get stains. For longer films: Scenes or Continue Clip.", "Set 30 s", "×"]);
press(latent, "Set 30 s"); tick(); assert.equal(seconds.value, 30); assert.deepEqual(says(latent), ["The prompt describes 60 s.", "×"]);      // and no button that sets 60 s
seconds.value = 60; tick(); press(latent, "×"); tick(); assert.deepEqual([line(latent), seconds.value], [undefined, 60]);                    // whoever wants it gets it
prompt.value = whole; seconds.value = 30; tick();

const picture = title => graph.nodes.find(n => n.title === title), choose = (n, name) => { const image = value(n, "image"); image.value = name; image.callback(name); };
value(picture("ref_1: Bruno"), "image").callback("example.png"); assert.equal(picture("ref_1: Bruno").mode, 4);                                       // not another picture
choose(picture("ref_1: Bruno"), "me.png");
assert.deepEqual(graph.nodes.filter(n => n.mode === 4).map(n => n.title), ["ref_2: Olga", "ref_3: Kofi", "ref_4: Mei", "First picture", "Last picture", "Your sound", "ref_5: the voice"]);
tick(); assert.deepEqual(line(text).map(e => e.textContent), ["The prompt still describes Bruno in words.", "Use the picture", "×"]);
choose(picture("ref_2: Olga"), "you.png"); tick(); assert.equal(line(text)[0].textContent, "The prompt still describes Bruno and Olga in words.");
press(text, "Use the pictures"); tick(); assert.equal(line(text), undefined);
assert.match(prompt.value, /^ref_1 Named \[Bruno\]: .*\nref_2 Named \[Olga\]: .*\n\[Kofi\]: a tall/m);

// A voice, a first picture, a sound of one's own
const file = (title, name) => { const n = picture(title), x = n.widgets[0]; x.value = name; x.callback(name); return n; }, vae = of("VAELoader"), joined = [];
vae.connect = (slot, to, at) => { joined.push([slot, to.type, to.inputs[at].name]); to.inputs[at].link = 99; };
file("ref_5: the voice", "me.wav"); tick(); assert.equal(line(text)[0].textContent, "The prompt doesn't name your voice yet.");
press(text, "Add a line for it"); tick(); assert.equal(line(text), undefined); assert.match(prompt.value, /^ref_5: the voice\. Keep its sound/);
const shape = { name: "shape", value: "7:5", callback(v) { this.chosen = v; } }; latent.widgets.push(shape);
file("Last picture", "end.png"); assert.deepEqual([shape.value, joined], ["7:5", [[0, "MAGI2HomeEmptyLatent", "vae"]]]);
file("First picture", "start.png"); assert.deepEqual([shape.value, shape.chosen, joined.length], ["as first_frame", "as first_frame", 1]);
file("Your sound", "talk.wav"); assert.deepEqual(graph.nodes.filter(n => n.mode === 4).map(n => n.title), ["ref_3: Kofi", "ref_4: Mei"]);

// The buttons for all of them
const buttons = n => n.widgets.find(x => x.name === "magi2_files").box.children[0].children, push = (n, name) => buttons(n).find(b => b.textContent === name).onclick();
tick(); assert.deepEqual(buttons(text).map(b => b.textContent), ["Your own:", "✓ Bruno", "✓ Olga", "+ Kofi", "+ Mei", "✓ Voice"]); assert.deepEqual(buttons(latent).map(b => b.textContent), ["Your own:", "✓ First picture", "✓ Last picture", "✓ Your sound"]);
let opened = 0; picture("ref_3: Kofi").widgets.push({ type: "button", callback: () => opened++ }); push(text, "+ Kofi"); assert.equal(opened, 1);
const references = of("MAGI2HomeReferences"), encode = of("MAGI2HomeEncodeReferences");
push(text, "✓ Bruno"); push(text, "✓ Olga"); assert.deepEqual([references.mode, encode.mode], [0, 0]);
push(text, "✓ Voice"); assert.deepEqual([references.mode, encode.mode, text.mode], [4, 4, 0]);
push(latent, "✓ Your sound"); tick(); assert.deepEqual(buttons(latent).map(b => b.textContent).slice(1), ["✓ First picture", "✓ Last picture", "+ Your sound"]);

// 'Idea' and the clip each have their seconds
{
  const x = JSON.parse(read("workflows/magi2_home_idea.json")), all = { ...names, MAGI2HomeIdea: ["idea", "seconds"] };
  graph.links = new Map(x.links.map(([id, origin_id, , target_id]) => [id, { id, origin_id, target_id }]));
  graph.nodes = x.nodes.map(n => ({ ...n, comfyClass: n.type, graph, widgets: (all[n.type] ?? []).map((name, i) => ({ name, value: n.widgets_values[i], options: {} })),
    computeSize: () => [300, 100], setSize(size) { this.size = size; }, addDOMWidget(name, type, box) { const it = { name, box }; this.widgets.push(it); return it; } }));
  const clip = of("MAGI2HomeEmptyLatent"), idea = of("MAGI2HomeIdea");
  tick(); assert.equal(line(clip), undefined);
  value(clip, "seconds").value = 10; tick(); assert.deepEqual(says(clip), ["Idea writes for 5 s.", "Set 5 s", "Write for 10 s", "×"]);
  press(clip, "Write for 10 s"); tick(); assert.equal(value(idea, "seconds").value, 10); assert.equal(line(clip), undefined);
  value(idea, "seconds").value = 7; tick(); press(clip, "Set 7 s"); tick(); assert.equal(value(clip, "seconds").value, 7); assert.equal(line(clip), undefined);
}
console.log("ok");

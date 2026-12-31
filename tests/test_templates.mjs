// The names in ComfyUI's template list: every example workflow has one, no name twice, and each leads back to its file. node tests/test_templates.mjs
import { readFileSync, readdirSync } from "node:fs";
import assert from "node:assert/strict";
import { say } from "../web/words.js";

const root = new URL("../", import.meta.url), files = readdirSync(new URL("workflows/", root)).filter(f => f.endsWith(".json")).map(f => f.slice(0, -5));
const packs = { "Our Folder": [...files, "magi2_home_new"], other: ["b", "a"] };
globalThis.api = { getWorkflowTemplates: async () => structuredClone(packs), apiURL: route => "/api" + route };
const code = readFileSync(new URL("web/templates.js", root), "utf-8").replace(/^import .*$/gm, "");
let pack; globalThis.app = { registerExtension: e => pack = e };
globalThis.say = say;
const notices = [], store = {}; let closed = 0; globalThis.notice = (...all) => { notices.push(all); return () => closed++; }; globalThis.localStorage = { getItem: k => store[k] ?? null, setItem: (k, v) => store[k] = v };
const { beginning, openMain, toChoose, welcome } = await import("data:text/javascript," + encodeURIComponent(code));
const list = await api.getWorkflowTemplates(), names = list["Our Folder"];
assert.deepEqual(list.other, ["b", "a"]);
assert.equal(names[0], "MAGI-2 Main workflow");
assert.equal(names.at(-1), "magi2_home_new");
assert.equal(new Set(names).size, files.length + 1);
for (const name of names.slice(0, -1)) assert(!name.startsWith("magi2_home_") && !/[\\/:*?"<>|]/.test(name), `${name}: no name in web/templates.js, or one that can't be a file name`);
const back = names.map(name => api.apiURL(`/workflow_templates/Our Folder/${name}.json`).slice("/api/workflow_templates/Our Folder/".length, -5));
assert.deepEqual([...back].sort(), [...packs["Our Folder"]].sort());
assert.equal(api.apiURL("/workflow_templates/Our Folder/MAGI-2 Main workflow.jpg"), "/api/workflow_templates/Our Folder/magi2_home_main.jpg");
for (const name of names) assert.equal(api.apiURL(`/workflow_templates/Our Folder/${name}`) + ".json", api.apiURL(`/workflow_templates/Our Folder/${name}.json`));   // the picture
assert.equal(api.apiURL("/workflow_templates/Our Folder/MAGI-2 One still picture"), "/api/workflow_templates/Our Folder/magi2_home_still_picture");
assert.equal(api.apiURL("/workflow_templates/other/a.json"), "/api/workflow_templates/other/a.json");
assert.equal(api.apiURL("/queue"), "/api/queue");
for (const file of files) {                                         // the prompt and what one chooses are in the first view, and it isn't too wide to read
  const w = JSON.parse(readFileSync(new URL(`workflows/${file}.json`, root), "utf-8")), graph = { nodes: w.nodes, groups: w.groups.map(g => ({ title: g.title, pos: g.bounding, size: g.bounding.slice(2) })) }, view = beginning(graph);
  const first = graph.groups.find(g => /^1/.test(g.title));
  if (first) assert(view[0] <= first.pos[0] && view[2] >= Math.min(first.pos[0] + first.size[0], view[0] + 1600) && view[2] - view[0] <= 1700, `${file}: ${view}`);
  if (file === "magi2_home_main") {                                 // prompt, Download, the time and the clip: all in the first view
    const whole = beginning(graph), last = graph.groups.find(g => /^2/.test(g.title));
    assert(whole[2] >= last.pos[0] + last.size[0] && whole[2] - whole[0] <= 1600);
    for (const type of ["MAGI2HomeTextEncode", "MAGI2HomeEmptyLatent", "MAGI2HomeLoadModel", "MAGI2HomeKSamplerAdvanced", "SaveVideo"]) {
      const { pos, size } = w.nodes.find(n => n.type === type);
      assert(pos[0] >= whole[0] && pos[0] + size[0] <= whole[2] && pos[1] + size[1] <= whole[3], type);
    }
  }
}
welcome(); welcome(); assert.equal(notices.length, 1); assert.equal(notices[0][2][0], "Open it");      // once
pack.afterConfigureGraph(); assert.equal(closed, 0);      // another workflow opens: the notice stays
app.graph = { nodes: [{ comfyClass: "MAGI2HomeLoadModel" }] }; pack.afterConfigureGraph(); pack.afterConfigureGraph(); assert.equal(closed, 1);      // one of ours is open: it goes, also when it was found under Templates
delete store["MAGI2Home.Known"]; app.graph = { nodes: [{ subgraph: { nodes: [{ comfyClass: "MAGI2HomeLoadModel" }] } }] }; welcome(); assert.equal(notices.length, 1);      // not to somebody who has our nodes open
let asked, opened; api.fetchApi = async route => (asked = route, { ok: true, json: async () => ({}) }); app.loadGraphData = async (...all) => opened = all;
await openMain(); assert.equal(asked, "/workflow_templates/Our%20Folder/magi2_home_main.json"); assert.equal(opened[3], "MAGI-2 Main workflow");
for (const page of readdirSync(new URL("docs/workflows/", root)).filter(f => f.endsWith(".md")))         // the pages call them as the list does
  for (const [, name, file] of readFileSync(new URL(`docs/workflows/${page}`, root), "utf-8").matchAll(/\*\*In \*Templates\*:\*\* \*([^*]+)\*, or the file `(\w+)\.json`/g)) assert.equal(names[files.indexOf(file)] && api.apiURL(`/workflow_templates/Our Folder/${name}.json`), `/api/workflow_templates/Our Folder/${file}.json`, `${page}: ${name}`);

// the examples name files that nobody has: these fields are empty, those that are there stay
const flow = { nodes: [["LoadImage", "example.png"], ["LoadVideo", "clip.mp4"], ["LoadAudio", "sound.wav"], ["LoadImage", "mine.png"], ["VAELoader", "clip.mp4"]].map(([type, name]) => ({ type, widgets_values: [name, "image"] })) };
toChoose(flow, type => type === "LoadImage" ? ["example.png"] : []);
assert.deepEqual(flow.nodes.map(n => n.widgets_values[0]), ["example.png", "", "", "mine.png", "clip.mp4"]);
console.log("all right");

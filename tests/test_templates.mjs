// The names in ComfyUI's template list: every example workflow has one, no name twice, and each leads back to its file. node tests/test_templates.mjs
import { readFileSync, readdirSync } from "node:fs";
import assert from "node:assert/strict";

const root = new URL("../", import.meta.url), files = readdirSync(new URL("workflows/", root)).filter(f => f.endsWith(".json")).map(f => f.slice(0, -5));
const packs = { "Our Folder": [...files, "magi2_home_new"], other: ["b", "a"] };
globalThis.api = { getWorkflowTemplates: async () => structuredClone(packs), apiURL: route => "/api" + route };
const code = readFileSync(new URL("web/templates.js", root), "utf-8").replace(/^import .*$/gm, "");
globalThis.app = {};
const { beginning } = await import("data:text/javascript," + encodeURIComponent(code));
const list = await api.getWorkflowTemplates(), names = list["Our Folder"];
assert.deepEqual(list.other, ["b", "a"]);
assert.equal(names[0], "Main workflow (start here)");
assert.equal(names.at(-1), "magi2_home_new");
assert.equal(new Set(names).size, files.length + 1);
for (const name of names.slice(0, -1)) assert(!name.startsWith("magi2_home_") && !/[\\/:*?"<>|]/.test(name), `${name}: no name in web/templates.js, or one that can't be a file name`);
const back = names.map(name => api.apiURL(`/workflow_templates/Our Folder/${name}.json`).slice("/api/workflow_templates/Our Folder/".length, -5));
assert.deepEqual([...back].sort(), [...packs["Our Folder"]].sort());
assert.equal(api.apiURL("/workflow_templates/Our Folder/Main workflow (start here).jpg"), "/api/workflow_templates/Our Folder/magi2_home_main.jpg");
for (const name of names) assert.equal(api.apiURL(`/workflow_templates/Our Folder/${name}`) + ".json", api.apiURL(`/workflow_templates/Our Folder/${name}.json`));   // the picture
assert.equal(api.apiURL("/workflow_templates/Our Folder/One still picture"), "/api/workflow_templates/Our Folder/magi2_home_still_picture");
assert.equal(api.apiURL("/workflow_templates/other/a.json"), "/api/workflow_templates/other/a.json");
assert.equal(api.apiURL("/queue"), "/api/queue");
for (const file of files) {                                         // the prompt and what one chooses are in the first view, and it isn't too wide to read
  const w = JSON.parse(readFileSync(new URL(`workflows/${file}.json`, root), "utf-8")), graph = { nodes: w.nodes, groups: w.groups.map(g => ({ title: g.title, pos: g.bounding, size: g.bounding.slice(2) })) }, view = beginning(graph);
  const first = graph.groups.find(g => /^1/.test(g.title));
  if (first) assert(view[0] <= first.pos[0] && view[2] >= Math.min(first.pos[0] + first.size[0], view[0] + 1600) && view[2] - view[0] <= 1700, `${file}: ${view}`);
  if (file === "magi2_home_main") assert(view[2] >= graph.groups.find(g => /^2/.test(g.title)).pos[0] + 560);
}
console.log("all right");

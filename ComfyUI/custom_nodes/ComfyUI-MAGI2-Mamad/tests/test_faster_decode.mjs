// A workflow from before 'decoding' offers the faster way, only on a card where auto is faster. node tests/test_faster_decode.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = name => "data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/" + name, import.meta.url), "utf8").replace(/^import .*$/gm, ""));
let extension, said, card;
globalThis.app = { registerExtension: e => extension = e };
globalThis.api = { fetchApi: async path => { assert.equal(path, "/system_stats"); if (!card) throw new Error("closed"); return { json: async () => ({ devices: [{ name: card }] }) }; } };
globalThis.change = (node, ...pairs) => { for (const [w, value] of pairs) w.value = value; };
globalThis.say = text => text;
globalThis.Row = class { say(...words) { said.push(words); } };
globalThis.missing = (await import(read("better_join.js"))).missing;

const page = async name => { card = name; return import(read("faster_decode.js") + `//${name}`); };     // another card: the page is loaded anew
const load = async values => {
  said = [];
  const node = { comfyClass: "MAGI2HomeDecode", graph: {}, widgets: [["video", "all"], ["drop_last_frames", true], ["more", null], ["treble_db", 0], ["even_loudness", false], ["decoding", "auto"]].map(([name, value]) => ({ name, value, ...name === "more" ? { serialize: false } : {} })) };
  node.onConfigure = function () { this.widgets[5].value = values[4] ?? "same as before"; };              // as continued.js does
  extension.nodeCreated(node);
  node.onConfigure({ widgets_values: values });
  await new Promise(r => setTimeout(r, 5));
  return node;
};

const { faster } = await page("cuda:0 NVIDIA GeForce RTX 5090 : cudaMallocAsync");
for (const yes of ["NVIDIA GeForce RTX 5070 Ti", "NVIDIA GeForce RTX 5060 Laptop GPU", "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "NVIDIA RTX PRO 4500 Blackwell"]) assert.ok(faster(yes), yes);
for (const no of ["NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 3050", "NVIDIA RTX 5000 Ada Generation", "Quadro RTX 5000", "NVIDIA B200", "cpu", undefined]) assert.ok(!faster(no), no);

for (const values of [["all", true], ["all", true, 0, false]]) {     // from 2.8.0, from 2.8.7
  const node = await load(values);
  assert.equal(said.length, 1);
  assert.equal(node.widgets[5].value, "same as before");             // nothing changes without the press
  said[0][1][1]();
  assert.equal(node.widgets[5].value, "auto");
  assert.deepEqual(said.at(-1), [""]);
}
for (const chosen of ["same as before", "fast", "auto"]) { await load(["all", true, 0, false, chosen]); assert.deepEqual(said, []); }      // saved with the setting: somebody wanted this
await page("cuda:0 NVIDIA GeForce RTX 4090 : cudaMallocAsync");
assert.equal((await load(["all", true])).widgets[5].value, "same as before");
assert.deepEqual(said, []);
await page("");                                                      // no answer: no line, and the next workflow asks again
await load(["all", true]); assert.deepEqual(said, []);
card = "NVIDIA GeForce RTX 5080"; await load(["all", true]); assert.equal(said.length, 1);
console.log("all right");

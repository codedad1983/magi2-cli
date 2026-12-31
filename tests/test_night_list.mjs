// Run with node tests/test_night_list.mjs. A simulated ComfyUI page, no server or GPU.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";
import { time } from "../web/panel.js";
import { find } from "../web/split_prompts.js";
import { say } from "../web/words.js";

let extension, tick, shown, pasted, now = 1000, state = { rows: [] }, reply = { rows: 0, bad: 0, wrong: [], notes: [] };
const sent = [], notices = [];
const el = (tag, props = {}, ...inside) => ({ tag, ...props, inside: inside.filter(x => x != null), append(...more) { this.inside.push(...more); }, addEventListener() {} });
const text = p => p == null ? "" : typeof p === "string" ? p : `${p.textContent ?? ""}${(p.inside ?? []).map(text).join("")}`;
const buttons = p => p == null || typeof p === "string" ? [] : [...p.tag === "button" ? [p] : [], ...(p.inside ?? []).flatMap(buttons)];
class Panel { root = { style: {}, querySelector: () => null }; show(parts) { shown = parts; } }
const list = { name: "list", value: "" }, prompt = { name: "prompt", value: "A cat" };
const node = { id: 20, comfyClass: "MAGI2HomeNightList", graph: {}, size: [200, 100], widgets: [list, { name: "folder", value: "My night" }], setDirtyCanvas() {} };
const words = { id: 2, widgets: [{ name: "text_encoder", value: "qwen" }, prompt] };
const app = { registerExtension(e) { extension = e; }, async graphToPrompt() { return { output: { 2: { inputs: { prompt: "A cat", references: ["5", 0] } } }, workflow: { nodes: [{ id: 2, widgets_values: ["qwen", "A cat"] }] } }; } };
const api = {
  clientId: "me", apiURL: p => p, addEventListener() {},
  async fetchApi(path, o) { sent.push([path, o?.body && JSON.parse(o.body)]); return { ok: true, json: async () => path.endsWith("/look") ? reply : state }; },
};
class Clock extends Date { static now() { return now; } }
const ctx = vm.createContext({ app, api, say, time, find, Panel, el, all: g => g.nodes, notice: (...n) => notices.push(n), read: () => ({ graph: { 2: {} } }), workflow: () => ({ nodes: [node, words] }),
  document: { addEventListener(name, f) { pasted = f; } }, setInterval(f) { tick = f; }, setTimeout(f) { f(); }, requestAnimationFrame(f) { f(); }, console, Date: Clock, URLSearchParams, FormData });
vm.runInContext(readFileSync(new URL("../web/night_list.js", import.meta.url), "utf8").replace(/^import .*$|^export /gm, ""), ctx);
extension.setup();
extension.nodeCreated(node);
const all = () => shown.map(text).join("\n"), press = name => buttons({ inside: shown }).find(b => b.textContent === name).onclick();

// before the start
await tick(); await tick();
assert.match(all(), /One clip per row/);
list.value = "A cat\nA dog\nA fox";
reply = { rows: 3, bad: 1, wrong: [[3, "seed: 'x' is not a whole number."]], notes: ["Not used: mood."], seconds: 11400, bytes: 6e6, free: 5e6, why: null, sign: "s1" };
await tick(); await tick();
assert.match(all(), /2 clips, about 3 h 10 min, about 6 MB of files/);
assert.match(all(), /Row 3: seed.*\nThe other rows can start without them\.\nOnly 5 MB are free on that drive\.\nNot used: mood\.\nStart the list/);

// the start: the workflow, the place of every value, and then what runs
state = { rows: [{ name: "001 A cat", state: "done", took: 180, files: [{ filename: "a.mp4", subfolder: "My night", type: "output" }] }, { name: "002 A dog", state: "running", files: [] }, { name: "003 A fox", state: "failed", error: "out of memory", files: [] }, { name: "004 x", state: "waiting", files: [] }],
  count: { done: 1, running: 1, waiting: 1, failed: 1, "left out": 0 }, paused: false, why: null, left: 600, signs: ["s1"] };
await press("Start the list");
const [path, body] = sent.at(-1);
assert.equal(path, "/magi2_home/night/start");
assert.deepEqual([JSON.parse(JSON.stringify(body.places)), body.folder, body.client, body.text], [{ "2|prompt": [2, 1] }, "My night", "me", list.value]);
assert.match(all(), /1 done · 1 running · 1 waiting · 1 failed/);
assert.match(all(), /About 10 min left, until/);
assert.match(all(), /✗ 003 A foxout of memory/);
assert.ok(!/Start the list|Add to/.test(all()));                         // the same list is not offered twice
await press("Pause");
assert.deepEqual(sent.at(-1), ["/magi2_home/night/do", { do: "pause" }]);
await press("Repeat the failed ones");
assert.deepEqual(sent.at(-1)[1], { do: "again" });
await press("×");
assert.deepEqual(sent.at(-1)[1], { do: "leave", row: 3 });

// another list while one runs
list.value = "A wolf"; reply = { rows: 1, bad: 0, wrong: [], notes: [], seconds: null, bytes: 0, free: 1, sign: "s2" };
await tick(); await tick();
assert.match(all(), /1 clip\nAdd to the running list/);

// prompts of an assistant, over several lines
list.value = "Prompt 1: A cat sits.\nIt sleeps.\n\nPrompt 2: A dog runs.\nIt barks.";
pasted({ target: { tagName: "TEXTAREA", value: "", selectionStart: 0, selectionEnd: 0 } });
pasted({ target: Object.assign({ tagName: "TEXTAREA", selectionStart: 0, selectionEnd: list.value.length }, { value: list.value }) });
assert.match(list.value, /^A cat sits\.\nIt sleeps\.\n---\nA dog runs\.\nIt barks\.$/);

// dropped files
reply = { rows: 1, bad: 0, wrong: [], notes: [] };
const dropped = [{ type: "", name: "list.csv", text: async () => "\uFEFFwords;seed\nA cat;7" }];
assert.equal(node.onDragDrop({ dataTransfer: { files: dropped } }), true);
await new Promise(r => setTimeout(r, 5));
assert.equal(list.value, "words;seed\nA cat;7");
console.log("all right");

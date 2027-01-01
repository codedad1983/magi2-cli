// 'Night List': how many clips, how long, how much disk, before the start. Then what is done, running, waiting and failed. The server does the work: night_list_node.py.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { read, workflow } from "./estimate.js";
import { all } from "./graph.js";
import { notice } from "./messages.js";
import { time } from "./panel.js";
import { find } from "./split_prompts.js";
import { Panel, el } from "./download.js";
import { say } from "./words.js";

const TYPE = "MAGI2HomeNightList", items = new Map();                // node -> { panel, body, asked, answer, error, busy }
const SIGN = { waiting: "·", running: "▶", done: "✓", failed: "✗", "left out": "–" };
const IMAGE = /^(image|video|audio)\//;
let state = { rows: [] }, waiting = false, polled = 0;

const gb = bytes => bytes < .95e9 ? `${Math.max(1, Math.round(bytes / 1e6))} MB` : `${(bytes / 1e9).toFixed(bytes < 99.5e9 ? 1 : 0)} GB`;
const widget = (node, name) => node.widgets?.find(w => w.name === name);
const send = async (path, body) => {
  const r = await api.fetchApi(`/magi2_home/night/${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return r.json();
};
const open = () => state.rows.some(r => r.state === "waiting" || r.state === "running");
const clips = n => n === 1 ? say("1 clip") : say`${n} clips`;

/** What stands under the list before it is started: [text, bad] */
export function before(a) {
  if (!a) return [];
  if (a.error) return [[a.error, true]];
  if (!a.rows) return [[say("One clip per row, each with its own file. Everything else comes from this workflow.")]];
  const good = a.rows - a.bad, words = [clips(good)];
  if (a.seconds) words.push(say`about ${time(a.seconds, true)}`);
  if (a.bytes) words.push(say`about ${gb(a.bytes)} of files`);
  return [
    [words.join(", "), false, true],
    ...a.wrong.map(([row, why]) => [say`Row ${row}: ${why}`, true]),
    ...a.bad > a.wrong.length ? [[say`More rows with a mistake: ${a.bad - a.wrong.length}.`, true]] : [],
    ...a.bad && good ? [[say("The other rows can start without them.")]] : [],
    ...a.bytes > a.free ? [[say`Only ${gb(a.free)} are free on that drive.`, true]] : [],
    ...a.why ? [[a.why, true]] : [],
    ...a.notes.map(n => [n]),
  ];
}

/** "7 done · 1 running · 15 waiting · 1 failed", and the time left */
export function during(s, now = Date.now()) {
  const c = s.count, words = [say`${c.done} done`, c.running && say`${c.running} running`, c.waiting && say`${c.waiting} waiting`, c.failed && say`${c.failed} failed`, c["left out"] && say`${c["left out"]} left out`].filter(Boolean).join(" · ");
  const until = s.left && !s.paused ? new Date(now + s.left * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : null;
  return [words, until && say`About ${time(s.left, true)} left, until ${until}.`, s.paused && (s.why || say("Paused."))].filter(Boolean);
}

const button = (text, onclick, main, title) => el("button", { type: "button", textContent: text, onclick, className: main ? "main" : "", title: title ?? "" });

async function act(what, row) {
  try {
    const answer = await send("do", { do: what, row });
    if (answer.error) return notice(answer.error, "warn");
    state = answer;
    drawAll();
  } catch { notice(say("ComfyUI does not answer."), "warn"); }
}

function table() {
  const list = el("div", { className: "rows", style: "max-height:190px;overflow-y:auto" });
  list.addEventListener("wheel", e => e.stopPropagation());
  list.append(el("table", {}, ...state.rows.map((r, i) => {
    const file = r.files?.[0], name = file ? el("a", { textContent: r.name, target: "_blank", style: "color:inherit", href: api.apiURL(`/view?${new URLSearchParams(file)}`) }) : r.name;
    const more = r.state === "waiting" ? button("×", () => act("leave", i), false, say("Leave this row out")) : ["failed", "left out"].includes(r.state) && !r.wrong ? button("↻", () => act("again", i), false, say("Make this row again")) : r.took ? time(r.took) : "";
    return el("tr", {}, el("td", { className: r.state === "failed" ? "bad" : r.state === "running" ? "" : "soft" }, `${SIGN[r.state] ?? ""} `, name, r.error ? el("div", { textContent: r.error }) : null), el("td", {}, more));
  })));
  return list;
}

function draw(node, item) {
  const parts = [], going = open();
  if (state.rows.length) {
    const [first, ...rest] = during(state), done = state.rows.length - state.count.waiting - state.count.running;
    parts.push(el("b", { textContent: first }), el("div", { className: "bar" }, el("i", { style: `width:${100 * done / state.rows.length}%` })), ...rest.map(t => el("p", { className: "soft", textContent: t })));
    const scrolled = item.panel.root.querySelector(".rows")?.scrollTop ?? 0, rows = table();
    parts.push(rows);
    requestAnimationFrame(() => { rows.scrollTop = scrolled; });
    parts.push(el("div", { style: "display:flex;flex-wrap:wrap;gap:6px" },
      going && !state.paused ? button(say("Pause"), () => act("pause"), false, say("The running clip is still finished.")) : null,
      going && state.paused ? button(say("Go on"), () => act("go")) : null,
      state.rows.some(r => r.state === "failed" && !r.wrong) ? button(say("Repeat the failed ones"), () => act("again")) : null,
      going && state.count.waiting ? button(say("Leave out the rest"), () => act("leave")) : null,
      !state.count.running ? button(say("Close the list"), () => act("clear"), false, say("The clips stay.")) : null));
  }
  node.setDirtyCanvas?.(true, true);
  const { answer } = item, text = String(widget(node, "list")?.value ?? "").trim(), started = going && state.signs?.includes(answer?.sign);
  if (started) return void item.panel.show(parts);                  // the same list a second time only after it is over
  if (text || !state.rows.length) parts.push(...before(answer).map(([words, bad, strong]) => el(strong ? "b" : "p", { className: bad ? "bad" : strong ? "" : "soft", textContent: words })));
  if (text && answer?.rows > answer?.bad) {
    const start = button(item.busy ? say("Starting …") : going ? say("Add to the running list") : say("Start the list"), () => begin(node, item), true);
    start.disabled = !!item.busy;
    parts.push(start);
  }
  item.panel.show(parts);
}
const drawAll = () => { for (const [node, item] of items) if (node.graph) draw(node, item); };

/** "node|input" -> [node, place in its saved values], so that each MP4 opens with its own row. Not for nodes in a block: ComfyUI then opens the values of the Run. */
export function places(output, saved, graph) {
  const nodes = new Map((saved?.nodes ?? []).map(n => [String(n.id), n])), out = {};
  for (const [id, { inputs }] of Object.entries(output)) {
    const node = graph?.nodes?.find(n => String(n.id) === id), values = nodes.get(id)?.widgets_values;
    if (node && Array.isArray(values)) for (const name of Object.keys(inputs ?? {})) {
      const i = node.widgets?.findIndex(w => w.name === name) ?? -1;
      if (i >= 0 && values[i] === inputs[name]) out[`${id}|${name}`] = [node.id, i];
    }
  }
  return out;
}

async function begin(node, item) {
  item.busy = true;
  draw(node, item);
  try {
    const { output, workflow: saved } = await app.graphToPrompt();
    const answer = await send("start", { graph: output, workflow: saved, places: places(output, saved, workflow()), text: widget(node, "list").value, folder: widget(node, "folder")?.value, together: widget(node, "together")?.value, client: api.clientId });
    if (answer.error) notice(answer.error, "warn");
    else state = answer;
  } catch (e) {
    console.warn("MAGI-2 Home:", e);
    notice(say("ComfyUI does not answer."), "warn");
  }
  item.busy = false;
  draw(node, item);
}

/** Asks after two equal readings of the workflow. */
async function ask() {
  if (document.hidden || waiting || app.configuringGraph) return;
  waiting = true;
  try {
    for (const [node, item] of items) {
      if (!node.graph) continue;
      const text = widget(node, "list")?.value ?? "", together = widget(node, "together")?.value, body = JSON.stringify([read(workflow()).graph, text, together]);          // without the seeds, which change nothing here
      if (body !== item.seen) { item.seen = body; continue; }
      if (body === item.body && Date.now() - item.asked < 60000) continue;
      item.body = body;
      item.asked = Date.now();
      item.answer = await send("look", { graph: (await app.graphToPrompt()).output, text, together });
      draw(node, item);
    }
    const now = Date.now();
    if (now - polled > (open() ? 3000 : 15000) && (items.size || open())) {
      polled = now;
      const r = await api.fetchApi(`/magi2_home/night?client=${encodeURIComponent(api.clientId ?? "")}`), next = await r.json(), changed = JSON.stringify(next) !== JSON.stringify(state);
      state = next;
      if (changed) drawAll();
    }
  } catch { /* the workflow is just changing, or ComfyUI is away */ } finally { waiting = false; }
}

/** Pictures, videos and sounds dropped on the node go into ComfyUI's input folder, a text becomes the list. */
async function take(node, files) {
  const list = widget(node, "list"), names = [];
  for (const file of files) {
    if (!IMAGE.test(file.type)) {
      list.value = (await file.text()).replace(/^\uFEFF/, "").trim();
      continue;
    }
    const form = new FormData();
    form.append("image", file);
    const answer = await api.fetchApi("/upload/image", { method: "POST", body: form });
    if (answer.ok) names.push((await answer.json()).name);
  }
  const item = items.get(node);
  if (item) item.body = null;
  if (names.length) notice(names.length === 1 ? say`${names[0]} is in the input folder. Write its name into the column 'picture', 'video' or 'sound'.` : say`${names.length} files are in the input folder. Write their names into the column 'picture', 'video' or 'sound'.`, "info");
}
const readable = f => IMAGE.test(f.type) || /^text\//.test(f.type) || /\.(txt|csv|tsv|md|json)$/i.test(f.name);

app.registerExtension({
  name: "MAGI2Home.NightList",
  nodeCreated(node) {
    if (node.comfyClass !== TYPE) return;
    const item = { panel: new Panel(node, "magi2_night") }, { onAdded, onRemoved, onDragDrop, onDragOver } = node;
    items.set(node, item);
    node.onAdded = function () { items.set(node, item); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { items.delete(node); return onRemoved?.apply(this, arguments); };
    node.onDragOver = function (e) { return [...e.dataTransfer?.items ?? []].some(i => i.kind === "file") || !!onDragOver?.apply(this, arguments); };
    node.onDragDrop = function (e) {
      const files = [...e.dataTransfer?.files ?? []].filter(readable);
      if (!files.length) return onDragDrop?.apply(this, arguments) ?? false;
      take(node, files);
      return true;
    };
    node.setSize?.([Math.max(480, node.size[0]), Math.max(360, node.size[1])]);
    draw(node, item);
  },
  setup() {
    setInterval(ask, 700);
    // prompts that an assistant wrote, "Prompt 1: …" over several lines: a line --- between them
    document.addEventListener("paste", e => {
      if (e.target?.tagName !== "TEXTAREA" || !items.size) return;
      const { value, selectionStart, selectionEnd } = e.target, alone = !(value.slice(0, selectionStart) + value.slice(selectionEnd)).trim();
      setTimeout(() => {
        const now = e.target.value, node = alone && [...items.keys()].find(n => n.graph && widget(n, "list")?.value === now), found = node && find(now);
        if (found?.sure && found.by === "prompt") widget(node, "list").value = found.prompts.join("\n---\n");
      }, 60);
    }, true);
    setTimeout(async () => {                                         // after a restart: the list goes on, also if this workflow has no such node
      try {
        state = await (await api.fetchApi(`/magi2_home/night?client=${encodeURIComponent(api.clientId ?? "")}`)).json();
        drawAll();
        if (open() && !all(workflow()).some(n => n.comfyClass === TYPE)) notice(state.paused ? say`The night list is paused, ${clips(state.count.waiting)} to go. 'MAGI-2 Home Night List' shows it.` : say`The night list goes on: ${state.count.done} of ${state.rows.length} clips are done. 'MAGI-2 Home Night List' shows it.`, "info");
      } catch { /* an older server */ }
    }, 3000);
  },
});

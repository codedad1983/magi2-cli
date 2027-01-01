// While a node makes several clips, a row above its preview has one button per clip: "Stop clip 2 ×". The others go on. engine/cancel.py does the work.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { say } from "./words.js";

const EVENT = "magi2_home_preview_clips", ENDPOINT = "/magi2_home/cancel_clip", NAME = "magi2_stop_clip";
const runs = new Map();                                              // node id -> { ...what the server said, node, widget, box, size }

const el = (tag, css, props = {}, ...inside) => {
  const e = Object.assign(document.createElement(tag), props);
  e.style.cssText = css;
  e.append(...inside);
  return e;
};

/** A node by its id, also inside subgraphs: "12:5". */
function findNode(id) {
  let graph = app.rootGraph ?? app.graph, node = null;
  for (const part of String(id).split(":")) {
    node = graph?.getNodeById?.(part) ?? graph?.nodes?.find(n => String(n.id) === part) ?? null;
    graph = node?.subgraph;
  }
  return /MAGI2|Sampler/i.test(node?.comfyClass ?? node?.type ?? "") ? node : null;      // another workflow may be open now
}

async function stop(run, clip) {
  if (clip.status !== "active") return;
  const set = status => { clip.status = status; draw(run); };
  set("cancelling");
  try {
    const r = await api.fetchApi(ENDPOINT, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ run_id: run.run_id, clip_index: clip.index }) });
    if (!r.ok) set(r.status === 404 ? "done" : "active");            // 404: it was finished in that moment. Else the server's next message says the rest
  } catch {
    set("active");
  }
}

const WORDS = { active: n => say`Stop clip ${n} ×`, cancelling: n => say`Clip ${n} stops…`, cancelled: n => say`Clip ${n} stopped`, done: n => say`Clip ${n} finished` };

function draw(run) {
  const { box, clips } = run, short = clips.length > 8;              // short: only the numbers
  while (box.children.length > clips.length) box.lastChild.remove();
  while (box.children.length < clips.length) {                       // the buttons stay the same ones: a new one under the mouse would swallow the click
    const at = box.children.length;
    box.append(el("button", "", { type: "button", onclick: () => stop(run, run.clips[at]) }));
  }
  clips.forEach((clip, i) => {
    const words = WORDS[clip.status](clip.index + 1), active = clip.status === "active", button = box.children[i];
    const text = short ? `${clip.index + 1}${{ active: " ×", cancelling: " …", cancelled: " –", done: " ✓" }[clip.status]}` : words;
    if (button.textContent === text) return;
    button.style.cssText = `font:12px system-ui;height:24px;padding:0 8px;border-radius:5px;border:1px solid var(--border-color,#555);color:var(--input-text,#ddd);background:var(--comfy-input-bg,#252525);${active ? "cursor:pointer" : "opacity:.55;cursor:default"}`;
    Object.assign(button, { disabled: !active, textContent: text, title: active ? say("Stops this clip after the current step. The others go on.") : words });
  });
  fit(run);
}

/** The node grows by the row and shrinks again with it. */
function fit(run) {
  cancelAnimationFrame(run.frame);
  run.frame = requestAnimationFrame(() => {
    const { node, widget } = run, high = widget ? (run.box.offsetHeight || 24) + 8 : 0;
    if (!node || high === run.high) return;
    const more = high - (run.high ?? 0);
    run.high = high;
    if (!node.flags?.collapsed) node.setSize([node.size[0], Math.max(node.computeSize()[1], node.size[1] + more)]);
    node.setDirtyCanvas?.(true, true);
  });
}

/** Puts the row above the preview, or moves it to the node that stands for this id now. */
function attach(run) {
  const node = findNode(run.node_id);
  if (node === run.node) return;
  detach(run);
  if (!node) return;
  const high = () => (run.box.offsetHeight || 24) + 8;
  run.node = node;
  run.widget = node.addDOMWidget(NAME, NAME, run.outer, { getMinHeight: high, getMaxHeight: high, hideOnZoom: false, margin: 4, serialize: false });
  run.widget.serialize = false;
  const picture = node.widgets.findIndex(w => w.name?.startsWith("$$"));                 // ComfyUI's own preview
  if (picture >= 0 && picture < node.widgets.length - 1) node.widgets.splice(picture, 0, node.widgets.pop());
}

function detach(run) {
  const { node, widget } = run;
  if (!widget) return;
  run.widget = null;
  widget.onRemove?.();
  run.outer.remove();
  const at = node.widgets.indexOf(widget);
  if (at >= 0) node.widgets.splice(at, 1);
  fit(run);
  run.node = null;
}

function end(id) {
  const run = runs.get(id);
  runs.delete(id);
  if (!run?.widget) return;
  const { node } = run;
  cancelAnimationFrame(run.frame);
  detach(run);
  cancelAnimationFrame(run.frame);
  if (run.high && !node.flags?.collapsed) node.setSize([node.size[0], Math.max(node.computeSize()[1], node.size[1] - run.high)]);
  node.setDirtyCanvas?.(true, true);
}

function hear(said) {
  if (said?.node_id == null) return;
  const id = String(said.node_id);
  if (said.done || !(said.total > 1)) return end(id);
  let run = runs.get(id);
  if (run && run.run_id !== said.run_id) { end(id); run = null; }
  if (!run) {
    run = { box: el("div", "display:flex;flex-wrap:wrap;gap:4px") };
    run.outer = el("div", "", {}, run.box);
    for (const name of ["pointerdown", "mousedown", "dblclick"]) run.outer.addEventListener(name, e => e.stopPropagation());
    runs.set(id, run);
  }
  const waiting = new Set((run.clips ?? []).filter(c => c.status === "cancelling").map(c => c.index));      // a click that the server hasn't heard yet
  Object.assign(run, { run_id: said.run_id, node_id: id, clips: said.clips.map(c => ({ ...c, status: c.status === "active" && waiting.has(c.index) ? "cancelling" : c.status })) });
  attach(run);
  draw(run);
}

app.registerExtension({
  name: "MAGI2Home.StopClip",
  setup() {
    const safe = f => e => { try { f(e); } catch (error) { console.warn("MAGI-2 Home: the buttons that stop one clip don't work here.", error); } };      // must never disturb a run
    api.addEventListener(EVENT, safe(({ detail }) => hear(detail)));
    for (const name of ["execution_success", "execution_error", "execution_interrupted"]) api.addEventListener(name, safe(() => { for (const id of [...runs.keys()]) end(id); }));
  },
  afterConfigureGraph() {                                            // another workflow, or the same one again
    for (const run of runs.values()) { run.high = 0; attach(run); draw(run); }
  },
});

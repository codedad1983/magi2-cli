// 'Load Model' says which files are missing and fetches them: engine/download.py does the work, so it goes on when this page is closed. If nothing is missing, nothing is shown;
// other weights are under "Download weights" in the node's right-click menu.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TYPE = "MAGI2HomeLoadModel", LORAS = ["MAGI2HomeLoadLoRA", "MAGI2HomeLoadLoRAModel"];
const STYLE = `
.m2d { --ink: var(--input-text, #ddd); --soft: color-mix(in srgb, var(--ink) 72%, transparent); --line: color-mix(in srgb, var(--ink) 22%, transparent); --main: var(--primary-background, #0b8ce9);
  --field: var(--comfy-input-bg, #222); box-sizing: border-box; display: grid; gap: 7px; padding: 8px 10px 10px; border: 1px solid var(--main); border-radius: 6px; color: var(--ink);
  font: 12px/1.45 Inter, Arial, sans-serif; font-variant-numeric: tabular-nums; cursor: default; }
.lg-node .m2d { --field: var(--component-node-widget-background, #313235); }
.m2d * { box-sizing: border-box; }
.m2d p { margin: 0; overflow-wrap: anywhere; }
.m2d b { font-size: 14px; font-weight: 600; }
.m2d .soft { color: var(--soft); }
.m2d .bad { color: color-mix(in srgb, #f44 60%, var(--ink)); }
.m2d button { font: inherit; color: var(--ink); background: var(--field); border: 1px solid var(--line); border-radius: 4px; padding: 5px 10px; cursor: pointer; }
.m2d button.main { background: var(--main); border-color: var(--main); color: #fff; font-size: 14px; font-weight: 600; padding: 8px; }
.m2d button:hover:not(:disabled) { filter: brightness(1.15); }
.m2d button:disabled { opacity: .55; cursor: default; }
.m2d :is(button, select, input, summary):focus-visible { outline: 2px solid var(--ink); outline-offset: 1px; }
.m2d select { font: inherit; width: 100%; height: 26px; color: var(--ink); background: var(--field); border: 1px solid var(--line); border-radius: 4px; padding: 0 6px; }
.m2d label { display: flex; gap: 6px; align-items: center; }
.m2d input { margin: 0; accent-color: var(--main); }
.m2d summary { cursor: pointer; color: var(--soft); }
.m2d .bar { height: 10px; border-radius: 5px; background: var(--line); overflow: hidden; }
.m2d .bar i { display: block; height: 100%; background: var(--main); }
.m2d table { width: 100%; border-spacing: 0; margin-top: 4px; }
.m2d td { padding: 2px 0; vertical-align: top; overflow-wrap: anywhere; }
.m2d td + td { padding-left: 10px; text-align: right; white-space: nowrap; }
`;

const el = (tag, props = {}, ...inside) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...inside.filter(x => x != null));
  return e;
};
const gb = bytes => (bytes >= 99.5e9 ? Math.round(bytes / 1e9) : (bytes / 1e9).toFixed(1)) + " GB";
const time = s => s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.floor(s % 3600 / 60)} min left` : s >= 90 ? `${Math.round(s / 60)} min left` : `${Math.round(s)} s left`;
const nodes = graph => (graph?.nodes ?? []).flatMap(n => [n, ...(n.subgraph ? nodes(n.subgraph) : [])]);

const panels = new Map();                                            // node -> its panel
const choice = { weights: null, where: null, lora: null };           // null: the server chooses; for the LoRA: whether the workflow uses it
let answer = null, watching = false, asking = null, open = false;    // open: from the menu, or a download was begun or seen here

const usesLora = name => nodes(app.rootGraph ?? app.graph).some(n => LORAS.includes(n.comfyClass) && n.widgets?.some(w => String(w.value).replaceAll("\\", "/").split("/").at(-1) === name));
const LORA = "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors";          // as in engine/download.py, test_download.py compares them

async function call(path, body) {
  try {
    const r = await api.fetchApi("/magi2_home/" + path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
    return r.status === 404 ? { gone: true } : await r.json();
  } catch {
    return { gone: true };
  }
}

const wish = () => ({ ...choice, lora: choice.lora ?? usesLora(LORA) });

/** Asks what is missing. Several nodes and events at once ask only once. */
function look() {
  clearTimeout(asking);
  asking = setTimeout(async () => {
    if (!panels.size || app.configuringGraph) return;
    take(await call("files", wish()));
  }, 150);
}

function take(a) {
  if (a.gone && !answer) return;
  if (a.gone || a.error) answer = { ...(answer ?? {}), starting: false, error: a.error ?? "ComfyUI does not answer." };
  else answer = a;
  if (answer.job?.state === "running") watch();
  draw();
}

/** Once a second while a download runs. */
async function watch() {
  if (watching) return;
  watching = open = true;
  while (true) {
    await new Promise(r => setTimeout(r, 1000));
    const a = await call("download");
    if (a.gone) { answer = { ...answer, away: true }; draw(); continue; }      // ComfyUI restarts, or the connection to it is lost
    answer = { ...answer, away: false, job: a.job };
    if (a.job?.state !== "running") break;
    draw();
  }
  watching = false;
  if (answer.job?.state === "done") {
    Object.assign(choice, { weights: null, where: null });
    await app.refreshComboInNodes?.();                               // the lists of all loaders, for the new files
  }
  look();
}

const begin = async () => {
  answer = { ...answer, error: null, starting: true };
  draw();
  take(await call("download", wish()));
};
const stop = async () => { answer = { ...answer, stopping: true }; draw(); await call("download/stop", {}); };
const set = (key, value) => { choice[key] = value; look(); };

function content() {
  const a = answer, job = a.job;
  if (job?.state === "running") {
    const checking = job.checking != null, share = checking ? job.checking : job.done / job.total;
    return [
      el("b", { textContent: checking ? "Checking" : "Downloading" }),
      el("div", { className: "bar" }, el("i", { style: `width:${100 * share}%` })),
      el("p", { textContent: a.away ? "ComfyUI does not answer." : checking ? `${job.file}: ${Math.floor(100 * share)} %`
        : `${job.done >= 9.95e9 ? Math.round(job.done / 1e9) : (job.done / 1e9).toFixed(1)} of ${gb(job.total)}` + (job.speed ? `, ${Math.round(job.speed / 1e6)} MB/s` : "") + (job.left != null ? `, ${time(job.left)}` : "") }),
      job.waiting && !a.away ? el("p", { className: "bad", textContent: "No connection. It goes on by itself.", title: job.waiting }) : null,
      el("button", { textContent: a.stopping ? "Stopping" : "Stop", disabled: !!a.stopping, onclick: stop }),
      el("p", { className: "soft", textContent: "You can close this page: it goes on." }),
    ];
  }
  const wants = a.missing || a.error;
  if (!wants && !choice.weights && job?.state === "done") return [el("b", { textContent: "✓ All files are there. Press Run." }), el("button", { textContent: "Close", onclick: close })];
  const begun = (a.files ?? []).reduce((n, f) => n + f.begun, 0), other = !a.missing || a.have.includes("weights") && a.weights;
  const weights = a.weights || open ? el("select", { title: "Which weights", onchange: e => set("weights", e.target.value || null) },
    ...(a.weights ? [] : [el("option", { value: "", textContent: "Choose weights", selected: true })]),
    ...(a.choices ?? []).map(c => el("option", { value: c.key, selected: c.key === a.weights, textContent: `${gb(c.size)}: ${c.says}${c.fits ? "" : " (too large)"}` }))) : null;
  const folder = a.weights && a.folders?.length > 1 ? el("select", { title: "Where the weights go. Your fastest SSD is best", onchange: e => set("where", Number(e.target.value)) },
    ...a.folders.map((f, i) => el("option", { value: i, selected: i === a.where, textContent: f }))) : null;
  const lora = a.have?.includes("lora") ? null : el("label", {}, el("input", { type: "checkbox", checked: wish().lora, onchange: e => set("lora", e.target.checked) }), `LoRA for 8 instead of 16 steps, ${gb(a.lora?.size ?? 0)}`);
  return [
    el("b", { textContent: other ? "Download weights" : begun ? "Download not finished" : "Files are missing" }),
    weights,
    a.why ? el("p", { className: a.lack ? "bad" : "soft", textContent: a.why }) : null,
    folder,
    lora,
    job?.state === "failed" && job.error !== a.error ? el("p", { className: "bad", textContent: job.error }) : null,
    a.error ? el("p", { className: "bad", textContent: a.error }) : null,
    a.lack ? el("button", { textContent: "Check again", onclick: look })
      : el("button", { className: "main", disabled: !a.missing || !!a.starting, onclick: begin, textContent: a.starting ? "Starting" : !a.missing ? "Download" : begun ? `Continue: ${gb(a.need)} left` : `Download ${gb(a.need)}` }),
    a.files?.length ? el("details", { open: !!details, ontoggle: e => { details = e.target.open; fit(); } }, el("summary", { textContent: `${a.files.length} ${a.files.length > 1 ? "files" : "file"}` }),
      el("table", {}, ...a.files.map(f => el("tr", { title: f.folder }, el("td", {}, f.name, el("div", { className: "soft", textContent: `${f.does}, in ${f.folder.split(/[\\/]/).slice(-2).join("/")}` })), el("td", { textContent: gb(f.size) }))))) : null,
    ...(a.left ?? []).map(f => el("p", { className: "soft", textContent: `${f.name} in ${f.folder} holds ${gb(f.size)} of another download. Delete it if you don't need it.` })),
    !a.missing || other ? el("button", { textContent: "Close", onclick: close }) : null,
  ];
}
let details = false;

const close = () => {
  open = false;
  Object.assign(choice, { weights: null, where: null });
  if (answer?.job?.state !== "running") answer = { ...answer, job: null };
  shut = true;
  draw();
  look();
};
let shut = false;                                                    // the finished download was closed: its state stays on the server

function draw() {
  const a = answer;
  if (!a) return;
  if (a.job?.state === "running") shut = false;
  if (shut && a.job && a.job.state !== "running") a.job = null;
  const show = a.missing || a.error || open || a.job?.state === "running";
  for (const [node, panel] of panels) {
    try {
      panel.show(show ? content() : null);
    } catch (e) {
      console.warn("MAGI-2 Home: the panel for missing files failed.", e);
      node.setDirtyCanvas?.(true, true);
    }
  }
}

const fit = () => { for (const panel of panels.values()) panel.fit(); };

class Panel {
  constructor(node) {
    this.node = node;
    this.root = el("div", { className: "m2d" });
    this.box = el("div", {}, el("style", { textContent: STYLE }), this.root);
    for (const name of ["pointerdown", "mousedown", "dblclick"]) this.box.addEventListener(name, e => { if (e.target.closest("input, select, button, summary, label")) e.stopPropagation(); });
  }

  show(parts) {
    if (!parts && !this.widget) return;
    this.before ??= [this.node.size[1], this.node.computeSize()[1]];
    if (parts) {
      this.root.replaceChildren(...parts.filter(Boolean));
      const high = () => (this.root.offsetHeight || 170) + 8;
      this.widget ??= this.node.addDOMWidget("magi2_files", "magi2_home_files", this.box, { getMinHeight: high, getMaxHeight: high, hideOnZoom: false, margin: 4, serialize: false });
      this.widget.serialize = false;
    } else {
      this.widget.onRemove?.();
      this.box.remove();
      this.node.widgets.splice(this.node.widgets.indexOf(this.widget), 1);
      this.widget = null;
    }
    this.fit();
  }

  /** The node grows and shrinks with the panel, and keeps the height that the user added. */
  fit() {
    this.before ??= [this.node.size[1], this.least ?? this.node.computeSize()[1]];
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => {
      const [high, least] = this.before;
      this.before = null;
      if (this.node.flags?.collapsed) return;
      this.least = this.node.computeSize()[1];
      if (this.least !== least || high !== this.node.size[1]) this.node.setSize([this.node.size[0], Math.max(this.least, high + this.least - least)]);
      this.node.setDirtyCanvas?.(true, true);
    });
  }
}

app.registerExtension({
  name: "MAGI2Home.Download",
  nodeCreated(node) {
    if (node.comfyClass !== TYPE) return;
    const panel = new Panel(node), { onAdded, onRemoved, getExtraMenuOptions } = node;
    panels.set(node, panel);
    node.onAdded = function () { panels.set(node, panel); look(); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { panels.delete(node); return onRemoved?.apply(this, arguments); };
    node.getExtraMenuOptions = function (canvas, options) {
      const result = getExtraMenuOptions?.apply(this, arguments);
      options.push({ content: "Download weights", callback: () => { open = true; shut = true; look(); } });
      return result;
    };
    look();
  },
  afterConfigureGraph: look,
  refreshComboInNodes: look,
  setup() { api.addEventListener("reconnected", look); },
});

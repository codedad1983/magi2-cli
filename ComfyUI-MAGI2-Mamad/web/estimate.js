// The node 'MAGI-2 Home Time Estimate' in ComfyUI's page: reads the workflow, asks the server, and lets panel.js draw the answer.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { Panel, said, spoken } from "./panel.js";
import { installActual } from "./actual.js";
import { here } from "./graph.js";
import { say } from "./words.js";

const TYPE = "MAGI2HomeTimeEstimate", MUTED = 2, BYPASSED = 4, WIDTH = 400;
const UNUSED = ["seed", "noise_seed", "control_after_generate", "what_if", "magi2_advisor"];         // they change often and never the time
const views = new Map();                                             // node -> its view
let encoded = null;                                                  // stands for the prompt of the last finished run, which ComfyUI doesn't encode again

// ---- the workflow as the server reads it: { id: { class_type, title, inputs } }. Nodes inside a subgraph have the id "12:5".

const inside = node => node.subgraph?.nodes ? node.subgraph : null;
const idOf = nodes => nodes.map(n => n.id).join(":");
const linkIn = (graph, id) => id == null ? null : graph?.links?.get?.(id) ?? graph?.links?.[id] ?? null;
const all = links => links?.values ? [...links.values()] : Object.values(links ?? {});
const linkOf = (node, slot) => node.getInputLink && !inside(node) ? node.getInputLink(slot) : all(node.graph?.links).find(l => String(l.target_id) === String(node.id) && l.target_slot === slot) ?? null;

/** Whether a wire fits: a type can be a list, "MAGI2_REFERENCES,MAGI2_REF_SPEC". */
const share = (a, b) => a != null && b != null && (a === "*" || b === "*" || String(a).split(",").some(t => String(b).split(",").includes(t)));

/** Where the value of an input comes from: { id, slot } of a node that runs, { widget, node } of a value written on the page, or null. up: the subgraph nodes around this one. */
function origin(node, slot, up, depth = 0) {
  const link = depth < 50 && linkOf(node, slot);
  return link ? follow(node.graph, link, up, depth + 1) : null;
}

function follow(graph, link, up, depth) {
  if (depth > 50) return null;
  if (String(link.origin_id) === "-10") {                            // the input side of a subgraph: go on outside
    const host = up.at(-1), name = graph.inputs?.[link.origin_slot]?.name, slot = host?.inputs?.findIndex(i => i.name === name) ?? -1;
    if (slot < 0) return null;
    const widget = host.widgets?.find(w => w.name === (host.inputs[slot].widget?.name ?? name));
    return origin(host, slot, up.slice(0, -1), depth) ?? (widget ? { widget, node: host } : null);
  }
  const from = graph.getNodeById(link.origin_id);
  if (!from || from.mode === MUTED) return null;
  if (from.mode === BYPASSED) {                                      // the first input that takes this type passes through, as in ComfyUI: the one in the same place first
    const type = from.outputs?.[link.origin_slot]?.type, slots = [link.origin_slot, ...(from.inputs ?? []).keys()], is = i => from.inputs?.[i]?.type;
    const slot = share(is(link.origin_slot), type) ? link.origin_slot : slots.find(i => is(i) === type) ?? slots.find(i => share(is(i), type));
    return slot == null ? null : origin(from, slot, up, depth);
  }
  if (inside(from)) {
    const inner = linkIn(from.subgraph, from.subgraph.outputs?.[link.origin_slot]?.linkIds?.[0]);
    return inner ? follow(from.subgraph, inner, [...up, from], depth + 1) : null;
  }
  if (from.type === "PrimitiveNode") return from.widgets?.[0] ? { widget: from.widgets[0], node: from } : null;
  if (from.isVirtualNode) {                                          // Reroute, Get and Set
    const next = from.resolveVirtualOutput?.(link.origin_slot);
    if (next?.node) return { id: idOf([...up, next.node]), slot: next.slot, node: next.node, up };
    const other = from.getInputLink?.(link.origin_slot) ?? linkOf(from, 0);
    return other ? follow(from.graph, other, up, depth + 1) : null;
  }
  return { id: idOf([...up, from]), slot: link.origin_slot, node: from, up };
}

/** Of a very long text only a number goes along that changes with it. */
const mark = text => "#long:" + [...text].reduce((h, c) => (Math.imul(h, 31) + c.codePointAt(0)) | 0, 7);

// The compact estimate needs settings and file selections, never prompt contents,
// node titles, reference filenames or arbitrary strings from third-party nodes.
const SETTINGS = new Set(["experts", "trunk", "lora_name", "clip_name", "vae_name", "text_encoder", "quality", "upscaler", "bits", "method",
  "add_noise", "return_with_leftover_noise", "read_ahead", "trunk_from_ssd", "keep_experts", "top_k", "sampler_name", "scheduler", "skip_layers", "extra_tokens", "sigmas", "steps"]);
function compactValue(name, v) {
  if (typeof v !== "string" || SETTINGS.has(name)) return v;
  if (name === "prompts" && /^\d{1,3}$/.test(v)) return v;
  if (name === "min_bits" && /^(auto|1|2|4)$/.test(v)) return v;
  if (/(^|\.)(prompt_?\d*|text|value|string)$/.test(name)) return mark(v);
}

/** Walk only active nodes, keeping the subgraph instance that owns each wire. */
function walk(graph, visit, up = []) {
  for (const node of graph?.nodes ?? []) {
    if (node.mode === MUTED || node.mode === BYPASSED) continue;
    if (inside(node)) walk(node.subgraph, visit, [...up, node]);
    else if (!node.isVirtualNode) visit(node, up);
  }
}

/** places: "id|input" -> { widget, node }, to write a value back.
 * The standalone estimator sees the workflow. A sampler sees only its own inputs and decoders. A block, target.subgraph, stands for the sampler inside it. */
function read(graph, target = null, compact = false) {
  const out = {}, places = new Map(), decoders = [];
  let sampler, ambiguous = false;
  const collect = (node, up) => {
    const id = idOf([...up, node]), inputs = {};
    if (Object.hasOwn(out, id)) return;
    out[id] = { class_type: node.comfyClass ?? node.type, title: compact ? undefined : node.title, inputs };
    const put = (name, place) => {
      if (UNUSED.includes(name)) return;
      const raw = place.widget.value;
      if (!["number", "boolean", "string"].includes(typeof raw)) return;
      const v = compact ? compactValue(name, raw) : raw;
      if (v === undefined) return;
      inputs[name] = v.length > 20000 ? mark(v) : v;
      if (!compact) places.set(`${id}|${name}`, place);
    };
    for (const widget of node.widgets ?? []) if (widget.name && widget.type !== "button") put(widget.name, { widget, node });
    (node.inputs ?? []).forEach((input, slot) => {
      const from = origin(node, slot, up);
      if (from?.widget) put(input.name, from);
      else if (from) {
        inputs[input.name] = [from.id, from.slot];
        if (target) collect(from.node, from.up);
      }
    });
  };
  if (!target) walk(graph, collect);
  else {
    walk(graph, (node, up) => {
      if (inside(target) ? up.includes(target) && QUICK.has(node.comfyClass) : node === target) {
        if (sampler) { ambiguous = true; return; }
        sampler = idOf([...up, node]);
        collect(node, up);
      } else if (/decode/i.test(node.comfyClass ?? node.type)) decoders.push({ node, up });
    });
    if (!sampler || ambiguous) return null;
    // Keep only wires that lead back to the sampler. A decoder's VAE is
    // also needed to tell whether all the required files are installed.
    const connected = (node, up, seen) => {
      const id = idOf([...up, node]);
      if (id === sampler) return true;
      if (seen.has(id)) return false;
      seen.add(id);
      return (node.inputs ?? []).some((input, slot) => {
        if (input.name === "vae") return false;
        const from = origin(node, slot, up);
        if (!from?.id || !connected(from.node, from.up, seen)) return false;
        out[id] ??= { class_type: node.comfyClass ?? node.type, inputs: {} };
        out[id].inputs[input.name] = [from.id, from.slot];
        return true;
      });
    };
    for (const { node, up } of decoders) if (connected(node, up, new Set())) {
      const slot = node.inputs.findIndex(i => i.name === "vae");
      const vae = slot >= 0 && origin(node, slot, up);
      if (vae?.id) {
        out[idOf([...up, node])].inputs.vae = [vae.id, vae.slot];
        collect(vae.node, vae.up);
      }
    }
  }
  return { graph: out, places, sampler };
}

function write({ widget, node }, value) {
  if (widget.setValue) widget.setValue(value, { node, canvas: app.canvas });
  else { widget.value = value; widget.callback?.(value, app.canvas, node); }
}

const workflow = () => app.rootGraph ?? app.graph;
export { read, workflow };

/** Writes values into the workflow in one step for Undo. */
function writeAll(changes) {
  const graph = workflow();
  graph.beforeChange?.();
  for (const [place, value] of changes) if (place) write(place, value);
  graph.afterChange?.();
  graph.setDirtyCanvas?.(true, true);
  const tracker = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
  tracker?.captureCanvasState ? tracker.captureCanvasState() : tracker?.checkState?.();
}

/** Selects a node, and brings it into view if it isn't. Inside a subgraph: the subgraph. */
function pointAt(id) {
  let graph = workflow(), node = null;
  for (const part of String(id).split(":")) {
    node = graph?.getNodeById?.(part) ?? graph?.nodes?.find(n => String(n.id) === part);
    if (!node || node.graph === app.canvas.graph) break;
    graph = inside(node);
  }
  if (!node) return;
  app.canvas.deselectAll?.();
  app.canvas.selectNode?.(node, false);
  const [x, y, w, h] = app.canvas.visible_area ?? [], [cx, cy] = [node.pos[0] + node.size[0] / 2, node.pos[1] + node.size[1] / 2];
  if (!(cx > x && cx < x + w && cy > y && cy < y + h)) app.canvas.centerOnNode?.(node);
  app.canvas.setDirty(true, true);
}

async function call(what, body, wait, signal) {
  try {
    return await (await api.fetchApi(`/magi2_home/${what}`, { method: "POST", headers: { "Content-Type": "application/json" }, body, signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(wait)]) : AbortSignal.timeout(wait) })).json();
  } catch {
    return { error: say("ComfyUI does not answer. If its window is closed, start it again, then reload this page (F5).") };
  }
}

// ---- one node

class View {
  constructor(node, dialog = null) {
    this.dialog = dialog;
    this.node = node;
    this.state = {};                                                 // { sampler, clip: {typed}, pc: {typed}, open: [parts] }, saved with the workflow
    this.asked = 0;
    this.panel = new Panel({
      change: (part, key, value) => {
        const values = Object.entries({ ...this.state[part], ...(key === null ? value : { [key]: value }) });
        this.put({ [part]: Object.fromEntries(values.filter(([, v]) => v != null && v !== "")) });
      },
      back: () => this.put({ clip: {}, pc: {} }),
      pick: id => this.put({ sampler: id }),
      open: (part, open) => {
        const parts = new Set(this.state.open);
        parts[open ? "add" : "delete"](part);
        this.state = { ...this.state, open: [...parts] };
      },
      point: id => this.point(id),
      apply: () => this.apply(),
      best: () => this.best(),
      unbest: () => this.unbest(),
      measure: () => this.measure(),
      test: () => this.test(),
      cancel: () => this.cancel(),
      grown: () => this.fit(),
    });
    this.box = document.createElement("div");
    this.box.append(this.panel.root);
    for (const name of ["pointerdown", "mousedown", "dblclick"]) this.box.addEventListener(name, e => { if (e.target.closest("input, select, button, summary, a")) e.stopPropagation(); });
  }

  /** What is saved, without what is empty. */
  get value() {
    return Object.fromEntries(Object.entries(this.state).filter(([, v]) => v != null && (typeof v !== "object" || Object.keys(v).length)));
  }

  set value(v) {
    this.state = v && typeof v === "object" ? { ...v } : {};
    const open = [...(this.state.open ?? [])];
    for (const part of ["clip", "pc", "help", "more", "files", "steps"]) this.panel[part].open = open.includes(part);
    this.last = this.did = null;
    this.testResult = null;
  }

  put(change) {
    this.state = { ...this.state, ...change };
    workflow()?.setDirtyCanvas?.(true, true);
    this.ask();
  }

  body() {
    const data = read(workflow(), this.dialog ? this.node : null);
    if (!data) return null;
    return { graph: data.graph, me: this.dialog ? undefined : this.path, sampler: data.sampler ?? this.state.sampler,
      what_if: { clip: this.state.clip, pc: this.state.pc }, encoded, real: this.checked?.real, help: this.panel.help.open || undefined };            // help: counted only while somebody looks
  }

  /** The id of this node as the server knows it, with the subgraphs around it. */
  get path() {
    const find = (graph, up) => {
      for (const n of graph?.nodes ?? []) {
        if (n === this.node) return idOf([...up, n]);
        const deeper = inside(n) && find(n.subgraph, [...up, n]);
        if (deeper) return deeper;
      }
    };
    return find(workflow(), []);
  }

  /** During a run the node saw the real prompt and latent. */
  ran(news) {
    this.checked = news;
    this.ask();
  }

  /** Shows which sampler is meant: selects it, and brings it into view if it isn't. */
  point(id) {
    pointAt(id);
  }

  /** Asks if something changed since the last time, and every 20 seconds because free memory changes too. */
  async ask(anyway = true) {
    if (this.measuring || this.closed) return;
    let request;
    try { request = this.body(); } catch (e) {
      console.warn("MAGI-2 Home Time Estimate cannot read the workflow:", e);
      return;
    }
    if (!request) { this.dialog?.close(); return; }
    const body = JSON.stringify(request);
    const now = Date.now();
    if (body !== this.last && this.testResult) {
      this.testResult = null;
      this.panel.result.hidden = true;
    }
    if (this.testId) {
      if (body !== this.last) this.cancel();
      return;
    }
    if (!anyway && body === this.last && now - this.asked < 20000) return;
    if (this.waiting) { this.next = true; return; }                  // one question at a time; the newest comes after it
    this.panel.test.disabled = true;
    [this.last, this.asked, this.waiting] = [body, now, true];
    pauseQuick();
    if (this.dialog) this.controller = new AbortController();
    const a = await call("estimate", body, 30000, this.controller?.signal);
    this.waiting = false;
    if (this.closed) return;
    if (this.dialog && !a.error) {
      const target = request.sampler;
      if (a.sampler !== target) a.error = say("Connect this sampler before estimating.");
      else a.samplers = (a.samplers ?? []).filter(s => s.id === target);
    }
    if (!this.measuring && !this.next) this.show(a);
    if (this.next) { this.next = false; this.ask(); }
  }

  show(a) {
    this.answer = a.error ? { now: { fits: false, wrong: true, why: say`The estimate failed: ${a.error}`, pc: {} }, clip: {} } : a;
    this.answer.note = this.answer.checked || !this.checked?.real ? this.checked?.note : null;                     // the server drops what a run saw when the settings change
    this.answer.did = this.did?.text;
    this.panel.draw({ ...this.answer, testResult: this.testResult }, this.state);
  }

  /** One explicit request. Neither the result nor the cancellation key belongs in a saved workflow. */
  async test() {
    if (this.panel.test.disabled || this.testId || this.measuring) return;
    const body = this.body();
    if (this.waiting || JSON.stringify(body) !== this.last) return this.ask();
    pauseQuick();
    this.testId = Array.from(crypto.getRandomValues(new Uint8Array(16)), x => x.toString(16).padStart(2, "0")).join("");
    this.testResult = null;
    this.panel.draw({ ...this.answer, busy: "testing" }, this.state);
    const result = await call("test_full_size", JSON.stringify({ ...body, test_id: this.testId }), 600000);
    this.testId = null;
    this.cancelling = false;
    this.testResult = result.error || result.message || say("No test result received.");
    this.ask();
  }

  async cancel() {
    const id = this.testId;
    if (!id || this.cancelling) return;
    this.cancelling = true;
    this.panel.draw({ ...this.answer, busy: "cancelling" }, this.state);
    const result = await call("cancel_full_size", JSON.stringify({ id }), 10000);
    if (this.testId === id && result.error) {
      this.cancelling = false;
      this.panel.draw({ ...this.answer, busy: "testing", testResult: result.error }, this.state);
    }
  }

  async measure() {
    if (this.testId || this.measuring) return;
    pauseQuick();
    this.measuring = true;
    this.panel.draw({ ...this.answer, busy: "measuring" }, this.state);
    const result = await call("measure", JSON.stringify(this.body()), 600000);
    this.measuring = false;
    if (result.error) app.extensionManager?.toast?.add?.({ severity: "warn", summary: "MAGI-2 Home Time Estimate", detail: result.error, life: 8000 });
    this.ask();
  }

  /** Writes the tried settings into the workflow, as if the user had typed them there. */
  apply() {
    const data = read(workflow(), this.dialog ? this.node : null);
    if (!data || this.dialog && (this.waiting || JSON.stringify(this.body()) !== this.last)) return this.ask();
    const { places } = data, { set = [], missing = [] } = this.answer ?? {};
    writeAll(set.map(({ node, input, value }) => [places.get(`${node}|${input}`), value]));
    this.put({ clip: Object.fromEntries(Object.entries(this.state.clip ?? {}).filter(([k]) => missing.includes(k))) });
  }

  /** Writes the best values for this PC into the nodes. What stood there is kept for Undo. */
  best() {
    const data = read(workflow(), this.dialog ? this.node : null), set = this.answer?.best?.set;
    if (!data || !set?.length || this.waiting || JSON.stringify(this.body()) !== this.last) return this.ask();                 // the workflow has changed since
    const done = set.map(c => ({ ...c, place: data.places.get(`${c.node}|${c.input}`) })).filter(c => c.place);
    if (!done.length) return;
    this.did = { text: done.map(c => c.text).join(", "), old: done.map(c => [c.place, c.place.widget.value]), new: done.map(c => c.value) };
    writeAll(done.map(c => [c.place, c.value]));
    this.ask();
  }

  /** Takes them back, except those that the user has changed since. */
  unbest() {
    const { did } = this;
    if (!did) return;
    this.did = null;
    writeAll(did.old.filter(([place], i) => place.widget.value === did.new[i]));
    this.ask();
  }

  /** The node is as high as what it shows. */
  fit() {
    if (this.dialog) return;
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => {
      const node = this.node, high = this.panel.root.offsetHeight;
      if (!high || high === this.high || node.flags?.collapsed) return;
      this.high = high;
      node.setSize([node.size[0], node.computeSize()[1]]);
      node.setDirtyCanvas?.(true, true);
    });
  }
}

// ---- a single line on each sampler, sharing one on-demand dialog
export const QUICK = new Set(["MAGI2HomeSampler", "MAGI2HomeKSampler", "MAGI2HomeKSamplerAdvanced", "MAGI2HomeRunTogether"]);
const buttons = new WeakMap();
let opened, pending, running = false;
const active = () => app.canvas?.graph ?? app.graph ?? workflow();

/** The line says the answer. fix: { text, title, run }, a button beside it for what is wrong. */
const estimating = say("Estimating the time…"), unconnected = say("Connect model, prompt and latent to see the time");
function caption(item, text, bad = false, fix = null, title = text) {
  if (text !== estimating) item.time = null;            // while it is computed again, the last one stays
  item.button.textContent = text;
  item.button.title = `${title}\n${say("Click for details.")}`;
  item.button.style.color = bad ? "#fff" : "var(--input-text, #ddd)";
  item.button.style.background = bad ? "#9b2828" : "var(--comfy-input-bg, #252525)";
  item.fix.style.display = fix ? "" : "none";
  item.fix.textContent = fix?.text ?? "";
  item.fix.title = fix?.title ?? "";
  item.fix.onclick = fix?.run ?? null;
}

/** The time that the sampler behind this node shows, also behind 'Join Texts': for the prompts' own node. */
export function timeAfter(node, deep = 3) {
  const { graph } = node;
  for (const output of node.outputs ?? []) for (const id of output.links ?? []) {
    const link = graph?.getLink?.(id) ?? graph?.links?.[id], next = link && graph.getNodeById(link.target_id);
    const time = next && (buttons.has(next) ? buttons.get(next).time : deep > 0 && !next.widgets?.some(w => w.name === "seed") ? timeAfter(next, deep - 1) : null);
    if (time) return time;
  }
  return null;
}

const leaf = v => String(v).replaceAll("\\", "/").split("/").at(-1);
const stem = v => leaf(v).replace(/\.safetensors$/, "");
const loaders = graph => Object.keys(graph).filter(id => graph[id].class_type === "MAGI2HomeLoadModel");

/** Chooses the installed file in the loader that names the missing one. */
function useInstalled(node, name, use) {
  const data = read(workflow(), node), changes = [];
  for (const [key, place] of data?.places ?? []) {
    if (leaf(place.widget.value) !== name) continue;
    const values = place.widget.options?.values, found = (Array.isArray(values) ? values : []).find(v => leaf(v) === use);
    if (!found) continue;
    changes.push([place, found]);
    if (key.endsWith("|experts")) changes.push([data.places.get(key.replace(/experts$/, "trunk")), "auto"]);
  }
  changes.length ? writeAll(changes) : openAdvisor(node, "files");
}

/** Sets the largest clip that fits, as the panel would after "Try" and "Set in the workflow". */
async function useClip(node, clip) {
  const data = read(workflow(), node);
  const a = data && await call("estimate", JSON.stringify({ graph: data.graph, sampler: data.sampler, what_if: { clip } }), 30000);
  a?.set?.length ? writeAll(a.set.map(({ node: id, input, value }) => [data.places.get(`${id}|${input}`), value])) : openAdvisor(node);
}

/** How long the sampler behind this node takes with other values, in words, or null. For what another node makes only during the run. */
export async function ask(node, clip) {
  const id = read(workflow(), node, true)?.sampler;                 // its path, also in a block
  const a = id && await call("estimate", JSON.stringify({ graph: read(workflow(), null, true).graph, me: id, what_if: { clip } }), 30000), t = a?.tried;
  return t?.fits && Number.isFinite(t.total_s) ? spoken(t, t.total_s / t.per_clip_s) : null;
}

async function toDownload(node) {
  if (simple()) {                                                    // the download stands in 'Load Model', and the simple view has no nodes
    await app.extensionManager?.command?.execute("Comfy.ToggleLinear");
    await new Promise(r => setTimeout(r, 400));
  }
  const [id, more] = loaders(read(workflow(), node)?.graph ?? {});
  id && !more ? pointAt(id) : openAdvisor(node, "files");            // 'Load Model' shows the download itself
}

/** 'Load Model' shows which file auto takes, and why in its tooltip. */
function nameAuto(a, body, node) {
  const ids = loaders(body.graph), model = a.files?.items?.find(f => f.role === "Model");
  if (ids.length !== 1 || body.graph[ids[0]].inputs.experts !== "auto" || !model) return;
  const place = read(workflow(), node)?.places.get(`${ids[0]}|experts`);
  const widget = place?.widget;
  if (!widget?.options) return;
  const chosen = model.state === "ready" && /automatically/.test(model.note);
  widget.options.getOptionLabel = v => v === "auto" && chosen ? `auto: ${stem(model.name)}` : String(v ?? "");
  widget.magi2Tip ??= widget.tooltip || (place.node.constructor.nodeData?.input?.required?.experts?.[1]?.tooltip ?? "");
  widget.tooltip = chosen ? `${model.name}\n${model.note}\n\n${widget.magi2Tip}` : widget.magi2Tip;
  place.node.setDirtyCanvas?.(true, true);
}

function summarize(item, a, id) {
  const { node } = item;
  if (a?.error) return caption(item, a.error);
  if (!a?.now || a.sampler !== id) return caption(item, unconnected);
  const { now, files, clip } = a;
  const needed = files?.items?.filter(f => !f.optional) ?? [];
  const issue = needed.find(f => f.state === "missing" || f.state === "incomplete") ?? needed.find(f => f.state === "alternative");
  if (issue) {
    const name = issue.name || issue.role || say("a required file"), gone = needed.filter(f => f.state === "missing");
    const text = issue.state === "incomplete" ? say`Incomplete: ${name}` : gone.length > 1 ? say("Files are missing") : say`Missing: ${issue.any ? say("the model's weights") : name}`;      // how many: 'Load Model' says it, with the files of the other nodes
    const fix = issue.use ? { text: say`Use ${stem(issue.use)}`, title: say`Installed. Chooses ${issue.use} instead.`, run: () => useInstalled(node, name, issue.use) }
      : issue.url ? { text: say("Download"), title: say("Shows the download in 'Load Model'."), run: () => toDownload(node) }
        : { text: say("Files"), title: say("Shows all files of this workflow."), run: () => openAdvisor(node, "files") };
    return caption(item, text, true, fix, [text, ...(gone.length > 1 ? gone.map(f => f.name) : []), issue.note].filter(Boolean).join("\n"));
  }
  const many = a.generations?.length || clip?.clips?.value > 1;
  const seconds = many ? now.total_s : now.per_clip_s;
  if (now.wrong || now.fits !== true || !Number.isFinite(seconds)) {
    const why = (now.why || say("No time estimate.")).replace(/^Probably does not fit\. /, ""), size = now.largest?.clip;
    return caption(item, say.heard(why), !!now.wrong, size ? { text: say`Set ${said(size)}`, title: say("The largest that fits. Ctrl+Z undoes it."), run: () => useClip(node, size) } : null, say.heard(now.why || why));
  }
  const assumed = !!a.latent || ["width", "height", "seconds", "fps"].some(k => clip?.[k]?.from === "assumed");
  const time = spoken(now, many ? now.total_s / now.per_clip_s : 1), takes = many ? say`${time} for all clips` : time, Takes = takes[0].toUpperCase() + takes.slice(1);
  caption(item, assumed ? say`${Takes}, if the size is ${clip?.width?.value} × ${clip?.height?.value}` : files?.ready === true ? say`✓ Ready: ${takes}` : say`${Takes} · Check the files`);
  item.time = assumed ? null : time;
}

function pauseQuick() {
  pending?.controller.abort();
}

function openAdvisor(node, part = null) {
  if (opened || !node.graph || node.graph !== active()) return;
  pauseQuick();
  const dialog = document.createElement("dialog"), head = document.createElement("div"), close = document.createElement("button");
  const view = opened = new View(node, dialog);
  dialog.setAttribute("aria-label", say("MAGI-2 time estimate"));
  dialog.style.cssText = "width:min(450px,94vw);max-height:88vh;overflow:auto;box-sizing:border-box;padding:0 12px 12px;border:1px solid var(--border-color,#555);border-radius:10px;color:var(--input-text,#ddd);background:var(--comfy-menu-bg,#222)";
  head.style.cssText = "position:sticky;top:0;z-index:1;display:flex;justify-content:space-between;align-items:center;padding:10px 6px;background:inherit;font:600 14px system-ui";
  close.textContent = say("Close");
  close.style.cssText = "color:inherit;background:transparent;border:1px solid currentColor;border-radius:4px;padding:4px 10px;cursor:pointer";
  close.onclick = () => dialog.close();
  head.append(say("MAGI-2 time estimate"), close);
  const help = document.createElement("div");
  help.style.cssText = "display:flex;flex-wrap:wrap;gap:4px 14px;padding:10px 6px 0;font:12px system-ui";
  for (const [text, page] of [[say("What to take for 8 to 32 GB"), "your-pc.html#what-to-take"], [say("What makes it faster?"), "faq.html#speed"], [say("All times"), "results.html#clips"]]) {
    const a = document.createElement("a");
    Object.assign(a, { textContent: text, href: `https://mamad8c.github.io/ComfyUI-MAGI2-Mamad/${page}`, target: "_blank", rel: "noopener" });
    a.style.cssText = "color:inherit;text-decoration:underline";
    help.append(a);
  }
  dialog.append(head, view.box, help);
  dialog.addEventListener("close", () => {
    view.closed = true;
    view.controller?.abort();
    view.cancel();
    dialog.remove();
    opened = null;
    const item = buttons.get(node);
    if (item) item.checked = null;
  }, { once: true });
  document.body.append(dialog);
  dialog.showModal();
  if (part) view.panel[part].open = true;
  view.ask();
}

export function installQuick(node) {
  if (buttons.has(node)) return;
  const box = document.createElement("div"), button = document.createElement("button"), fix = document.createElement("button");
  button.type = fix.type = "button";
  button.setAttribute("aria-haspopup", "dialog");
  button.style.cssText = "flex:1;min-width:0;height:26px;box-sizing:border-box;text-align:left;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;cursor:pointer;padding:0 8px;border:1px solid var(--border-color,#555);border-radius:5px;font:12px system-ui";
  fix.style.cssText = "flex:none;max-width:60%;height:26px;box-sizing:border-box;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;cursor:pointer;padding:0 10px;border:0;border-radius:5px;font:600 12px system-ui;color:#fff;background:var(--primary-background,#0b8ce9)";
  box.style.cssText = "display:flex;gap:4px;width:100%";
  box.append(button, fix);
  const item = { node, button, fix };
  buttons.set(node, item);
  caption(item, estimating);
  for (const event of ["pointerdown", "mousedown", "dblclick"]) box.addEventListener(event, e => e.stopPropagation());
  button.onclick = () => openAdvisor(node);
  const height = () => node.subgraph && !globalThis.LiteGraph?.vueNodesMode ? 42 : 34;       // a block has no more fields below it: the line would stick out in the classic look
  const advisor = node.addDOMWidget("magi2_advisor", "magi2_home_advisor", box, { getMinHeight: height, getMaxHeight: height, hideOnZoom: false, margin: 4, serialize: false });      // 4 + 26 + 4: with ComfyUI's margin of 10, the line lay over "More settings" when that button came after it
  advisor.label = "time";                                            // its name in the simple view
  advisor.serialize = false;                                         // takes no place among the saved values: a later version would read it as the value of a new input
  // An item is discovered through the active graph, including after a move into a subgraph.
  const removed = node.onRemoved;
  node.onRemoved = function () {
    if (opened?.node === node) opened.dialog.close();
    if (pending?.item === item) pauseQuick();
    item.body = null;
    item.since = null;
    caption(item, estimating);
    return removed?.apply(this, arguments);
  };
}

/** ComfyUI's simple view: a form in place of the nodes. */
const simple = () => app.canvas?.canvas?.isConnected === true && app.canvas.canvas.offsetWidth === 0;

function visible(node) {
  if (node.graph !== active() || node.mode === MUTED || node.mode === BYPASSED) return false;
  if (simple()) return buttons.get(node)?.button.offsetWidth > 0;
  if (node.flags?.collapsed) return false;
  const area = app.canvas?.visible_area;
  if (!area || !node.pos || !node.size) return true;
  const [x, y, w, h] = area, [left, top] = node.pos;
  return left < x + w && top < y + h && left + node.size[0] > x && top + node.size[1] > y;
}

function quickBody(node) {
  try {
    const data = read(workflow(), node, true);
    return data && JSON.stringify({ graph: data.graph, sampler: data.sampler });
  } catch {
    return null; // graph in transition
  }
}

// Work only after two stable reads. A single background request yields to
// explicit estimates, hardware checks, graph changes and execution.
function refreshQuick() {
  if (opened) {
    if (opened.node.graph !== active()) opened.dialog.close();
    else if (!running) opened.ask(false);
    return;
  }
  if (pending && !visible(pending.item.node)) pauseQuick();
  if (running || pending || [...views.values()].some(v => v.waiting || v.testId || v.measuring)) return;
  const now = Date.now();
  for (const node of active()?.nodes ?? []) {
    const item = buttons.get(node);
    if (!item || !visible(node)) continue;
    if (item.since == null) { item.since = now; continue; } // leave graph loading alone
    if (now - item.since < 600 || now - item.read < 800) continue;
    item.read = now;
    const body = quickBody(node);
    if (!body) {
      item.body = null;
      caption(item, unconnected);
      continue;
    }
    if (item.body !== body) {
      item.body = body;
      item.checked = null;
      caption(item, estimating);
      continue;
    }
    if (item.checked != null && now - item.checked < 20000) continue;
    const controller = new AbortController();
    pending = { item, controller };
    call("estimate", body, 30000, controller.signal).then(a => {
      if (controller.signal.aborted || !visible(node) || item.body !== body || quickBody(node) !== body) return;
      const asked = JSON.parse(body);
      summarize(item, a, asked.sampler);
      if (!a.error && a.sampler === asked.sampler) nameAuto(a, asked, node);
      item.checked = Date.now();
    }).finally(() => { pending = null; });
    break;
  }
}

function look(anyway) {
  if (document.hidden || app.configuringGraph) return pauseQuick();
  for (const [, view] of here(views)) view.ask(anyway);
  refreshQuick();
}

app.registerExtension({
  name: "MAGI2Home.TimeEstimate",

  /** The panel is a widget that only the page knows. It is saved with the workflow but not sent with a run: a what-if must never make ComfyUI run the sampler again. */
  nodeCreated(node) {
    if (QUICK.has(node.comfyClass)) return installQuick(node);
    if (node.comfyClass !== TYPE) return;
    const view = new View(node), high = () => (view.panel.root.offsetHeight || 330) + 8;
    node.addDOMWidget("what_if", "magi2_home_estimate", view.box, {
      getValue: () => view.value, setValue: v => { view.value = v; }, getMinHeight: high, getMaxHeight: high, hideOnZoom: false, margin: 4, serialize: false,
    });
    views.set(node, view);
    if (node.size[0] < WIDTH) node.setSize([WIDTH, node.size[1]]);
    const { onAdded, onRemoved } = node;                 // a node is removed and added again when it moves into a subgraph
    node.onAdded = function () { views.set(node, view); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { view.cancel(); views.delete(node); return onRemoved?.apply(this, arguments); };
  },

  setup() {
    installActual(app, api);
    setInterval(look, 400, false);
    let text = null;
    api.addEventListener("execution_start", () => {
      pauseQuick();
      text = views.values().next().value?.answer?.text ?? null;
    });
    api.addEventListener("executed", ({ detail }) => {
      const news = detail?.output?.magi2_estimate?.[0];
      if (news) for (const view of views.values()) if (view.path === String(detail.node)) view.ran(news);
    });
    api.addEventListener("execution_success", () => { encoded = text; });
    for (const name of ["execution_start", "execution_success", "execution_error", "execution_interrupted"]) api.addEventListener(name, () => {
      running = name === "execution_start";
      setTimeout(look, 800, true);
    });
    api.addEventListener("status", ({ detail }) => { if (detail?.exec_info?.queue_remaining === 0) running = false; });       // a run that ended with ComfyUI itself never says so
  },
});

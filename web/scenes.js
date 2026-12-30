// The scenes of a film as boxes, one for each, in 'Scenes' and in 'Idea'. The text with a line --- between two scenes stays the stored value, so every saved workflow goes on working.
// 'Scenes' also shows how far each one is. If its text comes from another node, it lists those scenes, only to read. After 'scene again', 'run' goes back to 'next scene'.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { find, record } from "./graph.js";
import { say } from "./words.js";

const TYPES = { MAGI2HomeScenes: "scenes", MAGI2HomeIdea: "prompt" };       // node -> its text
const BETWEEN = /^[ \t]*-{3,}[ \t]*$/m, HEADER = /^\s*(?:(?:seconds|seed|take|cut|memory(?:_seconds)?|overlap|seen_seconds)\s*[:=]\s*[^\s,;]+\s*[,;]?\s*)+$/i, SECONDS = /^\s*seconds\s*[:=]\s*([\d.]+)\s*s?\s*[,;]?\s*$/i;

/** The text -> [{ seconds, text }]. seconds: "" if the scene has none of its own, or if they stand in a line with something else, which stays in the text. */
export const parts = value => String(value ?? "").replace(/\r\n?/g, "\n").split(new RegExp(BETWEEN.source, "gm")).filter(p => p.trim()).map(part => {
  const lines = part.trim().split("\n");
  let seconds = "";
  for (let i = 0; i < lines.length && (!lines[i].trim() || HEADER.test(lines[i])); i++) {
    const own = SECONDS.exec(lines[i]);
    if (own) { seconds = own[1]; lines.splice(i--, 1); }
  }
  return { seconds, text: lines.join("\n").trim() };
});
/** A box that is still empty gives nothing, so that it neither counts as a scene nor stops the Run. */
export const together = scenes => scenes.map(s => `${s.seconds && s.text.trim() ? `seconds: ${s.seconds}\n` : ""}${s.text}`).join("\n\n---\n\n");

const el = (tag, css, props = {}, ...inside) => {
  const e = Object.assign(document.createElement(tag), props);
  e.style.cssText = css;
  e.append(...inside);
  return e;
};
const FONT = "font:12px system-ui;", GREY = "color:var(--descrip-text,#999);", FIELD = "color:var(--input-text,#ddd);background:var(--comfy-input-bg,#222);border:0;border-radius:4px;";
const BUTTON = `${FONT}height:24px;padding:0 9px;border-radius:5px;cursor:pointer;border:1px solid var(--border-color,#555);${FIELD}`;
const COLOURS = { done: "#4caf50", running: "#0b8ce9", next: "var(--input-text,#ddd)", outdated: "#d9a13b" };
const words = ({ state, take }) => ({ done: take > 1 ? say`Finished, take ${take}` : say("Finished"), running: say("Running"), next: say("Next"), outdated: say("Will be made again") })[state] ?? "";

const lists = new Map();                                             // node -> its Film

class Film {
  constructor(node, widget) {
    Object.assign(this, { node, widget, states: [], rows: [], scenes: [] });
    this.list = el("div", "display:flex;flex-direction:column;gap:6px;flex:1 0 auto");
    this.add = el("button", BUTTON, { type: "button", textContent: say("+ Add scene"), onclick: () => { this.scenes.push({ seconds: this.scenes.at(-1)?.seconds ?? "", text: "" }); this.kept = false; this.draw(); this.rows.at(-1)?.area.focus(); } });
    this.plain = el("button", BUTTON + "margin-left:auto", { type: "button", title: say("All scenes in one box, with a line --- between two."), onclick: () => { node.properties.magi2_one_text = !node.properties.magi2_one_text; this.look(); record(); } });
    this.foot = el("div", "display:flex;gap:6px;padding-top:6px;flex:none", {}, this.add, this.plain);
    this.outer = el("div", "box-sizing:border-box;width:100%;height:100%;overflow:auto;display:flex;flex-direction:column;color:var(--input-text,#ddd)", {}, this.list, this.foot);
    for (const event of ["pointerdown", "mousedown", "dblclick"]) this.outer.addEventListener(event, e => e.stopPropagation());
    this.outer.addEventListener("wheel", e => { if (this.outer.scrollHeight > this.outer.clientHeight + 1 && !e.ctrlKey && !e.metaKey) e.stopPropagation(); }, { passive: true });
    const least = () => this.shown ? this.only ? Math.min(700, this.high ?? 34) : this.kept ? 130 : Math.min(300, 40 + 104 * Math.max(1, this.scenes.length)) : 40;      // a saved node keeps its height, what is below it stays free
    const box = this.box = node.addDOMWidget("magi2_scenes", "magi2_home_scenes", this.outer, { getMinHeight: least, getMaxHeight: () => this.shown ? 1e4 : 40, hideOnZoom: false, margin: 6, serialize: false });
    box.serialize = false;
    for (const name of ["getMinHeight", "getMaxHeight"]) {           // with a wire, only the place of the wire is left of the text's own box
      const own = widget.options?.[name];
      if (widget.options) widget.options[name] = () => this.only ? 20 : own?.call(widget.options) ?? (name === "getMinHeight" ? 50 : undefined);
    }
    const idea = node.comfyClass === "MAGI2HomeIdea" && node.widgets.find(w => w.name === "idea"), most = idea?.options?.getMaxHeight;
    if (idea?.options) idea.options.getMaxHeight = () => this.shown ? 110 : most?.call(idea.options);      // the room is for the scenes
  }

  value(name) { return this.node.widgets.find(w => w.name === name)?.value; }

  /** Where the text comes from if there is a wire: { text } or { node } */
  source() {
    let { node } = this, input = node.inputs?.find(i => i.name === this.widget.name);
    if (input?.link == null) return null;
    for (let i = 0; i < 20 && input?.link != null; i++) {
      const link = node.graph.getLink?.(input.link) ?? node.graph.links?.[input.link];
      node = link && node.graph.getNodeById(link.origin_id);
      if (node?.type !== "Reroute") break;
      input = node.inputs?.[0];
    }
    const text = node && TYPES[node.comfyClass] ? node.widgets.find(w => w.name === TYPES[node.comfyClass]) : node?.widgets?.find(w => typeof w.value === "string" && (w.type === "customtext" || w.options?.multiline));
    return { node, text: text ? String(text.value ?? "") : null };
  }

  /** A list only to read: the node ends after the last scene, until somebody makes it taller. Goes by what is drawn: in Nodes 2.0, node.size comes late. */
  fit() {
    const { node } = this;
    if (!this.shown || !this.only || node.flags?.collapsed || this.outer.offsetWidth < node.size[0] / 2) return;
    const room = this.list.offsetHeight + 14, tall = this.outer.offsetHeight;
    if (room === this.high) {
      if (this.tall !== undefined && tall !== this.tall) node.properties.magi2_by_hand = tall - room > 12;
      this.tall = tall;
      return;
    }
    this.high = room;
    this.tall = undefined;                                           // the next height is ours
    if (node.properties.magi2_by_hand) return;
    node.setSize([node.size[0], LiteGraph.vueNodesMode ? 58 : node.computeSize()[1]]);      // Nodes 2.0 grows from there by itself, see fold.js
    node.setDirtyCanvas?.(true, true);
  }

  /** Nodes 2.0 gives the box a height of its own and lets it run out below: then the scenes scroll in it. */
  inside() {
    const place = LiteGraph.vueNodesMode && !this.only ? this.outer.closest?.(".lg-node-widget") : null, most = place?.style.height ? place.style.height : "";
    if (this.outer.style.maxHeight !== most) this.outer.style.maxHeight = most;
  }

  /** Called again and again: draws only what is new. */
  look() {
    const { node, widget } = this, from = this.source(), film = node.comfyClass === "MAGI2HomeScenes" || Number(this.value("scenes")) > 1 || BETWEEN.test(String(widget.value ?? ""));
    const at = node.widgets.indexOf(this.box), button = node.widgets.findLastIndex(w => w.type === "button");
    if (at >= 0 && at < button) { node.widgets.splice(at, 1); node.widgets.splice(button, 0, this.box); }     // below the buttons, whichever was there first. It is not saved, so no value moves
    const text = from ? from.text : String(widget.value ?? ""), one = !from && !!node.properties.magi2_one_text;
    const shown = film && !one, only = !!from, key = JSON.stringify([text, shown, only, film, !!from && from.text === null]);
    if (key === this.key) return this.mark();
    this.key = key;
    Object.assign(this, { shown, only });
    this.scenes = shown ? parts(text) : [];
    if (shown && !only && !this.scenes.length && node.comfyClass === "MAGI2HomeScenes") this.scenes = [{ seconds: "", text: "" }];
    widget.hidden = shown && !only;                                  // with a wire, ComfyUI hides the box itself
    this.box.hidden = !film;
    this.list.style.flex = only ? "none" : "1 0 auto";
    this.plain.textContent = one ? say("One box for each scene") : say("As one text");
    this.foot.style.display = only ? "none" : "flex";
    this.add.style.display = shown ? "" : "none";
    this.empty = !shown || this.scenes.length ? "" : only && from.text === null ? say`The scenes come from ${from.node?.title ?? "?"}.` : node.comfyClass === "MAGI2HomeIdea" ? say("The scenes appear here. You can change them.") : say("The scenes appear here once they are written.");
    this.draw();
    const [width, height] = node.size, need = node.computeSize()[1];
    if (need > height && !node.flags?.collapsed) node.setSize([width, need]);
    node.setDirtyCanvas?.(true, true);
  }

  draw() {
    this.rows = this.scenes.map((scene, i) => {
      const state = el("span", FONT + "display:flex;align-items:center;gap:5px;white-space:nowrap"), title = el("b", FONT + "font-weight:600", { textContent: say`Scene ${i + 1}` });
      const head = el("div", "display:flex;align-items:center;gap:8px;min-height:20px", {}, title);
      if (this.only) {
        if (scene.seconds) head.append(el("span", FONT + GREY, { textContent: say`${scene.seconds} seconds` }));
        head.append(state);
        const text = el("div", FONT + GREY + "display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:3;overflow:hidden;line-height:16px", { textContent: scene.text, title: scene.text });
        return { state, box: el("div", FIELD + "padding:4px 8px 6px", {}, head, text) };
      }
      const area = el("textarea", FIELD + "box-sizing:border-box;display:block;width:100%;flex:1 0 76px;resize:none;padding:5px 7px;font:11px/14px monospace", { value: scene.text, spellcheck: false, placeholder: say("What happens in this scene?"), oninput: () => { scene.text = area.value; this.store(BETWEEN.test(area.value)); }, onblur: record });
      const seconds = el("input", FIELD + FONT + "width:48px;height:20px;box-sizing:border-box;text-align:right;padding:0 4px", { type: "number", min: .1, step: .5, value: scene.seconds, placeholder: this.node.comfyClass === "MAGI2HomeScenes" ? this.value("seconds") : "", title: say("How many seconds this scene lasts"), oninput: () => { scene.seconds = Number(seconds.value) > 0 ? String(Number(seconds.value)) : ""; this.store(); }, onblur: record });
      const cross = el("button", FONT + GREY + "border:0;background:none;cursor:pointer;margin-left:auto;padding:0 4px", { type: "button", textContent: "×", title: say`Remove scene ${i + 1}`, onclick: () => { this.scenes.splice(i, 1); this.store(true); record(); } });
      head.append(seconds, el("span", FONT + GREY + "margin-left:-4px", { textContent: "s" }), state, cross);
      return { state, area, box: el("div", "display:flex;flex-direction:column;flex:1 0 100px;max-height:260px", {}, head, area) };
    });
    this.list.replaceChildren(...this.empty ? [el("div", FONT + GREY + "padding:6px 2px", { textContent: this.empty })] : this.rows.map(r => r.box));
    this.mark();
  }

  /** What was typed goes into the stored text. again: the number of boxes changes. */
  store(again) {
    const { widget, node } = this, text = together(this.scenes);
    widget.value = text;
    widget.callback?.(text, app.canvas, node);
    if (again) this.key = null;
    else this.key = JSON.stringify([text, true, false, true, false]);        // our own change: the boxes stay, and the cursor in them
    if (again) this.look();
  }

  mark() {
    let at = 0;                                                      // an empty box is no scene for the server
    this.rows.forEach((row, i) => {
      const now = this.scenes[i].text.trim() && this.states[at++] || { state: "" }, text = words(now);
      if (row.state.dataset.now === text) return;
      row.state.dataset.now = text;
      row.state.replaceChildren(...text ? [el("span", `width:8px;height:8px;border-radius:50%;flex:none;background:${COLOURS[now.state]}`), el("span", now.state === "done" ? GREY : "", { textContent: text })] : []);
    });
  }

  /** How far each scene is. Asked when something changed, and now and then while ComfyUI works. */
  async ask(busy) {
    const { node } = this;
    if (node.comfyClass !== "MAGI2HomeScenes") return;
    const from = this.source(), text = from ? from.text : this.widget.value;
    if (!String(text ?? "").trim()) { this.states = []; this.asked = null; return this.mark(); }
    const values = { scenes: text, picture: node.inputs?.some(i => i.name === "first_frame" && i.link != null) };
    for (const name of ["name", "run", "scene", "width", "height", "fps", "seconds", "every_scene", "together"]) values[name] = this.value(name);
    const body = JSON.stringify(values), now = Date.now();
    if (body === this.asked && !this.stale && !(busy && now - this.when > 3000)) return;
    Object.assign(this, { asked: body, when: now, stale: false });
    try {
      const answer = await (await api.fetchApi("/magi2_home/scenes", { method: "POST", headers: { "Content-Type": "application/json" }, body })).json();
      if (body === this.asked) { this.states = answer.scenes ?? []; this.mark(); }
    } catch { /* ComfyUI is closed or restarts */ }
  }
}

let busy = false;
const stale = () => { for (const film of lists.values()) film.stale = true; };
api.addEventListener("status", ({ detail }) => { const now = (detail?.exec_info?.queue_remaining ?? 0) > 0; if (now !== busy) stale(); busy = now; });
api.addEventListener("executed", ({ detail }) => {
  stale();
  const again = detail?.output?.scene_again?.[0], graph = app.rootGraph ?? app.graph;
  if (again === undefined || detail.workflow_id && graph.id && detail.workflow_id !== graph.id) return;
  const saver = find(detail.display_node ?? detail.node, false), input = saver?.inputs?.find(i => i.name === "scene");
  const link = input?.link == null ? null : saver.graph.getLink?.(input.link) ?? saver.graph.links?.[input.link], scenes = link && saver.graph.getNodeById(link.origin_id);
  const run = scenes?.comfyClass === "MAGI2HomeScenes" && scenes.widgets.find(w => w.name === "run");
  if (!run || run.value !== "scene again" || Number(scenes.widgets.find(w => w.name === "scene").value) !== again) return;       // another scene was chosen meanwhile
  run.value = "next scene";
  run.callback?.(run.value, app.canvas, scenes);
  scenes.graph?.setDirtyCanvas?.(true, true);
});

app.registerExtension({
  name: "MAGI2Home.Scenes",
  setup() {
    setInterval(() => {
      if (document.hidden || app.configuringGraph) return;
      for (const [node, film] of lists) if (node.graph) { film.look(); film.inside(); film.fit(); film.ask(busy); }
    }, 400);
  },
  nodeCreated(node) {
    const widget = TYPES[node.comfyClass] && node.widgets?.find(w => w.name === TYPES[node.comfyClass]);
    if (!widget) return;
    const film = new Film(node, widget), { onAdded, onRemoved, onConfigure } = node;
    lists.set(node, film);
    node.onConfigure = function () { film.kept = true; return onConfigure?.apply(this, arguments); };
    node.onAdded = function () { lists.set(node, film); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { lists.delete(node); return onRemoved?.apply(this, arguments); };
  }
});

// The scenes of a film as boxes, one for each, in 'Scenes' and in 'Idea'. The text with a line --- between two scenes stays the stored value, so every saved workflow goes on working.
// 'Scenes' also shows how far each one is, and its still pictures to choose from. If its text comes from another node, it lists those scenes, only to read. After 'scene again' and 'still again', 'run' goes back to 'next scene'.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { find, here, record } from "./graph.js";
import { say } from "./words.js";
import { ask } from "./estimate.js";

const TYPES = { MAGI2HomeScenes: "scenes", MAGI2HomeIdea: "prompt" };       // node -> its text
const BETWEEN = /^[ \t]*-{3,}[ \t]*$/m, HEADER = /^\s*(?:(?:seconds|seed|take|cut|memory(?:_seconds)?|overlap|seen_seconds|still|ending)\s*[:=]\s*[^\s,;]+\s*[,;]?\s*)+$/i, STILL = /^\s*still\s*[:=]\s*(?:\S+|"?\S.*\.(?:png|jpe?g|webp|bmp)"?)\s*$/i, SECONDS = /^\s*seconds\s*[:=]\s*([\d.]+)\s*s?\s*[,;]?\s*$/i, CUT = /^\s*cut\s*[:=]\s*(?:yes|true|on|1)\s*[,;]?\s*$/i;

/** The text -> [{ seconds, text, cut }]. seconds: "" if the scene has none of its own, or if they stand in a line with something else, which stays in the text. cut: only if it begins with a new shot. */
export const parts = value => String(value ?? "").replace(/\r\n?/g, "\n").split(new RegExp(BETWEEN.source, "gm")).filter(p => p.trim()).map(part => {
  const lines = part.trim().split("\n");
  let seconds = "", cut = false;
  for (let i = 0; i < lines.length && (!lines[i].trim() || HEADER.test(lines[i]) || STILL.test(lines[i])); i++) {
    const own = SECONDS.exec(lines[i]);
    if (own) { seconds = own[1]; lines.splice(i--, 1); }
    else if (CUT.test(lines[i])) { cut = true; lines.splice(i--, 1); }
  }
  return { seconds, text: lines.join("\n").trim(), ...cut ? { cut } : {} };
});
/** A box that is still empty gives nothing, so that it neither counts as a scene nor stops the Run. */
export const together = scenes => scenes.map(s => `${s.seconds && s.text.trim() ? `seconds: ${s.seconds}\n` : ""}${s.cut && s.text.trim() ? "cut: yes\n" : ""}${s.text}`).join("\n\n---\n\n");

/** The text of a scene with 'still: VALUE' above it, instead of the one that it had. Without a value: none. */
export function withStill(text, value) {
  const lines = String(text).split("\n");
  for (let i = 0; i < lines.length && (!lines[i].trim() || HEADER.test(lines[i]) || STILL.test(lines[i])); i++) {
    if (STILL.test(lines[i])) lines.splice(i--, 1);
    else lines[i] = lines[i].replace(/(^|[\s,;])still\s*[:=]\s*[^\s,;]+\s*[,;]?\s*/i, "$1");
  }
  return [...value === undefined ? [] : [`still: ${value}`], ...lines].join("\n");
}

const el = (tag, css, props = {}, ...inside) => {
  const e = Object.assign(document.createElement(tag), props);
  e.style.cssText = css;
  e.append(...inside);
  return e;
};
const FONT = "font:12px system-ui;", GREY = "color:var(--descrip-text,#999);", FIELD = "color:var(--input-text,#ddd);background:var(--comfy-input-bg,#222);border:0;border-radius:4px;";
const BUTTON = `${FONT}height:24px;padding:0 9px;border-radius:5px;cursor:pointer;border:1px solid var(--border-color,#555);${FIELD}`;
const STRIP = "display:none;gap:6px;padding-top:6px;overflow-x:auto;flex:none;align-items:flex-start";
const COLOURS = { done: "#4caf50", running: "#0b8ce9", next: "var(--input-text,#ddd)", outdated: "#d9a13b" };
const NEW_SHOT = () => say("On: the scene begins with a hard cut, for example in another place. Off: it goes on where the one before ends.");
const words = ({ state, take }) => ({ done: take > 1 ? say`Finished, take ${take}` : say("Finished"), running: say("Running"), next: say("Next"), outdated: say("Will be made again") })[state] ?? "";

const lists = new Map();                                             // node -> its Film
const talks = new WeakMap();                                         // 'Talk' -> { scenes, width, height } of its last run

class Film {
  constructor(node, widget) {
    Object.assign(this, { node, widget, states: [], rows: [], scenes: [] });
    this.list = el("div", "display:flex;flex-direction:column;gap:6px;flex:1 0 auto");
    this.add = el("button", BUTTON, { type: "button", textContent: say("+ Add scene"), onclick: () => { this.scenes.push({ seconds: this.scenes.at(-1)?.seconds ?? "", text: "" }); this.kept = false; this.draw(); this.rows.at(-1)?.area.focus(); } });
    this.plain = el("button", BUTTON + "margin-left:auto", { type: "button", title: say("All scenes in one box, with a line --- between two."), onclick: () => { node.properties.magi2_one_text = !node.properties.magi2_one_text; this.look(); record(); } });
    this.time = el("div", FONT + GREY + "padding-bottom:6px;flex:none;display:none", { title: say("'together' says how many seconds of the film are made in one go.") });
    this.lost = el("div", FONT + "color:#e9a23b;padding-bottom:6px;flex:none;display:none", { title: say("Each scene gets only the people that it names: write the woman, not she.") });
    this.foot = el("div", "display:flex;gap:6px;padding-top:6px;flex:none", {}, this.add, this.plain);
    this.outer = el("div", "box-sizing:border-box;width:100%;height:100%;overflow:auto;display:flex;flex-direction:column;color:var(--input-text,#ddd)", {}, this.time, this.lost, this.list, this.foot);
    for (const event of ["pointerdown", "mousedown", "dblclick"]) this.outer.addEventListener(event, e => e.stopPropagation());
    this.outer.addEventListener("wheel", e => { if (this.outer.scrollHeight > this.outer.clientHeight + 1 && !e.ctrlKey && !e.metaKey) e.stopPropagation(); }, { passive: true });
    const least = () => this.shown ? this.only ? Math.min(700, this.high ?? 34) : this.kept ? 130 : Math.min(300, 40 + 104 * Math.max(1, this.scenes.length)) + (this.time.style.display === "none" ? 0 : 22) : 40;      // a saved node keeps its height, what is below it stays free
    const box = this.box = node.addDOMWidget("magi2_scenes", "magi2_home_scenes", this.outer, { getMinHeight: least, getMaxHeight: () => this.shown ? 1e4 : 40, hideOnZoom: false, margin: 6, serialize: false });
    box.serialize = false;
    box.label = "scenes";                                            // its name in the simple view
    for (const name of ["getMinHeight", "getMaxHeight"]) {           // with a wire, only the place of the wire is left of the text's own box
      const own = widget.options?.[name];
      if (widget.options) widget.options[name] = () => this.only ? 20 : own?.call(widget.options) ?? (name === "getMinHeight" ? 50 : undefined);
    }
    for (const name of node.comfyClass === "MAGI2HomeIdea" ? ["idea"] : ["every_scene", "people"]) {
      const options = node.widgets.find(w => w.name === name)?.options, most = options?.getMaxHeight;
      if (options) options.getMaxHeight = () => this.shown ? 110 : most?.call(options);                    // the room is for the scenes
    }
  }

  /** 'Talk' gives the size over a wire. What it gave last is in talks. */
  value(name) { return (this.node.inputs?.some(i => i.name === name && i.link != null) ? talks.get(this.source()?.node)?.[name] : undefined) ?? this.node.widgets.find(w => w.name === name)?.value; }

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
    if (node?.comfyClass === "MAGI2HomeTalk") return { node, text: talks.get(node)?.scenes ?? null };
    const text = node && TYPES[node.comfyClass] ? node.widgets.find(w => w.name === TYPES[node.comfyClass]) : node?.widgets?.find(w => typeof w.value === "string" && (w.type === "customtext" || w.options?.multiline));
    return { node, widget: text, text: text ? String(text.value ?? "") : null };
  }

  /** A list only to read: the node ends after the last scene, until somebody makes it taller. Goes by what is drawn: in Nodes 2.0, node.size comes late. */
  fit() {
    const { node } = this;
    if (!this.shown || !this.only || node.flags?.collapsed || this.outer.offsetWidth < node.size[0] / 2) return;
    const room = this.list.offsetHeight + this.time.offsetHeight + this.lost.offsetHeight + 14, tall = this.outer.offsetHeight;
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
    this.grow();
  }

  grow() {
    const { node } = this, [width, height] = node.size, need = node.computeSize()[1];
    if (need > height && !node.flags?.collapsed) node.setSize([width, need]);
    node.setDirtyCanvas?.(true, true);
  }

  draw() {
    this.rows = this.scenes.map((scene, i) => {
      const state = el("span", FONT + "display:flex;align-items:center;gap:5px;white-space:nowrap"), title = el("b", FONT + "font-weight:600;white-space:nowrap", { textContent: say`Scene ${i + 1}` }), who = el("span", FONT + GREY + "overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0", { title: say("Whose look this scene gets, from people") });
      const head = el("div", "display:flex;align-items:center;gap:8px;min-height:20px", {}, title);
      if (this.only) {
        if (scene.seconds) head.append(el("span", FONT + GREY, { textContent: say`${scene.seconds} seconds` }));
        if (scene.cut) head.append(el("span", FONT + GREY, { textContent: say("New shot"), title: NEW_SHOT() }));
        head.append(state, who);
        const text = el("div", FONT + GREY + "display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:3;overflow:hidden;line-height:16px", { textContent: scene.text, title: scene.text });
        const stills = el("div", STRIP);
        return { state, who, stills, box: el("div", FIELD + "padding:4px 8px 6px", {}, head, text, stills) };
      }
      const area = el("textarea", FIELD + "box-sizing:border-box;display:block;width:100%;flex:1 0 76px;resize:none;padding:5px 7px;font:11px/14px monospace", { value: scene.text, spellcheck: false, placeholder: say("What happens in this scene?"), oninput: () => { scene.text = area.value; this.store(BETWEEN.test(area.value)); }, onblur: record });
      const seconds = el("input", FIELD + FONT + "width:48px;height:20px;box-sizing:border-box;text-align:right;padding:0 4px", { type: "number", min: .1, step: .5, value: scene.seconds, title: say("How many seconds this scene lasts"), oninput: () => { scene.seconds = Number(seconds.value) > 0 ? String(Number(seconds.value)) : ""; this.store(); }, onblur: record });
      const cross = el("button", FONT + GREY + "border:0;background:none;cursor:pointer;margin-left:auto;padding:0 4px", { type: "button", textContent: "×", title: say`Remove scene ${i + 1}`, onclick: () => { this.scenes.splice(i, 1); this.store(true); record(); } });
      const shot = i || scene.cut ? el("label", FONT + GREY + "display:flex;align-items:center;gap:3px;cursor:pointer;white-space:nowrap", { title: NEW_SHOT() },
        el("input", "margin:0;cursor:pointer", { type: "checkbox", checked: !!scene.cut, onchange: e => { scene.cut = e.target.checked; this.store(); record(); } }), say("New shot")) : "";
      head.append(seconds, el("span", FONT + GREY + "margin-left:-4px", { textContent: "s" }), shot, state, who, cross);
      const stills = el("div", STRIP);
      return { state, who, area, seconds, stills, box: el("div", "display:flex;flex-direction:column;flex:1 0 auto;max-height:360px", {}, head, area, stills) };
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
    const usual = String(this.node.comfyClass === "MAGI2HomeScenes" ? this.value("seconds") : "");
    for (const { seconds } of this.rows) if (seconds && seconds.placeholder !== usual) seconds.placeholder = usual;
    let at = 0;                                                      // an empty box is no scene for the server
    this.rows.forEach((row, i) => {
      const now = this.scenes[i].text.trim() && this.states[at++] || { state: "" }, text = words(now);
      this.pictures(row, i, at, now);
      const some = [...new Set(now.who ?? [])].join(", ");
      if (row.who && row.who.textContent !== some) row.who.textContent = some;
      if (row.state.dataset.now === text) return;
      row.state.dataset.now = text;
      row.state.replaceChildren(...text ? [el("span", `width:8px;height:8px;border-radius:50%;flex:none;background:${COLOURS[now.state]}`), el("span", now.state === "done" ? GREY : "", { textContent: text })] : []);
    });
  }

  /** The stills of a scene side by side, the chosen one with a frame. number: that of the scene for the server. */
  pictures(row, i, number, { still }) {
    const key = JSON.stringify([still, number]);
    if (!row.stills || row.stills.dataset.now === key) return;
    row.stills.dataset.now = key;
    row.stills.style.display = still ? "flex" : "none";
    if (!still) return row.stills.replaceChildren();
    const last = still.all.findLast(s => s.number)?.number, edit = !this.only || this.source()?.widget;
    row.stills.replaceChildren(...still.all.map(s => {
      const url = api.apiURL(`/view?${new URLSearchParams({ filename: s.filename, subfolder: s.subfolder, type: s.type })}`), chosen = s.number === still.chosen;
      const picture = el("img", "display:block;height:64px;border-radius:3px;cursor:pointer;" + (chosen ? "outline:2px solid #0b8ce9" : "opacity:.6"), { src: chosen ? url : `${url}&preview=webp;60`, draggable: false,
        title: chosen ? say("This still begins the scene. Click: open it large.") : say("Use this still"), onclick: () => chosen || !edit ? window.open(url, "_blank", "noopener") : this.choose(i, s.number === last ? undefined : s.number || s.filename) });
      return el("div", FONT + GREY + "text-align:center;flex:none", {}, picture, el("span", chosen ? "color:var(--input-text,#ddd)" : "", { textContent: s.number ? say`still ${s.number}` : say("your picture") }));
    }), el("div", "display:flex;flex-direction:column;gap:4px;flex:none", {},
      ...still.state ? [el("span", FONT + GREY, { textContent: still.state === "running" ? say("Stills are being made") : say("No still yet") })] : [el("button", BUTTON, { type: "button", textContent: say("Make more stills"), title: say("Makes at least 4 more stills for this scene now, to choose from."), onclick: () => this.another(i, number) })],
      ...edit ? [el("button", BUTTON, { type: "button", textContent: say("Use my picture…"), title: say("The scene begins with a picture of your own."), onclick: () => this.mine(i) })] : []));
  }

  /** Writes 'still: ...' above a scene, here or in the node that its text comes from. */
  choose(i, value) {
    record();
    const from = this.source();
    if (from) {
      if (!from.widget) return;
      const some = parts(from.text);
      if (!some[i]) return;
      some[i].text = withStill(some[i].text, value);
      from.widget.value = together(some);
      from.widget.callback?.(from.widget.value, app.canvas, from.node);
    } else {
      this.scenes[i].text = withStill(this.scenes[i].text, value);
      this.store(true);
    }
    record();
  }

  /** More stills for this scene, in a Run of its own. Then the node goes on as before. */
  async another(i, number) {
    const { node } = this, run = node.widgets.find(w => w.name === "run"), scene = node.widgets.find(w => w.name === "scene"), before = [run.value, scene.value];
    const own = this.source(), text = own ? parts(own.text)[i]?.text : this.scenes[i].text;
    if (text !== undefined && withStill(text) !== text) this.choose(i);                       // it shows the new one, not the one chosen before
    [run.value, scene.value] = ["still again", number];
    try { await app.queuePrompt(0, 1); } finally { [run.value, scene.value] = before; node.setDirtyCanvas?.(true, true); }
  }

  mine(i) {
    const file = el("input", "", { type: "file", accept: "image/png,image/jpeg,image/webp,image/bmp" });
    file.onchange = async () => {
      if (!file.files[0]) return;
      const form = new FormData();
      form.append("image", file.files[0], file.files[0].name.replace(/[^\w.-]+/g, "_"));
      const answer = await api.fetchApi("/upload/image", { method: "POST", body: form });
      if (!answer.ok) return app.extensionManager?.toast?.add({ severity: "error", summary: say("The picture could not be read."), life: 6000 });
      const { name, subfolder } = await answer.json();
      this.choose(i, subfolder ? `${subfolder}/${name}` : name);
    };
    file.click();
  }

  /** People that no scene names, so that nobody gets their look: a slip of the pen, or 'she' instead of 'the woman'. */
  names(lost) {
    this.lost.style.display = lost.length ? "block" : "none";
    this.lost.textContent = lost.length ? say`No scene names: ${lost.join(", ")}` : "";
  }

  /** What the next Run makes. For stills, also how long it takes: for a clip, the sampler shows it. */
  async count() {
    const n = this.states.reduce((all, s) => all + (s.make_still ?? 0), 0), key = JSON.stringify([n, n ? "" : this.next(), this.value("width"), this.value("height")]), line = this.time;
    if (key === this.counted) return;
    this.counted = key;
    const what = n > 1 ? say`Next Run: ${n} stills` : n ? say("Next Run: 1 still") : this.next();
    line.style.display = what ? "block" : "none";
    line.textContent = what;
    this.grow();
    if (!n) return;
    const time = await ask(this.node, { seconds: 0, clips: n, width: this.value("width"), height: this.value("height") }).catch(() => null);
    if (key === this.counted && time) line.textContent = say`${what}, ${time}`;
  }
  next() {
    if (this.node.comfyClass !== "MAGI2HomeScenes") return "";
    const all = this.states, a = all.findIndex(s => s.state === "next") + 1, b = all.findLastIndex(s => s.state === "next") + 1, left = all.filter(s => s.state !== "done").length;
    if (!all.length) return this.only || this.scenes.some(s => s.text.trim()) ? "" : say("Each Run makes one scene. Write the first one, then press Run.");
    if (!a) return left ? "" : say("All scenes are finished.");
    if (this.value("run") === "all scenes" && left > 1) return say`Next Run: the ${left} missing scenes`;
    if (b === a) return say`Next Run: scene ${a}`;
    const own = this.scenes.filter(s => s.text.trim()).slice(a - 1, b), long = own.reduce((sum, s) => sum + Number(s.seconds || this.value("seconds")), 0), end = all.length;
    const what = say`Next Run: scenes ${a} to ${b} as one clip of ${Math.round(long * 10) / 10} s`;
    return b === end || all[b].state === "done" ? what : say`${what}. ${b + 1 === end ? say`Later: scene ${end}` : say`Later: scenes ${b + 1} to ${end}`}`;
  }

  /** How far each scene is. Asked when something changed, and now and then while ComfyUI works. */
  async ask(busy) {
    const { node } = this;
    if (node.comfyClass !== "MAGI2HomeScenes") return;
    const from = this.source(), text = from ? from.text : this.widget.value;
    if (!String(text ?? "").trim()) { this.states = []; this.asked = null; this.count(); this.names([]); return this.mark(); }
    const values = { scenes: text, picture: node.inputs?.some(i => i.name === "first_frame" && i.link != null), sound: node.inputs?.some(i => i.name === "guide_audio" && i.link != null) };
    for (const name of ["name", "run", "scene", "width", "height", "fps", "seconds", "every_scene", "people", "together", "stills_first", "stills_each"]) values[name] = this.value(name);
    const body = JSON.stringify(values), now = Date.now();
    if (body === this.asked && !this.stale && !(busy && now - this.when > 3000)) return;
    Object.assign(this, { asked: body, when: now, stale: false });
    try {
      const answer = await (await api.fetchApi("/magi2_home/scenes", { method: "POST", headers: { "Content-Type": "application/json" }, body })).json();
      if (body === this.asked) { this.states = answer.scenes ?? []; this.mark(); this.count(); this.names(answer.unnamed ?? []); }
    } catch { /* ComfyUI is closed or restarts */ }
  }
}

let busy = false;
const stale = () => { for (const film of lists.values()) film.stale = true; };
api.addEventListener("status", ({ detail }) => { const now = (detail?.exec_info?.queue_remaining ?? 0) > 0; if (now !== busy) stale(); busy = now; });
api.addEventListener("executed", ({ detail }) => {
  stale();
  const talk = detail?.output?.magi2_talk?.[0], talker = talk && find(detail.display_node ?? detail.node, false);
  if (talker) talks.set(talker, talk);
  const again = detail?.output?.scene_again?.[0], graph = app.rootGraph ?? app.graph;
  if (again === undefined || detail.workflow_id && graph.id && detail.workflow_id !== graph.id) return;
  const saver = find(detail.display_node ?? detail.node, false), input = saver?.inputs?.find(i => i.name === "scene");
  const link = input?.link == null ? null : saver.graph.getLink?.(input.link) ?? saver.graph.links?.[input.link], scenes = link && saver.graph.getNodeById(link.origin_id);
  const run = scenes?.comfyClass === "MAGI2HomeScenes" && scenes.widgets.find(w => w.name === "run");
  if (!run || !["scene again", "still again"].includes(run.value) || Number(scenes.widgets.find(w => w.name === "scene").value) !== again) return;       // another scene was chosen meanwhile
  run.value = "next scene";
  run.callback?.(run.value, app.canvas, scenes);
  scenes.graph?.setDirtyCanvas?.(true, true);
});

app.registerExtension({
  name: "MAGI2Home.Scenes",
  setup() {
    setInterval(() => {
      if (document.hidden || app.configuringGraph) return;
      for (const [, film] of here(lists)) { film.look(); film.inside(); film.fit(); film.ask(busy); }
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

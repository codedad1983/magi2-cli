// The timeline of 'MAGI-2 Home Prompt': the seconds of the clip with a row each for action, speech and camera. Its blocks are the text in 'timeline', which stays what counts: prompt_node.py writes the prompt from it.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { remember, write as put } from "./clip_source.js";
import { above, all, root } from "./graph.js";
import { read as fields } from "./prompt.js";
import { add, addCut, clone, crowded, drag, dragCut, empty, latest, read, ROWS, STEP, tidy, write } from "./timeline_text.js";
import { say } from "./words.js";

const STYLE = `
.m2t { --ink: var(--input-text, #ddd); --soft: color-mix(in srgb, var(--ink) 72%, transparent); --line: color-mix(in srgb, var(--ink) 18%, transparent); --main: var(--primary-background, #0b8ce9);
  box-sizing: border-box; padding: 2px 6px 4px; color: var(--ink); font: 12px/1.4 Inter, Arial, sans-serif; font-variant-numeric: tabular-nums; cursor: default; }
.m2t * { box-sizing: border-box; }
.m2t [hidden] { display: none !important; }
.m2t button { font: inherit; color: var(--ink); cursor: pointer; }
.m2t button:focus-visible, .m2t textarea:focus-visible, .m2t input:focus-visible { outline: 2px solid var(--main); outline-offset: 1px; }
.m2t .top, .m2t .line { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; min-height: 24px; }
.m2t .top > button, .m2t .line > button { background: none; border: 0; padding: 3px 4px; border-radius: 4px; }
.m2t .top > button:hover, .m2t .line > button:hover { background: var(--line); }
.m2t .top > .open { font-weight: 600; padding-left: 0; }
.m2t .top > .open[aria-expanded=true] { margin-right: auto; }
.m2t .line > .main { background: var(--main); color: #fff; padding: 3px 9px; }
.m2t .soft { color: var(--soft); }
.m2t .top input { width: 52px; font: inherit; color: var(--ink); background: var(--comfy-input-bg, #222); border: 1px solid var(--line); border-radius: 4px; padding: 1px 4px; }
.m2t .grid { display: grid; grid-template-columns: max-content 1fr; gap: 3px 6px; margin: 3px 0; }
.m2t .grid > button { border: 1px solid var(--line); background: var(--comfy-input-bg, #222); border-radius: 4px; padding: 0 7px; text-align: left; white-space: nowrap; min-height: 28px; }
.m2t .grid > button:hover { border-color: var(--ink); }
.m2t .area { position: relative; grid-column: 2; grid-row: 1 / span 4; display: grid; grid-template-rows: subgrid; gap: 3px; touch-action: none; min-width: 0; }
.m2t .track { position: relative; background: var(--line); border-radius: 4px; min-height: 28px; }
.m2t .ruler { position: relative; min-height: 28px; border-bottom: 1px solid var(--line); overflow: hidden; }
.m2t .ruler span { position: absolute; bottom: 1px; padding-left: 2px; border-left: 1px solid var(--soft); height: 12px; font-size: 10px; line-height: 10px; color: var(--soft); pointer-events: none; }
.m2t .past { position: absolute; top: 0; bottom: 0; right: 0; background: repeating-linear-gradient(135deg, transparent 0 5px, var(--line) 5px 7px); pointer-events: none; }
.m2t .block { position: absolute; top: 2px; bottom: 2px; min-width: 8px; padding: 0 8px; border: 0; border-radius: 4px; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; text-align: left; cursor: grab; touch-action: none; background: color-mix(in srgb, var(--tint) 45%, var(--comfy-input-bg, #222)); box-shadow: inset 3px 0 var(--tint), inset -3px 0 var(--tint); }
.m2t .block:active { cursor: grabbing; }
.m2t .block.on { box-shadow: inset 3px 0 var(--tint), inset -3px 0 var(--tint), 0 0 0 2px var(--ink); z-index: 1; }
.m2t .block.none { font-style: italic; color: var(--soft); }
.m2t .block.much { background: repeating-linear-gradient(135deg, color-mix(in srgb, var(--tint) 45%, var(--comfy-input-bg, #222)) 0 6px, color-mix(in srgb, var(--tint) 70%, var(--comfy-input-bg, #222)) 6px 9px); }
.m2t .action { --tint: #4a90d9; } .m2t .speech { --tint: #d98a3d; } .m2t .camera { --tint: #6fa05a; }
.m2t .cut { position: absolute; top: 0; bottom: 0; width: 14px; margin-left: -7px; padding: 0; border: 0; background: linear-gradient(90deg, transparent 6px, var(--ink) 6px 8px, transparent 8px); cursor: ew-resize; touch-action: none; z-index: 2; pointer-events: none; }
.m2t .cut::before { content: ""; position: absolute; top: 0; left: 2px; width: 10px; height: 10px; border-radius: 50%; background: var(--ink); pointer-events: auto; }
.m2t .cut::after { content: ""; position: absolute; top: 0; left: 0; width: 14px; height: 28px; pointer-events: auto; }
.m2t .cut.on { filter: drop-shadow(0 0 2px var(--main)) drop-shadow(0 0 2px var(--main)); }
.m2t textarea { display: block; width: 100%; margin: 5px 0 3px; height: 52px; resize: none; font: inherit; color: var(--ink); background: var(--comfy-input-bg, #222); border: 1px solid var(--line); border-radius: 4px; padding: 4px 6px; }
.m2t pre { margin: 4px 0 0; padding: 6px; max-height: 190px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; font: 11px/1.4 ui-monospace, monospace; background: var(--comfy-input-bg, #222); border: 1px solid var(--line); border-radius: 4px; user-select: text; cursor: text; }
`;
const NODE = "MAGI2HomePrompt", FIELD = "timeline", MARK = "magi2_timeline_layout";
const MAKES = ["MAGI2HomeEmptyLatent", "MAGI2HomeSampler", "MAGI2HomeContinue", "MAGI2HomeBridge"];      // whose seconds are those of the new clip
const USUAL = 5;                                                     // seconds, as long as nobody says how long the clip is
const HINTS = { action: "She opens the door and looks outside.", speech: "The woman (whispering): They are hard to spot.", camera: "slowly closer" };
const SHUT = 38, FIELD_HIGH = 60;                                     // the height of the closed timeline, and of the text field
const s = x => String(Number(x.toFixed(2)));

function el(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in e ? e[k] = v : e.setAttribute(k, v);
  e.append(...children);
  return e;
}

const widget = (node, name) => node.widgets?.find(w => w.name === name);
const wired = (node, name) => !!node.inputs?.some(i => (i.widget?.name === name || i.name === name) && i.link != null);

/** The seconds that a node of ours is set to. null: it has none, or they come over a wire. */
function secondsOf(node) {
  const value = name => widget(node, name) && !wired(node, name) ? Number(widget(node, name).value) : NaN;
  const own = value("frames") > 0 ? value("frames") / value("fps") : wired(node, "frames") ? NaN : value("seconds");
  return own > 0 ? tidy(own) : null;
}

/** The length of the clip that this prompt is for: of 'Empty Latent' at the same sampler, or of the sampler itself. */
export function clipSeconds(node) {
  const next = n => (n.outputs ?? []).flatMap(o => o.links ?? []).map(id => n.graph.getLink?.(id) ?? n.graph.links?.[id]).map(l => l && n.graph.getNodeById(l.target_id)).filter(Boolean);
  const seen = new Set([node]);
  for (const at of seen) {
    if (at !== node) for (const from of above(at)) if (MAKES.includes(from.comfyClass)) return secondsOf(from);
    for (const to of next(at)) seen.add(to);
  }
  const some = all(root()).filter(n => n.comfyClass === "MAGI2HomeEmptyLatent");      // the way there goes through a block, or isn't connected yet
  return some.length === 1 ? secondsOf(some[0]) : null;
}

export class Strip {
  constructor(node) {
    this.node = node;
    this.t = read("");
    this.text = "";
    this.grown = 0;                                                   // the height that the open timeline adds to the node. The workflow is saved without it
    this.saved = null;
    this.on = null;                                                   // the block that is chosen, or the number of a cut
    this.elements = new Map();
    const button = (text, title, onclick, more = {}) => el("button", { type: "button", textContent: text, title, onclick, ...more });
    this.head = button("", say("Experimental. What happens, what is said and what the camera does, second by second."), () => this.toggle(!this.open), { className: "open" });
    this.length = el("input", { type: "number", min: "0.5", step: "0.5", title: say("Seconds of the clip"), onchange: () => this.edit(() => { const to = Number(this.length.value); if (to > 0) this.t.seconds = tidy(to); }) });
    this.length.setAttribute("aria-label", say("Seconds of the clip"));
    this.known = el("span", { className: "soft" });
    this.asText = button(say("As text"), say("Shows the text field 'timeline' instead of the blocks: to copy it, or to connect a wire."), () => { this.node.properties.magi2_timeline_text = !this.node.properties.magi2_timeline_text; this.show(); });
    this.seePrompt = button(say("Show prompt"), say("The finished prompt, as MAGI-2 gets it."), () => { this.reading = !this.reading; this.asked = null; this.show(); this.ask(); });
    this.ruler = el("div", { className: "ruler" });
    this.tracks = Object.fromEntries(ROWS.map(row => [row, el("div", { className: `track ${row}` })]));
    this.area = el("div", { className: "area" }, this.ruler, ...ROWS.map(row => this.tracks[row]));
    const names = { action: say("+ Action"), speech: say("+ Speech"), camera: say("+ Camera") };
    this.adds = ROWS.map(row => button(names[row], say("Adds a block. Drag it to move it, drag its ends to stretch it."), () => this.add(row)));
    this.grid = el("div", { className: "grid" }, button(say("+ Cut"), say("Adds a cut: another shot begins there."), () => this.cut()), ...this.adds, this.area);
    this.words = el("textarea", { oninput: () => this.type(), onchange: () => remember(app), onkeydown: e => { if (e.key === "Escape") { e.preventDefault(); this.elements.get(this.on)?.focus(); } } });
    this.hint = el("span", { className: "soft" });
    this.stretch = button("", say("Makes the block long enough for its words."), () => this.edit(() => { [this.on.start, this.on.end] = crowded(this.t, this.on).room; }), { className: "main" });
    this.remove = button(say("Remove"), say("Delete key"), () => this.drop());
    this.line = el("div", { className: "line" }, this.hint, this.stretch, this.remove);
    this.result = el("pre", { tabIndex: 0 });
    this.body = el("div", {}, this.grid, this.words, this.line);
    this.box = el("div", { className: "m2t" }, el("style", { textContent: STYLE }), el("div", { className: "top" }, this.head, this.length, this.known, this.asText, this.seePrompt), this.body, this.result);
    this.outer = el("div", {}, this.box);
    for (const event of ["pointerdown", "mousedown", "dblclick", "contextmenu"]) this.box.addEventListener(event, e => e.stopPropagation());
    this.area.addEventListener("pointerdown", e => this.grab(e));
    this.area.addEventListener("dblclick", e => this.twice(e));
    this.area.addEventListener("keydown", e => this.key(e));
    if (globalThis.ResizeObserver) new ResizeObserver(() => this.fit()).observe(this.box);
  }

  get field() { return widget(this.node, FIELD); }
  get open() { return this.node.properties?.magi2_timeline_open ?? !!this.field?.value?.trim(); }
  get scale() { return Math.max(this.t.seconds, latest(this.t), .5); }

  toggle(open) { this.node.properties.magi2_timeline_open = open; this.show(); this.look(); }

  /** Again and again: another workflow, Undo, another length in 'Empty Latent' */
  look() {
    const { field } = this;
    if (!field) return;
    if (field.value !== this.text) {
      this.text = field.value;
      this.t = read(this.text);
      this.on = null;
      this.elements.clear();
      this.show();
    }
    if (!this.open || this.held) return;
    const wire = wired(this.node, FIELD), clip = clipSeconds(this.node), state = JSON.stringify([clip, wire, !!widget(this.node, "from_assistant")?.value?.trim()]);
    if (state !== this.state) {
      this.state = state;
      this.clip = clip;
      this.show();
    }
    const seconds = clip ?? (this.t.seconds || latest(this.t) || USUAL);
    if (seconds !== this.t.seconds) {
      this.t.seconds = seconds;
      if (!empty(this.t) && !wire) this.save();                       // an empty timeline writes nothing into the workflow
      this.draw();
    }
    this.ask();
  }

  /** What is open, and what is not. The text field itself is there as text, and always while a wire is connected to it. */
  show() {
    const { open, field } = this, wire = wired(this.node, FIELD), text = open && (wire || !!this.node.properties?.magi2_timeline_text), hide = !text;
    if (field && field.hidden !== hide) {
      field.hidden = hide;
      if (field.options) field.options.hidden = hide;
      if (field.visibility) field.visibility.surfaces.canvas = hide ? "never" : "shown";
    }
    this.head.textContent = `${open ? "▾" : "▸"} ${say("Timeline")}`;
    this.head.setAttribute("aria-expanded", String(open));
    this.asText.textContent = text ? say("As blocks") : say("As text");
    this.asText.hidden = !open || wire;
    this.seePrompt.hidden = !open;
    this.seePrompt.textContent = this.reading ? say("Hide prompt") : say("Show prompt");
    this.length.hidden = !open || wire || this.clip != null;
    this.known.hidden = open && !wire && this.clip == null;
    this.known.textContent = !open ? say("What happens at which second") : wire ? say("comes over the wire") : this.clip != null ? say`${s(this.clip)} s` : "";
    this.known.title = wire || !open ? "" : say("The length is set in 'Empty Latent' or in the sampler.");
    this.body.hidden = !open || text;
    this.result.hidden = !open || !this.reading;
    this.draw();
    this.fit();
  }

  draw() {
    if (!this.open) return;
    const { t, scale } = this, percent = x => `${100 * x / scale}%`;
    if (document.activeElement !== this.length) this.length.value = s(t.seconds || USUAL);
    const step = [1, 2, 5, 10, 15, 30, 60, 120, 300].find(x => scale / x <= 8) ?? 600, marks = `${scale} ${t.seconds}`;
    if (marks !== this.marks) {
      this.marks = marks;
      this.ruler.replaceChildren(...Array.from({ length: Math.ceil(scale / step - .01) }, (_, i) => { const e = el("span", { textContent: String(i * step) }); e.style.left = percent(i * step); return e; }));
      this.past?.remove();
      this.past = null;
      if (t.seconds && scale > t.seconds) {
        this.past = el("div", { className: "past" });
        this.past.style.left = percent(t.seconds);
        this.area.append(this.past);
      }
    }
    const keep = new Set([...t.blocks, ...t.cuts.map((_, i) => i)]);
    for (const [key, e] of this.elements) if (!keep.has(key)) { e.remove(); this.elements.delete(key); }
    for (const key of keep) {
      const cut = typeof key === "number";
      let e = this.elements.get(key);
      if (!e) {
        this.elements.set(key, e = el("button", { type: "button" }));
        e.addEventListener("focus", () => { if (!this.held) this.choose(key); });
        (cut ? this.area : this.tracks[key.row]).append(e);
      }
      const on = key === this.on ? " on" : "";
      if (cut) {
        e.className = `cut${on}`;
        e.style.left = percent(t.cuts[key]);
        e.title = say`Cut at ${s(t.cuts[key])} s`;
      } else {
        const much = !!crowded(t, key), first = key.text.split("\n")[0];
        e.className = `block${on}${key.text ? "" : " none"}${much ? " much" : ""}`;
        e.style.left = percent(key.start);
        e.style.width = percent(key.end - key.start);
        e.textContent = first || say("words?");
        e.title = `${say`${s(key.start)} to ${s(key.end)} s`}\n${key.text}`;
      }
      e.setAttribute("aria-label", e.title.replace("\n", ": "));
      e.setAttribute("aria-pressed", String(!!on));
    }
    this.about();
  }

  /** The words and the line below: of what is chosen */
  about() {
    const { on, t } = this, block = on && typeof on === "object" ? on : null, much = block && crowded(t, block);
    this.words.hidden = !block;
    if (block) {
      if (this.words.value !== block.text) this.words.value = block.text;
      this.words.placeholder = `${say("For example:")} ${HINTS[block.row]}`;
      this.words.setAttribute("aria-label", say("Words of the block"));
    }
    this.remove.hidden = on === null;
    this.stretch.hidden = !much?.room;
    if (much?.room) this.stretch.textContent = say`Stretch to ${s(much.needs)} s`;
    const answer = widget(this.node, "from_assistant")?.value?.trim();
    this.hint.textContent = answer ? say("'from_assistant' is filled in and used instead.")
      : much ? say`${much.words} words. About ${much.fits} fit into ${s(block.end - block.start)} s.`
      : block && block.start >= t.seconds ? say("After the end of the clip: not used.")
      : block ? say`${s(block.start)} to ${s(block.end)} s`
      : on !== null ? say`Cut at ${s(t.cuts[on])} s`
      : empty(t) ? say("Press + to add a block, then write what happens.") : say("Drag blocks and their ends. Double-click one to write.");
  }

  choose(key) { if (key !== this.on) { this.on = key; this.draw(); } }

  save() {
    const text = write(this.t), was = this.text;
    if (text === was) return false;
    this.text = text;
    put(this.node, this.field, text, app.canvas);
    this.layout(!was.trim() && !!text, !text);
    this.node.setDirtyCanvas?.(true, true);
    return true;
  }

  /** A timeline begins under the headings that MAGI-2 was trained with. Whoever wants running text sets 'layout' back. Without a timeline, it is as before. */
  layout(begins, ends) {
    const { node } = this, menu = widget(node, "layout");
    if (!menu || wired(node, "layout")) return;
    if (begins && menu.value === "sentences") {
      put(node, menu, "headings", app.canvas);
      node.properties[MARK] = true;
    } else if (ends && node.properties?.[MARK]) {
      delete node.properties[MARK];
      if (menu.value === "headings") put(node, menu, "sentences", app.canvas);
    }
  }

  /** A change that is one step for Undo */
  edit(work) {
    remember(app);
    const result = work();
    this.save();
    this.draw();
    remember(app);
    this.ask();
    return result;
  }

  add(row, at) {
    const block = this.edit(() => add(this.t, row, at));
    if (!block) return;
    this.choose(block);
    this.words.focus({ preventScroll: true });
  }

  cut() {
    const at = this.edit(() => addCut(this.t));
    if (at === null) return;
    this.on = null;
    this.choose(this.t.cuts.indexOf(at));
    this.elements.get(this.on)?.focus({ preventScroll: true });
  }

  drop() {
    const { on } = this;
    if (on === null) return;
    this.on = null;
    this.edit(() => typeof on === "number" ? this.t.cuts.splice(on, 1) : this.t.blocks.splice(this.t.blocks.indexOf(on), 1));
    this.adds[0].focus({ preventScroll: true });
  }

  type() {
    if (!this.on || typeof this.on !== "object") return;
    this.on.text = this.words.value;
    this.save();
    this.draw();
  }

  second(e) {
    const { left, width } = this.area.getBoundingClientRect();
    return (e.clientX - left) / width * this.scale;
  }

  grab(e) {
    if (e.button || this.held) return;
    const key = [...this.elements].find(([, one]) => one === e.target)?.[0];
    if (key === undefined) return this.choose(null);
    e.preventDefault();
    const { left, right } = e.target.getBoundingClientRect(), touch = e.pointerType === "touch" ? 14 : 8, end = Math.min(touch, (right - left) / 4), cut = typeof key === "number";
    const what = cut ? "cut" : e.clientX - left < end ? "start" : right - e.clientX < end ? "end" : "move";
    const scale = this.scale, width = this.area.getBoundingClientRect().width, before = clone(this.t), at = cut ? this.t.cuts[key] : what === "end" ? key.end : key.start, x = e.clientX, was = this.on;
    this.held = true;
    e.target.focus({ preventScroll: true });
    this.choose(key);
    let far = false;
    try { this.area.setPointerCapture(e.pointerId); } catch { /* the pointer is gone already */ }
    const move = now => {
      if (now.pointerId !== e.pointerId || !(far ||= Math.abs(now.clientX - x) > 3)) return;
      const second = at + (now.clientX - x) / width * scale, near = 6 / width * scale;
      cut ? dragCut(this.t, key, second, near) : drag(this.t, key, what, second, near);
      this.draw();
    };
    const done = now => {
      if (now.pointerId !== e.pointerId) return;
      for (const [name, f] of hears) this.area.removeEventListener(name, f);
      this.held = false;
      if (now.type === "pointercancel" && far) {
        if (cut) this.t.cuts[key] = before.cuts[key];
        else Object.assign(key, before.blocks[this.t.blocks.indexOf(key)]);
      } else if (far) this.edit(() => {});
      else if (e.pointerType === "touch" && was === key && !cut) this.words.focus({ preventScroll: true });      // a second tap writes
      this.draw();
    };
    const hears = [["pointermove", move], ["pointerup", done], ["pointercancel", done]];
    for (const [name, f] of hears) this.area.addEventListener(name, f);
  }

  /** On a block: write its words. On a free place of a row: a block there. */
  twice(e) {
    e.preventDefault();
    const { left, right, top, bottom } = this.area.getBoundingClientRect();
    if (e.clientX < left || e.clientX > right || e.clientY < top || e.clientY > bottom) return;
    const second = this.second(e), row = ROWS.find(r => { const box = this.tracks[r].getBoundingClientRect(); return e.clientY >= box.top && e.clientY <= box.bottom; });
    if (!row) return;
    const block = this.t.blocks.find(b => b.row === row && second >= b.start && second <= b.end);
    if (!block) return second < this.t.seconds ? this.add(row, second) : undefined;
    this.choose(block);
    this.words.focus({ preventScroll: true });
  }

  key(e) {
    const { on } = this, cut = typeof on === "number", step = e.shiftKey ? 1 : STEP;
    if (on === null || e.ctrlKey || e.metaKey || e.altKey) return;
    const acts = {
      ArrowLeft: () => cut ? dragCut(this.t, on, this.t.cuts[on] - step) : drag(this.t, on, "move", on.start - step),
      ArrowRight: () => cut ? dragCut(this.t, on, this.t.cuts[on] + step) : drag(this.t, on, "move", on.start + step),
      ArrowUp: () => cut || drag(this.t, on, "end", on.end + step),
      ArrowDown: () => cut || drag(this.t, on, "end", on.end - step),
    };
    if (acts[e.key]) this.edit(acts[e.key]);
    else if (e.key === "Delete" || e.key === "Backspace") this.drop();
    else if ((e.key === "Enter" || e.key === "F2") && !cut) this.words.focus({ preventScroll: true });
    else return;
    e.preventDefault();
    e.stopPropagation();                                              // Delete would remove the node
  }

  /** The finished prompt, from the server: the same words as in a run */
  async ask() {
    if (!this.reading || !this.open || this.asking) return;
    const given = { ...fields(this.node), timeline: this.field?.value ?? "", layout: widget(this.node, "layout")?.value }, body = JSON.stringify(given);
    if (body === this.asked) return;
    this.asking = true;
    this.asked = body;
    const wires = Object.keys(given).filter(name => wired(this.node, name));
    try {
      const answer = await api.fetchApi("/magi2_home/prompt", { method: "POST", headers: { "Content-Type": "application/json" }, body, signal: AbortSignal.timeout(10000) });
      if (!answer.ok) throw new Error(String(answer.status));
      const { prompt } = await answer.json();
      this.result.textContent = `${wires.length ? `[${say`Comes over a wire and is not shown here: ${wires.join(", ")}`}]\n\n` : ""}${prompt || say("Nothing is written yet.")}`;
    } catch {
      this.result.textContent = say("ComfyUI does not answer. If you have just updated, restart it.");
    } finally {
      this.asking = false;
    }
    this.fit();
  }

  high() { return (this.box.offsetWidth < this.node.size[0] / 2 ? 28 : this.box.offsetHeight || 28) + 8; }      // before ComfyUI gave it a width, its lines break too often

  /** The node grows and shrinks with the timeline, and the text boxes above keep their room. */
  fit() {
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => {
      const { node } = this;
      if (!node.graph || node.flags?.collapsed || !node.computeSize) return;
      const own = this.saved ?? node.size[1] - this.grown, more = Math.max(0, this.high() - SHUT) + (this.field?.hidden ? 0 : FIELD_HIGH), height = Math.max(node.computeSize()[1], own + more);
      this.saved = null;
      this.grown = height - own;
      if (Math.abs(height - node.size[1]) > .5) node.setSize([node.size[0], height]);
      node.setDirtyCanvas?.(true, true);
    });
  }
}

const strips = new Map();

app.registerExtension({
  name: "MAGI2Home.Timeline",
  nodeCreated(node) {
    if (node.comfyClass !== NODE || !node.addDOMWidget || !widget(node, FIELD)) return;
    node.properties ??= {};
    const strip = new Strip(node), high = () => strip.high();
    const own = node.addDOMWidget("magi2_timeline", "magi2_home_timeline", strip.outer, { getMinHeight: high, getMaxHeight: high, hideOnZoom: false, margin: 4, serialize: false });
    own.serialize = false;                                            // takes no place among the saved values
    strip.show();
    strips.set(node, strip);
    const { onAdded, onRemoved, onConfigure, onSerialize, onConnectionsChange } = node;
    node.onAdded = function () { strips.set(node, strip); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { strips.delete(node); return onRemoved?.apply(this, arguments); };
    node.onConfigure = function (from) { const result = onConfigure?.apply(this, arguments); strip.saved = from?.size?.[1] ?? null; strip.show(); strip.look(); return result; };
    node.onSerialize = function (to) { const result = onSerialize?.apply(this, arguments); if (strip.grown > 0 && to?.size) to.size = [to.size[0], to.size[1] - strip.grown]; return result; };
    node.onConnectionsChange = function () { const result = onConnectionsChange?.apply(this, arguments); strip.state = null; return result; };
  },
  setup() {
    setInterval(() => {
      if (document.hidden || app.configuringGraph || !strips.size) return;
      const open = new Set(all(root()));                              // ComfyUI keeps the nodes of a closed workflow and doesn't tell them
      for (const [node, strip] of strips) if (open.has(node)) strip.look();
    }, 400);
  },
});

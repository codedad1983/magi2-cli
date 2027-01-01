// 'MAGI-2 Home Change Seconds' shows its clip, with two handles below it for 'from' and 'to'. The numbers in the node stay what counts: typing them moves the handles.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { address, clipAt, remember, slotOf, write } from "./clip_source.js";
import { here } from "./graph.js";
import { say } from "./words.js";

const STYLE = `
.m2r { --ink: var(--input-text, #ddd); --soft: color-mix(in srgb, var(--ink) 72%, transparent); --line: color-mix(in srgb, var(--ink) 18%, transparent); --main: color-mix(in srgb, var(--primary-background, #0b8ce9) 80%, var(--ink));
  box-sizing: border-box; padding: 4px 6px 6px; color: var(--ink); font: 12px/1.45 Inter, Arial, sans-serif; font-variant-numeric: tabular-nums; cursor: default; }
.m2r * { box-sizing: border-box; }
.m2r [hidden] { display: none !important; }
.m2r video { display: block; width: 100%; max-height: 260px; background: #000; border-radius: 4px; object-fit: contain; }
.m2r .bar { position: relative; height: 28px; margin: 6px 7px 2px; touch-action: none; cursor: pointer; }
.m2r .bar::before { content: ""; position: absolute; inset: 11px -7px; border-radius: 3px; background: var(--line); }
.m2r .part { position: absolute; top: 5px; bottom: 5px; background: color-mix(in srgb, var(--main) 55%, transparent); cursor: grab; touch-action: none; }
.m2r .part:active { cursor: grabbing; }
.m2r .now { position: absolute; top: 2px; bottom: 2px; width: 2px; margin-left: -1px; background: var(--ink); pointer-events: none; }
.m2r .bar button { position: absolute; top: 0; width: 14px; height: 28px; margin-left: -7px; padding: 0; border: 2px solid var(--main); border-radius: 4px; background: var(--ink); cursor: ew-resize; touch-action: none; }
.m2r .bar button:disabled { cursor: default; opacity: .5; }
.m2r button:focus-visible { outline: 2px solid var(--main); outline-offset: 2px; }
.m2r .line { display: flex; align-items: center; gap: 8px; min-height: 24px; }
.m2r .line button { flex: none; font: inherit; color: var(--ink); background: var(--comfy-input-bg, #222); border: 1px solid var(--line); border-radius: 4px; padding: 2px 8px; cursor: pointer; }
.m2r .line button:hover { border-color: var(--ink); }
.m2r .soft { color: var(--soft); }
`;
const STEP = .1, LEAST = .1;                                             // seconds
export const FROM = 0, TO = 1, WHOLE = 2;                                // what is dragged
const tidy = x => Math.round(x * 1000) / 1000;
const said = x => Number(x.toFixed(2)).toString().replace(/^(\d+)$/, "$1.0");

/** What the two numbers mean in a clip of this length. */
export function part(start, end, length) {
  const to = end > 0 ? Math.min(end, length) : length;
  return [Math.min(Math.max(0, start), to), to];
}

/** The numbers after a drag to a second. The whole part goes by its beginning and keeps its length. At the clip's end, 'to' becomes 0: up to the end. */
export function moved(what, second, start, end, length) {
  const [from, to] = part(start, end, length), x = tidy(Math.round(second / STEP) * STEP), last = y => y >= length - STEP / 2 ? 0 : tidy(y);
  if (what === FROM) return [tidy(Math.min(Math.max(0, x), Math.max(0, to - LEAST))), end];
  if (what === TO) return [start, last(Math.max(x, Math.min(length, from + LEAST)))];
  const long = to - from, begin = Math.min(Math.max(0, x), length - long);
  return [tidy(begin), last(begin + long)];
}

/** The line below the clip */
export function sentence(start, end, length) {
  const [from, to] = part(start, end, length), all = !(end > 0) || end >= length;
  return all ? say`${said(to - from)} s new, from ${said(from)} s to the end · clip ${said(length)} s` : say`${said(to - from)} s new, from ${said(from)} to ${said(to)} s · clip ${said(length)} s`;
}

function el(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in e ? e[k] = v : e.setAttribute(k, v);
  e.append(...children);
  return e;
}

export class Range {
  constructor(node) {
    this.node = node;
    this.video = el("video", { preload: "auto", playsInline: true });
    this.chosen = el("div", { className: "part", title: say("Drag: moves the whole part") });
    this.now = el("div", { className: "now" });
    this.handles = ["from", "to"].map((name, which) => el("button", { type: "button", role: "slider", "aria-label": name, title: say`Drag: ${name}. Arrow keys: 0.1 s, with Shift 1 s.`, onkeydown: e => this.key(e, which), onkeyup: () => this.done() }));
    this.bar = el("div", { className: "bar" }, this.chosen, this.now, ...this.handles);
    this.play = el("button", { type: "button", textContent: say("Play this part"), onclick: () => this.toggle() });
    this.text = el("span", { className: "soft" });
    this.box = el("div", { className: "m2r" }, el("style", { textContent: STYLE }), this.video, this.bar, el("div", { className: "line" }, this.play, this.text));
    this.outer = el("div", {}, this.box);
    this.running = this.broken = this.changed = false;
    for (const event of ["pointerdown", "mousedown", "dblclick", "contextmenu"]) this.box.addEventListener(event, e => e.stopPropagation());
    this.bar.addEventListener("pointerdown", e => this.grab(e));
    this.video.addEventListener("loadedmetadata", () => { this.broken = false; this.show(this.numbers()[0]); this.draw(); this.grown(); });
    this.video.addEventListener("error", () => { if (this.url) { this.broken = true; this.draw(); this.grown(); } });
    this.video.addEventListener("click", () => this.toggle());
    this.video.addEventListener("seeked", () => this.seek());
    for (const event of ["play", "pause", "seeked", "timeupdate"]) this.video.addEventListener(event, () => this.draw());
    this.look();
  }

  get length() { return Number.isFinite(this.video.duration) && !this.broken ? this.video.duration : 0; }
  widget(which) { return this.node.widgets?.find(w => w.name === ["start", "end"][which]); }
  wired(which) { return which === WHOLE ? this.wired(FROM) || this.wired(TO) : this.node.inputs?.[slotOf(this.node, ["start", "end"][which])]?.link != null; }
  values() { return [FROM, TO].map(i => Number(this.widget(i)?.value) || 0); }
  numbers() { return part(...this.values(), this.length); }

  /** Called again and again: another clip, or numbers typed in the node */
  look() {
    if (!this.box.offsetParent) this.stop();                              // hidden, such as while a block is open: it would play on, with sound
    const clip = clipAt(this.node, "video", app.rootGraph ?? app.graph, node => app.getNodeOutputs?.(node) ?? app.nodeOutputs?.[node.id]);
    const url = clip ? api.apiURL(address(clip)) : null, state = JSON.stringify([this.values(), this.wired(FROM), this.wired(TO)]);
    if (url !== this.url) {
      this.url = url;
      this.stop();
      this.broken = false;
      if (url) this.video.src = url;
      else { this.video.removeAttribute("src"); this.video.load(); }
      this.state = state;
      this.draw();
      this.grown();
    } else if (state !== this.state) {
      this.state = state;
      this.draw();
    }
  }

  draw() {
    const n = this.length, [from, to] = this.numbers();
    this.video.hidden = !this.url || this.broken;
    this.bar.hidden = this.play.hidden = !n;
    if (!n) {
      this.text.textContent = !this.url ? say("Connect 'Load Video' to see the clip here.") : this.broken ? say("The browser can't show this clip. Type the seconds.") : say("Loading the clip…");
      return;
    }
    const at = x => `${100 * x / n}%`;
    this.chosen.style.left = at(from);
    this.chosen.style.width = at(to - from);
    this.now.style.left = at(Math.min(this.video.currentTime, n));
    [from, to].forEach((x, i) => {
      const handle = this.handles[i];
      handle.style.left = at(x);
      handle.disabled = this.wired(i);
      for (const [key, value] of Object.entries({ min: 0, max: tidy(n), now: tidy(x), text: say`${said(x)} s` })) handle.setAttribute(`aria-value${key}`, value);
    });
    this.play.textContent = this.running ? say("Stop") : say("Play this part");
    this.text.textContent = sentence(...this.values(), n);
  }

  /** The frame at a second. While one is being looked for, only the last wish counts. */
  show(second) {
    this.wish = Math.min(second, Math.max(0, this.length - .04));
    if (!this.video.seeking) this.seek();
  }

  seek() {
    if (this.wish == null) return;
    const at = this.wish;
    this.wish = null;
    if (Math.abs(this.video.currentTime - at) > .001) this.video.currentTime = at;
  }

  move(what, second) {
    if (this.wired(what)) return;
    const old = this.values(), next = moved(what, second, ...old, this.length);
    [FROM, TO].forEach(i => { if (next[i] !== old[i]) { write(this.node, this.widget(i), next[i], app.canvas); this.changed = true; } });
    if (next[0] === old[0] && next[1] === old[1]) return;
    this.node.setDirtyCanvas?.(true, true);
    this.show(this.numbers()[what === TO ? TO : FROM]);
    this.draw();
  }

  /** A whole drag, or a key held down, is one step for Undo. */
  done() {
    if (this.changed) remember(app);
    this.changed = false;
  }

  second(e) {
    const { left, width } = this.bar.getBoundingClientRect();
    return Math.min(Math.max(0, (e.clientX - left) / width), 1) * this.length;
  }

  grab(e) {
    if (e.button || !this.length) return;
    const what = e.target === this.chosen ? WHOLE : this.handles.indexOf(e.target), second = this.second(e);
    this.stop();
    if (what < 0) return this.show(second);                               // beside the part: look at this frame
    e.preventDefault();
    if (what !== WHOLE) this.handles[what].focus({ preventScroll: true });
    const off = second - this.numbers()[what === TO ? TO : FROM], x = e.clientX;
    let far = what !== WHOLE;
    if (far) this.show(this.numbers()[what]);
    this.bar.setPointerCapture(e.pointerId);
    const move = now => { if (far ||= Math.abs(now.clientX - x) > 3) this.move(what, this.second(now) - off); };
    const end = () => {
      for (const [name, f] of [["pointermove", move], ["pointerup", end], ["pointercancel", end]]) this.bar.removeEventListener(name, f);
      if (!far) this.show(second);                                        // a click on the part, not a drag
      this.done();
    };
    for (const [name, f] of [["pointermove", move], ["pointerup", end], ["pointercancel", end]]) this.bar.addEventListener(name, f);
  }

  key(e, which) {
    const step = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key], n = this.length;
    if (!n || step == null && e.key !== "Home" && e.key !== "End") return;
    e.preventDefault();
    e.stopPropagation();
    this.stop();
    this.move(which, step == null ? e.key === "Home" ? 0 : n : this.numbers()[which] + step * (e.shiftKey ? 1 : STEP));
  }

  toggle() {
    if (this.running) return this.stop();
    if (!this.length) return;
    this.running = true;
    this.wish = null;
    this.video.currentTime = this.numbers()[0];
    this.video.play().catch(() => this.stop());
    const next = () => {
      if (!this.running) return;
      const [from, to] = this.numbers();
      if (!this.video.seeking && (this.video.ended || this.video.currentTime >= to - .01 || this.video.currentTime < from - .2)) {
        this.video.currentTime = from;
        if (this.video.paused) this.video.play().catch(() => this.stop());
      }
      this.now.style.left = `${100 * this.video.currentTime / this.length}%`;
      requestAnimationFrame(next);
    };
    requestAnimationFrame(next);
    this.draw();
  }

  stop() {
    if (!this.running) return;
    this.running = false;
    this.video.pause();
    this.draw();
  }

  /** The node becomes high enough for the clip. A height that the user chose stays; one that only just fits goes along when the clip needs less. */
  grown() {
    requestAnimationFrame(() => {
      const node = this.node, least = node.computeSize?.()[1];
      if (!least || !node.size) return;
      const fits = this.least != null && Math.abs(node.size[1] - this.least) < 2, high = fits ? least : Math.max(least, node.size[1]);
      if (high !== node.size[1]) node.setSize([node.size[0], high]);
      this.least = least;
      node.setDirtyCanvas?.(true, true);
    });
  }

  high() { return (this.box.offsetHeight || 40) + 8; }
}

const ranges = new Map();

app.registerExtension({
  name: "MAGI2Home.ClipRange",
  nodeCreated(node) {
    if (node.comfyClass !== "MAGI2HomeChangeSeconds" || !node.addDOMWidget) return;
    const range = new Range(node), high = () => range.high();
    const widget = node.addDOMWidget("clip", "magi2_home_clip_range", range.outer, { getMinHeight: high, getMaxHeight: high, hideOnZoom: false, margin: 4, serialize: false });
    widget.serialize = false;                                             // takes no place among the saved values
    ranges.set(node, range);
    const { onAdded, onRemoved } = node;                                  // a node is removed and added again when it moves into a subgraph
    node.onAdded = function () { ranges.set(node, range); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { range.stop(); ranges.delete(node); return onRemoved?.apply(this, arguments); };
  },
  setup() {
    setInterval(() => { for (const [, range] of here(ranges)) range.look(); }, 400);
  }
});

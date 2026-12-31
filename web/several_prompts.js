// 'Text Encode (Several Prompts)': one box per prompt, with 'Add prompt' below and an × on each. A pasted or dropped list becomes one box per prompt.
// ComfyUI empties the boxes and makes them tiny when their number changes: this keeps the texts, the wires and the height.
import { app } from "../../scripts/app.js";
import { find } from "./split_prompts.js";
import { timeAfter } from "./estimate.js";
import { say } from "./words.js";

const TYPE = "MAGI2HomeTextEncodeSeveral", BOX = "prompts.prompt_", FEWEST = 2, MOST = 32, FULL = say`One node takes ${MOST} prompts. For more, join two of them with 'MAGI-2 Home Join Texts'.`;
const lists = new Map();                                             // node -> its List

const el = (tag, css, props = {}, ...inside) => {
  const e = Object.assign(document.createElement(tag), props);
  e.style.cssText = css;
  e.append(...inside);
  return e;
};
const SMALL = "font:12px system-ui;height:24px;padding:0 9px;border-radius:5px;cursor:pointer;white-space:nowrap;";
const button = (text, onclick, main) => el("button", SMALL + (main ? "border:0;color:#fff;background:var(--primary-background,#0b8ce9)" : "border:1px solid var(--border-color,#555);color:var(--input-text,#ddd);background:var(--comfy-input-bg,#252525)"), { type: "button", textContent: text, onclick });
/** A short sign for a text. Our examples name the signs of their own prompts in properties.example_prompts, so that a pasted list replaces them, but never what somebody wrote. */
const sign = text => { let n = 5381; for (const c of text.trim()) n = (n * 33 + c.codePointAt(0)) >>> 0; return n.toString(36); };
const quiet = box => { for (const name of ["pointerdown", "mousedown", "dblclick"]) box.addEventListener(name, e => e.stopPropagation()); return box; };

class List {
  constructor(node, number) {
    Object.assign(this, { node, number, crosses: new Map(), note: el("div", "display:none;flex-wrap:wrap;align-items:center;gap:6px;padding:4px 0") });
    this.add = button(say("+ Add prompt"), () => this.arrange([...this.entries(), { text: "" }], true));
    this.time = el("span", "font:12px system-ui;color:var(--descrip-text,#999);overflow:hidden;text-overflow:ellipsis;white-space:nowrap");
    this.box = el("div", "box-sizing:border-box;width:100%;color:var(--input-text,#ddd)", {}, this.note, el("div", "display:flex;align-items:center;gap:10px", {}, this.add, this.time));
    this.outer = quiet(el("div", "", {}, this.box));                  // the page sets its height, so the inner one is measured
  }

  /** On the page now, not in another workflow or subgraph. */
  get shown() { const { graph, id } = this.node; return !!graph && graph === app.canvas?.graph && graph.getNodeById(id) === this.node; }

  boxes() { return this.node.widgets.filter(w => w.name.startsWith(BOX)); }
  input(i) { return this.node.inputs.findIndex(x => x.name === `${BOX}${i + 1}`); }

  /** What stands in every box: its text and the wire into it. */
  entries() {
    const { graph } = this.node;
    return this.boxes().map((w, i) => {
      const id = this.node.inputs[this.input(i)]?.link, link = id == null ? null : graph.getLink?.(id) ?? graph.links?.[id];
      return { text: w.value ?? "", from: link ? [link.origin_id, link.origin_slot] : null };
    });
  }

  /** Nobody misses this box: it is empty, or still holds the example's own prompt. */
  free(e) { return !e.from && (!e.text.trim() || !!this.node.properties?.example_prompts?.includes(sign(e.text))); }

  /** Makes the boxes look like this list, in one step for Ctrl+Z. */
  arrange(list, last) {
    const { node, number } = this, was = this.entries(), same = (a, b) => a?.[0] === b?.[0] && a?.[1] === b?.[1];
    while (list.length < FEWEST) list.push({ text: "" });
    if (Number(number.value) !== list.length) number.value = String(list.length);
    const boxes = this.boxes(), now = this.entries();
    list.forEach((entry, i) => { if (boxes[i].value !== entry.text) boxes[i].value = entry.text; });
    const moved = list.map((entry, i) => i).filter(i => !same(list[i].from, now[i]?.from));
    for (const i of moved) if (now[i]?.from) node.disconnectInput(this.input(i));
    for (const i of moved) if (list[i].from) {
      const [id, slot] = list[i].from, k = this.input(i), from = node.graph.getNodeById(id);
      if (from) from.connect(slot, node, k);
      else node.graph.inputs?.[slot]?.connect?.(node.inputs[k], node);      // inside a block, from its edge
    }
    this.say();
    node.graph?.setDirtyCanvas(true, true);
    app.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.();
    if (last) requestAnimationFrame(() => requestAnimationFrame(() => this.area(list.length - 1)?.focus()));
    return was;
  }

  remove(i) {
    const list = this.entries(), [gone] = list.splice(i, 1);
    const was = this.arrange(list);
    if (gone.text.trim() || gone.from) this.say(say`Prompt ${i + 1} removed.`, [say("Undo"), () => this.arrange(was)]);
  }

  /** Box i holds a new text. alone: nothing else stood in it. */
  look(i, alone) {
    const list = this.entries(), found = list[i] && !list[i].from && find(list[i].text);
    if (!found) return this.say();
    const n = found.prompts.length, kept = part => part.filter(e => !this.free(e));
    const whole = [...kept(list.slice(0, i)), ...found.prompts.map(text => ({ text })), ...kept(list.slice(i + 1))], mine = whole.length - n;
    if (whole.length > MOST) return this.say(`${say`${n} prompts found.`} ${FULL}`);
    const split = () => {
      const was = this.arrange(whole);
      this.say(!mine ? say`${n} prompts, one box each.` : mine > 1 ? say`${n} new prompts, ${mine} were already there.` : say`${n} new prompts, ${mine} was already there.`, [say("Back to one"), () => this.arrange(was)]);
    };
    if (found.sure && alone) return split();
    const what = { paragraph: () => say`${n} paragraphs: one prompt each?`, row: () => say`${n} lines: one prompt each?`, number: () => say`${n} numbered parts: one prompt each?` }[found.by];
    this.say(what?.() ?? say`${n} prompts found.`, [say`Split into ${n}`, split, true], [say("Keep as one"), () => this.say()]);
  }

  async take(file, i) {
    const text = (await file.text()).replace(/^\uFEFF/, "").trim(), list = this.entries();
    if (!text) return;
    if (!list[i] || !this.free(list[i])) i = list.findIndex(e => this.free(e));
    if (i < 0) {
      if (list.length >= MOST) return this.say(FULL);
      i = list.push({ text: "" }) - 1;
    }
    list[i] = { text };
    this.arrange(list);
    this.look(i, true);
  }

  say(text, ...choices) {
    this.note.replaceChildren(...text ? [el("span", "font:12px system-ui", { textContent: text }), ...choices.map(([name, run, main]) => button(name, () => { this.say(); run(); }, main))] : []);
    this.note.style.display = text ? "flex" : "none";
    this.fit();
  }

  fit() {
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => {
      const high = this.high(), more = high - (this.was ?? high);
      this.was = high;
      if (more && !this.node.flags?.collapsed) this.node.setSize([this.node.size[0], Math.max(this.node.computeSize()[1], this.node.size[1] + more)]);
      this.node.setDirtyCanvas?.(true, true);
    });
  }

  high() { return (this.box.offsetHeight || 24) + 12; }

  /** The element that holds box i: in the classic look the widget's own, in Nodes 2.0 the page's. */
  area(i) {
    const own = this.boxes()[i]?.element;
    return own?.isConnected ? own : this.row(i)?.querySelector("textarea");
  }
  row(i) { return document.querySelector(`[data-node-id="${CSS.escape(String(this.node.id))}"] [data-widget-name="${BOX}${i + 1}"]`); }

  hide() { for (const cross of this.crosses.values()) cross.remove(); }

  /** An × on every box, and the time below. The page may draw a box again at any moment, so this looks again. */
  refresh() {
    const { node, crosses } = this, n = this.boxes().length;
    for (let i = 0; i < n; i++) {
      let cross = crosses.get(i);
      if (!cross) crosses.set(i, cross = quiet(el("button", "", { type: "button", onclick: () => this.remove(i) })));
      const text = this.row(i)?.querySelector("textarea"), own = this.boxes()[i].element, classic = !text && own?.isConnected;
      const place = classic ? own.parentElement : text?.previousElementSibling ?? null;
      if (!place || n <= FEWEST) { cross.remove(); continue; }
      if (cross.parentElement !== place) {
        place.append(cross);
        cross.textContent = classic ? `${i + 1}  ×` : "×";
        cross.title = cross.ariaLabel = say`Remove prompt ${i + 1}`;
        cross.style.cssText = "cursor:pointer;border:0;border-radius:4px;font:13px/18px system-ui;padding:0 6px;color:var(--input-text,#ddd);" + (classic ? "position:absolute;top:3px;right:12px;opacity:.75;background:var(--comfy-menu-bg,#353535)" : "background:none;flex:none");
      }
    }
    for (const [i, cross] of crosses) if (i >= n) { cross.remove(); crosses.delete(i); }
    this.add.disabled = n >= MOST;
    this.add.style.opacity = n >= MOST ? .5 : 1;
    this.add.title = n >= MOST ? FULL : "";
    const time = timeAfter(node), words = say`${n} clips` + (time ? `, ${time}` : "");
    if (this.time.textContent !== words) this.time.textContent = words;
  }
}

/** The list and the box that this element of the page belongs to. */
function place(target) {
  if (target?.tagName !== "TEXTAREA") return null;
  for (const list of lists.values()) if (list.shown) {
    const i = list.boxes().findIndex((_, k) => list.area(k) === target);
    if (i >= 0) return { list, i };
  }
  return null;
}
const texts = e => [...e.dataTransfer?.files ?? []].filter(f => /^text\//.test(f.type) || /\.(txt|md)$/i.test(f.name));
const files = e => [...e.dataTransfer?.items ?? []].some(item => item.kind === "file" && (!item.type || item.type.startsWith("text/")));

app.registerExtension({
  name: "MAGI2Home.SeveralPrompts",

  setup() {
    setInterval(() => { if (!document.hidden && !app.configuringGraph) for (const list of lists.values()) list.shown ? list.refresh() : list.hide(); }, 400);
    document.addEventListener("paste", e => {
      const at = lists.size && place(e.target);
      if (!at) return;
      const { value, selectionStart, selectionEnd } = e.target, alone = !(value.slice(0, selectionStart) + value.slice(selectionEnd)).trim();
      setTimeout(() => at.list.look(at.i, alone), 60);                // after the page has taken the text
    }, true);
    // the classic look: a file dropped on a box itself never reaches the canvas
    document.addEventListener("dragover", e => { if (lists.size && files(e) && place(e.target)) e.preventDefault(); }, true);
    document.addEventListener("drop", e => {
      const at = lists.size && texts(e).length && place(e.target);
      if (!at) return;
      e.preventDefault();
      e.stopPropagation();
      at.list.take(texts(e)[0], at.i);
    }, true);
  },

  nodeCreated(node) {
    const number = node.comfyClass === TYPE && node.widgets?.find(w => w.name === "prompts");
    const old = number && Object.getOwnPropertyDescriptor(number, "value");
    if (!old?.set || !old.configurable) return;
    const typed = new Map(), list = new List(node, number);
    let loading = false, own = 0, grown = null;

    const configure = node.configure;
    node.configure = function (saved) {
      loading = true;                                                // the saved workflow has its own size
      try {
        return configure.apply(this, arguments);
      } finally {
        loading = false;
        if (saved.size) this.setSize([saved.size[0], Math.max(saved.size[1], this.computeSize()[1])]);
      }
    };
    Object.defineProperty(number, "value", {
      configurable: true,
      enumerable: old.enumerable,
      get: old.get,
      set(count) {
        const [width, height] = node.size;
        for (const box of list.boxes()) typed.set(box.name, box.value);
        old.set.call(this, count);
        const after = list.boxes();
        for (const box of after) if (typed.has(box.name)) box.value = typed.get(box.name);
        if (loading) return;
        if (height !== grown) own = height;                          // the height that the person gave it: it grows only when the boxes need more, and shrinks back
        node.setSize([width, Math.max(own, node.computeSize()[1] + 30 * after.length)]);
        grown = node.size[1];
      },
    });
    number.hidden = true;                                            // its number follows from the boxes

    const high = () => list.high();
    const widget = node.addDOMWidget("magi2_prompts", "magi2_home_prompts", list.outer, { getMinHeight: high, getMaxHeight: high, hideOnZoom: false, margin: 6, serialize: false });
    widget.serialize = false;
    node.setSize([Math.max(440, node.size[0]), node.computeSize()[1] + 120]);
    lists.set(node, list);
    const { onAdded, onRemoved, onDragDrop, onDragOver } = node;
    node.onAdded = function () { lists.set(node, list); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { list.hide(); lists.delete(node); return onRemoved?.apply(this, arguments); };
    node.onDragOver = function (e) { return files(e) || !!onDragOver?.apply(this, arguments); };
    node.onDragDrop = async function (e) {
      const [file] = texts(e);
      if (!file) return onDragDrop?.apply(this, arguments) ?? false;
      await list.take(file, -1);
      return true;
    };
  },
});

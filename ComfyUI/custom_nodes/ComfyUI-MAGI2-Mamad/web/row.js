// A line with buttons in a node, there only as long as it has something to say.
import { say } from "./words.js";
const el = (tag, css, props = {}, ...inside) => {
  const e = Object.assign(document.createElement(tag), props);
  e.style.cssText = css;
  e.append(...inside);
  return e;
};
const BUTTON = "font:12px system-ui;height:24px;padding:0 9px;border-radius:5px;cursor:pointer;white-space:nowrap;";
const MAIN = BUTTON + "border:0;color:#fff;background:var(--primary-background,#0b8ce9)", OTHER = BUTTON + "border:1px solid var(--border-color,#555);color:inherit;background:var(--comfy-input-bg,#252525)";
const CLOSE = BUTTON + "border:0;padding:0 5px;margin-left:auto;background:none;color:inherit";

export class Row {
  /** quiet: always there, so without a blue button and without ×. after: the name of the widget under which it stands, behind the saved ones; else at the end */
  constructor(node, name, quiet = false, after = null) {
    this.after = after;
    this.quiet = quiet;
    this.node = node;
    this.name = name;
    this.box = el("div", "display:flex;flex-wrap:wrap;align-items:center;gap:6px;color:var(--input-text,#ddd);font:12px system-ui");
    this.outer = el("div", "", {}, this.box);
    const { onSerialize } = node, row = this;
    node.onSerialize = function (saved) {                            // saved without the height of the line: it adds it again when it comes back
      const result = onSerialize?.apply(this, arguments);
      if (row.grown > 0 && saved?.size) saved.size = [saved.size[0], saved.size[1] - row.grown];
      return result;
    };
    if (globalThis.ResizeObserver) new ResizeObserver(() => this.widget && this.fit()).observe(this.box);
    for (const event of ["pointerdown", "mousedown", "dblclick"]) this.outer.addEventListener(event, e => e.stopPropagation());
  }

  /** choices: [text, what happens, title], the first one in blue. Without a text, the line goes. */
  say(text, ...choices) {
    const words = text ? JSON.stringify([text, choices.map(c => [c[0], c[2]])]) : null;
    this.choices = choices;                                          // the same words may act on newer values
    if (words === this.words) return;                                // also when closed with its ×: it comes back when it has something else to say
    this.words = words;
    const buttons = JSON.stringify(choices.map(c => [c[0], c[2]])), same = text && this.widget && buttons === this.buttons;
    this.buttons = buttons;
    if (same) return void (this.box.children[0].textContent = text);  // a line that counts keeps its buttons: a click takes a moment
    this.box.replaceChildren(...text ? [el("span", "", { textContent: text }),
      ...choices.map(([name, , title], i) => el("button", i || this.quiet ? OTHER : MAIN, { type: "button", textContent: name, title: title ?? "", onclick: () => this.choices[i][1]() })),
      ...this.quiet ? [] : [el("button", CLOSE, { type: "button", textContent: "×", title: say("Close"), ariaLabel: say("Close"), onclick: () => this.show(false) })]] : []);
    this.show(!!text);
  }

  show(yes) {
    const { node } = this, high = () => (this.outer.offsetWidth < node.size[0] / 2 ? 24 : this.box.offsetHeight || 24) + 12;      // at first ComfyUI has given it no width, and the text would stand in a high, narrow column
    if (yes && !this.widget) {
      this.widget = node.addDOMWidget(this.name, this.name, this.outer, { getMinHeight: high, getMaxHeight: high, hideOnZoom: false, margin: 6, serialize: false });
      this.widget.serialize = false;
      const to = node.widgets.findIndex(w => w.name === this.after) + 1;
      if (to) node.widgets.splice(to, 0, ...node.widgets.splice(node.widgets.indexOf(this.widget), 1));
    } else if (!yes && this.widget) {
      this.widget.onRemove?.();
      this.outer.remove();
      const at = node.widgets.indexOf(this.widget);
      if (at >= 0) node.widgets.splice(at, 1);
      this.widget = null;
    }
    this.fit();
  }

  fit() {
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => {
      const { node } = this;
      if (!node.graph || node.flags?.collapsed) return;
      const least = node.computeSize()[1], height = node.size[1];    // a saved workflow may already have the room, and a text box gives some of its own
      const own = height - (this.grown ?? 0), now = Math.max(least, own);
      this.grown = this.widget ? now - own : 0;
      if (now !== height) node.setSize([node.size[0], now]);
      node.setDirtyCanvas?.(true, true);
    });
  }
}

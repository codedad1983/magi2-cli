// 'Choose Picture' shows its pictures with their numbers. A click sets number, another click on the same one takes it back.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { find, record } from "./graph.js";
import { say } from "./words.js";

const TYPE = "MAGI2HomeChoosePicture", FONT = "font:12px system-ui;", GREY = "color:var(--descrip-text,#999);";
const boards = new Map();                                            // node -> its Board

/** The number after a click on picture n */
export const clicked = (now, n) => Number(now) === n ? 0 : n;

const el = (tag, css, props = {}, ...inside) => {
  const e = Object.assign(document.createElement(tag), props);
  e.style.cssText = css;
  e.append(...inside);
  return e;
};

class Board {
  constructor(node) {
    this.node = node;
    this.number = node.widgets.find(w => w.name === "number");
    this.line = el("div", FONT + GREY + "padding:2px 0 6px;flex:none");
    this.grid = el("div", "display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px");
    const outer = el("div", "box-sizing:border-box;width:100%;height:100%;overflow:auto;color:var(--input-text,#ddd)", {}, this.line, this.grid);
    for (const event of ["pointerdown", "mousedown", "dblclick"]) outer.addEventListener(event, e => e.stopPropagation());
    outer.addEventListener("wheel", e => { if (outer.scrollHeight > outer.clientHeight + 1 && !e.ctrlKey && !e.metaKey) e.stopPropagation(); }, { passive: true });
    const box = node.addDOMWidget("magi2_choose", "magi2_home_choose", outer, { getMinHeight: () => 180, hideOnZoom: false, margin: 6, serialize: false });
    box.serialize = false;
    this.show([]);
  }

  show(files) {
    this.files = files;
    this.grid.replaceChildren(...files.map((file, i) => {
      const url = api.apiURL(`/view?${new URLSearchParams(file)}`), picture = el("img", "display:block;width:100%;border-radius:4px;cursor:pointer", { src: url, draggable: false, title: say("Click to choose it. Double-click opens it large.") });
      picture.onclick = () => { this.number.value = clicked(this.number.value, i + 1); this.number.callback?.(this.number.value, app.canvas, this.node); record(); this.look(); };
      picture.ondblclick = () => window.open(url, "_blank", "noopener");
      return el("div", FONT + "text-align:center", {}, picture, el("span", "", { textContent: String(i + 1) }));
    }));
    this.now = null;
    this.look();
  }

  /** Called again and again: number can be typed too. */
  look() {
    const n = Number(this.number.value), chosen = Math.min(n, this.files.length);
    if (this.now === n) return;
    this.now = n;
    [...this.grid.children].forEach((cell, i) => {
      cell.firstChild.style.outline = i + 1 === chosen ? "3px solid #0b8ce9" : "";
      cell.style.opacity = !chosen || i + 1 === chosen ? 1 : .55;
    });
    this.line.textContent = !this.files.length ? say("Press Run: the pictures appear here.") : chosen ? say`Picture ${chosen} goes on with the next Run.` : say("Click a picture, then press Run.");
  }
}

api.addEventListener("executed", ({ detail }) => {
  const files = detail?.output?.magi2_pictures, graph = app.rootGraph ?? app.graph;
  if (!files || detail.workflow_id && graph.id && detail.workflow_id !== graph.id) return;
  boards.get(find(detail.display_node ?? detail.node, false))?.show(files);
});

app.registerExtension({
  name: "MAGI2Home.ChoosePicture",
  setup() { setInterval(() => { if (!document.hidden) for (const [node, board] of boards) if (node.graph) board.look(); }, 400); },
  nodeCreated(node) {
    if (node.comfyClass !== TYPE) return;
    const board = new Board(node), { onAdded, onRemoved } = node;
    boards.set(node, board);
    node.onAdded = function () { boards.set(node, board); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { boards.delete(node); return onRemoved?.apply(this, arguments); };
  }
});

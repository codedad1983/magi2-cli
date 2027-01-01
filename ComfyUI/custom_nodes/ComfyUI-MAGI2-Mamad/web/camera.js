// 'MAGI-2 Home Camera Move': a small moving symbol for every move, to click on. The menu 'move' keeps the value, so it also works without them.
import { app } from "../../scripts/app.js";
import { say } from "./words.js";

const NAMES = {
  "push in": say("Push in"), "pull back": say("Pull back"), "pan left": say("Pan left"), "pan right": say("Pan right"), "tilt up": say("Tilt up"), "tilt down": say("Tilt down"),
  "slide left": say("Slide left"), "slide right": say("Slide right"), "crane up": say("Crane up"), "crane down": say("Crane down"), "orbit left": say("Orbit left"), "orbit right": say("Orbit right"),
  "handheld": say("Handheld"), "still": say("Still")
};
// Where hill, house and tree of the symbol are at the end of the move: x, y, size. The near tree goes farther than the hill.
export const ENDS = {
  "push in": [[0, 0, 1.08], [0, 1, 1.3], [7, 4, 1.7]], "pull back": [[0, 0, .94], [0, -1, .78], [-5, -3, .6]],
  "pan left": [[10, 0, 1], [10, 0, 1], [10, 0, 1]], "pan right": [[-10, 0, 1], [-10, 0, 1], [-10, 0, 1]],
  "tilt up": [[0, 7, 1], [0, 7, 1], [0, 7, 1]], "tilt down": [[0, -7, 1], [0, -7, 1], [0, -7, 1]],
  "slide left": [[2, 0, 1], [6, 0, 1], [14, 0, 1]], "slide right": [[-2, 0, 1], [-6, 0, 1], [-14, 0, 1]],
  "crane up": [[0, 1, 1], [0, 4, 1], [0, 10, 1]], "crane down": [[0, -1, 1], [0, -3, 1], [0, -7, 1]],
  "orbit left": [[-8, 0, 1], [0, 0, 1], [10, 0, 1]], "orbit right": [[8, 0, 1], [0, 0, 1], [-10, 0, 1]],
  "handheld": null, "still": [[0, 0, 1], [0, 0, 1], [0, 0, 1]]
};
const SHAPES = [
  '<path d="M-20 25 L4 11 L18 18 L34 9 L68 26 V60 H-20Z" fill="#6d8fa8"/>',
  '<path d="M-20 26 H68 V60 H-20Z" fill="#6f8f5a"/><path d="M19 27 V19 L24 14 L29 19 V27Z" fill="#d9a066"/>',
  '<path d="M37 32 V23" stroke="#5b4636" stroke-width="2"/><circle cx="37" cy="19" r="5.5" fill="#3f6b3a"/>'
];
const MIDDLES = ["24px 18px", "24px 22px", "24px 20px"];

const style = document.createElement("style");
const at = ([x, y, size]) => `transform:translate(${x}px,${y}px) scale(${size})`;
style.textContent = `
.magi2-camera{display:grid;grid-template-columns:repeat(auto-fill,minmax(58px,1fr));gap:5px}
.magi2-camera button{all:unset;box-sizing:border-box;cursor:pointer;border-radius:6px;padding:3px;text-align:center;font:10px system-ui;color:var(--input-text,#ddd);border:1px solid transparent;overflow:hidden}
.magi2-camera button:hover{background:var(--comfy-input-bg,#252525)}
.magi2-camera button:focus-visible{outline:2px solid var(--primary-background,#0b8ce9)}
.magi2-camera button[aria-checked=true]{border-color:var(--primary-background,#0b8ce9);background:var(--comfy-input-bg,#252525)}
.magi2-camera svg{display:block;width:100%;border-radius:4px;background:#b9d3e6}
.magi2-camera span{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.magi2-camera g{animation:2.4s ease-in-out infinite paused}
.magi2-camera button:hover g,.magi2-camera button:focus-visible g,.magi2-camera button[aria-checked=true] g{animation-play-state:running}
@media (prefers-reduced-motion:reduce){.magi2-camera button[aria-checked=true]:not(:hover) g{animation-play-state:paused}}
@keyframes magi2-camera-handheld{0%,100%{transform:none}20%{transform:translate(1.5px,-1px) rotate(1deg)}45%{transform:translate(-1.2px,1.2px) rotate(-1.2deg)}70%{transform:translate(1px,1px) rotate(.6deg)}}
` + Object.entries(ENDS).flatMap(([move, ends]) => (ends ?? []).map((end, i) => `@keyframes magi2-camera-${move.replace(" ", "-")}-${i}{0%,8%{transform:none}75%,100%{${at(end)}}}`)).join("\n");
document.head.append(style);

const symbol = move => `<svg viewBox="0 0 48 32" aria-hidden="true">${SHAPES.map((shape, i) =>
  `<g style="transform-origin:${MIDDLES[i]};animation-name:magi2-camera-${move.replace(" ", "-")}${ENDS[move] ? "-" + i : ""}">${shape}</g>`).join("")}</svg>`;

app.registerExtension({
  name: "MAGI2Home.CameraMove",
  nodeCreated(node) {
    if (node.comfyClass !== "MAGI2HomeCameraMove" || !node.addDOMWidget) return;
    const menu = node.widgets?.find(w => w.name === "move");
    if (!menu) return;
    const grid = document.createElement("div"), outer = document.createElement("div");      // the page sets the height of the outer one, so the inner one is measured
    grid.className = "magi2-camera";
    grid.setAttribute("role", "radiogroup");
    grid.setAttribute("aria-label", say("Camera move"));
    outer.append(grid);
    const wired = () => node.inputs?.some(i => i.widget?.name === "move" && i.link != null);
    const tiles = Object.keys(NAMES).map(move => {
      const tile = document.createElement("button");
      tile.type = "button";
      tile.setAttribute("role", "radio");
      tile.title = NAMES[move];
      tile.innerHTML = symbol(move) + "<span></span>";
      tile.lastElementChild.textContent = NAMES[move];
      tile.onclick = () => {
        if (wired()) return;                                           // another node chooses
        menu.value = move;
        menu.callback?.(move, app.canvas, node);
        show();
        node.setDirtyCanvas?.(true, true);
      };
      return [move, tile];
    });
    grid.append(...tiles.map(([, tile]) => tile));
    const show = () => {
      const other = wired();
      for (const [move, tile] of tiles) tile.setAttribute("aria-checked", String(!other && move === menu.value));
      grid.style.opacity = other ? .4 : 1;
    };
    for (const event of ["pointerdown", "mousedown", "dblclick"]) outer.addEventListener(event, e => e.stopPropagation());
    const rows = () => Math.ceil(tiles.length / Math.max(1, Math.floor((node.size[0] - 15) / 63))), high = () => (outer.offsetWidth > node.size[0] / 2 && grid.offsetHeight || rows() * 65) + 6;
    const widget = node.addDOMWidget("moves", "magi2_home_camera", outer, { getMinHeight: high, getMaxHeight: high, hideOnZoom: false, margin: 5, serialize: false });
    widget.serialize = false;                                          // takes no place among the saved values

    const button = node.addWidget("button", "show_move", null, () => app.queuePrompt(0, 1, [String(node.id)]), { serialize: false });
    button.label = say("Show the rough video");
    button.serialize = false;
    button.tooltip = say("Without the clip. Takes a few seconds.");

    const then = (target, name) => {
      const own = target[name];
      target[name] = function () { const result = own?.apply(this, arguments); show(); return result; };
    };
    then(menu, "callback");
    for (const name of ["onConfigure", "onConnectionsChange"]) then(node, name);
    show();
  }
});

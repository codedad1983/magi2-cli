// 'MAGI-2 Home Prompt': the button Examples fills the fields with a scene to change. What was typed before stays in the same menu.
// In the classic look, every text box also gets its name above it: its grey hint goes as soon as something is written. Nodes 2.0 shows the names by itself.
import { app } from "../../scripts/app.js";
import { say } from "./words.js";

const MINE = say("↩ Back to my text"), EMPTY = { music: "none" }, MENUS = ["shot", "camera_moves", "light", "look", "sound"];
const FIELDS = ["scene", "what_happens", "camera", "speech", "sounds", "music", "style", "from_assistant", ...MENUS, "timeline"];
const usual = name => MENUS.includes(name) ? "as written" : EMPTY[name] ?? "";
let examples, pressed;
const load = () => examples ??= fetch(new URL("./prompt_examples.json", import.meta.url)).then(r => {
  if (!r.ok) throw new Error(`${r.status} ${r.url}`);
  return r.json();
}).catch(e => { examples = null; throw e; });                        // the next click tries again

export const read = node => Object.fromEntries(FIELDS.map(name => [name, node.widgets.find(w => w.name === name)?.value ?? usual(name)]));
export function fill(node, scene) {
  for (const name of FIELDS) {
    const widget = node.widgets.find(w => w.name === name), value = scene[name] ?? usual(name);
    if (!widget || widget.value === value) continue;
    widget.value = value;
    widget.callback?.(value, app.canvas, node);
  }
  node.graph?.setDirtyCanvas(true, true);
}

function names(node, ctx) {
  if (LiteGraph.vueNodesMode || node.flags?.collapsed || app.canvas.ds.scale < .4) return;
  ctx.save();
  ctx.font = "10px sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillStyle = LiteGraph.WIDGET_SECONDARY_TEXT_COLOR ?? "#999";
  for (const w of node.widgets) {
    const y = w.last_y ?? w.y;
    if (w.type === "customtext" && !w.hidden && y != null) ctx.fillText(w.label ?? w.name, 12, y + 7);      // the box itself begins 10 below
  }
  ctx.restore();
}

app.registerExtension({
  name: "MAGI2Home.Prompt",
  setup() {
    window.addEventListener("pointerdown", e => { pressed = e; }, true);       // Nodes 2.0 doesn't say where its button was pressed
  },
  nodeCreated(node) {
    if (node.comfyClass !== "MAGI2HomePrompt") return;
    const draw = node.onDrawForeground;
    node.onDrawForeground = function (ctx) {
      draw?.apply(this, arguments);
      names(this, ctx);
    };
    let mine = null, given = "";                                     // the person's own text, and the example that stands there now
    const button = node.addWidget("button", "examples", null, async (_value, _canvas, _node, _pos, event) => {
      const at = event ?? pressed;
      let scenes;
      try {
        scenes = await load();
      } catch (e) {
        console.warn("MAGI-2 Home: the examples can't be loaded.", e);
        return;
      }
      const choose = scene => () => {
        const now = read(node);
        if (JSON.stringify(now) !== given && FIELDS.some(name => now[name] !== usual(name))) mine = now;
        fill(node, scene);
        given = JSON.stringify(read(node));
      };
      const back = mine && { content: MINE, callback: () => { const text = mine; mine = null; fill(node, text); given = ""; } };
      new LiteGraph.ContextMenu([...(back ? [back, null] : []), ...scenes.map(scene => ({ content: scene.title, callback: choose(scene) }))], { event: at, title: say("Fill the fields with") });
    }, { serialize: false });
    button.serialize = false;
    button.label = say("Examples");
  },
});

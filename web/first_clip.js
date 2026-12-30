// Helps where people stop on the way to their first clip:
// 'Empty Latent' says when the prompt describes another length. A picture chosen in a switched-off 'Load Image' switches the way to 'References' on, and 'Text Encode' offers to write it into the prompt.
import { app } from "../../scripts/app.js";
import { compare, first, named, round } from "./shots.js";
import { Row } from "./row.js";

const LATENT = "MAGI2HomeEmptyLatent", TEXT = "MAGI2HomeTextEncode", REFERENCES = "MAGI2HomeReferences", OFF = 4;
const rows = new WeakMap();
const row = (node, name) => { if (!rows.has(node)) rows.set(node, new Row(node, name)); return rows.get(node); };
const link = (graph, id) => id == null ? null : graph.getLink?.(id) ?? graph.links?.[id];
const wired = (node, name) => node.inputs?.find(i => i.name === name)?.link ?? null;
const from = (node, name) => { const l = link(node.graph, wired(node, name)); return l && node.graph.getNodeById(l.origin_id); };
const next = node => (node.outputs ?? []).flatMap(o => o.links ?? []).map(id => node.graph.getNodeById(link(node.graph, id)?.target_id)).filter(Boolean);
const widget = (node, name) => wired(node, name) == null ? node.widgets?.find(w => w.name === name) : null;
/** One step for Ctrl+Z. */
function change(node, ...pairs) {
  const record = () => app.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.();
  record();                                                          // what was typed just before is a step of its own
  for (const [w, value] of pairs) { w.value = value; w.callback?.(value, app.canvas, w.node ?? node); }
  node.graph.setDirtyCanvas(true, true);
  record();
}

/** The prompt describes 30 s, the clip has 5. */
function length(node) {
  const seconds = widget(node, "seconds"), text = next(node).map(n => from(n, "positive")).find(n => n?.comfyClass === TEXT), prompt = text && widget(text, "prompt");
  const found = seconds && prompt ? compare(prompt.value ?? "", Number(seconds.value)) : null;
  if (!found) return rows.has(node) && row(node).say();
  const fits = found.seconds <= (seconds.options?.max ?? Infinity), all = [`Set ${round(found.seconds)} s`, () => change(node, [seconds, found.seconds]), "Ctrl+Z undoes it."];
  if (!found.shots) return row(node, "magi2_length").say(`The prompt describes ${round(found.seconds)} s.`, ...fits ? [all] : []);
  const which = found.shots > 1 ? `Only shots 1 ${found.shots > 2 ? "to" : "and"} ${found.shots}` : "Only shot 1";
  row(node, "magi2_length").say(`The prompt describes ${round(found.seconds)} s.`,
    [`${which} (${round(found.until)} s)`, () => change(node, [prompt, first(prompt.value, found.shots)], [seconds, found.until]), "Takes the other shots out of the prompt and sets the seconds. Ctrl+Z undoes it."], ...fits ? [all] : []);
}

/** The pictures that are switched on, but not in the prompt. */
function people(node) {
  const prompt = widget(node, "prompt"), references = from(node, "references");
  let text = prompt?.value ?? "", names = [];
  if (prompt && references?.comfyClass === REFERENCES && references.mode !== OFF) for (const input of references.inputs) {
    const picture = from(references, input.name), written = picture && picture.mode !== OFF && named(text, picture.title ?? "");
    if (written) { text = written; names.push(picture.title.split(":")[1].trim()); }
  }
  if (!names.length) return rows.has(node) && row(node).say();
  row(node, "magi2_people").say(`The prompt still describes ${names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0]} in words.`,
    [names.length > 1 ? "Use the pictures" : "Use the picture", () => change(node, [prompt, text]), "Puts ref_1, ref_2 … in place of the descriptions. Ctrl+Z undoes it."]);
}

/** A picture was chosen here: everything between it and the sampler goes on. */
function wake(picture) {
  const found = next(picture).filter(n => n.comfyClass === REFERENCES);
  if (picture.mode !== OFF || !found.length) return;
  for (const node of [picture, ...found, ...found.flatMap(next)]) if (node.mode === OFF) node.mode = 0;
  picture.graph.setDirtyCanvas(true, true);
}

app.registerExtension({
  name: "MAGI2Home.FirstClip",
  setup() {
    setInterval(() => {
      if (document.hidden || app.configuringGraph) return;
      for (const node of app.canvas?.graph?.nodes ?? []) {
        try {
          if (node.comfyClass === LATENT) length(node);
          else if (node.comfyClass === TEXT) people(node);
        } catch (e) { console.warn("MAGI-2 Home:", e); }
      }
    }, 500);
  },
  nodeCreated(node) {
    const image = node.comfyClass === "LoadImage" && node.widgets?.find(w => w.name === "image");
    if (!image) return;
    const { callback } = image;
    let before = image.value;
    const { onConfigure } = node;
    node.onConfigure = function () { const done = onConfigure?.apply(this, arguments); before = image.value; return done; };
    image.callback = function () {
      const done = callback?.apply(this, arguments);
      if (!app.configuringGraph && image.value !== before) wake(node);
      before = image.value;
      return done;
    };
  },
});

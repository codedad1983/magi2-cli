// Helps where people stop on the way to their first clip:
// 'Empty Latent' offers a short first try, and says when the prompt describes another length. A picture chosen in a switched-off 'Load Image' switches the way to 'References' on, and 'Text Encode' offers to write it into the prompt.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { timeAfter } from "./estimate.js";
import { all, change, root } from "./graph.js";
import { beginning, compare, first, named, round } from "./shots.js";
import { Row } from "./row.js";
import { say } from "./words.js";

const LATENT = "MAGI2HomeEmptyLatent", TEXT = "MAGI2HomeTextEncode", REFERENCES = "MAGI2HomeReferences", OFF = 4;
const rows = new WeakMap();
const row = (node, name) => { if (!rows.has(node)) rows.set(node, new Row(node, name)); return rows.get(node); };
const link = (graph, id) => id == null ? null : graph.getLink?.(id) ?? graph.links?.[id];
const wired = (node, name) => node.inputs?.find(i => i.name === name)?.link ?? null;
const from = (node, name) => { const l = link(node.graph, wired(node, name)); return l && node.graph.getNodeById(l.origin_id); };
const next = node => (node.outputs ?? []).flatMap(o => o.links ?? []).map(id => node.graph.getNodeById(link(node.graph, id)?.target_id)).filter(Boolean);
const widget = (node, name) => wired(node, name) == null ? node.widgets?.find(w => w.name === name) : null;
const DONE = "MAGI2Home.FirstClip", WHOLE = "magi2_whole_prompt";        // WHOLE: in the properties of 'Empty Latent', so in the saved workflow too: the whole prompt and its seconds, while the short one stands there
let done = false;                                                    // a clip was made in this browser
try { done = !!localStorage.getItem(DONE); } catch { /* the line comes again next time */ }

/** Nobody has to wait for a long clip to see whether all works. */
function tryFirst(node, prompt, seconds) {
  const was = node.properties?.[WHOLE];
  if (was && prompt.value === was.now && Number(seconds.value) === was.until) {
    row(node, "magi2_length").say(say("Short version."), [say`Back to ${say`${round(was.seconds)} s`}`, () => { delete node.properties[WHOLE]; change(node, [prompt, was.prompt], [seconds, was.seconds]); }, say("Puts the whole prompt back.")]);
    return true;
  }
  const until = done ? null : beginning(prompt.value ?? ""), now = Number(seconds.value);
  if (!until || until > now / 2) return false;
  const time = timeAfter(node);
  row(node, "magi2_length").say(time ? say`${say`${round(now)} s`}: ${time}. For a first try:` : say`${say`${round(now)} s`} take a while. For a first try:`, [say`Only shot 1 (${round(until)} s)`, () => {
    const whole = prompt.value, less = first(whole, 1);
    (node.properties ??= {})[WHOLE] = { prompt: whole, seconds: now, now: less, until };
    change(node, [prompt, less], [seconds, until]);
  }, say("Leaves the other shots out. One press brings them back.")]);
  return true;
}

/** The prompt describes 30 s, the clip has 5. */
function length(node) {
  const seconds = widget(node, "seconds"), text = next(node).map(n => from(n, "positive")).find(n => n?.comfyClass === TEXT), prompt = text && widget(text, "prompt");
  const found = seconds && prompt ? compare(prompt.value ?? "", Number(seconds.value)) : null;
  if (prompt && node.properties?.[WHOLE] && prompt.value !== node.properties[WHOLE].now) delete node.properties[WHOLE];       // another prompt now: the old one must not stay in the file
  if (!found && prompt && seconds && tryFirst(node, prompt, seconds)) return;
  if (!found) return rows.has(node) && row(node).say();
  const fits = found.seconds <= (seconds.options?.max ?? Infinity), all = [say`Set ${say`${round(found.seconds)} s`}`, () => change(node, [seconds, found.seconds]), say("Ctrl+Z undoes it.")];
  if (!found.shots) return row(node, "magi2_length").say(say`The prompt describes ${round(found.seconds)} s.`, ...fits ? [all] : []);
  const until = round(found.until), which = found.shots > 2 ? say`Only shots 1 to ${found.shots} (${until} s)` : found.shots > 1 ? say`Only shots 1 and 2 (${until} s)` : say`Only shot 1 (${until} s)`;
  row(node, "magi2_length").say(say`The prompt describes ${round(found.seconds)} s.`,
    [which, () => change(node, [prompt, first(prompt.value, found.shots)], [seconds, found.until]), `${say("Takes the other shots out of the prompt and sets the seconds.")} ${say("Ctrl+Z undoes it.")}`], ...fits ? [all] : []);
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
  row(node, "magi2_people").say(say`The prompt still describes ${names.length > 1 ? say`${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0]} in words.`,
    [names.length > 1 ? say("Use the pictures") : say("Use the picture"), () => change(node, [prompt, text]), `${say("Puts ref_1, ref_2 … in place of the descriptions.")} ${say("Ctrl+Z undoes it.")}`]);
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
    api.addEventListener("executed", ({ detail }) => {
      if (done || ![...detail?.output?.images ?? [], ...detail?.output?.gifs ?? []].some(f => /\.(mp4|mov|mkv|webm)$/i.test(f.filename)) || !all(root()).some(n => n.comfyClass?.startsWith("MAGI2Home"))) return;
      done = true;
      try { localStorage.setItem(DONE, "1"); } catch { /* see above */ }
    });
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

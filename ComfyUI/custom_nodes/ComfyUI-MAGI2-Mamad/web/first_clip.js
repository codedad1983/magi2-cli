// Helps where people stop on the way to their first clip:
// 'Empty Latent' offers a short first try, and says when the prompt describes another length. A file chosen in a switched-off 'Load Image' or 'Load Audio' switches the way to 'References' or 'Empty Latent' on, and 'Text Encode' offers to write it into the prompt.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { timeAfter } from "./estimate.js";
import { all, change, root } from "./graph.js";
import { beginning, compare, first, named, round } from "./shots.js";
import { Row } from "./row.js";
import { say } from "./words.js";
import { PICTURE } from "./shapes.js";

const FILES = { LoadImage: "image", LoadAudio: "audio" };             // where one chooses a file: node -> its input
const LATENT = "MAGI2HomeEmptyLatent", TEXT = "MAGI2HomeTextEncode", REFERENCES = "MAGI2HomeReferences", OFF = 4;
const LONG = 30;                                                     // seconds in one go: longer clips get stains so far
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

/** 'Idea' writes for as many seconds as stand in it, and the clip has its own. */
function idea(node, seconds, writer) {
  const own = writer?.comfyClass === "MAGI2HomeIdea" && writer.mode !== OFF && !(widget(writer, "scenes")?.value > 1) && widget(writer, "seconds");
  if (!own || Math.abs(own.value - seconds.value) < .05) return false;
  row(node, "magi2_length").say(say`Idea writes for ${round(own.value)} s.`, ...own.value > LONG ? [] : [[say`Set ${say`${round(own.value)} s`}`, () => change(node, [seconds, own.value]), say("Ctrl+Z undoes it.")]],
    [say`Write for ${round(Number(seconds.value))} s`, () => change(writer, [own, Number(seconds.value)]), say("Changes the seconds in Idea.")]);
  return true;
}

/** The prompt describes 30 s, the clip has 5. */
function length(node) {
  const counted = wired(node, "frames") != null || Number(widget(node, "frames")?.value) > 0;                                  // then seconds does not count
  const seconds = counted ? null : widget(node, "seconds"), text = next(node).map(n => from(n, "positive")).find(n => n?.comfyClass === TEXT), prompt = text && widget(text, "prompt");
  const found = seconds && prompt ? compare(prompt.value ?? "", Number(seconds.value)) : null;
  if (prompt && node.properties?.[WHOLE] && prompt.value !== node.properties[WHOLE].now) delete node.properties[WHOLE];       // another prompt now: the old one must not stay in the file
  if (Number(seconds?.value) > LONG) return row(node, "magi2_length").say(say("Over 30 s in one go, clips get stains. For longer films: Scenes or Continue Clip."), [say`Set ${say`${LONG} s`}`, () => change(node, [seconds, LONG]), say("Ctrl+Z undoes it.")]);
  if (!found && prompt && seconds && tryFirst(node, prompt, seconds)) return;
  if (!found) return seconds && idea(node, seconds, text && from(text, "prompt")) || rows.has(node) && row(node).say();
  const fits = found.seconds <= Math.min(seconds.options?.max ?? Infinity, LONG), all = [say`Set ${say`${round(found.seconds)} s`}`, () => change(node, [seconds, found.seconds]), say("Ctrl+Z undoes it.")];
  if (!found.shots) return row(node, "magi2_length").say(say`The prompt describes ${round(found.seconds)} s.`, ...fits ? [all] : []);
  const until = round(found.until), which = found.shots > 2 ? say`Only shots 1 to ${found.shots} (${until} s)` : found.shots > 1 ? say`Only shots 1 and 2 (${until} s)` : say`Only shot 1 (${until} s)`;
  row(node, "magi2_length").say(say`The prompt describes ${round(found.seconds)} s.`,
    [which, () => change(node, [prompt, first(prompt.value, found.shots)], [seconds, found.until]), `${say("Takes the other shots out of the prompt and sets the seconds.")} ${say("Ctrl+Z undoes it.")}`], ...fits ? [all] : []);
}

/** The pictures that are switched on, but not in the prompt. */
function people(node) {
  const prompt = widget(node, "prompt"), references = from(node, "references");
  let text = prompt?.value ?? "", names = [], voice = null;
  if (prompt && references?.comfyClass === REFERENCES && references.mode !== OFF) for (const input of references.inputs) {
    const picture = from(references, input.name), written = picture && picture.mode !== OFF && named(text, picture.title ?? "");
    if (written) { text = written; names.push(picture.title.split(":")[1].trim()); }
    const ref = picture?.comfyClass === "LoadAudio" && picture.mode !== OFF && input.name.split(".").at(-1);
    if (ref && !new RegExp(`\\b${ref}\\b`).test(text)) voice ??= ref;
  }
  if (!names.length && voice) return row(node, "magi2_people").say(say("The prompt doesn't name your voice yet."),
    [say("Add a line for it"), () => change(node, [prompt, `${voice}: the voice. Keep its sound, its pitch and its way of speaking. Leave out the words and the noises.\n\n${prompt.value}`]), `${say`Then write who speaks with it: says with the voice from ${voice}: "…"`} ${say("Ctrl+Z undoes it.")}`]);
  if (!names.length) return rows.has(node) && row(node).say();
  row(node, "magi2_people").say(say`The prompt still describes ${names.length > 1 ? say`${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0]} in words.`,
    [names.length > 1 ? say("Use the pictures") : say("Use the picture"), () => change(node, [prompt, text]), `${say("Puts ref_1, ref_2 … in place of the descriptions.")} ${say("Ctrl+Z undoes it.")}`]);
}

/** One button for each file that can come in here: it opens the file dialog of a switched-off 'Load Image' or 'Load Audio', and switches one that is on off again. For nodes with properties.magi2_files, as in the main workflow. */
const lines = new WeakMap(), LABELS = { "First picture": say("First picture"), "Last picture": say("Last picture"), "Your sound": say("Your sound"), "the voice": say("Voice") };
function files(node) {
  if (!node.properties?.magi2_files) return;
  const holder = node.comfyClass === TEXT ? from(node, "references") : node, loaders = (holder?.inputs ?? []).map(i => from(holder, i.name)).filter(n => FILES[n?.comfyClass]);
  if (!lines.has(node)) lines.set(node, new Row(node, "magi2_files", true));
  lines.get(node).say(loaders.length ? say("Your own:") : null, ...loaders.map(file => {
    const title = file.title.replace(/^\s*ref_\d+\s*:\s*/, ""), name = LABELS[title] ?? title;
    return file.mode === OFF ? [`+ ${name}`, () => file.widgets.find(w => w.type === "button")?.callback?.(), file.comfyClass === "LoadAudio" ? say("Choose a sound.") : say("Choose a picture.")]
      : [`✓ ${name}`, () => sleep(file), say("Leave it out again.")];
  }));
}
/** The other way round: without any file left, 'References' goes off too. */
function sleep(file) {
  file.mode = OFF;
  for (const node of next(file).filter(n => n.comfyClass === REFERENCES)) if (!node.inputs.some(i => { const n = from(node, i.name); return n && n.mode !== OFF; }))
    for (const off of [node, ...next(node).filter(n => n.comfyClass === "MAGI2HomeEncodeReferences")]) off.mode = OFF;
  file.graph.setDirtyCanvas(true, true);
}

/** A file was chosen here: everything between it and the sampler goes on. */
function wake(file) {
  if (file.mode !== OFF) return;
  const found = next(file), references = found.filter(n => n.comfyClass === REFERENCES), latents = found.filter(n => n.comfyClass === LATENT);
  if (!references.length && !latents.length) return;
  for (const node of [file, ...references, ...references.flatMap(next)]) if (node.mode === OFF) node.mode = 0;
  if (file.comfyClass === "LoadImage") for (const node of latents) {    // a first or last picture
    const at = node.inputs.findIndex(i => i.name === "vae"), vae = at >= 0 && node.inputs[at].link == null && node.graph.nodes.find(n => n.type === "VAELoader" && n.mode === 0);
    if (vae) vae.connect(0, node, at);
    const shape = from(node, "first_frame") === file && node.widgets?.find(w => w.name === "shape");
    if (shape && shape.value !== PICTURE) { shape.value = PICTURE; shape.callback?.(PICTURE); }                              // else it would be cut to the shape of the example
  }
  file.graph.setDirtyCanvas(true, true);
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
          if (node.comfyClass === LATENT || node.comfyClass === TEXT) files(node);
        } catch (e) { console.warn("MAGI-2 Home:", e); }
      }
    }, 500);
  },
  nodeCreated(node) {
    const name = FILES[node.comfyClass], image = name && node.widgets?.find(w => w.name === name);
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

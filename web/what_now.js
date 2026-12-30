// Under a node that stopped: what is wrong in one sentence, and buttons that do what the message advises. The whole message stays in messages.js, the list of all in docs/troubleshooting.md.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { above, all, change, find, linked, record, root } from "./graph.js";
import { Row } from "./row.js";

const HELP = "https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/blob/main/docs/troubleshooting.md", VAE = "wan2.2_vae.safetensors";
const UNDO = "Ctrl+Z undoes it.";                                       // of the buttons that repair something: Run is what comes next
const rows = new Map();
let report = null;                                                   // the block for a report on GitHub, comes just before its error: engine/trouble.py

const run = () => app.queuePrompt(0, 1);
const own = (node, name) => linked(node, name) ? null : node.widgets?.find(w => w.name === name);
const near = (node, ...names) => above(node).find(n => names.every(name => own(n, name)));
const to16 = n => Math.max(16, Math.round(n / 16) * 16);
const show = node => {
  app.canvas.centerOnNode?.(node);
  setTimeout(() => { app.canvas.deselectAll?.(); app.canvas.select?.(node); });                   // after the click, which selects the node of the button
};
async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {                                                          // a page over http from another PC may not use the clipboard this way
    const area = Object.assign(document.createElement("textarea"), { value: text });
    document.body.append(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
  app.extensionManager?.toast?.add({ severity: "success", summary: "MAGI-2 Home", detail: "The report is copied. Paste it into an issue on GitHub.", life: 5000 });
}
const loader = () => root().nodes.find(n => n.comfyClass === "MAGI2HomeLoadModel") ?? all(root()).find(n => n.comfyClass === "MAGI2HomeLoadModel");

function size(node, width, height) {
  const at = near(node, "width", "height");
  return at && [`Set ${width}×${height}`, () => change(at, [own(at, "width"), width], [own(at, "height"), height]), UNDO];
}
function seconds(node, s) {
  const at = s > 0 && near(node, "seconds");
  return at && [`Set ${s} s`, () => change(at, [own(at, "seconds"), s]), UNDO];
}
function smaller(node) {
  const at = near(node, "width", "height"), [w, h] = at ? [own(at, "width").value, own(at, "height").value] : [];
  return w * h > 640 * 368 && size(node, to16(w * .8), to16(h * .8));
}
function vae(node, own = false) {                                     // own: the node itself has an open vae. Connects 'Load VAE', and makes one if there is none
  const to = own ? node : above(node).find(n => n.comfyClass?.startsWith("MAGI2Home") && ["first_frame", "last_frame"].some(x => linked(n, x)) && n.inputs.some(i => i.name === "vae" && i.link == null));
  return to && ["Connect Load VAE", () => {
    record();
    let from = to.graph.nodes.find(n => n.type === "VAELoader" && n.mode === 0);
    if (!from) {
      from = globalThis.LiteGraph.createNode("VAELoader");
      from.pos = [to.pos[0], to.pos[1] + to.size[1] + 60];
      to.graph.add(from);
      const w = from.widgets?.[0];
      if (w) w.value = w.options?.values?.find?.(v => v.endsWith(VAE)) ?? VAE;
    }
    from.connect(0, to, to.inputs.findIndex(i => i.name === "vae"));
    record();
  }, UNDO];
}
async function decodeAgain(id, file) {                               // in a new tab: this workflow from the decoding on, with the saved clip in place of the sampler
  await app.loadGraphData(JSON.parse(JSON.stringify(root().serialize())), true, true, "Decode again");
  const to = root().getNodeById(id);
  const from = globalThis.LiteGraph.createNode("MAGI2HomeLoadLatent"), w = from.widgets[0];
  from.pos = [to.pos[0], to.pos[1] + to.size[1] + 60];
  to.graph.add(from);
  if (Array.isArray(w.options?.values) && !w.options.values.includes(file)) w.options.values.unshift(file);
  w.value = file;
  from.connect(0, to, to.inputs.findIndex(i => i.name === "samples"));
  const after = new Set([to]), { graph } = to;
  for (const at of after) for (const l of (at.outputs ?? []).flatMap(o => o.links ?? [])) {
    const next = graph.getNodeById((graph.getLink?.(l) ?? graph.links[l])?.target_id);
    if (next) after.add(next);
  }
  const keep = new Set([...after].flatMap(above));                   // the sampler has other outputs, such as its report: they would compute the clip again
  for (const n of [...graph.nodes]) if (!keep.has(n)) graph.remove(n);
  show(to);
}

/** Each: the message, what to say, and the buttons. A button that does not fit this workflow is left out. */
export const CASES = [
  [/ran out of memory in step (\d+)(?:.*?up to ([\d.]+) s should fit)?/s, m => `The card ran out of memory in step ${m[1]}.`, (node, m) => [seconds(node, Number(m[2])), smaller(node), ["Run again", run, "If another program used the card and is closed now."]]],
  [/needs an NVIDIA card/, () => "ComfyUI finds no NVIDIA card.", () => [["Without a card", () => window.open(HELP.replace("troubleshooting", "without-a-card"), "_blank", "noopener"), "Rent one by the hour"]]],
  [/must be multiples of 16, not (\d+) x (\d+)/, () => "Width and height must be multiples of 16.", (node, m) => [size(node, to16(m[1]), to16(m[2]))]],
  [/ is (\d+) x (\d+), but the clip is .*Both must have the same size/, m => `The picture is ${m[1]}×${m[2]}, the clip is not.`, (node, m) => [size(node, Number(m[1]), Number(m[2]))]],
  [/needs a VAE: add 'Load VAE'/, () => "The picture needs a VAE.", node => [vae(node)]],
  [/This VAE does not fit MAGI-2/, () => "This VAE does not fit.", node => {
    const w = above(node).find(n => n.type === "VAELoader")?.widgets?.[0], right = w?.options?.values?.find?.(v => v.endsWith(VAE));
    return [right && [`Choose ${VAE}`, () => change(node, [w, right]), UNDO]];
  }],
  [/too short for a first and a last frame/, () => "The clip is too short for a first and a last frame.", node => [seconds(node, 5)]],
  [/The clip is not lost\. It was saved as (.+?)\. To decode it later/, () => "Decoding failed. The clip is saved.", (node, m) => [root().nodes.includes(node) && node.comfyClass === "MAGI2HomeDecode" && ["Decode it again", () => decodeAgain(node.id, m[1].split(/[\\/]/).at(-1)), "In a new tab, without computing the clip again."]]],
  [/Press ComfyUI's 'Unload Models'/, () => "The weights file changed.", () => [["Unload and run again", async () => {
    await api.fetchApi("/free", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ unload_models: true, free_memory: true }) });
    run();
  }]]],
  [/Press Download in 'MAGI-2 Home (Small Steps|Refiner)'/, () => "A file is missing. Press Download in this node.", () => []],
  [/Press Download/, () => "A file is missing or incomplete.", () => [loader() && ["Go to Load Model", () => show(loader()), "Download is there."]]],
];

/** What the line says for this message: [text, ...buttons] */
export function advice(node, message, block = null) {
  for (const [what, says, buttons] of CASES) {
    const m = message.match(what);
    if (m) return [says(m), ...buttons(node, m).filter(Boolean)];
  }
  const line = message.trim().split("\n")[0], sentence = line.match(/^.{12,}?[.:!?](?=\s)/)?.[0].replace(/:$/, ".") ?? line, whole = block && ["Copy report", () => copy(block), "For an issue on GitHub. Without prompt, names and folders."];
  return [sentence.length > 110 ? sentence.slice(0, 108).replace(/\s+\S*$/, "") + " …" : sentence, ["Run again", run], ...(whole ? [whole] : [])];
}

function offer(node, [text, ...buttons]) {
  if (!rows.has(node)) rows.set(node, new Row(node, "magi2_what_now"));
  const row = rows.get(node);
  const next = buttons.map(([name, act, title]) => title !== UNDO ? [name, act, title] : [name, () => { act(); row.say("Done.", ["Run", run]); }, title]);
  row.say(text, ...next, ["Help", () => window.open(HELP, "_blank", "noopener"), "All messages and what to do"]);
}
/** Brings a node into view, unless it is there already or somebody is typing. */
function look(node) {
  const { ds, canvas } = app.canvas, box = canvas?.getBoundingClientRect?.();
  if (!box || /^(TEXTAREA|INPUT)$/.test(document.activeElement?.tagName)) return;
  const x = (node.pos[0] + ds.offset[0]) * ds.scale, y = (node.pos[1] + ds.offset[1]) * ds.scale, right = x + node.size[0] * ds.scale, low = y + node.size[1] * ds.scale;
  if (ds.scale >= .6 && x >= 60 && y >= 60 && right <= box.width && low <= box.height) return;
  ds.scale = Math.min(1, Math.max(ds.scale, .8));
  app.canvas.centerOnNode?.(node);
}
/** Before the start, for one node of the answer: [text, ...buttons], or nothing. */
export function refused(node, found) {
  const file = { LoadVideo: "a video", LoadImage: "a picture", LoadAudio: "a sound" }[found.class_type], leaf = v => String(v).split(/[\\/]/).at(-1);
  if (file) return [`Choose ${file} first.`];
  const gone = found.errors.find(x => x.type === "value_not_in_list" && /\.\w{2,12}$/.test(x.extra_info?.received_value));
  if (gone) return [`${leaf(gone.extra_info.received_value)} is not installed.`, ...loader() ? [["Go to Load Model", () => show(loader()), "Download is there."]] : []];
  if (!found.class_type?.startsWith("MAGI2Home")) return null;
  const own = found.errors.find(x => x.type === "custom_validation_failed");
  if (own) return advice(node, own.details.replace(/^\w+ - /, ""));
  const open = found.errors.filter(x => x.type === "required_input_missing").map(x => x.extra_info?.input_name ?? x.details);
  return open.length ? [`Connect ${open.join(" and ")}.`, ...open.includes("vae") ? [vae(node, true)] : []] : null;
}
const clear = () => { for (const row of rows.values()) row.say(); report = null; };
const quietly = work => (...all) => { try { work(...all); } catch (e) { console.warn("MAGI-2 Home:", e); } };

app.registerExtension({
  name: "MAGI2Home.WhatNow",
  setup() {
    api.addEventListener("magi2home.ask", quietly(({ detail }) => report = detail.block ?? null));
    api.addEventListener("execution_start", quietly(clear));
    api.addEventListener("execution_error", quietly(({ detail }) => {
      const other = detail.workflow_id && root().id && detail.workflow_id !== root().id;               // a run of another tab
      const node = !other && detail.node_type?.startsWith("MAGI2Home") && find(detail.node_id);
      if (!node) return;
      offer(node, advice(node, detail.exception_message ?? "", report));
      look(node);
    }));
    const queue = api.queuePrompt;                                   // refused before the start
    api.queuePrompt = async function () {
      quietly(clear)();
      try {
        return await queue.apply(this, arguments);
      } catch (e) {
        quietly(() => {
          if (!all(root()).some(n => n.comfyClass?.startsWith("MAGI2Home"))) return;                  // a workflow without us
          let first;
          for (const [id, found] of Object.entries(e.response?.node_errors ?? {})) {
            const node = find(id), says = node && refused(node, found);
            if (says) { offer(node, says); first ??= node; }
          }
          if (first) look(first);
        })();
        throw e;
      }
    };
  },
});

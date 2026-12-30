// Under a finished clip: go on with it. The example opens in a new tab with the clip and its prompt in it. For every workflow with our nodes, whatever saves the clip.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { Row } from "./row.js";
import { readable } from "./templates.js";

const TEXT = "MAGI2HomeTextEncode", PACK = decodeURIComponent(import.meta.url.match(/\/extensions\/([^/]+)\//)?.[1] ?? "ComfyUI-MAGI2-Mamad");
const NEXT = [                                                      // button, example, its name, whether the clip's own prompt is a good start
  ["Continue it", "continue_lora_8_steps", "Continue a clip", false, "Adds more seconds. You write what happens next."],
  ["Change some seconds", "change_seconds", "Change some seconds of a clip", true, "Makes a part again, the rest stays."],
  ["Improve it", "improve", "Improve a clip, or an area of it", true, "Cleaner detail, or a larger size."],
];
const rows = new WeakMap(), finished = new Map();                    // finished: "workflow node" -> its clips, for when one comes back to this tab
const all = graph => (graph?.nodes ?? []).flatMap(n => [n, ...(n.subgraph ? all(n.subgraph) : [])]);

/** "12", or "5:12" for node 12 in the block 5. In a block, the line stands on the block. */
function find(id) {
  const root = app.rootGraph ?? app.graph, [first] = String(id).split(":");
  return root?.getNodeById?.(first) ?? root?.getNodeById?.(Number(first));
}

/** The prompts that lead to this node, the nearest first. A prompt that comes from a node without a prompt of its own, such as 'Scenes', is not found. */
export function prompts(node) {
  const texts = [], seen = new Set([node]), { graph } = node;
  for (const at of seen) {
    const linked = name => at.inputs?.some(i => i.name === name && i.link != null);
    for (const w of at.widgets ?? []) if (/^(prompt|text|prompts\.prompt_\d+)$/.test(w.name) && typeof w.value === "string" && w.value.trim() && !linked(w.name)) texts.push(w.value);
    for (const input of at.inputs ?? []) {
      const link = input.link == null || input.name === "negative" ? null : graph.getLink?.(input.link) ?? graph.links?.[input.link], from = link && graph.getNodeById(link.origin_id);
      if (from) seen.add(from);
    }
  }
  return texts;
}

async function open(node, files, i, [, example, name, same]) {
  try {
    const answer = await api.fetchApi(`/workflow_templates/${encodeURIComponent(PACK)}/magi2_home_${example}.json`);
    if (!answer.ok) throw new Error(`${example}: ${answer.status}`);
    const next = await answer.json(), file = files[i], texts = prompts(node), into = next.nodes.find(n => n.type === TEXT).widgets_values;
    next.nodes.find(n => n.type === "LoadVideo").widgets_values[0] = `${file.subfolder ? file.subfolder.replaceAll("\\", "/") + "/" : ""}${file.filename} [${file.type}]`;
    into[0] = all(app.rootGraph ?? app.graph).find(n => n.comfyClass === TEXT)?.widgets?.find(w => w.name === "text_encoder")?.value ?? into[0];
    into[1] = same ? (texts.length === files.length ? texts[i] : texts[0]) ?? "" : "";         // never the example's own: it describes another clip
    readable(name);
    await app.loadGraphData(next, true, true, name);
  } catch (e) {
    console.warn("MAGI-2 Home:", e);
    app.extensionManager?.toast?.add({ severity: "warn", summary: "MAGI-2 Home", detail: `The example did not open. It is under Templates: ${name}.`, life: 15000 });
  }
}

function offer(node, files, i = 0) {
  if (!rows.has(node)) rows.set(node, new Row(node, "magi2_go_on"));
  const many = files.length > 1, more = ["Next clip", () => offer(node, files, (i + 1) % files.length), "Choose another clip of this run."];
  rows.get(node).say(many ? `What next with clip ${i + 1} of ${files.length}?` : "What next?", ...NEXT.map(next => [next[0], () => open(node, files, i, next), next[4]]), ...many ? [more] : []);
}

app.registerExtension({
  name: "MAGI2Home.GoOn",
  setup() {
    api.addEventListener("executed", ({ detail }) => {
      const { output, workflow_id } = detail ?? {}, files = [...output?.images ?? [], ...output?.gifs ?? []].filter(f => f.type === "output" && /\.(mp4|mov|mkv|webm)$/i.test(f.filename));
      const root = app.rootGraph ?? app.graph;
      if (!files.length || workflow_id && root.id && workflow_id !== root.id) return;                 // nothing to go on with, or a run of another tab
      const node = find(detail.display_node ?? detail.node);
      if (!node || !all(root).some(n => n.comfyClass?.startsWith("MAGI2Home"))) return;
      finished.set(`${root.id} ${node.id}`, files);
      offer(node, files);
    });
  },
  afterConfigureGraph() {
    const root = app.rootGraph ?? app.graph;
    for (const node of root?.nodes ?? []) if (finished.has(`${root.id} ${node.id}`)) offer(node, finished.get(`${root.id} ${node.id}`));
  },
});

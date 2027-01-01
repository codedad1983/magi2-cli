// Under a finished clip: go on with it. The example opens in a new tab with the clip and its prompt in it. For every workflow with our nodes, whatever saves the clip.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { above, all, find, linked, root } from "./graph.js";
import { Row } from "./row.js";
import { readable } from "./templates.js";
import { say } from "./words.js";

const TEXT = "MAGI2HomeTextEncode", PACK = decodeURIComponent(import.meta.url.match(/\/extensions\/([^/]+)\//)?.[1] ?? "ComfyUI-MAGI2-Mamad");
const NEXT = [                                                      // button, example, its name, whether the clip's own prompt is a good start
  [say("Continue it"), "continue_lora_8_steps", say("Continue a clip"), false, say("Adds more seconds. You write what happens next.")],
  [say("Change some seconds"), "change_seconds", say("Change some seconds of a clip"), true, say("Makes a part again, the rest stays.")],
  [say("Improve it"), "improve", say("Improve a clip, or an area of it"), true, say("Cleaner detail, or a larger size.")],
];
const rows = new WeakMap(), finished = new Map();                    // finished: "workflow node" -> its clips, for when one comes back to this tab

/** The prompts that lead to this node, the nearest first. A prompt that comes from a node without a prompt of its own, such as 'Scenes', is not found. */
export function prompts(node) {
  return above(node).flatMap(at => (at.widgets ?? []).filter(w => /^(prompt|text|prompts\.prompt_\d+)$/.test(w.name) && typeof w.value === "string" && w.value.trim() && !linked(at, w.name)).map(w => w.value));
}

async function open(node, files, i, [, example, name, same]) {
  try {
    const answer = await api.fetchApi(`/workflow_templates/${encodeURIComponent(PACK)}/magi2_home_${example}.json`);
    if (!answer.ok) throw new Error(`${example}: ${answer.status}`);
    const next = await answer.json(), file = files[i], texts = prompts(node), into = next.nodes.find(n => n.type === TEXT).widgets_values;
    next.nodes.find(n => n.type === "LoadVideo").widgets_values[0] = `${file.subfolder ? file.subfolder.replaceAll("\\", "/") + "/" : ""}${file.filename} [${file.type}]`;
    into[0] = all(root()).find(n => n.comfyClass === TEXT)?.widgets?.find(w => w.name === "text_encoder")?.value ?? into[0];
    into[1] = same ? (texts.length === files.length ? texts[i] : texts[0]) ?? "" : "";         // never the example's own: it describes another clip
    readable(name);
    await app.loadGraphData(next, true, true, name);
  } catch (e) {
    console.warn("MAGI-2 Home:", e);
    app.extensionManager?.toast?.add({ severity: "warn", summary: "MAGI-2 Home", detail: say`The example did not open. It is under Templates: ${name}.`, life: 15000 });
  }
}

function offer(node, files, i = 0) {
  if (!rows.has(node)) rows.set(node, new Row(node, "magi2_go_on"));
  const many = files.length > 1, more = [say("Next clip"), () => offer(node, files, (i + 1) % files.length), say("Choose another clip of this run.")];
  rows.get(node).say(many ? say`What next with clip ${i + 1} of ${files.length}?` : say("What next?"), ...NEXT.map(next => [next[0], () => open(node, files, i, next), next[4]]), ...many ? [more] : []);
}

app.registerExtension({
  name: "MAGI2Home.GoOn",
  setup() {
    api.addEventListener("executed", ({ detail }) => {
      const { output, workflow_id } = detail ?? {}, files = [...output?.images ?? [], ...output?.gifs ?? []].filter(f => f.type === "output" && /\.(mp4|mov|mkv|webm)$/i.test(f.filename));
      if (!files.length || workflow_id && root().id && workflow_id !== root().id) return;                 // nothing to go on with, or a run of another tab
      const node = find(detail.display_node ?? detail.node);
      if (!node || !all(root()).some(n => n.comfyClass?.startsWith("MAGI2Home"))) return;
      finished.set(`${root().id} ${node.id}`, files);
      offer(node, files);
    });
  },
  afterConfigureGraph() {
    for (const node of root()?.nodes ?? []) {
      const files = finished.get(`${root().id} ${node.id}`);
      if (files) offer(node, files);
    }
  },
});

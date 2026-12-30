// 'MAGI-2 Home Idea' shows the prompt that it wrote, and one can change it. ComfyUI makes a clip again as soon as an input changes, so the written prompt is sent back only
// if somebody changed it. What it wrote, and for which idea, stays in the node's properties: saved workflows and MP4s bring it along (engine/idea.py, in_workflow).
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NOTE = "magi2_idea", BOX = "prompt";

const show = new Map();                                                // node -> what puts a written prompt into it

// Not with onExecuted: ComfyUI leaves it out if the output is the same as before, but the box may have been emptied since.
api.addEventListener("executed", ({ detail }) => {
  if (!detail?.output?.idea_prompt) return;
  const root = app.rootGraph ?? app.graph, path = String(detail.display_node ?? detail.node).split(":");
  if (detail.workflow_id && root.id && detail.workflow_id !== root.id) return;                       // a run of another tab
  for (const [node, put] of show)
    if (String(node.id) === path.at(-1) && node.graph && (path.length === 1) === (node.graph === root)) put(detail.output);
});

app.registerExtension({
  name: "MAGI2Home.Idea",
  nodeCreated(node) {
    if (node.comfyClass !== "MAGI2HomeIdea") return;
    const box = node.widgets?.find(w => w.name === BOX);
    if (!box) return;
    let ours = false, sent = null;                                     // ours: not the user is writing. sent: the idea and the settings of the last run
    const quietly = work => { const before = ours; ours = true; try { return work(); } finally { ours = before; } };
    const asked = () => JSON.stringify(node.widgets.filter(w => w.name !== BOX && w.type !== "button").map(w => [w.name, w.value]));

    const configure = node.configure;
    node.configure = function () { return quietly(() => configure.apply(this, arguments)); };
    const callback = box.callback;
    box.callback = function () {
      const result = callback?.apply(this, arguments);
      if (!ours) node.properties[NOTE] = { text: "", key: "", ...node.properties[NOTE], asked: asked() };       // changed by hand: it belongs to the idea as it is now
      return result;
    };
    box.serializeValue = () => {
      sent = asked();
      const note = node.properties[NOTE], text = String(box.value ?? "");
      return note && (note.asked !== sent || note.text.trim() === text.trim()) ? "" : text;
    };
    show.set(node, output => {
      const text = output?.idea_prompt?.[0];
      if (typeof text !== "string") return;
      quietly(() => { box.value = text; });
      node.properties[NOTE] = { text, key: output.idea_key?.[0] ?? "", asked: sent ?? asked() };
      node.setDirtyCanvas?.(true, true);
    });
    const removed = node.onRemoved;
    node.onRemoved = function () { show.delete(node); return removed?.apply(this, arguments); };

    const button = node.addWidget("button", "write", null, () => app.queuePrompt(0, 1, [String(node.id)]), { serialize: false });
    button.label = "Write the prompt";
    button.serialize = false;                                          // takes no place among the saved values
    button.tooltip = "Without the clip. Run writes it too.";
  }
});

// 'MAGI-2 Home Idea' shows the prompt that it wrote, and one can change it. ComfyUI makes a clip again as soon as an input changes, so the written prompt is sent back only
// if somebody changed it. Such a text stays when a setting changes. A new idea or the button gives a new one. What it wrote, and for which idea, stays in the node's properties: saved workflows and MP4s bring it along (engine/idea.py, in_workflow).
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { record } from "./graph.js";
import { say } from "./words.js";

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
    const text = () => String(box.value ?? "").trim(), written = () => (node.properties[NOTE]?.text ?? "").trim();
    const field = node.widgets.find(w => w.name === "idea"), idea = () => String(field?.value ?? "").trim();
    const changed = () => {                                            // by hand, and for the idea as it is now. A new idea gets a new prompt
      const about = node.properties[NOTE]?.idea;
      return !!text() && text() !== written() && (about === undefined || about === idea());
    };
    let ours = false;                                                  // the page is setting the values, not a person
    const quietly = work => { const before = ours; ours = true; try { return work(); } finally { ours = before; } };
    let asking = false, given = null;                                  // asking: the button's own run is being sent. given: the text changed by hand that it gave up
    const name = () => { button.label = changed() ? say("Write it anew, without your changes") : say("Write the prompt"); node.setDirtyCanvas?.(true, true); };

    const configure = node.configure;
    node.configure = function () { const result = quietly(() => configure.apply(this, arguments)); given = null; name(); return result; };
    for (const w of [box, field]) {
      const callback = w?.callback;
      if (w) w.callback = function () {
        const result = callback?.apply(this, arguments);
        if (w === box && !ours && text() !== written()) node.properties[NOTE] = { text: "", key: "", ...node.properties[NOTE], idea: idea() };
        name();
        return result;
      };
    }
    box.serializeValue = () => changed() && !asking ? String(box.value) : "";     // "": write it, or take what was written for this idea
    show.set(node, output => {
      const now = output?.idea_prompt?.[0];
      if (typeof now !== "string" || changed() && text() !== given) return;                  // changed while it was being written: it stays
      record();                                                      // Ctrl+Z brings back what stood there
      node.properties[NOTE] = { text: now, key: output.idea_key?.[0] ?? "", idea: idea() };
      quietly(() => { box.value = now; });
      record();
      given = null;
      name();
    });
    const removed = node.onRemoved;
    node.onRemoved = function () { show.delete(node); return removed?.apply(this, arguments); };

    const button = node.addWidget("button", "write", null, async () => {
      given = text();
      asking = true;
      try { await app.queuePrompt(0, 1, [String(node.id)]); } finally { asking = false; }
    }, { serialize: false });
    name();
    button.serialize = false;                                          // takes no place among the saved values
    button.tooltip = say("Without the clip. Run writes it too.");
  }
});

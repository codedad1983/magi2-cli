// 'Continue Clip' and 'Scenes' from a workflow older than 2.8.3 keep the join they had, see continued.js. This says so once, and one press takes the better join.
import { app } from "../../scripts/app.js";
import { change } from "./graph.js";
import { Row } from "./row.js";
import { say } from "./words.js";

const BETTER = { memory_until: .5, match_detail: 1 };

/** The settings that this saved node doesn't know yet, as [widget, better value]. */
export function missing(node, saved, better = BETTER) {
  const kept = (node.widgets ?? []).filter(w => w.serialize !== false);
  return Array.isArray(saved?.widgets_values) ? kept.flatMap((w, at) => w.name in better && saved.widgets_values.length <= at ? [[w, better[w.name]]] : []) : [];
}

app.registerExtension({
  name: "MAGI2Home.BetterJoin",
  nodeCreated(node) {
    if (!["MAGI2HomeContinue", "MAGI2HomeScenes"].includes(node.comfyClass)) return;
    const { onConfigure } = node;
    let row;
    node.onConfigure = function (saved) {
      const result = onConfigure?.apply(this, arguments), pairs = missing(this, saved);
      if (pairs.length || row) setTimeout(() => {                    // after the other extensions have filled in the old values
        if (!this.graph) return;
        const old = pairs.filter(([w, value]) => w.value !== value);
        row ??= new Row(this, "better_join");
        if (!old.length) return row.say("");
        row.say(say("Older workflow: the change from clip to clip stays as it was."), [say("Make the change smoother"), () => { change(this, ...old); row.say(""); }, say("Sets memory_until to 0.5 and match_detail to 1. Ctrl+Z undoes it.")]);
      });
      return result;
    };
  },
});

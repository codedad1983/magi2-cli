// 'Continue Clip', 'Scenes' and 'Decode' from a workflow that was saved before these settings came (2.8.3, decoding 2.8.9): they get the values that give the same clip as then. New nodes begin with 0.5, 1 and auto.
import { app } from "../../scripts/app.js";

const BEFORE = { memory_until: 1, match_detail: 0, together: 0, decoding: "same as before" };

app.registerExtension({
  name: "MAGI2Home.Continued",
  nodeCreated(node) {
    if (!["MAGI2HomeContinue", "MAGI2HomeScenes", "MAGI2HomeDecode"].includes(node.comfyClass)) return;
    const { onConfigure } = node;
    node.onConfigure = function (saved) {
      const result = onConfigure?.apply(this, arguments), kept = (this.widgets ?? []).filter(w => w.serialize !== false);
      kept.forEach((w, at) => { if (w.name in BEFORE && saved?.widgets_values?.length <= at) w.value = BEFORE[w.name]; });
      return result;
    };
  },
});

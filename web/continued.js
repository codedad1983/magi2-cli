// 'Continue Clip' and 'Scenes' from a workflow that was saved before these settings came (2.8.3): they get the values that give the same clip as then. New nodes begin with 0.5 and 1.
import { app } from "../../scripts/app.js";

const BEFORE = { memory_until: 1, match_detail: 0, together: 0 };

app.registerExtension({
  name: "MAGI2Home.Continued",
  nodeCreated(node) {
    if (!["MAGI2HomeContinue", "MAGI2HomeScenes"].includes(node.comfyClass)) return;
    const { onConfigure } = node;
    node.onConfigure = function (saved) {
      const result = onConfigure?.apply(this, arguments), kept = (this.widgets ?? []).filter(w => w.serialize !== false);
      kept.forEach((w, at) => { if (w.name in BEFORE && saved?.widgets_values?.length <= at) w.value = BEFORE[w.name]; });
      return result;
    };
  },
});

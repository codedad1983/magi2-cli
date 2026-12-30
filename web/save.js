// Report the actual size and quality, including the setting selected by fits_discord.
import { app } from "../../scripts/app.js";
import { say } from "./words.js";

app.registerExtension({
  name: "MAGI2Home.SaveClip",
  nodeCreated(node) {
    if (node.comfyClass !== "MAGI2HomeSaveClip") return;
    let summary;
    const executed = node.onExecuted;
    node.onExecuted = function (output) {
      const result = executed?.apply(this, arguments);
      const clips = output?.magi2_saved ?? [];
      summary = clips.length > 1 ? say`${clips.length} clips · last: ${clips.at(-1)}` : clips[0];
      this.setDirtyCanvas?.(true, true);
      return result;
    };
    const draw = node.onDrawForeground;
    node.onDrawForeground = function (ctx) {
      const result = draw?.apply(this, arguments);
      if (summary && !this.flags?.collapsed) {
        ctx.save();
        ctx.fillStyle = "#252525";
        ctx.fillRect(0, this.size[1] + 3, this.size[0], 20);
        ctx.font = "12px sans-serif";
        ctx.textAlign = "center";
        ctx.fillStyle = "#eee";
        ctx.fillText(summary, this.size[0] / 2, this.size[1] + 17, this.size[0] - 8);
        ctx.restore();
      }
      return result;
    };
  }
});

// Report the actual size and quality, including the setting selected by fits_discord.
import { app } from "../../scripts/app.js";
import { caption } from "./caption.js";
import { say } from "./words.js";

app.registerExtension({
  name: "MAGI2Home.SaveClip",
  nodeCreated(node) {
    if (node.comfyClass !== "MAGI2HomeSaveClip") return;
    const executed = node.onExecuted;
    node.onExecuted = function (output) {
      const result = executed?.apply(this, arguments);
      const clips = output?.magi2_saved ?? [];
      caption(this, clips.length > 1 ? say`${clips.length} clips · last: ${clips.at(-1)}` : clips[0]);
      return result;
    };
  }
});

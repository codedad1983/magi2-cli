// 'Continue Clip', 'Scenes', 'Decode' and 'Small Steps' from a workflow that was saved before these settings came (2.8.3, decoding 2.8.9, light 2.9.0): they get the values that give the same clip as then. New nodes begin with 0.5, 1, auto and 0.
import { app } from "../../scripts/app.js";
import { all, root } from "./graph.js";
import { helper } from "./split_prompts.js";

const BEFORE = { memory_until: 1, match_detail: 0, together: 0, decoding: "same as before", clean_cuts: false, light: 0 };

// 'Text Encode' from before 2.9.0: 'convert' is off only if it would change one of the texts in this workflow. Otherwise it stays on auto, for what is pasted later.
const WORD = "image|img|picture|pic|photo|figure|fig|图片|图像|图|video|vid|视频|audio|sound|音频|reference|ref";
const OLD = /(?<![\p{L}\p{N}_.@])@(image|figure|video|audio|ref)_?\d+(?![\p{L}\p{N}_])/giu, NEW = new RegExp(`((?<![A-Za-z0-9_@])@|<|\\[)(${WORD})[ _-]?\\d|[^\\x00-\\x7f]ref_\\d|ref_\\d+[^\\x00-\\x7f]`, "i");
export const converted = text => typeof text === "string" && (helper(text) || NEW.test(text.replace(OLD, "")));
const TEXT = ["MAGI2HomeTextEncode", "MAGI2HomeTextEncodeSeveral"], old = new Set();                                // nodes that were saved without 'convert'
const box = node => node.widgets?.find(w => w.name === "convert");
const settle = (nodes, texts) => { if (texts.some(n => n.widgets?.some(w => converted(w.value)))) for (const n of nodes) box(n).value = "off"; };

app.registerExtension({
  name: "MAGI2Home.Continued",
  afterConfigureGraph() {                                           // the text may stand in another node, or outside a block
    const every = all(root()), nodes = every.filter(n => old.has(n));
    old.clear();
    settle(nodes, every);
  },
  nodeCreated(node) {
    if (TEXT.includes(node.comfyClass) && box(node)) {
      const { onConfigure } = node;
      node.onConfigure = function (saved) {
        const result = onConfigure?.apply(this, arguments), at = this.widgets.filter(w => w.serialize !== false).indexOf(box(this));
        if (saved?.widgets_values?.length <= at) { old.add(this); settle([this], [this]); }
        return result;
      };
    }
    if (!["MAGI2HomeContinue", "MAGI2HomeScenes", "MAGI2HomeDecode", "MAGI2HomeSmallSteps"].includes(node.comfyClass)) return;
    const { onConfigure } = node;
    node.onConfigure = function (saved) {
      const result = onConfigure?.apply(this, arguments), kept = (this.widgets ?? []).filter(w => w.serialize !== false);
      kept.forEach((w, at) => { if (w.name in BEFORE && saved?.widgets_values?.length <= at) w.value = BEFORE[w.name]; });
      return result;
    };
  },
});

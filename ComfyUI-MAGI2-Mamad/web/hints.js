// The grey hints in the empty text boxes of our nodes, in the language of the page. Python writes them in English, HEARD in locales/words.py has the ones that are translated.
import { app } from "../../scripts/app.js";
import { say } from "./words.js";

const translate = node => {
  for (const widget of node.widgets ?? []) for (const place of [widget.element, widget.inputEl, widget.options]) {
    const hint = place?.placeholder;
    if (typeof hint === "string" && hint && say.heard(hint) !== hint) place.placeholder = say.heard(hint);
  }
};

app.registerExtension({
  name: "MAGI2Home.Hints",
  nodeCreated(node) {
    if (!String(node.comfyClass ?? "").startsWith("MAGI2Home")) return;
    translate(node);
    const { onWidgetAdded } = node;                                     // boxes that come later: 'Add prompt'
    if ("onWidgetAdded" in node || node.comfyClass === "MAGI2HomeTextEncodeSeveral") node.onWidgetAdded = function () { const result = onWidgetAdded?.apply(this, arguments); queueMicrotask(() => translate(this)); return result; };
  },
});

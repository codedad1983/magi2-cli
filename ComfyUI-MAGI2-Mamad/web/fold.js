// Shows the few values that everybody needs, and folds the ones marked "advanced" away behind one button: "More settings (14)". Nodes 2.0 has such a button of its own.
// A folded value that was changed stays visible. 'MAGI-2 Home Attention' also hides what the chosen method doesn't use. Values keep their place in the saved workflow and are sent with every run.
import { app } from "../../scripts/app.js";
import { say } from "./words.js";

const USED = {                                                       // of 'Attention', as in engine/layout.py, test_attention.py compares them
  "full": [],
  "mamad 0.7": ["first_step", "last_step", "full_layers"],
  "mamad": ["first_step", "last_step", "full_layers"],
  "sol": ["tau", "tau_noise", "extra_tokens", "first_step", "last_step", "full_layers"],
  "spark": ["keep", "first_step", "last_step", "full_layers"],
  "spark adaptive": ["tau", "tau_noise", "first_step", "last_step", "full_layers"],
  "flash (exact)": ["first_step", "last_step", "full_layers"],
  "sageattention 2 (8-bit)": ["first_step", "last_step", "full_layers"],
  "sageattention 3 (4-bit)": ["first_step", "last_step", "full_layers"],
  "kitchen (8-bit)": ["first_step", "last_step", "full_layers"]
};
const LOW = 58;                                                      // a height that is always too small: Nodes 2.0 grows from there by itself
const setting = id => app.extensionManager?.setting?.get(id) ?? app.ui?.settings?.getSettingValue(id);

const wired = (node, name) => {
  const slot = node.inputs?.findIndex(input => input.widget?.name === name) ?? -1;
  return slot >= 0 && node.isInputConnected(slot);
};
const after = (target, name, then) => {
  const own = target[name];
  target[name] = function () {
    const result = own?.apply(this, arguments);
    then.apply(this, arguments);
    return result;
  };
};

function fold(node) {
  const values = node.widgets?.filter(w => w.options?.advanced);
  if (!values?.length) return;
  const usual = new Map(values.map(w => [w, w.value]));              // the node was just made: these are the defaults
  const also = () => {                                                // a workflow can fold more away: properties.magi2_fold is { name: the value it recommends }
    for (const [name, value] of Object.entries(node.properties?.magi2_fold ?? {})) {
      const w = node.widgets.find(x => x.name === name);
      if (!w) continue;
      usual.set(w, value);
      if (values.includes(w)) continue;
      values.push(w);
      after(w, "callback", () => node.showAdvanced && show());
    }
  };
  const method = node.comfyClass === "MAGI2HomeAttention" ? node.widgets.find(w => w.name === "method") : null;
  if (method?.options) method.options.getOptionLabel = v => v === "mamad" ? "mamad 0.5" : String(v ?? "");          // only shown so: saved workflows keep the name
  const button = node.addWidget("button", "more_settings", null, () => {
    node.showAdvanced = !node.showAdvanced;
    show();
    app.canvas?.bringToFront?.(node);                                // else the node below covers the opened one
    if (node.showAdvanced) app.canvas?.selectNode?.(node);           // else the text lines and boxes of the node below stay visible on it: ComfyUI cuts them off only under a selected node
  }, { serialize: false, canvasOnly: true });
  button.serialize = false;                                          // takes no place among the saved values
  node.showAdvanced ??= false;                                       // saved with the workflow. One without it was saved before there was this button

  const text = node.widgets.some(w => w.type === "customtext" || w.options?.multiline);   // a box to write in takes the height that is left, so the node keeps the saved one
  const high = () => node.computeSize()[1];
  const show = (loaded, saved) => {                                  // loaded: made, or saved before there was this button. saved: loaded with its height, which already holds everything
    const before = high();
    const used = method && !wired(node, "method") ? USED[method.value] : null;      // another node chooses the method: show everything
    const all = !!setting("Comfy.Node.AlwaysShowAdvancedWidgets");
    let folded = 0;
    for (const w of values) {
      const wire = wired(node, w.name), hidden = !!used && !used.includes(w.name) && !wire;
      const away = !hidden && !wire && w.value === usual.get(w);
      const gone = hidden || away && !all && !node.showAdvanced;
      w.hidden = w.visibility ? hidden : gone;
      w.options.advanced = away;                                     // for Nodes 2.0 and the panel at the side
      if (w.visibility) w.visibility.surfaces.canvas = gone ? "never" : "shown";    // for the classic canvas. "advanced" would leave an empty row there
      folded += away;
    }
    button.hidden = all || !folded;
    button.label = node.showAdvanced ? say("▴ Fewer settings") : say`▾ More settings (${folded})`;
    const least = high(), height = saved ? node.size[1] : loaded && !text ? 0 : node.size[1] + least - before;       // whoever made the node higher keeps that
    if (LiteGraph.vueNodesMode ? loaded || method && before !== least : loaded || saved || before !== least)
      node.setSize([node.size[0], LiteGraph.vueNodesMode && !text ? LOW : Math.max(least, height)]);
    node.graph?.setDirtyCanvas(true, true);
  };

  node.magi2Fold = () => show();                                     // for lora_use.js, which fills in values that nobody typed
  for (const w of values) after(w, "callback", () => node.showAdvanced && show());  // else a value would vanish under the mouse
  if (method) after(method, "callback", () => show());
  let filling = false;                                               // copied: ComfyUI fills in one node, and app.configuringGraph says nothing
  const { configure } = node;
  if (configure) node.configure = function () {
    filling = true;
    try { return configure.apply(this, arguments); } finally { filling = false; }
  };
  after(node, "onConnectionsChange", () => show(false, app.configuringGraph || filling));
  after(node, "onConfigure", saved => {                              // loaded, copied or undone
    if (saved?.showAdvanced === undefined) node.showAdvanced = false;
    also();
    show(saved?.showAdvanced === undefined, saved?.showAdvanced !== undefined);
  });
  show(true);
}

app.registerExtension({
  name: "MAGI2Home.Fold",
  nodeCreated(node) {
    if (!node.comfyClass?.startsWith("MAGI2Home")) return;
    try {
      fold(node);
    } catch (e) {
      console.warn("MAGI-2 Home: all settings stay visible.", e);
      for (const w of node.widgets ?? []) {
        w.hidden = false;
        if (w.visibility) w.visibility.surfaces.canvas = "shown";
      }
    }
  }
});

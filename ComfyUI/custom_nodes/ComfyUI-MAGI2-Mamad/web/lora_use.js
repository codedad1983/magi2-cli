// A LoRA can say in its own header how strong it wants to be, such as our sound LoRA: strength_model 0, sound_strength 1. 'Load LoRA' fills that in when somebody chooses the file.
// A value that somebody typed stays, and so does everything in a workflow that was loaded.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { change } from "./graph.js";

const known = new Map();                                             // LoRA -> what it asks for
async function use(name) {
  if (!known.has(name)) {
    try {
      const r = await api.fetchApi(`/magi2_home/lora?name=${encodeURIComponent(name)}`);
      known.set(name, (r.status === 200 && (await r.json()).use) || {});
    } catch {
      return {};
    }
  }
  return known.get(name);
}

app.registerExtension({
  name: "MAGI2Home.LoraUse",
  nodeCreated(node) {
    const file = ["MAGI2HomeLoadLoRA", "MAGI2HomeLoadLoRAModel"].includes(node.comfyClass) && node.widgets?.find(w => w.name === "lora_name");
    if (!file) return;
    const usual = Object.fromEntries(node.widgets.map(w => [w.name, w.value]));              // the node was just made: these are the defaults
    let last = null, loaded = false;                                 // last: the LoRA before this choice
    const look = async () => {
      const name = file.value, [now, before] = [await use(name), last == null ? {} : await use(last)];
      if (file.value !== name) return;                               // another one was chosen meanwhile
      last = name;
      const pairs = [];
      for (const key of new Set([...Object.keys(before), ...Object.keys(now)])) {
        const w = node.widgets.find(x => x.name === key), mine = value => typeof usual[key] === "string" ? String(value) : value;
        if (!w || w.value !== usual[key] && !(key in before && w.value === mine(before[key]))) continue;       // somebody typed it
        const value = key in now ? mine(now[key]) : usual[key];
        if (w.value !== value) pairs.push([w, value]);
      }
      if (!pairs.length) return;
      change(node, ...pairs);
      node.magi2Fold?.();                                            // what is no longer usual comes out of 'More settings'
    };
    const { callback } = file, { onConfigure } = node;
    file.callback = function () { const result = callback?.apply(this, arguments); look(); return result; };
    node.onConfigure = function () { const result = onConfigure?.apply(this, arguments); loaded = true; last = file.value; return result; };
    setTimeout(() => loaded || look());                              // the first LoRA of the list is chosen from the start
  },
});

// ComfyUI shows a pack's example workflows in the order in which the disk lists them. This puts ours into a useful one: "Text to video, start here" first. Those of other packs stay as they are.
import { api } from "../../scripts/api.js";

const ORDER = ["t2v", "first_frame", "guide_audio", "several_prompts", "lora_6_steps", "references", "30_seconds", "time_estimate", "generations", "references_lora_prompts",
  "first_last_frame_lora_6_steps", "attention", "ksampler", "custom_sampler", "with_magi2_comfyui"].map(name => "magi2_home_" + name);
const place = name => (ORDER.indexOf(name) + 1 || ORDER.length + 1);          // a new one comes last

const ask = api.getWorkflowTemplates;
if (ask) api.getWorkflowTemplates = async function () {
  const packs = await ask.apply(this, arguments);
  try {
    for (const [pack, names] of Object.entries(packs))
      if (names.includes(ORDER[0])) packs[pack] = [...names].sort((a, b) => place(a) - place(b));
  } catch (e) {
    console.warn("MAGI-2 Home: the example workflows stay in ComfyUI's order.", e);
  }
  return packs;
};

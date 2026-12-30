// ComfyUI shows a pack's example workflows under their file names, in the order in which the disk lists them. Here ours get names that say what they do, the simplest first.
// The files keep their names, because links to them are out in the world. Those of other packs stay as they are.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NAMES = {                                                     // file name without magi2_home_ -> what ComfyUI shows, which also becomes the name of the open workflow
  main: "Main workflow (start here)",
  t2v: "Text to video, 16 steps",
  quality: "Fast, Good or Best",
  first_frame: "Start with your picture",
  guide_audio: "Video for your sound",
  first_frame_guide_audio: "Your picture speaks your sound",
  continue_lora_8_steps: "Continue a clip",
  change_seconds: "Change some seconds of a clip",
  improve: "Improve a clip, or an area of it",
  bridge: "New seconds between two clips, or a loop",
  join: "Join clips into a film",
  scenes: "Several scenes in a row",
  several_seeds: "Four clips to choose from",
  several_prompts: "Several prompts in one run",
  still_picture: "One still picture",
  lora_8_steps: "Faster, 8 steps",
  idea: "The prompt from one sentence",
  small_steps: "1280x720, 8 steps",
  refiner: "1920x1088 at 25 fps",
  compare: "Compare clips side by side",
  try_values: "One setting, several values",
  first_frame_small_steps: "1280x720, start with your picture",
  references_small_steps: "1280x720, person from your picture",
  tall_small_steps: "720x1280, tall for phones",
  "25_fps": "25 fps, smoother movement",
  "30_seconds": "30 seconds at 1280x720",
  references: "Follow the movement in a video",
  rough_scene: "A rough 3D scene becomes a film",
  voice: "Speak with the voice from your sound",
  references_lora_prompts: "Several pictures in several clips",
  first_last_frame_lora_8_steps: "Start and end with your pictures",
  generations: "Clips with different settings",
  time_estimate: "Know the time before you start",
  attention: "Cheaper attention for long clips",
  ksampler: "With ComfyUI's KSampler",
  custom_sampler: "With ComfyUI's custom sampler",
  with_magi2_comfyui: "With the nodes by Alissonerdx",
};
const PLACE = "/workflow_templates/", FILES = Object.keys(NAMES).map(name => "magi2_home_" + name), shown = file => NAMES[file.slice(11)] ?? file;
const place = file => (FILES.indexOf(file) + 1 || FILES.length + 1);          // a new one comes last, under its file name

const ask = api.getWorkflowTemplates, url = api.apiURL;
const fetched = new Set(), seen = new Set();                        // the names of our examples that were opened here, and the graphs that have their view
let ours;                                                           // the name of our folder in custom_nodes
if (ask && url) {
  api.getWorkflowTemplates = async function () {
    const packs = await ask.apply(this, arguments);
    try {
      for (const [pack, names] of Object.entries(packs))
        if (names.includes("magi2_home_t2v")) packs[ours = pack] = [...names].sort((a, b) => place(a) - place(b)).map(shown);
    } catch (e) {
      console.warn("MAGI-2 Home: the example workflows stay in ComfyUI's order.", e);
    }
    return packs;
  };
  api.apiURL = function (route, ...more) {                          // ComfyUI asks for workflow and picture under the shown name, for the picture without its .jpg
    if (ours && typeof route === "string" && route.startsWith(PLACE + ours + "/")) {
      const [, name, end] = route.slice((PLACE + ours + "/").length).match(/^(.*?)(\.\w+)?$/) ?? [], file = FILES.find(f => shown(f) === name);
      if (file) route = PLACE + ours + "/" + file + (end ?? "");
      if (end === ".json") fetched.add(file ? name : shown(name));
    }
    return url.call(this, route, ...more);
  };
}

/** This example opens at a readable size. */
export const readable = name => fetched.add(name);

/** The part to begin with: the note and the numbered groups from the left, as many as stay readable. */
export function beginning(graph) {
  const box = ({ type, pos, size }) => [pos[0], pos[1] - 30, pos[0] + size[0], pos[1] + size[1], !type];
  const parts = [...graph.nodes.filter(n => n.type === "MarkdownNote"), ...(graph.groups ?? []).filter(g => /^\d/.test(g.title))].map(box).sort((a, b) => a[0] - b[0]);
  let all = null, groups = 0;
  for (const [left, top, right, bottom, group] of parts) {
    const next = all ? [Math.min(all[0], left), Math.min(all[1], top), Math.max(all[2], right), Math.max(all[3], bottom)] : [left, top, right, bottom];
    if (next[2] - next[0] > 1600 && groups) break;                   // at least the first group, or its left part
    all = [next[0], next[1], Math.min(next[2], next[0] + 1600), next[3]];
    if (group) groups++;
  }
  return all;
}

/** ComfyUI opens an example so far away that all of it fits and nothing can be read. */
async function closer() {
  await new Promise(r => setTimeout(r, 400));                        // after ComfyUI's own view
  const { graph, ds, canvas } = app.canvas ?? {}, name = app.extensionManager?.workflow?.activeWorkflow?.filename?.replace(/ \(\d+\)$/, "");
  if (!graph || seen.has(graph.id) || !fetched.has(name)) return;
  seen.add(graph.id);
  const at = beginning(graph), wide = canvas.clientWidth - 90, high = canvas.clientHeight - 130;      // without the menus at the left and on top
  if (!at || wide < 300 || high < 300) return;
  const scale = Math.min(1, wide / (at[2] - at[0]), Math.max(high / (at[3] - at[1]), .6));             // a low window shows the upper part
  if (scale <= ds.scale) return;
  ds.scale = scale;
  ds.offset[0] = 70 / scale - at[0];
  ds.offset[1] = 60 / scale - at[1];
  app.canvas.setDirty(true, true);
}
app.registerExtension?.({ name: "MAGI2Home.Templates", afterConfigureGraph() { closer().catch(e => console.warn("MAGI-2 Home:", e)); } });

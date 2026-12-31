// 'MAGI-2 Home Improve Clip': a button takes a frame of the clip as the picture on which the area is painted, in ComfyUI's own mask editor.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { address, clipAt, kind, linkOf, origin, remember, slotOf, write } from "./clip_source.js";
import { here } from "./graph.js";
import { say } from "./words.js";

const NOTE = "magi2_frame";                                              // in the properties of our 'Load Image': { frame, second, file, node }, what it shows and for whom
const TITLE = "MAGI-2 Home Improve Clip";
const root = () => app.rootGraph ?? app.graph;
const wait = ms => new Promise(done => setTimeout(done, ms));
const toast = detail => app.extensionManager?.toast?.add({ severity: "warn", summary: TITLE, detail, life: 10000 });
const ask = message => app.extensionManager?.dialog?.confirm ? app.extensionManager.dialog.confirm({ title: TITLE, message }) : window.confirm(message);
/** true: change the area that is there, false: a new one, null: neither */
function choose(there, now) {
  const message = say`There is an area at ${there} s. A new one replaces it.`, dialog = app.extensionManager?.dialog;
  return dialog?.confirm ? dialog.confirm({ title: TITLE, message, type: "dirtyClose", confirmLabel: say("Change it"), denyLabel: say`New one at ${now} s` }) : !window.confirm(say`${message} A new one at ${now} s?`);
}
const file = picture => picture.widgets?.find(w => w.name === "image");
const painted = picture => !!picture.properties?.[NOTE] && file(picture)?.value !== picture.properties[NOTE].file;       // the mask editor saves under another name

/** The second at which the clip stands that the page shows in this node, in both looks of the nodes. */
function secondIn(node) {
  const inside = [document.querySelector(`[data-node-id="${CSS.escape(String(node.id))}"]`), node.videoContainer, ...node.widgets?.map(w => w.element) ?? []];
  return inside.map(e => e?.tagName === "VIDEO" ? e : e?.querySelector?.("video")).find(v => v?.readyState > 0)?.currentTime ?? 0;
}

function once(target, good, ms = 30000) {
  return new Promise((done, failed) => {
    const timer = setTimeout(() => failed(new Error("timeout")), ms);
    target.addEventListener(good, () => { clearTimeout(timer); done(); }, { once: true });
    target.addEventListener("error", () => { clearTimeout(timer); failed(new Error("not playable")); }, { once: true });
  });
}

/** One frame of a clip as a PNG, as large as the clip */
async function frameOf(url, second) {
  const video = document.createElement("video");
  video.muted = true;
  video.preload = "auto";
  const there = once(video, "loadeddata");
  video.src = url;
  try {
    await there;
    const at = Math.min(second, Math.max(0, video.duration - .02));
    if (at > 0) {
      const found = once(video, "seeked");
      video.currentTime = at;
      await found;
    }
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    return await new Promise((done, failed) => canvas.toBlob(blob => blob ? done(blob) : failed(new Error("no picture")), "image/png"));
  } finally {
    video.removeAttribute("src");
    video.load();
  }
}

/** What is connected with 'area': { picture: a 'Load Image' } or { other: another node } or {} */
function there(node) {
  const from = origin(node, slotOf(node, "area"), root())?.node;
  if (!from) return {};
  return kind(from) === "LoadImage" ? { picture: from } : { other: from };
}

const connect = (picture, node) => picture.connect(picture.outputs.findIndex(o => o.type === "MASK"), node, slotOf(node, "area"));

async function edit(picture) {
  if (app.canvas.graph !== picture.graph) app.canvas.setGraph?.(picture.graph);
  app.canvas.deselectAll?.();
  app.canvas.selectNode?.(picture, false);
  const ready = () => picture.imgs?.[0]?.naturalWidth || picture.previewMediaType === "image";          // classic nodes, new nodes
  for (let i = 0; i < 50 && !ready(); i++) await wait(100);
  if (!ready()) throw new Error("no picture");
  await wait(50);                                                        // the page takes over what is selected
  await app.extensionManager.command.execute("Comfy.MaskEditor.OpenMaskEditor");
}

export async function paint(node) {
  const { picture: wired, other } = there(node);
  if (wired && !wired.properties?.[NOTE]) return edit(wired);             // a picture that somebody chose
  if (other && !await ask(say("Something else is connected with 'area'. Paint an area instead?"))) return;
  const graph = node.graph, before = wired ?? (graph.nodes ?? graph._nodes).find(n => n.properties?.[NOTE]?.node === String(node.id));      // ours, also when it was taken off
  const clip = clipAt(node, "video", root(), n => app.getNodeOutputs?.(n) ?? app.nodeOutputs?.[n.id]);
  if (!clip) {
    if (before) { if (!wired) connect(before, node); return edit(before); }
    return toast(linkOf(node, slotOf(node, "video")) ? say("The clip isn't there yet. Run the workflow once, or choose a finished clip in 'Load Video'.") : say("Connect 'Load Video' with 'video'."));
  }
  const second = secondIn(clip.node), frame = `${clip.type}/${clip.subfolder}/${clip.filename}@${second.toFixed(3)}`, old = before?.properties[NOTE];
  let keep = old?.frame === frame;
  if (old && !keep && painted(before)) {                                 // at 0 s the workflow was just opened: nobody chose that frame
    keep = !second || await choose(old.second.toFixed(1), second.toFixed(1));
    if (keep == null) return;
  }
  if (keep) {
    if (!wired) { connect(before, node); remember(app); }
    return edit(before);
  }
  let blob;
  try {
    blob = await frameOf(api.apiURL(address(clip)), second);
  } catch {
    return toast(say("The browser can't show this clip. Put a picture of it into 'Load Image', paint there, and connect its MASK with 'area'."));
  }
  const form = new FormData();
  form.append("image", blob, `${clip.filename.replace(/\.\w+$/, "")} ${second.toFixed(2)} s.png`);
  const answer = await api.fetchApi("/upload/image", { method: "POST", body: form });
  if (!answer.ok) return toast(say("ComfyUI couldn't save the picture."));
  const { name, subfolder } = await answer.json(), value = subfolder ? `${subfolder}/${name}` : name;

  graph.beforeChange?.();
  let picture = before;
  if (!picture) {
    picture = window.LiteGraph.createNode("LoadImage");
    const beside = clip.node.graph === graph ? clip.node : null;
    picture.pos = beside ? [beside.pos[0], beside.pos[1] + beside.size[1] + 60] : [node.pos[0] - 380, node.pos[1]];
    graph.add(picture);
    picture.title = "Load Image: the area";
  }
  if (!wired) connect(picture, node);
  const widget = file(picture), options = widget.options?.values;
  if (Array.isArray(options) && !options.includes(value)) options.push(value);
  picture.imgs = undefined;
  picture.properties[NOTE] = { frame, second, file: value, node: String(node.id) };
  write(picture, widget, value, app.canvas);
  graph.afterChange?.();
  graph.setDirtyCanvas?.(true, true);
  remember(app);
  await edit(picture);
}

/** What the button says */
export function caption(node) {
  const { picture } = there(node), second = picture?.properties?.[NOTE]?.second;
  return !picture ? say("Paint the area") : second == null || !painted(picture) ? say("Change the area") : say`Change the area, at ${second.toFixed(1)} s`;
}

const buttons = new Map();

app.registerExtension({
  name: "MAGI2Home.ClipArea",
  nodeCreated(node) {
    if (node.comfyClass !== "MAGI2HomeImprove") return;
    let busy = false;
    const button = node.addWidget("button", "paint", null, async () => {
      if (busy) return;
      busy = true;
      try {
        await paint(node);
      } catch (e) {
        console.warn("[MAGI-2 Home]", e);
        toast(say("The mask editor didn't open. Right-click the new 'Load Image' and choose 'Open in Mask Editor'."));
      } finally {
        busy = false;
      }
    }, { serialize: false });
    button.label = say("Paint the area");
    button.serialize = false;                                            // takes no place among the saved values
    button.tooltip = say("Changes only what you paint. Takes the frame at which the clip stands in 'Load Video'.");
    const folded = node.widgets.findIndex(w => w.name === "more_settings");
    if (folded >= 0) node.widgets.splice(folded, 0, ...node.widgets.splice(node.widgets.indexOf(button), 1));      // above 'More settings'
    buttons.set(node, button);
    const { onAdded, onRemoved } = node;
    node.onAdded = function () { buttons.set(node, button); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { buttons.delete(node); return onRemoved?.apply(this, arguments); };
  },
  setup() {
    setInterval(() => {
      for (const [node, button] of here(buttons)) {
        const text = caption(node);
        if (text && text !== button.label) { button.label = text; node.setDirtyCanvas?.(true, true); }
      }
    }, 500);
  }
});

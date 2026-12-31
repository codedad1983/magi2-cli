// A block (subgraph) with our nodes inside also shows outside what they show: the line about time and missing files, and the download. For ours in subgraphs/ and for any that the user makes.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { offBlock, onBlock } from "./download.js";
import { installQuick, QUICK } from "./estimate.js";

const all = graph => (graph?.nodes ?? []).flatMap(n => [n, ...(n.subgraph ? all(n.subgraph) : [])]);
const known = new WeakSet();

/** The sampler's moving picture outside: ComfyUI loses it when the block is copied, because the nodes inside get new numbers. */
function showPreview(block) {
  const samplers = block.subgraph.nodes.filter(n => QUICK.has(n.comfyClass)), shown = block.serialize().properties?.previewExposures;
  if (!shown || !block._hydratePreviewExposures || shown.every(x => block.subgraph.getNodeById(x.sourceNodeId))) return;
  const name = "$$canvas-image-preview";
  block.properties.previewExposures = [...shown.filter(x => block.subgraph.getNodeById(x.sourceNodeId)), ...samplers.map(n => ({ name, sourceNodeId: String(n.id), sourcePreviewName: name }))];
  block._hydratePreviewExposures();
}

const films = new Map();                                             // block -> { img, widget, url }
/** The classic look shows no pictures from inside a block: here they are a field of the block, until the run ends. */
function film({ detail }) {
  if (globalThis.LiteGraph?.vueNodesMode || !detail?.blob) return;
  let graph = app.rootGraph ?? app.graph, node;
  const around = [];
  for (const id of String(detail.displayNodeId ?? "").split(":")) {
    if (node) around.push(node);
    node = graph?.getNodeById?.(id);
    graph = node?.subgraph;
  }
  if (!QUICK.has(node?.comfyClass)) return;
  for (const block of around) {
    let f = films.get(block);
    if (!f) {
      const img = Object.assign(document.createElement("img"), { alt: "" });
      Object.assign(img.style, { width: "100%", height: "100%", objectFit: "contain" });
      const high = () => img.naturalWidth ? Math.round((block.size[0] - 20) * Math.min(1.2, img.naturalHeight / img.naturalWidth)) : 200;
      const widget = block.addDOMWidget("magi2_film", "magi2_home_film", img, { getMinHeight: high, getMaxHeight: high, hideOnZoom: false, serialize: false });
      widget.serialize = false;
      films.set(block, f = { img, widget, before: block.size[1] });
      img.onload = () => {
        const least = block.computeSize()[1];
        if (films.has(block) && block.size[1] < least) block.setSize([block.size[0], least]);
      };
    }
    URL.revokeObjectURL(f.url);
    f.img.src = f.url = URL.createObjectURL(detail.blob);
  }
}

function endFilms() {
  for (const [block, { img, widget, url, before }] of films) {
    block.removeWidget(widget);
    img.remove();
    URL.revokeObjectURL(url);
    block.setSize([block.size[0], Math.max(before, block.computeSize()[1])]);
  }
  films.clear();
}

function dress(block) {
  if (!block.subgraph || !block.graph) return;
  const kinds = all(block.subgraph).map(n => n.comfyClass);
  if (!kinds.some(k => k?.startsWith("MAGI2Home"))) return;
  if (kinds.filter(k => QUICK.has(k)).length === 1) installQuick(block);         // one sampler: the line is about that one
  showPreview(block);
  onBlock(block);
  if (known.has(block)) return;
  known.add(block);
  const { onRemoved, onAdded } = block;
  block.onRemoved = function () { offBlock(block); return onRemoved?.apply(this, arguments); };
  block.onAdded = function () { const result = onAdded?.apply(this, arguments); later(); return result; };
}

let waiting;
/** Once, after ComfyUI has finished building. */
function later() {
  clearTimeout(waiting);
  waiting = setTimeout(() => {
    if (app.configuringGraph) return later();
    for (const node of all(app.rootGraph ?? app.graph)) {
      try {
        dress(node);
      } catch (e) {
        console.warn("MAGI-2 Home: this block shows less outside.", e);
      }
    }
  }, 50);
}

app.registerExtension({
  name: "MAGI2Home.Blocks",
  nodeCreated(node) { if (node.subgraph) later(); },
  afterConfigureGraph: later,
  setup() {
    app.canvas?.canvas?.addEventListener("litegraph:set-graph", later);          // back from inside a block, where something may have changed
    api.addEventListener("b_preview_with_metadata", film);
    for (const end of ["execution_success", "execution_error", "execution_interrupted"]) api.addEventListener(end, endFilms);
    api.addEventListener("status", ({ detail }) => { if (detail?.exec_info?.queue_remaining === 0) endFilms(); });       // a run that ended with ComfyUI itself never says so
  },
});

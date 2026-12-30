// Which file a clip input stands for, for the pages of 'Change Seconds' and 'Improve Clip'. It knows nothing about the page itself.

export const kind = node => node?.comfyClass ?? node?.type;
const all = links => links?.values ? [...links.values()] : Object.values(links ?? {});
const CLIP = /\.(mp4|webm|mov|mkv|m4v|avi|ogv)$/i;
const SAVES = /^(SaveVideo|PreviewVideo|MAGI2HomeSaveClip)$/;

export const slotOf = (node, name) => (node.inputs ?? []).findIndex(i => i.name === name);

export function linkOf(node, slot) {
  const id = node.inputs?.[slot]?.link, links = node.graph?.links;
  return id == null ? null : links?.get?.(id) ?? links?.[id] ?? all(links).find(l => l.id === id) ?? null;
}

/** The node that stands for this subgraph, somewhere in the workflow. */
function outside(graph, root) {
  for (const node of root?.nodes ?? root?._nodes ?? []) {
    if (!node.subgraph) continue;
    if (node.subgraph === graph) return node;
    const deeper = outside(graph, node.subgraph);
    if (deeper) return deeper;
  }
  return null;
}

/** The node and output that an input is connected with. Reroutes and the edge of a subgraph are passed. */
export function origin(node, slot, root, depth = 0) {
  const link = depth < 50 && linkOf(node, slot);
  if (!link) return null;
  if (String(link.origin_id) === "-10") {
    const block = outside(node.graph, root), slot = block ? slotOf(block, node.graph.inputs?.[link.origin_slot]?.name) : -1;
    return slot < 0 ? null : origin(block, slot, root, depth + 1);
  }
  const from = node.graph.getNodeById(link.origin_id);
  if (!from) return null;
  return kind(from) === "Reroute" ? origin(from, 0, root, depth + 1) : { node: from, slot: link.origin_slot };
}

/** "folder/clip.mp4 [output]" -> { filename, subfolder, type } */
export function file(name) {
  const [, path, type] = String(name).match(/^(.*?)(?: \[(input|output|temp)\])?$/s), at = path.replaceAll("\\", "/").lastIndexOf("/");
  return { filename: path.slice(at + 1), subfolder: at < 0 ? "" : path.slice(0, at), type: type ?? "input" };
}

/** The clips that a node showed after a run. shown: node -> what ComfyUI keeps of its output */
const results = (node, shown) => Object.values(shown(node) ?? {}).flat().filter(x => x && typeof x === "object" && CLIP.test(x.filename ?? ""));

/** { filename, subfolder, type, node } of the clip at this input, or null while nobody knows it: a clip that is made in the same run and was not saved yet. */
export function clipAt(node, name, root, shown = () => null) {
  const from = origin(node, slotOf(node, name), root);
  if (!from) return null;
  if (kind(from.node) === "LoadVideo") {
    const value = from.node.widgets?.find(w => w.name === "file")?.value;
    return value ? { ...file(value), node: from.node } : null;
  }
  const seen = new Set(), next = [from.node];                           // the clip itself, or what 'Save Video' behind it made of the same frames
  while (next.length && seen.size < 20) {
    const one = next.shift();
    if (seen.has(one)) continue;
    seen.add(one);
    const [clip] = one === from.node || SAVES.test(kind(one)) ? results(one, shown) : [];
    if (clip) return { filename: clip.filename, subfolder: clip.subfolder ?? "", type: clip.type ?? "output", node: one };
    if (one !== from.node && kind(one) !== "CreateVideo") continue;
    for (const link of all(one.graph?.links)) if (String(link.origin_id) === String(one.id) && (one !== from.node || link.origin_slot === from.slot)) {
      const to = one.graph.getNodeById(link.target_id);
      if (to && (SAVES.test(kind(to)) || kind(to) === "CreateVideo")) next.push(to);
    }
  }
  return null;
}

export const address = ({ filename, subfolder, type }) => `/view?${new URLSearchParams({ filename, subfolder, type })}`;

/** Writes a value into a node as if it was typed there. */
export function write(node, widget, value, canvas) {
  if (widget.setValue) widget.setValue(value, { node, canvas });
  else { widget.value = value; widget.callback?.(value, canvas, node); }
}

/** One step for Undo. */
export function remember(app) {
  const tracker = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
  tracker?.captureCanvasState ? tracker.captureCanvasState() : tracker?.checkState?.();
}

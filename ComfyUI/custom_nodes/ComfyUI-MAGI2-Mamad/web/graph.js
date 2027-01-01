// Small helpers for lines and buttons that act on the workflow: go_on.js, what_now.js.
import { app } from "../../scripts/app.js";

export const root = () => app.rootGraph ?? app.graph;
export const all = graph => (graph?.nodes ?? []).flatMap(n => [n, ...(n.subgraph ? all(n.subgraph) : [])]);
export const linked = (node, name) => !!node.inputs?.some(i => i.name === name && i.link != null);

/** Those of a list of ours, node -> something, that are in the open workflow. ComfyUI says nothing to the nodes of a workflow when another one is opened, and keeps them: without this, we would go on working for them. */
export const here = list => {
  if (!list.size) return [];
  const now = new Set(all(root()));
  return [...list].filter(one => now.has(Array.isArray(one) ? one[0] : one));
};

/** The node of an event: "12", or "5:12" for node 12 in the block 5. outside: the block itself, because a line in it would not be seen. */
export function find(id, outside = true) {
  let graph = root(), node;
  for (const part of String(id).split(":")) {
    node = graph?.getNodeById?.(part) ?? graph?.getNodeById?.(Number(part));
    if (outside) return node;
    graph = node?.subgraph;
  }
  return node;
}

/** The way back: "5:12" for node 12 in the block 5, or nothing if the node isn't in the open workflow. */
export function path(node, graph = root(), up = []) {
  for (const n of graph?.nodes ?? []) {
    if (n === node) return [...up, n.id].join(":");
    const deeper = n.subgraph && path(node, n.subgraph, [...up, n.id]);
    if (deeper) return deeper;
  }
}

/** This node and everything that leads to it, the nearest first. Without what is connected to an input called negative. */
export function above(node) {
  const seen = new Set([node]), { graph } = node;
  for (const at of seen) for (const input of at.inputs ?? []) {
    const link = input.link == null || input.name === "negative" ? null : graph.getLink?.(input.link) ?? graph.links?.[input.link], from = link && graph.getNodeById(link.origin_id);
    if (from) seen.add(from);
  }
  return [...seen];
}

/** Whether a node is on the screen as a whole, and large enough to be read. */
export function inView(node) {
  const { ds, canvas } = app.canvas ?? {}, box = canvas?.getBoundingClientRect?.();
  if (!box) return true;
  const x = (node.pos[0] + ds.offset[0]) * ds.scale, y = (node.pos[1] + ds.offset[1]) * ds.scale;
  return ds.scale >= .5 && x >= 0 && y >= 0 && x + node.size[0] * ds.scale <= box.width && y + Math.min(node.size[1], 300) * ds.scale <= box.height;
}

/** Sets values as one step for Ctrl+Z. pairs: [widget, value] */
export function change(node, ...pairs) {
  record();                                                          // what was typed just before is a step of its own
  for (const [w, value] of pairs) { w.value = value; w.callback?.(value, app.canvas, w.node ?? node); }
  node.graph?.setDirtyCanvas?.(true, true);
  record();
}
export const record = () => app.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.();

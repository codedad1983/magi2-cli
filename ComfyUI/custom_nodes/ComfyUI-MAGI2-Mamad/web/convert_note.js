// What convert.js needs around the calculation, without a page: whose nodes to ask ComfyUI for, and the note that says what is different.
import { known, types } from "./convert_core.js";

/** Names for object_info. */
export function needs(flow, table) {
  const made = Object.values(table.nodes).flatMap(n => n.to ?? []).map(t => t.type), other = types(flow).map(n => n.type).filter(t => t && !known(table, t) && !/^[\da-f]{8}-/.test(t));      // a subgraph has a number like this
  return [...new Set([...made, ...Object.values(table.shared ?? {}).map(s => s.type), ...other])];
}

/** The text of the note. got: what convert() gives, say: the page's translation. */
export function note(got, defs, say) {
  const quoted = v => typeof v === "string" ? `\`${v}\`` : v, short = type => (defs[type]?.display_name ?? type).replace(/^MAGI-2 (Home|Mamad) /, "");
  const lines = [], add = (title, text) => { const line = `- *${title}*: ${text}`; if (!lines.includes(line)) lines.push(line); };
  for (const { title, to } of got.changed) if (to.length > 1) add(title, say("now {0}", to.map(short).join(" + ")));
  for (const { title, text, value } of got.lines) add(title, say(text, ...[value ?? []].flat().map(quoted)));
  return [say("{0} nodes of {1} are now ours. The original workflow stays open in its own tab.", got.changed.length, got.pack),
    ...lines.length ? ["", say("**What is different:**"), ...lines] : [],
    ...got.kept.length ? ["", say("**Without counterpart, muted:** {0}", [...new Set(got.kept.map(k => k.title))].join(", "))] : [],
    "", say("Files are missing? Press *Download* in *Load Model*.")].join("\n");
}

/** Puts it above the workflow. */
export function withNote(flow, title, text) {
  const at = [...flow.nodes.map(n => n.pos), ...(flow.groups ?? []).map(g => g.bounding)].filter(Boolean).map(p => [Number(p[0]), Number(p[1])]);
  if (!at.length) return flow;
  const high = Math.min(700, 80 + 18 * text.split("\n").reduce((n, line) => n + 1 + Math.floor(line.length / 95), 0)), id = flow.last_node_id = (flow.last_node_id ?? 0) + 1;
  flow.nodes.push({ id, type: "MarkdownNote", title, pos: [Math.min(...at.map(p => p[0])), Math.min(...at.map(p => p[1])) - high - 80], size: [760, high], flags: {}, order: 0, mode: 0, inputs: [], outputs: [], properties: {}, widgets_values: [text], color: "#432", bgcolor: "#653" });
  return flow;
}

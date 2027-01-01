// A workflow made for another MAGI-2 pack, opened by somebody who has only ours: one button turns its nodes, values and wires into ours, in a new tab. The calculation: convert_core.js, the tables: convert_format.md.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { choose, convert, known, types } from "./convert_core.js";
import { needs, note, withNote } from "./convert_note.js";
import { root } from "./graph.js";
import { notice } from "./messages.js";
import { readable } from "./templates.js";
import { say } from "./words.js";

const NAME = say("Now with our nodes");
const TABLES = ["convert_alisson.json", "convert_darkshark.json"];
let tables;
const load = () => tables ??= Promise.all(TABLES.map(async file => {
  const answer = await fetch(new URL(`./${file}`, import.meta.url), { cache: "no-cache" });
  return answer.ok ? answer.json() : null;
})).then(all => all.filter(Boolean)).catch(e => { tables = null; throw e; });
const quietly = e => console.warn("MAGI-2 Home:", e), here = type => !!globalThis.LiteGraph?.registered_node_types?.[type];

/** The nodes of other packs that this page doesn't know and ours can replace. */
async function missing(flow) {
  const unknown = types(flow).filter(n => n.type && !here(n.type));
  if (!unknown.length) return [];
  const table = choose(unknown, await load());
  return table ? unknown.filter(n => known(table, n.type)?.to) : [];
}

async function definitions(names) {
  const all = await Promise.all(names.map(async name => {
    const answer = await api.fetchApi(`/object_info/${encodeURIComponent(name)}`);
    return answer.ok ? answer.json() : {};
  }));
  return Object.assign({}, ...all);
}

/** flow: a saved workflow, or a prompt for the API. */
export async function change(flow, name) {
  try {
    const all = await load(), table = choose(types(flow), all);
    if (!types(flow).some(n => table && known(table, n.type)?.to)) return notice(say("There are no nodes of other MAGI-2 packs in this workflow."), "info");
    const defs = await definitions(needs(flow, table)), got = convert(flow, all, defs), title = `${name || "MAGI-2"} (Mamad)`, text = note(got, defs, say);
    readable(title);
    delete got.flow.id;                                              // another workflow than the one that stays open
    if (Array.isArray(got.flow.nodes)) await app.loadGraphData(withNote(got.flow, NAME, text), true, true, title);
    else {
      await app.loadApiJson(got.flow, title);
      const { title: name, pos, size, widgets_values } = withNote({ nodes: root().nodes.map(n => ({ pos: n.pos })) }, NAME, text).nodes.at(-1), box = globalThis.LiteGraph.createNode("MarkdownNote");
      Object.assign(box, { title: name, pos, size });
      root().add(box);
      box.widgets[0].value = widgets_values[0];
    }
    notice(say`${got.changed.length} nodes are now ours. The note above the workflow says what is different.`, "info");
  } catch (e) {
    quietly(e);
    notice(say`The workflow could not be changed: ${e.message}`, "warn");
  }
}

const open = () => app.extensionManager?.workflow?.activeWorkflow?.filename?.replace(/\.\w{3,4}$/, "") ?? "";
const prompts = new Map();                                           // graph -> the prompt for the API that it was made from: ComfyUI drops the wires and values of nodes that it doesn't know
const flowOf = graph => prompts.get(graph.id) ?? graph.serialize();
async function offer(flow, act) {
  const some = await missing(flow);
  if (some.length) notice(say`${some.length} nodes of this workflow belong to another MAGI-2 pack. Ours can take their place.`, "info", [say("Use MAGI-2 Mamad's nodes"), act]);
}

let reading = false;                                                 // a prompt for the API is being read
const offered = new Map();                                           // graph -> when: ComfyUI loads it again with every change of tab and every Ctrl+Z
app.registerExtension({
  name: "MAGI2Home.Convert",
  commands: [{ id: "MAGI2Home.Convert", label: say("MAGI-2: use our nodes in this workflow"), icon: "pi pi-sync", function: () => change(flowOf(root()), open()) }],
  menuCommands: [{ path: ["MAGI-2"], commands: ["MAGI2Home.Convert"] }],
  setup() {
    const { loadApiJson } = app;
    if (loadApiJson) app.loadApiJson = async function (prompt) {
      const flow = structuredClone(prompt);
      reading = true;
      try { return await loadApiJson.apply(this, arguments); } finally {
        reading = false;
        const { id } = root();
        missing(flow).then(some => {
          if (!some.length) return;
          prompts.set(id, flow);
          return offer(flow, () => change(flow, open()));
        }).catch(quietly);
      }
    };
  },
  afterConfigureGraph() {
    const graph = root();
    if (reading || !graph?.nodes?.length || Date.now() - (offered.get(graph.id) ?? 0) < 120000) return;
    const flow = flowOf(graph);
    if (types(flow).every(n => here(n.type))) return;
    offered.set(graph.id, Date.now());
    offer(flow, () => change(flow, open())).catch(quietly);
  },
});

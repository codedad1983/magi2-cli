// While one types a prompt: @ offers the references that are connected, with their pictures, and puts in the name that the prompt needs, such as ref_2.
// Also here: the JSON of Sand.ai's prompt helper gets past ComfyUI's {this|that}, which would take its braces away.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { above, all, root } from "./graph.js";
import { helper } from "./split_prompts.js";
import { say } from "./words.js";

const ONE = "MAGI2HomeReference", MANY = "MAGI2HomeReferences", WIRE = "references", OFF = [2, 4];                       // muted, bypassed
const KIND = { image: /\.(png|jpe?g|webp|gif|bmp|tiff?|avif)$/i, video: /\.(mp4|mov|mkv|webm|avi|m4v)$/i, audio: /\.(wav|mp3|flac|ogg|m4a|opus|aac)$/i };

/** The node behind an input, also outside a block and through a Reroute. */
function source(node, input) {
  const { graph } = node, link = input?.link == null ? null : graph?.getLink?.(input.link) ?? graph?.links?.[input.link];
  if (!link) return null;
  const from = graph.getNodeById(link.origin_id);
  if (from) return OFF.includes(from.mode) ? null : from.type === "Reroute" ? source(from, from.inputs?.[0]) : from;
  const block = all(root()).find(n => n.subgraph === graph);
  return block ? source(block, block.inputs?.[link.origin_slot]) : null;
}

/** The references of a node of ours, in the order of their names: [{ n, from }] */
export function listed(node, seen = new Set()) {
  if (!node || seen.has(node)) return [];
  seen.add(node);
  const input = name => node.inputs?.find(i => i.name === name), before = listed(source(node, input(WIRE)), seen), last = list => Math.max(0, ...list.map(r => r.n));
  if (node.comfyClass === MANY) {
    const own = (node.inputs ?? []).map(i => ({ n: Number(/^refs\.ref_(\d+)$/.exec(i.name)?.[1]), from: source(node, i) })).filter(r => r.n && r.from).sort((a, b) => a.n - b.n), first = last(own);
    return [...own, ...before.map((r, i) => ({ ...r, n: first + i + 1 }))];
  }
  if (node.comfyClass !== ONE) return before;
  const [image, video, audio] = ["image", "video", "audio"].map(name => source(node, input(name)));                  // a sound beside a video is the video's
  for (const from of [image, video, video ? null : audio]) if (from) before.push({ n: last(before) + 1, from });
  return before;
}

/** The references that a prompt in this node can name: those of the node, of the nodes that its text goes to, or the only ones there are. */
export function connected(node) {
  const after = [node], input = n => n.inputs?.find(i => i.name === WIRE);
  for (const at of after) {
    const from = source(at, input(at));
    if (from) return listed(from);
    for (const id of (at.outputs ?? []).filter(o => o.type === "STRING").flatMap(o => o.links ?? [])) {
      const link = at.graph?.getLink?.(id) ?? at.graph?.links?.[id], next = link && at.graph.getNodeById(link.target_id);
      if (next && !after.includes(next)) after.push(next);
    }
  }
  const every = all(root()).filter(n => [ONE, MANY].includes(n.comfyClass) && !OFF.includes(n.mode)), ends = every.filter(n => !every.some(m => source(m, input(m)) === n));
  return ends.length === 1 ? listed(ends[0]) : [];
}

/** What to show for a reference: its file, and its kind. */
export function shown(from) {
  for (const node of above(from)) for (const w of node.widgets ?? []) {
    const [, path, type] = /^(.*?)(?: \[(input|output|temp)\])?$/s.exec(typeof w.value === "string" ? w.value : ""), kind = Object.keys(KIND).find(k => KIND[k].test(path));
    if (!kind) continue;
    const parts = path.replaceAll("\\", "/").split("/"), filename = parts.pop();
    return { kind, filename, url: api.apiURL(`/view?${new URLSearchParams({ filename, subfolder: parts.join("/"), type: type ?? "input", ...kind === "image" ? { preview: "webp;50" } : {} })}`) };
  }
  return { kind: "", filename: from.title ?? "", url: from.imgs?.[0]?.src ?? "" };
}

/** The @ before the cursor: [where it begins, what was typed after it], or null. Not in an e-mail address. */
export function typed(text, cursor) {
  const m = /(^|[^A-Za-z0-9_.@])@([A-Za-z]{0,9}_?\d{0,3})$/.exec(text.slice(0, cursor));
  return m && [cursor - m[2].length - 1, m[2].toLowerCase()];
}
const WORDS = { image: ["image", "picture", "figure"], video: ["video"], audio: ["audio", "sound"] };
/** @2 and @ref_2: the second of all. @image2: the second picture. of: which one of its kind it is. */
export function fits(ref, what) {
  const [, word, number] = /^([a-z]*)_?(\d*)$/.exec(what), all = "ref".startsWith(word), kind = !all && (WORDS[ref.kind] ?? []).some(w => w.startsWith(word));
  return all || kind ? String(kind ? ref.of : ref.n).startsWith(number) : !number && ref.filename.toLowerCase().startsWith(word);
}

const box = document.createElement("div");
box.style.cssText = "position:fixed;z-index:10000;display:none;max-height:260px;min-width:200px;max-width:340px;overflow:auto;padding:4px;border:1px solid var(--border-color,#555);border-radius:7px;background:var(--comfy-menu-bg,#2b2b2b);color:var(--input-text,#ddd);font:12px system-ui;box-shadow:0 4px 16px #0008";
box.setAttribute("role", "listbox");
let area = null, rows = [], at = 0, begin = 0;

const close = () => { area = null; rows = []; box.style.display = "none"; box.replaceChildren(); };
function choose(ref) {
  const field = area, name = `ref_${ref.n}`;
  close();
  field.focus();
  field.setSelectionRange(begin, field.selectionStart);
  if (document.execCommand?.("insertText", false, name)) return;                // Ctrl+Z takes it back
  field.setRangeText(name, field.selectionStart, field.selectionEnd, "end");
  field.dispatchEvent(new Event("input", { bubbles: true }));
}
function mark(i) {
  at = (i + rows.length) % rows.length;
  [...box.children].forEach((row, k) => { row.style.background = k === at ? "var(--primary-background,#0b8ce9)" : "none"; row.ariaSelected = String(k === at); });
  box.children[at].scrollIntoView?.({ block: "nearest" });
}
function row(ref, i) {
  const line = document.createElement("div"), picture = document.createElement(ref.kind === "video" ? "video" : ref.url && ref.kind !== "audio" ? "img" : "span"), words = document.createElement("span"), name = document.createElement("b");
  line.style.cssText = "display:flex;align-items:center;gap:8px;padding:3px 6px;border-radius:5px;cursor:pointer";
  picture.style.cssText = "flex:none;width:40px;height:40px;border-radius:4px;object-fit:cover;background:#0004;font:20px/40px system-ui;text-align:center";
  if (picture.tagName === "SPAN") picture.textContent = ref.kind === "audio" ? "♪" : "";
  else Object.assign(picture, { src: ref.url, muted: true, preload: "metadata", alt: "" });
  words.style.cssText = "overflow:hidden;text-overflow:ellipsis;white-space:nowrap";
  name.textContent = `ref_${ref.n}`;
  words.append(name, `  ${ref.filename}`);
  line.setAttribute("role", "option");
  line.append(picture, words);
  line.onpointerdown = e => { e.preventDefault(); e.stopPropagation(); choose(ref); };      // the text box keeps the cursor
  line.onpointermove = () => { if (at !== i) mark(i); };
  return line;
}

/** The node that a text box of the page belongs to, in the classic look and in Nodes 2.0. */
function owner(field) {
  const graph = app.canvas?.graph, id = field.closest?.("[data-node-id]")?.dataset.nodeId;
  return (id != null && (graph?.getNodeById?.(id) ?? graph?.getNodeById?.(Number(id)))) || graph?.nodes?.find(n => n.widgets?.some(w => w.element === field || w.element?.contains?.(field))) || null;
}

function look(field) {
  const found = field.selectionStart === field.selectionEnd && typed(field.value, field.selectionStart), node = found && owner(field);
  if (!node) return close();
  const count = {}, refs = connected(node).map(r => ({ ...r, ...shown(r.from) })).map(r => ({ ...r, of: count[r.kind] = (count[r.kind] ?? 0) + 1 })).filter(r => fits(r, found[1]));
  if (!refs.length) return close();
  [area, rows, begin] = [field, refs, found[0]];
  box.replaceChildren(...refs.map(row));
  box.ariaLabel = say("References");
  if (!box.isConnected) document.body.append(box);
  box.style.display = "block";
  const place = field.getBoundingClientRect(), high = box.offsetHeight, below = place.bottom + 4;
  box.style.left = `${Math.max(4, Math.min(place.left, innerWidth - box.offsetWidth - 4))}px`;
  box.style.top = `${below + high <= innerHeight ? below : Math.max(4, place.top - high - 4)}px`;
  mark(0);
}

app.registerExtension({
  name: "MAGI2Home.Mention",
  setup() {
    document.addEventListener("input", e => { if (e.target?.tagName === "TEXTAREA" && !e.isComposing) look(e.target); }, true);
    window.addEventListener("keydown", e => {
      if (!area || e.target !== area || e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return;
      const press = { ArrowDown: () => mark(at + 1), ArrowUp: () => mark(at - 1), Enter: () => choose(rows[at]), Tab: () => choose(rows[at]), Escape: close }[e.key];
      if (!press) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      press();
    }, true);
    document.addEventListener("focusout", e => { if (e.target === area) close(); }, true);
    for (const name of ["wheel", "pointerdown"]) document.addEventListener(name, e => { if (area && e.target !== area && !box.contains(e.target)) close(); }, { capture: true, passive: true });
  },
  nodeCreated(node) {
    const convert = node.widgets?.find(w => w.name === "convert");
    if (!convert || !/^MAGI2HomeTextEncode/.test(node.comfyClass ?? "")) return;
    for (const w of node.widgets) {
      const { serializeValue } = w;
      if (w.dynamicPrompts && serializeValue) w.serializeValue = function () { return convert.value === "auto" && typeof w.value === "string" && helper(w.value) ? w.value : serializeValue.apply(this, arguments); };
    }
  },
});

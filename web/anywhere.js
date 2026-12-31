// Files that stay in their folder, also on another drive: their full path is pasted once, then they stand in the lists. engine/anywhere.py keeps them. Opened from the right-click menu of the nodes that load files,
// from 'Load Model' when files are missing, and from the menu MAGI-2.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { all, change, linked, root } from "./graph.js";
import { say } from "./words.js";

const LISTS = {                                                      // kind of file -> the inputs that choose one
  experts: ["experts"], trunk: ["trunk"], loras: ["lora_name"], text_encoders: ["text_encoder"], vae: ["vae_name"], refiner: ["refiner"], latent_upscale_models: ["upscaler"],
};
const INPUTS = Object.values(LISTS).flat();
const TITLE = say("Files from another folder");
const STYLE = `
.m2a { box-sizing: border-box; width: min(640px, 94vw); max-height: 86vh; overflow: auto; padding: 18px 20px; border: 1px solid var(--border-color, #555); border-radius: 10px; color: var(--input-text, #ddd); background: var(--comfy-menu-bg, #2a2a2a); font: 14px/1.45 Inter, Arial, sans-serif; margin: auto; }
.m2a::backdrop { background: #0008; }
.m2a * { box-sizing: border-box; }
.m2a h3 { margin: 0 0 6px; font-size: 17px; }
.m2a p { margin: 6px 0; overflow-wrap: anywhere; white-space: pre-line; }
.m2a .soft { opacity: .72; font-size: 12px; }
.m2a .bad { color: color-mix(in srgb, #f44 60%, var(--input-text, #ddd)); }
.m2a textarea { width: 100%; height: 62px; margin: 6px 0; padding: 8px; resize: vertical; color: inherit; background: var(--comfy-input-bg, #222); border: 1px solid var(--border-color, #555); border-radius: 6px; font: 13px/1.4 ui-monospace, Consolas, monospace; }
.m2a button { font: inherit; font-size: 13px; color: inherit; background: var(--comfy-input-bg, #222); border: 1px solid var(--border-color, #555); border-radius: 6px; padding: 6px 12px; cursor: pointer; }
.m2a button.main { color: #fff; background: var(--primary-background, #0b8ce9); border-color: transparent; }
.m2a button:disabled { opacity: .55; cursor: default; }
.m2a .line { display: flex; gap: 8px; justify-content: flex-end; }
.m2a .file { display: flex; gap: 10px; align-items: center; padding: 6px 0; border-top: 1px solid var(--border-color, #555); }
.m2a .file div { flex: 1; min-width: 0; overflow-wrap: anywhere; }
`;
const el = (tag, props = {}, ...inside) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...inside.filter(x => x != null));
  return e;
};
const system = globalThis.navigator?.userAgentData?.platform ?? globalThis.navigator?.platform ?? "", windows = /^win/i.test(system);
const HOW = windows ? say("In Explorer, hold Shift, right-click the file and choose Copy as path.") : /^mac/i.test(system) ? say("In Finder, right-click the file, hold Option and choose Copy as Pathname.") : "";
const STATE = { gone: say("Not there now. It comes back when its drive does."), waiting: say("Its drive has not answered yet.") };

async function call(body) {
  try {
    const r = await api.fetchApi("/magi2_home/anywhere", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    return r.status === 404 ? { error: say("Restart ComfyUI: these nodes were updated.") } : await r.json();
  } catch {
    return { error: say("ComfyUI does not answer. If its window is closed, start it again, then reload this page (F5).") };
  }
}

/** The node from which this was opened takes the new file, if only one fits. */
export function choose(node, added) {
  const inside = [node, ...(node?.subgraph ? all(node.subgraph) : [])].filter(Boolean);
  for (const [kind, names] of Object.entries(LISTS)) {
    const some = added.filter(x => x.kind === kind), of = inside.filter(n => n.widgets?.some(w => names.includes(w.name)));
    if (some.length !== 1 || of.length !== 1) continue;
    const w = of[0].widgets.find(w => names.includes(w.name));
    if (!linked(of[0], w.name) && w.value !== some[0].name) change(of[0], [w, some[0].name]);
  }
}

export function addFiles(node = null) {
  const box = el("textarea", { placeholder: windows ? "D:\\AI\\magi2_1-2-4bit.safetensors" : "/data/magi2_1-2-4bit.safetensors", spellcheck: false, ariaLabel: say("Full path") });
  const said = el("div"), list = el("div"), add = el("button", { className: "main", textContent: say("Add") }), close = el("button", { textContent: say("Close") });
  const dialog = el("dialog", { className: "m2a", ariaLabel: TITLE }, el("style", { textContent: STYLE }), el("h3", { textContent: TITLE }),
    el("p", { textContent: say("Paste the full path of a file, or of a folder with files for MAGI-2. They stay where they are and stand in the lists from now on. Several: one per line.") }),
    HOW ? el("p", { className: "soft", textContent: HOW }) : null, box, el("div", { className: "line" }, close, add), said, list);

  const show = files => list.replaceChildren(...(files.length ? [el("p", { className: "soft", textContent: say("Added so far") }), ...files.map(f => el("div", { className: "file" },
    el("div", {}, f.name, el("div", { className: "soft", textContent: `${say(f.says)} · ${f.path}` }), f.state ? el("div", { className: "bad", textContent: STATE[f.state] }) : null),
    el("button", { textContent: say("Remove"), title: say("Takes it out of the lists. The file stays."), onclick: () => send({ remove: { kind: f.kind, name: f.name } }) })))] : []));

  async function send(body) {
    add.disabled = true;
    if (body.add) said.replaceChildren(el("p", { textContent: say("Looking") }));
    const a = await call(body);
    add.disabled = false;
    if (a.files) show(a.files);
    said.replaceChildren(...(a.added ?? []).map(x => el("p", { className: x.problem ? "bad" : "", textContent: (x.new ? say`✓ ${x.name} (${say(x.says)})` : say`✓ ${x.name} (${say(x.says)}) was in the list already`) + (x.problem ? "\n" + x.problem : "") })),
      ...[a.error, ...(a.errors ?? [])].filter(Boolean).map(text => el("p", { className: "bad", textContent: text })));
    if (body.add ? !a.added?.length : !body.remove) return;
    if (body.add && !a.errors?.length) box.value = "";
    await app.refreshComboInNodes?.();
    if (body.add) choose(node, a.added);
  }
  add.onclick = () => box.value.trim() ? send({ add: box.value }) : box.focus();
  close.onclick = () => dialog.close();
  box.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); add.onclick(); } });
  for (const event of ["keydown", "keyup", "paste", "copy", "cut", "drop"]) dialog.addEventListener(event, e => e.stopPropagation());                 // not ComfyUI's shortcuts
  dialog.addEventListener("close", () => dialog.remove());
  document.body.append(dialog);
  dialog.showModal();
  box.focus();
  send({});
  return dialog;
}

const loads = node => node.comfyClass?.startsWith("MAGI2Home") || all(root()).some(n => n.comfyClass?.startsWith("MAGI2Home"));                      // ComfyUI's own loaders only beside our nodes
app.registerExtension({
  name: "MAGI2Home.Anywhere",
  commands: [{ id: "MAGI2Home.Anywhere", label: say("MAGI-2: files from another folder"), icon: "pi pi-folder-open", function: () => addFiles() }],
  menuCommands: [{ path: ["MAGI-2"], commands: ["MAGI2Home.Anywhere"] }],
  nodeCreated(node) {
    if (!(node.comfyClass?.startsWith("MAGI2Home") || node.comfyClass === "VAELoader") || !node.widgets?.some(w => INPUTS.includes(w.name))) return;
    const { getExtraMenuOptions } = node;
    node.getExtraMenuOptions = function (canvas, options) {
      const result = getExtraMenuOptions?.apply(this, arguments);
      if (loads(this)) options.push({ content: TITLE, callback: () => addFiles(this) });
      return result;
    };
  },
});

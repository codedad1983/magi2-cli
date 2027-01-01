// One quiet line in 'Load Model' when a new version of these nodes is out. A click shows what it brings, and Update installs it: engine/updates.py does the work. If ComfyUI Manager made the folder, a button opens the Manager instead.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { el, Panel } from "./download.js";
import { say } from "./words.js";

const TYPE = "MAGI2HomeLoadModel", SETTING = "MAGI2Home.NewVersions", HIDDEN = "MAGI2Home.NotNow";
const PAGE = "https://mamad8c.github.io/ComfyUI-MAGI2-Mamad/changelog.html";
const STYLE = `
.m2d.m2u { border: 0; padding: 0 10px 4px; }
.m2u .line { justify-self: start; border: 0; background: none; padding: 2px 0; color: var(--soft); }
.m2u .list { display: grid; gap: 3px; max-height: 260px; overflow-y: auto; padding: 8px 10px; border-radius: 4px; background: var(--field); overscroll-behavior: contain; }
.m2u .list b:not(:first-child) { margin-top: 8px; }
.m2u .list ul { margin: 0; padding-left: 16px; list-style: disc; }
.m2u .list li { margin: 2px 0; overflow-wrap: anywhere; }
.m2u .row { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
.m2u .row a { margin-left: auto; color: var(--soft); text-decoration: underline; }
.m2d.m2u button.main { font-size: inherit; padding: 5px 14px; }
`;

const panels = new Map();                                            // node -> its panel
let answer = null, open = false, busy = false, updating = false, problem = null, asking = null;

const wanted = () => (app.extensionManager?.setting?.get(SETTING) ?? app.ui?.settings?.getSettingValue(SETTING)) !== false;
const hidden = () => { try { return localStorage.getItem(HIDDEN); } catch { return null; } };

async function call(path) {
  try {
    const r = await api.fetchApi("/magi2_home/" + path, { method: "POST" });
    return r.ok ? await r.json() : null;
  } catch {
    return null;
  }
}

/** The server reads the changelog once an hour at most. */
function look(wait = 1000) {
  clearTimeout(asking);
  asking = setTimeout(async () => {
    if (!panels.size || busy || updating) return;
    if (wanted()) {
      const a = await call("updates");
      if (a && !busy && !updating) answer = a;                       // no answer: what is known stays
    }
    draw();
  }, wait);
}

async function update() {
  updating = true;
  problem = null;
  draw();
  const a = await call("update");
  updating = false;
  if (a && !a.error) { answer = a; open = false; }
  problem = a ? a.error : say("ComfyUI does not answer. If its window is closed, start it again, then reload this page (F5).");
  draw();
}

async function openManager() {
  try {
    await app.extensionManager.command.execute("Comfy.OpenManagerDialog");
    problem = null;
  } catch {                                                          // a ComfyUI without this command
    problem = say("Press Manager at the top right of ComfyUI, search for MAGI2-Mamad, press Update, then restart ComfyUI.");
    draw();
  }
}

function notNow() {
  try { localStorage.setItem(HIDDEN, answer.news[0].version); } catch { /* hidden until the page is loaded again */ }
  answer = { ...answer, news: [] };
  open = false;
  problem = null;
  draw();
}

function content() {
  const { news = [], installed, manager } = answer ?? {};
  if (busy || !wanted()) return null;
  if (!news.length || news[0].version === hidden()) return installed ? [el("p", { textContent: say("Installed. Restart ComfyUI.") })] : null;
  const line = el("button", { className: "line", textContent: `${open ? "▴" : "▾"} ${say`${news[0].version} is out`}`, onclick: () => { open = !open; draw(); } });
  line.setAttribute("aria-expanded", open);
  if (!open) return [line];
  const list = el("div", { className: "list", tabIndex: 0 }, ...news.flatMap(v => [
    el("b", { textContent: v.version }),
    ...v.parts.flatMap(p => [p.name ? el("div", { className: "soft", textContent: p.name }) : null, el("ul", {}, ...p.lines.map(t => el("li", { textContent: t })))]),
  ]).filter(Boolean));
  list.addEventListener("wheel", e => { if (!e.ctrlKey && !e.metaKey && list.scrollHeight > list.clientHeight) e.stopPropagation(); });       // else the graph zooms
  return [
    line,
    list,
    problem || manager ? el("p", { textContent: problem ?? manager }) : null,
    el("div", { className: "row" },
      manager ? el("button", { className: "main", textContent: say("Open the Manager"), onclick: openManager }) : el("button", { className: "main", textContent: updating ? say("Updating") : say("Update"), disabled: updating, onclick: update }),
      el("button", { textContent: say("Not now"), disabled: updating, onclick: notNow }),
      el("a", { textContent: say("Full changelog"), href: PAGE, target: "_blank", rel: "noopener" })),
  ];
}

function draw() {
  for (const panel of panels.values()) {
    try {
      const top = panel.root.querySelector(".list")?.scrollTop;
      panel.show(content());
      if (top) panel.root.querySelector(".list")?.scrollTo(0, top);
    } catch (e) {
      console.warn("MAGI-2 Home: the line about a new version failed.", e);
    }
  }
}

app.registerExtension({
  name: "MAGI2Home.Updates",
  settings: [{ id: SETTING, category: ["MAGI-2 Home", say("Updates"), "New versions"], name: say("Say when a new version is out"), type: "boolean", defaultValue: true, onChange: () => look() }],
  nodeCreated(node) {
    if (node.comfyClass !== TYPE) return;
    const panel = new Panel(node, "magi2_updates", "m2d m2u"), { onAdded, onRemoved } = node;
    panel.box.append(el("style", { textContent: STYLE }));
    panels.set(node, panel);
    node.onAdded = function () { panels.set(node, panel); look(); return onAdded?.apply(this, arguments); };
    node.onRemoved = function () { panels.delete(node); return onRemoved?.apply(this, arguments); };
    look();
  },
  setup() {
    api.addEventListener("reconnected", () => { problem = null; look(); });
    api.addEventListener("status", ({ detail }) => {                 // nothing while a clip runs
      const now = (detail?.exec_info?.queue_remaining ?? 0) > 0;
      if (now === busy) return;
      busy = now;
      busy ? draw() : look();
    });
    setInterval(look, 15 * 60 * 1000);
  },
});

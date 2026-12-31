// While a clip is made: 'Take it now' ends it after the running step and keeps what is there. Afterwards, 'Make the full clip' goes on from the finished steps. engine/early.py does the work.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { find } from "./graph.js";
import { Row } from "./row.js";
import { say } from "./words.js";

const EVENT = "magi2_home_take_now", ENDPOINT = "/magi2_home/take_now", STYLE = "font:12px system-ui;height:24px;padding:0 9px;border-radius:5px;white-space:nowrap;border:1px solid var(--border-color,#555);color:inherit;background:var(--comfy-input-bg,#252525);";
const rows = new Map();                                              // node id -> { ...what the server said, row, node }

function button(text, title, onclick) {
  const b = Object.assign(document.createElement("button"), { type: "button", textContent: text, title, disabled: !onclick, onclick: onclick ?? null });
  b.style.cssText = STYLE + (onclick ? "cursor:pointer" : "opacity:.55;cursor:default");
  return b;
}
const line = text => Object.assign(document.createElement("span"), { textContent: text });

async function take(run) {
  const before = run.state, set = state => { run.state = state; draw(run); };
  if (before !== "running") return;
  set("taking");
  try {
    const answer = await api.fetchApi(ENDPOINT, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ run_id: run.run_id }) });
    if (!answer.ok && run.state === "taking") set("over");           // it was finished in that moment
  } catch {
    if (run.state === "taking") set("running");
  }
}

/** The same Run once more, with its seed. The extra input changes nothing in the clip: without it, ComfyUI would show the short one again. */
async function full(run) {
  try {
    const { prompt_id } = run, kept = (await (await api.fetchApi(`/history/${prompt_id}`)).json())[prompt_id]?.prompt;
    const job = kept ?? (await (await api.fetchApi("/queue")).json()).queue_running?.find(item => item[1] === prompt_id);
    const output = job && structuredClone(job[2]), node = output?.[String(run.node_id).split(".")[0]];
    if (!node) throw new Error("this Run is no longer in ComfyUI's history");
    node.inputs.make_in_full = run.run_id;
    for (const one of Object.values(output)) if (one.class_type === "MAGI2HomeScenes") Object.assign(one.inputs, { run: "scene again", scene: 0 });
    await api.queuePrompt(0, { output, workflow: job[3]?.extra_pnginfo?.workflow });
    run.state = "over";
    draw(run);
  } catch (e) {
    console.warn("MAGI-2 Home:", e);
    app.extensionManager?.toast?.add({ severity: "warn", summary: "MAGI-2 Home", detail: say("Press Run with the same seed and settings: the clip goes on from the finished steps."), life: 15000 });
  }
}

function draw(run) {
  if (run.state === run.drawn) return;                               // the button stays the same one: a new one under the mouse would swallow the click
  run.drawn = run.state;
  const { row, state } = run, close = () => { run.state = "over"; draw(run); };
  row.box.replaceChildren(...state === "running" ? [button(say("Take it now"), say("Ends the clip after the current step and keeps what is there. You can still make the full clip afterwards."), () => take(run))]
    : state === "taking" ? [button(say("Ends after this step…"), "")]
    : state === "taken" ? [line(say`Ended after step ${run.step} of ${run.steps}.`), button(say("Make the full clip"), run.kept ? say("Goes on from the finished steps, with the same seed.") : say("Starts again, with the same seed."), () => full(run)), button("×", say("Close"), close)] : []);
  row.show(state !== "over");
  const { widgets } = run.node, picture = widgets?.findIndex(w => w.name?.startsWith("$$")) ?? -1, own = widgets?.indexOf(row.widget) ?? -1;
  if (picture >= 0 && own > picture) widgets.splice(picture, 0, ...widgets.splice(own, 1));       // above ComfyUI's preview
}

function hear(said) {
  const node = said?.node_id == null ? null : find(said.node_id), id = String(said?.node_id);
  let run = rows.get(id);
  if (run && run.node !== node) { run.row.show(false); rows.delete(id); run = null; }              // another workflow is open now
  if (!node || !run && said.state === "over") return;
  if (!run) rows.set(id, run = { node, row: new Row(node, "magi2_take_now") });
  if (run.run_id === said.run_id && run.state === "taking" && said.state === "running") return;    // a click that the server hasn't heard yet
  Object.assign(run, said);
  draw(run);
}

app.registerExtension({
  name: "MAGI2Home.TakeNow",
  setup() {
    const safe = f => e => { try { f(e); } catch (error) { console.warn("MAGI-2 Home: 'Take it now' doesn't work here.", error); } };       // must never disturb a run
    const clear = these => { for (const run of rows.values()) if (these.includes(run.state)) { run.state = "over"; draw(run); } };
    api.addEventListener(EVENT, safe(({ detail }) => hear(detail)));
    api.addEventListener("execution_start", safe(() => clear(["running", "taking", "taken"])));
    for (const name of ["execution_error", "execution_interrupted"]) api.addEventListener(name, safe(() => clear(["running", "taking"])));
  },
});

// The time left in the browser tab, then "Finished" or "Stopped" until the page is looked at again. By choice a soft tone and a notification.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { say } from "./words.js";

const TAB = "MAGI2Home.TimeInTab", TONE = "MAGI2Home.Tone", NOTE = "MAGI2Home.Notification", LAST = "MAGI2Home.OnlyTheLast", OVER = "MAGI2Home.LongerThan";
const COUNTS = ["MAGI2HomeSampler", "MAGI2HomeKSampler", "MAGI2HomeKSamplerAdvanced", "MAGI2HomeGeneration", "MAGI2HomeGenerationAdvanced", "MAGI2HomeGenerationCustom", "MAGI2HomeRunTogether", "MAGI2HomeRefiner"];
const setting = id => app.extensionManager?.setting?.get(id) ?? app.ui?.settings?.getSettingValue(id);
const now = () => performance.now() / 1000;
const looking = () => !document.hidden && document.hasFocus();
const toast = detail => app.extensionManager?.toast?.add({ severity: "warn", summary: "MAGI-2 Home", detail, life: 15000 });

export function clock(s) {                                            // 2:40, 1:02:05
  s = Math.max(0, Math.round(s));
  const two = n => String(n).padStart(2, "0"), h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60;
  return h ? `${h}:${two(m)}:${two(s % 60)}` : `${m}:${two(s % 60)}`;
}

// The seconds left of one node. seconds: of each step by calculation, rounds: how often all of them are made. Without them, only the pace counts.
export class Countdown {
  constructor(node, seconds, rounds = 1) {
    this.node = node;
    this.seconds = seconds?.length && seconds.every(s => s >= 0) && seconds.some(s => s > 0) ? seconds : null;
    this.rounds = Math.max(1, rounds || 1);
    this.once = this.seconds?.reduce((a, b) => a + b, 0) ?? 0;
    this.end = null;                                                  // when it will be done
  }
  #work(part) {                                                       // seconds by calculation until this part of the whole
    if (!this.seconds) return part;
    const at = Math.min(part, 1) * this.rounds, whole = Math.min(Math.floor(at), this.rounds - 1), step = (at - whole) * this.seconds.length;
    return whole * this.once + this.seconds.reduce((sum, s, i) => sum + s * Math.min(1, Math.max(0, step - i)), 0);
  }
  progress(value, max, t) {
    if (!(max > 0)) return;
    const work = this.#work(value / max), all = this.#work(1);
    if (!this.from || work < this.from.work) this.from = { work, t }; // a clip that goes on after a cancel doesn't begin at 0
    const took = t - this.from.t, made = work - this.from.work;
    if (!this.seconds && (took < 5 || made < .03)) return;
    const trust = this.seconds ? .15 * all : 0;                       // the calculation counts less with every step
    const left = (all - work) * (took + trust) / (made + trust);
    if (this.end == null || Math.abs(t + left - this.end) > Math.max(1.5, .03 * left)) this.end = t + left;      // steady: no jumps back and forth
  }
  left(t) {
    return this.end != null ? Math.max(0, this.end - t) : this.seconds ? this.once * this.rounds : null;
  }
}

// Words in front of the title. ComfyUI goes on writing its own title behind them.
const tab = {
  words: "",
  put(words) {
    const title = document.title, old = this.words;
    this.words = words;
    const next = words + (old && title.includes(old) ? title.replace(old, () => "") : title);
    if (next !== title) document.title = next;
  },
  watch() {
    new MutationObserver(() => {
      if (this.words && !document.title.includes(this.words)) document.title = this.words + document.title;
    }).observe(document.head, { childList: true, subtree: true, characterData: true });
  },
};

let sound;
function tone(good = true) {
  try {
    sound ??= new AudioContext();
    sound.resume();
    const start = sound.currentTime + .05;
    (good ? [523.25, 783.99] : [392, 293.66]).forEach((pitch, i) => {  // up: finished. Down: stopped
      const wave = sound.createOscillator(), loud = sound.createGain(), t = start + i * .16;
      wave.frequency.value = pitch;
      loud.gain.setValueAtTime(0, t);
      loud.gain.linearRampToValueAtTime(.09, t + .02);
      loud.gain.exponentialRampToValueAtTime(.0001, t + .7);
      wave.connect(loud).connect(sound.destination);
      wave.start(t);
      wave.stop(t + .75);
    });
  } catch (e) {
    console.warn("MAGI-2 Home: no tone.", e);
  }
}

function notify(title, body) {
  try {
    const note = new Notification(title, { body, tag: "magi2-home", icon: new URL("./icon.svg", import.meta.url).href });
    note.onclick = () => { window.focus(); note.close(); };
  } catch (e) {
    console.warn("MAGI-2 Home: no notification.", e);                 // on Android, pages may not show any
  }
}

async function allow() {
  if (!window.isSecureContext || !("Notification" in window)) return toast(say("This browser shows notifications only if ComfyUI is opened at localhost or over https."));
  if (await Notification.requestPermission() !== "granted") toast(say("The browser blocks notifications of this page. Allow them in its settings for this page."));
}

const FINISHED = `${say("Finished")} · `, STOPPED = `${say("Stopped")} · `;
let run = null, count = null, waiting = 0, batch = null, ready = false;

/** The seconds left of the node that runs, or null. For web/live.js. */
export const timeLeft = () => count?.left(now()) ?? null;

function draw() {
  const left = count?.left(now());
  if (left != null && setting(TAB) !== false) tab.put(`${say`${clock(left)} left`} · `);
  else if (tab.words && ![FINISHED, STOPPED].includes(tab.words)) tab.put("");
}

function kind(id) {                                                   // the class of a node, also inside subgraphs
  let graph = app.rootGraph ?? app.graph, node;
  for (const part of String(id).split(":")) {
    node = graph?.getNodeById?.(part) ?? graph?.getNodeById?.(Number(part));
    graph = node?.subgraph;
  }
  return node?.comfyClass ?? "";
}

const begin = () => {
  run ??= { start: now(), ours: false };
  batch ??= { start: run.start, good: 0, bad: 0 };
  return run;
};

function end(how) {                                                   // "good", "bad" (an error) or "cancelled"
  const { start, ours } = run ?? {};
  run = count = null;
  draw();
  if (!ours) return over();
  if (setting(TAB) !== false && !looking()) tab.put(how === "good" ? FINISHED : STOPPED);
  if (how !== "cancelled") batch[how]++;
  const last = waiting <= 1, only = !!setting(LAST), { good, bad } = batch, took = now() - (only ? batch.start : start);
  over();
  if (how === "cancelled" || only && !last || took < (setting(OVER) ?? 60)) return;
  const fine = only ? !bad : how === "good", runs = good + bad;
  if (setting(TONE)) tone(fine);
  if (setting(NOTE) && !looking() && window.Notification?.permission === "granted")
    only && runs > 1 ? notify(say("The queue is finished"), say`${good} of ${runs} runs finished, after ${clock(took)}.`)
      : notify(fine ? say("The clip is finished") : say("The clip stopped with an error"), say`After ${clock(took)}.`);
}

function over() {
  if (waiting <= 1) batch = null;
}

const mine = name => ["MAGI-2 Home", say("When a clip is finished"), name];

app.registerExtension({
  name: "MAGI2Home.Finished",
  settings: [                                                         // ComfyUI lists them from the last to the first
    { id: OVER, category: mine("Longer than"), name: say("Tone and notification for runs longer than (seconds)"), type: "number", defaultValue: 60, attrs: { min: 0, max: 86400 } },
    { id: LAST, category: mine("Last"), name: say("Tone and notification only after the last run of the queue"), type: "boolean", defaultValue: false },
    { id: NOTE, category: mine("Notification"), name: say("Show a notification"), tooltip: say("From your system, while you are in another tab or window. The browser asks for permission."), type: "boolean", defaultValue: false,
      onChange: (on, was) => { if (ready && on && !was) allow(); } },
    { id: TONE, category: mine("Tone"), name: say("Play a soft tone"), type: "boolean", defaultValue: false, onChange: (on, was) => { if (ready && on && !was) tone(); } },
    { id: TAB, category: mine("Tab"), name: say("Show the time left in the browser tab"), type: "boolean", defaultValue: true, onChange: () => { if (ready) setting(TAB) === false ? tab.put("") : draw(); } },
  ],
  setup() {
    tab.watch();
    const on = (name, then) => api.addEventListener(name, ({ detail }) => {
      try { then(detail); } catch (e) { console.warn("MAGI-2 Home:", e); }
    });
    on("status", detail => {
      waiting = detail?.exec_info?.queue_remaining ?? waiting;
      if (waiting || !run) return;
      run = count = batch = null;                                     // it ended while the connection was lost: nobody knows how
      draw();
    });
    on("execution_start", () => { run = count = null; tab.put(""); begin(); });
    on("executing", id => {                                           // null: the run is over
      if (id == null) return;
      const type = kind(id);
      if (type.startsWith("MAGI2Home")) begin().ours = true;
      if (String(id) === count?.node) return;                         // said again after a lost connection
      count = COUNTS.includes(type) ? new Countdown(String(id)) : null;
      draw();
    });
    on("magi2_home_steps", ({ node, seconds, rounds }) => {
      begin().ours = true;
      count = new Countdown(node, seconds, rounds);
      draw();
    });
    on("progress", ({ value, max }) => { count?.progress(value, max, now()); draw(); });
    on("execution_success", () => end("good"));
    on("execution_error", detail => {
      if (detail?.node_type?.startsWith("MAGI2Home")) begin().ours = true;
      end("bad");
    });
    on("execution_interrupted", () => end("cancelled"));
    setInterval(() => count && draw(), 1000);
    const seen = () => { if (looking() && [FINISHED, STOPPED].includes(tab.words)) tab.put(""); };
    window.addEventListener("focus", seen);
    document.addEventListener("visibilitychange", seen);
    setTimeout(() => (ready = true), 0);                              // from here on, a setting changes because somebody changed it
  },
});

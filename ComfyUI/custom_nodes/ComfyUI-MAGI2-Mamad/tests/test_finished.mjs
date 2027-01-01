// node tests/test_finished.mjs. The time left, the tab, tone and notification, with a fake ComfyUI, page and clock.
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import vm from "node:vm";
import { say } from "../web/words.js";

const source = readFileSync(new URL("../web/finished.js", import.meta.url), "utf8").replace(/^import .*$/gm, "").replace(/^export /gm, "").replaceAll("import.meta.url", "'http://localhost/x.js'");
const CLASSES = { 1: "MAGI2HomeTextEncode", 2: "MAGI2HomeKSampler", 3: "MAGI2HomeDecode", 4: "SaveVideo", 5: "KSampler", 9: "MAGI2HomeRefiner" };

function page(values = {}, permission = "granted") {
  const p = { time: 0, tones: 0, notes: [], toasts: [], asked: 0, focus: true, on: {}, observers: [], values, listeners: {} };
  let title = "knight - ComfyUI";
  const document = {
    hidden: false, hasFocus: () => p.focus, head: {}, addEventListener: (n, f) => (p.listeners[n] = f),
    get title() { return title; }, set title(t) { title = t; if (++p.writes > 50) throw new Error("fights over the title"); p.observers.forEach(f => f()); },
  };
  class Note { constructor(head, { body }) { p.notes.push(`${head}: ${body}`); } static permission = permission; static async requestPermission() { p.asked++; return permission; } }
  const param = { setValueAtTime() {}, linearRampToValueAtTime() {}, exponentialRampToValueAtTime() {} };
  class Sound { currentTime = 0; resume() {} createOscillator() { return { frequency: {}, connect: x => x, start() { p.tones += .5; }, stop() {} }; } createGain() { return { gain: param, connect: x => x }; } }
  const env = {
    say,
    app: { registerExtension(e) { p.extension = e; }, rootGraph: { getNodeById: id => CLASSES[id] && { comfyClass: CLASSES[id] } },
           extensionManager: { setting: { get: id => p.values[id] }, toast: { add: t => p.toasts.push(t.detail) } } },
    api: { addEventListener: (name, f) => (p.on[name] = f) },
    document, performance: { now: () => p.time * 1000 }, console, URL, Notification: Note, AudioContext: Sound,
    MutationObserver: class { constructor(f) { this.f = f; } observe() { p.observers.push(this.f); } },
    setInterval: f => (p.tick = f), setTimeout: f => f(),
  };
  env.window = { Notification: Note, isSecureContext: true, addEventListener: (n, f) => (p.listeners[n] = f), focus() {} };
  vm.runInNewContext(source + "\nthis.Countdown = Countdown; this.clock = clock;", env);
  for (const s of p.extension.settings) p.values[s.id] ??= s.defaultValue;
  p.extension.setup();
  p.env = env;
  p.writes = 0;
  p.send = (name, detail) => { p.writes = 0; p.on[name]({ detail }); };
  p.queue = n => p.send("status", { exec_info: { queue_remaining: n } });
  p.comfy = t => { p.writes = 0; document.title = t; };
  p.title = () => title;
  p.look = () => { p.focus = true; p.listeners.focus(); };
  p.set = (id, v) => { const was = p.values[id]; p.values[id] = v; p.extension.settings.find(s => s.id === id).onChange?.(v, was); };
  p.run = (seconds, how = "execution_success", node = "2") => {
    p.send("execution_start", {});
    p.send("executing", node);
    p.send("progress", { value: 1, max: 100 });
    p.time += seconds;
    p.send(how, { node_type: CLASSES[node] });
  };
  return p;
}

// the number
{
  const { Countdown, clock } = page().env;
  assert.deepEqual([0, 9.6, 160, 3725].map(clock), ["0:00", "0:10", "2:40", "1:02:05"]);
  const steps = [10, 5, 5, 20], all = 40, slower = 1.5;               // steps of different length, on a PC that takes half as long again
  const c = new Countdown("2", steps);
  assert.equal(c.left(0), 40);
  c.progress(0, 400, 0);
  let t = 0, last = Infinity;
  for (let i = 0; i < 400; i++) {
    t += steps[Math.floor(i / 100)] / 100 * slower;
    c.progress(i + 1, 400, t);
    assert(c.left(t) < last + 3, "jumps back");
    last = c.left(t);
    if (i === 199) assert(Math.abs(last - 25 * slower) < 6, last);
    if (i === 299) assert(Math.abs(last - 20 * slower) < 4, last);
  }
  assert(last < 1.6);
  const two = new Countdown("2", [10, 10], 2);                        // two rounds
  assert.equal(two.left(0), 40);
  two.progress(0, 4, 0); two.progress(1, 4, 10); two.progress(2, 4, 20);
  assert(Math.abs(two.left(20) - 20) < .1);
  const again = new Countdown("2", [10, 10, 10, 10]);                 // goes on after step 2
  again.progress(2, 4, 100); again.progress(3, 4, 110);
  assert(Math.abs(again.left(110) - 10) < .1);
  const pace = new Countdown("9");                                    // without a calculation
  assert.equal(pace.left(0), null);
  pace.progress(0, 100, 0); pace.progress(1, 100, 2);
  assert.equal(pace.left(2), null);
  pace.progress(10, 100, 10);
  assert.equal(pace.left(10), 90);
  for (const odd of [[], [NaN, 1], [0, 0], undefined]) assert.equal(new Countdown("2", odd).left(0), null);
}

// the tab: beside ComfyUI's title, which goes on changing
{
  const p = page();
  p.queue(1);
  p.send("execution_start", {});
  p.send("executing", "1");
  assert.equal(p.title(), "knight - ComfyUI");
  p.send("executing", "2");
  p.send("magi2_home_steps", { node: "2", seconds: [80, 80], rounds: 1 });
  assert.equal(p.title(), "2:40 left · knight - ComfyUI");
  p.comfy("[10%][5%] MAGI-2 Home Sampler");
  assert.equal(p.title(), "2:40 left · [10%][5%] MAGI-2 Home Sampler");
  p.send("progress", { value: 0, max: 80 });
  p.time = 81;
  p.send("progress", { value: 40, max: 80 });
  p.send("executing", "2");                                           // after a lost connection
  p.time = 91;
  p.writes = 0; p.tick();
  assert.match(p.title(), /^1:(09|1\d) left · \[10%\]/);
  p.send("executing", "3");
  assert.equal(p.title(), "[10%][5%] MAGI-2 Home Sampler");
  p.focus = false;
  p.send("execution_success", {});
  p.comfy("knight - ComfyUI");
  p.queue(0);
  assert.equal(p.title(), "Finished · knight - ComfyUI");
  p.look();
  assert.equal(p.title(), "knight - ComfyUI");
  assert.deepEqual([p.tones, p.notes.length], [0, 0]);                // both are off
  p.run(100);
  assert.equal(p.title(), "knight - ComfyUI");                        // looked at: nothing to say
  p.focus = false;
  p.run(5, "execution_interrupted");
  assert.equal(p.title(), "Stopped · knight - ComfyUI");
  p.send("execution_start", {});
  assert.equal(p.title(), "knight - ComfyUI");
  p.send("magi2_home_steps", { node: "2", seconds: [80, 80], rounds: 1 });
  p.set("MAGI2Home.TimeInTab", false);
  assert.equal(p.title(), "knight - ComfyUI");
  p.send("execution_success", {});
  assert.equal(p.title(), "knight - ComfyUI");
  p.set("MAGI2Home.TimeInTab", true);
  p.queue(1);
  p.send("execution_start", {});
  p.send("magi2_home_steps", { node: "5", seconds: [80, 80], rounds: 1 });       // ComfyUI's KSampler with our model
  assert.match(p.title(), /^2:40 left/);
  p.queue(0);                                                         // ComfyUI was started again meanwhile
  assert.equal(p.title(), "knight - ComfyUI");
  p.run(100, "execution_success", "4");                               // a workflow without our nodes
  assert.equal(p.title(), "knight - ComfyUI");
}

// tone and notification
{
  const p = page({ "MAGI2Home.Tone": true, "MAGI2Home.Notification": true });
  p.focus = false;
  p.queue(1); p.run(59); p.queue(0);
  assert.deepEqual([p.tones, p.notes.length], [0, 0]);
  p.queue(1); p.run(130); p.queue(0);
  assert.deepEqual([p.tones, p.notes], [1, ["The clip is finished: After 2:10."]]);
  p.queue(1); p.run(70, "execution_error"); p.queue(0);
  assert.deepEqual([p.tones, p.notes.at(-1)], [2, "The clip stopped with an error: After 1:10."]);
  p.queue(1); p.run(70, "execution_interrupted"); p.run(100, "execution_success", "4"); p.queue(0);
  assert.equal(p.tones, 2);
  p.focus = true;
  p.queue(1); p.run(130); p.queue(0);
  assert.deepEqual([p.tones, p.notes.length], [3, 2]);                // in front of the page: only the tone
  p.focus = false;
  p.set("MAGI2Home.OnlyTheLast", true);
  p.queue(3); p.run(40); p.queue(2); p.run(40, "execution_error"); p.queue(1);
  assert.equal(p.tones, 3);
  p.run(40); p.queue(0);
  assert.deepEqual([p.tones, p.notes.at(-1)], [4, "The queue is finished: 2 of 3 runs finished, after 2:00."]);
  p.queue(1); p.run(130); p.queue(0);
  assert.equal(p.notes.at(-1), "The clip is finished: After 2:10.");
  p.set("MAGI2Home.LongerThan", 0);
  p.queue(1); p.run(3); p.queue(0);
  assert.equal(p.tones, 6);
  assert.equal(p.asked, 0);
}

// asks for permission when switched on, not before
{
  const p = page({}, "denied");
  assert.equal(p.asked, 0);
  p.set("MAGI2Home.Notification", true);
  await new Promise(setImmediate);
  assert.deepEqual([p.asked, p.toasts.length], [1, 1]);
  p.set("MAGI2Home.Tone", true);
  assert.equal(p.tones, 1);                                           // to hear it
  p.focus = false;
  p.run(100);
  assert.deepEqual([p.tones, p.notes.length], [2, 0]);
  p.env.window.isSecureContext = false;
  p.set("MAGI2Home.Notification", false);
  p.set("MAGI2Home.Notification", true);
  assert.deepEqual([p.asked, p.toasts.length], [1, 2]);
}
console.log("ok");

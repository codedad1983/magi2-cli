// A local clipboard action on Preview as Text. Treat even our own reports as untrusted
// text: only bounded numbers and known labels may leave the preview.
import { app } from "../../scripts/app.js";

function summary(text) {
  const version = /^ComfyUI-MAGI2-Mamad (\d{1,3}\.\d{1,3}\.\d{1,3})$/m.exec(text);
  const gpu = /^GPU: ((?:(?:RTX|GTX) (?:PRO |A)?\d{3,4}(?: Ti)?(?: SUPER)?(?: Laptop)?|[ABHLT]\d{1,3}S?|unknown)(?: \(\d{1,4}(?:\.\d)? GB\))?)\. Weights: /m.exec(text);
  const pc = /\. Weights: (1-2-4 bit|4 bit|QTIP 2 bit|QTIP 1\.5 Mix|fixed)\. Attention: (full|mamad|sol|spark|spark adaptive|unknown)\. LoRA: (unknown|off|-?\d{1,3}(?:\.\d{1,3})?(?:, -?\d{1,3}(?:\.\d{1,3})?)*)\.$/m.exec(text);
  const ram = /^RAM: (\d{1,6}\.\d) GB, (limit of this container|all of this PC)\./m.exec(text);
  const disk = /^SSD: (\d{1,4}\.\d) GB\/s \((set by you|measured)/m.exec(text);
  const size = /(?:^|: |then )(\d{1,5}) x (\d{1,5}), (\d{1,7}) frames computed, at (\d{1,3}(?:\.\d{1,3})?) per second,/m.exec(text);
  const timing = /^Loading: (\d{1,8}\.\d) s\. Steps: (\d{1,8}\.\d) s\.$/m.exec(text);
  const rows = [...text.matchAll(/^ *(\d{1,5}) +([0-8]\.\d\d) +\d{1,5}\.\d GB +(\d{1,8}\.\d) s +(\d{1,8}\.\d) s$/gm)];
  if (rows.length > 10000 || !version || !gpu || !pc || !ram || !disk || !size || !timing || !rows.length || rows.some((row, i) => +row[1] !== i + 1)) return null;
  const bits = rows.map(r => +r[2]), mean = bits.reduce((a, b) => a + b) / bits.length;
  const low = Math.min(...bits), high = Math.max(...bits), wait = rows.reduce((a, r) => a + Number(r[4]), 0);
  const small = [...text.matchAll(/^Small steps: (\d{1,5}(?: to \d{1,5})?) at (\d{1,5}) x (\d{1,5}),/gm)].map(m => `${m[2]}×${m[3]} (step${m[1].includes(" ") ? "s" : ""} ${m[1]})`);
  const clips = /, (\d{1,4}) clips at once$/m.exec(text);
  return [
    `MAGI-2 Mamad ${version[1]} · ${gpu[1]} · ${ram[1]} GB RAM${ram[2].startsWith("limit") ? " limit" : ""} · SSD ${disk[1]} GB/s${disk[2] === "measured" ? "" : " (manual)"}`,
    `${clips ? clips[1] + " clips · " : ""}${[...small, size[1] + "×" + size[2]].join(" → ")} · ${size[3]} frames computed at ${size[4]} fps`,
    `${pc[1]} weights · ${rows.length} step${rows.length > 1 ? "s" : ""} · ${low === high ? low : mean.toFixed(2) + " avg (" + low + "–" + high + ")"} bits · ${pc[2]} attention`,
    `Load ${timing[1]} s · steps ${timing[2]} s (SSD wait ~${wait.toFixed(1)} s)`,
    "LoRA: " + pc[3],
  ].join("\n");
}

function input(node, name) {
  const slot = node?.inputs?.findIndex(i => i.name === name);
  return slot >= 0 ? node.getInputNode?.(slot) : null;
}

// Values are read only after the user ticks the box. Never follow arbitrary text inputs.
function prompts(sampler) {
  const node = input(sampler, sampler?.comfyClass === "MAGI2HomeSampler" ? "text" : "positive");
  const names = node?.comfyClass === "MAGI2HomeTextEncode" ? /^prompt$/ : node?.comfyClass === "MAGI2HomeTextEncodeSeveral" ? /^prompts\.prompt_\d+$/ : null;
  return names ? (node.widgets ?? []).filter(w => names.test(w.name) && !input(node, w.name)) : [];
}

function controls(node) {
  const bar = document.createElement("div"), pick = document.createElement("select"), button = document.createElement("button");
  const which = document.createElement("select");
  which.setAttribute("aria-label", "Which current prompt to include");
  const include = document.createElement("input"), label = document.createElement("label"), status = document.createElement("span");
  bar.style.cssText = "display:flex;align-items:center;gap:6px;flex-wrap:wrap;font:12px system-ui;color:var(--input-text,#ddd)";
  button.type = "button";
  button.textContent = "Copy for Discord";
  button.style.cssText = "padding:4px 10px;border:1px solid var(--border-color,#555);border-radius:6px;background:var(--comfy-input-bg,#222);color:inherit;cursor:pointer";
  button.title = "Copy settings and times to your clipboard. Nothing is posted.";
  include.type = "checkbox";
  include.autocomplete = "off";
  label.append(include, " Include current prompt");
  pick.setAttribute("aria-label", "Report");
  pick.onchange = () => { include.checked = false; status.textContent = ""; };
  status.setAttribute("role", "status");
  bar.append(pick, button, label, which, status);
  const height = () => bar.hidden ? 0 : Math.max(32, bar.offsetHeight);
  node.addDOMWidget("magi2_copy", "magi2_copy", bar, { serialize: false, getMinHeight: height, getMaxHeight: height });
  let reports = [];
  button.onclick = async () => {
    const optIn = !label.hidden && include.checked;
    include.checked = false;
    const report = reports[pick.selectedIndex];
    if (!report) return;
    status.textContent = "";
    let text = report;
    if (optIn) {
      const current = prompts(input(node, "source"));
      const value = current[which.selectedIndex]?.value;
      if (typeof value !== "string" || !value.trim()) { status.textContent = "No prompt available. Nothing copied."; return; }
      const prompt = value.trim();
      if (/[\\/@`]|(?:\d{1,3}\.){3}\d|::|(?:[\da-f]{1,4}:){3}|(?:password|token|secret|api[_ -]?key|bearer|authorization|credential|passwd|ssh-rsa|private key)\b|\bsk-/i.test(prompt)) {
        status.textContent = "Check prompt for private details. Nothing copied.";
        return;
      }
      text += "\nCurrent prompt: " + prompt;
    }
    if (text.length > 2000) { status.textContent = "Too long for Discord. Nothing copied."; return; }
    if (optIn && !window.confirm("Check for private names or details. Copy this once?\n\n" + text)) return;
    try {
      await navigator.clipboard.writeText(text);
      status.textContent = "Copied";
    } catch {
      window.prompt("Select and copy this summary", text);
      status.textContent = "Manual copy";
    }
  };
  return summaries => {
    reports = summaries;
    bar.style.display = reports.length ? "flex" : "none";
    bar.hidden = !reports.length;
    status.textContent = "";
    include.checked = false;
    const boxes = prompts(input(node, "source"));
    label.hidden = !boxes.length;
    which.hidden = boxes.length < 2;
    which.replaceChildren(...boxes.map((_, i) => new Option("Prompt " + (i + 1), i)));
    pick.hidden = reports.length < 2;
    pick.replaceChildren(...reports.map((_, i) => new Option("Report " + (i + 1), i)));
    node.setSize([node.size[0], Math.max(node.size[1], node.computeSize()[1])]);
  };
}

app.registerExtension({
  name: "MAGI2Home.CopyReport",
  nodeCreated(node) {
    if (node.comfyClass !== "PreviewAny") return;
    const executed = node.onExecuted;
    let show;
    node.onExecuted = function (message) {
      const result = executed?.apply(this, arguments);
      const value = message?.text ?? message?.string;
      const reports = [value].flat().filter(t => typeof t === "string" && t.length <= 2000000 && t.includes("ComfyUI-MAGI2-Mamad "))
        .flatMap(t => t.split(/(?=^ComfyUI-MAGI2-Mamad )/m)).map(summary).filter(Boolean);
      if (reports.length && !show) show = controls(node);
      show?.(reports);
      return result;
    };
  },
});

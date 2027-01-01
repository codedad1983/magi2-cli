// node tests/test_convert_alisson.mjs [WORKFLOW.json ...]: workflows made with MAGI-2-ComfyUI by Alissonerdx become ours. With files: also those, and what is said about each.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { convert, inputs, known } from "../web/convert_core.js";
import { needs, note, withNote } from "../web/convert_note.js";
const read = file => JSON.parse(readFileSync(file, "utf8")), here = name => read(new URL(name, import.meta.url));
const table = here("../web/convert_alisson.json"), tables = [table, here("../web/convert_darkshark.json")], defs = here("convert_nodes.json");
const say = (text, ...v) => text.replace(/\{(\d)\}/g, (_, i) => v[i]);

/** What holds for every changed workflow: every wire has both ends, every input is one of ours, nothing of theirs is left but what the list names. */
function whole(got) {
  const { flow, kept } = got, stay = new Set(kept.map(k => String(k.id)));
  if (!Array.isArray(flow.nodes)) {
    for (const [id, { class_type, inputs: some }] of Object.entries(flow)) {
      assert.ok(!known(table, class_type) || stay.has(id), class_type);
      const def = class_type.startsWith("MAGI2Home") && defs[class_type];
      for (const [name, value] of Object.entries(some)) {
        if (Array.isArray(value)) assert.ok(flow[value[0]], `${class_type}.${name} leads nowhere`);
        if (def) assert.ok(inputs(def).some(i => i.name === name.split(".")[0]), `${class_type} has no ${name}`);
      }
      if (def) for (const name of Object.keys(def.input.required ?? {})) assert.ok(Object.keys(some).some(k => k.split(".")[0] === name), `${class_type} lacks ${name}`);
    }
    return got;
  }
  for (const graph of [flow, ...flow.definitions?.subgraphs ?? []]) {
    const at = new Map(graph.nodes.map(n => [n.id, n])), links = graph.links.map(l => Array.isArray(l) ? l : [l.id, l.origin_id, l.origin_slot, l.target_id, l.target_slot, l.type]);
    assert.equal(at.size, graph.nodes.length); assert.equal(new Set(links.map(l => l[0])).size, links.length);
    for (const [id, from, out, to, into] of links) {
      if (from !== -10) assert.ok(at.get(from).outputs[out].links.includes(id));
      if (to !== -20) assert.equal(at.get(to).inputs[into].link, id);
    }
    for (const n of graph.nodes) {
      assert.ok(!known(table, n.type) || n.mode === 2, n.type);
      for (const i of n.inputs ?? []) assert.ok(i.link == null || links.some(l => l[0] === i.link), `${n.type}.${i.name}`);
      if (!n.type.startsWith("MAGI2Home")) continue;
      const wired = new Set(n.inputs.filter(i => i.link != null).map(i => i.name));
      for (const [name, [type]] of Object.entries(defs[n.type].input.required ?? {})) if (typeof type === "string" && !/^(INT|FLOAT|STRING|BOOLEAN|COMBO|COMFY_.*)$/.test(type)) assert.ok(wired.has(name), `${n.type}.${name} is not connected`);
    }
  }
  return got;
}
const run = flow => { const before = JSON.stringify(flow), got = whole(convert(flow, tables, defs)); assert.equal(JSON.stringify(flow), before); return got; };
const node = (class_type, inputs = {}) => ({ class_type, inputs }), of = (got, type) => Object.values(got.flow).filter(n => n.class_type === type).map(n => n.inputs);

// the nodes of today
const today = {
  1: node("MAGI2LoadModel", { model: "qtip_2bit_sharded", ram_gb: 40, vram_preset: "Manual", vram_cache_gb: 6, progressive_bpw: "Auto" }),
  2: node("MAGI2W4A8TextEncode", { text_encoder: "auto", prompt: "A fox.", references: ["9", 0] }),
  3: node("MAGI2EmptyLatent", { width: 640, height: 352, seconds: 5, fps: 12.5, batch_size: 2, first_frame: ["8", 0], vae_name: "auto" }),
  4: node("MAGI2Sampler", { model: ["11", 0], positive: ["2", 0], latent_image: ["3", 0], ref_latents: ["10", 0], seed: 7, steps: 6, sampler_name: "euler", scheduler: "magi2_shifted", speed_mode: "Turbo (1.9x)", top_k: 8, video_shift: 7, audio_shift: 3, attention_backend: "Spark", spark_keep_percent: 40 }),
  5: node("MAGI2Decode", { samples: ["4", 0], clip_index: 1, tile_size: -1 }),
  6: node("CreateVideo", { images: ["5", 0], audio: ["5", 1], fps: ["5", 2] }), 7: node("SaveVideo", { video: ["6", 0] }), 8: node("LoadImage", { image: "a.png" }),
  9: node("MAGI2W4A8ReferenceMedia", { image: ["8", 0], image_3: ["8", 0], video: ["12", 0], audio: ["13", 0], image_path: "", include_video_audio: true }),
  10: node("MAGI2W4A8EncodeReferences", { references: ["9", 0], vae: "Wan2.2_VAE.pth" }),
  11: node("MAGI2W4A8LoadLoRA", { model: ["1", 0], lora: "x.safetensors", strength: .8, skip_layers: "none" }), 12: node("LoadVideo", { file: "a.mp4" }), 13: node("LoadAudio", { audio: "a.wav" }),
  14: node("MAGI2EntroPackBuilder", { strategy: "Custom Layer Recipe", budget_gb: 150, custom_recipe: "2-6:3.4" }),
};
let got = run(today);
assert.deepEqual([of(got, "MAGI2HomeLoadModel")[0].ram_gb, of(got, "MAGI2HomeLoadModel")[0].card_gb], [40, 6]);
const old = Object.fromEntries(Object.entries(defs).filter(([name]) => name !== "MAGI2HomeShortcuts")), without = convert(today, tables, old);      // an installation without that node
assert.ok(without.lines.some(l => l.text.startsWith("speed_mode") && l.value === "Turbo (1.9x)")); assert.equal(of(without, "MAGI2HomeShortcuts").length, 0);
const [attention] = of(got, "MAGI2HomeAttention"), [sampler] = of(got, "MAGI2HomeKSampler"), [latent] = of(got, "MAGI2HomeEmptyLatent");
assert.deepEqual([attention.method, attention.keep, attention.model], ["spark", .4, ["11", 0]]);
const [shortcuts] = of(got, "MAGI2HomeShortcuts"); assert.equal(got.flow[sampler.model[0]].class_type, "MAGI2HomeShortcuts"); assert.equal(got.flow[shortcuts.model[0]].class_type, "MAGI2HomeAttention"); assert.equal(shortcuts.shortcut, "turbo"); assert.deepEqual([sampler.scheduler, sampler.seed, sampler.steps], ["simple", 7, 6]);
assert.deepEqual([latent.batch_size, latent.first_frame], [2, ["8", 0]]); assert.equal(of(got, "VAELoader").length, 1);
assert.equal(of(got, "MAGI2HomeDecode")[0].video, "2");
const [lora] = of(got, "MAGI2HomeLoadLoRA"); assert.deepEqual([lora.lora_name, lora.strength_model, lora.skip_layers], ["x.safetensors", .8, ""]);
const [pictures] = of(got, "MAGI2HomeReferences"), [voice] = of(got, "MAGI2HomeReference");      // the sound beside a video belongs to it
assert.deepEqual([pictures["refs.ref_1"], pictures["refs.ref_2"], pictures["refs.ref_3"]], [["8", 0], ["8", 0], undefined]); assert.deepEqual([voice.video, voice.audio], [["12", 0], ["13", 0]]);
assert.deepEqual(of(got, "MAGI2HomeEntroPackMix"), [{ gb: 150, more_bits_for: "outer layers first", layers: "2-37:2.3, 2-6:3.4" }]); assert.deepEqual(got.kept, []); assert.ok(!got.lines.some(l => l.text.startsWith("speed_mode")));
const text = note(got, defs, say); assert.match(text, /^9 nodes of MAGI-2-ComfyUI/); assert.ok(!/\{\d\}|undefined/.test(text), text);

// other shifts, several prompts after another prompt, a prompt in parts, a hint about the hardware
got = run({
  1: node("MAGI2HardwareAdvisor", { goal: "Balanced (Recommended)" }), 2: node("MAGI2LoadModel", { model: "x", ram_gb: ["1", 3] }), 3: node("MAGI2W4A8PromptFormat", { prompt: "", visual_and_subject: "A dog.", audio_and_dialogue: "Barking." }),
  4: node("MAGI2W4A8TextEncode", { text_encoder: "auto", prompt: ["3", 0] }), 5: node("MAGI2W4A8PromptBatch", { text_encoder: "auto", prompts: "One\n---\nTwo\n----\n\nThree", separator: "---", cond_append: ["4", 0] }),
  6: node("MAGI2EmptyLatent", { width: 640, height: 352, seconds: 5, fps: 25 }), 7: node("MAGI2Sampler", { model: ["2", 0], positive: ["5", 0], latent_image: ["6", 0], seed: 1, steps: 16, video_shift: 5, audio_shift: 3, attention_backend: "Default" }), 8: node("MAGI2W4A8DecodeBatch", { samples: ["7", 0] }),
});
assert.equal(of(got, "MAGI2HomeLoadModel")[0].ram_gb, 0); assert.equal(of(got, "MAGI2HomePrompt")[0].from_assistant, "A dog.\n\nBarking.");
const [several] = of(got, "MAGI2HomeTextEncodeSeveral"), [join] = of(got, "MAGI2HomeJoinTexts");
assert.deepEqual([several.prompts, several["prompts.prompt_1"], several["prompts.prompt_3"]], ["3", "One", "Three"]); assert.deepEqual(join["texts.text_1"], ["4", 0]); assert.equal(got.flow[join["texts.text_2"][0]].class_type, "MAGI2HomeTextEncodeSeveral");
assert.deepEqual([of(got, "MAGI2HomeKSamplerAdvanced")[0].video_shift, of(got, "MAGI2HomeKSamplerAdvanced")[0].noise_seed], [5, 1]); assert.equal(of(got, "MAGI2HomeAttention").length, 0);

// the nodes that they call Legacy
got = run({
  1: node("MAGI2W4A8BlockSwap", { vram_preset: "Auto (Detect GPU)", ram_cache_gb: 24, vram_cache_gb: 9 }), 2: node("MAGI2W4A8ModelLoader", { model: "x", swap: ["1", 0], progressive_bpw: "Off" }), 3: node("MAGI2W4A8TextEncode", { text_encoder: "auto", prompt: "A fox." }),
  4: node("LoadImage", { image: "a.png" }), 5: node("MAGI2W4A8EncodeFrame", { vae: "Wan2.2_VAE.pth", image: ["4", 0], width: 640, height: 352 }),
  6: node("MAGI2W4A8Sampler", { model: ["2", 0], cond: ["3", 0], first_frame: ["5", 0], width: 640, height: 352, seconds: 5, fps: 12.5, steps: 16, seed: 3, cache_mode: "Off (Exact)", batch_size: 1 }), 7: node("MAGI2W4A8Decode", { samples: ["6", 0], video_decoder: "turbo_vae" }),
});
assert.deepEqual([of(got, "MAGI2HomeLoadModel")[0].ram_gb, of(got, "MAGI2HomeLoadModel")[0].card_gb], [24, -1]); assert.deepEqual(of(got, "MAGI2HomeEmptyLatent")[0].first_frame, ["4", 0]);
assert.ok(!Object.values(got.flow).some(n => /W4A8/.test(n.class_type)));
got = run({ 1: node("MAGI2LoadSavedClip", { file: "a.magi2.pt" }), 2: node("MAGI2Decode", { samples: ["1", 0] }) }); assert.equal(of(got, "MAGI2HomeLoadLatent")[0].file, "a.magi2.pt"); assert.deepEqual(of(got, "MAGI2HomeDecode")[0].samples, ["1", 0]);

// a saved workflow: values in the order of the widgets, a Reroute, a subgraph with a value that it shows outside, a note
const slot = (name, link = null, widget) => ({ name, type: "*", link, ...(widget ? { widget: { name } } : {}) }), out = (name, ...links) => ({ name, type: "*", links });
const box = "0a1b2c3d-0000-4000-8000-000000000000";
const flow = {
  last_node_id: 6, last_link_id: 5, version: 0.4, groups: [], extra: { linearData: { inputs: [[5, "seed"]], outputs: [] } },
  nodes: [
    { id: 1, type: "MAGI2LoadModel", pos: [0, 0], size: [300, 100], mode: 0, inputs: [], outputs: [out("model", 1)], widgets_values: ["x", 12, "Auto (Detect GPU)", 0, 64, 1024, true, true, true, "", "Auto", "Auto"] },
    { id: 2, type: "Reroute", pos: [320, 0], size: [70, 26], mode: 0, inputs: [slot("", 1)], outputs: [out("", 2)] },
    { id: 3, type: box, pos: [0, 200], size: [300, 100], mode: 0, inputs: [], outputs: [{ ...out("cond", 3), type: "MAGI2_COND" }], properties: { proxyWidgets: [["1", "prompt"]] }, widgets_values: [] },
    { id: 4, type: "MAGI2EmptyLatent", pos: [0, 400], size: [300, 100], mode: 0, inputs: [slot("first_frame")], outputs: [out("latent", 4)], widgets_values: [1280, 720, 10, 25, 1, "auto"] },
    { id: 5, type: "MAGI2Sampler", pos: [400, 0], size: [300, 100], mode: 0, title: "Mine", inputs: [slot("model", 2), slot("positive", 3), slot("latent_image", 4)], outputs: [out("samples", 5), out("report")], widgets_values: [99, "randomize", 8, "euler", "karras", "Exact"] },
    { id: 6, type: "MAGI2Decode", pos: [800, 0], size: [300, 100], mode: 4, inputs: [slot("samples", 5)], outputs: [out("images"), out("audio"), out("fps")], widgets_values: ["auto", "auto", 256, "", 0] },
  ],
  links: [[1, 1, 0, 2, 0, "MAGI2_MODEL"], [2, 2, 0, 5, 0, "MAGI2_MODEL"], [3, 3, 0, 5, 1, "MAGI2_COND"], [4, 4, 0, 5, 2, "MAGI2_LATENT"], [5, 5, 0, 6, 0, "MAGI2_SAMPLES"]],
  definitions: { subgraphs: [{ id: box, state: { lastNodeId: 1, lastLinkId: 1 }, inputNode: {}, outputNode: {}, inputs: [], outputs: [{ name: "cond", type: "MAGI2_COND", linkIds: [1] }],
    nodes: [{ id: 1, type: "MAGI2W4A8TextEncode", pos: [0, 0], size: [300, 100], mode: 0, inputs: [], outputs: [out("cond", 1)], widgets_values: ["auto", "A cat.", ""] }], links: [{ id: 1, origin_id: 1, origin_slot: 0, target_id: -20, target_slot: 0, type: "MAGI2_COND" }] }] },
};
got = run(flow);
const by = id => got.flow.nodes.find(n => n.id === id);
assert.equal(by(1).widgets_values[2], 12); assert.equal(by(2).type, "Reroute"); assert.deepEqual(by(4).widgets_values.slice(0, 4), [1280, 720, 10, 25]);
assert.deepEqual([by(5).type, by(5).title, ...by(5).widgets_values.slice(0, 5)], ["MAGI2HomeKSampler", "Mine", 99, "randomize", 8, "euler", "karras"]); assert.equal(by(6).mode, 4);
assert.equal(got.flow.definitions.subgraphs[0].nodes[0].widgets_values[1], "A cat."); assert.deepEqual(got.flow.definitions.subgraphs[0].outputs[0], { name: "cond", type: "CONDITIONING", linkIds: [got.flow.definitions.subgraphs[0].links[0].id] });
assert.deepEqual(by(3).properties.proxyWidgets, [["1", "prompt"]]); assert.deepEqual(got.flow.extra.linearData.inputs, [[5, "seed"]]);
const boxes = got.flow.nodes.map(n => [...n.pos, ...n.size]); for (const [i, a] of boxes.entries()) for (const b of boxes.slice(i + 1)) assert.ok(!(a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3]), "one node covers another");
assert.equal(withNote(structuredClone(got.flow), "t", "text").nodes.at(-1).type, "MarkdownNote");
assert.ok(needs(flow, table).includes("VAELoader") && !needs(flow, table).includes(box));

// the sampler's values had another order in older versions, and none of them says its version
const sampled = (...values) => { const old = structuredClone(flow); old.nodes[4].widgets_values = values; return run(old).flow.nodes; }, one = (nodes, type) => nodes.find(n => n.type === type)?.widgets_values;
const start = [99, "fixed", 8, "euler", "magi2_shifted", "Exact", true];
for (const values of [[8, 7, 3, "Spark", 40, 0, false], [8, 7, 3, "Spark", 40, 0, false, "2 sizes"], [false, 8, 7, 3, "Spark", 40, 0, false], [8, 7, 3, "Spark", 40, 0, false, "Flash H8"], [true, 8, 7, 3, "Spark", 40, 0, false, "Flash H8"], [8, 7, 3, "Spark", 40, 0, false, "Flash H8", "3 sizes", false], [8, 7, 3, "Spark", 40, 0, false, "Flash H8", "Off", false, "auto"]]) {
  const nodes = sampled(...start, ...values), grows = values.find(v => /sizes/.test(v));
  assert.deepEqual([one(nodes, "MAGI2HomeAttention")[0], one(nodes, "MAGI2HomeAttention")[3]], ["spark", .4], values.join()); assert.ok(one(nodes, "MAGI2HomeKSampler"));
  assert.deepEqual(one(nodes, "MAGI2HomeSmallSteps")?.slice(0, 2), grows && { "2 sizes": [3, .5], "3 sizes": [6, .75] }[grows]);
}
// a small start, a long video, the refiner; bypassed, the latent goes past
const longer = { 1: node("MAGI2LoadModel", { model: "x" }), 2: node("MAGI2W4A8TextEncode", { text_encoder: "auto", prompt: "A" }), 3: node("MAGI2EmptyLatent", { width: 640 }), 4: node("MAGI2SmallStart", { latent: ["3", 0], small_steps: 2, scale: .5 }), 5: node("MAGI2LongVideo", { latent: ["4", 0], seconds: 40 }),
  6: node("MAGI2Sampler", { model: ["1", 0], positive: ["2", 0], latent_image: ["5", 0], steps: 8, grow: "Off", attention_backend: "Flash H8" }), 7: node("MAGI2Refiner", { samples: ["6", 0], positive: ["2", 0], refiner: "r.safetensors", size: "Exactly 2x", seed: 5, text: "Same as the Sampler" }), 8: node("MAGI2Decode", { samples: ["7", 0] }) };
got = run(longer);
assert.deepEqual([of(got, "MAGI2HomeSmallSteps")[0].small_steps, of(got, "MAGI2HomeSmallSteps")[0].scale, of(got, "MAGI2HomeAttention")[0].method], [2, .5, "flash (exact)"]); assert.deepEqual(of(got, "MAGI2HomeKSampler")[0].latent_image, ["3", 0]);
assert.deepEqual([of(got, "MAGI2HomeRefiner")[0].size, of(got, "MAGI2HomeRefiner")[0].text, of(got, "MAGI2HomeRefiner")[0].refiner], ["2 times", "as in the sampler", "auto"]); assert.ok(got.lines.some(l => l.value === 40));
// LatentFlow: the folder, and the bits in the sampler, past a LoRA. The size of the tiles
const light = structuredClone(defs); light.MAGI2HomeLoadModel.input.required.experts[0].push("magi2/lf_progressive");
const flowing = (model, sampler = "MAGI2Sampler", its = light, loader = "MAGI2LoadModel") => { const made = whole(convert({ 1: node(loader, { model: "magi2_lf_non_moe_w6a8.safetensors", progressive_experts_dir: "Auto", progressive_bpw: "Auto", ...model }), 2: node("MAGI2W4A8LoadLoRA", { model: ["1", 0], lora: "x.safetensors" }), 3: node("MAGI2W4A8TextEncode", { text_encoder: "auto", prompt: "A" }), 4: node("MAGI2EmptyLatent", { width: 640 }), 5: node(sampler, { model: ["2", 0], positive: ["3", 0], cond: ["3", 0], latent_image: ["4", 0], steps: 8 }), 6: node("MAGI2Decode", { samples: ["5", 0], tile_size: 256 }) }, tables, its));
  assert.equal(of(made, "MAGI2HomeDecode")[0].tile_size, 256);
  return [of(made, "MAGI2HomeLoadModel")[0].experts, of(made, "MAGI2HomeKSamplerAdvanced")[0]?.bits, made]; }, two = got => got.slice(0, 2), LF = "magi2/lf_progressive";
assert.deepEqual(two(flowing({})), [LF, undefined]);
for (const [theirs, ours] of [["1.60 bpw (Ternary 94GB, Fast)", "1.6"], ["1.80 bpw (Ternary+2+4, Balanced)", "1.8"], ["2.0 bpw (2-bit Pure, 118GB)", "2"], ["2.25 bpw (2+4-bit Max Quality)", "2.25"]])
  for (const [sampler, loader] of [["MAGI2Sampler", "MAGI2LoadModel"], ["MAGI2W4A8Sampler", "MAGI2W4A8ModelLoader"]]) assert.deepEqual(two(flowing({ progressive_bpw: theirs }, sampler, light, loader)), [LF, ours]);
assert.deepEqual(two(flowing({ model: "qtip_2bit_sharded" })), ["auto", undefined]); assert.deepEqual(two(flowing({ model: "other", progressive_experts_dir: "lf_progressive" })), [LF, undefined]);
assert.deepEqual(two(flowing({ model: "other", progressive_experts_dir: "Off", progressive_bpw: "2.0 bpw (2-bit Pure, 118GB)" })), ["auto", undefined]);
const absent = flowing({}, "MAGI2Sampler", defs); assert.equal(absent[0], "auto"); assert.match(JSON.stringify(absent[2].lines), /lf_progressive/);
assert.equal(of(run(today), "MAGI2HomeDecode")[0].tile_size, 0);

const past = structuredClone(flow); past.nodes.push({ id: 7, type: "MAGI2SmallStart", pos: [0, 900], size: [200, 80], mode: 4, inputs: [slot("latent", 6)], outputs: [out("latent", 4)], widgets_values: [2, .5] }); past.links[3] = [4, 7, 0, 5, 2, "MAGI2_LATENT"]; past.links.push([6, 4, 0, 7, 0, "MAGI2_LATENT"]); past.nodes[3].outputs[0].links = [6];
got = run(past); assert.ok(!one(got.flow.nodes, "MAGI2HomeSmallSteps")); assert.equal(got.flow.links.find(l => l[3] === 5 && l[4] === 2)[1], 4);

assert.equal(convert({ 1: node("KSampler") }, tables, defs), null);              // nothing of theirs
for (const [type, { widgets = [], to, outputs }] of Object.entries(table.nodes)) {   // every name in the table exists
  assert.ok(widgets.length || type.includes("Reference"), type);
  for (const { type: mine, inputs: some } of to ?? []) for (const name of Object.keys(some)) assert.ok(inputs(defs[mine]).some(i => i.name === name.split(".")[0]) || name === "control_after_generate", `${mine} has no ${name}`);
  for (const from of to ? [Object.values(outputs)].flat(3) : []) if (from?.[0] === "@") { const [name, output] = from.slice(1).split("."); assert.ok(defs[to.find(t => t.name === name).type].output_name.includes(output), from); }
}
for (const file of process.argv.slice(2)) { const it = run(read(file)); console.log(`\n${file.split("/").at(-1)}\n${note(it, defs, say)}`); }
console.log("workflows for MAGI-2-ComfyUI become ours");

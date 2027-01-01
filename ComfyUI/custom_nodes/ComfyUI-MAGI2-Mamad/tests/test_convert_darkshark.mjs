// node tests/test_convert_darkshark.mjs [WORKFLOW.json ...]: workflows made with darkshark's MAGI-2 or ComfyUI-MAGI2Wrapper become ours. With files: prints what each one becomes.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { convert } from "../web/convert_core.js";
const read = file => JSON.parse(readFileSync(file, "utf8")), here = name => read(new URL(name, import.meta.url)), table = here("../web/convert_darkshark.json"), tables = [here("../web/convert_alisson.json"), table], defs = here("convert_nodes.json");

// what the graphs below use of theirs: the wires in, the wires out
const SOCKETS = {
  MaxRAM: [[], ["memory"]], BlockSwap: [[], ["swap"]], FastMemory: [[], ["swap"]], ModelLoader: [["swap"], ["model"]], LoraLoader: [["model"], ["model"]], TextEncode: [["references"], ["text", "prompt"]],
  EncodeFrame: [["image"], ["first_frame"]], ReferenceImage: [["image", "references", "image_2", "image_3", "image_4"], ["references"]], ReferenceVideo: [["references", "video", "frames", "audio"], ["references"]],
  ReferenceAudio: [["audio", "references"], ["references"]], References: [[], ["references"]], EncodeReferences: [["references"], ["ref_latents"]], Sampler: [["model", "text", "first_frame", "ref_latents"], ["samples"]],
  Decode: [["samples"], ["images", "audio", "fps"]], ClipSize: [[], ["width", "height", "seconds", "fps", "upscaled_width", "upscaled_height", "upscale"]], UpscaleText: [[], ["CONDITIONING"]], UpscaleInput: [["samples"], ["LATENT"]],
  Upscale: [["samples", "positive"], ["latent", "fps"]], UpscaleSwitch: [["samples", "upscaled"], ["samples"]],
  LoadImage: [[], ["IMAGE", "MASK"]], LoadVideo: [[], ["VIDEO"]], LoadAudio: [[], ["AUDIO"]], PrimitiveInt: [[], ["INT"]], CreateVideo: [["images", "audio"], ["VIDEO"]], SaveVideo: [["video"], ["video"]],
};
/** {number: [type, values, {input: [from, slot]}, mode]} -> a saved workflow */
function saved(parts, prefix = "darksharkMAGI2") {
  const links = [], nodes = Object.entries(parts).map(([id, [type, widgets_values = [], wires = {}, mode = 0]], i) => ({
    id: Number(id), type: table.nodes[type] ? prefix + type : type, pos: [i * 400, 0], size: [330, 100], flags: {}, order: i, mode, properties: {}, widgets_values, wires,
    inputs: [...SOCKETS[type][0].map(name => ({ name, type: "*", link: null })), ...Object.keys(wires).filter(name => !SOCKETS[type][0].includes(name)).map(name => ({ name, type: "*", link: null, ...(name.includes(".") ? {} : { widget: { name } }) }))],
    outputs: SOCKETS[type][1].map(name => ({ name, type: "*", links: [] })),
  })), at = id => nodes.find(n => n.id === id);
  for (const node of nodes) {
    for (const [name, [from, slot]] of Object.entries(node.wires)) {
      const link = links.length + 1, to = node.inputs.findIndex(i => i.name === name);
      links.push([link, from, slot, node.id, to, "*"]); node.inputs[to].link = link; at(from).outputs[slot].links.push(link);
    }
    delete node.wires;
  }
  return { last_node_id: Math.max(...nodes.map(n => n.id)), last_link_id: links.length, nodes, links, groups: [], config: {}, extra: {}, version: 0.4 };
}
const HEAD = { 1: ["MaxRAM", [0, true]], 2: ["ModelLoader", ["MAGI-2-INT4-ConvRot"], { swap: [1, 0] }], 30: ["LoraLoader", ["mine.safetensors", 1], { model: [2, 0] }] };
const TAIL = {
  12: ["ClipSize", [640, 352, 5, true]], 13: ["UpscaleText", ["auto", ""], { prompt: [3, 1] }], 14: ["UpscaleInput", [], { samples: [4, 0] }],
  15: ["Upscale", ["magi2_refiner.safetensors", "refiner_w1t7_1step_r128\\adapters.pt", 1920, 1088, 7, "fixed"], { samples: [14, 0], positive: [13, 0], width: [12, 4], height: [12, 5] }],
  16: ["UpscaleSwitch", [false], { samples: [4, 0], upscale: [12, 6], upscaled: [15, 0] }],
  5: ["Decode", ["turbo_vae", "ear_vae.pyt", 512], { samples: [16, 0] }], 6: ["CreateVideo", [30], { images: [5, 0], audio: [5, 1], fps: [5, 2] }], 7: ["SaveVideo", ["a", "mp4", "auto", "auto"], { video: [6, 0] }],
};
const TEXT = { 3: ["TextEncode", ["auto", "A dog barks."]] }, SIZE = { width: [12, 0], height: [12, 1], seconds: [12, 2], fps: [12, 3] };
const sampler = (wires = {}, more = [true, false], steps = 8) => ({ 4: ["Sampler", [640, 352, 5, 12.5, steps, 42, "randomize", ...more], { model: [30, 0], text: [3, 0], ...SIZE, ...wires }] });
const usual = { ...HEAD, ...TEXT, ...sampler(), ...TAIL };

/** The new workflow as {type: [{name: value, name: "Type.output" of the node behind the wire}]}, after a check that every wire is whole. */
function seen({ nodes, links }) {
  const at = new Map(nodes.map(n => [n.id, n])), out = {};
  assert.equal(at.size, nodes.length, "two nodes with one number"); assert.equal(new Set(links.map(l => l[0])).size, links.length, "two wires with one number");
  for (const [id, from, slot, to, into] of links) { assert.ok(at.get(from)?.outputs[slot].links.includes(id), `wire ${id} has no beginning`); assert.equal(at.get(to)?.inputs[into].link, id, `wire ${id} has no end`); }
  for (const n of nodes) {
    assert.ok(!/^(darkshark)?MAGI2(?!Home)/.test(n.type), `${n.type} is still there`);
    const one = { id: n.id, mode: n.mode }, def = defs[n.type];
    let i = 0;
    for (const [name, [type, options = {}]] of Object.entries({ ...def?.input.required, ...def?.input.optional })) {
      if (!(Array.isArray(type) || ["INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "COMFY_DYNAMICCOMBO_V3"].includes(type))) continue;
      one[name] = n.widgets_values?.[i++];
      if (options.control_after_generate) one.control = n.widgets_values?.[i++];
    }
    for (const input of n.inputs) if (input.link) { const [, from, slot] = links.find(l => l[0] === input.link), a = at.get(from); one[input.name] = `${a.type}.${a.outputs[slot].name}`; if (/^refs|^image$|^references$/.test(input.name)) one[input.name] += " " + from; }
    (out[n.type] ??= []).push(one);
  }
  return out;
}
function become(parts, prefix) {
  const flow = saved(parts, prefix), before = JSON.stringify(flow), got = convert(flow, tables, defs);
  assert.equal(JSON.stringify(flow), before, "the workflow that came in was changed");
  assert.equal(got.pack, table.pack); assert.equal(got.kept.length, 0);
  return { ...seen(got.flow), said: got.lines.map(l => l.text).join("\n"), flow: got.flow };
}
const is = (node, want) => { for (const [name, value] of Object.entries(want)) assert.deepEqual(node[name], value, name); };

if (process.argv[2]) {                                               // files: do they become whole workflows, and which
  for (const file of process.argv.slice(2)) {
    const got = convert(read(file), tables, defs);
    if (Array.isArray(got.flow.nodes)) seen(got.flow);
    console.log(file.split("/").at(-1), "\n ", got.changed.map(c => `${c.title} -> ${c.to.join(" + ") || "gone"}`).join("\n  "), "\n ", got.lines.map(l => `${l.title}: ${l.text} [${l.value ?? ""}]`).join("\n  "));
  }
  process.exit();
}

// text to video with the upscale
let w = become(usual);
is(w.MAGI2HomeLoadModel[0], { id: 2, experts: "auto", ram_gb: 0, keep_ram: true });
is(w.MAGI2HomeLoadLoRA[0], { id: 30, lora_name: "mine.safetensors", strength_model: 1, skip_layers: "", first_step: 1, model: "MAGI2HomeLoadModel.model" });
is(w.MAGI2HomeTextEncode[0], { prompt: "A dog barks." }); assert.equal(w.MAGI2HomeTextEncode.length, 1);
is(w.MAGI2HomeEmptyLatent[0], { width: 640, height: 352, seconds: 5, fps: 12.5, vae: undefined });
is(w.MAGI2HomeKSampler[0], { id: 4, seed: 42, control: "randomize", steps: 8, sampler_name: "euler", model: "MAGI2HomeLoadLoRA.model", positive: "MAGI2HomeTextEncode.text", latent_image: "MAGI2HomeEmptyLatent.latent" });
is(w.MAGI2HomeRefiner[0], { mode: 0, seed: 7, control: "fixed", refiner: "auto", size: "about 2.1 times", samples: "MAGI2HomeKSampler.latent", positive: "MAGI2HomeTextEncode.text" });
is(w.MAGI2HomeDecode[0], { samples: "MAGI2HomeRefiner.samples", vae: "VAELoader.VAE", tile_size: 0 }); is(w.CreateVideo[0], { fps: "MAGI2HomeDecode.fps", audio: "MAGI2HomeDecode.audio" });
assert.equal(w.VAELoader.length, 1); assert.ok(!w.MAGI2HomeSmallSteps); assert.ok(!/reuse_references|small_start/.test(w.said));

// the upscale off: Refiner is bypassed, 25 fps
w = become({ ...usual, 12: ["ClipSize", [896, 512, 7.5, false]] });
is(w.MAGI2HomeRefiner[0], { mode: 4 }); is(w.MAGI2HomeEmptyLatent[0], { width: 896, height: 512, seconds: 7.5, fps: 25 });
// the switch alone, without Clip Size
const { width, height, ...alone } = TAIL[15][2];
w = become({ ...usual, 4: ["Sampler", [448, 256, 3, 12.5, 16, 1, "fixed", true, false], { model: [30, 0], text: [3, 0] }], 15: [...TAIL[15].slice(0, 2), alone], 16: ["UpscaleSwitch", [false], { samples: [4, 0], upscaled: [15, 0] }] });
is(w.MAGI2HomeEmptyLatent[0], { width: 448, height: 256, seconds: 3, fps: 12.5 }); is(w.MAGI2HomeDecode[0], { samples: "MAGI2HomeKSampler.latent" }); assert.match(w.said, /Refiner takes no width/);
w = become({ ...usual, 13: ["UpscaleText", ["auto", "Another text."]] });
assert.equal(w.MAGI2HomeTextEncode.length, 2); assert.equal(w.MAGI2HomeTextEncode[1].prompt, "Another text.");

// from a picture, with the size in nodes of its own
const picture = { 8: ["LoadImage", ["a.png", "image"]], 9: ["EncodeFrame", ["Wan2.2_VAE.pth", 640, 352], { image: [8, 0], width: [10, 0], height: [11, 0] }], 10: ["PrimitiveInt", [896, "fixed"]], 11: ["PrimitiveInt", [512, "fixed"]] };
w = become({ ...usual, ...picture, ...sampler({ first_frame: [9, 0] }), 12: ["ClipSize", [640, 352, 5, true], { width: [10, 0], height: [11, 0] }] });
is(w.MAGI2HomeEmptyLatent[0], { first_frame: "LoadImage.IMAGE", vae: "VAELoader.VAE", width: "PrimitiveInt.INT", height: "PrimitiveInt.INT", frame_fit: "crop" }); assert.equal(w.VAELoader.length, 1);
w = become({ ...usual, ...picture, 9: [...picture[9], 2], ...sampler({ first_frame: [9, 0] }) });
is(w.MAGI2HomeEmptyLatent[0], { first_frame: undefined, vae: undefined });                      // Encode First Frame was muted

// references: numbered as theirs were, pictures, videos, sounds, without the muted ones
const media = { 20: ["LoadImage", ["a.png", "image"]], 25: ["LoadImage", ["b.png", "image"]], 21: ["LoadVideo", ["a.mp4", "image"]], 22: ["LoadAudio", ["a.wav", ""]] }, both = { 3: [...TEXT[3], { references: [23, 0] }], 24: ["EncodeReferences", ["Wan2.2_VAE.pth", "ear_vae.pyt"], { references: [23, 0] }], ...sampler({ ref_latents: [24, 0] }, [true, true], 17) };
const grown = { "images.image_0": [20, 0], "audios.audio_0": [22, 0], "videos.video_0": [21, 0], "images.image_10": [25, 0] };
w = become({ ...usual, ...media, 23: ["References", [false], grown], ...both });
is(w.MAGI2HomeReferences[0], { "refs.ref_1": "LoadImage.IMAGE 20", "refs.ref_2": "LoadImage.IMAGE 25", "refs.ref_3": "LoadVideo.VIDEO 21", "refs.ref_4": "LoadAudio.AUDIO 22", video_sound: false, several_pictures: "one reference each" });
is(w.MAGI2HomeTextEncode[0], { references: "MAGI2HomeReferences.references 23" }); is(w.MAGI2HomeEncodeReferences[0], { references: "MAGI2HomeReferences.references 23", vae: "VAELoader.VAE", loudest: -31 });
is(w.MAGI2HomeKSampler[0], { ref_latents: "MAGI2HomeEncodeReferences.ref_latents", model: "MAGI2HomeSmallSteps.model" }); is(w.MAGI2HomeSmallSteps[0], { small_steps: 8, scale: 0.725, vae: "VAELoader.VAE", model: "MAGI2HomeLoadLoRA.model" });
assert.match(w.said, /reuse_references/); assert.match(w.said, /small_start/);
w = become({ ...usual, ...media, 21: ["LoadVideo", [""], {}, 2], 23: ["References", [true], grown], ...both });
is(w.MAGI2HomeReferences[0], { "refs.ref_3": "LoadAudio.AUDIO 22", "refs.ref_4": "LoadVideo.VIDEO 21" });
// the older reference nodes, one behind the other
for (const [more, order] of [[{}, [20]], [{ image_2: [25, 0] }, [20, 25]], [{ image_3: [25, 0] }, [20, 25]], [{ image_2: [25, 0], image_4: [26, 0] }, [20, 25, 26]], [{ image_2: [25, 0], image_3: [26, 0], image_4: [27, 0] }, [20, 25, 26, 27]], [{ image_3: [26, 0], image_4: [27, 0] }, [20, 26, 27]]]) {
  const shots = { ...media, 26: ["LoadImage", ["c.png", "image"]], 27: ["LoadImage", ["d.png", "image"]] };
  w = become({ ...usual, ...shots, 40: ["ReferenceVideo", [25, false], { video: [21, 0], audio: [22, 0] }], 41: ["ReferenceImage", [], { image: [20, 0], references: [40, 0], ...more }], 23: ["ReferenceAudio", [], { audio: [22, 0], references: [41, 0] }], ...both });
  const chain = [];
  for (let at = w.MAGI2HomeReference.find(n => n.id === 23); at; at = w.MAGI2HomeReference.find(n => at.references?.endsWith(" " + n.id))) chain.unshift(at);
  assert.equal(chain.length, order.length + 2); assert.deepEqual(chain.slice(1, -1).map(n => Number(n.image.split(" ")[1])), order);
  is(chain[0], { video: "LoadVideo.VIDEO", audio: "LoadAudio.AUDIO", fps: 25, video_sound: false }); is(chain.at(-1), { audio: "LoadAudio.AUDIO" });
}

// the memory
for (const [node, ram_gb, keep_ram] of [[["MaxRAM", [104, false]], 96, false], [["MaxRAM", [8, true]], 1, true], [["BlockSwap", [16, 512, true, true, 0, 0]], 0, true], [["BlockSwap", [16, 512, true, true, 60, 4]], 60, true], [["FastMemory", [200, 104, 24, false, 64, 4096, true, true]], 200, false]])
  is(become({ ...usual, 1: node }).MAGI2HomeLoadModel[0], { ram_gb, keep_ram, card_gb: -1 });
is(become({ ...usual, 30: [...HEAD[30], 4] }).MAGI2HomeLoadLoRA[0], { mode: 4 });                // the LoRA stays bypassed

// their note speaks of their buttons
const flow = saved(usual); flow.nodes.push({ id: 31, type: "MarkdownNote", pos: [0, 0], size: [400, 500], flags: {}, order: 0, mode: 0, inputs: [], outputs: [], properties: {}, widgets_values: ["Double-click *Setup.bat*."] }, { id: 50, type: "MarkdownNote", pos: [0, 900], size: [400, 500], flags: {}, order: 0, mode: 0, inputs: [], outputs: [], properties: {}, widgets_values: ["My own."] });
const notes = convert(flow, tables, defs).flow.nodes.filter(n => n.type === "MarkdownNote").map(n => n.widgets_values[0]); assert.match(notes[0], /Empty Latent/); assert.equal(notes[1], "My own.");

// the same nodes under the names of ComfyUI-MAGI2Wrapper, of which Alissonerdx's pack has two as well
const plain = { 1: ["BlockSwap", [16, 512, true, true]], 2: HEAD[2], ...TEXT, 4: ["Sampler", [640, 352, 5, 25, 16, 42, "fixed"], { model: [2, 0], text: [3, 0] }], 5: ["Decode", TAIL[5][1], { samples: [4, 0] }], 6: TAIL[6], 7: TAIL[7] };
w = become(plain, "MAGI2");
is(w.MAGI2HomeEmptyLatent[0], { fps: 25 }); is(w.MAGI2HomeDecode[0], { samples: "MAGI2HomeKSampler.latent" });
console.log("workflows for darkshark's MAGI-2 and ComfyUI-MAGI2Wrapper become ours");

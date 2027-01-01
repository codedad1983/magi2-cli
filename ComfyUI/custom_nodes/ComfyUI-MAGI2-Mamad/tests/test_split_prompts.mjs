// Run with node tests/test_split_prompts.mjs. What counts as a list of prompts, and what stays one prompt.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const { find } = await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/split_prompts.js", import.meta.url), "utf8")));
const cat = "A cat pushes a glass off the table and looks at it.", wave = "A wave breaks over a lighthouse at night, in the storm.", fox = "A fox crosses the snow, slowly, from left to right.";
const is = (text, by, sure, prompts = [cat, wave, fox]) => assert.deepEqual(find(text), { by, sure, prompts }, text);
const one = text => assert.equal(find(text), null, text);

is(`${cat}\n---\n\n  -----  \n${wave}\r\n---\r\n${fox}\n---\n`, "line", true);
is(JSON.stringify([cat, wave, fox]), "json", true);
is(JSON.stringify([cat, wave, fox].map((prompt, i) => ({ title: `T${i}`, prompt }))), "json", true);
is("Here you go:\n```json\n" + JSON.stringify({ model: "x", prompts: [cat, wave, fox] }, null, 2) + "\n```\nHave fun!", "json", true);
is(`Prompt 1: ${cat}\nPrompt 2: ${wave}\nPrompt 3: ${fox}`, "prompt", true);
is(`Here are three prompts:\n\n**Prompt 1: The Cat**\n${cat}\n\n**Prompt 2: The Wave**\n${wave}\n\n**Prompt 3: The Fox**\n${fox}\n\nLet me know if you want more!`, "prompt", true);
is(`Sure!\n\n### Prompt 1 – The Cat\n\n"${cat}"\n\n---\n\n### Prompt 2 – The Wave\n\n"${wave}"\n\n---\n\n### Prompt 3 – The Fox\n\n"${fox}"\n\n---\n\nWould you like longer ones?`, "prompt", true);
is(`**Prompt 1**\n\`\`\`\n${cat}\n\`\`\`\n**Prompt 2**\n\`\`\`\n${wave}\n\`\`\`\nAnd\n\`\`\`text\n${fox}\n\`\`\``, "prompt", true);
is(`1. ${cat}\n2. ${wave}\n3. ${fox}`, "number", false);
is(`Three ideas:\n\n1) **The Cat**\n${cat}\n\n2) **The Wave**\n${wave}\n\n3) **The Fox**\n${fox}`, "number", false);
is(`${cat}\n\n${wave}\n\n\n${fox}`, "paragraph", false);
is(`${cat}\n${wave}\n${fox}`, "row", false);
is(`- ${cat}\n- ${wave}\n- ${fox}`, "row", false);
is("Prompt 1:\nSHOT 1: She runs.\nSHOT 2: She stops.\nPrompt 2:\nSHOT 1: It rains.", "prompt", true, ["SHOT 1: She runs.\nSHOT 2: She stops.", "SHOT 1: It rains."]);

one(""); one(null); one(cat); one("cat"); one(`${cat} ${wave}`);
one(`SHOT 1: ${cat}\n\nSHOT 2: ${wave}\n\nSHOT 3: ${fox}`);
one(`**Shot 1 (0-3 s):** ${cat}\n\n**Shot 2:** ${wave}`);
one(`A tavern at night, in one take of the room and its people.\n\nCamera: it follows the woman to the table.\n\nAudio: rain on the windows and quiet voices.`);
one(`${cat}\n\n[00:03 - 00:05] ${wave}`); one(`0-3s: ${cat}\n3-5s: ${wave}`);
one(`${cat}\n\nNo music.`);                                              // a short last line belongs to it
one("In 2. gear\n5. is not a list"); one("{broken"); one("[1, 2]");
assert.equal(find(`SHOT 1: ${cat}\n---\nSHOT 2: ${wave}`).sure, false);  // --- between the shots of one prompt: asked
one(`Shot 1. ${cat}\n\nShot 2. ${wave}`);

// the JSON of Sand.ai's prompt helper: its shots are not prompts, but a list of it is a list
const words = { global_layer: { context: cat }, dynamic_layer: { timeline_segments: [{ description: wave }, { description: fox }] } }, picture = { global_caption: { core_caption: cat }, shot_timeline: [{ description: wave }, { description: fox }], audio_event_timeline: [] };
for (const json of [words, picture, { prompt: words }]) for (const text of [JSON.stringify(json), JSON.stringify(json, null, 2), "Here:\n```json\n" + JSON.stringify(json, null, 2) + "\n```\nHave fun!", `Here is your prompt, as you asked for it:\n\n${JSON.stringify(json, null, 2)}\n\nLet me know if you want another one!`]) one(text);
const both = [words, picture].map(json => JSON.stringify(json, null, 2));
is(JSON.stringify([words, picture]), "json", true, both); is(JSON.stringify({ prompts: [words, picture] }), "json", true, both); is(both.join("\n---\n"), "line", true, both);
console.log("ok");

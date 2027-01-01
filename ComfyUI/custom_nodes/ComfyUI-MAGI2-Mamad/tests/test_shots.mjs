// Run with node tests/test_shots.mjs. The length and the people that a prompt speaks of.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const { read, first, compare, named } = await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/shots.js", import.meta.url), "utf8")));
const main = JSON.parse(readFileSync(new URL("../workflows/magi2_home_main.json", import.meta.url), "utf8")).nodes, prompt = main.find(n => n.type === "MAGI2HomeTextEncode").widgets_values[1];

assert.equal(read(prompt).seconds, 30); assert.deepEqual(read(prompt).shots.map(s => s.end), [8, 18, 30]);
assert.equal(compare(prompt, 30), null); assert.equal(compare(prompt, 29.5), null);
assert.deepEqual(compare(prompt, 5), { seconds: 30, shots: 1, until: 8 });
assert.deepEqual(compare(prompt, 18), { seconds: 30, shots: 2, until: 18 });
const short = first(prompt, 1);
assert.match(short, /Duration: 8 seconds/); assert.match(short, /SHOT 1/); assert.doesNotMatch(short, /SHOT [23]|duck as big|Office Chair/); assert.match(short, /NEGATIVE CONSTRAINTS:/); assert.match(short, /AUDIO:/);
assert.doesNotMatch(short, /chair|squeak|three contests|duck/i);          // nothing of the other shots, neither in AUDIO nor in SUBJECT
assert.equal(compare(short, 8), null); assert.deepEqual(compare(short, 30), { seconds: 8 });
assert.equal(read(first(prompt, 2)).seconds, 18);

assert.equal(read("A cat jumps."), null); assert.equal(read("SHOT 1: She runs.\nSHOT 2: She stops."), null);
assert.equal(read("Duration: 12 seconds\nA cat."). seconds, 12); assert.deepEqual(compare("Duration: 12 seconds\nA cat.", 5), { seconds: 12 });
assert.equal(read("**Shot 1 (0-3 s):** A.\n**Shot 2 (3-6 s):** B.").seconds, 6); assert.equal(first("**Shot 1 (0-3 s):** A.\n\n**Shot 2 (3-6 s):** B.", 1), "**Shot 1 (0-3 s):** A.");
assert.equal(read("Shot 1 (0-3 s) A.\nShot 2 (10-12 s) B."), null);        // not one after the other: not understood, so nothing is said

const bruno = named(prompt, "ref_1: Bruno");
assert.match(bruno, /^ref_1 Named \[Bruno\]: real face and body, consistent throughout\.$/m); assert.doesNotMatch(bruno, /grey moustache and red cheeks/); assert.equal(bruno.split("\n").length, prompt.split("\n").length);
assert.equal(named(bruno, "ref_1: Bruno"), null); assert.equal(named(prompt, "ref_1: Anna"), null); assert.equal(named(prompt, "Load Image"), null);
console.log("ok");

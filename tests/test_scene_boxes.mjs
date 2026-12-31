// The scenes as boxes: the text becomes the boxes and the same text again. After 'scene again', 'run' goes back to 'next scene'. node tests/test_scene_boxes.mjs
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

globalThis.api = new EventTarget(); globalThis.say = text => text; globalThis.record = () => {};
let saver;
const scenes = { comfyClass: "MAGI2HomeScenes", widgets: [{ name: "run", value: "scene again" }, { name: "scene", value: 2 }] };
globalThis.app = { graph: { id: "w" }, registerExtension() {} }; globalThis.find = () => saver;
const { parts, together, withStill, Film } = await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/scenes.js", import.meta.url), "utf-8").replace(/^import .*$/gm, "") + "\nexport { Film };"));

const written = "seconds: 5\nA keeper.\nHe looks.\n\n---\n\nseconds: 5\nA whale.";                              // as engine/idea.py writes it
assert.deepEqual(parts(written), [{ seconds: "5", text: "A keeper.\nHe looks." }, { seconds: "5", text: "A whale." }]);
assert.equal(together(parts(written)), written);                    // unchanged, so it isn't sent back and nothing is made again
assert.deepEqual(parts("cut: yes\r\nseconds: 2.5s\r\nseed: 7\r\nNight.\r\n -----\t\r\n\r\n---\r\nseconds: 3, seed: 9\r\nDay -- there --- friend"), [{ seconds: "2.5", text: "cut: yes\nseed: 7\nNight." }, { seconds: "", text: "seconds: 3, seed: 9\nDay -- there --- friend" }]);
assert.deepEqual(parts("A clock.\nseconds: 5"), [{ seconds: "", text: "A clock.\nseconds: 5" }]);                 // in the middle of a prompt it is a word like any other
assert.deepEqual(parts(" \n---\n"), []); assert.deepEqual(parts(undefined), []);
assert.equal(together([{ seconds: "5", text: "A." }, { seconds: "", text: "" }]), "seconds: 5\nA.\n\n---\n\n");
assert.equal(parts(together([{ seconds: "5", text: "A." }, { seconds: "5", text: " " }, { seconds: "", text: "B." }])).length, 2);     // an empty box is no scene

// a still: chosen by its number, by the name of a picture, or none. The other lines and the text stay
assert.equal(withStill("A.\nB.", 3), "still: 3\nA.\nB."); assert.equal(withStill("still: 3\nA.", "my cat.png"), "still: my cat.png\nA."); assert.equal(withStill("cut: yes\nstill: my cat (1).png\nA."), "cut: yes\nA.");
assert.equal(withStill("seed: 7, still: 2\nstill: 4\nA.", 5), "still: 5\nseed: 7, \nA."); assert.equal(withStill("Still water runs.\nstill: 3"), "Still water runs.\nstill: 3");
assert.deepEqual(parts("still: my cat.png\nseconds: 4\nA."), [{ seconds: "4", text: "still: my cat.png\nA." }]);

saver = { inputs: [{ name: "scene", link: 1 }], graph: { links: { 1: { origin_id: 3 } }, getNodeById: () => scenes } };
const done = (output, workflow_id = "w") => api.dispatchEvent(Object.assign(new Event("executed"), { detail: { node: "9", workflow_id, output } })), run = scenes.widgets[0];
done({ images: [] }); assert.equal(run.value, "scene again");
done({ scene_again: [1] }); assert.equal(run.value, "scene again");  // another scene was chosen meanwhile
done({ scene_again: [2] }, "other"); assert.equal(run.value, "scene again");
done({ scene_again: [2] }); assert.equal(run.value, "next scene");
run.value = "still again"; done({ scene_again: [2] }); assert.equal(run.value, "next scene");
run.value = "all scenes"; done({ scene_again: [2] }); assert.equal(run.value, "all scenes");
// the grey number in the boxes is the node's own 'seconds', also after it was changed
const row = { state: { dataset: { now: "" } }, seconds: { placeholder: "5" } }, film = { node: { comfyClass: "MAGI2HomeScenes" }, rows: [row], scenes: [{ text: "" }], states: [], value: () => 8 };
film.pictures = () => {}; Film.prototype.mark.call(film); assert.equal(row.seconds.placeholder, "8");
console.log("all right");

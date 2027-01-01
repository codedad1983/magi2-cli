// Choose Picture: a click chooses, a second one takes it back. node tests/test_choose.mjs
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
globalThis.api = new EventTarget(); globalThis.app = { registerExtension() {} };
const { clicked } = await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/choose.js", import.meta.url), "utf-8").replace(/^import .*$/gm, "")));
assert.equal(clicked(0, 3), 3); assert.equal(clicked(3, 3), 0); assert.equal(clicked("2", 2), 0); assert.equal(clicked(2, 1), 1);
console.log("all right");

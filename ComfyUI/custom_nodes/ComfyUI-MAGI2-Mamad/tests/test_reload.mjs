// A page that stayed open over an update says so once. node tests/test_reload.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

let extension, again, version = "2.8.7", said = [], reloaded = 0;
globalThis.app = { registerExtension: e => extension = e };
globalThis.api = { addEventListener: (name, then) => { assert.equal(name, "reconnected"); again = then; }, fetchApi: async () => version ? { ok: true, json: async () => ({ version }) } : { ok: false } };
globalThis.notice = (...words) => said.push(words);
globalThis.say = (text, ...values) => typeof text === "string" ? text : String.raw(text, ...values);
Object.defineProperty(globalThis, "location", { value: { reload: () => reloaded++ }, configurable: true });
await import("data:text/javascript," + encodeURIComponent(readFileSync(new URL("../web/reload.js", import.meta.url), "utf8").replace(/^import .*$/gm, "")));

await extension.setup();
await again();                                                       // restarted, nothing new
version = null; await again();                                       // an older version that doesn't answer
assert.equal(said.length, 0);
version = "2.8.8"; await again(); await again();
assert.equal(said.length, 1);
assert.match(said[0][0], /2\.8\.8/);
said[0][2][1]();
assert.equal(reloaded, 1);
console.log("all right");

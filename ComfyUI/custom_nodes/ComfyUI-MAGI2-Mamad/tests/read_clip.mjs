// node tests/read_clip.mjs FILE ...: what 'Copy settings from a file' on 'Save Clip' makes of these clips, as JSON.
import { openAsBlob, readFileSync } from "node:fs";
import vm from "node:vm";
import { say } from "../web/words.js";
const env = { say, app: { registerExtension() {} }, TextDecoder, DataView, Uint8Array };
vm.runInNewContext(readFileSync(new URL("../web/discord.js", import.meta.url), "utf8").replace(/^import .*$/gm, ""), env);
const out = [];
for (const file of process.argv.slice(2)) out.push(await env.fromFile(await openAsBlob(file)));
console.log(JSON.stringify(out));

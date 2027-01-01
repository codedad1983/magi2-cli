// 'Decode' from a workflow older than 2.8.9 keeps ComfyUI's slower way, see continued.js. This says so once, and one press takes the faster one. Only on cards where auto is faster: of() in engine/fast_vae.py.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { missing } from "./better_join.js";
import { change } from "./graph.js";
import { Row } from "./row.js";
import { say } from "./words.js";

/** RTX 50 and RTX PRO of the same chip. Not RTX 5000 Ada or Quadro RTX 5000. */
export const faster = card => /GeForce RTX 50\d\d|RTX PRO \d{4}/.test(card ?? "");

let asked;
const card = () => asked ??= (async () => {
  try {
    return (await (await api.fetchApi("/system_stats")).json()).devices[0].name;
  } catch {
    asked = null;                                                    // asked again with the next workflow
    return "";
  }
})();

app.registerExtension({
  name: "MAGI2Home.FasterDecode",
  nodeCreated(node) {
    if (node.comfyClass !== "MAGI2HomeDecode") return;
    const { onConfigure } = node;
    let row, turn = 0;
    node.onConfigure = function (saved) {
      const result = onConfigure?.apply(this, arguments), pairs = missing(this, saved, { decoding: "auto" }), mine = ++turn;
      if (pairs.length || row) setTimeout(async () => {              // after continued.js has filled in the old value
        const yes = pairs.length && faster(await card());
        if (!this.graph || mine !== turn) return;                    // removed or loaded anew meanwhile
        const old = yes ? pairs.filter(([w, value]) => w.value !== value) : [];
        if (!old.length) return row?.say("");
        row ??= new Row(this, "faster_decode");
        row.say(say("Older workflow: Decode works the slower way."), [say("Make it faster"), () => { change(this, ...old); row.say(""); }, say("Sets decoding to auto, with nearly the same picture. Ctrl+Z undoes it.")]);
      });
      return result;
    };
  },
});

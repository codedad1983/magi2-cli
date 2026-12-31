// A line of text under a node, after a clip. The classic look draws it below the node, without changing its size, widgets or saved workflow. Nodes 2.0 never calls onDrawForeground: there it is a line in the node.
import { Row } from "./row.js";

const lines = new WeakMap(), rows = new WeakMap();
const modern = () => !!globalThis.LiteGraph?.vueNodesMode;

export function caption(node, text) {
  if (!lines.has(node)) {
    const draw = node.onDrawForeground;
    node.onDrawForeground = function (ctx) {
      const result = draw?.apply(this, arguments), line = lines.get(this);
      if (line && !this.flags?.collapsed && !modern()) {
        ctx.save();
        ctx.font = "12px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#252525";
        ctx.fillRect(0, this.size[1] + 3, this.size[0], 19);
        ctx.fillStyle = "#eee";
        ctx.fillText(line, this.size[0] / 2, this.size[1] + 13, this.size[0] - 8);
        ctx.restore();
      }
      return result;
    };
  }
  lines.set(node, text ?? "");
  if (modern() && text && !rows.has(node)) rows.set(node, new Row(node, "magi2_caption"));
  rows.get(node)?.say(modern() ? text : "");                         // the other look was switched on: only one of the two shows it
  node.setDirtyCanvas?.(true, true);
}

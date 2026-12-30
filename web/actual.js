// The run's estimate includes encoding and decoding. Compare just the steps, timed on both sides.
import { say } from "./words.js";
const SAMPLERS = new Set(["MAGI2HomeSampler", "MAGI2HomeKSampler", "MAGI2HomeKSamplerAdvanced"]);
const valid = n => Number.isFinite(n) && n >= 0;

function duration(s) {
  if (s > 0 && s < 0.1) return "<" + say`${0.1}s`;
  if (s < 10) return say`${+s.toFixed(1)}s`;
  const n = Math.round(s);
  const m = Math.floor(n / 60), rest = n % 60;
  return !m ? say`${n}s` : rest ? say`${m}m${rest}s` : say`${m}m`;
}

function sampler(graph, id) {
  let node;
  for (const part of String(id).split(":")) {
    node = graph?.getNodeById?.(part) ?? graph?.nodes?.find(n => String(n.id) === part);
    graph = node?.subgraph;
  }
  return SAMPLERS.has(node?.comfyClass) ? node : null;
}

// A caption below the node, without changing its size, widgets or saved workflow.
const captions = new WeakMap();
function display(node, line) {
  if (!captions.has(node)) {
    const draw = node.onDrawForeground;
    node.onDrawForeground = function (ctx) {
      const result = draw?.apply(this, arguments);
      const text = captions.get(this);
      if (text && !this.flags?.collapsed) {
        ctx.save();
        ctx.font = "12px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#252525";
        ctx.fillRect(0, this.size[1] + 3, this.size[0], 19);
        ctx.fillStyle = "#eee";
        ctx.fillText(text, this.size[0] / 2, this.size[1] + 13, this.size[0] - 8);
        ctx.restore();
      }
      return result;
    };
  }
  captions.set(node, line);
  node.setDirtyCanvas?.(true, true);
}

export function installActual(app, api) {
  const root = () => app.rootGraph ?? app.graph;
  const estimates = new Map();
  let graph;
  api.addEventListener("execution_start", () => {
    graph = root();
    estimates.clear();
  });
  api.addEventListener("executed", ({ detail }) => {
    const news = detail?.output?.magi2_estimate?.[0];
    if (news?.sampler == null || graph !== root()) return;
    const node = sampler(graph, news.sampler);
    if (node) estimates.set(node, news.steps_s);
  });
  api.addEventListener("magi2_home_actual", ({ detail }) => {
    if (!detail || graph !== root()) return;
    const node = sampler(graph, detail.node);
    const { total_s, wait_s, steps_s } = detail;
    if (!node || !valid(total_s) || !valid(wait_s)) return;
    let line = say`Total ${duration(total_s)} · SSD wait ${duration(wait_s)}`;
    const expected = estimates.get(node);
    if (valid(expected) && expected > 0 && valid(steps_s)) line += ` · ${say`Steps ${duration(steps_s)} vs ${duration(expected)} est.`}`;
    display(node, line);
    let block = graph;                                                // the same line below the block that holds the sampler
    for (const part of String(detail.node).split(":").slice(0, -1)) {
      const host = block?.getNodeById?.(part);
      if (host) display(host, line);
      block = host?.subgraph;
    }
  });
}

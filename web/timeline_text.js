// The timeline of 'Prompt' as text and as blocks, and where a drag ends. No page needed: tests/test_timeline.mjs. prompt_node.py, read_timeline, reads the same text.
export const ROWS = ["action", "speech", "camera"];
export const LEAST = .3, STEP = .1, SPEAKS = 2.5;                        // seconds, seconds, spoken words a second
const AT = String.raw`((?:\d+:)?\d+(?:[.,]\d+)?)\s*(?:s|sec|seconds)?`;
const LENGTH = new RegExp(`^${AT}$`, "i"), CUT = new RegExp(`^${AT}\\s*:?\\s*cut$`, "i"), BLOCK = new RegExp(`^${AT}\\s*(?:-|–|to)\\s*${AT}\\s*(action|speech|camera)\\s*:\\s*(.*)$`, "i");
export const tidy = x => Math.round(x * 100) / 100;
const grid = x => tidy(Math.round(x / STEP) * STEP);
const number = text => { const [rest, minutes] = text.replace(",", ".").split(":").reverse(); return tidy(Number(minutes ?? 0) * 60 + Number(rest)); };
export const clone = t => ({ ...t, blocks: t.blocks.map(b => ({ ...b })), cuts: [...t.cuts] });

/** { seconds, blocks: [{ row, start, end, text }], cuts, other }. other: lines that are nothing of this, they stay where they are. */
export function read(text) {
  const t = { seconds: 0, blocks: [], cuts: [], other: [] };
  for (const line of String(text ?? "").split(/\r?\n/).map(l => l.trim())) {
    let m;
    if ((m = line.match(BLOCK))) {
      const [start, end] = [number(m[1]), number(m[2])].sort((a, b) => a - b);
      t.blocks.push({ row: m[3].toLowerCase(), start, end, text: m[4] });
    } else if ((m = line.match(CUT))) t.cuts.push(number(m[1]));
    else if (!t.blocks.length && (m = line.match(LENGTH))) t.seconds = number(m[1]);
    else if (t.blocks.length) t.blocks.at(-1).text += `\n${line}`;
    else if (line) t.other.push(line);
  }
  for (const b of t.blocks) b.text = b.text.trim();
  return t;
}

export const empty = t => !t.blocks.length && !t.cuts.length && !t.other.length;
export const latest = t => Math.max(0, ...t.blocks.map(b => b.end), ...t.cuts);

/** The text. "" as long as there is nothing: then the prompt stays what it was. */
export function write(t) {
  if (empty(t)) return "";
  const order = [...t.blocks].sort((a, b) => a.start - b.start || ROWS.indexOf(a.row) - ROWS.indexOf(b.row));
  // cuts before the blocks: a line below a block would belong to its words
  return [...t.other, ...(t.seconds ? [`${t.seconds} s`] : []), ...[...new Set(t.cuts)].sort((a, b) => a - b).map(c => `${c} cut`), ...order.map(b => `${b.start}-${b.end} ${b.row}: ${b.text}`.trimEnd())].join("\n");
}

/** The free parts of a row: [[from, to]] */
export function gaps(t, row, without) {
  const found = [];
  let at = 0;
  for (const b of t.blocks.filter(b => b.row === row && b !== without).sort((a, b) => a.start - b.start)) {
    if (b.start > at) found.push([at, b.start]);
    at = Math.max(at, b.end);
  }
  const end = Math.max(t.seconds, without?.end ?? 0);
  if (end > at) found.push([at, end]);
  return found;
}

/** A new block: in the free part behind the last block, else in the largest one. In a full row the longest block gives its second half. at: the second that was pressed. */
export function add(t, row, at) {
  const free = gaps(t, row).filter(([a, b]) => b - a >= LEAST), last = Math.max(0, ...t.blocks.filter(b => b.row === row).map(b => b.end));
  const gap = (at != null ? free.find(([a, b]) => at >= a && at < b) : free.find(([a, b]) => a >= last && b - a >= 1)) ?? free.sort((x, y) => (y[1] - y[0]) - (x[1] - x[0]))[0];
  let start, end;
  if (gap) {
    start = at != null && at >= gap[0] && at < gap[1] ? Math.min(grid(at), tidy(gap[1] - LEAST)) : gap[0];
    start = Math.max(gap[0], start);
    end = Math.min(gap[1], tidy(start + 3));
    if (gap[1] - end < 1) end = gap[1];                                  // no crumbs
  } else {
    const long = t.blocks.filter(b => b.row === row).sort((a, b) => (b.end - b.start) - (a.end - a.start))[0];
    if (!long || long.end - long.start < 2 * LEAST) return null;
    [start, end] = [grid((long.start + long.end) / 2), long.end];
    long.end = start;
  }
  const block = { row, start, end, text: "" };
  t.blocks.push(block);
  return block;
}

/** A new cut: where an action changes nearest to the middle of the longest shot, else in that middle. */
export function addCut(t) {
  const edges = [0, ...[...t.cuts].sort((a, b) => a - b), t.seconds], parts = edges.slice(1).map((b, i) => [edges[i], b]).sort((x, y) => (y[1] - y[0]) - (x[1] - x[0]));
  const [from, to] = parts[0], middle = (from + to) / 2;
  if (to - from < 2 * LEAST) return null;
  const near = t.blocks.filter(b => b.row === "action").flatMap(b => [b.start, b.end]).filter(x => x >= from + LEAST && x <= to - LEAST).sort((a, b) => Math.abs(a - middle) - Math.abs(b - middle));
  const cut = near[0] ?? grid(middle);
  t.cuts.push(cut);
  return cut;
}

/** The edge of another block, a cut or an end of the clip, if one is at most `near` seconds away. Else null. */
function edge(t, x, near, without) {
  const best = [0, t.seconds, ...t.cuts.filter(c => c !== without), ...t.blocks.filter(b => b !== without).flatMap(b => [b.start, b.end])].sort((a, b) => Math.abs(a - x) - Math.abs(b - x))[0];
  return near && Math.abs(best - x) <= near ? best : null;
}
export const snap = (t, x, near, without) => edge(t, x, near, without) ?? grid(x);

/** Moves a block, or one of its ends, to a second. It never lies on another block of its row, and may jump over it into a free part. */
export function drag(t, block, what, second, near = 0) {
  if (what === "move") {
    const long = tidy(block.end - block.start), edges = [edge(t, second, near, block), edge(t, second + long, near, block)];
    const want = [edges[0], edges[1] === null ? null : tidy(edges[1] - long)].filter(x => x !== null).sort((a, b) => Math.abs(a - second) - Math.abs(b - second))[0] ?? grid(second);
    const spots = gaps(t, block.row, block).filter(([a, b]) => b - a >= long - .001).map(([a, b]) => Math.min(Math.max(a, want), tidy(b - long))).sort((a, b) => Math.abs(a - want) - Math.abs(b - want));
    if (!spots.length) return;
    block.start = tidy(spots[0]);
    block.end = tidy(block.start + long);
    return;
  }
  const row = t.blocks.filter(b => b.row === block.row && b !== block), to = snap(t, second, near, block);
  if (what === "start") block.start = tidy(Math.min(Math.max(to, 0, ...row.filter(b => b.end <= block.start + .001).map(b => b.end)), Math.max(0, block.end - LEAST)));
  else block.end = tidy(Math.max(Math.min(to, Math.max(t.seconds, block.end), ...row.filter(b => b.start >= block.end - .001).map(b => b.start)), block.start + LEAST));
}

/** Moves the cut with this number. */
export function dragCut(t, i, second, near = 0) {
  t.cuts[i] = Math.min(Math.max(STEP, snap(t, second, near, t.cuts[i])), Math.max(STEP, tidy(t.seconds - STEP)));
}

/** Spoken words. Who speaks, and how, doesn't count. In Chinese, Japanese and Korean two signs count as a word. */
export function words(text) {
  return text.split("\n").reduce((sum, line) => {
    const said = line.replace(/^[^"“„«「:：]{1,120}[:：](?=\s|["“„«「]|$)\s*|^[^"“„«「:：]{1,120}：/, ""), signs = said.match(/[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/g)?.length ?? 0;
    return sum + Math.ceil(signs / 2) + (said.replace(/[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/g, " ").match(/[\p{L}\p{N}][\p{L}\p{N}'’-]*/gu)?.length ?? 0);
  }, 0);
}

/** null, or { words, fits, needs, room: [start, end] or null }: more words than one says in this time */
export function crowded(t, block) {
  if (block.row !== "speech") return null;
  const many = words(block.text), long = block.end - block.start, fits = Math.floor(long * SPEAKS + .001);
  if (many <= long * SPEAKS * 1.15 + .5) return null;
  const needs = Math.ceil(many / SPEAKS * 10) / 10, gap = gaps(t, "speech", block).find(([a, b]) => a <= block.start + .001 && b >= block.end - .001);
  const room = gap && gap[1] - gap[0] >= needs ? [tidy(Math.min(block.start, gap[1] - needs)), 0] : null;
  if (room) room[1] = tidy(room[0] + needs);
  return { words: many, fits, needs, room };
}

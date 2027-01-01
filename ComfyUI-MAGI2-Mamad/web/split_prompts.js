// Finds the prompts in a pasted list. sure: the text itself says where each one begins. Otherwise one prompt may just have several parts, and the person is asked.
const FEWEST = 2;
const tidy = text => {
  let t = String(text ?? "").trim().replace(/^>\s?/gm, "").replace(/^\*\*([^*]+)\*\*$/s, "$1").trim();
  const pair = { '"': '"', "“": "”", "«": "»", "„": "“" }[t[0]];
  if (pair && t.length > 2 && t.endsWith(pair) && !t.slice(1, -1).includes(t[0])) t = t.slice(1, -1).trim();
  return t;
};
const some = parts => { const found = parts.map(tidy).filter(Boolean); return found.length >= FEWEST ? found : null; };

/** The JSON of Sand.ai's prompt helper is one prompt, with all its lists. Python turns it into headings: rendered() in prompt_node.py. */
export const helper = text => /["“”](global_layer|dynamic_layer|global_caption|shot_timeline|audio_event_timeline)["“”]\s*:/.test(text);
const caption = value => value && typeof value === "object" && !Array.isArray(value) && helper(Object.keys(value).map(key => `"${key}":`).join());

/** ["…", "…"], [{ "prompt": "…" }, …] or { "prompts": […] } */
function json(text) {
  if (!/^[[{]/.test(text)) return null;
  let value;
  try { value = JSON.parse(text); } catch { return null; }
  if (caption(value)) return null;
  if (!Array.isArray(value)) value = Object.values(value ?? {}).find(Array.isArray);
  const one = v => typeof v === "string" ? v : caption(v) || caption(v?.prompt) ? JSON.stringify(v, null, 2) : ["prompt", "text", "description"].map(k => v?.[k]).find(t => typeof t === "string");
  const found = value?.map(one);
  return found?.every(Boolean) ? some(found) : null;
}

/** The parts behind the lines that `mark` finds with 1, 2, 3 … What stands before the first is an assistant's greeting. */
function counted(text, mark) {
  const at = [...text.matchAll(mark)];
  if (at.length < FEWEST || at.some((m, i) => Number(m[1]) !== Number(at[0][1]) + i) || Number(at[0][1]) > 1) return null;
  return at.map((m, i) => text.slice(m.index + m[0].length, at[i + 1]?.index));
}

/** An assistant's last words, below the last prompt. */
const goodbye = text => text.replace(/\n\s*\n(?=[^\n]*$)(?:let me know|would you like|do you want|feel free|i hope|if you(?:'d| would)? (?:like|want)|want me to)[^\n]*$/i, "");
/** "Prompt 1: The cat" above the prompt itself is a title. */
const untitled = part => {
  const [first, ...rest] = part.replace(/^[\s*_#:.–—-]+/, "").split("\n"), body = rest.join("\n").trim(), title = first.replace(/[*_#"“”]/g, "").trim();
  return body && title.length <= 80 && !/[.!?…,;]$/.test(title) && !/^(shot|scene)\b/i.test(title) ? body : [first.replace(/\*\*\s*$/, ""), ...rest].join("\n");
};

const PROMPT = /^[ \t>#*_]*(?:video[ \t]+)?(?:prompt|clip)[ \t]*#?[ \t]*(\d+)\b[ \t]*(?:\([^)\n]*\))?[ \t*_]*(?=[:.)–—-]|$)/gim;
const NUMBER = /^[ \t]*(?:\*\*|#+[ \t]*)?(\d+)[.)][ \t]+/gm;
const LINE = /^[ \t]*(?:-{3,}|\*{3,}|_{3,}|={3,})[ \t]*$/m;
/** Signs that the parts belong to one prompt. */
const PARTS = /^[\s*_#[(]*(?:(?:shot|scene|cut|beat|part|take)\b[ \t]*#?\d|(?:shot|scene|setting|subject|action|camera|audio|sounds?|music|style|lighting|light|look|mood|speech|dialogue|characters?)[ \t]*[*_]*:|\d+(?::\d+|[.,]?\d*[ \t]*s(?:ec\w*)?\b)[ \t]*[-–—]|\d+[-–—]\d+[ \t]*s)/im;

/** -> { prompts, sure, by } or null. by: json, prompt, line, number, paragraph or row */
export function find(given) {
  const text = String(given ?? "").replace(/\r\n?/g, "\n").trim();
  if (text.length < 3) return null;
  const fenced = [...text.matchAll(/^[ \t]*```[^\n]*\n([\s\S]*?)\n[ \t]*```[ \t]*$/gm)].map(m => m[1].trim());
  const answer = (by, sure, prompts) => prompts && { by, sure, prompts };
  for (const t of [text, ...fenced.length === 1 ? fenced : []]) {
    const found = json(t);
    if (found) return answer("json", true, found);
  }
  if (fenced.length >= FEWEST) return answer("prompt", true, some(fenced));               // an assistant puts each prompt into a box of its own
  const plain = goodbye(fenced.length === 1 ? fenced[0] : text), bare = part => part.replace(new RegExp(LINE.source, "gm"), "");
  const named = counted(plain, PROMPT);
  if (named) return answer("prompt", true, some(named.map(bare).map(untitled)));
  if (LINE.test(plain)) {
    const parts = some(plain.split(new RegExp(LINE.source, "gm")));
    if (parts) return answer("line", !PARTS.test(plain), parts);
  }
  if (helper(plain) || PARTS.test(plain)) return null;
  const numbered = counted(plain, NUMBER);
  if (numbered) return answer("number", false, some(numbered.map(untitled)));
  const blocks = some(plain.split(/\n[ \t]*\n+/)), long = 40;
  if (blocks) return blocks.every(b => b.length >= long) ? answer("paragraph", false, blocks) : null;
  const rows = some(plain.split("\n").map(row => row.replace(/^[ \t]*[-*•][ \t]+/, "")));
  return rows?.every(r => r.length >= 15) ? answer("row", false, rows) : null;
}

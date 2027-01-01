// What a prompt says about its length and its people. No page needed: tests/test_shots.mjs
const SHOT = /^[^\w\n]*(?:shot|scene)[ \t]*#?(\d+)\b[^\n]*?(\d+(?:[.,]\d+)?)[ \t]*s?(?:ec\w*)?[ \t]*(?:[-–—]|to)[ \t]*(\d+(?:[.,]\d+)?)[ \t]*s/gim;
const DURATION = /^([^\w\n]*(?:duration|length)[ \t]*[*_]*:[*_]*[ \t]*)(\d+(?:[.,]\d+)?)(?=[ \t]*(?:s|sec|secs|seconds?)\b)/im;
const number = text => Number(text.replace(",", "."));
export const round = n => Math.round(n * 10) / 10;

/** { seconds, shots: [{ at, end }] } or null, if the prompt says nothing about its length */
export function read(prompt) {
  const shots = [...prompt.matchAll(SHOT)].map(m => ({ at: m.index, start: number(m[2]), end: number(m[3]) }));
  const fine = shots.length && shots[0].start < .5 && shots.every((s, i) => s.end > s.start && (!i || Math.abs(s.start - shots[i - 1].end) < .5));
  if (fine) return { seconds: shots.at(-1).end, shots };
  const said = prompt.match(DURATION);
  return said && !shots.length ? { seconds: number(said[2]), shots: [] } : null;
}

/** The prompt with its first n shots only. What stands behind the last shot, such as NEGATIVE CONSTRAINTS, stays. */
export function first(prompt, n) {
  const { shots } = read(prompt), last = shots.at(-1).at;
  const behind = prompt.slice(last).search(/\n[ \t]*(?:[-=_*]{3,}[ \t]*(?:\n|$)|[*_#\s]*[A-Z][A-Z /]{4,}[*_]*:)/);
  const end = behind < 0 ? prompt.length : last + behind;
  return (prompt.slice(0, shots[n].at).trimEnd() + (behind < 0 ? "" : "\n") + prompt.slice(end)).replace(DURATION, (_, before) => before + round(shots[n - 1].end));
}

/** The seconds of the first shot, for a first try, or null if the prompt has no shots after it. */
export const beginning = prompt => { const told = read(prompt); return told?.shots.length > 1 ? told.shots[0].end : null; };

/** What fits a clip of so many seconds: null, or { seconds, shots: how many of them, until } */
export function compare(prompt, seconds) {
  const told = read(prompt);
  if (!told || Math.abs(told.seconds - seconds) <= Math.max(1, .1 * told.seconds)) return null;
  if (seconds > told.seconds || told.shots.length < 2) return { seconds: told.seconds };
  const shots = Math.max(1, told.shots.filter(s => s.end <= seconds + .5).length);
  return { seconds: told.seconds, shots, until: told.shots[shots - 1].end };
}

/** Writes a picture into the prompt. title: "ref_1: Bruno". The description of [Bruno] gives way to the picture. null: there is no such line, or the picture is named already. */
export function named(prompt, title) {
  const [, ref, name] = title.match(/^\s*(ref_\d+)\s*:\s*(.+?)\s*$/) ?? [];
  if (!ref || new RegExp(`\\b${ref}\\b`).test(prompt)) return null;
  const line = prompt.split("\n").findIndex(l => l.trim().startsWith(`[${name}]:`));
  if (line < 0) return null;
  return prompt.split("\n").with(line, `${ref} Named [${name}]: real face and body, consistent throughout.`).join("\n");
}

// The page's own texts in the language that is chosen in ComfyUI: say("Close"), say`Step ${n}`. The English text is the key, with {0}, {1} for the values, in words/LANGUAGE.json.
// What has no translation stays English. Constants may use it too: the file is read before any module that imports this one goes on. `python3 locales/words.py` lists what is missing.
export const LANGUAGES = ["zh", "zh-TW", "ja", "ko", "fr", "es", "pt-BR", "ru", "it", "tr"];
let words = {};

/** "zh-CN" -> "zh", "pt" -> "pt-BR". Nothing for English and for what we don't have. */
export function nearest(language) {
  const asked = String(language ?? "").replace("_", "-"), first = asked.split("-")[0].toLowerCase();
  if (/^zh-(tw|hk|mo|hant)/i.test(asked)) return "zh-TW";
  return LANGUAGES.find(l => l.toLowerCase() === asked.toLowerCase()) ?? LANGUAGES.find(l => l.split("-")[0] === first);
}

/** Takes the texts of one language. {} is English. */
export const use = texts => { words = texts && typeof texts === "object" ? texts : {}; };

export function say(text, ...values) {
  const key = typeof text === "string" ? text : text.reduce((all, part, i) => `${all}{${i - 1}}${part}`);
  const found = Object.hasOwn(words, key) && typeof words[key] === "string" && words[key] || key;
  return values.length ? found.replace(/\{(\d+)\}/g, (all, i) => i in values ? values[i] : all) : found;
}

/** The language of ComfyUI's own page. */
function chosen() {
  try {
    const own = globalThis.app?.extensionManager?.setting?.get("Comfy.Locale");
    if (own) return own;
  } catch { /* an older page */ }
  return document.documentElement.lang || navigator.language;
}

if (typeof document !== "undefined") {
  try {
    const language = nearest(chosen());
    if (language) {
      const answer = await fetch(new URL(`./words/${language}.json`, import.meta.url), { cache: "no-cache", signal: AbortSignal.timeout(5000) });
      if (answer.ok) use(await answer.json());
    }
  } catch (e) {
    console.warn("MAGI-2 Home: the page's texts stay English.", e);
  }
}

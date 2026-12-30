"""The texts that the page itself shows, in ten languages: web/words/LANGUAGE.json, {English text: translation}. web/words.js reads them.

python3 locales/words.py                    counts what each language has, and lists the texts that no say() looks up
python3 locales/words.py --missing fr       prints the texts without a French translation, as JSON to fill in
python3 locales/words.py --add fr FILE      takes that JSON, and drops what the page no longer says
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB, WORDS = ROOT / "web", ROOT / "web" / "words"
LANGUAGES = ("zh", "zh-TW", "ja", "ko", "fr", "es", "pt-BR", "ru", "it", "tr")
ESCAPES = {"n": "\n", "t": "\t"}


def string(code, at):
    """The quoted text that begins at `at` -> (text, where it ends)."""
    quote, text, at = code[at], "", at + 1
    while code[at] != quote:
        if code[at] == "\\":
            at += 1
            text += ESCAPES.get(code[at], code[at])
        else:
            text += code[at]
        at += 1
    return text, at + 1


def template(code, at):
    """The `text` that begins at `at` -> (text with {0}, {1}, the code of its values, where it ends)."""
    text, values, at = "", [], at + 1
    while code[at] != "`":
        if code.startswith("${", at):
            start = at = at + 2
            depth = 1
            while depth:
                if code[at] in "\"'":
                    at = string(code, at)[1]
                elif code[at] == "`":
                    at = template(code, at)[2]
                else:
                    depth += {"{": 1, "}": -1}.get(code[at], 0)
                    at += 1
            text += "{%d}" % len(values)
            values.append(code[start:at - 1])
        elif code[at] == "\\":
            text += ESCAPES.get(code[at + 1], code[at + 1])
            at += 2
        else:
            text += code[at]
            at += 1
    return text, values, at + 1


def said(code):
    """Every text that say() looks up, in the order of the code."""
    found = []
    for m in re.finditer(r"(?<![\w.$])say(?=`|\([\"'])", code):
        text = template(code, m.end())[0] if code[m.end()] == "`" else string(code, m.end() + 1)[0]
        found.append(text)
    return found


def texts(web=WEB):
    return list(dict.fromkeys(t for file in sorted(web.glob("*.js")) if file.name != "words.js" for t in said(file.read_text(encoding="utf-8"))))


def unsaid(web=WEB):
    """Texts that look as if the page showed them, without say()."""
    show = re.compile(r"(?:textContent|title|label|tooltip|content|name|detail|text)\s*[:=]\s*(\"[A-Z][^\"\\]* [^\"]*\"|`[A-Z][^`]*`)")
    return [(file.name, m[1]) for file in sorted(web.glob("*.js")) for m in show.finditer(file.read_text(encoding="utf-8"))]


def read(language):
    file = WORDS / f"{language}.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}


def wrong(text, translation):
    """What is wrong with a translation, or None. The page puts its values in place of {0}, {1}."""
    if not isinstance(translation, str) or not translation.strip():
        return "empty"
    if sorted(re.findall(r"\{\d+\}", text)) != sorted(re.findall(r"\{\d+\}", translation)):
        return "other values"
    for name in re.findall(r"'([A-Z][^']*)'(?!\w)", text):               # nodes keep their names. Entries of ComfyUI's menus are in its own language
        if f"'{name}'" not in translation and not name.startswith("Open "):
            return f"without '{name}'"
    return None


def add(language, new):
    known, now = {**read(language), **new}, texts()
    for text in now:
        if text in known and (why := wrong(text, known[text])):
            sys.exit(f"{language}: {why}: {text!r} -> {known[text]!r}")
    WORDS.mkdir(exist_ok=True)
    (WORDS / f"{language}.json").write_text(json.dumps({t: known[t] for t in now if t in known}, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")


if __name__ == "__main__":
    given = sys.argv[1:]
    if given[:1] == ["--missing"]:
        known = read(given[1])
        print(json.dumps({t: "" for t in texts() if t not in known}, ensure_ascii=False, indent=1))
    elif given[:1] == ["--add"]:
        add(given[1], {k: v for k, v in json.loads(Path(given[2]).read_text(encoding="utf-8")).items() if v})
    else:
        now = texts()
        for language in LANGUAGES:
            known = read(language)
            print(f"{language:6} {sum(t in known for t in now)} of {len(now)}" + (f", {left} no longer said" if (left := sum(t not in now for t in known)) else ""))
        for file, text in unsaid():
            print(f"without say(): {file}: {text}")

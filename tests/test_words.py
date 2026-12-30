"""The translations of what the page shows: each keeps its values and the nodes' names, and the names of the example workflows can be names of files."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "locales"))
import words  # noqa: E402

code = r'''say("A \"b\"") + this.say("no") + say`${say`${n} files`} in ${f({ a: `}` })}` + say('It\'s') + say(name)'''
assert words.said(code) == ['A "b"', "{0} in {1}", "{0} files", "It's"], words.said(code)
assert words.wrong("{0} of {1}", "{1} / {0}") is None and words.wrong("{0} of {1}", "{0}") and words.wrong("Press 'Load Model'", "Drück")

templates = (ROOT / "web" / "templates.js").read_text(encoding="utf-8")
names = re.findall(r'^  "?\w+"?: (?:say\()?"([^"]+)"', templates[templates.index("const NAMES"):templates.index("\n};")], re.M)
assert len(names) > 30
now = words.texts()
for language in words.LANGUAGES:
    known = words.read(language)
    for text, translation in known.items():
        assert not (why := words.wrong(text, translation)), (language, why, text, translation)
    shown = [known.get(n, n) for n in names]
    assert len(set(shown)) == len(shown), language
    assert not [s for s in shown if re.search(r'[\\/:*?"<>|]', s)], (language, shown)
    print(f"{language}: {sum(t in known for t in now)} of {len(now)} texts")
print("ok")

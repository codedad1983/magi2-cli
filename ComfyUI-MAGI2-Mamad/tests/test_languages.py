"""The help texts in other languages: what ComfyUI reads fits the translations, and no translation lost a number, a file or the name of a node. Texts that are missing or changed only show in English: they are counted, not an error.

python tests/test_languages.py"""
import json, sys
from pathlib import Path

sys.dont_write_bytecode = True                                      # a folder in locales is a language for ComfyUI
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "locales"))
import update

english = update.read(update.ENGLISH)
every = update.all_texts(english)
descriptions = {node.get("description") for node in english.values()}
assert len(english) >= 15 and update.languages(), "nothing is translated"
for language in update.languages():
    assert language in update.OFFERED, f"ComfyUI's page does not offer {language}"
    texts = json.loads((ROOT / "locales" / language / "texts.json").read_text("utf-8"))
    made = json.loads((ROOT / "locales" / language / "nodeDefs.json").read_text("utf-8"))
    assert made == update.definitions(english, texts), f"{language}: run python locales/update.py"
    for node in made.values():                                      # names stay English, so that every guide fits
        assert set(node) <= {"description", "inputs", "outputs"} and all(set(x) == {"tooltip"} for part in ("inputs", "outputs") for x in node.get(part, {}).values())
    used = set(every.values())
    for text, translation in texts.items():
        assert text not in used or not update.wrong(text, translation, text in descriptions), f"{language}, {update.number(text)}: {update.wrong(text, translation, text in descriptions)}"
    print(f"{language}: {len(used & set(texts))} of {len(used)} texts")

# made up: a changed text shows in English again, a number in a row of texts comes back, and a new node breaks nothing
some = {"A": {"description": "One.", "inputs": {f"row.x_{i}": f"Clip {i}." for i in (1, 2, 3)}, "outputs": {"0": "Out."}}}
made = update.definitions(some, {"One.": "Eins.", "Clip #.": "Teil #.", "Old.": "Alt."})
assert made == {"A": {"description": "Eins.", "inputs": {f"row_x_{i}": {"tooltip": f"Teil {i}."} for i in (1, 2, 3)}}}
assert update.definitions({**some, "B": {"description": "New."}}, {"Old.": "Alt."}) == {}
assert update.wrong("Use 'MAGI-2 Home Decode' with 0.5.", "Mit 0,5.", False) and not update.wrong("At most 4,096.", "Höchstens 4 096.", False)
assert update.wrong("Text.", "{x}", True) and update.wrong("Text.", " ", False)
print("ok")

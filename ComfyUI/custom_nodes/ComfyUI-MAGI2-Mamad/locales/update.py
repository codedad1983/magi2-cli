"""The descriptions and tooltips of our nodes in the languages of ComfyUI's page. Names of nodes and settings stay English, and so does every text without a translation.

python locales/update.py COMFYUI            after a change to the nodes: collects the English texts with the ComfyUI in this folder, then writes every locales/LANGUAGE/nodeDefs.json
python locales/update.py                    the same from the texts that were collected last, without ComfyUI. Shows what is missing in each language
python locales/update.py --missing fr       these texts as {id: English}, with the older text and its translation if one was only changed
python locales/update.py --add fr FILE      takes {id: translation} from FILE. # stands for a number, names in quotes, files and numbers must stay

english.json           node -> its English texts, written by this file
LANGUAGE/texts.json    English -> translation. Only this one is made by people. A changed English text finds no translation here and is shown in English until it has a new one
LANGUAGE/nodeDefs.json what ComfyUI reads, written by this file"""
import difflib, hashlib, json, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGLISH, OURS = HERE / "english.json", "MAGI2Home"
OFFERED = "zh", "zh-TW", "ja", "ko", "fr", "es", "pt-BR", "ru", "it", "tr", "ar", "fa", "he"        # besides English, on the page of ComfyUI 0.50
KEEP = re.compile(r"'MAGI-2 [^']+'|https?://[^\s,)]+|\b\w+\.(?:safetensors|jsonl|json|pyt|mp4|md|py)\b|@\w+|\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+\b|\d+(?:[.,]\d+)*")   # names, files and numbers, which a translation has too


def read(path):
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def write(path, content):
    text = json.dumps(content, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    if not path.exists() or path.read_text("utf-8") != text:
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, "utf-8", newline="\n")
        print("written:", path.relative_to(HERE))


def growing(name, options):
    """name -> tooltip of the inputs that ComfyUI makes from a pattern, such as prompts.prompt_1"""
    pattern = (options or {}).get("template") or {}
    for part in ("required", "optional"):
        for inner, (_, *more) in ((pattern.get("input") or {}).get(part) or {}).items():
            names = pattern.get("names") or [f"{pattern.get('prefix', inner)}{i}" for i in range(int(pattern.get("max") or 0) + 1)]
            tooltip = (more[0] if more else {}).get("tooltip")
            if tooltip:
                yield from ((f"{name}.{x}", tooltip) for x in names)
    for option in (options or {}).get("options") or ():                 # a list whose choice brings inputs of its own
        for part in ("required", "optional") if isinstance(option, dict) else ():
            for inner, (_, *more) in ((option.get("inputs") or {}).get(part) or {}).items():
                if more and more[0].get("tooltip"):
                    yield f"{name}.{inner}", more[0]["tooltip"]


def collect(folder):
    """node -> {"description", "inputs": {name: tooltip}, "outputs": {number: tooltip}}, from the real ComfyUI"""
    import asyncio, logging, os, tempfile
    base = Path(tempfile.mkdtemp())
    for name in ("custom_nodes", "input", "output", "temp", "user", "models"):
        (base / name).mkdir()
    (base / "custom_nodes/ComfyUI-MAGI2-Mamad").symlink_to(HERE.parent)
    os.chdir(folder); sys.path[0] = str(folder); sys.argv = ["main.py", "--cpu", "--base-directory", str(base), "--disable-auto-launch"]
    import comfy.options; comfy.options.enable_args_parsing()
    loop = asyncio.new_event_loop(); asyncio.set_event_loop(loop)
    import nodes, server
    from app.assets.manager import default_asset_manager
    server.PromptServer(loop, default_asset_manager()); logging.disable(logging.CRITICAL)
    loop.run_until_complete(nodes.init_extra_nodes(init_custom_nodes=True, init_api_nodes=False))
    result = {}
    for node, c in nodes.NODE_CLASS_MAPPINGS.items():
        if not node.startswith(OURS):
            continue
        try:
            inputs = {}
            for part in ("required", "optional"):
                for name, (kind, *more) in (c.INPUT_TYPES().get(part) or {}).items():
                    options = more[0] if more and isinstance(more[0], dict) else {}
                    if options.get("tooltip"):
                        inputs[name] = options["tooltip"]
                    inputs.update(growing(name, options))
            texts = {"description": getattr(c, "DESCRIPTION", ""), "inputs": inputs, "outputs": {str(i): x for i, x in enumerate(getattr(c, "OUTPUT_TOOLTIPS", None) or ()) if x}}
            result[node] = {k: v for k, v in texts.items() if v}
        except Exception as e:                                     # one node must not stop the others
            print(f"{node} is left out: {e!r}")
    if len(result) < 15:
        raise SystemExit(f"Only {len(result)} nodes were loaded: nothing is changed.")
    return result


def number(text):
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def all_texts(english):
    """English text -> the text to translate, in the order of the nodes. Three or more that differ in one number only, such as 'What happens in clip 1', are one, with # for the number"""
    every = dict.fromkeys(x for node in english.values() for x in [node.get("description"), *node.get("inputs", {}).values(), *node.get("outputs", {}).values()] if x)
    form = {x: re.sub(r"\d+", "#", x) for x in every if len(re.findall(r"\d+", x)) == 1 and "#" not in x}
    many = Counter(form.values())
    return {x: form[x] if many[form.get(x)] > 2 else x for x in every}


def lost(text, translation):
    """The names, files and numbers of the English text that its translation lacks"""
    plain = lambda x: re.sub(r"(?<=\d)[\u00a0\u202f ](?=\d{3})", "", x).replace(",", ".")
    have = plain(translation)
    return [x for x in dict.fromkeys(KEEP.findall(text) + re.findall("#", text)) if plain(x) not in have and plain(x).replace(".", "") not in have]


def wrong(text, translation, description):
    """Why ComfyUI's page would show this translation wrongly, or ''"""
    if not isinstance(translation, str) or not translation.strip():
        return "it is empty"
    if description and re.search(r"[{}@|]", translation):
        return "a description cannot hold { } @ or |"
    return f"it lacks {', '.join(lost(text, translation))}" if lost(text, translation) else ""


def definitions(english, texts):
    """The content of nodeDefs.json: only what has a translation. ComfyUI writes _ for a dot in a name"""
    result, every = {}, all_texts(english)
    texts = {x: texts[y].replace("#", re.search(r"\d+", x)[0]) if x != y else texts[y] for x, y in every.items() if texts.get(y)}
    for node, its in english.items():
        found = {}
        if texts.get(its.get("description")):
            found["description"] = texts[its["description"]]
        for part in ("inputs", "outputs"):
            some = {name.replace(".", "_"): {"tooltip": texts[x]} for name, x in its.get(part, {}).items() if texts.get(x)}
            if some:
                found[part] = some
        if found:
            result[node] = found
    return result


def languages():
    return sorted(p.parent.name for p in HERE.glob("*/texts.json"))


def update(english):
    """Writes the files that ComfyUI reads, and says what is missing"""
    every = list(dict.fromkeys(all_texts(english).values()))
    descriptions = {node.get("description") for node in english.values()}
    for language in languages():
        texts = read(HERE / language / "texts.json")
        write(HERE / language / "nodeDefs.json", definitions(english, texts))
        missing, old = [x for x in every if x not in texts], [x for x in texts if x not in every]
        print(f"{language}: {len(every) - len(missing)} of {len(every)} texts" + (f", {len(missing)} missing" if missing else "") + (f", {len(old)} no longer used" if old else "")
              + ("" if language in OFFERED else ". ComfyUI's page does not offer this language"))
        for x in every:
            if x in texts and wrong(x, texts[x], x in descriptions):
                print(f"  {number(x)}: {wrong(x, texts[x], x in descriptions)}")


def missing(english, language):
    texts = read(HERE / language / "texts.json")
    every, result = list(dict.fromkeys(all_texts(english).values())), {}
    old = [x for x in texts if x not in every]
    for x in every:
        if x not in texts:
            before = difflib.get_close_matches(x, old, 1, .75)
            result[number(x)] = {"English": x, "before": before[0], "translation then": texts[before[0]]} if before else x
    return result


def add(english, language, new):
    path, ids = HERE / language / "texts.json", {number(x): x for x in all_texts(english).values()}
    texts, descriptions, taken = read(path), {node.get("description") for node in english.values()}, 0
    for key, translation in new.items():
        why = wrong(ids[key], translation, ids[key] in descriptions) if key in ids else "there is no such text any more"
        if why:
            print(f"{key} is not taken: {why}")
        else:
            texts[ids[key]] = translation.strip()
            taken += 1
    write(path, texts)
    print(taken, "taken")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    what, *more = sys.argv[1:] or [""]
    if what == "--missing":
        print(json.dumps(missing(read(ENGLISH), more[0]), indent=1, ensure_ascii=False))
    else:
        if what == "--add":
            add(read(ENGLISH), more[0], json.loads(Path(more[1]).read_text("utf-8")))
        elif what:
            write(ENGLISH, collect(Path(what).resolve()))
        update(read(ENGLISH))

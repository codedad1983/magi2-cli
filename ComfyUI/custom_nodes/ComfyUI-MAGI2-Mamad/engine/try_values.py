"""'Try Values': one Run makes the part behind it once for every value. Before ComfyUI checks the workflow, that part is copied in it, each copy with its value. What does not depend on a value stays one node and runs once.
Without torch and without ComfyUI: describe() of try_node.py says what a node's inputs are."""
import itertools
import json
import re
import zlib
from collections import namedtuple
from fractions import Fraction
from math import prod

KIND, COMPARE, KEEP, GATHER = "MAGI2HomeTryValues", "MAGI2HomeCompareClips", "MAGI2HomeTryKeep", "MAGI2HomeTryGather"
AT_ONCE = 32                                                         # clips that one node gathers for 'Compare Clips'
MOST = 2_000_000                                                     # nodes. With more, the PC runs out of RAM before the first clip
COPY = "~"                                                           # stands in the id of a copy, behind the id that the user sees
AUTO, COLUMNS, ROWS = PLACES = "auto", "columns", "rows"
NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
RANGE = re.compile(rf"({NUMBER})\s*(?:-|–|\.\.|to)\s*({NUMBER})(?:\s*(?::|step|by)\s*({NUMBER}))?")
YES, NO = ("true", "yes", "on", "1"), ("false", "no", "off", "0")

Setting = namedtuple("Setting", "kind choices", defaults=(None,))    # kind: INT, FLOAT, STRING, BOOLEAN, COMBO or None if nobody knows. choices: of a COMBO
Try = namedtuple("Try", "at name values shown place")                # name: of the setting. values: {(node, input): [value]}. shown: [text]


class Wrong(ValueError):
    """What the user has to change, for the node."""
    at = None                                                        # the 'Try Values' with the mistake, None: all of them


def linked(value):
    return isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[1], int) and not isinstance(value[0], (list, dict))


def base(at):
    """The id that the user sees"""
    return str(at).split(COPY)[0]


# ---- the text

def split(text):
    """One value per line, or else with ; or else with , between them: so a value can hold commas."""
    text = str(text).strip()
    for mark in ("\n", ";", ","):
        if mark in text:
            return [x.strip() for x in text.split(mark) if x.strip()]
    return [text] if text else []


def leaf(name):
    return re.sub(r"\.(safetensors|sft|gguf|pt|pth|ckpt)$", "", str(name).replace("\\", "/").split("/")[-1])


def numbers(word, whole):
    """The numbers of "0.6", "1-4" or "0.2-0.8:0.2"."""
    m = RANGE.fullmatch(word)
    if re.fullmatch(NUMBER, word):
        found = [Fraction(word)]
    elif m:                                                          # Fraction: a long seed keeps its digits, and three steps of 0.1 are 0.3
        a, b, step = Fraction(m[1]), Fraction(m[2]), abs(Fraction(m[3])) if m[3] else 1
        if not step:
            raise Wrong(f"{word}: the step can't be 0.")
        if not m[3] and (b - a) % 1:
            raise Wrong(f"{word}: add the step, for example {word}:0.1")
        count = int(abs(b - a) / step) + 1
        if count > MOST:
            raise Wrong(f"{word}: {count:,} values are more than ComfyUI can hold.")
        found = [a + (step if b >= a else -step) * i for i in range(count)]
    else:
        raise Wrong(f"{word} is no number.")
    if whole and any(x % 1 for x in found):
        raise Wrong(f"{word}: this setting takes whole numbers.")
    return [int(x) if whole else float(x) for x in found]


def choose(word, choices):
    """The choices that this word means: written out, or the one whose name holds it."""
    if word.lower() == "all" and "all" not in choices:
        return list(choices)
    tests = (lambda c: str(c) == word, lambda c: str(c).lower() == word.lower(), lambda c: leaf(c).lower() == leaf(word).lower(), lambda c: str(c).lower().startswith(word.lower()), lambda c: word.lower() in str(c).lower())
    for test in tests:
        found = [c for c in choices if test(c)]
        if len(found) == 1:
            return found
        if found and test is not tests[0]:
            raise Wrong(f"{word} can be {', '.join(map(str, found[:4]))}{' …' if len(found) > 4 else ''}. Write more of the name.")
    raise Wrong(f"{word} is none of the choices: {', '.join(map(str, choices[:8]))}{' …' if len(choices) > 8 else ''}")


def read(text, setting):
    """The values that the text means for this setting"""
    words = split(text)
    if not words:
        raise Wrong("Write the values to try, for example 0.4, 0.6, 0.8")
    out = []
    for word in words:
        if setting.kind in ("INT", "FLOAT"):
            out += numbers(word, setting.kind == "INT")
        elif setting.kind == "BOOLEAN":
            if word.lower() not in YES + NO:
                raise Wrong(f"{word}: this setting is on or off.")
            out.append(word.lower() in YES)
        elif setting.kind == "COMBO" and setting.choices:
            out += choose(word, setting.choices)
        elif setting.kind is None:                                   # a node that takes anything
            out += numbers(word, not re.search(r"[.eE]", word.replace("..", "-"))) if re.fullmatch(NUMBER, word) or RANGE.fullmatch(word) else [word]
        else:
            out.append(word)
    return out


def shown(value):
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:g}" if abs(value) < 1e6 else str(value)
    text = leaf(value) if isinstance(value, str) and "." in value and " " not in value.strip() else " ".join(str(value).split())
    return text if len(text) <= 40 else text[:37].rstrip() + "…"


def file_name(text):
    """The names of the values as part of a file name on every system"""
    return re.sub(r'[\\/:*?"<>|%\x00-\x1f]+', "-", text.replace(" · ", ", ")).strip(" .")[:80].strip(" .")


# ---- the workflow

def fed(graph):
    """node -> [(node behind it, input)]"""
    out = {at: [] for at in graph}
    for at, node in graph.items():
        for name, value in node["inputs"].items():
            if linked(value) and str(value[0]) in out:
                out[str(value[0])].append((at, name))
    return out


def order(at):
    return [(0, int(x), "") if x.isdigit() else (1, 0, x) for x in str(at).split(":")]


def tries(graph, describe):
    """The 'Try Values' that lead into a setting, those for columns last: they change fastest"""
    behind, found = fed(graph), []
    for at in sorted((k for k, n in graph.items() if n["class_type"] == KIND and behind[k]), key=order):
        given, values = graph[at]["inputs"], {}
        for node, name in behind[at]:
            try:
                values[node, name] = read(given.get("values", ""), describe(graph[node]["class_type"], name))
            except Wrong as e:
                e.at = at
                raise
        if len({len(v) for v in values.values()}) > 1:
            raise Wrong(f"{' and '.join(name for _, name in values)} read these values differently. Use a 'Try Values' for each.")
        (node, name), first = next(iter(values.items()))
        short = name.split(".")[-1]
        if short in ("value", "int", "float", "string"):             # a node that only holds a number says more by its title
            short = graph[node].get("title") or (graph[node].get("_meta") or {}).get("title") or short
        found.append(Try(at, short, values, [shown(v) for v in first], given.get("place", AUTO)))
    if len({t.name for t in found}) < len(found):                    # the same setting of two nodes
        def called(t):
            node = graph[next(iter(t.values))[0]]
            return f"{node.get('title') or (node.get('_meta') or {}).get('title') or node['class_type']} {t.name}"
        found = [t._replace(name=called(t)) if sum(o.name == t.name for o in found) > 1 else t for t in found]
    rows = [t for i, t in enumerate(found) if t.place == ROWS or t.place == AUTO and i]
    return rows + [t for t in found if t not in rows]


def spread(graph, describe):
    """(the workflow, [the Try's], node -> the Try's that change it): enough to count, before anything is copied"""
    graph = {str(k): {**n, "inputs": dict(n.get("inputs") or {})} for k, n in graph.items()}
    found = tries(graph, describe)
    number, on, behind = {t.at: i for i, t in enumerate(found)}, {at: set() for at in graph}, fed(graph)
    ways = [(t.at, i) for i, t in enumerate(found)]
    while ways:
        at, i = ways.pop()
        for node, name in behind[at]:
            gathers = at not in number and graph[node]["class_type"] == COMPARE and name.split(".")[0] in ("clips", "fps", "audio")
            if i not in on[node] and not gathers:
                on[node].add(i)
                ways.append((node, i))
    return graph, found, on


def copies(found, on):
    """How many copies a node with these Try's gets"""
    return prod(len(found[i].shown) for i in on)


def expand(graph, describe):
    """(the workflow with a copy for every value, [the Try's]). graph: as ComfyUI gets it, {id: {"class_type", "inputs"}}. describe(class, input) -> Setting; describe(class) -> whether it writes a file."""
    graph, found, on = spread(graph, describe)
    if not found:
        return graph, []
    number = {t.at: i for i, t in enumerate(found)}
    if sum(copies(found, some) for some in on.values()) > MOST:
        raise Wrong(f"{' × '.join(f'{len(t.shown):,}' for t in found)} values are more than ComfyUI can hold.")
    ids = {}

    def combos(of):
        return [dict(zip(sorted(of), c)) for c in itertools.product(*(range(len(found[i].shown)) for i in sorted(of)))]

    def name(at, combo, of=None):
        """The id of a copy: the same for the same values, so that ComfyUI finds in its cache what an earlier Run made."""
        mine = {i: combo[i] for i in (on[at] if of is None else of)}
        if not mine:
            return at
        key = at, tuple(sorted(mine.items()))
        if key not in ids:
            what = sorted([node, setting, values[k]] for i, k in mine.items() for (node, setting), values in found[i].values.items())
            ids[key] = f"{at}{COPY}{zlib.crc32(json.dumps(what).encode()):08x}"
        return ids[key]

    def words(combo, of):
        return " · ".join(f"{found[i].name} {found[i].shown[combo[i]]}" for i in sorted(of, reverse=True))

    saves = any(on[at] and "filename_prefix" in n["inputs"] and describe(n["class_type"]) for at, n in graph.items())
    out = {}
    for at, node in graph.items():
        if at in number:
            continue
        for combo in combos(on[at]):
            def value(setting, v):
                if not linked(v) or str(v[0]) not in graph:
                    return v
                source = str(v[0])
                return found[number[source]].values[at, setting][combo[number[source]]] if source in number else [name(source, combo), v[1]] if on[source] <= combo.keys() else v
            inputs = {k: value(k, v) for k, v in node["inputs"].items()}
            if on[at] and isinstance(inputs.get("filename_prefix"), str) and describe(node["class_type"]):
                inputs["filename_prefix"] += " " + file_name(words(combo, on[at]))
            copy = {**node, "inputs": inputs}
            if on[at]:
                copy["_meta"] = {**(node.get("_meta") or {}), "title": f"{(node.get('_meta') or {}).get('title') or node['class_type']}: {words(combo, on[at])}"}
            if node["class_type"] == COMPARE:
                _collect(copy, out, name(at, combo), graph, on, found, combo, combos, name, words, saves)
            out[name(at, combo)] = copy
    return out, found


def _collect(copy, out, me, graph, on, found, own, combos, name, words, saves):
    """'Compare Clips' gets the clips of all values with their names. Each goes through a node that writes it to the disk as soon as it is done."""
    inputs = copy["inputs"]
    slots = sorted((k for k in inputs if k.startswith("clips.") and linked(inputs[k])), key=lambda k: int(k.rsplit("_", 1)[1]))
    changes = lambda v: on[str(v[0])] - own.keys() if linked(v) and str(v[0]) in graph else set()
    extras = {k: inputs[k] for k in ("fps", "audio") if changes(inputs.get(k))}
    beside = set().union(*map(changes, extras.values()))             # of the sound
    alone = not any(changes(inputs[k]) for k in slots)
    if alone and not beside:
        return
    clips, across = [], 0
    for k in slots:
        source, part = str(inputs[k][0]), inputs[k][1]
        of = changes(inputs[k]) | beside if alone or changes(inputs[k]) else set()      # the sound belongs to the clips that change
        if not of:
            clips.append((inputs[k], f"Clip {len(clips) + 1}"))
        else:
            for combo in combos(of):
                both = {**own, **combo}
                kept = f"{name(source, both, of | on.get(source, set()))}k{part}"
                sound = {e: [name(str(inputs[e][0]), both), inputs[e][1]] if e in extras else inputs[e] for e in ("fps", "audio") if e in inputs}
                out[kept] = {"class_type": KEEP, "inputs": {"clip": [name(source, both) if source in on else source, part], "name": words(combo, of), "temporary": saves, **sound}}
                clips.append(([kept, 0], words(combo, of)))
            if len(of) > 1 and len(slots) == 1:
                across = len(found[max(of)].shown)
        del inputs[k]
    for k in extras:                                                 # every clip took its own along
        del inputs[k]
    if "fps" in extras:
        inputs["fps"] = 12.5
    level, count = 0, len(clips)
    while level == 0 or len(clips) > 1:                              # one wire may bring several clips, so their names go with them
        packs, level = [clips[i:i + AT_ONCE] for i in range(0, len(clips), AT_ONCE)], level + 1
        clips = []
        for i, pack in enumerate(packs):
            at = f"{me}{'' if COPY in me else COPY}g{level}_{i}"
            out[at] = {"class_type": GATHER, "inputs": {"across": across, "wires": count, **{k: v for j, (clip, called) in enumerate(pack) for k, v in ((f"clip_{j + 1}", clip), (f"name_{j + 1}", called))}}}
            clips.append(([at, 0], [at, 1]))
    inputs["clips.clip_1"], names = clips[0]
    if not linked(inputs.get("names")) and not str(inputs.get("names") or "").strip():
        inputs["names"] = names
    if across and not inputs.get("columns") and inputs.get("layout", "auto") in ("auto", "grid"):
        inputs["columns"] = [names[0], 2]


def targets(chosen, graph):
    """ComfyUI can run only some output nodes: their copies are meant too."""
    return [at for one in chosen for at in graph if base(at) == str(one) and re.fullmatch(r"[^~]*(~[0-9a-f]{8})?", at)]


def alike(graph, above):
    """What decides how long a clip takes: the same text for clips that differ only in seed or prompt"""
    skip = "seed", "noise_seed", "prompt", "text", "filename_prefix"
    return json.dumps(sorted([base(k), graph[k]["class_type"], sorted([n, base(v[0]) if linked(v) else str(v)] for n, v in graph[k]["inputs"].items() if n not in skip)] for k in above))

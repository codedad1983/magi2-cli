"""Your own mix of Alissonerdx's EntroPack sizes: each of the 36 layers with experts lies in a file of its own, so one can take it from another size. Nothing is packed anew.
entropack_parts.json holds the size and the checksum of every part, as they are in the repository at one fixed revision."""
import hashlib
import json
import os
import re
from functools import lru_cache

from . import download

LAYERS, REPO, INDEX, OWN = range(2, 38), "Alissonerdx/MAGI-2-ComfyUI", "model.safetensors.index.json", "own"
EDGES, EVEN = "outer layers first", "same for all layers"
_apart = set()                                                       # drives without hard links: there, every part is downloaded


@lru_cache(1)
def table():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "entropack_parts.json"), encoding="utf-8") as f:
        return json.load(f)


def rates():
    """["1.7", "2", "2.3", "3", "3.4"]"""
    return sorted(table()["parts"], key=float)


def _size(rate, layer):
    return table()["parts"][rate][layer - 2][0]


def total(mix):
    """Bytes of a mix {layer: rate}."""
    return sum(_size(rate, layer) for layer, rate in mix.items()) + sum(size for size, _ in table()["same"].values())


def bits(mix):
    return sum(map(float, mix.values())) / len(mix)


def plan(gb, way=EDGES):
    """{layer: rate} of at most `gb` GB: the largest size that fits for all layers, then more bits for some of them, from the outer layers inwards. Below the smallest size: that one."""
    all_, most = rates(), gb * 1e9
    even = [i for i, rate in enumerate(all_) if total(dict.fromkeys(LAYERS, rate)) <= most]
    mix = dict.fromkeys(LAYERS, all_[even[-1] if even else 0])
    if way == EDGES and even:
        left = most - total(mix)
        for rate in all_[even[-1] + 1:]:
            for layer in sorted(LAYERS, key=lambda n: min(n - LAYERS[0], LAYERS[-1] - n)):
                more = _size(rate, layer) - _size(mix[layer], layer)
                if more <= left:
                    mix[layer], left = rate, left - more
    return mix


def written(text, gb):
    """The same with layers chosen by hand, such as "2-6:3.4, 33-37:3.4". The other layers share what is left of `gb` evenly."""
    chosen = {}
    for part in filter(None, (p.strip() for p in re.split(r"[,;\n]", text))):
        m = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?\s*[:=]\s*([\d.]+)\s*b?", part)
        rate = next((r for r in rates() if m and float(r) == float(m[3])), None) if m and re.fullmatch(r"\d+(\.\d+)?", m[3]) else None
        if not m or rate is None:
            raise ValueError(f"layers: {part} is not clear. Write it like 2-6:3.4, with one of these sizes: {', '.join(rates())}.")
        a, b = sorted((int(m[1]), int(m[2] or m[1])))
        if a not in LAYERS or b not in LAYERS:
            raise ValueError(f"layers: {part} is outside of 2 to 37. The other layers have no experts and are the same in every size.")
        chosen.update(dict.fromkeys(range(a, b + 1), rate))
    fits = [mix for rate in rates() for mix in [{**dict.fromkeys(LAYERS, rate), **chosen}] if total(mix) <= gb * 1e9]
    return fits[-1] if fits else {**dict.fromkeys(LAYERS, rates()[0]), **chosen}


def make(gb, way=EDGES, layers=""):
    return written(layers, gb) if layers.strip() else plan(gb, way)


def spans(mix):
    """2-6: 3.4, 7-32: 2.3, 33-37: 3.4"""
    result = []
    for layer in LAYERS:
        if result and result[-1][2] == mix[layer]:
            result[-1][1] = layer
        else:
            result.append([layer, layer, mix[layer]])
    return ", ".join(f"{a}-{b}: {rate}" if a != b else f"{a}: {rate}" for a, b, rate in result)


def name(mix):
    """The folder's name. Two mixes with the same average get different ones."""
    if len(set(mix.values())) == 1:
        return f"entropack_{mix[2]}b_parts"
    return f"entropack_{bits(mix):.2f}b_mix_{hashlib.sha256(spans(mix).encode()).hexdigest()[:4]}"


def files(mix):
    """{key: download.File} of the 41 parts and, as the last one, the index: only then the folder counts as a model."""
    source, folder, made = (REPO, table()["revision"]), name(mix), {}
    for number in range(1, 42):
        layer = number - 2
        rate = mix.get(layer, "2.3")                                 # the five others are the same in all sizes
        size, sha = table()["parts"][rate][layer - 2] if layer in mix else table()["same"][str(number)]
        part = f"model-{number:05}-of-00041.safetensors"
        made[f"{folder}/{number}"] = download.File(part, "diffusion_models", size, sha, source, f"entropack_{rate}b_sharded/{part}", f"layer {layer}, {rate} bits" if layer in mix else "the same in all sizes", folder)
    made[f"{folder}/index"] = download.File(INDEX, "diffusion_models", *table()["index"], source, f"entropack_2.3b_sharded/{INDEX}", "says what is in which part", folder)
    return made


def _there(path, size):
    try:
        return os.path.getsize(path) == size
    except OSError:
        return False


def beside(file, folder, others):
    """The path of the same part in another EntroPack folder on this drive, or None. Every size has its own number of bytes for a layer."""
    drive = download._disk(folder)[0]
    for other in others if drive not in _apart else ():
        path = os.path.join(other, file.name)
        try:
            if _there(path, file.size) and os.stat(other).st_dev == drive and not os.path.exists(os.path.join(other, file.name + ".part")):
                return path
        except OSError:
            pass
    return None


def missing(mix, folder, others):
    """{key: File} that have to come. folder: that of the mix. others: EntroPack folders in parts whose files can be shared."""
    return {key: file for key, file in files(mix).items() if not _there(os.path.join(folder, file.name), file.size) and (file.name == INDEX or beside(file, folder, others) is None)}


def share(mix, folder, others):
    """Puts the parts that are on this drive already into the mix's folder too, as hard links: they take no space twice."""
    for file in files(mix).values():
        path = os.path.join(folder, file.name)
        source = None if file.name == INDEX or os.path.exists(path) else beside(file, folder, others)
        if source:
            os.makedirs(folder, exist_ok=True)
            try:
                os.link(os.path.realpath(source), path)
            except OSError:                                          # exFAT has no links
                return _apart.add(download._disk(folder)[0])

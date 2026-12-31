"""QTIP Mix in three files, for a smaller download: the experts that other clips needed most, then the next ones, then the rest.

magi2_qtip_15_mix_v2_50.safetensors          everything but the experts, and the better half of them: 'experts' 50%
magi2_qtip_15_mix_v2_50_to_75.safetensors    a quarter more: 75%
magi2_qtip_15_mix_v2_75_to_100.safetensors   the others: all, and auto
The same names without v2: the downloads before 2.9.7, cut by an earlier list of experts. They go on working, and can still be completed.

They are cut out of Alissonerdx's file while it is downloaded, byte for byte, and lie beside each other; whoever wants more experts later only fetches the next file.
Each is a safetensors file. An expert tensor holds the rows of its file's experts, head after head, and `experts` says which those are. Needs no torch, see download.py."""
import json
import os
import re
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = (0, 128), (128, 192), (192, 256)                             # places in the ranking of every head
ENDS = "_50", "_50_to_75", "_75_to_100"
NAME = re.compile(r"^(.*)(_50|_50_to_75|_75_to_100)\.safetensors$", re.I)
EARLIER = "order"                                                    # cut(ranking=): the list of the downloads before 2.9.7
HELD, MORE, END = "experts", ".part_", "end"                         # tensors of our own: which experts [36, 16, n], the ending of a name in the second and third file, and a page that nobody reads: the loader has no last bytes to treat apart
EXPERT = re.compile(r"^block\.layers\.(\d+)\.mlp\.moe_mlp\.W_\w+\.\w+$")
HEADS, EXPERTS, FIRST, LAYERS = 16, 256, 2, 36
PAGE = 4096


def files(path):
    """The files that belong to the first one and are there, as far as nothing is missing between them. Of any other file: only itself."""
    path = str(path)
    found = NAME.match(os.path.basename(path))
    if not found or found[2].lower() != ENDS[0]:
        return [path]
    result = [path]
    for end in ENDS[1:]:
        more = os.path.join(os.path.dirname(path), f"{found[1]}{end}.safetensors")
        if not os.path.isfile(more):
            break
        result.append(more)
    return result


def added(name):
    """True for the second and the third file: they are no model on their own."""
    found = NAME.match(os.path.basename(str(name).replace("\\", "/")))
    return bool(found) and found[2].lower() != ENDS[0]


def order(ranking="order_2"):
    """[36 * 16 heads] -> the 256 experts, those first that other clips needed most: the order in which the files are cut. As fewer.usual() ranks them."""
    with open(os.path.join(HERE, "fewer_experts.safetensors"), "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        a, b = json.loads(f.read(n))[ranking]["data_offsets"]
        f.seek(8 + n + a)
        data = f.read(b - a)
    return [data[i:i + EXPERTS] for i in range(0, len(data), EXPERTS)]


def cut(header, step, ranking="order_2"):
    """header: the first bytes of the whole file, 8 + its JSON. step: 0, 1 or 2.
    Returns the first bytes of the new file, and [(place in the new file, place in the whole file or the bytes themselves, how many)] of everything after them, in order."""
    n, = struct.unpack("<Q", header[:8])
    whole = {k: v for k, v in json.loads(header[8:8 + n]).items() if k != "__metadata__"}
    begin, ranking = 8 + n, order(ranking)
    first, last = STEPS[step]
    mine = [sorted(r[first:last]) for r in ranking]
    names, runs, at = {}, [], 0

    def add(source, size):
        nonlocal at
        if runs and not isinstance(source, bytes) and not isinstance(runs[-1][1], bytes) and runs[-1][1] + runs[-1][2] == source:
            runs[-1][2] += size
        else:
            runs.append([at, source, size])
        at += size
    for name, x in sorted(whole.items(), key=lambda item: item[1]["data_offsets"]):
        (a, b), shape, layer = x["data_offsets"], x["shape"], EXPERT.match(name)
        if layer and shape and shape[0] == HEADS * EXPERTS:
            each, start = (b - a) // shape[0], at
            for h in range(HEADS):
                for e in mine[(int(layer[1]) - FIRST) * HEADS + h]:
                    add(begin + a + (h * EXPERTS + e) * each, each)
            names[name + (f"{MORE}{step + 1}" if step else "")] = dict(dtype=x["dtype"], shape=[HEADS * (last - first), *shape[1:]], data_offsets=[start, at])
        elif step == 0:
            start = at
            add(begin + a, b - a)
            names[name] = dict(dtype=x["dtype"], shape=shape, data_offsets=[start, at])
    for name, data, shape in (HELD, b"".join(map(bytes, mine)), [LAYERS, HEADS, last - first]), (END, bytes(2 * PAGE), [2 * PAGE]):
        start = at
        add(data, len(data))
        names[name + (f"{MORE}{step + 1}" if step else "")] = dict(dtype="U8", shape=shape, data_offsets=[start, at])
    text = json.dumps({"__metadata__": {"format": "pt", "cut_from": "magi2_qtip_15_mix.safetensors", "experts": f"{first + 1} to {last} of {EXPERTS} per head"}, **names}, separators=(",", ":")).encode()
    text += b" " * (-(8 + len(text)) % PAGE)
    return struct.pack("<Q", len(text)) + text, [(8 + len(text) + to, source, size) for to, source, size in runs]

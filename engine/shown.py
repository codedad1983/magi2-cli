"""The settings of a clip and the time it took: for the line below its picture and for the file, so that both can be read later."""
import functools
import hashlib
import json
import logging
import re
import time
from collections import OrderedDict

log = logging.getLogger("MAGI-2 Home")
OFF, ON, SEED = CHOICES = ["off", "on", "on, with the seed"]
MOST = 200                                                           # samplers whose settings are remembered
SIZE, LEAST, BAR = 1 / 38, 9, (18, 18, 18)                           # of the letters, beside the width: readable on a phone
_made, _run = OrderedDict(), dict(id=None, start=None)               # {what a sampler was asked: its clips}; the Run that goes on now
ATTENTION = {"full": "full attention", "mamad": "Mamad-Attn", "sol": "Sol attention", "spark": "Spark attention", "spark adaptive": "Spark attention"}


def watch(queue):
    """queue: ComfyUI's class PromptQueue. Notes when a Run begins and ends."""
    if hasattr(queue.get, "magi2_shown"):
        return
    take, over = queue.get, queue.task_done

    @functools.wraps(take)
    def get(self, *args, **kwargs):
        got = take(self, *args, **kwargs)
        try:
            if got:
                _run.update(id=got[0][1], start=time.time())
        except Exception as e:                                       # another ComfyUI than expected: the Run goes on without its time
            log.debug("The start of this Run is not noted: %r", e)
        return got

    @functools.wraps(over)
    def task_done(self, *args, **kwargs):
        ended()
        return over(self, *args, **kwargs)
    get.magi2_shown = True
    queue.get, queue.task_done = get, task_done


def ended():
    """The clips of this Run are finished: at the first 'Save Clip', or at its end."""
    for one in _made.values():
        if one["run"] == _run["id"] and one["took"] is None and one["start"]:
            one["took"] = time.time() - one["start"]


def _wire(graph, value):
    return isinstance(value, (list, tuple)) and len(value) == 2 and str(value[0]) in graph


def mark(graph, node, seen=None):
    """The same for two nodes that were asked the same, everything before them included."""
    seen = {} if seen is None else seen
    node = str(node)
    if node not in seen:
        seen[node] = ""                                              # against a circle
        it = graph.get(node, {})
        inputs = {k: [mark(graph, v[0], seen), v[1]] if _wire(graph, v) else v for k, v in it.get("inputs", {}).items()}
        seen[node] = hashlib.sha256(json.dumps([it.get("class_type"), inputs], sort_keys=True, default=str).encode()).hexdigest()
    return seen[node]


def before(graph, link):
    """The nodes before a wire, the first ones first."""
    found = {}

    def visit(node):
        if node not in found:
            found[node] = None
            for value in graph[node].get("inputs", {}).values():
                if _wire(graph, value):
                    visit(str(value[0]))
            found[node] = found.pop(node)                            # behind all that it needs
    if _wire(graph, link):
        visit(str(link[0]))
    return list(found)


def short(text):
    """The lines of a report that 'Copy for Discord' reads, without seed, notes and plan."""
    lines = re.findall(r"^(?:ComfyUI-MAGI2-Mamad |GPU: |RAM: |SSD: |Loading: |Small steps: | *\d+ +\d\.\d\d +\d|(?!Note: |CHANGED: ).*\d+ frames computed, at ).*$", text, re.M)
    return "\n".join(re.sub(r", seed -?\d+$|(?<=this container\.) .*|(?<=all of this PC\.) .*|(?<=GB/s \(measured) .*|(?<=GB/s \(set by you)[;)].*", "", line) for line in lines)


def facts(r):
    from . import report
    says = re.match(r"GPU: (.*?)(?: \(\d+ GB\))?\. Weights: .*?\. Attention: (.*?)\. LoRA: (.*)\.$", report.hardware(r))
    card, attention, lora = says.groups() if says else ("unknown", "unknown", "unknown")
    return dict(card=card, attention=ATTENTION.get(attention, ""), lora=lora, steps=len(r["rows"]), small=r["small"][-1]["steps"] if r.get("small") else 0, seeds=list(r["seed"]),
                seconds=r["frames"] / r["fps"], report=short(report.text(r)))


def remember(reports):
    """Called at the end of every sampler. A fault here never costs a clip."""
    try:
        from comfy_execution.utils import get_executing_context
        from server import PromptServer
        now = get_executing_context()
        graph = next(job[2] for job in list(PromptServer.instance.prompt_queue.currently_running.values()) if job[1] == now.prompt_id)
        keep(graph, str(now.node_id).split(".")[0], now.prompt_id, reports)
    except Exception as e:
        log.debug("The settings of this clip are not remembered: %r", e)


def keep(graph, node, run, reports):
    key = mark(graph, node)
    one = _made.pop(key, None)
    if one is None or one["run"] != run:
        one = dict(run=run, start=_run["start"] if _run["id"] == run else None, took=None, clips=[])
    one["clips"] += [facts(r) for r in reports]
    _made[key] = one
    while len(_made) > MOST:
        _made.popitem(last=False)


def _versions(graph, nodes, count):
    """v3 for a file like magi2_dmd2_v3_….safetensors. Other names stay private. Empty if it isn't clear which strength belongs to which file."""
    names = []
    for node in nodes:
        inputs = graph[node].get("inputs", {})
        if isinstance(inputs.get("lora_name"), str) and inputs.get("strength_model", 1) != 0:
            found = re.match(r"magi2_dmd2_(v\d{1,2})(?!\d)", re.split(r"[\\/]", inputs["lora_name"])[-1])
            names.append(found[1] if found else "")
    return names if len(names) == count else [""] * count


def clock(seconds):
    seconds = max(1, round(seconds))
    h, m, s = seconds // 3600, seconds // 60 % 60, seconds % 60
    return f"{h} h {m} min" if h else f"{m} min {s} s" if m else f"{s} s"


def about(graph, link, width, height, seconds, seed=False):
    """(the parts of the line, what goes into the file). link: the wire at 'images' of Save Clip."""
    parts, graph = [f"{width}×{height}", f"{round(seconds, 1):g} s"], graph or {}
    nodes, marks = before(graph, link), {}
    made = [_made[key] for key in dict.fromkeys(mark(graph, node, marks) for node in nodes) if key in _made]
    clips = [clip for one in made for clip in one["clips"]]
    if not clips:
        return parts, None
    ended()
    each = lambda name: list(dict.fromkeys(clip[name] for clip in clips))
    steps = " + ".join(f"{n}{f' ({small} small)' if small else ''}" for n, small in dict.fromkeys((c["steps"], c["small"]) for c in clips))
    parts.append(f"{steps} step{'' if steps == '1' else 's'}")
    for lora in each("lora"):
        if lora not in ("off", "unknown"):
            some = lora.split(", ")
            parts += [f"LoRA {name + ' ' if name else ''}at {strength}" for name, strength in zip(_versions(graph, nodes, len(some)), some)]
    parts += [x for x in (*each("attention"), *each("card")) if x and x != "unknown"]
    joined = seconds > 1.5 * max(c["seconds"] for c in clips)        # several clips in one film
    several = 1 if joined else max(sum(len(c["seeds"]) for c in one["clips"]) for one in made)
    runs = {}
    for one in made:
        runs[one["run"]] = max(runs.get(one["run"], 0), one["took"] or 0)
    # A Run that only goes on from finished clips adds its time to theirs
    took = None if 0 in runs.values() else sum(runs.values()) + (time.time() - _run["start"] if _run["start"] and _run["id"] not in runs else 0)
    if took is not None:
        parts.append(f"{f'{several} clips ' if several > 1 else ''}made in {clock(took)}")
    seeds = list(dict.fromkeys(x for c in clips for x in c["seeds"]))
    if seed and several == 1 and len(seeds) <= 8:
        parts.append(f"seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))}")
    return parts, dict(reports=each("report")[:16], seconds=None if took is None else round(took, 1), clips=several)


def strip(parts, width):
    """The line as a picture [h, width, 3] from 0 to 1. Its height is a multiple of 16, so the blocks of the codec don't mix it with the picture."""
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from ..compare_node import letters
    full, font = letters(" · ".join(parts))
    dot = " · " if " · " in full else " - "
    size, room = max(LEAST, round(width * SIZE)), .96 * width
    if font(max(LEAST, round(size * .85))).getlength(full) <= room:  # a little smaller, if that saves the second line
        while font(size).getlength(full) > room:
            size -= 1
    f, lines = font(size), []
    for unit in full.split(dot):
        if lines and f.getlength(lines[-1] + dot + unit) <= room:
            lines[-1] += dot + unit
        else:
            lines.append(unit)
    high = -(-int(size * (.7 + 1.25 * len(lines))) // 16) * 16
    picture = Image.new("RGB", (width, high), BAR)
    draw = ImageDraw.Draw(picture)
    for i, line in enumerate(lines):
        draw.text((width / 2, high / 2 + (i - (len(lines) - 1) / 2) * size * 1.25), line, font=f, fill=(225, 225, 225), anchor="mm")
    return torch.from_numpy(np.asarray(picture).astype("float32") / 255)


class Below:
    """The pictures of a clip with the line below each. One at a time, so a long clip needs no more RAM."""
    def __init__(self, images, line):
        self.images, self.line, self.ndim = images, line, images.ndim
        self.shape = (images.shape[0], images.shape[1] + len(line), images.shape[2], 3)

    def __len__(self):
        return len(self.images)

    def __iter__(self):
        import torch
        line = self.line.to(self.images)
        return (torch.cat([frame[..., :3], line]) for frame in self.images)

"""What Fast, Good and Best stand for. The only place for these numbers: saved workflows with values left at auto follow it."""
from .download import FILES, NEWEST

LORA = FILES["lora"].name
CHOICES = {                                                          # small: so many first steps at SCALE of the size
    "Fast": dict(steps=8, lora=True, small=6),
    "Good": dict(steps=8, lora=True, small=0),
    "Best": dict(steps=16, lora=False, small=0),
}
DEFAULT, SCALE = "Good", .75
KIND = "MAGI2HomeQuality"


def recipe(quality=DEFAULT, steps=0, small_steps=-1, vae=True):
    """steps 0 and small_steps -1: as the choice says. vae: whether one is connected, small steps need it."""
    r = dict(CHOICES.get(quality) or CHOICES[DEFAULT])
    if steps and steps > 0:
        r["steps"] = int(steps)
    if small_steps is not None and small_steps >= 0:
        r["small"] = int(small_steps)
    r["wants_vae"] = bool(r["small"]) and not vae
    r["small"] = min(r["small"], r["steps"] - 1) if vae else 0
    return r


def light(r):
    """`light` of 'Small Steps' for this recipe: after few steps the clip has little light of its own."""
    return .3 if 2 * r["small"] > r["steps"] else 1.


def words(r):
    text = f"{r['steps']} steps {'with the LoRA' if r['lora'] else 'without LoRA'}"
    if r["small"]:
        return f"{text}, the first {r['small']} at three quarters of the size." if r["small"] > 1 else f"{text}, the first at three quarters of the size."
    return f"{text}, all at full size." + (" Connect vae: Fast then makes the first steps smaller." if r["wants_vae"] else "")


def _link(value):
    return isinstance(value, (list, tuple)) and len(value) == 2


def _number(value, default):
    return default if value is None or _link(value) or isinstance(value, str) else value


def plain(graph, named=lambda name: name):
    """The graph as if 'Load LoRA', 'Small Steps' and a number stood in the place of 'Choose Quality': for the time estimate and the check of the files.
    graph: {id: {"class_type", "inputs"}}. named: the installed name of a LoRA."""
    mine = {k: n for k, n in graph.items() if n.get("class_type") == KIND}
    if not mine:
        return graph
    out, count, last = {k: n for k, n in graph.items() if k not in mine}, {}, {}
    for at, node in mine.items():
        given = node["inputs"]
        r = recipe(given.get("quality") if isinstance(given.get("quality"), str) else DEFAULT, _number(given.get("steps"), 0), _number(given.get("small_steps"), -1), _link(given.get("vae")))
        count[at], above = r["steps"], given.get("model")
        if r["lora"]:
            out[f"{at}:lora"] = {"class_type": "MAGI2HomeLoadLoRA", "title": None, "inputs": {"model": above, "lora_name": named(given.get("lora_name", LORA)), "strength_model": given.get("strength_model", .8),
                                 "skip_layers": given.get("skip_layers", "0,1"), "first_step": given.get("first_step", 5)}}
            above = [f"{at}:lora", 0]
        if r["small"]:
            out[f"{at}:small"] = {"class_type": "MAGI2HomeSmallSteps", "title": None, "inputs": {"model": above, "vae": given["vae"], "small_steps": r["small"], "scale": SCALE, "upscaler": NEWEST, "light": light(r)}}
            above = [f"{at}:small", 0]
        last[at] = above

    def follow(value):
        for _ in range(20):                                          # several in a row
            if not _link(value) or str(value[0]) not in mine:
                break
            if value[1] == 1:
                return count[str(value[0])]
            value = last[str(value[0])]
        return value
    return {k: {**n, "inputs": {name: v for name, v in ((name, follow(v)) for name, v in n["inputs"].items()) if v is not None}} for k, n in out.items()}

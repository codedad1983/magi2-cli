"""'MAGI-2 Home Choose Quality': Fast, Good or Best, with the time of each on this PC. Sets the steps, the LoRA and the small steps."""
import os

from . import nodes
from .engine import preset

LOST = "The LoRA {} is missing. Press Download in 'MAGI-2 Home Load Model', or choose Best, which needs none."


def _installed(name):
    """The name under which this LoRA is installed, also in another folder than when the workflow was saved, or None."""
    leaf, there = lambda n: n.replace("\\", "/").split("/")[-1], nodes._loras()
    return name if name in there else next((n for n in there if leaf(n) == leaf(name)), None)


def plain(graph):
    """For the time estimate and the check of the files: the nodes that 'Choose Quality' stands for."""
    return preset.plain(graph, lambda name: isinstance(name, str) and _installed(name) or name)


class MAGI2HomeQuality:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL", "INT")
    RETURN_NAMES = ("model", "steps")
    OUTPUT_TOOLTIPS = ("For the sampler.", "For 'steps' of the sampler.")
    FUNCTION = "choose"
    DESCRIPTION = "Fast, Good or Best, with the time that your clip takes on this PC. Put it between 'MAGI-2 Home Load Model' and the sampler, and connect both outputs."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_HOME_MODEL", {"tooltip": "From 'MAGI-2 Home Load Model'."}),
            "quality": (list(preset.CHOICES), {"default": preset.DEFAULT, "tooltip": "Fast: 8 steps, the first 6 smaller. A little softer. Saves time with large clips and slower cards.\nGood: 8 steps at full size.\nBest: 16 steps, the most detail."}),
        }, "optional": {
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE, for Fast: it enlarges the clip after the smaller steps."}),
            "steps": ("INT", {"display_name": "steps (0: auto)", "default": 0, "min": 0, "max": 10000, "advanced": True, "tooltip": "0: as 'quality' says, 8 or 16."}),
            "small_steps": ("INT", {"display_name": "small_steps (-1: auto)", "default": -1, "min": -1, "max": 10000, "advanced": True, "tooltip": "How many steps, from the first on, are made at three quarters of the size. -1: 6 with Fast, else none. Needs vae."}),
            "lora_name": (list(dict.fromkeys([_installed(preset.LORA) or preset.LORA, *nodes._loras()])), {"default": _installed(preset.LORA) or preset.LORA, "advanced": True, "tooltip": "The LoRA for 8 steps. Best uses none."}),
            "strength_model": ("FLOAT", {"default": .8, "min": -100., "max": 100., "step": .01, "advanced": True, "tooltip": "How strongly the LoRA changes the clip. Lower it if the picture gets harsh."}),
            "skip_layers": ("STRING", {"default": "0,1", "advanced": True, "tooltip": "Layers, 0 to 39, that the LoRA leaves unchanged."}),
            "first_step": ("INT", {"default": 5, "min": 1, "max": 10000, "advanced": True, "tooltip": "The LoRA works from this step on. The steps before decide the scene without it."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, quality=None, lora_name=preset.LORA, skip_layers="0,1"):
        if quality is None or lora_name is None or quality not in preset.CHOICES or not preset.CHOICES[quality]["lora"]:              # None: a wire
            return True if quality is None or quality in preset.CHOICES else f"{quality} is none of {', '.join(preset.CHOICES)}."
        found = _installed(lora_name)
        return nodes.MAGI2HomeLoadLoRA.VALIDATE_INPUTS(found, skip_layers) if found else LOST.format(os.path.basename(lora_name))

    @classmethod
    def IS_CHANGED(cls, quality=None, steps=0, small_steps=-1, **others):
        """ComfyUI keeps what choose() gave. When the network for the small steps was missing and is there now, the next Run takes it."""
        from .engine.download import CRISP
        from .small_node import _path
        r = preset.recipe(quality, steps, small_steps)
        wire = None in (quality, steps, small_steps)                 # its value is not known here, so either network may be the one
        names = (preset.upscaler(1, 8), preset.upscaler(6, 8), CRISP) if wire else (preset.upscaler(r["small"], r["steps"]), *((CRISP,) if preset.detail(r["small"], r["steps"]) else ())) if r["small"] else ()
        return " ".join(name for name in names if _path(name))

    def choose(self, model, quality, vae=None, steps=0, small_steps=-1, lora_name=preset.LORA, strength_model=.8, skip_layers="0,1", first_step=5):
        r = preset.recipe(quality, steps, small_steps, vae is not None)
        if r["lora"]:
            found = _installed(lora_name)
            if not found:
                raise FileNotFoundError(LOST.format(os.path.basename(lora_name)))
            model = nodes.MAGI2HomeLoadLoRA().load(model, found, strength_model, skip_layers, first_step)[0]
        if r["small"]:
            from .small_node import MAGI2HomeSmallSteps, crisp, first
            name = first(preset.upscaler(r["small"], r["steps"]))
            share = crisp(name, preset.detail(r["small"], r["steps"]))
            model = MAGI2HomeSmallSteps().set(model, vae, r["small"], preset.SCALE, name, share)[0]
        return model, r["steps"]


NODE_CLASS_MAPPINGS = {"MAGI2HomeQuality": MAGI2HomeQuality}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeQuality": "MAGI-2 Home Choose Quality"}


# ---- the page asks here

SHOWN = "fits", "wrong", "why", "exact", "per_clip_s", "total_s", "low_s", "high_s"


def times(body):
    """{"sampler", "choices": {name: the time of the clip with it}, "says", "advice", "lora": the name of a missing LoRA or None}. body: {"graph", "me"}"""
    from . import nodes_estimate as N
    graph, me = body.get("graph") or {}, str(body.get("me"))
    given = (graph.get(me) or {}).get("inputs") or {}
    if (graph.get(me) or {}).get("class_type") != preset.KIND:
        return {"error": "This node is not in the workflow."}
    chosen = given.get("quality") if given.get("quality") in preset.CHOICES else preset.DEFAULT
    r = preset.recipe(chosen, preset._number(given.get("steps"), 0), preset._number(given.get("small_steps"), -1), preset._link(given.get("vae")))
    name = given.get("lora_name") if isinstance(given.get("lora_name"), str) else preset.LORA
    out = {"sampler": None, "choices": {}, "says": preset.words(r), "advice": "", "lora": name if r["lora"] and not _installed(name) else None, "steps": r["steps"], "chosen": chosen}
    nodes_ = {str(k): {"class_type": str(n.get("class_type")), "inputs": n.get("inputs") or {}} for k, n in graph.items() if isinstance(n, dict)}
    behind = [at for at in nodes_ if N._runs(nodes_, at) and me in N._above(nodes_, at)]
    if not behind:
        return out
    out["sampler"] = at = behind[0]
    written = nodes_[at]["inputs"].get("steps")
    if "steps" in nodes_[at]["inputs"] and not preset._link(written) and written != r["steps"]:
        out["advice"] = f"The sampler is set to {written} steps. Connect steps to it."
    for choice in preset.CHOICES:
        mine = {**nodes_, me: {**nodes_[me], "inputs": {**given, "quality": choice}}}
        with N._lock:
            a = N.answer(mine, sampler=at)
        out["choices"][choice] = {**{k: a["now"][k] for k in SHOWN if k in a["now"]}, "assumed": bool(a["latent"])}
    now = out["choices"]
    if not out["advice"] and chosen == "Fast" and r["small"] and now["Fast"].get("fits") and now["Good"].get("fits") and now["Fast"]["per_clip_s"] > .95 * now["Good"]["per_clip_s"]:
        out["advice"] = "Fast saves no time here. Take Good."
    return out


def routes(server):
    from aiohttp import web
    import asyncio

    @server.routes.post("/magi2_home/quality")
    async def quality(request):
        try:
            body = await request.json()
            return web.json_response(await asyncio.get_running_loop().run_in_executor(None, times, body))
        except Exception as e:                                       # the menu works without the times
            import logging
            logging.getLogger("MAGI-2 Home").warning("The times for Fast, Good and Best failed (%s)", type(e).__name__)
            return web.json_response({"error": "The time could not be calculated."}, status=500)


try:
    from server import PromptServer
    if getattr(PromptServer, "instance", None):
        routes(PromptServer.instance)
except ImportError:                                                  # outside ComfyUI
    pass
